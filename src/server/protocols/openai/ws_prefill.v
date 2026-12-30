module openai

import contracts
import io
import json2
import net
import net.http
import server.infra
import server.wire
import sync.stdatomic
import sys
import time

@[inline]
fn is_ws_prefill_boundary(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `.` || b == `,`
		|| b == `;` || b == `:` || b == `!` || b == `?` || b == `(` || b == `)`
		|| b == `[` || b == `]` || b == `{` || b == `}` || b == `"` || b == `'`
		|| b == `/` || b == `\\` || b == `-` || b == `=` || b == `+` || b == `*`
}

// stable_draft_prefix holds back any trailing partial word (up to the last
// whitespace, newline, or punctuation boundary) so incremental typing aligns
// cleanly on BPE token boundaries.
pub fn stable_draft_prefix(raw string) string {
	if raw.len == 0 {
		return ''
	}
	for i := raw.len - 1; i >= 0; i-- {
		if is_ws_prefill_boundary(raw[i]) {
			return raw[..i + 1]
		}
	}
	return ''
}

fn prefill_session_state(ctx &OpenAiProtocolState) string {
	if ctx.guest_guard_active() {
		return 'waking'
	}
	if !ctx.has_model_or_hooks {
		return 'waking'
	}
	return 'ready'
}

// handle_ws_prefill_message processes a typing-ahead incremental prefix payload
// for /v1/ws/prefill (HTTP POST fallback), tokenizes the stable prefix, and
// returns JSON metadata.
pub fn handle_ws_prefill_message(mut ctx OpenAiProtocolState, payload string) string {
	mut raw_text := payload
	mut prev_cached := 0
	trimmed := payload.trim_space()
	if trimmed.starts_with('{') {
		m := wire.decode_json_object(trimmed) or {
			return '{"type":"error","error":{"code":"invalid_json","message":"Invalid JSON payload"}}'
		}
		if t := m['text'] {
			raw_text = t.str()
		} else if p := m['prompt'] {
			raw_text = p.str()
		} else if d := m['delta'] {
			raw_text = d.str()
		}
		if c := m['cached_prefix_tokens'] {
			prev_cached = c.int()
		}
	}
	stable := stable_draft_prefix(raw_text)
	toks := if stable.len > 0 { ctx.encode_prompt(stable) } else { []u32{} }
	session_state := prefill_session_state(ctx)
	mut prefilled := false
	if session_state == 'ready' && stable.len > 0 && ctx.has_model_or_forward {
		params := contracts.normalize_sampler_params(contracts.SamplerParams{
			temperature: 0.0
			max_tokens:  1
		})
		loop_dec := contracts.LoopDecision{
			enable_thinking: false
			passes:          1
		}
		_, _, _, _, _, fin, _ := ctx.run_scheduled_request_opts(stable, &params, loop_dec, false, '', '',
			&infra.RequestForwardExtras{
				request_id: ctx.next_req_id('prefill')
			})
		if fin != 'overloaded' {
			prefilled = true
		}
	}
	mut cached_prefix_tokens := prev_cached
	if cached_prefix_tokens < 0 {
		cached_prefix_tokens = 0
	}
	if toks.len > cached_prefix_tokens {
		cached_prefix_tokens = toks.len
	}
	return '{"session_state":${wire.jstr(session_state)},"stable_len":${stable.len},"tokens":${toks.len},"cached_prefix_tokens":${cached_prefix_tokens},"prefilled":${prefilled}}'
}

// serve_prefill_websocket upgrades /v1/ws/prefill over RFC-6455 WebSocket,
// handles incremental {"type":"prefill","prompt":"..."} frames by warming KV/RadixTree
// via a 1-token scheduled prefill, and streams live deltas for {"type":"commit",...}.
pub fn serve_prefill_websocket(mut ctx OpenAiProtocolState, req http.Request, mut reader io.BufferedReader, mut conn net.TcpConn) {
	max_unfrag := ws_parse_max_unfragmented_message_bytes(req) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_websocket_header'), false, 'ws_prefill_header')
		return
	}
	ws_key := infra.header_get_custom_opt(req.header, 'Sec-WebSocket-Key')
	accept := ws_accept_key(ws_key)
	handshake := 'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n'
	_ = conn.write_string(handshake) or {
		eprintln('[ws_prefill] warning: websocket handshake write failed: ${err}')
		return
	}
	conn.set_write_timeout(ws_write_timeout)
	conn.set_read_timeout(ws_idle_read_timeout)

	mut sess := &WsResponsesSession{
		req:                    req
		max_unfragmented_bytes: max_unfrag
		started_mono_ns:        time.sys_mono_now()
		started_at:             time.now()
	}
	defer {
		// serve_tcp_conn owns the single close(fd) lifetime; shut down only here.
		stdatomic.store_i64(&sess.closed_flag, 1)
		sess.write_mu.@lock()
		sess.closed = true
		sess.write_mu.unlock()
		if conn.handle >= 0 {
			rc := sys.shutdown_fd(conn.handle, sys.shut_rdwr)
			if rc < 0 {
				err_no := sys.last_errno()
				if err_no != sys.enotconn && err_no != sys.ebadf {
					eprintln('[ws_prefill] warn=shutdown_failed fd=${conn.handle} errno=${err_no}')
				}
			}
		}
	}

	mut ws_state := WsLoopState{}
	mut last_prompt := ''
	mut cached_prefix_tokens := 0

	for {
		wmsg := ws_next_data_message(mut sess, mut reader, mut conn, mut ws_state,
			'WebSocket connection limit reached.')
		if wmsg.stop {
			if wmsg.err_m.len > 0 {
				sess.send_error_checked(mut conn, 400, 'invalid_input', wmsg.err_m, '')
			}
			if wmsg.code > 0 {
				sess.write_close_checked(mut conn, wmsg.code)
			}
			break
		}
		msg_text := wmsg.text

		req_map := wire.decode_json_object(msg_text) or {
			sess.send_error_checked(mut conn, 400, 'invalid_json', 'Invalid JSON message.', '')
			continue
		}

		ev_type := (req_map['type'] or { json2.Any('prefill') }).str().trim_space().to_lower()
		session_state := prefill_session_state(ctx)

		if ev_type == 'prefill' {
			mut raw_text := ''
			if p := req_map['prompt'] {
				raw_text = p.str()
			} else if t := req_map['text'] {
				raw_text = t.str()
			} else if d := req_map['delta'] {
				raw_text = d.str()
			}
			if raw_text.len > 0 {
				last_prompt = raw_text
			}
			stable := stable_draft_prefix(raw_text)
			prefill_target := if stable.len > 0 { stable } else { raw_text }
			toks := if prefill_target.len > 0 { ctx.encode_prompt(prefill_target) } else { []u32{} }
			mut prefilled := false
			if session_state == 'ready' && prefill_target.len > 0 {
				params := contracts.normalize_sampler_params(contracts.SamplerParams{
					temperature: 0.0
					max_tokens:  1
				})
				loop_dec := contracts.LoopDecision{
					enable_thinking: false
					passes:          1
				}
				sess_disc := sess
				_, _, _, _, _, fin, _ := ctx.run_scheduled_request_opts(prefill_target, &params, loop_dec,
					false, '', '', &infra.RequestForwardExtras{
						request_id:      ctx.next_req_id('wsprefill')
						is_disconnected: fn [sess_disc] () bool {
							return stdatomic.load_i64(&sess_disc.closed_flag) != 0
						}
					})
				if fin == 'overloaded' {
					sess.send_error_checked(mut conn, 503, 'overloaded', 'Scheduler queue/batch capacity exceeded', '')
					continue
				}
				if fin in ['error', 'fault', 'cancelled'] {
					sess.send_error_checked(mut conn, 500, fin, 'Prefill failed: ${fin}', '')
					continue
				}
				prefilled = true
			}
			matched := ctx.match_radix_prefix_tokens(toks)
			if matched > cached_prefix_tokens {
				cached_prefix_tokens = matched
			} else if prefilled && toks.len > cached_prefix_tokens {
				cached_prefix_tokens = toks.len
			}
			ack := '{"type":"prefill.ack","session_state":${wire.jstr(session_state)},"stable_len":${stable.len},"tokens":${toks.len},"cached_prefix_tokens":${cached_prefix_tokens},"prefilled":${prefilled}}'
			if !sess.write_text_frame(mut conn, ack) {
				break
			}
			continue
		}

		if ev_type == 'commit' {
			mut commit_prompt := ''
			if p := req_map['prompt'] {
				commit_prompt = p.str()
			} else if t := req_map['text'] {
				commit_prompt = t.str()
			} else {
				commit_prompt = last_prompt
			}
			if commit_prompt.len == 0 {
				sess.send_error_checked(mut conn, 400, 'missing_prompt', 'prompt is required for commit.', '')
				continue
			}
			if session_state != 'ready' {
				waking_msg := '{"type":"commit.done","session_state":"waking","finish_reason":"waking","prompt_tokens":0,"completion_tokens":0}'
				if !sess.write_text_frame(mut conn, waking_msg) {
					break
				}
				continue
			}
			_ = infra.validate_max_tokens_fields(req_map) or {
				sess.send_error_checked(mut conn, 400, 'invalid_max_tokens', err.msg(), '')
				continue
			}
			params := infra.parse_sampler_params(req_map)
			enable_think := if et := req_map['enable_thinking'] {
				!(et is json2.Null) && et.bool()
			} else {
				false
			}
			cfg := ctx.cfg_store.snapshot()
			if ctx.resolve_loop_decision_fn == unsafe { nil } {
				sess.send_error_checked(mut conn, 503, 'callback_unwired', 'Loop router callback is not wired.', '')
				continue
			}
			loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, enable_think, 0, ?bool(none))
			tools_json, response_format_json := infra.extract_template_json_validated(req_map) or {
				sess.send_error_checked(mut conn, 400, 'invalid_structured_outputs', err.msg(), '')
				continue
			}
			infra.validate_logit_bias_field(req_map) or {
				sess.send_error_checked(mut conn, 400, 'invalid_logit_bias', err.msg(), '')
				continue
			}
			mut fwd_extras := ctx.parse_request_budget_extras(req_map, infra.parse_logit_bias(req_map), false, 0) or {
				sess.send_error_checked(mut conn, 400, 'invalid_request_error', err.msg(), '')
				continue
			}
			ws_req_id := ctx.next_req_id('wscommit')
			fwd_extras.request_id = ws_req_id
			sess_disc := sess
			fwd_extras.is_disconnected = fn [sess_disc] () bool {
				return stdatomic.load_i64(&sess_disc.closed_flag) != 0
			}

			mut conn_ptr := &conn
			on_start := fn [mut sess, mut conn_ptr, ws_req_id] (prompt_toks int) bool {
				return sess.write_text_frame(mut conn_ptr, '{"type":"commit.started","request_id":${wire.jstr(ws_req_id)},"session_state":"ready","prompt_tokens":${prompt_toks}}')
			}
			mut delta_err := ['']
			on_delta := fn [mut sess, mut conn_ptr, mut delta_err, ws_req_id] (d contracts.StreamDelta) bool {
				if d.error_code.len > 0 {
					safe_code := sanitize_stream_error_code(d.error_code)
					eprintln('[openai] err=stream_delta_error path=/v1/responses/prefill code=${safe_code} req_id=${ws_req_id}')
					delta_err[0] = safe_code
					sess.send_error_checked(mut conn_ptr, 502, safe_code, 'Stream parser failed', '')
					return false
				}
				if d.content.len == 0 && d.reasoning.len == 0 {
					return true
				}
				return sess.write_text_frame(mut conn_ptr, '{"type":"commit.delta","content":${wire.jstr(d.content)},"reasoning":${wire.jstr(d.reasoning)}}')
			}
			p_toks, c_toks, _, _, fin, _ := ctx.stream_scheduled_request_opts(commit_prompt, &params,
				loop_dec, false, tools_json, response_format_json, &fwd_extras, on_start, on_delta)
			if delta_err[0].len > 0 {
				continue
			}
			if fin == 'overloaded' {
				sess.send_error_checked(mut conn, 503, 'overloaded', 'Scheduler queue/batch capacity exceeded', '')
				continue
			}
			if fin in ['error', 'fault', 'cancelled'] {
				st_code := if fin == 'cancelled' { 499 } else { 500 }
				sess.send_error_checked(mut conn, st_code, fin, 'Generation failed: ${fin}', '')
				continue
			}
			done_msg := '{"type":"commit.done","session_state":"ready","prompt_tokens":${p_toks},"completion_tokens":${c_toks},"finish_reason":${wire.jstr(fin)}}'
			if !sess.write_text_frame(mut conn, done_msg) {
				break
			}
			continue
		}

		sess.send_error_checked(mut conn, 400, 'invalid_event_type', 'Unsupported prefill WebSocket event type: `${ev_type}`.', '')
	}
}
