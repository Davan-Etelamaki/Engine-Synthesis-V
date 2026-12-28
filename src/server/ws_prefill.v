module server

import cognition
import io
import json2
import net
import net.http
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

fn (h &Handler) prefill_session_state() string {
	if h.guest_guard != unsafe { nil } && h.guest_guard.active {
		return 'waking'
	}
	if h.opts.model == unsafe { nil } && h.opts.forward_fn == none && h.opts.infer_fn == none {
		return 'waking'
	}
	return 'ready'
}

// handle_ws_prefill_message processes a typing-ahead incremental prefix payload
// for /v1/ws/prefill (HTTP POST fallback), tokenizes the stable prefix, and
// returns JSON metadata.
pub fn handle_ws_prefill_message(mut h Handler, payload string) string {
	mut raw_text := payload
	mut prev_cached := 0
	trimmed := payload.trim_space()
	if trimmed.starts_with('{') {
		m := decode_json_object(trimmed) or {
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
	toks := if stable.len > 0 { h.encode_prompt(stable) } else { []u32{} }
	session_state := h.prefill_session_state()
	mut prefilled := false
	if session_state == 'ready' && stable.len > 0 && (h.opts.model != unsafe { nil } || h.opts.forward_fn != none) {
		params := cognition.normalize_sampler_params(cognition.SamplerParams{
			temperature: 0.0
			max_tokens:  1
		})
		loop_dec := cognition.LoopDecision{
			enable_thinking: false
			passes:          1
		}
		_, _, _, _, _, fin, _ := h.run_scheduled_request_opts(stable, &params, loop_dec, false, '', '',
			&RequestForwardExtras{
				request_id: h.next_req_id('prefill')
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
	return '{"session_state":${jstr(session_state)},"stable_len":${stable.len},"tokens":${toks.len},"cached_prefix_tokens":${cached_prefix_tokens},"prefilled":${prefilled}}'
}

// serve_prefill_websocket upgrades /v1/ws/prefill over RFC-6455 WebSocket,
// handles incremental {"type":"prefill","prompt":"..."} frames by warming KV/RadixTree
// via a 1-token scheduled prefill, and streams live deltas for {"type":"commit",...}.
fn (mut h Handler) serve_prefill_websocket(req http.Request, mut reader io.BufferedReader, mut conn net.TcpConn) {
	ws_key := header_get_custom_opt(req.header, 'Sec-WebSocket-Key')
	accept := ws_accept_key(ws_key)
	handshake := 'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n'
	_ = conn.write_string(handshake) or {
		eprintln('[ws_prefill] warning: websocket handshake write failed: ${err}')
		return
	}
	conn.set_write_timeout(ws_write_timeout)
	conn.set_read_timeout(ws_idle_read_timeout)

	mut sess := &WsResponsesSession{
		started_at: time.now()
	}
	defer {
		sess.write_mu.@lock()
		sess.closed = true
		sess.write_mu.unlock()
		conn.close() or {
			eprintln('[ws_prefill] warn=conn_close_failed err=${err}')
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

		req_map := decode_json_object(msg_text) or {
			sess.send_error_checked(mut conn, 400, 'invalid_json', 'Invalid JSON message.', '')
			continue
		}

		ev_type := (req_map['type'] or { json2.Any('prefill') }).str().trim_space().to_lower()
		session_state := h.prefill_session_state()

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
			toks := if prefill_target.len > 0 { h.encode_prompt(prefill_target) } else { []u32{} }
			mut prefilled := false
			if session_state == 'ready' && prefill_target.len > 0 {
				params := cognition.normalize_sampler_params(cognition.SamplerParams{
					temperature: 0.0
					max_tokens:  1
				})
				loop_dec := cognition.LoopDecision{
					enable_thinking: false
					passes:          1
				}
				_, _, _, _, _, fin, _ := h.run_scheduled_request_opts(prefill_target, &params, loop_dec,
					false, '', '', &RequestForwardExtras{
						request_id: h.next_req_id('wsprefill')
					})
				if fin == 'overloaded' {
					sess.send_error_checked(mut conn, 503, 'overloaded', 'Scheduler queue/batch capacity exceeded', '')
					continue
				}
				prefilled = true
			}
			matched := h.match_radix_prefix_tokens(toks)
			if matched > cached_prefix_tokens {
				cached_prefix_tokens = matched
			} else if prefilled && toks.len > cached_prefix_tokens {
				cached_prefix_tokens = toks.len
			}
			ack := '{"type":"prefill.ack","session_state":${jstr(session_state)},"stable_len":${stable.len},"tokens":${toks.len},"cached_prefix_tokens":${cached_prefix_tokens},"prefilled":${prefilled}}'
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
			params := parse_sampler_params(req_map)
			enable_think := if et := req_map['enable_thinking'] { !(et is json2.Null) && et.bool() } else { false }
			cfg := h.cfg_store.snapshot()
			router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
			loop_dec := router.resolve(enable_think, 0, ?bool(none))
			tools_json, response_format_json := extract_template_json(req_map)
			mut fwd_extras := parse_request_budget_extras(req_map, parse_logit_bias(req_map), false, 0) or {
				sess.send_error_checked(mut conn, 400, 'invalid_request_error', err.msg(), '')
				continue
			}
			ws_req_id := h.next_req_id('wscommit')
			fwd_extras.request_id = ws_req_id

			mut conn_ptr := &conn
			on_start := fn [mut sess, mut conn_ptr, ws_req_id] (prompt_toks int) bool {
				return sess.write_text_frame(mut conn_ptr, '{"type":"commit.started","request_id":${jstr(ws_req_id)},"session_state":"ready","prompt_tokens":${prompt_toks}}')
			}
			on_delta := fn [mut sess, mut conn_ptr] (d cognition.StreamDelta) bool {
				if d.content.len == 0 && d.reasoning.len == 0 {
					return true
				}
				return sess.write_text_frame(mut conn_ptr, '{"type":"commit.delta","content":${jstr(d.content)},"reasoning":${jstr(d.reasoning)}}')
			}
			p_toks, c_toks, _, _, fin, _ := h.stream_scheduled_request_opts(commit_prompt, &params,
				loop_dec, false, tools_json, response_format_json, &fwd_extras, on_start, on_delta)
			if fin == 'overloaded' {
				sess.send_error_checked(mut conn, 503, 'overloaded', 'Scheduler queue/batch capacity exceeded', '')
				continue
			}
			done_msg := '{"type":"commit.done","session_state":"ready","prompt_tokens":${p_toks},"completion_tokens":${c_toks},"finish_reason":${jstr(fin)}}'
			if !sess.write_text_frame(mut conn, done_msg) {
				break
			}
			continue
		}

		sess.send_error_checked(mut conn, 400, 'invalid_event_type', 'Unsupported prefill WebSocket event type: `${ev_type}`.', '')
	}
}
