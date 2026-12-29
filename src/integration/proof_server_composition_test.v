// Scope: End-to-end server composition of security guards, grammar rollback, call repair, and logprobs.
// Targets: non-user image rejection, UTF-8 JSON safety, trie DoS limits, spec-safe grammar, and strict auth.
// Invariants: HTTP 400 on forbidden visual roles, valid draft prefix preservation, and exact next-token logprobs.
module integration

import cognition.dfa
import cognition.grammar
import cognition.parser
import cognition.policy
import config
import contracts
import json2
import kv.core
import math
import net
import net.http
import strings
import sync
import sync.stdatomic
import time
import tokenizer
import server.http as srv_http
import server.infra
import server.security

// =============================================================================
// Independent strict RFC 3629 UTF-8 validator & SSE/TCP test helpers
// =============================================================================

fn mp3_is_strict_valid_utf8(s string) bool {
	n := s.len
	mut i := 0
	for i < n {
		b0 := s[i]
		if b0 < 0x80 {
			i++
			continue
		}
		if b0 >= 0xc2 && b0 <= 0xdf {
			if i + 1 >= n || (s[i + 1] & 0xc0) != 0x80 {
				return false
			}
			i += 2
			continue
		}
		if b0 >= 0xe0 && b0 <= 0xef {
			if i + 2 >= n {
				return false
			}
			b1 := s[i + 1]
			b2 := s[i + 2]
			ok_b1 := if b0 == 0xe0 {
				b1 >= 0xa0 && b1 <= 0xbf
			} else if b0 == 0xed {
				b1 >= 0x80 && b1 <= 0x9f
			} else {
				(b1 & 0xc0) == 0x80
			}
			if !ok_b1 || (b2 & 0xc0) != 0x80 {
				return false
			}
			i += 3
			continue
		}
		if b0 >= 0xf0 && b0 <= 0xf4 {
			if i + 3 >= n {
				return false
			}
			b1 := s[i + 1]
			b2 := s[i + 2]
			b3 := s[i + 3]
			ok_b1 := if b0 == 0xf0 {
				b1 >= 0x90 && b1 <= 0xbf
			} else if b0 == 0xf4 {
				b1 >= 0x80 && b1 <= 0x8f
			} else {
				(b1 & 0xc0) == 0x80
			}
			if !ok_b1 || (b2 & 0xc0) != 0x80 || (b3 & 0xc0) != 0x80 {
				return false
			}
			i += 4
			continue
		}
		return false
	}
	return true
}

struct Mp3LoopbackServer {
mut:
	listener &net.TcpListener
	addr     string
	stop_mu  sync.Mutex
	stopped  bool
	done     chan bool
}

fn mp3_start_loopback(mut h srv_http.Handler) &Mp3LoopbackServer {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen_tcp failed: ${err}') }
	addr := (ln.addr() or { panic('addr failed: ${err}') }).str()
	ready := chan bool{cap: 1}
	done := chan bool{cap: 1}
	mut srv := &Mp3LoopbackServer{
		listener: ln
		addr:     addr
		done:     done
	}
	h.ensure_callbacks_bound()
	mut inf_ptr := h.infra_st
	spawn fn [mut srv, mut inf_ptr, ready, done] () {
		mut wg := sync.new_waitgroup()
		ready <- true
		for {
			mut conn := srv.listener.accept() or {
				srv.stop_mu.@lock()
				is_stopped := srv.stopped
				srv.stop_mu.unlock()
				if is_stopped {
					break
				}
				continue
			}
			wg.add(1)
			spawn fn [mut inf_ptr, mut conn, mut wg] () {
				defer {
					wg.done()
				}
				infra.serve_tcp_conn(mut inf_ptr, mut conn)
			}()
		}
		wg.wait()
		done <- true
	}()
	_ = <-ready
	return srv
}

fn (mut s Mp3LoopbackServer) close() {
	s.stop_mu.@lock()
	s.stopped = true
	s.stop_mu.unlock()
	s.listener.close() or {}
	_ = <-s.done
}

fn mp3_decode_chunked_body(raw_chunked string) string {
	mut out := strings.new_builder(raw_chunked.len)
	mut pos := 0
	for pos < raw_chunked.len {
		crlf := raw_chunked.index_after('\r\n', pos) or { break }
		size_hex := raw_chunked[pos..crlf].all_before(';').trim_space()
		if size_hex.len == 0 {
			break
		}
		chunk_len := ('0x' + size_hex).int()
		if chunk_len <= 0 {
			break
		}
		data_start := crlf + 2
		data_end := data_start + chunk_len
		if data_end > raw_chunked.len {
			out.write_string(raw_chunked[data_start..])
			break
		}
		out.write_string(raw_chunked[data_start..data_end])
		pos = data_end + 2
	}
	return out.str()
}

fn mp3_http_post(addr string, path string, body string) (int, string, string) {
	mut cli := net.dial_tcp(addr) or { panic('dial_tcp(${addr}) failed: ${err}') }
	defer {
		cli.close() or {}
	}
	cli.set_read_timeout(5 * time.second)
	cli.set_write_timeout(5 * time.second)
	req := 'POST ${path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	cli.write_string(req) or { panic('write failed: ${err}') }
	mut out := []u8{}
	mut buf := []u8{len: 8192}
	for {
		n := cli.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		out << buf[..n]
	}
	raw := out.bytestr()
	sep := raw.index('\r\n\r\n') or { return 0, raw, '' }
	head := raw[..sep]
	mut resp_body := raw[sep + 4..]
	first_line := head.all_before('\r\n')
	parts := first_line.split(' ')
	status := if parts.len >= 2 { parts[1].int() } else { 0 }
	if head.to_lower().contains('transfer-encoding: chunked') {
		resp_body = mp3_decode_chunked_body(resp_body)
	}
	return status, head, resp_body
}

fn mp3_new_handler(infer_fn srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		max_seq_len: 4096
		page_size:   256
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn: infer_fn
	})
	return cs, h
}

fn mp3_post_req(path string, body string) http.Request {
	return http.Request{
		method: .post
		url:    path
		data:   body
	}
}

fn mp3_assert_sse_strict_utf8_and_json(sse_body string, label string) ([]map[string]json2.Any, bool) {
	assert mp3_is_strict_valid_utf8(sse_body), '${label}: raw SSE body contains invalid UTF-8 bytes'
	mut payloads := []map[string]json2.Any{}
	mut saw_done := false
	for raw_line in sse_body.split('\n') {
		line := raw_line.trim_right('\r')
		if !line.starts_with('data:') {
			continue
		}
		payload := line[5..].trim_space()
		if payload.len == 0 {
			continue
		}
		if payload == '[DONE]' {
			saw_done = true
			continue
		}
		assert mp3_is_strict_valid_utf8(payload), '${label}: SSE data payload contains invalid UTF-8 bytes'
		dec := json2.decode[json2.Any](payload) or {
			assert false, '${label}: SSE data payload failed json2.decode: ${err} | payload=${payload}'
			return payloads, saw_done
		}
		payloads << dec.as_map()
	}
	assert payloads.len > 0, '${label}: expected at least one SSE JSON data payload'
	return payloads, saw_done
}

// =============================================================================
// Proof 1: Non-User Role Visual Attachment Security Check (HTTP 400)
// =============================================================================

fn test_proof_non_user_role_visual_attachments_rejected_nonstream_and_stream() {
	mut infer_calls := i64(0)
	mut calls_ptr := &infer_calls
	counting_infer := fn [mut calls_ptr] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		stdatomic.add_i64(calls_ptr, 1)
		return srv_http.InferenceResult{
			chunks:            ['OK']
			completion_tokens: 1
			finish_reason:     'stop'
		}
	}
	_, mut h := mp3_new_handler(counting_infer)
	mut srv := mp3_start_loopback(mut h)
	defer {
		srv.close()
	}

	tiny_png := 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
	media_parts := [
		'{"type":"image_url","image_url":{"url":"${tiny_png}"}}',
		'{"type":"input_image","image_url":"${tiny_png}"}',
		'{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAIGZ0eXBpc29t"}}',
		'{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,UklGRg=="}}',
	]
	forbidden_roles := ['assistant', 'system', 'developer', 'tool', 'Assistant']

	for role in forbidden_roles {
		for part in media_parts {
			// Exact validate_vision.sh:822-830 pattern: forbidden role carries media, followed by user text.
			body_ns := '{"model":"test-model","temperature":0.0,"max_tokens":32,"stream":false,"messages":[{"role":"${role}","content":[${part}]},{"role":"user","content":"What do you see?"}]}'
			r_ns := h.handle(mp3_post_req('/v1/chat/completions', body_ns))
			assert r_ns.status_code == 400, 'non-stream role=${role} part=${part} expected 400, got ${r_ns.status_code}: ${r_ns.body}'
			assert mp3_is_strict_valid_utf8(r_ns.body)
			err_ns := (json2.decode[json2.Any](r_ns.body) or { panic('bad 400 JSON: ${r_ns.body}') }).as_map()['error']!.as_map()
			assert err_ns['code']!.str() == 'invalid_multimodal_role', 'unexpected error code: ${r_ns.body}'
			assert err_ns['message']!.str().contains('user role'), 'unexpected error msg: ${r_ns.body}'

			// In-process streaming path (handle_chat_completions with stream:true)
			body_st := '{"model":"test-model","temperature":0.0,"max_tokens":32,"stream":true,"messages":[{"role":"${role}","content":[${part}]},{"role":"user","content":"What do you see?"}]}'
			r_st := h.handle(mp3_post_req('/v1/chat/completions', body_st))
			assert r_st.status_code == 400, 'in-proc stream role=${role} part=${part} expected 400, got ${r_st.status_code}: ${r_st.body}'
			err_st := (json2.decode[json2.Any](r_st.body) or { panic('bad 400 JSON: ${r_st.body}') }).as_map()['error']!.as_map()
			assert err_st['code']!.str() == 'invalid_multimodal_role'

			// Live TCP SSE streaming path (stream_chat_completions_map via serve_tcp_conn)
			st_tcp, _, body_tcp := mp3_http_post(srv.addr, '/v1/chat/completions', body_st)
			assert st_tcp == 400, 'TCP stream role=${role} part=${part} expected 400, got ${st_tcp}: ${body_tcp}'
			assert mp3_is_strict_valid_utf8(body_tcp)
			err_tcp := (json2.decode[json2.Any](body_tcp) or { panic('bad TCP 400 JSON: ${body_tcp}') }).as_map()['error']!.as_map()
			assert err_tcp['code']!.str() == 'invalid_multimodal_role'
		}
	}
	// None of the rejected requests may reach inference.
	assert stdatomic.load_i64(&infer_calls) == 0, 'rejected role-media requests must never invoke inference'

	// User role visual attachments MUST be accepted by the validated parser.
	user_body := '{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"Inspect"},{"type":"image_url","image_url":{"url":"${tiny_png}"}},{"type":"input_image","image_url":"${tiny_png}"},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAIGZ0eXBpc29t"}}]}]}'
	user_map := (json2.decode[json2.Any](user_body) or { panic('${err}') }).as_map()
	user_msgs, user_media := infra.parse_messages_with_media_validated(user_map) or {
		assert false, 'user role visual attachments must be accepted, got error: ${err}'
		return
	}
	assert user_msgs.len == 1 && user_msgs[0].role == 'user'
	assert user_media.len == 3 // image_url + input_image + video_url

	// User role audio_url MUST fail closed with unsupported_feature.
	user_audio_body := '{"model":"test-model","messages":[{"role":"user","content":[{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,UklGRg=="}}]}]}'
	r_u_audio := h.handle(mp3_post_req('/v1/chat/completions', user_audio_body))
	assert r_u_audio.status_code == 400 && r_u_audio.body.contains('unsupported_feature'), 'user role audio_url must fail closed with unsupported_feature: ${r_u_audio.body}'

	// On /v1/chat/completions (non-stream + TCP stream), user-role image_url MUST pass the role gate
	// (no vision encoder is attached in CPU unit tests, so it reaches prepare_multimodal_tokens with invalid_multimodal_input, NOT invalid_multimodal_role).
	user_req_ns := '{"model":"test-model","stream":false,"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"${tiny_png}"}}]}]}'
	r_u_ns := h.handle(mp3_post_req('/v1/chat/completions', user_req_ns))
	assert !r_u_ns.body.contains('invalid_multimodal_role'), 'user role must not fail role security check: ${r_u_ns.body}'
	assert r_u_ns.body.contains('invalid_multimodal_input'), 'user role media should reach vision encoder check: ${r_u_ns.body}'

	user_req_st := '{"model":"test-model","stream":true,"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"${tiny_png}"}}]}]}'
	_, _, body_u_tcp := mp3_http_post(srv.addr, '/v1/chat/completions', user_req_st)
	assert !body_u_tcp.contains('invalid_multimodal_role'), 'TCP stream user role must not fail role security check: ${body_u_tcp}'
	assert body_u_tcp.contains('invalid_multimodal_input'), 'TCP stream user role media should reach vision encoder check: ${body_u_tcp}'

	// Text-only multi-role conversation (system + assistant + user) still succeeds with HTTP 200.
	ok_body := '{"model":"test-model","stream":false,"messages":[{"role":"system","content":"Be concise."},{"role":"assistant","content":[{"type":"text","text":"Prior reply."}]},{"role":"user","content":"Hello"}]}'
	r_ok := h.handle(mp3_post_req('/v1/chat/completions', ok_body))
	assert r_ok.status_code == 200, 'text-only multi-role request must succeed, got ${r_ok.status_code}: ${r_ok.body}'
	assert stdatomic.load_i64(&infer_calls) == 1
}

// =============================================================================
// Proof 2: Composed UTF-8 JSON Safety Across Chat, Responses, and Messages
// =============================================================================

fn mp3_mock_infer_dirty_utf8(prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	// Build raw byte chunks containing invalid UTF-8 sequences (0xf3, 0x80, truncated 3-byte 0xe2 0x88)
	// interleaved with valid multi-byte math UTF-8 (∫ω∞).
	mut think_bytes := '<think>math ∫ω∞ '.bytes()
	think_bytes << u8(0xf3)
	think_bytes << u8(0x80)
	think_bytes << ' mid '.bytes()
	think_bytes << u8(0xe2)
	think_bytes << u8(0x88)
	think_bytes << '</think>'.bytes()

	mut chunk1 := 'Result ∫ω∞ '.bytes()
	chunk1 << u8(0xf3)
	chunk1 << u8(0x80)
	chunk1 << ' tail'.bytes()

	mut chunk2 := ' + '.bytes()
	chunk2 << u8(0xe2)
	chunk2 << u8(0x88)
	chunk2 << ' ∫ω∞ end'.bytes()

	return srv_http.InferenceResult{
		chunks:            [
			think_bytes.bytestr(),
			chunk1.bytestr(),
			chunk2.bytestr(),
		]
		completion_tokens: 12
		accepted_draft:    4
		proposed_draft:    6
		finish_reason:     'stop'
	}
}

fn test_proof_composed_utf8_json_safety_across_all_endpoints() {
	_, mut h := mp3_new_handler(mp3_mock_infer_dirty_utf8)
	mut srv := mp3_start_loopback(mut h)
	defer {
		srv.close()
	}
	repl := [u8(0xef), 0xbf, 0xbd].bytestr() // U+FFFD

	// 1. /v1/chat/completions — non-streaming
	chat_ns_body := '{"model":"test-model","stream":false,"messages":[{"role":"user","content":"compute"}]}'
	r_chat_ns := h.handle(mp3_post_req('/v1/chat/completions', chat_ns_body))
	assert r_chat_ns.status_code == 200, 'chat non-stream failed: ${r_chat_ns.status_code} ${r_chat_ns.body}'
	assert mp3_is_strict_valid_utf8(r_chat_ns.body), 'chat non-stream body has invalid UTF-8'
	chat_ns_obj := (json2.decode[json2.Any](r_chat_ns.body) or { panic('chat non-stream JSON decode failed: ${err}') }).as_map()
	chat_msg := chat_ns_obj['choices']!.as_array()[0].as_map()['message']!.as_map()
	chat_content := chat_msg['content']!.str()
	chat_reason := chat_msg['reasoning_content']!.str()
	assert chat_content.contains('∫ω∞') && chat_content.contains(repl), 'chat non-stream content mismatch: ${chat_content}'
	assert chat_reason.contains('∫ω∞') && chat_reason.contains(repl), 'chat non-stream reasoning mismatch: ${chat_reason}'

	// 2. /v1/chat/completions — SSE streaming (in-process handler + live TCP loopback)
	chat_st_body := '{"model":"test-model","stream":true,"messages":[{"role":"user","content":"compute"}]}'
	r_chat_st := h.handle(mp3_post_req('/v1/chat/completions', chat_st_body))
	assert r_chat_st.status_code == 200
	chat_st_evts, chat_st_done := mp3_assert_sse_strict_utf8_and_json(r_chat_st.body, 'chat in-proc SSE')
	assert chat_st_done, 'chat in-proc SSE missing [DONE]'
	mut chat_st_acc := strings.new_builder(64)
	for evt in chat_st_evts {
		choices := (evt['choices'] or { json2.Any([]json2.Any{}) }).as_array()
		if choices.len > 0 {
			delta := (choices[0].as_map()['delta'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			if c := delta['content'] {
				chat_st_acc.write_string(c.str())
			}
		}
	}
	chat_st_joined := chat_st_acc.str()
	assert chat_st_joined.contains('∫ω∞') && chat_st_joined.contains(repl), 'chat in-proc SSE content: ${chat_st_joined}'

	st_chat_tcp, _, body_chat_tcp := mp3_http_post(srv.addr, '/v1/chat/completions', chat_st_body)
	assert st_chat_tcp == 200, 'chat TCP SSE failed: ${st_chat_tcp}'
	chat_tcp_evts, chat_tcp_done := mp3_assert_sse_strict_utf8_and_json(body_chat_tcp, 'chat TCP SSE')
	assert chat_tcp_done, 'chat TCP SSE missing [DONE]'
	mut chat_tcp_acc := strings.new_builder(64)
	for evt in chat_tcp_evts {
		choices := (evt['choices'] or { json2.Any([]json2.Any{}) }).as_array()
		if choices.len > 0 {
			delta := (choices[0].as_map()['delta'] or { json2.Any(map[string]json2.Any{}) }).as_map()
			if c := delta['content'] {
				chat_tcp_acc.write_string(c.str())
			}
		}
	}
	chat_tcp_joined := chat_tcp_acc.str()
	assert chat_tcp_joined.contains('∫ω∞') && chat_tcp_joined.contains(repl), 'chat TCP SSE content: ${chat_tcp_joined}'

	// 3. /v1/responses — non-streaming
	resp_ns_body := '{"model":"test-model","stream":false,"input":"compute"}'
	r_resp_ns := h.handle(mp3_post_req('/v1/responses', resp_ns_body))
	assert r_resp_ns.status_code == 200, 'responses non-stream failed: ${r_resp_ns.status_code} ${r_resp_ns.body}'
	assert mp3_is_strict_valid_utf8(r_resp_ns.body), 'responses non-stream body has invalid UTF-8'
	resp_ns_obj := (json2.decode[json2.Any](r_resp_ns.body) or { panic('responses non-stream JSON decode failed: ${err}') }).as_map()
	assert resp_ns_obj['status']!.str() == 'completed'
	assert r_resp_ns.body.contains('∫ω∞') && r_resp_ns.body.contains(repl), 'responses non-stream missing sanitized text'

	// 4. /v1/responses — SSE streaming (in-process handler + live TCP loopback)
	resp_st_body := '{"model":"test-model","stream":true,"input":"compute"}'
	r_resp_st := h.handle(mp3_post_req('/v1/responses', resp_st_body))
	assert r_resp_st.status_code == 200, 'responses in-proc SSE failed: ${r_resp_st.status_code}'
	_, _ = mp3_assert_sse_strict_utf8_and_json(r_resp_st.body, 'responses in-proc SSE')
	assert r_resp_st.body.contains('∫ω∞') && r_resp_st.body.contains(repl)

	st_resp_tcp, _, body_resp_tcp := mp3_http_post(srv.addr, '/v1/responses', resp_st_body)
	assert st_resp_tcp == 200, 'responses TCP SSE failed: ${st_resp_tcp}'
	_, _ = mp3_assert_sse_strict_utf8_and_json(body_resp_tcp, 'responses TCP SSE')
	assert body_resp_tcp.contains('∫ω∞') && body_resp_tcp.contains(repl)

	// 5. /v1/messages — non-streaming
	msg_ns_body := '{"model":"test-model","max_tokens":64,"stream":false,"messages":[{"role":"user","content":"compute"}]}'
	r_msg_ns := h.handle(mp3_post_req('/v1/messages', msg_ns_body))
	assert r_msg_ns.status_code == 200, 'messages non-stream failed: ${r_msg_ns.status_code} ${r_msg_ns.body}'
	assert mp3_is_strict_valid_utf8(r_msg_ns.body), 'messages non-stream body has invalid UTF-8'
	msg_ns_obj := (json2.decode[json2.Any](r_msg_ns.body) or { panic('messages non-stream JSON decode failed: ${err}') }).as_map()
	assert msg_ns_obj['type']!.str() == 'message'
	assert r_msg_ns.body.contains('∫ω∞') && r_msg_ns.body.contains(repl)

	// 6. /v1/messages — SSE streaming (in-process handler + live TCP loopback)
	msg_st_body := '{"model":"test-model","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"compute"}]}'
	r_msg_st := h.handle(mp3_post_req('/v1/messages', msg_st_body))
	assert r_msg_st.status_code == 200, 'messages in-proc SSE failed: ${r_msg_st.status_code}'
	_, _ = mp3_assert_sse_strict_utf8_and_json(r_msg_st.body, 'messages in-proc SSE')
	assert r_msg_st.body.contains('∫ω∞') && r_msg_st.body.contains(repl)

	st_msg_tcp, _, body_msg_tcp := mp3_http_post(srv.addr, '/v1/messages', msg_st_body)
	assert st_msg_tcp == 200, 'messages TCP SSE failed: ${st_msg_tcp}'
	_, _ = mp3_assert_sse_strict_utf8_and_json(body_msg_tcp, 'messages TCP SSE')
	assert body_msg_tcp.contains('∫ω∞') && body_msg_tcp.contains(repl)
}

// =============================================================================
// Proof 3: Structured Output json_schema Compilation, DoS Limits, Trie + Cache
// =============================================================================

fn test_proof_json_schema_bitmask_validation_and_limits() {
	schema := '{"type":"object","properties":{"status":{"type":"string"},"count":{"type":"integer"}},"required":["status","count"],"additionalProperties":false}'
	gbnf_src := grammar.compile_json_schema_to_gbnf_src(schema) or {
		panic('compile_json_schema_to_gbnf_src failed: ${err}')
	}
	assert gbnf_src.contains('root ::=')
	g := grammar.parse_gbnf(gbnf_src) or { panic('parse_gbnf failed: ${err}') }
	st := g.new_state()

	vocab := ['{', '}', '"status"', ':', '"ok"', ',', '"count"', '42', 'INVALID', ' ']
	trie := grammar.new_tokenizer_prefix_tree(vocab)
	vsig := grammar.compute_vocab_signature(vocab)
	gsig := grammar.gbnf_grammar_signature(&g)
	words1 := grammar.compile_gbnf_mask_words_cached(&g, st, &trie, vocab, gsig, vsig)
	assert words1.len > 0
	// '{' (id 0) and ' ' (id 9) must be allowed at root; 'INVALID' (id 8) must be masked out.
	assert (words1[0] & (u32(1) << 0)) != 0, 'opening brace must be allowed at JSON object root'
	assert (words1[0] & (u32(1) << 8)) == 0, 'INVALID token must be masked out at JSON object root'
	// Second lookup hits CrossGrammarMaskCache and returns identical bitmask.
	words2 := grammar.compile_gbnf_mask_words_cached(&g, st, &trie, vocab, gsig, vsig)
	assert words2 == words1

	// HTTP endpoint enforcement: >64 KiB, depth > 16, cyclic $ref, unsupported keyword -> 400.
	noop_infer := fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['{"count":1,"status":"ok"}']
			completion_tokens: 4
			finish_reason:     'stop'
		}
	}
	_, mut h := mp3_new_handler(noop_infer)

	// 1. Valid json_schema returns 200 on both OpenAI and Anthropic endpoints.
	ok_oai := '{"model":"test-model","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"res","strict":true,"schema":${schema}}}}'
	r_ok := h.handle(mp3_post_req('/v1/chat/completions', ok_oai))
	assert r_ok.status_code == 200, 'valid json_schema failed: ${r_ok.status_code} ${r_ok.body}'

	ok_anth := '{"model":"test-model","max_tokens":32,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"json_schema","schema":${schema}}}}'
	r_anth_ok := h.handle(mp3_post_req('/v1/messages', ok_anth))
	assert r_anth_ok.status_code == 200, 'valid anthropic output_config failed: ${r_anth_ok.status_code} ${r_anth_ok.body}'

	// 2. Payload > 64 KiB -> 400 OpenAI error envelope.
	big_pad := strings.repeat(`a`, 66000)
	big_schema := '{"type":"object","description":"${big_pad}"}'
	r_big := h.handle(mp3_post_req('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"big","schema":${big_schema}}}}'))
	assert r_big.status_code == 400, 'expected 400 for >64KiB schema, got ${r_big.status_code}'
	assert r_big.body.contains('grammar_limit_exceeded')

	// 3. Nesting depth > 16 -> 400 OpenAI error envelope.
	mut deep_sb := strings.new_builder(512)
	for _ in 0 .. 20 {
		deep_sb.write_string('{"type":"object","properties":{"a":')
	}
	deep_sb.write_string('{"type":"string"}')
	for _ in 0 .. 20 {
		deep_sb.write_string('}}')
	}
	r_deep := h.handle(mp3_post_req('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"deep","schema":${deep_sb.str()}}}}'))
	assert r_deep.status_code == 400, 'expected 400 for depth>16 schema, got ${r_deep.status_code}'
	assert r_deep.body.contains('grammar_limit_exceeded')

	// 4. Cyclic $ref -> 400 OpenAI error envelope (and 400 on Anthropic /v1/messages).
	cyc_schema := '{"\$defs":{"A":{"\$ref":"#/\$defs/B"},"B":{"\$ref":"#/\$defs/A"}},"\$ref":"#/\$defs/A"}'
	r_cyc := h.handle(mp3_post_req('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"cyc","schema":${cyc_schema}}}}'))
	assert r_cyc.status_code == 400, 'expected 400 for cyclic \$ref, got ${r_cyc.status_code}'
	assert r_cyc.body.contains('unsupported_field')

	r_anth_cyc := h.handle(mp3_post_req('/v1/messages', '{"model":"test-model","max_tokens":32,"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"json_schema","schema":${cyc_schema}}}}'))
	assert r_anth_cyc.status_code == 400, 'expected 400 for anthropic cyclic \$ref, got ${r_anth_cyc.status_code}'
}

// =============================================================================
// Proof 4: Spec-Safe Grammar Draft Filtering Keeps Speculation Active
// =============================================================================

fn test_proof_spec_safe_grammar_preserves_valid_draft_prefix() {
	schema := '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}'
	g := grammar.compile_json_schema_to_gbnf(schema) or { panic('${err}') }
	st := g.new_state()

	vocab := ['{', '"ok"', ':', 'true', '}', 'GARBAGE']
	// Draft proposes valid prefix `{"ok":true` followed by invalid `GARBAGE`.
	draft := [u32(0), u32(1), u32(2), u32(3), u32(5)]
	kept := srv_http.filter_draft_tokens_by_grammar(&g, st, draft, vocab)
	assert kept.len == 4, 'expected 4 valid grammar-conforming draft tokens, got ${kept.len}'
	assert kept == [u32(0), u32(1), u32(2), u32(3)]
}

// =============================================================================
// Proof 5: TriggerGrammarFsm Deferral, Speculative Rollback & UTF-8 Buffering
// =============================================================================

fn test_proof_trigger_grammar_fsm_rollback_and_utf8_buffering() {
	// Trigger sequence representing `</think>` as two token IDs [100, 101].
	mut tfsm := dfa.new_trigger_grammar_fsm([100, 101]) or { panic('${err}') }
	assert !tfsm.is_engaged()

	// Thinking tokens flow unconstrained before trigger closes.
	assert !tfsm.accept_token(10)
	assert !tfsm.accept_token(100) // partial match
	assert !tfsm.is_engaged()

	// Speculative draft straddles the trigger boundary: [101 (closes </think>), 200 (first grammar tok), 201 (second grammar tok)].
	assert !tfsm.accept_token(101) // trigger completes on this token; grammar not fed for trigger token itself
	assert tfsm.is_engaged()
	assert tfsm.accept_token(200) // fed to grammar (1)
	assert tfsm.accept_token(201) // fed to grammar (2)
	assert tfsm.grammar_tokens_fed == 2

	// Reject last 3 speculative tokens (straddling the trigger boundary) -> exact 2 grammar rollbacks, trigger disengages!
	gr_rb := tfsm.rollback(3) or { panic('rollback failed: ${err}') }
	assert gr_rb == 2, 'expected exactly 2 grammar rollbacks, got ${gr_rb}'
	assert !tfsm.is_engaged(), 'trigger must disengage after rolling back closing token'
	assert tfsm.grammar_tokens_fed == 0

	// Now commit trigger cleanly and verify UTF-8 multi-byte boundary buffering in GBNF.
	assert !tfsm.accept_token(101)
	assert tfsm.is_engaged()

	g := grammar.compile_json_schema_to_gbnf('{"type":"object","properties":{"s":{"type":"string"}},"required":["s"],"additionalProperties":false}') or {
		panic('${err}')
	}
	mut gst := g.new_state()
	mut utf8_buf := []u8{}
	assert srv_http.advance_gbnf_utf8_buffered(&g, mut gst, mut utf8_buf, '{"s":"'.bytes())
	assert utf8_buf.len == 0
	// Split 4-byte UTF-8 emoji U+1F600 (0xF0 0x9F 0x98 0x80) across two tokens.
	assert srv_http.advance_gbnf_utf8_buffered(&g, mut gst, mut utf8_buf, [u8(0xf0), u8(0x9f)])
	assert utf8_buf.len == 2, 'incomplete multi-byte UTF-8 must be held back in utf8_buf'
	assert srv_http.advance_gbnf_utf8_buffered(&g, mut gst, mut utf8_buf, [u8(0x98), u8(0x80), u8(`"`), u8(`}`)])
	assert utf8_buf.len == 0, 'completed UTF-8 sequence must flush cleanly'
	assert g.is_complete(gst), 'GBNF grammar must reach complete state after split UTF-8 string'
}

// =============================================================================
// Proof 6: Call Repair & Truncated <tool_call> JSON Recovery on max_tokens
// =============================================================================

fn psc_tool_parser_hooks() infra.ToolParserHooks {
	return infra.ToolParserHooks{
		repair_tool_call_fn:            fn (tc contracts.ParsedToolCall, offered_tools []tokenizer.ChatTool, recent_history []string) infra.ToolCallRepairResult {
			rep := parser.repair_tool_call(parser.ParsedToolCall{
				id:   tc.id
				name: tc.name
				args: tc.args.clone()
			}, offered_tools, recent_history)
			return infra.ToolCallRepairResult{
				name:     rep.name
				args:     rep.args.clone()
				call_id:  rep.call_id
				repaired: rep.repaired
				reason:   rep.reason
			}
		}
		normalize_tool_args_json_fn:    parser.normalize_tool_args_json
		recover_truncated_tool_call_fn: fn (raw string, offered []tokenizer.ChatTool, hist []string) infra.ToolCallRecovery {
			rec, pos := parser.recover_truncated_tool_call(raw, offered, hist)
			return infra.ToolCallRecovery{
				call:    rec
				tag_pos: pos
			}
		}
	}
}

fn test_proof_call_repair_recovers_truncated_tool_call_on_max_tokens() {
	hooks := psc_tool_parser_hooks()
	offered := [
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        'read_file'
				description: 'Read a file'
				parameters:  '{"type":"object","properties":{"file_path":{"type":"string"},"limit":{"type":"integer"}},"required":["file_path"]}'
			}
		},
	]
	// R3d safety: unbalanced truncated JSON must NOT be silently closed and executed.
	unbal_raw := 'Checking file...\n<tool_call>{"name":"raed_file","arguments":{"path":"/tmp/demo.txt","limit":10'
	tcs_unbal, _, rep_unbal := infra.finalize_tool_calls_with_repair_with_hooks(hooks, []parser.ParsedToolCall{},
		unbal_raw, 'length', offered, []string{})
	assert !rep_unbal && tcs_unbal.len == 0, 'expected unbalanced truncated tool_call to be rejected under R3d safety'

	// Balanced JSON missing only </tool_call> closer with misspelled tool name `raed_file` and synonym `path` -> `file_path`.
	trunc_raw := 'Checking file...\n<tool_call>{"name":"raed_file","arguments":{"path":"/tmp/demo.txt","limit":10}}'
	tcs, clean_content, repaired := infra.finalize_tool_calls_with_repair_with_hooks(hooks, []parser.ParsedToolCall{},
		trunc_raw, 'length', offered, []string{})
	assert repaired, 'expected balanced truncated-tag tool_call to be recovered and repaired'
	assert tcs.len == 1, 'expected 1 recovered tool call, got ${tcs.len}'
	assert tcs[0].name == 'read_file', 'expected repaired tool name read_file, got ${tcs[0].name}'
	assert (tcs[0].args['file_path'] or { '' }) == '/tmp/demo.txt', 'expected repaired arg file_path=/tmp/demo.txt'
	assert (tcs[0].args['limit'] or { '' }) == '10'
	assert clean_content == 'Checking file...', 'expected truncated tag stripped from content, got `${clean_content}`'
}

// =============================================================================
// Proof 7: Exact Next-Prompt-Token prompt_logprobs Gathering
// =============================================================================

fn test_proof_prompt_logprobs_exact_next_token_and_top_k() {
	// Prompt tokens [0, 2, 1]:
	// - Position 0 predicts token 2 (row_logits[0]): argmax is token 3 (logit 4.0), actual next token 2 has logit 1.0!
	// - Position 1 predicts token 1 (row_logits[1]): argmax is token 1 (logit 3.0), actual next token 1 has logit 3.0!
	prompt_ids := [u32(0), u32(2), u32(1)]
	row_logits := [
		[f32(0.0), f32(0.0), f32(1.0), f32(4.0)],
		[f32(0.0), f32(3.0), f32(0.0), f32(0.0)],
	]
	lps := srv_http.gather_prompt_logprobs_from_logits(prompt_ids, 0, row_logits, 2)
	assert lps.len == 3, 'expected 3 prompt_logprobs entries (null sentinel + 2 next tokens), got ${lps.len}'
	assert lps[0].token_id == u32(0)

	// Position 0 -> actual next prompt token is 2 (NOT argmax token 3!).
	assert lps[1].token_id == u32(2)
	assert lps[1].rank == 2, 'token 2 should have rank 2 behind argmax token 3, got ${lps[1].rank}'
	lse0 := math.log(math.exp(0.0) + math.exp(0.0) + math.exp(1.0) + math.exp(4.0))
	want_lp1 := f32(1.0 - lse0)
	assert math.abs(f64(lps[1].logprob - want_lp1)) < 1e-4, 'expected exact logprob ${want_lp1}, got ${lps[1].logprob}'
	assert lps[1].top_tokens.len == 2
	assert lps[1].top_tokens[0].token_id == u32(3) // argmax first
	assert lps[1].top_tokens[1].token_id == u32(2)

	// Position 1 -> actual next prompt token is 1 (matches argmax).
	assert lps[2].token_id == u32(1)
	assert lps[2].rank == 1
	lse1 := math.log(math.exp(0.0) + math.exp(3.0) + math.exp(0.0) + math.exp(0.0))
	want_lp2 := f32(3.0 - lse1)
	assert math.abs(f64(lps[2].logprob - want_lp2)) < 1e-4
}

// =============================================================================
// Proof 8: Strict /v1/decisions, Scoped Auth (read/inference/admin), cache_why
// =============================================================================

fn test_proof_strict_decisions_scoped_auth_and_cache_why() {
	mut scoped := security.new_scoped_api_key_store()
	scoped.register_key('read-secret-key', [.read], 'reader')
	scoped.register_key('infer-secret-key', [.inference], 'caller')
	scoped.register_key('admin-secret-key', [.admin], 'ops')

	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		max_seq_len: 4096
		page_size:   256
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		scoped_auth: scoped
		infer_fn:    fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{
				chunks:            ['Yes']
				completion_tokens: 1
				finish_reason:     'stop'
			}
		}
	})

	// Missing key -> 401
	r_no_auth := h.handle(http.Request{
		method: .get
		url:    '/v1/models'
	})
	assert r_no_auth.status_code == 401

	mut read_hdr := http.new_header()
	read_hdr.set(.authorization, 'Bearer read-secret-key')
	mut infer_hdr := http.new_header()
	infer_hdr.set(.authorization, 'Bearer infer-secret-key')
	mut admin_hdr := http.new_header()
	admin_hdr.set(.authorization, 'Bearer admin-secret-key')

	// Read key allowed on /v1/models (200), forbidden on /v1/chat/completions (403) and /admin/knobs (403).
	assert h.handle(http.Request{
		method: .get
		url:    '/v1/models'
		header: read_hdr
	}).status_code == 200
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: read_hdr
		data:   '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'
	}).status_code == 403
	assert h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: read_hdr
		data:   '{}'
	}).status_code == 403

	// Inference key allowed on /v1/chat/completions (200), forbidden on /admin/knobs (403).
	r_inf := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: infer_hdr
		data:   '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_inf.status_code == 200
	assert (r_inf.header.get_custom('X-ESV-Cache-Why') or { '' }).len > 0
	assert h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: infer_hdr
		data:   '{}'
	}).status_code == 403

	// Admin key allowed on /admin/knobs (200).
	assert h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: admin_hdr
	}).status_code == 200

	// Strict /v1/decisions rejects unknown top-level field with 400 unsupported_field.
	r_dec_bad := h.handle(http.Request{
		method: .post
		url:    '/v1/decisions'
		header: infer_hdr
		data:   '{"model":"test-model","input":"hello","bogus_field":123,"questions":[{"type":"predicate","instructions":"ok?"}]}'
	})
	assert r_dec_bad.status_code == 400 && r_dec_bad.body.contains('unsupported_field')

	// /v1/cache/peek emits cache_why and prompt_cache diagnostic fields.
	r_peek := h.handle(http.Request{
		method: .post
		url:    '/v1/cache/peek'
		header: read_hdr
		data:   '{"prompt":"hello world"}'
	})
	assert r_peek.status_code == 200
	assert r_peek.body.contains('"cache_why":"cold_miss"')
	assert r_peek.body.contains('"prompt_cache":{')
}
