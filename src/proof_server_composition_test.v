module main

import cognition
import config
import json2
import kv
import net
import net.http
import server
import strings
import sync
import sync.stdatomic
import time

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

fn mp3_start_loopback(mut h server.Handler) &Mp3LoopbackServer {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen_tcp failed: ${err}') }
	addr := (ln.addr() or { panic('addr failed: ${err}') }).str()
	ready := chan bool{cap: 1}
	done := chan bool{cap: 1}
	mut srv := &Mp3LoopbackServer{
		listener: ln
		addr:     addr
		done:     done
	}
	mut h_ptr := &h
	spawn fn [mut srv, mut h_ptr, ready, done] () {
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
			spawn fn [mut h_ptr, mut conn, mut wg] () {
				defer {
					wg.done()
				}
				server.serve_tcp_conn(mut h_ptr, mut conn)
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

fn mp3_new_handler(infer_fn server.InferenceHook) (&config.ConfigStore, server.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		max_seq_len: 4096
		page_size:   256
	})
	mut pt := kv.new_page_table(32, 256, true, true)
	h := server.new_handler(mut cs, mut pt, server.ServerOptions{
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
	counting_infer := fn [mut calls_ptr] (prompt_tokens []u32, params cognition.SamplerParams, loop_dec cognition.LoopDecision) server.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		stdatomic.add_i64(calls_ptr, 1)
		return server.InferenceResult{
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
	user_body := '{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"Inspect"},{"type":"image_url","image_url":{"url":"${tiny_png}"}},{"type":"input_image","image_url":"${tiny_png}"},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAIGZ0eXBpc29t"}},{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,UklGRg=="}}]}]}'
	user_map := (json2.decode[json2.Any](user_body) or { panic('${err}') }).as_map()
	user_msgs, user_media := server.parse_messages_with_media_validated(user_map) or {
		assert false, 'user role visual attachments must be accepted, got error: ${err}'
		return
	}
	assert user_msgs.len == 1 && user_msgs[0].role == 'user'
	assert user_media.len == 3 // image_url + input_image + video_url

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

fn mp3_mock_infer_dirty_utf8(prompt_tokens []u32, params cognition.SamplerParams, loop_dec cognition.LoopDecision) server.InferenceResult {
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

	return server.InferenceResult{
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
