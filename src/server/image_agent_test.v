// End-to-end tests for the Agentic Image Edit Session backend:
// multi-turn streaming thinking + tool-call loop against a local loopback
// mock SSE server (list_assets -> run_deterministic_ops -> inspect_result -> done),
// unknown-tool fail-closed rejection, ask_user pause/resume, commit accept/reject/revert,
// and max_turns / bounds enforcement.
module server

import config
import diffusion
import encoding.base64
import json2
import kv
import net
import net.http
import substrate
import sync
import time

fn agent_test_handler() (&config.ConfigStore, Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'test-model' })
	mut pt := kv.new_page_table(32, 256, true, true)
	return cs, new_handler(mut cs, mut pt, ServerOptions{})
}

struct MockAgentUpstreamState {
mut:
	mu        sync.Mutex
	turn_idx  int
	req_count int
	bodies    []string
	responses [][]string
}

fn make_agent_test_png_b64(w int, h int, r u8, g u8, b u8) string {
	mut rgba := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		rgba[i * 4] = r
		rgba[i * 4 + 1] = g
		rgba[i * 4 + 2] = b
		rgba[i * 4 + 3] = 255
	}
	png := diffusion.encode_png(rgba, w, h, 4) or { panic(err) }
	return base64.encode(png)
}

fn read_http_request_raw(mut conn net.TcpConn) string {
	conn.set_read_timeout(5 * time.second)
	mut buf := []u8{len: 8192}
	mut raw := ''
	mut content_len := -1
	mut hdr_end := -1
	for {
		n := conn.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		raw += buf[..n].bytestr()
		if hdr_end < 0 {
			if idx := raw.index('\r\n\r\n') {
				hdr_end = idx + 4
				for ln in raw[..idx].split('\r\n') {
					low := ln.to_lower()
					if low.starts_with('content-length:') {
						content_len = ln[15..].trim_space().int()
					}
				}
			}
		}
		if hdr_end >= 0 && (content_len < 0 || raw.len >= hdr_end + content_len) {
			break
		}
	}
	return raw
}

fn start_mock_agent_upstream(mut state MockAgentUpstreamState) (&net.TcpListener, int) {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := ln.addr() or { panic(err) }
	port := addr.port() or { panic(err) }
	spawn fn (mut listener net.TcpListener, mut st MockAgentUpstreamState) {
		for {
			mut c := listener.accept() or { break }
			raw := read_http_request_raw(mut c)
			mut body := ''
			if idx := raw.index('\r\n\r\n') {
				body = raw[idx + 4..]
			}
			st.mu.@lock()
			st.req_count++
			st.bodies << body
			idx := st.turn_idx
			st.turn_idx++
			chunks := if idx < st.responses.len { st.responses[idx] } else { []string{} }
			st.mu.unlock()
			c.write_string('HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n') or {
				c.close() or {}
				continue
			}
			for ch in chunks {
				c.write_string('data: ${ch}\n\n') or { break }
			}
			c.write_string('data: [DONE]\n\n') or {}
			c.close() or {}
		}
	}(mut ln, mut state)
	return ln, port
}

fn open_loopback_conn_pair() (&net.TcpListener, &net.TcpConn, &net.TcpConn) {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := ln.addr() or { panic(err) }
	port := addr.port() or { panic(err) }
	ch := chan &net.TcpConn{cap: 1}
	spawn fn (mut listener net.TcpListener, out chan &net.TcpConn) {
		c := listener.accept() or { return }
		out <- c
	}(mut ln, ch)
	mut client := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	server_conn := <-ch
	return ln, server_conn, client
}

fn read_all_conn(mut conn net.TcpConn) string {
	conn.set_read_timeout(5 * time.second)
	mut buf := []u8{len: 8192}
	mut out := ''
	for {
		n := conn.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		out += buf[..n].bytestr()
	}
	return out
}

fn test_agent_bounds_and_sanitization() {
	assert clamp_agent_max_turns(0) == 12
	assert clamp_agent_max_turns(-5) == 12
	assert clamp_agent_max_turns(5) == 5
	assert clamp_agent_max_turns(99) == 20
	assert normalize_reasoning_effort('low') == 'low'
	assert normalize_reasoning_effort('HIGH') == 'high'
	assert normalize_reasoning_effort('none') == 'medium'
	assert normalize_reasoning_effort('') == 'medium'
	assert sanitize_agent_session_id('sess_01-ok.a') == 'sess_01-ok.a'
	assert sanitize_agent_session_id('bad/id;rm').contains('/') == false
}

fn test_agent_multiturn_thinking_and_tools_loopback() {
	mut mock := &MockAgentUpstreamState{
		responses: [
			[
				'{"choices":[{"delta":{"reasoning_content":"First inspect assets."},"finish_reason":null}]}',
				'{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"list_assets","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}',
			],
			[
				'{"choices":[{"delta":{"reasoning_content":"Now brighten image."},"finish_reason":null}]}',
				'{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"run_deterministic_ops","arguments":"{\\"label\\":\\"Bright\\",\\"ops\\":[{\\"op\\":\\"tone.hsl\\",\\"lightness\\":0.2}]}"}}]},"finish_reason":"tool_calls"}]}',
			],
			[
				'{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c3","function":{"name":"inspect_result","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}',
			],
			[
				'{"choices":[{"delta":{"content":"Done brightening the canvas."},"finish_reason":"stop"}]}',
			],
		]
	}
	mut up_ln, up_port := start_mock_agent_upstream(mut mock)
	defer {
		up_ln.close() or {}
	}
	configure_prompt_assist_with_policy('http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-thinker',
		'', '127.0.0.0/8') or { panic(err) }

	_, mut h := agent_test_handler()
	img_b64 := make_agent_test_png_b64(16, 16, 80, 90, 100)
	req_json := '{"session_id":"sess_multi_1","instruction":"Brighten slightly","image_b64":"${img_b64}","reasoning_effort":"high","max_turns":25}'
	req_map := decode_json_object(req_json) or { panic(err) }

	mut pair_ln, mut server_conn, mut client_conn := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		client_conn.close() or {}
	}
	h.stream_image_agent_edit_map(req_map, 'req_agent_1', mut server_conn)
	server_conn.close() or {}

	raw_sse := read_all_conn(mut client_conn)
	assert raw_sse.contains('event: session')
	assert raw_sse.contains('"max_turns":20')
	assert raw_sse.contains('event: thinking')
	assert raw_sse.contains('First inspect assets.')
	assert raw_sse.contains('event: tool_start')
	assert raw_sse.contains('"tool":"list_assets"')
	assert raw_sse.contains('"tool":"run_deterministic_ops"')
	assert raw_sse.contains('event: staged_layer')
	assert raw_sse.contains('"layer_id":"S1"')
	assert raw_sse.contains('"tool":"inspect_result"')
	assert raw_sse.contains('event: message')
	assert raw_sse.contains('Done brightening the canvas.')
	assert raw_sse.contains('event: done')
	assert raw_sse.contains('"status":"completed"')
	assert raw_sse.contains('"turns_used":4')

	// Upstream must have received real thinking request (not reasoning_effort:none).
	mock.mu.@lock()
	first_body := if mock.bodies.len > 0 { mock.bodies[0] } else { '' }
	mock.mu.unlock()
	assert first_body.contains('"reasoning_effort":"high"')
	assert !first_body.contains('"reasoning_effort":"none"')
	assert first_body.contains('"parallel_tool_calls":false')

	// Verify commit endpoint: accept S1.
	accept_resp := h.handle_image_agent_commit(http.Request{
		method: .post
		data:   '{"session_id":"sess_multi_1","action":"accept","layer_id":"S1"}'
	})
	assert accept_resp.status_code == 200
	am := decode_json_object(accept_resp.body) or { panic(err) }
	assert (am['ok'] or { json2.Any(false) }).bool() == true
	assert (am['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (am['png_b64'] or { json2.Any('') }).str().len > 0
}

fn test_agent_unknown_tool_rejected_and_commit_reject_revert() {
	mut s := ImageAgentSession{
		session_id:  'sess_unk_1'
		base_width:  8
		base_height: 8
	}
	img_b64 := make_agent_test_png_b64(8, 8, 50, 50, 50)
	px := decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	s.base_image_b64 = img_b64
	s.base_rgba = to_rgba_u8(px) or { panic(err) }

	out := execute_agent_tool_call(mut s, 'shell_exec', '{"cmd":"id"}', get_image_interrupt_epoch())
	assert out.ok == false
	assert out.error_code == 'unknown_tool'
	assert out.result_json.contains('"unknown_tool"')

	// Stage two layers via deterministic ops and test reject + revert via commit handler.
	mut store := unsafe { global_image_agent_store }
	mut sess := store.acquire_or_create('sess_commit_1', time.now().unix_milli()) or {
		panic(err)
	}
	defer {
		store.release('sess_commit_1', time.now().unix_milli())
	}
	sess.base_image_b64 = img_b64
	sess.base_width = 8
	sess.base_height = 8
	sess.base_rgba = s.base_rgba.clone()
	o1 := execute_agent_tool_call(mut sess, 'run_deterministic_ops',
		'{"label":"Op1","ops":[{"op":"tone.hsl","lightness":0.1}]}', get_image_interrupt_epoch())
	o2 := execute_agent_tool_call(mut sess, 'run_deterministic_ops',
		'{"label":"Op2","ops":[{"op":"tone.hsl","lightness":0.2}]}', get_image_interrupt_epoch())
	assert o1.ok && o2.ok
	assert sess.staged.len == 2

	_, mut h := agent_test_handler()
	rej_resp := h.handle_image_agent_commit(http.Request{
		method: .post
		data:   '{"session_id":"sess_commit_1","action":"reject","layer_id":"S1"}'
	})
	assert rej_resp.status_code == 200
	assert rej_resp.body.contains('"removed":"S1"')
	assert sess.staged.len == 1

	rev_resp := h.handle_image_agent_commit(http.Request{
		method: .post
		data:   '{"session_id":"sess_commit_1","action":"revert"}'
	})
	assert rev_resp.status_code == 200
	assert rev_resp.body.contains('"reverted":true')
	assert sess.staged.len == 0
}

fn test_agent_ask_user_pause_and_resume() {
	mut mock := &MockAgentUpstreamState{
		responses: [
			[
				'{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"q1","function":{"name":"ask_user","arguments":"{\\"question\\":\\"Warm or cool grade?\\",\\"options\\":[\\"Warm\\",\\"Cool\\"],\\"allow_free_text\\":true}"}}]},"finish_reason":"tool_calls"}]}',
			],
			[
				'{"choices":[{"delta":{"content":"Applying warm grade now."},"finish_reason":"stop"}]}',
			],
		]
	}
	mut up_ln, up_port := start_mock_agent_upstream(mut mock)
	defer {
		up_ln.close() or {}
	}
	configure_prompt_assist_with_policy('http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-ask',
		'', '127.0.0.0/8') or { panic(err) }

	_, mut h := agent_test_handler()
	img_b64 := make_agent_test_png_b64(8, 8, 100, 100, 100)

	// Turn 1: agent emits ask_user and pauses in waiting_user.
	mut pair_ln1, mut srv1, mut cli1 := open_loopback_conn_pair()
	defer {
		pair_ln1.close() or {}
		cli1.close() or {}
	}
	m1 := decode_json_object('{"session_id":"sess_ask_1","instruction":"Grade this photo","image_b64":"${img_b64}"}') or {
		panic(err)
	}
	h.stream_image_agent_edit_map(m1, 'req_ask_1', mut srv1)
	srv1.close() or {}
	sse1 := read_all_conn(mut cli1)
	assert sse1.contains('event: ask_user')
	assert sse1.contains('Warm or cool grade?')
	assert sse1.contains('"status":"waiting_user"')

	// Turn 2: resume with user_reply.
	mut pair_ln2, mut srv2, mut cli2 := open_loopback_conn_pair()
	defer {
		pair_ln2.close() or {}
		cli2.close() or {}
	}
	m2 := decode_json_object('{"session_id":"sess_ask_1","user_reply":"Warm"}') or { panic(err) }
	h.stream_image_agent_edit_map(m2, 'req_ask_2', mut srv2)
	srv2.close() or {}
	sse2 := read_all_conn(mut cli2)
	assert sse2.contains('Applying warm grade now.')
	assert sse2.contains('"status":"completed"')
}

fn is_valid_hex_chunk_prefix(body string) bool {
	nl := body.index('\r\n') or { return false }
	if nl == 0 {
		return false
	}
	for ch in body[..nl].bytes() {
		if !((ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`) || (ch >= `A` && ch <= `F`)) {
			return false
		}
	}
	return true
}

fn test_agent_chunked_sse_framing_and_upstream_eof() {
	// Verify downstream HTTP/1.1 chunked SSE framing: hex chunk-size prefix + \r\n ... 0\r\n\r\n.
	mut up_ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		up_ln.close() or {}
	}
	addr := up_ln.addr() or { panic(err) }
	up_port := addr.port() or { panic(err) }
	done_ch := chan bool{cap: 1}
	spawn fn (mut listener net.TcpListener, done chan bool) {
		mut c := listener.accept() or { return }
		_ = read_http_request_raw(mut c)
		chunk1 := 'data: {"choices":[{"delta":{"content":"chunked-ok"},"finish_reason":"stop"}]}\n\n'
		chunk2 := 'data: [DONE]\n\n'
		wire := 'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n' +
			'${chunk1.len:x}\r\n${chunk1}\r\n' + '${chunk2.len:x}\r\n${chunk2}\r\n' + '0\r\n\r\n'
		c.write_string(wire) or {}
		// Intentionally hold socket open briefly without closing to prove client breaks on 0\r\n\r\n.
		_ = <-done
		c.close() or {}
	}(mut up_ln, done_ch)
	defer {
		done_ch <- true
	}

	configure_prompt_assist_with_policy('http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-chunk',
		'', '127.0.0.0/8') or { panic(err) }
	_, mut h := agent_test_handler()
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		cli.close() or {}
	}
	t0 := time.sys_mono_now()
	m := decode_json_object('{"session_id":"sess_chunk_1","instruction":"Hi"}') or { panic(err) }
	h.stream_image_agent_edit_map(m, 'req_chunk_1', mut srv)
	elapsed_ms := (time.sys_mono_now() - t0) / 1_000_000
	srv.close() or {}
	raw := read_all_conn(mut cli)
	hdr_end := raw.index('\r\n\r\n') or {
		assert false, 'missing HTTP header terminator'
		return
	}
	hdr := raw[..hdr_end]
	body := raw[hdr_end + 4..]
	assert hdr.to_lower().contains('transfer-encoding: chunked')
	assert is_valid_hex_chunk_prefix(body)
	assert body.ends_with('0\r\n\r\n')
	assert body.contains('chunked-ok'), 'unexpected body: ${body}'
	assert elapsed_ms < 5000
}

fn test_agent_inflight_session_lru_protection() {
	mut store := ImageAgentSessionStore{}
	now := time.now().unix_milli()
	// Acquire all slots as in-flight.
	for i := 0; i < image_agent_max_sessions; i++ {
		_ = store.acquire_or_create('busy_${i}', now + i64(i)) or { panic(err) }
	}
	// When every slot is in_flight, creating a new session must fail with session_store_busy.
	mut got_busy := false
	_ = store.acquire_or_create('overflow_1', now + 100) or {
		got_busy = err.msg() == 'session_store_busy'
		&ImageAgentSession{}
	}
	assert got_busy

	// Release slot 1 (not oldest slot 0): LRU eviction MUST skip busy_0 and evict busy_1.
	store.release('busy_1', now + 101)
	_ = store.acquire_or_create('new_ok', now + 102) or { panic(err) }
	store.mu.@lock()
	has_busy0 := 'busy_0' in store.sessions
	has_busy1 := 'busy_1' in store.sessions
	has_new := 'new_ok' in store.sessions
	store.mu.unlock()
	assert has_busy0 == true
	assert has_busy1 == false
	assert has_new == true
}

fn test_agent_message_trim_never_starts_on_tool() {
	mut s := ImageAgentSession{
		session_id: 'sess_trim_1'
	}
	for i := 0; i < 30; i++ {
		s.messages << ImageAgentMessage{
			role:    'user'
			content: 'u${i}'
		}
		s.messages << ImageAgentMessage{
			role:       'assistant'
			tool_calls: [ImageAgentToolCall{
				id:        'c${i}'
				name:      'list_assets'
				arguments: '{}'
			}]
		}
		s.messages << ImageAgentMessage{
			role:         'tool'
			tool_call_id: 'c${i}'
			content:      '{"ok":true}'
		}
	}
	assert s.messages.len == 90
	trim_agent_messages_locked(mut s)
	assert s.messages.len <= image_agent_max_messages
	assert s.messages.len > 0
	assert s.messages[0].role == 'user'
	assert s.messages[0].role != 'tool'
}

fn test_agent_control_studio_allowlist_and_ui_action_sse() {
	mut s := ImageAgentSession{
		session_id: 'sess_ui_1'
	}
	// Reject unknown UI action.
	bad := execute_agent_tool_call(mut s, 'control_studio', '{"action":"exec_js"}', get_image_interrupt_epoch())
	assert bad.ok == false
	assert bad.error_code == 'invalid_ui_action'

	// Emit allowlisted UI action through full SSE loop.
	mut mock := &MockAgentUpstreamState{
		responses: [
			[
				'{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"u1","function":{"name":"control_studio","arguments":"{\\"action\\":\\"set_params\\",\\"params\\":{\\"steps\\":24,\\"cfg_scale\\":6.5}}"}}]},"finish_reason":"tool_calls"}]}',
			],
			[
				'{"choices":[{"delta":{"content":"Updated studio parameters."},"finish_reason":"stop"}]}',
			],
		]
	}
	mut up_ln, up_port := start_mock_agent_upstream(mut mock)
	defer {
		up_ln.close() or {}
	}
	configure_prompt_assist_with_policy('http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-ui',
		'', '127.0.0.0/8') or { panic(err) }
	_, mut h := agent_test_handler()
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		cli.close() or {}
	}
	m := decode_json_object('{"session_id":"sess_ui_sse","instruction":"Set steps to 24"}') or {
		panic(err)
	}
	h.stream_image_agent_edit_map(m, 'req_ui_1', mut srv)
	srv.close() or {}
	sse := read_all_conn(mut cli)
	assert sse.contains('event: ui_action')
	assert sse.contains('"action":"set_params"')
	assert sse.contains('"summary":"control_studio: set_params"')
	assert sse.contains('"status":"completed"')
}

fn test_agent_accept_promotes_working_image_and_reclaims_bytes() {
	mut store := unsafe { global_image_agent_store }
	mut sess := store.acquire_or_create('sess_promote_1', time.now().unix_milli()) or {
		panic(err)
	}
	defer {
		store.release('sess_promote_1', time.now().unix_milli())
	}
	img_b64 := make_agent_test_png_b64(8, 8, 40, 40, 40)
	px := decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	sess.mu.@lock()
	sess.base_image_b64 = img_b64
	sess.base_width = 8
	sess.base_height = 8
	sess.base_rgba = to_rgba_u8(px) or { panic(err) }
	sess.mu.unlock()

	// Stage a 16x16 upscaled layer via run_upscale_detail.
	up := execute_agent_tool_call(mut sess, 'run_upscale_detail',
		'{"scale":2,"resampler":"bicubic","cas_amount":0.25,"grain_intensity":0.05,"grain_saturation_mix":0.4,"grain_seed":7}',
		get_image_interrupt_epoch())
	assert up.ok == true
	assert sess.staged_bytes > 0

	// Reject out-of-range cas_amount fail-fast.
	bad_cas := execute_agent_tool_call(mut sess, 'run_upscale_detail', '{"scale":1,"cas_amount":2.5}',
		get_image_interrupt_epoch())
	assert bad_cas.ok == false
	assert bad_cas.error_code == 'invalid_cas_amount'

	// Accept S1: must promote base dims to 16x16 and reclaim staged_bytes.
	_, mut h := agent_test_handler()
	resp := h.handle_image_agent_commit(http.Request{
		method: .post
		data:   '{"session_id":"sess_promote_1","action":"accept","layer_id":"S1"}'
	})
	assert resp.status_code == 200
	sess.mu.@lock()
	assert sess.base_width == 16
	assert sess.base_height == 16
	assert sess.staged_bytes == 0
	assert sess.staged[0].committed == true
	assert sess.staged[0].png_b64 == ''
	sess.mu.unlock()
}

fn test_agent_ask_user_mid_batch_deferred_placeholders_and_auth_routes() {
	mut mock := &MockAgentUpstreamState{
		responses: [
			[
				'{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"ask1","function":{"name":"ask_user","arguments":"{\\"question\\":\\"Proceed?\\",\\"options\\":[\\"Yes\\",\\"No\\"]}"}},{"index":1,"id":"after1","function":{"name":"list_assets","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}',
			],
		]
	}
	mut up_ln, up_port := start_mock_agent_upstream(mut mock)
	defer {
		up_ln.close() or {}
	}
	configure_prompt_assist_with_policy('http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-mid',
		'', '127.0.0.0/8') or { panic(err) }
	_, mut h := agent_test_handler()
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		cli.close() or {}
	}
	m := decode_json_object('{"session_id":"sess_mid_ask","instruction":"Do two things"}') or {
		panic(err)
	}
	h.stream_image_agent_edit_map(m, 'req_mid_1', mut srv)
	srv.close() or {}
	_ = read_all_conn(mut cli)

	mut store := unsafe { global_image_agent_store }
	mut sess := store.get('sess_mid_ask', time.now().unix_milli()) or { panic('session missing') }
	mut saw_deferred := false
	sess.mu.@lock()
	for msg in sess.messages {
		if msg.role == 'tool' && msg.tool_call_id == 'after1'
			&& msg.content.contains('deferred_waiting_user') {
			saw_deferred = true
		}
	}
	sess.mu.unlock()
	assert saw_deferred == true

	// Auth scope & invalid JSON SSE routing.
	assert substrate.required_scope_for_route('POST', '/v1/image/agent/edit') == .inference
	assert substrate.required_scope_for_route('POST', '/v1/image/agent/commit') == .inference
	is_sse, bad_map := detect_streaming_sse_request(http.Request{
		method: .post
		data:   '{not-json'
	}, '/v1/image/agent/edit')
	assert is_sse == true
	assert (bad_map['__es_invalid_json'] or { json2.Any(false) }).bool() == true
}
