// End-to-end tests for the Agentic Image Edit Session backend:
// multi-turn streaming thinking + tool-call loop against a local loopback
// mock SSE server (list_assets -> run_deterministic_ops -> inspect_result -> done),
// unknown-tool fail-closed rejection, ask_user pause/resume, commit accept/reject/revert,
// and max_turns / bounds enforcement.
module integration

import config
import diffusion.core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import net
import net.http
import strings
import server.image_routes
import server.prompt_assist
import server.security
import sync
import time
import kv.core as kv_core
import server.http as srv_http
import server.image_agent
import server.image_agent.critic
import server.infra
import server.web_tools

fn agent_test_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'test-model' })
	mut pt := kv_core.new_page_table(32, 256, true, true)
	return cs, srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
}
struct MockAgentUpstreamState {
mut:
	mu        sync.Mutex
	turn_idx  int
	req_count int
	bodies    []string
	responses [][]string
	stop      bool
	port      int
	done_ch   chan bool = chan bool{cap: 1}
}
fn make_agent_test_png_b64(w int, h int, r u8, g u8, b u8) string {
	mut rgba := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		rgba[i * 4] = r
		rgba[i * 4 + 1] = g
		rgba[i * 4 + 2] = b
		rgba[i * 4 + 3] = 255
	}
	png := imaging.encode_png(rgba, w, h, 4) or { panic(err) }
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
	state.mu.@lock()
	state.stop = false
	state.port = port
	state.mu.unlock()
	spawn fn (mut listener net.TcpListener, mut st MockAgentUpstreamState) {
		defer {
			listener.close() or {}
			st.done_ch <- true
		}
		for {
			st.mu.@lock()
			should_stop := st.stop
			st.mu.unlock()
			if should_stop {
				break
			}
			mut c := listener.accept() or { break }
			st.mu.@lock()
			stopped_after := st.stop
			st.mu.unlock()
			if stopped_after {
				c.close() or {}
				break
			}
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
fn stop_mock_agent_upstream(mut state MockAgentUpstreamState) {
	state.mu.@lock()
	if state.stop {
		state.mu.unlock()
		return
	}
	state.stop = true
	port := state.port
	state.mu.unlock()
	// Wake the blocked accept() immediately without closing the fd from another thread.
	if port > 0 {
		if mut wake := net.dial_tcp('127.0.0.1:${port}') {
			wake.close() or {}
		}
	}
	_ = <-state.done_ch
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
	_, up_port := start_mock_agent_upstream(mut mock)
	defer {
		stop_mock_agent_upstream(mut mock)
	}
	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-thinker',
		'', '127.0.0.0/8') or { panic(err) }
	img_b64 := make_agent_test_png_b64(16, 16, 80, 90, 100)
	req_json := '{"session_id":"sess_multi_1","instruction":"Brighten slightly","image_b64":"${img_b64}","reasoning_effort":"high","max_turns":25}'
	req_map := infra.decode_json_object(req_json) or { panic(err) }

	mut pair_ln, mut server_conn, mut client_conn := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		client_conn.close() or {}
	}
	h.image_agent_st.stream_image_agent_edit_map(req_map, 'req_agent_1', mut server_conn)
	server_conn.close() or {}

	raw_sse := read_all_conn(mut client_conn)
	assert raw_sse.contains('event: session')
	assert raw_sse.contains('"max_turns":25')
	assert raw_sse.contains('event: thinking')
	assert raw_sse.contains('First inspect assets.')
	assert raw_sse.contains('event: tool_start')
	assert raw_sse.contains('"tool":"list_assets"')
	assert raw_sse.contains('"tool":"run_deterministic_ops"')
	assert raw_sse.contains('event: staged_layer')
	assert raw_sse.contains('"layer_id":"S1"')
	assert raw_sse.contains('"kind":"image"')
	assert raw_sse.contains('"png_b64":')
	assert raw_sse.contains('"tool":"inspect_result"')
	assert raw_sse.contains('event: message')
	assert raw_sse.contains('Done brightening the canvas.')
	assert raw_sse.contains('event: done')
	assert raw_sse.contains('"status":"completed"')
	assert raw_sse.contains('"turns_used":4')

	// Upstream must have received real thinking request (not reasoning_effort:none)
	// and real Turn 1 image_url vision attachment alongside the instruction.
	mock.mu.@lock()
	bodies := mock.bodies.clone()
	mock.mu.unlock()
	first_body := if bodies.len > 0 { bodies[0] } else { '' }
	assert first_body.contains('"reasoning_effort":"high"')
	assert !first_body.contains('"reasoning_effort":"none"')
	assert first_body.contains('"parallel_tool_calls":true')
	assert first_body.contains('"type":"image_url"')
	assert first_body.contains('data:image/png;base64,')

	// Turn 3 (index 2) must carry S1 visual preview in a role:"user" message strictly AFTER role:"tool".
	assert bodies.len >= 4
	t3_obj := infra.decode_json_object(bodies[2]) or { panic(err) }
	t3_msgs := (t3_obj['messages'] or { panic('missing messages') }).as_array()
	mut c2_tool_idx := -1
	mut preview_user_idx := -1
	for i, msg_any in t3_msgs {
		mm := msg_any.as_map()
		role := (mm['role'] or { json2.Any('') }).str()
		if role == 'tool' && (mm['tool_call_id'] or { json2.Any('') }).str() == 'c2' {
			c2_tool_idx = i
		}
		if i > c2_tool_idx && c2_tool_idx >= 0 && role == 'user' {
			c_any := mm['content'] or { json2.Any('') }
			if c_any is []json2.Any {
				for part in c_any.as_array() {
					if part is map[string]json2.Any
						&& (part.as_map()['type'] or { json2.Any('') }).str() == 'image_url' {
						preview_user_idx = i
					}
				}
			}
		}
	}
	assert c2_tool_idx >= 0
	assert preview_user_idx == c2_tool_idx + 1

	// Turn 4 (index 3) deduplicates repeated original_thumb_b64 from inspect_result and caps frames.
	t4_img_count := bodies[3].count('"type":"image_url"')
	assert t4_img_count == 3 && t4_img_count <= critic.image_agent_max_kept_vision_frames
	assert bodies[3].contains('LATEST current image (S1')

	// Verify stateless commit endpoint: accept S1.
	accept_resp := h.image_agent_st.handle_image_agent_commit(http.Request{
		method: .post
		data:   '{"session_id":"sess_multi_1","action":"accept","layer_id":"S1"}'
	})
	assert accept_resp.status_code == 200
	am := infra.decode_json_object(accept_resp.body) or { panic(err) }
	assert (am['ok'] or { json2.Any(false) }).bool() == true
	assert (am['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (am['kind'] or { json2.Any('') }).str() == 'image'
	assert (am['stateless'] or { json2.Any(false) }).bool() == true
}

fn test_agent_unknown_tool_rejected_and_commit_reject_revert() {
	mut s := image_agent.ImageAgentSession{
		session_id:  'sess_unk_1'
		base_width:  8
		base_height: 8
	}
	img_b64 := make_agent_test_png_b64(8, 8, 50, 50, 50)
	px := image_routes.decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	s.base_image_b64 = img_b64
	s.base_rgba = image_routes.to_rgba_u8(px) or { panic(err) }

	out := execute_agent_tool_call(mut s, 'shell_exec', '{"cmd":"id"}', ia_test_epoch())
	assert out.ok == false
	assert out.error_code == 'unknown_tool'
	assert out.result_json.contains('"unknown_tool"')

	// Stage two layers locally via deterministic ops, then test stateless reject + revert acks.
	mut sess := image_agent.ImageAgentSession{
		session_id:     'sess_commit_1'
		base_image_b64: img_b64
		base_width:     8
		base_height:    8
		base_rgba:      s.base_rgba.clone()
	}
	o1 := execute_agent_tool_call(mut sess, 'run_deterministic_ops',
		'{"label":"Op1","ops":[{"op":"tone.hsl","lightness":0.1}]}', ia_test_epoch())
	o2 := execute_agent_tool_call(mut sess, 'run_deterministic_ops',
		'{"label":"Op2","ops":[{"op":"tone.hsl","lightness":0.2}]}', ia_test_epoch())
	assert o1.ok && o2.ok
	assert sess.staged.len == 2

	_, mut h := agent_test_handler()
	rej_resp := h.image_agent_st.handle_image_agent_commit(http.Request{
		method: .post
		data:   '{"session_id":"sess_commit_1","action":"reject","layer_id":"S1"}'
	})
	assert rej_resp.status_code == 200
	assert rej_resp.body.contains('"removed":true')
	assert rej_resp.body.contains('"layer_id":"S1"')
	assert rej_resp.body.contains('"kind":"image"')
	assert rej_resp.body.contains('"stateless":true')

	rev_resp := h.image_agent_st.handle_image_agent_commit(http.Request{
		method: .post
		data:   '{"session_id":"sess_commit_1","action":"revert"}'
	})
	assert rev_resp.status_code == 200
	assert rev_resp.body.contains('"reverted":true')
	assert rev_resp.body.contains('"kind":"image"')
	assert rev_resp.body.contains('"stateless":true')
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
	_, up_port := start_mock_agent_upstream(mut mock)
	defer {
		stop_mock_agent_upstream(mut mock)
	}
	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-ask',
		'', '127.0.0.0/8') or { panic(err) }
	img_b64 := make_agent_test_png_b64(8, 8, 100, 100, 100)

	// Turn 1: agent emits ask_user and pauses in waiting_user.
	mut pair_ln1, mut srv1, mut cli1 := open_loopback_conn_pair()
	defer {
		pair_ln1.close() or {}
		cli1.close() or {}
	}
	m1 := infra.decode_json_object('{"session_id":"sess_ask_1","instruction":"Grade this photo","image_b64":"${img_b64}"}') or {
		panic(err)
	}
	h.image_agent_st.stream_image_agent_edit_map(m1, 'req_ask_1', mut srv1)
	srv1.close() or {}
	sse1 := read_all_conn(mut cli1)
	assert sse1.contains('event: ask_user')
	assert sse1.contains('Warm or cool grade?')
	assert sse1.contains('"status":"waiting_user"')

	// Turn 2: resume statelessly via chat_history + image_b64 + user_reply.
	mut pair_ln2, mut srv2, mut cli2 := open_loopback_conn_pair()
	defer {
		pair_ln2.close() or {}
		cli2.close() or {}
	}
	m2 := infra.decode_json_object('{"session_id":"sess_ask_1","image_b64":"${img_b64}","chat_history":[{"role":"user","content":"Grade this photo"},{"role":"assistant","content":"Warm or cool grade?"}],"user_reply":"Warm"}') or {
		panic(err)
	}
	h.image_agent_st.stream_image_agent_edit_map(m2, 'req_ask_2', mut srv2)
	srv2.close() or {}
	sse2 := read_all_conn(mut cli2)
	assert sse2.contains('Applying warm grade now.')
	assert sse2.contains('"status":"completed"')
	mock.mu.@lock()
	body2 := if mock.bodies.len > 1 { mock.bodies[1] } else { '' }
	mock.mu.unlock()
	assert body2.contains('Grade this photo')
	assert body2.contains('Warm or cool grade?')
	assert body2.contains('Warm')
	assert body2.contains('"type":"image_url"')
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

	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-chunk',
		'', '127.0.0.0/8') or { panic(err) }
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		cli.close() or {}
	}
	t0 := time.sys_mono_now()
	m := infra.decode_json_object('{"session_id":"sess_chunk_1","instruction":"Hi"}') or { panic(err) }
	h.image_agent_st.stream_image_agent_edit_map(m, 'req_chunk_1', mut srv)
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

fn test_agent_stateless_no_cross_request_leak() {
	mut mock := &MockAgentUpstreamState{
		responses: [
			[
				'{"choices":[{"delta":{"content":"First reply."},"finish_reason":"stop"}]}',
			],
			[
				'{"choices":[{"delta":{"content":"Second reply."},"finish_reason":"stop"}]}',
			],
		]
	}
	_, up_port := start_mock_agent_upstream(mut mock)
	defer {
		stop_mock_agent_upstream(mut mock)
	}
	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-stateless',
		'', '127.0.0.0/8') or { panic(err) }

	// Two sequential requests reusing the same session_id must not retain server-side history.
	mut ln1, mut srv1, mut cli1 := open_loopback_conn_pair()
	defer {
		ln1.close() or {}
		cli1.close() or {}
	}
	m1 := infra.decode_json_object('{"session_id":"shared_id","instruction":"SECRET_TURN_ONE"}') or {
		panic(err)
	}
	h.image_agent_st.stream_image_agent_edit_map(m1, 'req_st_1', mut srv1)
	srv1.close() or {}
	_ = read_all_conn(mut cli1)

	mut ln2, mut srv2, mut cli2 := open_loopback_conn_pair()
	defer {
		ln2.close() or {}
		cli2.close() or {}
	}
	m2 := infra.decode_json_object('{"session_id":"shared_id","instruction":"TURN_TWO_ONLY"}') or {
		panic(err)
	}
	h.image_agent_st.stream_image_agent_edit_map(m2, 'req_st_2', mut srv2)
	srv2.close() or {}
	sse2 := read_all_conn(mut cli2)
	assert sse2.contains('"status":"completed"')

	mock.mu.@lock()
	body2 := if mock.bodies.len > 1 { mock.bodies[1] } else { '' }
	mock.mu.unlock()
	assert body2.contains('TURN_TWO_ONLY')
	assert !body2.contains('SECRET_TURN_ONE')
}

fn test_agent_message_trim_never_starts_on_tool() {
	mut s := image_agent.ImageAgentSession{
		session_id: 'sess_trim_1'
	}
	for i := 0; i < 30; i++ {
		s.messages << image_agent.ImageAgentMessage{
			role:    'user'
			content: 'u${i}'
		}
		s.messages << image_agent.ImageAgentMessage{
			role:       'assistant'
			tool_calls: [image_agent.ImageAgentToolCall{
				id:        'c${i}'
				name:      'list_assets'
				arguments: '{}'
			}]
		}
		s.messages << image_agent.ImageAgentMessage{
			role:         'tool'
			tool_call_id: 'c${i}'
			content:      '{"ok":true}'
		}
	}
	assert s.messages.len == 90
	image_agent.trim_agent_messages_locked(mut s)
	assert s.messages.len <= image_agent.image_agent_max_messages
	assert s.messages.len > 0
	assert s.messages[0].role == 'user'
	assert s.messages[0].role != 'tool'
}

fn test_agent_control_studio_allowlist_and_ui_action_sse() {
	mut s := image_agent.ImageAgentSession{
		session_id: 'sess_ui_1'
	}
	// Reject unknown UI action.
	bad := execute_agent_tool_call(mut s, 'control_studio', '{"action":"exec_js"}', ia_test_epoch())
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
			[
				'{"choices":[{"delta":{"content":"Only studio parameter updates were requested; done."},"finish_reason":"stop"}]}',
			],
		]
	}
	_, up_port := start_mock_agent_upstream(mut mock)
	defer {
		stop_mock_agent_upstream(mut mock)
	}
	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-ui',
		'', '127.0.0.0/8') or { panic(err) }
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		cli.close() or {}
	}
	m := infra.decode_json_object('{"session_id":"sess_ui_sse","instruction":"Set steps to 24"}') or {
		panic(err)
	}
	h.image_agent_st.stream_image_agent_edit_map(m, 'req_ui_1', mut srv)
	srv.close() or {}
	sse := read_all_conn(mut cli)
	assert sse.contains('event: ui_action')
	assert sse.contains('"action":"set_params"')
	assert sse.contains('"summary":"control_studio: set_params"')
	assert sse.contains('"status":"completed"')
	mock.mu.@lock()
	req_cnt := mock.req_count
	mock.mu.unlock()
	assert req_cnt == 3
}

fn test_agent_accept_promotes_working_image_and_reclaims_bytes() {
	img_b64 := make_agent_test_png_b64(8, 8, 40, 40, 40)
	px := image_routes.decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	mut sess := image_agent.ImageAgentSession{
		session_id:     'sess_promote_1'
		base_image_b64: img_b64
		base_width:     8
		base_height:    8
		base_rgba:      image_routes.to_rgba_u8(px) or { panic(err) }
	}

	// Stage a 16x16 upscaled layer via run_upscale_detail.
	up := execute_agent_tool_call(mut sess, 'run_upscale_detail',
		'{"scale":2,"resampler":"bicubic","cas_amount":0.25,"grain_intensity":0.05,"grain_saturation_mix":0.4,"grain_seed":7}',
		ia_test_epoch())
	assert up.ok == true
	assert sess.staged_bytes > 0
	assert sess.staged[0].width == 16
	assert sess.staged[0].height == 16

	// Reject out-of-range cas_amount fail-fast.
	bad_cas := execute_agent_tool_call(mut sess, 'run_upscale_detail', '{"scale":1,"cas_amount":2.5}',
		ia_test_epoch())
	assert bad_cas.ok == false
	assert bad_cas.error_code == 'invalid_cas_amount'

	// Stateless commit accept acks S1 with kind and stateless:true.
	_, mut h := agent_test_handler()
	resp := h.image_agent_st.handle_image_agent_commit(http.Request{
		method: .post
		data:   '{"session_id":"sess_promote_1","action":"accept","layer_id":"S1","kind":"image"}'
	})
	assert resp.status_code == 200
	assert resp.body.contains('"layer_id":"S1"')
	assert resp.body.contains('"kind":"image"')
	assert resp.body.contains('"stateless":true')
}

fn test_agent_ask_user_mid_batch_deferred_placeholders_and_auth_routes() {
	mut mock := &MockAgentUpstreamState{
		responses: [
			[
				'{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"ask1","function":{"name":"ask_user","arguments":"{\\"question\\":\\"Proceed?\\",\\"options\\":[\\"Yes\\",\\"No\\"]}"}},{"index":1,"id":"after1","function":{"name":"list_assets","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}',
			],
		]
	}
	_, up_port := start_mock_agent_upstream(mut mock)
	defer {
		stop_mock_agent_upstream(mut mock)
	}
	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-mid',
		'', '127.0.0.0/8') or { panic(err) }
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		cli.close() or {}
	}
	m := infra.decode_json_object('{"session_id":"sess_mid_ask","instruction":"Do two things"}') or {
		panic(err)
	}
	h.image_agent_st.stream_image_agent_edit_map(m, 'req_mid_1', mut srv)
	srv.close() or {}
	sse := read_all_conn(mut cli)
	assert sse.contains('event: ask_user')
	assert sse.contains('"status":"waiting_user"')

	// Auth scope & invalid JSON SSE routing.
	assert security.required_scope_for_route('POST', '/v1/image/agent/edit') == .inference
	assert security.required_scope_for_route('POST', '/v1/image/agent/commit') == .inference
	is_sse, bad_map := infra.detect_streaming_sse_request(http.Request{
		method: .post
		data:   '{not-json'
	}, '/v1/image/agent/edit')
	assert is_sse == true
	assert (bad_map['__es_invalid_json'] or { json2.Any(false) }).bool() == true
}

fn test_agent_deterministic_ops_schema_parity_and_invalid_op_details() {
	// Neither system prompt nor tool schemas may advertise nonexistent ops.
	schemas_raw := image_agent_tool_schemas_json()
	sys_prompt := critic.build_agent_system_prompt_ex(&image_agent.ImageAgentSession{
		base_width:  64
		base_height: 64
	}, false, false)
	assert schemas_raw.contains('tone.scan_cleanup')
	assert !schemas_raw.contains('warp.*')
	assert !sys_prompt.contains('tone.scan_cleanup')
	assert !sys_prompt.contains('warp.*')

	// Parse tool schemas JSON and verify exact enum parity with canonical_image_op_schemas().
	tools_any := json2.decode[json2.Any](schemas_raw) or { panic(err) }
	assert tools_any is []json2.Any
	mut det_enum := []string{}
	mut sel_enum := []string{}
	mut det_req_op := false
	mut sel_req_op := false
	for item in tools_any.as_array() {
		fn_obj := item.as_map()['function'] or { continue }
		fm := fn_obj.as_map()
		name := (fm['name'] or { continue }).str()
		if name != 'run_deterministic_ops' && name != 'run_selection_mask' {
			continue
		}
		ops_prop := fm['parameters'] or { panic('missing parameters') }
		ops_map := ops_prop.as_map()['properties'] or { panic('missing properties') }
		items_obj := (ops_map.as_map()['ops'] or { panic('missing ops') }).as_map()['items'] or {
			panic('missing items')
		}
		im := items_obj.as_map()
		req_arr := (im['required'] or { panic('missing required') }).as_array()
		has_op := req_arr.any(it.str() == 'op')
		op_enum_arr := ((im['properties'] or { panic('missing item props') }).as_map()['op'] or {
			panic('missing op prop')
		}).as_map()['enum'] or { panic('missing op enum') }
		mut collected := []string{}
		for ev in op_enum_arr.as_array() {
			collected << ev.str()
		}
		if name == 'run_deterministic_ops' {
			det_req_op = has_op
			det_enum = collected.clone()
		} else {
			sel_req_op = has_op
			sel_enum = collected.clone()
		}
	}
	assert det_req_op == true
	assert sel_req_op == true
	expected_det := image_agent.canonical_agent_op_names(false)
	expected_sel := image_agent.canonical_agent_op_names(true)
	assert det_enum == expected_det
	assert sel_enum == expected_sel
	assert 'tone.levels' in det_enum
	assert 'xform.crop' in det_enum
	assert 'sel.shape' in sel_enum
	assert 'tone.scan_cleanup' in det_enum

	// Invalid op must report index, reason, valid_ops, and descriptive summary.
	mut s := image_agent.ImageAgentSession{
		session_id:  'sess_bad_op_1'
		base_width:  8
		base_height: 8
	}
	img_b64 := make_agent_test_png_b64(8, 8, 90, 90, 90)
	px := image_routes.decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	s.base_image_b64 = img_b64
	s.base_rgba = image_routes.to_rgba_u8(px) or { panic(err) }

	bad := execute_agent_tool_call(mut s, 'run_deterministic_ops',
		'{"ops":[{"op":"tone.nonexistent_op"}]}', ia_test_epoch())
	assert bad.ok == false
	assert bad.error_code == 'invalid_op'
	assert bad.summary.contains('op[0]')
	assert bad.summary.contains('tone.nonexistent_op')
	bm := infra.decode_json_object(bad.result_json) or { panic(err) }
	assert (bm['index'] or { json2.Any(-1) }).int() == 0
	assert (bm['reason'] or { json2.Any('') }).str().contains('tone.nonexistent_op')
	assert (bm['valid_ops'] or { json2.Any('') }) is []json2.Any

	// Non-selection op in run_selection_mask must report index, op, and sel.* valid_ops.
	bad_sel := execute_agent_tool_call(mut s, 'run_selection_mask',
		'{"ops":[{"op":"tone.hsl","saturation":0.1}]}', ia_test_epoch())
	assert bad_sel.ok == false
	assert bad_sel.error_code == 'non_selection_op'
	assert bad_sel.summary.contains('op[0]')
	assert bad_sel.summary.contains('tone.hsl')
}

fn test_agent_diffusion_edit_stride_snap_and_error_detail_sanitize() {
	// Non-aligned working image dims must snap to architecture spatial stride before edit().
	sdxl_w, sdxl_h := image_agent.resolve_agent_edit_dims_capped(1000, 750, 'sdxl', 1536)
	assert sdxl_w % 64 == 0
	assert sdxl_h % 64 == 0
	assert sdxl_w > 0 && sdxl_h > 0
	flux_w, flux_h := image_agent.resolve_agent_edit_dims_capped(1000, 750, 'flux', 2048)
	assert flux_w % 16 == 0
	assert flux_h % 16 == 0
	qwen_w, qwen_h := image_agent.resolve_agent_edit_dims_capped(501, 703, 'qwen_image', 2048)
	assert qwen_w % 16 == 0
	assert qwen_h % 16 == 0
	// Unknown arch defaults conservatively to 64-px alignment.
	unk_w, unk_h := image_agent.resolve_agent_edit_dims_capped(501, 703, '', 1536)
	assert unk_w % 64 == 0
	assert unk_h % 64 == 0

	// sanitize_agent_error_detail preserves safe diagnostics and redacts data URIs/control chars.
	assert infra.sanitize_agent_error_detail('', 'image_edit_failed') == 'image_edit_failed'
	assert infra.sanitize_agent_error_detail('stage dimensions 500x700 must be divisible by spatial stride 64',
		'image_edit_failed') == 'stage dimensions 500x700 must be divisible by spatial stride 64'
	assert infra.sanitize_agent_error_detail('bad\npayload\twith\rctrl', 'image_edit_failed') == 'bad payload with ctrl'
	assert infra.sanitize_agent_error_detail('data:image/png;base64,iVBORw0KGgo=', 'image_edit_failed') == 'image_edit_failed'
	long_msg := 'x'.repeat(300)
	assert infra.sanitize_agent_error_detail(long_msg, 'image_edit_failed').len == 240
}

fn test_agent_sse_tool_call_assembly_guards_concat_and_collisions() {
	// Direct unit checks for name merge: fragments, cumulative, repeats, and complete-name guard.
	assert image_agent.merge_agent_tool_call_name('', 'inspect_') == 'inspect_'
	assert image_agent.merge_agent_tool_call_name('inspect_', 'result') == 'inspect_result'
	assert image_agent.merge_agent_tool_call_name('insp', 'inspect_result') == 'inspect_result'
	assert image_agent.merge_agent_tool_call_name('inspect_result', 'inspect_result') == 'inspect_result'
	assert image_agent.merge_agent_tool_call_name('inspect_result', 'inspect_') == 'inspect_result'
	assert image_agent.merge_agent_tool_call_name('inspect_result', '_nocall_chatcmpl-25_0') == 'inspect_result'
	assert image_agent.merge_agent_tool_call_name('inspect_result', 'nocall_chatcmpl-25_0') == 'inspect_result'
	// Unknown tool names remain un-stripped and fail closed.
	assert image_agent.merge_agent_tool_call_name('', 'shell_exec') == 'shell_exec'

	// Verify SSE delta parsing across:
	// 1. Complete tool name followed by stray "_nocall_chatcmpl-25_0" fragment on same slot.
	// 2. Second tool call with distinct id and missing index -> allocated to slot 1, not merged.
	// 3. Third tool call with colliding index:0 and distinct id -> allocated to slot 2.
	// 4. Fourth tool call streamed as fragments with repeated full name on arg continuation.
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		srv.close() or {}
		cli.close() or {}
	}
	mut reasoning_sb := strings.new_builder(32)
	mut content_sb := strings.new_builder(32)
	mut tc_builders := map[int]image_agent.AgentToolCallBuilder{}
	mut slot_redirects := map[int]int{}
	mut fr := []string{}
	mut em := [false]

	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_old","function":{"name":"inspect_result","arguments":"{\\"layer_id\\":\\"S1\\"}"}}]},"finish_reason":null}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_old","function":{"name":"_nocall_chatcmpl-25_0","arguments":""}}]},"finish_reason":null}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	// Missing index + distinct id must start a new slot instead of overwriting slot 0.
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"id":"call_chatcmpl-25_0","function":{"name":"list_assets","arguments":"{}"}}]},"finish_reason":null}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	// Colliding index:0 + distinct id must also allocate a fresh slot.
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_chatcmpl-25_1","function":{"name":"inspect_","arguments":"{"}}]},"finish_reason":null}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_chatcmpl-25_1","function":{"name":"result","arguments":"\\"layer_id\\":\\"S2\\"}"}}]},"finish_reason":"tool_calls"}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	// Repeated full name on an existing slot must not double the name, while args still append.
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_chatcmpl-25_2","function":{"name":"inspect_result","arguments":"{"}}]},"finish_reason":null}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_chatcmpl-25_2","function":{"name":"inspect_result","arguments":"\\"layer_id\\":\\"S3\\"}"}}]},"finish_reason":"tool_calls"}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }

	assert tc_builders.len == 4
	assert tc_builders[0].id == 'c_old'
	assert tc_builders[0].name == 'inspect_result'
	assert tc_builders[0].args == '{"layer_id":"S1"}'
	assert tc_builders[1].id == 'call_chatcmpl-25_0'
	assert tc_builders[1].name == 'list_assets'
	assert tc_builders[1].args == '{}'
	assert tc_builders[2].id == 'call_chatcmpl-25_1'
	assert tc_builders[2].name == 'inspect_result'
	assert tc_builders[2].args == '{"layer_id":"S2"}'
	assert tc_builders[3].id == 'call_chatcmpl-25_2'
	assert tc_builders[3].name == 'inspect_result'
	assert tc_builders[3].args == '{"layer_id":"S3"}'
}

fn test_agent_inspect_result_diff_status_and_no_negative_sentinel() {
	mut s := image_agent.ImageAgentSession{
		session_id:  'sess_diff_1'
		base_width:  8
		base_height: 8
	}
	img_b64 := make_agent_test_png_b64(8, 8, 80, 90, 100)
	px := image_routes.decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	s.base_image_b64 = img_b64
	s.base_rgba = image_routes.to_rgba_u8(px) or { panic(err) }

	// 1. No staged layer yet -> returns base preview with clear status (no -1).
	i0 := execute_agent_tool_call(mut s, 'inspect_result', '{}', ia_test_epoch())
	assert i0.ok == true
	assert i0.preview_thumb_b64.len > 0
	assert !i0.result_json.contains('-1')
	m0 := infra.decode_json_object(i0.result_json) or { panic(err) }
	assert (m0['diff_status'] or { json2.Any('') }).str() == 'no_staged_layer'
	assert (m0['mean_abs_diff_vs_prev'] or { json2.Any('') }) is json2.Null

	// 2. First staged layer (S1, same dims) -> exact diff vs base, no_previous_layer vs prev.
	o1 := execute_agent_tool_call(mut s, 'run_deterministic_ops',
		'{"label":"Bright1","ops":[{"op":"tone.hsl","lightness":0.1}]}', ia_test_epoch())
	assert o1.ok == true
	assert !o1.result_json.contains('-1')
	i1 := execute_agent_tool_call(mut s, 'inspect_result', '{"layer_id":"S1"}',
		ia_test_epoch())
	assert i1.ok == true
	assert i1.preview_thumb_b64.len > 0
	assert !i1.result_json.contains('-1')
	m1 := infra.decode_json_object(i1.result_json) or { panic(err) }
	assert (m1['diff_status'] or { json2.Any('') }).str() == 'no_previous_layer'
	assert (m1['prev_diff_status'] or { json2.Any('') }).str() == 'no_previous_layer'
	assert (m1['mean_abs_diff_vs_base'] or { json2.Any(-1.0) }).f64() > 0.0
	assert (m1['mean_abs_diff_vs_base_norm'] or { json2.Any(-1.0) }).f64() > 0.0
	assert (m1['mean_abs_diff_vs_prev'] or { json2.Any('') }) is json2.Null

	// 3. Second staged layer (S2, same dims) -> exact diff vs base and vs prev, status ok.
	o2 := execute_agent_tool_call(mut s, 'run_deterministic_ops',
		'{"label":"Bright2","ops":[{"op":"tone.hsl","lightness":0.1}]}', ia_test_epoch())
	assert o2.ok == true
	i2 := execute_agent_tool_call(mut s, 'inspect_result', '{"layer_id":"S2"}',
		ia_test_epoch())
	assert i2.ok == true
	assert !i2.result_json.contains('-1')
	m2 := infra.decode_json_object(i2.result_json) or { panic(err) }
	assert (m2['diff_status'] or { json2.Any('') }).str() == 'ok'
	assert (m2['mean_abs_diff_vs_base'] or { json2.Any(-1.0) }).f64() >= 0.0
	assert (m2['mean_abs_diff_vs_prev'] or { json2.Any(-1.0) }).f64() >= 0.0

	// 4. Upscaled layer (S3, 16x16 vs 8x8 base) -> dimension_mismatch with dims_a/dims_b, null diff.
	o3 := execute_agent_tool_call(mut s, 'run_upscale_detail', '{"scale":2,"resampler":"bicubic"}',
		ia_test_epoch())
	assert o3.ok == true
	i3 := execute_agent_tool_call(mut s, 'inspect_result', '{"layer_id":"S3"}',
		ia_test_epoch())
	assert i3.ok == true
	assert i3.preview_thumb_b64.len > 0
	assert !i3.result_json.contains('-1')
	m3 := infra.decode_json_object(i3.result_json) or { panic(err) }
	assert (m3['diff_status'] or { json2.Any('') }).str() == 'dimension_mismatch'
	assert (m3['dims_a'] or { json2.Any('') }).str() == '16x16'
	assert (m3['dims_b'] or { json2.Any('') }).str() == '8x8'
	assert (m3['mean_abs_diff_vs_base'] or { json2.Any('') }) is json2.Null
}

fn test_agent_grounding_checkpoint_soft_blocks_and_resets_with_dual_thumbs() {
	mut s := image_agent.ImageAgentSession{
		session_id:  'sess_ground_1'
		base_width:  8
		base_height: 8
	}
	img_b64 := make_agent_test_png_b64(8, 8, 80, 90, 100)
	px := image_routes.decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	s.base_image_b64 = img_b64
	s.base_rgba = image_routes.to_rgba_u8(px) or { panic(err) }
	s.base_thumb_b64 = image_agent.make_thumb_b64(s.base_rgba, 8, 8)
	s.messages << image_agent.ImageAgentMessage{
		role:    'user'
		content: 'Keep the subject face intact while warming the background'
	}

	// Below default thresholds (edits < 6, turns < 12): grounding is not required.
	assert !critic.agent_grounding_required(&s)
	s.edits_since_inspect = critic.image_agent_grounding_every_edits - 1
	s.turns_since_inspect = critic.image_agent_grounding_every_turns - 1
	assert !critic.agent_grounding_required(&s)

	// Hit edits_since_inspect == image_agent_grounding_every_edits (6) -> run_diffusion_edit soft-blocks with grounding_required.
	s.edits_since_inspect = critic.image_agent_grounding_every_edits
	s.turns_since_inspect = 0
	assert critic.agent_grounding_required(&s)
	b_edits := execute_agent_tool_call(mut s, 'run_diffusion_edit', '{"prompt":"warm sunset"}',
		ia_test_epoch())
	assert !b_edits.ok
	assert b_edits.error_code == 'grounding_required'
	assert b_edits.summary.contains('inspect_result')
	assert !b_edits.summary.contains('pass "base"')
	be_map := infra.decode_json_object(b_edits.result_json) or { panic(err) }
	assert (be_map['error_code'] or { json2.Any('') }).str() == 'grounding_required'
	assert (be_map['next_action'] or { json2.Any('') }).str() == 'inspect_result'
	assert (be_map['edits_since_inspect'] or { json2.Any(0) }).int() == critic.image_agent_grounding_every_edits

	// 0 edits never triggers grounding_required at turns threshold (12); 1 edit does.
	s.edits_since_inspect = 0
	s.turns_since_inspect = critic.image_agent_grounding_every_turns
	assert !critic.agent_grounding_required(&s)
	s.edits_since_inspect = 1
	assert critic.agent_grounding_required(&s)
	b_turns := execute_agent_tool_call(mut s, 'run_diffusion_edit', '{"prompt":"warm sunset"}',
		ia_test_epoch())
	assert !b_turns.ok
	assert b_turns.error_code == 'grounding_required'
	bt_map := infra.decode_json_object(b_turns.result_json) or { panic(err) }
	assert (bt_map['error_code'] or { json2.Any('') }).str() == 'grounding_required'
	assert (bt_map['turns_since_inspect'] or { json2.Any(0) }).int() == critic.image_agent_grounding_every_turns

	// Stage a distinct layer (S1) and call inspect_result: resets both counters and attaches
	// both the original reference thumbnail and the current output thumbnail.
	s.edits_since_inspect = 3
	s.turns_since_inspect = 5
	o1 := execute_agent_tool_call(mut s, 'run_deterministic_ops',
		'{"label":"Warm1","ops":[{"op":"tone.hsl","lightness":0.15}]}', ia_test_epoch())
	assert o1.ok
	insp := execute_agent_tool_call(mut s, 'inspect_result', '{"layer_id":"S1"}',
		ia_test_epoch())
	assert insp.ok
	assert s.edits_since_inspect == 0
	assert s.turns_since_inspect == 0
	assert insp.preview_ref_thumb_b64 == s.base_thumb_b64
	assert insp.preview_thumb_b64.len > 0
	assert insp.preview_ref_thumb_b64 != insp.preview_thumb_b64
	imgs, lead := critic.build_inspect_visual_attachments(&s, &insp)
	assert imgs.len == 2
	assert imgs[0].label == 'Downscaled preview thumbnail (<=1400px) of original reference (8x8):'
	assert imgs[0].b64 == s.base_thumb_b64
	assert imgs[1].label == 'Downscaled preview thumbnail (<=1400px) of current output (S1, full 8x8):'
	assert imgs[1].b64 == insp.preview_thumb_b64
	assert lead.contains('Keep the subject face intact')
	assert !critic.agent_grounding_required(&s)

	// Optional per-session threshold override.
	s.grounding_every_edits = 1
	s.edits_since_inspect = 1
	assert critic.agent_grounding_required(&s)
}

fn test_image_agent_staged_compaction_and_ops_error_detail() {
	mut s := image_agent.ImageAgentSession{
		session_id:  'sess_compact_test'
		base_width:  8
		base_height: 8
	}
	img_b64 := make_agent_test_png_b64(8, 8, 90, 110, 130)
	px := image_routes.decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	s.base_image_b64 = img_b64
	s.base_rgba = image_routes.to_rgba_u8(px) or { panic(err) }

	// Stage and commit > image_agent_max_staged_layers_per_session (64) layers:
	// oldest committed entries must compact cleanly with zero staged_layer_limit_reached.
	total_committed := image_agent.image_agent_max_staged_layers_per_session + 10
	for i := 0; i < total_committed; i++ {
		st := s.stage_layer('C${i}', 'image', s.base_rgba, 8, 8, 'base') or {
			assert false, 'stage committed layer ${i} failed: ${err.msg()}'
			return
		}
		// Simulate accept: clear payload and mark committed.
		idx := s.staged.len - 1
		s.staged_bytes -= s.staged[idx].size_bytes
		s.staged[idx] = image_agent.ImageAgentStagedLayer{
			...st
			png_b64:    ''
			size_bytes: 0
			committed:  true
		}
	}
	assert s.staged.len == image_agent.image_agent_max_staged_layers_per_session
	assert s.staged_bytes == 0

	// Stage 10 more uncommitted layers: oldest committed entries are evicted first,
	// latest working layer is retained, and staged_bytes matches the exact sum.
	for i := 0; i < 10; i++ {
		_ = s.stage_layer('U${i}', 'image', s.base_rgba, 8, 8, 'base') or {
			assert false, 'stage uncommitted layer ${i} failed: ${err.msg()}'
			return
		}
	}
	assert s.staged.len == image_agent.image_agent_max_staged_layers_per_session
	mut sum_bytes := i64(0)
	for st in s.staged {
		sum_bytes += st.size_bytes
	}
	assert s.staged_bytes == sum_bytes
	assert s.staged_bytes > 0
	assert s.staged[s.staged.len - 1].label == 'U9'
	assert !s.staged[s.staged.len - 1].committed

	// Stage > 64 uncommitted layers: oldest uncommitted layers evict while keeping the newest.
	for i := 0; i < image_agent.image_agent_max_staged_layers_per_session + 5; i++ {
		_ = s.stage_layer('W${i}', 'image', s.base_rgba, 8, 8, 'base') or {
			assert false, 'stage working layer ${i} failed: ${err.msg()}'
			return
		}
	}
	assert s.staged.len == image_agent.image_agent_max_staged_layers_per_session
	sum_bytes = 0
	for st in s.staged {
		sum_bytes += st.size_bytes
	}
	assert s.staged_bytes == sum_bytes
	assert s.staged[s.staged.len - 1].label == 'W${image_agent.image_agent_max_staged_layers_per_session + 4}'

	// ops_exec_failed must surface index, op, and sanitized reason in summary and result_json.
	fail_out := execute_agent_tool_call(mut s, 'run_deterministic_ops',
		'{"ops":[{"op":"xform.liquify","mode":"bogus_mode"}]}', ia_test_epoch())
	assert !fail_out.ok
	assert fail_out.error_code == 'ops_exec_failed'
	assert fail_out.summary.contains('xform.liquify'), 'summary missing op: ${fail_out.summary}'
	assert fail_out.summary.contains('Op[0]'), 'summary missing index: ${fail_out.summary}'
	assert fail_out.summary.contains('bogus_mode'), 'summary missing reason: ${fail_out.summary}'
	assert fail_out.summary != 'Op execution failed'
	fmap := infra.decode_json_object(fail_out.result_json) or { panic(err) }
	assert (fmap['error_code'] or { json2.Any('') }).str() == 'ops_exec_failed'
	assert (fmap['index'] or { json2.Any(-1) }).int() == 0
	assert (fmap['op'] or { json2.Any('') }).str() == 'xform.liquify'
	assert (fmap['reason'] or { json2.Any('') }).str().contains('bogus_mode')

	// Empty selection mask must return empty_selection instead of staging an all-black PNG.
	empty_sel := execute_agent_tool_call(mut s, 'run_selection_mask',
		'{"ops":[{"op":"sel.color_range","r":0,"g":0,"b":0,"tolerance":0}]}',
		ia_test_epoch())
	assert !empty_sel.ok
	assert empty_sel.error_code == 'empty_selection'
	assert empty_sel.summary == 'Selection matched 0 pixels'
}

fn test_agent_audit_ab_regressions() {
	// 1. Redirected tool_calls slot follows index-only argument chunks without corrupting slot 0.
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		srv.close() or {}
		cli.close() or {}
	}
	mut rsb := strings.new_builder(32)
	mut csb := strings.new_builder(32)
	mut tcb := map[int]image_agent.AgentToolCallBuilder{}
	mut redir := map[int]int{}
	mut fr := []string{}
	mut em := [false]
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"list_assets","arguments":"{}"}}]}}]}',
		1, mut rsb, mut csb, mut tcb, mut redir, mut fr, mut em, mut srv) or { false }
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c2","function":{"name":"inspect_result","arguments":"{\\"layer_id\\":"}}]}}]}',
		1, mut rsb, mut csb, mut tcb, mut redir, mut fr, mut em, mut srv) or { false }
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"S1\\"}"}}]}}]}',
		1, mut rsb, mut csb, mut tcb, mut redir, mut fr, mut em, mut srv) or { false }
	assert tcb.len == 2
	assert tcb[0].args == '{}'
	assert tcb[1].id == 'c2'
	assert tcb[1].args == '{"layer_id":"S1"}'

	// 2. Stateless commit handler validates method, action, and layer_id and returns kind + stateless.
	_, mut h := agent_test_handler()
	img_b64 := make_agent_test_png_b64(8, 8, 20, 40, 60)
	px := image_routes.decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	r_get := h.image_agent_st.handle_image_agent_commit(http.Request{ method: .get, data: '' })
	assert r_get.status_code == 405
	r_bad_act := h.image_agent_st.handle_image_agent_commit(http.Request{ method: .post, data: '{"action":"delete"}' })
	assert r_bad_act.status_code == 400
	r_no_id := h.image_agent_st.handle_image_agent_commit(http.Request{ method: .post, data: '{"action":"accept"}' })
	assert r_no_id.status_code == 400
	r1 := h.image_agent_st.handle_image_agent_commit(http.Request{ method: .post, data: '{"session_id":"sess_stateless_1","action":"accept","layer_id":"S1","kind":"mask"}' })
	assert r1.status_code == 200 && r1.body.contains('"kind":"mask"') && r1.body.contains('"stateless":true')
	r2 := h.image_agent_st.handle_image_agent_commit(http.Request{ method: .post, data: '{"session_id":"sess_stateless_1","action":"reject","layer_id":"S1"}' })
	assert r2.status_code == 200 && r2.body.contains('"removed":true') && r2.body.contains('"kind":"image"') && r2.body.contains('"stateless":true')
	r3 := h.image_agent_st.handle_image_agent_commit(http.Request{ method: .post, data: '{"session_id":"sess_stateless_1","action":"revert"}' })
	assert r3.status_code == 200 && r3.body.contains('"reverted":true') && r3.body.contains('"kind":"image"') && r3.body.contains('"stateless":true')

	// 4. trim_agent_messages_locked preserves Turn 1 user instruction + base image.
	mut ts := image_agent.ImageAgentSession{
		session_id:     'sess_trim_keep_t1'
		base_width:     8
		base_height:    8
		base_thumb_b64: 'BASE_THUMB'
	}
	ts.messages << image_agent.ImageAgentMessage{
		role:    'user'
		content: 'Original turn 1 goal'
		images:  [image_agent.ImageAgentAttachment{ b64: 'BASE_THUMB', label: 'Base:' }]
	}
	for i := 0; i < image_agent.image_agent_max_messages + 10; i++ {
		ts.messages << image_agent.ImageAgentMessage{
			role:    if i % 2 == 0 { 'assistant' } else { 'user' }
			content: 'msg_${i}'
		}
	}
	image_agent.trim_agent_messages_locked(mut ts)
	assert ts.messages.len <= image_agent.image_agent_max_messages
	assert ts.messages[0].role == 'user'
	assert ts.messages[0].content.starts_with('Original turn 1 goal')
	req_json := build_agent_upstream_request_json('test', 'medium', &ts)
	assert req_json.contains('BASE_THUMB')
	sys_p := critic.build_agent_system_prompt_ex(&image_agent.ImageAgentSession{
		base_width:    512
		base_height:   512
		selection_b64: 'SEL'
	}, false, false)
	for tok in ['active_arch=', 'has_selection=true', 'list_assets', 'run_selection_mask',
		'run it after server pixel edits', 'silhouette, proportions, framing, alignment'] {
		assert sys_p.contains(tok), 'missing ${tok}'
	}

	// 5. analyze_image_region and inspect_result accept explicit layer_id="base".
	mut asess := image_agent.ImageAgentSession{
		session_id:  'sess_layer_id_base'
		base_width:  8
		base_height: 8
	}
	asess.base_image_b64 = img_b64
	asess.base_rgba = image_routes.to_rgba_u8(px) or { panic(err) }
	asess.edits_since_inspect = 3
	asess.turns_since_inspect = 5
	a_base := execute_agent_tool_call(mut asess, 'analyze_image_region', '{"layer_id":"base"}',
		ia_test_epoch())
	assert a_base.ok
	assert a_base.result_json.contains('"layer_id":"base"')
	a_miss := execute_agent_tool_call(mut asess, 'analyze_image_region', '{"layer_id":"S999"}',
		ia_test_epoch())
	assert !a_miss.ok
	assert a_miss.error_code == 'layer_not_found'
	i_base := execute_agent_tool_call(mut asess, 'inspect_result', '{"layer_id":"base"}',
		ia_test_epoch())
	assert i_base.ok
	assert i_base.result_json.contains('"layer_id":"base"')
	assert asess.edits_since_inspect == 0
	assert asess.turns_since_inspect == 0

	// 6. run_preprocessor_preview rejects "none" and empty string.
	p_none := execute_agent_tool_call(mut asess, 'run_preprocessor_preview',
		'{"preprocessor":"none"}', ia_test_epoch())
	assert !p_none.ok
	assert p_none.error_code == 'invalid_preprocessor'
	p_empty := execute_agent_tool_call(mut asess, 'run_preprocessor_preview',
		'{"preprocessor":""}', ia_test_epoch())
	assert !p_empty.ok
	assert p_empty.error_code == 'invalid_preprocessor'

	// 7. Upscale clears stale selection_b64 and mask_b64 when dims change.
	asess.selection_b64 = 'STALE_SEL'
	asess.mask_b64 = 'STALE_MASK'
	up_out := execute_agent_tool_call(mut asess, 'run_upscale_detail', '{"scale":2,"resampler":"bicubic"}',
		ia_test_epoch())
	assert up_out.ok
	assert asess.selection_b64 == ''
	assert asess.mask_b64 == ''
}

fn test_agent_diffusion_edit_stale_and_unloaded_model_resolution() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	_, mut h := agent_test_handler()
	defer { image_routes.clear_image_engine(mut h.image_st) }
	dummy_gen := fn (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
		_ = plan
		_ = seed
		_ = init_image
		_ = mask
		_ = control_maps
		_ = strength
		_ = mask_feather
		mut rgba := []u8{len: 64 * 64 * 4}
		for i := 0; i < 64 * 64; i++ {
			rgba[i * 4] = 120
			rgba[i * 4 + 1] = 140
			rgba[i * 4 + 2] = 160
			rgba[i * 4 + 3] = 255
		}
		return imaging.encode_image(rgba, 64, 64, 4, .png, 90, 0)
	}
	eng.register_backend('live_loaded_model', engine.RegisteredBackend{
		arch:        .sdxl
		name:        'live_loaded_model'
		generate_fn: dummy_gen
	}) or { panic(err) }
	_ = eng.load_model('live_loaded_model') or { panic(err) }
	image_routes.configure_image_engine_with_opts(mut h.image_st.image_state, mut eng, image_routes.ImageWatchdogOptions{})

	// 1. Omitted model + stale session active_model falls back to live loaded model.
	resolved, resolved_arch := image_agent.resolve_agent_diffusion_model('', 'stale_missing_model', &eng) or {
		panic(err)
	}
	assert resolved == 'live_loaded_model'
	assert resolved_arch == 'sdxl'
	// 2. Explicit missing model fails with actionable error naming both requested and loaded models.
	mut s := image_agent.ImageAgentSession{
		session_id:   'sess_model_res_1'
		base_width:   64
		base_height:  64
		active_model: 'stale_missing_model'
	}
	img_b64 := make_agent_test_png_b64(64, 64, 80, 90, 100)
	px := image_routes.decode_bounded_image_b64(img_b64, 'test') or { panic(err) }
	s.base_image_b64 = img_b64
	s.base_rgba = image_routes.to_rgba_u8(px) or { panic(err) }
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	miss_out := image_agent.execute_agent_tool_call_with_state(mut h.image_agent_st, mut s, 'run_diffusion_edit',
		'{"prompt":"make it brighter","model":"Realistic_Vision_V6.0_B1-EXL3-5bit"}',
		image_routes.get_image_interrupt_epoch(mut h.image_st), '', mut nil_ctx)
	assert !miss_out.ok
	assert miss_out.error_code == 'model_not_loaded'
	assert miss_out.summary.contains('Realistic_Vision_V6.0_B1-EXL3-5bit')
	assert miss_out.summary.contains('live_loaded_model')
	mm := infra.decode_json_object(miss_out.result_json) or { panic(err) }
	assert (mm['requested_model'] or { json2.Any('') }).str() == 'Realistic_Vision_V6.0_B1-EXL3-5bit'
	assert (mm['loaded_model'] or { json2.Any('') }).str() == 'live_loaded_model'
	// 3. Omitted model with stale s.active_model succeeds via live loaded model fallback.
	ok_out := image_agent.execute_agent_tool_call_with_state(mut h.image_agent_st, mut s, 'run_diffusion_edit',
		'{"prompt":"make it brighter","steps":1,"cfg_scale":1.0,"strength":0.5}',
		image_routes.get_image_interrupt_epoch(mut h.image_st), '', mut nil_ctx)
	assert ok_out.ok, 'expected stale active_model fallback to succeed, got: ${ok_out.summary}'
}

fn make_agent_test_bmp_b64(w int, h int, r u8, g u8, b u8) string {
	row_stride := ((w * 3 + 3) / 4) * 4
	pix_size := row_stride * h
	file_size := 54 + pix_size
	mut buf := []u8{len: file_size}
	buf[0] = `B`
	buf[1] = `M`
	buf[2] = u8(file_size & 0xff)
	buf[3] = u8((file_size >> 8) & 0xff)
	buf[4] = u8((file_size >> 16) & 0xff)
	buf[5] = u8((file_size >> 24) & 0xff)
	buf[10] = 54
	buf[14] = 40
	buf[18] = u8(w & 0xff)
	buf[19] = u8((w >> 8) & 0xff)
	buf[22] = u8(h & 0xff)
	buf[23] = u8((h >> 8) & 0xff)
	buf[26] = 1
	buf[28] = 24
	buf[34] = u8(pix_size & 0xff)
	buf[35] = u8((pix_size >> 8) & 0xff)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := 54 + y * row_stride + x * 3
			buf[off] = b
			buf[off + 1] = g
			buf[off + 2] = r
		}
	}
	return base64.encode(buf)
}

fn test_agent_reference_images_png_and_bmp_normalized() {
	mut mock := &MockAgentUpstreamState{
		responses: [
			[
				'{"choices":[{"delta":{"content":"Using both references."},"finish_reason":"stop"}]}',
			],
		]
	}
	_, up_port := start_mock_agent_upstream(mut mock)
	defer {
		stop_mock_agent_upstream(mut mock)
	}
	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-ref',
		'', '127.0.0.0/8') or { panic(err) }
	base_b64 := make_agent_test_png_b64(8, 8, 20, 40, 60)
	ref_png_b64 := make_agent_test_png_b64(8, 8, 200, 30, 30)
	ref_bmp_b64 := make_agent_test_bmp_b64(4, 4, 30, 200, 30)
	req_json := '{"session_id":"sess_ref_ok","instruction":"Match references","image_b64":"${base_b64}","reference_images":[{"image_b64":"data:image/png;base64,${ref_png_b64}","label":"palette\\nref.png"},{"image_b64":"${ref_bmp_b64}","label":"texture.bmp"}]}'
	req_map := infra.decode_json_object(req_json) or { panic(err) }
	mut pair_ln, mut srv, mut cli := open_loopback_conn_pair()
	defer {
		pair_ln.close() or {}
		cli.close() or {}
	}
	h.image_agent_st.stream_image_agent_edit_map(req_map, 'req_ref_1', mut srv)
	srv.close() or {}
	sse := read_all_conn(mut cli)
	assert sse.contains('"status":"completed"')

	mock.mu.@lock()
	first_body := if mock.bodies.len > 0 { mock.bodies[0] } else { '' }
	mock.mu.unlock()
	assert first_body.count('"type":"image_url"') == 3
	assert first_body.contains('User reference 1: paletteref.png')
	assert first_body.contains('User reference 2: texture.bmp')
	assert first_body.contains('data:image/png;base64,')
	assert !first_body.contains('data:image/bmp;base64,')
	assert !first_body.contains('base64,Qk')
}

fn test_agent_pinned_references_survive_frame_eviction() {
	mut s := image_agent.ImageAgentSession{
		session_id:     'sess_ref_pin'
		base_width:     8
		base_height:    8
		base_thumb_b64: 'BASE_THUMB'
	}
	s.messages << image_agent.ImageAgentMessage{
		role:    'user'
		content: 'Apply style'
		images:  [
			image_agent.ImageAgentAttachment{ b64: 'BASE_THUMB', label: 'Base:' },
			image_agent.ImageAgentAttachment{ b64: 'PIN_REF_1', label: 'User reference 1: a.png', pinned: true },
			image_agent.ImageAgentAttachment{ b64: 'PIN_REF_2', label: 'User reference 2: b.png', pinned: true },
		]
	}
	for i := 0; i < critic.image_agent_max_kept_vision_frames + 3; i++ {
		s.messages << image_agent.ImageAgentMessage{
			role:    'user'
			content: 'Visual preview ${i}'
			images:  [image_agent.ImageAgentAttachment{ b64: 'PREV_${i}', label: 'Preview ${i}' }]
		}
	}
	req_json := build_agent_upstream_request_json('test', 'medium', &s)
	assert req_json.contains('BASE_THUMB')
	assert req_json.contains('PIN_REF_1')
	assert req_json.contains('PIN_REF_2')
	assert req_json.contains('PREV_${critic.image_agent_max_kept_vision_frames + 2}')
	assert !req_json.contains('PREV_0')
	// Enforce total pinned cap across messages.
	for i := 0; i < image_agent.image_agent_max_ref_attachments; i++ {
		s.messages << image_agent.ImageAgentMessage{
			role:    'user'
			content: 'More ref ${i}'
			images:  [image_agent.ImageAgentAttachment{ b64: 'EXTRA_PIN_${i}', label: 'Ref ${i}', pinned: true }]
		}
	}
	capped_json := build_agent_upstream_request_json('test', 'medium', &s)
	assert !capped_json.contains('PIN_REF_1')
	assert !capped_json.contains('PIN_REF_2')
	assert capped_json.contains('EXTRA_PIN_${image_agent.image_agent_max_ref_attachments - 1}')
}

fn test_agent_reference_images_invalid_fails_closed_no_mutation() {
	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:1/v1/chat/completions', 'mock-fail', '',
		'127.0.0.0/8') or { panic(err) }
	png_b64 := make_agent_test_png_b64(4, 4, 10, 20, 30)
	// 1. Over-count (> 8) must fail closed without creating session state.
	mut items := []string{}
	for _ in 0 .. image_agent.image_agent_max_ref_attachments + 1 {
		items << '{"image_b64":"${png_b64}"}'
	}
	over_map := infra.decode_json_object('{"session_id":"sess_ref_over","instruction":"x","reference_images":[${items.join(',')}]}') or {
		panic(err)
	}
	mut ln1, mut srv1, mut cli1 := open_loopback_conn_pair()
	defer {
		ln1.close() or {}
		cli1.close() or {}
	}
	h.image_agent_st.stream_image_agent_edit_map(over_map, 'req_ref_over', mut srv1)
	srv1.close() or {}
	sse1 := read_all_conn(mut cli1)
	assert sse1.contains('"error_code":"invalid_attachment"')
	// 2. Corrupt attachment fails closed with invalid_attachment and zero crash.
	bad_map := infra.decode_json_object('{"session_id":"sess_ref_exist","instruction":"second","reference_images":[{"image_b64":"bm90LWFuLWltYWdl"}]}') or {
		panic(err)
	}
	mut ln2, mut srv2, mut cli2 := open_loopback_conn_pair()
	defer {
		ln2.close() or {}
		cli2.close() or {}
	}
	h.image_agent_st.stream_image_agent_edit_map(bad_map, 'req_ref_bad', mut srv2)
	srv2.close() or {}
	sse2 := read_all_conn(mut cli2)
	assert sse2.contains('"error_code":"invalid_attachment"')
}

fn test_agent_failed_tool_call_does_not_poison_duplicate_guard() {
	ok_args := '{"ops":[{"op":"stack.create","kind":"image","name":"Overlay"}]}'
	mut mock := &MockAgentUpstreamState{
		responses: [
			['{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"f1","function":{"name":"run_layer_ops","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}'],
			['{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"f2","function":{"name":"run_layer_ops","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}'],
			['{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"f3","function":{"name":"run_layer_ops","arguments":${infra.jstr(ok_args)}}}]},"finish_reason":"tool_calls"}]}'],
			['{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"f4","function":{"name":"run_layer_ops","arguments":${infra.jstr(ok_args)}}}]},"finish_reason":"tool_calls"}]}'],
			['{"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}'],
		]
	}
	_, up_port := start_mock_agent_upstream(mut mock)
	defer { stop_mock_agent_upstream(mut mock) }
	_, mut h := agent_test_handler()
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${up_port}/v1/chat/completions', 'mock-dup', '', '127.0.0.0/8') or { panic(err) }
	req_map := infra.decode_json_object('{"session_id":"sess_dup_nopois","instruction":"test","image_b64":"${make_agent_test_png_b64(4, 4, 20, 40, 60)}"}') or { panic(err) }
	mut ln, mut srv, mut cli := open_loopback_conn_pair()
	h.image_agent_st.stream_image_agent_edit_map(req_map, 'req_dup_nopois', mut srv)
	srv.close() or {}
	sse := read_all_conn(mut cli)
	cli.close() or {}
	ln.close() or {}
	assert sse.count('"error_code":"missing_ops"') == 2 && sse.count('"error_code":"duplicate_tool_call"') == 1 && sse.contains('"status":"completed"')
}

fn build_agent_upstream_request_json(model string, reasoning_effort string, s &image_agent.ImageAgentSession) string {
	mut irh := image_agent.ImageAgentRouteState{}
	return image_agent.build_agent_upstream_request_json_with_state(mut irh, model, reasoning_effort, s, false, false)
}

fn execute_agent_tool_call(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{}
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, '', mut nil_ctx)
}

fn ia_test_epoch() i64 {
	mut irh := image_routes.ImageRoutesHandler{}
	return image_routes.get_image_interrupt_epoch(mut irh)
}

fn image_agent_tool_schemas_json() string {
	return image_agent.image_agent_tool_schemas_json_ex(false, false)
}
