// Scope: Unit and loopback HTTP handler tests for prompt-assist rate-limit and context-overflow classification (#11455).
// Targets: is_prompt_assist_rate_limit_status, is_prompt_assist_context_overflow, handle_image_prompt_assist.
// Invariants: HTTP 400 echoing token ID 429 is never rate_limited; string_above_max_length is never context_overflow; handle_image_prompt_assist returns exact error_code kinds for 429, 400, and 413.
module prompt_assist

import net
import net.http

fn serve_mock_upstream_statuses(mut l net.TcpListener, responses []string) {
	for resp in responses {
		mut conn := l.accept() or { break }
		mut buf := []u8{len: 4096}
		_ = conn.read(mut buf) or { 0 }
		conn.write_string(resp) or {}
		conn.close() or {}
	}
}

fn make_mock_http_resp(status int, status_text string, body string) string {
	return 'HTTP/1.1 ${status} ${status_text}\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
}

fn test_prompt_assist_400_token_429_and_string_above_max_length() {
	assert is_prompt_assist_rate_limit_status(429, 'upstream_http_429')
	assert is_prompt_assist_rate_limit_status(429, '')
	assert is_prompt_assist_rate_limit_status(0, 'upstream_http_429')
	assert is_prompt_assist_rate_limit_status(0, 'rate_limit_exceeded')
	assert is_prompt_assist_rate_limit_status(0, 'too_many_requests')

	assert !is_prompt_assist_rate_limit_status(400, '429')
	assert !is_prompt_assist_rate_limit_status(400, 'token_429')
	assert !is_prompt_assist_rate_limit_status(400, 'upstream_http_429')
	assert !is_prompt_assist_rate_limit_status(400, 'rate_limit_exceeded')
	assert !is_prompt_assist_rate_limit_status(400, 'too_many_requests')
	assert !is_prompt_assist_rate_limit_status(0, '429')
	assert !is_prompt_assist_rate_limit_status(0, 'token_429')

	assert !is_prompt_assist_context_overflow(400, 'string_above_max_length')
	assert !is_prompt_assist_context_overflow(413, 'string_above_max_length')
	assert !is_prompt_assist_context_overflow(0, 'string_above_max_length')
	assert is_prompt_assist_context_overflow(413, '')
	assert is_prompt_assist_context_overflow(400, 'context_length_exceeded')
	assert is_prompt_assist_context_overflow(0, 'context_overflow')

	// End-to-end handle_image_prompt_assist error-kind mapping against local mock HTTP server.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		listener.close() or {}
	}
	port := (listener.addr() or { panic(err) }).port() or { panic(err) }
	resps := [
		make_mock_http_resp(429, 'Too Many Requests', '{"error":{"code":"rate_limit_exceeded"}}'),
		make_mock_http_resp(400, 'Bad Request', '{"error":{"code":"string_above_max_length"}}'),
		make_mock_http_resp(400, 'Bad Request', '{"error":{"message":"bad token 429"}}'),
		make_mock_http_resp(413, 'Payload Too Large', '{"error":{"code":"context_length_exceeded"}}'),
	]
	srv := spawn serve_mock_upstream_statuses(mut listener, resps)
	mut st := new_prompt_assist_state()
	configure_prompt_assist_with_state(mut st, 'http://127.0.0.1:${port}/v1/chat/completions',
		'mock-model', '', '127.0.0.0/8') or { panic(err) }
	req := http.Request{
		method: .post
		data:   '{"action":"enhance","prompt":"hello"}'
	}
	r_429 := st.handle_image_prompt_assist(req)
	assert r_429.status_code == 502 && r_429.body.contains('"rate_limited"'), 'got ${r_429.body}'
	r_str_max := st.handle_image_prompt_assist(req)
	assert r_str_max.status_code == 502
		&& r_str_max.body.contains('"prompt_assist_upstream_status"'), 'got ${r_str_max.body}'
	assert !r_str_max.body.contains('"context_overflow"')
	r_tok_429 := st.handle_image_prompt_assist(req)
	assert r_tok_429.status_code == 502
		&& r_tok_429.body.contains('"prompt_assist_upstream_status"'), 'got ${r_tok_429.body}'
	assert !r_tok_429.body.contains('"rate_limited"')
	r_413 := st.handle_image_prompt_assist(req)
	assert r_413.status_code == 502 && r_413.body.contains('"context_overflow"'), 'got ${r_413.body}'
	srv.wait()
}
