// Scope: Unit and loopback socket tests for upstream HTTP 400 token-ID-429, string_above_max_length,
//        allowlisted Retry-After statuses, and bounded split-packet/chunked HTTP 400 body reading (#11455).
// Targets: classify_upstream_error, read_bounded_upstream_error_body, decode_chunked_error_body_prefix.
// Invariants: bare 429 inside HTTP 400 payloads is never rate_limited or retryable; non-retryable 4xx ignore Retry-After; string_above_max_length is client_error; split/chunked 400 bodies extract error.code cleanly.
module image_agent

import net
import net.ssl
import server.prompt_assist
import time

fn test_classify_upstream_error_400_token_429_and_string_above_max_length() {
	// HTTP 400 echoing token ID 429 or too_many_requests must NOT classify as rate_limited or retryable.
	for code in ['429', 'invalid_token_429', 'upstream_http_429', 'token 429 out of range',
		'too_many_requests'] {
		info := classify_upstream_error(400, code, 0)
		assert info.class == .context_overflow, 'HTTP 400 code "${code}" expected context_overflow, got ${info.class}'
		assert info.code == 'upstream_http_400', 'HTTP 400 code "${code}" expected upstream_http_400, got ${info.code}'
		assert !info.retryable, 'HTTP 400 with code "${code}" must not be retryable'
	}
	// Non-retryable 4xx statuses must ignore Retry-After and never classify as rate_limited.
	for st in [400, 404, 405, 406, 409, 410, 413, 414, 415, 422, 451] {
		info_ra := classify_upstream_error(st, 'upstream_http_${st}', 5000)
		assert info_ra.class != .rate_limited, 'HTTP ${st} with Retry-After must not be rate_limited'
		assert !info_ra.retryable, 'HTTP ${st} with Retry-After must not be retryable'
	}

	// Bare 429 with unset status must not be classified as rate_limited; explicit codes work.
	bare := classify_upstream_error(0, 'token_429', 0)
	assert bare.class == .client_error && !bare.retryable
	tmr_unset := classify_upstream_error(0, 'too_many_requests', 0)
	assert tmr_unset.class == .rate_limited && tmr_unset.retryable

	// string_above_max_length must NOT be classified as context_overflow or rate_limited.
	for st in [0, 400, 413] {
		s_info := classify_upstream_error(st, 'string_above_max_length', 0)
		assert s_info.class == .client_error, 'status=${st} string_above_max_length must be client_error'
		assert s_info.code == 'string_above_max_length'
		assert !s_info.retryable
	}

	// True HTTP 429 and 503 with Retry-After stay rate_limited and retryable.
	rl429 := classify_upstream_error(429, 'upstream_http_429', 2000)
	assert rl429.class == .rate_limited && rl429.retryable && rl429.retry_after_ms == 2000
	rl503 := classify_upstream_error(503, 'upstream_http_503', 3000)
	assert rl503.class == .rate_limited && rl503.retryable && rl503.retry_after_ms == 3000
}

fn test_read_bounded_upstream_error_body_split_and_chunked() {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		listener.close() or {}
	}
	port := (listener.addr() or { panic(err) }).port() or { panic(err) }
	addr := '127.0.0.1:${port}'
	mut nil_ssl := &ssl.SSLConn(unsafe { nil })
	deadline := time.sys_mono_now() + 2 * 1_000_000_000

	// 1. Split-packet Content-Length HTTP 400 body.
	body1 := '{"error":{"code":"string_above_max_length","message":"token 429 too long"}}'
	t1 := spawn fn (mut l net.TcpListener, payload string) {
		mut s := l.accept() or { return }
		defer {
			s.close() or {}
		}
		s.write_string(payload) or {}
	}(mut listener, body1[12..])
	mut c1 := net.dial_tcp(addr) or { panic(err) }
	c1.set_read_timeout(500 * time.millisecond)
	got1 := read_bounded_upstream_error_body(body1[..12].bytes(), false, true, i64(body1.len),
		false, mut nil_ssl, mut c1, deadline)
	c1.close() or {}
	t1.wait()
	assert prompt_assist.extract_upstream_error_code(got1) == 'string_above_max_length'

	// 2. Split-packet chunked HTTP 400 body.
	c_part1 := '14\r\n' + body1[..20] + '\r\n'
	rem_hex := (body1.len - 20).hex()
	c_part2 := '${rem_hex}\r\n' + body1[20..] + '\r\n0\r\n\r\n'
	t2 := spawn fn (mut l net.TcpListener, payload string) {
		mut s := l.accept() or { return }
		defer {
			s.close() or {}
		}
		s.write_string(payload) or {}
	}(mut listener, c_part2)
	mut c2 := net.dial_tcp(addr) or { panic(err) }
	c2.set_read_timeout(500 * time.millisecond)
	got2 := read_bounded_upstream_error_body(c_part1.bytes(), true, false, 0, false, mut nil_ssl, mut
		c2, deadline)
	c2.close() or {}
	t2.wait()
	assert prompt_assist.extract_upstream_error_code(got2) == 'string_above_max_length'
}
