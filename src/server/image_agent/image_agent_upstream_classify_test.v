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

fn test_upstream_failure_kinds_breaker_isolation_and_retry_caps() {
	t0 := i64(10_000_000_000)

	// Verify failure-kind classification mapping.
	assert classify_upstream_failure_kind(classify_upstream_error(0, 'client_disconnected', 0)) == .caller_cancel
	assert classify_upstream_failure_kind(classify_upstream_error(0, 'turn_deadline_exceeded', 0)) == .caller_cancel
	assert classify_upstream_failure_kind(classify_upstream_error(400, 'upstream_http_400', 0)) == .validation
	assert classify_upstream_failure_kind(classify_upstream_error(422, 'upstream_http_422', 0)) == .validation
	assert classify_upstream_failure_kind(classify_upstream_error(401, 'upstream_http_401', 0)) == .persistent_auth_cfg
	assert classify_upstream_failure_kind(classify_upstream_error(403, 'upstream_http_403', 0)) == .persistent_auth_cfg
	assert classify_upstream_failure_kind(classify_upstream_error(200, err_invalid_stream_idle_timeout, 0)) == .timeout
	assert classify_upstream_failure_kind(classify_upstream_error(504, 'upstream_http_504', 0)) == .timeout
	assert classify_upstream_failure_kind(classify_upstream_error(408, 'upstream_http_408', 0)) == .timeout
	assert classify_upstream_error(408, 'upstream_http_408', 0).retryable
	assert classify_upstream_failure_kind(classify_upstream_error(0, 'invalid_timeout_parameter', 0)) == .validation
	assert classify_upstream_failure_kind(classify_upstream_error(400, 'invalid_timeout_parameter', 0)) == .validation
	assert !classify_upstream_error(0, 'invalid_timeout_parameter', 0).retryable
	assert classify_upstream_failure_kind(classify_upstream_error(429, 'upstream_http_429', 0)) == .transient_5xx
	assert classify_upstream_failure_kind(classify_upstream_error(503, 'upstream_http_503', 0)) == .transient_5xx

	// Verify H147 separate low retry cap for timeout vs fast 429/503.
	assert upstream_retry_cap_for_kind(.caller_cancel) == 0
	assert upstream_retry_cap_for_kind(.validation) == 0
	assert upstream_retry_cap_for_kind(.persistent_auth_cfg) == 0
	timeout_cap := upstream_retry_cap_for_kind(.timeout)
	fast_cap := upstream_retry_cap_for_kind(.transient_5xx)
	assert timeout_cap >= 1 && timeout_cap <= 3 && timeout_cap < fast_cap

	// caller_cancel and validation MUST NOT increment consecutive_fails or open cooldown.
	mut br_imm := UpstreamAvailabilityTracker{}
	for _ in 0 .. 5 {
		br_imm.record_failure_kind(t0, 0, .caller_cancel)
		br_imm.record_failure_kind(t0, 5000, .validation)
		assert br_imm.state == .closed
		assert br_imm.consecutive_fails == 0
		ok_c, is_pc, _ := br_imm.allow_request_with_token(t0 + 1)
		assert ok_c && !is_pc
	}

	// Half-open probe token isolation: stale tokens and token 0 cannot release or trip active probe.
	br_imm.record_failure_kind(t0, 0, .persistent_auth_cfg)
	assert br_imm.state == .open
	assert br_imm.consecutive_fails == 1
	ok_blk, _, _ := br_imm.allow_request_with_token(t0 + 1)
	assert !ok_blk
	t_after := t0 + upstream_breaker_open_duration_ns + 1
	ok1, is_p1, tok1 := br_imm.allow_request_with_token(t_after)
	assert ok1 && is_p1 && tok1 > 0
	assert br_imm.state == .half_open
	// Token 0 (from a request admitted while closed) cannot release or fail the half-open probe.
	br_imm.record_failure_kind_with_token(t_after, 0, .transient_5xx, u64(0))
	assert br_imm.state == .half_open
	ok_dup1, _, _ := br_imm.allow_request_with_token(t_after + 1)
	assert !ok_dup1
	// Matching token on caller_cancel releases probe without tripping.
	br_imm.record_failure_kind_with_token(t_after, 0, .caller_cancel, tok1)
	assert br_imm.state == .half_open
	assert br_imm.consecutive_fails == 1
	ok2, is_p2, tok2 := br_imm.allow_request_with_token(t_after + 1)
	assert ok2 && is_p2 && tok2 != tok1
	// Stale tok1 cannot release or fail probe tok2.
	br_imm.release_probe_token(tok1)
	ok_dup2, _, _ := br_imm.allow_request_with_token(t_after + 2)
	assert !ok_dup2
	br_imm.record_failure_kind_with_token(t_after + 2, 0, .transient_5xx, tok1)
	assert br_imm.state == .half_open
	br_imm.record_failure_kind_with_token(t_after + 3, 0, .validation, tok2)
	assert br_imm.state == .half_open
	assert br_imm.consecutive_fails == 1

	// Concurrent half-open race: exactly 1 of 2 goroutines wins probe admission.
	mut br_race := &UpstreamAvailabilityTracker{}
	br_race.record_failure_kind(t0, 0, .persistent_auth_cfg)
	ch_race := chan bool{cap: 2}
	for _ in 0 .. 2 {
		spawn fn (mut b UpstreamAvailabilityTracker, ts i64, out chan bool) {
			ok, _, _ := b.allow_request_with_token(ts)
			out <- ok
		}(mut br_race, t_after, ch_race)
	}
	w1 := <-ch_race
	w2 := <-ch_race
	assert (w1 && !w2) || (!w1 && w2)

	// retry_after_ms > 0 opens breaker on 1st failure even for transient_5xx.
	mut br_ra := UpstreamAvailabilityTracker{}
	br_ra.record_failure_kind(t0, 2000, .transient_5xx)
	assert br_ra.state == .open && br_ra.consecutive_fails == 1
	ok_ra, _, _ := br_ra.allow_request_with_token(t0 + 1_000_000)
	assert !ok_ra

	// timeout opens after upstream_breaker_timeout_threshold (2) failures.
	mut br_to := UpstreamAvailabilityTracker{}
	br_to.record_failure_kind(t0, 0, .timeout)
	assert br_to.state == .closed && br_to.consecutive_fails == 1
	br_to.record_failure_kind(t0, 0, .timeout)
	assert br_to.state == .open && br_to.consecutive_fails == 2

	// transient_5xx and backwards-compatible record_failure open on 3rd failure.
	mut br_5xx := UpstreamAvailabilityTracker{}
	br_5xx.record_failure(t0, 0)
	assert br_5xx.state == .closed && br_5xx.consecutive_fails == 1
	br_5xx.record_failure_kind(t0, 0, .transient_5xx)
	assert br_5xx.state == .closed && br_5xx.consecutive_fails == 2
	br_5xx.record_failure(t0, 0)
	assert br_5xx.state == .open && br_5xx.consecutive_fails == 3
}
