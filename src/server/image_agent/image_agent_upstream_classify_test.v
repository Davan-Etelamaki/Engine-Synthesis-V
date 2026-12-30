// Scope: Unit and loopback socket tests for upstream HTTP 400 token-ID-429, string_above_max_length,
//        allowlisted Retry-After statuses, split-packet/chunked HTTP 400 reading, and breaker gen/timeout invariants.
// Targets: classify_upstream_error, read_bounded_upstream_error_body, stream_agent_turn_http_once, UpstreamAvailabilityTracker.
// Invariants: bare 429 in HTTP 400 never rate-limits; timeout uses separate streak + min_duration with rollback/neg-ts safety;
//             stale admit_gen successes and failures cannot corrupt open, half-open, or post-recovery closed epochs.
module image_agent

import net
import net.ssl
import server.prompt_assist
import sys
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
	_, _, _, gen_imm := br_imm.allow_request_with_gen(t0)
	for _ in 0 .. 5 {
		br_imm.record_failure_kind_with_token_and_gen(t0, 0, .caller_cancel, u64(0), gen_imm)
		br_imm.record_failure_kind_with_token_and_gen(t0, 5000, .validation, u64(0), gen_imm)
		assert br_imm.state == .closed
		assert br_imm.consecutive_fails == 0
		ok_c, is_pc, _, _ := br_imm.allow_request_with_gen(t0 + 1)
		assert ok_c && !is_pc
	}

	// Half-open probe token isolation: stale tokens/gens and token 0 cannot release or trip active probe.
	br_imm.record_failure_kind_with_token_and_gen(t0, 0, .persistent_auth_cfg, u64(0), gen_imm)
	assert br_imm.state == .open
	assert br_imm.consecutive_fails == 1
	ok_blk, _, _, _ := br_imm.allow_request_with_gen(t0 + 1)
	assert !ok_blk
	t_after := t0 + upstream_breaker_open_duration_ns + 1
	ok1, is_p1, tok1, gen1 := br_imm.allow_request_with_gen(t_after)
	assert ok1 && is_p1 && tok1 > 0
	assert br_imm.state == .half_open
	// Token 0 (from a request admitted while closed) cannot release or fail the half-open probe.
	br_imm.record_failure_kind_with_token_and_gen(t_after, 0, .transient_5xx, u64(0), gen_imm)
	assert br_imm.state == .half_open
	ok_dup1, _, _, _ := br_imm.allow_request_with_gen(t_after + 1)
	assert !ok_dup1
	// Matching token and gen on caller_cancel releases probe without tripping.
	br_imm.record_failure_kind_with_token_and_gen(t_after, 0, .caller_cancel, tok1, gen1)
	assert br_imm.state == .half_open
	assert br_imm.consecutive_fails == 1
	ok2, is_p2, tok2, gen2 := br_imm.allow_request_with_gen(t_after + 1)
	assert ok2 && is_p2 && tok2 != tok1 && gen2 != gen1
	// Stale tok1/gen1 cannot release or fail probe tok2.
	br_imm.release_probe_token(tok1)
	ok_dup2, _, _, _ := br_imm.allow_request_with_gen(t_after + 2)
	assert !ok_dup2
	br_imm.record_failure_kind_with_token_and_gen(t_after + 2, 0, .transient_5xx, tok1, gen1)
	assert br_imm.state == .half_open
	br_imm.record_failure_kind_with_token_and_gen(t_after + 3, 0, .validation, tok2, gen2)
	assert br_imm.state == .half_open
	assert br_imm.consecutive_fails == 1

	// Concurrent half-open race: exactly 1 of 2 goroutines wins probe admission.
	mut br_race := &UpstreamAvailabilityTracker{}
	_, _, _, gen_race := br_race.allow_request_with_gen(t0)
	br_race.record_failure_kind_with_token_and_gen(t0, 0, .persistent_auth_cfg, u64(0), gen_race)
	ch_race := chan bool{cap: 2}
	for _ in 0 .. 2 {
		spawn fn (mut b UpstreamAvailabilityTracker, ts i64, out chan bool) {
			ok, _, _, _ := b.allow_request_with_gen(ts)
			out <- ok
		}(mut br_race, t_after, ch_race)
	}
	w1 := <-ch_race
	w2 := <-ch_race
	assert (w1 && !w2) || (!w1 && w2)

	// retry_after_ms > 0 opens breaker on 1st failure even for transient_5xx.
	mut br_ra := UpstreamAvailabilityTracker{}
	_, _, _, gen_ra := br_ra.allow_request_with_gen(t0)
	br_ra.record_failure_kind_with_token_and_gen(t0, 2000, .transient_5xx, u64(0), gen_ra)
	assert br_ra.state == .open && br_ra.consecutive_fails == 1
	ok_ra, _, _, _ := br_ra.allow_request_with_gen(t0 + 1_000_000)
	assert !ok_ra

	// timeout uses its own streak counter gated by upstream_breaker_timeout_min_duration_ns.
	mut br_to := UpstreamAvailabilityTracker{}
	_, _, _, gen_to := br_to.allow_request_with_gen(t0)
	br_to.record_failure_kind_with_token_and_gen(t0, 0, .timeout, u64(0), gen_to)
	assert br_to.state == .closed && br_to.timeout_fails == 1 && br_to.consecutive_fails == 0
	br_to.record_failure_kind_with_token_and_gen(t0 + upstream_breaker_timeout_min_duration_ns - 1,
		0, .timeout, u64(0), gen_to)
	assert br_to.state == .closed && br_to.timeout_fails == 2 && br_to.consecutive_fails == 0
	br_to.record_failure_kind_with_token_and_gen(t0 + upstream_breaker_timeout_min_duration_ns, 0,
		.timeout, u64(0), gen_to)
	assert br_to.state == .open && br_to.timeout_fails == 3 && br_to.consecutive_fails == 0

	// transient_5xx opens on 3rd current-epoch failure.
	mut br_5xx := UpstreamAvailabilityTracker{}
	_, _, _, gen_5xx := br_5xx.allow_request_with_gen(t0)
	br_5xx.record_failure_kind_with_token_and_gen(t0, 0, .transient_5xx, u64(0), gen_5xx)
	assert br_5xx.state == .closed && br_5xx.consecutive_fails == 1
	br_5xx.record_failure_kind_with_token_and_gen(t0, 0, .transient_5xx, u64(0), gen_5xx)
	assert br_5xx.state == .closed && br_5xx.consecutive_fails == 2
	br_5xx.record_failure_kind_with_token_and_gen(t0, 0, .transient_5xx, u64(0), gen_5xx)
	assert br_5xx.state == .open && br_5xx.consecutive_fails == 3
}

fn test_upstream_breaker_timeout_span_and_admit_gen_oracle() {
	t0 := i64(20_000_000_000)

	// (a) Timeout burst strictly below upstream_breaker_timeout_min_duration_ns stays closed.
	mut br_burst := UpstreamAvailabilityTracker{}
	_, _, _, gen_b := br_burst.allow_request_with_gen(t0)
	for i in 0 .. 5 {
		br_burst.record_failure_kind_with_token_and_gen(t0 + i64(i) * 1_000_000_000, 0, .timeout,
			u64(0), gen_b)
		assert br_burst.state == .closed
		assert br_burst.timeout_fails == i + 1
		assert br_burst.consecutive_fails == 0
	}
	ok_b, _, _, _ := br_burst.allow_request_with_gen(t0 + 5_000_000_000)
	assert ok_b

	// (b) Timeout streak spanning >= upstream_breaker_timeout_min_duration_ns trips open.
	br_burst.record_failure_kind_with_token_and_gen(t0 + upstream_breaker_timeout_min_duration_ns,
		0, .timeout, u64(0), gen_b)
	assert br_burst.state == .open
	ok_b_open, _, _, _ := br_burst.allow_request_with_gen(t0 + upstream_breaker_timeout_min_duration_ns + 1)
	assert !ok_b_open

	// (b2) Negative first timeout does not arm streak; clock rollback resets timeout_first_ns and timeout_fails=1.
	mut br_clk := UpstreamAvailabilityTracker{}
	_, _, _, gen_clk := br_clk.allow_request_with_gen(t0)
	br_clk.record_failure_kind_with_token_and_gen(-5, 0, .timeout, u64(0), gen_clk)
	assert br_clk.state == .closed && br_clk.timeout_fails == 0 && br_clk.timeout_first_ns == 0
	br_clk.record_failure_kind_with_token_and_gen(t0, 0, .timeout, u64(0), gen_clk)
	br_clk.record_failure_kind_with_token_and_gen(t0 + 5_000_000_000, 0, .timeout, u64(0), gen_clk)
	assert br_clk.timeout_fails == 2 && br_clk.state == .closed
	br_clk.record_failure_kind_with_token_and_gen(t0 - 1_000_000_000, 0, .timeout, u64(0), gen_clk)
	assert br_clk.timeout_fails == 1 && br_clk.timeout_first_ns == t0 - 1_000_000_000
	br_clk.record_failure_kind_with_token_and_gen(-5, 0, .timeout, u64(0), gen_clk)
	assert br_clk.state == .closed && br_clk.timeout_fails == 1
	assert br_clk.timeout_first_ns == t0 - 1_000_000_000
	// Negative ts and rollback also check saturating open_until_ns with max i64.
	br_clk.record_failure_kind_with_token_and_gen(i64(0x7fff_ffff_ffff_fff0), 0,
		.persistent_auth_cfg, u64(0), gen_clk)
	assert br_clk.state == .open && br_clk.open_until_ns == i64(0x7fff_ffff_ffff_ffff)

	// (c) Stale admit_gen late success/failure cannot close open breaker, hijack half-open probe, or corrupt new epoch.
	mut br_gen := UpstreamAvailabilityTracker{}
	ok0, is_p0, _, gen0 := br_gen.allow_request_with_gen(t0)
	assert ok0 && !is_p0
	br_gen.record_failure_kind_with_token_and_gen(t0, 0, .persistent_auth_cfg, u64(0), gen0)
	assert br_gen.state == .open
	old_until := br_gen.open_until_ns
	// Stale gen0 failure cannot alter open_until_ns.
	br_gen.record_failure_kind_with_token_and_gen(t0 + 60_000_000_000, 0, .persistent_auth_cfg,
		u64(0), gen0)
	assert br_gen.open_until_ns == old_until
	// Current-epoch failure while open extends monotonically without shrinking.
	open_gen := br_gen.breaker_gen
	br_gen.record_failure_kind_with_token_and_gen(t0 - 10_000_000_000, 0, .persistent_auth_cfg,
		u64(0), open_gen)
	assert br_gen.open_until_ns == old_until
	// Pre-open success arrives after breaker opened: ignored.
	br_gen.record_success_with_gen(gen0)
	assert br_gen.state == .open
	t_half := t0 + upstream_breaker_open_duration_ns + 1
	ok_p1, is_p1, tok1, gen1 := br_gen.allow_request_with_gen(t_half)
	assert ok_p1 && is_p1 && tok1 > 0 && gen1 != gen0
	assert br_gen.state == .half_open
	// Pre-open success arrives during active half-open probe: ignored.
	br_gen.record_success_with_gen(gen0)
	assert br_gen.state == .half_open
	ok_dup, _, _, _ := br_gen.allow_request_with_gen(t_half + 1)
	assert !ok_dup
	// Probe 1 released -> its gen1 is invalidated and cannot hijack probe 2.
	br_gen.release_probe_token(tok1)
	br_gen.record_success_with_gen(gen1)
	assert br_gen.state == .half_open
	ok_p2, is_p2, tok2, gen2 := br_gen.allow_request_with_gen(t_half + 2)
	assert ok_p2 && is_p2 && tok2 > tok1 && gen2 != gen1
	br_gen.record_success_with_gen(gen1)
	assert br_gen.state == .half_open
	// Active probe 2 succeeds with matching gen2 -> closes cleanly.
	br_gen.record_success_with_gen(gen2)
	assert br_gen.state == .closed && br_gen.consecutive_fails == 0 && br_gen.timeout_fails == 0
	// Late pre-outage gen0 success/failure must not wipe or increment counts in the new closed epoch.
	_, _, _, gen_post := br_gen.allow_request_with_gen(t_half + 3)
	br_gen.record_failure_kind_with_token_and_gen(t_half + 3, 0, .transient_5xx, u64(0), gen_post)
	br_gen.record_failure_kind_with_token_and_gen(t_half + 3, 0, .timeout, u64(0), gen_post)
	assert br_gen.consecutive_fails == 1 && br_gen.timeout_fails == 1
	br_gen.record_success_with_gen(gen0)
	br_gen.record_failure_kind_with_token_and_gen(t_half + 4, 0, .persistent_auth_cfg, u64(0), gen0)
	assert br_gen.state == .closed && br_gen.consecutive_fails == 1 && br_gen.timeout_fails == 1

	// (d) Inner non-retryable/validation errors do not trip or clear; healthy same-gen success resets both streaks.
	mut br_rec := UpstreamAvailabilityTracker{}
	ok_r, _, _, gen_r := br_rec.allow_request_with_gen(t0)
	assert ok_r
	br_rec.record_failure_kind_with_token_and_gen(t0, 0, .timeout, u64(0), gen_r)
	br_rec.record_failure_kind_with_token_and_gen(t0 + 1_000_000, 0, .transient_5xx, u64(0), gen_r)
	br_rec.record_failure_kind_with_token_and_gen(t0 + 2_000_000, 0, .validation, u64(0), gen_r)
	assert br_rec.state == .closed && br_rec.timeout_fails == 1 && br_rec.consecutive_fails == 1
	br_rec.record_success_with_gen(gen_r)
	assert br_rec.state == .closed && br_rec.timeout_fails == 0 && br_rec.consecutive_fails == 0
	// A subsequent timeout starts a fresh min_duration window from t_new.
	t_new := t0 + upstream_breaker_timeout_min_duration_ns + 5_000_000_000
	br_rec.record_failure_kind_with_token_and_gen(t_new, 0, .timeout, u64(0), gen_r)
	assert br_rec.state == .closed && br_rec.timeout_fails == 1
	br_rec.record_failure_kind_with_token_and_gen(t_new + 1_000_000_000, 0, .timeout, u64(0), gen_r)
	assert br_rec.state == .closed && br_rec.timeout_fails == 2
}

fn test_stream_agent_turn_tcp_rst_vs_graceful_eof() {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	listener.set_accept_timeout(2 * time.second)
	defer {
		listener.close() or {}
	}
	port := (listener.addr() or { panic(err) }).port() or { panic(err) }
	target := prompt_assist.PromptAssistUrl{
		scheme:      'http'
		host:        '127.0.0.1'
		port:        port
		host_header: '127.0.0.1:${port}'
		path:        '/v1/chat/completions'
		pinned_ip:   '127.0.0.1'
		is_v6:       false
	}
	epoch_fn := fn () i64 {
		return i64(0)
	}
	mut dummy_client := net.TcpConn{
		handle: -1
	}
	deadline := time.sys_mono_now() + 3 * 1_000_000_000

	// 1. Closing with unread request bytes triggers TCP RST (ECONNRESET), which MUST return
	//    upstream_stream_error (fails immediately if line 1101 `msg == 'none'` is flipped to `!=`).
	t_rst := spawn fn (mut l net.TcpListener) {
		mut s := l.accept() or { return }
		_, _ := sys.poll_single(s.handle, sys.pollin, 1000)
		// Call raw POSIX close (skipping vlib TcpSocket.close's shutdown) so unread
		// request bytes in sk_receive_queue emit a real TCP RST (ECONNRESET).
		_ = sys.close(s.handle)
	}(mut listener)
	_, err_rst := stream_agent_turn_http_once(target, '', '{}', 1, deadline, 0, 0, epoch_fn, mut
		dummy_client)
	t_rst.wait()
	assert err_rst == 'upstream_stream_error', 'expected upstream_stream_error on TCP RST, got "${err_rst}"'

	// 2. Draining request bytes before close yields graceful FIN/EOF -> invalid_stream_unexpected_eof.
	t_eof := spawn fn (mut l net.TcpListener) {
		mut s := l.accept() or { return }
		defer {
			s.close() or {}
		}
		s.set_read_timeout(500 * time.millisecond)
		mut drain := []u8{len: 1024}
		mut total := 0
		mut seen := []u8{}
		for total < 4096 {
			n := s.read(mut drain) or { break }
			if n <= 0 {
				break
			}
			total += n
			seen << drain[..n]
			if seen.len >= 2 && seen[seen.len - 2] == `{` && seen[seen.len - 1] == `}` {
				break
			}
		}
	}(mut listener)
	_, err_eof := stream_agent_turn_http_once(target, '', '{}', 1, deadline, 0, 0, epoch_fn, mut
		dummy_client)
	t_eof.wait()
	assert err_eof == err_invalid_stream_unexpected_eof, 'expected ${err_invalid_stream_unexpected_eof} on graceful EOF, got "${err_eof}"'
}
