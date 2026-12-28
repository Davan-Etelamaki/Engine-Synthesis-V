// Scope: Unit and adversarial tests for image-agent upstream HTTP/SSE resilience helpers.
// Targets: parse_retry_after_ms, parse_upstream_content_length, classify_upstream_error, UpstreamAvailabilityTracker, SseSequenceCursor, process_upstream_sse_event_data_ex.
// Invariants: Retry-After clamped to 60s, 401/403 never retry on Retry-After, status-only diagnostics, Content-Length rejects overflow/duplicates/bad framing, 64 KiB header cap, circuit breaker half-open single probe + release_probe, gapless non-duplicate SSE reattach, truncated JSON emits invalid_stream_truncated_json, Rule 43 error stripping, tool_call cap + emitted_output flag, poll-based interruptible wait.
module server

import net
import strings
import time

fn test_retry_after_delta_and_http_date_parsing() {
	// Delta-seconds: normal, zero, clamped above 60s.
	d1, ok1 := parse_retry_after_ms('5', 1_700_000_000)
	assert ok1 && d1 == 5000
	d0, ok0 := parse_retry_after_ms('0', 1_700_000_000)
	assert ok0 && d0 == 0
	dc, okc := parse_retry_after_ms('999', 1_700_000_000)
	assert okc && dc == upstream_retry_after_max_ms
	d_huge, ok_huge := parse_retry_after_ms('999999999999999999999999999', 1_700_000_000)
	assert ok_huge && d_huge == upstream_retry_after_max_ms

	// IMF-fixdate HTTP-date: future, past, malformed.
	base_s, base_ok := parse_imf_fixdate_unix_s('Sun, 06 Nov 1994 08:49:37 GMT')
	assert base_ok
	df, okf := parse_retry_after_ms('Sun, 06 Nov 1994 08:49:49 GMT', base_s)
	assert okf && df == 12_000
	dp, okp := parse_retry_after_ms('Sun, 06 Nov 1994 08:49:00 GMT', base_s)
	assert okp && dp == 0
	_, bad_date := parse_retry_after_ms('not-a-date', base_s)
	assert !bad_date
	_, empty_ra := parse_retry_after_ms('   ', base_s)
	assert !empty_ra
}

fn test_content_length_bounds_and_invalid_framing() {
	assert (parse_upstream_content_length('0') or { panic(err) }) == 0
	assert (parse_upstream_content_length('4096') or { panic(err) }) == 4096
	assert (parse_upstream_content_length('${upstream_max_content_length_bytes}') or {
		panic(err)
	}) == upstream_max_content_length_bytes

	// Oversized Content-Length rejected fail-closed.
	mut got_err := ''
	_ = parse_upstream_content_length('${upstream_max_content_length_bytes + 1}') or {
		got_err = err.msg()
		0
	}
	assert got_err == 'upstream_stream_too_large'

	// Malformed/negative values rejected with invalid_stream_bad_framing.
	for bad in ['', '-1', '12abc', '12.34'] {
		got_err = ''
		_ = parse_upstream_content_length(bad) or {
			got_err = err.msg()
			0
		}
		assert got_err == err_invalid_stream_bad_framing
	}
}

fn test_error_classifier_rate_limit_veto_and_status_only_auth() {
	// Auth status codes (401/403) MUST remain non-retryable even if paired with Retry-After.
	auth_ra_403 := classify_upstream_error(403, 'upstream_http_403', 3000)
	assert auth_ra_403.class == .auth_failed
	assert !auth_ra_403.retryable
	assert auth_ra_403.retry_after_ms == 0

	auth_ra_401 := classify_upstream_error(401, 'upstream_http_401', 5000)
	assert auth_ra_401.class == .auth_failed
	assert !auth_ra_401.retryable
	assert auth_ra_401.retry_after_ms == 0

	rl_503 := classify_upstream_error(503, 'upstream_http_503', 3000)
	assert rl_503.class == .rate_limited
	assert rl_503.retryable
	assert rl_503.retry_after_ms == 3000

	rl := classify_upstream_error(429, 'upstream_http_429', 0)
	assert rl.class == .rate_limited
	assert rl.retryable

	// Status-only 401/403 diagnostics without raw upstream body snippets.
	a401 := classify_upstream_error(401, 'upstream_http_401', 0)
	assert a401.class == .auth_failed
	assert !a401.retryable
	assert a401.code == 'upstream_http_401'

	a403 := classify_upstream_error(403, 'upstream_http_403', 0)
	assert a403.class == .auth_failed
	assert !a403.retryable
	assert a403.code == 'upstream_http_403'

	// InvalidStream sub-codes classify cleanly (max_tokens_exceeded non-retryable).
	for code in [
		err_invalid_stream_truncated_json,
		err_invalid_stream_bad_framing,
		err_invalid_stream_unexpected_eof,
		err_invalid_stream_idle_timeout,
		err_invalid_stream_thinking_only_response,
		err_invalid_stream_no_finish_reason,
		err_invalid_stream_malformed_function_call,
		err_invalid_stream_max_tokens_exceeded,
	] {
		info := classify_upstream_error(200, code, 0)
		assert info.class == .invalid_stream
		assert info.retryable == (code != err_invalid_stream_max_tokens_exceeded)
		assert info.code == code
	}

	assert classify_agent_stream_outcome(&AgentTurnStreamResult{
		content:       'ok'
		finish_reason: 'stop'
	}) == ''
	assert classify_agent_stream_outcome(&AgentTurnStreamResult{
		content:       'partial'
		finish_reason: 'length'
	}) == err_invalid_stream_max_tokens_exceeded
	assert classify_agent_stream_outcome(&AgentTurnStreamResult{
		reasoning:     'pondering only'
		finish_reason: 'stop'
	}) == err_invalid_stream_thinking_only_response
	assert classify_agent_stream_outcome(&AgentTurnStreamResult{
		content: 'missing finish'
	}) == err_invalid_stream_no_finish_reason
	assert classify_agent_stream_outcome(&AgentTurnStreamResult{
		finish_reason: 'malformed_function_call'
	}) == err_invalid_stream_malformed_function_call
	assert classify_agent_stream_outcome(&AgentTurnStreamResult{
		finish_reason: 'tool_calls'
		tool_calls:    [
			ImageAgentToolCall{
				id:        'c1'
				name:      'op'
				arguments: '{"broken":'
			},
		]
	}) == err_invalid_stream_malformed_function_call

	// Context overflow and cancellation are non-retryable here.
	assert classify_upstream_error(413, 'upstream_http_413', 0).class == .context_overflow
	assert !classify_upstream_error(413, 'upstream_http_413', 0).retryable
	assert classify_upstream_error(0, 'client_disconnected', 0).class == .cancelled
	assert !classify_upstream_error(0, 'client_disconnected', 0).retryable
}

fn test_upstream_availability_tracker_circuit_breaker_and_half_open_probe() {
	mut br := UpstreamAvailabilityTracker{}
	t0 := i64(1_000_000_000)
	assert br.allow_request(t0)

	// Opens after failure_threshold consecutive failures.
	br.record_failure(t0, 0)
	assert br.state == .closed
	br.record_failure(t0, 0)
	assert br.state == .closed
	br.record_failure(t0, 0)
	assert br.state == .open
	assert !br.allow_request(t0 + 1_000_000)

	// Transitions to half_open after cooldown and admits exactly 1 probe.
	t_after := t0 + upstream_breaker_open_duration_ns + 1
	assert br.allow_request(t_after)
	assert br.state == .half_open
	assert !br.allow_request(t_after + 1)

	// Probe success closes breaker cleanly.
	br.record_success()
	assert br.state == .closed
	assert br.consecutive_fails == 0
	assert br.allow_request(t_after + 2)

	// Re-open and verify release_probe prevents permanent half-open wedge.
	br.record_failure(t0, 0)
	br.record_failure(t0, 0)
	br.record_failure(t0, 0)
	assert br.state == .open
	assert br.allow_request(t_after)
	assert br.state == .half_open
	assert !br.allow_request(t_after + 1)
	br.release_probe()
	assert br.state == .half_open
	assert br.allow_request(t_after + 2)
	// Expired turn_deadline_exceeded must not leave half-open wedged either.
	br.release_probe()
	mut dummy := net.TcpConn{}
	if _ := stream_agent_turn_http_with_retry(PromptAssistUrl{}, '', '{}', 1, time.sys_mono_now() - 1,
		get_image_interrupt_epoch(), mut br, mut dummy)
	{
		assert false, 'expected turn_deadline_exceeded'
	} else {
		assert err.msg() == 'turn_deadline_exceeded'
	}
	assert br.state == .half_open
	assert br.allow_request(t_after + 3)
	// release_probe is a no-op when closed or open.
	br.record_success()
	br.release_probe()
	assert br.state == .closed
}

fn test_sse_sequence_cursor_gapless_non_duplicate_reattach() {
	mut cur := SseSequenceCursor{
		last_seq:         5
		resume_after_seq: 5
	}
	assert !cur.should_process('3')
	assert !cur.should_process('5')
	assert cur.should_process('6')
	assert !cur.should_process('6')
	assert cur.last_seq == 6
	assert cur.should_process('7')
	assert cur.last_seq == 7
	// Events without id still pass through.
	assert cur.should_process('')
}

fn test_process_upstream_sse_event_truncated_json_subcode() {
	mut r_sb := strings.new_builder(16)
	mut c_sb := strings.new_builder(16)
	mut tcs := map[int]AgentToolCallBuilder{}
	mut redir := map[int]int{}
	mut fr := []string{}
	mut emitted := [false]
	mut dummy := net.TcpConn{}
	mut got_err := ''
	_ = process_upstream_sse_event_data_ex('{"choices":[{"delta":', 1, mut r_sb, mut c_sb, mut
		tcs, mut redir, mut fr, mut emitted, mut dummy) or {
		got_err = err.msg()
		false
	}
	assert got_err == err_invalid_stream_truncated_json
	assert !emitted[0]
}

fn test_parse_upstream_status_line_strict_validation() {
	assert (parse_upstream_status_line('HTTP/1.1 200 OK') or { panic(err) }) == 200
	assert (parse_upstream_status_line('HTTP/2 429') or { panic(err) }) == 429
	for bad in ['', 'HTTP/1.1', 'BAD/1.0 200 OK', 'HTTP/1.1 abc', 'HTTP/1.1 99', 'HTTP/1.1 600',
		'HTTP/1.1 2000'] {
		mut got_err := ''
		_ = parse_upstream_status_line(bad) or {
			got_err = err.msg()
			0
		}
		assert got_err == err_invalid_stream_bad_framing
	}
}

fn test_upstream_header_dup_cl_and_cap_and_sse_hardening() {
	// Valid single Content-Length passes.
	st, chunked, has_cl, cl, ra := parse_upstream_response_headers('HTTP/1.1 200 OK\r\nContent-Length: 128\r\nRetry-After: 4',
		1_700_000_000) or { panic(err) }
	assert st == 200 && !chunked && has_cl && cl == 128 && ra == 4000

	// Duplicate Content-Length rejected fail-closed.
	mut dup_err := ''
	_, _, _, _, _ = parse_upstream_response_headers('HTTP/1.1 200 OK\r\nContent-Length: 10\r\nContent-Length: 20',
		1_700_000_000) or {
		dup_err = err.msg()
		0, false, false, i64(0), i64(0)
	}
	assert dup_err == err_invalid_stream_bad_framing

	// Oversized header (> 64 KiB) rejected fail-closed.
	huge_hdr := 'HTTP/1.1 200 OK\r\nX-Pad: ' + 'A'.repeat(upstream_max_header_bytes + 1)
	mut hdr_err := ''
	_, _, _, _, _ = parse_upstream_response_headers(huge_hdr, 1_700_000_000) or {
		hdr_err = err.msg()
		0, false, false, i64(0), i64(0)
	}
	assert hdr_err == err_invalid_stream_bad_framing

	// Rule 43: SSE error events never propagate free-form message or secret-like codes.
	mut r_sb := strings.new_builder(16)
	mut c_sb := strings.new_builder(16)
	mut tcs := map[int]AgentToolCallBuilder{}
	mut redir := map[int]int{}
	mut fr := []string{}
	mut emitted := [false]
	mut dummy := net.TcpConn{}
	mut sse_err := ''
	_ = process_upstream_sse_event_data_ex('{"error":{"message":"user secret prompt sk-123456","code":"sk-secret"}}',
		1, mut r_sb, mut c_sb, mut tcs, mut redir, mut fr, mut emitted, mut dummy) or {
		sse_err = err.msg()
		false
	}
	assert sse_err == 'upstream_sse_error'

	sse_err = ''
	_ = process_upstream_sse_event_data_ex('{"error":{"code":"rate_limit_exceeded","message":"raw snippet"}}',
		1, mut r_sb, mut c_sb, mut tcs, mut redir, mut fr, mut emitted, mut dummy) or {
		sse_err = err.msg()
		false
	}
	assert sse_err == 'upstream_sse_error:rate_limit_exceeded'

	// Tool call delta marks emitted_output = true and enforces index cap.
	emitted[0] = false
	ok_tc := process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":{"name":"inspect_result","arguments":"{}"}}]}}]}',
		1, mut r_sb, mut c_sb, mut tcs, mut redir, mut fr, mut emitted, mut dummy) or { false }
	assert ok_tc && emitted[0]

	mut cap_err := ''
	_ = process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":${upstream_max_tool_calls_per_turn},"id":"cx","function":{"name":"inspect_result","arguments":"{}"}}]}}]}',
		1, mut r_sb, mut c_sb, mut tcs, mut redir, mut fr, mut emitted, mut dummy) or {
		cap_err = err.msg()
		false
	}
	assert cap_err == err_invalid_stream_bad_framing

	// sanitize_agent_error_detail strips sensitive upstream markers.
	assert sanitize_agent_error_detail('Authorization: Bearer secret123', 'fallback_code') == 'fallback_code'
	assert sanitize_agent_error_detail('invalid api_key provided', 'fallback_code') == 'fallback_code'
	assert sanitize_agent_error_detail('bad key sk-abcdef', 'fallback_code') == 'fallback_code'
	assert sanitize_agent_error_detail('prompt=do not leak', 'fallback_code') == 'fallback_code'

	// Poll-based interruptible wait completes cleanly and cancels on deadline.
	mut dummy_wait := net.TcpConn{ handle: -1 }
	ep := get_image_interrupt_epoch()
	assert wait_retry_after_interruptible(5, time.sys_mono_now() + 500_000_000, ep, mut dummy_wait)
	assert !wait_retry_after_interruptible(50, time.sys_mono_now() - 1, ep, mut dummy_wait)
}
