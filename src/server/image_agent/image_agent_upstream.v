// Upstream HTTP/SSE client, Retry-After/Content-Length validation, structured
// error classification, monotonic circuit breaker, buffer-until-first-output
// retry, and gapless SSE sequence reattach for streaming image-agent sessions.
// Never logs raw upstream payloads, prompts, tokens, or auth headers.
module image_agent

import server.infra
import server.prompt_assist
import server.wire
import io
import json2
import net
import net.ssl
import strconv
import strings
import sync
import sys
import time

pub const upstream_retry_after_max_ms = i64(60_000)
pub const upstream_max_header_bytes = 64 * 1024
pub const upstream_max_content_length_bytes = i64(4) * 1024 * 1024
const upstream_max_chunk_raw_bytes = i64(4) * 1024 * 1024
pub const upstream_max_tool_calls_per_turn = 64
const upstream_breaker_failure_threshold = 3
const upstream_breaker_timeout_threshold = 2
pub const upstream_breaker_timeout_min_duration_ns = i64(10) * 1_000_000_000
pub const upstream_breaker_open_duration_ns = i64(15) * 1_000_000_000
const upstream_sse_idle_timeout_ns = i64(30) * 1_000_000_000
const upstream_max_stream_retries = 2
const upstream_max_timeout_retries = 1

// Allowlisted structured InvalidStream sub-codes (no raw upstream payloads).
pub const err_invalid_stream_truncated_json = 'invalid_stream_truncated_json'
pub const err_invalid_stream_bad_framing = 'invalid_stream_bad_framing'
pub const err_invalid_stream_unexpected_eof = 'invalid_stream_unexpected_eof'
pub const err_invalid_stream_idle_timeout = 'invalid_stream_idle_timeout'
pub const err_invalid_stream_thinking_only_response = 'invalid_stream_thinking_only_response'
pub const err_invalid_stream_no_finish_reason = 'invalid_stream_no_finish_reason'
pub const err_invalid_stream_malformed_function_call = 'invalid_stream_malformed_function_call'
pub const err_invalid_stream_max_tokens_exceeded = 'invalid_stream_max_tokens_exceeded'

pub enum UpstreamErrorClass {
	none
	rate_limited
	auth_failed
	context_overflow
	invalid_stream
	transient_network
	server_error
	client_error
	cancelled
}

pub enum UpstreamFailureKind {
	caller_cancel
	validation
	timeout
	transient_5xx
	persistent_auth_cfg
}

pub fn upstream_retry_cap_for_kind(kind UpstreamFailureKind) int {
	return match kind {
		.caller_cancel, .validation, .persistent_auth_cfg { 0 }
		.timeout { upstream_max_timeout_retries }
		.transient_5xx { upstream_max_stream_retries }
	}
}

pub fn classify_upstream_failure_kind(info UpstreamErrorInfo) UpstreamFailureKind {
	if info.class == .cancelled || info.code == 'turn_deadline_exceeded' {
		return .caller_cancel
	}
	if info.class == .auth_failed {
		return .persistent_auth_cfg
	}
	if info.class == .context_overflow || info.class == .client_error {
		return .validation
	}
	if info.code == err_invalid_stream_idle_timeout || info.code == 'upstream_http_408'
		|| info.code == 'upstream_http_504' {
		return .timeout
	}
	return .transient_5xx
}

pub struct UpstreamErrorInfo {
pub:
	class          UpstreamErrorClass
	status_code    int
	code           string
	retry_after_ms i64
	retryable      bool
}

fn is_invalid_stream_code(code string) bool {
	return code == err_invalid_stream_truncated_json || code == err_invalid_stream_bad_framing
		|| code == err_invalid_stream_unexpected_eof || code == err_invalid_stream_idle_timeout
		|| code == err_invalid_stream_thinking_only_response
		|| code == err_invalid_stream_no_finish_reason
		|| code == err_invalid_stream_malformed_function_call
		|| code == err_invalid_stream_max_tokens_exceeded
}

pub fn classify_agent_stream_outcome(res &AgentTurnStreamResult) string {
	fr := res.finish_reason.trim_space().to_lower()
	if fr == 'length' {
		return err_invalid_stream_max_tokens_exceeded
	}
	if fr == 'malformed_function_call' {
		return err_invalid_stream_malformed_function_call
	}
	for tc in res.tool_calls {
		args_t := tc.arguments.trim_space()
		if args_t.len > 0 {
			dec := json2.decode[json2.Any](args_t) or {
				return err_invalid_stream_malformed_function_call
			}
			if dec !is map[string]json2.Any {
				return err_invalid_stream_malformed_function_call
			}
		}
	}
	has_reasoning := res.reasoning.trim_space().len > 0
	has_content := res.content.trim_space().len > 0
	if !has_content && res.tool_calls.len == 0 && has_reasoning {
		return err_invalid_stream_thinking_only_response
	}
	if fr.len == 0 && (has_content || res.tool_calls.len > 0 || has_reasoning) {
		return err_invalid_stream_no_finish_reason
	}
	return ''
}

// classify_upstream_error maps HTTP status and allowlisted error codes without
// logging raw bodies. Auth failures (401/403) are never retried even if paired
// with a Retry-After header.
pub fn classify_upstream_error(status_code int, raw_code string, retry_after_ms i64) UpstreamErrorInfo {
	lc := raw_code.trim_space().to_lower()
	if lc == 'client_disconnected' {
		return UpstreamErrorInfo{
			class:       .cancelled
			status_code: status_code
			code:        'client_disconnected'
			retryable:   false
		}
	}
	if status_code == 401 || status_code == 403 || lc == 'upstream_http_401'
		|| lc == 'upstream_http_403' {
		eff_st := if status_code == 401 || status_code == 403 {
			status_code
		} else if lc == 'upstream_http_403' {
			403
		} else {
			401
		}
		// Status-only diagnostic: never include upstream body or token details.
		return UpstreamErrorInfo{
			class:       .auth_failed
			status_code: eff_st
			code:        'upstream_http_${eff_st}'
			retryable:   false
		}
	}
	// Exclude string_above_max_length from context-overflow and rate-limit classification (#11455).
	if lc.contains('string_above_max_length') {
		return UpstreamErrorInfo{
			class:       .client_error
			status_code: status_code
			code:        'string_above_max_length'
			retryable:   false
		}
	}
	// Allowlist only retryable rate-limit/overload statuses for Retry-After;
	// non-retryable 4xx (400, 404, 405, 406, 409, 410, 413, 414, 415, 422, 451) never retry.
	is_rate_limit_status := status_code == 429 || (status_code == 0 && lc == 'upstream_http_429')
	is_retry_after_rl := retry_after_ms > 0
		&& (status_code == 429 || status_code == 503 || status_code == 0)
	is_rl_code := (status_code == 0 || status_code == 429)
		&& (lc.contains('rate_limit') || lc.contains('too_many_requests'))
	if is_rate_limit_status || is_retry_after_rl || is_rl_code {
		eff_ra := if retry_after_ms > 0 { retry_after_ms } else { i64(0) }
		return UpstreamErrorInfo{
			class:          .rate_limited
			status_code:    if status_code > 0 { status_code } else { 429 }
			code:           if status_code > 0 {
				'upstream_http_${status_code}'
			} else {
				'upstream_http_429'
			}
			retry_after_ms: if eff_ra > upstream_retry_after_max_ms {
				upstream_retry_after_max_ms
			} else {
				eff_ra
			}
			retryable:      true
		}
	}
	if status_code == 400 || status_code == 413 || lc == 'upstream_http_400'
		|| lc == 'upstream_http_413' {
		eff_st := if status_code == 400 || status_code == 413 {
			status_code
		} else if lc == 'upstream_http_413' {
			413
		} else {
			400
		}
		return UpstreamErrorInfo{
			class:       .context_overflow
			status_code: eff_st
			code:        'upstream_http_${eff_st}'
			retryable:   false
		}
	}
	if is_invalid_stream_code(lc) {
		return UpstreamErrorInfo{
			class:       .invalid_stream
			status_code: status_code
			code:        lc
			retryable:   lc != err_invalid_stream_max_tokens_exceeded
		}
	}
	if status_code >= 500 && status_code < 600 {
		return UpstreamErrorInfo{
			class:       .server_error
			status_code: status_code
			code:        'upstream_http_${status_code}'
			retryable:   true
		}
	}
	if lc.starts_with('upstream_http_5') {
		return UpstreamErrorInfo{
			class:       .server_error
			status_code: status_code
			code:        lc
			retryable:   true
		}
	}
	if status_code == 408 || (status_code == 0 && lc == 'upstream_http_408') {
		return UpstreamErrorInfo{
			class:       .transient_network
			status_code: 408
			code:        'upstream_http_408'
			retryable:   true
		}
	}
	if lc == 'tls_init_failed' || lc == 'tls_connect_failed' || lc == 'upstream_write_failed'
		|| lc == 'upstream_stream_error' || lc == 'empty_upstream_response' {
		return UpstreamErrorInfo{
			class:       .transient_network
			status_code: status_code
			code:        lc
			retryable:   true
		}
	}
	return UpstreamErrorInfo{
		class:       .client_error
		status_code: status_code
		code:        if lc.len > 0 { lc } else { 'upstream_error' }
		retryable:   false
	}
}

fn month_name_to_int(mon string) int {
	return match mon.to_lower() {
		'jan' { 1 }
		'feb' { 2 }
		'mar' { 3 }
		'apr' { 4 }
		'may' { 5 }
		'jun' { 6 }
		'jul' { 7 }
		'aug' { 8 }
		'sep' { 9 }
		'oct' { 10 }
		'nov' { 11 }
		'dec' { 12 }
		else { 0 }
	}
}

fn is_leap_year_gregorian(y int) bool {
	return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn days_in_month_gregorian(y int, m int) int {
	return match m {
		1, 3, 5, 7, 8, 10, 12 { 31 }
		4, 6, 9, 11 { 30 }
		2 {
			if is_leap_year_gregorian(y) { 29 } else { 28 }
		}
		else { 0 }
	}
}

pub fn parse_imf_fixdate_unix_s(val string) (i64, bool) {
	// Format: "Sun, 06 Nov 1994 08:49:37 GMT"
	comma := val.index(',') or { return 0, false }
	rest := val[comma + 1..].trim_space()
	parts := rest.fields()
	if parts.len != 5 || parts[4] != 'GMT' {
		return 0, false
	}
	day := strconv.atoi(parts[0]) or { return 0, false }
	month := month_name_to_int(parts[1])
	year := strconv.atoi(parts[2]) or { return 0, false }
	if year < 1970 || month < 1 || month > 12 {
		return 0, false
	}
	max_day := days_in_month_gregorian(year, month)
	if day < 1 || day > max_day {
		return 0, false
	}
	hms := parts[3].split(':')
	if hms.len != 3 {
		return 0, false
	}
	hour := strconv.atoi(hms[0]) or { return 0, false }
	minute := strconv.atoi(hms[1]) or { return 0, false }
	sec := strconv.atoi(hms[2]) or { return 0, false }
	if hour < 0 || hour > 23 || minute < 0 || minute > 59 || sec < 0 || sec > 60 {
		return 0, false
	}
	mut days := i64(0)
	for y := 1970; y < year; y++ {
		days += if is_leap_year_gregorian(y) { i64(366) } else { i64(365) }
	}
	for m := 1; m < month; m++ {
		days += i64(days_in_month_gregorian(year, m))
	}
	days += i64(day - 1)
	return days * 86400 + i64(hour) * 3600 + i64(minute) * 60 + i64(sec), true
}

// parse_retry_after_ms parses either delta-seconds or IMF-fixdate HTTP-date
// Retry-After values and clamps cleanly to [0, upstream_retry_after_max_ms].
pub fn parse_retry_after_ms(header_val string, now_unix_s i64) (i64, bool) {
	s := header_val.trim_space()
	if s.len == 0 {
		return 0, false
	}
	mut all_digits := true
	for ch in s.bytes() {
		if ch < `0` || ch > `9` {
			all_digits = false
			break
		}
	}
	if all_digits {
		secs := strconv.parse_uint(s, 10, 64) or { return upstream_retry_after_max_ms, true }
		max_secs := u64(upstream_retry_after_max_ms / 1000)
		if secs >= max_secs {
			return upstream_retry_after_max_ms, true
		}
		return i64(secs) * 1000, true
	}
	target_s, ok := parse_imf_fixdate_unix_s(s)
	if !ok {
		return 0, false
	}
	diff_s := target_s - now_unix_s
	if diff_s <= 0 {
		return 0, true
	}
	max_secs := upstream_retry_after_max_ms / 1000
	if diff_s >= max_secs {
		return upstream_retry_after_max_ms, true
	}
	return diff_s * 1000, true
}

// parse_upstream_content_length strictly parses Content-Length and enforces
// upstream_max_content_length_bytes to prevent oversized response bombs.
pub fn parse_upstream_content_length(header_val string) !i64 {
	s := header_val.trim_space()
	if s.len == 0 {
		return error(err_invalid_stream_bad_framing)
	}
	for ch in s.bytes() {
		if ch < `0` || ch > `9` {
			return error(err_invalid_stream_bad_framing)
		}
	}
	v := strconv.parse_uint(s, 10, 64) or { return error(err_invalid_stream_bad_framing) }
	if v > u64(upstream_max_content_length_bytes) {
		return error('upstream_stream_too_large')
	}
	return i64(v)
}

enum UpstreamBreakerState {
	closed
	open
	half_open
}

pub struct UpstreamAvailabilityTracker {
mut:
	mu               sync.Mutex
	open_until_ns    i64
	probe_in_flight  bool
	probe_gen        u64
	breaker_gen      u64
	timeout_fails    int
	timeout_first_ns i64
pub mut:
	state             UpstreamBreakerState = .closed
	consecutive_fails int
}

fn next_breaker_gen(cur u64) u64 {
	g := cur + 1
	return if g == 0 { u64(1) } else { g }
}

fn (mut t UpstreamAvailabilityTracker) reset_closed_locked() {
	if t.state != .closed {
		t.breaker_gen = next_breaker_gen(t.breaker_gen)
	}
	t.state = .closed
	t.consecutive_fails = 0
	t.timeout_fails = 0
	t.timeout_first_ns = 0
	t.open_until_ns = 0
	t.probe_in_flight = false
}

fn sat_add_i64(a i64, b i64) i64 {
	max_v := i64(0x7fff_ffff_ffff_ffff)
	if b > 0 && a > max_v - b {
		return max_v
	}
	return a + b
}

pub fn (mut t UpstreamAvailabilityTracker) allow_request_with_gen(now_mono_ns i64) (bool, bool, u64, u64) {
	t.mu.@lock()
	defer { t.mu.unlock() }
	if t.state == .closed {
		return true, false, u64(0), t.breaker_gen
	}
	if t.state == .open && now_mono_ns < t.open_until_ns {
		return false, false, u64(0), u64(0)
	}
	if t.state == .half_open && t.probe_in_flight {
		return false, false, u64(0), u64(0)
	}
	t.state = .half_open
	t.probe_in_flight = true
	t.probe_gen = next_breaker_gen(t.probe_gen)
	t.breaker_gen = next_breaker_gen(t.breaker_gen)
	return true, true, t.probe_gen, t.breaker_gen
}

pub fn (mut t UpstreamAvailabilityTracker) release_probe_token(token u64) {
	t.mu.@lock()
	if t.state == .half_open && t.probe_in_flight && token != 0 && token == t.probe_gen {
		t.probe_in_flight = false
		t.breaker_gen = next_breaker_gen(t.breaker_gen)
	}
	t.mu.unlock()
}

pub fn (mut t UpstreamAvailabilityTracker) record_success_with_gen(admit_gen u64) {
	t.mu.@lock()
	defer { t.mu.unlock() }
	if admit_gen != t.breaker_gen {
		return
	}
	if t.state == .half_open {
		if !t.probe_in_flight {
			return
		}
	} else if t.state != .closed {
		return
	}
	t.reset_closed_locked()
}

pub fn (mut t UpstreamAvailabilityTracker) record_failure_kind_with_token_and_gen(now_mono_ns i64, retry_after_ms i64, kind UpstreamFailureKind, token u64, admit_gen u64) {
	t.mu.@lock()
	defer { t.mu.unlock() }
	if admit_gen != t.breaker_gen {
		return
	}
	if t.state == .half_open {
		if token == 0 || !t.probe_in_flight || token != t.probe_gen {
			return
		}
		t.probe_in_flight = false
		if kind == .caller_cancel || kind == .validation {
			t.breaker_gen = next_breaker_gen(t.breaker_gen)
			return
		}
	} else if kind == .caller_cancel || kind == .validation {
		return
	}
	if kind == .timeout {
		// timeout_fails/timeout_first_ns intentionally do not decay between timeouts;
		// only a valid same-epoch success (or clock rollback) resets the window.
		// Ignore negative timestamps for streak accounting so a negative first timeout
		// never arms timeout_first_ns == 0 with timeout_fails == 1.
		if now_mono_ns >= 0 {
			if t.timeout_fails == 0 || now_mono_ns < t.timeout_first_ns {
				t.timeout_first_ns = now_mono_ns
				t.timeout_fails = 1
			} else {
				t.timeout_fails++
			}
		}
	} else {
		t.consecutive_fails++
	}
	ra_ns := if retry_after_ms > 0 {
		ra_clamped := if retry_after_ms > upstream_retry_after_max_ms {
			upstream_retry_after_max_ms
		} else {
			retry_after_ms
		}
		ra_clamped * 1_000_000
	} else {
		i64(0)
	}
	timeout_span_ok := now_mono_ns >= 0 && now_mono_ns >= t.timeout_first_ns
		&& u64(now_mono_ns - t.timeout_first_ns) >= u64(upstream_breaker_timeout_min_duration_ns)
	should_open := t.state == .half_open || ra_ns > 0 || match kind {
		.persistent_auth_cfg { true }
		.timeout { t.timeout_fails >= upstream_breaker_timeout_threshold && timeout_span_ok }
		else { t.consecutive_fails >= upstream_breaker_failure_threshold }
	}
	if should_open {
		dur := if ra_ns > upstream_breaker_open_duration_ns {
			ra_ns
		} else {
			upstream_breaker_open_duration_ns
		}
		eff_now := if now_mono_ns < 0 { i64(0) } else { now_mono_ns }
		cand := sat_add_i64(eff_now, dur)
		if t.state == .open {
			if cand > t.open_until_ns {
				t.open_until_ns = cand
			}
		} else {
			t.state = .open
			t.open_until_ns = cand
			t.breaker_gen = next_breaker_gen(t.breaker_gen)
		}
	}
}

pub struct SseSequenceCursor {
pub mut:
	last_seq         u64
	resume_after_seq u64
}

// should_process parses an optional SSE id: sequence number and enforces
// gapless non-duplicate replay when reattaching after resume_after_seq.
pub fn (mut c SseSequenceCursor) should_process(raw_id string) bool {
	s := raw_id.trim_space()
	if s.len == 0 {
		return true
	}
	seq := strconv.parse_uint(s, 10, 64) or { return true }
	if seq <= c.resume_after_seq {
		return false
	}
	if seq <= c.last_seq {
		return false
	}
	c.last_seq = seq
	return true
}

struct UpstreamAttemptOutcome {
	res            AgentTurnStreamResult
	emitted_output bool
	retry_after_ms i64
	http_status    int
	last_event_seq u64
}

fn attempt_err(emitted bool, last_seq u64, code string) (UpstreamAttemptOutcome, string) {
	return UpstreamAttemptOutcome{
		emitted_output: emitted
		last_event_seq: last_seq
	}, code
}

fn allowlisted_upstream_error_code(raw string) string {
	s := raw.trim_space().to_lower()
	if s.len == 0 || s.len > 48 {
		return ''
	}
	for ch in s.bytes() {
		is_ok := (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) || ch == `_`
		if !is_ok {
			return ''
		}
	}
	if s.starts_with('sk_') || s.contains('secret') || s.contains('bearer')
		|| s.contains('password') || s.contains('cookie') || s.contains('prompt')
		|| s.contains('api_key') || s.contains('token_value') {
		return ''
	}
	return s
}

pub fn parse_upstream_response_headers(hdr string, now_unix_s i64) !(int, bool, bool, i64, i64) {
	if hdr.len > upstream_max_header_bytes {
		return error(err_invalid_stream_bad_framing)
	}
	lines := hdr.split('\r\n')
	if lines.len == 0 {
		return error(err_invalid_stream_bad_framing)
	}
	status_code := parse_upstream_status_line(lines[0])!
	mut is_chunked := false
	mut has_transfer_encoding := false
	mut has_content_len := false
	mut expected_content_len := i64(0)
	mut retry_after_ms := i64(0)
	for ln in lines[1..] {
		colon := ln.index(':') or { continue }
		hk := ln[..colon].trim_space().to_lower()
		hv := ln[colon + 1..].trim_space()
		if hk == 'transfer-encoding' {
			has_transfer_encoding = true
			if hv.to_lower().contains('chunked') {
				is_chunked = true
			}
		} else if hk == 'content-length' {
			if has_content_len {
				return error(err_invalid_stream_bad_framing)
			}
			cl := parse_upstream_content_length(hv)!
			has_content_len = true
			expected_content_len = cl
		} else if hk == 'retry-after' {
			ra, ra_ok := parse_retry_after_ms(hv, now_unix_s)
			if ra_ok {
				retry_after_ms = ra
			}
		}
	}
	if has_transfer_encoding && has_content_len {
		return error(err_invalid_stream_bad_framing)
	}
	return status_code, is_chunked, has_content_len, expected_content_len, retry_after_ms
}

pub fn process_upstream_sse_event_data_ex(data string, turn int, mut reasoning_sb strings.Builder, mut content_sb strings.Builder, mut tc_builders map[int]AgentToolCallBuilder, mut slot_redirects map[int]int, mut finish_reason_out []string, mut emitted_flag []bool, mut client_conn net.TcpConn) !bool {
	trimmed := data.trim_space()
	if trimmed.len == 0 || trimmed == '[DONE]' {
		return true
	}
	dec := json2.decode[json2.Any](trimmed) or { return error(err_invalid_stream_truncated_json) }
	if dec !is map[string]json2.Any {
		return error(err_invalid_stream_truncated_json)
	}
	root := dec.as_map()
	if err_any := root['error'] {
		if 'choices' !in root {
			mut err_msg := 'upstream_sse_error'
			if err_any is map[string]json2.Any {
				em := err_any.as_map()
				if cv := em['code'] {
					if cv !is json2.Null {
						cs := allowlisted_upstream_error_code(cv.str())
						if cs.len > 0 {
							err_msg = 'upstream_sse_error:${cs}'
						}
					}
				} else if tv := em['type'] {
					if tv !is json2.Null {
						ts := allowlisted_upstream_error_code(tv.str())
						if ts.len > 0 {
							err_msg = 'upstream_sse_error:${ts}'
						}
					}
				}
			}
			return error(err_msg)
		}
	}
	if usage_any := root['usage'] {
		if usage_any is map[string]json2.Any {
			um := usage_any.as_map()
			pt := if pv := um['prompt_tokens'] {
				pv.int()
			} else if iv := um['input_tokens'] {
				iv.int()
			} else {
				0
			}
			if pt > 0 {
				if finish_reason_out.len < 2 {
					for finish_reason_out.len < 2 {
						finish_reason_out << ''
					}
				}
				finish_reason_out[1] = '${pt}'
			}
		}
	}
	choices_any := root['choices'] or { return true }
	if choices_any !is []json2.Any {
		return true
	}
	choices := choices_any.as_array()
	if choices.len == 0 || choices[0] !is map[string]json2.Any {
		return true
	}
	c0 := choices[0].as_map()
	if fr := c0['finish_reason'] {
		if fr !is json2.Null {
			fs := fr.str().trim_space().to_lower()
			if fs.len > 0 {
				if finish_reason_out.len == 0 {
					finish_reason_out << fs
				} else {
					finish_reason_out[0] = fs
				}
			}
		}
	}
	delta_any := c0['delta'] or { return true }
	if delta_any !is map[string]json2.Any {
		return true
	}
	delta := delta_any.as_map()
	rc_str := if rc := delta['reasoning_content'] {
		if rc !is json2.Null && rc.str().len > 0 {
			rc.str()
		} else if r2 := delta['reasoning'] {
			if r2 !is json2.Null { r2.str() } else { '' }
		} else {
			''
		}
	} else if r2 := delta['reasoning'] {
		if r2 !is json2.Null { r2.str() } else { '' }
	} else {
		''
	}
	if rc_str.len > 0 {
		reasoning_sb.write_string(rc_str)
		if !write_agent_sse_event(mut client_conn, 'thinking', '{"turn":${turn},"delta":${wire.jstr(rc_str)}}') {
			return false
		}
		if emitted_flag.len > 0 {
			emitted_flag[0] = true
		}
	}
	if ct := delta['content'] {
		if ct !is json2.Null {
			ds := ct.str()
			if ds.len > 0 {
				content_sb.write_string(ds)
				if !write_agent_sse_event(mut client_conn, 'message', '{"turn":${turn},"delta":${wire.jstr(ds)}}') {
					return false
				}
				if emitted_flag.len > 0 {
					emitted_flag[0] = true
				}
			}
		}
	}
	if tcs_any := delta['tool_calls'] {
		if tcs_any is []json2.Any {
			for item in tcs_any.as_array() {
				if item !is map[string]json2.Any {
					continue
				}
				tm := item.as_map()
				mut has_index := false
				mut raw_idx := -1
				if iv := tm['index'] {
					if iv !is json2.Null {
						has_index = true
						raw_idx = iv.int()
					}
				}
				mut id_str := ''
				if idv := tm['id'] {
					if idv !is json2.Null {
						id_str = idv.str().trim_space()
					}
				}
				mut fn_name := ''
				mut fn_args := ''
				if fn_any := tm['function'] {
					if fn_any is map[string]json2.Any {
						fm := fn_any.as_map()
						if nv := fm['name'] {
							if nv !is json2.Null {
								fn_name = nv.str()
							}
						}
						if av := fm['arguments'] {
							if av !is json2.Null {
								fn_args = av.str()
							}
						}
					}
				}
				if has_index && raw_idx >= upstream_max_tool_calls_per_turn {
					return error(err_invalid_stream_bad_framing)
				}
				idx := resolve_agent_tool_call_slot(tc_builders, mut slot_redirects, has_index,
					raw_idx, id_str, fn_name.trim_space())
				if idx < 0 || (idx !in tc_builders && tc_builders.len >= upstream_max_tool_calls_per_turn) {
					return error(err_invalid_stream_bad_framing)
				}
				mut b := tc_builders[idx] or { AgentToolCallBuilder{} }
				if id_str.len > 0 {
					b.id = id_str
				}
				if fn_name.len > 0 {
					merged_in := if b.name.len == 0 {
						fn_name.trim_space()
					} else {
						b.name + fn_name.trim_space()
					}
					_, extracted_cid := normalize_agent_tool_call_name_and_id(merged_in)
					b.name = merge_agent_tool_call_name(b.name, fn_name)
					cur_bid := b.id.trim_space()
					if extracted_cid.len > 0
						&& (cur_bid.len == 0 || cur_bid.starts_with('call_chatcmpl-')) {
						b.id = extracted_cid
					}
				}
				if fn_args.len > 0 {
					b.args += fn_args
				}
				tc_builders[idx] = b
				if emitted_flag.len > 0 && (id_str.len > 0 || fn_name.len > 0 || fn_args.len > 0) {
					emitted_flag[0] = true
				}
			}
		}
	}
	return true
}

const upstream_max_error_body_bytes = 16 * 1024

fn decode_chunked_error_body_prefix(raw []u8, max_out int) (string, bool) {
	mut out := []u8{}
	mut pos := 0
	for {
		mut nl := -1
		for k := pos; k + 1 < raw.len; k++ {
			if raw[k] == `\r` && raw[k + 1] == `\n` {
				nl = k
				break
			}
		}
		if nl < 0 {
			return out.bytestr(), false
		}
		sz_str := raw[pos..nl].bytestr().all_before(';').trim_space()
		if sz_str.len == 0 {
			return out.bytestr(), true
		}
		mut sz := 0
		for ch in sz_str.to_lower().bytes() {
			if sz > (0x7fffffff >> 4) {
				return out.bytestr(), true
			}
			sz <<= 4
			if ch >= `0` && ch <= `9` {
				sz |= int(ch - `0`)
			} else if ch >= `a` && ch <= `f` {
				sz |= int(ch - `a`) + 10
			} else {
				return out.bytestr(), true
			}
		}
		pos = nl + 2
		if sz == 0 {
			return out.bytestr(), true
		}
		if i64(raw.len - pos) < i64(sz) + 2 {
			return out.bytestr(), false
		}
		take := if out.len + sz > max_out { max_out - out.len } else { sz }
		if take > 0 {
			out << raw[pos..pos + take]
		}
		if out.len >= max_out {
			return out.bytestr(), true
		}
		pos += sz + 2
	}
	return out.bytestr(), false
}

const upstream_max_error_raw_chunk_bytes = upstream_max_error_body_bytes * 4

fn read_bounded_upstream_error_body(initial []u8, is_chunked bool, has_content_len bool, expected_content_len i64, use_ssl bool, mut ssl_conn ssl.SSLConn, mut up_conn net.TcpConn, deadline_ns i64) string {
	mut raw := initial.clone()
	mut cap_bytes := i64(upstream_max_error_body_bytes)
	if has_content_len && expected_content_len >= 0 && expected_content_len < cap_bytes {
		cap_bytes = expected_content_len
	}
	mut read_buf := []u8{len: 2048}
	for {
		if is_chunked {
			decoded, done := decode_chunked_error_body_prefix(raw, upstream_max_error_body_bytes)
			if done || raw.len >= upstream_max_error_raw_chunk_bytes {
				return decoded
			}
		} else if i64(raw.len) >= cap_bytes {
			if raw.len > upstream_max_error_body_bytes {
				return raw[..upstream_max_error_body_bytes].bytestr()
			}
			return raw.bytestr()
		}
		if time.sys_mono_now() >= deadline_ns {
			break
		}
		n := if use_ssl {
			ssl_conn.read(mut read_buf) or {
				msg := err.msg().to_lower()
				if msg.contains('timeout') || msg.contains('timed out') {
					continue
				}
				break
			}
		} else {
			up_conn.read(mut read_buf) or {
				msg := err.msg().to_lower()
				if msg.contains('timeout') || msg.contains('timed out') {
					continue
				}
				break
			}
		}
		if n <= 0 {
			break
		}
		mut take := n
		if !is_chunked && i64(raw.len + take) > cap_bytes {
			take = int(cap_bytes - i64(raw.len))
		}
		if take > 0 {
			raw << read_buf[..take]
		}
	}
	if is_chunked {
		decoded, _ := decode_chunked_error_body_prefix(raw, upstream_max_error_body_bytes)
		return decoded
	}
	if raw.len > upstream_max_error_body_bytes {
		return raw[..upstream_max_error_body_bytes].bytestr()
	}
	return raw.bytestr()
}

fn stream_agent_turn_http_once(target prompt_assist.PromptAssistUrl, api_key string, body string, turn int, deadline_ns i64, entry_epoch i64, last_event_id u64, epoch_fn fn () i64, mut client_conn net.TcpConn) (UpstreamAttemptOutcome, string) {
	mut outcome := UpstreamAttemptOutcome{
		last_event_seq: last_event_id
	}
	clean_key := prompt_assist.validate_prompt_assist_api_key(api_key) or {
		return outcome, err.msg()
	}
	rem_ns := deadline_ns - time.sys_mono_now()
	if rem_ns <= 0 {
		return outcome, 'turn_deadline_exceeded'
	}
	mut req_sb := strings.new_builder(256 + body.len)
	req_sb.write_string('POST ${target.path} HTTP/1.1\r\n')
	req_sb.write_string('Host: ${target.host_header}\r\n')
	req_sb.write_string('Content-Type: application/json\r\n')
	req_sb.write_string('Accept: text/event-stream\r\n')
	req_sb.write_string('Content-Length: ${body.len}\r\n')
	req_sb.write_string('Accept-Encoding: identity\r\n')
	req_sb.write_string('Connection: close\r\n')
	if last_event_id > 0 {
		req_sb.write_string('Last-Event-ID: ${last_event_id}\r\n')
	}
	if clean_key.len > 0 {
		req_sb.write_string('Authorization: Bearer ${clean_key}\r\n')
	}
	req_sb.write_string('\r\n')
	req_sb.write_string(body)
	req_wire := req_sb.str()

	dial_addr := if target.is_v6 {
		'[${target.pinned_ip}]:${target.port}'
	} else {
		'${target.pinned_ip}:${target.port}'
	}
	conn_timeout := if time.Duration(rem_ns) < prompt_assist.prompt_assist_connect_timeout {
		time.Duration(rem_ns)
	} else {
		prompt_assist.prompt_assist_connect_timeout
	}
	mut up_conn := prompt_assist.dial_tcp_with_timeout(dial_addr, conn_timeout) or {
		return outcome, err.msg()
	}
	defer {
		up_conn.close() or {
			eprintln('[image_agent] warning: upstream TCP close failed: ${err}')
		}
	}
	rem_hs_ns := deadline_ns - time.sys_mono_now()
	if rem_hs_ns <= 0 {
		return outcome, 'turn_deadline_exceeded'
	}
	hs_timeout := if time.Duration(rem_hs_ns) < 10 * time.second {
		time.Duration(rem_hs_ns)
	} else {
		10 * time.second
	}
	up_conn.set_read_timeout(hs_timeout)
	up_conn.set_write_timeout(hs_timeout)

	mut use_ssl := false
	mut ssl_conn := &ssl.SSLConn(unsafe { nil })
	if target.scheme == 'https' {
		sc := ssl.new_ssl_conn(validate: true) or { return outcome, 'tls_init_failed' }
		ssl_conn = sc
		ssl_conn.connect(mut up_conn, target.host) or { return outcome, 'tls_connect_failed' }
		ssl_conn.write_string(req_wire) or { return outcome, 'upstream_write_failed' }
		use_ssl = true
	} else {
		up_conn.write_string(req_wire) or { return outcome, 'upstream_write_failed' }
	}
	up_conn.set_read_timeout(1000 * time.millisecond)
	defer {
		if use_ssl && ssl_conn != unsafe { nil } {
			ssl_conn.shutdown() or {
				eprintln('[image_agent] warning: upstream TLS shutdown failed: ${err}')
			}
		}
	}

	mut hdr_done := false
	mut status_code := 0
	mut is_chunked := false
	mut has_content_len := false
	mut expected_content_len := i64(0)
	mut body_bytes_read := i64(0)
	mut retry_after_ms := i64(0)
	mut pending_buf := []u8{}
	mut line_buf := []u8{}
	mut line_off := 0
	mut line_scan_off := 0
	mut sse_data_lines := []string{}
	mut sse_event_id := ''
	mut cursor := SseSequenceCursor{
		last_seq:         last_event_id
		resume_after_seq: last_event_id
	}
	mut buf := []u8{len: 4096}
	mut reasoning_sb := strings.new_builder(256)
	mut content_sb := strings.new_builder(256)
	mut tc_builders := map[int]AgentToolCallBuilder{}
	mut slot_redirects := map[int]int{}
	mut finish_reason_out := []string{}
	mut emitted_flag := [false]
	mut chunk_rem := 0
	mut chunk_buf := []u8{}
	mut chunk_off := 0
	mut chunk_scan_off := 0
	mut chunk_eof := false
	mut total_read := i64(0)
	mut last_data_ns := time.sys_mono_now()

	for {
		now_ns := time.sys_mono_now()
		if now_ns >= deadline_ns {
			return attempt_err(emitted_flag[0], cursor.last_seq, 'turn_deadline_exceeded')
		}
		if now_ns - last_data_ns >= upstream_sse_idle_timeout_ns {
			return attempt_err(emitted_flag[0], cursor.last_seq, err_invalid_stream_idle_timeout)
		}
		if infra.is_tcp_peer_closed(client_conn) || (epoch_fn != unsafe { nil } && epoch_fn() != entry_epoch) {
			return attempt_err(emitted_flag[0], cursor.last_seq, 'client_disconnected')
		}
		n := if use_ssl {
			ssl_conn.read(mut buf) or {
				msg := err.msg().to_lower()
				if msg.contains('timeout') || msg.contains('timed out') {
					continue
				}
				if err is io.Eof || msg.contains('eof') || msg == 'none' {
					break
				}
				return attempt_err(emitted_flag[0], cursor.last_seq, 'upstream_stream_error')
			}
		} else {
			up_conn.read(mut buf) or {
				msg := err.msg().to_lower()
				if msg.contains('timeout') || msg.contains('timed out') {
					continue
				}
				if err is io.Eof || msg.contains('eof') || msg == 'none' {
					break
				}
				return attempt_err(emitted_flag[0], cursor.last_seq, 'upstream_stream_error')
			}
		}
		if n <= 0 {
			break
		}
		last_data_ns = time.sys_mono_now()
		total_read += i64(n)
		if total_read > upstream_max_content_length_bytes {
			return attempt_err(emitted_flag[0], cursor.last_seq, 'upstream_stream_too_large')
		}
		pending_buf << buf[..n]
		if !hdr_done {
			pending_str := pending_buf.bytestr()
			hdr_end := pending_str.index('\r\n\r\n') or {
				if pending_buf.len > upstream_max_header_bytes {
					return outcome, err_invalid_stream_bad_framing
				}
				continue
			}
			if hdr_end > upstream_max_header_bytes {
				return outcome, err_invalid_stream_bad_framing
			}
			hdr := pending_str[..hdr_end]
			rem_start := hdr_end + 4
			if rem_start < pending_buf.len {
				pending_buf = pending_buf[rem_start..].clone()
			} else {
				pending_buf.clear()
			}
			status_code, is_chunked, has_content_len, expected_content_len, retry_after_ms = parse_upstream_response_headers(hdr,
				time.now().unix()) or { return outcome, err.msg() }
			if status_code < 200 || status_code >= 300 {
				body_code := if status_code == 400 || status_code == 413 {
					err_body := read_bounded_upstream_error_body(pending_buf, is_chunked,
						has_content_len, expected_content_len, use_ssl, mut ssl_conn, mut up_conn,
						deadline_ns)
					prompt_assist.extract_upstream_error_code(err_body)
				} else {
					''
				}
				err_in := if body_code.len > 0 {
					body_code
				} else {
					'upstream_http_${status_code}'
				}
				info := classify_upstream_error(status_code, err_in, retry_after_ms)
				return UpstreamAttemptOutcome{
					http_status:    status_code
					retry_after_ms: info.retry_after_ms
					last_event_seq: cursor.last_seq
				}, info.code
			}
			hdr_done = true
			body_bytes_read = i64(pending_buf.len)
		} else {
			body_bytes_read += i64(n)
		}
		if is_chunked {
			chunk_buf << pending_buf
			pending_buf.clear()
			if i64(chunk_buf.len - chunk_off) > upstream_max_chunk_raw_bytes {
				return attempt_err(emitted_flag[0], cursor.last_seq, err_invalid_stream_bad_framing)
			}
			for {
				avail := chunk_buf.len - chunk_off
				if chunk_rem > 0 {
					if avail < chunk_rem + 2 {
						break
					}
					if chunk_buf[chunk_off + chunk_rem] != `\r`
						|| chunk_buf[chunk_off + chunk_rem + 1] != `\n` {
						return attempt_err(emitted_flag[0], cursor.last_seq, err_invalid_stream_bad_framing)
					}
					line_buf << chunk_buf[chunk_off..chunk_off + chunk_rem]
					chunk_off += chunk_rem + 2
					chunk_scan_off = chunk_off
					chunk_rem = 0
				} else {
					mut nl := -1
					c_start := if chunk_scan_off > chunk_off { chunk_scan_off } else { chunk_off }
					for k := c_start; k + 1 < chunk_buf.len; k++ {
						if chunk_buf[k] == `\r` && chunk_buf[k + 1] == `\n` {
							nl = k
							break
						}
					}
					if nl < 0 {
						chunk_scan_off = if chunk_buf.len > 1 {
							chunk_buf.len - 1
						} else {
							chunk_off
						}
						break
					}
					sz_str := chunk_buf[chunk_off..nl].bytestr().all_before(';').trim_space()
					if sz_str.len == 0 {
						return attempt_err(emitted_flag[0], cursor.last_seq, err_invalid_stream_bad_framing)
					}
					mut sz := 0
					for ch in sz_str.to_lower().bytes() {
						if sz > (0x7fffffff >> 4) {
							return attempt_err(emitted_flag[0], cursor.last_seq, err_invalid_stream_bad_framing)
						}
						sz <<= 4
						if ch >= `0` && ch <= `9` {
							sz |= int(ch - `0`)
						} else if ch >= `a` && ch <= `f` {
							sz |= int(ch - `a`) + 10
						} else {
							return attempt_err(emitted_flag[0], cursor.last_seq, err_invalid_stream_bad_framing)
						}
					}
					chunk_off = nl + 2
					chunk_scan_off = chunk_off
					if sz == 0 {
						chunk_eof = true
						pending_buf.clear()
						break
					}
					chunk_rem = sz
				}
			}
			if chunk_off >= chunk_buf.len {
				chunk_buf.clear()
				chunk_off = 0
				chunk_scan_off = 0
			} else if chunk_off >= 4096 && chunk_off * 2 >= chunk_buf.len {
				chunk_buf = chunk_buf[chunk_off..].clone()
				chunk_off = 0
				chunk_scan_off = 0
			}
		} else {
			line_buf << pending_buf
			pending_buf.clear()
		}
		for {
			mut nl := -1
			l_start := if line_scan_off > line_off { line_scan_off } else { line_off }
			for k := l_start; k < line_buf.len; k++ {
				if line_buf[k] == `\n` {
					nl = k
					break
				}
			}
			if nl < 0 {
				line_scan_off = line_buf.len
				break
			}
			raw_line := line_buf[line_off..nl].bytestr().trim_right('\r')
			line_off = nl + 1
			line_scan_off = line_off
			if raw_line.len == 0 {
				if sse_data_lines.len > 0 {
					data_val := sse_data_lines.join('\n')
					ev_id := sse_event_id
					sse_data_lines.clear()
					sse_event_id = ''
					if cursor.should_process(ev_id) {
						ok := process_upstream_sse_event_data_ex(data_val, turn, mut reasoning_sb, mut
							content_sb, mut tc_builders, mut slot_redirects, mut finish_reason_out, mut
							emitted_flag, mut client_conn) or {
							return attempt_err(emitted_flag[0], cursor.last_seq, err.msg())
						}
						if !ok {
							return attempt_err(emitted_flag[0], cursor.last_seq, 'client_disconnected')
						}
					}
				} else {
					sse_event_id = ''
				}
			} else if raw_line.starts_with('id:') {
				sse_event_id = raw_line[3..].trim_space()
			} else if raw_line.starts_with('data:') {
				sse_data_lines << raw_line[5..].trim_space()
			}
		}
		if line_off >= line_buf.len {
			line_buf.clear()
			line_off = 0
			line_scan_off = 0
		} else if line_off >= 4096 && line_off * 2 >= line_buf.len {
			line_buf = line_buf[line_off..].clone()
			line_off = 0
			line_scan_off = 0
		}
		if chunk_eof || (has_content_len && !is_chunked && body_bytes_read >= expected_content_len) {
			break
		}
	}
	if !hdr_done {
		return attempt_err(emitted_flag[0], cursor.last_seq, err_invalid_stream_unexpected_eof)
	}
	if (is_chunked && !chunk_eof) || (has_content_len && !is_chunked && body_bytes_read < expected_content_len) {
		return attempt_err(emitted_flag[0], cursor.last_seq, err_invalid_stream_unexpected_eof)
	}
	tail_line := if line_off < line_buf.len {
		line_buf[line_off..].bytestr().trim_space()
	} else {
		''
	}
	if tail_line.starts_with('data:') {
		sse_data_lines << tail_line[5..].trim_space()
	}
	if sse_data_lines.len > 0 {
		data_val := sse_data_lines.join('\n')
		ev_id := sse_event_id
		sse_data_lines.clear()
		if cursor.should_process(ev_id) {
			ok := process_upstream_sse_event_data_ex(data_val, turn, mut reasoning_sb, mut
				content_sb, mut tc_builders, mut slot_redirects, mut finish_reason_out, mut
				emitted_flag, mut client_conn) or {
				return attempt_err(emitted_flag[0], cursor.last_seq, err.msg())
			}
			if !ok {
				return attempt_err(emitted_flag[0], cursor.last_seq, 'client_disconnected')
			}
		}
	}
	mut idxs := tc_builders.keys()
	idxs.sort()
	mut calls := []ImageAgentToolCall{cap: idxs.len}
	for idx in idxs {
		b := tc_builders[idx]
		norm_name, extracted_cid := normalize_agent_tool_call_name_and_id(b.name)
		if norm_name.len == 0 {
			eprintln('[image-agent] warn=empty_tool_call_name turn=${turn} slot=${idx} has_id=${b.id.trim_space().len > 0} args_len=${b.args.len}')
			continue
		}
		raw_bid := b.id.trim_space()
		cid := if extracted_cid.len > 0
			&& (raw_bid.len == 0 || raw_bid.starts_with('call_chatcmpl-')) {
			extracted_cid
		} else if raw_bid.len > 0 {
			b.id
		} else {
			'call_${turn}_${idx}'
		}
		calls << ImageAgentToolCall{
			id:        cid
			name:      norm_name
			arguments: b.args
		}
	}
	fr := if finish_reason_out.len > 0 { finish_reason_out[0] } else { '' }
	pt_reported := if finish_reason_out.len > 1 { finish_reason_out[1].int() } else { 0 }
	turn_res := AgentTurnStreamResult{
		reasoning:     reasoning_sb.str()
		content:       content_sb.str()
		tool_calls:    calls
		finish_reason: fr
		prompt_tokens: pt_reported
	}
	anomaly := classify_agent_stream_outcome(&turn_res)
	if anomaly.len > 0 {
		eprintln('[image-agent] warn=stream_anomaly code=${anomaly} turn=${turn}')
	}
	return UpstreamAttemptOutcome{
		res:            turn_res
		emitted_output: emitted_flag[0]
		http_status:    status_code
		retry_after_ms: retry_after_ms
		last_event_seq: cursor.last_seq
	}, ''
}

// stream_agent_turn_http_with_retry_cb executes one upstream SSE turn with
// monotonic circuit breaker checks, buffer-until-first-output retry, and
// gapless Last-Event-ID reattach. Never retries after output has been emitted.
pub fn stream_agent_turn_http_with_retry_cb(target prompt_assist.PromptAssistUrl, api_key string, body string, turn int, deadline_ns i64, entry_epoch i64, epoch_fn fn () i64, mut breaker UpstreamAvailabilityTracker, mut client_conn net.TcpConn) !AgentTurnStreamResult {
	mut last_seq := u64(0)
	mut probe_held := false
	mut probe_tok := u64(0)
	defer {
		if probe_held {
			breaker.release_probe_token(probe_tok)
		}
	}
	for retry := 0; retry <= upstream_max_stream_retries; retry++ {
		now_ns := time.sys_mono_now()
		if now_ns >= deadline_ns {
			return error('turn_deadline_exceeded')
		}
		allowed, is_probe, tok, admit_gen := breaker.allow_request_with_gen(now_ns)
		if !allowed {
			return error('upstream_circuit_open')
		}
		probe_held = is_probe
		probe_tok = tok
		outcome, err_code := stream_agent_turn_http_once(target, api_key, body, turn, deadline_ns,
			entry_epoch, last_seq, epoch_fn, mut client_conn)
		if outcome.last_event_seq > last_seq {
			last_seq = outcome.last_event_seq
		}
		if err_code.len == 0 {
			breaker.record_success_with_gen(admit_gen)
			probe_held = false
			probe_tok = 0
			return outcome.res
		}
		info := classify_upstream_error(outcome.http_status, err_code, outcome.retry_after_ms)
		fkind := classify_upstream_failure_kind(info)
		breaker.record_failure_kind_with_token_and_gen(time.sys_mono_now(), info.retry_after_ms,
			fkind, probe_tok, admit_gen)
		probe_held = false
		probe_tok = 0
		max_retries := upstream_retry_cap_for_kind(fkind)
		// Buffer-until-first-output invariant: never retry once any output has been emitted.
		if outcome.emitted_output || !info.retryable || retry >= max_retries {
			return error(info.code)
		}
		if info.retry_after_ms > 0 {
			rem_ms := (deadline_ns - time.sys_mono_now()) / 1_000_000
			if rem_ms <= 0 || info.retry_after_ms >= rem_ms {
				return error(info.code)
			}
			if !wait_retry_after_interruptible_cb(info.retry_after_ms, deadline_ns, entry_epoch,
				epoch_fn, mut client_conn)
			{
				return error('client_disconnected')
			}
		}
	}
	return error('upstream_stream_error')
}

pub fn parse_upstream_status_line(line string) !int {
	parts := line.trim_space().split(' ')
	if parts.len < 2 {
		return error(err_invalid_stream_bad_framing)
	}
	ver := parts[0]
	if !ver.starts_with('HTTP/1.') && !ver.starts_with('HTTP/2') {
		return error(err_invalid_stream_bad_framing)
	}
	code_s := parts[1]
	if code_s.len != 3 {
		return error(err_invalid_stream_bad_framing)
	}
	for ch in code_s.bytes() {
		if ch < `0` || ch > `9` {
			return error(err_invalid_stream_bad_framing)
		}
	}
	code := code_s.int()
	if code < 100 || code > 599 {
		return error(err_invalid_stream_bad_framing)
	}
	return code
}

pub fn wait_retry_after_interruptible_cb(wait_ms i64, deadline_ns i64, entry_epoch i64, epoch_fn fn () i64, mut client_conn net.TcpConn) bool {
	if epoch_fn == unsafe { nil } {
		eprintln('[image-agent] warn=interrupt_epoch_hook_unwired')
	}
	target_ns := time.sys_mono_now() + wait_ms * 1_000_000
	end_ns := if target_ns < deadline_ns { target_ns } else { deadline_ns }
	for {
		now_ns := time.sys_mono_now()
		if now_ns >= deadline_ns || infra.is_tcp_peer_closed(client_conn)
			|| (epoch_fn != unsafe { nil } && epoch_fn() != entry_epoch) {
			return false
		}
		if now_ns >= end_ns {
			return true
		}
		rem_ns := end_ns - now_ns
		rem_ms := (rem_ns + 999_999) / 1_000_000
		mut slice_ms := if rem_ms < 25 { int(rem_ms) } else { 25 }
		if slice_ms < 1 {
			slice_ms = 1
		}
		if client_conn.handle >= 0 {
			rc, _ := sys.poll_single(client_conn.handle, sys.pollin | sys.pollerr | sys.pollhup | sys.pollrdhup, slice_ms)
			if rc > 0 {
				if infra.is_tcp_peer_closed(client_conn) {
					return false
				}
				_ = sys.poll_sleep_ms(slice_ms)
			}
		} else {
			_ = sys.poll_sleep_ms(slice_ms)
		}
	}
	return true
}
