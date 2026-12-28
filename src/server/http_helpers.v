module server

import config
import crypto.sha256
import crypto.subtle
import json2
import math
import net
import net.http
import os
import strings
import sync
import time

// Replace any invalid or truncated UTF-8 byte sequence with U+FFFD so JSON
// responses never emit raw invalid UTF-8 bytes from byte-level BPE tokens.
@[inline]
pub fn sanitize_utf8(s string) string {
	n := s.len
	mut i := 0
	mut valid := true
	for i < n {
		b0 := s[i]
		if b0 < 0x80 {
			i++
			continue
		}
		if b0 >= 0xc2 && b0 <= 0xdf {
			if i + 1 < n && (s[i + 1] & 0xc0) == 0x80 {
				i += 2
				continue
			}
		} else if b0 >= 0xe0 && b0 <= 0xef {
			if i + 2 < n {
				b1 := s[i + 1]
				b2 := s[i + 2]
				ok_b1 := if b0 == 0xe0 {
					b1 >= 0xa0 && b1 <= 0xbf
				} else if b0 == 0xed {
					b1 >= 0x80 && b1 <= 0x9f
				} else {
					(b1 & 0xc0) == 0x80
				}
				if ok_b1 && (b2 & 0xc0) == 0x80 {
					i += 3
					continue
				}
			}
		} else if b0 >= 0xf0 && b0 <= 0xf4 {
			if i + 3 < n {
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
				if ok_b1 && (b2 & 0xc0) == 0x80 && (b3 & 0xc0) == 0x80 {
					i += 4
					continue
				}
			}
		}
		valid = false
		break
	}
	if valid {
		return s
	}
	mut out := []u8{cap: n + 16}
	i = 0
	for i < n {
		b0 := s[i]
		if b0 < 0x80 {
			out << b0
			i++
			continue
		}
		if b0 >= 0xc2 && b0 <= 0xdf && i + 1 < n && (s[i + 1] & 0xc0) == 0x80 {
			out << b0
			out << s[i + 1]
			i += 2
			continue
		}
		if b0 >= 0xe0 && b0 <= 0xef && i + 2 < n {
			b1 := s[i + 1]
			b2 := s[i + 2]
			ok_b1 := if b0 == 0xe0 {
				b1 >= 0xa0 && b1 <= 0xbf
			} else if b0 == 0xed {
				b1 >= 0x80 && b1 <= 0x9f
			} else {
				(b1 & 0xc0) == 0x80
			}
			if ok_b1 && (b2 & 0xc0) == 0x80 {
				out << b0
				out << b1
				out << b2
				i += 3
				continue
			}
		}
		if b0 >= 0xf0 && b0 <= 0xf4 && i + 3 < n {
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
			if ok_b1 && (b2 & 0xc0) == 0x80 && (b3 & 0xc0) == 0x80 {
				out << b0
				out << b1
				out << b2
				out << b3
				i += 4
				continue
			}
		}
		out << u8(0xef)
		out << u8(0xbf)
		out << u8(0xbd)
		i++
	}
	return out.bytestr()
}

fn jstr(s string) string {
	return json2.encode(sanitize_utf8(s))
}

// Validate UTF-8 and write a JSON-escaped quoted string directly into sb in one pass.
fn write_json_escaped(mut sb strings.Builder, s string) {
	hex := '0123456789abcdef'
	sb.write_u8(`"`)
	n := s.len
	mut i := 0
	for i < n {
		b0 := s[i]
		if b0 < 0x80 {
			match b0 {
				`"` { sb.write_string('\\"') }
				`\\` { sb.write_string('\\\\') }
				0x08 { sb.write_string('\\b') }
				0x0c { sb.write_string('\\f') }
				`\n` { sb.write_string('\\n') }
				`\r` { sb.write_string('\\r') }
				`\t` { sb.write_string('\\t') }
				else {
					if b0 < 0x20 {
						sb.write_string('\\u00')
						sb.write_u8(hex[b0 >> 4])
						sb.write_u8(hex[b0 & 0x0f])
					} else {
						sb.write_u8(b0)
					}
				}
			}
			i++
			continue
		}
		if b0 >= 0xc2 && b0 <= 0xdf && i + 1 < n && (s[i + 1] & 0xc0) == 0x80 {
			sb.write_u8(b0)
			sb.write_u8(s[i + 1])
			i += 2
			continue
		}
		if b0 >= 0xe0 && b0 <= 0xef && i + 2 < n {
			b1 := s[i + 1]
			b2 := s[i + 2]
			ok_b1 := if b0 == 0xe0 {
				b1 >= 0xa0 && b1 <= 0xbf
			} else if b0 == 0xed {
				b1 >= 0x80 && b1 <= 0x9f
			} else {
				(b1 & 0xc0) == 0x80
			}
			if ok_b1 && (b2 & 0xc0) == 0x80 {
				sb.write_u8(b0)
				sb.write_u8(b1)
				sb.write_u8(b2)
				i += 3
				continue
			}
		}
		if b0 >= 0xf0 && b0 <= 0xf4 && i + 3 < n {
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
			if ok_b1 && (b2 & 0xc0) == 0x80 && (b3 & 0xc0) == 0x80 {
				sb.write_u8(b0)
				sb.write_u8(b1)
				sb.write_u8(b2)
				sb.write_u8(b3)
				i += 4
				continue
			}
		}
		sb.write_u8(0xef)
		sb.write_u8(0xbf)
		sb.write_u8(0xbd)
		i++
	}
	sb.write_u8(`"`)
}

fn json_resp(status http.Status, body string) http.Response {
	h := http.new_header(key: .content_type, value: 'application/json')
	return http.new_response(
		status: status
		header: h
		body:   body
	)
}

fn text_resp(status http.Status, content_type string, body string) http.Response {
	h := http.new_header(key: .content_type, value: content_type)
	return http.new_response(
		status: status
		header: h
		body:   body
	)
}

fn is_sensitive_cors_path(path string) bool {
	return path == '/admin' || path.starts_with('/admin/') || path.starts_with('/v1/admin/')
		|| path == '/knobs' || path == '/v1/knobs' || path == '/loop_count'
		|| path.starts_with('/v1/kv/') || path == '/v1/snapshots'
		|| path.starts_with('/v1/cache/') || path == '/slots' || path.starts_with('/slots/')
		|| path == '/sleep' || path == '/sleep/checkpoint' || path == '/wake'
		|| path == '/wake/checkpoint' || path == '/load' || path == '/unload'
		|| path == '/v1/vram' || path == '/compact' || path == '/v1/compact'
		|| path == '/mcp' || path.starts_with('/v1/mcp/') || path.starts_with('/v1/extensions')
		|| path.starts_with('/v1/keys') || path.starts_with('/v1/tokens')
		|| path.starts_with('/v1/settings') || path.starts_with('/api/settings')
		|| path.starts_with('/api/download') || path.starts_with('/api/v1/instances')
		|| path.starts_with('/v1/image/') || path.starts_with('/sdapi/v1/')
		|| path == '/metrics' || path == '/v1/telemetry'
		|| path == '/api/expert-heat' || path == '/debug' || path.starts_with('/debug/')
		|| path.starts_with('/v1/runtime') || path.starts_with('/api/requests')
		|| path == '/v1/replica/identity' || path == '/props'
		|| path == '/v1/status' || path == '/api/system-one/config'
}

fn strip_cors_if_sensitive(resp http.Response, path string) http.Response {
	if !is_sensitive_cors_path(path) {
		return resp
	}
	mut r := resp
	r.header.delete(.access_control_allow_origin)
	return r
}

fn resolve_cors_origin(req http.Request) string {
	allow := os.getenv('ESV_CORS_ORIGIN').trim_space()
	// Fail-closed: never emit wildcard '*' by default; require explicit configured origin allowlist.
	if allow.len == 0 || allow == '*' {
		return ''
	}
	req_orig := header_get_opt(req.header, .origin).trim_space()
	if req_orig.len == 0 {
		return ''
	}
	for entry in allow.split(',') {
		e := entry.trim_space()
		if e.len > 0 && e != '*' && e == req_orig {
			return req_orig
		}
	}
	return ''
}

fn apply_cors_for_req(resp http.Response, req http.Request, path string) http.Response {
	if is_sensitive_cors_path(path) {
		mut r := resp
		r.header.delete(.access_control_allow_origin)
		return r
	}
	orig := resolve_cors_origin(req)
	mut r := resp
	if orig.len == 0 {
		r.header.delete(.access_control_allow_origin)
	} else {
		r.header.set(.access_control_allow_origin, orig)
		r.header.set(.vary, 'Origin')
	}
	return r
}

fn cors_preflight_resp_for_req(req http.Request, path string) http.Response {
	mut h := http.new_header()
	sensitive := is_sensitive_cors_path(path)
	if !sensitive {
		orig := resolve_cors_origin(req)
		if orig.len > 0 {
			h.add(.access_control_allow_origin, orig)
			if orig != '*' {
				h.add(.vary, 'Origin')
			}
		}
	}
	h.add(.access_control_allow_methods, 'GET, POST, PUT, PATCH, DELETE, OPTIONS')
	mut allow_hdrs := if sensitive {
		'Authorization, Content-Type, X-API-Key, Idempotency-Key'
	} else {
		'Authorization, Content-Type, X-API-Key, Idempotency-Key, *'
	}
	if !sensitive {
		if req_hdrs := req.header.get_custom('Access-Control-Request-Headers') {
			clean := req_hdrs.replace('\r', '').replace('\n', '').trim_space()
			if clean.len > 0 && clean.len <= 1024 {
				allow_hdrs = clean
			}
		} else if req_hdrs2 := req.header.get(.access_control_request_headers) {
			clean := req_hdrs2.replace('\r', '').replace('\n', '').trim_space()
			if clean.len > 0 && clean.len <= 1024 {
				allow_hdrs = clean
			}
		}
	}
	h.add(.access_control_allow_headers, allow_hdrs)
	header_set_custom_logged(mut h, 'Access-Control-Expose-Headers', s1_expose_headers)
	return http.new_response(
		status: .no_content
		header: h
		body:   ''
	)
}

// ===== D1-16: Unified ApiError Classifier + 503 Retry-After & Pooled Response Buffers =====

pub struct ApiError {
pub:
	status        http.Status
	err_type      string
	code          string
	message       string
	param         string
	retry_after_s int
}

pub fn api_error_classify(status http.Status, msg string, code string) ApiError {
	mut etype := 'invalid_request_error'
	mut retry_s := 0
	match status {
		.unauthorized {
			etype = 'authentication_error'
		}
		.forbidden {
			etype = 'permission_error'
		}
		.not_found {
			etype = 'not_found_error'
		}
		.too_many_requests {
			etype = 'rate_limit_error'
			retry_s = 2
		}
		.service_unavailable {
			etype = 'overloaded_error'
			retry_s = 1
		}
		.internal_server_error, .bad_gateway, .gateway_timeout {
			etype = 'server_error'
		}
		else {
			if code == 'overloaded' || code == 'server_overloaded' || code == 'busy' {
				etype = 'overloaded_error'
				retry_s = 1
			} else if code == 'rate_limit_exceeded' {
				etype = 'rate_limit_error'
				retry_s = 2
			}
		}
	}
	return ApiError{
		status:        status
		err_type:      etype
		code:          code
		message:       msg
		retry_after_s: retry_s
	}
}

pub fn (e ApiError) to_http_response() http.Response {
	param_part := if e.param.len > 0 { ',"param":${jstr(e.param)}' } else { '' }
	body := '{"error":{"message":${jstr(e.message)},"type":${jstr(e.err_type)},"code":${jstr(e.code)}${param_part}}}'
	mut resp := json_resp(e.status, body)
	if e.retry_after_s > 0 {
		resp.header.set(.retry_after, '${e.retry_after_s}')
	}
	return resp
}

pub fn (e ApiError) to_anthropic_response() http.Response {
	body := '{"type":"error","error":{"type":${jstr(e.err_type)},"message":${jstr(e.message)}}}'
	mut resp := json_resp(e.status, body)
	if e.retry_after_s > 0 {
		resp.header.set(.retry_after, '${e.retry_after_s}')
	}
	return resp
}

fn err_resp(status http.Status, msg string, code string) http.Response {
	return api_error_classify(status, msg, code).to_http_response()
}

fn err_resp_status(status int, message string, err_type string) http.Response {
	body := '{"error":{"message":${jstr(message)},"type":${jstr(err_type)},"code":${jstr(err_type)}}}'
	mut resp := http.Response{
		header:      http.new_header(key: .content_type, value: 'application/json')
		status_code: status
		status_msg:  http.status_from_int(status).str()
		body:        body
	}
	resp.set_version(.v1_1)
	return resp
}

const stream_fallback_capture_max_bytes = 4 * 1024 * 1024

// Bounded prefix capture for the non-streaming fallback tool-call parser.
// The SSE wire deltas are emitted directly from StreamDelta, so capping this
// secondary buffer cannot truncate anything sent to the client.
struct StreamFallbackCapture {
pub mut:
	sb        strings.Builder = strings.new_builder(256)
	truncated bool
}

fn (mut c StreamFallbackCapture) append(chunk string) {
	if chunk.len == 0 {
		return
	}
	if c.sb.len >= stream_fallback_capture_max_bytes {
		c.truncated = true
		return
	}
	remain := stream_fallback_capture_max_bytes - c.sb.len
	if chunk.len <= remain {
		c.sb.write_string(chunk)
	} else {
		c.sb.write_string(chunk[..remain])
		c.truncated = true
	}
}

fn (mut c StreamFallbackCapture) take() string {
	return c.sb.str()
}

fn (c &StreamFallbackCapture) len() int {
	return c.sb.len
}

@[heap]
pub struct ServerBufferPool {
pub mut:
	mu          sync.Mutex
	pool        [][]u8
	max_entries int = 32
	max_buf_cap int = 262144
	acquires    u64
	hits        u64
	releases    u64
	drops       u64
}

pub fn new_server_buffer_pool() &ServerBufferPool {
	return &ServerBufferPool{
		pool:        [][]u8{cap: 32}
		max_entries: 32
		max_buf_cap: 262144
	}
}

pub fn (mut p ServerBufferPool) acquire(min_cap int) []u8 {
	want := if min_cap > 256 { min_cap } else { 256 }
	p.mu.@lock()
	p.acquires++
	if p.pool.len > 0 {
		mut buf := p.pool.pop()
		p.hits++
		p.mu.unlock()
		buf.clear()
		if buf.cap < want {
			buf.ensure_cap(want)
		}
		return buf
	}
	p.mu.unlock()
	return []u8{cap: want}
}

pub fn (mut p ServerBufferPool) release(mut buf []u8) {
	if buf.cap == 0 || buf.cap > p.max_buf_cap {
		p.mu.@lock()
		p.drops++
		p.mu.unlock()
		// Consume the caller's header so a stale/double release cannot
		// publish the same backing storage twice.
		buf = []u8{}
		return
	}
	buf.clear()
	mut stored := buf
	// Invalidate the caller before publishing the buffer into the shared pool.
	buf = []u8{}
	p.mu.@lock()
	if p.pool.len < p.max_entries {
		p.pool << stored
		p.releases++
	} else {
		p.drops++
	}
	p.mu.unlock()
}

pub fn (mut p ServerBufferPool) stats() (u64, u64, u64, int) {
	p.mu.@lock()
	acq := p.acquires
	h := p.hits
	rel := p.releases
	cur := p.pool.len
	p.mu.unlock()
	return acq, h, rel, cur
}

// ===== D1-08: Per-request RequestTimings =====

pub struct RequestTimings {
pub:
	prompt_n               int
	prompt_ms              f64
	prompt_per_token_ms    f64
	prompt_per_second      f64
	predicted_n            int
	predicted_ms           f64
	predicted_per_token_ms f64
	predicted_per_second   f64
	cache_n                int
	ttft_ms                f64
	total_ms               f64
}

pub fn build_request_timings(prompt_n int, cache_n int, prompt_ms f64, predicted_n int, predicted_ms f64, ttft_ms f64, total_ms f64) RequestTimings {
	eval_prompt := if prompt_n > cache_n { prompt_n - cache_n } else { prompt_n }
	p_ms := sanitize_f64(if prompt_ms >= 0.0 { prompt_ms } else { 0.0 })
	d_ms := sanitize_f64(if predicted_ms >= 0.0 { predicted_ms } else { 0.0 })
	p_per_tok := if eval_prompt > 0 && p_ms > 0.0 { p_ms / f64(eval_prompt) } else { 0.0 }
	p_tps := if p_ms > 0.0 { f64(eval_prompt) / (p_ms / 1000.0) } else { 0.0 }
	d_per_tok := if predicted_n > 0 && d_ms > 0.0 { d_ms / f64(predicted_n) } else { 0.0 }
	d_tps := if d_ms > 0.0 { f64(predicted_n) / (d_ms / 1000.0) } else { 0.0 }
	return RequestTimings{
		prompt_n:               prompt_n
		prompt_ms:              p_ms
		prompt_per_token_ms:    sanitize_f64(p_per_tok)
		prompt_per_second:      sanitize_f64(p_tps)
		predicted_n:            predicted_n
		predicted_ms:           d_ms
		predicted_per_token_ms: sanitize_f64(d_per_tok)
		predicted_per_second:   sanitize_f64(d_tps)
		cache_n:                cache_n
		ttft_ms:                sanitize_f64(if ttft_ms >= 0.0 { ttft_ms } else { 0.0 })
		total_ms:               sanitize_f64(if total_ms >= 0.0 { total_ms } else { 0.0 })
	}
}

pub fn (t RequestTimings) to_json() string {
	return '{"prompt_n":${t.prompt_n},"prompt_ms":${t.prompt_ms:.3f},"prompt_per_token_ms":${t.prompt_per_token_ms:.4f},"prompt_per_second":${t.prompt_per_second:.2f},"predicted_n":${t.predicted_n},"predicted_ms":${t.predicted_ms:.3f},"predicted_per_token_ms":${t.predicted_per_token_ms:.4f},"predicted_per_second":${t.predicted_per_second:.2f},"cache_n":${t.cache_n},"ttft_ms":${t.ttft_ms:.3f},"total_ms":${t.total_ms:.3f}}'
}

// ===== D1-07: Chunked prompt_logprobs Helpers =====

pub fn prompt_logprobs_chunk_size() int {
	raw := os.getenv('HQ_PROMPT_LOGPROBS_CHUNK').trim_space()
	if raw.len > 0 {
		v := raw.int()
		if v >= 1 && v <= 1024 {
			return v
		}
	}
	return 128
}

fn parse_prompt_logprobs_opt(req_map map[string]json2.Any) int {
	if plp := req_map['prompt_logprobs'] {
		match plp {
			bool {
				return if plp { 1 } else { 0 }
			}
			int, i64, f64 {
				mut n := plp.int()
				if n < 0 {
					n = 0
				}
				if n > 20 {
					n = 20
				}
				return n
			}
			else {}
		}
	}
	return 0
}

pub fn extract_chunked_prompt_logprobs(prompt_ids []u32, chunk_size int, eval_chunk fn (chunk_toks []u32, start_pos int) []f32) []TokenLogprob {
	if prompt_ids.len == 0 {
		return []TokenLogprob{}
	}
	cs := if chunk_size > 0 { chunk_size } else { 128 }
	mut out := []TokenLogprob{cap: prompt_ids.len}
	out << TokenLogprob{
		token_id: prompt_ids[0]
		logprob:  f32(0.0)
	}
	mut pos := 0
	for pos < prompt_ids.len - 1 {
		mut end := pos + cs
		if end > prompt_ids.len - 1 {
			end = prompt_ids.len - 1
		}
		chunk := prompt_ids[pos..end]
		lps := eval_chunk(chunk, pos)
		for i := 0; i < chunk.len; i++ {
			target_tok := prompt_ids[pos + i + 1]
			lp_val := if i < lps.len { sanitize_f32(lps[i]) } else { f32(0.0) }
			out << TokenLogprob{
				token_id: target_tok
				logprob:  lp_val
			}
		}
		pos = end
	}
	return out
}

// ===== D1-20: Per-request LoopCD Override Parsing =====

pub fn parse_loopcd_overrides(req_map map[string]json2.Any) !(bool, f32, bool, int) {
	mut has_omega := false
	mut omega := f32(0.0)
	if v := req_map['loopcd_omega'] {
		if !(v is json2.Null) {
			f := match v {
				int { f64(v) }
				i64 { f64(v) }
				f64 { v }
				else { return error('loopcd_omega must be a number in 0.0..2.0') }
			}
			if math.is_nan(f) || math.is_inf(f, 0) || f < 0.0 || f > 2.0 {
				return error('loopcd_omega must be in 0.0..2.0, got ${f}')
			}
			has_omega = true
			omega = f32(f)
		}
	}
	mut has_ref := false
	mut ref_idx := 0
	if v := req_map['loopcd_ref'] {
		if !(v is json2.Null) {
			rf := match v {
				int { f64(v) }
				i64 { f64(v) }
				f64 { v }
				else { return error('loopcd_ref must be an integer in 0..4') }
			}
			if math.is_nan(rf) || math.is_inf(rf, 0) || math.floor(rf) != rf || rf < 0.0 || rf > 4.0 {
				return error('loopcd_ref must be an integer in 0..4, got ${rf}')
			}
			has_ref = true
			ref_idx = int(rf)
		}
	}
	return has_omega, omega, has_ref, ref_idx
}

fn parse_return_progress_opt(req_map map[string]json2.Any, hdr_val string) bool {
	if rp := req_map['return_progress'] {
		if !(rp is json2.Null) && rp.bool() {
			return true
		}
	}
	hv := hdr_val.trim_space().to_lower()
	return hv == '1' || hv == 'true' || hv == 'yes'
}

fn parse_timings_opt(req_map map[string]json2.Any) bool {
	if tp := req_map['timings_per_token'] {
		if !(tp is json2.Null) && tp.bool() {
			return true
		}
	}
	if rt := req_map['return_timings'] {
		if !(rt is json2.Null) && rt.bool() {
			return true
		}
	}
	return false
}

// knob_err_resp — structured knob-rejection 400 (thread:6afb3cd1 rubric,
// message:7c7da2fb): violations tagged server-side in config carry param +
// a machine-readable constraint so the console attributes without prose
// parsing and esctl can branch on code+param. Untagged (legacy) messages
// keep the plain envelope; the message text is verbatim either way so the
// admin_surface substring pins stay byte-passing. One error grammar with
// D-5's sealed envelope shape.
fn knob_err_resp(err string) http.Response {
	msg, tagged, v := config.split_violation('${err}')
	if !tagged {
		return err_resp(.bad_request, msg, 'invalid_knob')
	}
	constraint := if v.constraint.len > 0 { v.constraint } else { '{}' }
	return json_resp(.bad_request, '{"error":{"message":${jstr(msg)},"type":"invalid_request_error","code":"invalid_knob","reason":${jstr(v.code)},"param":${jstr(v.param)},"constraint":${constraint}}}')
}

fn hex_digit_val(b u8) int {
	if b >= `0` && b <= `9` {
		return int(b - `0`)
	}
	if b >= `a` && b <= `f` {
		return 10 + int(b - `a`)
	}
	if b >= `A` && b <= `F` {
		return 10 + int(b - `A`)
	}
	return -1
}

fn url_decode_query_component(s string) string {
	if !s.contains('%') && !s.contains('+') {
		return s
	}
	mut out := []u8{cap: s.len}
	mut i := 0
	for i < s.len {
		ch := s[i]
		if ch == `+` {
			out << ` `
			i++
		} else if ch == `%` && i + 2 < s.len {
			hi := hex_digit_val(s[i + 1])
			lo := hex_digit_val(s[i + 2])
			if hi >= 0 && lo >= 0 {
				out << u8((hi << 4) | lo)
				i += 3
				continue
			}
			out << ch
			i++
		} else {
			out << ch
			i++
		}
	}
	return out.bytestr()
}

const max_query_params = 64

fn parse_query_params(raw_url string) map[string]string {
	mut out := map[string]string{}
	if !raw_url.contains('?') {
		return out
	}
	qs := raw_url.all_after('?')
	mut count := 0
	for pair in qs.split('&') {
		if pair.len == 0 {
			continue
		}
		if count >= max_query_params {
			break
		}
		count++
		if pair.contains('=') {
			k := url_decode_query_component(pair.all_before('='))
			v := url_decode_query_component(pair.all_after('='))
			if k !in out {
				out[k] = v
			}
		} else {
			k := url_decode_query_component(pair)
			if k !in out {
				out[k] = ''
			}
		}
	}
	return out
}

fn has_header_token(hdr_val string, target_lower string) bool {
	if hdr_val.len == 0 {
		return false
	}
	for part in hdr_val.split(',') {
		if part.trim_space().to_lower() == target_lower {
			return true
		}
	}
	return false
}

fn is_json_ident_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
}

fn has_non_finite_json_literal(raw string) bool {
	mut in_str := false
	mut escaped := false
	mut i := 0
	for i < raw.len {
		ch := raw[i]
		if in_str {
			if escaped {
				escaped = false
			} else if ch == `\\` {
				escaped = true
			} else if ch == `"` {
				in_str = false
			}
			i++
			continue
		}
		if ch == `"` {
			in_str = true
			i++
			continue
		}
		if (ch == `N` || ch == `I` || ch == `n` || ch == `i`)
			&& (i == 0 || !is_json_ident_char(raw[i - 1])) {
			mut j := i
			for j < raw.len && is_json_ident_char(raw[j]) {
				j++
			}
			tok := raw[i..j].to_lower()
			if tok == 'nan' || tok == 'infinity' || tok == 'inf' {
				return true
			}
			i = j
			continue
		}
		i++
	}
	return false
}

pub fn decode_json_object(raw string) !map[string]json2.Any {
	if has_non_finite_json_literal(raw) {
		return error('Non-finite JSON literal (NaN/Infinity) is not allowed')
	}
	dec := json2.decode[json2.Any](raw)!
	if dec is map[string]json2.Any {
		return dec
	}
	return error('JSON root must be an object')
}

@[inline]
fn sanitize_f64(v f64) f64 {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return 0.0
	}
	return v
}

@[inline]
fn sanitize_f32(v f32) f32 {
	if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
		return f32(0.0)
	}
	return v
}

fn (mut h Handler) active_api_key() string {
	cfg := h.cfg_store.snapshot()
	if cfg.api_key.len > 0 {
		return cfg.api_key
	}
	return h.opts.api_key
}

fn constant_time_eq(a string, b string) bool {
	// Compare fixed-size SHA-256 digests so comparison avoids early length-mismatch return.
	ha := sha256.sum256(a.bytes())
	hb := sha256.sum256(b.bytes())
	return subtle.constant_time_compare(ha[..], hb[..]) == 1
}

fn (mut h Handler) has_valid_api_key(req http.Request) bool {
	expected := h.active_api_key()
	if expected.len == 0 {
		return true
	}
	if xkey := req.header.get_custom('X-API-Key') {
		if constant_time_eq(xkey.trim_space(), expected) {
			return true
		}
	}
	if xkey_lo := req.header.get_custom('x-api-key') {
		if constant_time_eq(xkey_lo.trim_space(), expected) {
			return true
		}
	}
	if !req.header.contains(.authorization) {
		return false
	}
	auth := req.header.get(.authorization) or {
		eprintln('[server] err=header_get_failed name=authorization')
		return false
	}
	if auth.len <= 7 || auth[..7].to_lower() != 'bearer ' {
		return false
	}
	return constant_time_eq(auth[7..].trim_space(), expected)
}

fn extract_session_cookie(req http.Request) string {
	if !req.header.contains(.cookie) {
		return ''
	}
	raw := req.header.get(.cookie) or {
		eprintln('[server] err=header_get_failed name=cookie')
		return ''
	}
	for part in raw.split(';') {
		p := part.trim_space()
		if p.starts_with('esv_session=') {
			return p['esv_session='.len..]
		}
	}
	return ''
}

fn (mut h Handler) has_valid_session_cookie(req http.Request) bool {
	cookie := extract_session_cookie(req)
	if cookie.len == 0 {
		return false
	}
	return h.cookie_signer.verify_session(cookie, time.now().unix())
}

fn (mut h Handler) check_auth(req http.Request, path string) bool {
	expected := h.active_api_key()
	norm_path := if path.len > 1 { path.trim_right('/') } else { path }
	if req.method == .options {
		return true
	}
	if norm_path == '/metrics' && h.has_metrics_token() {
		return h.verify_metrics_token_locked(extract_presented_api_key(req))
	}
	if expected.len == 0
		|| ((req.method == .get || req.method == .head)
			&& (norm_path == '/health' || norm_path == '/ping' || norm_path == '/ready'
				|| norm_path == '/health/ready')) {
		return true
	}
	// Static console assets are unauthenticated; all data/config endpoints stay guarded.
	if req.method == .get && (norm_path == '/admin' || norm_path == '/admin/app.js') {
		return true
	}
	if (req.method == .get || req.method == .head) && norm_path == '/favicon.ico' {
		return true
	}
	if h.has_valid_session_cookie(req) {
		return true
	}
	return h.has_valid_api_key(req)
}

fn header_get_opt(h http.Header, key http.CommonHeader) string {
	if val := h.get(key) {
		return val
	}
	return ''
}

fn header_get_custom_opt(h http.Header, name string) string {
	if val := h.get_custom(name) {
		return val
	}
	return ''
}

fn header_get_custom_any(h http.Header, names []string) string {
	for name in names {
		if val := h.get_custom(name) {
			return val
		}
	}
	return ''
}

fn header_set_custom_logged(mut h http.Header, name string, val string) {
	h.set_custom(name, val) or {
		eprintln('[server] warning: header set_custom(${name}) failed: ${err}')
	}
}

fn header_add_custom_logged(mut h http.Header, name string, val string) {
	h.add_custom(name, val) or {
		eprintln('[server] warning: header add_custom(${name}) failed: ${err}')
	}
}

fn write_http_response_logged(mut conn net.TcpConn, resp http.Response, keep_alive bool, ctx string) {
	write_http_response(mut conn, resp, keep_alive) or {
		eprintln('[server] warning: ${ctx} write_http_response failed: ${err}')
	}
}

fn write_sse_headers_logged(mut conn net.TcpConn, ctx string) bool {
	write_sse_headers(mut conn) or {
		eprintln('[server] warning: ${ctx} write_sse_headers failed: ${err}')
		return false
	}
	return true
}

fn write_sse_chunk_logged(mut conn net.TcpConn, chunk string, ctx string) bool {
	write_sse_chunk(mut conn, chunk) or {
		eprintln('[server] warning: ${ctx} write_sse_chunk failed: ${err}')
		return false
	}
	return true
}

fn write_sse_end_logged(mut conn net.TcpConn, ctx string) {
	write_sse_end(mut conn) or {
		eprintln('[server] warning: ${ctx} write_sse_end failed: ${err}')
	}
}
