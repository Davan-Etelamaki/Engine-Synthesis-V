module server

import cognition
import config
import crypto.subtle
import json2
import math
import model
import multimodal
import net.http
import os
import scheduler
import strings
import sync
import sync.stdatomic
import tokenizer

@[inline]
// Replace any invalid or truncated UTF-8 byte sequence with U+FFFD so JSON
// responses never emit raw invalid UTF-8 bytes from byte-level BPE tokens.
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

fn json_resp(status http.Status, body string) http.Response {
	mut h := http.new_header(key: .content_type, value: 'application/json')
	h.add(.access_control_allow_origin, '*')
	return http.new_response(
		status: status
		header: h
		body:   body
	)
}

fn text_resp(status http.Status, content_type string, body string) http.Response {
	mut h := http.new_header(key: .content_type, value: content_type)
	h.add(.access_control_allow_origin, '*')
	return http.new_response(
		status: status
		header: h
		body:   body
	)
}

fn is_sensitive_cors_path(path string) bool {
	return path == '/admin' || path.starts_with('/admin/') || path == '/knobs'
		|| path == '/loop_count' || path.starts_with('/v1/kv/') || path == '/v1/snapshots'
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
	if allow.len == 0 || allow == '*' {
		return '*'
	}
	req_orig := (req.header.get(.origin) or { '' }).trim_space()
	if req_orig.len == 0 {
		return ''
	}
	for entry in allow.split(',') {
		e := entry.trim_space()
		if e.len > 0 && e == req_orig {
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
	if orig == '*' {
		return resp
	}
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
	h.set_custom('Access-Control-Expose-Headers', s1_expose_headers) or {}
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

@[heap]
pub struct ServerBufferPool {
pub mut:
	mu           sync.Mutex
	pool         [][]u8
	max_entries  int = 32
	max_buf_cap  int = 262144
	acquires     u64
	hits         u64
	releases     u64
	drops        u64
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
		return
	}
	buf.clear()
	p.mu.@lock()
	if p.pool.len < p.max_entries {
		p.pool << buf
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

fn parse_query_params(raw_url string) map[string]string {
	mut out := map[string]string{}
	if !raw_url.contains('?') {
		return out
	}
	qs := raw_url.all_after('?')
	for pair in qs.split('&') {
		if pair.len == 0 {
			continue
		}
		if pair.contains('=') {
			k := url_decode_query_component(pair.all_before('='))
			v := url_decode_query_component(pair.all_after('='))
			out[k] = v
		} else {
			out[url_decode_query_component(pair)] = ''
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

fn decode_json_object(raw string) !map[string]json2.Any {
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
	if a.len != b.len {
		return false
	}
	return subtle.constant_time_compare(a.bytes(), b.bytes()) == 1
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
	auth := req.header.get(.authorization) or { return false }
	if auth.len <= 7 || auth[..7].to_lower() != 'bearer ' {
		return false
	}
	return constant_time_eq(auth[7..].trim_space(), expected)
}

fn (mut h Handler) check_auth(req http.Request, path string) bool {
	expected := h.active_api_key()
	norm_path := if path.len > 1 { path.trim_right('/') } else { path }
	if expected.len == 0 || norm_path == '/health' {
		return true
	}
	// Static console assets are unauthenticated; all data/config endpoints stay guarded.
	if req.method == .get && (norm_path == '/admin' || norm_path == '/admin/app.js') {
		return true
	}
	if req.method == .options {
		return true
	}
	return h.has_valid_api_key(req)
}

fn parse_tools(req_map map[string]json2.Any) []tokenizer.ChatTool {
	mut out := []tokenizer.ChatTool{}
	tools_any := req_map['tools'] or { return out }
	for item in tools_any.as_array() {
		tm := item.as_map()
		ttype := (tm['type'] or { json2.Any('function') }).str()
		fn_map := (tm['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		name := (fn_map['name'] or { json2.Any('') }).str()
		if name.len == 0 {
			continue
		}
		desc := (fn_map['description'] or { json2.Any('') }).str()
		params_str := if p := fn_map['parameters'] { p.json_str() } else { '{}' }
		out << tokenizer.ChatTool{
			tool_type: ttype
			function:  tokenizer.ChatToolFunction{
				name:        name
				description: desc
				parameters:  params_str
			}
		}
	}
	return out
}

pub struct MediaAttachment {
pub:
	kind       string // 'image' | 'video'
	url        string
	frame_urls []string
	fps        f32 = 2.0
}

fn parse_video_fps_opt(m map[string]json2.Any, default_fps f32) f32 {
	if fv := m['fps'] {
		v := f32(fv.f64())
		if v > 0.0 && v <= 60.0 {
			return v
		}
	}
	return default_fps
}

fn extract_frame_url_list(arr []json2.Any) []string {
	mut frames := []string{cap: arr.len}
	for item in arr {
		match item {
			string {
				s := item.trim_space()
				if s.len > 0 {
					frames << s
				}
			}
			map[string]json2.Any {
				u := (item['url'] or { item['image_url'] or { json2.Any('') } }).str().trim_space()
				if u.len > 0 {
					frames << u
				}
			}
			else {}
		}
	}
	return frames
}

fn extract_media_attachment(pm map[string]json2.Any) ?MediaAttachment {
	ptype := (pm['type'] or { json2.Any('') }).str().trim_space().to_lower()
	match ptype {
		'image_url' {
			if iu := pm['image_url'] {
				match iu {
					string {
						return MediaAttachment{
							kind: 'image'
							url:  iu.trim_space()
						}
					}
					map[string]json2.Any {
						return MediaAttachment{
							kind: 'image'
							url:  (iu['url'] or { json2.Any('') }).str().trim_space()
						}
					}
					else {}
				}
			}
			if u := pm['url'] {
				return MediaAttachment{
					kind: 'image'
					url:  u.str().trim_space()
				}
			}
		}
		'input_image' {
			if iu := pm['image_url'] {
				match iu {
					string {
						return MediaAttachment{
							kind: 'image'
							url:  iu.trim_space()
						}
					}
					map[string]json2.Any {
						return MediaAttachment{
							kind: 'image'
							url:  (iu['url'] or { json2.Any('') }).str().trim_space()
						}
					}
					else {}
				}
			}
			if u := pm['url'] {
				return MediaAttachment{
					kind: 'image'
					url:  u.str().trim_space()
				}
			}
		}
		'image' {
			if src_any := pm['source'] {
				sm := src_any.as_map()
				stype := (sm['type'] or { json2.Any('') }).str().trim_space().to_lower()
				if stype == 'base64' {
					mt := (sm['media_type'] or { json2.Any('image/png') }).str().trim_space()
					data := (sm['data'] or { json2.Any('') }).str().trim_space()
					return MediaAttachment{
						kind: 'image'
						url:  if data.len > 0 { 'data:${mt};base64,${data}' } else { 'data:${mt};base64,' }
					}
				}
				if stype == 'url' {
					return MediaAttachment{
						kind: 'image'
						url:  (sm['url'] or { json2.Any('') }).str().trim_space()
					}
				}
			}
			if iu := pm['image_url'] {
				match iu {
					string {
						return MediaAttachment{
							kind: 'image'
							url:  iu.trim_space()
						}
					}
					map[string]json2.Any {
						return MediaAttachment{
							kind: 'image'
							url:  (iu['url'] or { json2.Any('') }).str().trim_space()
						}
					}
					else {}
				}
			}
			if u := pm['url'] {
				return MediaAttachment{
					kind: 'image'
					url:  u.str().trim_space()
				}
			}
		}
		'video_url', 'input_video', 'video' {
			top_fps := parse_video_fps_opt(pm, f32(2.0))
			if v_any := pm['video'] {
				match v_any {
					[]json2.Any {
						frames := extract_frame_url_list(v_any)
						if frames.len > 0 {
							return MediaAttachment{
								kind:       'video'
								url:        frames[0]
								frame_urls: frames
								fps:        top_fps
							}
						}
					}
					string {
						return MediaAttachment{
							kind: 'video'
							url:  v_any.trim_space()
							fps:  top_fps
						}
					}
					else {}
				}
			}
			if f_any := pm['frames'] {
				match f_any {
					[]json2.Any {
						frames := extract_frame_url_list(f_any)
						if frames.len > 0 {
							return MediaAttachment{
								kind:       'video'
								url:        frames[0]
								frame_urls: frames
								fps:        top_fps
							}
						}
					}
					else {}
				}
			}
			if vu := pm['video_url'] {
				match vu {
					string {
						return MediaAttachment{
							kind: 'video'
							url:  vu.trim_space()
							fps:  top_fps
						}
					}
					[]json2.Any {
						frames := extract_frame_url_list(vu)
						if frames.len > 0 {
							return MediaAttachment{
								kind:       'video'
								url:        frames[0]
								frame_urls: frames
								fps:        top_fps
							}
						}
					}
					map[string]json2.Any {
						fps := parse_video_fps_opt(vu, top_fps)
						if vf := vu['frames'] {
							if vf is []json2.Any {
								frames := extract_frame_url_list(vf)
								if frames.len > 0 {
									return MediaAttachment{
										kind:       'video'
										url:        frames[0]
										frame_urls: frames
										fps:        fps
									}
								}
							}
						}
						return MediaAttachment{
							kind: 'video'
							url:  (vu['url'] or { json2.Any('') }).str().trim_space()
							fps:  fps
						}
					}
					else {}
				}
			}
			if u := pm['url'] {
				return MediaAttachment{
					kind: 'video'
					url:  u.str().trim_space()
					fps:  top_fps
				}
			}
		}
		else {}
	}
	return none
}

fn is_media_content_part_type(ptype string) bool {
	p := ptype.trim_space().to_lower()
	return p == 'image_url' || p == 'input_image' || p == 'image' || p == 'video_url'
		|| p == 'input_video' || p == 'video' || p == 'audio_url' || p == 'input_audio'
		|| p == 'audio'
}

pub fn parse_messages_with_media_validated(req_map map[string]json2.Any) !([]tokenizer.ChatMessage, []MediaAttachment) {
	msgs_any := (req_map['messages'] or { json2.Any([]json2.Any{}) }).as_array()
	mut msgs := []tokenizer.ChatMessage{cap: msgs_any.len}
	mut media := []MediaAttachment{}
	for item in msgs_any {
		mm := item.as_map()
		role := (mm['role'] or { json2.Any('user') }).str()
		mut tcalls := []tokenizer.ChatToolCall{}
		if tcs := mm['tool_calls'] {
			for tc_any in tcs.as_array() {
				tcm := tc_any.as_map()
				fnm := (tcm['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
				args_val := fnm['arguments'] or { json2.Any('') }
				args_str := match args_val {
					string { args_val }
					else { args_val.json_str() }
				}
				tcalls << tokenizer.ChatToolCall{
					id:        sanitize_utf8((tcm['id'] or { json2.Any('') }).str())
					call_type: (tcm['type'] or { json2.Any('function') }).str()
					name:      sanitize_utf8((fnm['name'] or { json2.Any('') }).str())
					arguments: sanitize_utf8(args_str)
				}
			}
		}
		mut content_str := ''
		if c_any := mm['content'] {
			match c_any {
				string {
					content_str = sanitize_utf8(c_any)
				}
				[]json2.Any {
					mut csb := strings.new_builder(128)
					for part in c_any {
						match part {
							string {
								csb.write_string(sanitize_utf8(part))
							}
							else {
								pm := part.as_map()
								ptype := (pm['type'] or { json2.Any('text') }).str()
								if ptype == 'text' || ptype == 'input_text' {
									csb.write_string(sanitize_utf8((pm['text'] or { json2.Any('') }).str()))
								} else if att := extract_media_attachment(pm) {
									multimodal.validate_media_role(role)!
									midx := media.len
									media << att
									csb.write_string('<|esv_media_${midx}|>')
								} else if is_media_content_part_type(ptype) {
									multimodal.validate_media_role(role)!
								}
							}
						}
					}
					content_str = csb.str()
				}
				else {
					content_str = sanitize_utf8(c_any.str())
				}
			}
		}
		msgs << tokenizer.ChatMessage{
			role:              role
			content:           content_str
			reasoning_content: sanitize_utf8((mm['reasoning_content'] or { json2.Any('') }).str())
			tool_calls:        tcalls
			tool_call_id:      sanitize_utf8((mm['tool_call_id'] or { json2.Any('') }).str())
			name:              sanitize_utf8((mm['name'] or { json2.Any('') }).str())
		}
	}
	return msgs, media
}

fn parse_messages_with_media(req_map map[string]json2.Any) ([]tokenizer.ChatMessage, []MediaAttachment) {
	return parse_messages_with_media_validated(req_map) or {
		return []tokenizer.ChatMessage{}, []MediaAttachment{}
	}
}

fn parse_messages(req_map map[string]json2.Any) []tokenizer.ChatMessage {
	msgs, _ := parse_messages_with_media(req_map)
	return msgs
}

pub fn (mut h Handler) prepare_multimodal_tokens(prompt string, media []MediaAttachment) !([]u32, []model.ImageEmbedSpan) {
	if media.len == 0 {
		return h.encode_prompt(prompt), []model.ImageEmbedSpan{}
	}
	if h.opts.model == unsafe { nil } || !h.opts.model.has_vision_encoder() {
		return error('Vision input provided, but this model has no active vision encoder')
	}
	v_start, _v_img, v_end := h.opts.model.vision_token_ids()
	merge := h.opts.model.vision_spatial_merge_size()
	mut out_ids := []u32{}
	mut spans := []model.ImageEmbedSpan{}
	mut cursor := 0
	for idx, att in media {
		if att.url.len == 0 && att.frame_urls.len == 0 {
			return error('Empty ${att.kind} URL at attachment index ${idx}')
		}
		marker := '<|esv_media_${idx}|>'
		if pos := prompt.index_after(marker, cursor) {
			if pos > cursor {
				out_ids << h.encode_prompt(prompt[cursor..pos])
			}
			cursor = pos + marker.len
		}
		if att.kind == 'video' {
			v_urls := if att.frame_urls.len > 0 { att.frame_urls } else { [att.url] }
			v_fps := if att.fps > 0.0 { att.fps } else { f32(2.0) }
			venc := h.opts.model.encode_video_frames_gpu(v_urls, v_fps)!
			if h.kernel_watchdog != unsafe { nil } {
				h.kernel_watchdog.record_vision_call()
			}
			for f_idx, frame in venc.frames {
				if f_idx < venc.timestamp_tags.len && venc.timestamp_tags[f_idx].len > 0 {
					out_ids << h.encode_prompt(venc.timestamp_tags[f_idx])
				}
				out_ids << v_start
				span_start := out_ids.len
				out_ids << multimodal.image_synthetic_token_ids(frame.img_hash, frame.num_tokens)
				mh := if merge > 1 && frame.grid_h >= merge && (frame.grid_h / merge) * (frame.grid_w / merge) * frame.grid_t == frame.num_tokens {
					frame.grid_h / merge
				} else {
					frame.grid_h
				}
				mw := if merge > 1 && frame.grid_w >= merge && (frame.grid_h / merge) * (frame.grid_w / merge) * frame.grid_t == frame.num_tokens {
					frame.grid_w / merge
				} else {
					frame.grid_w
				}
				spans << model.ImageEmbedSpan{
					start_pos:  span_start
					num_tokens: frame.num_tokens
					grid_t:     frame.grid_t
					grid_h:     mh
					grid_w:     mw
					embeds_f16: frame.embeds_f16
					img_hash:   frame.img_hash
				}
				out_ids << v_end
			}
		} else {
			enc := h.opts.model.encode_image_url(att.url)!
			if h.kernel_watchdog != unsafe { nil } {
				h.kernel_watchdog.record_vision_call()
			}
			out_ids << v_start
			span_start := out_ids.len
			out_ids << multimodal.image_synthetic_token_ids(enc.img_hash, enc.num_tokens)
			mh := if merge > 1 && enc.grid_h >= merge && (enc.grid_h / merge) * (enc.grid_w / merge) * enc.grid_t == enc.num_tokens {
				enc.grid_h / merge
			} else {
				enc.grid_h
			}
			mw := if merge > 1 && enc.grid_w >= merge && (enc.grid_h / merge) * (enc.grid_w / merge) * enc.grid_t == enc.num_tokens {
				enc.grid_w / merge
			} else {
				enc.grid_w
			}
			spans << model.ImageEmbedSpan{
				start_pos:  span_start
				num_tokens: enc.num_tokens
				grid_t:     enc.grid_t
				grid_h:     mh
				grid_w:     mw
				embeds_f16: enc.embeds_f16
				img_hash:   enc.img_hash
			}
			out_ids << v_end
		}
	}
	if cursor < prompt.len {
		out_ids << h.encode_prompt(prompt[cursor..])
	}
	cfg := h.cfg_store.snapshot()
	if spans.len > 0 && cfg.max_seq_len > 0 && out_ids.len > cfg.max_seq_len {
		return apply_leave_out_image_eviction(out_ids, spans, 0, cfg.max_seq_len)
	}
	return out_ids, spans
}

fn extract_grammar_spec(req_map map[string]json2.Any) string {
	if g := req_map['grammar'] {
		s := g.str().trim_space()
		if s.len > 0 {
			return s
		}
	}
	if gg := req_map['guided_grammar'] {
		s := gg.str().trim_space()
		if s.len > 0 {
			return s
		}
	}
	if gc := req_map['guided_choice'] {
		arr := gc.as_array()
		if arr.len > 0 {
			mut alts := []string{cap: arr.len}
			for item in arr {
				alts << jstr(item.str())
			}
			return 'root ::= ${alts.join(' | ')}'
		}
	}
	if gr := req_map['guided_regex'] {
		s := gr.str().trim_space()
		if s.len > 0 {
			return 'root ::= ${jstr(s)}'
		}
	}
	if so := req_map['structured_outputs'] {
		sm := so.as_map()
		if sg := sm['grammar'] {
			s := sg.str().trim_space()
			if s.len > 0 {
				return s
			}
		}
		if sc := sm['choice'] {
			arr := sc.as_array()
			if arr.len > 0 {
				mut alts := []string{cap: arr.len}
				for item in arr {
					alts << jstr(item.str())
				}
				return 'root ::= ${alts.join(' | ')}'
			}
		}
		if sr := sm['regex'] {
			s := sr.str().trim_space()
			if s.len > 0 {
				return 'root ::= ${jstr(s)}'
			}
		}
	}
	return ''
}

fn parse_sampler_params(req_map map[string]json2.Any) cognition.SamplerParams {
	mut p := cognition.SamplerParams{}
	if v := req_map['temperature'] { if f := parse_finite_f32_any(v) { p.temperature = f } }
	if v := req_map['top_p'] { if f := parse_finite_f32_any(v) { p.top_p = f } }
	if 'top_p' !in req_map { if v := req_map['typical_p'] { if f := parse_finite_f32_any(v) { p.top_p = f } } }
	if v := req_map['top_k'] { if n := parse_strict_int_any(v) { p.top_k = n } }
	if v := req_map['min_p'] { if f := parse_finite_f32_any(v) { p.min_p = f } }
	if v := req_map['repetition_penalty'] { if f := parse_finite_f32_any(v) { p.repetition_penalty = f } }
	if v := req_map['presence_penalty'] { if f := parse_finite_f32_any(v) { p.presence_penalty = f } }
	if v := req_map['frequency_penalty'] { if f := parse_finite_f32_any(v) { p.frequency_penalty = f } }
	if v := req_map['seed'] { if s := parse_strict_i64_any(v) { p.seed = s } }
	mut has_max_toks := false
	for mk in ['max_tokens', 'max_completion_tokens', 'max_new_tokens'] {
		if !has_max_toks {
			if v := req_map[mk] { if n := parse_strict_int_any(v) { p.max_tokens = n; has_max_toks = true } }
		}
	}
	if s := req_map['stop'] {
		match s {
			string {
				if s.len > 0 {
					p.stop = [s]
				}
			}
			[]json2.Any {
				for item in s {
					st := item.str()
					if st.len > 0 {
						p.stop << st
					}
				}
			}
			else {}
		}
	}
	if bs := req_map['banned_strings'] {
		match bs {
			string {
				if bs.len > 0 && bs !in p.stop {
					p.stop << bs
				}
			}
			[]json2.Any {
				for item in bs {
					st := item.str()
					if st.len > 0 && st !in p.stop {
						p.stop << st
					}
				}
			}
			else {}
		}
	}
	return cognition.normalize_sampler_params(p)
}

fn (mut h Handler) encode_prompt(prompt string) []u32 {
	if tok := h.tok {
		// R-9: the request path must never mutate the tokenizer. `word_cache` lives
		// inside the shared BpeTokenizer (every `?BpeTokenizer` copy aliases the same
		// map), and `encode` writes into it, so two request threads — or a request
		// thread and the owner loop's lane — encoding concurrently raced on an
		// unsynchronised map. `encode_readonly` runs the same BPE walk and reads the
		// cache without writing it, which makes the tokenizer immutable after
		// `new_handler` boot for every threaded path. Consequence priced in: the memo
		// stays cold in server mode, so a cold-word prompt pays the merge work it
		// would have cached. If a profile ever puts tokenisation on the critical
		// path, the fix is a boot-warmed or per-thread cache, not a lock here.
		ids := tok.encode_readonly(prompt)
		if ids.len > 0 {
			return ids
		}
	}
	// Fallback deterministic byte-ID mapping when no tokenizer.json is loaded.
	mut ids := []u32{cap: prompt.len}
	for b in prompt.bytes() {
		ids << u32(b) + 1
	}
	return ids
}

fn is_valid_json_number(t string) bool {
	if t.len == 0 {
		return false
	}
	mut i := 0
	if t[i] == `-` {
		i++
		if i >= t.len {
			return false
		}
	}
	if t[i] == `0` {
		i++
		if i < t.len && t[i] >= `0` && t[i] <= `9` {
			return false
		}
	} else if t[i] >= `1` && t[i] <= `9` {
		i++
		for i < t.len && t[i] >= `0` && t[i] <= `9` {
			i++
		}
	} else {
		return false
	}
	if i < t.len && t[i] == `.` {
		i++
		if i >= t.len || t[i] < `0` || t[i] > `9` {
			return false
		}
		for i < t.len && t[i] >= `0` && t[i] <= `9` {
			i++
		}
	}
	if i < t.len && (t[i] == `e` || t[i] == `E`) {
		i++
		if i < t.len && (t[i] == `+` || t[i] == `-`) {
			i++
		}
		if i >= t.len || t[i] < `0` || t[i] > `9` {
			return false
		}
		for i < t.len && t[i] >= `0` && t[i] <= `9` {
			i++
		}
	}
	return i == t.len
}

fn encode_json_typed_value(v string) string {
	t := v.trim_space()
	if t == 'true' || t == 'false' || t == 'null' {
		return t
	}
	if t.len > 0 && (t[0] == `{` || t[0] == `[`) {
		if _ := json2.decode[json2.Any](t) {
			return t
		}
	}
	if is_valid_json_number(t) {
		return t
	}
	return jstr(v)
}

fn find_tool_schema_json(offered_tools []tokenizer.ChatTool, name string) string {
	for t in offered_tools {
		if t.function.name == name {
			return t.function.parameters
		}
	}
	return ''
}

fn jstr_inner(s string) string {
	q := jstr(s)
	if q.len >= 2 {
		return q[1..q.len - 1]
	}
	return ''
}

fn encode_tool_call_json_with_schema(tc cognition.ParsedToolCall, idx int, call_id string, schema_json string) string {
	args_json := cognition.normalize_tool_args_json(tc.args, schema_json)
	return '{"index":${idx},"id":${jstr(call_id)},"type":"function","function":{"name":${jstr(tc.name)},"arguments":${jstr(args_json)}}}'
}

fn encode_tool_call_json(tc cognition.ParsedToolCall, idx int, call_id string) string {
	return encode_tool_call_json_with_schema(tc, idx, call_id, '')
}

fn extract_template_json(req_map map[string]json2.Any) (string, string) {
	mut tools_json := ''
	if ta := req_map['tools'] {
		match ta {
			[]json2.Any {
				if ta.len > 0 {
					tools_json = ta.json_str()
				}
			}
			else {}
		}
	}
	mut response_format_json := ''
	if rf := req_map['response_format'] {
		match rf {
			map[string]json2.Any {
				rf_type := (rf['type'] or { json2.Any('text') }).str()
				if rf_type == 'json_schema' || rf_type == 'json_object' || 'json_schema' in rf
					|| 'properties' in rf {
					response_format_json = rf.json_str()
				}
			}
			else {}
		}
	}
	if rts := req_map['response_templates'] {
		rt_str := rts.json_str()
		if rt_str.len > 2 {
			if response_format_json.len == 0 {
				response_format_json = '{"response_templates":${rt_str}}'
			} else {
				response_format_json = '{"response_format":${response_format_json},"response_templates":${rt_str}}'
			}
		}
	}
	if response_format_json.len == 0 {
		if gj := req_map['guided_json'] {
			gj_str := match gj {
				string { gj }
				else { gj.json_str() }
			}
			if gj_str.trim_space().len > 0 {
				response_format_json = '{"type":"json_schema","json_schema":{"name":"guided","schema":${gj_str}}}'
			}
		} else if so := req_map['structured_outputs'] {
			sm := so.as_map()
			if sj := sm['json'] {
				sj_str := match sj {
					string { sj }
					else { sj.json_str() }
				}
				if sj_str.trim_space().len > 0 {
					response_format_json = '{"type":"json_schema","json_schema":{"name":"structured","schema":${sj_str}}}'
				}
			}
		}
	}
	return tools_json, response_format_json
}

fn parse_logit_bias(req_map map[string]json2.Any) map[int]f32 {
	mut out := map[int]f32{}
	if lb := req_map['logit_bias'] {
		lb_map := lb.as_map()
		for k, v in lb_map {
			ks := k.trim_space()
			if ks.len == 0 {
				continue
			}
			tid := ks.int()
			if tid > 0 || ks == '0' {
				out[tid] = v.f32()
			}
		}
	}
	if bt := req_map['banned_tokens'] {
		if bt is []json2.Any {
			for item in bt {
				tid := item.int()
				if tid >= 0 {
					out[tid] = f32(-1e9)
				}
			}
		}
	}
	return out
}

fn parse_logprobs_opts(req_map map[string]json2.Any) (bool, int) {
	mut want := false
	mut top_n := 0
	if lp := req_map['logprobs'] {
		match lp {
			bool {
				want = lp
			}
			int {
				if lp > 0 {
					want = true
					top_n = lp
				}
			}
			f64 {
				if lp > 0 {
					want = true
					top_n = int(lp)
				}
			}
			else {}
		}
	}
	if tlp := req_map['top_logprobs'] {
		n := tlp.int()
		if n > 0 {
			want = true
			top_n = n
		}
	}
	if top_n > 20 {
		top_n = 20
	}
	return want, top_n
}

fn build_template_controller(tools_json string, response_format_json string, enable_thinking bool) ?cognition.DynamicTemplateController {
	if tools_json.len == 0 && response_format_json.len == 0 {
		return none
	}
	mut ctrl := cognition.new_dynamic_template_controller(map[string]cognition.ResponseTemplate{})
	mut added := 0
	if tools_json.len > 0 {
		added += ctrl.register_from_json(tools_json)
	}
	mut auto_schema_name := ''
	if response_format_json.len > 0 {
		rf_templates := cognition.parse_tools_to_templates(response_format_json)
		for k, v in rf_templates {
			ctrl.register(v)
			added++
			if auto_schema_name.len == 0 && response_format_json.contains('"json_schema"') {
				auto_schema_name = k
			}
		}
	}
	if added == 0 {
		return none
	}
	ctrl.set_thinking_enabled(enable_thinking)
	if auto_schema_name.len > 0 {
		ctrl.set_auto_activate(auto_schema_name)
		if !enable_thinking {
			ctrl.activate(auto_schema_name)
		}
	}
	return ctrl
}

fn (mut h Handler) advance_template_fast_forward(mut tpl_ctrl cognition.DynamicTemplateController, delta string) (string, []u32) {
	if delta.len == 0 {
		return '', []u32{}
	}
	if tpl_ctrl.active {
		tpl_ctrl.advance_after_model_token(delta)
	} else {
		_ = tpl_ctrl.on_text_emitted(delta)
	}
	if tpl_ctrl.active {
		ff := tpl_ctrl.next_fast_forward_chunk()
		if ff.len > 0 {
			ff_toks := h.encode_prompt(ff)
			return ff, ff_toks
		}
	}
	return '', []u32{}
}

fn parse_request_budget_extras(req_map map[string]json2.Any, logit_bias map[int]f32, want_logprobs bool, top_logprobs int) RequestForwardExtras {
	mut min_toks := if mv := req_map['min_tokens'] { parse_strict_int_any(mv) or { 0 } } else { 0 }
	if min_toks < 0 {
		min_toks = 0
	}
	mut n_branches := if nv := req_map['n'] { parse_strict_int_any(nv) or { 1 } } else { 1 }
	if n_branches < 1 {
		n_branches = 1
	}
	mut best_of := if bv := req_map['best_of'] { parse_strict_int_any(bv) or { 1 } } else { 1 }
	if best_of < 1 {
		best_of = 1
	}
	mut effort := ''
	if re_any := req_map['reasoning_effort'] {
		if !(re_any is json2.Null) {
			effort = re_any.str().trim_space().to_lower()
		}
	}
	if effort.len == 0 {
		if r_any := req_map['reasoning'] {
			if !(r_any is json2.Null) {
				rm := r_any.as_map()
				if ef_any := rm['effort'] {
					if !(ef_any is json2.Null) {
						effort = ef_any.str().trim_space().to_lower()
					}
				}
			}
		}
	}
	mut think_budget := (req_map['thinking_budget_tokens'] or { json2.Any(0) }).int()
	if th_any := req_map['thinking'] {
		thm := th_any.as_map()
		if bt := thm['budget_tokens'] {
			think_budget = bt.int()
		}
	}
	if think_budget < 0 {
		think_budget = 0
	}
	grammar_src := extract_grammar_spec(req_map)
	prompt_lp_n := parse_prompt_logprobs_opt(req_map)
	ret_prog := parse_return_progress_opt(req_map, '')
	ret_tim := parse_timings_opt(req_map)
	has_l_omega, l_omega, has_l_ref, l_ref := parse_loopcd_overrides(req_map) or {
		false, f32(0.0), false, 0
	}
	return RequestForwardExtras{
		logit_bias:             logit_bias
		want_logprobs:          want_logprobs
		top_logprobs:           top_logprobs
		prompt_logprobs_n:      prompt_lp_n
		min_tokens:             min_toks
		n_branches:             n_branches
		best_of:                best_of
		thinking_budget_tokens: think_budget
		reasoning_effort:       effort
		grammar_src:            grammar_src
		has_loopcd_omega:       has_l_omega
		loopcd_omega:           l_omega
		has_loopcd_ref:         has_l_ref
		loopcd_ref:             l_ref
		return_progress:        ret_prog
		return_timings:         ret_tim
	}
}

fn (mut h Handler) compute_budget_for_request(prompt_toks int, params cognition.SamplerParams, enable_thinking bool, extras RequestForwardExtras) scheduler.RequestContextBudget {
	cfg := h.cfg_store.snapshot()
	return scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:          prompt_toks
		max_tokens:             params.max_tokens
		min_tokens:             extras.min_tokens
		n:                      extras.n_branches
		best_of:                extras.best_of
		enable_thinking:        enable_thinking
		thinking_budget_tokens: extras.thinking_budget_tokens
		reasoning_effort:       extras.reasoning_effort
		is_decision_only:       extras.is_decision_only
		is_extraction:          extras.is_extraction
		extraction_fields:      extras.extraction_fields
		draft_tokens:           cfg.draft_tokens
		page_size:              cfg.page_size
		model_max_seq_len:      cfg.max_seq_len
	})
}

fn with_budget_headers(resp http.Response, budget scheduler.RequestContextBudget) http.Response {
	if budget.max_context_tokens <= 0 {
		return resp
	}
	mut r := resp
	r.header.set_custom('X-ESV-Max-Context-Tokens', budget.max_context_tokens.str()) or {}
	r.header.set_custom('X-ESV-Reserved-Pages', budget.reserved_pages.str()) or {}
	return r
}

// with_step_header attaches x-esv-step-index: the last step boundary this
// response's output came from (§3/I6 truthful incremental). It is omitted
// when the owner-loop seam is off — no loop-side boundary numbering exists
// then, and a fabricated index would be untruthful.
fn with_step_header(resp http.Response, esv_step int) http.Response {
	if esv_step < 0 {
		return resp
	}
	mut r := resp
	r.header.set_custom('x-esv-step-index', esv_step.str()) or {}
	return r
}

fn (mut h Handler) next_req_id(prefix string) string {
	seq := stdatomic.add_i64(&h.req_seq, 1)
	return '${prefix}-${seq}'
}
