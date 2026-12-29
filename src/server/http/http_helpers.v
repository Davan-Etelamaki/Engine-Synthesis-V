module http
import server.infra
import server.security
import server.wire

import config
import json2
import net.http as nhttp
import time

// Replace any invalid or truncated UTF-8 byte sequence with U+FFFD so JSON
// responses never emit raw invalid UTF-8 bytes from byte-level BPE tokens.

// Validate UTF-8 and write a JSON-escaped quoted string directly into sb in one pass.

const s1_expose_headers = 'X-Request-Id, X-Upstream-Request-Id, X-TypeSafe-Request-Id, X-System-One-Credits, X-Idempotency-Replayed, X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset, Retry-After, X-System-One-Error-Code, X-System-One-Error-Source, X-ESV-Max-Context-Tokens, X-ESV-Reserved-Pages'



pub fn is_sensitive_cors_path(path string) bool {
	return wire.is_sensitive_cors_path(path)
}

pub fn resolve_cors_origin(req nhttp.Request) string {
	return wire.resolve_cors_origin(req)
}

fn apply_cors_for_req(resp nhttp.Response, req nhttp.Request, path string) nhttp.Response {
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

pub fn cors_preflight_resp_for_req(req nhttp.Request, path string) nhttp.Response {
	mut h := nhttp.new_header()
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
	wire.header_set_custom_logged(mut h, 'Access-Control-Expose-Headers', s1_expose_headers)
	return nhttp.new_response(
		status: .no_content
		header: h
		body:   ''
	)
}

// ===== D1-16: Unified ApiError Classifier + 503 Retry-After & Pooled Response Buffers =====

const stream_fallback_capture_max_bytes = infra.stream_fallback_capture_max_bytes

type StreamFallbackCapture = infra.StreamFallbackCapture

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
	p_ms := wire.sanitize_f64(if prompt_ms >= 0.0 { prompt_ms } else { 0.0 })
	d_ms := wire.sanitize_f64(if predicted_ms >= 0.0 { predicted_ms } else { 0.0 })
	p_per_tok := if eval_prompt > 0 && p_ms > 0.0 { p_ms / f64(eval_prompt) } else { 0.0 }
	p_tps := if p_ms > 0.0 { f64(eval_prompt) / (p_ms / 1000.0) } else { 0.0 }
	d_per_tok := if predicted_n > 0 && d_ms > 0.0 { d_ms / f64(predicted_n) } else { 0.0 }
	d_tps := if d_ms > 0.0 { f64(predicted_n) / (d_ms / 1000.0) } else { 0.0 }
	return RequestTimings{
		prompt_n:               prompt_n
		prompt_ms:              p_ms
		prompt_per_token_ms:    wire.sanitize_f64(p_per_tok)
		prompt_per_second:      wire.sanitize_f64(p_tps)
		predicted_n:            predicted_n
		predicted_ms:           d_ms
		predicted_per_token_ms: wire.sanitize_f64(d_per_tok)
		predicted_per_second:   wire.sanitize_f64(d_tps)
		cache_n:                cache_n
		ttft_ms:                wire.sanitize_f64(if ttft_ms >= 0.0 { ttft_ms } else { 0.0 })
		total_ms:               wire.sanitize_f64(if total_ms >= 0.0 { total_ms } else { 0.0 })
	}
}

pub fn (t RequestTimings) to_json() string {
	return '{"prompt_n":${t.prompt_n},"prompt_ms":${t.prompt_ms:.3f},"prompt_per_token_ms":${t.prompt_per_token_ms:.4f},"prompt_per_second":${t.prompt_per_second:.2f},"predicted_n":${t.predicted_n},"predicted_ms":${t.predicted_ms:.3f},"predicted_per_token_ms":${t.predicted_per_token_ms:.4f},"predicted_per_second":${t.predicted_per_second:.2f},"cache_n":${t.cache_n},"ttft_ms":${t.ttft_ms:.3f},"total_ms":${t.total_ms:.3f}}'
}

// ===== D1-07: Chunked prompt_logprobs Helpers =====

pub fn parse_prompt_logprobs_opt(req_map map[string]json2.Any) int {
	return infra.parse_prompt_logprobs_opt(req_map)
}

pub fn extract_chunked_prompt_logprobs(prompt_ids []u32, chunk_size int, eval_chunk fn (chunk_toks []u32, start_pos int) []f32) []infra.TokenLogprob {
	if prompt_ids.len == 0 {
		return []infra.TokenLogprob{}
	}
	cs := if chunk_size > 0 { chunk_size } else { 128 }
	mut out := []infra.TokenLogprob{cap: prompt_ids.len}
	out << infra.TokenLogprob{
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
			lp_val := if i < lps.len { wire.sanitize_f32(lps[i]) } else { f32(0.0) }
			out << infra.TokenLogprob{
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
	return infra.parse_loopcd_overrides(req_map)
}

pub fn parse_return_progress_opt(req_map map[string]json2.Any, hdr_val string) bool {
	return wire.parse_return_progress_opt(req_map, hdr_val)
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
pub fn knob_err_resp(err string) nhttp.Response {
	msg, tagged, v := config.split_violation('${err}')
	if !tagged {
		return wire.err_resp(.bad_request, msg, 'invalid_knob')
	}
	constraint := if v.constraint.len > 0 { v.constraint } else { '{}' }
	return wire.json_resp(.bad_request, '{"error":{"message":${wire.jstr(msg)},"type":"invalid_request_error","code":"invalid_knob","reason":${wire.jstr(v.code)},"param":${wire.jstr(v.param)},"constraint":${constraint}}}')
}

pub fn hex_digit_val(b u8) int {
	return wire.hex_digit_val(b)
}

pub fn url_decode_query_component(s string) string {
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

pub fn parse_query_params(raw_url string) map[string]string {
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

pub fn (mut h Handler) active_api_key() string {
	cfg := h.cfg_store.snapshot()
	if cfg.api_key.len > 0 {
		return cfg.api_key
	}
	return h.opts.api_key
}

fn (mut h Handler) has_valid_api_key(req nhttp.Request) bool {
	expected := h.active_api_key()
	if expected.len == 0 {
		return true
	}
	if xkey := req.header.get_custom('X-API-Key') {
		if security.constant_time_eq(xkey.trim_space(), expected) {
			return true
		}
	}
	if xkey_lo := req.header.get_custom('x-api-key') {
		if security.constant_time_eq(xkey_lo.trim_space(), expected) {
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
	return security.constant_time_eq(auth[7..].trim_space(), expected)
}

pub fn extract_session_cookie(req nhttp.Request) string {
	return wire.extract_session_cookie(req)
}

fn (mut h Handler) has_valid_session_cookie(req nhttp.Request) bool {
	cookie := extract_session_cookie(req)
	if cookie.len == 0 {
		return false
	}
	return h.security_st.cookie_signer.verify_session(cookie, time.now().unix())
}

pub fn (mut h Handler) check_auth(req nhttp.Request, path string) bool {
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
	if req.method == .get && (norm_path == '/admin' || norm_path == '/admin/app.js'
		|| norm_path.starts_with('/admin/assets/')) {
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









