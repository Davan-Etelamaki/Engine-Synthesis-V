// Pure leaf wire codec, UTF-8/JSON escaping, ApiError, response, float sanitization,
// and HTTP header helpers with zero server/* imports for cycle-free sharing.
module wire

import json2
import math
import net.http
import strings

// Replace any invalid or truncated UTF-8 byte sequence with U+FFFD so JSON
// responses never emit raw invalid UTF-8 bytes from byte-level BPE tokens.
pub fn sanitize_utf8(s string) string {
	n := s.len
	if n == 0 {
		return s
	}
	mut i := 0
	mut clean := true
	for i < n {
		b0 := s[i]
		if b0 < 0x80 {
			i++
			continue
		}
		if b0 >= 0xc2 && b0 <= 0xdf && i + 1 < n && (s[i + 1] & 0xc0) == 0x80 {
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
				i += 4
				continue
			}
		}
		clean = false
		break
	}
	if clean {
		return s
	}
	mut out := []u8{cap: n + 8}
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

pub fn jstr(s string) string {
	return json2.encode(sanitize_utf8(s))
}

// Validate UTF-8 and write a JSON-escaped quoted string directly into sb in one pass.
pub fn write_json_escaped(mut sb strings.Builder, s string) {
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

pub fn json_resp(status http.Status, body string) http.Response {
	h := http.new_header(key: .content_type, value: 'application/json')
	return http.new_response(
		status: status
		header: h
		body:   body
	)
}

pub fn text_resp(status http.Status, content_type string, body string) http.Response {
	h := http.new_header(key: .content_type, value: content_type)
	return http.new_response(
		status: status
		header: h
		body:   body
	)
}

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
		.unauthorized { etype = 'authentication_error' }
		.forbidden { etype = 'permission_error' }
		.not_found { etype = 'not_found_error' }
		.too_many_requests {
			etype = 'rate_limit_error'
			retry_s = 2
		}
		.service_unavailable {
			etype = 'overloaded_error'
			retry_s = 1
		}
		.internal_server_error, .bad_gateway, .gateway_timeout { etype = 'server_error' }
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

pub fn err_resp(status http.Status, msg string, code string) http.Response {
	return api_error_classify(status, msg, code).to_http_response()
}

fn is_json_ident_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
}

pub fn has_non_finite_json_literal(raw string) bool {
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
pub fn sanitize_f64(v f64) f64 {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return 0.0
	}
	return v
}

@[inline]
pub fn sanitize_f32(v f32) f32 {
	if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
		return f32(0.0)
	}
	return v
}

pub fn header_get_opt(h http.Header, key http.CommonHeader) string {
	if val := h.get(key) {
		return val
	}
	return ''
}

pub fn header_get_custom_opt(h http.Header, name string) string {
	if val := h.get_custom(name) {
		return val
	}
	return ''
}

pub fn header_get_custom_any(h http.Header, names []string) string {
	for name in names {
		if val := h.get_custom(name) {
			return val
		}
	}
	return ''
}

pub fn header_set_custom_logged(mut h http.Header, name string, val string) {
	h.set_custom(name, val) or {
		eprintln('[server] warning: header set_custom(${name}) failed: ${err}')
	}
}

pub fn header_add_custom_logged(mut h http.Header, name string, val string) {
	h.add_custom(name, val) or {
		eprintln('[server] warning: header add_custom(${name}) failed: ${err}')
	}
}
