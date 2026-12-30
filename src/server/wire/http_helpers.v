// Pure leaf HTTP request/response wire helpers (auth extraction, CORS policy,
// path validation, bounded header reading, step header, progress opt) with zero server/* imports.
module wire

import encoding.utf8
import io
import json2
import net.http
import os
import time

pub const http_max_header_line_bytes = 16 * 1024
pub const http_max_header_block_bytes = 64 * 1024
pub const http_max_header_count = 128

pub fn hex_digit_val(b u8) int {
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

pub fn extract_presented_api_key(req http.Request) string {
	if xkey := req.header.get_custom('X-API-Key') {
		t := xkey.trim_space()
		if t.len > 0 {
			return t
		}
	}
	if xkey_lo := req.header.get_custom('x-api-key') {
		t := xkey_lo.trim_space()
		if t.len > 0 {
			return t
		}
	}
	if auth := req.header.get(.authorization) {
		if auth.len > 7 && auth[..7].to_lower() == 'bearer ' {
			return auth[7..].trim_space()
		}
	}
	return ''
}

pub fn extract_session_cookie(req http.Request) string {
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

pub fn has_header_token(hdr_val string, target_lower string) bool {
	if hdr_val.len == 0 || target_lower.len == 0 {
		return false
	}
	for part in hdr_val.split(',') {
		if part.trim_space().to_lower() == target_lower {
			return true
		}
	}
	return false
}

pub fn is_sensitive_cors_path(path string) bool {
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

pub fn resolve_cors_origin_with_allowlist(req http.Request, allow_raw string) string {
	allow := allow_raw.trim_space()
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

pub fn resolve_cors_origin(req http.Request) string {
	// Skip env lookup entirely when no Origin header is present.
	if header_get_opt(req.header, .origin).trim_space().len == 0 {
		return ''
	}
	return resolve_cors_origin_with_allowlist(req, os.getenv('ESV_CORS_ORIGIN'))
}

pub fn strip_cors_if_sensitive(resp http.Response, path string) http.Response {
	if !is_sensitive_cors_path(path) {
		return resp
	}
	mut r := resp
	r.header.delete(.access_control_allow_origin)
	return r
}

fn validate_wire_header_line(raw []u8) !string {
	mut line := raw.clone()
	if line.len > 0 && line[line.len - 1] == `\r` {
		line.delete_last()
	}
	for b in line {
		if b == `\r` || b == 0 || (b < 0x20 && b != `\t`) || b == 0x7f {
			return error('header_invalid_ctl: disallowed control byte in HTTP header line')
		}
	}
	if line.len == 0 {
		return ''
	}
	if !utf8.validate(line.data, line.len) {
		return error('header_invalid_utf8: non-UTF-8 bytes in HTTP header line')
	}
	return line.bytestr()
}

// read_http_header_line_bounded reads a single CRLF/LF-terminated HTTP header
// line byte-by-byte without over-reading body bytes, enforcing line-length,
// UTF-8, control-byte, and monotonic deadline bounds.
pub fn read_http_header_line_bounded(mut r io.Reader, max_line_bytes int, deadline_ns i64) !string {
	line_cap := if max_line_bytes > 0 { max_line_bytes } else { http_max_header_line_bytes }
	mut one := []u8{len: 1}
	mut line := []u8{cap: 128}
	for {
		if deadline_ns > 0 && time.sys_mono_now() >= deadline_ns {
			return error('header_read_timeout: request header read deadline exceeded')
		}
		n := r.read(mut one) or {
			if err is io.Eof {
				if line.len == 0 {
					return error('header_read_eof: unexpected EOF before header line')
				}
				break
			}
			emsg := err.msg().to_lower()
			if emsg.contains('eof') || emsg.contains('closed') {
				if line.len == 0 {
					return error('header_read_eof: connection closed before header line')
				}
				break
			}
			return error('header_read_io: ${err.msg()}')
		}
		if n <= 0 {
			if line.len == 0 {
				return error('header_read_eof: zero bytes before header line')
			}
			break
		}
		b := one[0]
		if b == `\n` {
			break
		}
		if line.len >= line_cap {
			return error('header_line_too_long: header line exceeded ${line_cap} byte cap')
		}
		line << b
	}
	return validate_wire_header_line(line)
}

// read_http_header_block_bounded streams HTTP start-line and headers byte-by-byte
// until the blank terminator line without over-reading body bytes, enforcing line,
// total-block, header-count, UTF-8, control-byte, and monotonic deadline bounds.
pub fn read_http_header_block_bounded(mut r io.Reader, max_line_bytes int, max_total_bytes int, max_headers int, deadline_ns i64) ![]string {
	line_cap := if max_line_bytes > 0 { max_line_bytes } else { http_max_header_line_bytes }
	total_cap := if max_total_bytes > 0 { max_total_bytes } else { http_max_header_block_bytes }
	count_cap := if max_headers > 0 { max_headers } else { http_max_header_count }
	mut lines := []string{cap: 16}
	mut total_bytes := 0
	for {
		validated := read_http_header_line_bounded(mut r, line_cap, deadline_ns)!
		total_bytes += validated.len + 2
		if total_bytes > total_cap {
			return error('header_block_too_large: HTTP header block exceeded ${total_cap} byte cap')
		}
		if validated.len == 0 {
			break
		}
		if lines.len > count_cap {
			return error('header_count_exceeded: HTTP header count exceeded ${count_cap}')
		}
		lines << validated
	}
	return lines
}

fn decode_percent_once_for_path(s string) !(string, bool) {
	mut out := []u8{cap: s.len}
	mut changed := false
	mut i := 0
	for i < s.len {
		ch := s[i]
		if ch == 0 || ch == `\\` {
			return error('invalid character in request path')
		}
		if ch == `%` {
			// Literal trailing '%' (e.g. from decoding '/v1/files/100%25') is valid;
			// malformed '%2' or '%ZZ' sequences fail closed.
			if i + 1 >= s.len || s[i + 1] == `/` || s[i + 1] == `?` || s[i + 1] == `#` {
				out << ch
				i++
				continue
			}
			if i + 2 >= s.len {
				return error('malformed percent-encoding in request path')
			}
			hi := hex_digit_val(s[i + 1])
			lo := hex_digit_val(s[i + 2])
			if hi < 0 || lo < 0 {
				return error('malformed percent-encoding in request path')
			}
			b := u8((hi << 4) | lo)
			if b == 0 {
				return error('null byte in request path')
			}
			if b == `/` || b == `\\` {
				return error('encoded path separator in request path')
			}
			out << b
			changed = true
			i += 3
			continue
		}
		out << ch
		i++
	}
	return out.bytestr(), changed
}

pub fn validate_request_path(raw_path string) ! {
	if raw_path.len == 0 {
		return error('empty request path')
	}
	if raw_path == '*' {
		return
	}
	if raw_path[0] != `/` {
		return error('request path must start with /')
	}
	mut decoded := []u8{cap: raw_path.len}
	mut i := 0
	for i < raw_path.len {
		ch := raw_path[i]
		if ch == 0 || ch == `\\` {
			return error('invalid character in request path')
		}
		if ch == `%` {
			if i + 2 >= raw_path.len {
				return error('malformed percent-encoding in request path')
			}
			hi := hex_digit_val(raw_path[i + 1])
			lo := hex_digit_val(raw_path[i + 2])
			if hi < 0 || lo < 0 {
				return error('malformed percent-encoding in request path')
			}
			b := u8((hi << 4) | lo)
			if b == 0 {
				return error('null byte in request path')
			}
			if b == `/` || b == `\\` {
				return error('encoded path separator in request path')
			}
			decoded << b
			i += 3
			continue
		}
		decoded << ch
		i++
	}
	mut cur := decoded.bytestr()
	for round := 0; round < 8; round++ {
		for seg in cur.split('/') {
			if seg == '.' || seg == '..' {
				return error('path traversal segment not allowed in request path')
			}
		}
		next, changed := decode_percent_once_for_path(cur)!
		if !changed {
			return
		}
		cur = next
	}
	return error('excessive nested percent-encoding in request path')
}

struct SchemaFrame {
mut:
	is_obj     bool
	expect_key bool
	keys       map[string]bool
}

fn parse_hex4_u32(raw string, pos int) !u32 {
	if pos + 4 > raw.len {
		return error('structured_outputs.json has invalid unicode escape')
	}
	mut cp := u32(0)
	for k := 0; k < 4; k++ {
		d := hex_digit_val(raw[pos + k])
		if d < 0 {
			return error('structured_outputs.json has invalid unicode escape')
		}
		cp = (cp << 4) | u32(d)
	}
	return cp
}

fn scan_schema_json_string(raw string, start int) !(string, int) {
	mut sb := []u8{cap: 32}
	mut i := start + 1
	for i < raw.len {
		c := raw[i]
		if c == `"` {
			return sb.bytestr(), i + 1
		}
		if c == `\\` {
			if i + 1 >= raw.len {
				return error('structured_outputs.json has unterminated escape')
			}
			esc := raw[i + 1]
			i += 2
			match esc {
				`"`, `\\`, `/` { sb << esc }
				`b` { sb << 0x08 }
				`f` { sb << 0x0c }
				`n` { sb << `\n` }
				`r` { sb << `\r` }
				`t` { sb << `\t` }
				`u` {
					mut cp := parse_hex4_u32(raw, i)!
					i += 4
					if cp >= 0xDC00 && cp <= 0xDFFF {
						return error('structured_outputs.json has lone low surrogate')
					}
					if cp >= 0xD800 && cp <= 0xDBFF {
						if i + 6 > raw.len || raw[i] != `\\` || raw[i + 1] != `u` {
							return error('structured_outputs.json has unpaired high surrogate')
						}
						lo := parse_hex4_u32(raw, i + 2)!
						if lo < 0xDC00 || lo > 0xDFFF {
							return error('structured_outputs.json has invalid low surrogate')
						}
						i += 6
						cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
					}
					sb << rune(cp).bytes()
				}
				else { return error('structured_outputs.json has invalid escape') }
			}
			continue
		}
		if c < 0x20 {
			return error('structured_outputs.json has control char in string')
		}
		sb << c
		i++
	}
	return error('structured_outputs.json has unterminated string')
}

fn preflight_json_schema_str(raw string, max_depth int) ! {
	mut stack := []SchemaFrame{cap: 16}
	mut i := 0
	for i < raw.len {
		c := raw[i]
		if c == ` ` || c == `\t` || c == `\r` || c == `\n` {
			i++
			continue
		}
		if c == `{` || c == `[` {
			if stack.len >= max_depth {
				return error('structured_outputs.json exceeds max depth ${max_depth}')
			}
			if stack.len > 0 && stack[stack.len - 1].is_obj && stack[stack.len - 1].expect_key {
				return error('structured_outputs.json expected string object key')
			}
			stack << SchemaFrame{
				is_obj:     c == `{`
				expect_key: c == `{`
				keys:       map[string]bool{}
			}
			i++
			continue
		}
		if c == `}` || c == `]` {
			if stack.len == 0 || (c == `}`) != stack[stack.len - 1].is_obj {
				return error('structured_outputs.json has mismatched brackets')
			}
			stack.delete_last()
			if stack.len > 0 && stack[stack.len - 1].is_obj {
				stack[stack.len - 1].expect_key = false
			}
			i++
			continue
		}
		if c == `,` {
			if stack.len > 0 && stack[stack.len - 1].is_obj {
				stack[stack.len - 1].expect_key = true
			}
			i++
			continue
		}
		if c == `:` {
			if stack.len > 0 && stack[stack.len - 1].is_obj {
				stack[stack.len - 1].expect_key = false
			}
			i++
			continue
		}
		if c == `"` {
			s, next_i := scan_schema_json_string(raw, i)!
			if stack.len > 0 && stack[stack.len - 1].is_obj && stack[stack.len - 1].expect_key {
				if s in stack[stack.len - 1].keys {
					return error('structured_outputs.json contains duplicate key')
				}
				stack[stack.len - 1].keys[s] = true
			}
			i = next_i
			continue
		}
		i++
	}
	if stack.len != 0 {
		return error('structured_outputs.json has unterminated container')
	}
}

fn validate_non_empty_schema_any(val json2.Any, field string) ! {
	if val is map[string]json2.Any {
		if val.len == 0 {
			return error('structured_outputs.${field} must not be empty')
		}
		return
	}
	if val is string {
		trimmed := val.trim_space()
		if trimmed.len == 0 {
			return error('structured_outputs.${field} must not be empty')
		}
		preflight_json_schema_str(trimmed, 64)!
		dec := json2.decode[json2.Any](trimmed) or {
			return error('structured_outputs.${field} must be valid JSON')
		}
		if dec !is map[string]json2.Any || dec.as_map().len == 0 {
			return error('structured_outputs.${field} must be a non-empty JSON object')
		}
		return
	}
	return error('structured_outputs.${field} must be an object or JSON string')
}

// parse_choice_alts validates a guided_choice / structured_outputs.choice array
// and returns the corresponding GBNF root alternation.
pub fn parse_choice_alts(arr_any json2.Any, field string) !string {
	if arr_any !is []json2.Any {
		return error('${field} must be an array')
	}
	if arr_any.len == 0 {
		return error('${field} must not be empty')
	}
	mut alts := []string{cap: arr_any.len}
	for item in arr_any {
		if item !is string {
			return error('${field} entries must be strings')
		}
		alts << jstr(item)
	}
	return 'root ::= ${alts.join(' | ')}'
}

// parse_structured_outputs_spec validates `structured_outputs` strictly and
// returns `(direct_gbnf, regex_pattern)` or an error on degenerate/wrong-typed,
// conflicting multi-key, or unsupported fields.
pub fn parse_structured_outputs_spec(so json2.Any) !(string, string) {
	if so !is map[string]json2.Any {
		return error('structured_outputs must be an object')
	}
	sm := so.as_map()
	if sm.len == 0 {
		return error('structured_outputs must not be empty')
	}
	for unsupported in ['schema', 'json_schema', 'json_object'] {
		if unsupported in sm {
			return error('structured_outputs.${unsupported} is not supported; use grammar, choice, regex, or json')
		}
	}
	mut grammar_out := ''
	mut choice_out := ''
	mut regex_out := ''
	mut active_count := 0
	if sg := sm['grammar'] {
		if sg !is string {
			return error('structured_outputs.grammar must be a string')
		}
		s := sg.trim_space()
		if s.len == 0 {
			return error('structured_outputs.grammar must not be empty')
		}
		grammar_out = s
		active_count++
	}
	if sc := sm['choice'] {
		choice_out = parse_choice_alts(sc, 'structured_outputs.choice')!
		active_count++
	}
	if sr := sm['regex'] {
		if sr !is string {
			return error('structured_outputs.regex must be a string')
		}
		s := sr.trim_space()
		if s.len == 0 {
			return error('structured_outputs.regex must not be empty')
		}
		regex_out = s
		active_count++
	}
	if sj := sm['json'] {
		validate_non_empty_schema_any(sj, 'json')!
		active_count++
	}
	if active_count == 0 {
		return error('structured_outputs must specify a valid constraint')
	}
	if active_count > 1 {
		return error('structured_outputs accepts only one constraint key')
	}
	if grammar_out.len > 0 {
		return grammar_out, ''
	}
	if choice_out.len > 0 {
		return choice_out, ''
	}
	if regex_out.len > 0 {
		return '', regex_out
	}
	return '', ''
}

// with_step_header attaches x-esv-step-index: the last step boundary this
// response's output came from. Omitted when esv_step < 0 so no fabricated index
// is emitted when the owner-loop seam is off.
pub fn with_step_header(resp http.Response, esv_step int) http.Response {
	if esv_step < 0 {
		return resp
	}
	mut r := resp
	header_set_custom_logged(mut r.header, 'x-esv-step-index', esv_step.str())
	return r
}

pub fn parse_return_progress_opt(req_map map[string]json2.Any, hdr_val string) bool {
	if rp := req_map['return_progress'] {
		if !(rp is json2.Null) && rp.bool() {
			return true
		}
	}
	hv := hdr_val.trim_space().to_lower()
	return hv == '1' || hv == 'true' || hv == 'yes'
}
