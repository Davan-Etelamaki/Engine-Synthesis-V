// Scope: Pure leaf unit tests for server.wire JSON/UTF-8 codec, float sanitization,
//        HTTP header helpers, CORS policy, path validation, bounded header reader, and options.
// Targets: jstr, write_json_escaped, decode_json_object, sanitize_f32, sanitize_f64,
//          header_get_custom_any, validate_request_path, is_sensitive_cors_path,
//          strip_cors_if_sensitive, resolve_cors_origin_with_allowlist, has_header_token,
//          extract_presented_api_key, extract_session_cookie, with_step_header,
//          parse_return_progress_opt, read_http_header_block_bounded, api_error_classify,
//          parse_choice_alts, parse_structured_outputs_spec.
// Invariants: Zero server/* imports; non-finite JSON literals and path traversal fail closed;
//             invalid UTF-8 replaces with U+FFFD; sensitive paths never retain wildcard CORS.
module wire

import io
import json2
import math
import net.http
import strings
import time

struct WireSliceReader {
	data []u8
mut:
	pos int
}

fn (mut r WireSliceReader) read(mut buf []u8) !int {
	if r.pos >= r.data.len {
		return io.Eof{}
	}
	mut n := r.data.len - r.pos
	if n > buf.len {
		n = buf.len
	}
	for i in 0 .. n {
		buf[i] = r.data[r.pos + i]
	}
	r.pos += n
	return n
}

fn test_wire_jstr_and_write_json_escaped() {
	assert jstr('a"b\\c\nd') == '"a\\"b\\\\c\\nd"'
	bad_utf8 := [u8(0x61), 0xff, 0x62].bytestr()
	fixed := [u8(0x61), 0xef, 0xbf, 0xbd, 0x62].bytestr()
	assert sanitize_utf8('plain') == 'plain'
	assert sanitize_utf8(bad_utf8) == fixed
	assert jstr(bad_utf8) == '"${fixed}"'

	mut sb := strings.new_builder(64)
	ctrl_bs_ff := [u8(0x08), 0x0c].bytestr()
	tail_bytes := [u8(0x01), 0xc3, 0xa9, 0xff].bytestr()
	write_json_escaped(mut sb, 'x' + ctrl_bs_ff + '\t\r\n"\\' + tail_bytes)
	got := sb.str()
	utf8_tail := [u8(0xc3), 0xa9, 0xef, 0xbf, 0xbd].bytestr()
	assert got == '"x\\b\\f\\t\\r\\n\\"\\\\\\u0001' + utf8_tail + '"'
	decoded := json2.decode[string](got) or { panic('escaped string must decode: ${err}') }
	assert decoded.starts_with('x' + ctrl_bs_ff + '\t\r\n"\\' + [u8(0x01)].bytestr())
}

fn test_wire_decode_json_object_and_non_finite_guard() {
	obj := decode_json_object('{"label":"NaN and Infinity","count":3}') or {
		panic('quoted non-finite words must be accepted: ${err}')
	}
	assert (obj['label'] or { json2.Any('') }).str() == 'NaN and Infinity'
	assert (obj['count'] or { json2.Any(0) }).int() == 3

	for bad in ['{"x":NaN}', '{"x":Infinity}', '{"x":-inf}', '[1,2,3]', '{invalid'] {
		if _ := decode_json_object(bad) {
			assert false, 'decode_json_object must reject ${bad}'
		}
	}
}

fn test_wire_sanitize_floats_and_api_errors() {
	assert sanitize_f64(3.25) == 3.25
	assert sanitize_f64(-0.5) == -0.5
	assert sanitize_f64(math.nan()) == 0.0
	assert sanitize_f64(math.inf(1)) == 0.0
	assert sanitize_f64(math.inf(-1)) == 0.0

	assert sanitize_f32(f32(1.5)) == f32(1.5)
	assert sanitize_f32(f32(math.nan())) == f32(0.0)
	assert sanitize_f32(f32(math.inf(1))) == f32(0.0)
	assert sanitize_f32(f32(math.inf(-1))) == f32(0.0)

	r503 := err_resp(.service_unavailable, 'Queue full', 'overloaded')
	assert r503.status_code == 503
	assert header_get_opt(r503.header, .retry_after) == '1'
	assert header_get_opt(r503.header, .content_type) == 'application/json'
	assert r503.body.contains('"type":"overloaded_error"')

	r429 := api_error_classify(.too_many_requests, 'Slow down', 'rate_limit_exceeded').to_http_response()
	assert r429.status_code == 429
	assert header_get_opt(r429.header, .retry_after) == '2'
	assert r429.body.contains('"type":"rate_limit_error"')

	tr := text_resp(.ok, 'text/plain; charset=utf-8', 'ok')
	assert tr.status_code == 200
	assert header_get_opt(tr.header, .content_type) == 'text/plain; charset=utf-8'
	assert tr.body == 'ok'
}

fn test_wire_headers_auth_and_step_header() {
	mut h := http.new_header()
	header_set_custom_logged(mut h, 'X-Second', 'two')
	header_add_custom_logged(mut h, 'X-First', 'one')
	assert header_get_custom_opt(h, 'X-Second') == 'two'
	assert header_get_custom_any(h, ['X-Missing', 'X-First', 'X-Second']) == 'one'
	assert header_get_custom_any(h, ['X-Missing', 'X-Absent']) == ''

	mut req_key := http.Request{
		header: http.new_header()
	}
	header_set_custom_logged(mut req_key.header, 'X-API-Key', '  k_abc  ')
	assert extract_presented_api_key(req_key) == 'k_abc'

	mut req_bearer := http.Request{
		header: http.new_header(key: .authorization, value: 'Bearer tok_123 ')
	}
	assert extract_presented_api_key(req_bearer) == 'tok_123'
	req_bearer.header.set(.authorization, 'Basic dXNlcjpwYXNz')
	assert extract_presented_api_key(req_bearer) == ''

	mut req_cookie := http.Request{
		header: http.new_header(key: .cookie, value: 'theme=dark; esv_session=sig.exp.mac; other=1')
	}
	assert extract_session_cookie(req_cookie) == 'sig.exp.mac'
	req_cookie.header.set(.cookie, 'theme=dark; other=1')
	assert extract_session_cookie(req_cookie) == ''

	base_resp := json_resp(.ok, '{}')
	omitted := with_step_header(base_resp, -1)
	assert header_get_custom_opt(omitted.header, 'x-esv-step-index') == ''
	stamped := with_step_header(base_resp, 42)
	assert header_get_custom_opt(stamped.header, 'x-esv-step-index') == '42'
}

fn test_wire_validate_request_path_and_cors() {
	for good in ['/', '*', '/v1/chat/completions', '/admin/assets/app.js', '/v1/models/qwen%2D3',
		'/v1/files/100%25', '/v1/files/100%25/next', '/%2525'] {
		validate_request_path(good) or { assert false, 'valid path rejected: ${good}: ${err}' }
	}
	for bad in ['', 'v1/chat', '/a/../b', '/a/./b', '/../', '/%2e%2e/', '/%2E%2E/', '/.%2e/',
		'/%2e./', '/%252e%252e/', '/%2f..%2f', '/%5c..%5c', '/%25252e%25252e/', '/a/b/../../c',
		'/a/%2e%2e/b', '/a/%2fb', '/a/%5cb', '/a/%00b', '/a\\b', '/a%2', '/a%zz', '/%25ZZ',
		'/%252', '/%25%25%32%65', '/%25' + '25'.repeat(9) + '2e'] {
		if _ := validate_request_path(bad) {
			assert false, 'invalid/traversal path must be rejected: ${bad}'
		}
	}

	assert is_sensitive_cors_path('/admin')
	assert is_sensitive_cors_path('/admin/knobs')
	assert is_sensitive_cors_path('/v1/cache/clear')
	assert is_sensitive_cors_path('/metrics')
	assert !is_sensitive_cors_path('/v1/chat/completions')
	assert !is_sensitive_cors_path('/health')
	assert !is_sensitive_cors_path('/v1/models')

	mut sens_resp := json_resp(.ok, '{}')
	sens_resp.header.set(.access_control_allow_origin, 'https://example.com')
	stripped := strip_cors_if_sensitive(sens_resp, '/admin/knobs')
	assert header_get_opt(stripped.header, .access_control_allow_origin) == ''
	kept := strip_cors_if_sensitive(sens_resp, '/v1/chat/completions')
	assert header_get_opt(kept.header, .access_control_allow_origin) == 'https://example.com'

	cors_req := http.Request{
		header: http.new_header(key: .origin, value: 'https://app.example')
	}
	assert resolve_cors_origin_with_allowlist(cors_req, '') == ''
	assert resolve_cors_origin_with_allowlist(cors_req, '*') == ''
	assert resolve_cors_origin_with_allowlist(cors_req, 'https://other.example') == ''
	assert resolve_cors_origin_with_allowlist(cors_req, 'https://a.example, https://app.example') == 'https://app.example'
}

fn test_wire_has_header_token_and_return_progress() {
	assert has_header_token('keep-alive, Upgrade', 'upgrade')
	assert has_header_token('close', 'close')
	assert !has_header_token('keep-alive-x', 'keep-alive')
	assert !has_header_token('', 'close')
	assert !has_header_token(', keep-alive', '')
	assert !has_header_token(' , ', '')
	assert !has_header_token('', '')

	m_true := decode_json_object('{"return_progress":true}') or { panic(err) }
	m_false := decode_json_object('{"return_progress":false}') or { panic(err) }
	m_null := decode_json_object('{"return_progress":null}') or { panic(err) }
	assert parse_return_progress_opt(m_true, '')
	assert !parse_return_progress_opt(m_false, '')
	assert parse_return_progress_opt(m_false, 'true')
	assert parse_return_progress_opt(m_null, '1')
	assert parse_return_progress_opt(m_null, 'YES')
	assert !parse_return_progress_opt(m_null, '0')
}

fn test_wire_parse_structured_outputs_spec_strict() {
	g_ok, r_ok := parse_structured_outputs_spec(json2.decode[json2.Any]('{"grammar":"root ::= \\"ok\\""}') or {
		panic(err)
	}) or { panic(err) }
	assert g_ok == 'root ::= "ok"' && r_ok == ''
	c_ok, cr_ok := parse_structured_outputs_spec(json2.decode[json2.Any]('{"choice":["yes","no"]}') or {
		panic(err)
	}) or { panic(err) }
	assert c_ok == 'root ::= "yes" | "no"' && cr_ok == ''
	rg_ok, rr_ok := parse_structured_outputs_spec(json2.decode[json2.Any]('{"regex":"[0-9]+"}') or {
		panic(err)
	}) or { panic(err) }
	assert rg_ok == '' && rr_ok == '[0-9]+'
	j_ok, jr_ok := parse_structured_outputs_spec(json2.decode[json2.Any]('{"json":{"type":"object"}}') or {
		panic(err)
	}) or { panic(err) }
	assert j_ok == '' && jr_ok == ''
	js_ok, jsr_ok := parse_structured_outputs_spec(json2.decode[json2.Any]('{"json":"{\\"\\\\uD83D\\\\uDE00\\":1,\\"x\\":2}"}') or {
		panic(err)
	}) or { panic(err) }
	assert js_ok == '' && jsr_ok == ''
	assert (parse_choice_alts(json2.decode[json2.Any]('["a","b"]') or { panic(err) }, 'guided_choice') or {
		panic(err)
	}) == 'root ::= "a" | "b"'
	for bad_choice in ['[]', '"a"', '[1,"a"]'] {
		if _ := parse_choice_alts(json2.decode[json2.Any](bad_choice) or { panic(err) }, 'guided_choice') {
			assert false, 'expected parse_choice_alts to reject ${bad_choice}'
		}
	}

	deep_schema := '{"a":'.repeat(70) + '1' + '}'.repeat(70)
	for bad in [
		'null',
		'"str"',
		'[]',
		'{}',
		'{"unknown":1}',
		'{"grammar":""}',
		'{"grammar":"  "}',
		'{"grammar":123}',
		'{"choice":[]}',
		'{"choice":"yes"}',
		'{"choice":[1,2]}',
		'{"regex":""}',
		'{"regex":false}',
		'{"json":{}}',
		'{"json":"{}"}',
		'{"json":"bad"}',
		'{"json":[]}',
		'{"json":"{\\"type\\":\\"object\\",\\"type\\":\\"string\\"}"}',
		'{"json":"{\\"\\\\u0074ype\\":\\"object\\",\\"type\\":\\"string\\"}"}',
		'{"json":"{\\"\\\\uD83D\\\\uDE00\\":1,\\"😀\\":2}"}',
		'{"json":"{\\"\\\\uD800\\":1}"}',
		'{"json":"{\\"\\\\uDC00\\":1}"}',
		'{"json":"{\\"\\\\uD83D\\\\u0041\\":1}"}',
		'{"json":${jstr(deep_schema)}}',
		'{"schema":{}}',
		'{"schema":{"type":"object"}}',
		'{"json_schema":""}',
		'{"json_schema":{"type":"object"}}',
		'{"json_object":false}',
		'{"json_object":true}',
		'{"json_object":"true"}',
		'{"grammar":"root ::= \\"a\\"","json_object":false}',
		'{"grammar":"root ::= \\"a\\"","regex":"[0-9]+"}',
		'{"choice":["a"],"json":{"type":"object"}}',
	] {
		val := json2.decode[json2.Any](bad) or { panic('decode failed for ${bad}: ${err}') }
		if _, _ := parse_structured_outputs_spec(val) {
			assert false, 'expected parse_structured_outputs_spec to reject ${bad}'
		}
	}
}

fn test_wire_read_http_header_block_bounded() {
	raw := 'HTTP/1.1 200 OK\r\nHost: localhost\r\nX-Test: ok\r\n\r\nbody'
	mut r := WireSliceReader{
		data: raw.bytes()
	}
	lines := read_http_header_block_bounded(mut r, 1024, 4096, 16, time.sys_mono_now() +
		i64(5 * time.second)) or { panic(err) }
	assert lines == ['HTTP/1.1 200 OK', 'Host: localhost', 'X-Test: ok']
	assert r.data[r.pos..].bytestr() == 'body'

	mut r_long := WireSliceReader{
		data: ('X-Big: ' + strings.repeat(`A`, 128) + '\r\n\r\n').bytes()
	}
	if _ := read_http_header_block_bounded(mut r_long, 64, 4096, 16, 0) {
		assert false, 'oversized line must fail'
	} else {
		assert err.msg().starts_with('header_line_too_long:')
	}

	mut r_blk := WireSliceReader{
		data: 'GET / HTTP/1.1\r\nH1: 1234567890\r\nH2: 1234567890\r\n\r\n'.bytes()
	}
	if _ := read_http_header_block_bounded(mut r_blk, 128, 32, 16, 0) {
		assert false, 'oversized block must fail'
	} else {
		assert err.msg().starts_with('header_block_too_large:')
	}

	mut r_cnt := WireSliceReader{
		data: 'GET / HTTP/1.1\r\nH1: a\r\nH2: b\r\nH3: c\r\n\r\n'.bytes()
	}
	if _ := read_http_header_block_bounded(mut r_cnt, 128, 4096, 2, 0) {
		assert false, 'excess headers must fail'
	} else {
		assert err.msg().starts_with('header_count_exceeded:')
	}

	mut r_cr := WireSliceReader{
		data: 'ETag: "v1"\rX-Injected: bad\r\n\r\n'.bytes()
	}
	if _ := read_http_header_block_bounded(mut r_cr, 128, 4096, 16, 0) {
		assert false, 'embedded CR must fail'
	} else {
		assert err.msg().starts_with('header_invalid_ctl:')
	}

	mut r_utf8 := WireSliceReader{
		data: [u8(`X`), `:`, ` `, 0xff, 0xfe, `\r`, `\n`, `\r`, `\n`]
	}
	if _ := read_http_header_block_bounded(mut r_utf8, 128, 4096, 16, 0) {
		assert false, 'invalid UTF-8 must fail'
	} else {
		assert err.msg().starts_with('header_invalid_utf8:')
	}

	mut r_to := WireSliceReader{
		data: 'GET / HTTP/1.1\r\n\r\n'.bytes()
	}
	if _ := read_http_header_block_bounded(mut r_to, 128, 4096, 16, time.sys_mono_now() - 1) {
		assert false, 'expired deadline must fail'
	} else {
		assert err.msg().starts_with('header_read_timeout:')
	}

	mut r_line := WireSliceReader{
		data: 'GET /health HTTP/1.1\r\nHost: localhost\r\n'.bytes()
	}
	first := read_http_header_line_bounded(mut r_line, 128, 0) or { panic(err) }
	assert first == 'GET /health HTTP/1.1'
	second := read_http_header_line_bounded(mut r_line, 128, 0) or { panic(err) }
	assert second == 'Host: localhost'
	assert resolve_cors_origin(http.Request{
		header: http.new_header(key: .origin, value: 'https://unlisted.example')
	}) == ''
	assert has_non_finite_json_literal('{"x":NaN}')
	assert !has_non_finite_json_literal('{"x":"NaN"}')
}
