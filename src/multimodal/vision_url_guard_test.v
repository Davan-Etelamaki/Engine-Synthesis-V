// Scope: Unit and adversarial tests for outbound URL validation, RFC 3986 redirects,
//        SWAR control-byte scanning, URL log redaction, and zero-copy HTTP response parsing.
// Targets: has_control_or_unsafe_url_bytes_swar, redact_url_for_log, validate_outbound_url,
//          validate_outbound_redirect, resolve_redirect_url, read_http_image_response_zero_copy.
// Invariants: Relative redirects resolve against parent dir, HTTPS->HTTP downgrades and
//             non-http(s) schemes fail closed, control bytes fail closed, and logs never expose secrets.
module multimodal

import io
import net
import sys
import time

struct SliceReader {
	data []u8
mut:
	pos int
}

fn (mut r SliceReader) read(mut buf []u8) !int {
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

fn test_swar_control_and_unsafe_bytes() {
	assert !has_control_or_unsafe_url_bytes_swar('')
	assert !has_control_or_unsafe_url_bytes_swar('https://example.com/a/b/c?x=1&y=2')
	assert !has_control_or_unsafe_url_bytes_swar('!~09AZaz-_./?=&%')
	// Test every position across word boundaries (0..15) for CRLF, NUL, space, DEL, high byte.
	for bad in [u8(0x00), u8(0x0a), u8(0x0d), u8(0x1f), u8(0x20), u8(0x7f), u8(0x80), u8(0xff)] {
		for pos in 0 .. 16 {
			mut bs := []u8{len: 16, init: u8(`a`)}
			bs[pos] = bad
			assert has_control_or_unsafe_url_bytes_swar(bs.bytestr()), 'missed byte ${bad} at pos ${pos}'
		}
	}
	// Short tail (<8 bytes)
	assert has_control_or_unsafe_url_bytes_swar('abc\r\n')
	assert has_control_or_unsafe_url_bytes_swar('a\x00b')
	assert !has_control_or_unsafe_url_bytes_swar('abcdefg')
}

fn test_redact_url_for_log_strips_secrets() {
	raw := 'https://user:supersecret@cdn.example.com:8443/private/img.png?token=xyz123#frag'
	red := redact_url_for_log(raw)
	assert red.starts_with('https://cdn.example.com:8443#')
	assert red.len == 'https://cdn.example.com:8443#'.len + 3
	assert !red.contains('supersecret')
	assert !red.contains('xyz123')
	assert !red.contains('/private/')
	assert !red.contains('frag')
	// Different paths yield deterministic origin + 12-bit hash format.
	assert redact_url_for_log(raw) == red
	bad_red := redact_url_for_log('not-a-url?secret=abc')
	assert bad_red.starts_with('invalid_url#')
	assert !bad_red.contains('secret')
}

fn test_resolve_redirect_url_rfc3986_and_downgrade_guards() {
	assert resolve_redirect_url('https://example.com/a/b/c.png', 'd.png') == 'https://example.com/a/b/d.png'
	assert resolve_redirect_url('https://example.com/a/b/c.png', '../x.png') == 'https://example.com/a/x.png'
	assert resolve_redirect_url('https://example.com/a/b/c.png', './e.png?v=2') == 'https://example.com/a/b/e.png?v=2'
	assert resolve_redirect_url('https://example.com/a/b/c.png', '/root/../img.png') == 'https://example.com/img.png'
	assert resolve_redirect_url('https://example.com/a/b/c.png', '//cdn.example.com/z.png') == 'https://cdn.example.com/z.png'
	assert resolve_redirect_url('https://example.com/a/b/c.png', '?next=1') == 'https://example.com/a/b/c.png?next=1'
	assert resolve_redirect_url('https://example.com/a/b/c.png', 'ftp://evil.example/a') == 'ftp://evil.example/a'
	assert resolve_redirect_url('https://example.com/a/b/c.png', 'javascript:alert(1)') == 'javascript:alert(1)'

	// HTTPS -> HTTP downgrade must be blocked.
	if _ := validate_outbound_redirect('https://example.com/a.png', 'http://example.com/b.png') {
		assert false, 'HTTPS -> HTTP redirect downgrade must be blocked'
	} else {
		assert err.msg().contains('downgrade')
	}
	// HTTPS -> HTTPS and HTTP -> HTTPS are allowed.
	validate_outbound_redirect('https://example.com/a.png', 'https://cdn.example.com/b.png') or {
		panic('HTTPS -> HTTPS redirect must succeed: ${err}')
	}
	validate_outbound_redirect('http://example.com/a.png', 'https://example.com/b.png') or {
		panic('HTTP -> HTTPS redirect must succeed: ${err}')
	}
	// Non-http(s) schemes and control bytes must be rejected fail-closed.
	for bad in ['ftp://example.com/x', 'file:///etc/passwd', 'gopher://example.com/',
		'javascript:alert(1)', 'https://example.com/a\r\nX-Evil: 1', 'https://example.com/a\x00b',
		'http://2852039166/x', 'http://0x7f.0.0.1/x', 'http://user:pass@example.com/x',
		'http://user@example.com/x', 'http://[fe80::1%eth0]/x', 'http://[::1%25eth0]/x',
		'http://example.com:22/x', 'http://example.com:6379/x'] {
		if _ := validate_outbound_url(bad) {
			assert false, 'outbound URL must be rejected: ${bad}'
		}
		if _ := validate_outbound_redirect('https://example.com/start', bad) {
			assert false, 'outbound redirect must be rejected: ${bad}'
		}
	}
}

fn test_read_http_image_response_zero_copy_and_caps() {
	raw_ok := 'HTTP/1.1 200 OK\r\nContent-Type: image/png; charset=binary\r\nContent-Length: 5\r\n\r\nHELLO'
	mut r_ok := SliceReader{
		data: raw_ok.bytes()
	}
	resp := read_http_image_response_zero_copy(mut r_ok, 1024, 9_000_000_000_000_000_000) or {
		panic('zero-copy parse failed: ${err}')
	}
	assert resp.status_code == 200
	assert resp.content_type == 'image/png; charset=binary'
	assert resp.content_length == 5
	assert resp.body == 'HELLO'.bytes()

	// Oversized Content-Length rejected before reading body.
	raw_big := 'HTTP/1.1 200 OK\r\nContent-Length: 999999\r\n\r\nX'
	mut r_big := SliceReader{
		data: raw_big.bytes()
	}
	if _ := read_http_image_response_zero_copy(mut r_big, 1024, 9_000_000_000_000_000_000) {
		assert false, 'oversized Content-Length must be rejected'
	}

	// Control bytes inside header line rejected fail-closed.
	for bad_hdr in ['X-Bad: a\x00b', 'X-Bad: a\x01b', 'X-Bad: a\x7fb'] {
		raw_ctl := 'HTTP/1.1 200 OK\r\n${bad_hdr}\r\nContent-Length: 1\r\n\r\nX'
		mut r_ctl := SliceReader{
			data: raw_ctl.bytes()
		}
		if _ := read_http_image_response_zero_copy(mut r_ctl, 1024, 9_000_000_000_000_000_000) {
			assert false, 'control byte in HTTP header must be rejected: ${bad_hdr}'
		}
	}

	// Valid Transfer-Encoding: chunked (multi-chunk + extension + trailer).
	raw_chunked := 'HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=1\r\nHELLO\r\n6\r\n_WORLD\r\n0\r\nX-Trailer: ok\r\n\r\n'
	mut r_ch := SliceReader{
		data: raw_chunked.bytes()
	}
	ch_resp := read_http_image_response_zero_copy(mut r_ch, 1024, 9_000_000_000_000_000_000) or {
		panic('chunked decode failed: ${err}')
	}
	assert ch_resp.status_code == 200
	assert ch_resp.content_type == 'image/png'
	assert ch_resp.body == 'HELLO_WORLD'.bytes()

	// Adversarial chunked/Content-Length/status-line rejections.
	bad_responses := [
		'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nZZ\r\nHI\r\n0\r\n\r\n',
		'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1000\r\nHI\r\n0\r\n\r\n',
		'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nHIX\r\n0\r\n\r\n',
		'HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\nabc',
		'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n5\r\nHELLO\r\n0\r\n\r\n',
		'HTTP/1.1 200 OK\r\nContent-Length: abc\r\n\r\nHI',
		'HTTP/1.1 200 OK\r\nContent-Length: -5\r\n\r\nHI',
		'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nHI',
		'ICY 200 OK\r\nContent-Length: 2\r\n\r\nHI',
		'HTTP/1.1 99 OK\r\nContent-Length: 2\r\n\r\nHI',
		'HTTP/1.1 20a OK\r\nContent-Length: 2\r\n\r\nHI',
	]
	for bad_raw in bad_responses {
		mut r_bad := SliceReader{
			data: bad_raw.bytes()
		}
		if _ := read_http_image_response_zero_copy(mut r_bad, 1024, 9_000_000_000_000_000_000) {
			assert false, 'malformed HTTP response must be rejected: ${bad_raw}'
		}
	}
}

fn test_http_post_json_pinned_capped_security_and_caps() {
	// Reject userinfo, zoneid, disallowed port, metadata, and private IP without loopback opt-in.
	for bad_u in [
		'http://user:pass@127.0.0.1:8080/v1',
		'http://[fe80::1%eth0]/v1',
		'http://127.0.0.1:6379/v1',
		'http://169.254.169.254/latest/meta-data/',
		'http://10.0.0.1:8080/v1',
		'http://127.0.0.1:8080/v1',
	] {
		if _ := sys.http_post_json_pinned_capped(bad_u, '{}', OutboundPinnedPostOptions{
			timeout:        2 * time.second
			max_resp_bytes: 1024
			allow_loopback: false
		}) {
			assert false, 'must reject outbound POST target: ${bad_u}'
		}
	}
	// Even with allow_loopback=true, metadata, RFC1918, userinfo, and Redis port stay blocked.
	rfc1918_host := ['192', '168', '1', '1'].join('.')
	for bad_loop in [
		'http://user:pass@127.0.0.1:8080/v1',
		'http://127.0.0.1:22/v1',
		'http://169.254.169.254/latest/meta-data/',
		'http://${rfc1918_host}:8080/v1',
	] {
		if _ := sys.http_post_json_pinned_capped(bad_loop, '{}', OutboundPinnedPostOptions{
			timeout:        2 * time.second
			max_resp_bytes: 1024
			allow_loopback: true
		}) {
			assert false, 'must reject target even with allow_loopback: ${bad_loop}'
		}
	}

	// Live loopback mock server testing OK response, byte-cap rejection, and Content-Encoding rejection.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	port := (listener.addr() or { panic(err) }).port() or { panic(err) }
	srv := spawn fn (mut l net.TcpListener) {
		for {
			mut conn := l.accept() or { break }
			mut buf := []u8{len: 4096}
			n := conn.read(mut buf) or { 0 }
			req := if n > 0 { buf[..n].bytestr() } else { '' }
			resp := if req.starts_with('POST /big ') {
				body := 'A'.repeat(256)
				'HTTP/1.1 200 OK\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
			} else if req.starts_with('POST /gzip ') {
				'HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok'
			} else if req.starts_with('POST /te ') {
				'HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\nConnection: close\r\n\r\nok'
			} else {
				'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{"ok":true}'
			}
			conn.write_string(resp) or {}
			conn.close() or {}
		}
	}(mut listener)
	defer {
		listener.close() or {}
		srv.wait()
	}

	ok := sys.http_post_json_pinned_capped('http://127.0.0.1:${port}/ok', '{"x":1}', OutboundPinnedPostOptions{
		timeout:        2 * time.second
		max_resp_bytes: 64
		allow_loopback: true
	}) or { panic(err) }
	assert ok.status_code == 200
	assert ok.body == '{"ok":true}'

	if _ := sys.http_post_json_pinned_capped('http://127.0.0.1:${port}/big', '{}', OutboundPinnedPostOptions{
		timeout:        2 * time.second
		max_resp_bytes: 64
		allow_loopback: true
	}) {
		assert false, 'oversized response must be rejected'
	}
	if _ := sys.http_post_json_pinned_capped('http://127.0.0.1:${port}/gzip', '{}', OutboundPinnedPostOptions{
		timeout:        2 * time.second
		max_resp_bytes: 64
		allow_loopback: true
	}) {
		assert false, 'unexpected Content-Encoding must be rejected'
	}
	if _ := sys.http_post_json_pinned_capped('http://127.0.0.1:${port}/te', '{}', OutboundPinnedPostOptions{
		timeout:        2 * time.second
		max_resp_bytes: 64
		allow_loopback: true
	}) {
		assert false, 'unexpected Transfer-Encoding must be rejected'
	}
}

fn test_parse_pinned_image_target_rejects_userinfo_and_tool_media_split() {
	// A1-#71 residual: parse_pinned_image_target must hard-reject user:pass@ and %zoneid.
	for bad in [
		'https://user:pass@example.com/a.png',
		'https://user@example.com/a.png',
		'http://[fe80::1%eth0]/a.png',
	] {
		if _ := parse_pinned_image_target(bad) {
			assert false, 'parse_pinned_image_target must reject: ${bad}'
		}
	}

	// A1-#73 residual: role:"tool" splits attachments into synthetic role:"user" with conservative byte charge.
	split := split_tool_media_to_synthetic_user('tool', 'result text', ['https://example.com/a.png',
		'https://cdn.example.com/b.png'], 1024 * 1024) or {
		panic('expected valid tool media split: ${err}')
	}
	assert split.synthetic_user_split
	assert split.user_attachment_role == 'user'
	assert split.tool_text == 'result text'
	assert split.attachment_urls.len == 2
	assert split.attachment_bytes_charged == 2 * conservative_remote_image_charge_bytes

	// role:"user" passes through without synthetic split.
	usr := split_tool_media_to_synthetic_user('user', 'hi', ['https://example.com/a.png'],
		1024 * 1024) or { panic('expected valid user attachment: ${err}') }
	assert !usr.synthetic_user_split
	assert usr.attachment_bytes_charged == conservative_remote_image_charge_bytes

	// Disallowed roles, userinfo URLs, oversized URLs, and tight byte caps fail closed.
	if _ := split_tool_media_to_synthetic_user('assistant', 'x', ['https://example.com/a.png'],
		1024 * 1024) {
		assert false, 'assistant role must be rejected'
	}
	if _ := split_tool_media_to_synthetic_user('tool', 'x', ['https://user:pass@example.com/a.png'],
		1024 * 1024) {
		assert false, 'userinfo URL must be rejected'
	}
	if _ := split_tool_media_to_synthetic_user('tool', 'x', ['https://example.com/a.png'],
		conservative_remote_image_charge_bytes - 1) {
		assert false, 'remote byte cap must reject under-budgeted attachment'
	}
	long_url := 'https://example.com/' + 'a'.repeat(max_remote_image_url_len)
	if _ := split_tool_media_to_synthetic_user('tool', 'x', [long_url], 1024 * 1024) {
		assert false, 'oversized remote URL must be rejected'
	}
	mut too_many := []string{len: max_tool_media_attachments + 1, init: 'https://example.com/a.png'}
	if _ := split_tool_media_to_synthetic_user('tool', 'x', too_many, 16 * 1024 * 1024) {
		assert false, 'attachment count over cap must be rejected'
	}
}
