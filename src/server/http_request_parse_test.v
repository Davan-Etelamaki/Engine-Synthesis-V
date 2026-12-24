// Scope: Bounded streaming HTTP header reader and localhost Origin-header CSRF enforcement.
// Targets: read_http_header_line_bounded, read_http_header_block_bounded, validate_localhost_origin_csrf.
// Invariants: Oversized header lines/blocks, invalid UTF-8, timeouts, and cross-origin localhost requests fail closed.
module server

import io
import net.http
import strings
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

fn test_read_http_header_block_bounded_valid_and_caps() {
	raw := 'HTTP/1.1 200 OK\r\nHost: localhost\r\nX-Test: ok\r\n\r\nbody'
	mut r := SliceReader{
		data: raw.bytes()
	}
	lines := read_http_header_block_bounded(mut r, 1024, 4096, 16, time.sys_mono_now() +
		i64(5 * time.second)) or { panic(err) }
	assert lines.len == 3
	assert lines[0] == 'HTTP/1.1 200 OK'
	assert lines[1] == 'Host: localhost'
	assert lines[2] == 'X-Test: ok'

	// Per-line cap exceeded -> header_line_too_long
	long_line := 'X-Big: ' + strings.repeat(`A`, 128) + '\r\n\r\n'
	mut r_long := SliceReader{
		data: long_line.bytes()
	}
	if _ := read_http_header_line_bounded(mut r_long, 64, 0) {
		assert false, 'oversized header line must fail'
	} else {
		assert err.msg().starts_with('header_line_too_long:')
	}

	// Total block cap exceeded -> header_block_too_large
	mut r_blk := SliceReader{
		data: 'GET / HTTP/1.1\r\nH1: 1234567890\r\nH2: 1234567890\r\n\r\n'.bytes()
	}
	if _ := read_http_header_block_bounded(mut r_blk, 128, 32, 16, 0) {
		assert false, 'oversized header block must fail'
	} else {
		assert err.msg().starts_with('header_block_too_large:')
	}

	// Header count cap exceeded -> header_count_exceeded
	mut r_cnt := SliceReader{
		data: 'GET / HTTP/1.1\r\nH1: a\r\nH2: b\r\nH3: c\r\n\r\n'.bytes()
	}
	if _ := read_http_header_block_bounded(mut r_cnt, 128, 4096, 2, 0) {
		assert false, 'excess header count must fail'
	} else {
		assert err.msg().starts_with('header_count_exceeded:')
	}

	// Invalid UTF-8 bytes -> header_invalid_utf8
	mut r_utf8 := SliceReader{
		data: [u8(`X`), `:`, ` `, 0xff, 0xfe, `\r`, `\n`]
	}
	if _ := read_http_header_line_bounded(mut r_utf8, 128, 0) {
		assert false, 'invalid UTF-8 header must fail'
	} else {
		assert err.msg().starts_with('header_invalid_utf8:')
	}

	// Finding 3: bare embedded CR or NUL inside header line -> header_invalid_ctl
	mut r_cr := SliceReader{
		data: 'ETag: "v1"\rX-Injected: bad\r\n'.bytes()
	}
	if _ := read_http_header_line_bounded(mut r_cr, 128, 0) {
		assert false, 'embedded bare CR must fail'
	} else {
		assert err.msg().starts_with('header_invalid_ctl:')
	}
	mut r_nul := SliceReader{
		data: [u8(`X`), `:`, ` `, 0x00, `a`, `\r`, `\n`]
	}
	if _ := read_http_header_line_bounded(mut r_nul, 128, 0) {
		assert false, 'embedded NUL must fail'
	} else {
		assert err.msg().starts_with('header_invalid_ctl:')
	}

	// Expired deadline -> header_read_timeout
	mut r_to := SliceReader{
		data: 'GET / HTTP/1.1\r\n\r\n'.bytes()
	}
	if _ := read_http_header_line_bounded(mut r_to, 128, time.sys_mono_now() - 1) {
		assert false, 'expired deadline must fail'
	} else {
		assert err.msg().starts_with('header_read_timeout:')
	}
}

fn test_validate_localhost_origin_csrf() {
	// No Origin header (CLI/SDK) -> allowed
	req_no_origin := http.Request{
		method: .post
		header: http.new_header()
	}
	validate_localhost_origin_csrf(req_no_origin, true) or { panic(err) }

	// Loopback Origins -> allowed (including trailing dot and IPv6)
	for good in ['http://localhost:8080', 'https://localhost.', 'http://127.0.0.1:8889',
		'http://[::1]:8889'] {
		mut hdr := http.new_header()
		hdr.set_custom('Origin', good) or {}
		validate_localhost_origin_csrf(http.Request{
			method: .post
			header: hdr
		}, true) or { panic('expected allow for ${good}: ${err}') }
	}

	// Cross-origin, null, subdomain spoof, userinfo '@', IPv6 trailing junk, and malformed Origins -> blocked
	for bad in ['null', 'https://evil.example', 'http://127.0.0.1.evil.example',
		'http://localhost:80@evil.com', 'http://[::1]@evil.com', 'http://[::1]evil.com',
		'http://localhost:notaport', 'ftp://localhost', 'not-a-url'] {
		mut hdr := http.new_header()
		hdr.set_custom('Origin', bad) or {}
		if _ := validate_localhost_origin_csrf(http.Request{
			method: .post
			header: hdr
		}, true) {
			assert false, 'expected CSRF block for Origin=${bad}'
		} else {
			assert err.msg().starts_with('csrf_origin_blocked:')
		}
	}

	// Cross-site Sec-Fetch-Site on mutating POST -> blocked
	mut sfs_hdr := http.new_header()
	sfs_hdr.set_custom('Sec-Fetch-Site', 'cross-site') or {}
	if _ := validate_localhost_origin_csrf(http.Request{
		method: .post
		header: sfs_hdr
	}, true) {
		assert false, 'cross-site POST must be blocked'
	} else {
		assert err.msg().starts_with('csrf_origin_blocked:')
	}

	// Non-loopback binding allows external Origin
	mut ext_hdr := http.new_header()
	ext_hdr.set_custom('Origin', 'https://app.example') or {}
	validate_localhost_origin_csrf(http.Request{
		method: .post
		header: ext_hdr
	}, false) or { panic(err) }
}
