// Scope: Pinned HTTP/HTTPS target parser, obfuscated IP literal detector, header safety, and pinned TCP fetch.
// Targets: parse_strict_port, has_unsafe_header_or_uri_bytes, is_safe_outbound_header_val, is_obfuscated_ip_literal, parse_pinned_url_target, fetch_url_pinned_ex.
// Invariants: All obfuscated/private targets fail closed, public IPv4/IPv6 targets pin all validated IPs, and response byte caps enforce truncation.
module server

import net

fn net_test_start_mock_server(handler fn (string) string) !(u16, &net.TcpListener, thread) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	addr := listener.addr()!
	port := addr.port()!
	t := spawn fn (mut l net.TcpListener, h fn (string) string) {
		for {
			mut conn := l.accept() or { break }
			mut buf := []u8{len: 4096}
			n := conn.read(mut buf) or { 0 }
			req := if n > 0 { buf[..n].bytestr() } else { '' }
			resp := h(req)
			conn.write_string(resp) or {}
			conn.close() or {}
		}
	}(mut listener, handler)
	return port, listener, t
}

fn test_parse_strict_port_and_header_safety() {
	assert (parse_strict_port('1') or { panic(err) }) == 1
	assert (parse_strict_port('80') or { panic(err) }) == 80
	assert (parse_strict_port('443') or { panic(err) }) == 443
	assert (parse_strict_port('9090') or { panic(err) }) == 9090
	assert (parse_strict_port('65535') or { panic(err) }) == 65535
	for bad in ['', '0', '65536', '99999', '123456', '80a', '-1'] {
		if _ := parse_strict_port(bad) {
			assert false, 'port ${bad} must be rejected'
		}
	}

	assert !has_unsafe_header_or_uri_bytes('example.com')
	assert !has_unsafe_header_or_uri_bytes('/path?a=1&b=2')
	assert has_unsafe_header_or_uri_bytes('bad host')
	assert has_unsafe_header_or_uri_bytes('bad\r\nhost')
	assert has_unsafe_header_or_uri_bytes('/bad\x7f')

	assert is_safe_outbound_header_val('"etag-v1"\tmeta')
	assert !is_safe_outbound_header_val('bad\rval')
	assert !is_safe_outbound_header_val('bad\nval')
	assert !is_safe_outbound_header_val('bad\x00val')
	assert !is_safe_outbound_header_val('bad\x1fval')
	assert !is_safe_outbound_header_val('bad\x7fval')
}

fn test_is_obfuscated_ip_literal_boundaries() {
	// Pure integer decimal & hex IPs (must be rejected as obfuscated)
	assert is_obfuscated_ip_literal('2852039166')
	assert is_obfuscated_ip_literal('2852039166.')
	assert is_obfuscated_ip_literal('0xa9fea9fe')
	assert is_obfuscated_ip_literal('0x7f000001')

	// Single-label non-numeric or malformed hex strings must NOT be flagged
	assert !is_obfuscated_ip_literal('')
	assert !is_obfuscated_ip_literal('localhost')
	assert !is_obfuscated_ip_literal('123abc')
	assert !is_obfuscated_ip_literal('0x')
	assert !is_obfuscated_ip_literal('0xzz')

	// Dotted shorthand, octal, and hex octets must be rejected
	assert is_obfuscated_ip_literal('127.1')
	assert is_obfuscated_ip_literal('169.254.43518')
	assert is_obfuscated_ip_literal('0177.0.0.1')
	assert is_obfuscated_ip_literal('0x7f.0.0.1')

	// Degenerate 2-byte '0x' octet (len == 2) and normal hostnames/IPv4/IPv6 must NOT be flagged
	assert !is_obfuscated_ip_literal('0x.0.0.1')
	assert !is_obfuscated_ip_literal('0xzz.0.0.1')
	assert !is_obfuscated_ip_literal('1.1.1.1')
	assert !is_obfuscated_ip_literal('93.184.216.34')
	assert !is_obfuscated_ip_literal('127.0.0.1')
	assert !is_obfuscated_ip_literal('example.com')
	assert !is_obfuscated_ip_literal('a..b')
	assert !is_obfuscated_ip_literal('2606:2800:220:1::')
}

fn test_parse_pinned_url_target_public_v4_v6_and_ssrf_guards() {
	t4 := parse_pinned_url_target('https://1.1.1.1/docs?q=1#sec', '') or { panic(err) }
	assert t4.scheme == 'https'
	assert t4.host == '1.1.1.1'
	assert t4.port == 443
	assert t4.host_header == '1.1.1.1'
	assert t4.request_uri == '/docs?q=1'
	assert t4.pinned_ip == '1.1.1.1'
	assert !t4.is_v6
	assert t4.pinned_ips.len == 1 && t4.pinned_ips[0].ip == '1.1.1.1'

	t6 := parse_pinned_url_target('https://[2606:2800:220:1::]:8443?x=1', '') or { panic(err) }
	assert t6.scheme == 'https'
	assert t6.port == 8443
	assert t6.host_header == '[2606:2800:220:1::]:8443'
	assert t6.request_uri == '/?x=1'
	assert t6.is_v6
	assert t6.pinned_ips.len == 1 && t6.pinned_ips[0].is_v6

	// IPv6 literal without explicit port (exercises after.len == 0 boundary)
	t6_def := parse_pinned_url_target('https://[2606:2800:220:1::]/', '') or { panic(err) }
	assert t6_def.port == 443
	assert t6_def.host_header == '[2606:2800:220:1::]'
	assert t6_def.is_v6

	// Obfuscated IP literals and unpermitted loopback must fail closed
	for bad_u in ['http://2852039166/', 'http://0x7f.0.0.1/', 'http://127.0.0.1/',
		'http://1.1.1.1/bad path'] {
		if _ := parse_pinned_url_target(bad_u, '') {
			assert false, 'URL ${bad_u} must be rejected'
		}
	}

	// Explicit allowlist permits loopback and pins it
	t_loop := parse_pinned_url_target('http://127.0.0.1:8080/health', '127.0.0.0/8') or {
		panic(err)
	}
	assert t_loop.pinned_ip == '127.0.0.1'
	assert t_loop.port == 8080
	assert t_loop.host_header == '127.0.0.1:8080'
}

fn test_fetch_url_pinned_ex_loopback_and_truncation() {
	port, mut listener, srv_thread := net_test_start_mock_server(fn (req string) string {
		if req.starts_with('GET /trunc ') {
			body := '0123456789ABCDEF'
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		body := 'pinned-ok'
		return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	}) or { panic(err) }
	defer {
		listener.close() or {}
		srv_thread.wait()
	}

	res := fetch_url_pinned_ex('http://127.0.0.1:${port}/ok', '127.0.0.0/8', 'esv-test/1.0', 1024) or {
		panic(err)
	}
	assert res.resp.status_code == 200
	assert res.resp.body == 'pinned-ok'
	assert !res.truncated

	trunc := fetch_url_pinned_ex('http://127.0.0.1:${port}/trunc', '127.0.0.0/8', 'esv-test/1.0',
		8) or { panic(err) }
	assert trunc.resp.status_code == 200
	assert trunc.truncated
	assert trunc.resp.body.len <= 8
}
