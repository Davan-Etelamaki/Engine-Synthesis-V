// Scope: Pinned HTTP/HTTPS target parser, obfuscated IP literal detector, header safety, and pinned TCP fetch.
// Targets: parse_strict_port, has_unsafe_header_or_uri_bytes, is_safe_outbound_header_val, is_obfuscated_ip_literal, parse_pinned_url_target, fetch_url_pinned_ex.
// Invariants: All obfuscated/private targets fail closed, public IPv4/IPv6 targets pin all validated IPs, and response byte caps enforce truncation.
module web_tools

import net
import server.infra

fn parse_pinned_url_target(raw_url string, allowed_nets string) !PinnedUrlTarget {
	mut tmp_dns := PartitionedDnsCache{}
	return parse_pinned_url_target_in(mut tmp_dns, raw_url, allowed_nets)
}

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
	assert (infra.parse_strict_port('1') or { panic(err) }) == 1
	assert (infra.parse_strict_port('80') or { panic(err) }) == 80
	assert (infra.parse_strict_port('443') or { panic(err) }) == 443
	assert (infra.parse_strict_port('9090') or { panic(err) }) == 9090
	assert (infra.parse_strict_port('65535') or { panic(err) }) == 65535
	for bad in ['', '0', '65536', '99999', '123456', '80a', '-1'] {
		if _ := infra.parse_strict_port(bad) {
			assert false, 'port ${bad} must be rejected'
		}
	}

	assert !infra.has_unsafe_header_or_uri_bytes('example.com')
	assert !infra.has_unsafe_header_or_uri_bytes('/path?a=1&b=2')
	assert infra.has_unsafe_header_or_uri_bytes('bad host')
	assert infra.has_unsafe_header_or_uri_bytes('bad\r\nhost')
	assert infra.has_unsafe_header_or_uri_bytes('/bad\x7f')

	assert is_safe_outbound_header_val('"etag-v1"\tmeta')
	assert !is_safe_outbound_header_val('bad\rval')
	assert !is_safe_outbound_header_val('bad\nval')
	assert !is_safe_outbound_header_val('bad\x00val')
	assert !is_safe_outbound_header_val('bad\x1fval')
	assert !is_safe_outbound_header_val('bad\x7fval')
}

fn test_is_obfuscated_ip_literal_boundaries() {
	// Pure integer decimal & hex IPs (must be rejected as obfuscated)
	assert infra.is_obfuscated_ip_literal('2852039166')
	assert infra.is_obfuscated_ip_literal('2852039166.')
	assert infra.is_obfuscated_ip_literal('0xa9fea9fe')
	assert infra.is_obfuscated_ip_literal('0x7f000001')

	// Single-label non-numeric or malformed hex strings must NOT be flagged
	assert !infra.is_obfuscated_ip_literal('')
	assert !infra.is_obfuscated_ip_literal('localhost')
	assert !infra.is_obfuscated_ip_literal('123abc')
	assert !infra.is_obfuscated_ip_literal('0x')
	assert !infra.is_obfuscated_ip_literal('0xzz')

	// Dotted shorthand, octal, and hex octets must be rejected
	assert infra.is_obfuscated_ip_literal('127.1')
	assert infra.is_obfuscated_ip_literal('169.254.43518')
	assert infra.is_obfuscated_ip_literal('0177.0.0.1')
	assert infra.is_obfuscated_ip_literal('0x7f.0.0.1')

	// Degenerate 2-byte '0x' octet (len == 2) and normal hostnames/IPv4/IPv6 must NOT be flagged
	assert !infra.is_obfuscated_ip_literal('0x.0.0.1')
	assert !infra.is_obfuscated_ip_literal('0xzz.0.0.1')
	assert !infra.is_obfuscated_ip_literal('1.1.1.1')
	assert !infra.is_obfuscated_ip_literal('93.184.216.34')
	assert !infra.is_obfuscated_ip_literal('127.0.0.1')
	assert !infra.is_obfuscated_ip_literal('example.com')
	assert !infra.is_obfuscated_ip_literal('a..b')
	assert !infra.is_obfuscated_ip_literal('2606:2800:220:1::')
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

	mut wt_st := new_web_tools_state()
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	res := fetch_url_pinned_ex('http://127.0.0.1:${port}/ok', '127.0.0.0/8', 'esv-test/1.0', 1024,
		'', mut wt_st, mut infra_st) or {
		panic(err)
	}
	assert res.resp.status_code == 200
	assert res.resp.body == 'pinned-ok'
	assert !res.truncated

	trunc := fetch_url_pinned_ex('http://127.0.0.1:${port}/trunc', '127.0.0.0/8', 'esv-test/1.0',
		8, '', mut wt_st, mut infra_st) or { panic(err) }
	assert trunc.resp.status_code == 200
	assert trunc.truncated
	assert trunc.resp.body.len <= 8
}

fn test_http_fetch_cache_key_partitions_allowed_nets_and_policy_generation() {
	k_perm := http_fetch_policy_key('127.0.0.0/8, 203.0.113.0/24')
	k_perm_reordered := http_fetch_policy_key('203.0.113.0/24,127.0.0.0/8')
	k_tight := http_fetch_policy_key('203.0.113.0/24')
	k_perm_again := http_fetch_policy_key('127.0.0.0/8,203.0.113.0/24')
	assert k_perm.len == 64
	assert k_perm == k_perm_reordered
	assert k_perm != k_tight
	assert k_perm == k_perm_again, 'alternating policies must not thrash cache key'

	// Fetch under permissive policy (caches ETag entry), then tighten policy -> must refuse.
	port, mut listener, srv_thread := net_test_start_mock_server(fn (_ string) string {
		body := 'policy-body'
		return 'HTTP/1.1 200 OK\r\nETag: "v1"\r\nContent-Type: text/plain\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	}) or { panic(err) }
	defer {
		listener.close() or {}
		srv_thread.wait()
	}
	mut wt_st := new_web_tools_state()
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	target_url := 'http://127.0.0.1:${port}/pol'
	ok_res := fetch_url_pinned_ex(target_url, '127.0.0.0/8', 'esv-test/1.0', 1024, '', mut wt_st,
		mut infra_st) or {
		panic(err)
	}
	assert ok_res.resp.status_code == 200
	if _ := fetch_url_pinned_ex(target_url, '203.0.113.0/24', 'esv-test/1.0', 1024, '', mut wt_st,
		mut infra_st)
	{
		assert false, 'tightened policy must refuse previously cached loopback URL'
	} else {
		assert err.msg().contains('ssrf_refused:')
	}
}

fn test_url_userinfo_zoneid_port_redirect_and_encoding_guards() {
	for bad_u in [
		'http://user:pass@1.1.1.1/ok',
		'https://alice@example.com/ok',
		'https://example.com\\@evil.com/ok',
		'https://evil.com\\example.com/ok',
		'http://[fe80::1%eth0]/ok',
		'http://[::1%25eth0]/ok',
		'http://1.1.1.1:22/ssh',
		'http://1.1.1.1:6379/redis',
	] {
		if _ := parse_pinned_url_target(bad_u, '127.0.0.0/8,::1/128') {
			assert false, 'parse_pinned_url_target must reject ${bad_u}'
		} else {
			assert err.msg().contains('ssrf_refused:')
		}
		if _, _ := extract_scheme_and_host(bad_u) {
			assert false, 'extract_scheme_and_host must reject ${bad_u}'
		} else {
			assert err.msg().contains('ssrf_refused:')
		}
	}

	// Redirect protocol and authority hardening.
	for bad_next in [
		'ftp://example.com/file',
		'file:///etc/passwd',
		'http://example.com/downgrade',
		'https://user:pass@example.com/x',
		'https://example.com\\@evil.com/x',
		'https://[fe80::1%eth0]/x',
		'https://example.com:6379/x',
	] {
		if _ := validate_outbound_redirect_target('https://example.com/start', bad_next) {
			assert false, 'redirect guard must reject ${bad_next}'
		} else {
			assert err.msg().starts_with('ssrf_refused:')
		}
	}
	validate_outbound_redirect_target('https://example.com/start', 'https://cdn.example.com/next') or {
		panic(err)
	}

	// Header encoding/smuggling validation.
	validate_inbound_http_encoding_headers(['HTTP/1.1 200 OK', 'Content-Encoding: identity', 'Content-Length: 5']) or {
		panic(err)
	}
	validate_inbound_http_encoding_headers(['HTTP/1.1 200 OK', 'Transfer-Encoding: chunked']) or {
		panic(err)
	}
	for bad_hdrs in [
		['HTTP/1.1 200 OK', 'Content-Encoding: gzip'],
		['HTTP/1.1 200 OK', 'Content-Encoding: br'],
		['HTTP/1.1 200 OK', 'Transfer-Encoding: gzip'],
		['HTTP/1.1 200 OK', 'Transfer-Encoding: chunked', 'Transfer-Encoding: identity'],
		['HTTP/1.1 200 OK', 'Transfer-Encoding: chunked', 'Content-Length: 5'],
		['HTTP/1.1 200 OK', 'Content-Length: 5', 'Content-Length: 6'],
	] {
		if _ := validate_inbound_http_encoding_headers(bad_hdrs) {
			assert false, 'encoding guard must reject ${bad_hdrs}'
		}
	}
	// Empty Content-Length must fail closed (never parse as 0).
	if _ := parse_inbound_response_headers_direct(['HTTP/1.1 200 OK', 'Content-Length: ']) {
		assert false, 'empty Content-Length must be rejected'
	}
	if _ := parse_inbound_response_headers_direct(['HTTP/1.1 200 OK', 'Content-Length:']) {
		assert false, 'bare Content-Length must be rejected'
	}

	// Chunked response decoding, truncation cap, and malformed framing rejection.
	port, mut listener, srv_thread := net_test_start_mock_server(fn (req string) string {
		if req.starts_with('GET /chunk-bad ') {
			return 'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nZZ\r\nabc\r\n0\r\n\r\n'
		}
		return 'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n'
	}) or { panic(err) }
	defer {
		listener.close() or {}
		srv_thread.wait()
	}
	mut wt_st := new_web_tools_state()
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	ch_ok := fetch_url_pinned_ex('http://127.0.0.1:${port}/chunk-ok', '127.0.0.0/8', 'esv-test/1.0',
		64, '', mut wt_st, mut infra_st) or { panic(err) }
	assert ch_ok.resp.status_code == 200 && ch_ok.resp.body == 'hello world' && !ch_ok.truncated
	ch_tr := fetch_url_pinned_ex('http://127.0.0.1:${port}/chunk-ok', '127.0.0.0/8', 'esv-test/1.0',
		7, '', mut wt_st, mut infra_st) or { panic(err) }
	assert ch_tr.resp.status_code == 200 && ch_tr.resp.body == 'hello w' && ch_tr.truncated
	if _ := fetch_url_pinned_ex('http://127.0.0.1:${port}/chunk-bad', '127.0.0.0/8', 'esv-test/1.0',
		64, '', mut wt_st, mut infra_st)
	{
		assert false, 'malformed chunk size must fail closed'
	}
}

fn test_w9c2_05_path_normalization_evasion_matrix_and_redirect_hop() {
	evasions := [
		'/../',
		'/%2e%2e/',
		'/%2E%2E/',
		'/.%2e/',
		'/%2e./',
		'/%252e%252e/',
		'/%2f..%2f',
		'/%5c..%5c',
		'/a/b/../../secret',
		'/%25252e%25252e/',
	]
	for p in evasions {
		u := 'https://example.com${p}'
		if _ := parse_pinned_url_target(u, '') {
			assert false, 'parse_pinned_url_target must reject path evasion: ${u}'
		} else {
			assert err.msg().contains('ssrf_refused:')
		}
		if _ := validate_outbound_redirect_target('https://example.com/start', u) {
			assert false, 'redirect guard must reject path evasion: ${u}'
		} else {
			assert err.msg().contains('ssrf_refused:')
		}
	}
	// Multi-hop redirect server delivering /%2e%2e/secret on hop 2 must fail closed.
	port, mut listener, srv_thread := net_test_start_mock_server(fn (req string) string {
		if req.starts_with('GET /hop1 ') {
			return 'HTTP/1.1 302 Found\r\nLocation: /hop2\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
		}
		if req.starts_with('GET /hop2 ') {
			return 'HTTP/1.1 302 Found\r\nLocation: /%252e%252e/secret\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
		}
		return 'HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
	}) or { panic(err) }
	defer {
		listener.close() or {}
		srv_thread.wait()
	}
	mut wt_st := new_web_tools_state()
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	out := execute_web_fetch_with_state('{"url":"http://127.0.0.1:${port}/hop1"}', WebToolsConfig{
		allowed_nets: '127.0.0.0/8'
	}, mut wt_st, mut infra_st)
	assert out.contains('ssrf_refused'), 'expected multi-hop traversal redirect refusal, got: ${out}'

	// RFC 3986 relative dot-segment normalization succeeds only for clean unencoded within-root hops.
	assert resolve_redirect_url_rfc3986('https://example.com/a/b/page', '../next') == 'https://example.com/a/next'
	assert resolve_redirect_url_rfc3986('https://example.com/a/b/page', './next?x=1') == 'https://example.com/a/b/next?x=1'
	assert resolve_redirect_url_rfc3986('https://example.com/a/b/page', '../../dir/') == 'https://example.com/dir/'
	for bad_rel in ['../../../etc/passwd', '/../secret', '../%2e%2e/secret', '/%252e%252e/secret'] {
		resolved := resolve_redirect_url_rfc3986('https://example.com/a/page', bad_rel)
		if _ := validate_outbound_redirect_target('https://example.com/a/page', resolved) {
			assert false, 'expected bad redirect ${bad_rel} -> ${resolved} to fail closed'
		}
	}
}
