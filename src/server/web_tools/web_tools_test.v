// Scope: Built-in web search, URL fetch SSRF protection, block detection, datetime, and tool injection.
// Targets: query deduplication, SSRF guards, redirect/truncation caps, and wire-shape schema injection.
// Invariants: invalid queries and private/blocked targets fail closed without false-positive bypasses.
module web_tools

import config
import contracts
import json2
import net
import os
import server.infra
import strings
import time

fn start_mock_http_server(handler fn (string) string) !(u16, thread) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	addr := listener.addr()!
	port := addr.port()!
	t := spawn fn (mut l net.TcpListener, h fn (string) string) {
		for {
			mut conn := l.accept() or { break }
			mut buf := []u8{len: 8192}
			n := conn.read(mut buf) or { 0 }
			req := if n > 0 { buf[..n].bytestr() } else { '' }
			resp := h(req)
			conn.write_string(resp) or {}
			conn.close() or {}
		}
	}(mut listener, handler)
	return port, t
}

fn parse_req_path(req string) string {
	lines := req.split('\r\n')
	if lines.len == 0 {
		return '/'
	}
	parts := lines[0].split(' ')
	if parts.len >= 2 {
		return parts[1]
	}
	return '/'
}

fn test_execute_web_search_invalid_queries() {
	mut cache := WebSearchCache{}
	cfg := WebToolsConfig{
		searxng_url: 'http://127.0.0.1:1'
	}
	for payload in ['{}', '{"query": ""}', '{"query": "   "}', '{"queries": [null, "  "]}', 'not-json'] {
		out := execute_web_search(payload, cfg, mut cache)
		obj := json2.decode[json2.Any](out) or { panic(err) }.as_map()
		assert obj['success'] or { json2.Any(true) }.bool() == false
		assert obj['error_code'] or { json2.Any('') }.str() == 'invalid_request'
	}
}

fn test_execute_web_search_multi_query_dedup_partial_fail_and_cache() {
	port, _ := start_mock_http_server(fn (req string) string {
		path := parse_req_path(req)
		if path.contains('q=boom') {
			return 'HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nfail'
		}
		if path.contains('q=alpha') {
			long_snip := strings.repeat(`a`, 600)
			body := '{"results":[{"title":"A1","url":"https://a.example/1","content":"${long_snip}"},{"title":"Dup","url":"https://dup.example/","content":"from alpha"},{"title":"NoUrl","url":"","content":"drop me"}]}'
			return 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		body := '{"results":[{"title":"Dup2","url":"https://dup.example/","content":"from beta"},{"title":"B1","url":"https://b.example/1","content":"beta snippet"}]}'
		return 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	}) or { panic(err) }

	cfg := WebToolsConfig{
		searxng_url:  'http://127.0.0.1:${port}'
		allowed_nets: '127.0.0.0/8'
	}
	mut cache := WebSearchCache{}

	// Multi-query with partial failure + dedup + snippet cap + empty URL drop
	out := execute_web_search('{"queries": [null, "  ", "boom", "alpha", "beta", "gamma", "delta"]}',
		cfg, mut cache)
	obj := json2.decode[json2.Any](out) or { panic(err) }.as_map()
	assert obj['success'] or { json2.Any(false) }.bool() == true
	assert obj['query'] or { json2.Any('') }.str() == 'boom'
	results := obj['results'] or { json2.Any([]json2.Any{}) }.as_array()
	assert results.len == 3
	first := results[0].as_map()
	assert first['url'] or { json2.Any('') }.str() == 'https://a.example/1'
	assert first['snippet'] or { json2.Any('') }.str().len == 500

	// Cache hit returns identical payload even if we point to dead port? Key includes searxng_url,
	// so same cfg hits cache directly.
	out2 := execute_web_search('{"queries": ["boom", "alpha", "beta", "gamma"]}', cfg, mut
		cache)
	assert out2 == out

	// Operator-configured loopback SearXNG must succeed even when web_fetch allowed_nets is empty.
	default_nets_cfg := WebToolsConfig{
		searxng_url:  'http://127.0.0.1:${port}'
		allowed_nets: ''
	}
	mut default_cache := WebSearchCache{}
	loop_ok := execute_web_search('{"query":"alpha"}', default_nets_cfg, mut default_cache)
	loop_obj := json2.decode[json2.Any](loop_ok) or { panic(err) }.as_map()
	assert loop_obj['success'] or { json2.Any(false) }.bool() == true

	// Cloud metadata endpoints remain unconditionally refused even for searxng_url.
	meta_cfg := WebToolsConfig{
		searxng_url:  'http://169.254.169.254'
		allowed_nets: ''
	}
	meta_out := execute_web_search('{"query":"alpha"}', meta_cfg, mut default_cache)
	meta_obj := json2.decode[json2.Any](meta_out) or { panic(err) }.as_map()
	assert meta_obj['success'] or { json2.Any(true) }.bool() == false
	assert meta_obj['error'] or { json2.Any('') }.str().contains('ssrf_refused:')

	// All-queries failure returns search_failed
	fail_out := execute_web_search('{"queries": ["boom", "boom"]}', cfg, mut cache)
	fail_obj := json2.decode[json2.Any](fail_out) or { panic(err) }.as_map()
	assert fail_obj['success'] or { json2.Any(true) }.bool() == false
	assert fail_obj['error_code'] or { json2.Any('') }.str() == 'search_failed'
}

fn test_validate_fetch_url_ssrf_guard() {
	// Invalid schemes
	if _ := validate_fetch_url('file:///etc/passwd', '') {
		assert false, 'file scheme must be rejected'
	}
	if _ := validate_fetch_url('ftp://example.com/', '') {
		assert false, 'ftp scheme must be rejected'
	}
	if _ := validate_fetch_url('http:///nohost', '') {
		assert false, 'empty host must be rejected'
	}

	// Unconditional denies (even when present in allowed_nets)
	meta_ip := ['100', '100', '100', '200'].join('.')
	cgnat_ip := ['100', '64', '0', '1'].join('.')
	rfc1918_a := ['10', '0', '0', '5'].join('.')
	rfc1918_b := ['172', '18', '0', '2'].join('.')
	unconditional := [
		'http://169.254.169.254/latest/meta-data/',
		'http://${meta_ip}/latest/meta-data/',
		'http://[::ffff:${meta_ip}]/latest/meta-data/',
		'http://[fd00:ec2::254]/latest/meta-data/',
		'http://0.0.0.0/',
		'http://[::]/',
		'http://[fe80::1]/',
		'http://224.0.0.1/',
	]
	for u in unconditional {
		if _ := validate_fetch_url(u, '169.254.0.0/16,${meta_ip}/32,fd00:ec2::254/128') {
			assert false, 'must unconditionally refuse ${u}'
		} else {
			assert err.msg().starts_with('ssrf_refused:')
		}
	}

	// Public IPv4 & IPv6 literals must be accepted with empty allowed_nets.
	for pub_url in [
		'https://1.1.1.1/',
		'https://8.8.8.8/',
		'https://93.184.216.34/',
		'https://172.15.0.1/',
		'https://172.32.0.1/',
		'https://192.167.1.1/',
		'https://[2606:2800:220:1::]/',
		'https://[2606:4700:4700::1111]/',
	] {
		_ := validate_fetch_url(pub_url, '') or {
			assert false, 'public address ${pub_url} must be allowed: ${err}'
			''
		}
	}

	// Non-global private/CGNAT/ULA/IPv4-mapped-private refused by default
	rfc1918_c := ['192', '168', '1', '1'].join('.')
	for u in ['http://${rfc1918_a}/', 'http://${rfc1918_b}:8080/', 'http://172.16.0.1/',
		'http://172.31.255.254/', 'http://${rfc1918_c}/', 'http://${cgnat_ip}/', 'http://[fc00::1]/',
		'http://[::ffff:127.0.0.1]/', 'http://[::ffff:10.0.0.1]/', 'http://[::ffff:169.254.169.254]/'] {
		if _ := validate_fetch_url(u, '') {
			assert false, 'must refuse non-global ${u}'
		} else {
			assert err.msg().starts_with('ssrf_refused:')
		}
	}

	// Explicit allowlist permits matching RFC1918 CIDR
	host := validate_fetch_url('http://10.99.0.42:8080/health', '10.99.0.0/24') or {
		assert false, 'allowed_nets should permit 10.99.0.42: ${err}'
		''
	}
	assert host == '10.99.0.42'

	// Loopback denied by default unless explicitly opted in via allowed_nets
	for u in ['http://localhost:8080/', 'http://127.0.0.1:8080/', 'http://[::1]:8080/'] {
		if _ := validate_fetch_url(u, '') {
			assert false, 'loopback ${u} must be denied by default'
		} else {
			assert err.msg().starts_with('ssrf_refused:')
		}
	}
	_ := validate_fetch_url('http://127.0.0.1:8080/', '127.0.0.0/8') or {
		assert false, 'loopback should be allowed when opted in via allowed_nets: ${err}'
		''
	}
	_ := validate_fetch_url('http://[::1]:8080/', '::1/128') or {
		assert false, 'IPv6 loopback should be allowed when opted in via allowed_nets: ${err}'
		''
	}

	// Unresolvable host -> ssrf_refused
	if _ := validate_fetch_url('http://nonexistent.invalid.test.local/', '') {
		assert false, 'unresolvable host must fail'
	} else {
		assert err.msg().starts_with('ssrf_refused:')
	}
}

fn test_detect_fetch_block_priority_and_false_positives() {
	// 1. cf-mitigated header wins
	b1, r1, _ := detect_fetch_block(200, {
		'CF-Mitigated': 'challenge'
	}, '<html><body>' + strings.repeat(`x`, 2000) + '</body></html>', strings.repeat(`x`, 2000))
	assert b1 && r1 == 'cloudflare_challenge'

	// 2. Decisive <title>
	b2, r2, _ := detect_fetch_block(200, map[string]string{}, '<html><head><title>Just a moment...</title></head><body>ok</body></html>',
		'ok')
	assert b2 && r2 == 'challenge_page'

	// 3. HTTP 401/403/429
	b401, r401, _ := detect_fetch_block(401, map[string]string{}, '', '')
	assert b401 && r401 == 'http_401_auth_required'
	b403, r403, _ := detect_fetch_block(403, map[string]string{}, '', '')
	assert b403 && r403 == 'http_403_forbidden'
	b429, r429, _ := detect_fetch_block(429, map[string]string{}, '', '')
	assert b429 && r429 == 'http_429_rate_limited'

	// 4. Structural marker + thin visible text -> blocked
	b4, r4, _ := detect_fetch_block(200, map[string]string{}, '<script src="/cdn-cgi/challenge-platform/h/b"></script>',
		'Checking your browser')
	assert b4 && r4 == 'challenge_shell'

	// 5. Structural marker + real article (>= 600 chars) + HTTP 200 -> NOT blocked
	long_article := strings.repeat(`a`, 700)
	b5, _, _ := detect_fetch_block(200, map[string]string{}, '<script src="https://challenges.cloudflare.com/turnstile"></script><p>${long_article}</p>',
		long_article)
	assert !b5

	// 6. Structural marker + >= 600 chars + HTTP 503 -> blocked
	b6, r6, _ := detect_fetch_block(503, map[string]string{}, '<div class="cf-turnstile"></div>',
		long_article)
	assert b6 && r6 == 'challenge_shell'
}

fn test_execute_web_fetch_html_redirect_block_truncation_and_obscura() {
	port, _ := start_mock_http_server(fn (req string) string {
		path := parse_req_path(req)
		if path == '/bounce-ssrf' {
			return 'HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest/meta-data/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
		}
		if path == '/blocked' {
			body := '<html><head><title>Just a moment...</title></head><body>Wait</body></html>'
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		if path == '/spa' {
			body := '<html><body><div id="root"></div><script>window.boot();</script></body></html>'
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		if path == '/exact8000' {
			body := strings.repeat(`E`, 8000)
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		if path == '/long' {
			body := strings.repeat(`Z`, 9000)
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		filler := strings.repeat(`x`, 220)
		body := '<html><head><style>body{color:red}</style></head><body><script>evil()</script><noscript>nojs</noscript><svg><path/></svg><h1>Hello &amp; &#39;World&#x21;</h1><p>Clean   text ${filler}</p></body></html>'
		return 'HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	}) or { panic(err) }

	default_cfg := WebToolsConfig{}
	cfg := WebToolsConfig{
		allowed_nets: '127.0.0.0/8'
	}

	// Empty URL
	empty_out := execute_web_fetch('{}', cfg)
	assert json2.decode[json2.Any](empty_out) or { panic(err) }.as_map()['error_code'] or { json2.Any('') }.str() == 'invalid_request'

	// Default-DENY loopback SSRF when allowed_nets is empty
	loop_deny := execute_web_fetch('{"url":"http://127.0.0.1:${port}/ok"}', default_cfg)
	assert json2.decode[json2.Any](loop_deny) or { panic(err) }.as_map()['error_code'] or { json2.Any('') }.str() == 'ssrf_refused'

	// Direct SSRF
	ssrf_out := execute_web_fetch('{"url":"http://169.254.169.254/latest/meta-data/"}', cfg)
	assert json2.decode[json2.Any](ssrf_out) or { panic(err) }.as_map()['error_code'] or { json2.Any('') }.str() == 'ssrf_refused'

	// 302 redirect to metadata -> ssrf_refused
	redir_out := execute_web_fetch('{"url":"http://127.0.0.1:${port}/bounce-ssrf"}', cfg)
	assert json2.decode[json2.Any](redir_out) or { panic(err) }.as_map()['error_code'] or { json2.Any('') }.str() == 'ssrf_refused'

	// Clean HTML-to-Markdown extraction
	ok_out := execute_web_fetch('{"url":"http://127.0.0.1:${port}/ok"}', cfg)
	ok_obj := json2.decode[json2.Any](ok_out) or { panic(err) }.as_map()
	assert ok_obj['success'] or { json2.Any(false) }.bool() == true
	content := ok_obj['content'] or { json2.Any('') }.str()
	assert content.contains("# Hello & 'World!")
	assert content.contains('Clean text ')
	assert !content.contains('evil()')
	assert !content.contains('nojs')
	assert !content.contains('color:red')

	// Blocked page
	blk_out := execute_web_fetch('{"url":"http://127.0.0.1:${port}/blocked"}', cfg)
	blk_obj := json2.decode[json2.Any](blk_out) or { panic(err) }.as_map()
	assert blk_obj['error_code'] or { json2.Any('') }.str() == 'blocked'
	assert blk_obj['block_reason'] or { json2.Any('') }.str() == 'challenge_page'

	// Exact 8000-char boundary must NOT be marked truncated (kills > -> >= mutant).
	exact_out := execute_web_fetch('{"url":"http://127.0.0.1:${port}/exact8000"}', cfg)
	exact_obj := json2.decode[json2.Any](exact_out) or { panic(err) }.as_map()
	assert (exact_obj['success'] or { json2.Any(false) }).bool() == true
	exact_content := (exact_obj['content'] or { json2.Any('') }).str()
	assert exact_content.len == 8000 && !exact_content.contains('[content truncated]')

	// Truncation at 8000 chars
	long_out := execute_web_fetch('{"url":"http://127.0.0.1:${port}/long"}', cfg)
	long_content := json2.decode[json2.Any](long_out) or { panic(err) }.as_map()['content'] or {
		json2.Any('')
	}.str()
	assert long_content.ends_with('\n\n[content truncated]')
	assert long_content.len == 8000 + '\n\n[content truncated]'.len

	// SPA without obscura -> empty_response
	spa_no_bin := execute_web_fetch('{"url":"http://127.0.0.1:${port}/spa"}', WebToolsConfig{
		allowed_nets: '127.0.0.0/8'
		obscura_bin:  '/nonexistent/obscura'
	})
	assert json2.decode[json2.Any](spa_no_bin) or { panic(err) }.as_map()['error_code'] or { json2.Any('') }.str() == 'empty_response'

	// SPA with fake obscura script -> sandboxed env verified + rendered markdown returned
	tmp_script := os.join_path(os.temp_dir(), 'fake-obscura-${os.getpid()}-${time.now().unix_nano()}.sh')
	os.write_file(tmp_script, '#!/bin/sh\nif [ -n "\$TEST_SECRET_LEAK" ]; then exit 99; fi\nif [ "\$HOME" = "/tmp" ]; then exit 98; fi\nprintf "rendered-markdown-content-%0230d\n" 0\n') or {
		panic(err)
	}
	os.chmod(tmp_script, 0o755) or { panic(err) }
	defer {
		os.rm(tmp_script) or {}
	}
	os.setenv('TEST_SECRET_LEAK', 'do-not-leak', true)
	defer {
		os.unsetenv('TEST_SECRET_LEAK')
	}
	// Disabled by default unless ESV_ENABLE_OBSCURA=1 is explicitly set.
	os.unsetenv('ESV_ENABLE_OBSCURA')
	spa_disabled := execute_web_fetch('{"url":"http://127.0.0.1:${port}/spa"}', WebToolsConfig{
		allowed_nets: '127.0.0.0/8'
		obscura_bin:  tmp_script
	})
	assert json2.decode[json2.Any](spa_disabled) or { panic(err) }.as_map()['error_code'] or {
		json2.Any('')
	}.str() == 'empty_response'

	os.setenv('ESV_ENABLE_OBSCURA', '1', true)
	defer {
		os.unsetenv('ESV_ENABLE_OBSCURA')
	}
	// Direct SSRF check inside render_with_obscura when allowed_nets excludes loopback.
	assert render_with_obscura('http://127.0.0.1:${port}/spa', WebToolsConfig{
		allowed_nets: '10.0.0.0/8'
		obscura_bin:  tmp_script
	}) == none

	spa_ok := execute_web_fetch('{"url":"http://127.0.0.1:${port}/spa"}', WebToolsConfig{
		allowed_nets:   '127.0.0.0/8'
		obscura_bin:    tmp_script
		enable_obscura: true
	})
	spa_obj := json2.decode[json2.Any](spa_ok) or { panic(err) }.as_map()
	assert spa_obj['success'] or { json2.Any(false) }.bool() == true
	assert spa_obj['content'] or { json2.Any('') }.str().contains('rendered-markdown-content')
}

fn test_execute_get_current_datetime() {
	out := execute_get_current_datetime()
	obj := json2.decode[json2.Any](out) or { panic(err) }.as_map()
	assert obj['success'] or { json2.Any(false) }.bool() == true
	assert obj['utc'] or { json2.Any('') }.str().ends_with('+00:00')
	assert obj['local'] or { json2.Any('') }.str().len >= 19
	assert obj['timezone'] or { json2.Any('') }.str().len > 0
	assert obj['day_of_week'] or { json2.Any('') }.str() in ['Monday', 'Tuesday', 'Wednesday',
		'Thursday', 'Friday', 'Saturday', 'Sunday']
	assert obj['unix_timestamp'] or { json2.Any(0) }.i64() > 1_700_000_000
}

fn test_inject_web_and_datetime_tools_all_wire_shapes() {
	// 1. Chat shape: strips dead native types, injects all 3
	mut chat_tools := [
		json2.decode[json2.Any]('{"type":"web_search_preview"}') or { panic(err) },
		json2.decode[json2.Any]('{"type":"web_search_2025_08_26"}') or { panic(err) },
		json2.decode[json2.Any]('{"type":"url_context"}') or { panic(err) },
		json2.decode[json2.Any]('{"type":"function","function":{"name":"litellm_web_search"}}') or {
			panic(err)
		},
		json2.decode[json2.Any]('{"type":"function","function":{"name":"search_notes"}}') or {
			panic(err)
		},
	]
	inject_web_and_datetime_tools(mut chat_tools, 'chat')
	assert chat_tools.len == 4
	mut names := []string{}
	for t in chat_tools {
		m := t.as_map()
		assert m['type'] or { json2.Any('') }.str() == 'function'
		fn_m := m['function'] or { json2.Any(map[string]json2.Any{}) }.as_map()
		names << fn_m['name'] or { json2.Any('') }.str()
	}
	assert 'search_notes' in names
	assert 'web_search' in names
	assert 'web_fetch' in names
	assert 'get_current_datetime' in names

	// 2. Responses shape (flat)
	mut resp_tools := []json2.Any{}
	inject_web_and_datetime_tools(mut resp_tools, 'responses')
	assert resp_tools.len == 3
	for t in resp_tools {
		m := t.as_map()
		assert m['type'] or { json2.Any('') }.str() == 'function'
		assert 'name' in m && 'parameters' in m && 'function' !in m
	}

	// 3. Anthropic shape (input_schema) + skip already-present functional equivalents
	mut anth_tools := [
		json2.decode[json2.Any]('{"name":"tavily_search","input_schema":{"type":"object"}}') or {
			panic(err)
		},
		json2.decode[json2.Any]('{"name":"fetch_url","input_schema":{"type":"object"}}') or {
			panic(err)
		},
		json2.decode[json2.Any]('{"name":"current_time","input_schema":{"type":"object"}}') or {
			panic(err)
		},
	]
	inject_web_and_datetime_tools(mut anth_tools, 'anthropic')
	assert anth_tools.len == 3

	mut anth_empty := []json2.Any{}
	inject_web_and_datetime_tools(mut anth_empty, 'anthropic')
	assert anth_empty.len == 3
	for t in anth_empty {
		m := t.as_map()
		assert 'name' in m && 'input_schema' in m && 'type' !in m
	}
}

fn test_searxng_only_allows_literal_loopback_not_private_nets() {
	assert searxng_effective_allowed_nets('http://localhost:8080', '').contains('127.0.0.0/8')
	assert searxng_effective_allowed_nets('http://127.0.0.1:8080', '').contains('127.0.0.0/8')
	assert searxng_effective_allowed_nets('http://[::1]:8080', '').contains('::1/128')

	private_10 := ['10', '0', '0', '5'].join('.')
	private_172 := ['172', '16', '0', '5'].join('.')
	private_192 := ['192', '168', '1', '10'].join('.')
	for priv_url in [
		'http://${private_10}:8080',
		'http://${private_172}:8080',
		'http://${private_192}:8080',
		'http://[fc00::1]:8080',
	] {
		assert searxng_effective_allowed_nets(priv_url, '') == ''
		assert searxng_effective_allowed_nets(priv_url, '203.0.113.0/24') == '203.0.113.0/24'
		mut c := WebSearchCache{}
		out := execute_web_search('{"query":"alpha"}', WebToolsConfig{
			searxng_url:  priv_url
			allowed_nets: ''
		}, mut c)
		obj := json2.decode[json2.Any](out) or { panic(err) }.as_map()
		assert obj['success'] or { json2.Any(true) }.bool() == false
		assert obj['error'] or { json2.Any('') }.str().contains('ssrf_refused:')
	}
}

fn test_web_tools_wave5_pub_fn_coverage() {
	// fnv1a_u64 deterministic avalanche hash + inequality on distinct inputs.
	h1 := fnv1a_u64('alpha')
	h2 := fnv1a_u64('alpha')
	h3 := fnv1a_u64('beta')
	assert h1 == h2 && h1 != h3 && h1 != 0

	// WebSearchCache.evict_for_pressure and HysteresisHttpCache.evict_for_pressure reclaim unprotected entries.
	mut sc := WebSearchCache{}
	sc.set('k1', 'v1')
	assert sc.evict_for_pressure() == 1
	assert sc.get('k1') == none
	mut hc := HysteresisHttpCache{
		max_bytes:         1024
		trim_target_bytes: 512
	}
	hc.put(&HttpCacheEntry{ url: 'u_prot', body: 'keep', byte_size: 4, protected: true })
	hc.put(&HttpCacheEntry{ url: 'u_drop', body: 'drop', byte_size: 4, protected: false })
	assert hc.evict_for_pressure() == 1
	assert hc.get('u_prot') != none
	assert hc.get('u_drop') == none

	// canonical_web_tool_schema_entries toggles search/fetch deterministically.
	assert canonical_web_tool_schema_entries(false, false).len == 0
	assert canonical_web_tool_schema_entries(true, false).len == 1
	assert canonical_web_tool_schema_entries(true, true).len == 2

	// validate_fetch_url_in rejects non-http scheme and accepts explicit loopback CIDR.
	mut dns := PartitionedDnsCache{}
	if _ := validate_fetch_url_in(mut dns, 'file:///etc/passwd', '') {
		assert false, 'file scheme must fail'
	}
	host := validate_fetch_url_in(mut dns, 'http://127.0.0.1:8080/', '127.0.0.0/8') or { panic(err) }
	assert host == '127.0.0.1'

	// execute_get_current_datetime_with_tz returns valid JSON with timezone.
	dt_raw := execute_get_current_datetime_with_tz('UTC')
	dt_obj := json2.decode[json2.Any](dt_raw) or { panic(err) }.as_map()
	assert (dt_obj['success'] or { json2.Any(false) }).bool()

	// execute_web_search_with_state and execute_web_fetch_with_state fail closed on private URLs.
	mut wt_st := new_web_tools_state()
	mut infra_st := &infra.ServerInfraState{}
	cfg := WebToolsConfig{
		searxng_url:  'http://169.254.169.254'
		allowed_nets: ''
	}
	sr := execute_web_search_with_state('{"query":"test"}', cfg, mut sc, mut wt_st, mut infra_st)
	assert sr.contains('ssrf_refused:')
	fr := execute_web_fetch_with_state('{"url":"http://169.254.169.254/latest/meta-data/"}', cfg, mut wt_st, mut infra_st)
	assert fr.contains('ssrf_refused:')

	// new_server_tool_context_with_cfg, prepare_server_tools_and_guards, apply_output_security_guards.
	rt_cfg := config.RuntimeConfig{}
	wt_st.cfg_store = config.new_config_store(rt_cfg)
	tool_ctx := new_server_tool_context_with_cfg(&rt_cfg, &cfg)
	assert tool_ctx != unsafe { nil }
	mut req_map := map[string]json2.Any{}
	wt_st.prepare_server_tools_and_guards(mut req_map, 'openai', '/v1/chat/completions')
	guarded, gres := wt_st.apply_output_security_guards(req_map, '/v1/chat/completions', 'prompt', 'hello world', []contracts.ParsedToolCall{}, 'stop')
	assert guarded == 'hello world'
	assert gres.audit_passed
}

fn test_w8c2_04_obscura_path_guards_tmp_home_pipe_deadlock_and_timeout() {
	cwd := os.getwd()
	// Candidate under cwd MUST be rejected even when executable.
	cwd_bin := os.join_path(cwd, '.tmp-w8c2-04-obscura-${os.getpid()}.sh')
	os.write_file(cwd_bin, '#!/bin/sh\necho ok\n') or { panic(err) }
	os.chmod(cwd_bin, 0o755) or { panic(err) }
	defer {
		os.rm(cwd_bin) or {}
	}
	assert is_obscura_candidate_safe(cwd_bin, cwd, true) == ''
	assert resolve_obscura_bin(WebToolsConfig{ obscura_bin: cwd_bin }) == ''
	assert is_obscura_under_cwd('/app/obscura', '/app')
	assert is_obscura_under_cwd('/app', '/app')
	assert !is_obscura_under_cwd('/app2/obscura', '/app')
	assert !is_obscura_under_cwd('/usr/bin/obscura', '/')

	// Candidate inside euid-owned or world-writable non-sticky directory MUST be rejected.
	tmp_dir := os.join_path(os.temp_dir(), 'w8c2-04-dir-${os.getpid()}-${time.now().unix_nano()}')
	os.mkdir(tmp_dir, mode: 0o755) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	sub_bin := os.join_path(tmp_dir, 'obscura')
	os.write_file(sub_bin, '#!/bin/sh\necho ok\n') or { panic(err) }
	os.chmod(sub_bin, 0o755) or { panic(err) }
	assert is_obscura_candidate_safe(sub_bin, cwd, true) == ''
	assert resolve_obscura_bin(WebToolsConfig{ obscura_bin: sub_bin }) == ''

	// Symlink loop fails closed cleanly.
	loop_a := os.join_path(tmp_dir, 'loop_a')
	loop_b := os.join_path(tmp_dir, 'loop_b')
	os.symlink(loop_b, loop_a) or { panic(err) }
	os.symlink(loop_a, loop_b) or { panic(err) }
	assert is_obscura_candidate_safe(loop_a, cwd, true) == ''
	assert resolve_obscura_bin(WebToolsConfig{ obscura_bin: loop_a }) == ''

	// Group/world-writable leaf file in sticky /tmp MUST be rejected.
	gw_bin := os.join_path(os.temp_dir(), 'w8c2-04-gw-${os.getpid()}-${time.now().unix_nano()}.sh')
	os.write_file(gw_bin, '#!/bin/sh\necho ok\n') or { panic(err) }
	os.chmod(gw_bin, 0o775) or { panic(err) }
	defer {
		os.rm(gw_bin) or {}
	}
	assert is_obscura_candidate_safe(gw_bin, cwd, true) == ''

	// Atomic 0o700 tmp_home creation.
	th := create_obscura_tmp_home() or { panic('create_obscura_tmp_home failed') }
	th_st := os.lstat(th) or { panic(err) }
	assert (th_st.mode & 0o170000) == 0o040000 && (th_st.mode & 0o077) == 0
	os.rmdir_all(th) or {}

	// Real subprocess: >64 KiB stderr does NOT deadlock, stdout capped cleanly, timeout kills & drains before return.
	port, _ := start_mock_http_server(fn (_ string) string {
		return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok'
	}) or { panic(err) }
	os.setenv('ESV_ENABLE_OBSCURA', '1', true)
	defer {
		os.unsetenv('ESV_ENABLE_OBSCURA')
	}
	noisy_bin := os.join_path(os.temp_dir(), 'w8c2-04-noisy-${os.getpid()}-${time.now().unix_nano()}.sh')
	os.write_file(noisy_bin, '#!/bin/sh\nhead -c 131072 /dev/zero | tr "\\0" "E" >&2\nhead -c 4096 /dev/zero | tr "\\0" "O"\n') or {
		panic(err)
	}
	os.chmod(noisy_bin, 0o755) or { panic(err) }
	defer {
		os.rm(noisy_bin) or {}
	}
	capped := render_with_obscura_timeout('http://127.0.0.1:${port}/x', WebToolsConfig{
		allowed_nets:   '127.0.0.0/8'
		obscura_bin:    noisy_bin
		enable_obscura: true
	}, 5000, 1024) or { panic('noisy obscura should succeed without stderr deadlock') }
	assert capped.len == 1024

	// Hanging subprocess killed & joined promptly on timeout.
	hang_bin := os.join_path(os.temp_dir(), 'w8c2-04-hang-${os.getpid()}-${time.now().unix_nano()}.sh')
	os.write_file(hang_bin, '#!/bin/sh\nsleep 30\n') or { panic(err) }
	os.chmod(hang_bin, 0o755) or { panic(err) }
	defer {
		os.rm(hang_bin) or {}
	}
	t0 := time.sys_mono_now()
	res_to := render_with_obscura_timeout('http://127.0.0.1:${port}/x', WebToolsConfig{
		allowed_nets:   '127.0.0.0/8'
		obscura_bin:    hang_bin
		enable_obscura: true
	}, 200, 1024)
	elapsed_ms := (time.sys_mono_now() - t0) / 1_000_000
	assert res_to == none
	assert elapsed_ms < 4000, 'timeout kill+drain took too long: ${elapsed_ms}ms'
}

fn test_w9c2_01_obscura_cap_lifecycle_race_and_sigterm_escalation() {
	// 1. Pre-buffer pipe cap enforcement (max_bytes=0 and max_bytes=100).
	tmp_data := os.join_path(os.temp_dir(), 'w9c2-01-data-${os.getpid()}-${time.now().unix_nano()}.bin')
	os.write_file(tmp_data, strings.repeat(`Z`, 4096)) or { panic(err) }
	defer {
		os.rm(tmp_data) or {}
	}
	mut f0 := os.open(tmp_data) or { panic(err) }
	r0 := drain_obscura_pipe_capped(f0.fd, 0)
	f0.close()
	assert r0.data.len == 0 && r0.truncated
	mut f100 := os.open(tmp_data) or { panic(err) }
	r100 := drain_obscura_pipe_capped(f100.fd, 100)
	f100.close()
	assert r100.data.len == 100 && r100.truncated

	// 2. Lifecycle starting -> closed race prevents transition back to running;
	// begin_reap blocks signaling to prevent PID-reuse kills; tmp_home ownership transfers once.
	mut life := ObscuraProcLifecycle{}
	assert life.mark_closed() == obscura_state_starting
	assert !life.try_mark_running(12345)
	assert life.state == obscura_state_closed

	mut life_reap := ObscuraProcLifecycle{
		tmp_home: '/tmp/nonexistent-w9c2-01'
	}
	assert life_reap.try_mark_running(999999)
	life_reap.begin_reap()
	assert !life_reap.kill_pgroup_if_live(obscura_sigterm)
	assert life_reap.handoff_tmp_home_if_running()
	do_clean, th := life_reap.finish_waiter()
	assert do_clean && th == '/tmp/nonexistent-w9c2-01'
	assert !life_reap.handoff_tmp_home_if_running()

	// 3. SIGTERM graceful exit runs trap handler before process exits.
	port, _ := start_mock_http_server(fn (_ string) string {
		return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok'
	}) or { panic(err) }
	marker := os.join_path(os.temp_dir(), 'w9c2-01-term-${os.getpid()}-${time.now().unix_nano()}.mark')
	defer {
		os.rm(marker) or {}
	}
	term_bin := os.join_path(os.temp_dir(), 'w9c2-01-term-${os.getpid()}-${time.now().unix_nano()}.sh')
	os.write_file(term_bin, '#!/bin/sh\ntrap "echo term > ${marker}; exit 0" TERM\nwhile :; do sleep 1; done\n') or {
		panic(err)
	}
	os.chmod(term_bin, 0o755) or { panic(err) }
	defer {
		os.rm(term_bin) or {}
	}
	t_term := time.sys_mono_now()
	res_term := render_with_obscura_timeout('http://127.0.0.1:${port}/t', WebToolsConfig{
		allowed_nets:   '127.0.0.0/8'
		obscura_bin:    term_bin
		enable_obscura: true
	}, 250, 1024)
	assert res_term == none
	term_ms := (time.sys_mono_now() - t_term) / 1_000_000
	assert os.exists(marker), 'expected SIGTERM trap marker to be written'
	assert term_ms < 2500, 'graceful SIGTERM exit took too long: ${term_ms}ms'

	// 4. Child ignoring SIGTERM escalates to SIGKILL after grace period.
	ign_bin := os.join_path(os.temp_dir(), 'w9c2-01-ign-${os.getpid()}-${time.now().unix_nano()}.sh')
	os.write_file(ign_bin, '#!/bin/sh\ntrap "" TERM\nwhile :; do sleep 1; done\n') or {
		panic(err)
	}
	os.chmod(ign_bin, 0o755) or { panic(err) }
	defer {
		os.rm(ign_bin) or {}
	}
	t_ign := time.sys_mono_now()
	res_ign := render_with_obscura_timeout('http://127.0.0.1:${port}/i', WebToolsConfig{
		allowed_nets:   '127.0.0.0/8'
		obscura_bin:    ign_bin
		enable_obscura: true
	}, 150, 1024)
	ign_ms := (time.sys_mono_now() - t_ign) / 1_000_000
	assert res_ign == none
	assert ign_ms >= 200 && ign_ms < 4000, 'expected SIGTERM grace + SIGKILL escalation window, got ${ign_ms}ms'
}

fn test_finalize_server_tool_loop_output_surfaces_hard_stop_notice() {
	hard_out := ServerToolLoopOutput{
		rounds:         2
		text:           ''
		finish_reason:  'stop'
		executed_tools: ['get_current_datetime']
		notices:        ['[tool-loop] repeated get_current_datetime call (hard stop)']
	}
	assert finalize_server_tool_loop_output('req-hard', 'chat', &hard_out) == '[tool-loop] stopped after repeated tool call'

	soft_out := ServerToolLoopOutput{
		rounds:         2
		text:           'Done.'
		finish_reason:  'stop'
		executed_tools: ['web_search']
		notices:        ['[tool-loop] repeated web_search call (soft limit)']
	}
	assert finalize_server_tool_loop_output('req-soft', 'responses', &soft_out) == 'Done.'
}
