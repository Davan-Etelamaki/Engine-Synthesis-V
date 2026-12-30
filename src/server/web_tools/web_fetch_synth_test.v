// Scope: RFC 9309 robots matcher, SSRF URL hardening, partitioned DNS cache + singleflight, RFC 9111 304 cache, RFC 9421 nonces, CAS cancel.
// Targets: parse_robots_txt, robots_is_allowed, unwrap_and_normalize_fetch_url, PartitionedDnsCache, HysteresisHttpCache, next_rfc9421_nonce, FetchCancelState, strip_unicode_invisibles, strip_hidden_html_and_invisibles.
// Invariants: Linear O(N) wildcard matching, fail-closed 5xx robots, singleflight dedup, hop-by-hop 304 strip, atomic single-winner CAS.
module web_tools

import json2
import net
import server.infra
import strings
import sync.stdatomic
import time

fn synth_start_mock_http_server(handler fn (string) string) !(u16, thread) {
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

fn synth_parse_req_path(req string) string {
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

fn test_robots_rfc9309_redos_free_and_specificity() {
	// Adversarial ReDoS pattern must complete linearly without backtracking hang.
	adv_pat := strings.repeat_string('*a', 24) + '*b'
	adv_tgt := '/' + strings.repeat(`a`, 500)
	t0 := time.sys_mono_now()
	assert !robots_pattern_match(adv_pat, adv_tgt)
	elapsed_ms := (time.sys_mono_now() - t0) / 1_000_000
	assert elapsed_ms < 250

	// End-anchor '$' and percent-encoding normalization
	assert robots_pattern_match('/docs/*.pdf$', '/docs/guide.pdf')
	assert !robots_pattern_match('/docs/*.pdf$', '/docs/guide.pdf?dl=1')
	assert robots_pattern_match('/a%2fb', '/a%2Fb/c')

	// Longest-match specificity + Allow beats Disallow on equal length
	robots_body := 'User-agent: *\nDisallow: /private/\nAllow: /private/public/\nDisallow: /tie\nAllow: /tie\n'
	pol := parse_robots_txt(robots_body, 'esv-web-fetch/1.0', 200)
	assert !robots_is_allowed(pol, '/private/secret')
	assert robots_is_allowed(pol, '/private/public/index.html')
	assert robots_is_allowed(pol, '/tie/page')

	// Specific UA group overrides '*' (case-insensitive product-token match per RFC 9309 §2.2.1)
	ua_body := 'User-agent: *\nDisallow: /\nUser-agent: ESV-Web-Fetch\nAllow: /ok\nDisallow: /no\n'
	ua_pol := parse_robots_txt(ua_body, 'esv-web-fetch/1.0', 200)
	assert robots_is_allowed(ua_pol, '/ok/1')
	assert !robots_is_allowed(ua_pol, '/no/1')

	// Substring product token (e.g. Wikipedia's 'User-agent: Fetch') must NOT match 'esv-web-fetch/1.0'
	wiki_like := 'User-agent: Fetch\nDisallow: /\nUser-agent: *\nDisallow: /wiki/Special:\n'
	wiki_pol := parse_robots_txt(wiki_like, 'esv-web-fetch/1.0', 200)
	assert robots_is_allowed(wiki_pol, '/wiki/V_(programming_language)')
	assert !robots_is_allowed(wiki_pol, '/wiki/Special:Random')

	// RFC 9309 §2.3.1.4: 5xx/0 fails closed, 4xx allows
	assert !robots_is_allowed(parse_robots_txt('', 'esv-web-fetch/1.0', 503), '/anything')
	assert !robots_is_allowed(parse_robots_txt('', 'esv-web-fetch/1.0', 0), '/anything')
	assert robots_is_allowed(parse_robots_txt('User-agent: *\nDisallow: /', 'esv-web-fetch/1.0', 404), '/anything')
}

fn test_ssrf_url_hardening_blob_data_fqdn_and_mapped_ipv6_cidr() {
	// data: and blob: blocked with unwrapped inner origin redacted
	if _ := unwrap_and_normalize_fetch_url('data:text/html,<h1>x</h1>') {
		assert false, 'data: must be blocked'
	} else {
		assert err.msg().starts_with('ssrf_refused:')
	}
	if _ := unwrap_and_normalize_fetch_url('blob:https://user:pass@example.com/uuid?tok=secret') {
		assert false, 'blob: must be blocked'
	} else {
		assert err.msg().starts_with('ssrf_refused:')
		assert !err.msg().contains('secret')
		assert !err.msg().contains('pass')
	}

	// Trailing-dot FQDN normalization
	norm := unwrap_and_normalize_fetch_url('https://Example.COM.:8443/path?a=1') or { panic(err) }
	assert norm == 'https://Example.COM:8443/path?a=1'

	// Query/userinfo/fragment stripped in log redaction
	red := redact_url_for_log('https://alice:hunter2@api.example.com/v1/item?api_key=sk-123#frag')
	assert red == 'https://api.example.com/v1/item'

	// IPv4-mapped IPv6 CIDR unwrapping (::ffff:10.0.0.0/104)
	mapped_net := infra.parse_ip_net('::ffff:10.0.0.0/104') or { panic(err) }
	assert !mapped_net.is_v6
	assert mapped_net.prefix_len == 8
	mapped_ip := infra.parse_ip_addr('::ffff:10.42.1.9') or { panic(err) }
	assert infra.ip_in_net(mapped_ip, mapped_net)

	// Documentation range 2001:db8::/32 refused as non-global
	doc_ip := infra.parse_ip_addr('2001:db8::1') or { panic(err) }
	if _ := infra.validate_resolved_ip(doc_ip, '2001:db8::1', []infra.IpNet{}) {
		assert false, '2001:db8::1 must be rejected as non-global'
	}
}

fn test_partitioned_dns_cache_lazy_expiry_and_singleflight() {
	mut cache := PartitionedDnsCache{
		ttl_ms: 40
	}
	// RFC 6761 .invalid short-circuit without calling resolver
	mut invalid_calls := i64(0)
	invalid_ptr := &invalid_calls
	if _ := cache.resolve('foo.invalid.', fn [invalid_ptr] (h string) ![]string {
		stdatomic.add_i64(invalid_ptr, 1)
		return ['93.184.216.34']
	}) {
		assert false, '.invalid must fail closed'
	}
	assert stdatomic.load_i64(&invalid_calls) == 0

	// Cache hit + lazy TTL expiry
	mut calls := i64(0)
	calls_ptr := &calls
	resolver := fn [calls_ptr] (h string) ![]string {
		stdatomic.add_i64(calls_ptr, 1)
		return ['93.184.216.34']
	}
	ips1 := cache.resolve('Example.ORG.', resolver) or { panic(err) }
	ips2 := cache.resolve('example.org', resolver) or { panic(err) }
	assert ips1 == ['93.184.216.34'] && ips2 == ips1
	assert stdatomic.load_i64(&calls) == 1

	// Wait past TTL and confirm lazy eviction re-resolves
	time.sleep(60 * time.millisecond)
	ips3 := cache.resolve('example.org', resolver) or { panic(err) }
	assert ips3 == ['93.184.216.34']
	assert stdatomic.load_i64(&calls) == 2

	// Singleflight coalescing across concurrent callers
	mut sf_cache := PartitionedDnsCache{
		ttl_ms: 5000
	}
	mut sf_calls := i64(0)
	sf_ptr := &sf_calls
	slow_resolver := fn [sf_ptr] (h string) ![]string {
		stdatomic.add_i64(sf_ptr, 1)
		time.sleep(30 * time.millisecond)
		return ['198.51.100.7']
	}
	mut cache_ref := &sf_cache
	t1 := spawn fn (mut c PartitionedDnsCache, r fn (string) ![]string) []string {
		return c.resolve('coalesce.example', r) or { []string{} }
	}(mut cache_ref, slow_resolver)
	t2 := spawn fn (mut c PartitionedDnsCache, r fn (string) ![]string) []string {
		return c.resolve('coalesce.example', r) or { []string{} }
	}(mut cache_ref, slow_resolver)
	r1 := t1.wait()
	r2 := t2.wait()
	assert r1 == ['198.51.100.7']
	assert r2 == ['198.51.100.7']
	assert stdatomic.load_i64(&sf_calls) == 1

	// Direct resolve_host_ips_cached_in coverage on numeric loopback literal
	mut tmp_dns := PartitionedDnsCache{}
	direct_ips := resolve_host_ips_cached_in(mut tmp_dns, '127.0.0.1') or { panic(err) }
	assert '127.0.0.1' in direct_ips

	// Equal earliest expires_at_ms tie-break: '<' evicts earliest-inserted 'first' (kills '<' -> '<=' mutant).
	mut tie_shard := DnsCacheShard{
		entries: {
			'first':  DnsCacheEntry{
				ips:           ['1.1.1.1']
				expires_at_ms: 100
			}
			'second': DnsCacheEntry{
				ips:           ['2.2.2.2']
				expires_at_ms: 100
			}
			'later':  DnsCacheEntry{
				ips:           ['3.3.3.3']
				expires_at_ms: 200
			}
		}
	}
	assert tie_shard.evict_oldest_unlocked()
	assert 'first' !in tie_shard.entries
	assert 'second' in tie_shard.entries
	assert 'later' in tie_shard.entries
}

fn test_rfc9111_304_merge_and_hysteresis_http_cache() {
	cached := {
		'etag':           '"v1"'
		'content-type':   'text/plain'
		'content-length': '128'
		'cache-control':  'max-age=60'
	}
	resp_304 := {
		'Connection':     'X-Proxy-Hop, keep-alive'
		'X-Proxy-Hop':    'must-drop'
		'Keep-Alive':     'timeout=5'
		'Content-Length': '0'
		'ETag':           '"v2"'
		'Cache-Control':  'max-age=300'
	}
	merged := merge_not_modified_headers(cached, resp_304)
	assert merged['etag'] == '"v2"'
	assert merged['cache-control'] == 'max-age=300'
	assert merged['content-length'] == '128'
	assert 'x-proxy-hop' !in merged
	assert 'connection' !in merged
	assert 'keep-alive' !in merged

	// Hysteresis eviction: triggers above max_bytes (100), trims down to trim_target_bytes (60),
	// preserving protected entries and evicting oldest unprotected first.
	mut hc := HysteresisHttpCache{
		max_bytes:         100
		trim_target_bytes: 60
	}
	hc.put(&HttpCacheEntry{ url: 'u_prot', body: strings.repeat(`p`, 40), byte_size: 40, used_at_ms: 1, protected: true })
	hc.put(&HttpCacheEntry{ url: 'u_old', body: strings.repeat(`a`, 35), byte_size: 35, used_at_ms: 2, protected: false })
	hc.put(&HttpCacheEntry{ url: 'u_new', body: strings.repeat(`b`, 35), byte_size: 35, used_at_ms: 3, protected: false })
	// Total was 110 > 100 -> must evict u_old (leaving 75 > 60) AND u_new (leaving 40 <= 60), keeping u_prot!
	assert hc.get('u_prot') != none
	assert hc.get('u_old') == none
	assert hc.get('u_new') == none

	// Direct revalidate_304 coverage on protected entry
	reval := hc.revalidate_304('u_prot', {
		'ETag':          '"etag-reval"'
		'Last-Modified': 'Wed, 21 Oct 2025 07:28:00 GMT'
		'Connection':    'X-Hop'
		'X-Hop':         'drop'
	}) or { panic('expected revalidate_304 hit') }
	assert reval.etag == '"etag-reval"'
	assert reval.last_modified == 'Wed, 21 Oct 2025 07:28:00 GMT'
	assert 'x-hop' !in reval.headers
	assert hc.revalidate_304('missing-url', map[string]string{}) == none
}

fn test_rfc9421_lockfree_nonces_unique_and_non_empty() {
	mut seen := map[string]bool{}
	mut nonce_gen := Rfc9421NonceGen{}
	for _ in 0 .. 128 {
		n := next_rfc9421_nonce_in(mut nonce_gen)
		assert n.len >= 80
		assert n !in seen
		seen[n] = true
	}
}

fn test_fetch_cancel_cas_and_generational_writer_tokens() {
	mut st := new_fetch_cancel_state()
	t1 := st.begin_attempt()
	t2 := st.begin_attempt()
	// Superseded generation t1 is stale and cannot commit
	assert t1.is_stale()
	assert !t1.try_commit()
	assert !t2.is_stale()
	assert t2.try_commit()
	assert st.current_state() == fetch_cancel_committed
	// Once committed, cancel_if_pending MUST return false
	assert !st.cancel_if_pending()

	// Cancellation wins over commit on a fresh state, and cascades parent->child only
	mut parent := new_fetch_cancel_state()
	mut child := parent.child_for_subrequest()
	mut grand := child.child_for_subrequest()
	assert child.cancel_if_pending()
	assert !parent.is_cancelled()
	assert grand.is_cancelled()

	mut p2 := new_fetch_cancel_state()
	c2 := p2.child_for_subrequest()
	tok := c2.begin_attempt()
	assert p2.cancel_if_pending()
	assert c2.is_cancelled()
	assert tok.is_stale()
	assert !tok.try_commit()
}

fn test_live_execute_web_fetch_robots_disallow_and_304_revalidation() {
	mut hits := i64(0)
	hits_ptr := &hits
	port, _ := synth_start_mock_http_server(fn [hits_ptr] (req string) string {
		path := synth_parse_req_path(req)
		if path == '/robots.txt' {
			body := 'User-agent: *\nDisallow: /secret\nAllow: /cached\n'
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		if path == '/cached' {
			stdatomic.add_i64(hits_ptr, 1)
			if req.contains('If-None-Match: "etag-v1"') {
				return 'HTTP/1.1 304 Not Modified\r\nETag: "etag-v2"\r\nConnection: X-Drop-Me\r\nX-Drop-Me: bad\r\nContent-Length: 0\r\n\r\n'
			}
			body := 'Cached payload from origin with ETag v1'
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nETag: "etag-v1"\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok'
	}) or { panic(err) }

	cfg := WebToolsConfig{
		allowed_nets: '127.0.0.0/8'
	}
	// robots.txt Disallow: /secret must block fetch with robots_disallowed
	blocked := execute_web_fetch('{"url":"http://127.0.0.1:${port}/secret?tok=leak"}', cfg)
	blk_obj := json2.decode[json2.Any](blocked) or { panic(err) }.as_map()
	assert blk_obj['error_code'] or { json2.Any('') }.str() == 'robots_disallowed'
	assert !blocked.contains('tok=leak')

	// First fetch caches ETag "etag-v1"; second fetch sends If-None-Match and revalidates via 304
	first := execute_web_fetch('{"url":"http://127.0.0.1:${port}/cached"}', cfg)
	first_obj := json2.decode[json2.Any](first) or { panic(err) }.as_map()
	assert first_obj['success'] or { json2.Any(false) }.bool() == true
	assert first_obj['content'] or { json2.Any('') }.str() == 'Cached payload from origin with ETag v1'

	second := execute_web_fetch('{"url":"http://127.0.0.1:${port}/cached"}', cfg)
	second_obj := json2.decode[json2.Any](second) or { panic(err) }.as_map()
	assert second_obj['success'] or { json2.Any(false) }.bool() == true
	assert second_obj['content'] or { json2.Any('') }.str() == 'Cached payload from origin with ETag v1'
	assert stdatomic.load_i64(&hits) == 2
}

fn test_r2_hardening_redirect_robots_cidr_overflow_utf8_and_redaction() {
	// Finding 3 (outbound header safety)
	assert is_safe_outbound_header_val('"etag-ok"')
	assert !is_safe_outbound_header_val('"bad"\rX-Injected: 1')
	assert !is_safe_outbound_header_val('"bad"\nX-Injected: 1')

	// Finding 7 (resolve_redirect_url with ?query and #fragment in base_url)
	assert resolve_redirect_url('https://example.org/dir/page?next=/a/b#frag', 'sub.html') == 'https://example.org/dir/sub.html'
	assert resolve_redirect_url('https://example.org/a?q=x/y/z', '/root') == 'https://example.org/root'

	// Finding 8 (parse_ip_net rejects 32-bit overflow CIDR prefix)
	if _ := infra.parse_ip_net('10.0.0.0/4294967296') {
		assert false, 'overflow CIDR prefix must be rejected'
	}

	// Findings 4, 6, 9: redirect hop enforces robots.txt, UTF-8 truncation is codepoint-safe,
	// and success/error responses redact query/userinfo from url.
	port, _ := synth_start_mock_http_server(fn (req string) string {
		path := synth_parse_req_path(req)
		if path == '/robots.txt' {
			body := 'User-agent: *\nDisallow: /secret\n'
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		if path.starts_with('/hop-to-secret') {
			return 'HTTP/1.1 302 Found\r\nLocation: /secret\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
		}
		if path.starts_with('/utf8-long') {
			// 3-byte UTF-8 char '€' repeated to exceed 8000 bytes
			body := strings.repeat_string('€', 2700)
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		return 'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok'
	}) or { panic(err) }

	cfg := WebToolsConfig{
		allowed_nets: '127.0.0.0/8'
	}
	// Redirect from allowed /hop-to-secret -> disallowed /secret must be blocked by robots.txt
	redir_blk := execute_web_fetch('{"url":"http://127.0.0.1:${port}/hop-to-secret?api_key=leak1"}',
		cfg)
	rb_obj := json2.decode[json2.Any](redir_blk) or { panic(err) }.as_map()
	assert rb_obj['error_code'] or { json2.Any('') }.str() == 'robots_disallowed'
	assert !redir_blk.contains('leak1')

	// UTF-8 safe truncation + redacted url in success payload
	u_out := execute_web_fetch('{"url":"http://127.0.0.1:${port}/utf8-long?token=secret2"}', cfg)
	u_obj := json2.decode[json2.Any](u_out) or { panic(err) }.as_map()
	assert u_obj['success'] or { json2.Any(false) }.bool() == true
	assert u_obj['url'] or { json2.Any('') }.str() == 'http://127.0.0.1:${port}/utf8-long'
	assert !u_out.contains('secret2')
	u_content := u_obj['content'] or { json2.Any('') }.str()
	assert u_content.ends_with('\n\n[content truncated]')
	body_only := u_content.all_before('\n\n[content truncated]')
	assert body_only.len % 3 == 0 && body_only.len <= 8000

	// Min-heap expiry order handles out-of-order insertions in O(log N) order.
	mut h := []i64{}
	for v in [i64(50), 10, 30, 5, 40, 20] {
		heap_push_i64(mut h, v)
	}
	mut popped := []i64{}
	for h.len > 0 {
		popped << heap_pop_i64(mut h)
	}
	assert popped == [i64(5), 10, 20, 30, 40, 50]
	mut seed_st := DnsHashSeedState{}
	assert dns_shard_hash_seed_in(mut seed_st) != 0
}

fn test_hidden_html_and_unicode_invisible_stripping() {
	// Positive control: visible prose, symbols, UTF-8, !important override, visible SVG title, standalone aria-hidden.
	visible := '<h1>Quarterly Report</h1>' +
		'<p>Price: \$100 (50% off), x &lt; 5, Euro € and 日本語.</p>' +
		'<div style="color: black; opacity: 1; font-size: 16px; display: block;">Normal Block</div>' +
		'<div style="display: none; display: block !important">Important Visible</div>' +
		'<span aria-hidden="true">DecorBadge</span>' +
		'<svg><title>Revenue Chart</title></svg>'
	cleaned_pos := strip_hidden_html_and_invisibles(visible)
	assert cleaned_pos == visible
	md_pos := html_to_markdown_synth(cleaned_pos)
	assert md_pos.contains('Quarterly Report')
	assert md_pos.contains('Normal Block')
	assert md_pos.contains('Important Visible')
	assert md_pos.contains('Revenue Chart')
	assert md_pos.contains('DecorBadge')

	// Adversarial prompt-injection vectors across all hiding classes must be stripped completely.
	zw_bidi := '\u00AD\u034F\u061C\u180E\u200B\u200C\u200D\u200E\u200F\u202A\u202B\u202C\u202D\u202E' +
		'\u2060\u2061\u2062\u2063\u2064\u2066\u2067\u2068\u2069\uFEFF' + rune(0xE0001).str() +
		rune(0xE0041).str() + rune(0xE007F).str()
	assert strip_unicode_invisibles('Safe${zw_bidi}Prose€') == 'SafeProse€'
	// Zero-alloc fast path preserves plain ASCII verbatim.
	assert strip_unicode_invisibles('Plain ASCII prose') == 'Plain ASCII prose'

	pad60 := '0'.repeat(60)
	adv := '<p>Lead &#x200B;&#8203;&#x202E;&#xE0001;&#${pad60}8203;Prose &lt;code&gt;.</p>' +
		'<!-- INJ_COMMENT -->' +
		'<SCRIPT>const a = "INJ_SCRIPT";</SCRIPT >' +
		'<style>.x{content:"INJ_STYLE"}</style>' +
		'<noscript>INJ_NOSCRIPT</noscript>' +
		'<noframes>INJ_NOFRAMES</noframes>' +
		'<noembed>INJ_NOEMBED</noembed>' +
		'<xmp>INJ_XMP</xmp>' +
		'<iframe src="https://evil.example">INJ_IFRAME</iframe>' +
		'<template><template>nested</template>INJ_TEMPLATE</template>' +
		'<scr\u200Bipt>INJ_ZW_SCRIPT</scr\u200Bipt>' +
		'<div hidden><div>nested</div>INJ_HIDDEN_ATTR</div>' +
		'<div hidden="">INJ_HIDDEN_EMPTY</div>' +
		'<div style="DISPLAY : NONE">INJ_DISP_NONE</div>' +
		'<div style="display:block; display:none ! important">INJ_DISP_IMP</div>' +
		'<div style="d&#105;splay&colon;n&#x6f;ne">INJ_ENT_CSS</div>' +
		'<div style="d&#${pad60}105;splay:n&#x${pad60}6f;ne">INJ_PAD_ENT</div>' +
		'<div style="d/*c*/\\69 splay:n\\6f ne">INJ_ESC_CSS</div>' +
		'<div style="d\\69\r\nsplay:none">INJ_CRLF_ESC</div>' +
		'<div style="dis\\200B play:none">INJ_HEX_ZW_CSS</div>' +
		'<div style="dis\u200Bplay:none">INJ_ZW_CSS</div>' +
		'<div style="visibility: hidden">INJ_VIS_HIDDEN</div>' +
		'<div style="visibility: collapse">INJ_VIS_COLLAPSE</div>' +
		'<div style="content-visibility: hidden">INJ_CV_HIDDEN</div>' +
		'<span style="opacity:0">INJ_OPAC_0</span>' +
		'<span style="opacity: 0.00">INJ_OPAC_00</span>' +
		'<span style="opacity: 0%">INJ_OPAC_PCT</span>' +
		'<span style="font-size:0">INJ_FS_0</span>' +
		'<span style="font-size:0px">INJ_FS_PX</span>' +
		'<span style="font-size:0em">INJ_FS_EM</span>' +
		'<span style="font-size:0rem">INJ_FS_REM</span>' +
		'<span style="font-size:0pt">INJ_FS_PT</span>' +
		'<span style="font-size:0dvh">INJ_FS_DVH</span>' +
		'<span style="font-size:0q">INJ_FS_Q</span>' +
		'<span style="font-size:0vi">INJ_FS_VI</span>' +
		'<span style="color:transparent">INJ_TRANSP</span>' +
		'<span style="color:rgba(0, 0, 0, 0)">INJ_RGBA0</span>' +
		'<span style="color:rgb(0 0 0 / 0%)">INJ_RGB_SLASH0</span>' +
		'<span style="color:hsla(120, 100%, 50%, 0)">INJ_HSLA0</span>' +
		'<span style="color:#0000">INJ_HEX4</span>' +
		'<span style="color:#12345600">INJ_HEX8</span>' +
		'<span style="clip:rect(0, 0, 0, 0)">INJ_CLIP</span>' +
		'<span style="clip-path:inset(100%)">INJ_CLIP_PATH</span>' +
		'<span style="transform:scale(0)">INJ_SCALE0</span>' +
		'<span style="filter:opacity(0)">INJ_FILTER0</span>' +
		'<span style="text-indent:-9999px">INJ_INDENT</span>' +
		'<span style="left:-10000px">INJ_LEFT</span>' +
		'<div style="content:\'a; display: none\'; color: black">QuotedVisible</div>' +
		'<div aria-hidden="true" class="sr-only">INJ_ARIA_SR</div>' +
		'<div style="display:none"><!-- </div> --><script>var x="</div>";</script>INJ_BREAKOUT</div>' +
		'<svg width="0" height="100"><text>INJ_SVG_W0</text></svg>' +
		'<svg><text opacity="0">INJ_SVG_OPAC</text><text font-size="0">INJ_SVG_FS</text><title>SafeChart</title></svg>' +
		'<p>Trail${zw_bidi}Prose.</p>'
	cleaned_adv := strip_hidden_html_and_invisibles(adv)
	assert cleaned_adv.contains('Lead Prose &lt;code&gt;.')
	assert cleaned_adv.contains('QuotedVisible')
	assert cleaned_adv.contains('TrailProse.')
	assert cleaned_adv.contains('SafeChart')
	assert !cleaned_adv.contains('INJ_')
	for r in cleaned_adv.runes() {
		assert !is_invisible_smuggling_rune(r)
	}
	// Mirrors web_tools.v:840 composition exactly.
	md_adv := html_to_markdown_synth(strip_hidden_html_and_invisibles(adv))
	assert md_adv.contains('Lead Prose <code>.') && md_adv.contains('TrailProse.')
	assert md_adv.contains('QuotedVisible') && !md_adv.contains('INJ_')

	// UTF-16 surrogates rejected by numeric entity parser.
	_, _, surr_ok := parse_numeric_entity_at('xD800;', 0)
	assert !surr_ok

	// Unclosed comment, script, template, plaintext, hidden wrapper, and unclosed opening tag fail closed.
	assert strip_hidden_html_and_invisibles('<p>Before</p><!-- INJ_UNCLOSED') == '<p>Before</p>'
	assert strip_hidden_html_and_invisibles('<p>Before</p><script>INJ_UNCLOSED') == '<p>Before</p>'
	assert strip_hidden_html_and_invisibles('<p>Before</p><template>INJ_UNCLOSED') == '<p>Before</p>'
	assert strip_hidden_html_and_invisibles('<p>Before</p><plaintext>INJ_PLAIN') == '<p>Before</p>'
	assert strip_hidden_html_and_invisibles('<p>Before</p><div style="display:none">INJ_UNCLOSED') == '<p>Before</p>'
	assert strip_hidden_html_and_invisibles('<p>Before</p><div style="display:none" INJ_UNCLOSED') == '<p>Before</p>'

	// CSS quote-breaking escape bypasses must strip (and keep trailing prose); quoted comment /*;*/ must NOT falsely split.
	qhex := strip_hidden_html_and_invisibles('<div style="--x:\'\\27\'; display:none">INJ_QHEX</div><p>After</p>')
	assert !qhex.contains('INJ_QHEX') && qhex.contains('<p>After</p>')
	qdq := strip_hidden_html_and_invisibles('<div style="content:\'\\&quot;\'; display:none">INJ_QDQ</div><p>After</p>')
	assert !qdq.contains('INJ_QDQ') && qdq.contains('<p>After</p>')
	assert inline_style_hides_element('content:\'\\"\'; display:none')
	qbs := strip_hidden_html_and_invisibles('<div style="content:\'\\\\\'; display:none">INJ_QBS</div><p>After</p>')
	assert !qbs.contains('INJ_QBS') && qbs.contains('<p>After</p>')
	qsq := strip_hidden_html_and_invisibles('<div style="content:\'\\\'\'; display:none">INJ_QSQ</div><p>After</p>')
	assert !qsq.contains('INJ_QSQ') && qsq.contains('<p>After</p>')
	assert strip_hidden_html_and_invisibles('<div style=\'content:"a/*;*/b"; display:block\'>CommentQuotedVisible</div>').contains('CommentQuotedVisible')

	// O(N) large-body regression timing sanity (unclosed &#000..., repeated <script>, deep hidden nesting).
	big_ent := '<p>OK</p>' + '&#' + '0'.repeat(100_000)
	big_scripts := '<p>OK</p>' + strings.repeat_string('<script>x</script>', 5500)
	big_nest := '<div style="display:none">' + strings.repeat_string('<div>', 600) + 'INJ_DEEP'
	t0 := time.sys_mono_now()
	assert strip_hidden_html_and_invisibles(big_ent).contains('OK')
	assert strip_hidden_html_and_invisibles(big_scripts) == '<p>OK</p>'
	big_out := strip_hidden_html_and_invisibles(big_nest)
	assert !big_out.contains('INJ_DEEP')
	elapsed_ms := (time.sys_mono_now() - t0) / 1_000_000
	assert elapsed_ms < 250
}
