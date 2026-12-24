// Scope: Regression tests for Round-2 audit fixes in router_dispatch.v and cache_identity_routes.v.
// Targets: is_loopback_host / check_loopback_dns_rebinding authority parsing and
//   handle_compact_continuation synchronization under h.tool_ctx_mu.
// Invariants: userinfo '@' and trailing bracketed IPv6 suffixes never bypass loopback checks,
//   and concurrent /compact requests + tool_ctx updates race cleanly under h.tool_ctx_mu.
module server

import config
import kv
import net.http
import sync

fn test_is_loopback_host_rejects_userinfo_and_ipv6_suffix_bypasses() {
	// Valid loopback hosts / origins
	assert is_loopback_host('localhost')
	assert is_loopback_host('localhost:8080')
	assert is_loopback_host('127.0.0.1')
	assert is_loopback_host('127.0.0.1:8889')
	assert is_loopback_host('http://127.0.0.1:8889')
	assert is_loopback_host('https://sub.localhost:443/path')
	assert is_loopback_host('[::1]')
	assert is_loopback_host('[::1]:8889')
	assert is_loopback_host('http://[::1]:8889/v1/models')
	assert is_loopback_host('[::ffff:127.0.0.1]:8080')
	assert is_loopback_host('::1')

	// Bypasses MUST be rejected
	assert !is_loopback_host('')
	assert !is_loopback_host('localhost:80@evil.com')
	assert !is_loopback_host('http://localhost:80@evil.com')
	assert !is_loopback_host('https://127.0.0.1@evil.com/path')
	assert !is_loopback_host('[::1]@evil.com')
	assert !is_loopback_host('[::1]evil.com')
	assert !is_loopback_host('http://[::1]evil.com/path')
	assert !is_loopback_host('[::1]:80evil')
	assert !is_loopback_host('[::1]:')
	assert !is_loopback_host('[::1]:0')
	assert !is_loopback_host('[::1]:70000')
	assert !is_loopback_host('[::1')
	assert !is_loopback_host('localhost:abc')
	assert !is_loopback_host('localhost:')
	assert !is_loopback_host('localhost:8080:9090')
	assert !is_loopback_host('.localhost')
	assert !is_loopback_host('evil.com')

	// End-to-end check_loopback_dns_rebinding on loopback-bound handler
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv.new_page_table(16, 256, true, true)
	h := new_handler(mut cs, mut pt, ServerOptions{
		host: '127.0.0.1'
	})

	mut ok_hdr := http.new_header()
	ok_hdr.add(.host, '[::1]:8889')
	ok_hdr.add(.origin, 'http://localhost:8889')
	assert h.check_loopback_dns_rebinding(http.Request{
		version: .v1_1
		header:  ok_hdr
	}, '/v1/models')

	mut bad_userinfo := http.new_header()
	bad_userinfo.add(.host, 'localhost:80@evil.com')
	assert !h.check_loopback_dns_rebinding(http.Request{
		version: .v1_1
		header:  bad_userinfo
	}, '/v1/models')

	mut bad_ipv6_origin := http.new_header()
	bad_ipv6_origin.add(.host, '127.0.0.1:8889')
	bad_ipv6_origin.add(.origin, 'http://[::1]evil.com')
	assert !h.check_loopback_dns_rebinding(http.Request{
		version: .v1_1
		header:  bad_ipv6_origin
	}, '/v1/models')
}

fn test_handle_compact_continuation_tool_ctx_mu_concurrent_safety() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		max_seq_len: 512
	})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := new_handler(mut cs, mut pt, ServerOptions{})
	mut h_ptr := &h

	body := '{"session_id":"r2_race_sess","max_context_tokens":200,"trigger_ratio":0.5,"target_ratio":0.25,"keep_recent_turns":1,"messages":[{"role":"system","content":"sys","tokens":20},{"role":"user","content":"u1","tokens":50},{"role":"assistant","content":"a1","tokens":50},{"role":"user","content":"u2","tokens":50},{"role":"assistant","content":"a2","tokens":50}]}'

	mut wg := sync.new_waitgroup()
	wg.add(2)
	spawn fn [mut h_ptr, mut wg] () {
		defer {
			wg.done()
		}
		mut ctx := new_server_tool_context(&config.RuntimeConfig{})
		for i in 0 .. 25 {
			h_ptr.tool_ctx_mu.@lock()
			if i % 2 == 0 {
				h_ptr.tool_ctx = ctx
			} else {
				h_ptr.tool_ctx = unsafe { nil }
			}
			h_ptr.tool_ctx_mu.unlock()
		}
	}()
	spawn fn [mut h_ptr, body, mut wg] () {
		defer {
			wg.done()
		}
		for _ in 0 .. 25 {
			resp := h_ptr.handle_compact_continuation(http.Request{
				method: .post
				url:    '/compact'
				data:   body
			})
			assert resp.status_code == 200
			assert resp.body.contains('"ok":true')
		}
	}()
	wg.wait()
}
