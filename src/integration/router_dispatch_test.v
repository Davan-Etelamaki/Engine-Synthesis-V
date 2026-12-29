// Scope: Regression tests for Round-2 audit fixes in router_dispatch.v and cache_identity_routes.v.
// Targets: is_loopback_host / check_loopback_dns_rebinding authority parsing and
//   handle_compact_continuation synchronization under h.tool_ctx_mu.
// Invariants: userinfo '@' and trailing bracketed IPv6 suffixes never bypass loopback checks,
//   and concurrent /compact requests + tool_ctx updates race cleanly under h.tool_ctx_mu.
module integration

import config
import kv.core
import net.http
import os
import server.http as srv_http
import server.infra
import server.security
import server.web_tools
import sync

fn test_is_loopback_host_rejects_userinfo_and_ipv6_suffix_bypasses() {
	// Valid loopback hosts / origins
	assert srv_http.is_loopback_host('localhost')
	assert srv_http.is_loopback_host('localhost:8080')
	assert srv_http.is_loopback_host('127.0.0.1')
	assert srv_http.is_loopback_host('127.0.0.1:8889')
	assert srv_http.is_loopback_host('http://127.0.0.1:8889')
	assert !srv_http.is_loopback_host('https://sub.localhost:443/path')
	assert srv_http.is_loopback_host('[::1]')
	assert srv_http.is_loopback_host('[::1]:8889')
	assert srv_http.is_loopback_host('http://[::1]:8889/v1/models')
	assert srv_http.is_loopback_host('[::ffff:127.0.0.1]:8080')
	assert srv_http.is_loopback_host('::1')

	// Bypasses MUST be rejected
	assert !srv_http.is_loopback_host('')
	assert !srv_http.is_loopback_host('localhost:80@evil.com')
	assert !srv_http.is_loopback_host('http://localhost:80@evil.com')
	assert !srv_http.is_loopback_host('https://127.0.0.1@evil.com/path')
	assert !srv_http.is_loopback_host('[::1]@evil.com')
	assert !srv_http.is_loopback_host('[::1]evil.com')
	assert !srv_http.is_loopback_host('http://[::1]evil.com/path')
	assert !srv_http.is_loopback_host('[::1]:80evil')
	assert !srv_http.is_loopback_host('[::1]:')
	assert !srv_http.is_loopback_host('[::1]:0')
	assert !srv_http.is_loopback_host('[::1]:70000')
	assert !srv_http.is_loopback_host('[::1')
	assert !srv_http.is_loopback_host('localhost:abc')
	assert !srv_http.is_loopback_host('localhost:')
	assert !srv_http.is_loopback_host('localhost:8080:9090')
	assert !srv_http.is_loopback_host('.localhost')
	assert !srv_http.is_loopback_host('evil.com')

	// End-to-end check_loopback_dns_rebinding on loopback-bound handler
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		host: '127.0.0.1'
	})
	defer { h.close_resources() }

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
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	defer { h.close_resources() }
	mut h_ptr := &h

	body := '{"session_id":"r2_race_sess","max_context_tokens":200,"trigger_ratio":0.5,"target_ratio":0.25,"keep_recent_turns":1,"messages":[{"role":"system","content":"sys","tokens":20},{"role":"user","content":"u1","tokens":50},{"role":"assistant","content":"a1","tokens":50},{"role":"user","content":"u2","tokens":50},{"role":"assistant","content":"a2","tokens":50}]}'

	mut wg := sync.new_waitgroup()
	wg.add(2)
	spawn fn [mut h_ptr, mut wg] () {
		defer {
			wg.done()
		}
		mut ctx := web_tools.new_server_tool_context_with_cfg(&config.RuntimeConfig{}, &web_tools.WebToolsConfig{})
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

fn test_loopback_exact_port_pinning_csrf_and_api_events_sse() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'l21b-test-model'
		api_key:     'l21b-admin-secret'
	})
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		host: '127.0.0.1:8889'
	})
	defer { h.close_resources() }

	// Exact port pinning: matching port succeeds, mismatched port & *.localhost fail.
	mut ok_port_hdr := http.new_header()
	ok_port_hdr.add(.host, '127.0.0.1:8889')
	ok_port_hdr.add(.origin, 'http://localhost:8889')
	assert h.check_loopback_dns_rebinding(http.Request{
		version: .v1_1
		header:  ok_port_hdr
	}, '/admin/hosts')

	mut bad_port_hdr := http.new_header()
	bad_port_hdr.add(.host, '127.0.0.1:9999')
	assert !h.check_loopback_dns_rebinding(http.Request{
		version: .v1_1
		header:  bad_port_hdr
	}, '/admin/hosts')

	mut bad_sub_hdr := http.new_header()
	bad_sub_hdr.add(.host, 'evil.localhost:8889')
	assert !h.check_loopback_dns_rebinding(http.Request{
		version: .v1_1
		header:  bad_sub_hdr
	}, '/admin/hosts')

	// Omitted port on Host header must NOT bypass port pinning when bound to non-80/443 port.
	mut omitted_port_hdr := http.new_header()
	omitted_port_hdr.add(.host, '127.0.0.1')
	assert !h.check_loopback_dns_rebinding(http.Request{
		version: .v1_1
		header:  omitted_port_hdr
	}, '/admin/hosts')

	// SSE frame sanitization strips CR/LF to block frame injection.
	san := infra.format_sse_frame('changed\r\nevent:evil', '{"a":"x\ny\rz"}', 7)
	assert san == 'id: 7\nevent: changed  event:evil\ndata: {"a":"x y z"}\n\n'

	// Mint session cookie via Bearer admin key (must succeed without X-ESV-Write).
	mut admin_hdr := http.new_header()
	admin_hdr.add(.host, '127.0.0.1:8889')
	admin_hdr.set(.authorization, 'Bearer l21b-admin-secret')
	r_sess := h.handle(http.Request{
		method:  .post
		url:     '/admin/session'
		version: .v1_1
		header:  admin_hdr
	})
	assert r_sess.status_code == 200
	cookie := (r_sess.header.get(.set_cookie) or { '' }).all_after('esv_session=').all_before(';')
	assert cookie.len > 32

	// Cookie-authed POST without X-ESV-Write: 1 must fail closed with 403 csrf_header_required.
	mut csrf_miss_hdr := http.new_header()
	csrf_miss_hdr.add(.host, '127.0.0.1:8889')
	csrf_miss_hdr.set(.cookie, 'esv_session=${cookie}')
	csrf_miss_hdr.set(.content_type, 'application/json')
	r_csrf_miss := h.handle(http.Request{
		method:  .post
		url:     '/v1/cache/clear'
		version: .v1_1
		header:  csrf_miss_hdr
		data:    '{}'
	})
	assert r_csrf_miss.status_code == 403
	assert r_csrf_miss.body.contains('csrf_header_required')

	// Bogus API-key header must NOT bypass X-ESV-Write: 1 CSRF guard (A-17).
	mut bogus_key_hdr := http.new_header()
	bogus_key_hdr.add(.host, '127.0.0.1:8889')
	bogus_key_hdr.set(.cookie, 'esv_session=${cookie}')
	bogus_key_hdr.set(.authorization, 'Bearer totally-bogus-key')
	bogus_key_hdr.set(.content_type, 'application/json')
	r_bogus := h.handle(http.Request{
		method:  .post
		url:     '/v1/cache/clear'
		version: .v1_1
		header:  bogus_key_hdr
		data:    '{}'
	})
	assert r_bogus.status_code == 403
	assert r_bogus.body.contains('csrf_header_required')

	// Cookie-authed POST WITH X-ESV-Write: 1 succeeds.
	mut csrf_ok_hdr := http.new_header()
	csrf_ok_hdr.add(.host, '127.0.0.1:8889')
	csrf_ok_hdr.set(.cookie, 'esv_session=${cookie}')
	csrf_ok_hdr.set(.content_type, 'application/json')
	csrf_ok_hdr.add_custom('X-ESV-Write', '1') or { panic(err) }
	r_csrf_ok := h.handle(http.Request{
		method:  .post
		url:     '/v1/cache/clear'
		version: .v1_1
		header:  csrf_ok_hdr
		data:    '{}'
	})
	assert r_csrf_ok.status_code == 200

	// GET /api/events rejects unauthenticated and URL query tokens.
	mut unauth_hdr := http.new_header()
	unauth_hdr.add(.host, '127.0.0.1:8889')
	assert h.handle(http.Request{
		method:  .get
		url:     '/api/events'
		version: .v1_1
		header:  unauth_hdr
	}).status_code == 401
	assert h.handle(http.Request{
		method:  .get
		url:     '/api/events?token=l21b-admin-secret'
		version: .v1_1
		header:  csrf_miss_hdr
	}).status_code == 400
	assert h.handle(http.Request{
		method:  .get
		url:     '/api/events?since=abc'
		version: .v1_1
		header:  csrf_miss_hdr
	}).status_code == 400
	mut bad_lid_hdr := http.new_header()
	bad_lid_hdr.add(.host, '127.0.0.1:8889')
	bad_lid_hdr.set(.cookie, 'esv_session=${cookie}')
	bad_lid_hdr.add_custom('Last-Event-ID', 'not-a-number') or { panic(err) }
	assert h.handle(http.Request{
		method:  .get
		url:     '/api/events'
		version: .v1_1
		header:  bad_lid_hdr
	}).status_code == 400

	// Publish hello/changed/index/degraded contract events and verify SSE framing + headers.
	s0 := admin_event_seq_snapshot(mut h.infra_st)
	_ = infra.publish_admin_event_to(mut h.infra_st.admin_events, 'changed', '{"source":"test"}')
	_ = infra.publish_admin_event_to(mut h.infra_st.admin_events, 'index', '{"count":1}')
	_ = infra.publish_admin_event_to(mut h.infra_st.admin_events, 'degraded', '{"reason":"test"}')
	r_ev := h.handle(http.Request{
		method:  .get
		url:     '/api/events?since=${s0}'
		version: .v1_1
		header:  csrf_miss_hdr
	})
	assert r_ev.status_code == 200
	assert (r_ev.header.get(.content_type) or { '' }).starts_with('text/event-stream')
	assert (r_ev.header.get(.cache_control) or { '' }).contains('no-cache')
	assert (r_ev.header.get_custom('X-Accel-Buffering') or { '' }) == 'no'
	assert r_ev.body.contains('event: hello\n')
	assert r_ev.body.contains('event: changed\n')
	assert r_ev.body.contains('event: index\n')
	assert r_ev.body.contains('event: degraded\n')
	assert r_ev.body.contains(': keep-alive\n\n')

	// Scoped auth: .read key MUST receive 403 insufficient_scope on GET /api/events; .admin succeeds.
	mut sc_store := security.new_scoped_api_key_store()
	sc_store.register_key('rd-ev-key', [security.ApiKeyScope.read], 'rd-ev')
	sc_store.register_key('ad-ev-key', [security.ApiKeyScope.admin], 'ad-ev')
	mut h_sc := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		host:        '127.0.0.1:8889'
		scoped_auth: sc_store
		dry_run:     true
	})
	defer { h_sc.close_resources() }
	mut rd_hdr := http.new_header()
	rd_hdr.add(.host, '127.0.0.1:8889')
	rd_hdr.set(.authorization, 'Bearer rd-ev-key')
	r_rd := h_sc.handle(http.Request{
		method:  .get
		url:     '/api/events'
		version: .v1_1
		header:  rd_hdr
	})
	assert r_rd.status_code == 403
	assert r_rd.body.contains('insufficient_scope')
	mut ad_hdr := http.new_header()
	ad_hdr.add(.host, '127.0.0.1:8889')
	ad_hdr.set(.authorization, 'Bearer ad-ev-key')
	r_ad := h_sc.handle(http.Request{
		method:  .get
		url:     '/api/events'
		version: .v1_1
		header:  ad_hdr
	})
	assert r_ad.status_code == 200

	// /health and /metrics expose owner_loop resilience/identity contract fields without boot_id.
	r_hl := h_sc.handle(http.Request{
		method:  .get
		url:     '/health'
		version: .v1_1
		header:  ad_hdr
	})
	assert r_hl.status_code == 200
	assert r_hl.body.contains('"owner_loop_proc_identity_valid":')
	assert r_hl.body.contains('"owner_loop_proc_start_ticks":')
	assert !r_hl.body.contains('boot_id')
	r_mt := h_sc.handle(http.Request{
		method:  .get
		url:     '/metrics'
		version: .v1_1
		header:  ad_hdr
	})
	assert r_mt.status_code == 200
	assert r_mt.body.contains('es_owner_loop_proc_identity_valid ')

	// /v1/model, /v1/models, and /v1/models/{id} expose Anthropic effort and adaptive thinking flags.
	for route in ['/v1/model', '/v1/models', '/v1/models/l21b-test-model'] {
		r_cap := h_sc.handle(http.Request{
			method:  .get
			url:     route
			version: .v1_1
			header:  ad_hdr
		})
		assert r_cap.status_code == 200, '${route} returned ${r_cap.status_code}'
		assert r_cap.body.contains('"supports_effort":true'), '${route} missing supports_effort'
		assert r_cap.body.contains('"supported_effort_levels":["low","medium","high","xhigh","max"]'), '${route} missing supported_effort_levels'
		assert r_cap.body.contains('"supports_adaptive_thinking":true'), '${route} missing supports_adaptive_thinking'
	}

	// Trailing-slash /v1/messages/ and /v1/v1/messages/ dispatch directly to handle_anthropic_messages.
	for msg_route in ['/v1/messages/', '/v1/v1/messages/'] {
		r_msg := h_sc.handle_route(http.Request{
			method:  .post
			url:     msg_route
			data:    '{}'
			version: .v1_1
			header:  ad_hdr
		}, msg_route, map[string]string{})
		assert r_msg.status_code == 400, '${msg_route} expected 400 from handle_anthropic_messages, got ${r_msg.status_code}'
		assert r_msg.body.contains('messages must be a non-empty array'), '${msg_route} body: ${r_msg.body}'
	}

	// Named 32-char admin.{write,read}_keys enforced with 403 on write by read-only admin key.
	mut cs_adm := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt_adm := core.new_page_table(16, 256, true, true)
	mut h_adm := srv_http.new_handler(mut cs_adm, mut pt_adm, srv_http.ServerOptions{
		host: '127.0.0.1'
	})
	defer { h_adm.close_resources() }
	adm_w := 'admin-write-key-32-chars-minimum!!'
	adm_r := 'admin-read-key-32-chars-minimum!!!'
	h_adm.security_st.token_store.register_named_admin_key('ops-w', adm_w, true) or { panic(err) }
	h_adm.security_st.token_store.register_named_admin_key('ops-r', adm_r, false) or { panic(err) }
	mut hdr_r := http.new_header()
	hdr_r.add(.host, '127.0.0.1:8889')
	hdr_r.set(.authorization, 'Bearer ${adm_r}')
	mut hdr_w := http.new_header()
	hdr_w.add(.host, '127.0.0.1:8889')
	hdr_w.set(.authorization, 'Bearer ${adm_w}')
	assert h_adm.handle(http.Request{ method: .get, url: '/v1/models', version: .v1_1, header: hdr_r }).status_code == 200
	r_ro_wr := h_adm.handle(http.Request{ method: .post, url: '/v1/cache/clear', version: .v1_1, header: hdr_r })
	assert r_ro_wr.status_code == 403 && r_ro_wr.body.contains('insufficient_scope')
	assert h_adm.handle(http.Request{ method: .post, url: '/v1/cache/clear', version: .v1_1, header: hdr_w }).status_code == 200

	// Named admin keys alone must redact unauthenticated /health and allow authenticated reads.
	mut hdr_unauth := http.new_header()
	hdr_unauth.add(.host, '127.0.0.1:8889')
	r_hl_redacted := h_adm.handle(http.Request{ method: .get, url: '/health', version: .v1_1, header: hdr_unauth })
	assert r_hl_redacted.status_code == 200 && r_hl_redacted.body == '{"status":"ok"}'
	r_hl_adm := h_adm.handle(http.Request{ method: .get, url: '/health', version: .v1_1, header: hdr_r })
	assert r_hl_adm.status_code == 200 && r_hl_adm.body.contains('"served_name":')

	// Named admin keys alone must also enforce write-only guard on /api/events.
	r_adm_ev_ro := h_adm.handle(http.Request{ method: .get, url: '/api/events', version: .v1_1, header: hdr_r })
	assert r_adm_ev_ro.status_code == 403 && r_adm_ev_ro.body.contains('insufficient_scope')
	r_adm_ev_wr := h_adm.handle(http.Request{ method: .get, url: '/api/events', version: .v1_1, header: hdr_w })
	assert r_adm_ev_wr.status_code == 200 && r_adm_ev_wr.body.contains('event: hello\n')

	// ESV_RATE_LIMIT_RPS updates dynamically without requiring rate_limit_reset().
	mut rl := security.new_rate_limiter()
	prev_rps := os.getenv('ESV_RATE_LIMIT_RPS')
	defer {
		if prev_rps.len > 0 {
			os.setenv('ESV_RATE_LIMIT_RPS', prev_rps, true)
		} else {
			os.unsetenv('ESV_RATE_LIMIT_RPS')
		}
		srv_http.rate_limit_reset_state(mut rl)
	}
	srv_http.rate_limit_reset_state(mut rl)
	os.unsetenv('ESV_RATE_LIMIT_RPS')
	assert srv_http.rate_limit_allow_client_with_state(mut rl, 'dyn-rps-client', security.parse_rate_limit_rps_int(os.getenv('ESV_RATE_LIMIT_RPS')))
	os.setenv('ESV_RATE_LIMIT_RPS', '1', true)
	assert srv_http.rate_limit_allow_client_with_state(mut rl, 'dyn-rps-client', security.parse_rate_limit_rps_int(os.getenv('ESV_RATE_LIMIT_RPS')))
	assert !srv_http.rate_limit_allow_client_with_state(mut rl, 'dyn-rps-client', security.parse_rate_limit_rps_int(os.getenv('ESV_RATE_LIMIT_RPS')))
	os.unsetenv('ESV_RATE_LIMIT_RPS')
	assert srv_http.rate_limit_allow_client_with_state(mut rl, 'dyn-rps-client', security.parse_rate_limit_rps_int(os.getenv('ESV_RATE_LIMIT_RPS')))

	// Under scoped_auth, /api/events accepts named admin write key and denies named admin read key.
	mut sc_ev := security.new_scoped_api_key_store()
	sc_ev.register_key('ev-read-only-scope-key', [security.ApiKeyScope.read], 'ro')
	mut h_sc_ev := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		host:        '127.0.0.1:8889'
		scoped_auth: sc_ev
	})
	defer { h_sc_ev.close_resources() }
	h_sc_ev.security_st.token_store.register_named_admin_key('ev-w', adm_w, true) or { panic(err) }
	h_sc_ev.security_st.token_store.register_named_admin_key('ev-r', adm_r, false) or { panic(err) }
	r_ev_ro := h_sc_ev.handle(http.Request{ method: .get, url: '/api/events', version: .v1_1, header: hdr_r })
	assert r_ev_ro.status_code == 403 && r_ev_ro.body.contains('insufficient_scope')
	r_ev_wr := h_sc_ev.handle(http.Request{ method: .get, url: '/api/events', version: .v1_1, header: hdr_w })
	assert r_ev_wr.status_code == 200 && r_ev_wr.body.contains('event: hello\n')

	// Ring wraparound emits explicit resync gap event; exact oldest-1 cursor emits no gap.
	s_before_wrap := admin_event_seq_snapshot(mut h_sc_ev.infra_st)
	for i := 0; i < infra.admin_event_ring_cap + 5; i++ {
		_ = infra.publish_admin_event_to(mut h_sc_ev.infra_st.admin_events, 'changed', '{"i":${i}}')
	}
	r_gap := h_sc_ev.handle(http.Request{
		method:  .get
		url:     '/api/events?since=${s_before_wrap}'
		version: .v1_1
		header:  hdr_w
	})
	assert r_gap.status_code == 200
	assert r_gap.body.contains('event: resync\n')
	assert r_gap.body.contains('"gap":true')
	_, oldest_after, _, _ := infra.admin_events_since(mut h_sc_ev.infra_st, 0, false)
	r_no_gap := h_sc_ev.handle(http.Request{
		method:  .get
		url:     '/api/events?since=${oldest_after - 1}'
		version: .v1_1
		header:  hdr_w
	})
	assert r_no_gap.status_code == 200 && !r_no_gap.body.contains('event: resync\n')

	// Integer RateLimiter parsing rejects invalid/negative strings cleanly.
	assert security.parse_rate_limit_rps_int('5') == 5
	assert security.parse_rate_limit_rps_int('0') == 0
	assert security.parse_rate_limit_rps_int('-3') == 0
	assert security.parse_rate_limit_rps_int('1.5') == 0
	assert security.parse_rate_limit_rps_int('abc') == 0
}

fn admin_event_seq_snapshot(mut infra_st infra.ServerInfraState) u64 {
	mut hub := infra_st.admin_events
	hub.mu.@lock()
	defer {
		hub.mu.unlock()
	}
	return hub.seq
}
