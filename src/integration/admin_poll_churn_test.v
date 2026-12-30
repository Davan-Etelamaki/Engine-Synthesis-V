// Regression and proof test for read-only admin polling allocation churn,
// epoch/counter-keyed response cache invalidation, bounded TTL expiry, and
// TCP_NODELAY enforcement on accepted HTTP and SSE sockets.
// Targets: AdminPollCache, Handler.handle, enable_tcp_nodelay, write_sse_headers.
module integration

import config
import kv.core
import net
import net.http
import server.admin
import server.http as srv_http
import server.image_routes
import server.infra
import sys
import sys.telemetry

#include <netinet/tcp.h>
#include <sys/socket.h>

fn C.getsockopt(sockfd i32, level i32, optname i32, optval voidptr, optlen &u32) i32

fn poll_churn_attach_fixtures(mut h srv_http.Handler, mut heat telemetry.ExpertHeatTracker, mut hmap telemetry.ExpertHeatmap) {
	// Populate realistic heavy telemetry state: 128 escaped API monitor records,
	// 32x128 MoE expert heatmap, recent requests, active slots, and NVTX events.
	for i := 0; i < 128; i++ {
		h.infra_st.record_api_monitor(telemetry.ApiMonitorRecord{
			request_id: 'req_"id"\\${i}'
			method:     'GET'
			path:       '/v1/chat/completions?idx=${i}'
			status:     200
			latency_ms: 1.25 + f64(i % 10)
			tokens:     32 + i
			ts_unix:    1700000000 + i
		})
	}
	route_ids := [0, 3, 7, 15, 31, 63, 95, 127]
	for layer := 0; layer < 32; layer++ {
		heat.record_route(layer, route_ids)
		for eid in route_ids {
			hmap.record_route(layer, eid, u64(layer + 1))
		}
	}
	h.admin_st.expert_heat = heat
	h.admin_st.expert_heat_map = hmap
	h.infra_st.expert_heat = heat
	for i := 0; i < 16; i++ {
		h.record_recent_request(128 + i, 64 + i, 12.5, 95.2, 'stop')
	}
	h.sched.stage_prof.nvtx.events << sys.NvtxTraceEvent{
		name: 'forward_step'
	}
	h.sched.stage_prof.nvtx.events << sys.NvtxTraceEvent{
		name: 'moe_dispatch'
	}
	h.sched.stage_prof.nvtx.events << sys.NvtxTraceEvent{
		is_pop: true
	}
	h.sched.stage_prof.nvtx.events << sys.NvtxTraceEvent{
		is_pop: true
	}
	h.refresh_telemetry_snapshot()
}

fn poll_churn_new_handler() (&config.ConfigStore, &srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		port:        18988
		served_name: 'poll-churn-test'
		loop_passes: 1
		max_seq_len: 32768
		page_size:   256
	})
	mut pt := core.new_page_table(64, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run: true
	})
	h.ensure_callbacks_bound()
	return cs, &h
}

fn poll_get(url string) http.Request {
	return http.Request{
		method:  .get
		url:     url
		version: .v1_1
		header:  http.new_header(key: .host, value: '127.0.0.1:18988')
	}
}

fn test_admin_poll_burst_allocation_bounded_under_15_mib() {
	_, mut h := poll_churn_new_handler()
	mut heat := telemetry.new_expert_heat_tracker(32, 128)
	mut hmap := telemetry.new_expert_heatmap(32, 128)
	poll_churn_attach_fixtures(mut h, mut heat, mut hmap)
	defer {
		h.close_resources()
	}
	urls := ['/health', '/metrics', '/metrics?format=json', '/v1/telemetry', '/v1/status',
		'/api/expert-heat']
	// Warm every endpoint once so cache entries are populated.
	for u in urls {
		r := h.handle(poll_get(u))
		assert r.status_code == 200, 'warmup ${u} failed: ${r.status_code}'
	}
	polls := 2000
	limit := u64(15) * 1024 * 1024

	// 1. Measure with default info request logging enabled (captures full handler + structured_log cost).
	gc_info_before := sys.read_host_gc_usage()
	for i := 0; i < polls; i++ {
		u := urls[i % urls.len]
		r := h.handle(poll_get(u))
		assert r.status_code == 200
		assert r.body.len > 0
	}
	gc_info_after := sys.read_host_gc_usage()
	delta_info := if gc_info_after.total_bytes >= gc_info_before.total_bytes {
		gc_info_after.total_bytes - gc_info_before.total_bytes
	} else {
		u64(0)
	}
	eprintln('[poll_churn] 2000 mixed polls (log=info): total_alloc_bytes=${delta_info} (${f64(delta_info) / (1024.0 * 1024.0):.2f} MiB)')

	// 2. Measure the polling handlers + AdminPollCache with per-poll info access logs suppressed.
	infra.configure_structured_log_with_cfg(mut h.infra_st.req_id_state, 'json', 'warn', 'text', false)

	// 3. Measure full h.handle() polling with per-poll info access logs suppressed.
	gc_before := sys.read_host_gc_usage()
	for i := 0; i < polls; i++ {
		u := urls[i % urls.len]
		r := h.handle(poll_get(u))
		assert r.status_code == 200
		assert r.body.len > 0
	}
	gc_after := sys.read_host_gc_usage()
	delta_total := if gc_after.total_bytes >= gc_before.total_bytes {
		gc_after.total_bytes - gc_before.total_bytes
	} else {
		u64(0)
	}
	delta_heap := if gc_after.heap_bytes >= gc_before.heap_bytes {
		gc_after.heap_bytes - gc_before.heap_bytes
	} else {
		u64(0)
	}
	eprintln('[poll_churn] 2000 mixed polls (log=warn): total_alloc_bytes=${delta_total} (${f64(delta_total) / (1024.0 * 1024.0):.2f} MiB) heap_growth_bytes=${delta_heap}')
	$if gcboehm ? {
		assert delta_total < limit, '2000 admin polls allocated ${delta_total} bytes (limit ${limit})'
	}

	// Also assert log=info stays strictly below 15 MiB!
	$if gcboehm ? {
		assert delta_info < limit, '2000 admin polls (log=info) allocated ${delta_info} bytes (limit ${limit})'
	}

	// 3. Concentrated 2000-poll burst on /v1/telemetry + /metrics.
	heavy_urls := ['/v1/telemetry', '/metrics']
	h_before := sys.read_host_gc_usage()
	for i := 0; i < polls; i++ {
		r := h.handle(poll_get(heavy_urls[i & 1]))
		assert r.status_code == 200
	}
	h_after := sys.read_host_gc_usage()
	h_delta := if h_after.total_bytes >= h_before.total_bytes {
		h_after.total_bytes - h_before.total_bytes
	} else {
		u64(0)
	}
	eprintln('[poll_churn] 2000 heavy (/v1/telemetry+/metrics, log=warn): total_alloc_bytes=${h_delta} (${f64(h_delta) / (1024.0 * 1024.0):.2f} MiB)')
	$if gcboehm ? {
		assert h_delta < limit, '2000 heavy polls allocated ${h_delta} bytes (limit ${limit})'
	}
}

fn test_admin_poll_cache_invalidation_and_ttl_expiry() {
	mut cs, mut h := poll_churn_new_handler()
	mut heat := telemetry.new_expert_heat_tracker(32, 128)
	mut hmap := telemetry.new_expert_heatmap(32, 128)
	poll_churn_attach_fixtures(mut h, mut heat, mut hmap)
	defer {
		h.close_resources()
	}
	// Baseline responses populate all cache slots.
	assert h.handle(poll_get('/health')).body.contains('"eager_fallback":false')
	assert h.handle(poll_get('/metrics')).body.contains('es_eager_fallback 0\n')
	assert h.handle(poll_get('/metrics?format=json')).body.contains('"requests_total":0')
	assert h.handle(poll_get('/v1/telemetry')).body.contains('"requests_total":0')
	assert h.handle(poll_get('/v1/status')).body.contains('"requests_total":0')
	assert h.handle(poll_get('/api/expert-heat')).body.contains('"total_routes":')

	// 1. Pre-publish_snapshot_locked() skew: key and body read the same snapshot (no drift).
	h.metrics.mu.@lock()
	h.metrics.requests_total = 42
	h.metrics.mu.unlock()
	assert h.handle(poll_get('/metrics?format=json')).body.contains('"requests_total":0')
	h.metrics.mu.@lock()
	h.metrics.publish_snapshot_locked()
	h.metrics.mu.unlock()
	assert h.handle(poll_get('/metrics?format=json')).body.contains('"requests_total":42')
	assert h.handle(poll_get('/v1/telemetry')).body.contains('"requests_total":42')
	assert h.handle(poll_get('/v1/status')).body.contains('"requests_total":42')

	// 2. Direct TelemetrySnapshotBus publish (without tel_epoch bump) immediately invalidates via seq.
	prev_seq := h.infra_st.tel_bus.seq()
	h.sched.recovery.eager_fallback = true
	admin.refresh_telemetry_bus_from_refs(mut h.infra_st.tel_bus, h.sched, cs)
	assert h.infra_st.tel_bus.seq() > prev_seq
	assert h.handle(poll_get('/health')).body.contains('"eager_fallback":true')
	assert h.handle(poll_get('/metrics')).body.contains('es_eager_fallback 1\n')
	h.sched.recovery.eager_fallback = false
	h.refresh_telemetry_snapshot()
	assert h.handle(poll_get('/health')).body.contains('"eager_fallback":false')

	// 3. Config epoch bump immediately invalidates /health, /metrics, /v1/telemetry, /v1/status.
	ep := cs.set_knob('loop_passes', '2') or { panic(err) }
	assert h.handle(poll_get('/health')).body.contains('"epoch":${ep}')
	assert h.handle(poll_get('/metrics')).body.contains('es_config_epoch ${ep}\n')
	assert h.handle(poll_get('/v1/telemetry')).body.contains('"epoch":${ep}')
	assert h.handle(poll_get('/v1/status')).body.contains('"epoch":${ep}')

	// 4. vLLM histogram observation immediately invalidates /metrics.
	h.admin_st.p3_state.observe_vllm_latency(0.05, 0.01)
	assert h.handle(poll_get('/metrics')).body.contains('vllm:time_to_first_token_seconds_count 1\n')

	// 5. Expert heat layer=0 uniform-ratio (same route_ids keeps entropy identical),
	//    layer>0, and expert_heat_map-only updates invalidate immediately.
	eh_base := h.handle(poll_get('/api/expert-heat')).body
	eh_v0 := h.admin_st.expert_heat.version()
	h.admin_st.expert_heat.record_route(0, [0, 3, 7, 15, 31, 63, 95, 127])
	assert h.admin_st.expert_heat.version() == eh_v0 + 1
	eh_l0 := h.handle(poll_get('/api/expert-heat')).body
	assert eh_l0 != eh_base
	h.admin_st.expert_heat.record_route(3, [1, 2, 4, 5])
	eh_l3 := h.handle(poll_get('/api/expert-heat')).body
	assert eh_l3 != eh_l0
	hm_v0 := h.admin_st.expert_heat_map.version()
	assert h.admin_st.expert_heat_map.record_route(2, 7, 10)
	assert h.admin_st.expert_heat_map.version() == hm_v0 + 1
	eh_hm := h.handle(poll_get('/api/expert-heat')).body
	assert eh_hm != eh_l3

	// 6. image_engine health_version and owner_loop resilience_stats_version getters stay monotonic.
	img_v0 := image_routes.image_engine_health_version(mut h.image_st)
	image_routes.update_image_health_snapshot_locked(h.image_st.image_state)
	assert image_routes.image_engine_health_version(mut h.image_st) == img_v0 + 1
	assert h.owner != unsafe { nil }
	owner_v := h.owner.resilience_stats_version()
	owner_snap_v := h.owner.resilience_stats_snapshot().version
	assert owner_v <= owner_snap_v

	// 7. Distinct X-Request-Id and allowlisted vs non-allowlisted Origin headers
	//    are preserved across cached /health hits with zero cross-request leakage.
	prev_tcfg := h.infra_st.transport_cfg
	h.infra_st.transport_cfg = infra.TransportConfig{
		...prev_tcfg
		cors_origin: 'http://127.0.0.1:3000'
	}
	defer {
		h.infra_st.transport_cfg = prev_tcfg
	}
	mut hdr_a := http.new_header(key: .host, value: '127.0.0.1:18988')
	hdr_a.add_custom('X-Request-Id', 'rid-alpha') or { panic(err) }
	hdr_a.add(.origin, 'http://127.0.0.1:3000')
	mut hdr_b := http.new_header(key: .host, value: '127.0.0.1:18988')
	hdr_b.add_custom('X-Request-Id', 'rid-beta') or { panic(err) }
	hdr_b.add(.origin, 'http://localhost:3001')
	ra := h.handle(http.Request{ method: .get, url: '/health', version: .v1_1, header: hdr_a })
	rb := h.handle(http.Request{ method: .get, url: '/health', version: .v1_1, header: hdr_b })
	assert ra.status_code == 200 && rb.status_code == 200
	assert (ra.header.get_custom('X-Request-Id') or { '' }) == 'rid-alpha'
	assert (rb.header.get_custom('X-Request-Id') or { '' }) == 'rid-beta'
	assert (ra.header.get(.access_control_allow_origin) or { '' }) == 'http://127.0.0.1:3000'
	assert (ra.header.get(.vary) or { '' }) == 'Origin'
	assert (rb.header.get(.access_control_allow_origin) or { '' }) == ''
	assert ra.body == rb.body

	// 8. Method guards, unauth vs auth /health isolation, and deterministic TTL/backward-ts checks.
	assert h.handle(http.Request{ method: .head, url: '/metrics', version: .v1_1 }).status_code == 200
	assert h.handle(http.Request{ method: .post, url: '/v1/telemetry', version: .v1_1 }).status_code == 405
	assert h.handle(http.Request{ method: .post, url: '/v1/status', version: .v1_1 }).status_code == 405
	assert h.handle(http.Request{ method: .post, url: '/api/expert-heat', version: .v1_1 }).status_code == 405

	mut cs_auth := config.new_config_store(config.RuntimeConfig{
		port:        18989
		served_name: 'poll-auth-test'
		api_key:     'poll-secret-key'
		max_seq_len: 32768
		page_size:   256
	})
	mut pt_auth := core.new_page_table(64, 256, true, true)
	mut h_auth := srv_http.new_handler(mut cs_auth, mut pt_auth, srv_http.ServerOptions{
		dry_run: true
		api_key: 'poll-secret-key'
	})
	defer {
		h_auth.close_resources()
	}
	unauth_1 := h_auth.handle(poll_get('/health'))
	assert unauth_1.status_code == 200 && unauth_1.body == '{"status":"ok"}'
	mut auth_hdr := http.new_header(key: .host, value: '127.0.0.1:18989')
	auth_hdr.add_custom('X-API-Key', 'poll-secret-key') or { panic(err) }
	authed_r := h_auth.handle(http.Request{ method: .get, url: '/health', version: .v1_1, header: auth_hdr })
	assert authed_r.status_code == 200 && authed_r.body.contains('"served_name":"poll-auth-test"')
	unauth_2 := h_auth.handle(poll_get('/health'))
	assert unauth_2.status_code == 200 && unauth_2.body == '{"status":"ok"}'

	mut cache := admin.new_admin_poll_cache()
	cache.bump_telemetry_epoch()
	t0 := u64(1_000_000_000)
	cache.put(0, 77, t0, '{"v":2}')
	cache.put(0, 77, t0 - 1, '{"v":1}')
	assert (cache.get(0, 77, t0 + admin.admin_poll_cache_ttl_ns - 1,
		admin.admin_poll_cache_ttl_ns) or { '' }) == '{"v":2}'
	assert cache.get(0, 77, t0 + admin.admin_poll_cache_ttl_ns,
		admin.admin_poll_cache_ttl_ns) == none
	assert cache.get(0, 78, t0 + 1, admin.admin_poll_cache_ttl_ns) == none
}

fn test_tcp_nodelay_enabled_on_loopback_http_and_sse_sockets() {
	// Nil and negative fds must fail closed safely without crashing.
	infra.enable_tcp_nodelay(unsafe { nil })
	bad_conn := net.TcpConn{
		handle: -1
	}
	infra.enable_tcp_nodelay(&bad_conn)

	// Real loopback pair verifies TCP_NODELAY transitions 0 -> 1 on enable_tcp_nodelay.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		listener.close() or { eprintln('[test] warn=listener_close err=${err}') }
	}
	addr := listener.addr() or { panic(err) }
	port := addr.port() or { panic(err) }
	mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		cli.close() or { eprintln('[test] warn=cli_close err=${err}') }
	}
	mut srv := listener.accept() or { panic(err) }
	defer {
		srv.close() or { eprintln('[test] warn=srv_close err=${err}') }
	}
	// Explicitly clear TCP_NODELAY first so the 0 -> 1 proof is non-vacuous
	// (V's net.listen_tcp/accept may enable TCP_NODELAY by default).
	assert sys.setsockopt_int(srv.handle, sys.ipproto_tcp, sys.tcp_nodelay, 0) == 0
	mut pre_opt := i32(-1)
	mut pre_len := u32(sizeof(i32))
	pre_rc := C.getsockopt(i32(srv.handle), i32(sys.ipproto_tcp), i32(sys.tcp_nodelay), &pre_opt, &pre_len)
	assert pre_rc == 0 && pre_opt == 0, 'expected TCP_NODELAY=0 before enable_tcp_nodelay, rc=${pre_rc} opt=${pre_opt}'
	infra.enable_tcp_nodelay(srv)
	mut opt := i32(0)
	mut opt_len := u32(sizeof(i32))
	rc := C.getsockopt(i32(srv.handle), i32(sys.ipproto_tcp), i32(sys.tcp_nodelay), &opt, &opt_len)
	assert rc == 0, 'getsockopt TCP_NODELAY failed'
	assert opt == 1, 'expected TCP_NODELAY=1 after enable_tcp_nodelay, got ${opt}'

	// Second real loopback pair verifies write_sse_headers transitions TCP_NODELAY 0 -> 1.
	mut cli2 := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		cli2.close() or { eprintln('[test] warn=cli2_close err=${err}') }
	}
	mut srv2 := listener.accept() or { panic(err) }
	defer {
		srv2.close() or { eprintln('[test] warn=srv2_close err=${err}') }
	}
	assert sys.setsockopt_int(srv2.handle, sys.ipproto_tcp, sys.tcp_nodelay, 0) == 0
	mut pre_opt2 := i32(-1)
	mut pre_len2 := u32(sizeof(i32))
	pre_rc2 := C.getsockopt(i32(srv2.handle), i32(sys.ipproto_tcp), i32(sys.tcp_nodelay), &pre_opt2, &pre_len2)
	assert pre_rc2 == 0 && pre_opt2 == 0, 'expected TCP_NODELAY=0 before write_sse_headers, rc=${pre_rc2} opt=${pre_opt2}'
	mut box := infra.RequestIdStateBox{}
	infra.write_sse_headers(&box, mut srv2) or { panic(err) }
	mut opt2 := i32(0)
	mut opt_len2 := u32(sizeof(i32))
	rc2 := C.getsockopt(i32(srv2.handle), i32(sys.ipproto_tcp), i32(sys.tcp_nodelay), &opt2, &opt_len2)
	assert rc2 == 0 && opt2 == 1, 'expected TCP_NODELAY=1 after write_sse_headers, rc=${rc2} opt=${opt2}'
	mut buf := []u8{len: 256}
	n := cli2.read(mut buf) or { panic(err) }
	assert buf[..n].bytestr().contains('text/event-stream')
}
