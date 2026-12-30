// Scope: Unit, backpressure, HTTP route, and Admin UI DOM/wire contract tests for live_trace.v.
// Targets: LiveTraceCollector (lazy interning, 3-state chunk pool, all/recent snapshots),
//          GET /v1/admin/trace/activity, GET /v1/admin/trace/treemap, and web/admin.{html,js}.
// Invariants: bounded capacity with atomic dropped_events (no panics/OOM), exact window filtering,
//             admin auth scope, graceful absent-treemap 200 JSON, and 100% DOM ID/layer parity.
module integration

import config
import json2
import kv.core
import net.http
import os
import server.http as srv_http
import server.infra
import server.security

fn lt_new_handler(api_key string) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'lt-test-model'
		api_key:           api_key
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run: true
	})
	return cs, h
}

fn lt_req(method http.Method, url string, api_key string) http.Request {
	mut hdr := http.new_header()
	if api_key.len > 0 {
		hdr.set(.authorization, 'Bearer ${api_key}')
	}
	return http.Request{
		method: method
		url:    url
		header: hdr
	}
}

fn test_live_trace_lazy_interning_idempotency_and_capacity_overflow() {
	mut c := infra.new_live_trace_collector_with_caps(4, 4, 8)
	assert c.intern_symbol('', 'empty_kind') == -1
	assert c.intern_symbol('route', '   ') == -1

	id0 := c.intern_symbol('route', 'GET /health')
	id1 := c.intern_symbol('image_op', 'tone.exposure')
	id2 := c.intern_symbol('agent_tool', 'list_assets')
	id3 := c.intern_symbol('diffusion_stage', 'denoise_step')
	assert id0 == 0
	assert id1 == 1
	assert id2 == 2
	assert id3 == 3

	// Idempotent re-interning returns exact same dense IDs.
	assert c.intern_symbol('route', 'GET /health') == id0
	assert c.intern_symbol('image_op', 'tone.exposure') == id1
	assert c.intern_symbol('agent_tool', 'list_assets') == id2

	// Overflow beyond max_symbols (4) fails closed with -1 and increments dropped_events on record.
	assert c.intern_symbol('llm_stage', 'prefill_overflow') == -1
	assert !c.record_hit_at('llm_stage', 'prefill_overflow', 1_000_000)
	assert !c.record_hit_at('llm_stage', 'decode_overflow', 1_000_001)
	snap := c.snapshot_activity_at('all', 60_000, 1_000_010)
	assert snap.total_symbols == 4
	assert snap.dropped_events == 2
}

fn test_live_trace_chunk_pool_backpressure_and_drain_recovery() {
	// 2 chunks x 3 slots = 6 total buffered encounters before auto-drain kicks in.
	mut c := infra.new_live_trace_collector_with_caps(16, 2, 3)
	for i in 0 .. 6 {
		ok := c.record_hit_at('route', 'GET /v1/models', 500_000 + i64(i))
		assert ok, 'hit ${i} should fit in bounded 2x3 chunk pool'
	}
	// When drain_mu is held (concurrent drain in progress), hits drop atomically without blocking.
	c.drain_mu.@lock()
	assert !c.record_hit_at('route', 'GET /v1/models', 500_010)
	assert !c.record_hit_at('route', 'GET /v1/models', 500_011)
	c.drain_mu.unlock()

	// When drain_mu is free, 7th+ hits auto-drain full chunks so chunks never stay saturated.
	assert c.record_hit_at('route', 'GET /v1/models', 500_012)
	assert c.record_hit_at('route', 'GET /v1/models', 500_013)

	snap1 := c.snapshot_activity_at('all', 60_000, 500_100)
	assert snap1.total_hits == 8
	assert snap1.dropped_events == 2
	assert snap1.entries.len == 1
	assert snap1.entries[0].hits == 8

	// After drain, chunks reset to empty and new hits are accepted cleanly.
	assert c.record_hit_at('route', 'GET /v1/models', 500_200)
	snap2 := c.snapshot_activity_at('all', 60_000, 500_250)
	assert snap2.total_hits == 9
	assert snap2.dropped_events == 2
}

fn test_live_trace_all_vs_recent_window_filtering() {
	mut c := infra.new_live_trace_collector_with_caps(32, 4, 16)
	now_ms := i64(2_000_000)
	assert c.record_hit_at('route', 'GET /old', now_ms - 120_000)
	assert c.record_hit_at('image_op', 'tone.contrast', now_ms - 10_000)
	assert c.record_hit_at('image_op', 'tone.contrast', now_ms - 5_000)
	assert c.record_hit_at('agent_tool', 'apply_ops', now_ms - 1_000)

	all_snap := c.snapshot_activity_at('all', 60_000, now_ms)
	assert all_snap.mode == 'all'
	assert all_snap.total_symbols == 3
	assert all_snap.total_hits == 4
	assert all_snap.entries.len == 3

	mut old_active := true
	mut contrast_hits := i64(0)
	for e in all_snap.entries {
		if e.name == 'GET /old' {
			old_active = e.active_recent
		}
		if e.name == 'tone.contrast' {
			contrast_hits = e.hits
			assert e.active_recent
		}
	}
	assert !old_active, 'stale symbol outside 60s window must have active_recent == false'
	assert contrast_hits == 2

	recent_snap := c.snapshot_activity_at('recent', 60_000, now_ms)
	assert recent_snap.mode == 'recent'
	assert recent_snap.entries.len == 2
	for e in recent_snap.entries {
		assert e.active_recent
		assert e.name != 'GET /old'
	}
}

fn test_live_trace_http_routes_auth_and_treemap_overlay() {
	// Verify admin auth scope for both new routes.
	assert security.required_scope_for_route('GET', '/v1/admin/trace/activity') == .admin
	assert security.required_scope_for_route('GET', '/v1/admin/trace/treemap') == .admin

	secret := 'lt-admin-secret-key'
	_, mut h_auth := lt_new_handler(secret)
	defer { h_auth.close_resources() }
	assert h_auth.handle(lt_req(.get, '/v1/admin/trace/activity', '')).status_code == 401
	assert h_auth.handle(lt_req(.get, '/v1/admin/trace/treemap', '')).status_code == 401

	// Authenticated GET /ping populates a real route hit in the global tracer.
	r_ping := h_auth.handle(lt_req(.get, '/ping', secret))
	assert r_ping.status_code == 200

	// Method guard: POST -> 405.
	assert h_auth.handle(lt_req(.post, '/v1/admin/trace/activity', secret)).status_code == 405
	assert h_auth.handle(lt_req(.post, '/v1/admin/trace/treemap', secret)).status_code == 405

	// GET /v1/admin/trace/activity returns valid JSON with expected fields and real hits.
	r_act := h_auth.handle(lt_req(.get, '/v1/admin/trace/activity?mode=all&window_ms=60000',
		secret))
	assert r_act.status_code == 200
	act_obj := infra.decode_json_object(r_act.body) or { panic('invalid activity JSON: ${err}') }
	assert act_obj['mode'] or { json2.Any('') }.str() == 'all'
	assert act_obj['window_ms'] or { json2.Any(0) }.i64() == 60_000
	assert act_obj['total_symbols'] or { json2.Any(0) }.int() >= 1
	assert act_obj['total_hits'] or { json2.Any(0) }.i64() >= 1
	assert 'dropped_events' in act_obj
	entries := (act_obj['entries'] or { json2.Any([]json2.Any{}) }).as_array()
	assert entries.len >= 1

	// GET /v1/admin/trace/treemap never 500s even when treemap JSON is absent.
	r_tm := h_auth.handle(lt_req(.get, '/v1/admin/trace/treemap?mode=recent&window_ms=30000',
		secret))
	assert r_tm.status_code == 200
	tm_obj := infra.decode_json_object(r_tm.body) or { panic('invalid treemap JSON: ${err}') }
	assert 'available' in tm_obj
	assert 'nodes' in tm_obj

	// Verify graceful absent response and live overlay against a real temp treemap JSON file.
	mut c := infra.new_live_trace_collector_with_caps(32, 4, 16)
	c.record_hit('route', 'GET /v1/models')
	absent_json := infra.build_trace_treemap_json(mut c, '/tmp/nonexistent_esv_treemap_999999.json',
		'all', 60_000)
	absent_obj := infra.decode_json_object(absent_json) or { panic('bad absent json: ${err}') }
	assert absent_obj['available'] or { json2.Any(true) }.bool() == false
	assert absent_obj['reason'] or { json2.Any('') }.str() == 'treemap_not_generated'

	tmp_path := os.join_path(os.temp_dir(), 'esv_live_trace_treemap_test_${os.getpid()}.json')
	defer {
		os.rm(tmp_path) or {}
	}
	os.write_file(tmp_path, '{"nodes":[{"id":"n1","name":"GET /v1/models","kind":"route","module":"server","loc":42,"cc":5,"line_cov_pct":91.5,"branch_cov_pct":80.0,"suites":["unit","e2e"],"is_surface":true}]}') or {
		panic('write temp treemap failed: ${err}')
	}
	ov_json := infra.build_trace_treemap_json(mut c, tmp_path, 'all', 60_000)
	ov_obj := infra.decode_json_object(ov_json) or { panic('bad overlay json: ${err}') }
	assert ov_obj['available'] or { json2.Any(false) }.bool() == true
	ov_nodes := (ov_obj['nodes'] or { json2.Any([]json2.Any{}) }).as_array()
	assert ov_nodes.len == 1
	n0 := ov_nodes[0].as_map()
	assert n0['hits'] or { json2.Any(0) }.i64() == 1
	assert n0['active_recent'] or { json2.Any(false) }.bool() == true
}

fn lt_read_admin_html() string {
	mut parts := [os.read_file('web/admin.html') or { panic('read web/admin.html failed: ${err}') }]
	mut partials := os.walk_ext('web/admin/partials', '.html')
	partials.sort()
	assert partials.len > 0, 'no admin html partials found under web/admin/partials'
	for p in partials {
		parts << os.read_file(p) or { panic('read ${p} failed: ${err}') }
	}
	return parts.join('\n')
}

fn lt_read_admin_js() string {
	mut files := os.walk_ext('web/admin/js', '.js')
	files.sort()
	assert files.len > 0, 'no admin js modules found under web/admin/js'
	mut parts := []string{cap: files.len}
	for f in files {
		parts << os.read_file(f) or { panic('read ${f} failed: ${err}') }
	}
	return parts.join('\n')
}

fn test_live_trace_admin_ui_dom_and_wire_contract() {
	html := lt_read_admin_html()
	js := lt_read_admin_js()

	// 1. Every trace_tm_* getElementById(...) in web/admin/js/**/*.js must exist verbatim in web/admin.html + partials.
	marker := "getElementById('trace_tm_"
	mut pos := 0
	mut checked := 0
	for {
		idx := js.index_after(marker, pos) or { break }
		id_start := idx + "getElementById('".len
		id_end := js.index_after("'", id_start) or { break }
		dom_id := js[id_start..id_end]
		assert html.contains('id="${dom_id}"'), 'missing DOM id="${dom_id}" in web/admin.html or partials'
		checked++
		pos = id_end + 1
	}
	assert checked >= 8, 'expected >= 8 trace_tm_* DOM lookups in web/admin/js/**/*.js, got ${checked}'

	// 2. All 4 layered SVG groups must exist in both HTML and JS.
	for layer in ['tm-base', 'tm-surface', 'tm-hover', 'tm-pulse'] {
		assert html.contains('class="${layer}"'), 'missing SVG layer ${layer} in web/admin.html or partials'
		assert js.contains('g.${layer}'), 'missing SVG layer selector g.${layer} in web/admin/js/**/*.js'
	}

	// 3. Coalesced single-flight poller + slow-render guard + AbortController must be present.
	assert js.contains('pendingTrigger')
	assert js.contains('AbortController')
	assert js.contains('performance.now()')
	assert js.contains('/v1/admin/trace/activity')
	assert js.contains('/v1/admin/trace/treemap')

	// 4. Zero duplicate id="..." attributes across web/admin.html + partials.
	mut seen_ids := map[string]bool{}
	mut hpos := 0
	for {
		idx := html.index_after(' id="', hpos) or { break }
		vstart := idx + 5
		vend := html.index_after('"', vstart) or { break }
		id_val := html[vstart..vend]
		assert id_val !in seen_ids, 'duplicate HTML id="${id_val}" in web/admin.html or partials'
		seen_ids[id_val] = true
		hpos = vend + 1
	}
}

fn lt_post_json(url string, api_key string, body string) http.Request {
	mut hdr := http.new_header()
	hdr.set(.content_type, 'application/json')
	if api_key.len > 0 {
		hdr.set(.authorization, 'Bearer ${api_key}')
	}
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   body
	}
}

fn test_live_trace_short_span_rewinding_and_disabled_fast_path() {
	mut c := infra.new_live_trace_collector_with_caps(32, 4, 16)
	sid, _ := c.span_enter('route', 'GET /fast', u64(7))
	assert sid >= 0

	// Sub-threshold spans (< 5000 ns) are rewound and omitted from the ring.
	assert !c.span_record_window(sid, u64(7), u64(10_000), u64(10_500))
	assert !c.span_record_window(sid, u64(7), u64(20_000), u64(24_999))
	assert c.snapshot_spans().len == 0

	// Spans >= 5000 ns are retained in the ring.
	assert c.span_record_window(sid, u64(7), u64(30_000), u64(35_000))
	assert c.span_record_window(sid, u64(7), u64(40_000), u64(65_000))
	spans := c.snapshot_spans()
	assert spans.len == 2
	assert spans[0].duration_ns == 5_000
	assert spans[1].duration_ns == 25_000

	tog := infra.decode_json_object(c.toggle_state_json()) or { panic('bad toggle json: ${err}') }
	assert tog['enabled'] or { json2.Any(false) }.bool() == true
	assert tog['rewind_threshold_ns'] or { json2.Any(0) }.i64() == 5_000
	assert tog['rewound_spans'] or { json2.Any(0) }.i64() == 2

	// Disabled fast-path returns (-1, 0) immediately without recording.
	c.spans_enabled = 0
	dis_id, dis_start := c.span_enter('route', 'GET /disabled', u64(7))
	assert dis_id == -1
	assert dis_start == 0
}

fn test_live_trace_account_percentiles_and_exports() {
	mut c := infra.new_live_trace_collector_with_caps(32, 4, 16)
	c.rewind_threshold_ns = 0
	sid, _ := c.span_enter('route', 'GET /v1/models', u64(42))
	sid2, _ := c.span_enter('image_op', 'tone.exposure', u64(42))
	assert sid >= 0 && sid2 >= 0

	// Record 100 exact spans from 10us..1000us (step 10us) for deterministic p50/p90/p99.
	for i in 1 .. 101 {
		dur_ns := u64(i) * u64(10_000)
		start := u64(1_000_000) + u64(i) * u64(1_000_000)
		assert c.span_record_window(sid, u64(42), start, start + dur_ns)
	}
	assert c.span_record_window(sid2, u64(42), u64(200_000_000), u64(200_050_000))

	acc_json := c.build_account_json('p99', 10)
	acc := infra.decode_json_object(acc_json) or { panic('bad account json: ${err}') }
	assert acc['total_spans'] or { json2.Any(0) }.int() == 101
	ovh := acc['trace_overhead_ns_per_event'] or { json2.Any(-1) }.i64()
	assert ovh >= 0 && ovh < 1_000_000
	assert acc['wall_window_ns'] or { json2.Any(-1) }.i64() == 198_050_000
	assert acc['attributed_ns'] or { json2.Any(-1) }.i64() == 50_550_000
	assert acc['unattributed_ns'] or { json2.Any(-1) }.i64() == 147_500_000
	assert (acc['attributed_ns'] or { json2.Any(0) }.i64() + acc['unattributed_ns'] or {
		json2.Any(0)
	}.i64()) == acc['wall_window_ns'] or { json2.Any(-1) }.i64()
	tog_ovh := infra.decode_json_object(c.toggle_state_json()) or {
		panic('bad toggle json: ${err}')
	}
	assert tog_ovh['trace_overhead_ns_per_event'] or { json2.Any(-1) }.i64() == ovh

	// Overlapping and gapped spans reconcile wall_window_ns without double-counting or underflow.
	mut co := infra.new_live_trace_collector_with_caps(8, 2, 4)
	co.rewind_threshold_ns = 0
	osid, _ := co.span_enter('route', 'overlap', u64(1))
	assert co.span_record_window(osid, u64(1), u64(1_000), u64(5_000))
	assert co.span_record_window(osid, u64(2), u64(3_000), u64(8_000))
	co_acc1 := infra.decode_json_object(co.build_account_json('p99', 5)) or {
		panic('bad overlap account json: ${err}')
	}
	assert co_acc1['wall_window_ns'] or { json2.Any(-1) }.i64() == 7_000
	assert co_acc1['attributed_ns'] or { json2.Any(-1) }.i64() == 7_000
	assert co_acc1['unattributed_ns'] or { json2.Any(-1) }.i64() == 0
	assert co.span_record_window(osid, u64(1), u64(10_000), u64(13_000))
	co_acc2 := infra.decode_json_object(co.build_account_json('p99', 5)) or {
		panic('bad gap account json: ${err}')
	}
	assert co_acc2['wall_window_ns'] or { json2.Any(-1) }.i64() == 12_000
	assert co_acc2['attributed_ns'] or { json2.Any(-1) }.i64() == 10_000
	assert co_acc2['unattributed_ns'] or { json2.Any(-1) }.i64() == 2_000

	// Empty spans collector reconciles to zero without underflow.
	mut ce := infra.new_live_trace_collector_with_caps(8, 2, 4)
	ce_acc := infra.decode_json_object(ce.build_account_json('p99', 5)) or {
		panic('bad empty account json: ${err}')
	}
	assert ce_acc['wall_window_ns'] or { json2.Any(-1) }.i64() == 0
	assert ce_acc['attributed_ns'] or { json2.Any(-1) }.i64() == 0
	assert ce_acc['unattributed_ns'] or { json2.Any(-1) }.i64() == 0

	// Nested spans and inverted windows reconcile cleanly.
	mut cn := infra.new_live_trace_collector_with_caps(8, 2, 4)
	cn.rewind_threshold_ns = 0
	nsid, _ := cn.span_enter('route', 'nested', u64(1))
	assert cn.span_record_window(nsid, u64(1), u64(1_000), u64(10_000))
	assert cn.span_record_window(nsid, u64(2), u64(3_000), u64(6_000))
	cn_acc := infra.decode_json_object(cn.build_account_json('p99', 5)) or {
		panic('bad nested account json: ${err}')
	}
	assert cn_acc['wall_window_ns'] or { json2.Any(-1) }.i64() == 9_000
	assert cn_acc['attributed_ns'] or { json2.Any(-1) }.i64() == 9_000
	assert cn_acc['unattributed_ns'] or { json2.Any(-1) }.i64() == 0
	mut ci := infra.new_live_trace_collector_with_caps(8, 2, 4)
	ci.rewind_threshold_ns = 0
	isid, _ := ci.span_enter('route', 'inverted', u64(1))
	assert ci.span_record_window(isid, u64(1), u64(10_000), u64(5_000))
	ci_acc := infra.decode_json_object(ci.build_account_json('p99', 5)) or {
		panic('bad inverted account json: ${err}')
	}
	assert ci_acc['wall_window_ns'] or { json2.Any(-1) }.i64() == 0
	assert ci_acc['attributed_ns'] or { json2.Any(-1) }.i64() == 0
	assert ci_acc['unattributed_ns'] or { json2.Any(-1) }.i64() == 0

	rows := (acc['rows'] or { json2.Any([]json2.Any{}) }).as_array()
	assert rows.len == 2
	r0 := rows[0].as_map()
	assert r0['name'] or { json2.Any('') }.str() == 'GET /v1/models'
	assert r0['count'] or { json2.Any(0) }.int() == 100
	assert r0['min_us'] or { json2.Any(0.0) }.f64() == 10.0
	assert r0['med_us'] or { json2.Any(0.0) }.f64() == 500.0
	assert r0['p90_us'] or { json2.Any(0.0) }.f64() == 900.0
	assert r0['p99_us'] or { json2.Any(0.0) }.f64() == 990.0
	assert r0['max_us'] or { json2.Any(0.0) }.f64() == 1000.0
	assert r0['sum_us'] or { json2.Any(0.0) }.f64() == 50500.0

	// Trace Event JSON export with deduplicated stackFrames.
	te_json := c.build_trace_event_export_json()
	te := infra.decode_json_object(te_json) or { panic('bad trace_event json: ${err}') }
	assert te['displayTimeUnit'] or { json2.Any('') }.str() == 'ns'
	events := (te['traceEvents'] or { json2.Any([]json2.Any{}) }).as_array()
	assert events.len == 101
	frames := (te['stackFrames'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert frames.len == 2

	// Folded stack export.
	folded := c.build_folded_export_text()
	assert folded.contains('thread_42;route:GET_/v1/models 50500\n')
	assert folded.contains('thread_42;image_op:tone.exposure 50\n')
}

fn test_live_trace_flight_recorder_http_routes() {
	assert security.required_scope_for_route('GET', '/v1/admin/trace/account') == .admin
	assert security.required_scope_for_route('GET', '/v1/admin/trace/export') == .admin
	assert security.required_scope_for_route('POST', '/v1/admin/trace/toggle') == .admin

	secret := 'lt-flight-secret'
	_, mut h := lt_new_handler(secret)
	defer { h.close_resources() }
	assert h.handle(lt_req(.get, '/v1/admin/trace/account', '')).status_code == 401
	assert h.handle(lt_req(.get, '/v1/admin/trace/export?format=folded', '')).status_code == 401
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', '', '{"enabled":false}')).status_code == 401

	// Method guards.
	assert h.handle(lt_post_json('/v1/admin/trace/account', secret, '{}')).status_code == 405
	assert h.handle(lt_post_json('/v1/admin/trace/export', secret, '{}')).status_code == 405
	assert h.handle(lt_req(.get, '/v1/admin/trace/toggle', secret)).status_code == 405

	// Toggle off -> disabled fast-path -> restore enabled + threshold=0 to capture route span.
	r_off := h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"enabled":false,"rewind_threshold_ns":1234}'))
	assert r_off.status_code == 200
	off_obj := infra.decode_json_object(r_off.body) or { panic('bad toggle off: ${err}') }
	assert off_obj['enabled'] or { json2.Any(true) }.bool() == false
	assert off_obj['rewind_threshold_ns'] or { json2.Any(0) }.i64() == 1234

	// Negative threshold rejected with 400.
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"rewind_threshold_ns":-1}')).status_code == 400

	// Re-enable with threshold 0 so /ping span is guaranteed retained, then restore default 5000ns.
	r_on := h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"enabled":true,"rewind_threshold_ns":0}'))
	assert r_on.status_code == 200
	defer {
		h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"enabled":true,"rewind_threshold_ns":5000}'))
	}
	assert h.handle(lt_req(.get, '/ping', secret)).status_code == 200

	r_acc := h.handle(lt_req(.get, '/v1/admin/trace/account?sort=p99&top=30', secret))
	assert r_acc.status_code == 200
	acc_obj := infra.decode_json_object(r_acc.body) or { panic('bad /account json: ${err}') }
	assert acc_obj['total_spans'] or { json2.Any(0) }.int() >= 1

	r_te := h.handle(lt_req(.get, '/v1/admin/trace/export?format=trace_event', secret))
	assert r_te.status_code == 200
	te_obj := infra.decode_json_object(r_te.body) or { panic('bad /export trace_event: ${err}') }
	assert te_obj['displayTimeUnit'] or { json2.Any('') }.str() == 'ns'

	r_fl := h.handle(lt_req(.get, '/v1/admin/trace/export?format=folded', secret))
	assert r_fl.status_code == 200
	assert r_fl.body.contains('route:GET_/ping')

	assert h.handle(lt_req(.get, '/v1/admin/trace/export?format=unknown', secret)).status_code == 400
}

fn test_live_trace_calibration_wraparound_orphan_drop_and_trigger_freeze() {
	mut c := infra.new_live_trace_collector_with_caps(64, 2, 4)
	c.rewind_threshold_ns = 0
	// Pin explicit <tsc, wall> calibration pair and verify wraparound preservation.
	cal_start := infra.LiveTraceCalibrationPoint{
		tsc_ns:  u64(1_000_000)
		wall_ns: u64(1_700_000_000_000_000_000)
	}
	cal_stop := infra.LiveTraceCalibrationPoint{
		tsc_ns:  u64(3_000_000)
		wall_ns: u64(1_700_000_000_002_000_000)
	}
	assert c.pin_calibration_pair(cal_start, cal_stop)
	assert !c.pin_calibration_pair(cal_stop, cal_start)
	sid := c.intern_symbol('route', 'GET /wrap')
	assert sid >= 0
	// Exceed span_cap (4096) and chunk pool (2x4) to force full wraparound.
	wrap_total := c.span_cap + 500
	for i := 0; i < wrap_total; i++ {
		t0 := u64(1_000_000) + u64(i) * u64(100)
		assert c.span_record_window(sid, u64(1), t0, t0 + u64(50))
		_ = c.record_hit_at('route', 'GET /wrap', i64(1_000 + i))
	}
	pinned := c.calibration_pair()
	assert pinned.valid
	assert pinned.start.tsc_ns == cal_start.tsc_ns
	assert pinned.start.wall_ns == cal_start.wall_ns
	assert pinned.stop.tsc_ns == cal_stop.tsc_ns
	assert pinned.stop.wall_ns == cal_stop.wall_ns
	mid_wall, mid_ok := pinned.map_tsc_to_wall_ns(u64(2_000_000))
	assert mid_ok && mid_wall == u64(1_700_000_000_001_000_000)
	_, bad_ok := pinned.map_tsc_to_wall_ns(u64(500_000))
	assert !bad_ok

	// Exact 128-bit mul_div math (>2^53), overflow rejection, flat-slope, and stop < start guards.
	wide_pair := infra.LiveTraceCalibrationPair{
		start: infra.LiveTraceCalibrationPoint{ tsc_ns: u64(100), wall_ns: u64(1000) }
		stop:  infra.LiveTraceCalibrationPoint{ tsc_ns: u64(100) + (u64(1) << 62), wall_ns: u64(1000) + (u64(1) << 61) }
		valid: true
	}
	w_mid, w_ok := wide_pair.map_tsc_to_wall_ns(u64(100) + (u64(1) << 61) + u64(2))
	assert w_ok && w_mid == u64(1000) + (u64(1) << 60) + u64(1)
	ov_pair := infra.LiveTraceCalibrationPair{
		start: infra.LiveTraceCalibrationPoint{ tsc_ns: u64(1), wall_ns: max_u64 - u64(5) }
		stop:  infra.LiveTraceCalibrationPoint{ tsc_ns: u64(11), wall_ns: max_u64 - u64(1) }
		valid: true
	}
	_, ov_ok := ov_pair.map_tsc_to_wall_ns(u64(100))
	assert !ov_ok
	flat_wall := infra.LiveTraceCalibrationPair{
		start: infra.LiveTraceCalibrationPoint{ tsc_ns: u64(10), wall_ns: u64(500) }
		stop:  infra.LiveTraceCalibrationPoint{ tsc_ns: u64(20), wall_ns: u64(500) }
		valid: true
	}
	_, fw_ok := flat_wall.map_tsc_to_wall_ns(u64(15))
	assert !fw_ok
	flat_tsc := infra.LiveTraceCalibrationPair{
		start: infra.LiveTraceCalibrationPoint{ tsc_ns: u64(10), wall_ns: u64(500) }
		stop:  infra.LiveTraceCalibrationPoint{ tsc_ns: u64(10), wall_ns: u64(500) }
		valid: true
	}
	ft_eq, ft_eq_ok := flat_tsc.map_tsc_to_wall_ns(u64(10))
	assert ft_eq_ok && ft_eq == u64(500)
	_, ft_ne_ok := flat_tsc.map_tsc_to_wall_ns(u64(11))
	assert !ft_ne_ok
	inv_pair := infra.LiveTraceCalibrationPair{
		start: infra.LiveTraceCalibrationPoint{ tsc_ns: u64(20), wall_ns: u64(500) }
		stop:  infra.LiveTraceCalibrationPoint{ tsc_ns: u64(10), wall_ns: u64(600) }
		valid: true
	}
	_, inv_ok := inv_pair.map_tsc_to_wall_ns(u64(25))
	assert !inv_ok

	// Orphan non-name entry (uninterned sym_id 45 with ready==0, empty name) is dropped on read
	// and counted exactly once per resident slot generation across repeated snapshots.
	mut co := infra.new_live_trace_collector_with_caps(64, 2, 8)
	co.rewind_threshold_ns = 0
	valid_sid := co.intern_symbol('route', 'GET /named')
	assert valid_sid == 0
	assert co.span_record_window(valid_sid, u64(1), u64(10_000), u64(20_000))
	assert co.span_record_window(45, u64(1), u64(25_000), u64(35_000))
	assert co.span_record_window(valid_sid, u64(1), u64(40_000), u64(55_000))
	kept := co.snapshot_spans()
	assert kept.len == 2
	for sp in kept {
		assert sp.sym_id == valid_sid
	}
	assert co.snapshot_spans().len == 2
	acc_obj := infra.decode_json_object(co.build_account_json('p99', 10)) or {
		panic('bad orphan account json: ${err}')
	}
	assert acc_obj['total_spans'] or { json2.Any(0) }.int() == 2
	assert acc_obj['orphan_spans_dropped'] or { json2.Any(0) }.i64() == 1
	assert co.build_folded_export_text().contains('route:GET_/named')

	// Trigger-freeze preserves pre-trigger spans & hits and rejects post-trigger writes until unfreeze.
	assert co.record_hit_at('route', 'GET /named', 10_000)
	assert !co.is_frozen()
	assert co.freeze_on_trigger('latency_spike')
	assert co.is_frozen()
	assert !co.freeze_on_trigger('oom')
	assert !co.pin_calibration_pair(cal_start, cal_stop)
	tog_frozen := infra.decode_json_object(co.toggle_state_json()) or {
		panic('bad frozen toggle json: ${err}')
	}
	assert tog_frozen['frozen'] or { json2.Any(false) }.bool() == true
	assert tog_frozen['freeze_reason'] or { json2.Any('') }.str() == 'latency_spike'

	before_spans := co.snapshot_spans()
	before_hits := co.snapshot_activity_at('all', 60_000, 10_500).total_hits
	for i := 0; i < co.span_cap + 100; i++ {
		t0 := u64(100_000) + u64(i) * u64(100)
		assert !co.span_record_window(valid_sid, u64(2), t0, t0 + u64(80))
	}
	assert !co.record_hit_at('route', 'GET /named', 11_000)
	after_spans := co.snapshot_spans()
	assert after_spans.len == before_spans.len
	for i := 0; i < before_spans.len; i++ {
		assert after_spans[i].start_ns == before_spans[i].start_ns
		assert after_spans[i].duration_ns == before_spans[i].duration_ns
	}
	assert co.snapshot_activity_at('all', 60_000, 11_500).total_hits == before_hits

	// Unfreeze resumes span and hit recording.
	assert co.unfreeze()
	assert !co.unfreeze()
	assert !co.is_frozen()
	assert co.span_record_window(valid_sid, u64(3), u64(200_000), u64(220_000))
	assert co.record_hit_at('route', 'GET /named', 12_000)
	assert co.snapshot_spans().len == before_spans.len + 1
	assert co.snapshot_activity_at('all', 60_000, 12_500).total_hits == before_hits + 1

	// HTTP /v1/admin/trace/toggle freeze/unfreeze and strict JSON type rejection (400).
	secret := 'lt-freeze-http-secret'
	_, mut h := lt_new_handler(secret)
	defer {
		h.close_resources()
	}
	defer {
		h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"frozen":false}'))
	}
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"frozen":null}')).status_code == 400
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"frozen":"yes"}')).status_code == 400
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"frozen":1}')).status_code == 400
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"freeze_reason":123}')).status_code == 400
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"freeze_reason":null}')).status_code == 400
	r_fr := h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"frozen":true,"freeze_reason":"oom_guard"}'))
	assert r_fr.status_code == 200
	fr_obj := infra.decode_json_object(r_fr.body) or { panic('bad freeze resp: ${err}') }
	assert fr_obj['frozen'] or { json2.Any(false) }.bool() == true
	assert fr_obj['freeze_reason'] or { json2.Any('') }.str() == 'oom_guard'
	// Bad type while frozen must return 400 and keep frozen == true.
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"frozen":"no"}')).status_code == 400
	r_still := h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{}'))
	assert r_still.status_code == 200
	still_obj := infra.decode_json_object(r_still.body) or { panic('bad still-frozen resp: ${err}') }
	assert still_obj['frozen'] or { json2.Any(false) }.bool() == true
	assert h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"frozen":false}')).status_code == 200
	r_un := h.handle(lt_post_json('/v1/admin/trace/toggle', secret, '{"frozen":false}'))
	un_obj := infra.decode_json_object(r_un.body) or { panic('bad unfreeze resp: ${err}') }
	assert un_obj['frozen'] or { json2.Any(true) }.bool() == false
}
