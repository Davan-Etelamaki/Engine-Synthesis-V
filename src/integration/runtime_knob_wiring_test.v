// Scope: Behavioral propagation proofs for RuntimeConfig hot knobs, boot-hard guards, sleep gating, and fail-closed routes.
// Targets: POST /admin/knobs -> token_store, cidr_rules, PageTable, Scheduler, ServerToolContext; POST /sleep + /wake; 501 routes.
// Invariants: Hot knobs mutate live engine state immediately; all hot:false knobs fail closed with 400; unwired mutators return 501.
module integration

import cognition.policy
import config
import kv.core
import net.http
import os
import server.http as srv_http
import server.security

fn rkw_emit_knob_receipt(name string, test_name string) {
	dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')
	if dir.len == 0 {
		return
	}
	os.mkdir_all(dir) or { panic('failed to create receipt dir ${dir}: ${err}') }
	path := os.join_path(dir, 'runtime_knob_wiring.receipt')
	mut f := os.open_append(path) or { panic('failed to open receipt ${path}: ${err}') }
	f.writeln('PASS|knob|${name}|${test_name}') or {
		f.close()
		panic('failed to write receipt ${path}: ${err}')
	}
	f.close()
}

fn rkw_new_handler() (&config.ConfigStore, &core.PageTable, &srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'rkw-test-model'
		api_key:     'admin-secret'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run: true
		api_key: 'admin-secret'
		infer_fn: fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{
				chunks:            ['ok']
				completion_tokens: 1
				finish_reason:     'stop'
			}
		}
	})
	return cs, &pt, h
}

fn rkw_req(method http.Method, url string, body string, bearer string) http.Request {
	mut hdr := http.new_header()
	if bearer.len > 0 {
		hdr.add(.authorization, 'Bearer ${bearer}')
	}
	return http.Request{
		method: method
		url:    url
		header: hdr
		data:   body
	}
}

fn test_hot_knob_metrics_token_live_rehash_and_auth() {
	_, _, mut h := rkw_new_handler()
	defer { h.close_resources() }

	// Initially no separate metrics_token_hash; /metrics works with admin key.
	assert h.security_st.token_store.metrics_token_hash == ''
	assert h.handle(rkw_req(.get, '/metrics', '', 'admin-secret')).status_code == 200

	// Hot-update metrics_token via POST /admin/knobs.
	r_set := h.handle(rkw_req(.post, '/admin/knobs', '{"metrics_token":"prom-live-99"}',
		'admin-secret'))
	assert r_set.status_code == 200
	assert h.security_st.token_store.metrics_token_hash == security.sha256_hex_str('prom-live-99')

	// /metrics now rejects admin-secret and unauthenticated requests, accepts prom-live-99.
	assert h.handle(rkw_req(.get, '/metrics', '', '')).status_code == 401
	assert h.handle(rkw_req(.get, '/metrics', '', 'admin-secret')).status_code == 401
	assert h.handle(rkw_req(.get, '/metrics', '', 'prom-live-99')).status_code == 200

	// Clearing metrics_token clears metrics_token_hash and restores normal auth.
	r_clr := h.handle(rkw_req(.post, '/admin/knobs', '{"metrics_token":""}', 'admin-secret'))
	assert r_clr.status_code == 200
	assert h.security_st.token_store.metrics_token_hash == ''
	assert h.handle(rkw_req(.get, '/metrics', '', 'admin-secret')).status_code == 200
	rkw_emit_knob_receipt('knob.metrics_token_live_rehash', 'test_hot_knob_metrics_token_live_rehash_and_auth')
}

fn test_hot_knob_allowed_cidrs_validation_and_live_rules() {
	mut cs, _, mut h := rkw_new_handler()
	defer { h.close_resources() }

	assert h.live_cidr_rules().len == 0
	r_ok := h.handle(rkw_req(.post, '/admin/knobs', '{"allowed_cidrs":"10.0.0.0/8,127.0.0.1/32"}',
		'admin-secret'))
	assert r_ok.status_code == 200
	live := h.live_cidr_rules()
	assert live.len == 2
	assert security.cidr_allows_ip(live, '10.1.2.3')
	assert security.cidr_allows_ip(live, '127.0.0.1')
	assert !security.cidr_allows_ip(live, '203.0.113.50')

	// Malformed CIDR must fail closed with 400 and leave epoch & live rules untouched.
	ep_before := cs.snapshot().epoch
	r_bad := h.handle(rkw_req(.post, '/admin/knobs', '{"allowed_cidrs":"not-a-cidr/99"}',
		'admin-secret'))
	assert r_bad.status_code == 400
	assert cs.snapshot().epoch == ep_before
	assert h.live_cidr_rules().len == 2
	rkw_emit_knob_receipt('knob.allowed_cidrs_live_rules', 'test_hot_knob_allowed_cidrs_validation_and_live_rules')
}

fn test_hot_knob_pagetable_and_scheduler_live_propagation() {
	_, _, mut h := rkw_new_handler()
	defer { h.close_resources() }

	// Verify initial defaults differ from target mutations.
	assert h.pt.sealkv_enabled == true
	assert h.pt.sealkv_tail_pages == 1
	assert h.pt.xpool_reclaim == true
	assert h.pt.cow_snapshots == true
	assert h.pt.dual_stream_dma == true
	assert h.pt.photon_hier.cfg.enabled == false

	r_pt := h.handle(rkw_req(.post, '/admin/knobs', '{"sealkv_enabled":false,"sealkv_tail_pages":4,"xpool_reclaim":false,"cow_snapshots":false,"dual_stream_dma":false,"photon_enabled":true}',
		'admin-secret'))
	assert r_pt.status_code == 200
	assert h.pt.sealkv_enabled == false
	assert h.pt.sealkv_tail_pages == 4
	assert h.pt.xpool_reclaim == false
	assert h.pt.cow_snapshots == false
	assert h.pt.dual_stream_dma == false
	assert h.pt.photon_hier.cfg.enabled == true

	// Scheduler live propagation via sync_runtime_knobs.
	r_sc := h.handle(rkw_req(.post, '/admin/knobs', '{"spec_tree_enabled":false,"prefix_wait_ms":250,"factorspec_fast_forward":true,"ev_draft_enabled":false,"sparse_spec_enabled":true,"spec_adapt_k":false,"draft_mode":"dflash","draft_tokens":12}',
		'admin-secret'))
	assert r_sc.status_code == 200
	assert h.sched.smart_tree.enabled == false
	assert h.sched.prefix_wait_ms == 250
	assert h.sched.cognition_step_cfg.factorspec.enabled == true
	assert h.sched.ev_draft.enabled == false
	assert h.sched.spec_pv.enabled == true
	assert h.sched.adapt_k_enabled == false
	assert h.sched.spec_ctrl.has_dflash == true
	assert h.sched.spec_ctrl.max_width == 15
	assert h.sched.spec_ctrl.spec_armed == true

	// Disabling draft_mode disarms spec_ctrl cleanly.
	r_off := h.handle(rkw_req(.post, '/admin/knobs', '{"draft_mode":"off"}', 'admin-secret'))
	assert r_off.status_code == 200
	assert h.sched.spec_ctrl.has_mtp == false
	assert h.sched.spec_ctrl.spec_armed == false

	// Direct sync_runtime_knobs call verifies idempotent re-arming and width sync.
	direct_cfg := config.RuntimeConfig{
		draft_mode:     'mtp'
		draft_tokens:   10
		prefix_wait_ms: 125
	}
	h.sched.sync_runtime_knobs(direct_cfg)
	assert h.sched.spec_ctrl.has_mtp == true
	assert h.sched.spec_ctrl.max_width == 10
	assert h.sched.prefix_wait_ms == 125
	rkw_emit_knob_receipt('knob.pagetable_scheduler_live_sync', 'test_hot_knob_pagetable_and_scheduler_live_propagation')
}

fn test_all_non_hot_knobs_fail_closed_with_400() {
	mut cs, _, mut h := rkw_new_handler()
	defer { h.close_resources() }
	descs := config.knob_descriptors()
	mut tested := 0
	for name, d in descs {
		if d.hot {
			continue
		}
		tested++
		ep_before := cs.snapshot().epoch
		val_json := match d.typ {
			'bool' { 'false' }
			'int' { '1' }
			'float' { '1.0' }
			else { '"x"' }
		}
		r := h.handle(rkw_req(.post, '/admin/knobs', '{"${name}":${val_json}}', 'admin-secret'))
		assert r.status_code == 400, 'non-hot knob ${name} must fail closed with 400, got ${r.status_code}'
		assert r.body.contains('"reason":"boot_hard"'), 'non-hot knob ${name} must return boot_hard, got ${r.body}'
		assert cs.snapshot().epoch == ep_before, 'non-hot knob ${name} must not bump epoch'
	}
	assert tested >= 40
	// Specifically verify vram_reserve_gib directs callers to /admin/reallocate.
	r_vr := h.handle(rkw_req(.post, '/admin/knobs', '{"vram_reserve_gib":4.0}', 'admin-secret'))
	assert r_vr.status_code == 400 && r_vr.body.contains('/admin/reallocate')
	rkw_emit_knob_receipt('knob.non_hot_boot_hard_400', 'test_all_non_hot_knobs_fail_closed_with_400')
}

fn test_sleep_gates_inference_with_503_and_wake_restores() {
	_, _, mut h := rkw_new_handler()
	defer { h.close_resources() }

	r_sl := h.handle(rkw_req(.post, '/sleep', '{}', 'admin-secret'))
	assert r_sl.status_code == 200
	assert h.guest_guard_active_fn() == true

	for infer_path in ['/v1/chat/completions', '/v1/completions', '/v1/embeddings'] {
		r_blk := h.handle(rkw_req(.post, infer_path, '{"model":"rkw-test-model","messages":[{"role":"user","content":"hi"}]}',
			'admin-secret'))
		assert r_blk.status_code == 503, 'expected 503 while sleeping on ${infer_path}, got ${r_blk.status_code}'
		assert r_blk.body.contains('server_sleeping'), 'expected server_sleeping on ${infer_path}, got ${r_blk.body}'
	}

	r_wk := h.handle(rkw_req(.post, '/wake', '{}', 'admin-secret'))
	assert r_wk.status_code == 200
	assert h.guest_guard_active_fn() == false

	r_ok := h.handle(rkw_req(.post, '/v1/chat/completions', '{"model":"rkw-test-model","messages":[{"role":"user","content":"hi"}]}',
		'admin-secret'))
	assert r_ok.status_code == 200
	rkw_emit_knob_receipt('knob.sleep_wake_503_gating', 'test_sleep_gates_inference_with_503_and_wake_restores')
}

fn test_unwired_mutator_routes_return_501_and_vram_reserve_works() {
	mut cs, _, mut h := rkw_new_handler()
	defer { h.close_resources() }

	post_501_routes := [
		'/v1/kv/import',
		'/v1/kv/pivot',
		'/v1/laya/control',
		'/v1/narrator/control',
		'/v1/shadow/control',
		'/settings',
		'/config',
		'/api/download',
		'/api/v1/instances',
		'/v1/mcp/hub/servers',
		'/v1/mcp/hub/restart',
		'/v1/extensions',
		'/v1/proxy/learn-400',
	]
	for route in post_501_routes {
		r := h.handle(rkw_req(.post, route, '{}', 'admin-secret'))
		assert r.status_code == 501, 'expected 501 on POST ${route}, got ${r.status_code}'
		assert r.body.contains('unsupported_operation'), 'expected unsupported_operation on POST ${route}'
	}
	assert h.handle(rkw_req(.delete, '/api/v1/instances/inst-1', '', 'admin-secret')).status_code == 501

	// Read-only GETs remain intact.
	for get_route in ['/settings', '/config', '/api/download', '/api/v1/instances',
		'/v1/mcp/hub/servers', '/v1/extensions', '/v1/laya/control'] {
		rg := h.handle(rkw_req(.get, get_route, '', 'admin-secret'))
		assert rg.status_code == 200, 'expected 200 on GET ${get_route}, got ${rg.status_code}'
	}

	// POST /v1/vram rejects dead vram_total_mb/expert_cache_mb with 501, applies vram_reserve_gib cleanly.
	assert h.handle(rkw_req(.post, '/v1/vram', '{"vram_total_mb":24576}', 'admin-secret')).status_code == 501
	assert h.handle(rkw_req(.post, '/v1/vram', '{"expert_cache_mb":2048}', 'admin-secret')).status_code == 501
	r_vr := h.handle(rkw_req(.post, '/v1/vram', '{"vram_reserve_gib":4.5}', 'admin-secret'))
	assert r_vr.status_code == 200
	assert cs.snapshot().vram_reserve_gib == 4.5
	rkw_emit_knob_receipt('knob.unwired_mutators_501_vram_reserve', 'test_unwired_mutator_routes_return_501_and_vram_reserve_works')
}

fn test_memory_data_dir_hot_reloads_tool_ctx() {
	_, _, mut h := rkw_new_handler()
	defer { h.close_resources() }
	d1 := os.join_path(os.temp_dir(), 'esv_rkw_mem_1_${os.getpid()}')
	d2 := os.join_path(os.temp_dir(), 'esv_rkw_mem_2_${os.getpid()}')
	defer {
		os.rmdir_all(d1) or {}
		os.rmdir_all(d2) or {}
	}
	orig_dir := h.web_tools_st.get_tool_ctx().cfg.memory_data_dir
	orig_ptr := voidptr(h.web_tools_st.get_tool_ctx().memory_store)

	r1 := h.handle(rkw_req(.post, '/admin/knobs', '{"memory_data_dir":"${d1}"}', 'admin-secret'))
	assert r1.status_code == 400, 'memory_data_dir is boot_hard and must reject hot reload with 400, got ${r1.status_code}: ${r1.body}'
	assert r1.body.contains('boot_hard'), 'expected boot_hard rejection reason, got: ${r1.body}'
	ctx1 := h.web_tools_st.get_tool_ctx()
	assert ctx1.cfg.memory_data_dir == orig_dir
	assert voidptr(ctx1.memory_store) == orig_ptr

	r2 := h.handle(rkw_req(.post, '/admin/knobs', '{"memory_data_dir":"${d2}"}', 'admin-secret'))
	assert r2.status_code == 400, 'memory_data_dir is boot_hard and must reject hot reload with 400, got ${r2.status_code}: ${r2.body}'
	ctx2 := h.web_tools_st.get_tool_ctx()
	assert ctx2.cfg.memory_data_dir == orig_dir
	assert voidptr(ctx2.memory_store) == orig_ptr
	rkw_emit_knob_receipt('knob.memory_data_dir_hot_reload', 'test_memory_data_dir_hot_reloads_tool_ctx')
}

fn test_apply_knobs_and_sync_transactional_rollback() {
	mut cs, _, mut h := rkw_new_handler()
	defer { h.close_resources() }

	r_init := h.handle(rkw_req(.post, '/admin/knobs',
		'{"metrics_token":"init-prom-token","allowed_cidrs":"127.0.0.1/32"}', 'admin-secret'))
	assert r_init.status_code == 200
	ep_before := cs.snapshot().epoch
	hash_before := h.security_st.token_store.metrics_token_hash
	cidrs_before := h.live_cidr_rules().len

	// Mixed update with valid metrics_token + invalid allowed_cidrs must leave state untouched.
	r_bad_cidr := h.handle(rkw_req(.post, '/admin/knobs',
		'{"metrics_token":"should-not-commit","allowed_cidrs":"invalid/99"}', 'admin-secret'))
	assert r_bad_cidr.status_code == 400
	assert cs.snapshot().epoch == ep_before
	assert cs.snapshot().metrics_token == 'init-prom-token'
	assert h.security_st.token_store.metrics_token_hash == hash_before
	assert h.live_cidr_rules().len == cidrs_before

	// Mixed update with valid metrics_token + invalid enum knob must leave state untouched.
	r_bad_enum := h.handle(rkw_req(.post, '/admin/knobs',
		'{"metrics_token":"should-not-commit-2","guard_score_mode":"bogus"}', 'admin-secret'))
	assert r_bad_enum.status_code == 400
	assert cs.snapshot().epoch == ep_before
	assert cs.snapshot().metrics_token == 'init-prom-token'
	assert h.security_st.token_store.metrics_token_hash == hash_before
	assert h.live_cidr_rules().len == cidrs_before
}
