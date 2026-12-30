// Scope: Unit tests for AdminHandler, admin routes/KV callbacks, runtime probes, telemetry snapshot/bus helpers, and DSA/prefix-ring eviction invalidation.
// Targets: new_admin_handler, record_expert_heat_by_layer, close, run_runtime_cognition_probe, run_runtime_parser_splade_probe, sched_metrics_to_infra, publish_telemetry_snapshot, collect_telemetry_snapshot_from_refs, collect_telemetry_snapshot_from_refs_ex, refresh_telemetry_bus_from_refs, refresh_telemetry_bus_from_refs_ex, read_process_rss_plus_swap_bytes, release_prefix_ring_entry, invalidate_evicted_dsa_pages.
// Invariants: safe no-op on nil trackers, real probe execution, bus state updates, digest-checked ring release, and stale portfolio cleanup on DSA eviction.
module admin

import config
import contracts
import draft.store as draft_store
import kv.codecs as kv_codecs
import kv.core as kv_core
import net.http
import scheduler
import scheduler.core as sched_core
import server.infra
import sys.telemetry

fn test_admin_handler_per_layer_expert_heat() {
	mut ht := telemetry.new_expert_heat_tracker(4, 8)
	mut hm := telemetry.new_expert_heatmap(4, 8)
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, &ht, &hm, unsafe { nil })
	ah.record_expert_heat_by_layer([[1, 3], [], [5], [7, 7]])
	top := ht.top_experts(8)
	assert top.len >= 4
	assert hm.layer_imbalance_ratio(0) > 0.0
	assert hm.layer_imbalance_ratio(3) > 0.0
	ah.close()
	mut nil_ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	nil_ah.record_expert_heat_by_layer([[0, 1]])
	// Asymmetric single-tracker cases: each non-nil tracker must record even when the sibling is nil.
	mut ht_only := telemetry.new_expert_heat_tracker(4, 8)
	mut ah_ht := new_admin_handler(unsafe { nil }, unsafe { nil }, &ht_only, unsafe { nil },
		unsafe { nil })
	ah_ht.record_expert_heat_by_layer([[2, 2], [5]])
	assert ht_only.total_routes == 3
	assert ht_only.version() == 2
	ht_top := ht_only.top_experts(4)
	assert ht_top.len == 2 && ht_top[0].expert_id == 2 && ht_top[0].hits == 2
	mut hm_only := telemetry.new_expert_heatmap(4, 8)
	mut ah_hm := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, &hm_only,
		unsafe { nil })
	ah_hm.record_expert_heat_by_layer([[1, 1], [], [3]])
	assert hm_only.version() == 3
	assert hm_only.layer_imbalance_ratio(0) > 0.0
	assert hm_only.layer_imbalance_ratio(2) > 0.0
}

fn test_admin_routes_and_kv_callbacks() {
	assert err_resp_status(501, 'nope', 'unsupported_operation').status_code == 501
	assert wiring_alarms_json([]WiringAlarm{}) == '[]'
	assert wiring_alarms_json([WiringAlarm{ subsystem: 'kv', code: 'c1', severity: 'CRITICAL', message: 'm' }]).contains('"code":"c1"')

	mut p3 := new_p3_compat_state()
	assert p3.evict_caches_for_pressure() == 0

	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil })
	mut ran := [false]
	ah.run_serialized(fn [mut ran] () { ran[0] = true })
	assert ran[0]
	_ = ah.read_metrics_snapshot()
	cfg := config.RuntimeConfig{}
	sm := scheduler.SchedulerMetrics{}
	assert ah.collect_wiring_alarms(&cfg, &sm, 0, 0, 0, 0, 0, false).len == 0

	assert ah.handle_snapshots(http.Request{ method: .put }, map[string]string{}).status_code == 405
	assert ah.handle_kv_export(http.Request{ method: .get }).status_code == 405
	assert ah.handle_kv_import(http.Request{ method: .get }).status_code == 405
	assert ah.handle_kv_pivot(http.Request{ method: .get }).status_code == 405
	assert ah.handle_metrics(http.Request{ method: .post }, map[string]string{}).status_code == 405
	assert ah.handle_prewarm(http.Request{ method: .get }).status_code == 405
	assert ah.handle_sleep(http.Request{ method: .get }).status_code == 405
	assert ah.handle_wake(http.Request{ method: .get }).status_code == 405
	assert ah.handle_cache_memory(http.Request{ method: .post }).status_code == 405
	assert ah.handle_slots_list(http.Request{ method: .post }).status_code == 405
	assert ah.handle_slots_action(http.Request{ method: .get }, '0', map[string]string{}).status_code == 405
	assert ah.handle_image_assets(http.Request{ method: .post }, map[string]string{}).status_code == 405
	assert ah.handle_image_asset_upload(http.Request{ method: .get }, map[string]string{}).status_code == 405

	meta := encode_page_meta_bytes(u64(0x1234), 7, 16)
	assert meta.len == 16

	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut sched := scheduler.new_scheduler(cs, unsafe { nil }, &pt)
	mut gg := scheduler.new_guest_mode_guard(1024)
	mut mdl := &scheduler.Qwen4ExpModel(unsafe { nil })

	p0 := pt.alloc_page_atomic(false) or { panic(err) }
	pids := [p0]
	r_create := admin_snapshot_create(mut pt, mut sched, pids, 16, -1, -1)
	assert r_create.status_code == 200
	assert admin_snapshot_list(&pt).status_code == 200
	assert admin_kv_export(&pt, 1, 0).status_code >= 200
	_, attach_err := admin_attach_snapshot(mut pt, 9999)
	assert attach_err.len > 0
	assert admin_snapshot_release(mut pt, 1).status_code == 200
	_ = admin_cache_memory(&pt, &sched)
	dp_cnt, _, dp_err := admin_disk_persist_slot_pages(&pt, []u64{}, [][]u8{})
	assert dp_cnt == 0 && dp_err == ''
	sleep_p, sleep_b, sleep_gpu := admin_sleep_spill(mut gg, mut pt, mut mdl)
	assert sleep_p >= 0 && sleep_b >= 0 && !sleep_gpu
	wake_p, wake_gpu := admin_wake_restore(mut gg, mut pt, mut mdl)
	assert wake_p >= 0 && !wake_gpu
	hib_p, hib_b, hib_st, _ := admin_hibernate_spill(mut gg, mut pt)
	assert hib_p >= 0 && hib_b >= 0 && hib_st >= 0
	rk_toks, _, _, _, rk_tier := admin_radix_peek(mut pt, mut sched, [u32(1), 2], 16, u64(0), false)
	assert rk_toks == 0 && rk_tier == 'miss'
	rel_f, _ := admin_radix_release(mut pt, mut sched, -1, -1, '', 0)
	assert rel_f == 0
	clr_p, _, _ := admin_radix_clear(mut pt, mut sched, false)
	assert clr_p >= 0
	admin_rollback_slot_save(mut pt, mut sched, -1, -1, []u64{}, []contracts.RecurrentTapeFrame{})
	ss_id, _, _, _, _, _, _, _, _, ss_err := admin_slot_save(mut pt, mut sched, 99, 0)
	assert ss_id >= 0 && ss_err == ''
	mut nil_pt := &scheduler.PageTable(unsafe { nil })
	mut nil_sched := &scheduler.Scheduler(unsafe { nil })
	_, _, _, _, _, _, _, _, _, nil_ss_err := admin_slot_save(mut nil_pt, mut nil_sched, 99, 0)
	assert nil_ss_err == 'scheduler_or_pagetable_unavailable'
	if _ := capture_gdn_milestone_for_slot(mut sched, 0, 16, 0) {
		assert false, 'nil snapshot milestone callback must fail closed'
	}

	// Verify spec_dead_under_load fires only when draft_mode != 'off' and !is_nemochonk.
	spec_cfg := config.RuntimeConfig{
		draft_mode: 'hybrid'
	}
	a_spec := evaluate_wiring_alarms_from_input(&WiringAlarmInput{
		cfg:                  &spec_cfg
		has_model:            true
		decode_tokens_total:  64
		draft_proposed_total: 0
		active_jobs:          1
		is_nemochonk:         false
	})
	assert a_spec.any(it.code == 'spec_dead_under_load')
	a_nc := evaluate_wiring_alarms_from_input(&WiringAlarmInput{
		cfg:                  &spec_cfg
		has_model:            true
		decode_tokens_total:  64
		draft_proposed_total: 0
		active_jobs:          1
		is_nemochonk:         true
	})
	assert !a_nc.any(it.code == 'spec_dead_under_load')

	// Verify admin_radix_clear resets response_cache.total_bytes and replaces map/order.
	pt.response_cache.entries[u64(7)] = contracts.ResponseCacheEntry{}
	pt.response_cache.order << u64(7)
	pt.response_cache.total_bytes = 512
	pt.response_cache.tick = 9
	_, _, _ = admin_radix_clear(mut pt, mut sched, false)
	assert pt.response_cache.entries.len == 0
	assert pt.response_cache.order.len == 0
	assert pt.response_cache.total_bytes == 0
	assert pt.response_cache.tick == 0

	// Verify check_supervisor_inference_gate and handle_p3_vram method check / GET non-mutation.
	p3.supervisor.paused = true
	p3.supervisor.pause_reason = 'maint'
	assert p3.check_supervisor_inference_gate('/health') == none
	sup_r := p3.check_supervisor_inference_gate('/v1/chat/completions') or {
		panic('expected 503 when paused')
	}
	assert sup_r.status_code == 503
	ah.cfg_store = cs
	ah.p3_state.vram_total_mb = 1234
	ah.p3_state.vram_used_mb = 456
	assert ah.handle_p3_vram(http.Request{ method: .delete }).status_code == 405
	vr := ah.handle_p3_vram(http.Request{ method: .get })
	assert vr.status_code == 200
	assert ah.p3_state.vram_total_mb == 1234 && ah.p3_state.vram_used_mb == 456
}

fn test_runtime_probes_and_telemetry_snapshot_helpers() {
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	vocab := ['{', '}', '"', 'ok', ':', 'true', 'false', ' ', '<tool>']
	vt_raw := scheduler.new_tokenizer_prefix_tree(vocab)
	vt_ref := &scheduler.TokenizerPrefixTree{
		vocab_size:  vt_raw.vocab_size
		nodes:       vt_raw.nodes
		token_ids:   vt_raw.token_ids
		child_nodes: vt_raw.child_nodes
	}
	// Method validation & fail-closed checks when vocab/hooks are absent.
	assert run_runtime_cognition_probe(mut infra_st, vt_ref, http.Request{
		method: .delete
	}).status_code == 405
	assert run_runtime_cognition_probe(mut infra_st, vt_ref, http.Request{
		method: .get
	}).status_code == 503
	assert run_runtime_parser_splade_probe(mut infra_st, http.Request{
		method: .delete
	}).status_code == 405
	assert run_runtime_parser_splade_probe(mut infra_st, http.Request{
		method: .get
	}).status_code == 503

	// Wire real vocab & cognition hooks and verify live probe execution returns 200.
	infra_st.vocab_strs = vocab
	infra_st.vocab_trie = contracts.VocabPrefixTreePort(vt_ref)
	infra_st.cognition_ops = scheduler.build_cognition_protocol_hooks()
	cog_r := run_runtime_cognition_probe(mut infra_st, vt_ref, http.Request{
		method: .post
		data:   '{"prompt":"hello"}'
	})
	assert cog_r.status_code == 200 && cog_r.body.contains('"regex_valid":true')
	ps_r := run_runtime_parser_splade_probe(mut infra_st, http.Request{
		method: .post
		data:   '{"text":"  hello <tool> world  "}'
	})
	assert ps_r.status_code == 200
	assert ps_r.body.contains('"splade_parity":true')
	assert ps_r.body.contains('"splade_fast":2')
	assert ps_r.body.contains('"splade_ref":2')
	assert ps_r.body.contains('"ac_matches":1')
	assert ps_r.body.contains('"prepped":"hello <tool> world"')
	assert ps_r.body.contains('"unpacked_len":4')
	assert ps_r.body.contains('"seeded":true')
	assert ps_r.body.contains('"put_wiped":false')
	assert ps_r.body.contains('"cached_len":2')

	// Telemetry snapshot collection, bus publish/refresh, and RSS+swap reader.
	mut cs := config.new_config_store(config.RuntimeConfig{
		profile_stages: true
	})
	mut pt := kv_core.new_page_table(8, 4, false, false)
	mut ds := draft_store.MmapStore{}
	mut sched := scheduler.new_scheduler(cs, &ds, &pt)
	sm_dto := sched_metrics_to_infra(scheduler.SchedulerMetrics{
		completed_jobs:      5
		total_decode_tokens: 42
	})
	assert sm_dto.completed_jobs == 5 && sm_dto.total_decode_tokens == 42

	snap_nil := collect_telemetry_snapshot_from_refs(unsafe { nil }, cs)
	assert snap_nil.stage_breakdown.enabled
	snap_sched := collect_telemetry_snapshot_from_refs(&sched, cs)
	assert snap_sched.total_pages == 8 && snap_sched.page_size == 4
	snap_ex := collect_telemetry_snapshot_from_refs_ex(&sched, cs, false, 1234, 5678)
	assert snap_ex.cuda_vram_used_bytes == 1234 && snap_ex.cuda_vram_total_bytes == 5678

	mut bus := infra.new_telemetry_snapshot_bus()
	publish_telemetry_snapshot(mut bus, &snap_ex)
	if got := bus.read() {
		assert got.cuda_vram_total_bytes == 5678
	} else {
		assert false, 'expected published telemetry snapshot'
	}
	refresh_telemetry_bus_from_refs(mut bus, &sched, cs)
	if got_ref := bus.read() {
		assert got_ref.cuda_vram_total_bytes != 5678, 'expected refresh_telemetry_bus_from_refs to overwrite prior 5678 snapshot'
		assert got_ref.total_pages == 8 && got_ref.page_size == 4
	} else {
		assert false, 'expected refreshed telemetry snapshot on bus'
	}
	u_after, t_after := refresh_telemetry_bus_from_refs_ex(mut bus, &sched, cs, false, 99, 199)
	assert u_after == 99 && t_after == 199
	if got_ex := bus.read() {
		assert got_ex.cuda_vram_used_bytes == 99 && got_ex.cuda_vram_total_bytes == 199
	} else {
		assert false, 'expected refreshed_ex telemetry snapshot on bus'
	}
	assert read_process_rss_plus_swap_bytes() > 0

	// Prefix ring release (digest-mismatch refusal + exact-match release) & DSA eviction invalidation.
	p0 := pt.alloc_page(false) or { panic(err) }
	p1 := pt.alloc_page(false) or { panic(err) }
	n0 := sched.radix_tree.insert_prefix_with_state([u32(1), 2, 3, 4], [p0], 4, -1, 0)
	n1 := sched.radix_tree.insert_prefix_with_state([u32(1), 2, 3, 4, 5, 6, 7, 8], [p0, p1], 4, 7, 0)
	assert n0 > 0 && n1 > 0 && n1 != n0
	sched.radix_tree.portfolio.entries << kv_codecs.PortfolioEntry{
		id:            n0
		prefix_tokens: 4
		kv_bytes:      1024
	}
	sched.radix_tree.portfolio.entries << kv_codecs.PortfolioEntry{
		id:            n1
		prefix_tokens: 4
		kv_bytes:      1024
	}
	sid, dhi, dlo := pt.prefix_ring.pack_all_layers([u32(1), 2, 3, 4], 0, [[u8(3)]], [][]u8{}) or {
		panic(err)
	}
	// Digest mismatch must remove stale map record without releasing the live in_flight slot.
	sched.prefix_ring_records[8] = sched_core.PrefixRingRecord{
		slot_id:   sid
		digest_hi: dhi ^ u64(1)
		digest_lo: dlo
	}
	release_prefix_ring_entry(mut &pt, mut &sched, 8)
	assert 8 !in sched.prefix_ring_records
	assert pt.prefix_ring.slots[sid].in_flight, 'mismatched digest must not release live ring slot'

	// Matching digest releases the in_flight slot.
	sched.prefix_ring_records[7] = sched_core.PrefixRingRecord{
		slot_id:   sid
		digest_hi: dhi
		digest_lo: dlo
	}
	release_prefix_ring_entry(mut &pt, mut &sched, 7)
	assert 7 !in sched.prefix_ring_records
	assert !pt.prefix_ring.slots[sid].in_flight

	pt.pages[p0].owner_count = 0
	pt.pages[p0].ref_count = 1
	pt.pages[p1].owner_count = 0
	pt.pages[p1].ref_count = 1
	assert invalidate_evicted_dsa_pages(mut &pt, mut &sched, [p1]) == 1
	assert pt.pages[p1].state == .free_page
	assert pt.pages[p0].state != .free_page, 'surviving ancestor page p0 must remain allocated'
	m_after := sched.radix_tree.match_prefix_full([u32(1), 2, 3, 4, 5, 6, 7, 8], 4)
	assert m_after.matched_tokens == 4 && m_after.page_ids == [p0]
	assert !sched.radix_tree.portfolio.entries.any(it.id == n1), 'evicted node n1 must be removed from radix portfolio'
	assert sched.radix_tree.portfolio.entries.any(it.id == n0), 'surviving node n0 must remain in radix portfolio'
}
