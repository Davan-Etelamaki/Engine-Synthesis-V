// Scope: Unit tests for AdminHandler, admin routes/KV callbacks, runtime probes, telemetry snapshot/bus helpers, and DSA/prefix-ring eviction invalidation.
// Targets: new_admin_handler, record_expert_heat_by_layer, close, run_runtime_cognition_probe, run_runtime_parser_splade_probe, sched_metrics_to_infra, publish_telemetry_snapshot, collect_telemetry_snapshot_from_refs, collect_telemetry_snapshot_from_refs_ex, refresh_telemetry_bus_from_refs, refresh_telemetry_bus_from_refs_ex, read_process_rss_plus_swap_bytes, render_host_memory_prometheus, host_memory_json, poll_mix_str, release_prefix_ring_entry, invalidate_evicted_dsa_pages, advance_alarm_hysteresis, evaluate_health_phase_state, evaluate_health_phase_state_with_readiness, handle_health_live, handle_health_startup, handle_health_ready, try_handle_health_probe, observe_latency_histograms, observe_vllm_latency, render_vllm_prometheus_histograms, asap_smooth_sma, handle_telemetry, handle_metrics, to_server_top_logprobs, ensure_finite_candidate_logits, should_bypass_prefix_cache_for_model, parse_weight_edits_from_req, build_template_controller.
// Invariants: safe no-op on nil trackers, real probe execution, bus state updates, digest-checked ring release, and stale portfolio cleanup on DSA eviction.
module admin

import config
import contracts
import draft.store as draft_store
import json2
import kv.codecs as kv_codecs
import kv.core as kv_core
import math
import multimodal
import net.http
import scheduler
import scheduler.core as sched_core
import server.infra
import strconv
import sync
import sync.stdatomic
import sys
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
	n1 := sched.radix_tree.insert_prefix_with_state([u32(1), 2, 3, 4, 5, 6, 7, 8], [
		p0,
		p1,
	], 4, 7, 0)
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

fn test_h54_alert_hysteresis_noise_suppression_clock_skew_and_bounds() {
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	spike := [WiringAlarm{
		subsystem: 'recovery'
		code:      'eager_fallback_stuck'
		severity:  'CRITICAL'
		message:   'stuck'
	}]
	for_ns := i64(30) * 1_000_000_000
	mut t := i64(10_000_000_000)

	// 20 transient 5s spikes (< 30s) must stay pending and fire 0 times (100% noise suppression).
	mut fired_on_spikes := 0
	for _ in 0 .. 20 {
		f0, p0 := ah.advance_alarm_hysteresis(spike, t, for_ns)
		assert f0.len == 0 && p0 == 1
		fired_on_spikes += f0.len
		t += 5_000_000_000
		f1, p1 := ah.advance_alarm_hysteresis(spike, t, for_ns)
		assert f1.len == 0 && p1 == 1
		fired_on_spikes += f1.len
		t += 5_000_000_000
		fc, pc := ah.advance_alarm_hysteresis([]WiringAlarm{}, t, for_ns)
		assert fc.len == 0 && pc == 0
		assert ah.wiring_alarms.len == 0
		t += 5_000_000_000
	}
	assert fired_on_spikes == 0

	// Sustained breach stays pending at 29s, fires at 30s, stays firing, and clears immediately on resolve.
	f_start, p_start := ah.advance_alarm_hysteresis(spike, t, for_ns)
	assert f_start.len == 0 && p_start == 1
	f_29, p_29 := ah.advance_alarm_hysteresis(spike, t + 29_000_000_000, for_ns)
	assert f_29.len == 0 && p_29 == 1
	f_30, p_30 := ah.advance_alarm_hysteresis(spike, t + 30_000_000_000, for_ns)
	assert f_30.len == 1 && p_30 == 0 && f_30[0].state == 'firing'
	assert wiring_alarms_json(f_30).contains('"state":"firing"')
	f_35, p_35 := ah.advance_alarm_hysteresis(spike, t + 35_000_000_000, for_ns)
	assert f_35.len == 1 && p_35 == 0
	// Backward clock step on an already-firing alert keeps it active safely without underflow.
	f_back_fire, p_back_fire := ah.advance_alarm_hysteresis(spike, t + 1_000_000_000, for_ns)
	assert f_back_fire.len == 1 && p_back_fire == 0
	// Resolve clears promptly.
	f_res, p_res := ah.advance_alarm_hysteresis([]WiringAlarm{}, t + 40_000_000_000, for_ns)
	assert f_res.len == 0 && p_res == 0 && ah.wiring_alarms.len == 0

	// Backward step and massive forward clock jump (>1h) on pending alerts reset pending timer (fail-safe).
	t2 := i64(100_000_000_000)
	f_p0, p_p0 := ah.advance_alarm_hysteresis(spike, t2, for_ns)
	assert f_p0.len == 0 && p_p0 == 1
	f_back, p_back := ah.advance_alarm_hysteresis(spike, t2 - 5_000_000_000, for_ns)
	assert f_back.len == 0 && p_back == 1
	f_jump, p_jump := ah.advance_alarm_hysteresis(spike, t2 + i64(7200) * 1_000_000_000, for_ns)
	assert f_jump.len == 0 && p_jump == 1

	// Per-rule default: mtp_desync_skips_nonzero fires immediately (for: 0); others stay pending (30s).
	desync := [WiringAlarm{
		subsystem: 'speculation'
		code:      'mtp_desync_skips_nonzero'
		severity:  'CRITICAL'
		message:   'desync'
	}]
	fd, pd := ah.advance_alarm_hysteresis([desync[0], spike[0]], t2 + i64(7205) * 1_000_000_000, -1)
	assert fd.len == 1 && fd[0].code == 'mtp_desync_skips_nonzero' && pd == 1

	// Bounded capacity cap prevents unbounded growth.
	mut many := []WiringAlarm{cap: 100}
	for i in 0 .. 100 {
		many << WiringAlarm{
			subsystem: 'test'
			code:      'alarm_${i}'
			severity:  'WARN'
			message:   'm'
		}
	}
	_, p_many := ah.advance_alarm_hysteresis(many, t2 + i64(7210) * 1_000_000_000, for_ns)
	assert ah.wiring_alarms.len == max_alert_hysteresis_entries
	assert p_many == max_alert_hysteresis_entries

	// Eviction prefers pending over active firing alarms (and never evicts firing for new pending).
	mut ah_ev := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	mut sixty_three := []WiringAlarm{cap: 64}
	for i in 0 .. 63 {
		sixty_three << WiringAlarm{
			subsystem: 'core'
			code:      'fire_${i}'
			severity:  'CRITICAL'
			message:   'm'
		}
	}
	t3 := i64(200_000_000_000)
	_, _ = ah_ev.advance_alarm_hysteresis(sixty_three, t3, for_ns)
	f_63, _ := ah_ev.advance_alarm_hysteresis(sixty_three, t3 + for_ns, for_ns)
	assert f_63.len == 63
	mut with_old_and_new_pending := sixty_three.clone()
	with_old_and_new_pending << WiringAlarm{
		subsystem: 'core'
		code:      'pend_old'
		severity:  'WARN'
		message:   'm'
	}
	f_mid, p_mid := ah_ev.advance_alarm_hysteresis(with_old_and_new_pending, t3 + for_ns + 1, for_ns)
	assert f_mid.len == 63 && p_mid == 1
	with_old_and_new_pending << WiringAlarm{
		subsystem: 'core'
		code:      'pend_new'
		severity:  'WARN'
		message:   'm'
	}
	f_ev, p_ev := ah_ev.advance_alarm_hysteresis(with_old_and_new_pending, t3 + for_ns + 2, for_ns)
	assert f_ev.len == 63 && p_ev == 1
	assert ah_ev.wiring_alarms.any(it.code == 'pend_new')
	assert !ah_ev.wiring_alarms.any(it.code == 'pend_old')
	// 64 firing alarms reject a brand-new pending alarm rather than dropping a firing CRITICAL alert.
	mut sixty_four := sixty_three.clone()
	sixty_four << WiringAlarm{
		subsystem: 'core'
		code:      'fire_63'
		severity:  'CRITICAL'
		message:   'm'
	}
	mut ah_full := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	_, _ = ah_full.advance_alarm_hysteresis(sixty_four, t3, for_ns)
	f_64, _ := ah_full.advance_alarm_hysteresis(sixty_four, t3 + for_ns, for_ns)
	assert f_64.len == 64
	mut sixty_four_plus_p := sixty_four.clone()
	sixty_four_plus_p << WiringAlarm{
		subsystem: 'core'
		code:      'pend_blocked'
		severity:  'WARN'
		message:   'm'
	}
	f_keep, p_drop := ah_full.advance_alarm_hysteresis(sixty_four_plus_p, t3 + for_ns + 1, for_ns)
	assert f_keep.len == 64 && p_drop == 0
	assert !ah_full.wiring_alarms.any(it.code == 'pend_blocked')

	// /metrics exposes pending gauge alongside firing gauge.
	ah.cfg_store = config.new_config_store(config.RuntimeConfig{
		draft_mode:    'dflash'
		disk_cache_mb: 0
	})
	ah.has_model = true
	ah.has_disk = true
	ah.model_dflash_ready = false
	ah.wiring_alarms.clear()
	m_prom := ah.handle_metrics(http.Request{ method: .get }, map[string]string{})
	assert m_prom.status_code == 200
	assert m_prom.body.contains('es_wiring_alarms_total 0\n')
	assert m_prom.body.contains('es_wiring_alarms_pending_total 1\n')
	assert m_prom.body.contains('es_recovery_watchdog_rollbacks_total 0\n')
	m_json := ah.handle_metrics(http.Request{ method: .get }, {
		'format': 'json'
	})
	assert m_json.status_code == 200
	assert m_json.body.contains('"wiring_alarms_total":0')
	assert m_json.body.contains('"wiring_alarms_pending_total":1')
	assert m_json.body.contains('"watchdog_rollbacks":0')

	ah.get_telemetry_snapshot_fn = fn () infra.TelemetrySnapshot {
		return infra.TelemetrySnapshot{
			watchdog_rollbacks: 3
		}
	}
	m_prom_rb := ah.handle_metrics(http.Request{ method: .get }, map[string]string{})
	m_json_rb := ah.handle_metrics(http.Request{ method: .get }, {
		'format': 'json'
	})
	ah.get_telemetry_snapshot_fn = unsafe { nil }
	assert m_prom_rb.status_code == 200
	assert m_prom_rb.body.contains('es_recovery_watchdog_rollbacks_total 3\n')
	assert m_json_rb.status_code == 200
	assert m_json_rb.body.contains('"watchdog_rollbacks":3')
}

fn test_h56_decoupled_three_phase_health_probes_and_lockfree_live() {
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	// Lock both AdminHandler.mu and p3_state.mu while calling handle_health_live -> must NOT deadlock!
	ah.mu.@lock()
	ah.p3_state.mu.@lock()
	live_get := ah.handle_health_live(http.Request{ method: .get })
	live_head := ah.handle_health_live(http.Request{ method: .head })
	live_post := ah.handle_health_live(http.Request{ method: .post })
	live_disp := ah.try_handle_health_probe(http.Request{ method: .get }, '/health/live') or {
		panic('expected /health/live dispatch')
	}
	ah.p3_state.mu.unlock()
	ah.mu.unlock()
	assert live_get.status_code == 200 && live_get.body == '{"status":"ok","phase":"live"}'
	assert live_head.status_code == 200
	assert live_post.status_code == 405
	assert live_disp.status_code == 200 && live_disp.body == '{"status":"ok","phase":"live"}'

	// Before init: startup=503, ready=503, live=200.
	st0 := ah.evaluate_health_phase_state()
	assert !st0.initialized && !st0.prefill_ready && !st0.decode_ready && !st0.draining
	r_su0 := ah.try_handle_health_probe(http.Request{ method: .get }, '/health/startup') or {
		panic('expected /health/startup dispatch')
	}
	r_rd0 := ah.try_handle_health_probe(http.Request{ method: .get }, '/health/ready') or {
		panic('expected /health/ready dispatch')
	}
	assert r_su0.status_code == 503 && r_su0.body.contains('"status":"starting"')
	assert r_rd0.status_code == 503 && r_rd0.body.contains('"status":"not_ready"')
	assert ah.handle_health_startup(http.Request{ method: .post }, st0).status_code == 405
	assert ah.handle_health_ready(http.Request{ method: .post }, st0).status_code == 405

	// Partial phase: prefill ready but decode not ready -> ready MUST stay 503.
	r_half := ah.handle_health_ready(http.Request{ method: .get }, HealthPhaseState{
		initialized:   true
		prefill_ready: true
		decode_ready:  false
		draining:      false
	})
	assert r_half.status_code == 503 && r_half.body.contains('"prefill_ready":true')

	// Initialized and serving: startup=200, ready=200.
	ah.has_model = true
	st1 := ah.evaluate_health_phase_state()
	assert st1.initialized && st1.prefill_ready && st1.decode_ready && !st1.draining
	r_su1 := ah.handle_health_startup(http.Request{ method: .get }, st1)
	r_rd1 := ah.handle_health_ready(http.Request{ method: .get }, st1)
	assert r_su1.status_code == 200 && r_su1.body.contains('"phase":"startup"')
	assert r_rd1.status_code == 200 && r_rd1.body.contains('"phase":"ready"')

	// Shutdown drain / pause: startup stays 200, live stays 200, ready flips to 503 draining.
	ah.p3_state.supervisor.paused = true
	st2 := ah.evaluate_health_phase_state()
	assert st2.initialized && st2.draining && !st2.decode_ready
	assert ah.handle_health_startup(http.Request{ method: .get }, st2).status_code == 200
	r_drain := ah.handle_health_ready(http.Request{ method: .get }, st2)
	assert r_drain.status_code == 503 && r_drain.body.contains('"status":"draining"')
	assert ah.handle_health_live(http.Request{ method: .get }).status_code == 200

	// Legacy /health and /ready remain completely untouched by try_handle_health_probe.
	assert ah.try_handle_health_probe(http.Request{ method: .get }, '/health') == none
	assert ah.try_handle_health_probe(http.Request{ method: .get }, '/ready') == none

	// evaluate_health_phase_state_with_readiness mirrors live readiness_fn semantics + drain.
	ah.p3_state.supervisor.paused = false
	st_r0 := ah.evaluate_health_phase_state_with_readiness(true, false)
	assert !st_r0.initialized && st_r0.prefill_ready && !st_r0.decode_ready
	assert ah.handle_health_startup(http.Request{ method: .get }, st_r0).status_code == 503
	assert ah.handle_health_ready(http.Request{ method: .get }, st_r0).status_code == 503
	st_r1 := ah.evaluate_health_phase_state_with_readiness(true, true)
	assert st_r1.initialized && st_r1.prefill_ready && st_r1.decode_ready && !st_r1.draining
	assert ah.handle_health_startup(http.Request{ method: .get }, st_r1).status_code == 200
	assert ah.handle_health_ready(http.Request{ method: .get }, st_r1).status_code == 200
	ah.p3_state.supervisor.paused = true
	st_r2 := ah.evaluate_health_phase_state_with_readiness(true, true)
	assert st_r2.initialized && st_r2.draining && !st_r2.decode_ready
	assert ah.handle_health_startup(http.Request{ method: .get }, st_r2).status_code == 200
	assert ah.handle_health_ready(http.Request{ method: .get }, st_r2).status_code == 503
}

fn parse_prom_hist_snapshot(text string, metric string) ([8]u64, u64, f64) {
	mut b := [8]u64{}
	mut b_idx := 0
	mut inf_val := u64(0)
	mut saw_inf := false
	mut cnt := u64(0)
	mut sum := 0.0
	b_prefix := '${metric}_bucket{le="'
	inf_prefix := '${metric}_bucket{le="+Inf"} '
	cnt_prefix := '${metric}_count '
	sum_prefix := '${metric}_sum '
	for line in text.split('\n') {
		if line.starts_with(inf_prefix) {
			inf_val = strconv.parse_uint(line[inf_prefix.len..].trim_space(), 10, 64) or {
				panic('bad +Inf bucket line: ${line}')
			}
			saw_inf = true
		} else if line.starts_with(b_prefix) && b_idx < 8 {
			val_str := line.all_after('} ').trim_space()
			b[b_idx] = strconv.parse_uint(val_str, 10, 64) or { panic('bad bucket line: ${line}') }
			b_idx++
		} else if line.starts_with(cnt_prefix) {
			cnt = strconv.parse_uint(line[cnt_prefix.len..].trim_space(), 10, 64) or {
				panic('bad count line: ${line}')
			}
		} else if line.starts_with(sum_prefix) {
			sum = strconv.atof64(line[sum_prefix.len..].trim_space()) or {
				panic('bad sum line: ${line}')
			}
		}
	}
	assert b_idx == 8, 'expected 8 finite buckets for ${metric}, got ${b_idx}'
	assert saw_inf && inf_val == cnt, '+Inf bucket ${inf_val} != count ${cnt} for ${metric}'
	return b, cnt, sum
}

fn test_lockfree_histograms_concurrent_observe_and_scrape() {
	mut st := new_p3_compat_state()
	n_writers := 4
	per_writer := 1500
	mut wg := sync.new_waitgroup()
	mut done_flag := stdatomic.new_atomic[bool](false)
	wg.add(n_writers)
	for wid in 0 .. n_writers {
		spawn fn [mut st, mut wg, wid, per_writer] () {
			defer {
				wg.done()
			}
			for i in 0 .. per_writer {
				if (i + wid) % 5 == 0 {
					st.observe_vllm_latency(0.02, 0.008)
				} else {
					st.observe_latency_histograms(0.08, 0.02, 0.004)
				}
			}
		}()
	}
	mut scraper_wg := sync.new_waitgroup()
	scraper_wg.add(1)
	spawn fn [mut st, mut scraper_wg, mut done_flag] () {
		defer {
			scraper_wg.done()
		}
		mut prev_b := [8]u64{}
		mut prev_cnt := u64(0)
		mut prev_sum := 0.0
		mut scrapes := 0
		for !done_flag.load() || scrapes < 20 {
			txt := st.render_vllm_prometheus_histograms()
			cur_b, cur_cnt, cur_sum := parse_prom_hist_snapshot(txt, 'vllm:time_to_first_token_seconds')
			assert math.is_finite(cur_sum) && cur_sum >= prev_sum
			assert cur_cnt >= prev_cnt
			for i in 0 .. 8 {
				assert cur_b[i] >= prev_b[i], 'bucket[${i}] regressed: ${cur_b[i]} < ${prev_b[i]}'
				if i > 0 {
					assert cur_b[i] >= cur_b[i - 1], 'buckets non-monotonic: b[${i}]=${cur_b[i]} < b[${i - 1}]=${cur_b[i - 1]}'
				}
			}
			assert cur_cnt >= cur_b[7], 'count ${cur_cnt} < top bucket ${cur_b[7]}'
			prev_b = cur_b
			prev_cnt = cur_cnt
			prev_sum = cur_sum
			scrapes++
		}
	}()
	wg.wait()
	done_flag.store(true)
	scraper_wg.wait()

	final_txt := st.render_vllm_prometheus_histograms()
	ttft_b, ttft_cnt, ttft_sum := parse_prom_hist_snapshot(final_txt, 'vllm:time_to_first_token_seconds')
	want_total := u64(n_writers * per_writer)
	assert ttft_cnt == want_total, 'expected ${want_total} TTFT observations, got ${ttft_cnt}'
	assert ttft_b[7] == want_total
	assert ttft_b[0] == 0
	assert ttft_b[1] == u64(n_writers * (per_writer / 5))
	want_sum := f64(ttft_b[1]) * 0.02 + f64(want_total - ttft_b[1]) * 0.08
	assert math.abs(ttft_sum - want_sum) < 1e-3, 'sum mismatch: got ${ttft_sum} want ${want_sum}'
	_, itl_cnt, _ := parse_prom_hist_snapshot(final_txt, 'es_itl_seconds')
	assert itl_cnt == want_total - ttft_b[1]
}

fn test_h165_asap_smooth_sma_and_telemetry_cache() {
	// Edge cases fail safe to w=1.
	e_out, e_w := asap_smooth_sma([]f64{}, 16)
	assert e_out.len == 0 && e_w == 1
	c_out, c_w := asap_smooth_sma([5.0, 5.0, 5.0, 5.0], 4)
	assert c_w == 1 && c_out == [5.0, 5.0, 5.0, 5.0]
	n_out, n_w := asap_smooth_sma([1.0, math.nan(), 3.0, 4.0], 4)
	assert n_w == 1 && n_out.len == 4
	ip_out, ip_w := asap_smooth_sma([1.0, math.inf(1), 3.0, 4.0], 4)
	assert ip_w == 1 && ip_out.len == 4
	in_out, in_w := asap_smooth_sma([1.0, math.inf(-1), 3.0, 4.0], 4)
	assert in_w == 1 && in_out.len == 4
	w0_out, w0_w := asap_smooth_sma([1.0, 2.0, 3.0, 4.0], 0)
	assert w0_w == 1 && w0_out == [1.0, 2.0, 3.0, 4.0]
	wn_out, wn_w := asap_smooth_sma([1.0, 2.0, 3.0, 4.0], -5)
	assert wn_w == 1 && wn_out == [1.0, 2.0, 3.0, 4.0]
	// Two-pass variance avoids catastrophic cancellation on large-offset linear ramp.
	assert asap_roughness([1e6, 1e6 + 1.0, 1e6 + 2.0, 1e6 + 3.0]) < 1e-12
	// Extreme dynamic range (>1e8x) falls back to direct summation without post-spike precision loss.
	extreme_x := [1e16, 10.0, 12.0, 14.0]
	mut extreme_out := []f64{len: extreme_x.len}
	asap_apply_sma(extreme_x, []f64{}, 2, true, mut extreme_out)
	assert math.abs(extreme_out[2] - 11.0) < 1e-12
	assert math.abs(extreme_out[3] - 13.0) < 1e-12
	ex_sm, ex_w := asap_smooth_sma(extreme_x, 4)
	assert ex_w == 1 && ex_sm == extreme_x

	// Single sharp 10x and 50x spikes preserve 100.00% amplitude and kurtosis ratio 1.0.
	for spike_val in [100.0, 500.0] {
		mut sig := []f64{len: 128}
		for i in 0 .. sig.len {
			sig[i] = 10.0 + if i % 2 == 0 { -1.5 } else { 1.5 }
		}
		sig[64] = spike_val
		out, w := asap_smooth_sma(sig, 16)
		assert w == 1, 'expected w=1 for single spike ${spike_val}, got ${w}'
		assert out[64] == spike_val
		assert math.abs(asap_kurtosis(out) - asap_kurtosis(sig)) < 1e-12
		// Confirm naive 3-point SMA crushes the single spike (~(11.5 + spike + 11.5) / 3).
		mut prefix := []f64{len: sig.len + 1}
		for i, v in sig {
			prefix[i + 1] = prefix[i] + v
		}
		mut naive := []f64{len: sig.len}
		asap_apply_sma(sig, prefix, 3, false, mut naive)
		want_naive := (sig[63] + spike_val + sig[65]) / 3.0
		assert math.abs(naive[64] - want_naive) < 1e-9
		assert naive[64] < spike_val * 0.45
	}

	// 5-sample burst smooths background roughness while retaining >= 99.9% spike height.
	mut burst := []f64{len: 128}
	for i in 0 .. burst.len {
		burst[i] = 10.0 + if i % 2 == 0 { -2.0 } else { 2.0 }
	}
	for j in 62 .. 67 {
		burst[j] = 120.0
	}
	b_out, b_w := asap_smooth_sma(burst, 16)
	assert b_w >= 2, 'expected smoothing window >= 2 on 5-sample burst, got ${b_w}'
	assert asap_roughness(b_out) < asap_roughness(burst)
	assert asap_kurtosis(b_out) >= asap_kurtosis(burst)
	mut pk := 0.0
	for v in b_out {
		if v > pk {
			pk = v
		}
	}
	assert pk >= 120.0 * 0.999

	// handle_telemetry wires ASAP_SMA, skips empty nvtx_events clone, and caches fallback api_monitor JSON.
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:    'asap-test'
		port:           0
		max_batch_size: 4
	})
	mut ecu_inst := telemetry.AdaptiveEcu{}
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	ah.ecu = &ecu_inst
	ah.cfg_store = cs
	ah.buf_pool = infra.new_server_buffer_pool()
	ah.recent_reqs_fn = fn () []AdminRecentReq {
		mut out := []AdminRecentReq{cap: 16}
		for i in 0 .. 16 {
			out << AdminRecentReq{
				timestamp_ms: i64(1000 + i)
				ttft_ms:      if i == 8 {
					500.0
				} else if i % 2 == 0 {
					8.5
				} else {
					11.5
				}
				decode_tps:   0.0
			}
		}
		return out
	}
	ah.api_monitor = telemetry.new_api_monitor_ring(2)
	ah.api_monitor.record(telemetry.ApiMonitorRecord{
		request_id: 'req-1'
		method:     'GET'
		path:       '/health'
		status:     200
		latency_ms: 1.5
		ts_unix:    100
	})
	r1 := ah.handle_telemetry(http.Request{ method: .get })
	assert r1.status_code == 200
	assert r1.body.contains('"target_max_batch":4')
	assert r1.body.contains('"nvtx_folded":{}')
	assert r1.body.contains('"recent_latency_max_ms":500.000')
	assert r1.body.contains('"recent_latency_asap_window":1')
	assert r1.body.contains('500.000')
	assert r1.body.contains('"id":"req-1"')
	c1 := ah.api_monitor.to_json()
	c2 := ah.api_monitor.to_json()
	assert voidptr(c1.str) == voidptr(c2.str)
	r2 := ah.handle_telemetry(http.Request{ method: .get })
	assert r2.status_code == 200 && r2.body.contains('"id":"req-1"')
	ah.api_monitor.record(telemetry.ApiMonitorRecord{
		request_id: 'req-2'
		method:     'GET'
		path:       '/metrics'
		status:     200
		latency_ms: 2.0
		ts_unix:    101
	})
	r3 := ah.handle_telemetry(http.Request{ method: .get })
	assert r3.status_code == 200 && r3.body.contains('"id":"req-2"')
	// Wrap-around overwrite past capacity=2 invalidates cache cleanly.
	ah.api_monitor.record(telemetry.ApiMonitorRecord{
		request_id: 'req-3'
		method:     'POST'
		path:       '/v1/models'
		status:     200
		latency_ms: 3.0
		ts_unix:    102
	})
	r4 := ah.handle_telemetry(http.Request{ method: .get })
	assert r4.status_code == 200 && r4.body.contains('"dropped":1')
	assert !r4.body.contains('"id":"req-1"') && r4.body.contains('"id":"req-3"')
	// Same-(cap, len, dropped) replacement invalidates cache via edge-record check.
	ah.api_monitor.records[0] = telemetry.ApiMonitorRecord{
		request_id: 'req-reset'
		method:     'GET'
		path:       '/ping'
		status:     200
		latency_ms: 0.5
		ts_unix:    200
	}
	assert ah.api_monitor.to_json().contains('"id":"req-reset"')
}

fn test_theorem_xliii_host_memory_telemetry_and_json_injection() {
	// 1. /proc/self/status RssAnon parsing (valid kB, absent, unit mismatch, negative, invalid, overflow).
	assert sys.parse_rss_anon_bytes('VmRSS:\t 2048 kB\nRssAnon:\t 512 kB\n') == u64(512) * 1024
	assert sys.parse_rss_anon_bytes('VmRSS:\t 2048 kB\n') == 0
	assert sys.parse_rss_anon_bytes('RssAnon:\t 512\n') == 0
	assert sys.parse_rss_anon_bytes('RssAnon:\t 512 MB\n') == 0
	assert sys.parse_rss_anon_bytes('RssAnon:\t 512 kb\n') == 0
	assert sys.parse_rss_anon_bytes('RssAnon:\t -512 kB\n') == 0
	assert sys.parse_rss_anon_bytes('RssAnon:\t notanumber kB\n') == 0
	assert sys.parse_rss_anon_bytes('RssAnon:\t 18446744073709551615 kB\n') == sys.max_u64_val

	// 2. Non-underflow saturating subtraction for rss_non_gc_anon_bytes.
	assert sys.compute_rss_non_gc_anon_bytes(1024, 256) == 768
	assert sys.compute_rss_non_gc_anon_bytes(512, 512) == 0
	assert sys.compute_rss_non_gc_anon_bytes(256, 1024) == 0
	assert sys.compute_rss_non_gc_anon_bytes(0, 4096) == 0

	// 3. Exact Prometheus gauge formatting and JSON serialization.
	sample := sys.HostMemoryBreakdown{
		rss_bytes:             4096
		rss_anon_bytes:        3072
		gc_heap_bytes:         1024
		gc_free_bytes:         256
		gc_unmapped_bytes:     512
		rss_non_gc_anon_bytes: sys.compute_rss_non_gc_anon_bytes(3072, 1024)
	}
	want_prom := '# HELP es_gc_heap_bytes Current Boehm GC heap size in bytes (0 on non-Boehm)\n' +
		'# TYPE es_gc_heap_bytes gauge\n' +
		'es_gc_heap_bytes 1024\n' +
		'# HELP es_gc_free_bytes Current Boehm GC free bytes inside heap (0 on non-Boehm)\n' +
		'# TYPE es_gc_free_bytes gauge\n' +
		'es_gc_free_bytes 256\n' +
		'# HELP es_gc_unmapped_bytes Current Boehm GC unmapped bytes returned to OS (0 on non-Boehm)\n' +
		'# TYPE es_gc_unmapped_bytes gauge\n' +
		'es_gc_unmapped_bytes 512\n' +
		'# HELP es_rss_anon_bytes Process anonymous resident memory bytes from /proc/self/status RssAnon\n' +
		'# TYPE es_rss_anon_bytes gauge\n' +
		'es_rss_anon_bytes 3072\n' +
		'# HELP es_rss_non_gc_anon_bytes Saturating non-GC anonymous RSS bytes: max(0, rss_anon_bytes - gc_heap_bytes)\n' +
		'# TYPE es_rss_non_gc_anon_bytes gauge\n' +
		'es_rss_non_gc_anon_bytes 2048\n'
	assert render_host_memory_prometheus(sample) == want_prom
	assert host_memory_json(sample) == '{"process_rss_bytes":4096,"rss_anon_bytes":3072,"rss_non_gc_anon_bytes":2048,"gc_heap_bytes":1024,"gc_free_bytes":256,"gc_unmapped_bytes":512}'

	// 4. Live read_host_memory_breakdown + /metrics + /v1/telemetry canonical schema validation.
	live := sys.read_host_memory_breakdown()
	assert live.rss_bytes > 0 && live.rss_anon_bytes > 0
	assert live.rss_non_gc_anon_bytes <= live.rss_anon_bytes
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'xliii-test'
		draft_mode:  'hybrid'
	})
	mut ah := new_admin_handler(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil })
	ah.cfg_store = cs
	ah.buf_pool = infra.new_server_buffer_pool()
	m_prom := ah.handle_metrics(http.Request{ method: .get }, map[string]string{})
	assert m_prom.status_code == 200
	assert m_prom.body.contains('# TYPE es_gc_heap_bytes gauge\nes_gc_heap_bytes ')
	assert m_prom.body.contains('# TYPE es_gc_free_bytes gauge\nes_gc_free_bytes ')
	assert m_prom.body.contains('# TYPE es_gc_unmapped_bytes gauge\nes_gc_unmapped_bytes ')
	assert m_prom.body.contains('# TYPE es_rss_anon_bytes gauge\nes_rss_anon_bytes ')
	assert m_prom.body.contains('# TYPE es_rss_non_gc_anon_bytes gauge\nes_rss_non_gc_anon_bytes ')
	m_json := ah.handle_metrics(http.Request{ method: .get }, {
		'format': 'json'
	})
	assert m_json.status_code == 200
	m_doc := (json2.decode[json2.Any](m_json.body) or { panic(err) }).as_map()
	for k in ['gc_heap_bytes', 'gc_free_bytes', 'gc_unmapped_bytes', 'rss_anon_bytes',
		'rss_non_gc_anon_bytes'] {
		assert k in m_doc, 'missing ${k} in /metrics?format=json'
	}
	tel_r := ah.handle_telemetry(http.Request{ method: .get })
	assert tel_r.status_code == 200
	contracts.validate_canonical_telemetry_json(tel_r.body) or {
		panic('live /v1/telemetry failed canonical schema: ${err}')
	}
	tel_doc := (json2.decode[json2.Any](tel_r.body) or { panic(err) }).as_map()
	hw_doc := (tel_doc['hardware'] or { panic('missing hardware object in /v1/telemetry') }).as_map()
	assert (hw_doc['process_rss_bytes'] or { panic('missing process_rss_bytes') }).u64() > 0
	assert (hw_doc['rss_anon_bytes'] or { panic('missing rss_anon_bytes') }).u64() > 0

	// 5. Shared poll_mix_str helper + deterministic glibc/non-glibc allocator & malloc_trim(0) check.
	assert poll_mix_str(1, 'hybrid') != poll_mix_str(1, 'off')
	glibc_ok := sys.configure_host_glibc_allocator()
	assert sys.configure_host_glibc_allocator() == glibc_ok
	$if !linux {
		assert !glibc_ok
	}
	mut ptrs := []voidptr{cap: 64}
	for _ in 0 .. 64 {
		p := sys.c_malloc(32 * 1024)
		assert p != unsafe { nil }
		sys.c_memset(p, 0x5a, 32 * 1024)
		ptrs << p
	}
	mem_live := sys.read_host_memory_breakdown()
	assert mem_live.rss_bytes > 0 && mem_live.rss_anon_bytes > 0
	for p in ptrs {
		sys.c_free(p)
	}
	trimmed := sys.trigger_host_malloc_trim()
	if !glibc_ok {
		assert !trimmed
	}
	mem_after_trim := sys.read_host_memory_breakdown()
	assert mem_after_trim.rss_bytes > 0 && mem_after_trim.rss_anon_bytes > 0
	if trimmed {
		assert mem_after_trim.rss_anon_bytes <= mem_live.rss_anon_bytes
	}
	after_trim, _ := sys.trigger_host_gc_and_malloc_trim()
	assert after_trim.rss_bytes > 0 && after_trim.rss_anon_bytes > 0
}

fn test_runtime_guard_helpers_moved_to_admin() {
	assert to_server_top_logprobs([]contracts.ModelTopLogprob{}).len == 0
	tops := to_server_top_logprobs([
		contracts.ModelTopLogprob{
			token_id: u32(7)
			logprob:  f32(-0.5)
		},
		contracts.ModelTopLogprob{
			token_id: u32(3)
			logprob:  f32(-1.25)
		},
	])
	assert tops.len == 2
	assert tops[0].token_id == u32(7) && tops[0].logprob == f32(-0.5)
	assert tops[1].token_id == u32(3) && tops[1].logprob == f32(-1.25)

	fin := ensure_finite_candidate_logits([f32(1.0), f32(-2.5)], [u32(3), u32(4)]) or { panic(err) }
	assert fin.len == 2 && fin[0] == f32(1.0) && fin[1] == f32(-2.5)
	mut nonfin_msg := ''
	_ = ensure_finite_candidate_logits([f32(math.nan())], [u32(9)]) or {
		nonfin_msg = err.msg()
		[]f32{}
	}
	assert nonfin_msg.contains('token id 9')
	mut pos_inf_failed := false
	_ = ensure_finite_candidate_logits([f32(math.inf(1))], [u32(11)]) or {
		pos_inf_failed = err.msg().contains('token id 11')
		[]f32{}
	}
	assert pos_inf_failed
	mut neg_inf_failed := false
	_ = ensure_finite_candidate_logits([f32(math.inf(-1))], [u32(12)]) or {
		neg_inf_failed = err.msg().contains('token id 12')
		[]f32{}
	}
	assert neg_inf_failed
	mut fallback_tid_msg := ''
	_ = ensure_finite_candidate_logits([f32(1.0), f32(math.nan())], [u32(9)]) or {
		fallback_tid_msg = err.msg()
		[]f32{}
	}
	assert fallback_tid_msg.contains('token id 1')

	spans := [
		contracts.ImageEmbedSpan{
			start_pos:  0
			num_tokens: 4
			img_hash:   u64(42)
		},
	]
	assert !should_bypass_prefix_cache_for_model([]contracts.ImageEmbedSpan{}, unsafe { nil })
	assert !should_bypass_prefix_cache_for_model(spans, unsafe { nil })
	mdl_no_ve := scheduler.Qwen4ExpModel{}
	assert !should_bypass_prefix_cache_for_model(spans, &mdl_no_ve)
	mut ve_false := multimodal.VisionEncoder{
		vcfg: multimodal.VisionModelConfig{
			bypass_prefix_cache: false
		}
	}
	mdl_bypass_false := scheduler.Qwen4ExpModel{
		vision_enc: &ve_false
	}
	assert !should_bypass_prefix_cache_for_model(spans, &mdl_bypass_false)
	mut ve_true := multimodal.VisionEncoder{
		vcfg: multimodal.VisionModelConfig{
			bypass_prefix_cache: true
		}
	}
	mdl_bypass_true := scheduler.Qwen4ExpModel{
		vision_enc: &ve_true
	}
	assert should_bypass_prefix_cache_for_model(spans, &mdl_bypass_true)

	assert parse_weight_edits_from_req(map[string]json2.Any{}).len == 0
	we_empty := json2.decode[json2.Any]('{"weight_edits":[]}') or { panic(err) }
	assert parse_weight_edits_from_req(we_empty.as_map()).len == 0
	we_valid := json2.decode[json2.Any]('{"weight_edits":[{"layer":2,"unit":5,"class":"mlp","scale_gate":0.75,"mix_up_to_gate":0.25,"scale_down":1.5}]}') or {
		panic(err)
	}
	parsed_we := parse_weight_edits_from_req(we_valid.as_map())
	assert parsed_we.len == 1
	assert parsed_we[0].layer == 2
	assert parsed_we[0].unit == 5
	assert parsed_we[0].class_name == 'mlp'
	assert parsed_we[0].scale_gate == f32(0.75)
	assert parsed_we[0].mix_up_to_gate == f32(0.25)
	assert parsed_we[0].scale_down == f32(1.5)

	assert build_template_controller('', '', false) == none
	assert build_template_controller('not-json', '{}', false) == none
	tools_json := '[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}}]'
	rf_json := '{"type":"json_schema","json_schema":{"name":"res","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}'
	tc_tools_only := build_template_controller(tools_json, '', false) or {
		panic('expected tools-only template controller')
	}
	assert !tc_tools_only.active
	tc_rf_only := build_template_controller('', rf_json, false) or {
		panic('expected response_format-only template controller')
	}
	assert tc_rf_only.active
	tc_both := build_template_controller(tools_json, rf_json, false) or {
		panic('expected combined template controller')
	}
	assert tc_both.active
	tc_think := build_template_controller(tools_json, rf_json, true) or {
		panic('expected thinking template controller')
	}
	assert !tc_think.active
}
