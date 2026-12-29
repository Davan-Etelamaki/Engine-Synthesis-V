// Scope: Pure unit tests for AdminHandler construction and per-layer MoE expert heat recording.
// Targets: new_admin_handler, record_expert_heat_by_layer, close.
// Invariants: safe no-op on nil trackers, real per-layer routing into ExpertHeatTracker and ExpertHeatmap.
module admin

import config
import contracts
import kv.core as kv_core
import net.http
import scheduler
import sys
import sys.telemetry

fn test_admin_handler_per_layer_expert_heat() {
	mut ht := sys.new_expert_heat_tracker(4, 8)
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
}
