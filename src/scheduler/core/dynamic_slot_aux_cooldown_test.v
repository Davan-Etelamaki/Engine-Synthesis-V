// Scope: Dynamic slot grow-only aux headroom acceptance and exponential directional resize-failure cooldown.
// Targets: DraftWindowRuntime.slot_capacity, DynamicSlotController backoff/decay/wraparound, Scheduler.apply_dynamic_slot_snapshot, rollback_dynamic_slot_state.
// Invariants: aux_cap >= applied_cap never rolls back, aux_cap <= 0 and rb_aux <= 0 rejected, grow cooldown never blocks emergency pressure shrink, failure cooldown enforces 64/128/256/512 windows with wraparound/saturation/healthy reset.
module core

import config
import cuda
import draft.store
import kv.core as kv_core
import kv.gdn
import scheduler.infra
import sync
import sys.telemetry
import time

struct AuxCooldownProbe {
mut:
	backend_cap       int = 6
	aux_calls         int
	aux_forward_calls int
	aux_rb_calls      int
	fail_backend      bool
	fail_aux_err      bool
	under_cap         int
	force_aux_cap     int = -999
}

fn new_headroom_test_scheduler(initial_slots int) (&config.ConfigStore, &kv_core.PageTable, &store.MmapStore, Scheduler) {
	mut pt := kv_core.new_page_table(256, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              initial_slots
		max_seq_len:                 32768
		page_size:                   256
		chunk_size:                  4096
		swarm_dynamic_batch_enabled: true
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	sched.configure_dynamic_slots(DynamicSlotConfig{
		enabled:             true
		min_slots:           1
		warm_baseline_slots: initial_slots
		idle_cooldown_steps: 1
		vram_reserve_bytes:  u64(2) * 1024 * 1024 * 1024
		ram_reserve_bytes:   u64(4) * 1024 * 1024 * 1024
		bytes_per_slot_vram: u64(128) * 1024 * 1024
		bytes_per_slot_ram:  u64(16) * 1024 * 1024
		pressure_high_water: 0.85
	})
	return cfg_store, &pt, &st, sched
}

fn plenty_snapshot(active int, waiting int) DynamicSlotSnapshot {
	return DynamicSlotSnapshot{
		active_jobs:      active
		waiting_jobs:     waiting
		free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    200
		pages_per_slot:   1
	}
}

fn pressure_snapshot(active int) DynamicSlotSnapshot {
	return DynamicSlotSnapshot{
		active_jobs:      active
		waiting_jobs:     0
		free_vram_bytes:  u64(1) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    200
		pages_per_slot:   1
	}
}

fn test_dynamic_slots_grow_only_draft_window_headroom_no_rollback() {
	cfg_store, pt, st, mut sched := new_headroom_test_scheduler(6)
	_ = pt
	_ = st
	nil_rt := unsafe { &infra.DraftWindowRuntime(0) }
	assert nil_rt.slot_capacity() == 0

	pool := infra.new_gdn_draft_window_pool(98, 4, 16, 64, 16) or { panic(err) }
	mut draft_win := &infra.DraftWindowRuntime{
		mu:               sync.new_mutex()
		pool:             pool
		enabled:          true
		snapshots:        map[int]infra.DraftWindowSnapshot{}
		snapshot_gen:     map[int]u64{}
		prefix_snapshots: map[string]infra.DraftWindowSnapshot{}
		windows:          map[int][]f32{}
	}
	assert draft_win.slot_capacity() == 98

	mut probe := &AuxCooldownProbe{
		backend_cap: 6
	}
	sched.set_slot_resize_hook(fn [mut probe] (target int) !int {
		probe.backend_cap = target
		return target
	}, true)
	sched.set_aux_slot_resize_hook(fn [mut draft_win, mut probe] (target int) !int {
		probe.aux_calls++
		draft_win.ensure_slot_capacity(target)!
		return draft_win.slot_capacity()
	})

	dec50 := sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 44))
	assert dec50.action == .scale_up
	assert dec50.new_capacity == 50
	assert dec50.reason != 'aux_resize_mismatch'
	assert draft_win.slot_capacity() == 98
	assert sched.gdn_mgr.max_slots == 50
	assert gdn_mgr_slot_conservation_ok(&sched.gdn_mgr)

	dec65 := sched.apply_dynamic_slot_snapshot(plenty_snapshot(50, 15))
	assert dec65.action == .scale_up
	assert dec65.new_capacity == 65
	assert dec65.reason != 'aux_resize_mismatch'
	assert draft_win.slot_capacity() == 98
	assert sched.gdn_mgr.max_slots == 65
	assert gdn_mgr_slot_conservation_ok(&sched.gdn_mgr)

	mut saw_16 := false
	for _ in 0 .. 20 {
		dec := sched.apply_dynamic_slot_snapshot(plenty_snapshot(16, 0))
		assert dec.reason != 'aux_resize_mismatch'
		if dec.new_capacity == 16 {
			saw_16 = true
			break
		}
	}
	assert saw_16
	assert sched.active_slot_capacity() == 16
	assert sched.gdn_mgr.max_slots == 16
	assert draft_win.slot_capacity() == 98

	for _ in 0 .. 20 {
		dec := sched.apply_dynamic_slot_snapshot(plenty_snapshot(0, 0))
		assert dec.reason != 'aux_resize_mismatch'
		if dec.new_capacity == 6 {
			break
		}
	}
	assert sched.active_slot_capacity() == 6
	assert probe.backend_cap == 6
	assert sched.gdn_mgr.max_slots == 6
	assert gdn_mgr_slot_conservation_ok(&sched.gdn_mgr)
	assert cfg_store.snapshot().max_batch_size == 6
	assert draft_win.slot_capacity() == 98
	assert sched.dynamic_slots.rollback_events == 0
	assert sched.dynamic_slots.grow_consecutive_failures == 0
	assert sched.dynamic_slots.shrink_consecutive_failures == 0

	dec104 := sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 98))
	assert dec104.action == .scale_up
	assert dec104.new_capacity == 104
	assert draft_win.slot_capacity() == 104
	assert sched.dynamic_slots.rollback_events == 0
}

fn test_dynamic_slots_exponential_failure_cooldown_and_pressure_bypass() {
	cfg_store, pt, st, mut sched := new_headroom_test_scheduler(6)
	_ = pt
	_ = st
	mut probe := &AuxCooldownProbe{
		backend_cap: 6
		under_cap:   10
	}
	sched.set_slot_resize_hook(fn [mut probe] (target int) !int {
		if probe.fail_backend {
			return error('injected backend resize error')
		}
		probe.backend_cap = target
		return target
	}, true)
	sched.set_aux_slot_resize_hook(fn [mut probe] (target int) !int {
		probe.aux_calls++
		if target > 6 {
			probe.aux_forward_calls++
		}
		if probe.fail_aux_err {
			return error('injected aux resize error')
		}
		if probe.under_cap > 0 {
			return probe.under_cap
		}
		return target
	})

	windows := [u64(64), u64(128), u64(256), u64(512), u64(512)]
	for w_idx, win in windows {
		dec_fail := sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 44))
		assert dec_fail.action == .hold
		assert dec_fail.reason == 'aux_resize_mismatch'
		assert probe.aux_forward_calls == w_idx + 1
		assert probe.aux_calls == (w_idx + 1) * 2
		assert sched.dynamic_slots.rollback_events == u64(w_idx + 1)
		assert sched.dynamic_slots.grow_consecutive_failures == u64(w_idx + 1)
		assert sched.dynamic_slots.grow_cooldown_steps == win
		assert sched.dynamic_slots.shrink_consecutive_failures == 0
		assert sched.active_slot_capacity() == 6
		assert probe.backend_cap == 6
		assert sched.gdn_mgr.max_slots == 6
		assert gdn_mgr_slot_conservation_ok(&sched.gdn_mgr)
		assert cfg_store.snapshot().max_batch_size == 6

		for _ in 1 .. win {
			dec_cd := sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 44))
			assert dec_cd.action == .hold
			assert dec_cd.reason == 'grow_failure_cooldown'
		}
		assert probe.aux_forward_calls == w_idx + 1
		assert probe.aux_calls == (w_idx + 1) * 2
	}

	// Heal aux hook: retry after the 512-step window succeeds and resets grow backoff.
	probe.under_cap = 0
	dec_ok := sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 44))
	assert dec_ok.action == .scale_up
	assert dec_ok.new_capacity == 50
	assert sched.dynamic_slots.grow_consecutive_failures == 0
	assert sched.dynamic_slots.grow_cooldown_steps == 0
	assert sched.dynamic_slots.last_grow_fail_step == 0
	assert sched.dynamic_slots.rollback_events == u64(windows.len)

	// Grow error increments rollback_events and sets grow cooldown.
	probe.fail_backend = true
	rb_before := sched.dynamic_slots.rollback_events
	dec_be := sched.apply_dynamic_slot_snapshot(plenty_snapshot(50, 4))
	assert dec_be.action == .hold
	assert dec_be.reason == 'backend_resize_failed'
	assert sched.dynamic_slots.rollback_events == rb_before + 1
	assert sched.dynamic_slots.grow_consecutive_failures == 1
	assert sched.dynamic_slots.grow_cooldown_steps == 64
	assert sched.apply_dynamic_slot_snapshot(plenty_snapshot(50, 4)).reason == 'grow_failure_cooldown'

	// Emergency VRAM pressure MUST bypass grow-failure cooldown immediately in 1 exact step.
	probe.fail_backend = false
	dec_p_ok := sched.apply_dynamic_slot_snapshot(pressure_snapshot(16))
	assert dec_p_ok.action == .scale_down_pressure
	assert dec_p_ok.new_capacity == 16
	assert sched.dynamic_slots.grow_consecutive_failures == 1
	assert sched.apply_dynamic_slot_snapshot(plenty_snapshot(16, 4)).reason == 'grow_failure_cooldown'

	// Failing aux resize during pressure shrink (16 -> 6) engages independent shrink cooldown.
	probe.fail_aux_err = true
	dec_pe := sched.apply_dynamic_slot_snapshot(pressure_snapshot(6))
	assert dec_pe.action == .hold
	assert dec_pe.reason == 'aux_resize_failed'
	assert sched.dynamic_slots.shrink_consecutive_failures == 1
	assert sched.dynamic_slots.shrink_cooldown_steps == 64
	assert sched.apply_dynamic_slot_snapshot(pressure_snapshot(6)).reason == 'shrink_failure_cooldown'
}

fn test_dynamic_slots_reject_zero_neg_aux_wraparound_saturation_and_decay() {
	_, pt, st, mut sched := new_headroom_test_scheduler(6)
	_ = pt
	_ = st
	mut ret_cap := 0
	ret_ptr := &ret_cap
	sched.set_slot_resize_hook(fn (target int) !int {
		return target
	}, true)
	sched.set_aux_slot_resize_hook(fn [ret_ptr] (target int) !int {
		_ = target
		return unsafe { *ret_ptr }
	})

	// Forward aux_cap == 0 and aux_cap == -1 must fail closed and trigger rollback.
	for bad_cap in [0, -1] {
		ret_cap = bad_cap
		sched.dynamic_slots.reset_failure_backoff(false)
		dec := sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 44))
		assert dec.action == .hold
		assert dec.reason == 'rollback_failed'
	}

	// Rollback rb_aux == 0 and -1 fail; grow-only 98 succeeds.
	for bad_rb in [0, -1] {
		ret_cap = bad_rb
		assert !sched.rollback_dynamic_slot_state(6, 0, 0, false, false, 0, true, 6)
	}
	ret_cap = 98
	assert sched.rollback_dynamic_slot_state(6, 0, 0, false, false, 0, true, 6)

	// Unsigned wrapping subtraction handles eval_steps < last_grow_fail_step across max_u64.
	sched.dynamic_slots.reset_failure_backoff(false)
	sched.dynamic_slots.eval_steps = dynamic_slot_max_u64 - 2
	ret_cap = 4
	dec_wrap_fail := sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 44))
	assert dec_wrap_fail.action == .hold
	assert sched.dynamic_slots.last_grow_fail_step == dynamic_slot_max_u64 - 1
	assert sched.dynamic_slots.grow_cooldown_steps == 64
	for _ in 1 .. 64 {
		assert sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 44)).reason == 'grow_failure_cooldown'
	}
	assert sched.dynamic_slots.eval_steps == u64(61)
	ret_cap = 50
	dec_wrap_ok := sched.apply_dynamic_slot_snapshot(plenty_snapshot(6, 44))
	assert dec_wrap_ok.action == .scale_up
	assert dec_wrap_ok.new_capacity == 50

	// Saturation guard prevents max_u64 wrap to 0.
	sched.dynamic_slots.grow_consecutive_failures = dynamic_slot_max_u64
	sched.dynamic_slots.record_resize_failure(false)
	assert sched.dynamic_slots.grow_consecutive_failures == dynamic_slot_max_u64
	assert sched.dynamic_slots.grow_cooldown_steps == dynamic_slot_fail_cooldown_max

	// Sustained healthy steady .hold ticks decay and clear stale backoff counters.
	sched.dynamic_slots.grow_consecutive_failures = 1
	sched.dynamic_slots.grow_cooldown_steps = 64
	sched.dynamic_slots.last_grow_fail_step = sched.dynamic_slots.eval_steps
	for _ in 0 .. dynamic_slot_fail_cooldown_max {
		assert sched.apply_dynamic_slot_snapshot(plenty_snapshot(50, 0)).reason == 'steady'
	}
	assert sched.dynamic_slots.grow_consecutive_failures == 0
	assert sched.dynamic_slots.grow_cooldown_steps == 0
	assert sched.dynamic_slots.last_grow_fail_step == 0
}

fn test_dynamic_slots_cfg_store_failure_respects_aux_needs_rollback() {
	mut pt := kv_core.new_page_table(6000, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              6
		max_seq_len:                 32768
		page_size:                   256
		chunk_size:                  4096
		swarm_dynamic_batch_enabled: true
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	sched.configure_dynamic_slots(DynamicSlotConfig{
		enabled:             true
		min_slots:           1
		warm_baseline_slots: 6
		idle_cooldown_steps: 1
		vram_reserve_bytes:  u64(1024)
		ram_reserve_bytes:   u64(1024)
		bytes_per_slot_vram: u64(1024)
		bytes_per_slot_ram:  u64(1024)
		pressure_high_water: 0.99
	})
	mut probe := &AuxCooldownProbe{
		backend_cap:   6
		force_aux_cap: 5000
	}
	sched.set_slot_resize_hook(fn [mut probe] (target int) !int {
		probe.backend_cap = target
		return target
	}, true)
	sched.set_aux_slot_resize_hook(fn [mut probe] (target int) !int {
		probe.aux_calls++
		if target == 6 {
			probe.aux_rb_calls++
		}
		if probe.force_aux_cap != -999 {
			return probe.force_aux_cap
		}
		return target
	})
	huge_snap := DynamicSlotSnapshot{
		active_jobs:      6
		waiting_jobs:     4091 // target=4097 exceeds ConfigStore max_batch_size=4096
		free_vram_bytes:  u64(10) * 1024 * 1024 * 1024
		total_vram_bytes: u64(20) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(10) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(20) * 1024 * 1024 * 1024
		free_kv_pages:    5000
		pages_per_slot:   1
	}

	// Grow-only headroom (5000 > 4097 && >= 6): aux rollback MUST be skipped.
	dec_skip := sched.apply_dynamic_slot_snapshot(huge_snap)
	assert dec_skip.action == .hold
	assert dec_skip.reason == 'cfg_store_resize_failed'
	assert probe.aux_rb_calls == 0
	assert sched.dynamic_slots.rollback_events == 1

	// Exact-sized aux pool (4097 == applied_cap): aux rollback MUST run.
	sched.dynamic_slots.reset_failure_backoff(false)
	probe.force_aux_cap = -999
	dec_run := sched.apply_dynamic_slot_snapshot(huge_snap)
	assert dec_run.action == .hold
	assert dec_run.reason == 'cfg_store_resize_failed'
	assert probe.aux_rb_calls == 1
	assert sched.dynamic_slots.rollback_events == 2
}

fn test_bounded_resident_ram_pressure_owner_cap_defer_and_non_evict() {
	gib := u64(1024) * 1024 * 1024

	// (e) effective_dynamic_slot_ram pool selection + default DynamicSlotConfig evaluation.
	cg_avail_11_3 := u64(113) * gib / u64(10)
	cg_cur_4_7 := u64(16) * gib - cg_avail_11_3
	hw_ok := cuda.HardwareResourceSnapshot{
		host_ram_total_bytes:     u64(124) * gib
		host_ram_available_bytes: u64(18) * gib
		meminfo_ok:               true
		cgroup_active:            true
		cgroup_high_bytes:        u64(16) * gib
		cgroup_limit_bytes:       u64(16) * gib
		cgroup_current_bytes:     cg_cur_4_7
		cgroup_available_bytes:   cg_avail_11_3
	}
	eff_a, eff_t := effective_dynamic_slot_ram(hw_ok)
	assert eff_a == cg_avail_11_3
	assert eff_t == u64(16) * gib
	mut def_eval_ctrl := new_dynamic_slot_controller(4, DynamicSlotConfig{ enabled: true })
	assert def_eval_ctrl.evaluate(DynamicSlotSnapshot{
		active_jobs:      4
		waiting_jobs:     2
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   eff_a
		total_ram_bytes:  eff_t
		free_kv_pages:    200
		pages_per_slot:   1
	}).new_capacity == 6

	// Host 2/124 GiB (> 1 GiB emergency) stays on cgroup (11.3/16 GiB).
	hw_host_2g := cuda.HardwareResourceSnapshot{
		...hw_ok
		host_ram_available_bytes: u64(2) * gib
	}
	eff_a2, eff_t2 := effective_dynamic_slot_ram(hw_host_2g)
	assert eff_a2 == cg_avail_11_3 && eff_t2 == u64(16) * gib

	// Host 11/124 GiB (> 1 GiB emergency) with roomy cgroup 13.3/16 GiB stays on cgroup.
	cg_avail_13_3 := u64(133) * gib / u64(10)
	cg_cur_2_7 := u64(16) * gib - cg_avail_13_3
	hw_host_above_emerg := cuda.HardwareResourceSnapshot{
		host_ram_total_bytes:     u64(124) * gib
		host_ram_available_bytes: u64(11) * gib
		meminfo_ok:               true
		cgroup_active:            true
		cgroup_limit_bytes:       u64(16) * gib
		cgroup_current_bytes:     cg_cur_2_7
		cgroup_available_bytes:   cg_avail_13_3
	}
	eff_ne_a, eff_ne_t := effective_dynamic_slot_ram(hw_host_above_emerg)
	assert eff_ne_a == cg_avail_13_3 && eff_ne_t == u64(16) * gib

	// Host 512 MiB / 124 GiB (< 1 GiB emergency) switches to host pool (scale-up guard only; no shrink).
	host_512m := u64(512) * 1024 * 1024
	hw_host_emerg := cuda.HardwareResourceSnapshot{
		...hw_host_above_emerg
		host_ram_available_bytes: host_512m
	}
	eff_em_a, eff_em_t := effective_dynamic_slot_ram(hw_host_emerg)
	assert eff_em_a == host_512m && eff_em_t == u64(124) * gib
	dec_em_steady := def_eval_ctrl.evaluate(DynamicSlotSnapshot{
		active_jobs:      4
		waiting_jobs:     0
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   eff_em_a
		total_ram_bytes:  eff_em_t
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_em_steady.action == .hold && dec_em_steady.reason == 'steady'

	// Default DynamicSlotConfig: zero warm slots, 256 MiB RAM reserve, 1 MiB/slot RAM, high-water disabled.
	def_cfg := DynamicSlotConfig{}
	assert def_cfg.warm_baseline_slots == 0
	assert def_cfg.idle_cooldown_steps == 256
	assert def_cfg.idle_reclaim_grace_ms == 2000
	assert def_cfg.ram_reserve_bytes == u64(256) * 1024 * 1024
	assert def_cfg.bytes_per_slot_ram == u64(1) * 1024 * 1024
	assert def_cfg.pressure_high_water == 0.0
	mut exact_ctrl := new_dynamic_slot_controller(120, DynamicSlotConfig{
		enabled:             true
		min_slots:           2
		idle_cooldown_steps: 1
	})
	assert exact_ctrl.cfg.warm_baseline_slots == 0
	// 87.5% VRAM used (12 GiB free > 2 GiB reserve) must NOT false-trigger pressure; exact 1-step shrink 120 -> 13.
	dec_exact_13 := exact_ctrl.evaluate(DynamicSlotSnapshot{
		active_jobs:      12
		waiting_jobs:     0
		reserved_slots:   1
		free_vram_bytes:  u64(12) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(2) * gib
		total_ram_bytes:  u64(128) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_exact_13.action == .scale_down_idle && dec_exact_13.new_capacity == 13
	// Zero active/waiting on bounded_resident (reserved=1) drops 13 -> 2 in 1 exact step.
	dec_exact_2 := exact_ctrl.evaluate(DynamicSlotSnapshot{
		active_jobs:      0
		waiting_jobs:     0
		reserved_slots:   1
		free_vram_bytes:  u64(12) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(2) * gib
		total_ram_bytes:  u64(128) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_exact_2.action == .scale_down_idle && dec_exact_2.new_capacity == 2

	// Non-bounded default shrinks 120 -> 1 in 1 step when idle.
	mut nb_ctrl := new_dynamic_slot_controller(120, DynamicSlotConfig{
		enabled:             true
		idle_cooldown_steps: 1
	})
	dec_nb_1 := nb_ctrl.evaluate(DynamicSlotSnapshot{
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(16) * gib
		total_ram_bytes:  u64(64) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_nb_1.action == .scale_down_idle && dec_nb_1.new_capacity == 1

	// Waiting surge 0 -> 127 scales UP in 1 step to exact 127 (non-bounded) and 128 (bounded_resident).
	dec_nb_surge := nb_ctrl.evaluate(DynamicSlotSnapshot{
		waiting_jobs:     127
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(16) * gib
		total_ram_bytes:  u64(64) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_nb_surge.action == .scale_up && dec_nb_surge.new_capacity == 127
	dec_br_surge := exact_ctrl.evaluate(DynamicSlotSnapshot{
		waiting_jobs:     127
		reserved_slots:   1
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(16) * gib
		total_ram_bytes:  u64(64) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_br_surge.action == .scale_up && dec_br_surge.new_capacity == 128

	// free_ram_bytes == 0 holds headroom_exhausted on scale-up without shrinking on steady/idle.
	mut zero_ram_ctrl := new_dynamic_slot_controller(4, DynamicSlotConfig{
		enabled:             true
		idle_cooldown_steps: 1
	})
	dec_zr_up := zero_ram_ctrl.evaluate(DynamicSlotSnapshot{
		active_jobs:      4
		waiting_jobs:     2
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   0
		total_ram_bytes:  u64(16) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_zr_up.action == .hold && dec_zr_up.reason == 'headroom_exhausted'
	dec_zr_st := zero_ram_ctrl.evaluate(DynamicSlotSnapshot{
		active_jobs:      4
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   0
		total_ram_bytes:  u64(16) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_zr_st.action == .hold && dec_zr_st.reason == 'steady'

	// Default RAM guard boundary: 256 MiB denies scale-up; 512 MiB permits exact 256 slots.
	mib := u64(1024) * 1024
	mut bnd_ctrl := new_dynamic_slot_controller(1, DynamicSlotConfig{ enabled: true })
	dec_ram_256 := bnd_ctrl.evaluate(DynamicSlotSnapshot{
		waiting_jobs:     257
		free_vram_bytes:  u64(64) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(256) * mib
		total_ram_bytes:  u64(16) * gib
		free_kv_pages:    500
		pages_per_slot:   1
	})
	assert dec_ram_256.action == .hold && dec_ram_256.reason == 'headroom_exhausted'
	dec_ram_512 := bnd_ctrl.evaluate(DynamicSlotSnapshot{
		waiting_jobs:     257
		free_vram_bytes:  u64(64) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(512) * mib
		total_ram_bytes:  u64(16) * gib
		free_kv_pages:    500
		pages_per_slot:   1
	})
	assert dec_ram_512.action == .scale_up && dec_ram_512.new_capacity == 257

	// warm_baseline_slots clamps: positive below min_slots -> min_slots; negative -> 0.
	clamped_warm := new_dynamic_slot_controller(4, DynamicSlotConfig{
		min_slots:           4
		warm_baseline_slots: 2
	})
	assert clamped_warm.cfg.warm_baseline_slots == 4
	neg_warm := new_dynamic_slot_controller(4, DynamicSlotConfig{
		min_slots:           2
		warm_baseline_slots: -1
	})
	assert neg_warm.cfg.warm_baseline_slots == 0

	// Multi-level cgroup pairs avail with cgroup_limit_bytes (4/32 GiB).
	hw_multi := cuda.HardwareResourceSnapshot{
		host_ram_total_bytes:     u64(124) * gib
		host_ram_available_bytes: u64(64) * gib
		meminfo_ok:               true
		cgroup_active:            true
		cgroup_limit_bytes:       u64(32) * gib
		cgroup_high_bytes:        u64(16) * gib
		cgroup_current_bytes:     u64(28) * gib
		cgroup_available_bytes:   u64(4) * gib
	}
	eff_m_a, eff_m_t := effective_dynamic_slot_ram(hw_multi)
	assert eff_m_a == u64(4) * gib && eff_m_t == u64(32) * gib

	// Exhausted/zeroed cgroup counters return (0, 32 GiB) -> halts scale-up without shrinking.
	hw_cg_zero := cuda.HardwareResourceSnapshot{
		host_ram_total_bytes:     u64(124) * gib
		host_ram_available_bytes: u64(64) * gib
		meminfo_ok:               true
		cgroup_active:            true
		cgroup_limit_bytes:       u64(32) * gib
		cgroup_current_bytes:     0
		cgroup_available_bytes:   0
	}
	eff_z_a, eff_z_t := effective_dynamic_slot_ram(hw_cg_zero)
	assert eff_z_a == 0 && eff_z_t == u64(32) * gib
	mut cg_zero_ctrl := new_dynamic_slot_controller(4, DynamicSlotConfig{ enabled: true })
	assert cg_zero_ctrl.evaluate(DynamicSlotSnapshot{
		active_jobs:      4
		waiting_jobs:     1
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   eff_z_a
		total_ram_bytes:  eff_z_t
		free_kv_pages:    200
		pages_per_slot:   1
	}).reason == 'headroom_exhausted'

	// Small cgroup (total=6 GiB, avail=3 GiB) caps 4 GiB reserve to 1.5 GiB and scales UP cleanly.
	eff_small_res := effective_ram_reserve_bytes(u64(6) * gib, u64(4) * gib)
	assert eff_small_res == u64(3) * gib / u64(2)
	mut small_ctrl := new_dynamic_slot_controller(4, DynamicSlotConfig{
		enabled:             true
		min_slots:           2
		warm_baseline_slots: 2
		ram_reserve_bytes:   u64(4) * gib
		bytes_per_slot_ram:  u64(256) * mib
	})
	dec_small_up := small_ctrl.evaluate(DynamicSlotSnapshot{
		active_jobs:      3
		waiting_jobs:     2
		reserved_slots:   1
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(3) * gib
		total_ram_bytes:  u64(6) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_small_up.action == .scale_up && dec_small_up.new_capacity == 6

	// Idle reclaim via OwnerLoop.reclaim_idle_dynamic_slots: 64 -> 1 (non-bounded) and 64 -> 2 (bounded_resident).
	for bounded in [false, true] {
		mut pt_r := kv_core.new_page_table(64, 256, false, false)
		mut st_r := store.new_mmap_store('', 1024)
		mut cs_r := config.new_config_store(config.RuntimeConfig{
			max_batch_size:              64
			max_seq_len:                 32768
			page_size:                   256
			chunk_size:                  4096
			swarm_dynamic_batch_enabled: true
		})
		mut sched_r := new_scheduler(cs_r, unsafe { &st_r }, &pt_r)
		if bounded {
			sched_r.gdn_mgr = gdn.new_gdn_state_manager(64, 16, true)
			sched_r.gdn_mgr.enable_bounded_resident_pool(64)
		}
		sched_r.configure_dynamic_slots(DynamicSlotConfig{
			enabled:               true
			min_slots:             1
			warm_baseline_slots:   0
			idle_cooldown_steps:   256
			idle_reclaim_grace_ms: 0
		})
		mut ol_r := new_owner_loop(&sched_r, .serial)
		ol_r.nvml_cached_sample = telemetry.NvmlSample{
			available:      true
			vram_used_mib:  10000
			vram_total_mib: 98304
		}
		ol_r.nvml_cached_ram_avail = u64(16) * gib
		ol_r.nvml_cached_ram_total = u64(64) * gib
		assert ol_r.reclaim_idle_dynamic_slots() == 0
		want_floor := if bounded { 2 } else { 1 }
		assert sched_r.active_slot_capacity() == want_floor
		assert sched_r.dynamic_slots.scale_down_events == 1
		assert ol_r.reclaim_idle_dynamic_slots() == 0
		assert sched_r.dynamic_slots.scale_down_events == 1
	}

	// Idle reclaim grace window (2000 ms) avoids sub-second thrashing on micro-lulls.
	assert next_idle_wakeup_deadline_ns(0, 0) == 0
	assert next_idle_wakeup_deadline_ns(100, 0) == 100
	assert next_idle_wakeup_deadline_ns(0, 200) == 200
	assert next_idle_wakeup_deadline_ns(100, 200) == 100
	assert next_idle_wakeup_deadline_ns(300, 200) == 200
	assert next_idle_wakeup_deadline_ns(-5, 0) == 0
	assert next_idle_wakeup_deadline_ns(0, -5) == 0
	assert next_idle_wakeup_deadline_ns(-5, 200) == 200
	assert next_idle_wakeup_deadline_ns(100, -5) == 100
	mut pt_g := kv_core.new_page_table(64, 256, false, false)
	mut st_g := store.new_mmap_store('', 1024)
	mut cs_g := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              64
		max_seq_len:                 32768
		page_size:                   256
		chunk_size:                  4096
		swarm_dynamic_batch_enabled: true
	})
	mut sched_g := new_scheduler(cs_g, unsafe { &st_g }, &pt_g)
	sched_g.configure_dynamic_slots(DynamicSlotConfig{
		enabled:               true
		min_slots:             1
		warm_baseline_slots:   0
		idle_cooldown_steps:   256
		idle_reclaim_grace_ms: 2000
	})
	mut ol_g := new_owner_loop(&sched_g, .serial)
	ol_g.nvml_cached_sample = telemetry.NvmlSample{
		available:      true
		vram_used_mib:  10000
		vram_total_mib: 98304
	}
	ol_g.nvml_cached_ram_avail = u64(16) * gib
	ol_g.nvml_cached_ram_total = u64(64) * gib
	before_g := time.sys_mono_now()
	dl_g := ol_g.reclaim_idle_dynamic_slots()
	assert dl_g > before_g
	assert sched_g.dynamic_slots.idle_since_ns > 0
	assert sched_g.active_slot_capacity() == 64
	ol_g.waiting << 1
	assert ol_g.reclaim_idle_dynamic_slots() == 0
	assert sched_g.dynamic_slots.idle_since_ns == 0
	assert sched_g.active_slot_capacity() == 64
	ol_g.waiting.clear()
	dl_g2 := ol_g.reclaim_idle_dynamic_slots()
	assert dl_g2 > 0
	assert sched_g.dynamic_slots.idle_since_ns > 0
	// Idle evaluate (active=0, waiting=0) must preserve idle_since_ns (kills `> 0` -> `>= 0`).
	sched_g.dynamic_slots.idle_since_ns = 555
	assert sched_g.dynamic_slots.evaluate(DynamicSlotSnapshot{
		active_jobs:      0
		waiting_jobs:     0
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(16) * gib
		total_ram_bytes:  u64(64) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	}).action == .hold
	assert sched_g.dynamic_slots.idle_since_ns == 555
	assert sched_g.dynamic_slots.evaluate(DynamicSlotSnapshot{
		active_jobs:      1
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(16) * gib
		total_ram_bytes:  u64(64) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	}).action == .hold
	assert sched_g.dynamic_slots.idle_since_ns == 0
	sched_g.dynamic_slots.idle_since_ns = time.sys_mono_now() - i64(2500) * i64(time.millisecond)
	assert ol_g.reclaim_idle_dynamic_slots() == 0
	assert sched_g.dynamic_slots.idle_since_ns == 0
	assert sched_g.active_slot_capacity() == 1
	// Extreme grace_ms saturates cleanly at max_i64 without overflow; !enabled and shrink cooldown clear stale idle_since_ns.
	sched_g.dynamic_slots.active_slot_capacity = 8
	sched_g.dynamic_slots.cfg.idle_reclaim_grace_ms = i64(0x7fff_ffff_ffff_ffff)
	sched_g.dynamic_slots.idle_since_ns = 0
	assert ol_g.reclaim_idle_dynamic_slots() == i64(0x7fff_ffff_ffff_ffff)
	assert sched_g.active_slot_capacity() == 8
	sched_g.dynamic_slots.record_resize_failure(true)
	assert ol_g.reclaim_idle_dynamic_slots() == 0
	assert sched_g.dynamic_slots.idle_since_ns == 0
	sched_g.dynamic_slots.reset_failure_backoff(true)
	sched_g.dynamic_slots.idle_since_ns = 12345
	sched_g.dynamic_slots.cfg.enabled = false
	assert ol_g.reclaim_idle_dynamic_slots() == 0
	assert sched_g.dynamic_slots.idle_since_ns == 0

	hw_cg_fallback := cuda.HardwareResourceSnapshot{
		...hw_ok
		cgroup_available_bytes: 0
	}
	eff_a3, eff_t3 := effective_dynamic_slot_ram(hw_cg_fallback)
	assert eff_a3 == cg_avail_11_3
	assert eff_t3 == u64(16) * gib

	hw_no_cg := cuda.HardwareResourceSnapshot{
		host_ram_total_bytes:     u64(124) * gib
		host_ram_available_bytes: u64(18) * gib
		meminfo_ok:               true
	}
	eff_a4, eff_t4 := effective_dynamic_slot_ram(hw_no_cg)
	assert eff_a4 == u64(18) * gib && eff_t4 == u64(124) * gib
	eff_a5, eff_t5 := effective_dynamic_slot_ram(cuda.HardwareResourceSnapshot{})
	assert eff_a5 == 0 && eff_t5 == 0

	// (a) bounded_resident reserves slot 0 across pressure floor and demand scale-up.
	_, pt_a, st_a, mut sched_a := new_headroom_test_scheduler(4)
	_ = pt_a
	_ = st_a
	sched_a.gdn_mgr = gdn.new_gdn_state_manager(4, 16, true)
	sched_a.gdn_mgr.enable_bounded_resident_pool(4)
	sched_a.configure_dynamic_slots(DynamicSlotConfig{
		enabled:             true
		min_slots:           2
		warm_baseline_slots: 2
		idle_cooldown_steps: 1
		vram_reserve_bytes:  u64(2) * gib
		ram_reserve_bytes:   u64(4) * gib
		bytes_per_slot_vram: u64(128) * 1024 * 1024
		bytes_per_slot_ram:  u64(16) * 1024 * 1024
		pressure_high_water: 0.85
	})
	ram_press := DynamicSlotSnapshot{
		active_jobs:      3
		waiting_jobs:     0
		free_vram_bytes:  u64(48) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(2) * gib
		total_ram_bytes:  u64(16) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	}
	// Host RAM tightness NEVER shrinks GPU slots.
	dec_ram_hold := sched_a.apply_dynamic_slot_snapshot(ram_press)
	assert dec_ram_hold.action == .hold
	assert dec_ram_hold.reason == 'steady'
	assert sched_a.active_slot_capacity() == 4
	// Physical VRAM pressure holds at bounded_resident floor_live = active(3) + reserved(1) = 4.
	vram_press := DynamicSlotSnapshot{
		active_jobs:      3
		waiting_jobs:     0
		free_vram_bytes:  u64(1) * gib
		total_vram_bytes: u64(96) * gib
		free_ram_bytes:   u64(12) * gib
		total_ram_bytes:  u64(16) * gib
		free_kv_pages:    200
		pages_per_slot:   1
	}
	dec_floor := sched_a.apply_dynamic_slot_snapshot(vram_press)
	assert dec_floor.action == .hold
	assert dec_floor.reason == 'pressure_at_live_floor'
	assert sched_a.active_slot_capacity() == 4
	dec_grow := sched_a.apply_dynamic_slot_snapshot(plenty_snapshot(3, 1))
	assert dec_grow.action == .scale_up
	assert dec_grow.new_capacity == 5

	// (b) OwnerLoop.build_step_ctx_with_cfg caps max_batch to resident_cap - 1.
	mut pt_b := kv_core.new_page_table(64, 256, false, false)
	mut st_b := store.new_mmap_store('', 1024)
	mut cfg_b := config.RuntimeConfig{
		max_batch_size:              4
		max_seq_len:                 32768
		page_size:                   256
		chunk_size:                  4096
		swarm_dynamic_batch_enabled: true
	}
	mut cs_b := config.new_config_store(cfg_b)
	mut sched_b := new_scheduler(cs_b, unsafe { &st_b }, &pt_b)
	sched_b.gdn_mgr = gdn.new_gdn_state_manager(4, 16, true)
	sched_b.gdn_mgr.enable_bounded_resident_pool(4)
	sched_b.set_prefix_page_hooks(fn (slot int, page_ids []int, page_size int) ! {},
		fn (slot int, page_ids []int, page_size int) ! {})
	sched_b.configure_dynamic_slots(DynamicSlotConfig{
		enabled:             true
		min_slots:           2
		warm_baseline_slots: 4
		idle_cooldown_steps: 1
		vram_reserve_bytes:  u64(2) * gib
		ram_reserve_bytes:   u64(4) * gib
		bytes_per_slot_vram: u64(128) * 1024 * 1024
		bytes_per_slot_ram:  u64(16) * 1024 * 1024
		pressure_high_water: 0.85
	})
	mut ol := new_owner_loop(&sched_b, .serial)
	ol.nvml_cached_sample = telemetry.NvmlSample{
		available:      true
		vram_used_mib:  10000
		vram_total_mib: 98304
	}
	ol.nvml_cached_ram_avail = cg_avail_11_3
	ol.nvml_cached_ram_total = u64(16) * gib
	ctx_dyn := ol.build_step_ctx_with_cfg(&cfg_b, true)
	assert ctx_dyn.max_batch == 3
	sched_b.dynamic_slots.cfg.enabled = false
	cfg_b.max_batch_size = 8
	ctx_static := ol.build_step_ctx_with_cfg(&cfg_b, true)
	assert ctx_static.max_batch == 3

	// (c) Per-slot KV backend defers with KvOutOfPagesError on bounded exhaustion and restores radix ref_count.
	mut pt_c := kv_core.new_page_table(32, 4, false, false)
	mut st_c := store.new_mmap_store('', 1024)
	mut cs_c := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 2
		max_seq_len:    512
		page_size:      4
	})
	mut sched_c := new_scheduler(cs_c, unsafe { &st_c }, &pt_c)
	sched_c.gdn_mgr = gdn.new_gdn_state_manager(2, 16, true)
	sched_c.gdn_mgr.enable_bounded_resident_pool(2)
	sched_c.set_milestone_hooks(fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
		return [i64(slot)], 1
	}, fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, plen int) ! {}, 4, 16, 16)
	sched_c.set_prefix_page_hooks(fn (slot int, page_ids []int, page_size int) ! {},
		fn (slot int, page_ids []int, page_size int) ! {})
	_ = sched_c.gdn_milestones.alloc_slot(1, 4, []i64{}, 0) or { panic('alloc_slot 1 failed') }
	p0 := pt_c.alloc_page(false) or { panic(err) }
	prompt_c := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	_, _ = sched_c.radix_tree.insert_prefix_with_state_tracked(prompt_c[..4], [p0], 4, 1, 0)
	m_c := sched_c.radix_tree.match_prefix_full(prompt_c[..4], 4)
	assert m_c.node_indices.len > 0 && m_c.gdn_checkpoint_id == 1 && m_c.gdn_matched_tokens == 4
	n0 := m_c.node_indices[0]
	ref_before := sched_c.radix_tree.nodes[n0].ref_count
	j1 := sched_c.submit_request(SubmitReq{
		prompt_tokens:  prompt_c
		max_new_tokens: 4
	}) or { panic(err) }
	j1_idx := sched_c.find_job_idx(j1)
	assert j1_idx >= 0 && sched_c.jobs[j1_idx].gdn_slot == 1
	assert sched_c.radix_prefix_hits == 1
	assert sched_c.gdn_milestones.contains(1)
	// submit_request releases its temporary radix pin before returning, leaving ref_count balanced.
	assert sched_c.radix_tree.nodes[n0].ref_count == ref_before
	cfg_c := cs_c.snapshot()
	mut got_oop := false
	mut oop_msg := ''
	if _ := sched_c.submit_request_at_with_cfg(SubmitReq{
		prompt_tokens:  prompt_c
		max_new_tokens: 4
	}, -1, false, cfg_c) {
		assert false, 'expected KvOutOfPagesError on bounded_resident exhaustion'
	} else {
		got_oop = err is KvOutOfPagesError
		oop_msg = err.msg()
	}
	assert got_oop, 'expected KvOutOfPagesError, got: ${oop_msg}'
	assert sched_c.bounded_slot_exhausted == 1
	assert sched_c.jobs.len == 1
	assert sched_c.jobs[0].gdn_slot == 1
	assert sched_c.radix_tree.nodes[n0].ref_count == ref_before

	// (d) ensure_resident_gdn_slot refuses to evict active per-slot KV jobs with seq_len > 0 or prefix_synced_len > 0.
	sched_c.jobs << Job{
		id:       999
		gdn_slot: -1
		seq_len:  0
	}
	sched_c.jobs[0].seq_len = 12
	sched_c.jobs[0].prefix_synced_len = 0
	mut refused_seq := false
	if _ := sched_c.ensure_resident_gdn_slot(1, []int{}) {
		assert false, 'must refuse evicting active per-slot KV job with seq_len > 0'
	} else {
		refused_seq = err.msg().contains('per-slot KV jobs pinned')
	}
	assert refused_seq
	assert sched_c.jobs[0].gdn_slot == 1

	sched_c.jobs[0].seq_len = 0
	sched_c.jobs[0].prefix_synced_len = 3584
	mut refused_pfx := false
	if _ := sched_c.ensure_resident_gdn_slot(1, []int{}) {
		assert false, 'must refuse evicting active per-slot KV job with prefix_synced_len > 0'
	} else {
		refused_pfx = err.msg().contains('per-slot KV jobs pinned')
	}
	assert refused_pfx
	assert sched_c.jobs[0].gdn_slot == 1
}

fn test_evaluate_dynamic_slots_fallbacks() {
	nvml_ok := telemetry.NvmlSample{
		available:      true
		vram_used_mib:  1024
		vram_total_mib: 65536
	}
	ram_free := u64(64) * 1024 * 1024 * 1024
	ram_tot := u64(128) * 1024 * 1024 * 1024
	dyn_cfg := DynamicSlotConfig{
		enabled:             true
		min_slots:           1
		warm_baseline_slots: 1
		idle_cooldown_steps: 3
		vram_reserve_bytes:  u64(1) * 1024 * 1024 * 1024
		ram_reserve_bytes:   u64(1) * 1024 * 1024 * 1024
		bytes_per_slot_vram: u64(128) * 1024 * 1024
		bytes_per_slot_ram:  u64(16) * 1024 * 1024
		pressure_high_water: 0.85
	}

	// (a) active_jobs == 1 with seq_len == 0 falls back to chunk_size=512 (pages_per_slot=3).
	mut pt_a := kv_core.new_page_table(64, 256, false, false)
	mut st_a := store.new_mmap_store('', 1024)
	mut cs_a := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              2
		max_seq_len:                 4096
		page_size:                   256
		chunk_size:                  512
		swarm_dynamic_batch_enabled: true
	})
	mut s_a := new_scheduler(cs_a, unsafe { &st_a }, &pt_a)
	s_a.configure_dynamic_slots(dyn_cfg)
	s_a.jobs << Job{
		id:       1
		gdn_slot: -1
		seq_len:  0
	}
	d_a := s_a.evaluate_dynamic_slots(5, 8, nvml_ok, ram_free, ram_tot)
	assert d_a.action == .scale_up && d_a.new_capacity == 4

	// (b) page_size == 0 uses default ps=256 with chunk_size=512 (pages_per_slot=3).
	mut pt_b := kv_core.new_page_table(64, 256, false, false)
	mut st_b := store.new_mmap_store('', 1024)
	mut cs_b := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              2
		max_seq_len:                 4096
		page_size:                   0
		chunk_size:                  512
		swarm_dynamic_batch_enabled: true
	})
	mut s_b := new_scheduler(cs_b, unsafe { &st_b }, &pt_b)
	s_b.configure_dynamic_slots(dyn_cfg)
	d_b := s_b.evaluate_dynamic_slots(6, 8, nvml_ok, ram_free, ram_tot)
	assert d_b.action == .scale_up && d_b.new_capacity == 4

	// (c) cfg_store == nil uses default ps=256, chunk_sz=0 -> pages_per_slot=1.
	mut pt_c := kv_core.new_page_table(64, 256, false, false)
	mut st_c := store.new_mmap_store('', 1024)
	mut cs_c := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 2
		page_size:      256
	})
	mut s_c := new_scheduler(cs_c, unsafe { &st_c }, &pt_c)
	s_c.configure_dynamic_slots(dyn_cfg)
	s_c.cfg_store = unsafe { nil }
	d_c := s_c.evaluate_dynamic_slots(6, 4, nvml_ok, ram_free, ram_tot)
	assert d_c.action == .scale_up && d_c.new_capacity == 6
}
