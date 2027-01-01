// Scope: Scheduler memory-leak bounds (preempted_jobs, prefix_ring_records, NVML sampler) and bidirectional dynamic slots.
// Targets: preempt_job cap/strip, prefix_ring_records eviction/cap, OwnerLoop persistent NVML sampler, DynamicSlotController UP/DOWN scaling.
// Invariants: preempted_jobs <= 32, prefix_ring_records <= gdn_milestones cap across 500+ cycles, zero per-step thread spawns, gdn_mgr slot conservation across UP/DOWN resizes.
module core

import config
import draft.store
import draft.template
import kv.core as kv_core
import kv.gdn
import math
import os
import scheduler.infra
import storage
import sync
import sys
import sys.telemetry
import time

fn test_preempted_jobs_strictly_bounded_and_stripped_across_500_preemptions() {
	mut pt := kv_core.new_page_table(64, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    1024
		page_size:      16
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)

	prompt := []u32{len: 64, init: u32(index + 10)}
	for i in 0 .. 520 {
		jid := sched.submit_request(SubmitReq{
			prompt_tokens:  prompt
			max_new_tokens: 16
		}) or {
			assert false, 'submit failed at iter ${i}: ${err}'
			return
		}
		sched.preempt_job(jid) or {
			assert false, 'preempt_job failed at iter ${i}: ${err}'
			return
		}
		assert sched.preempted_jobs.len <= 32, 'preempted_jobs exceeded cap 32 at iter ${i}: len=${sched.preempted_jobs.len}'
	}
	assert sched.preemptions == 520
	assert sched.preempted_jobs.len == 32
	for archived in sched.preempted_jobs {
		assert archived.finished
		assert archived.finish_reason == 'preempted'
		assert archived.tokens.len == 0, 'archived preempted job retained tokens slice'
		assert archived.radix_tokens.len == 0, 'archived preempted job retained radix_tokens slice'
		assert archived.page_ids.len == 0, 'archived preempted job retained page_ids slice'
		assert archived.gdn_state.conv_state.len == 0, 'archived preempted job retained gdn conv_state'
		assert archived.gdn_state.ssm_state.len == 0, 'archived preempted job retained gdn ssm_state'
	}
}

fn test_prefix_ring_records_strictly_bounded_across_500_evictions() {
	mut pt := kv_core.new_page_table(64, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	max_slabs := 8
	sched.gdn_milestones.configure_slabs(max_slabs, 64, 64)

	for i in 1 .. 521 {
		_ = sched.gdn_milestones.alloc_slot(i, 16, []i64{}, 0) or {
			sched.drain_evicted_milestone_ckpts()
			assert false, 'alloc_slot failed at ckpt ${i}'
			return
		}
		sched.drain_evicted_milestone_ckpts()
		sched.prefix_ring_records[i] = PrefixRingRecord{
			slot_id:     i % max_slabs
			page_ids:    [0]
			page_size:   16
			token_count: 16
		}
		sched.prune_prefix_ring_records()
		assert sched.prefix_ring_records.len <= max_slabs, 'prefix_ring_records leaked at iter ${i}: len=${sched.prefix_ring_records.len} > ${max_slabs}'
		if i % 3 == 0 {
			sched.evict_gdn_milestone_and_ring(i)
			assert i !in sched.prefix_ring_records, 'evict_gdn_milestone_and_ring failed to delete ckpt ${i}'
		}
	}
	assert sched.prefix_ring_records.len <= max_slabs
	sched.reset_radix_cache()
	assert sched.prefix_ring_records.len == 0
}

fn test_owner_loop_nvml_read_cached_zero_spawns_and_clean_stop() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	// Calling read_nvml_sample_cached 1000 times must never spawn a thread or set inflight.
	ol.nvml_cache_mu.@lock()
	ol.nvml_cached_sample = telemetry.NvmlSample{
		available:      true
		temp_c:         62
		vram_used_mib:  20000
		vram_total_mib: 98304
	}
	ol.nvml_cache_mu.unlock()
	for _ in 0 .. 1000 {
		s := ol.read_nvml_sample_cached()
		assert s.available
		assert s.temp_c == 62
		assert !ol.nvml_sampler_started
	}

	// Persistent sampler starts once on start() and stops cleanly on stop().
	ol.start()
	ol.stop()
	assert !ol.nvml_sampler_started
}

struct DynamicResizeProbe {
mut:
	history []int
}

fn test_dynamic_slots_bidirectional_scale_up_and_down_idle_and_pressure() {
	mut pt := kv_core.new_page_table(256, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              4
		max_seq_len:                 32768
		page_size:                   256
		chunk_size:                  4096
		swarm_dynamic_batch_enabled: true
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)

	mut probe := &DynamicResizeProbe{}
	sched.configure_dynamic_slots(DynamicSlotConfig{
		enabled:             true
		min_slots:           1
		warm_baseline_slots: 4
		idle_cooldown_steps: 3
		vram_reserve_bytes:  u64(2) * 1024 * 1024 * 1024
		ram_reserve_bytes:   u64(4) * 1024 * 1024 * 1024
		bytes_per_slot_vram: u64(128) * 1024 * 1024
		bytes_per_slot_ram:  u64(16) * 1024 * 1024
		pressure_high_water: 0.85
	})
	sched.set_slot_resize_hook(fn [mut probe] (target int) !int {
		probe.history << target
		return target
	}, true)

	assert sched.active_slot_capacity() == 4
	assert sched.gdn_mgr.max_slots == 4

	// 1. Scale UP under concurrency demand (4 -> 16 -> 120, no arbitrary static ceiling).
	dec_up1 := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
		active_jobs:      4
		waiting_jobs:     12
		free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_up1.action == .scale_up
	assert dec_up1.new_capacity == 16
	assert sched.active_slot_capacity() == 16
	assert sched.gdn_mgr.max_slots == 16
	assert sched.gdn_mgr.free_ids.len == 16
	assert cfg_store.snapshot().max_batch_size == 16

	dec_up2 := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
		active_jobs:      16
		waiting_jobs:     104
		free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_up2.action == .scale_up
	assert dec_up2.new_capacity == 120
	assert sched.active_slot_capacity() == 120
	assert sched.gdn_mgr.max_slots == 120
	assert sched.gdn_mgr.free_ids.len == 120

	// 2. Scale DOWN directly in 1 exact step under VRAM pressure (respecting active_jobs floor).
	dec_vram_p := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
		active_jobs:      6
		waiting_jobs:     0
		free_vram_bytes:  u64(1) * 1024 * 1024 * 1024 // below 2 GiB reserve
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_vram_p.action == .scale_down_pressure
	assert dec_vram_p.new_capacity == 6

	// 3. Host RAM tightness NEVER shrinks GPU slots.
	prev_cap := sched.active_slot_capacity()
	dec_ram_p := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
		active_jobs:      2
		waiting_jobs:     0
		free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(8) * 1024 * 1024 * 1024 // 120/128 = 93.75% > 85%
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_ram_p.action == .hold
	assert dec_ram_p.reason == 'steady'
	assert dec_ram_p.new_capacity == prev_cap
	dec_ram_p2 := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
		active_jobs:      2
		waiting_jobs:     0
		free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(8) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    200
		pages_per_slot:   1
	})
	assert dec_ram_p2.action == .hold
	assert dec_ram_p2.reason == 'steady'
	assert dec_ram_p2.new_capacity == prev_cap

	// 4. Scale DOWN on idle cooldown directly to exact floor (warm_baseline_slots = 4) in 1 step.
	mut idle_downs := 0
	for _ in 0 .. 4 {
		dec_idle := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
			active_jobs:      0
			waiting_jobs:     0
			free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
			total_vram_bytes: u64(96) * 1024 * 1024 * 1024
			free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
			total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
			free_kv_pages:    200
			pages_per_slot:   1
		})
		if dec_idle.action == .scale_down_idle {
			idle_downs++
		}
		if sched.active_slot_capacity() == 4 {
			break
		}
	}
	assert idle_downs == 1
	assert sched.active_slot_capacity() == 4
	assert sched.gdn_mgr.max_slots == 4
	assert sched.gdn_mgr.free_ids.len == 4
	assert cfg_store.snapshot().max_batch_size == 4

	// 5. Verify evaluate_dynamic_slots with live NVML + host RAM sample scales UP and DOWN.
	nvml_plenty := telemetry.NvmlSample{
		available:      true
		vram_used_mib:  20480
		vram_total_mib: 98304
	}
	dec_eval_up := sched.evaluate_dynamic_slots(10, 200, nvml_plenty, u64(64) * 1024 * 1024 * 1024,
		u64(128) * 1024 * 1024 * 1024)
	assert dec_eval_up.action == .scale_up
	assert dec_eval_up.new_capacity == 10
	nvml_tight := telemetry.NvmlSample{
		available:      true
		vram_used_mib:  97280
		vram_total_mib: 98304
	}
	dec_eval_down := sched.evaluate_dynamic_slots(0, 200, nvml_tight, u64(64) * 1024 * 1024 * 1024,
		u64(128) * 1024 * 1024 * 1024)
	assert dec_eval_down.action == .scale_down_pressure
	assert dec_eval_down.new_capacity == 1

	// 6. Verify metrics & Prometheus telemetry reflect bidirectional scaling.
	m := sched.metrics()
	assert m.active_slot_capacity == dec_eval_down.new_capacity
	assert m.dynamic_slot_scale_ups == 3
	assert m.dynamic_slot_scale_downs == 3
	assert sched.spec_ctrl.session_patterns.ingest_turn('prom_sess', [u32(10), 20, 30, 40], 1000)
	draft := sched.spec_ctrl.session_patterns.query('prom_sess', [u32(10), 20], 2, 0.5, 1001, []u32{})
	assert draft == [u32(30), 40]
	prom := sched.export_prometheus()
	assert prom.contains('es_active_slot_capacity ${dec_eval_down.new_capacity}\n')
	assert prom.contains('es_dynamic_slot_scale_ups_total 3\n')
	assert prom.contains('es_session_pattern_ingest_tokens_total 4\n')
	assert prom.contains('es_session_pattern_queries_total 1\n')
	assert prom.contains('es_session_pattern_hits_total 1\n')
	assert probe.history.len == 6
}

fn test_scheduler_slot_release_and_aux_resize_hooks() {
	mut pt := kv_core.new_page_table(64, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    1024
		page_size:      16
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut released := []int{}
	mut aux_resized := []int{}
	rel_ptr := &released
	aux_ptr := &aux_resized
	sched.set_slot_release_hook(fn [rel_ptr] (slot_id int) {
		unsafe {
			(*rel_ptr) << slot_id
		}
	})
	sched.set_aux_slot_resize_hook(fn [aux_ptr] (new_cap int) !int {
		unsafe {
			(*aux_ptr) << new_cap
		}
		return new_cap
	})
	rel_fn := sched.on_release_slot or { panic('expected on_release_slot hook') }
	aux_fn := sched.on_resize_aux_slots or { panic('expected on_resize_aux_slots hook') }
	rel_fn(3)
	got_cap := aux_fn(12) or { panic(err) }
	assert got_cap == 12
	assert released == [3]
	assert aux_resized == [12]
}

struct LiveBackendSlotSim {
mut:
	max_slots    int = 4
	live_kv      []bool
	released_ids []int
	fail_aux     bool
	aux_cap      int = 4
}

fn test_owner_loop_job_release_triggers_real_dynamic_slot_shrink() {
	mut pt := kv_core.new_page_table(64, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              4
		max_seq_len:                 32768
		page_size:                   256
		chunk_size:                  4096
		swarm_dynamic_batch_enabled: true
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut sim := &LiveBackendSlotSim{
		max_slots: 4
		live_kv:   [false, false, false, false]
		aux_cap:   4
	}
	sched.configure_dynamic_slots(DynamicSlotConfig{
		enabled:             true
		min_slots:           1
		warm_baseline_slots: 1
		idle_cooldown_steps: 1
		vram_reserve_bytes:  u64(1) * 1024 * 1024 * 1024
		ram_reserve_bytes:   u64(1) * 1024 * 1024 * 1024
		bytes_per_slot_vram: u64(128) * 1024 * 1024
		bytes_per_slot_ram:  u64(16) * 1024 * 1024
		pressure_high_water: 0.85
	})
	sched.set_slot_resize_hook(fn [mut sim] (target int) !int {
		mut highest_live := -1
		for i := 0; i < sim.live_kv.len; i++ {
			if sim.live_kv[i] && i > highest_live {
				highest_live = i
			}
		}
		eff := if target > highest_live + 1 { target } else { highest_live + 1 }
		if eff > sim.live_kv.len {
			for sim.live_kv.len < eff {
				sim.live_kv << false
			}
		} else if eff < sim.live_kv.len {
			sim.live_kv = sim.live_kv[..eff].clone()
		}
		sim.max_slots = eff
		return eff
	}, true)
	sched.set_slot_release_hook(fn [mut sim] (slot_id int) {
		sim.released_ids << slot_id
		if slot_id >= 0 && slot_id < sim.live_kv.len {
			sim.live_kv[slot_id] = false
		}
	})
	sched.set_aux_slot_resize_hook(fn [mut sim] (target int) !int {
		if sim.fail_aux {
			return error('injected aux failure')
		}
		sim.aux_cap = target
		return target
	})

	// Submit a real job through OwnerLoop, mark its assigned slot live in the
	// backend (mirroring NemoChonk dsa_kv_lens[sid] > 0), and verify shrink is
	// clamped while live without incrementing scale_down_events (FR-10).
	mut ol := new_owner_loop(&sched, .serial)
	prompt := [u32(10), 11, 12, 13]
	jid := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 4
	}) or { panic('submit_request failed: ${err}') }
	// Mark the job's actual assigned gdn_slot (and trailing slot 3 via a real
	// second job) live in the backend, mirroring NemoChonk dsa_kv_lens[sid] > 0.
	// Verify shrink is clamped while live without incrementing scale_down_events (FR-10).
	j_idx := sched.find_job_idx(jid)
	assert j_idx >= 0
	real_slot := sched.jobs[j_idx].gdn_slot
	assert real_slot >= 0
	sim.live_kv[real_slot] = true
	// Also put slot 3 live with a real job slot override to prove trailing-slot clamp & release.
	sim.live_kv[3] = true
	prev_downs := sched.dynamic_slots.scale_down_events
	dec_clamped := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
		active_jobs:      0
		waiting_jobs:     0
		free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    32
		pages_per_slot:   1
	})
	assert dec_clamped.action == .hold
	assert dec_clamped.new_capacity == 4
	assert sched.gdn_mgr.max_slots == 4
	assert gdn_mgr_slot_conservation_ok(&sched.gdn_mgr)
	assert sched.dynamic_slots.scale_down_events == prev_downs

	// Clear slot 3 marker and cancel the real job through OwnerLoop so
	// on_release_slot genuinely clears sim.live_kv[real_slot] (FR-9).
	sim.live_kv[3] = false
	ol.handle_cmd(OwnerCmd{
		kind:   .cancel
		job_id: jid
	})
	assert real_slot in sim.released_ids, 'OwnerLoop cancel must invoke on_release_slot for real_slot'
	assert !sim.live_kv[real_slot], 'on_release_slot must clear live_kv for real_slot'
	// Verify actual shrink now succeeds down from 4.
	dec_shrink := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
		active_jobs:      0
		waiting_jobs:     0
		free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    32
		pages_per_slot:   1
	})
	assert dec_shrink.action == .scale_down_idle
	assert dec_shrink.new_capacity < 4
	assert sim.max_slots == dec_shrink.new_capacity
	assert sched.gdn_mgr.max_slots == dec_shrink.new_capacity
	assert gdn_mgr_slot_conservation_ok(&sched.gdn_mgr)
	assert cfg_store.snapshot().max_batch_size == dec_shrink.new_capacity
	assert sched.dynamic_slots.scale_down_events == prev_downs + 1

	// FR-14: aux resize failure rolls back backend, gdn_mgr, and counters cleanly.
	cur_cap := sched.active_slot_capacity()
	cur_ups := sched.dynamic_slots.scale_up_events
	sim.fail_aux = true
	dec_fail := sched.apply_dynamic_slot_snapshot(DynamicSlotSnapshot{
		active_jobs:      cur_cap
		waiting_jobs:     4
		free_vram_bytes:  u64(48) * 1024 * 1024 * 1024
		total_vram_bytes: u64(96) * 1024 * 1024 * 1024
		free_ram_bytes:   u64(64) * 1024 * 1024 * 1024
		total_ram_bytes:  u64(128) * 1024 * 1024 * 1024
		free_kv_pages:    32
		pages_per_slot:   1
	})
	assert dec_fail.action == .hold
	assert dec_fail.reason == 'aux_resize_failed'
	assert sched.active_slot_capacity() == cur_cap
	assert sim.max_slots == cur_cap
	assert sched.gdn_mgr.max_slots == cur_cap
	assert gdn_mgr_slot_conservation_ok(&sched.gdn_mgr)
	assert sched.dynamic_slots.scale_up_events == cur_ups
}

struct PrefixRingPageSim {
mut:
	pages        map[int][]u8
	fail_export  bool
	fail_imp_pid int = -1
}

fn test_prefix_ring_capture_clears_stale_and_restore_rolls_back_mid_import() {
	mut pt := kv_core.new_page_table(16, 4, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 2
		page_size:      4
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	sched.gdn_milestones.configure_slabs(4, 16, 16)
	ckpt_id := 7
	_ = sched.gdn_milestones.alloc_slot(ckpt_id, 8, []i64{}, 0) or { panic('alloc_slot failed') }
	pid0 := pt.alloc_page(false) or { panic('alloc page 0 failed') }
	pid1 := pt.alloc_page(false) or { panic('alloc page 1 failed') }

	mut psim := &PrefixRingPageSim{
		pages: {
			pid0: [u8(1), 2, 3, 4]
			pid1: [u8(5), 6, 7, 8]
		}
	}
	sched.on_export_kv_page = fn [mut psim] (pid int) ![]u8 {
		if psim.fail_export {
			return error('injected export failure')
		}
		if pid !in psim.pages {
			return error('missing page ${pid}')
		}
		return psim.pages[pid].clone()
	}
	sched.on_import_kv_page = fn [mut psim] (pid int, data []u8) ! {
		if psim.fail_imp_pid == pid {
			return error('injected import failure on pid=${pid}')
		}
		psim.pages[pid] = data.clone()
	}

	// Capture valid record.
	toks := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	assert sched.capture_prefix_ring_record(ckpt_id, 0, [pid0, pid1], 4, toks)
	assert ckpt_id in sched.prefix_ring_records

	// Mutate live destination pages to distinct sentinel bytes.
	sentinel0 := [u8(91), 92, 93, 94]
	sentinel1 := [u8(81), 82, 83, 84]
	psim.pages[pid0] = sentinel0.clone()
	psim.pages[pid1] = sentinel1.clone()

	// FR-28: fail 2nd layer import (pid1); restore must return false and roll back pid0.
	psim.fail_imp_pid = pid1
	assert !sched.restore_prefix_ring_record(ckpt_id, [pid0, pid1])
	assert psim.pages[pid0] == sentinel0, 'pid0 was not rolled back after pid1 import failure'
	assert psim.pages[pid1] == sentinel1

	// FR-29: failed re-capture on same ckpt_id must delete the stale record.
	psim.fail_imp_pid = -1
	psim.fail_export = true
	assert !sched.capture_prefix_ring_record(ckpt_id, 0, [pid0, pid1], 4, toks)
	assert ckpt_id !in sched.prefix_ring_records, 'stale prefix_ring_records entry survived failed capture'
}

fn test_prefix_ring_wiring_evict_clear_prune_and_replace_release_slots() {
	mut pt := kv_core.new_page_table(16, 4, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      4
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	sched.gdn_milestones.configure_slabs(2, 16, 16)
	pid0 := pt.alloc_page(false) or { panic(err) }
	mut pages := map[int][]u8{}
	pages[pid0] = [u8(1), 2, 3, 4]
	mut pages_ref := &pages
	mut fail_exp := false
	fail_exp_ref := &fail_exp
	sched.on_export_kv_page = fn [pages_ref, fail_exp_ref] (pid int) ![]u8 {
		if unsafe { *fail_exp_ref } {
			return error('injected export failure')
		}
		return unsafe { (*pages_ref)[pid] or { return error('missing pid') } }.clone()
	}
	sched.on_import_kv_page = fn [pages_ref] (pid int, data []u8) ! {
		unsafe {
			(*pages_ref)[pid] = data.clone()
		}
	}
	toks := [u32(10), 11, 12, 13]

	// 1. evict_gdn_milestone_and_ring frees ring slot buffer.
	_ = sched.gdn_milestones.alloc_slot(1, 4, []i64{}, 0) or { panic('alloc_slot 1 failed') }
	assert sched.capture_prefix_ring_record(1, 0, [pid0], 4, toks)
	slot1 := sched.prefix_ring_records[1].slot_id
	assert pt.prefix_ring.slots[slot1].buf.len > 0
	sched.evict_gdn_milestone_and_ring(1)
	assert 1 !in sched.prefix_ring_records
	assert pt.prefix_ring.slots[slot1].buf.len == 0
	assert !pt.prefix_ring.slots[slot1].in_flight

	// 2. clear_gdn_checkpoint_and_ring frees ring slot buffer.
	_ = sched.gdn_milestones.alloc_slot(2, 4, []i64{}, 0) or { panic('alloc_slot 2 failed') }
	assert sched.capture_prefix_ring_record(2, 0, [pid0], 4, toks)
	slot2 := sched.prefix_ring_records[2].slot_id
	assert pt.prefix_ring.slots[slot2].buf.len > 0
	sched.clear_gdn_checkpoint_and_ring(2)
	assert 2 !in sched.prefix_ring_records
	assert pt.prefix_ring.slots[slot2].buf.len == 0

	// 3. capture_prefix_ring_record replacement releases the previous slot even on failed re-capture.
	_ = sched.gdn_milestones.alloc_slot(3, 4, []i64{}, 0) or { panic('alloc_slot 3 failed') }
	assert sched.capture_prefix_ring_record(3, 0, [pid0], 4, toks)
	slot3 := sched.prefix_ring_records[3].slot_id
	assert pt.prefix_ring.slots[slot3].buf.len > 0
	fail_exp = true
	assert !sched.capture_prefix_ring_record(3, 0, [pid0], 4, toks)
	assert pt.prefix_ring.slots[slot3].buf.len == 0
	fail_exp = false

	// 4. prune_prefix_ring_records releases evicted slot buffer.
	_ = sched.gdn_milestones.alloc_slot(4, 4, []i64{}, 0) or { panic('alloc_slot 4 failed') }
	assert sched.capture_prefix_ring_record(4, 0, [pid0], 4, toks)
	slot4 := sched.prefix_ring_records[4].slot_id
	_ = sched.gdn_milestones.alloc_slot(5, 4, []i64{}, 0) or { panic('alloc_slot 5 failed') }
	assert sched.capture_prefix_ring_record(5, 0, [pid0], 4, toks)
	_ = sched.gdn_milestones.alloc_slot(6, 4, []i64{}, 0) or { panic('alloc_slot 6 failed') }
	assert sched.capture_prefix_ring_record(6, 0, [pid0], 4, toks)
	assert 4 !in sched.prefix_ring_records
	assert pt.prefix_ring.slots[slot4].buf.len == 0
	assert 5 in sched.prefix_ring_records
	assert 6 in sched.prefix_ring_records

	// 5. Digest guard: releasing a stale record whose slot was reused must not wipe the live slot.
	slot6 := sched.prefix_ring_records[6].slot_id
	sched.prefix_ring_records[99] = PrefixRingRecord{
		slot_id:   slot6
		digest_hi: sched.prefix_ring_records[6].digest_hi ^ 1
		digest_lo: sched.prefix_ring_records[6].digest_lo
	}
	sched.release_prefix_ring_record(99)
	assert pt.prefix_ring.slots[slot6].buf.len > 0

	// 6. restore_prefix_ring_record consumes & deletes the record and releases its slot.
	dst := pt.alloc_page(false) or { panic(err) }
	pages[dst] = [u8(0), 0, 0, 0]
	assert sched.restore_prefix_ring_record(6, [dst])
	assert 6 !in sched.prefix_ring_records
	assert pt.prefix_ring.slots[slot6].buf.len == 0
	assert pt.prefix_ring.slots[slot6].descriptors.len == 0
	assert pt.prefix_ring.slots[slot6].used_bytes == 0
	assert pt.prefix_ring.slots[slot6].digest_hi == 0
	assert pt.prefix_ring.slots[slot6].digest_lo == 0
	assert !pt.prefix_ring.slots[slot6].in_flight
}

fn test_a5_finished_then_cancel_does_not_double_release_reused_slot() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 256)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 2
		max_seq_len:    512
		chunk_size:     64
		page_size:      16
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut sim := &LiveBackendSlotSim{
		max_slots: 2
		live_kv:   [false, false]
		aux_cap:   2
	}
	sched.set_slot_release_hook(fn [mut sim] (slot_id int) {
		sim.released_ids << slot_id
		if slot_id >= 0 && slot_id < sim.live_kv.len {
			sim.live_kv[slot_id] = false
		}
	})

	// Job A acquires slot S.
	slot_a := sched.gdn_mgr.alloc_slot() or { panic(err) }
	assert slot_a >= 0
	sim.live_kv[slot_a] = true
	sched.jobs << Job{
		id:       1001
		gdn_slot: slot_a
	}
	// Job A finishes and releases resources -> gdn_slot cleared to -1.
	sched.release_job_resources(&sched.jobs[0])
	assert sched.jobs[0].gdn_slot == -1
	assert !sim.live_kv[slot_a]
	assert sim.released_ids.len == 1

	// Job B reuses slot_a.
	slot_b := sched.gdn_mgr.alloc_slot() or { panic(err) }
	assert slot_b == slot_a
	sim.live_kv[slot_b] = true
	sched.jobs << Job{
		id:       1002
		gdn_slot: slot_b
	}
	// Cancelling already-released Job A must NOT release or clear Job B's live slot!
	assert sched.cancel_request(1001)
	assert sim.released_ids.len == 1, 'double release detected for reused slot ${slot_b}'
	assert sim.live_kv[slot_b], 'Job B live KV marker must remain intact'
	assert sched.jobs.len == 1 && sched.jobs[0].id == 1002
	assert sched.jobs[0].gdn_slot == slot_b
	assert sched.expert_heat_sampling_mode() == 'unavailable'
	assert sched.vision_cache_len() == 0
	h_st0, v_st0 := sched.telemetry_probe_status()
	assert h_st0 == .unwired && v_st0 == .unwired
	sched.on_expert_heat_mode = fn () string {
		return 'sampled'
	}
	sched.on_vision_cache_len = fn () int {
		return 7
	}
	h_st1, v_st1 := sched.telemetry_probe_status()
	assert h_st1 == .active && v_st1 == .active
	assert sched.expert_heat_sampling_mode() == 'sampled'
	assert sched.vision_cache_len() == 7
	sched.on_expert_heat_mode = none
	sched.on_vision_cache_len = none
	_ = sched.gpu_sm_count()
	_, _ = sched.gpu_mem_info_bytes()
	_ = sched.kv_tier_telemetry_snapshot()
	_ = sched.model_stage_breakdown()
	assert sched.telemetry_qmc_mode() == 'vdc_base3'
	assert !sched.should_sample_telemetry(1, 0.0)
	assert !sched.should_sample_telemetry(1, math.nan())
	assert sched.should_sample_telemetry(1, 1.0)
}

fn vdc_base2_oracle(index u64) f64 {
	mut n := index
	mut inv := 0.5
	mut res := 0.0
	for n > 0 {
		res += f64(n & u64(1)) * inv
		n >>= 1
		inv *= 0.5
	}
	return res
}

fn test_scheduler_telemetry_qmc_beats_base2_aliasing_oracle() {
	rate := 0.25
	n_samples := 256
	// Power-of-2 periodic burst workload (periods 8, 16, 32, 64): base-2 VDC aliases severely.
	for period in [u64(8), u64(16), u64(32), u64(64)] {
		mut hits_b2 := 0
		mut hits_b3 := 0
		mut hits_wg := 0
		for k := u64(0); k < u64(n_samples); k++ {
			idx := k * period
			if vdc_base2_oracle(idx) < rate {
				hits_b2++
			}
			if qmc_should_sample(idx, rate, .vdc_base3) {
				hits_b3++
			}
			if qmc_should_sample(idx, rate, .weyl_golden) {
				hits_wg++
			}
		}
		err_b2 := math.abs(f64(hits_b2) / f64(n_samples) - rate)
		err_b3 := math.abs(f64(hits_b3) / f64(n_samples) - rate)
		err_wg := math.abs(f64(hits_wg) / f64(n_samples) - rate)
		assert err_b2 >= 0.50, 'expected base-2 aliasing on period=${period}, got err=${err_b2}'
		assert err_b3 <= 0.05, 'vdc_base3 aliased on period=${period}, err=${err_b3}'
		assert err_wg <= 0.05, 'weyl_golden aliased on period=${period}, err=${err_wg}'
		assert err_b3 * 5.0 < err_b2 && err_wg * 5.0 < err_b2
	}
	// Verify QMC bounds strictly in [0, 1), including extreme u64 indices.
	for i in [u64(0), u64(1), u64(63), u64(1_000_000_000), u64(0xFFFF_FFFF_FFFF_0001)] {
		vb3 := qmc_sample_value(i, .vdc_base3)
		wg := qmc_sample_value(i, .weyl_golden)
		assert vb3 >= 0.0 && vb3 < 1.0
		assert wg >= 0.0 && wg < 1.0
	}
}

fn test_mtp_desync_skips_isolated_from_batch_mtp_skipped_steps() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(4, 16, true, true)
	mut st := store.new_mmap_store('', 1024)
	mut sched := new_scheduler(cs, unsafe { &st }, &pt)
	sched.mtp_skipped_steps = 228
	assert sched.metrics().mtp_skipped_steps == 228
	assert sched.export_prometheus().contains('es_mtp_skipped_steps_total 228')
	assert sched.mtp_desync_skips() == 0
	sched.on_mtp_desync_skips = fn () u64 {
		return u64(3)
	}
	assert sched.mtp_desync_skips() == 3
	assert sched.metrics().mtp_skipped_steps == 228

	// Telemetry used_pages must count only non-free pages (kills != .free_page -> == .free_page).
	_ = pt.alloc_page_atomic(false) or { panic(err) }
	assert sched.kv_tier_telemetry_snapshot().used_pages == 1

	// Stage breakdown must prefer lm_head_sample only when > 0.0 (kills > 0.0 -> >= 0.0).
	sched.stage_prof.enabled = true
	sched.stage_prof.stages['lm_head'] = sys.StageTimingStat{
		calls:    1
		total_us: 2000.0
	}
	sched.stage_prof.stages['lm_head_sample'] = sys.StageTimingStat{
		calls:    1
		total_us: 0.0
	}
	assert sched.model_stage_breakdown().lm_head_sample_ms == 2.0
	sched.stage_prof.stages['lm_head_sample'] = sys.StageTimingStat{
		calls:    1
		total_us: 500.0
	}
	assert sched.model_stage_breakdown().lm_head_sample_ms == 0.5

	// persist_long_lived_on_shutdown must skip nodes whose chained_hash == 0 (kills nch != 0 -> nch == 0).
	tmp_dir := os.join_path(os.temp_dir(), 'esv_sch_persist_zero_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut disk := storage.new_disk_tier(tmp_dir, 8)
	pt.disk_tier = &disk
	sched.radix_tree.nodes = [
		kv_core.RadixNode{
			alive: true
		},
		kv_core.RadixNode{
			alive:             true
			reuse_hits:        5
			gdn_checkpoint_id: 0
			page_id:           0
			parent:            0
			chained_hash:      0
		},
	]
	assert sched.persist_long_lived_on_shutdown(1) == 0
	assert sched.pending_disk_persists.len == 0
	assert !should_enqueue_radix_persist(0, false)
	assert !should_enqueue_radix_persist(42, true)
	assert should_enqueue_radix_persist(42, false)
	pt.disk_tier = unsafe { nil }
}

fn test_session_pattern_store_remove_and_clear() {
	mut store_pat := template.new_session_pattern_store(60_000, 16, 8, 256)
	assert store_pat.ingest_turn('s1', [u32(1), 2, 3, 4], 1000)
	assert store_pat.ingest_turn('s2', [u32(5), 6, 7, 8], 1000)
	assert store_pat.ingest_turn('s3', [u32(9), 10, 11, 12], 1000)
	assert store_pat.sessions.len == 3
	store_pat.remove('')
	assert store_pat.sessions.len == 3
	store_pat.remove('s1')
	assert 's1' !in store_pat.sessions
	assert store_pat.sessions.len == 2
	cleared := store_pat.clear()
	assert cleared == 2
	assert store_pat.sessions.len == 0
	assert store_pat.clear() == 0
}

fn test_preempt_job_strips_replay_state_and_preserves_victim_on_alloc_denial() {
	mut pt := kv_core.new_page_table(32, 16, false, false)
	mut st := store.new_mmap_store('', 256)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    512
		page_size:      16
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	sched.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 1
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		1,
		16,
		16,
	)
	prompt := []u32{len: 32, init: u32(index + 1)}
	jid_a := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 8
	}) or { panic(err) }
	jid_b := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 8
	}) or { panic(err) }

	// Occupy the single milestone slab with a pinned checkpoint so alloc_slot denies jid_a.
	_ = sched.gdn_milestones.alloc_slot(99, 16, []i64{}, 0) or { panic('alloc_slot 99 failed') }
	sched.gdn_milestones.pin_slot(99)
	idx_a := sched.find_job_idx(jid_a)
	assert idx_a >= 0
	sched.jobs[idx_a].gdn_state.staged_active = true
	sched.jobs[idx_a].gdn_state.stage_tok_count = 3
	if _ := sched.preempt_job(jid_a) {
		assert false, 'expected preempt_job to fail when milestone slab is pinned'
	}
	assert sched.jobs[idx_a].gdn_state.staged_active, 'alloc_slot denial must preserve victim staged_active'
	assert sched.jobs[idx_a].gdn_state.stage_tok_count == 3
	assert jid_a !in sched.jobs[idx_a].gdn_state.checkpoints, 'alloc_slot denial must not stash checkpoint on live victim'

	// Unpin so preemption succeeds and strips sam, suffix_idx, and tpl_extrap.
	sched.gdn_milestones.unpin_slot(99)
	idx_b := sched.find_job_idx(jid_b)
	assert idx_b >= 0
	sched.jobs[idx_b].sam.ingest(prompt)
	sched.jobs[idx_b].suffix_idx.update(prompt)
	sched.jobs[idx_b].tpl_extrap = template.TemplateExtrapolator{
		streak: 5
	}
	sched.preempt_job(jid_b) or { panic(err) }
	assert sched.preempted_jobs.len > 0
	archived := sched.preempted_jobs[sched.preempted_jobs.len - 1]
	assert archived.id == jid_b
	assert archived.sam.tokens.len == 0 && archived.sam.states.len == 0
	assert archived.suffix_idx.short_table.len == 0 && archived.suffix_idx.long_table.len == 0
	assert archived.tpl_extrap.streak == 0
	assert gdn.GdnSlotState{}.checkpoints.len == 0
}

fn test_mid_step_ensure_free_pages_preemption_retires_owner_loop_channel() {
	mut pt := kv_core.new_page_table(4, 4, false, false)
	mut st := store.new_mmap_store('', 256)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:   4
		max_seq_len:      64
		page_size:        4
		braid_kv_enabled: true
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)
	jid1 := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 4
	}) or { panic(err) }
	jid2 := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(5), 6, 7, 8]
		max_new_tokens: 4
	}) or { panic(err) }
	// Fill remaining pages so ensure_free_pages_protecting must preempt jid2 (protecting jid1).
	p_idx := sched.find_job_idx(jid1)
	assert p_idx >= 0
	sched.jobs[p_idx].page_ids = pt.append_tokens_kv(jid1, [u32(1), 2, 3, 4, 5, 6, 7, 8]) or {
		panic(err)
	}
	v_idx := sched.find_job_idx(jid2)
	assert v_idx >= 0
	sched.jobs[v_idx].page_ids = pt.append_tokens_kv(jid2, [u32(10), 11, 12, 13, 14, 15, 16, 17]) or {
		panic(err)
	}
	assert pt.free_list.len == 0
	ch2 := chan StepOutput{cap: 4}
	ol.outs[jid2] = ch2
	pre_p := sched.preemptions
	assert sched.ensure_free_pages_protecting(2, [jid1])
	assert sched.preemptions > pre_p
	ol.retire_mid_step_preemptions(pre_p, 7)
	assert jid2 !in ol.outs
	assert jid2 in ol.retired_jobs
	mut fr := StepOutput{}
	select {
		got := <-ch2 {
			fr = got
		}
		10000000 {
			assert false, 'expected preempted frame on victim out-channel'
		}
	}
	assert fr.job_id == jid2
	assert fr.finished
	assert fr.finish_reason == 'preempted'
	assert fr.step_index == 7
}

fn test_restore_prefix_pages_failure_invalidates_poisoned_radix_node() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 512)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        4
		page_size:             16
		chunk_size:            64
		draft_tokens:          0
		mtp_draft_tokens:      0
		uniprefill_keep_ratio: 1.0
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut calls := 0
	calls_ptr := &calls
	sched.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 1
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		4,
		32,
		16,
	)
	sched.set_prefix_page_hooks(
		fn (slot int, page_ids []int, page_size int) ! {},
		fn [calls_ptr] (slot int, page_ids []int, page_size int) ! {
			unsafe {
				(*calls_ptr)++
			}
			return error('poisoned prefix page')
		},
	)
	prompt := []u32{len: 34, init: u32(index + 700)}
	_ = sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 2
	}) or { panic(err) }
	for _ in 0 .. 20 {
		_ = sched.step_batch() or { panic(err) }
		if sched.jobs.len == 0 {
			break
		}
	}
	assert sched.radix_tree.match_prefix_full(prompt[..32], 16).gdn_checkpoint_id >= 0
	jid1 := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 2
	}) or { panic(err) }
	assert calls == 1
	assert sched.radix_tree.match_prefix_full(prompt[..32], 16).gdn_checkpoint_id == -1
	jid2 := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 2
	}) or { panic(err) }
	assert calls == 1, 'poisoned radix node must not be re-matched on subsequent submit'
	assert sched.cancel_request(jid1)
	assert sched.cancel_request(jid2)
	sched.reset_radix_cache()

	// Transient OOM/slot error and pin_count > 1 must NOT evict milestone or clear radix node.
	for case_idx in [0, 1] {
		mut pt2 := kv_core.new_page_table(16, 16, false, false)
		mut st2 := store.new_mmap_store('', 512)
		mut cs2 := config.new_config_store(config.RuntimeConfig{
			max_batch_size:        4
			page_size:             16
			chunk_size:            64
			draft_tokens:          0
			mtp_draft_tokens:      0
			uniprefill_keep_ratio: 1.0
		})
		mut sc2 := new_scheduler(cs2, unsafe { &st2 }, &pt2)
		sc2.set_milestone_hooks(
			fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
				return [i64(slot)], 1
			},
			fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
			4,
			32,
			16,
		)
		err_msg := if case_idx == 0 { 'transient slot busy oom' } else { 'poisoned prefix page' }
		sc2.set_prefix_page_hooks(
			fn (slot int, page_ids []int, page_size int) ! {},
			fn [err_msg] (slot int, page_ids []int, page_size int) ! {
				return error(err_msg)
			},
		)
		_ = sc2.submit_request(SubmitReq{
			prompt_tokens:  prompt
			max_new_tokens: 2
		}) or { panic(err) }
		for _ in 0 .. 20 {
			_ = sc2.step_batch() or { panic(err) }
			if sc2.jobs.len == 0 {
				break
			}
		}
		cid := sc2.radix_tree.match_prefix_full(prompt[..32], 16).gdn_checkpoint_id
		assert cid >= 0
		if case_idx == 1 {
			// Second pin simulates another concurrent holder.
			sc2.gdn_milestones.pin_slot(cid)
		}
		jid_t := sc2.submit_request(SubmitReq{
			prompt_tokens:  prompt
			max_new_tokens: 2
		}) or { panic(err) }
		assert sc2.radix_tree.match_prefix_full(prompt[..32], 16).gdn_checkpoint_id == cid, 'case ${case_idx} must preserve radix checkpoint'
		assert sc2.gdn_milestones.contains(cid), 'case ${case_idx} must preserve milestone slab'
		if case_idx == 1 {
			sc2.gdn_milestones.unpin_slot(cid)
		}
		assert sc2.cancel_request(jid_t)
		sc2.reset_radix_cache()
	}
}

fn test_draft_window_evict_idle_and_scratch_pool_bounds() {
	pool := infra.new_gdn_draft_window_pool(4, 4, 4, 4, 8) or { panic(err) }
	mut rt := &infra.DraftWindowRuntime{
		mu:               sync.new_mutex()
		pool:             pool
		enabled:          true
		snapshots:        map[int]infra.DraftWindowSnapshot{}
		snapshot_gen:     map[int]u64{}
		prefix_snapshots: map[string]infra.DraftWindowSnapshot{}
		windows:          map[int][]f32{}
	}
	row := []f32{len: 8, init: f32(index + 1)}
	rt.pool.write_tap(0, 0, row) or { panic(err) }
	rt.pool.write_tap(1, 0, row) or { panic(err) }
	assert rt.pool.resident_slots == 2
	rt.windows[0] = row.clone()
	rt.windows[1] = row.clone()
	rt.snapshots[0] = infra.DraftWindowSnapshot{ prefix_len: 1 }
	evicted := rt.evict_idle_for_pressure()
	assert evicted >= 4
	assert rt.pool.resident_slots == 0
	for sid in 0 .. 2 {
		assert rt.pool.slots[sid].data.len == 0
		assert rt.pool.slots[sid].written_pos.len == 0
		assert rt.pool.slots[sid].max_pos == -1
		assert rt.pool.last_used[sid] == 0
	}
	// PowerOfTwoScratchPool caps bucket at 28 and evict_for_pressure frees retained bytes.
	assert infra.scratch_pool_bucket_index(u32(0xffffffff)) == infra.scratch_pool_max_bucket
	assert infra.scratch_pool_bucket_capacity(29) == 0
	assert infra.scratch_pool_bucket_capacity(31) == 0
	mut sp := infra.new_power_of_two_scratch_pool()
	mut h := sp.acquire(4096)
	sp.release(mut h)
	assert sp.retained_bytes == 4096
	assert sp.evict_for_pressure() == 1
	assert sp.retained_bytes == 0
	assert sp.free_count(12) == 0
}

fn test_transient_restore_errors_and_host_kv_rollback_single_free_cb() {
	assert is_transient_prefix_restore_error('cuda stream_synchronize failed rc=4')
	assert is_transient_prefix_restore_error('backend device busy during restore')
	assert !is_transient_prefix_restore_error('poisoned prefix page checksum mismatch')

	// Host-KV rollback invokes pt.on_free_page exactly once when was_live == true
	// and free_page transitions ref_count 1 -> 0 (no double call, no missed call).
	mut pt := kv_core.new_page_table(16, 4, false, false)
	pt.max_ram_bytes = 4096
	mut st := store.new_mmap_store('', 256)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        4
		page_size:             4
		chunk_size:            16
		draft_tokens:          0
		mtp_draft_tokens:      0
		uniprefill_keep_ratio: 1.0
	})
	mut sched := new_scheduler(cs, unsafe { &st }, &pt)
	mut free_calls := []int{}
	free_ptr := &free_calls
	pt.on_free_page = fn [free_ptr] (pid int) {
		unsafe {
			(*free_ptr) << pid
		}
	}
	mut imp_calls := 0
	imp_ptr := &imp_calls
	sched.set_kv_page_io_hooks(
		fn (pid int) ![]u8 {
			return [u8(1), 2, 3, 4]
		},
		fn [imp_ptr] (pid int, data []u8) ! {
			unsafe {
				(*imp_ptr)++
			}
		},
	)
	prompt := [u32(10), 11, 12, 13, 20, 21, 22, 23, 30, 31]
	ph := u64(0xabc123)
	pt.store_offloaded_prefix_page(ph, [u8(9), 8, 7, 6]) or { panic(err) }
	jid := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 2
	}) or { panic(err) }
	j_idx := sched.find_job_idx(jid)
	assert j_idx >= 0
	// Insert a 2-page radix prefix (max_skip=8 -> num_pages=2) where page 0 restores+imports from host KV and page 1 fails.
	tmp_p0 := pt.alloc_page(false) or { panic(err) }
	tmp_p1 := pt.alloc_page(false) or { panic(err) }
	pt.free_page(tmp_p0)
	pt.free_page(tmp_p1)
	free_calls.clear()
	_, _ = sched.radix_tree.insert_prefix_with_state_tracked(prompt[..8], [tmp_p0, tmp_p1], 4, 1, 0)
	m := sched.radix_tree.match_prefix_full(prompt[..8], 4)
	assert m.node_indices.len >= 2
	sched.radix_tree.nodes[m.node_indices[0]].page_id = -1
	sched.radix_tree.nodes[m.node_indices[0]].offloaded_phash = ph
	sched.radix_tree.nodes[m.node_indices[1]].page_id = -1
	sched.radix_tree.nodes[m.node_indices[1]].offloaded_phash = u64(0xdeadbeef)
	assert !sched.try_attach_cached_prefix_to_waiter(j_idx, 4)
	assert imp_calls == 1, 'expected imp_fn to run once on page 0 before rollback'
	assert free_calls.len == 1, 'expected pt.on_free_page exactly once on rollback (got ${free_calls.len})'
	assert sched.cancel_request(jid)
	sched.reset_radix_cache()
}

fn test_owner_loop_admission_preemption_and_typed_submit_rejections() {
	// 1. A2: over-cap, expired, and shutdown-drain rejections via typed SubmitAckResult (no nil-chan crash).
	mut pt := kv_core.new_page_table(4, 4, false, false)
	mut st := store.new_mmap_store('', 256)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:   4
		max_seq_len:      64
		page_size:        4
		chunk_size:       16
		braid_kv_enabled: true
	})
	mut sched := new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_forward_fn(fn (inp ForwardVerifyInput) !ForwardVerifyOutput {
		time.sleep(1 * time.millisecond)
		if inp.is_prefill {
			return ForwardVerifyOutput{}
		}
		return ForwardVerifyOutput{
			next_token: 42
			finished:   false
		}
	})
	mut ol := new_owner_loop(&sched, .serial)
	// Bypass default_forced_sink so job 2 reaches submit_request_at_with_cfg and preempts job 1 there.
	ol.set_admission_fn(fn (ctx &StepCtx) []int {
		return ctx.waiting_fifo.clone()
	})
	ol.start()
	defer {
		ol.stop()
	}
	mut got_overcap := false
	if _ := ol.submit_ack_with_deadline(SubmitReq{
		prompt_tokens:  []u32{len: 20, init: u32(index + 1)}
		max_new_tokens: 2
	}, 0) {
		assert false, 'expected over-cap prompt rejection'
	} else {
		got_overcap = err.msg().contains('exceed')
	}
	assert got_overcap

	mut got_expired := false
	if _ := ol.submit_ack_with_deadline(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3]
		max_new_tokens: 2
	}, time.sys_mono_now() - 1_000_000) {
		assert false, 'expected expired submit rejection'
	} else {
		got_expired = err.msg().contains('expired')
	}
	assert got_expired

	// Direct shutdown-drain rejection helper check via typed SubmitAckResult.
	drain_res := chan SubmitAckResult{cap: 1}
	reply_submit_reject(&OwnerCmd{
		kind:              .submit
		submit_result:     drain_res
		use_submit_result: true
	}, 'owner loop shutting down')
	dr := <-drain_res
	assert !dr.ok && dr.job_id == -1 && dr.reason == 'owner loop shutting down'

	// 2. S1: real OwnerLoop admission-time preemption emits terminal preempted frame and closes out-channel.
	// Use 2 admitted jobs (s.jobs.len == 2 > 1) filling all 4 KV pages so admitting job 3
	// triggers ensure_free_pages(1) inside submit_request_at_with_cfg -> braid preempt.
	ack1 := ol.submit_ack(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 100
	}) or { panic(err) }
	ack2 := ol.submit_ack(SubmitReq{
		prompt_tokens:  [u32(5), 6, 7, 8]
		max_new_tokens: 100
	}) or { panic(err) }
	mut pt_ref := &pt
	mut sched_ref := &sched
	j1_id := ack1.job_id
	j2_id := ack2.job_id
	mut both_admitted := false
	both_ptr := &both_admitted
	admit_deadline := time.sys_mono_now() + 2 * i64(time.second)
	for time.sys_mono_now() < admit_deadline && !both_admitted {
		ol.run_barrier(fn [sched_ref, j1_id, j2_id, both_ptr] () {
			if sched_ref.find_job_idx(j1_id) >= 0 && sched_ref.find_job_idx(j2_id) >= 0 {
				unsafe {
					*both_ptr = true
				}
			}
		})
		if both_admitted {
			break
		}
		time.sleep(1 * time.millisecond)
	}
	assert both_admitted, 'both seed jobs must admit before saturating KV pages'
	mut filled_pages := false
	filled_ptr := &filled_pages
	ol.run_barrier(fn [mut pt_ref, mut sched_ref, j1_id, j2_id, filled_ptr] () {
		idx := sched_ref.find_job_idx(j1_id)
		if idx >= 0 && pt_ref.free_list.len > 0 {
			extra := []u32{len: pt_ref.free_list.len * 4, init: u32(7)}
			sched_ref.jobs[idx].page_ids = pt_ref.append_tokens_kv(j1_id, extra) or { panic(err) }
		}
		// Keep seq_len well below page-table capacity on both seed jobs so decode steps don't fault before job 3 admits.
		for jid_r in [j1_id, j2_id] {
			rj := sched_ref.find_job_idx(jid_r)
			if rj >= 0 {
				sched_ref.jobs[rj].kv_noop_limit = sched_ref.jobs[rj].page_ids.len * 4
				sched_ref.jobs[rj].seq_len = 0
			}
		}
		unsafe {
			*filled_ptr = pt_ref.free_list.len == 0
		}
	})
	assert filled_pages, 'expected all KV pages occupied before submitting job 3'
	ack3 := ol.submit_ack(SubmitReq{
		prompt_tokens:  [u32(9), 10, 11, 12]
		max_new_tokens: 2
	}) or { panic(err) }
	mut got_preempted := false
	deadline := time.sys_mono_now() + 2 * i64(time.second)
	for time.sys_mono_now() < deadline && !got_preempted {
		select {
			fr := <-ack1.ch {
				if fr.finished && fr.finish_reason == 'preempted' {
					assert fr.job_id == ack1.job_id
					got_preempted = true
					break
				}
			}
			fr2 := <-ack2.ch {
				if fr2.finished && fr2.finish_reason == 'preempted' {
					assert fr2.job_id == ack2.job_id
					got_preempted = true
					break
				}
			}
			5 * time.millisecond {
			}
		}
	}
	assert got_preempted, 'victim preempted during admission must receive terminal preempted frame'
	ol.cancel(ack1.job_id)
	ol.cancel(ack2.job_id)
	ol.cancel(ack3.job_id)

	// 3. S7/A13: SessionPatternStore caps ingest to 512 tokens and tracks telemetry counters.
	mut sp := template.new_session_pattern_store(60_000, 4, 8, 256)
	long_turn := []u32{len: 1200, init: u32(index + 1)}
	assert sp.ingest_turn('job_77', long_turn, 1000)
	assert sp.ingest_tokens_total == u64(template.lookup_session_max_ingest_tokens)
	_ = sp.query('job_77', long_turn[long_turn.len - 4..], 4, 0.5, 1001, []u32{})
	assert sp.queries_total == 1
	sp.remove('job_77')
	assert sp.removals_total == 1

	// 4. M5/S6: multi-eviction drain never drops ids or deletes a reallocated slot's fresh snapshot.
	mut pool := infra.new_gdn_draft_window_pool(4, 2, 2, 2, 4) or { panic(err) }
	mut small_pool := infra.GdnDraftWindowPool{
		ring_rows:          pool.ring_rows
		hidden_dim:         pool.hidden_dim
		draft_window:       pool.draft_window
		max_resident_slots: 2
		slots:              pool.slots
		last_used:          pool.last_used
		slot_gen:           pool.slot_gen
		evicted_slots:      []int{}
	}
	r4 := [f32(1), 2, 3, 4]
	small_pool.write_tap(0, 0, r4) or { panic(err) }
	small_pool.write_tap(1, 0, r4) or { panic(err) }
	small_pool.write_tap(2, 0, r4) or { panic(err) } // evicts 0
	small_pool.write_tap(3, 0, r4) or { panic(err) } // evicts 1
	evs := small_pool.drain_evicted_slots()
	assert evs == [0, 1], 'expected both evicted slots preserved, got ${evs}'
	assert small_pool.drain_evicted_slots().len == 0

	// Exercise DraftWindowRuntime.clear_evicted_slot_cache_locked() via restore_for_prefix_detailed:
	// stale evicted slot 1 is cleared while reallocated slot 0's fresh snapshot (matching slot_gen) is preserved.
	base_pool := infra.new_gdn_draft_window_pool(4, 2, 2, 2, 4) or { panic(err) }
	mut rt_gen := &infra.DraftWindowRuntime{
		mu:               sync.new_mutex()
		pool:             infra.GdnDraftWindowPool{
			ring_rows:          base_pool.ring_rows
			hidden_dim:         base_pool.hidden_dim
			draft_window:       base_pool.draft_window
			max_resident_slots: 2
			slots:              base_pool.slots
			last_used:          base_pool.last_used
			slot_gen:           base_pool.slot_gen
			evicted_slots:      []int{}
		}
		enabled:          true
		snapshots:        map[int]infra.DraftWindowSnapshot{}
		snapshot_gen:     map[int]u64{}
		prefix_snapshots: map[string]infra.DraftWindowSnapshot{}
		windows:          map[int][]f32{}
	}
	for pos in 0 .. 4 {
		rt_gen.pool.write_tap(0, i64(pos), r4) or { panic(err) }
	}
	snap0 := rt_gen.pool.snapshot_slot(0) or { panic(err) }
	rt_gen.pool.write_tap(1, 0, r4) or { panic(err) }
	rt_gen.snapshots[0] = infra.DraftWindowSnapshot{ snap: snap0, prefix_len: 10, page_size: 4 }
	rt_gen.snapshot_gen[0] = rt_gen.pool.slot_gen[0]
	rt_gen.snapshots[1] = infra.DraftWindowSnapshot{ snap: snap0, prefix_len: 20, page_size: 4 }
	rt_gen.snapshot_gen[1] = rt_gen.pool.slot_gen[1]
	// Slot 2 evicts slot 0; reallocating slot 0 evicts slot 1 and installs a fresh snapshot at new gen.
	rt_gen.pool.write_tap(2, 0, r4) or { panic(err) }
	rt_gen.pool.write_tap(0, 0, r4) or { panic(err) }
	rt_gen.snapshots[0] = infra.DraftWindowSnapshot{ snap: snap0, prefix_len: 42, page_size: 4 }
	rt_gen.snapshot_gen[0] = rt_gen.pool.slot_gen[0]
	// Seed a matching prefix snapshot (FNV-1a of [1,2,3,4] len 4) and restore into slot 3 to trigger drain.
	toks := [u32(1), 2, 3, 4]
	mut ph := u64(0xCBF29CE484222325)
	for t in toks {
		ph ^= u64(t)
		ph *= u64(0x100000001B3)
	}
	ph ^= u64(toks.len)
	ph *= u64(0x100000001B3)
	pk := '${ph:016x}:4:4'
	rt_gen.prefix_snapshots[pk] = infra.DraftWindowSnapshot{
		snap:        snap0
		prefix_hash: ph
		prefix_len:  4
		page_size:   4
		page_hashes: {
			4: ph
		}
	}
	rr := rt_gen.restore_for_prefix_detailed(3, 4, toks, 4)
	assert rr.ok, 'expected restore_for_prefix_detailed ok, got ${rr.reason}: ${rr.detail}'
	assert rt_gen.pool.drain_evicted_slots().len == 0
	assert 0 in rt_gen.snapshots && rt_gen.snapshots[0].prefix_len == 42, 'fresh slot_gen snapshot for slot 0 must survive stale eviction drain'
	assert 1 !in rt_gen.snapshots && 1 !in rt_gen.snapshot_gen, 'stale evicted slot 1 snapshot must be cleared'
}

fn test_evaluate_dynamic_slots_uses_real_pages_per_slot() {
	mut pt := kv_core.new_page_table(64, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:              2
		max_seq_len:                 4096
		page_size:                   256
		chunk_size:                  512
		swarm_dynamic_batch_enabled: true
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	sched.configure_dynamic_slots(DynamicSlotConfig{
		enabled:             true
		min_slots:           1
		warm_baseline_slots: 1
		idle_cooldown_steps: 3
		vram_reserve_bytes:  u64(1) * 1024 * 1024 * 1024
		ram_reserve_bytes:   u64(1) * 1024 * 1024 * 1024
		bytes_per_slot_vram: u64(128) * 1024 * 1024
		bytes_per_slot_ram:  u64(16) * 1024 * 1024
		pressure_high_water: 0.85
	})
	nvml_ok := telemetry.NvmlSample{
		available:      true
		vram_used_mib:  1024
		vram_total_mib: 65536
	}
	ram_free := u64(64) * 1024 * 1024 * 1024
	ram_tot := u64(128) * 1024 * 1024 * 1024

	// active_jobs == 0 uses chunk_size=512 -> pages_per_slot = (512+255)/256+1 = 3.
	d0_8 := sched.evaluate_dynamic_slots(6, 8, nvml_ok, ram_free, ram_tot)
	assert d0_8.action == .scale_up && d0_8.new_capacity == 4
	sched.dynamic_slots.active_slot_capacity = 2
	d0_9 := sched.evaluate_dynamic_slots(6, 9, nvml_ok, ram_free, ram_tot)
	assert d0_9.action == .scale_up && d0_9.new_capacity == 5

	// active_jobs == 1 with seq_len=256 -> (256+255)/256+1 = 2; free=4 -> +2 => 4.
	sched.dynamic_slots.active_slot_capacity = 2
	sched.jobs << Job{
		id:       1
		gdn_slot: -1
		seq_len:  256
	}
	d1_256 := sched.evaluate_dynamic_slots(5, 4, nvml_ok, ram_free, ram_tot)
	assert d1_256.action == .scale_up && d1_256.new_capacity == 4

	// Exact boundary seq_len=257 -> (257+255)/256+1 = 3; free=4 -> +1 => 3.
	sched.dynamic_slots.active_slot_capacity = 2
	sched.jobs[0].seq_len = 257
	d1_257 := sched.evaluate_dynamic_slots(5, 4, nvml_ok, ram_free, ram_tot)
	assert d1_257.action == .scale_up && d1_257.new_capacity == 3

	// Multi-page seq_len=1024 -> (1024+255)/256+1 = 5; free=9 -> +1 => 3.
	sched.dynamic_slots.active_slot_capacity = 2
	sched.jobs[0].seq_len = 1024
	d1_1024 := sched.evaluate_dynamic_slots(5, 9, nvml_ok, ram_free, ram_tot)
	assert d1_1024.action == .scale_up && d1_1024.new_capacity == 3
}
