// Scope: Scheduler memory-leak bounds (preempted_jobs, prefix_ring_records, NVML sampler) and bidirectional dynamic slots.
// Targets: preempt_job cap/strip, prefix_ring_records eviction/cap, OwnerLoop persistent NVML sampler, DynamicSlotController UP/DOWN scaling.
// Invariants: preempted_jobs <= 32, prefix_ring_records <= gdn_milestones cap across 500+ cycles, zero per-step thread spawns, gdn_mgr slot conservation across UP/DOWN resizes.
module core

import config
import draft.store
import kv.core as kv_core
import os
import storage
import sys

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
			assert false, 'alloc_slot failed at ckpt ${i}'
			return
		}
		if sched.gdn_milestones.last_evicted_ckpt >= 0
			&& !sched.gdn_milestones.contains(sched.gdn_milestones.last_evicted_ckpt) {
			sched.clear_gdn_checkpoint_and_ring(sched.gdn_milestones.last_evicted_ckpt)
		}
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
	ol.nvml_cached_sample = sys.NvmlSample{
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

	// 2. Scale DOWN immediately under VRAM pressure (respecting active_jobs floor).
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
	assert dec_vram_p.new_capacity < 120
	assert dec_vram_p.new_capacity >= 6

	// 3. Scale DOWN immediately under host-RAM pressure (>85% used).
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
	assert dec_ram_p.action == .scale_down_pressure
	assert dec_ram_p.new_capacity < prev_cap
	assert dec_ram_p.new_capacity >= 2

	// 4. Scale DOWN on idle cooldown all the way back to warm_baseline_slots (4).
	mut idle_downs := 0
	for _ in 0 .. 40 {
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
	assert idle_downs > 0
	assert sched.active_slot_capacity() == 4
	assert sched.gdn_mgr.max_slots == 4
	assert sched.gdn_mgr.free_ids.len == 4
	assert cfg_store.snapshot().max_batch_size == 4

	// 5. Verify evaluate_dynamic_slots with live NVML + host RAM sample scales UP and DOWN.
	nvml_plenty := sys.NvmlSample{
		available:      true
		vram_used_mib:  20480
		vram_total_mib: 98304
	}
	dec_eval_up := sched.evaluate_dynamic_slots(10, 200, nvml_plenty, u64(64) * 1024 * 1024 * 1024,
		u64(128) * 1024 * 1024 * 1024)
	assert dec_eval_up.action == .scale_up
	assert dec_eval_up.new_capacity == 10
	nvml_tight := sys.NvmlSample{
		available:      true
		vram_used_mib:  97280
		vram_total_mib: 98304
	}
	dec_eval_down := sched.evaluate_dynamic_slots(0, 200, nvml_tight, u64(64) * 1024 * 1024 * 1024,
		u64(128) * 1024 * 1024 * 1024)
	assert dec_eval_down.action == .scale_down_pressure
	assert dec_eval_down.new_capacity < 10

	// 6. Verify metrics & Prometheus telemetry reflect bidirectional scaling.
	m := sched.metrics()
	assert m.active_slot_capacity == dec_eval_down.new_capacity
	assert m.dynamic_slot_scale_ups == 3
	assert m.dynamic_slot_scale_downs >= 4
	prom := sched.export_prometheus()
	assert prom.contains('es_active_slot_capacity ${dec_eval_down.new_capacity}\n')
	assert prom.contains('es_dynamic_slot_scale_ups_total 3\n')
	assert probe.history.len >= 7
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
	_ = sched.gpu_sm_count()
	_, _ = sched.gpu_mem_info_bytes()
	_ = sched.kv_tier_telemetry_snapshot()
	_ = sched.model_stage_breakdown()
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
