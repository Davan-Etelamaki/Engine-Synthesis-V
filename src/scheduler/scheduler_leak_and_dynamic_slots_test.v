// Scope: Scheduler memory-leak bounds (preempted_jobs, prefix_ring_records, NVML sampler) and bidirectional dynamic slots.
// Targets: preempt_job cap/strip, prefix_ring_records eviction/cap, OwnerLoop persistent NVML sampler, DynamicSlotController UP/DOWN scaling.
// Invariants: preempted_jobs <= 32, prefix_ring_records <= gdn_milestones cap across 500+ cycles, zero per-step thread spawns, gdn_mgr slot conservation across UP/DOWN resizes.
module scheduler

import config
import draft
import kv
import substrate

fn test_preempted_jobs_strictly_bounded_and_stripped_across_500_preemptions() {
	mut pt := kv.new_page_table(64, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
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
	mut pt := kv.new_page_table(64, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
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
	mut pt := kv.new_page_table(16, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	// Calling read_nvml_sample_cached 1000 times must never spawn a thread or set inflight.
	ol.nvml_cache_mu.@lock()
	ol.nvml_cached_sample = substrate.NvmlSample{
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
	mut pt := kv.new_page_table(256, 256, false, false)
	mut st := draft.new_mmap_store('', 1024)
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
	nvml_plenty := substrate.NvmlSample{
		available:      true
		vram_used_mib:  20480
		vram_total_mib: 98304
	}
	dec_eval_up := sched.evaluate_dynamic_slots(10, 200, nvml_plenty, u64(64) * 1024 * 1024 * 1024,
		u64(128) * 1024 * 1024 * 1024)
	assert dec_eval_up.action == .scale_up
	assert dec_eval_up.new_capacity == 10
	nvml_tight := substrate.NvmlSample{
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
