// Telemetry snapshot projection, host RSS+swap reader, and DSA/prefix-ring
// eviction invalidation helpers shared between server/admin and server/http.
module admin

import config
import contracts
import os
import scheduler
import server.infra
import strconv
import sys

// sched_metrics_to_infra projects scheduler.SchedulerMetrics onto the narrow
// infra.InfraSchedMetrics DTO used by infra.TelemetrySnapshot.
pub fn sched_metrics_to_infra(sm scheduler.SchedulerMetrics) infra.InfraSchedMetrics {
	return infra.InfraSchedMetrics{
		active_jobs:         sm.active_jobs
		prefill_jobs:        sm.prefill_jobs
		decode_jobs:         sm.decode_jobs
		completed_jobs:      sm.completed_jobs
		cancelled_jobs:      sm.cancelled_jobs
		faulted_jobs:        sm.faulted_jobs
		preemptions:         sm.preemptions
		total_decode_tokens: sm.total_decode_tokens
		acc_a:               sm.acc_a
		acc_w:               sm.acc_w
		draft_accept_rate:   sm.draft_accept_rate
		gs_hits:             sm.gs_hits
		gs_misses:           sm.gs_misses
		replay_hits:         sm.replay_hits
		rewinds:             sm.rewinds
		mtp_skipped_steps:   sm.mtp_skipped_steps
		last_graph_bucket:   sm.last_graph_bucket
		radix_prefix_hits:   sm.radix_prefix_hits
		radix_prefix_tokens: sm.radix_prefix_tokens
		radix_cached_pages:  sm.radix_cached_pages
		prefix_ram_pages:    sm.prefix_ram_pages
		prefix_disk_pages:   sm.prefix_disk_pages
		prefix_ram_hits:     sm.prefix_ram_hits
		prefix_disk_hits:    sm.prefix_disk_hits
	}
}

pub fn publish_telemetry_snapshot(mut bus infra.TelemetrySnapshotBus, snap &infra.TelemetrySnapshot) {
	if bus == unsafe { nil } {
		return
	}
	bus.publish(snap)
}

pub fn collect_telemetry_snapshot_from_refs(sched &scheduler.Scheduler, cfg_store &config.ConfigStore) infra.TelemetrySnapshot {
	return collect_telemetry_snapshot_from_refs_ex(sched, cfg_store, true, 0, 0)
}

pub fn collect_telemetry_snapshot_from_refs_ex(sched &scheduler.Scheduler, cfg_store &config.ConfigStore, probe_vram bool, prev_vram_used u64, prev_vram_total u64) infra.TelemetrySnapshot {
	mut up := 0
	mut tp := 0
	mut rp := 0
	mut dp := 0
	mut db := u64(0)
	mut kv_vram_bytes := u64(0)
	mut radix_index_bytes := u64(0)
	mut evicted_pages := u64(0)
	mut dropped_tokens := u64(0)
	mut page_sz := 0
	mut disk_encrypted := false
	mut sm_count := 0
	mut cuda_vram_used := u64(0)
	mut cuda_vram_total := u64(0)
	mut sm := scheduler.SchedulerMetrics{}
	mut r_prom := ''
	mut eager_fb := false
	mut mtp_skips := u64(0)
	mut sb := contracts.StageBreakdownDto{}
	mut expert_mode := 'unavailable'
	mut qmc_mode := 'unavailable'
	mut vis_cache_entries := 0
	mut slots := []infra.ActiveSlotTelemetry{}
	if sched != unsafe { nil } {
		sm = sched.metrics()
		r_prom = sched.export_prometheus()
		eager_fb = sched.recovery.is_eager_fallback()
		tier := sched.kv_tier_telemetry_snapshot()
		up = tier.used_pages
		tp = tier.total_pages
		rp = tier.ram_pages
		dp = tier.disk_pages
		db = tier.disk_bytes
		kv_vram_bytes = tier.kv_vram_bytes
		radix_index_bytes = tier.radix_index_bytes
		evicted_pages = tier.evicted_pages
		page_sz = tier.page_size
		dropped_tokens = if page_sz > 0 { evicted_pages * u64(page_sz) } else { u64(0) }
		disk_encrypted = tier.disk_encrypted
		sm_count = sched.gpu_sm_count()
		if probe_vram {
			vram_free, vram_total := sched.gpu_mem_info_bytes()
			if vram_total > 0 && vram_total >= vram_free {
				cuda_vram_total = vram_total
				cuda_vram_used = vram_total - vram_free
			}
		} else {
			cuda_vram_used = prev_vram_used
			cuda_vram_total = prev_vram_total
		}
		mtp_skips = sched.mtp_desync_skips()
		sb = sched.model_stage_breakdown()
		heat_st, vis_st := sched.telemetry_probe_status()
		expert_mode = if heat_st == .active {
			sched.expert_heat_sampling_mode()
		} else {
			'unavailable'
		}
		qmc_mode = sched.telemetry_qmc_mode()
		vis_cache_entries = if vis_st == .active {
			sched.vision_cache_len()
		} else {
			0
		}
		slots = []infra.ActiveSlotTelemetry{cap: sched.jobs.len}
		for j in sched.jobs {
			phase := if j.prompt_left > 0 {
				'prefill'
			} else if j.is_generating {
				'decode'
			} else {
				'active'
			}
			slots << infra.ActiveSlotTelemetry{
				job_id:           j.id
				phase:            phase
				seq_len:          j.seq_len
				prompt_left:      j.prompt_left
				generated_tokens: j.generated_tokens
				gdn_slot:         j.gdn_slot
				pages:            j.page_ids.len
			}
		}
	} else if cfg_store != unsafe { nil } && cfg_store.snapshot().profile_stages {
		sb = contracts.StageBreakdownDto{
			enabled: true
		}
	}
	return infra.TelemetrySnapshot{
		sched_m:               sched_metrics_to_infra(sm)
		rider_prom:            r_prom
		used_pages:            up
		total_pages:           tp
		ram_pages:             rp
		disk_pages:            dp
		disk_bytes:            db
		eager_fallback:        eager_fb
		mtp_desync_skips:      mtp_skips
		stage_breakdown:       sb
		active_slots:          slots
		sm_count:              sm_count
		cuda_vram_used_bytes:  cuda_vram_used
		cuda_vram_total_bytes: cuda_vram_total
		kv_vram_bytes:         kv_vram_bytes
		radix_index_bytes:     radix_index_bytes
		evicted_pages:         evicted_pages
		dropped_tokens:        dropped_tokens
		xpool_evictions:       sm.xpool_evictions
		page_size:             page_sz
		disk_encrypted:        disk_encrypted
		expert_heat_mode:      expert_mode
		telemetry_qmc_mode:    qmc_mode
		vision_cache_entries:  vis_cache_entries
	}
}

pub fn refresh_telemetry_bus_from_refs(mut bus infra.TelemetrySnapshotBus, sched &scheduler.Scheduler, cfg_store &config.ConfigStore) {
	if bus == unsafe { nil } {
		return
	}
	snap := collect_telemetry_snapshot_from_refs(sched, cfg_store)
	publish_telemetry_snapshot(mut bus, &snap)
}

pub fn refresh_telemetry_bus_from_refs_ex(mut bus infra.TelemetrySnapshotBus, sched &scheduler.Scheduler, cfg_store &config.ConfigStore, probe_vram bool, prev_vram_used u64, prev_vram_total u64) (u64, u64) {
	if bus == unsafe { nil } {
		return prev_vram_used, prev_vram_total
	}
	snap := collect_telemetry_snapshot_from_refs_ex(sched, cfg_store, probe_vram, prev_vram_used,
		prev_vram_total)
	publish_telemetry_snapshot(mut bus, &snap)
	return snap.cuda_vram_used_bytes, snap.cuda_vram_total_bytes
}

pub fn read_process_rss_plus_swap_bytes() u64 {
	raw := os.read_file('/proc/self/status') or {
		return sys.read_process_rss_bytes()
	}
	mut rss_kib := u64(0)
	mut swap_kib := u64(0)
	for line in raw.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.starts_with('VmRSS:') {
			fields := trimmed.fields()
			if fields.len >= 2 {
				rss_kib = strconv.parse_uint(fields[1], 10, 64) or {
					eprintln('[host_rss_watchdog] WARN: invalid VmRSS field: ${err}')
					u64(0)
				}
			}
		} else if trimmed.starts_with('VmSwap:') {
			fields := trimmed.fields()
			if fields.len >= 2 {
				swap_kib = strconv.parse_uint(fields[1], 10, 64) or {
					eprintln('[host_rss_watchdog] WARN: invalid VmSwap field: ${err}')
					u64(0)
				}
			}
		}
	}
	total_kib := if swap_kib > (~u64(0)) - rss_kib { ~u64(0) } else { rss_kib + swap_kib }
	return if total_kib > (~u64(0)) / 1024 { ~u64(0) } else { total_kib * 1024 }
}

pub fn release_prefix_ring_entry(mut pt_ref scheduler.PageTable, mut sched_ref scheduler.Scheduler, cid int) {
	if cid < 0 || sched_ref == unsafe { nil } {
		return
	}
	if rec := sched_ref.prefix_ring_records[cid] {
		sched_ref.prefix_ring_records.delete(cid)
		if pt_ref != unsafe { nil } && rec.slot_id >= 0
			&& rec.slot_id < pt_ref.prefix_ring.slots.len {
			sl := pt_ref.prefix_ring.slots[rec.slot_id]
			if sl.digest_hi == rec.digest_hi && sl.digest_lo == rec.digest_lo {
				pt_ref.prefix_ring.release_slot(rec.slot_id)
			}
		}
	}
}

struct DsaNodeDepth {
	idx   int
	depth int
}

pub fn invalidate_evicted_dsa_pages(mut pt_ref scheduler.PageTable, mut sched_ref scheduler.Scheduler, evicted_pids []int) int {
	if evicted_pids.len == 0 {
		return 0
	}
	mut ev_set := map[int]bool{}
	for pid in evicted_pids {
		if pid >= 0 {
			ev_set[pid] = true
		}
	}
	if ev_set.len == 0 {
		return 0
	}
	mut invalidated_nodes := 0
	mut evicted_ckpts := map[int]bool{}
	mut free_candidates := map[int]bool{}
	for pid, _ in ev_set {
		free_candidates[pid] = true
	}
	if sched_ref != unsafe { nil } {
		mut rt := &sched_ref.radix_tree
		n_nodes := rt.nodes.len
		// Collect every alive node referencing an evicted DSA page_id (directly or in
		// compacted_page_ids) plus all alive descendants so prefix matching never
		// traverses past an evicted page or reuses a dependent GDN checkpoint.
		mut hit_nodes := map[int]bool{}
		for i := 1; i < n_nodes; i++ {
			if !rt.nodes[i].alive {
				continue
			}
			mut matches := rt.nodes[i].page_id in ev_set
			if !matches {
				for cpid in rt.nodes[i].compacted_page_ids {
					if cpid in ev_set {
						matches = true
						break
					}
				}
			}
			if matches {
				hit_nodes[i] = true
			}
		}
		mut queue := []int{cap: hit_nodes.len}
		for idx, _ in hit_nodes {
			queue << idx
		}
		for q := 0; q < queue.len; q++ {
			cur := queue[q]
			for _, child_idx in rt.nodes[cur].children {
				if child_idx > 0 && child_idx < n_nodes && rt.nodes[child_idx].alive
					&& child_idx !in hit_nodes {
					hit_nodes[child_idx] = true
					queue << child_idx
				}
			}
		}
		if hit_nodes.len > 0 {
			// Compute depth from root (bounded by n_nodes) and sort ascending so reverse
			// iteration always unlinks descendants before ancestors (zero hollow zombies).
			mut ordered := []DsaNodeDepth{cap: queue.len}
			for idx in queue {
				mut depth := 0
				mut cur := idx
				for steps := 0; steps < n_nodes && cur > 0 && cur < n_nodes; steps++ {
					p := rt.nodes[cur].parent
					if p < 0 || p >= n_nodes {
						break
					}
					depth++
					cur = p
				}
				ordered << DsaNodeDepth{
					idx:   idx
					depth: depth
				}
			}
			ordered.sort(a.depth < b.depth)
			for q := ordered.len - 1; q >= 0; q-- {
				idx := ordered[q].idx
				if idx <= 0 || idx >= n_nodes || !rt.nodes[idx].alive {
					continue
				}
				pid := rt.nodes[idx].page_id
				cid := rt.nodes[idx].gdn_checkpoint_id
				parent_idx := rt.nodes[idx].parent
				bh := rt.nodes[idx].block_hash
				comp_ev := rt.nodes[idx].compacted_page_ids.clone()
				rt.nodes[idx].page_id = -1
				rt.nodes[idx].compacted_page_ids = []int{}
				rt.nodes[idx].compacted_offloaded_phashes = []u64{}
				rt.nodes[idx].offloaded_phash = 0
				rt.nodes[idx].offloaded_to_ram = false
				rt.nodes[idx].gdn_checkpoint_id = -1
				rt.nodes[idx].photon_coarse_len = 0
				for cpid in comp_ev {
					if cpid >= 0 {
						free_candidates[cpid] = true
						if rt.total_pages > 0 {
							rt.total_pages--
						}
					}
				}
				if pid >= 0 {
					free_candidates[pid] = true
					if rt.total_pages > 0 {
						rt.total_pages--
					}
					if parent_idx > 0 && parent_idx < n_nodes
						&& rt.nodes[parent_idx].vram_child_count > 0 {
						rt.nodes[parent_idx].vram_child_count--
					}
				}
				if cid >= 0 {
					evicted_ckpts[cid] = true
				}
				if rt.nodes[idx].children.len == 0 {
					if parent_idx >= 0 && parent_idx < n_nodes {
						rt.nodes[parent_idx].children.delete(bh)
					}
					rt.nodes[idx].alive = false
					rt.nodes[idx].chained_hash = 0
					rt.nodes[idx].tokens = []u32{}
					rt.nodes[idx].keys_u64 = []u64{}
					rt.nodes[idx].access_count = 0
					rt.nodes[idx].reuse_hits = 0
					rt.nodes[idx].disk_persisted = false
					rt.nodes[idx].vram_child_count = 0
					rt.remove_portfolio_entry(idx)
					rt.free_nodes << idx
				}
				invalidated_nodes++
			}
			rt.lru_heap_ready = false
		}
		for cid, _ in evicted_ckpts {
			rt.clear_gdn_checkpoint(cid)
			mut is_pinned := false
			if slab_idx := sched_ref.gdn_milestones.slab_id_to_idx[cid] {
				if slab_idx >= 0 && slab_idx < sched_ref.gdn_milestones.slabs.len
					&& sched_ref.gdn_milestones.slabs[slab_idx].id == cid
					&& sched_ref.gdn_milestones.slabs[slab_idx].pin_count > 0 {
					is_pinned = true
				}
			}
			if !is_pinned {
				sched_ref.gdn_milestones.evict_slot(cid)
				release_prefix_ring_entry(mut pt_ref, mut sched_ref, cid)
			}
		}
	}
	if pt_ref != unsafe { nil } {
		for pid, _ in free_candidates {
			if pid < 0 || pid >= pt_ref.pages.len {
				continue
			}
			if pt_ref.pages[pid].state == .free_page {
				continue
			}
			if (pt_ref.pinned_sys_pages[pid] or { 0 }) > 0 || pt_ref.pages[pid].ref_count > 1
				|| pt_ref.pages[pid].owner_count > 0 {
				continue
			}
			pt_ref.free_page(pid)
		}
	}
	return invalidated_nodes
}
