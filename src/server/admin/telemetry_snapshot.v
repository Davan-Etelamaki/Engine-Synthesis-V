// Telemetry snapshot projection, host RSS+swap reader, and DSA/prefix-ring
// eviction invalidation helpers shared between server/admin and server/http.
module admin

import config
import contracts
import math
import os
import scheduler
import server.infra
import strconv
import strings
import sync.stdatomic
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
	mut watchdog_rollbacks := 0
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
		watchdog_rollbacks = sched.recovery.stats().watchdog_rollbacks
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
		watchdog_rollbacks:    watchdog_rollbacks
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

pub fn render_host_memory_prometheus(mem sys.HostMemoryBreakdown) string {
	mut sb := strings.new_builder(512)
	sb.write_string('# HELP es_gc_heap_bytes Current Boehm GC heap size in bytes (0 on non-Boehm)\n')
	sb.write_string('# TYPE es_gc_heap_bytes gauge\n')
	sb.write_string('es_gc_heap_bytes ${mem.gc_heap_bytes}\n')
	sb.write_string('# HELP es_gc_free_bytes Current Boehm GC free bytes inside heap (0 on non-Boehm)\n')
	sb.write_string('# TYPE es_gc_free_bytes gauge\n')
	sb.write_string('es_gc_free_bytes ${mem.gc_free_bytes}\n')
	sb.write_string('# HELP es_gc_unmapped_bytes Current Boehm GC unmapped bytes returned to OS (0 on non-Boehm)\n')
	sb.write_string('# TYPE es_gc_unmapped_bytes gauge\n')
	sb.write_string('es_gc_unmapped_bytes ${mem.gc_unmapped_bytes}\n')
	sb.write_string('# HELP es_rss_anon_bytes Process anonymous resident memory bytes from /proc/self/status RssAnon\n')
	sb.write_string('# TYPE es_rss_anon_bytes gauge\n')
	sb.write_string('es_rss_anon_bytes ${mem.rss_anon_bytes}\n')
	sb.write_string('# HELP es_rss_non_gc_anon_bytes Saturating non-GC anonymous RSS bytes: max(0, rss_anon_bytes - gc_heap_bytes)\n')
	sb.write_string('# TYPE es_rss_non_gc_anon_bytes gauge\n')
	sb.write_string('es_rss_non_gc_anon_bytes ${mem.rss_non_gc_anon_bytes}\n')
	return sb.str()
}

pub fn host_memory_json(mem sys.HostMemoryBreakdown) string {
	return '{"process_rss_bytes":${mem.rss_bytes},"rss_anon_bytes":${mem.rss_anon_bytes},"rss_non_gc_anon_bytes":${mem.rss_non_gc_anon_bytes},"gc_heap_bytes":${mem.gc_heap_bytes},"gc_free_bytes":${mem.gc_free_bytes},"gc_unmapped_bytes":${mem.gc_unmapped_bytes}}'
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

// ============================================================================
// Multi-Window Burn-Rate SLOs (SRE Workbook Table 5-8) & Fixed-Bucket Histograms
// ============================================================================

pub const slo_bucket_sec = i64(300)
pub const slo_bucket_count = 864 // 3d = 72h = 864 * 5m buckets (flat fixed buffer)
pub const slo_error_budget_rate = 0.001 // 99.9% SLO availability target
pub const slo_heartbeat_stale_sec = i64(300)

const slo_itl_bounds = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]!
const slo_queue_bounds = [0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0]!

struct SloBucket {
mut:
	bucket_idx i64
	total      u64
	errors     u64
}

pub struct SloRuleStatus {
pub:
	name           string
	severity       string
	long_window    string
	short_window   string
	threshold      f64
	for_sec        i64
	long_burn      f64
	short_burn     f64
	breach_since_s i64
	firing         bool
}

pub struct SloBurnSnapshot {
pub:
	rules             [3]SloRuleStatus
	heartbeat_stale   bool
	heartbeat_missing bool
	heartbeat_age_s   i64
	total_requests    u64
	total_errors      u64
}

// SloBurnState tracks fixed-memory 5m ring buckets for 1h/5m @ 14.4x,
// 6h/30m @ 6x, and 3d/6h @ 1x burn-rate alerting with for: hysteresis
// and monotonic telemetry-sequence missing-heartbeat detection.
pub struct SloBurnState {
pub mut:
	buckets          [slo_bucket_count]SloBucket
	breach_since_s   [3]i64
	started_at_s     i64
	max_seen_s       i64
	last_heartbeat_s i64
	last_tel_seq     u64
	total_requests   u64
	total_errors     u64
}

fn is_finite_nonneg(v f64) bool {
	return v >= 0.0 && !math.is_nan(v) && !math.is_inf(v, 0)
}

fn observe_fixed_hist_atomic(mut buckets [8]u64, sum_bits_ptr &u64, count_ptr &u64, bounds [8]f64, val f64) {
	if !is_finite_nonneg(val) {
		return
	}
	for {
		cur_bits := stdatomic.load_u64(sum_bits_ptr)
		cur_sum := math.f64_from_bits(cur_bits)
		next_sum := cur_sum + val
		if !is_finite_nonneg(next_sum) {
			return
		}
		if stdatomic.compare_and_swap_u64(sum_bits_ptr, cur_bits, math.f64_bits(next_sum)) {
			break
		}
	}
	// Update count then buckets high-to-low so ascending scrapes always observe
	// monotonically non-decreasing reads with b[0] <= ... <= b[7] <= count.
	stdatomic.fetch_add_u64(count_ptr, 1)
	for i := bounds.len - 1; i >= 0; i-- {
		if val <= bounds[i] {
			stdatomic.fetch_add_u64(&buckets[i], 1)
		}
	}
}

fn snapshot_fixed_hist_atomic(buckets &[8]u64, sum_bits_ptr &u64, count_ptr &u64) ([8]u64, f64, u64) {
	mut snap_b := [8]u64{}
	for i in 0 .. 8 {
		snap_b[i] = stdatomic.load_u64(&buckets[i])
	}
	snap_count := stdatomic.load_u64(count_ptr)
	snap_sum := math.f64_from_bits(stdatomic.load_u64(sum_bits_ptr))
	return snap_b, snap_sum, snap_count
}

fn asap_kurtosis(x []f64) f64 {
	n := x.len
	if n == 0 {
		return 0.0
	}
	mut sum := 0.0
	for v in x {
		sum += v
	}
	mean := sum / f64(n)
	mut m2 := 0.0
	mut m4 := 0.0
	for v in x {
		d := v - mean
		d2 := d * d
		m2 += d2
		m4 += d2 * d2
	}
	m2 /= f64(n)
	m4 /= f64(n)
	if m2 <= 1e-30 {
		return 0.0
	}
	return m4 / (m2 * m2)
}

fn asap_roughness(x []f64) f64 {
	if x.len < 2 {
		return 0.0
	}
	m := x.len - 1
	mut sum := 0.0
	for i in 0 .. m {
		sum += x[i + 1] - x[i]
	}
	mu := sum / f64(m)
	mut sum_sq := 0.0
	for i in 0 .. m {
		d := (x[i + 1] - x[i]) - mu
		sum_sq += d * d
	}
	variance := sum_sq / f64(m)
	return if variance > 0.0 { math.sqrt(variance) } else { 0.0 }
}

fn asap_apply_sma(x []f64, prefix []f64, w int, use_direct bool, mut out []f64) {
	n := x.len
	half := w / 2
	for i in 0 .. n {
		mut lo := i - half
		mut hi := lo + w
		if lo < 0 {
			hi -= lo
			lo = 0
		}
		if hi > n {
			lo -= (hi - n)
			hi = n
			if lo < 0 {
				lo = 0
			}
		}
		if use_direct {
			mut s := 0.0
			for j in lo .. hi {
				s += x[j]
			}
			out[i] = s / f64(hi - lo)
		} else {
			out[i] = (prefix[hi] - prefix[lo]) / f64(hi - lo)
		}
	}
}

// asap_smooth_sma applies TS-ASAP kurtosis-preserving smoothing (H165): chooses the
// window w in [1, w_max] minimizing first-difference roughness subject to
// Kurt(Y) >= Kurt(X) so single outage spikes retain 100% amplitude while bursts smooth.
// Runs in O(N * w_max) via prefix sums, falling back to direct window summation when
// dynamic range exceeds 1e8 so post-spike windows avoid catastrophic cancellation.
pub fn asap_smooth_sma(x []f64, w_max int) ([]f64, int) {
	n := x.len
	if n == 0 {
		return []f64{}, 1
	}
	mut best := x.clone()
	if n <= 2 || w_max <= 1 {
		return best, 1
	}
	mut max_abs := 0.0
	mut min_nonzero_abs := 0.0
	for v in x {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return best, 1
		}
		av := math.abs(v)
		if av > max_abs {
			max_abs = av
		}
		if av > 0.0 && (min_nonzero_abs == 0.0 || av < min_nonzero_abs) {
			min_nonzero_abs = av
		}
	}
	use_direct := min_nonzero_abs > 0.0 && max_abs > 1e8 * min_nonzero_abs
	mut prefix := if use_direct { []f64{} } else { []f64{len: n + 1} }
	if !use_direct {
		for i, v in x {
			prefix[i + 1] = prefix[i] + v
		}
	}
	eff_w_max := if w_max > n { n } else { w_max }
	kurt0 := asap_kurtosis(x)
	mut best_rough := asap_roughness(x)
	mut best_w := 1
	mut tmp := []f64{len: n}
	for w in 2 .. eff_w_max + 1 {
		asap_apply_sma(x, prefix, w, use_direct, mut tmp)
		k := asap_kurtosis(tmp)
		r := asap_roughness(tmp)
		if k >= kurt0 && r < best_rough {
			best_rough = r
			best_w = w
			for i in 0 .. n {
				best[i] = tmp[i]
			}
		}
	}
	return best, best_w
}

fn write_fixed_hist_prometheus(mut sb strings.Builder, metric string, help string, bounds [8]f64, buckets [8]u64, sum f64, count u64) {
	sb.write_string('# HELP ${metric} ${help}\n')
	sb.write_string('# TYPE ${metric} histogram\n')
	for i, b in bounds {
		sb.write_string('${metric}_bucket{le="${b:.3f}"} ${buckets[i]}\n')
	}
	sb.write_string('${metric}_bucket{le="+Inf"} ${count}\n')
	sb.write_string('${metric}_sum ${sum:.6f}\n')
	sb.write_string('${metric}_count ${count}\n')
}

const slo_max_forward_skew_sec = i64(30) * 86400

pub fn (mut st SloBurnState) record_outcome(now_s i64, is_error bool) {
	if now_s <= 0 {
		return
	}
	if st.started_at_s == 0 {
		st.started_at_s = now_s
	}
	if st.max_seen_s > 0 && now_s > st.max_seen_s + slo_max_forward_skew_sec {
		return
	}
	if now_s > st.max_seen_s {
		st.max_seen_s = now_s
	}
	bidx := now_s / slo_bucket_sec
	slot := int(bidx % i64(slo_bucket_count))
	if st.buckets[slot].bucket_idx != bidx {
		st.buckets[slot] = SloBucket{
			bucket_idx: bidx
		}
	}
	st.buckets[slot].total++
	st.total_requests++
	if is_error {
		st.buckets[slot].errors++
		st.total_errors++
	}
}

pub fn (mut st SloBurnState) record_heartbeat(now_s i64, tel_seq u64) {
	if now_s <= 0 || tel_seq == 0 {
		return
	}
	if st.started_at_s == 0 {
		st.started_at_s = now_s
	}
	// Monotonic telemetry seq always refreshes last_heartbeat_s (even after a backward clock step).
	if st.last_heartbeat_s == 0 || tel_seq > st.last_tel_seq {
		st.last_tel_seq = tel_seq
		st.last_heartbeat_s = now_s
	}
}

fn (st &SloBurnState) window_burn_rate(now_s i64, cur_bidx i64, window_buckets int) f64 {
	if window_buckets <= 0 || slo_error_budget_rate <= 0.0 {
		return 0.0
	}
	// Sliding partial-bucket overlap prevents a burn-rate cliff to 0.0 right at :00
	// boundaries before new samples arrive in the brand-new 5m bucket.
	elapsed_in_cur := if now_s >= 0 { now_s % slo_bucket_sec } else { i64(0) }
	tail_weight := f64(slo_bucket_sec - elapsed_in_cur) / f64(slo_bucket_sec)
	mut tot_w := 0.0
	mut errs_w := 0.0
	for off := 0; off <= window_buckets && off < slo_bucket_count; off++ {
		bidx := cur_bidx - i64(off)
		if bidx < 0 {
			break
		}
		w := if off == window_buckets { tail_weight } else { 1.0 }
		if w <= 0.0 {
			continue
		}
		slot := int(bidx % i64(slo_bucket_count))
		b := st.buckets[slot]
		if b.bucket_idx == bidx {
			tot_w += f64(b.total) * w
			errs_w += f64(b.errors) * w
		}
	}
	if tot_w <= 0.0 {
		return 0.0
	}
	burn := (errs_w / tot_w) / slo_error_budget_rate
	return if math.is_nan(burn) || math.is_inf(burn, 0) { 0.0 } else { burn }
}

fn (mut st SloBurnState) eval_rule(idx int, now_s i64, cur_bidx i64, name string, severity string, long_label string, short_label string, long_buckets int, short_buckets int, threshold f64, for_sec i64) SloRuleStatus {
	long_burn := st.window_burn_rate(now_s, cur_bidx, long_buckets)
	short_burn := st.window_burn_rate(now_s, cur_bidx, short_buckets)
	breached := long_burn > threshold && short_burn > threshold
	if breached {
		if st.breach_since_s[idx] == 0 || now_s < st.breach_since_s[idx] {
			st.breach_since_s[idx] = now_s
		}
	} else {
		st.breach_since_s[idx] = 0
	}
	since := st.breach_since_s[idx]
	firing := since > 0 && now_s >= since && (now_s - since) >= for_sec
	return SloRuleStatus{
		name:           name
		severity:       severity
		long_window:    long_label
		short_window:   short_label
		threshold:      threshold
		for_sec:        for_sec
		long_burn:      long_burn
		short_burn:     short_burn
		breach_since_s: since
		firing:         firing
	}
}

pub fn (mut st SloBurnState) evaluate(now_s i64) SloBurnSnapshot {
	eff_now := if now_s > 0 { now_s } else { i64(0) }
	if eff_now > 0 && st.started_at_s == 0 {
		st.started_at_s = eff_now
	}
	if st.max_seen_s > 0 && eff_now > st.max_seen_s + slo_max_forward_skew_sec {
		return SloBurnSnapshot{
			heartbeat_stale:   false
			heartbeat_missing: false
			heartbeat_age_s:   0
			total_requests:    st.total_requests
			total_errors:      st.total_errors
		}
	}
	cur_bidx := eff_now / slo_bucket_sec
	r0 := st.eval_rule(0, eff_now, cur_bidx, '1h_5m', 'page', '1h', '5m', 12, 1, 14.4, 120)
	r1 := st.eval_rule(1, eff_now, cur_bidx, '6h_30m', 'page', '6h', '30m', 72, 6, 6.0, 300)
	r2 := st.eval_rule(2, eff_now, cur_bidx, '3d_6h', 'ticket', '3d', '6h', 864, 72, 1.0, 900)
	// Do not false-fire heartbeat_missing during cold-boot grace window (first 300s).
	hb_missing := st.last_heartbeat_s == 0 && st.started_at_s > 0 && eff_now >= st.started_at_s
		&& (eff_now - st.started_at_s) >= slo_heartbeat_stale_sec
	hb_age := if st.last_heartbeat_s > 0 && eff_now >= st.last_heartbeat_s {
		eff_now - st.last_heartbeat_s
	} else {
		i64(0)
	}
	hb_stale := st.last_heartbeat_s > 0 && hb_age > slo_heartbeat_stale_sec
	return SloBurnSnapshot{
		rules:             [r0, r1, r2]!
		heartbeat_stale:   hb_stale
		heartbeat_missing: hb_missing
		heartbeat_age_s:   hb_age
		total_requests:    st.total_requests
		total_errors:      st.total_errors
	}
}

pub fn render_slo_prometheus(snap &SloBurnSnapshot) string {
	mut sb := strings.new_builder(512)
	sb.write_string('# HELP es_slo_burn_rate Multi-window error-budget burn rate (SRE Workbook Table 5-8)\n')
	sb.write_string('# TYPE es_slo_burn_rate gauge\n')
	sb.write_string('# HELP es_slo_burn_alert Multi-window burn-rate alert firing state after for: hysteresis\n')
	sb.write_string('# TYPE es_slo_burn_alert gauge\n')
	for r in snap.rules {
		sb.write_string('es_slo_burn_rate{window="${r.name}",severity="${r.severity}",span="long"} ${r.long_burn:.4f}\n')
		sb.write_string('es_slo_burn_rate{window="${r.name}",severity="${r.severity}",span="short"} ${r.short_burn:.4f}\n')
		alert_i := if r.firing { 1 } else { 0 }
		sb.write_string('es_slo_burn_alert{window="${r.name}",severity="${r.severity}"} ${alert_i}\n')
	}
	stale_i := if snap.heartbeat_stale { 1 } else { 0 }
	missing_i := if snap.heartbeat_missing { 1 } else { 0 }
	sb.write_string('# HELP es_slo_heartbeat_stale Whether telemetry heartbeat exceeded staleness threshold (1 or 0)\n')
	sb.write_string('# TYPE es_slo_heartbeat_stale gauge\n')
	sb.write_string('es_slo_heartbeat_stale ${stale_i}\n')
	sb.write_string('# HELP es_slo_heartbeat_missing Whether no telemetry heartbeat has been observed yet (1 or 0)\n')
	sb.write_string('# TYPE es_slo_heartbeat_missing gauge\n')
	sb.write_string('es_slo_heartbeat_missing ${missing_i}\n')
	sb.write_string('# HELP es_slo_heartbeat_age_seconds Seconds since last advancing telemetry heartbeat\n')
	sb.write_string('# TYPE es_slo_heartbeat_age_seconds gauge\n')
	sb.write_string('es_slo_heartbeat_age_seconds ${snap.heartbeat_age_s}\n')
	return sb.str()
}
