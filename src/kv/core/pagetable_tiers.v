module core

import contracts
import cuda
import kv.alloc
import kv.codecs

// SnapRetentionScore ranks a prefix page for SnapKV retention.
struct SnapRetentionScore {
	pid         int
	score       f64
	last_access u64
}

// policy_snap_kept_pages computes the SnapKV retained prefix page set once per
// eviction scan instead of rescanning every prefix page per candidate, keeping
// retention selection O(P log P) rather than O(P^2).
fn (pt &PageTable) policy_snap_kept_pages() map[int]bool {
	mut kept := map[int]bool{}
	if !pt.snap_kv.enabled || pt.snap_kv.obs_window <= 0 {
		return kept
	}
	mut visited := map[int]bool{}
	mut scored := []SnapRetentionScore{}
	for p in pt.pages {
		if p.state == .free_page || p.seq_id < 0 || visited[p.seq_id] {
			continue
		}
		visited[p.seq_id] = true
		pids := pt.seq_pages[p.seq_id] or { continue }
		if pids.len == 0 {
			continue
		}
		ps := if pt.page_size > 0 { pt.page_size } else { 1 }
		seq_len := pt.seq_lens[p.seq_id] or { pids.len * ps }
		if seq_len <= pt.snap_kv.obs_window {
			continue
		}
		mut obs_pages := (pt.snap_kv.obs_window + ps - 1) / ps
		if obs_pages > pids.len {
			obs_pages = pids.len
		}
		obs_start := pids.len - obs_pages
		budget := pt.effective_kv_budget(seq_len)
		kept_tokens := if budget > pt.snap_kv.obs_window {
			budget - pt.snap_kv.obs_window
		} else {
			0
		}
		mut kept_pages := if kept_tokens > 0 { (kept_tokens + ps - 1) / ps } else { 0 }
		if kept_pages > obs_start {
			kept_pages = obs_start
		}
		if kept_pages <= 0 {
			continue
		}
		scored.clear()
		for j in 0 .. obs_start {
			qpid := pids[j]
			if qpid < 0 || qpid >= pt.pages.len {
				continue
			}
			scored << SnapRetentionScore{
				pid:         qpid
				score:       f64(pt.retrieval_score(qpid))
				last_access: pt.pages[qpid].last_access
			}
		}
		if scored.len == 0 {
			continue
		}
		scored.sort_with_compare(fn (a &SnapRetentionScore, b &SnapRetentionScore) int {
			if a.score > b.score {
				return -1
			}
			if a.score < b.score {
				return 1
			}
			if a.last_access > b.last_access {
				return -1
			}
			if a.last_access < b.last_access {
				return 1
			}
			return 0
		})
		if kept_pages >= scored.len {
			for sc in scored {
				kept[sc.pid] = true
			}
		} else {
			cut := scored[kept_pages - 1]
			for sc in scored {
				// Match the original strictly-better rank rule: every page tied
				// with the cutoff keeps its retained slot.
				if sc.score > cut.score || (sc.score == cut.score && sc.last_access >= cut.last_access) {
					kept[sc.pid] = true
				}
			}
		}
	}
	return kept
}

// SeqPolicyBonus holds the per-sequence policy constants computed once per
// eviction scan so each candidate page's retention bonus is O(1).
struct SeqPolicyBonus {
mut:
	n_pages         int
	sink_pages      int
	window_pages    int
	is_duo          bool
	ret_frac        f64
	effective_pages int
	is_pyramid      bool
	deep_pages      int
	is_snap         bool
	obs_start       int
}

// policy_seq_bonus computes the sequence-level policy constants once: budgets,
// head-rotation fraction, and observation-window boundaries depend only on the
// sequence length, once per candidate instead of once per candidate page.
fn (pt &PageTable) policy_seq_bonus(seq_id int, pids []int) SeqPolicyBonus {
	ps := if pt.page_size > 0 { pt.page_size } else { 1 }
	seq_len := pt.seq_lens[seq_id] or { pids.len * ps }
	n_pages := pids.len
	mut c := SeqPolicyBonus{
		n_pages: n_pages
	}
	// DuoAttention: every head needs the sink and local streaming window; the
	// remaining prefix pages are needed only by the rotated retrieval heads.
	// Head rotation is a permutation per layer, so every layer has the same
	// retrieval head count; one layer count is the exact average fraction.
	if pt.duo_attn.enabled && n_pages > 1 {
		c.is_duo = true
		c.sink_pages = if pt.duo_attn.sink_tokens > 0 {
			(pt.duo_attn.sink_tokens + ps - 1) / ps
		} else {
			0
		}
		c.window_pages = if pt.duo_attn.window_tokens > 0 {
			(pt.duo_attn.window_tokens + ps - 1) / ps
		} else {
			0
		}
		heads := if pt.vmm_num_kv_heads > 0 { pt.vmm_num_kv_heads } else { 1 }
		c.ret_frac = pt.duo_retention_fraction_with_mask(0, heads, []u8{}) or { panic(err) }
		effective := pt.effective_kv_budget(seq_len)
		c.effective_pages = if effective > 0 { (effective + ps - 1) / ps } else { 0 }
	}
	// PyramidKV: upper layers keep only a shrinking token budget; pages within
	// the deepest layer budget are retained ahead of pages only lower layers use.
	if pt.pyramid_kv.enabled {
		c.is_pyramid = true
		layers := if pt.pyramid_kv.num_layers > 0 { pt.pyramid_kv.num_layers } else { 1 }
		deep_budget := pt.layer_kv_budget(layers - 1, seq_len)
		c.deep_pages = if deep_budget > 0 { (deep_budget + ps - 1) / ps } else { 0 }
	}
	// SnapKV: always retain the observation window boundary; retained prefix
	// pages additionally use the precomputed snap_kept set.
	if pt.snap_kv.enabled && pt.snap_kv.obs_window > 0 && seq_len > pt.snap_kv.obs_window {
		c.is_snap = true
		mut obs_pages := (pt.snap_kv.obs_window + ps - 1) / ps
		if obs_pages > n_pages {
			obs_pages = n_pages
		}
		c.obs_start = n_pages - obs_pages
	}
	return c
}

// policy_bonus_at evaluates the active KV policy protection weight for one page
// from the precomputed sequence constants and SnapKV kept set. Higher values
// make GDSF/LRU eviction pick other pages first; disabled policies contribute
// 0.0, preserving the historical LRU/GDSF order.
fn (pt &PageTable) policy_bonus_at(pi int, pid int, c &SeqPolicyBonus, snap_kept map[int]bool) f64 {
	mut bonus := 0.0
	if c.is_duo {
		is_sink := pi < c.sink_pages
		is_window := c.window_pages > 0 && pi >= c.n_pages - c.window_pages
		if is_sink || is_window {
			bonus += 2.0
		} else {
			weight := if pi < c.effective_pages { 1.0 } else { 0.25 }
			bonus += c.ret_frac * weight
		}
	}
	if c.is_pyramid && pi < c.deep_pages {
		bonus += 1.0
	}
	if c.is_snap {
		if pi >= c.obs_start {
			bonus += 3.0
		} else if snap_kept[pid] {
			bonus += 2.0
		}
	}
	return bonus
}

// policy_retention_bonus_map precomputes the active KV policy protection weight
// for every live page in one O(P) pass per eviction scan. Sequence metadata
// (budgets, head-rotation fraction, window boundaries) is computed once per
// sequence instead of once per candidate page, and the page's sequence index is
// obtained by scanning each sequence's page list once.
fn (pt &PageTable) policy_retention_bonus_map(snap_kept map[int]bool) map[int]f64 {
	mut out := map[int]f64{}
	for sid, pids in pt.seq_pages {
		if pids.len == 0 {
			continue
		}
		c := pt.policy_seq_bonus(sid, pids)
		for pi, pid in pids {
			if pid < 0 || pid >= pt.pages.len {
				continue
			}
			if pt.pages[pid].seq_id != sid {
				continue
			}
			if pid in out {
				// Keep the first matching index, mirroring the original linear scan.
				continue
			}
			out[pid] = pt.policy_bonus_at(pi, pid, &c, snap_kept)
		}
	}
	return out
}

pub fn (pt &PageTable) find_cold_vram_page() ?int {
	return pt.find_cold_vram_page_excluding([]int{})
}

fn (pt &PageTable) find_cold_vram_page_excluding(protect_seq_ids []int) ?int {
	snap_kept := pt.policy_snap_kept_pages()
	bonus_map := pt.policy_retention_bonus_map(snap_kept)
	mut best_pid := -1
	mut best_tick := u64(0xffffffffffffffff)
	mut best_bonus := f64(1e300)
	for pass := 0; pass < 3; pass++ {
		best_pid = -1
		best_tick = u64(0xffffffffffffffff)
		best_bonus = f64(1e300)
		for p in pt.pages {
			if p.state == .free_page || p.tier != .vram || p.ref_count != 1 {
				continue
			}
			if pt.is_page_pinned_sys(p.page_id) || !pt.is_page_fence_retired(p.page_id) {
				continue
			}
			if protect_seq_ids.len > 0 && p.seq_id in protect_seq_ids {
				continue
			}
			if pass == 0 && (p.state != .nvfp4_sealed || pt.is_user_branch_page(p.page_id)) {
				continue
			}
			if pass == 1 && (p.state == .fp16_sink || pt.is_user_branch_page(p.page_id)) {
				continue
			}
			if pass == 2 && p.state == .fp16_sink {
				continue
			}
			bonus := bonus_map[p.page_id] or { 0.0 }
			if bonus < best_bonus || (bonus == best_bonus && p.last_access < best_tick) {
				best_bonus = bonus
				best_tick = p.last_access
				best_pid = p.page_id
			}
		}
		if best_pid >= 0 {
			return best_pid
		}
	}
	return none
}

fn (mut pt PageTable) evict_ram_lru_if_needed(incoming_phash u64) {
	if pt.ram_tier_limit_pages <= 0 || pt.ram_pages.len < pt.ram_tier_limit_pages
		|| incoming_phash in pt.ram_pages {
		return
	}
	mut need := pt.ram_pages.len - pt.ram_tier_limit_pages + 1
	// Asymmetric cache reclaims in tile-aligned batches so later admissions do
	// not pay per-page eviction synchronization on the same tile group.
	if pt.asym_cache.enabled {
		need = pt.aligned_evict_pages(need)
	}
	mut evicted := 0
	for evicted < need && pt.ram_pages.len > 0 {
		mut oldest_k := u64(0)
		mut oldest_tick := u64(0xffffffffffffffff)
		mut found := false
		for k, rp in pt.ram_pages {
			if rp.last_access < oldest_tick {
				oldest_tick = rp.last_access
				oldest_k = k
				found = true
			}
		}
		if !found {
			break
		}
		if pt.disk_tier != unsafe { nil } {
			pt.demote_ram_to_disk(oldest_k) or {
				// Contract (Case C): match evict_ram_for_incoming_bytes — drop un-demotable
				// entries under budget pressure so RAM usage cannot pin and leak unboundedly.
				eprintln('[pagetable] demote_ram_to_disk failed for page ${oldest_k}: ${err}; dropping from RAM')
				pt.drop_ram_evicted_page(oldest_k)
				u64(0)
			}
		} else {
			pt.drop_ram_evicted_page(oldest_k)
		}
		evicted++
	}
}

// evict_one_host_kv_page spills the lowest-GDSF host-pool page to DiskTier when
// attached (and not deferred) before removing it from host_kv_pool/ram_pages and
// firing on_evict_offloaded if dropped without spilling.
fn (mut pt PageTable) evict_one_host_kv_page(defer_disk_demote bool) bool {
	if ev_seq, ev_pi := pt.host_kv_pool.peek_lowest_gdsf() {
		if !defer_disk_demote && ev_pi == 0 && pt.disk_tier != unsafe { nil }
			&& ev_seq in pt.ram_pages {
			if _ := pt.demote_ram_to_disk(ev_seq) {
				return true
			}
		}
		evicted_seq, evicted_pi := pt.host_kv_pool.evict_lowest_gdsf() or { return false }
		if evicted_pi == 0 && evicted_seq in pt.ram_pages {
			pt.ram_delete_page(evicted_seq)
			pt.notify_offloaded_evicted(evicted_seq)
		}
		return true
	}
	return false
}

// evict_host_kv_for_pressure delegates pressure eviction to the canonical
// HostKvStreamPool helper so ram_pages and on_evict_offloaded hooks stay
// synchronized with evicted host entries.
pub fn (mut pt PageTable) evict_host_kv_for_pressure(target_free_bytes u64) (int, u64) {
	return pt.host_kv_pool.evict_for_pressure_with_hook(target_free_bytes, fn [mut pt] (ev_seq u64, ev_pi int) {
		if ev_pi == 0 && ev_seq in pt.ram_pages {
			pt.ram_delete_page(ev_seq)
			pt.notify_offloaded_evicted(ev_seq)
		}
	})
}

pub fn (mut pt PageTable) demote_to_ram(phys_id int) !u64 {
	if phys_id < 0 || phys_id >= pt.pages.len || pt.pages[phys_id].state == .free_page {
		return error('cannot demote invalid or free page ${phys_id}')
	}
	mut p := pt.pages[phys_id]
	mut phash := p.phash
	if phash == 0 {
		pt.access_tick++
		phash = codecs.splitmix64((pt.access_tick << 32) | u64(u32(phys_id + 1)))
		if phash == 0 {
			phash = 1
		}
		pt.pages[phys_id].phash = phash
	}
	pt.access_tick++
	if pt.max_ram_bytes > 0 && p.data.len > 0 && u64(p.data.len) > pt.max_ram_bytes {
		if pt.disk_tier != unsafe { nil } {
			return pt.demote_to_disk_with_payload(phys_id, p.data)!
		}
		return error('RAM tier full (${p.data.len} > ${pt.max_ram_bytes}); refusing eviction for oversized phash ${phash}')
	}
	// H269: free RAM page/byte budget strictly before inserting into host_kv_pool or ram_pages.
	pt.evict_ram_lru_if_needed(phash)
	if pt.max_ram_bytes > 0 && p.data.len > 0 {
		pt.evict_ram_for_incoming_bytes(phash, u64(p.data.len), false)
	}
	mut stored_in_pool := false
	pool_configured := pt.host_kv_pool.max_host_bytes > 0 || pt.host_kv_pool.resident_budget_pages > 0
	if pool_configured && p.data.len > 0 && pt.host_kv_pool.can_ever_fit(u64(p.data.len)) {
		stored_in_pool = pt.put_page_with_evict(phash, p.data, false)
	}
	if p.data.len > 0 && !stored_in_pool {
		if pt.max_ram_bytes > 0 {
			old_sz := pt.ram_existing_unpending_bytes(phash, false)
			live_ram := if pt.ram_bytes_used >= old_sz { pt.ram_bytes_used - old_sz } else { 0 }
			if u64(p.data.len) > pt.max_ram_bytes || live_ram > pt.max_ram_bytes - u64(p.data.len) {
				if pt.disk_tier != unsafe { nil } {
					return pt.demote_to_disk_with_payload(phys_id, p.data) or {
						pt.cleanup_orphaned_ram_entry(phash)
						return err
					}
				}
				pt.cleanup_orphaned_ram_entry(phash)
				return error('RAM tier full (${live_ram} + ${p.data.len} > ${pt.max_ram_bytes}); refusing V-heap retention for phash ${phash}')
			}
		}
		cuda.guard_host_ram_alloc(u64(p.data.len), 'kv.pagetable.ram_tier') or {
			pt.cleanup_orphaned_ram_entry(phash)
			return err
		}
		if pool_configured {
			// Clear any prior smaller host_kv_pool entry so reads never return stale data.
			pt.host_kv_pool.remove_page(phash, 0)
		}
	}
	if !stored_in_pool && p.data.len == 0 && pool_configured {
		pt.host_kv_pool.remove_page(phash, 0)
	}
	pt.ram_insert_page(phash, &ArchivedPage{
		phash:       phash
		tier:        .ram
		was_sink:    p.state == .fp16_sink
		tok_count:   p.tok_count
		last_access: pt.access_tick
		byte_len:    p.data.len
		data:        if stored_in_pool { []u8{} } else { p.data }
	})
	pt.ram_lru_touch(phash)
	if !pt.mark_page_offloaded_copy(phys_id, true) {
		eprintln('[pagetable] WARN: mark_page_offloaded_copy failed for phys_id=${phys_id}')
	}
	if pt.disk_tier != unsafe { nil } && p.seq_id >= 0 && phash != 0 && p.data.len > 0 {
		st := pt.provenance.stamps[phys_id] or { pt.provenance.issue_stamp(phys_id) }
		_ = pt.branch_wb.enqueue(u64(p.seq_id), phash, st, p.data)
	}
	pt.evictions_to_ram++
	if pt.max_ram_bytes > 0 && pt.ram_bytes_used > pt.max_ram_bytes {
		excess := pt.ram_bytes_used - pt.max_ram_bytes
		avail := if pt.max_ram_bytes > excess { pt.max_ram_bytes - excess } else { u64(0) }
		_ = pt.enforce_os_ram_floor(avail, pt.max_ram_bytes)
	}
	if pt.xpool_reclaim && pt.pages[phys_id].ref_count == 0 && !pt.is_page_owned_by_active_seq(phys_id) {
		pt.reset_page_to_free(phys_id)
	} else {
		pt.pages[phys_id].tier = .ram
		pt.pages[phys_id].data = []u8{}
	}
	return phash
}

pub fn (mut pt PageTable) promote_from_ram(phash u64) !int {
	mut was_sink := false
	mut tok_count := 0
	mut data := []u8{}
	mut found := false
	in_host_pool := pt.host_kv_pool.has_page(phash, 0)
	if rp := pt.ram_pages[phash] {
		was_sink = rp.was_sink
		tok_count = rp.tok_count
		if !in_host_pool {
			data = rp.data
		}
		found = true
	}
	if in_host_pool {
		data = pt.host_kv_pool.get_page_tracked(phash, 0)!
		if tok_count <= 0 {
			tok_count = if data.len / 4 <= pt.page_size {
				data.len / 4
			} else {
				pt.page_size
			}
		}
		found = true
	}
	if !found {
		return error('page ${phash} not in RAM tier')
	}
	pid := pt.alloc_page_atomic(was_sink)!
	pt.pages[pid].phash = phash
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	pt.ram_delete_page(phash)
	pt.host_kv_pool.remove_page(phash, 0)
	pt.prefix_ram_hits++
	pt.restores++
	return pid
}

// restore_page_from_host restores an evicted page stored in HostKvStreamPool
// back into VRAM, updating hit/restore counters and hot-slot tracking.
pub fn (mut pt PageTable) restore_page_from_host(seq_id u64, page_idx int, is_sink bool) !int {
	data := pt.host_kv_pool.get_page_tracked(seq_id, page_idx)!
	pid := pt.alloc_page(is_sink)!
	tok_count := if data.len / 4 <= pt.page_size { data.len / 4 } else { pt.page_size }
	pt.pages[pid].phash = pt.host_kv_pool.page_phash(seq_id, page_idx)
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	_, _ = pt.host_kv_pool.touch_hot_slot(seq_id, page_idx)
	pt.prefix_ram_hits++
	pt.restores++
	return pid
}

// restore_page_from_host_h2d restores a pinned host RAM page to VRAM, issuing an
// async H2D copy when CUDA is enabled and dst_dev is non-nil, plus CPU buffer restore.
pub fn (mut pt PageTable) restore_page_from_host_h2d(seq_id u64, page_idx int, is_sink bool, dst_dev voidptr, stream cuda.Stream) !int {
	if cuda.is_cuda_enabled() && dst_dev != unsafe { nil } {
		nbytes, did_sync := pt.host_kv_pool.get_page_h2d_async_sync_info(seq_id, page_idx, dst_dev,
			stream)!
		// Compressed restores already synchronize inside get_page_h2d_async_sync_info before
		// freeing pinned staging memory; only uncompressed async H2D needs sync here.
		if !did_sync {
			sync_rc := cuda.stream_synchronize(stream)
			if sync_rc != 0 {
				return error('cudaStreamSynchronize after H2D restore failed for seq=${seq_id} page=${page_idx} (rc=${sync_rc})')
			}
		}
		pid := pt.alloc_page(is_sink)!
		tok_count := if nbytes / 4 <= pt.page_size { nbytes / 4 } else { pt.page_size }
		pt.pages[pid].phash = pt.host_kv_pool.page_phash(seq_id, page_idx)
		pt.pages[pid].tok_count = tok_count
		pt.pages[pid].tier = .vram
		pt.pages[pid].disk_synced = false
		_, _ = pt.host_kv_pool.touch_hot_slot(seq_id, page_idx)
		pt.prefix_ram_hits++
		pt.restores++
		return pid
	}
	return pt.restore_page_from_host(seq_id, page_idx, is_sink)
}

// restore_prefix_from_host restores an offloaded prefix page keyed by phash using
// the same tier contract as restore_page: RAM metadata promotes from ram_pages
// (with or without a host-pool backing), host-only entries use the synchronous
// HostKvStreamPool restore, and unknown pages fail closed. The source tier entry
// is consumed transactionally only after the destination page is allocated.
pub fn (mut pt PageTable) restore_prefix_from_host(phash u64, is_sink bool) !int {
	if phash in pt.ram_pages {
		mut was_sink := is_sink
		mut tok_count := 0
		if rp := pt.ram_pages[phash] {
			was_sink = rp.was_sink || is_sink
			tok_count = rp.tok_count
		}
		pid := pt.promote_from_ram(phash)!
		if tok_count > 0 {
			pt.pages[pid].tok_count = tok_count
		}
		if was_sink && pt.sealkv_enabled {
			pt.pages[pid].state = .fp16_sink
		}
		return pid
	}
	if !pt.host_kv_pool.has_page(phash, 0) {
		return error('page ${phash} not in RAM tier or host pool')
	}
	pid := pt.restore_page_from_host(phash, 0, is_sink)!
	pt.host_kv_pool.remove_page(phash, 0)
	if is_sink && pt.sealkv_enabled {
		pt.pages[pid].state = .fp16_sink
	}
	return pid
}

pub fn (pt &PageTable) host_kv_pool_stats() alloc.HostKvPoolStats {
	return pt.host_kv_pool.stats()
}

pub fn (mut pt PageTable) evict_lru_to_ram() !int {
	return pt.evict_lru_to_ram_excluding([]int{})
}

pub fn (mut pt PageTable) evict_lru_to_ram_excluding(protect_seq_ids []int) !int {
	mut best_pid := -1
	mut best_tick := u64(0xffffffffffffffff)
	// First check unreferenced (ref_count == 0) pages that can be reclaimed to free_list immediately,
	// then fall back to sealed interior / tail pages with ref_count == 1 via find_cold_vram_page.
	for p in pt.pages {
		if p.state == .free_page || p.tier != .vram || p.ref_count != 0 {
			continue
		}
		if pt.is_page_pinned_sys(p.page_id) || !pt.is_page_fence_retired(p.page_id) {
			continue
		}
		if protect_seq_ids.len > 0 && p.seq_id in protect_seq_ids {
			continue
		}
		if p.last_access < best_tick {
			best_tick = p.last_access
			best_pid = p.page_id
		}
	}
	if best_pid < 0 {
		if protect_seq_ids.len == 0 {
			if cold := pt.find_cold_vram_page() {
				best_pid = cold
			}
		} else if cold := pt.find_cold_vram_page_excluding(protect_seq_ids) {
			best_pid = cold
		}
	}
	if best_pid < 0 {
		return error('no evictable VRAM page available')
	}
	pt.demote_to_ram(best_pid)!
	return best_pid
}

// ---- PageTable Fence Retirement & Offload-Aware GDSF VRAM Eviction ----

pub fn (mut pt PageTable) tag_page_fence_epoch(pid int, fence_epoch u64) bool {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return false
	}
	pt.pages[pid].fence_epoch = fence_epoch
	return true
}

pub fn (mut pt PageTable) advance_page_fence_epoch(completed_epoch u64) u64 {
	if completed_epoch > pt.completed_fence_epoch {
		pt.completed_fence_epoch = completed_epoch
	}
	return pt.completed_fence_epoch
}

pub fn (pt &PageTable) is_page_fence_retired(pid int) bool {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return false
	}
	fe := pt.pages[pid].fence_epoch
	return fe == 0 || fe <= pt.completed_fence_epoch
}

pub fn (mut pt PageTable) mark_page_offloaded_copy(pid int, in_ram bool) bool {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return false
	}
	pt.pages[pid].offloaded_to_ram = in_ram
	return true
}

// evict_vram_gdsf_to_ram selects the lowest GDSF-priority VRAM page whose async
// DMA/offload fence has retired, advances the monotonic GDSF clock L, and demotes
// the victim to host RAM.
pub fn (mut pt PageTable) evict_vram_gdsf_to_ram(cfg GdsfEvictConfig) !int {
	return pt.evict_vram_gdsf_to_ram_excluding(cfg, []int{})
}

pub fn (mut pt PageTable) evict_vram_gdsf_to_ram_excluding(cfg GdsfEvictConfig, protect_seq_ids []int) !int {
	snap_kept := pt.policy_snap_kept_pages()
	bonus_map := pt.policy_retention_bonus_map(snap_kept)
	mut best_pid := -1
	mut best_h := f64(1e300)
	mut best_tick := u64(0xffffffffffffffff)
	for pass := 0; pass < 3; pass++ {
		for p in pt.pages {
			if p.state == .free_page || p.tier != .vram {
				continue
			}
			if pt.is_page_pinned_sys(p.page_id) {
				continue
			}
			if !pt.is_page_fence_retired(p.page_id) {
				continue
			}
			if protect_seq_ids.len > 0 && p.seq_id in protect_seq_ids {
				continue
			}
			if pass == 0 {
				if p.ref_count != 0 {
					continue
				}
			} else if pass == 1 {
				if p.ref_count != 1 || p.state != .nvfp4_sealed {
					continue
				}
			} else {
				if p.ref_count != 1 || p.state == .fp16_sink {
					continue
				}
			}
			has_ram_copy := p.offloaded_to_ram || (p.phash != 0 && p.phash in pt.ram_pages)
			cost_p := if has_ram_copy {
				cfg.ram_reload_cost_ns
			} else if p.disk_synced {
				cfg.disk_reload_cost_ns
			} else {
				cfg.recompute_cost_ns
			}
			freq := u32(1) + p.access_count
			mut h_p := codecs.compute_gdsf_priority(p.gdsf_base_l, freq, cost_p, 1)
			if pt.retrieval_query.len > 0 {
				// GDSF selects the lowest priority for eviction; add positive
				// retrieval protection so high-scoring pages survive longer.
				retrieval := f64(pt.retrieval_score(p.page_id))
				if retrieval > 0.0 {
					h_p += 4.0 * retrieval
				}
			}
			h_p += bonus_map[p.page_id] or { 0.0 }
			if h_p < best_h || (h_p == best_h && p.last_access < best_tick) {
				best_h = h_p
				best_tick = p.last_access
				best_pid = p.page_id
			}
		}
		if best_pid >= 0 {
			break
		}
	}
	if best_pid < 0 {
		return error('no fence-retired evictable VRAM page available')
	}
	if best_h > pt.gdsf_clock {
		pt.gdsf_clock = best_h
	}
	pt.demote_to_ram(best_pid)!
	return best_pid
}

pub fn (mut pt PageTable) demote_to_disk(pid int) !u64 {
	return pt.demote_to_disk_with_payload(pid, []u8{})
}

pub fn (mut pt PageTable) demote_to_disk_with_payload(pid int, payload_override []u8) !u64 {
	if pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached to PageTable')
	}
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return error('cannot demote invalid or free page ${pid}')
	}
	mut p := pt.pages[pid]
	mut phash := p.phash
	if phash == 0 {
		pt.access_tick++
		phash = codecs.splitmix64((pt.access_tick << 32) | u64(u32(pid + 1)))
		if phash == 0 {
			phash = 1
		}
		pt.pages[pid].phash = phash
	}
	mut payload := []u8{}
	if payload_override.len > 0 {
		payload = payload_override.clone()
	} else if p.data.len > 0 {
		payload = p.data.clone()
	} else if rp := pt.ram_pages[phash] {
		if rp.data.len > 0 {
			payload = rp.data.clone()
		}
	} else if dp := pt.disk_pages[phash] {
		if dp.data.len > 0 {
			payload = dp.data.clone()
		}
	}
	if payload.len == 0 {
		return error('cannot demote page ${pid} (phash=${phash}) to disk without payload bytes')
	}
	mut dt := unsafe { pt.disk_tier }
	dt.put_page(phash, payload)!
	// Zero-redundancy: remove RAM copy once persisted to L3 disk tier
	pt.ram_delete_page(phash)
	pt.host_kv_pool.remove_page(phash, 0)
	pt.disk_pages[phash] = ArchivedPage{
		phash:     phash
		tier:      .disk
		was_sink:  p.state == .fp16_sink
		tok_count: p.tok_count
	}
	pt.pages[pid].disk_synced = true
	pt.pages[pid].tier = .disk
	pt.pages[pid].data = []u8{}
	pt.demotions_to_disk++
	pt.prune_stale_disk_pages()
	if pt.xpool_reclaim && pt.pages[pid].ref_count == 0 && !pt.is_page_owned_by_active_seq(pid) {
		pt.reset_page_to_free(pid)
	}
	return phash
}

pub fn (mut pt PageTable) demote_ram_to_disk(phash u64) !u64 {
	if pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached to PageTable')
	}
	rp := pt.ram_pages[phash] or { return error('page ${phash} not in RAM tier') }
	payload := if rp.data.len == 0 && rp.byte_len > 0 {
		pt.host_kv_pool.get_page(phash, 0)!
	} else {
		rp.data
	}
	mut dt := unsafe { pt.disk_tier }
	dt.put_page(phash, payload)!
	if pt.on_demote_ram_to_disk != unsafe { nil } {
		pt.on_demote_ram_to_disk(phash)
	}
	pt.ram_delete_page(phash)
	pt.host_kv_pool.remove_page(phash, 0)
	pt.disk_pages[phash] = ArchivedPage{
		phash:     phash
		tier:      .disk
		was_sink:  rp.was_sink
		tok_count: rp.tok_count
	}
	pt.demotions_to_disk++
	pt.prune_stale_disk_pages()
	return phash
}

pub fn (mut pt PageTable) restore_page(phash u64, is_sink bool) !int {
	if phash in pt.ram_pages {
		pid := pt.promote_from_ram(phash)!
		if is_sink && pt.sealkv_enabled {
			pt.pages[pid].state = .fp16_sink
		}
		return pid
	}
	if pt.host_kv_pool.has_page(phash, 0) {
		pid := pt.restore_prefix_from_host(phash, is_sink)!
		if is_sink && pt.sealkv_enabled {
			pt.pages[pid].state = .fp16_sink
		}
		return pid
	}
	if pt.disk_tier == unsafe { nil } {
		return error('page ${phash} not in RAM and no DiskTier attached')
	}
	mut tok_count := 0
	mut was_sink := is_sink
	mut dt := unsafe { pt.disk_tier }
	data := dt.get_page(phash)!
	if dp := pt.disk_pages[phash] {
		tok_count = dp.tok_count
		was_sink = dp.was_sink || is_sink
	}
	pt.prefix_disk_hits++
	pid := pt.alloc_page(was_sink)!
	pt.pages[pid].phash = phash
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = true
	pt.restores++
	return pid
}

pub fn (pt &PageTable) vram_free_count() int {
	return pt.free_list.len
}

pub fn (pt &PageTable) vram_used_count() int {
	return pt.pages.len - pt.free_list.len
}

pub fn (pt &PageTable) ram_page_count() int {
	return pt.ram_pages.len
}

pub fn (pt &PageTable) is_retrieval_head(layer_idx int, head_idx int, num_heads int) bool {
	if !pt.duo_attn.enabled || num_heads <= 0 {
		return true
	}
	if pt.duo_attn.retrieval_head_ratio <= 0.0 {
		return false
	}
	if pt.duo_attn.retrieval_head_ratio >= 1.0 {
		return true
	}
	mut num_ret := int(f32(num_heads) * pt.duo_attn.retrieval_head_ratio)
	if num_ret < 1 {
		num_ret = 1
	}
	if num_ret >= num_heads {
		return true
	}
	rot := ((head_idx + layer_idx) % num_heads + num_heads) % num_heads
	return rot < num_ret
}

pub fn (pt &PageTable) effective_kv_budget(seq_len int) int {
	if seq_len <= 0 {
		return 0
	}
	mut budget := seq_len
	if pt.duo_attn.enabled {
		r := if pt.duo_attn.retrieval_head_ratio < 0.0 {
			f32(0.0)
		} else if pt.duo_attn.retrieval_head_ratio > 1.0 {
			f32(1.0)
		} else {
			pt.duo_attn.retrieval_head_ratio
		}
		stream_cap := pt.duo_attn.sink_tokens + pt.duo_attn.window_tokens
		stream_budget := if stream_cap < seq_len { stream_cap } else { seq_len }
		duo_budget := int(f32(seq_len) * r + f32(stream_budget) * (1.0 - r))
		if duo_budget < budget {
			budget = duo_budget
		}
	}
	if pt.snap_kv.enabled && seq_len > pt.snap_kv.obs_window {
		keep := if pt.snap_kv.keep_ratio < 0.0 {
			f32(0.0)
		} else if pt.snap_kv.keep_ratio > 1.0 {
			f32(1.0)
		} else {
			pt.snap_kv.keep_ratio
		}
		kept_prefix := int(f32(seq_len - pt.snap_kv.obs_window) * keep)
		snap_budget := pt.snap_kv.obs_window + if kept_prefix > 0 { kept_prefix } else { 0 }
		if snap_budget < budget {
			budget = snap_budget
		}
	}
	if budget < 1 {
		return 1
	}
	return budget
}

// ---- D7-06: Automatic Guest-Mode / 4K Side-Request Shield & Pinned Sys Stash ----

pub const guest_mode_side_request_max_tokens = contracts.guest_mode_side_request_max_tokens

pub type GuestModeTriggerInput = contracts.GuestModeTriggerInput

// should_run_as_guest automatically shields a resident long-context session from
// being thrashed by a short (<= 4K) side-request or utility call.
pub fn should_run_as_guest(inp GuestModeTriggerInput) bool {
	if inp.has_explicit_guest_header {
		return true
	}
	cap := if inp.side_request_max_tokens > 0 {
		inp.side_request_max_tokens
	} else {
		guest_mode_side_request_max_tokens
	}
	if inp.is_utility_route && inp.prompt_tokens <= cap {
		return true
	}
	if inp.prompt_tokens > 0 && inp.prompt_tokens <= cap && inp.active_resident_tokens > cap {
		return true
	}
	return false
}

pub type PinnedSysEntry = contracts.PinnedSysEntry

pub fn (pt &PageTable) is_page_pinned_sys(pid int) bool {
	return (pt.pinned_sys_pages[pid] or { 0 }) > 0
}

pub const max_pinned_sys_entries = 64
pub const max_pinned_sys_pages = 4096
pub const max_pinned_sys_key_len = 128

fn (pt &PageTable) sys_stash_lru_victim(except_key string) string {
	mut victim := ''
	mut oldest := u64(0xffffffffffffffff)
	for k, e in pt.sys_stash {
		if k == except_key {
			continue
		}
		if victim.len == 0 || e.pinned_at < oldest {
			oldest = e.pinned_at
			victim = k
		}
	}
	return victim
}

pub fn (mut pt PageTable) stash_pinned_sys(key string, page_ids []int, tokens []u32, gdn_slot int) !PinnedSysEntry {
	k := key.trim_space()
	if k.len == 0 || k.len > max_pinned_sys_key_len {
		return error('invalid sys stash key length: ${k.len}')
	}
	if k.contains('\n') || k.contains('\r') || k.contains('\x00') {
		return error('invalid control character in sys stash key')
	}
	if page_ids.len == 0 {
		return error('stash_pinned_sys requires at least one page_id')
	}
	if page_ids.len > max_pinned_sys_pages {
		return error('sys stash entry exceeds pinned page limit: ${page_ids.len}')
	}
	mut seen := map[int]bool{}
	for pid in page_ids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			return error('cannot pin invalid or free page ${pid} in sys stash')
		}
		if seen[pid] {
			return error('duplicate page ${pid} in sys stash entry')
		}
		seen[pid] = true
		// Reject cross-owner page theft: a page already pinned by another key
		// cannot silently be reassigned by an untrusted caller.
		if existing := pt.owner_of_pinned_sys_page(pid) {
			if existing != k {
				return error('page ${pid} is already pinned by sys stash key')
			}
		}
	}
	has_old := k in pt.sys_stash
	old := pt.sys_stash[k] or { contracts.PinnedSysEntry{} }
	mut old_set := map[int]bool{}
	if has_old {
		for pid in old.page_ids {
			old_set[pid] = true
		}
	}
	mut new_only := []int{}
	for pid in page_ids {
		if !old_set[pid] {
			new_only << pid
		}
	}
	mut old_only := []int{}
	if has_old {
		for pid in old.page_ids {
			if !seen[pid] {
				old_only << pid
			}
		}
	}
	net_delta := new_only.len - old_only.len
	for (!has_old && pt.sys_stash.len >= max_pinned_sys_entries)
		|| (pt.pinned_sys_pages.len + net_delta > max_pinned_sys_pages) {
		victim := pt.sys_stash_lru_victim(k)
		if victim.len == 0 {
			break
		}
		if !pt.release_pinned_sys(victim) {
			return error('failed to evict LRU sys stash entry')
		}
	}
	if pt.pinned_sys_pages.len + net_delta > max_pinned_sys_pages {
		return error('sys stash pinned page limit ${max_pinned_sys_pages} exceeded')
	}
	for pid in new_only {
		pt.pages[pid].ref_count++
		pt.pinned_sys_pages[pid] = (pt.pinned_sys_pages[pid] or { 0 }) + 1
	}
	last_h := pt.pages[page_ids[page_ids.len - 1]].phash
	pt.access_tick++
	entry := contracts.PinnedSysEntry{
		key:       k
		page_ids:  page_ids.clone()
		tokens:    tokens.clone()
		gdn_slot:  gdn_slot
		phash:     last_h
		pinned_at: pt.access_tick
	}
	pt.sys_stash[k] = entry
	if old_only.len > 0 {
		mut freed_pids := []int{}
		for pid in old_only {
			cur := pt.pinned_sys_pages[pid] or { 0 }
			if cur <= 1 {
				pt.pinned_sys_pages.delete(pid)
			} else {
				pt.pinned_sys_pages[pid] = cur - 1
			}
			pt.free_page(pid)
			if pid >= 0 && pid < pt.pages.len && pt.pages[pid].state == .free_page {
				freed_pids << pid
			}
		}
		if freed_pids.len > 0 {
			pt.mark_user_branch_pages(freed_pids, false)
		}
	}
	return entry
}

fn (pt &PageTable) owner_of_pinned_sys_page(pid int) ?string {
	for k, e in pt.sys_stash {
		for p in e.page_ids {
			if p == pid {
				return k
			}
		}
	}
	return none
}

pub fn (pt &PageTable) get_pinned_sys(key string) ?PinnedSysEntry {
	k := key.trim_space()
	if k.len == 0 {
		return none
	}
	return pt.sys_stash[k] or { return none }
}

pub fn (mut pt PageTable) release_pinned_sys(key string) bool {
	k := key.trim_space()
	if k.len == 0 {
		return false
	}
	entry := pt.sys_stash[k] or { return false }
	mut freed_pids := []int{}
	for pid in entry.page_ids {
		cur := pt.pinned_sys_pages[pid] or { 0 }
		if cur <= 1 {
			pt.pinned_sys_pages.delete(pid)
		} else {
			pt.pinned_sys_pages[pid] = cur - 1
		}
		pt.free_page(pid)
		if pid >= 0 && pid < pt.pages.len && pt.pages[pid].state == .free_page {
			freed_pids << pid
		}
	}
	if freed_pids.len > 0 {
		// Reclaim stale user-branch protection for page IDs that were actually freed,
		// so a recycled slot is not permanently spared from eviction.
		pt.mark_user_branch_pages(freed_pids, false)
	}
	pt.sys_stash.delete(k)
	return true
}

pub fn (pt &PageTable) pinned_sys_count() int {
	return pt.sys_stash.len
}

// ---- D7-08: Value-per-Byte Prefix Eviction + user_branch Sparing + OS RAM-Floor Guard ----

pub struct PrefixEvictPolicy {
pub mut:
	bytes_per_page          u64 = 262144 // 256 KiB default KV page footprint
	break_even_min_tokens   int = 64
	spare_user_branch_depth int = 1                  // shallowest root depth spared on pass 0
	os_ram_floor_bytes      u64 = 1024 * 1024 * 1024 // 1 GiB OS RAM floor
}

pub fn compute_prefix_value_per_byte(hit_count u32, tok_count int, byte_size u64, depth int, is_user_branch bool) f64 {
	if byte_size == 0 || tok_count <= 0 {
		return 0.0
	}
	mut weight := f64(1 + hit_count) * f64(tok_count)
	if is_user_branch {
		weight *= 4.0
	}
	if depth <= 1 {
		weight *= 2.0
	} else {
		weight /= f64(depth)
	}
	return weight / f64(byte_size)
}

pub fn (pt &PageTable) check_break_even_prefix(matched_tokens int, page_bytes u64, policy PrefixEvictPolicy) bool {
	min_toks := if policy.break_even_min_tokens > 0 { policy.break_even_min_tokens } else { 1 }
	return matched_tokens >= min_toks && page_bytes > 0
}

pub fn (mut pt PageTable) mark_user_branch_pages(pids []int, is_user_branch bool) {
	for pid in pids {
		if is_user_branch {
			pt.user_branch_pages[pid] = true
		} else {
			pt.user_branch_pages.delete(pid)
		}
	}
}

pub fn (pt &PageTable) is_user_branch_page(pid int) bool {
	return pt.user_branch_pages[pid] or { false }
}

// enforce_os_ram_floor evicts RAM-tier pages by lowest value-per-byte when available
// host OS RAM falls below floor_bytes, sparing sink pages until no non-sink pages remain.
pub fn (mut pt PageTable) enforce_os_ram_floor(avail_os_ram_bytes u64, floor_bytes u64) int {
	if floor_bytes == 0 || avail_os_ram_bytes >= floor_bytes || pt.ram_pages.len == 0 {
		return 0
	}
	mut deficit := floor_bytes - avail_os_ram_bytes
	mut evicted := 0
	mut failed_demotes := map[u64]bool{}
	// When asymmetric-cache tile alignment is enabled, round the reclaim batch up
	// to the configured tile-aligned page count derived from live RAM pressure.
	mut aligned_evict_target := 0
	if pt.asym_cache.enabled && pt.ram_pages.len > 0 && pt.ram_bytes_used > 0 {
		avg_page_bytes := pt.ram_bytes_used / u64(pt.ram_pages.len)
		if avg_page_bytes > 0 {
			raw_pages := int((deficit + avg_page_bytes - 1) / avg_page_bytes)
			aligned_evict_target = pt.aligned_evict_pages(raw_pages)
		}
	}
	for (deficit > 0 || evicted < aligned_evict_target) && pt.ram_pages.len > 0 {
		mut best_k := u64(0)
		mut best_val := f64(1e300)
		mut best_tick := u64(0xffffffffffffffff)
		mut found := false
		for pass := 0; pass < 2; pass++ {
			for k, rp in pt.ram_pages {
				if k in failed_demotes {
					continue
				}
				if pass == 0 && rp.was_sink {
					continue
				}
				sz_i := if rp.byte_len > 0 { rp.byte_len } else { rp.data.len }
				sz := if sz_i > 0 { u64(sz_i) } else { u64(1) }
				toks := if rp.tok_count > 0 { rp.tok_count } else { pt.page_size }
				vpb := compute_prefix_value_per_byte(0, toks, sz, if rp.was_sink { 1 } else { 2 }, rp.was_sink)
				if vpb < best_val || (vpb == best_val && rp.last_access < best_tick) {
					best_val = vpb
					best_tick = rp.last_access
					best_k = k
					found = true
				}
			}
			if found {
				break
			}
		}
		if !found {
			break
		}
		rp := pt.ram_pages[best_k] or { break }
		sz := u64(if rp.byte_len > 0 { rp.byte_len } else { rp.data.len })
		if pt.disk_tier != unsafe { nil } {
			pt.demote_ram_to_disk(best_k) or {
				eprintln('[pagetable] enforce_os_ram_floor: demote_ram_to_disk failed for page ${best_k}: ${err}; retaining in RAM')
				failed_demotes[best_k] = true
				continue
			}
		} else {
			pt.ram_delete_page(best_k)
			pt.host_kv_pool.remove_page(best_k, 0)
		}
		evicted++
		reclaimed := if sz > 0 { sz } else { u64(1) }
		deficit = if deficit <= reclaimed { 0 } else { deficit - reclaimed }
	}
	return evicted
}

fn (rt &RadixTree) node_depth(node_idx int) int {
	mut d := 0
	mut cur := node_idx
	mut guard := 0
	for cur > 0 && cur < rt.nodes.len && rt.nodes[cur].parent >= 0 && guard < rt.nodes.len {
		d++
		cur = rt.nodes[cur].parent
		guard++
	}
	return d
}

fn append_discarded_gdn_ckpt(mut dst []int, cid int) {
	if dst.len >= radix_max_discarded_gdn_ckpts {
		dst.delete(0)
	}
	dst << cid
}

fn is_arena_strictly_idle(a &RadixTree) bool {
	if a.total_pages > 0 {
		return false
	}
	for i := 1; i < a.nodes.len; i++ {
		n := a.nodes[i]
		if !n.alive {
			continue
		}
		if n.ref_count > 0 || n.page_id >= 0 || n.offloaded_phash != 0 || n.offloaded_to_ram
			|| n.disk_persisted || n.gdn_checkpoint_id >= 0 || n.compacted_page_ids.len > 0
			|| n.children.len > 0 {
			return false
		}
	}
	return true
}

fn (mut rt RadixTree) reclaim_idle_tenant_arena() bool {
	mut idle_key := ''
	for k, a in rt.tenant_arenas {
		if is_arena_strictly_idle(a) {
			idle_key = k
			break
		}
	}
	if idle_key.len == 0 {
		return false
	}
	rt.tenant_arenas.delete(idle_key)
	return true
}

fn (mut rt RadixTree) ensure_tenant_arena() ?&RadixTree {
	if !rt.tenant_isolation_mode2 || rt.tenant_id.len == 0 || rt.tenant_node_quota < 0 {
		return none
	}
	rt.ensure_hmac_secret()
	sk := rt.tenant_slot_key(rt.tenant_id)
	if mut ex := rt.tenant_arenas[sk] {
		rt.sync_arena_config(mut ex)
		return ex
	}
	global_cap := if rt.max_nodes > 0 { rt.max_nodes } else { radix_tree_default_max_nodes }
	if rt.global_arena_nodes_used(unsafe { nil }) >= global_cap {
		return none
	}
	if rt.tenant_arenas.len >= radix_max_tenant_arenas && !rt.reclaim_idle_tenant_arena() {
		return none
	}
	mut a := new_radix_tree()
	a.tenant_id = rt.tenant_id
	rt.sync_arena_config(mut a)
	ptr := &a
	rt.tenant_arenas[sk] = ptr
	return ptr
}

fn pin_inflight_prefix_nodes(mut arena RadixTree, radix_toks []u32, keys_u64 []u64, page_size int, num_blocks int, mut pinned map[int]bool) {
	root_idx := arena.active_root_idx()
	if root_idx < 0 || page_size <= 0 {
		return
	}
	salt := arena.salt_hash()
	mut cur := root_idx
	for b := 0; b < num_blocks; b++ {
		start := b * page_size
		if start + page_size > radix_toks.len || start + page_size > keys_u64.len {
			break
		}
		block_toks := radix_toks[start..start + page_size]
		block_keys := keys_u64[start..start + page_size]
		h := hash_token_block_salted(block_toks, salt)
		child_idx := arena.nodes[cur].children[h] or { break }
		if child_idx <= 0 || child_idx >= arena.nodes.len || !arena.nodes[child_idx].alive {
			break
		}
		node := &arena.nodes[child_idx]
		keys_match := if node.keys_u64.len == page_size {
			node.keys_u64 == block_keys
		} else {
			node.tokens == block_toks
		}
		if !keys_match {
			break
		}
		if !(pinned[child_idx] or { false }) {
			arena.nodes[child_idx].ref_count++
			pinned[child_idx] = true
		}
		cur = child_idx
	}
}

fn (mut rt RadixTree) insert_in_mode2_arena(mut arena RadixTree, tokens []u32, keys_u64 []u64, page_ids []int, page_size int, gdn_checkpoint_id int, photon_coarse_len int) (int, []int) {
	if page_size <= 0 || keys_u64.len < page_size || tokens.len != keys_u64.len || page_ids.len == 0 {
		return -1, []int{}
	}
	nb := if page_ids.len < keys_u64.len / page_size {
		page_ids.len
	} else {
		keys_u64.len / page_size
	}
	if rt.tenant_node_quota > 0 && nb > rt.tenant_node_quota {
		return -1, []int{}
	}
	radix_toks := keys_u64_to_radix_tokens(keys_u64)
	ask := arena.tenant_slot_key(arena.tenant_id)
	mut pinned := map[int]bool{}
	defer {
		for nidx, was_pinned in pinned {
			if was_pinned && nidx > 0 && nidx < arena.nodes.len && arena.nodes[nidx].alive
				&& arena.nodes[nidx].ref_count > 0 {
				arena.nodes[nidx].ref_count--
			}
		}
	}
	mut all_ins := []int{cap: nb}
	mut seen_ins := map[int]bool{}
	for attempt := 0; attempt <= nb; attempt++ {
		idx, ins := arena.insert_prefix_with_keys_u64_tracked(tokens, keys_u64, page_ids, page_size,
			gdn_checkpoint_id, photon_coarse_len)
		for pid in ins {
			if !(seen_ins[pid] or { false }) {
				seen_ins[pid] = true
				all_ins << pid
			}
		}
		if idx >= 0 || rt.tenant_node_quota <= 0
			|| (arena.tenant_node_counts[ask] or { 0 }) < rt.tenant_node_quota {
			return idx, all_ins
		}
		// Protect every block of this prefix already inserted or matched so quota eviction
		// cannot evict an in-flight block of the caller's own prefix.
		pin_inflight_prefix_nodes(mut arena, radix_toks, keys_u64, page_size, nb, mut pinned)
		ev_pids, ev_ckpts := arena.evict_lru_with_checkpoints(1)
		if ev_pids.len == 0 {
			return -1, all_ins
		}
		if rt.tier_pt != unsafe { nil } {
			unsafe { rt.tier_pt.unpin_pages(ev_pids) }
		}
		for cid in ev_ckpts {
			append_discarded_gdn_ckpt(mut arena.discarded_gdn_ckpts, cid)
			append_discarded_gdn_ckpt(mut rt.discarded_gdn_ckpts, cid)
			if rt.on_evict_gdn_ckpt != unsafe { nil } {
				rt.on_evict_gdn_ckpt(cid)
			}
		}
	}
	return -1, all_ins
}

// user_branch_nodes_for_pages maps PageTable.user_branch_pages (page IDs) to
// RadixTree node indices covering either page_id or compacted_page_ids without
// conflating page ID and node index namespaces.
pub fn (rt &RadixTree) user_branch_nodes_for_pages(user_branch_pages map[int]bool) map[int]bool {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		return (rt.lookup_tenant_arena() or { return map[int]bool{} }).user_branch_nodes_for_pages(user_branch_pages)
	}
	mut nodes := map[int]bool{}
	if user_branch_pages.len == 0 {
		return nodes
	}
	for i := 1; i < rt.nodes.len; i++ {
		n := rt.nodes[i]
		if !n.alive {
			continue
		}
		if n.page_id >= 0 && (user_branch_pages[n.page_id] or { false }) {
			nodes[i] = true
			continue
		}
		for cpid in n.compacted_page_ids {
			if cpid >= 0 && (user_branch_pages[cpid] or { false }) {
				nodes[i] = true
				break
			}
		}
	}
	return nodes
}

// evict_value_per_byte_with_checkpoints evicts leaf pages from RadixTree by lowest
// value-per-byte using the canonical VRAM eviction helper, sparing user_branch
// nodes and shallowest roots (depth <= spare_user_branch_depth) on pass 0 before
// falling back to pass 1. Returns both evicted page IDs (including compacted pages)
// and any detached GDN checkpoint IDs.
pub fn (mut rt RadixTree) evict_value_per_byte_with_checkpoints(need_pages int, policy PrefixEvictPolicy, user_branch_nodes map[int]bool) ([]int, []int) {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return []int{}, []int{} }
		return a.evict_value_per_byte_with_checkpoints(need_pages, policy, user_branch_nodes)
	}
	if need_pages <= 0 || rt.total_pages <= 0 {
		return []int{}, []int{}
	}
	bytes_per_page := if policy.bytes_per_page > 0 { policy.bytes_per_page } else { u64(262144) }
	spare_depth := if policy.spare_user_branch_depth >= 0 {
		policy.spare_user_branch_depth
	} else {
		1
	}
	mut evicted := []int{cap: need_pages}
	mut evicted_ckpts := []int{}
	for evicted.len < need_pages {
		mut best_idx := -1
		mut best_vpb := f64(1e300)
		mut best_tick := u64(0xffffffffffffffff)
		for pass := 0; pass < 2; pass++ {
			for i := 1; i < rt.nodes.len; i++ {
				n := rt.nodes[i]
				if !n.alive || n.page_id < 0 || n.children.len > 0 || n.ref_count > 0 {
					continue
				}
				depth := rt.node_depth(i)
				is_ub := user_branch_nodes[i] or { false }
				if pass == 0 && (is_ub || depth <= spare_depth) {
					continue
				}
				toks := if n.tokens.len > 0 { n.tokens.len } else { 1 }
				vpb := compute_prefix_value_per_byte(n.access_count, toks, bytes_per_page, depth, is_ub)
				if vpb < best_vpb || (vpb == best_vpb && n.last_access < best_tick) {
					best_vpb = vpb
					best_tick = n.last_access
					best_idx = i
				}
			}
			if best_idx >= 0 {
				break
			}
		}
		if best_idx < 0 {
			break
		}
		rt.evict_node_vram_with_checkpoints(best_idx, mut evicted, mut evicted_ckpts)
	}
	return evicted, evicted_ckpts
}
