module kv

import cuda

pub fn (pt &PageTable) find_cold_vram_page() ?int {
	mut best_pid := -1
	mut best_tick := u64(0xffffffffffffffff)
	for pass := 0; pass < 2; pass++ {
		for p in pt.pages {
			if p.state == .free_page || p.tier != .vram || p.ref_count != 1 {
				continue
			}
			if pt.is_page_pinned_sys(p.page_id) {
				continue
			}
			if pass == 0 && p.state != .nvfp4_sealed {
				continue
			}
			if pass == 1 && p.state == .fp16_sink {
				continue
			}
			if p.last_access < best_tick {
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
	if found {
		if pt.disk_tier != unsafe { nil } {
			pt.demote_ram_to_disk(oldest_k) or {
				eprintln('[pagetable] demote_ram_to_disk failed for page ${oldest_k}: ${err}; retaining in RAM')
				return
			}
		} else {
			pt.ram_delete_page(oldest_k)
			pt.host_kv_pool.remove_page(oldest_k, 0)
		}
	}
}

pub fn (mut pt PageTable) demote_to_ram(phys_id int) !u64 {
	if phys_id < 0 || phys_id >= pt.pages.len || pt.pages[phys_id].state == .free_page {
		return error('cannot demote invalid or free page ${phys_id}')
	}
	mut p := pt.pages[phys_id]
	mut phash := p.phash
	if phash == 0 {
		pt.access_tick++
		phash = splitmix64((pt.access_tick << 32) | u64(u32(phys_id + 1)))
		if phash == 0 {
			phash = 1
		}
		pt.pages[phys_id].phash = phash
	}
	pt.access_tick++
	pt.evict_ram_lru_if_needed(phash)
	mut stored_in_pool := false
	if (pt.host_kv_pool.max_host_bytes > 0 || pt.host_kv_pool.resident_budget_pages > 0) && p.data.len > 0 {
		mut put_ok := true
		pt.host_kv_pool.put_page(phash, 0, p.data) or {
			if ev_seq, ev_pi := pt.host_kv_pool.evict_lowest_gdsf() {
				if ev_pi == 0 && ev_seq in pt.ram_pages {
					pt.ram_delete_page(ev_seq)
				}
				pt.host_kv_pool.put_page(phash, 0, p.data) or { put_ok = false }
			} else {
				put_ok = false
			}
		}
		if put_ok {
			pt.host_kv_pool.set_page_phash(phash, 0, phash)
			stored_in_pool = true
		}
	}
	pt.ram_insert_page(phash, ArchivedPage{
		phash:       phash
		tier:        .ram
		was_sink:    p.state == .fp16_sink
		tok_count:   p.tok_count
		last_access: pt.access_tick
		byte_len:    p.data.len
		data:        if stored_in_pool { []u8{} } else { p.data }
	})
	pt.ram_lru_touch(phash)
	_ = pt.mark_page_offloaded_copy(phys_id, true)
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
	if pt.xpool_reclaim && pt.pages[phys_id].ref_count == 0 {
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
	pid := pt.alloc_page(was_sink)!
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
		nbytes := pt.host_kv_pool.get_page_h2d_async(seq_id, page_idx, dst_dev, stream)!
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

// restore_prefix_from_host restores an offloaded prefix page keyed by phash from
// HostKvStreamPool back into VRAM.
pub fn (mut pt PageTable) restore_prefix_from_host(phash u64, is_sink bool) !int {
	data := pt.host_kv_pool.get_page_tracked(phash, 0)!
	mut was_sink := is_sink
	mut tok_count := if data.len / 4 <= pt.page_size { data.len / 4 } else { pt.page_size }
	if rp := pt.ram_pages[phash] {
		was_sink = rp.was_sink || is_sink
		if rp.tok_count > 0 {
			tok_count = rp.tok_count
		}
		pt.ram_delete_page(phash)
	}
	pid := pt.alloc_page(was_sink)!
	pt.pages[pid].phash = phash
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	pt.prefix_ram_hits++
	pt.restores++
	return pid
}

pub fn (pt &PageTable) host_kv_pool_stats() HostKvPoolStats {
	return pt.host_kv_pool.stats()
}

pub fn (mut pt PageTable) evict_lru_to_ram() !int {
	mut best_pid := -1
	mut best_tick := u64(0xffffffffffffffff)
	// First check unreferenced (ref_count == 0) pages that can be reclaimed to free_list immediately,
	// then fall back to sealed interior / tail pages with ref_count == 1 via find_cold_vram_page.
	for p in pt.pages {
		if p.state == .free_page || p.tier != .vram || p.ref_count != 0 {
			continue
		}
		if pt.is_page_pinned_sys(p.page_id) {
			continue
		}
		if p.last_access < best_tick {
			best_tick = p.last_access
			best_pid = p.page_id
		}
	}
	if best_pid < 0 {
		if cold := pt.find_cold_vram_page() {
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
			h_p := compute_gdsf_priority(p.gdsf_base_l, freq, cost_p, 1)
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
		phash = splitmix64((pt.access_tick << 32) | u64(u32(pid + 1)))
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
	if pt.xpool_reclaim && pt.pages[pid].ref_count == 0 {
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
	return phash
}

pub fn (mut pt PageTable) restore_page(phash u64, is_sink bool) !int {
	mut data := []u8{}
	mut tok_count := 0
	mut was_sink := is_sink
	mut from_disk := false
	if pt.host_kv_pool.has_page(phash, 0) {
		data = pt.host_kv_pool.get_page_tracked(phash, 0)!
		if rp := pt.ram_pages[phash] {
			tok_count = rp.tok_count
			was_sink = rp.was_sink || is_sink
			pt.ram_delete_page(phash)
		} else {
			tok_count = if data.len / 4 <= pt.page_size { data.len / 4 } else { pt.page_size }
		}
		pt.host_kv_pool.remove_page(phash, 0)
		pt.prefix_ram_hits++
	} else if rp := pt.ram_pages[phash] {
		data = rp.data
		tok_count = rp.tok_count
		was_sink = rp.was_sink || is_sink
		pt.ram_delete_page(phash)
		pt.prefix_ram_hits++
	} else {
		if pt.disk_tier == unsafe { nil } {
			return error('page ${phash} not in RAM and no DiskTier attached')
		}
		mut dt := unsafe { pt.disk_tier }
		data = dt.get_page(phash)!
		if dp := pt.disk_pages[phash] {
			tok_count = dp.tok_count
			was_sink = dp.was_sink || is_sink
		}
		from_disk = true
		pt.prefix_disk_hits++
	}
	pid := pt.alloc_page(was_sink)!
	pt.pages[pid].phash = phash
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = from_disk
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

pub const guest_mode_side_request_max_tokens = 4096

pub struct GuestModeTriggerInput {
pub:
	prompt_tokens             int
	active_resident_tokens    int
	max_context_tokens        int
	side_request_max_tokens   int = guest_mode_side_request_max_tokens
	is_utility_route          bool
	has_explicit_guest_header bool
}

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

pub struct PinnedSysEntry {
pub:
	key       string
	page_ids  []int
	tokens    []u32
	gdn_slot  int
	phash     u64
	pinned_at u64
}

pub fn (pt &PageTable) is_page_pinned_sys(pid int) bool {
	return (pt.pinned_sys_pages[pid] or { 0 }) > 0
}

pub fn (mut pt PageTable) stash_pinned_sys(key string, page_ids []int, tokens []u32, gdn_slot int) !PinnedSysEntry {
	k := if key.trim_space().len > 0 { key.trim_space() } else { 'sys' }
	if page_ids.len == 0 {
		return error('stash_pinned_sys requires at least one page_id')
	}
	for pid in page_ids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			return error('cannot pin invalid or free page ${pid} in sys stash')
		}
	}
	if k in pt.sys_stash {
		_ = pt.release_pinned_sys(k)
	}
	mut last_h := u64(0)
	for pid in page_ids {
		pt.pages[pid].ref_count++
		pt.pinned_sys_pages[pid] = (pt.pinned_sys_pages[pid] or { 0 }) + 1
		last_h = pt.pages[pid].phash
	}
	pt.access_tick++
	entry := PinnedSysEntry{
		key:       k
		page_ids:  page_ids.clone()
		tokens:    tokens.clone()
		gdn_slot:  gdn_slot
		phash:     last_h
		pinned_at: pt.access_tick
	}
	pt.sys_stash[k] = entry
	return entry
}

pub fn (pt &PageTable) get_pinned_sys(key string) ?PinnedSysEntry {
	k := if key.trim_space().len > 0 { key.trim_space() } else { 'sys' }
	return pt.sys_stash[k] or { return none }
}

pub fn (mut pt PageTable) release_pinned_sys(key string) bool {
	k := if key.trim_space().len > 0 { key.trim_space() } else { 'sys' }
	entry := pt.sys_stash[k] or { return false }
	for pid in entry.page_ids {
		cur := pt.pinned_sys_pages[pid] or { 0 }
		if cur <= 1 {
			pt.pinned_sys_pages.delete(pid)
		} else {
			pt.pinned_sys_pages[pid] = cur - 1
		}
		pt.free_page(pid)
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
	for deficit > 0 && pt.ram_pages.len > 0 {
		mut best_k := u64(0)
		mut best_val := f64(1e300)
		mut best_tick := u64(0xffffffffffffffff)
		mut found := false
		for pass := 0; pass < 2; pass++ {
			for k, rp in pt.ram_pages {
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
				pt.ram_delete_page(best_k)
				pt.host_kv_pool.remove_page(best_k, 0)
				u64(0)
			}
			pt.ram_delete_page(best_k)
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
	for cur > 0 && cur < rt.nodes.len && guard < rt.nodes.len {
		d++
		cur = rt.nodes[cur].parent
		guard++
	}
	return d
}

// evict_value_per_byte evicts leaf pages from RadixTree by lowest value-per-byte,
// sparing user_branch nodes and shallowest roots (depth <= spare_user_branch_depth)
// on pass 0 before falling back to pass 1 if additional pages are strictly required.
pub fn (mut rt RadixTree) evict_value_per_byte(need_pages int, policy PrefixEvictPolicy, user_branch_nodes map[int]bool) []int {
	if need_pages <= 0 || rt.total_pages <= 0 {
		return []int{}
	}
	bytes_per_page := if policy.bytes_per_page > 0 { policy.bytes_per_page } else { u64(262144) }
	spare_depth := if policy.spare_user_branch_depth >= 0 {
		policy.spare_user_branch_depth
	} else {
		1
	}
	mut evicted := []int{cap: need_pages}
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
		pid := rt.nodes[best_idx].page_id
		parent_idx := rt.nodes[best_idx].parent
		h := rt.nodes[best_idx].block_hash
		if parent_idx >= 0 && parent_idx < rt.nodes.len {
			rt.nodes[parent_idx].children.delete(h)
		}
		rt.nodes[best_idx].alive = false
		rt.nodes[best_idx].chained_hash = 0
		rt.nodes[best_idx].page_id = -1
		rt.nodes[best_idx].offloaded_phash = 0
		rt.nodes[best_idx].tokens = []u32{}
		rt.nodes[best_idx].gdn_checkpoint_id = -1
		rt.nodes[best_idx].photon_coarse_len = 0
		rt.nodes[best_idx].access_count = 0
		rt.nodes[best_idx].reuse_hits = 0
		rt.nodes[best_idx].disk_persisted = false
		rt.free_nodes << best_idx
		if rt.total_pages > 0 {
			rt.total_pages--
		}
		evicted << pid
	}
	return evicted
}

// ---- D7-10: Double-Buffered PCIe 22.5 MiB Prefix Ring, Scatter-Gather, Branch Write-Behind & PageStamp ----

pub const prefix_ring_slot_bytes = u64(225 * 1024 * 1024 / 10) // 22.5 MiB per double-buffer slot

pub struct PageStamp {
pub:
	page    int
	cookie  u64
	version u64
}

pub struct PageProvenanceTable {
pub mut:
	next_cookie u64 = 1
	stamps      map[int]PageStamp
}

pub fn new_page_provenance_table() PageProvenanceTable {
	return PageProvenanceTable{
		next_cookie: 1
		stamps:      map[int]PageStamp{}
	}
}

pub fn (mut t PageProvenanceTable) issue_stamp(page_id int) PageStamp {
	prev := t.stamps[page_id] or { PageStamp{ page: page_id } }
	t.next_cookie++
	st := PageStamp{
		page:    page_id
		cookie:  t.next_cookie
		version: prev.version + 1
	}
	t.stamps[page_id] = st
	return st
}

pub fn (t &PageProvenanceTable) verify_stamp(st PageStamp) bool {
	cur := t.stamps[st.page] or { return false }
	return cur.cookie == st.cookie && cur.version == st.version && cur.cookie != 0
}

pub fn (mut t PageProvenanceTable) invalidate_page(page_id int) {
	if prev := t.stamps[page_id] {
		t.stamps[page_id] = PageStamp{
			page:    page_id
			cookie:  0
			version: prev.version + 1
		}
	}
}

// 128-bit domain-separated prefix digest (two independent 64-bit mixing lanes).
pub fn prefix_ring_digest128(tokens []u32, salt u64) (u64, u64) {
	mut h0 := u64(0x6a09e667f3bcc908) ^ salt
	mut h1 := u64(0xbb67ae8584caa73b) ^ (salt * 0x9e3779b97f4a7c15)
	for tok in tokens {
		h0 = splitmix64(h0 ^ u64(tok) ^ 0x517cc1b727220a95)
		h1 = splitmix64(h1 ^ (u64(tok) * 0xbf58476d1ce4e5b9) ^ h0)
	}
	return h0, h1
}

pub struct AllLayerScatterDesc {
pub:
	layer_idx      int
	offset_in_ring u64
	length         u64
	is_ssm         bool
}

pub struct PrefixRingSlot {
pub mut:
	slot_id     int
	digest_hi   u64
	digest_lo   u64
	used_bytes  u64
	in_flight   bool
	descriptors []AllLayerScatterDesc
	buf         []u8
}

// Double-buffered 22.5 MiB PCIe multi-layer pack/unpack prefix ring (slots A=0, B=1).
pub struct DoubleBufferedPrefixRing {
pub:
	slot_cap_bytes u64 = prefix_ring_slot_bytes
pub mut:
	slots       [2]PrefixRingSlot
	active_slot int
	packs       u64
	unpacks     u64
}

pub fn new_double_buffered_prefix_ring(slot_cap_bytes u64) DoubleBufferedPrefixRing {
	cap_b := if slot_cap_bytes > 0 { slot_cap_bytes } else { prefix_ring_slot_bytes }
	return DoubleBufferedPrefixRing{
		slot_cap_bytes: cap_b
		slots:          [
			PrefixRingSlot{
				slot_id:     0
				descriptors: []AllLayerScatterDesc{}
				buf:         []u8{}
			},
			PrefixRingSlot{
				slot_id:     1
				descriptors: []AllLayerScatterDesc{}
				buf:         []u8{}
			},
		]!
	}
}

// Single-launch all-layer KV + SSM gather into the active double-buffer ring slot.
pub fn (mut r DoubleBufferedPrefixRing) pack_all_layers(tokens []u32, salt u64, kv_layers [][]u8, ssm_layers [][]u8) !(int, u64, u64) {
	mut total := u64(0)
	for b in kv_layers {
		total += u64(b.len)
	}
	for b in ssm_layers {
		total += u64(b.len)
	}
	if total > r.slot_cap_bytes {
		return error('all-layer pack (${total} B) exceeds prefix ring slot capacity (${r.slot_cap_bytes} B)')
	}
	sid := r.active_slot
	dhi, dlo := prefix_ring_digest128(tokens, salt)
	mut descs := []AllLayerScatterDesc{cap: kv_layers.len + ssm_layers.len}
	mut packed := []u8{len: int(total)}
	mut off := u64(0)
	for i, b in kv_layers {
		for k := 0; k < b.len; k++ {
			packed[int(off) + k] = b[k]
		}
		descs << AllLayerScatterDesc{
			layer_idx:      i
			offset_in_ring: off
			length:         u64(b.len)
			is_ssm:         false
		}
		off += u64(b.len)
	}
	for i, b in ssm_layers {
		for k := 0; k < b.len; k++ {
			packed[int(off) + k] = b[k]
		}
		descs << AllLayerScatterDesc{
			layer_idx:      i
			offset_in_ring: off
			length:         u64(b.len)
			is_ssm:         true
		}
		off += u64(b.len)
	}
	r.slots[sid] = PrefixRingSlot{
		slot_id:     sid
		digest_hi:   dhi
		digest_lo:   dlo
		used_bytes:  total
		in_flight:   true
		descriptors: descs
		buf:         packed
	}
	r.active_slot = 1 - sid
	r.packs++
	return sid, dhi, dlo
}

pub fn (mut r DoubleBufferedPrefixRing) unpack_all_layers(slot_id int, expected_hi u64, expected_lo u64) !([][]u8, [][]u8) {
	if slot_id < 0 || slot_id > 1 {
		return error('invalid prefix ring slot_id: ${slot_id}')
	}
	sl := r.slots[slot_id]
	if sl.digest_hi != expected_hi || sl.digest_lo != expected_lo {
		return error('prefix ring digest mismatch on slot ${slot_id}')
	}
	mut kv_out := [][]u8{}
	mut ssm_out := [][]u8{}
	for d in sl.descriptors {
		start := int(d.offset_in_ring)
		end := start + int(d.length)
		if end > sl.buf.len {
			return error('corrupt ring descriptor bounds: ${end} > ${sl.buf.len}')
		}
		chunk := sl.buf[start..end].clone()
		if d.is_ssm {
			ssm_out << chunk
		} else {
			kv_out << chunk
		}
	}
	r.slots[slot_id].in_flight = false
	r.unpacks++
	return kv_out, ssm_out
}

pub struct BranchWriteTask {
pub:
	task_id   u64
	fence_id  u64
	branch_id u64
	stamp     PageStamp
	payload   []u8
}

// Branch-point write-behind queue with fence cancellation so superseded branches never write stale pages.
pub struct BranchWriteBehindQueue {
pub mut:
	next_task_id    u64 = 1
	pending         []BranchWriteTask
	cancelled_fence map[u64]bool
	committed_count u64
	cancelled_count u64
}

pub fn new_branch_write_behind_queue() BranchWriteBehindQueue {
	return BranchWriteBehindQueue{
		pending:         []BranchWriteTask{}
		cancelled_fence: map[u64]bool{}
	}
}

pub fn (mut q BranchWriteBehindQueue) enqueue(fence_id u64, branch_id u64, stamp PageStamp, payload []u8) u64 {
	tid := q.next_task_id
	q.next_task_id++
	q.pending << BranchWriteTask{
		task_id:   tid
		fence_id:  fence_id
		branch_id: branch_id
		stamp:     stamp
		payload:   payload.clone()
	}
	return tid
}

pub fn (mut q BranchWriteBehindQueue) cancel_fence(fence_id u64) {
	q.cancelled_fence[fence_id] = true
}

pub fn (mut q BranchWriteBehindQueue) drain_valid(prov &PageProvenanceTable) []BranchWriteTask {
	mut ready := []BranchWriteTask{}
	for t in q.pending {
		if q.cancelled_fence[t.fence_id] or { false } {
			q.cancelled_count++
			continue
		}
		if !prov.verify_stamp(t.stamp) {
			q.cancelled_count++
			continue
		}
		ready << t
		q.committed_count++
	}
	q.pending.clear()
	return ready
}
