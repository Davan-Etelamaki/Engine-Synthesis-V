module core

import cuda

fn (mut pt PageTable) ram_lru_remove(phash u64) {
	if phash == 0 {
		return
	}
	in_list := phash == pt.ram_lru_head || phash == pt.ram_lru_tail || phash in pt.ram_lru_prev
		|| phash in pt.ram_lru_next
	if !in_list {
		return
	}
	prev := pt.ram_lru_prev[phash] or { u64(0) }
	next := pt.ram_lru_next[phash] or { u64(0) }
	if prev != 0 {
		if next != 0 {
			pt.ram_lru_next[prev] = next
		} else {
			pt.ram_lru_next.delete(prev)
		}
	} else if pt.ram_lru_head == phash {
		pt.ram_lru_head = next
	}
	if next != 0 {
		if prev != 0 {
			pt.ram_lru_prev[next] = prev
		} else {
			pt.ram_lru_prev.delete(next)
		}
	} else if pt.ram_lru_tail == phash {
		pt.ram_lru_tail = prev
	}
	pt.ram_lru_prev.delete(phash)
	pt.ram_lru_next.delete(phash)
	if pt.ram_lru_len > 0 {
		pt.ram_lru_len--
	}
}

fn (mut pt PageTable) ram_lru_touch(phash u64) {
	if phash == 0 {
		return
	}
	if pt.ram_lru_tail == phash && pt.ram_lru_len > 0 {
		return
	}
	pt.ram_lru_remove(phash)
	if pt.ram_lru_tail == 0 {
		pt.ram_lru_head = phash
		pt.ram_lru_tail = phash
	} else {
		pt.ram_lru_next[pt.ram_lru_tail] = phash
		pt.ram_lru_prev[phash] = pt.ram_lru_tail
		pt.ram_lru_tail = phash
	}
	pt.ram_lru_len++
}

fn (mut pt PageTable) ram_lru_pop_head() u64 {
	h := pt.ram_lru_head
	if h == 0 {
		return 0
	}
	pt.ram_lru_remove(h)
	return h
}

fn (mut pt PageTable) ram_insert_page(phash u64, ap &ArchivedPage) {
	if old_rp := pt.ram_pages[phash] {
		old_sz := u64(if old_rp.byte_len > 0 { old_rp.byte_len } else { old_rp.data.len })
		pt.ram_bytes_used = if pt.ram_bytes_used >= old_sz { pt.ram_bytes_used - old_sz } else { 0 }
	}
	new_sz := u64(if ap.byte_len > 0 { ap.byte_len } else { ap.data.len })
	pt.ram_pages[phash] = *ap
	pt.ram_bytes_used += new_sz
}

fn (mut pt PageTable) ram_delete_page(phash u64) {
	if old_rp := pt.ram_pages[phash] {
		old_sz := u64(if old_rp.byte_len > 0 { old_rp.byte_len } else { old_rp.data.len })
		pt.ram_bytes_used = if pt.ram_bytes_used >= old_sz { pt.ram_bytes_used - old_sz } else { 0 }
		pt.ram_pages.delete(phash)
	}
	pt.ram_lru_remove(phash)
	if pt.ram_pages.len == 0 {
		pt.ram_pages = map[u64]ArchivedPage{}
		pt.ram_lru_prev = map[u64]u64{}
		pt.ram_lru_next = map[u64]u64{}
		pt.ram_lru_head = 0
		pt.ram_lru_tail = 0
		pt.ram_lru_len = 0
		pt.ram_bytes_used = 0
	}
}

fn (pt &PageTable) ram_lru_contains(phash u64) bool {
	if phash == 0 {
		return false
	}
	return phash == pt.ram_lru_head || phash == pt.ram_lru_tail || phash in pt.ram_lru_prev
		|| phash in pt.ram_lru_next
}

fn (mut pt PageTable) notify_offloaded_evicted(phash u64) {
	if phash != 0 && pt.on_evict_offloaded != unsafe { nil } {
		pt.on_evict_offloaded(phash)
	}
}

const pagetable_max_disk_pages_meta = 4096

struct DiskMetaOrder {
	phash       u64
	last_access u64
}

fn (mut pt PageTable) prune_stale_disk_pages() int {
	if pt.disk_pages.len == 0 {
		return 0
	}
	if pt.disk_tier == unsafe { nil } {
		keys := pt.disk_pages.keys()
		pt.disk_pages = map[u64]ArchivedPage{}
		for k in keys {
			if k !in pt.ram_pages {
				pt.notify_offloaded_evicted(k)
			}
		}
		return keys.len
	}
	live_disk := pt.disk_tier.stats().total_pages
	// Skip full-map metadata trim on non-evicting hot spills when disk_pages <= live_disk.
	if pt.disk_pages.len <= pagetable_max_disk_pages_meta && pt.disk_pages.len <= live_disk {
		return 0
	}
	mut pruned := 0
	keys := pt.disk_pages.keys()
	for k in keys {
		if !pt.disk_tier.has_page(k) {
			pt.disk_pages.delete(k)
			pruned++
			if k !in pt.ram_pages {
				pt.notify_offloaded_evicted(k)
			}
		}
	}
	if pt.disk_pages.len > pagetable_max_disk_pages_meta {
		mut entries := []DiskMetaOrder{cap: pt.disk_pages.len}
		for k, dp in pt.disk_pages {
			// Skip RAM-resident entries so later RAM eviction never loses their disk backing.
			if k in pt.ram_pages {
				continue
			}
			entries << DiskMetaOrder{
				phash:       k
				last_access: dp.last_access
			}
		}
		entries.sort_with_compare(fn (a &DiskMetaOrder, b &DiskMetaOrder) int {
			if a.last_access < b.last_access { return -1 }
			if a.last_access > b.last_access { return 1 }
			if a.phash < b.phash { return -1 }
			if a.phash > b.phash { return 1 }
			return 0
		})
		excess := pt.disk_pages.len - pagetable_max_disk_pages_meta
		mut dt := unsafe { pt.disk_tier }
		mut deleted := 0
		for i := 0; i < entries.len && deleted < excess; i++ {
			k := entries[i].phash
			if dt.has_page(k) {
				_ = dt.delete_page(k)
			}
			pt.disk_pages.delete(k)
			pruned++
			deleted++
			pt.notify_offloaded_evicted(k)
		}
	}
	return pruned
}

pub fn (mut pt PageTable) drain_pending_ram_demotions(max_items int) int {
	if pt.pending_ram_demotions.len == 0 {
		return 0
	}
	lim := if max_items <= 0 || max_items > pt.pending_ram_demotions.len {
		pt.pending_ram_demotions.len
	} else {
		max_items
	}
	mut drained := 0
	for drained < lim {
		old_h := pt.pending_ram_demotions[drained]
		drained++
		if old_h == 0 || old_h !in pt.ram_pages || pt.ram_lru_contains(old_h) {
			continue
		}
		if pt.disk_tier != unsafe { nil } {
			pt.demote_ram_to_disk(old_h) or {
				eprintln('[pagetable] demote_ram_to_disk failed for page ${old_h}: ${err}; dropping from RAM')
				pt.ram_delete_page(old_h)
				pt.host_kv_pool.remove_page(old_h, 0)
				pt.notify_offloaded_evicted(old_h)
				u64(0)
			}
		} else {
			pt.ram_delete_page(old_h)
			pt.host_kv_pool.remove_page(old_h, 0)
			pt.notify_offloaded_evicted(old_h)
		}
	}
	if drained >= pt.pending_ram_demotions.len {
		pt.pending_ram_demotions = []u64{}
	} else {
		pt.pending_ram_demotions = pt.pending_ram_demotions[drained..].clone()
	}
	return drained
}

fn (pt &PageTable) pending_ram_demotion_bytes() u64 {
	mut total := u64(0)
	for h in pt.pending_ram_demotions {
		if h == 0 || pt.ram_lru_contains(h) {
			continue
		}
		if rp := pt.ram_pages[h] {
			total += u64(if rp.byte_len > 0 { rp.byte_len } else { rp.data.len })
		}
	}
	return total
}

fn (mut pt PageTable) spill_offloaded_prefix_to_disk(phash u64, data []u8) ! {
	if pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached for direct spill of phash ${phash}')
	}
	if data.len == 0 {
		return error('cannot spill empty prefix page ${phash} to disk')
	}
	mut dt := unsafe { pt.disk_tier }
	dt.put_page(phash, data)!
	pt.ram_delete_page(phash)
	pt.host_kv_pool.remove_page(phash, 0)
	pt.disk_pages[phash] = ArchivedPage{
		phash:     phash
		tier:      .disk
		tok_count: pt.page_size
		byte_len:  data.len
	}
	pt.demotions_to_disk++
	pt.prune_stale_disk_pages()
}

fn is_host_kv_space_error(err_msg string) bool {
	return err_msg.contains('host RAM budget exceeded')
}

fn (mut pt PageTable) drop_ram_evicted_page(phash u64) {
	pt.ram_delete_page(phash)
	pt.host_kv_pool.remove_page(phash, 0)
	pt.notify_offloaded_evicted(phash)
}

fn (mut pt PageTable) cleanup_orphaned_ram_entry(phash u64) {
	if rp := pt.ram_pages[phash] {
		if rp.data.len == 0 && rp.byte_len > 0 && !pt.host_kv_pool.has_page(phash, 0) {
			pt.ram_delete_page(phash)
			pt.notify_offloaded_evicted(phash)
		}
	}
}

fn (mut pt PageTable) put_page_with_evict(phash u64, data []u8, defer_disk_demote bool) bool {
	mut put_ok := true
	pt.host_kv_pool.put_page(phash, 0, data) or {
		put_ok = false
		if !is_host_kv_space_error(err.msg()) {
			eprintln('[pagetable] WARN: host_kv_pool put_page non-space failure phash=${phash}: ${err}')
			return false
		}
		// Evict lowest-GDSF pages (spilling to DiskTier when attached) until space is available or pool is empty.
		for pt.host_kv_pool.pages.len > 0 {
			if !pt.evict_one_host_kv_page(defer_disk_demote) {
				break
			}
			_, _ = pt.host_kv_pool.reclaim_empty_slabs()
			pt.host_kv_pool.put_page(phash, 0, data) or {
				eprintln('[pagetable] WARN: host_kv_pool retry put_page failed phash=${phash}: ${err}')
				if !is_host_kv_space_error(err.msg()) {
					break
				}
				continue
			}
			put_ok = true
			break
		}
	}
	if put_ok {
		pt.host_kv_pool.set_page_phash(phash, 0, phash)
	}
	return put_ok
}

fn (pt &PageTable) ram_existing_unpending_bytes(phash u64, defer_disk_demote bool) u64 {
	old_rp := pt.ram_pages[phash] or { return u64(0) }
	if defer_disk_demote && !pt.ram_lru_contains(phash) {
		for h in pt.pending_ram_demotions {
			if h == phash {
				return u64(0)
			}
		}
	}
	return u64(if old_rp.byte_len > 0 { old_rp.byte_len } else { old_rp.data.len })
}

fn (mut pt PageTable) evict_ram_for_incoming_bytes(phash u64, incoming_bytes u64, defer_disk_demote bool) {
	mut pending_bytes := if defer_disk_demote && pt.pending_ram_demotions.len > 0 {
		pt.pending_ram_demotion_bytes()
	} else {
		u64(0)
	}
	old_sz := pt.ram_existing_unpending_bytes(phash, defer_disk_demote)
	for pt.ram_lru_len > 0 {
		base_ram := if pt.ram_bytes_used >= old_sz {
			pt.ram_bytes_used - old_sz
		} else {
			u64(0)
		}
		live_ram := if base_ram > pending_bytes {
			base_ram - pending_bytes
		} else {
			u64(0)
		}
		over_bytes := pt.max_ram_bytes > 0 && live_ram + incoming_bytes > pt.max_ram_bytes
		over_pages := pt.ram_tier_limit_pages > 0 && pt.ram_pages.len >= pt.ram_tier_limit_pages
			&& phash !in pt.ram_pages
		spill_hint := pt.max_ram_bytes > 0 && pt.disk_tier != unsafe { nil }
			&& pt.host_kv_pool.should_spill_to_disk(incoming_bytes)
		if !over_bytes && !over_pages && !spill_hint {
			break
		}
		if pt.ram_lru_len == 1 && pt.ram_lru_head == phash {
			break
		}
		old_h := pt.ram_lru_pop_head()
		if old_h == 0 {
			break
		}
		if old_h == phash || old_h !in pt.ram_pages {
			continue
		}
		if pt.disk_tier != unsafe { nil } {
			if defer_disk_demote {
				if rp := pt.ram_pages[old_h] {
					pending_bytes += u64(if rp.byte_len > 0 { rp.byte_len } else { rp.data.len })
				}
				pt.pending_ram_demotions << old_h
			} else {
				pt.demote_ram_to_disk(old_h) or {
					// Contract (Case C): under budget pressure an un-demotable page is dropped
					// rather than retained in RAM so memory stays strictly bounded.
					eprintln('[pagetable] demote_ram_to_disk failed for page ${old_h}: ${err}; dropping from RAM')
					pt.drop_ram_evicted_page(old_h)
					u64(0)
				}
			}
		} else {
			pt.drop_ram_evicted_page(old_h)
		}
	}
}

fn (mut pt PageTable) store_offloaded_prefix_page_inner(phash u64, data []u8, defer_disk_demote bool) ! {
	if phash == 0 {
		return error('store_offloaded_prefix_page requires non-zero phash')
	}
	pt.access_tick++
	// Case A: RAM tier disabled (max_ram_bytes == 0) — never accumulate V-heap clones.
	if pt.max_ram_bytes == 0 {
		if pt.disk_tier != unsafe { nil } {
			pt.spill_offloaded_prefix_to_disk(phash, data)!
			return
		}
		return error('RAM tier disabled (max_ram_bytes == 0) and no DiskTier attached')
	}
	if u64(data.len) > pt.max_ram_bytes {
		if pt.disk_tier != unsafe { nil } {
			pt.spill_offloaded_prefix_to_disk(phash, data)!
			return
		}
		return error('offloaded prefix page ${phash} (${data.len} B) exceeds max_ram_bytes (${pt.max_ram_bytes} B)')
	}
	pool_configured := pt.host_kv_pool.max_host_bytes > 0 || pt.host_kv_pool.resident_budget_pages > 0
	if pool_configured && data.len > 0 && !pt.host_kv_pool.can_ever_fit(u64(data.len)) {
		// Case B pre-check: slab-aligned size cannot fit in host_kv_pool; never evict live pages.
		if pt.disk_tier != unsafe { nil } {
			pt.spill_offloaded_prefix_to_disk(phash, data)!
			return
		}
		return error('offloaded prefix page ${phash} (${data.len} B) cannot fit in host_kv_pool (effective_max=${pt.host_kv_pool.effective_max_host_bytes()} B, slab_bytes=${pt.host_kv_pool.slab_bytes} B)')
	}
	// H269: evict capacity strictly before storing the incoming entry into host_kv_pool
	// or ram_pages so eviction hooks precede store hooks and resident counts never exceed budget.
	pt.evict_ram_for_incoming_bytes(phash, u64(data.len), defer_disk_demote)
	mut stored_in_pool := false
	if pool_configured && data.len > 0 {
		stored_in_pool = pt.put_page_with_evict(phash, data, defer_disk_demote)
		if !stored_in_pool {
			// Case B: host_kv_pool put_page failed — never fall back to unbounded V-heap clone.
			if pt.disk_tier != unsafe { nil } {
				pt.spill_offloaded_prefix_to_disk(phash, data) or {
					pt.cleanup_orphaned_ram_entry(phash)
					return err
				}
				return
			}
			pt.cleanup_orphaned_ram_entry(phash)
			return error('host_kv_pool put_page failed for phash ${phash}; refusing V-heap fallback')
		}
	}
	if !stored_in_pool && data.len > 0 {
		old_sz := pt.ram_existing_unpending_bytes(phash, defer_disk_demote)
		base_bytes := if pt.ram_bytes_used >= old_sz { pt.ram_bytes_used - old_sz } else { 0 }
		pend_bytes := if defer_disk_demote && pt.pending_ram_demotions.len > 0 {
			pt.pending_ram_demotion_bytes()
		} else {
			u64(0)
		}
		live_ram := if base_bytes > pend_bytes { base_bytes - pend_bytes } else { u64(0) }
		if pt.max_ram_bytes > 0
			&& (u64(data.len) > pt.max_ram_bytes || live_ram > pt.max_ram_bytes - u64(data.len)) {
			if pt.disk_tier != unsafe { nil } {
				pt.spill_offloaded_prefix_to_disk(phash, data) or {
					pt.cleanup_orphaned_ram_entry(phash)
					return err
				}
				return
			}
			pt.cleanup_orphaned_ram_entry(phash)
			return error('RAM tier full (${live_ram} + ${data.len} > ${pt.max_ram_bytes}); refusing V-heap clone for phash ${phash}')
		}
		cuda.guard_host_ram_alloc(u64(data.len), 'kv.pagetable.ram_tier') or {
			pt.cleanup_orphaned_ram_entry(phash)
			return err
		}
		if pool_configured {
			pt.host_kv_pool.remove_page(phash, 0)
		}
	}
	if !stored_in_pool && data.len == 0 && pool_configured {
		pt.host_kv_pool.remove_page(phash, 0)
	}
	pt.ram_insert_page(phash, &ArchivedPage{
		phash:       phash
		tier:        .ram
		data:        if stored_in_pool { []u8{} } else { data.clone() }
		byte_len:    data.len
		tok_count:   pt.page_size
		last_access: pt.access_tick
	})
	pt.ram_lru_touch(phash)
}

pub fn (mut pt PageTable) store_offloaded_prefix_page(phash u64, data []u8) ! {
	pt.store_offloaded_prefix_page_inner(phash, data, false)!
}

pub fn (pt &PageTable) has_offloaded_prefix_page(phash u64) bool {
	if phash == 0 {
		return false
	}
	if pt.host_kv_pool.has_page(phash, 0) || phash in pt.ram_pages {
		return true
	}
	return pt.disk_tier != unsafe { nil } && (phash in pt.disk_pages || pt.disk_tier.has_page(phash))
}

pub fn (mut pt PageTable) load_offloaded_prefix_page(phash u64) !([]u8, bool) {
	if pt.host_kv_pool.has_page(phash, 0) {
		bytes := pt.host_kv_pool.get_page_tracked(phash, 0)!
		pt.access_tick++
		if phash in pt.ram_pages {
			pt.ram_pages[phash].last_access = pt.access_tick
		}
		pt.ram_lru_touch(phash)
		pt.prefix_ram_hits++
		pt.restores++
		return bytes, false
	}
	if rp := pt.ram_pages[phash] {
		mut bytes := []u8{}
		if rp.data.len == 0 && rp.byte_len > 0 {
			bytes = pt.host_kv_pool.get_page_tracked(phash, 0) or {
				pt.ram_delete_page(phash)
				[]u8{}
			}
		} else {
			bytes = rp.data.clone()
		}
		if bytes.len > 0 {
			pt.access_tick++
			pt.ram_pages[phash].last_access = pt.access_tick
			pt.ram_lru_touch(phash)
			pt.prefix_ram_hits++
			pt.restores++
			return bytes, false
		}
		pt.ram_delete_page(phash)
	}
	if pt.disk_tier != unsafe { nil } && (phash in pt.disk_pages || pt.disk_tier.has_page(phash)) {
		mut dt := unsafe { pt.disk_tier }
		bytes := dt.get_page(phash)!
		pt.prefix_disk_hits++
		return bytes, true
	}
	return error('offloaded prefix page ${phash} not found in RAM or Disk')
}

pub fn (mut pt PageTable) load_offloaded_prefix_pages_batch(phashes []u64) ([][]u8, int, int) {
	mut results := [][]u8{len: phashes.len}
	if phashes.len == 0 {
		return results, 0, 0
	}
	if phashes.len == 1 && phashes[0] != 0 {
		phash := phashes[0]
		if bytes, from_disk := pt.load_offloaded_prefix_page(phash) {
			results[0] = bytes
			if from_disk {
				pt.restores++
				// Re-cache a disk-restored prefix page in RAM/host tier only when
				// its reuse value clears the break-even threshold for one page block.
				policy := PrefixEvictPolicy{}
				if pt.check_break_even_prefix(pt.page_size, u64(bytes.len), policy) {
					pt.store_offloaded_prefix_page(phash, bytes) or {
						pt.prefix_store_failures++
						eprintln('[pagetable] WARN prefix RAM re-cache after disk restore failed phash=${phash}: ${err}')
					}
				}
				return results, 0, 1
			}
			return results, 1, 0
		}
		return results, 0, 0
	}
	mut ram_hits := 0
	mut disk_hits := 0
	mut disk_indices := []int{}
	mut disk_hashes := []u64{}
	for i, phash in phashes {
		if phash == 0 {
			continue
		}
		if pt.host_kv_pool.has_page(phash, 0) {
			if bytes := pt.host_kv_pool.get_page_tracked(phash, 0) {
				pt.access_tick++
				if phash in pt.ram_pages {
					pt.ram_pages[phash].last_access = pt.access_tick
				}
				pt.ram_lru_touch(phash)
				results[i] = bytes
				pt.prefix_ram_hits++
				pt.restores++
				ram_hits++
				continue
			}
		}
		if rp := pt.ram_pages[phash] {
			bytes := if rp.data.len == 0 && rp.byte_len > 0 {
				pt.host_kv_pool.get_page_tracked(phash, 0) or { []u8{} }
			} else {
				rp.data.clone()
			}
			if bytes.len > 0 {
				pt.access_tick++
				pt.ram_pages[phash].last_access = pt.access_tick
				pt.ram_lru_touch(phash)
				results[i] = bytes
				pt.prefix_ram_hits++
				pt.restores++
				ram_hits++
			} else {
				pt.ram_delete_page(phash)
				disk_indices << i
				disk_hashes << phash
			}
		} else {
			disk_indices << i
			disk_hashes << phash
		}
	}
	if pt.disk_tier != unsafe { nil } && disk_hashes.len > 0 {
		mut dt := unsafe { pt.disk_tier }
		ticket := dt.issue_prefetch(disk_hashes)
		fetched := dt.finish_prefetch(ticket)
		for j, orig_idx in disk_indices {
			if j < fetched.len && fetched[j].len > 0 {
				phash := disk_hashes[j]
				data := fetched[j]
				policy := PrefixEvictPolicy{}
				if pt.check_break_even_prefix(pt.page_size, u64(data.len), policy) {
					pt.store_offloaded_prefix_page_inner(phash, data, true) or {
						pt.prefix_store_failures++
						eprintln('[pagetable] WARN prefix deferred RAM re-cache after disk restore failed phash=${phash}: ${err}')
					}
				}
				pt.prefix_disk_hits++
				pt.restores++
				disk_hits++
				results[orig_idx] = data
			}
		}
		if pt.pending_ram_demotions.len > 0 {
			drained := pt.drain_pending_ram_demotions(0)
			if pt.pending_ram_demotions.len > 0 {
				eprintln('[pagetable] WARN: pending_ram_demotions still non-empty after draining ${drained} items: rem=${pt.pending_ram_demotions.len}')
			}
		}
	}
	return results, ram_hits, disk_hits
}

pub fn (mut pt PageTable) flush_ram_to_disk() int {
	mut flushed := pt.drain_pending_ram_demotions(0)
	if pt.branch_wb.pending.len > 0 {
		ready := pt.branch_wb.drain_valid(&pt.provenance)
		for t in ready {
			if t.payload.len > 0 && t.branch_id != 0 {
				pt.store_offloaded_prefix_page(t.branch_id, t.payload) or {
					pt.prefix_store_failures++
					eprintln('[pagetable] WARN branch write-behind prefix store failed branch=${t.branch_id}: ${err}')
				}
			}
		}
	}
	if pt.disk_tier == unsafe { nil } {
		return flushed
	}
	mut dt := unsafe { pt.disk_tier }
	for phash, rp in pt.ram_pages {
		payload := if rp.data.len == 0 && rp.byte_len > 0 {
			pt.host_kv_pool.get_page(phash, 0) or {
				eprintln('[pagetable] WARN: flush host_kv_pool get_page failed phash=${phash}: ${err}')
				continue
			}
		} else {
			rp.data
		}
		dt.put_page(phash, payload) or {
			_ = dt.evict_lru(u64(payload.len))
			dt.put_page(phash, payload) or {
				eprintln('[pagetable] WARN: flush disk_tier retry put_page failed phash=${phash}: ${err}')
				continue
			}
		}
		flushed++
	}
	return flushed
}

pub fn (pt &PageTable) ram_prefix_pages_count() int {
	return pt.ram_page_count()
}

pub fn (pt &PageTable) disk_prefix_pages_count() int {
	return if pt.disk_tier != unsafe { nil } && pt.disk_tier.stats().total_pages > pt.disk_pages.len {
		pt.disk_tier.stats().total_pages
	} else {
		pt.disk_pages.len
	}
}

// has_disk_page checks whether ch is present in the attached DiskTier (false when detached).
pub fn (pt &PageTable) has_disk_page(ch u64) bool {
	if ch == 0 || pt.disk_tier == unsafe { nil } {
		return false
	}
	return pt.disk_tier.has_page(ch)
}

// put_disk_page writes payload synchronously to the attached DiskTier.
pub fn (mut pt PageTable) put_disk_page(ch u64, payload []u8) ! {
	if ch == 0 || pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached or invalid page hash')
	}
	mut dt := unsafe { pt.disk_tier }
	dt.put_page(ch, payload)!
}

// put_disk_page_background writes payload to the attached DiskTier unless a demand read preempts it.
pub fn (mut pt PageTable) put_disk_page_background(ch u64, payload []u8) !bool {
	if pt.disk_tier == unsafe { nil } {
		return error('no DiskTier attached')
	}
	mut dt := unsafe { pt.disk_tier }
	return dt.put_page_background(ch, payload)
}
