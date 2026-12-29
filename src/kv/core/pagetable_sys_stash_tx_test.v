// Focused regression proofs for kv PageTable review fixes: transactional
// stash_pinned_sys same-key replacement (reused ref_count==1 pages stay live,
// old_only freed, failed replacements preserve old entry, LRU eviction down to 0
// other entries), close_pools closing vmm_tx_pools cleanly, and finalize_host_h2d_restore.
module core

import kv.alloc

fn test_stash_pinned_sys_transactional_same_key_replacement() {
	mut pt := new_page_table(16, 4, false, false)
	p0 := pt.alloc_page(false) or { panic(err) }
	p1 := pt.alloc_page(false) or { panic(err) }
	p2 := pt.alloc_page(false) or { panic(err) }

	// Initial stash pins [p0, p1]. Drop caller's allocation ref so stash holds
	// the ONLY reference (ref_count == 1) on p0 and p1.
	_ = pt.stash_pinned_sys('sys_main', [p0, p1], [u32(1), 2, 3, 4], 0) or { panic(err) }
	pt.free_page(p0)
	pt.free_page(p1)
	assert pt.pages[p0].state != .free_page && pt.pages[p0].ref_count == 1
	assert pt.pages[p1].state != .free_page && pt.pages[p1].ref_count == 1

	// Failed replacement (invalid page id 999) MUST leave old entry untouched.
	if _ := pt.stash_pinned_sys('sys_main', [p0, 999], [u32(1), 2], 0) {
		assert false, 'expected error for invalid page id'
	}
	assert pt.pages[p0].state != .free_page && pt.pages[p0].ref_count == 1
	assert pt.pages[p1].state != .free_page && pt.pages[p1].ref_count == 1
	old_e := pt.get_pinned_sys('sys_main') or {
		assert false, 'old entry destroyed on failed replacement'
		return
	}
	assert old_e.page_ids == [p0, p1]

	// Valid same-key replacement [p0, p2]: p0 is reused (must NOT be freed onto
	// free_list), p2 is newly pinned, p1 (old_only) is released and freed.
	free_before := pt.vram_free_count()
	_ = pt.stash_pinned_sys('sys_main', [p0, p2], [u32(5), 6, 7, 8], 0) or { panic(err) }
	assert pt.pages[p0].state != .free_page && pt.pages[p0].ref_count == 1
	assert pt.is_page_pinned_sys(p0)
	assert pt.pages[p0].page_id !in pt.free_list
	assert pt.pages[p1].state == .free_page && pt.pages[p1].ref_count == 0
	assert !pt.is_page_pinned_sys(p1)
	assert pt.pages[p2].state != .free_page && pt.pages[p2].ref_count == 2
	assert pt.is_page_pinned_sys(p2)
	assert pt.vram_free_count() == free_before + 1
}

fn test_stash_pinned_sys_evicts_single_other_entry_on_capacity() {
	mut pt := new_page_table(max_pinned_sys_pages + 16, 4, false, false)
	mut first := []int{cap: max_pinned_sys_pages}
	for _ in 0 .. max_pinned_sys_pages {
		first << pt.alloc_page(false) or { panic(err) }
	}
	_ = pt.stash_pinned_sys('only_other', first, [u32(1)], 0) or { panic(err) }
	assert pt.pinned_sys_count() == 1

	p_new := pt.alloc_page(false) or { panic(err) }
	// With sys_stash.len == 1, adding a new key must evict 'only_other' down to 0
	// other entries so the new key fits within max_pinned_sys_pages.
	_ = pt.stash_pinned_sys('fresh_key', [p_new], [u32(2)], 0) or {
		assert false, 'expected eviction of single other entry: ${err}'
		return
	}
	assert pt.get_pinned_sys('only_other') == none
	assert pt.get_pinned_sys('fresh_key') != none
	assert pt.pinned_sys_count() == 1
}

fn test_close_pools_clears_vmm_tx_pools() {
	mut pt := new_page_table(8, 4, false, false)
	pt.vmm_num_kv_layers = 2
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.ensure_vmm_tx_pools() or { panic(err) }
	assert pt.vmm_tx_pools.len == 2
	pt.close_pools()
	assert pt.vmm_tx_pools.len == 0
	assert pt.vmm_tx_layers == 0
}

fn test_finalize_host_h2d_restore_removes_host_and_ram_tiers() {
	mut pt := new_page_table(8, 4, true, false)
	pid := pt.alloc_page(false) or { panic(err) }
	phash := u64(0x1234abcd5678ef01)
	pt.host_kv_pool.put_page(phash, 0, [u8(1), 2, 3, 4]) or { panic(err) }
	pt.ram_pages[phash] = ArchivedPage{
		data:      [u8(1), 2, 3, 4]
		was_sink:  true
		tok_count: 3
	}
	assert pt.host_kv_pool.has_page(phash, 0)
	assert phash in pt.ram_pages
	pt.finalize_host_h2d_restore(phash, pid, false)
	assert !pt.host_kv_pool.has_page(phash, 0)
	assert phash !in pt.ram_pages
	assert pt.pages[pid].tok_count == 3
	assert pt.pages[pid].state == .fp16_sink
}

fn test_sync_vmm_tx_pools_and_reclaim_zero_slab_guards() {
	mut pt := new_page_table(8, 4, false, false)
	pt.vmm_num_kv_layers = 1
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.ensure_vmm_tx_pools() or { panic(err) }
	defer {
		pt.close_pools()
	}

	// Kills pagetable.v:655 (slab_bytes == 0 -> false): when slab_bytes == 0,
	// reclaim_free_vmm_slabs must return 0 before running sync_vmm_tx_pools().
	pt.vmm_pool = alloc.ElasticVmmPool{
		slab_bytes: 0
	}
	pt.vmm_tx_pools[0].reserved_page_ids = [0]
	pt.vmm_tx_pools[0].reserved_set[0] = true
	assert pt.reclaim_free_vmm_slabs() == 0
	assert pt.vmm_tx_pools[0].reserved_page_ids.len == 1

	// Kills pagetable.v:554 (transaction_failed || quarantined -> &&):
	// either condition alone must fail sync_vmm_tx_pools().
	pt.vmm_tx_pools[0].transaction_failed = true
	pt.vmm_tx_pools[0].quarantined_page_ids = map[int]bool{}
	if _ := pt.sync_vmm_tx_pools() {
		assert false, 'sync_vmm_tx_pools must fail when transaction_failed is latched'
	}
	pt.vmm_tx_pools[0].transaction_failed = false
	pt.vmm_tx_pools[0].quarantined_page_ids = {
		0: true
	}
	if _ := pt.sync_vmm_tx_pools() {
		assert false, 'sync_vmm_tx_pools must fail when quarantined_page_ids is non-empty'
	}
}
