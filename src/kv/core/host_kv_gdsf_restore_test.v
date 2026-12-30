// Scope: CPU-only proofs for HostKvStreamPool GDSF priority and PageTable restore wiring.
// Targets: HostKvStreamPool.get_page/get_page_tracked/peek_lowest_gdsf/evict_lowest_gdsf and PageTable restore paths.
// Invariants: exact byte round-trip on put_page -> evict -> get_page, monotonic GDSF promotion,
// cold-first eviction ordering, and accurate evicted-page offloading under resident budget overflow.
module core

import kv.alloc

fn restore_evicted_page_gdsf(mut pt PageTable, seq_id u64, page_idx int, is_sink bool) !int {
	key := alloc.host_kv_page_key(seq_id, page_idx)
	prior_freq := if entry := pt.host_kv_pool.pages[key] {
		entry.access_count
	} else {
		u32(0)
	}
	data := pt.host_kv_pool.get_page_tracked(seq_id, page_idx)!
	pid := pt.alloc_page(is_sink)!
	tok_count := if pt.page_size > 0 && data.len / 4 > pt.page_size {
		pt.page_size
	} else {
		data.len / 4
	}
	pt.pages[pid].phash = seq_id
	pt.pages[pid].seq_id = int(seq_id)
	pt.pages[pid].tok_count = tok_count
	pt.pages[pid].data = data
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	pt.pages[pid].offloaded_to_ram = false
	pt.pages[pid].access_count = prior_freq + 1
	pt.pages[pid].gdsf_base_l = pt.gdsf_clock
	if pt.host_kv_pool.resident_budget_pages > 0 {
		_, _ = pt.host_kv_pool.touch_hot_slot(seq_id, page_idx)
	}
	pt.prefix_ram_hits++
	pt.restores++
	return pid
}

fn test_host_kv_put_evict_get_and_gdsf_priority_order() {
	mut pt := new_page_table(8, 4, true, false)
	// Resident budget = 2 pages (8 tokens), host budget = 16 MiB.
	pt.configure_host_kv(8, 16)
	defer {
		pt.close_pools()
	}

	// 1. Append 12 tokens (3 pages of 4 tokens) so page 0 is evicted from the 2-page hot tracker.
	toks := [u32(11), 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132]
	pids := pt.append_tokens_kv(7, toks) or { panic('append_tokens_kv failed: ${err}') }
	assert pids.len == 3
	orig_p0 := pt.pages[pids[0]].data.clone()
	assert orig_p0.len == 16
	assert pt.host_kv_pool.has_page(u64(7), 0)
	assert pt.pages[pids[0]].offloaded_to_ram

	// 2. Restore evicted page 0 via restore_evicted_page_gdsf (wired to HostKvStreamPool.get_page).
	restored_pid := restore_evicted_page_gdsf(mut pt, u64(7), 0, false) or {
		panic('restore_evicted_page_gdsf failed: ${err}')
	}
	assert pt.pages[restored_pid].data == orig_p0
	assert pt.pages[restored_pid].tier == .vram
	assert pt.pages[restored_pid].access_count >= 2
	assert pt.pages[restored_pid].gdsf_base_l >= pt.gdsf_clock
	assert !pt.pages[restored_pid].offloaded_to_ram
	assert pt.prefix_ram_hits == 1
	assert pt.restores == 1

	// 3. Direct GDSF priority promotion & eviction ordering in HostKvStreamPool.
	p_cold := []u8{len: 16, init: u8(0xaa)}
	p_hot := []u8{len: 16, init: u8(0xbb)}
	p_mid := []u8{len: 16, init: u8(0xcc)}
	pt.host_kv_pool.put_page(u64(100), 0, p_cold) or { panic(err) }
	pt.host_kv_pool.put_page(u64(200), 0, p_hot) or { panic(err) }
	pt.host_kv_pool.put_page(u64(300), 0, p_mid) or { panic(err) }

	// Promote hot twice and mid once via get_page_tracked (calls get_page_locked + promote_page_gdsf_locked).
	got_hot1 := pt.host_kv_pool.get_page_tracked(u64(200), 0) or { panic(err) }
	got_hot2 := pt.host_kv_pool.get_page_tracked(u64(200), 0) or { panic(err) }
	got_mid := pt.host_kv_pool.get_page_tracked(u64(300), 0) or { panic(err) }
	assert got_hot1 == p_hot && got_hot2 == p_hot && got_mid == p_mid

	// Cold page 100 (freq 1) must be selected and evicted first, advancing gdsf_clock monotonically.
	peek1_seq, peek1_pi := pt.host_kv_pool.peek_lowest_gdsf() or { panic('expected peek 1') }
	assert peek1_seq == u64(100) && peek1_pi == 0
	prev_clock := pt.host_kv_pool.gdsf_clock
	ev1_seq, ev1_pi := pt.host_kv_pool.evict_lowest_gdsf() or { panic('expected eviction 1') }
	assert ev1_seq == u64(100) && ev1_pi == 0
	assert pt.host_kv_pool.gdsf_clock > prev_clock
	assert pt.host_kv_pool_stats().gdsf_evictions == 1

	// Hot page 200 remains restorable with exact bytes and promoted priority.
	restored_hot := restore_evicted_page_gdsf(mut pt, u64(200), 0, false) or { panic(err) }
	assert pt.pages[restored_hot].data == p_hot
	assert pt.pages[restored_hot].access_count == 4

	// Next eviction must pick mid (300) or seq 7 (7) before hot (200).
	ev2_seq, _ := pt.host_kv_pool.evict_lowest_gdsf() or { panic('expected eviction 2') }
	assert ev2_seq != u64(200)
	assert pt.host_kv_pool_stats().gdsf_evictions == 2
}

fn test_load_offloaded_prefix_page_updates_lru_and_restores() {
	mut pt := new_page_table(8, 4, false, false)
	pt.configure_host_kv(16, 4)
	defer {
		pt.close_pools()
	}
	b1 := []u8{len: 64, init: u8(0x12)}
	b2 := []u8{len: 64, init: u8(0x34)}
	pt.store_offloaded_prefix_page(501, b1) or { panic(err) }
	pt.store_offloaded_prefix_page(502, b2) or { panic(err) }
	assert pt.ram_lru_head == 501 && pt.ram_lru_tail == 502

	got, from_disk := pt.load_offloaded_prefix_page(501) or { panic(err) }
	assert !from_disk
	assert got == b1
	assert pt.ram_lru_head == 502 && pt.ram_lru_tail == 501
	assert pt.restores == 1
	assert pt.prefix_ram_hits == 1
	lowest_seq, lowest_pi := pt.host_kv_pool.peek_lowest_gdsf() or { panic('expected lowest page') }
	assert lowest_seq == u64(502) && lowest_pi == 0
	assert pt.host_kv_pool_stats().hits >= 1
	if _ := pt.host_kv_pool.get_page_tracked(9999, 0) {
		assert false, 'expected missing page error for key 9999'
	}

	// Single-item batch load must not double-count restores.
	batch_res, r_hits, d_hits := pt.load_offloaded_prefix_pages_batch([u64(502)])
	assert r_hits == 1 && d_hits == 0
	assert batch_res[0] == b2
	assert pt.restores == 2
}

fn test_host_kv_page_phash_and_drain_pending_ram_demotions() {
	mut pt := new_page_table(8, 4, false, false)
	pt.configure_host_kv(16, 4)
	defer {
		pt.close_pools()
	}

	// Missing entry returns 0; set_page_phash on existing entry round-trips via page_phash.
	assert pt.host_kv_pool.page_phash(777, 0) == 0
	pt.host_kv_pool.put_page(777, 0, []u8{len: 32, init: u8(0x55)}) or { panic(err) }
	assert pt.host_kv_pool.page_phash(777, 0) == 0
	pt.host_kv_pool.set_page_phash(777, 0, 0xdeadbeefcafebabe)
	assert pt.host_kv_pool.page_phash(777, 0) == 0xdeadbeefcafebabe
	// Non-existent key update is a safe no-op.
	pt.host_kv_pool.set_page_phash(888, 1, 0x1234)
	assert pt.host_kv_pool.page_phash(888, 1) == 0

	// drain_pending_ram_demotions on empty queue returns 0.
	assert pt.drain_pending_ram_demotions(4) == 0

	// Store two offloaded pages, remove 901 from LRU so it becomes demotable while 902 stays live in LRU.
	b1 := []u8{len: 64, init: u8(0x11)}
	b2 := []u8{len: 64, init: u8(0x22)}
	pt.store_offloaded_prefix_page(901, b1) or { panic(err) }
	pt.store_offloaded_prefix_page(902, b2) or { panic(err) }
	pt.ram_lru_remove(901)
	assert 901 in pt.ram_pages
	assert 902 in pt.ram_pages

	// Queue [0, 999999 (missing), 902 (live LRU), 901 (cold demotable)].
	pt.pending_ram_demotions = [u64(0), u64(999999), u64(902), u64(901)]
	// Partial drain of 3 items skips 0, missing, and live 902; leaves 901 queued.
	drained_first := pt.drain_pending_ram_demotions(3)
	assert drained_first == 3
	assert pt.pending_ram_demotions == [u64(901)]
	assert 902 in pt.ram_pages
	assert 901 in pt.ram_pages

	// Drain remaining items (max_items=0 means drain all) deletes cold 901 and clears queue.
	drained_rest := pt.drain_pending_ram_demotions(0)
	assert drained_rest == 1
	assert pt.pending_ram_demotions.len == 0
	assert 901 !in pt.ram_pages
	assert 902 in pt.ram_pages
	assert pt.ram_bytes_used == u64(b2.len)
}

fn test_restore_prefix_from_host_consumes_host_pool_entry() {
	mut pt := new_page_table(4, 4, false, false)
	pt.configure_host_kv(16, 4)
	defer {
		pt.close_pools()
	}
	ph1 := u64(0x1234abcd)
	b1 := []u8{len: 16, init: u8(0x7e)}
	pt.host_kv_pool.put_page(ph1, 0, b1) or { panic(err) }
	assert pt.host_kv_pool.has_page(ph1, 0)
	assert pt.host_kv_pool.used_host_bytes == u64(b1.len)

	pid1 := pt.restore_prefix_from_host(ph1, false) or { panic(err) }
	assert pt.pages[pid1].data == b1
	assert !pt.host_kv_pool.has_page(ph1, 0)
	assert pt.host_kv_pool.used_host_bytes == 0

	// Host-only restore_page path must also consume the host entry.
	ph2 := u64(0x5678dcba)
	b2 := []u8{len: 16, init: u8(0x3c)}
	pt.host_kv_pool.put_page(ph2, 0, b2) or { panic(err) }
	assert ph2 !in pt.ram_pages
	assert pt.host_kv_pool.has_page(ph2, 0)

	pid2 := pt.restore_page(ph2, false) or { panic(err) }
	assert pt.pages[pid2].data == b2
	assert !pt.host_kv_pool.has_page(ph2, 0)
	assert pt.host_kv_pool.used_host_bytes == 0
}

fn test_host_kv_pool_peek_lowest_gdsf_non_destructive() {
	mut pool := alloc.new_host_kv_stream_pool(1024, 0)
	defer {
		pool.free_all()
	}
	if _, _ := pool.peek_lowest_gdsf() {
		assert false, 'empty pool peek_lowest_gdsf must return none'
	}
	pool.put_page(u64(11), 0, []u8{len: 64, init: 1}) or { panic(err) }
	pool.put_page(u64(22), 0, []u8{len: 16, init: 2}) or { panic(err) }
	// Larger page with equal access_count has strictly lower GDSF priority.
	seq1, pi1 := pool.peek_lowest_gdsf() or { panic('expected lowest gdsf entry') }
	assert seq1 == u64(11) && pi1 == 0
	// Peek must be non-destructive.
	assert pool.has_page(u64(11), 0)
	assert pool.has_page(u64(22), 0)
	seq2, pi2 := pool.peek_lowest_gdsf() or { panic('expected repeated lowest gdsf entry') }
	assert seq2 == seq1 && pi2 == pi1
}
