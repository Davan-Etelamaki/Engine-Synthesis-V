// Dual-index O(log N) extent allocator & bidirectional coalescing proofs.
// Targets: ExtentAllocator.free_extent, alloc_best_fit, reserve_best_fit,
// commit_reservation, abort_reservation, latch_write_error, AVL height bounds,
// and live wiring in HostKvStreamPool.
module alloc

import cuda

fn test_extent_allocator_best_fit_split_and_tie_break() {
	mut a := new_extent_allocator()
	_ = a.free_extent(0, 0, 1024) or { panic(err) }
	_ = a.free_extent(0, 2048, 256) or { panic(err) }
	_ = a.free_extent(0, 4096, 256) or { panic(err) }
	_ = a.free_extent(0, 8192, 512) or { panic(err) }

	// Exact best-fit picks size 256 with lowest offset (2048 over 4096).
	s1 := a.alloc_best_fit(256) or { panic('expected 256B fit') }
	assert s1.slab_idx == 0 && s1.offset == 2048 && s1.size == 256

	// Best-fit with split: need 300 -> picks 512 at 8192, splits remainder [8492, 212).
	s2 := a.alloc_best_fit(300) or { panic('expected 300B fit') }
	assert s2.offset == 8192 && s2.size == 300
	st := a.stats()
	assert st.split_count == 1
	assert st.free_extents == 3
	assert st.free_bytes == 1024 + 256 + 212

	// Allocate exact remainder 212 -> picks 8492.
	s3 := a.alloc_best_fit(212) or { panic('expected 212B fit') }
	assert s3.offset == 8492 && s3.size == 212
	assert a.stats().free_extents == 2
}

fn test_extent_allocator_bidirectional_coalescing_and_cross_slab_isolation() {
	mut a := new_extent_allocator()
	// Insert left [0, 100) and right [200, 150) on slab 0, plus [350, 50) on slab 1.
	_ = a.free_extent(0, 0, 100) or { panic(err) }
	_ = a.free_extent(0, 200, 150) or { panic(err) }
	_ = a.free_extent(1, 350, 50) or { panic(err) }
	assert a.stats().free_extents == 3

	// Free middle [100, 100) on slab 0 -> must coalesce BOTH left and right into [0, 350)!
	merged := a.free_extent(0, 100, 100) or { panic(err) }
	assert merged.slab_idx == 0 && merged.offset == 0 && merged.size == 350
	st := a.stats()
	assert st.free_extents == 2 // [0, 350) on slab 0 + [350, 50) on slab 1 (must NOT merge across slabs)
	assert st.coalesce_merges == 2
	assert st.free_bytes == 400

	// Now allocate 350 -> must succeed from coalesced slab 0 extent.
	got := a.alloc_best_fit(350) or { panic('expected 350B coalesced allocation') }
	assert got.slab_idx == 0 && got.offset == 0 && got.size == 350
}

fn test_extent_allocator_fail_closed_overlap_bounds_and_write_latch() {
	mut a := new_extent_allocator()
	_ = a.free_extent(0, 100, 100) or { panic(err) }

	// Double-free / overlap with predecessor and successor fail closed.
	mut err_dup := false
	_ = a.free_extent(0, 100, 50) or {
		err_dup = true
		ExtentSpan{}
	}
	assert err_dup
	mut err_left := false
	_ = a.free_extent(0, 150, 100) or {
		err_left = true
		ExtentSpan{}
	}
	assert err_left
	mut err_right := false
	_ = a.free_extent(0, 50, 60) or {
		err_right = true
		ExtentSpan{}
	}
	assert err_right
	mut err_zero := false
	_ = a.free_extent(0, 500, 0) or {
		err_zero = true
		ExtentSpan{}
	}
	assert err_zero
	mut err_neg := false
	_ = a.free_extent(-1, 0, 64) or {
		err_neg = true
		ExtentSpan{}
	}
	assert err_neg

	// Transactional reservation commit + abort with coalescing.
	mut res := a.reserve_best_fit(40) or { panic(err) }
	assert res.span.offset == 100 && res.span.size == 40
	assert a.stats().active_reserves == 1
	reclaimed := a.abort_reservation(mut res) or { panic(err) }
	assert reclaimed.offset == 100 && reclaimed.size == 100
	assert a.stats().free_extents == 1 && a.stats().active_reserves == 0

	// Write error latch fails closed on allocations & reservations.
	a.latch_write_error()
	assert a.alloc_best_fit(16) == none
	mut latched_err := false
	_ = a.reserve_best_fit(16) or {
		latched_err = true
		ExtentReservation{}
	}
	assert latched_err
}

fn test_extent_allocator_avl_logarithmic_height_at_scale() {
	mut a := new_extent_allocator()
	// Insert 256 disjoint extents in ascending order (worst case for unbalanced BST).
	for i := 0; i < 256; i++ {
		_ = a.free_extent(0, u64(i * 128), 64) or { panic(err) }
	}
	st := a.stats()
	assert st.free_extents == 256
	// AVL max height for N=256 is <= 12 (strictly O(log N)).
	assert st.offset_tree_height <= 12
	assert st.size_tree_height <= 12

	// Free all 256 gaps [i*128 + 64, 64) -> entire range must coalesce into 1 extent!
	for i := 0; i < 256; i++ {
		_ = a.free_extent(0, u64(i * 128 + 64), 64) or { panic(err) }
	}
	st2 := a.stats()
	assert st2.free_extents == 1
	assert st2.free_bytes == u64(256 * 128)
}

fn test_extent_allocator_live_wired_in_host_kv_stream_pool() {
	mut pool := new_host_kv_stream_pool(4, 16)
	defer {
		pool.free_all()
	}
	p0 := []u8{len: 256, init: u8(0x11)}
	p1 := []u8{len: 256, init: u8(0x22)}
	pool.put_page(1, 0, p0) or { panic(err) }
	pool.put_page(1, 1, p1) or { panic(err) }
	assert pool.remove_page(1, 0)
	assert pool.remove_page(1, 1)
	// Adjacent 256B + 256B extents must coalesce into a single 512B free extent!
	st := pool.extent_alloc.stats()
	assert st.free_extents == 1
	assert st.free_bytes == 512
	assert st.coalesce_merges >= 1

	// Putting a 512B page must reuse the coalesced extent without advancing slab tail.
	slab_used_before := pool.slabs[0].used
	p_big := []u8{len: 512, init: u8(0x5a)}
	pool.put_page(2, 0, p_big) or { panic(err) }
	assert pool.slabs[0].used == slab_used_before
	assert pool.extent_alloc.stats().free_extents == 0
	got := pool.get_page(2, 0) or { panic(err) }
	assert got.len == 512 && got[0] == u8(0x5a) && got[511] == u8(0x5a)
}

fn test_extent_allocator_transactional_free_preserves_pred_on_succ_overlap() {
	mut a := new_extent_allocator()
	_ = a.free_extent(0, 0, 100) or { panic(err) }
	_ = a.free_extent(0, 200, 100) or { panic(err) }
	assert a.stats().free_extents == 2
	assert a.stats().free_bytes == 200

	// [100, 250) touches pred [0, 100) cleanly but overlaps succ [200, 300).
	// Must fail closed WITHOUT deleting pred [0, 100) or bumping coalesce_merges.
	mut failed := false
	_ = a.free_extent(0, 100, 150) or {
		failed = true
		ExtentSpan{}
	}
	assert failed

	st := a.stats()
	assert st.free_extents == 2
	assert st.free_bytes == 200
	assert st.coalesce_merges == 0
	extents := a.list_free_extents_by_offset()
	assert extents.len == 2
	assert extents[0].offset == 0 && extents[0].size == 100
	assert extents[1].offset == 200 && extents[1].size == 100

	// Confirm [0, 100) is still present in the size tree too.
	s := a.alloc_best_fit(100) or { panic('expected [0,100) intact in size tree') }
	assert s.offset == 0 && s.size == 100
}

fn test_host_kv_stream_pool_free_all_resets_hot_tracker() {
	mut pool := new_host_kv_stream_pool(4, 16)
	_, _ = pool.touch_hot_slot(1, 0)
	_, _ = pool.touch_hot_slot(1, 1)
	assert pool.hot_tracker.resident_count() == 2
	assert pool.hot_tracker.is_resident(host_kv_page_key(1, 0))
	pool.free_all()
	assert pool.hot_tracker.resident_count() == 0
	assert !pool.hot_tracker.is_resident(host_kv_page_key(1, 0))
}

fn test_host_kv_stream_pool_evict_reclaim_and_chats_clear_for_pressure() {
	mut pool := new_host_kv_stream_pool(8, 16)
	defer {
		pool.free_all()
	}
	// Allocate two distinct slabs using 1.5 MiB pages (cannot share one 2 MiB slab).
	p_a := []u8{len: 1536 * 1024, init: u8(0x11)}
	p_b := []u8{len: 1536 * 1024, init: u8(0x22)}
	pool.put_page(1, 0, p_a) or { panic(err) }
	pool.put_page(2, 0, p_b) or { panic(err) }
	// Promote page (1, 0) so page (2, 0) has lower GDSF priority and is evicted first.
	_ = pool.get_page_tracked(1, 0) or { panic(err) }
	assert pool.slabs.len == 2

	// White-box checks on locked GDSF helpers (missing key + monotonic priority ordering).
	assert pool.gdsf_priority_locked(9999, 0) == none
	assert pool.promote_page_gdsf_locked(9999, 0) == 0.0
	mut prio_pool := new_host_kv_stream_pool(8, 4)
	defer {
		prio_pool.free_all()
	}
	prio_pool.put_page(10, 0, []u8{len: 16, init: u8(0x01)}) or { panic(err) }
	prio_pool.put_page(20, 0, []u8{len: 16, init: u8(0x02)}) or { panic(err) }
	prio_pool.put_page(30, 0, []u8{len: 16, init: u8(0x03)}) or { panic(err) }
	_ = prio_pool.promote_page_gdsf_locked(20, 0)
	_ = prio_pool.promote_page_gdsf_locked(20, 0)
	_ = prio_pool.promote_page_gdsf_locked(30, 0)
	h_cold := prio_pool.gdsf_priority_locked(10, 0) or { panic('missing cold') }
	h_mid := prio_pool.gdsf_priority_locked(30, 0) or { panic('missing mid') }
	h_hot := prio_pool.gdsf_priority_locked(20, 0) or { panic('missing hot') }
	assert h_cold < h_mid && h_mid < h_hot

	ev1, freed1 := pool.evict_for_pressure_with_hook(u64(1024 * 1024), fn (_ u64, _ int) {})
	assert ev1 == 1
	assert freed1 == host_kv_slab_bytes
	assert pool.slabs.len == 1
	assert pool.has_page(1, 0)
	assert !pool.has_page(2, 0)
	kept := pool.get_page(1, 0) or { panic(err) }
	assert kept.len == p_a.len && kept[0] == u8(0x11)

	// Reclaim directly with an occupied slab frees nothing.
	rs0, rb0 := pool.reclaim_empty_slabs()
	assert rs0 == 0 && rb0 == 0

	// Remove remaining page and verify reclaim_empty_slabs returns the 2 MiB slab.
	assert pool.remove_page(1, 0)
	rs1, rb1 := pool.reclaim_empty_slabs()
	assert rs1 == 1 && rb1 == host_kv_slab_bytes
	assert pool.slabs.len == 0
	assert pool.extent_alloc.stats().free_extents == 0

	// Verify HostChatsPool.clear_for_pressure clears all entries and used_bytes.
	mut chats := new_host_chats_pool(4)
	chats.put_chat('c1', []u8{len: 128, init: 1}, []u8{len: 64, init: 2}) or { panic(err) }
	chats.put_chat('c2', []u8{len: 256, init: 3}, []u8{}) or { panic(err) }
	cleared, freed_chat_bytes := chats.clear_for_pressure()
	assert cleared == 2
	assert freed_chat_bytes == u64(448)
	assert chats.len() == 0
	assert chats.used_bytes == 0
	assert chats.evictions == 2
	c_again, b_again := chats.clear_for_pressure()
	assert c_again == 0 && b_again == 0
}

fn test_host_kv_reclaim_empty_slabs_3_slab_remap_may_write_and_hook() {
	// Zero max_host_mb uses canonical effective_max_host_bytes() in both alloc and spill checks.
	mut zero_pool := new_host_kv_stream_pool(4, 0)
	assert zero_pool.effective_max_host_bytes() == host_kv_default_max_bytes
	assert zero_pool.should_spill_to_disk(host_kv_default_max_bytes)

	mut pool := new_host_kv_stream_pool(8, 16)
	defer {
		pool.free_all()
	}
	// Allocate 3 distinct slabs (tails < 256 KiB so each slab holds its exact pages).
	p_live := []u8{len: 1600 * 1024, init: u8(0x33)}
	p_gap := []u8{len: 256 * 1024, init: u8(0x44)}
	p_mid := []u8{len: 1920 * 1024, init: u8(0x55)}
	// Slab 0: p_gap (256 KiB) + p_live (1600 KiB) = 1856 KiB used (192 KiB tail).
	pool.put_page(10, 0, p_gap) or { panic(err) }
	pool.put_page(10, 1, p_live) or { panic(err) }
	// Slab 1: p_mid (1920 KiB) = 1920 KiB used (128 KiB tail; evicted to leave middle empty).
	pool.put_page(20, 0, p_mid) or { panic(err) }
	// Slab 2: p_gap (256 KiB) + p_live (1600 KiB) = 1856 KiB used (192 KiB tail).
	pool.put_page(30, 0, p_gap) or { panic(err) }
	pool.put_page(30, 1, p_live) or { panic(err) }
	assert pool.slabs.len == 3
	assert pool.pages[host_kv_page_key(10, 0)].slab_idx == 0
	assert pool.pages[host_kv_page_key(10, 1)].slab_idx == 0
	assert pool.pages[host_kv_page_key(20, 0)].slab_idx == 1
	assert pool.pages[host_kv_page_key(30, 0)].slab_idx == 2
	assert pool.pages[host_kv_page_key(30, 1)].slab_idx == 2

	assert pool.remove_page(10, 0)
	assert pool.remove_page(30, 0)
	assert pool.remove_page(20, 0)
	// Latch write error BEFORE reclaim; must remain latched after slab compaction!
	pool.extent_alloc.latch_write_error()
	assert !pool.extent_alloc.may_write

	rs, rb := pool.reclaim_empty_slabs()
	assert rs == 1 && rb == host_kv_slab_bytes
	assert pool.slabs.len == 2
	assert !pool.extent_alloc.may_write

	// Surviving pages on original slab 0 and slab 2 (now slab 1) read back identically.
	got0 := pool.get_page(10, 1) or { panic(err) }
	got2 := pool.get_page(30, 1) or { panic(err) }
	assert got0.len == p_live.len && got0[0] == u8(0x33)
	assert got2.len == p_live.len && got2[0] == u8(0x33)
	assert pool.pages[host_kv_page_key(10, 1)].slab_idx == 0
	assert pool.pages[host_kv_page_key(30, 1)].slab_idx == 1

	// Surviving free extents remapped cleanly to slab indices 0 and 1 (middle slab dropped).
	spans := pool.extent_alloc.list_free_extents_by_offset()
	mut found_s0 := false
	mut found_s1 := false
	for sp in spans {
		assert sp.slab_idx == 0 || sp.slab_idx == 1
		if sp.slab_idx == 0 && sp.size == u64(p_gap.len) {
			found_s0 = true
		}
		if sp.slab_idx == 1 && sp.size == u64(p_gap.len) {
			found_s1 = true
		}
	}
	assert found_s0 && found_s1

	// Verify evict_for_pressure_with_hook invokes on_evict for each evicted page.
	mut rec := &PressureHookRec{}
	ev_n, ev_b := pool.evict_for_pressure_with_hook(u64(1024 * 1024), fn [mut rec] (seq_id u64, _ int) {
		rec.seqs << seq_id
	})
	assert ev_n == 1
	assert ev_b == host_kv_slab_bytes
	assert rec.seqs.len == 1
	assert rec.seqs[0] == u64(10) || rec.seqs[0] == u64(30)
	assert !pool.extent_alloc.may_write
}

@[heap]
struct PressureHookRec {
mut:
	seqs []u64
}

fn test_host_kv_11_slab_put_promote_evict_reclaim_cycle_and_clear() {
	mut pool := new_host_kv_stream_pool(16, 32)
	defer {
		pool.free_all()
	}
	// Each 1920 KiB page occupies its own 2 MiB slab (128 KiB tail < 1920 KiB).
	page_sz := 1920 * 1024
	for i in 0 .. 11 {
		data := []u8{len: page_sz, init: u8(0x20 + i)}
		pool.put_page(u64(i + 1), 0, data) or { panic(err) }
	}
	assert pool.slabs.len == 11
	assert pool.pages.len == 11
	assert pool.used_host_bytes == u64(11) * u64(page_sz)

	// Promote odd-indexed slabs (seq 2,4,6,8,10) so GDSF keeps them and evicts even slabs (0,2,4,6,8,10).
	for i in [1, 3, 5, 7, 9] {
		got := pool.get_page_tracked(u64(i + 1), 0) or { panic(err) }
		assert got.len == page_sz && got[0] == u8(0x20 + i)
	}
	mut rec := &PressureHookRec{}
	ev1, rec_b1 := pool.evict_for_pressure_with_hook(u64(6) * u64(page_sz), fn [mut rec] (seq_id u64, _ int) {
		rec.seqs << seq_id
	})
	assert ev1 == 6
	assert rec.seqs == [u64(1), 3, 5, 7, 9, 11]
	assert rec_b1 == u64(6) * host_kv_slab_bytes
	assert pool.slabs.len == 5
	assert pool.pages.len == 5
	assert pool.extent_alloc.stats().free_extents == 0
	assert pool.free_slots.len == 0
	assert pool.used_host_bytes == u64(5) * u64(page_sz)
	for i in [1, 3, 5, 7, 9] {
		got := pool.get_page(u64(i + 1), 0) or { panic(err) }
		assert got.len == page_sz && got[0] == u8(0x20 + i)
		entry := pool.pages[host_kv_page_key(u64(i + 1), 0)]
		assert entry.slab_idx >= 0 && entry.slab_idx < 5
	}

	// Put 6 new slabs back (total 11 slabs), then evict everything via pressure hook.
	for i in 11 .. 17 {
		data := []u8{len: page_sz, init: u8(0x40 + i)}
		pool.put_page(u64(i + 1), 0, data) or { panic(err) }
	}
	assert pool.slabs.len == 11
	ev2, rec_b2 := pool.evict_for_pressure_with_hook(u64(32) * host_kv_slab_bytes, fn (_ u64, _ int) {})
	assert ev2 == 11
	assert rec_b2 == u64(11) * host_kv_slab_bytes
	assert pool.slabs.len == 0
	assert pool.pages.len == 0
	assert pool.free_slots.len == 0
	assert pool.extent_alloc.stats().free_extents == 0
	assert pool.extent_alloc.stats().free_bytes == 0
	assert pool.used_host_bytes == 0

	// Second 11-slab wave using explicit remove_page + reclaim_empty_slabs + free_all clear.
	for i in 0 .. 11 {
		data := []u8{len: page_sz, init: u8(0x60 + i)}
		pool.put_page(u64(100 + i), 0, data) or { panic(err) }
	}
	assert pool.slabs.len == 11
	for i in 0 .. 11 {
		assert pool.remove_page(u64(100 + i), 0)
	}
	assert pool.extent_alloc.stats().free_extents == 11
	rs, rb := pool.reclaim_empty_slabs()
	assert rs == 11 && rb == u64(11) * host_kv_slab_bytes
	pool.free_all()
	assert pool.slabs.len == 0
	assert pool.pages.len == 0
	assert pool.free_slots.len == 0
	st := pool.extent_alloc.stats()
	assert st.free_extents == 0 && st.free_bytes == 0 && st.active_reserves == 0
	assert pool.used_host_bytes == 0
	assert pool.swap_stored_bytes == 0
}

fn test_host_kv_corrupt_extent_bounds_and_retire_latching() {
	page_sz := 1920 * 1024

	// (a) Corrupt free extent bounds on a surviving slab latches may_write=false and drops bad extent.
	mut p_surv := new_host_kv_stream_pool(4, 16)
	defer {
		p_surv.free_all()
	}
	p_surv.put_page(1, 0, []u8{len: page_sz, init: u8(0x11)}) or { panic(err) }
	p_surv.put_page(2, 0, []u8{len: page_sz, init: u8(0x22)}) or { panic(err) }
	assert p_surv.remove_page(2, 0)
	_ = p_surv.extent_alloc.free_extent(0, host_kv_slab_bytes, 64) or { panic(err) }
	assert p_surv.extent_alloc.may_write
	rs1, rb1 := p_surv.reclaim_empty_slabs()
	assert rs1 == 1 && rb1 == host_kv_slab_bytes
	assert !p_surv.extent_alloc.may_write
	assert p_surv.extent_alloc.stats().free_extents == 0

	// (b) Corrupt free extent bounds on a reclaimed slab latches may_write=false.
	mut p_recl := new_host_kv_stream_pool(4, 16)
	defer {
		p_recl.free_all()
	}
	p_recl.put_page(1, 0, []u8{len: page_sz, init: u8(0x33)}) or { panic(err) }
	p_recl.put_page(2, 0, []u8{len: page_sz, init: u8(0x44)}) or { panic(err) }
	assert p_recl.remove_page(2, 0)
	_ = p_recl.extent_alloc.free_extent(1, host_kv_slab_bytes, 64) or { panic(err) }
	assert p_recl.extent_alloc.may_write
	rs2, rb2 := p_recl.reclaim_empty_slabs()
	assert rs2 == 1 && rb2 == host_kv_slab_bytes
	assert !p_recl.extent_alloc.may_write

	// (c) retire_replaced_extent latches on negative length and on overlapping free_extent error.
	mut p_ret := new_host_kv_stream_pool(4, 16)
	defer {
		p_ret.free_all()
	}
	p_ret.put_page(1, 0, []u8{len: 1024, init: u8(0x55)}) or { panic(err) }
	p_ret.retire_replaced_extent(0, 0, -1, false)
	assert !p_ret.extent_alloc.may_write
	assert p_ret.used_host_bytes == 1024
	p_ret.extent_alloc.reset()
	assert p_ret.extent_alloc.may_write
	p_ret.retire_replaced_extent(0, 0, 512, false)
	assert p_ret.extent_alloc.may_write
	p_ret.retire_replaced_extent(0, 256, 512, false)
	assert !p_ret.extent_alloc.may_write

	// (d) remove_page_locked latches on negative stored length, leaves used_host_bytes intact, and clears swap_stored_bytes.
	mut p_rm := new_host_kv_stream_pool(4, 16)
	defer {
		p_rm.free_all()
	}
	p_rm.put_page(1, 0, []u8{len: 256, init: u8(0x66)}) or { panic(err) }
	k1 := host_kv_page_key(1, 0)
	p_rm.pages[k1] = HostPageEntry{
		...p_rm.pages[k1]
		length: -4
	}
	assert p_rm.remove_page(1, 0)
	assert !p_rm.extent_alloc.may_write
	assert p_rm.used_host_bytes == 256
	p_rm.swap_stored_bytes = 128
	p_rm.free_all()
	assert p_rm.swap_stored_bytes == 0
}

@[heap]
struct QuarantineDrainRec {
mut:
	sync_calls        int
	freed             []voidptr
	fail_stream       cuda.Stream
	fail_all          bool
	pool_ref          &HostKvStreamPool = unsafe { nil }
	saw_unlocked_stat bool
	concurrent_enq_ok int
	concurrent_enq_no bool
	did_concurrent    bool
	did_free_all_chk  bool
}

fn test_host_kv_pinned_quarantine_cap_dedup_retry_and_drain() {
	mut pool := new_host_kv_stream_pool(4, 16)
	defer {
		pool.free_all()
	}
	stream_ok := unsafe { cuda.Stream(u64(0xA00)) }
	stream_fail := unsafe { cuda.Stream(u64(0xB00)) }

	// Enqueue up to cap across two streams, reject duplicates, overflow, and nil.
	for i in 0 .. host_kv_max_quarantined_pinned {
		ptr := unsafe { voidptr(u64(0x10000 + i * 16)) }
		st := if i < 32 { stream_ok } else { stream_fail }
		assert pool.enqueue_quarantined_pinned_locked(ptr, 64, st, false)
	}
	assert pool.quarantined_pinned.len == host_kv_max_quarantined_pinned
	assert !pool.enqueue_quarantined_pinned_locked(unsafe { voidptr(u64(0x10000)) }, 64, stream_ok, false)
	assert !pool.enqueue_quarantined_pinned_locked(unsafe { voidptr(u64(0x90000)) }, 64, stream_ok, false)
	assert !pool.enqueue_quarantined_pinned_locked(unsafe { nil }, 64, stream_ok, false)
	assert pool.quarantined_pinned.len == host_kv_max_quarantined_pinned

	// (a) Partial sync failure + per-pass memoization + (b) p.mu unlocked during sync_fn.
	mut rec := &QuarantineDrainRec{
		fail_stream: stream_fail
		pool_ref:    &pool
	}
	freed0 := pool.drain_quarantined_pinned_with_sync(fn [mut rec] (s cuda.Stream) int {
		rec.sync_calls++
		// Calling pool.stats() inside sync_fn proves p.mu is NOT held across sync.
		st := rec.pool_ref.stats()
		if st.stored_pages == 0 {
			rec.saw_unlocked_stat = true
		}
		return if rec.fail_all || s == rec.fail_stream { 1 } else { 0 }
	}, fn [mut rec] (p voidptr) {
		rec.freed << p
	})
	assert rec.sync_calls == 2, 'expected memoized 1 sync per unique stream, got ${rec.sync_calls}'
	assert rec.saw_unlocked_stat
	assert freed0 == 32
	assert rec.freed.len == 32
	assert pool.quarantined_pinned.len == 32
	assert pool.quarantined_in_flight == 0

	// (d) Concurrent enqueue during drain respects quarantined_in_flight cap and never drops still_pending.
	for i in 0 .. 18 {
		ptr := unsafe { voidptr(u64(0x20000 + i * 16)) }
		assert pool.enqueue_quarantined_pinned_locked(ptr, 64, stream_fail, false)
	}
	assert pool.quarantined_pinned.len == 50
	rec.sync_calls = 0
	rec.fail_all = true
	freed_conc := pool.drain_quarantined_pinned_with_sync(fn [mut rec] (_ cuda.Stream) int {
		rec.sync_calls++
		if !rec.did_concurrent {
			rec.did_concurrent = true
			rec.pool_ref.mu.@lock()
			assert rec.pool_ref.quarantined_in_flight == 50
			for j in 0 .. 14 {
				nptr := unsafe { voidptr(u64(0x30000 + j * 16)) }
				if rec.pool_ref.enqueue_quarantined_pinned_locked(nptr, 64, rec.fail_stream, false) {
					rec.concurrent_enq_ok++
				}
			}
			// 65th total (14 queued + 50 in flight + 1) must be rejected while preserving in-flight slots.
			rec.concurrent_enq_no = !rec.pool_ref.enqueue_quarantined_pinned_locked(unsafe { voidptr(u64(0x40000)) },
				64, rec.fail_stream, false)
			rec.pool_ref.mu.unlock()
		}
		return 1
	}, fn [mut rec] (p voidptr) {
		rec.freed << p
	})
	assert freed_conc == 0
	assert rec.sync_calls == 1
	assert rec.concurrent_enq_ok == 14
	assert rec.concurrent_enq_no
	assert pool.quarantined_in_flight == 0
	assert pool.quarantined_pinned.len == host_kv_max_quarantined_pinned

	// (c) free_all() retains in-flight/quarantined entries on persistent failure (never wipes tracking).
	rec.sync_calls = 0
	freed_hold := pool.drain_quarantined_pinned_with_sync(fn [mut rec] (_ cuda.Stream) int {
		rec.sync_calls++
		if !rec.did_free_all_chk {
			rec.did_free_all_chk = true
			rec.pool_ref.free_all()
		}
		return 1
	}, fn [mut rec] (p voidptr) {
		rec.freed << p
	})
	assert freed_hold == 0
	assert pool.quarantined_pinned.len == host_kv_max_quarantined_pinned
	assert pool.quarantined_in_flight == 0

	// Subsequent drain succeeds -> frees all 64 remaining quarantined buffers exactly once.
	rec.fail_all = false
	rec.fail_stream = unsafe { nil }
	rec.sync_calls = 0
	freed1 := pool.drain_quarantined_pinned_with_sync(fn [mut rec] (_ cuda.Stream) int {
		rec.sync_calls++
		return 0
	}, fn [mut rec] (p voidptr) {
		rec.freed << p
	})
	assert rec.sync_calls == 1
	assert freed1 == host_kv_max_quarantined_pinned
	assert rec.freed.len == 32 + host_kv_max_quarantined_pinned
	assert pool.quarantined_pinned.len == 0
	assert pool.quarantined_in_flight == 0
}
