// Scope: Edge-case unit and regression tests for KV slot allocation, page-key injectivity, prefix ring buffering, radix eviction, LRU demotion, and lexical scoring.
// Targets: GdnStateManager, host_kv_page_key, DoubleBufferedPrefixRing, RadixTree, BraidKvManager, SgfOrbitalController.
// Invariants: ascending slot reuse, injective page keys, 64 concurrent ring slots without clobbering, pinned ref_count blocks eviction, LRU safety valve demotes tail only, stopword exclusion.
// Bounds: exact slot/checksum equality, zero collisions over dense pairs, exact ref_count/eviction counts.
// Roofline: host-only CPU KV state-machine tests; sub-second wall-clock runtime.
module core

import kv.alloc
import kv.codecs
import kv.gdn
import os
import storage

fn test_gdn_state_manager_ascending_alloc_and_resize_loop_pass_pool() {
	mut gm := gdn.new_gdn_state_manager(4, 16, true)
	s0 := gm.alloc_slot() or { panic(err) }
	s1 := gm.alloc_slot() or { panic(err) }
	s2 := gm.alloc_slot() or { panic(err) }
	assert s0 == 0 && s1 == 1 && s2 == 2
	gm.free_slot(1) or { panic(err) }
	s_re := gm.alloc_slot() or { panic(err) }
	assert s_re == 1

	gm.enable_loop_pass_pool(2, 64, 4) or { panic(err) }
	_ = gm.loop_pass_pool.touch_pass(0, 1, 12, 0xabcdef) or { panic(err) }
	gm.resize_loop_pass_pool(8) or { panic(err) }
	assert gm.loop_pass_pool.max_slots == 8
	kept := gm.loop_pass_pool.get_pass(0, 1) or { panic(err) }
	assert kept.checksum == 0xabcdef
	assert kept.qsa_tokens == 12
}

fn test_host_kv_page_key_injective_no_1_0_collision() {
	k_1_0 := alloc.host_kv_page_key(1, 0)
	assert k_1_0 != u64(1)
	mut seen := map[u64]string{}
	for seq in u64(0) .. u64(16) {
		for pi in 0 .. 16 {
			k := alloc.host_kv_page_key(seq, pi)
			tag := '${seq}:${pi}'
			assert k !in seen, 'collision between ${seen[k]} and ${tag} on key=${k}'
			seen[k] = tag
		}
	}
}

fn test_prefix_ring_64_slots_no_early_overwrite() {
	mut ring := new_double_buffered_prefix_ring(4096)
	assert ring.ring_cap == 64
	mut sids := []int{cap: 64}
	mut dhis := []u64{cap: 64}
	mut dlos := []u64{cap: 64}
	for i in 0 .. 64 {
		kv_l := [[u8(i), u8(i + 1)]]
		ssm_l := [[u8(i ^ 0x55)]]
		sid, dhi, dlo := ring.pack_all_layers([u32(i), u32(i + 100)], u64(i), kv_l, ssm_l) or {
			panic(err)
		}
		sids << sid
		dhis << dhi
		dlos << dlo
	}
	for i in 0 .. 64 {
		kv_out, ssm_out := ring.unpack_all_layers(sids[i], dhis[i], dlos[i]) or { panic(err) }
		assert kv_out.len == 1 && kv_out[0][0] == u8(i)
		assert ssm_out.len == 1 && ssm_out[0][0] == u8(i ^ 0x55)
	}
}

fn test_b9_prefix_ring_in_flight_full_and_descriptor_bounds() {
	mut ring := new_prefix_ring_with_slots(u64(0xffffffff), 2)
	assert ring.slot_cap_bytes == u64(0x7fffffff)
	s0, h0, l0 := ring.pack_all_layers([u32(1)], 1, [[u8(11)]], [[u8(22)]]) or { panic(err) }
	s1, h1, l1 := ring.pack_all_layers([u32(2)], 2, [[u8(33)]], [[u8(44)]]) or { panic(err) }
	assert s0 != s1

	// Third pack while both slots are in_flight must fail closed instead of clobbering slot 0.
	mut full_err := false
	_, _, _ = ring.pack_all_layers([u32(3)], 3, [[u8(55)]], [[u8(66)]]) or {
		full_err = err.msg().contains('in_flight')
		-1, u64(0), u64(0)
	}
	assert full_err
	// Live slot 0 remains untouched and unpacks cleanly.
	kv0, ssm0 := ring.unpack_all_layers(s0, h0, l0) or { panic(err) }
	assert kv0 == [[u8(11)]] && ssm0 == [[u8(22)]]

	// After freeing slot 0, packing succeeds into slot 0 without touching in_flight slot 1.
	s2, h2, l2 := ring.pack_all_layers([u32(4)], 4, [[u8(77)]], [[u8(88)]]) or { panic(err) }
	assert s2 == s0
	kv1, ssm1 := ring.unpack_all_layers(s1, h1, l1) or { panic(err) }
	assert kv1 == [[u8(33)]] && ssm1 == [[u8(44)]]

	// Corrupt u64-overflow descriptor bounds must be rejected before int cast.
	ring.slots[s2].descriptors = [
		AllLayerScatterDesc{
			layer_idx:      0
			offset_in_ring: ~u64(0) - 2
			length:         4
			is_ssm:         false
		},
	]
	mut bounds_err := false
	_, _ = ring.unpack_all_layers(s2, h2, l2) or {
		bounds_err = err.msg().contains('corrupt ring descriptor bounds')
		[][]u8{}, [][]u8{}
	}
	assert bounds_err
}

fn test_radix_prune_pass2_respects_ref_count_and_evicts_ckpt() {
	mut rt := new_radix_tree()
	mut evicted_ckpts := []int{}
	evicted_ptr := &evicted_ckpts
	rt.on_evict_gdn_ckpt = fn [evicted_ptr] (cid int) {
		unsafe {
			(*evicted_ptr) << cid
		}
	}
	// Insert 3 distinct offloaded leaves; pin the oldest (ref_count = 1).
	n1 := rt.insert_prefix_with_state([u32(1), 2, 3, 4], [10], 4, 11, 0)
	rt.nodes[n1].page_id = -1
	rt.nodes[n1].offloaded_to_ram = true
	rt.nodes[n1].offloaded_phash = 101
	rt.nodes[n1].last_access = 1
	rt.nodes[n1].ref_count = 1
	rt.nodes[n1].gdn_checkpoint_id = 11

	n2 := rt.insert_prefix_with_state([u32(5), 6, 7, 8], [11], 4, 22, 0)
	rt.nodes[n2].page_id = -1
	rt.nodes[n2].offloaded_to_ram = true
	rt.nodes[n2].offloaded_phash = 102
	rt.nodes[n2].last_access = 2
	rt.nodes[n2].ref_count = 0
	rt.nodes[n2].gdn_checkpoint_id = 22

	n3 := rt.insert_prefix_with_state([u32(9), 10, 11, 12], [12], 4, 33, 0)
	rt.nodes[n3].page_id = -1
	rt.nodes[n3].offloaded_to_ram = true
	rt.nodes[n3].offloaded_phash = 103
	rt.nodes[n3].last_access = 3
	rt.nodes[n3].ref_count = 0
	rt.nodes[n3].gdn_checkpoint_id = 33

	pruned := rt.prune_orphaned_offloaded_nodes(1)
	assert pruned == 1
	assert rt.nodes[n1].alive, 'pinned offloaded node must survive Pass 2 prune'
	assert 22 in evicted_ckpts, 'unpinned evicted node checkpoint must notify on_evict_gdn_ckpt'
}

fn test_braid_lru_safety_valve_demotes_tail_without_unregister() {
	mc := default_braid_compute_model('ada_sm89')
	ml := braid_bw_from_probe(3500.0, 80.0, 131072.0)
	mut mgr := new_braid_kv_manager(mc, ml)
	_ = mgr.register_request('r1', 1024, 16, ['tool'], 0.5)
	before_hbm := mgr.requests['r1'].layout.hbm_blocks
	before_dram := mgr.requests['r1'].layout.dram_blocks
	assert before_hbm > 0
	evicted := mgr.check_lru_safety_valve(98, 100)
	assert evicted == ['r1']
	assert 'r1' in mgr.requests, 'request with HBM blocks must be demoted, not unregistered'
	assert mgr.requests['r1'].layout.hbm_blocks < before_hbm
	assert mgr.requests['r1'].layout.dram_blocks > before_dram
}

fn test_sgf_idf_lexical_score_ignores_stopwords() {
	mut df := map[string]int{}
	df['the'] = 100
	df['and'] = 100
	df['kernel'] = 1
	score_stop_only := codecs.idf_lexical_score(['the', 'and'], 'the and kernel', df, 100)
	score_with_content := codecs.idf_lexical_score(['the', 'kernel'], 'kernel', df, 100)
	assert score_stop_only == 0.0
	assert score_with_content == 1.0
}

fn test_host_kv_pool_eviction_spills_to_disk_tier() {
	tmp_dir := os.join_path(os.temp_dir(), 'p3_kv_disk_spill_test_${os.getpid()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 64)
	defer {
		dt.close_all()
	}
	mut pt := new_page_table(4, 16, true, true)
	pt.attach_disk_tier(&dt)
	pt.max_ram_bytes = 256
	base_pool := alloc.new_host_kv_stream_pool(2, 0)
	pt.host_kv_pool = alloc.HostKvStreamPool{
		...base_pool
		max_host_bytes: 128
	}
	defer {
		pt.host_kv_pool.free_all()
	}
	payload_a := []u8{len: 64, init: u8(0xaa)}
	payload_b := []u8{len: 64, init: u8(0xbb)}
	pt.store_offloaded_prefix_page(501, payload_a) or { panic(err) }
	pt.store_offloaded_prefix_page(502, payload_b) or { panic(err) }
	// Third page forces eviction of an existing host_kv_pool page -> must spill to DiskTier.
	payload_c := []u8{len: 64, init: u8(0xcc)}
	pt.store_offloaded_prefix_page(503, payload_c) or { panic(err) }
	assert pt.demotions_to_disk >= 1
}

fn test_new_prefix_ring_with_slots_clamps_and_allocates() {
	r_min := new_prefix_ring_with_slots(0, 1)
	assert r_min.ring_cap == 2
	assert r_min.slots.len == 2
	assert r_min.slot_cap_bytes == prefix_ring_slot_bytes

	r_custom := new_prefix_ring_with_slots(2048, 8)
	assert r_custom.ring_cap == 8
	assert r_custom.slots.len == 8
	assert r_custom.slot_cap_bytes == 2048
	assert r_custom.slots[7].slot_id == 7
}

fn test_pagetable_disk_page_helpers() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_pt_disk_cov_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer { os.rmdir_all(tmp_dir) or {} }
	mut dt := storage.new_disk_tier(tmp_dir, 64)
	defer { dt.close_all() }
	mut pt := new_page_table(4, 16, true, true)
	pt.attach_disk_tier(&dt)
	assert !pt.has_disk_page(u64(0x1234))
	pt.put_disk_page(u64(0x1234), [u8(1), 2, 3, 4]) or { panic(err) }
	assert pt.has_disk_page(u64(0x1234))
	_ = pt.put_disk_page_background(u64(0x5678), [u8(5), 6, 7, 8]) or { panic(err) }
}

fn test_prefix_ring_release_slot_and_unpack_zeroes_buffer() {
	mut ring := new_prefix_ring_with_slots(4096, 2)
	// Out-of-bounds release_slot calls must be safe no-ops.
	ring.release_slot(-1)
	ring.release_slot(99)

	sid0, dhi0, dlo0 := ring.pack_all_layers([u32(10), 20], 7, [[u8(1), 2, 3, 4]], [[
		u8(9),
		8,
	]]) or {
		panic(err)
	}
	assert ring.slots[sid0].buf.len == 6
	assert ring.slots[sid0].in_flight
	kv0, ssm0 := ring.unpack_all_layers(sid0, dhi0, dlo0) or { panic(err) }
	assert kv0 == [[u8(1), 2, 3, 4]] && ssm0 == [[u8(9), 8]]
	assert ring.slots[sid0].buf.len == 0
	assert ring.slots[sid0].descriptors.len == 0
	assert ring.slots[sid0].used_bytes == 0
	assert ring.slots[sid0].digest_hi == 0
	assert ring.slots[sid0].digest_lo == 0
	assert !ring.slots[sid0].in_flight

	// Direct release_slot on a packed slot zeroes all retained fields without unpack.
	sid1, _, _ := ring.pack_all_layers([u32(30), 40], 8, [[u8(5), 6, 7]], [[u8(4)]]) or {
		panic(err)
	}
	assert ring.slots[sid1].buf.len == 4
	ring.release_slot(sid1)
	assert ring.slots[sid1].buf.len == 0
	assert ring.slots[sid1].descriptors.len == 0
	assert ring.slots[sid1].used_bytes == 0
	assert ring.slots[sid1].digest_hi == 0
	assert ring.slots[sid1].digest_lo == 0
	assert !ring.slots[sid1].in_flight
}

fn test_response_cache_enforces_max_bytes_overwrite_and_lru() {
	mut rc := new_response_cache(64)
	params := GreedyResponseParams{
		temperature:   0.0
		max_tokens:    16
		model_fp_hash: 0x42
	}
	// Each entry: (524288 + 524288) * 4 = 4 MiB token bytes + 4 B finish_reason.
	tok_count := 524288
	out_big := []u32{len: tok_count, init: u32(index + 1)}
	entry_bytes := u64(tok_count) * 4 + u64(tok_count) * 4 + u64('stop'.len)

	for i in 0 .. 10 {
		mut p := []u32{len: tok_count, init: u32(i + 1)}
		assert rc.put(p, &params, out_big, 'stop')
		assert rc.total_bytes <= response_cache_max_bytes
		assert rc.entries.len < rc.capacity
		if i == 0 {
			assert rc.total_bytes == entry_bytes
		}
	}
	assert rc.entries.len == 7
	// Confirm oldest entries were evicted while newest survives.
	assert rc.get([]u32{len: tok_count, init: u32(1)}, &params) == none
	assert rc.get([]u32{len: tok_count, init: u32(10)}, &params) != none

	// Touch entry 4 via get() so LRU keeps it alive when entry 11 forces eviction.
	p4 := []u32{len: tok_count, init: u32(4)}
	assert rc.get(p4, &params) != none
	p11 := []u32{len: tok_count, init: u32(11)}
	assert rc.put(p11, &params, out_big, 'stop')
	assert rc.total_bytes <= response_cache_max_bytes
	assert rc.get(p4, &params) != none, 'LRU-touched entry 4 must survive byte-cap eviction'
	assert rc.get([]u32{len: tok_count, init: u32(5)}, &params) == none

	// Overwrite existing entry with smaller payload updates total_bytes exactly.
	before_overwrite := rc.total_bytes
	small_out := [u32(7), 8]
	assert rc.put(p11, &params, small_out, 'stop')
	new_p11_bytes := u64(tok_count) * 4 + u64(small_out.len) * 4 + u64('stop'.len)
	assert rc.total_bytes == before_overwrite - entry_bytes + new_p11_bytes

	// Single entry exceeding response_cache_max_bytes fails closed without evicting live entries.
	entries_before := rc.entries.len
	bytes_before := rc.total_bytes
	huge_prompt := []u32{len: int(response_cache_max_bytes / 4) + 1, init: u32(9)}
	assert !rc.put(huge_prompt, &params, []u32{}, 'stop')
	assert rc.entries.len == entries_before
	assert rc.total_bytes == bytes_before

	// Direct external clear of entries/order reconciles total_bytes on next put().
	rc.entries.clear()
	rc.order.clear()
	assert rc.put([u32(1), 2, 3], &params, [u32(4)], 'stop')
	assert rc.total_bytes == u64(3) * 4 + u64(1) * 4 + u64('stop'.len)
}

fn test_radix_non_portfolio_evictions_clean_portfolio_entries() {
	// 1. Non-portfolio LRU eviction removes freed leaf and empty interior ancestors.
	mut rt := new_radix_tree()
	rt.portfolio_evict_enabled = false
	leaf := rt.insert_prefix_with_state([u32(1), 2, 3, 4], [10, 11], 2, -1, 0)
	parent := rt.nodes[leaf].parent
	assert parent > 0
	_ = rt.match_prefix_full([u32(1), 2, 3, 4], 2)
	assert rt.portfolio.entries.len >= 2
	ev, _ := rt.evict_lru_with_checkpoints(2)
	assert ev.len == 2
	assert rt.portfolio.entries.len == 0

	// 2. Direct GDSF eviction cleans portfolio entries for recycled leaf.
	mut rt2 := new_radix_tree()
	l2 := rt2.insert_prefix_with_state([u32(5), 6], [20], 2, -1, 0)
	assert l2 > 0
	_ = rt2.match_prefix_full([u32(5), 6], 2)
	assert rt2.portfolio.entries.len == 1
	_ = rt2.evict_vram_gdsf(1, GdsfEvictConfig{})
	assert rt2.portfolio.entries.len == 0

	// 3. drop_offloaded_node cleans portfolio entry for dropped offloaded leaf.
	mut rt3 := new_radix_tree()
	l3 := rt3.insert_prefix_with_state([u32(7), 8], [30], 2, -1, 0)
	_ = rt3.match_prefix_full([u32(7), 8], 2)
	rt3.nodes[l3].page_id = -1
	rt3.nodes[l3].offloaded_to_ram = true
	rt3.nodes[l3].offloaded_phash = 0x333
	rt3.drop_offloaded_node(l3)
	assert rt3.portfolio.entries.len == 0

	// 4. compact_interior_checkpoints removes portfolio entry for compacted interior node.
	mut rt4 := new_radix_tree()
	l4 := rt4.insert_prefix_with_state([u32(9), 10, 11, 12], [40, 41], 2, -1, 0)
	p4 := rt4.nodes[l4].parent
	_ = rt4.match_prefix_full([u32(9), 10, 11, 12], 2)
	comp := rt4.compact_interior_checkpoints()
	assert comp.compacted_nodes == 1
	for entry in rt4.portfolio.entries {
		assert entry.id != p4, 'compacted dead interior node remained in portfolio.entries'
	}
}

fn test_lru_heap_upsert_rejects_root_and_duo_retention_mask_len_check() {
	// Root node (idx == 0) must never enter lru_heap even if page_id >= 0.
	mut rt := new_radix_tree()
	rt.nodes[0].page_id = 99
	rt.lru_heap_upsert(0)
	rt.lru_heap_upsert(-1)
	assert rt.lru_heap.len == 0
	assert 0 !in rt.lru_heap_pos

	// duo_retention_fraction_with_mask enforces exact mask length match.
	mut pt := new_page_table(4, 16, false, false)
	frac := pt.duo_retention_fraction_with_mask(0, 4, [u8(0), 1, 0, 1]) or {
		panic('expected valid mask fraction: ${err}')
	}
	assert frac == 0.5
	mut len_err := ''
	_ = pt.duo_retention_fraction_with_mask(0, 4, [u8(0), 1]) or {
		len_err = err.msg()
		0.0
	}
	assert len_err.contains('mask len 2 != 4')
}

fn test_response_cache_clear_resets_bytes_and_tick() {
	mut rc := new_response_cache(16)
	params := GreedyResponseParams{
		temperature:   0.0
		max_tokens:    8
		model_fp_hash: 0x99
	}
	assert rc.put([u32(1), 2, 3], &params, [u32(4), 5], 'stop')
	assert rc.put([u32(6), 7], &params, [u32(8)], 'stop')
	assert rc.entries.len == 2
	assert rc.order.len == 2
	assert rc.total_bytes > 0
	assert rc.tick == 2
	evicted := rc.clear()
	assert evicted == 2
	assert rc.entries.len == 0
	assert rc.order.len == 0
	assert rc.total_bytes == 0
	assert rc.tick == 0
	assert rc.get([u32(1), 2, 3], &params) == none
	assert rc.put([u32(1), 2, 3], &params, [u32(4)], 'stop')
	assert rc.tick == 1
	assert rc.total_bytes == u64(3) * 4 + u64(1) * 4 + u64('stop'.len)
}

fn test_deferred_done_copy_queue_caps_and_drain() {
	mut q := alloc.new_deferred_done_copy_queue()
	q.max_pending_entries = 2
	q.max_pending_bytes = 64
	hyg := alloc.DecodeHygieneInput{
		decoded_tokens:  4
		min_keep_tokens: 1
		finish_reason:   'stop'
	}
	assert q.enqueue_post_done_copy(alloc.PostDecodeSnapshot{
		chat_id:         'c1'
		gdn_state_bytes: []u8{len: 20, init: u8(1)}
		hygiene:         hyg
	}).keep
	assert q.enqueue_post_done_copy(alloc.PostDecodeSnapshot{
		chat_id:         'c2'
		gdn_state_bytes: []u8{len: 20, init: u8(2)}
		hygiene:         hyg
	}).keep
	assert q.pending.len == 2
	assert q.pending_bytes == 44
	// Third entry exceeds both entry cap and byte cap -> drops oldest ('c1').
	v3 := q.enqueue_post_done_copy(alloc.PostDecodeSnapshot{
		chat_id:         'c3'
		gdn_state_bytes: []u8{len: 20, init: u8(3)}
		hygiene:         hyg
	})
	assert v3.keep && v3.reason == 'hygiene_passed_evicted_1'
	assert q.pending.len == 2
	assert q.pending[0].chat_id == 'c2'
	assert q.pending[1].chat_id == 'c3'
	assert q.dropped_count == 1
	assert q.dropped_cap_evictions == 1
	assert q.dropped_oversized == 0
	assert q.last_drop_delta == 1
	assert q.pending_bytes == 44
	// Oversized single snapshot is rejected fail-closed without dropping live items.
	ov := q.enqueue_post_done_copy(alloc.PostDecodeSnapshot{
		chat_id:         'big'
		gdn_state_bytes: []u8{len: 80, init: u8(9)}
		hygiene:         hyg
	})
	assert !ov.keep && ov.reason == 'exceeds_pending_bytes_cap'
	assert q.dropped_oversized == 1 && q.dropped_cap_evictions == 1
	assert q.pending.len == 2
	// Simulate externally drifted pending_bytes; enqueue reconciles exact live byte sum.
	q.pending_bytes = 999999
	v4 := q.enqueue_post_done_copy(alloc.PostDecodeSnapshot{
		chat_id:         'c4'
		gdn_state_bytes: []u8{len: 20, init: u8(4)}
		hygiene:         hyg
	})
	assert v4.keep && q.pending_bytes == 44
	drained := q.drain_pending()
	assert drained.len == 2
	assert q.pending.len == 0
	assert q.pending_bytes == 0
}

fn test_idle_compact_continuation_caps_and_ttl() {
	mut icc := codecs.new_idle_compact_continuation()
	icc.max_entries = 2
	icc.max_bytes = 24
	icc.ttl_ns = 1_000_000_000
	icc.prepare_idle_summary('s1', 100, 'abcdef', 2)
	icc.prepare_idle_summary('s2', 200, 'ghijkl', 2)
	assert icc.summaries.len == 2
	assert icc.total_bytes == 16
	// Third entry evicts oldest ('s1').
	icc.prepare_idle_summary('s3', 300, 'mnopqr', 2)
	assert icc.summaries.len == 2
	assert !icc.has_prepared('s1')
	assert icc.has_prepared('s2') && icc.has_prepared('s3')
	assert icc.total_bytes == 16
	// Oversized summary is rejected without disturbing live entries.
	icc.prepare_idle_summary('s4', 400, '012345678901234567890123456789', 8)
	assert !icc.has_prepared('s4')
	assert icc.summaries.len == 2
	// Byte cap forces eviction of oldest ('s2') while retaining 's3' (8 B) + 's5' (16 B) == 24 B.
	icc.max_entries = 8
	icc.prepare_idle_summary('s5', 500, '01234567890123', 4)
	assert icc.total_bytes == 24 && icc.total_bytes <= icc.max_bytes
	assert !icc.has_prepared('s2')
	assert icc.has_prepared('s3') && icc.has_prepared('s5')
	// TTL expiry sweeps stale entry before has_prepared/consume, leaving 's3'.
	icc.summaries['s5'] = codecs.PreparedCompactSummary{
		...icc.summaries['s5']
		prepared_at_ns: 1
	}
	assert !icc.has_prepared('s5')
	assert icc.consume_for_continuation('s5') == none
	assert icc.total_bytes == 8
	assert icc.invalidate_all() == 1
	assert icc.total_bytes == 0
}

fn test_gdn_evict_slot_if_unpinned_respects_holder_pins() {
	mut mc := gdn.new_gdn_milestone_cache(4)
	mc.configure_slabs(2, 64, 32)
	defer {
		mc.free_slabs()
	}
	assert mc.alloc_slot(10, 8, []i64{}, 0) != none
	assert mc.alloc_slot(20, 8, []i64{}, 0) != none
	mc.pin_slot(10)
	// Another holder holds pin_count=1: !caller_holds_pin must refuse eviction.
	assert !mc.evict_slot_if_unpinned(10, false)
	assert mc.contains(10)
	// Second holder pins slot 10 (pin_count=2): caller_holds_pin=true must still refuse.
	mc.pin_slot(10)
	assert !mc.evict_slot_if_unpinned(10, true)
	assert mc.contains(10)
	// Dropping one pin leaves only the caller's pin (pin_count=1): eviction succeeds.
	mc.unpin_slot(10)
	assert mc.evict_slot_if_unpinned(10, true)
	assert !mc.contains(10)
	// Unpinned slot 20 evicts when caller_holds_pin=false.
	assert mc.evict_slot_if_unpinned(20, false)
	assert !mc.contains(20)
	// drain_evicted_ckpts copies and clears queued evicted checkpoint IDs.
	mc.last_evicted_ckpts << 55
	mc.last_evicted_ckpts << 77
	drained_ckpts := mc.drain_evicted_ckpts()
	assert drained_ckpts == [55, 77]
	assert mc.last_evicted_ckpts.len == 0
	assert mc.drain_evicted_ckpts().len == 0
	// free_slabs clears any queued evicted checkpoint IDs so stale IDs never linger across reconfig.
	mc.last_evicted_ckpts << 99
	mc.free_slabs()
	assert mc.drain_evicted_ckpts().len == 0
}

fn test_prune_stale_disk_pages_spares_ram_resident_entries() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_prune_disk_ram_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer { os.rmdir_all(tmp_dir) or {} }
	mut dt := storage.new_disk_tier(tmp_dir, 64)
	defer { dt.close_all() }
	mut pt := new_page_table(4, 16, true, true)
	pt.attach_disk_tier(&dt)
	mut notified := []u64{}
	notified_ptr := &notified
	pt.on_evict_offloaded = fn [notified_ptr] (phash u64) {
		unsafe {
			(*notified_ptr) << phash
		}
	}
	dt.put_page(u64(1001), []u8{len: 16, init: u8(0x42)}) or { panic(err) }
	pt.ram_pages[u64(1001)] = ArchivedPage{ phash: u64(1001), tier: .ram, byte_len: 16, last_access: 1 }
	pt.disk_pages[u64(1001)] = ArchivedPage{ phash: u64(1001), tier: .disk, byte_len: 16, last_access: 1 }
	pt.disk_pages[u64(1002)] = ArchivedPage{ phash: u64(1002), tier: .disk, byte_len: 16, last_access: 2 }
	// Stale disk-only key 1002 is pruned immediately so disk_pages <= live_disk always holds.
	assert pt.prune_stale_disk_pages() == 1
	assert u64(1001) !in notified, 'RAM-resident key must not fire on_evict_offloaded'
	assert u64(1002) in notified, 'disk-only key pruned from disk_pages must fire on_evict_offloaded'
	assert u64(1002) !in pt.disk_pages && u64(1001) in pt.disk_pages
	// Seed past pagetable_max_disk_pages_meta so stale + excess pruning runs.
	for i := 0; i < pagetable_max_disk_pages_meta; i++ {
		k := u64(2000 + i)
		pt.disk_pages[k] = ArchivedPage{ phash: k, tier: .disk, byte_len: 16, last_access: u64(10 + i) }
	}
	pruned := pt.prune_stale_disk_pages()
	assert pruned == pagetable_max_disk_pages_meta
	assert u64(1001) !in notified, 'RAM-resident key must not fire on_evict_offloaded'
	assert u64(1001) in pt.ram_pages && dt.has_page(u64(1001)), 'RAM-resident disk backing must not be deleted by metadata trim'
	// Now test excess cap branch with live disk-backed pages (RAM-resident 1001 oldest, disk-only 5000.. oldest unresident).
	notified = []u64{}
	pt.disk_pages[u64(1001)] = ArchivedPage{ phash: u64(1001), tier: .disk, byte_len: 16, last_access: 1 }
	for i := 0; i < pagetable_max_disk_pages_meta + 2; i++ {
		k := u64(5000 + i)
		dt.put_page(k, []u8{len: 8, init: u8(i & 0xff)}) or { panic(err) }
		pt.disk_pages[k] = ArchivedPage{ phash: k, tier: .disk, byte_len: 8, last_access: u64(2 + i) }
	}
	pruned_excess := pt.prune_stale_disk_pages()
	assert pruned_excess == 3
	assert u64(1001) !in notified && dt.has_page(u64(1001)) && u64(1001) in pt.disk_pages
	assert u64(5000) in notified && !dt.has_page(u64(5000)) && u64(5000) !in pt.disk_pages
}

fn test_radix_remove_portfolio_entry() {
	mut rt := new_radix_tree()
	rt.portfolio.entries << codecs.PortfolioEntry{
		id:            11
		prefix_tokens: 4
		kv_bytes:      1024
	}
	rt.portfolio.entries << codecs.PortfolioEntry{
		id:            22
		prefix_tokens: 8
		kv_bytes:      2048
	}
	rt.remove_portfolio_entry(11)
	assert rt.portfolio.entries.len == 1 && rt.portfolio.entries[0].id == 22
	rt.remove_portfolio_entry(999)
	assert rt.portfolio.entries.len == 1 && rt.portfolio.entries[0].id == 22
}

fn test_drop_offloaded_by_phash_spares_live_vram_page_zero() {
	mut rt := new_radix_tree()
	leaf := rt.insert_prefix_with_state([u32(101), 102, 103, 104], [0], 4, -1, 0)
	assert leaf > 0
	assert rt.nodes[leaf].page_id == 0
	rt.nodes[leaf].offloaded_to_ram = true
	rt.nodes[leaf].offloaded_phash = u64(0x7777)
	assert rt.drop_offloaded_by_phash(u64(0x7777)) == 0
	assert rt.nodes[leaf].alive
	assert rt.nodes[leaf].page_id == 0
	assert rt.nodes[leaf].offloaded_to_ram
	assert rt.nodes[leaf].offloaded_phash == u64(0x7777)
}
