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
