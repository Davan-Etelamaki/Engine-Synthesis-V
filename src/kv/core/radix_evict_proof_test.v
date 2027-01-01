// Scope: GDSF min-heap eviction ordering and leaf-only safety invariants on RadixTree.
// Targets: RadixTree GDSF eviction, dynamic parent promotion, tie-breaking, and epoch fence guards.
// Invariants: children always evict before parents, oldest access breaks ties, and fenced nodes stay pinned.
module core

fn test_proof_gdsf_min_heap_ordering_and_leaf_only_eviction() {
	mut rt := new_radix_tree()
	cfg := GdsfEvictConfig{
		recompute_cost_ns:   100000.0
		ram_reload_cost_ns:  5000.0
		disk_reload_cost_ns: 25000.0
	}

	// Shared parent block [1, 2] with 3 leaf branches:
	// - leaf_ram:  offloaded to RAM (cost 5000) -> lowest H_p, evicted 1st
	// - leaf_disk: persisted to disk (cost 25000) -> 2nd lowest H_p, evicted 2nd
	// - leaf_vram: VRAM-only (cost 100000) -> highest H_p, evicted 3rd
	// Parent [1, 2] is offloaded to RAM (cost 5000), so its H_p is lower than
	// leaf_disk and leaf_vram, yet it MUST NOT be evicted until all 3 children
	// are evicted (leaf-only invariant).
	leaf_ram := rt.insert_prefix_with_state([u32(1), 2, 10, 11], [100, 101], 2, -1, 0)
	leaf_disk := rt.insert_prefix_with_state([u32(1), 2, 20, 21], [100, 102], 2, -1, 0)
	leaf_vram := rt.insert_prefix_with_state([u32(1), 2, 30, 31], [100, 103], 2, -1, 0)
	parent_idx := rt.nodes[leaf_ram].parent
	assert parent_idx > 0
	assert rt.nodes[leaf_disk].parent == parent_idx
	assert rt.nodes[leaf_vram].parent == parent_idx

	assert rt.mark_node_offloaded_ram(parent_idx, 0x1111)
	assert rt.mark_node_offloaded_ram(leaf_ram, 0x2222)
	rt.nodes[leaf_disk].disk_persisted = true

	// Evict all 4 VRAM nodes in a single call to test dynamic parent promotion into heap.
	res := rt.evict_vram_gdsf(4, cfg)
	assert res.victims.len == 4
	assert res.victims[0].node_idx == leaf_ram
	assert res.victims[1].node_idx == leaf_disk
	assert res.victims[2].node_idx == leaf_vram
	assert res.victims[3].node_idx == parent_idx
	assert rt.cached_pages() == 0
	assert res.clock_after >= cfg.recompute_cost_ns
}

fn test_proof_gdsf_min_heap_tie_break_and_fence_guard() {
	mut rt := new_radix_tree()
	cfg := GdsfEvictConfig{}

	// Two independent RAM-offloaded leaves with identical H_p; older last_access wins.
	n1 := rt.insert_prefix_with_state([u32(10), 11], [201], 2, -1, 0)
	n2 := rt.insert_prefix_with_state([u32(20), 21], [202], 2, -1, 0)
	assert rt.mark_node_offloaded_ram(n1, 0xaaa)
	assert rt.mark_node_offloaded_ram(n2, 0xbbb)
	rt.nodes[n1].last_access = 50
	rt.nodes[n2].last_access = 10

	// Fence n2 on epoch 5 so it is skipped until fence retires; n1 evicts first.
	assert rt.set_node_fence_epoch(n2, 5)
	res1 := rt.evict_vram_gdsf(2, cfg)
	assert res1.victims.len == 1
	assert res1.victims[0].node_idx == n1
	assert res1.skipped_fenced == 1

	// Retire fence epoch 5 -> n2 is now evictable.
	_ = rt.advance_fence_epoch(5)
	res2 := rt.evict_vram_gdsf(1, cfg)
	assert res2.victims.len == 1
	assert res2.victims[0].node_idx == n2
	assert res2.skipped_fenced == 0
}

fn test_radix_insert_and_match_prefix_with_keys_u64() {
	mut rt := new_radix_tree()
	// Invalid inputs fail cleanly with (-1, []).
	bad_node, bad_pids := rt.insert_prefix_with_keys_u64_tracked([u32(1)], [u64(1), 2], [1], 2, -1, 0)
	assert bad_node == -1 && bad_pids.len == 0
	assert rt.match_prefix_with_keys_u64([u64(1)], 2).matched_tokens == 0

	toks := [u32(1), 2, 3, 4]
	keys := [u64(0x100000001), u64(0x100000002), u64(0x200000003), u64(0x200000004)]
	leaf, inserted := rt.insert_prefix_with_keys_u64_tracked(toks, keys, [10, 11], 2, 7, 4)
	assert leaf > 0
	assert inserted == [10, 11]

	// Exact full match returns both pages and attached checkpoint/photon state.
	m_full := rt.match_prefix_with_keys_u64(keys, 2)
	assert m_full.matched_tokens == 4
	assert m_full.page_ids == [10, 11]
	assert m_full.gdn_checkpoint_id == 7
	assert m_full.photon_coarse_len == 4

	// Re-inserting the same prefix does not duplicate page IDs.
	leaf2, inserted2 := rt.insert_prefix_with_keys_u64_tracked(toks, keys, [10, 11], 2, -1, 0)
	assert leaf2 == leaf
	assert inserted2.len == 0

	// Diverging second block matches only the first block (2 tokens, page 10).
	keys_div := [keys[0], keys[1], u64(0x999000003), u64(0x999000004)]
	m_part := rt.match_prefix_with_keys_u64(keys_div, 2)
	assert m_part.matched_tokens == 2
	assert m_part.page_ids == [10]
}

fn test_match_prefix_full_tier_only_minus_one_node_index_no_oob() {
	mut pt := new_page_table(8, 2, false, false)
	mut rt := new_radix_tree()
	rt.portfolio_evict_enabled = true
	rt.tier_pt = &pt

	toks := [u32(50), 51]
	ph := chain_page_hash(rt.salt_hash(), hash_token_block_salted(toks, rt.salt_hash()))
	pt.ram_pages[ph] = ArchivedPage{
		phash:     ph
		tier:      .ram
		tok_count: 2
		byte_len:  8
		data:      [u8(1), 2, 3, 4, 5, 6, 7, 8]
	}

	// VRAM has 0 matching nodes; tier extension appends -1 to node_indices.
	// Must not panic indexing rt.nodes[-1].
	res := rt.match_prefix_full(toks, 2)
	assert res.matched_tokens == 2
	assert res.node_indices == [-1]
}

fn test_gdsf_evict_compacted_node_emits_all_pages_and_drop_offloaded_guard() {
	mut rt := new_radix_tree()
	leaf := rt.insert_prefix_with_state([u32(70), 71, 72, 73], [301, 302], 2, -1, 0)
	assert leaf > 0
	assert rt.cached_pages() == 2

	comp := rt.compact_interior_checkpoints()
	assert comp.compacted_nodes == 1
	assert rt.nodes[leaf].compacted_page_ids == [301]

	// drop_offloaded_node must never drop a node with non-empty compacted_page_ids.
	saved_pid := rt.nodes[leaf].page_id
	rt.nodes[leaf].page_id = -1
	rt.drop_offloaded_node(leaf)
	assert rt.nodes[leaf].alive
	assert rt.nodes[leaf].compacted_page_ids == [301]
	rt.nodes[leaf].page_id = saved_pid

	// GDSF eviction must emit both compacted page 301 and leaf page 302,
	// clear compacted_page_ids, and decrement total_pages to 0.
	res := rt.evict_vram_gdsf(1, GdsfEvictConfig{})
	assert res.victims.len == 2
	mut pids := res.victims.map(it.page_id)
	pids.sort()
	assert pids == [301, 302]
	assert rt.nodes[leaf].compacted_page_ids.len == 0
	assert rt.cached_pages() == 0
}

fn test_portfolio_evict_respects_fence_epoch_and_preserves_interior_demand() {
	mut rt := new_radix_tree()
	rt.portfolio_evict_enabled = true

	leaf1 := rt.insert_prefix_with_state([u32(80), 81, 82, 83], [401, 402], 2, -1, 0)
	leaf2 := rt.insert_prefix_with_state([u32(90), 91], [403], 2, -1, 0)
	parent_idx := rt.nodes[leaf1].parent
	assert parent_idx > 0

	// Populate demand_mask on parent_idx, leaf1, and leaf2.
	_ = rt.match_prefix_full([u32(80), 81, 82, 83], 2)
	_ = rt.match_prefix_full([u32(90), 91], 2)
	mut parent_mask_before := u64(0)
	for entry in rt.portfolio.entries {
		if entry.id == parent_idx {
			parent_mask_before = entry.demand_mask
		}
	}
	assert parent_mask_before != 0

	// Make leaf1 look strictly older/cheaper than leaf2, but fence leaf1 on epoch 10.
	rt.nodes[leaf1].last_access = 1
	rt.nodes[leaf2].last_access = 100
	assert rt.set_node_fence_epoch(leaf1, 10)

	ev_pages, _ := rt.evict_lru_with_checkpoints(1)
	assert ev_pages == [403], 'fenced leaf1 must not be evicted; leaf2 must be evicted instead'
	assert rt.nodes[leaf1].alive && rt.nodes[leaf1].page_id == 402

	// Interior parent_idx must still retain its demand_mask history in rt.portfolio.entries,
	// while evicted leaf2 must be removed.
	mut found_parent := false
	mut found_leaf2 := false
	for entry in rt.portfolio.entries {
		if entry.id == parent_idx {
			found_parent = true
			assert entry.demand_mask == parent_mask_before
		}
		if entry.id == leaf2 {
			found_leaf2 = true
		}
	}
	assert found_parent, 'interior node demand_mask history was wiped by portfolio eviction'
	assert !found_leaf2, 'evicted leaf2 should be removed from portfolio entries'
}

fn test_gdsf_evict_clears_ckpt_recycles_leaf_and_refuses_compacted_single_hash_offload() {
	// 1. Direct evict_vram_gdsf must clear gdn_checkpoint_id/photon_coarse_len and
	//    unlink/recycle non-offloaded leaves into free_nodes (zero zombie leaves).
	mut rt := new_radix_tree()
	leaf := rt.insert_prefix_with_state([u32(110), 111], [501], 2, 42, 6)
	assert leaf > 0
	assert rt.nodes[leaf].gdn_checkpoint_id == 42 && rt.nodes[leaf].photon_coarse_len == 6
	res := rt.evict_vram_gdsf(1, GdsfEvictConfig{})
	assert res.victims.len == 1 && res.victims[0].page_id == 501 && res.victims[0].gdn_checkpoint_id == 42
	assert rt.nodes[leaf].gdn_checkpoint_id == -1 && rt.nodes[leaf].photon_coarse_len == 0
	assert !rt.nodes[leaf].alive, 'non-offloaded evicted leaf must be unlinked and recycled, not left as zombie'
	assert leaf in rt.free_nodes
	assert rt.nodes[0].children.len == 0

	// 2. evict_vram_lru_to_offload on a compacted (span_blocks > 1) node must emit all
	//    pages and refuse single-hash offload (offloaded_phash == 0, offloaded_to_ram == false).
	mut rt2 := new_radix_tree()
	cleaf := rt2.insert_prefix_with_state([u32(120), 121, 122, 123], [601, 602], 2, 77, 4)
	comp := rt2.compact_interior_checkpoints()
	assert comp.compacted_nodes == 1 && rt2.nodes[cleaf].size_pages > 1
	victims := rt2.evict_vram_lru_to_offload(1, fn (nidx int, bh u64) u64 {
		return if bh != 0 { bh } else { u64(99) }
	})
	assert victims.len == 2
	mut vpids := victims.map(it.page_id)
	vpids.sort()
	assert vpids == [601, 602]
	assert rt2.nodes[cleaf].gdn_checkpoint_id == -1 && rt2.nodes[cleaf].photon_coarse_len == 0
	assert rt2.nodes[cleaf].offloaded_phash == 0 && !rt2.nodes[cleaf].offloaded_to_ram
	assert !rt2.nodes[cleaf].alive && cleaf in rt2.free_nodes
	assert rt2.nodes[0].children.len == 0
	assert rt2.cached_pages() == 0
}

fn test_evict_compacted_phashes_notified_and_parent_with_child_retained() {
	// (a) Evicting a compacted node with compacted_offloaded_phashes notifies tier_pt.
	mut pt := new_page_table(4, 16, false, false)
	defer {
		pt.close_pools()
	}
	mut notified := []u64{}
	notified_ptr := &notified
	pt.on_evict_offloaded = fn [notified_ptr] (ph u64) {
		unsafe {
			(*notified_ptr) << ph
		}
	}
	mut rt := new_radix_tree()
	rt.tier_pt = &pt
	cleaf := rt.insert_prefix_with_state([u32(200), 201, 202, 203], [801, 802], 2, -1, 0)
	comp := rt.compact_interior_checkpoints()
	assert comp.compacted_nodes == 1 && rt.nodes[cleaf].size_pages > 1
	rt.nodes[cleaf].compacted_offloaded_phashes = [u64(0xabc1), u64(0xabc2)]
	_ = rt.evict_vram_gdsf(1, GdsfEvictConfig{})
	assert rt.nodes[cleaf].compacted_offloaded_phashes.len == 0
	assert u64(0xabc1) in notified && u64(0xabc2) in notified && notified.len == 2

	// (b) A compacted node that still has a child (children.len > 0) must NOT be unlinked.
	mut rt_p := new_radix_tree()
	child := rt_p.insert_prefix_with_state([u32(210), 211, 212, 213, 214, 215], [811, 812, 813], 2, -1, 0)
	parent := rt_p.nodes[child].parent
	assert parent > 0
	assert rt_p.mark_node_offloaded_ram(child, u64(0x999))
	rt_p.nodes[child].page_id = -1
	if rt_p.total_pages > 0 {
		rt_p.total_pages--
	}
	rt_p.on_node_vram_removed(child)
	comp_p := rt_p.compact_interior_checkpoints()
	assert comp_p.compacted_nodes == 1 && rt_p.nodes[parent].size_pages > 1
	assert rt_p.nodes[parent].children.len == 1 && rt_p.nodes[parent].vram_child_count == 0
	vp := rt_p.evict_vram_lru_to_offload(1, fn (nidx int, bh u64) u64 {
		return if bh != 0 { bh } else { u64(77) }
	})
	assert vp.len == 2
	assert rt_p.nodes[parent].compacted_page_ids.len == 0 && rt_p.nodes[parent].page_id == -1
	assert rt_p.nodes[parent].alive && parent !in rt_p.free_nodes
	assert rt_p.nodes[child].alive

	// (c) Multi-block evict_vram_lru_to_offload across two compacted leaves leaves zero zombies.
	mut rt_m := new_radix_tree()
	l1 := rt_m.insert_prefix_with_state([u32(220), 221, 222, 223], [821, 822], 2, -1, 0)
	l2 := rt_m.insert_prefix_with_state([u32(230), 231, 232, 233], [823, 824], 2, -1, 0)
	comp_m := rt_m.compact_interior_checkpoints()
	assert comp_m.compacted_nodes == 2
	vm := rt_m.evict_vram_lru_to_offload(4, fn (nidx int, bh u64) u64 {
		return if bh != 0 { bh } else { u64(88) }
	})
	assert vm.len == 4
	assert !rt_m.nodes[l1].alive && l1 in rt_m.free_nodes
	assert !rt_m.nodes[l2].alive && l2 in rt_m.free_nodes
	assert rt_m.nodes[0].children.len == 0
	assert rt_m.cached_pages() == 0
}

fn test_mode2_dispatch_guard_asymmetric_truth_table_and_fence_epoch() {
	// Case A: mode2=true, tenant_id='' must target parent rt (kills radix_evict.v:727 && -> ||
	// and radix_evict.v:830 > -> >=).
	mut rt_a := new_radix_tree()
	rt_a.tenant_isolation_mode2 = true
	rt_a.tenant_id = ''
	n_a := rt_a.insert_prefix_with_state([u32(1), 2], [701], 2, -1, 0)
	assert n_a > 0
	assert rt_a.set_node_fence_epoch(n_a, 5)
	assert rt_a.nodes[n_a].fence_epoch == 5
	_ = rt_a.advance_fence_epoch(5)
	ev_a, _ := rt_a.evict_portfolio_with_checkpoints(1, u64(0), 2, u64(262144))
	assert ev_a == [701]
	assert rt_a.cached_pages() == 0

	// Case B: mode2=false, tenant_id='tenant_m1' must also target parent rt (kills && -> ||).
	mut rt_b := new_radix_tree()
	rt_b.tenant_isolation_mode2 = false
	rt_b.tenant_id = 'tenant_m1'
	n_b := rt_b.insert_prefix_with_state([u32(3), 4], [702], 2, -1, 0)
	assert n_b > 0
	ev_b, _ := rt_b.evict_portfolio_with_checkpoints(1, u64(0), 2, u64(262144))
	assert ev_b == [702]
	assert rt_b.cached_pages() == 0

	// Missing named tenant in mode2=true still fails closed on both methods.
	mut rt_c := new_radix_tree()
	rt_c.tenant_isolation_mode2 = true
	rt_c.tenant_id = 'missing_tenant'
	assert !rt_c.set_node_fence_epoch(1, 5)
	ev_c, _ := rt_c.evict_portfolio_with_checkpoints(1, u64(0), 2, u64(262144))
	assert ev_c.len == 0
}
