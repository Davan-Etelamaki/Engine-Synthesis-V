// Scope: GDSF min-heap eviction ordering and leaf-only safety invariants on RadixTree.
// Targets: RadixTree GDSF eviction, dynamic parent promotion, tie-breaking, and epoch fence guards.
// Invariants: children always evict before parents, oldest access breaks ties, and fenced nodes stay pinned.
module kv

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
