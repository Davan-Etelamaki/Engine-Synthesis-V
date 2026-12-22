// Proof tests for scheduler/KV/draft lane fixes in src/kv/.
// Covers GDN partial-accept snapshot parity, slab deserialization exact-size check,
// RadixTree 64-bit multimodal hashing, salt isolation, compacted eviction,
// PageTable partial-page rewind hash recomputation, RAM hit/evict sync,
// real phash restore from HostKvStreamPool, and VMM double-free guard.
module kv

fn test_gdn_partial_accept_matches_sequential_oracle() {
	draft := [u32(3), 7, 11, 13, 17]
	kept := 2

	mut oracle := new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	oracle.staged_mode = false
	oracle.advance_tokens(draft[..kept])

	mut staged := new_gdn_slot_state(1, unsafe { nil }, unsafe { nil })
	staged.staged_mode = true
	staged.stage_begin()
	staged.advance_tokens(draft)
	staged.stage_commit(kept)

	assert staged.base_seq_pos == oracle.base_seq_pos
	assert staged.conv_state == oracle.conv_state
	assert staged.ssm_state == oracle.ssm_state
	assert !staged.staged_active
	assert staged.stage_history.len == 0
}

fn test_gdn_slab_deserialize_rejects_size_mismatch() {
	mut mc := new_gdn_milestone_cache(4)
	mc.configure_slabs(2, 64, 32)
	defer {
		mc.free_slabs()
	}
	slab := mc.alloc_slot(1, 16, [i64(42)], 4) or { panic('alloc_slot failed') }
	buf := serialize_gdn_slab(slab)
	assert buf.len == 28 + 8 + 64 + 32

	// Matching buffer deserializes cleanly.
	assert mc.deserialize_slab_buf(2, buf) != none

	// Truncated/mismatched trailing bytes must be rejected.
	mut bad_len := buf.clone()
	bad_len << u8(0xaa)
	assert mc.deserialize_slab_buf(3, bad_len) == none

	// Mismatched gdn_bytes header vs configured slab size must be rejected.
	mut bad_hdr := buf.clone()
	write_u64_le(mut bad_hdr, 12, u64(32))
	assert mc.deserialize_slab_buf(4, bad_hdr[..bad_hdr.len - 32]) == none
}

fn test_radix_salt_isolation_and_compacted_evict() {
	toks := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	mut rt_a := new_radix_tree()
	rt_a.set_cache_salt(u64(0xaaa), 'lora_a', 'nvfp4')
	mut rt_b := new_radix_tree()
	rt_b.set_cache_salt(u64(0xaaa), 'lora_b', 'nvfp4')
	assert rt_a.salt_hash() != rt_b.salt_hash()

	ha := compute_block_chained_hashes_salted(toks, 4, rt_a.salt_hash())
	hb := compute_block_chained_hashes_salted(toks, 4, rt_b.salt_hash())
	assert ha.len == 2 && hb.len == 2
	assert ha[0] != hb[0] && ha[1] != hb[1]

	// Compacted interior node eviction returns ALL compacted page IDs (>= 0).
	mut rt := new_radix_tree()
	_, _ = rt.insert_prefix_with_state_tracked([u32(10), 11, 12, 13, 20, 21, 22, 23],
		[100, 101], 4, -1, 0)
	comp := rt.compact_interior_checkpoints()
	assert comp.compacted_nodes == 1
	assert rt.cached_pages() == 2
	ev, _ := rt.evict_lru_with_checkpoints(1)
	assert ev.len == 2
	assert 100 in ev && 101 in ev
	assert rt.cached_pages() == 0

	// Offloaded node must NOT be compacted into its child.
	mut rt_off := new_radix_tree()
	_, _ = rt_off.insert_prefix_with_state_tracked([u32(1), 2, 3, 4, 5, 6, 7, 8], [10, 11],
		4, -1, 0)
	_ = rt_off.mark_node_offloaded_ram(1, u64(0xfeed))
	comp_off := rt_off.compact_interior_checkpoints()
	assert comp_off.compacted_nodes == 0
}

fn test_pagetable_partial_rewind_hash_and_host_phash_restore() {
	toks := [u32(5), 6, 7, 8, 9, 10]
	mut pt_oracle := new_page_table(8, 4, false, false)
	_ = pt_oracle.append_tokens_kv(1, toks[..3]) or { panic(err) }

	mut pt := new_page_table(8, 4, false, false)
	_ = pt.append_tokens_kv(1, toks) or { panic(err) }
	new_len := pt.rewind(1, 3) or { panic(err) }
	assert new_len == 3
	assert pt.seq_hashes[1] == pt_oracle.seq_hashes[1]
	assert pt.pages[pt.seq_pages[1][0]].phash == pt_oracle.pages[pt_oracle.seq_pages[1][0]].phash

	// Host restore returns real stored phash (0 if unset, never seq_id).
	pt.configure_host_kv(64, 4)
	defer {
		pt.close_pools()
	}
	payload := []u8{len: 16, init: u8(0x42)}
	pt.host_kv_pool.put_page(u64(777), 0, payload) or { panic(err) }
	pid_unset := pt.restore_page_from_host(u64(777), 0, false) or { panic(err) }
	assert pt.pages[pid_unset].phash == u64(0)

	pt.host_kv_pool.set_page_phash(u64(777), 0, u64(0x123456789abcdef0))
	pid_set := pt.restore_page_from_host(u64(777), 0, false) or { panic(err) }
	assert pt.pages[pid_set].phash == u64(0x123456789abcdef0)

	// Guard page_size <= 0 in new_page_table.
	pt_guard := new_page_table(2, 0, false, false)
	assert pt_guard.page_size > 0
}

fn test_pagetable_ram_evict_sync_no_empty_ram_hit() {
	mut pt := new_page_table(8, 16, false, false)
	pt.configure_host_kv(64, 4)
	defer {
		pt.close_pools()
	}
	data := []u8{len: 4096, init: u8(0x7a)}
	pt.store_offloaded_prefix_page(u64(901), data) or { panic(err) }
	assert pt.ram_bytes_used == 4096
	assert pt.ram_pages.len == 1

	// Simulate external eviction from host_kv_pool without updating ram_pages.
	assert pt.host_kv_pool.remove_page(u64(901), 0)
	hits_before := pt.prefix_ram_hits
	mut err_hit := false
	_ = pt.load_offloaded_prefix_page(u64(901)) or {
		err_hit = true
		[]u8{}, false
	}
	assert err_hit
	assert pt.prefix_ram_hits == hits_before
	assert u64(901) !in pt.ram_pages
	assert pt.ram_bytes_used == 0
}

fn test_vmm_fast_free_rejects_double_free() {
	mut pool := new_vmm_atomic_tx_pool(2, 8, 4096, 64 * 1024, 1, 4) or { panic(err) }
	defer {
		pool.close()
	}
	assert pool.prealloc_background_step() == 4
	pid := pool.fast_alloc_page() or { panic(err) }
	_ = pool.fast_free_page(pid) or { panic(err) }
	assert pool.reserved_set[pid]

	// Second free of the same already-reserved page must error and not duplicate.
	len_before := pool.reserved_page_ids.len
	mut dup_err := false
	_ = pool.fast_free_page(pid) or {
		dup_err = true
		false
	}
	assert dup_err
	assert pool.reserved_page_ids.len == len_before
}

fn test_radix_multimodal_uses_full_64bit_key() {
	prompt := [u32(10), 20, 99, 99]
	span_a := RadixImageSpan{
		start_pos:  2
		num_tokens: 2
		grid_t:     1
		grid_h:     1
		grid_w:     1
		img_hash:   u64(0x00000001_00000001)
	}
	span_b := RadixImageSpan{
		start_pos:  2
		num_tokens: 2
		grid_t:     1
		grid_h:     1
		grid_w:     1
		img_hash:   u64(0x00000002_00000002)
	}
	// Construct two image hashes that fold to the exact same 31-bit u32 token under XOR.
	assert hash_image_content_token(span_a.img_hash) == hash_image_content_token(span_b.img_hash)
	assert resolve_span_hash(&span_a) != resolve_span_hash(&span_b)

	mut rt := new_radix_tree()
	_, _ = rt.insert_prefix_multimodal(prompt, [span_a], [42], 4, -1, 0)
	hit_a := rt.match_prefix_multimodal(prompt, [span_a], 4)
	hit_b := rt.match_prefix_multimodal(prompt, [span_b], 4)
	assert hit_a.matched_tokens == 4
	assert hit_b.matched_tokens == 0
}

fn test_gdn_milestone_pin_slot_and_unpin() {
	mut mc := new_gdn_milestone_cache(2)
	mc.configure_slabs(2, 16, 16)
	defer {
		mc.free_slabs()
	}
	slab := mc.alloc_slot(10, 8, [i64(1)], 4) or { panic('alloc_slot failed') }
	assert slab.pin_count == 0
	mc.pin_slot(10)
	mc.pin_slot(10)
	assert slab.pin_count == 2
	// Pinning an unknown checkpoint ID is a safe no-op.
	mc.pin_slot(999)
	assert slab.pin_count == 2
	mc.unpin_slot(10)
	assert slab.pin_count == 1
	mc.unpin_slot(10)
	assert slab.pin_count == 0
	// Extra unpin must not underflow below zero.
	mc.unpin_slot(10)
	assert slab.pin_count == 0
	// get_slot_pinned returns none on missing ID and atomically increments pin_count on hit.
	assert mc.get_slot_pinned(999) == none
	pinned := mc.get_slot_pinned(10) or {
		assert false, 'expected pinned slab for ckpt_id=10'
		return
	}
	assert pinned.id == 10
	assert pinned.pin_count == 1
	mc.unpin_slot(10)
	assert pinned.pin_count == 0
}

fn test_pagetable_is_page_owned_by_active_seq() {
	mut pt := new_page_table(4, 4, false, false)
	assert !pt.is_page_owned_by_active_seq(-1)
	assert !pt.is_page_owned_by_active_seq(99)
	pids := pt.append_tokens_kv(1, [u32(1), 2, 3, 4]) or { panic(err) }
	assert pids.len == 1
	pid := pids[0]
	assert pt.is_page_owned_by_active_seq(pid)
	pt.free_sequence(1)
	assert !pt.is_page_owned_by_active_seq(pid)
}

fn test_gdn_milestone_configure_slabs_transactional() {
	mut mc := new_gdn_milestone_cache(2)
	mc.configure_slabs(2, 64, 32)
	defer {
		mc.free_slabs()
	}
	slab := mc.alloc_slot(7, 4, [i64(42)], 2) or { panic('alloc_slot failed') }
	assert slab.id == 7
	orig_ptr := voidptr(slab.gdn_ptr)
	// Force C.malloc failure with a huge allocation; existing slabs must remain intact.
	mc.configure_slabs(2, u64(0x7ffffffffffff000), 32)
	assert mc.slabs.len == 2
	assert mc.slab_max_slots == 2
	assert mc.slab_gdn_bytes == 64
	assert mc.slab_ple_bytes == 32
	kept := mc.get_slot(7) or {
		assert false, 'existing slab 7 must remain intact after failed configure_slabs'
		return
	}
	assert voidptr(kept.gdn_ptr) == orig_ptr
}

fn test_radix_tree_set_cache_salt_resets_on_change() {
	mut rt := new_radix_tree()
	rt.set_cache_salt(u64(0x1111), 'lora_a', 'nvfp4')
	tokens := [u32(10), 20, 30, 40]
	rt.insert_prefix(tokens, [5], 4)
	rt.img_span_hash_cache[u64(99)] = u64(12345)
	// Re-applying identical salt must be idempotent.
	rt.set_cache_salt(u64(0x1111), 'lora_a', 'nvfp4')
	assert rt.cached_pages() == 1
	m1, _ := rt.match_prefix(tokens, 4)
	assert m1 == 4
	assert u64(99) in rt.img_span_hash_cache
	// Changing salt must clear stale nodes, total_pages, and img_span_hash_cache.
	rt.set_cache_salt(u64(0x2222), 'lora_a', 'nvfp4')
	assert rt.cached_pages() == 0
	assert rt.nodes.len == 1
	assert rt.img_span_hash_cache.len == 0
	m2, _ := rt.match_prefix(tokens, 4)
	assert m2 == 0
}

fn test_radix_tree_salt_isolation_match_prefix_full() {
	tokens := [u32(101), 102, 103, 104, 105, 106, 107, 108]
	mut rt_a := new_radix_tree()
	rt_a.set_cache_salt(u64(0x1001), '', 'nvfp4')
	mut rt_b := new_radix_tree()
	rt_b.set_cache_salt(u64(0x1002), '', 'nvfp4')
	mut rt_c := new_radix_tree()
	rt_c.set_cache_salt(u64(0x1001), '', 'fp16')

	assert rt_a.salt_hash() != 0
	assert rt_a.salt_hash() != rt_b.salt_hash()
	assert rt_a.salt_hash() != rt_c.salt_hash()
	assert rt_b.salt_hash() != rt_c.salt_hash()

	rt_a.insert_prefix(tokens, [11, 12], 4)
	hit_a := rt_a.match_prefix_full(tokens, 4)
	assert hit_a.matched_tokens == 8

	// Simulate cross-model lookup against the exact same populated node table
	// (bypassing set_cache_salt reset) to prove salted lookup keys cannot collide.
	rt_a.model_fp = u64(0x1002)
	miss_fp := rt_a.match_prefix_full(tokens, 4)
	assert miss_fp.matched_tokens == 0

	// Restore model_fp and change kv_codec only: must still miss.
	rt_a.model_fp = u64(0x1001)
	rt_a.kv_codec = 'fp16'
	miss_codec := rt_a.match_prefix_full(tokens, 4)
	assert miss_codec.matched_tokens == 0

	// Restore original identity: original cached prefix must match again.
	rt_a.kv_codec = 'nvfp4'
	hit_again := rt_a.match_prefix_full(tokens, 4)
	assert hit_again.matched_tokens == 8
}

fn test_evict_value_per_byte_updates_radix_accounting_and_checkpoints() {
	mut rt := new_radix_tree()
	leaf_idx := rt.insert_prefix_with_state([u32(1), 2, 3, 4, 5, 6, 7, 8], [20, 21], 4, 77, 0)
	assert leaf_idx > 0
	parent_idx := rt.nodes[leaf_idx].parent
	assert parent_idx > 0
	rt.nodes[leaf_idx].compacted_page_ids = [22]
	rt.total_pages++
	rt.ensure_lru_heap()
	assert rt.nodes[parent_idx].vram_child_count == 1
	assert leaf_idx in rt.lru_heap_pos
	assert parent_idx !in rt.lru_heap_pos

	ev, ckpts := rt.evict_value_per_byte_with_checkpoints(1, PrefixEvictPolicy{
		bytes_per_page:          262144
		spare_user_branch_depth: 0
	}, map[int]bool{})
	assert 21 in ev && 22 in ev
	assert ckpts == [77]
	assert !rt.nodes[leaf_idx].alive
	assert leaf_idx !in rt.lru_heap_pos
	assert rt.nodes[parent_idx].alive
	assert rt.nodes[parent_idx].vram_child_count == 0
	assert parent_idx in rt.lru_heap_pos
	assert rt.cached_pages() == 1
}

fn test_evict_lru_and_drop_offloaded_prune_empty_interior_ancestors() {
	mut rt := new_radix_tree()
	leaf_idx := rt.insert_prefix_with_state([u32(1), 2, 3, 4, 5, 6, 7, 8], [10, 11], 4, -1, 0)
	parent_idx := rt.nodes[leaf_idx].parent
	assert parent_idx > 0 && leaf_idx > 0
	victims := rt.evict_vram_lru_to_offload(1, fn (_ int, _ u64) u64 {
		return u64(0xcafe)
	})
	assert victims.len == 1 && victims[0].node_idx == leaf_idx
	assert rt.nodes[parent_idx].vram_child_count == 0

	// Evicting parent while offloaded child exists keeps parent alive as bridge.
	ev, _ := rt.evict_lru_with_checkpoints(1)
	assert ev == [10]
	assert rt.nodes[parent_idx].alive
	assert rt.nodes[parent_idx].page_id == -1
	assert rt.nodes[parent_idx].offloaded_phash == 0
	assert rt.nodes[parent_idx].children.len == 1

	// Dropping the last offloaded child prunes the orphaned empty interior parent.
	rt.drop_offloaded_node(leaf_idx)
	assert !rt.nodes[leaf_idx].alive
	assert !rt.nodes[parent_idx].alive
	assert rt.nodes[0].children.len == 0
	assert rt.cached_pages() == 0
}

fn test_pagetable_reset_clears_ram_disk_host_pool_and_sys_stash() {
	mut pt := new_page_table(8, 16, false, false)
	pt.configure_host_kv(64, 4)
	defer {
		pt.close_pools()
	}
	ph := u64(0xabc123)
	payload := []u8{len: 64, init: u8(0x5a)}
	pt.store_offloaded_prefix_page(ph, payload) or { panic(err) }
	assert pt.has_offloaded_prefix_page(ph)
	assert pt.ram_pages.len == 1
	assert pt.host_kv_pool.pages.len == 1
	pt.disk_pages[u64(0xdef456)] = ArchivedPage{
		phash:    u64(0xdef456)
		tier:     .disk
		byte_len: 32
	}
	pt.pending_ram_demotions << ph
	pt.host_kv_owners[ph] = HostKvOwnerLoc{
		seq_id:   1
		page_idx: 0
		pid:      0
	}
	pid := pt.alloc_page(false) or { panic(err) }
	_ = pt.stash_pinned_sys('sys', [pid], [u32(1), 2], 16) or { panic(err) }
	pt.user_branch_pages[pid] = true
	assert pt.sys_stash.len == 1
	assert pt.pinned_sys_pages.len == 1

	pt.reset(4)
	assert pt.vram_free_count() == 4
	assert pt.ram_pages.len == 0
	assert pt.ram_bytes_used == 0
	assert pt.ram_lru_len == 0
	assert pt.ram_lru_head == 0
	assert pt.ram_lru_tail == 0
	assert pt.host_kv_pool.pages.len == 0
	assert pt.host_kv_pool.used_host_bytes == 0
	assert pt.host_kv_pool.hot_tracker.resident_count() == 0
	assert !pt.has_offloaded_prefix_page(ph)
	assert pt.disk_pages.len == 0
	assert pt.pending_ram_demotions.len == 0
	assert pt.host_kv_owners.len == 0
	assert pt.sys_stash.len == 0
	assert pt.pinned_sys_pages.len == 0
	assert pt.user_branch_pages.len == 0
}
