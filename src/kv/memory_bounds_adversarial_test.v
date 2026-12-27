// Adversarial multi-thousand-op memory-bound proofs for KV tiers and caches.
// Verifies strict bounds on ram_pages, BranchWriteBehindQueue, TypedKvHistory,
// disk_pages, RadixTree orphaned offloaded nodes, HostChatsPool, SgfOrbitalController,
// and RunDeletionFence under sustained churn and failure injection.
module kv

import os
import storage

fn test_store_offloaded_prefix_page_case_a_zero_ram_budget_never_leaks_heap() {
	// Without DiskTier: max_ram_bytes == 0 must reject cleanly without inserting into ram_pages.
	mut pt_no_disk := new_page_table(8, 16, false, false)
	defer {
		pt_no_disk.close_pools()
	}
	assert pt_no_disk.max_ram_bytes == 0
	payload := []u8{len: 2048, init: u8(0x42)}
	for i in 1 .. 501 {
		mut rejected := false
		pt_no_disk.store_offloaded_prefix_page(u64(i), payload) or { rejected = true }
		assert rejected
	}
	assert pt_no_disk.ram_pages.len == 0
	assert pt_no_disk.ram_bytes_used == 0

	// With DiskTier: max_ram_bytes == 0 spills directly to disk without growing ram_pages.
	tmp_dir := os.join_path(os.temp_dir(), 'es_mem_case_a_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	mut dt := storage.new_disk_tier(tmp_dir, 4)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}
	mut pt_disk := new_page_table(8, 16, false, false)
	pt_disk.attach_disk_tier(&dt)
	defer {
		pt_disk.close_pools()
	}
	for i in 1 .. 64 {
		pt_disk.store_offloaded_prefix_page(u64(i), payload) or { panic(err) }
	}
	assert pt_disk.ram_pages.len == 0
	assert pt_disk.ram_bytes_used == 0
	assert pt_disk.disk_pages.len > 0
	assert pt_disk.disk_pages.len <= dt.stats().total_pages
}

fn test_store_offloaded_prefix_page_case_b_pool_failure_no_vheap_fallback() {
	// Configure a 2 MiB host_kv_pool (1 slab) and attempt to store a 3 MiB page
	// (which exceeds max_host_bytes=2 MiB, forcing host_kv_pool.put_page to fail).
	// Case B must NOT fall back to cloning 3 MiB onto the V heap.
	mut pt := new_page_table(8, 16, false, false)
	pt.configure_host_kv(16, 2)
	pt.max_ram_bytes = 8 * 1024 * 1024
	defer {
		pt.close_pools()
	}
	oversized := []u8{len: 3 * 1024 * 1024, init: u8(0x77)}
	mut failed := false
	pt.store_offloaded_prefix_page(u64(9001), oversized) or { failed = true }
	assert failed
	assert pt.ram_pages.len == 0
	assert pt.ram_bytes_used == 0
}

fn test_store_offloaded_prefix_page_case_c_failed_demote_drops_ram_page() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_mem_case_c_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	mut dt := storage.new_disk_tier(tmp_dir, 4)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}
	mut pt := new_page_table(8, 16, false, false)
	pt.configure_host_kv(64, 4)
	pt.attach_disk_tier(&dt)
	pt.max_ram_bytes = 8192
	defer {
		pt.close_pools()
	}
	p1 := []u8{len: 4096, init: u8(0x11)}
	p2 := []u8{len: 4096, init: u8(0x22)}
	p3 := []u8{len: 4096, init: u8(0x33)}
	pt.store_offloaded_prefix_page(101, p1) or { panic(err) }
	pt.store_offloaded_prefix_page(202, p2) or { panic(err) }
	// Sabotage backing of oldest page 101 so demote_ram_to_disk(101) fails.
	assert pt.host_kv_pool.remove_page(101, 0)
	// Storing 303 exceeds 8192 B budget -> must DROP 101 instead of retaining & leaking.
	pt.store_offloaded_prefix_page(303, p3) or { panic(err) }
	assert 101 !in pt.ram_pages
	assert 202 in pt.ram_pages
	assert 303 in pt.ram_pages
	assert pt.ram_bytes_used <= pt.max_ram_bytes
}

fn test_branch_write_behind_queue_strict_caps_and_fence_pruning() {
	mut prov := new_page_provenance_table()
	mut q := new_branch_write_behind_queue()
	payload := []u8{len: 1024, init: u8(0x5a)}
	for i in 1 .. 2501 {
		st := prov.issue_stamp(i % 16)
		_ = q.enqueue(u64(i), u64(i), st, payload)
		if i % 3 == 0 {
			q.cancel_fence(u64(i))
		}
		assert q.pending.len <= branch_wb_max_pending_entries
		assert q.pending_bytes <= branch_wb_max_pending_bytes
		assert q.cancelled_fence.len <= branch_wb_max_cancelled_fences
	}
	assert q.dropped_count > 0
	// Flood cancel_fence beyond 1024 entries and verify strict cap.
	for i in 10000 .. 13000 {
		q.cancel_fence(u64(i))
		assert q.cancelled_fence.len <= branch_wb_max_cancelled_fences
	}
	_ = q.drain_valid(&prov)
	assert q.pending.len == 0
	assert q.pending_bytes == 0
	assert q.cancelled_fence.len == 0
}

fn test_free_sequence_cleans_typed_history_across_2000_cycles() {
	mut pt := new_page_table(16, 4, false, false)
	defer {
		pt.close_pools()
	}
	for seq_id in 1 .. 2001 {
		pid := pt.alloc_page(false) or { panic(err) }
		pt.attach_prefix_pages(seq_id, [pid], 4) or { panic(err) }
		assert u64(seq_id) in pt.typed_history.entries
		pt.free_sequence(seq_id)
		pt.free_page(pid)
	}
	assert pt.typed_history.entries.len == 0
	assert pt.typed_history.counts.len == 0
	assert pt.vram_free_count() == 16
}

fn test_disk_pages_pruned_on_disk_tier_eviction_and_radix_orphans_reclaimed() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_mem_disk_prune_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	// Small 1 MiB DiskTier so 32 KiB pages trigger frequent DiskTier LRU evictions.
	mut dt := storage.new_disk_tier(tmp_dir, 1)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}
	mut pt := new_page_table(8, 16, false, false)
	pt.attach_disk_tier(&dt)
	defer {
		pt.close_pools()
	}
	mut rt := new_radix_tree()
	rt.tier_pt = &pt
	mut rt_ptr := &rt
	mut cb_hits := [0]
	pt.on_evict_offloaded = fn [mut rt_ptr, mut cb_hits] (phash u64) {
		cb_hits[0]++
		_ = rt_ptr.drop_offloaded_by_phash(phash)
	}
	blk := []u8{len: 32 * 1024, init: u8(0xab)}
	for i in 1 .. 120 {
		ph := u64(i)
		pt.store_offloaded_prefix_page(ph, blk) or { panic(err) }
		toks := [u32(i * 10 + 1), u32(i * 10 + 2), u32(i * 10 + 3), u32(i * 10 + 4)]
		nidx := rt.insert_prefix_with_state(toks, [i % 8], 4, -1, 0)
		rt.nodes[nidx].page_id = -1
		if rt.total_pages > 0 {
			rt.total_pages--
		}
		assert rt.mark_node_offloaded_ram(nidx, ph)
		assert pt.disk_pages.len <= dt.stats().total_pages
	}
	assert dt.stats().evictions > 0
	assert cb_hits[0] > 0
	assert pt.disk_pages.len <= dt.stats().total_pages
	assert pt.disk_pages.len < 60
	pruned := rt.prune_orphaned_offloaded_nodes(16)
	mut alive_off := 0
	for i := 1; i < rt.nodes.len; i++ {
		if rt.nodes[i].alive && rt.nodes[i].page_id < 0
			&& (rt.nodes[i].offloaded_to_ram || rt.nodes[i].offloaded_phash != 0) {
			alive_off++
		}
	}
	assert alive_off <= 16
	assert pruned >= 0
}

fn test_host_chats_pool_zero_budget_enforces_default_cap() {
	mut pool := new_host_chats_pool(0)
	assert pool.max_bytes == 0
	// Oversized single chat (> 256 MiB default cap) must be rejected even when max_bytes == 0.
	// Use a 1 MiB chunk loop to verify bounded eviction without allocating >256 MiB at once.
	chunk := []u8{len: 1024 * 1024, init: u8(0x3c)}
	for i in 0 .. 270 {
		pool.put_chat('chat_${i}', chunk, []u8{}) or { panic(err) }
		assert pool.used_bytes <= host_chats_default_max_bytes
	}
	assert pool.evictions >= 14
	assert pool.used_bytes <= host_chats_default_max_bytes
}

fn test_sgf_orbital_and_run_deletion_fence_strict_bounds() {
	mut fence := new_run_deletion_fence()
	for i in 0 .. 6000 {
		fence.fence_run('run_${i}', i64(i + 1))
		assert fence.fenced_runs.len <= run_deletion_fence_max_entries
	}
	assert fence.fenced_runs.len == run_deletion_fence_max_entries
	assert fence.is_fenced('run_5999')
	assert !fence.is_fenced('run_0')

	tmp_dir := os.join_path(os.temp_dir(), 'es_mem_sgf_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	mut store := storage.new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut ctrl := new_sgf_orbital_controller(SgfConfig{ surprisal_threshold: 0.0 }, store)
	for i in 0 .. 4500 {
		ent := 'ent_${i}'
		ctrl.prune_entity_latest_if_full(ent)
		ctrl.entity_order << ent
		ctrl.entity_latest[ent] = 'k_${i}'
		tok := 'tok_${i}'
		ctrl.prune_doc_freq_if_full(tok)
		ctrl.doc_freq[tok] = 1
		assert ctrl.entity_latest.len <= sgf_orbital_max_entity_entries
		assert ctrl.doc_freq.len <= sgf_orbital_max_doc_freq_entries
	}
	assert ctrl.entity_latest.len <= sgf_orbital_max_entity_entries
	assert ctrl.doc_freq.len <= sgf_orbital_max_doc_freq_entries
}
