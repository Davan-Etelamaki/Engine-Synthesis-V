// Adversarial multi-thousand-op memory-bound proofs for KV tiers and caches.
// Verifies strict bounds on ram_pages, BranchWriteBehindQueue, TypedKvHistory,
// disk_pages, RadixTree orphaned offloaded nodes, HostChatsPool, SgfOrbitalController,
// and RunDeletionFence under sustained churn and failure injection.
module core

import cuda
import kv.alloc
import kv.codecs
import os
import storage
import strconv
import sys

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
	mut pool := alloc.new_host_chats_pool(0)
	assert pool.max_bytes == 0
	// Oversized single chat (> 256 MiB default cap) must be rejected even when max_bytes == 0.
	// Use a 1 MiB chunk loop to verify bounded eviction without allocating >256 MiB at once.
	chunk := []u8{len: 1024 * 1024, init: u8(0x3c)}
	for i in 0 .. 270 {
		pool.put_chat('chat_${i}', chunk, []u8{}) or { panic(err) }
		assert pool.used_bytes <= alloc.host_chats_default_max_bytes
	}
	assert pool.evictions >= 14
	assert pool.used_bytes <= alloc.host_chats_default_max_bytes
}

fn test_sgf_orbital_and_run_deletion_fence_strict_bounds() {
	mut fence := codecs.new_run_deletion_fence()
	for i in 0 .. 6000 {
		fence.fence_run('run_${i}', i64(i + 1))
		assert fence.fenced_runs.len <= codecs.run_deletion_fence_max_entries
	}
	assert fence.fenced_runs.len == codecs.run_deletion_fence_max_entries
	assert fence.is_fenced('run_5999')
	assert fence.overflow_epochs == u64(6000 - codecs.run_deletion_fence_max_entries)

	// Re-fencing moves run_0 to the tail of fence_order so overflow evicts run_1 instead.
	mut rf := codecs.new_run_deletion_fence()
	for i in 0 .. codecs.run_deletion_fence_max_entries {
		rf.fence_run('r_${i}', i64(i + 1))
	}
	assert rf.overflow_epochs == 0
	assert rf.fenced_runs.len == codecs.run_deletion_fence_max_entries
	rf.fence_run('r_0', 999999)
	assert rf.overflow_epochs == 0
	assert rf.fence_count == u64(codecs.run_deletion_fence_max_entries)
	assert rf.fenced_runs['r_0'] == 999999
	rf.fence_run('r_overflow', 1000000)
	assert rf.overflow_epochs == 1
	assert rf.fenced_runs.len == codecs.run_deletion_fence_max_entries
	assert rf.is_fenced('r_0')
	assert rf.is_fenced('r_overflow')
	assert !rf.is_fenced('r_1')

	// EphemeralRunCache >4096 deletions rotate master key in-place and prevent resurrection.
	mut cache := codecs.new_ephemeral_run_cache(1024 * 1024, 60)
	defer {
		cache.close()
	}
	secret := 'epoch-rotation-secret-32-bytes!!'.bytes()
	t0 := i64(1_000_000_000_000)
	assert cache.put_at('live-before', secret, 'tenant-r', 'live-payload'.bytes(), 60, false, t0) or {
		panic(err)
	}
	assert cache.put_at('run_4096', secret, 'tenant-r', 'trigger-payload'.bytes(), 60, false, t0) or {
		panic(err)
	}
	orig_master_ptr := cache.master_mmap
	mut orig_master_bytes := []u8{len: cache.master_len}
	unsafe {
		p := &u8(orig_master_ptr)
		for i in 0 .. cache.master_len {
			orig_master_bytes[i] = p[i]
		}
	}
	for i in 0 .. codecs.run_deletion_fence_max_entries {
		_ = cache.fence_delete_run_at('run_${i}', t0 + i64(i + 1))
	}
	assert cache.epoch == 0
	assert cache.fence.overflow_epochs == 0
	assert cache.stats().fenced_runs == codecs.run_deletion_fence_max_entries
	got_live := cache.get_at('live-before', secret, 'tenant-r', t0 + 5000) or {
		panic('expected live-before to survive before overflow: ${err}')
	}
	assert got_live == 'live-payload'.bytes()
	// 4097th deletion triggers epoch rotation, in-place key rotation, and full pre-epoch purge.
	assert cache.fence_delete_run_at('run_4096', t0 + 10_000)
	assert cache.epoch == 1
	assert cache.fence.overflow_epochs == 1
	assert cache.master_mmap == orig_master_ptr
	mut new_master_bytes := []u8{len: cache.master_len}
	unsafe {
		p := &u8(cache.master_mmap)
		for i in 0 .. cache.master_len {
			new_master_bytes[i] = p[i]
		}
	}
	assert new_master_bytes != orig_master_bytes
	assert cache.stats().entries == 0
	assert cache.stats().used_bytes == 0
	assert cache.stats().fenced_runs == 1
	assert cache.is_run_fenced('run_4096')
	if _ := cache.get_at('live-before', secret, 'tenant-r', t0 + 10_001) {
		assert false, 'pre-epoch live entry must be invalidated on epoch rotation'
	}
	if _ := cache.get_at('run_0', secret, 'tenant-r', t0 + 10_001) {
		assert false, 'pre-overflow deleted run must never resurrect'
	}
	// Closed cache fails closed without mutating epoch or fence.
	cache.close()
	assert !cache.fence_delete_run_at('after-close', t0 + 20_000)
	assert !cache.is_run_fenced('after-close')
	assert cache.epoch == 1

	tmp_dir := os.join_path(os.temp_dir(), 'es_mem_sgf_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	mut store := storage.new_native_memory_store(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut ctrl := codecs.new_sgf_orbital_controller(codecs.SgfConfig{ surprisal_threshold: 0.0 }, store)
	for i in 0 .. 4500 {
		ent := 'ent_${i}'
		ctrl.prune_entity_latest_if_full(ent)
		ctrl.entity_order << ent
		ctrl.entity_latest[ent] = 'k_${i}'
		tok := 'tok_${i}'
		ctrl.prune_doc_freq_if_full(tok)
		ctrl.doc_freq[tok] = 1
		assert ctrl.entity_latest.len <= codecs.sgf_orbital_max_entity_entries
		assert ctrl.doc_freq.len <= codecs.sgf_orbital_max_doc_freq_entries
	}
	assert ctrl.entity_latest.len <= codecs.sgf_orbital_max_entity_entries
	assert ctrl.doc_freq.len <= codecs.sgf_orbital_max_doc_freq_entries
}

fn test_page_provenance_table_evicts_stale_before_live_and_fifo() {
	mut prov := new_page_provenance_table()
	// Populate up to cap with page 0 invalidated (stale), pages 1..131071 live.
	mut st_stale := prov.issue_stamp(0)
	prov.invalidate_page(0)
	mut st_live_first := PageStamp{}
	mut st_live_last := PageStamp{}
	for pid in 1 .. 131072 {
		st := prov.issue_stamp(pid)
		if pid == 1 {
			st_live_first = st
		}
		if pid == 131071 {
			st_live_last = st
		}
	}
	assert prov.stamps.len == 131072
	// Issuing one more stamp must evict the stale entry (page 0), preserving live stamps.
	_ = prov.issue_stamp(200000)
	assert prov.stamps.len == 131072
	assert 0 !in prov.stamps
	assert !prov.verify_stamp(st_stale)
	assert prov.verify_stamp(st_live_first)
	assert prov.verify_stamp(st_live_last)
	// With zero stale entries left, next cap eviction drops oldest live (page 1), keeping newest.
	_ = prov.issue_stamp(200001)
	assert prov.stamps.len == 131072
	assert 1 !in prov.stamps
	assert !prov.verify_stamp(st_live_first)
	assert prov.verify_stamp(st_live_last)
	// Direct evict_one_for_cap call drops next oldest live entry deterministically.
	prev_len := prov.stamps.len
	prov.evict_one_for_cap()
	assert prov.stamps.len == prev_len - 1
	assert 2 !in prov.stamps
	assert prov.verify_stamp(st_live_last)
}

fn test_ephemeral_run_cache_rejects_zero_max_bytes() {
	mut cache := codecs.new_ephemeral_run_cache(0, 60)
	defer {
		cache.close()
	}
	assert cache.master_mmap == unsafe { nil }, 'max_bytes == 0 must skip master mmap allocation'
	mut got_err := false
	_ := cache.put_at('run-zero', 'sec'.bytes(), 't1', 'payload'.bytes(), 60, false, 1000) or {
		got_err = true
		false
	}
	assert got_err, 'expected put_at with max_bytes == 0 to fail closed'
}

fn ephemeral_smaps_vmflags_for_addr(addr voidptr) string {
	smaps := os.read_file('/proc/self/smaps') or { return '' }
	target := u64(addr)
	mut matched := false
	for line in smaps.split_into_lines() {
		if !line.starts_with('VmFlags:') && line.contains('-') && line.contains(' ') {
			range := line.all_before(' ')
			parts := range.split('-')
			if parts.len == 2 {
				lo := strconv.parse_uint(parts[0], 16, 64) or { continue }
				hi := strconv.parse_uint(parts[1], 16, 64) or { continue }
				matched = target >= lo && target < hi
			} else {
				matched = false
			}
			continue
		}
		if matched && line.starts_with('VmFlags:') {
			return line
		}
	}
	return ''
}

fn test_ephemeral_run_cache_mmap_safe_with_boehm_gc_unmap() {
	mut cache := codecs.new_ephemeral_run_cache(4 * 1024 * 1024, 60)
	defer {
		cache.close()
	}
	assert cache.master_mmap != unsafe { nil }, 'expected non-GC mmap backing for master key'
	assert cache.server_master.len == 0, 'master key must not stay on GC heap when mmap succeeds'
	secret := 'gc-unmap-regression-secret-01234'.bytes()
	small_pt := 'ephemeral-small-secret-payload'.bytes()
	big_pt := []u8{len: 16384, init: u8(((index * 73) ^ (index >> 4) ^ 0x5a) & 0xff)}
	t0 := i64(5_000_000_000)
	assert cache.put_at('gc-small', secret, 'tenant-gc', small_pt, 120, false, t0) or {
		panic('put_at small failed: ${err}')
	}
	assert cache.put_at('gc-big', secret, 'tenant-gc', big_pt, 120, false, t0) or {
		panic('put_at big failed: ${err}')
	}
	e_small := cache.entries['gc-small'] or { panic('missing gc-small') }
	e_big := cache.entries['gc-big'] or { panic('missing gc-big') }
	assert e_small.ct_mmap != unsafe { nil } && e_small.ciphertext.len == 0
	assert e_big.ct_mmap != unsafe { nil } && e_big.ciphertext.len == 0
	vm_flags := ephemeral_smaps_vmflags_for_addr(e_small.ct_mmap)
	if vm_flags.len > 0 {
		if cache.madvise_errors == 0 {
			assert vm_flags.contains(' dd'), 'expected MADV_DONTDUMP flag (dd) in smaps: ${vm_flags}'
		}
		if e_small.mlocked {
			assert vm_flags.contains(' lo'), 'expected mlock flag (lo) in smaps: ${vm_flags}'
		}
	}

	// Allocate and drop multiple MiB of GC buffers and force host GC unmap (trigger_host_gc_unmap())
	// while mlocked/MADV_DONTDUMP entries are live; must never trip EINVAL/SIGABRT.
	$if gcboehm ? {
		for round in 0 .. 4 {
			mut churn := []u8{len: 2 * 1024 * 1024, init: u8((index + round * 17) & 0xff)}
			assert churn[0] == u8((round * 17) & 0xff)
			churn = []u8{}
			rss := sys.trigger_host_gc_unmap()
			assert rss > 0
		}
	}
	got_small := cache.get_at('gc-small', secret, 'tenant-gc', t0 + 1_000_000) or {
		panic('get_at small after GC unmap failed: ${err}')
	}
	got_big := cache.get_at('gc-big', secret, 'tenant-gc', t0 + 1_000_000) or {
		panic('get_at big after GC unmap failed: ${err}')
	}
	assert got_small == small_pt
	assert got_big == big_pt

	cleared := cache.clear_all()
	assert cleared == 2
	assert cache.stats().entries == 0
	assert cache.stats().used_bytes == 0

	// Max 32-bit ttl_sec near max_i64 now_ns must saturate instead of wrapping negative.
	assert cache.put_at('gc-ttl-sat', secret, 'tenant-gc', small_pt, 0x7fffffff, false,
		codecs.ephemeral_max_i64 - 1_000) or { panic('ttl saturation put_at failed: ${err}') }
	e_sat := cache.entries['gc-ttl-sat'] or { panic('missing gc-ttl-sat') }
	assert e_sat.expires_at_ns == codecs.ephemeral_max_i64
	assert cache.clear_all() == 1
	$if gcboehm ? {
		for round in 0 .. 4 {
			mut churn := []u8{len: 2 * 1024 * 1024, init: u8((index + round * 29) & 0xff)}
			assert churn[0] == u8((round * 29) & 0xff)
			churn = []u8{}
			assert sys.trigger_host_gc_unmap() > 0
		}
	}

	// Double-close must be idempotent with zero munlock/munmap errors.
	cache.close()
	cache.close()
	assert cache.master_mmap == unsafe { nil }
	assert cache.master_len == 0
	assert cache.server_master.len == 0
	assert cache.entries.len == 0
	assert cache.used_bytes == 0
	assert cache.munlock_errors == 0
	assert cache.munmap_errors == 0
	$if gcboehm ? {
		assert sys.trigger_host_gc_unmap() > 0
	}

	mut post_close_put_err := false
	_ := cache.put_at('gc-after-close', secret, 'tenant-gc', small_pt, 60, false, t0 + 2_000_000) or {
		post_close_put_err = true
		false
	}
	assert post_close_put_err, 'put_at after close() must fail closed'
	mut post_close_get_err := false
	_ := cache.get_at('gc-after-close', secret, 'tenant-gc', t0 + 2_000_000) or {
		post_close_get_err = true
		[]u8{}
	}
	assert post_close_get_err, 'get_at after close() must fail closed'
}

fn test_b10_ephemeral_run_cache_transactional_replace_preserves_live() {
	mut cache := codecs.new_ephemeral_run_cache(256, 60)
	defer {
		cache.close()
	}
	secret := 'tx-secret'.bytes()
	t0 := i64(5_000_000)
	pt_a := 'entry-a-payload'.bytes()
	pt_b := 'entry-b-sibling'.bytes()
	assert cache.put_at('run-a', secret, 't', pt_a, 60, false, t0) or { panic(err) }
	assert cache.put_at('run-b', secret, 't', pt_b, 60, false, t0 + 1) or { panic(err) }
	erasures_before := cache.crypto_erasures
	used_before := cache.used_bytes

	// Oversized replacement must leave both run-a and run-b intact.
	mut over_err := false
	_ := cache.put_at('run-a', secret, 't', []u8{len: 300, init: u8(0x42)}, 60, false, t0 + 2) or {
		over_err = true
		false
	}
	assert over_err
	assert cache.crypto_erasures == erasures_before
	assert cache.used_bytes == used_before
	assert (cache.get_at('run-a', secret, 't', t0 + 3) or { panic(err) }) == pt_a
	assert (cache.get_at('run-b', secret, 't', t0 + 3) or { panic(err) }) == pt_b

	// Valid replacement succeeds cleanly and updates plaintext.
	pt_a2 := 'entry-a-updated'.bytes()
	assert cache.put_at('run-a', secret, 't', pt_a2, 60, false, t0 + 4) or { panic(err) }
	assert (cache.get_at('run-a', secret, 't', t0 + 5) or { panic(err) }) == pt_a2
	assert (cache.get_at('run-b', secret, 't', t0 + 5) or { panic(err) }) == pt_b
}

fn test_b11_page_provenance_reissue_cookie_safety_and_compaction() {
	mut prov := new_page_provenance_table()
	st0_old := prov.issue_stamp(0)
	st1 := prov.issue_stamp(1)
	st2 := prov.issue_stamp(2)
	prov.invalidate_page(0)
	// Evict stale page 0 via Pass 1.
	prov.evict_one_for_cap()
	assert 0 !in prov.stamps
	assert !prov.verify_stamp(st0_old)
	// Re-issue page 0: its brand-new cookie must NOT be evicted by the old stale queue entry.
	st0_new := prov.issue_stamp(0)
	assert prov.verify_stamp(st0_new)
	prov.evict_one_for_cap()
	assert 1 !in prov.stamps, 'FIFO eviction must drop oldest live page 1, not re-issued page 0'
	assert !prov.verify_stamp(st1)
	assert prov.verify_stamp(st0_new)
	assert prov.verify_stamp(st2)

	// Repeated invalidate+reissue cycles keep order queue compacted and bounded.
	for i in 0 .. 2000 {
		_ = prov.issue_stamp(5)
		if i % 2 == 0 {
			prov.invalidate_page(5)
		}
	}
	assert prov.order.len <= (prov.stamps.len + prov.stale_count) * 2 + 1024
}

fn test_h269_eviction_before_store_and_oversized_preserves_live_entries() {
	// 1. store_offloaded_prefix_page (pool-backed) must evict strictly before storing
	//    the incoming entry in either host_kv_pool or ram_pages, never exceeding budget.
	mut pt := new_page_table(8, 16, false, false)
	pt.configure_host_kv(64, 2)
	pt.max_ram_bytes = 8192
	defer {
		pt.close_pools()
	}
	mut events := []string{}
	mut pt_ref := &pt
	mut ev_ptr := &events
	pt.on_evict_offloaded = fn [mut pt_ref, mut ev_ptr] (phash u64) {
		unsafe {
			assert u64(303) !in pt_ref.ram_pages, 'incoming phash 303 entered ram_pages before eviction hook'
			assert !pt_ref.host_kv_pool.has_page(u64(303), 0), 'incoming phash 303 entered host_kv_pool before eviction hook'
			assert pt_ref.ram_bytes_used <= pt_ref.max_ram_bytes
			(*ev_ptr) << 'evict:${phash}'
		}
	}
	p1 := []u8{len: 4096, init: u8(0x11)}
	p2 := []u8{len: 4096, init: u8(0x22)}
	p3 := []u8{len: 4096, init: u8(0x33)}
	pt.store_offloaded_prefix_page(101, p1) or { panic(err) }
	pt.store_offloaded_prefix_page(202, p2) or { panic(err) }
	// Overwriting an existing phash at exact budget must not evict its live sibling.
	pt.store_offloaded_prefix_page(202, p2) or { panic(err) }
	assert events.len == 0
	assert 101 in pt.ram_pages && 202 in pt.ram_pages
	assert pt.ram_bytes_used == 8192
	// Storing 303 must evict 101 strictly BEFORE inserting 303.
	pt.store_offloaded_prefix_page(303, p3) or { panic(err) }
	assert events == ['evict:101']
	assert 101 !in pt.ram_pages && 202 in pt.ram_pages && 303 in pt.ram_pages
	assert pt.ram_bytes_used == 8192

	// 2. Oversized page (max_host_bytes < len <= max_ram_bytes) and slab-rounded
	//    2.5 MiB inside 3 MiB max_host_bytes must fail closed WITHOUT evicting live entries.
	pt.max_ram_bytes = 8 * 1024 * 1024
	events.clear()
	oversized := []u8{len: 3 * 1024 * 1024, init: u8(0x77)}
	mut failed_big := false
	pt.store_offloaded_prefix_page(u64(9002), oversized) or { failed_big = true }
	assert failed_big
	assert events.len == 0
	assert 202 in pt.ram_pages && 303 in pt.ram_pages
	assert pt.host_kv_pool.has_page(202, 0) && pt.host_kv_pool.has_page(303, 0)
	assert pt.ram_bytes_used == 8192

	mut pt_slab := new_page_table(4, 16, false, false)
	pt_slab.configure_host_kv(64, 3)
	pt_slab.max_ram_bytes = 8 * 1024 * 1024
	defer {
		pt_slab.close_pools()
	}
	mut ev_slab := []string{}
	mut ev_slab_ptr := &ev_slab
	pt_slab.on_evict_offloaded = fn [mut ev_slab_ptr] (phash u64) {
		unsafe {
			(*ev_slab_ptr) << 'evict:${phash}'
		}
	}
	pt_slab.store_offloaded_prefix_page(u64(401), p1) or { panic(err) }
	half_over := []u8{len: 2560 * 1024, init: u8(0x55)}
	assert !pt_slab.host_kv_pool.can_ever_fit(u64(half_over.len))
	mut failed_slab := false
	pt_slab.store_offloaded_prefix_page(u64(402), half_over) or { failed_slab = true }
	assert failed_slab
	assert ev_slab.len == 0
	assert 401 in pt_slab.ram_pages && pt_slab.host_kv_pool.has_page(401, 0)

	// 3. demote_to_ram under ram_tier_limit_pages = 1 fires on_evict_offloaded strictly
	//    before storing the incoming page.
	mut pt2 := new_page_table(4, 16, false, false)
	pt2.configure_host_kv(64, 4)
	pt2.ram_tier_limit_pages = 1
	pt2.max_ram_bytes = 8192
	defer {
		pt2.close_pools()
	}
	mut ev2 := []string{}
	mut pt2_ref := &pt2
	mut ev2_ptr := &ev2
	pt2.on_evict_offloaded = fn [mut pt2_ref, mut ev2_ptr] (phash u64) {
		unsafe {
			assert u64(222) !in pt2_ref.ram_pages, 'incoming phash 222 entered ram_pages before eviction hook'
			assert !pt2_ref.host_kv_pool.has_page(u64(222), 0), 'incoming phash 222 entered host_kv_pool before eviction hook'
			assert pt2_ref.ram_bytes_used <= pt2_ref.max_ram_bytes
			(*ev2_ptr) << 'evict:${phash}'
		}
	}
	pid0 := pt2.alloc_page(false) or { panic(err) }
	pt2.pages[pid0].phash = 111
	pt2.pages[pid0].data = []u8{len: 4096, init: u8(0xaa)}
	pt2.demote_to_ram(pid0) or { panic(err) }
	pid1 := pt2.alloc_page(false) or { panic(err) }
	pt2.pages[pid1].phash = 222
	pt2.pages[pid1].data = []u8{len: 4096, init: u8(0xbb)}
	pt2.demote_to_ram(pid1) or { panic(err) }
	assert ev2 == ['evict:111']
	assert 111 !in pt2.ram_pages && 222 in pt2.ram_pages
	assert pt2.ram_pages.len == 1 && pt2.ram_bytes_used == 4096

	// 4. demote_to_ram with p.data.len > max_ram_bytes fails closed without evicting live entries,
	//    and byte-cap eviction (ram_tier_limit_pages == 0) fires strictly before storing incoming.
	mut pt3 := new_page_table(4, 16, false, false)
	pt3.configure_host_kv(64, 4)
	pt3.ram_tier_limit_pages = 0
	pt3.max_ram_bytes = 8192
	defer {
		pt3.close_pools()
	}
	mut ev3 := []string{}
	mut pt3_ref := &pt3
	mut ev3_ptr := &ev3
	pt3.on_evict_offloaded = fn [mut pt3_ref, mut ev3_ptr] (phash u64) {
		unsafe {
			assert u64(503) !in pt3_ref.ram_pages, 'incoming phash 503 entered ram_pages before byte-cap eviction hook'
			assert !pt3_ref.host_kv_pool.has_page(u64(503), 0), 'incoming phash 503 entered host_kv_pool before byte-cap eviction hook'
			assert pt3_ref.ram_bytes_used <= pt3_ref.max_ram_bytes
			(*ev3_ptr) << 'evict:${phash}'
		}
	}
	d0 := pt3.alloc_page(false) or { panic(err) }
	pt3.pages[d0].phash = 501
	pt3.pages[d0].data = []u8{len: 4096, init: u8(0x12)}
	pt3.demote_to_ram(d0) or { panic(err) }
	d1 := pt3.alloc_page(false) or { panic(err) }
	pt3.pages[d1].phash = 502
	pt3.pages[d1].data = []u8{len: 4096, init: u8(0x34)}
	pt3.demote_to_ram(d1) or { panic(err) }
	d_big := pt3.alloc_page(false) or { panic(err) }
	pt3.pages[d_big].phash = 599
	pt3.pages[d_big].data = []u8{len: 16384, init: u8(0x99)}
	mut demote_big_err := false
	_ = pt3.demote_to_ram(d_big) or {
		demote_big_err = true
		u64(0)
	}
	assert demote_big_err
	assert ev3.len == 0
	assert 501 in pt3.ram_pages && 502 in pt3.ram_pages
	assert pt3.ram_bytes_used == 8192
	d2 := pt3.alloc_page(false) or { panic(err) }
	pt3.pages[d2].phash = 503
	pt3.pages[d2].data = []u8{len: 4096, init: u8(0x56)}
	pt3.demote_to_ram(d2) or { panic(err) }
	assert ev3 == ['evict:501']
	assert 501 !in pt3.ram_pages && 502 in pt3.ram_pages && 503 in pt3.ram_pages
	assert pt3.ram_bytes_used == 8192

	// 5. demote_to_ram oversized V-heap overwrite removes stale smaller host_kv_pool entry
	//    so subsequent reads never return shadowed old bytes.
	mut pt_ow := new_page_table(4, 16, false, false)
	pt_ow.configure_host_kv(64, 2)
	pt_ow.max_ram_bytes = 8 * 1024 * 1024
	defer {
		pt_ow.close_pools()
	}
	o0 := pt_ow.alloc_page(false) or { panic(err) }
	pt_ow.pages[o0].phash = 777
	pt_ow.pages[o0].data = []u8{len: 4096, init: u8(0xaa)}
	pt_ow.demote_to_ram(o0) or { panic(err) }
	assert pt_ow.host_kv_pool.has_page(777, 0)
	o1 := pt_ow.alloc_page(false) or { panic(err) }
	pt_ow.pages[o1].phash = 777
	big_new := []u8{len: 3 * 1024 * 1024, init: u8(0xdd)}
	pt_ow.pages[o1].data = big_new.clone()
	pt_ow.demote_to_ram(o1) or { panic(err) }
	assert !pt_ow.host_kv_pool.has_page(777, 0), 'stale host_kv_pool entry must be cleared on V-heap overwrite'
	got_ow, from_disk_ow := pt_ow.load_offloaded_prefix_page(777) or { panic(err) }
	assert !from_disk_ow && got_ow.len == big_new.len && got_ow[0] == u8(0xdd)

	// 6. defer_disk_demote with phash in pending_ram_demotions must not double-subtract old_sz.
	tmp_pend := os.join_path(os.temp_dir(), 'es_h269_pend_${os.getpid()}')
	os.mkdir_all(tmp_pend) or { panic(err) }
	mut dt_pend := storage.new_disk_tier(tmp_pend, 4)
	defer {
		dt_pend.close_all()
		os.rmdir_all(tmp_pend) or {}
	}
	mut pt_pend := new_page_table(4, 16, false, false)
	pt_pend.configure_host_kv(64, 4)
	pt_pend.attach_disk_tier(&dt_pend)
	pt_pend.max_ram_bytes = 8192
	defer {
		pt_pend.close_pools()
	}
	pt_pend.store_offloaded_prefix_page(101, p1) or { panic(err) }
	pt_pend.store_offloaded_prefix_page(202, p2) or { panic(err) }
	pt_pend.ram_lru_remove(101)
	pt_pend.pending_ram_demotions << u64(101)
	assert pt_pend.ram_existing_unpending_bytes(101, true) == 0
	pt_pend.max_ram_bytes = 4096
	pt_pend.store_offloaded_prefix_page_inner(101, p1, true) or { panic(err) }
	assert u64(202) in pt_pend.pending_ram_demotions, 'pending 101 must not be double-subtracted when admitting over budget'

	// 7. host_kv_pool retry recovery on space error + zero-eviction stop on non-space error
	//    + orphan ram_pages cleanup on failed overwrite.
	assert is_host_kv_space_error('HostKvStreamPool host RAM budget exceeded (4 > 2)')
	assert !is_host_kv_space_error('cannot store empty host KV page')
	assert !is_host_kv_space_error('host RAM guard denied allocation')
	mut pt_r := new_page_table(4, 16, false, false)
	pt_r.configure_host_kv(64, 2)
	pt_r.max_ram_bytes = 8 * 1024 * 1024
	defer {
		pt_r.close_pools()
	}
	mut ev_r := []string{}
	mut pt_r_ref := &pt_r
	mut ev_r_ptr := &ev_r
	pt_r.on_evict_offloaded = fn [mut pt_r_ref, mut ev_r_ptr] (phash u64) {
		unsafe {
			assert u64(1003) !in pt_r_ref.ram_pages
			assert !pt_r_ref.host_kv_pool.has_page(u64(1003), 0)
			(*ev_r_ptr) << 'evict:${phash}'
		}
	}
	mb1_a := []u8{len: 1024 * 1024, init: u8(0x11)}
	mb1_b := []u8{len: 1024 * 1024, init: u8(0x22)}
	mb1_c := []u8{len: 1024 * 1024, init: u8(0x33)}
	pt_r.store_offloaded_prefix_page(1001, mb1_a) or { panic(err) }
	pt_r.store_offloaded_prefix_page(1002, mb1_b) or { panic(err) }
	pt_r.store_offloaded_prefix_page(1003, mb1_c) or { panic(err) }
	assert ev_r == ['evict:1001']
	assert pt_r.host_kv_pool.pages.len == 2 && pt_r.ram_pages.len == 2
	assert pt_r.ram_bytes_used == 2 * 1024 * 1024

	// Non-space failure (empty payload) must stop without evicting any live page.
	ev_r.clear()
	assert !pt_r.put_page_with_evict(u64(1004), []u8{}, false)
	assert ev_r.len == 0
	assert pt_r.host_kv_pool.pages.len == 2 && pt_r.ram_pages.len == 2

	// Orphan cleanup removes dangling pool-backed ram_pages metadata when backing disappeared
	// and preserves entries whose host_kv_pool backing is still live.
	pt_r.on_evict_offloaded = fn [mut ev_r_ptr] (phash u64) {
		unsafe {
			(*ev_r_ptr) << 'evict:${phash}'
		}
	}
	pt_r.cleanup_orphaned_ram_entry(1002)
	assert 1002 in pt_r.ram_pages && ev_r.len == 0
	assert pt_r.host_kv_pool.remove_page(1002, 0)
	pt_r.cleanup_orphaned_ram_entry(1002)
	assert 1002 !in pt_r.ram_pages && ev_r == ['evict:1002']
	assert pt_r.ram_bytes_used == 1024 * 1024

	// Failed guard_host_ram_alloc on demote_to_ram V-heap fallback keeps prior host_kv_pool
	// backing intact and leaves no dangling hole or over-budget state.
	cuda.configure_host_ram_guard(2048, 1)
	defer {
		cuda.configure_host_ram_guard(2048, 0)
	}
	g0 := pt_r.alloc_page(false) or { panic(err) }
	pt_r.pages[g0].phash = 1003
	pt_r.pages[g0].data = []u8{len: 3 * 1024 * 1024, init: u8(0xee)}
	mut guard_err := false
	_ = pt_r.demote_to_ram(g0) or {
		guard_err = true
		u64(0)
	}
	assert guard_err
	assert 1003 in pt_r.ram_pages && pt_r.host_kv_pool.has_page(1003, 0)
	assert pt_r.ram_bytes_used == 1024 * 1024
	cuda.configure_host_ram_guard(2048, 0)

	// 8. evict_ram_lru_if_needed drops un-demotable page on DiskTier failure (aligned with Case C).
	tmp_lru := os.join_path(os.temp_dir(), 'es_h269_lru_drop_${os.getpid()}')
	os.mkdir_all(tmp_lru) or { panic(err) }
	mut dt_lru := storage.new_disk_tier(tmp_lru, 4)
	defer {
		dt_lru.close_all()
		os.rmdir_all(tmp_lru) or {}
	}
	mut pt_lru := new_page_table(4, 16, false, false)
	pt_lru.configure_host_kv(64, 4)
	pt_lru.attach_disk_tier(&dt_lru)
	pt_lru.ram_tier_limit_pages = 1
	pt_lru.max_ram_bytes = 8192
	defer {
		pt_lru.close_pools()
	}
	mut ev_lru := []string{}
	mut ev_lru_ptr := &ev_lru
	pt_lru.on_evict_offloaded = fn [mut ev_lru_ptr] (phash u64) {
		unsafe {
			(*ev_lru_ptr) << 'evict:${phash}'
		}
	}
	l0 := pt_lru.alloc_page(false) or { panic(err) }
	pt_lru.pages[l0].phash = 801
	pt_lru.pages[l0].data = p1.clone()
	pt_lru.demote_to_ram(l0) or { panic(err) }
	// Sabotage backing so demote_ram_to_disk(801) fails inside evict_ram_lru_if_needed.
	assert pt_lru.host_kv_pool.remove_page(801, 0)
	l1 := pt_lru.alloc_page(false) or { panic(err) }
	pt_lru.pages[l1].phash = 802
	pt_lru.pages[l1].data = p2.clone()
	pt_lru.demote_to_ram(l1) or { panic(err) }
	assert ev_lru == ['evict:801']
	assert 801 !in pt_lru.ram_pages && 802 in pt_lru.ram_pages
	assert pt_lru.ram_pages.len == 1 && pt_lru.ram_bytes_used == 4096
}
