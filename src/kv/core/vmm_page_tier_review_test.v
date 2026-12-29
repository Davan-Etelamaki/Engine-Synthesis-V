// Scope: KV/VMM page-tier review invariants: GDSF/retrieval protection, active KV policy eviction, token-key bounds, VMM tx backing, host/disk restore.
// Targets: PageTable tier eviction/restoration, ElasticVmmPool slab accounting, VmmAtomicTxPool transactions.
// Invariants: high-score retrieved pages survive GDSF eviction; every committed tx page owns real slabs; restore paths fail closed;
//             default-on DuoAttn/SnapKV/PyramidKV preserve protected pages and payloads without dropping ref-counted pages;
//             AsymCache is opt-in because tile-rounded reclaim batches evict extra cached RAM pages.
module core

import kv.alloc

fn test_gdsf_retrieval_score_protects_high_score_page() {
	mut pt := new_page_table(2, 256, false, false)
	for i in 0 .. 2 {
		pt.pages[i].state = .nvfp4_sealed
		pt.pages[i].tier = .vram
		pt.pages[i].ref_count = 0
		pt.pages[i].phash = u64(i + 1)
		pt.pages[i].gdsf_base_l = 1.0
		pt.pages[i].last_access = u64(i + 1)
	}
	pt.page_bounds[0] = QuestPageBounds{
		k_min: [f32(2.0)]
		k_max: [f32(2.0)]
	}
	pt.page_bounds[1] = QuestPageBounds{
		k_min: [f32(-2.0)]
		k_max: [f32(-2.0)]
	}
	pt.retrieval_query = [f32(1.0)]
	evicted := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	assert evicted == 1
	assert pt.pages[0].tier == .vram
	assert pt.pages[1].tier == .ram
}

fn test_retrieval_bounds_use_token_key_not_payload() {
	mut pt := new_page_table(2, 256, false, false)
	pid := pt.alloc_page(false) or { panic(err) }
	// KV payload bytes must never be interpreted as token IDs.
	pt.pages[pid].data = [u8(1), 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]
	if _ := pt.index_page_retrieval_bounds(pid) {
		assert false, 'bounds index must fail without a real token key'
	}
	assert pid !in pt.page_bounds
	pt.set_page_token_key(pid, [u32(101), 202, 303]) or { panic(err) }
	pt.index_page_retrieval_bounds(pid) or { panic(err) }
	assert pid in pt.page_bounds
	assert pt.page_bounds[pid].k_min.len == pt.retrieval_vector_dim()
}

fn test_reclaim_multi_layer_skips_slab_with_live_page() {
	mut pt := new_page_table(128, 256, false, false)
	pt.vmm_num_kv_layers = 2
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.vmm_pool = alloc.new_elastic_vmm_pool(u64(8) * alloc.elastic_vmm_slab_bytes)
	pid := pt.alloc_page_atomic(false) or { panic(err) }
	assert pt.vmm_pool.active_slabs >= 2
	assert pid in pt.vmm_tx_pools[0].page_slab_ids
	// All other logical pages are free, but pid shares slab 0 with them.
	assert pt.reclaim_free_vmm_slabs() == 0
	assert pt.vmm_pool.active_slabs >= 2
	pt.free_page(pid)
	assert pt.pages[pid].state == .free_page
	reclaimed_after_free := pt.reclaim_free_vmm_slabs()
	assert reclaimed_after_free >= 0
	assert pt.vmm_pool.active_slabs == 0
}

fn test_elastic_pool_small_positive_cap_is_clamped_not_disabled() {
	clamped := alloc.new_elastic_vmm_pool(u64(1))
	assert clamped.max_slabs == 1
	assert clamped.cap_clamped
	unbounded := alloc.new_elastic_vmm_pool(u64(0))
	assert unbounded.max_slabs == 0
	assert !unbounded.cap_clamped
}

fn test_vmm_tx_latch_is_sticky_and_backed_by_real_slabs() {
	mut pt := new_page_table(128, 256, false, false)
	pt.vmm_num_kv_layers = 2
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.vmm_pool = alloc.new_elastic_vmm_pool(u64(16) * alloc.elastic_vmm_slab_bytes)
	pt.ensure_vmm_tx_pools() or { panic(err) }
	assert pt.vmm_tx_pools.len == 2
	assert pt.vmm_tx_pools[0].backing_pool != unsafe { nil }
	assert pt.vmm_tx_pools[0].require_vmm_backing
	pid := pt.alloc_page_atomic(false) or { panic(err) }
	assert pt.vmm_pool.active_slabs >= 2
	assert pid in pt.vmm_tx_pools[0].page_slab_ids
	pt.vmm_tx_pools[0].transaction_failed = true
	if _ := pt.ensure_vmm_tx_pools() {
		assert false, 'latched tx pool must not be silently reinitialized'
	}
	if _ := pt.alloc_page_atomic(false) {
		assert false, 'latched tx pool must fail closed'
	}
	assert pt.vmm_tx_pools[0].transaction_failed
}

fn test_sys_stash_bounds_and_ownership() {
	mut pt := new_page_table(80, 256, false, false)
	if _ := pt.stash_pinned_sys('', [0], [u32(1)], 0) {
		assert false, 'empty stash key must be rejected'
	}
	long_key := 'k'.repeat(max_pinned_sys_key_len + 1)
	if _ := pt.stash_pinned_sys(long_key, [0], [u32(1)], 0) {
		assert false, 'oversized stash key must be rejected'
	}
	for i in 0 .. 80 {
		pt.pages[i].state = .nvfp4_sealed
	}
	pt.stash_pinned_sys('owner-a', [0], [u32(1)], 0) or { panic(err) }
	if _ := pt.stash_pinned_sys('owner-b', [0], [u32(2)], 0) {
		assert false, 'cross-owner page pin must be rejected'
	}
	mut created := 1
	for created < max_pinned_sys_entries {
		k := 'lru-${created}'
		pt.stash_pinned_sys(k, [created], [u32(created)], 0) or { panic(err) }
		created++
	}
	pt.stash_pinned_sys('lru-new', [created], [u32(created)], 0) or { panic(err) }
	assert pt.pinned_sys_count() <= max_pinned_sys_entries
	assert pt.get_pinned_sys('lru-new') != none
	assert pt.get_pinned_sys('owner-a') == none
}

fn test_reserve_exact_rolls_back_only_own_slabs() {
	mut pool := alloc.new_elastic_vmm_pool(u64(8) * alloc.elastic_vmm_slab_bytes)
	first := pool.reserve_slabs_exact(2) or { panic(err) }
	assert first.len == 2
	second := pool.reserve_slabs_exact(1) or { panic(err) }
	assert second.len == 1
	assert second[0] !in first
	for sid in first {
		assert pool.release_slab(sid)
	}
	assert pool.active_slabs == 1
	assert second[0] in pool.active_slab_ids
	assert pool.release_slab(second[0])
	assert pool.active_slabs == 0
}

fn test_page_table_reset_clears_transaction_and_token_state() {
	mut pt := new_page_table(16, 256, false, false)
	pt.vmm_num_kv_layers = 2
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.vmm_pool = alloc.new_elastic_vmm_pool(u64(8) * alloc.elastic_vmm_slab_bytes)
	pid := pt.alloc_page(false) or { panic(err) }
	pt.set_page_token_key(pid, [u32(11), 22]) or { panic(err) }
	pt.retrieval_query = [f32(1.0)]
	pt.prefix_store_failures = 9
	pt.ensure_vmm_tx_pools() or { panic(err) }
	assert pt.vmm_tx_pools.len == 2
	pt.reset(16)
	assert pt.page_token_keys.len == 0
	assert pt.page_bounds.len == 0
	assert pt.retrieval_query.len == 0
	assert pt.prefix_store_failures == 0
	assert pt.vmm_tx_pools.len == 0
	assert pt.vmm_tx_page_bytes == 0
	assert pt.vmm_tx_layers == 0
	assert pt.vmm_tx_geometry_key == 0
	// No stale geometry short-circuit after reset/close: pools rebuild cleanly.
	pt.ensure_vmm_tx_pools() or { panic(err) }
	assert pt.vmm_tx_pools.len == 2
}

fn test_stash_replacement_at_pinned_page_capacity() {
	mut pt := new_page_table(8192, 256, false, false)
	for i in 0 .. 8192 {
		pt.pages[i].state = .nvfp4_sealed
	}
	mut first_pages := []int{cap: max_pinned_sys_pages}
	mut second_pages := []int{cap: max_pinned_sys_pages}
	for i in 0 .. max_pinned_sys_pages {
		first_pages << i
		second_pages << i + max_pinned_sys_pages
	}
	pt.stash_pinned_sys('big', first_pages, [u32(1)], 0) or { panic(err) }
	// Replacement must release the old same-key pins before capacity is checked.
	pt.stash_pinned_sys('big', second_pages, [u32(2)], 0) or { panic(err) }
	assert pt.pinned_sys_pages.len == max_pinned_sys_pages
	assert 0 !in pt.pinned_sys_pages
	assert (max_pinned_sys_pages) in pt.pinned_sys_pages
}

fn test_restore_prefix_from_host_promotes_ram_only_entries() {
	mut pt := new_page_table(8, 64, false, false)
	pid0 := pt.alloc_page(false) or { panic(err) }
	payload := []u8{len: 32, init: u8(0x5a)}
	pt.pages[pid0].data = payload.clone()
	phash := pt.demote_to_ram(pid0) or { panic(err) }
	assert phash in pt.ram_pages
	assert !pt.host_kv_pool.has_page(phash, 0)
	restored := pt.restore_prefix_from_host(phash, false) or { panic(err) }
	assert pt.pages[restored].data == payload
	assert phash !in pt.ram_pages
	if _ := pt.restore_prefix_from_host(phash, false) {
		assert false, 'unknown prefix must fail closed'
	}
}

fn test_reclaim_protects_damaged_tx_slabs_until_close() {
	mut pt := new_page_table(128, 256, false, false)
	pt.vmm_num_kv_layers = 2
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.vmm_pool = alloc.new_elastic_vmm_pool(u64(8) * alloc.elastic_vmm_slab_bytes)
	pid := pt.alloc_page_atomic(false) or { panic(err) }
	mut damaged := []int{}
	for i in 0 .. pt.vmm_tx_pools.len {
		mut tx := &pt.vmm_tx_pools[i]
		if pid in tx.page_slab_ids {
			owned := tx.page_slab_ids[pid].clone()
			tx.page_slab_ids.delete(pid)
			for sid in owned {
				tx.damaged_slab_ids << sid
				damaged << sid
			}
		}
	}
	assert damaged.len >= 2
	// Simulate a rollback-damaged page returned to the free list without going
	// through reset_page_to_free's legacy count-based slab trim.
	pt.pages[pid].state = .free_page
	pt.free_list << pid
	assert pt.reclaim_free_vmm_slabs() == 0
	for sid in damaged {
		assert sid in pt.vmm_pool.active_slab_ids
	}
	for i in 0 .. pt.vmm_tx_pools.len {
		pt.vmm_tx_pools[i].close()
	}
	for sid in damaged {
		assert sid !in pt.vmm_pool.active_slab_ids
	}
}

fn test_duo_attn_enabled_protects_sink_and_window_pages() {
	tokens := []u32{len: 32, init: u32(7)}
	mut plain := new_page_table(16, 4, false, false)
	plain.duo_attn.enabled = false
	plain.snap_kv.enabled = false
	plain.pyramid_kv.enabled = false
	plain.asym_cache.enabled = false
	plain.append_tokens_kv(1, tokens) or { panic(err) }
	plain_victim := plain.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	assert plain_victim == 0

	mut pt := new_page_table(16, 4, false, false)
	pt.snap_kv.enabled = false
	pt.pyramid_kv.enabled = false
	pt.asym_cache.enabled = false
	pt.vmm_num_kv_layers = 2
	pt.vmm_num_kv_heads = 4
	pt.duo_attn = DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: 0.5
		sink_tokens:          4
		window_tokens:        4
	}
	assert pt.retrieval_head_count(0, 4) == 2
	pt.append_tokens_kv(1, tokens) or { panic(err) }
	assert pt.effective_kv_budget(32) == 20
	victim := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	// Sink page 0 and streaming-window page 7 survive; the oldest prefix page
	// outside the duo effective budget (5) is reclaimed first only when enabled.
	assert victim == 5
	assert pt.pages[0].tier == .vram
	assert pt.pages[7].tier == .vram
}

fn test_snap_kv_enabled_evicts_unkept_prefix_preserving_observation_window() {
	tokens := []u32{len: 32, init: u32(11)}
	mut plain := new_page_table(16, 4, false, false)
	plain.duo_attn.enabled = false
	plain.snap_kv.enabled = false
	plain.pyramid_kv.enabled = false
	plain.asym_cache.enabled = false
	plain.append_tokens_kv(1, tokens) or { panic(err) }
	assert (plain.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }) == 0

	mut pt := new_page_table(16, 4, false, false)
	pt.duo_attn.enabled = false
	pt.pyramid_kv.enabled = false
	pt.asym_cache.enabled = false
	pt.snap_kv = SnapKvConfig{
		enabled:    true
		obs_window: 4
		keep_ratio: 0.25
	}
	pt.append_tokens_kv(1, tokens) or { panic(err) }
	assert pt.effective_kv_budget(32) == 11
	pt.retrieval_query = [f32(1.0)]
	pt.page_bounds[0] = QuestPageBounds{
		k_min: [f32(2.0)]
		k_max: [f32(2.0)]
	}
	for i in 1 .. 8 {
		pt.page_bounds[i] = QuestPageBounds{
			k_min: [f32(0.0)]
			k_max: [f32(0.0)]
		}
	}
	victim := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	// Page 0 is the high-scoring kept prefix page, page 7 is the observation
	// window tail; an unkept prefix page must be reclaimed instead.
	assert victim == 1
	assert pt.pages[0].tier == .vram
	assert pt.pages[7].tier == .vram
}

fn test_pyramid_kv_enabled_protects_deep_layer_budget() {
	tokens := []u32{len: 32, init: u32(13)}
	mut plain := new_page_table(16, 4, false, false)
	plain.duo_attn.enabled = false
	plain.snap_kv.enabled = false
	plain.pyramid_kv.enabled = false
	plain.asym_cache.enabled = false
	plain.append_tokens_kv(1, tokens) or { panic(err) }
	assert (plain.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }) == 0

	mut pt := new_page_table(16, 4, false, false)
	pt.duo_attn.enabled = false
	pt.snap_kv.enabled = false
	pt.asym_cache.enabled = false
	pt.pyramid_kv = PyramidKvConfig{
		enabled:     true
		num_layers:  4
		base_budget: 16
		top_ratio:   0.25
	}
	pt.append_tokens_kv(1, tokens) or { panic(err) }
	assert pt.layer_kv_budget(3, 32) == 4
	victim := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	// Deep layer 3 retains only 1 page (4 tokens); page 0 is protected and
	// page 1, outside the deep-layer budget, is evicted first.
	assert victim == 1
	assert pt.pages[0].tier == .vram
}

fn test_asym_cache_enabled_aligns_ram_eviction_batch() {
	mut plain := new_page_table(16, 4, false, false)
	plain.duo_attn.enabled = false
	plain.snap_kv.enabled = false
	plain.pyramid_kv.enabled = false
	plain.asym_cache.enabled = false
	plain.ram_tier_limit_pages = 4
	for i in 0 .. 5 {
		pid := plain.alloc_page(false) or { panic(err) }
		plain.pages[pid].tok_count = 4
		plain.pages[pid].data = [u8(i + 1), 2, 3, 4]
		plain.demote_to_ram(pid) or { panic(err) }
	}
	assert plain.ram_pages.len == 4

	mut aligned := new_page_table(16, 4, false, false)
	aligned.duo_attn.enabled = false
	aligned.snap_kv.enabled = false
	aligned.pyramid_kv.enabled = false
	aligned.ram_tier_limit_pages = 4
	aligned.asym_cache = AsymCacheConfig{
		enabled:          true
		tile_align_pages: 4
	}
	for i in 0 .. 5 {
		pid := aligned.alloc_page(false) or { panic(err) }
		aligned.pages[pid].tok_count = 4
		aligned.pages[pid].data = [u8(i + 1), 2, 3, 4]
		aligned.demote_to_ram(pid) or { panic(err) }
	}
	assert aligned.ram_pages.len == 1
	assert aligned.evictions_to_ram == 5
	// Measured harm evidence (why asym_cache stays opt-in): the same five
	// demotions leave 4 cached RAM pages with alignment off, but only 1 with
	// alignment on (3 extra cache pages evicted for a one-page deficit).
	assert aligned.ram_pages.len < plain.ram_pages.len
	assert plain.ram_pages.len == 4
}

// Workload helper: builds a page table with all policies disabled so each test
// below enables exactly one policy and proves its isolated effect.
fn vmm_policy_workload_tokens() []u32 {
	mut tokens := []u32{cap: 32}
	for i in 0 .. 32 {
		tokens << u32(100 + i)
	}
	return tokens
}

fn vmm_policy_workload_assert_ram_payload(pt &PageTable, pid int, original []u8) {
	phash := pt.pages[pid].phash
	assert phash in pt.ram_pages
	rp := pt.ram_pages[phash] or { panic('missing ram page') }
	assert rp.data == original
	assert pt.pages[pid].tier == .ram
}

fn test_duo_attn_workload_preserves_sink_window_and_live_pages() {
	tokens := vmm_policy_workload_tokens()
	mut pt := new_page_table(16, 4, false, false)
	pt.snap_kv.enabled = false
	pt.pyramid_kv.enabled = false
	pt.asym_cache.enabled = false
	pt.duo_attn = DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: 0.5
		sink_tokens:          4
		window_tokens:        4
	}
	pt.append_tokens_kv(1, tokens) or { panic(err) }
	pids := pt.seq_pages[1] or { panic('missing seq pages') }
	assert pids.len == 8
	mut original := [][]u8{len: 8}
	for i in 0 .. 8 {
		original[i] = pt.pages[i].data.clone()
	}
	// Page 3 is a live/referenced page: eviction must never select it.
	pt.pages[3].ref_count = 2
	mut unprotected := [1, 2, 4, 5, 6]
	mut victims := []int{}
	for _ in 0 .. unprotected.len {
		v := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
		assert v in unprotected, 'duo policy evicted protected/live page ${v}'
		assert v !in victims
		victims << v
		vmm_policy_workload_assert_ram_payload(pt, v, original[v])
	}
	assert pt.pages[0].tier == .vram
	assert pt.pages[7].tier == .vram
	assert pt.pages[3].tier == .vram && pt.pages[3].ref_count == 2
	assert pt.pages[3].data == original[3]
	assert pt.evictions_to_ram == u64(unprotected.len)
	// Protected pages are not permanently pinned: once only the live page and
	// protected pages remain, the next two evictions drain the protected pages.
	v6 := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	assert v6 in [0, 7]
	v7 := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	assert v7 in [0, 7] && v7 != v6
	// Only the ref-counted live page remains: fail closed instead of dropping it.
	if _ := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) {
		assert false, 'eviction must fail closed when only a live page remains'
	}
	assert pt.pages[3].tier == .vram && pt.pages[3].data == original[3]
	// Evicted payload is restorable from RAM without corruption.
	restored := pt.restore_prefix_from_host(pt.pages[v7].phash, false) or { panic(err) }
	assert pt.pages[restored].data == original[v7]
}

fn test_snap_kv_workload_preserves_observation_and_top_prefix_pages() {
	tokens := vmm_policy_workload_tokens()
	mut pt := new_page_table(16, 4, false, false)
	pt.duo_attn.enabled = false
	pt.pyramid_kv.enabled = false
	pt.asym_cache.enabled = false
	pt.snap_kv = SnapKvConfig{
		enabled:    true
		obs_window: 4
		keep_ratio: 0.25
	}
	pt.append_tokens_kv(1, tokens) or { panic(err) }
	assert pt.seq_pages[1] or { []int{} }.len == 8
	mut original := [][]u8{len: 8}
	for i in 0 .. 8 {
		original[i] = pt.pages[i].data.clone()
	}
	// Two kept prefix pages: page0 score 0.2 (highest), page2 score 0.1.
	// Scores stay small so generic retrieval protection does not outweigh the
	// observation-window retention bonus; observation window is page7 and page4
	// is a live ref-counted page.
	pt.retrieval_query = [f32(1.0)]
	pt.page_bounds[0] = QuestPageBounds{
		k_min: [f32(0.2)]
		k_max: [f32(0.2)]
	}
	pt.page_bounds[2] = QuestPageBounds{
		k_min: [f32(0.1)]
		k_max: [f32(0.1)]
	}
	pt.pages[4].ref_count = 2
	kept := pt.policy_snap_kept_pages()
	assert kept.len == 2
	assert 0 in kept && 2 in kept
	assert !(1 in kept) && !(3 in kept)
	mut unprotected := [1, 3, 5, 6]
	mut victims := []int{}
	for _ in 0 .. unprotected.len {
		v := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
		assert v in unprotected, 'snap policy evicted kept/window/live page ${v}'
		assert v !in victims
		victims << v
		vmm_policy_workload_assert_ram_payload(pt, v, original[v])
	}
	assert pt.pages[0].tier == .vram && pt.pages[2].tier == .vram
	assert pt.pages[7].tier == .vram
	assert pt.pages[4].tier == .vram && pt.pages[4].ref_count == 2
	assert pt.pages[4].data == original[4]
	// Next victim comes from kept prefix pages (lower bonus than window page7).
	v5 := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	assert v5 in [0, 2]
	assert pt.pages[7].tier == .vram
	restored := pt.restore_prefix_from_host(pt.pages[v5].phash, false) or { panic(err) }
	assert pt.pages[restored].data == original[v5]
}

fn test_pyramid_kv_workload_preserves_deep_layer_budget_pages() {
	tokens := vmm_policy_workload_tokens()
	mut pt := new_page_table(16, 4, false, false)
	pt.duo_attn.enabled = false
	pt.snap_kv.enabled = false
	pt.asym_cache.enabled = false
	pt.pyramid_kv = PyramidKvConfig{
		enabled:     true
		num_layers:  4
		base_budget: 64
		top_ratio:   0.25
	}
	pt.append_tokens_kv(1, tokens) or { panic(err) }
	assert pt.seq_pages[1] or { []int{} }.len == 8
	// Deepest layer budget = 64*0.25 = 16 tokens = 4 pages (pages 0..3).
	assert pt.layer_kv_budget(3, 32) == 16
	mut original := [][]u8{len: 8}
	for i in 0 .. 8 {
		original[i] = pt.pages[i].data.clone()
	}
	pt.pages[5].ref_count = 2
	mut unprotected := [4, 6, 7]
	mut victims := []int{}
	for _ in 0 .. unprotected.len {
		v := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
		assert v in unprotected, 'pyramid policy evicted deep-budget/live page ${v}'
		assert v !in victims
		victims << v
		vmm_policy_workload_assert_ram_payload(pt, v, original[v])
	}
	for i in 0 .. 4 {
		assert pt.pages[i].tier == .vram, 'deep-layer page ${i} must survive'
	}
	assert pt.pages[5].tier == .vram && pt.pages[5].ref_count == 2
	assert pt.pages[5].data == original[5]
	v4 := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	assert v4 in [0, 1, 2, 3]
	restored := pt.restore_prefix_from_host(pt.pages[v4].phash, false) or { panic(err) }
	assert pt.pages[restored].data == original[v4]
}

fn test_evict_lru_and_cold_page_respect_fence_and_protect_seq_ids() {
	mut pt := new_page_table(4, 4, false, false)
	pt.append_tokens_kv(1, [u32(1), 2, 3, 4]) or { panic(err) }
	pt.append_tokens_kv(2, [u32(5), 6, 7, 8]) or { panic(err) }
	pid1 := pt.seq_pages[1][0]
	pid2 := pt.seq_pages[2][0]
	pt.pages[pid1].last_access = 1
	pt.pages[pid2].last_access = 100

	// Fence both pages: neither evict_lru_to_ram nor find_cold_vram_page may bypass fence retirement.
	assert pt.tag_page_fence_epoch(pid1, 10)
	assert pt.tag_page_fence_epoch(pid2, 10)
	if _ := pt.find_cold_vram_page() {
		assert false, 'find_cold_vram_page must skip non-retired fenced pages'
	}
	if _ := pt.evict_lru_to_ram() {
		assert false, 'evict_lru_to_ram must skip non-retired fenced pages'
	}

	// Retire epoch 10, then protect seq 1: only seq 2 may be demoted.
	_ = pt.advance_page_fence_epoch(10)
	ev := pt.evict_lru_to_ram_excluding([1]) or { panic(err) }
	assert ev == pid2
	assert pt.pages[pid1].tier == .vram
	// With seq 1 protected and seq 2 already in RAM, no evictable page remains.
	if _ := pt.evict_vram_gdsf_to_ram_excluding(GdsfEvictConfig{}, [1]) {
		assert false, 'evict_vram_gdsf_to_ram_excluding must never demote protected seq 1'
	}
	assert pt.pages[pid1].tier == .vram
}
