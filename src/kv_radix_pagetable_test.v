module main

import cognition
import config
import kv
import loader
import math
import model
import net.http
import os
import server
import storage

fn test_pagetable_dynamic_alloc_and_eviction() {
	mut pt := kv.new_page_table(6, 4, true, false)
	assert pt.vram_free_count() == 6
	assert pt.vram_used_count() == 0

	// 12 tokens across 3 pages of size 4: sink + sealed interior + fp16 tail.
	toks := [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
	pids := pt.append_tokens_kv(1, toks) or { panic('append failed: ${err}') }
	assert pids.len == 3
	assert pt.vram_free_count() == 3
	assert pt.vram_used_count() == 3

	// Exhaust remaining 3 pages and assert OOM error on next allocation.
	_ = pt.alloc_page(false) or { panic('alloc 1 failed: ${err}') }
	_ = pt.alloc_page(false) or { panic('alloc 2 failed: ${err}') }
	_ = pt.alloc_page(false) or { panic('alloc 3 failed: ${err}') }
	assert pt.vram_free_count() == 0
	mut oom := false
	_ = pt.alloc_page(false) or {
		oom = true
		-1
	}
	assert oom

	// Cold-page selection prefers sealed interior page (pids[1]) over sink/tail.
	cold := pt.find_cold_vram_page() or { panic('expected cold vram page') }
	assert cold == pids[1]

	// Demote cold page to RAM tier, free seq 1 to reclaim VRAM, then promote back.
	phash := pt.demote_to_ram(cold) or { panic('demote_to_ram failed: ${err}') }
	assert phash != 0
	assert pt.evictions_to_ram == 1
	assert pt.pages[cold].tier == .ram
	assert pt.ram_page_count() == 1

	pt.free_sequence(1)
	assert pt.vram_free_count() == 3
	restored := pt.promote_from_ram(phash) or { panic('promote_from_ram failed: ${err}') }
	assert pt.restores == 1
	assert pt.pages[restored].tier == .vram
	assert pt.pages[restored].phash == phash
	assert pt.pages[restored].tok_count == 4
}

fn test_sealkv_state_transitions_and_cow_snapshots() {
	mut pt := kv.new_page_table(12, 4, true, false)
	pt.set_sealkv_tail_pages(1)

	toks := [u32(10), 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
	pids := pt.append_tokens_kv(10, toks) or { panic('append failed: ${err}') }
	assert pids.len == 3
	assert pt.pages[pids[0]].state == .fp16_sink
	assert pt.pages[pids[1]].state == .nvfp4_sealed
	assert pt.pages[pids[2]].state == .fp16_tail

	// Sink page must never seal; sealed interior unseals and re-seals cleanly.
	assert !pt.seal_page(pids[0])
	assert pt.unseal_page(pids[1])
	assert pt.pages[pids[1]].state == .fp16_tail
	assert pt.seal_page(pids[1])
	assert pt.pages[pids[1]].state == .nvfp4_sealed

	// Rewind 4 tokens drops page 2 and unseals page 1 back to fp16_tail.
	new_len := pt.rewind(10, 4) or { panic('rewind failed: ${err}') }
	assert new_len == 8
	rem_pids := pt.seq_pages[10]
	assert rem_pids.len == 2
	assert pt.pages[rem_pids[0]].state == .fp16_sink
	assert pt.pages[rem_pids[1]].state == .fp16_tail

	// CoW snapshot + fork shares pages; appending to fork splits tail page only.
	snap_id := pt.create_snapshot(rem_pids, 8, 0)
	fork_pids := pt.fork_sequence(snap_id, 11) or { panic('fork failed: ${err}') }
	assert fork_pids == rem_pids
	assert pt.pages[rem_pids[1]].ref_count >= 3

	// Rewind 1 token on seq 11 triggers CoW copy on shared partial tail.
	_ = pt.rewind(11, 1) or { panic('fork rewind failed: ${err}') }
	assert pt.seq_pages[11][1] != rem_pids[1]
	assert pt.seq_lens[10] == 8 && pt.seq_lens[11] == 7
	pt.release_snapshot(snap_id)
}

fn test_radix_tree_insert_match_refcount_evict() {
	mut rt := kv.new_radix_tree()
	pref_a := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	pref_b := [u32(1), 2, 3, 4, 9, 10, 11, 12]

	node_a := rt.insert_prefix_with_state(pref_a, [10, 11], 4, 7, 0)
	node_b := rt.insert_prefix_with_state(pref_b, [10, 12], 4, 9, 0)
	assert node_a > 0 && node_b > 0
	assert rt.cached_pages() == 3

	// Longest prefix match recovers full 8 tokens + GDN checkpoint.
	m_full := rt.match_prefix_full([u32(1), 2, 3, 4, 5, 6, 7, 8, 99], 4)
	assert m_full.matched_tokens == 8
	assert m_full.page_ids == [10, 11]
	assert m_full.gdn_checkpoint_id == 7

	// Partial match stops at shared first block.
	m_toks, m_pids := rt.match_prefix([u32(1), 2, 3, 4, 99, 98, 97, 96], 4)
	assert m_toks == 4
	assert m_pids == [10]

	// Pin leaf node_a (page 11); LRU eviction must evict unpinned leaf node_b (page 12).
	rt.nodes[node_a].ref_count = 1
	ev1 := rt.evict_lru(1)
	assert ev1 == [12]
	assert rt.cached_pages() == 2

	// With node_a still pinned and node 10 having a child, no page is evictable.
	assert rt.evict_lru(1).len == 0

	// Unpin node_a -> evicts leaf page 11 (ckpt 7) then newly-leaf page 10.
	rt.nodes[node_a].ref_count = 0
	ev2, ckpts := rt.evict_lru_with_checkpoints(2)
	assert ev2 == [11, 10]
	assert ckpts == [7]
	assert rt.cached_pages() == 0
}

fn test_dynamic_context_reallocation() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	init_snap := cs.snapshot()
	assert config.total_context_tokens(init_snap) == i64(6) * i64(393216)

	next1 := cs.reallocate_capacity(8, 131072, 0) or { panic('realloc 1 failed: ${err}') }
	assert next1.max_batch_size == 8
	assert next1.contexts == 8
	assert next1.max_seq_len == 131072
	assert next1.epoch == 1
	assert config.total_context_tokens(next1) == i64(8) * i64(131072)

	next2 := cs.reallocate_capacity(0, 0, 524288) or { panic('realloc 2 failed: ${err}') }
	assert next2.epoch == 2
	assert next2.max_batch_size == 8
	assert config.total_context_tokens(next2) == 524288
}

fn test_radix_tree_offload_match_promote_and_drop() {
	mut rt := kv.new_radix_tree()
	pref := [u32(10), 20, 30, 40, 50, 60, 70, 80]
	leaf_idx := rt.insert_prefix_with_state(pref, [10, 11], 4, 7, 16)
	assert leaf_idx > 0
	assert rt.cached_pages() == 2

	// Evict 1 page to offload: only leaf (page 11) has no VRAM children.
	v1 := rt.evict_vram_lru_to_offload(1, fn (idx int, bh u64) u64 {
		return u64(idx) * 1000 + (bh & 0xff)
	})
	assert v1.len == 1
	assert v1[0].node_idx == leaf_idx
	assert v1[0].page_id == 11
	assert v1[0].gdn_checkpoint_id == 7
	assert rt.cached_pages() == 1
	assert rt.nodes[leaf_idx].alive
	assert rt.nodes[leaf_idx].page_id == -1
	assert rt.nodes[leaf_idx].offloaded_phash != 0
	assert rt.nodes[leaf_idx].gdn_checkpoint_id == 7

	// Evict 1 more page: parent (page 10) now has no VRAM children and can offload too.
	v2 := rt.evict_vram_lru_to_offload(1, fn (idx int, bh u64) u64 {
		return u64(idx) * 1000 + (bh & 0xff)
	})
	assert v2.len == 1
	assert v2[0].page_id == 10
	assert rt.cached_pages() == 0

	// match_prefix_full traverses offloaded nodes and reports node_indices + offloaded_hashes + GDN checkpoint.
	m_off := rt.match_prefix_full([u32(10), 20, 30, 40, 50, 60, 70, 80, 99], 4)
	assert m_off.matched_tokens == 8
	assert m_off.page_ids == [-1, -1]
	assert m_off.node_indices.len == 2
	assert m_off.node_indices[1] == leaf_idx
	assert m_off.offloaded_hashes.len == 2
	assert m_off.offloaded_hashes[0] != 0
	assert m_off.offloaded_hashes[1] != 0
	assert m_off.gdn_checkpoint_id == 7
	assert m_off.gdn_matched_tokens == 8
	assert m_off.photon_coarse_len == 16

	// Promote both offloaded nodes back to VRAM.
	rt.promote_node_to_vram(m_off.node_indices[0], 20)
	rt.promote_node_to_vram(m_off.node_indices[1], 21)
	assert rt.cached_pages() == 2

	m_vram := rt.match_prefix_full(pref, 4)
	assert m_vram.matched_tokens == 8
	assert m_vram.page_ids == [20, 21]
	assert m_vram.offloaded_hashes == [u64(0), 0]

	// Offload leaf again, then verify insert_prefix_with_state_tracked promotes it in place.
	_ = rt.evict_vram_lru_to_offload(1, fn (idx int, bh u64) u64 {
		return u64(idx) + 1
	})
	assert rt.cached_pages() == 1
	re_leaf, inserted := rt.insert_prefix_with_state_tracked(pref, [20, 25], 4, 9, 32)
	assert re_leaf == leaf_idx
	assert inserted == [25]
	assert rt.cached_pages() == 2
	assert rt.nodes[leaf_idx].page_id == 25
	assert rt.nodes[leaf_idx].offloaded_phash == 0

	// Offload leaf again and drop_offloaded_node removes it cleanly.
	_ = rt.evict_vram_lru_to_offload(1, fn (idx int, bh u64) u64 {
		return u64(idx) + 2
	})
	rt.drop_offloaded_node(leaf_idx)
	assert !rt.nodes[leaf_idx].alive
	m_after_drop := rt.match_prefix_full(pref, 4)
	assert m_after_drop.matched_tokens == 4
	assert m_after_drop.page_ids == [20]
}

fn test_pagetable_offloaded_prefix_ram_and_disk_spill() {
	tmp_dir := os.join_path(os.temp_dir(), 'pagetable_prefix_spill_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}

	mut pt := kv.new_page_table(4, 4, true, false)
	pt.attach_disk_tier(&dt)
	pt.set_ram_budget_mb(1) // 1 MiB RAM budget

	ph1 := u64(0x1111222233334444)
	ph2 := u64(0x5555666677778888)
	data1 := []u8{len: 600 * 1024, init: u8((index * 7 + 3) & 0xff)}
	data2 := []u8{len: 600 * 1024, init: u8((index * 11 + 5) & 0xff)}

	// Store ph1 (600 KiB <= 1 MiB): stays in RAM.
	pt.store_offloaded_prefix_page(ph1, data1) or { panic('store ph1 failed: ${err}') }
	assert pt.ram_prefix_pages_count() == 1
	assert pt.disk_prefix_pages_count() == 0

	b1_ram, from_disk1 := pt.load_offloaded_prefix_page(ph1) or { panic('load ph1 RAM failed: ${err}') }
	assert !from_disk1
	assert b1_ram == data1
	assert pt.prefix_ram_hits == 1
	assert pt.prefix_disk_hits == 0

	// Store ph2 (600 KiB): total 1200 KiB > 1 MiB budget -> ph1 spills to DiskTier.
	pt.store_offloaded_prefix_page(ph2, data2) or { panic('store ph2 failed: ${err}') }
	assert pt.ram_prefix_pages_count() == 1
	assert pt.disk_prefix_pages_count() == 1

	b1_disk, from_disk2 := pt.load_offloaded_prefix_page(ph1) or { panic('load ph1 Disk failed: ${err}') }
	assert from_disk2
	assert b1_disk == data1
	assert pt.prefix_disk_hits == 1

	b2_ram, from_disk3 := pt.load_offloaded_prefix_page(ph2) or { panic('load ph2 RAM failed: ${err}') }
	assert !from_disk3
	assert b2_ram == data2
	assert pt.prefix_ram_hits == 2
}

fn test_radix_tree_chained_hashes_match_compute_block_chained_hashes() {
	mut rt := kv.new_radix_tree()
	pref_a := [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
	pref_b := [u32(1), 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 93]

	leaf_a := rt.insert_prefix_with_state(pref_a, [1, 2, 3], 4, -1, 0)
	leaf_b := rt.insert_prefix_with_state(pref_b, [1, 2, 4], 4, -1, 0)
	assert leaf_a > 0 && leaf_b > 0
	assert rt.node_chained_hash(0) == 0
	assert rt.node_chained_hash(-1) == 0
	assert rt.node_chained_hash(9999) == 0

	expected_a := kv.compute_block_chained_hashes(pref_a, 4)
	expected_b := kv.compute_block_chained_hashes(pref_b, 4)
	assert expected_a.len == 3
	assert expected_b.len == 3

	match_a := rt.match_prefix_full(pref_a, 4)
	match_b := rt.match_prefix_full(pref_b, 4)
	assert match_a.node_indices.len == 3
	assert match_b.node_indices.len == 3

	for i := 0; i < 3; i++ {
		assert expected_a[i] != 0
		assert expected_b[i] != 0
		assert rt.node_chained_hash(match_a.node_indices[i]) == expected_a[i]
		assert rt.node_chained_hash(match_b.node_indices[i]) == expected_b[i]
	}
	// Shared first two blocks have identical chained hashes; divergent third block differs.
	assert expected_a[0] == expected_b[0]
	assert expected_a[1] == expected_b[1]
	assert expected_a[2] != expected_b[2]
}

fn test_pagetable_batch_restore_and_disk_tier_reopen() {
	tmp_dir := os.join_path(os.temp_dir(), 'pagetable_batch_reopen_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	mut pt := kv.new_page_table(4, 4, true, false)
	pt.attach_disk_tier(&dt)
	pt.set_ram_budget_mb(1) // 1 MiB RAM budget

	ph1 := u64(0x1010202030304040)
	ph2 := u64(0x5050606070708080)
	ph3 := u64(0x9090a0a0b0b0c0c0)
	ph_missing := u64(0xdeadbeefcafebabe)
	data1 := []u8{len: 400 * 1024, init: u8((index * 5 + 1) & 0xff)}
	data2 := []u8{len: 400 * 1024, init: u8((index * 9 + 3) & 0xff)}
	data3 := []u8{len: 400 * 1024, init: u8((index * 13 + 7) & 0xff)}

	// Store ph1, ph2 (800 KiB <= 1 MiB), then ph3 spills ph1 to DiskTier.
	pt.store_offloaded_prefix_page(ph1, data1) or { panic('store ph1 failed: ${err}') }
	pt.store_offloaded_prefix_page(ph2, data2) or { panic('store ph2 failed: ${err}') }
	pt.store_offloaded_prefix_page(ph3, data3) or { panic('store ph3 failed: ${err}') }
	assert pt.ram_prefix_pages_count() == 2
	assert pt.disk_prefix_pages_count() == 1

	// Batch load mixed: ph1 (disk), ph2 (RAM), ph_missing (miss), ph3 (RAM).
	results, ram_hits, disk_hits := pt.load_offloaded_prefix_pages_batch([ph1, ph2, ph_missing, ph3])
	assert results.len == 4
	assert ram_hits == 2
	assert disk_hits == 1
	assert results[0] == data1
	assert results[1] == data2
	assert results[2].len == 0
	assert results[3] == data3

	// Flush all RAM pages to disk, flush index on unload, close and reopen DiskTier.
	flushed := pt.flush_ram_to_disk()
	assert flushed >= 2
	_ = dt.flush_on_unload()
	dt.close_all()

	mut dt_reopened := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt_reopened.close_all()
	}
	mut pt_fresh := kv.new_page_table(4, 4, true, false)
	pt_fresh.attach_disk_tier(&dt_reopened)
	pt_fresh.set_ram_budget_mb(4)

	restored, r_hits, d_hits := pt_fresh.load_offloaded_prefix_pages_batch([ph1, ph2, ph3])
	assert restored.len == 3
	assert r_hits == 0
	assert d_hits == 3
	assert restored[0] == data1
	assert restored[1] == data2
	assert restored[2] == data3
}

fn test_radix_tree_worth_based_eviction_and_image_hash() {
	// 1. Worth-based eviction (evict_lru): hot branch with older last_access survives while unhit newer leaf evicts first.
	mut rt := kv.new_radix_tree()
	hot_branch := [u32(1), 2, 3, 4, 10, 11, 12, 13]
	cold_branch := [u32(1), 2, 3, 4, 20, 21, 22, 23]

	hot_leaf := rt.insert_prefix_with_state(hot_branch, [100, 101], 4, -1, 0)
	// Hit hot_branch 3 times to raise its access_count.
	_ = rt.match_prefix_full(hot_branch, 4)
	_ = rt.match_prefix_full(hot_branch, 4)
	_ = rt.match_prefix_full(hot_branch, 4)
	// Insert cold_branch AFTER the hot hits so cold_leaf.last_access > hot_leaf.last_access.
	cold_leaf := rt.insert_prefix_with_state(cold_branch, [100, 102], 4, -1, 0)
	assert rt.nodes[hot_leaf].access_count == 3
	assert rt.nodes[cold_leaf].access_count == 0
	assert rt.nodes[cold_leaf].last_access > rt.nodes[hot_leaf].last_access

	ev := rt.evict_lru(1)
	assert ev == [102], 'expected unhit cold leaf (page 102) to evict before hot leaf (page 101), got ${ev}'
	assert rt.match_prefix_full(hot_branch, 4).matched_tokens == 8

	// 2. Worth-based eviction (evict_vram_lru_to_offload): same guarantee for VRAM->offload.
	mut rt2 := kv.new_radix_tree()
	_ = rt2.insert_prefix_with_state(hot_branch, [200, 201], 4, -1, 0)
	_ = rt2.match_prefix_full(hot_branch, 4)
	_ = rt2.match_prefix_full(hot_branch, 4)
	_ = rt2.insert_prefix_with_state(cold_branch, [200, 202], 4, -1, 0)

	victims := rt2.evict_vram_lru_to_offload(1, fn (idx int, bh u64) u64 {
		return u64(idx) * 100 + (bh & 0xff)
	})
	assert victims.len == 1
	assert victims[0].page_id == 202, 'expected cold leaf (page 202) to offload before hot leaf (page 201)'

	// 3. Content-addressed image token key helper.
	h1 := u64(0x0123456789abcdef)
	h2 := u64(0x13579bdf2468ace0)
	t1 := kv.hash_image_content_token(h1)
	t2 := kv.hash_image_content_token(h2)
	assert (t1 & u32(0x80000000)) != 0
	assert (t2 & u32(0x80000000)) != 0
	assert t1 == (u32(0x80000000) | u32((h1 ^ (h1 >> 32)) & 0x7fffffff))
	assert t1 == kv.hash_image_content_token(h1)
	assert t1 != t2
}

// ---- D1-11: Watermark KV-Preserving Compaction + /compact Continuation ----
fn test_d1_11_watermark_compaction_and_idle_continuation() {
	// 1. Quantization math invariant: watermark aligns to LCM/multiple of page_size.
	assert kv.quantize_watermark_tokens(3500, 2048, 256) == 2048
	assert kv.quantize_watermark_tokens(4096, 2048, 256) == 4096
	assert kv.quantize_watermark_tokens(500, 300, 256) == 0 // quantum rounds up to 512

	// 2. Watermark compaction preserves pinned system prefix and recent tail while compacting middle.
	turns := [
		kv.CompactionTurn{ role: 'system', content: 'sys prompt', tokens: 1024, pinned: true },
		kv.CompactionTurn{ role: 'user', content: 'turn 1', tokens: 2048 },
		kv.CompactionTurn{ role: 'assistant', content: 'reply 1', tokens: 2048 },
		kv.CompactionTurn{ role: 'user', content: 'turn 2', tokens: 2048 },
		kv.CompactionTurn{ role: 'assistant', content: 'reply 2', tokens: 2048 },
		kv.CompactionTurn{ role: 'user', content: 'recent u', tokens: 512 },
		kv.CompactionTurn{ role: 'assistant', content: 'recent a', tokens: 512 },
	]
	cfg := kv.WatermarkCompactionConfig{
		mode:                  'auto'
		watermark_step_tokens: 2048
		trigger_ratio:         0.80
		target_ratio:          0.50
		keep_recent_turns:     2
		keep_system_prefix:    true
		min_tokens_to_compact: 1024
	}
	// Total = 10240 tokens, max_ctx = 12000 -> 10240 >= 9600 (80% trigger)
	plan := kv.plan_watermark_compaction(turns, 12000, 256, cfg)
	assert plan.should_compact
	assert plan.drop_start_idx == 1
	assert plan.drop_end_idx > 1 && plan.drop_end_idx <= 5
	assert plan.kept_prefix_tokens == 1024
	assert plan.kv_preserved_prefix_pages == 4 // 1024 / 256 exact KV prefix pages preserved
	assert plan.watermark_tokens % 256 == 0

	compacted := kv.apply_watermark_compaction(turns, plan, 'Summary of turns 1-2', 32)
	assert compacted[0].role == 'system' && compacted[0].content == 'sys prompt'
	assert compacted[1].content.contains('Summary of turns 1-2')
	assert compacted[compacted.len - 1].content == 'recent a'

	// 3. Negative control: below trigger ratio or mode='off' MUST NOT compact.
	plan_low := kv.plan_watermark_compaction(turns, 32768, 256, cfg)
	assert !plan_low.should_compact
	assert plan_low.reason == 'below_watermark_trigger'

	mut cfg_off := cfg
	cfg_off.mode = 'off'
	assert !kv.plan_watermark_compaction(turns, 12000, 256, cfg_off).should_compact

	// 4. Server-side /compact continuation with idle pre-prepared summary reuse.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_seq_len: 12000, page_size: 256 })
	mut pt := kv.new_page_table(16, 256, true, false)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{ dry_run: true })

	prep_body := '{"session_id":"sess-d111","context_compaction":"auto","prepare_only":true,"max_context_tokens":12000,"keep_recent_turns":2,"messages":[{"role":"system","content":"sys","tokens":1024,"pinned":true},{"role":"user","content":"old1","tokens":4096},{"role":"assistant","content":"old2","tokens":4096},{"role":"user","content":"new1","tokens":512},{"role":"assistant","content":"new2","tokens":512}]}'
	prep_resp := h.handle_compact_continuation(http.Request{ method: .post, data: prep_body })
	assert prep_resp.status() == .ok
	assert prep_resp.body.contains('"prepared":true')

	cont_body := prep_body.replace('"prepare_only":true', '"prepare_only":false')
	cont_resp := h.handle_compact_continuation(http.Request{ method: .post, data: cont_body })
	assert cont_resp.status() == .ok
	assert cont_resp.body.contains('"compacted":true')
	assert cont_resp.body.contains('"used_idle_summary":true')
	assert cont_resp.body.contains('"kv_preserved_prefix_pages":4')

	// Second continuation without re-preparing must NOT reuse consumed idle summary.
	cont_resp2 := h.handle_compact_continuation(http.Request{ method: .post, data: cont_body })
	assert cont_resp2.status() == .ok
	assert cont_resp2.body.contains('"used_idle_summary":false')
}

// ---- D1-12: HTTP 400 Reply-Token Clamp-Before-Compact Guard ----
fn test_d1_12_overflow_clamp_before_compact_guard() {
	// 1. Clamp-before-compact: prompt=7500, requested max_tokens=2000, limit=8192 -> clamps to 692 (NO 400, NO compact).
	eff_clamped, err_opt := server.clamp_or_reject_context_overflow(7500, 2000, 8192, 64, true)
	assert err_opt == none
	assert eff_clamped == 692

	// 2. Exact boundary: prompt=8128, limit=8192 -> remaining=64 == min_reply=64 -> clamps cleanly to 64.
	eff_edge, err_edge := server.clamp_or_reject_context_overflow(8128, 512, 8192, 64, false)
	assert err_edge == none
	assert eff_edge == 64

	// 3. Adversarial boundary (remaining=63 < min_reply=64, auto_compact=false) -> HTTP 400 context_length_exceeded + dual hints.
	eff_fail, err_fail := server.clamp_or_reject_context_overflow(8129, 512, 8192, 64, false)
	assert eff_fail == 0
	resp_400 := err_fail or { panic('expected HTTP 400 response') }
	assert resp_400.status() == .bad_request
	assert resp_400.body.contains('"code":"context_length_exceeded"')
	assert resp_400.body.contains('prompt is too long')
	assert resp_400.body.contains('exceed_context_size_error')

	// 4. Same boundary with auto_compact=true -> signals needs_compaction (0, none) instead of hard 400.
	plan_ac := kv.plan_overflow_recovery(8129, 512, 8192, 64, true)
	assert plan_ac.action == .needs_compaction
	eff_ac, err_ac := server.clamp_or_reject_context_overflow(8129, 512, 8192, 64, true)
	assert eff_ac == 0 && err_ac == none

	// 5. Hard overflow prompt >= limit with auto_compact=false -> HTTP 400.
	_, err_hard := server.clamp_or_reject_context_overflow(8192, 128, 8192, 1, false)
	resp_hard := err_hard or { panic('expected HTTP 400 for prompt >= limit') }
	assert resp_hard.status() == .bad_request
	assert resp_hard.body.contains('context_length_exceeded')
}

// ---- cache_salt + x-es-* Tenant Headers + Multi-Key Tenant Quotas ----
fn test_cache_salt_tenant_headers_and_multi_key_quotas() {
	// 1. Cryptographic namespace isolation: identical base_ns + different cache_salt NEVER collide.
	base_ns := u64(0x123456789abcdef0)
	ns_a := kv.compute_salted_namespace(base_ns, 'tenant-alpha')
	ns_b := kv.compute_salted_namespace(base_ns, 'tenant-beta')
	ns_empty := kv.compute_salted_namespace(base_ns, '')
	assert ns_empty == base_ns
	assert ns_a != base_ns && ns_b != base_ns && ns_a != ns_b
	assert ns_a == kv.compute_salted_namespace(base_ns, 'tenant-alpha') // deterministic

	// 2. x-es-* header parsing (header overrides body cache_salt, privacy/priority/guest/ttl parsed).
	mut hdr := http.new_header()
	hdr.add_custom('x-es-cache-salt', 'hdr-salt-1') or {}
	hdr.add_custom('x-es-priority', 'interactive') or {}
	hdr.add_custom('x-es-privacy', 'zdr') or {}
	hdr.add_custom('x-es-run-id', 'run-99') or {}
	hdr.add_custom('x-es-ttl-sec', '120') or {}
	hdr.add_custom('x-es-guest', 'true') or {}
	pol := server.parse_tenant_headers(http.Request{ header: hdr }, 'body-salt-ignored')
	assert pol.cache_salt == 'hdr-salt-1'
	assert pol.priority == 'interactive'
	assert pol.privacy_mode == 'zdr' && pol.zdr_no_store
	assert pol.run_id == 'run-99' && pol.ttl_sec == 120 && pol.guest_mode

	// 3. Multi-key quota registry: auth, concurrency cap, rate limit, and cross-tenant isolation.
	mut reg := server.new_multi_key_quota_registry()
	reg.register_key(server.TenantKeyQuota{
		api_key:         'sk-tenant-a'
		tenant_id:       'alpha'
		cache_salt:      'salt-alpha'
		max_concurrency: 2
		rps_limit:       2.0
	})
	reg.register_key(server.TenantKeyQuota{
		api_key:         'sk-tenant-b'
		tenant_id:       'beta'
		cache_salt:      'salt-beta'
		max_concurrency: 1
		rps_limit:       10.0
	})

	t0 := i64(1_000_000_000)
	// Invalid key rejected (401).
	bad := reg.authenticate_and_acquire_at('sk-wrong', '', t0)
	assert !bad.allowed && bad.status == .unauthorized

	// Tenant A acquires 2 slots (burst=2, max_concurrency=2) -> 3rd hits rate/concurrency limit (429).
	d1 := reg.authenticate_and_acquire_at('sk-tenant-a', '', t0)
	d2 := reg.authenticate_and_acquire_at('sk-tenant-a', '', t0)
	assert d1.allowed && d2.allowed && d1.effective_salt == 'salt-alpha'
	d3 := reg.authenticate_and_acquire_at('sk-tenant-a', '', t0)
	assert !d3.allowed && d3.status == .too_many_requests

	// Tenant B is unaffected by Tenant A exhaustion!
	db1 := reg.authenticate_and_acquire_at('sk-tenant-b', '', t0)
	assert db1.allowed && db1.effective_salt == 'salt-beta'
	// Tenant B second concurrent request hits concurrency cap (1).
	db2 := reg.authenticate_and_acquire_at('sk-tenant-b', '', t0)
	assert !db2.allowed && db2.error_code == 'tenant_concurrency_limit_exceeded'

	// Releasing Tenant B slot allows next request immediately.
	reg.release_slot('sk-tenant-b')
	db3 := reg.authenticate_and_acquire_at('sk-tenant-b', 'sub', t0)
	assert db3.allowed && db3.effective_salt == 'beta:sub'
}

// ---- D1-17: /v1/cache/{peek,release,clear,run} & Inline /v1/admin/hibernate ----
fn test_d1_17_cache_management_and_inline_hibernate_routes() {
	mut cs := config.new_config_store(config.RuntimeConfig{ page_size: 4, max_seq_len: 1024 })
	mut pt := kv.new_page_table(16, 4, true, false)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{ dry_run: true })

	// Populate RadixTree + pinned sys stash so peek/release/clear/hibernate operate on live state.
	toks := [u32(10), 20, 30, 40, 50, 60, 70, 80]
	pids := pt.append_tokens_kv(1, toks) or { panic('append failed: ${err}') }
	h.sched.radix_tree.insert_prefix(toks, pids, 4)
	_ = pt.stash_pinned_sys('sys', [pids[0]], toks[..4], 0) or { panic('stash_pinned_sys failed: ${err}') }

	// 1. POST /v1/cache/peek reports exact VRAM hit, matched_tokens=8, hit_tier="vram", eta_ms.
	peek_resp := h.handle_cache_peek(http.Request{
		method: .post
		data:   '{"tokens":[10,20,30,40,50,60,70,80,99],"cache_salt":"t1"}'
	})
	assert peek_resp.status() == .ok
	assert peek_resp.body.contains('"matched_tokens":8')
	assert peek_resp.body.contains('"hit_tier":"vram"')
	assert peek_resp.body.contains('"vram_pages":2')
	assert peek_resp.body.contains('"cache_salt_applied":true')

	// 2. POST /v1/admin/hibernate runs inline non-draining even while active_jobs > 0!
	h.metrics.mu.@lock()
	h.metrics.active_jobs = 2
	h.metrics.mu.unlock()
	hib_resp := h.handle_admin_hibernate(http.Request{ method: .post })
	assert hib_resp.status() == .ok
	assert hib_resp.body.contains('"hibernated":true')
	assert hib_resp.body.contains('"non_draining":true')
	assert hib_resp.body.contains('"active_jobs":2')

	// 3. DELETE /v1/cache/run/{run_id} erases and fences the run.
	mut eph := server.ephemeral_run_cache()
	_ = eph.put('run-d117-x', 'sec'.bytes(), 't1', 'payload-bytes'.bytes(), 60, false) or {
		panic('ephemeral put failed: ${err}')
	}
	del_resp := h.handle_cache_run(http.Request{ method: .delete }, 'run-d117-x')
	assert del_resp.status() == .ok
	assert del_resp.body.contains('"fenced":true')
	assert del_resp.body.contains('"erased":true')
	// Adversarial: late write to fenced run MUST fail.
	mut late_failed := false
	_ = eph.put('run-d117-x', 'sec'.bytes(), 't1', 'late'.bytes(), 60, false) or {
		late_failed = true
		false
	}
	assert late_failed

	// 4. POST /v1/cache/clear preserves pinned sys stash by default, then /v1/cache/release frees it.
	clr_resp := h.handle_cache_clear(http.Request{ method: .post, data: '{}' })
	assert clr_resp.status() == .ok
	assert clr_resp.body.contains('"preserved_pinned_sys":1')
	assert pt.pinned_sys_count() == 1

	rel_resp := h.handle_cache_release(http.Request{ method: .post, data: '{"sys_key":"sys"}' })
	assert rel_resp.status() == .ok
	assert rel_resp.body.contains('"released_sys":true')
	assert pt.pinned_sys_count() == 0
}

// ---- D1-18: Cryptographic /v1/replica/identity & Two-Phase /ping vs /health ----
fn test_d1_18_replica_identity_crypto_proof_and_two_phase_readiness() {
	mut cs1 := config.new_config_store(config.RuntimeConfig{ served_name: 'qwen4-test', kv_codec: 'nvfp4', page_size: 256 })
	mut pt1 := kv.new_page_table(8, 256, true, false)
	mut h1 := server.new_handler(mut cs1, mut pt1, server.ServerOptions{ dry_run: true, cache_mode: 'NVFP4' })

	mut cs2 := config.new_config_store(config.RuntimeConfig{ served_name: 'qwen4-test', kv_codec: 'nvfp4', page_size: 256 })
	mut pt2 := kv.new_page_table(8, 256, true, false)
	mut h2 := server.new_handler(mut cs2, mut pt2, server.ServerOptions{ dry_run: true, cache_mode: 'NVFP4' })

	// 1. Identical replicas produce identical 64-hex-char SHA-256 equivalence proofs.
	p1 := server.compute_replica_identity_proof(&h1)
	p2 := server.compute_replica_identity_proof(&h2)
	assert p1.code_sha256.len == 64 && p1.weights_sha256.len == 64
	assert p1.tokenizer_probe_sha256.len == 64 && p1.equivalence_sha256.len == 64
	assert p1.equivalence_sha256 == p2.equivalence_sha256

	// 2. Negative control (sabotage): changing kv_codec or served_name MUST change equivalence_sha256.
	mut cs3 := config.new_config_store(config.RuntimeConfig{ served_name: 'qwen4-test', kv_codec: 'fp16', page_size: 256 })
	mut pt3 := kv.new_page_table(8, 256, true, false)
	mut h3 := server.new_handler(mut cs3, mut pt3, server.ServerOptions{ dry_run: true, cache_mode: 'NVFP4' })
	p3 := server.compute_replica_identity_proof(&h3)
	assert p3.code_sha256 != p1.code_sha256
	assert p3.equivalence_sha256 != p1.equivalence_sha256

	id_resp := h1.handle_replica_identity_v2(http.Request{ method: .get })
	assert id_resp.status() == .ok
	assert id_resp.body.contains(p1.equivalence_sha256)

	// 3. Two-phase readiness: ready replica -> /ping=200 & /health=200.
	ping_ok := h1.handle_ping(http.Request{ method: .get })
	health_ok := h1.handle_health_readiness(http.Request{ method: .get })
	assert ping_ok.status() == .ok && ping_ok.body.contains('"prefill_ready":true')
	assert health_ok.status() == .ok && health_ok.body.contains('"decode_ready":true')

	// 4. Adversarial: unready replica (no model/hook and dry_run=false) -> /ping=200 (alive), /health=503 (not decode_ready).
	mut cs_unready := config.new_config_store(config.RuntimeConfig{ served_name: 'booting', page_size: 256 })
	mut pt_unready := kv.new_page_table(4, 256, true, false)
	mut h_unready := server.new_handler(mut cs_unready, mut pt_unready, server.ServerOptions{ dry_run: false })
	ping_boot := h_unready.handle_ping(http.Request{ method: .get })
	health_boot := h_unready.handle_health_readiness(http.Request{ method: .get })
	assert ping_boot.status() == .ok && ping_boot.body.contains('"decode_ready":false')
	assert health_boot.status() == .service_unavailable && health_boot.body.contains('"status":"not_ready"')
}

// ---- D7-05: Post-Decode KV Snapshotting + shouldKeepDecoded Hygiene + Post-[DONE] Copy ----
fn test_d7_05_post_decode_snapshot_hygiene_and_post_done_copy() {
	// 1. Hygiene gate rejects forced_intervention, truncation, loop_detected, error, ZDR, and too-short decodes.
	assert !kv.should_keep_decoded(kv.DecodeHygieneInput{ finish_reason: 'stop', forced_intervention: true, decoded_tokens: 64 }).keep
	assert !kv.should_keep_decoded(kv.DecodeHygieneInput{ finish_reason: 'length', decoded_tokens: 64 }).keep
	assert !kv.should_keep_decoded(kv.DecodeHygieneInput{ finish_reason: 'stop', truncated: true, decoded_tokens: 64 }).keep
	assert !kv.should_keep_decoded(kv.DecodeHygieneInput{ finish_reason: 'stop', loop_detected: true, decoded_tokens: 64 }).keep
	assert !kv.should_keep_decoded(kv.DecodeHygieneInput{ finish_reason: 'stop', zero_data_retention: true, decoded_tokens: 64 }).keep
	assert !kv.should_keep_decoded(kv.DecodeHygieneInput{ finish_reason: 'stop', decoded_tokens: 4, min_keep_tokens: 16 }).keep

	// 2. Clean completion passes hygiene gate.
	ok_v := kv.should_keep_decoded(kv.DecodeHygieneInput{ finish_reason: 'stop', decoded_tokens: 32, min_keep_tokens: 16 })
	assert ok_v.keep && ok_v.reason == 'hygiene_passed'

	// 3. Deferred post-[DONE] copy queue rejects poisoned snapshot, accepts clean snapshot, and commits only on drain.
	mut q := kv.new_deferred_done_copy_queue()
	mut chats := kv.new_host_chats_pool(4)
	mut rt := kv.new_radix_tree()

	v_bad := q.enqueue_post_done_copy(kv.PostDecodeSnapshot{
		chat_id:         'chat-poison'
		full_tokens:     [u32(1), 2, 3, 4]
		page_ids:        [1]
		gdn_state_bytes: [u8(1), 2, 3, 4]
		hygiene:         kv.DecodeHygieneInput{ finish_reason: 'stop', forced_intervention: true, decoded_tokens: 32 }
	})
	assert !v_bad.keep && q.rejected_hygiene == 1 && q.pending.len == 0

	v_good := q.enqueue_post_done_copy(kv.PostDecodeSnapshot{
		chat_id:         'chat-clean'
		full_tokens:     [u32(10), 11, 12, 13, 14, 15, 16, 17]
		page_ids:        [5, 6]
		gdn_state_bytes: [u8(9), 8, 7, 6]
		indexer_bytes:   [u8(1), 2]
		hygiene:         kv.DecodeHygieneInput{ finish_reason: 'stop', decoded_tokens: 32 }
	})
	assert v_good.keep && q.pending.len == 1
	// Before [DONE] drain, HostChatsPool and RadixTree MUST NOT yet have the snapshot.
	assert chats.len() == 0 && rt.cached_pages() == 0

	committed := q.drain_post_done_copies(mut chats, mut rt, 4)
	assert committed == 1 && q.committed_count == 1 && q.bytes_copied == 6 && q.pending.len == 0
	assert chats.len() == 1 && rt.cached_pages() == 2
	m := rt.match_prefix_full([u32(10), 11, 12, 13, 14, 15, 16, 17], 4)
	assert m.matched_tokens == 8 && m.page_ids == [5, 6]
}

// ---- D7-06: Automatic Guest-Mode Shield & Pinned Sys Stash ----
fn test_d7_06_auto_guest_mode_shield_and_pinned_sys_stash() {
	// 1. Short (<= 4K) side-request while long (> 4K) session is resident triggers guest mode automatically.
	assert kv.should_run_as_guest(kv.GuestModeTriggerInput{
		prompt_tokens:          512
		active_resident_tokens: 32768
	})
	// Negative control: long request (> 4K) does NOT trigger guest mode; short request on empty box does NOT trigger.
	assert !kv.should_run_as_guest(kv.GuestModeTriggerInput{
		prompt_tokens:          8192
		active_resident_tokens: 32768
	})
	assert !kv.should_run_as_guest(kv.GuestModeTriggerInput{
		prompt_tokens:          512
		active_resident_tokens: 1024
	})
	assert kv.should_run_as_guest(kv.GuestModeTriggerInput{
		prompt_tokens:    256
		is_utility_route: true
	})

	// 2. Pinned sys stash protects pages from find_cold_vram_page and evict_lru_to_ram.
	mut pt := kv.new_page_table(8, 4, true, false)
	toks := [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
	pids := pt.append_tokens_kv(1, toks) or { panic('append failed: ${err}') }
	// Pin page pids[1] (sealed interior) in sys stash!
	entry := pt.stash_pinned_sys('ckpt_sys_main', [pids[1]], toks[4..8], 0) or {
		panic('stash_pinned_sys failed: ${err}')
	}
	assert entry.key == 'ckpt_sys_main'
	assert pt.is_page_pinned_sys(pids[1])
	assert pt.pages[pids[1]].ref_count == 2

	// Eviction MUST NOT select pinned sys page pids[1]; it picks unpinned tail pids[2] instead.
	cold := pt.find_cold_vram_page() or { panic('expected unpinned cold page') }
	assert cold != pids[1] && cold == pids[2]

	// Freeing seq 1 leaves pids[1] alive because sys stash still holds a pin!
	pt.free_sequence(1)
	assert pt.pages[pids[1]].state != .free_page
	assert pt.pages[pids[1]].ref_count == 1
	// Even with ref_count == 1, evict_lru_to_ram MUST refuse to evict pinned sys page.
	mut ev_err := false
	_ = pt.evict_lru_to_ram() or {
		ev_err = true
		-1
	}
	assert ev_err

	// Releasing pinned sys stash frees pids[1] cleanly.
	assert pt.release_pinned_sys('ckpt_sys_main')
	assert !pt.is_page_pinned_sys(pids[1])
	assert pt.pages[pids[1]].state == .free_page
}

// ---- D7-07: EphemeralRunCache AES-256-GCM + TTL/ZDR + RunDeletionFence ----
fn test_d7_07_ephemeral_run_cache_aes256gcm_ttl_zdr_and_fence() {
	mut cache := kv.new_ephemeral_run_cache(1024 * 1024, 60)
	secret := 'client-2fa-secret-32bytes-000001'.bytes()
	wrong_secret := 'client-2fa-secret-32bytes-WRONG!'.bytes()
	payload := 'top-secret-kv-state-payload-0123456789'.bytes()
	t0 := i64(10_000_000_000)

	// 1. Roundtrip AES-256-GCM encrypt/decrypt with 2FA key + tenant salt.
	stored := cache.put_at('run-1', secret, 'tenant-a', payload, 30, false, t0) or {
		panic('put_at failed: ${err}')
	}
	assert stored
	// Ciphertext stored in RAM MUST NOT equal plaintext.
	assert cache.entries['run-1'].ciphertext != payload
	dec := cache.get_at('run-1', secret, 'tenant-a', t0 + 1_000_000_000) or {
		panic('get_at failed: ${err}')
	}
	assert dec == payload

	// 2. Adversarial: wrong client secret, wrong tenant salt, and tampered ciphertext/tag MUST fail AEAD!
	mut bad_sec := false
	_ = cache.get_at('run-1', wrong_secret, 'tenant-a', t0 + 1_000_000_000) or {
		bad_sec = true
		[]u8{}
	}
	assert bad_sec

	mut bad_salt := false
	_ = cache.get_at('run-1', secret, 'tenant-b', t0 + 1_000_000_000) or {
		bad_salt = true
		[]u8{}
	}
	assert bad_salt

	// Sabotage proof: flip 1 bit in stored AES-256-GCM ciphertext -> GCM tag verification MUST fail.
	cache.entries['run-1'].ciphertext[0] ^= u8(0x01)
	mut tampered_rejected := false
	_ = cache.get_at('run-1', secret, 'tenant-a', t0 + 1_000_000_000) or {
		tampered_rejected = true
		[]u8{}
	}
	assert tampered_rejected
	// Restore bit so TTL test can check expiry.
	cache.entries['run-1'].ciphertext[0] ^= u8(0x01)

	// 3. TTL expiry: reading at t0 + 31s expires and crypto-erases entry.
	mut expired := false
	_ = cache.get_at('run-1', secret, 'tenant-a', t0 + i64(31) * 1_000_000_000) or {
		expired = true
		[]u8{}
	}
	assert expired
	assert 'run-1' !in cache.entries
	assert cache.stats().expired_erased == 1

	// 4. ZDR (no_store=true): strict zero retention.
	zdr_stored := cache.put_at('run-zdr', secret, 'tenant-a', payload, 60, true, t0) or {
		panic('zdr put_at errored: ${err}')
	}
	assert !zdr_stored
	assert 'run-zdr' !in cache.entries
	assert cache.stats().zdr_skips == 1

	// 5. RunDeletionFence: tombstoning run-2 erases it and rejects all subsequent/late writes.
	_ = cache.put_at('run-2', secret, 'tenant-a', payload, 60, false, t0) or { panic(err) }
	assert cache.fence_delete_run_at('run-2', t0 + 500)
	assert cache.is_run_fenced('run-2')
	mut fenced_put_err := false
	_ = cache.put_at('run-2', secret, 'tenant-a', payload, 60, false, t0 + 1000) or {
		fenced_put_err = true
		false
	}
	assert fenced_put_err
	assert cache.stats().fenced_rejects >= 1
}

// ---- D7-08: Value-per-Byte Prefix Eviction + user_branch Sparing + OS RAM-Floor Guard ----
fn test_d7_08_value_per_byte_eviction_user_branch_sparing_and_ram_floor() {
	// 1. Value-per-byte formula invariants: higher hits, user_branch, and shallower depth yield higher VPB.
	v_deep_cold := kv.compute_prefix_value_per_byte(0, 256, 262144, 4, false)
	v_deep_hot := kv.compute_prefix_value_per_byte(5, 256, 262144, 4, false)
	v_user_branch := kv.compute_prefix_value_per_byte(0, 256, 262144, 4, true)
	v_shallow := kv.compute_prefix_value_per_byte(0, 256, 262144, 1, false)
	assert v_deep_hot > v_deep_cold
	assert v_user_branch > v_deep_cold
	assert v_shallow > v_deep_cold

	// 2. RadixTree value-per-byte eviction spares user_branch and shallow root leaves over deep non-user leaves.
	mut rt := kv.new_radix_tree()
	// Branch A (user_branch, depth 2): [1..4, 10..13] -> pages [100, 101]
	ub_leaf := rt.insert_prefix_with_state([u32(1), 2, 3, 4, 10, 11, 12, 13], [100, 101], 4, -1, 0)
	// Branch B (normal deep branch, depth 2): [1..4, 20..23] -> pages [100, 102]
	norm_leaf := rt.insert_prefix_with_state([u32(1), 2, 3, 4, 20, 21, 22, 23], [100, 102], 4, -1, 0)
	// Shallow root-only branch (depth 1): [90..93] -> page [103]
	shallow_leaf := rt.insert_prefix_with_state([u32(90), 91, 92, 93], [103], 4, -1, 0)
	assert ub_leaf > 0 && norm_leaf > 0 && shallow_leaf > 0

	mut ub_map := map[int]bool{}
	ub_map[ub_leaf] = true
	policy := kv.PrefixEvictPolicy{
		bytes_per_page:          262144
		break_even_min_tokens:   64
		spare_user_branch_depth: 1
		os_ram_floor_bytes:      1024 * 1024
	}

	// Evict 1 page: MUST evict norm_leaf (102), sparing both user_branch (101) and shallow root (103)!
	ev1 := rt.evict_value_per_byte(1, policy, ub_map)
	assert ev1 == [102]
	assert rt.nodes[ub_leaf].alive && rt.nodes[shallow_leaf].alive

	// 3. Break-even threshold check.
	mut pt := kv.new_page_table(8, 4, true, false)
	assert !pt.check_break_even_prefix(32, 262144, policy)
	assert pt.check_break_even_prefix(64, 262144, policy)

	// 4. OS RAM-floor guard: when avail_os_ram < floor_bytes, evicts RAM pages to cover deficit.
	pt.store_offloaded_prefix_page(u64(0xaaa1), []u8{len: 200 * 1024, init: u8(1)}) or { panic(err) }
	pt.store_offloaded_prefix_page(u64(0xaaa2), []u8{len: 200 * 1024, init: u8(2)}) or { panic(err) }
	assert pt.ram_prefix_pages_count() == 2
	// Above floor -> 0 evicted.
	assert pt.enforce_os_ram_floor(2 * 1024 * 1024, 1024 * 1024) == 0
	// Below floor by 150 KiB -> evicts 1 page (200 KiB >= 150 KiB deficit), leaves 1 page.
	ev_ram := pt.enforce_os_ram_floor(1024 * 1024 - 150 * 1024, 1024 * 1024)
	assert ev_ram == 1
	assert pt.ram_prefix_pages_count() == 1
}

fn test_d4_08_uva_host_embed_table_and_plan() {
	// 1. UVA embed offload planner: low free VRAM triggers UVA offload freeing exact embed_bytes.
	plan_on := model.plan_uva_embed_offload(151936, 2048, 2, u64(2) << 30, u64(2) << 30)
	assert plan_on.use_uva
	assert plan_on.vram_freed_bytes == u64(151936) * 2048 * 2
	plan_off := model.plan_uva_embed_offload(151936, 2048, 2, u64(24) << 30, u64(2) << 30)
	assert !plan_off.use_uva && plan_off.vram_freed_bytes == 0

	// 2. HostEmbedTable UVA/pinned row write & gather exactness + bounds sabotage.
	mut tbl := model.new_host_embed_table_uva(16, 8, 2, true, false) or {
		panic('new_host_embed_table_uva failed: ${err}')
	}
	defer {
		tbl.free()
	}
	row3 := []u8{len: 16, init: u8(0x30 + index)}
	row9 := []u8{len: 16, init: u8(0x90 + index)}
	tbl.write_row(3, row3) or { panic('write_row 3 failed: ${err}') }
	tbl.write_row(9, row9) or { panic('write_row 9 failed: ${err}') }
	gathered := tbl.gather_rows([9, 3]) or { panic('gather_rows failed: ${err}') }
	assert gathered.len == 32
	assert gathered[0..16] == row9
	assert gathered[16..32] == row3
	assert tbl.lookups == 2
	if _ := tbl.gather_rows([16]) {
		assert false, 'OOB token_id must fail'
	}
	if _ := tbl.write_row(0, [u8(1), 2]) {
		assert false, 'wrong row_bytes len must fail'
	}
}

fn test_d4_11_moe_managed_paging_and_nvfp4_reordering() {
	// 1. HQ_MOE_MANAGED read-mostly promotion & idle demotion under budget cap.
	mut bank := model.new_moe_managed_bank(model.MoeManagedConfig{
		enabled:           true
		read_mostly:       true
		hot_pin_budget:    1
		promote_threshold: 3
		demote_idle_steps: 2
	})
	assert bank.access_expert(0, 5) == .read_mostly_replicated
	assert bank.access_expert(0, 5) == .read_mostly_replicated
	assert bank.access_expert(0, 5) == .gpu_pinned
	assert bank.pinned_count == 1
	// Now expert 7 becomes hot after expert 5 is idle >= 2 steps -> demotes 5, pins 7.
	_ = bank.access_expert(0, 7)
	_ = bank.access_expert(0, 7)
	assert bank.access_expert(0, 7) == .gpu_pinned
	assert bank.pinned_count == 1

	// 2. ReorderedNvfp4Experts frequency-sorted bijection & payload reordering.
	counts := [u64(10), 500, 50, 500, 1]
	reord := model.build_reordered_nvfp4_experts(counts, 2) or {
		panic('build_reordered_nvfp4_experts failed: ${err}')
	}
	// Tie-break: logical 1 before 3 (both 500), then 2 (50), then 0 (10), then 4 (1).
	assert reord.phys_to_logical == [1, 3, 2, 0, 4]
	// Strict bijection invariant: phys_to_logical[logical_to_phys[e]] == e for all e.
	for e := 0; e < counts.len; e++ {
		assert reord.phys_to_logical[reord.logical_to_phys[e]] == e
	}
	remapped := reord.remap_topk_ids([1, 4]) or { panic('remap_topk_ids failed: ${err}') }
	assert remapped == [0, 4]
	// Payload reorder: each expert has 4-byte distinct pattern.
	mut raw := []u8{len: 5 * 4}
	for e := 0; e < 5; e++ {
		for k := 0; k < 4; k++ {
			raw[e * 4 + k] = u8(e * 10 + k)
		}
	}
	packed := reord.reorder_expert_payload(raw, 4) or { panic('reorder_expert_payload failed: ${err}') }
	// Physical slot 0 must hold logical expert 1's bytes [10, 11, 12, 13].
	assert packed[0..4] == [u8(10), 11, 12, 13]
	if _ := reord.remap_topk_ids([99]) {
		assert false, 'OOB logical expert id must fail'
	}
}

fn test_d4_12_q4bin_flat_image_o_direct_and_weight_keeper() {
	tmp_path := os.join_path(os.temp_dir(), 'es_v1_test_d4_12.q4bin')
	defer {
		os.rm(tmp_path) or {}
	}
	w0 := []u8{len: 5000, init: u8((index * 13 + 7) & 0xff)}
	w1 := []u8{len: 128, init: u8((index * 29 + 3) & 0xff)}
	m_wr := loader.write_q4bin_image(tmp_path, [
		loader.Q4BinTensorInput{ name: 'layers.0.q_proj', dtype: 'NVFP4', shape: [i64(64), 64], data: w0 },
		loader.Q4BinTensorInput{ name: 'layers.0.norm', dtype: 'F16', shape: [i64(64)], data: w1 },
	]) or { panic('write_q4bin_image failed: ${err}') }
	assert m_wr.entries['layers.0.q_proj'].data_offset % loader.q4bin_align == 0
	assert m_wr.entries['layers.0.norm'].data_offset % loader.q4bin_align == 0

	m_rd := loader.open_q4bin_image(tmp_path) or { panic('open_q4bin_image failed: ${err}') }
	assert m_rd.fingerprint_hex == m_wr.fingerprint_hex
	got0 := loader.read_q4bin_tensor_o_direct(m_rd, 'layers.0.q_proj') or {
		panic('read_q4bin_tensor_o_direct failed: ${err}')
	}
	assert got0 == w0

	// Sabotage proof: flip 1 byte in tensor payload -> CRC32C mismatch MUST reject!
	mut raw_file := os.read_bytes(tmp_path) or { panic('read tmp_path failed') }
	off0 := int(m_rd.entries['layers.0.q_proj'].data_offset)
	raw_file[off0 + 17] ^= u8(0x01)
	os.write_file_array(tmp_path, raw_file) or { panic('rewrite sabotaged q4bin failed') }
	if _ := loader.read_q4bin_tensor_o_direct(m_rd, 'layers.0.q_proj') {
		assert false, 'sabotaged q4bin tensor payload MUST fail CRC32C check'
	}

	// Weight-keeper SCM_RIGHTS header & registry round-trip + invalid-fd sabotage.
	mut reg := loader.new_weight_keeper_registry()
	h := loader.WeightKeeperHandle{
		model_fingerprint: m_wr.fingerprint_hex
		vmm_fd:            7
		total_bytes:       m_wr.total_bytes
		num_tensors:       2
		generation:        3
	}
	reg.register_handle(h) or { panic('register_handle failed: ${err}') }
	warm := reg.acquire_warm(m_wr.fingerprint_hex) or { panic('expected warm keeper hit') }
	assert warm.vmm_fd == 7 && reg.hits == 1
	hdr_bytes := loader.encode_scm_rights_header(h)
	dec := loader.decode_scm_rights_header(hdr_bytes, 11) or { panic('decode_scm_rights_header failed: ${err}') }
	assert dec.vmm_fd == 11 && dec.model_fingerprint == m_wr.fingerprint_hex
	if _ := loader.decode_scm_rights_header(hdr_bytes, -1) {
		assert false, 'negative SCM_RIGHTS fd must fail'
	}
}

fn test_d4_13_two_pass_vram_arena_and_chunked_weight_arena() {
	// 1. Two-pass VRAMArena: exact measure -> single bind -> assert_exact_fill().
	mut va := model.new_two_pass_vram_arena()
	va.begin_measure()
	o0 := va.measure_aligned('q_buf', 1000, 256) or { panic('measure q_buf failed: ${err}') }
	o1 := va.measure_aligned('k_buf', 512, 256) or { panic('measure k_buf failed: ${err}') }
	total := va.finalize_measure() or { panic('finalize_measure failed: ${err}') }
	assert o0 == 0 && o1 == 1024 && total == 1536

	base := unsafe { voidptr(u64(0x20000000)) }
	va.begin_bind(base) or { panic('begin_bind failed: ${err}') }
	p0 := va.bind_aligned('q_buf', 1000, 256) or { panic('bind q_buf failed: ${err}') }
	p1 := va.bind_aligned('k_buf', 512, 256) or { panic('bind k_buf failed: ${err}') }
	assert u64(p0) == u64(base) + o0
	assert u64(p1) == u64(base) + o1
	va.assert_exact_fill() or { panic('assert_exact_fill failed: ${err}') }
	assert va.exact_verified

	// Sabotage proof: omitting a bind or drifting size MUST fail assert_exact_fill / bind_aligned.
	va.begin_bind(base) or { panic('re-bind failed') }
	_ = va.bind_aligned('q_buf', 1000, 256) or { panic('bind q_buf failed') }
	if _ := va.assert_exact_fill() {
		assert false, 'incomplete bind MUST fail assert_exact_fill'
	}
	if _ := va.bind_aligned('k_buf', 516, 256) {
		assert false, 'size drift MUST fail bind_aligned'
	}

	// 2. 64 MiB ChunkedWeightArena: packs small allocations in 1 chunk, oversized gets dedicated chunk.
	mut wa := model.new_chunked_weight_arena(model.default_weight_arena_chunk_bytes, true)
	defer {
		wa.free_all()
	}
	c0, off0, _ := wa.alloc(1024) or { panic('wa.alloc 0 failed: ${err}') }
	c1, off1, _ := wa.alloc(2000) or { panic('wa.alloc 1 failed: ${err}') }
	assert c0 == 0 && c1 == 0 && off0 == 0 && off1 == 1024
	c2, off2, _ := wa.alloc(u64(80) * 1024 * 1024) or { panic('wa.alloc oversized failed: ${err}') }
	assert c2 == 1 && off2 == 0 && wa.chunks.len == 2
	assert wa.utilization() > 0.5
}

fn test_d5_17_lock_free_mailbox_and_contended_link_optimizer() {
	// 1. Lock-free GPU<->CPU mailbox: FIFO post/poll/complete/wait + overflow & out-of-order sabotage.
	mut mb := model.new_gpu_cpu_mailbox(2)
	s1 := mb.ha_post(.moe_route, 4, [1, 7], 3) or { panic('ha_post 1 failed: ${err}') }
	s2 := mb.ha_post(.moe_combine, 4, [1, 7], 3) or { panic('ha_post 2 failed: ${err}') }
	assert s1 == 1 && s2 == 2
	// Ring capacity=2: third post before ack MUST fail and increment overruns.
	if _ := mb.ha_post(.moe_route, 5, [2], 1) {
		assert false, 'full mailbox ring must reject overrun'
	}
	assert mb.overruns == 1
	// Sabotage: out-of-order completion seq=2 before seq=1 MUST fail.
	if _ := mb.ha_complete(2, 0) {
		assert false, 'out-of-order ha_complete must fail'
	}
	// Sabotage: ha_wait before completion times out cleanly without sleeping.
	if _ := mb.ha_wait(s1, 4) {
		assert false, 'uncompleted ha_wait must time out'
	}
	nxt := mb.ha_poll_next() or { panic('expected pending slot') }
	assert nxt.seq == s1 && nxt.op == .moe_route
	mb.ha_complete(s1, 0) or { panic('ha_complete s1 failed: ${err}') }
	st1 := mb.ha_wait(s1, 4) or { panic('ha_wait s1 failed: ${err}') }
	assert st1 == 0

	// 2. Contended-link CPU-vs-GPU MoE miss optimizer: light token miss -> CPU under high PCIe contention, heavy -> GPU.
	params := model.ContendedLinkParams{
		pcie_bw_gbps:        32.0
		cpu_bw_gbps:         60.0
		expert_bytes:        16 * 1024 * 1024
		active_pcie_streams: 8
		cpu_flops_per_tok_us: 15.0
		gpu_flops_per_tok_us: 1.0
	}
	decs := model.optimize_contended_moe_miss(params, [3, 9], [2, 512])
	assert decs.len == 2
	assert decs[0].target == .cpu_execute
	assert decs[1].target == .gpu_fetch
}

fn test_d7_10_prefix_ring_scatter_gather_write_behind_and_pagestamp() {
	// 1. Double-buffered 22.5 MiB prefix ring pack/unpack across alternating slots + digest sabotage.
	mut ring := kv.new_double_buffered_prefix_ring(kv.prefix_ring_slot_bytes)
	toks := [u32(11), 22, 33, 44]
	kv_in := [[u8(1), 2, 3, 4], [u8(5), 6, 7]]
	ssm_in := [[u8(9), 10]]
	sid0, dhi, dlo := ring.pack_all_layers(toks, 77, kv_in, ssm_in) or {
		panic('pack_all_layers 0 failed: ${err}')
	}
	assert sid0 == 0 && ring.active_slot == 1
	sid1, _, _ := ring.pack_all_layers([u32(99)], 77, kv_in, ssm_in) or {
		panic('pack_all_layers 1 failed: ${err}')
	}
	assert sid1 == 1 && ring.active_slot == 0
	kv_out, ssm_out := ring.unpack_all_layers(sid0, dhi, dlo) or {
		panic('unpack_all_layers 0 failed: ${err}')
	}
	assert kv_out == kv_in && ssm_out == ssm_in
	// Sabotage: wrong digest rejected.
	if _, _ := ring.unpack_all_layers(sid0, dhi ^ 1, dlo) {
		assert false, 'wrong 128-bit digest must fail unpack'
	}

	// 2. PageStamp provenance + BranchWriteBehindQueue fence cancellation & recycled-page rejection.
	mut prov := kv.new_page_provenance_table()
	st_a := prov.issue_stamp(10)
	st_b := prov.issue_stamp(11)
	st_c := prov.issue_stamp(12)
	assert prov.verify_stamp(st_a)
	mut wb := kv.new_branch_write_behind_queue()
	_ = wb.enqueue(100, 1, st_a, [u8(1), 2]) // valid
	_ = wb.enqueue(101, 2, st_b, [u8(3), 4]) // will be cancelled by fence
	_ = wb.enqueue(102, 3, st_c, [u8(5), 6]) // page 12 will be recycled before drain
	wb.cancel_fence(101)
	_ = prov.issue_stamp(12) // recycle page 12 -> st_c is now stale!
	assert !prov.verify_stamp(st_c)
	ready := wb.drain_valid(&prov)
	assert ready.len == 1 && ready[0].stamp == st_a
	assert wb.committed_count == 1 && wb.cancelled_count == 2
}

fn test_d7_11_session_spill_q4state_vault_o_direct_snap_and_boot_replay() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_v1_test_d7_11')
	os.mkdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	// 1. Live SessionSpill with GPU block dedup + RLE + SIGTERM drain + fingerprint-filtered boot restore.
	mut vault := storage.new_session_spill_vault(tmp_dir)
	shared_blk := []u8{len: 256, init: u8(0xaa)}
	uniq_blk := []u8{len: 128, init: u8(index & 0xff)}
	n_drained := vault.drain_on_sigterm([
		storage.SessionSpillInput{
			session_id:        'sess-a'
			model_fingerprint: 'fp-v1'
			token_ids:         [u32(1), 2, 3]
			blocks:            [shared_blk, uniq_blk]
		},
		storage.SessionSpillInput{
			session_id:        'sess-b'
			model_fingerprint: 'fp-v1'
			token_ids:         [u32(1), 2, 4]
			blocks:            [shared_blk]
		},
		storage.SessionSpillInput{
			session_id:        'sess-old'
			model_fingerprint: 'fp-old-model'
			token_ids:         [u32(9)]
			blocks:            [uniq_blk]
		},
	]) or { panic('drain_on_sigterm failed: ${err}') }
	assert n_drained == 3
	assert vault.dedup_saved == u64(shared_blk.len + uniq_blk.len)
	restored := vault.auto_restore_on_boot('fp-v1') or { panic('auto_restore_on_boot failed: ${err}') }
	assert restored.len == 2
	for r in restored {
		assert r.model_fingerprint == 'fp-v1'
		assert r.reconstructed[0] == shared_blk
	}

	// 2. .q4state strict-fingerprint vault + sabotage on model_fp, tool_fp, release_tag, and payload bit-flip.
	q4s_path := os.join_path(tmp_dir, 'session.q4state')
	toks := [u32(10), 20, 30]
	payload := []u8{len: 512, init: u8((index * 7) & 0xff)}
	storage.write_q4state_vault(q4s_path, 'model-sha-1', 'tool-sha-1', 'rel-2.0', toks, payload) or {
		panic('write_q4state_vault failed: ${err}')
	}
	rtoks, rpay := storage.read_q4state_vault_checked(q4s_path, 'model-sha-1', 'tool-sha-1', 'rel-2.0') or {
		panic('read_q4state_vault_checked failed: ${err}')
	}
	assert rtoks == toks && rpay == payload
	if _, _ := storage.read_q4state_vault_checked(q4s_path, 'model-sha-WRONG', 'tool-sha-1', 'rel-2.0') {
		assert false, 'model_fp mismatch must fail'
	}
	if _, _ := storage.read_q4state_vault_checked(q4s_path, 'model-sha-1', 'tool-sha-WRONG', 'rel-2.0') {
		assert false, 'tool_fp mismatch must fail'
	}
	if _, _ := storage.read_q4state_vault_checked(q4s_path, 'model-sha-1', 'tool-sha-1', 'rel-WRONG') {
		assert false, 'release_tag mismatch must fail'
	}
	mut bad_q4s := os.read_bytes(q4s_path) or { panic('read q4s failed') }
	bad_q4s[bad_q4s.len - 5] ^= u8(0x80)
	os.write_file_array(q4s_path, bad_q4s) or { panic('write bad q4s failed') }
	if _, _ := storage.read_q4state_vault_checked(q4s_path, 'model-sha-1', 'tool-sha-1', 'rel-2.0') {
		assert false, '1-bit payload corruption in .q4state must fail'
	}

	// 3. Checked O_DIRECT 16 MiB snapshot round-trip + corruption sabotage.
	snap_path := os.join_path(tmp_dir, 'snap.odir')
	_ = storage.write_o_direct_snapshot_checked(snap_path, payload) or {
		panic('write_o_direct_snapshot_checked failed: ${err}')
	}
	got_snap := storage.read_o_direct_snapshot_checked(snap_path) or {
		panic('read_o_direct_snapshot_checked failed: ${err}')
	}
	assert got_snap == payload
	mut bad_snap := os.read_bytes(snap_path) or { panic('read snap failed') }
	bad_snap[60] ^= u8(0x04)
	os.write_file_array(snap_path, bad_snap) or { panic('write bad snap failed') }
	if _ := storage.read_o_direct_snapshot_checked(snap_path) {
		assert false, 'corrupt O_DIRECT snapshot must fail'
	}

	// 4. Harness prefix boot replay on DiskTier.
	dt_dir := os.join_path(tmp_dir, 'dt')
	mut dt := storage.new_disk_tier(dt_dir, 16)
	defer {
		dt.close_all()
	}
	dt.write_page(u64(0xdeadbeef), payload) or { panic('write_page failed: ${err}') }
	warmed := dt.replay_harness_prefixes_on_boot([u64(0xdeadbeef), u64(0xcafebabe)])
	assert warmed == 1
}

// D4-14: Per-pass GDN/QSA state pool isolation, rollback, & prefix-cache invalidation key.
fn test_d4_14_loop_pass_state_pool_isolation_and_cache_key() {
	mut pool := kv.new_loop_pass_state_pool(2, 4, 65536, 8) or { panic('${err}') }
	s0_p0 := pool.touch_pass(0, 0, 16, u64(0x1111)) or { panic('${err}') }
	s0_p1 := pool.touch_pass(0, 1, 16, u64(0x2222)) or { panic('${err}') }
	s1_p0 := pool.touch_pass(1, 0, 32, u64(0x3333)) or { panic('${err}') }
	// Invariant: distinct (slot, pass) pairs have disjoint QSA page offsets and isolated checksums.
	assert s0_p0.qsa_page_offset != s0_p1.qsa_page_offset
	assert s0_p0.qsa_page_offset != s1_p0.qsa_page_offset
	assert (pool.get_pass(0, 0) or { panic('${err}') }).checksum == u64(0x1111)
	assert (pool.get_pass(0, 1) or { panic('${err}') }).checksum == u64(0x2222)

	// Rollback from pass 1 clears passes 1..3 while preserving pass 0 intact.
	cleared := pool.rollback_slot(0, 1) or { panic('${err}') }
	assert cleared == 3
	assert (pool.get_pass(0, 0) or { panic('${err}') }).dirty
	assert !(pool.get_pass(0, 1) or { panic('${err}') }).dirty

	// Adversarial/sabotage: out-of-range slot or pass must fail.
	if _ := pool.touch_pass(2, 0, 1, 0) {
		assert false, 'out-of-range slot_id must fail'
	}
	if _ := pool.touch_pass(0, 4, 1, 0) {
		assert false, 'out-of-range pass_idx must fail'
	}

	// Prefix-cache invalidation key changes whenever passes, omega, or sidecar hash changes.
	k1 := kv.loop_adapter_cache_key(2, 0.5, 'hash_a')
	k2 := kv.loop_adapter_cache_key(3, 0.5, 'hash_a')
	k3 := kv.loop_adapter_cache_key(2, 0.75, 'hash_a')
	k4 := kv.loop_adapter_cache_key(2, 0.5, 'hash_b')
	assert k1 != k2 && k1 != k3 && k1 != k4
}

// 210K Live-Calibrated Watermark-Quantized Stale-Reasoning Compaction +
//        DeepConf Confidence Stats + Hollow & Unclosed-Tool-Call Guards.
fn test_w5_03_210k_compaction_deepconf_and_guards() {
	// 1. BoundedTokenCalibrationTracker: live EMA, [1.5, 6.0] clamping, and bounded LRU eviction.
	mut cal := kv.new_bounded_token_calibration_tracker(3)
	assert math.abs(cal.get_chars_per_token('conv-a') - 3.5) < 1e-9
	c1 := cal.observe('conv-a', 4000, 1000) // raw = 4.0
	assert math.abs(c1 - 4.0) < 1e-9
	c2 := cal.observe('conv-a', 2000, 1000) // EMA = 0.75*4.0 + 0.25*2.0 = 3.5
	assert math.abs(c2 - 3.5) < 1e-9
	// Clamping adversarial bounds: [1.5, 6.0].
	assert math.abs(cal.observe('conv-low', 100, 1000) - 1.5) < 1e-9
	assert math.abs(cal.observe('conv-high', 10000, 100) - 6.0) < 1e-9
	assert cal.len() == 3
	// Touch conv-a so conv-low becomes oldest; inserting conv-new must evict conv-low.
	_ = cal.get_chars_per_token('conv-a')
	_ = cal.observe('conv-new', 3000, 1000)
	assert cal.len() == 3
	assert !cal.contains('conv-low')
	assert cal.contains('conv-a') && cal.contains('conv-high') && cal.contains('conv-new')
	assert cal.estimate_tokens('conv-new', 300) == 100

	// 2. BoundedWatermarkTracker + step-8 quantized_message_watermarks.
	assert kv.quantized_message_watermarks(1, 25, 8) == [8, 16, 24]
	assert kv.quantized_message_watermarks(9, 25, 8) == [16, 24]
	assert kv.quantized_message_watermarks(17, 20, 8).len == 0
	mut wmt := kv.new_bounded_watermark_tracker(2)
	assert wmt.advance('s1', 8) == 8
	assert wmt.advance('s1', 4) == 8 // monotonic: never regresses
	assert wmt.advance('s2', 16) == 16
	assert wmt.advance('s3', 24) == 24 // evicts s1
	assert wmt.len() == 2 && !wmt.contains('s1') && wmt.get('s2') == 16 && wmt.get('s3') == 24

	// 3. compact_stale_reasoning_210k: strict preservation of msgs[0] AND msgs[first_user_idx],
	//    stale reasoning compaction, oversized tool truncation (head 1000 + marker + tail 800),
	//    and untouched recent tail.
	sys_prompt := 'SYSTEM_ANCHOR_V1: You are a rigorous systems engineer.'
	task_prompt := 'TASK_ANCHOR_V1: <think>adversarial think inside task prompt must stay byte-identical</think> Solve X.'
	long_reason := 'step '.repeat(200)
	big_tool_head := 'H'.repeat(1000)
	big_tool_mid := 'M'.repeat(3200)
	big_tool_tail := 'T'.repeat(800)
	big_tool_body := big_tool_head + big_tool_mid + big_tool_tail
	assert big_tool_body.len == 5000

	mut msgs := []kv.CompactionMessage210k{}
	msgs << kv.CompactionMessage210k{
		role:    'system'
		content: sys_prompt
		tokens:  20000
	}
	msgs << kv.CompactionMessage210k{
		role:    'user'
		content: task_prompt
		tokens:  20000
	}
	// Indices 2..7: stale turns eligible at watermark=8.
	msgs << kv.CompactionMessage210k{
		role:              'assistant'
		content:           '<think>${long_reason}</think>Final answer 2.'
		reasoning_content: long_reason
		tokens:            25000
	}
	msgs << kv.CompactionMessage210k{
		role:    'tool'
		content: big_tool_body
		tokens:  25000
	}
	msgs << kv.CompactionMessage210k{
		role:    'user'
		content: 'Follow-up 4'
		tokens:  15000
	}
	msgs << kv.CompactionMessage210k{
		role:              'assistant'
		content:           '<think>${long_reason}</think>Final answer 5.'
		reasoning_content: long_reason
		tokens:            25000
	}
	msgs << kv.CompactionMessage210k{
		role:    'tool'
		content: big_tool_body
		tokens:  25000
	}
	msgs << kv.CompactionMessage210k{
		role:    'user'
		content: 'Follow-up 7'
		tokens:  15000
	}
	// Indices 8..13: recent turns (including keep_recent_msgs=4 tail).
	for i := 8; i < 14; i++ {
		msgs << kv.CompactionMessage210k{
			role:              if i % 2 == 0 { 'assistant' } else { 'tool' }
			content:           if i % 2 == 0 { '<think>${long_reason}</think>Recent ${i}.' } else { big_tool_body }
			reasoning_content: if i % 2 == 0 { long_reason } else { '' }
			tokens:            5000
		}
	}

	res := kv.compact_stale_reasoning_210k(msgs, kv.Compaction210kConfig{
		max_context_tokens:  210000
		trigger_tokens:      168000
		target_tokens:       126000
		watermark_step_msgs: 8
		keep_recent_msgs:    4
		chars_per_token:     3.5
	})
	assert res.compacted
	assert res.applied_watermark == 8
	assert res.first_user_idx == 1
	// Mandatory proof: msgs[0] AND msgs[first_user_idx] are byte-identical!
	assert res.messages[0].content == sys_prompt
	assert res.messages[0].reasoning_content == ''
	assert res.messages[1].content == task_prompt
	assert res.messages[1].reasoning_content == ''
	assert res.kv_prefix_retention_pct >= 99.9
	// Stale assistant reasoning compacted while visible answer survives.
	assert res.messages[2].reasoning_content == '[reasoning compacted]'
	assert res.messages[2].content == '<think>[reasoning compacted]</think>Final answer 2.'
	// Oversized tool output truncated to head 1000 + marker + tail 800.
	assert res.messages[3].content.starts_with(big_tool_head)
	assert res.messages[3].content.ends_with(big_tool_tail)
	assert res.messages[3].content.contains('...[compacted 3200 chars]...')
	assert res.compacted_reasoning_cnt >= 4
	assert res.truncated_tool_cnt == 2
	assert res.saved_chars > 8000
	// Recent tail messages (>= watermark 8) remain byte-identical untouched.
	assert res.messages[12].content == msgs[12].content
	assert res.messages[13].content == msgs[13].content

	// Negative control: below trigger must NOT compact.
	res_low := kv.compact_stale_reasoning_210k(msgs, kv.Compaction210kConfig{
		max_context_tokens: 210000
		trigger_tokens:     999999
	})
	assert !res_low.compacted && res_low.reason == 'below_210k_trigger'

	// 4. is_hollow_completion detector.
	h_empty, r_empty := kv.is_hollow_completion('   \n\t  ', '', 0)
	assert h_empty && r_empty == 'empty_completion'
	h_reason, r_reason := kv.is_hollow_completion('<think>deep thoughts</think>   ', 'deep thoughts', 0)
	assert h_reason && r_reason == 'reasoning_only_no_visible_answer'
	h_unclosed, r_unclosed := kv.is_hollow_completion('<think>never closed thought', '', 0)
	assert h_unclosed && r_unclosed == 'reasoning_only_no_visible_answer'
	h_stub, r_stub := kv.is_hollow_completion('... ---', '', 0)
	assert h_stub && r_stub == 'non_alphanumeric_stub'
	h_ok, _ := kv.is_hollow_completion('<think>ok</think>42', 'ok', 0)
	assert !h_ok
	h_tool, _ := kv.is_hollow_completion('', 'calling tool', 1)
	assert !h_tool

	// 5. extract_deepconf_stats: pre-</think> mean confidence + bottom-10% sliding window + post-think isolation sabotage.
	mut lps := []f32{len: 28, init: f32(-0.1)}
	// Inject a 4-token low-confidence dip inside pre-</think> (indices 8..11).
	for idx := 8; idx < 12; idx++ {
		lps[idx] = f32(-2.0)
	}
	// Inject catastrophic -9.0 logprobs AFTER </think> (indices 20..27).
	for idx := 20; idx < 28; idx++ {
		lps[idx] = f32(-9.0)
	}
	dc := kv.extract_deepconf_stats(lps, 20, 4)
	assert dc.pre_think_count == 20
	expected_mean_lp := (16.0 * (-0.1) + 4.0 * (-2.0)) / 20.0
	assert math.abs(dc.pre_think_mean_lp - expected_mean_lp) < 1e-5
	assert math.abs(dc.pre_think_mean_conf - math.exp(expected_mean_lp)) < 1e-5
	// Window size 4 over 20 tokens -> 17 windows; bottom 10% = ceil(1.7) = 2 worst windows.
	assert dc.window_count == 17
	assert dc.bottom10_window_lp < dc.pre_think_mean_lp
	assert dc.bottom10_conf < dc.pre_think_mean_conf
	// Sabotage proof: mutating post-</think> tokens must NOT affect pre-</think> DeepConf stats.
	mut lps_sab := lps.clone()
	for idx := 20; idx < 28; idx++ {
		lps_sab[idx] = f32(-0.001)
	}
	dc_sab := kv.extract_deepconf_stats(lps_sab, 20, 4)
	assert math.abs(dc.pre_think_mean_lp - dc_sab.pre_think_mean_lp) < 1e-12
	assert math.abs(dc.bottom10_window_lp - dc_sab.bottom10_window_lp) < 1e-12

	// 6. count_unclosed_tool_calls_outside_code: ignores fenced code blocks, catches real unclosed tags.
	fenced_only := 'Example:\n```xml\n<tool_call>{"name":"read_file"}\n```\nDone.'
	u0, o0 := kv.count_unclosed_tool_calls_outside_code(fenced_only)
	assert u0 == 0 && o0 == 0
	closed_outside := '<tool_call>{"name":"ls"}</tool_call>'
	u1, o1 := kv.count_unclosed_tool_calls_outside_code(closed_outside)
	assert u1 == 0 && o1 == 1
	mixed_real_unclosed := '```xml\n<tool_call>fake inside fence\n```\nReal: <tool_call>{"name":"bash","args":{"cmd":"ls"}}'
	u2, o2 := kv.count_unclosed_tool_calls_outside_code(mixed_real_unclosed)
	assert u2 == 1 && o2 == 1
	double_unclosed := '<tool_call>a <tool_call>b'
	u3, o3 := kv.count_unclosed_tool_calls_outside_code(double_unclosed)
	assert u3 == 2 && o3 == 2

	// 7. Route wiring: /compact with strategy=210k_stale_reasoning + live calibration.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_seq_len: 210000, page_size: 256 })
	mut pt := kv.new_page_table(16, 256, true, false)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{ dry_run: true })
	req_210k := '{"session_id":"sess-w503","strategy":"210k_stale_reasoning","max_context_tokens":210000,"trigger_ratio":0.50,"target_ratio":0.30,"keep_recent_turns":4,"prompt_chars":4000,"prompt_tokens":1000,"messages":[{"role":"system","content":"SYS_KEEP","tokens":20000},{"role":"user","content":"TASK_KEEP","tokens":20000},{"role":"assistant","content":"<think>${long_reason}</think>A2","reasoning_content":"${long_reason}","tokens":20000},{"role":"tool","content":"${big_tool_body}","tokens":20000},{"role":"user","content":"U4","tokens":10000},{"role":"assistant","content":"A5","tokens":10000},{"role":"user","content":"U6","tokens":10000},{"role":"assistant","content":"A7","tokens":10000},{"role":"user","content":"U8","tokens":5000},{"role":"assistant","content":"A9","tokens":5000},{"role":"user","content":"U10","tokens":5000},{"role":"assistant","content":"A11","tokens":5000}]}'
	resp_210k := h.handle_compact_continuation(http.Request{
		method: .post
		data:   req_210k
	})
	assert resp_210k.status() == .ok
	assert resp_210k.body.contains('"strategy":"210k_stale_reasoning"')
	assert resp_210k.body.contains('"compacted":true')
	assert resp_210k.body.contains('"applied_watermark":8')
	assert resp_210k.body.contains('"kv_prefix_retention_pct":100.00')
	assert resp_210k.body.contains('"SYS_KEEP"')
	assert resp_210k.body.contains('"TASK_KEEP"')
	assert resp_210k.body.contains('"unclosed_tool_calls":0')
}

// Minimum Bayes Risk (MBR) Test-Time Scaling +
// Unified Quorum-2 Semantic Consensus Integration.
fn test_w5_04_ncm_mbr_and_unified_quorum2_consensus() {
	// 1. NCM §4.5 MBR mathematical invariants (symmetry, unit diagonal, exact utility)
	//    + sabotage proving outlier hallucination loses to consensus cluster on both F1 and ROUGE-L.
	cands := [
		'The optimal batch size is 32 for 80GB VRAM',
		'Optimal batch size for 80GB VRAM is 32',
		'For 80GB VRAM the optimal batch size is 32',
		'Purple elephants dance silently across Mars',
	]
	for metric in [cognition.MbrMetric.f1, cognition.MbrMetric.rouge_l] {
		res := cognition.mbr_select_candidate(cands, metric)
		k := cands.len
		assert res.similarity_matrix.len == k
		assert res.utility_scores.len == k
		for i := 0; i < k; i++ {
			// Exact unit diagonal S[i,i] == 1.0.
			assert math.abs(res.similarity_matrix[i][i] - 1.0) < 1e-12
			mut row_sum := 0.0
			for j := 0; j < k; j++ {
				// Exact pairwise symmetry S[i,j] == S[j,i].
				assert math.abs(res.similarity_matrix[i][j] - res.similarity_matrix[j][i]) < 1e-12
				assert res.similarity_matrix[i][j] >= 0.0 && res.similarity_matrix[i][j] <= 1.0
				row_sum += res.similarity_matrix[i][j]
			}
			// Exact utility U[i] == (1/K) * sum_j S[i,j].
			assert math.abs(res.utility_scores[i] - row_sum / f64(k)) < 1e-12
		}
		// Sabotage proof: outlier hallucination (index 3) strictly loses to every consensus member.
		assert res.selected_index in [0, 1, 2]
		assert res.utility_scores[3] < res.utility_scores[0]
		assert res.utility_scores[3] < res.utility_scores[1]
		assert res.utility_scores[3] < res.utility_scores[2]
		assert res.consensus_gap >= 0.0
	}

	// 2. Metric distinction: ROUGE-L captures token order whereas token-F1 is bag-of-words.
	assert math.abs(cognition.mbr_token_f1('alpha beta gamma delta', 'delta gamma beta alpha') - 1.0) < 1e-12
	assert math.abs(cognition.mbr_rouge_l('alpha beta gamma delta', 'delta gamma beta alpha') - 0.25) < 1e-12

	// 3. Exact tie-breaking: lowest index by default, DeepConf confidence when provided.
	disjoint := ['alpha beta', 'gamma delta']
	tie_default := cognition.mbr_select_candidate(disjoint, .f1)
	assert tie_default.selected_index == 0
	assert math.abs(tie_default.consensus_gap) < 1e-12
	tie_deepconf := cognition.mbr_select_candidate_with_conf(disjoint, [0.35, 0.92], .f1)
	assert tie_deepconf.selected_index == 1

	// 4. Unified Quorum-2 + MBR selector:
	//    (a) Quorum-2 semantic agreement wins immediately without MBR fallback.
	q_samples := [
		cognition.CandidateSample{
			index:          0
			text:           'Use  `ls -la`  to inspect'
			deepconf_score: 0.70
		},
		cognition.CandidateSample{
			index:          1
			text:           'use `ls -la` to inspect'
			deepconf_score: 0.88
		},
		cognition.CandidateSample{
			index:          2
			text:           'Completely unrelated hallucination'
			deepconf_score: 0.95
		},
	]
	q_res := cognition.select_best_candidate_quorum_or_mbr(q_samples, cognition.UnifiedConsensusConfig{})
	assert q_res.resolution_path == 'quorum2'
	assert q_res.quorum_reached && q_res.agreement_count == 2
	assert q_res.selected_index == 1 // highest DeepConf within quorum cluster

	//    (b) 3-way split falls back cleanly to NCM MBR + DeepConf (0.00s deterministic, zero LLM arbiter).
	split_samples := [
		cognition.CandidateSample{
			index:          0
			text:           'The server listens on port 8080 by default'
			deepconf_score: 0.82
		},
		cognition.CandidateSample{
			index:          1
			text:           'By default the server listens on port 8080'
			deepconf_score: 0.85
		},
		cognition.CandidateSample{
			index:          2
			text:           'Bananas grow on tropical palm trees'
			deepconf_score: 0.99
		},
	]
	split_res := cognition.select_best_candidate_quorum_or_mbr(split_samples, cognition.UnifiedConsensusConfig{
		metric: .f1
	})
	assert split_res.resolution_path == 'mbr_fallback'
	assert !split_res.quorum_reached && !split_res.quorum_bypassed
	assert split_res.selected_index in [0, 1] // hallucination index 2 loses despite higher confidence!

	//    (c) disable_stuck_quorum anti-loop escape bypasses Quorum-2 into MBR.
	esc_res := cognition.select_best_candidate_quorum_or_mbr(q_samples, cognition.UnifiedConsensusConfig{
		disable_stuck_quorum: true
		metric:               .rouge_l
	})
	assert esc_res.resolution_path == 'mbr_fallback'
	assert esc_res.quorum_bypassed && !esc_res.quorum_reached

	//    (d) Sabotage: two identical hollow completions MUST be rejected and NEVER form a fake Quorum-2!
	hollow_samples := [
		cognition.CandidateSample{
			index:          0
			text:           '<think>stuck in loop</think>   '
			reasoning:      'stuck in loop'
			deepconf_score: 0.99
		},
		cognition.CandidateSample{
			index:          1
			text:           '<think>stuck in loop</think>'
			reasoning:      'stuck in loop'
			deepconf_score: 0.98
		},
		cognition.CandidateSample{
			index:          2
			text:           'Actual non-hollow answer: 42'
			deepconf_score: 0.75
		},
	]
	h_res := cognition.select_best_candidate_quorum_or_mbr(hollow_samples, cognition.UnifiedConsensusConfig{})
	assert h_res.rejected_hollow_count == 2
	assert h_res.resolution_path == 'single_valid'
	assert h_res.selected_index == 2

	// 5. Route wiring: /v1/consensus/select with DeepConf token_logprobs + hollow rejection + MBR fallback.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_seq_len: 210000, page_size: 256 })
	mut pt := kv.new_page_table(16, 256, true, false)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{ dry_run: true })
	cons_body := '{"metric":"f1","reject_hollow":true,"candidates":[{"index":0,"text":"<think>hollow</think>","reasoning":"hollow"},{"index":1,"text":"Set page size to 256 tokens","token_logprobs":[-0.1,-0.1,-0.1,-0.1],"think_end_idx":4},{"index":2,"text":"Page size should be set to 256 tokens","token_logprobs":[-0.05,-0.05,-0.05,-0.05],"think_end_idx":4},{"index":3,"text":"Unrelated purple unicorn output","token_logprobs":[-0.01,-0.01,-0.01,-0.01],"think_end_idx":4}]}'
	cons_resp := h.handle_consensus_select(http.Request{
		method: .post
		data:   cons_body
	})
	assert cons_resp.status() == .ok
	assert cons_resp.body.contains('"resolution_path":"mbr_fallback"')
	assert cons_resp.body.contains('"rejected_hollow_count":1')
	assert cons_resp.body.contains('"selected_index":2') || cons_resp.body.contains('"selected_index":1')
	assert !cons_resp.body.contains('"selected_index":3')
}

fn test_multimodal_image_radix_no_wrong_image_collision_and_same_image_hit() {
	// Identical prompt template: 4 text prefix tokens + 4 image placeholder tokens + 4 text suffix tokens.
	// Page size = 4 -> Block 0 = text prefix, Block 1 = image placeholders, Block 2 = text suffix.
	prompt_ids := [u32(101), 102, 103, 104, 151655, 151655, 151655, 151655, 201, 202, 203, 204]
	orig_snapshot := prompt_ids.clone()

	span_img_a := kv.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1111222233334444)
		embeds_f16: [u16(0x3c00), 0x4000, 0x4200, 0x4400]
	}
	// Identical grid dimensions and placeholder tokens, DIFFERENT image bytes.
	span_img_b := kv.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x9999aaaabbbbcccc)
		embeds_f16: [u16(0x3c01), 0x4000, 0x4200, 0x4400]
	}
	// Identical grid dimensions and img_hash=0, differing only in a single patch u16 value.
	span_img_c := kv.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   0
		embeds_f16: [u16(0x3c00), 0x4000, 0x4200, 0x4401]
	}

	// Verify u64 key encoding sets bit63=1 ONLY on image span tokens and leaves prompt_ids untouched.
	keys_a := kv.build_multimodal_radix_keys_u64(prompt_ids, [span_img_a])
	keys_b := kv.build_multimodal_radix_keys_u64(prompt_ids, [span_img_b])
	assert prompt_ids == orig_snapshot
	assert keys_a.len == prompt_ids.len && keys_b.len == prompt_ids.len
	for i := 0; i < 4; i++ {
		assert (keys_a[i] & u64(0x8000000000000000)) == 0
		assert keys_a[i] == u64(prompt_ids[i])
		assert keys_a[i] == keys_b[i]
	}
	for i := 4; i < 8; i++ {
		assert (keys_a[i] & u64(0x8000000000000000)) != 0
		assert (keys_b[i] & u64(0x8000000000000000)) != 0
		assert keys_a[i] != keys_b[i]
	}

	// Insert request A (with image A) into RadixTree.
	mut rt := kv.new_radix_tree()
	leaf_a, ins_a := rt.insert_prefix_multimodal(prompt_ids, [span_img_a], [10, 11, 12], 4, 5, 0)
	assert leaf_a > 0 && ins_a == [10, 11, 12]

	// (a) Different image B with identical template + identical grid MUST NOT match past image start (pos 4).
	m_b := rt.match_prefix_multimodal(prompt_ids, [span_img_b], 4)
	assert m_b.matched_tokens == 4, 'expected only pre-image text block (4 toks) to match, got ${m_b.matched_tokens}'
	assert m_b.page_ids == [10]

	// Different image C (even with img_hash=0, differing only in embeds_f16) MUST NOT match past image start.
	m_c := rt.match_prefix_multimodal(prompt_ids, [span_img_c], 4)
	assert m_c.matched_tokens == 4
	assert m_c.page_ids == [10]

	// When image starts at position 0, different image MUST match 0 tokens total.
	span_pos0_a := kv.RadixImageSpan{
		start_pos:  0
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0xaaaa)
		embeds_f16: [u16(1), 2, 3, 4]
	}
	span_pos0_b := kv.RadixImageSpan{
		start_pos:  0
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0xbbbb)
		embeds_f16: [u16(5), 6, 7, 8]
	}
	mut rt0 := kv.new_radix_tree()
	_, _ = rt0.insert_prefix_multimodal(prompt_ids, [span_pos0_a], [20, 21, 22], 4, 3, 0)
	m_pos0_diff := rt0.match_prefix_multimodal(prompt_ids, [span_pos0_b], 4)
	assert m_pos0_diff.matched_tokens == 0

	// (b) Identical image A + identical prompt DOES hit the full prefix cache!
	m_a := rt.match_prefix_multimodal(prompt_ids, [span_img_a], 4)
	assert m_a.matched_tokens == 12
	assert m_a.page_ids == [10, 11, 12]
	assert m_a.gdn_checkpoint_id == 5

	// Server request_runner helper matches the exact same content-keyed tokens.
	srv_span_a := model.ImageEmbedSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1111222233334444)
		embeds_f16: [u16(0x3c00), 0x4000, 0x4200, 0x4400]
	}
	srv_span_b := model.ImageEmbedSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x9999aaaabbbbcccc)
		embeds_f16: [u16(0x3c01), 0x4000, 0x4200, 0x4400]
	}
	req_toks_a := server.build_request_radix_tokens(prompt_ids, [srv_span_a])
	req_toks_b := server.build_request_radix_tokens(prompt_ids, [srv_span_b])
	assert rt.match_prefix_full(req_toks_a, 4).matched_tokens == 12
	assert rt.match_prefix_full(req_toks_b, 4).matched_tokens == 4
	assert prompt_ids == orig_snapshot
}

fn test_host_kv_stream_pool_evict_and_restore_hits() {
	mut pt := kv.new_page_table(8, 4, true, false)
	// Configure pinned host RAM pool (2 resident pages, 16 MiB host budget).
	pt.configure_host_kv(8, 16)
	defer {
		pt.close_pools()
	}

	// 1. Append 12 tokens (3 pages of 4 tokens) so page 0..2 populate data and trigger hot-slot spill.
	toks := [u32(10), 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
	pids := pt.append_tokens_kv(42, toks) or { panic('append_tokens_kv failed: ${err}') }
	assert pids.len == 3
	orig_p1_bytes := pt.pages[pids[1]].data.clone()
	assert orig_p1_bytes.len == 16

	// 2. Demote page 1 to RAM -> writes into HostKvStreamPool under (phash, 0).
	phash := pt.demote_to_ram(pids[1]) or { panic('demote_to_ram failed: ${err}') }
	assert phash != 0
	assert pt.host_kv_pool.has_page(phash, 0)
	st_after_put := pt.host_kv_pool_stats()
	assert st_after_put.puts >= 1
	assert st_after_put.used_host_bytes > 0

	// Clear ram_pages map copy to prove restore comes from HostKvStreamPool.get_page()!
	pt.ram_pages.delete(phash)

	// 3. Restore via restore_prefix_from_host -> exercises HostKvStreamPool.get_page() and restores exact bytes!
	restored_pid := pt.restore_prefix_from_host(phash, false) or {
		panic('restore_prefix_from_host failed: ${err}')
	}
	assert pt.pages[restored_pid].data == orig_p1_bytes
	assert pt.pages[restored_pid].tier == .vram
	assert pt.pages[restored_pid].tok_count == 4
	st_after_restore := pt.host_kv_pool_stats()
	assert st_after_restore.hits == 1
	assert st_after_restore.restores == 1
	assert pt.prefix_ram_hits >= 1

	// 4. Direct sequence-page host put -> restore_page_from_host roundtrip.
	seq_bytes := [u8(0xde), 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe, 1, 2, 3, 4, 5, 6, 7, 8]
	pt.host_kv_pool.put_page(u64(777), 3, seq_bytes) or { panic('put_page failed: ${err}') }
	pid_seq := pt.restore_page_from_host(u64(777), 3, false) or {
		panic('restore_page_from_host failed: ${err}')
	}
	assert pt.pages[pid_seq].data == seq_bytes
	assert pt.host_kv_pool_stats().hits == 2
	assert pt.host_kv_pool_stats().restores == 2

	// 5. Missing page increments misses cleanly.
	mut missed := false
	_ = pt.restore_page_from_host(u64(99999), 0, false) or {
		missed = true
		-1
	}
	assert missed
	assert pt.host_kv_pool_stats().misses == 1
}

fn test_disk_tier_admit_after_branch_anchors_and_io_uring_batch_read() {
	tmp_dir := os.join_path(os.temp_dir(), 'disk_tier_uring_admit_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}

	// Default admit_after = 2 shields NVMe from 1-shot prompts.
	assert dt.stats().admit_after == 2

	p_oneshot := []u8{len: 8192, init: u8((index * 13 + 7) & 0xff)}
	p_shared := []u8{len: 8192, init: u8((index * 17 + 3) & 0xff)}
	p_anchor := []u8{len: 8192, init: u8((index * 23 + 11) & 0xff)}

	// 1-shot prompt: first touch rejected (not persisted).
	admitted_1 := dt.put_page_admitted(u64(0x1001), p_oneshot, false) or {
		panic('put_page_admitted 1 failed: ${err}')
	}
	assert !admitted_1
	assert !dt.has_page(u64(0x1001))

	// Shared prefix: rejected on 1st touch, admitted on 2nd touch!
	admitted_s1 := dt.put_page_admitted(u64(0x2002), p_shared, false) or {
		panic('put_page_admitted s1 failed: ${err}')
	}
	assert !admitted_s1
	assert !dt.has_page(u64(0x2002))
	admitted_s2 := dt.put_page_admitted(u64(0x2002), p_shared, false) or {
		panic('put_page_admitted s2 failed: ${err}')
	}
	assert admitted_s2
	assert dt.has_page(u64(0x2002))

	// Branch-point anchor detection: hit counts drop at index 1 (10->4) and index 3 (4->1).
	anchors := storage.detect_branch_point_anchors([u32(10), 10, 4, 4, 1], 0.25)
	assert anchors == [1, 3]

	// Branch-point anchor admits immediately on 1st touch without waiting for admit_after=2.
	admitted_a := dt.put_page_admitted(u64(0x3003), p_anchor, true) or {
		panic('put_page_admitted anchor failed: ${err}')
	}
	assert admitted_a
	assert dt.has_page(u64(0x3003))
	assert dt.is_branch_anchor(u64(0x3003))

	// Batch read via direct io_uring (with automatic pread_all fallback if kernel/sandbox denies io_uring).
	pages, used_uring := dt.read_pages_batch_uring([u64(0x2002), u64(0x9999), u64(0x3003)])
	assert pages.len == 3
	assert pages[0] == p_shared
	assert pages[1].len == 0
	assert pages[2] == p_anchor

	st := dt.stats()
	assert st.admission_rejected == 2
	assert st.admission_admitted == 2
	assert st.branch_anchor_admits == 1
	if used_uring {
		assert st.io_uring_reads == 2
	} else {
		assert st.io_uring_fallbacks == 2
	}
}

fn test_disk_tier_prefix_shadowing_recovers_deeper_disk_and_multimodal_no_collision() {
	tmp_dir := os.join_path(os.temp_dir(), 'disk_tier_prefix_shadow_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}
	mut pt := kv.new_page_table(16, 4, true, false)
	pt.attach_disk_tier(&dt)

	// 16 tokens = 4 blocks of page_size=4.
	prompt := [u32(10), 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43]
	chashes := kv.compute_block_chained_hashes(prompt, 4)
	assert chashes.len == 4

	// Persist all 4 blocks to DiskTier (L3).
	mut payloads := [][]u8{}
	for i := 0; i < 4; i++ {
		p := []u8{len: 256, init: u8((i * 37 + index) & 0xff)}
		payloads << p
		dt.put_page(chashes[i], p) or { panic('dt.put_page ${i} failed: ${err}') }
		assert pt.has_offloaded_prefix_page(chashes[i])
	}
	assert !pt.has_offloaded_prefix_page(0)
	assert !pt.has_offloaded_prefix_page(u64(0xdeadbeefcafebabe))

	// Insert all 4 blocks into RadixTree, then evict the 2 tail blocks from VRAM via evict_lru.
	// Now VRAM only has a shallow 2-block prefix (8 tokens), while DiskTier has all 4 blocks (16 tokens).
	mut rt := kv.new_radix_tree()
	rt.insert_prefix(prompt, [1, 2, 3, 4], 4)
	evicted := rt.evict_lru(2)
	assert evicted == [4, 3] || evicted == [3, 4]

	// Without tier awareness, VRAM-only match stops at 8 tokens (shallow VRAM shadows DiskTier!).
	m_vram_only := rt.match_prefix_full(prompt, 4)
	assert m_vram_only.matched_tokens == 8
	assert m_vram_only.page_ids == [1, 2]

	// With explicit match_prefix_with_tiers, deeper DiskTier blocks 2 & 3 are recovered (16 tokens)!
	m_tiered := rt.match_prefix_with_tiers(prompt, 4, &pt)
	assert m_tiered.matched_tokens == 16
	assert m_tiered.page_ids == [1, 2, -1, -1]
	assert m_tiered.offloaded_hashes == [u64(0), 0, chashes[2], chashes[3]]

	// With tier_pt attached on RadixTree, match_prefix_full automatically recovers deeper DiskTier depth.
	rt.tier_pt = &pt
	m_auto := rt.match_prefix_full(prompt, 4)
	assert m_auto.matched_tokens == 16
	assert m_auto.page_ids == [1, 2, -1, -1]
	assert m_auto.offloaded_hashes == [u64(0), 0, chashes[2], chashes[3]]

	// Recovered DiskTier hashes load exact original bytes from PageTable/DiskTier.
	restored, _, disk_hits := pt.load_offloaded_prefix_pages_batch(m_auto.offloaded_hashes[2..])
	assert disk_hits == 2
	assert restored.len == 2
	assert restored[0] == payloads[2]
	assert restored[1] == payloads[3]

	// Multimodal content-hash isolation across VRAM + DiskTier:
	// Identical placeholder tokens with DIFFERENT image content hashes NEVER collide on VRAM or DiskTier.
	mm_prompt := [u32(101), 102, 103, 104, 151655, 151655, 151655, 151655, 201, 202, 203, 204]
	span_a := kv.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x1111222233334444)
	}
	span_b := kv.RadixImageSpan{
		start_pos:  4
		num_tokens: 4
		grid_t:     1
		grid_h:     2
		grid_w:     2
		img_hash:   u64(0x5555666677778888)
	}
	toks_a := kv.build_multimodal_radix_tokens(mm_prompt, [span_a])
	ch_a := kv.compute_block_chained_hashes(toks_a, 4)
	for i := 0; i < 3; i++ {
		dt.put_page(ch_a[i], []u8{len: 128, init: u8(0xa0 + i)}) or { panic(err) }
	}
	mut rt_mm := kv.new_radix_tree()
	rt_mm.tier_pt = &pt
	// Insert only block 0 (shared text prefix) into VRAM; blocks 1..2 live only on DiskTier for image A.
	_, _ = rt_mm.insert_prefix_multimodal(mm_prompt[..4], []kv.RadixImageSpan{}, [7], 4, -1, 0)
	// Same image A recovers full 12 tokens across VRAM + DiskTier.
	m_mm_a := rt_mm.match_prefix_multimodal(mm_prompt, [span_a], 4)
	assert m_mm_a.matched_tokens == 12
	assert m_mm_a.page_ids == [7, -1, -1]
	assert m_mm_a.offloaded_hashes == [u64(0), ch_a[1], ch_a[2]]
	// Different image B (identical placeholder tokens!) stops at block 0 (4 tokens) — ZERO collision!
	m_mm_b := rt_mm.match_prefix_multimodal(mm_prompt, [span_b], 4)
	assert m_mm_b.matched_tokens == 4
	assert m_mm_b.page_ids == [7]
	// Pure text with raw placeholder tokens also stops at block 0 (4 tokens) — ZERO collision!
	m_mm_text := rt_mm.match_prefix_full(mm_prompt, 4)
	assert m_mm_text.matched_tokens == 4
	assert m_mm_text.page_ids == [7]
}
