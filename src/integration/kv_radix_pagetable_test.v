// KV page table, SealKV transitions, radix tree offload/promotion, worth
// eviction, watermarks, cache salt, hibernate, and VRAM arena layout tests.
module integration

import config
import kv.alloc
import kv.codecs
import kv.core
import loader.manifest
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import net.http
import os
import scheduler
import server.http as srv_http
import server.security
import storage
import time
import weight_reader

fn test_pagetable_dynamic_alloc_and_eviction() {
	mut pt := core.new_page_table(6, 4, true, false)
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
	mut pt := core.new_page_table(12, 4, true, false)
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
	mut rt := core.new_radix_tree()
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
	ev1, _ := rt.evict_lru_with_checkpoints(1)
	assert ev1 == [12]
	assert rt.cached_pages() == 2

	// With node_a still pinned and node 10 having a child, no page is evictable.
	ev_none, _ := rt.evict_lru_with_checkpoints(1)
	assert ev_none.len == 0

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
	mut rt := core.new_radix_tree()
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

	mut pt := core.new_page_table(4, 4, true, false)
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
	mut rt := core.new_radix_tree()
	pref_a := [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
	pref_b := [u32(1), 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 93]

	leaf_a := rt.insert_prefix_with_state(pref_a, [1, 2, 3], 4, -1, 0)
	leaf_b := rt.insert_prefix_with_state(pref_b, [1, 2, 4], 4, -1, 0)
	assert leaf_a > 0 && leaf_b > 0
	assert rt.node_chained_hash(0) == 0
	assert rt.node_chained_hash(-1) == 0
	assert rt.node_chained_hash(9999) == 0

	expected_a := core.compute_block_chained_hashes_salted(pref_a, 4, 0)
	expected_b := core.compute_block_chained_hashes_salted(pref_b, 4, 0)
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

	mut pt := core.new_page_table(4, 4, true, false)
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
	results, ram_hits, disk_hits := pt.load_offloaded_prefix_pages_batch([ph1, ph2, ph_missing,
		ph3])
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
	mut pt_fresh := core.new_page_table(4, 4, true, false)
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
	mut rt := core.new_radix_tree()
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

	ev, _ := rt.evict_lru_with_checkpoints(1)
	assert ev == [102], 'expected unhit cold leaf (page 102) to evict before hot leaf (page 101), got ${ev}'
	assert rt.match_prefix_full(hot_branch, 4).matched_tokens == 8

	// 2. Worth-based eviction (evict_vram_lru_to_offload): same guarantee for VRAM->offload.
	mut rt2 := core.new_radix_tree()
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
	t1 := core.hash_image_content_token(h1)
	t2 := core.hash_image_content_token(h2)
	assert (t1 & u32(0x80000000)) != 0
	assert (t2 & u32(0x80000000)) != 0
	assert t1 == (u32(0x80000000) | u32((h1 ^ (h1 >> 32)) & 0x7fffffff))
	assert t1 == core.hash_image_content_token(h1)
	assert t1 != t2
}

// ---- D1-11: Watermark KV-Preserving Compaction + /compact Continuation ----
fn test_d1_11_watermark_compaction_and_idle_continuation() {
	// 1. Quantization math invariant: watermark aligns to LCM/multiple of page_size.
	assert codecs.quantize_watermark_tokens(3500, 2048, 256) == 2048
	assert codecs.quantize_watermark_tokens(4096, 2048, 256) == 4096
	assert codecs.quantize_watermark_tokens(500, 300, 256) == 0 // quantum rounds up to 512

	// 2. Watermark compaction preserves pinned system prefix and recent tail while compacting middle.
	turns := [
		codecs.CompactionTurn{ role: 'system', content: 'sys prompt', tokens: 1024, pinned: true },
		codecs.CompactionTurn{ role: 'user', content: 'turn 1', tokens: 2048 },
		codecs.CompactionTurn{ role: 'assistant', content: 'reply 1', tokens: 2048 },
		codecs.CompactionTurn{ role: 'user', content: 'turn 2', tokens: 2048 },
		codecs.CompactionTurn{ role: 'assistant', content: 'reply 2', tokens: 2048 },
		codecs.CompactionTurn{ role: 'user', content: 'recent u', tokens: 512 },
		codecs.CompactionTurn{ role: 'assistant', content: 'recent a', tokens: 512 },
	]
	cfg := codecs.WatermarkCompactionConfig{
		mode:                  'auto'
		watermark_step_tokens: 2048
		trigger_ratio:         0.80
		target_ratio:          0.50
		keep_recent_turns:     2
		keep_system_prefix:    true
		min_tokens_to_compact: 1024
	}
	// Total = 10240 tokens, max_ctx = 12000 -> 10240 >= 9600 (80% trigger)
	plan := codecs.plan_watermark_compaction(turns, 12000, 256, cfg)
	assert plan.should_compact
	assert plan.drop_start_idx == 1
	assert plan.drop_end_idx > 1 && plan.drop_end_idx <= 5
	assert plan.kept_prefix_tokens == 1024
	assert plan.kv_preserved_prefix_pages == 4 // 1024 / 256 exact KV prefix pages preserved
	assert plan.watermark_tokens % 256 == 0

	compacted := codecs.apply_watermark_compaction(turns, plan, 'Summary of turns 1-2', 32)
	assert compacted[0].role == 'system' && compacted[0].content == 'sys prompt'
	assert compacted[1].content.contains('Summary of turns 1-2')
	assert compacted[compacted.len - 1].content == 'recent a'

	// 3. Negative control: below trigger ratio or mode='off' MUST NOT compact.
	plan_low := codecs.plan_watermark_compaction(turns, 32768, 256, cfg)
	assert !plan_low.should_compact
	assert plan_low.reason == 'below_watermark_trigger'

	mut cfg_off := cfg
	cfg_off.mode = 'off'
	assert !codecs.plan_watermark_compaction(turns, 12000, 256, cfg_off).should_compact

	// 4. Server-side /compact continuation with idle pre-prepared summary reuse.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_seq_len: 12000, page_size: 256 })
	mut pt := core.new_page_table(16, 256, true, false)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{ dry_run: true })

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
	eff_clamped, err_opt := security.clamp_or_reject_context_overflow_with_hook(scheduler.build_compaction_ops_hooks().plan_overflow_recovery, 7500, 2000, 8192, 64, true)
	assert err_opt == none
	assert eff_clamped == 692

	// 2. Exact boundary: prompt=8128, limit=8192 -> remaining=64 == min_reply=64 -> clamps cleanly to 64.
	eff_edge, err_edge := security.clamp_or_reject_context_overflow_with_hook(scheduler.build_compaction_ops_hooks().plan_overflow_recovery, 8128, 512, 8192, 64, false)
	assert err_edge == none
	assert eff_edge == 64

	// 3. Adversarial boundary (remaining=63 < min_reply=64, auto_compact=false) -> HTTP 400 context_length_exceeded + dual hints.
	eff_fail, err_fail := security.clamp_or_reject_context_overflow_with_hook(scheduler.build_compaction_ops_hooks().plan_overflow_recovery, 8129, 512, 8192, 64, false)
	assert eff_fail == 0
	resp_400 := err_fail or { panic('expected HTTP 400 response') }
	assert resp_400.status() == .bad_request
	assert resp_400.body.contains('"code":"context_length_exceeded"')
	assert resp_400.body.contains('prompt is too long')
	assert resp_400.body.contains('exceed_context_size_error')

	// 4. Same boundary with auto_compact=true -> signals needs_compaction (0, none) instead of hard 400.
	plan_ac := codecs.plan_overflow_recovery(8129, 512, 8192, 64, true)
	assert plan_ac.action == .needs_compaction
	eff_ac, err_ac := security.clamp_or_reject_context_overflow_with_hook(scheduler.build_compaction_ops_hooks().plan_overflow_recovery, 8129, 512, 8192, 64, true)
	assert eff_ac == 0 && err_ac == none

	// 5. Hard overflow prompt >= limit with auto_compact=false -> HTTP 400.
	_, err_hard := security.clamp_or_reject_context_overflow_with_hook(scheduler.build_compaction_ops_hooks().plan_overflow_recovery, 8192, 128, 8192, 1, false)
	resp_hard := err_hard or { panic('expected HTTP 400 for prompt >= limit') }
	assert resp_hard.status() == .bad_request
	assert resp_hard.body.contains('context_length_exceeded')
}

// ---- cache_salt + x-es-* Tenant Headers + Multi-Key Tenant Quotas ----
fn test_cache_salt_tenant_headers_and_multi_key_quotas() {
	// 1. Cryptographic namespace isolation: identical base_ns + different cache_salt NEVER collide.
	base_ns := u64(0x123456789abcdef0)
	ns_a := codecs.compute_salted_namespace(base_ns, 'tenant-alpha')
	ns_b := codecs.compute_salted_namespace(base_ns, 'tenant-beta')
	ns_empty := codecs.compute_salted_namespace(base_ns, '')
	assert ns_empty == base_ns
	assert ns_a != base_ns && ns_b != base_ns && ns_a != ns_b
	assert ns_a == codecs.compute_salted_namespace(base_ns, 'tenant-alpha') // deterministic

	// 2. x-es-* header parsing (header overrides body cache_salt, privacy/priority/guest/ttl parsed).
	mut hdr := http.new_header()
	hdr.add_custom('x-es-cache-salt', 'hdr-salt-1') or {}
	hdr.add_custom('x-es-priority', 'interactive') or {}
	hdr.add_custom('x-es-privacy', 'zdr') or {}
	hdr.add_custom('x-es-run-id', 'run-99') or {}
	hdr.add_custom('x-es-ttl-sec', '120') or {}
	hdr.add_custom('x-es-guest', 'true') or {}
	pol := security.parse_tenant_headers(http.Request{ header: hdr }, 'body-salt-ignored')
	assert pol.cache_salt == 'hdr-salt-1'
	assert pol.priority == 'interactive'
	assert pol.privacy_mode == 'zdr' && pol.zdr_no_store
	assert pol.run_id == 'run-99' && pol.ttl_sec == 120 && pol.guest_mode

	// 3. Multi-key quota registry: auth, concurrency cap, rate limit, and cross-tenant isolation.
	mut reg := security.new_multi_key_quota_registry()
	reg.register_key(security.TenantKeyQuota{
		api_key:         'sk-tenant-a'
		tenant_id:       'alpha'
		cache_salt:      'salt-alpha'
		max_concurrency: 2
		rps_limit:       2.0
	})
	reg.register_key(security.TenantKeyQuota{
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
	mut pt := core.new_page_table(16, 4, true, false)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{ dry_run: true })

	// Populate RadixTree + pinned sys stash so peek/release/clear/hibernate operate on live state.
	toks := [u32(10), 20, 30, 40, 50, 60, 70, 80]
	pids := pt.append_tokens_kv(1, toks) or { panic('append failed: ${err}') }
	h.sched.radix_tree.insert_prefix(toks, pids, 4)
	pt.pin_pages(pids)
	_ = pt.stash_pinned_sys('sys', [pids[0]], toks[..4], 0) or { panic('stash_pinned_sys failed: ${err}') }

	// 1a. POST /v1/cache/peek with cache_salt is domain-isolated from unsalted global entries.
	salted_peek_resp := h.handle_cache_peek(http.Request{
		method: .post
		data:   '{"tokens":[10,20,30,40,50,60,70,80,99],"cache_salt":"t1"}'
	})
	assert salted_peek_resp.status() == .ok
	assert salted_peek_resp.body.contains('"matched_tokens":0')
	assert salted_peek_resp.body.contains('"hit_tier":"miss"')
	assert salted_peek_resp.body.contains('"cache_salt_applied":true')

	// 1b. Unsalted POST /v1/cache/peek reports exact VRAM hit, matched_tokens=8, hit_tier="vram", eta_ms.
	peek_resp := h.handle_cache_peek(http.Request{
		method: .post
		data:   '{"tokens":[10,20,30,40,50,60,70,80,99]}'
	})
	assert peek_resp.status() == .ok
	assert peek_resp.body.contains('"matched_tokens":8')
	assert peek_resp.body.contains('"hit_tier":"vram"')
	assert peek_resp.body.contains('"vram_pages":2')
	assert peek_resp.body.contains('"cache_salt_applied":false')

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
	mut eph := security.ephemeral_run_cache(h.security_st)
	_ = eph.put_at('run-d117-x', 'sec'.bytes(), 't1', 'payload-bytes'.bytes(), 60, false,
		i64(time.sys_mono_now())) or {
		panic('ephemeral put failed: ${err}')
	}
	del_resp := h.handle_cache_run(http.Request{ method: .delete }, 'run-d117-x')
	assert del_resp.status() == .ok
	assert del_resp.body.contains('"fenced":true')
	assert del_resp.body.contains('"erased":true')
	// Adversarial: late write to fenced run MUST fail.
	mut late_failed := false
	_ = eph.put_at('run-d117-x', 'sec'.bytes(), 't1', 'late'.bytes(), 60, false,
		i64(time.sys_mono_now())) or {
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

fn test_cache_release_and_clear_evict_checkpoints_and_host_pool() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'qwen4-test'
		kv_codec:    'nvfp4'
		page_size:   4
	})
	mut pt := core.new_page_table(8, 4, true, false)
	pt.configure_host_kv(64, 4)
	defer {
		pt.close_pools()
	}
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run:    true
		cache_mode: 'NVFP4'
	})
	h.sched.gdn_milestones.configure_slabs(4, 64, 32)
	defer {
		h.sched.gdn_milestones.free_slabs()
	}
	ph := u64(0xbeef1234)
	pt.store_offloaded_prefix_page(ph, []u8{len: 64, init: u8(0x33)}) or { panic(err) }
	assert pt.has_offloaded_prefix_page(ph)
	assert pt.host_kv_pool.pages.len == 1

	p0 := pt.alloc_page(false) or { panic(err) }
	p1 := pt.alloc_page(false) or { panic(err) }
	_ = h.sched.gdn_milestones.alloc_slot(10, 4, [i64(1)], 1) or { panic('alloc ckpt 10') }
	_ = h.sched.gdn_milestones.alloc_slot(11, 8, [i64(2)], 2) or { panic('alloc ckpt 11') }
	parent_idx := h.sched.radix_tree.insert_prefix_with_state([u32(1), 2, 3, 4], [p0], 4, 10, 0)
	leaf_idx := h.sched.radix_tree.insert_prefix_with_state([u32(1), 2, 3, 4, 5, 6, 7, 8],
		[p0, p1], 4, 11, 0)
	assert parent_idx > 0 && leaf_idx > 0

	// /v1/cache/release evicts leaf, frees its GDN checkpoint, and updates parent heap accounting.
	rel_resp := h.handle_cache_release(http.Request{ method: .post, data: '{"evict_pages":1}' })
	assert rel_resp.status() == .ok
	assert rel_resp.body.contains('"released_pages":1')
	assert !h.sched.gdn_milestones.contains(11)
	assert h.sched.gdn_milestones.contains(10)
	assert h.sched.radix_tree.nodes[parent_idx].vram_child_count == 0
	assert !h.sched.radix_tree.nodes[leaf_idx].alive

	// Add an offloaded radix link (page_id < 0 && offloaded_phash != 0) with a GDN milestone.
	_ = h.sched.gdn_milestones.alloc_slot(12, 12, [i64(3)], 3) or { panic('alloc ckpt 12') }
	off_idx := h.sched.radix_tree.insert_prefix_with_state([u32(9), 10, 11, 12], [p1], 4, 12, 0)
	assert off_idx > 0
	off_v := h.sched.radix_tree.evict_vram_lru_to_offload(1, fn [ph] (idx int, bh u64) u64 {
		_ = idx
		_ = bh
		return ph
	})
	assert off_v.len == 1
	assert off_v[0].node_idx == off_idx
	assert h.sched.radix_tree.nodes[off_idx].page_id < 0
	assert h.sched.radix_tree.nodes[off_idx].offloaded_phash == ph

	// /v1/cache/clear removes HostKvStreamPool pages, offloaded radix links, and GDN checkpoints.
	clr_resp := h.handle_cache_clear(http.Request{ method: .post, data: '{"include_pinned":false}' })
	assert clr_resp.status() == .ok
	assert !pt.has_offloaded_prefix_page(ph)
	assert pt.host_kv_pool.pages.len == 0
	assert pt.host_kv_pool.used_host_bytes == 0
	assert !h.sched.gdn_milestones.contains(10)
	assert !h.sched.gdn_milestones.contains(12)
	assert h.sched.radix_tree.cached_pages() == 0
	assert !h.sched.radix_tree.nodes[off_idx].alive
	assert h.sched.radix_tree.nodes[off_idx].offloaded_phash == 0
}

// ---- D1-18: Cryptographic /v1/replica/identity & Two-Phase /ping vs /health ----
fn test_d1_18_replica_identity_crypto_proof_and_two_phase_readiness() {
	mut cs1 := config.new_config_store(config.RuntimeConfig{ served_name: 'qwen4-test', kv_codec: 'nvfp4', page_size: 256 })
	mut pt1 := core.new_page_table(8, 256, true, false)
	mut h1 := srv_http.new_handler(mut cs1, mut pt1, srv_http.ServerOptions{ dry_run: true, cache_mode: 'NVFP4' })

	mut cs2 := config.new_config_store(config.RuntimeConfig{ served_name: 'qwen4-test', kv_codec: 'nvfp4', page_size: 256 })
	mut pt2 := core.new_page_table(8, 256, true, false)
	mut h2 := srv_http.new_handler(mut cs2, mut pt2, srv_http.ServerOptions{ dry_run: true, cache_mode: 'NVFP4' })

	// 1. Identical replicas produce identical 64-hex-char SHA-256 equivalence proofs.
	p1 := security.compute_replica_identity_proof_with_cache(mut h1.security_st.replica_cache, cs1.snapshot(), h1.namespace_hash, h1.opts.cache_mode, '', 0, 0, 0, 0)
	p2 := security.compute_replica_identity_proof_with_cache(mut h2.security_st.replica_cache, cs2.snapshot(), h2.namespace_hash, h2.opts.cache_mode, '', 0, 0, 0, 0)
	assert p1.code_sha256.len == 64 && p1.weights_sha256.len == 64
	assert p1.tokenizer_probe_sha256.len == 64 && p1.equivalence_sha256.len == 64
	assert p1.equivalence_sha256 == p2.equivalence_sha256

	// 2. Negative control (sabotage): changing kv_codec or served_name MUST change equivalence_sha256.
	mut cs3 := config.new_config_store(config.RuntimeConfig{ served_name: 'qwen4-test', kv_codec: 'fp16', page_size: 256 })
	mut pt3 := core.new_page_table(8, 256, true, false)
	mut h3 := srv_http.new_handler(mut cs3, mut pt3, srv_http.ServerOptions{ dry_run: true, cache_mode: 'NVFP4' })
	p3 := security.compute_replica_identity_proof_with_cache(mut h3.security_st.replica_cache, cs3.snapshot(), h3.namespace_hash, h3.opts.cache_mode, '', 0, 0, 0, 0)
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
	mut pt_unready := core.new_page_table(4, 256, true, false)
	mut h_unready := srv_http.new_handler(mut cs_unready, mut pt_unready, srv_http.ServerOptions{ dry_run: false })
	ping_boot := h_unready.handle_ping(http.Request{ method: .get })
	health_boot := h_unready.handle_health_readiness(http.Request{ method: .get })
	assert ping_boot.status() == .ok && ping_boot.body.contains('"decode_ready":false')
	assert health_boot.status() == .service_unavailable && health_boot.body.contains('"status":"not_ready"')
}

// ---- D7-05: Post-Decode KV Snapshotting + shouldKeepDecoded Hygiene + Post-[DONE] Copy ----
fn test_d7_05_post_decode_snapshot_hygiene_and_post_done_copy() {
	// 1. Hygiene gate rejects forced_intervention, truncation, loop_detected, error, ZDR, and too-short decodes.
	assert !alloc.should_keep_decoded(alloc.DecodeHygieneInput{ finish_reason: 'stop', forced_intervention: true, decoded_tokens: 64 }).keep
	assert !alloc.should_keep_decoded(alloc.DecodeHygieneInput{ finish_reason: 'length', decoded_tokens: 64 }).keep
	assert !alloc.should_keep_decoded(alloc.DecodeHygieneInput{ finish_reason: 'stop', truncated: true, decoded_tokens: 64 }).keep
	assert !alloc.should_keep_decoded(alloc.DecodeHygieneInput{ finish_reason: 'stop', loop_detected: true, decoded_tokens: 64 }).keep
	assert !alloc.should_keep_decoded(alloc.DecodeHygieneInput{ finish_reason: 'stop', zero_data_retention: true, decoded_tokens: 64 }).keep
	assert !alloc.should_keep_decoded(alloc.DecodeHygieneInput{ finish_reason: 'stop', decoded_tokens: 4, min_keep_tokens: 16 }).keep

	// 2. Clean completion passes hygiene gate.
	ok_v := alloc.should_keep_decoded(alloc.DecodeHygieneInput{ finish_reason: 'stop', decoded_tokens: 32, min_keep_tokens: 16 })
	assert ok_v.keep && ok_v.reason == 'hygiene_passed'

	// 3. Deferred post-[DONE] copy queue rejects poisoned snapshot, accepts clean snapshot, and commits only on drain.
	mut q := alloc.new_deferred_done_copy_queue()
	mut chats := alloc.new_host_chats_pool(4)
	mut rt := core.new_radix_tree()

	v_bad := q.enqueue_post_done_copy(alloc.PostDecodeSnapshot{
		chat_id:         'chat-poison'
		full_tokens:     [u32(1), 2, 3, 4]
		page_ids:        [1]
		gdn_state_bytes: [u8(1), 2, 3, 4]
		hygiene:         alloc.DecodeHygieneInput{ finish_reason: 'stop', forced_intervention: true, decoded_tokens: 32 }
	})
	assert !v_bad.keep && q.rejected_hygiene == 1 && q.pending.len == 0

	v_good := q.enqueue_post_done_copy(alloc.PostDecodeSnapshot{
		chat_id:         'chat-clean'
		full_tokens:     [u32(10), 11, 12, 13, 14, 15, 16, 17]
		page_ids:        [5, 6]
		gdn_state_bytes: [u8(9), 8, 7, 6]
		indexer_bytes:   [u8(1), 2]
		hygiene:         alloc.DecodeHygieneInput{ finish_reason: 'stop', decoded_tokens: 32 }
	})
	assert v_good.keep && q.pending.len == 1
	// Before [DONE] drain, HostChatsPool and RadixTree MUST NOT yet have the snapshot.
	assert chats.len() == 0 && rt.cached_pages() == 0

	committed := core.drain_post_done_copies(mut q, mut chats, mut rt, 4)
	assert committed == 1 && q.committed_count == 1 && q.bytes_copied == 6 && q.pending.len == 0
	assert chats.len() == 1 && rt.cached_pages() == 2
	m := rt.match_prefix_full([u32(10), 11, 12, 13, 14, 15, 16, 17], 4)
	assert m.matched_tokens == 8 && m.page_ids == [5, 6]
}

// ---- D7-06: Automatic Guest-Mode Shield & Pinned Sys Stash ----
fn test_d7_06_auto_guest_mode_shield_and_pinned_sys_stash() {
	// 1. Short (<= 4K) side-request while long (> 4K) session is resident triggers guest mode automatically.
	assert core.should_run_as_guest(core.GuestModeTriggerInput{
		prompt_tokens:          512
		active_resident_tokens: 32768
	})
	// Negative control: long request (> 4K) does NOT trigger guest mode; short request on empty box does NOT trigger.
	assert !core.should_run_as_guest(core.GuestModeTriggerInput{
		prompt_tokens:          8192
		active_resident_tokens: 32768
	})
	assert !core.should_run_as_guest(core.GuestModeTriggerInput{
		prompt_tokens:          512
		active_resident_tokens: 1024
	})
	assert core.should_run_as_guest(core.GuestModeTriggerInput{
		prompt_tokens:    256
		is_utility_route: true
	})

	// 2. Pinned sys stash protects pages from find_cold_vram_page and evict_lru_to_ram.
	mut pt := core.new_page_table(8, 4, true, false)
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
	mut cache := codecs.new_ephemeral_run_cache(1024 * 1024, 60)
	defer {
		cache.close()
	}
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
	run1 := cache.entries['run-1'] or { panic('missing run-1') }
	if run1.ct_mmap != unsafe { nil } && run1.ct_len > 0 {
		mut stored_ct := []u8{len: run1.ct_len}
		unsafe {
			p := &u8(run1.ct_mmap)
			for i := 0; i < run1.ct_len; i++ {
				stored_ct[i] = p[i]
			}
		}
		assert stored_ct != payload
		assert run1.ciphertext.len == 0
	} else {
		assert run1.ciphertext != payload
	}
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
	if run1.ct_mmap != unsafe { nil } && run1.ct_len > 0 {
		unsafe {
			mut p := &u8(run1.ct_mmap)
			*p ^= u8(0x01)
		}
	} else {
		mut e := cache.entries['run-1'] or { panic('missing run-1') }
		e.ciphertext[0] ^= u8(0x01)
	}
	mut tampered_rejected := false
	_ = cache.get_at('run-1', secret, 'tenant-a', t0 + 1_000_000_000) or {
		tampered_rejected = true
		[]u8{}
	}
	assert tampered_rejected
	// Restore bit so TTL test can check expiry.
	if run1.ct_mmap != unsafe { nil } && run1.ct_len > 0 {
		unsafe {
			mut p := &u8(run1.ct_mmap)
			*p ^= u8(0x01)
		}
	} else {
		mut e := cache.entries['run-1'] or { panic('missing run-1') }
		e.ciphertext[0] ^= u8(0x01)
	}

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
	v_deep_cold := core.compute_prefix_value_per_byte(0, 256, 262144, 4, false)
	v_deep_hot := core.compute_prefix_value_per_byte(5, 256, 262144, 4, false)
	v_user_branch := core.compute_prefix_value_per_byte(0, 256, 262144, 4, true)
	v_shallow := core.compute_prefix_value_per_byte(0, 256, 262144, 1, false)
	assert v_deep_hot > v_deep_cold
	assert v_user_branch > v_deep_cold
	assert v_shallow > v_deep_cold

	// 2. RadixTree value-per-byte eviction spares user_branch and shallow root leaves over deep non-user leaves.
	mut rt := core.new_radix_tree()
	// Branch A (user_branch, depth 2): [1..4, 10..13] -> pages [100, 101]
	ub_leaf := rt.insert_prefix_with_state([u32(1), 2, 3, 4, 10, 11, 12, 13], [100, 101], 4, -1, 0)
	// Branch B (normal deep branch, depth 2): [1..4, 20..23] -> pages [100, 102]
	norm_leaf := rt.insert_prefix_with_state([u32(1), 2, 3, 4, 20, 21, 22, 23], [100, 102], 4, -1, 0)
	// Shallow root-only branch (depth 1): [90..93] -> page [103]
	shallow_leaf := rt.insert_prefix_with_state([u32(90), 91, 92, 93], [103], 4, -1, 0)
	assert ub_leaf > 0 && norm_leaf > 0 && shallow_leaf > 0

	mut ub_map := map[int]bool{}
	ub_map[ub_leaf] = true
	policy := core.PrefixEvictPolicy{
		bytes_per_page:          262144
		break_even_min_tokens:   64
		spare_user_branch_depth: 1
		os_ram_floor_bytes:      1024 * 1024
	}

	// Evict 1 page: MUST evict norm_leaf (102), sparing both user_branch (101) and shallow root (103)!
	ev1, _ := rt.evict_value_per_byte_with_checkpoints(1, policy, ub_map)
	assert ev1 == [102]
	assert rt.nodes[ub_leaf].alive && rt.nodes[shallow_leaf].alive

	// 3. Break-even threshold check.
	mut pt := core.new_page_table(8, 4, true, false)
	pt.max_ram_bytes = 1024 * 1024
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
	plan_on := infra.plan_uva_embed_offload(151936, 2048, 2, u64(2) << 30, u64(2) << 30)
	assert plan_on.use_uva
	assert plan_on.vram_freed_bytes == u64(151936) * 2048 * 2
	plan_off := infra.plan_uva_embed_offload(151936, 2048, 2, u64(24) << 30, u64(2) << 30)
	assert !plan_off.use_uva && plan_off.vram_freed_bytes == 0

	// 2. HostEmbedTable UVA/pinned row write & gather exactness + bounds sabotage.
	mut tbl := infra.new_host_embed_table_uva(16, 8, 2, true, false) or {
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
	mut bank := infra.new_moe_managed_bank(infra.MoeManagedConfig{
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
	reord := infra.build_reordered_nvfp4_experts(counts, 2) or {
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
	m_wr := weight_reader.write_q4bin_image(tmp_path, [
		weight_reader.Q4BinTensorInput{
			name:  'layers.0.q_proj'
			dtype: 'NVFP4'
			shape: [
				i64(64),
				64,
			]
			data:  w0
		},
		weight_reader.Q4BinTensorInput{ name: 'layers.0.norm', dtype: 'F16', shape: [i64(64)], data: w1 },
	]) or { panic('write_q4bin_image failed: ${err}') }
	assert m_wr.entries['layers.0.q_proj'].data_offset % weight_reader.q4bin_align == 0
	assert m_wr.entries['layers.0.norm'].data_offset % weight_reader.q4bin_align == 0

	m_rd := weight_reader.open_q4bin_image(tmp_path) or { panic('open_q4bin_image failed: ${err}') }
	assert m_rd.fingerprint_hex == m_wr.fingerprint_hex
	got0 := weight_reader.read_q4bin_tensor_o_direct(m_rd, 'layers.0.q_proj') or {
		panic('read_q4bin_tensor_o_direct failed: ${err}')
	}
	assert got0 == w0

	// Sabotage proof: flip 1 byte in tensor payload -> CRC32C mismatch MUST reject!
	mut raw_file := os.read_bytes(tmp_path) or { panic('read tmp_path failed') }
	off0 := int(m_rd.entries['layers.0.q_proj'].data_offset)
	raw_file[off0 + 17] ^= u8(0x01)
	os.write_file_array(tmp_path, raw_file) or { panic('rewrite sabotaged q4bin failed') }
	if _ := weight_reader.read_q4bin_tensor_o_direct(m_rd, 'layers.0.q_proj') {
		assert false, 'sabotaged q4bin tensor payload MUST fail CRC32C check'
	}

	// Weight-keeper SCM_RIGHTS header & registry round-trip + invalid-fd sabotage.
	mut reg := manifest.new_weight_keeper_registry()
	h := manifest.WeightKeeperHandle{
		model_fingerprint: m_wr.fingerprint_hex
		vmm_fd:            7
		total_bytes:       m_wr.total_bytes
		num_tensors:       2
		generation:        3
	}
	reg.register_handle(h) or { panic('register_handle failed: ${err}') }
	warm := reg.acquire_warm(m_wr.fingerprint_hex) or { panic('expected warm keeper hit') }
	assert warm.vmm_fd == 7 && reg.hits == 1
	hdr_bytes := manifest.encode_scm_rights_header(h)
	dec := manifest.decode_scm_rights_header(hdr_bytes, 11) or { panic('decode_scm_rights_header failed: ${err}') }
	assert dec.vmm_fd == 11 && dec.model_fingerprint == m_wr.fingerprint_hex
	if _ := manifest.decode_scm_rights_header(hdr_bytes, -1) {
		assert false, 'negative SCM_RIGHTS fd must fail'
	}
}

fn test_d4_13_two_pass_vram_arena_and_chunked_weight_arena() {
	// 1. Two-pass VRAMArena: exact measure -> single bind -> assert_exact_fill().
	mut va := q4rt.new_two_pass_vram_arena()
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
	mut wa := q4rt.new_chunked_weight_arena(q4rt.default_weight_arena_chunk_bytes, true)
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
