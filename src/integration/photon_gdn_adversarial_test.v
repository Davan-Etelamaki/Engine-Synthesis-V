// Scope: Adversarial boundary tests for PHOTON chunking, GDN delta logs, and milestone spill/restore.
// Targets: non-16 boundaries, rewind invalidation, staged verify rollback, slot takeover, and response cache.
// Invariants: clean overflow handling, transparent disk restore, and strict out-of-range index guards.
module integration

import kv.codecs
import kv.core
import kv.gdn
import os
import storage

fn test_photon_non16_chunk_boundaries_and_prefill_compression() {
	cfg := codecs.PhotonConfig{
		enabled:               true
		l0_window_tokens:      16
		l1_chunk_size:         16
		l2_chunk_size:         4
		recursive_coarse_only: true
		tail_window:           0
		compress_stride:       16
		compress_after_layer:  8
	}

	// Prefill compression thresholds at non-16 boundaries: 15, 16, 17, 31, 32, 33
	assert !cfg.should_compress_prefill(0)
	assert !cfg.should_compress_prefill(15)
	assert cfg.should_compress_prefill(16)
	assert cfg.should_compress_prefill(17)
	assert cfg.compressed_row_count(15) == 15
	assert cfg.compressed_row_count(16) == 1
	assert cfg.compressed_row_count(17) == 2
	assert cfg.compressed_row_count(31) == 2
	assert cfg.compressed_row_count(32) == 2
	assert cfg.compressed_row_count(33) == 3

	// Layer boundary
	assert !cfg.should_compress_at_layer(7, 32)
	assert cfg.should_compress_at_layer(8, 32)
	assert !cfg.should_compress_at_layer(8, 15)

	// Hierarchy advance across non-16 boundaries (l0=16, l1_cs=16, l2_cs=4)
	mut h := codecs.new_photon_hierarchy(cfg)
	h.advance(15)
	assert h.total_tokens == 15
	assert h.l1_tokens == 0
	assert h.effective_decode_kv_tokens() == 15

	h.advance(1) // 16 == l0_window
	assert h.l1_tokens == 0
	assert h.effective_decode_kv_tokens() == 16

	h.advance(15) // 31 -> overflow 15 (< 16)
	assert h.l1_tokens == 0
	assert h.effective_decode_kv_tokens() == 16

	h.advance(1) // 32 -> overflow 16 -> 1 L1 chunk
	assert h.l1_tokens == 1
	assert h.l2_tokens == 0
	assert h.effective_decode_kv_tokens() == 17

	h.advance(1) // 33 -> overflow 17 -> still 1 full L1 chunk
	assert h.l1_tokens == 1
	assert h.effective_decode_kv_tokens() == 17

	// Advance into L2 regime: l0(16) + 5*16 = 96 -> l1=5, l2=1 (5/4), rem=1 -> coarse = 1 + 1 = 2
	h.advance(63) // total = 96
	assert h.total_tokens == 96
	assert h.l1_tokens == 5
	assert h.l2_tokens == 1
	assert h.effective_decode_kv_tokens() == 18
	assert h.bandwidth_savings_ratio() > f32(5.0)

	// recursive_coarse_only = false uses l1_tokens directly (16 + 5 = 21)
	h.cfg.recursive_coarse_only = false
	assert h.effective_decode_kv_tokens() == 21
}

fn test_photon_reset_rewind_and_disabled_invalidation() {
	mut h := codecs.new_photon_hierarchy(codecs.PhotonConfig{
		enabled:          true
		l0_window_tokens: 16
		l1_chunk_size:    16
		l2_chunk_size:    4
	})

	// Zero/negative advance and rewind are safe no-ops
	h.advance(0)
	h.advance(-10)
	h.rewind(0)
	h.rewind(-5)
	assert h.total_tokens == 0
	assert h.bandwidth_savings_ratio() == f32(1.0)

	h.advance(96) // l1=5, l2=1
	assert h.l1_tokens == 5
	assert h.l2_tokens == 1

	// Rewind across L2 boundary (96 - 32 = 64 -> overflow=48 -> l1=3, l2=0)
	h.rewind(32)
	assert h.total_tokens == 64
	assert h.l1_tokens == 3
	assert h.l2_tokens == 0

	// Rewind past total_tokens resets cleanly
	h.rewind(999)
	assert h.total_tokens == 0
	assert h.l1_tokens == 0
	assert h.l2_tokens == 0

	// Explicit reset invalidation
	h.advance(48)
	h.reset()
	assert h.total_tokens == 0
	assert h.l1_tokens == 0
	assert h.l2_tokens == 0

	// Disabled hierarchy never compresses
	mut disabled := codecs.new_photon_hierarchy(codecs.PhotonConfig{
		enabled: false
	})
	disabled.advance(4096)
	assert !disabled.should_compress_prefill(4096)
	assert disabled.cfg.compressed_row_count(4096) == 4096
	assert disabled.l1_tokens == 0
	assert disabled.l2_tokens == 0
	assert disabled.effective_decode_kv_tokens() == 4096
}

fn test_gdn_staged_verify_partial_accept_rollback_commit_cycle() {
	mut slot := gdn.new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	assert slot.staged_mode
	assert slot.base_seq_pos == 0

	// Stage 4 speculative tokens -> partial accept 2 via rewind(2)
	slot.stage_begin()
	slot.advance_tokens([u32(1), 2, 3, 4])
	assert slot.base_seq_pos == 0
	assert slot.stage_tok_count == 4
	pos1 := slot.rewind(2) or { panic('unexpected rewind error: ${err}') }
	assert pos1 == 2
	assert !slot.staged_active
	assert slot.stage_tok_count == 0

	// Snapshot committed state before next speculative cycle
	conv_snap := slot.conv_state.clone()
	ssm_snap := slot.ssm_state.clone()
	slot.stash_checkpoint(100)

	// Stage 3 tokens -> full discard (rollback) -> committed base must be untouched
	slot.stage_begin()
	slot.advance_tokens([u32(5), 6, 7])
	assert slot.staged_active
	slot.stage_discard()
	assert !slot.staged_active
	assert slot.base_seq_pos == 2
	assert slot.conv_state == conv_snap
	assert slot.ssm_state == ssm_snap

	// Stage 2 tokens -> full commit -> base advances to 4 and state mutates
	slot.stage_begin()
	slot.advance_tokens([u32(8), 9])
	slot.stage_commit(2)
	assert slot.base_seq_pos == 4
	assert slot.conv_state != conv_snap

	// Restore stashed checkpoint -> returns exactly to seq_pos=2 state
	slot.restore_checkpoint(100) or { panic('restore_checkpoint failed: ${err}') }
	assert slot.base_seq_pos == 2
	assert slot.conv_state == conv_snap
	assert slot.ssm_state == ssm_snap

	// Unknown checkpoint must error
	mut unknown_err := false
	slot.restore_checkpoint(999) or { unknown_err = true }
	assert unknown_err
}

fn test_gdn_delta_log_overflow_beyond_window() {
	mut mgr := gdn.new_gdn_state_manager(2, 16, false) // non-staged mode tracks 64-entry history
	sid := mgr.alloc_slot() or { panic('alloc_slot failed: ${err}') }

	// Advance 100 tokens -> exceeds 64-entry history window
	mut toks := []u32{len: 100, init: u32(index + 1)}
	mgr.slots[sid].advance_tokens(toks)
	assert mgr.slots[sid].base_seq_pos == 100
	assert mgr.slots[sid].history.len == 64

	// Rewind within 64-token window (10 tokens back to pos 90) succeeds
	pos_ok := gdn_mgr_rewind(mut mgr, sid, 10) or { panic('in-window rewind failed: ${err}') }
	assert pos_ok == 90

	// Rewind beyond the 64-entry history window (e.g., to pos 20) must error instead of silently corrupting state
	mut overflow_err := false
	_ := gdn_mgr_rewind(mut mgr, sid, 70) or {
		overflow_err = true
		-1
	}
	assert overflow_err
	assert mgr.slots[sid].base_seq_pos == 90

	// Full rewind to pos 0 always succeeds and zeroes state
	pos_zero := gdn_mgr_rewind(mut mgr, sid, 90) or { panic('rewind to 0 failed: ${err}') }
	assert pos_zero == 0
	for v in mgr.slots[sid].conv_state {
		assert v == f32(0)
	}
	for v in mgr.slots[sid].ssm_state {
		assert v == f32(0)
	}

	// Negative rewind or rewind past base_seq_pos must error
	mut neg_err := false
	_ := gdn_mgr_rewind(mut mgr, sid, -1) or {
		neg_err = true
		-1
	}
	assert neg_err

	mut past_err := false
	_ := gdn_mgr_rewind(mut mgr, sid, 1) or {
		past_err = true
		-1
	}
	assert past_err
}

fn test_gdn_slot_manager_takeover_and_out_of_range_guards() {
	// Negative max_slots must clamp safely
	mut neg_mgr := gdn.new_gdn_state_manager(-4, 0, true)
	assert neg_mgr.max_slots - neg_mgr.free_ids.len == 0

	mut mgr := gdn.new_gdn_state_manager(2, 16, true)
	s0 := mgr.alloc_slot() or { panic(err) }
	s1 := mgr.alloc_slot() or { panic(err) }
	// 3rd alloc must fail cleanly when free_ids is exhausted (never exceed max_slots)
	mut exhausted := false
	_ := mgr.alloc_slot() or {
		exhausted = true
		-1
	}
	assert exhausted
	assert mgr.max_slots == 2
	assert mgr.max_slots - mgr.free_ids.len == 2

	// Mutate slot s0, free it, then take it over with a fresh allocation -> state must be zeroed
	gdn_mgr_stage_begin(mut mgr, s0) or { panic(err) }
	mgr.slots[s0].advance_tokens([u32(3), 4, 5])
	mgr.stage_commit(s0, 3) or { panic(err) }
	gdn_mgr_stash_checkpoint(mut mgr, s0, 7) or { panic(err) }
	mgr.free_slot(s0) or { panic(err) }

	s0_reused := mgr.alloc_slot() or { panic(err) }
	assert s0_reused == s0
	assert mgr.slots[s0_reused].base_seq_pos == 0
	assert mgr.slots[s0_reused].checkpoints.len == 0
	for v in mgr.slots[s0_reused].conv_state {
		assert v == f32(0)
	}

	// Out-of-range and freed slot IDs must return errors cleanly
	mgr.free_slot(s1) or { panic(err) }
	for bad_id in [-1, 999, s1] {
		mut e1 := false
		gdn_mgr_stage_begin(mut mgr, bad_id) or { e1 = true }
		assert e1
		mut e2 := false
		mgr.stage_commit(bad_id, 1) or { e2 = true }
		assert e2
		mut e3 := false
		mgr.stage_discard(bad_id) or { e3 = true }
		assert e3
		mut e4 := false
		_ := gdn_mgr_rewind(mut mgr, bad_id, 1) or {
			e4 = true
			-1
		}
		assert e4
		mut e5 := false
		gdn_mgr_stash_checkpoint(mut mgr, bad_id, 1) or { e5 = true }
		assert e5
	}
	mut bad_free := false
	mgr.free_slot(-1) or { bad_free = true }
	assert bad_free

	// Zero-length state buffers must not panic with division by zero in advance_tokens
	mut empty_slot := gdn.GdnSlotState{
		staged_mode:   true
		staged_active: true
	}
	empty_slot.advance_tokens([u32(1), 2, 3])
	mut empty_nonstaged := gdn.GdnSlotState{
		staged_mode: false
	}
	empty_nonstaged.advance_tokens([u32(1), 2, 3])
}

fn test_gdn_milestone_cache_eviction() {
	// GdnMilestoneCache ring wrap-around & LRU slab eviction
	mut mc := gdn.new_gdn_milestone_cache(2)
	id1 := mc.save([f32(1.0)], [f32(2.0)], 10)
	id2 := mc.save([f32(3.0)], [f32(4.0)], 20)
	id3 := mc.save([f32(5.0)], [f32(6.0)], 30)
	assert !mc.contains(id1) // evicted by ring wrap
	assert mc.contains(id2)
	assert mc.contains(id3)
	assert mc.resident == 2

	// Negative ckpt_id rejected
	assert mc.save_with_id(-1, [f32(0)], [f32(0)], 0, unsafe { nil }, false) == -1
	assert mc.alloc_slot(-1, 0, []i64{}, 0) == none

	// Slab LRU eviction
	mc.configure_slabs(2, 64, 32)
	_ = mc.alloc_slot(10, 100, [i64(1)], 4) or { panic('alloc slab 10 failed') }
	_ = mc.alloc_slot(20, 200, [i64(2)], 8) or { panic('alloc slab 20 failed') }
	// count() includes both ring (id2, id3) and slab (10, 20) entries
	assert mc.count() == 4
	_ = mc.alloc_slot(30, 300, [i64(3)], 12) or { panic('alloc slab 30 failed') }
	assert mc.drain_evicted_ckpts() == [10]
	assert mc.get_slot(10) == none
	assert mc.get_slot(30) != none
	mc.evict_slot(20)
	assert mc.get_slot(20) == none
	mc.evict_slot(id2)
	assert !mc.contains(id2)
	mc.free_slabs()
	assert mc.count() == 1
	mc.evict_slot(id3)
	assert mc.count() == 0
}

fn test_gdn_milestone_cache_disk_spill_and_transparent_restore() {
	tmp_dir := os.join_path(os.temp_dir(), 'gdn_milestone_disk_spill_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}

	mut mc := gdn.new_gdn_milestone_cache(4)
	mc.attach_disk_tier(&dt)
	mc.configure_slabs(2, 64, 32)
	defer {
		mc.free_slabs()
	}

	// Populate slab 10 and slab 20 with distinct deterministic byte patterns.
	mut s10 := mc.alloc_slot(10, 100, [i64(11), 22, 33], 4) or { panic('alloc slab 10 failed') }
	mut gdn10 := []u8{len: 64, init: u8((index * 3 + 1) & 0xff)}
	mut ple10 := []u8{len: 32, init: u8((index * 5 + 9) & 0xff)}
	unsafe {
		C.memcpy(s10.gdn_ptr, gdn10.data, 64)
		C.memcpy(s10.ple_ptr, ple10.data, 32)
	}

	mut s20 := mc.alloc_slot(20, 200, [i64(44), 55], 8) or { panic('alloc slab 20 failed') }
	mut gdn20 := []u8{len: 64, init: u8((index * 7 + 13) & 0xff)}
	mut ple20 := []u8{len: 32, init: u8((index * 11 + 17) & 0xff)}
	unsafe {
		C.memcpy(s20.gdn_ptr, gdn20.data, 64)
		C.memcpy(s20.ple_ptr, ple20.data, 32)
	}

	// Allocate slab 30: LRU evicts slab 10 and spills it to DiskTier.
	_ = mc.alloc_slot(30, 300, [i64(66)], 12) or { panic('alloc slab 30 failed') }
	assert mc.drain_evicted_ckpts() == [10]
	assert 10 in mc.disk_ckpts
	assert 10 !in mc.slab_id_to_idx

	// Transparently restore slab 10 from DiskTier via get_slot(10).
	r10 := mc.get_slot(10) or { panic('expected transparent disk restore for ckpt 10') }
	assert r10.id == 10
	assert r10.seq_len == 100
	assert r10.photon_coarse_len == 4
	assert r10.slot_id_hist == [i64(11), 22, 33]
	mut got_gdn10 := []u8{len: 64}
	mut got_ple10 := []u8{len: 32}
	unsafe {
		C.memcpy(got_gdn10.data, r10.gdn_ptr, 64)
		C.memcpy(got_ple10.data, r10.ple_ptr, 32)
	}
	assert got_gdn10 == gdn10
	assert got_ple10 == ple10

	// Restoring slab 10 evicted slab 20 to DiskTier; verify slab 20 also restores cleanly.
	assert 20 in mc.disk_ckpts
	r20 := mc.get_slot(20) or { panic('expected transparent disk restore for ckpt 20') }
	assert r20.id == 20
	assert r20.seq_len == 200
	assert r20.photon_coarse_len == 8
	assert r20.slot_id_hist == [i64(44), 55]
	mut got_gdn20 := []u8{len: 64}
	mut got_ple20 := []u8{len: 32}
	unsafe {
		C.memcpy(got_gdn20.data, r20.gdn_ptr, 64)
		C.memcpy(got_ple20.data, r20.ple_ptr, 32)
	}
	assert got_gdn20 == gdn20
	assert got_ple20 == ple20
}

fn test_d7_12_gdn_domains_and_recurrent_tape() {
	// 1. Typed multi-domain KV history (Token/Window/Block/Shared).
	mut hist := gdn.new_typed_kv_history()
	hist.put(gdn.KvDomainEntry{ domain: .token, key: 1, start_pos: 0, end_pos: 16, pinned: false })
	hist.put(gdn.KvDomainEntry{ domain: .token, key: 2, start_pos: 16, end_pos: 32, pinned: true })
	hist.put(gdn.KvDomainEntry{ domain: .shared, key: 3, start_pos: 0, end_pos: 64, pinned: true })
	hist.put(gdn.KvDomainEntry{ domain: .window, key: 4, start_pos: 24, end_pos: 48, pinned: false })
	assert hist.counts[int(gdn.KvDomainKind.token)] == 2
	assert hist.counts[int(gdn.KvDomainKind.shared)] == 1
	assert hist.counts[int(gdn.KvDomainKind.window)] == 1

	// 2. Unified recurrent tape (ConvWindow / DeltaTape / SsmTape) with exact rewind.
	mut tape := gdn.new_unified_recurrent_tape(64)
	tape.record(.conv_window, 10, [f32(1.0), 2.0])
	tape.record(.delta_tape, 10, [f32(3.0), 4.0])
	tape.record(.ssm_tape, 10, [f32(5.0), 6.0])
	tape.record(.ssm_tape, 20, [f32(9.0), 10.0])
	dropped := tape.rewind_to(10)
	assert dropped == 1
	assert tape.frames.len == 3
}

fn test_d7_13_deterministic_greedy_response_cache() {
	mut rc := core.new_response_cache(2)
	greedy := core.GreedyResponseParams{
		temperature:   0.0
		max_tokens:    64
		model_fp_hash: 0x1234
		grammar_hash:  0xabcd
	}
	p1 := [u32(10), 20, 30, 40]
	out1 := [u32(101), 102, 103]

	// 1. Greedy miss -> put -> O(1) exact hit.
	assert rc.get(p1, &greedy) == none
	assert rc.misses == 1
	assert rc.put(p1, &greedy, out1, 'stop')
	hit := rc.get(p1, &greedy) or { panic('expected greedy cache hit') }
	assert hit.output_tokens == out1
	assert hit.finish_reason == 'stop'
	assert rc.hits == 1

	// 2. Adversarial / sabotage: non-greedy (temperature > 0) MUST bypass cache completely.
	stoch := core.GreedyResponseParams{
		temperature:   0.7
		max_tokens:    64
		model_fp_hash: 0x1234
		grammar_hash:  0xabcd
	}
	assert !rc.put(p1, &stoch, [u32(999)], 'stop')
	assert rc.get(p1, &stoch) == none
	assert rc.bypass == 2

	// 3. Sabotage: changing grammar_hash, any sampling/penalty field, or 1 token in prompt MUST miss.
	diff_g := core.GreedyResponseParams{
		temperature:   0.0
		max_tokens:    64
		model_fp_hash: 0x1234
		grammar_hash:  0x9999
	}
	assert rc.get(p1, &diff_g) == none
	assert rc.get([u32(10), 20, 30, 41], &greedy) == none

	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		top_p: 0.9
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		min_p: 0.05
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		rep_penalty: 1.15
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		freq_penalty: 0.25
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		pres_penalty: 0.5
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		top_k: 8
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		seed: 99
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		stop_words_hash: 0xdeadbeef
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		enable_thinking: false
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		loop_passes: 2
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		max_tokens: 128
	}) == none
	assert rc.get(p1, &core.GreedyResponseParams{
		...greedy
		model_fp_hash: 0x5678
	}) == none

	// 4. Capacity eviction invariant (cap=2: inserting p2 and p3 evicts p1).
	assert rc.put([u32(1), 2], &greedy, [u32(5)], 'stop')
	assert rc.put([u32(3), 4], &greedy, [u32(6)], 'stop')
	assert rc.entries.len == 2
	assert rc.get(p1, &greedy) == none
}

fn gdn_mgr_stage_begin(mut m gdn.GdnStateManager, slot_id int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].stage_begin()
}

fn gdn_mgr_rewind(mut m gdn.GdnStateManager, slot_id int, num_tokens int) !int {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	prev_pass := if m.loop_pass_pool.max_slots > slot_id {
		m.loop_pass_pool.get_pass(slot_id, 0)!
	} else {
		gdn.LoopPassStateSlot{}
	}
	kept := m.slots[slot_id].rewind(num_tokens)!
	if m.loop_pass_pool.max_slots > slot_id {
		checksum := gdn.gdn_slot_state_checksum(m.slots[slot_id])
		removed := if prev_pass.qsa_tokens > kept { prev_pass.qsa_tokens - kept } else { 0 }
		pass := m.loop_pass_pool.touch_pass(slot_id, 0, -removed, checksum)!
		if pass.checksum != checksum {
			return error('GDN rewind loop pass checksum mismatch for slot ${slot_id}')
		}
		if num_tokens > 0 && kept == 0 && m.loop_pass_pool.pass_qsa_page_base(slot_id, 0) < 0 {
			return error('GDN rewind invalid loop pass QSA page base for slot ${slot_id}')
		}
	}
	return kept
}

fn gdn_mgr_stash_checkpoint(mut m gdn.GdnStateManager, slot_id int, ckpt_id int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].stash_checkpoint(ckpt_id)
}
