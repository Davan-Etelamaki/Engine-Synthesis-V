module kv

import os
import storage

fn test_photon_non16_chunk_boundaries_and_prefill_compression() {
	cfg := PhotonConfig{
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
	mut h := new_photon_hierarchy(cfg)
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
	mut h := new_photon_hierarchy(PhotonConfig{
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
	mut disabled := new_photon_hierarchy(PhotonConfig{
		enabled: false
	})
	disabled.advance(4096)
	assert !disabled.should_compress_prefill(4096)
	assert disabled.compressed_row_count(4096) == 4096
	assert disabled.l1_tokens == 0
	assert disabled.l2_tokens == 0
	assert disabled.effective_decode_kv_tokens() == 4096
}

fn test_gdn_staged_verify_partial_accept_rollback_commit_cycle() {
	mut slot := new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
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
	mut mgr := new_gdn_state_manager(2, 16, false) // non-staged mode tracks 64-entry history
	sid := mgr.alloc_slot() or { panic('alloc_slot failed: ${err}') }

	// Advance 100 tokens -> exceeds 64-entry history window
	mut toks := []u32{len: 100, init: u32(index + 1)}
	mgr.slots[sid].advance_tokens(toks)
	assert mgr.slots[sid].base_seq_pos == 100
	assert mgr.slots[sid].history.len == 64

	// Rewind within 64-token window (10 tokens back to pos 90) succeeds
	pos_ok := mgr.rewind(sid, 10) or { panic('in-window rewind failed: ${err}') }
	assert pos_ok == 90

	// Rewind beyond the 64-entry history window (e.g., to pos 20) must error instead of silently corrupting state
	mut overflow_err := false
	_ := mgr.rewind(sid, 70) or {
		overflow_err = true
		-1
	}
	assert overflow_err
	assert mgr.slots[sid].base_seq_pos == 90

	// Full rewind to pos 0 always succeeds and zeroes state
	pos_zero := mgr.rewind(sid, 90) or { panic('rewind to 0 failed: ${err}') }
	assert pos_zero == 0
	for v in mgr.slots[sid].conv_state {
		assert v == f32(0)
	}
	for v in mgr.slots[sid].ssm_state {
		assert v == f32(0)
	}

	// Negative rewind or rewind past base_seq_pos must error
	mut neg_err := false
	_ := mgr.rewind(sid, -1) or {
		neg_err = true
		-1
	}
	assert neg_err

	mut past_err := false
	_ := mgr.rewind(sid, 1) or {
		past_err = true
		-1
	}
	assert past_err
}

fn test_gdn_slot_manager_takeover_and_out_of_range_guards() {
	// Negative max_slots must clamp safely
	mut neg_mgr := new_gdn_state_manager(-4, 0, true)
	assert neg_mgr.active_slots() == 0

	mut mgr := new_gdn_state_manager(2, 16, true)
	s0 := mgr.alloc_slot() or { panic(err) }
	s1 := mgr.alloc_slot() or { panic(err) }
	// 3rd alloc dynamically grows pool
	s2 := mgr.alloc_slot() or { panic(err) }
	assert s2 == 2
	assert mgr.active_slots() == 3

	// Mutate slot s0, free it, then take it over with a fresh allocation -> state must be zeroed
	mgr.stage_begin(s0) or { panic(err) }
	mgr.slots[s0].advance_tokens([u32(3), 4, 5])
	mgr.stage_commit(s0, 3) or { panic(err) }
	mgr.stash_checkpoint(s0, 7) or { panic(err) }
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
		mgr.stage_begin(bad_id) or { e1 = true }
		assert e1
		mut e2 := false
		mgr.stage_commit(bad_id, 1) or { e2 = true }
		assert e2
		mut e3 := false
		mgr.stage_discard(bad_id) or { e3 = true }
		assert e3
		mut e4 := false
		_ := mgr.rewind(bad_id, 1) or {
			e4 = true
			-1
		}
		assert e4
		mut e5 := false
		mgr.stash_checkpoint(bad_id, 1) or { e5 = true }
		assert e5
		mut e6 := false
		mgr.restore_checkpoint(bad_id, 1) or { e6 = true }
		assert e6
	}
	mut bad_free := false
	mgr.free_slot(-1) or { bad_free = true }
	assert bad_free

	// Zero-length state buffers must not panic with division by zero in advance_tokens
	mut empty_slot := GdnSlotState{
		staged_mode:   true
		staged_active: true
	}
	empty_slot.advance_tokens([u32(1), 2, 3])
	mut empty_nonstaged := GdnSlotState{
		staged_mode: false
	}
	empty_nonstaged.advance_tokens([u32(1), 2, 3])
}

fn test_gdn_state_tier_cache_and_milestone_cache_eviction() {
	// StateTierCache BF16 bounds & capacity eviction
	mut tc := new_state_tier_cache(2)
	bf16_bounds := [u16(0x0000), 0x3f80, 0x7f7f, 0x8000, 0xffff]
	tc.evict_to_ram(101, bf16_bounds)
	tc.evict_to_ram(102, [u16(1), 2])
	assert tc.resident_count() == 2
	tc.evict_to_ram(103, [u16(3), 4])
	assert tc.resident_count() == 2

	restored_103 := tc.restore_from_ram(103) or { panic('expected 103 resident') }
	assert restored_103 == [u16(3), 4]
	// Second restore of same key must return none (one-shot pop)
	assert tc.restore_from_ram(103) == none

	// GdnMilestoneCache ring wrap-around & LRU slab eviction
	mut mc := new_gdn_milestone_cache(2)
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
	assert mc.count() == 2
	_ = mc.alloc_slot(30, 300, [i64(3)], 12) or { panic('alloc slab 30 failed') }
	assert mc.last_evicted_ckpt == 10
	assert mc.get_slot(10) == none
	assert mc.get_slot(30) != none
	mc.evict_slot(20)
	assert mc.get_slot(20) == none
	mc.free_slabs()
	assert mc.count() == 0

	// plan_tail_replay boundaries
	assert plan_tail_replay([]u32{}, TailReplayConfig{}).len == 0
	assert plan_tail_replay([u32(1), 2], TailReplayConfig{ enabled: false }).len == 0
	assert plan_tail_replay([u32(1), 2], TailReplayConfig{ suffix_len: 0 }).len == 0
	assert plan_tail_replay([u32(1), 2, 3], TailReplayConfig{ suffix_len: 5 }) == [u32(1), 2, 3]
	assert plan_tail_replay([u32(1), 2, 3, 4, 5], TailReplayConfig{ suffix_len: 2 }) == [u32(4), 5]
}

fn test_gdn_milestone_cache_disk_spill_and_transparent_restore() {
	tmp_dir := os.join_path(os.temp_dir(), 'gdn_milestone_disk_spill_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
		os.rmdir_all(tmp_dir) or {}
	}

	mut mc := new_gdn_milestone_cache(4)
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
	assert mc.last_evicted_ckpt == 10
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

fn test_d7_09_advanced_kv_codecs_kvarn_dlsa_sylvester_wht_polar_mixed() {
	// 1. Sylvester H256 exact orthogonal involution + Parseval energy conservation.
	mut x256 := []f32{len: 256}
	mut energy_in := f64(0.0)
	for i := 0; i < 256; i++ {
		v := f32((i % 17) - 8) * f32(0.25)
		x256[i] = v
		energy_in += f64(v) * f64(v)
	}
	hx := sylvester_hadamard_256(x256) or { panic('H256 failed: ${err}') }
	mut energy_h := f64(0.0)
	for v in hx {
		energy_h += f64(v) * f64(v)
	}
	assert energy_h - energy_in < 1e-3 && energy_in - energy_h < 1e-3
	hhx := sylvester_hadamard_256(hx) or { panic('H256 inv failed: ${err}') }
	for i := 0; i < 256; i++ {
		diff := hhx[i] - x256[i]
		assert diff > -1e-4 && diff < 1e-4
	}
	// Adversarial: non-256 rejected by H256.
	if _ := sylvester_hadamard_256(x256[..128]) {
		assert false, 'H256 must reject len != 256'
	}

	// 2. FP16 hi+lo split MMA recovers near-FP32 dot product.
	mut a := []f32{len: 64}
	mut b := []f32{len: 64}
	mut ref_dot := f64(0.0)
	for i := 0; i < 64; i++ {
		a[i] = f32(i + 1) * f32(0.0012345)
		b[i] = f32(64 - i) * f32(0.0098765)
		ref_dot += f64(a[i]) * f64(b[i])
	}
	split_dot := fp16_split_dot(a, b)
	dot_err := f64(split_dot) - ref_dot
	assert dot_err > -1e-5 && dot_err < 1e-5

	// 3. Magic-bias Q4 unpack + WHT-Q4_0 round-trip.
	lo, hi := q4_magic_bias_unpack_pair(u8(0xf0)) // lo=0 -> -8, hi=15 -> +7
	assert lo == f32(-8.0) && hi == f32(7.0)
	packed_q4, sc_q4 := wht_q4_0_quantize(x256) or { panic('wht_q4_0_quantize failed: ${err}') }
	rec_q4 := wht_q4_0_dequantize(packed_q4, sc_q4, 256) or { panic('wht_q4_0_dequantize failed: ${err}') }
	mut dot_q4 := f64(0.0)
	mut n_rec := f64(0.0)
	for i := 0; i < 256; i++ {
		dot_q4 += f64(x256[i]) * f64(rec_q4[i])
		n_rec += f64(rec_q4[i]) * f64(rec_q4[i])
	}
	assert dot_q4 > 0.90 * energy_in && n_rec > 0.0

	// 4. KVarN (4b K / 2b V + Sinkhorn) + SABOTAGE proof on recycled-page generation guard.
	mut v256 := []f32{len: 256}
	for i := 0; i < 256; i++ {
		v256[i] = f32(((i * 7) % 13) - 6) * f32(0.5)
	}
	kblk := kvarn_quantize_kv(x256, v256, u64(42)) or { panic('kvarn_quantize_kv failed: ${err}') }
	k_rec, v_rec := kvarn_dequantize_checked(kblk, u64(42)) or { panic('kvarn_dequantize_checked failed: ${err}') }
	assert k_rec.len == 256 && v_rec.len == 256
	if _, _ := kvarn_dequantize_checked(kblk, u64(43)) {
		assert false, 'KVarN recycled-page generation mismatch MUST fail'
	}

	// 5. D-LSA Flat compression + scoring.
	dlsa := dlsa_compress_kv(x256, v256, 32) or { panic('dlsa_compress_kv failed: ${err}') }
	sc_dlsa := dlsa_score_block(x256, dlsa) or { panic('dlsa_score_block failed: ${err}') }
	assert sc_dlsa > 0.0
	if _ := dlsa_score_block(x256[..64], dlsa) {
		assert false, 'D-LSA dim mismatch must fail'
	}

	// 6. PolarQuant round-trip + odd-length rejection.
	pblk := polar_quantize_vec(x256[..64], 8) or { panic('polar_quantize_vec failed: ${err}') }
	prec := polar_dequantize_vec(pblk)
	assert prec.len == 64
	mut max_p_err := f32(0.0)
	for i := 0; i < 64; i++ {
		e := if prec[i] > x256[i] { prec[i] - x256[i] } else { x256[i] - prec[i] }
		if e > max_p_err {
			max_p_err = e
		}
	}
	assert max_p_err < f32(0.05)
	if _ := polar_quantize_vec(x256[..63], 8) {
		assert false, 'PolarQuant must reject odd vector length'
	}

	// 7. MixedPrecisionKvPolicy (FULL_KV_BF16 on layers 0 & 47, KVarN on middle layers).
	pol := new_mixed_precision_kv_policy(48, .kvarn, [0, 47])
	assert pol.codec_for_layer(0) == .full_kv_bf16
	assert pol.codec_for_layer(47) == .full_kv_bf16
	assert pol.codec_for_layer(24) == .kvarn
	avg_bpp := pol.avg_bytes_per_pair()
	assert avg_bpp > kv_codec_bytes_per_pair(.kvarn) && avg_bpp < kv_codec_bytes_per_pair(.full_kv_bf16)
}

fn test_d7_12_gdn_multi_checkpoint_swa_domains_recurrent_tape() {
	// 1. Periodic multi-checkpoint GDN prefill export (50 tokens, interval 16 -> 4 checkpoints at 16,32,48,50).
	mut slot := new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	mut toks := []u32{len: 50}
	for i := 0; i < 50; i++ {
		toks[i] = u32(100 + i)
	}
	ckpts := slot.export_prefill_checkpoints(toks, 16)
	assert ckpts.len == 4
	assert ckpts[0].seq_pos == 16
	assert ckpts[1].seq_pos == 32
	assert ckpts[2].seq_pos == 48
	assert ckpts[3].seq_pos == 50
	assert slot.checkpoints[32].ssm_data == ckpts[1].ssm_data

	// 2. SWA replay-boundary retention anchors.
	bounds := compute_swa_replay_boundaries([16, 32, 48, 50], 24)
	assert bounds.len == 4
	assert bounds[0].window_start == 0 && bounds[0].window_end == 16
	assert bounds[2].window_start == 24 && bounds[2].window_end == 48

	// 3. Typed multi-domain KV history (Token/Window/Block/Shared) with pinned isolation.
	mut hist := new_typed_kv_history()
	hist.put(KvDomainEntry{ domain: .token, key: 1, start_pos: 0, end_pos: 16, pinned: false })
	hist.put(KvDomainEntry{ domain: .token, key: 2, start_pos: 16, end_pos: 32, pinned: true })
	hist.put(KvDomainEntry{ domain: .shared, key: 3, start_pos: 0, end_pos: 64, pinned: true })
	hist.put(KvDomainEntry{ domain: .window, key: 4, start_pos: 24, end_pos: 48, pinned: false })
	ev := hist.evict_domain_unpinned(.token)
	assert ev == 1
	assert hist.get_by_domain(.token).len == 1 // pinned token entry spared
	assert hist.get_by_domain(.shared).len == 1 // shared domain untouched
	assert hist.get_by_domain(.window).len == 1 // window domain untouched

	// 4. Unified recurrent tape (ConvWindow / DeltaTape / SsmTape) with exact rewind.
	mut tape := new_unified_recurrent_tape(64)
	tape.record(.conv_window, 10, [f32(1.0), 2.0])
	tape.record(.delta_tape, 10, [f32(3.0), 4.0])
	tape.record(.ssm_tape, 10, [f32(5.0), 6.0])
	tape.record(.ssm_tape, 20, [f32(9.0), 10.0])
	dropped := tape.rewind_to(10)
	assert dropped == 1
	latest_ssm := tape.latest_for(.ssm_tape) or { panic('missing ssm frame') }
	assert latest_ssm.seq_pos == 10 && latest_ssm.state == [f32(5.0), 6.0]
}

fn test_d7_13_deterministic_greedy_response_cache() {
	mut rc := new_response_cache(2)
	greedy := GreedyResponseParams{
		temperature:   0.0
		max_tokens:    64
		model_fp_hash: 0x1234
		grammar_hash:  0xabcd
	}
	p1 := [u32(10), 20, 30, 40]
	out1 := [u32(101), 102, 103]

	// 1. Greedy miss -> put -> O(1) exact hit.
	assert rc.get(p1, greedy) == none
	assert rc.misses == 1
	assert rc.put(p1, greedy, out1, 'stop')
	hit := rc.get(p1, greedy) or { panic('expected greedy cache hit') }
	assert hit.output_tokens == out1
	assert hit.finish_reason == 'stop'
	assert rc.hits == 1

	// 2. Adversarial / sabotage: non-greedy (temperature > 0) MUST bypass cache completely.
	stoch := GreedyResponseParams{
		temperature:   0.7
		max_tokens:    64
		model_fp_hash: 0x1234
		grammar_hash:  0xabcd
	}
	assert !rc.put(p1, stoch, [u32(999)], 'stop')
	assert rc.get(p1, stoch) == none
	assert rc.bypass == 2

	// 3. Sabotage: changing grammar_hash or 1 token in prompt MUST miss (no false hit).
	mut diff_g := GreedyResponseParams{
		temperature:   0.0
		max_tokens:    64
		model_fp_hash: 0x1234
		grammar_hash:  0x9999
	}
	assert rc.get(p1, diff_g) == none
	assert rc.get([u32(10), 20, 30, 41], greedy) == none

	// 4. Capacity eviction invariant (cap=2: inserting p2 and p3 evicts p1).
	assert rc.put([u32(1), 2], greedy, [u32(5)], 'stop')
	assert rc.put([u32(3), 4], greedy, [u32(6)], 'stop')
	assert rc.entries.len == 2
	assert rc.get(p1, greedy) == none
}
