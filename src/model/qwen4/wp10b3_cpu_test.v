// Scope: Unit tests for WP-10b pt3 V helpers (A1-#50 CPU, A1-#52, A1-#59, A1-#66, A1-#69).
// Targets: src/model/{gdn_parareal_cpu,dflash_drafter_draft,qwen4_tomography}.v,
//   src/kv/{gdn_state,sparse_wavefront_tombstone}.v.
// Invariants: optimistic M2->M1 recovery exact for both backup (d1<0.05) and rank-1 undo (d1>=0.05),
//   Parareal converges to exact sequential oracle, bucket trim fails closed,
//   3-pool evict-then-pin respects active_col_floor, novelty reservoir enforces capacity.
module qwen4

import draft.control
import kv.codecs
import kv.gdn
import math
import model.cpu
import model.dflash

fn test_wp10b3_gdn_optimistic_recovery_and_parareal() {
	m0 := [f32(0.1), -0.2, 0.3, 0.4]
	k0 := [f32(0.2), 0.1, -0.1, 0.2]
	q0 := [f32(0.3), -0.1, 0.2, 0.1]
	k1 := [f32(-0.1), 0.3, 0.2, -0.1]
	q1 := [f32(0.1), 0.2, -0.2, 0.3]

	// Exact sequential M1 reference after token 0.
	mut s0 := []f64{len: 4}
	for i := 0; i < 4; i++ {
		s0[i] = f64(m0[i])
	}
	m1_ref, _, _ := cpu.gdn_fine_step_f64(s0, k0, q0, f32(0.5), f32(0.9), f32(0.2))

	// Branch A: d1 = 0.02 < 0.05 -> backup restore.
	opt_bak := cpu.gdn_optimistic_b2_cpu(m0, k0, q0, f32(0.5), f32(0.9), f32(0.2), k1, q1,
		f32(-0.3), f32(0.02), f32(0.15)) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert opt_bak.used_backup
	for i := 0; i < 4; i++ {
		assert math.abs(f64(opt_bak.m1_recovered[i]) - m1_ref[i]) < 1e-6
	}

	// Branch B: d1 = 0.90 >= 0.05 -> exact rank-1 inverse undo.
	opt_undo := cpu.gdn_optimistic_b2_cpu(m0, k0, q0, f32(0.5), f32(0.9), f32(0.2), k1, q1,
		f32(-0.3), f32(0.9), f32(0.15)) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert !opt_undo.used_backup
	for i := 0; i < 4; i++ {
		assert math.abs(f64(opt_undo.m1_recovered[i]) - m1_ref[i]) < 1e-6
	}

	// Parareal converges to exact sequential oracle.
	ys, m_final, iters := cpu.gdn_parareal_step_cpu(m0, [k0, k1], [q0, q1], [f32(0.5), f32(-0.3)],
		[f32(0.9), f32(0.9)], [f32(0.2), f32(0.15)], 8, 1e-7) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert iters >= 1 && iters <= 8
	assert math.abs(f64(opt_undo.y0 - ys[0])) < 1e-6
	assert math.abs(f64(opt_undo.y1 - ys[1])) < 1e-6
	for i := 0; i < 4; i++ {
		assert math.abs(f64(opt_undo.m2[i] - m_final[i])) < 1e-6
	}
}

fn test_wp10b3_draft_bucket_layerwise_3pool_novelty() {
	assert (dflash.select_dflash_decode_query_bucket(4, 3, [2, 4, 8, 16]) or { -1 }) == 4
	assert (dflash.select_dflash_decode_query_bucket(2, 6, [2, 4, 8, 16]) or { -1 }) == 8
	if _ := dflash.select_dflash_decode_query_bucket(2, 2, [4, 2]) {
		assert false, 'expected unsorted bucket failure'
	}
	plan := prefill_layerwise_l4(32, 4096, u64(1024 * 1024), u64(2 * 1024 * 1024)) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert plan.fits_in_vram_budget
	assert plan.layer_order.len == 32

	pool := gdn.plan_3pool_evict_then_pin(2, 1, [10, 11, 12, 13], u64(64)) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert pool.pin_slots == [10, 11]
	assert pool.evict_slots == [12, 13]
	assert pool.int4_vec_count == u64(8)

	mut res := codecs.new_novelty_reservoir(2, 2) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert res.consider_key(1, [f32(1.0), 0.0], 0.1)!
	assert res.consider_key(2, [f32(0.0), 1.0], 0.1)!
	assert !(res.consider_key(3, [f32(1.0), 0.0], 0.1)!)
	assert res.consider_key(4, [f32(-1.0), 0.0], 0.1)!
}

fn encode_u32_le_tokens(toks []u32) []u8 {
	mut out := []u8{len: toks.len * 4}
	for i, tok in toks {
		off := i * 4
		out[off] = u8(tok & 0xff)
		out[off + 1] = u8((tok >> 8) & 0xff)
		out[off + 2] = u8((tok >> 16) & 0xff)
		out[off + 3] = u8((tok >> 24) & 0xff)
	}
	return out
}

fn test_prime_dflash_slot_from_prefix_fail_closed_and_mid_vocab() {
	mid_data := encode_u32_le_tokens([u32(120000), 120000, 120000, 120000])
	low_data := encode_u32_le_tokens([u32(42), 42, 42, 42])
	mut m := Qwen4ExpModel{}

	// Reject when !dflash_ready(): both active=false and gpu_ready=false.
	m.dflash.active = false
	m.dflash.gpu_ready = true
	mut failed := false
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 4
		host_data:  mid_data
	}) or { failed = true }
	assert failed, 'must reject when dflash.active=false'

	m.dflash.active = true
	m.dflash.gpu_ready = false
	failed = false
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 4
		host_data:  mid_data
	}) or { failed = true }
	assert failed, 'must reject when dflash.gpu_ready=false'

	m.dflash.gpu_ready = true
	m.dflash.slot_valid_len = [0]

	// Reject invalid slot_id, prompt_len, and host_data byte length.
	failed = false
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    -1
		prompt_len: 4
		host_data:  mid_data
	}) or { failed = true }
	assert failed, 'must reject slot_id < 0'

	failed = false
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 0
		host_data:  []u8{}
	}) or { failed = true }
	assert failed, 'must reject prompt_len <= 0'

	failed = false
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 4
		host_data:  mid_data[..12].clone()
	}) or { failed = true }
	assert failed, 'must reject host_data.len != prompt_len * 4'

	// Reject when slot has no populated GPU context KV.
	failed = false
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 4
		host_data:  mid_data
	}) or { failed = true }
	assert failed, 'must reject slot with slot_valid_len == 0'

	// Succeed once slot context KV is populated: mid-vocab tokens deactivate banded LM.
	m.dflash.slot_valid_len = [4]
	// Reject out-of-range slot_id >= slot_valid_len.len.
	failed = false
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    1
		prompt_len: 4
		host_data:  mid_data
	}) or { failed = true }
	assert failed, 'must reject slot_id >= slot_valid_len.len'

	assert m.dflash.is_banded_lm_active([i32(0)])
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 4
		host_data:  mid_data
	}) or {
		assert false, 'unexpected prime failure for mid-vocab prefix: ${err}'
		return
	}
	assert !m.dflash.is_banded_lm_active([i32(0)])

	// Re-priming slot 0 with low-vocab tokens resets slot_mid_vocab_hits and re-enables banded LM.
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 4
		host_data:  low_data
	}) or {
		assert false, 'unexpected prime failure for low-vocab prefix: ${err}'
		return
	}
	assert m.dflash.slot_mid_vocab_hits[0] == 0
	assert m.dflash.is_banded_lm_active([i32(0)])

	// Trailing sliding-window truncation (prompt_len=4 > ring_cap=2):
	// mid-vocab tokens strictly before prompt_len - cap must NOT deactivate banded LM.
	m.dflash.ring_cap = 2
	lead_mid_toks := [u32(120000), 120000, 42, 42]
	mut lead_mid_data := []u8{len: lead_mid_toks.len * 4}
	for i, tok in lead_mid_toks {
		lead_mid_data[i * 4 + 0] = u8(tok & 0xff)
		lead_mid_data[i * 4 + 1] = u8((tok >> 8) & 0xff)
		lead_mid_data[i * 4 + 2] = u8((tok >> 16) & 0xff)
		lead_mid_data[i * 4 + 3] = u8((tok >> 24) & 0xff)
	}
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 4
		host_data:  lead_mid_data
	}) or {
		assert false, 'unexpected prime failure for leading mid-vocab prefix: ${err}'
		return
	}
	assert m.dflash.slot_mid_vocab_hits[0] == 0
	assert m.dflash.is_banded_lm_active([i32(0)])

	tail_mid_toks := [u32(42), 42, 120000, 120000]
	mut tail_mid_data := []u8{len: tail_mid_toks.len * 4}
	for i, tok in tail_mid_toks {
		tail_mid_data[i * 4 + 0] = u8(tok & 0xff)
		tail_mid_data[i * 4 + 1] = u8((tok >> 8) & 0xff)
		tail_mid_data[i * 4 + 2] = u8((tok >> 16) & 0xff)
		tail_mid_data[i * 4 + 3] = u8((tok >> 24) & 0xff)
	}
	m.prime_dflash_slot_from_prefix(control.DFlashPrimeEntry{
		slot_id:    0
		prompt_len: 4
		host_data:  tail_mid_data
	}) or {
		assert false, 'unexpected prime failure for trailing mid-vocab prefix: ${err}'
		return
	}
	// note_mid_vocab adds +2 per mid-vocab token (capped at 8), so 2 trailing hits yield 4.
	assert m.dflash.slot_mid_vocab_hits[0] == 4
	assert !m.dflash.is_banded_lm_active([i32(0)])
}
