// Scope: Bidirectional slot-0 drafting, factored Markov heads, QSA cross-pass mixing, and loop SWA rings.
// Targets: zero-KV prefix mask, top-256 Markov softcap, delayed-HC GDN guard, logaddexp merge, and head packing.
// Invariants: zero physical KV duplication and exact logaddexp ring merging across loop passes.
module integration

import cognition.policy
import draft.methods
import kv.gdn
import math
import model.adapters

fn softmax_prob_f64(logits []f32, idx int) f64 {
	mut max_l := f64(logits[0])
	for x in logits {
		if f64(x) > max_l {
			max_l = f64(x)
		}
	}
	mut sum_exp := f64(0.0)
	for x in logits {
		sum_exp += math.exp(f64(x) - max_l)
	}
	return math.exp(f64(logits[idx]) - max_l) / sum_exp
}

// ============================================================================
// Proof: slot0_clean_bidir mask invariants + 0-byte-KV prefix drafting
// ============================================================================

fn test_proof_slot0_clean_bidir_and_zero_kv_drafting() {
	prefix_len := 6
	draft_k := 4
	mask := methods.build_slot0_clean_bidir_mask(prefix_len, draft_k) or {
		assert false, 'build_slot0_clean_bidir_mask failed: ${err}'
		return
	}
	methods.validate_slot0_clean_bidir_mask(&mask) or {
		assert false, 'valid mask rejected: ${err}'
	}
	assert mask.total_len == prefix_len + draft_k

	// 1. Prefix is strictly causal.
	for r := 0; r < prefix_len; r++ {
		for c := 0; c < mask.total_len; c++ {
			assert mask.can_attend(r, c) == (c <= r)
		}
	}
	// 2. Draft slot 0 is clean anchor: attends to prefix + self only, never to draft slots 1..K-1.
	for c := 0; c <= prefix_len; c++ {
		assert mask.can_attend(prefix_len, c) == true
	}
	for c := prefix_len + 1; c < mask.total_len; c++ {
		assert mask.can_attend(prefix_len, c) == false
	}
	// 3. Draft slots 1..K-1 attend causally to prefix and bidirectionally across the draft block.
	for r := prefix_len + 1; r < mask.total_len; r++ {
		for c := 0; c < mask.total_len; c++ {
			assert mask.can_attend(r, c) == true
		}
	}
	// Out-of-bounds queries safely return false.
	assert mask.can_attend(-1, 0) == false
	assert mask.can_attend(0, mask.total_len) == false

	// 4. Zero-byte-KV read-only prefix drafting state machine + commit/rollback transitions.
	mut st := methods.new_bidir_prefix_draft_state(prefix_len, 8, 99999) or {
		assert false, 'new_bidir_prefix_draft_state failed: ${err}'
		return
	}
	assert st.draft_kv_bytes_allocated == 0
	m1 := st.begin_draft_block(42, draft_k) or {
		assert false, 'begin_draft_block failed: ${err}'
		return
	}
	methods.validate_slot0_clean_bidir_mask(&m1) or { assert false, '${err}' }
	assert st.in_draft == true
	assert st.draft_tokens == [42, 99999, 99999, 99999]
	assert st.draft_kv_bytes_allocated == 0

	// Partial acceptance (2 of 4 accepted -> rollback remaining 2 with 0 KV bytes allocated).
	new_prefix := st.commit_or_rollback(2) or {
		assert false, 'commit_or_rollback failed: ${err}'
		return
	}
	assert new_prefix == prefix_len + 2
	assert st.prefix_len == prefix_len + 2
	assert st.in_draft == false
	assert st.draft_kv_bytes_allocated == 0
	assert st.total_accepted == 2
	assert st.total_rollbacks == 1

	// Full acceptance does not increment rollbacks and still allocates 0 draft KV bytes.
	_ := st.begin_draft_block(77, 3) or {
		assert false, 'second begin_draft_block failed: ${err}'
		return
	}
	assert st.draft_kv_bytes_allocated == 0
	final_prefix := st.commit_or_rollback(3) or {
		assert false, 'second commit_or_rollback failed: ${err}'
		return
	}
	assert final_prefix == prefix_len + 5
	assert st.total_accepted == 5
	assert st.total_rollbacks == 1
	assert st.draft_kv_bytes_allocated == 0

	// 5. Sabotage arm: letting slot 0 attend to future draft slot 1 must FAIL validation.
	mut sabotaged_buf := mask.mask.clone()
	sabotaged_buf[prefix_len * mask.total_len + (prefix_len + 1)] = true
	sabotaged := methods.Slot0CleanBidirMask{
		prefix_len: mask.prefix_len
		draft_len:  mask.draft_len
		total_len:  mask.total_len
		mask:       sabotaged_buf
	}
	mut sabotage_caught := false
	methods.validate_slot0_clean_bidir_mask(&sabotaged) or { sabotage_caught = true }
	assert sabotage_caught, 'sabotage arm: leaked future mask attention in slot 0 must fail validator'
}

// ============================================================================
// Proof: Top-256 FactoredMarkovHead (step-0 identity, softcap, online update)
// ============================================================================

fn test_proof_factored_markov_head_invariants() {
	mut vocab_ids := []int{cap: methods.markov_shortlist_cap}
	mut base_logits := []f32{cap: methods.markov_shortlist_cap}
	for i := 0; i < methods.markov_shortlist_cap; i++ {
		vocab_ids << 1000 + i
		// Deterministic base logits spanning [-40, +40] to exercise softcap strongly.
		base_logits << f32((i - 128) * 40) / f32(128.0)
	}
	cap := f32(30.0)
	mut head := methods.new_factored_markov_head(vocab_ids, 32, cap) or {
		assert false, 'new_factored_markov_head failed: ${err}'
		return
	}

	// Direct softcap sanity check: strictly bounded in (-cap, +cap).
	capped := methods.apply_logit_softcap(base_logits, cap)
	for v in capped {
		assert v > -cap && v < cap
	}

	// 1. Exact step-0 identity invariant (max_diff == 0.0) even after training updates!
	prev_tok := vocab_ids[10]
	target_tok := vocab_ids[42]
	assert head.update_transition(prev_tok, target_tok, f32(2.0)) == true
	assert head.updates == 1

	step0_out := head.score_step(0, prev_tok, base_logits) or {
		assert false, 'score_step(0) failed: ${err}'
		return
	}
	mut max_diff := f64(0.0)
	for i := 0; i < base_logits.len; i++ {
		d := math.abs(f64(step0_out[i]) - f64(base_logits[i]))
		if d > max_diff {
			max_diff = d
		}
	}
	assert max_diff == 0.0, 'step-0 identity violated: max_diff=${max_diff}'

	// 2. At step > 0, post-correction softcap keeps all logits strictly inside (-cap, +cap)
	//    and repeated online updates shift probability mass monotonically toward observed continuation.
	mut fresh := methods.new_factored_markov_head(vocab_ids, 32, cap) or {
		assert false, '${err}'
		return
	}
	s1_before := fresh.score_step(1, prev_tok, base_logits) or {
		assert false, '${err}'
		return
	}
	for v in s1_before {
		assert v > -cap && v < cap
	}
	p0 := softmax_prob_f64(s1_before, 42)

	assert fresh.update_transition(prev_tok, target_tok, f32(4.0)) == true
	s1_after1 := fresh.score_step(1, prev_tok, base_logits) or {
		assert false, '${err}'
		return
	}
	for v in s1_after1 {
		assert v > -cap && v < cap
	}
	p1 := softmax_prob_f64(s1_after1, 42)
	assert p1 > p0, 'probability did not increase after update 1: p0=${p0} p1=${p1}'

	assert fresh.update_transition(prev_tok, target_tok, f32(8.0)) == true
	s1_after2 := fresh.score_step(1, prev_tok, base_logits) or {
		assert false, '${err}'
		return
	}
	for v in s1_after2 {
		assert v > -cap && v < cap
	}
	p2 := softmax_prob_f64(s1_after2, 42)
	assert p2 > p1, 'probability did not increase monotonically after update 2: p1=${p1} p2=${p2}'

	// Out-of-shortlist token update safely returns false.
	assert fresh.update_transition(999999, target_tok, f32(1.0)) == false

	// 3. Top-K proposal generator returns the boosted continuation at rank 0 after strong updates.
	for _ in 0 .. 15 {
		assert fresh.update_transition(prev_tok, target_tok, f32(5.0)) == true
	}
	top4 := fresh.propose_top_k(1, prev_tok, base_logits, 4) or {
		assert false, 'propose_top_k failed: ${err}'
		return
	}
	assert top4.len == 4
	assert top4[0] == target_tok

	// 4. Sabotage arm: bypassing softcap (cap=0) allows logits to exceed (-30, +30) bound.
	uncapped := methods.apply_logit_softcap([f32(55.0), f32(-60.0)], f32(0.0))
	assert uncapped[0] > cap && uncapped[1] < -cap
	// Sabotage arm: constructing shortlist > 256 must fail.
	mut oversized := vocab_ids.clone()
	oversized << 9999
	mut oversized_rejected := false
	if _ := methods.new_factored_markov_head(oversized, 16, cap) {
		oversized_rejected = false
	} else {
		oversized_rejected = true
	}
	assert oversized_rejected, 'sabotage arm: shortlist > 256 must be rejected'
}

// ============================================================================
// Proof: QSA-boundary-only CrossPassMixer & delayed-HC GDN preservation
// ============================================================================

fn test_proof_qsa_boundary_only_cross_pass_mixer() {
	// Non-identity doubly-stochastic mixer so any firing visibly transforms streams.
	mut mixer := adapters.CrossPassMixer{
		mix_weights:    [
			[f32(0.5), f32(0.25), f32(0.15), f32(0.10)]!,
			[f32(0.25), f32(0.5), f32(0.10), f32(0.15)]!,
			[f32(0.15), f32(0.10), f32(0.5), f32(0.25)]!,
			[f32(0.10), f32(0.15), f32(0.25), f32(0.5)]!,
		]!
		gate_bias:      [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]!
		residual_alpha: f32(1.0)
	}
	mixer.validate_stability(f32(1e-4)) or {
		assert false, 'mixer stability failed: ${err}'
	}

	// Boundary predicate checks.
	assert adapters.is_qsa_mixer_boundary(0, .gdn_linear, 1) == false
	assert adapters.is_qsa_mixer_boundary(1, .gdn_linear, 2) == false
	assert adapters.is_qsa_mixer_boundary(3, .qsa_full_attn, 0) == false
	assert adapters.is_qsa_mixer_boundary(3, .qsa_full_attn, 1) == true

	mut streams := [
		[f32(1.0), f32(2.0), f32(3.0), f32(4.0)],
		[f32(5.0), f32(6.0), f32(7.0), f32(8.0)],
		[f32(9.0), f32(10.0), f32(11.0), f32(12.0)],
		[f32(13.0), f32(14.0), f32(15.0), f32(16.0)],
	]!
	streams_orig := [
		streams[0].clone(),
		streams[1].clone(),
		streams[2].clone(),
		streams[3].clone(),
	]!

	mut hc := adapters.new_delayed_hc_state([f32(10.0), f32(20.0), f32(30.0), f32(40.0)]) or {
		assert false, 'new_delayed_hc_state failed: ${err}'
		return
	}

	// 1. Walk 3 GDN layers in a 3:1 macro-block during pass 1:
	//    delayed-HC accumulates deltas, hidden & streams remain bit-exact untouched.
	gdn_deltas := [
		[f32(0.5), f32(1.0), f32(1.5), f32(2.0)],
		[f32(0.25), f32(0.5), f32(0.75), f32(1.0)],
		[f32(0.125), f32(0.25), f32(0.375), f32(0.5)],
	]
	for gdn_layer := 0; gdn_layer < 3; gdn_layer++ {
		hc.accumulate_gdn_deferred(gdn_deltas[gdn_layer]) or {
			assert false, 'accumulate_gdn_deferred failed: ${err}'
		}
		fired := mixer.apply_at_layer_boundary(gdn_layer, .gdn_linear, 1, mut streams, mut hc) or {
			assert false, 'apply_at_layer_boundary failed on GDN: ${err}'
			return
		}
		assert fired == false
		// Bit-exact passthrough on all 4 streams and untouched hc.hidden.
		for s := 0; s < 4; s++ {
			assert streams[s] == streams_orig[s]
		}
		assert hc.hidden == [f32(10.0), f32(20.0), f32(30.0), f32(40.0)]
		assert hc.gdn_steps_deferred == gdn_layer + 1
		assert hc.qsa_mixes_applied == 0
	}

	// 2. Reach QSA full-attention boundary (layer 3, pass 1):
	//    deferred HC materializes exact sum (0.875, 1.75, 2.625, 3.5) and mixer fires.
	fired_qsa := mixer.apply_at_layer_boundary(3, .qsa_full_attn, 1, mut streams, mut hc) or {
		assert false, 'apply_at_layer_boundary failed on QSA: ${err}'
		return
	}
	assert fired_qsa == true
	assert hc.gdn_steps_deferred == 0
	assert hc.qsa_mixes_applied == 1
	assert hc.pending_delta == [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]
	expected_hidden := [f32(10.875), f32(21.75), f32(32.625), f32(43.5)]
	for d := 0; d < 4; d++ {
		assert math.abs(f64(hc.hidden[d]) - f64(expected_hidden[d])) < 1e-6
	}
	// Streams must have changed from original after QSA mix.
	assert streams[0] != streams_orig[0]

	// 3. Sabotage arm: forcing apply_mix mid-GDN block corrupts streams relative to bit-exact passthrough.
	mut sabotaged_streams := [
		streams_orig[0].clone(),
		streams_orig[1].clone(),
		streams_orig[2].clone(),
		streams_orig[3].clone(),
	]!
	mixer.apply_mix(mut sabotaged_streams) or { assert false, '${err}' }
	assert sabotaged_streams[0] != streams_orig[0], 'sabotage arm: mid-GDN mix must visibly diverge from GDN passthrough'
}

// ============================================================================
// Proof: Multi-pass SWA W=64 ring wraparound + exact logaddexp online-softmax
// ============================================================================

fn test_proof_loop_swa_ring_and_exact_logaddexp_merge() {
	head_dim := 8
	swa_win := gdn.loop_default_swa_window // 64
	mut pool := gdn.new_loop_swa_pool(3, head_dim, swa_win) or {
		assert false, 'new_loop_swa_pool failed: ${err}'
		return
	}

	// Populate 100 tokens (> W=64) across Pass-1 (global) and Pass-2 (SWA ring).
	total_toks := 100
	for t := 0; t < total_toks; t++ {
		mut k_g := []f32{len: head_dim}
		mut v_g := []f32{len: head_dim}
		mut k_s := []f32{len: head_dim}
		mut v_s := []f32{len: head_dim}
		for d := 0; d < head_dim; d++ {
			k_g[d] = f32(math.sin(f64(t * 7 + d * 3) * 0.11))
			v_g[d] = f32(math.cos(f64(t * 5 + d * 2) * 0.13))
			k_s[d] = f32(math.cos(f64(t * 11 + d * 5) * 0.09))
			v_s[d] = f32(math.sin(f64(t * 13 + d * 7) * 0.07))
		}
		pool.append_kv(0, t, k_g, v_g) or { assert false, '${err}' }
		pool.append_kv(1, t, k_s, v_s) or { assert false, '${err}' }
	}

	// 1. Verify Pass-1 keeps all 100 global entries, Pass-2 ring is bounded at W=64 with exact wraparound.
	c0 := pool.kv_entry_count(0) or {
		assert false, '${err}'
		return
	}
	c1 := pool.kv_entry_count(1) or {
		assert false, '${err}'
		return
	}
	assert c0 == total_toks
	assert c1 == swa_win

	active := pool.ring_active_entries(1) or {
		assert false, '${err}'
		return
	}
	assert active.len == swa_win
	// Chronological wraparound check: oldest retained token is 100 - 64 = 36, newest is 99.
	for i := 0; i < swa_win; i++ {
		assert active[i].token_pos == (total_toks - swa_win) + i
	}

	// 2. Verify exact logaddexp online-softmax merger matches direct concatenated FP64 softmax
	//    over [global; swa_ring] to < 1e-6.
	query := [f32(0.4), f32(-0.7), f32(0.9), f32(-0.2), f32(0.5), f32(0.1), f32(-0.6), f32(0.8)]
	scale := 1.0 / math.sqrt(f64(head_dim))

	mut swa_keys := [][]f32{cap: active.len}
	mut swa_vals := [][]f32{cap: active.len}
	for e in active {
		swa_keys << e.key
		swa_vals << e.value
	}

	global_part := gdn.compute_attention_partial_fp64(query, pool.pass1_global_keys, pool.pass1_global_values,
		scale) or {
		assert false, '${err}'
		return
	}
	swa_part := gdn.compute_attention_partial_fp64(query, swa_keys, swa_vals, scale) or {
		assert false, '${err}'
		return
	}
	merged := gdn.merge_pass1_global_and_swa_ring(global_part, swa_part) or {
		assert false, '${err}'
		return
	}

	// Direct concatenated reference over [global; swa_ring].
	mut cat_keys := [][]f32{cap: pool.pass1_global_keys.len + swa_keys.len}
	mut cat_vals := [][]f32{cap: pool.pass1_global_values.len + swa_vals.len}
	for i := 0; i < pool.pass1_global_keys.len; i++ {
		cat_keys << pool.pass1_global_keys[i]
		cat_vals << pool.pass1_global_values[i]
	}
	for i := 0; i < swa_keys.len; i++ {
		cat_keys << swa_keys[i]
		cat_vals << swa_vals[i]
	}
	ref := gdn.compute_attention_partial_fp64(query, cat_keys, cat_vals, scale) or {
		assert false, '${err}'
		return
	}

	assert math.abs(merged.lse - ref.lse) < 1e-12
	assert math.abs(gdn.logaddexp_f64(global_part.lse, swa_part.lse) - ref.lse) < 1e-12
	for d := 0; d < head_dim; d++ {
		diff := math.abs(f64(merged.out[d]) - f64(ref.out[d]))
		assert diff < 1e-6, 'merge mismatch at dim ${d}: diff=${diff}'
	}

	// 3. Sabotage arm: naive 0.5/0.5 average ignoring LSE diverges sharply from exact reference.
	mut max_naive_err := f64(0.0)
	for d := 0; d < head_dim; d++ {
		naive := 0.5 * f64(global_part.out[d]) + 0.5 * f64(swa_part.out[d])
		e := math.abs(naive - f64(ref.out[d]))
		if e > max_naive_err {
			max_naive_err = e
		}
	}
	assert max_naive_err > 1e-3, 'sabotage arm: naive unweighted average must diverge from exact logaddexp merge'
}

// ============================================================================
// Proof: HeadPackedLoopPlan injectivity/non-overlap & bandwidth factor P
// ============================================================================

fn test_proof_head_packed_loop_plan_and_bandwidth() {
	num_passes := 4
	num_q_heads := 32
	num_kv_heads := 8
	head_dim := 128
	max_seq_len := 2048

	plan := policy.plan_head_packed_loop_decode(num_passes, num_q_heads, num_kv_heads, head_dim,
		max_seq_len) or {
		assert false, 'plan_head_packed_loop_decode failed: ${err}'
		return
	}
	plan.validate_head_packed_plan() or {
		assert false, 'valid HeadPackedLoopPlan failed validation: ${err}'
	}

	assert plan.packed_q_heads == num_passes * num_q_heads
	assert plan.packed_kv_heads == num_passes * num_kv_heads
	assert plan.kv_wave_count == 1
	assert plan.weight_read_factor == f64(num_passes)

	// 1. Verify strict injectivity across all (pass, head) pairs and across sequence positions.
	mut seen_vheads := map[int]bool{}
	mut seen_offsets := map[int]bool{}
	for pos in [0, 1, 17, max_seq_len - 1] {
		for p := 0; p < num_passes; p++ {
			for h := 0; h < num_kv_heads; h++ {
				vh := plan.packed_kv_head_index(p, h) or {
					assert false, '${err}'
					return
				}
				if pos == 0 {
					assert vh !in seen_vheads
					seen_vheads[vh] = true
				}
				off := plan.packed_kv_element_offset(pos, p, h) or {
					assert false, '${err}'
					return
				}
				assert off !in seen_offsets
				seen_offsets[off] = true
			}
		}
	}
	assert seen_vheads.len == num_passes * num_kv_heads
	assert seen_offsets.len == 4 * num_passes * num_kv_heads

	// 2. Verify exact KV / weight bandwidth reduction factor P.
	weight_bytes := u64(18_000_000_000)
	seq_b, packed_b, factor := plan.bandwidth_savings_summary(weight_bytes)
	assert seq_b == weight_bytes * u64(num_passes)
	assert packed_b == weight_bytes
	assert math.abs(factor - f64(num_passes)) < 1e-12

	// 3. Sabotage arm: colliding pass offsets must FAIL validate_head_packed_plan.
	sabotaged := policy.HeadPackedLoopPlan{
		num_passes:           plan.num_passes
		num_q_heads:          plan.num_q_heads
		num_kv_heads:         plan.num_kv_heads
		head_dim:             plan.head_dim
		max_seq_len:          plan.max_seq_len
		packed_q_heads:       plan.packed_q_heads
		packed_kv_heads:      plan.packed_kv_heads
		pass_head_stride:     plan.pass_head_stride
		kv_head_elem_stride:  plan.kv_head_elem_stride
		kv_token_elem_stride: plan.kv_token_elem_stride
		kv_pass_elem_offset:  [0, 0, 2048, 3072] // pass 1 collides with pass 0
		weight_read_factor:   plan.weight_read_factor
		kv_wave_count:        plan.kv_wave_count
	}
	mut collision_caught := false
	sabotaged.validate_head_packed_plan() or { collision_caught = true }
	assert collision_caught, 'sabotage arm: overlapping pass offsets must fail validation'
}
