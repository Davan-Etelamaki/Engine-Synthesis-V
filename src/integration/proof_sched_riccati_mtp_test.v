// Scope: Scheduler async rings, CUDA graph pool guards, hybrid drafter plans, Riccati damping, and cohorts.
// Targets: bit-63 fault sentinel, 10240-token pool cap, rank-32 compensator, echolock, and prefix coalescing.
// Invariants: deeper disk prefix outranks shallow VRAM match and cohort pricing prevents decode starvation.
module integration

import cognition.policy
import config
import contracts
import draft.methods
import draft.store
import kv.core as kv_core
import kv.gdn
import math
import model.adapters
import model.dflash
import model.qwen4.runtime as q4rt
import os
import scheduler.core as sched_core
import scheduler.infra
import storage

// ============================================================================
// Proof: 3-priority AsyncTransferRing + CancelEpoch + bit-63 fault sentinel
// ============================================================================

fn test_proof_async_transfer_ring_epoch_and_bit63_sentinel() {
	mut ring := infra.new_async_transfer_ring(8, 2) or {
		assert false, 'new_async_transfer_ring failed: ${err}'
		return
	}

	// Enqueue in reverse priority order: background, normal, urgent, plus D2H.
	bg_id := ring.enqueue(.background, .host_to_dev, 0x1000, 0x2000, 4096) or {
		assert false, 'enqueue bg failed: ${err}'
		return
	}
	norm_id := ring.enqueue(.normal, .disk_to_dev, 0x3000, 0x4000, 8192) or {
		assert false, 'enqueue normal failed: ${err}'
		return
	}
	urg_id := ring.enqueue(.urgent, .disk_to_dev, 0x5000, 0x6000, 4096) or {
		assert false, 'enqueue urgent failed: ${err}'
		return
	}
	d2h_id := ring.enqueue(.urgent, .dev_to_host, 0x7000, 0x8000, 4096) or {
		assert false, 'enqueue d2h failed: ${err}'
		return
	}

	u_cnt, n_cnt, b_cnt := ring.pending_counts()
	assert u_cnt == 2 && n_cnt == 1 && b_cnt == 1

	// Advance CancelEpoch: stale normal & background ops are dropped; urgent survives.
	new_epoch := ring.advance_cancel_epoch()
	assert new_epoch == 2
	assert ring.dropped_stale_count == 2
	u2, n2, b2 := ring.pending_counts()
	assert u2 == 2 && n2 == 0 && b2 == 0

	// Enqueue fresh epoch-2 normal and background ops to verify strict priority dispatch.
	fresh_bg := ring.enqueue(.background, .host_to_dev, 0x9000, 0xa000, 2048) or {
		assert false, 'enqueue fresh bg failed: ${err}'
		return
	}
	fresh_norm := ring.enqueue(.normal, .host_to_dev, 0xb000, 0xc000, 2048) or {
		assert false, 'enqueue fresh norm failed: ${err}'
		return
	}
	assert bg_id < norm_id && norm_id < urg_id

	// Dispatch order must be urgent (urg_id, d2h_id) -> normal (fresh_norm) -> background (fresh_bg).
	c1 := ring.dispatch_next() or {
		assert false, 'dispatch 1 failed: ${err}'
		return
	}
	assert c1.id == urg_id && c1.priority == .urgent && c1.bounce_slot >= 0
	assert ring.bounce_slots_free == 1

	c2 := ring.dispatch_next() or {
		assert false, 'dispatch 2 failed: ${err}'
		return
	}
	assert c2.id == d2h_id && c2.direction == .dev_to_host
	assert ring.in_flight_d2h.len == 1 && ring.in_flight_h2d.len == 1

	c3 := ring.dispatch_next() or {
		assert false, 'dispatch 3 failed: ${err}'
		return
	}
	assert c3.id == fresh_norm && c3.priority == .normal

	c4 := ring.dispatch_next() or {
		assert false, 'dispatch 4 failed: ${err}'
		return
	}
	assert c4.id == fresh_bg && c4.priority == .background

	// Clean completion sets lower 63 bits and leaves bit 63 clear.
	ok_cookie := ring.complete_transfer(urg_id, false) or {
		assert false, 'complete clean transfer failed: ${err}'
		return
	}
	assert !infra.completion_cookie_is_fault(ok_cookie)
	assert infra.completion_cookie_seq(ok_cookie) == urg_id
	assert ring.bounce_slots_free == 2
	clean_seq := ring.read_completion_payload_safe(urg_id) or {
		assert false, 'read_completion_payload_safe failed on clean transfer: ${err}'
		return
	}
	assert clean_seq == urg_id

	// Faulted completion MUST set bit 63 (u64(1) << 63) and block payload consumption.
	fault_cookie := ring.complete_transfer(d2h_id, true) or {
		assert false, 'complete faulted transfer failed: ${err}'
		return
	}
	assert (fault_cookie & infra.transfer_completion_fault_bit) != 0
	assert infra.completion_cookie_is_fault(fault_cookie)
	assert infra.completion_cookie_seq(fault_cookie) == d2h_id
	assert fault_cookie == infra.make_completion_cookie(d2h_id, true)

	// Sabotage arm: reading payload of a faulted transfer must FAIL.
	mut fault_blocked := false
	ring.read_completion_payload_safe(d2h_id) or { fault_blocked = true }
	assert fault_blocked, 'sabotage arm: bit-63 fault sentinel must block consumer payload read'
}

// ============================================================================
// Proof: Single-capture-stream shared-pool CUDA Graph guard + 10240 cap
// ============================================================================

fn test_proof_shared_graph_pool_guard_and_token_cap() {
	full_attn := [3, 7, 11, 15, 19, 23, 27, 31]
	mut guard := contracts.new_shared_graph_pool_guard(0, 0xCAFE_0001, 0xBEEF_0001, 32768,
		32, full_attn) or {
		assert false, 'new_shared_graph_pool_guard failed: ${err}'
		return
	}
	assert guard.max_tokens == infra.graph_max_tokens
	assert guard.max_tokens == 10240
	assert guard.static_kv_seq_cap == 10240

	// Hybrid layer filtering: full-attn layers get static KV; GDN layers do not.
	assert guard.is_full_attn_layer(15) == true
	assert guard.is_full_attn_layer(14) == false

	// Capture at boundary 10240 succeeds; replay hits cache with identical graph_id.
	d1 := guard.request_capture(10240, 0xCAFE_0001, 0xBEEF_0001) or {
		assert false, 'capture at 10240 failed: ${err}'
		return
	}
	assert d1.should_capture && !d1.cache_hit && d1.graph_id == 1 && d1.allocated_kv_tokens == 10240

	d2 := guard.request_capture(10240, 0xCAFE_0001, 0xBEEF_0001) or {
		assert false, 'replay at 10240 failed: ${err}'
		return
	}
	assert d2.should_capture && d2.cache_hit && d2.graph_id == d1.graph_id

	// Above graph_max_tokens (10241): must skip capture and fall back to eager.
	d_over := guard.request_capture(10241, 0xCAFE_0001, 0xBEEF_0001) or {
		assert false, 'request_capture over cap errored instead of eager fallback: ${err}'
		return
	}
	assert !d_over.should_capture && d_over.reason == 'exceeds_graph_max_tokens'
	assert guard.eager_fallback_count == 1

	guard.validate_pool_invariants() or {
		assert false, 'valid pool guard failed invariant check: ${err}'
	}

	// Sabotage arm 1: fresh capture stream per shape must be REJECTED (prevents VRAM leak).
	mut stream_rejected := false
	guard.request_capture(512, 0xCAFE_9999, 0xBEEF_0001) or { stream_rejected = true }
	assert stream_rejected, 'sabotage arm: mismatched capture stream must fail'
	assert guard.rejected_stream_mismatch_count == 1

	// Sabotage arm 2: injecting a shape > 10240 directly into captured_shapes must FAIL validator.
	guard.captured_shapes[12000] = 99
	mut cap_violation_caught := false
	guard.validate_pool_invariants() or { cap_violation_caught = true }
	assert cap_violation_caught, 'sabotage arm: captured shape > 10240 must fail validator'
}

// ============================================================================
// Proof: Virtual head-packed HybridDrafterKvPlan (zero physical duplication)
// ============================================================================

fn test_proof_hybrid_drafter_kv_plan_head_packing() {
	// Hybrid target: 8 full-attention layers, 4 KV heads, head_size=256 (1024 elems/row).
	// Drafter: 16 KV heads, head_dim=128 -> heads_per_cache = 1024 / 128 = 8 heads/layer -> 2 segments.
	target_layers := [3, 7, 11, 15, 19, 23, 27, 31]
	plan := methods.build_hybrid_drafter_kv_plan(target_layers, 4, 256, 16, 128, 2) or {
		assert false, 'build_hybrid_drafter_kv_plan failed: ${err}'
		return
	}
	methods.validate_hybrid_drafter_kv_plan(&plan) or {
		assert false, 'valid plan rejected: ${err}'
	}
	assert plan.heads_per_cache == 8
	assert plan.segments.len == 2
	assert plan.duplicated_physical_pages == 0
	assert plan.packed_bytes_per_tok < plan.naive_padded_bytes_per_tok

	// Exact bijection across all 16 draft heads.
	for h := 0; h < 16; h++ {
		layer, slot := plan.locate_draft_head(h) or {
			assert false, 'locate_draft_head(${h}) failed: ${err}'
			return
		}
		expected_layer := if h < 8 { 3 } else { 7 }
		expected_slot := h % 8
		assert layer == expected_layer && slot == expected_slot
	}

	// Sabotage arm: duplicating physical pages must FAIL validator.
	sabotaged := methods.HybridDrafterKvPlan{
		target_attn_layers:         plan.target_attn_layers
		target_kv_heads:            plan.target_kv_heads
		target_head_size:           plan.target_head_size
		draft_kv_heads:             plan.draft_kv_heads
		draft_head_dim:             plan.draft_head_dim
		heads_per_cache:            plan.heads_per_cache
		segments:                   plan.segments
		duplicated_physical_pages:  1
		naive_padded_bytes_per_tok: plan.naive_padded_bytes_per_tok
		packed_bytes_per_tok:       plan.packed_bytes_per_tok
	}
	mut dup_caught := false
	methods.validate_hybrid_drafter_kv_plan(&sabotaged) or { dup_caught = true }
	assert dup_caught, 'sabotage arm: physical page duplication must fail validator'
}

// ============================================================================
// Proof: Adaptive-tau top-8 peak_prob MTP + stochastic suffix graft guard
// ============================================================================

fn test_proof_adaptive_mtp_and_stochastic_suffix_graft() {
	// Verify exact top-8 peak_prob formula against analytic reference.
	// Top-8 logits: [5.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0] plus lower distractor logits.
	logits_sharp := [-10.0, 5.0, -12.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0, -9.0]
	peak_sharp := methods.compute_top8_peak_prob(logits_sharp) or {
		assert false, 'compute_top8_peak_prob failed: ${err}'
		return
	}
	expected_denom := 1.0 + math.exp(-3.0) + math.exp(-4.0) + math.exp(-5.0) + math.exp(-6.0) +
		math.exp(-7.0) + math.exp(-8.0) + math.exp(-9.0)
	expected_peak := 1.0 / expected_denom
	assert math.abs(peak_sharp - expected_peak) < 1e-12
	assert peak_sharp > methods.mtp_default_tau

	// Flat logits -> peak_prob ~ 1/8 = 0.125 < tau=0.65.
	logits_flat := [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -5.0]
	peak_flat := methods.compute_top8_peak_prob(logits_flat) or {
		assert false, 'compute_top8_peak_prob flat failed: ${err}'
		return
	}
	assert math.abs(peak_flat - 0.125) < 1e-12

	// Adaptive controller stops immediately when peak_prob < tau=0.65, and caps at max_steps=6.
	mut ctrl := methods.new_adaptive_mtp_controller(methods.mtp_default_tau, methods.mtp_default_max_steps,
		methods.mtp_d1_t1_min_conf) or {
		assert false, 'new_adaptive_mtp_controller failed: ${err}'
		return
	}
	for s := 0; s < 6; s++ {
		dec := ctrl.evaluate_step(logits_sharp, false) or {
			assert false, 'evaluate_step(${s}) failed: ${err}'
			return
		}
		if s < 5 {
			assert dec.continue_draft == true
		} else {
			assert dec.continue_draft == false && dec.reason == 'accepted_final_step'
		}
	}
	assert ctrl.steps_taken == 6

	// Reset and verify early stop below tau=0.65.
	ctrl.reset()
	assert ctrl.steps_taken == 0 && !ctrl.stopped
	dec_stop := ctrl.evaluate_step(logits_flat, true) or {
		assert false, 'evaluate_step flat failed: ${err}'
		return
	}
	assert !dec_stop.continue_draft && dec_stop.reason == 'below_d1_t1_min_conf'

	// Stochastic suffix graft guard:
	// 1. Sabotage arm: temp > 0 without distribution verification MUST be rejected.
	v_unverified := methods.evaluate_stochastic_suffix_graft(0.7, 5, 16, false)
	assert !v_unverified.allow_graft && v_unverified.reason == 'stochastic_unverified_distribution'

	// 2. Sabotage arm: temp > 0 with verified dist but weak suffix (count < 2 or len < 8) MUST be rejected.
	v_weak := methods.evaluate_stochastic_suffix_graft(0.7, 1, 12, true)
	assert !v_weak.allow_graft && v_weak.reason == 'stochastic_weak_suffix_match'
	v_short := methods.evaluate_stochastic_suffix_graft(0.7, 3, 7, true)
	assert !v_short.allow_graft && v_short.reason == 'stochastic_weak_suffix_match'

	// 3. Valid stochastic graft (verified + count >= 2 + len >= 8) allowed; greedy allowed.
	v_ok := methods.evaluate_stochastic_suffix_graft(0.7, 2, 8, true)
	assert v_ok.allow_graft && v_ok.reason == 'stochastic_strong_verified_graft'
	v_greedy := methods.evaluate_stochastic_suffix_graft(0.0, 1, 4, false)
	assert v_greedy.allow_graft && v_greedy.reason == 'greedy_graft_allowed'
}

// ============================================================================
// Proof: 3-gear Fast-Slow routed-MoE bypass + rank-32 SkipGatedCompensator
// ============================================================================

fn test_proof_fast_slow_gear_and_rank32_compensator() {
	cfg := policy.FastSlowGearConfig{
		num_layers:         40
		bypass_start_layer: 12
		bypass_end_layer:   38
		slow_think_window:  policy.fast_slow_default_think_window
		slow_loop_passes:   3
	}

	// Slow gear inside <think> window: T=3, no MoE bypass, gate=1.0.
	d_slow := policy.select_fast_slow_gear(cfg, true, 512, false, 20)
	assert d_slow.gear == .slow && d_slow.loop_passes == 3 && !d_slow.bypass_routed_moe
		&& d_slow.compensator_gate == 1.0 && d_slow.keep_gdn_qsa_shared

	// Downshift to normal gear once think_tokens_emitted >= 4096.
	d_norm := policy.select_fast_slow_gear(cfg, true, 4096, false, 20)
	assert d_norm.gear == .normal && d_norm.loop_passes == 1 && !d_norm.bypass_routed_moe
		&& d_norm.compensator_gate == 1.0

	// Post-</think> answer ALWAYS emits in fast gear; bypasses routed MoE in [12..38].
	d_fast_mid := policy.select_fast_slow_gear(cfg, false, 100, true, 20)
	assert d_fast_mid.gear == .fast && d_fast_mid.loop_passes == 1 && d_fast_mid.bypass_routed_moe
		&& d_fast_mid.compensator_gate == 0.0 && d_fast_mid.keep_gdn_qsa_shared
	d_fast_edge := policy.select_fast_slow_gear(cfg, false, 100, true, 4)
	assert d_fast_edge.gear == .fast && !d_fast_edge.bypass_routed_moe && d_fast_edge.compensator_gate == 1.0

	// Rank-32 SkipGatedCompensator: exact 0.0 drift when gate_g == 1.0, active compensation when gate_g == 0.0.
	hdim := 8
	rank := policy.fast_slow_comp_rank // 32
	mut down_w := []f64{len: rank * hdim, init: 0.05}
	mut up_w := []f64{len: hdim * rank, init: 0.02}
	comp := policy.new_skip_gated_compensator(hdim, rank, 1.0, down_w, up_w) or {
		assert false, 'new_skip_gated_compensator failed: ${err}'
		return
	}
	x := [1.0, -0.5, 0.25, 2.0, -1.0, 0.5, 0.75, -0.25]
	y_zero_drift := comp.apply(x, 1.0) or {
		assert false, 'compensator apply(gate=1) failed: ${err}'
		return
	}
	for i := 0; i < hdim; i++ {
		assert y_zero_drift[i] == x[i], 'normal/slow gear must have exact 0.0 drift'
	}

	y_fast := comp.apply(x, 0.0) or {
		assert false, 'compensator apply(gate=0) failed: ${err}'
		return
	}
	mut diff_norm := 0.0
	for i := 0; i < hdim; i++ {
		d := y_fast[i] - x[i]
		diff_norm += d * d
	}
	assert diff_norm > 0.0 && diff_norm <= 1.0, 'fast-bypass compensator must apply bounded non-zero residual compensation (got ${diff_norm})'

	// Sabotage arm: out-of-range gate_g must fail.
	mut bad_gate_caught := false
	comp.apply(x, 1.5) or { bad_gate_caught = true }
	assert bad_gate_caught, 'sabotage arm: gate_g outside [0, 1] must fail'
}

// ============================================================================
// Proof: Riccati damper (rho < 0.618) + EchoLock burst-lock halting
// ============================================================================

fn test_proof_riccati_damper_and_echolock_halting() {
	h_prev := [1.0, 2.0, 3.0, 4.0]
	prev_delta := [1.0, 0.0, 0.0, 0.0] // ||prev_delta|| = 1.0
	// Candidate delta has norm 2.0 -> raw_ratio = 2.0 > 0.60 (< 0.618034).
	h_cand := [3.0, 2.0, 3.0, 4.0]
	res := policy.riccati_damp_step(h_prev, h_cand, prev_delta, 3, 0.60) or {
		assert false, 'riccati_damp_step failed: ${err}'
		return
	}
	assert res.was_damped == true
	assert math.abs(res.raw_ratio - 2.0) < 1e-12
	assert res.final_ratio <= 0.60 && res.final_ratio < policy.riccati_golden_rho_bound
	// Verify damped state norm ratio exactly equals 0.60.
	actual_step := math.abs(res.damped_state[0] - h_prev[0])
	assert math.abs(actual_step - 0.60) < 1e-12

	// Sabotage arm: rho_guard >= 0.618034 (non-contractive) must be REJECTED.
	mut bad_rho_caught := false
	policy.riccati_damp_step(h_prev, h_cand, prev_delta, 3, 0.70) or { bad_rho_caught = true }
	assert bad_rho_caught, 'sabotage arm: rho_guard >= 1/phi must fail'

	// EchoLock burst-lock halting criterion:
	mut echo := policy.new_echolock_state(policy.echolock_min_passes, 0.5) or {
		assert false, 'new_echolock_state failed: ${err}'
		return
	}
	// Pass 1: innovation burst (sr_clean = 0.5 > 0.35) triggers burst_lock = 2; no halt.
	pf := [1.0, 1.0, 1.0, 1.0]
	df_burst := [0.5, 0.5, 0.5, 0.5]
	e1 := echo.observe_pass(df_burst, pf, 0.95, 8.0) or {
		assert false, 'observe_pass 1 failed: ${err}'
		return
	}
	assert !e1.should_halt && e1.burst_lock == 2

	// Pass 2: tiny delta (sr_clean = 0.05 < 0.25), but burst_lock decrements 2 -> 1 so CANNOT halt yet.
	df_calm := [0.05, 0.05, 0.05, 0.05]
	e2 := echo.observe_pass(df_calm, pf, 0.95, 8.0) or {
		assert false, 'observe_pass 2 failed: ${err}'
		return
	}
	assert !e2.should_halt && e2.burst_lock == 1

	// Pass 3: calm again (sr_clean = 0.05, exit_cos = 0.92 >= 0.85, burst_lock 1 -> 0) -> HALTS!
	e3 := echo.observe_pass(df_calm, pf, 0.92, 8.0) or {
		assert false, 'observe_pass 3 failed: ${err}'
		return
	}
	assert e3.should_halt && e3.burst_lock == 0 && echo.halted
}

// ============================================================================
// Proof: G1-G3 gauge equilibration normalizer (explicitly skips G4)
// ============================================================================

fn test_proof_gauge_equilibration_g1_g3_skip_g4() {
	// G1: (x * gamma') @ W'^T == (x * gamma) @ W^T
	x := [1.5, -2.0, 0.75, 3.0]
	gamma := [0.8, 1.2, 0.5, 2.0]
	w := [
		[0.3, -0.4, 0.7, 0.1],
		[-0.2, 0.9, -0.5, 0.6],
	]
	scale := [2.0, 0.5, 4.0, 0.25]
	gamma_eq, w_eq := policy.equilibrate_g1_rmsnorm_linear(gamma, w, scale) or {
		assert false, 'equilibrate_g1_rmsnorm_linear failed: ${err}'
		return
	}
	for r := 0; r < w.len; r++ {
		mut ref_dot := 0.0
		mut eq_dot := 0.0
		for j := 0; j < x.len; j++ {
			ref_dot += (x[j] * gamma[j]) * w[r][j]
			eq_dot += (x[j] * gamma_eq[j]) * w_eq[r][j]
		}
		assert math.abs(ref_dot - eq_dot) < 1e-12, 'G1 gauge invariance violated'
	}

	// G2: 2D RoPE pair scaling preserves <R(theta) q', R(theta) k'> == <R(theta) q, R(theta) k>.
	q := [1.0, -0.5, 2.0, 1.5]
	k := [0.4, 0.8, -1.0, 0.5]
	pair_s := [3.0, 0.25]
	q_eq, k_eq := policy.equilibrate_g2_rope_qk_pair(q, k, pair_s) or {
		assert false, 'equilibrate_g2_rope_qk_pair failed: ${err}'
		return
	}
	thetas := [0.7, 1.9]
	mut rope_ref := 0.0
	mut rope_eq := 0.0
	for p := 0; p < 2; p++ {
		c := math.cos(thetas[p])
		s := math.sin(thetas[p])
		i0 := 2 * p
		i1 := i0 + 1
		rq0 := c * q[i0] - s * q[i1]
		rq1 := s * q[i0] + c * q[i1]
		rk0 := c * k[i0] - s * k[i1]
		rk1 := s * k[i0] + c * k[i1]
		rope_ref += rq0 * rk0 + rq1 * rk1

		rq0_e := c * q_eq[i0] - s * q_eq[i1]
		rq1_e := s * q_eq[i0] + c * q_eq[i1]
		rk0_e := c * k_eq[i0] - s * k_eq[i1]
		rk1_e := s * k_eq[i0] + c * k_eq[i1]
		rope_eq += rq0_e * rk0_e + rq1_e * rk1_e
	}
	assert math.abs(rope_ref - rope_eq) < 1e-12, 'G2 RoPE Q/K pair gauge invariance violated'

	// G3: LoRA conjugation A' = A @ diag(scale) preserves (x / scale) @ A'^T == x @ A^T.
	lora_a := [
		[0.2, -0.3, 0.5, 0.1],
		[-0.4, 0.6, -0.1, 0.8],
	]
	lora_a_eq := policy.conjugate_g3_lora_a(lora_a, scale) or {
		assert false, 'conjugate_g3_lora_a failed: ${err}'
		return
	}
	for r := 0; r < lora_a.len; r++ {
		mut ref_lora := 0.0
		mut eq_lora := 0.0
		for j := 0; j < x.len; j++ {
			ref_lora += x[j] * lora_a[r][j]
			eq_lora += (x[j] / scale[j]) * lora_a_eq[r][j]
		}
		assert math.abs(ref_lora - eq_lora) < 1e-12, 'G3 LoRA conjugation invariance violated'
	}

	// Policy check: G1-G3 allowed, G4 explicitly skipped.
	assert policy.is_gauge_group_allowed_for_gated_attn(.g1_rmsnorm_linear) == true
	assert policy.is_gauge_group_allowed_for_gated_attn(.g2_rope_qk_pair) == true
	assert policy.is_gauge_group_allowed_for_gated_attn(.g3_lora_conjugation) == true
	assert policy.is_gauge_group_allowed_for_gated_attn(.g4_vo_hadamard) == false

	rep := policy.validate_gauge_policy([
		policy.GaugeGroup.g1_rmsnorm_linear,
		policy.GaugeGroup.g2_rope_qk_pair,
		policy.GaugeGroup.g3_lora_conjugation,
	]) or {
		assert false, 'G1-G3 gauge policy rejected: ${err}'
		return
	}
	assert rep.g1_applied && rep.g2_applied && rep.g3_applied && rep.g4_skipped

	// Sabotage arm: attempting to include G4 on gated attention MUST FAIL.
	mut g4_caught := false
	policy.validate_gauge_policy([
		policy.GaugeGroup.g1_rmsnorm_linear,
		policy.GaugeGroup.g4_vo_hadamard,
	]) or { g4_caught = true }
	assert g4_caught, 'sabotage arm: G4 v<->o Hadamard must be rejected on gated attention'
}

// ============================================================================
// Proof: MtpWindow sliding re-anchoring past max_ctx (32K -> 256K+)
// ============================================================================

fn test_proof_mtp_window_reanchors_cleanly_past_max_ctx() {
	mut win := q4rt.new_mtp_window(32768)
	assert win.max_ctx == 32768
	assert win.pos_base == 0

	// Below max_ctx: no re-anchor required.
	local0, re0 := win.reanchor_for_prompt(16000, 8)
	assert !re0 && local0 == 16000 && win.pos_base == 0 && win.reanchor_count == 0

	// Approaching max_ctx: re-anchors keeping max_ctx / 2 recent tokens.
	local1, re1 := win.reanchor_for_prompt(32764, 8)
	assert re1
	assert win.reanchor_count == 1
	assert local1 == 16384
	assert win.pos_base == 32764 - 16384
	assert local1 + 8 < win.max_ctx

	// Advancing deep into 256K context re-anchors repeatedly without overflow.
	mut prev_reanchors := win.reanchor_count
	for pos := 40000; pos <= 262144; pos += 16384 {
		loc, _ := win.reanchor_for_prompt(pos, 8)
		assert loc >= 0 && loc + 8 < win.max_ctx
		assert win.local_kv_pos(pos) == loc
	}
	assert win.reanchor_count > prev_reanchors
}

// ============================================================================
// Proof: DiskTier deeper-prefix beats shallow 1-page VRAM match
// ============================================================================

fn test_proof_disk_tier_deeper_prefix_beats_shallow_vram_match() {
	ps := 16
	tmp_dir := os.join_path(os.temp_dir(), 'es_disk_deeper_prefix_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 64)
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:  ps
		chunk_size: 64
	})
	mut ms := store.new_mmap_store('', 64)
	mut pt := kv_core.new_page_table(32, ps, true, true)
	pt.attach_disk_tier(&dt)
	mut s := sched_core.new_scheduler(cs, &ms, &pt)
	s.gdn_milestones.attach_disk_tier(&dt)
	assert s.placement_solver.enabled

	s.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 0
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		16,
		64,
		64,
	)
	s.set_kv_page_io_hooks(
		fn (pid int) ![]u8 {
			return [u8(pid & 0xff), 1, 2, 3, 4, 5, 6, 7]
		},
		fn (pid int, data []u8) ! {
			if data.len == 0 {
				return error('empty payload')
			}
		},
	)

	// 4 full pages (64 tokens) + 4 tail tokens.
	mut prompt := []u32{len: 68}
	for i := 0; i < prompt.len; i++ {
		prompt[i] = u32(1000 + i)
	}

	// Populate a shallow 1-page (16-token) VRAM radix match.
	p0 := pt.alloc_page(true) or {
		assert false, 'alloc_page failed: ${err}'
		return
	}
	ckpt_vram := s.next_ckpt_id
	s.next_ckpt_id++
	_ = s.gdn_milestones.alloc_slot(ckpt_vram, ps, [i64(1)], 0) or {
		assert false, 'alloc_slot vram failed'
		return
	}
	_, pinned := s.radix_tree.insert_prefix_with_state_tracked(prompt[..ps], [p0], ps, ckpt_vram, 0)
	if pinned.len > 0 {
		pt.pin_pages(pinned)
	}
	pt.free_page(p0)

	// Populate a deeper 3-page (48-token) prefix on DiskTier + GDN milestone disk cache.
	chashes := kv_core.compute_block_chained_hashes_salted(prompt[..ps * 4], ps, 0)
	for i := 0; i < 3; i++ {
		dt.put_page(chashes[i], [u8(0xA0 + i), 1, 2, 3, 4, 5, 6, 7]) or {
			assert false, 'dt.put_page failed: ${err}'
			return
		}
	}
	ckpt_disk := s.next_ckpt_id
	s.next_ckpt_id++
	disk_slab := s.gdn_milestones.alloc_slot(ckpt_disk, ps * 3, [i64(3)], 0) or {
		assert false, 'alloc_slot disk failed'
		return
	}
	assert s.gdn_milestones.persist_slab_by_hash(chashes[2], disk_slab)
	s.gdn_milestones.evict_slot(ckpt_disk)

	jid := s.submit_request(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 4
	}) or {
		assert false, 'submit_request failed: ${err}'
		return
	}
	mut matched_seq := -1
	for j in s.jobs {
		if j.id == jid {
			matched_seq = j.seq_len
		}
	}
	assert matched_seq == ps * 3, 'expected DiskTier 3-page (${ps * 3}) restore to beat 1-page VRAM (${ps}), got ${matched_seq}'
}

// ============================================================================
// Proof: Single-flight prefix coalescing parks duplicate follower behind leader
// ============================================================================

fn test_proof_single_flight_prefix_coalescing_parks_follower() {
	ps := 16
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:  ps
		chunk_size: 32
	})
	mut ms := store.new_mmap_store('', 64)
	mut pt := kv_core.new_page_table(64, ps, true, true)
	mut s := sched_core.new_scheduler(cs, &ms, &pt)
	s.prefix_coalesce_min_gap = 32
	s.prefix_wait_ms = 5000

	mut prompt := []u32{len: 80}
	for i := 0; i < prompt.len; i++ {
		prompt[i] = u32(500 + i)
	}

	leader := s.submit_request(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 4
		prefix_hash:    0xCAFE
	}) or {
		assert false, 'leader submit failed: ${err}'
		return
	}
	assert !s.is_job_parked_on_prefix(leader)
	assert s.active_in_flight_prefixes() == 1

	follower := s.submit_request(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 4
		prefix_hash:    0xCAFE
	}) or {
		assert false, 'follower submit failed: ${err}'
		return
	}
	assert s.is_job_parked_on_prefix(follower)
	assert s.prefix_coalesce_parks == 1

	// While leader is prefilling, next_prefill_batch schedules only the leader.
	pre_ids, _ := s.next_prefill_batch()
	assert leader in pre_ids
	assert follower !in pre_ids

	// Step until leader finishes prefill; follower must unpark automatically.
	for _ in 0 .. 4 {
		_ = s.step_batch() or {
			assert false, 'step_batch failed: ${err}'
			return
		}
		if !s.is_job_parked_on_prefix(follower) {
			break
		}
	}
	assert !s.is_job_parked_on_prefix(follower)
	assert s.active_in_flight_prefixes() == 0
}

// ============================================================================
// Proof: ServicePrice proportional-fair cohort selection prevents decode starvation
// ============================================================================

fn test_proof_service_price_cohort_prevents_decode_starvation() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:            16
		chunk_size:           512
		shared_chunk_size:    512
		prefill_yield_chunks: 0
	})
	mut ms := store.new_mmap_store('', 64)
	mut pt := kv_core.new_page_table(64, 16, true, true)
	mut s := sched_core.new_scheduler(cs, &ms, &pt)
	s.time_share.enabled = false

	// Submit one short prompt and finish its prefill so it becomes an active decode job.
	dec_id := s.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 16
	}) or {
		assert false, 'decode submit failed: ${err}'
		return
	}
	_ = s.step_batch() or {
		assert false, 'decode prefill step failed: ${err}'
		return
	}

	// Submit a heavy prefill job competing with the active decode.
	mut big_prompt := []u32{len: 1024}
	for i := 0; i < big_prompt.len; i++ {
		big_prompt[i] = u32(100 + i)
	}
	pre_id := s.submit_request(sched_core.SubmitReq{
		prompt_tokens:  big_prompt
		max_new_tokens: 8
	}) or {
		assert false, 'prefill submit failed: ${err}'
		return
	}
	_ = dec_id

	// Under calm service price, prefill is admitted initially.
	batch0, _ := s.next_prefill_batch()
	assert pre_id in batch0

	// Raise ServicePrice under congestion; proportional-fair cohort selection must
	// yield prefill to protect the active decode job from starvation.
	_ = s.service_price.rebase_upward(25.0) or {
		assert false, 'rebase_upward failed: ${err}'
		return
	}
	batch1, _ := s.next_prefill_batch()
	assert batch1.len == 0
	assert s.cohort_prefill_yields >= 1

	// Also verify free counterfactual narrow-block scoring: min(accepted, narrow_k).
	assert policy.counterfactual_narrow_accepted(5, 2) == 2
	assert policy.counterfactual_narrow_accepted(2, 5) == 2
	assert policy.counterfactual_narrow_accepted(0, 4) == 0
}

// ============================================================================
// Proof: LoopPassStatePool slot isolation + LoopLayerStage + live prep helpers
// ============================================================================

fn test_proof_loop_pass_pool_slot_isolation_and_live_prep() {
	mut pool := gdn.new_loop_pass_state_pool(4, 2, 4096, 8) or {
		assert false, 'new_loop_pass_state_pool failed: ${err}'
		return
	}
	// Pass-0 vs Pass-1 slots must map to distinct flat KV/GDN indices and QSA bases.
	s0_p0 := pool.pass_kv_slot(0, 0)
	s0_p1 := pool.pass_kv_slot(0, 1)
	s1_p0 := pool.pass_kv_slot(1, 0)
	s1_p1 := pool.pass_kv_slot(1, 1)
	assert s0_p0 == 0 && s0_p1 == 1 && s1_p0 == 2 && s1_p1 == 3
	assert s0_p0 != s0_p1 && s0_p1 != s1_p0
	assert pool.pass_qsa_page_base(0, 0) == 0
	assert pool.pass_qsa_page_base(0, 1) == 8
	assert pool.pass_kv_slot(0, 2) == -1
	assert pool.pass_kv_slot(-1, 0) == -1

	// LoopAdapterRuntime delegates pass_kv_slot and classifies Prelude / Core / Coda.
	rt := adapters.new_loop_adapter_runtime(4, 2, 2048, f32(0.5))
	assert rt.pass_kv_slot(1, 0) == 2
	assert rt.pass_kv_slot(1, 1) == 3
	assert adapters.layer_stage(0, 32) == .prelude
	assert adapters.layer_stage(15, 32) == .core
	assert adapters.layer_stage(31, 32) == .coda

	// Coupled Gumbel f32 live sampler is deterministic and greedy at temp=0.
	logits_f32 := [f32(0.5), 2.5, -1.0, 1.0]
	g_idx, _ := methods.sample_coupled_gumbel_f32(logits_f32, f32(0.0), 42, 7)
	assert g_idx == 1
	c1, v1 := methods.sample_coupled_gumbel_f32(logits_f32, f32(0.8), 42, 7)
	c2, v2 := methods.sample_coupled_gumbel_f32(logits_f32, f32(0.8), 42, 7)
	assert c1 == c2 && math.abs(v1 - v2) < 1e-12

	// Cached CJK head-block applies on Latin prompts and bypasses on CJK prompts.
	defer {
		dflash.set_cjk_head_block_prompt('')
		dflash.set_cjk_head_block_vocab_cfg([]string{}, false)
	}
	dflash.set_cjk_head_block_vocab_cfg(['hello', '世界', 'world'], true)
	dflash.set_cjk_head_block_prompt('hello world')
	mut l_latin := [f32(1.0), 5.0, 2.0]
	assert dflash.apply_cached_cjk_head_block_candidates(mut l_latin, [u32(0), 1, 2]) == true
	assert l_latin[0] == f32(1.0) && l_latin[1] < f32(-1e20) && l_latin[2] == f32(2.0)
	dflash.set_cjk_head_block_prompt('你好世界')
	mut l_cjk := [f32(1.0), 5.0, 2.0]
	assert dflash.apply_cached_cjk_head_block_candidates(mut l_cjk, [u32(0), 1, 2]) == false
	assert l_cjk[1] == f32(5.0)
}
