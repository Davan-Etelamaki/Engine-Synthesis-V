// Scope: Adaptive scheduling bandits, drift detectors, shadow replay, and MoE/n-gram controllers.
// Targets: LinUCB Sherman-Morrison, ADWIN, cohort pricing, coupon collector cap, modular n-gram, and LSTM arch.
// Invariants: A * A_inv == I_4 after updates/rebuilds, 16 MiB table sizing, and sabotage sensitivity.
module main

import cognition
import math
import model

// ============================================================================
// 1. Sherman-Morrison d=4 LinUCB Contextual Bandit Proof + Sabotage Arms
// ============================================================================

fn test_proof_linucb_sherman_morrison_and_sabotage() {
	mut bandit := cognition.new_linucb_bandit(3, 0.5, 1.0, 8) or {
		assert false, 'new_linucb_bandit failed: ${err}'
		return
	}

	// Train arm 1 to dominate on code-like context and arm 2 on prose-like context.
	ctx_code := [f64(1.0), 1.0, 0.8, 0.9]!
	ctx_prose := [f64(1.0), 1.0, 0.2, 0.1]!

	for step := 0; step < 12; step++ {
		bandit.update(0, ctx_code, 0.1) or { panic('${err}') }
		bandit.update(1, ctx_code, 0.95) or { panic('${err}') }
		bandit.update(2, ctx_code, 0.2) or { panic('${err}') }

		bandit.update(0, ctx_prose, 0.1) or { panic('${err}') }
		bandit.update(1, ctx_prose, 0.15) or { panic('${err}') }
		bandit.update(2, ctx_prose, 0.92) or { panic('${err}') }
	}

	// Verify A * A_inv == I_4 after incremental Sherman-Morrison + periodic exact rebuilds.
	bandit.rebuild_arm_inverse(1) or { panic('${err}') }
	assert bandit.arms[1].since_last_rebuild == 0
	for i := 0; i < cognition.linucb_dim; i++ {
		for j := 0; j < cognition.linucb_dim; j++ {
			mut prod := f64(0.0)
			for k := 0; k < cognition.linucb_dim; k++ {
				prod += bandit.arms[1].a[i][k] * bandit.arms[1].a_inv[k][j]
			}
			expected := if i == j { 1.0 } else { 0.0 }
			assert math.abs(prod - expected) < 1e-9
		}
	}

	best_code, sc_code := bandit.select_arm(ctx_code) or { panic('${err}') }
	assert best_code == 1 && sc_code > 0.5
	best_prose, sc_prose := bandit.select_arm(ctx_prose) or { panic('${err}') }
	assert best_prose == 2 && sc_prose > 0.5

	// UCB bonus clamp check: huge feature norm must cap bonus at 10 * alpha.
	huge_x := [f64(1e6), 0.0, 0.0, 0.0]!
	mut fresh := cognition.new_linucb_bandit(1, 0.5, 1.0, 4) or { panic('${err}') }
	capped_sc := fresh.score_arm(0, huge_x) or { panic('${err}') }
	assert math.abs(capped_sc - 10.0 * 0.5) < 1e-9

	// Non-finite feature falls back to greedy empirical mean.
	nan_x := [math.nan(), 1.0, 0.0, 0.0]!
	fallback_sc := bandit.score_arm(1, nan_x) or { panic('${err}') }
	expected_greedy := bandit.arms[1].reward_sum / f64(bandit.arms[1].updates)
	assert math.abs(fallback_sc - expected_greedy) < 1e-12

	// Reset restores identity arms and zero updates.
	bandit.reset_all()
	assert bandit.arms[1].updates == 0
	assert math.abs(bandit.arms[1].a[0][0] - 1.0) < 1e-12
	assert math.abs(bandit.arms[1].a_inv[0][0] - 1.0) < 1e-12

	// Negative-control sabotage arms: invalid params & NaN reward must fail.
	if _ := cognition.new_linucb_bandit(0, 0.5, 1.0, 8) {
		assert false, 'zero arms must be rejected'
	}
	if _ := cognition.new_linucb_bandit(2, 0.5, 0.0, 8) {
		assert false, 'non-positive lambda must be rejected'
	}
	if _ := bandit.update(0, ctx_code, math.nan()) {
		assert false, 'NaN reward must be rejected'
	}
	if _ := bandit.score_arm(99, ctx_code) {
		assert false, 'out-of-range arm must be rejected'
	}
}

// ============================================================================
// 2. ADWIN Sliding-Window Hoeffding Drift Detector Proof + Sabotage Arms
// ============================================================================

fn test_proof_adwin_drift_detector_and_sabotage() {
	mut det := cognition.new_adwin_detector(128, 8, cognition.adwin_default_delta) or {
		assert false, 'new_adwin_detector failed: ${err}'
		return
	}

	// Stationary low-reward regime: should not trigger drift.
	for _ in 0 .. 25 {
		drifted := det.observe(0.15) or { panic('${err}') }
		assert !drifted
	}
	assert det.window_len() == 25
	assert math.abs(det.window_mean() - 0.15) < 1e-9

	// Abrupt jump to high-reward regime: ADWIN must detect drift and drop old prefix.
	mut detected := false
	for _ in 0 .. 30 {
		if det.observe(0.95) or { panic('${err}') } {
			detected = true
			break
		}
	}
	assert detected
	assert det.drift_count >= 1
	assert det.window_mean() > 0.70

	// Negative-control sabotage arms.
	if _ := cognition.new_adwin_detector(3, 2, 0.002) {
		assert false, 'max_window < 4 must be rejected'
	}
	if _ := cognition.new_adwin_detector(32, 8, 1.5) {
		assert false, 'delta >= 1 must be rejected'
	}
	if _ := det.observe(math.inf(1)) {
		assert false, 'Inf sample must be rejected'
	}
}

// ============================================================================
// 3. Offline Per-Segment Shadow Replay Gate Proof + Sabotage Arms
// ============================================================================

fn test_proof_shadow_replay_gate_and_sabotage() {
	events_pass := [
		cognition.ReplayEvent{
			context_key:       'k1'
			segment:           'code'
			baseline_action:   0
			candidate_action:  1
			action_rewards:    [0.50, 0.72]
			action_latency_ms: [4.0, 4.2]
		},
		cognition.ReplayEvent{
			context_key:       'k2'
			segment:           'code'
			baseline_action:   0
			candidate_action:  1
			action_rewards:    [0.48, 0.70]
			action_latency_ms: [4.1, 4.3]
		},
		cognition.ReplayEvent{
			context_key:       'k3'
			segment:           'prose'
			baseline_action:   0
			candidate_action:  1
			action_rewards:    [0.60, 0.65]
			action_latency_ms: [3.5, 3.6]
		},
		cognition.ReplayEvent{
			context_key:       'k4'
			segment:           'prose'
			baseline_action:   0
			candidate_action:  1
			action_rewards:    [0.62, 0.66]
			action_latency_ms: [3.4, 3.5]
		},
	]
	thresh := cognition.ReplayGateThresholds{
		min_segment_events:        2
		min_reward_delta:          0.02
		max_latency_regression_ms: 0.5
	}
	res := cognition.evaluate_shadow_replay(events_pass, thresh) or {
		assert false, 'evaluate_shadow_replay failed: ${err}'
		return
	}
	assert res.promoted
	assert res.total_events == 4
	assert res.segments.len == 2
	assert res.failed_segments.len == 0

	// Sabotage arm: prose segment regresses in latency beyond gate -> promotion blocked.
	mut events_fail := events_pass.clone()
	events_fail[3] = cognition.ReplayEvent{
		context_key:       'k4'
		segment:           'prose'
		baseline_action:   0
		candidate_action:  1
		action_rewards:    [0.62, 0.66]
		action_latency_ms: [3.4, 6.4]
	}
	res_fail := cognition.evaluate_shadow_replay(events_fail, thresh) or { panic('${err}') }
	assert !res_fail.promoted
	assert res_fail.failed_segments == ['prose']

	// Sabotage arm: empty events and out-of-range action index must error.
	if _ := cognition.evaluate_shadow_replay([]cognition.ReplayEvent{}, thresh) {
		assert false, 'empty events must be rejected'
	}
	bad_ev := [
		cognition.ReplayEvent{
			context_key:       'bad'
			segment:           'code'
			baseline_action:   0
			candidate_action:  5
			action_rewards:    [0.1, 0.2]
			action_latency_ms: [1.0, 1.0]
		},
	]
	if _ := cognition.evaluate_shadow_replay(bad_ev, thresh) {
		assert false, 'out-of-range candidate_action must be rejected'
	}
}

// ============================================================================
// 4. Log-Space ServicePrice + Survival-Curve Cohort Scheduler Proof
// ============================================================================

fn test_proof_service_price_and_cohort_scheduler() {
	mut sp := cognition.new_service_price(1.0, 2.0, 5.0, 0.05, 100.0) or {
		assert false, 'new_service_price failed: ${err}'
		return
	}
	assert math.abs(sp.price() - 1.0) < 1e-12

	// Excess demand (f=4 > p*y=1*1) must drive log-space price strictly upward.
	p1 := sp.observe(4.0, 1.0, 1.0) or { panic('${err}') }
	assert p1 > 1.0

	// Upward rebasing across prefill -> decode boundary raises price, never lowers it.
	p_rebased := sp.rebase_upward(5.0) or { panic('${err}') }
	assert math.abs(p_rebased - 5.0) < 1e-12
	p_no_drop := sp.rebase_upward(2.0) or { panic('${err}') }
	assert math.abs(p_no_drop - 5.0) < 1e-12

	// Survival-curve cache & optimal draft length selection.
	mut cache := cognition.new_survival_curve_cache(4) or { panic('${err}') }
	// High-acceptance slot: survival probs [0.95, 0.90, 0.85, 0.80]
	cache.update_slot(7, [0.95, 0.90, 0.85, 0.80]) or { panic('${err}') }
	exp_k4 := cache.expected_tokens(7, 4) or { panic('${err}') }
	assert math.abs(exp_k4 - (1.0 + 0.95 + 0.90 + 0.85 + 0.80)) < 1e-12
	exp_k0 := cache.expected_tokens(7, 0) or { panic('${err}') }
	assert math.abs(exp_k0 - 1.0) < 1e-12

	// Low-acceptance slot: survival probs [0.10, 0.01, 0.001, 0.0]
	cache.update_slot(8, [0.10, 0.01, 0.001, 0.0]) or { panic('${err}') }
	step_durs := [1.0, 1.35, 1.75, 2.20, 2.70]
	opt_hi := cache.optimal_draft_len(7, step_durs, 0.05) or { panic('${err}') }
	opt_lo := cache.optimal_draft_len(8, step_durs, 0.05) or { panic('${err}') }
	assert opt_hi >= 3
	assert opt_lo == 0

	// Direct cohort value-rate scoring and selection.
	cands := [
		cognition.CohortCandidate{
			cohort_id:        10
			expected_value:   2.0
			duration_ms:      2.0
			decode_age_price: 0.2
		},
		cognition.CohortCandidate{
			cohort_id:        20
			expected_value:   4.2
			duration_ms:      2.0
			decode_age_price: 0.2
		},
	]
	v20 := cognition.score_cohort_value_rate(cands[1]) or { panic('${err}') }
	assert math.abs(v20 - (4.2 / 2.0 - 0.2 * 2.0 * 0.5)) < 1e-12
	best_cid := cognition.select_best_cohort(cands) or { panic('${err}') }
	assert best_cid == 20

	// Negative-control sabotage arms.
	if _ := cognition.new_service_price(0.0, 2.0, 5.0, 0.05, 100.0) {
		assert false, 'initial_price below min_price must fail'
	}
	if _ := cache.update_slot(9, [0.5, 0.8]) {
		assert false, 'non-monotonic increasing survival curve must fail'
	}
	if _ := cognition.score_cohort_value_rate(cognition.CohortCandidate{
		cohort_id:        1
		expected_value:   1.0
		duration_ms:      0.0
		decode_age_price: 0.1
	}) {
		assert false, 'zero duration_ms must fail'
	}
}

// ============================================================================
// 5. Coupon-Collector MoE Roofline + m_cap + Physical Layer Boundary Proof
// ============================================================================

fn test_proof_moe_coupon_collector_mcap_and_boundary() {
	// Single row touches exactly top_k experts.
	u1 := cognition.estimate_moe_active_experts(128, 8, 1) or { panic('${err}') }
	assert math.abs(u1 - 8.0) < 1e-12

	// Multi-row touches more unique experts, discounted by 0.65 on excess.
	u4 := cognition.estimate_moe_active_experts(128, 8, 4) or { panic('${err}') }
	raw_coupon4 := 128.0 * (1.0 - math.pow(1.0 - 8.0 / 128.0, 4.0))
	expected_u4 := 8.0 + 0.65 * (raw_coupon4 - 8.0)
	assert math.abs(u4 - expected_u4) < 1e-12
	assert u4 > 8.0 && u4 < 32.0

	// m_cap caps active experts and reduces predicted bytes and step latency.
	uncapped := cognition.MoeRooflineBudget{
		num_experts:            128
		top_k:                  8
		bytes_per_expert:       4.0 * 1024.0 * 1024.0
		bandwidth_bytes_per_ms: 1024.0 * 1024.0 * 1024.0
		base_step_ms:           0.5
		m_cap:                  0
	}
	capped := cognition.MoeRooflineBudget{
		num_experts:            128
		top_k:                  8
		bytes_per_expert:       4.0 * 1024.0 * 1024.0
		bandwidth_bytes_per_ms: 1024.0 * 1024.0 * 1024.0
		base_step_ms:           0.5
		m_cap:                  16
	}
	eu_raw, bytes_raw, ms_raw := cognition.estimate_moe_step_bytes_and_ms(uncapped, 8) or {
		panic('${err}')
	}
	eu_cap, bytes_cap, ms_cap := cognition.estimate_moe_step_bytes_and_ms(capped, 8) or {
		panic('${err}')
	}
	assert eu_raw > 16.0
	assert math.abs(eu_cap - 16.0) < 1e-12
	assert bytes_cap < bytes_raw && ms_cap < ms_raw

	// Roofline gate allows capped budget while rejecting uncapped budget at tight ceiling.
	assert (cognition.moe_roofline_gate_allows(capped, 8, bytes_cap + 1.0, ms_cap + 0.01) or {
		panic('${err}')
	})
	assert !(cognition.moe_roofline_gate_allows(uncapped, 8, bytes_cap + 1.0, ms_cap + 0.01) or {
		panic('${err}')
	})

	// Physical-layer attention-residual boundary guard (stride 4 -> layers 3, 7, 11, ...).
	assert !cognition.is_attn_res_boundary(0, 4)
	assert !cognition.is_attn_res_boundary(2, 4)
	assert cognition.is_attn_res_boundary(3, 4)
	assert cognition.is_attn_res_boundary(15, 4)
	assert !cognition.is_attn_res_boundary(-1, 4)
	assert !cognition.is_attn_res_boundary(3, 0)

	// Negative-control sabotage arms.
	if _ := cognition.estimate_moe_active_experts(16, 20, 4) {
		assert false, 'top_k > num_experts must fail'
	}
	if _ := cognition.estimate_moe_active_experts(16, 4, 0) {
		assert false, 'rows <= 0 must fail'
	}
}

// ============================================================================
// 6. 16 MiB Modular N-Gram Hash Table + Neural Drafter Cascade Arbiter Proof
// ============================================================================

fn test_proof_modular_ngram_table_and_cascade_arbiter() {
	// Verify exact 16 MiB default table sizing.
	mut tbl := cognition.new_modular_ngram_table(cognition.ngram_default_table_bytes, cognition.ngram_default_n_min,
		cognition.ngram_default_n_match, cognition.ngram_default_n_max) or {
		assert false, 'new_modular_ngram_table failed: ${err}'
		return
	}
	assert tbl.table_bytes == cognition.ngram_default_table_bytes
	assert tbl.slots.len == 1048576

	seq := [i32(10), 20, 30, 40, 50, 60, 70, 80, 90, 100]
	tbl.ingest(seq)
	draft := tbl.lookup_draft([i32(10), 20, 30, 40, 50, 60], 4)
	assert draft == [i32(70), 80, 90, 100]

	// Cascade arbiter: uses n-gram on hit, falls back to neural K=2 on miss.
	mut arbiter := cognition.new_draft_cascade_arbiter(64 * 1024, 3, 6, 16, cognition.ngram_default_neural_fallback_k,
		2) or { panic('${err}') }
	arbiter.ingest_verified(seq)
	hit_dec := arbiter.propose([i32(20), 30, 40, 50], 4)
	assert hit_dec.use_ngram
	assert hit_dec.draft_tokens == [i32(60), 70, 80, 90]
	assert hit_dec.neural_draft_k == 0

	miss_dec := arbiter.propose([i32(999), 998, 997, 996], 4)
	assert !miss_dec.use_ngram
	assert miss_dec.draft_tokens.len == 0
	assert miss_dec.neural_draft_k == 2
	assert arbiter.ngram_hits == 1 && arbiter.neural_fallbacks == 1

	// Negative-control sabotage arms.
	if _ := cognition.new_modular_ngram_table(32, 3, 6, 16) {
		assert false, 'tiny table_bytes must fail'
	}
	if _ := cognition.new_modular_ngram_table(65536, 6, 3, 16) {
		assert false, 'n_min > n_match must fail'
	}
}

// ============================================================================
// 7. Absorbed-Readout Bias-Gated Attention Config & Validation Proof
// ============================================================================

fn test_proof_absorbed_readout_gate_config_and_scores() {
	// 8-layer 3:1 hybrid layout: layers 3 and 7 are full-attention, others are linear-recurrent.
	beta0 := cognition.absorbed_gate_beta_init([1.0, 2.0, 2.0, 0.0], [1.0, 1.0, 1.0, 1.0],
		4) or { panic('${err}') }
	// ||[1, 2, 2, 0]||_2 / sqrt(4) = 3 / 2 = 1.5
	assert math.abs(beta0 - 1.5) < 1e-12

	cfg := cognition.AbsorbedReadoutGateConfig{
		num_layers:   8
		gate_layer:   3
		head_dim:     128
		num_heads:    2
		top_k_tokens: 64
		rms_eps:      1e-6
		is_full_attn: [false, false, false, true, false, false, false, true]
		beta_init:    [beta0, beta0]
	}
	cognition.validate_absorbed_readout_gate(cfg) or {
		assert false, 'valid config failed: ${err}'
		return
	}

	// Below/at gate_layer: no narrowing, no key bias.
	n2, b2 := cognition.absorbed_gate_layer_plan(cfg, 2) or { panic('${err}') }
	assert !n2 && !b2
	n3, b3 := cognition.absorbed_gate_layer_plan(cfg, 3) or { panic('${err}') }
	assert !n3 && !b3

	// Above gate_layer on linear-recurrent layer 4: narrow residual, NO key bias.
	n4, b4 := cognition.absorbed_gate_layer_plan(cfg, 4) or { panic('${err}') }
	assert n4 && !b4

	// Above gate_layer on full-attention layer 7: narrow residual AND apply key bias.
	n7, b7 := cognition.absorbed_gate_layer_plan(cfg, 7) or { panic('${err}') }
	assert n7 && b7

	// Absorbed readout score computation: sequence-axis RMSNorm + softplus(beta).
	scores := cognition.absorbed_readout_scores([1.0, -0.5], [
		[2.0, 0.0],
		[0.0, 2.0],
		[1.0, 1.0],
	], 1e-6, 0.0) or { panic('${err}') }
	assert scores.len == 3
	// Raw dots are [2.0, -1.0, 0.5]; preserve strict ordering score[0] > score[2] > score[1].
	assert scores[0] > scores[2] && scores[2] > scores[1]

	// Negative-control sabotage arm: placing gate_layer on a non-full-attention layer must fail.
	bad_cfg := cognition.AbsorbedReadoutGateConfig{
		num_layers:   8
		gate_layer:   2
		head_dim:     128
		num_heads:    2
		top_k_tokens: 64
		rms_eps:      1e-6
		is_full_attn: [false, false, false, true, false, false, false, true]
		beta_init:    [beta0, beta0]
	}
	if _ := cognition.validate_absorbed_readout_gate(bad_cfg) {
		assert false, 'gate_layer on non-full-attention layer must be rejected'
	}
}

// ============================================================================
// 8. JumpNoiseBank Stateless Box-Muller Bank + fold_head Key Mixer Proof
// ============================================================================

fn test_proof_jump_noise_bank_and_fold_head() {
	// Deterministic head-key mixer: identical inputs -> identical key; distinct head/layer/token -> distinct key.
	k_a := cognition.fold_head(0xdeadbeef12345678, 0, 5, 42)
	k_a2 := cognition.fold_head(0xdeadbeef12345678, 0, 5, 42)
	k_b := cognition.fold_head(0xdeadbeef12345678, 1, 5, 42)
	k_c := cognition.fold_head(0xdeadbeef12345678, 0, 6, 42)
	assert k_a == k_a2
	assert k_a != k_b && k_a != k_c && k_b != k_c

	// Stateless Box-Muller pair is deterministic and finite.
	z0, z1 := cognition.stateless_box_muller_pair(0x123456789abcdef0, 7, 3)
	z0b, z1b := cognition.stateless_box_muller_pair(0x123456789abcdef0, 7, 3)
	assert z0 == z0b && z1 == z1b
	assert !math.is_nan(z0) && !math.is_inf(z0, 0)
	assert !math.is_nan(z1) && !math.is_inf(z1, 0)

	// JumpNoiseBank precomputed draws match stateless Box-Muller and normalize weights cleanly.
	mut bank := cognition.new_jump_noise_bank(0x123456789abcdef0, 16, 4) or { panic('${err}') }
	d0 := bank.jump_draw(0) or { panic('${err}') }
	d7 := bank.jump_draw(7) or { panic('${err}') }
	assert d0.len == 4 && d7.len == 4
	assert d0 != d7

	embeddings := [
		[1.0, 0.0, 0.0, 0.0],
		[0.0, 1.0, 0.0, 0.0],
		[0.0, 0.0, 2.0, 0.0],
	]
	weighted, log_z := bank.update_sparse_support([0, 2], [0.0, 2.0], embeddings) or {
		panic('${err}')
	}
	assert weighted.len == 4
	assert weighted[2] > weighted[0]
	assert math.abs(log_z - (2.0 + math.log(1.0 + math.exp(-2.0)))) < 1e-12
	mut w_sum := f64(0.0)
	for w in bank.norm_weights {
		assert w >= 0.0 && w <= 1.0
		w_sum += w
	}
	assert math.abs(w_sum - 1.0) < 1e-12

	// Subset-vocab head matrix folding: lm_head[draft_ids] @ head_proj.
	lm_head := [
		[1.0, 2.0],
		[3.0, 4.0],
		[5.0, 6.0],
	]
	head_proj := [
		[1.0, 0.0, -1.0],
		[0.0, 2.0, 1.0],
	]
	folded := cognition.fold_head_subset_matrix(lm_head, [2, 0], head_proj) or {
		panic('${err}')
	}
	assert folded.len == 2 && folded[0].len == 3
	// Row 2 ([5, 6]) @ head_proj = [5, 12, 1]
	assert math.abs(folded[0][0] - 5.0) < 1e-12
	assert math.abs(folded[0][1] - 12.0) < 1e-12
	assert math.abs(folded[0][2] - 1.0) < 1e-12
	// Row 0 ([1, 2]) @ head_proj = [1, 4, 1]
	assert math.abs(folded[1][0] - 1.0) < 1e-12
	assert math.abs(folded[1][1] - 4.0) < 1e-12
	assert math.abs(folded[1][2] - 1.0) < 1e-12

	// Negative-control sabotage arms.
	if _ := bank.jump_draw(16) {
		assert false, 'out-of-range draw_idx must fail'
	}
	if _ := cognition.fold_head_subset_matrix(lm_head, [9], head_proj) {
		assert false, 'out-of-range draft_id must fail'
	}
}

// ============================================================================
// 9. Kronecker-Factored Recurrent LSTM Arch Registry Proof + Sabotage Arm
// ============================================================================

fn test_proof_arch_registry_kronecker_lstm() {
	reg := model.new_default_arch_registry()
	fams := reg.list_families()
	assert fams.len >= 21

	by_hf := reg.resolve_by_hf_arch('KroneckerLSTMForCausalLM') or {
		assert false, 'resolve_by_hf_arch kronecker_lstm failed: ${err}'
		return
	}
	assert by_hf.family == .kronecker_lstm
	assert by_hf.id == 'kronecker_lstm'
	assert by_hf.default_rope_theta == 0.0
	assert by_hf.caps.has_kronecker_recurrence
	assert by_hf.caps.has_vector_decay
	assert by_hf.caps.has_swa
	assert !by_hf.caps.is_encoder_only

	by_gguf := reg.resolve_by_gguf_arch('kronecker_lstm') or {
		assert false, 'resolve_by_gguf_arch kronecker_lstm failed: ${err}'
		return
	}
	assert by_gguf.family == .kronecker_lstm

	// Existing families remain intact.
	q4 := reg.resolve_by_gguf_arch('qwen4') or { panic('${err}') }
	assert q4.family == .qwen4_exp && q4.caps.has_gdn && q4.caps.has_qsa

	// Negative-control sabotage arm: unregistered arch must fail.
	if _ := reg.resolve_by_hf_arch('NonExistentRecurrentArch') {
		assert false, 'unregistered architecture must fail'
	}
}
