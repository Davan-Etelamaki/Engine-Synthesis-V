// Scope: Margin qualification, typed local PPR, GDN decay, MoE prefetch, and Cauchy-Schwarz certificates.
// Targets: qualification gate, PPR edge conservation, decay half-life, fragility tripwire, and top-k bounds.
// Invariants: canonical edge weight ordering, sound top-k certificates, and active sabotage detection.
module main

import cognition
import math

// ============================================================================
// 1. Fail-Closed Margin-vs-Error Qualification Gate Proof + Sabotage Arms
// ============================================================================

fn test_proof_margin_qualification_gate_and_sabotage() {
	cfg := cognition.default_margin_gate_config()
	assert math.abs(cfg.max_error - 0.1) < 1e-12
	assert math.abs(cfg.min_delta - 0.05) < 1e-12

	// Passing binary margin: |1.20 - 0.80| = 0.40 > 2*0.08 + 0.05 = 0.21.
	v_pass := cognition.qualify_binary_margin(1.20, 0.80, 0.08, cfg)
	assert v_pass.passed
	assert v_pass.winner_idx == 0
	assert v_pass.runner_up_idx == 1
	assert v_pass.reason == .passed
	assert math.abs(v_pass.margin - 0.40) < 1e-12
	assert math.abs(v_pass.required_margin - 0.21) < 1e-12
	assert cognition.finalize_margin_decision(v_pass, 1) == 0

	// Triangle inequality soundness sweep: for any perturbation |delta_j| <= e,
	// whenever qualify_scores_margin passes, approximate argmax == exact argmax.
	ref_scores := [f64(0.30), 1.50, 0.90, 0.45]
	e_bound := 0.09
	mut rng_state := u64(0x9e3779b97f4a7c15)
	mut certified_checks := 0
	for _ in 0 .. 200 {
		mut approx := []f64{len: ref_scores.len}
		for j := 0; j < ref_scores.len; j++ {
			rng_state = rng_state * u64(6364136223846793005) + u64(1442695040888963407)
			u := f64((rng_state >> 11) & u64(0x1fffffffffffff)) / f64(u64(1) << 53)
			pert := (2.0 * u - 1.0) * e_bound
			approx[j] = ref_scores[j] + pert
		}
		verdict := cognition.qualify_scores_margin(approx, e_bound, cfg)
		if verdict.passed {
			certified_checks++
			assert verdict.winner_idx == 1
		}
	}
	assert certified_checks == 200

	// Exact boundary equality (margin == 2*e + delta) must fail closed.
	v_eq := cognition.qualify_binary_margin(1.21, 1.00, 0.08, cfg)
	assert !v_eq.passed
	assert v_eq.reason == .margin_below_bound
	assert v_eq.winner_idx == -1
	assert cognition.finalize_margin_decision(v_eq, 1) == 1

	// Negative-control sabotage arms: error above max_error, NaN/Inf, negative error, <2 candidates.
	v_err := cognition.qualify_binary_margin(5.0, 0.0, 0.15, cfg)
	assert !v_err.passed && v_err.reason == .error_exceeds_limit

	v_nan := cognition.qualify_binary_margin(math.nan(), 0.0, 0.01, cfg)
	assert !v_nan.passed && v_nan.reason == .non_finite_input

	v_inf := cognition.qualify_scores_margin([f64(1.0), math.inf(1), 0.2], 0.01, cfg)
	assert !v_inf.passed && v_inf.reason == .non_finite_input

	v_neg_err := cognition.qualify_binary_margin(2.0, 0.0, -0.01, cfg)
	assert !v_neg_err.passed && v_neg_err.reason == .non_finite_input

	v_short := cognition.qualify_scores_margin([f64(1.0)], 0.01, cfg)
	assert !v_short.passed && v_short.reason == .insufficient_candidates

	bad_cfg := cognition.MarginGateConfig{
		max_error: -0.1
		min_delta: 0.05
	}
	v_bad_cfg := cognition.qualify_binary_margin(2.0, 0.0, 0.01, bad_cfg)
	assert !v_bad_cfg.passed && v_bad_cfg.reason == .invalid_config
}

// ============================================================================
// 2. Pre-Expansion Budget-Checked Typed Local PPR Proof + Sabotage Arms
// ============================================================================

fn test_proof_typed_local_ppr_conservation_and_budget_sabotage() {
	// Verify canonical typed edge weight ordering.
	assert cognition.typed_edge_weight(.explicit_reference) == 2.0
	assert cognition.typed_edge_weight(.adjacency) == 1.0
	assert cognition.typed_edge_weight(.containment) == 0.5
	assert cognition.typed_edge_weight(.geometric_neighbor) == 0.25

	// Build a heterogeneous graph with all 4 edge types + a dangling node (node 4).
	mut adj := map[int][]cognition.TypedGraphEdge{}
	adj[0] = [
		cognition.TypedGraphEdge{
			target: 1
			kind:   .explicit_reference
		},
		cognition.TypedGraphEdge{
			target: 2
			kind:   .adjacency
		},
		cognition.TypedGraphEdge{
			target: 3
			kind:   .containment
		},
		cognition.TypedGraphEdge{
			target: 4
			kind:   .geometric_neighbor
		},
	]
	adj[1] = [
		cognition.TypedGraphEdge{
			target: 0
			kind:   .adjacency
		},
		cognition.TypedGraphEdge{
			target: 2
			kind:   .explicit_reference
		},
	]
	adj[2] = [
		cognition.TypedGraphEdge{
			target: 1
			kind:   .adjacency
		},
	]
	adj[3] = [
		cognition.TypedGraphEdge{
			target: 4
			kind:   .containment
		},
	]
	// Node 4 has no outgoing edges (dangling node).

	cfg := cognition.default_typed_ppr_config()
	res := cognition.run_typed_local_ppr(adj, 0, cfg) or {
		assert false, 'run_typed_local_ppr failed: ${err}'
		return
	}
	assert res.stop_reason == .converged
	assert math.abs((res.total_score_mass + res.total_residual_mass) - 1.0) < 1e-12
	assert res.total_residual_mass < 1e-3

	// Explicit reference neighbor (1) must outrank lower-weight containment neighbor (3).
	assert res.scores[1] > res.scores[3]

	top3 := cognition.top_ppr_nodes(res, 3)
	assert top3.len == 3
	assert top3[0].score >= top3[1].score && top3[1].score >= top3[2].score
	assert cognition.top_ppr_nodes(res, 0).len == 0

	// Sabotage arm A: pre-expansion atomic edge budget check.
	// Node 0 has degree 4; with max_edge_visits = 3, node 0 must NOT be partially expanded.
	edge_cap_cfg := cognition.TypedPprConfig{
		alpha:               0.15
		epsilon:             1e-5
		max_node_expansions: 100
		max_edge_visits:     3
	}
	res_ecap := cognition.run_typed_local_ppr(adj, 0, edge_cap_cfg) or { panic('${err}') }
	assert res_ecap.stop_reason == .edge_budget_exhausted
	assert res_ecap.nodes_expanded == 0
	assert res_ecap.edges_visited == 0
	assert math.abs(res_ecap.total_residual_mass - 1.0) < 1e-12
	assert math.abs(res_ecap.total_score_mass) < 1e-12

	// Sabotage arm B: node budget exhaustion still preserves exact probability conservation.
	node_cap_cfg := cognition.TypedPprConfig{
		alpha:               0.15
		epsilon:             1e-5
		max_node_expansions: 2
		max_edge_visits:     100
	}
	res_ncap := cognition.run_typed_local_ppr(adj, 0, node_cap_cfg) or { panic('${err}') }
	assert res_ncap.stop_reason == .node_budget_exhausted
	assert res_ncap.nodes_expanded == 2
	assert math.abs((res_ncap.total_score_mass + res_ncap.total_residual_mass) - 1.0) < 1e-12

	// Sabotage arm C: invalid alpha / epsilon / negative budget must return error.
	if _ := cognition.run_typed_local_ppr(adj, 0, cognition.TypedPprConfig{
		alpha: 1.0
	})
	{
		assert false, 'alpha == 1.0 must be rejected'
	}
	if _ := cognition.run_typed_local_ppr(adj, 0, cognition.TypedPprConfig{
		epsilon: 0.0
	})
	{
		assert false, 'epsilon <= 0 must be rejected'
	}
	if _ := cognition.run_typed_local_ppr(adj, 0, cognition.TypedPprConfig{
		max_node_expansions: -1
	})
	{
		assert false, 'negative node budget must be rejected'
	}
}

// ============================================================================
// 3. GDN Decay Half-Life & Recurrent State Health Evaluator Proof + Sabotage
// ============================================================================

fn test_proof_gdn_decay_half_life_and_sabotage() {
	cfg := cognition.default_gdn_decay_audit_config()

	// Log-spaced position buckets: 0-31, 32-127, 128-511, 512-2047, 2048-8191, 8192+.
	assert cognition.gdn_position_bucket(0) == 0
	assert cognition.gdn_position_bucket(31) == 0
	assert cognition.gdn_position_bucket(32) == 1
	assert cognition.gdn_position_bucket(127) == 1
	assert cognition.gdn_position_bucket(128) == 2
	assert cognition.gdn_position_bucket(511) == 2
	assert cognition.gdn_position_bucket(512) == 3
	assert cognition.gdn_position_bucket(2047) == 3
	assert cognition.gdn_position_bucket(2048) == 4
	assert cognition.gdn_position_bucket(8191) == 4
	assert cognition.gdn_position_bucket(8192) == 5

	// Static checkpoint audit: a_log = -2.0, dt_bias = -1.0 -> healthy retention & finite half-life.
	rep_static := cognition.eval_gdn_static_head_decay(3, 7, -2.0, -1.0, cfg)
	assert rep_static.layer_idx == 3 && rep_static.head_idx == 7
	assert rep_static.g_mean < 0.0
	assert rep_static.lambda_eff > 0.0 && rep_static.lambda_eff < 1.0
	assert math.abs(rep_static.half_life_tokens - (math.ln2 / math.abs(rep_static.g_mean))) < 1e-12
	assert rep_static.health == .healthy

	// Live runtime health check across sequence bucket 4.
	rep_live := cognition.eval_gdn_live_head_health(5, 2, 4096, -0.05, 0.35, 4.2, cfg)
	assert rep_live.position_bucket == 4
	assert rep_live.health == .healthy
	assert math.abs(rep_live.half_life_tokens - (math.ln2 / 0.05)) < 1e-12

	// Zero-write decay proof: rms(N) / rms(0) == exp(N * g).
	g_const := -0.025
	rms0 := 3.5
	steps := 40
	rms_n := rms0 * math.exp(f64(steps) * g_const)
	assert cognition.verify_gdn_zero_write_decay(rms0, rms_n, steps, g_const, 1e-4)

	// Negative-control sabotage arms: drifted RMS, over-decayed, unstable, saturated, NaN.
	assert !cognition.verify_gdn_zero_write_decay(rms0, rms_n * 1.05, steps, g_const, 1e-4)
	assert !cognition.verify_gdn_zero_write_decay(rms0, rms_n, steps, 0.01, 1e-4)

	rep_dead := cognition.eval_gdn_live_head_health(0, 0, 10, -5.0, 0.5, 1.0, cfg)
	assert rep_dead.health == .over_decayed

	rep_unstable := cognition.eval_gdn_live_head_health(0, 0, 10, 0.001, 0.5, 1.0, cfg)
	assert rep_unstable.health == .unstable_retention

	rep_sat := cognition.eval_gdn_live_head_health(0, 0, 10, -0.05, 0.5, 250.0, cfg)
	assert rep_sat.health == .state_saturated

	rep_nan := cognition.eval_gdn_static_head_decay(0, 0, math.nan(), 0.0, cfg)
	assert rep_nan.health == .non_finite
}

// ============================================================================
// 4. MoE Co-Routing Prefetch Recommender & Router Health Proof + Sabotage
// ============================================================================

fn test_proof_moe_corouting_prefetch_and_sabotage() {
	// REAP importance: low-freq high-norm expert beats high-freq tiny-norm expert.
	reap_heavy := cognition.compute_reap_importance(50.0, 10) // 5.0
	reap_light := cognition.compute_reap_importance(20.0, 100) // 0.2
	assert reap_heavy > reap_light
	assert cognition.compute_reap_importance(10.0, 0) == 0.0

	// Co-routing independence lift mathematical identities:
	// 10% co-occurrence with 10% marginals => lift = 0.1 / (0.1 * 0.1) = 10.0.
	lift_strong := cognition.compute_corouting_lift(1000, 100, 100, 100, 5)
	assert math.abs(lift_strong - 10.0) < 1e-12
	// Independent selections: 10% * 10% = 1% co-occurrence => lift = 1.0.
	lift_indep := cognition.compute_corouting_lift(1000, 100, 100, 10, 5)
	assert math.abs(lift_indep - 1.0) < 1e-12
	// Below min_co_count noise floor returns 0.0.
	assert cognition.compute_corouting_lift(1000, 10, 10, 3, 5) == 0.0

	// Top-K prefetch recommendation ranking.
	counts := [100, 100, 200, 100]
	co := [
		[100, 80, 40, 2], // trigger=0: lift(0,1)=8.0, lift(0,2)=2.0, lift(0,3) filtered (<min_co=5)
		[80, 100, 20, 10],
		[40, 20, 200, 20],
		[2, 10, 20, 100],
	]
	rec := cognition.recommend_corouting_prefetch(1000, counts, co, 0, 2, 5, 1.5) or {
		assert false, 'recommend_corouting_prefetch failed: ${err}'
		return
	}
	assert rec.trigger_expert == 0
	assert rec.candidates.len == 2
	assert rec.candidates[0].expert_id == 1 && math.abs(rec.candidates[0].lift - 8.0) < 1e-12
	assert rec.candidates[1].expert_id == 2 && math.abs(rec.candidates[1].lift - 2.0) < 1e-12

	// Router health: uniform over 4 experts => normalized_entropy == 1.0, effective_experts == 4.0.
	h_unif := cognition.eval_moe_router_health([f64(0.25), 0.25, 0.25, 0.25], [f64(0.10), 0.20], 0) or {
		panic('${err}')
	}
	assert math.abs(h_unif.normalized_entropy - 1.0) < 1e-12
	assert math.abs(h_unif.effective_experts - 4.0) < 1e-12
	assert math.abs(h_unif.mean_top1_top2_margin - 0.15) < 1e-12
	assert h_unif.all_selected_pruned_tokens == 0

	// Collapsed router => normalized_entropy == 0.0, effective_experts == 1.0.
	h_coll := cognition.eval_moe_router_health([f64(1.0), 0.0, 0.0, 0.0], [f64(0.9)], 0) or {
		panic('${err}')
	}
	assert math.abs(h_coll.normalized_entropy) < 1e-12
	assert math.abs(h_coll.effective_experts - 1.0) < 1e-12

	// Pruning safety sabotage arm: threshold above every weight still preserves max-weight expert.
	mask := cognition.safe_confidence_prune_mask([f64(0.12), 0.31, 0.25, 0.08], 0.95)
	assert mask == [false, true, false, false]

	// Invalid inputs rejected.
	if _ := cognition.recommend_corouting_prefetch(1000, counts, co, 9, 2, 5, 1.0) {
		assert false, 'out-of-range trigger_expert must fail'
	}
	if _ := cognition.eval_moe_router_health([f64(1.0)], [f64(0.1)], 0) {
		assert false, '<2 experts must fail'
	}
}

// ============================================================================
// 5. Quantization Fragility & Underflow Tripwire Proof + Sabotage Arms
// ============================================================================

fn test_proof_quant_fragility_tripwire_and_sabotage() {
	cfg := cognition.default_quant_fragility_config()

	orig := [f64(1.0), -0.5, 2.0, -1.5, 0.0, 0.25]
	// Identity quantization: SQNR == 999 dB, zero fraction == 0.0.
	sqnr_id := cognition.compute_sqnr_db(orig, orig) or { panic('${err}') }
	assert math.abs(sqnr_id - cognition.quant_sqnr_clamp_db) < 1e-12
	zf_id := cognition.compute_qdq_zero_fraction(orig, orig) or { panic('${err}') }
	assert math.abs(zf_id) < 1e-12

	// Tail-25% KL fragility: 8 positions -> tail25 is [6, 7].
	// Perturbing early positions [0..5] only must leave tail25_kl == 0.0!
	base_p := [
		[f64(0.7), 0.3],
		[f64(0.6), 0.4],
		[f64(0.5), 0.5],
		[f64(0.8), 0.2],
		[f64(0.4), 0.6],
		[f64(0.9), 0.1],
		[f64(0.75), 0.25],
		[f64(0.20), 0.80],
	]
	mut early_only_q := base_p.clone()
	early_only_q[0] = [f64(0.1), 0.9]
	early_only_q[3] = [f64(0.2), 0.8]
	kl_early := cognition.compute_tail25_kl_fragility(base_p, early_only_q) or { panic('${err}') }
	assert math.abs(kl_early) < 1e-12

	// Perturbing tail positions [6, 7] yields strictly positive KL (Gibbs' inequality).
	mut tail_q := base_p.clone()
	tail_q[6] = [f64(0.25), 0.75]
	tail_q[7] = [f64(0.70), 0.30]
	kl_tail := cognition.compute_tail25_kl_fragility(base_p, tail_q) or { panic('${err}') }
	assert kl_tail > 0.2

	// Healthy layer passes tripwire.
	rep_ok := cognition.eval_quant_fragility_tripwire(4, 0.01, 24.5, 23.0, 0.02, cfg)
	assert !rep_ok.tripped && rep_ok.status == .ok
	assert math.abs(rep_ok.sqnr_gap_db - 1.5) < 1e-12

	// Sabotage arm A: underflow collapse (scaling below deployed floor zeros 4 of 5 non-zeros -> 0.8).
	underflowed := [f64(0.0), 0.0, 1.0, 0.0, 0.0, 0.0]
	zf_bad := cognition.compute_qdq_zero_fraction(orig, underflowed) or { panic('${err}') }
	assert math.abs(zf_bad - 0.8) < 1e-12
	rep_uf := cognition.eval_quant_fragility_tripwire(4, 0.01, 24.0, 23.0, zf_bad, cfg)
	assert rep_uf.tripped && rep_uf.status == .underflow_zero_spike

	// Sabotage arm B: deployed-vs-ideal SQNR gap > 3 dB trips deployed_scale_gap.
	rep_gap := cognition.eval_quant_fragility_tripwire(4, 0.01, 25.0, 19.5, 0.01, cfg)
	assert rep_gap.tripped && rep_gap.status == .deployed_scale_gap

	// Sabotage arm C: tail-25% KL > max_tail25_kl trips kl_fragility_exceeded.
	rep_kl := cognition.eval_quant_fragility_tripwire(4, kl_tail, 25.0, 24.5, 0.01, cfg)
	assert rep_kl.tripped && rep_kl.status == .kl_fragility_exceeded

	// Sabotage arm D: NaN metric trips non_finite_metric.
	rep_nan := cognition.eval_quant_fragility_tripwire(4, math.nan(), 25.0, 24.5, 0.01, cfg)
	assert rep_nan.tripped && rep_nan.status == .non_finite_metric
}

// ============================================================================
// 6. Cauchy-Schwarz Top-K Certificate Verification Report Proof + Sabotage
// ============================================================================

fn test_proof_cauchy_schwarz_topk_certificate_and_sabotage() {
	n_items := 256
	dim := 32
	top_k := 8

	// Deterministically synthesize exact keys X, 4-bit quantized keys X_hat, and query q.
	mut rng := u64(0x123456789abcdef1)
	mut x_exact := [][]f64{len: n_items, init: []f64{len: dim}}
	mut x_quant := [][]f64{len: n_items, init: []f64{len: dim}}
	mut padded_errs := []f64{len: n_items}

	for i := 0; i < n_items; i++ {
		mut err_sq := f64(0.0)
		// Give first 12 items a distinct strong cluster along dim 0..3 so pruning is substantial.
		boost := if i < 12 { 3.0 } else { 0.0 }
		for d := 0; d < dim; d++ {
			rng = rng * u64(6364136223846793005) + u64(1)
			u := f64((rng >> 11) & u64(0x1fffffffffffff)) / f64(u64(1) << 53)
			val := (2.0 * u - 1.0) + (if d < 4 { boost } else { 0.0 })
			x_exact[i][d] = val
			// Quantize to step 0.25 (simulating low-bit quantization).
			qval := math.round(val * 4.0) / 4.0
			x_quant[i][d] = qval
			diff := val - qval
			err_sq += diff * diff
		}
		l2_err := math.sqrt(err_sq)
		padded_errs[i] = cognition.pad_residual_l2_error(l2_err, dim, cognition.cert_eps_f64) or {
			panic('${err}')
		}
		assert padded_errs[i] > l2_err
	}

	// Build query emphasizing dims 0..3 so boosted items separate cleanly from the tail.
	mut q := []f64{len: dim}
	mut q_norm_sq := f64(0.0)
	for d := 0; d < dim; d++ {
		q[d] = if d < 4 { 1.0 } else { 0.05 }
		q_norm_sq += q[d] * q[d]
	}
	q_norm := math.sqrt(q_norm_sq)

	mut exact_scores := []f64{len: n_items}
	mut approx_scores := []f64{len: n_items}
	mut abs_dots := []f64{len: n_items}
	for i := 0; i < n_items; i++ {
		mut es := f64(0.0)
		mut ap := f64(0.0)
		mut ad := f64(0.0)
		for d := 0; d < dim; d++ {
			es += x_exact[i][d] * q[d]
			ap += x_quant[i][d] * q[d]
			ad += math.abs(x_quant[i][d]) * math.abs(q[d])
		}
		exact_scores[i] = es
		approx_scores[i] = ap
		abs_dots[i] = ad
	}

	report := cognition.build_cauchy_schwarz_cert_report(approx_scores, abs_dots, padded_errs,
		q_norm, dim, top_k, cognition.cert_eps_f64) or {
		assert false, 'build_cauchy_schwarz_cert_report failed: ${err}'
		return
	}
	assert report.total_items == n_items
	assert report.top_k == top_k
	assert report.pruned_count > 100
	assert report.pruned_fraction > 0.4

	ver := cognition.verify_retrieval_cert_against_exact(report, exact_scores) or {
		assert false, 'verify_retrieval_cert_against_exact failed: ${err}'
		return
	}
	assert ver.certified_sound
	assert ver.violation_count == 0
	assert ver.exact_topk_ids.len == top_k

	// Negative-control sabotage arm: zeroing out error radii while injecting a true top-1 key
	// whose approximate score was pushed down causes a false exclusion that verification MUST catch.
	mut sabotaged_errs := []f64{len: n_items, init: 0.0}
	mut sabotaged_approx := approx_scores.clone()
	mut sabotaged_exact := exact_scores.clone()
	sabotaged_approx[n_items - 1] = -10.0
	sabotaged_exact[n_items - 1] = 100.0
	bad_report := cognition.build_cauchy_schwarz_cert_report(sabotaged_approx, abs_dots,
		sabotaged_errs, q_norm, dim, top_k, cognition.cert_eps_f64) or { panic('${err}') }
	bad_ver := cognition.verify_retrieval_cert_against_exact(bad_report, sabotaged_exact) or {
		panic('${err}')
	}
	assert !bad_ver.certified_sound
	assert bad_ver.violation_count >= 1
	assert (n_items - 1) in bad_ver.missing_ids

	// Invalid pad_residual_l2_error inputs rejected.
	if _ := cognition.pad_residual_l2_error(-0.1, dim, cognition.cert_eps_f64) {
		assert false, 'negative l2_err must fail'
	}
	if _ := cognition.build_cauchy_schwarz_cert_report(approx_scores, abs_dots, padded_errs,
		q_norm, dim, 0, cognition.cert_eps_f64)
	{
		assert false, 'top_k == 0 must fail'
	}
}
