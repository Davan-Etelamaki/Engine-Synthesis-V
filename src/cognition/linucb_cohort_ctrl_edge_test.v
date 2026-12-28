// Adversarial negative and error-path tests for cognition adaptive controllers.
// Verifies fail-closed validation across invert_4x4, LinUcbBandit construction
// and updates, typed local PPR, MoE co-routing prefetch recommendations, and
// SkipGatedCompensator construction and forward application.
// Does not modify production state or require GPU hardware.
module cognition

import math

fn test_invert_4x4_singular_and_non_finite() {
	// All-zero singular matrix.
	zero_mat := [4][4]f64{}
	if _ := invert_4x4(zero_mat) {
		assert false, 'expected error for zero matrix'
	}

	// Rank-deficient matrix (row 1 == 2 * row 0).
	mut dep_mat := [4][4]f64{}
	dep_mat[0] = [f64(1.0), 2.0, 3.0, 4.0]!
	dep_mat[1] = [f64(2.0), 4.0, 6.0, 8.0]!
	dep_mat[2] = [f64(0.0), 0.0, 1.0, 0.0]!
	dep_mat[3] = [f64(0.0), 0.0, 0.0, 1.0]!
	if _ := invert_4x4(dep_mat) {
		assert false, 'expected error for linearly dependent singular matrix'
	}

	// Non-finite +Inf on diagonal pivot.
	mut inf_diag := [4][4]f64{}
	inf_diag[0][0] = math.inf(1)
	inf_diag[1][1] = 1.0
	inf_diag[2][2] = 1.0
	inf_diag[3][3] = 1.0
	if _ := invert_4x4(inf_diag) {
		assert false, 'expected error for +Inf diagonal pivot'
	}

	// Non-finite -Inf on diagonal pivot.
	mut ninf_diag := [4][4]f64{}
	ninf_diag[0][0] = math.inf(-1)
	ninf_diag[1][1] = 1.0
	ninf_diag[2][2] = 1.0
	ninf_diag[3][3] = 1.0
	if _ := invert_4x4(ninf_diag) {
		assert false, 'expected error for -Inf diagonal pivot'
	}

	// Non-finite NaN as sole non-zero pivot in column 0.
	mut nan_diag := [4][4]f64{}
	nan_diag[0][0] = math.nan()
	nan_diag[1][1] = 1.0
	nan_diag[2][2] = 1.0
	nan_diag[3][3] = 1.0
	if _ := invert_4x4(nan_diag) {
		assert false, 'expected error for NaN diagonal pivot'
	}

	// Non-finite values in off-diagonal / non-pivot entries must fail closed.
	for bad_val in [math.nan(), math.inf(1), math.inf(-1)] {
		mut bad_off := [4][4]f64{}
		for i := 0; i < 4; i++ {
			bad_off[i][i] = 1.0
		}
		bad_off[0][3] = bad_val
		if _ := invert_4x4(bad_off) {
			assert false, 'expected error for off-diagonal non-finite entry=${bad_val}'
		}
		mut bad_lower := [4][4]f64{}
		for i := 0; i < 4; i++ {
			bad_lower[i][i] = 1.0
		}
		bad_lower[3][1] = bad_val
		if _ := invert_4x4(bad_lower) {
			assert false, 'expected error for lower off-diagonal non-finite entry=${bad_val}'
		}
	}

	// Positive control: identity matrix inverts cleanly.
	mut id := [4][4]f64{}
	for i := 0; i < 4; i++ {
		id[i][i] = 1.0
	}
	inv_id := invert_4x4(id) or {
		assert false, 'unexpected error inverting identity: ${err}'
		return
	}
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			exp := if i == j { f64(1.0) } else { f64(0.0) }
			assert math.abs(inv_id[i][j] - exp) < 1e-12
		}
	}
}

fn test_linucb_bandit_constructor_and_runtime_guards() {
	// Invalid num_arms.
	for bad_arms in [0, -1, -16] {
		if _ := new_linucb_bandit(bad_arms, 0.5, 1.0, 10) {
			assert false, 'expected error for num_arms=${bad_arms}'
		}
	}
	// Invalid alpha (negative or non-finite).
	for bad_alpha in [f64(-0.01), math.nan(), math.inf(1), math.inf(-1)] {
		if _ := new_linucb_bandit(2, bad_alpha, 1.0, 10) {
			assert false, 'expected error for alpha=${bad_alpha}'
		}
	}
	// Invalid lambda (non-positive or non-finite).
	for bad_lambda in [f64(0.0), -1.0, math.nan(), math.inf(1), math.inf(-1)] {
		if _ := new_linucb_bandit(2, 0.5, bad_lambda, 10) {
			assert false, 'expected error for lambda=${bad_lambda}'
		}
	}
	// Invalid rebuild_interval.
	for bad_int in [0, -1, -100] {
		if _ := new_linucb_bandit(2, 0.5, 1.0, bad_int) {
			assert false, 'expected error for rebuild_interval=${bad_int}'
		}
	}

	// Valid bandit runtime boundary checks.
	mut b := new_linucb_bandit(2, 0.5, 1.0, 8) or {
		assert false, 'unexpected error constructing valid bandit: ${err}'
		return
	}
	x_ok := [f64(1.0), 0.0, 0.0, 0.0]!
	if _ := b.score_arm(-1, x_ok) {
		assert false, 'expected error for negative arm_idx in score_arm'
	}
	if _ := b.score_arm(2, x_ok) {
		assert false, 'expected error for OOB arm_idx in score_arm'
	}

	mut got_err := false
	b.update(-1, x_ok, 1.0) or { got_err = true }
	assert got_err, 'expected error for negative arm_idx in update'

	got_err = false
	b.update(2, x_ok, 1.0) or { got_err = true }
	assert got_err, 'expected error for OOB arm_idx in update'

	got_err = false
	b.update(0, x_ok, math.nan()) or { got_err = true }
	assert got_err, 'expected error for NaN reward in update'

	got_err = false
	b.update(0, x_ok, math.inf(1)) or { got_err = true }
	assert got_err, 'expected error for +Inf reward in update'

	x_nan := [f64(1.0), math.nan(), 0.0, 0.0]!
	got_err = false
	b.update(0, x_nan, 1.0) or { got_err = true }
	assert got_err, 'expected error for NaN feature in update'

	got_err = false
	b.rebuild_arm_inverse(-1) or { got_err = true }
	assert got_err, 'expected error for negative arm_idx in rebuild_arm_inverse'

	got_err = false
	b.rebuild_arm_inverse(2) or { got_err = true }
	assert got_err, 'expected error for OOB arm_idx in rebuild_arm_inverse'

	// Empty bandit select_arm fails closed.
	empty := LinUcbBandit{}
	if _, _ := empty.select_arm(x_ok) {
		assert false, 'expected error calling select_arm on empty bandit'
	}
}

fn test_margin_qualify_telemetry_ppr_edge_cases() {
	adj := {
		0: [TypedGraphEdge{
			target: 1
			kind:   .explicit_reference
		}]
	}

	// alpha outside (0, 1) or non-finite.
	for bad_alpha in [f64(-0.1), 0.0, 1.0, 1.5, math.nan(), math.inf(1), math.inf(-1)] {
		cfg := TypedPprConfig{
			alpha:               bad_alpha
			epsilon:             1e-4
			max_node_expansions: 16
			max_edge_visits:     64
		}
		if _ := run_typed_local_ppr(adj, 0, cfg) {
			assert false, 'expected error for alpha=${bad_alpha}'
		}
	}

	// epsilon <= 0 or non-finite.
	for bad_eps in [f64(0.0), -1e-4, math.nan(), math.inf(1), math.inf(-1)] {
		cfg := TypedPprConfig{
			alpha:               0.15
			epsilon:             bad_eps
			max_node_expansions: 16
			max_edge_visits:     64
		}
		if _ := run_typed_local_ppr(adj, 0, cfg) {
			assert false, 'expected error for epsilon=${bad_eps}'
		}
	}

	// Negative expansion budgets.
	if _ := run_typed_local_ppr(adj, 0, TypedPprConfig{
		alpha:               0.15
		epsilon:             1e-4
		max_node_expansions: -1
		max_edge_visits:     64
	}) {
		assert false, 'expected error for negative max_node_expansions'
	}
	if _ := run_typed_local_ppr(adj, 0, TypedPprConfig{
		alpha:               0.15
		epsilon:             1e-4
		max_node_expansions: 16
		max_edge_visits:     -1
	}) {
		assert false, 'expected error for negative max_edge_visits'
	}
}

fn test_margin_qualify_telemetry_corouting_edge_cases() {
	// Empty expert_counts.
	if _ := recommend_corouting_prefetch(100, []int{}, [][]int{}, 0, 2, 1, 0.0) {
		assert false, 'expected error for empty expert_counts'
	}
	// Mismatched expert_counts / co_counts outer length.
	if _ := recommend_corouting_prefetch(100, [10, 20], [[10, 5]], 0, 2, 1, 0.0) {
		assert false, 'expected error for outer co_counts length mismatch'
	}
	// Mismatched co_counts row length for trigger_expert.
	if _ := recommend_corouting_prefetch(100, [10, 20], [[10], [5, 20]], 0, 2, 1, 0.0) {
		assert false, 'expected error for inner co_counts row length mismatch'
	}
	// trigger_expert out of range (negative and >= len).
	co_ok := [[10, 5], [5, 20]]
	if _ := recommend_corouting_prefetch(100, [10, 20], co_ok, -1, 2, 1, 0.0) {
		assert false, 'expected error for negative trigger_expert'
	}
	if _ := recommend_corouting_prefetch(100, [10, 20], co_ok, 2, 2, 1, 0.0) {
		assert false, 'expected error for trigger_expert >= n_exp'
	}
	// Invalid top_k and min_lift.
	if _ := recommend_corouting_prefetch(100, [10, 20], co_ok, 0, 0, 1, 0.0) {
		assert false, 'expected error for top_k=0'
	}
	if _ := recommend_corouting_prefetch(100, [10, 20], co_ok, 0, 1, 1, -0.5) {
		assert false, 'expected error for negative min_lift'
	}
	if _ := recommend_corouting_prefetch(100, [10, 20], co_ok, 0, 1, 1, math.nan()) {
		assert false, 'expected error for NaN min_lift'
	}
}

fn test_loop_riccati_gear_compensator_edge_cases() {
	down_ok := []f64{len: 8, init: 0.1}
	up_ok := []f64{len: 8, init: 0.1}

	// Non-positive hidden_dim or rank.
	for bad_dim in [0, -1, -4] {
		if _ := new_skip_gated_compensator(bad_dim, 2, 1.0, down_ok, up_ok) {
			assert false, 'expected error for hidden_dim=${bad_dim}'
		}
	}
	for bad_rank in [0, -1, -2] {
		if _ := new_skip_gated_compensator(4, bad_rank, 1.0, down_ok, up_ok) {
			assert false, 'expected error for rank=${bad_rank}'
		}
	}

	// Non-finite scale.
	for bad_scale in [math.nan(), math.inf(1), math.inf(-1)] {
		if _ := new_skip_gated_compensator(4, 2, bad_scale, down_ok, up_ok) {
			assert false, 'expected error for non-finite scale=${bad_scale}'
		}
	}

	// Length mismatch for down_w and up_w.
	if _ := new_skip_gated_compensator(4, 2, 1.0, []f64{len: 7}, up_ok) {
		assert false, 'expected error for down_w length mismatch'
	}
	if _ := new_skip_gated_compensator(4, 2, 1.0, down_ok, []f64{len: 9}) {
		assert false, 'expected error for up_w length mismatch'
	}

	comp := new_skip_gated_compensator(4, 2, 1.0, down_ok, up_ok) or {
		assert false, 'unexpected error constructing valid compensator: ${err}'
		return
	}

	// x.len != hidden_dim.
	for bad_len in [0, 3, 5] {
		if _ := comp.apply([]f64{len: bad_len}, 0.5) {
			assert false, 'expected error for x.len=${bad_len}'
		}
	}

	// Out-of-range and non-finite gate_g.
	x_ok := [f64(1.0), 2.0, 3.0, 4.0]
	for bad_gate in [f64(-0.01), 1.01, math.nan(), math.inf(1), math.inf(-1)] {
		if _ := comp.apply(x_ok, bad_gate) {
			assert false, 'expected error for gate_g=${bad_gate}'
		}
	}
}

fn test_absorbed_readout_gate_and_counterfactual_boundaries() {
	// num_layers < 2 must fail closed.
	for bad_layers in [-1, 0, 1] {
		bad_cfg := AbsorbedReadoutGateConfig{
			num_layers:   bad_layers
			gate_layer:   0
			head_dim:     16
			num_heads:    2
			top_k_tokens: 4
			rms_eps:      1e-6
			is_full_attn: [true]
			beta_init:    [0.1, 0.2]
		}
		if _ := validate_absorbed_readout_gate(bad_cfg) {
			assert false, 'expected error for num_layers=${bad_layers}'
		}
	}
	// Positive control: valid absorbed readout gate config passes.
	ok_cfg := AbsorbedReadoutGateConfig{
		num_layers:   2
		gate_layer:   0
		head_dim:     16
		num_heads:    2
		top_k_tokens: 4
		rms_eps:      1e-6
		is_full_attn: [true, true]
		beta_init:    [0.1, 0.2]
	}
	validate_absorbed_readout_gate(ok_cfg) or {
		assert false, 'unexpected error for valid AbsorbedReadoutGateConfig: ${err}'
	}

	// Counterfactual narrow-block boundary checks: proposed <= 0 or empty arms return 0.
	x_ok := [f64(1.0), 0.5, 0.0, 0.0]!
	mut b := new_linucb_bandit(3, 0.5, 1.0, 8) or {
		assert false, 'unexpected error constructing bandit: ${err}'
		return
	}
	assert counterfactual_narrow_accepted(0, 2) == 0
	assert counterfactual_narrow_accepted(2, 0) == 0
	assert counterfactual_narrow_accepted(5, 2) == 2
	assert b.observe_counterfactual_narrow_blocks(x_ok, 0, 2, 10.0) == 0
	assert b.observe_counterfactual_narrow_blocks(x_ok, -2, 2, 10.0) == 0
	mut empty_b := LinUcbBandit{}
	assert empty_b.observe_counterfactual_narrow_blocks(x_ok, 2, 1, 10.0) == 0
	assert b.observe_counterfactual_narrow_blocks(x_ok, 2, 1, 10.0) == 2

	// Shadow replay empty-events guard must fail closed.
	replay_th := ReplayGateThresholds{
		min_segment_events:        1
		min_reward_delta:          0.0
		max_latency_regression_ms: 1.0
	}
	if _ := evaluate_shadow_replay([]ReplayEvent{}, replay_th) {
		assert false, 'expected error for empty events in evaluate_shadow_replay'
	}
}
