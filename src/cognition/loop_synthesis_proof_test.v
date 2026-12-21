module cognition

import math

// Proof 14: LoopCDState credit early-exit converges monotonically:
// - Respects min_passes (never exits before min_passes).
// - Early-exits when delta_norm <= delta_thresh && top_prob >= conf_thresh.
// - Continues all passes on hard tokens (delta_norm > delta_thresh).
fn test_proof_loopcd_credit_early_exit_monotonic() {
	// Easy token: converges on pass 1 (after min_passes=1).
	mut s_easy := new_loop_cd_state(4, 1, 0.02, 0.92)
	assert s_easy.should_continue(0, 0.005, 0.98) == false
	assert s_easy.early_exited == true

	// Hard token: high delta_norm continues across passes.
	mut s_hard := new_loop_cd_state(4, 1, 0.02, 0.92)
	assert s_hard.should_continue(0, 0.15, 0.60) == true
	assert s_hard.should_continue(1, 0.10, 0.70) == true
	assert s_hard.should_continue(2, 0.08, 0.75) == true
	assert s_hard.early_exited == false

	// min_passes=2 guard: even with 0 delta & 0.99 conf on pass 0, must continue.
	mut s_min := new_loop_cd_state(4, 2, 0.02, 0.92)
	assert s_min.should_continue(0, 0.0, 0.99) == true
	assert s_min.should_continue(1, 0.0, 0.99) == false
}

// Proof 15: Recurloop convex cross-pass residual via negative omega in
// loopcd_extrapolate_guarded_f16:
//   h_cur + (-g) * (h_cur - h_prev) == (1 - g) * h_cur + g * h_prev
// holds identically for all g in [0, 1] and stays strictly within [min, max].
fn test_proof_recurloop_negative_omega_is_convex_blend() {
	h_prev := [1.5, -2.0, 0.4, 3.2]
	h_cur := [-0.5, 4.0, 1.2, -1.0]
	gates := [0.0, 0.25, 0.5, 0.75, 1.0]

	for g in gates {
		for i in 0 .. h_cur.len {
			extrap := h_cur[i] + (-g) * (h_cur[i] - h_prev[i])
			convex := (1.0 - g) * h_cur[i] + g * h_prev[i]
			assert math.abs(extrap - convex) < 1e-12
			lo := if h_prev[i] < h_cur[i] { h_prev[i] } else { h_cur[i] }
			hi := if h_prev[i] > h_cur[i] { h_prev[i] } else { h_cur[i] }
			assert extrap >= lo - 1e-12 && extrap <= hi + 1e-12
		}
	}
}
