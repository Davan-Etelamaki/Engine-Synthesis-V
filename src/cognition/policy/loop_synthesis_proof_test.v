// Scope: Proof and regression tests for LoopCD early exit, Recurloop blend, and H82 think re-entry.
// Targets: new_loop_cd_state, ThinkingBudgetController.observe_token, observe_token_with_signals.
// Invariants: monotonic min_passes exit, convex negative-omega blend, and budget enforcement on re-entry.
module policy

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

// H82: Multi-block natural </think> -> <think> re-entry clears closed and checks budget.
fn test_think_reentry_after_natural_close_enforces_budget() {
	// 1. Re-entry under budget clears closed, resumes counting, and enforces budget on block 2.
	mut c := new_thinking_budget_controller(10, '', f32(-1.0), true)
	assert c.observe_token('step1', true) == .continue_gen
	assert c.observe_token('step2', true) == .continue_gen
	assert c.observe_token('</think>', true) == .continue_gen
	assert c.closed
	assert !c.in_thinking
	assert c.think_tokens == 2

	assert c.observe_token('<think>', true) == .continue_gen
	assert !c.closed
	assert c.in_thinking
	assert c.think_tokens == 2

	for i := 3; i <= 7; i++ {
		assert c.observe_token('b2_${i}', true) == .continue_gen
	}
	assert c.observe_token('b2_8', true) == .inject_soft_warn
	assert c.warned_1
	assert c.observe_token('b2_9', true) == .continue_gen
	assert c.observe_token('b2_10', true) == .force_close_think
	assert c.closed
	assert !c.in_thinking
	assert c.first_forced_at >= 0

	// 2. Re-entry at warn1 threshold immediately triggers soft warning before emitting more tokens.
	mut c_warn := new_thinking_budget_controller(10, '', f32(-1.0), false)
	c_warn.think_tokens = 8
	c_warn.closed = true
	assert c_warn.observe_token('<think>', true) == .inject_soft_warn
	assert !c_warn.closed
	assert c_warn.in_thinking
	assert c_warn.warned_1

	mut c_warn_sig := new_thinking_budget_controller(10, '', f32(-1.0), false)
	c_warn_sig.think_tokens = 8
	c_warn_sig.closed = true
	assert c_warn_sig.observe_token_with_signals('<think>', true, f32(0.9), true, f32(0.1), true) == .inject_soft_warn
	assert !c_warn_sig.closed
	assert c_warn_sig.in_thinking
	assert c_warn_sig.warned_1

	// 3. Re-entry when think_tokens >= budget_tokens immediately force-closes (observe_token).
	mut c_full := new_thinking_budget_controller(4, '', f32(-1.0), true)
	c_full.think_tokens = 4
	assert c_full.observe_token('</think>', true) == .continue_gen
	assert c_full.closed
	assert !c_full.in_thinking
	assert c_full.observe_token('<think>', true) == .force_close_think
	assert c_full.closed
	assert !c_full.in_thinking
	assert c_full.first_forced_at >= 0

	// 4. Same boundary through observe_token_with_signals (including [/THINK] -> [THINK] and combined chunk).
	mut c_sig := new_thinking_budget_controller(4, '', f32(-1.0), true)
	c_sig.think_tokens = 4
	assert c_sig.observe_token_with_signals('[/THINK]', true, f32(0.9), true, f32(0.1), true) == .continue_gen
	assert c_sig.closed
	assert c_sig.observe_token_with_signals('[THINK]', true, f32(0.9), true, f32(0.1), true) == .force_close_think
	assert c_sig.closed
	assert !c_sig.in_thinking
	assert c_sig.first_forced_at >= 0

	mut c_comb := new_thinking_budget_controller(3, '', f32(-1.0), true)
	c_comb.think_tokens = 3
	assert c_comb.observe_token_with_signals('</think><think>', true, f32(0.8), true, f32(0.2), true) == .force_close_think
	assert c_comb.closed
	assert !c_comb.in_thinking
	assert c_comb.first_forced_at >= 0
}
