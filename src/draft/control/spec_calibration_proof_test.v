// Scope: Bidirectional IPW Platt-logit/isotonic calibration, gauss_ts_sw200/SW-UCB bandit, AWQ-MTP guard, and failed-pair ring.
// Targets: update_calibration, calibrate_prob, calibration_metrics_at_pos, SwBanditDoubleEst, awq_mtp_ctx_backoff_tokens.
// Invariants: lifts underconfident p_raw=0.5/acc=0.8 above 0.70, ignores unobserved tails, adapts to regime switch, and guards ctx>=32k.
module control

import draft.replay
import math

fn test_survival_censored_calibration_convergence_and_clamp() {
	mut sc := new_spec_controller(8, true, false)
	assert math.abs(sc.bi_cal.platt_a - 1.0) < 1e-9
	assert math.abs(sc.bi_cal.platt_b) < 1e-9
	assert math.abs(sc.calibrate_prob(0.8) - 0.8) < 1e-9

	// Overconfident drafter: predicts 0.90 at every position, accepts 1 of 4 (observed: [hit, miss]).
	for _ in 0 .. 40 {
		sc.update_calibration([0.90, 0.90, 0.90, 0.90], 1)
	}
	assert sc.bi_cal.platt_b < -0.5
	cal_p := sc.calibrate_prob(0.90)
	assert cal_p < 0.70 && cal_p > 0.25

	// Underconfident drafter: p_raw=0.5, empirical acceptance=0.80 MUST lift > 0.70 (old [0.98, 1.45] pinned 0.507).
	mut sc_under := new_spec_controller(8, true, false)
	for step in 0 .. 80 {
		acc := if step % 5 == 4 { 0 } else { 1 }
		sc_under.update_calibration([0.50], acc)
	}
	lifted := sc_under.calibrate_prob(0.50)
	assert lifted > 0.70 && lifted < 0.92, 'expected bidirectional lift > 0.70, got ${lifted}'
	assert sc_under.bi_cal.platt_b > 0.5
	brier, nll, ece := sc_under.calibration_metrics_at_pos(0)
	assert !math.is_nan(brier) && brier < 0.22
	assert !math.is_nan(nll) && nll < 0.65
	assert !math.is_nan(ece) && ece >= 0.0 && ece < 0.20
	mut bc_direct := new_bidirectional_calibrator()
	db, dn, de := bc_direct.metrics_at_pos(0)
	assert db == 0.0 && dn == 0.0 && de == 0.0
	// Non-finite p_raw / ipw_weight are rejected before clamping.
	bc_direct.observe(0, math.nan(), true, 1.0)
	bc_direct.observe(0, math.inf(1), false, 1.0)
	bc_direct.observe(0, 0.5, true, math.nan())
	assert bc_direct.pos_w[0] == 0.0 && bc_direct.iso_total == 0.0
	assert sc_under.calibrate_prob(0.0) == 0.0
	assert sc_under.calibrate_prob(1.0) == 1.0
}

fn test_gauss_ts_sw200_sw_ucb_regime_switch_and_double_estimator() {
	mut ts := new_sw_bandit_double_est(.gauss_ts_sw200)
	// Partial window (< 200) works cleanly.
	ts.observe(2, 0.8)
	ts.observe(2, 0.8)
	pa, pde := ts.select_arm_gated(6, 0.1, false)
	assert pa == 2 && pde > 0.7

	// Regime 1: 6 arms pulled (192 <= 200 window); arm 2 dominates at 1.0.
	ts = new_sw_bandit_double_est(.gauss_ts_sw200)
	for _ in 0 .. 32 {
		for w := 1; w <= 6; w++ {
			ts.observe(w, if w == 2 { 1.0 } else { 0.25 })
		}
	}
	assert ts.distinct_arms() == 6
	arm1, de1 := ts.select_arm_gated(6, 0.1, false)
	assert arm1 == 2, 'expected regime-1 winner arm 2, got ${arm1}'
	assert de1 > 0.85

	// Regime switch: 34 rounds x 6 arms = 204 obs flushes Regime 1; arm 6 dominates at 1.0.
	for _ in 0 .. 34 {
		for w := 1; w <= 6; w++ {
			ts.observe(w, if w == 6 { 1.0 } else { 0.25 })
		}
	}
	mut picked6 := 0
	mut de_sum := 0.0
	for _ in 0 .. 16 {
		a, de := ts.select_arm_gated(6, 0.1, false)
		if a == 6 {
			picked6++
			de_sum += de
		}
	}
	assert picked6 >= 12, 'expected gauss_ts_sw200 to adapt to arm 6, got ${picked6}/16'
	assert (de_sum / f64(picked6)) > 0.85

	// SW-UCB mode adapts cleanly and NEVER deadlocks on unpulled arms (allow_unpulled=false/true).
	mut ucb := new_sw_bandit_double_est(.sw_ucb)
	for _ in 0 .. 32 {
		for w := 1; w <= 6; w++ {
			ucb.observe(w, if w == 2 { 1.0 } else { 0.25 })
		}
	}
	ucb_a1, _ := ucb.select_arm_gated(6, 0.1, false)
	assert ucb_a1 == 2
	// Arms 7 and 8 are unpulled: neither gated nor ungated emits 0.0 masking pulled arms.
	ua_skip, ude_skip := ucb.select_arm_gated(8, 0.1, false)
	assert ua_skip == 2 && ude_skip > 0.85
	ua_exp, ude_exp := ucb.select_arm_gated(8, 0.1, true)
	assert (ua_exp == 7 || ua_exp == 8) && ude_exp >= 0.1

	for _ in 0 .. 34 {
		for w := 1; w <= 6; w++ {
			ucb.observe(w, if w == 6 { 1.0 } else { 0.25 })
		}
	}
	ucb_a2, ucb_de2 := ucb.select_arm_gated(6, 0.1, false)
	assert ucb_a2 == 6 && ucb_de2 > 0.85

	// Disjoint split-B double estimator: split-A biased high (1.0), split-B true value low (0.2).
	mut split_b := new_sw_bandit_double_est(.sw_ucb)
	for k := 0; k < 20; k++ {
		split_b.observe(3, if k % 2 == 0 { 1.0 } else { 0.2 })
		split_b.observe(4, 0.5)
	}
	sb_arm, sb_de := split_b.select_arm_gated(6, 0.1, false)
	assert sb_arm == 3, 'expected split-A to favor arm 3, got ${sb_arm}'
	assert math.abs(sb_de - 0.2) < 1e-6, 'expected disjoint split-B estimate 0.2, got ${sb_de}'

	// Width > sw_bandit_max_arms and invalid rewards are ignored (no aliasing into arm 16).
	mut guard := new_sw_bandit_double_est(.gauss_ts_sw200)
	guard.observe(17, 1.0)
	guard.observe(2, math.nan())
	guard.observe(2, -1.0)
	guard.observe(2, 1.0e9)
	assert guard.count == 0

	// AdaptiveDepthController cap respected: bandit preferring arm 6 cannot override ad_cap=2.
	mut sc_cap := new_spec_controller(8, true, false)
	sc_cap.q = [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95]
	sc_cap.spec_armed = true
	sc_cap.observations = 20
	for _ in 0 .. 20 {
		sc_cap.sw_bandit.observe(6, 2.0)
		sc_cap.sw_bandit.observe(2, 0.5)
	}
	sc_cap.adaptive_depth.observe(0, 0, 10.0)
	for _ in 0 .. 16 {
		sc_cap.adaptive_depth.observe(1, 1, 10.0)
		sc_cap.adaptive_depth.observe(2, 2, 10.0)
		for k := 3; k <= 8; k++ {
			sc_cap.adaptive_depth.observe(k, 1, 40.0)
		}
	}
	sc_cap.adaptive_depth.alpha_ema = 0.85
	ad_expected := sc_cap.adaptive_depth.decide()
	assert ad_expected >= 1 && ad_expected <= 2, 'expected adaptive_depth cap <= 2, got ${ad_expected}'
	sc_cap.adaptive_depth.decisions = 0
	dec_cap := sc_cap.recommend(1, false, 0)
	assert dec_cap.policy == .dflash && dec_cap.draft_width <= ad_expected
}

fn test_awq_mtp_ctx_32k_backoff_guard() {
	mut sc := new_spec_controller(8, false, true)
	sc.awq_mtp_active = true
	sc.last_seq_pos = awq_mtp_ctx_backoff_tokens - 1
	d_below := sc.recommend(1, false, 0)
	assert d_below.policy == .mtp && d_below.draft_width >= 1
	assert sc.awq_mtp_backoffs == 0

	sc.last_seq_pos = awq_mtp_ctx_backoff_tokens
	d_at := sc.recommend(1, false, 0)
	assert d_at.policy == .plain && d_at.draft_width == 0
	assert sc.awq_mtp_backoffs == 1
	d_det := sc.recommend_deterministic(1, false, 0)
	assert d_det.policy == .plain && d_det.draft_width == 0
	assert sc.awq_mtp_backoffs == 1

	// DFlash path is not gated by the AWQ-MTP guard.
	mut sc_df := new_spec_controller(8, true, true)
	sc_df.awq_mtp_active = true
	sc_df.last_seq_pos = 65536
	d_df := sc_df.recommend(1, false, 0)
	assert d_df.policy == .dflash && d_df.draft_width >= 1
}

fn test_survival_censoring_ignores_unobserved_tail() {
	mut sc_a := new_spec_controller(8, true, false)
	mut sc_b := new_spec_controller(8, true, false)

	// accepted = 1 -> only indices 0 (hit) and 1 (miss) are observed; indices 2..3 are right-censored.
	sc_a.update_calibration([0.85, 0.80, 0.01, 0.01], 1)
	sc_b.update_calibration([0.85, 0.80, 0.99, 0.99], 1)

	assert math.abs(sc_a.obs_acc_ema - sc_b.obs_acc_ema) < 1e-12
	assert math.abs(sc_a.obs_pred_ema - sc_b.obs_pred_ema) < 1e-12
	assert math.abs(sc_a.bi_cal.platt_a - sc_b.bi_cal.platt_a) < 1e-12
	assert math.abs(sc_a.bi_cal.platt_b - sc_b.bi_cal.platt_b) < 1e-12
}

fn test_failed_pair_ring_suppression_and_eviction() {
	mut ring := replay.new_failed_pair_ring()
	assert !ring.is_failed_pair(100, 200)

	ring.record_failed_pair(100, 200)
	assert ring.is_failed_pair(100, 200)
	assert !ring.is_failed_pair(100, 201)
	assert !ring.is_failed_pair(200, 100)
	assert ring.count == 1

	// Duplicate recording does not grow count.
	ring.record_failed_pair(100, 200)
	assert ring.count == 1

	// Fill remaining 63 slots (total 64), then insert 1 more to evict (100, 200).
	for i in u32(1) .. u32(64) {
		ring.record_failed_pair(1000 + i, 2000 + i)
	}
	assert ring.count == replay.failed_pair_ring_cap
	assert ring.is_failed_pair(100, 200)

	ring.record_failed_pair(9999, 8888)
	assert ring.count == replay.failed_pair_ring_cap
	assert !ring.is_failed_pair(100, 200)
	assert ring.is_failed_pair(9999, 8888)
	assert ring.is_failed_pair(1001, 2001)

	ring.clear()
	assert ring.count == 0
	assert !ring.is_failed_pair(9999, 8888)
}
