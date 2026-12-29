// Scope: Right-censored survival calibration and failed-pair suppression in SpecController.
// Targets: update_calibration, calibrate_prob, and the 64-entry failed-pair ring buffer.
// Invariants: alpha converges monotonically within clamps, ignores unobserved tails, and evicts oldest pairs.
module control

import draft.replay
import math

fn test_survival_censored_calibration_convergence_and_clamp() {
	mut sc := new_spec_controller(8, true, false)
	assert math.abs(sc.cal_alpha - 1.0) < 1e-9
	assert math.abs(sc.calibrate_prob(0.8) - 0.8) < 1e-9

	// Overconfident drafter: predicts 0.90 at every position, accepts 1 of 4 (observed: [hit, miss]).
	for _ in 0 .. 40 {
		sc.update_calibration([0.90, 0.90, 0.90, 0.90], 1)
	}
	assert sc.cal_alpha > 1.20
	assert sc.cal_alpha <= 1.45
	cal_p := sc.calibrate_prob(0.90)
	assert cal_p < 0.90
	assert cal_p >= math.pow(0.90, 1.45) - 1e-9

	// Underconfident drafter: predicts 0.50, all 4 accepted -> cal_alpha clamps at 0.98.
	mut sc_under := new_spec_controller(8, true, false)
	for _ in 0 .. 40 {
		sc_under.update_calibration([0.50, 0.50, 0.50, 0.50], 4)
	}
	assert sc_under.cal_alpha >= 0.98
	assert math.abs(sc_under.cal_alpha - 0.98) < 1e-9
	assert sc_under.calibrate_prob(0.0) == 0.0
	assert sc_under.calibrate_prob(1.0) == 1.0
}

fn test_survival_censoring_ignores_unobserved_tail() {
	mut sc_a := new_spec_controller(8, true, false)
	mut sc_b := new_spec_controller(8, true, false)

	// accepted = 1 -> only indices 0 (hit) and 1 (miss) are observed; indices 2..3 are right-censored.
	sc_a.update_calibration([0.85, 0.80, 0.01, 0.01], 1)
	sc_b.update_calibration([0.85, 0.80, 0.99, 0.99], 1)

	assert math.abs(sc_a.obs_acc_ema - sc_b.obs_acc_ema) < 1e-12
	assert math.abs(sc_a.obs_pred_ema - sc_b.obs_pred_ema) < 1e-12
	assert math.abs(sc_a.cal_alpha - sc_b.cal_alpha) < 1e-12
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
