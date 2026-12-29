// Scope: Behavioral unit tests for RowCostLearner.row_cost_ratio clamping and OLS fallback.
// Targets: RowCostLearner.row_cost_ratio.
// Invariants: invalid OLS or tiny intercept returns fallback_gamma; valid ratio clamps strictly to [0.005, 0.50].
// Roofline: O(1) scalar arithmetic per speculation step.
module control

import math

fn test_row_cost_ratio_fallback_and_clamping() {
	mut r := RowCostLearner{}
	// Default learner has ols_valid=false -> exact fallback_gamma returned.
	assert math.abs(r.row_cost_ratio(0.06) - 0.06) < 1e-12
	assert math.abs(r.row_cost_ratio(0.123) - 0.123) < 1e-12

	// Tiny intercept (<= 1e-4) must fall back even when ols_valid is true.
	r.ols_valid = true
	r.slope_ms = 0.5
	r.intercept_ms = 1e-5
	assert math.abs(r.row_cost_ratio(0.08) - 0.08) < 1e-12

	// Interior ratio: 1.0 / 10.0 == 0.10.
	r.slope_ms = 1.0
	r.intercept_ms = 10.0
	assert math.abs(r.row_cost_ratio(0.06) - 0.10) < 1e-12

	// Lower clamp at 0.005.
	r.slope_ms = 0.01
	r.intercept_ms = 10.0
	assert math.abs(r.row_cost_ratio(0.06) - 0.005) < 1e-12

	// Upper clamp at 0.50.
	r.slope_ms = 8.0
	r.intercept_ms = 10.0
	assert math.abs(r.row_cost_ratio(0.06) - 0.50) < 1e-12
}

fn test_row_cost_ratio_tracks_observed_linear_model() {
	mut r := RowCostLearner{}
	// True model: y = 10.0 + 1.0 * x -> expected ratio = 0.10.
	for i := 0; i < 4; i++ {
		for x in [0, 2, 4, 6, 8] {
			y := 10.0 + 1.0 * f64(x)
			assert r.observe(x, y)
		}
	}
	assert r.ols_valid
	got := r.row_cost_ratio(0.06)
	assert math.abs(got - 0.10) < 1e-3
}
