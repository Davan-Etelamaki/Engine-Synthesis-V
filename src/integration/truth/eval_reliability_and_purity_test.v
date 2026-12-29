// Scope: L3.3 calibrated evaluation reliability, timing purity, exact u128 rounding,
// and high-confidence divergence signal proofs.
// Targets: unbiased_pass_hat_k, binary_entropy_flakiness, summarize_eval_outcomes,
// validate_timing_purity, u128_div_round_half_even, compute_chi_fd.
// Invariants: exact analytical values, truncation isolation, monotonic purity, zero float drift.
module truth

import math

fn test_unbiased_pass_hat_k_and_flakiness() {
	// C(3,2)/C(10,2) = 3/45 = 1/15.
	p_hat := unbiased_pass_hat_k(10, 3, 2) or { panic(err) }
	assert math.abs(p_hat - 1.0 / 15.0) <= 1e-12
	assert (unbiased_pass_hat_k(10, 1, 2) or { panic(err) }) == 0.0
	assert (unbiased_pass_hat_k(10, 10, 3) or { panic(err) }) == 1.0

	mut bad_args := false
	_ = unbiased_pass_hat_k(5, 6, 1) or {
		bad_args = true
		0.0
	}
	assert bad_args

	assert (binary_entropy_flakiness(0.0) or { panic(err) }) == 0.0
	assert (binary_entropy_flakiness(1.0) or { panic(err) }) == 0.0
	assert math.abs((binary_entropy_flakiness(0.5) or { panic(err) }) - 1.0) <= 1e-12
	h1 := binary_entropy_flakiness(0.25) or { panic(err) }
	h2 := binary_entropy_flakiness(0.75) or { panic(err) }
	assert math.abs(h1 - h2) <= 1e-12
}

fn test_summarize_eval_outcomes_separates_truncation() {
	// 2 passed, 2 failed, 2 max_tokens-truncated -> semantic pass rate = 0.5, truncation rate = 1/3.
	passed := [true, false, true, false, false, false]
	truncated := [false, false, false, false, true, true]
	sum := summarize_eval_outcomes(passed, truncated) or { panic(err) }
	assert sum.total_count == 6
	assert sum.completed_count == 4
	assert sum.truncated_count == 2
	assert sum.passed_count == 2
	assert sum.semantic_fail_count == 2
	assert math.abs(sum.semantic_pass_rate - 0.5) <= 1e-12
	assert math.abs(sum.truncation_rate - (2.0 / 6.0)) <= 1e-12
	assert math.abs(sum.flakiness_score - 1.0) <= 1e-12
}

fn test_validate_timing_purity_u128_ties_to_even_and_chi_fd() {
	dt := validate_timing_purity(TimingSample{
		scope:            'response'
		num_engine_calls: 1
		start_ns:         100
		end_ns:           450
	}) or { panic(err) }
	assert dt == 350

	for bad in [
		TimingSample{ scope: 'tool', num_engine_calls: 1, start_ns: 0, end_ns: 10 },
		TimingSample{ scope: 'response', num_engine_calls: 2, start_ns: 0, end_ns: 10 },
		TimingSample{ scope: 'response', num_engine_calls: 1, start_ns: 20, end_ns: 10 },
	] {
		mut rejected := false
		_ = validate_timing_purity(bad) or {
			rejected = true
			u64(0)
		}
		assert rejected
	}

	// Exact ties-to-even checks.
	assert (u128_div_round_half_even(0, 1, 2) or { panic(err) }) == 0
	assert (u128_div_round_half_even(0, 3, 2) or { panic(err) }) == 2
	assert (u128_div_round_half_even(0, 5, 2) or { panic(err) }) == 2
	assert (u128_div_round_half_even(0, 7, 2) or { panic(err) }) == 4
	// 128-bit numerator: (1 << 64) / 2 == (1 << 63).
	assert (u128_div_round_half_even(1, 0, 2) or { panic(err) }) == (u64(1) << 63)

	mut div0 := false
	_ = u128_div_round_half_even(0, 1, 0) or {
		div0 = true
		u64(0)
	}
	assert div0

	c_low := compute_chi_fd(0.9, 0.0) or { panic(err) }
	c_mid := compute_chi_fd(0.9, 1.0) or { panic(err) }
	c_high := compute_chi_fd(0.9, 5.0) or { panic(err) }
	assert c_low == 0.0
	assert c_mid > c_low && c_high > c_mid && c_high <= 0.9
}

fn test_verify_eval_reliability_conformance() {
	res := verify_eval_reliability_conformance()
	assert res.vector_name == 'eval_reliability_and_purity'
	assert res.passed
	assert res.max_abs_err == 0.0
	assert res.detail.contains('completed=4') && res.detail.contains('trunc=1')
	assert !res.detail.contains('failed:')
	// Negative check: zero-denominator timing or invalid pass^k args fail closed separately.
	mut bad_timing := false
	_ = validate_timing_purity(TimingSample{
		scope:            'other'
		num_engine_calls: 1
		start_ns:         0
		end_ns:           1
	}) or {
		bad_timing = true
		u64(0)
	}
	assert bad_timing
}
