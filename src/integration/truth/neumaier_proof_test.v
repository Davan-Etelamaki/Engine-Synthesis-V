// Scope: Neumaier compensated summation accuracy and cancellation resistance in truth utilities.
// Targets: neumaier_add exercised across both |sum| >= |x| and |sum| < |x| branches.
// Invariants: exact residual recovery on 1e12 + 10000*1e-4 - 1e12 where naive summation loses precision.
module truth

import contracts
import math

fn neumaier_sum(xs []f64) f64 {
	mut s := 0.0
	mut c := 0.0
	for x in xs {
		s, c = contracts.neumaier_add(s, c, x)
	}
	return s + c
}

fn naive_sum(xs []f64) f64 {
	mut s := 0.0
	for x in xs {
		s += x
	}
	return s
}

fn test_neumaier_catastrophic_cancellation_resistance() {
	xs := [1e16, 1.0, -1e16]
	got := neumaier_sum(xs)
	naive := naive_sum(xs)
	assert naive == 0.0
	assert got == 1.0

	// Exercise both |sum| >= |x| and |sum| < |x| branches.
	xs2 := [1.0, 1e16, 1.0, -1e16]
	assert neumaier_sum(xs2) == 2.0
	assert naive_sum(xs2) == 0.0
}

fn test_neumaier_error_bound_vs_naive() {
	// Sum 1e12 + 10000 * 1e-4 - 1e12 (exact = 1.0).
	n := 10000
	mut xs := []f64{cap: n + 2}
	xs << 1e12
	for _ in 0 .. n {
		xs << 1e-4
	}
	xs << -1e12

	exact := 1.0
	err_neumaier := math.abs(neumaier_sum(xs) - exact)
	err_naive := math.abs(naive_sum(xs) - exact)

	assert err_neumaier < 1e-12
	assert err_neumaier < err_naive
}
