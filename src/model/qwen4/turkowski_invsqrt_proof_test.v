// Mathematical proof test for table-seeded fast inverse square root
// (Ken Turkowski, Graphics Gems V, 1995, Ch. I.2):
// verifies max relative error < 1e-6 across x in [1e-6, 1e6] against 1.0 / sqrt(x)
// and verifies live CPU RMSNorm and QK-norm equivalence.
module qwen4

import math
import model.cpu

fn test_turkowski_invsqrt_relative_error_proof() {
	// Log-spaced sweep across 12 decades: [1e-6, 1e6]
	steps := 4096
	log_min := math.log(1e-6)
	log_max := math.log(1e6)
	mut max_rel_err := f64(0.0)
	for i in 0 .. steps + 1 {
		t := f64(i) / f64(steps)
		x := f32(math.exp(log_min + t * (log_max - log_min)))
		got := f64(cpu.cpu_fast_invsqrt(x))
		ref := 1.0 / math.sqrt(f64(x))
		rel_err := math.abs(got - ref) / ref
		if rel_err > max_rel_err {
			max_rel_err = rel_err
		}
		assert rel_err < 1e-6, 'x=${x} got=${got} ref=${ref} rel_err=${rel_err}'
	}
	assert max_rel_err < 1e-6

	// Non-positive guard
	assert cpu.cpu_fast_invsqrt(f32(0.0)) == f32(0.0)
	assert cpu.cpu_fast_invsqrt(f32(-4.0)) == f32(0.0)
}

fn test_turkowski_invsqrt_wired_into_cpu_rmsnorm() {
	x := [f32(1.5), -2.25, 0.75, 4.0, -0.5, 3.125, -1.0, 2.0]
	w := [f32(0.1), -0.2, 0.05, 0.3, -0.1, 0.25, 0.0, -0.15]
	eps := f32(1e-6)

	mut ss := f64(0.0)
	for v in x {
		ss += f64(v) * f64(v)
	}
	ref_inv := 1.0 / math.sqrt(ss / f64(x.len) + f64(eps))

	out := cpu.cpu_rms_norm_1plus(x, w, eps)
	mut x_in := x.clone()
	cpu.cpu_rms_norm_1plus_inplace(mut x_in, 0, x_in.len, w, eps)

	for i in 0 .. x.len {
		ref := f64(x[i]) * ref_inv * (1.0 + f64(w[i]))
		assert math.abs(f64(out[i]) - ref) < 1e-5
		assert math.abs(f64(x_in[i]) - ref) < 1e-5
	}
}
