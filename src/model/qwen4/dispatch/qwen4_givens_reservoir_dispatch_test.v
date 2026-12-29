// Scope: Givens reservoir dispatch guards, spectral-radius scaling, and state-norm clipping invariants.
// Targets: dispatch_givens_reservoir, spectral-radius normalization, and bounded rollout state updates.
// Invariants: null pointers no-op safely, eigenvalues clamp to <= 1.0, and clipping preserves cosine direction.
module dispatch

import cuda
import math

fn test_givens_reservoir_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch_givens_reservoir(&GivensReservoirArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 7 {
		assert dispatch_givens_reservoir(&GivensReservoirArgs{ mode: mode }, s) == 0
	}

	ctx := DispatchCtx{}
	givens_reservoir_step_dispatch(&ctx, 1, 1, false, true)
}

fn l2_norm_f64(v []f32) f64 {
	mut ss := f64(0.0)
	for x in v {
		ss += f64(x) * f64(x)
	}
	return math.sqrt(ss)
}

fn estimate_spectral_radius(w []f32, n int, iters int) f64 {
	mut v := []f64{len: n}
	inv := 1.0 / math.sqrt(f64(n))
	for i in 0 .. n {
		v[i] = inv
	}
	mut next_v := []f64{len: n}
	mut rho := f64(0.0)
	for _ in 0 .. iters {
		mut ns := f64(0.0)
		for r in 0 .. n {
			mut acc := f64(0.0)
			for c in 0 .. n {
				acc += f64(w[r * n + c]) * v[c]
			}
			next_v[r] = acc
			ns += acc * acc
		}
		rho = math.sqrt(ns)
		if rho <= 1e-12 {
			return 0.0
		}
		for i in 0 .. n {
			v[i] = next_v[i] / rho
		}
	}
	return rho
}

// Proof test (Aggarwal, Neural Networks and Deep Learning, 2018, Ch. 7.3-7.4):
// W <- W / max(1, |lambda_max|) bounds the spectral radius <= 1.0.
fn test_spectral_radius_scale_bounds_eigenvalue() {
	// Expanding 3x3 matrix with spectral radius > 1 (dominant eigenvalue = 3.0)
	mut w_exp := [
		f32(2.5), 0.5, 0.0,
		0.5, 2.5, 0.0,
		0.0, 0.0, 1.0,
	]
	scale := spectral_radius_scale(mut w_exp, 3, 64)
	assert scale < f32(1.0)
	assert math.abs(f64(scale) - 1.0 / 3.0) < 1e-5
	rho_after := estimate_spectral_radius(w_exp, 3, 64)
	assert rho_after <= 1.0 + 1e-5

	// Contractive 3x3 matrix with spectral radius <= 1 must remain unchanged
	mut w_con := [
		f32(0.5), 0.1, 0.0,
		0.1, 0.4, 0.0,
		0.0, 0.0, 0.3,
	]
	w_con_orig := w_con.clone()
	scale_con := spectral_radius_scale(mut w_con, 3, 64)
	assert scale_con == f32(1.0)
	for i in 0 .. w_con.len {
		assert w_con[i] == w_con_orig[i]
	}
}

// Proof test (Aggarwal, Neural Networks and Deep Learning, 2018, Ch. 7.3-7.4):
// Norm-based state clipping guarantees ||s_t||_2 <= max_norm, preserves direction (cos_sim == 1.0)
// when clipping triggers, and is exact identity when ||s_t||_2 <= max_norm.
fn test_bound_reservoir_state_norm_proof() {
	max_norm := f32(2.0)

	// Case 1: ||s||_2 > max_norm -> clips to max_norm and preserves direction
	orig := [f32(3.0), -4.0, 12.0, 0.0]
	mut clipped := orig.clone()
	new_norm := bound_reservoir_state_norm(mut clipped, max_norm)
	assert math.abs(f64(new_norm) - f64(max_norm)) < 1e-5
	actual_norm := l2_norm_f64(clipped)
	assert actual_norm <= f64(max_norm) + 1e-5

	mut dot := f64(0.0)
	for i in 0 .. orig.len {
		dot += f64(orig[i]) * f64(clipped[i])
	}
	cos_sim := dot / (l2_norm_f64(orig) * actual_norm)
	assert math.abs(cos_sim - 1.0) < 1e-6

	// Case 2: ||s||_2 <= max_norm -> exact identity
	mut within := [f32(0.5), -0.5, 0.25, 0.25]
	within_orig := within.clone()
	ret_norm := bound_reservoir_state_norm(mut within, max_norm)
	assert math.abs(f64(ret_norm) - l2_norm_f64(within_orig)) < 1e-6
	for i in 0 .. within.len {
		assert within[i] == within_orig[i]
	}
}

// End-to-end wiring test: dispatch_givens_reservoir bounds both recurrent weights and state
// over an extended rollout so ||s_t||_2 <= max_norm holds at every step.
fn test_givens_reservoir_dispatch_bounds_rollout_state() {
	s := cuda.Stream(unsafe { nil })
	max_norm := f32(1.5)
	mut w := [
		f32(2.0), 0.5,
		0.5, 2.0,
	]
	mut state := [f32(4.0), -3.0]
	for _ in 0 .. 16 {
		_ = dispatch_givens_reservoir(&GivensReservoirArgs{
			mode:              0
			reservoir_weights: w
			reservoir_dim:     2
			reservoir_state:   state
			max_state_norm:    max_norm
		}, s)
		assert l2_norm_f64(state) <= f64(max_norm) + 1e-5
		assert estimate_spectral_radius(w, 2, 32) <= 1.0 + 1e-5
		// Simulate an amplifying recurrent step before next dispatch
		s0 := w[0] * state[0] + w[1] * state[1] + f32(1.2)
		s1 := w[2] * state[0] + w[3] * state[1] - f32(0.9)
		state[0] = s0
		state[1] = s1
	}
}
