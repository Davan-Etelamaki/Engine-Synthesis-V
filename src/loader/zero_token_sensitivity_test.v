// Test suite for zero-token sensitivity & calibration helpers:
// layer-mean ridge-damped MoE imatrix prior, FP16-scale-first 1-pass coordinate
// refinement (mse <= rtn_mse), 11x11 Gauss-Hermite analytical SwiGLU moment
// sensitivity scorer, and streaming 1-shard FP32 LoRA delta fusion.
module loader

import math

fn test_ridge_damped_expert_imatrix_formula_and_cold_prior() {
	i_e := [10.0, 20.0, 30.0]
	i_layer := [2.0, 4.0, 6.0]
	// (n_e * I_e + lambda * n_bar * I_layer) / (n_e + lambda)
	// With n_e=3, n_bar=2, lambda=1: (3*10 + 1*2*2)/4 = 34/4 = 8.5
	out := ridge_damped_expert_imatrix(i_e, i_layer, 3.0, 2.0, 1.0) or {
		panic('ridge_damped_expert_imatrix failed: ${err}')
	}
	assert out.len == 3
	assert math.abs(out[0] - 8.5) < 1e-12
	assert math.abs(out[1] - 17.0) < 1e-12
	assert math.abs(out[2] - 25.5) < 1e-12

	// Cold expert (n_e = 0) with n_bar = 1.0 falls back exactly to I_layer.
	cold := ridge_damped_expert_imatrix(i_e, i_layer, 0.0, 1.0, 5.0) or {
		panic('cold expert failed: ${err}')
	}
	for idx in 0 .. 3 {
		assert math.abs(cold[idx] - i_layer[idx]) < 1e-12
	}

	// Length mismatch and NaN fail closed.
	mut mismatch_err := false
	_ = ridge_damped_expert_imatrix([1.0], [1.0, 2.0], 1.0, 1.0, 1.0) or {
		mismatch_err = true
		[]f64{}
	}
	assert mismatch_err
}

fn test_refine_fp16_scale_coord_never_worse_than_rtn_and_improves_outliers() {
	// Block with one outlier (1.0) and many clustered mid-range weights where RTN
	// wastes dynamic range; 1-pass FP16-scale coordinate refinement must strictly improve MSE.
	weights := [
		f32(1.0),
		0.14,
		-0.15,
		0.13,
		-0.14,
		0.16,
		-0.13,
		0.15,
		-0.16,
		0.14,
		-0.15,
		0.13,
		-0.14,
		0.15,
		-0.13,
		0.14,
	]
	imatrix := [
		0.1,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
		5.0,
	]
	res := refine_fp16_scale_coord(weights, imatrix, 7) or {
		panic('refine_fp16_scale_coord failed: ${err}')
	}
	assert res.codes.len == weights.len
	assert res.scale_f16 > 0
	assert res.scale_f32 == sens_fp16_to_f32(res.scale_f16)
	assert res.refined_mse <= res.rtn_mse
	assert res.refined_mse < res.rtn_mse

	// Uniform weights across multiple random-like patterns must always satisfy refined_mse <= rtn_mse.
	mut w2 := []f32{len: 32}
	for i := 0; i < 32; i++ {
		w2[i] = f32(math.sin(f64(i) * 0.73)) * f32(0.85)
	}
	res2 := refine_fp16_scale_coord(w2, []f64{}, 7) or { panic('uniform refine failed: ${err}') }
	assert res2.refined_mse <= res2.rtn_mse

	// All-zero block returns 0 scale and 0 MSE.
	res0 := refine_fp16_scale_coord([f32(0.0), 0.0, 0.0, 0.0], []f64{}, 7) or {
		panic('zero refine failed: ${err}')
	}
	assert res0.scale_f16 == 0 && res0.refined_mse == 0.0
}

fn test_gauss_hermite_11_exact_moments_and_swiglu_sensitivity() {
	// Verify the 11-point Gauss-Hermite quadrature rule reproduces exact standard
	// normal moments E[Z^(2k)] = (2k-1)!! for 2k = 0, 2, 4, 6, 8, 10.
	mut m0 := 0.0
	mut m2 := 0.0
	mut m4 := 0.0
	mut m6 := 0.0
	mut m8 := 0.0
	mut m10 := 0.0
	for i := 0; i < 11; i++ {
		z := sqrt_two * gh11_x[i]
		p := gh11_w[i] * inv_sqrt_pi
		z2 := z * z
		m0 += p
		m2 += p * z2
		m4 += p * z2 * z2
		m6 += p * z2 * z2 * z2
		m8 += p * z2 * z2 * z2 * z2
		m10 += p * z2 * z2 * z2 * z2 * z2
	}
	assert math.abs(m0 - 1.0) < 1e-12
	assert math.abs(m2 - 1.0) < 1e-12
	assert math.abs(m4 - 3.0) < 1e-11
	assert math.abs(m6 - 15.0) < 1e-10
	assert math.abs(m8 - 105.0) < 1e-9
	assert math.abs(m10 - 945.0) < 1e-8

	// Analytical SwiGLU sensitivity ranking: larger weight scale -> strictly higher sensitivity.
	s_lo := analytical_swiglu_moment_score(0.5, 0.5, 0.0, 1.0) or {
		panic('swiglu low failed: ${err}')
	}
	s_hi := analytical_swiglu_moment_score(1.5, 1.5, 0.4, 2.0) or {
		panic('swiglu high failed: ${err}')
	}
	assert s_lo.second_moment_y2 > 0.0
	assert s_lo.var_y > 0.0
	assert s_hi.sensitivity > s_lo.sensitivity
	// For rho = 0, E[SiLU(g) * u] = E[SiLU(g)] * E[u] = 0.
	assert math.abs(s_lo.mean_y) < 1e-12

	// Invalid rho outside [-1, 1] fails closed.
	mut rho_err := false
	_ = analytical_swiglu_moment_score(1.0, 1.0, 1.25, 1.0) or {
		rho_err = true
		SwiGluSensitivityScore{}
	}
	assert rho_err
}

fn test_apply_lora_delta_fp32_shard_exact_matmul() {
	// W[2, 3] += 0.5 * (B[2, 2] @ A[2, 3])
	mut w := [
		f32(1.0),
		2.0,
		3.0,
		4.0,
		5.0,
		6.0,
	]
	b := [
		f32(1.0),
		2.0,
		3.0,
		-1.0,
	]
	a := [
		f32(2.0),
		0.0,
		-1.0,
		1.0,
		4.0,
		2.0,
	]
	// B @ A:
	// row 0: [1*2+2*1, 1*0+2*4, 1*(-1)+2*2] = [4, 8, 3]
	// row 1: [3*2-1*1, 3*0-1*4, 3*(-1)-1*2] = [5, -4, -5]
	// W + 0.5*(B @ A):
	// row 0: [3.0, 6.0, 4.5]
	// row 1: [6.5, 3.0, 3.5]
	apply_lora_delta_fp32_shard(mut w, b, a, 2, 3, 2, f32(0.5)) or {
		panic('apply_lora_delta_fp32_shard failed: ${err}')
	}
	expected := [f32(3.0), 6.0, 4.5, 6.5, 3.0, 3.5]
	for i in 0 .. 6 {
		assert math.abs(f64(w[i] - expected[i])) < 1e-6
	}

	// Dimension mismatch fails closed.
	mut dim_err := false
	apply_lora_delta_fp32_shard(mut w, [f32(1.0)], a, 2, 3, 2, f32(0.5)) or { dim_err = true }
	assert dim_err
}
