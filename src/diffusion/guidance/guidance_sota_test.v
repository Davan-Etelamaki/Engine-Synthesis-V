// Unit tests for zero-init optimal-scale CFG (arXiv:2503.18886), momentum projected
// guidance Algorithm 1 (arXiv:2410.02416), and timestep-modulated residual caching
// (arXiv:2411.19108). Verifies closed-form FP64 independent oracles, algebraic limiting
// cases, state-machine reset/monotonicity invariants, and default-DENY error paths.
module guidance

import math
import diffusion.core

// Independent naive FP64 oracle for optimal-scale CFG.
fn oracle_scaled_cfg(cond []f64, uncond []f64, w f64, eps f64) ([]f64, f64) {
	mut dot := 0.0
	mut un := 0.0
	for i := 0; i < cond.len; i++ {
		dot += cond[i] * uncond[i]
		un += uncond[i] * uncond[i]
	}
	s_star := if un == 0.0 { 0.0 } else { dot / (un + eps) }
	mut out := []f64{len: cond.len}
	for i := 0; i < cond.len; i++ {
		out[i] = (1.0 - w) * s_star * uncond[i] + w * cond[i]
	}
	return out, s_star
}

// Independent naive FP64 oracle for one step of Algorithm 1 (explicit unit vector norm).
fn oracle_projected_step(mut m []f64, has_m bool, cond []f64, uncond []f64, w f64, eta f64, beta f64, norm_thresh f64) ([]f64, []f64) {
	n := cond.len
	mut d := []f64{len: n}
	for i := 0; i < n; i++ {
		d[i] = cond[i] - uncond[i]
	}
	mut next_m := m.clone()
	if beta != 0.0 {
		if !has_m {
			next_m = d.clone()
		} else {
			next_m = []f64{len: n}
			for i := 0; i < n; i++ {
				next_m[i] = d[i] + beta * m[i]
			}
		}
		d = next_m.clone()
	}
	if norm_thresh > 0.0 {
		mut dn2 := 0.0
		for v in d {
			dn2 += v * v
		}
		dn := math.sqrt(dn2)
		if dn > norm_thresh {
			sf := norm_thresh / dn
			for i := 0; i < n; i++ {
				d[i] *= sf
			}
		}
	}
	mut cn2 := 0.0
	for v in cond {
		cn2 += v * v
	}
	cn := math.sqrt(cn2)
	mut d_par := []f64{len: n}
	mut d_orth := []f64{len: n}
	if cn > 1e-8 {
		mut u := []f64{len: n}
		for i := 0; i < n; i++ {
			u[i] = cond[i] / cn
		}
		mut proj := 0.0
		for i := 0; i < n; i++ {
			proj += d[i] * u[i]
		}
		for i := 0; i < n; i++ {
			d_par[i] = proj * u[i]
			d_orth[i] = d[i] - d_par[i]
		}
	} else {
		d_orth = d.clone()
	}
	mut out := []f64{len: n}
	for i := 0; i < n; i++ {
		out[i] = cond[i] + (w - 1.0) * (d_orth[i] + eta * d_par[i])
	}
	return out, next_m
}

// ============================================================================
// 1. Zero-Init Optimal-Scale CFG Tests
// ============================================================================

fn test_scaled_guidance_matches_oracle_and_zero_init() {
	cond := [1.5, -2.25, 0.75, 4.0, -0.5]
	uncond := [0.5, -1.0, 2.0, 1.0, -0.25]
	cfg := ScaledGuidanceConfig{
		guidance_scale:  5.5
		zero_init_steps: 2
		norm_eps:        1e-8
	}

	// First two steps must emit exact zero velocity.
	for step in [0, 1] {
		z := apply_scaled_guidance_f64(cond, uncond, step, cfg) or { panic(err) }
		assert z.len == cond.len
		for v in z {
			assert v == 0.0
		}
	}

	// Step >= zero_init_steps matches independent oracle to machine precision.
	expected, expected_s := oracle_scaled_cfg(cond, uncond, cfg.guidance_scale, cfg.norm_eps)
	got_s := optimal_projection_scale_f64(cond, uncond, cfg.norm_eps) or { panic(err) }
	assert math.abs(got_s - expected_s) < 1e-14, 's*=${got_s} expected=${expected_s}'

	got := apply_scaled_guidance_f64(cond, uncond, 2, cfg) or { panic(err) }
	for i := 0; i < got.len; i++ {
		assert math.abs(got[i] - expected[i]) < 1e-12, 'idx ${i}: got=${got[i]} expected=${expected[i]}'
	}

	// w == 1.0 must return cond exactly regardless of s*.
	cfg_w1 := ScaledGuidanceConfig{
		guidance_scale:  1.0
		zero_init_steps: 0
		norm_eps:        1e-8
	}
	got_w1 := apply_scaled_guidance_f64(cond, uncond, 0, cfg_w1) or { panic(err) }
	for i := 0; i < got_w1.len; i++ {
		assert math.abs(got_w1[i] - cond[i]) < 1e-14
	}

	// When cond is a scalar multiple k*uncond, s* approaches k and v_guided == cond.
	u2 := [2.0, -3.0, 1.0, 0.5]
	c2 := [6.0, -9.0, 3.0, 1.5]
	s2 := optimal_projection_scale_f64(c2, u2, 1e-12) or { panic(err) }
	assert math.abs(s2 - 3.0) < 1e-11, 'collinear s*=${s2} expected=3.0'

	// Zero unconditional vector must return finite s* == 0.0 and v_guided == w * cond.
	zeros := [0.0, 0.0, 0.0, 0.0]
	sz := optimal_projection_scale_f64(c2, zeros, 1e-8) or { panic(err) }
	assert sz == 0.0
	gz := apply_scaled_guidance_f64(c2, zeros, 0, ScaledGuidanceConfig{
		guidance_scale:  4.0
		zero_init_steps: 0
		norm_eps:        1e-8
	}) or { panic(err) }
	for i := 0; i < gz.len; i++ {
		assert math.abs(gz[i] - 4.0 * c2[i]) < 1e-13
	}
}

fn test_scaled_guidance_rejects_invalid_inputs() {
	c := [1.0, 2.0]
	u := [1.0, 2.0, 3.0]
	cfg := ScaledGuidanceConfig{
		guidance_scale:  3.0
		zero_init_steps: 0
		norm_eps:        1e-8
	}

	mut failed := false
	apply_scaled_guidance_f64(c, u, 0, cfg) or { failed = true }
	assert failed, 'length mismatch must fail'

	failed = false
	apply_scaled_guidance_f64([], [], 0, cfg) or { failed = true }
	assert failed, 'empty slices must fail'

	failed = false
	apply_scaled_guidance_f64(c, [1.0, 2.0], -1, cfg) or { failed = true }
	assert failed, 'negative step index must fail'

	failed = false
	apply_scaled_guidance_f64([math.nan(), 1.0], [1.0, 1.0], 0, cfg) or { failed = true }
	assert failed, 'NaN input must fail'

	failed = false
	apply_scaled_guidance_f64([1.0, 1.0], [math.inf(1), 1.0], 0, cfg) or { failed = true }
	assert failed, 'Inf input must fail'

	failed = false
	apply_scaled_guidance_f64(c, [1.0, 2.0], 0, ScaledGuidanceConfig{
		guidance_scale:  math.nan()
		zero_init_steps: 0
		norm_eps:        1e-8
	}) or { failed = true }
	assert failed, 'NaN guidance_scale must fail'

	failed = false
	apply_scaled_guidance_f64(c, [1.0, 2.0], 0, ScaledGuidanceConfig{
		guidance_scale:  2.0
		zero_init_steps: -1
		norm_eps:        1e-8
	}) or { failed = true }
	assert failed, 'negative zero_init_steps must fail'

	failed = false
	optimal_projection_scale_f64(c, [1.0, 2.0], 0.0) or { failed = true }
	assert failed, 'zero norm_eps must fail'
}

// ============================================================================
// 2. Momentum Projected Guidance Tests (Algorithm 1)
// ============================================================================

fn test_projected_guidance_matches_standard_cfg_limit() {
	cond := [1.2, -0.8, 3.1, -2.0]
	uncond := [-0.4, 0.5, 1.1, 0.3]
	w := 7.5
	mut st := ProjectedGuidanceState{}
	got := apply_projected_guidance_f64(mut st, cond, uncond, ProjectedGuidanceConfig{
		guidance_scale:  w
		parallel_weight: 1.0
		momentum_beta:   0.0
		norm_threshold:  0.0
		norm_eps:        1e-8
	}) or { panic(err) }
	ref := core.cfg_combine_f64(uncond, cond, w, 0.0) or { panic(err) }
	for i := 0; i < got.len; i++ {
		assert math.abs(got[i] - ref[i]) < 1e-12, 'idx ${i}: got=${got[i]} ref=${ref[i]}'
	}
	assert !st.initialized, 'beta == 0 must not initialize momentum state'
}

fn test_projected_guidance_orthogonality_and_norm_cap() {
	cond := [3.0, 4.0, 0.0, 0.0]
	uncond := [0.0, 1.0, 5.0, -5.0]
	mut st := ProjectedGuidanceState{}

	// parallel_weight == 0.0 => (v_guided - cond) must be strictly orthogonal to cond.
	got_orth := apply_projected_guidance_f64(mut st, cond, uncond, ProjectedGuidanceConfig{
		guidance_scale:  6.0
		parallel_weight: 0.0
		momentum_beta:   0.0
		norm_threshold:  0.0
		norm_eps:        1e-8
	}) or { panic(err) }
	mut dot := 0.0
	for i := 0; i < cond.len; i++ {
		dot += (got_orth[i] - cond[i]) * cond[i]
	}
	assert math.abs(dot) < 1e-12, 'expected orthogonal update, dot=${dot}'

	// norm_threshold == 2.0 with eta == 1.0, w == 2.0 => ||v_guided - cond||_2 == 2.0.
	got_cap := apply_projected_guidance_f64(mut st, cond, uncond, ProjectedGuidanceConfig{
		guidance_scale:  2.0
		parallel_weight: 1.0
		momentum_beta:   0.0
		norm_threshold:  2.0
		norm_eps:        1e-8
	}) or { panic(err) }
	mut n2 := 0.0
	for i := 0; i < cond.len; i++ {
		d := got_cap[i] - cond[i]
		n2 += d * d
	}
	assert math.abs(math.sqrt(n2) - 2.0) < 1e-12, 'expected capped norm 2.0, got ${math.sqrt(n2)}'

	// Zero conditional vector must stay finite and pass diff through unprojected.
	zeros := [0.0, 0.0, 0.0, 0.0]
	got_zero := apply_projected_guidance_f64(mut st, zeros, uncond, ProjectedGuidanceConfig{
		guidance_scale:  3.0
		parallel_weight: 0.0
		momentum_beta:   0.0
		norm_threshold:  0.0
		norm_eps:        1e-8
	}) or { panic(err) }
	for i := 0; i < zeros.len; i++ {
		expected := (3.0 - 1.0) * (-uncond[i])
		assert math.abs(got_zero[i] - expected) < 1e-12
	}
}

fn test_projected_guidance_multistep_momentum_and_reset() {
	steps_c := [
		[1.0, -2.0, 0.5, 3.0],
		[1.5, -1.5, 1.0, 2.5],
		[2.0, -0.5, -1.5, 1.0],
		[0.2, 2.2, -0.8, 0.4],
	]
	steps_u := [
		[0.2, -0.5, 0.1, 1.0],
		[-0.3, 0.4, 0.2, 0.5],
		[0.5, -0.2, -0.3, 0.1],
		[-0.1, 0.8, -0.2, 0.2],
	]
	cfg := ProjectedGuidanceConfig{
		guidance_scale:  4.5
		parallel_weight: 0.25
		momentum_beta:   -0.5
		norm_threshold:  2.5
		norm_eps:        1e-8
	}

	mut st := ProjectedGuidanceState{}
	mut oracle_m := []f64{}
	mut has_m := false
	for t := 0; t < steps_c.len; t++ {
		got := apply_projected_guidance_f64(mut st, steps_c[t], steps_u[t], cfg) or { panic(err) }
		exp, next_m := oracle_projected_step(mut oracle_m, has_m, steps_c[t], steps_u[t],
			cfg.guidance_scale, cfg.parallel_weight, cfg.momentum_beta, cfg.norm_threshold)
		oracle_m = next_m.clone()
		has_m = true
		for i := 0; i < got.len; i++ {
			assert math.abs(got[i] - exp[i]) < 1e-12, 'step ${t} idx ${i}: got=${got[i]} exp=${exp[i]}'
		}
	}

	// reset() must reproduce exact step-0 output.
	st.reset()
	assert !st.initialized
	assert st.running_avg.len == 0
	got_after_reset := apply_projected_guidance_f64(mut st, steps_c[0], steps_u[0], cfg) or {
		panic(err)
	}
	mut fresh_m := []f64{}
	exp0, _ := oracle_projected_step(mut fresh_m, false, steps_c[0], steps_u[0], cfg.guidance_scale,
		cfg.parallel_weight, cfg.momentum_beta, cfg.norm_threshold)
	for i := 0; i < got_after_reset.len; i++ {
		assert math.abs(got_after_reset[i] - exp0[i]) < 1e-12
	}
}

fn test_projected_guidance_rejects_invalid_inputs() {
	mut st := ProjectedGuidanceState{}
	cfg := ProjectedGuidanceConfig{
		guidance_scale:  3.0
		parallel_weight: 0.5
		momentum_beta:   -0.5
		norm_threshold:  1.0
		norm_eps:        1e-8
	}
	_ = apply_projected_guidance_f64(mut st, [1.0, 2.0], [0.5, 0.5], cfg) or { panic(err) }

	// Changing vector length without reset() must fail closed.
	mut failed := false
	apply_projected_guidance_f64(mut st, [1.0, 2.0, 3.0], [0.5, 0.5, 0.5], cfg) or {
		failed = true
	}
	assert failed, 'momentum buffer length mismatch must fail'

	failed = false
	apply_projected_guidance_f64(mut st, [1.0, 2.0], [0.5, 0.5], ProjectedGuidanceConfig{
		norm_threshold: -0.1
	}) or { failed = true }
	assert failed, 'negative norm_threshold must fail'

	failed = false
	apply_projected_guidance_f64(mut st, [math.nan(), 2.0], [0.5, 0.5], cfg) or { failed = true }
	assert failed, 'NaN cond must fail'
}

// ============================================================================
// 3. Timestep-Modulated Residual Cache Tests
// ============================================================================

fn test_residual_cache_l1_and_poly_oracles() {
	curr := [1.0, -2.0, 3.0, -4.0]
	prev := [0.5, -1.0, 3.5, -2.0]
	// |0.5| + |-1.0| + |-0.5| + |-2.0| = 4.0; |0.5| + |-1.0| + |3.5| + |-2.0| = 7.0
	eps := 1e-8
	got_d := helper_relative_l1_distance_f64(curr, prev, eps) or { panic(err) }
	exp_d := 4.0 / (7.0 + eps)
	assert math.abs(got_d - exp_d) < 1e-14, 'rel_l1=${got_d} expected=${exp_d}'

	// Identical slices produce exact 0.0 (even when zero).
	assert (helper_relative_l1_distance_f64([0.0, 0.0], [0.0, 0.0], eps) or { panic(err) }) == 0.0

	// Polynomial p(x) = 2x^3 - 3x^2 + 0.5x - 1.25 (descending degree).
	coeffs := [2.0, -3.0, 0.5, -1.25]
	for x in [-1.5, 0.0, 0.25, 1.0, 2.2] {
		got_p := poly_rescale_f64(x, coeffs) or { panic(err) }
		exp_p := 2.0 * x * x * x - 3.0 * x * x + 0.5 * x - 1.25
		assert math.abs(got_p - exp_p) < 1e-13, 'p(${x})=${got_p} expected=${exp_p}'
	}
}

fn test_residual_cache_state_machine_and_lifecycle() {
	// Linear rescaling p(d) = 1.0 * d + 0.0 makes accumulated distance equal exact sum of rel_l1.
	cfg := ResidualCacheConfig{
		rel_l1_thresh:     0.25
		poly_coeffs:       [1.0, 0.0]
		total_steps:       6
		force_first_steps: 1
		force_last_step:   true
		norm_eps:          1e-8
	}
	mut cs := TestResidualCacheOracle{}

	// Step 0: always recompute (first step).
	assert (helper_residual_should_recompute(mut cs, 0, [10.0, 10.0], cfg) or { panic(err) }) == true
	assert cs.state.awaiting_residual == true
	// Calling residual_cache_apply_cached before store_residual must fail closed.
	mut failed := false
	residual_cache_apply_cached(&cs, [1.0, 2.0, 3.0]) or { failed = true }
	assert failed, 'apply_cached must fail while awaiting residual'
	helper_residual_store(mut cs, [0.5, -0.5, 1.0]) or { panic(err) }
	assert cs.state.awaiting_residual == false

	// Step 1: rel_l1 = (1 + 1) / (20 + 1e-8) ≈ 0.1 < 0.25 => reuse.
	assert (helper_residual_should_recompute(mut cs, 1, [11.0, 11.0], cfg) or { panic(err) }) == false
	out1 := residual_cache_apply_cached(&cs, [2.0, 3.0, 4.0]) or { panic(err) }
	assert math.abs(out1[0] - 2.5) < 1e-14
	assert math.abs(out1[1] - 2.5) < 1e-14
	assert math.abs(out1[2] - 5.0) < 1e-14

	// Step 2: rel_l1 = (1 + 1) / (22 + 1e-8) ≈ 0.0909 => acc ≈ 0.1909 < 0.25 => reuse.
	assert (helper_residual_should_recompute(mut cs, 2, [12.0, 12.0], cfg) or { panic(err) }) == false

	// Step 3: rel_l1 = (1 + 1) / (24 + 1e-8) ≈ 0.0833 => acc ≈ 0.2742 >= 0.25 => recompute & reset acc.
	assert (helper_residual_should_recompute(mut cs, 3, [13.0, 13.0], cfg) or { panic(err) }) == true
	assert cs.state.accumulated_dist == 0.0
	helper_residual_store(mut cs, [1.0, 1.0, -1.0]) or { panic(err) }

	// Step 4: identical input => rel_l1 == 0.0 => reuse.
	assert (helper_residual_should_recompute(mut cs, 4, [13.0, 13.0], cfg) or { panic(err) }) == false
	out4 := residual_cache_apply_cached(&cs, [5.0, 5.0, 5.0]) or { panic(err) }
	assert math.abs(out4[0] - 6.0) < 1e-14
	assert math.abs(out4[1] - 6.0) < 1e-14
	assert math.abs(out4[2] - 4.0) < 1e-14

	// Step 5 (last step): forced recompute even though input is identical.
	assert (helper_residual_should_recompute(mut cs, 5, [13.0, 13.0], cfg) or { panic(err) }) == true
	helper_residual_store(mut cs, [0.0, 0.0, 0.0]) or { panic(err) }
	assert cs.state.recompute_count == 3
	assert cs.state.reuse_count == 3

	// Zero-threshold disables skipping completely (every step recomputes).
	cfg_off := ResidualCacheConfig{
		rel_l1_thresh:     0.0
		poly_coeffs:       [1.0, 0.0]
		total_steps:       3
		force_first_steps: 1
		force_last_step:   true
		norm_eps:          1e-8
	}
	cs.reset()
	assert cs.state.recompute_count == 0 && cs.state.reuse_count == 0 && !cs.state.has_prev
		&& !cs.state.has_residual
	for s := 0; s < 3; s++ {
		assert (helper_residual_should_recompute(mut cs, s, [1.0, 2.0], cfg_off) or { panic(err) }) == true
		helper_residual_store(mut cs, [0.1, 0.2]) or { panic(err) }
	}
	assert cs.state.recompute_count == 3 && cs.state.reuse_count == 0

	// Negative polynomial output clamps increment at 0 (never subtracts prior accumulated error).
	cfg_neg := ResidualCacheConfig{
		rel_l1_thresh:     0.5
		poly_coeffs:       [-10.0, -1.0]
		total_steps:       4
		force_first_steps: 1
		force_last_step:   true
		norm_eps:          1e-8
	}
	cs.reset()
	assert (helper_residual_should_recompute(mut cs, 0, [1.0, 1.0], cfg_neg) or { panic(err) }) == true
	helper_residual_store(mut cs, [0.0, 0.0]) or { panic(err) }
	assert (helper_residual_should_recompute(mut cs, 1, [2.0, 2.0], cfg_neg) or { panic(err) }) == false
	assert cs.state.accumulated_dist == 0.0

	// Zero-to-nonzero anchor transition forces recompute.
	cs.reset()
	assert (helper_residual_should_recompute(mut cs, 0, [0.0, 0.0], cfg) or { panic(err) }) == true
	helper_residual_store(mut cs, [0.1, 0.1]) or { panic(err) }
	assert (helper_residual_should_recompute(mut cs, 1, [0.5, 0.0], cfg) or { panic(err) }) == true
}

fn test_residual_cache_rejects_invalid_transitions_and_shapes() {
	cfg := ResidualCacheConfig{
		rel_l1_thresh:     0.2
		poly_coeffs:       [1.0, 0.0]
		total_steps:       4
		force_first_steps: 1
		force_last_step:   true
		norm_eps:          1e-8
	}
	mut cs := TestResidualCacheOracle{}

	// apply_cached before any residual stored fails closed.
	mut failed := false
	residual_cache_apply_cached(&cs, [1.0, 2.0]) or { failed = true }
	assert failed, 'apply_cached without residual must fail'

	// Empty poly_coeffs fails closed.
	failed = false
	helper_residual_should_recompute(mut cs, 0, [1.0, 2.0], ResidualCacheConfig{
		rel_l1_thresh: 0.2
		poly_coeffs:   []
		total_steps:   4
	}) or { failed = true }
	assert failed, 'empty poly_coeffs must fail'

	// Out-of-bounds step index fails closed.
	failed = false
	helper_residual_should_recompute(mut cs, 4, [1.0, 2.0], cfg) or { failed = true }
	assert failed, 'step_index >= total_steps must fail'

	// Valid step 0.
	assert (helper_residual_should_recompute(mut cs, 0, [1.0, 2.0], cfg) or { panic(err) }) == true
	helper_residual_store(mut cs, [0.1, 0.2, 0.3]) or { panic(err) }

	// Non-monotonic step index fails closed.
	failed = false
	helper_residual_should_recompute(mut cs, 0, [1.0, 2.0], cfg) or { failed = true }
	assert failed, 'non-monotonic step_index must fail'

	// Mismatched modulated_input length fails closed.
	failed = false
	helper_residual_should_recompute(mut cs, 1, [1.0, 2.0, 3.0], cfg) or { failed = true }
	assert failed, 'modulated_input length mismatch must fail'

	// Mismatched apply_cached length fails closed (residual len 3 vs input len 2).
	failed = false
	residual_cache_apply_cached(&cs, [1.0, 2.0]) or { failed = true }
	assert failed, 'apply_cached length mismatch must fail'

	// store_residual without pending recompute fails closed.
	failed = false
	helper_residual_store(mut cs, [0.1, 0.2, 0.3]) or { failed = true }
	assert failed, 'store_residual without awaiting_residual must fail'

	// Mismatched store_residual length fails closed.
	failed = false
	helper_residual_store(mut cs, [0.1, 0.2]) or { failed = true }
	assert failed, 'store_residual length mismatch must fail'

	// Non-finite input fails closed.
	failed = false
	helper_residual_should_recompute(mut cs, 1, [math.nan(), 2.0], cfg) or { failed = true }
	assert failed, 'NaN modulated_input must fail'
}

fn helper_l1_distance_pair_f64(curr []f64, prev []f64) !(f64, f64) {
	mut diff_l1 := 0.0
	mut prev_l1 := 0.0
	for i := 0; i < curr.len; i++ {
		diff_l1 += math.abs(curr[i] - prev[i])
		prev_l1 += math.abs(prev[i])
	}
	if !is_finite_f64(diff_l1) || !is_finite_f64(prev_l1) {
		return error('relative_l1_distance: non-finite L1 norm')
	}
	return diff_l1, prev_l1
}

fn helper_relative_l1_distance_f64(curr []f64, prev []f64, norm_eps f64) !f64 {
	if curr.len == 0 || prev.len == 0 {
		return error('relative_l1_distance: curr and prev must be non-empty')
	}
	if curr.len != prev.len {
		return error('relative_l1_distance: length mismatch curr=${curr.len} prev=${prev.len}')
	}
	if !is_finite_f64(norm_eps) || norm_eps <= 0.0 {
		return error('relative_l1_distance: norm_eps must be finite and > 0')
	}
	check_finite_slice_f64(curr, 'relative_l1_distance.curr')!
	check_finite_slice_f64(prev, 'relative_l1_distance.prev')!
	diff_l1, prev_l1 := helper_l1_distance_pair_f64(curr, prev)!
	if diff_l1 == 0.0 {
		return 0.0
	}
	res := diff_l1 / (prev_l1 + norm_eps)
	if !is_finite_f64(res) {
		return error('relative_l1_distance: non-finite distance')
	}
	return res
}

struct TestResidualCacheOracle {
mut:
	state           ResidualCacheState
	prev_input      []f64
	cached_residual []f64
}

fn (mut o TestResidualCacheOracle) reset() {
	o.state.reset()
	o.prev_input = []f64{}
	o.cached_residual = []f64{}
}

fn helper_residual_should_recompute(mut s TestResidualCacheOracle, step_index int, modulated_input []f64, cfg ResidualCacheConfig) !bool {
	validate_residual_cache_cfg(cfg)!
	check_finite_slice_f64(modulated_input, 'residual_cache.modulated_input')!
	if s.state.has_prev && s.prev_input.len != modulated_input.len {
		return error('residual_cache: modulated_input length mismatch prev=${s.prev_input.len} curr=${modulated_input.len}')
	}
	mut rel_l1 := 0.0
	mut zero_to_nonzero := false
	if s.state.has_prev && !s.state.needs_force_recompute(step_index, cfg) {
		diff_l1, prev_l1 := helper_l1_distance_pair_f64(modulated_input, s.prev_input)!
		if prev_l1 == 0.0 && diff_l1 > 0.0 {
			zero_to_nonzero = true
		} else {
			rel_l1 = if diff_l1 == 0.0 { 0.0 } else { diff_l1 / (prev_l1 + cfg.norm_eps) }
			if !is_finite_f64(rel_l1) {
				return error('residual_cache: non-finite relative L1 distance')
			}
		}
	}
	should_calc := s.state.step_rel_l1(step_index, rel_l1, zero_to_nonzero, cfg)!
	s.prev_input = modulated_input.clone()
	s.state.has_prev = true
	return should_calc
}

fn helper_residual_store(mut s TestResidualCacheOracle, residual []f64) ! {
	if !s.state.awaiting_residual {
		return error('residual_cache: store_residual called without pending recompute')
	}
	check_finite_slice_f64(residual, 'residual_cache.store_residual')!
	if s.state.has_residual && s.cached_residual.len != residual.len {
		return error('residual_cache: residual length mismatch cached=${s.cached_residual.len} new=${residual.len}')
	}
	s.cached_residual = residual.clone()
	s.state.mark_residual_stored()!
}

fn residual_cache_apply_cached(s &TestResidualCacheOracle, input []f64) ![]f64 {
	if !s.state.has_residual {
		return error('residual_cache: no cached residual available')
	}
	if s.state.awaiting_residual {
		return error('residual_cache: pending recompute residual not yet stored')
	}
	check_finite_slice_f64(input, 'residual_cache.apply_cached.input')!
	if input.len != s.cached_residual.len {
		return error('residual_cache: apply_cached length mismatch input=${input.len} cached=${s.cached_residual.len}')
	}
	mut out := []f64{len: input.len}
	for i := 0; i < input.len; i++ {
		v := input[i] + s.cached_residual[i]
		if !is_finite_f64(v) {
			return error('residual_cache: non-finite cached output at index ${i}')
		}
		out[i] = v
	}
	return out
}

fn test_guidance_percentile_clamp_oracle_and_guards() {
	uncond := [0.1, -0.2, 0.3, 0.0, -0.5, 0.2, 0.4, -0.1, 0.0, 0.2]
	cond := [0.2, -0.1, 0.4, 2.5, -0.4, 0.3, 0.5, -0.2, 0.1, 0.25]
	cfg_scale := 15.0
	std := core.cfg_combine_f64(uncond, cond, cfg_scale, 0.0)!

	// Disabled or percentile >= 1.0 must match standard CFG bit-exact.
	off := apply_guidance_percentile_clamp_f64(uncond, cond, cfg_scale, core.GuidanceClampConfig{
		enabled:     false
		percentile:  0.9
		mimic_scale: 7.0
	})!
	assert off == std
	p1 := apply_guidance_percentile_clamp_f64(uncond, cond, cfg_scale, core.GuidanceClampConfig{
		enabled:     true
		percentile:  1.0
		mimic_scale: 7.0
	})!
	assert p1 == std

	// Enabled with outlier spike compresses magnitude below standard CFG.
	clamped := apply_guidance_percentile_clamp_f64(uncond, cond, cfg_scale, core.GuidanceClampConfig{
		enabled:     true
		percentile:  0.9
		mimic_scale: 7.0
	})!
	mut max_std := 0.0
	mut max_clamped := 0.0
	for i := 0; i < std.len; i++ {
		if math.abs(std[i]) > max_std {
			max_std = math.abs(std[i])
		}
		if math.abs(clamped[i]) > max_clamped {
			max_clamped = math.abs(clamped[i])
		}
	}
	assert max_clamped < max_std, 'expected clamped max ${max_clamped} < std max ${max_std}'

	// Same cfg_scale == mimic_scale clamps only the extreme outlier spike.
	same_scale := apply_guidance_percentile_clamp_f64(uncond, cond, cfg_scale, core.GuidanceClampConfig{
		enabled:     true
		percentile:  0.9
		mimic_scale: cfg_scale
	})!
	assert math.abs(same_scale[3]) < math.abs(std[3])
	assert same_scale[0] == std[0]

	// Default-DENY invalid inputs.
	if _ := apply_guidance_percentile_clamp_f64(uncond, cond, cfg_scale, core.GuidanceClampConfig{
		enabled:     true
		percentile:  0.0
		mimic_scale: 7.0
	}) {
		assert false, 'expected percentile=0 rejection'
	}
	if _ := apply_guidance_percentile_clamp_f64(uncond, cond, cfg_scale, core.GuidanceClampConfig{
		enabled:     true
		percentile:  0.95
		mimic_scale: -1.0
	}) {
		assert false, 'expected negative mimic_scale rejection'
	}
}

fn test_spectral_balance_nchw_f32_oracle_and_guards() {
	// ch=4, h=2, w=2: first 2 channels scaled by b_gain; last 2 unchanged.
	mut b_in := []f32{len: 16}
	mut s_in := []f32{len: 16}
	for i := 0; i < 16; i++ {
		b_in[i] = f32(i + 1)
		s_in[i] = if i < 8 { f32(4.0) } else { f32(if i % 2 == 0 { 1.0 } else { -1.0 }) }
	}
	// Unity is bit-exact identity.
	bu, su := apply_spectral_balance_nchw_f32(b_in, s_in, 4, 2, 2, f32(1.0), f32(1.0))!
	assert bu == b_in && su == s_in

	// Non-unity scales first half of backbone channels and attenuates DC skip component.
	b_out, s_out := apply_spectral_balance_nchw_f32(b_in, s_in, 4, 2, 2, f32(1.5), f32(0.5))!
	for i := 0; i < 8; i++ {
		assert math.abs(f64(b_out[i]) - f64(b_in[i]) * 1.5) < 1e-6
	}
	for i := 8; i < 16; i++ {
		assert b_out[i] == b_in[i]
	}
	// Constant DC channel [0..7] scales exactly by s_gain = 0.5 -> 2.0.
	for i := 0; i < 8; i++ {
		assert math.abs(f64(s_out[i]) - 2.0) < 1e-6
	}
	// Alternating high-freq channel preserves contrast relative to mean.
	assert math.abs(f64(s_out[8]) - f64(s_out[9])) > 1.0

	// Default-DENY on negative gain / shape mismatch / NaN.
	if _, _ := apply_spectral_balance_nchw_f32(b_in, s_in, 4, 2, 2, f32(-0.1), f32(1.0)) {
		assert false, 'expected negative b_gain rejection'
	}
	if _, _ := apply_spectral_balance_nchw_f32(b_in, [f32(1.0)], 4, 2, 2, f32(1.2), f32(0.8)) {
		assert false, 'expected length mismatch rejection'
	}
	mut bad := b_in.clone()
	bad[0] = f32(math.nan())
	if _, _ := apply_spectral_balance_nchw_f32(bad, s_in, 4, 2, 2, f32(1.2), f32(0.8)) {
		assert false, 'expected NaN rejection'
	}
}

fn test_spectral_balance_wave5_pub_fn_coverage() {
	assert spectral_balance_is_unity(core.SpectralBalanceConfig{ b1: 1.0, b2: 1.0, s1: 1.0, s2: 1.0 })
	assert !spectral_balance_is_unity(core.SpectralBalanceConfig{ b1: 1.2, b2: 1.0, s1: 1.0, s2: 1.0 })
	b_in := []f32{len: 16, init: 1.0}
	s_in := []f32{len: 16, init: 0.5}
	b_out, s_out := spectral_balance_pair_any_ch(b_in, 4, s_in, 4, 2, 2, core.SpectralBalanceConfig{
		b1: 1.0
		b2: 1.0
		s1: 1.0
		s2: 1.0
	}, 0) or { panic(err) }
	assert b_out == b_in && s_out == s_in
}
