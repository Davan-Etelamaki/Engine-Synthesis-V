// Unit tests for tangential CFG/NAG projection (apply_tangential_guidance_f32),
// visual goal anchoring with copy-identity drift baseline and 2%-98% quantile
// parameter clamping (VisualEditDriftGuard, arXiv:2610.06805), and exact ternary
// {-1, 0, +1} <2, 2, 2> / <2, 3, 3> integer bilinear matmul (Hopcroft & Kerr 1971).
// Verifies closed-form FP64/i64 independent oracles, basis proofs, and fail-closed guards.
module engine

import math
import diffusion.core
import diffusion.guidance
import diffusion.ops

fn oracle_tangential_f64(cond []f32, uncond []f32, w f64, par_s f64, perp_s f64, cap_ratio f64, eps f64) []f64 {
	n := cond.len
	mut cn2 := 0.0
	mut dot := 0.0
	for i := 0; i < n; i++ {
		c := f64(cond[i])
		u := f64(uncond[i])
		cn2 += c * c
		dot += (c - u) * c
	}
	cn := math.sqrt(cn2)
	proj := if cn > eps { dot / cn2 } else { 0.0 }
	mut out := []f64{len: n}
	mut yn2 := 0.0
	for i := 0; i < n; i++ {
		c := f64(cond[i])
		d := c - f64(uncond[i])
		d_par := proj * c
		d_perp := d - d_par
		y := c + (w - 1.0) * (par_s * d_par + perp_s * d_perp)
		out[i] = y
		yn2 += y * y
	}
	if cap_ratio > 0.0 && cn > eps {
		max_n := cap_ratio * cn
		yn := math.sqrt(yn2)
		if yn > max_n {
			sc := max_n / yn
			for i := 0; i < n; i++ {
				out[i] *= sc
			}
		}
	}
	return out
}

fn oracle_matmul_i64(a []i32, b []i32, rows int, m int, n int) []i64 {
	mut c := []i64{len: rows * n}
	for i := 0; i < rows; i++ {
		for j := 0; j < n; j++ {
			mut acc := i64(0)
			for k := 0; k < m; k++ {
				acc += i64(a[i * m + k]) * i64(b[k * n + j])
			}
			c[i * n + j] = acc
		}
	}
	return c
}

// ============================================================================
// 1. Tangential CFG/NAG Projection Tests
// ============================================================================

fn test_tangential_guidance_oracle_orthogonality_and_cap() {
	cond := [f32(3.0), f32(4.0), f32(-1.0), f32(0.5)]
	uncond := [f32(0.5), f32(1.0), f32(3.5), f32(-2.5)]

	// Pure tangential projection (parallel_scale == 0.0): update (y - cond) is strictly
	// orthogonal to cond, eliminating parallel oversaturation.
	cfg_orth := guidance.TangentialGuidanceConfig{
		guidance_scale: f32(6.5)
		parallel_scale: f32(0.0)
		perp_scale:     f32(1.25)
		cap_ratio:      f32(0.0)
		norm_eps:       f32(1e-8)
	}
	got_orth := guidance.apply_tangential_guidance_f32(cond, uncond, cfg_orth) or { panic(err) }
	exp_orth := oracle_tangential_f64(cond, uncond, 6.5, 0.0, 1.25, 0.0, 1e-8)
	mut dot := 0.0
	for i := 0; i < cond.len; i++ {
		assert math.abs(f64(got_orth[i]) - exp_orth[i]) < 1e-5
		dot += (f64(got_orth[i]) - f64(cond[i])) * f64(cond[i])
	}
	assert math.abs(dot) < 1e-4, 'expected tangential update orthogonal to cond, dot=${dot}'

	// Standard CFG limit (parallel_scale == 1.0, perp_scale == 1.0, cap_ratio == 0.0).
	got_cfg := guidance.apply_tangential_guidance_f32(cond, uncond, guidance.TangentialGuidanceConfig{
		guidance_scale: f32(7.0)
		parallel_scale: f32(1.0)
		perp_scale:     f32(1.0)
		cap_ratio:      f32(0.0)
		norm_eps:       f32(1e-8)
	}) or { panic(err) }
	ref_cfg := core.cfg_combine_f64(core.f32_slice_to_f64(uncond), core.f32_slice_to_f64(cond), 7.0, 0.0) or {
		panic(err)
	}
	for i := 0; i < cond.len; i++ {
		assert math.abs(f64(got_cfg[i]) - ref_cfg[i]) < 1e-5
	}

	// w == 1.0 with cap disabled returns exact cond.
	got_id := guidance.apply_tangential_guidance_f32(cond, uncond, guidance.TangentialGuidanceConfig{
		guidance_scale: f32(1.0)
		parallel_scale: f32(0.0)
		perp_scale:     f32(1.0)
		cap_ratio:      f32(0.0)
		norm_eps:       f32(1e-8)
	}) or { panic(err) }
	for i := 0; i < cond.len; i++ {
		assert got_id[i] == cond[i]
	}

	// Soft magnitude cap enforces ||y||_2 <= cap_ratio * ||cond||_2.
	cap_ratio := f32(1.2)
	got_cap := guidance.apply_tangential_guidance_f32(cond, uncond, guidance.TangentialGuidanceConfig{
		guidance_scale: f32(8.0)
		parallel_scale: f32(0.2)
		perp_scale:     f32(1.0)
		cap_ratio:      cap_ratio
		norm_eps:       f32(1e-8)
	}) or { panic(err) }
	exp_cap := oracle_tangential_f64(cond, uncond, 8.0, 0.2, 1.0, f64(cap_ratio), 1e-8)
	mut cn2 := 0.0
	mut yn2 := 0.0
	for i := 0; i < cond.len; i++ {
		assert math.abs(f64(got_cap[i]) - exp_cap[i]) < 1e-5
		cn2 += f64(cond[i]) * f64(cond[i])
		yn2 += f64(got_cap[i]) * f64(got_cap[i])
	}
	assert math.sqrt(yn2) <= f64(cap_ratio) * math.sqrt(cn2) + 1e-5

	// Zero cond vector stays finite and avoids divide-by-zero.
	zeros := [f32(0.0), f32(0.0), f32(0.0), f32(0.0)]
	got_z := guidance.apply_tangential_guidance_f32(zeros, uncond, guidance.TangentialGuidanceConfig{
		guidance_scale: f32(4.0)
		parallel_scale: f32(0.0)
		perp_scale:     f32(1.0)
		cap_ratio:      f32(1.5)
		norm_eps:       f32(1e-8)
	}) or { panic(err) }
	for i := 0; i < zeros.len; i++ {
		assert math.abs(f64(got_z[i]) - (3.0 * (-f64(uncond[i])))) < 1e-5
	}
}

fn test_tangential_guidance_wired_into_guidance_sota_and_guards() {
	cond := [f32(1.5), f32(-2.0), f32(0.75), f32(2.25)]
	uncond := [f32(0.25), f32(-0.5), f32(1.25), f32(0.5)]
	mut st := guidance.ProjectedGuidanceState{}

	// Stateless fast path delegates through apply_tangential_guidance_f32.
	via_sota := guidance.apply_projected_guidance_f32(mut st, cond, uncond, guidance.ProjectedGuidanceConfig{
		guidance_scale:  5.0
		parallel_weight: 0.0
		momentum_beta:   0.0
		norm_threshold:  0.0
		norm_eps:        1e-8
	}, f32(1.3)) or { panic(err) }
	direct := guidance.apply_tangential_guidance_f32(cond, uncond, guidance.TangentialGuidanceConfig{
		guidance_scale: f32(5.0)
		parallel_scale: f32(0.0)
		perp_scale:     f32(1.0)
		cap_ratio:      f32(1.3)
		norm_eps:       f32(1e-8)
	}) or { panic(err) }
	assert via_sota == direct
	assert !st.initialized

	// Stateful momentum path delegates through apply_projected_guidance_f64.
	via_mom := guidance.apply_projected_guidance_f32(mut st, cond, uncond, guidance.ProjectedGuidanceConfig{
		guidance_scale:  5.0
		parallel_weight: 0.25
		momentum_beta:   -0.5
		norm_threshold:  2.0
		norm_eps:        1e-8
	}, f32(0.0)) or { panic(err) }
	assert via_mom.len == cond.len
	assert st.initialized

	// Fail-closed guards.
	if _ := guidance.apply_tangential_guidance_f32([], [], guidance.TangentialGuidanceConfig{}) {
		assert false, 'empty slices must fail'
	}
	if _ := guidance.apply_tangential_guidance_f32([f32(1.0)], [f32(1.0), f32(2.0)], guidance.TangentialGuidanceConfig{}) {
		assert false, 'length mismatch must fail'
	}
	if _ := guidance.apply_tangential_guidance_f32([f32(math.nan())], [f32(1.0)], guidance.TangentialGuidanceConfig{}) {
		assert false, 'NaN cond must fail'
	}
	if _ := guidance.apply_tangential_guidance_f32([f32(1.0)], [f32(1.0)], guidance.TangentialGuidanceConfig{
		cap_ratio: f32(-0.5)
	}) {
		assert false, 'negative cap_ratio must fail'
	}
	if _ := guidance.apply_tangential_guidance_f32([f32(1.0)], [f32(1.0)], guidance.TangentialGuidanceConfig{
		norm_eps: f32(0.0)
	}) {
		assert false, 'non-positive norm_eps must fail'
	}
}

// ============================================================================
// 2. Visual Goal Anchoring, Copy-Identity Drift & 2%-98% Quantile Clamp Tests
// ============================================================================

fn test_visual_edit_drift_guard_noop_drift_and_quantiles() {
	// Fit empirical 2%-98% quantile bounds from 101 linearly spaced samples.
	mut s_samples := []f64{cap: 101}
	mut c_samples := []f64{cap: 101}
	mut a_samples := []f64{cap: 101}
	for i := 0; i <= 100; i++ {
		t := f64(i) / 100.0
		s_samples << 0.05 + 0.95 * t // [0.05, 1.00] -> 2%=0.069, 98%=0.981
		c_samples << 1.0 + 14.0 * t // [1.0, 15.0]  -> 2%=1.28,  98%=14.72
		a_samples << -1.0 + 2.0 * t // [-1.0, 1.0]  -> 2%=-0.96, 98%=0.96
	}
	q := guidance.fit_visual_edit_quantile_bounds(s_samples, c_samples, a_samples) or { panic(err) }
	assert math.abs(f64(q.strength_min) - 0.069) < 1e-4
	assert math.abs(f64(q.strength_max) - 0.981) < 1e-4
	assert math.abs(f64(q.cfg_min) - 1.28) < 1e-3
	assert math.abs(f64(q.cfg_max) - 14.72) < 1e-3
	assert math.abs(f64(q.adjust_min) - (-0.96)) < 1e-4
	assert math.abs(f64(q.adjust_max) - 0.96) < 1e-4

	src := [1.0, 0.0, 0.0, 0.0]
	goal := [0.0, 1.0, 0.0, 0.0]
	mut guard := guidance.new_visual_edit_drift_guard(src, goal, guidance.VisualEditDriftConfig{
		noop_delta_eps: 1e-3
		max_goal_drift: 0.25
		quantiles:      q
	}) or { panic(err) }

	// Pass 1: exact copy of source -> degenerate no-op detected.
	r1 := guard.evaluate_pass(src) or { panic(err) }
	assert r1.edit_delta == 0.0
	assert r1.is_noop
	assert r1.drift_exceeded // orthogonal to goal => drift == 1.0 > 0.25
	assert guard.noop_count == 1 && guard.pass_count == 1

	// Pass 2: meaningful edit aligned with goal -> not a no-op, low drift.
	aligned := [0.1, 0.99, 0.0, 0.0]
	r2 := guard.evaluate_pass(aligned) or { panic(err) }
	assert r2.edit_delta > 1.0
	assert !r2.is_noop
	assert r2.goal_alignment > 0.99
	assert r2.goal_drift < 0.01
	assert !r2.drift_exceeded
	assert guard.best_goal_alignment > 0.99

	// Pass 3: drifted pass pointing opposite to goal -> drift_exceeded == true.
	drifted := [0.2, -0.95, 0.1, 0.0]
	r3 := guard.evaluate_pass(drifted) or { panic(err) }
	assert !r3.is_noop
	assert r3.goal_drift > 1.5
	assert r3.drift_exceeded

	// Clamp out-of-range continuous edit params to empirical 2%-98% quantiles.
	cs_lo, cc_lo, ca_lo := guard.clamp_edit_params(f32(0.01), f32(0.5), f32(-0.99)) or {
		panic(err)
	}
	assert cs_lo == q.strength_min && cc_lo == q.cfg_min && ca_lo == q.adjust_min
	cs_hi, cc_hi, ca_hi := guard.clamp_edit_params(f32(1.0), f32(25.0), f32(0.99)) or {
		panic(err)
	}
	assert cs_hi == q.strength_max && cc_hi == q.cfg_max && ca_hi == q.adjust_max
	cs_mid, cc_mid, ca_mid := guard.clamp_edit_params(f32(0.5), f32(6.0), f32(0.2)) or {
		panic(err)
	}
	assert cs_mid == f32(0.5) && cc_mid == f32(6.0) && ca_mid == f32(0.2)

	// Fail-closed guards.
	mut uninit := guidance.VisualEditDriftGuard{}
	if _ := uninit.evaluate_pass(src) {
		assert false, 'uninitialized guard must fail'
	}
	if _ := guard.evaluate_pass([1.0, 2.0]) {
		assert false, 'length mismatch must fail'
	}
	if _, _, _ := guard.clamp_edit_params(f32(math.nan()), f32(5.0), f32(0.0)) {
		assert false, 'NaN strength must fail'
	}
	if _ := guidance.fit_visual_edit_quantile_bounds([], c_samples, a_samples) {
		assert false, 'empty strength samples must fail'
	}
}

fn test_visual_edit_drift_wired_into_edit_graph_and_workflow() {
	// Verify workflow.v build_edit_workflow_plan populates empirical edit_quantiles.
	plan := build_edit_workflow_plan(&core.ImageEditRequest{
		base:      core.ImageGenRequest{
			model:     'test-sdxl'
			prompt:    'refine lighting'
			width:     512
			height:    512
			steps:     20
			cfg_scale: f32(6.0)
		}
		image_b64: 'AAAA'
		strength:  f32(0.65)
	}, .sdxl) or { panic(err) }
	assert plan.edit_quantiles.strength_min > 0.0
	assert plan.edit_quantiles.strength_max <= 1.0
	assert plan.edit_quantiles.strength_min < plan.edit_quantiles.strength_max
	assert plan.edit_quantiles.cfg_min >= 5.0 && plan.edit_quantiles.cfg_max <= 7.0
	// Explicit in-quantile user values are preserved verbatim.
	assert math.abs(f64(plan.stages[0].denoise) - 0.65) < 1e-6
	assert math.abs(f64(plan.stages[0].cfg_scale) - 6.0) < 1e-6

	// Advisory edit_quantiles are populated while distilled cfg_scale and subtle strength are preserved verbatim.
	plan_lo := build_edit_workflow_plan(&core.ImageEditRequest{
		base:      core.ImageGenRequest{
			model:     'test-sdxl'
			prompt:    'subtle touchup'
			width:     512
			height:    512
			steps:     20
			cfg_scale: f32(2.0)
		}
		image_b64: 'AAAA'
		strength:  f32(0.22)
	}, .sdxl) or { panic(err) }
	assert plan_lo.edit_quantiles.strength_min > 0.0 && plan_lo.edit_quantiles.cfg_min >= 5.0
	assert math.abs(f64(plan_lo.stages[0].denoise) - 0.22) < 1e-6
	assert math.abs(f64(plan_lo.stages[0].cfg_scale) - 2.0) < 1e-6

	plan_hi := build_edit_workflow_plan(&core.ImageEditRequest{
		base:      core.ImageGenRequest{
			model:     'test-sdxl'
			prompt:    'strong rework'
			width:     512
			height:    512
			steps:     20
			cfg_scale: f32(18.0)
		}
		image_b64: 'AAAA'
		strength:  f32(1.0)
	}, .sdxl) or { panic(err) }
	assert plan_hi.edit_quantiles.strength_max <= 1.0 && plan_hi.edit_quantiles.cfg_max <= 7.0
	assert math.abs(f64(plan_hi.stages[0].denoise) - 1.0) < 1e-6
	assert math.abs(f64(plan_hi.stages[0].cfg_scale) - 18.0) < 1e-6

	// Distilled/turbo cfg_scale == 1.0 (CFG disabled) is preserved.
	plan_distilled := build_edit_workflow_plan(&core.ImageEditRequest{
		base:      core.ImageGenRequest{
			model:     'test-qwen'
			prompt:    'turbo edit'
			width:     512
			height:    512
			steps:     8
			cfg_scale: f32(1.0)
		}
		image_b64: 'AAAA'
		strength:  f32(0.65)
	}, .qwen_image_21) or { panic(err) }
	assert math.abs(f64(plan_distilled.stages[0].cfg_scale) - 1.0) < 1e-6

	// Verify eval_dirty_tile_plan exposes drift_report and clamped_strength on DirtyTilePlan.
	tp_hit := ops.eval_dirty_tile_plan(128, 128, 'comp.clarity', {
		'dirty_x': 16.0
		'dirty_y': 16.0
		'dirty_w': 64.0
		'dirty_h': 64.0
	}, 8)
	assert tp_hit.tile_keys.len > 0
	assert tp_hit.drift_report.pass_index == 1
	assert tp_hit.clamped_strength >= core.VisualEditQuantileBounds{}.strength_min
	assert tp_hit.clamped_strength <= core.VisualEditQuantileBounds{}.strength_max
	tp_miss := ops.eval_dirty_tile_plan(128, 128, 'comp.clarity', {
		'dirty_x': 256.0
		'dirty_y': 256.0
		'dirty_w': 32.0
		'dirty_h': 32.0
	}, 8)
	assert tp_miss.tile_keys.len == 0
	assert tp_miss.drift_report.pass_index == 0

	// Verify edit_graph.v dirty_propagate initializes drift_guard and tracks pass telemetry.
	bounds := guidance.RectI{
		x: 0
		y: 0
		w: 128
		h: 128
	}
	nodes := [
		guidance.EditNode{
			id:        1
			kind:      .source_layer
			parent_id: 0
			op_name:   'base'
			region:    guidance.RectI{ x: 16, y: 16, w: 32, h: 32 }
			halo_px:   4
		},
		guidance.EditNode{
			id:        2
			kind:      .adjustment
			parent_id: 1
			op_name:   'sharpen'
			region:    bounds
			halo_px:   6
		},
	]
	mut tracker := guidance.DirtyTracker{
		node_rev: map[u64]u64{}
	}
	_ = guidance.dirty_propagate(nodes, 1, bounds, mut tracker)
	assert tracker.drift_guard.initialized
	assert tracker.last_drift_report.pass_index == 1
	assert tracker.last_drift_report.edit_delta > 0.0
	assert !tracker.last_drift_report.is_noop
	assert tracker.clamped_strength >= tracker.drift_guard.cfg.quantiles.strength_min
	assert tracker.clamped_strength <= tracker.drift_guard.cfg.quantiles.strength_max
}

// ============================================================================
// 3. Exact Ternary {-1, 0, +1} <2, 2, 2> / <2, 3, 3> Bilinear Oracle Tests
// ============================================================================

fn test_bilinear_2x_exact_i32_exhaustive_basis_and_cfg_oracle() {
	// Exhaustive algebraic proof on all 4 * 4 = 16 basis pairs for <2, 2, 2>.
	for ia := 0; ia < 4; ia++ {
		mut a := []i32{len: 4}
		a[ia] = 1
		for ib := 0; ib < 4; ib++ {
			mut b := []i32{len: 4}
			b[ib] = 1
			got := guidance.bilinear_2x_exact_i32(a, b, 2, 2) or { panic(err) }
			ref := oracle_matmul_i64(a, b, 2, 2, 2)
			for k := 0; k < 4; k++ {
				assert i64(got[k]) == ref[k], '<2,2,2> basis (${ia},${ib}) idx ${k}: got=${got[k]} ref=${ref[k]}'
			}
		}
	}

	// Exhaustive algebraic proof on all 6 * 9 = 54 basis pairs for <2, 3, 3>.
	for ia := 0; ia < 6; ia++ {
		mut a := []i32{len: 6}
		a[ia] = 1
		for ib := 0; ib < 9; ib++ {
			mut b := []i32{len: 9}
			b[ib] = 1
			got := guidance.bilinear_2x_exact_i32(a, b, 3, 3) or { panic(err) }
			ref := oracle_matmul_i64(a, b, 2, 3, 3)
			for k := 0; k < 6; k++ {
				assert i64(got[k]) == ref[k], '<2,3,3> basis (${ia},${ib}) idx ${k}: got=${got[k]} ref=${ref[k]}'
			}
		}
	}

	// Signed B=2 (cond + uncond) CFG verification matrices: exact bit-for-bit parity
	// against both i64 and f64 naive matmul oracles with zero rounding drift.
	a22 := [i32(137), -29, -84, 51]
	b22 := [i32(-17), 43, 61, -23]
	got22 := guidance.bilinear_2x_exact_i32(a22, b22, 2, 2) or { panic(err) }
	ref22 := oracle_matmul_i64(a22, b22, 2, 2, 2)
	for k := 0; k < 4; k++ {
		assert i64(got22[k]) == ref22[k]
		assert f64(got22[k]) == f64(ref22[k])
	}

	a23 := [i32(1250), -430, 77, -910, 305, -612]
	b33 := [i32(19), -41, 7, 13, 29, -53, -37, 11, 47]
	got23 := guidance.bilinear_2x_exact_i32(a23, b33, 3, 3) or { panic(err) }
	ref23 := oracle_matmul_i64(a23, b33, 2, 3, 3)
	for k := 0; k < 6; k++ {
		assert i64(got23[k]) == ref23[k]
		assert f64(got23[k]) == f64(ref23[k])
	}

	// Fail-closed guards: unsupported shape, length mismatch, and i32 overflow.
	if _ := guidance.bilinear_2x_exact_i32(a22, b22, 2, 3) {
		assert false, 'unsupported shape <2,2,3> must fail'
	}
	if _ := guidance.bilinear_2x_exact_i32([i32(1), 2], b22, 2, 2) {
		assert false, 'length mismatch must fail'
	}
	if _ := guidance.bilinear_2x_exact_i32([i32(100000), 0, 0, 0], [i32(100000), 0, 0, 0], 2, 2) {
		assert false, 'i32 overflow must fail closed'
	}
}
