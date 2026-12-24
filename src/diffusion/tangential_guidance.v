// Tangential CFG/NAG guidance projection, visual edit drift guard with empirical
// 2%-98% quantile parameter clamping (arXiv:2610.06805), and exact ternary
// {-1, 0, +1} <2, 2, 2> / <2, 3, 3> integer bilinear matrix multiplication
// (Hopcroft & Kerr 1971) for zero-rounding-drift B=2 (cond + uncond) verification.
module diffusion

import math

// TangentialGuidanceConfig configures zero-weight-copy tangential CFG/NAG
// projection on (cond, uncond) prediction slices.
//   - guidance_scale: guidance weight w (w == 1.0 returns cond when cap_ratio == 0).
//   - parallel_scale: multiplier on the component of d = cond - uncond parallel to cond
//     (0.0 gives pure tangential/orthogonal guidance; 1.0 with perp_scale == 1.0
//     recovers standard CFG uncond + w * (cond - uncond)).
//   - perp_scale: multiplier on the component d_perp orthogonal to cond.
//   - cap_ratio: optional soft magnitude cap enforcing ||y||_2 <= cap_ratio * ||cond||_2
//     when cap_ratio > 0.0 and ||cond||_2 > norm_eps (0.0 disables capping).
//   - norm_eps: positive numerical guard for near-zero ||cond||_2.
pub struct TangentialGuidanceConfig {
pub:
	guidance_scale f32 = 1.0
	parallel_scale f32
	perp_scale     f32 = 1.0
	cap_ratio      f32
	norm_eps       f32 = 1e-8
}

fn validate_tangential_guidance_cfg(cfg TangentialGuidanceConfig) ! {
	if !is_finite_f32(cfg.guidance_scale) {
		return error('tangential_guidance: guidance_scale must be finite')
	}
	if !is_finite_f32(cfg.parallel_scale) {
		return error('tangential_guidance: parallel_scale must be finite')
	}
	if !is_finite_f32(cfg.perp_scale) {
		return error('tangential_guidance: perp_scale must be finite')
	}
	if !is_finite_f32(cfg.cap_ratio) || cfg.cap_ratio < 0.0 {
		return error('tangential_guidance: cap_ratio must be finite and >= 0.0')
	}
	if !is_finite_f32(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('tangential_guidance: norm_eps must be finite and > 0.0')
	}
}

// apply_tangential_guidance_f32 decomposes d = cond - uncond into parallel
// (d_par along cond) and orthogonal (d_perp perpendicular to cond) components
// without copying or mutating model weights, scales them by parallel_scale and
// perp_scale, and optionally enforces ||y||_2 <= cap_ratio * ||cond||_2.
pub fn apply_tangential_guidance_f32(cond []f32, uncond []f32, cfg TangentialGuidanceConfig) ![]f32 {
	if cond.len == 0 || uncond.len == 0 {
		return error('tangential_guidance: cond and uncond must be non-empty')
	}
	if cond.len != uncond.len {
		return error('tangential_guidance: length mismatch cond=${cond.len} uncond=${uncond.len}')
	}
	validate_tangential_guidance_cfg(cfg)!

	n := cond.len
	mut cond_norm_sq := 0.0
	mut dot_dc := 0.0
	for i := 0; i < n; i++ {
		c := cond[i]
		u := uncond[i]
		if !is_finite_f32(c) || !is_finite_f32(u) {
			return error('tangential_guidance: non-finite input at index ${i}')
		}
		cf := f64(c)
		uf := f64(u)
		cond_norm_sq += cf * cf
		dot_dc += (cf - uf) * cf
	}
	if !is_finite_f64(cond_norm_sq) || !is_finite_f64(dot_dc) {
		return error('tangential_guidance: non-finite inner product')
	}

	cond_norm := math.sqrt(cond_norm_sq)
	proj_coeff := if cond_norm > f64(cfg.norm_eps) {
		dot_dc / cond_norm_sq
	} else {
		0.0
	}
	if !is_finite_f64(proj_coeff) {
		return error('tangential_guidance: non-finite projection coefficient')
	}

	w_delta := f64(cfg.guidance_scale) - 1.0
	par_s := f64(cfg.parallel_scale)
	perp_s := f64(cfg.perp_scale)

	mut y64 := []f64{len: n}
	mut y_norm_sq := 0.0
	for i := 0; i < n; i++ {
		cf := f64(cond[i])
		d := cf - f64(uncond[i])
		d_par := proj_coeff * cf
		d_perp := d - d_par
		yi := cf + w_delta * (par_s * d_par + perp_s * d_perp)
		if !is_finite_f64(yi) {
			return error('tangential_guidance: non-finite guided value at index ${i}')
		}
		y64[i] = yi
		y_norm_sq += yi * yi
	}
	if !is_finite_f64(y_norm_sq) {
		return error('tangential_guidance: non-finite output norm')
	}

	mut rescale := 1.0
	if cfg.cap_ratio > 0.0 && cond_norm > f64(cfg.norm_eps) {
		max_norm := f64(cfg.cap_ratio) * cond_norm
		y_norm := math.sqrt(y_norm_sq)
		if y_norm > max_norm {
			rescale = max_norm / y_norm
		}
	}

	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		v := f32(y64[i] * rescale)
		if !is_finite_f32(v) {
			return error('tangential_guidance: non-finite f32 output at index ${i}')
		}
		out[i] = v
	}
	return out
}

// ============================================================================
// Visual Goal Anchoring, Copy-Identity Drift Baseline & 2%-98% Quantile Clamp
// (arXiv:2610.06805)
// ============================================================================

// VisualEditQuantileBounds stores empirical 2%-98% quantile bounds for continuous
// edit parameters (strength, cfg_scale, signed adjust delta).
pub struct VisualEditQuantileBounds {
pub:
	strength_min f32 = 0.08
	strength_max f32 = 0.96
	cfg_min      f32 = 1.5
	cfg_max      f32 = 12.0
	adjust_min   f32 = -0.85
	adjust_max   f32 = 0.85
}

// VisualEditDriftConfig configures copy-identity no-op detection, goal-alignment
// drift thresholds, and empirical quantile parameter clamping.
pub struct VisualEditDriftConfig {
pub:
	noop_delta_eps f64 = 1e-4
	max_goal_drift f64 = 0.35
	quantiles      VisualEditQuantileBounds
}

// VisualEditDriftReport summarizes a single edit pass relative to the source
// copy-identity baseline and original visual goal anchor.
pub struct VisualEditDriftReport {
pub:
	edit_delta        f64
	identity_baseline f64
	is_noop           bool
	goal_alignment    f64
	goal_drift        f64
	drift_exceeded    bool
	pass_index        int
}

// VisualEditDriftGuard tracks multi-pass visual edit drift against an immutable
// source copy-identity baseline and goal anchor embedding/descriptor.
pub struct VisualEditDriftGuard {
pub:
	cfg                    VisualEditDriftConfig
	source_anchor          []f64
	goal_anchor            []f64
	identity_baseline      f64
	initial_goal_alignment f64
pub mut:
	best_goal_alignment f64
	pass_count          int
	noop_count          int
	initialized         bool
}

fn validate_quantile_bounds(q VisualEditQuantileBounds) ! {
	if !is_finite_f32(q.strength_min) || !is_finite_f32(q.strength_max)
		|| q.strength_min > q.strength_max || q.strength_min <= 0.0 || q.strength_max > 1.0 {
		return error('visual_edit_drift: invalid strength quantile bounds [${q.strength_min}, ${q.strength_max}]')
	}
	if !is_finite_f32(q.cfg_min) || !is_finite_f32(q.cfg_max) || q.cfg_min > q.cfg_max
		|| q.cfg_min < 0.0 {
		return error('visual_edit_drift: invalid cfg quantile bounds [${q.cfg_min}, ${q.cfg_max}]')
	}
	if !is_finite_f32(q.adjust_min) || !is_finite_f32(q.adjust_max)
		|| q.adjust_min > q.adjust_max || q.adjust_min < -1.0 || q.adjust_max > 1.0 {
		return error('visual_edit_drift: invalid adjust quantile bounds [${q.adjust_min}, ${q.adjust_max}]')
	}
}

fn validate_drift_config(cfg VisualEditDriftConfig) ! {
	if !is_finite_f64(cfg.noop_delta_eps) || cfg.noop_delta_eps < 0.0 {
		return error('visual_edit_drift: noop_delta_eps must be finite and >= 0.0')
	}
	if !is_finite_f64(cfg.max_goal_drift) || cfg.max_goal_drift < 0.0 || cfg.max_goal_drift > 2.0 {
		return error('visual_edit_drift: max_goal_drift must be finite in [0.0, 2.0]')
	}
	validate_quantile_bounds(cfg.quantiles)!
}

fn l2_norm_f64(v []f64) !f64 {
	mut acc := 0.0
	for x in v {
		acc += x * x
	}
	if !is_finite_f64(acc) {
		return error('visual_edit_drift: non-finite L2 norm')
	}
	return math.sqrt(acc)
}

fn cosine_similarity_f64(a []f64, b []f64) !f64 {
	mut dot := 0.0
	mut na2 := 0.0
	mut nb2 := 0.0
	for i := 0; i < a.len; i++ {
		dot += a[i] * b[i]
		na2 += a[i] * a[i]
		nb2 += b[i] * b[i]
	}
	if !is_finite_f64(dot) || !is_finite_f64(na2) || !is_finite_f64(nb2) {
		return error('visual_edit_drift: non-finite cosine similarity')
	}
	denom := math.sqrt(na2) * math.sqrt(nb2)
	if denom <= 1e-12 {
		return 0.0
	}
	cos := dot / denom
	return math.max(-1.0, math.min(1.0, cos))
}

fn empirical_2_98_pair_f32(samples []f64, label string) !(f32, f32) {
	check_finite_slice_f64(samples, label)!
	mut sorted := samples.clone()
	sorted.sort()
	q02 := f32(quantile_sorted_f64(sorted, 0.02))
	q98 := f32(quantile_sorted_f64(sorted, 0.98))
	return q02, q98
}

// fit_visual_edit_quantile_bounds computes empirical 2%-98% quantile bounds
// (arXiv:2610.06805) from observed strength, CFG scale, and signed adjust delta
// sample distributions, failing closed on empty, non-finite, or out-of-domain inputs.
pub fn fit_visual_edit_quantile_bounds(strength_samples []f64, cfg_samples []f64, adjust_samples []f64) !VisualEditQuantileBounds {
	s_lo, s_hi := empirical_2_98_pair_f32(strength_samples, 'fit_quantiles.strength')!
	c_lo, c_hi := empirical_2_98_pair_f32(cfg_samples, 'fit_quantiles.cfg')!
	a_lo, a_hi := empirical_2_98_pair_f32(adjust_samples, 'fit_quantiles.adjust')!
	bounds := VisualEditQuantileBounds{
		strength_min: s_lo
		strength_max: s_hi
		cfg_min:      c_lo
		cfg_max:      c_hi
		adjust_min:   a_lo
		adjust_max:   a_hi
	}
	validate_quantile_bounds(bounds)!
	return bounds
}

// new_visual_edit_drift_guard initializes a VisualEditDriftGuard anchored to the
// original source descriptor (copy-identity baseline) and visual goal descriptor.
pub fn new_visual_edit_drift_guard(source_anchor []f64, goal_anchor []f64, cfg VisualEditDriftConfig) !VisualEditDriftGuard {
	check_pair_finite_f64(source_anchor, goal_anchor, 'visual_edit_drift.anchors')!
	validate_drift_config(cfg)!
	base_norm := l2_norm_f64(source_anchor)!
	init_align := cosine_similarity_f64(source_anchor, goal_anchor)!
	return VisualEditDriftGuard{
		cfg:                    cfg
		source_anchor:          source_anchor.clone()
		goal_anchor:            goal_anchor.clone()
		identity_baseline:      base_norm
		initial_goal_alignment: init_align
		best_goal_alignment:    init_align
		pass_count:             0
		noop_count:             0
		initialized:            true
	}
}

// evaluate_pass measures edit_delta against the copy-identity baseline (flagging
// degenerate no-op passes when edit_delta <= noop_delta_eps) and computes cosine
// goal alignment and drift (1.0 - goal_alignment) against the original goal anchor.
pub fn (mut g VisualEditDriftGuard) evaluate_pass(current_descriptor []f64) !VisualEditDriftReport {
	if !g.initialized {
		return error('visual_edit_drift: guard is not initialized')
	}
	check_finite_slice_f64(current_descriptor, 'visual_edit_drift.current')!
	if current_descriptor.len != g.source_anchor.len {
		return error('visual_edit_drift: descriptor length mismatch expected=${g.source_anchor.len} got=${current_descriptor.len}')
	}
	mut diff_sq := 0.0
	for i := 0; i < current_descriptor.len; i++ {
		d := current_descriptor[i] - g.source_anchor[i]
		diff_sq += d * d
	}
	if !is_finite_f64(diff_sq) {
		return error('visual_edit_drift: non-finite edit delta')
	}
	denom := if g.identity_baseline > 1e-8 { g.identity_baseline } else { 1.0 }
	edit_delta := math.sqrt(diff_sq) / denom
	is_noop := edit_delta <= g.cfg.noop_delta_eps

	goal_align := cosine_similarity_f64(current_descriptor, g.goal_anchor)!
	goal_drift := math.max(0.0, 1.0 - goal_align)
	drift_exceeded := goal_drift > g.cfg.max_goal_drift

	g.pass_count++
	if is_noop {
		g.noop_count++
	}
	if goal_align > g.best_goal_alignment {
		g.best_goal_alignment = goal_align
	}
	return VisualEditDriftReport{
		edit_delta:        edit_delta
		identity_baseline: g.identity_baseline
		is_noop:           is_noop
		goal_alignment:    goal_align
		goal_drift:        goal_drift
		drift_exceeded:    drift_exceeded
		pass_index:        g.pass_count
	}
}

@[inline]
fn clamp_f32_range(v f32, lo f32, hi f32) f32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// clamp_edit_params clamps continuous edit parameters (strength, cfg_scale,
// signed adjust delta) to the guard's empirical 2%-98% quantile bounds.
pub fn (g &VisualEditDriftGuard) clamp_edit_params(strength f32, cfg_scale f32, adjust_delta f32) !(f32, f32, f32) {
	if !is_finite_f32(strength) || !is_finite_f32(cfg_scale) || !is_finite_f32(adjust_delta) {
		return error('visual_edit_drift: edit parameters must be finite')
	}
	validate_quantile_bounds(g.cfg.quantiles)!
	q := g.cfg.quantiles
	return clamp_f32_range(strength, q.strength_min, q.strength_max), clamp_f32_range(cfg_scale,
		q.cfg_min, q.cfg_max), clamp_f32_range(adjust_delta, q.adjust_min, q.adjust_max)
}

// ============================================================================
// Exact Ternary {-1, 0, +1} <2, 2, 2> and <2, 3, 3> Integer Bilinear Matmul
// (Hopcroft & Kerr 1971) — Zero-Rounding-Drift B=2 CFG Verification Oracle
// ============================================================================

fn checked_i64_to_i32(v i64, idx int) !i32 {
	if v < -2147483648 || v > 2147483647 {
		return error('bilinear_2x_exact_i32: i32 overflow at output index ${idx}: ${v}')
	}
	return i32(v)
}

// bilinear_2x_exact_i32 computes exact C = A * B for row-major batch-2 (cond +
// uncond) matrices A (2 x m) and B (m x n) using strictly ternary {-1, 0, +1}
// bilinear decompositions (Hopcroft & Kerr 1971):
//   - <2, 2, 2>: 7 integer multiplications
//   - <2, 3, 3>: 16 integer multiplications (dual Winograd-Hopcroft-Kerr, < 18 naive)
// Accumulates in i64 and fails closed on unsupported shapes, length mismatch, or
// i32 output overflow.
pub fn bilinear_2x_exact_i32(a []i32, b []i32, m int, n int) ![]i32 {
	if !((m == 2 && n == 2) || (m == 3 && n == 3)) {
		return error('bilinear_2x_exact_i32: unsupported shape <2, ${m}, ${n}>; supported: <2,2,2> and <2,3,3>')
	}
	if a.len != 2 * m || b.len != m * n {
		return error('bilinear_2x_exact_i32: length mismatch a=${a.len} (expected ${2 * m}) b=${b.len} (expected ${m * n})')
	}
	if m == 2 && n == 2 {
		a00 := i64(a[0])
		a01 := i64(a[1])
		a10 := i64(a[2])
		a11 := i64(a[3])
		b00 := i64(b[0])
		b01 := i64(b[1])
		b10 := i64(b[2])
		b11 := i64(b[3])

		// 7 strictly ternary {-1, 0, +1} bilinear products (<2, 2, 2>).
		m1 := (a00 + a11) * (b00 + b11)
		m2 := (a10 + a11) * b00
		m3 := a00 * (b01 - b11)
		m4 := a11 * (b10 - b00)
		m5 := (a00 + a01) * b11
		m6 := (a10 - a00) * (b00 + b01)
		m7 := (a01 - a11) * (b10 + b11)

		c00 := checked_i64_to_i32(m1 + m4 - m5 + m7, 0)!
		c01 := checked_i64_to_i32(m3 + m5, 1)!
		c10 := checked_i64_to_i32(m2 + m4, 2)!
		c11 := checked_i64_to_i32(m1 - m2 + m3 + m6, 3)!
		return [c00, c01, c10, c11]
	}

	// <2, 3, 3>: 16 strictly ternary {-1, 0, +1} bilinear products (beats 18 naive).
	a00 := i64(a[0])
	a01 := i64(a[1])
	a02 := i64(a[2])
	a10 := i64(a[3])
	a11 := i64(a[4])
	a12 := i64(a[5])

	b00 := i64(b[0])
	b01 := i64(b[1])
	b02 := i64(b[2])
	b10 := i64(b[3])
	b11 := i64(b[4])
	b12 := i64(b[5])
	b20 := i64(b[6])
	b21 := i64(b[7])
	b22 := i64(b[8])

	p1 := a00 * (b00 + b10 + b01 + b11 + b20 + b02 + b22)
	p2 := a10 * b00
	p3 := (a01 - a00) * (b10 + b11)
	p4 := (a11 - a01 + a00) * (b10 + b01 + b11)
	p5 := (a11 - a01) * (b01 + b11)
	p6 := a11 * b10
	p7 := (a11 - a01 + a00 - a10) * (-b01)
	p8 := (a02 - a00) * (b20 + b22)
	p9 := (a12 - a02 + a00) * (b20 + b02 + b22)
	p10 := (a12 - a02) * (b02 + b22)
	p11 := a12 * b20
	p12 := (a12 - a02 + a00 - a10) * (-b02)
	p13 := a02 * b21
	p14 := a12 * b21
	p15 := a01 * b12
	p16 := a11 * b12

	c00 := checked_i64_to_i32(p1 - p4 + p5 + p6 - p9 + p10 + p11, 0)!
	c01 := checked_i64_to_i32(p3 + p4 - p5 - p6 + p13, 1)!
	c02 := checked_i64_to_i32(p8 + p9 - p10 - p11 + p15, 2)!
	c10 := checked_i64_to_i32(p2 + p6 + p11, 3)!
	c11 := checked_i64_to_i32(p3 + p4 - p6 + p7 + p14, 4)!
	c12 := checked_i64_to_i32(p8 + p9 - p11 + p12 + p16, 5)!
	return [c00, c01, c02, c10, c11, c12]
}
