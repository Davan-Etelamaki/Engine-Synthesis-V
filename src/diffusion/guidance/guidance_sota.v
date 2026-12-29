// Reference FP64 implementations of three training-free diffusion guidance and caching algorithms:
//   1. Zero-init optimal-scale CFG (https://arxiv.org/abs/2503.18886)
//   2. Momentum projected guidance, Algorithm 1 (https://arxiv.org/abs/2410.02416)
//   3. Timestep-modulated residual caching (https://arxiv.org/abs/2411.19108)
//
// All entrypoints fail closed (default-DENY) on shape mismatches, empty slices,
// invalid hyperparameters, non-finite inputs/outputs, or out-of-order cache transitions.
module guidance

import math
import diffusion.core

// ScaledGuidanceConfig configures zero-init optimal-scale CFG
// (https://arxiv.org/abs/2503.18886).
pub struct ScaledGuidanceConfig {
pub:
	guidance_scale  f64 = 1.0
	zero_init_steps int
	norm_eps        f64 = 1e-8
}

// ProjectedGuidanceConfig configures momentum projected guidance, Algorithm 1
// (https://arxiv.org/abs/2410.02416).
//   - parallel_weight corresponds to eta in Algorithm 1 (1.0 preserves full parallel term;
//     0.0 retains only the component orthogonal to cond).
//   - momentum_beta corresponds to momentum in Algorithm 1 (0.0 disables accumulation;
//     negative values apply reverse momentum).
//   - norm_threshold corresponds to the L2 norm cap on the (momentum-adjusted) diff vector
//     before projection (0.0 disables norm rescaling).
pub struct ProjectedGuidanceConfig {
pub:
	guidance_scale  f64 = 1.0
	parallel_weight f64 = 1.0
	momentum_beta   f64
	norm_threshold  f64
	norm_eps        f64 = 1e-8
}

// ProjectedGuidanceState tracks the running momentum buffer across denoising steps.
pub struct ProjectedGuidanceState {
pub mut:
	running_avg []f64
	initialized bool
}

// reset clears the running momentum buffer for a new generation trajectory.
pub fn (mut s ProjectedGuidanceState) reset() {
	s.running_avg = []f64{}
	s.initialized = false
}

// ResidualCacheConfig configures timestep-modulated residual caching
// (https://arxiv.org/abs/2411.19108).
// poly_coeffs holds polynomial coefficients in descending degree order [c_n, ..., c_1, c_0].
pub struct ResidualCacheConfig {
pub:
	rel_l1_thresh     f64
	poly_coeffs       []f64
	total_steps       int
	force_first_steps int  = 1
	force_last_step   bool = true
	norm_eps          f64  = 1e-8
}

// ResidualCacheState holds the stateful cache tracker for a single denoising run.
pub struct ResidualCacheState {
pub mut:
	prev_input        []f64
	cached_residual   []f64
	has_prev          bool
	has_residual      bool
	awaiting_residual bool
	accumulated_dist  f64
	last_step_index   int = -1
	recompute_count   int
	reuse_count       int
}

// reset clears all cached tensors, accumulators, and step counters.
pub fn (mut s ResidualCacheState) reset() {
	s.prev_input = []f64{}
	s.cached_residual = []f64{}
	s.has_prev = false
	s.has_residual = false
	s.awaiting_residual = false
	s.accumulated_dist = 0.0
	s.last_step_index = -1
	s.recompute_count = 0
	s.reuse_count = 0
}

@[inline]
pub fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn check_finite_slice_f64(vals []f64, label string) ! {
	if vals.len == 0 {
		return error('${label}: slice must be non-empty')
	}
	for i, v in vals {
		if !is_finite_f64(v) {
			return error('${label}: non-finite value at index ${i}')
		}
	}
}

fn check_pair_finite_f64(cond []f64, uncond []f64, label string) ! {
	if cond.len == 0 || uncond.len == 0 {
		return error('${label}: cond and uncond must be non-empty')
	}
	if cond.len != uncond.len {
		return error('${label}: length mismatch cond=${cond.len} uncond=${uncond.len}')
	}
	check_finite_slice_f64(cond, '${label}.cond')!
	check_finite_slice_f64(uncond, '${label}.uncond')!
}

fn validate_scaled_guidance_cfg(cfg ScaledGuidanceConfig) ! {
	if !is_finite_f64(cfg.guidance_scale) {
		return error('scaled_guidance: guidance_scale must be finite')
	}
	if cfg.zero_init_steps < 0 {
		return error('scaled_guidance: zero_init_steps must be >= 0, got ${cfg.zero_init_steps}')
	}
	if !is_finite_f64(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('scaled_guidance: norm_eps must be finite and > 0')
	}
}

fn validate_projected_guidance_cfg(cfg ProjectedGuidanceConfig) ! {
	if !is_finite_f64(cfg.guidance_scale) {
		return error('projected_guidance: guidance_scale must be finite')
	}
	if !is_finite_f64(cfg.parallel_weight) {
		return error('projected_guidance: parallel_weight must be finite')
	}
	if !is_finite_f64(cfg.momentum_beta) {
		return error('projected_guidance: momentum_beta must be finite')
	}
	if !is_finite_f64(cfg.norm_threshold) || cfg.norm_threshold < 0.0 {
		return error('projected_guidance: norm_threshold must be finite and >= 0')
	}
	if !is_finite_f64(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('projected_guidance: norm_eps must be finite and > 0')
	}
}

fn validate_residual_cache_cfg(cfg ResidualCacheConfig) ! {
	if !is_finite_f64(cfg.rel_l1_thresh) || cfg.rel_l1_thresh < 0.0 {
		return error('residual_cache: rel_l1_thresh must be finite and >= 0')
	}
	if !is_finite_f64(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('residual_cache: norm_eps must be finite and > 0')
	}
	if cfg.total_steps <= 0 {
		return error('residual_cache: total_steps must be > 0, got ${cfg.total_steps}')
	}
	if cfg.force_first_steps < 1 {
		return error('residual_cache: force_first_steps must be >= 1, got ${cfg.force_first_steps}')
	}
	check_finite_slice_f64(cfg.poly_coeffs, 'residual_cache.poly_coeffs')!
}

// ============================================================================
// 1. Zero-Init Optimal-Scale CFG (https://arxiv.org/abs/2503.18886)
// ============================================================================

// optimal_projection_scale_f64 computes the least-squares scalar projection:
//   s* = <cond, uncond> / (||uncond||_2^2 + norm_eps)
// Returns 0.0 when ||uncond||_2^2 == 0.0.
pub fn optimal_projection_scale_f64(cond []f64, uncond []f64, norm_eps f64) !f64 {
	check_pair_finite_f64(cond, uncond, 'optimal_projection_scale')!
	if !is_finite_f64(norm_eps) || norm_eps <= 0.0 {
		return error('optimal_projection_scale: norm_eps must be finite and > 0')
	}
	mut dot := 0.0
	mut norm_sq := 0.0
	for i := 0; i < cond.len; i++ {
		dot += cond[i] * uncond[i]
		norm_sq += uncond[i] * uncond[i]
	}
	if !is_finite_f64(dot) || !is_finite_f64(norm_sq) {
		return error('optimal_projection_scale: non-finite inner product')
	}
	if norm_sq == 0.0 {
		return 0.0
	}
	denom := norm_sq + norm_eps
	s_star := dot / denom
	if !is_finite_f64(s_star) {
		return error('optimal_projection_scale: non-finite scale factor')
	}
	return s_star
}

// apply_scaled_guidance_f64 computes zero-init optimal-scale CFG
// (https://arxiv.org/abs/2503.18886):
//   - If step_index < cfg.zero_init_steps: returns a zero vector.
//   - Else: s* = <cond, uncond> / (||uncond||_2^2 + norm_eps),
//           v_guided = (1 - w) * s* * uncond + w * cond
//                    = s* * uncond + w * (cond - s* * uncond).
pub fn apply_scaled_guidance_f64(cond []f64, uncond []f64, step_index int, cfg ScaledGuidanceConfig) ![]f64 {
	check_pair_finite_f64(cond, uncond, 'apply_scaled_guidance')!
	validate_scaled_guidance_cfg(cfg)!
	if step_index < 0 {
		return error('apply_scaled_guidance: step_index must be >= 0, got ${step_index}')
	}
	if step_index < cfg.zero_init_steps {
		return []f64{len: cond.len}
	}
	s_star := optimal_projection_scale_f64(cond, uncond, cfg.norm_eps)!
	w := cfg.guidance_scale
	mut out := []f64{len: cond.len}
	for i := 0; i < cond.len; i++ {
		scaled_u := s_star * uncond[i]
		v := scaled_u + w * (cond[i] - scaled_u)
		if !is_finite_f64(v) {
			return error('apply_scaled_guidance: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

// ============================================================================
// 2. Momentum Projected Guidance, Algorithm 1 (https://arxiv.org/abs/2410.02416)
// ============================================================================

// apply_projected_guidance_f64 executes Algorithm 1 of https://arxiv.org/abs/2410.02416:
//   1. diff = cond - uncond
//   2. If momentum_beta != 0:
//        running_avg = diff + momentum_beta * running_avg  (initialized to diff on first call)
//        diff = running_avg
//   3. If norm_threshold > 0:
//        diff *= min(1.0, norm_threshold / ||diff||_2)
//   4. Decompose diff along unit cond:
//        d_par  = <diff, u> * u,  u = cond / ||cond||_2  (0 if ||cond||_2 <= norm_eps)
//        d_orth = diff - d_par
//   5. Return cond + (guidance_scale - 1.0) * (d_orth + parallel_weight * d_par).
pub fn apply_projected_guidance_f64(mut state ProjectedGuidanceState, cond []f64, uncond []f64, cfg ProjectedGuidanceConfig) ![]f64 {
	check_pair_finite_f64(cond, uncond, 'apply_projected_guidance')!
	validate_projected_guidance_cfg(cfg)!
	n := cond.len
	if state.initialized && state.running_avg.len != n {
		return error('apply_projected_guidance: momentum buffer length mismatch state=${state.running_avg.len} input=${n}')
	}

	// Step 1: diff = cond - uncond
	mut diff := []f64{len: n}
	for i := 0; i < n; i++ {
		d := cond[i] - uncond[i]
		if !is_finite_f64(d) {
			return error('apply_projected_guidance: non-finite diff at index ${i}')
		}
		diff[i] = d
	}

	// Step 2: Momentum buffer update matching Algorithm 1 (running_average = diff + momentum * prev).
	if cfg.momentum_beta != 0.0 {
		if !state.initialized {
			state.running_avg = diff.clone()
			state.initialized = true
		} else {
			mut next_avg := []f64{len: n}
			for i := 0; i < n; i++ {
				m := diff[i] + cfg.momentum_beta * state.running_avg[i]
				if !is_finite_f64(m) {
					return error('apply_projected_guidance: non-finite momentum value at index ${i}')
				}
				next_avg[i] = m
			}
			state.running_avg = next_avg
			diff = state.running_avg.clone()
		}
	}

	// Step 3: Optional L2 norm rescaling on diff before orthogonal/parallel projection.
	if cfg.norm_threshold > 0.0 {
		mut diff_norm_sq := 0.0
		for v in diff {
			diff_norm_sq += v * v
		}
		if !is_finite_f64(diff_norm_sq) {
			return error('apply_projected_guidance: non-finite diff squared norm')
		}
		diff_norm := math.sqrt(diff_norm_sq)
		if diff_norm > cfg.norm_threshold && diff_norm > 0.0 {
			scale := cfg.norm_threshold / diff_norm
			for i := 0; i < n; i++ {
				diff[i] *= scale
			}
		}
	}

	// Step 4: Project diff onto unit direction of cond.
	mut cond_norm_sq := 0.0
	for v in cond {
		cond_norm_sq += v * v
	}
	if !is_finite_f64(cond_norm_sq) {
		return error('apply_projected_guidance: non-finite cond squared norm')
	}
	cond_norm := math.sqrt(cond_norm_sq)
	mut proj_coeff := 0.0
	if cond_norm > cfg.norm_eps {
		mut dot := 0.0
		for i := 0; i < n; i++ {
			dot += diff[i] * cond[i]
		}
		if !is_finite_f64(dot) {
			return error('apply_projected_guidance: non-finite projection dot product')
		}
		// (diff . (cond / ||cond||)) / ||cond|| == (diff . cond) / ||cond||^2
		proj_coeff = dot / cond_norm_sq
		if !is_finite_f64(proj_coeff) {
			return error('apply_projected_guidance: non-finite projection coefficient')
		}
	}

	// Step 5: Recombine d_orth + eta * d_par and apply guidance weight (w - 1).
	scale_w := cfg.guidance_scale - 1.0
	mut out := []f64{len: n}
	for i := 0; i < n; i++ {
		d_par_i := proj_coeff * cond[i]
		d_orth_i := diff[i] - d_par_i
		update_i := d_orth_i + cfg.parallel_weight * d_par_i
		if !is_finite_f64(update_i) {
			return error('apply_projected_guidance: non-finite update at index ${i}')
		}
		v := cond[i] + scale_w * update_i
		if !is_finite_f64(v) {
			return error('apply_projected_guidance: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

// apply_projected_guidance_f32 dispatches zero-weight-copy tangential CFG/NAG
// projection directly on FP32 slices when momentum and norm clipping are inactive,
// otherwise executes stateful FP64 momentum projected guidance.
pub fn apply_projected_guidance_f32(mut state ProjectedGuidanceState, cond []f32, uncond []f32, cfg ProjectedGuidanceConfig, cap_ratio f32) ![]f32 {
	if cfg.momentum_beta == 0.0 && cfg.norm_threshold == 0.0 {
		return apply_tangential_guidance_f32(cond, uncond, TangentialGuidanceConfig{
			guidance_scale: f32(cfg.guidance_scale)
			parallel_scale: f32(cfg.parallel_weight)
			perp_scale:     f32(1.0)
			cap_ratio:      cap_ratio
			norm_eps:       f32(cfg.norm_eps)
		})
	}
	c64 := core.f32_slice_to_f64(cond)
	u64_arr := core.f32_slice_to_f64(uncond)
	out64 := apply_projected_guidance_f64(mut state, c64, u64_arr, cfg)!
	mut out := []f32{len: out64.len}
	for i, v in out64 {
		out[i] = f32(v)
	}
	return out
}

// ============================================================================
// 3. Timestep-Modulated Residual Caching (https://arxiv.org/abs/2411.19108)
// ============================================================================

// poly_rescale_f64 evaluates the polynomial p(x) = c_n*x^n + ... + c_1*x + c_0 via Horner's rule.
// coeffs must be non-empty, finite, and ordered from highest degree to constant term.
pub fn poly_rescale_f64(x f64, coeffs []f64) !f64 {
	if !is_finite_f64(x) {
		return error('poly_rescale: input x must be finite')
	}
	check_finite_slice_f64(coeffs, 'poly_rescale.coeffs')!
	mut acc := coeffs[0]
	for i := 1; i < coeffs.len; i++ {
		acc = acc * x + coeffs[i]
		if !is_finite_f64(acc) {
			return error('poly_rescale: non-finite evaluation at coefficient index ${i}')
		}
	}
	return acc
}

// needs_force_recompute reports whether step_index must skip relative-L1 caching
// (first/last step guards, cold cache, or pending store).
pub fn (s &ResidualCacheState) needs_force_recompute(step_index int, cfg ResidualCacheConfig) bool {
	return step_index < cfg.force_first_steps
		|| (cfg.force_last_step && step_index == cfg.total_steps - 1)
		|| !s.has_prev || !s.has_residual || s.awaiting_residual
}

// step_rel_l1 advances the residual cache state machine from a precomputed relative L1
// distance (CPU or GPU) and returns true when a full transformer forward pass must execute.
// When it returns true, the caller must invoke mark_residual_stored before reusing the cache.
pub fn (mut s ResidualCacheState) step_rel_l1(step_index int, rel_l1 f64, zero_to_nonzero bool, cfg ResidualCacheConfig) !bool {
	validate_residual_cache_cfg(cfg)!
	if step_index < 0 || step_index >= cfg.total_steps {
		return error('residual_cache: step_index=${step_index} out of bounds [0, ${cfg.total_steps})')
	}
	if s.last_step_index >= 0 && step_index <= s.last_step_index {
		return error('residual_cache: non-monotonic step_index=${step_index} after ${s.last_step_index}; call reset() between runs')
	}
	if !is_finite_f64(rel_l1) || rel_l1 < 0.0 {
		return error('residual_cache: rel_l1 must be finite and >= 0.0')
	}

	force := s.needs_force_recompute(step_index, cfg)
	mut should_calc := force
	if !force {
		if zero_to_nonzero {
			// Zero-to-nonzero anchor transition always forces recomputation.
			should_calc = true
		} else {
			rescaled := poly_rescale_f64(rel_l1, cfg.poly_coeffs)!
			// Clamp negative polynomial extrapolation at 0 so accumulation stays monotone.
			inc := if rescaled > 0.0 { rescaled } else { 0.0 }
			next_acc := s.accumulated_dist + inc
			if !is_finite_f64(next_acc) {
				return error('residual_cache: non-finite accumulated distance')
			}
			s.accumulated_dist = next_acc
			should_calc = !(s.accumulated_dist < cfg.rel_l1_thresh)
		}
	}

	s.last_step_index = step_index
	if should_calc {
		s.accumulated_dist = 0.0
		s.awaiting_residual = true
		s.recompute_count++
	} else {
		s.reuse_count++
	}
	return should_calc
}

// mark_residual_stored completes a pending recompute transition for GPU-resident caches.
pub fn (mut s ResidualCacheState) mark_residual_stored() ! {
	if !s.awaiting_residual {
		return error('residual_cache: store_residual called without pending recompute')
	}
	s.has_residual = true
	s.awaiting_residual = false
}

// ============================================================================
// 4. Percentile Guidance Clamp & Spectral Skip-Branch Balance
// ============================================================================

fn quantile_sorted_f64(sorted []f64, p f64) f64 {
	if sorted.len == 0 {
		return 0.0
	}
	if sorted.len == 1 {
		return sorted[0]
	}
	pos := p * f64(sorted.len - 1)
	lo := int(math.floor(pos))
	hi := int(math.ceil(pos))
	if lo <= 0 && hi <= 0 {
		return sorted[0]
	}
	if lo >= sorted.len - 1 {
		return sorted[sorted.len - 1]
	}
	frac := pos - f64(lo)
	return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

// apply_guidance_percentile_clamp_f64 applies percentile magnitude clamping
// and mimic-scale rescaling to CFG outputs. When clamp.enabled == false or
// clamp.percentile >= 1.0, returns standard CFG uncond + cfg_scale*(cond-uncond)
// bit-exact.
pub fn apply_guidance_percentile_clamp_f64(uncond []f64, cond []f64, cfg_scale f64, clamp core.GuidanceClampConfig) ![]f64 {
	check_pair_finite_f64(cond, uncond, 'guidance_percentile_clamp')!
	if !is_finite_f64(cfg_scale) {
		return error('guidance_percentile_clamp: cfg_scale must be finite')
	}
	n := cond.len
	mut std_cfg := []f64{len: n}
	for i := 0; i < n; i++ {
		v := uncond[i] + cfg_scale * (cond[i] - uncond[i])
		if !is_finite_f64(v) {
			return error('guidance_percentile_clamp: non-finite CFG value at index ${i}')
		}
		std_cfg[i] = v
	}
	if !clamp.enabled || clamp.percentile >= 1.0 {
		return std_cfg
	}
	if !is_finite_f64(clamp.percentile) || clamp.percentile <= 0.0 {
		return error('guidance_percentile_clamp: percentile must be finite in (0.0, 1.0], got ${clamp.percentile}')
	}
	if !is_finite_f64(clamp.mimic_scale) || clamp.mimic_scale < 0.0 {
		return error('guidance_percentile_clamp: mimic_scale must be finite and >= 0.0, got ${clamp.mimic_scale}')
	}
	mut abs_cfg := []f64{len: n}
	mut abs_mimic := []f64{len: n}
	for i := 0; i < n; i++ {
		abs_cfg[i] = math.abs(std_cfg[i])
		mv := uncond[i] + clamp.mimic_scale * (cond[i] - uncond[i])
		if !is_finite_f64(mv) {
			return error('guidance_percentile_clamp: non-finite mimic value at index ${i}')
		}
		abs_mimic[i] = math.abs(mv)
	}
	abs_cfg.sort()
	abs_mimic.sort()
	thresh := quantile_sorted_f64(abs_cfg, clamp.percentile)
	mimic_thresh := quantile_sorted_f64(abs_mimic, clamp.percentile)
	if thresh <= 0.0 {
		return []f64{len: n}
	}
	scale := if thresh > mimic_thresh { mimic_thresh / thresh } else { 1.0 }
	mut out := []f64{len: n}
	for i := 0; i < n; i++ {
		clamped := math.max(-thresh, math.min(thresh, std_cfg[i]))
		v := clamped * scale
		if !is_finite_f64(v) {
			return error('guidance_percentile_clamp: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

pub fn spectral_balance_is_unity(cfg core.SpectralBalanceConfig) bool {
	return cfg.b1 == 1.0 && cfg.b2 == 1.0 && cfg.s1 == 1.0 && cfg.s2 == 1.0
}

fn spectral_scale_backbone_nchw_f32(backbone []f32, ch int, h int, w int, b_gain f32) ![]f32 {
	if b_gain == 1.0 {
		return backbone.clone()
	}
	hw := h * w
	half_ch := ch / 2
	gain := f64(b_gain)
	mut out := backbone.clone()
	for c := 0; c < half_ch; c++ {
		off := c * hw
		for p := 0; p < hw; p++ {
			v := f32(f64(backbone[off + p]) * gain)
			if !core.is_finite_f32(v) {
				return error('spectral_balance: non-finite backbone output at ch=${c} p=${p}')
			}
			out[off + p] = v
		}
	}
	return out
}

fn spectral_balance_skip_nchw_f32(skip []f32, ch int, h int, w int, s_gain f32) ![]f32 {
	if s_gain == 1.0 {
		return skip.clone()
	}
	hw := h * w
	sg := f64(s_gain)
	mut out := []f32{len: skip.len}
	mut tmp := []f64{len: hw}
	for c := 0; c < ch; c++ {
		off := c * hw
		// Separable 3-tap smoothing kernel [0.25, 0.5, 0.25] with replicate borders.
		for y := 0; y < h; y++ {
			row := y * w
			for x := 0; x < w; x++ {
				xl := if x > 0 { x - 1 } else { 0 }
				xr := if x + 1 < w { x + 1 } else { w - 1 }
				tmp[row + x] = 0.25 * f64(skip[off + row + xl]) +
					0.5 * f64(skip[off + row + x]) + 0.25 * f64(skip[off + row + xr])
			}
		}
		for y := 0; y < h; y++ {
			yu := if y > 0 { y - 1 } else { 0 }
			yd := if y + 1 < h { y + 1 } else { h - 1 }
			for x := 0; x < w; x++ {
				low := 0.25 * tmp[yu * w + x] + 0.5 * tmp[y * w + x] + 0.25 * tmp[yd * w + x]
				orig := f64(skip[off + y * w + x])
				high := orig - low
				val := f32(sg * low + high)
				if !core.is_finite_f32(val) {
					return error('spectral_balance: non-finite skip output at ch=${c} (${x},${y})')
				}
				out[off + y * w + x] = val
			}
		}
	}
	return out
}

pub fn spectral_balance_pair_any_ch(backbone []f32, b_ch int, skip []f32, s_ch int, h int, w int, cfg core.SpectralBalanceConfig, stage_idx int) !([]f32, []f32) {
	b_gain := if stage_idx == 0 { cfg.b1 } else { cfg.b2 }
	s_gain := if stage_idx == 0 { cfg.s1 } else { cfg.s2 }
	if !core.is_finite_f32(b_gain) || b_gain < 0.0 || !core.is_finite_f32(s_gain) || s_gain < 0.0 {
		return error('spectral_balance: gains must be finite and >= 0.0')
	}
	if b_gain == 1.0 && s_gain == 1.0 {
		return backbone.clone(), skip.clone()
	}
	if b_ch <= 0 || s_ch <= 0 || h <= 0 || w <= 0 {
		return error('spectral_balance: invalid dims b_ch=${b_ch} s_ch=${s_ch} h=${h} w=${w}')
	}
	if backbone.len != b_ch * h * w || skip.len != s_ch * h * w {
		return error('spectral_balance: buffer length mismatch')
	}
	if b_ch == s_ch {
		return apply_spectral_balance_nchw_f32(backbone, skip, b_ch, h, w, b_gain, s_gain)
	}
	b_out := spectral_scale_backbone_nchw_f32(backbone, b_ch, h, w, b_gain)!
	s_out := spectral_balance_skip_nchw_f32(skip, s_ch, h, w, s_gain)!
	return b_out, s_out
}

// apply_spectral_balance_nchw_f32 scales the first half of backbone channels by
// b_gain and attenuates the low-frequency component of skip (via separable 2D
// smoothing residual) by s_gain. Unity gains (1.0, 1.0) return bit-exact copies.
pub fn apply_spectral_balance_nchw_f32(backbone []f32, skip []f32, ch int, h int, w int, b_gain f32, s_gain f32) !([]f32, []f32) {
	if ch <= 0 || h <= 0 || w <= 0 {
		return error('apply_spectral_balance_nchw_f32: invalid dims ${ch}x${h}x${w}')
	}
	if i64(ch) * i64(h) * i64(w) > i64(0x7fffffff) {
		return error('apply_spectral_balance_nchw_f32: shape overflow')
	}
	expected := ch * h * w
	if backbone.len != expected || skip.len != expected {
		return error('apply_spectral_balance_nchw_f32: length mismatch backbone=${backbone.len} skip=${skip.len} expected=${expected}')
	}
	if !core.is_finite_f32(b_gain) || b_gain < 0.0 || !core.is_finite_f32(s_gain) || s_gain < 0.0 {
		return error('apply_spectral_balance_nchw_f32: gains must be finite and >= 0.0')
	}
	for i := 0; i < expected; i++ {
		if !core.is_finite_f32(backbone[i]) || !core.is_finite_f32(skip[i]) {
			return error('apply_spectral_balance_nchw_f32: non-finite input at index ${i}')
		}
	}
	if b_gain == 1.0 && s_gain == 1.0 {
		return backbone.clone(), skip.clone()
	}
	b_out := spectral_scale_backbone_nchw_f32(backbone, ch, h, w, b_gain)!
	s_out := spectral_balance_skip_nchw_f32(skip, ch, h, w, s_gain)!
	return b_out, s_out
}
