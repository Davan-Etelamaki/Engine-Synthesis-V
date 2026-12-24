module diffusion

import math

// ControlNetKind classifies how conditioning residuals are injected into a backbone.
pub enum ControlNetKind {
	dit_block_inject
	control_lora
	unet_residual
}

// ControlNetSchedule captures the resolved per-step, per-block conditioning weight.
pub struct ControlNetSchedule {
pub:
	model            string
	kind             ControlNetKind
	weight           f32
	effective_weight f32
	control_mode     ControlMode
	active           bool
}

// compatible_controlnet_kind returns the canonical ControlNet injection topology
// for the given diffusion backbone architecture.
pub fn compatible_controlnet_kind(arch DiffusionArch) ControlNetKind {
	return match arch {
		.qwen_image_21, .qwen_image_v1, .flux1, .flux2, .flux3_klein, .sd35 {
			ControlNetKind.dit_block_inject
		}
		.sdxl, .sd15 {
			ControlNetKind.unet_residual
		}
	}
}

// effective_canny_thresholds resolves the canonical [0.0, 1.0] Canny thresholds
// for unit, honoring preprocessor_low/preprocessor_high when > 0 (and scaling
// both values together by 1/255 when either is in (1.0, 255.0]).
pub fn effective_canny_thresholds(unit &ControlNetUnit) (f32, f32) {
	raw_low := if unit.preprocessor_low > 0.0 { unit.preprocessor_low } else { unit.low_thresh }
	raw_high := if unit.preprocessor_high > 0.0 { unit.preprocessor_high } else { unit.high_thresh }
	if (raw_low > 1.0 && raw_low <= 255.0) || (raw_high > 1.0 && raw_high <= 255.0) {
		return raw_low / f32(255.0), raw_high / f32(255.0)
	}
	return raw_low, raw_high
}

// validate_controlnet_unit enforces default-DENY bounds on a ControlNetUnit before
// any preprocessor or inference stage runs. Disabled units are skipped cleanly.
pub fn validate_controlnet_unit(unit ControlNetUnit, arch DiffusionArch) ! {
	_ = compatible_controlnet_kind(arch)
	if !unit.enabled {
		return
	}
	if unit.model.trim_space().len == 0 {
		return error('controlnet model must not be empty')
	}
	if unit.image_b64.trim_space().len == 0 {
		return error('controlnet image_b64 must not be empty')
	}
	if !is_finite_f32(unit.weight) || unit.weight < 0.0 || unit.weight > 4.0 {
		return error('controlnet weight must be finite in [0.0, 4.0], got ${unit.weight}')
	}
	if !is_finite_f32(unit.guidance_start) || unit.guidance_start < 0.0 || unit.guidance_start > 1.0 {
		return error('controlnet guidance_start must be finite in [0.0, 1.0], got ${unit.guidance_start}')
	}
	if !is_finite_f32(unit.guidance_end) || unit.guidance_end < 0.0 || unit.guidance_end > 1.0 {
		return error('controlnet guidance_end must be finite in [0.0, 1.0], got ${unit.guidance_end}')
	}
	if unit.guidance_start > unit.guidance_end {
		return error('controlnet guidance_start (${unit.guidance_start}) exceeds guidance_end (${unit.guidance_end})')
	}
	if unit.dilate_radius < 0 {
		return error('controlnet dilate_radius must be >= 0, got ${unit.dilate_radius}')
	}
	if unit.blur_radius < 0 {
		return error('controlnet blur_radius must be >= 0, got ${unit.blur_radius}')
	}
	if unit.preprocessor == .canny {
		low, high := effective_canny_thresholds(&unit)
		if !is_finite_f32(low) || !is_finite_f32(high) || low < 0.0 || high > 1.0 || high < low {
			return error('invalid canny thresholds [${low}, ${high}]')
		}
	}
}

// controlnet_timestep_envelope evaluates the per-step schedule envelope in [0.0, 1.0]
// for unit at normalized denoising step step_frac.
fn controlnet_timestep_envelope(unit &ControlNetUnit, step_frac f32) f32 {
	if !is_finite_f32(step_frac) || !is_finite_f32(unit.guidance_start)
		|| !is_finite_f32(unit.guidance_end) {
		return 0.0
	}
	if step_frac < unit.guidance_start || step_frac > unit.guidance_end {
		return 0.0
	}
	span := unit.guidance_end - unit.guidance_start
	rin := if is_finite_f32(unit.ramp_in) && unit.ramp_in > 0.0 { unit.ramp_in } else { f32(0.0) }
	rout := if is_finite_f32(unit.ramp_out) && unit.ramp_out > 0.0 {
		unit.ramp_out
	} else {
		f32(0.0)
	}
	return match unit.timestep_curve {
		.step {
			f32(1.0)
		}
		.cosine_taper {
			if span <= 0.0 {
				f32(1.0)
			} else if rin <= 0.0 && rout <= 0.0 {
				u := (step_frac - unit.guidance_start) / span
				v := f32(0.5 * (1.0 + math.cos(math.pi * f64(u))))
				clamp_unit_f32(v)
			} else {
				t_in := if rin > 0.0 && step_frac < unit.guidance_start + rin {
					f32(0.5 * (1.0 - math.cos(math.pi * f64((step_frac - unit.guidance_start) / rin))))
				} else {
					f32(1.0)
				}
				t_out := if rout > 0.0 && step_frac > unit.guidance_end - rout {
					f32(0.5 * (1.0 - math.cos(math.pi * f64((unit.guidance_end - step_frac) / rout))))
				} else {
					f32(1.0)
				}
				clamp_unit_f32(if t_in < t_out { t_in } else { t_out })
			}
		}
		.piecewise_linear {
			if span <= 0.0 {
				f32(1.0)
			} else if rin <= 0.0 && rout <= 0.0 {
				clamp_unit_f32(f32(1.0) - (step_frac - unit.guidance_start) / span)
			} else {
				t_in := if rin > 0.0 && step_frac < unit.guidance_start + rin {
					(step_frac - unit.guidance_start) / rin
				} else {
					f32(1.0)
				}
				t_out := if rout > 0.0 && step_frac > unit.guidance_end - rout {
					(unit.guidance_end - step_frac) / rout
				} else {
					f32(1.0)
				}
				clamp_unit_f32(if t_in < t_out { t_in } else { t_out })
			}
		}
		.early_structure {
			if step_frac <= f32(0.45) {
				f32(1.0)
			} else if step_frac >= f32(0.75) {
				f32(0.0)
			} else {
				clamp_unit_f32((f32(0.75) - step_frac) / f32(0.30))
			}
		}
		.mid_detail {
			if step_frac <= f32(0.0) || step_frac >= f32(0.90) {
				f32(0.0)
			} else if step_frac < f32(0.25) {
				clamp_unit_f32(step_frac / f32(0.25))
			} else if step_frac <= f32(0.65) {
				f32(1.0)
			} else {
				clamp_unit_f32((f32(0.90) - step_frac) / f32(0.25))
			}
		}
	}
}

fn clamp_unit_f32(v f32) f32 {
	if !is_finite_f32(v) || v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}

// controlnet_effective_weight computes the effective residual scale for a ControlNet
// unit at normalized denoising step step_frac and transformer/UNet block index.
pub fn controlnet_effective_weight(unit &ControlNetUnit, step_frac f32, block_index int, total_blocks int) f32 {
	if !unit.enabled || !is_finite_f32(unit.weight) || !is_finite_f32(step_frac)
		|| unit.weight <= 0.0 {
		return 0.0
	}
	env := controlnet_timestep_envelope(unit, step_frac)
	if env <= 0.0 {
		return 0.0
	}
	mut depth := f32(0.5)
	if total_blocks > 1 {
		raw_d := f32(block_index) / f32(total_blocks - 1)
		depth = if raw_d < 0.0 {
			f32(0.0)
		} else if raw_d > 1.0 {
			f32(1.0)
		} else {
			raw_d
		}
	}
	base := match unit.control_mode {
		.balanced {
			unit.weight
		}
		.control_priority {
			// Boost mid and late structural/refinement layers.
			unit.weight * (f32(1.0) + f32(0.35) * depth)
		}
		.prompt_priority {
			// Taper early semantic layers while preserving structural core later.
			unit.weight * (f32(0.25) + f32(0.75) * depth)
		}
	}
	return base * env
}

// resolve_multi_branch_weights computes effective weights across active ControlNet
// branches and softly normalizes them when their sum exceeds the conflict budget.
fn resolve_multi_branch_weights(units []ControlNetUnit, step_frac f32, block_index int, total_blocks int, budget f32) []f32 {
	mut weights := []f32{len: units.len}
	mut total := f32(0.0)
	for i, u in units {
		w := controlnet_effective_weight(&u, step_frac, block_index, total_blocks)
		weights[i] = w
		total += w
	}
	eff_budget := if is_finite_f32(budget) && budget > 0.0 { budget } else { f32(1.25) }
	if total > eff_budget && total > 0.0 {
		scale := eff_budget / total
		for i := 0; i < weights.len; i++ {
			weights[i] *= scale
		}
	}
	return weights
}

// schedule_controlnets_for_step resolves scheduling descriptors for all units at
// a given denoising step fraction and block index.
pub fn schedule_controlnets_for_step(units []ControlNetUnit, arch DiffusionArch, step_frac f32, block_index int, total_blocks int) []ControlNetSchedule {
	kind := compatible_controlnet_kind(arch)
	resolved := if units.len >= 2 {
		resolve_multi_branch_weights(units, step_frac, block_index, total_blocks, 0.0)
	} else {
		[]f32{}
	}
	mut out := []ControlNetSchedule{cap: units.len}
	for i, u in units {
		eff := if units.len >= 2 {
			resolved[i]
		} else {
			controlnet_effective_weight(&u, step_frac, block_index, total_blocks)
		}
		out << ControlNetSchedule{
			model:            u.model
			kind:             kind
			weight:           u.weight
			effective_weight: eff
			control_mode:     u.control_mode
			active:           eff > 0.0
		}
	}
	return out
}

// accumulate_control_residuals_f32 adds weighted ControlNet residuals onto dst in-place.
// Entries with weight == 0.0 are skipped for exact bit-for-bit identity preservation.
pub fn accumulate_control_residuals_f32(mut dst []f32, residuals [][]f32, weights []f32) ! {
	if residuals.len != weights.len {
		return error('controlnet residual/weight count mismatch: ${residuals.len} vs ${weights.len}')
	}
	for idx, w in weights {
		if !is_finite_f32(w) {
			return error('non-finite controlnet residual weight at index ${idx}')
		}
		res := residuals[idx]
		if res.len != dst.len {
			return error('controlnet residual ${idx} shape mismatch: got ${res.len}, expected ${dst.len}')
		}
		if w == 0.0 {
			continue
		}
		for i := 0; i < dst.len; i++ {
			v := res[i]
			if !is_finite_f32(v) {
				return error('non-finite controlnet residual value at index ${idx}[${i}]')
			}
			dst[i] += w * v
		}
	}
}

// sample_bilinear_channel samples a single channel from img using continuous source coords.
fn sample_bilinear_pixel(img &DecodedPixels, fx f64, fy f64, ch int) u8 {
	clamped_x := math.max(0.0, math.min(f64(img.width - 1), fx))
	clamped_y := math.max(0.0, math.min(f64(img.height - 1), fy))
	x0 := int(math.floor(clamped_x))
	y0 := int(math.floor(clamped_y))
	x1 := if x0 + 1 < img.width { x0 + 1 } else { x0 }
	y1 := if y0 + 1 < img.height { y0 + 1 } else { y0 }
	wx := clamped_x - f64(x0)
	wy := clamped_y - f64(y0)
	c := img.channels
	v00 := f64(img.pixels[(y0 * img.width + x0) * c + ch])
	v01 := f64(img.pixels[(y0 * img.width + x1) * c + ch])
	v10 := f64(img.pixels[(y1 * img.width + x0) * c + ch])
	v11 := f64(img.pixels[(y1 * img.width + x1) * c + ch])
	top := v00 * (1.0 - wx) + v01 * wx
	bot := v10 * (1.0 - wx) + v11 * wx
	return u8(math.max(0.0, math.min(255.0, math.round(top * (1.0 - wy) + bot * wy))))
}

// resize_pixels_with_mode resizes a ControlNet input image to dst_w x dst_h
// using crop (cover + center crop), fill (contain + letterbox), or just_resize.
pub fn resize_pixels_with_mode(img &DecodedPixels, dst_w int, dst_h int, mode ControlResizeMode) DecodedPixels {
	if dst_w <= 0 || dst_h <= 0 || img.width <= 0 || img.height <= 0 || img.channels <= 0 {
		return DecodedPixels{
			pixels:   img.pixels.clone()
			width:    img.width
			height:   img.height
			channels: img.channels
			mime:     img.mime
		}
	}
	if img.width == dst_w && img.height == dst_h {
		return DecodedPixels{
			pixels:   img.pixels.clone()
			width:    img.width
			height:   img.height
			channels: img.channels
			mime:     img.mime
		}
	}
	ch := img.channels
	mut out := []u8{len: dst_w * dst_h * ch}
	if mode == .just_resize {
		sx_scale := if dst_w > 1 { f64(img.width - 1) / f64(dst_w - 1) } else { 0.0 }
		sy_scale := if dst_h > 1 { f64(img.height - 1) / f64(dst_h - 1) } else { 0.0 }
		for y := 0; y < dst_h; y++ {
			fy := f64(y) * sy_scale
			for x := 0; x < dst_w; x++ {
				fx := f64(x) * sx_scale
				dst_base := (y * dst_w + x) * ch
				for c := 0; c < ch; c++ {
					out[dst_base + c] = sample_bilinear_pixel(img, fx, fy, c)
				}
			}
		}
		return DecodedPixels{
			pixels:   out
			width:    dst_w
			height:   dst_h
			channels: ch
			mime:     img.mime
		}
	}
	src_aspect := f64(img.width) / f64(img.height)
	dst_aspect := f64(dst_w) / f64(dst_h)
	if mode == .crop {
		mut crop_w := f64(img.width)
		mut crop_h := f64(img.height)
		if src_aspect > dst_aspect {
			crop_w = f64(img.height) * dst_aspect
		} else {
			crop_h = f64(img.width) / dst_aspect
		}
		ox := (f64(img.width) - crop_w) * 0.5
		oy := (f64(img.height) - crop_h) * 0.5
		sx_scale := if dst_w > 1 { (crop_w - 1.0) / f64(dst_w - 1) } else { 0.0 }
		sy_scale := if dst_h > 1 { (crop_h - 1.0) / f64(dst_h - 1) } else { 0.0 }
		for y := 0; y < dst_h; y++ {
			fy := oy + f64(y) * math.max(0.0, sy_scale)
			for x := 0; x < dst_w; x++ {
				fx := ox + f64(x) * math.max(0.0, sx_scale)
				dst_base := (y * dst_w + x) * ch
				for c := 0; c < ch; c++ {
					out[dst_base + c] = sample_bilinear_pixel(img, fx, fy, c)
				}
			}
		}
		return DecodedPixels{
			pixels:   out
			width:    dst_w
			height:   dst_h
			channels: ch
			mime:     img.mime
		}
	}
	// .fill: letterbox/pillarbox with black RGB (and opaque alpha=255 if RGBA).
	if ch >= 4 {
		for i := 0; i < dst_w * dst_h; i++ {
			out[i * ch + 3] = 255
		}
	}
	mut fit_w := dst_w
	mut fit_h := dst_h
	if src_aspect > dst_aspect {
		fit_h = int(math.max(1.0, math.round(f64(dst_w) / src_aspect)))
	} else {
		fit_w = int(math.max(1.0, math.round(f64(dst_h) * src_aspect)))
	}
	pad_x := (dst_w - fit_w) / 2
	pad_y := (dst_h - fit_h) / 2
	sx_scale := if fit_w > 1 { f64(img.width - 1) / f64(fit_w - 1) } else { 0.0 }
	sy_scale := if fit_h > 1 { f64(img.height - 1) / f64(fit_h - 1) } else { 0.0 }
	for y := 0; y < fit_h; y++ {
		fy := f64(y) * sy_scale
		dy := pad_y + y
		for x := 0; x < fit_w; x++ {
			fx := f64(x) * sx_scale
			dx := pad_x + x
			dst_base := (dy * dst_w + dx) * ch
			for c := 0; c < ch; c++ {
				out[dst_base + c] = sample_bilinear_pixel(img, fx, fy, c)
			}
		}
	}
	return DecodedPixels{
		pixels:   out
		width:    dst_w
		height:   dst_h
		channels: ch
		mime:     img.mime
	}
}

fn snap_dim_64_clamped(v f64) int {
	snapped := int(math.round(v / 64.0)) * 64
	if snapped < 64 {
		return 64
	}
	if snapped > 4096 {
		return 4096
	}
	return snapped
}

// compute_optimal_control_size computes the aspect-preserving pixel-perfect
// annotator resolution for src_w x src_h mapped to target_w x target_h under mode.
// Output dimensions are snapped to multiples of 64 (hence also 8) and clamped to [64, 4096].
pub fn compute_optimal_control_size(src_w int, src_h int, target_w int, target_h int, mode ControlResizeMode) !(int, int) {
	if src_w <= 0 || src_h <= 0 || src_w > 16384 || src_h > 16384 {
		return error('compute_optimal_control_size: invalid source dims ${src_w}x${src_h} (expected [1, 16384])')
	}
	if target_w <= 0 || target_h <= 0 || target_w > 16384 || target_h > 16384 {
		return error('compute_optimal_control_size: invalid target dims ${target_w}x${target_h} (expected [1, 16384])')
	}
	if mode == .just_resize {
		return snap_dim_64_clamped(f64(target_w)), snap_dim_64_clamped(f64(target_h))
	}
	k_h := f64(target_h) / f64(src_h)
	k_w := f64(target_w) / f64(src_w)
	k := if mode == .crop { math.max(k_h, k_w) } else { math.min(k_h, k_w) }
	out_w := snap_dim_64_clamped(f64(src_w) * k)
	out_h := snap_dim_64_clamped(f64(src_h) * k)
	return out_w, out_h
}
