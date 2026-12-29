module core

import math

// PromptZone describes a normalized rectangular spatial prompt region in [0, 1] x [0, 1].
pub struct PromptZone {
pub:
	x1      f32
	y1      f32
	x2      f32
	y2      f32
	prompt  string
	weight  f32 = 1.0
	feather f32 = 0.05
}

// ReferenceGuideConfig controls AdaIN style/reference feature transfer without extra weights.
pub struct ReferenceGuideConfig {
pub:
	weight         f32
	style_fidelity f32 = 0.5
}

fn smoothstep_f32(t f32) f32 {
	if t <= f32(0.0) {
		return f32(0.0)
	}
	if t >= f32(1.0) {
		return f32(1.0)
	}
	return t * t * (f32(3.0) - f32(2.0) * t)
}

fn zone_axis_weight(coord f32, lo f32, hi f32, feather f32) f32 {
	if feather <= f32(0.0) {
		return if coord >= lo && coord <= hi { f32(1.0) } else { f32(0.0) }
	}
	if coord < lo - feather || coord > hi + feather {
		return f32(0.0)
	}
	// Smooth ramp from lo-feather..lo+feather and hi-feather..hi+feather clamped cleanly.
	half_f := feather
	left := smoothstep_f32((coord - (lo - half_f)) / (f32(2.0) * half_f))
	right := smoothstep_f32(((hi + half_f) - coord) / (f32(2.0) * half_f))
	if lo <= f32(0.0) && coord <= lo + half_f {
		return right
	}
	if hi >= f32(1.0) && coord >= hi - half_f {
		return left
	}
	return if left < right { left } else { right }
}

// build_zone_spatial_masks builds flat `[zones.len][height * width]` feathered spatial
// masks whose per-pixel sum is safely bounded to <= 1.0.
pub fn build_zone_spatial_masks(zones []PromptZone, width int, height int) ![][]f32 {
	if width <= 0 || height <= 0 {
		return error('build_zone_spatial_masks: invalid dims width=${width} height=${height}')
	}
	if zones.len == 0 {
		return [][]f32{}
	}
	for zi, z in zones {
		if !is_finite_f32(z.x1) || !is_finite_f32(z.y1) || !is_finite_f32(z.x2)
			|| !is_finite_f32(z.y2) || !is_finite_f32(z.weight) || !is_finite_f32(z.feather) {
			return error('build_zone_spatial_masks: zone ${zi} contains non-finite field')
		}
		if z.x1 < f32(0.0) || z.x2 > f32(1.0) || z.x1 >= z.x2 {
			return error('build_zone_spatial_masks: zone ${zi} invalid x bounds [${z.x1}, ${z.x2}]')
		}
		if z.y1 < f32(0.0) || z.y2 > f32(1.0) || z.y1 >= z.y2 {
			return error('build_zone_spatial_masks: zone ${zi} invalid y bounds [${z.y1}, ${z.y2}]')
		}
		if z.weight < f32(0.0) {
			return error('build_zone_spatial_masks: zone ${zi} negative weight ${z.weight}')
		}
		if z.feather < f32(0.0) || z.feather > f32(0.5) {
			return error('build_zone_spatial_masks: zone ${zi} feather out of [0, 0.5]: ${z.feather}')
		}
	}
	hw := width * height
	mut masks := [][]f32{len: zones.len}
	mut wx_all := [][]f32{len: zones.len}
	mut wy_all := [][]f32{len: zones.len}
	for zi, z in zones {
		masks[zi] = []f32{len: hw}
		mut wx := []f32{len: width}
		for x := 0; x < width; x++ {
			nx := (f32(x) + f32(0.5)) / f32(width)
			wx[x] = zone_axis_weight(nx, z.x1, z.x2, z.feather) * z.weight
		}
		mut wy := []f32{len: height}
		for y := 0; y < height; y++ {
			ny := (f32(y) + f32(0.5)) / f32(height)
			wy[y] = zone_axis_weight(ny, z.y1, z.y2, z.feather)
		}
		wx_all[zi] = wx
		wy_all[zi] = wy
	}
	for y := 0; y < height; y++ {
		row := y * width
		for x := 0; x < width; x++ {
			p := row + x
			mut sum := f64(0.0)
			for zi := 0; zi < zones.len; zi++ {
				v := wx_all[zi][x] * wy_all[zi][y]
				masks[zi][p] = v
				sum += f64(v)
			}
			if sum > 1.0 {
				inv := f32(1.0 / sum)
				for zi := 0; zi < zones.len; zi++ {
					masks[zi][p] *= inv
				}
			}
		}
	}
	return masks
}

// blend_regional_latents_f32 blends CHW base latents with per-zone latents using flat
// HW spatial masks, ensuring weights stay normalized and base fills remaining weight.
pub fn blend_regional_latents_f32(base []f32, zone_latents [][]f32, zone_masks [][]f32, ch int, h int, w int) ![]f32 {
	if ch <= 0 || h <= 0 || w <= 0 {
		return error('blend_regional_latents_f32: invalid shape (${ch}, ${h}, ${w})')
	}
	hw := h * w
	total := ch * hw
	if base.len != total {
		return error('blend_regional_latents_f32: base len ${base.len} != ${total}')
	}
	if zone_latents.len != zone_masks.len {
		return error('blend_regional_latents_f32: zone_latents len ${zone_latents.len} != zone_masks len ${zone_masks.len}')
	}
	for i, v in base {
		if !is_finite_f32(v) {
			return error('blend_regional_latents_f32: non-finite base at ${i}')
		}
	}
	for zi := 0; zi < zone_latents.len; zi++ {
		if zone_latents[zi].len != total {
			return error('blend_regional_latents_f32: zone ${zi} latent len ${zone_latents[zi].len} != ${total}')
		}
		if zone_masks[zi].len != hw {
			return error('blend_regional_latents_f32: zone ${zi} mask len ${zone_masks[zi].len} != ${hw}')
		}
		for i, v in zone_latents[zi] {
			if !is_finite_f32(v) {
				return error('blend_regional_latents_f32: non-finite zone[${zi}] latent at ${i}')
			}
		}
		for i, m in zone_masks[zi] {
			if !is_finite_f32(m) || m < f32(0.0) || m > f32(1.0) {
				return error('blend_regional_latents_f32: invalid zone[${zi}] mask at ${i}: ${m}')
			}
		}
	}
	if zone_latents.len == 0 {
		return base.clone()
	}
	mut out := []f32{len: total}
	mut base_w := []f64{len: hw}
	mut scales := []f64{len: hw}
	for p := 0; p < hw; p++ {
		mut m_sum := f64(0.0)
		for zi := 0; zi < zone_masks.len; zi++ {
			m_sum += f64(zone_masks[zi][p])
		}
		if m_sum == 0.0 {
			base_w[p] = 1.0
			scales[p] = 0.0
		} else if m_sum > 1.0 {
			base_w[p] = 0.0
			scales[p] = 1.0 / m_sum
		} else {
			base_w[p] = 1.0 - m_sum
			scales[p] = 1.0
		}
	}
	for c := 0; c < ch; c++ {
		c_off := c * hw
		for p := 0; p < hw; p++ {
			idx := c_off + p
			sc := scales[p]
			if sc == 0.0 {
				out[idx] = base[idx]
				continue
			}
			mut acc := base_w[p] * f64(base[idx])
			for zi := 0; zi < zone_latents.len; zi++ {
				acc += (f64(zone_masks[zi][p]) * sc) * f64(zone_latents[zi][idx])
			}
			val := f32(acc)
			if !is_finite_f32(val) {
				return error('blend_regional_latents_f32: non-finite output at (${c}, ${p})')
			}
			out[idx] = val
		}
	}
	return out
}

// apply_reference_adain_f32 transfers per-channel mean and standard deviation from
// ref_feat to target using CHW layout. weight == 0 is bit-exact identity; weight == 1
// transfers exact per-channel mean and std from ref_feat.
pub fn apply_reference_adain_f32(target []f32, ref_feat []f32, ch int, hw int, cfg ReferenceGuideConfig) ![]f32 {
	if ch <= 0 || hw <= 0 {
		return error('apply_reference_adain_f32: invalid dims ch=${ch} hw=${hw}')
	}
	total := ch * hw
	if target.len != total || ref_feat.len != total {
		return error('apply_reference_adain_f32: length mismatch target=${target.len} ref=${ref_feat.len} expected=${total}')
	}
	if !is_finite_f32(cfg.weight) || cfg.weight < f32(0.0) || cfg.weight > f32(1.0) {
		return error('apply_reference_adain_f32: weight must be finite in [0, 1], got ${cfg.weight}')
	}
	if !is_finite_f32(cfg.style_fidelity) || cfg.style_fidelity < f32(0.0)
		|| cfg.style_fidelity > f32(1.0) {
		return error('apply_reference_adain_f32: style_fidelity must be finite in [0, 1], got ${cfg.style_fidelity}')
	}
	for i := 0; i < total; i++ {
		if !is_finite_f32(target[i]) {
			return error('apply_reference_adain_f32: non-finite target at ${i}')
		}
		if !is_finite_f32(ref_feat[i]) {
			return error('apply_reference_adain_f32: non-finite ref_feat at ${i}')
		}
	}
	if cfg.weight == f32(0.0) {
		return target.clone()
	}
	eps := 1e-6
	w := f64(cfg.weight)
	inv_hw := 1.0 / f64(hw)
	mut out := []f32{len: total}
	for c := 0; c < ch; c++ {
		off := c * hw
		mut t_sum := f64(0.0)
		mut r_sum := f64(0.0)
		for i := 0; i < hw; i++ {
			t_sum += f64(target[off + i])
			r_sum += f64(ref_feat[off + i])
		}
		t_mean := t_sum * inv_hw
		r_mean := r_sum * inv_hw
		mut t_var := f64(0.0)
		mut r_var := f64(0.0)
		for i := 0; i < hw; i++ {
			dt := f64(target[off + i]) - t_mean
			dr := f64(ref_feat[off + i]) - r_mean
			t_var += dt * dt
			r_var += dr * dr
		}
		t_std := math.sqrt(t_var * inv_hw + eps)
		r_std := math.sqrt(r_var * inv_hw + eps)
		gain := r_std / t_std
		for i := 0; i < hw; i++ {
			tv := f64(target[off + i])
			adain := (tv - t_mean) * gain + r_mean
			val := f32(tv + w * (adain - tv))
			if !is_finite_f32(val) {
				return error('apply_reference_adain_f32: non-finite output at (${c}, ${i})')
			}
			out[off + i] = val
		}
	}
	return out
}

// apply_reference_adain_cfg_f32 applies AdaIN reference guidance to conditional and
// unconditional branches modulated by cfg.style_fidelity.
pub fn apply_reference_adain_cfg_f32(cond_target []f32, uncond_target []f32, ref_feat []f32, ch int, hw int, cfg ReferenceGuideConfig) !([]f32, []f32) {
	if !is_finite_f32(cfg.style_fidelity) || cfg.style_fidelity < f32(0.0)
		|| cfg.style_fidelity > f32(1.0) {
		return error('apply_reference_adain_cfg_f32: style_fidelity must be finite in [0, 1], got ${cfg.style_fidelity}')
	}
	cond_out := apply_reference_adain_f32(cond_target, ref_feat, ch, hw, cfg)!
	uncond_cfg := ReferenceGuideConfig{
		weight:         cfg.weight * (f32(1.0) - cfg.style_fidelity)
		style_fidelity: cfg.style_fidelity
	}
	uncond_out := apply_reference_adain_f32(uncond_target, ref_feat, ch, hw, uncond_cfg)!
	return cond_out, uncond_out
}

pub const max_reference_images = 4

pub fn validate_reference_images_b64(refs []string) ! {
	if refs.len > max_reference_images {
		return error('reference_images_b64 exceeds maximum of ${max_reference_images} images (got ${refs.len})')
	}
	for i, b64 in refs {
		if b64.trim_space().len == 0 {
			return error('reference_images_b64[${i}] must be non-empty')
		}
	}
}
