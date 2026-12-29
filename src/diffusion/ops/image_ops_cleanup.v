// Deterministic scan cleanup and grayscale desaturation helpers for image_ops_exec.
module ops

import math
import diffusion.core
import diffusion.guidance
import diffusion.imaging

fn desaturate_rgba_mode(rgba []u8, mask []u8, w int, h int, is_average bool) []u8 {
	n_px := w * h
	has_mask := mask.len == n_px
	mut dst := []u8{len: rgba.len}
	for i := 0; i < n_px; i++ {
		off := i * 4
		r := f32(rgba[off])
		g := f32(rgba[off + 1])
		b := f32(rgba[off + 2])
		gray := if is_average {
			(r + g + b) * (f32(1.0) / f32(3.0))
		} else {
			mn := if r < g {
				if r < b { r } else { b }
			} else {
				if g < b { g } else { b }
			}
			mx := if r > g {
				if r > b { r } else { b }
			} else {
				if g > b { g } else { b }
			}
			(mn + mx) * f32(0.5)
		}
		if has_mask {
			m := f32(mask[i]) * (f32(1.0) / f32(255.0))
			inv_m := f32(1.0) - m
			dst[off] = clamp_u8_val(f64(r * inv_m + gray * m))
			dst[off + 1] = clamp_u8_val(f64(g * inv_m + gray * m))
			dst[off + 2] = clamp_u8_val(f64(b * inv_m + gray * m))
		} else {
			gv := clamp_u8_val(f64(gray))
			dst[off] = gv
			dst[off + 1] = gv
			dst[off + 2] = gv
		}
		dst[off + 3] = rgba[off + 3]
	}
	return dst
}

fn box_blur_plane_f64_ops(src []f64, w int, h int, radius int) []f64 {
	if radius <= 0 || w <= 0 || h <= 0 {
		return src.clone()
	}
	mut horiz := []f64{len: w * h}
	mut row_ps := []f64{len: w + 1}
	for y := 0; y < h; y++ {
		row := y * w
		row_ps[0] = 0.0
		for x := 0; x < w; x++ {
			row_ps[x + 1] = row_ps[x] + src[row + x]
		}
		for x := 0; x < w; x++ {
			lo := if x - radius > 0 { x - radius } else { 0 }
			hi := if x + radius < w - 1 { x + radius } else { w - 1 }
			horiz[row + x] = (row_ps[hi + 1] - row_ps[lo]) / f64(hi - lo + 1)
		}
	}
	mut out := []f64{len: w * h}
	mut col_ps := []f64{len: h + 1}
	for x := 0; x < w; x++ {
		col_ps[0] = 0.0
		for y := 0; y < h; y++ {
			col_ps[y + 1] = col_ps[y] + horiz[y * w + x]
		}
		for y := 0; y < h; y++ {
			lo := if y - radius > 0 { y - radius } else { 0 }
			hi := if y + radius < h - 1 { y + radius } else { h - 1 }
			out[y * w + x] = (col_ps[hi + 1] - col_ps[lo]) / f64(hi - lo + 1)
		}
	}
	return out
}

// exec_scan_cleanup performs deterministic Scan-to-Art cleanup:
// multi-pass box blur background estimate -> divide blend -> levels crush.
// Modes '' / 'luma' / 'luminance' / 'color' preserve RGB color and protect
// high-chroma strokes/fills (e.g. yellow, pink) from clipping to white paper.
// Explicit monochrome modes ('ink', 'bw', 'grayscale', 'gray', 'average', 'avg', 'lightness')
// output grayscale line art.
fn exec_scan_cleanup(item &ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	mode := item.mode.trim_space().to_lower()
	is_color_preserve := mode in ['', 'luma', 'luminance', 'color']
	is_mono := mode in ['ink', 'bw', 'grayscale', 'gray', 'average', 'avg', 'lightness']
	if !is_color_preserve && !is_mono {
		return error('unsupported scan_cleanup mode: ${item.mode}')
	}
	blur_r_raw := param_int(item.params, 'blur_radius', param_int(item.params, 'radius', 60))
	blur_r := if blur_r_raw < 1 {
		1
	} else if blur_r_raw > 128 {
		128
	} else {
		blur_r_raw
	}
	in_black := core.clamp_f64(param_f64(item.params, 'black_point', param_f64(item.params, 'in_black', 0.45)), 0.0, 0.99)
	in_white := core.clamp_f64(param_f64(item.params, 'white_point', param_f64(item.params, 'in_white', 0.90)), in_black + 0.01, 1.0)
	gamma := core.clamp_f64(param_f64(item.params, 'gamma', 1.0), 0.1, 10.0)
	inv_span := 1.0 / math.max(in_white - in_black, 1e-4)
	inv_gamma := 1.0 / gamma

	n_px := w * h
	mut gray := []f64{len: n_px}
	for i := 0; i < n_px; i++ {
		off := i * 4
		r := f64(rgba[off]) / 255.0
		g := f64(rgba[off + 1]) / 255.0
		b := f64(rgba[off + 2]) / 255.0
		gray[i] = match mode {
			'average', 'avg' { (r + g + b) / 3.0 }
			'lightness' { (math.max(r, math.max(g, b)) + math.min(r, math.min(g, b))) * 0.5 }
			else { 0.2126 * r + 0.7152 * g + 0.0722 * b }
		}
	}
	// Three passes of O(W*H) box blur approximate a wide Gaussian background field.
	pass_r := if blur_r / 2 < 1 { 1 } else { blur_r / 2 }
	mut bg := box_blur_plane_f64_ops(gray, w, h, pass_r)
	bg = box_blur_plane_f64_ops(bg, w, h, pass_r)
	bg = box_blur_plane_f64_ops(bg, w, h, pass_r)

	has_mask := mask.len == n_px
	mut dst := []u8{len: rgba.len}
	for i := 0; i < n_px; i++ {
		off := i * 4
		denom := math.max(bg[i], 1.0 / 255.0)
		divided := core.clamp_f64(gray[i] / denom, 0.0, 1.0)
		mut v := core.clamp_f64((divided - in_black) * inv_span, 0.0, 1.0)
		if math.abs(gamma - 1.0) > 1e-5 {
			v = math.pow(v, inv_gamma)
		}
		mut out_r := v * 255.0
		mut out_g := out_r
		mut out_b := out_r
		if is_color_preserve {
			r := f64(rgba[off]) / 255.0
			g := f64(rgba[off + 1]) / 255.0
			b := f64(rgba[off + 2]) / 255.0
			max_c := math.max(r, math.max(g, b))
			min_c := math.min(r, math.min(g, b))
			chroma := max_c - min_c
			if chroma > 0.06 {
				// Smooth Hermite ramp protects colored strokes/fills while letting low-chroma
				// off-white paper (chroma <= 0.06) and neutral black ink follow the clean levels curve.
				t := core.clamp_f64((chroma - 0.06) / 0.12, 0.0, 1.0)
				chroma_w := t * t * (3.0 - 2.0 * t)
				inv_cw := 1.0 - chroma_w
				bg_floor := math.max(bg[i], 0.35)
				raw_gain := core.clamp_f64(1.0 / bg_floor, 1.0, 1.25)
				gain := if max_c > 1e-4 { math.min(raw_gain, 1.0 / max_c) } else { 1.0 }
				col_r := core.clamp_f64(r * gain, 0.0, 1.0) * 255.0
				col_g := core.clamp_f64(g * gain, 0.0, 1.0) * 255.0
				col_b := core.clamp_f64(b * gain, 0.0, 1.0) * 255.0
				out_r = out_r * inv_cw + col_r * chroma_w
				out_g = out_g * inv_cw + col_g * chroma_w
				out_b = out_b * inv_cw + col_b * chroma_w
			}
		}
		if has_mask {
			m := f64(mask[i]) / 255.0
			inv_m := 1.0 - m
			dst[off] = clamp_u8_val(f64(rgba[off]) * inv_m + out_r * m)
			dst[off + 1] = clamp_u8_val(f64(rgba[off + 1]) * inv_m + out_g * m)
			dst[off + 2] = clamp_u8_val(f64(rgba[off + 2]) * inv_m + out_b * m)
		} else {
			dst[off] = clamp_u8_val(out_r)
			dst[off + 1] = clamp_u8_val(out_g)
			dst[off + 2] = clamp_u8_val(out_b)
		}
		dst[off + 3] = rgba[off + 3]
	}
	return dst
}

pub struct DirtyTilePlan {
pub:
	tile_keys        []guidance.TileKey
	drift_report     guidance.VisualEditDriftReport
	clamped_strength f32
}

pub fn eval_dirty_tile_plan(w int, h int, op_name string, params map[string]f64, halo_px int) DirtyTilePlan {
	bounds := guidance.RectI{ x: 0, y: 0, w: w, h: h }
	rx := param_int(params, 'dirty_x', 0)
	ry := param_int(params, 'dirty_y', 0)
	rw := param_int(params, 'dirty_w', w)
	rh := param_int(params, 'dirty_h', h)
	region := guidance.RectI{ x: rx, y: ry, w: rw, h: rh }
	if !guidance.rects_overlap(region, bounds) {
		return DirtyTilePlan{}
	}
	nodes := [
		guidance.EditNode{ id: 1, kind: .source_layer, op_name: 'source', region: bounds },
		guidance.EditNode{
			id:        2
			kind:      .adjustment
			parent_id: 1
			op_name:   op_name
			region:    region
			halo_px:   halo_px
		},
	]
	mut tracker := guidance.DirtyTracker{}
	dirty := guidance.dirty_propagate(nodes, 2, bounds, mut tracker)
	mut keys := []guidance.TileKey{}
	for r in dirty {
		keys << guidance.tile_keys_for_rect(r, 256, 0, 2, u64(op_name.len))
	}
	return DirtyTilePlan{
		tile_keys:        keys
		drift_report:     tracker.last_drift_report
		clamped_strength: tracker.clamped_strength
	}
}

fn rgba_decoded(rgba []u8, w int, h int) core.DecodedPixels {
	return core.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
}

fn blend_comp_with_mask(src []u8, dst []u8, mask []u8, w int, h int, ch int) []u8 {
	n := w * h
	if mask.len != n || ch <= 0 || src.len < n * ch || dst.len < n * ch {
		return dst
	}
	mut out := []u8{len: dst.len}
	for i := 0; i < n; i++ {
		alpha := f32(mask[i]) / f32(255.0)
		inv_alpha := f32(1.0) - alpha
		off := i * ch
		for c := 0; c < ch; c++ {
			out[off + c] = clamp_u8_val(f64(f32(src[off + c]) * inv_alpha + f32(dst[off + c]) * alpha))
		}
	}
	return out
}

fn dispatch_compositing_op(op_name string, item &ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	halo := param_int(item.params, 'radius', param_int(item.params, 'win_size', 8))
	tile_plan := eval_dirty_tile_plan(w, h, op_name, item.params, halo)
	if tile_plan.tile_keys.len == 0 {
		return rgba.clone()
	}
	src := rgba_decoded(rgba, w, h)
	res := match op_name {
		'comp.clarity' {
			imaging.apply_clarity(&src, param_f32(item.params, 'amount', 0.25),
				param_int(item.params, 'radius', 8))!
		}
		'comp.dehaze' {
			imaging.apply_dehaze(&src, param_f32(item.params, 'strength', 0.5),
				param_int(item.params, 'patch_radius', 7), param_f32(item.params, 't0', 0.1))!
		}
		'comp.flatten_shadows' {
			imaging.flatten_shadows_integral(&src, param_int(item.params, 'win_size', 31),
				param_f32(item.params, 'black_clip', 0.0), param_f32(item.params, 'white_clip', 1.0))!
		}
		'comp.adaptive_threshold' {
			imaging.apply_adaptive_threshold_integral(&src, param_int(item.params, 'win_size', 31),
				param_f32(item.params, 'k', 0.15), param_f64(item.params, 'variance_mode', 0.0) != 0.0,
				item.invert)!
		}
		'comp.freq_color_lock' {
			if item.mask_b.len != w * h * 4 {
				return error('comp.freq_color_lock requires reference RGBA in mask_b (${w * h * 4} bytes)')
			}
			ref_px := rgba_decoded(item.mask_b, w, h)
			imaging.apply_frequency_color_lock(&src, &ref_px, param_int(item.params, 'levels', 5),
				param_f32(item.params, 'strength', 1.0))!
		}
		'comp.refine_mask' {
			if mask.len != w * h {
				return error('comp.refine_mask requires active selection mask (${w * h} bytes)')
			}
			m_px := core.DecodedPixels{ pixels: mask, width: w, height: h, channels: 1, mime: 'image/png' }
			refined := imaging.refine_mask_edge_aware(&src, &m_px, param_int(item.params, 'radius', 16),
				param_f32(item.params, 'eps', 1e-3), param_int(item.params, 'subsample', 1))!
			mut out := []u8{len: rgba.len}
			for i := 0; i < w * h; i++ {
				v := refined.pixels[i]
				out[i * 4] = v
				out[i * 4 + 1] = v
				out[i * 4 + 2] = v
				out[i * 4 + 3] = rgba[i * 4 + 3]
			}
			return out
		}
		'comp.over_linear' {
			bg := if item.mask_b.len == w * h * 4 {
				rgba_decoded(item.mask_b, w, h)
			} else {
				mut solid := []u8{len: w * h * 4}
				r, g, b, a := clamp_u8_val(f64(item.color2[0])), clamp_u8_val(f64(item.color2[1])), clamp_u8_val(f64(item.color2[2])), clamp_u8_val(f64(item.color2[3]))
				for i := 0; i < w * h; i++ {
					solid[i * 4], solid[i * 4 + 1], solid[i * 4 + 2], solid[i * 4 + 3] = r, g, b, a
				}
				rgba_decoded(solid, w, h)
			}
			imaging.composite_over_premul_linear(&src, &bg)!
		}
		'comp.pyramid_blend' {
			if item.mask_b.len != w * h * 4 || mask.len != w * h {
				return error('comp.pyramid_blend requires mask_b RGBA and active selection mask')
			}
			b_px := rgba_decoded(item.mask_b, w, h)
			m_px := core.DecodedPixels{ pixels: mask, width: w, height: h, channels: 1, mime: 'image/png' }
			imaging.pyramid_blend_rgba(&src, &b_px, &m_px, param_int(item.params, 'levels', 5))!
		}
		'comp.gradient_clone' {
			if item.mask_b.len != w * h * 4 || mask.len != w * h {
				return error('comp.gradient_clone requires mask_b RGBA and active selection mask')
			}
			dst_px := rgba_decoded(item.mask_b, w, h)
			m_px := core.DecodedPixels{ pixels: mask, width: w, height: h, channels: 1, mime: 'image/png' }
			imaging.gradient_domain_clone(&src, &dst_px, &m_px,
				param_f64(item.params, 'mixed_gradient', 0.0) != 0.0,
				param_int(item.params, 'coarse_iters', 200),
				param_int(item.params, 'fine_iters', 400))!
		}
		else {
			return error('unknown compositing op: ${item.op}')
		}
	}
	if op_name in ['comp.clarity', 'comp.dehaze', 'comp.flatten_shadows', 'comp.adaptive_threshold', 'comp.freq_color_lock', 'comp.over_linear'] {
		return blend_comp_with_mask(rgba, res.pixels, mask, w, h, res.channels)
	}
	return res.pixels
}

fn apply_xform_basic_mode(src map[string]f64, mode string) !map[string]f64 {
	m := mode.trim_space().to_lower()
	if m == '' {
		return src
	}
	mut p := src.clone()
	match m {
		'flip_h', 'horizontal' {
			p['flip_h'] = 1.0
		}
		'flip_v', 'vertical' {
			p['flip_v'] = 1.0
		}
		'rot_cw', 'rot90', 'cw' {
			p['rotate_deg'] = 90.0
		}
		'rot_ccw', 'rot270', 'ccw' {
			p['rotate_deg'] = -90.0
		}
		'rot_180' {
			p['rotate_deg'] = 180.0
		}
		else {
			return error('unsupported xform.basic mode: ${mode}')
		}
	}
	return p
}
