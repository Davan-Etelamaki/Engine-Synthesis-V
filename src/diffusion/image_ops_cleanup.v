// Deterministic scan cleanup and grayscale desaturation helpers for image_ops_exec.
module diffusion

import math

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
// desaturate -> multi-pass box blur background estimate -> divide blend -> levels crush.
fn exec_scan_cleanup(item ImageOpItem, rgba []u8, mask []u8, w int, h int) ![]u8 {
	mode := item.mode.trim_space().to_lower()
	if mode !in ['', 'luma', 'luminance', 'average', 'avg', 'lightness'] {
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
	in_black := clamp_f64(param_f64(item.params, 'black_point', param_f64(item.params, 'in_black', 0.45)), 0.0, 0.99)
	in_white := clamp_f64(param_f64(item.params, 'white_point', param_f64(item.params, 'in_white', 0.90)), in_black + 0.01, 1.0)
	gamma := clamp_f64(param_f64(item.params, 'gamma', 1.0), 0.1, 10.0)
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
		divided := clamp_f64(gray[i] / denom, 0.0, 1.0)
		mut v := clamp_f64((divided - in_black) * inv_span, 0.0, 1.0)
		if math.abs(gamma - 1.0) > 1e-5 {
			v = math.pow(v, inv_gamma)
		}
		out_v := v * 255.0
		if has_mask {
			m := f64(mask[i]) / 255.0
			inv_m := 1.0 - m
			dst[off] = clamp_u8_val(f64(rgba[off]) * inv_m + out_v * m)
			dst[off + 1] = clamp_u8_val(f64(rgba[off + 1]) * inv_m + out_v * m)
			dst[off + 2] = clamp_u8_val(f64(rgba[off + 2]) * inv_m + out_v * m)
		} else {
			gv := clamp_u8_val(out_v)
			dst[off] = gv
			dst[off + 1] = gv
			dst[off + 2] = gv
		}
		dst[off + 3] = rgba[off + 3]
	}
	return dst
}
