// Scope: Unit tests for canonical signed tone contracts, desaturate modes, and scan cleanup.
// Targets: execute_image_ops_batch (tone.hsl, tone.balance, tone.desaturate, tone.scan_cleanup).
// Invariants: neutral 0.0 is exact no-op, -1.0 hsl is grayscale, desaturate modes match formulas, scan cleanup flattens lighting.
// Roofline: host-side deterministic RGBA batch execution checks with zero external fixtures.
module ops

import math

fn make_rgba_solid(w int, h int, r u8, g u8, b u8, a u8) []u8 {
	mut px := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		px[i * 4] = r
		px[i * 4 + 1] = g
		px[i * 4 + 2] = b
		px[i * 4 + 3] = a
	}
	return px
}

fn rgba_saturation(r u8, g u8, b u8) f64 {
	mx := math.max(f64(r), math.max(f64(g), f64(b)))
	mn := math.min(f64(r), math.min(f64(g), f64(b)))
	return mx - mn
}

fn test_tone_hsl_signed_saturation_contract() {
	src := make_rgba_solid(8, 8, 200, 100, 80, 222)
	// saturation: 0.0 is exact neutral.
	res_zero := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  8
		height: 8
		ops:    [ImageOpItem{ op: 'tone.hsl', params: { 'saturation': 0.0 } }]
	})
	assert res_zero.ok, res_zero.error_reason
	assert res_zero.rgba == src

	// saturation: -1.0 is grayscale (R == G == B), alpha preserved.
	res_gray := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  8
		height: 8
		ops:    [ImageOpItem{ op: 'tone.hsl', params: { 'saturation': -1.0 } }]
	})
	assert res_gray.ok, res_gray.error_reason
	assert res_gray.rgba[0] == res_gray.rgba[1] && res_gray.rgba[1] == res_gray.rgba[2]
	assert res_gray.rgba[3] == 222

	// saturation: +0.5 boosts saturation strictly above source.
	res_boost := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  8
		height: 8
		ops:    [ImageOpItem{ op: 'tone.hsl', params: { 'saturation': 0.5 } }]
	})
	assert res_boost.ok, res_boost.error_reason
	assert rgba_saturation(res_boost.rgba[0], res_boost.rgba[1], res_boost.rgba[2]) > rgba_saturation(src[0], src[1], src[2])
	assert res_boost.rgba[3] == 222
}

fn test_tone_balance_signed_contrast_contract() {
	w := 8
	h := 8
	mut src := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		v := if i % 2 == 0 { u8(90) } else { u8(165) }
		src[i * 4] = v
		src[i * 4 + 1] = v
		src[i * 4 + 2] = v
		src[i * 4 + 3] = 255
	}
	// contrast: 0.0 is exact neutral.
	res_zero := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [ImageOpItem{ op: 'tone.balance', params: { 'contrast': 0.0 } }]
	})
	assert res_zero.ok, res_zero.error_reason
	assert res_zero.rgba == src

	// contrast: +0.5 increases contrast (spread widens).
	res_hi := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [ImageOpItem{ op: 'tone.balance', params: { 'contrast': 0.5 } }]
	})
	assert res_hi.ok, res_hi.error_reason
	orig_spread := int(src[4]) - int(src[0])
	hi_spread := int(res_hi.rgba[4]) - int(res_hi.rgba[0])
	assert hi_spread > orig_spread, 'expected contrast +0.5 spread ${hi_spread} > ${orig_spread}'

	// contrast: -0.5 decreases contrast (spread narrows).
	res_lo := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [ImageOpItem{ op: 'tone.balance', params: { 'contrast': -0.5 } }]
	})
	assert res_lo.ok, res_lo.error_reason
	lo_spread := int(res_lo.rgba[4]) - int(res_lo.rgba[0])
	assert lo_spread < orig_spread, 'expected contrast -0.5 spread ${lo_spread} < ${orig_spread}'
}

fn test_tone_desaturate_modes_distinct() {
	// Pure green (0, 255, 0): luma=182, average=85, lightness=128.
	green := make_rgba_solid(4, 4, 0, 255, 0, 200)
	luma := execute_image_ops_batch(ImageOpBatchRequest{
		rgba: green, width: 4, height: 4,
		ops:  [ImageOpItem{ op: 'tone.desaturate', mode: 'luma' }]
	})
	avg := execute_image_ops_batch(ImageOpBatchRequest{
		rgba: green, width: 4, height: 4,
		ops:  [ImageOpItem{ op: 'tone.desaturate', mode: 'average' }]
	})
	lit := execute_image_ops_batch(ImageOpBatchRequest{
		rgba: green, width: 4, height: 4,
		ops:  [ImageOpItem{ op: 'tone.desaturate', mode: 'lightness' }]
	})
	assert luma.ok && avg.ok && lit.ok
	assert luma.rgba[0] >= 180 && luma.rgba[0] <= 185
	assert avg.rgba[0] == 85 && avg.rgba[1] == 85 && avg.rgba[2] == 85
	assert lit.rgba[0] >= 127 && lit.rgba[0] <= 128
	assert luma.rgba[0] != avg.rgba[0] && avg.rgba[0] != lit.rgba[0] && luma.rgba[0] != lit.rgba[0]
	assert avg.rgba[3] == 200 && lit.rgba[3] == 200

	// Pure blue (0, 0, 255): luma=18, average=85, lightness=128.
	blue := make_rgba_solid(4, 4, 0, 0, 255, 255)
	b_luma := execute_image_ops_batch(ImageOpBatchRequest{
		rgba: blue, width: 4, height: 4,
		ops:  [ImageOpItem{ op: 'tone.desaturate', mode: 'luma' }]
	})
	b_avg := execute_image_ops_batch(ImageOpBatchRequest{
		rgba: blue, width: 4, height: 4,
		ops:  [ImageOpItem{ op: 'tone.desaturate', mode: 'average' }]
	})
	b_lit := execute_image_ops_batch(ImageOpBatchRequest{
		rgba: blue, width: 4, height: 4,
		ops:  [ImageOpItem{ op: 'tone.desaturate', mode: 'lightness' }]
	})
	assert b_luma.ok && b_avg.ok && b_lit.ok
	assert b_luma.rgba[0] >= 17 && b_luma.rgba[0] <= 20
	assert b_avg.rgba[0] == 85
	assert b_lit.rgba[0] >= 127 && b_lit.rgba[0] <= 128

	// Unsupported mode rejected.
	bad := execute_image_ops_batch(ImageOpBatchRequest{
		rgba: blue, width: 4, height: 4,
		ops:  [ImageOpItem{ op: 'tone.desaturate', mode: 'bogus_mode' }]
	})
	assert !bad.ok
}

fn test_tone_scan_cleanup_evens_lighting_and_crushes_ink() {
	w := 256
	h := 64
	mut src := []u8{len: w * h * 4}
	// Paper ramps from shadowed gray (110) on the left to bright white (240) on the right,
	// with a thin dark ink line at y == 32.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			paper := 110 + (x * 130) / (w - 1)
			v := if y == 32 && x >= 24 && x < 232 { u8(paper / 4) } else { u8(paper) }
			off := (y * w + x) * 4
			src[off] = v
			src[off + 1] = v
			src[off + 2] = v
			src[off + 3] = 255
		}
	}
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [
			ImageOpItem{
				op:     'tone.scan_cleanup'
				mode:   'luma'
				params: {
					'blur_radius': 50.0
					'black_point': 0.45
					'white_point': 0.90
				}
			},
		]
	})
	assert res.ok, res.error_reason
	// Both left-shadowed paper and right-bright paper crush to pure white (255).
	assert res.rgba[(8 * w + 16) * 4] == 255
	assert res.rgba[(8 * w + 240) * 4] == 255
	// Ink stroke crushes to pure black (0).
	assert res.rgba[(32 * w + 48) * 4] == 0
	assert res.rgba[(32 * w + 208) * 4] == 0
}

fn test_tone_scan_cleanup_luma_preserves_yellow_pink_and_cleans_paper() {
	w := 128
	h := 64
	mut src := []u8{len: w * h * 4}
	// Off-white paper background (230, 226, 220), black ink bar, bright yellow stroke, bright pink stroke.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			mut r := u8(230)
			mut g := u8(226)
			mut b := u8(220)
			if y >= 14 && y <= 18 && x >= 16 && x < 112 {
				// Black ink stroke
				r, g, b = 30, 30, 30
			} else if y >= 30 && y <= 36 && x >= 16 && x < 112 {
				// Bright yellow stroke (high luma Y ~= 0.85, high chroma)
				r, g, b = 250, 225, 40
			} else if y >= 46 && y <= 52 && x >= 16 && x < 112 {
				// Bright pink stroke (moderate-high luma, high chroma)
				r, g, b = 245, 130, 185
			}
			off := (y * w + x) * 4
			src[off] = r
			src[off + 1] = g
			src[off + 2] = b
			src[off + 3] = 255
		}
	}
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [
			ImageOpItem{
				op:     'tone.scan_cleanup'
				mode:   'luma'
				params: {
					'blur_radius': 32.0
					'black_point': 0.45
					'white_point': 0.85
				}
			},
		]
	})
	assert res.ok, res.error_reason
	// Paper background cleans to near-pure white (>= 248 on all channels).
	paper_off := (4 * w + 64) * 4
	assert res.rgba[paper_off] >= 248
	assert res.rgba[paper_off + 1] >= 248
	assert res.rgba[paper_off + 2] >= 248
	// Black ink stays dark (<= 45 on all channels).
	ink_off := (16 * w + 64) * 4
	assert res.rgba[ink_off] <= 45
	assert res.rgba[ink_off + 1] <= 45
	assert res.rgba[ink_off + 2] <= 45
	// Yellow stroke stays strongly yellow (not washed out to white or collapsed to gray).
	yel_off := (33 * w + 64) * 4
	yr := int(res.rgba[yel_off])
	yg := int(res.rgba[yel_off + 1])
	yb := int(res.rgba[yel_off + 2])
	assert yr >= 220 && yg >= 190 && yb <= 90 && (yr - yb) >= 130, 'yellow washed out: (${yr},${yg},${yb})'
	// Pink stroke stays strongly pink (not washed out to white or collapsed to gray).
	pnk_off := (49 * w + 64) * 4
	pr := int(res.rgba[pnk_off])
	pg := int(res.rgba[pnk_off + 1])
	pb := int(res.rgba[pnk_off + 2])
	assert pr >= 210 && pg <= 165 && pb >= 150 && (pr - pg) >= 60, 'pink washed out: (${pr},${pg},${pb})'

	// Explicit monochrome ink mode outputs grayscale line art.
	res_ink := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [
			ImageOpItem{
				op:     'tone.scan_cleanup'
				mode:   'ink'
				params: {
					'blur_radius': 32.0
					'black_point': 0.45
					'white_point': 0.85
				}
			},
		]
	})
	assert res_ink.ok, res_ink.error_reason
	for i := 0; i < res_ink.rgba.len; i += 4 {
		assert res_ink.rgba[i] == res_ink.rgba[i + 1] && res_ink.rgba[i + 1] == res_ink.rgba[i + 2]
	}
	assert res_ink.rgba[paper_off] >= 248
	assert res_ink.rgba[ink_off] <= 45

	// Invalid mode fails closed.
	bad := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [ImageOpItem{ op: 'tone.scan_cleanup', mode: 'bogus_mode' }]
	})
	assert !bad.ok
}

fn test_build_affine_inv_h_exact_flip_center() {
	w := 10
	h := 6
	inv_h := build_affine_inv_h({ 'flip_h': 1.0, 'flip_v': 1.0 }, w, h)!
	// x=0 must map to x=w-1=9, x=9 to x=0, y=0 to y=h-1=5, y=5 to y=0.
	sx0 := inv_h[0] * 0.0 + inv_h[2]
	sx9 := inv_h[0] * f32(w - 1) + inv_h[2]
	sy0 := inv_h[4] * 0.0 + inv_h[5]
	sy5 := inv_h[4] * f32(h - 1) + inv_h[5]
	assert math.abs(f64(sx0) - f64(w - 1)) < 1e-4
	assert math.abs(f64(sx9)) < 1e-4
	assert math.abs(f64(sy0) - f64(h - 1)) < 1e-4
	assert math.abs(f64(sy5)) < 1e-4
}

fn test_exec_sel_op_invert_all_ops_no_double_invert() {
	w := 4
	h := 4
	rgba := make_rgba_solid(w, h, 255, 0, 0, 255)
	noop_subject := fn (_ []u8, _ int, _ int) ![]u8 {
		return error('unused')
	}
	// sel.shape with invert: true inverts the rect mask once.
	m_rect := exec_sel_op('sel.shape', &ImageOpItem{
		op:     'sel.shape'
		mode:   'rect'
		params: { 'x': 0.0, 'y': 0.0, 'w': 0.5, 'h': 1.0 }
	}, rgba, []u8{}, w, h, noop_subject)!
	m_inv := exec_sel_op('sel.shape', &ImageOpItem{
		op:     'sel.shape'
		mode:   'rect'
		params: { 'x': 0.0, 'y': 0.0, 'w': 0.5, 'h': 1.0 }
		invert: true
	}, rgba, []u8{}, w, h, noop_subject)!
	for i := 0; i < w * h; i++ {
		assert int(m_rect[i]) + int(m_inv[i]) == 255
	}
	// sel.color_range with invert: true must NOT double-invert.
	m_cr := exec_sel_op('sel.color_range', &ImageOpItem{
		op:     'sel.color_range'
		color:  [f32(255), 0, 0, 255]!
		params: { 'tolerance': 10.0, 'fuzziness': 0.0 }
		invert: true
	}, rgba, []u8{}, w, h, noop_subject)!
	assert m_cr[0] == 0, 'expected inverted color_range match to be 0, got ${m_cr[0]}'
}

fn test_build_curve_lut_256_ignores_nan_and_inf() {
	pts := [
		f32(0.0), 0.0,
		f32(math.inf(1)), 0.5,
		f32(math.inf(-1)), 0.5,
		f32(math.nan()), 0.5,
		f32(1.0), 1.0,
	]
	lut := build_curve_lut_256(pts)
	// +Inf/-Inf/NaN must not poison scale factor to 1/255; endpoint 1.0 stays normalized.
	assert lut[0] == 0
	assert lut[255] == 255
	assert lut[128] >= 120 && lut[128] <= 136

	// Normalized 0..1 curve (max_c <= 1.5) keeps scale 1.0 and bends midpoint upward.
	lut_norm := build_curve_lut_256([f32(0.0), 0.0, 0.5, 0.8, 1.0, 1.0])
	assert lut_norm[0] == 0
	assert lut_norm[128] >= 200 && lut_norm[128] <= 208
	assert lut_norm[255] == 255

	// 0..255 curve (max_c > 1.5) scales by 1/255.0 so (128, 200) maps near 200.
	lut_u8 := build_curve_lut_256([f32(0.0), 0.0, 128.0, 200.0, 255.0, 255.0])
	assert lut_u8[0] == 0
	assert lut_u8[128] >= 196 && lut_u8[128] <= 204
	assert lut_u8[255] == 255
}

fn test_fritsch_carlson_limit_pair_no_overflow_and_parity() {
	// Extreme ratios a = b = 1e160 (> 1e154) must land on radius 3.0 instead of overflowing to 0.
	expected_diag := 3.0 / math.sqrt(2.0)
	r0, r1 := fritsch_carlson_limit_pair(1e160, 1e160, 1.0)
	assert math.is_finite(r0) && math.is_finite(r1)
	assert math.abs(r0 - expected_diag) < 1e-12
	assert math.abs(r1 - expected_diag) < 1e-12
	assert math.abs(math.sqrt(r0 * r0 + r1 * r1) - 3.0) < 1e-12

	// Small slope di producing ratio a = b = 1e160 and near-f64_max ratios (1e308).
	di_small := 1e-11
	s0, s1 := fritsch_carlson_limit_pair(1e149, 1e149, di_small)
	assert math.abs((s0 / di_small) - expected_diag) < 1e-12
	assert math.abs((s1 / di_small) - expected_diag) < 1e-12
	o0, o1 := fritsch_carlson_limit_pair(1e308, 1e308, di_small)
	assert math.abs((o0 / di_small) - expected_diag) < 1e-12
	assert math.abs((o1 / di_small) - expected_diag) < 1e-12
	// Overflowing ratio with negative di preserves mi/mi1 signs (no sign flip).
	no0, no1 := fritsch_carlson_limit_pair(-1e308, -1e308, -di_small)
	assert no0 < 0.0 && no1 < 0.0
	assert math.abs((no0 / -di_small) - expected_diag) < 1e-12
	assert math.abs((no1 / -di_small) - expected_diag) < 1e-12
	mo0, mo1 := fritsch_carlson_limit_pair(1e308, -1e308, -di_small)
	assert mo0 > 0.0 && mo1 < 0.0
	assert math.abs((mo0 / -di_small) + expected_diag) < 1e-12
	assert math.abs((mo1 / -di_small) - expected_diag) < 1e-12
	// Non-finite inputs fail closed to (0.0, 0.0).
	nf0, nf1 := fritsch_carlson_limit_pair(math.nan(), 1.0, 1.0)
	assert nf0 == 0.0 && nf1 == 0.0
	ni0, ni1 := fritsch_carlson_limit_pair(1.0, math.inf(1), 1.0)
	assert ni0 == 0.0 && ni1 == 0.0
	nd0, nd1 := fritsch_carlson_limit_pair(1.0, 1.0, math.inf(-1))
	assert nd0 == 0.0 && nd1 == 0.0
	n0, n1 := fritsch_carlson_limit_pair(-2e160, -2e160, -2.0)
	assert math.abs((n0 / -2.0) - expected_diag) < 1e-12
	assert math.abs((n1 / -2.0) - expected_diag) < 1e-12

	// Ordinary inside/outside/boundary pairs match unscaled formula identically.
	in0, in1 := fritsch_carlson_limit_pair(2.0, 2.0, 1.0)
	assert in0 == 2.0 && in1 == 2.0
	b0, b1 := fritsch_carlson_limit_pair(3.0, 0.0, 1.0)
	assert b0 == 3.0 && b1 == 0.0
	u0, u1 := fritsch_carlson_limit_pair(5.0, 4.0, 2.0)
	tau := 3.0 / math.sqrt(2.5 * 2.5 + 2.0 * 2.0)
	assert math.abs(u0 - tau * 2.5 * 2.0) < 1e-14
	assert math.abs(u1 - tau * 2.0 * 2.0) < 1e-14
	// Tiny ratios and flat segments avoid underflow and division by zero.
	t0, t1 := fritsch_carlson_limit_pair(1e-200, 1e-200, 1.0)
	assert t0 == 1e-200 && t1 == 1e-200
	z0, z1 := fritsch_carlson_limit_pair(5.0, 5.0, 0.0)
	assert z0 == 0.0 && z1 == 0.0
}

fn test_crop_rgba_and_sel_explicit_pixel_vs_normalized() {
	w := 8
	h := 8
	mut rgba := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		rgba[i * 4] = u8(i)
		rgba[i * 4 + 3] = 255
	}
	sel := []u8{len: w * h, init: u8(255)}
	_, _, pw, ph := crop_rgba_and_sel(rgba, sel, w, h, {
		'x': 0.0, 'y': 0.0, 'w': 1.0, 'h': 1.0, 'pixel': 1.0
	})!
	assert pw == 1 && ph == 1
	_, _, nw, nh := crop_rgba_and_sel(rgba, sel, w, h, {
		'x': 0.0, 'y': 0.0, 'w': 1.0, 'h': 1.0, 'normalized': 1.0
	})!
	assert nw == w && nh == h
}

fn test_rasterize_shape_mask_x1y1x2y2_and_fail_closed() {
	w := 20
	h := 20
	// Rect with reversed x1,y1,x2,y2 normalizes to [2..6, 4..10] -> only that sub-region is 255.
	m_rect := rasterize_shape_mask(w, h, 'rect', {
		'x1': 0.3, 'y1': 0.5, 'x2': 0.1, 'y2': 0.2
	}, []f32{})!
	assert m_rect[5 * w + 3] == 255
	assert m_rect[0] == 0
	assert m_rect[19 * w + 19] == 0
	assert m_rect[10 * w + 10] == 0

	// Ellipse with x1,y1,x2,y2 in top-left quadrant does NOT select canvas center (10,10).
	m_ell := rasterize_shape_mask(w, h, 'ellipse', {
		'x1': 0.0, 'y1': 0.0, 'x2': 0.4, 'y2': 0.4
	}, []f32{})!
	assert m_ell[4 * w + 4] == 255
	assert m_ell[10 * w + 10] == 0
	assert m_ell[0] == 0

	// Missing coordinates must fail closed (never default to full image or centered ellipse).
	for mode in ['rect', 'rectangle', 'ellipse', 'circle'] {
		if _ := rasterize_shape_mask(w, h, mode, map[string]f64{}, []f32{}) {
			assert false, 'expected ${mode} with empty params to fail'
		}
	}
	if _ := rasterize_shape_mask(w, h, 'rect', { 'x': 0.1, 'y': 0.1 }, []f32{}) {
		assert false, 'expected rect missing w/h to fail'
	}
	if _ := rasterize_shape_mask(w, h, 'ellipse', { 'cx': 0.5, 'cy': 0.5 }, []f32{}) {
		assert false, 'expected ellipse missing radii to fail'
	}
}

fn test_sel_color_range_normalized_tolerance_matches_pixels() {
	w := 16
	h := 16
	mut rgba := make_rgba_solid(w, h, 20, 30, 200, 255)
	// Center 4x4 patch close to (200, 50, 50) within ~15% of 255 (~38).
	for y := 6; y < 10; y++ {
		for x := 6; x < 10; x++ {
			off := (y * w + x) * 4
			rgba[off] = 215
			rgba[off + 1] = 60
			rgba[off + 2] = 55
		}
	}
	noop_subject := fn (_ []u8, _ int, _ int) ![]u8 {
		return error('unused')
	}
	mask := exec_sel_op('sel.color_range', &ImageOpItem{
		op:     'sel.color_range'
		color:  [f32(200), 50, 50, 255]!
		params: { 'tolerance': 0.15, 'fuzziness': 0.0 }
	}, rgba, []u8{}, w, h, noop_subject)!
	assert mask[7 * w + 7] == 255, 'expected near-target pixel to match normalized tolerance 0.15'
	assert mask[0] == 0, 'expected distant background pixel to stay unselected'
}

fn test_sel_shape_pixel_coords_rect_and_polygon() {
	w := 64
	h := 64
	m_rect := rasterize_shape_mask(w, h, 'rect', {
		'x': 10.0, 'y': 10.0, 'w': 20.0, 'h': 20.0
	}, []f32{})!
	assert m_rect[15 * w + 15] == 255, 'expected inside rect pixel (15,15) to be selected'
	assert m_rect[0] == 0, 'expected outside rect pixel (0,0) to be unselected'
	assert m_rect[40 * w + 40] == 0, 'expected outside rect pixel (40,40) to be unselected'

	m_poly := rasterize_shape_mask(w, h, 'polygon', map[string]f64{}, [
		f32(10), 10,
		30, 10,
		30, 30,
		10, 30,
	])!
	assert m_poly[20 * w + 20] == 255, 'expected inside polygon pixel (20,20) to be selected'
	assert m_poly[2 * w + 2] == 0, 'expected outside polygon pixel (2,2) to be unselected'
	assert m_poly[50 * w + 50] == 0, 'expected outside polygon pixel (50,50) to be unselected'

	m_ell := rasterize_shape_mask(w, h, 'ellipse', {
		'cx': 32.0, 'cy': 32.0, 'rx': 10.0, 'ry': 10.0
	}, []f32{})!
	assert m_ell[32 * w + 32] == 255, 'expected inside ellipse center (32,32) to be selected'
	assert m_ell[5 * w + 5] == 0, 'expected outside ellipse corner (5,5) to be unselected'
}

fn test_xform_basic_mode_flip_h() {
	w := 8
	h := 4
	mut src := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := if x < w / 2 { u8(240) } else { u8(20) }
			off := (y * w + x) * 4
			src[off] = v
			src[off + 1] = v
			src[off + 2] = v
			src[off + 3] = 255
		}
	}
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [ImageOpItem{ op: 'xform.basic', mode: 'flip_h' }]
	})
	assert res.ok, res.error_reason
	// Left-bright / right-dark image must flip to left-dark / right-bright.
	assert res.rgba[(1 * w + 0) * 4] == 20
	assert res.rgba[(1 * w + 1) * 4] == 20
	assert res.rgba[(1 * w + (w - 2)) * 4] == 240
	assert res.rgba[(1 * w + (w - 1)) * 4] == 240
}

fn test_comp_refine_mask_preserves_rgba_and_updates_selection() {
	w := 16
	h := 16
	mut src := make_rgba_solid(w, h, 30, 60, 200, 255)
	mut sel := []u8{len: w * h, init: u8(0)}
	for y := 4; y < 12; y++ {
		for x := 4; x < 12; x++ {
			off := (y * w + x) * 4
			src[off] = 220
			src[off + 1] = 40
			src[off + 2] = 50
			sel[y * w + x] = 255
		}
	}
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      src
		selection: sel
		width:     w
		height:    h
		ops:       [
			ImageOpItem{
				op:            'comp.refine_mask'
				use_selection: true
				params:        { 'radius': 2.0, 'eps': 1e-3, 'subsample': 1.0 }
			},
		]
	})
	assert res.ok, res.error_reason
	assert res.rgba == src, 'comp.refine_mask must leave cur_rgba untouched'
	assert res.selection.len == w * h
	assert res.selection_active
	assert res.selection[8 * w + 8] > 200
	assert res.selection[0] < 55
}

fn test_canonical_server_op_schemas_registered() {
	assert is_canonical_server_op('tone.scan_cleanup')
	assert is_canonical_server_op('comp.clarity')
	assert is_canonical_server_op('comp.dehaze')
	assert is_canonical_server_op('comp.flatten_shadows')
	assert is_canonical_server_op('comp.adaptive_threshold')
	assert is_canonical_server_op('comp.freq_color_lock')
	assert is_canonical_server_op('comp.refine_mask')
	assert is_canonical_server_op('comp.over_linear')
	assert is_canonical_server_op('comp.pyramid_blend')
	assert is_canonical_server_op('comp.gradient_clone')
}

fn ops_pixel_diff_count(a []u8, b []u8, w int, h int, x_lo int, x_hi int) int {
	mut diff := 0
	for y := 0; y < h; y++ {
		for x := x_lo; x < x_hi; x++ {
			off := (y * w + x) * 4
			if a[off] != b[off] || a[off + 1] != b[off + 1] || a[off + 2] != b[off + 2]
				|| a[off + 3] != b[off + 3] {
				diff++
			}
		}
	}
	return diff
}

fn ops_count_selected(mask []u8) int {
	mut count := 0
	for v in mask {
		if v > 0 {
			count++
		}
	}
	return count
}

fn test_sel_bool_union_subtract_intersect() {
	w := 64
	h := 16
	src := make_rgba_solid(w, h, 128, 128, 128, 255)
	mut sel_left := []u8{len: w * h, init: u8(0)}
	mut mask_b := []u8{len: w * h, init: u8(0)}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if x < 32 {
				sel_left[y * w + x] = 255
			}
			if x >= 16 && x < 48 {
				mask_b[y * w + x] = 255
			}
		}
	}
	res_union := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      src
		selection: sel_left
		width:     w
		height:    h
		ops:       [ImageOpItem{ op: 'sel.bool', mode: 'union', mask_b: mask_b }]
	})
	assert res_union.ok && res_union.applied_count == 1, res_union.error_reason
	assert ops_count_selected(res_union.selection) == 48 * h
	assert math.abs(res_union.selection_coverage - 0.75) < 1e-6

	res_sub := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      src
		selection: sel_left
		width:     w
		height:    h
		ops:       [ImageOpItem{ op: 'sel.bool', mode: 'subtract', mask_b: mask_b }]
	})
	assert res_sub.ok && res_sub.applied_count == 1, res_sub.error_reason
	assert ops_count_selected(res_sub.selection) == 16 * h
	assert math.abs(res_sub.selection_coverage - 0.25) < 1e-6

	res_inter := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      src
		selection: sel_left
		width:     w
		height:    h
		ops:       [ImageOpItem{ op: 'sel.bool', mode: 'intersect', mask_b: mask_b }]
	})
	assert res_inter.ok && res_inter.applied_count == 1, res_inter.error_reason
	assert ops_count_selected(res_inter.selection) == 16 * h
	assert math.abs(res_inter.selection_coverage - 0.25) < 1e-6

	// Verify exact spatial regions for each boolean mode.
	assert res_union.selection[0] == 255 && res_union.selection[40] == 255
		&& res_union.selection[56] == 0
	assert res_sub.selection[8] == 255 && res_sub.selection[24] == 0
		&& res_sub.selection[40] == 0
	assert res_inter.selection[8] == 0 && res_inter.selection[24] == 255
		&& res_inter.selection[40] == 0
}

fn test_comp_ops_behavioral_and_mask_respect() {
	w := 32
	h := 32
	mut src := []u8{len: w * h * 4}
	mut src_semi := []u8{len: w * h * 4}
	mut ref_rgba := []u8{len: w * h * 4}
	mut mask := []u8{len: w * h, init: u8(0)}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			checker := if ((x / 2) + (y / 2)) % 2 == 0 { 45 } else { 0 }
			r := u8(clamp_u8_val(f64(30 + x * 5 + checker)))
			g := u8(clamp_u8_val(f64(25 + y * 5 + (checker / 2))))
			b := u8(clamp_u8_val(f64(80 + ((x + y) * 2) - checker)))
			src[off] = r
			src[off + 1] = g
			src[off + 2] = b
			src[off + 3] = 255
			src_semi[off] = r
			src_semi[off + 1] = g
			src_semi[off + 2] = b
			src_semi[off + 3] = 180
			ref_rgba[off] = u8(220 - y * 4)
			ref_rgba[off + 1] = u8(40 + x * 5)
			ref_rgba[off + 2] = u8(190 - x * 3)
			ref_rgba[off + 3] = 255
			if x < 16 {
				mask[y * w + x] = 255
			}
		}
	}

	struct CompOpCase {
		op_name      string
		use_semi     bool
		mask_blended bool
		item         ImageOpItem
	}
	cases := [
		CompOpCase{
			op_name:      'comp.clarity'
			mask_blended: true
			item:         ImageOpItem{
				op:            'comp.clarity'
				use_selection: true
				params:        { 'amount': 0.8, 'radius': 4.0 }
			}
		},
		CompOpCase{
			op_name:      'comp.dehaze'
			mask_blended: true
			item:         ImageOpItem{
				op:            'comp.dehaze'
				use_selection: true
				params:        { 'strength': 0.8, 'patch_radius': 3.0, 't0': 0.1 }
			}
		},
		CompOpCase{
			op_name:      'comp.flatten_shadows'
			mask_blended: true
			item:         ImageOpItem{
				op:            'comp.flatten_shadows'
				use_selection: true
				params:        { 'win_size': 9.0, 'black_clip': 0.02, 'white_clip': 0.98 }
			}
		},
		CompOpCase{
			op_name:      'comp.adaptive_threshold'
			mask_blended: true
			item:         ImageOpItem{
				op:            'comp.adaptive_threshold'
				use_selection: true
				params:        { 'win_size': 9.0, 'k': 0.15 }
			}
		},
		CompOpCase{
			op_name:      'comp.freq_color_lock'
			mask_blended: true
			item:         ImageOpItem{
				op:            'comp.freq_color_lock'
				use_selection: true
				mask_b:        ref_rgba
				params:        { 'levels': 4.0, 'strength': 1.0 }
			}
		},
		CompOpCase{
			op_name:      'comp.over_linear'
			use_semi:     true
			mask_blended: true
			item:         ImageOpItem{
				op:            'comp.over_linear'
				use_selection: true
				mask_b:        ref_rgba
			}
		},
		CompOpCase{
			op_name:      'comp.pyramid_blend'
			mask_blended: false
			item:         ImageOpItem{
				op:            'comp.pyramid_blend'
				use_selection: true
				mask_b:        ref_rgba
				params:        { 'levels': 4.0 }
			}
		},
		CompOpCase{
			op_name:      'comp.gradient_clone'
			mask_blended: false
			item:         ImageOpItem{
				op:            'comp.gradient_clone'
				use_selection: true
				mask_b:        ref_rgba
				params:        { 'coarse_iters': 40.0, 'fine_iters': 60.0 }
			}
		},
	]

	for tc in cases {
		input_rgba := if tc.use_semi { src_semi } else { src }
		res := execute_image_ops_batch(ImageOpBatchRequest{
			rgba:      input_rgba
			selection: mask
			width:     w
			height:    h
			ops:       [tc.item]
		})
		assert res.ok && res.applied_count == 1, '${tc.op_name}: ${res.error_reason}'
		assert res.rgba.len == w * h * 4, '${tc.op_name}: unexpected output len ${res.rgba.len}'
		if tc.mask_blended {
			in_diffs := ops_pixel_diff_count(input_rgba, res.rgba, w, h, 0, 16)
			out_diffs := ops_pixel_diff_count(input_rgba, res.rgba, w, h, 16, w)
			assert in_diffs > 0 && in_diffs <= 16 * h, '${tc.op_name}: expected masked pixels to change (got ${in_diffs} of ${16 * h})'
			assert out_diffs == 0, '${tc.op_name}: expected unmasked pixels (x >= 16) preserved verbatim, got ${out_diffs} diffs'
		} else {
			total_diffs := ops_pixel_diff_count(input_rgba, res.rgba, w, h, 0, w)
			assert total_diffs > 0 && total_diffs <= w * h, '${tc.op_name}: expected output pixels to change (got ${total_diffs} of ${w * h})'
		}
	}
}

fn test_sel_modify_border_ring_mask() {
	w := 32
	h := 32
	src := make_rgba_solid(w, h, 128, 128, 128, 255)
	mut sel := []u8{len: w * h, init: u8(0)}
	for y := 8; y < 24; y++ {
		for x := 8; x < 24; x++ {
			sel[y * w + x] = 255
		}
	}
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      src
		selection: sel
		width:     w
		height:    h
		ops:       [
			ImageOpItem{
				op:     'sel.modify'
				mode:   'border'
				params: { 'radius': 2.0 }
			},
		]
	})
	assert res.ok && res.applied_count == 1, res.error_reason
	assert res.selection_active
	assert res.selection.len == w * h
	// Far interior and far exterior of the [8..24) square must be 0.
	assert res.selection[16 * w + 16] == 0
	assert res.selection[0] == 0
	assert res.selection[31 * w + 31] == 0
	// Border ring spanning ±2 px around the edge must be selected (255).
	assert res.selection[16 * w + 7] == 255
	assert res.selection[16 * w + 8] == 255
	assert res.selection[16 * w + 23] == 255
	assert res.selection[16 * w + 24] == 255
	// Outer dilated square [6..26)^2 = 400 minus inner eroded square [10..22)^2 = 144 -> 256 px border ring.
	assert ops_count_selected(res.selection) == 256
}

fn test_param_f64_and_has_finite_param_guards() {
	m := {
		'nan':    math.nan()
		'posinf': math.inf(1)
		'neginf': math.inf(-1)
		'ok':     3.5
	}
	assert !has_finite_param(m, 'nan')
	assert !has_finite_param(m, 'posinf')
	assert !has_finite_param(m, 'neginf')
	assert !has_finite_param(m, 'missing')
	assert has_finite_param(m, 'ok')

	assert param_f64(m, 'nan', 9.25) == 9.25
	assert param_f64(m, 'posinf', 9.25) == 9.25
	assert param_f64(m, 'neginf', 9.25) == 9.25
	assert param_f64(m, 'missing', 9.25) == 9.25
	assert param_f64(m, 'ok', 9.25) == 3.5
}

fn test_tone_modes_and_mask_respect() {
	w := 32
	h := 16
	mut src := []u8{len: w * h * 4}
	mut mask := []u8{len: w * h, init: u8(0)}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			src[off] = u8(20 + x * 7)
			src[off + 1] = u8(30 + y * 13)
			src[off + 2] = u8(220 - x * 6)
			src[off + 3] = 255
			if x < 16 {
				mask[y * w + x] = 255
			}
		}
	}

	cases := [
		ImageOpItem{
			op:            'tone.balance'
			use_selection: true
			params:        {
				'shadows_r':    0.6
				'midtones_g':   -0.5
				'highlights_b': 0.5
			}
		},
		ImageOpItem{
			op:            'tone.hsl'
			use_selection: true
			params:        { 'vibrance': 0.7 }
		},
		ImageOpItem{
			op:            'tone.colorize'
			use_selection: true
			params:        { 'hue': 210.0, 'saturation': 0.6, 'lightness': 0.05 }
		},
		ImageOpItem{
			op:            'tone.quantize'
			use_selection: true
			params:        { 'levels': 4.0 }
		},
		ImageOpItem{
			op:            'tone.white_balance'
			use_selection: true
			params:        { 'temperature': 0.4, 'tint': -0.25 }
		},
		ImageOpItem{
			op:            'tone.shadow_highlight'
			use_selection: true
			params:        { 'shadows': 0.5, 'highlights': -0.4 }
		},
	]
	for item in cases {
		res := execute_image_ops_batch(ImageOpBatchRequest{
			rgba:      src
			selection: mask
			width:     w
			height:    h
			ops:       [item]
		})
		assert res.ok && res.applied_count == 1, '${item.op}: ${res.error_reason}'
		in_diffs := ops_pixel_diff_count(src, res.rgba, w, h, 0, 16)
		out_diffs := ops_pixel_diff_count(src, res.rgba, w, h, 16, w)
		assert in_diffs > 0 && in_diffs <= 16 * h, '${item.op}: expected masked pixels to change (got ${in_diffs} of ${16 * h})'
		assert out_diffs == 0, '${item.op}: expected unmasked pixels preserved verbatim, got ${out_diffs} diffs'
		if item.op == 'tone.quantize' {
			// Levels=4 produces only {0, 85, 170, 255} on masked pixels.
			for y := 0; y < h; y++ {
				for x := 0; x < 16; x++ {
					off := (y * w + x) * 4
					for c := 0; c < 3; c++ {
						v := res.rgba[off + c]
						assert v == 0 || v == 85 || v == 170 || v == 255, 'unexpected quantized value ${v}'
					}
				}
			}
		}
	}
}

fn test_blur_sharpen_mask_respect() {
	w := 32
	h := 32
	mut src := []u8{len: w * h * 4}
	mut mask := []u8{len: w * h, init: u8(0)}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			edge := if ((x / 4) + (y / 4)) % 2 == 0 { u8(220) } else { u8(35) }
			src[off] = edge
			src[off + 1] = u8(clamp_u8_val(f64(edge) * 0.7 + f64(x * 2)))
			src[off + 2] = u8(clamp_u8_val(f64(255 - edge) * 0.8))
			src[off + 3] = 255
			if x < 16 {
				mask[y * w + x] = 255
			}
		}
	}
	cases := [
		ImageOpItem{
			op:            'fx.sharpen'
			use_selection: true
			params:        { 'radius': 2.0, 'amount': 1.5, 'threshold': 0.0 }
		},
		ImageOpItem{
			op:            'fx.blur'
			mode:          'motion'
			use_selection: true
			params:        { 'radius': 3.0, 'angle_deg': 25.0 }
		},
		ImageOpItem{
			op:            'fx.blur'
			mode:          'surface'
			use_selection: true
			params:        { 'radius': 2.0, 'threshold': 30.0 }
		},
	]
	for item in cases {
		res := execute_image_ops_batch(ImageOpBatchRequest{
			rgba:      src
			selection: mask
			width:     w
			height:    h
			ops:       [item]
		})
		label := '${item.op}:${item.mode}'
		assert res.ok && res.applied_count == 1, '${label}: ${res.error_reason}'
		in_diffs := ops_pixel_diff_count(src, res.rgba, w, h, 0, 16)
		out_diffs := ops_pixel_diff_count(src, res.rgba, w, h, 16, w)
		assert in_diffs > 0 && in_diffs <= 16 * h, '${label}: expected masked pixels to change (got ${in_diffs} of ${16 * h})'
		assert out_diffs == 0, '${label}: expected unmasked pixels preserved verbatim, got ${out_diffs} diffs'
	}
}

fn test_clamp_f32_signed_zero_boundary() {
	neg_zero := f32(math.copysign(0.0, -1.0))
	got := clamp_f32(neg_zero, f32(0.0), f32(1.0))
	assert got == f32(0.0)
	assert (math.f32_bits(got) >> 31) == u32(1), 'expected -0.0 preservation when v == lo (+0.0)'
}
