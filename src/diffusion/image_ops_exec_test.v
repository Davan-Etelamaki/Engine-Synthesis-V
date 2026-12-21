// Scope: Unit tests for canonical signed tone contracts, desaturate modes, and scan cleanup.
// Targets: execute_image_ops_batch (tone.hsl, tone.balance, tone.desaturate, tone.scan_cleanup).
// Invariants: neutral 0.0 is exact no-op, -1.0 hsl is grayscale, desaturate modes match formulas, scan cleanup flattens lighting.
// Roofline: host-side deterministic RGBA batch execution checks with zero external fixtures.
module diffusion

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
	m_rect := exec_sel_op('sel.shape', ImageOpItem{
		op:     'sel.shape'
		mode:   'rect'
		params: { 'x': 0.0, 'y': 0.0, 'w': 0.5, 'h': 1.0 }
	}, rgba, []u8{}, w, h, noop_subject)!
	m_inv := exec_sel_op('sel.shape', ImageOpItem{
		op:     'sel.shape'
		mode:   'rect'
		params: { 'x': 0.0, 'y': 0.0, 'w': 0.5, 'h': 1.0 }
		invert: true
	}, rgba, []u8{}, w, h, noop_subject)!
	for i := 0; i < w * h; i++ {
		assert int(m_rect[i]) + int(m_inv[i]) == 255
	}
	// sel.color_range with invert: true must NOT double-invert.
	m_cr := exec_sel_op('sel.color_range', ImageOpItem{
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
		f32(math.nan()), 0.5,
		f32(1.0), 1.0,
	]
	lut := build_curve_lut_256(pts)
	// +Inf must not poison scale factor to 1/255; endpoint 1.0 stays normalized.
	assert lut[0] == 0
	assert lut[255] == 255
	assert lut[128] >= 120 && lut[128] <= 136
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
