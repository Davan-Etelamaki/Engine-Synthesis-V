// Scope: Unit tests for linear-light compositing, frequency lock, edge-aware mask, pyramid blend,
// gradient-domain clone, integral shadow flattening, adaptive threshold, clarity, and dehaze.
// Targets: composite_over_premul_linear, apply_frequency_color_lock, refine_mask_edge_aware,
// pyramid_blend_rgba, gradient_domain_clone, flatten_shadows_integral, apply_adaptive_threshold_integral,
// apply_clarity, apply_dehaze.
// Invariants: IEC sRGB round-trip, boundary clamping, neutral-parameter identity, and dimension guards.
module imaging

import math
import diffusion.core

fn make_solid_img(w int, h int, ch int, r u8, g u8, b u8, a u8) core.DecodedPixels {
	mut px := []u8{len: w * h * ch}
	for i := 0; i < w * h; i++ {
		off := i * ch
		if ch == 1 {
			px[off] = r
		} else {
			px[off] = r
			px[off + 1] = g
			px[off + 2] = b
			if ch == 4 {
				px[off + 3] = a
			}
		}
	}
	return core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: ch
		mime:     'image/png'
	}
}

fn test_srgb_linear_roundtrip_and_guards() {
	mut max_err := 0.0
	for i := 0; i <= 1000; i++ {
		s := f32(i) / 1000.0
		l := srgb_to_linear_f32(s)
		back := linear_to_srgb_f32(l)
		err := math.abs(f64(back - s))
		if err > max_err {
			max_err = err
		}
	}
	assert max_err < 1e-5
	assert srgb_to_linear_f32(f32(math.nan())) == 0.0
	assert linear_to_srgb_f32(f32(math.nan())) == 0.0
	assert srgb_to_linear_f32(-0.5) == 0.0
	assert srgb_to_linear_f32(2.0) == 1.0
	assert linear_to_srgb_f32(-1.0) == 0.0
	assert linear_to_srgb_f32(3.0) == 1.0
}

fn test_composite_over_premul_linear() {
	fg_opaque := make_solid_img(4, 4, 4, 200, 100, 50, 255)
	bg := make_solid_img(4, 4, 4, 20, 40, 80, 255)
	out_op := composite_over_premul_linear(&fg_opaque, &bg)!
	assert out_op.channels == 4
	assert out_op.pixels[0] == 200 && out_op.pixels[1] == 100 && out_op.pixels[2] == 50
		&& out_op.pixels[3] == 255

	fg_clear := make_solid_img(4, 4, 4, 255, 0, 0, 0)
	out_cl := composite_over_premul_linear(&fg_clear, &bg)!
	assert out_cl.pixels[0] == 20 && out_cl.pixels[1] == 40 && out_cl.pixels[2] == 80
		&& out_cl.pixels[3] == 255

	// Both zero alpha must avoid division-by-zero and stay zero.
	bg_clear := make_solid_img(4, 4, 4, 10, 20, 30, 0)
	out_zz := composite_over_premul_linear(&fg_clear, &bg_clear)!
	assert out_zz.pixels[0] == 0 && out_zz.pixels[1] == 0 && out_zz.pixels[2] == 0
		&& out_zz.pixels[3] == 0

	// Half-alpha white over black in linear light must be brighter than 128 sRGB.
	fg_half := make_solid_img(2, 2, 4, 255, 255, 255, 128)
	bg_blk := make_solid_img(2, 2, 4, 0, 0, 0, 255)
	out_half := composite_over_premul_linear(&fg_half, &bg_blk)!
	assert out_half.pixels[0] > 180 && out_half.pixels[0] < 195
	assert out_half.pixels[3] == 255
}

fn test_frequency_color_lock_telescoping_and_transfer() {
	w := 32
	h := 32
	mut det_px := []u8{len: w * h * 4}
	mut plane := []f32{len: w * h}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := y * w + x
			// High-frequency checkerboard around mid gray.
			v := if ((x + y) & 1) == 0 { u8(160) } else { u8(96) }
			det_px[idx * 4] = v
			det_px[idx * 4 + 1] = v
			det_px[idx * 4 + 2] = v
			det_px[idx * 4 + 3] = 220
			plane[idx] = f32(v) / 255.0
		}
	}
	// Telescoping identity: H + L == I.
	low := atrous_lowpass_plane(plane, w, h, 5)
	mut max_err := 0.0
	for i := 0; i < w * h; i++ {
		high := plane[i] - low[i]
		recon := high + low[i]
		assert !math.is_nan(f64(low[i])) && !math.is_inf(f64(low[i]), 0)
		err := math.abs(f64(recon - plane[i]))
		if err > max_err {
			max_err = err
		}
	}
	assert max_err < 1e-6

	detail := core.DecodedPixels{
		pixels:   det_px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	// Strength 0 must return exact detail image.
	ref_warm := make_solid_img(w, h, 4, 220, 120, 40, 255)
	zero_out := apply_frequency_color_lock(&detail, &ref_warm, 5, 0.0)!
	assert zero_out.pixels == detail.pixels

	// Strength 1 transfers warm low-frequency color while preserving checkerboard contrast.
	locked := apply_frequency_color_lock(&detail, &ref_warm, 5, 1.0)!
	assert locked.pixels[3] == 220
	r0 := int(locked.pixels[0])
	r1 := int(locked.pixels[4])
	b0 := int(locked.pixels[2])
	assert r0 > b0 + 40
	assert math.abs(f64(r0 - r1)) > 20
}

fn test_refine_mask_edge_aware_preserves_step_and_smooths_flat() {
	w := 48
	h := 32
	mut guide_px := []u8{len: w * h * 4}
	mut mask_px := []u8{len: w * h}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := y * w + x
			is_right := x >= w / 2
			gv := if is_right { u8(230) } else { u8(25) }
			guide_px[idx * 4] = gv
			guide_px[idx * 4 + 1] = gv
			guide_px[idx * 4 + 2] = gv
			guide_px[idx * 4 + 3] = 255
			// Noisy coarse mask aligned loosely with the guide edge.
			noise := if ((x * 7 + y * 13) & 1) == 0 { 18 } else { -18 }
			base := if is_right { 220 } else { 35 }
			mut mv := base + noise
			if mv < 0 {
				mv = 0
			}
			if mv > 255 {
				mv = 255
			}
			mask_px[idx] = u8(mv)
		}
	}
	guide := core.DecodedPixels{
		pixels:   guide_px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	coarse := core.DecodedPixels{
		pixels:   mask_px
		width:    w
		height:   h
		channels: 1
		mime:     'image/png'
	}
	for sub in [1, 2] {
		refined := refine_mask_edge_aware(&guide, &coarse, 6, 1e-3, sub)!
		assert refined.channels == 1
		// Sharp step edge preserved across x = w/2.
		left_edge := int(refined.pixels[16 * w + (w / 2 - 1)])
		right_edge := int(refined.pixels[16 * w + (w / 2)])
		assert right_edge - left_edge > 120
		// Flat region noise reduced vs coarse input.
		mut coarse_var := 0.0
		mut ref_var := 0.0
		mut cnt := 0
		for y := 6; y < h - 6; y++ {
			for x := 6; x < w / 2 - 6; x++ {
				idx := y * w + x
				coarse_var += math.abs(f64(int(coarse.pixels[idx]) - 35))
				ref_var += math.abs(f64(int(refined.pixels[idx]) - 35))
				cnt++
			}
		}
		assert cnt > 0
		assert ref_var < coarse_var
	}
}

fn test_pyramid_blend_identity_seam_and_small_fallback() {
	// Odd dimensions verify odd-dim tracking across pyramid levels.
	w := 17
	h := 19
	a := make_solid_img(w, h, 4, 220, 40, 40, 255)
	b := make_solid_img(w, h, 4, 30, 80, 210, 255)
	m_zero := make_solid_img(w, h, 1, 0, 0, 0, 0)
	m_one := make_solid_img(w, h, 1, 255, 255, 255, 0)

	out_b := pyramid_blend_rgba(&a, &b, &m_zero, 5)!
	out_a := pyramid_blend_rgba(&a, &b, &m_one, 5)!
	for i := 0; i < w * h * 4; i++ {
		assert math.abs(f64(int(out_b.pixels[i]) - int(b.pixels[i]))) <= 1
		assert math.abs(f64(int(out_a.pixels[i]) - int(a.pixels[i]))) <= 1
	}

	// Step mask produces a smooth mid-seam transition between left (b) and right (a).
	mut m_step_px := []u8{len: w * h}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			m_step_px[y * w + x] = if x >= w / 2 { u8(255) } else { u8(0) }
		}
	}
	m_step := core.DecodedPixels{
		pixels:   m_step_px
		width:    w
		height:   h
		channels: 1
		mime:     'image/png'
	}
	seam := pyramid_blend_rgba(&a, &b, &m_step, 4)!
	r_far_left := int(seam.pixels[(9 * w + 1) * 4])
	r_mid := int(seam.pixels[(9 * w + w / 2) * 4])
	r_far_right := int(seam.pixels[(9 * w + w - 2) * 4])
	assert r_far_left < r_mid && r_mid < r_far_right

	// Small image (<8px) fallback blends directly.
	sa := make_solid_img(6, 6, 4, 200, 0, 0, 255)
	sb := make_solid_img(6, 6, 4, 0, 0, 200, 255)
	sm := make_solid_img(6, 6, 1, 255, 0, 0, 0)
	s_out := pyramid_blend_rgba(&sa, &sb, &sm, 4)!
	assert s_out.pixels[0] == 200 && s_out.pixels[2] == 0
}

fn test_gradient_domain_clone_constant_boundary_and_mixed() {
	w := 32
	h := 32
	dst := make_solid_img(w, h, 4, 100, 140, 180, 255)
	src := make_solid_img(w, h, 4, 240, 20, 20, 255)
	mut mask_px := []u8{len: w * h}
	for y := 8; y < 24; y++ {
		for x := 8; x < 24; x++ {
			mask_px[y * w + x] = 255
		}
	}
	mask := core.DecodedPixels{
		pixels:   mask_px
		width:    w
		height:   h
		channels: 1
		mime:     'image/png'
	}
	// Constant src inside mask over constant dst has zero divergence -> interior matches dst.
	cloned := gradient_domain_clone(&src, &dst, &mask, false, 200, 400)!
	assert cloned.pixels[(16 * w + 16) * 4] == 100
	assert cloned.pixels[(16 * w + 16) * 4 + 1] == 140
	assert cloned.pixels[(16 * w + 16) * 4 + 2] == 180
	// Outside mask remains exact dst.
	assert cloned.pixels[(2 * w + 2) * 4] == 100
	assert cloned.pixels[(7 * w + 16) * 4] == 100

	// Mixed gradient mode runs cleanly with strong background gradient.
	mut dst_grad_px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := u8(core.clamp_u8_f64(f64(x) * 7.0))
			off := (y * w + x) * 4
			dst_grad_px[off] = v
			dst_grad_px[off + 1] = v
			dst_grad_px[off + 2] = v
			dst_grad_px[off + 3] = 255
		}
	}
	dst_grad := core.DecodedPixels{
		pixels:   dst_grad_px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	mixed := gradient_domain_clone(&src, &dst_grad, &mask, true, 150, 300)!
	// Stronger dst horizontal gradient should survive inside the mask.
	assert int(mixed.pixels[(16 * w + 20) * 4]) > int(mixed.pixels[(16 * w + 10) * 4]) + 30

	// Empty mask returns exact copy of dst.
	empty_m := make_solid_img(w, h, 1, 0, 0, 0, 0)
	noop := gradient_domain_clone(&src, &dst, &empty_m, false, 10, 10)!
	assert noop.pixels == dst.pixels
}

fn test_flatten_shadows_integral_levels_uneven_lighting() {
	w := 64
	h := 32
	mut px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			// Synthetic smooth ramp from dark (60) to bright (220).
			v := u8(60 + (160 * x) / (w - 1))
			off := (y * w + x) * 4
			px[off] = v
			px[off + 1] = v
			px[off + 2] = v
			px[off + 3] = 255
		}
	}
	img := core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	flat := flatten_shadows_integral(&img, 15, 0.0, 1.0)!
	orig_diff := math.abs(f64(int(img.pixels[(16 * w + 55) * 4]) - int(img.pixels[(16 * w + 8) * 4])))
	flat_diff := math.abs(f64(int(flat.pixels[(16 * w + 55) * 4]) - int(flat.pixels[(16 * w + 8) * 4])))
	assert flat_diff < orig_diff * 0.2
}

fn test_adaptive_threshold_integral_extracts_dark_stroke() {
	w := 64
	h := 32
	mut px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			// Uneven background from 90 (left) to 230 (right).
			mut v := 90 + (140 * x) / (w - 1)
			// Dark vertical stroke in dark half and bright half.
			if x == 16 || x == 48 {
				v = v / 3
			}
			off := (y * w + x) * 4
			px[off] = u8(v)
			px[off + 1] = u8(v)
			px[off + 2] = u8(v)
			px[off + 3] = 255
		}
	}
	img := core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	ratio := apply_adaptive_threshold_integral(&img, 15, 0.15, false, false)!
	assert ratio.pixels[(16 * w + 16) * 4] == 0
	assert ratio.pixels[(16 * w + 48) * 4] == 0
	assert ratio.pixels[(16 * w + 8) * 4] == 255
	assert ratio.pixels[(16 * w + 56) * 4] == 255

	ratio_inv := apply_adaptive_threshold_integral(&img, 15, 0.15, false, true)!
	assert ratio_inv.pixels[(16 * w + 16) * 4] == 255
	assert ratio_inv.pixels[(16 * w + 8) * 4] == 0

	var_out := apply_adaptive_threshold_integral(&img, 15, 0.2, true, false)!
	assert var_out.pixels[(16 * w + 16) * 4] == 0
	assert var_out.pixels[(16 * w + 48) * 4] == 0
}

fn test_clarity_and_dehaze_neutral_and_active() {
	w := 32
	h := 32
	mut px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			// Midtone checkerboard with moderate contrast.
			v := if ((x / 2 + y / 2) & 1) == 0 { u8(140) } else { u8(110) }
			px[off] = v
			px[off + 1] = v
			px[off + 2] = v
			px[off + 3] = 255
		}
	}
	img := core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	cl_zero := apply_clarity(&img, 0.0, 4)!
	assert cl_zero.pixels == img.pixels
	cl_pos := apply_clarity(&img, 1.0, 4)!
	orig_c := int(img.pixels[0]) - int(img.pixels[8])
	new_c := int(cl_pos.pixels[0]) - int(cl_pos.pixels[8])
	assert new_c > orig_c

	// Dehaze neutral at strength=0.
	dh_zero := apply_dehaze(&img, 0.0, 5, 0.1)!
	assert dh_zero.pixels == img.pixels

	// Synthetic hazy scene: mix dark foreground and bright sky with airlight 230.
	mut hazy_px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			if y < 6 {
				hazy_px[off] = 230
				hazy_px[off + 1] = 230
				hazy_px[off + 2] = 230
			} else {
				base := if (x & 4) == 0 { 130 } else { 190 }
				hazy_px[off] = u8(base)
				hazy_px[off + 1] = u8(base)
				hazy_px[off + 2] = u8(base)
			}
			hazy_px[off + 3] = 255
		}
	}
	hazy := core.DecodedPixels{
		pixels:   hazy_px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	dh_out := apply_dehaze(&hazy, 0.9, 3, 0.1)!
	// Foreground darker patch should darken under dehaze (increasing contrast against airlight).
	assert dh_out.pixels[(20 * w + 0) * 4] < hazy.pixels[(20 * w + 0) * 4]
}

fn test_compositing_helpers_validation_and_piecewise_srgb() {
	// validate_mask_img error branches: invalid dims, unsupported channels=2/5, length mismatch.
	bad_masks := [
		core.DecodedPixels{
			pixels:   []u8{}
			width:    0
			height:   4
			channels: 1
		},
		core.DecodedPixels{
			pixels:   []u8{}
			width:    4
			height:   8193
			channels: 1
		},
		core.DecodedPixels{
			pixels:   []u8{len: 8}
			width:    2
			height:   2
			channels: 2
		},
		core.DecodedPixels{
			pixels:   []u8{len: 20}
			width:    2
			height:   2
			channels: 5
		},
		core.DecodedPixels{
			pixels:   []u8{len: 3}
			width:    2
			height:   2
			channels: 1
		},
	]
	for i, bad in bad_masks {
		mut failed := false
		validate_mask_img(&bad, 'mask_edge') or { failed = true }
		assert failed, 'validate_mask_img must reject bad_masks[${i}]'
	}

	// require_same_dims detects width and height mismatches.
	a44 := make_solid_img(4, 4, 3, 10, 20, 30, 255)
	a54 := make_solid_img(5, 4, 3, 10, 20, 30, 255)
	a45 := make_solid_img(4, 5, 3, 10, 20, 30, 255)
	mut w_fail := false
	require_same_dims(&a44, &a54, 'dims') or { w_fail = true }
	assert w_fail
	mut h_fail := false
	require_same_dims(&a44, &a45, 'dims') or { h_fail = true }
	assert h_fail

	// mirror_coord and clamp_coord boundaries including multi-wrap and limit <= 1.
	assert mirror_coord(-5, 1) == 0
	assert mirror_coord(3, 0) == 0
	assert mirror_coord(-1, 4) == 0
	assert mirror_coord(-2, 4) == 1
	assert mirror_coord(4, 4) == 3
	assert mirror_coord(8, 4) == 0
	assert mirror_coord(11, 4) == 3
	assert clamp_coord(-3, 5) == 0
	assert clamp_coord(2, 5) == 2
	assert clamp_coord(5, 5) == 4

	// clamp_f32_01 and clamp_f64_01 guards.
	assert clamp_f32_01(f32(math.nan())) == 0.0
	assert clamp_f32_01(-0.2) == 0.0
	assert clamp_f32_01(0.25) == f32(0.25)
	assert clamp_f32_01(1.5) == 1.0
	assert clamp_f64_01(math.nan()) == 0.0
	assert clamp_f64_01(-0.2) == 0.0
	assert clamp_f64_01(0.75) == 0.75
	assert clamp_f64_01(1.5) == 1.0

	// Piecewise IEC 61966-2-1 threshold points on both sides of 0.04045 and 0.0031308.
	assert math.abs(f64(srgb_to_linear_f32(0.04045) - f32(0.04045 / 12.92))) < 1e-6
	assert srgb_to_linear_f32(0.04046) > srgb_to_linear_f32(0.04045)
	assert math.abs(f64(linear_to_srgb_f32(0.0031308) - f32(0.0031308 * 12.92))) < 1e-6
	assert linear_to_srgb_f32(0.0031309) > linear_to_srgb_f32(0.0031308)

	// read_mask_f32 handles 1-ch, 3-ch RGB luma, and 4-ch RGBA luma (ignoring alpha=0).
	m1 := make_solid_img(2, 2, 1, 128, 0, 0, 0)
	m3 := make_solid_img(2, 2, 3, 255, 0, 0, 0)
	m4 := make_solid_img(2, 2, 4, 0, 255, 0, 0)
	assert math.abs(f64(read_mask_f32(&m1, 0)) - 128.0 / 255.0) < 1e-5
	assert math.abs(f64(read_mask_f32(&m3, 0)) - 0.2126) < 1e-5
	assert math.abs(f64(read_mask_f32(&m4, 0)) - 0.7152) < 1e-5
}

fn test_composite_freq_lock_and_refine_mask_edge_branches() {
	// 3-ch RGB over 3-ch RGB treats both as opaque alpha=1.
	fg3 := make_solid_img(4, 4, 3, 180, 90, 45, 255)
	bg3 := make_solid_img(4, 4, 3, 10, 20, 30, 255)
	comp3 := composite_over_premul_linear(&fg3, &bg3) or { panic(err) }
	assert comp3.channels == 4
	assert comp3.pixels[0..4] == [u8(180), 90, 45, 255]

	// 4-ch half-alpha over 3-ch RGB blends cleanly and outputs alpha=255.
	fg4 := make_solid_img(4, 4, 4, 255, 255, 255, 128)
	comp43 := composite_over_premul_linear(&fg4, &bg3) or { panic(err) }
	assert comp43.pixels[0] > 180 && comp43.pixels[3] == 255

	mismatch := make_solid_img(5, 4, 3, 0, 0, 0, 255)
	if _ := composite_over_premul_linear(&fg3, &mismatch) {
		assert false, 'dimension mismatch must fail'
	}

	// apply_frequency_color_lock clamps levels <= 0 / > 10 and strength < 0 / > 1 / NaN, plus 3-ch RGB.
	warm := make_solid_img(8, 8, 3, 220, 110, 40, 255)
	cool := make_solid_img(8, 8, 3, 40, 80, 200, 255)
	fl_zero := apply_frequency_color_lock(&cool, &warm, 0, -1.0) or { panic(err) }
	assert fl_zero.pixels == cool.pixels
	fl_nan := apply_frequency_color_lock(&cool, &warm, -3, f32(math.nan())) or { panic(err) }
	assert fl_nan.pixels == cool.pixels
	fl_hi := apply_frequency_color_lock(&cool, &warm, 12, 2.0) or { panic(err) }
	assert fl_hi.channels == 3
	assert fl_hi.pixels[0] > cool.pixels[0] + 100
	if _ := apply_frequency_color_lock(&cool, &mismatch, 3, 0.5) {
		assert false, 'freq lock dim mismatch must fail'
	}

	// box_mean_f64 radius=0 clone and radius > w full-window average.
	vals := [1.0, 2.0, 3.0, 4.0]
	assert box_mean_f64(vals, 4, 1, 0) == vals
	bm_big := box_mean_f64(vals, 4, 1, 10)
	for v in bm_big {
		assert math.abs(v - 2.5) < 1e-12
	}

	// refine_mask_edge_aware with 3-ch and 4-ch masks, flat guide (var_i==0), odd dims, and clamped params.
	gw := 33
	gh := 29
	flat_g := make_solid_img(gw, gh, 3, 120, 120, 120, 255)
	m3 := make_solid_img(gw, gh, 3, 100, 100, 100, 255)
	r3 := refine_mask_edge_aware(&flat_g, &m3, 0, -1.0, 0) or { panic(err) }
	assert r3.channels == 3
	assert math.abs(f64(int(r3.pixels[0]) - 100)) <= 1

	m4 := make_solid_img(gw, gh, 4, 150, 150, 150, 64)
	r4 := refine_mask_edge_aware(&flat_g, &m4, 200, 0.0, 12) or { panic(err) }
	assert r4.channels == 4
	assert math.abs(f64(int(r4.pixels[0]) - 150)) <= 1
	assert r4.pixels[3] == 255

	if _ := refine_mask_edge_aware(&flat_g, &mismatch, 4, 1e-3, 1) {
		assert false, 'refine_mask dim mismatch must fail'
	}
	if _ := refine_mask_edge_aware(&flat_g, &m3, 4, f32(math.nan()), 1) {
		assert false, 'refine_mask NaN eps must fail'
	}
	if _ := refine_mask_edge_aware(&flat_g, &m3, 4, f32(math.inf(1)), 1) {
		assert false, 'refine_mask +Inf eps must fail'
	}
	if _ := refine_mask_edge_aware(&flat_g, &m3, 4, f32(math.inf(-1)), 1) {
		assert false, 'refine_mask -Inf eps must fail'
	}
}

fn test_pyramid_blend_and_gradient_clone_edge_branches() {
	// Pyramid blend: RGB inputs, levels <= 0 / > 10, small w < 8 and h < 8 fallbacks, dim mismatch.
	a3 := make_solid_img(12, 12, 3, 220, 40, 20, 255)
	b3 := make_solid_img(12, 12, 3, 20, 60, 210, 255)
	m3 := make_solid_img(12, 12, 3, 255, 255, 255, 0)
	pb_lo := pyramid_blend_rgba(&a3, &b3, &m3, 0) or { panic(err) }
	pb_hi := pyramid_blend_rgba(&a3, &b3, &m3, 15) or { panic(err) }
	assert pb_lo.channels == 4 && pb_hi.channels == 4
	assert math.abs(f64(int(pb_lo.pixels[0]) - 220)) <= 1
	assert math.abs(f64(int(pb_hi.pixels[0]) - 220)) <= 1

	// Small width fallback (7x12) with semi-transparent inputs and mid mask.
	sa := make_solid_img(7, 12, 4, 255, 255, 255, 200)
	sb := make_solid_img(7, 12, 4, 0, 0, 0, 100)
	sm := make_solid_img(7, 12, 1, 128, 0, 0, 0)
	s_out := pyramid_blend_rgba(&sa, &sb, &sm, 4) or { panic(err) }
	assert s_out.pixels[3] > 140 && s_out.pixels[3] < 160
	// Small height fallback (12x7).
	ha := make_solid_img(12, 7, 3, 100, 0, 0, 255)
	hb := make_solid_img(12, 7, 3, 0, 100, 0, 255)
	hm := make_solid_img(12, 7, 1, 0, 0, 0, 0)
	h_out := pyramid_blend_rgba(&ha, &hb, &hm, 4) or { panic(err) }
	assert h_out.pixels[1] == 100 && h_out.pixels[3] == 255

	if _ := pyramid_blend_rgba(&a3, &ha, &m3, 4) {
		assert false, 'pyr blend src dim mismatch must fail'
	}
	if _ := pyramid_blend_rgba(&a3, &b3, &hm, 4) {
		assert false, 'pyr blend mask dim mismatch must fail'
	}

	// Premultiplied linear pyramid blend (32x32, levels=2 keeps clear edge intact) and small fallback (6x6) have zero dark halo.
	red32 := make_solid_img(32, 32, 4, 255, 0, 0, 255)
	clr32 := make_solid_img(32, 32, 4, 0, 0, 0, 0)
	mut seam32_px := []u8{len: 32 * 32}
	for y := 0; y < 32; y++ {
		for x := 0; x < 16; x++ {
			seam32_px[y * 32 + x] = 255
		}
	}
	seam32_m := core.DecodedPixels{
		pixels:   seam32_px
		width:    32
		height:   32
		channels: 1
		mime:     'image/png'
	}
	pb_seam := pyramid_blend_rgba(&red32, &clr32, &seam32_m, 2) or { panic(err) }
	mut pb_op := 0
	mut pb_mid := 0
	mut pb_cl := 0
	for i := 0; i < 32 * 32; i++ {
		a := pb_seam.pixels[i * 4 + 3]
		if a > 0 {
			pb_op++
			if a < 255 {
				pb_mid++
			}
			assert pb_seam.pixels[i * 4] >= 254 && pb_seam.pixels[i * 4 + 1] == 0
				&& pb_seam.pixels[i * 4 + 2] == 0
		} else {
			pb_cl++
			assert pb_seam.pixels[i * 4..i * 4 + 4] == [u8(0), 0, 0, 0]
		}
	}
	assert pb_op > 0 && pb_mid > 0 && pb_cl > 0

	red6 := make_solid_img(6, 6, 4, 255, 0, 0, 255)
	clr6 := make_solid_img(6, 6, 4, 0, 0, 0, 0)
	mid6 := make_solid_img(6, 6, 1, 128, 0, 0, 0)
	pb_sm := pyramid_blend_rgba(&red6, &clr6, &mid6, 3) or { panic(err) }
	assert pb_sm.pixels[0] >= 254 && pb_sm.pixels[1] == 0 && pb_sm.pixels[2] == 0
	assert pb_sm.pixels[3] > 120 && pb_sm.pixels[3] < 136
	zero6 := make_solid_img(6, 6, 1, 0, 0, 0, 0)
	pb_sm_z := pyramid_blend_rgba(&red6, &clr6, &zero6, 3) or { panic(err) }
	assert pb_sm_z.pixels[0..4] == [u8(0), 0, 0, 0]

	// rb_gauss_seidel early return guards.
	mut tiny_u := []f32{len: 4, init: 1.0}
	rb_gauss_seidel(mut tiny_u, []f32{len: 4}, []bool{len: 4, init: true}, 2, 2, 10)
	assert tiny_u[0] == 1.0
	mut u3 := []f32{len: 9, init: 2.0}
	rb_gauss_seidel(mut u3, []f32{len: 9}, []bool{len: 9, init: true}, 3, 3, 0)
	assert u3[4] == 2.0

	// Small ROI (rw < 16) skips coarse multigrid, handles border-touching mask, and preserves 3-ch RGB.
	w := 10
	h := 10
	dst3 := make_solid_img(w, h, 3, 80, 120, 160, 255)
	mut src_px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			// Linear-light planar ramp has zero discrete Laplacian inside the interior.
			v := linear_to_srgb_u8(f32(0.1 + 0.05 * f64(x) + 0.03 * f64(y)))
			src_px[off] = v
			src_px[off + 1] = v
			src_px[off + 2] = v
		}
	}
	src3 := core.DecodedPixels{
		pixels:   src_px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	mut mask_px := []u8{len: w * h}
	for y := 0; y < 5; y++ {
		for x := 0; x < 5; x++ {
			mask_px[y * w + x] = 255
		}
	}
	mask_border := core.DecodedPixels{
		pixels:   mask_px
		width:    w
		height:   h
		channels: 1
		mime:     'image/png'
	}
	cl_sm := gradient_domain_clone(&src3, &dst3, &mask_border, false, 0, 0) or { panic(err) }
	assert cl_sm.channels == 3
	// Border pixel (0, 0) is excluded from interior and stays exact dst.
	assert cl_sm.pixels[0..3] == [u8(80), 120, 160]
	// Interior harmonic ramp with constant boundary matches dst within 8-bit sRGB quantization residual.
	assert math.abs(f64(int(cl_sm.pixels[(2 * w + 2) * 3]) - 80)) <= 3
	assert math.abs(f64(int(cl_sm.pixels[(2 * w + 2) * 3 + 1]) - 120)) <= 3
	assert math.abs(f64(int(cl_sm.pixels[(2 * w + 2) * 3 + 2]) - 160)) <= 3

	if _ := gradient_domain_clone(&src3, &ha, &mask_border, false, 1, 1) {
		assert false, 'grad clone dst mismatch must fail'
	}
	if _ := gradient_domain_clone(&src3, &dst3, &hm, false, 1, 1) {
		assert false, 'grad clone mask mismatch must fail'
	}
}

fn test_flatten_threshold_clarity_and_dehaze_edge_branches() {
	// patch_min_f32 radius=0 clones; radius=1 matches exact 3x3 minimum.
	grid := [f32(5), 4, 3, 2, 1, 6, 7, 8, 9]
	assert patch_min_f32(grid, 3, 3, 0) == grid
	pm := patch_min_f32(grid, 3, 3, 1)
	assert pm[4] == 1.0 && pm[8] == 1.0 && pm[2] == 1.0

	// All-black 4-ch RGBA with non-255 alpha exercises floor guards and alpha preservation.
	blk4 := make_solid_img(8, 8, 4, 0, 0, 0, 137)
	fs_blk := flatten_shadows_integral(&blk4, 4, 0.2, 0.1) or { panic(err) }
	assert fs_blk.pixels[0] == 0 && fs_blk.pixels[3] == 137
	fs_nan := flatten_shadows_integral(&blk4, 1, 0.0, f32(math.nan())) or { panic(err) }
	assert fs_nan.pixels[0] == 0
	fs_big := flatten_shadows_integral(&blk4, 999, 0.0, 1.0) or { panic(err) }
	assert fs_big.pixels[3] == 137

	rgb3 := make_solid_img(8, 8, 3, 120, 120, 120, 255)
	at_even := apply_adaptive_threshold_integral(&rgb3, 4, f32(math.nan()), false, false) or {
		panic(err)
	}
	assert at_even.channels == 3 && at_even.pixels[0] == 255
	at_var_inv := apply_adaptive_threshold_integral(&blk4, 999, 0.2, true, true) or { panic(err) }
	assert at_var_inv.pixels[0] == 0 && at_var_inv.pixels[3] == 137

	// apply_clarity: NaN/Inf fail closed; 0.0 returns clone; negative amount reduces checkerboard contrast.
	if _ := apply_clarity(&rgb3, f32(math.nan()), 4) {
		assert false, 'apply_clarity NaN amount must fail'
	}
	if _ := apply_clarity(&rgb3, f32(math.inf(1)), 4) {
		assert false, 'apply_clarity +Inf amount must fail'
	}
	if _ := apply_clarity(&rgb3, f32(math.inf(-1)), 4) {
		assert false, 'apply_clarity -Inf amount must fail'
	}
	assert (apply_clarity(&rgb3, 0.0, 4) or { panic(err) }).pixels == rgb3.pixels
	mut chk := []u8{len: 8 * 8 * 4}
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			off := (y * 8 + x) * 4
			v := if ((x + y) & 1) == 0 { u8(160) } else { u8(90) }
			chk[off] = v
			chk[off + 1] = v
			chk[off + 2] = v
			chk[off + 3] = 200
		}
	}
	chk_img := core.DecodedPixels{
		pixels:   chk
		width:    8
		height:   8
		channels: 4
		mime:     'image/png'
	}
	cl_neg := apply_clarity(&chk_img, -3.0, 0) or { panic(err) }
	assert cl_neg.pixels[3] == 200
	assert int(cl_neg.pixels[0]) - int(cl_neg.pixels[4]) < int(chk_img.pixels[0]) - int(chk_img.pixels[4])
	cl_hi_r := apply_clarity(&chk_img, 0.5, 200) or { panic(err) }
	assert cl_hi_r.pixels[3] == 200

	// apply_dehaze: NaN/Inf strength or t0 fail closed; negative strength returns clone; clamped params.
	if _ := apply_dehaze(&chk_img, f32(math.nan()), 3, 0.1) {
		assert false, 'apply_dehaze NaN strength must fail'
	}
	if _ := apply_dehaze(&chk_img, f32(math.inf(1)), 3, 0.1) {
		assert false, 'apply_dehaze +Inf strength must fail'
	}
	if _ := apply_dehaze(&chk_img, 0.5, 3, f32(math.nan())) {
		assert false, 'apply_dehaze NaN t0 must fail'
	}
	if _ := apply_dehaze(&chk_img, 0.5, 3, f32(math.inf(1))) {
		assert false, 'apply_dehaze +Inf t0 must fail'
	}
	assert (apply_dehaze(&chk_img, -0.5, 3, 0.1) or { panic(err) }).pixels == chk_img.pixels
	dh_blk := apply_dehaze(&blk4, 0.8, 0, 0.0) or { panic(err) }
	assert dh_blk.pixels[0] == 0 && dh_blk.pixels[3] == 137
	dh_lo_t0 := apply_dehaze(&chk_img, 0.5, 100, 0.0001) or { panic(err) }
	assert dh_lo_t0.pixels[3] == 200
	assert dh_lo_t0.pixels[4] < chk_img.pixels[4]
	dh_hi_t0 := apply_dehaze(&chk_img, 0.5, 2, 1.5) or { panic(err) }
	assert dh_hi_t0.pixels[3] == 200
}
