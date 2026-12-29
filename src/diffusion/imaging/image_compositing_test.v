// Unit tests for clean-room compositing, frequency-lock, edge-aware mask,
// multi-scale pyramid blending, gradient-domain cloning, integral-image
// illumination flattening, adaptive thresholding, midtone clarity, and dehaze.
// Verifies numerical invariants, boundary clamping, and neutral-parameter identities.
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
