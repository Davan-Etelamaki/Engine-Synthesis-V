// Scope: Direct C API edge-case, guard, in-place, and flag tests for kernels/cpu/es_image_ops_cpu.c.
// Targets: es_img_tone_rgba_u8, es_img_blur_sharpen_rgba_u8, es_img_fx_rgba_u8, es_img_warp_rgba_u8, es_img_select_morph_u8, es_img_retouch_rgba_u8.
// Invariants: invalid args return rc=1, in-place src==dst matches out-of-place, zero-radius ops copy verbatim, tone/fx/morph/retouch flags match formulas.
// Roofline: host-side deterministic RGBA unit tests covering boundary, SIMD/scalar, and multi-thread pool paths.
module ops

import math
import sys.cpu_ops

fn make_edge_rgba_grad(w int, h int) []u8 {
	mut px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			px[off] = u8((x * 255) / if w > 1 { w - 1 } else { 1 })
			px[off + 1] = u8((y * 255) / if h > 1 { h - 1 } else { 1 })
			px[off + 2] = u8(((x + y) * 127) / if w + h > 2 { w + h - 2 } else { 1 })
			px[off + 3] = if x >= w / 4 && x < (w * 3) / 4 && y >= h / 4 && y < (h * 3) / 4 {
				u8(255)
			} else {
				u8(0)
			}
		}
	}
	return px
}

fn edge_default_tone_params() [24]f32 {
	mut p := [24]f32{}
	p[1] = 1.0
	p[2] = 1.0
	p[4] = 1.0
	return p
}

fn test_edge_tone_flags_invert_thresh_and_guards() {
	nil_u8 := &u8(unsafe { nil })
	nil_f32 := &f32(unsafe { nil })
	w := 8
	h := 4
	mut src := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		if i % 2 == 0 {
			src[i * 4] = 200
			src[i * 4 + 1] = 100
			src[i * 4 + 2] = 50
			src[i * 4 + 3] = 222
		} else {
			src[i * 4] = 30
			src[i * 4 + 1] = 30
			src[i * 4 + 2] = 30
			src[i * 4 + 3] = 255
		}
	}
	mut dst := []u8{len: src.len}
	mut p := edge_default_tone_params()

	// Invalid arg guards return rc == 1.
	assert cpu_ops.img_tone_rgba_u8(nil_u8, &u8(dst.data), nil_u8, i32(w), i32(h), unsafe { &p[0] }, nil_u8) == 1
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), nil_u8, nil_u8, i32(w), i32(h), unsafe { &p[0] }, nil_u8) == 1
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), nil_f32, nil_u8) == 1
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, 0, i32(h), unsafe { &p[0] }, nil_u8) == 1
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, -1, i32(h), unsafe { &p[0] }, nil_u8) == 1
	mut bad_p := p
	bad_p[0] = f32(math.nan())
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), unsafe { &bad_p[0] }, nil_u8) == 1

	// do_invert flag (32): exact complement of RGB, alpha preserved.
	p[22] = 32.0
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), unsafe { &p[0] }, nil_u8) == 0
	assert dst[0] == 55 && dst[1] == 155 && dst[2] == 205 && dst[3] == 222
	assert dst[4] == 225 && dst[5] == 225 && dst[6] == 225 && dst[7] == 255

	// do_thresh flag (4): pixel 0 luma ~0.45 >= 0.35 -> 255, pixel 1 luma ~0.12 < 0.35 -> 0.
	p[22] = 4.0
	p[23] = 0.35
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), unsafe { &p[0] }, nil_u8) == 0
	assert dst[0] == 255 && dst[1] == 255 && dst[2] == 255 && dst[3] == 222
	assert dst[4] == 0 && dst[5] == 0 && dst[6] == 0 && dst[7] == 255

	// Single-pixel path (1x1).
	mut px1 := [u8(40), 80, 120, 200]
	p[22] = 32.0
	assert cpu_ops.img_tone_rgba_u8(&u8(px1.data), &u8(px1.data), nil_u8, 1, 1, unsafe { &p[0] }, nil_u8) == 0
	assert px1[0] == 215 && px1[1] == 175 && px1[2] == 135 && px1[3] == 200

	// Multi-pixel (> 1x1) in-place src == dst parity vs out-of-place for invert and threshold.
	p[22] = 32.0
	mut inv_oop := []u8{len: src.len}
	mut inv_inp := src.clone()
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(inv_oop.data), nil_u8, i32(w), i32(h), unsafe { &p[0] }, nil_u8) == 0
	assert cpu_ops.img_tone_rgba_u8(&u8(inv_inp.data), &u8(inv_inp.data), nil_u8, i32(w), i32(h), unsafe { &p[0] }, nil_u8) == 0
	assert inv_inp == inv_oop

	p[22] = 4.0
	p[23] = 0.35
	mut thr_oop := []u8{len: src.len}
	mut thr_inp := src.clone()
	assert cpu_ops.img_tone_rgba_u8(&u8(src.data), &u8(thr_oop.data), nil_u8, i32(w), i32(h), unsafe { &p[0] }, nil_u8) == 0
	assert cpu_ops.img_tone_rgba_u8(&u8(thr_inp.data), &u8(thr_inp.data), nil_u8, i32(w), i32(h), unsafe { &p[0] }, nil_u8) == 0
	assert thr_inp == thr_oop
}

fn test_edge_blur_sharpen_inplace_zero_radius_and_guards() {
	nil_u8 := &u8(unsafe { nil })
	w := 16
	h := 16
	src := make_edge_rgba_grad(w, h)
	mut dst := []u8{len: src.len}

	// Invalid arg guards return rc == 1.
	assert cpu_ops.img_blur_sharpen_rgba_u8(nil_u8, &u8(dst.data), nil_u8, i32(w), i32(h), 0, 1.0, 1.0, 0.0, 0.0) == 1
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), nil_u8, nil_u8, i32(w), i32(h), 0, 1.0, 1.0, 0.0, 0.0) == 1
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, 0, i32(h), 0, 1.0, 1.0, 0.0, 0.0) == 1
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), -1, 1.0, 1.0, 0.0, 0.0) == 1
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 4, 1.0, 1.0, 0.0, 0.0) == 1
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, -1.0, 1.0, 0.0, 0.0) == 1
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, f32(math.nan()), 1.0, 0.0, 0.0) == 1

	// radius < 0.05f copies src -> dst verbatim.
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, 0.0, 1.0, 0.0, 0.0) == 0
	assert dst == src

	// radius < 0.05f in-place is exact no-op.
	mut inplace_zero := src.clone()
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(inplace_zero.data), &u8(inplace_zero.data), nil_u8, i32(w), i32(h), 0, 0.01, 1.0, 0.0, 0.0) == 0
	assert inplace_zero == src

	// In-place src == dst with radius >= 0.05f matches out-of-place output exactly.
	mut out_of_place := []u8{len: src.len}
	mut inplace := src.clone()
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(src.data), &u8(out_of_place.data), nil_u8, i32(w), i32(h), 0, 1.5, 1.0, 0.0, 0.0) == 0
	assert cpu_ops.img_blur_sharpen_rgba_u8(&u8(inplace.data), &u8(inplace.data), nil_u8, i32(w), i32(h), 0, 1.5, 1.0, 0.0, 0.0) == 0
	assert inplace == out_of_place
}

fn test_edge_fx_stroke_mask_inplace_and_guards() {
	nil_u8 := &u8(unsafe { nil })
	nil_f32 := &f32(unsafe { nil })
	w := 16
	h := 16
	src := make_edge_rgba_grad(w, h)
	mut dst := []u8{len: src.len}
	mut fp := [12]f32{}
	fp[0] = 2.0
	fp[1] = 255.0
	fp[2] = 0.0
	fp[3] = 0.0
	fp[4] = 1.0

	// Invalid arg guards return rc == 1.
	assert cpu_ops.img_fx_rgba_u8(nil_u8, &u8(dst.data), nil_u8, i32(w), i32(h), 0, unsafe { &fp[0] }, nil_u8) == 1
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), nil_u8, nil_u8, i32(w), i32(h), 0, unsafe { &fp[0] }, nil_u8) == 1
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, 0, i32(h), 0, unsafe { &fp[0] }, nil_u8) == 1
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), -1, unsafe { &fp[0] }, nil_u8) == 1
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 7, unsafe { &fp[0] }, nil_u8) == 1
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, nil_f32, nil_u8) == 1
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 3, nil_f32, nil_u8) == 1
	mut bad_fp := fp
	bad_fp[0] = f32(math.inf(1))
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, unsafe { &bad_fp[0] }, nil_u8) == 1

	// mode == 6 (stroke / alpha dilate) with non-null mask covering left half only.
	mut mask := []u8{len: w * h, init: u8(0)}
	for y := 0; y < h; y++ {
		for x := 0; x < w / 2; x++ {
			mask[y * w + x] = 255
		}
	}
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), &u8(mask.data), i32(w), i32(h), 6, unsafe { &fp[0] }, nil_u8) == 0
	// Left border just outside the opaque [4..12) square must gain red stroke alpha.
	stroke_off := (8 * w + 3) * 4
	assert dst[stroke_off + 3] == 255 && dst[stroke_off] == 255
	// Unmasked right half must remain untouched verbatim.
	unmasked_off := (8 * w + 12) * 4
	assert dst[unmasked_off] == src[unmasked_off] && dst[unmasked_off + 3] == src[unmasked_off + 3]

	// In-place src == dst with mode == 6 matches out-of-place output exactly.
	mut oop := []u8{len: src.len}
	mut inp := src.clone()
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(oop.data), nil_u8, i32(w), i32(h), 6, unsafe { &fp[0] }, nil_u8) == 0
	assert cpu_ops.img_fx_rgba_u8(&u8(inp.data), &u8(inp.data), nil_u8, i32(w), i32(h), 6, unsafe { &fp[0] }, nil_u8) == 0
	assert inp == oop

	// In-place pixelate (mode == 2) matches out-of-place.
	mut pix_fp := [12]f32{}
	pix_fp[0] = 4.0
	mut pix_oop := []u8{len: src.len}
	mut pix_inp := src.clone()
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(pix_oop.data), nil_u8, i32(w), i32(h), 2, unsafe { &pix_fp[0] }, nil_u8) == 0
	assert cpu_ops.img_fx_rgba_u8(&u8(pix_inp.data), &u8(pix_inp.data), nil_u8, i32(w), i32(h), 2, unsafe { &pix_fp[0] }, nil_u8) == 0
	assert pix_inp == pix_oop

	// Color grain (mode == 1, monochrome == 0): R, G, B deltas differ and are deterministic under same seed.
	mut gray := []u8{len: w * h * 4, init: u8(128)}
	for i := 0; i < w * h; i++ {
		gray[i * 4 + 3] = 255
	}
	mut gr_fp := [12]f32{}
	gr_fp[0] = 0.2
	gr_fp[1] = 0.0
	gr_fp[2] = 7.0
	mut gr_out1 := []u8{len: gray.len}
	mut gr_out2 := []u8{len: gray.len}
	assert cpu_ops.img_fx_rgba_u8(&u8(gray.data), &u8(gr_out1.data), nil_u8, i32(w), i32(h), 1, unsafe { &gr_fp[0] }, nil_u8) == 0
	assert cpu_ops.img_fx_rgba_u8(&u8(gray.data), &u8(gr_out2.data), nil_u8, i32(w), i32(h), 1, unsafe { &gr_fp[0] }, nil_u8) == 0
	assert gr_out1 == gr_out2
	mut rg_diff := 0
	mut rb_diff := 0
	mut gb_diff := 0
	mut any_delta := 0
	for i := 0; i < w * h; i++ {
		off := i * 4
		dr := int(gr_out1[off]) - 128
		dg := int(gr_out1[off + 1]) - 128
		db := int(gr_out1[off + 2]) - 128
		assert gr_out1[off + 3] == 255
		if dr != 0 || dg != 0 || db != 0 {
			any_delta++
		}
		if dr != dg {
			rg_diff++
		}
		if dr != db {
			rb_diff++
		}
		if dg != db {
			gb_diff++
		}
	}
	assert any_delta > 0 && any_delta <= w * h
	assert rg_diff > 0 && rg_diff <= w * h && rb_diff > 0 && rb_diff <= w * h && gb_diff > 0 && gb_diff <= w * h

	// Drop shadow radius 0 (mode == 4): exact shifted shadow alpha and color on every pixel.
	mut sh_fp := [12]f32{}
	sh_fp[0] = 2.0
	sh_fp[1] = 1.0
	sh_fp[2] = 0.0
	sh_fp[3] = 255.0
	sh_fp[4] = 64.0
	sh_fp[5] = 32.0
	sh_fp[6] = 0.8
	assert cpu_ops.img_fx_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 4, unsafe { &sh_fp[0] }, nil_u8) == 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			sa := src[off + 3]
			sy := y - 1
			sx := x - 2
			in_sh := sy >= 0 && sy < h && sx >= 0 && sx < w && src[(sy * w + sx) * 4 + 3] == 255
			if sa == 255 {
				assert dst[off] == src[off] && dst[off + 1] == src[off + 1] && dst[off + 2] == src[off + 2] && dst[off + 3] == 255
			} else if in_sh {
				assert dst[off] == 255 && dst[off + 1] == 64 && dst[off + 2] == 32 && dst[off + 3] == 204
			} else {
				assert dst[off] == 0 && dst[off + 1] == 0 && dst[off + 2] == 0 && dst[off + 3] == 0
			}
		}
	}
}

fn test_edge_warp_inplace_singular_and_guards() {
	nil_u8 := &u8(unsafe { nil })
	nil_f32 := &f32(unsafe { nil })
	w := 16
	h := 16
	src := make_edge_rgba_grad(w, h)
	mut dst := []u8{len: src.len}
	ident := [f32(1.0), 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]!

	// Invalid arg guards return rc == 1.
	assert cpu_ops.img_warp_rgba_u8(nil_u8, &u8(dst.data), i32(w), i32(h), 0, unsafe { &ident[0] }, nil_f32, 0) == 1
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), nil_u8, i32(w), i32(h), 0, unsafe { &ident[0] }, nil_f32, 0) == 1
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), 0, i32(h), 0, unsafe { &ident[0] }, nil_f32, 0) == 1
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 2, unsafe { &ident[0] }, nil_f32, 0) == 1
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 0, nil_f32, nil_f32, 0) == 1
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 1, nil_f32, nil_f32, -1) == 1
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 1, nil_f32, nil_f32, 1) == 1
	mut bad_h_nan := ident.clone()
	bad_h_nan[0] = f32(math.nan())
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 0, unsafe { &bad_h_nan[0] }, nil_f32, 0) == 1
	mut bad_h_inf := ident.clone()
	bad_h_inf[8] = f32(math.inf(1))
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 0, unsafe { &bad_h_inf[0] }, nil_f32, 0) == 1
	mut bad_stroke_nan := [f32(0.0), 8.0, 8.0, 1.0, 1.0, 4.0, 0.5]
	bad_stroke_nan[3] = f32(math.nan())
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 1, nil_f32, unsafe { &bad_stroke_nan[0] }, 1) == 1
	mut bad_stroke_inf := [f32(0.0), 8.0, 8.0, 1.0, 1.0, 4.0, 0.5]
	bad_stroke_inf[5] = f32(math.inf(-1))
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 1, nil_f32, unsafe { &bad_stroke_inf[0] }, 1) == 1

	// In-place src == dst identity homography preserves input verbatim.
	mut inp := src.clone()
	assert cpu_ops.img_warp_rgba_u8(&u8(inp.data), &u8(inp.data), i32(w), i32(h), 0, unsafe { &ident[0] }, nil_f32, 0) == 0
	assert inp == src

	// Singular homography (denom == 0) yields transparent black output.
	zero_h := [9]f32{}
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 0, unsafe { &zero_h[0] }, nil_f32, 0) == 0
	for v in dst {
		assert v == 0
	}

	// Liquify with 0 strokes preserves input verbatim.
	assert cpu_ops.img_warp_rgba_u8(&u8(src.data), &u8(dst.data), i32(w), i32(h), 1, nil_f32, nil_f32, 0) == 0
	assert dst == src
}

fn test_edge_select_morph_fuzz_zero_rad_and_guards() {
	nil_u8 := &u8(unsafe { nil })
	nil_f32 := &f32(unsafe { nil })
	w := 8
	h := 4
	mut rgba := []u8{len: w * h * 4}
	// Pixel 0: exact match (200,50,50), pixel 1: feather zone (240,50,50), pixel 2+: distant (0,0,255).
	rgba[0] = 200
	rgba[1] = 50
	rgba[2] = 50
	rgba[3] = 255
	rgba[4] = 240
	rgba[5] = 50
	rgba[6] = 50
	rgba[7] = 255
	for i := 2; i < w * h; i++ {
		rgba[i * 4 + 2] = 255
		rgba[i * 4 + 3] = 255
	}
	mut mask_a := []u8{len: w * h}
	for i := 0; i < w * h; i++ {
		mask_a[i] = u8((i * 7) % 256)
	}
	mut mask_b := []u8{len: w * h, init: u8(100)}
	mut dst := []u8{len: w * h}
	mut p := [8]f32{}

	// Invalid arg guards return rc == 1.
	assert cpu_ops.img_select_morph_u8(nil_u8, nil_u8, nil_u8, nil_u8, i32(w), i32(h), 0, unsafe { &p[0] }) == 1
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), nil_u8, nil_u8, &u8(dst.data), 0, i32(h), 0, unsafe { &p[0] }) == 1
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), nil_u8, nil_u8, &u8(dst.data), i32(w), i32(h), -1, unsafe { &p[0] }) == 1
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), nil_u8, nil_u8, &u8(dst.data), i32(w), i32(h), 9, unsafe { &p[0] }) == 1
	assert cpu_ops.img_select_morph_u8(nil_u8, nil_u8, nil_u8, &u8(dst.data), i32(w), i32(h), 0, unsafe { &p[0] }) == 1
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), nil_u8, nil_u8, &u8(dst.data), i32(w), i32(h), 1, nil_f32) == 1
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), &u8(mask_a.data), nil_u8, &u8(dst.data), i32(w), i32(h), 2, nil_f32) == 1
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), &u8(mask_a.data), nil_u8, &u8(dst.data), i32(w), i32(h), 6, nil_f32) == 1
	mut bad_p_nan := p
	bad_p_nan[0] = f32(math.nan())
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), &u8(mask_a.data), nil_u8, &u8(dst.data), i32(w), i32(h), 0, unsafe { &bad_p_nan[0] }) == 1
	mut bad_p_inf := p
	bad_p_inf[3] = f32(math.inf(1))
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), &u8(mask_a.data), nil_u8, &u8(dst.data), i32(w), i32(h), 2, unsafe { &bad_p_inf[0] }) == 1

	// mode == 0 color_range covering exact match (255), fuzziness zone (0 < v < 255), and miss (0).
	p[0] = 200.0
	p[1] = 50.0
	p[2] = 50.0
	p[3] = 5.0
	p[4] = 40.0
	assert cpu_ops.img_select_morph_u8(&u8(rgba.data), nil_u8, nil_u8, &u8(dst.data), i32(w), i32(h), 0, unsafe { &p[0] }) == 0
	assert dst[0] == 255
	assert dst[1] > 0 && dst[1] < 255
	assert dst[2] == 0

	// mode == 2 (dilate) and mode == 3 (erode) with radius == 0 copy verbatim.
	p[0] = 0.0
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), nil_u8, &u8(dst.data), i32(w), i32(h), 2, unsafe { &p[0] }) == 0
	assert dst == mask_a
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), nil_u8, &u8(dst.data), i32(w), i32(h), 3, unsafe { &p[0] }) == 0
	assert dst == mask_a

	// mode == 4 (feather) with radius < 0.05f copies verbatim.
	p[0] = 0.01
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), nil_u8, &u8(dst.data), i32(w), i32(h), 4, unsafe { &p[0] }) == 0
	assert dst == mask_a

	// Scalar tail (w*h = 15 < 32) for invert/union/subtract/intersect with exact per-pixel checks.
	mut tail_b := []u8{len: w * h}
	for i := 0; i < w * h; i++ {
		tail_b[i] = u8((i * 19 + 7) % 120)
	}
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), &u8(tail_b.data), &u8(dst.data), 5, 3, 1, nil_f32) == 0
	for i := 0; i < 15; i++ {
		assert dst[i] == u8(255 - mask_a[i])
	}
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), &u8(tail_b.data), &u8(dst.data), 5, 3, 6, nil_f32) == 0
	for i := 0; i < 15; i++ {
		expected := if mask_a[i] > tail_b[i] { mask_a[i] } else { tail_b[i] }
		assert dst[i] == expected
	}
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), &u8(tail_b.data), &u8(dst.data), 5, 3, 7, nil_f32) == 0
	for i := 0; i < 15; i++ {
		expected := if mask_a[i] > tail_b[i] { u8(mask_a[i] - tail_b[i]) } else { u8(0) }
		assert dst[i] == expected
	}
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), &u8(tail_b.data), &u8(dst.data), 5, 3, 8, nil_f32) == 0
	for i := 0; i < 15; i++ {
		expected := if mask_a[i] < tail_b[i] { mask_a[i] } else { tail_b[i] }
		assert dst[i] == expected
	}

	// In-place src == dst parity vs out-of-place for select_morph (> 1x1).
	mut m_oop := []u8{len: w * h}
	mut m_inp := mask_a.clone()
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), nil_u8, &u8(m_oop.data), i32(w), i32(h), 1, nil_f32) == 0
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(m_inp.data), nil_u8, &u8(m_inp.data), i32(w), i32(h), 1, nil_f32) == 0
	assert m_inp == m_oop

	p[0] = 1.0
	m_inp = mask_a.clone()
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), nil_u8, &u8(m_oop.data), i32(w), i32(h), 2, unsafe { &p[0] }) == 0
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(m_inp.data), nil_u8, &u8(m_inp.data), i32(w), i32(h), 2, unsafe { &p[0] }) == 0
	assert m_inp == m_oop

	p[0] = 1.5
	m_inp = mask_a.clone()
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), nil_u8, &u8(m_oop.data), i32(w), i32(h), 4, unsafe { &p[0] }) == 0
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(m_inp.data), nil_u8, &u8(m_inp.data), i32(w), i32(h), 4, unsafe { &p[0] }) == 0
	assert m_inp == m_oop

	m_inp = mask_a.clone()
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(mask_a.data), &u8(mask_b.data), &u8(m_oop.data), i32(w), i32(h), 6, nil_f32) == 0
	assert cpu_ops.img_select_morph_u8(nil_u8, &u8(m_inp.data), &u8(mask_b.data), &u8(m_inp.data), i32(w), i32(h), 6, nil_f32) == 0
	assert m_inp == m_oop
}

fn test_edge_retouch_inplace_empty_pts_and_guards() {
	nil_u8 := &u8(unsafe { nil })
	nil_f32 := &f32(unsafe { nil })
	w := 16
	h := 16
	src := make_edge_rgba_grad(w, h)
	mut dst := []u8{len: src.len}
	mut p := [12]f32{}
	p[0] = 255.0
	p[3] = 1.0
	p[4] = 8.0
	p[5] = 0.5
	p[6] = 2.0
	p[7] = 2.0
	pts := [f32(8.0), 8.0, 12.0, 12.0]

	// Invalid arg guards return rc == 1.
	assert cpu_ops.img_retouch_rgba_u8(nil_u8, &u8(dst.data), nil_u8, i32(w), i32(h), 0, unsafe { &p[0] }, nil_f32, 0) == 1
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), nil_u8, nil_u8, i32(w), i32(h), 0, unsafe { &p[0] }, nil_f32, 0) == 1
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, nil_f32, nil_f32, 0) == 1
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, 0, i32(h), 0, unsafe { &p[0] }, nil_f32, 0) == 1
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 8, unsafe { &p[0] }, nil_f32, 0) == 1
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, unsafe { &p[0] }, nil_f32, -1) == 1
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, unsafe { &p[0] }, nil_f32, 1) == 1
	mut bad_rp_nan := p
	bad_rp_nan[3] = f32(math.nan())
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, unsafe { &bad_rp_nan[0] }, nil_f32, 0) == 1
	mut bad_rp_inf := p
	bad_rp_inf[4] = f32(math.inf(1))
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, unsafe { &bad_rp_inf[0] }, nil_f32, 0) == 1
	mut bad_pts_nan := pts.clone()
	bad_pts_nan[0] = f32(math.nan())
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 2, unsafe { &p[0] }, unsafe { &bad_pts_nan[0] }, 2) == 1
	mut bad_pts_inf := pts.clone()
	bad_pts_inf[3] = f32(math.inf(-1))
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 2, unsafe { &p[0] }, unsafe { &bad_pts_inf[0] }, 2) == 1

	// mode <= 5 with num_pts == 0 copies src -> dst verbatim.
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(dst.data), nil_u8, i32(w), i32(h), 0, unsafe { &p[0] }, nil_f32, 0) == 0
	assert dst == src

	// mode == 2 (clone) in-place src == dst matches out-of-place output exactly.
	mut oop := []u8{len: src.len}
	mut inp := src.clone()
	assert cpu_ops.img_retouch_rgba_u8(&u8(src.data), &u8(oop.data), nil_u8, i32(w), i32(h), 2, unsafe { &p[0] }, unsafe { &pts[0] }, 2) == 0
	assert cpu_ops.img_retouch_rgba_u8(&u8(inp.data), &u8(inp.data), nil_u8, i32(w), i32(h), 2, unsafe { &p[0] }, unsafe { &pts[0] }, 2) == 0
	assert inp == oop
}
