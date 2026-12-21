// Scope: Unit tests for Lanczos3/bicubic resamplers, unsharp mask, color transfer, and border-seeded cutout.
// Targets: resize_lanczos3, resize_bicubic, apply_unsharp_mask, match_color_histogram, match_color_stats, extract_foreground_alpha.
// Invariants: constant preservation, strength=0 bit-exactness, mean/std transfer, alpha=0 border / alpha=255 interior.
// Roofline: host-side float64 image post-processing checks with strict dimension and parameter guards.
module diffusion

import math

fn make_const_rgb(w int, h int, r u8, g u8, b u8) DecodedPixels {
	mut px := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		px[i * 3] = r
		px[i * 3 + 1] = g
		px[i * 3 + 2] = b
	}
	return DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
}

fn make_gradient_rgb(w int, h int, offset_r int, offset_g int, offset_b int) DecodedPixels {
	mut px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			base := (y * w + x) * 3
			px[base] = clamp_u8_f64(f64(x * 200 / (w - 1) + offset_r))
			px[base + 1] = clamp_u8_f64(f64(y * 180 / (h - 1) + offset_g))
			px[base + 2] = clamp_u8_f64(f64((x + y) * 90 / (w + h - 2) + offset_b))
		}
	}
	return DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
}

fn test_resize_lanczos3_and_bicubic_constant_and_bounds() {
	solid := make_const_rgb(16, 12, 73, 149, 211)
	l_up := resize_lanczos3(&solid, 32, 24) or { panic(err) }
	assert l_up.width == 32 && l_up.height == 24
	assert l_up.pixels[0..3] == [u8(73), 149, 211]
	assert l_up.pixels[(24 * 32 - 1) * 3..] == [u8(73), 149, 211]

	b_down := resize_bicubic(&solid, 8, 6) or { panic(err) }
	assert b_down.width == 8 && b_down.height == 6
	for i := 0; i < 48; i++ {
		assert b_down.pixels[i * 3] == 73
		assert b_down.pixels[i * 3 + 1] == 149
		assert b_down.pixels[i * 3 + 2] == 211
	}

	// Reject dimension bombs > 8192.
	mut over_cap := false
	_ := resize_lanczos3(&solid, 8193, 16) or {
		over_cap = true
		DecodedPixels{}
	}
	assert over_cap

	mut over_cap_b := false
	_ := resize_bicubic(&solid, 16, 8193) or {
		over_cap_b = true
		DecodedPixels{}
	}
	assert over_cap_b
	// Non-constant ramp accuracy check: Lanczos3 & bicubic preserve smooth linearity.
	grad := make_gradient_rgb(16, 16, 0, 0, 0)
	lg := resize_lanczos3(&grad, 32, 32) or { panic(err) }
	assert lg.pixels[(16 * 32 + 28) * 3] > lg.pixels[(16 * 32 + 4) * 3] + 120
	assert lg.pixels[(28 * 32 + 16) * 3 + 1] > lg.pixels[(4 * 32 + 16) * 3 + 1] + 100
	if _ := resize_lanczos3(&solid, 0, 16) {
		assert false, 'width=0 must fail'
	}
	if _ := resize_bicubic(&solid, 16, -4) {
		assert false, 'height<0 must fail'
	}
}

fn test_unsharp_mask_auto_levels_gamma_and_color_transfer() {
	// Constant image stays unchanged under unsharp mask.
	solid := make_const_rgb(12, 12, 100, 120, 140)
	us_solid := apply_unsharp_mask(&solid, 2.0, 2, 0) or { panic(err) }
	assert us_solid.pixels == solid.pixels

	// Step edge gets boosted contrast under unsharp mask.
	mut edge_px := []u8{len: 16 * 16 * 3}
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			v := if x >= 8 { u8(180) } else { u8(80) }
			base := (y * 16 + x) * 3
			edge_px[base] = v
			edge_px[base + 1] = v
			edge_px[base + 2] = v
		}
	}
	edge_img := DecodedPixels{
		pixels:   edge_px
		width:    16
		height:   16
		channels: 3
		mime:     'image/png'
	}
	sharp := apply_unsharp_mask(&edge_img, 1.5, 2, 0) or { panic(err) }
	assert sharp.pixels[(8 * 16 + 7) * 3] < 80
	assert sharp.pixels[(8 * 16 + 8) * 3] > 180

	// Auto levels stretches [50, 150] -> [0, 255].
	low_c := make_const_rgb(4, 1, 50, 50, 50)
	mut stretch_px := low_c.pixels.clone()
	stretch_px[9] = 150
	stretch_px[10] = 150
	stretch_px[11] = 150
	stretched := apply_auto_levels(&DecodedPixels{
		pixels:   stretch_px
		width:    4
		height:   1
		channels: 3
		mime:     'image/png'
	}) or { panic(err) }
	assert stretched.pixels[0] == 0
	assert stretched.pixels[9] == 255

	// Gamma 1.0 is bit-exact.
	gam1 := apply_gamma(&edge_img, 1.0) or { panic(err) }
	assert gam1.pixels == edge_img.pixels

	// Color transfer strength=0 is bit-exact.
	src := make_gradient_rgb(24, 24, 0, 0, 0)
	ref_img := make_gradient_rgb(24, 24, 40, 20, 60)
	hist0 := match_color_histogram(&src, &ref_img, 0.0) or { panic(err) }
	assert hist0.pixels == src.pixels
	stats0 := match_color_stats(&src, &ref_img, 0.0) or { panic(err) }
	assert stats0.pixels == src.pixels

	// Mean/std transfer shifts src mean close to ref mean.
	stats1 := match_color_stats(&src, &ref_img, 1.0) or { panic(err) }
	s_mean_r, _ := channel_mean_std(&src, 0)
	r_mean_r, r_std_r := channel_mean_std(&ref_img, 0)
	o_mean_r, o_std_r := channel_mean_std(&stats1, 0)
	assert math.abs(o_mean_r - r_mean_r) < math.abs(s_mean_r - r_mean_r)
	assert math.abs(o_mean_r - r_mean_r) < 3.0
	assert math.abs(o_std_r - r_std_r) < 4.0

	// Histogram match shifts distribution toward ref.
	hist1 := match_color_histogram(&src, &ref_img, 1.0) or { panic(err) }
	h_mean_r, _ := channel_mean_std(&hist1, 0)
	assert math.abs(h_mean_r - r_mean_r) < 5.0

	// Constant-color auto-levels and match_color_stats must not divide by zero.
	al_const := apply_auto_levels(&solid) or { panic(err) }
	assert al_const.pixels.len == solid.pixels.len
	ms_const := match_color_stats(&solid, &solid, 1.0) or { panic(err) }
	assert ms_const.pixels.len == solid.pixels.len
	// Negative/invalid parameter guards.
	if _ := apply_unsharp_mask(&solid, -0.5, 1, 0) {
		assert false
	}
	if _ := apply_unsharp_mask(&solid, 1.0, 0, 0) {
		assert false
	}
	if _ := apply_gamma(&solid, 0.0) {
		assert false
	}
	if _ := apply_gamma(&solid, f32(math.nan())) {
		assert false
	}
	if _ := match_color_stats(&src, &ref_img, 1.5) {
		assert false
	}
	if _ := match_color_histogram(&src, &ref_img, -0.1) {
		assert false
	}
}

fn test_extract_foreground_alpha_border_bfs_and_hole_preservation() {
	w := 24
	h := 24
	mut px := []u8{len: w * h * 3}
	// Uniform white background on borders, red subject box [6..18, 6..18],
	// and an enclosed white hole [10..14, 10..14] that MUST remain opaque (alpha=255).
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			base := (y * w + x) * 3
			in_subj := x >= 6 && x < 18 && y >= 6 && y < 18
			in_hole := x >= 10 && x < 14 && y >= 10 && y < 14
			if in_subj && !in_hole {
				px[base] = 220
				px[base + 1] = 20
				px[base + 2] = 20
			} else {
				px[base] = 250
				px[base + 1] = 250
				px[base + 2] = 250
			}
		}
	}
	img := DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	cut := extract_foreground_alpha(&img, 10, 0) or { panic(err) }
	assert cut.channels == 4
	assert cut.pixels[3] == 0
	assert cut.pixels[(h - 1) * w * 4 + 3] == 0
	assert cut.pixels[(2 * w + 2) * 4 + 3] == 0
	// Interior red subject and enclosed white hole stay opaque alpha=255.
	assert cut.pixels[(8 * w + 8) * 4 + 3] == 255
	assert cut.pixels[(12 * w + 12) * 4 + 3] == 255

	// Feathering softens boundary while preserving deep background=0 and deep interior=255.
	soft := extract_foreground_alpha(&img, 10, 2) or { panic(err) }
	assert soft.pixels[3] == 0
	assert soft.pixels[(12 * w + 12) * 4 + 3] == 255
	edge_a := soft.pixels[(6 * w + 12) * 4 + 3]
	assert edge_a > 0 && edge_a < 255

	// Rotate+zoom on asymmetric corner-marked image proves active rotation & zoom.
	mut asym := []u8{len: 32 * 32 * 3, init: 20}
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			off := (y * 32 + x) * 3
			asym[off] = 240
			asym[off + 1] = 20
			asym[off + 2] = 20
		}
	}
	asym_img := DecodedPixels{ pixels: asym, width: 32, height: 32, channels: 3, mime: 'image/png' }
	rot := rotate_and_zoom_lanczos3(&asym_img, 1.25, 90.0) or { panic(err) }
	assert rot.width == 32 && rot.height == 32
	assert rot.pixels != asym_img.pixels, 'rotate_and_zoom_lanczos3 must transform asymmetric image'
	if _ := rotate_and_zoom_lanczos3(&asym_img, -1.0, 0.0) {
		assert false, 'negative zoom must fail'
	}
	if _ := extract_foreground_alpha(&img, -1, 0) {
		assert false, 'negative tolerance must fail'
	}
	if _ := extract_foreground_alpha(&img, 10, -1) {
		assert false, 'negative feather must fail'
	}
}
