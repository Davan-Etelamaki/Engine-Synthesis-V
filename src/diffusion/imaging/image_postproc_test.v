// Scope: Unit tests for Lanczos3/bicubic resamplers, unsharp mask, color transfer, and border-seeded cutout.
// Targets: resize_lanczos3, resize_bicubic, apply_unsharp_mask, match_color_histogram, match_color_stats, extract_foreground_alpha.
// Invariants: constant preservation, strength=0 bit-exactness, mean/std transfer, alpha=0 border / alpha=255 interior.
// Roofline: host-side float64 image post-processing checks with strict dimension and parameter guards.
module imaging

import math
import diffusion.core

fn make_const_rgb(w int, h int, r u8, g u8, b u8) core.DecodedPixels {
	mut px := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		px[i * 3] = r
		px[i * 3 + 1] = g
		px[i * 3 + 2] = b
	}
	return core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
}

fn make_gradient_rgb(w int, h int, offset_r int, offset_g int, offset_b int) core.DecodedPixels {
	mut px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			base := (y * w + x) * 3
			px[base] = core.clamp_u8_f64(f64(x * 200 / (w - 1) + offset_r))
			px[base + 1] = core.clamp_u8_f64(f64(y * 180 / (h - 1) + offset_g))
			px[base + 2] = core.clamp_u8_f64(f64((x + y) * 90 / (w + h - 2) + offset_b))
		}
	}
	return core.DecodedPixels{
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
		core.DecodedPixels{}
	}
	assert over_cap

	mut over_cap_b := false
	_ := resize_bicubic(&solid, 16, 8193) or {
		over_cap_b = true
		core.DecodedPixels{}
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
	edge_img := core.DecodedPixels{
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
	stretched := apply_auto_levels(&core.DecodedPixels{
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
	img := core.DecodedPixels{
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
	asym_img := core.DecodedPixels{ pixels: asym, width: 32, height: 32, channels: 3, mime: 'image/png' }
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

fn test_color_match_mkl_cas_sharpen_and_film_grain() {
	// MKL identity when ref == src (within rounding <= 1/255).
	src := make_gradient_rgb(24, 24, 10, 20, 30)
	ref_img := make_gradient_rgb(24, 24, 50, 10, 70)
	id_mkl := apply_color_match_mkl(&src, &src, 1.0) or { panic(err) }
	for i := 0; i < src.pixels.len; i++ {
		diff := int(id_mkl.pixels[i]) - int(src.pixels[i])
		assert diff >= -1 && diff <= 1, 'MKL self-match drift ${diff} at ${i}'
	}
	// MKL strength=0 is bit-exact.
	mkl0 := apply_color_match_mkl(&src, &ref_img, 0.0) or { panic(err) }
	assert mkl0.pixels == src.pixels

	// MKL transfers mean and covariance toward ref_img.
	mkl1 := apply_color_match_mkl(&src, &ref_img, 1.0) or { panic(err) }
	mu_r, cov_r := rgb_mean_cov(&ref_img)
	mu_s, _ := rgb_mean_cov(&src)
	mu_o, cov_o := rgb_mean_cov(&mkl1)
	for c := 0; c < 3; c++ {
		assert math.abs(mu_o[c] - mu_r[c]) <= math.abs(mu_s[c] - mu_r[c]) + 1e-4
		assert math.abs(mu_o[c] - mu_r[c]) < 0.03
		assert math.abs(cov_o[c][c] - cov_r[c][c]) < 0.02
	}

	// MKL on flat/constant images stays finite and shifts mean toward ref without NaN/noise blowup.
	solid_s := make_const_rgb(12, 12, 40, 60, 80)
	solid_r := make_const_rgb(12, 12, 140, 120, 90)
	mkl_flat := apply_color_match_mkl(&solid_s, &solid_r, 1.0) or { panic(err) }
	assert mkl_flat.pixels[0] == 140 && mkl_flat.pixels[1] == 120 && mkl_flat.pixels[2] == 90

	// Invalid MKL strength rejected.
	if _ := apply_color_match_mkl(&src, &ref_img, 1.2) {
		assert false, 'MKL strength > 1 must fail'
	}

	// CAS sharpen: amount=0 is bit-exact; step edge increases local contrast without NaN/overflow.
	cas0 := apply_cas_sharpen(&src, 0.0) or { panic(err) }
	assert cas0.pixels == src.pixels
	mut edge_px := []u8{len: 16 * 16 * 3}
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			v := if x >= 8 { u8(190) } else { u8(70) }
			base := (y * 16 + x) * 3
			edge_px[base] = v
			edge_px[base + 1] = v
			edge_px[base + 2] = v
		}
	}
	edge_img := core.DecodedPixels{ pixels: edge_px, width: 16, height: 16, channels: 3, mime: 'image/png' }
	cas1 := apply_cas_sharpen(&edge_img, 0.5) or { panic(err) }
	assert cas1.pixels[(8 * 16 + 7) * 3] <= 70
	assert cas1.pixels[(8 * 16 + 8) * 3] >= 190
	assert cas1.pixels != edge_img.pixels
	if _ := apply_cas_sharpen(&src, -0.1) {
		assert false, 'CAS negative amount must fail'
	}

	// Film grain: intensity=0 is bit-exact; deterministic per seed; differs with different seed.
	fg0 := apply_film_grain(&src, 0.0, 0.5, 42) or { panic(err) }
	assert fg0.pixels == src.pixels
	fg_a := apply_film_grain(&src, 0.04, 0.5, 12345) or { panic(err) }
	fg_b := apply_film_grain(&src, 0.04, 0.5, 12345) or { panic(err) }
	fg_c := apply_film_grain(&src, 0.04, 0.5, 99999) or { panic(err) }
	assert fg_a.pixels == fg_b.pixels, 'film grain must be deterministic for same seed'
	assert fg_a.pixels != src.pixels, 'film grain must modify pixels when intensity > 0'
	assert fg_a.pixels != fg_c.pixels, 'film grain must vary across distinct seeds'
	// Pure monochrome grain (saturation_mix=0) adds identical delta across RGB on constant gray.
	mid_gray := make_const_rgb(16, 16, 128, 128, 128)
	fg_mono := apply_film_grain(&mid_gray, 0.08, 0.0, 7) or { panic(err) }
	for i := 0; i < 16 * 16; i++ {
		assert fg_mono.pixels[i * 3] == fg_mono.pixels[i * 3 + 1]
		assert fg_mono.pixels[i * 3 + 1] == fg_mono.pixels[i * 3 + 2]
	}
	if _ := apply_film_grain(&src, 1.5, 0.5, 1) {
		assert false, 'film grain intensity > 1 must fail'
	}
}

fn test_linear_light_checkerboard_energy_flat_exactness_and_lossless_rot() {
	// 1. 16x16 black/white checkerboard downscaled to 4x4 must preserve linear light energy ~0.5
	// (naive sRGB downscale collapses to ~0.215, a -57% light loss).
	w := 16
	h := 16
	mut chk := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := if ((x + y) & 1) == 0 { u8(255) } else { u8(0) }
			b := (y * w + x) * 3
			chk[b] = v
			chk[b + 1] = v
			chk[b + 2] = v
		}
	}
	chk_img := core.DecodedPixels{ pixels: chk, width: w, height: h, channels: 3, mime: 'image/png' }
	for is_l in [true, false] {
		ds := if is_l {
			resize_lanczos3(&chk_img, 4, 4) or { panic(err) }
		} else {
			resize_bicubic(&chk_img, 4, 4) or { panic(err) }
		}
		mut lin_sum := 0.0
		for i := 0; i < 16; i++ {
			lin_sum += f64(srgb_to_linear_f32(f32(ds.pixels[i * 3]) / 255.0))
		}
		mean_e := lin_sum / 16.0
		assert mean_e > 0.42 && mean_e < 0.58, 'linear-light energy loss (is_l=${is_l}): got ${mean_e}'
	}

	// 2. Premultiplied linear RGBA resize preserves pure red RGB across transparent edge (zero dark halo).
	mut rgba := []u8{len: 8 * 8 * 4}
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			b := (y * 8 + x) * 4
			if x < 4 {
				rgba[b], rgba[b + 1], rgba[b + 2], rgba[b + 3] = 255, 0, 0, 255
			}
		}
	}
	rgba_img := core.DecodedPixels{ pixels: rgba, width: 8, height: 8, channels: 4, mime: 'image/png' }
	rgba_ds := resize_lanczos3(&rgba_img, 4, 4) or { panic(err) }
	for i := 0; i < 16; i++ {
		if rgba_ds.pixels[i * 4 + 3] > 0 {
			assert rgba_ds.pixels[i * 4] >= 253, 'RGBA linear resize dark halo R=${rgba_ds.pixels[i * 4]} A=${rgba_ds.pixels[i * 4 + 3]}'
		}
	}

	// 3. Flat-color exactness on semi-transparent RGBA.
	mut flat4 := []u8{len: 6 * 6 * 4}
	for i := 0; i < 36; i++ {
		flat4[i * 4], flat4[i * 4 + 1], flat4[i * 4 + 2], flat4[i * 4 + 3] = 73, 149, 211, 128
	}
	flat4_img := core.DecodedPixels{ pixels: flat4, width: 6, height: 6, channels: 4, mime: 'image/png' }
	flat4_up := resize_lanczos3(&flat4_img, 10, 10) or { panic(err) }
	for i := 0; i < 100; i++ {
		assert flat4_up.pixels[i * 4..i * 4 + 4] == [u8(73), 149, 211, 128]
	}

	// 4. Lossless +/-90 and 180 permutation round-trip on square image + NaN guards.
	mut sq := []u8{len: 8 * 8 * 3}
	for i := 0; i < sq.len; i++ {
		sq[i] = u8((i * 37 + 13) & 0xff)
	}
	sq_img := core.DecodedPixels{ pixels: sq, width: 8, height: 8, channels: 3, mime: 'image/png' }
	r90 := rotate_and_zoom_lanczos3(&sq_img, 1.0, 90.0) or { panic(err) }
	rm90 := rotate_and_zoom_lanczos3(&r90, 1.0, -90.0) or { panic(err) }
	assert rm90.pixels == sq_img.pixels, '+90/-90 must be bit-exact lossless on square image'
	r180 := rotate_and_zoom_lanczos3(&sq_img, 1.0, 180.0) or { panic(err) }
	r180_back := rotate_and_zoom_lanczos3(&r180, 1.0, -180.0) or { panic(err) }
	assert r180_back.pixels == sq_img.pixels, '180/-180 must be bit-exact lossless'
	assert sample_rgba_premul_bilinear(rgba, 8, 8, math.nan(), 1.0) == [4]u8{}
	assert mask_clamp_u8_f32(f32(math.nan())) == 0
	cr, cg, cb := clamp_linear_bt709_gamut(1.8, 0.2, -0.3)
	assert cr >= 0.0 && cr <= 1.0 && cg >= 0.0 && cg <= 1.0 && cb >= 0.0 && cb <= 1.0
	luma_in := 0.2126 * 1.8 + 0.7152 * 0.2 + 0.0722 * (-0.3)
	luma_out := 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
	assert math.abs(luma_out - luma_in) < 1e-6, 'BT.709 gamut clamp drifted luminance: ${luma_in} vs ${luma_out}'

	// 5. Inf gamut guard, NaN Lanczos LUT guard, odd-square and non-square +/-90 checks.
	ir, ig, ib := clamp_linear_bt709_gamut(math.inf(1), 0.0, 0.0)
	assert ir == 0.0 && ig == 0.0 && ib == 0.0
	nr, ng, nb := clamp_linear_bt709_gamut(math.inf(-1), 0.0, 0.0)
	assert nr == 0.0 && ng == 0.0 && nb == 0.0
	assert lanczos3_lut_sample(math.nan()) == 0.0
	assert lanczos3_lut_sample(math.inf(1)) == 0.0

	mut odd_sq := []u8{len: 5 * 5 * 3}
	for i := 0; i < odd_sq.len; i++ {
		odd_sq[i] = u8((i * 29 + 7) & 0xff)
	}
	odd_img := core.DecodedPixels{ pixels: odd_sq, width: 5, height: 5, channels: 3, mime: 'image/png' }
	o90 := rotate_and_zoom_lanczos3(&odd_img, 1.0, 90.0) or { panic(err) }
	om90 := rotate_and_zoom_lanczos3(&o90, 1.0, -90.0) or { panic(err) }
	assert om90.pixels == odd_img.pixels, 'odd-square +90/-90 must be bit-exact lossless'

	mut rect := []u8{len: 10 * 6 * 3}
	for y := 0; y < 6; y++ {
		for x := 0; x < 10; x++ {
			b := (y * 10 + x) * 3
			rect[b], rect[b + 1], rect[b + 2] = u8(x * 20), u8(y * 35), 90
		}
	}
	rect_img := core.DecodedPixels{ pixels: rect, width: 10, height: 6, channels: 3, mime: 'image/png' }
	rect90 := rotate_and_zoom_lanczos3(&rect_img, 1.0, 90.0) or { panic(err) }
	assert rect90.width == 10 && rect90.height == 6
	// Edge-clamped integer rotation: (dx=0, dy=0) maps to sx=0+(10-6)/2=2, sy=clamp(7,0,5)=5 -> (40, 175, 90).
	assert rect90.pixels[0..3] == [u8(40), 175, 90]
}

fn test_cas_sharpen_fidelityfx_reference_nonuniform() {
	// 5x5 non-uniform RGB image with distinct center cross and diagonal corners.
	w := 5
	h := 5
	mut px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			base := (y * w + x) * 3
			px[base] = u8((40 + x * 31 + y * 23 + (x * y) * 7) % 256)
			px[base + 1] = u8((90 + x * 17 + y * 37) % 256)
			px[base + 2] = u8((130 + x * 41 - y * 13 + 256) % 256)
		}
	}
	img := core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	amount := f32(0.75)
	got := apply_cas_sharpen(&img, amount) or { panic(err) }
	peak := -1.0 / (8.0 - 3.0 * f64(amount))
	for y := 1; y < h - 1; y++ {
		for x := 1; x < w - 1; x++ {
			for c := 0; c < 3; c++ {
				at := fn [px, w] (xx int, yy int, cc int) f64 {
					return f64(px[(yy * w + xx) * 3 + cc]) / 255.0
				}
				a := at(x - 1, y - 1, c)
				b := at(x, y - 1, c)
				cc_v := at(x + 1, y - 1, c)
				d := at(x - 1, y, c)
				e := at(x, y, c)
				f := at(x + 1, y, c)
				g := at(x - 1, y + 1, c)
				hh := at(x, y + 1, c)
				ii := at(x + 1, y + 1, c)
				mn1 := math.min(math.min(d, e), math.min(math.min(f, b), hh))
				mn2 := math.min(mn1, math.min(math.min(a, cc_v), math.min(g, ii)))
				mn := mn1 + mn2
				mx1 := math.max(math.max(d, e), math.max(math.max(f, b), hh))
				mx2 := math.max(mx1, math.max(math.max(a, cc_v), math.max(g, ii)))
				mx := mx1 + mx2
				mut amp := if mx > 1e-6 { math.min(mn, 2.0 - mx) / mx } else { 0.0 }
				amp = math.max(0.0, math.min(1.0, amp))
				wt := math.sqrt(amp) * peak
				want := core.clamp_u8_f64((((b + d + f + hh) * wt + e) / (1.0 + 4.0 * wt)) * 255.0)
				assert got.pixels[(y * w + x) * 3 + c] == want, 'CAS mismatch at (${x},${y},c=${c})'
			}
		}
	}
}

fn test_resize_pixels_for_edit_mode_rgba_pad_fill() {
	// Wide 8x4 RGBA image padded to 8x8 -> top rows [0..1] and bottom rows [6..7] receive pad_rgba.
	mut src_px := []u8{len: 8 * 4 * 4}
	for i := 0; i < 8 * 4; i++ {
		src_px[i * 4] = 220
		src_px[i * 4 + 1] = 140
		src_px[i * 4 + 2] = 40
		src_px[i * 4 + 3] = 255
	}
	src := core.DecodedPixels{
		pixels:   src_px
		width:    8
		height:   4
		channels: 4
		mime:     'image/png'
	}
	pad_rgba := [u8(17), 63, 197, 229]!
	out := resize_pixels_for_edit_mode(&src, 8, 8, .pad, pad_rgba, false) or { panic(err) }
	assert out.width == 8 && out.height == 8 && out.channels == 4
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			off := (y * 8 + x) * 4
			if y < 2 || y >= 6 {
				assert out.pixels[off] == pad_rgba[0]
				assert out.pixels[off + 1] == pad_rgba[1]
				assert out.pixels[off + 2] == pad_rgba[2]
				assert out.pixels[off + 3] == pad_rgba[3]
			} else {
				assert out.pixels[off..off + 4] == [u8(220), 140, 40, 255]
			}
		}
	}
}
