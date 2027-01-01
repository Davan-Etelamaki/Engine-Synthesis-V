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

fn test_validate_postproc_and_resample_edge_branches() {
	// Direct validate_postproc_img error paths: 0/oversized dims, unsupported channels, length mismatch.
	bad_imgs := [
		core.DecodedPixels{
			pixels:   []u8{}
			width:    0
			height:   4
			channels: 3
		},
		core.DecodedPixels{
			pixels:   []u8{}
			width:    4
			height:   0
			channels: 3
		},
		core.DecodedPixels{
			pixels:   []u8{}
			width:    8193
			height:   1
			channels: 3
		},
		core.DecodedPixels{
			pixels:   []u8{}
			width:    1
			height:   8193
			channels: 3
		},
		core.DecodedPixels{
			pixels:   []u8{len: 4}
			width:    2
			height:   2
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
			pixels:   []u8{len: 11}
			width:    2
			height:   2
			channels: 3
		},
		core.DecodedPixels{
			pixels:   []u8{len: 13}
			width:    2
			height:   2
			channels: 3
		},
	]
	for i, bad in bad_imgs {
		mut failed := false
		validate_postproc_img(&bad, 'edge') or { failed = true }
		assert failed, 'validate_postproc_img must reject bad_imgs[${i}]'
	}
	mut nil_failed := false
	validate_postproc_img(unsafe { nil }, 'nil') or { nil_failed = true }
	assert nil_failed, 'validate_postproc_img must reject nil image'

	// Direct validate_postproc_dst boundary rejections.
	bad_dsts := [[0, 4]!, [-1, 4]!, [4, 0]!, [4, -2]!, [8193, 4]!, [4, 8193]!]
	for d in bad_dsts {
		mut failed := false
		validate_postproc_dst(d[0], d[1], 'edge') or { failed = true }
		assert failed, 'validate_postproc_dst must reject ${d[0]}x${d[1]}'
	}

	// Analytical kernel samples: sinc, lanczos3, catmull_rom.
	assert sinc_f64(0.0) == 1.0
	assert math.abs(sinc_f64(1.0)) < 1e-12
	assert lanczos3_kernel(0.0) == 1.0
	assert lanczos3_kernel(3.0) == 0.0
	assert lanczos3_kernel(-3.5) == 0.0
	assert catmull_rom_kernel(0.0) == 1.0
	assert catmull_rom_kernel(1.0) == 0.0
	assert math.abs(catmull_rom_kernel(1.5) - (-0.0625)) < 1e-12
	assert catmull_rom_kernel(2.0) == 0.0

	// Same-dims resize returns an independent bit-exact clone.
	grad := make_gradient_rgb(7, 5, 10, 20, 30)
	same_l := resize_lanczos3(&grad, 7, 5) or { panic(err) }
	same_b := resize_bicubic(&grad, 7, 5) or { panic(err) }
	assert same_l.pixels == grad.pixels
	assert same_b.pixels == grad.pixels

	// Non-flat 1-row image exercises src_len == 1 vertical upsampling and scale > 1 downscaling.
	mut strip_px := []u8{len: 10 * 1 * 3}
	for x := 0; x < 10; x++ {
		strip_px[x * 3] = u8(x * 25)
		strip_px[x * 3 + 1] = u8(255 - x * 20)
		strip_px[x * 3 + 2] = u8(x * 15)
	}
	strip := core.DecodedPixels{
		pixels:   strip_px
		width:    10
		height:   1
		channels: 3
		mime:     'image/png'
	}
	up_strip := resize_lanczos3(&strip, 10, 4) or { panic(err) }
	assert up_strip.width == 10 && up_strip.height == 4
	assert up_strip.pixels[0..3] == up_strip.pixels[30..33]
	down_strip := resize_bicubic(&strip, 2, 1) or { panic(err) }
	assert down_strip.width == 2 && down_strip.height == 1
	assert down_strip.pixels[3] > down_strip.pixels[0]

	// Bicubic RGBA resize keeps fully transparent pixels zeroed (out_a <= comp_alpha_eps).
	mut rgba := []u8{len: 6 * 6 * 4}
	for y := 0; y < 6; y++ {
		for x := 0; x < 6; x++ {
			off := (y * 6 + x) * 4
			if x == 0 && y == 0 {
				rgba[off] = 255
				rgba[off + 1] = 128
				rgba[off + 2] = 64
				rgba[off + 3] = 255
			}
		}
	}
	rgba_img := core.DecodedPixels{
		pixels:   rgba
		width:    6
		height:   6
		channels: 4
		mime:     'image/png'
	}
	bic_rgba := resize_bicubic(&rgba_img, 12, 12) or { panic(err) }
	far := (11 * 12 + 11) * 4
	assert bic_rgba.pixels[far..far + 4] == [u8(0), 0, 0, 0]
	corner := 0
	assert bic_rgba.pixels[corner + 3] > 200
	assert bic_rgba.pixels[corner] >= 245

	// 1x1 flat image exact preservation.
	one_px := make_const_rgb(1, 1, 12, 34, 56)
	one_up := resize_lanczos3(&one_px, 5, 3) or { panic(err) }
	assert one_up.pixels.len == 5 * 3 * 3
	assert one_up.pixels[0..3] == [u8(12), 34, 56]
	assert one_up.pixels[(14) * 3..] == [u8(12), 34, 56]
}

fn test_unsharp_levels_gamma_and_color_transfer_edge_branches() {
	// Build 8x8 RGBA step image with distinct non-255 alpha to confirm alpha preservation.
	w := 8
	h := 8
	mut rgba := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			v := if x >= 4 { u8(180) } else { u8(60) }
			rgba[off] = v
			rgba[off + 1] = u8(40 + y * 20)
			rgba[off + 2] = u8(100 + x * 10)
			rgba[off + 3] = u8(100 + y * 15)
		}
	}
	img := core.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}

	// Unsharp mask: amount=0 clone, threshold=255 skips edge, RGBA alpha verbatim, bad params rejected.
	us0 := apply_unsharp_mask(&img, 0.0, 2, 0) or { panic(err) }
	assert us0.pixels == img.pixels
	us_thr := apply_unsharp_mask(&img, 2.0, 1, 255) or { panic(err) }
	assert us_thr.pixels == img.pixels
	us_act := apply_unsharp_mask(&img, 1.5, 1, 0) or { panic(err) }
	assert us_act.pixels != img.pixels
	for i := 0; i < w * h; i++ {
		assert us_act.pixels[i * 4 + 3] == img.pixels[i * 4 + 3]
	}
	if _ := apply_unsharp_mask(&img, 10.1, 1, 0) {
		assert false, 'amount > 10 must fail'
	}
	if _ := apply_unsharp_mask(&img, f32(math.nan()), 1, 0) {
		assert false, 'NaN amount must fail'
	}
	if _ := apply_unsharp_mask(&img, f32(math.inf(1)), 1, 0) {
		assert false, 'Inf amount must fail'
	}
	if _ := apply_unsharp_mask(&img, 1.0, 65, 0) {
		assert false, 'radius > 64 must fail'
	}
	if _ := apply_unsharp_mask(&img, 1.0, 1, -1) {
		assert false, 'threshold < 0 must fail'
	}
	if _ := apply_unsharp_mask(&img, 1.0, 1, 256) {
		assert false, 'threshold > 255 must fail'
	}

	// Auto levels: constant G channel untouched, R and B stretched, alpha preserved.
	mut al_px := rgba.clone()
	for i := 0; i < w * h; i++ {
		al_px[i * 4 + 1] = 123
	}
	al_in := core.DecodedPixels{
		pixels:   al_px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	al_out := apply_auto_levels(&al_in) or { panic(err) }
	assert al_out.pixels[0] == 0 && al_out.pixels[(w - 1) * 4] == 255
	for i := 0; i < w * h; i++ {
		assert al_out.pixels[i * 4 + 1] == 123
		assert al_out.pixels[i * 4 + 3] == al_in.pixels[i * 4 + 3]
	}

	// Gamma: analytical midtone check for gamma=0.5 and gamma=2.0 + alpha preservation + bad inputs.
	g_half := apply_gamma(&img, 0.5) or { panic(err) }
	g_two := apply_gamma(&img, 2.0) or { panic(err) }
	want_half := core.clamp_u8_f64(math.pow(180.0 / 255.0, 2.0) * 255.0)
	want_two := core.clamp_u8_f64(math.pow(180.0 / 255.0, 0.5) * 255.0)
	assert g_half.pixels[4 * 4] == want_half
	assert g_two.pixels[4 * 4] == want_two
	assert g_half.pixels[4 * 4 + 3] == img.pixels[4 * 4 + 3]
	assert g_two.pixels[4 * 4 + 3] == img.pixels[4 * 4 + 3]
	if _ := apply_gamma(&img, 0.04) {
		assert false, 'gamma < 0.05 must fail'
	}
	if _ := apply_gamma(&img, 10.1) {
		assert false, 'gamma > 10 must fail'
	}
	if _ := apply_gamma(&img, f32(math.inf(1))) {
		assert false, 'Inf gamma must fail'
	}

	// Histogram and stats matching at strength=0.5 lie strictly between src and strength=1.0, preserving alpha.
	mut ref_px := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		ref_px[i * 4] = u8(210)
		ref_px[i * 4 + 1] = u8(200)
		ref_px[i * 4 + 2] = u8(220)
		ref_px[i * 4 + 3] = 255
	}
	ref_img := core.DecodedPixels{
		pixels:   ref_px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	hist_half := match_color_histogram(&img, &ref_img, 0.5) or { panic(err) }
	hist_full := match_color_histogram(&img, &ref_img, 1.0) or { panic(err) }
	assert hist_half.pixels[0] > img.pixels[0] && hist_half.pixels[0] < hist_full.pixels[0]
	assert hist_half.pixels[3] == img.pixels[3]

	st_half := match_color_stats(&img, &ref_img, 0.5) or { panic(err) }
	st_full := match_color_stats(&img, &ref_img, 1.0) or { panic(err) }
	assert st_half.pixels[0] > img.pixels[0] && st_half.pixels[0] < st_full.pixels[0]
	assert st_half.pixels[3] == img.pixels[3]

	// Flat src (s_std < 1e-6) maps cleanly to ref mean with no NaN/overflow.
	mut flat_rgba := []u8{len: 4 * 4 * 4}
	for i := 0; i < 16; i++ {
		flat_rgba[i * 4] = 50
		flat_rgba[i * 4 + 1] = 50
		flat_rgba[i * 4 + 2] = 50
		flat_rgba[i * 4 + 3] = 77
	}
	flat_in := core.DecodedPixels{
		pixels:   flat_rgba
		width:    4
		height:   4
		channels: 4
		mime:     'image/png'
	}
	st_flat := match_color_stats(&flat_in, &ref_img, 1.0) or { panic(err) }
	assert st_flat.pixels[0] == 210 && st_flat.pixels[1] == 200 && st_flat.pixels[2] == 220
	assert st_flat.pixels[3] == 77

	if _ := match_color_histogram(&img, &ref_img, 1.1) {
		assert false, 'histogram strength > 1 must fail'
	}
	if _ := match_color_histogram(&img, &ref_img, f32(math.nan())) {
		assert false, 'histogram NaN strength must fail'
	}
	if _ := match_color_stats(&img, &ref_img, -0.01) {
		assert false, 'stats strength < 0 must fail'
	}
	if _ := match_color_stats(&img, &ref_img, f32(math.nan())) {
		assert false, 'stats NaN strength must fail'
	}
}

fn test_extract_fg_alpha_strips_rgba_and_box_blur() {
	// Direct box_blur_mask_f64: radius=0 clones; radius=1 matches analytical impulse average.
	mut imp := []f64{len: 9}
	imp[4] = 9.0
	cloned := box_blur_mask_f64(imp, 3, 3, 0)
	assert cloned == imp
	blurred := box_blur_mask_f64(imp, 3, 3, 1)
	// Center window covers all 9 pixels -> 9/9 = 1.0; corner covers 4 pixels -> 9/4 = 2.25.
	assert math.abs(blurred[4] - 1.0) < 1e-12
	assert math.abs(blurred[0] - 2.25) < 1e-12

	// 1x1, 1x6, and 6x1 degenerate border branches.
	one := make_const_rgb(1, 1, 20, 40, 60)
	one_cut := extract_foreground_alpha(&one, 0, 0) or { panic(err) }
	assert one_cut.channels == 4 && one_cut.pixels[3] == 0

	tall := make_const_rgb(1, 6, 30, 60, 90)
	tall_cut := extract_foreground_alpha(&tall, 5, 0) or { panic(err) }
	assert tall_cut.pixels[3] == 0 && tall_cut.pixels[5 * 4 + 3] == 0

	wide := make_const_rgb(6, 1, 30, 60, 90)
	wide_cut := extract_foreground_alpha(&wide, 5, 0) or { panic(err) }
	assert wide_cut.pixels[3] == 0 && wide_cut.pixels[5 * 4 + 3] == 0

	// RGBA cutout multiplies existing alpha on interior subject while zeroing border background.
	w := 10
	h := 10
	mut px := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 4
			if x >= 3 && x < 7 && y >= 3 && y < 7 {
				px[off] = 220
				px[off + 1] = 20
				px[off + 2] = 20
				px[off + 3] = 128
			} else {
				// Dominant green border with one noisy blue corner pixel (median must pick green).
				if x == 0 && y == 0 {
					px[off] = 0
					px[off + 1] = 0
					px[off + 2] = 255
				} else {
					px[off] = 10
					px[off + 1] = 200
					px[off + 2] = 10
				}
				px[off + 3] = 255
			}
		}
	}
	rgba_img := core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	cut := extract_foreground_alpha(&rgba_img, 10, 0) or { panic(err) }
	assert cut.pixels[3] == 255, 'isolated blue corner pixel differs from green border median'
	assert cut.pixels[(0 * w + 5) * 4 + 3] == 0
	assert cut.pixels[(5 * w + 5) * 4 + 3] == 128

	if _ := extract_foreground_alpha(&rgba_img, 256, 0) {
		assert false, 'tolerance > 255 must fail'
	}
	if _ := extract_foreground_alpha(&rgba_img, 10, 65) {
		assert false, 'feather_px > 64 must fail'
	}
}

fn test_rotate_zoom_mkl_cas_grain_and_sym3_edges() {
	// Lanczos3 LUT symmetry, boundaries, and tail segment (idx == 23).
	assert lanczos3_lut_sample(0.0) == 1.0
	assert lanczos3_lut_sample(3.0) == 0.0
	assert lanczos3_lut_sample(3.5) == 0.0
	assert math.abs(lanczos3_lut_sample(-0.5) - lanczos3_lut_sample(0.5)) < 1e-12
	assert lanczos3_lut_sample(2.9) > 0.0 && lanczos3_lut_sample(2.9) < 0.02

	// sym3_eigen / sym3_pow verify orthogonality V^T V == I and reconstruction A == V D V^T.
	mat := [
		[4.0, 1.0, -0.5]!,
		[1.0, 3.0, 0.25]!,
		[-0.5, 0.25, 2.0]!,
	]!
	evals, v := sym3_eigen(mat)
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			mut dot := 0.0
			mut recon := 0.0
			for k := 0; k < 3; k++ {
				dot += v[k][i] * v[k][j]
				recon += v[i][k] * evals[k] * v[j][k]
			}
			want_id := if i == j { 1.0 } else { 0.0 }
			assert math.abs(dot - want_id) < 1e-10
			assert math.abs(recon - mat[i][j]) < 1e-10
		}
	}
	mat_sqrt := sym3_pow(mat, 0.5, 1e-9)
	sq := mat3_mul(mat_sqrt, mat_sqrt)
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			assert math.abs(sq[i][j] - mat[i][j]) < 1e-9
		}
	}

	// zoom=1, deg=0 returns bit-exact clone.
	grad := make_gradient_rgb(7, 4, 5, 15, 25)
	id_rz := rotate_and_zoom_lanczos3(&grad, 1.0, 0.0) or { panic(err) }
	assert id_rz.pixels == grad.pixels

	// Odd (w - h) = 3 with deg=90/-90 bypasses integer path and runs full LUT resampling.
	r90_odd := rotate_and_zoom_lanczos3(&grad, 1.0, 90.0) or { panic(err) }
	assert r90_odd.width == 7 && r90_odd.height == 4 && r90_odd.pixels != grad.pixels

	// zoom < 1.0 with arbitrary angle exercises anti-aliasing filter_scale expansion.
	zoom_out := rotate_and_zoom_lanczos3(&grad, 0.6, 23.5) or { panic(err) }
	assert zoom_out.width == 7 && zoom_out.height == 4 && zoom_out.pixels != grad.pixels

	// RGBA arbitrary rotation/zoom resamples in premultiplied linear light (zero dark halo on transparent edge).
	mut red_edge := []u8{len: 16 * 16 * 4}
	for y := 0; y < 16; y++ {
		for x := 0; x < 8; x++ {
			off := (y * 16 + x) * 4
			red_edge[off] = 255
			red_edge[off + 3] = 255
		}
	}
	red_edge_img := core.DecodedPixels{
		pixels:   red_edge
		width:    16
		height:   16
		channels: 4
		mime:     'image/png'
	}
	rot_rgba := rotate_and_zoom_lanczos3(&red_edge_img, 1.15, 27.0) or { panic(err) }
	mut seen_opaque := 0
	mut seen_clear := 0
	for i := 0; i < 16 * 16; i++ {
		a := rot_rgba.pixels[i * 4 + 3]
		if a > 0 {
			seen_opaque++
			assert rot_rgba.pixels[i * 4] >= 254, 'dark halo R=${rot_rgba.pixels[i * 4]} a=${a}'
			assert rot_rgba.pixels[i * 4 + 1] == 0 && rot_rgba.pixels[i * 4 + 2] == 0
		} else {
			seen_clear++
			assert rot_rgba.pixels[i * 4..i * 4 + 4] == [u8(0), 0, 0, 0]
		}
	}
	assert seen_opaque > 0 && seen_clear > 0

	if _ := rotate_and_zoom_lanczos3(&grad, 0.49, 0.0) {
		assert false, 'zoom < 0.5 must fail'
	}
	if _ := rotate_and_zoom_lanczos3(&grad, 4.01, 0.0) {
		assert false, 'zoom > 4.0 must fail'
	}
	if _ := rotate_and_zoom_lanczos3(&grad, f32(math.nan()), 0.0) {
		assert false, 'NaN zoom must fail'
	}
	if _ := rotate_and_zoom_lanczos3(&grad, 1.0, -180.1) {
		assert false, 'deg < -180 must fail'
	}
	if _ := rotate_and_zoom_lanczos3(&grad, 1.0, 180.1) {
		assert false, 'deg > 180 must fail'
	}
	if _ := rotate_and_zoom_lanczos3(&grad, 1.0, f32(math.nan())) {
		assert false, 'NaN deg must fail'
	}

	// MKL / CAS / Film grain RGBA alpha preservation & parameter validation.
	mut rgba_px := []u8{len: 6 * 6 * 4}
	for y := 0; y < 6; y++ {
		for x := 0; x < 6; x++ {
			off := (y * 6 + x) * 4
			rgba_px[off] = u8(40 + x * 30)
			rgba_px[off + 1] = u8(60 + y * 25)
			rgba_px[off + 2] = u8(80 + (x + y) * 15)
			rgba_px[off + 3] = u8(90 + x * 20)
		}
	}
	rgba := core.DecodedPixels{
		pixels:   rgba_px
		width:    6
		height:   6
		channels: 4
		mime:     'image/png'
	}
	flat_ref := make_const_rgb(6, 6, 150, 120, 90)
	mkl_half := apply_color_match_mkl(&rgba, &flat_ref, 0.5) or { panic(err) }
	assert mkl_half.pixels[3] == rgba.pixels[3]
	if _ := apply_color_match_mkl(&rgba, &flat_ref, -0.1) {
		assert false
	}
	if _ := apply_color_match_mkl(&rgba, &flat_ref, f32(math.nan())) {
		assert false
	}

	black := make_const_rgb(4, 4, 0, 0, 0)
	cas_blk := apply_cas_sharpen(&black, 1.0) or { panic(err) }
	assert cas_blk.pixels == black.pixels
	cas_rgba := apply_cas_sharpen(&rgba, 0.6) or { panic(err) }
	assert cas_rgba.pixels[3] == rgba.pixels[3]
	if _ := apply_cas_sharpen(&rgba, 1.01) {
		assert false
	}
	if _ := apply_cas_sharpen(&rgba, f32(math.nan())) {
		assert false
	}

	fg_col := apply_film_grain(&rgba, 0.08, 1.0, 55) or { panic(err) }
	assert fg_col.pixels[3] == rgba.pixels[3]
	assert fg_col.pixels != rgba.pixels
	if _ := apply_film_grain(&rgba, -0.01, 0.5, 1) {
		assert false
	}
	if _ := apply_film_grain(&rgba, f32(math.nan()), 0.5, 1) {
		assert false
	}
	if _ := apply_film_grain(&rgba, 0.1, -0.01, 1) {
		assert false
	}
	if _ := apply_film_grain(&rgba, 0.1, 1.01, 1) {
		assert false
	}
	if _ := apply_film_grain(&rgba, 0.1, f32(math.nan()), 1) {
		assert false
	}
}

fn test_sample_resize_premul_bilinear_and_edit_modes() {
	// Invalid inputs to sample_rgba_premul_bilinear.
	assert sample_rgba_premul_bilinear([]u8{}, 0, 2, 0.0, 0.0) == [4]u8{}
	assert sample_rgba_premul_bilinear([]u8{}, 2, 0, 0.0, 0.0) == [4]u8{}
	assert sample_rgba_premul_bilinear([]u8{len: 8}, 2, 2, 0.0, 0.0) == [4]u8{}

	// 2x1: left opaque red (255,0,0,255), right transparent black (0,0,0,0).
	two := [u8(255), 0, 0, 255, 0, 0, 0, 0]
	assert sample_rgba_premul_bilinear(two, 2, 1, math.inf(1), 0.0) == [4]u8{}
	assert sample_rgba_premul_bilinear(two, 2, 1, math.inf(-1), 0.0) == [4]u8{}
	assert sample_rgba_premul_bilinear(two, 2, 1, -0.51, 0.0) == [4]u8{}
	assert sample_rgba_premul_bilinear(two, 2, 1, 1.51, 0.0) == [4]u8{}
	assert sample_rgba_premul_bilinear(two, 2, 1, -0.5, 0.0) == [u8(255), 0, 0, 255]!
	assert sample_rgba_premul_bilinear(two, 2, 1, 1.0, 0.0) == [4]u8{}
	// Midpoint alpha-weighted sample must remain pure red with alpha ~128 (zero dark bleed).
	mid := sample_rgba_premul_bilinear(two, 2, 1, 0.5, 0.0)
	assert mid[0] == 255 && mid[1] == 0 && mid[2] == 0 && mid[3] >= 127 && mid[3] <= 128

	// resize_rgba_premul_bilinear validation, same-dims clone, and active resample.
	if _ := resize_rgba_premul_bilinear(two, 0, 1, 2, 1) {
		assert false
	}
	if _ := resize_rgba_premul_bilinear(two, 2, 1, 0, 1) {
		assert false
	}
	if _ := resize_rgba_premul_bilinear(two, 2, 2, 4, 4) {
		assert false
	}
	same_rb := resize_rgba_premul_bilinear(two, 2, 1, 2, 1) or { panic(err) }
	assert same_rb == two
	up_rb := resize_rgba_premul_bilinear(two, 2, 1, 4, 2) or { panic(err) }
	assert up_rb.len == 4 * 2 * 4
	for i := 0; i < 8; i++ {
		if up_rb[i * 4 + 3] > 0 {
			assert up_rb[i * 4] == 255 && up_rb[i * 4 + 1] == 0 && up_rb[i * 4 + 2] == 0
		}
	}

	// resize_pixels_for_edit_mode validation errors.
	if _ := resize_pixels_for_edit_mode(unsafe { nil }, 4, 4, .pad, [4]u8{}, false) {
		assert false, 'nil src must fail'
	}
	bad_ch := core.DecodedPixels{
		pixels:   []u8{len: 20}
		width:    2
		height:   2
		channels: 5
	}
	if _ := resize_pixels_for_edit_mode(&bad_ch, 4, 4, .stretch, [4]u8{}, false) {
		assert false, 'channels=5 must fail'
	}
	short_rgb := core.DecodedPixels{
		pixels:   []u8{len: 10}
		width:    2
		height:   2
		channels: 3
	}
	if _ := resize_pixels_for_edit_mode(&short_rgb, 4, 4, .stretch, [4]u8{}, false) {
		assert false, 'short buffer must fail'
	}
	rgb := make_gradient_rgb(8, 4, 20, 10, 5)
	if _ := resize_pixels_for_edit_mode(&rgb, 0, 4, .stretch, [4]u8{}, false) {
		assert false, 'target_w=0 must fail'
	}
	if _ := resize_pixels_for_edit_mode(&rgb, 4, -1, .crop, [4]u8{}, false) {
		assert false, 'target_h<0 must fail'
	}

	// Same-dims clone and resize reject unsupported channels and dims > 8192 consistently.
	gray1 := core.DecodedPixels{
		pixels:   [u8(10), 20, 30, 40]
		width:    2
		height:   2
		channels: 1
	}
	if _ := resize_pixels_for_edit_mode(&gray1, 2, 2, .stretch, [4]u8{}, false) {
		assert false, '1-channel same-dims must fail consistently with resize paths'
	}
	if _ := resize_pixels_for_edit_mode(&rgb, 8193, 4, .stretch, [4]u8{}, false) {
		assert false, 'target_w > 8192 must fail'
	}
	if _ := resize_pixels_for_edit_mode(&rgb, 8, 8193, .pad, [4]u8{}, false) {
		assert false, 'target_h > 8192 must fail'
	}
	rgb_same := resize_pixels_for_edit_mode(&rgb, 8, 4, .stretch, [4]u8{}, false) or { panic(err) }
	assert rgb_same.pixels == rgb.pixels

	stretched := resize_pixels_for_edit_mode(&rgb, 4, 4, .stretch, [4]u8{}, false) or { panic(err) }
	assert stretched.width == 4 && stretched.height == 4 && stretched.channels == 3

	// .crop wide 8x4 -> 4x4 crops left/right edges and keeps middle columns.
	cropped := resize_pixels_for_edit_mode(&rgb, 4, 4, .crop, [4]u8{}, false) or { panic(err) }
	assert cropped.width == 4 && cropped.height == 4
	assert cropped.pixels[0] > rgb.pixels[0] + 40

	// .pad RGB edge_pad_rgb=true replicates border rows into top/bottom letterbox bars.
	pad_edge := resize_pixels_for_edit_mode(&rgb, 8, 8, .pad, [4]u8{}, true) or { panic(err) }
	assert pad_edge.pixels[0..3] == rgb.pixels[0..3]
	assert pad_edge.pixels[(7 * 8 + 7) * 3..(7 * 8 + 7) * 3 + 3] == rgb.pixels[(3 * 8 + 7) * 3..]

	// .pad RGB edge_pad_rgb=false with non-zero pad color and zero pad color.
	pad_col := resize_pixels_for_edit_mode(&rgb, 8, 8, .pad, [u8(9), 88, 177, 255]!, false) or {
		panic(err)
	}
	assert pad_col.pixels[0..3] == [u8(9), 88, 177]
	pad_zero := resize_pixels_for_edit_mode(&rgb, 8, 8, .pad, [4]u8{}, false) or { panic(err) }
	assert pad_zero.pixels[0..3] == [u8(0), 0, 0]

	// .pad RGBA with zero pad_rgba leaves letterbox rows transparent black.
	mut src4_px := []u8{len: 8 * 4 * 4}
	for i := 0; i < 32; i++ {
		src4_px[i * 4] = 100
		src4_px[i * 4 + 1] = 150
		src4_px[i * 4 + 2] = 200
		src4_px[i * 4 + 3] = 255
	}
	src4 := core.DecodedPixels{
		pixels:   src4_px
		width:    8
		height:   4
		channels: 4
		mime:     'image/png'
	}
	pad4_zero := resize_pixels_for_edit_mode(&src4, 8, 8, .pad, [4]u8{}, false) or { panic(err) }
	assert pad4_zero.pixels[0..4] == [u8(0), 0, 0, 0]
	assert pad4_zero.pixels[(4 * 8 + 4) * 4..((4 * 8 + 4) * 4) + 4] == [u8(100), 150, 200, 255]
}
