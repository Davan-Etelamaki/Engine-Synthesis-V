// Scope: Analytical oracle proofs for classical image filters, area downscaling, and geodesic feathering.
// Targets: van Herk morphology, Huang median, integral-image Kuwahara, Lindeberg Gaussian, 3-pass box blur,
//          premultiplied-alpha integer area downscaling, geodesic edge-aware mask feathering, workflow wiring.
// Invariants: van Herk == brute-force erode/dilate, Huang == sorted median, Lindeberg sum == 1.0,
//             zero dark halos on premultiplied downscale, geodesic feather stops cleanly at strong edges.
module ops

import math
import diffusion.core

fn brute_force_morph_2d(pixels []u8, w int, h int, ch int, r int, is_dilate bool) []u8 {
	mut out := []u8{len: pixels.len}
	for y in 0 .. h {
		for x in 0 .. w {
			for c in 0 .. ch {
				mut best := if is_dilate { u8(0) } else { u8(255) }
				for dy in -r .. r + 1 {
					sy := core.clamp_i(y + dy, 0, h - 1)
					for dx in -r .. r + 1 {
						sx := core.clamp_i(x + dx, 0, w - 1)
						v := pixels[(sy * w + sx) * ch + c]
						if is_dilate {
							if v > best {
								best = v
							}
						} else {
							if v < best {
								best = v
							}
						}
					}
				}
				out[(y * w + x) * ch + c] = best
			}
		}
	}
	return out
}

fn brute_force_median_2d(pixels []u8, w int, h int, ch int, r int) []u8 {
	win := 2 * r + 1
	half := (win * win) / 2
	mut out := []u8{len: pixels.len}
	mut buf := []u8{len: win * win}
	for y in 0 .. h {
		for x in 0 .. w {
			for c in 0 .. ch {
				mut k := 0
				for dy in -r .. r + 1 {
					sy := core.clamp_i(y + dy, 0, h - 1)
					for dx in -r .. r + 1 {
						sx := core.clamp_i(x + dx, 0, w - 1)
						buf[k] = pixels[(sy * w + sx) * ch + c]
						k++
					}
				}
				buf.sort()
				out[(y * w + x) * ch + c] = buf[half]
			}
		}
	}
	return out
}

fn make_deterministic_test_img(w int, h int, ch int) []u8 {
	mut pix := []u8{len: w * h * ch}
	mut state := u32(0x13579BDF)
	for i in 0 .. pix.len {
		state = state * 1664525 + 1013904223
		pix[i] = u8((state >> 24) & 0xFF)
	}
	return pix
}

fn test_van_herk_morphology_matches_brute_force_oracle() {
	w := 23
	h := 19
	for ch in [1, 3, 4] {
		img := make_deterministic_test_img(w, h, ch)
		for r in [1, 2, 3, 5] {
			eroded := morph_erode_u8(img, w, h, ch, r) or { panic(err) }
			oracle_e := brute_force_morph_2d(img, w, h, ch, r, false)
			assert eroded == oracle_e, 'erode mismatch ch=${ch} r=${r}'

			dilated := morph_dilate_u8(img, w, h, ch, r) or { panic(err) }
			oracle_d := brute_force_morph_2d(img, w, h, ch, r, true)
			assert dilated == oracle_d, 'dilate mismatch ch=${ch} r=${r}'

			opened := morph_open_u8(img, w, h, ch, r) or { panic(err) }
			oracle_open := brute_force_morph_2d(oracle_e, w, h, ch, r, true)
			assert opened == oracle_open, 'open mismatch ch=${ch} r=${r}'

			closed := morph_close_u8(img, w, h, ch, r) or { panic(err) }
			oracle_close := brute_force_morph_2d(oracle_d, w, h, ch, r, false)
			assert closed == oracle_close, 'close mismatch ch=${ch} r=${r}'
		}
	}
}

fn test_huang_median_matches_sorted_oracle() {
	w := 17
	h := 15
	for ch in [1, 3] {
		img := make_deterministic_test_img(w, h, ch)
		for r in [1, 2, 3] {
			med := huang_median_filter_u8(img, w, h, ch, r) or { panic(err) }
			oracle := brute_force_median_2d(img, w, h, ch, r)
			assert med == oracle, 'huang median mismatch ch=${ch} r=${r}'
		}
	}
}

fn test_kuwahara_preserves_sharp_edge_and_smooths_flat_regions() {
	w := 20
	h := 16
	mut img := []u8{len: w * h * 3}
	for y in 0 .. h {
		for x in 0 .. w {
			idx := (y * w + x) * 3
			// Sharp vertical edge at x = 10; slight deterministic texture on each side
			noise := if ((x + y) & 1) == 0 { 4 } else { -4 }
			base_v := if x < 10 { 30 } else { 220 }
			v := u8(core.clamp_i(base_v + noise, 0, 255))
			img[idx] = v
			img[idx + 1] = v
			img[idx + 2] = v
		}
	}
	out := kuwahara_filter_u8(img, w, h, 3, 2) or { panic(err) }
	// On left of edge (x=9), least-variance quadrant is strictly left -> stays near 30 (not blurred to 125!)
	left_val := int(out[(8 * w + 9) * 3])
	right_val := int(out[(8 * w + 10) * 3])
	assert left_val <= 36, 'expected sharp dark side at x=9, got ${left_val}'
	assert right_val >= 214, 'expected sharp bright side at x=10, got ${right_val}'
}

fn test_lindeberg_discrete_gaussian_and_3pass_box_blur() {
	for sigma in [0.5, 1.0, 2.0, 4.5] {
		k := lindeberg_discrete_gaussian_kernel(sigma, 64) or { panic(err) }
		assert k.len % 2 == 1
		mut sum := 0.0
		for v in k {
			assert v >= 0.0
			sum += v
		}
		assert math.abs(sum - 1.0) < 1.0e-12, 'kernel sum=${sum} for sigma=${sigma}'
		// Symmetry
		for i in 0 .. k.len / 2 {
			assert math.abs(k[i] - k[k.len - 1 - i]) < 1.0e-15
		}
	}
	// Check exact modified Bessel value for t = 1.0: exp(-1) * I_0(1) ~= 0.4657596075936405
	k1 := lindeberg_discrete_gaussian_kernel(1.0, 32) or { panic(err) }
	center := k1[k1.len / 2]
	assert math.abs(center - 0.4657596075936405) < 1.0e-9, 'T(0; 1) got ${center}'

	// Constant field invariance for both Lindeberg Gaussian and 3-pass box blur
	w := 16
	h := 16
	const_img := []f32{len: w * h, init: f32(0.42)}
	g_out := lindeberg_gaussian_blur_f32(const_img, w, h, 1, 2.0) or { panic(err) }
	b_out := box_blur_3pass_f32(const_img, w, h, 1, 2.0) or { panic(err) }
	for i in 0 .. const_img.len {
		assert math.abs(g_out[i] - 0.42) < 1.0e-5
		assert math.abs(b_out[i] - 0.42) < 1.0e-5
	}

	// Impulse response of 3-pass box blur approximates Lindeberg Gaussian
	mut impulse := []f32{len: w * h}
	impulse[8 * w + 8] = 1.0
	gi := lindeberg_gaussian_blur_f32(impulse, w, h, 1, 1.5) or { panic(err) }
	bi := box_blur_3pass_f32(impulse, w, h, 1, 1.5) or { panic(err) }
	assert gi[8 * w + 8] > gi[8 * w + 10]
	assert bi[8 * w + 8] > bi[8 * w + 10]
	assert math.abs(gi[8 * w + 8] - bi[8 * w + 8]) < 0.03
}

fn test_premul_integer_area_downscale_zero_dark_halo_and_zero_drift() {
	// 2x2 RGBA: left column opaque pure red (255,0,0,255), right column transparent black (0,0,0,0)
	// Downscaling to 1x1 must preserve pure red RGB=(255,0,0) with alpha=128 (zero dark halo!).
	src := [
		u8(255),
		0,
		0,
		255,
		0,
		0,
		0,
		0,
		255,
		0,
		0,
		255,
		0,
		0,
		0,
		0,
	]
	dst := downscale_area_premul_rgba(src, 2, 2, 1, 1) or { panic(err) }
	assert dst.len == 4
	assert dst[0] == 255, 'dark halo detected: R=${dst[0]}'
	assert dst[1] == 0
	assert dst[2] == 0
	assert dst[3] == 128

	// Non-integer ratio (7x5 -> 3x2) on constant RGBA must have zero rounding drift
	mut uniform := []u8{len: 7 * 5 * 4}
	for i in 0 .. 7 * 5 {
		uniform[i * 4] = 173
		uniform[i * 4 + 1] = 89
		uniform[i * 4 + 2] = 211
		uniform[i * 4 + 3] = 200
	}
	u_dst := downscale_area_premul_rgba(uniform, 7, 5, 3, 2) or { panic(err) }
	for i in 0 .. 3 * 2 {
		assert u_dst[i * 4] == 173
		assert u_dst[i * 4 + 1] == 89
		assert u_dst[i * 4 + 2] == 211
		assert u_dst[i * 4 + 3] == 200
	}
}

fn test_geodesic_edge_aware_mask_feathering_stops_at_strong_edge() {
	w := 24
	h := 12
	mut mask := []f32{len: w * h}
	mut guide := []u8{len: w * h * 3}
	// Foreground mask in x in [6, 11]; strong color edge at x = 12 (black left, white right).
	for y in 0 .. h {
		for x in 0 .. w {
			idx := y * w + x
			if x >= 6 && x <= 11 {
				mask[idx] = 1.0
			}
			v := if x < 12 { u8(10) } else { u8(245) }
			guide[idx * 3] = v
			guide[idx * 3 + 1] = v
			guide[idx * 3 + 2] = v
		}
	}
	// With strong edge weight, feather should bleed smoothly left (x=4,5) where color is uniform,
	// and stop cleanly at the strong edge on the right (x=12,13).
	feathered := geodesic_feather_mask(mask, guide, w, h, 6.0, 20.0) or { panic(err) }
	left_bleed := feathered[6 * w + 4]
	right_across_edge := feathered[6 * w + 12]
	assert left_bleed > 0.5, 'expected smooth feather on uniform side, got ${left_bleed}'
	assert right_across_edge < 0.05, 'expected feather to stop at strong edge, got ${right_across_edge}'

	// With edge_weight == 0, Euclidean feathering bleeds symmetrically on both sides.
	euclid := geodesic_feather_mask(mask, guide, w, h, 6.0, 0.0) or { panic(err) }
	assert euclid[6 * w + 12] > 0.7, 'expected symmetric Euclidean feather when edge_weight=0'

	// Live workflow wiring check
	wf_mask := prepare_workflow_geodesic_mask(mask, guide, w, h, 1, 5.0, 15.0) or { panic(err) }
	assert wf_mask.len == w * h
	wf_img := apply_workflow_image_filter_u8(guide, w, h, 3, .lindeberg_gaussian, 1, 1.2) or {
		panic(err)
	}
	assert wf_img.len == guide.len
	wf_box := apply_workflow_image_filter_u8(guide, w, h, 3, .box_blur_3pass, 1, 1.2) or {
		panic(err)
	}
	assert wf_box.len == guide.len
}

fn test_large_64x64_gpu_dispatch_paths_numerical_parity() {
	w := 64
	h := 64
	n := w * h

	// 1. Lindeberg Gaussian blur on 64x64 (w*h == 4096 -> exercises GPU path under -d cuda)
	// Use a non-constant centered impulse + smooth wave input so kernel math is verified.
	sigma := 1.5
	mut src_f32 := []f32{len: n * 3}
	mut sum_in := 0.0
	mut max_in := 0.0
	for y in 0 .. h {
		for x in 0 .. w {
			base := (y * w + x) * 3
			wave := 0.25 + 0.1 * math.sin(f64(x) * 0.3) * math.cos(f64(y) * 0.25)
			imp := if x == 32 && y == 32 { 4.0 } else { 0.0 }
			for c in 0 .. 3 {
				v := f32(wave + imp * f64(c + 1) * 0.25)
				src_f32[base + c] = v
				sum_in += f64(v)
				if f64(v) > max_in {
					max_in = f64(v)
				}
			}
		}
	}
	blurred := lindeberg_gaussian_blur_f32(src_f32, w, h, 3, sigma) or { panic(err) }
	assert blurred.len == src_f32.len
	mut sum_out := 0.0
	mut max_out := 0.0
	for v in blurred {
		sum_out += f64(v)
		if f64(v) > max_out {
			max_out = f64(v)
		}
	}
	assert math.abs(sum_out - sum_in) / sum_in < 1.0e-4, 'Gaussian blur energy drift: in=${sum_in} out=${sum_out}'
	assert max_out < max_in * 0.5, 'Gaussian blur did not attenuate impulse peak: max_in=${max_in} max_out=${max_out}'
	// Independent CPU separable oracle using lindeberg_discrete_gaussian_kernel.
	max_r := int(math.ceil(4.0 * sigma + 2.0))
	kern := lindeberg_discrete_gaussian_kernel(sigma, max_r) or { panic(err) }
	kr := kern.len / 2
	mut tmp_cpu := []f32{len: n * 3}
	mut ref_cpu := []f32{len: n * 3}
	for y in 0 .. h {
		for x in 0 .. w {
			for c in 0 .. 3 {
				mut acc := 0.0
				for k in -kr .. kr + 1 {
					sx := core.clamp_i(x + k, 0, w - 1)
					acc += kern[k + kr] * f64(src_f32[(y * w + sx) * 3 + c])
				}
				tmp_cpu[(y * w + x) * 3 + c] = f32(acc)
			}
		}
	}
	mut blur_max_abs := 0.0
	for y in 0 .. h {
		for x in 0 .. w {
			for c in 0 .. 3 {
				mut acc := 0.0
				for k in -kr .. kr + 1 {
					sy := core.clamp_i(y + k, 0, h - 1)
					acc += kern[k + kr] * f64(tmp_cpu[(sy * w + x) * 3 + c])
				}
				idx := (y * w + x) * 3 + c
				ref_cpu[idx] = f32(acc)
				d := math.abs(f64(blurred[idx] - ref_cpu[idx]))
				if d > blur_max_abs {
					blur_max_abs = d
				}
			}
		}
	}
	assert blur_max_abs < 1.0e-4, 'Gaussian blur GPU vs CPU parity mismatch: max_abs=${blur_max_abs}'

	// 2. Premultiplied area downscale 64x64 -> 32x32 (exercises GPU path under -d cuda)
	mut rgba := []u8{len: n * 4}
	for y in 0 .. h {
		for x in 0 .. w {
			idx := (y * w + x) * 4
			if x < 32 {
				rgba[idx] = 255
				rgba[idx + 1] = 0
				rgba[idx + 2] = 0
				rgba[idx + 3] = 255
			} else {
				rgba[idx] = 0
				rgba[idx + 1] = 0
				rgba[idx + 2] = 0
				rgba[idx + 3] = 0
			}
		}
	}
	down := downscale_area_premul_rgba(rgba, w, h, 32, 32) or { panic(err) }
	assert down.len == 32 * 32 * 4
	assert down[0] == 255 && down[1] == 0 && down[2] == 0 && down[3] == 255
	assert down[(16 * 32 + 31) * 4 + 3] == 0

	// 3. Geodesic feathering on 64x64 (exercises GPU path under -d cuda)
	mut mask := []f32{len: n}
	mut guide := []u8{len: n * 3}
	for y in 0 .. h {
		for x in 0 .. w {
			idx := y * w + x
			if x >= 16 && x < 32 {
				mask[idx] = 1.0
			}
			v := if x < 32 { u8(15) } else { u8(240) }
			guide[idx * 3] = v
			guide[idx * 3 + 1] = v
			guide[idx * 3 + 2] = v
		}
	}
	feath := geodesic_feather_mask(mask, guide, w, h, 6.0, 20.0) or { panic(err) }
	assert feath[32 * w + 14] > 0.5, 'expected uniform-side feather, got ${feath[32 * w + 14]}'
	assert feath[32 * w + 32] < 0.05, 'expected edge stop at x=32, got ${feath[32 * w + 32]}'

	// Verify RMS vs Euclidean color-gradient parity on a moderate color step (delta=0.5 per channel,
	// RMS = 0.5, edge_weight = 4.0 -> 1-step geodesic cost = 1.0 + 4.0*0.5 = 3.0; at radius=6.0 ->
	// t = 0.5 -> smoothstep(0.5) = 0.5 -> expected feather == 0.5 on both CPU and GPU).
	mut guide_mid := []u8{len: n * 3}
	for y in 0 .. h {
		for x in 0 .. w {
			idx := y * w + x
			v := if x < 32 { u8(0) } else { u8(128) }
			guide_mid[idx * 3] = v
			guide_mid[idx * 3 + 1] = v
			guide_mid[idx * 3 + 2] = v
		}
	}
	feath_mid := geodesic_feather_mask(mask, guide_mid, w, h, 6.0, 4.0) or { panic(err) }
	assert math.abs(feath_mid[32 * w + 32] - 0.5) < 0.03, 'GPU/CPU edge weight parity mismatch: got ${feath_mid[32 * w + 32]}'

	// Verify radius > 62.0 does not truncate at 64 steps (falls back cleanly to 4-sweep CPU)
	w_wide := 100
	h_wide := 42
	mut mask_wide := []f32{len: w_wide * h_wide}
	mask_wide[21 * w_wide + 0] = 1.0
	guide_wide := []u8{len: w_wide * h_wide * 3, init: u8(100)}
	feath_wide := geodesic_feather_mask(mask_wide, guide_wide, w_wide, h_wide, 80.0, 0.0) or {
		panic(err)
	}
	// At x = 70 (distance 70 < radius 80), smoothstep(70/80) = 0.95703 -> feather ~= 0.043 > 0.02
	assert feath_wide[21 * w_wide + 70] > 0.02, 'radius > 62 truncated on wide image: got ${feath_wide[21 * w_wide + 70]}'
}

fn test_lindeberg_rejects_invalid_sigma_and_guards_subnormal() {
	data := []f32{len: 16, init: f32(0.5)}
	for bad_sigma in [-1.0, math.nan(), math.inf(1), math.inf(-1)] {
		mut failed := false
		_ = lindeberg_gaussian_blur_f32(data, 4, 4, 1, bad_sigma) or {
			failed = true
			[]f32{}
		}
		assert failed, 'expected error for sigma=${bad_sigma}'
	}
	// Subnormal sigma where sigma*sigma underflows to 0.0 must return identity [1.0] cleanly
	k_sub := lindeberg_discrete_gaussian_kernel(1.0e-200, 16) or { panic(err) }
	assert k_sub.len == 1 && k_sub[0] == 1.0
	b_sub := lindeberg_gaussian_blur_f32(data, 4, 4, 1, 1.0e-200) or { panic(err) }
	assert b_sub == data
}

fn test_filters_arena_overflow_guards() {
	assert (filters_align_256_u64(0) or { panic(err) }) == 0
	assert (filters_align_256_u64(1) or { panic(err) }) == 256
	assert (filters_align_256_u64(255) or { panic(err) }) == 256
	assert (filters_align_256_u64(256) or { panic(err) }) == 256
	assert (filters_align_256_u64(max_u64 - 255) or { panic(err) }) == max_u64 - 255
	if _ := filters_align_256_u64(max_u64 - 254) {
		assert false, 'filters_align_256_u64 must fail on overflow'
	}
	assert (filters_add_u64(max_u64 - 1, 1) or { panic(err) }) == max_u64
	if _ := filters_add_u64(max_u64 - 1, 2) {
		assert false, 'filters_add_u64 must fail on overflow'
	}
}
