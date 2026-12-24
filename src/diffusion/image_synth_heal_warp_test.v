// Scope: Analytical and directional oracle tests for premultiplied resampling, push-pull spot heal,
// frequency-separated healing, non-degrading liquify field + reconstruct, and 4x4 Bezier mesh warp.
// Targets: sample_rgba_premul_bilinear, resize_rgba_premul_bilinear, spot_heal_push_pull_rgba,
// frequency_separated_heal_rgba, LiquifyField, mesh_warp_bezier_rgba, clean.spot_heal, xform.mesh_warp.
// Invariants: zero dark halo on alpha edges, >95% hole MSE drop, low-freq tone preservation on
// freq-sep heal, reconstruct convergence without blur, and identity/corner accuracy on mesh warp.
module diffusion

import math

fn hw_test_mse_in_mask(a []u8, b []u8, mask []u8, w int, h int) f64 {
	mut sum := 0.0
	mut cnt := 0
	for i := 0; i < w * h; i++ {
		if mask[i] == 0 {
			continue
		}
		o := i * 4
		for c := 0; c < 3; c++ {
			d := f64(a[o + c]) - f64(b[o + c])
			sum += d * d
		}
		cnt += 3
	}
	return if cnt > 0 { sum / f64(cnt) } else { 0.0 }
}

fn test_premultiplied_bilinear_has_zero_dark_halo_at_alpha_edge() {
	// 2x1 image: left pixel pure red opaque (255,0,0,255), right pixel transparent black (0,0,0,0).
	src := [u8(255), 0, 0, 255, 0, 0, 0, 0]
	mid := sample_rgba_premul_bilinear(src, 2, 1, 0.5, 0.0)
	// Alpha must be ~128, AND red channel must remain 255 (zero dark halo!).
	assert mid[0] == 255, 'expected zero dark halo (R=255), got R=${mid[0]}'
	assert mid[1] == 0 && mid[2] == 0
	assert mid[3] >= 127 && mid[3] <= 128

	// Resize 2x2 -> 4x2 preserves pure red RGB across the semi-transparent edge.
	src2 := [
		u8(255), 0, 0, 255, 0, 0, 0, 0,
		255, 0, 0, 255, 0, 0, 0, 0,
	]
	resized := resize_rgba_premul_bilinear(src2, 2, 2, 4, 2) or { panic(err) }
	for x := 0; x < 4; x++ {
		o := x * 4
		if resized[o + 3] > 0 {
			assert resized[o] == 255, 'dark halo detected at x=${x}: R=${resized[o]} A=${resized[o + 3]}'
		}
	}
}

fn test_spot_heal_push_pull_jacobi_and_texture_transfer() {
	w := 40
	h := 40
	mut gt := []u8{len: w * h * 4}
	// Smooth ramp + deterministic high-frequency texture.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			base := 80 + x * 2 + y
			grain := if ((x + y) % 2) == 0 { 12 } else { -12 }
			v := clamp_u8_val(f64(base + grain))
			gt[o], gt[o + 1], gt[o + 2], gt[o + 3] = v, v, v, 255
		}
	}
	mut img := gt.clone()
	mut hole := []u8{len: w * h}
	for y := 17; y < 23; y++ {
		for x := 17; x < 23; x++ {
			hole[y * w + x] = 255
			o := (y * w + x) * 4
			img[o], img[o + 1], img[o + 2] = 0, 0, 0
		}
	}
	corrupt_mse := hw_test_mse_in_mask(img, gt, hole, w, h)
	assert corrupt_mse > 10000.0

	healed := spot_heal_push_pull_rgba(img, hole, w, h) or { panic(err) }
	healed_mse := hw_test_mse_in_mask(healed, gt, hole, w, h)
	assert healed_mse < corrupt_mse * 0.05, 'expected >95% MSE drop, got corrupt=${corrupt_mse} healed=${healed_mse}'

	// Verify high-frequency detail was transferred (non-constant adjacent pixel differences inside hole).
	mut diff_sum := 0
	for y := 18; y < 22; y++ {
		for x := 18; x < 22; x++ {
			a := int(healed[(y * w + x) * 4])
			b := int(healed[(y * w + x + 1) * 4])
			diff_sum += if a > b { a - b } else { b - a }
		}
	}
	assert diff_sum > 40, 'expected directional high-frequency texture transfer inside hole, got diff_sum=${diff_sum}'

	// Live wiring via execute_image_ops_batch('clean.spot_heal').
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      img
		width:     w
		height:    h
		selection: hole
		ops:       [ImageOpItem{ op: 'clean.spot_heal' }]
	})
	assert res.ok, res.error_reason
	assert res.rgba == healed
}

fn test_frequency_separated_healing_preserves_dst_tone_and_transfers_src_texture() {
	w := 48
	h := 48
	mut rgba := []u8{len: w * h * 4}
	// Left half: dark textured source (mean 60, checker +/- 28).
	// Right half: bright smooth destination (uniform 200).
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			if x < 24 {
				v := if ((x + y) % 2) == 0 { u8(88) } else { u8(32) }
				rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3] = v, v, v, 255
			} else {
				rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3] = 200, 200, 200, 255
			}
		}
	}
	healed := frequency_separated_heal_rgba(rgba, w, h, 12.0, 24.0, 36.0, 24.0, 8.0, 3, 1.0, []u8{}) or {
		panic(err)
	}
	// Around destination center (36, 24), mean brightness must stay near 200 (not darkened to 60!),
	// while high-frequency checker contrast must appear.
	mut mean := 0.0
	mut min_v := 255
	mut max_v := 0
	mut cnt := 0
	for y := 22; y <= 26; y++ {
		for x := 34; x <= 38; x++ {
			v := int(healed[(y * w + x) * 4])
			mean += f64(v)
			if v < min_v {
				min_v = v
			}
			if v > max_v {
				max_v = v
			}
			cnt++
		}
	}
	mean /= f64(cnt)
	assert mean > 180.0 && mean < 220.0, 'expected destination low-freq tone ~200 preserved, got ${mean}'
	assert max_v - min_v > 25, 'expected high-freq texture transferred, got range ${min_v}..${max_v}'

	// Live wiring via draw.heal mode='freq_sep'.
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   rgba
		width:  w
		height: h
		ops:    [
			ImageOpItem{
				op:     'draw.heal'
				mode:   'freq_sep'
				points: [f32(0.75), 0.5]
				params: {
					'src_x':       0.25
					'src_y':       0.5
					'radius':      8.0
					'blur_radius': 3.0
				}
			},
		]
	})
	assert res.ok, res.error_reason
	assert res.rgba == healed
}

fn test_liquify_field_non_degrading_and_reconstruct_converges_to_identity() {
	w := 32
	h := 32
	mut orig := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			orig[o] = u8(x * 8)
			orig[o + 1] = u8(y * 8)
			orig[o + 2] = 128
			orig[o + 3] = 255
		}
	}
	mut f := new_liquify_field(w, h) or { panic(err) }
	// Push dab shifts pixels strongly near center.
	f.apply_dab('warp', 16.0, 16.0, 10.0, 1.0, 0.3, 6.0, 0.0, 0.5)
	c_idx := 16 * w + 16
	mag_before := math.abs(f64(f.dx[c_idx]))
	assert mag_before > 4.0, 'expected push displacement > 4px, got ${mag_before}'

	warped := f.render_rgba(orig, w, h) or { panic(err) }
	assert warped[c_idx * 4] < orig[c_idx * 4] - 20

	// Repeated reconstruct dabs drive displacement monotonically back to 0 without iterative blur.
	for _ in 0 .. 12 {
		f.apply_dab('reconstruct', 16.0, 16.0, 12.0, 1.0, 0.1, 0.0, 0.0, 0.8)
	}
	mag_after := math.abs(f64(f.dx[c_idx]))
	assert mag_after < 0.05, 'expected reconstruct to collapse displacement near 0, got ${mag_after}'
	restored := f.render_rgba(orig, w, h) or { panic(err) }
	assert math.abs(f64(restored[c_idx * 4]) - f64(orig[c_idx * 4])) <= 1.0

	// Live wiring through execute_image_ops_batch('xform.liquify', mode: 'field').
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   orig
		width:  w
		height: h
		ops:    [
			ImageOpItem{
				op:      'xform.liquify'
				mode:    'field'
				strokes: [f32(0), 16, 16, 6, 0, 10, 0.5, f32(4), 16, 16, 0, 0, 12, 1.0]
			},
		]
	})
	assert res.ok, res.error_reason
	assert res.rgba.len == orig.len
}

fn test_bezier_mesh_warp_identity_and_corner_accuracy() {
	w := 32
	h := 32
	mut src := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			src[o] = u8(mask_clamp_int(x * 8, 0, 255))
			src[o + 1] = u8(mask_clamp_int(y * 8, 0, 255))
			src[o + 2] = 200
			src[o + 3] = 255
		}
	}
	// Identity grid must preserve pixels with zero triangle seams.
	id_grid := bezier_identity_grid(f64(w), f64(h))
	id_out := mesh_warp_bezier_rgba(src, w, h, id_grid, 8) or { panic(err) }
	mut max_err := 0
	for y := 1; y < h - 1; y++ {
		for x := 1; x < w - 1; x++ {
			o := (y * w + x) * 4
			for c := 0; c < 4; c++ {
				d := int(id_out[o + c]) - int(src[o + c])
				ad := if d < 0 { -d } else { d }
				if ad > max_err {
					max_err = ad
				}
			}
		}
	}
	assert max_err <= 1, 'identity mesh warp must preserve pixels with zero seams, got max_err=${max_err}'

	// Pure +4px X-translation grid shifts source x=10 to destination x=14.
	mut shift_grid := []Vec2F{cap: 16}
	for p in id_grid {
		shift_grid << Vec2F{ x: p.x + 4.0, y: p.y }
	}
	shifted := mesh_warp_bezier_rgba(src, w, h, shift_grid, 8) or { panic(err) }
	got_r := int(shifted[(16 * w + 14) * 4])
	exp_r := int(src[(16 * w + 10) * 4])
	assert math.abs(f64(got_r - exp_r)) <= 2.0, 'expected shifted R=${exp_r}, got ${got_r}'

	// Direct bezier_preset_grid verification (valid preset + fail-closed unknown preset).
	arc_grid := bezier_preset_grid('arc', f64(w), f64(h), 40.0) or { panic(err) }
	assert arc_grid.len == 16
	assert arc_grid[1].y < id_grid[1].y
	if _ := bezier_preset_grid('unknown_preset', f64(w), f64(h), 20.0) {
		assert false, 'unknown preset must fail closed'
	}

	// Preset 'arc' warps cleanly via live execute_image_ops_batch('xform.mesh_warp').
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [
			ImageOpItem{
				op:     'xform.mesh_warp'
				mode:   'arc'
				params: {
					'bend':   40.0
					'subdiv': 10.0
				}
			},
		]
	})
	assert res.ok, res.error_reason
	assert res.rgba != src

	// Flipped/mirrored control grid produces negatively-oriented triangles (g_den < 0) and must
	// mirror pixels horizontally rather than dropping 100% of pixels to transparent black.
	mut flip_grid := []Vec2F{cap: 16}
	for p in id_grid {
		flip_grid << Vec2F{ x: f64(w) - p.x, y: p.y }
	}
	flipped := mesh_warp_bezier_rgba(src, w, h, flip_grid, 8) or { panic(err) }
	mut opaque_cnt := 0
	for y := 2; y < h - 2; y++ {
		for x := 2; x < w - 2; x++ {
			o := (y * w + x) * 4
			if flipped[o + 3] == 255 {
				opaque_cnt++
			}
		}
	}
	assert opaque_cnt == (w - 4) * (h - 4), 'flipped mesh warp must render all interior pixels, got ${opaque_cnt}'
	// Source x=4 (R=32) maps to mirrored x=w-1-4=27.
	mir_r := int(flipped[(16 * w + 27) * 4])
	assert math.abs(f64(mir_r) - 32.0) <= 8.0, 'expected mirrored R~32 at x=27, got ${mir_r}'
}
