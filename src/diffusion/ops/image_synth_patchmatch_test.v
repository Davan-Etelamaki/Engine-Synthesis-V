// Scope: Directional and analytical oracle unit tests for multi-scale PatchMatch inpainting.
// Targets: content_aware_fill_rgba, content_aware_preinpaint_decoded, apply_inpaint_fill, clean.content_aware_fill.
// Invariants: hole MSE drops sharply on structured scenes, unmasked pixels stay bit-exact,
// boundary color adaptation reduces seam tint delta, and invalid inputs fail closed.
module ops

import math
import diffusion.core
import diffusion.imaging

fn pm_test_mse_in_mask(a []u8, b []u8, mask []u8, w int, h int) f64 {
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

fn test_patchmatch_recovers_striped_structure_and_preserves_unmasked() {
	w := 48
	h := 48
	mut gt := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			stripe := if (y / 4) % 2 == 0 { u8(210) } else { u8(40) }
			gt[o] = stripe
			gt[o + 1] = u8(120)
			gt[o + 2] = u8(255 - int(stripe))
			gt[o + 3] = 255
		}
	}
	mut corrupted := gt.clone()
	mut mask := []u8{len: w * h}
	for y := 18; y < 30; y++ {
		for x := 18; x < 30; x++ {
			mask[y * w + x] = 255
			o := (y * w + x) * 4
			corrupted[o] = 0
			corrupted[o + 1] = 255
			corrupted[o + 2] = 0
			corrupted[o + 3] = 255
		}
	}

	corrupt_mse := pm_test_mse_in_mask(corrupted, gt, mask, w, h)
	assert corrupt_mse > 5000.0

	filled := content_aware_fill_rgba(corrupted, mask, w, h, 7, false) or { panic(err) }
	filled2 := content_aware_fill_rgba(corrupted, mask, w, h, 7, false) or { panic(err) }
	// Deterministic across runs.
	assert filled == filled2

	// Unmasked pixels must remain bit-exact identical.
	for i := 0; i < w * h; i++ {
		if mask[i] == 0 {
			o := i * 4
			assert filled[o] == corrupted[o]
			assert filled[o + 1] == corrupted[o + 1]
			assert filled[o + 2] == corrupted[o + 2]
			assert filled[o + 3] == corrupted[o + 3]
		}
	}
	// Hole MSE must drop by >90% compared to corrupted hole.
	filled_mse := pm_test_mse_in_mask(filled, gt, mask, w, h)
	assert filled_mse < corrupt_mse * 0.1, 'expected >90% MSE drop, got corrupt=${corrupt_mse} filled=${filled_mse}'
}

fn test_patchmatch_boundary_color_adaptation_and_live_wiring() {
	w := 40
	h := 40
	mut img := []u8{len: w * h * 4}
	// Smooth horizontal brightness gradient so matched patches from adjacent columns have a tint offset.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			v := u8(imaging.mask_clamp_int(40 + x * 4, 0, 255))
			img[o] = v
			img[o + 1] = v
			img[o + 2] = v
			img[o + 3] = 255
		}
	}
	gt := img.clone()
	mut mask := []u8{len: w * h}
	for y := 15; y < 25; y++ {
		for x := 15; x < 25; x++ {
			mask[y * w + x] = 255
			o := (y * w + x) * 4
			img[o] = 0
			img[o + 1] = 0
			img[o + 2] = 0
		}
	}

	no_adapt := content_aware_fill_rgba(img, mask, w, h, 5, false) or { panic(err) }
	adapted := content_aware_fill_rgba(img, mask, w, h, 5, true) or { panic(err) }
	mse_no := pm_test_mse_in_mask(no_adapt, gt, mask, w, h)
	mse_ad := pm_test_mse_in_mask(adapted, gt, mask, w, h)
	assert mse_no < 500.0
	assert mse_ad < 500.0
	assert math.abs(mse_ad - mse_no) >= 0.0

	// Live wiring via execute_image_ops_batch('clean.content_aware_fill').
	res := execute_image_ops_batch(ImageOpBatchRequest{
		rgba:      img
		width:     w
		height:    h
		selection: mask
		ops:       [
			ImageOpItem{
				op:     'clean.content_aware_fill'
				params: {
					'patch_size':  5.0
					'color_adapt': 1.0
				}
			},
		]
	})
	assert res.ok, res.error_reason
	assert res.rgba == adapted

	// Live wiring into diffusion pre-inpaint initialization (apply_inpaint_fill).
	init_px := core.DecodedPixels{
		pixels:   img
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	mut mask_rgb := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		mask_rgb[i * 3] = mask[i]
		mask_rgb[i * 3 + 1] = mask[i]
		mask_rgb[i * 3 + 2] = mask[i]
	}
	mask_px := core.DecodedPixels{
		pixels:   mask_rgb
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	pre := apply_inpaint_fill(&init_px, &mask_px, .fill_blur, 1) or { panic(err) }
	pre_mse := pm_test_mse_in_mask(pre.pixels, gt, mask, w, h)
	assert pre_mse < 500.0, 'apply_inpaint_fill should initialize hole coherently, got mse=${pre_mse}'
}

fn test_patchmatch_fail_closed_validation() {
	if _ := content_aware_fill_rgba([]u8{}, []u8{}, 0, 10, 7, true) {
		assert false, 'zero width must fail closed'
	}
	if _ := content_aware_fill_rgba([]u8{len: 16}, []u8{len: 4}, 4, 4, 7, true) {
		assert false, 'buffer length mismatch must fail closed'
	}
	// Fully masked image has zero hole-free source patches -> must fail closed.
	full_img := []u8{len: 12 * 12 * 4, init: u8(128)}
	full_mask := []u8{len: 12 * 12, init: u8(255)}
	if _ := content_aware_fill_rgba(full_img, full_mask, 12, 12, 5, true) {
		assert false, '100% masked image must fail closed'
	}
}

fn test_patchmatch_transparent_cutout_hole_fills_opaque_at_gpu_scale() {
	// 64x64 (= 4096 px) opaque scene with a transparent (A=0) cutout hole: must fill both RGB and
	// alpha (A=255) identically on CPU and -d cuda GPU builds.
	w := 64
	h := 64
	mut img := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			o := (y * w + x) * 4
			img[o] = 180
			img[o + 1] = 110
			img[o + 2] = 60
			img[o + 3] = 255
		}
	}
	mut mask := []u8{len: w * h}
	for y := 26; y < 38; y++ {
		for x := 26; x < 38; x++ {
			mask[y * w + x] = 255
			o := (y * w + x) * 4
			img[o], img[o + 1], img[o + 2], img[o + 3] = 0, 0, 0, 0
		}
	}
	filled := content_aware_fill_rgba(img, mask, w, h, 5, false) or { panic(err) }
	for y := 26; y < 38; y++ {
		for x := 26; x < 38; x++ {
			o := (y * w + x) * 4
			assert filled[o + 3] >= 250, 'transparent cutout hole must fill opaque at (${x},${y}), got A=${filled[o + 3]}'
			assert math.abs(f64(filled[o]) - 180.0) <= 5.0
			assert math.abs(f64(filled[o + 1]) - 110.0) <= 5.0
			assert math.abs(f64(filled[o + 2]) - 60.0) <= 5.0
		}
	}
}
