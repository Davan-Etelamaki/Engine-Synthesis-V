// Unit tests for context-expanded crop/stitch and independent dual-feather masking.
// Covers multi-threshold enclosed hole filling, multi-scale halo-free color hole fill,
// high-pass dust rejection, edge-shift margin recovery, target_fit aspect growth and
// stride alignment, bit-exact stitching outside crop bounds, and independent Gaussian
// feather radii between internal noise and external paste-back masks.
module imaging

import math
import diffusion.core

fn cc_make_solid_rgb(w int, h int, r u8, g u8, b u8) core.DecodedPixels {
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

fn cc_make_rect_mask(w int, h int, x1 int, y1 int, x2 int, y2 int) core.DecodedPixels {
	mut px := []u8{len: w * h * 3}
	for y := y1; y <= y2; y++ {
		for x := x1; x <= x2; x++ {
			off := (y * w + x) * 3
			px[off] = 255
			px[off + 1] = 255
			px[off + 2] = 255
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

fn make_gray_ring(w int, h int, x0 int, y0 int, x1 int, y1 int, inner_x0 int, inner_y0 int, inner_x1 int, inner_y1 int, val u8) []u8 {
	mut g := []u8{len: w * h}
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			in_hole := x >= inner_x0 && x <= inner_x1 && y >= inner_y0 && y <= inner_y1
			if !in_hole {
				g[y * w + x] = val
			}
		}
	}
	return g
}

fn test_fill_enclosed_mask_holes_multi_threshold() {
	w := 64
	h := 64
	mut g := make_gray_ring(w, h, 10, 10, 50, 50, 22, 22, 38, 38, 255)
	// Add a secondary ring with mid-gray threshold (153) enclosing a hole.
	for y := 4; y <= 8; y++ {
		for x := 4; x <= 8; x++ {
			if x == 6 && y == 6 {
				continue
			}
			g[y * w + x] = 153
		}
	}
	// Exterior corner remains 0.
	assert g[0] == 0
	filled := fill_enclosed_mask_holes(g, w, h)
	assert filled.len == w * h
	// Center of white ring must be filled to 255.
	assert filled[30 * w + 30] == 255
	// Center of 153-level ring must be filled to at least 153.
	assert filled[6 * w + 6] == 153
	// Unenclosed perimeter stays 0.
	assert filled[0] == 0
	assert filled[63 * w + 63] == 0
}

fn test_apply_multiscale_hole_fill_no_halo_bleed() {
	w := 48
	h := 48
	mut px := []u8{len: w * h * 3}
	mut mask := []u8{len: w * h}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			in_hole := x >= 18 && x <= 30 && y >= 18 && y <= 30
			if in_hole {
				// Put stark magenta sentinel inside the hole; fill must erase it completely.
				px[off] = 255
				px[off + 1] = 0
				px[off + 2] = 255
				mask[y * w + x] = 255
			} else {
				px[off] = 40
				px[off + 1] = 120
				px[off + 2] = 200
			}
		}
	}
	src := core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	filled := apply_multiscale_hole_fill(&src, mask)!
	// Unmasked pixels stay bit-exact identical.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			if mask[y * w + x] < 127 {
				assert filled.pixels[off] == 40
				assert filled.pixels[off + 1] == 120
				assert filled.pixels[off + 2] == 200
			} else {
				// Hole center must match surrounding uniform RGB without magenta bleed.
				assert math.abs(int(filled.pixels[off]) - 40) <= 2
				assert math.abs(int(filled.pixels[off + 1]) - 120) <= 2
				assert math.abs(int(filled.pixels[off + 2]) - 200) <= 2
			}
		}
	}
}

fn test_compute_context_crop_box_dust_rejection() {
	w := 512
	h := 512
	mut g := []u8{len: w * h}
	// Real foreground square in center.
	for y := 220; y < 260; y++ {
		for x := 220; x < 260; x++ {
			g[y * w + x] = 255
		}
	}
	// Faint stray dust speck in top-left corner below hipass_cutoff (0.08 * 255 = 20.4 -> 15 <= 20).
	g[5 * w + 5] = 15
	g[5 * w + 6] = 18
	cfg := ContextCropConfig{
		expand_pixels:       16
		expand_factor:       1.0
		fill_enclosed_holes: false
		hipass_cutoff:       0.08
		sizing_mode:         .native
		stride:              64
	}
	rec := compute_context_crop_box(g, w, h, &cfg)
	assert rec.crop_x >= 128
	assert rec.crop_y >= 128
	assert rec.crop_w % 64 == 0
	assert rec.crop_h % 64 == 0
	// Dust pixels must have been zeroed inside the returned blend_mask.
	assert rec.blend_mask.pixels[(5 * w + 5) * 3] == 0
	assert rec.blend_mask.pixels[(5 * w + 6) * 3] == 0
	assert rec.blend_mask.pixels[(230 * w + 230) * 3] == 255
}

fn test_compute_context_crop_box_edge_shift_recovery() {
	w := 512
	h := 512
	mut g := []u8{len: w * h}
	// Mask touches left border (x in [0..39], y in [200..239]).
	for y := 200; y < 240; y++ {
		for x := 0; x < 40; x++ {
			g[y * w + x] = 255
		}
	}
	cfg := ContextCropConfig{
		expand_pixels:       32
		expand_factor:       1.5
		fill_enclosed_holes: false
		hipass_cutoff:       0.0
		sizing_mode:         .native
		stride:              64
	}
	rec := compute_context_crop_box(g, w, h, &cfg)
	// Raw width = 40, pad_x = ceil(40*0.5*0.5) + 32 = 42.
	// Without shift recovery, x0 would clamp to 0 and x1 would be 82 (width 82).
	// With edge-shift recovery, lost 42px shifts right -> x1=124 (aligned up to 128).
	assert rec.crop_x == 0
	assert rec.crop_w >= 128
	assert rec.crop_w % 64 == 0
	assert rec.crop_y <= 200
	assert rec.crop_y + rec.crop_h >= 240
}

fn test_compute_context_crop_box_target_fit_aspect_and_stride() {
	w := 1024
	h := 768
	mut g := []u8{len: w * h}
	// Tall thin foreground mask (40x200).
	for y := 280; y < 480; y++ {
		for x := 490; x < 530; x++ {
			g[y * w + x] = 255
		}
	}
	cfg := ContextCropConfig{
		expand_pixels:       16
		expand_factor:       1.25
		fill_enclosed_holes: true
		hipass_cutoff:       0.08
		sizing_mode:         .target_fit
		target_w:            512
		target_h:            512
		stride:              64
	}
	rec := compute_context_crop_box(g, w, h, &cfg)
	assert rec.crop_w % 64 == 0
	assert rec.crop_h % 64 == 0
	// Width should have expanded significantly to approach 1:1 target aspect ratio.
	assert rec.crop_w >= rec.crop_h - 64
	assert rec.crop_x >= 0 && rec.crop_x + rec.crop_w <= w
	assert rec.crop_y >= 0 && rec.crop_y + rec.crop_h <= h
	// Foreground remains fully covered.
	assert rec.crop_x <= 490 && rec.crop_x + rec.crop_w >= 530
	assert rec.crop_y <= 280 && rec.crop_y + rec.crop_h >= 480
}

fn test_compute_context_crop_box_min_bound() {
	w := 512
	h := 512
	mut g := []u8{len: w * h}
	for y := 248; y < 264; y++ {
		for x := 248; x < 264; x++ {
			g[y * w + x] = 255
		}
	}
	cfg := ContextCropConfig{
		expand_pixels:       8
		expand_factor:       1.0
		fill_enclosed_holes: false
		hipass_cutoff:       0.0
		sizing_mode:         .min_bound
		target_w:            256
		target_h:            192
		stride:              64
	}
	rec := compute_context_crop_box(g, w, h, &cfg)
	assert rec.crop_w >= 256
	assert rec.crop_h >= 192
	assert rec.crop_w % 64 == 0
	assert rec.crop_h % 64 == 0
}

fn test_stitch_context_crop_bit_exact_outside_box() {
	w := 256
	h := 256
	mut base_px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			base_px[off] = u8((x * 3 + y) % 256)
			base_px[off + 1] = u8((x + y * 5) % 256)
			base_px[off + 2] = u8((x * 7 + y * 2) % 256)
		}
	}
	base := core.DecodedPixels{
		pixels:   base_px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	mut mask_g := []u8{len: w * h}
	for y := 96; y < 160; y++ {
		for x := 96; x < 160; x++ {
			mask_g[y * w + x] = 255
		}
	}
	cfg := ContextCropConfig{
		expand_pixels:       16
		expand_factor:       1.0
		fill_enclosed_holes: false
		hipass_cutoff:       0.0
		sizing_mode:         .native
		stride:              64
	}
	rec := compute_context_crop_box(mask_g, w, h, &cfg)
	// Solid red patch at a different size to verify bilinear resize during stitch.
	patch := cc_make_solid_rgb(64, 64, 255, 10, 20)
	stitched := stitch_context_crop(&base, &patch, &rec)!
	assert stitched.width == w && stitched.height == h
	// Masked center is replaced by patch color.
	c_off := (128 * w + 128) * 3
	assert stitched.pixels[c_off] == 255
	assert stitched.pixels[c_off + 1] == 10
	assert stitched.pixels[c_off + 2] == 20
	// Every pixel outside the crop box (and every unmasked pixel inside) is bit-exact.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if mask_g[y * w + x] == 0 {
				off := (y * w + x) * 3
				assert stitched.pixels[off] == base.pixels[off]
				assert stitched.pixels[off + 1] == base.pixels[off + 1]
				assert stitched.pixels[off + 2] == base.pixels[off + 2]
			}
		}
	}
}

fn test_build_dual_inpaint_masks_independent_feathers() {
	w := 128
	h := 128
	raw := cc_make_rect_mask(w, h, 48, 48, 80, 80)
	res := build_dual_inpaint_masks(&raw, 4, 24, 4, false, false)!
	assert res.noise_mask.width == w && res.noise_mask.height == h
	assert res.paste_mask.width == w && res.paste_mask.height == h
	// Dilated edge is at x = 80 + 4 = 84.
	// Far outside dilated edge (x = 92), wide latent feather (24px, sigma=6) should
	// still carry meaningful tail weight while narrow paste feather (4px, sigma=1)
	// should be essentially zero.
	noise_far := res.noise_mask.pixels[(64 * w + 92) * 3]
	paste_far := res.paste_mask.pixels[(64 * w + 92) * 3]
	assert noise_far > paste_far
	assert noise_far >= 10
	assert paste_far <= 2
	// Interior center remains solid 255 in both masks.
	assert res.noise_mask.pixels[(64 * w + 64) * 3] == 255
	assert res.paste_mask.pixels[(64 * w + 64) * 3] == 255
	// Inversion flips both masks consistently.
	inv := build_dual_inpaint_masks(&raw, 4, 24, 4, true, false)!
	assert inv.noise_mask.pixels[(64 * w + 64) * 3] == 0
	assert inv.paste_mask.pixels[(64 * w + 64) * 3] == 0
	assert inv.noise_mask.pixels[(64 * w + 92) * 3] == u8(255 - int(noise_far))
	assert inv.paste_mask.pixels[(64 * w + 92) * 3] == u8(255 - int(paste_far))
}

fn test_imaging_wave5_pub_fn_coverage() {
	assert !uses_context_inpaint_setup(&core.ImageEditRequest{ inpaint_full_res: false })
	src := cc_make_solid_rgb(8, 8, 120, 140, 160)
	mask_validate_decoded(&src, 'ok') or { panic(err) }
	validate_postproc_img(&src, 'ok') or { panic(err) }
	if _ := mask_validate_decoded(&core.DecodedPixels{}, 'empty') {
		assert false, 'empty decoded mask must fail'
	}
	if _ := validate_postproc_img(&core.DecodedPixels{}, 'empty') {
		assert false, 'empty postproc image must fail'
	}

	mut gray := []u8{len: 16, init: 0}
	gray[5] = 255
	dil := mask_morph_separable(gray, 4, 4, 1, true)
	assert dil[4] == 255 && dil[5] == 255
	blurred := mask_box_blur_3pass_rgb(src.pixels, 8, 8, 3, 1)
	assert blurred.len == src.pixels.len && blurred[0] == 120

	mut m_gray_px := []u8{len: 4 * 4 * 3, init: 0}
	m_gray_px[0] = 200
	m_gray_px[1] = 200
	m_gray_px[2] = 200
	m_gray := core.DecodedPixels{
		width:    4
		height:   4
		channels: 3
		pixels:   m_gray_px
	}
	bin := binarize_mask_for_paste(&m_gray)
	assert bin.pixels[0] == 255 && bin.pixels[3] == 0

	padded := pad_pixels_replicate(&src, 10, 10)
	assert padded.width == 10 && padded.height == 10 && padded.pixels[(9 * 10 + 9) * 3] == 120
	enc := encode_png(src.pixels, 8, 8, 3) or { panic(err) }
	pad_encs := pad_encoded_images_replicate([core.EncodedImage{ data: enc, mime_type: 'image/png', width: 8, height: 8 }], 10, 10) or { panic(err) }
	assert pad_encs.len == 1 && pad_encs[0].width == 10

	box := core.InpaintCropBox{ x: 2, y: 2, w: 4, h: 4 }
	cropped := crop_pixels_checked(&src, box) or { panic(err) }
	assert cropped.width == 4 && cropped.height == 4
	cc_maps := crop_control_maps_for_box([core.EncodedImage{ data: enc, mime_type: 'image/png', width: 8, height: 8 }], box, 8, 8) or { panic(err) }
	assert cc_maps.len == 1

	t_px, t_mask, t_ctrls, _ := prepare_tiled_upscale_tile(src, core.TileSpec{ x: 0, y: 0, w: 8, h: 8, pad_x: 0, pad_y: 0 }, none, []core.EncodedImage{}, 8, 8, .sdxl) or { panic(err) }
	assert t_px.width >= 8 && t_mask == none && t_ctrls.len == 0
}

fn test_prepare_wired_edit_args_denoise_epsilon_boundary() {
	init_img := cc_make_solid_rgb(8, 8, 64, 96, 128)
	// Exact f32(1e-6) difference: f32(2e-6) - f32(1e-6) == f32(1e-6), so strict '>'
	// leaves st.denoise untouched (kills rel_gt '>' -> '>=' mutant).
	eq_plan := core.WorkflowPlan{
		stages: [core.WorkflowStage{ width: 64, height: 64, steps: 4, denoise: f32(2e-6) }]
	}
	eq_out, _ := prepare_wired_edit_args(&eq_plan, init_img, none, f32(1e-6), 0)!
	assert eq_out.stages[0].denoise == f32(2e-6)

	// Strictly above f32(1e-6): updates stage denoise to strength.
	gt_plan := core.WorkflowPlan{
		stages: [core.WorkflowStage{ width: 64, height: 64, steps: 4, denoise: f32(1e-5) }]
	}
	gt_out, _ := prepare_wired_edit_args(&gt_plan, init_img, none, f32(1e-6), 0)!
	assert gt_out.stages[0].denoise == f32(1e-6)

	// Identical denoise and strength stays unchanged.
	same_plan := core.WorkflowPlan{
		stages: [core.WorkflowStage{ width: 64, height: 64, steps: 4, denoise: f32(0.5) }]
	}
	same_out, _ := prepare_wired_edit_args(&same_plan, init_img, none, f32(0.5), 0)!
	assert same_out.stages[0].denoise == f32(0.5)

	// Fail-closed invalid strength guards when init_image is present.
	for bad in [f32(0.0), f32(-0.1), f32(1.1), f32(math.nan())] {
		if _, _ := prepare_wired_edit_args(&same_plan, init_img, none, bad, 0) {
			assert false, 'invalid strength ${bad} must fail closed'
		}
	}
}
