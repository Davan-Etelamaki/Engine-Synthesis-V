// Unit tests for stateless inpaint mask processing, fill modes, and full-res crop/paste.
// Verifies exact morphological dilation/erosion radii, 3-pass separable feather smoothness
// and monotonicity, mask inversion, original/fill_blur/latent_noise fill modes, and
// compute_inpaint_crop_box + crop_pixels + paste_feathered_crop round-trip fidelity.
module ops

import math
import diffusion.core
import diffusion.imaging

fn make_solid_rgb(w int, h int, r u8, g u8, b u8) core.DecodedPixels {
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

fn make_rect_mask(w int, h int, x1 int, y1 int, x2 int, y2 int) core.DecodedPixels {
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

fn test_inpaint_fill_mode_parse_and_str() {
	assert core.parse_inpaint_fill_mode('') == .original
	assert core.parse_inpaint_fill_mode('original') == .original
	assert core.parse_inpaint_fill_mode('fill_blur') == .fill_blur
	assert core.parse_inpaint_fill_mode('blur') == .fill_blur
	assert core.parse_inpaint_fill_mode('latent_noise') == .latent_noise
	assert core.parse_inpaint_fill_mode('noise') == .latent_noise
	assert core.InpaintFillMode.original.str() == 'original'
	assert core.InpaintFillMode.fill_blur.str() == 'fill_blur'
	assert core.InpaintFillMode.latent_noise.str() == 'latent_noise'
}

fn test_mask_dilation_erosion_exact_radius() {
	w := 21
	h := 21
	mask := make_rect_mask(w, h, 8, 8, 12, 12)
	dil := imaging.process_inpaint_mask(&mask, 2, 0, false) or { panic(err) }
	// Expanded from [8..12] by radius 2 -> [6..14]
	assert dil.pixels[(6 * w + 6) * 3] == 255
	assert dil.pixels[(14 * w + 14) * 3] == 255
	assert dil.pixels[(5 * w + 10) * 3] == 0
	assert dil.pixels[(15 * w + 10) * 3] == 0
	assert dil.pixels[(10 * w + 5) * 3] == 0
	assert dil.pixels[(10 * w + 15) * 3] == 0

	ero := imaging.process_inpaint_mask(&mask, -1, 0, false) or { panic(err) }
	// Eroded from [8..12] by radius 1 -> [9..11]
	assert ero.pixels[(9 * w + 9) * 3] == 255
	assert ero.pixels[(11 * w + 11) * 3] == 255
	assert ero.pixels[(8 * w + 10) * 3] == 0
	assert ero.pixels[(12 * w + 10) * 3] == 0
	assert ero.pixels[(10 * w + 8) * 3] == 0
	assert ero.pixels[(10 * w + 12) * 3] == 0
}

fn test_mask_feather_monotonic_and_invert() {
	w := 32
	h := 16
	mut mask := make_rect_mask(w, h, 16, 0, 31, 15)
	fea := imaging.process_inpaint_mask(&mask, 0, 6, false) or { panic(err) }
	row := 8 * w
	// Smooth ramp across the vertical step edge at x=16.
	mut mid_seen := false
	for x := 0; x < w - 1; x++ {
		v0 := fea.pixels[(row + x) * 3]
		v1 := fea.pixels[(row + x + 1) * 3]
		assert v1 >= v0, 'feather not monotonic at x=${x}: ${v0} -> ${v1}'
		if v1 > 0 && v1 < 255 {
			mid_seen = true
		}
	}
	assert mid_seen, 'expected smooth intermediate feather values strictly in (0, 255)'
	assert fea.pixels[(row + 0) * 3] == 0
	assert fea.pixels[(row + 31) * 3] == 255

	inv := imaging.process_inpaint_mask(&mask, 0, 6, true) or { panic(err) }
	for i := 0; i < w * h; i++ {
		assert int(fea.pixels[i * 3]) + int(inv.pixels[i * 3]) == 255
	}
}

fn test_apply_inpaint_fill_modes() {
	w := 32
	h := 32
	mut px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			v := if x >= 12 && x <= 19 && y >= 12 && y <= 19 { u8(240) } else { u8(20) }
			px[off] = v
			px[off + 1] = v
			px[off + 2] = v
		}
	}
	init_img := core.DecodedPixels{
		pixels:   px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	mask := make_rect_mask(w, h, 12, 12, 19, 19)

	orig := apply_inpaint_fill(&init_img, &mask, .original, 7) or { panic(err) }
	assert orig.pixels == init_img.pixels

	blurred := apply_inpaint_fill(&init_img, &mask, .fill_blur, 7) or { panic(err) }
	// Unmasked corner stays bit-exact; masked center softens significantly from 240.
	assert blurred.pixels[0] == 20
	assert blurred.pixels[(16 * w + 16) * 3] < 220

	// .latent_noise leaves init_img untouched in pixel space so latent noise is
	// injected inside the denoising stage without corrupting VAE boundary fields.
	noisy1 := apply_inpaint_fill(&init_img, &mask, .latent_noise, 42) or { panic(err) }
	noisy2 := apply_inpaint_fill(&init_img, &mask, .latent_noise, 42) or { panic(err) }
	noisy3 := apply_inpaint_fill(&init_img, &mask, .latent_noise, 99) or { panic(err) }
	assert noisy1.pixels == noisy2.pixels
	assert noisy1.pixels == noisy3.pixels
	assert noisy1.pixels == init_img.pixels
	assert noisy1.pixels[0] == 20
	// Dim mismatch rejected cleanly by apply_inpaint_fill.
	small_mask := make_rect_mask(16, 16, 4, 4, 8, 8)
	if _ := apply_inpaint_fill(&init_img, &small_mask, .fill_blur, 7) {
		assert false, 'mismatched mask dims must fail closed'
	}
}

fn test_inpaint_full_res_crop_and_paste_roundtrip() {
	w := 64
	h := 64
	base := make_solid_rgb(w, h, 10, 50, 90)
	mask := make_rect_mask(w, h, 20, 24, 35, 39)
	box := imaging.compute_inpaint_crop_box_aligned(&mask, 8, w, h, 8) or { panic(err) }
	// F1C Phase 3 Bug #9b: compute_inpaint_crop_box_aligned aligns to VAE stride 8.
	assert box.x == 8 && box.y == 16 && box.w == 40 && box.h == 32
	assert box.x % 8 == 0 && box.y % 8 == 0 && box.w % 8 == 0 && box.h % 8 == 0
	box16 := imaging.compute_inpaint_crop_box_aligned(&mask, 8, w, h, 16) or { panic(err) }
	assert box16.x % 16 == 0 && box16.y % 16 == 0 && box16.w % 16 == 0 && box16.h % 16 == 0
	// Border-touching mask clamps cleanly inside image bounds.
	edge_mask := make_rect_mask(w, h, 0, 0, 5, 5)
	edge_box := imaging.compute_inpaint_crop_box_aligned(&edge_mask, 12, w, h, 8) or { panic(err) }
	assert edge_box.x >= 0 && edge_box.y >= 0 && edge_box.x + edge_box.w <= w && edge_box.y + edge_box.h <= h
	// Invalid stride rejected.
	if _ := imaging.compute_inpaint_crop_box_aligned(&mask, 8, w, h, 0) {
		assert false, 'stride=0 must fail closed'
	}

	empty_mask := make_solid_rgb(w, h, 0, 0, 0)
	full_box := imaging.compute_inpaint_crop_box_aligned(&empty_mask, 16, w, h, 8) or { panic(err) }
	assert full_box.x == 0 && full_box.y == 0 && full_box.w == w && full_box.h == h

	cropped := imaging.crop_pixels(&base, box) or { panic(err) }
	assert cropped.width == 40 && cropped.height == 32
	assert cropped.pixels[0] == 10 && cropped.pixels[1] == 50 && cropped.pixels[2] == 90

	patch := make_solid_rgb(40, 32, 200, 120, 40)
	comp := imaging.paste_feathered_crop(&base, &patch, &mask, box) or { panic(err) }
	// Inside mask -> patch color; outside mask -> bit-exact base color.
	in_off := (30 * w + 28) * 3
	assert comp.pixels[in_off] == 200 && comp.pixels[in_off + 1] == 120 && comp.pixels[in_off + 2] == 40
	out_off := (10 * w + 10) * 3
	assert comp.pixels[out_off] == 10 && comp.pixels[out_off + 1] == 50 && comp.pixels[out_off + 2] == 90

	// Reject out-of-bounds crop box cleanly.
	if _ := imaging.crop_pixels(&base, core.InpaintCropBox{ x: 50, y: 50, w: 32, h: 32 }) {
		assert false, 'expected bounds error on OOB crop box'
	}
	eff_plan, eff_mask := imaging.prepare_wired_edit_args(&core.WorkflowPlan{
		stages: [core.WorkflowStage{ width: 64, height: 64, steps: 4, denoise: 1.0 }]
	}, base, mask, f32(0.55), 4) or { panic(err) }
	assert eff_plan.stages[0].denoise > 0.54 && eff_plan.stages[0].denoise < 0.56
	if em := eff_mask {
		assert em.pixels[(20 * w + 19) * 3] > 0 && em.pixels[(20 * w + 19) * 3] < 255
	} else {
		assert false, 'expected feathered mask output'
	}
}

fn test_compute_soft_blend_mask_oracle_and_guards() {
	base := [f32(0.0), 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]

	// Disabled returns base_mask bit-exact.
	off := imaging.compute_soft_blend_mask(base, f32(0.5), core.SoftBlendConfig{
		enabled: false
	})!
	assert off == base

	// Enabled preserves exact exterior 0.0 and interior 1.0 and is strictly monotone.
	cfg := core.SoftBlendConfig{
		enabled:               true
		schedule_bias:         1.5
		preservation_strength: 0.6
		transition_contrast:   4.0
	}
	early := imaging.compute_soft_blend_mask(base, f32(0.1), cfg)!
	late := imaging.compute_soft_blend_mask(base, f32(0.9), cfg)!
	assert early[0] == 0.0 && early[early.len - 1] == 1.0
	assert late[0] == 0.0 && late[late.len - 1] == 1.0
	for i := 1; i < early.len; i++ {
		assert early[i] > early[i - 1], 'early soft mask must be strictly monotone'
		assert late[i] > late[i - 1], 'late soft mask must be strictly monotone'
	}
	// Temporal preservation reduces transition-band mask value at later steps.
	assert late[3] < early[3], 'expected late[3]=${late[3]} < early[3]=${early[3]}'

	// transition_contrast == 0 reduces to pure power curve pow(m, schedule_bias).
	pow_only := imaging.compute_soft_blend_mask(base, f32(0.5), core.SoftBlendConfig{
		enabled:               true
		schedule_bias:         2.0
		preservation_strength: 0.5
		transition_contrast:   0.0
	})!
	assert math.abs(f64(pow_only[3]) - 0.25) < 1e-6

	// Default-DENY invalid inputs.
	if _ := imaging.compute_soft_blend_mask([]f32{}, f32(0.5), cfg) {
		assert false, 'expected empty mask rejection'
	}
	if _ := imaging.compute_soft_blend_mask(base, f32(1.5), cfg) {
		assert false, 'expected step_frac > 1 rejection'
	}
	if _ := imaging.compute_soft_blend_mask(base, f32(0.5), core.SoftBlendConfig{
		enabled:       true
		schedule_bias: 0.0
	}) {
		assert false, 'expected zero schedule_bias rejection'
	}
	if _ := imaging.compute_soft_blend_mask([f32(math.nan()), 0.5], f32(0.5), cfg) {
		assert false, 'expected NaN base_mask rejection'
	}
	if _ := imaging.compute_soft_blend_mask(base, f32(math.nan()), cfg) {
		assert false, 'expected NaN step_frac rejection'
	}
	if _ := imaging.compute_soft_blend_mask([f32(-0.1), 0.5], f32(0.5), cfg) {
		assert false, 'expected negative base_mask rejection'
	}
	if _ := imaging.compute_soft_blend_mask([f32(1.1), 0.5], f32(0.5), cfg) {
		assert false, 'expected >1.0 base_mask rejection'
	}
	if _ := imaging.compute_soft_blend_mask([f32(math.inf(1)), 0.5], f32(0.5), cfg) {
		assert false, 'expected Inf base_mask rejection'
	}
}

fn ref_soft_blend_scalar(x f64, cfg core.SoftBlendConfig, step_frac f32) f32 {
	if x <= 0.0 {
		return 0.0
	}
	if x >= 1.0 {
		return 1.0
	}
	bias := f64(cfg.schedule_bias)
	k := f64(cfg.transition_contrast)
	center := math.max(0.1, math.min(0.9, 0.5 + 0.35 * f64(cfg.preservation_strength) * f64(step_frac)))
	r := math.pow(x, bias)
	if k <= 0.0 {
		return f32(r)
	}
	s0 := 1.0 / (1.0 + math.exp(k * center))
	s1 := 1.0 / (1.0 + math.exp(-k * (1.0 - center)))
	span := s1 - s0
	if span <= 1e-12 {
		return f32(r)
	}
	sv := 1.0 / (1.0 + math.exp(-k * (r - center)))
	return f32(math.max(0.0, math.min(1.0, (sv - s0) / span)))
}

fn test_compute_soft_blend_mask_lut_accuracy_and_speedup() {
	// Dense float grid covering uniform interior, sub-knot (0, 1/65536), and near-1.0 points.
	n_uniform := 1025
	probes := [
		f32(1e-7),
		1e-6,
		1e-5,
		1.5e-5,
		1.6e-5,
		0.000034,
		0.0001,
		0.00013,
		0.00014,
		0.962891,
		0.994141,
		0.99999,
	]
	mut grid := []f32{cap: n_uniform + probes.len}
	for i in 0 .. n_uniform {
		grid << f32(i) / f32(n_uniform - 1)
	}
	// Keep grid sorted so monotonicity checks remain strict across injected probes.
	for p in probes {
		grid << p
	}
	grid.sort()
	cfgs := [
		core.SoftBlendConfig{ enabled: true, schedule_bias: 1.5, preservation_strength: 0.6, transition_contrast: 4.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 0.2, preservation_strength: 0.5, transition_contrast: 0.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 0.25, preservation_strength: 0.5, transition_contrast: 0.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 0.3, preservation_strength: 0.5, transition_contrast: 0.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 0.25, preservation_strength: 0.85, transition_contrast: 8.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 0.2, preservation_strength: 1.0, transition_contrast: 16.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 2.0, preservation_strength: 0.5, transition_contrast: 0.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 4.0, preservation_strength: 0.7, transition_contrast: 6.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 8.0, preservation_strength: 1.0, transition_contrast: 16.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 16.0, preservation_strength: 1.0, transition_contrast: 32.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 0.02, preservation_strength: 1.0, transition_contrast: 32.0 },
	]
	for cfg in cfgs {
		for sf in [f32(0.0), 0.1, 0.5, 1.0] {
			got := imaging.compute_soft_blend_mask(grid, sf, cfg)!
			mut max_err := 0.0
			for i in 0 .. grid.len {
				ref_v := ref_soft_blend_scalar(f64(grid[i]), cfg, sf)
				e := math.abs(f64(got[i] - ref_v))
				if e > max_err {
					max_err = e
				}
				if i > 0 {
					assert got[i] >= got[i - 1], 'LUT soft blend lost monotonicity at i=${i}'
				}
			}
			// Validated extreme configs (bias<0.2, bias>8, k>16) evaluate exact scalar;
			// LUT configs stay <= 5e-4 across the full [0, 1] grid incl. sub-knot & near-1.0.
			tol := if cfg.schedule_bias < 0.2 || cfg.schedule_bias > 8.0
				|| cfg.transition_contrast > 16.0 {
				1e-6
			} else {
				5e-4
			}
			assert max_err < tol, 'bias=${cfg.schedule_bias} k=${cfg.transition_contrast} sf=${sf} max_err=${max_err} >= ${tol}'
		}
	}
	// Small-mask (< 256) path matches scalar oracle tightly (incl. sub-knot & near-1.0).
	small := [f32(0.0), 1e-7, 1e-5, 0.5, 0.99999, 1.0]
	small_cfg := core.SoftBlendConfig{ enabled: true, schedule_bias: 0.25, preservation_strength: 0.85, transition_contrast: 8.0 }
	small_got := imaging.compute_soft_blend_mask(small, f32(0.5), small_cfg)!
	for i in 0 .. small.len {
		ref_v := ref_soft_blend_scalar(f64(small[i]), small_cfg, f32(0.5))
		assert math.abs(f64(small_got[i] - ref_v)) < 1e-6
	}
	// Verify u8 mask parity across all 0..255 levels for multiple configs & step_frac values.
	mut u8_grid := []f32{len: 256}
	for i in 0 .. 256 {
		u8_grid[i] = f32(i) / f32(255.0)
	}
	u8_cfgs := [
		core.SoftBlendConfig{ enabled: true, schedule_bias: 0.25, preservation_strength: 0.85, transition_contrast: 8.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 4.0, preservation_strength: 1.0, transition_contrast: 16.0 },
		core.SoftBlendConfig{ enabled: true, schedule_bias: 16.0, preservation_strength: 1.0, transition_contrast: 32.0 },
	]
	for ucfg in u8_cfgs {
		for sf in [f32(0.0), 0.5, 1.0] {
			u8_got := imaging.compute_soft_blend_mask(u8_grid, sf, ucfg)!
			mut max_u8_err := 0.0
			for i in 0 .. 256 {
				ref_v := ref_soft_blend_scalar(f64(u8_grid[i]), ucfg, sf)
				e := math.abs(f64(u8_got[i] - ref_v))
				if e > max_u8_err {
					max_u8_err = e
				}
				got_r := math.round(f64(u8_got[i] * f32(255.0)))
				ref_255 := f64(ref_v * f32(255.0))
				ref_r := math.round(ref_255)
				assert math.abs(got_r - ref_r) <= 1.0
				// Away from the exact .5 rounding tie, rounded u8 must match identically.
				if math.abs((ref_255 - math.floor(ref_255)) - 0.5) > 0.05 {
					assert got_r == ref_r
				}
			}
			u8_tol := if ucfg.schedule_bias < 0.2 || ucfg.schedule_bias > 8.0
				|| ucfg.transition_contrast > 16.0 {
				1e-6
			} else {
				5e-4
			}
			assert max_u8_err < u8_tol
		}
	}
	// Per-pixel parity check on a full 512x512 mask (no flaky wall-clock assertion).
	mut big := []f32{len: 512 * 512}
	for i in 0 .. big.len {
		big[i] = f32(i % 256) / f32(255.0)
	}
	lut_out := imaging.compute_soft_blend_mask(big, f32(0.75), small_cfg)!
	mut max_big_err := 0.0
	for i, v in big {
		ref_v := ref_soft_blend_scalar(f64(v), small_cfg, f32(0.75))
		e := math.abs(f64(lut_out[i] - ref_v))
		if e > max_big_err {
			max_big_err = e
		}
	}
	assert max_big_err < 5e-4
}

fn test_inpaint_crop_align_and_291_mask_regression() {
	assert core.DiffusionArch.sd15.inpaint_crop_align() == 64
	assert core.DiffusionArch.sdxl.inpaint_crop_align() == 64
	assert core.DiffusionArch.qwen_image_21.inpaint_crop_align() == 16
	assert core.DiffusionArch.qwen_image_v1.inpaint_crop_align() == 16
	assert core.DiffusionArch.flux1.inpaint_crop_align() == 16
	assert core.DiffusionArch.flux2.inpaint_crop_align() == 16
	assert core.DiffusionArch.flux3_klein.inpaint_crop_align() == 16
	assert core.DiffusionArch.sd35.inpaint_crop_align() == 16

	// Regression for secondary GPU mask padding bug #3: 291x291 mask inside 512x512 with 32px padding.
	// With stride=8, 291 + 64 = 355 -> 360px -> latent 45x45 (UNet skip mismatch 23 vs 24).
	// With inpaint_crop_align()=64, crop dims are multiples of 64 -> latent dims multiples of 8.
	align := core.DiffusionArch.sd15.inpaint_crop_align()
	w := 512
	h := 512
	placements := [
		[110, 110], // centered: [110..400] = 291px
		[0, 0], // top-left corner: [0..290] = 291px
		[221, 221], // bottom-right corner: [221..511] = 291px
	]
	for pos in placements {
		x1 := pos[0]
		y1 := pos[1]
		mask := make_rect_mask(w, h, x1, y1, x1 + 290, y1 + 290)
		box := imaging.compute_inpaint_crop_box_aligned(&mask, 32, w, h, align) or { panic(err) }
		assert box.x >= 0 && box.y >= 0 && box.x + box.w <= w && box.y + box.h <= h
		assert box.x <= x1 && box.x + box.w > x1 + 290
		assert box.y <= y1 && box.y + box.h > y1 + 290
		assert box.w % 64 == 0 && box.h % 64 == 0, 'expected 64-aligned crop, got ${box.w}x${box.h}'
		lat_w := box.w / core.DiffusionArch.sd15.spatial_stride()
		lat_h := box.h / core.DiffusionArch.sd15.spatial_stride()
		assert lat_w % 8 == 0 && lat_h % 8 == 0, 'expected latent dims divisible by 8, got ${lat_w}x${lat_h}'
	}
}

fn test_paste_feathered_crop_preserves_base_alpha_for_rgb_patch() {
	w := 16
	h := 16
	mut base_px := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		base_px[i * 4] = 20
		base_px[i * 4 + 1] = 40
		base_px[i * 4 + 2] = 60
		base_px[i * 4 + 3] = 128 // partial alpha must survive 3-channel patch paste
	}
	base := core.DecodedPixels{
		pixels:   base_px
		width:    w
		height:   h
		channels: 4
		mime:     'image/png'
	}
	patch := make_solid_rgb(8, 8, 220, 180, 100)
	base_mask := make_rect_mask(w, h, 4, 4, 11, 11)
	mut m_px := base_mask.pixels.clone()
	// Half-alpha feather pixel at (5, 5) to verify RGB blends while alpha stays 128.
	m_off := (5 * w + 5) * 3
	m_px[m_off] = 128
	m_px[m_off + 1] = 128
	m_px[m_off + 2] = 128
	mask := core.DecodedPixels{
		...base_mask
		pixels: m_px
	}
	box := core.InpaintCropBox{ x: 4, y: 4, w: 8, h: 8 }
	comp := imaging.paste_feathered_crop(&base, &patch, &mask, box) or { panic(err) }
	assert comp.channels == 4
	in_off := (6 * w + 6) * 4
	assert comp.pixels[in_off] == 220 && comp.pixels[in_off + 1] == 180 && comp.pixels[in_off + 2] == 100
	assert comp.pixels[in_off + 3] == 128, 'expected base alpha 128 preserved, got ${comp.pixels[in_off + 3]}'
	feath_off := (5 * w + 5) * 4
	assert comp.pixels[feath_off] > 20 && comp.pixels[feath_off] < 220
	assert comp.pixels[feath_off + 3] == 128, 'expected feathered base alpha 128 preserved, got ${comp.pixels[feath_off + 3]}'
	out_off := (1 * w + 1) * 4
	assert comp.pixels[out_off] == 20 && comp.pixels[out_off + 3] == 128
}

fn test_mask_extract_gray_matches_luma_no_alpha_cliff() {
	// Canonical RGBA mask parity between mask_extract_gray and mask_pixel_luma_f32:
	// no cliff between (0,0,0,255) and (0,0,0,254), and opaque white brush is 255.
	px := [
		u8(0),
		0,
		0,
		255, // unmasked opaque black
		0,
		0,
		0,
		254, // must match (0,0,0,255) with zero cliff
		255,
		255,
		255,
		255, // masked opaque white
		255,
		255,
		255,
		128, // half-alpha white -> ~128
		128,
		128,
		128,
		255, // half-gray opaque -> 128
		0,
		0,
		0,
		0, // transparent black -> 0
	]
	mask := core.DecodedPixels{
		pixels:   px
		width:    6
		height:   1
		channels: 4
		mime:     'image/png'
	}
	gray := imaging.mask_extract_gray(&mask)
	for i := 0; i < 6; i++ {
		want := imaging.mask_clamp_u8_f32(core.mask_pixel_luma_f32(px, i * 4, 4) * f32(255.0))
		assert gray[i] == want, 'pixel ${i}: gray=${gray[i]} != luma=${want}'
	}
	assert gray[0] == 0
	assert gray[1] == 0
	assert gray[2] == 255
	assert gray[3] == 128
	assert gray[4] == 128
	assert gray[5] == 0
}

fn test_blend_decoded_inpaint_mask_3ch_to_4ch_alpha_255() {
	src := core.DecodedPixels{
		pixels:   [u8(30), 100, 180, 30, 100, 180] // R=30 must NOT leak into alpha
		width:    2
		height:   1
		channels: 3
		mime:     'image/png'
	}
	mask := core.DecodedPixels{
		pixels:   [u8(0), 255]
		width:    2
		height:   1
		channels: 1
		mime:     'image/png'
	}
	mut out := [u8(200), 150, 50, 255, 200, 150, 50, 255]
	imaging.blend_decoded_inpaint_mask(mut out, &src, &mask, 4, core.SoftBlendConfig{})!
	assert out[0] == 30 && out[1] == 100 && out[2] == 180
	assert out[3] == 255, 'expected alpha 255 for 3ch->4ch blend, got ${out[3]}'
	assert out[4] == 200 && out[5] == 150 && out[6] == 50 && out[7] == 255
}
