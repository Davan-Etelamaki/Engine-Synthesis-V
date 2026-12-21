// Scope: ControlNet validation, arch compatibility, hint-to-latent contracts, curves, and residual accumulation.
// Targets: DiT/UNet compatibility mapping, arch rejection, hint normalization/strides, guidance curves, zero identity.
// Invariants: invalid weights/windows/arches fail default-DENY, hints match latent /8 dims, weight=0 preserves dst.
module diffusion

import math

fn test_controlnet_compatibility_and_validation() {
	assert compatible_controlnet_kind(.qwen_image_21) == .dit_block_inject
	assert compatible_controlnet_kind(.flux1) == .dit_block_inject
	assert compatible_controlnet_kind(.sd35) == .dit_block_inject
	assert compatible_controlnet_kind(.sdxl) == .unet_residual
	assert compatible_controlnet_kind(.sd15) == .unet_residual

	good := ControlNetUnit{
		model:          'canny-ctrl'
		image_b64:      'AAAA'
		preprocessor:   .canny
		weight:         0.85
		guidance_start: 0.1
		guidance_end:   0.9
		control_mode:   .balanced
		low_thresh:     0.1
		high_thresh:    0.3
	}
	validate_controlnet_unit(good, .qwen_image_21) or { panic(err) }

	bad_weight := ControlNetUnit{
		model:     'canny-ctrl'
		image_b64: 'AAAA'
		weight:    4.5
	}
	mut failed_w := false
	validate_controlnet_unit(bad_weight, .flux1) or { failed_w = true }
	assert failed_w

	bad_window := ControlNetUnit{
		model:          'canny-ctrl'
		image_b64:      'AAAA'
		guidance_start: 0.8
		guidance_end:   0.2
	}
	mut failed_win := false
	validate_controlnet_unit(bad_window, .sdxl) or { failed_win = true }
	assert failed_win

	bad_empty := ControlNetUnit{
		model:     ''
		image_b64: 'AAAA'
	}
	mut failed_e := false
	validate_controlnet_unit(bad_empty, .sd15) or { failed_e = true }
	assert failed_e
}

fn test_controlnet_guidance_window_and_mode_curves() {
	bal := ControlNetUnit{
		model:          'c1'
		image_b64:      'AA'
		weight:         1.0
		guidance_start: 0.2
		guidance_end:   0.8
		control_mode:   .balanced
	}
	assert controlnet_effective_weight(bal, 0.1, 0, 8) == 0.0
	assert controlnet_effective_weight(bal, 0.9, 4, 8) == 0.0
	assert math.abs(controlnet_effective_weight(bal, 0.5, 0, 8) - 1.0) < 1e-6
	assert math.abs(controlnet_effective_weight(bal, 0.5, 7, 8) - 1.0) < 1e-6

	cp := ControlNetUnit{
		model:          'c2'
		image_b64:      'AA'
		weight:         1.0
		guidance_start: 0.0
		guidance_end:   1.0
		control_mode:   .control_priority
	}
	cp_early := controlnet_effective_weight(cp, 0.5, 0, 9)
	cp_late := controlnet_effective_weight(cp, 0.5, 8, 9)
	assert cp_late > cp_early
	assert math.abs(cp_early - 1.0) < 1e-6
	assert math.abs(cp_late - 1.35) < 1e-6

	pp := ControlNetUnit{
		model:          'c3'
		image_b64:      'AA'
		weight:         1.0
		guidance_start: 0.0
		guidance_end:   1.0
		control_mode:   .prompt_priority
	}
	pp_early := controlnet_effective_weight(pp, 0.5, 0, 9)
	pp_late := controlnet_effective_weight(pp, 0.5, 8, 9)
	assert pp_early < pp_late
	assert math.abs(pp_early - 0.25) < 1e-6
	assert math.abs(pp_late - 1.0) < 1e-6

	sched := schedule_controlnets_for_step([bal, cp], .qwen_image_21, 0.1, 4, 9)
	assert sched.len == 2
	assert !sched[0].active
	assert sched[1].active
	assert sched[1].kind == .dit_block_inject
}

fn test_accumulate_control_residuals_and_zero_identity() {
	base := [f32(1.25), -2.5, 3.75, 0.125]
	r1 := [f32(2.0), 4.0, -2.0, 8.0]
	r2 := [f32(-1.0), 1.0, 1.0, 0.0]

	// Zero weights must preserve exact bit-for-bit identity
	mut dst_zero := base.clone()
	accumulate_control_residuals_f32(mut dst_zero, [r1, r2], [f32(0.0), 0.0]) or { panic(err) }
	assert dst_zero == base

	// Multi-ControlNet weighted sum
	mut dst := base.clone()
	accumulate_control_residuals_f32(mut dst, [r1, r2], [f32(0.5), 1.0]) or { panic(err) }
	assert math.abs(dst[0] - 1.25) < 1e-6
	assert math.abs(dst[1] - 0.5) < 1e-6
	assert math.abs(dst[2] - 3.75) < 1e-6
	assert math.abs(dst[3] - 4.125) < 1e-6

	// Shape mismatch must fail
	mut bad_dst := [f32(0.0), 0.0]
	mut shape_failed := false
	accumulate_control_residuals_f32(mut bad_dst, [r1], [f32(1.0)]) or { shape_failed = true }
	assert shape_failed
}

fn controlnet_hint_out_dims(h int, w int) (int, int) {
	mut ch_h := h
	mut ch_w := w
	for st in classic_controlnet_hint_strides() {
		ch_h = (ch_h + 2 - 3) / st + 1
		ch_w = (ch_w + 2 - 3) / st + 1
	}
	return ch_h, ch_w
}

// Scope: ControlNet hint-to-latent spatial dimension contract across SD1.5, SDXL, and non-square RGBA inputs.
// Targets: classic_controlnet_hint_strides and normalize_init_image_rgb.
// Invariants: normalized RGB (channels==3) maps (stage_w, stage_h) through the 8x stem to (stage_h/8, stage_w/8).
fn test_controlnet_hint_to_latent_dimension_contract() {
	// Canonical SD1.5 (512x512 -> 64x64) and SDXL (1024x1024 -> 128x128).
	sd15_h, sd15_w := controlnet_hint_out_dims(512, 512)
	assert sd15_h == 64 && sd15_w == 64
	sdxl_h, sdxl_w := controlnet_hint_out_dims(1024, 1024)
	assert sdxl_h == 128 && sdxl_w == 128

	// Mismatched non-square RGBA (968x1536x4) normalized to each stage target.
	// Fill 2x2 corner blocks so half-pixel-center 3x vertical downsampling (1536->512,
	// fy(0)=1.0, fy(511)=1534.0) samples solidly inside each corner patch.
	src_w := 968
	src_h := 1536
	mut rgba := []u8{len: src_w * src_h * 4}
	for dy := 0; dy < 2; dy++ {
		for dx := 0; dx < 2; dx++ {
			tl := (dy * src_w + dx) * 4
			rgba[tl] = 25
			rgba[tl + 1] = 130
			rgba[tl + 2] = 240
			rgba[tl + 3] = 12
			br := ((src_h - 1 - dy) * src_w + (src_w - 1 - dx)) * 4
			rgba[br] = 210
			rgba[br + 1] = 60
			rgba[br + 2] = 15
			rgba[br + 3] = 0
		}
	}
	src_img := DecodedPixels{
		pixels:   rgba
		width:    src_w
		height:   src_h
		channels: 4
		mime:     'image/png'
	}

	// Un-normalized source dimensions do not match 512x512 or 1024x1024 latent grids.
	raw_h, raw_w := controlnet_hint_out_dims(src_h, src_w)
	assert raw_h == 192 && raw_w == 121

	stages := [
		[512, 512]!,
		[1024, 1024]!,
		[768, 1024]!,
	]
	for stg in stages {
		stage_w := stg[0]
		stage_h := stg[1]
		norm := normalize_init_image_rgb(&src_img, stage_w, stage_h) or { panic(err) }
		assert norm.width == stage_w
		assert norm.height == stage_h
		assert norm.channels == 3
		assert norm.pixels.len == stage_w * stage_h * 3
		assert norm.pixels[0] == 25 && norm.pixels[1] == 130 && norm.pixels[2] == 240
		last_rgb := (stage_w * stage_h - 1) * 3
		assert norm.pixels[last_rgb] == 210 && norm.pixels[last_rgb + 1] == 60
			&& norm.pixels[last_rgb + 2] == 15

		hint_h, hint_w := controlnet_hint_out_dims(norm.height, norm.width)
		assert hint_h == stage_h / 8
		assert hint_w == stage_w / 8
	}
}

// Scope: Fail-closed ControlNet architecture compatibility rejections for SD1.5 checkpoints.
// Targets: classify_controlnet_arch_from_header, validate_qwen21_fun_controlnet_header, validate_classic_controlnet_arch.
// Invariants: SD1.5 ControlNets pass on sd15 and are rejected on qwen_image_21 and sdxl.
fn test_controlnet_arch_rejects_sd15_on_qwen21_and_sdxl() {
	sd15_tensors := {
		'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight': SafetensorsTensorInfo{
			name:   'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight'
			dtype:  'F16'
			shape:  [i64(4), i64(768)]
			offset: 0
			length: 4 * 768 * 2
		}
	}
	sd15_shape_hdr := SafetensorsHeader{
		path:     'sd15_shape_cn.safetensors'
		tensors:  sd15_tensors
		metadata: map[string]string{}
	}
	sd15_meta_hdr := SafetensorsHeader{
		path:     'sd15_meta_cn.safetensors'
		tensors:  sd15_tensors
		metadata: {
			'exl3_arch': 'sd15'
		}
	}

	for hdr in [sd15_shape_hdr, sd15_meta_hdr] {
		// Positive control: SD1.5 ControlNet classifies and validates on sd15.
		assert classify_controlnet_arch_from_header(&hdr) == 'sd15'
		validate_classic_controlnet_arch(&hdr, .sd15) or { panic(err) }

		// Fail-closed: reject SD1.5 CN on qwen_image_21 (Fun-ControlNet and classic guards).
		mut rejected_qwen_fun := false
		mut qwen_fun_err := ''
		validate_qwen21_fun_controlnet_header(&hdr) or {
			rejected_qwen_fun = true
			qwen_fun_err = err.msg()
		}
		assert rejected_qwen_fun, 'expected sd15 CN to be rejected by validate_qwen21_fun_controlnet_header'
		assert qwen_fun_err.contains('sd15') && qwen_fun_err.contains('qwen_image_21')

		mut rejected_qwen_classic := false
		mut qwen_classic_err := ''
		validate_classic_controlnet_arch(&hdr, .qwen_image_21) or {
			rejected_qwen_classic = true
			qwen_classic_err = err.msg()
		}
		assert rejected_qwen_classic, 'expected sd15 CN to be rejected on qwen_image_21 target'
		assert qwen_classic_err.contains('qwen_image_21')

		// Fail-closed: reject SD1.5 CN on sdxl.
		mut rejected_sdxl := false
		mut sdxl_err := ''
		validate_classic_controlnet_arch(&hdr, .sdxl) or {
			rejected_sdxl = true
			sdxl_err = err.msg()
		}
		assert rejected_sdxl, 'expected sd15 CN to be rejected on sdxl target'
		assert sdxl_err.contains('mismatch')
	}
}
