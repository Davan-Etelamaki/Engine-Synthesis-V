// Purpose: Runtime behavioral propagation tests for multi-arch and Qwen GPU
//          pipeline parameter wiring (W-AUDIT-1): NAG at cfg_scale=1.0, Flux
//          dual-pass CFG, ControlNet resize_mode & Flux fail-closed, soft_blend
//          inpaint parity, hires_fix upscale_factor, beta/sgm_uniform/normal
//          schedulers, FLUX.3 Klein PAG, and fail-closed unsupported features.
module gpu_pipeline

import math
import os
import diffusion.core
import diffusion.gpu_weights
import diffusion.imaging

fn gpw_emit_param_receipt(name string, test_name string) {
	dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')
	if dir.len == 0 {
		return
	}
	os.mkdir_all(dir) or { panic('failed to create receipt dir ${dir}: ${err}') }
	path := os.join_path(dir, 'gpu_pipeline_param_wiring.receipt')
	mut f := os.open_append(path) or { panic('failed to open receipt ${path}: ${err}') }
	f.writeln('PASS|param_prop|${name}|${test_name}') or {
		f.close()
		panic('failed to write receipt ${path}: ${err}')
	}
	f.close()
}

fn test_nag_activates_cfg_at_unity_scale_qwen_and_multi() {
	st_one := core.WorkflowStage{
		width:     512
		height:    512
		steps:     8
		cfg_scale: 1.0
	}
	plan_nag := core.WorkflowPlan{
		guidance_mode: .nag
		nag_scale:     3.5
		stages:        [st_one]
	}
	assert qp_stage_needs_cfg(&plan_nag, &st_one)
	assert multi_stage_needs_cfg(false, &plan_nag, &st_one)
	// Even on guidance-embedded Flux, NAG > 1.0 enables negative prompt pass.
	assert multi_stage_needs_cfg(true, &plan_nag, &st_one)

	// Negative control: NAG with nag_scale == 1.0 at cfg_scale == 1.0 stays single-pass.
	plan_nag_unity := core.WorkflowPlan{
		guidance_mode: .nag
		nag_scale:     1.0
		stages:        [st_one]
	}
	assert !qp_stage_needs_cfg(&plan_nag_unity, &st_one)
	assert !multi_stage_needs_cfg(false, &plan_nag_unity, &st_one)
	gpw_emit_param_receipt('diffusion.nag_unity_cfg_activation', 'test_nag_activates_cfg_at_unity_scale_qwen_and_multi')
}

fn test_flux_guidance_embedded_dual_pass_cfg_triggers() {
	st_cfg := core.WorkflowStage{
		width:     512
		height:    512
		steps:     8
		cfg_scale: 3.5
	}
	// Plain CFG on guidance-embedded Flux without negative/rescale/clamp stays single-pass.
	p_single := core.WorkflowPlan{
		guidance_mode: .cfg
		stages:        [st_cfg]
	}
	assert !multi_stage_needs_cfg(true, &p_single, &st_cfg)

	// Non-default guidance_mode (cfg_zero_star / apg) enables true dual-pass CFG.
	p_apg := core.WorkflowPlan{
		guidance_mode: .apg
		stages:        [st_cfg]
	}
	assert multi_stage_needs_cfg(true, &p_apg, &st_cfg)

	// Non-empty negative_prompt enables dual-pass CFG on guidance-embedded Flux.
	p_neg := core.WorkflowPlan{
		guidance_mode:   .cfg
		negative_prompt: 'blurry, distorted'
		stages:          [st_cfg]
	}
	assert multi_stage_needs_cfg(true, &p_neg, &st_cfg)

	// Positive rescale_phi enables dual-pass CFG on guidance-embedded Flux.
	p_phi := core.WorkflowPlan{
		guidance_mode: .cfg
		rescale_phi:   0.7
		stages:        [st_cfg]
	}
	assert multi_stage_needs_cfg(true, &p_phi, &st_cfg)

	// guidance_clamp.enabled enables dual-pass CFG on guidance-embedded Flux.
	p_clamp := core.WorkflowPlan{
		guidance_mode:  .cfg
		guidance_clamp: core.GuidanceClampConfig{
			enabled:    true
			percentile: 0.99
		}
		stages:         [st_cfg]
	}
	assert multi_stage_needs_cfg(true, &p_clamp, &st_cfg)
	gpw_emit_param_receipt('diffusion.flux_dual_pass_cfg_triggers', 'test_flux_guidance_embedded_dual_pass_cfg_triggers')
}

fn test_multi_normalize_control_maps_respects_resize_mode() {
	// 16x8 landscape image: left/right border quarters are red (255,0,0), center is green (0,255,0).
	w := 16
	h := 8
	mut px := []u8{len: w * h * 3}
	for y in 0 .. h {
		for x in 0 .. w {
			off := (y * w + x) * 3
			if x < 4 || x >= 12 {
				px[off] = 255
				px[off + 1] = 0
				px[off + 2] = 0
			} else {
				px[off] = 0
				px[off + 1] = 255
				px[off + 2] = 0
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
	u_fill := [core.ControlNetUnit{
		model:       'canny'
		resize_mode: .fill
	}]
	u_crop := [core.ControlNetUnit{
		model:       'canny'
		resize_mode: .crop
	}]
	u_stretch := [core.ControlNetUnit{
		model:       'canny'
		resize_mode: .just_resize
	}]
	h_fill := multi_normalize_control_maps_rgb_ext([src], u_fill, 8, 8)![0]
	h_crop := multi_normalize_control_maps_rgb_ext([src], u_crop, 8, 8)![0]
	h_stretch := multi_normalize_control_maps_rgb_ext([src], u_stretch, 8, 8)![0]

	// In .fill (letterbox 16x8 into 8x8), top row y=0 is black (0,0,0).
	plane := 64
	assert h_fill[0] == f32(0.0) && h_fill[plane] == f32(0.0) && h_fill[2 * plane] == f32(0.0)
	// In .crop (center-crop 8x8 from 16x8), top-left pixel is pure green (center region).
	assert h_crop[0] < f32(0.05) && h_crop[plane] > f32(0.95)
	// In .just_resize (stretch 16x8 -> 8x8), top-left pixel is red (left border preserved).
	assert h_stretch[0] > f32(0.95) && h_stretch[plane] < f32(0.05)
	gpw_emit_param_receipt('diffusion.controlnet_resize_mode', 'test_multi_normalize_control_maps_respects_resize_mode')
}

fn test_multi_blend_inpaint_mask_applies_soft_blend() {
	init_px := core.DecodedPixels{
		pixels:   [u8(20), 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20]
		width:    2
		height:   2
		channels: 3
		mime:     'image/png'
	}
	// Mid-gray mask (0.5) so soft_blend non-linearity shifts blended output vs linear 0.5.
	mask_px := core.DecodedPixels{
		pixels:   [u8(128), 128, 128, 128]
		width:    2
		height:   2
		channels: 1
		mime:     'image/png'
	}
	mut rgb_lin := []u8{len: 12, init: u8(220)}
	multi_blend_inpaint_mask_ext(mut rgb_lin, 2, 2, &init_px, &mask_px, core.SoftBlendConfig{
		enabled: false
	})!

	sb := core.SoftBlendConfig{
		enabled:               true
		schedule_bias:         0.25
		preservation_strength: 0.85
		transition_contrast:   8.0
	}
	mut rgb_soft := []u8{len: 12, init: u8(220)}
	multi_blend_inpaint_mask_ext(mut rgb_soft, 2, 2, &init_px, &mask_px, sb)!

	// Verify exact parity with compute_soft_blend_mask oracle and distinctness from linear.
	expected_m := imaging.compute_soft_blend_mask([f32(128.0) / f32(255.0)], f32(1.0), sb)![0]
	expected_u8 := u8(math.round(f64(expected_m * f32(220.0) + (f32(1.0) - expected_m) * f32(20.0))))
	assert rgb_soft[0] == expected_u8
	assert rgb_soft[0] != rgb_lin[0]
	gpw_emit_param_receipt('diffusion.inpaint_soft_blend_parity', 'test_multi_blend_inpaint_mask_applies_soft_blend')
}

fn test_hires_fix_stage_dims_resolution() {
	s0 := core.WorkflowStage{
		kind:   .txt2img
		width:  512
		height: 512
		steps:  10
	}
	w0, h0 := qp_resolve_stage_dims(&s0, 0, 0, 8)!
	assert w0 == 512 && h0 == 512

	s1 := core.WorkflowStage{
		kind:           .hires_refine
		width:          512
		height:         512
		steps:          6
		upscale_factor: 1.5
	}
	w1_sd, h1_sd := qp_resolve_stage_dims(&s1, w0, h0, 8)!
	assert w1_sd == 768 && h1_sd == 768

	w1_dit, h1_dit := qp_resolve_stage_dims(&s1, w0, h0, 16)!
	assert w1_dit == 768 && h1_dit == 768

	// Non-stride-aligned dims fail closed.
	s_bad := core.WorkflowStage{
		kind:   .txt2img
		width:  510
		height: 512
		steps:  4
	}
	if _, _ := qp_resolve_stage_dims(&s_bad, 0, 0, 16) {
		assert false, 'expected non-stride-aligned dims rejection'
	}
	gpw_emit_param_receipt('diffusion.hires_fix_stage_dims', 'test_hires_fix_stage_dims_resolution')
}

fn test_multi_resolve_schedule_honors_beta_sgm_normal_and_rejects_invalid() {
	steps := 8
	for arch in [core.DiffusionArch.sd15, .sdxl] {
		s_karras, _ := multi_resolve_schedule_sigmas_ext(arch, &core.WorkflowStage{
			scheduler: .karras
		}, steps, 4096, false)!
		for sched in [core.SchedulerKind.beta, .sgm_uniform, .normal] {
			got, dts := multi_resolve_schedule_sigmas_ext(arch, &core.WorkflowStage{
				scheduler: sched
			}, steps, 4096, false)!
			ref := core.build_sigmas(sched, steps, 4096)!
			assert got.len == ref.len
			assert dts.len == steps
			for i in 0 .. ref.len {
				assert math.abs(got[i] - ref[i]) < 1e-12
			}
			// Must not silently overwrite with karras.
			mut max_diff := 0.0
			for i in 0 .. steps {
				d := math.abs(got[i] - s_karras[i])
				if d > max_diff {
					max_diff = d
				}
			}
			assert max_diff > 1e-3, 'expected ${sched.str()} to differ from karras on ${arch.str()}'
		}
		// flow_map_klein is incompatible with SD1.5 / SDXL.
		if _, _ := multi_resolve_schedule_sigmas_ext(arch, &core.WorkflowStage{
			scheduler: .flow_map_klein
		}, steps, 4096, false)
		{
			assert false, 'expected flow_map_klein rejection on ${arch.str()}'
		}
	}
	// VE/DDPM schedulers are incompatible with flow-matching DiT arches.
	for flow_arch in [core.DiffusionArch.sd35, .flux1, .flux2, .flux3_klein] {
		for bad_sched in [core.SchedulerKind.karras, .ddim, .beta, .sgm_uniform, .normal] {
			if _, _ := multi_resolve_schedule_sigmas_ext(flow_arch, &core.WorkflowStage{
				scheduler: bad_sched
			}, steps, 4096, false)
			{
				assert false, 'expected ${bad_sched.str()} rejection on ${flow_arch.str()}'
			}
		}
	}
	// flow_map_klein is incompatible with non-Klein flow arches.
	for non_klein in [core.DiffusionArch.sd35, .flux1, .flux2] {
		if _, _ := multi_resolve_schedule_sigmas_ext(non_klein, &core.WorkflowStage{
			scheduler: .flow_map_klein
		}, steps, 4096, false)
		{
			assert false, 'expected flow_map_klein rejection on ${non_klein.str()}'
		}
	}
	gpw_emit_param_receipt('diffusion.scheduler_beta_sgm_normal', 'test_multi_resolve_schedule_honors_beta_sgm_normal_and_rejects_invalid')
}

fn test_fail_closed_unsupported_arch_feature_combos() {
	// 1. FreeU (non-unity spectral_balance) rejected on DiT arches, accepted on UNet arches.
	p_freeu := core.WorkflowPlan{
		spectral_balance: core.SpectralBalanceConfig{
			b1: 1.3
			b2: 1.4
			s1: 0.9
			s2: 0.2
		}
	}
	for unet_arch in [core.DiffusionArch.sd15, .sdxl] {
		multi_validate_plan_features(unet_arch, &p_freeu, false)!
	}
	for dit_arch in [core.DiffusionArch.sd35, .flux1, .flux2, .flux3_klein] {
		if _ := multi_validate_plan_features(dit_arch, &p_freeu, false) {
			assert false, 'expected spectral_balance rejection on ${dit_arch.str()}'
		}
	}
	if _ := qp_validate_plan_features(.qwen_image_21, &p_freeu, unsafe { nil }, false) {
		assert false, 'expected spectral_balance rejection on qwen_image_21'
	}

	// 2. clip_skip >= 2 rejected on non-CLIP arches (flux3_klein, qwen_*), accepted on CLIP arches.
	p_cs := core.WorkflowPlan{
		clip_skip: 2
	}
	for clip_arch in [core.DiffusionArch.sd15, .sdxl, .sd35, .flux1, .flux2] {
		multi_validate_plan_features(clip_arch, &p_cs, false)!
	}
	if _ := multi_validate_plan_features(.flux3_klein, &p_cs, false) {
		assert false, 'expected clip_skip>=2 rejection on flux3_klein'
	}
	if _ := qp_validate_plan_features(.qwen_image_21, &p_cs, unsafe { nil }, false) {
		assert false, 'expected clip_skip>=2 rejection on qwen_image_21'
	}

	// 3. token_merge_ratio > 0 rejected on sd35 / flux*.
	p_tome := core.WorkflowPlan{
		token_merge_ratio: 0.2
	}
	for dit_arch in [core.DiffusionArch.sd35, .flux1, .flux2, .flux3_klein] {
		if _ := multi_validate_plan_features(dit_arch, &p_tome, false) {
			assert false, 'expected token_merge_ratio rejection on ${dit_arch.str()}'
		}
	}

	// 4. ControlNet active units rejected on Flux arches (flux1/flux2/flux3_klein).
	p_cn := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				width:       512
				height:      512
				steps:       4
				controlnets: [
					core.ControlNetUnit{
						model:   'canny'
						enabled: true
						weight:  0.8
					},
				]
			},
		]
	}
	for flux_arch in [core.DiffusionArch.flux1, .flux2, .flux3_klein] {
		if _ := multi_validate_plan_features(flux_arch, &p_cn, false) {
			assert false, 'expected ControlNet rejection on ${flux_arch.str()}'
		}
	}
	multi_validate_plan_features(.sdxl, &p_cn, false)!
	multi_validate_plan_features(.sd35, &p_cn, false)!

	// 5. Qwen reference_guide.weight > 0 without init_image or reference_images_b64 fails closed.
	p_ref := core.WorkflowPlan{
		reference_guide: core.ReferenceGuideConfig{
			weight: 0.5
		}
	}
	if _ := qp_validate_plan_features(.qwen_image_21, &p_ref, unsafe { nil }, false) {
		assert false, 'expected reference_guide without reference latent rejection on Qwen'
	}
	qp_validate_plan_features(.qwen_image_21, &p_ref, unsafe { nil }, true)!

	// 6. quant_mode compatibility against loaded GpuModelWeights.
	w_dense_bf16 := gpu_weights.GpuModelWeights{
		arch:          .sdxl
		dense_tensors: {
			'w': gpu_weights.GpuTensorBuf{
				dtype: 'BF16'
			}
		}
	}
	w_exl3 := gpu_weights.GpuModelWeights{
		arch:        .qwen_image_21
		exl3_layers: {
			'l0': gpu_weights.GpuExl3Layer{}
		}
	}
	w_fp8 := gpu_weights.GpuModelWeights{
		arch:          .flux1
		dense_tensors: {
			'w': gpu_weights.GpuTensorBuf{
				dtype: 'F8_E4M3'
			}
		}
	}
	validate_loaded_quant_mode('', &w_dense_bf16, .sdxl)!
	validate_loaded_quant_mode('exl3', &w_exl3, .qwen_image_21)!
	validate_loaded_quant_mode('fp8', &w_fp8, .flux1)!
	if _ := validate_loaded_quant_mode('exl3', &w_dense_bf16, .sdxl) {
		assert false, 'expected quant_mode=exl3 mismatch rejection on dense BF16 weights'
	}
	if _ := validate_loaded_quant_mode('fp8', &w_exl3, .qwen_image_21) {
		assert false, 'expected quant_mode=fp8 mismatch rejection on EXL3 weights'
	}
	if _ := validate_loaded_quant_mode('svdquant', &w_fp8, .flux1) {
		assert false, 'expected quant_mode=svdquant mismatch rejection on FP8 weights'
	}

	// 7. Non-default attn_backend and use_hadamard rejected on multi-arch.
	p_attn := core.WorkflowPlan{
		attn_backend: .sage2
	}
	p_had := core.WorkflowPlan{
		use_hadamard: true
	}
	for arch in [core.DiffusionArch.sd15, .sdxl, .sd35, .flux1, .flux2, .flux3_klein] {
		if _ := multi_validate_plan_features(arch, &p_attn, false) {
			assert false, 'expected attn_backend=sage2 rejection on ${arch.str()}'
		}
		if _ := multi_validate_plan_features(arch, &p_had, false) {
			assert false, 'expected use_hadamard=true rejection on ${arch.str()}'
		}
	}

	// 8. FLUX.3 Klein PAG is now supported.
	assert multi_arch_supports_pag(.flux3_klein)
	p_clean := core.WorkflowPlan{}
	multi_validate_plan_features(.flux3_klein, &p_clean, true)!
	gpw_emit_param_receipt('diffusion.unsupported_arch_features_fail_closed', 'test_fail_closed_unsupported_arch_feature_combos')
}
