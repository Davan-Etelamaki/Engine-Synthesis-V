module engine

import diffusion.core
import diffusion.guidance

fn find_preset(name string) ?core.WorkflowPreset {
	target := name.trim_space().to_lower()
	for p in core.builtin_presets() {
		if p.name == target {
			return p
		}
	}
	return none
}

fn validate_lora_unit(u core.LoraUnit) ! {
	if u.name.trim_space().len == 0 {
		return error('lora name must not be empty')
	}
	if !core.is_finite_f32(u.weight) || u.weight < -4.0 || u.weight > 4.0 {
		return error('lora ${u.name} weight must be finite in [-4.0, 4.0], got ${u.weight}')
	}
	if !core.is_finite_f32(u.text_weight) || u.text_weight < -4.0 || u.text_weight > 4.0 {
		return error('lora ${u.name} text_weight must be finite in [-4.0, 4.0], got ${u.text_weight}')
	}
	if !core.is_finite_f32(u.start_step) || !core.is_finite_f32(u.end_step) || u.start_step < 0.0
		|| u.end_step > 1.0 || u.start_step > u.end_step {
		return error('lora ${u.name} step window [${u.start_step}, ${u.end_step}] invalid')
	}
	for idx, bw in u.block_weights {
		if !core.is_finite_f32(bw) || bw < -4.0 || bw > 4.0 {
			return error('lora ${u.name} block_weights[${idx}] must be finite in [-4.0, 4.0], got ${bw}')
		}
	}
}

fn validate_workflow_stage(stage &core.WorkflowStage, arch core.DiffusionArch, stride int, has_image bool, has_mask bool) ! {
	if stage.width <= 0 || stage.height <= 0 {
		return error('stage dimensions must be positive, got ${stage.width}x${stage.height}')
	}
	if stage.width > core.max_workflow_dim || stage.height > core.max_workflow_dim {
		return error('stage dimensions ${stage.width}x${stage.height} exceed max ${core.max_workflow_dim}')
	}
	if stage.width % stride != 0 || stage.height % stride != 0 {
		return error('stage dimensions ${stage.width}x${stage.height} must be divisible by spatial stride ${stride}')
	}
	if stage.steps < 1 || stage.steps > 200 {
		return error('stage steps must be in [1, 200], got ${stage.steps}')
	}
	if !core.is_finite_f32(stage.cfg_scale) || stage.cfg_scale < 0.0 || stage.cfg_scale > 30.0 {
		return error('stage cfg_scale must be finite in [0.0, 30.0], got ${stage.cfg_scale}')
	}
	if !core.is_finite_f32(stage.denoise) || stage.denoise <= 0.0 || stage.denoise > 1.0 {
		return error('stage denoise must be finite in (0.0, 1.0], got ${stage.denoise}')
	}
	if !core.is_finite_f32(stage.upscale_factor) || stage.upscale_factor < 1.0
		|| stage.upscale_factor > 4.0 {
		return error('stage upscale_factor must be finite in [1.0, 4.0], got ${stage.upscale_factor}')
	}
	if stage.kind == .img2img && !has_image {
		return error('img2img stage requires an input image')
	}
	if stage.kind == .inpaint && !has_mask {
		return error('inpaint stage requires a mask image')
	}
	for lu in stage.loras {
		validate_lora_unit(lu)!
	}
	for cn in stage.controlnets {
		core.validate_controlnet_unit(cn, arch)!
	}
}

fn validate_and_finalize_workflow(req &core.ImageGenRequest, arch core.DiffusionArch, has_image bool, has_mask bool, default_kind core.StageKind, default_denoise f32) !core.WorkflowPlan {
	cleaned_prompt, prompt_loras := core.extract_prompt_loras(req.prompt)
	merged_loras := core.merge_lora_units(req.loras, prompt_loras)
	for lu in merged_loras {
		validate_lora_unit(lu)!
	}
	if req.output_compression < 1 || req.output_compression > 100 {
		return error('output_compression must be in [1, 100], got ${req.output_compression}')
	}
	resp_fmt := if req.response_format.len > 0 {
		req.response_format.trim_space().to_lower()
	} else {
		'b64_json'
	}
	if resp_fmt !in ['b64_json', 'url', 'data_uri'] {
		return error('unsupported response_format: ${resp_fmt}')
	}
	if req.n < 1 || req.n > 16 {
		return error('n must be in [1, 16], got ${req.n}')
	}
	core.validate_guidance_params(req)!
	core.validate_cache_and_attn_params(req)!
	for a in req.t2i_adapters {
		core.validate_adapter_spec(a, 't2i_adapter')!
	}
	for a in req.ip_adapters {
		core.validate_adapter_spec(a, 'ip_adapter')!
	}
	for a in req.control_lora {
		core.validate_adapter_spec(a, 'control_lora')!
	}

	mut background := req.background
	mut preset_name := ''
	mut raw_stages := []core.WorkflowStage{}

	if req.stages.len > 0 {
		raw_stages = req.stages.clone()
	} else if req.preset.trim_space().len > 0 {
		preset := find_preset(req.preset) or {
			return error('unknown workflow preset: ${req.preset}')
		}
		preset_name = preset.name
		raw_stages = preset.default_stages.clone()
		if req.background == .opaque && preset.default_background == .transparent {
			background = .transparent
		}
	} else {
		raw_stages = [
			core.WorkflowStage{
				kind:           default_kind
				width:          req.width
				height:         req.height
				steps:          req.steps
				cfg_scale:      req.cfg_scale
				denoise:        default_denoise
				sampler:        req.sampler
				scheduler:      req.scheduler
				upscale_factor: 1.0
				loras:          merged_loras.clone()
				controlnets:    req.controlnets.clone()
			},
		]
	}

	if background == .transparent && !core.arch_supports_rgba(arch) {
		return error('transparent background is not supported on architecture ${arch}')
	}
	if raw_stages.len == 0 || raw_stages.len > core.max_workflow_stages {
		return error('workflow stage count must be in [1, ${core.max_workflow_stages}], got ${raw_stages.len}')
	}

	stride := core.arch_spatial_stride(arch)
	mut final_stages := []core.WorkflowStage{cap: raw_stages.len}
	for s in raw_stages {
		stage_loras := if s.loras.len > 0 {
			core.merge_lora_units(s.loras, merged_loras)
		} else {
			merged_loras.clone()
		}
		raw_stage_cns := if s.controlnets.len > 0 {
			s.controlnets.clone()
		} else {
			req.controlnets.clone()
		}
		mut stage_cns := []core.ControlNetUnit{cap: raw_stage_cns.len}
		for cn in raw_stage_cns {
			if cn.enabled {
				stage_cns << cn
			}
		}
		normalized := core.WorkflowStage{
			kind:           s.kind
			width:          if s.width > 0 { s.width } else { req.width }
			height:         if s.height > 0 { s.height } else { req.height }
			steps:          if s.steps > 0 { s.steps } else { req.steps }
			cfg_scale:      if s.cfg_scale > 0.0 || s.kind != .txt2img {
				s.cfg_scale
			} else {
				req.cfg_scale
			}
			denoise:        if s.denoise > 0.0 { s.denoise } else { default_denoise }
			sampler:        s.sampler
			scheduler:      s.scheduler
			upscale_factor: if s.upscale_factor > 0.0 { s.upscale_factor } else { f32(1.0) }
			loras:          stage_loras
			controlnets:    stage_cns
		}
		// In explicit multi-stage pipelines, allow inpaint stage when a mask is supplied
		// or allow caller-defined pipeline validation if later stage follows txt2img.
		stage_has_img := has_image || final_stages.len > 0
		stage_has_mask := has_mask || (s.kind == .inpaint && final_stages.len > 0 && req.stages.len > 0)
		validate_workflow_stage(&normalized, arch, stride, stage_has_img, stage_has_mask)!
		final_stages << normalized
	}

	mut effective_prompt := cleaned_prompt
	if effective_prompt.contains('{') && effective_prompt.contains('|')
		&& effective_prompt.contains('}') {
		combos := core.expand_prompt_choices(effective_prompt, req.seed, 256)!
		if combos.len > 0 {
			effective_prompt = combos[0]
		}
	}
	prompt_schedule := if effective_prompt.contains('[') && effective_prompt.contains(']') {
		core.compile_prompt_schedule_entries(effective_prompt, final_stages[0].steps)!
	} else {
		[]core.StepPromptEntry{}
	}
	if prompt_schedule.len > 0 && (effective_prompt.contains(':') || effective_prompt.contains('|')) {
		effective_prompt = prompt_schedule[0].prompt
	}

	return core.WorkflowPlan{
		model:                req.model
		arch:                 arch
		prompt:               effective_prompt
		negative_prompt:      req.negative_prompt
		seed:                 req.seed
		output_format:        req.output_format
		output_compression:   req.output_compression
		background:           background
		response_format:      resp_fmt
		loras:                merged_loras
		embeddings:           req.embeddings.clone()
		t2i_adapters:         req.t2i_adapters.clone()
		ip_adapters:          req.ip_adapters.clone()
		control_lora:         req.control_lora.clone()
		stages:               final_stages
		preset_name:          preset_name
		guidance_mode:        req.guidance_mode
		rescale_phi:          req.rescale_phi
		zero_init_steps:      req.zero_init_steps
		apg_momentum:         req.apg_momentum
		apg_norm_threshold:   req.apg_norm_threshold
		apg_parallel_weight:  req.apg_parallel_weight
		pag_scale:            req.pag_scale
		nag_scale:            req.nag_scale
		nag_tau:              req.nag_tau
		nag_alpha:            req.nag_alpha
		clip_skip:            req.clip_skip
		enforce_zero_snr:     req.enforce_zero_snr
		edm_precond:          req.edm_precond
		cache_mode:           req.cache_mode
		cache_thresh:         req.cache_thresh
		cache_order:          req.cache_order
		cache_interval:       req.cache_interval
		attn_backend:         req.attn_backend
		use_hadamard:         req.use_hadamard
		quant_mode:           req.quant_mode.trim_space().to_lower()
		variation_seed:       req.variation_seed
		variation_strength:   req.variation_strength
		guidance_clamp:       req.guidance_clamp
		blur_contrast:        req.blur_contrast
		spectral_balance:     req.spectral_balance
		token_merge_ratio:    req.token_merge_ratio
		color_match:          req.color_match.trim_space().to_lower()
		regional_zones:       req.regional_zones.clone()
		reference_guide:      req.reference_guide
		reference_images_b64: req.reference_images_b64.clone()
		attribute_cutoff:     req.attribute_cutoff
		prompt_schedule:      prompt_schedule
		stateless:            true
	}
}

// build_workflow_plan normalizes flat requests, named presets, or explicit
// multi-stage pipelines into a single validated stateless WorkflowPlan.
pub fn build_workflow_plan(req core.ImageGenRequest, arch core.DiffusionArch) !core.WorkflowPlan {
	return validate_and_finalize_workflow(&req, arch, false, false, .txt2img, f32(1.0))
}

// build_edit_workflow_plan normalizes img2img and inpaint edit requests through
// the same canonical workflow validator as build_workflow_plan.
pub fn build_edit_workflow_plan(req &core.ImageEditRequest, arch core.DiffusionArch) !core.WorkflowPlan {
	if req.image_b64.trim_space().len == 0 {
		return error('image edit request requires non-empty image_b64')
	}
	if !core.is_finite_f32(req.strength) || req.strength <= 0.0 || req.strength > 1.0 {
		return error('image edit strength must be finite in (0.0, 1.0], got ${req.strength}')
	}
	if req.mask_feather < 0 {
		return error('mask_feather must be >= 0, got ${req.mask_feather}')
	}
	if req.mask_expand < -64 || req.mask_expand > 64 {
		return error('mask_expand must be in [-64, 64], got ${req.mask_expand}')
	}
	if req.inpaint_full_res_padding < 0 || req.inpaint_full_res_padding > 256 {
		return error('inpaint_full_res_padding must be in [0, 256], got ${req.inpaint_full_res_padding}')
	}
	core.validate_soft_blend_cfg(req.soft_blend)!
	if req.tiled_upscale.enabled {
		if !core.is_finite_f32(req.tiled_upscale.scale) || req.tiled_upscale.scale < 1.0
			|| req.tiled_upscale.scale > 4.0 {
			return error('tiled_upscale.scale must be finite in [1.0, 4.0], got ${req.tiled_upscale.scale}')
		}
		if req.tiled_upscale.tile_size < 64 || req.tiled_upscale.tile_size > 4096 {
			return error('tiled_upscale.tile_size=${req.tiled_upscale.tile_size} out of bounds [64, 4096]')
		}
		if req.tiled_upscale.overlap < 0 || req.tiled_upscale.overlap >= req.tiled_upscale.tile_size {
			return error('tiled_upscale.overlap=${req.tiled_upscale.overlap} must be in [0, ${req.tiled_upscale.tile_size - 1}]')
		}
		if !core.is_finite_f32(req.tiled_upscale.denoise) || req.tiled_upscale.denoise <= 0.0
			|| req.tiled_upscale.denoise > 1.0 {
			return error('tiled_upscale.denoise must be finite in (0.0, 1.0], got ${req.tiled_upscale.denoise}')
		}
	}
	presets := core.builtin_task_mode_presets()
	mut strength_samples := []f64{cap: presets.len}
	mut cfg_samples := []f64{cap: presets.len}
	for tp in presets {
		strength_samples << f64(tp.strength)
		cfg_samples << f64(tp.cfg)
	}
	edit_quantiles := guidance.fit_visual_edit_quantile_bounds(strength_samples, cfg_samples, [
		-0.85,
		-0.5,
		-0.25,
		0.0,
		0.25,
		0.5,
		0.85,
	])!
	// Keep edit_quantiles advisory/informational only; preserve user-supplied strength and cfg_scale
	// verbatim (supports distilled SD1.5/SDXL CFG 1.8..2.5 and subtle strength 0.20..0.30).
	has_mask := req.mask_b64.trim_space().len > 0
	default_kind := if has_mask { core.StageKind.inpaint } else { core.StageKind.img2img }
	plan := validate_and_finalize_workflow(&req.base, arch, true, has_mask, default_kind,
		req.strength)!
	eff_refs := if req.reference_images_b64.len > 0 {
		req.reference_images_b64.clone()
	} else {
		plan.reference_images_b64.clone()
	}
	core.validate_reference_images_b64(eff_refs)!
	return core.WorkflowPlan{
		...plan
		reference_images_b64: eff_refs
		soft_blend:           req.soft_blend
		tiled_upscale:        req.tiled_upscale
		edit_quantiles:       edit_quantiles
	}
}
