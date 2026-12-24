module diffusion

pub const max_workflow_stages = 8
pub const max_workflow_dim = 4096

// WorkflowPlan is the canonical, validated, stateless execution plan produced by
// build_workflow_plan and build_edit_workflow_plan.
pub struct WorkflowPlan {
pub:
	model                string
	arch                 DiffusionArch
	prompt               string
	negative_prompt      string
	seed                 i64
	output_format        OutputFormat
	output_compression   int
	background           BackgroundMode
	response_format      string
	loras                []LoraUnit
	embeddings           []EmbeddingUnit
	t2i_adapters         []AdapterSpec
	ip_adapters          []AdapterSpec
	control_lora         []AdapterSpec
	stages               []WorkflowStage
	preset_name          string
	guidance_mode        GuidanceMode = .cfg
	rescale_phi          f32
	zero_init_steps      int
	apg_momentum         f32
	apg_norm_threshold   f32
	apg_parallel_weight  f32 = 1.0
	pag_scale            f32
	nag_scale            f32 = 1.0
	nag_tau              f32 = 1.0
	nag_alpha            f32 = 1.0
	clip_skip            int
	enforce_zero_snr     bool
	edm_precond          bool
	cache_mode           StepCacheMode = .none
	cache_thresh         f32
	cache_order          int
	cache_interval       int
	attn_backend         AttentionBackend = .fa3_bf16
	use_hadamard         bool
	quant_mode           string
	variation_seed       i64 = -1
	variation_strength   f32
	guidance_clamp       GuidanceClampConfig
	blur_contrast        BlurContrastGuidanceConfig
	spectral_balance     SpectralBalanceConfig
	soft_blend           SoftBlendConfig
	token_merge_ratio    f32
	color_match          string
	regional_zones       []PromptZone
	reference_guide      ReferenceGuideConfig
	reference_images_b64 []string
	attribute_cutoff     AttributeCutoff
	tiled_upscale        TiledUpscaleConfig
	prompt_schedule      []StepPromptEntry
	edit_quantiles       VisualEditQuantileBounds
	stateless            bool = true
}

// validate_rescale_phi enforces finite [0.0, 1.0] bounds on CFG variance rescale phi.
pub fn validate_rescale_phi(phi f32) ! {
	if !is_finite_f32(phi) || phi < 0.0 || phi > 1.0 {
		return error('rescale_phi must be finite in [0.0, 1.0], got ${phi}')
	}
}

// WorkflowPreset defines a named multi-stage generation template.
pub struct WorkflowPreset {
pub:
	name               string
	description        string
	default_stages     []WorkflowStage
	default_background BackgroundMode
}

// TaskModePreset defines canonical edit/restoration defaults for a task mode.
pub struct TaskModePreset {
pub:
	id                string
	label             string
	strength          f32
	cfg               f32
	steps             int
	dilation_px       int
	latent_feather_px int
	paste_feather_px  int
	expand_px         int
	expand_factor     f32
	inpaint_fill      InpaintFillMode
	color_match       string
	full_res          bool
}

fn builtin_task_mode_presets() []TaskModePreset {
	return [
		TaskModePreset{
			id:                'remove'
			label:             'Remove Object'
			strength:          0.95
			cfg:               5.5
			steps:             28
			dilation_px:       8
			latent_feather_px: 12
			paste_feather_px:  6
			expand_px:         64
			expand_factor:     1.35
			inpaint_fill:      .fill_blur
			color_match:       'stats'
			full_res:          true
		},
		TaskModePreset{
			id:                'replace'
			label:             'Replace Region'
			strength:          0.90
			cfg:               6.5
			steps:             30
			dilation_px:       4
			latent_feather_px: 8
			paste_feather_px:  4
			expand_px:         48
			expand_factor:     1.25
			inpaint_fill:      .original
			color_match:       'stats'
			full_res:          true
		},
		TaskModePreset{
			id:                'outpaint'
			label:             'Outpaint Canvas'
			strength:          1.0
			cfg:               6.0
			steps:             30
			dilation_px:       4
			latent_feather_px: 20
			paste_feather_px:  10
			expand_px:         0
			expand_factor:     1.0
			inpaint_fill:      .fill_blur
			color_match:       'mkl'
			full_res:          false
		},
		TaskModePreset{
			id:                'detail_face'
			label:             'Detail Face'
			strength:          0.42
			cfg:               5.5
			steps:             24
			dilation_px:       6
			latent_feather_px: 14
			paste_feather_px:  8
			expand_px:         40
			expand_factor:     1.60
			inpaint_fill:      .original
			color_match:       'mkl'
			full_res:          true
		},
		TaskModePreset{
			id:                'detail_hands'
			label:             'Detail Hands'
			strength:          0.48
			cfg:               6.0
			steps:             26
			dilation_px:       6
			latent_feather_px: 10
			paste_feather_px:  6
			expand_px:         32
			expand_factor:     1.80
			inpaint_fill:      .original
			color_match:       'stats'
			full_res:          true
		},
		TaskModePreset{
			id:                'detail_eyes'
			label:             'Detail Eyes'
			strength:          0.35
			cfg:               5.0
			steps:             20
			dilation_px:       4
			latent_feather_px: 8
			paste_feather_px:  4
			expand_px:         24
			expand_factor:     2.20
			inpaint_fill:      .original
			color_match:       'mkl'
			full_res:          true
		},
		TaskModePreset{
			id:                'scan_to_art'
			label:             'Scan To Art'
			strength:          0.85
			cfg:               7.0
			steps:             32
			dilation_px:       0
			latent_feather_px: 0
			paste_feather_px:  0
			expand_px:         0
			expand_factor:     1.0
			inpaint_fill:      .original
			color_match:       'none'
			full_res:          false
		},
	]
}

pub fn resolve_task_mode_preset(id string) ?TaskModePreset {
	target := id.trim_space().to_lower()
	if target.len == 0 {
		return none
	}
	for p in builtin_task_mode_presets() {
		if p.id == target {
			return p
		}
	}
	return none
}

// arch_spatial_stride returns the required latent-grid pixel divisibility for arch.
pub fn arch_spatial_stride(arch DiffusionArch) int {
	return arch.spatial_stride()
}

// arch_supports_rgba reports whether arch natively outputs an alpha channel.
pub fn arch_supports_rgba(arch DiffusionArch) bool {
	return arch.supports_rgba()
}

// builtin_presets returns the built-in multi-stage workflow templates.
pub fn builtin_presets() []WorkflowPreset {
	return [
		WorkflowPreset{
			name:               'sketch_to_render'
			description:        'Structure-guided draft generation followed by high-resolution detail refinement'
			default_background: .opaque
			default_stages:     [
				WorkflowStage{
					kind:           .txt2img
					width:          1024
					height:         1024
					steps:          8
					cfg_scale:      1.0
					denoise:        1.0
					sampler:        .euler
					scheduler:      .flow_match_turbo
					upscale_factor: 1.0
				},
				WorkflowStage{
					kind:           .hires_refine
					width:          1536
					height:         1536
					steps:          6
					cfg_scale:      1.0
					denoise:        0.45
					sampler:        .dpmpp_2m
					scheduler:      .flow_match_turbo
					upscale_factor: 1.5
				},
			]
		},
		WorkflowPreset{
			name:               'hires_detail'
			description:        'Base txt2img stage followed by latent hires refinement'
			default_background: .opaque
			default_stages:     [
				WorkflowStage{
					kind:           .txt2img
					width:          1024
					height:         1024
					steps:          8
					cfg_scale:      1.0
					denoise:        1.0
					sampler:        .euler
					scheduler:      .flow_match_turbo
					upscale_factor: 1.0
				},
				WorkflowStage{
					kind:           .hires_refine
					width:          2048
					height:         2048
					steps:          6
					cfg_scale:      1.0
					denoise:        0.4
					sampler:        .euler
					scheduler:      .flow_match_turbo
					upscale_factor: 2.0
				},
			]
		},
		WorkflowPreset{
			name:               'transparent_asset'
			description:        'Single-stage RGBA transparent asset generation (requires RGBA-capable architecture)'
			default_background: .transparent
			default_stages:     [
				WorkflowStage{
					kind:           .txt2img
					width:          1024
					height:         1024
					steps:          8
					cfg_scale:      1.0
					denoise:        1.0
					sampler:        .euler
					scheduler:      .flow_match_turbo
					upscale_factor: 1.0
				},
			]
		},
	]
}

fn find_preset(name string) ?WorkflowPreset {
	target := name.trim_space().to_lower()
	for p in builtin_presets() {
		if p.name == target {
			return p
		}
	}
	return none
}

fn validate_lora_unit(u LoraUnit) ! {
	if u.name.trim_space().len == 0 {
		return error('lora name must not be empty')
	}
	if !is_finite_f32(u.weight) || u.weight < -4.0 || u.weight > 4.0 {
		return error('lora ${u.name} weight must be finite in [-4.0, 4.0], got ${u.weight}')
	}
	if !is_finite_f32(u.text_weight) || u.text_weight < -4.0 || u.text_weight > 4.0 {
		return error('lora ${u.name} text_weight must be finite in [-4.0, 4.0], got ${u.text_weight}')
	}
	if !is_finite_f32(u.start_step) || !is_finite_f32(u.end_step) || u.start_step < 0.0
		|| u.end_step > 1.0 || u.start_step > u.end_step {
		return error('lora ${u.name} step window [${u.start_step}, ${u.end_step}] invalid')
	}
	for idx, bw in u.block_weights {
		if !is_finite_f32(bw) || bw < -4.0 || bw > 4.0 {
			return error('lora ${u.name} block_weights[${idx}] must be finite in [-4.0, 4.0], got ${bw}')
		}
	}
}

fn validate_workflow_stage(stage WorkflowStage, arch DiffusionArch, stride int, has_image bool, has_mask bool) ! {
	if stage.width <= 0 || stage.height <= 0 {
		return error('stage dimensions must be positive, got ${stage.width}x${stage.height}')
	}
	if stage.width > max_workflow_dim || stage.height > max_workflow_dim {
		return error('stage dimensions ${stage.width}x${stage.height} exceed max ${max_workflow_dim}')
	}
	if stage.width % stride != 0 || stage.height % stride != 0 {
		return error('stage dimensions ${stage.width}x${stage.height} must be divisible by spatial stride ${stride}')
	}
	if stage.steps < 1 || stage.steps > 200 {
		return error('stage steps must be in [1, 200], got ${stage.steps}')
	}
	if !is_finite_f32(stage.cfg_scale) || stage.cfg_scale < 0.0 || stage.cfg_scale > 30.0 {
		return error('stage cfg_scale must be finite in [0.0, 30.0], got ${stage.cfg_scale}')
	}
	if !is_finite_f32(stage.denoise) || stage.denoise <= 0.0 || stage.denoise > 1.0 {
		return error('stage denoise must be finite in (0.0, 1.0], got ${stage.denoise}')
	}
	if !is_finite_f32(stage.upscale_factor) || stage.upscale_factor < 1.0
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
		validate_controlnet_unit(cn, arch)!
	}
}

fn validate_and_finalize_workflow(req ImageGenRequest, arch DiffusionArch, has_image bool, has_mask bool, default_kind StageKind, default_denoise f32) !WorkflowPlan {
	cleaned_prompt, prompt_loras := extract_prompt_loras(req.prompt)
	merged_loras := merge_lora_units(req.loras, prompt_loras)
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
	validate_guidance_params(&req)!
	validate_cache_and_attn_params(&req)!
	for a in req.t2i_adapters {
		validate_adapter_spec(a, 't2i_adapter')!
	}
	for a in req.ip_adapters {
		validate_adapter_spec(a, 'ip_adapter')!
	}
	for a in req.control_lora {
		validate_adapter_spec(a, 'control_lora')!
	}

	mut background := req.background
	mut preset_name := ''
	mut raw_stages := []WorkflowStage{}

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
			WorkflowStage{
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

	if background == .transparent && !arch_supports_rgba(arch) {
		return error('transparent background is not supported on architecture ${arch}')
	}
	if raw_stages.len == 0 || raw_stages.len > max_workflow_stages {
		return error('workflow stage count must be in [1, ${max_workflow_stages}], got ${raw_stages.len}')
	}

	stride := arch_spatial_stride(arch)
	mut final_stages := []WorkflowStage{cap: raw_stages.len}
	for s in raw_stages {
		stage_loras := if s.loras.len > 0 {
			merge_lora_units(s.loras, merged_loras)
		} else {
			merged_loras.clone()
		}
		raw_stage_cns := if s.controlnets.len > 0 {
			s.controlnets.clone()
		} else {
			req.controlnets.clone()
		}
		mut stage_cns := []ControlNetUnit{cap: raw_stage_cns.len}
		for cn in raw_stage_cns {
			if cn.enabled {
				stage_cns << cn
			}
		}
		normalized := WorkflowStage{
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
		validate_workflow_stage(normalized, arch, stride, stage_has_img, stage_has_mask)!
		final_stages << normalized
	}

	mut effective_prompt := cleaned_prompt
	if effective_prompt.contains('{') && effective_prompt.contains('|')
		&& effective_prompt.contains('}') {
		combos := expand_prompt_choices(effective_prompt, req.seed, 256)!
		if combos.len > 0 {
			effective_prompt = combos[0]
		}
	}
	prompt_schedule := if effective_prompt.contains('[') && effective_prompt.contains(']') {
		compile_prompt_schedule_entries(effective_prompt, final_stages[0].steps)!
	} else {
		[]StepPromptEntry{}
	}
	if prompt_schedule.len > 0 && (effective_prompt.contains(':') || effective_prompt.contains('|')) {
		effective_prompt = prompt_schedule[0].prompt
	}

	return WorkflowPlan{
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

// with_rescale_phi validates and returns a copy of plan with CFG variance rescaling set.
pub fn (p WorkflowPlan) with_rescale_phi(phi f32) !WorkflowPlan {
	validate_rescale_phi(phi)!
	return WorkflowPlan{
		model:                p.model
		arch:                 p.arch
		prompt:               p.prompt
		negative_prompt:      p.negative_prompt
		seed:                 p.seed
		output_format:        p.output_format
		output_compression:   p.output_compression
		background:           p.background
		response_format:      p.response_format
		loras:                p.loras
		embeddings:           p.embeddings
		t2i_adapters:         p.t2i_adapters
		ip_adapters:          p.ip_adapters
		control_lora:         p.control_lora
		stages:               p.stages
		preset_name:          p.preset_name
		guidance_mode:        p.guidance_mode
		rescale_phi:          phi
		zero_init_steps:      p.zero_init_steps
		apg_momentum:         p.apg_momentum
		apg_norm_threshold:   p.apg_norm_threshold
		apg_parallel_weight:  p.apg_parallel_weight
		pag_scale:            p.pag_scale
		nag_scale:            p.nag_scale
		nag_tau:              p.nag_tau
		nag_alpha:            p.nag_alpha
		clip_skip:            p.clip_skip
		enforce_zero_snr:     p.enforce_zero_snr
		edm_precond:          p.edm_precond
		cache_mode:           p.cache_mode
		cache_thresh:         p.cache_thresh
		cache_order:          p.cache_order
		cache_interval:       p.cache_interval
		attn_backend:         p.attn_backend
		use_hadamard:         p.use_hadamard
		quant_mode:           p.quant_mode
		variation_seed:       p.variation_seed
		variation_strength:   p.variation_strength
		guidance_clamp:       p.guidance_clamp
		blur_contrast:        p.blur_contrast
		spectral_balance:     p.spectral_balance
		soft_blend:           p.soft_blend
		token_merge_ratio:    p.token_merge_ratio
		color_match:          p.color_match
		regional_zones:       p.regional_zones.clone()
		reference_guide:      p.reference_guide
		reference_images_b64: p.reference_images_b64.clone()
		attribute_cutoff:     p.attribute_cutoff
		tiled_upscale:        p.tiled_upscale
		prompt_schedule:      p.prompt_schedule.clone()
		edit_quantiles:       p.edit_quantiles
		stateless:            p.stateless
	}
}

// build_workflow_plan normalizes flat requests, named presets, or explicit
// multi-stage pipelines into a single validated stateless WorkflowPlan.
pub fn build_workflow_plan(req ImageGenRequest, arch DiffusionArch) !WorkflowPlan {
	return validate_and_finalize_workflow(req, arch, false, false, .txt2img, f32(1.0))
}

// build_edit_workflow_plan normalizes img2img and inpaint edit requests through
// the same canonical workflow validator as build_workflow_plan.
pub fn build_edit_workflow_plan(req ImageEditRequest, arch DiffusionArch) !WorkflowPlan {
	if req.image_b64.trim_space().len == 0 {
		return error('image edit request requires non-empty image_b64')
	}
	if !is_finite_f32(req.strength) || req.strength <= 0.0 || req.strength > 1.0 {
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
	validate_soft_blend_cfg(req.soft_blend)!
	if req.tiled_upscale.enabled {
		if !is_finite_f32(req.tiled_upscale.scale) || req.tiled_upscale.scale < 1.0
			|| req.tiled_upscale.scale > 4.0 {
			return error('tiled_upscale.scale must be finite in [1.0, 4.0], got ${req.tiled_upscale.scale}')
		}
		if req.tiled_upscale.tile_size < 64 || req.tiled_upscale.tile_size > 4096 {
			return error('tiled_upscale.tile_size=${req.tiled_upscale.tile_size} out of bounds [64, 4096]')
		}
		if req.tiled_upscale.overlap < 0 || req.tiled_upscale.overlap >= req.tiled_upscale.tile_size {
			return error('tiled_upscale.overlap=${req.tiled_upscale.overlap} must be in [0, ${req.tiled_upscale.tile_size - 1}]')
		}
		if !is_finite_f32(req.tiled_upscale.denoise) || req.tiled_upscale.denoise <= 0.0
			|| req.tiled_upscale.denoise > 1.0 {
			return error('tiled_upscale.denoise must be finite in (0.0, 1.0], got ${req.tiled_upscale.denoise}')
		}
	}
	presets := builtin_task_mode_presets()
	mut strength_samples := []f64{cap: presets.len}
	mut cfg_samples := []f64{cap: presets.len}
	for tp in presets {
		strength_samples << f64(tp.strength)
		cfg_samples << f64(tp.cfg)
	}
	edit_quantiles := fit_visual_edit_quantile_bounds(strength_samples, cfg_samples, [
		-0.85,
		-0.5,
		-0.25,
		0.0,
		0.25,
		0.5,
		0.85,
	])!
	clamped_strength := clamp_f32_range(req.strength, edit_quantiles.strength_min,
		edit_quantiles.strength_max)
	has_mask := req.mask_b64.trim_space().len > 0
	default_kind := if has_mask { StageKind.inpaint } else { StageKind.img2img }
	plan := validate_and_finalize_workflow(req.base, arch, true, has_mask, default_kind,
		clamped_strength)!
	mut clamped_stages := []WorkflowStage{cap: plan.stages.len}
	for s in plan.stages {
		eff_denoise := clamp_f32_range(s.denoise, edit_quantiles.strength_min,
			edit_quantiles.strength_max)
		// Preserve cfg_scale == 1.0 (distilled / CFG-disabled mode); clamp active or zero CFG to empirical [2%..98%] quantiles.
		eff_cfg := if s.cfg_scale != 1.0 {
			clamp_f32_range(s.cfg_scale, edit_quantiles.cfg_min, edit_quantiles.cfg_max)
		} else {
			s.cfg_scale
		}
		clamped_stages << WorkflowStage{
			...s
			denoise:   eff_denoise
			cfg_scale: eff_cfg
		}
	}
	eff_refs := if req.reference_images_b64.len > 0 {
		req.reference_images_b64.clone()
	} else {
		plan.reference_images_b64.clone()
	}
	validate_reference_images_b64(eff_refs)!
	return WorkflowPlan{
		...plan
		stages:               clamped_stages
		reference_images_b64: eff_refs
		soft_blend:           req.soft_blend
		tiled_upscale:        req.tiled_upscale
		edit_quantiles:       edit_quantiles
	}
}

// WorkflowFilterKind selects a classical deterministic image filter for workflow post/pre-processing.
pub enum WorkflowFilterKind {
	erode
	dilate
	open
	close
	median
	kuwahara
	lindeberg_gaussian
	box_blur_3pass
}

// apply_workflow_image_filter_u8 runs a deterministic classical image filter over an 8-bit image
// (van Herk morphology, Huang sliding-histogram median, integral-image Kuwahara, Lindeberg
// exact discrete Gaussian, or 3-pass box blur).
pub fn apply_workflow_image_filter_u8(pixels []u8, width int, height int, channels int, kind WorkflowFilterKind, radius int, sigma f64) ![]u8 {
	validate_u8_image_dims(pixels, width, height, channels)!
	match kind {
		.erode {
			return morph_erode_u8(pixels, width, height, channels, radius)
		}
		.dilate {
			return morph_dilate_u8(pixels, width, height, channels, radius)
		}
		.open {
			return morph_open_u8(pixels, width, height, channels, radius)
		}
		.close {
			return morph_close_u8(pixels, width, height, channels, radius)
		}
		.median {
			return huang_median_filter_u8(pixels, width, height, channels, radius)
		}
		.kuwahara {
			return kuwahara_filter_u8(pixels, width, height, channels, radius)
		}
		.lindeberg_gaussian, .box_blur_3pass {
			mut fbuf := []f32{len: pixels.len}
			for i, b in pixels {
				fbuf[i] = f32(b) / 255.0
			}
			blurred := if kind == .lindeberg_gaussian {
				lindeberg_gaussian_blur_f32(fbuf, width, height, channels, sigma)!
			} else {
				box_blur_3pass_f32(fbuf, width, height, channels, sigma)!
			}
			mut out := []u8{len: blurred.len}
			for i, v in blurred {
				scaled := int(v * 255.0 + 0.5)
				out[i] = u8(clamp_i(scaled, 0, 255))
			}
			return out
		}
	}
}

// build_workflow_preview_png downscales an RGBA8 workflow output using premultiplied-alpha
// exact integer area downscaling (when exceeding max_side) and encodes it via the L1-streaming
// 2-row PNG encoder.
pub fn build_workflow_preview_png(rgba []u8, src_w int, src_h int, max_side int) ![]u8 {
	validate_u8_image_dims(rgba, src_w, src_h, 4)!
	if max_side <= 0 {
		return error('max_side must be > 0, got ${max_side}')
	}
	mut dst_w := src_w
	mut dst_h := src_h
	if src_w > max_side || src_h > max_side {
		if src_w >= src_h {
			dst_w = max_side
			dst_h = clamp_i((src_h * max_side + src_w / 2) / src_w, 1, max_side)
		} else {
			dst_h = max_side
			dst_w = clamp_i((src_w * max_side + src_h / 2) / src_h, 1, max_side)
		}
	}
	scaled := if dst_w != src_w || dst_h != src_h {
		downscale_area_premul_rgba(rgba, src_w, src_h, dst_w, dst_h)!
	} else {
		rgba
	}
	return encode_png_streaming_2row(scaled, dst_w, dst_h, 4)
}

// prepare_workflow_geodesic_mask applies optional van Herk morphological expansion/contraction
// followed by gradient-weighted geodesic edge-aware feathering for workflow inpainting masks.
pub fn prepare_workflow_geodesic_mask(mask []f32, guide_rgb []u8, width int, height int, expand_px int, feather_px f32, edge_weight f32) ![]f32 {
	if width <= 0 || height <= 0 {
		return error('mask dimensions must be positive, got ${width}x${height}')
	}
	n := width * height
	if mask.len != n {
		return error('mask length mismatch: got ${mask.len}, expected ${n}')
	}
	mut cur_mask := mask.clone()
	if expand_px != 0 {
		mut mask_u8 := []u8{len: n}
		for i in 0 .. n {
			v := int(cur_mask[i] * 255.0 + 0.5)
			mask_u8[i] = u8(clamp_i(v, 0, 255))
		}
		morphed := if expand_px > 0 {
			morph_dilate_u8(mask_u8, width, height, 1, expand_px)!
		} else {
			morph_erode_u8(mask_u8, width, height, 1, -expand_px)!
		}
		for i in 0 .. n {
			cur_mask[i] = f32(morphed[i]) / 255.0
		}
	}
	return geodesic_feather_mask(cur_mask, guide_rgb, width, height, feather_px, edge_weight)
}

// resolve_workflow_zone_layout solves multi-layer 2D layout constraints for regional
// workflow composition via damped Levenberg-Marquardt with DOF & conflict reporting.
pub fn resolve_workflow_zone_layout(boxes []LayoutBox, constraints []LayoutConstraint, canvas_w f64, canvas_h f64) !LayoutSolveResult {
	return solve_layout_lm(boxes, constraints, canvas_w, canvas_h, 64)
}
