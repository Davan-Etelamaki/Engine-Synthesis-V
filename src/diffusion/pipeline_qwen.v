module diffusion

import media
import math

// QwenPipelineStats reports execution telemetry for the most recent generation.
pub struct QwenPipelineStats {
pub:
	steps_executed          int
	prefix_cache_hits       int
	prefix_cache_misses     int
	residency_mode          media.ResidencyMode
	lora_swaps              int
	controlnet_active_steps int
	stages_executed         int
}

// QwenImagePipeline orchestrates end-to-end Qwen-Image 2.1 / 2.1-Turbo and
// Qwen-Image v1 generation across txt2img, img2img, inpaint, and hires_refine.
pub struct QwenImagePipeline {
pub:
	arch                DiffusionArch
	enforce_prod_bounds bool = true
pub mut:
	text_encoder     QwenTextEncoder
	dit              Qwen21Dit
	vae              Qwen21Vae
	residency        media.VramResidencyManager
	embeddings       EmbeddingRegistry
	lora_library     map[string]map[string][]RuntimeLoraLayer
	control_adapters map[string]ControlAdapter
	rescale_phi      f32
	last_stats       QwenPipelineStats
}

// new_qwen_image_pipeline validates cross-component dimension parity (default-DENY)
// and constructs a stateless Qwen-Image pipeline instance.
pub fn new_qwen_image_pipeline(arch DiffusionArch, text_encoder QwenTextEncoder, dit Qwen21Dit, vae Qwen21Vae, residency media.VramResidencyManager, enforce_prod_bounds bool) !QwenImagePipeline {
	if arch != .qwen_image_21 && arch != .qwen_image_v1 {
		return error('QwenImagePipeline only supports qwen_image_21 or qwen_image_v1, got ${arch.str()}')
	}
	if dit.arch() != arch {
		return error('pipeline arch (${arch.str()}) mismatches DiT arch (${dit.arch().str()})')
	}
	if text_encoder.hidden_size() != dit.cfg.context_in_dim {
		return error('text encoder hidden_size (${text_encoder.hidden_size()}) != DiT context_in_dim (${dit.cfg.context_in_dim})')
	}
	if vae.cfg.z_dim != dit.cfg.in_channels {
		return error('VAE z_dim (${vae.cfg.z_dim}) != DiT in_channels (${dit.cfg.in_channels})')
	}
	return QwenImagePipeline{
		arch:                arch
		enforce_prod_bounds: enforce_prod_bounds
		text_encoder:        text_encoder
		dit:                 dit
		vae:                 vae
		residency:           residency
		embeddings:          new_embedding_registry()
		lora_library:        map[string]map[string][]RuntimeLoraLayer{}
		control_adapters:    map[string]ControlAdapter{}
	}
}

// register_lora adds a named multi-layer runtime LoRA adapter to the pipeline library.
pub fn (mut p QwenImagePipeline) register_lora(name string, layers map[string][]RuntimeLoraLayer) ! {
	clean := name.trim_space()
	if clean.len == 0 {
		return error('lora name must not be empty')
	}
	if layers.len == 0 {
		return error('lora ${clean} contains zero layer entries')
	}
	p.lora_library[clean] = layers.clone()
}

// register_control_adapter attaches a ControlAdapter implementation keyed by adapter.name().
pub fn (mut p QwenImagePipeline) register_control_adapter(adapter ControlAdapter) ! {
	n := adapter.name().trim_space()
	if n.len == 0 {
		return error('control adapter name must not be empty')
	}
	p.control_adapters[n] = adapter
}

// set_embedding_registry replaces the read-only Textual Inversion registry snapshot.
pub fn (mut p QwenImagePipeline) set_embedding_registry(reg EmbeddingRegistry) {
	p.embeddings = reg
}

// select_residency_mode chooses resident vs staged component placement via residency manager.
pub fn (mut p QwenImagePipeline) select_residency_mode(required_bytes u64) media.ResidencyMode {
	return p.residency.select_mode(required_bytes)
}

fn (p &QwenImagePipeline) validate_stage_dims(width int, height int, background BackgroundMode) ! {
	sf := p.vae.spatial_factor()
	ps := p.dit.cfg.patch_size
	stride := sf * ps
	if width <= 0 || height <= 0 || width % stride != 0 || height % stride != 0 {
		return error('dimensions ${width}x${height} must be positive and divisible by ${stride}')
	}
	if p.enforce_prod_bounds {
		if width < 64 || width > 4096 || height < 64 || height > 4096 {
			return error('dimensions ${width}x${height} out of production bounds [64, 4096]')
		}
	}
	if background == .transparent && !p.arch.supports_rgba() {
		return error('transparent background is not supported for ${p.arch.str()}')
	}
}

fn resolve_lora_stack_for_step(p &QwenImagePipeline, active []LoraUnit) !map[string][]RuntimeLoraLayer {
	mut combined := map[string][]RuntimeLoraLayer{}
	for u in active {
		entry := (p.lora_library[u.name] or {
			return error('requested LoRA not registered in pipeline: ${u.name}')
		}).clone()
		for key, stack in entry {
			mut existing := combined[key] or { []RuntimeLoraLayer{} }
			for layer in stack {
				eff_scale := layer.scale * u.weight
				if !is_finite_f32(eff_scale) {
					return error('non-finite effective LoRA scale for ${u.name}.${key}')
				}
				existing << RuntimeLoraLayer{
					a_weights: layer.a_weights
					b_weights: layer.b_weights
					rank:      layer.rank
					in_dim:    layer.in_dim
					out_dim:   layer.out_dim
					scale:     eff_scale
				}
			}
			combined[key] = existing
		}
	}
	return combined
}

fn active_lora_signature(active []LoraUnit) string {
	if active.len == 0 {
		return ''
	}
	mut parts := []string{cap: active.len}
	for u in active {
		parts << '${u.name}:${u.weight}'
	}
	return parts.join('|')
}

fn build_fallback_control_residual(ctrl_rgb []u8, cw int, ch int, tok_len int, hidden_dim int) []f32 {
	mut out := []f32{len: tok_len * hidden_dim}
	if cw <= 0 || ch <= 0 || ctrl_rgb.len < cw * ch * 3 {
		return out
	}
	for t := 0; t < tok_len; t++ {
		px_idx := (t * cw * ch) / (if tok_len > 0 { tok_len } else { 1 })
		base := (px_idx % (cw * ch)) * 3
		r := f32(ctrl_rgb[base]) / f32(255.0) - f32(0.5)
		g := f32(ctrl_rgb[base + 1]) / f32(255.0) - f32(0.5)
		b := f32(ctrl_rgb[base + 2]) / f32(255.0) - f32(0.5)
		off := t * hidden_dim
		for j := 0; j < hidden_dim; j++ {
			out[off + j] = match j % 3 {
				0 { r }
				1 { g }
				else { b }
			}
		}
	}
	return out
}

fn decode_controlnet_inputs(units []ControlNetUnit, arch DiffusionArch) !([][]u8, []int, []int) {
	mut rgbs := [][]u8{cap: units.len}
	mut ws := []int{cap: units.len}
	mut hs := []int{cap: units.len}
	for u in units {
		validate_controlnet_unit(u, arch)!
		if !u.enabled || u.weight == 0.0 {
			rgbs << []u8{}
			ws << 0
			hs << 0
			continue
		}
		_, raw := decode_base64_image(u.image_b64)!
		dec := decode_image(raw)!
		mut rgb := []u8{len: dec.width * dec.height * 3}
		for i := 0; i < dec.width * dec.height; i++ {
			rgb[i * 3] = dec.pixels[i * dec.channels]
			rgb[i * 3 + 1] = dec.pixels[i * dec.channels + 1]
			rgb[i * 3 + 2] = dec.pixels[i * dec.channels + 2]
		}
		low_t, high_t := effective_canny_thresholds(u)
		params := PreprocParams{
			invert:        u.invert
			dilate_radius: u.dilate_radius
			threshold:     u.threshold
			low_thresh:    low_t
			high_thresh:   high_t
			gain:          1.0
			blur_radius:   u.blur_radius
		}
		proc := preprocess_rgb_cpu(u.preprocessor, rgb, dec.height, dec.width, params)!
		rgbs << proc
		ws << dec.width
		hs << dec.height
	}
	return rgbs, ws, hs
}

fn bilinear_resize_nchw(src []f32, c int, sh int, sw int, dh int, dw int) []f32 {
	if sh == dh && sw == dw {
		return src.clone()
	}
	mut dst := []f32{len: c * dh * dw}
	for ch := 0; ch < c; ch++ {
		s_off := ch * sh * sw
		d_off := ch * dh * dw
		for dy := 0; dy < dh; dy++ {
			sy := (f64(dy) + 0.5) * f64(sh) / f64(dh) - 0.5
			y0 := int(math.floor(sy))
			y1 := y0 + 1
			fy := f32(sy - f64(y0))
			cy0 := if y0 < 0 {
				0
			} else if y0 >= sh {
				sh - 1
			} else {
				y0
			}
			cy1 := if y1 < 0 {
				0
			} else if y1 >= sh {
				sh - 1
			} else {
				y1
			}
			for dx := 0; dx < dw; dx++ {
				sx := (f64(dx) + 0.5) * f64(sw) / f64(dw) - 0.5
				x0 := int(math.floor(sx))
				x1 := x0 + 1
				fx := f32(sx - f64(x0))
				cx0 := if x0 < 0 {
					0
				} else if x0 >= sw {
					sw - 1
				} else {
					x0
				}
				cx1 := if x1 < 0 {
					0
				} else if x1 >= sw {
					sw - 1
				} else {
					x1
				}
				v00 := src[s_off + cy0 * sw + cx0]
				v01 := src[s_off + cy0 * sw + cx1]
				v10 := src[s_off + cy1 * sw + cx0]
				v11 := src[s_off + cy1 * sw + cx1]
				top := v00 + fx * (v01 - v00)
				bot := v10 + fx * (v11 - v10)
				dst[d_off + dy * dw + dx] = top + fy * (bot - top)
			}
		}
	}
	return dst
}

fn (mut p QwenImagePipeline) run_denoise_stage(stage WorkflowStage, cond []f32, cond_len int, uncond []f32, uncond_len int, init_latent []f32, seed u64, stats_in QwenPipelineStats) !([]f32, QwenPipelineStats) {
	sf := p.vae.spatial_factor()
	lw := stage.width / sf
	lh := stage.height / sf
	tok_len := (lw / p.dit.cfg.patch_size) * (lh / p.dit.cfg.patch_size)
	lat_len := p.vae.cfg.z_dim * lw * lh
	mut sigmas := build_sigmas(stage.scheduler, stage.steps, tok_len)!
	mut start_idx := 0
	if stage.denoise < 1.0 && stage.steps > 1 {
		run_steps := int(math.max(1.0, math.round(f64(stage.steps) * f64(stage.denoise))))
		start_idx = stage.steps - run_steps
	}
	noise := philox_randn_f32(seed, lat_len)
	mut lat := []f32{len: lat_len}
	if init_latent.len == lat_len {
		sigma_start := f32(sigmas[start_idx])
		one_minus := f32(1.0) - sigma_start
		for i := 0; i < lat_len; i++ {
			lat[i] = one_minus * init_latent[i] + sigma_start * noise[i]
		}
	} else {
		lat = noise.clone()
	}

	cn_rgbs, cn_ws, cn_hs := decode_controlnet_inputs(stage.controlnets, p.arch)!
	mut hits := stats_in.prefix_cache_hits
	mut misses := stats_in.prefix_cache_misses
	mut steps_done := stats_in.steps_executed
	mut lora_swaps := stats_in.lora_swaps
	mut cn_steps := stats_in.controlnet_active_steps

	mut prev_lora_sig := ''
	mut prev_denoised := []f64{}
	mut sigma_prev := 0.0
	use_cfg := math.abs(f64(stage.cfg_scale) - 1.0) > 1e-6 && uncond.len == uncond_len * p.dit.cfg.context_in_dim

	defer {
		if prev_lora_sig.len > 0 {
			p.dit.clear_active_loras()
		}
	}

	for s_idx := start_idx; s_idx < stage.steps; s_idx++ {
		sigma := sigmas[s_idx]
		sigma_next := sigmas[s_idx + 1]
		step_frac := f32(s_idx) / f32(if stage.steps > 1 { stage.steps - 1 } else { 1 })

		active_l := active_loras_for_step(stage.loras, step_frac)
		sig := active_lora_signature(active_l)
		if sig != prev_lora_sig {
			if active_l.len == 0 {
				p.dit.clear_active_loras()
			} else {
				stack_map := resolve_lora_stack_for_step(p, active_l)!
				p.dit.set_active_loras(stack_map)
			}
			prev_lora_sig = sig
			lora_swaps++
		}

		// Build per-block ControlNet residuals & effective weights (w==0 skips completely).
		mut controls := [][]f32{}
		mut ctrl_weights := []f32{}
		mut any_cn_active := false
		if stage.controlnets.len > 0 {
			controls = [][]f32{len: p.dit.cfg.num_layers}
			ctrl_weights = []f32{len: p.dit.cfg.num_layers}
			for ci, u in stage.controlnets {
				eff := controlnet_effective_weight(u, step_frac, 0, p.dit.cfg.num_layers)
				if eff <= 0.0 || cn_rgbs[ci].len == 0 {
					continue
				}
				any_cn_active = true
				target_blk := ci % p.dit.cfg.num_layers
				res := if adapter := p.control_adapters[u.model] {
					adapter.forward(cn_rgbs[ci], cn_ws[ci], cn_hs[ci], lat, f32(sigma), eff, u.control_mode)!
				} else {
					build_fallback_control_residual(cn_rgbs[ci], cn_ws[ci], cn_hs[ci], tok_len, p.dit.cfg.hidden_size)
				}
				if controls[target_blk].len == 0 {
					controls[target_blk] = res
					ctrl_weights[target_blk] = eff
				} else {
					mut acc := controls[target_blk].clone()
					for ri := 0; ri < acc.len && ri < res.len; ri++ {
						acc[ri] += (eff / (if ctrl_weights[target_blk] > 0 {
							ctrl_weights[target_blk]
						} else {
							f32(1.0)
						})) * res[ri]
					}
					controls[target_blk] = acc
				}
			}
		}
		if any_cn_active {
			cn_steps++
		}

		vel_cond, hit_c := p.dit.predict_with_prefix_cache(lat, f32(sigma), cond, cond_len, lw, lh, controls, ctrl_weights)!
		if hit_c {
			hits++
		} else {
			misses++
		}
		mut vel_f64 := []f64{len: lat_len}
		if use_cfg {
			vel_uncond, _ := p.dit.predict_with_prefix_cache(lat, f32(sigma), uncond, uncond_len, lw, lh, controls, ctrl_weights)!
			mut vc64 := []f64{len: lat_len}
			mut vu64 := []f64{len: lat_len}
			for i := 0; i < lat_len; i++ {
				vc64[i] = f64(vel_cond[i])
				vu64[i] = f64(vel_uncond[i])
			}
			vel_f64 = cfg_combine_f64(vu64, vc64, f64(stage.cfg_scale), f64(p.rescale_phi))!
		} else {
			for i := 0; i < lat_len; i++ {
				vel_f64[i] = f64(vel_cond[i])
			}
		}

		mut x64 := []f64{len: lat_len}
		mut denoised := []f64{len: lat_len}
		for i := 0; i < lat_len; i++ {
			x64[i] = f64(lat[i])
			denoised[i] = x64[i] - sigma * vel_f64[i]
		}
		mut x_next := []f64{}
		match stage.sampler {
			.euler {
				x_next = flow_euler_step_f64(x64, vel_f64, sigma, sigma_next)!
			}
			.euler_a {
				noise_a := philox_randn_f32(seed ^ (u64(s_idx + 1) * u64(0x9E3779B97F4A7C15)), lat_len)
				mut n64 := []f64{len: lat_len}
				for i := 0; i < lat_len; i++ {
					n64[i] = f64(noise_a[i])
				}
				x_next = euler_a_step_f64(x64, vel_f64, sigma, sigma_next, n64, 1.0)!
			}
			.heun {
				x_est := flow_euler_step_f64(x64, vel_f64, sigma, sigma_next)!
				if sigma_next <= 0.0 {
					x_next = x_est.clone()
				} else {
					mut est32 := []f32{len: lat_len}
					for i := 0; i < lat_len; i++ {
						est32[i] = f32(x_est[i])
					}
					v2_cond, hit2 := p.dit.predict_with_prefix_cache(est32, f32(sigma_next), cond, cond_len, lw, lh, controls, ctrl_weights)!
					if hit2 {
						hits++
					} else {
						misses++
					}
					mut v2_64 := []f64{len: lat_len}
					if use_cfg {
						v2_uncond, hit2u := p.dit.predict_with_prefix_cache(est32, f32(sigma_next), uncond, uncond_len, lw, lh, controls, ctrl_weights)!
						if hit2u {
							hits++
						} else {
							misses++
						}
						mut vc2_64 := []f64{len: lat_len}
						mut vu2_64 := []f64{len: lat_len}
						for i := 0; i < lat_len; i++ {
							vc2_64[i] = f64(v2_cond[i])
							vu2_64[i] = f64(v2_uncond[i])
						}
						v2_64 = cfg_combine_f64(vu2_64, vc2_64, f64(stage.cfg_scale), f64(p.rescale_phi))!
					} else {
						for i := 0; i < lat_len; i++ {
							v2_64[i] = f64(v2_cond[i])
						}
					}
					x_next = heun_step_f64(x64, vel_f64, v2_64, sigma, sigma_next)!
				}
			}
			.dpmpp_2m {
				x_next = dpmpp_2m_step_f64(x64, denoised, prev_denoised, sigma, sigma_next, sigma_prev)!
			}
			.dpmpp_2m_sde {
				noise_s := philox_randn_f32(seed ^ (u64(s_idx + 1) * u64(0xBF58476D1CE4E5B9)), lat_len)
				mut n64 := []f64{len: lat_len}
				for i := 0; i < lat_len; i++ {
					n64[i] = f64(noise_s[i])
				}
				x_next = dpmpp_2m_sde_step_f64(x64, denoised, prev_denoised, sigma, sigma_next,
					sigma_prev, n64, 1.0, 'midpoint')!
			}
			.unipc {
				x_next = unipc_step_f64(x64, denoised, prev_denoised, sigma, sigma_next, sigma_prev)!
			}
			.ddim {
				// Canonical deterministic Rectified Flow DDIM step (eta=0):
				// x_t = (1-sigma)*x_0 + sigma*eps, v = eps - x_0
				// => x_0_hat = x_t - sigma*v, eps_hat = x_t + (1-sigma)*v.
				// Scale by s = sqrt((1-sigma)^2 + sigma^2) to map into VP coords for ddim_step_f64.
				if sigma <= 1e-6 || sigma >= 1.0 - 1e-6 || sigma_next <= 0.0 {
					x_next = flow_euler_step_f64(x64, vel_f64, sigma, sigma_next)!
				} else {
					om := 1.0 - sigma
					scale_t_sq := om * om + sigma * sigma
					scale_t := math.sqrt(scale_t_sq)
					om_n := 1.0 - sigma_next
					scale_n_sq := om_n * om_n + sigma_next * sigma_next
					scale_n := math.sqrt(scale_n_sq)
					ab_t := (om * om) / scale_t_sq
					ab_prev := math.max(ab_t, math.min(1.0, (om_n * om_n) / scale_n_sq))
					mut z_t := []f64{len: lat_len}
					mut eps_hat := []f64{len: lat_len}
					for i := 0; i < lat_len; i++ {
						z_t[i] = x64[i] / scale_t
						eps_hat[i] = x64[i] + om * vel_f64[i]
					}
					z_next := ddim_step_f64(z_t, eps_hat, ab_t, ab_prev, 0.0, []f64{})!
					mut out64 := []f64{len: lat_len}
					for i := 0; i < lat_len; i++ {
						out64[i] = z_next[i] * scale_n
					}
					x_next = out64.clone()
				}
			}
		}
		for i := 0; i < lat_len; i++ {
			lat[i] = f32(x_next[i])
		}
		prev_denoised = denoised.clone()
		sigma_prev = sigma
		steps_done++
	}
	assert_all_finite_f32(lat, 'pipeline.final_latent')!
	return lat, QwenPipelineStats{
		steps_executed:          steps_done
		prefix_cache_hits:       hits
		prefix_cache_misses:     misses
		residency_mode:          stats_in.residency_mode
		lora_swaps:              lora_swaps
		controlnet_active_steps: cn_steps
		stages_executed:         stats_in.stages_executed + 1
	}
}

fn (mut p QwenImagePipeline) resolve_effective_seed(seed i64, idx int) u64 {
	base := if seed < 0 { u64(0x51A7C3D9E2468BDF) } else { u64(seed) }
	return base + u64(idx)
}

fn (mut p QwenImagePipeline) normalize_stages(req ImageGenRequest, default_kind StageKind, default_denoise f32) !([]WorkflowStage, string, []LoraUnit) {
	cleaned_prompt, prompt_loras := extract_prompt_loras(req.prompt)
	merged_loras := merge_lora_units(req.loras, prompt_loras)
	mut stages := []WorkflowStage{}
	if req.stages.len > 0 {
		for s in req.stages {
			sw := if s.width > 0 { s.width } else { req.width }
			sh := if s.height > 0 { s.height } else { req.height }
			p.validate_stage_dims(sw, sh, req.background)!
			stages << WorkflowStage{
				kind:           s.kind
				width:          sw
				height:         sh
				steps:          if s.steps > 0 { s.steps } else { req.steps }
				cfg_scale:      if s.cfg_scale > 0.0 { s.cfg_scale } else { req.cfg_scale }
				denoise:        if s.denoise > 0.0 { s.denoise } else { default_denoise }
				sampler:        s.sampler
				scheduler:      s.scheduler
				upscale_factor: if s.upscale_factor > 0.0 { s.upscale_factor } else { f32(1.0) }
				loras:          if s.loras.len > 0 {
					merge_lora_units(s.loras, merged_loras)
				} else {
					merged_loras.clone()
				}
				controlnets:    if s.controlnets.len > 0 {
					s.controlnets.clone()
				} else {
					req.controlnets.clone()
				}
			}
		}
	} else {
		p.validate_stage_dims(req.width, req.height, req.background)!
		stages << WorkflowStage{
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
		}
	}
	return stages, cleaned_prompt, merged_loras
}

// generate executes stateless txt2img (and optional multi-stage hires_refine)
// and returns in-memory encoded images with zero disk writes.
pub fn (mut p QwenImagePipeline) generate(req ImageGenRequest) ![]EncodedImage {
	if req.n < 1 || req.n > 16 {
		return error('request n=${req.n} out of bounds [1, 16]')
	}
	if p.enforce_prod_bounds {
		_ = build_workflow_plan(req, p.arch)!
	}
	stages, cleaned_prompt, _ := p.normalize_stages(req, .txt2img, f32(1.0))!
	cond, uncond, cond_len := if req.embeddings.len == 0
		&& (has_prompt_emphasis(cleaned_prompt) || has_prompt_emphasis(req.negative_prompt)) {
		p.text_encoder.encode_weighted_prompt(cleaned_prompt, req.negative_prompt, req.embeddings,
			true)!
	} else {
		p.text_encoder.encode_prompt_with_registry(cleaned_prompt, req.negative_prompt,
			&p.embeddings, req.embeddings)!
	}
	uncond_len := uncond.len / p.text_encoder.hidden_size()
	mode := p.select_residency_mode(u64(0))
	out_channels := if req.background == .transparent && p.arch.supports_rgba() { 4 } else { 3 }

	mut images := []EncodedImage{cap: req.n}
	mut last_stats := QwenPipelineStats{
		residency_mode: mode
	}
	for i := 0; i < req.n; i++ {
		seed := p.resolve_effective_seed(req.seed, i)
		p.dit.invalidate_prefix_cache()
		mut lat := []f32{}
		mut prev_w := 0
		mut prev_h := 0
		mut stats := QwenPipelineStats{
			residency_mode: mode
		}
		for s in stages {
			sf := p.vae.spatial_factor()
			if s.kind == .hires_refine && lat.len > 0 {
				lat = bilinear_resize_nchw(lat, p.vae.cfg.z_dim, prev_h / sf, prev_w / sf, s.height / sf, s.width / sf)
			}
			lat, stats = p.run_denoise_stage(s, cond, cond_len, uncond, uncond_len, lat, seed, stats)!
			prev_w = s.width
			prev_h = s.height
		}
		last_stage := stages[stages.len - 1]
		pixels := p.vae.decode(lat, last_stage.width / p.vae.spatial_factor(), last_stage.height / p.vae.spatial_factor(), out_channels)!
		enc := encode_image(pixels, last_stage.width, last_stage.height, out_channels, req.output_format, req.output_compression, i64(seed))!
		images << enc
		last_stats = stats
	}
	p.dit.invalidate_prefix_cache()
	p.last_stats = last_stats
	return images
}

fn feather_mask_gray(mask []f32, w int, h int, radius int) []f32 {
	if radius <= 0 {
		return mask.clone()
	}
	mut out := []f32{len: w * h}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			mut acc := f32(0.0)
			mut cnt := 0
			for dy := -radius; dy <= radius; dy++ {
				yy := y + dy
				if yy < 0 || yy >= h {
					continue
				}
				for dx := -radius; dx <= radius; dx++ {
					xx := x + dx
					if xx < 0 || xx >= w {
						continue
					}
					acc += mask[yy * w + xx]
					cnt++
				}
			}
			out[y * w + x] = acc / f32(if cnt > 0 { cnt } else { 1 })
		}
	}
	return out
}

// edit executes stateless img2img or masked inpaint purely in-memory with zero disk I/O.
pub fn (mut p QwenImagePipeline) edit(req ImageEditRequest) ![]EncodedImage {
	if req.image_b64.trim_space().len == 0 {
		return error('image edit request requires non-empty image_b64')
	}
	if !is_finite_f32(req.strength) || req.strength <= 0.0 || req.strength > 1.0 {
		return error('image edit strength must be finite in (0.0, 1.0]')
	}
	if p.enforce_prod_bounds {
		_ = build_edit_workflow_plan(req, p.arch)!
	}
	_, raw_img := decode_base64_image(req.image_b64)!
	base_img := decode_image(raw_img)!
	p.validate_stage_dims(base_img.width, base_img.height, req.base.background)!

	init_lat, _, _ := p.vae.encode(base_img.pixels, base_img.width, base_img.height, base_img.channels)!
	has_mask := req.mask_b64.trim_space().len > 0
	mut mask_alpha := []f32{}
	if has_mask {
		_, raw_mask := decode_base64_image(req.mask_b64)!
		m_img := decode_image(raw_mask)!
		if m_img.width != base_img.width || m_img.height != base_img.height {
			return error('edit mask dims ${m_img.width}x${m_img.height} != base image dims ${base_img.width}x${base_img.height}')
		}
		mut raw_m := []f32{len: m_img.width * m_img.height}
		for i := 0; i < raw_m.len; i++ {
			raw_m[i] = f32(m_img.pixels[i * m_img.channels]) / f32(255.0)
		}
		mask_alpha = feather_mask_gray(raw_m, m_img.width, m_img.height, req.mask_feather)
	}

	mut edit_req := req.base
	if req.base.stages.len == 0 {
		// Preserve all ImageGenRequest fields (guidance_mode, rescale_phi, clip_skip,
		// cache_mode, attn_backend, pag/nag/apg, color_match, regional_zones,
		// reference_guide, etc.); fall back to base_img dims only when user dims <= 0.
		edit_req = ImageGenRequest{
			...req.base
			width:  if req.base.width > 0 { req.base.width } else { base_img.width }
			height: if req.base.height > 0 { req.base.height } else { base_img.height }
		}
	}
	default_kind := if has_mask { StageKind.inpaint } else { StageKind.img2img }
	stages, cleaned_prompt, _ := p.normalize_stages(edit_req, default_kind, req.strength)!
	out_w := stages[0].width
	out_h := stages[0].height
	if has_mask && (out_w != base_img.width || out_h != base_img.height) {
		return error('edit mask dims ${base_img.width}x${base_img.height} != target output dims ${out_w}x${out_h}')
	}
	cond, uncond, cond_len := if req.base.embeddings.len == 0
		&& (has_prompt_emphasis(cleaned_prompt) || has_prompt_emphasis(req.base.negative_prompt)) {
		p.text_encoder.encode_weighted_prompt(cleaned_prompt, req.base.negative_prompt,
			req.base.embeddings, true)!
	} else {
		p.text_encoder.encode_prompt_with_registry(cleaned_prompt, req.base.negative_prompt,
			&p.embeddings, req.base.embeddings)!
	}
	uncond_len := uncond.len / p.text_encoder.hidden_size()
	out_channels := if req.base.background == .transparent && p.arch.supports_rgba() {
		4
	} else {
		3
	}
	mode := p.select_residency_mode(u64(0))

	mut images := []EncodedImage{cap: edit_req.n}
	mut last_stats := QwenPipelineStats{
		residency_mode: mode
	}
	for i := 0; i < edit_req.n; i++ {
		seed := p.resolve_effective_seed(edit_req.seed, i)
		p.dit.invalidate_prefix_cache()
		lat, stats := p.run_denoise_stage(stages[0], cond, cond_len, uncond, uncond_len, init_lat, seed, QwenPipelineStats{ residency_mode: mode })!
		mut pixels := p.vae.decode(lat, out_w / p.vae.spatial_factor(), out_h / p.vae.spatial_factor(), out_channels)!
		if has_mask {
			for p_idx := 0; p_idx < out_w * out_h; p_idx++ {
				a := mask_alpha[p_idx]
				inv_a := f32(1.0) - a
				for ch := 0; ch < out_channels; ch++ {
					orig_v := if ch < base_img.channels {
						f32(base_img.pixels[p_idx * base_img.channels + ch])
					} else {
						f32(255.0)
					}
					gen_v := f32(pixels[p_idx * out_channels + ch])
					blended := inv_a * orig_v + a * gen_v
					pixels[p_idx * out_channels + ch] = u8(math.round(f64(blended)))
				}
			}
		}
		enc := encode_image(pixels, out_w, out_h, out_channels, req.base.output_format, req.base.output_compression, i64(seed))!
		images << enc
		last_stats = stats
	}
	p.dit.invalidate_prefix_cache()
	p.last_stats = last_stats
	return images
}
