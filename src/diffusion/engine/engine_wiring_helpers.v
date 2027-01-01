module engine

import cuda
import os
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_pipeline
import diffusion.gpu_weights
import diffusion.imaging

// wire_gpu_checkpoint_weights loads a diffusion checkpoint's EXL3 or dense
// tensors onto device, ensures a bounded reusable workspace, and registers
// GPU residency on eng. Ownership of all device buffers transfers strictly to
// eng.active_gpu_weights; previously active GPU weights are freed first so
// model swaps never leak VRAM. Returns the total resident VRAM bytes loaded.
pub fn wire_gpu_checkpoint_weights(mut eng DiffusionEngine, model_name string, arch core.DiffusionArch, path string, stream cuda.Stream) !u64 {
	if model_name.trim_space().len == 0 {
		return error('wire_gpu_checkpoint_weights: model_name must not be empty')
	}
	if path.trim_space().len == 0 {
		return error('wire_gpu_checkpoint_weights: empty path for ${model_name}')
	}
	mut loaded := if os.is_file(path) && path.ends_with('.safetensors') {
		gpu_weights.load_gpu_singlefile_weights(path, stream)!
	} else if os.is_dir(path) {
		nested_quant := gpu_pipeline.resolve_nested_quant_dir(path)
		if nested_quant.len > 0 {
			gpu_weights.load_gpu_exl3_manifest_weights(nested_quant, arch, stream)!
		} else if os.is_file(os.join_path(path, 'model.safetensors.index.json')) {
			gpu_weights.load_gpu_sharded_exl3_weights(path, arch, stream)!
		} else if os.is_file(os.join_path(path, 'model.safetensors')) {
			gpu_weights.load_gpu_safetensors_subset(os.join_path(path, 'model.safetensors'), '', stream)!
		} else {
			gpu_weights.load_gpu_sharded_exl3_weights(path, arch, stream)!
		}
	} else {
		return error('wire_gpu_checkpoint_weights: path does not exist for ${model_name}: ${path}')
	}
	// Reserve a baseline reusable scratch allocation when the checkpoint has tensors.
	if loaded.workspace_bytes == 0 && (loaded.exl3_layers.len > 0 || loaded.dense_tensors.len > 0) {
		gpu_weights.ensure_gpu_workspace(mut loaded, u64(4096)) or {
			gpu_weights.free_gpu_weights(mut loaded)
			return err
		}
	}
	if eng.active_gpu_weights != unsafe { nil } {
		gpu_weights.free_gpu_weights(mut eng.active_gpu_weights)
		eng.active_gpu_weights = unsafe { nil }
	}
	eng.active_gpu_weights = &gpu_weights.GpuModelWeights{
		...loaded
	}
	eng.active_model = model_name
	eng.active_arch = arch
	eng.has_active_model = true
	eng.model_archs[model_name] = arch
	eng.model_paths[model_name] = path
	eng.model_sizes[model_name] = loaded.total_vram_bytes
	return loaded.total_vram_bytes
}

// run_gpu_stage_step dispatches one architecture-appropriate GPU runner stage
// against the active loaded GPU weights, updating engine GPU execution telemetry.
pub fn (mut e DiffusionEngine) run_gpu_stage_step(x_bf16 voidptr, norm_out voidptr, w_conv voidptr, b_conv voidptr, conv_out voidptr, up_out voidptr, gamma voidptr, beta voidptr, mean &f32, std &f32, shift voidptr, scale voidptr, gate voidptr, q voidptr, k voidptr, v voidptr, attn_out voidptr, out_bf16 voidptr, pos_buf &int, rope_dims []int, theta f32, n int, c_in int, h_in int, w_in int, c_out int, num_heads int, head_dim int, eps f32, sm_scale f32, d_nonfinite &int, stream cuda.Stream) ! {
	if e.active_gpu_weights != unsafe { nil } {
		gw := e.active_gpu_weights
		match gw.arch {
			.qwen_image_21 {
				gpu_weights.gpu_qwen21_vae_stage(x_bf16, gamma, norm_out, w_conv, b_conv, conv_out, mean,
					std, up_out, n, c_in, h_in, w_in, c_out, eps, true, up_out != unsafe { nil },
					mean != unsafe { nil } && std != unsafe { nil }, d_nonfinite, stream)!
				e.gpu_run_stats.finite_checks++
			}
			.sdxl, .sd15 {
				gpu_weights.gpu_unet_resnet_step(x_bf16, gamma, beta, norm_out, w_conv, b_conv, conv_out,
					unsafe { nil }, up_out, n, c_in, h_in, w_in, c_out, 32, eps,
					up_out != unsafe { nil }, d_nonfinite, stream)!
				e.gpu_run_stats.finite_checks++
			}
			.flux3_klein, .flux2, .flux1, .sd35, .qwen_image_v1 {
				is_4d := gw.arch == .flux3_klein
				seq_len := h_in * w_in
				gpu_weights.gpu_dit_attention_block(x_bf16, shift, scale, gate, norm_out, q, k, v, attn_out,
					out_bf16, pos_buf, is_4d, rope_dims, theta, seq_len, seq_len, num_heads,
					head_dim, 0, eps, sm_scale, d_nonfinite, stream)!
				e.gpu_run_stats.finite_checks++
			}
		}
		e.gpu_run_stats.steps++
		return
	}
	return error('run_gpu_stage_step: no active GPU weights loaded')
}

fn format_gpu_lora_diag(s gpu_weights.GpuRunStats, added int) ?string {
	if added <= 0 || !s.has_lora_activity() {
		return none
	}
	return '[diffusion] gpu_linear_and_denoise ${s.format_summary()}'
}

// run_gpu_linear_and_denoise invokes gpu_linear_bf16 on a named EXL3 or dense
// layer from active_gpu_weights and optionally runs a single FP32 denoise step.
pub fn (mut e DiffusionEngine) run_gpu_linear_and_denoise(layer_name string, x_bf16 voidptr, out_bf16 voidptr, rows int, k_dim int, n_dim int, loras []gpu_weights.GpuLoraAdapter, x_f32 &f32, uncond_f32 &f32, cond_f32 &f32, cfg_out_f32 &f32, d_prev_f32 &f32, next_x_f32 &f32, lat_n i64, guidance_scale f32, dt f32, use_dpmpp bool, stream cuda.Stream) ! {
	if e.active_gpu_weights != unsafe { nil } {
		mut gw := e.active_gpu_weights
		exl3_opt := if layer := gw.exl3_layers[layer_name] {
			?gpu_weights.GpuExl3Layer(layer)
		} else {
			?gpu_weights.GpuExl3Layer(none)
		}
		dense_opt := if d := gw.dense_tensors[layer_name] {
			?gpu_weights.GpuTensorBuf(d)
		} else {
			?gpu_weights.GpuTensorBuf(none)
		}
		gpu_weights.gpu_linear_bf16(x_bf16, exl3_opt, dense_opt, out_bf16, rows, k_dim, n_dim, mut gw,
			loras, stream)!
		e.gpu_run_stats.linear_calls++
		e.gpu_run_stats.lora_calls += u64(loras.len)
		if lat_n > 0 {
			c_cur := if use_dpmpp && d_prev_f32 != unsafe { nil } { f32(1.5) * dt } else { dt }
			c_prev := if use_dpmpp && d_prev_f32 != unsafe { nil } {
				f32(-0.5) * dt
			} else {
				f32(0.0)
			}
			gpu_weights.gpu_denoise_step_f32(x_f32, uncond_f32, cond_f32, cfg_out_f32, d_prev_f32, next_x_f32,
				lat_n, guidance_scale, e.default_rescale_phi, dt, use_dpmpp, 1.0, c_cur, c_prev, stream)!
			e.gpu_run_stats.steps++
		}
		if diag := format_gpu_lora_diag(e.gpu_run_stats, loras.len) {
			eprintln(diag)
		}
		return
	}
	return error('run_gpu_linear_and_denoise: no active GPU weights loaded')
}

// wire_qwen_runtime_pipeline constructs and registers a QwenImagePipeline with
// optional LoRA stacks, ControlNet adapters, and shared embedding registry.
fn wire_qwen_runtime_pipeline(mut eng DiffusionEngine, model_name string, arch core.DiffusionArch, te_cfg &cpu_arch_te.QwenTextEncoderConfig, te_w cpu_arch_te.QwenTextEncoderWeights, dit_cfg &cpu_arch.QwenDitConfig, dit_w &cpu_arch.QwenDitWeights, vae_cfg &cpu_arch.QwenVaeConfig, vae_w &cpu_arch.QwenVaeWeights, loras map[string]map[string][]core.RuntimeLoraLayer, adapters []core.ControlAdapter, emb_reg core.EmbeddingRegistry) ! {
	te := cpu_arch_te.new_qwen_text_encoder(te_cfg, te_w)!
	dit := cpu_arch.new_qwen21_dit(dit_cfg, dit_w)!
	vae := cpu_arch.new_qwen21_vae(vae_cfg, vae_w, 512, 64, .cosine, false)!
	mut pipe := new_qwen_image_pipeline(arch, te, dit, vae, &eng.residency, true)!
	pipe.set_embedding_registry(emb_reg)
	for lname, lmap in loras {
		pipe.register_lora(lname, lmap)!
	}
	for ad in adapters {
		pipe.register_control_adapter(ad)!
	}
	if loras.len == 0 && adapters.len == 0 {
		eng.register_pipeline_components(model_name, arch, pipe.text_encoder, pipe.dit, pipe.vae)!
		return
	}
	gen_fn := fn [mut pipe] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
		_ = control_maps
		if plan.stages.len == 0 {
			return error('qwen workflow plan has no stages')
		}
		target_st := plan.stages[plan.stages.len - 1]
		base_req := core.ImageGenRequest{
			model:              plan.model
			prompt:             plan.prompt
			negative_prompt:    plan.negative_prompt
			width:              target_st.width
			height:             target_st.height
			steps:              target_st.steps
			cfg_scale:          target_st.cfg_scale
			sampler:            target_st.sampler
			scheduler:          target_st.scheduler
			seed:               seed
			output_format:      plan.output_format
			output_compression: plan.output_compression
			background:         plan.background
			loras:              plan.loras.clone()
			embeddings:         plan.embeddings.clone()
			stages:             plan.stages.clone()
			guidance_mode:      plan.guidance_mode
			rescale_phi:        plan.rescale_phi
			clip_skip:          plan.clip_skip
			cache_mode:         plan.cache_mode
			attn_backend:       plan.attn_backend
		}
		imgs := if src := init_image {
			if plan.stages.len > 1 {
				return error('qwen pipeline edit does not support multi-stage workflow (${plan.stages.len} stages)')
			}
			src_enc := imaging.encode_image(src.pixels, src.width, src.height, src.channels, .png,
				90, seed)!
			mask_b64 := if m := mask {
				imaging.encode_data_uri(imaging.encode_image(m.pixels, m.width, m.height, m.channels, .png,
					90, seed)!.data, 'image/png')
			} else {
				''
			}
			edit_req := core.ImageEditRequest{
				base:         base_req
				image_b64:    imaging.encode_data_uri(src_enc.data, 'image/png')
				mask_b64:     mask_b64
				strength:     strength
				mask_feather: mask_feather
			}
			pipe.edit(&edit_req)!
		} else {
			pipe.generate(&base_req)!
		}
		if imgs.len == 0 {
			return error('qwen pipeline returned no images')
		}
		return imgs[0]
	}
	eng.register_backend(model_name, RegisteredBackend{
		arch:        arch
		name:        model_name
		generate_fn: gen_fn
	})!
}

pub fn validate_lora_arch_and_dims(lora_name string, lora_path string, parsed &core.ParsedLora, arch core.DiffusionArch, bb_opt &gpu_weights.GpuModelWeights) ! {
	lora_arch := core.classify_lora_arch(lora_path)
	if !core.is_lora_arch_compatible(lora_arch, arch) {
		return error('LoRA "${lora_name}" is arch=${lora_arch} and incompatible with active model arch=${arch.str()}')
	}
	if bb_opt == unsafe { nil } {
		return
	}
	for pair in parsed.pairs {
		if pair.format !in [.kohya, .diffusers_peft] || pair.in_dim <= 0 || pair.out_dim <= 0 {
			continue
		}
		mapped_key := core.remap_lora_key(pair.target_key, arch)
		exl3_base := if mapped_key.ends_with('.weight') {
			mapped_key.all_before_last('.weight')
		} else {
			mapped_key
		}
		if layer := bb_opt.exl3_layers[exl3_base] {
			if layer.in_features > 0 && layer.out_features > 0 {
				if layer.out_features != pair.out_dim || layer.in_features != pair.in_dim {
					return error('LoRA "${lora_name}" tensor "${mapped_key}" shape (${pair.in_dim}->${pair.out_dim}) mismatches active EXL3 backbone "${exl3_base}" shape (${layer.in_features}->${layer.out_features})')
				}
			}
			continue
		}
		for cand in [mapped_key, '${mapped_key}.weight'] {
			if buf := bb_opt.dense_tensors[cand] {
				if buf.shape.len == 2 && buf.shape[0] > 0 && buf.shape[1] > 0 {
					if int(buf.shape[0]) != pair.out_dim || int(buf.shape[1]) != pair.in_dim {
						return error('LoRA "${lora_name}" tensor "${mapped_key}" shape (${pair.in_dim}->${pair.out_dim}) mismatches active backbone "${cand}" shape (${buf.shape[1]}->${buf.shape[0]})')
					}
				}
				break
			}
		}
	}
}

pub fn validate_resolved_lora_compat(entries []core.ResolvedLoraPlanEntry, arch core.DiffusionArch, bb_opt &gpu_weights.GpuModelWeights) ! {
	for entry in entries {
		validate_lora_arch_and_dims(entry.unit.name.trim_space(), entry.path, &entry.parsed,
			arch, bb_opt)!
	}
}

pub fn prepare_live_lora_entries(eng &DiffusionEngine, loras []core.LoraUnit, max_rows u64) !([]core.ResolvedLoraPlanEntry, u64) {
	mut entries := []core.ResolvedLoraPlanEntry{cap: loras.len}
	mut max_bytes := u64(0)
	for lu in loras {
		if lu.weight == 0.0 {
			continue
		}
		matched := match_role_asset_entry(eng.residency.list_assets(.lora), lu.name.trim_space()) or {
			return error('LoRA asset not found: ${lu.name}')
		}
		found_path := matched.path
		canonical_name := matched.name.all_before_last('.safetensors')
		parsed := core.parse_lora_safetensors(found_path, canonical_name)!
		mut has_standard := false
		for pair in parsed.pairs {
			if pair.format in [.kohya, .diffusers_peft] {
				has_standard = true
				need := core.checked_mul_u64(core.checked_mul_u64(max_rows, u64(pair.rank))!, u64(sizeof(f32)))!
				if need > max_bytes {
					max_bytes = need
				}
			}
		}
		entries << core.ResolvedLoraPlanEntry{
			unit:         lu
			path:         found_path
			parsed:       parsed
			has_standard: has_standard
		}
	}
	return entries, max_bytes
}

fn rebind_lora_shared_tmp(mut acc gpu_weights.LiveLoraAccum, shared_tmp voidptr, shared_tmp_bytes u64) {
	p := unsafe { &f32(shared_tmp) }
	for i := 0; i < acc.flat.len; i++ {
		acc.flat[i] = gpu_weights.GpuLoraAdapter{
			...acc.flat[i]
			tmp_rank:       p
			tmp_rank_bytes: shared_tmp_bytes
		}
	}
	for k, mut bucket in acc.by_key {
		for i := 0; i < bucket.len; i++ {
			bucket[i] = gpu_weights.GpuLoraAdapter{
				...bucket[i]
				tmp_rank:       p
				tmp_rank_bytes: shared_tmp_bytes
			}
		}
		acc.by_key[k] = bucket
	}
}

pub fn run_qwen_wired_generate(mut eng DiffusionEngine, mut active_rt gpu_pipeline.GpuQwenImageRuntime, model_name string, arch core.DiffusionArch, plan &core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage) !core.EncodedImage {
	_ = model_name
	loras_by_key, loras_flat, overlays, lora_epoch, emb_patch := resolve_live_lora_and_adapters(mut eng,
		plan, arch, active_rt.dit_weights, active_rt.stream)!
	defer {
		restore_and_free_lycoris_overlays(mut active_rt.dit_weights, overlays, active_rt.stream)
		free_live_gpu_lora_temps(loras_flat, active_rt.stream)
	}
	saved_has_cn := active_rt.has_controlnet
	mut swapped_cn := false
	if control_maps.len > 0 {
		has_unit := resolve_live_qwen_controlnet(mut eng, mut active_rt, plan)!
		if !has_unit {
			return error('control_maps supplied without an enabled ControlNet unit')
		}
		swapped_cn = true
	} else {
		active_rt.has_controlnet = false
	}
	defer {
		if !swapped_cn {
			active_rt.has_controlnet = saved_has_cn
		}
	}
	mut neg_emb_patch := core.PromptEmbeddingPatch{}
	if plan.negative_prompt.trim_space().len > 0 && eng.embeddings.entries.len > 0 {
		neg_emb_patch = core.resolve_arch_embedding_patch(&eng.embeddings, plan.negative_prompt,
			[]core.EmbeddingUnit{}, arch)!
	}
	active_rt.neg_emb_patch = &neg_emb_patch
	defer {
		active_rt.neg_emb_patch = unsafe { nil }
	}
	return active_rt.generate_gpu(plan, seed, init_image, mask, control_maps, loras_by_key,
		lora_epoch, &emb_patch, true)
}
