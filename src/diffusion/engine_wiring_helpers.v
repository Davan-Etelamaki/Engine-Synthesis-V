module diffusion

import cuda
import os

// wire_gpu_checkpoint_weights loads a diffusion checkpoint's EXL3 or dense
// tensors onto device, ensures a bounded reusable workspace, and registers
// GPU residency on eng. Ownership of all device buffers transfers strictly to
// eng.active_gpu_weights; previously active GPU weights are freed first so
// model swaps never leak VRAM. Returns the total resident VRAM bytes loaded.
pub fn wire_gpu_checkpoint_weights(mut eng DiffusionEngine, model_name string, arch DiffusionArch, path string, stream cuda.Stream) !u64 {
	if model_name.trim_space().len == 0 {
		return error('wire_gpu_checkpoint_weights: model_name must not be empty')
	}
	if path.trim_space().len == 0 {
		return error('wire_gpu_checkpoint_weights: empty path for ${model_name}')
	}
	mut loaded := if os.is_file(path) && path.ends_with('.safetensors') {
		load_gpu_singlefile_weights(path, stream)!
	} else if os.is_dir(path) {
		nested_quant := resolve_nested_quant_dir(path)
		if nested_quant.len > 0 {
			load_gpu_exl3_manifest_weights(nested_quant, arch, stream)!
		} else if os.is_file(os.join_path(path, 'model.safetensors.index.json')) {
			load_gpu_sharded_exl3_weights(path, arch, stream)!
		} else if os.is_file(os.join_path(path, 'model.safetensors')) {
			load_gpu_safetensors_subset(os.join_path(path, 'model.safetensors'), '', stream)!
		} else {
			load_gpu_sharded_exl3_weights(path, arch, stream)!
		}
	} else {
		return error('wire_gpu_checkpoint_weights: path does not exist for ${model_name}: ${path}')
	}
	// Reserve a baseline reusable scratch allocation when the checkpoint has tensors.
	if loaded.workspace_bytes == 0 && (loaded.exl3_layers.len > 0 || loaded.dense_tensors.len > 0) {
		ensure_gpu_workspace(mut loaded, u64(4096)) or {
			free_gpu_weights(mut loaded)
			return err
		}
	}
	if eng.active_gpu_weights != unsafe { nil } {
		free_gpu_weights(mut eng.active_gpu_weights)
		eng.active_gpu_weights = unsafe { nil }
	}
	eng.active_gpu_weights = &GpuModelWeights{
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
				gpu_qwen21_vae_stage(x_bf16, gamma, norm_out, w_conv, b_conv, conv_out, mean,
					std, up_out, n, c_in, h_in, w_in, c_out, eps, true, up_out != unsafe { nil },
					mean != unsafe { nil } && std != unsafe { nil }, d_nonfinite, stream)!
				e.gpu_run_stats.finite_checks++
			}
			.sdxl, .sd15 {
				gpu_unet_resnet_step(x_bf16, gamma, beta, norm_out, w_conv, b_conv, conv_out,
					unsafe { nil }, up_out, n, c_in, h_in, w_in, c_out, 32, eps,
					up_out != unsafe { nil }, d_nonfinite, stream)!
				e.gpu_run_stats.finite_checks++
			}
			.flux3_klein, .flux2, .flux1, .sd35, .qwen_image_v1 {
				is_4d := gw.arch == .flux3_klein
				seq_len := h_in * w_in
				gpu_dit_attention_block(x_bf16, shift, scale, gate, norm_out, q, k, v, attn_out,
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

// run_gpu_linear_and_denoise invokes gpu_linear_bf16 on a named EXL3 or dense
// layer from active_gpu_weights and optionally runs a single FP32 denoise step.
pub fn (mut e DiffusionEngine) run_gpu_linear_and_denoise(layer_name string, x_bf16 voidptr, out_bf16 voidptr, rows int, k_dim int, n_dim int, loras []GpuLoraAdapter, x_f32 &f32, uncond_f32 &f32, cond_f32 &f32, cfg_out_f32 &f32, d_prev_f32 &f32, next_x_f32 &f32, lat_n i64, guidance_scale f32, dt f32, use_dpmpp bool, stream cuda.Stream) ! {
	if e.active_gpu_weights != unsafe { nil } {
		mut gw := e.active_gpu_weights
		exl3_opt := if layer := gw.exl3_layers[layer_name] {
			?GpuExl3Layer(layer)
		} else {
			?GpuExl3Layer(none)
		}
		dense_opt := if d := gw.dense_tensors[layer_name] {
			?GpuTensorBuf(d)
		} else {
			?GpuTensorBuf(none)
		}
		gpu_linear_bf16(x_bf16, exl3_opt, dense_opt, out_bf16, rows, k_dim, n_dim, mut gw,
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
			gpu_denoise_step_f32(x_f32, uncond_f32, cond_f32, cfg_out_f32, d_prev_f32, next_x_f32,
				lat_n, guidance_scale, e.default_rescale_phi, dt, use_dpmpp, 1.0, c_cur, c_prev, stream)!
			e.gpu_run_stats.steps++
		}
		return
	}
	return error('run_gpu_linear_and_denoise: no active GPU weights loaded')
}
