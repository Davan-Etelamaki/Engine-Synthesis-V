// Extension helpers for multi-architecture GPU pipelines (FLUX.1/2/3 Klein, SD3.5,
// SDXL, SD1.5): fast-path dispatch (text-KV caches, bsz=2 batched CFG, CUDA Step
// Graphs, ToMe, PAG), prompt_schedule caching, latent_preview emission,
// regional_zones blending, reference_guide AdaIN, and attribute_cutoff.
module gpu_pipeline

import cuda
import tokenizer
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_qwen
import diffusion.gpu_sd_flux
import diffusion.gpu_weights
import diffusion.guidance as diff_guidance

// set_preview_callback configures live latent PNG preview emission every interval steps.
// Passing interval <= 0 disables previews.
pub fn (mut rt GpuMultiArchRuntime) set_preview_callback(preview_cb fn (string), interval int) {
	rt.preview_cb = preview_cb
	rt.preview_interval = if interval > 0 { interval } else { 0 }
}

// multi_validate_plan_features validates cross-pipeline feature knobs for arch
// and fails closed on genuinely unsupported arch/feature combinations.
pub fn multi_validate_plan_features(arch core.DiffusionArch, plan &core.WorkflowPlan, use_pag bool) ! {
	if !core.is_finite_f32(plan.token_merge_ratio) || plan.token_merge_ratio < f32(0.0)
		|| plan.token_merge_ratio > f32(0.7) {
		return error('generate_gpu: token_merge_ratio must be finite in [0.0, 0.7], got ${plan.token_merge_ratio}')
	}
	if plan.token_merge_ratio > f32(0.0) && arch in [.sd35, .flux1, .flux2, .flux3_klein] {
		return error('generate_gpu: token_merge_ratio=${plan.token_merge_ratio} is not supported for ${arch.str()}')
	}
	if !diff_guidance.spectral_balance_is_unity(plan.spectral_balance)
		&& arch in [.sd35, .flux1, .flux2, .flux3_klein, .qwen_image_21, .qwen_image_v1] {
		return error('generate_gpu: spectral_balance (FreeU) is only supported on UNet arches (sd15/sdxl), not ${arch.str()}')
	}
	if plan.clip_skip >= 2 && arch in [.flux3_klein, .qwen_image_21, .qwen_image_v1] {
		return error('generate_gpu: clip_skip=${plan.clip_skip} is not supported for non-CLIP arch ${arch.str()}')
	}
	if plan.attn_backend != .fa3_bf16 && arch in [.sd15, .sdxl, .sd35, .flux1, .flux2, .flux3_klein] {
		return error('generate_gpu: non-default attn_backend=${plan.attn_backend.str()} is not supported for ${arch.str()}')
	}
	if plan.use_hadamard && arch in [.sd15, .sdxl, .sd35, .flux1, .flux2, .flux3_klein] {
		return error('generate_gpu: use_hadamard=true is not supported for ${arch.str()}')
	}
	if !core.is_finite_f32(plan.reference_guide.weight) || plan.reference_guide.weight < f32(0.0)
		|| plan.reference_guide.weight > f32(1.0) {
		return error('generate_gpu: reference_guide.weight must be finite in [0.0, 1.0], got ${plan.reference_guide.weight}')
	}
	if !core.is_finite_f32(plan.reference_guide.style_fidelity)
		|| plan.reference_guide.style_fidelity < f32(0.0)
		|| plan.reference_guide.style_fidelity > f32(1.0) {
		return error('generate_gpu: reference_guide.style_fidelity must be finite in [0.0, 1.0], got ${plan.reference_guide.style_fidelity}')
	}
	if arch in [.flux1, .flux2, .flux3_klein] {
		for s_i, st in plan.stages {
			if multi_has_active_controlnet(st.controlnets) {
				return error('generate_gpu: ControlNet is not supported for ${arch.str()} (stage[${s_i}])')
			}
		}
	}
	if arch == .flux3_klein {
		for s_i, st in plan.stages {
			if st.sampler == .heun {
				return error('generate_gpu: sampler=heun is not supported for flux3_klein flow-map mode (stage[${s_i}])')
			}
		}
	}
	if use_pag && !multi_arch_supports_pag(arch) {
		return error('generate_gpu: guidance_mode=pag is not supported for ${arch.str()} (no attention perturbation hook)')
	}
}

// validate_loaded_quant_mode fails closed when an explicit plan.quant_mode does not
// match the precision actually resident in loaded backbone weights.
fn validate_loaded_quant_mode(quant_mode string, w &gpu_weights.GpuModelWeights, arch core.DiffusionArch) ! {
	qm := quant_mode.trim_space().to_lower()
	if qm.len == 0 || w == unsafe { nil } {
		return
	}
	has_exl3 := w.exl3_layers.len > 0
	has_svd := w.svdquant_layers.len > 0
	mut has_fp8 := w.use_native_fp8_gemm
	if !has_fp8 {
		for _, tb in w.dense_tensors {
			dt := tb.dtype.to_upper()
			if dt.starts_with('F8_') || dt == 'FP8' {
				has_fp8 = true
				break
			}
		}
	}
	match qm {
		'exl3' {
			if !has_exl3 {
				return error('generate_gpu: quant_mode=exl3 requested but loaded ${arch.str()} weights have no EXL3 layers')
			}
		}
		'svdquant' {
			if !has_svd {
				return error('generate_gpu: quant_mode=svdquant requested but loaded ${arch.str()} weights have no SVDQuant layers')
			}
		}
		'fp8' {
			if !has_fp8 {
				return error('generate_gpu: quant_mode=fp8 requested but loaded ${arch.str()} weights have no FP8 tensors')
			}
		}
		else {
			return error('generate_gpu: unsupported quant_mode=${quant_mode} for ${arch.str()}')
		}
	}
}

// multi_arch_supports_pag reports whether arch has a wired PAG attention perturbation hook.
pub fn multi_arch_supports_pag(arch core.DiffusionArch) bool {
	return arch in [.sdxl, .sd15, .sd35, .flux1, .flux2, .flux3_klein]
}

// multi_has_active_controlnet reports whether any enabled ControlNet unit has non-zero weight.
fn multi_has_active_controlnet(units []core.ControlNetUnit) bool {
	for u in units {
		if u.enabled && u.weight != f32(0.0) {
			return true
		}
	}
	return false
}

// multi_is_flux_graph_replayable reports whether a Flux.1/2 step qualifies for CUDA Graph replay.
pub fn multi_is_flux_graph_replayable(use_cfg bool, has_prompt_switch bool, use_regional bool, use_ref_adain bool, has_ctrl bool, cond_txt_len int, uncond_txt_len int, use_pag bool, sampler core.SamplerKind, cache_mode core.StepCacheMode, allow_graph bool, warmed_bsz int) bool {
	return use_cfg && allow_graph && !has_prompt_switch && !use_regional && !use_ref_adain
		&& !has_ctrl && cond_txt_len == uncond_txt_len && cond_txt_len > 0 && !use_pag
		&& sampler != .heun && cache_mode == .none && warmed_bsz == 2
}

// multi_is_sd35_graph_replayable reports whether an SD3.5 step qualifies for CUDA Graph replay.
pub fn multi_is_sd35_graph_replayable(use_cfg bool, has_prompt_switch bool, use_regional bool, use_ref_adain bool, ctrl_unit_count int, cond_txt_len int, uncond_txt_len int, use_pag bool, sampler core.SamplerKind, cache_mode core.StepCacheMode, allow_graph bool, warmed_bsz int) bool {
	return use_cfg && allow_graph && !has_prompt_switch && !use_regional && !use_ref_adain
		&& ctrl_unit_count == 0 && cond_txt_len == uncond_txt_len && cond_txt_len > 0 && !use_pag
		&& sampler != .heun && cache_mode == .none && warmed_bsz == 2
}

// multi_is_unet_graph_replayable reports whether an SD1.5/SDXL bsz=1 step qualifies for CUDA Graph replay.
pub fn multi_is_unet_graph_replayable(use_cfg bool, has_prompt_switch bool, use_regional bool, use_ref_adain bool, ctrl_unit_count int, tome_ratio f32, use_pag bool, sampler core.SamplerKind, cache_mode core.StepCacheMode, allow_graph bool, warmed_bsz1 bool) bool {
	return !use_cfg && allow_graph && !has_prompt_switch && !use_regional && !use_ref_adain
		&& ctrl_unit_count == 0 && tome_ratio == f32(0.0) && !use_pag && sampler != .heun
		&& cache_mode == .none && warmed_bsz1
}

// multi_is_unet_cfg_batched_eligible reports whether SD1.5/SDXL CFG can run through the bsz=2 fast path.
pub fn multi_is_unet_cfg_batched_eligible(use_cfg bool, has_prompt_switch bool, use_regional bool, use_ref_adain bool) bool {
	return use_cfg && !has_prompt_switch && !use_regional && !use_ref_adain
}

// multi_compile_prompt_schedule reuses the canonical Qwen prompt-schedule compiler (Rule 27).
pub fn multi_compile_prompt_schedule(plan &core.WorkflowPlan, total_steps int) ![]core.StepPromptEntry {
	return qp_compile_stage_prompt_schedule(plan, total_steps)
}

// multi_resolve_prompt_for_step reuses the canonical Qwen schedule resolver (Rule 27).
pub fn multi_resolve_prompt_for_step(schedule []core.StepPromptEntry, fallback_prompt string, step_idx int) string {
	return qp_resolve_scheduled_prompt(schedule, fallback_prompt, step_idx)
}

// multi_attribute_cutoff_active reports whether cutoff specifies any target tokens with positive weight.
pub fn multi_attribute_cutoff_active(cutoff &core.AttributeCutoff) bool {
	return cutoff != unsafe { nil } && cutoff.targets.len > 0 && cutoff.weight > f32(0.0)
}

// multi_apply_attribute_cutoff_buf applies attribute_cutoff to a device BF16 conditioning
// buffer by delegating to the canonical qp_apply_prompt_cutoff_and_tome_buf (tome_ratio=0.0
// preserves sequence length parity for bsz=2 CFG batching).
fn multi_apply_attribute_cutoff_buf(prompt string, buf gpu_weights.GpuTensorBuf, cutoff &core.AttributeCutoff, stream cuda.Stream) !(gpu_weights.GpuTensorBuf, bool) {
	if !multi_attribute_cutoff_active(cutoff) || buf.dev_ptr == unsafe { nil }
		|| buf.shape.len < 2 {
		return buf, false
	}
	dim := int(buf.shape[1])
	return qp_apply_prompt_cutoff_and_tome_buf(prompt, buf, dim, cutoff, f32(0.0), stream)
}

// multi_maybe_emit_preview emits a latent PNG preview via qp_emit_latent_preview when
// rt.preview_cb is set and rel_step hits rt.preview_interval (zero D2H when nil or skipped).
pub fn multi_maybe_emit_preview(rt &GpuMultiArchRuntime, d_lat_f32 voidptr, d_scratch_f32 voidptr, d_tmp_a_bf16 voidptr, d_tmp_b_bf16 voidptr, need_patchify bool, z_channels int, lat_n int, lat_ch int, lat_h int, lat_w int, rel_step int, total_steps int) !bool {
	if rt.preview_cb == unsafe { nil }
		|| !qp_should_emit_preview(rel_step, total_steps, rt.preview_interval) {
		return false
	}
	mut prev_ch := lat_ch
	mut prev_h := lat_h
	mut prev_w := lat_w
	src_ptr := if need_patchify {
		prev_ch = z_channels
		prev_h = lat_h * 2
		prev_w = lat_w * 2
		multi_unpatchify_f32_via_bf16(d_lat_f32, d_scratch_f32, d_tmp_a_bf16, d_tmp_b_bf16,
			z_channels, prev_h, prev_w, rt.stream, 'multi.preview_unpatch')!
		d_scratch_f32
	} else {
		d_lat_f32
	}
	lat_host := qp_d2h_f32(src_ptr, lat_n, rt.stream, 'multi.preview_d2h')!
	return qp_emit_latent_preview(lat_host, prev_ch, prev_h, prev_w, rel_step, total_steps,
		rt.preview_interval, rt.preview_cb)
}

// multi_apply_reference_adain_host applies AdaIN reference style transfer in x0 space
// for all prediction types (delegating flow to qp_apply_reference_adain_flow_f32 and
// converting eps/v-pred via convert_pred_to_x0_f64 before inverting back, Rule 27).
pub fn multi_apply_reference_adain_host(pred_type core.PredictionType, cond_pred []f32, uncond_pred []f32, cur_lat []f32, ref_lat []f32, ch int, hw int, sigma f32, use_cfg bool, cfg core.ReferenceGuideConfig) !([]f32, []f32) {
	if cfg.weight <= f32(0.0) || sigma <= f32(1e-6) {
		return cond_pred.clone(), uncond_pred.clone()
	}
	if pred_type == .flow {
		return qp_apply_reference_adain_flow_f32(cond_pred, uncond_pred, cur_lat, ref_lat, ch,
			hw, sigma, use_cfg, cfg)
	}
	total := ch * hw
	if cond_pred.len != total || cur_lat.len != total || ref_lat.len != total {
		return error('multi_apply_reference_adain_host: length mismatch cond=${cond_pred.len} lat=${cur_lat.len} ref=${ref_lat.len} expected=${total}')
	}
	if use_cfg && uncond_pred.len != total {
		return error('multi_apply_reference_adain_host: uncond_pred len ${uncond_pred.len} != expected ${total}')
	}
	s64 := f64(sigma)
	denom := 1.0 + s64 * s64
	sqrt_denom := math.sqrt(denom)
	inv_s := 1.0 / s64
	inv_vs := 1.0 / (s64 * sqrt_denom)
	mut lat64 := []f64{len: total}
	mut c64 := []f64{len: total}
	for i := 0; i < total; i++ {
		lat64[i] = f64(cur_lat[i])
		c64[i] = f64(cond_pred[i])
	}
	cond_x0_64 := core.convert_pred_to_x0_f64(lat64, c64, s64, pred_type)!
	mut cond_x0 := []f32{len: total}
	for i := 0; i < total; i++ {
		cond_x0[i] = f32(cond_x0_64[i])
	}
	mut out_cond := []f32{len: total}
	if use_cfg {
		mut u64_arr := []f64{len: total}
		for i := 0; i < total; i++ {
			u64_arr[i] = f64(uncond_pred[i])
		}
		uncond_x0_64 := core.convert_pred_to_x0_f64(lat64, u64_arr, s64, pred_type)!
		mut uncond_x0 := []f32{len: total}
		for i := 0; i < total; i++ {
			uncond_x0[i] = f32(uncond_x0_64[i])
		}
		adj_c, adj_u := core.apply_reference_adain_cfg_f32(cond_x0, uncond_x0, ref_lat, ch, hw, cfg)!
		mut out_uncond := []f32{len: total}
		if pred_type == .v_prediction {
			for i := 0; i < total; i++ {
				out_cond[i] = f32((lat64[i] - denom * f64(adj_c[i])) * inv_vs)
				out_uncond[i] = f32((lat64[i] - denom * f64(adj_u[i])) * inv_vs)
			}
		} else {
			for i := 0; i < total; i++ {
				out_cond[i] = f32((lat64[i] - f64(adj_c[i])) * inv_s)
				out_uncond[i] = f32((lat64[i] - f64(adj_u[i])) * inv_s)
			}
		}
		return out_cond, out_uncond
	}
	adj_c := core.apply_reference_adain_f32(cond_x0, ref_lat, ch, hw, cfg)!
	if pred_type == .v_prediction {
		for i := 0; i < total; i++ {
			out_cond[i] = f32((lat64[i] - denom * f64(adj_c[i])) * inv_vs)
		}
	} else {
		for i := 0; i < total; i++ {
			out_cond[i] = f32((lat64[i] - f64(adj_c[i])) * inv_s)
		}
	}
	return out_cond, uncond_pred.clone()
}

// multi_apply_reference_adain_device transfers predictions D2H, invokes
// multi_apply_reference_adain_host (unpatchifying packed FLUX.3 latents to NCHW
// [z_channels, lat_h*2, lat_w*2] when need_patchify is true), and uploads back.
fn multi_apply_reference_adain_device(pred_type core.PredictionType, d_cond_f32 voidptr, d_uncond_f32 voidptr, d_lat_f32 voidptr, ref_lat []f32, lat_n int, lat_ch int, hw int, sigma f32, use_cfg bool, cfg core.ReferenceGuideConfig, need_patchify bool, z_channels int, lat_h int, lat_w int, stream cuda.Stream) ! {
	if cfg.weight <= f32(0.0) || ref_lat.len != lat_n {
		return
	}
	if sigma <= f32(1e-6) {
		return
	}
	if !need_patchify {
		c_h := qp_d2h_f32(d_cond_f32, lat_n, stream, 'multi.ref_adain.cond')!
		u_h := if use_cfg {
			qp_d2h_f32(d_uncond_f32, lat_n, stream, 'multi.ref_adain.uncond')!
		} else {
			[]f32{}
		}
		lat_h_vec := qp_d2h_f32(d_lat_f32, lat_n, stream, 'multi.ref_adain.lat')!
		adj_c, adj_u := multi_apply_reference_adain_host(pred_type, c_h, u_h, lat_h_vec, ref_lat,
			lat_ch, hw, sigma, use_cfg, cfg)!
		qp_h2d_f32(d_cond_f32, adj_c, stream, 'multi.ref_adain.cond_out')!
		if use_cfg {
			qp_h2d_f32(d_uncond_f32, adj_u, stream, 'multi.ref_adain.uncond_out')!
		}
		return
	}
	enc_h := lat_h * 2
	enc_w := lat_w * 2
	eff_hw := enc_h * enc_w
	f32_bytes := core.checked_mul_u64(u64(lat_n), u64(sizeof(f32)))!
	bf16_bytes := core.checked_mul_u64(u64(lat_n), u64(2))!
	mut adain_scope := gpu_weights.GpuBufScope{}
	defer {
		core.sync_stream_log(stream, 'multi.ref_adain.defer')
		adain_scope.free_all()
	}
	d_tmp_a := adain_scope.alloc(bf16_bytes)!
	d_tmp_b := adain_scope.alloc(bf16_bytes)!
	d_unp_f32 := adain_scope.alloc(f32_bytes)!
	d_ref_pack := adain_scope.alloc(f32_bytes)!
	multi_unpatchify_f32_via_bf16(d_cond_f32, d_unp_f32, d_tmp_a, d_tmp_b, z_channels, enc_h,
		enc_w, stream, 'multi.ref_adain.unp_c')!
	c_h := qp_d2h_f32(d_unp_f32, lat_n, stream, 'multi.ref_adain.cond')!
	u_h := if use_cfg {
		multi_unpatchify_f32_via_bf16(d_uncond_f32, d_unp_f32, d_tmp_a, d_tmp_b, z_channels,
			enc_h, enc_w, stream, 'multi.ref_adain.unp_u')!
		qp_d2h_f32(d_unp_f32, lat_n, stream, 'multi.ref_adain.uncond')!
	} else {
		[]f32{}
	}
	multi_unpatchify_f32_via_bf16(d_lat_f32, d_unp_f32, d_tmp_a, d_tmp_b, z_channels, enc_h,
		enc_w, stream, 'multi.ref_adain.unp_lat')!
	lat_h_vec := qp_d2h_f32(d_unp_f32, lat_n, stream, 'multi.ref_adain.lat')!
	qp_h2d_f32(d_ref_pack, ref_lat, stream, 'multi.ref_adain.ref_h2d')!
	multi_unpatchify_f32_via_bf16(d_ref_pack, d_unp_f32, d_tmp_a, d_tmp_b, z_channels, enc_h,
		enc_w, stream, 'multi.ref_adain.unp_ref')!
	ref_h := qp_d2h_f32(d_unp_f32, lat_n, stream, 'multi.ref_adain.ref')!
	adj_c, adj_u := multi_apply_reference_adain_host(pred_type, c_h, u_h, lat_h_vec, ref_h,
		z_channels, eff_hw, sigma, use_cfg, cfg)!
	qp_h2d_f32(d_unp_f32, adj_c, stream, 'multi.ref_adain.cond_out')!
	multi_patchify_f32_via_bf16(d_unp_f32, d_cond_f32, d_tmp_a, d_tmp_b, z_channels, enc_h, enc_w,
		stream, 'multi.ref_adain.repack_c')!
	if use_cfg {
		qp_h2d_f32(d_unp_f32, adj_u, stream, 'multi.ref_adain.uncond_out')!
		multi_patchify_f32_via_bf16(d_unp_f32, d_uncond_f32, d_tmp_a, d_tmp_b, z_channels, enc_h,
			enc_w, stream, 'multi.ref_adain.repack_u')!
	}
}

// invalidate_for_prompt_change clears cached residuals/derivatives when prompt_schedule
// switches prompts mid-stage while keeping step indices monotonic.
fn (mut tr MultiStepCacheTracker) invalidate_for_prompt_change() {
	tr.tea_state.has_prev = false
	tr.tea_state.has_residual = false
	tr.tea_state.accumulated_dist = 0.0
	tr.fb_state.prev_first_res = []f64{}
	tr.fb_state.cached_tail_res = []f64{}
	tr.fb_state.has_prev = false
	tr.fb_state.has_tail = false
	tr.fb_state.consecutive_hits = 0
	tr.taylor_valid_ord = -1
	tr.taylor_last_kf = -1
	tr.taylor_last_gap = 0
	tr.deep_state.cached_features = []f64{}
	tr.deep_state.cached_branch_depth = -1
	tr.deep_state.cached_at_step = -1
	tr.deep_state.has_cached = false
	tr.deep_state.invalidated = true
}

// multi_upload_f32_as_bf16_buf converts host f32 embeddings to BF16 and uploads to device.
fn multi_upload_f32_as_bf16_buf(name string, src []f32, rows int, cols int, stream cuda.Stream) !gpu_weights.GpuTensorBuf {
	mut t_bf16 := []u16{len: src.len}
	for i, fv in src {
		t_bf16[i] = gpu_weights.gfl_f32_to_bf16(fv)
	}
	t_bytes := core.checked_mul_u64(u64(t_bf16.len), u64(2))!
	if t_bytes == 0 {
		return error('generate_gpu: empty ${name} embeddings')
	}
	d_t := cuda.malloc_device(t_bytes)!
	multi_h2d_sync(d_t, t_bf16.data, t_bytes, stream, '${name}_h2d') or {
		cuda.free_device(d_t)
		return err
	}
	return gpu_weights.GpuTensorBuf{
		name:    name
		dev_ptr: d_t
		bytes:   t_bytes
		dtype:   'BF16'
		shape:   [i64(rows), i64(cols)]
	}
}

// multi_move_tensor_buf transfers GpuTensorBuf ownership through a value local so
// V copies *dst = *src instead of reassigning the local mut parameter pointer.
pub fn multi_move_tensor_buf(mut dst gpu_weights.GpuTensorBuf, mut src gpu_weights.GpuTensorBuf) {
	moved := gpu_weights.GpuTensorBuf{
		name:    src.name
		dev_ptr: src.dev_ptr
		bytes:   src.bytes
		dtype:   src.dtype
		shape:   src.shape.clone()
	}
	dst = moved
	src = gpu_weights.GpuTensorBuf{}
}

// multi_merge_clip_g_bufs concatenates CLIP-L and OpenCLIP-G hidden (and SD3.5 pooled)
// buffers on stream, freeing intermediate buffers only after stream synchronization.
pub fn multi_merge_clip_g_bufs(arch core.DiffusionArch, mut ctx_buf gpu_weights.GpuTensorBuf, mut pool_buf gpu_weights.GpuTensorBuf, mut gc gpu_weights.GpuTensorBuf, mut gp gpu_weights.GpuTensorBuf, clip_hidden int, clip_proj int, clip_g_hidden int, clip_g_proj int, ctx_len int, stream cuda.Stream) ! {
	if gc.dev_ptr == unsafe { nil } || gp.dev_ptr == unsafe { nil } {
		core.sync_stream_log(stream, 'multi_merge_clip_g.err_nil_g')
		multi_free_buf_opt(mut gc)
		multi_free_buf_opt(mut gp)
		return error('multi_merge_clip_g_bufs: OpenCLIP-G returned nil context or pooled buffer')
	}
	mut cat_ctx := multi_concat_hidden_cols_bf16(ctx_buf.dev_ptr, clip_hidden, gc.dev_ptr,
		clip_g_hidden, ctx_len, stream) or {
		core.sync_stream_log(stream, 'multi_merge_clip_g.err_ctx')
		multi_free_buf_opt(mut gc)
		multi_free_buf_opt(mut gp)
		return err
	}
	if arch == .sd35 {
		cat_pool := multi_concat_hidden_cols_bf16(pool_buf.dev_ptr, clip_proj, gp.dev_ptr,
			clip_g_proj, 1, stream) or {
			core.sync_stream_log(stream, 'multi_merge_clip_g.err_pool')
			multi_free_buf_opt(mut cat_ctx)
			multi_free_buf_opt(mut gc)
			multi_free_buf_opt(mut gp)
			return err
		}
		core.sync_stream_log(stream, 'multi_merge_clip_g.pool_free')
		multi_free_buf_opt(mut pool_buf)
		pool_buf = cat_pool
		multi_free_buf_opt(mut gp)
	} else {
		core.sync_stream_log(stream, 'multi_merge_clip_g.pool_swap')
		multi_free_buf_opt(mut pool_buf)
		multi_move_tensor_buf(mut pool_buf, mut gp)
	}
	core.sync_stream_log(stream, 'multi_merge_clip_g.ctx_free')
	multi_free_buf_opt(mut gc)
	multi_free_buf_opt(mut ctx_buf)
	ctx_buf = cat_ctx
}

// multi_merge_t5_bufs pads and row-concatenates CLIP+T5 buffers for SD3.5 or swaps in
// T5 embeddings for Flux.1, synchronizing before freeing replaced device buffers.
fn multi_merge_t5_bufs(arch core.DiffusionArch, mut ctx_buf gpu_weights.GpuTensorBuf, ctx_len int, mut t5_buf gpu_weights.GpuTensorBuf, t5_len int, t5_hidden int, stream cuda.Stream) !int {
	if arch == .sd35 && ctx_buf.dev_ptr != unsafe { nil } {
		clip_dim := if ctx_buf.shape.len >= 2 { int(ctx_buf.shape[1]) } else { 2048 }
		mut padded := multi_pad_hidden_cols_bf16(ctx_buf.dev_ptr, clip_dim, t5_hidden, ctx_len,
			stream) or {
			core.sync_stream_log(stream, 'multi_merge_t5.err_pad')
			multi_free_buf_opt(mut t5_buf)
			return err
		}
		joint := multi_concat_hidden_rows_bf16(padded.dev_ptr, ctx_len, t5_buf.dev_ptr, t5_len,
			t5_hidden, stream) or {
			core.sync_stream_log(stream, 'multi_merge_t5.err_joint')
			multi_free_buf_opt(mut padded)
			multi_free_buf_opt(mut t5_buf)
			return err
		}
		core.sync_stream_log(stream, 'multi_merge_t5.joint_free')
		multi_free_buf_opt(mut padded)
		multi_free_buf_opt(mut t5_buf)
		multi_free_buf_opt(mut ctx_buf)
		ctx_buf = joint
		return ctx_len + t5_len
	}
	core.sync_stream_log(stream, 'multi_merge_t5.swap_free')
	multi_free_buf_opt(mut ctx_buf)
	multi_move_tensor_buf(mut ctx_buf, mut t5_buf)
	return t5_len
}

// MultiArchPromptCacheEntry holds encoded device BF16 conditioning for one prompt string.
struct MultiArchPromptCacheEntry {
mut:
	ctx_buf  gpu_weights.GpuTensorBuf
	pool_buf gpu_weights.GpuTensorBuf
	ctx_len  int
}

// MultiArchPromptCache caches encoded device BF16 prompt conditioning per unique prompt
// string for prompt_schedule and regional_zones. Only pointers in owned_ptrs are freed.
pub struct MultiArchPromptCache {
pub mut:
	entries    map[string]MultiArchPromptCacheEntry
	owned_ptrs []voidptr
	hits       int
	misses     int
}

pub fn (mut c MultiArchPromptCache) seed_borrowed(prompt string, ctx_buf gpu_weights.GpuTensorBuf, pool_buf gpu_weights.GpuTensorBuf, ctx_len int) {
	c.entries[prompt] = MultiArchPromptCacheEntry{
		ctx_buf:  ctx_buf
		pool_buf: pool_buf
		ctx_len:  ctx_len
	}
}

fn (mut c MultiArchPromptCache) seed_owned_ctx_copy(prompt string, ctx_buf gpu_weights.GpuTensorBuf, pool_buf gpu_weights.GpuTensorBuf, ctx_len int, stream cuda.Stream) ! {
	if ctx_buf.dev_ptr == unsafe { nil } || ctx_buf.bytes == 0 {
		c.seed_borrowed(prompt, ctx_buf, pool_buf, ctx_len)
		return
	}
	d_copy := cuda.malloc_device(ctx_buf.bytes)!
	gpu_sd_flux.d2_check_rc(cuda.memcpy_async(d_copy, ctx_buf.dev_ptr, ctx_buf.bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'multi_prompt_cache.seed_copy') or {
		cuda.free_device(d_copy)
		return err
	}
	c.track_owned(d_copy)
	c.entries[prompt] = MultiArchPromptCacheEntry{
		ctx_buf:  gpu_weights.GpuTensorBuf{
			name:    ctx_buf.name
			dev_ptr: d_copy
			bytes:   ctx_buf.bytes
			dtype:   ctx_buf.dtype
			shape:   ctx_buf.shape.clone()
		}
		pool_buf: pool_buf
		ctx_len:  ctx_len
	}
}

pub fn (mut c MultiArchPromptCache) free_all(stream cuda.Stream) {
	if c.owned_ptrs.len > 0 && stream != unsafe { nil } {
		core.sync_stream_log(stream, 'MultiArchPromptCache.free_all')
	}
	for ptr in c.owned_ptrs {
		if ptr != unsafe { nil } {
			cuda.free_device(ptr)
		}
	}
	c.owned_ptrs.clear()
	c.entries.clear()
}

fn (mut c MultiArchPromptCache) track_owned(ptr voidptr) {
	if ptr != unsafe { nil } {
		c.owned_ptrs << ptr
	}
}

// multi_encode_prompt_for_arch encodes a prompt string using the runtime's loaded
// text-encoder weights and tokenizers, matching generate_gpu_full's layout contract.
fn (mut rt GpuMultiArchRuntime) multi_encode_prompt_for_arch(prompt string, emb_patch &core.PromptEmbeddingPatch, gen_cfg &GpuMultiArchGenerateConfig, clip_cfg &cpu_arch_te.ClipEncoderConfig, clip_l_pfx string, use_bundled_te bool, clip_skip int, clip_tok &tokenizer.BpeTokenizer, has_clip_tok bool, cutoff &core.AttributeCutoff) !(gpu_weights.GpuTensorBuf, gpu_weights.GpuTensorBuf, int) {
	d_nf := unsafe { &int(rt.d_nonfinite) }
	mut ctx_buf := gpu_weights.GpuTensorBuf{}
	mut pool_buf := gpu_weights.GpuTensorBuf{}
	mut ctx_len := 0
	mut committed := false
	defer {
		if !committed {
			core.sync_stream_log(rt.stream, 'multi_encode_prompt_for_arch.err_cleanup')
			multi_free_buf_opt(mut ctx_buf)
			multi_free_buf_opt(mut pool_buf)
		}
	}
	if rt.arch == .flux3_klein {
		taps := if gen_cfg.qwen_tap_layers.len > 0 {
			gen_cfg.qwen_tap_layers
		} else {
			flux3_klein_default_tap_layers.clone()
		}
		if !multi_has_weights(rt.te_weights) || !rt.has_qwen_te_cfg || !rt.has_qwen_tok {
			if gen_cfg.qwen3_te != unsafe { nil } {
				return error('generate_gpu: prompt_schedule/regional_zones with qwen3_te require loaded rt.te_weights, qwen_te_cfg, and qwen_tok')
			}
			return error('generate_gpu: prompt_schedule/regional_zones for flux3_klein require loaded Qwen3 text_encoder and tokenizer')
		}
		q_ids, q_drop, q_res := gpu_qwen.qte_tokenize_prompt_with_drop_ex(&rt.qwen_tok, prompt, emb_patch,
			rt.qwen_te_cfg.vocab_size, false)!
		t_buf, t_seq := gpu_qwen.gpu_qwen_encode_tokens_tapped_device(mut rt.te_weights, &rt.qwen_te_cfg,
			q_ids, emb_patch, q_res, q_drop, taps, d_nf, rt.stream)!
		ctx_buf = t_buf
		ctx_len = t_seq
	} else {
		if rt.arch == .flux1 && (!has_clip_tok || !rt.has_t5_tok) {
			return error('generate_gpu: prompt_schedule/regional_zones for flux1 require both CLIP and T5 tokenizers')
		}
		need_clip := rt.arch != .flux1 || has_clip_tok
		if need_clip {
			if !has_clip_tok {
				return error('generate_gpu: prompt_schedule/regional_zones require a loaded CLIP tokenizer for ${rt.arch.str()}')
			}
			clip_ids := multi_tokenize_clip_ids(clip_tok, prompt, clip_cfg, emb_patch)!
			use_penult := rt.arch.uses_penultimate_clip()
			clip_l_need_pooled := rt.arch != .sd15 && rt.arch != .sdxl
			pc, pp := if use_bundled_te {
				gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.backbone_weights, clip_cfg, clip_ids,
					emb_patch, clip_l_pfx, clip_skip, use_penult, clip_l_need_pooled, d_nf,
					rt.stream)!
			} else {
				gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.te_weights, clip_cfg, clip_ids, emb_patch,
					clip_l_pfx, clip_skip, use_penult, clip_l_need_pooled, d_nf, rt.stream)!
			}
			ctx_buf = pc
			pool_buf = pp
			ctx_len = clip_ids.len
			has_clip_g := if use_bundled_te {
				'clip_g.text_model.embeddings.token_embedding.weight' in rt.backbone_weights.dense_tensors
			} else {
				'clip_g.text_model.embeddings.token_embedding.weight' in rt.te_weights.dense_tensors
			}
			if rt.arch == .sd35 && !has_clip_g {
				return error('generate_gpu: sd35 requires OpenCLIP-G text encoder weights (clip_g.*)')
			}
			if (rt.arch == .sdxl || rt.arch == .sd35) && has_clip_g {
				clip_g_cfg := cpu_arch_te.clip_g_config()
				clip_g_ids := multi_tokenize_clip_ids(clip_tok, prompt, &clip_g_cfg, emb_patch)!
				mut gc, mut gp := if use_bundled_te {
					gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.backbone_weights, &clip_g_cfg, clip_g_ids,
						emb_patch, 'clip_g', clip_skip, true, true, d_nf, rt.stream)!
				} else {
					gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.te_weights, &clip_g_cfg, clip_g_ids,
						emb_patch, 'clip_g', clip_skip, true, true, d_nf, rt.stream)!
				}
				multi_merge_clip_g_bufs(rt.arch, mut ctx_buf, mut pool_buf, mut gc, mut gp,
					clip_cfg.hidden_size, clip_cfg.projection_dim, clip_g_cfg.hidden_size,
					clip_g_cfg.projection_dim, ctx_len, rt.stream)!
			}
		}
		if (rt.arch == .flux1 || rt.arch == .sd35) && rt.has_t5_tok {
			t5_cfg := gen_cfg.t5_cfg or { cpu_arch_te.t5_xxl_config() }
			t5_ids := multi_tokenize_t5_ids(&rt.t5_tok, prompt, &t5_cfg, emb_patch)!
			mut t5_buf := if multi_has_weights(rt.te2_weights) {
				gpu_sd_flux.gpu_t5_encode_prompt(mut rt.te2_weights, &t5_cfg, t5_ids, emb_patch,
					gen_cfg.t5_prefix, d_nf, rt.stream)!
			} else {
				gpu_sd_flux.gpu_t5_encode_prompt(mut rt.te_weights, &t5_cfg, t5_ids, emb_patch,
					gen_cfg.t5_prefix, d_nf, rt.stream)!
			}
			ctx_len = multi_merge_t5_bufs(rt.arch, mut ctx_buf, ctx_len, mut t5_buf, t5_ids.len,
				t5_cfg.hidden_size, rt.stream)!
		}
	}
	if ctx_buf.dev_ptr == unsafe { nil } {
		return error('generate_gpu: failed to encode prompt for ${rt.arch.str()}')
	}
	ctx_buf, _ = multi_apply_attribute_cutoff_buf(prompt, ctx_buf, cutoff, rt.stream)!
	committed = true
	return ctx_buf, pool_buf, ctx_len
}

pub fn (mut c MultiArchPromptCache) get_or_encode(mut rt GpuMultiArchRuntime, prompt string, emb_patch &core.PromptEmbeddingPatch, gen_cfg &GpuMultiArchGenerateConfig, clip_cfg &cpu_arch_te.ClipEncoderConfig, clip_l_pfx string, use_bundled_te bool, clip_skip int, clip_tok &tokenizer.BpeTokenizer, has_clip_tok bool, cutoff &core.AttributeCutoff) !MultiArchPromptCacheEntry {
	if existing := c.entries[prompt] {
		c.hits++
		return existing
	}
	if rt.arch == .flux3_klein && gen_cfg.qwen3_te != unsafe { nil }
		&& (!multi_has_weights(rt.te_weights) || !rt.has_qwen_te_cfg || !rt.has_qwen_tok) {
		return error('generate_gpu: prompt_schedule/regional_zones with qwen3_te require loaded rt.te_weights, qwen_te_cfg, and qwen_tok')
	}
	c.misses++
	ctx_buf, pool_buf, ctx_len := rt.multi_encode_prompt_for_arch(prompt, emb_patch, gen_cfg,
		clip_cfg, clip_l_pfx, use_bundled_te, clip_skip, clip_tok, has_clip_tok, cutoff)!
	c.track_owned(ctx_buf.dev_ptr)
	c.track_owned(pool_buf.dev_ptr)
	entry := MultiArchPromptCacheEntry{
		ctx_buf:  ctx_buf
		pool_buf: pool_buf
		ctx_len:  ctx_len
	}
	c.entries[prompt] = entry
	return entry
}

// multi_dispatch_backbone_single executes a single bsz=1 backbone forward pass with
// text-KV reuse and optional mid-depth PAG perturbation across all supported arches.
fn (mut rt GpuMultiArchRuntime) multi_dispatch_backbone_single(d_lat_bf16 voidptr, lat_w int, lat_h int, sigma f32, sigma_next f32, guidance f32, d_ctx voidptr, ctx_len int, d_pooled voidptr, d_out_bf16 voidptr, step_frac f32, control_units []core.ControlNetUnit, ctrl_ptrs []voidptr, gen_cfg &GpuMultiArchGenerateConfig, spectral_balance core.SpectralBalanceConfig, tome_ratio f32, pag_perturb_mid bool, mut flux_scratch gpu_sd_flux.FluxScratch, flux_kv &gpu_sd_flux.GpuFluxTextKvCache, sd35_kv &gpu_sd_flux.GpuSd35TextKvCache, unet_cross_kv &gpu_sd_flux.GpuUnetCrossKvCache) ! {
	d_nf := unsafe { &int(rt.d_nonfinite) }
	match rt.arch {
		.sd35 {
			cfg := gen_cfg.sd35_cfg or { cpu_arch.sd35_large_config() }
			rt.fwd_arena.reset()
			gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut rt.backbone_weights, mut rt.fwd_arena,
				&gpu_sd_flux.GpuSd35ForwardParams{
					d_latent:        d_lat_bf16
					width:           lat_w
					height:          lat_h
					sigma:           sigma
					d_context:       d_ctx
					txt_len:         ctx_len
					d_pooled:        d_pooled
					d_out_vel:       d_out_bf16
					step_frac:       step_frac
					loras_by_key:    gen_cfg.loras_by_key
					control_units:   control_units
					control_maps:    ctrl_ptrs
					controlnets:     gen_cfg.sd35_controlnets
					d_nonfinite:     d_nf
					pag_perturb_mid: pag_perturb_mid
					text_kv:         sd35_kv
				}, rt.stream)!
		}
		.sdxl, .sd15 {
			cfg := gen_cfg.unet_cfg or { cpu_arch.build_arch_unet_config(rt.arch)! }
			rt.fwd_arena.reset()
			gpu_sd_flux.gpu_unet_sd_forward_with_scope(&cfg, mut rt.backbone_weights, mut rt.fwd_arena,
				&gpu_sd_flux.GpuSdUnetForwardParams{
					d_latent:         d_lat_bf16
					width:            lat_w
					height:           lat_h
					sigma:            sigma
					d_context:        d_ctx
					ctx_len:          ctx_len
					d_pooled:         d_pooled
					micro_cond:       gen_cfg.micro_cond
					d_out_eps:        d_out_bf16
					step_frac:        step_frac
					loras_by_key:     gen_cfg.loras_by_key
					control_units:    control_units
					control_hints:    ctrl_ptrs
					hint_h:           gen_cfg.hint_h
					hint_w:           gen_cfg.hint_w
					controlnets:      gen_cfg.unet_controlnets
					cross_kv:         unet_cross_kv
					d_nonfinite:      d_nf
					pag_perturb_mid:  pag_perturb_mid
					spectral_balance: spectral_balance
					tome_ratio:       tome_ratio
				}, rt.stream)!
		}
		.flux3_klein {
			cfg := gen_cfg.flux3_cfg or { cpu_arch.flux3_klein_default_config() }
			out_buf := gpu_sd_flux.gpu_flux3_klein_forward_into_ex(mut rt.backbone_weights, &cfg, mut flux_scratch,
				d_lat_bf16, lat_h, lat_w, d_ctx, ctx_len, sigma, sigma_next, gen_cfg.loras_by_key,
				pag_perturb_mid, d_out_bf16, d_nf, rt.stream)!
			if out_buf.dev_ptr == unsafe { nil } {
				return error('gpu_flux3_klein_forward_into_ex returned nil output buffer')
			}
		}
		.flux1, .flux2 {
			cfg := gen_cfg.flux_cfg or { cpu_arch.build_arch_flux_config(rt.arch, false)! }
			out_buf := gpu_sd_flux.gpu_flux_forward_core(mut rt.backbone_weights, &cfg, mut flux_scratch, 1,
				pag_perturb_mid, false, flux_kv, unsafe { nil }, d_lat_bf16, lat_h, lat_w, d_ctx,
				unsafe { nil }, ctx_len, d_pooled, unsafe { nil }, sigma, guidance,
				unsafe { nil }, unsafe { nil }, gen_cfg.loras_by_key, d_out_bf16, unsafe { nil },
				unsafe { nil }, unsafe { nil }, d_nf, rt.stream)!
			if out_buf.dev_ptr == unsafe { nil } {
				return error('gpu_flux_forward_core returned nil output buffer')
			}
		}
		else {
			return error('generate_gpu: unsupported architecture ${rt.arch.str()}')
		}
	}
}

// MultiArchWarmupState tracks per-stage eager warmup before CUDA Step Graph capture.
struct MultiArchWarmupState {
mut:
	flux_bsz2 bool
	sd35_bsz2 bool
	unet_bsz1 bool
}

// multi_apply_regional_zones_device evaluates each zone prompt and blends predictions
// into d_cond_f32 via the canonical qp_apply_regional_zones_f32 helper (Rule 27).
fn (mut rt GpuMultiArchRuntime) multi_apply_regional_zones_device(d_lat_bf16 voidptr, lat_w int, lat_h int, lat_ch int, lat_n int, sigma f32, sigma_next f32, guidance f32, step_frac f32, d_cond_f32 voidptr, d_zone_bf16 voidptr, d_zone_f32 voidptr, zones []core.PromptZone, zone_entries []MultiArchPromptCacheEntry, control_units []core.ControlNetUnit, ctrl_ptrs []voidptr, gen_cfg &GpuMultiArchGenerateConfig, spectral_balance core.SpectralBalanceConfig, tome_ratio f32, mut flux_scratch gpu_sd_flux.FluxScratch, flux_kv &gpu_sd_flux.GpuFluxTextKvCache, sd35_kv &gpu_sd_flux.GpuSd35TextKvCache) ! {
	if zones.len == 0 {
		return
	}
	base_cond_h := qp_d2h_f32(d_cond_f32, lat_n, rt.stream, 'multi.regional.base')!
	mut zone_preds := [][]f32{cap: zone_entries.len}
	for zi, ze in zone_entries {
		rt.multi_dispatch_backbone_single(d_lat_bf16, lat_w, lat_h, sigma, sigma_next, guidance,
			ze.ctx_buf.dev_ptr, ze.ctx_len, ze.pool_buf.dev_ptr, d_zone_bf16, step_frac,
			control_units, ctrl_ptrs, gen_cfg, spectral_balance, tome_ratio, false,
			mut flux_scratch, flux_kv, sd35_kv, unsafe { nil })!
		gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_zone_bf16, d_zone_f32, i64(lat_n), 0, rt.stream),
			'multi.regional.cast.${zi}')!
		zone_preds << qp_d2h_f32(d_zone_f32, lat_n, rt.stream, 'multi.regional.zone.${zi}')!
	}
	blended := qp_apply_regional_zones_f32(base_cond_h, zone_preds, zones, lat_ch, lat_h, lat_w)!
	qp_h2d_f32(d_cond_f32, blended, rt.stream, 'multi.regional.out')!
}

// multi_dispatch_backbone_step runs the cond (and optional uncond CFG) backbone forward
// step, selecting batched bsz=2 CFG, text-KV caches, and CUDA Step Graph replay when eligible.
fn (mut rt GpuMultiArchRuntime) multi_dispatch_backbone_step(d_lat_bf16 voidptr, lat_w int, lat_h int, sigma f32, sigma_next f32, guidance f32, d_pos_ctx voidptr, pos_ctx_len int, d_pos_pool voidptr, d_neg_ctx voidptr, neg_ctx_len int, d_neg_pool voidptr, d_cond_bf16 voidptr, d_uncond_bf16 voidptr, need_cfg bool, step_frac f32, sampler core.SamplerKind, control_units []core.ControlNetUnit, ctrl_ptrs []voidptr, gen_cfg &GpuMultiArchGenerateConfig, plan &core.WorkflowPlan, has_prompt_switch bool, use_regional bool, use_ref_adain bool, use_pag bool, allow_graph bool, mut warmup MultiArchWarmupState, mut flux_scratch gpu_sd_flux.FluxScratch, flux_kv_cond &gpu_sd_flux.GpuFluxTextKvCache, flux_kv_uncond &gpu_sd_flux.GpuFluxTextKvCache, mut flux_graph gpu_sd_flux.GpuFluxStepGraph, sd35_kv_cond &gpu_sd_flux.GpuSd35TextKvCache, sd35_kv_uncond &gpu_sd_flux.GpuSd35TextKvCache, mut sd35_graph gpu_sd_flux.GpuSd35StepGraph, unet_kv_pos &gpu_sd_flux.GpuUnetCrossKvCache, unet_kv_neg &gpu_sd_flux.GpuUnetCrossKvCache, mut unet_graph gpu_sd_flux.GpuUnetStepGraph) ! {
	d_nf := unsafe { &int(rt.d_nonfinite) }
	has_ctrl := multi_has_active_controlnet(control_units)
	match rt.arch {
		.flux1, .flux2 {
			cfg := gen_cfg.flux_cfg or { cpu_arch.build_arch_flux_config(rt.arch, false)! }
			if need_cfg {
				warm_bsz := if warmup.flux_bsz2 { 2 } else { 0 }
				if multi_is_flux_graph_replayable(true, has_prompt_switch, use_regional,
					use_ref_adain, has_ctrl, pos_ctx_len, neg_ctx_len, use_pag, sampler,
					plan.cache_mode, allow_graph, warm_bsz) {
					gpu_sd_flux.gpu_flux_graph_step(mut flux_graph, mut rt.backbone_weights, &cfg,
						mut flux_scratch, 2, false, flux_kv_cond, flux_kv_uncond, d_lat_bf16,
						lat_h, lat_w, d_pos_ctx, d_neg_ctx, pos_ctx_len, d_pos_pool, d_neg_pool,
						sigma, guidance, gen_cfg.loras_by_key, d_cond_bf16, d_uncond_bf16, d_nf,
						rt.stream)!
					return
				}
				gpu_sd_flux.gpu_flux_forward_cfg_batched(mut rt.backbone_weights, &cfg, mut flux_scratch,
					flux_kv_cond, flux_kv_uncond, d_lat_bf16, lat_h, lat_w, d_pos_ctx,
					pos_ctx_len, d_pos_pool, d_neg_ctx, neg_ctx_len, d_neg_pool, sigma, guidance,
					false, gen_cfg.loras_by_key, d_cond_bf16, d_uncond_bf16, d_nf, rt.stream)!
				if pos_ctx_len == neg_ctx_len && !has_prompt_switch {
					warmup.flux_bsz2 = true
				}
				return
			}
			out_buf := gpu_sd_flux.gpu_flux_forward_core(mut rt.backbone_weights, &cfg, mut flux_scratch, 1, false,
				false, flux_kv_cond, unsafe { nil }, d_lat_bf16, lat_h, lat_w, d_pos_ctx,
				unsafe { nil }, pos_ctx_len, d_pos_pool, unsafe { nil }, sigma, guidance,
				unsafe { nil }, unsafe { nil }, gen_cfg.loras_by_key, d_cond_bf16, unsafe { nil },
				unsafe { nil }, unsafe { nil }, d_nf, rt.stream)!
			if out_buf.dev_ptr == unsafe { nil } {
				return error('gpu_flux_forward_core returned nil output buffer')
			}
		}
		.sd35 {
			cfg := gen_cfg.sd35_cfg or { cpu_arch.sd35_large_config() }
			params_cond := gpu_sd_flux.GpuSd35ForwardParams{
				d_latent:        d_lat_bf16
				width:           lat_w
				height:          lat_h
				sigma:           sigma
				d_context:       d_pos_ctx
				txt_len:         pos_ctx_len
				d_pooled:        d_pos_pool
				d_out_vel:       d_cond_bf16
				step_frac:       step_frac
				loras_by_key:    gen_cfg.loras_by_key
				control_units:   control_units
				control_maps:    ctrl_ptrs
				controlnets:     gen_cfg.sd35_controlnets
				d_nonfinite:     d_nf
				pag_perturb_mid: false
				text_kv:         sd35_kv_cond
			}
			if need_cfg && control_units.len == 0 {
				warm_bsz := if warmup.sd35_bsz2 { 2 } else { 0 }
				if multi_is_sd35_graph_replayable(true, has_prompt_switch, use_regional,
					use_ref_adain, control_units.len, pos_ctx_len, neg_ctx_len, use_pag, sampler,
					plan.cache_mode, allow_graph, warm_bsz) {
					gpu_sd_flux.gpu_sd35_graph_step(mut sd35_graph, &cfg, mut rt.backbone_weights,
						mut rt.fwd_arena, 2, &params_cond, d_neg_ctx, d_neg_pool, d_uncond_bf16,
						sd35_kv_uncond, rt.stream)!
					return
				}
				rt.fwd_arena.reset()
				gpu_sd_flux.gpu_sd35_forward_cfg_batched(&cfg, mut rt.backbone_weights, mut rt.fwd_arena,
					&params_cond, d_neg_ctx, neg_ctx_len, d_neg_pool, d_uncond_bf16,
					sd35_kv_uncond, rt.stream)!
				if pos_ctx_len == neg_ctx_len && !has_prompt_switch {
					warmup.sd35_bsz2 = true
				}
				return
			}
			rt.fwd_arena.reset()
			gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut rt.backbone_weights, mut rt.fwd_arena,
				&params_cond, rt.stream)!
			if need_cfg {
				rt.fwd_arena.reset()
				gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut rt.backbone_weights, mut rt.fwd_arena,
					&gpu_sd_flux.GpuSd35ForwardParams{
						...params_cond
						d_context: d_neg_ctx
						txt_len:   neg_ctx_len
						d_pooled:  d_neg_pool
						d_out_vel: d_uncond_bf16
						text_kv:   sd35_kv_uncond
					}, rt.stream)!
			}
		}
		.sdxl, .sd15 {
			cfg := gen_cfg.unet_cfg or { cpu_arch.build_arch_unet_config(rt.arch)! }
			if multi_is_unet_cfg_batched_eligible(need_cfg, has_prompt_switch, use_regional,
				use_ref_adain) {
				rt.fwd_arena.reset()
				gpu_sd_flux.gpu_unet_forward_cfg_batched(&cfg, mut rt.backbone_weights, mut rt.fwd_arena,
					&gpu_sd_flux.GpuSdUnetCfgBatchedParams{
						d_latent:         d_lat_bf16
						width:            lat_w
						height:           lat_h
						sigma:            sigma
						d_pos_ctx:        d_pos_ctx
						pos_ctx_len:      pos_ctx_len
						d_pos_pool:       d_pos_pool
						d_neg_ctx:        d_neg_ctx
						neg_ctx_len:      neg_ctx_len
						d_neg_pool:       d_neg_pool
						micro_cond:       gen_cfg.micro_cond
						d_out_pos:        d_cond_bf16
						d_out_neg:        d_uncond_bf16
						step_frac:        step_frac
						loras_by_key:     gen_cfg.loras_by_key
						control_units:    control_units
						control_hints:    ctrl_ptrs
						hint_h:           gen_cfg.hint_h
						hint_w:           gen_cfg.hint_w
						controlnets:      gen_cfg.unet_controlnets
						cross_kv_pos:     unet_kv_pos
						cross_kv_neg:     unet_kv_neg
						d_nonfinite:      d_nf
						pag_perturb_mid:  false
						spectral_balance: plan.spectral_balance
						tome_ratio:       plan.token_merge_ratio
					}, rt.stream)!
				return
			}
			eff_kv_pos := if has_prompt_switch || use_regional {
				unsafe { &gpu_sd_flux.GpuUnetCrossKvCache(nil) }
			} else {
				unet_kv_pos
			}
			params_pos := gpu_sd_flux.GpuSdUnetForwardParams{
				d_latent:         d_lat_bf16
				width:            lat_w
				height:           lat_h
				sigma:            sigma
				d_context:        d_pos_ctx
				ctx_len:          pos_ctx_len
				d_pooled:         d_pos_pool
				micro_cond:       gen_cfg.micro_cond
				d_out_eps:        d_cond_bf16
				step_frac:        step_frac
				loras_by_key:     gen_cfg.loras_by_key
				control_units:    control_units
				control_hints:    ctrl_ptrs
				hint_h:           gen_cfg.hint_h
				hint_w:           gen_cfg.hint_w
				controlnets:      gen_cfg.unet_controlnets
				cross_kv:         eff_kv_pos
				d_nonfinite:      d_nf
				pag_perturb_mid:  false
				spectral_balance: plan.spectral_balance
				tome_ratio:       plan.token_merge_ratio
			}
			if !need_cfg && multi_is_unet_graph_replayable(false, has_prompt_switch, use_regional,
				use_ref_adain, control_units.len, plan.token_merge_ratio, use_pag, sampler,
				plan.cache_mode, allow_graph, warmup.unet_bsz1) {
				gpu_sd_flux.gpu_unet_graph_step(mut unet_graph, &cfg, mut rt.backbone_weights,
					mut rt.fwd_arena, &params_pos, rt.stream)!
				return
			}
			rt.fwd_arena.reset()
			gpu_sd_flux.gpu_unet_sd_forward_with_scope(&cfg, mut rt.backbone_weights, mut rt.fwd_arena,
				&params_pos, rt.stream)!
			if !need_cfg && control_units.len == 0 && plan.token_merge_ratio == f32(0.0)
				&& !has_prompt_switch && !use_regional {
				warmup.unet_bsz1 = true
			}
			if need_cfg {
				eff_kv_neg := if use_regional {
					unsafe { &gpu_sd_flux.GpuUnetCrossKvCache(nil) }
				} else {
					unet_kv_neg
				}
				rt.fwd_arena.reset()
				gpu_sd_flux.gpu_unet_sd_forward_with_scope(&cfg, mut rt.backbone_weights, mut rt.fwd_arena,
					&gpu_sd_flux.GpuSdUnetForwardParams{
						...params_pos
						d_context: d_neg_ctx
						ctx_len:   neg_ctx_len
						d_pooled:  d_neg_pool
						d_out_eps: d_uncond_bf16
						cross_kv:  eff_kv_neg
					}, rt.stream)!
			}
		}
		.flux3_klein {
			cfg := gen_cfg.flux3_cfg or { cpu_arch.flux3_klein_default_config() }
			_ = gpu_sd_flux.gpu_flux3_klein_forward_into(mut rt.backbone_weights, &cfg, mut flux_scratch,
				d_lat_bf16, lat_h, lat_w, d_pos_ctx, pos_ctx_len, sigma, sigma_next,
				gen_cfg.loras_by_key, d_cond_bf16, d_nf, rt.stream)!
			if need_cfg {
				_ = gpu_sd_flux.gpu_flux3_klein_forward_into(mut rt.backbone_weights, &cfg, mut flux_scratch,
					d_lat_bf16, lat_h, lat_w, d_neg_ctx, neg_ctx_len, sigma, sigma_next,
					gen_cfg.loras_by_key, d_uncond_bf16, d_nf, rt.stream)!
			}
		}
		else {
			return error('generate_gpu: unsupported architecture ${rt.arch.str()}')
		}
	}
}
