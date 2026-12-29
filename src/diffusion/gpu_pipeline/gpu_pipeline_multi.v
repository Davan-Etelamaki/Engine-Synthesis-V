module gpu_pipeline

import cuda
import math
import os
import tokenizer
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_qwen
import diffusion.gpu_sd_flux
import diffusion.gpu_weights
import diffusion.guidance as diff_guidance
import diffusion.imaging

// GpuMultiArchRuntime holds device-resident weights, stream, and finite counter
// shared across stateless calls for FLUX.3 Klein, Flux.1/2, SD3.5, SDXL, and SD1.5.
pub struct GpuMultiArchRuntime {
pub mut:
	arch               core.DiffusionArch
	model_path         string
	te_dir             string
	backbone_weights   &gpu_weights.GpuModelWeights = unsafe { nil }
	te_weights         &gpu_weights.GpuModelWeights = unsafe { nil }
	te2_weights        &gpu_weights.GpuModelWeights = unsafe { nil }
	vae_weights        &gpu_weights.GpuModelWeights = unsafe { nil }
	controlnet_weights &gpu_weights.GpuModelWeights = unsafe { nil }
	stream             cuda.Stream
	has_stream         bool
	d_nonfinite        voidptr
	fwd_arena          gpu_weights.GpuBufScope
	clip_bpe           tokenizer.BpeTokenizer
	has_clip_bpe       bool
	t5_tok             tokenizer.UnigramTokenizer
	has_t5_tok         bool
	qwen_te_cfg        cpu_arch_te.QwenTextEncoderConfig
	has_qwen_te_cfg    bool
	qwen_tok           tokenizer.BpeTokenizer
	has_qwen_tok       bool
	cancel_check       fn () bool    = unsafe { nil }
	progress_cb        fn (int, int) = unsafe { nil }
	preview_cb         fn (string)   = unsafe { nil }
	preview_interval   int           = 4
}

// bridge_step_progress_cb adapts the engine's (active, step, total, eta) progress
// callback to the GPU pipeline's (step, total) per-step callback.
pub fn bridge_step_progress_cb(cb fn (bool, int, int, f64)) fn (int, int) {
	if cb == unsafe { nil } {
		return unsafe { nil }
	}
	return fn [cb] (step int, total int) {
		cb(true, step, total, 0.0)
	}
}

// set_run_callbacks installs or clears per-request preview, cancel, and progress callbacks.
pub fn (mut rt GpuMultiArchRuntime) set_run_callbacks(preview_cb fn (string), cancel_check fn () bool, progress_cb fn (int, int)) {
	rt.set_preview_callback(preview_cb, if preview_cb != unsafe { nil } { 4 } else { 0 })
	rt.cancel_check = cancel_check
	rt.progress_cb = progress_cb
}

// GpuMultiArchGenerateConfig supplies architecture configs, tokenized prompt IDs,
// LoRA routing, and real ControlNet bundles for full-graph GPU generation.
pub struct GpuMultiArchGenerateConfig {
pub:
	clip_l_cfg           ?cpu_arch_te.ClipEncoderConfig
	t5_cfg               ?cpu_arch_te.T5EncoderConfig
	vae_cfg              ?cpu_arch.VaeKlConfig
	flux3_cfg            ?cpu_arch.Flux3KleinConfig
	flux_cfg             ?cpu_arch.FluxConfig
	sd35_cfg             ?cpu_arch.Sd35Config
	unet_cfg             ?cpu_arch.SdUnetConfig
	clip_prefix          string
	t5_prefix            string
	clip_bpe_path        string
	pos_clip_ids         []int
	neg_clip_ids         []int
	pos_t5_ids           []int
	neg_t5_ids           []int
	micro_cond           cpu_arch.SdxlMicroCond
	loras_flat           []gpu_weights.GpuLoraAdapter
	loras_by_key         map[string][]gpu_weights.GpuLoraAdapter
	sd35_controlnets     []gpu_sd_flux.GpuSd35ControlNet
	unet_controlnets     []gpu_sd_flux.GpuClassicControlNet
	control_hints        [][]f32
	hint_h               int
	hint_w               int
	pred_type            core.PredictionType = .flow
	is_distilled         bool
	qwen3_te             &cpu_arch_te.QwenTextEncoder = unsafe { nil }
	pos_qwen_ids         []int
	neg_qwen_ids         []int
	qwen_tap_layers      []int
	t2i_adapter          &cpu_arch_te.SpatialHintAdapter = unsafe { nil }
	t2i_hint             []f32
	t2i_hint_h           int
	t2i_hint_w           int
	t2i_features         [][]f32
	t2i_scale            f32                     = 1.0
	ip_encoder           &cpu_arch_te.VisualEncoderWeights   = unsafe { nil }
	ip_adapter           &cpu_arch_te.VisualConditionAdapter = unsafe { nil }
	ip_image             []f32
	ip_layer_idx         int
	ip_q                 []f32
	ip_k_txt             []f32
	ip_v_txt             []f32
	ip_q_len             int
	ip_txt_len           int
	ip_num_heads         int
	ip_head_dim          int
	ip_scale             f32
	control_rank         &cpu_arch_te.ControlRankAdapter    = unsafe { nil }
	control_rank_cached  &gpu_weights.ControlRankGpuWeights = unsafe { nil }
	control_rank_keys    []string
	control_rank_xs      [][]f32
	control_rank_bases   [][]f32
	control_rank_rows    []int
	control_rank_in_dims []int
	control_rank_outs    []int
	control_rank_scale   f32 = 1.0
}

struct GpuOptionalAdapterOutputs {
	t2i_features      [][]f32
	ip_attn_out       []f32
	control_rank_outs [][]f32
}

// apply_optional_gpu_adapters executes any attached GPU T2I, IP, or Control-LoRA
// adapters against real caller-supplied tensors (zero overhead when all adapter
// pointers are nil; fail-fast on missing or mismatched inputs).
fn (mut rt GpuMultiArchRuntime) apply_optional_gpu_adapters(gen_cfg &GpuMultiArchGenerateConfig, mut pos_ctx_buf gpu_weights.GpuTensorBuf, d_nf &int) !GpuOptionalAdapterOutputs {
	has_t2i := gen_cfg.t2i_adapter != unsafe { nil }
	has_ip := gen_cfg.ip_adapter != unsafe { nil } || gen_cfg.ip_encoder != unsafe { nil }
	has_cr := gen_cfg.control_rank != unsafe { nil }
	if !has_t2i && !has_ip && !has_cr {
		return GpuOptionalAdapterOutputs{}
	}
	mut t2i_out := [][]f32{}
	if has_t2i {
		if gen_cfg.t2i_hint.len == 0 || gen_cfg.t2i_hint_h <= 0 || gen_cfg.t2i_hint_w <= 0
			|| gen_cfg.t2i_features.len == 0 {
			return error('generate_gpu: t2i_adapter requires non-empty t2i_hint, valid dims, and t2i_features')
		}
		t2i_out = [][]f32{cap: gen_cfg.t2i_features.len}
		for fm in gen_cfg.t2i_features {
			t2i_out << fm.clone()
		}
		fmaps := gpu_weights.apply_t2i_adapter_gpu_bf16(gen_cfg.t2i_adapter, gen_cfg.t2i_hint, 1,
			gen_cfg.t2i_hint_h, gen_cfg.t2i_hint_w, mut t2i_out, gen_cfg.t2i_scale, d_nf,
			rt.stream)!
		for i, fm in fmaps {
			core.lora_assert_all_finite(fm.data, 'gpu_t2i_fmap[${i}]')!
			core.lora_assert_all_finite(t2i_out[i], 'gpu_t2i_features[${i}]')!
		}
	}
	mut ip_out := []f32{}
	if has_ip {
		if gen_cfg.ip_encoder == unsafe { nil } || gen_cfg.ip_adapter == unsafe { nil } {
			return error('generate_gpu: IP adapter requires both ip_encoder and ip_adapter')
		}
		if gen_cfg.ip_image.len == 0 || gen_cfg.ip_q.len == 0 || gen_cfg.ip_k_txt.len == 0
			|| gen_cfg.ip_v_txt.len == 0 || gen_cfg.ip_q_len <= 0 || gen_cfg.ip_txt_len <= 0
			|| gen_cfg.ip_num_heads <= 0 || gen_cfg.ip_head_dim <= 0 {
			return error('generate_gpu: ip_adapter requires real image, q, k_txt, v_txt, and positive dims')
		}
		ip_out = gpu_weights.apply_ip_adapter_gpu_bf16(gen_cfg.ip_encoder, gen_cfg.ip_adapter,
			gen_cfg.ip_image, gen_cfg.ip_layer_idx, gen_cfg.ip_q, gen_cfg.ip_k_txt,
			gen_cfg.ip_v_txt, gen_cfg.ip_q_len, gen_cfg.ip_txt_len, gen_cfg.ip_num_heads,
			gen_cfg.ip_head_dim, gen_cfg.ip_scale, d_nf, rt.stream)!
		core.lora_assert_all_finite(ip_out, 'gpu_ip_attn_out')!
		ip_dim := gen_cfg.ip_num_heads * gen_cfg.ip_head_dim
		if gen_cfg.ip_scale != 0.0 && pos_ctx_buf.dev_ptr != unsafe { nil }
			&& pos_ctx_buf.shape.len >= 2 && int(pos_ctx_buf.shape[0]) == gen_cfg.ip_q_len
			&& int(pos_ctx_buf.shape[1]) == ip_dim {
			mut ip_bf16 := []u16{len: ip_out.len}
			for i, fv in ip_out {
				ip_bf16[i] = gpu_weights.gfl_f32_to_bf16(fv)
			}
			ip_bytes := core.checked_mul_u64(u64(ip_bf16.len), u64(2))!
			d_ip := cuda.malloc_device(ip_bytes)!
			defer {
				core.sync_stream_log(rt.stream, 'apply_optional_gpu_adapters.d_ip')
				cuda.free_device(d_ip)
			}
			multi_h2d_sync(d_ip, ip_bf16.data, ip_bytes, rt.stream, 'gen.ip_adapter.h2d')!
			gpu_sd_flux.d2_check_rc(cuda.diff_add_bias_bf16(pos_ctx_buf.dev_ptr, d_ip, pos_ctx_buf.dev_ptr,
				gen_cfg.ip_q_len, ip_dim, 0, gen_cfg.ip_scale, rt.stream), 'gen.ip_adapter.add')!
		}
	}
	mut cr_outs := [][]f32{}
	if has_cr {
		n_keys := gen_cfg.control_rank_keys.len
		if n_keys == 0 || gen_cfg.control_rank_xs.len != n_keys
			|| gen_cfg.control_rank_bases.len != n_keys || gen_cfg.control_rank_rows.len != n_keys
			|| gen_cfg.control_rank_in_dims.len != n_keys || gen_cfg.control_rank_outs.len != n_keys {
			return error('generate_gpu: control_rank requires non-empty matching batch slices')
		}
		if n_keys == 1 {
			single := gpu_weights.apply_control_rank_gpu_bf16(gen_cfg.control_rank,
				gen_cfg.control_rank_cached, gen_cfg.control_rank_keys[0],
				gen_cfg.control_rank_xs[0], gen_cfg.control_rank_bases[0],
				gen_cfg.control_rank_rows[0], gen_cfg.control_rank_in_dims[0],
				gen_cfg.control_rank_outs[0], gen_cfg.control_rank_scale, d_nf, rt.stream)!
			cr_outs = [single]
		} else {
			cr_outs = gpu_weights.apply_control_rank_batch_gpu_bf16(gen_cfg.control_rank,
				gen_cfg.control_rank_keys, gen_cfg.control_rank_xs, gen_cfg.control_rank_bases,
				gen_cfg.control_rank_rows, gen_cfg.control_rank_in_dims,
				gen_cfg.control_rank_outs, gen_cfg.control_rank_scale, d_nf, rt.stream)!
		}
		for i, co in cr_outs {
			core.lora_assert_all_finite(co, 'gpu_control_rank_out[${i}]')!
		}
	}
	return GpuOptionalAdapterOutputs{
		t2i_features:      t2i_out
		ip_attn_out:       ip_out
		control_rank_outs: cr_outs
	}
}

// load_gpu_multi_runtime loads a multi-architecture diffusion runtime onto GPU
// for flux3_klein, flux1, flux2, sd35, sdxl, or sd15. Any failure rolls back VRAM.
pub fn load_gpu_multi_runtime(model_path string, text_encoder_dir string, arch core.DiffusionArch) !GpuMultiArchRuntime {
	if !is_multi_arch_supported(arch) {
		return error('load_gpu_multi_runtime: unsupported architecture ${arch.str()}')
	}
	resolved := resolve_multi_backbone_dir(model_path)!
	if !cuda.is_cuda_enabled() {
		return error('load_gpu_multi_runtime: CUDA is not enabled in this build')
	}
	stream := cuda.stream_create_non_blocking()
	if stream == unsafe { nil } {
		return error('load_gpu_multi_runtime: failed to create CUDA stream')
	}
	d_nf := cuda.malloc_device(u64(sizeof(int))) or {
		release_diffusion_stream(stream)
		return err
	}
	mut rt := GpuMultiArchRuntime{
		arch:        arch
		model_path:  resolved
		te_dir:      text_encoder_dir.trim_space()
		stream:      stream
		has_stream:  true
		d_nonfinite: d_nf
	}
	mut committed := false
	defer {
		if !committed {
			rt.free()
		}
	}
	if os.is_file(resolved) {
		mut bb_w := gpu_weights.load_gpu_singlefile_weights(resolved, rt.stream)!
		rt.backbone_weights = gpu_weights.box_gpu_weights(mut bb_w)
		if rt.backbone_weights.arch != arch {
			return error('load_gpu_multi_runtime: checkpoint arch ${rt.backbone_weights.arch.str()} != ${arch.str()}')
		}
		if arch == .sd15 || arch == .sdxl {
			gpu_sd_flux.canonicalize_ldm_gpu_weights(mut rt.backbone_weights, arch, rt.stream)!
		} else if arch == .sd35 {
			_ = gpu_sd_flux.canonicalize_sd35_gpu_weights(mut rt.backbone_weights)!
		} else if arch == .flux1 || arch == .flux2 {
			_ = gpu_sd_flux.strip_diffusion_model_prefix(mut rt.backbone_weights)!
		}
	} else {
		mut bb_w := load_gpu_component_weights(resolved, arch, rt.stream, true)!
		rt.backbone_weights = gpu_weights.box_gpu_weights(mut bb_w)
		if arch == .flux1 || arch == .flux2 {
			_ = gpu_sd_flux.strip_diffusion_model_prefix(mut rt.backbone_weights)!
		}
	}
	model_base := if os.is_dir(model_path.trim_space()) {
		model_path.trim_space()
	} else {
		os.dir(resolved)
	}
	tok, has_tok := try_load_multi_clip_bpe(rt.te_dir, model_base)
	if has_tok {
		rt.clip_bpe = tok
		rt.has_clip_bpe = true
	}
	if rt.te_dir.len > 0 {
		mut te_w := load_gpu_component_weights(rt.te_dir, arch, rt.stream, true)!
		rt.te_weights = gpu_weights.box_gpu_weights(mut te_w)
	}
	root_dir := model_path.trim_space()
	if os.is_dir(root_dir) {
		if arch == .flux1 {
			te2_dir := resolve_secondary_text_encoder_dir(root_dir)
			if !dir_has_te_component_files(te2_dir) {
				return error('load_gpu_multi_runtime: flux1 requires text_encoder_2 weights in ${te2_dir}')
			}
			mut te2_w := load_gpu_component_weights(te2_dir, arch, rt.stream, true)!
			rt.te2_weights = gpu_weights.box_gpu_weights(mut te2_w)
			t5_tok, has_t5 := try_load_multi_t5_unigram(root_dir)
			if has_t5 {
				rt.t5_tok = t5_tok
				rt.has_t5_tok = true
			}
		} else if arch == .flux3_klein {
			if rt.te_dir.len == 0 || !dir_has_te_component_files(rt.te_dir) {
				return error('load_gpu_multi_runtime: flux3_klein requires text_encoder weights in ${rt.te_dir}')
			}
			te_cfg_path := os.join_path(rt.te_dir, 'config.json')
			rt.qwen_te_cfg = if os.is_file(te_cfg_path) {
				cpu_arch_te.load_qwen_text_encoder_config_local(rt.te_dir, .exl3)!
			} else {
				cpu_arch_te.qwen_text_encoder_preset(.qwen3_vl_4b)
			}
			rt.has_qwen_te_cfg = true
			q_tok, has_q := try_load_multi_clip_bpe(rt.te_dir, root_dir)
			if has_q {
				rt.qwen_tok = q_tok
				rt.has_qwen_tok = true
			}
		}
		vae_dir := find_optional_subdir(root_dir, resolved, 'vae')
		if vae_dir.len > 0 {
			mut vae_w := load_gpu_component_weights(vae_dir, arch, rt.stream, true)!
			rt.vae_weights = gpu_weights.box_gpu_weights(mut vae_w)
		}
		cn_dir := find_optional_subdir(root_dir, resolved, 'controlnet')
		if cn_dir.len > 0 {
			mut cn_w := load_gpu_component_weights(cn_dir, arch, rt.stream, true)!
			rt.controlnet_weights = gpu_weights.box_gpu_weights(mut cn_w)
		}
	}
	committed = true
	return rt
}

// free releases all device-resident weight bundles, finite-check counter, and
// CUDA stream owned by rt. Safe to call multiple times (idempotent).
pub fn (mut rt GpuMultiArchRuntime) free() {
	if rt.has_stream && rt.stream != unsafe { nil } {
		core.sync_stream_log(rt.stream, 'GpuMultiArchRuntime.free')
	}
	rt.fwd_arena.free_all()
	rt.backbone_weights = unsafe { free_gpu_weights_slot(rt.backbone_weights) }
	rt.te_weights = unsafe { free_gpu_weights_slot(rt.te_weights) }
	rt.te2_weights = unsafe { free_gpu_weights_slot(rt.te2_weights) }
	rt.vae_weights = unsafe { free_gpu_weights_slot(rt.vae_weights) }
	rt.controlnet_weights = unsafe { free_gpu_weights_slot(rt.controlnet_weights) }
	if rt.d_nonfinite != unsafe { nil } {
		cuda.free_device(rt.d_nonfinite)
		rt.d_nonfinite = unsafe { nil }
	}
	if rt.has_stream {
		if rt.stream != unsafe { nil } {
			release_diffusion_stream(rt.stream)
			rt.stream = unsafe { nil }
		}
		rt.has_stream = false
	}
}

// has_clip_l_prefix reports whether w contains the canonical CLIP-L token embedding
// or any clip_l.* dense tensor or EXL3 layer key.
fn has_clip_l_prefix(w &gpu_weights.GpuModelWeights) bool {
	if w == unsafe { nil } {
		return false
	}
	if 'clip_l.text_model.embeddings.token_embedding.weight' in w.dense_tensors {
		return true
	}
	for k, _ in w.dense_tensors {
		if k.starts_with('clip_l.') {
			return true
		}
	}
	for k, _ in w.exl3_layers {
		if k.starts_with('clip_l.') {
			return true
		}
	}
	return false
}

// resolve_clip_l_prefix selects the CLIP-L key prefix for explicit caller overrides,
// bundled backbone TE weights, split single-file TE weights (clip_l.* moved into
// te_weights), or unprefixed standalone CLIP directories.
pub fn resolve_clip_l_prefix(gen_cfg_prefix string, te_weights &gpu_weights.GpuModelWeights, use_bundled_te bool) string {
	if gen_cfg_prefix.len > 0 {
		return gen_cfg_prefix
	}
	if use_bundled_te {
		return 'clip_l'
	}
	if has_clip_l_prefix(te_weights) {
		return 'clip_l'
	}
	return ''
}

// generate_gpu_full executes the 100% device-resident full-graph denoising loop
// for flux3_klein, flux1, flux2, sd35, sdxl, or sd15 using Lane D1/D2 real kernels.
pub fn (mut rt GpuMultiArchRuntime) generate_gpu_full(plan &core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, emb_patch &core.PromptEmbeddingPatch, gen_cfg &GpuMultiArchGenerateConfig) !core.EncodedImage {
	if !is_multi_arch_supported(rt.arch) {
		return error('generate_gpu: unsupported architecture ${rt.arch.str()}')
	}
	if !rt.has_stream || rt.stream == unsafe { nil } || rt.d_nonfinite == unsafe { nil } {
		return error('generate_gpu: runtime is not initialized or already freed')
	}
	if plan.stages.len == 0 {
		return error('generate_gpu: workflow plan contains zero stages')
	}
	if mask != none && init_image == none {
		return error('generate_gpu: inpaint mask requires init_image')
	}
	for s_i, st in plan.stages {
		if st.width <= 0 || st.height <= 0 || st.steps <= 0 {
			return error('generate_gpu: invalid stage[${s_i}] dims=${st.width}x${st.height} steps=${st.steps}')
		}
		for u in st.controlnets {
			if !u.enabled {
				continue
			}
			if u.weight > 0.0 && rt.controlnet_weights == unsafe { nil }
				&& gen_cfg.sd35_controlnets.len == 0 && gen_cfg.unet_controlnets.len == 0 {
				return error('generate_gpu: controlnet ${u.model} requested without loaded weights')
			}
		}
	}
	multi_validate_plan_features(rt.arch, plan, plan.guidance_mode == .pag && plan.pag_scale != 0.0)!
	validate_loaded_quant_mode(plan.quant_mode, rt.backbone_weights, rt.arch)!
	has_bundled_te := rt.backbone_weights != unsafe { nil }
		&& 'clip_l.text_model.embeddings.token_embedding.weight' in rt.backbone_weights.dense_tensors
	has_bundled_vae := rt.backbone_weights != unsafe { nil }
		&& 'decoder.conv_in.weight' in rt.backbone_weights.dense_tensors
	if !multi_has_weights(rt.backbone_weights) {
		return error('generate_gpu: backbone weights are required for ${rt.arch.str()}')
	}
	if !multi_has_weights(rt.te_weights) && !has_bundled_te {
		return error('generate_gpu: text-encoder weights are required for ${rt.arch.str()}')
	}
	if !multi_has_weights(rt.vae_weights) && !has_bundled_vae {
		return error('generate_gpu: VAE weights are required for ${rt.arch.str()}')
	}

	vae_cfg := gen_cfg.vae_cfg or { cpu_arch.build_arch_vae_kl_config(rt.arch)! }
	lat_ch := if rt.arch == .flux3_klein {
		if f3 := gen_cfg.flux3_cfg { f3.in_channels } else { vae_cfg.z_channels }
	} else {
		vae_cfg.z_channels
	}
	stride := rt.arch.spatial_stride()
	d_nf := unsafe { &int(rt.d_nonfinite) }

	// Upload real ControlNet hint maps if provided.
	mut ctrl_scope := gpu_weights.GpuBufScope{}
	defer {
		ctrl_scope.free_all()
	}
	mut ctrl_ptrs := []voidptr{}
	mut decoded_ctrl_maps := []core.DecodedPixels{}
	mut ctrl_cached_w := 0
	mut ctrl_cached_h := 0
	mut resolved_hint_h := gen_cfg.hint_h
	mut resolved_hint_w := gen_cfg.hint_w
	if gen_cfg.control_hints.len > 0 {
		ctrl_ptrs = multi_upload_control_hints(mut ctrl_scope, gen_cfg.control_hints, rt.stream)!
	} else if control_maps.len > 0 {
		decoded_ctrl_maps = []core.DecodedPixels{cap: control_maps.len}
		for ci, cm in control_maps {
			px := imaging.decode_image(cm.data) or {
				return error('generate_gpu: failed to decode control_maps[${ci}]: ${err}')
			}
			decoded_ctrl_maps << px
		}
	}

	// Resolve real CLIP-L / CLIP-G token IDs: caller IDs OR canonical BPE tokenizer.
	clip_cfg := gen_cfg.clip_l_cfg or { cpu_arch_te.clip_l_config() }
	flux_cfg_opt := if cfg := gen_cfg.flux_cfg {
		cfg
	} else if rt.arch == .flux1 || rt.arch == .flux2 {
		cpu_arch.build_arch_flux_config(rt.arch, false)!
	} else {
		cpu_arch.FluxConfig{}
	}
	flux_has_guidance_emb := (rt.arch == .flux1 || rt.arch == .flux2) && flux_cfg_opt.guidance_embeds
	mut need_any_cfg := false
	for st in plan.stages {
		if multi_stage_needs_cfg(flux_has_guidance_emb, plan, &st) {
			need_any_cfg = true
			break
		}
	}
	mut pos_clip_ids := gen_cfg.pos_clip_ids.clone()
	mut neg_clip_ids := gen_cfg.neg_clip_ids.clone()
	mut pos_t5_ids := gen_cfg.pos_t5_ids.clone()
	mut neg_t5_ids := gen_cfg.neg_t5_ids.clone()
	mut clip_tok := tokenizer.BpeTokenizer{}
	mut has_clip_tok := false
	if gen_cfg.clip_bpe_path.trim_space().len > 0 {
		if !os.is_file(gen_cfg.clip_bpe_path.trim_space())
			&& !os.is_dir(gen_cfg.clip_bpe_path.trim_space()) {
			return error('generate_gpu: missing CLIP tokenizer/vocab at ${gen_cfg.clip_bpe_path}')
		}
		clip_tok = tokenizer.load_bpe_tokenizer(gen_cfg.clip_bpe_path.trim_space())!
		has_clip_tok = true
	} else if rt.has_clip_bpe {
		clip_tok = rt.clip_bpe
		has_clip_tok = true
	}
	if (rt.arch == .flux1 || rt.arch == .sd35) && pos_t5_ids.len == 0 && rt.has_t5_tok {
		t5_cfg_tok := gen_cfg.t5_cfg or { cpu_arch_te.t5_xxl_config() }
		pos_t5_ids = multi_tokenize_t5_ids(&rt.t5_tok, plan.prompt, &t5_cfg_tok, emb_patch)!
		if need_any_cfg && neg_t5_ids.len == 0 {
			neg_t5_ids = multi_tokenize_t5_ids(&rt.t5_tok, plan.negative_prompt, &t5_cfg_tok,
				&core.PromptEmbeddingPatch{})!
		}
	}
	if rt.arch != .flux3_klein && pos_clip_ids.len == 0 && pos_t5_ids.len == 0
		&& gen_cfg.pos_qwen_ids.len == 0 {
		if has_clip_tok {
			pos_clip_ids = multi_tokenize_clip_ids(&clip_tok, plan.prompt, &clip_cfg, emb_patch)!
			if need_any_cfg && neg_clip_ids.len == 0 {
				neg_clip_ids = multi_tokenize_clip_ids(&clip_tok, plan.negative_prompt,
					&clip_cfg, &core.PromptEmbeddingPatch{})!
			}
		} else {
			return error('generate_gpu: missing CLIP tokenizer/vocab and tokenized prompt IDs for ${rt.arch.str()}')
		}
	}

	// Device-resident text conditioning via Lane D1 CLIP/T5 GPU encoders.
	mut pos_ctx_buf := gpu_weights.GpuTensorBuf{}
	mut neg_ctx_buf := gpu_weights.GpuTensorBuf{}
	mut pos_pool_buf := gpu_weights.GpuTensorBuf{}
	mut neg_pool_buf := gpu_weights.GpuTensorBuf{}
	defer {
		core.sync_stream_log(rt.stream, 'generate_gpu_full.ctx_bufs')
		multi_free_buf_opt(mut pos_ctx_buf)
		multi_free_buf_opt(mut neg_ctx_buf)
		multi_free_buf_opt(mut pos_pool_buf)
		multi_free_buf_opt(mut neg_pool_buf)
	}
	mut pos_ctx_len := 0
	mut neg_ctx_len := 0
	mut use_bundled_te := !multi_has_weights(rt.te_weights) && has_bundled_te
	clip_l_pfx := resolve_clip_l_prefix(gen_cfg.clip_prefix, rt.te_weights, use_bundled_te)

	if pos_clip_ids.len > 0 {
		use_penult := rt.arch.uses_penultimate_clip()
		clip_l_need_pooled := rt.arch != .sd15 && rt.arch != .sdxl
		mut pc := gpu_weights.GpuTensorBuf{}
		mut pp := gpu_weights.GpuTensorBuf{}
		if use_bundled_te {
			pc, pp = gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.backbone_weights, &clip_cfg, pos_clip_ids,
				emb_patch, clip_l_pfx, plan.clip_skip, use_penult, clip_l_need_pooled, d_nf,
				rt.stream)!
		} else {
			pc, pp = gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.te_weights, &clip_cfg, pos_clip_ids,
				emb_patch, clip_l_pfx, plan.clip_skip, use_penult, clip_l_need_pooled, d_nf,
				rt.stream)!
		}
		pos_ctx_buf = pc
		pos_pool_buf = pp
		pos_ctx_len = pos_clip_ids.len
		if need_any_cfg {
			if neg_clip_ids.len == 0 {
				return error('generate_gpu: cfg_scale!=1.0 requires neg_clip_ids')
			}
			mut nc := gpu_weights.GpuTensorBuf{}
			mut np := gpu_weights.GpuTensorBuf{}
			if use_bundled_te {
				nc, np = gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.backbone_weights, &clip_cfg,
					neg_clip_ids, &core.PromptEmbeddingPatch{}, clip_l_pfx, plan.clip_skip,
					use_penult, clip_l_need_pooled, d_nf, rt.stream)!
			} else {
				nc, np = gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.te_weights, &clip_cfg, neg_clip_ids,
					&core.PromptEmbeddingPatch{}, clip_l_pfx, plan.clip_skip, use_penult,
					clip_l_need_pooled, d_nf, rt.stream)!
			}
			neg_ctx_buf = nc
			neg_pool_buf = np
			neg_ctx_len = neg_clip_ids.len
		}
		// SDXL & SD3.5 dual-encoder: append OpenCLIP-G hidden states (768+1280=2048).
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
			// Tokenize OpenCLIP-G separately so padding uses pad_token_id=0 instead of CLIP-L's 49407;
			// preserve caller-supplied raw gen_cfg.pos_clip_ids / neg_clip_ids verbatim when provided.
			pos_clip_g_ids := if has_clip_tok && gen_cfg.pos_clip_ids.len == 0 {
				multi_tokenize_clip_ids(&clip_tok, plan.prompt, &clip_g_cfg, emb_patch)!
			} else {
				pos_clip_ids
			}
			mut gc := gpu_weights.GpuTensorBuf{}
			mut gp := gpu_weights.GpuTensorBuf{}
			if use_bundled_te {
				gc, gp = gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.backbone_weights, &clip_g_cfg,
					pos_clip_g_ids, emb_patch, 'clip_g', plan.clip_skip, true, true, d_nf,
					rt.stream)!
			} else {
				gc, gp = gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.te_weights, &clip_g_cfg,
					pos_clip_g_ids, emb_patch, 'clip_g', plan.clip_skip, true, true, d_nf,
					rt.stream)!
			}
			multi_merge_clip_g_bufs(rt.arch, mut pos_ctx_buf, mut pos_pool_buf, mut gc, mut gp,
				clip_cfg.hidden_size, clip_cfg.projection_dim, clip_g_cfg.hidden_size,
				clip_g_cfg.projection_dim, pos_ctx_len, rt.stream)!
			if need_any_cfg {
				neg_clip_g_ids := if has_clip_tok && gen_cfg.neg_clip_ids.len == 0 {
					multi_tokenize_clip_ids(&clip_tok, plan.negative_prompt, &clip_g_cfg,
						&core.PromptEmbeddingPatch{})!
				} else {
					neg_clip_ids
				}
				mut ngc := gpu_weights.GpuTensorBuf{}
				mut ngp := gpu_weights.GpuTensorBuf{}
				if use_bundled_te {
					ngc, ngp = gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.backbone_weights, &clip_g_cfg,
						neg_clip_g_ids, &core.PromptEmbeddingPatch{}, 'clip_g', plan.clip_skip, true,
						true, d_nf, rt.stream)!
				} else {
					ngc, ngp = gpu_sd_flux.gpu_clip_encode_prompt_ext(mut rt.te_weights, &clip_g_cfg,
						neg_clip_g_ids, &core.PromptEmbeddingPatch{}, 'clip_g', plan.clip_skip, true,
						true, d_nf, rt.stream)!
				}
				multi_merge_clip_g_bufs(rt.arch, mut neg_ctx_buf, mut neg_pool_buf, mut ngc,
					mut ngp, clip_cfg.hidden_size, clip_cfg.projection_dim,
					clip_g_cfg.hidden_size, clip_g_cfg.projection_dim, neg_ctx_len, rt.stream)!
			}
		}
	}
	if pos_t5_ids.len > 0 {
		t5_cfg := gen_cfg.t5_cfg or { cpu_arch_te.t5_xxl_config() }
		mut t5_pos_buf := if multi_has_weights(rt.te2_weights) {
			gpu_sd_flux.gpu_t5_encode_prompt(mut rt.te2_weights, &t5_cfg, pos_t5_ids, emb_patch,
				gen_cfg.t5_prefix, d_nf, rt.stream)!
		} else {
			gpu_sd_flux.gpu_t5_encode_prompt(mut rt.te_weights, &t5_cfg, pos_t5_ids, emb_patch,
				gen_cfg.t5_prefix, d_nf, rt.stream)!
		}
		pos_ctx_len = multi_merge_t5_bufs(rt.arch, mut pos_ctx_buf, pos_ctx_len, mut t5_pos_buf,
			pos_t5_ids.len, t5_cfg.hidden_size, rt.stream)!
		if need_any_cfg {
			if neg_t5_ids.len == 0 {
				return error('generate_gpu: cfg_scale!=1.0 requires neg_t5_ids')
			}
			mut t5_neg_buf := if multi_has_weights(rt.te2_weights) {
				gpu_sd_flux.gpu_t5_encode_prompt(mut rt.te2_weights, &t5_cfg, neg_t5_ids,
					&core.PromptEmbeddingPatch{}, gen_cfg.t5_prefix, d_nf, rt.stream)!
			} else {
				gpu_sd_flux.gpu_t5_encode_prompt(mut rt.te_weights, &t5_cfg, neg_t5_ids,
					&core.PromptEmbeddingPatch{}, gen_cfg.t5_prefix, d_nf, rt.stream)!
			}
			neg_ctx_len = multi_merge_t5_bufs(rt.arch, mut neg_ctx_buf, neg_ctx_len,
				mut t5_neg_buf, neg_t5_ids.len, t5_cfg.hidden_size, rt.stream)!
		}
	}
	if rt.arch == .flux3_klein {
		taps := if gen_cfg.qwen_tap_layers.len > 0 {
			gen_cfg.qwen_tap_layers
		} else {
			flux3_klein_default_tap_layers.clone()
		}
		if gen_cfg.qwen3_te != unsafe { nil } && gen_cfg.pos_qwen_ids.len > 0 {
			mut pos_pos3 := []cpu_arch_te.QwenPos3D{len: gen_cfg.pos_qwen_ids.len}
			for i in 0 .. gen_cfg.pos_qwen_ids.len {
				pos_pos3[i] = cpu_arch_te.QwenPos3D{
					t: i
					h: 0
					w: 0
				}
			}
			tapped_f32, t_seq, t_dim := gen_cfg.qwen3_te.encode_tokens_tapped_f32(gen_cfg.pos_qwen_ids,
				pos_pos3, if emb_patch.slices.len > 0 { *emb_patch } else { none }, []f32{}, -1,
				taps)!
			t_buf := multi_upload_f32_as_bf16_buf('flux3_qwen3_tapped', tapped_f32, t_seq, t_dim,
				rt.stream)!
			core.sync_stream_log(rt.stream, 'generate_gpu.flux3_qwen3_pos_free')
			multi_free_buf_opt(mut pos_ctx_buf)
			pos_ctx_buf = t_buf
			pos_ctx_len = t_seq
			if need_any_cfg {
				if gen_cfg.neg_qwen_ids.len == 0 {
					return error('generate_gpu: flux3_klein qwen3_te cfg_scale!=1.0 requires neg_qwen_ids')
				}
				mut neg_pos3 := []cpu_arch_te.QwenPos3D{len: gen_cfg.neg_qwen_ids.len}
				for i in 0 .. gen_cfg.neg_qwen_ids.len {
					neg_pos3[i] = cpu_arch_te.QwenPos3D{
						t: i
						h: 0
						w: 0
					}
				}
				nt_f32, nt_seq, nt_dim := gen_cfg.qwen3_te.encode_tokens_tapped_f32(gen_cfg.neg_qwen_ids,
					neg_pos3, none, []f32{}, -1, taps)!
				nt_buf := multi_upload_f32_as_bf16_buf('flux3_qwen3_tapped_neg', nt_f32, nt_seq,
					nt_dim, rt.stream)!
				core.sync_stream_log(rt.stream, 'generate_gpu.flux3_qwen3_neg_free')
				multi_free_buf_opt(mut neg_ctx_buf)
				neg_ctx_buf = nt_buf
				neg_ctx_len = nt_seq
			}
		} else if multi_has_weights(rt.te_weights) && rt.has_qwen_te_cfg {
			mut q_pos_ids := gen_cfg.pos_qwen_ids.clone()
			mut q_pos_drop := 0
			mut q_pos_res := []int{}
			if q_pos_ids.len == 0 {
				if !rt.has_qwen_tok {
					return error('generate_gpu: flux3_klein requires Qwen tokenizer or pos_qwen_ids')
				}
				q_pos_ids, q_pos_drop, q_pos_res = gpu_qwen.qte_tokenize_prompt_with_drop_ex(&rt.qwen_tok,
					plan.prompt, emb_patch, rt.qwen_te_cfg.vocab_size, false)!
			}
			t_buf, t_seq := gpu_qwen.gpu_qwen_encode_tokens_tapped_device(mut rt.te_weights,
				&rt.qwen_te_cfg, q_pos_ids, emb_patch, q_pos_res, q_pos_drop, taps, d_nf,
				rt.stream)!
			core.sync_stream_log(rt.stream, 'generate_gpu.flux3_pos_free')
			multi_free_buf_opt(mut pos_ctx_buf)
			pos_ctx_buf = t_buf
			pos_ctx_len = t_seq
			if need_any_cfg {
				mut q_neg_ids := gen_cfg.neg_qwen_ids.clone()
				mut q_neg_drop := 0
				mut q_neg_res := []int{}
				if q_neg_ids.len == 0 {
					if !rt.has_qwen_tok {
						return error('generate_gpu: flux3_klein cfg_scale!=1.0 requires Qwen tokenizer or neg_qwen_ids')
					}
					q_neg_ids, q_neg_drop, q_neg_res = gpu_qwen.qte_tokenize_prompt_with_drop_ex(&rt.qwen_tok,
						plan.negative_prompt, &core.PromptEmbeddingPatch{}, rt.qwen_te_cfg.vocab_size,
						false)!
				}
				tn_buf, tn_seq := gpu_qwen.gpu_qwen_encode_tokens_tapped_device(mut rt.te_weights,
					&rt.qwen_te_cfg, q_neg_ids, &core.PromptEmbeddingPatch{}, q_neg_res, q_neg_drop,
					taps, d_nf, rt.stream)!
				core.sync_stream_log(rt.stream, 'generate_gpu.flux3_neg_free')
				multi_free_buf_opt(mut neg_ctx_buf)
				neg_ctx_buf = tn_buf
				neg_ctx_len = tn_seq
			}
		} else {
			return error('generate_gpu: flux3_klein requires loaded Qwen3-VL text_encoder weights or qwen3_te')
		}
	}
	if pos_ctx_buf.dev_ptr == unsafe { nil } {
		return error('generate_gpu: tokenized prompt IDs required for full-graph ${rt.arch.str()}')
	}
	pos_ctx_buf, _ = multi_apply_attribute_cutoff_buf(plan.prompt, pos_ctx_buf,
		&plan.attribute_cutoff, rt.stream)!
	needs_prompt_cache := plan.regional_zones.len > 0 || plan.prompt_schedule.len > 0
		|| (plan.prompt.contains('[') && plan.prompt.contains(']'))
	if needs_prompt_cache && rt.arch == .flux3_klein && gen_cfg.qwen3_te != unsafe { nil }
		&& (!multi_has_weights(rt.te_weights) || !rt.has_qwen_te_cfg || !rt.has_qwen_tok) {
		return error('generate_gpu: prompt_schedule/regional_zones with qwen3_te require loaded rt.te_weights, qwen_te_cfg, and qwen_tok')
	}
	mut prompt_cache := MultiArchPromptCache{}
	defer {
		prompt_cache.free_all(rt.stream)
	}
	if needs_prompt_cache || (gen_cfg.ip_adapter != unsafe { nil } && gen_cfg.ip_scale != 0.0) {
		prompt_cache.seed_owned_ctx_copy(plan.prompt, pos_ctx_buf, pos_pool_buf, pos_ctx_len,
			rt.stream)!
	} else {
		prompt_cache.seed_borrowed(plan.prompt, pos_ctx_buf, pos_pool_buf, pos_ctx_len)
	}
	_ = rt.apply_optional_gpu_adapters(gen_cfg, mut pos_ctx_buf, d_nf)!

	// Execute all stages sequentially, carrying latents cleanly across stages.
	mut prev_lat := []f32{}
	mut prev_lat_w := 0
	mut prev_lat_h := 0
	mut final_lat_bf16 := voidptr(unsafe { nil })
	mut final_scope := gpu_weights.GpuBufScope{}
	defer {
		core.sync_stream_log(rt.stream, 'generate_gpu_full.final_scope')
		final_scope.free_all()
	}
	mut flux_scratch := gpu_sd_flux.FluxScratch{}
	mut flux_kv_cond := gpu_sd_flux.GpuFluxTextKvCache{}
	mut flux_kv_uncond := gpu_sd_flux.GpuFluxTextKvCache{}
	mut flux_graph := gpu_sd_flux.GpuFluxStepGraph{}
	mut sd35_kv_cond := gpu_sd_flux.GpuSd35TextKvCache{}
	mut sd35_kv_uncond := gpu_sd_flux.GpuSd35TextKvCache{}
	mut sd35_graph := gpu_sd_flux.GpuSd35StepGraph{}
	mut unet_kv_pos := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut unet_kv_neg := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut unet_graph := gpu_sd_flux.GpuUnetStepGraph{}
	defer {
		core.sync_stream_log(rt.stream, 'generate_gpu_full.caches')
		flux_graph.free_gpu(rt.stream)
		flux_kv_cond.free_gpu(rt.stream)
		flux_kv_uncond.free_gpu(rt.stream)
		flux_scratch.free()
		sd35_graph.free_gpu(rt.stream)
		sd35_kv_cond.free_gpu(rt.stream)
		sd35_kv_uncond.free_gpu(rt.stream)
		unet_graph.free_on_stream(rt.stream)
		unet_kv_pos.free()
		unet_kv_neg.free()
	}
	defer {
		rt.fwd_arena.reset_and_trim(rt.stream)
	}
	use_bundled_vae := !multi_has_weights(rt.vae_weights) && has_bundled_vae

	mut prev_stage_w := 0
	mut prev_stage_h := 0
	for stage_idx, raw_stage in plan.stages {
		stage_w, stage_h := qp_resolve_stage_dims(&raw_stage, prev_stage_w, prev_stage_h, stride)!
		stage := core.WorkflowStage{
			...raw_stage
			width:  stage_w
			height: stage_h
		}
		if gen_cfg.control_hints.len == 0 && decoded_ctrl_maps.len > 0 {
			if stage.width != ctrl_cached_w || stage.height != ctrl_cached_h || stage_idx > 0 {
				if ctrl_ptrs.len > 0 {
					core.sync_stream_log(rt.stream, 'generate_gpu_full.ctrl_resize')
					ctrl_scope.free_all()
					ctrl_ptrs.clear()
					ctrl_cached_w = 0
					ctrl_cached_h = 0
				}
				stage_hints := multi_normalize_control_maps_rgb_ext(decoded_ctrl_maps,
					stage.controlnets, stage.width, stage.height)!
				ctrl_ptrs = multi_upload_control_hints(mut ctrl_scope, stage_hints, rt.stream)!
				resolved_hint_h = stage.height
				resolved_hint_w = stage.width
				ctrl_cached_w = stage.width
				ctrl_cached_h = stage.height
			}
		}
		stage_gen_cfg := GpuMultiArchGenerateConfig{
			...gen_cfg
			hint_h:     resolved_hint_h
			hint_w:     resolved_hint_w
			micro_cond: if gen_cfg.micro_cond.orig_h > 0.0 && gen_cfg.micro_cond.orig_w > 0.0 {
				gen_cfg.micro_cond
			} else {
				cpu_arch.SdxlMicroCond{
					orig_h:   f32(stage.height)
					orig_w:   f32(stage.width)
					target_h: f32(stage.height)
					target_w: f32(stage.width)
				}
			}
		}
		prev_lat, prev_lat_w, prev_lat_h, final_lat_bf16 = rt.run_multi_stage_gpu(plan, stage_idx,
			&stage, seed, stride, lat_ch, use_bundled_vae, use_bundled_te, &vae_cfg, &clip_cfg,
			clip_l_pfx, &clip_tok, has_clip_tok, emb_patch, init_image, mask, prev_lat,
			prev_lat_w, prev_lat_h, pos_ctx_buf.dev_ptr, pos_ctx_len, pos_pool_buf.dev_ptr,
			neg_ctx_buf.dev_ptr, neg_ctx_len, neg_pool_buf.dev_ptr, ctrl_ptrs, &stage_gen_cfg,
			flux_has_guidance_emb, mut prompt_cache, mut flux_scratch, &flux_kv_cond,
			&flux_kv_uncond, mut flux_graph, &sd35_kv_cond, &sd35_kv_uncond, mut sd35_graph,
			&unet_kv_pos, &unet_kv_neg, mut unet_graph, mut final_scope)!
		prev_stage_w = stage_w
		prev_stage_h = stage_h
	}

	mut dec_lat_ptr := final_lat_bf16
	mut dec_lat_h := prev_lat_h
	mut dec_lat_w := prev_lat_w
	if vae_cfg.patchify_factor == 2 && lat_ch == vae_cfg.z_channels * 4 {
		dec_lat_h = prev_lat_h * 2
		dec_lat_w = prev_lat_w * 2
		unpacked_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(vae_cfg.z_channels),
			u64(dec_lat_h))!, core.checked_mul_u64(u64(dec_lat_w), u64(2))!)!
		d_unpacked := final_scope.alloc(unpacked_bytes)!
		rc_up := cuda.diff_unpatchify_bf16(final_lat_bf16, d_unpacked, 1, i32(vae_cfg.z_channels),
			i32(dec_lat_h), i32(dec_lat_w), 2, rt.stream)
		if rc_up != 0 {
			return error('generate_gpu: flux3 unpatchify failed rc=${rc_up}')
		}
		dec_lat_ptr = d_unpacked
	}
	decoded_nchw, _, out_h, out_w := if use_bundled_vae {
		gpu_sd_flux.gpu_vae_kl_decode(mut rt.backbone_weights, &vae_cfg, dec_lat_ptr, dec_lat_h, dec_lat_w,
			d_nf, rt.stream)!
	} else {
		gpu_sd_flux.gpu_vae_kl_decode(mut rt.vae_weights, &vae_cfg, dec_lat_ptr, dec_lat_h, dec_lat_w, d_nf,
			rt.stream)!
	}
	mut rgb := multi_nchw_f32_to_rgb_u8(decoded_nchw, out_w, out_h)!
	if m_px := mask {
		if init_px := init_image {
			norm_init := normalize_init_image_rgb(&init_px, out_w, out_h)!
			multi_blend_inpaint_mask_ext(mut rgb, out_w, out_h, &norm_init, &m_px, plan.soft_blend)!
		}
	}
	return imaging.encode_image(rgb, out_w, out_h, 3, plan.output_format, plan.output_compression,
		seed)
}

fn (mut rt GpuMultiArchRuntime) run_multi_stage_gpu(plan &core.WorkflowPlan, stage_idx int, stage &core.WorkflowStage, seed i64, stride int, lat_ch int, use_bundled_vae bool, use_bundled_te bool, vae_cfg &cpu_arch.VaeKlConfig, clip_cfg &cpu_arch_te.ClipEncoderConfig, clip_l_pfx string, clip_tok &tokenizer.BpeTokenizer, has_clip_tok bool, emb_patch &core.PromptEmbeddingPatch, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, prev_lat []f32, prev_lat_w int, prev_lat_h int, d_pos_ctx voidptr, pos_ctx_len int, d_pos_pool voidptr, d_neg_ctx voidptr, neg_ctx_len int, d_neg_pool voidptr, ctrl_ptrs []voidptr, gen_cfg &GpuMultiArchGenerateConfig, flux_has_guidance_emb bool, mut prompt_cache MultiArchPromptCache, mut flux_scratch gpu_sd_flux.FluxScratch, flux_kv_cond &gpu_sd_flux.GpuFluxTextKvCache, flux_kv_uncond &gpu_sd_flux.GpuFluxTextKvCache, mut flux_graph gpu_sd_flux.GpuFluxStepGraph, sd35_kv_cond &gpu_sd_flux.GpuSd35TextKvCache, sd35_kv_uncond &gpu_sd_flux.GpuSd35TextKvCache, mut sd35_graph gpu_sd_flux.GpuSd35StepGraph, unet_kv_pos &gpu_sd_flux.GpuUnetCrossKvCache, unet_kv_neg &gpu_sd_flux.GpuUnetCrossKvCache, mut unet_graph gpu_sd_flux.GpuUnetStepGraph, mut final_scope gpu_weights.GpuBufScope) !([]f32, int, int, voidptr) {
	d_nf := unsafe { &int(rt.d_nonfinite) }
	lat_w := if stage.width / stride > 0 { stage.width / stride } else { 1 }
	lat_h := if stage.height / stride > 0 { stage.height / stride } else { 1 }
	hw64 := core.checked_mul_u64(u64(lat_h), u64(lat_w))!
	lat_n64 := core.checked_mul_u64(u64(lat_ch), hw64)!
	if lat_n64 == 0 || lat_n64 > u64(max_i32) {
		return error('generate_gpu: invalid latent element count ${lat_n64}')
	}
	lat_n := int(lat_n64)
	lat_bytes := core.checked_mul_u64(lat_n64, u64(sizeof(f32)))!
	lat_bf16_bytes := core.checked_mul_u64(lat_n64, u64(2))!
	mut sigmas, mut dts := multi_resolve_schedule_sigmas_ext(rt.arch, stage, stage.steps, int(hw64),
		gen_cfg.is_distilled)!
	if plan.enforce_zero_snr {
		sigmas = qp_apply_zero_snr_sigmas(sigmas)!
		for i in 0 .. stage.steps {
			dts[i] = sigmas[i + 1] - sigmas[i]
		}
	}

	mut scope := gpu_weights.GpuBufScope{}
	defer {
		core.sync_stream_log(rt.stream, 'multi_denoise_stage.defer')
		scope.free_all()
	}
	use_pag := plan.guidance_mode == .pag && plan.pag_scale != 0.0
	multi_validate_plan_features(rt.arch, plan, use_pag)!
	use_regional := plan.regional_zones.len > 0
	mut d_lat_f32 := scope.alloc(lat_bytes)!
	d_zone_bf16 := if use_regional { scope.alloc(lat_bf16_bytes)! } else { voidptr(unsafe { nil }) }
	d_zone_f32 := if use_regional { scope.alloc(lat_bytes)! } else { voidptr(unsafe { nil }) }
	mut d_next_f32 := scope.alloc(lat_bytes)!
	d_cond_f32 := scope.alloc(lat_bytes)!
	d_uncond_f32 := scope.alloc(lat_bytes)!
	mut d_cfg_f32 := scope.alloc(lat_bytes)!
	mut d_x0_f32 := scope.alloc(lat_bytes)!
	mut d_prev_f32 := scope.alloc(lat_bytes)!
	d_lat_bf16 := scope.alloc(lat_bf16_bytes)!
	d_cond_bf16 := scope.alloc(lat_bf16_bytes)!
	d_uncond_bf16 := scope.alloc(lat_bf16_bytes)!
	d_pert_f32 := if use_pag { scope.alloc(lat_bytes)! } else { voidptr(unsafe { nil }) }
	d_cache_buf := if plan.cache_mode != .none {
		scope.alloc(lat_bytes)!
	} else {
		voidptr(unsafe { nil })
	}
	use_rel_l1_cache := plan.cache_mode == .teacache || plan.cache_mode == .fbcache
	d_cache_prev_x := if use_rel_l1_cache {
		scope.alloc(lat_bytes)!
	} else {
		voidptr(unsafe { nil })
	}
	d_cache_rel_l1 := if use_rel_l1_cache {
		scope.alloc(u64(sizeof(f32)))!
	} else {
		voidptr(unsafe { nil })
	}
	d_cache_pair := if use_rel_l1_cache {
		scope.alloc(u64(2) * u64(sizeof(f64)))!
	} else {
		voidptr(unsafe { nil })
	}

	if !core.is_finite_f32(stage.denoise) || stage.denoise <= 0.0 || stage.denoise > 1.0 {
		return error('generate_gpu: invalid stage[${stage_idx}].denoise=${stage.denoise} (expected (0.0, 1.0])')
	}
	denoise_val := stage.denoise
	mut start_idx := int(math.floor(f64(stage.steps) * (1.0 - f64(denoise_val))))
	if start_idx >= stage.steps {
		start_idx = stage.steps - 1
	} else if start_idx < 0 {
		start_idx = 0
	}
	stage_seed := u64(seed + i64(stage_idx))
	noise := core.mix_initial_noise_f32(stage_seed, plan.variation_seed, stage_idx,
		plan.variation_strength, lat_n)!
	mut base_lat := []f32{}
	mut is_img2img := false
	need_patchify := vae_cfg.patchify_factor == 2 && lat_ch == vae_cfg.z_channels * 4
	if stage_idx == 0 {
		if init_px := init_image {
			norm_init := normalize_init_image_rgb(&init_px, stage.width, stage.height)!
			enc_lat, enc_w, enc_h := if use_bundled_vae {
				gpu_sd_flux.gpu_vae_kl_encode(mut rt.backbone_weights, vae_cfg, &norm_init, d_nf, rt.stream)!
			} else {
				gpu_sd_flux.gpu_vae_kl_encode(mut rt.vae_weights, vae_cfg, &norm_init, d_nf, rt.stream)!
			}
			if need_patchify {
				if enc_w != lat_w * 2 || enc_h != lat_h * 2 || enc_lat.len != lat_n {
					return error('generate_gpu: flux3 VAE encode shape ${enc_w}x${enc_h} (${enc_lat.len}) != ${lat_w * 2}x${lat_h * 2} (${lat_n})')
				}
				multi_h2d_sync(d_next_f32, enc_lat.data, lat_bytes, rt.stream, 'gen.f3_enc_h2d')!
				multi_patchify_f32_via_bf16(d_next_f32, d_cond_f32, d_cond_bf16, d_lat_bf16,
					vae_cfg.z_channels, enc_h, enc_w, rt.stream, 'gen.f3_pack')!
				base_lat = []f32{len: lat_n}
				gpu_sd_flux.d2_check_rc(cuda.stream_synchronize(rt.stream), 'gen.f3_pack_sync')!
				gpu_sd_flux.d2_check_rc(cuda.memcpy_sync(base_lat.data, d_cond_f32, lat_bytes,
					cuda.cuda_memcpy_device_to_host), 'gen.f3_pack_d2h')!
			} else {
				if enc_w != lat_w || enc_h != lat_h || enc_lat.len != lat_n {
					return error('generate_gpu: VAE encode shape ${enc_w}x${enc_h} (${enc_lat.len}) != ${lat_w}x${lat_h} (${lat_n})')
				}
				base_lat = enc_lat.clone()
			}
			is_img2img = true
		}
	} else {
		if prev_lat_w == lat_w && prev_lat_h == lat_h && prev_lat.len == lat_n {
			base_lat = prev_lat.clone()
		} else {
			prev_n64 := core.checked_mul_u64(core.checked_mul_u64(u64(lat_ch), u64(prev_lat_h))!,
				u64(prev_lat_w))!
			prev_bytes := core.checked_mul_u64(prev_n64, u64(sizeof(f32)))!
			d_src_lat := scope.alloc(prev_bytes)!
			multi_h2d_sync(d_src_lat, prev_lat.data, prev_bytes, rt.stream, 'gen.stage_resize_h2d')!
			if need_patchify {
				prev_bf16_bytes := core.checked_mul_u64(prev_n64, u64(2))!
				d_src_nchw := scope.alloc(prev_bytes)!
				d_tmp_a := scope.alloc(prev_bf16_bytes)!
				d_tmp_b := scope.alloc(prev_bf16_bytes)!
				multi_unpatchify_f32_via_bf16(d_src_lat, d_src_nchw, d_tmp_a, d_tmp_b,
					vae_cfg.z_channels, prev_lat_h * 2, prev_lat_w * 2, rt.stream,
					'gen.f3_stage_unpatch')!
				gpu_sd_flux.d2_check_rc(cuda.diff_resize_nchw_bilinear_f32(unsafe { &f32(d_src_nchw) },
					unsafe { &f32(d_cfg_f32) }, i32(vae_cfg.z_channels), i32(prev_lat_h * 2),
					i32(prev_lat_w * 2), i32(lat_h * 2), i32(lat_w * 2), rt.stream),
					'gen.f3_stage_resize_gpu')!
				multi_patchify_f32_via_bf16(d_cfg_f32, d_next_f32, d_lat_bf16, d_cond_bf16,
					vae_cfg.z_channels, lat_h * 2, lat_w * 2, rt.stream, 'gen.f3_stage_repatch')!
			} else {
				gpu_sd_flux.d2_check_rc(cuda.diff_resize_nchw_bilinear_f32(unsafe { &f32(d_src_lat) },
					unsafe { &f32(d_next_f32) }, i32(lat_ch), i32(prev_lat_h), i32(prev_lat_w),
					i32(lat_h), i32(lat_w), rt.stream), 'gen.stage_resize_gpu')!
			}
			base_lat = []f32{len: lat_n}
			gpu_sd_flux.d2_check_rc(cuda.stream_synchronize(rt.stream), 'gen.stage_resize_sync')!
			gpu_sd_flux.d2_check_rc(cuda.memcpy_sync(base_lat.data, d_next_f32, lat_bytes,
				cuda.cuda_memcpy_device_to_host), 'gen.stage_resize_d2h')!
		}
		is_img2img = true
	}
	h_lat := multi_init_latent_for_arch(rt.arch, base_lat, noise, sigmas[start_idx], is_img2img)!
	multi_h2d_sync(d_lat_f32, h_lat.data, lat_bytes, rt.stream, 'gen.init_lat.s${stage_idx}')!
	gpu_sd_flux.d2_check_rc(cuda.memset_async(d_prev_f32, 0, lat_bytes, rt.stream), 'gen.zero_d_prev')!

	// Upload inpaint buffers once on device so the denoising loop stays 100% GPU-resident.
	mut has_lat_mask := false
	mut d_base_lat_f32 := voidptr(unsafe { nil })
	mut d_noise_f32 := voidptr(unsafe { nil })
	mut d_mask_f32 := voidptr(unsafe { nil })
	mut d_known_f32 := voidptr(unsafe { nil })
	mask_h := if need_patchify { lat_h * 2 } else { lat_h }
	mask_w := if need_patchify { lat_w * 2 } else { lat_w }
	mask_hw := i32(mask_h * mask_w)
	if is_img2img {
		if m_px := mask {
			m_lat := multi_downsample_mask_to_latent(&m_px, mask_h, mask_w)
			mask_bytes := core.checked_mul_u64(u64(mask_hw), u64(sizeof(f32)))!
			d_base_lat_f32 = scope.alloc(lat_bytes)!
			d_noise_f32 = scope.alloc(lat_bytes)!
			d_mask_f32 = scope.alloc(mask_bytes)!
			d_known_f32 = scope.alloc(lat_bytes)!
			multi_h2d_sync(d_base_lat_f32, base_lat.data, lat_bytes, rt.stream,
				'gen.inpaint_base_h2d')!
			multi_h2d_sync(d_noise_f32, noise.data, lat_bytes, rt.stream, 'gen.inpaint_noise_h2d')!
			multi_h2d_sync(d_mask_f32, m_lat.data, mask_bytes, rt.stream, 'gen.inpaint_mask_h2d')!
			has_lat_mask = true
		}
	}

	guidance := if core.is_finite_f32(stage.cfg_scale) { stage.cfg_scale } else { f32(1.0) }
	need_cfg := multi_stage_needs_cfg(flux_has_guidance_emb, plan, stage)
	is_sd := rt.arch == .sd15 || rt.arch == .sdxl
	pred_type := if is_sd && gen_cfg.pred_type == .flow {
		core.PredictionType.eps
	} else {
		gen_cfg.pred_type
	}
	total_steps := stage.steps - start_idx
	stage_prompt_sched := multi_compile_prompt_schedule(plan, total_steps)!
	has_prompt_switch := stage_prompt_sched.len > 1
		|| (stage_prompt_sched.len == 1 && stage_prompt_sched[0].prompt != plan.prompt)
	mut zone_entries := []MultiArchPromptCacheEntry{}
	if use_regional {
		for z in plan.regional_zones {
			ze := prompt_cache.get_or_encode(mut rt, z.prompt, emb_patch, gen_cfg, clip_cfg,
				clip_l_pfx, use_bundled_te, plan.clip_skip, clip_tok, has_clip_tok,
				&plan.attribute_cutoff)!
			zone_entries << ze
		}
	}
	mut eff_ref_lat := base_lat.clone()
	if plan.reference_guide.weight > f32(0.0) && plan.reference_images_b64.len > 0 {
		mut extra_lats := [][]f32{cap: plan.reference_images_b64.len}
		for rb in plan.reference_images_b64 {
			ref_rgb := decode_resize_ref_rgb(rb, stage.width, stage.height)!
			er_lat, er_w, er_h := if use_bundled_vae {
				gpu_sd_flux.gpu_vae_kl_encode(mut rt.backbone_weights, vae_cfg, &ref_rgb, d_nf, rt.stream)!
			} else {
				gpu_sd_flux.gpu_vae_kl_encode(mut rt.vae_weights, vae_cfg, &ref_rgb, d_nf, rt.stream)!
			}
			if need_patchify {
				if er_w != lat_w * 2 || er_h != lat_h * 2 || er_lat.len != lat_n {
					return error('generate_gpu: reference_images_b64 flux3 VAE shape ${er_w}x${er_h} (${er_lat.len}) != ${lat_w * 2}x${lat_h * 2} (${lat_n})')
				}
				multi_h2d_sync(d_next_f32, er_lat.data, lat_bytes, rt.stream, 'gen.ref_f3_h2d')!
				multi_patchify_f32_via_bf16(d_next_f32, d_cond_f32, d_cond_bf16, d_lat_bf16,
					vae_cfg.z_channels, er_h, er_w, rt.stream, 'gen.ref_f3_pack')!
				mut packed := []f32{len: lat_n}
				gpu_sd_flux.d2_check_rc(cuda.stream_synchronize(rt.stream), 'gen.ref_f3_sync')!
				gpu_sd_flux.d2_check_rc(cuda.memcpy_sync(packed.data, d_cond_f32, lat_bytes,
					cuda.cuda_memcpy_device_to_host), 'gen.ref_f3_d2h')!
				extra_lats << packed
			} else {
				if er_w != lat_w || er_h != lat_h || er_lat.len != lat_n {
					return error('generate_gpu: reference_images_b64 VAE shape ${er_w}x${er_h} (${er_lat.len}) != ${lat_w}x${lat_h} (${lat_n})')
				}
				extra_lats << er_lat.clone()
			}
		}
		eff_ref_lat = blend_reference_latents_f32(base_lat, extra_lats)!
	}
	if plan.reference_guide.weight > f32(0.0) && eff_ref_lat.len != lat_n {
		return error('generate_gpu: reference_guide.weight=${plan.reference_guide.weight} requires a reference latent (init_image, reference_images_b64, or prior stage latent)')
	}
	use_ref_adain := plan.reference_guide.weight > f32(0.0)
	mut warmup := MultiArchWarmupState{}
	mut apg_state := diff_guidance.ProjectedGuidanceState{}
	mut step_cache := new_multi_step_cache_tracker(plan, total_steps, lat_n)!
	defer {
		step_cache.free_gpu(rt.stream)
	}
	d_guidance_pair := if plan.guidance_mode == .cfg_zero_star && lat_n > 65536 {
		unsafe { &f64(scope.alloc(u64(2) * u64(sizeof(f64)))!) }
	} else {
		unsafe { &f64(nil) }
	}
	// Reset non-finite accumulator once per stage and flush once after the step loop.
	gpu_weights.reset_nonfinite_count(d_nf, rt.stream)!
	mut h_prev_sigma := f64(0.0)
	mut h_prev_unipc := f32(0.0)
	mut prev_step_prompt := plan.prompt
	for step_idx in start_idx .. stage.steps {
		if rt.cancel_check != unsafe { nil } && rt.cancel_check() {
			return error('generate_gpu: cancelled by caller')
		}
		rel_step := step_idx - start_idx
		step_prompt := if has_prompt_switch {
			multi_resolve_prompt_for_step(stage_prompt_sched, plan.prompt, rel_step)
		} else {
			plan.prompt
		}
		if has_prompt_switch && step_prompt != prev_step_prompt {
			step_cache.invalidate_for_prompt_change()
			prev_step_prompt = step_prompt
		}
		step_entry := if has_prompt_switch {
			prompt_cache.get_or_encode(mut rt, step_prompt, emb_patch, gen_cfg, clip_cfg,
				clip_l_pfx, use_bundled_te, plan.clip_skip, clip_tok, has_clip_tok,
				&plan.attribute_cutoff)!
		} else {
			MultiArchPromptCacheEntry{}
		}
		step_pos_ctx := if has_prompt_switch { step_entry.ctx_buf.dev_ptr } else { d_pos_ctx }
		step_pos_len := if has_prompt_switch { step_entry.ctx_len } else { pos_ctx_len }
		step_pos_pool := if has_prompt_switch { step_entry.pool_buf.dev_ptr } else { d_pos_pool }
		step_frac := if stage.steps > 1 {
			f32(step_idx) / f32(stage.steps - 1)
		} else {
			f32(0.0)
		}
		raw_next_frac := if stage.steps > 1 {
			f32(step_idx + 1) / f32(stage.steps - 1)
		} else {
			f32(1.0)
		}
		step_frac_next := if raw_next_frac > f32(1.0) { f32(1.0) } else { raw_next_frac }
		sigma := f32(sigmas[step_idx])
		sigma_next := f32(sigmas[step_idx + 1])
		reused_cache := step_cache.try_reuse_gpu(rel_step, d_lat_f32, d_cache_prev_x,
			d_cache_rel_l1, d_cache_pair, d_cache_buf, d_cfg_f32, lat_n, lat_bytes, rt.stream)!
		if !reused_cache {
			d_model_in, edm_skip, edm_out := multi_edm_precond_in_f32(plan.edm_precond, sigma,
				d_lat_f32, d_x0_f32, lat_n64, rt.stream, 'gen.edm.in')!
			gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_model_in, d_lat_bf16, i64(lat_n64), 1, rt.stream),
				'gen.step_lat.cast')!
			rt.multi_dispatch_backbone_step(d_lat_bf16, lat_w, lat_h, sigma, sigma_next,
				guidance, step_pos_ctx, step_pos_len, step_pos_pool, d_neg_ctx, neg_ctx_len,
				d_neg_pool, d_cond_bf16, d_uncond_bf16, need_cfg, step_frac, stage.sampler,
				stage.controlnets, ctrl_ptrs, gen_cfg, plan, has_prompt_switch, use_regional,
				use_ref_adain, use_pag, !plan.edm_precond, mut warmup, mut flux_scratch,
				flux_kv_cond, flux_kv_uncond, mut flux_graph, sd35_kv_cond, sd35_kv_uncond,
				mut sd35_graph, unet_kv_pos, unet_kv_neg, mut unet_graph)!
			gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_cond_bf16, d_cond_f32, i64(lat_n64), 0,
				rt.stream), 'gen.step_cond.cast')!
			if need_cfg {
				gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_uncond_bf16, d_uncond_f32, i64(lat_n64), 0,
					rt.stream), 'gen.step_uncond.cast')!
			}
			if use_regional {
				rt.multi_apply_regional_zones_device(d_lat_bf16, lat_w, lat_h, lat_ch, lat_n,
					sigma, sigma_next, guidance, step_frac, d_cond_f32, d_zone_bf16, d_zone_f32,
					plan.regional_zones, zone_entries, stage.controlnets, ctrl_ptrs, gen_cfg,
					plan.spectral_balance, plan.token_merge_ratio, mut flux_scratch,
					unsafe { nil }, unsafe { nil })!
			}
			if use_ref_adain {
				multi_apply_reference_adain_device(pred_type, d_cond_f32, d_uncond_f32, d_lat_f32,
					eff_ref_lat, lat_n, lat_ch, int(hw64), sigma, need_cfg, plan.reference_guide,
					need_patchify, vae_cfg.z_channels, lat_h, lat_w, rt.stream)!
			}
			if use_pag {
				pag_unet_kv := if has_prompt_switch {
					unsafe { &gpu_sd_flux.GpuUnetCrossKvCache(nil) }
				} else {
					unet_kv_pos
				}
				rt.multi_dispatch_backbone_single(d_lat_bf16, lat_w, lat_h, sigma, sigma_next,
					guidance, step_pos_ctx, step_pos_len, step_pos_pool, d_uncond_bf16, step_frac,
					stage.controlnets, ctrl_ptrs, gen_cfg, plan.spectral_balance,
					plan.token_merge_ratio, true, mut flux_scratch, flux_kv_cond, sd35_kv_cond,
					pag_unet_kv)!
				gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_uncond_bf16, d_pert_f32, i64(lat_n64), 0,
					rt.stream), 'gen.step_pag.cast')!
			}
			multi_apply_guidance_gpu(plan, d_cond_f32, d_uncond_f32, d_pert_f32, d_cfg_f32, lat_n,
				lat_ch, int(hw64), lat_h, lat_w, guidance, need_cfg, rel_step, need_patchify,
				vae_cfg.z_channels, d_lat_bf16, d_cond_bf16, d_x0_f32, mut apg_state,
				d_guidance_pair, rt.stream)!
			multi_edm_precond_out_f32(plan.edm_precond, sigma, d_lat_f32, d_cfg_f32, d_x0_f32,
				lat_n64, lat_bytes, edm_skip, edm_out, rt.stream, 'gen.edm.out')!
			step_cache.store_gpu(rel_step, d_lat_f32, d_cfg_f32, d_cache_buf, lat_n, lat_bytes,
				rt.stream)!
		}

		// Convert model output (eps / v_prediction / flow) to denoised x0 on device.
		s64 := sigmas[step_idx]
		sn64 := sigmas[step_idx + 1]
		if stage.sampler in [.dpmpp_2m, .dpmpp_2m_sde, .unipc]
			|| (pred_type == .flow && stage.sampler in [.euler_a, .ddim]) {
			multi_convert_pred_to_x0_f32(pred_type, d_lat_f32, d_cfg_f32, d_x0_f32, lat_n64, s64,
				rt.stream)!
		} else if pred_type == .v_prediction && stage.sampler in [.euler, .euler_a, .heun, .ddim] {
			multi_convert_pred_to_eps_f32(pred_type, d_lat_f32, d_cfg_f32, d_x0_f32, d_cfg_f32,
				lat_n64, s64, rt.stream)!
		}

		dt := f32(dts[step_idx])
		h_prev_f32 := if h_prev_sigma > 0.0 && s64 > 0.0 {
			f32(math.log(h_prev_sigma) - math.log(s64))
		} else {
			f32(0.0)
		}
		d_prev_opt := if rel_step == 0 || h_prev_f32 == 0.0 {
			unsafe { &f32(nil) }
		} else {
			unsafe { &f32(d_prev_f32) }
		}
		match stage.sampler {
			.euler {
				gpu_weights.flow_euler_step_f32(unsafe { &f32(d_lat_f32) }, unsafe { &f32(d_cfg_f32) },
					unsafe { &f32(d_next_f32) }, i64(lat_n64), dt, rt.stream)!
			}
			.euler_a {
				if pred_type == .flow {
					// Rectified-flow ancestral step via VE equivalence: zero singularity at sigma=1.
					gpu_sd_flux.d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_cfg_f32) },
						unsafe { &f32(d_x0_f32) }, unsafe { &f32(d_cond_f32) }, i64(lat_n64),
						f32(1.0), f32(1.0), rt.stream), 'gen.euler_a.flow_eps')!
					gpu_sd_flux.d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_lat_f32) },
						unsafe { &f32(d_x0_f32) }, unsafe { &f32(d_uncond_f32) }, i64(lat_n64),
						f32(1.0), sigma, rt.stream), 'gen.euler_a.flow_to_ve')!
					gpu_sd_flux.d2_check_rc(cuda.diff_euler_a_step_f32(unsafe { &f32(d_uncond_f32) },
						unsafe { &f32(d_cond_f32) }, unsafe { &f32(d_next_f32) }, i64(lat_n64),
						sigma, sigma_next, f32(1.0), stage_seed, u32(step_idx), rt.stream),
						'gen.euler_a.flow')!
					gpu_sd_flux.d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_next_f32) },
						unsafe { &f32(d_x0_f32) }, unsafe { &f32(d_cfg_f32) }, i64(lat_n64),
						f32(1.0), -sigma_next, rt.stream), 'gen.euler_a.ve_to_flow')!
					d_next_f32, d_cfg_f32 = d_cfg_f32, d_next_f32
				} else {
					gpu_sd_flux.d2_check_rc(cuda.diff_euler_a_step_f32(unsafe { &f32(d_lat_f32) },
						unsafe { &f32(d_cfg_f32) }, unsafe { &f32(d_next_f32) }, i64(lat_n64),
						sigma, sigma_next, f32(1.0), stage_seed, u32(step_idx), rt.stream),
						'gen.euler_a')!
				}
			}
			.heun {
				gpu_weights.flow_euler_step_f32(unsafe { &f32(d_lat_f32) }, unsafe { &f32(d_cfg_f32) },
					unsafe { &f32(d_next_f32) }, i64(lat_n64), dt, rt.stream)!
				if sigma_next > 0.0 {
					d_heun_in, edm2_skip, edm2_out := multi_edm_precond_in_f32(plan.edm_precond,
						sigma_next, d_next_f32, d_x0_f32, lat_n64, rt.stream, 'gen.heun.edm_in')!
					gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_heun_in, d_lat_bf16, i64(lat_n64), 1,
						rt.stream), 'gen.heun_lat.cast')!
					rt.multi_dispatch_backbone_step(d_lat_bf16, lat_w, lat_h, sigma_next,
						f32(0.0), guidance, step_pos_ctx, step_pos_len, step_pos_pool, d_neg_ctx,
						neg_ctx_len, d_neg_pool, d_cond_bf16, d_uncond_bf16, need_cfg,
						step_frac_next, stage.sampler, stage.controlnets, ctrl_ptrs, gen_cfg,
						plan, has_prompt_switch, use_regional, use_ref_adain, use_pag, false,
						mut warmup, mut flux_scratch, flux_kv_cond, flux_kv_uncond,
						mut flux_graph, sd35_kv_cond, sd35_kv_uncond, mut sd35_graph,
						unet_kv_pos, unet_kv_neg, mut unet_graph)!
					gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_cond_bf16, d_cond_f32, i64(lat_n64), 0,
						rt.stream), 'gen.heun_cond.cast')!
					if need_cfg {
						gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_uncond_bf16, d_uncond_f32,
							i64(lat_n64), 0, rt.stream), 'gen.heun_uncond.cast')!
					}
					if use_regional {
						rt.multi_apply_regional_zones_device(d_lat_bf16, lat_w, lat_h, lat_ch,
							lat_n, sigma_next, f32(0.0), guidance, step_frac_next, d_cond_f32,
							d_zone_bf16, d_zone_f32, plan.regional_zones, zone_entries,
							stage.controlnets, ctrl_ptrs, gen_cfg, plan.spectral_balance,
							plan.token_merge_ratio, mut flux_scratch, unsafe { nil },
							unsafe { nil })!
					}
					if use_ref_adain {
						multi_apply_reference_adain_device(pred_type, d_cond_f32, d_uncond_f32,
							d_next_f32, eff_ref_lat, lat_n, lat_ch, int(hw64), sigma_next, need_cfg,
							plan.reference_guide, need_patchify, vae_cfg.z_channels, lat_h,
							lat_w, rt.stream)!
					}
					if use_pag {
						pag_unet_kv_h := if has_prompt_switch {
							unsafe { &gpu_sd_flux.GpuUnetCrossKvCache(nil) }
						} else {
							unet_kv_pos
						}
						rt.multi_dispatch_backbone_single(d_lat_bf16, lat_w, lat_h, sigma_next,
							f32(0.0), guidance, step_pos_ctx, step_pos_len, step_pos_pool,
							d_uncond_bf16, step_frac_next, stage.controlnets, ctrl_ptrs, gen_cfg,
							plan.spectral_balance, plan.token_merge_ratio, true, mut flux_scratch,
							flux_kv_cond, sd35_kv_cond, pag_unet_kv_h)!
						gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_uncond_bf16, d_pert_f32,
							i64(lat_n64), 0, rt.stream), 'gen.heun_pag.cast')!
					}
					apg_saved := apg_state
					multi_apply_guidance_gpu(plan, d_cond_f32, d_uncond_f32, d_pert_f32, d_x0_f32,
						lat_n, lat_ch, int(hw64), lat_h, lat_w, guidance, need_cfg, rel_step,
						need_patchify, vae_cfg.z_channels, d_lat_bf16, d_cond_bf16, d_cond_f32,
						mut apg_state, d_guidance_pair, rt.stream)!
					apg_state = apg_saved
					multi_edm_precond_out_f32(plan.edm_precond, sigma_next, d_next_f32, d_x0_f32,
						d_cond_f32, lat_n64, lat_bytes, edm2_skip, edm2_out, rt.stream,
						'gen.heun.edm_out')!
					if pred_type == .v_prediction {
						multi_convert_pred_to_eps_f32(pred_type, d_next_f32, d_x0_f32,
							d_cond_f32, d_x0_f32, lat_n64, sn64, rt.stream)!
					}
					gpu_sd_flux.d2_check_rc(cuda.diff_heun_step_f32(unsafe { &f32(d_lat_f32) },
						unsafe { &f32(d_cfg_f32) }, unsafe { &f32(d_x0_f32) },
						unsafe { &f32(d_next_f32) }, i64(lat_n64), dt, rt.stream), 'gen.heun')!
				}
			}
			.dpmpp_2m {
				alpha_r, b1, b2 := core.dpmpp_2m_coeffs(s64, sn64, h_prev_sigma)
				gpu_weights.dpmpp_2m_step_f32(unsafe { &f32(d_lat_f32) }, unsafe { &f32(d_x0_f32) },
					unsafe { &f32(d_prev_f32) }, unsafe { &f32(d_next_f32) }, i64(lat_n64),
					f32(alpha_r), f32((1.0 - alpha_r) * b1), f32((1.0 - alpha_r) * b2), rt.stream)!
				d_prev_f32, d_x0_f32 = d_x0_f32, d_prev_f32
			}
			.dpmpp_2m_sde {
				if pred_type == .flow {
					// Rectified-flow SDE via VE equivalence: exact (1 - sigma_next) x0 marginal.
					gpu_sd_flux.d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_lat_f32) },
						unsafe { &f32(d_x0_f32) }, unsafe { &f32(d_uncond_f32) }, i64(lat_n64),
						f32(1.0), sigma, rt.stream), 'gen.dpmpp_2m_sde.flow_to_ve')!
					gpu_sd_flux.d2_check_rc(cuda.diff_dpmpp_2m_sde_step_f32(unsafe { &f32(d_uncond_f32) },
						unsafe { &f32(d_x0_f32) }, d_prev_opt, unsafe { &f32(d_next_f32) },
						i64(lat_n64), sigma, sigma_next, h_prev_f32, f32(1.0), stage_seed,
						u32(step_idx), rt.stream), 'gen.dpmpp_2m_sde.flow')!
					gpu_sd_flux.d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_next_f32) },
						unsafe { &f32(d_x0_f32) }, unsafe { &f32(d_cfg_f32) }, i64(lat_n64),
						f32(1.0), -sigma_next, rt.stream), 'gen.dpmpp_2m_sde.ve_to_flow')!
					d_next_f32, d_cfg_f32 = d_cfg_f32, d_next_f32
				} else {
					gpu_sd_flux.d2_check_rc(cuda.diff_dpmpp_2m_sde_step_f32(unsafe { &f32(d_lat_f32) },
						unsafe { &f32(d_x0_f32) }, d_prev_opt, unsafe { &f32(d_next_f32) },
						i64(lat_n64), sigma, sigma_next, h_prev_f32, f32(1.0), stage_seed,
						u32(step_idx), rt.stream), 'gen.dpmpp_2m_sde')!
				}
				d_prev_f32, d_x0_f32 = d_x0_f32, d_prev_f32
			}
			.unipc {
				a_t := if pred_type == .flow { f32(1.0 - s64) } else { f32(1.0) }
				a_n := if pred_type == .flow { f32(1.0 - sn64) } else { f32(1.0) }
				if sigma_next <= 0.0 || sigma <= 0.0 {
					gpu_sd_flux.d2_check_rc(cuda.memcpy_async(d_next_f32, d_x0_f32, lat_bytes,
						cuda.cuda_memcpy_device_to_device, rt.stream), 'gen.unipc.term')!
					h_prev_unipc = f32(0.0)
				} else if a_t <= 0.0 || a_n <= 0.0 {
					gpu_weights.flow_euler_step_f32(unsafe { &f32(d_lat_f32) }, unsafe { &f32(d_cfg_f32) },
						unsafe { &f32(d_next_f32) }, i64(lat_n64), dt, rt.stream)!
					h_prev_unipc = f32(0.0)
				} else {
					hp_u := if rel_step == 0 || h_prev_unipc == 0.0 {
						f32(0.0)
					} else {
						h_prev_unipc
					}
					d_prev_u := if hp_u == 0.0 {
						unsafe { &f32(nil) }
					} else {
						unsafe { &f32(d_prev_f32) }
					}
					gpu_sd_flux.d2_check_rc(cuda.diff_unipc_bh2_step_f32(unsafe { &f32(d_lat_f32) },
						unsafe { &f32(d_x0_f32) }, d_prev_u, unsafe { &f32(d_next_f32) },
						i64(lat_n64), a_t, sigma, a_n, sigma_next, hp_u, 0, rt.stream),
						'gen.unipc')!
					lam_t := math.log(f64(a_t) / s64)
					lam_n := math.log(f64(a_n) / sn64)
					h_prev_unipc = f32(lam_n - lam_t)
				}
				d_prev_f32, d_x0_f32 = d_x0_f32, d_prev_f32
			}
			.ddim {
				if pred_type == .flow {
					// Deterministic Flow DDIM matches exact flow ODE step without VP ab_t clamp.
					gpu_weights.flow_euler_step_f32(unsafe { &f32(d_lat_f32) }, unsafe { &f32(d_cfg_f32) },
						unsafe { &f32(d_next_f32) }, i64(lat_n64), dt, rt.stream)!
				} else {
					ab_t, ab_n, sqrt_ab_t, inv_sqrt_ab_n := ddim_ve_vp_scales(s64, sn64)!
					gpu_sd_flux.d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_lat_f32) },
						unsafe { &f32(d_cfg_f32) }, unsafe { &f32(d_next_f32) }, i64(lat_n64),
						sqrt_ab_t, f32(0.0), rt.stream), 'gen.ddim.ve_to_vp')!
					gpu_sd_flux.d2_check_rc(cuda.diff_ddim_step_f32(unsafe { &f32(d_next_f32) },
						unsafe { &f32(d_cfg_f32) }, unsafe { &f32(d_x0_f32) }, i64(lat_n64), ab_t,
						ab_n, f32(0.0), stage_seed, u32(step_idx), rt.stream), 'gen.ddim')!
					gpu_sd_flux.d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_x0_f32) },
						unsafe { &f32(d_cfg_f32) }, unsafe { &f32(d_next_f32) }, i64(lat_n64),
						inv_sqrt_ab_n, f32(0.0), rt.stream), 'gen.ddim.vp_to_ve')!
				}
			}
		}

		// On-device latent-space inpaint masking (1-ch mask, non-aliasing output, zero host bounce).
		if has_lat_mask {
			c_base := if is_sd { f32(1.0) } else { f32(1.0) - sigma_next }
			gpu_sd_flux.d2_check_rc(cuda.diff_edm_precond_f32(unsafe { &f32(d_base_lat_f32) },
				unsafe { &f32(d_noise_f32) }, unsafe { &f32(d_known_f32) }, i64(lat_n64), c_base,
				sigma_next, rt.stream), 'gen.inpaint_known')!
			soft_flag := if plan.soft_blend.enabled { i32(1) } else { i32(0) }
			if need_patchify {
				multi_unpatchify_f32_via_bf16(d_next_f32, d_cond_f32, d_lat_bf16, d_cond_bf16,
					vae_cfg.z_channels, mask_h, mask_w, rt.stream, 'gen.f3_inpaint_unpatch_next')!
				multi_unpatchify_f32_via_bf16(d_known_f32, d_uncond_f32, d_lat_bf16, d_uncond_bf16,
					vae_cfg.z_channels, mask_h, mask_w, rt.stream, 'gen.f3_inpaint_unpatch_known')!
				gpu_sd_flux.d2_check_rc(cuda.diff_inpaint_blend_spatial_f32(unsafe { &f32(d_cond_f32) },
					unsafe { &f32(d_uncond_f32) }, unsafe { &f32(d_mask_f32) },
					unsafe { &f32(d_cfg_f32) }, i32(vae_cfg.z_channels), mask_hw, soft_flag,
					step_frac_next, plan.soft_blend.schedule_bias, plan.soft_blend.transition_contrast,
					plan.soft_blend.preservation_strength, rt.stream), 'gen.f3_inpaint_blend')!
				multi_patchify_f32_via_bf16(d_cfg_f32, d_lat_f32, d_lat_bf16, d_cond_bf16,
					vae_cfg.z_channels, mask_h, mask_w, rt.stream, 'gen.f3_inpaint_repatch')!
			} else {
				gpu_sd_flux.d2_check_rc(cuda.diff_inpaint_blend_spatial_f32(unsafe { &f32(d_next_f32) },
					unsafe { &f32(d_known_f32) }, unsafe { &f32(d_mask_f32) },
					unsafe { &f32(d_lat_f32) }, i32(lat_ch), mask_hw, soft_flag, step_frac_next,
					plan.soft_blend.schedule_bias, plan.soft_blend.transition_contrast,
					plan.soft_blend.preservation_strength, rt.stream), 'gen.inpaint_blend')!
			}
		} else {
			d_lat_f32, d_next_f32 = d_next_f32, d_lat_f32
		}
		_ = multi_maybe_emit_preview(rt, d_lat_f32, d_cfg_f32, d_lat_bf16, d_cond_bf16,
			need_patchify, vae_cfg.z_channels, lat_n, lat_ch, lat_h, lat_w, rel_step,
			total_steps)!
		h_prev_sigma = s64
		if rt.progress_cb != unsafe { nil } {
			rt.progress_cb(rel_step + 1, stage.steps - start_idx)
		}
	}
	gpu_weights.flush_nonfinite_count(d_nf, 'generate_gpu.stage${stage_idx}', rt.stream)!

	if stage_idx < plan.stages.len - 1 {
		mut out_lat := []f32{len: lat_n}
		gpu_sd_flux.d2_check_rc(cuda.stream_synchronize(rt.stream), 'gen.stage_sync')!
		gpu_sd_flux.d2_check_rc(cuda.memcpy_sync(out_lat.data, d_lat_f32, lat_bytes,
			cuda.cuda_memcpy_device_to_host), 'gen.stage_d2h')!
		return out_lat, lat_w, lat_h, voidptr(unsafe { nil })
	}
	fl_bf16 := final_scope.alloc(lat_bf16_bytes)!
	gpu_sd_flux.d2_check_rc(cuda.diff_cast_bf16_f32(d_lat_f32, fl_bf16, i64(lat_n64), 1, rt.stream),
		'gen.final_lat.cast')!
	return []f32{}, lat_w, lat_h, fl_bf16
}
