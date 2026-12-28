// Qwen-Image 2.1 Fun-ControlNet-Union (VACE parallel chain) loader, arch guard,
// 129-channel latent packer, dynamic ControlNet resolver, and GPU forward pass.
// Supports both dense BF16 and EXL3 5-bit (.trellis/.suh/.svh) single-file
// safetensors while preserving exact tensor key names (including .to_out.0).
// Reuses existing Qwen-Image 2.1 linear/norm/mRoPE/SDPA primitives directly.
module diffusion

import cuda
import math
import os

pub const qwen21_fun_control_layers = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
pub const qwen21_fun_in_channels = 129
pub const qwen21_fun_latent_channels = 64

// is_qwen21_fun_controlnet_header reports whether a safetensors header matches
// the Qwen-Image 2.1 Fun-ControlNet-Union layout (control_img_in + control_blocks.0).
pub fn is_qwen21_fun_controlnet_header(hdr &SafetensorsHeader) bool {
	if hdr == unsafe { nil } {
		return false
	}
	has_in := 'control_img_in.weight' in hdr.tensors || 'control_img_in.trellis' in hdr.tensors
	if !has_in {
		return false
	}
	for k, _ in hdr.tensors {
		if k.starts_with('control_blocks.0.after_proj.')
			|| k.starts_with('control_blocks.0.before_proj.') {
			return true
		}
	}
	return false
}

// is_qwen21_fun_controlnet_weights reports whether loaded GPU weights hold a
// Qwen-Image 2.1 Fun-ControlNet-Union parallel chain.
pub fn is_qwen21_fun_controlnet_weights(w &GpuModelWeights) bool {
	if w == unsafe { nil } {
		return false
	}
	has_in := 'control_img_in.weight' in w.dense_tensors || 'control_img_in' in w.exl3_layers
	if !has_in {
		return false
	}
	return 'control_blocks.0.after_proj.weight' in w.dense_tensors
		|| 'control_blocks.0.before_proj.weight' in w.dense_tensors
		|| 'control_blocks.0.after_proj' in w.exl3_layers
		|| 'control_blocks.0.before_proj' in w.exl3_layers
}

// validate_qwen21_fun_controlnet_header verifies a safetensors header is a valid
// Qwen-Image 2.1 Fun-ControlNet-Union checkpoint and fails closed on SD1.5/SDXL/
// Flux/SD3.5 or malformed files.
pub fn validate_qwen21_fun_controlnet_header(hdr &SafetensorsHeader) ! {
	if hdr == unsafe { nil } {
		return error('qwen21_fun_ctrl: nil safetensors header')
	}
	arch := classify_controlnet_arch_from_header(hdr)
	if arch != 'qwen_image_21' {
		return error('ControlNet arch mismatch: file classified as "${arch}", expected "qwen_image_21" for Qwen-Image 2.1')
	}
	if !is_qwen21_fun_controlnet_header(hdr) {
		return error('ControlNet is missing Qwen-Image 2.1 Fun-ControlNet tensors (control_img_in / control_blocks.0.{before_proj,after_proj})')
	}
	if info := hdr.tensors['control_img_in.weight'] {
		if info.shape.len != 2 || int(info.shape[1]) != qwen21_fun_in_channels {
			return error('control_img_in.weight shape ${info.shape} expected [hidden, ${qwen21_fun_in_channels}]')
		}
	} else if info := hdr.tensors['control_img_in.suh'] {
		if info.shape.len < 1 || info.shape[0] <= 0 || int(info.shape[0]) != qwen21_fun_in_channels {
			return error('control_img_in.suh shape ${info.shape} expected [${qwen21_fun_in_channels}]')
		}
	}
	if 'control_blocks.0.before_proj.weight' !in hdr.tensors
		&& 'control_blocks.0.before_proj.trellis' !in hdr.tensors {
		return error('Qwen-Image 2.1 Fun-ControlNet missing control_blocks.0.before_proj')
	}
	if 'control_blocks.0.after_proj.weight' !in hdr.tensors
		&& 'control_blocks.0.after_proj.trellis' !in hdr.tensors {
		return error('Qwen-Image 2.1 Fun-ControlNet missing control_blocks.0.after_proj')
	}
	req_block_subs := ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'img_mlp.gate_layer',
		'img_mlp.proj', 'img_mlp.out']
	for sub in req_block_subs {
		k_w := 'control_blocks.0.${sub}.weight'
		k_t := 'control_blocks.0.${sub}.trellis'
		if k_w !in hdr.tensors && k_t !in hdr.tensors {
			return error('Qwen-Image 2.1 Fun-ControlNet missing required control_blocks.0.${sub}')
		}
	}
}

fn qwen21_fun_has_after_proj(w &GpuModelWeights, k int) bool {
	return 'control_blocks.${k}.after_proj.weight' in w.dense_tensors
		|| 'control_blocks.${k}.after_proj' in w.exl3_layers
}

fn qwen21_fun_after_proj_key(k int) string {
	return 'control_blocks.${k}.after_proj'
}

// count_qwen21_fun_control_blocks counts contiguous control_blocks.{k} entries
// present in loaded weights (16 for canonical Qwen-Image 2.1 Fun-ControlNet-Union).
pub fn count_qwen21_fun_control_blocks(w &GpuModelWeights) int {
	if w == unsafe { nil } {
		return 0
	}
	mut k := 0
	for k < 64 {
		if !qwen21_fun_has_after_proj(w, k) {
			break
		}
		k++
	}
	return k
}

// qwen21_fun_control_layer_indices maps each control block k to its target base
// DiT layer index (0, 2, 4, ..., 30), bounded strictly to < num_dit_layers.
pub fn qwen21_fun_control_layer_indices(num_ctrl_blocks int, num_dit_layers int) []int {
	if num_ctrl_blocks <= 0 || num_dit_layers <= 0 {
		return []int{}
	}
	mut out := []int{cap: num_ctrl_blocks}
	for k := 0; k < num_ctrl_blocks; k++ {
		target := if k < qwen21_fun_control_layers.len {
			qwen21_fun_control_layers[k]
		} else {
			k * 2
		}
		if target < num_dit_layers {
			out << target
		}
	}
	return out
}

// qwen21_fun_inject_hints_at_layer_f32 adds the matching VACE hint[k] * scale
// onto joint_hidden right after base transformer_blocks[layer_idx].
// Returns true if a control hint was injected at layer_idx, false otherwise.
pub fn qwen21_fun_inject_hints_at_layer_f32(mut joint_hidden []f32, hints [][]f32, control_layers []int, layer_idx int, scale f32) !bool {
	if !is_finite_f32(scale) || scale < f32(0.0) {
		return error('qwen21_fun_inject_hints_at_layer_f32: scale must be finite and >= 0.0, got ${scale}')
	}
	if hints.len != control_layers.len {
		return error('qwen21_fun_inject_hints_at_layer_f32: hints (${hints.len}) != control_layers (${control_layers.len})')
	}
	if scale == 0.0 {
		return false
	}
	for k, target_l in control_layers {
		if target_l != layer_idx {
			continue
		}
		hint := hints[k]
		if hint.len != joint_hidden.len {
			return error('qwen21_fun_inject_hints_at_layer_f32: hint[${k}] len ${hint.len} != joint len ${joint_hidden.len}')
		}
		for i := 0; i < joint_hidden.len; i++ {
			hv := hint[i]
			if !is_finite_f32(hv) {
				return error('qwen21_fun_inject_hints_at_layer_f32: non-finite hint[${k}][${i}]')
			}
			joint_hidden[i] += hv * scale
		}
		return true
	}
	return false
}

// load_gpu_qwen21_fun_controlnet_weights streams a single-file Qwen-Image 2.1
// Fun-ControlNet-Union safetensors (dense BF16 and/or EXL3 5-bit .trellis/.suh/
// .svh) onto device while preserving exact tensor names (including .to_out.0).
fn load_gpu_qwen21_fun_controlnet_weights(path string, stream cuda.Stream) !GpuModelWeights {
	hdr := read_safetensors_header(path)!
	validate_qwen21_fun_controlnet_header(&hdr)!
	if bad_key := has_unsupported_exl3_qweight_suffix_opt(&hdr) {
		return error('Qwen Fun-ControlNet ${path} uses unsupported EXL3 tensor layout (${bad_key}); runtime requires .trellis/.suh/.svh triplets')
	}
	mut exl3_prefixes := []string{}
	mut exl3_seen := map[string]bool{}
	mut keys := hdr.tensors.keys()
	keys.sort()
	for k in keys {
		for sfx in ['.trellis', '.suh', '.svh'] {
			if k.ends_with(sfx) {
				pfx := k[..k.len - sfx.len]
				if pfx.len == 0 {
					return error('Qwen Fun-ControlNet ${path} has empty EXL3 prefix for ${k}')
				}
				if pfx !in exl3_seen {
					exl3_seen[pfx] = true
					exl3_prefixes << pfx
				}
				break
			}
		}
	}
	mut w := GpuModelWeights{
		arch:                .qwen_image_21
		fp8_stream:          stream
		allow_unscaled_fp8:  detect_unscaled_fp8_policy(&hdr)
		use_native_fp8_gemm: detect_native_fp8_gemm_policy(&hdr)
		svdquant_group_size: detect_svdquant_group_size(&hdr)
	}
	mut extra_ptrs := []voidptr{}
	mut stage := []u8{len: int(gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)
	mut exl3_descs := []Exl3LinearDesc{cap: exl3_prefixes.len}

	mut f := os.open(path)!
	defer {
		f.close()
	}

	for pfx in exl3_prefixes {
		desc := build_single_file_exl3_desc(&hdr, pfx) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		if desc.name in w.exl3_layers {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return error('Qwen Fun-ControlNet ${path} has duplicate EXL3 key ${desc.name}')
		}
		upload_singlefile_exl3_layer(mut f, &hdr, &desc, mut w, mut extra_ptrs, mut stage,
			stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		exl3_descs << desc
	}

	for k in keys {
		if is_exl3_aux_suffix(k) {
			continue
		}
		if k in w.dense_tensors {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return error('Qwen Fun-ControlNet ${path} has duplicate dense key ${k}')
		}
		buf := stream_tensor_to_gpu(mut f, &hdr, k, mut stage, stream) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		if is_bf16_dtype(buf.dtype) && buf.bytes > max_bf16 {
			max_bf16 = buf.bytes
		}
		w.total_vram_bytes = checked_add_u64(w.total_vram_bytes, buf.bytes) or {
			cuda.free_device(buf.dev_ptr)
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.dense_tensors[k] = buf
	}

	ws_bytes := if exl3_descs.len > 0 {
		compute_exl3_workspace_bytes(exl3_descs, max_bf16, gpu_weights_default_workspace_rows) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	} else {
		compute_bounded_cast_bytes(max_bf16)
	}
	if ws_bytes > 0 {
		ensure_gpu_workspace(mut w, ws_bytes) or {
			rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	}
	return w
}

// resolve_live_qwen_controlnet dynamically resolves and loads (or reuses via
// complete cache key model|path|mtime_sec) the requested Qwen-Image 2.1
// ControlNet (Fun-ControlNet-Union EXL3/BF16 or legacy dense ControlNet).
// Fails closed if enabled units reference distinct ControlNet models or if an
// SD1.5/SDXL/Flux/SD3.5 ControlNet is selected for Qwen 2.1.
pub fn resolve_live_qwen_controlnet(mut eng DiffusionEngine, mut rt GpuQwenImageRuntime, plan &WorkflowPlan) !bool {
	if plan == unsafe { nil } {
		return false
	}
	mut req_model := ''
	mut found := false
	for st in plan.stages {
		for u in st.controlnets {
			if !u.enabled || u.weight <= 0.0 {
				continue
			}
			m := u.model.trim_space()
			if m.len == 0 {
				return error('Qwen-Image 2.1 ControlNet unit missing model name')
			}
			if !found {
				req_model = m
				found = true
			} else if m != req_model {
				return error('Qwen-Image 2.1 runtime supports one active ControlNet model per request, got distinct models "${req_model}" and "${m}"')
			}
		}
	}
	if !found {
		return false
	}
	cn_dir := eng.cfg.controlnet_dir.trim_space()
	if cn_dir.len == 0 {
		return error('controlnet_dir is not configured for Qwen ControlNet "${req_model}"')
	}
	cn_path := resolve_controlnet_safetensors_path(cn_dir, req_model)!
	detected_arch := classify_controlnet_arch_from_path(cn_path)
	if detected_arch != 'qwen_image_21' {
		return error('ControlNet "${req_model}" arch mismatch: detected "${detected_arch}", Qwen-Image 2.1 requires "qwen_image_21"')
	}
	mtime := os.file_last_mod_unix(cn_path)
	fsize := os.file_size(cn_path)
	cache_key := '${req_model}|${cn_path}|${mtime}|${fsize}'
	if rt.has_controlnet && rt.controlnet_cache_key == cache_key {
		return true
	}
	$if cuda ? {
		if !rt.has_stream || rt.stream == unsafe { nil } {
			return error('resolve_live_qwen_controlnet: runtime stream not initialized')
		}
		hdr := read_safetensors_header(cn_path)!
		mut loaded := if is_qwen21_fun_controlnet_header(&hdr) {
			load_gpu_qwen21_fun_controlnet_weights(cn_path, rt.stream)!
		} else {
			mut w := load_gpu_safetensors_subset(cn_path, '', rt.stream)!
			w.arch = rt.arch
			w
		}
		if rt.has_controlnet {
			rc_sync := cuda.stream_synchronize(rt.stream)
			if rc_sync != 0 {
				free_gpu_weights(mut loaded)
				return error('resolve_live_qwen_controlnet: stream_synchronize before swap failed rc=${rc_sync}')
			}
			if rt.controlnet_weights != unsafe { nil } {
				mut old_cn := unsafe { rt.controlnet_weights }
				free_gpu_weights(mut old_cn)
				rt.controlnet_weights = unsafe { nil }
			}
		}
		rt.controlnet_weights = box_gpu_weights(mut loaded)
		rt.has_controlnet = true
		rt.controlnet_cache_key = cache_key
		return true
	} $else {
		return error('resolve_live_qwen_controlnet: loading ControlNet "${req_model}" requires a CUDA build')
	}
}

// run_qwen_wired_generate executes wired Qwen-Image generation after resolving
// LoRAs/embeddings and any dynamically requested Qwen-Image 2.1 ControlNet.
fn run_qwen_wired_generate(mut eng DiffusionEngine, mut active_rt GpuQwenImageRuntime, model_name string, arch DiffusionArch, plan &WorkflowPlan, seed i64, init_image ?DecodedPixels, mask ?DecodedPixels, control_maps []EncodedImage) !EncodedImage {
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
		// Prevent sticky ControlNet state from leaking across requests without control_maps,
		// while preserving cached controlnet_weights/controlnet_cache_key for reuse.
		active_rt.has_controlnet = false
	}
	defer {
		if !swapped_cn {
			active_rt.has_controlnet = saved_has_cn
		}
	}
	mut neg_emb_patch := PromptEmbeddingPatch{}
	if plan.negative_prompt.trim_space().len > 0 && eng.embeddings.entries.len > 0 {
		neg_emb_patch = resolve_arch_embedding_patch(&eng.embeddings, plan.negative_prompt,
			[]EmbeddingUnit{}, arch)!
	}
	active_rt.neg_emb_patch = &neg_emb_patch
	defer {
		active_rt.neg_emb_patch = unsafe { nil }
	}
	return active_rt.generate_gpu(plan, seed, init_image, mask, control_maps, loras_by_key,
		lora_epoch, &emb_patch, true)
}

// qwen21_fun_prepare_control_129_device encodes the control image through the
// VAE directly to device BF16 [64, lat_h, lat_w] and packs [img_len, 129] BF16
// conditioning on device via diff_pack_control_129_bf16 (zero full-latent D2H).
fn qwen21_fun_prepare_control_129_device(mut rt GpuQwenImageRuntime, unit &ControlNetUnit, ctrl_img &DecodedPixels, stage_w int, stage_h int, lat_h int, lat_w int, raw_mask []f32, init_lat []f32, mut scope GpuBufScope) !voidptr {
	z_dim := rt.vae_cfg.z_dim
	if z_dim != qwen21_fun_latent_channels {
		return error('qwen21_fun: expected VAE z_dim=${qwen21_fun_latent_channels}, got ${z_dim}')
	}
	if lat_h <= 0 || lat_w <= 0 {
		return error('qwen21_fun: invalid latent dims ${lat_w}x${lat_h}')
	}
	resized := resize_pixels_with_mode(ctrl_img, stage_w, stage_h, unit.resize_mode)
	d_nf := unsafe { &int(rt.d_nonfinite) }
	d_ctrl_bf16, enc_h, enc_w := gpu_qwen_vae_encode_device(mut rt.vae_weights, &rt.vae_cfg,
		&resized, d_nf, rt.stream)!
	defer {
		sync_stream_log(rt.stream, 'qwen21_fun.ctrl_bf16_defer')
		cuda.free_device(d_ctrl_bf16)
	}
	if enc_h != lat_h || enc_w != lat_w {
		return error('qwen21_fun: control VAE encode shape mismatch (${enc_w}x${enc_h} != ${lat_w}x${lat_h})')
	}
	hw := lat_h * lat_w
	out_elems := checked_mul_u64(u64(hw), u64(qwen21_fun_in_channels))!
	out_bytes := checked_mul_u64(out_elems, u64(2))!
	d_out_bf16 := scope.alloc(out_bytes)!
	mark := scope.save_mark()
	defer {
		sync_stream_log(rt.stream, 'qwen21_fun.pack_temps_defer')
		scope.restore_mark(mark)
	}
	// Fun-ControlNet-Union channel 64 expects keep-mask = 1.0 - raw_mask and
	// channels 65..128 expect init_lat * keep_mask; diff_pack_control_129_bf16
	// computes both directly on device.
	mut raw_mask_ptr := unsafe { &f32(nil) }
	mut init_bf16_ptr := voidptr(unsafe { nil })
	if raw_mask.len == hw && init_lat.len == z_dim * hw {
		mask_bytes := checked_mul_u64(u64(hw), u64(sizeof(f32)))!
		d_mask_f32 := scope.alloc(mask_bytes)!
		qp_h2d_f32(d_mask_f32, raw_mask, rt.stream, 'qwen21_fun.raw_mask')!
		init_f32_bytes := checked_mul_u64(u64(init_lat.len), u64(sizeof(f32)))!
		d_init_f32 := scope.alloc(init_f32_bytes)!
		qp_h2d_f32(d_init_f32, init_lat, rt.stream, 'qwen21_fun.init_lat')!
		d_init_bf16 := scope.alloc(checked_mul_u64(u64(init_lat.len), u64(2))!)!
		qwen_dit_checked_ok(cuda.diff_cast_bf16_f32(d_init_f32, d_init_bf16, i64(init_lat.len),
			1, rt.stream), 'qwen21_fun.init_lat_cast')!
		raw_mask_ptr = unsafe { &f32(d_mask_f32) }
		init_bf16_ptr = d_init_bf16
	}
	reset_nonfinite_count(d_nf, rt.stream)!
	qwen_dit_checked_ok(cuda.diff_pack_control_129_bf16(d_ctrl_bf16, raw_mask_ptr, init_bf16_ptr,
		d_out_bf16, i32(z_dim), i32(hw), rt.stream), 'qwen21_fun.pack_ctrl129')!
	check_finite_bf16_accum(d_out_bf16, i64(out_elems), d_nf, rt.stream)!
	flush_nonfinite_count(d_nf, 'qwen21_fun.pack_ctrl129', rt.stream)!
	return d_out_bf16
}

// qwen21_fun_scatter_img_tokens builds a joint-shaped [cond_len + img_len, hidden]
// BF16 buffer with text positions strictly zeroed and image tokens copied to
// offset cond_len.
fn qwen21_fun_scatter_img_tokens(d_img_tok voidptr, d_joint_out voidptr, cond_len int, img_len int, hidden int, stream cuda.Stream) ! {
	pref_bytes := checked_mul_u64(checked_mul_u64(u64(cond_len), u64(hidden))!, u64(2))!
	img_bytes := checked_mul_u64(checked_mul_u64(u64(img_len), u64(hidden))!, u64(2))!
	qwen_dit_checked_ok(cuda.memset_async(d_joint_out, 0, pref_bytes, stream),
		'qwen21_fun.scatter_zero_txt')!
	qwen_dit_checked_ok(cuda.memcpy_async(gpu_ptr_add(d_joint_out, pref_bytes), d_img_tok,
		img_bytes, cuda.cuda_memcpy_device_to_device, stream), 'qwen21_fun.scatter_copy_img')!
}

// qwen21_fun_control_block_forward runs a single Qwen-Image 2.1 Fun-ControlNet
// transformer block k on joint tokens [total_len, hidden], reusing the exact
// base DiT shared modulation, 3D mRoPE positions, and block-causal SDPA.
// Works seamlessly for both EXL3 5-bit and dense BF16 weights.
fn qwen21_fun_control_block_forward(mut cn_w GpuModelWeights, mut tc QwenDitTensorCache, cfg &QwenDitConfig, k int, d_cur voidptr, d_nxt voidptr, d_norm_tmp voidptr, d_norm voidptr, d_q voidptr, d_k voidptr, d_v voidptr, d_attn voidptr, d_proj voidptr, d_g voidptr, d_p voidptr, d_act voidptr, scale_msa voidptr, gate_msa voidptr, scale_mlp voidptr, gate_mlp voidptr, d_joint_pos voidptr, cond_len int, total_len int, attn_backend AttentionBackend, use_hadamard bool, loras map[string][]GpuLoraAdapter, stream cuda.Stream) ! {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	n_h := cfg.num_attention_heads
	hd := cfg.attention_head_dim
	eps := f32(cfg.eps)
	theta := f32(cfg.rope_theta)
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))
	pfx := 'control_blocks.${k}'

	qwen_dit_ln_scale_bf16(d_cur, scale_msa, d_norm_tmp, d_norm, total_len, h, eps, stream)!
	qwen_dit_linear_bf16(mut cn_w, mut tc, ['${pfx}.attn.to_q'], d_norm, d_q, total_len, h, h,
		loras, stream)!
	qwen_dit_linear_bf16(mut cn_w, mut tc, ['${pfx}.attn.to_k'], d_norm, d_k, total_len, h, h,
		loras, stream)!
	qwen_dit_linear_bf16(mut cn_w, mut tc, ['${pfx}.attn.to_v'], d_norm, d_v, total_len, h, h,
		loras, stream)!

	d_nq := tc.get_bf16(&cn_w, ['${pfx}.attn.norm_q.weight'], stream)!
	d_nk := tc.get_bf16(&cn_w, ['${pfx}.attn.norm_k.weight'], stream)!
	qwen_dit_checked_ok(cuda.diff_rmsnorm_per_head_bf16(d_q, d_nq, total_len, n_h, hd, eps, stream),
		'${pfx}.norm_q')!
	qwen_dit_checked_ok(cuda.diff_rmsnorm_per_head_bf16(d_k, d_nk, total_len, n_h, hd, eps, stream),
		'${pfx}.norm_k')!

	mrope_3d_interleaved_bf16(d_q, unsafe { &int(d_joint_pos) }, total_len, n_h, hd,
		cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta, stream)!
	mrope_3d_interleaved_bf16(d_k, unsafe { &int(d_joint_pos) }, total_len, n_h, hd,
		cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta, stream)!

	// Exact block-causal attention: text prefix [0..cond_len) causal, image tokens attend all.
	qwen_dit_sdpa_dispatch(d_q, d_k, d_v, d_attn, total_len, total_len, n_h, hd, cond_len,
		sm_scale, attn_backend, use_hadamard, stream)!
	qwen_dit_linear_bf16(mut cn_w, mut tc, ['${pfx}.attn.to_out.0', '${pfx}.attn.to_out'], d_attn,
		d_proj, total_len, h, h, loras, stream)!
	qwen_dit_gated_res_ln_scale_bf16(d_cur, d_proj, gate_msa, scale_mlp, d_nxt, d_norm, d_norm_tmp,
		total_len, h, eps, stream)!

	qwen_dit_linear_bf16(mut cn_w, mut tc, ['${pfx}.img_mlp.gate_layer'], d_norm, d_g, total_len,
		h, inter, loras, stream)!
	qwen_dit_linear_bf16(mut cn_w, mut tc, ['${pfx}.img_mlp.proj'], d_norm, d_p, total_len, h,
		inter, loras, stream)!
	qwen_dit_checked_ok(cuda.diff_swiglu_bf16(d_g, d_p, d_act, total_len, inter, 0, stream),
		'${pfx}.swiglu')!
	qwen_dit_linear_bf16(mut cn_w, mut tc, ['${pfx}.img_mlp.out'], d_act, d_proj, total_len, inter,
		h, loras, stream)!
	gated_residual_bf16(d_nxt, d_proj, gate_mlp, d_cur, total_len, h, stream)!
}

// qwen21_fun_forward_control runs the full Qwen-Image 2.1 Fun-ControlNet-Union
// VACE parallel chain for one batch sample (txt_hidden [cond_len, h], img_hidden
// [img_len, h], control_129 [img_len, 129]), returning image-token hint slices
// aligned to base DiT layer indices [0..cfg.num_layers-1].
// All device allocations are owned by caller-supplied scope.
fn qwen21_fun_forward_control(mut cn_w GpuModelWeights, mut tc QwenDitTensorCache, cfg &QwenDitConfig, d_txt_in voidptr, d_img_in voidptr, d_control_129 voidptr, scale_msa voidptr, gate_msa voidptr, scale_mlp voidptr, gate_mlp voidptr, d_joint_pos voidptr, cond_len int, img_len int, attn_backend AttentionBackend, use_hadamard bool, loras map[string][]GpuLoraAdapter, mut scope GpuBufScope, stream cuda.Stream) ![]voidptr {
	if !is_qwen21_fun_controlnet_weights(&cn_w) {
		return error('qwen21_fun_forward_control: weights lack control_img_in / control_blocks.0')
	}
	if d_txt_in == unsafe { nil } || d_img_in == unsafe { nil } || d_control_129 == unsafe { nil }
		|| d_joint_pos == unsafe { nil } {
		return error('qwen21_fun_forward_control: required device pointers must be non-nil')
	}
	if cond_len <= 0 || img_len <= 0 {
		return error('qwen21_fun_forward_control: invalid seq dims cond_len=${cond_len} img_len=${img_len}')
	}
	num_blocks := count_qwen21_fun_control_blocks(&cn_w)
	if num_blocks == 0 {
		return error('qwen21_fun_forward_control: zero control_blocks.{k} found')
	}
	ctrl_layers := qwen21_fun_control_layer_indices(num_blocks, cfg.num_layers)
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	total_len_u64 := checked_add_u64(u64(cond_len), u64(img_len))!
	if total_len_u64 > u64(2147483647) {
		return error('qwen21_fun_forward_control: total_len overflow (${cond_len} + ${img_len})')
	}
	total_len := int(total_len_u64)
	pref_bytes := checked_mul_u64(checked_mul_u64(u64(cond_len), u64(h))!, u64(2))!
	img_bytes := checked_mul_u64(checked_mul_u64(u64(img_len), u64(h))!, u64(2))!
	joint_elems := i64(total_len) * i64(h)
	mlp_elems := i64(total_len) * i64(inter)

	d_ctrl_img := qwen_dit_arena_bf16(mut scope, i64(img_len) * i64(h))!
	d_c_joint := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_x_joint := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_c_cur := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_c_nxt := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_norm_tmp := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_norm := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_q := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_k := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_v := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_attn := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_proj := qwen_dit_arena_bf16(mut scope, joint_elems)!
	d_g := qwen_dit_arena_bf16(mut scope, mlp_elems)!
	d_p := qwen_dit_arena_bf16(mut scope, mlp_elems)!
	d_act := qwen_dit_arena_bf16(mut scope, mlp_elems)!

	// 1. Project 129-ch control latents -> [img_len, h] and scatter into joint buffer (text = 0).
	qwen_dit_linear_bf16(mut cn_w, mut tc, ['control_img_in'], d_control_129, d_ctrl_img, img_len,
		qwen21_fun_in_channels, h, loras, stream)!
	qwen21_fun_scatter_img_tokens(d_ctrl_img, d_c_joint, cond_len, img_len, h, stream)!

	// 2. Assemble x_joint = [txt_hidden ; img_hidden].
	qwen_dit_checked_ok(cuda.memcpy_async(d_x_joint, d_txt_in, pref_bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'qwen21_fun.x_joint_txt')!
	qwen_dit_checked_ok(cuda.memcpy_async(gpu_ptr_add(d_x_joint, pref_bytes), d_img_in, img_bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'qwen21_fun.x_joint_img')!

	// 3. Block 0 entry: c = before_proj(c_joint) + x_joint.
	qwen_dit_linear_bf16(mut cn_w, mut tc, ['control_blocks.0.before_proj'], d_c_joint, d_c_nxt,
		total_len, h, h, loras, stream)!
	qwen_dit_checked_ok(cuda.diff_add_bias_bf16(d_c_nxt, d_x_joint, d_c_cur, total_len, h, 0,
		1.0, stream), 'qwen21_fun.before_proj_add')!

	// 4. Run parallel control blocks 0..num_blocks-1 and emit after_proj image hints.
	mut layer_hints := []voidptr{len: cfg.num_layers, init: unsafe { nil }}
	mut after_keys := []string{len: 1}
	for k := 0; k < num_blocks; k++ {
		if k >= ctrl_layers.len {
			break
		}
		target_l := ctrl_layers[k]
		qwen21_fun_control_block_forward(mut cn_w, mut tc, cfg, k, d_c_cur, d_c_nxt, d_norm_tmp,
			d_norm, d_q, d_k, d_v, d_attn, d_proj, d_g, d_p, d_act, scale_msa, gate_msa, scale_mlp,
			gate_mlp, d_joint_pos, cond_len, total_len, attn_backend, use_hadamard, loras, stream)!
		// Run after_proj only on image tokens [cond_len..total_len) to save cond_len rows of VRAM & compute.
		d_hint_img := qwen_dit_arena_bf16(mut scope, i64(img_len) * i64(h))!
		after_keys[0] = qwen21_fun_after_proj_key(k)
		qwen_dit_linear_bf16(mut cn_w, mut tc, after_keys,
			gpu_ptr_add(d_c_cur, pref_bytes), d_hint_img, img_len, h, h, loras, stream)!
		layer_hints[target_l] = d_hint_img
	}
	return layer_hints
}
