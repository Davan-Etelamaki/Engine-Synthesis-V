// Qwen-Image 2.1 Fun-ControlNet-Union (VACE parallel chain) loader, arch guard,
// 129-channel latent packer, dynamic ControlNet resolver, and GPU forward pass.
// Supports both dense BF16 and EXL3 5-bit (.trellis/.suh/.svh) single-file
// safetensors while preserving exact tensor key names (including .to_out.0).
// Reuses existing Qwen-Image 2.1 linear/norm/mRoPE/SDPA primitives directly.
module gpu_qwen

import cuda
import math
import os
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

pub const qwen21_fun_control_layers = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
pub const qwen21_fun_in_channels = 129
pub const qwen21_fun_latent_channels = 64

// is_qwen21_fun_controlnet_header reports whether a safetensors header matches
// the Qwen-Image 2.1 Fun-ControlNet-Union layout (control_img_in + control_blocks.0).
pub fn is_qwen21_fun_controlnet_header(hdr &core.SafetensorsHeader) bool {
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
pub fn is_qwen21_fun_controlnet_weights(w &gpu_weights.GpuModelWeights) bool {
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
pub fn validate_qwen21_fun_controlnet_header(hdr &core.SafetensorsHeader) ! {
	if hdr == unsafe { nil } {
		return error('qwen21_fun_ctrl: nil safetensors header')
	}
	arch := core.classify_controlnet_arch_from_header(hdr)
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

fn qwen21_fun_has_after_proj(w &gpu_weights.GpuModelWeights, k int) bool {
	return 'control_blocks.${k}.after_proj.weight' in w.dense_tensors
		|| 'control_blocks.${k}.after_proj' in w.exl3_layers
}

fn qwen21_fun_after_proj_key(k int) string {
	return 'control_blocks.${k}.after_proj'
}

// count_qwen21_fun_control_blocks counts contiguous control_blocks.{k} entries
// present in loaded weights (16 for canonical Qwen-Image 2.1 Fun-ControlNet-Union).
pub fn count_qwen21_fun_control_blocks(w &gpu_weights.GpuModelWeights) int {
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

// load_gpu_qwen21_fun_controlnet_weights streams a single-file Qwen-Image 2.1
// Fun-ControlNet-Union safetensors (dense BF16 and/or EXL3 5-bit .trellis/.suh/
// .svh) onto device while preserving exact tensor names (including .to_out.0).
pub fn load_gpu_qwen21_fun_controlnet_weights(path string, stream cuda.Stream) !gpu_weights.GpuModelWeights {
	hdr := core.read_safetensors_header(path)!
	validate_qwen21_fun_controlnet_header(&hdr)!
	if bad_key := core.has_unsupported_exl3_qweight_suffix_opt(&hdr) {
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
	mut w := gpu_weights.GpuModelWeights{
		arch:                .qwen_image_21
		fp8_stream:          stream
		allow_unscaled_fp8:  gpu_weights.detect_unscaled_fp8_policy(&hdr)
		use_native_fp8_gemm: gpu_weights.detect_native_fp8_gemm_policy(&hdr)
		svdquant_group_size: gpu_weights.detect_svdquant_group_size(&hdr)
	}
	mut extra_ptrs := []voidptr{}
	mut stage := []u8{len: int(gpu_weights.gpu_weights_chunk_bytes)}
	mut max_bf16 := u64(0)
	mut exl3_descs := []core.Exl3LinearDesc{cap: exl3_prefixes.len}

	mut f := os.open(path)!
	defer {
		f.close()
	}

	for pfx in exl3_prefixes {
		desc := core.build_single_file_exl3_desc(&hdr, pfx) or {
			gpu_weights.rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		if desc.name in w.exl3_layers {
			gpu_weights.rollback_gpu_load(mut w, mut extra_ptrs)
			return error('Qwen Fun-ControlNet ${path} has duplicate EXL3 key ${desc.name}')
		}
		gpu_weights.upload_singlefile_exl3_layer(mut f, &hdr, &desc, mut w, mut extra_ptrs, mut stage,
			stream) or {
			gpu_weights.rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		exl3_descs << desc
	}

	for k in keys {
		if core.is_exl3_aux_suffix(k) {
			continue
		}
		if k in w.dense_tensors {
			gpu_weights.rollback_gpu_load(mut w, mut extra_ptrs)
			return error('Qwen Fun-ControlNet ${path} has duplicate dense key ${k}')
		}
		buf := gpu_weights.stream_tensor_to_gpu(mut f, &hdr, k, mut stage, stream) or {
			gpu_weights.rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		if gpu_weights.is_bf16_dtype(buf.dtype) && buf.bytes > max_bf16 {
			max_bf16 = buf.bytes
		}
		w.total_vram_bytes = core.checked_add_u64(w.total_vram_bytes, buf.bytes) or {
			cuda.free_device(buf.dev_ptr)
			gpu_weights.rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
		w.dense_tensors[k] = buf
	}

	ws_bytes := if exl3_descs.len > 0 {
		gpu_weights.compute_exl3_workspace_bytes(exl3_descs, max_bf16, gpu_weights.gpu_weights_default_workspace_rows) or {
			gpu_weights.rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	} else {
		gpu_weights.compute_bounded_cast_bytes(max_bf16)
	}
	if ws_bytes > 0 {
		gpu_weights.ensure_gpu_workspace(mut w, ws_bytes) or {
			gpu_weights.rollback_gpu_load(mut w, mut extra_ptrs)
			return err
		}
	}
	return w
}

// qwen21_fun_scatter_img_tokens builds a joint-shaped [cond_len + img_len, hidden]
// BF16 buffer with text positions strictly zeroed and image tokens copied to
// offset cond_len.
fn qwen21_fun_scatter_img_tokens(d_img_tok voidptr, d_joint_out voidptr, cond_len int, img_len int, hidden int, stream cuda.Stream) ! {
	pref_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(cond_len), u64(hidden))!, u64(2))!
	img_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(img_len), u64(hidden))!, u64(2))!
	qwen_dit_checked_ok(cuda.memset_async(d_joint_out, 0, pref_bytes, stream),
		'qwen21_fun.scatter_zero_txt')!
	qwen_dit_checked_ok(cuda.memcpy_async(gpu_weights.gpu_ptr_add(d_joint_out, pref_bytes), d_img_tok,
		img_bytes, cuda.cuda_memcpy_device_to_device, stream), 'qwen21_fun.scatter_copy_img')!
}

// qwen21_fun_control_block_forward runs a single Qwen-Image 2.1 Fun-ControlNet
// transformer block k on joint tokens [total_len, hidden], reusing the exact
// base DiT shared modulation, 3D mRoPE positions, and block-causal SDPA.
// Works seamlessly for both EXL3 5-bit and dense BF16 weights.
fn qwen21_fun_control_block_forward(mut cn_w gpu_weights.GpuModelWeights, mut tc QwenDitTensorCache, cfg &cpu_arch.QwenDitConfig, k int, d_cur voidptr, d_nxt voidptr, d_norm_tmp voidptr, d_norm voidptr, d_q voidptr, d_k voidptr, d_v voidptr, d_attn voidptr, d_proj voidptr, d_g voidptr, d_p voidptr, d_act voidptr, scale_msa voidptr, gate_msa voidptr, scale_mlp voidptr, gate_mlp voidptr, d_joint_pos voidptr, cond_len int, total_len int, attn_backend core.AttentionBackend, use_hadamard bool, loras map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) ! {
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

	gpu_weights.mrope_3d_interleaved_bf16(d_q, unsafe { &int(d_joint_pos) }, total_len, n_h, hd,
		cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2], theta, stream)!
	gpu_weights.mrope_3d_interleaved_bf16(d_k, unsafe { &int(d_joint_pos) }, total_len, n_h, hd,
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
	gpu_weights.gated_residual_bf16(d_nxt, d_proj, gate_mlp, d_cur, total_len, h, stream)!
}

// qwen21_fun_forward_control runs the full Qwen-Image 2.1 Fun-ControlNet-Union
// VACE parallel chain for one batch sample (txt_hidden [cond_len, h], img_hidden
// [img_len, h], control_129 [img_len, 129]), returning image-token hint slices
// aligned to base DiT layer indices [0..cfg.num_layers-1].
// All device allocations are owned by caller-supplied scope.
fn qwen21_fun_forward_control(mut cn_w gpu_weights.GpuModelWeights, mut tc QwenDitTensorCache, cfg &cpu_arch.QwenDitConfig, d_txt_in voidptr, d_img_in voidptr, d_control_129 voidptr, scale_msa voidptr, gate_msa voidptr, scale_mlp voidptr, gate_mlp voidptr, d_joint_pos voidptr, cond_len int, img_len int, attn_backend core.AttentionBackend, use_hadamard bool, loras map[string][]gpu_weights.GpuLoraAdapter, mut scope gpu_weights.GpuBufScope, stream cuda.Stream) ![]voidptr {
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
	total_len_u64 := core.checked_add_u64(u64(cond_len), u64(img_len))!
	if total_len_u64 > u64(2147483647) {
		return error('qwen21_fun_forward_control: total_len overflow (${cond_len} + ${img_len})')
	}
	total_len := int(total_len_u64)
	pref_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(cond_len), u64(h))!, u64(2))!
	img_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(img_len), u64(h))!, u64(2))!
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
	qwen_dit_checked_ok(cuda.memcpy_async(gpu_weights.gpu_ptr_add(d_x_joint, pref_bytes), d_img_in, img_bytes,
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
			gpu_weights.gpu_ptr_add(d_c_cur, pref_bytes), d_hint_img, img_len, h, h, loras, stream)!
		layer_hints[target_l] = d_hint_img
	}
	return layer_hints
}
