module gpu_sd_flux

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

// GpuSd35ControlNet binds a device-resident MMDiT ControlNet weight bundle and
// block count to a named ControlNet unit for gpu_sd35_forward.
pub struct GpuSd35ControlNet {
pub:
	name         string
	num_blocks   int
	weights      &gpu_weights.GpuModelWeights = unsafe { nil }
	loras_by_key map[string][]gpu_weights.GpuLoraAdapter
}

// GpuSd35TextKvCache caches the step-invariant SD3.5 prompt projection (context_proj
// output) across denoising steps and block-0 post-QK-RMSNorm text Q/K/V projections for
// identical (context, sigma, pooled, LoRA) states. Caller owns lifetime; call free_gpu(stream).
@[heap]
pub struct GpuSd35TextKvCache {
pub mut:
	valid         bool
	gen_id        u64
	stream        cuda.Stream
	weights_ptr   voidptr
	weights_epoch u64
	hidden_size   int
	joint_dim     int
	num_heads     int
	head_dim      int
	norm_eps      f32
	qk_norm_eps   f32
	lora_epoch    u64
	ctx_ptr       voidptr
	txt_len       int
	ctx_hash      u64
	d_txt_proj    voidptr
	// Block-0 text Q/K/V cache (post-QK-RMSNorm).
	kv0_valid     bool
	kv0_sig_bits  u32
	kv0_pool_ptr  voidptr
	kv0_pool_hash u64
	d_tq0         voidptr
	d_tk0         voidptr
	d_tv0         voidptr
	arena         gpu_weights.GpuBufScope
	proj_hits     u64
	proj_misses   u64
	kv0_hits      u64
	kv0_misses    u64
}

// free_gpu synchronizes stream (or c.stream) and releases all device memory owned by c.
// Idempotent: safe to call multiple times or on zero-initialized caches.
pub fn (mut c GpuSd35TextKvCache) free_gpu(stream cuda.Stream) {
	if stream != unsafe { nil } {
		core.sync_stream_log(stream, 'GpuSd35TextKvCache.free_gpu')
	} else if c.stream != unsafe { nil } {
		core.sync_stream_log(c.stream, 'GpuSd35TextKvCache.free_gpu')
	}
	c.arena.free_all()
	c.valid = false
	c.gen_id = 0
	c.stream = unsafe { nil }
	c.weights_ptr = unsafe { nil }
	c.weights_epoch = 0
	c.hidden_size = 0
	c.joint_dim = 0
	c.num_heads = 0
	c.head_dim = 0
	c.norm_eps = 0.0
	c.qk_norm_eps = 0.0
	c.lora_epoch = 0
	c.ctx_ptr = unsafe { nil }
	c.txt_len = 0
	c.ctx_hash = 0
	c.d_txt_proj = unsafe { nil }
	c.kv0_valid = false
	c.kv0_sig_bits = 0
	c.kv0_pool_ptr = unsafe { nil }
	c.kv0_pool_hash = 0
	c.d_tq0 = unsafe { nil }
	c.d_tk0 = unsafe { nil }
	c.d_tv0 = unsafe { nil }
	c.proj_hits = 0
	c.proj_misses = 0
	c.kv0_hits = 0
	c.kv0_misses = 0
}

fn sd35_kv_lora_epoch(loras_by_key map[string][]gpu_weights.GpuLoraAdapter) u64 {
	mut keys := loras_by_key.keys()
	keys.sort()
	mut h := u64(14695981039346656037)
	for k in keys {
		ads := loras_by_key[k] or { continue }
		for b in k.bytes() {
			h = (h ^ u64(b)) * u64(1099511628211)
		}
		h = (h ^ u64(0xff)) * u64(1099511628211)
		for ad in ads {
			if ad.scale == 0.0 {
				continue
			}
			h = (h ^ u64(ad.a_mat)) * u64(1099511628211)
			h = (h ^ u64(ad.b_mat)) * u64(1099511628211)
			h = (h ^ u64(ad.in_dim)) * u64(1099511628211)
			h = (h ^ u64(ad.out_dim)) * u64(1099511628211)
			h = (h ^ u64(ad.rank)) * u64(1099511628211)
			h = (h ^ u64(math.f32_bits(ad.scale))) * u64(1099511628211)
		}
	}
	return h
}

fn sd35_kv_proj_matches(c &GpuSd35TextKvCache, w_ptr voidptr, w_epoch u64, cfg &cpu_arch.Sd35Config, lora_epoch u64, d_ctx voidptr, txt_len int, ctx_hash u64) bool {
	return c.valid && c.d_txt_proj != unsafe { nil } && c.weights_ptr == w_ptr
		&& c.weights_epoch == w_epoch && c.hidden_size == cfg.hidden_size
		&& c.joint_dim == cfg.joint_attention_dim && c.num_heads == cfg.num_heads
		&& c.head_dim == cfg.head_dim && c.norm_eps == cfg.norm_eps
		&& c.qk_norm_eps == cfg.qk_norm_eps && c.lora_epoch == lora_epoch
		&& c.ctx_ptr == d_ctx && c.txt_len == txt_len && c.ctx_hash == ctx_hash
}

fn sd35_kv_ensure_proj(mut c GpuSd35TextKvCache, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, cfg &cpu_arch.Sd35Config, d_ctx voidptr, txt_len int, ctx_hash u64, w_epoch u64, lora_epoch u64, stream cuda.Stream) !voidptr {
	w_ptr := voidptr(&w)
	if sd35_kv_proj_matches(&c, w_ptr, w_epoch, cfg, lora_epoch, d_ctx, txt_len, ctx_hash) {
		c.proj_hits++
		return c.d_txt_proj
	}
	c.free_gpu(stream)
	h := cfg.hidden_size
	txt_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(txt_len), u64(h))!, u64(2))!
	d_proj := c.arena.alloc(txt_bytes)!
	d_tq0 := c.arena.alloc(txt_bytes)!
	d_tk0 := c.arena.alloc(txt_bytes)!
	d_tv0 := c.arena.alloc(txt_bytes)!
	d2_linear_bf16(mut w, mut scope, 'context_proj', d_ctx, d_proj, txt_len,
		cfg.joint_attention_dim, h, []gpu_weights.GpuLoraAdapter{}, stream) or {
		c.free_gpu(stream)
		return err
	}
	c.valid = true
	c.gen_id = gpu_weights.qwen_dit_next_cache_gen(d_ctx, ctx_hash, txt_len, lora_epoch)
	c.stream = stream
	c.weights_ptr = w_ptr
	c.weights_epoch = w_epoch
	c.hidden_size = h
	c.joint_dim = cfg.joint_attention_dim
	c.num_heads = cfg.num_heads
	c.head_dim = cfg.head_dim
	c.norm_eps = cfg.norm_eps
	c.qk_norm_eps = cfg.qk_norm_eps
	c.lora_epoch = lora_epoch
	c.ctx_ptr = d_ctx
	c.txt_len = txt_len
	c.ctx_hash = ctx_hash
	c.d_txt_proj = d_proj
	c.d_tq0 = d_tq0
	c.d_tk0 = d_tk0
	c.d_tv0 = d_tv0
	c.proj_misses++
	return d_proj
}

// GpuSd35ForwardParams collects device-resident inputs, optional LoRA stacks,
// optional ControlNet units, text KV cache, and PAG/graph flags for a full-graph SD3.5 pass.
pub struct GpuSd35ForwardParams {
pub:
	d_latent        voidptr
	width           int
	height          int
	sigma           f32
	d_context       voidptr
	txt_len         int
	d_pooled        voidptr
	d_out_vel       voidptr
	step_frac       f32
	loras_by_key    map[string][]gpu_weights.GpuLoraAdapter
	control_units   []core.ControlNetUnit
	control_maps    []voidptr
	controlnets     []GpuSd35ControlNet
	d_nonfinite     &int = unsafe { nil }
	pag_perturb_mid bool
	text_kv         &GpuSd35TextKvCache = unsafe { nil }
	ctx_hash        u64
	pooled_hash     u64
	in_graph        bool
	d_t_val         voidptr
}

// strip_diffusion_model_prefix removes leading model.diffusion_model. or
// diffusion_model. prefixes from single-file Flux/SD3.5 dense and EXL3 keys.
pub fn strip_diffusion_model_prefix(mut w gpu_weights.GpuModelWeights) !int {
	mut count := 0
	for k in w.exl3_layers.keys() {
		nk := if k.starts_with('model.diffusion_model.') {
			k['model.diffusion_model.'.len..]
		} else if k.starts_with('diffusion_model.') {
			k['diffusion_model.'.len..]
		} else {
			k
		}
		if nk != k {
			if nk in w.exl3_layers {
				return error('strip_diffusion_model_prefix: duplicate canonical exl3 key ${nk} (from ${k})')
			}
			layer := w.exl3_layers[k] or { continue }
			w.exl3_layers.delete(k)
			w.exl3_layers[nk] = gpu_weights.GpuExl3Layer{
				name:         nk
				trellis:      layer.trellis
				suh:          layer.suh
				svh:          layer.svh
				in_features:  layer.in_features
				out_features: layer.out_features
				bits:         layer.bits
				codebook_id:  layer.codebook_id
				total_bytes:  layer.total_bytes
			}
			count++
		}
	}
	for k in w.dense_tensors.keys() {
		nk := if k.starts_with('model.diffusion_model.') {
			k['model.diffusion_model.'.len..]
		} else if k.starts_with('diffusion_model.') {
			k['diffusion_model.'.len..]
		} else {
			k
		}
		if nk != k {
			if nk in w.dense_tensors {
				return error('strip_diffusion_model_prefix: duplicate canonical dense key ${nk} (from ${k})')
			}
			buf := w.dense_tensors[k] or { continue }
			w.dense_tensors.delete(k)
			w.dense_tensors[nk] = gpu_weights.GpuTensorBuf{
				name:    nk
				dev_ptr: buf.dev_ptr
				bytes:   buf.bytes
				dtype:   buf.dtype
				shape:   buf.shape
			}
			count++
		}
	}
	return count
}

// canonicalize_sd35_gpu_weights remaps diffusers/SGM SD3.5 keys in-place.
pub fn canonicalize_sd35_gpu_weights(mut w gpu_weights.GpuModelWeights) !int {
	mut count := strip_diffusion_model_prefix(mut w)!
	for k in w.dense_tensors.keys() {
		nk, ok := map_sd35_key_to_canonical(k)
		if ok && nk != k {
			if nk in w.dense_tensors {
				return error('canonicalize_sd35_gpu_weights: duplicate canonical dense key ${nk} (from ${k})')
			}
			buf := w.dense_tensors[k] or { continue }
			w.dense_tensors.delete(k)
			w.dense_tensors[nk] = gpu_weights.GpuTensorBuf{
				name:    nk
				dev_ptr: buf.dev_ptr
				bytes:   buf.bytes
				dtype:   buf.dtype
				shape:   buf.shape
			}
			count++
		}
	}
	return count
}

// d2_check_rc verifies a CUDA runtime or kernel status code and returns an explicit error.
pub fn d2_check_rc(rc int, label string) ! {
	if rc != 0 {
		return error('${label} failed rc=${rc}')
	}
}

// d2_require_bf16_ptr returns a device BF16 pointer for key, casting F32/F16/FP8
// dense tensors once on device and caching them inside w.bf16_cache.
fn d2_require_bf16_ptr(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, key string, expected_elems i64, stream cuda.Stream) !voidptr {
	_ = scope
	exp := if expected_elems > 0 { u64(expected_elems) } else { u64(0) }
	return gpu_weights.gpu_weights_get_or_cache_bf16(mut w, key, false, exp, key, stream)
}

// d2_require_bf16_ptr_any resolves the first present key in keys as a device BF16 pointer.
fn d2_require_bf16_ptr_any(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, keys []string, expected_elems i64, stream cuda.Stream) !voidptr {
	for k in keys {
		if k in w.dense_tensors {
			return d2_require_bf16_ptr(mut w, mut scope, k, expected_elems, stream)
		}
	}
	return error('gpu_weights: missing required tensor (tried ${keys})')
}

// d2_optional_bf16_ptr returns a device BF16 pointer for key if present, or nil.
fn d2_optional_bf16_ptr(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, key string, expected_elems i64, stream cuda.Stream) !voidptr {
	if key !in w.dense_tensors {
		return unsafe { nil }
	}
	return d2_require_bf16_ptr(mut w, mut scope, key, expected_elems, stream)
}

// d2_apply_loras applies zero or more non-destructive LoRA adapters onto d_out.
fn d2_apply_loras(d_x voidptr, d_out voidptr, mut scope gpu_weights.GpuBufScope, rows int, in_dim int, out_dim int, loras []gpu_weights.GpuLoraAdapter, stream cuda.Stream) ! {
	for ad in loras {
		if ad.scale == 0.0 {
			continue
		}
		if ad.a_mat == unsafe { nil } || ad.b_mat == unsafe { nil } {
			return error('d2_apply_loras: nil A/B matrix pointer')
		}
		if ad.in_dim != in_dim || ad.out_dim != out_dim {
			return error('d2_apply_loras: dim mismatch (${ad.in_dim}x${ad.out_dim}) != (${in_dim}x${out_dim})')
		}
		if ad.rank <= 0 || !core.is_finite_f32(ad.scale) {
			return error('d2_apply_loras: invalid rank=${ad.rank} or scale=${ad.scale}')
		}
		tmp_elems := core.checked_mul_u64(u64(rows), u64(ad.rank))!
		tmp_bytes := core.checked_mul_u64(tmp_elems, u64(sizeof(f32)))!
		d_tmp := scope.alloc(tmp_bytes)!
		rc_l := cuda.diff_lora_apply_bf16_checked(d_x, d_out, ad.a_mat, ad.b_mat, d_tmp,
			tmp_bytes, i32(rows), i32(in_dim), i32(out_dim), i32(ad.rank), ad.scale, stream)
		if rc_l != 0 {
			return error('d2_apply_loras: diff_lora_apply_bf16_checked failed rc=${rc_l}')
		}
	}
}

// d2_linear_bf16 executes out[rows, out_dim] = x[rows, in_dim] @ W^T + bias for either
// an EXL3 quantized layer or a dense BF16/F16/F32 weight tensor, plus per-layer LoRAs.
fn d2_linear_bf16(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, key string, d_x voidptr, d_out voidptr, rows int, in_dim int, out_dim int, loras []gpu_weights.GpuLoraAdapter, stream cuda.Stream) ! {
	if rows <= 0 || in_dim <= 0 || out_dim <= 0 {
		return error('d2_linear_bf16(${key}): invalid dims rows=${rows} in=${in_dim} out=${out_dim}')
	}
	mark := scope.save_mark()
	defer {
		scope.restore_mark(mark)
	}
	b_key := '${key}.bias'
	if layer := w.exl3_layers[key] {
		empty_loras := []gpu_weights.GpuLoraAdapter{}
		gpu_weights.gpu_linear_bf16(d_x, layer, none, d_out, rows, in_dim, out_dim, mut w, empty_loras,
			stream)!
		d_b := d2_optional_bf16_ptr(mut w, mut scope, b_key, i64(out_dim), stream)!
		if d_b != unsafe { nil } {
			d2_check_rc(cuda.diff_add_bias_bf16(d_out, d_b, d_out, rows, out_dim, 1, 1.0,
				stream), 'diff_add_bias_bf16(${b_key})')!
		}
		d2_apply_loras(d_x, d_out, mut scope, rows, in_dim, out_dim, loras, stream)!
		return
	}
	w_key := if '${key}.weight' in w.dense_tensors { '${key}.weight' } else { key }
	d_w := d2_require_bf16_ptr(mut w, mut scope, w_key, i64(out_dim) * i64(in_dim), stream)!
	d_b := d2_optional_bf16_ptr(mut w, mut scope, b_key, i64(out_dim), stream)!
	d2_check_rc(cuda.diff_linear_bf16(d_x, d_w, d_b, d_out, rows, in_dim, out_dim, stream),
		'diff_linear_bf16(${key})')!
	d2_apply_loras(d_x, d_out, mut scope, rows, in_dim, out_dim, loras, stream)!
}

// d2_transpose_bf16_d2d transposes a contiguous BF16 matrix [rows, cols] -> [cols, rows]
// entirely on device using the tiled diff_transpose_2d_bf16 CUDA kernel.
fn d2_transpose_bf16_d2d(d_src voidptr, d_dst voidptr, rows int, cols int, stream cuda.Stream) ! {
	if rows <= 0 || cols <= 0 {
		return error('d2_transpose_bf16_d2d: invalid dims ${rows}x${cols}')
	}
	d2_check_rc(cuda.diff_transpose_2d_bf16(d_src, d_dst, i32(rows), i32(cols), stream),
		'diff_transpose_2d_bf16(${rows}x${cols})')!
}

// d2_split_qkv_bf16 splits contiguous [rows, 3*hidden] into three [rows, hidden] buffers on GPU.
fn d2_split_qkv_bf16(d_qkv voidptr, d_q voidptr, d_k voidptr, d_v voidptr, rows int, hidden int, stream cuda.Stream) ! {
	h_bytes := u64(hidden) * 2
	stride := u64(3) * h_bytes
	k_src := unsafe { voidptr(u64(d_qkv) + h_bytes) }
	v_src := unsafe { voidptr(u64(d_qkv) + u64(2) * h_bytes) }
	d2_check_rc(cuda.memcpy_2d_async(d_q, h_bytes, d_qkv, stride, h_bytes, u64(rows),
		cuda.cuda_memcpy_device_to_device, stream), 'split_qkv.q')!
	d2_check_rc(cuda.memcpy_2d_async(d_k, h_bytes, k_src, stride, h_bytes, u64(rows),
		cuda.cuda_memcpy_device_to_device, stream), 'split_qkv.k')!
	d2_check_rc(cuda.memcpy_2d_async(d_v, h_bytes, v_src, stride, h_bytes, u64(rows),
		cuda.cuda_memcpy_device_to_device, stream), 'split_qkv.v')!
}

// d2_concat_rows_bf16 concatenates [rows_a, dim] and [rows_b, dim] into [rows_a+rows_b, dim] on GPU.
fn d2_concat_rows_bf16(d_a voidptr, rows_a int, d_b voidptr, rows_b int, dim int, d_dst voidptr, stream cuda.Stream) ! {
	bytes_a := u64(rows_a) * u64(dim) * 2
	bytes_b := u64(rows_b) * u64(dim) * 2
	d2_check_rc(cuda.memcpy_async(d_dst, d_a, bytes_a, cuda.cuda_memcpy_device_to_device,
		stream), 'concat_rows.a')!
	dst_b := unsafe { voidptr(u64(d_dst) + bytes_a) }
	d2_check_rc(cuda.memcpy_async(dst_b, d_b, bytes_b, cuda.cuda_memcpy_device_to_device,
		stream), 'concat_rows.b')!
}

fn d2_slice_bf16(base voidptr, elem_offset int) voidptr {
	return unsafe { voidptr(u64(base) + u64(elem_offset) * 2) }
}

fn sd35_loras_for(loras_by_key map[string][]gpu_weights.GpuLoraAdapter, key string) []gpu_weights.GpuLoraAdapter {
	return loras_by_key[key] or { []gpu_weights.GpuLoraAdapter{} }
}

// sd35_patchify_conv_gpu runs patch_proj as a stride-p Conv2d on NCHW latent [in_ch, H, W],
// transposing the resulting [hidden, img_len] map into [img_len, hidden] tokens on GPU.
fn sd35_patchify_conv_gpu(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, key string, d_latent voidptr, in_ch int, height int, width int, hidden int, patch_size int, d_out_tokens voidptr, stream cuda.Stream) ! {
	h_p := height / patch_size
	w_p := width / patch_size
	img_len := h_p * w_p
	w_key := if '${key}.weight' in w.dense_tensors { '${key}.weight' } else { key }
	b_key := '${key}.bias'
	w_elems := i64(hidden) * i64(in_ch) * i64(patch_size) * i64(patch_size)
	d_w := d2_require_bf16_ptr(mut w, mut scope, w_key, w_elems, stream)!
	d_b := d2_optional_bf16_ptr(mut w, mut scope, b_key, i64(hidden), stream)!
	d_nchw := scope.alloc(u64(hidden) * u64(img_len) * 2)!
	gpu_weights.conv2d_bf16(d_latent, d_w, d_b, d_nchw, 1, in_ch, height, width, hidden, patch_size,
		patch_size, patch_size, patch_size, 0, 0, stream)!
	d2_transpose_bf16_d2d(d_nchw, d_out_tokens, hidden, img_len, stream)!
}

// sd35_unpatchify_gpu scatters [h_p*w_p, out_ch*p*p] patch tokens back into NCHW [out_ch, h_p*p, w_p*p] on GPU.
fn sd35_unpatchify_gpu(d_tokens voidptr, out_ch int, h_p int, w_p int, patch_size int, d_out_latent voidptr, stream cuda.Stream) ! {
	height := h_p * patch_size
	width := w_p * patch_size
	hw := height * width
	token_dim := out_ch * patch_size * patch_size
	spitch := u64(token_dim) * 2
	dpitch := u64(patch_size) * 2
	row_w := u64(patch_size) * 2
	for py in 0 .. h_p {
		tok_row_base := py * w_p * token_dim
		for c in 0 .. out_ch {
			c_off := c * hw
			for dy in 0 .. patch_size {
				src_off := tok_row_base + (c * patch_size + dy) * patch_size
				dst_off := c_off + (py * patch_size + dy) * width
				src := d2_slice_bf16(d_tokens, src_off)
				dst := d2_slice_bf16(d_out_latent, dst_off)
				d2_check_rc(cuda.memcpy_2d_async(dst, dpitch, src, spitch, row_w, u64(w_p),
					cuda.cuda_memcpy_device_to_device, stream), 'sd35_unpatchify')!
			}
		}
	}
}

// map_sd35_key_to_canonical translates diffusers/SGM SD3.5 checkpoint tensor keys
// into the canonical names used by gpu_sd35_forward.
fn map_sd35_key_to_canonical(raw_key string) (string, bool) {
	rel := if raw_key.starts_with('model.diffusion_model.') {
		raw_key['model.diffusion_model.'.len..]
	} else if raw_key.starts_with('diffusion_model.') {
		raw_key['diffusion_model.'.len..]
	} else {
		raw_key
	}
	if rel == 'x_embedder.proj.weight' || rel == 'pos_embed.proj.weight' {
		return 'patch_proj.weight', true
	}
	if rel == 'x_embedder.proj.bias' || rel == 'pos_embed.proj.bias' {
		return 'patch_proj.bias', true
	}
	if rel.starts_with('context_embedder.') {
		return 'context_proj.' + rel['context_embedder.'.len..], true
	}
	if rel.starts_with('t_embedder.mlp.0.') {
		return 'time_mlp1.' + rel['t_embedder.mlp.0.'.len..], true
	}
	if rel.starts_with('t_embedder.mlp.2.') {
		return 'time_mlp2.' + rel['t_embedder.mlp.2.'.len..], true
	}
	if rel.starts_with('y_embedder.mlp.0.') {
		return 'pooled_mlp1.' + rel['y_embedder.mlp.0.'.len..], true
	}
	if rel.starts_with('y_embedder.mlp.2.') {
		return 'pooled_mlp2.' + rel['y_embedder.mlp.2.'.len..], true
	}
	if rel.starts_with('final_layer.adaLN_modulation.1.') {
		return 'final_ada_proj.' + rel['final_layer.adaLN_modulation.1.'.len..], true
	}
	if rel.starts_with('final_layer.linear.') {
		return 'final_proj.' + rel['final_layer.linear.'.len..], true
	}
	if rel.starts_with('joint_blocks.') {
		mut s := rel
		s = s.replace('.x_block.adaLN_modulation.1.', '.img_ada_proj.')
		s = s.replace('.x_block.attn.qkv.', '.img_qkv.')
		s = s.replace('.x_block.attn.proj.', '.img_proj.')
		s = s.replace('.x_block.attn.ln_q.', '.img_q_norm.')
		s = s.replace('.x_block.attn.ln_k.', '.img_k_norm.')
		s = s.replace('.x_block.attn2.qkv.', '.dual_qkv.')
		s = s.replace('.x_block.attn2.proj.', '.dual_proj.')
		s = s.replace('.x_block.attn2.ln_q.', '.dual_q_norm.')
		s = s.replace('.x_block.attn2.ln_k.', '.dual_k_norm.')
		s = s.replace('.x_block.mlp.fc1.', '.img_mlp_fc1.')
		s = s.replace('.x_block.mlp.fc2.', '.img_mlp_fc2.')
		s = s.replace('.context_block.adaLN_modulation.1.', '.txt_ada_proj.')
		s = s.replace('.context_block.attn.qkv.', '.txt_qkv.')
		s = s.replace('.context_block.attn.proj.', '.txt_proj.')
		s = s.replace('.context_block.attn.ln_q.', '.txt_q_norm.')
		s = s.replace('.context_block.attn.ln_k.', '.txt_k_norm.')
		s = s.replace('.context_block.mlp.fc1.', '.txt_mlp_fc1.')
		s = s.replace('.context_block.mlp.fc2.', '.txt_mlp_fc2.')
		return s, s != raw_key
	}
	if rel.starts_with('transformer_blocks.') {
		mut s := rel.replace('transformer_blocks.', 'joint_blocks.')
		s = s.replace('.norm1.linear.', '.img_ada_proj.')
		s = s.replace('.norm1_context.linear.', '.txt_ada_proj.')
		s = s.replace('.attn.to_out.0.', '.img_proj.')
		s = s.replace('.attn.to_add_out.', '.txt_proj.')
		s = s.replace('.attn.norm_q.', '.img_q_norm.')
		s = s.replace('.attn.norm_k.', '.img_k_norm.')
		s = s.replace('.attn.norm_added_q.', '.txt_q_norm.')
		s = s.replace('.attn.norm_added_k.', '.txt_k_norm.')
		s = s.replace('.ff.net.0.proj.', '.img_mlp_fc1.')
		s = s.replace('.ff.net.2.', '.img_mlp_fc2.')
		s = s.replace('.ff_context.net.0.proj.', '.txt_mlp_fc1.')
		s = s.replace('.ff_context.net.2.', '.txt_mlp_fc2.')
		return s, s != raw_key
	}
	return rel, rel != raw_key
}

// sd35_load_or_build_pos_embed loads and center-crops real pos_embed.pos_embed
// table when present in w, failing fast on real-scale checkpoints (>= 1024 hidden)
// if missing. Small synthetic test configs use sd35_sinusoidal_pos_embed_2d.
// Results are cached inside w.pos_embed_cache (freed by free_gpu_weights).
fn sd35_load_or_build_pos_embed(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, h_p int, w_p int, hidden int, max_size int, stream cuda.Stream) !voidptr {
	cache_key := '${h_p}x${w_p}x${hidden}x${max_size}'
	out_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(h_p), u64(w_p))!, core.checked_mul_u64(u64(hidden),
		u64(2))!)!
	if cached := w.pos_embed_cache[cache_key] {
		if cached.dev_ptr != unsafe { nil } && cached.bytes >= out_bytes {
			return cached.dev_ptr
		}
	}
	for pk in ['pos_embed.pos_embed', 'pos_embed'] {
		if buf := w.dense_tensors[pk] {
			if buf.shape.len != 3 && buf.shape.len != 2 {
				return error('gpu_sd35_forward: unexpected pos_embed shape ${buf.shape} for ${pk}')
			}
			total_grid := if buf.shape.len == 3 { int(buf.shape[1]) } else { int(buf.shape[0]) }
			emb_dim := if buf.shape.len == 3 { int(buf.shape[2]) } else { int(buf.shape[1]) }
			if emb_dim != hidden {
				return error('gpu_sd35_forward: pos_embed hidden ${emb_dim} != ${hidden}')
			}
			grid_side := int(math.round(math.sqrt(f64(total_grid))))
			if grid_side * grid_side != total_grid || h_p > grid_side || w_p > grid_side {
				return error('gpu_sd35_forward: pos_embed grid ${total_grid} incompatible with ${h_p}x${w_p}')
			}
			y0 := (grid_side - h_p) / 2
			x0 := (grid_side - w_p) / 2
			d_src := d2_require_bf16_ptr(mut w, mut scope, pk, i64(total_grid) * i64(hidden),
				stream)!
			d_out := cuda.malloc_device(out_bytes)!
			row_bytes := u64(hidden) * 2
			for ry in 0 .. h_p {
				src_off := ((y0 + ry) * grid_side + x0) * hidden
				dst_off := ry * w_p * hidden
				d2_check_rc(cuda.memcpy_async(d2_slice_bf16(d_out, dst_off),
					d2_slice_bf16(d_src, src_off), u64(w_p) * row_bytes,
					cuda.cuda_memcpy_device_to_device, stream), 'sd35.pos_embed.crop') or {
					cuda.free_device(d_out)
					return err
				}
			}
			if w.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
				w.fp8_stream = stream
			}
			sd35_pos_embed_cache_put(mut w, cache_key, d_out, out_bytes, h_p * w_p, hidden, stream)
			return d_out
		}
	}
	if hidden >= 1024 {
		return error('gpu_sd35_forward: missing required pos_embed.pos_embed table for hidden_size=${hidden}')
	}
	pos_f32 := cpu_arch.sd35_sinusoidal_pos_embed_2d(h_p, w_p, hidden, max_size)!
	bytes := u64(pos_f32.len) * u64(sizeof(f32))
	d_f32 := scope.alloc(bytes)!
	d_bf16 := cuda.malloc_device(out_bytes)!
	d2_check_rc(cuda.memcpy_async(d_f32, pos_f32.data, bytes, cuda.cuda_memcpy_host_to_device,
		stream), 'sd35.pos_embed h2d') or {
		cuda.free_device(d_bf16)
		return err
	}
	d2_check_rc(cuda.diff_cast_bf16_f32(d_f32, d_bf16, i64(pos_f32.len), 1, stream),
		'sd35.pos_embed cast') or {
		cuda.free_device(d_bf16)
		return err
	}
	if w.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
		w.fp8_stream = stream
	}
	sd35_pos_embed_cache_put(mut w, cache_key, d_bf16, out_bytes, h_p * w_p, hidden, stream)
	return d_bf16
}

const sd35_max_pos_embed_cache_entries = 16

fn sd35_pos_embed_cache_put(mut w gpu_weights.GpuModelWeights, cache_key string, dev_ptr voidptr, out_bytes u64, tokens int, hidden int, stream cuda.Stream) {
	if existing := w.pos_embed_cache[cache_key] {
		if existing.dev_ptr != unsafe { nil } && existing.dev_ptr != dev_ptr {
			if stream != unsafe { nil } {
				core.sync_stream_log(stream, 'sd35.pos_embed_cache.replace')
			} else if w.fp8_stream != unsafe { nil } {
				core.sync_stream_log(w.fp8_stream, 'sd35.pos_embed_cache.replace')
			}
			cuda.free_device(existing.dev_ptr)
			if w.total_vram_bytes >= existing.bytes {
				w.total_vram_bytes -= existing.bytes
			}
		}
	} else if w.pos_embed_cache.len >= sd35_max_pos_embed_cache_entries {
		mut evict_key := ''
		for k, _ in w.pos_embed_cache {
			evict_key = k
			break
		}
		if evict_key.len > 0 {
			if ev := w.pos_embed_cache[evict_key] {
				if ev.dev_ptr != unsafe { nil } {
					if stream != unsafe { nil } {
						core.sync_stream_log(stream, 'sd35.pos_embed_cache.evict')
					} else if w.fp8_stream != unsafe { nil } {
						core.sync_stream_log(w.fp8_stream, 'sd35.pos_embed_cache.evict')
					}
					cuda.free_device(ev.dev_ptr)
					if w.total_vram_bytes >= ev.bytes {
						w.total_vram_bytes -= ev.bytes
					}
				}
			}
			w.pos_embed_cache.delete(evict_key)
		}
	}
	w.pos_embed_cache[cache_key] = gpu_weights.GpuTensorBuf{
		name:    cache_key
		dev_ptr: dev_ptr
		bytes:   out_bytes
		dtype:   'BF16'
		shape:   [i64(tokens), i64(hidden)]
	}
	w.total_vram_bytes = core.checked_add_u64(w.total_vram_bytes, out_bytes) or { w.total_vram_bytes }
}

// sd35_compute_cond_vec_gpu_mode computes sinusoidal t + pooled CLIP-L/G conditioning vector in BF16 [hidden].
// Supports both eager scalar sigma and graph-captured device d_t_val.
fn sd35_compute_cond_vec_gpu_mode(cfg &cpu_arch.Sd35Config, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, sigma f32, d_t_val voidptr, in_graph bool, d_pooled voidptr, d_cond voidptr, stream cuda.Stream) ! {
	h := cfg.hidden_size
	d_t_feat := scope.alloc(u64(cfg.time_freq_dim) * 2)!
	if in_graph {
		if d_t_val == unsafe { nil } {
			return error('sd35_compute_cond_vec_gpu_mode: in_graph requires non-nil d_t_val')
		}
		d2_check_rc(cuda.diff_sinusoidal_embed_ex_bf16(unsafe { &f32(d_t_val) }, d_t_feat, 1,
			i32(cfg.time_freq_dim), f32(10000.0), 1, 0, stream), 'sd35.time_sinusoidal_ex')!
	} else {
		d2_check_rc(cuda.diff_sinusoidal_embed_bf16(sigma * 1000.0, d_t_feat, cfg.time_freq_dim,
			10000.0, 1.0, 1, stream), 'sd35.time_sinusoidal')!
	}

	d_t_h := scope.alloc(u64(h) * 2)!
	d2_linear_bf16(mut w, mut scope, 'time_mlp1', d_t_feat, d_t_h, 1, cfg.time_freq_dim, h,
		[]gpu_weights.GpuLoraAdapter{}, stream)!
	d2_check_rc(cuda.diff_act_bf16(d_t_h, d_t_h, i64(h), 0, stream), 'sd35.time_mlp1.silu')!
	d_t_emb := scope.alloc(u64(h) * 2)!
	d2_linear_bf16(mut w, mut scope, 'time_mlp2', d_t_h, d_t_emb, 1, h, h, []gpu_weights.GpuLoraAdapter{},
		stream)!

	d_p_h := scope.alloc(u64(h) * 2)!
	d2_linear_bf16(mut w, mut scope, 'pooled_mlp1', d_pooled, d_p_h, 1, cfg.pooled_projection_dim,
		h, []gpu_weights.GpuLoraAdapter{}, stream)!
	d2_check_rc(cuda.diff_act_bf16(d_p_h, d_p_h, i64(h), 0, stream), 'sd35.pooled_mlp1.silu')!
	d_p_emb := scope.alloc(u64(h) * 2)!
	d2_linear_bf16(mut w, mut scope, 'pooled_mlp2', d_p_h, d_p_emb, 1, h, h, []gpu_weights.GpuLoraAdapter{},
		stream)!

	d2_check_rc(cuda.diff_add_bias_bf16(d_t_emb, d_p_emb, d_cond, 1, h, 0, 1.0, stream),
		'sd35.cond_add')!
}

// sd35_joint_block_gpu runs one dual-stream MMDiT joint block (AdaLN-Zero, QK-RMSNorm,
// joint attention, optional SD3.5 dual self-attention branch, tanh-GELU MLPs) on device.
fn sd35_joint_block_gpu(cfg &cpu_arch.Sd35Config, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, bi int, has_dual bool, d_img_in voidptr, img_len int, d_txt_in voidptr, txt_len int, d_c_silu voidptr, d_img_out voidptr, d_txt_out voidptr, loras_by_key map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) ! {
	sd35_joint_block_gpu_b(cfg, mut w, mut scope, bi, 1, has_dual, false, d_img_in, img_len,
		d_txt_in, txt_len, d_c_silu, d_img_out, d_txt_out, loras_by_key, unsafe { nil },
		unsafe { nil }, false, false, false, 0, unsafe { nil }, 0, unsafe { nil }, 0, stream)!
}

// sd35_joint_block_gpu_b is the canonical single-source MMDiT joint block for bsz in {1, 2}.
// When bsz==2, all linear projections, QK-RMSNorms, and MLP activations execute as single
// batched launches. When pag_perturb is true, joint SDPA is replaced by identity (attn_out = V).
fn sd35_joint_block_gpu_b(cfg &cpu_arch.Sd35Config, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, bi int, bsz int, has_dual bool, pag_perturb bool, d_img_in voidptr, img_len int, d_txt_in voidptr, txt_len int, d_c_silu voidptr, d_img_out voidptr, d_txt_out voidptr, loras_by_key map[string][]gpu_weights.GpuLoraAdapter, kv0_b0 &GpuSd35TextKvCache, kv0_b1 &GpuSd35TextKvCache, kv0_hit_b0 bool, kv0_hit_b1 bool, kv0_update bool, sig_bits u32, pool_ptr_b0 voidptr, pool_hash_b0 u64, pool_ptr_b1 voidptr, pool_hash_b1 u64, stream cuda.Stream) ! {
	if bsz == 2 && kv0_b0 != unsafe { nil } && voidptr(kv0_b0) == voidptr(kv0_b1)
		&& (pool_ptr_b0 != pool_ptr_b1 || pool_hash_b0 != pool_hash_b1) {
		return error('sd35_joint_block_gpu_b: bsz=2 cannot alias kv0_b0 and kv0_b1 when pooled inputs differ')
	}
	mark := scope.save_mark()
	defer {
		scope.restore_mark(mark)
	}
	h := cfg.hidden_size
	m := cfg.mlp_dim()
	joint_len := img_len + txt_len
	row_bytes := u64(h) * 2
	img_bytes := u64(img_len) * row_bytes
	txt_bytes := u64(txt_len) * row_bytes
	joint_bytes := u64(joint_len) * row_bytes
	img_rows := bsz * img_len
	txt_rows := bsz * txt_len
	sm_scale := f32(1.0 / math.sqrt(f64(cfg.head_dim)))
	prefix := 'joint_blocks.${bi}'

	img_mod_dim := if has_dual { 9 * h } else { 6 * h }
	d_img_mod := scope.alloc(u64(bsz * img_mod_dim) * 2)!
	d_txt_mod := scope.alloc(u64(bsz * 6 * h) * 2)!
	d2_linear_bf16(mut w, mut scope, '${prefix}.img_ada_proj', d_c_silu, d_img_mod, bsz, h,
		img_mod_dim, sd35_loras_for(loras_by_key, '${prefix}.img_ada_proj'), stream)!
	d2_linear_bf16(mut w, mut scope, '${prefix}.txt_ada_proj', d_c_silu, d_txt_mod, bsz, h,
		6 * h, sd35_loras_for(loras_by_key, '${prefix}.txt_ada_proj'), stream)!

	d_img_n1 := scope.alloc(u64(img_rows * h) * 2)!
	for b := 0; b < bsz; b++ {
		im_b := d2_slice_bf16(d_img_mod, b * img_mod_dim)
		gpu_weights.adaln_modulate_bf16(d2_slice_bf16(d_img_in, b * img_len * h), im_b,
			d2_slice_bf16(im_b, h), d2_slice_bf16(d_img_n1, b * img_len * h), img_len, h,
			cfg.norm_eps, stream)!
	}

	d_img_qkv := scope.alloc(u64(img_rows * 3 * h) * 2)!
	d2_linear_bf16(mut w, mut scope, '${prefix}.img_qkv', d_img_n1, d_img_qkv, img_rows, h,
		3 * h, sd35_loras_for(loras_by_key, '${prefix}.img_qkv'), stream)!
	d_iq := scope.alloc(u64(img_rows * h) * 2)!
	d_ik := scope.alloc(u64(img_rows * h) * 2)!
	d_iv := scope.alloc(u64(img_rows * h) * 2)!
	d2_split_qkv_bf16(d_img_qkv, d_iq, d_ik, d_iv, img_rows, h, stream)!
	d_iq_nw := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.img_q_norm',
		'${prefix}.img_q_norm.weight'], i64(cfg.head_dim), stream)!
	d_ik_nw := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.img_k_norm',
		'${prefix}.img_k_norm.weight'], i64(cfg.head_dim), stream)!
	d2_check_rc(cuda.diff_rmsnorm_per_head_bf16(d_iq, d_iq_nw, img_rows, cfg.num_heads,
		cfg.head_dim, cfg.qk_norm_eps, stream), '${prefix}.img_q_norm')!
	d2_check_rc(cuda.diff_rmsnorm_per_head_bf16(d_ik, d_ik_nw, img_rows, cfg.num_heads,
		cfg.head_dim, cfg.qk_norm_eps, stream), '${prefix}.img_k_norm')!

	// Text Q/K/V (batched; reuse block-0 post-QK-norm cache on exact hit).
	d_tq := scope.alloc(u64(txt_rows * h) * 2)!
	d_tk := scope.alloc(u64(txt_rows * h) * 2)!
	d_tv := scope.alloc(u64(txt_rows * h) * 2)!
	all_kv0_hit := if bsz == 1 { kv0_hit_b0 } else { kv0_hit_b0 && kv0_hit_b1 }
	if !all_kv0_hit {
		d_txt_n1 := scope.alloc(u64(txt_rows * h) * 2)!
		for b := 0; b < bsz; b++ {
			tm_b := d2_slice_bf16(d_txt_mod, b * 6 * h)
			gpu_weights.adaln_modulate_bf16(d2_slice_bf16(d_txt_in, b * txt_len * h), tm_b,
				d2_slice_bf16(tm_b, h), d2_slice_bf16(d_txt_n1, b * txt_len * h), txt_len, h,
				cfg.norm_eps, stream)!
		}
		d_txt_qkv := scope.alloc(u64(txt_rows * 3 * h) * 2)!
		d2_linear_bf16(mut w, mut scope, '${prefix}.txt_qkv', d_txt_n1, d_txt_qkv, txt_rows, h,
			3 * h, sd35_loras_for(loras_by_key, '${prefix}.txt_qkv'), stream)!
		d2_split_qkv_bf16(d_txt_qkv, d_tq, d_tk, d_tv, txt_rows, h, stream)!
		d_tq_nw := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.txt_q_norm',
			'${prefix}.txt_q_norm.weight'], i64(cfg.head_dim), stream)!
		d_tk_nw := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.txt_k_norm',
			'${prefix}.txt_k_norm.weight'], i64(cfg.head_dim), stream)!
		d2_check_rc(cuda.diff_rmsnorm_per_head_bf16(d_tq, d_tq_nw, txt_rows, cfg.num_heads,
			cfg.head_dim, cfg.qk_norm_eps, stream), '${prefix}.txt_q_norm')!
		d2_check_rc(cuda.diff_rmsnorm_per_head_bf16(d_tk, d_tk_nw, txt_rows, cfg.num_heads,
			cfg.head_dim, cfg.qk_norm_eps, stream), '${prefix}.txt_k_norm')!
		if bi == 0 && kv0_update {
			kv0_save_q_lbl := '${prefix}.kv0_save_q'
			kv0_save_k_lbl := '${prefix}.kv0_save_k'
			kv0_save_v_lbl := '${prefix}.kv0_save_v'
			for b := 0; b < bsz; b++ {
				if b == 1 && kv0_b0 != unsafe { nil } && voidptr(kv0_b0) == voidptr(kv0_b1) {
					continue
				}
				mut c := if b == 0 {
					unsafe { &GpuSd35TextKvCache(kv0_b0) }
				} else {
					unsafe { &GpuSd35TextKvCache(kv0_b1) }
				}
				if c != unsafe { nil } && c.valid && c.d_tq0 != unsafe { nil } {
					d2_check_rc(cuda.memcpy_async(c.d_tq0, d2_slice_bf16(d_tq, b * txt_len * h),
						txt_bytes, cuda.cuda_memcpy_device_to_device, stream), kv0_save_q_lbl)!
					d2_check_rc(cuda.memcpy_async(c.d_tk0, d2_slice_bf16(d_tk, b * txt_len * h),
						txt_bytes, cuda.cuda_memcpy_device_to_device, stream), kv0_save_k_lbl)!
					d2_check_rc(cuda.memcpy_async(c.d_tv0, d2_slice_bf16(d_tv, b * txt_len * h),
						txt_bytes, cuda.cuda_memcpy_device_to_device, stream), kv0_save_v_lbl)!
					c.kv0_valid = true
					c.kv0_sig_bits = sig_bits
					c.kv0_pool_ptr = if b == 0 { pool_ptr_b0 } else { pool_ptr_b1 }
					c.kv0_pool_hash = if b == 0 { pool_hash_b0 } else { pool_hash_b1 }
					c.kv0_misses++
				}
			}
		}
	} else {
		kv0_load_q_lbl := '${prefix}.kv0_load_q'
		kv0_load_k_lbl := '${prefix}.kv0_load_k'
		kv0_load_v_lbl := '${prefix}.kv0_load_v'
		for b := 0; b < bsz; b++ {
			mut c := if b == 0 {
				unsafe { &GpuSd35TextKvCache(kv0_b0) }
			} else {
				unsafe { &GpuSd35TextKvCache(kv0_b1) }
			}
			d2_check_rc(cuda.memcpy_async(d2_slice_bf16(d_tq, b * txt_len * h), c.d_tq0,
				txt_bytes, cuda.cuda_memcpy_device_to_device, stream), kv0_load_q_lbl)!
			d2_check_rc(cuda.memcpy_async(d2_slice_bf16(d_tk, b * txt_len * h), c.d_tk0,
				txt_bytes, cuda.cuda_memcpy_device_to_device, stream), kv0_load_k_lbl)!
			d2_check_rc(cuda.memcpy_async(d2_slice_bf16(d_tv, b * txt_len * h), c.d_tv0,
				txt_bytes, cuda.cuda_memcpy_device_to_device, stream), kv0_load_v_lbl)!
			c.kv0_hits++
		}
	}

	d_q_all := scope.alloc(u64(bsz * joint_len * h) * 2)!
	d_k_all := scope.alloc(u64(bsz * joint_len * h) * 2)!
	d_v_all := scope.alloc(u64(bsz * joint_len * h) * 2)!
	d_attn_all := scope.alloc(u64(bsz * joint_len * h) * 2)!
	pag_id_lbl := '${prefix}.pag_id'
	joint_sdpa_lbl := '${prefix}.joint_sdpa'
	for b := 0; b < bsz; b++ {
		d2_concat_rows_bf16(d2_slice_bf16(d_iq, b * img_len * h), img_len,
			d2_slice_bf16(d_tq, b * txt_len * h), txt_len, h,
			d2_slice_bf16(d_q_all, b * joint_len * h), stream)!
		d2_concat_rows_bf16(d2_slice_bf16(d_ik, b * img_len * h), img_len,
			d2_slice_bf16(d_tk, b * txt_len * h), txt_len, h,
			d2_slice_bf16(d_k_all, b * joint_len * h), stream)!
		d2_concat_rows_bf16(d2_slice_bf16(d_iv, b * img_len * h), img_len,
			d2_slice_bf16(d_tv, b * txt_len * h), txt_len, h,
			d2_slice_bf16(d_v_all, b * joint_len * h), stream)!
		ab := d2_slice_bf16(d_attn_all, b * joint_len * h)
		if pag_perturb {
			d2_check_rc(cuda.memcpy_async(ab, d2_slice_bf16(d_v_all, b * joint_len * h),
				joint_bytes, cuda.cuda_memcpy_device_to_device, stream), pag_id_lbl)!
		} else {
			d2_check_rc(cuda.diff_gqa_sdpa_bf16(d2_slice_bf16(d_q_all, b * joint_len * h),
				d2_slice_bf16(d_k_all, b * joint_len * h),
				d2_slice_bf16(d_v_all, b * joint_len * h), ab, joint_len, joint_len,
				cfg.num_heads, cfg.num_heads, cfg.head_dim, 0, sm_scale, stream),
				joint_sdpa_lbl)!
		}
	}

	d_img_attn := scope.alloc(u64(img_rows * h) * 2)!
	d_txt_attn := scope.alloc(u64(txt_rows * h) * 2)!
	if bsz == 1 {
		d2_linear_bf16(mut w, mut scope, '${prefix}.img_proj', d_attn_all, d_img_attn, img_len,
			h, h, sd35_loras_for(loras_by_key, '${prefix}.img_proj'), stream)!
		d2_linear_bf16(mut w, mut scope, '${prefix}.txt_proj',
			d2_slice_bf16(d_attn_all, img_len * h), d_txt_attn, txt_len, h, h,
			sd35_loras_for(loras_by_key, '${prefix}.txt_proj'), stream)!
	} else {
		d_img_cat := d_iq
		d_txt_cat := d_tq
		gather_img_lbl := '${prefix}.gather_img'
		gather_txt_lbl := '${prefix}.gather_txt'
		for b := 0; b < bsz; b++ {
			d2_check_rc(cuda.memcpy_async(d2_slice_bf16(d_img_cat, b * img_len * h),
				d2_slice_bf16(d_attn_all, b * joint_len * h), img_bytes,
				cuda.cuda_memcpy_device_to_device, stream), gather_img_lbl)!
			d2_check_rc(cuda.memcpy_async(d2_slice_bf16(d_txt_cat, b * txt_len * h),
				d2_slice_bf16(d_attn_all, b * joint_len * h + img_len * h), txt_bytes,
				cuda.cuda_memcpy_device_to_device, stream), gather_txt_lbl)!
		}
		d2_linear_bf16(mut w, mut scope, '${prefix}.img_proj', d_img_cat, d_img_attn, img_rows,
			h, h, sd35_loras_for(loras_by_key, '${prefix}.img_proj'), stream)!
		d2_linear_bf16(mut w, mut scope, '${prefix}.txt_proj', d_txt_cat, d_txt_attn, txt_rows,
			h, h, sd35_loras_for(loras_by_key, '${prefix}.txt_proj'), stream)!
	}

	mut d_img_x := scope.alloc(u64(img_rows * h) * 2)!
	d_txt_x := scope.alloc(u64(txt_rows * h) * 2)!
	for b := 0; b < bsz; b++ {
		im_b := d2_slice_bf16(d_img_mod, b * img_mod_dim)
		tm_b := d2_slice_bf16(d_txt_mod, b * 6 * h)
		gpu_weights.gated_residual_bf16(d2_slice_bf16(d_img_in, b * img_len * h),
			d2_slice_bf16(d_img_attn, b * img_len * h), d2_slice_bf16(im_b, 2 * h),
			d2_slice_bf16(d_img_x, b * img_len * h), img_len, h, stream)!
		gpu_weights.gated_residual_bf16(d2_slice_bf16(d_txt_in, b * txt_len * h),
			d2_slice_bf16(d_txt_attn, b * txt_len * h), d2_slice_bf16(tm_b, 2 * h),
			d2_slice_bf16(d_txt_x, b * txt_len * h), txt_len, h, stream)!
	}

	if has_dual {
		d_dual_n := scope.alloc(u64(img_rows * h) * 2)!
		for b := 0; b < bsz; b++ {
			im_b := d2_slice_bf16(d_img_mod, b * img_mod_dim)
			gpu_weights.adaln_modulate_bf16(d2_slice_bf16(d_img_in, b * img_len * h),
				d2_slice_bf16(im_b, 6 * h), d2_slice_bf16(im_b, 7 * h),
				d2_slice_bf16(d_dual_n, b * img_len * h), img_len, h, cfg.norm_eps, stream)!
		}
		d_dual_qkv := scope.alloc(u64(img_rows * 3 * h) * 2)!
		d2_linear_bf16(mut w, mut scope, '${prefix}.dual_qkv', d_dual_n, d_dual_qkv, img_rows,
			h, 3 * h, sd35_loras_for(loras_by_key, '${prefix}.dual_qkv'), stream)!
		d_dq := scope.alloc(u64(img_rows * h) * 2)!
		d_dk := scope.alloc(u64(img_rows * h) * 2)!
		d_dv := scope.alloc(u64(img_rows * h) * 2)!
		d2_split_qkv_bf16(d_dual_qkv, d_dq, d_dk, d_dv, img_rows, h, stream)!
		d_dq_nw := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.dual_q_norm',
			'${prefix}.dual_q_norm.weight'], i64(cfg.head_dim), stream)!
		d_dk_nw := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.dual_k_norm',
			'${prefix}.dual_k_norm.weight'], i64(cfg.head_dim), stream)!
		d2_check_rc(cuda.diff_rmsnorm_per_head_bf16(d_dq, d_dq_nw, img_rows, cfg.num_heads,
			cfg.head_dim, cfg.qk_norm_eps, stream), '${prefix}.dual_q_norm')!
		d2_check_rc(cuda.diff_rmsnorm_per_head_bf16(d_dk, d_dk_nw, img_rows, cfg.num_heads,
			cfg.head_dim, cfg.qk_norm_eps, stream), '${prefix}.dual_k_norm')!
		d_dual_raw := scope.alloc(u64(img_rows * h) * 2)!
		dual_sdpa_lbl := '${prefix}.dual_sdpa'
		for b := 0; b < bsz; b++ {
			d2_check_rc(cuda.diff_gqa_sdpa_bf16(d2_slice_bf16(d_dq, b * img_len * h),
				d2_slice_bf16(d_dk, b * img_len * h), d2_slice_bf16(d_dv, b * img_len * h),
				d2_slice_bf16(d_dual_raw, b * img_len * h), img_len, img_len, cfg.num_heads,
				cfg.num_heads, cfg.head_dim, 0, sm_scale, stream), dual_sdpa_lbl)!
		}
		d_dual_out := scope.alloc(u64(img_rows * h) * 2)!
		d2_linear_bf16(mut w, mut scope, '${prefix}.dual_proj', d_dual_raw, d_dual_out,
			img_rows, h, h, sd35_loras_for(loras_by_key, '${prefix}.dual_proj'), stream)!
		d_img_dual := scope.alloc(u64(img_rows * h) * 2)!
		for b := 0; b < bsz; b++ {
			im_b := d2_slice_bf16(d_img_mod, b * img_mod_dim)
			gpu_weights.gated_residual_bf16(d2_slice_bf16(d_img_x, b * img_len * h),
				d2_slice_bf16(d_dual_out, b * img_len * h), d2_slice_bf16(im_b, 8 * h),
				d2_slice_bf16(d_img_dual, b * img_len * h), img_len, h, stream)!
		}
		d_img_x = d_img_dual
	}

	// Image MLP branch (tanh-GELU, batched).
	d_img_n2 := scope.alloc(u64(img_rows * h) * 2)!
	for b := 0; b < bsz; b++ {
		im_b := d2_slice_bf16(d_img_mod, b * img_mod_dim)
		gpu_weights.adaln_modulate_bf16(d2_slice_bf16(d_img_x, b * img_len * h), d2_slice_bf16(im_b, 3 * h),
			d2_slice_bf16(im_b, 4 * h), d2_slice_bf16(d_img_n2, b * img_len * h), img_len, h,
			cfg.norm_eps, stream)!
	}
	d_img_h := scope.alloc(u64(img_rows * m) * 2)!
	d2_linear_bf16(mut w, mut scope, '${prefix}.img_mlp_fc1', d_img_n2, d_img_h, img_rows, h,
		m, sd35_loras_for(loras_by_key, '${prefix}.img_mlp_fc1'), stream)!
	d2_check_rc(cuda.diff_act_bf16(d_img_h, d_img_h, i64(img_rows) * i64(m), 1, stream),
		'${prefix}.img_mlp.gelu')!
	d_img_mlp_out := scope.alloc(u64(img_rows * h) * 2)!
	d2_linear_bf16(mut w, mut scope, '${prefix}.img_mlp_fc2', d_img_h, d_img_mlp_out, img_rows,
		m, h, sd35_loras_for(loras_by_key, '${prefix}.img_mlp_fc2'), stream)!
	for b := 0; b < bsz; b++ {
		im_b := d2_slice_bf16(d_img_mod, b * img_mod_dim)
		gpu_weights.gated_residual_bf16(d2_slice_bf16(d_img_x, b * img_len * h),
			d2_slice_bf16(d_img_mlp_out, b * img_len * h), d2_slice_bf16(im_b, 5 * h),
			d2_slice_bf16(d_img_out, b * img_len * h), img_len, h, stream)!
	}

	// Text MLP branch (tanh-GELU, batched).
	d_txt_n2 := scope.alloc(u64(txt_rows * h) * 2)!
	for b := 0; b < bsz; b++ {
		tm_b := d2_slice_bf16(d_txt_mod, b * 6 * h)
		gpu_weights.adaln_modulate_bf16(d2_slice_bf16(d_txt_x, b * txt_len * h), d2_slice_bf16(tm_b, 3 * h),
			d2_slice_bf16(tm_b, 4 * h), d2_slice_bf16(d_txt_n2, b * txt_len * h), txt_len, h,
			cfg.norm_eps, stream)!
	}
	d_txt_h := scope.alloc(u64(txt_rows * m) * 2)!
	d2_linear_bf16(mut w, mut scope, '${prefix}.txt_mlp_fc1', d_txt_n2, d_txt_h, txt_rows, h,
		m, sd35_loras_for(loras_by_key, '${prefix}.txt_mlp_fc1'), stream)!
	d2_check_rc(cuda.diff_act_bf16(d_txt_h, d_txt_h, i64(txt_rows) * i64(m), 1, stream),
		'${prefix}.txt_mlp.gelu')!
	d_txt_mlp_out := scope.alloc(u64(txt_rows * h) * 2)!
	d2_linear_bf16(mut w, mut scope, '${prefix}.txt_mlp_fc2', d_txt_h, d_txt_mlp_out, txt_rows,
		m, h, sd35_loras_for(loras_by_key, '${prefix}.txt_mlp_fc2'), stream)!
	for b := 0; b < bsz; b++ {
		tm_b := d2_slice_bf16(d_txt_mod, b * 6 * h)
		gpu_weights.gated_residual_bf16(d2_slice_bf16(d_txt_x, b * txt_len * h),
			d2_slice_bf16(d_txt_mlp_out, b * txt_len * h), d2_slice_bf16(tm_b, 5 * h),
			d2_slice_bf16(d_txt_out, b * txt_len * h), txt_len, h, stream)!
	}
}

// sd35_controlnet_residuals_gpu executes an SD3.5 MMDiT ControlNet encoder on GPU,
// returning device-resident zero-out projection buffers owned by scope.
fn sd35_controlnet_residuals_gpu(cfg &cpu_arch.Sd35Config, cn &GpuSd35ControlNet, mut scope gpu_weights.GpuBufScope, d_base_img voidptr, img_len int, d_ctrl_map voidptr, height int, width int, d_txt_in voidptr, txt_len int, d_c_silu voidptr, stream cuda.Stream) ![]voidptr {
	if cn.weights == unsafe { nil } {
		return error('gpu_sd35_forward: controlnet ${cn.name} has nil weights')
	}
	if cn.num_blocks < 1 || cn.num_blocks > cfg.depth {
		return error('gpu_sd35_forward: controlnet ${cn.name} invalid num_blocks=${cn.num_blocks}')
	}
	h := cfg.hidden_size
	mut cw := cn.weights
	d_ctrl_tok := scope.alloc(u64(img_len * h) * 2)!
	sd35_patchify_conv_gpu(mut cw, mut scope, 'control_proj', d_ctrl_map, cfg.in_channels,
		height, width, h, cfg.patch_size, d_ctrl_tok, stream)!

	mut d_c_img := scope.alloc(u64(img_len * h) * 2)!
	mut d_c_img_next := scope.alloc(u64(img_len * h) * 2)!
	mut d_c_txt := scope.alloc(u64(txt_len * h) * 2)!
	mut d_c_txt_next := scope.alloc(u64(txt_len * h) * 2)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_base_img, d_ctrl_tok, d_c_img, img_len, h, 0, 1.0,
		stream), 'sd35.cn.add_hint')!
	d2_check_rc(cuda.memcpy_async(d_c_txt, d_txt_in, u64(txt_len * h) * 2,
		cuda.cuda_memcpy_device_to_device, stream), 'sd35.cn.copy_txt')!

	cn_loras := cn.loras_by_key
	mut residuals := []voidptr{cap: cn.num_blocks}
	for bi in 0 .. cn.num_blocks {
		has_dual := cfg.has_dual_attn(bi)
		sd35_joint_block_gpu(cfg, mut cw, mut scope, bi, has_dual, d_c_img, img_len, d_c_txt,
			txt_len, d_c_silu, d_c_img_next, d_c_txt_next, cn_loras, stream)!
		d_c_img, d_c_img_next = d_c_img_next, d_c_img
		d_c_txt, d_c_txt_next = d_c_txt_next, d_c_txt
		d_res := scope.alloc(u64(img_len * h) * 2)!
		d2_linear_bf16(mut cw, mut scope, sd35_zero_out_proj_key(bi), d_c_img, d_res, img_len, h,
			h, []gpu_weights.GpuLoraAdapter{}, stream)!
		residuals << d_res
	}
	return residuals
}

fn sd35_zero_out_proj_key(bi int) string {
	return 'zero_out_projs.${bi}'
}

fn unet_tb_pfx(p string, bi int) string {
	return '${p}.transformer_blocks.${bi}'
}

fn unet_blk_pfx(side string, li int, kind string, ji int) string {
	return '${side}.${li}.${kind}.${ji}'
}

fn unet_sub_key(p string, s string) string {
	return '${p}.${s}'
}

fn unet_stage_key(side string, li int, s string) string {
	return '${side}.${li}.${s}'
}

fn unet_idx_key(p string, i int) string {
	return '${p}.${i}'
}

fn unet_dense_out_dim(w &gpu_weights.GpuModelWeights, key string, fallback int) int {
	if l := w.exl3_layers[key] {
		return l.out_features
	}
	if b := w.dense_tensors['${key}.weight'] {
		return int(b.shape[0])
	}
	if b := w.dense_tensors[key] {
		return int(b.shape[0])
	}
	return fallback
}

// gpu_sd35_forward_with_scope executes full-graph BF16 SD3.5 MMDiT velocity prediction
// using a caller-owned reusable GpuBufScope bump arena so denoising loops avoid per-step alloc/free.
pub fn gpu_sd35_forward_with_scope(cfg &cpu_arch.Sd35Config, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, params &GpuSd35ForwardParams, stream cuda.Stream) ! {
	cfg.validate()!
	if params.d_latent == unsafe { nil } || params.d_context == unsafe { nil }
		|| params.d_pooled == unsafe { nil } || params.d_out_vel == unsafe { nil } {
		return error('gpu_sd35_forward: latent, context, pooled, and out_vel pointers must be non-nil')
	}
	if params.width <= 0 || params.height <= 0 || params.width % cfg.patch_size != 0
		|| params.height % cfg.patch_size != 0 {
		return error('gpu_sd35_forward: invalid latent dims ${params.width}x${params.height} for patch=${cfg.patch_size}')
	}
	if params.txt_len <= 0 {
		return error('gpu_sd35_forward: txt_len must be >= 1')
	}
	if !core.is_finite_f32(params.sigma) || !core.is_finite_f32(params.step_frac) {
		return error('gpu_sd35_forward: non-finite sigma or step_frac')
	}
	if params.control_units.len != params.control_maps.len {
		return error('gpu_sd35_forward: control_units (${params.control_units.len}) != control_maps (${params.control_maps.len})')
	}

	h := cfg.hidden_size
	h_p := params.height / cfg.patch_size
	w_p := params.width / cfg.patch_size
	img_len := h_p * w_p
	txt_len := params.txt_len

	// 1. Patchify + 2D Conv + centered 2D sinusoidal positional embedding.
	mut d_img := scope.alloc(u64(img_len * h) * 2)!
	sd35_patchify_conv_gpu(mut w, mut scope, 'patch_proj', params.d_latent, cfg.in_channels,
		params.height, params.width, h, cfg.patch_size, d_img, stream)!
	if params.in_graph {
		cache_key := '${h_p}x${w_p}x${h}x${cfg.pos_embed_max_size}'
		img_bytes := u64(img_len * h) * 2
		if cached := w.pos_embed_cache[cache_key] {
			if cached.dev_ptr == unsafe { nil } || cached.bytes < img_bytes {
				return error('gpu_sd35_forward: pos_embed cache invalid for graph capture')
			}
		} else {
			return error('gpu_sd35_forward: pos_embed must be pre-warmed before graph capture')
		}
	}
	d_pos := sd35_load_or_build_pos_embed(mut w, mut scope, h_p, w_p, h, cfg.pos_embed_max_size,
		stream)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_img, d_pos, d_img, img_len, h, 0, 1.0, stream),
		'sd35.add_pos_embed')!

	// 2. Context embedder & time/pooled conditioning vector.
	mut d_txt := scope.alloc(u64(txt_len * h) * 2)!
	mut kv0_hit := false
	mut kv0_update := false
	sig_bits := math.f32_bits(params.sigma)
	mut pool_hash := params.pooled_hash
	if params.text_kv != unsafe { nil } {
		mut c := unsafe { &GpuSd35TextKvCache(params.text_kv) }
		w_epoch := unet_weights_epoch(&w)
		lora_ep := sd35_kv_lora_epoch(params.loras_by_key)
		if params.in_graph {
			if !c.valid || c.d_txt_proj == unsafe { nil } || c.weights_ptr != voidptr(&w)
				|| c.weights_epoch != w_epoch || c.hidden_size != h
				|| c.joint_dim != cfg.joint_attention_dim || c.num_heads != cfg.num_heads
				|| c.head_dim != cfg.head_dim || c.norm_eps != cfg.norm_eps
				|| c.qk_norm_eps != cfg.qk_norm_eps || c.lora_epoch != lora_ep
				|| c.ctx_ptr != params.d_context || c.txt_len != txt_len {
				return error('gpu_sd35_forward: text_kv must be pre-populated before graph capture')
			}
		} else {
			ctx_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(txt_len),
				u64(cfg.joint_attention_dim))!, u64(2))!
			ch := if params.ctx_hash != 0 {
				params.ctx_hash
			} else {
				gpu_weights.qwen_dit_hash_bf16_device(params.d_context, ctx_bytes, stream)!
			}
			pool_bytes := core.checked_mul_u64(u64(cfg.pooled_projection_dim), u64(2))!
			if pool_hash == 0 {
				pool_hash = gpu_weights.qwen_dit_hash_bf16_device(params.d_pooled, pool_bytes, stream)!
			}
			_ = sd35_kv_ensure_proj(mut c, mut w, mut scope, cfg, params.d_context, txt_len,
				ch, w_epoch, lora_ep, stream)!
			kv0_hit = c.kv0_valid && c.d_tq0 != unsafe { nil } && c.kv0_sig_bits == sig_bits
				&& c.kv0_pool_ptr == params.d_pooled && c.kv0_pool_hash == pool_hash
			kv0_update = !kv0_hit
		}
		// Copy cached projection into mutable per-step working buffer (never mutate cache).
		d2_check_rc(cuda.memcpy_async(d_txt, c.d_txt_proj, u64(txt_len * h) * 2,
			cuda.cuda_memcpy_device_to_device, stream), 'sd35.txt_kv.copy_proj')!
	} else {
		d2_linear_bf16(mut w, mut scope, 'context_proj', params.d_context, d_txt, txt_len,
			cfg.joint_attention_dim, h, []gpu_weights.GpuLoraAdapter{}, stream)!
	}

	d_cond := scope.alloc(u64(h) * 2)!
	sd35_compute_cond_vec_gpu_mode(cfg, mut w, mut scope, params.sigma, params.d_t_val,
		params.in_graph, params.d_pooled, d_cond, stream)!
	d_c_silu := scope.alloc(u64(h) * 2)!
	d2_check_rc(cuda.diff_act_bf16(d_cond, d_c_silu, i64(h), 0, stream), 'sd35.cond_silu')!

	// 3. Optional real SD3.5 ControlNet encoders (fail-fast if requested without weights).
	mut cn_res_list := [][]voidptr{len: params.control_units.len, init: []voidptr{}}
	for ui, unit in params.control_units {
		if !core.is_finite_f32(unit.weight) || unit.weight < 0.0 || unit.weight > 4.0 {
			return error('gpu_sd35_forward: invalid controlnet weight ${unit.weight}')
		}
		if unit.weight == 0.0 || params.step_frac < unit.guidance_start
			|| params.step_frac > unit.guidance_end {
			continue
		}
		if params.control_maps[ui] == unsafe { nil } {
			return error('gpu_sd35_forward: nil control map for unit ${unit.model}')
		}
		mut found := false
		for cn in params.controlnets {
			if cn.name == unit.model {
				cn_res_list[ui] = sd35_controlnet_residuals_gpu(cfg, &cn, mut scope, d_img,
					img_len, params.control_maps[ui], params.height, params.width, d_txt,
					txt_len, d_c_silu, stream)!
				found = true
				break
			}
		}
		if !found {
			return error('gpu_sd35_forward: controlnet ${unit.model} requested without loaded weights')
		}
	}

	// 4. Dual-stream joint MMDiT blocks.
	mut d_img_next := scope.alloc(u64(img_len * h) * 2)!
	mut d_txt_next := scope.alloc(u64(txt_len * h) * 2)!
	mid_blk := cfg.depth / 2
	for bi in 0 .. cfg.depth {
		sd35_joint_block_gpu_b(cfg, mut w, mut scope, bi, 1, cfg.has_dual_attn(bi),
			params.pag_perturb_mid && bi == mid_blk, d_img, img_len, d_txt, txt_len,
			d_c_silu, d_img_next, d_txt_next, params.loras_by_key, params.text_kv,
			unsafe { nil }, bi == 0 && kv0_hit, false, bi == 0 && kv0_update, sig_bits,
			params.d_pooled, pool_hash, unsafe { nil }, 0, stream)!
		d_img, d_img_next = d_img_next, d_img
		d_txt, d_txt_next = d_txt_next, d_txt
		for ui, unit in params.control_units {
			if cn_res_list[ui].len <= bi {
				continue
			}
			eff_w := core.controlnet_effective_weight(&unit, params.step_frac, bi, cfg.depth)
			if eff_w == 0.0 {
				continue
			}
			d2_check_rc(cuda.diff_add_bias_bf16(d_img, cn_res_list[ui][bi], d_img, img_len, h,
				0, eff_w, stream), 'sd35.cn.inject')!
		}
	}

	// 5. Final AdaLN modulation, projection, and unpatchify to velocity [out_ch, H, W].
	d_final_mod := scope.alloc(u64(2 * h) * 2)!
	d2_linear_bf16(mut w, mut scope, 'final_ada_proj', d_c_silu, d_final_mod, 1, h, 2 * h,
		[]gpu_weights.GpuLoraAdapter{}, stream)!
	d_norm_out := scope.alloc(u64(img_len * h) * 2)!
	gpu_weights.adaln_modulate_bf16(d_img, d2_slice_bf16(d_final_mod, 0), d2_slice_bf16(d_final_mod, h),
		d_norm_out, img_len, h, cfg.norm_eps, stream)!
	tok_out_dim := cfg.out_channels * cfg.patch_size * cfg.patch_size
	d_tok_out := scope.alloc(u64(img_len * tok_out_dim) * 2)!
	d2_linear_bf16(mut w, mut scope, 'final_proj', d_norm_out, d_tok_out, img_len, h,
		tok_out_dim, []gpu_weights.GpuLoraAdapter{}, stream)!
	sd35_unpatchify_gpu(d_tok_out, cfg.out_channels, h_p, w_p, cfg.patch_size, params.d_out_vel,
		stream)!

	if params.d_nonfinite != unsafe { nil } {
		vel_elems := i64(cfg.out_channels) * i64(params.height) * i64(params.width)
		gpu_weights.check_finite_bf16_accum(params.d_out_vel, vel_elems, params.d_nonfinite, stream)!
	}
}
