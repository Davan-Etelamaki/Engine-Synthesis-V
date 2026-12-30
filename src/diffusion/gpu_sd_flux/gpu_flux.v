module gpu_sd_flux

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

// FluxScratch holds caller-scoped reusable device workspace and cached static RoPE
// position IDs for a single stateless Flux/Flux3 generation request. Always call
// free() before the request returns (zero global state, zero cross-request caching).
pub struct FluxScratch {
pub mut:
	arena        gpu_weights.GpuBufScope
	stream       cuda.Stream
	pos4_valid   bool
	pos4_txt_len int
	pos4_lat_h   int
	pos4_lat_w   int
	d_pos4       voidptr
	pos3_valid   bool
	pos3_txt_len int
	pos3_ph      int
	pos3_pw      int
	d_pos3       voidptr
}

pub fn (mut fs FluxScratch) free() {
	if fs.stream != unsafe { nil } && (fs.d_pos4 != unsafe { nil } || fs.d_pos3 != unsafe { nil }) {
		core.sync_stream_log(fs.stream, 'FluxScratch.free')
	}
	fs.arena.free_all()
	if fs.d_pos4 != unsafe { nil } {
		cuda.free_device(fs.d_pos4)
		fs.d_pos4 = unsafe { nil }
	}
	fs.pos4_valid = false
	fs.pos4_txt_len = 0
	fs.pos4_lat_h = 0
	fs.pos4_lat_w = 0
	if fs.d_pos3 != unsafe { nil } {
		cuda.free_device(fs.d_pos3)
		fs.d_pos3 = unsafe { nil }
	}
	fs.pos3_valid = false
	fs.pos3_txt_len = 0
	fs.pos3_ph = 0
	fs.pos3_pw = 0
}

fn (mut fs FluxScratch) get_pos4(txt_len int, lat_h int, lat_w int, stream cuda.Stream) !voidptr {
	if stream != unsafe { nil } {
		fs.stream = stream
	}
	if fs.pos4_valid && fs.d_pos4 != unsafe { nil } && fs.pos4_txt_len == txt_len
		&& fs.pos4_lat_h == lat_h && fs.pos4_lat_w == lat_w {
		return fs.d_pos4
	}
	if fs.d_pos4 != unsafe { nil } {
		if fs.stream != unsafe { nil } {
			core.sync_stream_log(fs.stream, 'FluxScratch.get_pos4')
		}
		cuda.free_device(fs.d_pos4)
		fs.d_pos4 = unsafe { nil }
	}
	fs.pos4_valid = false
	pos_4d := cpu_arch.flux3_build_4d_pos(txt_len, lat_h, lat_w, lat_h, lat_w)
	mut pos_4d_i32 := []i32{len: pos_4d.len}
	for i, pv in pos_4d {
		pos_4d_i32[i] = i32(pv)
	}
	pos_bytes := core.checked_mul_u64(u64(pos_4d_i32.len), u64(sizeof(i32)))!
	d_pos := cuda.malloc_device(pos_bytes)!
	gfl_sync_h2d(d_pos, pos_4d_i32.data, pos_bytes, stream, 'flux3.pos_4d_h2d') or {
		cuda.free_device(d_pos)
		return err
	}
	fs.d_pos4 = d_pos
	fs.pos4_txt_len = txt_len
	fs.pos4_lat_h = lat_h
	fs.pos4_lat_w = lat_w
	fs.pos4_valid = true
	return d_pos
}

fn (mut fs FluxScratch) get_pos3(txt_len int, ph int, pw int, stream cuda.Stream) !voidptr {
	if stream != unsafe { nil } {
		fs.stream = stream
	}
	if fs.pos3_valid && fs.d_pos3 != unsafe { nil } && fs.pos3_txt_len == txt_len
		&& fs.pos3_ph == ph && fs.pos3_pw == pw {
		return fs.d_pos3
	}
	if fs.d_pos3 != unsafe { nil } {
		if fs.stream != unsafe { nil } {
			core.sync_stream_log(fs.stream, 'FluxScratch.get_pos3')
		}
		cuda.free_device(fs.d_pos3)
		fs.d_pos3 = unsafe { nil }
	}
	fs.pos3_valid = false
	pos_3d := cpu_arch.flux_build_pos_ids(txt_len, ph, pw)
	mut pos_3d_i32 := []i32{len: pos_3d.len}
	for i, pv in pos_3d {
		pos_3d_i32[i] = i32(pv)
	}
	pos_bytes := core.checked_mul_u64(u64(pos_3d_i32.len), u64(sizeof(i32)))!
	d_pos := cuda.malloc_device(pos_bytes)!
	gfl_sync_h2d(d_pos, pos_3d_i32.data, pos_bytes, stream, 'flux.pos_3d_h2d') or {
		cuda.free_device(d_pos)
		return err
	}
	fs.d_pos3 = d_pos
	fs.pos3_txt_len = txt_len
	fs.pos3_ph = ph
	fs.pos3_pw = pw
	fs.pos3_valid = true
	return d_pos
}

// gfl_arena_bf16 allocates a 256-byte-aligned BF16 buffer from scope.
fn gfl_arena_bf16(mut scope gpu_weights.GpuBufScope, rows int, cols int) !(voidptr, u64) {
	if rows <= 0 || cols <= 0 {
		return error('gpu_flux: invalid BF16 dims rows=${rows} cols=${cols}')
	}
	elems := core.checked_mul_u64(u64(rows), u64(cols))!
	bytes := core.checked_mul_u64(elems, u64(2))!
	ptr := scope.alloc(bytes)!
	return ptr, bytes
}

// gfl_ptr_off returns base + byte_off.
fn gfl_ptr_off(base voidptr, byte_off u64) voidptr {
	return unsafe { voidptr(u64(base) + byte_off) }
}

// gfl_sync_h2d uploads host bytes to device on stream and synchronizes.
fn gfl_sync_h2d(dst voidptr, src voidptr, bytes u64, stream cuda.Stream, label string) ! {
	if bytes == 0 {
		return
	}
	rc := cuda.memcpy_async(dst, src, bytes, cuda.cuda_memcpy_host_to_device, stream)
	if rc != 0 {
		return error('${label}: H2D memcpy failed rc=${rc}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('${label}: stream sync after H2D failed rc=${rc_sync}')
	}
}

// gfl_validate_loras validates every adapter up front (default-DENY on invalid state).
fn gfl_validate_loras(loras_by_key map[string][]gpu_weights.GpuLoraAdapter) ! {
	for _, ads in loras_by_key {
		for ad in ads {
			if ad.scale == 0.0 {
				continue
			}
			if ad.a_mat == unsafe { nil } || ad.b_mat == unsafe { nil }
				|| ad.tmp_rank == unsafe { nil } {
				return error('gpu_flux: lora adapter pointers must be non-nil')
			}
			if ad.in_dim <= 0 || ad.out_dim <= 0 || ad.rank <= 0 {
				return error('gpu_flux: lora adapter dims must be positive (${ad.in_dim}x${ad.out_dim}, r=${ad.rank})')
			}
			if !core.is_finite_f32(ad.scale) {
				return error('gpu_flux: lora adapter scale must be finite, got ${ad.scale}')
			}
		}
	}
}

// gfl_lookup_loras resolves LoRA adapters matching canonical layer keys in layer_keys
// and verifies their dimensions match (k_dim, n_dim). Never matches by shape alone.
pub fn gfl_lookup_loras(loras_by_key map[string][]gpu_weights.GpuLoraAdapter, layer_keys []string, k_dim int, n_dim int) []gpu_weights.GpuLoraAdapter {
	if loras_by_key.len == 0 {
		return []gpu_weights.GpuLoraAdapter{}
	}
	mut out := []gpu_weights.GpuLoraAdapter{}
	mut seen_keys := map[string]bool{}
	for raw_k in layer_keys {
		base_k := if raw_k.ends_with('.weight') { raw_k.all_before_last('.weight') } else { raw_k }
		for cand in [base_k, '${base_k}.weight'] {
			if cand in seen_keys {
				continue
			}
			seen_keys[cand] = true
			if ads := loras_by_key[cand] {
				for ad in ads {
					if ad.in_dim == k_dim && ad.out_dim == n_dim && ad.scale != 0.0 {
						out << ad
					}
				}
			}
		}
	}
	return out
}

// gfl_find_dense finds the first matching dense tensor among candidate keys.
fn gfl_find_dense(w &gpu_weights.GpuModelWeights, candidates []string) ?gpu_weights.GpuTensorBuf {
	for k in candidates {
		if buf := w.dense_tensors[k] {
			return buf
		}
	}
	return none
}

// gfl_require_dense resolves a required dense tensor or fails loudly.
fn gfl_require_dense(w &gpu_weights.GpuModelWeights, candidates []string, label string) !gpu_weights.GpuTensorBuf {
	if buf := gfl_find_dense(w, candidates) {
		if buf.dev_ptr == unsafe { nil } {
			return error('gpu_flux: dense tensor ${buf.name} (${label}) has nil dev_ptr')
		}
		return buf
	}
	return error('gpu_flux: missing required dense tensor for ${label} (tried: ${candidates.join(', ')})')
}

// gfl_find_exl3 finds the first matching EXL3 layer among candidate keys.
fn gfl_find_exl3(w &gpu_weights.GpuModelWeights, candidates []string) ?gpu_weights.GpuExl3Layer {
	for k in candidates {
		if layer := w.exl3_layers[k] {
			return layer
		}
	}
	return none
}

// gfl_tensor_as_bf16 converts a dense GPU tensor to BF16 and caches it in w.bf16_cache.
// F8_E4M3 is accepted only when allow_unscaled_fp8 is explicitly enabled on the weights.
fn gfl_tensor_as_bf16(mut w gpu_weights.GpuModelWeights, buf &gpu_weights.GpuTensorBuf, expected_elems u64, label string, stream cuda.Stream) !voidptr {
	return gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, buf, false, expected_elems, label,
		stream)
}

fn gfl_tensor_as_bf16_pol(mut w gpu_weights.GpuModelWeights, buf &gpu_weights.GpuTensorBuf, allow_unscaled_fp8 bool, expected_elems u64, label string, stream cuda.Stream) !voidptr {
	return gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, buf, allow_unscaled_fp8, expected_elems,
		label, stream)
}

// gfl_run_linear runs an EXL3 or dense linear projection with optional bias and
// matching non-destructive multi-LoRA adapters into BF16 out[rows, out_dim].
fn gfl_run_linear(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, layer_keys []string, x_bf16 voidptr, out_bf16 voidptr, rows int, in_dim int, out_dim int, require_bias bool, loras map[string][]gpu_weights.GpuLoraAdapter, label string, stream cuda.Stream) ! {
	if rows <= 0 || in_dim <= 0 || out_dim <= 0 {
		return error('gpu_flux: invalid linear dims (${rows}, ${in_dim}, ${out_dim}) for ${label}')
	}
	mark := scope.save_mark()
	defer {
		scope.restore_mark(mark)
	}
	mut bias_keys := []string{cap: layer_keys.len}
	mut wt_keys := []string{cap: layer_keys.len * 2}
	for k in layer_keys {
		bias_keys << '${k}.bias'
		wt_keys << '${k}.weight'
		wt_keys << k
	}
	mut d_bias := voidptr(unsafe { nil })
	if b_buf := gfl_find_dense(w, bias_keys) {
		d_bias = gfl_tensor_as_bf16(mut w, &b_buf, u64(out_dim), '${label}.bias', stream)!
	} else if require_bias {
		return error('gpu_flux: missing required bias for ${label} (tried: ${bias_keys.join(', ')})')
	}

	matched_loras := gfl_lookup_loras(loras, layer_keys, in_dim, out_dim)

	if exl := gfl_find_exl3(w, layer_keys) {
		gpu_weights.gpu_linear_bf16(x_bf16, exl, none, out_bf16, rows, in_dim, out_dim, mut w,
			matched_loras, stream)!
		if d_bias != unsafe { nil } {
			rc := cuda.diff_add_bias_bf16(out_bf16, d_bias, out_bf16, rows, out_dim, 1,
				f32(1.0), stream)
			if rc != 0 {
				return error('gpu_flux: bias add failed for ${label} rc=${rc}')
			}
		}
		return
	}

	w_buf := gfl_require_dense(w, wt_keys, '${label}.weight')!
	w_elems := core.checked_mul_u64(u64(out_dim), u64(in_dim))!
	w_bf16 := gfl_tensor_as_bf16_pol(mut w, &w_buf, w.allow_unscaled_fp8, w_elems,
		'${label}.weight', stream)!
	rc := cuda.diff_linear_bf16(x_bf16, w_bf16, d_bias, out_bf16, rows, in_dim, out_dim, stream)
	if rc != 0 {
		return error('gpu_flux: diff_linear_bf16 failed for ${label} rc=${rc}')
	}
	for ad in matched_loras {
		if ad.scale == 0.0 {
			continue
		}
		if ad.a_mat == unsafe { nil } || ad.b_mat == unsafe { nil } || ad.tmp_rank == unsafe { nil } {
			return error('gpu_flux: nil LoRA pointer for ${label}')
		}
		if ad.tmp_rank_bytes > 0 {
			rc_l := cuda.diff_lora_apply_bf16_checked(x_bf16, out_bf16, ad.a_mat, ad.b_mat,
				voidptr(ad.tmp_rank), ad.tmp_rank_bytes, i32(rows), i32(in_dim), i32(out_dim),
				i32(ad.rank), ad.scale, stream)
			if rc_l != 0 {
				return error('gpu_flux: diff_lora_apply_bf16_checked failed for ${label} rc=${rc_l}')
			}
		} else {
			gpu_weights.lora_apply_bf16(x_bf16, out_bf16, ad.a_mat, ad.b_mat, ad.tmp_rank, rows, in_dim,
				out_dim, ad.rank, ad.scale, stream)!
		}
	}
}

// gfl_run_mlp2 runs a 2-layer SiLU conditioning MLP (w1/b1 -> SiLU -> w2/b2) in BF16.
fn gfl_run_mlp2(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, prefixes []string, x_bf16 voidptr, out_bf16 voidptr, in_dim int, out_dim int, loras map[string][]gpu_weights.GpuLoraAdapter, label string, stream cuda.Stream) ! {
	mut l1_keys := []string{cap: prefixes.len * 2}
	mut l2_keys := []string{cap: prefixes.len * 2}
	for p in prefixes {
		l1_keys << '${p}.linear_1'
		l1_keys << '${p}.in_layer'
		l2_keys << '${p}.linear_2'
		l2_keys << '${p}.out_layer'
	}
	mut hidden_dim := out_dim
	for k in l1_keys {
		if exl := w.exl3_layers[k] {
			hidden_dim = exl.out_features
			break
		}
		if buf := gfl_find_dense(w, ['${k}.weight', k]) {
			if buf.shape.len >= 1 && buf.shape[0] > 0 {
				hidden_dim = int(buf.shape[0])
				break
			}
		}
	}
	mark := scope.save_mark()
	defer {
		scope.restore_mark(mark)
	}
	d_h, _ := gfl_arena_bf16(mut scope, 1, hidden_dim)!
	gfl_run_linear(mut w, mut scope, l1_keys, x_bf16, d_h, 1, in_dim, hidden_dim, false,
		loras, '${label}.fc1', stream)!
	rc_act := cuda.diff_act_bf16(d_h, d_h, i64(hidden_dim), 0, stream)
	if rc_act != 0 {
		return error('gpu_flux: ${label} SiLU failed rc=${rc_act}')
	}
	gfl_run_linear(mut w, mut scope, l2_keys, d_h, out_bf16, 1, hidden_dim, out_dim, false,
		loras, '${label}.fc2', stream)!
}

// gfl_layer_out_features inspects an EXL3 or dense linear layer's output dimension.
fn gfl_layer_out_features(w &gpu_weights.GpuModelWeights, layer_keys []string, fallback int) int {
	for k in layer_keys {
		if exl := w.exl3_layers[k] {
			if exl.out_features > 0 {
				return exl.out_features
			}
		}
		if buf := gfl_find_dense(w, ['${k}.weight', k]) {
			if buf.shape.len >= 1 && buf.shape[0] > 0 {
				return int(buf.shape[0])
			}
		}
	}
	return fallback
}

// gfl_flux3_mod_keys returns candidate modulation linear keys for a FLUX.3 Klein block.
fn gfl_flux3_mod_keys(w &gpu_weights.GpuModelWeights, block_pfx string) []string {
	per_block := ['${block_pfx}.norm.linear', '${block_pfx}.mod']
	for k in per_block {
		if k in w.exl3_layers || gfl_find_dense(w, ['${k}.weight', k]) != none {
			return per_block
		}
	}
	if block_pfx.starts_with('txt_mode_blocks.') {
		return ['early_stream_modulations.txt.linear', 'txt_mode_blocks.mod']
	}
	if block_pfx.starts_with('mode_blocks.image_cond.') {
		return ['early_stream_modulations.image_cond.linear', 'mode_blocks.image_cond.mod']
	}
	if block_pfx.starts_with('mode_blocks.image.') {
		return ['early_stream_modulations.image.linear', 'mode_blocks.image.mod']
	}
	return ['single_stream_modulation.linear', 'single_stream_modulations.linear', 'modulation.linear',
		'${block_pfx}.norm.linear']
}

// gfl_flux3_proj_qkv computes AdaLN modulation, Q/K/V projections (EXL3 or dense + LoRA),
// and per-head QK-RMSNorm for one FLUX.3 Klein stream block.
// Returns the modulation vector output dimension (3*h or 6*h).
fn gfl_flux3_proj_qkv(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, cfg &cpu_arch.Flux3KleinConfig, block_pfx string, x_ptr voidptr, seq_len int, vec_silu_ptr voidptr, mod_ptr voidptr, norm_ptr voidptr, q_ptr voidptr, k_ptr voidptr, v_ptr voidptr, loras map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) !int {
	h := cfg.hidden_size
	nh := cfg.num_attention_heads
	hd := cfg.attention_head_dim
	eps := cfg.eps
	row_bytes := core.checked_mul_u64(u64(h), u64(2))!

	mod_keys := gfl_flux3_mod_keys(w, block_pfx)
	mod_dim := gfl_layer_out_features(w, mod_keys, 6 * h)
	if mod_dim != 3 * h && mod_dim != 6 * h {
		return error('gpu_flux3_klein: ${block_pfx} unexpected modulation dim ${mod_dim} (expected ${3 * h} or ${6 * h})')
	}
	gfl_run_linear(mut w, mut scope, mod_keys, vec_silu_ptr, mod_ptr, 1, h, mod_dim, false,
		loras, '${block_pfx}.mod', stream)!

	shift1 := mod_ptr
	scale1 := gfl_ptr_off(mod_ptr, row_bytes)
	gpu_weights.adaln_modulate_bf16(x_ptr, shift1, scale1, norm_ptr, seq_len, h, eps, stream)!

	gfl_run_linear(mut w, mut scope, ['${block_pfx}.attn.to_q'], norm_ptr, q_ptr, seq_len, h,
		h, false, loras, '${block_pfx}.attn.to_q', stream)!
	gfl_run_linear(mut w, mut scope, ['${block_pfx}.attn.to_k'], norm_ptr, k_ptr, seq_len, h,
		h, false, loras, '${block_pfx}.attn.to_k', stream)!
	gfl_run_linear(mut w, mut scope, ['${block_pfx}.attn.to_v'], norm_ptr, v_ptr, seq_len, h,
		h, false, loras, '${block_pfx}.attn.to_v', stream)!

	qn_buf := gfl_require_dense(w, [
		'${block_pfx}.attn.norm_q.weight',
		'${block_pfx}.attn.q_norm.weight',
	], '${block_pfx}.q_norm')!
	kn_buf := gfl_require_dense(w, [
		'${block_pfx}.attn.norm_k.weight',
		'${block_pfx}.attn.k_norm.weight',
	], '${block_pfx}.k_norm')!
	mark := scope.save_mark()
	defer {
		scope.restore_mark(mark)
	}
	qn_w := gfl_tensor_as_bf16(mut w, &qn_buf, u64(hd), '${block_pfx}.q_norm', stream)!
	kn_w := gfl_tensor_as_bf16(mut w, &kn_buf, u64(hd), '${block_pfx}.k_norm', stream)!
	rc_qn := cuda.diff_rmsnorm_per_head_bf16(q_ptr, qn_w, seq_len, nh, hd, eps, stream)
	if rc_qn != 0 {
		return error('gpu_flux3_klein: ${block_pfx} q_norm failed rc=${rc_qn}')
	}
	rc_kn := cuda.diff_rmsnorm_per_head_bf16(k_ptr, kn_w, seq_len, nh, hd, eps, stream)
	if rc_kn != 0 {
		return error('gpu_flux3_klein: ${block_pfx} k_norm failed rc=${rc_kn}')
	}
	return mod_dim
}

// gfl_flux3_finish_stream completes attention output projection, gated residual,
// second AdaLN, FFN (SwiGLU when ff_in_dim == 2*inter, else GELU_tanh), and second
// gated residual for one FLUX.3 Klein block, reusing caller-owned d_gate/d_up scratch.
fn gfl_flux3_finish_stream(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, cfg &cpu_arch.Flux3KleinConfig, block_pfx string, x_ptr voidptr, attn_ptr voidptr, seq_len int, mod_ptr voidptr, mod_dim int, norm_ptr voidptr, ff_ptr voidptr, d_gate voidptr, d_up voidptr, loras map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) ! {
	h := cfg.hidden_size
	inter := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	row_bytes := core.checked_mul_u64(u64(h), u64(2))!

	gfl_run_linear(mut w, mut scope, ['${block_pfx}.attn.to_out.0'], attn_ptr, norm_ptr,
		seq_len, h, h, false, loras, '${block_pfx}.attn.to_out.0', stream)!
	gate1 := gfl_ptr_off(mod_ptr, row_bytes * 2)
	gpu_weights.gated_residual_bf16(x_ptr, norm_ptr, gate1, x_ptr, seq_len, h, stream)!

	shift2 := if mod_dim == 6 * h { gfl_ptr_off(mod_ptr, row_bytes * 3) } else { mod_ptr }
	scale2 := if mod_dim == 6 * h {
		gfl_ptr_off(mod_ptr, row_bytes * 4)
	} else {
		gfl_ptr_off(mod_ptr, row_bytes)
	}
	gate2 := if mod_dim == 6 * h {
		gfl_ptr_off(mod_ptr, row_bytes * 5)
	} else {
		gfl_ptr_off(mod_ptr, row_bytes * 2)
	}
	gpu_weights.adaln_modulate_bf16(x_ptr, shift2, scale2, norm_ptr, seq_len, h, cfg.eps, stream)!

	ff_in_dim := gfl_layer_out_features(w, ['${block_pfx}.ff.linear_in'], inter)
	gfl_run_linear(mut w, mut scope, ['${block_pfx}.ff.linear_in'], norm_ptr, ff_ptr, seq_len,
		h, ff_in_dim, false, loras, '${block_pfx}.ff.linear_in', stream)!
	if ff_in_dim == 2 * inter {
		// Real FLUX.3 Klein SwiGLU FFN: split [seq_len, 2*inter] -> (gate, up) -> silu(gate)*up.
		inter_bytes := core.checked_mul_u64(u64(inter), u64(2))!
		pitch_bytes := core.checked_mul_u64(u64(ff_in_dim), u64(2))!
		rc_g := cuda.memcpy_2d_async(d_gate, inter_bytes, ff_ptr, pitch_bytes, inter_bytes,
			u64(seq_len), cuda.cuda_memcpy_device_to_device, stream)
		rc_u := cuda.memcpy_2d_async(d_up, inter_bytes, gfl_ptr_off(ff_ptr, inter_bytes),
			pitch_bytes, inter_bytes, u64(seq_len), cuda.cuda_memcpy_device_to_device, stream)
		if rc_g != 0 || rc_u != 0 {
			return error('gpu_flux3_klein: ${block_pfx} SwiGLU split failed (${rc_g},${rc_u})')
		}
		rc_sw := cuda.diff_swiglu_bf16(d_gate, d_up, d_gate, seq_len, inter, 0, stream)
		if rc_sw != 0 {
			return error('gpu_flux3_klein: ${block_pfx} SwiGLU failed rc=${rc_sw}')
		}
		gfl_run_linear(mut w, mut scope, ['${block_pfx}.ff.linear_out'], d_gate, norm_ptr,
			seq_len, inter, h, false, loras, '${block_pfx}.ff.linear_out', stream)!
	} else {
		rc_act := cuda.diff_act_bf16(ff_ptr, ff_ptr, i64(seq_len) * i64(ff_in_dim), 1, stream)
		if rc_act != 0 {
			return error('gpu_flux3_klein: ${block_pfx} GELU_tanh failed rc=${rc_act}')
		}
		gfl_run_linear(mut w, mut scope, ['${block_pfx}.ff.linear_out'], ff_ptr, norm_ptr,
			seq_len, ff_in_dim, h, false, loras, '${block_pfx}.ff.linear_out', stream)!
	}
	gpu_weights.gated_residual_bf16(x_ptr, norm_ptr, gate2, x_ptr, seq_len, h, stream)!
}

pub fn gpu_flux3_klein_forward_into(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.Flux3KleinConfig, mut scratch FluxScratch, d_latent_bf16 voidptr, lat_h int, lat_w int, d_txt_bf16 voidptr, txt_len int, t_val f32, target_t_val f32, loras map[string][]gpu_weights.GpuLoraAdapter, d_out_target voidptr, d_nonfinite &int, stream cuda.Stream) !gpu_weights.GpuTensorBuf {
	return gpu_flux3_klein_forward_into_ex(mut w, cfg, mut scratch, d_latent_bf16, lat_h, lat_w,
		d_txt_bf16, txt_len, t_val, target_t_val, loras, false, d_out_target, d_nonfinite, stream)
}

struct GflFlux3ModeKeys {
	txt_pfx  string
	cond_pfx string
	img_pfx  string
	pag_lbl  string
}

struct GflFlux3SingleKeys {
	pfx      string
	tmod_lbl string
	cmod_lbl string
	imod_lbl string
	q_keys   []string
	k_keys   []string
	v_keys   []string
	qn_cands []string
	kn_cands []string
	qn_lbl   string
	kn_lbl   string
	pag_lbl  string
}

fn gfl_flux3_build_mode_keys(num_layers int) []GflFlux3ModeKeys {
	mut out := []GflFlux3ModeKeys{cap: num_layers}
	for li := 0; li < num_layers; li++ {
		out << GflFlux3ModeKeys{
			txt_pfx:  'txt_mode_blocks.${li}'
			cond_pfx: 'mode_blocks.image_cond.${li}'
			img_pfx:  'mode_blocks.image.${li}'
			pag_lbl:  'flux3.mode.${li}.pag_id'
		}
	}
	return out
}

fn gfl_flux3_build_single_keys(num_single_layers int) []GflFlux3SingleKeys {
	mut out := []GflFlux3SingleKeys{cap: num_single_layers}
	for si := 0; si < num_single_layers; si++ {
		s_pfx := 'single_transformer_blocks.${si}'
		out << GflFlux3SingleKeys{
			pfx:      s_pfx
			tmod_lbl: '${s_pfx}.tmod'
			cmod_lbl: '${s_pfx}.cmod'
			imod_lbl: '${s_pfx}.imod'
			q_keys:   ['${s_pfx}.attn.to_q']
			k_keys:   ['${s_pfx}.attn.to_k']
			v_keys:   ['${s_pfx}.attn.to_v']
			qn_cands: ['${s_pfx}.attn.norm_q.weight', '${s_pfx}.attn.q_norm.weight']
			kn_cands: ['${s_pfx}.attn.norm_k.weight', '${s_pfx}.attn.k_norm.weight']
			qn_lbl:   '${s_pfx}.q_norm'
			kn_lbl:   '${s_pfx}.k_norm'
			pag_lbl:  'flux3.single.${si}.pag_id'
		}
	}
	return out
}

pub fn gpu_flux3_klein_forward_into_ex(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.Flux3KleinConfig, mut scratch FluxScratch, d_latent_bf16 voidptr, lat_h int, lat_w int, d_txt_bf16 voidptr, txt_len int, t_val f32, target_t_val f32, loras map[string][]gpu_weights.GpuLoraAdapter, pag_perturb_mid bool, d_out_target voidptr, d_nonfinite &int, stream cuda.Stream) !gpu_weights.GpuTensorBuf {
	if cfg == unsafe { nil } || d_latent_bf16 == unsafe { nil } || d_txt_bf16 == unsafe { nil }
		|| d_nonfinite == unsafe { nil } {
		return error('gpu_flux3_klein_forward: required pointers must be non-nil')
	}
	if lat_h <= 0 || lat_w <= 0 || txt_len <= 0 {
		return error('gpu_flux3_klein_forward: invalid dims lat=${lat_h}x${lat_w} txt_len=${txt_len}')
	}
	if cfg.axes_dims_rope.len != 4 {
		return error('gpu_flux3_klein_forward: axes_dims_rope must have 4 entries')
	}
	if !core.is_finite_f32(t_val) || !core.is_finite_f32(target_t_val) {
		return error('gpu_flux3_klein_forward: non-finite timestep t=${t_val} target_t=${target_t_val}')
	}
	gfl_validate_loras(loras)!
	scratch.arena.reset()

	h := cfg.hidden_size
	nh := cfg.num_attention_heads
	hd := cfg.attention_head_dim
	inter := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	img_len := lat_h * lat_w
	cond_len := img_len
	total_len := txt_len + cond_len + img_len
	row_bytes := core.checked_mul_u64(u64(h), u64(2))!
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))

	// Project image, zero-initialized txt2img image_cond stream, and text tokens.
	d_img, _ := gfl_arena_bf16(mut scratch.arena, img_len, h)!
	gfl_run_linear(mut w, mut scratch.arena, ['x_embedders.image', 'x_embedder', 'img_in'],
		d_latent_bf16, d_img, img_len, cfg.in_channels, h, false, loras, 'flux3.x_embedder',
		stream)!

	d_cond_in, cond_in_bytes := gfl_arena_bf16(mut scratch.arena, cond_len, cfg.cond_in_channels)!
	rc_zero := cuda.memset_async(d_cond_in, 0, cond_in_bytes, stream)
	if rc_zero != 0 {
		return error('gpu_flux3_klein_forward: cond stream zero-init failed rc=${rc_zero}')
	}
	d_cond, _ := gfl_arena_bf16(mut scratch.arena, cond_len, h)!
	gfl_run_linear(mut w, mut scratch.arena, ['x_embedders.image_cond', 'cond_embedder', 'cond_in',
		'image_cond_in'], d_cond_in, d_cond, cond_len, cfg.cond_in_channels, h,
		false, loras, 'flux3.cond_in', stream)!

	d_txt, _ := gfl_arena_bf16(mut scratch.arena, txt_len, h)!
	gfl_run_linear(mut w, mut scratch.arena, ['context_embedder', 'txt_in'], d_txt_bf16,
		d_txt, txt_len, cfg.joint_attention_dim, h, false, loras, 'flux3.txt_in', stream)!

	// Dual timestep + target_timestep flow-map conditioning.
	d_temb, _ := gfl_arena_bf16(mut scratch.arena, 1, cfg.timestep_channels)!
	d_vec, _ := gfl_arena_bf16(mut scratch.arena, 1, h)!
	d_vec_tmp, _ := gfl_arena_bf16(mut scratch.arena, 1, h)!
	rc_ts := cuda.diff_sinusoidal_embed_bf16(t_val, d_temb, cfg.timestep_channels,
		f32(10000.0), f32(1000.0), 1, stream)
	if rc_ts != 0 {
		return error('gpu_flux3_klein_forward: sinusoidal embed(t) failed rc=${rc_ts}')
	}
	gfl_run_mlp2(mut w, mut scratch.arena, [
		'time_text_embed.timestep_embedder',
		'timestep_embedder',
		'time_in',
	], d_temb, d_vec, cfg.timestep_channels, h, loras, 'flux3.time_mlp', stream)!
	if cfg.flow_map {
		rc_tts := cuda.diff_sinusoidal_embed_bf16(target_t_val, d_temb, cfg.timestep_channels,
			f32(10000.0), f32(1000.0), 1, stream)
		if rc_tts != 0 {
			return error('gpu_flux3_klein_forward: sinusoidal embed(target_t) failed rc=${rc_tts}')
		}
		gfl_run_mlp2(mut w, mut scratch.arena, [
			'time_text_embed.target_timestep_embedder',
			'target_timestep_embedder',
			'target_time_in',
		], d_temb, d_vec_tmp, cfg.timestep_channels, h, loras, 'flux3.target_time_mlp', stream)!
		rc_va := cuda.diff_add_bias_bf16(d_vec, d_vec_tmp, d_vec, 1, h, 0, f32(1.0), stream)
		if rc_va != 0 {
			return error('gpu_flux3_klein_forward: flow-map time add failed rc=${rc_va}')
		}
	}
	rc_vs := cuda.diff_act_bf16(d_vec, d_vec, i64(h), 0, stream)
	if rc_vs != 0 {
		return error('gpu_flux3_klein_forward: vec SiLU failed rc=${rc_vs}')
	}

	// Reuse cached 4D RoPE position IDs when (txt_len, lat_h, lat_w) match.
	d_pos := scratch.get_pos4(txt_len, lat_h, lat_w, stream)!

	// Allocate reusable joint, per-stream, and SwiGLU scratch buffers once from arena.
	d_jq, _ := gfl_arena_bf16(mut scratch.arena, total_len, h)!
	d_jk, _ := gfl_arena_bf16(mut scratch.arena, total_len, h)!
	d_jv, _ := gfl_arena_bf16(mut scratch.arena, total_len, h)!
	d_ja, _ := gfl_arena_bf16(mut scratch.arena, total_len, h)!
	d_joint, _ := gfl_arena_bf16(mut scratch.arena, total_len, h)!
	d_norm, _ := gfl_arena_bf16(mut scratch.arena, total_len, h)!
	d_ff, _ := gfl_arena_bf16(mut scratch.arena, total_len, 2 * inter)!
	d_gate, _ := gfl_arena_bf16(mut scratch.arena, total_len, inter)!
	d_up, _ := gfl_arena_bf16(mut scratch.arena, total_len, inter)!
	d_tmod, _ := gfl_arena_bf16(mut scratch.arena, 1, 6 * h)!
	d_cmod, _ := gfl_arena_bf16(mut scratch.arena, 1, 6 * h)!
	d_imod, _ := gfl_arena_bf16(mut scratch.arena, 1, 6 * h)!

	txt_bytes := core.checked_mul_u64(u64(txt_len), row_bytes)!
	cond_bytes := core.checked_mul_u64(u64(cond_len), row_bytes)!
	img_bytes := core.checked_mul_u64(u64(img_len), row_bytes)!
	img_off_bytes := core.checked_add_u64(txt_bytes, cond_bytes)!
	total_bytes := core.checked_mul_u64(u64(total_len), row_bytes)!
	pag_mid_blk := (cfg.num_layers + cfg.num_single_layers) / 2

	// Mode-specific 3-stream joint attention blocks (prebuilt key tables outside hot loop).
	mode_keys := gfl_flux3_build_mode_keys(cfg.num_layers)
	for li := 0; li < cfg.num_layers; li++ {
		mk := mode_keys[li]
		tmod_dim := gfl_flux3_proj_qkv(mut w, mut scratch.arena, cfg, mk.txt_pfx,
			d_txt, txt_len, d_vec, d_tmod, d_norm, d_jq, d_jk, d_jv, loras, stream)!
		cmod_dim := gfl_flux3_proj_qkv(mut w, mut scratch.arena, cfg, mk.cond_pfx,
			d_cond, cond_len, d_vec, d_cmod, d_norm,
			gfl_ptr_off(d_jq, txt_bytes), gfl_ptr_off(d_jk, txt_bytes),
			gfl_ptr_off(d_jv, txt_bytes), loras, stream)!
		imod_dim := gfl_flux3_proj_qkv(mut w, mut scratch.arena, cfg, mk.img_pfx,
			d_img, img_len, d_vec, d_imod, d_norm,
			gfl_ptr_off(d_jq, img_off_bytes), gfl_ptr_off(d_jk, img_off_bytes),
			gfl_ptr_off(d_jv, img_off_bytes), loras, stream)!

		if pag_perturb_mid && li == pag_mid_blk {
			d2_check_rc(cuda.memcpy_async(d_ja, d_jv, total_bytes,
				cuda.cuda_memcpy_device_to_device, stream), mk.pag_lbl)!
		} else {
			gpu_weights.mrope_4d_interleaved_bf16(d_jq, unsafe { &int(d_pos) }, total_len, nh, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
				cfg.axes_dims_rope[3], cfg.rope_theta, stream)!
			gpu_weights.mrope_4d_interleaved_bf16(d_jk, unsafe { &int(d_pos) }, total_len, nh, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
				cfg.axes_dims_rope[3], cfg.rope_theta, stream)!
			rc_sdpa := cuda.diff_gqa_sdpa_bf16(d_jq, d_jk, d_jv, d_ja, total_len, total_len, nh,
				nh, hd, 0, sm_scale, stream)
			if rc_sdpa != 0 {
				return error('gpu_flux3_klein_forward: mode block ${li} SDPA failed rc=${rc_sdpa}')
			}
		}

		gfl_flux3_finish_stream(mut w, mut scratch.arena, cfg, mk.txt_pfx, d_txt,
			d_ja, txt_len, d_tmod, tmod_dim, d_norm, d_ff, d_gate, d_up, loras, stream)!
		gfl_flux3_finish_stream(mut w, mut scratch.arena, cfg, mk.cond_pfx,
			d_cond, gfl_ptr_off(d_ja, txt_bytes), cond_len,
			d_cmod, cmod_dim, d_norm, d_ff, d_gate, d_up, loras, stream)!
		gfl_flux3_finish_stream(mut w, mut scratch.arena, cfg, mk.img_pfx,
			d_img, gfl_ptr_off(d_ja, img_off_bytes), img_len, d_imod, imod_dim, d_norm, d_ff,
			d_gate, d_up, loras, stream)!
	}

	// Pack [txt, cond, img] into unified joint sequence buffer for single_transformer_blocks.
	rc_j0 := cuda.memcpy_async(d_joint, d_txt, txt_bytes, cuda.cuda_memcpy_device_to_device,
		stream)
	rc_j1 := cuda.memcpy_async(gfl_ptr_off(d_joint, txt_bytes), d_cond, cond_bytes,
		cuda.cuda_memcpy_device_to_device, stream)
	rc_j2 := cuda.memcpy_async(gfl_ptr_off(d_joint, img_off_bytes), d_img, img_bytes,
		cuda.cuda_memcpy_device_to_device, stream)
	if rc_j0 != 0 || rc_j1 != 0 || rc_j2 != 0 {
		return error('gpu_flux3_klein_forward: joint stream pack failed (${rc_j0},${rc_j1},${rc_j2})')
	}

	has_tri_single_mod := ('single_stream_modulations.txt.linear' in w.exl3_layers
		|| gfl_find_dense(&w, ['single_stream_modulations.txt.linear.weight',
			'single_stream_modulations.txt.linear']) != none)
		&& ('single_stream_modulations.image_cond.linear' in w.exl3_layers
			|| gfl_find_dense(&w, ['single_stream_modulations.image_cond.linear.weight',
				'single_stream_modulations.image_cond.linear']) != none)
		&& ('single_stream_modulations.image.linear' in w.exl3_layers
			|| gfl_find_dense(&w, ['single_stream_modulations.image.linear.weight',
				'single_stream_modulations.image.linear']) != none)
	single_keys := gfl_flux3_build_single_keys(cfg.num_single_layers)
	ssm_txt_keys := ['single_stream_modulations.txt.linear']
	ssm_cond_keys := ['single_stream_modulations.image_cond.linear']
	ssm_img_keys := ['single_stream_modulations.image.linear']
	st_dim := if has_tri_single_mod { gfl_layer_out_features(&w, ssm_txt_keys, 6 * h) } else { 0 }
	sc_dim := if has_tri_single_mod { gfl_layer_out_features(&w, ssm_cond_keys, 6 * h) } else { 0 }
	si_dim := if has_tri_single_mod { gfl_layer_out_features(&w, ssm_img_keys, 6 * h) } else { 0 }
	if has_tri_single_mod && ((st_dim != 3 * h && st_dim != 6 * h) || (sc_dim != 3 * h && sc_dim != 6 * h)
		|| (si_dim != 3 * h && si_dim != 6 * h)) {
		return error('gpu_flux3_klein_forward: invalid single_stream_modulations dims (${st_dim},${sc_dim},${si_dim}) expected 3*h=${3 * h} or 6*h=${6 * h}')
	}
	for si := 0; si < cfg.num_single_layers; si++ {
		sk := single_keys[si]
		if has_tri_single_mod {
			gfl_run_linear(mut w, mut scratch.arena, ssm_txt_keys,
				d_vec, d_tmod, 1, h, st_dim, false, loras, sk.tmod_lbl, stream)!
			gfl_run_linear(mut w, mut scratch.arena, ssm_cond_keys,
				d_vec, d_cmod, 1, h, sc_dim, false, loras, sk.cmod_lbl, stream)!
			gfl_run_linear(mut w, mut scratch.arena, ssm_img_keys,
				d_vec, d_imod, 1, h, si_dim, false, loras, sk.imod_lbl, stream)!
			gpu_weights.adaln_modulate_bf16(d_joint, d_tmod, gfl_ptr_off(d_tmod, row_bytes), d_norm,
				txt_len, h, cfg.eps, stream)!
			gpu_weights.adaln_modulate_bf16(gfl_ptr_off(d_joint, txt_bytes), d_cmod,
				gfl_ptr_off(d_cmod, row_bytes), gfl_ptr_off(d_norm, txt_bytes), cond_len, h,
				cfg.eps, stream)!
			gpu_weights.adaln_modulate_bf16(gfl_ptr_off(d_joint, img_off_bytes), d_imod,
				gfl_ptr_off(d_imod, row_bytes), gfl_ptr_off(d_norm, img_off_bytes), img_len, h,
				cfg.eps, stream)!
			gfl_run_linear(mut w, mut scratch.arena, sk.q_keys, d_norm, d_jq,
				total_len, h, h, false, loras, sk.q_keys[0], stream)!
			gfl_run_linear(mut w, mut scratch.arena, sk.k_keys, d_norm, d_jk,
				total_len, h, h, false, loras, sk.k_keys[0], stream)!
			gfl_run_linear(mut w, mut scratch.arena, sk.v_keys, d_norm, d_jv,
				total_len, h, h, false, loras, sk.v_keys[0], stream)!
			qn_buf := gfl_require_dense(&w, sk.qn_cands, sk.qn_lbl)!
			kn_buf := gfl_require_dense(&w, sk.kn_cands, sk.kn_lbl)!
			qn_ptr := gfl_tensor_as_bf16_pol(mut w, &qn_buf, w.allow_unscaled_fp8, u64(hd),
				sk.qn_lbl, stream)!
			kn_ptr := gfl_tensor_as_bf16_pol(mut w, &kn_buf, w.allow_unscaled_fp8, u64(hd),
				sk.kn_lbl, stream)!
			d2_check_rc(cuda.diff_rmsnorm_per_head_bf16(d_jq, qn_ptr, total_len, nh, hd,
				cfg.eps, stream), sk.qn_lbl)!
			d2_check_rc(cuda.diff_rmsnorm_per_head_bf16(d_jk, kn_ptr, total_len, nh, hd,
				cfg.eps, stream), sk.kn_lbl)!
			if pag_perturb_mid && (cfg.num_layers + si) == pag_mid_blk {
				d2_check_rc(cuda.memcpy_async(d_ja, d_jv, total_bytes,
					cuda.cuda_memcpy_device_to_device, stream), sk.pag_lbl)!
			} else {
				gpu_weights.mrope_4d_interleaved_bf16(d_jq, unsafe { &int(d_pos) }, total_len, nh, hd,
					cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
					cfg.axes_dims_rope[3], cfg.rope_theta, stream)!
				gpu_weights.mrope_4d_interleaved_bf16(d_jk, unsafe { &int(d_pos) }, total_len, nh, hd,
					cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
					cfg.axes_dims_rope[3], cfg.rope_theta, stream)!
				rc_sdpa := cuda.diff_gqa_sdpa_bf16(d_jq, d_jk, d_jv, d_ja, total_len, total_len,
					nh, nh, hd, 0, sm_scale, stream)
				if rc_sdpa != 0 {
					return error('gpu_flux3_klein_forward: single block ${si} SDPA failed rc=${rc_sdpa}')
				}
			}
			gfl_flux3_finish_stream(mut w, mut scratch.arena, cfg, sk.pfx, d_joint, d_ja,
				txt_len, d_tmod, st_dim, d_norm, d_ff, d_gate, d_up, loras, stream)!
			gfl_flux3_finish_stream(mut w, mut scratch.arena, cfg, sk.pfx,
				gfl_ptr_off(d_joint, txt_bytes), gfl_ptr_off(d_ja, txt_bytes), cond_len,
				d_cmod, sc_dim, gfl_ptr_off(d_norm, txt_bytes), d_ff, d_gate, d_up, loras, stream)!
			gfl_flux3_finish_stream(mut w, mut scratch.arena, cfg, sk.pfx,
				gfl_ptr_off(d_joint, img_off_bytes), gfl_ptr_off(d_ja, img_off_bytes), img_len,
				d_imod, si_dim, gfl_ptr_off(d_norm, img_off_bytes), d_ff, d_gate, d_up, loras, stream)!
		} else {
			smod_dim := gfl_flux3_proj_qkv(mut w, mut scratch.arena, cfg, sk.pfx, d_joint,
				total_len, d_vec, d_tmod, d_norm, d_jq, d_jk, d_jv, loras, stream)!
			if pag_perturb_mid && (cfg.num_layers + si) == pag_mid_blk {
				d2_check_rc(cuda.memcpy_async(d_ja, d_jv, total_bytes,
					cuda.cuda_memcpy_device_to_device, stream), sk.pag_lbl)!
			} else {
				gpu_weights.mrope_4d_interleaved_bf16(d_jq, unsafe { &int(d_pos) }, total_len, nh, hd,
					cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
					cfg.axes_dims_rope[3], cfg.rope_theta, stream)!
				gpu_weights.mrope_4d_interleaved_bf16(d_jk, unsafe { &int(d_pos) }, total_len, nh, hd,
					cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
					cfg.axes_dims_rope[3], cfg.rope_theta, stream)!
				rc_sdpa := cuda.diff_gqa_sdpa_bf16(d_jq, d_jk, d_jv, d_ja, total_len, total_len, nh,
					nh, hd, 0, sm_scale, stream)
				if rc_sdpa != 0 {
					return error('gpu_flux3_klein_forward: single block ${si} SDPA failed rc=${rc_sdpa}')
				}
			}
			gfl_flux3_finish_stream(mut w, mut scratch.arena, cfg, sk.pfx, d_joint, d_ja,
				total_len, d_tmod, smod_dim, d_norm, d_ff, d_gate, d_up, loras, stream)!
		}
	}

	// Final AdaLN + proj_out on the image slice.
	d_fmod, _ := gfl_arena_bf16(mut scratch.arena, 1, 2 * h)!
	gfl_run_linear(mut w, mut scratch.arena, [
		'norm_out.linear',
		'final_layer.adaLN_modulation.1',
	], d_vec, d_fmod, 1, h, 2 * h, false, loras, 'flux3.final_mod', stream)!
	final_img_in := gfl_ptr_off(d_joint, img_off_bytes)
	gpu_weights.adaln_modulate_bf16(final_img_in, d_fmod, gfl_ptr_off(d_fmod, row_bytes), d_norm,
		img_len, h, cfg.eps, stream)!

	out_elems := core.checked_mul_u64(u64(img_len), u64(cfg.in_channels))!
	out_bytes := core.checked_mul_u64(out_elems, u64(2))!
	use_caller_out := d_out_target != unsafe { nil }
	d_out := if use_caller_out { d_out_target } else { cuda.malloc_device(out_bytes)! }
	mut own_out := !use_caller_out
	defer {
		if own_out && d_out != unsafe { nil } {
			cuda.free_device(d_out)
		}
	}
	gfl_run_linear(mut w, mut scratch.arena, ['proj_out', 'final_layer.linear'], d_norm,
		d_out, img_len, h, cfg.in_channels, false, loras, 'flux3.proj_out', stream)!
	gpu_weights.check_finite_bf16_accum(d_out, i64(img_len) * i64(cfg.in_channels), d_nonfinite, stream)!

	out_buf := gpu_weights.GpuTensorBuf{
		name:    'flux3_klein_velocity'
		dev_ptr: d_out
		bytes:   out_bytes
		dtype:   'BF16'
		shape:   [i64(img_len), i64(cfg.in_channels)]
	}
	own_out = false
	return out_buf
}

// gfl_split_qkv_d2d splits interleaved [seq_len, 3*h] BF16 QKV into contiguous Q, K, V.
fn gfl_split_qkv_d2d(qkv_ptr voidptr, q_ptr voidptr, k_ptr voidptr, v_ptr voidptr, seq_len int, h int, stream cuda.Stream, label string) ! {
	row_bytes := core.checked_mul_u64(u64(h), u64(2))!
	src_pitch := core.checked_mul_u64(row_bytes, u64(3))!
	rc_q := cuda.memcpy_2d_async(q_ptr, row_bytes, qkv_ptr, src_pitch, row_bytes,
		u64(seq_len), cuda.cuda_memcpy_device_to_device, stream)
	rc_k := cuda.memcpy_2d_async(k_ptr, row_bytes, gfl_ptr_off(qkv_ptr, row_bytes), src_pitch,
		row_bytes, u64(seq_len), cuda.cuda_memcpy_device_to_device, stream)
	rc_v := cuda.memcpy_2d_async(v_ptr, row_bytes, gfl_ptr_off(qkv_ptr, row_bytes * 2),
		src_pitch, row_bytes, u64(seq_len), cuda.cuda_memcpy_device_to_device, stream)
	if rc_q != 0 || rc_k != 0 || rc_v != 0 {
		return error('${label}: QKV split failed (${rc_q},${rc_k},${rc_v})')
	}
}

// GpuFluxTextKvCache caches the step-invariant Flux prompt projection (txt_in output)
// across denoising steps and block-0 post-QK-RMSNorm text K/V projections for identical
// (text, timestep, guidance, pooled, LoRA) states. Caller owns lifetime; call free_gpu(stream).
@[heap]
pub struct GpuFluxTextKvCache {
pub mut:
	valid          bool
	gen_id         u64
	stream         cuda.Stream
	weights_ptr    voidptr
	weights_epoch  u64
	arch           core.DiffusionArch
	hidden_size    int
	context_in_dim int
	num_heads      int
	head_dim       int
	norm_eps       f32
	lora_epoch     u64
	txt_ptr        voidptr
	txt_len        int
	txt_hash       u64
	d_txt_proj     voidptr
	// Block-0 text Q/K/V cache (post-QK-RMSNorm, pre-RoPE K and raw V).
	kv0_valid     bool
	kv0_t_bits    u32
	kv0_g_bits    u32
	kv0_guid_emb  bool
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
pub fn (mut c GpuFluxTextKvCache) free_gpu(stream cuda.Stream) {
	if stream != unsafe { nil } {
		core.sync_stream_log(stream, 'GpuFluxTextKvCache.free_gpu')
	} else if c.stream != unsafe { nil } {
		core.sync_stream_log(c.stream, 'GpuFluxTextKvCache.free_gpu')
	}
	c.arena.free_all()
	c.valid = false
	c.gen_id = 0
	c.stream = unsafe { nil }
	c.weights_ptr = unsafe { nil }
	c.weights_epoch = 0
	c.arch = .flux1
	c.hidden_size = 0
	c.context_in_dim = 0
	c.num_heads = 0
	c.head_dim = 0
	c.norm_eps = 0.0
	c.lora_epoch = 0
	c.txt_ptr = unsafe { nil }
	c.txt_len = 0
	c.txt_hash = 0
	c.d_txt_proj = unsafe { nil }
	c.kv0_valid = false
	c.kv0_t_bits = 0
	c.kv0_g_bits = 0
	c.kv0_guid_emb = false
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

pub fn gfl_flux_kv_lora_epoch(loras_by_key map[string][]gpu_weights.GpuLoraAdapter) u64 {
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

fn gfl_flux_kv_proj_matches(c &GpuFluxTextKvCache, w_ptr voidptr, w_epoch u64, cfg &cpu_arch.FluxConfig, lora_epoch u64, d_txt_bf16 voidptr, txt_len int, txt_hash u64) bool {
	return c.valid && c.d_txt_proj != unsafe { nil } && c.weights_ptr == w_ptr
		&& c.weights_epoch == w_epoch && c.arch == cfg.arch && c.hidden_size == cfg.hidden_size
		&& c.context_in_dim == cfg.context_in_dim && c.num_heads == cfg.num_heads
		&& c.head_dim == cfg.head_dim && c.norm_eps == cfg.norm_eps
		&& c.lora_epoch == lora_epoch && c.txt_ptr == d_txt_bf16 && c.txt_len == txt_len
		&& c.txt_hash == txt_hash
}

fn gfl_flux_kv_ensure_proj(mut c GpuFluxTextKvCache, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, cfg &cpu_arch.FluxConfig, d_txt_bf16 voidptr, txt_len int, txt_hash u64, w_epoch u64, lora_epoch u64, loras map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) !voidptr {
	w_ptr := voidptr(&w)
	if gfl_flux_kv_proj_matches(&c, w_ptr, w_epoch, cfg, lora_epoch, d_txt_bf16, txt_len,
		txt_hash) {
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
	gfl_run_linear(mut w, mut scope, ['txt_in', 'context_embedder'], d_txt_bf16, d_proj, txt_len,
		cfg.context_in_dim, h, true, loras, 'flux.txt_in', stream) or {
		c.free_gpu(stream)
		return err
	}
	c.valid = true
	c.gen_id = gpu_weights.qwen_dit_next_cache_gen(d_txt_bf16, txt_hash, txt_len, lora_epoch)
	c.stream = stream
	c.weights_ptr = w_ptr
	c.weights_epoch = w_epoch
	c.arch = cfg.arch
	c.hidden_size = h
	c.context_in_dim = cfg.context_in_dim
	c.num_heads = cfg.num_heads
	c.head_dim = cfg.head_dim
	c.norm_eps = cfg.norm_eps
	c.lora_epoch = lora_epoch
	c.txt_ptr = d_txt_bf16
	c.txt_len = txt_len
	c.txt_hash = txt_hash
	c.d_txt_proj = d_proj
	c.d_tq0 = d_tq0
	c.d_tk0 = d_tk0
	c.d_tv0 = d_tv0
	c.proj_misses++
	return d_proj
}

// gfl_flux_run_double_block executes one dual-stream joint attention Flux.1/Flux.2 block
// for bsz in {1, 2}. When bsz==2, all projections and QK-norms execute in single batched
// launches; AdaLN, gated residuals, and SDPA iterate over the batch axis using each item's
// conditioning vector. When pag_perturb is true, joint SDPA is replaced by identity (attn_out = V).
fn gfl_flux_run_double_block_b(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, cfg &cpu_arch.FluxConfig, bi int, bsz int, pag_perturb bool, d_img voidptr, d_txt voidptr, img_len int, txt_len int, d_vec_silu voidptr, d_pos voidptr, d_imod voidptr, d_tmod voidptr, d_norm voidptr, d_qkv_buf voidptr, d_jq voidptr, d_jk voidptr, d_jv voidptr, d_ja voidptr, d_mlp voidptr, loras map[string][]gpu_weights.GpuLoraAdapter, kv0_b0 &GpuFluxTextKvCache, kv0_b1 &GpuFluxTextKvCache, kv0_hit_b0 bool, kv0_hit_b1 bool, kv0_update bool, t_bits u32, g_bits u32, pool_ptr_b0 voidptr, pool_hash_b0 u64, pool_ptr_b1 voidptr, pool_hash_b1 u64, stream cuda.Stream) ! {
	if bsz == 2 && kv0_b0 != unsafe { nil } && voidptr(kv0_b0) == voidptr(kv0_b1)
		&& (pool_ptr_b0 != pool_ptr_b1 || pool_hash_b0 != pool_hash_b1) {
		return error('gfl_flux_run_double_block_b: bsz=2 cannot alias kv0_b0 and kv0_b1 when pooled inputs differ')
	}
	h := cfg.hidden_size
	nh := cfg.num_heads
	hd := cfg.head_dim
	mlp_h := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	total := txt_len + img_len
	row_bytes := core.checked_mul_u64(u64(h), u64(2))!
	txt_bytes := core.checked_mul_u64(u64(txt_len), row_bytes)!
	img_bytes := core.checked_mul_u64(u64(img_len), row_bytes)!
	total_bytes := core.checked_mul_u64(u64(total), row_bytes)!
	mod6_bytes := core.checked_mul_u64(row_bytes, u64(6))!
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))
	pfx := 'double_blocks.${bi}'
	hf_pfx := 'transformer_blocks.${bi}'

	// Modulation vectors (batched [bsz, h] -> [bsz, 6*h]).
	gfl_run_linear(mut w, mut scope, ['${pfx}.img_mod.lin', '${hf_pfx}.norm1.linear'],
		d_vec_silu, d_imod, bsz, h, 6 * h, true, loras, '${pfx}.img_mod', stream)!
	gfl_run_linear(mut w, mut scope, ['${pfx}.txt_mod.lin', '${hf_pfx}.norm1_context.linear'],
		d_vec_silu, d_tmod, bsz, h, 6 * h, true, loras, '${pfx}.txt_mod', stream)!

	// QK-RMSNorm scale tensors (loaded once for all batch items).
	tqn_buf := gfl_require_dense(w, ['${pfx}.txt_attn.norm.query_norm.scale',
		'${pfx}.txt_attn.norm.query_norm.weight', '${hf_pfx}.attn.norm_added_q.weight'],
		'${pfx}.txt_q_norm')!
	tkn_buf := gfl_require_dense(w, ['${pfx}.txt_attn.norm.key_norm.scale',
		'${pfx}.txt_attn.norm.key_norm.weight', '${hf_pfx}.attn.norm_added_k.weight'],
		'${pfx}.txt_k_norm')!
	iqn_buf := gfl_require_dense(w, ['${pfx}.img_attn.norm.query_norm.scale',
		'${pfx}.img_attn.norm.query_norm.weight', '${hf_pfx}.attn.norm_q.weight'],
		'${pfx}.img_q_norm')!
	ikn_buf := gfl_require_dense(w, ['${pfx}.img_attn.norm.key_norm.scale',
		'${pfx}.img_attn.norm.key_norm.weight', '${hf_pfx}.attn.norm_k.weight'],
		'${pfx}.img_k_norm')!
	mark := scope.save_mark()
	defer {
		scope.restore_mark(mark)
	}
	tqn := gfl_tensor_as_bf16(mut w, &tqn_buf, u64(hd), '${pfx}.txt_q_norm', stream)!
	tkn := gfl_tensor_as_bf16(mut w, &tkn_buf, u64(hd), '${pfx}.txt_k_norm', stream)!
	iqn := gfl_tensor_as_bf16(mut w, &iqn_buf, u64(hd), '${pfx}.img_q_norm', stream)!
	ikn := gfl_tensor_as_bf16(mut w, &ikn_buf, u64(hd), '${pfx}.img_k_norm', stream)!

	// Text QKV -> joint[b][0..txt_len] (reuse block-0 cache on exact hit).
	all_kv0_hit := if bsz == 1 { kv0_hit_b0 } else { kv0_hit_b0 && kv0_hit_b1 }
	if !all_kv0_hit {
		for b := 0; b < bsz; b++ {
			tm_b := gfl_ptr_off(d_tmod, u64(b) * mod6_bytes)
			gpu_weights.adaln_modulate_bf16(gfl_ptr_off(d_txt, u64(b) * txt_bytes), tm_b,
				gfl_ptr_off(tm_b, row_bytes), gfl_ptr_off(d_norm, u64(b) * txt_bytes), txt_len,
				h, cfg.norm_eps, stream)!
		}
		gfl_run_linear(mut w, mut scope, ['${pfx}.txt_attn.qkv'], d_norm, d_qkv_buf, bsz * txt_len,
			h, 3 * h, true, loras, '${pfx}.txt_attn.qkv', stream)!
		qkv_txt_bytes := core.checked_mul_u64(txt_bytes, u64(3))!
		lbl_txt_qkv := '${pfx}.txt_qkv'
		lbl_kv0_sq := '${pfx}.kv0_save_q'
		lbl_kv0_sk := '${pfx}.kv0_save_k'
		lbl_kv0_sv := '${pfx}.kv0_save_v'
		for b := 0; b < bsz; b++ {
			jq_b := gfl_ptr_off(d_jq, u64(b) * total_bytes)
			jk_b := gfl_ptr_off(d_jk, u64(b) * total_bytes)
			jv_b := gfl_ptr_off(d_jv, u64(b) * total_bytes)
			gfl_split_qkv_d2d(gfl_ptr_off(d_qkv_buf, u64(b) * qkv_txt_bytes), jq_b, jk_b, jv_b,
				txt_len, h, stream, lbl_txt_qkv)!
			if cuda.diff_rmsnorm_per_head_bf16(jq_b, tqn, txt_len, nh, hd, cfg.norm_eps, stream) != 0
				|| cuda.diff_rmsnorm_per_head_bf16(jk_b, tkn, txt_len, nh, hd, cfg.norm_eps, stream) != 0 {
				return error('gpu_flux_forward: ${pfx} txt QK-RMSNorm failed')
			}
			if bi == 0 && kv0_update {
				if b == 1 && kv0_b0 != unsafe { nil } && voidptr(kv0_b0) == voidptr(kv0_b1) {
					continue
				}
				mut c := if b == 0 {
					unsafe { &GpuFluxTextKvCache(kv0_b0) }
				} else {
					unsafe { &GpuFluxTextKvCache(kv0_b1) }
				}
				if c != unsafe { nil } && c.valid && c.d_tq0 != unsafe { nil } {
					d2_check_rc(cuda.memcpy_async(c.d_tq0, jq_b, txt_bytes,
						cuda.cuda_memcpy_device_to_device, stream), lbl_kv0_sq)!
					d2_check_rc(cuda.memcpy_async(c.d_tk0, jk_b, txt_bytes,
						cuda.cuda_memcpy_device_to_device, stream), lbl_kv0_sk)!
					d2_check_rc(cuda.memcpy_async(c.d_tv0, jv_b, txt_bytes,
						cuda.cuda_memcpy_device_to_device, stream), lbl_kv0_sv)!
					c.kv0_valid = true
					c.kv0_t_bits = t_bits
					c.kv0_g_bits = g_bits
					c.kv0_guid_emb = cfg.guidance_embeds
					c.kv0_pool_ptr = if b == 0 { pool_ptr_b0 } else { pool_ptr_b1 }
					c.kv0_pool_hash = if b == 0 { pool_hash_b0 } else { pool_hash_b1 }
					c.kv0_misses++
				}
			}
		}
	} else {
		lbl_kv0_lq := '${pfx}.kv0_load_q'
		lbl_kv0_lk := '${pfx}.kv0_load_k'
		lbl_kv0_lv := '${pfx}.kv0_load_v'
		for b := 0; b < bsz; b++ {
			mut c := if b == 0 {
				unsafe { &GpuFluxTextKvCache(kv0_b0) }
			} else {
				unsafe { &GpuFluxTextKvCache(kv0_b1) }
			}
			jq_b := gfl_ptr_off(d_jq, u64(b) * total_bytes)
			jk_b := gfl_ptr_off(d_jk, u64(b) * total_bytes)
			jv_b := gfl_ptr_off(d_jv, u64(b) * total_bytes)
			d2_check_rc(cuda.memcpy_async(jq_b, c.d_tq0, txt_bytes,
				cuda.cuda_memcpy_device_to_device, stream), lbl_kv0_lq)!
			d2_check_rc(cuda.memcpy_async(jk_b, c.d_tk0, txt_bytes,
				cuda.cuda_memcpy_device_to_device, stream), lbl_kv0_lk)!
			d2_check_rc(cuda.memcpy_async(jv_b, c.d_tv0, txt_bytes,
				cuda.cuda_memcpy_device_to_device, stream), lbl_kv0_lv)!
			c.kv0_hits++
		}
	}

	// Image QKV -> joint[b][txt_len..total] (batched [bsz*img_len, h] -> [bsz*img_len, 3*h]).
	for b := 0; b < bsz; b++ {
		im_b := gfl_ptr_off(d_imod, u64(b) * mod6_bytes)
		gpu_weights.adaln_modulate_bf16(gfl_ptr_off(d_img, u64(b) * img_bytes), im_b,
			gfl_ptr_off(im_b, row_bytes), gfl_ptr_off(d_norm, u64(b) * img_bytes), img_len, h,
			cfg.norm_eps, stream)!
	}
	gfl_run_linear(mut w, mut scope, ['${pfx}.img_attn.qkv'], d_norm, d_qkv_buf, bsz * img_len, h,
		3 * h, true, loras, '${pfx}.img_attn.qkv', stream)!
	qkv_img_bytes := core.checked_mul_u64(img_bytes, u64(3))!
	lbl_img_qkv := '${pfx}.img_qkv'
	for b := 0; b < bsz; b++ {
		iq_b := gfl_ptr_off(d_jq, u64(b) * total_bytes + txt_bytes)
		ik_b := gfl_ptr_off(d_jk, u64(b) * total_bytes + txt_bytes)
		iv_b := gfl_ptr_off(d_jv, u64(b) * total_bytes + txt_bytes)
		gfl_split_qkv_d2d(gfl_ptr_off(d_qkv_buf, u64(b) * qkv_img_bytes), iq_b, ik_b, iv_b,
			img_len, h, stream, lbl_img_qkv)!
		if cuda.diff_rmsnorm_per_head_bf16(iq_b, iqn, img_len, nh, hd, cfg.norm_eps, stream) != 0
			|| cuda.diff_rmsnorm_per_head_bf16(ik_b, ikn, img_len, nh, hd, cfg.norm_eps, stream) != 0 {
			return error('gpu_flux_forward: ${pfx} img QK-RMSNorm failed')
		}
	}

	// 3D interleaved RoPE + bidirectional joint SDPA (or identity perturbation when PAG active).
	lbl_pag_id := '${pfx}.pag_id'
	for b := 0; b < bsz; b++ {
		jq_b := gfl_ptr_off(d_jq, u64(b) * total_bytes)
		jk_b := gfl_ptr_off(d_jk, u64(b) * total_bytes)
		jv_b := gfl_ptr_off(d_jv, u64(b) * total_bytes)
		ja_b := gfl_ptr_off(d_ja, u64(b) * total_bytes)
		if pag_perturb {
			d2_check_rc(cuda.memcpy_async(ja_b, jv_b, total_bytes,
				cuda.cuda_memcpy_device_to_device, stream), lbl_pag_id)!
		} else {
			gpu_weights.mrope_3d_interleaved_bf16(jq_b, unsafe { &int(d_pos) }, total, nh, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
				cfg.rope_theta, stream)!
			gpu_weights.mrope_3d_interleaved_bf16(jk_b, unsafe { &int(d_pos) }, total, nh, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
				cfg.rope_theta, stream)!
			rc_sdpa := cuda.diff_gqa_sdpa_bf16(jq_b, jk_b, jv_b, ja_b, total, total, nh, nh, hd,
				0, sm_scale, stream)
			if rc_sdpa != 0 {
				return error('gpu_flux_forward: ${pfx} SDPA failed rc=${rc_sdpa}')
			}
		}
	}

	// Attention projections + gated residuals (batched GEMMs for bsz=2).
	if bsz == 1 {
		gfl_run_linear(mut w, mut scope, ['${pfx}.txt_attn.proj', '${hf_pfx}.attn.to_add_out'],
			d_ja, d_norm, txt_len, h, h, true, loras, '${pfx}.txt_attn.proj', stream)!
		gpu_weights.gated_residual_bf16(d_txt, d_norm, gfl_ptr_off(d_tmod, row_bytes * 2), d_txt, txt_len,
			h, stream)!
		gfl_run_linear(mut w, mut scope, ['${pfx}.img_attn.proj', '${hf_pfx}.attn.to_out.0'],
			gfl_ptr_off(d_ja, txt_bytes), d_norm, img_len, h, h, true, loras,
			'${pfx}.img_attn.proj', stream)!
		gpu_weights.gated_residual_bf16(d_img, d_norm, gfl_ptr_off(d_imod, row_bytes * 2), d_img, img_len,
			h, stream)!
	} else {
		lbl_gather_ta := '${pfx}.gather_ta'
		lbl_gather_ia := '${pfx}.gather_ia'
		for b := 0; b < bsz; b++ {
			d2_check_rc(cuda.memcpy_async(gfl_ptr_off(d_jq, u64(b) * txt_bytes),
				gfl_ptr_off(d_ja, u64(b) * total_bytes), txt_bytes,
				cuda.cuda_memcpy_device_to_device, stream), lbl_gather_ta)!
		}
		gfl_run_linear(mut w, mut scope, ['${pfx}.txt_attn.proj', '${hf_pfx}.attn.to_add_out'],
			d_jq, d_norm, bsz * txt_len, h, h, true, loras, '${pfx}.txt_attn.proj', stream)!
		for b := 0; b < bsz; b++ {
			gpu_weights.gated_residual_bf16(gfl_ptr_off(d_txt, u64(b) * txt_bytes),
				gfl_ptr_off(d_norm, u64(b) * txt_bytes),
				gfl_ptr_off(d_tmod, u64(b) * mod6_bytes + row_bytes * 2),
				gfl_ptr_off(d_txt, u64(b) * txt_bytes), txt_len, h, stream)!
		}
		for b := 0; b < bsz; b++ {
			d2_check_rc(cuda.memcpy_async(gfl_ptr_off(d_jq, u64(b) * img_bytes),
				gfl_ptr_off(d_ja, u64(b) * total_bytes + txt_bytes), img_bytes,
				cuda.cuda_memcpy_device_to_device, stream), lbl_gather_ia)!
		}
		gfl_run_linear(mut w, mut scope, ['${pfx}.img_attn.proj', '${hf_pfx}.attn.to_out.0'],
			d_jq, d_norm, bsz * img_len, h, h, true, loras, '${pfx}.img_attn.proj', stream)!
		for b := 0; b < bsz; b++ {
			gpu_weights.gated_residual_bf16(gfl_ptr_off(d_img, u64(b) * img_bytes),
				gfl_ptr_off(d_norm, u64(b) * img_bytes),
				gfl_ptr_off(d_imod, u64(b) * mod6_bytes + row_bytes * 2),
				gfl_ptr_off(d_img, u64(b) * img_bytes), img_len, h, stream)!
		}
	}

	// Image MLP (batched GEMMs & activation).
	for b := 0; b < bsz; b++ {
		im_b := gfl_ptr_off(d_imod, u64(b) * mod6_bytes)
		gpu_weights.adaln_modulate_bf16(gfl_ptr_off(d_img, u64(b) * img_bytes), gfl_ptr_off(im_b, row_bytes * 3),
			gfl_ptr_off(im_b, row_bytes * 4), gfl_ptr_off(d_norm, u64(b) * img_bytes), img_len, h,
			cfg.norm_eps, stream)!
	}
	gfl_run_linear(mut w, mut scope, ['${pfx}.img_mlp.0', '${hf_pfx}.ff.net.0.proj'], d_norm,
		d_mlp, bsz * img_len, h, mlp_h, true, loras, '${pfx}.img_mlp.0', stream)!
	if cuda.diff_act_bf16(d_mlp, d_mlp, i64(bsz * img_len) * i64(mlp_h), 1, stream) != 0 {
		return error('gpu_flux_forward: ${pfx} img_mlp GELU_tanh failed')
	}
	gfl_run_linear(mut w, mut scope, ['${pfx}.img_mlp.2', '${hf_pfx}.ff.net.2'], d_mlp, d_norm,
		bsz * img_len, mlp_h, h, true, loras, '${pfx}.img_mlp.2', stream)!
	for b := 0; b < bsz; b++ {
		gpu_weights.gated_residual_bf16(gfl_ptr_off(d_img, u64(b) * img_bytes),
			gfl_ptr_off(d_norm, u64(b) * img_bytes),
			gfl_ptr_off(d_imod, u64(b) * mod6_bytes + row_bytes * 5),
			gfl_ptr_off(d_img, u64(b) * img_bytes), img_len, h, stream)!
	}

	// Text MLP (batched GEMMs & activation).
	for b := 0; b < bsz; b++ {
		tm_b := gfl_ptr_off(d_tmod, u64(b) * mod6_bytes)
		gpu_weights.adaln_modulate_bf16(gfl_ptr_off(d_txt, u64(b) * txt_bytes), gfl_ptr_off(tm_b, row_bytes * 3),
			gfl_ptr_off(tm_b, row_bytes * 4), gfl_ptr_off(d_norm, u64(b) * txt_bytes), txt_len, h,
			cfg.norm_eps, stream)!
	}
	gfl_run_linear(mut w, mut scope, ['${pfx}.txt_mlp.0', '${hf_pfx}.ff_context.net.0.proj'],
		d_norm, d_mlp, bsz * txt_len, h, mlp_h, true, loras, '${pfx}.txt_mlp.0', stream)!
	if cuda.diff_act_bf16(d_mlp, d_mlp, i64(bsz * txt_len) * i64(mlp_h), 1, stream) != 0 {
		return error('gpu_flux_forward: ${pfx} txt_mlp GELU_tanh failed')
	}
	gfl_run_linear(mut w, mut scope, ['${pfx}.txt_mlp.2', '${hf_pfx}.ff_context.net.2'], d_mlp,
		d_norm, bsz * txt_len, mlp_h, h, true, loras, '${pfx}.txt_mlp.2', stream)!
	for b := 0; b < bsz; b++ {
		gpu_weights.gated_residual_bf16(gfl_ptr_off(d_txt, u64(b) * txt_bytes),
			gfl_ptr_off(d_norm, u64(b) * txt_bytes),
			gfl_ptr_off(d_tmod, u64(b) * mod6_bytes + row_bytes * 5),
			gfl_ptr_off(d_txt, u64(b) * txt_bytes), txt_len, h, stream)!
	}
}

// gfl_flux_run_single_block_b executes one parallel attention+MLP Flux.1/Flux.2 single block
// for bsz in {1, 2}. When pag_perturb is true, SDPA is replaced by identity (attn_out = V).
fn gfl_flux_run_single_block_b(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, cfg &cpu_arch.FluxConfig, si int, bsz int, pag_perturb bool, has_shared_mod bool, d_joint voidptr, total_len int, d_vec_silu voidptr, d_pos voidptr, d_smod voidptr, d_norm voidptr, d_lin1 voidptr, d_jq voidptr, d_jk voidptr, d_jv voidptr, d_ja voidptr, d_cat voidptr, loras map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) !bool {
	h := cfg.hidden_size
	nh := cfg.num_heads
	hd := cfg.head_dim
	mlp_h := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	rows := bsz * total_len
	row_bytes := core.checked_mul_u64(u64(h), u64(2))!
	total_bytes := core.checked_mul_u64(u64(total_len), row_bytes)!
	mod3_bytes := core.checked_mul_u64(row_bytes, u64(3))!
	mlp_row_bytes := core.checked_mul_u64(u64(mlp_h), u64(2))!
	lin1_pitch := core.checked_add_u64(row_bytes * 3, mlp_row_bytes)!
	cat_pitch := core.checked_add_u64(row_bytes, mlp_row_bytes)!
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))
	pfx := 'single_blocks.${si}'
	hf_pfx := 'single_transformer_blocks.${si}'

	mut mod_ready := has_shared_mod
	if !cfg.shared_modulation || !mod_ready {
		gfl_run_linear(mut w, mut scope, ['${pfx}.modulation.lin', '${hf_pfx}.norm.linear'],
			d_vec_silu, d_smod, bsz, h, 3 * h, true, loras, '${pfx}.modulation',
			stream)!
		mod_ready = true
	}

	for b := 0; b < bsz; b++ {
		sm_b := gfl_ptr_off(d_smod, u64(b) * mod3_bytes)
		gpu_weights.adaln_modulate_bf16(gfl_ptr_off(d_joint, u64(b) * total_bytes), sm_b,
			gfl_ptr_off(sm_b, row_bytes), gfl_ptr_off(d_norm, u64(b) * total_bytes), total_len,
			h, cfg.norm_eps, stream)!
	}
	gfl_run_linear(mut w, mut scope, ['${pfx}.linear1'], d_norm, d_lin1, rows, h, 3 * h + mlp_h,
		true, loras, '${pfx}.linear1', stream)!

	// Split linear1 -> Q, K, V across all rows (MLP branch gathered after SDPA).
	if cuda.memcpy_2d_async(d_jq, row_bytes, d_lin1, lin1_pitch, row_bytes, u64(rows),
		cuda.cuda_memcpy_device_to_device, stream) != 0
		|| cuda.memcpy_2d_async(d_jk, row_bytes, gfl_ptr_off(d_lin1, row_bytes), lin1_pitch, row_bytes, u64(rows), cuda.cuda_memcpy_device_to_device, stream) != 0
		|| cuda.memcpy_2d_async(d_jv, row_bytes, gfl_ptr_off(d_lin1, row_bytes * 2), lin1_pitch, row_bytes, u64(rows), cuda.cuda_memcpy_device_to_device, stream) != 0 {
		return error('gpu_flux_forward: ${pfx} linear1 split failed')
	}

	// QK-RMSNorm (batched over all rows).
	qn_buf := gfl_require_dense(w, ['${pfx}.norm.query_norm.scale', '${pfx}.norm.query_norm.weight',
		'${hf_pfx}.attn.norm_q.weight'], '${pfx}.q_norm')!
	kn_buf := gfl_require_dense(w, ['${pfx}.norm.key_norm.scale', '${pfx}.norm.key_norm.weight',
		'${hf_pfx}.attn.norm_k.weight'], '${pfx}.k_norm')!
	qn := gfl_tensor_as_bf16(mut w, &qn_buf, u64(hd), '${pfx}.q_norm', stream)!
	kn := gfl_tensor_as_bf16(mut w, &kn_buf, u64(hd), '${pfx}.k_norm', stream)!
	if cuda.diff_rmsnorm_per_head_bf16(d_jq, qn, rows, nh, hd, cfg.norm_eps, stream) != 0
		|| cuda.diff_rmsnorm_per_head_bf16(d_jk, kn, rows, nh, hd, cfg.norm_eps, stream) != 0 {
		return error('gpu_flux_forward: ${pfx} QK-RMSNorm failed')
	}
	lbl_single_pag_id := '${pfx}.pag_id'
	for b := 0; b < bsz; b++ {
		jq_b := gfl_ptr_off(d_jq, u64(b) * total_bytes)
		jk_b := gfl_ptr_off(d_jk, u64(b) * total_bytes)
		jv_b := gfl_ptr_off(d_jv, u64(b) * total_bytes)
		ja_b := gfl_ptr_off(d_ja, u64(b) * total_bytes)
		if pag_perturb {
			d2_check_rc(cuda.memcpy_async(ja_b, jv_b, total_bytes,
				cuda.cuda_memcpy_device_to_device, stream), lbl_single_pag_id)!
		} else {
			gpu_weights.mrope_3d_interleaved_bf16(jq_b, unsafe { &int(d_pos) }, total_len, nh, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
				cfg.rope_theta, stream)!
			gpu_weights.mrope_3d_interleaved_bf16(jk_b, unsafe { &int(d_pos) }, total_len, nh, hd,
				cfg.axes_dims_rope[0], cfg.axes_dims_rope[1], cfg.axes_dims_rope[2],
				cfg.rope_theta, stream)!
			rc_sdpa := cuda.diff_gqa_sdpa_bf16(jq_b, jk_b, jv_b, ja_b, total_len, total_len, nh,
				nh, hd, 0, sm_scale, stream)
			if rc_sdpa != 0 {
				return error('gpu_flux_forward: ${pfx} SDPA failed rc=${rc_sdpa}')
			}
		}
	}

	// Copy attention output into cat[0..h] and activate MLP branch in cat[h..h+mlp_h].
	d_mlp_tmp := d_jq
	if cuda.memcpy_2d_async(d_mlp_tmp, mlp_row_bytes, gfl_ptr_off(d_lin1, row_bytes * 3),
		lin1_pitch, mlp_row_bytes, u64(rows), cuda.cuda_memcpy_device_to_device, stream) != 0 {
		return error('gpu_flux_forward: ${pfx} mlp gather failed')
	}
	if cuda.diff_act_bf16(d_mlp_tmp, d_mlp_tmp, i64(rows) * i64(mlp_h), 1, stream) != 0 {
		return error('gpu_flux_forward: ${pfx} GELU_tanh failed')
	}
	if cuda.memcpy_2d_async(d_cat, cat_pitch, d_ja, row_bytes, row_bytes, u64(rows),
		cuda.cuda_memcpy_device_to_device, stream) != 0
		|| cuda.memcpy_2d_async(gfl_ptr_off(d_cat, row_bytes), cat_pitch, d_mlp_tmp, mlp_row_bytes, mlp_row_bytes, u64(rows), cuda.cuda_memcpy_device_to_device, stream) != 0 {
		return error('gpu_flux_forward: ${pfx} cat pack failed')
	}

	gfl_run_linear(mut w, mut scope, ['${pfx}.linear2', '${hf_pfx}.proj_out'], d_cat, d_norm, rows,
		h + mlp_h, h, true, loras, '${pfx}.linear2', stream)!
	for b := 0; b < bsz; b++ {
		gpu_weights.gated_residual_bf16(gfl_ptr_off(d_joint, u64(b) * total_bytes),
			gfl_ptr_off(d_norm, u64(b) * total_bytes),
			gfl_ptr_off(d_smod, u64(b) * mod3_bytes + row_bytes * 2),
			gfl_ptr_off(d_joint, u64(b) * total_bytes), total_len, h, stream)!
	}
	return mod_ready
}
