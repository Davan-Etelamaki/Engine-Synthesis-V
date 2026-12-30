module embed

import contracts
import cuda
import math
import model.qwen4.infra
import tokenizer

const eg2_steady_state_cap_bytes = u64(64 * 1024 * 1024)

// Validate and apply Matryoshka Representation Learning (MRL) truncation
// followed by L2 renormalization. Supported dims: 128, 256, 512, 768 (0 => 768).
pub fn eg2_mrl_truncate_and_norm(vec []f32, dimensions int) ![]f32 {
	target := if dimensions <= 0 { eg2_embedding_dim } else { dimensions }
	mut valid := false
	for d in eg2_mrl_dims {
		if d == target {
			valid = true
			break
		}
	}
	if !valid {
		return error('unsupported EG2 MRL dimensions ${dimensions}; expected one of 128, 256, 512, 768')
	}
	if vec.len < target {
		return error('embedding vector len ${vec.len} < requested MRL dim ${target}')
	}
	mut out := []f32{len: target}
	mut sq := f64(0.0)
	for i := 0; i < target; i++ {
		v := vec[i]
		vf := f64(v)
		if math.is_nan(vf) || math.is_inf(vf, 0) {
			return error('eg2_mrl_truncate_and_norm: non-finite value at index ${i}')
		}
		out[i] = v
		sq += vf * vf
	}
	if math.is_nan(sq) || math.is_inf(sq, 0) {
		return error('eg2_mrl_truncate_and_norm: non-finite squared norm')
	}
	norm := math.sqrt(sq)
	if math.is_nan(norm) || math.is_inf(norm, 0) {
		return error('eg2_mrl_truncate_and_norm: non-finite norm')
	}
	if norm > 1e-12 {
		inv := f32(1.0 / norm)
		if math.is_nan(f64(inv)) || math.is_inf(f64(inv), 0) {
			return error('eg2_mrl_truncate_and_norm: non-finite inverse norm')
		}
		for i := 0; i < target; i++ {
			out[i] *= inv
		}
	}
	return out
}

pub fn eg2_geglu_tanh_f32_host(gate []f32, up []f32) []f32 {
	n := if gate.len < up.len { gate.len } else { up.len }
	mut out := []f32{len: n}
	sqrt_2_over_pi := f64(0.7978845608028654)
	for i := 0; i < n; i++ {
		x := f64(gate[i])
		inner := sqrt_2_over_pi * (x + 0.044715 * x * x * x)
		gelu := 0.5 * x * (1.0 + math.tanh(inner))
		out[i] = f32(gelu) * up[i]
	}
	return out
}

fn eg2_rmsnorm_row(x []f32, w []f32, eps f64) []f32 {
	n := x.len
	if n == 0 {
		return []f32{}
	}
	mut scale := []f32{len: n}
	for i := 0; i < n; i++ {
		scale[i] = if i < w.len { f32(1.0) + w[i] } else { f32(1.0) }
	}
	out := infra.cpu_simd_rmsnorm_f32(x, scale, f32(eps)) or {
		mut sq := f64(0.0)
		for v in x {
			sq += f64(v) * f64(v)
		}
		inv := f32(1.0 / math.sqrt(sq / f64(n) + eps))
		mut fb := []f32{len: n}
		for i := 0; i < n; i++ {
			fb[i] = x[i] * inv * scale[i]
		}
		return fb
	}
	return out
}

fn eg2_matvec(w []f32, x []f32, out_dim int, in_dim int) []f32 {
	mut out := []f32{len: out_dim}
	for r := 0; r < out_dim; r++ {
		base := r * in_dim
		row := w[base..base + in_dim]
		out[r] = infra.cpu_simd_dot_f32(row, x) or {
			mut acc := f32(0.0)
			for c := 0; c < in_dim; c++ {
				acc += w[base + c] * x[c]
			}
			acc
		}
	}
	return out
}

fn eg2_apply_rope_inplace(mut vec []f32, n_heads int, head_dim int, pos int, theta f64) {
	half := head_dim / 2
	for h := 0; h < n_heads; h++ {
		base := h * head_dim
		for i := 0; i < half; i++ {
			freq := 1.0 / math.pow(theta, f64(2 * i) / f64(head_dim))
			ang := f64(pos) * freq
			cos_v := f32(math.cos(ang))
			sin_v := f32(math.sin(ang))
			x0 := vec[base + i]
			x1 := vec[base + i + half]
			vec[base + i] = x0 * cos_v - x1 * sin_v
			vec[base + i + half] = x0 * sin_v + x1 * cos_v
		}
	}
}

pub fn eg2_attn_bidir_f32_host(q []f32, k []f32, v []f32, mask []u8, seq_len int, n_heads int, n_kv_heads int, head_dim int, window_size int) []f32 {
	mut out := []f32{len: seq_len * n_heads * head_dim}
	scale := f32(1.0) // Gemma 4 / EmbeddingGemma-2: q_norm/k_norm replace 1/sqrt(head_dim) scaling
	kv_group := if n_kv_heads > 0 { n_heads / n_kv_heads } else { 1 }
	mut scores := []f32{len: seq_len}

	for qp := 0; qp < seq_len; qp++ {
		if mask.len == seq_len && mask[qp] == 0 {
			continue
		}
		mut k_start := 0
		mut k_end := seq_len
		if window_size > 0 {
			if qp - window_size > k_start {
				k_start = qp - window_size
			}
			if qp + window_size + 1 < k_end {
				k_end = qp + window_size + 1
			}
		}
		for qh := 0; qh < n_heads; qh++ {
			kvh := if kv_group > 0 { qh / kv_group } else { 0 }
			q_base := (qp * n_heads + qh) * head_dim
			o_base := q_base

			mut max_sc := f32(-1e30)
			k_len := k_end - k_start
			for si := 0; si < k_len; si++ {
				scores[si] = f32(-1e30)
			}
			for kp := k_start; kp < k_end; kp++ {
				if mask.len == seq_len && mask[kp] == 0 {
					continue
				}
				k_base := (kp * n_kv_heads + kvh) * head_dim
				mut dot := f32(0.0)
				for d := 0; d < head_dim; d++ {
					dot += q[q_base + d] * k[k_base + d]
				}
				sc := dot * scale
				scores[kp - k_start] = sc
				if sc > max_sc {
					max_sc = sc
				}
			}

			mut sum_exp := f32(0.0)
			for kp := k_start; kp < k_end; kp++ {
				if mask.len == seq_len && mask[kp] == 0 {
					scores[kp - k_start] = 0.0
					continue
				}
				w := f32(math.exp(f64(scores[kp - k_start] - max_sc)))
				scores[kp - k_start] = w
				sum_exp += w
			}
			inv_sum := if sum_exp > 0.0 { f32(1.0) / sum_exp } else { f32(0.0) }
			for kp := k_start; kp < k_end; kp++ {
				w := scores[kp - k_start] * inv_sum
				if w == 0.0 {
					continue
				}
				v_base := (kp * n_kv_heads + kvh) * head_dim
				for d := 0; d < head_dim; d++ {
					out[o_base + d] += w * v[v_base + d]
				}
			}
		}
	}
	return out
}

pub fn eg2_mean_pool_l2_host(hidden []f32, mask []u8, proj_w []f32, seq_len int, hidden_dim int, out_dim int) []f32 {
	mut pooled := []f32{len: hidden_dim}
	mut valid := 0
	for t := 0; t < seq_len; t++ {
		if mask.len == seq_len && mask[t] == 0 {
			continue
		}
		valid++
		base := t * hidden_dim
		for h := 0; h < hidden_dim; h++ {
			pooled[h] += hidden[base + h]
		}
	}
	if valid > 0 {
		inv := f32(1.0) / f32(valid)
		for h := 0; h < hidden_dim; h++ {
			pooled[h] *= inv
		}
	}
	mut out := []f32{}
	if proj_w.len >= out_dim * hidden_dim {
		out = eg2_matvec(proj_w, pooled, out_dim, hidden_dim)
	} else {
		out = []f32{len: out_dim}
		lim := if hidden_dim < out_dim { hidden_dim } else { out_dim }
		for o := 0; o < lim; o++ {
			out[o] = pooled[o]
		}
	}
	mut sq := f64(0.0)
	for v in out {
		sq += f64(v) * f64(v)
	}
	norm := math.sqrt(sq)
	if norm > 1e-12 {
		inv_n := f32(1.0 / norm)
		for i := 0; i < out.len; i++ {
			out[i] *= inv_n
		}
	}
	return out
}

// GPU-accelerated EmbeddingGemma-2 forward pass using es_eg2_* CUDA kernels
// and zero-copy mapped staging (es_host_alloc_mapped) when available.
fn (e &EmbeddingGemma2Engine) encode_embeddings_gpu(texts []string, dimensions int) ![][]f32 {
	mut all_ids := [][]u32{cap: texts.len}
	mut max_seq_len := 0
	for text in texts {
		ids := e.tok.encode_with_special(text)
		if ids.len > max_seq_len {
			max_seq_len = ids.len
		}
		all_ids << ids
	}

	mut results := [][]f32{cap: texts.len}
	if max_seq_len == 0 {
		for _ in texts {
			results << eg2_mrl_truncate_and_norm([]f32{len: eg2_embedding_dim}, dimensions)!
		}
		return results
	}

	// One 256-byte-aligned device activation scratch slab for the batch:
	//   d_hidden        [max_seq_len, 512]
	//   d_inputs_embeds [max_seq_len, 512] (saved initial token embeddings for PLE)
	//   d_normed        [max_seq_len, 512]
	//   d_q             [max_seq_len, 2048] (reused as MLP gate)
	//   d_k             [max_seq_len, 512]  (reused as PLE input projection)
	//   d_v             [max_seq_len, 512]  (reused as PLE gate / projection)
	//   d_attn_out      [max_seq_len, 2048] (reused as MLP up)
	//   d_act           [max_seq_len, 2048] (GeGLU output)
	max_q_dim := 4 * 512
	max_kv_dim := 512
	hidden_bytes_max := eg2_align256(u64(max_seq_len) * u64(eg2_hidden_size) * 4)
	normed_bytes_max := hidden_bytes_max
	q_bytes_max := eg2_align256(u64(max_seq_len) * u64(max_q_dim) * 4)
	kv_bytes_max := eg2_align256(u64(max_seq_len) * u64(max_kv_dim) * 4)
	attn_bytes_max := q_bytes_max
	act_bytes_max := eg2_align256(u64(max_seq_len) * u64(eg2_intermediate) * 4)
	mask_bytes_max := eg2_align256(u64(max_seq_len))
	// Reusable 4 MiB FP32 scratch for on-the-fly EXL3 dequant (max linear matrix = 2048 x 512 f32).
	exl3_dequant_bytes := eg2_align256(u64(eg2_intermediate) * u64(eg2_hidden_size) * 4)
	scratch_bytes := hidden_bytes_max * 2 + normed_bytes_max + q_bytes_max + kv_bytes_max * 2 + attn_bytes_max + act_bytes_max + mask_bytes_max * 2 + exl3_dequant_bytes

	mut eng := unsafe { e }
	eng.gpu_rt_mu.@lock()
	defer {
		eng.gpu_rt_mu.unlock()
	}
	if !eng.gpu_ready || eng.d_weight_slab == unsafe { nil } {
		return error('EG2 GPU runtime is not ready')
	}
	mut local_rt := Eg2GpuRuntime{}
	is_cached_rt := eng.gpu_rt != unsafe { nil }
	mut rt := if is_cached_rt {
		unsafe { eng.gpu_rt }
	} else {
		&local_rt
	}
	if is_cached_rt && eng.gpu_rt != rt {
		return error('EG2 GPU runtime changed concurrently')
	}
	if !rt.streams_init {
		rt.streams = cuda.new_stream_pair()
		rt.streams_init = true
	}
	if rt.d_scratch == unsafe { nil } || rt.scratch_cap < scratch_bytes {
		if rt.d_scratch != unsafe { nil } {
			rt.invalidate_captured_before_free()
			cuda.free_device(rt.d_scratch)
			rt.d_scratch = unsafe { nil }
			rt.scratch_cap = 0
		}
		rt.d_scratch = cuda.malloc_device(scratch_bytes)!
		rt.scratch_cap = scratch_bytes
	}
	defer {
		if !is_cached_rt {
			rt.invalidate_captured_before_free()
			if rt.d_scratch != unsafe { nil } {
				cuda.free_device(rt.d_scratch)
			}
			if rt.using_mapped && rt.h_stage != unsafe { nil } {
				cuda.host_free_mapped(rt.h_stage)
			} else if rt.d_stage_fallback != unsafe { nil } {
				cuda.free_device(rt.d_stage_fallback)
			}
			if rt.streams_init {
				rt.streams.destroy()
			}
		} else {
			if rt.scratch_cap > eg2_steady_state_cap_bytes && rt.d_scratch != unsafe { nil } {
				cuda.free_device(rt.d_scratch)
				rt.d_scratch = unsafe { nil }
				rt.scratch_cap = 0
			}
			if rt.stage_cap > eg2_steady_state_cap_bytes {
				if rt.using_mapped && rt.h_stage != unsafe { nil } {
					cuda.host_free_mapped(rt.h_stage)
					rt.h_stage = unsafe { nil }
					rt.d_stage_mapped = unsafe { nil }
				} else if rt.d_stage_fallback != unsafe { nil } {
					cuda.free_device(rt.d_stage_fallback)
					rt.d_stage_fallback = unsafe { nil }
				}
				rt.stage_cap = 0
				rt.using_mapped = false
			}
		}
	}

	d_scratch := rt.d_scratch
	mut off := u64(0)
	d_hidden := eg2_ptr_offset(d_scratch, off)
	off += hidden_bytes_max
	d_inputs_embeds := eg2_ptr_offset(d_scratch, off)
	off += hidden_bytes_max
	d_normed := eg2_ptr_offset(d_scratch, off)
	off += normed_bytes_max
	d_q := eg2_ptr_offset(d_scratch, off)
	off += q_bytes_max
	d_k := eg2_ptr_offset(d_scratch, off)
	off += kv_bytes_max
	d_v := eg2_ptr_offset(d_scratch, off)
	off += kv_bytes_max
	d_attn_out := eg2_ptr_offset(d_scratch, off)
	off += attn_bytes_max
	d_act := eg2_ptr_offset(d_scratch, off)
	off += act_bytes_max
	d_mask_vram := eg2_ptr_offset(d_scratch, off)
	off += mask_bytes_max
	d_pool_mask_vram := eg2_ptr_offset(d_scratch, off)
	off += mask_bytes_max
	d_exl3_dequant := eg2_ptr_offset(d_scratch, off)

	// Zero-copy mapped staging slab via es_host_alloc_mapped (sm_87 unified memory / pinned PCIe):
	//   hidden_io      [max_seq_len, 512] f32 (scaled hidden)
	//   raw_emb_io     [max_seq_len, 512] f32 (unscaled raw embeddings for PLE = scaled / sqrt(512))
	//   mask_io        [max_seq_len]      u8
	//   pool_mask_io   [max_seq_len]      u8
	//   out768_io      [768]              f32
	out768_bytes := eg2_align256(u64(eg2_embedding_dim) * 4)
	stage_bytes := hidden_bytes_max * 2 + mask_bytes_max * 2 + out768_bytes

	if (rt.h_stage == unsafe { nil } && rt.d_stage_fallback == unsafe { nil }) || rt.stage_cap < stage_bytes {
		if rt.using_mapped && rt.h_stage != unsafe { nil } {
			rt.invalidate_captured_before_free()
			cuda.host_free_mapped(rt.h_stage)
			rt.h_stage = unsafe { nil }
			rt.d_stage_mapped = unsafe { nil }
		} else if rt.d_stage_fallback != unsafe { nil } {
			rt.invalidate_captured_before_free()
			cuda.free_device(rt.d_stage_fallback)
			rt.d_stage_fallback = unsafe { nil }
		}
		rt.stage_cap = 0
		rt.using_mapped = false
		mut h_st := voidptr(unsafe { nil })
		mut d_st := voidptr(unsafe { nil })
		if cuda.host_alloc_mapped(&h_st, &d_st, stage_bytes) == 0 && h_st != unsafe { nil } && d_st != unsafe { nil } {
			rt.h_stage = h_st
			rt.d_stage_mapped = d_st
			rt.using_mapped = true
			rt.stage_cap = stage_bytes
		} else {
			rt.d_stage_fallback = cuda.malloc_device(mask_bytes_max * 2 + out768_bytes)!
			rt.stage_cap = stage_bytes
		}
	}
	using_mapped := rt.using_mapped
	h_stage := rt.h_stage
	d_stage_mapped := rt.d_stage_mapped
	d_stage_fallback := rt.d_stage_fallback

	h_hidden_io := if using_mapped { h_stage } else { unsafe { nil } }
	h_raw_emb_io := if using_mapped {
		eg2_ptr_offset(h_stage, hidden_bytes_max)
	} else {
		unsafe { nil }
	}
	h_mask_io := if using_mapped {
		eg2_ptr_offset(h_stage, hidden_bytes_max * 2)
	} else {
		unsafe { nil }
	}
	h_pool_mask_io := if using_mapped {
		eg2_ptr_offset(h_stage, hidden_bytes_max * 2 + mask_bytes_max)
	} else {
		unsafe { nil }
	}
	h_out768_io := if using_mapped {
		eg2_ptr_offset(h_stage, hidden_bytes_max * 2 + mask_bytes_max * 2)
	} else {
		unsafe { nil }
	}

	d_mask := if using_mapped && e.gpu_unified_mem {
		eg2_ptr_offset(d_stage_mapped, hidden_bytes_max * 2)
	} else {
		d_mask_vram
	}
	d_pool_mask := if using_mapped && e.gpu_unified_mem {
		eg2_ptr_offset(d_stage_mapped, hidden_bytes_max * 2 + mask_bytes_max)
	} else {
		d_pool_mask_vram
	}
	d_out768 := if using_mapped {
		eg2_ptr_offset(d_stage_mapped, hidden_bytes_max * 2 + mask_bytes_max * 2)
	} else {
		eg2_ptr_offset(d_stage_fallback, mask_bytes_max * 2)
	}

	mut host_hidden_fb := if using_mapped {
		[]f32{}
	} else {
		[]f32{len: max_seq_len * eg2_hidden_size}
	}
	mut host_raw_emb_fb := if using_mapped {
		[]f32{}
	} else {
		[]f32{len: max_seq_len * eg2_hidden_size}
	}
	mut host_mask_fb := if using_mapped { []u8{} } else { []u8{len: max_seq_len, init: u8(1)} }
	mut host_pool_mask_fb := if using_mapped { []u8{} } else { []u8{len: max_seq_len, init: u8(1)} }

	st := rt.streams.compute
	mut gpu_synced := true
	defer {
		if !gpu_synced && st != unsafe { nil } {
			rc_err_sync := cuda.stream_synchronize(st)
			if rc_err_sync != 0 {
				rt.sync_failures++
				eprintln('[eg2] WARN: stream_synchronize on exit failed: rc=${rc_err_sync}')
			}
		}
	}
	embed_scale := f32(math.sqrt(f64(eg2_hidden_size)))
	eps := f32(eg2_rms_norm_eps)
	proj_w_ptr := e.d_embedding_projection
	use_last_pool := e.pooling_mode == 'last'
	use_bf16_embed := e.embed_tokens_bf16.len > 0

	for ids in all_ids {
		seq_len := ids.len
		if seq_len == 0 {
			results << eg2_mrl_truncate_and_norm([]f32{len: eg2_embedding_dim}, dimensions)!
			continue
		}

		// Token embedding lookup: unscaled raw_emb -> d_inputs_embeds (for PLE = scaled / sqrt(512)),
		// scaled raw_emb * sqrt(512) -> d_hidden.
		hidden_bytes := u64(seq_len) * u64(eg2_hidden_size) * 4
		if using_mapped {
			unsafe {
				mut h_f32 := &f32(h_hidden_io)
				mut h_raw := &f32(h_raw_emb_io)
				mut h_u8 := &u8(h_mask_io)
				mut h_pu8 := &u8(h_pool_mask_io)
				for t, id in ids {
					h_u8[t] = u8(1)
					h_pu8[t] = if use_last_pool {
						if t == seq_len - 1 { u8(1) } else { u8(0) }
					} else {
						u8(1)
					}
					row_base := int(id) * eg2_hidden_size
					dst_base := t * eg2_hidden_size
					if use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens_bf16.len {
						for h := 0; h < eg2_hidden_size; h++ {
							v := eg2_bf16_to_f32(e.embed_tokens_bf16[row_base + h])
							h_raw[dst_base + h] = v
							h_f32[dst_base + h] = v * embed_scale
						}
					} else if !use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens.len {
						for h := 0; h < eg2_hidden_size; h++ {
							v := e.embed_tokens[row_base + h]
							h_raw[dst_base + h] = v
							h_f32[dst_base + h] = v * embed_scale
						}
					} else {
						for h := 0; h < eg2_hidden_size; h++ {
							h_raw[dst_base + h] = f32(0.0)
							h_f32[dst_base + h] = f32(0.0)
						}
					}
				}
			}
			gpu_synced = false
			rc_h2d := cuda.memcpy_async(d_hidden, h_hidden_io, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
			if rc_h2d != 0 {
				return error('EG2 hidden H2D failed: rc=${rc_h2d}')
			}
			rc_r2d := cuda.memcpy_async(d_inputs_embeds, h_raw_emb_io, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
			if rc_r2d != 0 {
				return error('EG2 raw_emb H2D failed: rc=${rc_r2d}')
			}
			if !e.gpu_unified_mem {
				rc_m2d := cuda.memcpy_async(d_mask, h_mask_io, u64(seq_len), cuda.cuda_memcpy_host_to_device, st)
				if rc_m2d != 0 {
					return error('EG2 mask H2D failed: rc=${rc_m2d}')
				}
				rc_pm2d := cuda.memcpy_async(d_pool_mask, h_pool_mask_io, u64(seq_len), cuda.cuda_memcpy_host_to_device, st)
				if rc_pm2d != 0 {
					return error('EG2 pool mask H2D failed: rc=${rc_pm2d}')
				}
			}
		} else {
			for t, id in ids {
				host_mask_fb[t] = u8(1)
				host_pool_mask_fb[t] = if use_last_pool {
					if t == seq_len - 1 { u8(1) } else { u8(0) }
				} else {
					u8(1)
				}
				row_base := int(id) * eg2_hidden_size
				dst_base := t * eg2_hidden_size
				if use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens_bf16.len {
					for h := 0; h < eg2_hidden_size; h++ {
						v := eg2_bf16_to_f32(e.embed_tokens_bf16[row_base + h])
						host_raw_emb_fb[dst_base + h] = v
						host_hidden_fb[dst_base + h] = v * embed_scale
					}
				} else if !use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens.len {
					for h := 0; h < eg2_hidden_size; h++ {
						v := e.embed_tokens[row_base + h]
						host_raw_emb_fb[dst_base + h] = v
						host_hidden_fb[dst_base + h] = v * embed_scale
					}
				} else {
					for h := 0; h < eg2_hidden_size; h++ {
						host_raw_emb_fb[dst_base + h] = f32(0.0)
						host_hidden_fb[dst_base + h] = f32(0.0)
					}
				}
			}
			gpu_synced = false
			rc_h2d := cuda.memcpy_async(d_hidden, host_hidden_fb.data, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
			if rc_h2d != 0 {
				return error('EG2 hidden H2D failed: rc=${rc_h2d}')
			}
			rc_r2d := cuda.memcpy_async(d_inputs_embeds, host_raw_emb_fb.data, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
			if rc_r2d != 0 {
				return error('EG2 raw_emb H2D failed: rc=${rc_r2d}')
			}
			rc_m2d := cuda.memcpy_async(d_mask, host_mask_fb.data, u64(seq_len), cuda.cuda_memcpy_host_to_device, st)
			if rc_m2d != 0 {
				return error('EG2 mask H2D failed: rc=${rc_m2d}')
			}
			rc_pm2d := cuda.memcpy_async(d_pool_mask, host_pool_mask_fb.data, u64(seq_len), cuda.cuda_memcpy_host_to_device, st)
			if rc_pm2d != 0 {
				return error('EG2 pool mask H2D failed: rc=${rc_pm2d}')
			}
		}

		// 24 bidirectional transformer layers (all kernels enqueued asynchronously on `st`).
		mut rc := 0
		for l := 0; l < e.layers.len; l++ {
			lw := &e.layers[l]
			n_heads := 4
			n_kv := eg2_num_kv_heads(l)
			hdim := eg2_head_dim(l)
			q_dim := n_heads * hdim
			kv_dim := n_kv * hdim
			theta := f32(eg2_rope_theta_for(l))
			win := if eg2_is_full_attention(l) { 0 } else { eg2_sliding_window }
			attn_scale := f32(1.0) // Gemma 4 / EmbeddingGemma-2: q_norm/k_norm replace 1/sqrt(hdim)

			// Input RMSNorm -> Q, K, V projections.
			rc = eg2_gpu_rmsnorm_f32(d_hidden, lw.d_input_layernorm, d_normed, seq_len, eg2_hidden_size, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} input_layernorm failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_q_proj, &lw.exl3_q_proj, d_exl3_dequant, d_q, seq_len, eg2_hidden_size, q_dim, st)
			if rc != 0 {
				return error('EG2 layer ${l} q_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_k_proj, &lw.exl3_k_proj, d_exl3_dequant, d_k, seq_len, eg2_hidden_size, kv_dim, st)
			if rc != 0 {
				return error('EG2 layer ${l} k_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_v_proj, &lw.exl3_v_proj, d_exl3_dequant, d_v, seq_len, eg2_hidden_size, kv_dim, st)
			if rc != 0 {
				return error('EG2 layer ${l} v_proj failed: rc=${rc}')
			}

			// Per-head Q/K RMSNorm, parameter-free V RMSNorm, and Neox RoPE (in-place).
			rc = eg2_gpu_rmsnorm_f32(d_q, lw.d_q_norm, d_q, seq_len * n_heads, hdim, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} q_norm failed: rc=${rc}')
			}
			rc = eg2_gpu_rmsnorm_f32(d_k, lw.d_k_norm, d_k, seq_len * n_kv, hdim, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} k_norm failed: rc=${rc}')
			}
			rc = eg2_gpu_rmsnorm_f32(d_v, unsafe { nil }, d_v, seq_len * n_kv, hdim, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} v_norm failed: rc=${rc}')
			}
			rc = eg2_gpu_rope_f32(d_q, seq_len, n_heads, hdim, theta, st)
			if rc != 0 {
				return error('EG2 layer ${l} q_rope failed: rc=${rc}')
			}
			rc = eg2_gpu_rope_f32(d_k, seq_len, n_kv, hdim, theta, st)
			if rc != 0 {
				return error('EG2 layer ${l} k_rope failed: rc=${rc}')
			}

			// Bidirectional GQA/MQA attention -> O projection -> post-attention RMSNorm + residual.
			rc = eg2_gpu_attn_bidir_f32(d_q, d_k, d_v, d_mask, d_attn_out, seq_len, n_heads, n_kv, hdim, win, attn_scale, st)
			if rc != 0 {
				return error('EG2 layer ${l} attn_bidir failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_attn_out, lw.d_o_proj, &lw.exl3_o_proj, d_exl3_dequant, d_normed, seq_len, q_dim, eg2_hidden_size, st)
			if rc != 0 {
				return error('EG2 layer ${l} o_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_rmsnorm_res_scale_f32(d_normed, lw.d_post_attention_layernorm, d_hidden, seq_len, eg2_hidden_size, eps, f32(1.0), st)
			if rc != 0 {
				return error('EG2 layer ${l} post_attn_norm failed: rc=${rc}')
			}

			// Pre-FFN RMSNorm -> Gate/Up GEMMs (reuse d_q as gate, d_attn_out as up) -> GeGLU -> Down GEMM -> post-FFN RMSNorm + residual * layer_scalar.
			rc = eg2_gpu_rmsnorm_f32(d_hidden, lw.d_pre_feedforward_layernorm, d_normed, seq_len, eg2_hidden_size, eps, st)
			if rc != 0 {
				return error('EG2 layer ${l} pre_ffn_norm failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_gate_proj, &lw.exl3_gate_proj, d_exl3_dequant, d_q, seq_len, eg2_hidden_size, eg2_intermediate, st)
			if rc != 0 {
				return error('EG2 layer ${l} gate_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_normed, lw.d_up_proj, &lw.exl3_up_proj, d_exl3_dequant, d_attn_out, seq_len, eg2_hidden_size, eg2_intermediate, st)
			if rc != 0 {
				return error('EG2 layer ${l} up_proj failed: rc=${rc}')
			}
			rc = eg2_gpu_geglu_tanh_f32(d_q, d_attn_out, d_act, seq_len * eg2_intermediate, st)
			if rc != 0 {
				return error('EG2 layer ${l} geglu failed: rc=${rc}')
			}
			rc = eg2_gpu_linear_f32(d_act, lw.d_down_proj, &lw.exl3_down_proj, d_exl3_dequant, d_normed, seq_len, eg2_intermediate, eg2_hidden_size, st)
			if rc != 0 {
				return error('EG2 layer ${l} down_proj failed: rc=${rc}')
			}
			has_ple_model_l := lw.exl3_ple_model_proj.has_gpu() || e.d_ple_model_projection != unsafe { nil }
			has_ple_gate_l := lw.exl3_ple_input_gate.has_gpu() || lw.d_ple_input_gate != unsafe { nil }
			has_ple_proj_l := lw.exl3_ple_projection.has_gpu() || lw.d_ple_projection != unsafe { nil }
			has_layer_ple := has_ple_model_l && has_ple_gate_l && has_ple_proj_l
			ffn_scale := if has_layer_ple { f32(1.0) } else { lw.layer_scalar }
			rc = eg2_gpu_rmsnorm_res_scale_f32(d_normed, lw.d_post_feedforward_layernorm, d_hidden, seq_len, eg2_hidden_size, eps, ffn_scale, st)
			if rc != 0 {
				return error('EG2 layer ${l} post_ffn_norm failed: rc=${rc}')
			}

			// Per-Layer Embedding (PLE) residual block:
			//   pli = rmsnorm(raw_embed @ W_ple_model_proj[l]^T, ple_proj_norm)
			//   h   = (h + rmsnorm(W_ple_proj(gelu_tanh(W_ple_gate(h)) * pli), post_ple_norm)) * layer_scalar
			if has_layer_ple {
				ple_slice_off := u64(l) * u64(eg2_hidden_size) * u64(eg2_hidden_size) * 4
				d_ple_w_l := eg2_ptr_offset(e.d_ple_model_projection, ple_slice_off)
				rc = eg2_gpu_linear_f32(d_inputs_embeds, d_ple_w_l, &lw.exl3_ple_model_proj, d_exl3_dequant, d_k, seq_len, eg2_hidden_size, eg2_hidden_size, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_model_proj failed: rc=${rc}')
				}
				rc = eg2_gpu_rmsnorm_f32(d_k, e.d_ple_projection_norm, d_k, seq_len, eg2_hidden_size, eps, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_proj_norm failed: rc=${rc}')
				}
				rc = eg2_gpu_linear_f32(d_hidden, lw.d_ple_input_gate, &lw.exl3_ple_input_gate, d_exl3_dequant, d_v, seq_len, eg2_hidden_size, eg2_hidden_size, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_input_gate failed: rc=${rc}')
				}
				rc = eg2_gpu_geglu_tanh_f32(d_v, d_k, d_normed, seq_len * eg2_hidden_size, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_gelu_mul failed: rc=${rc}')
				}
				rc = eg2_gpu_linear_f32(d_normed, lw.d_ple_projection, &lw.exl3_ple_projection, d_exl3_dequant, d_v, seq_len, eg2_hidden_size, eg2_hidden_size, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_projection failed: rc=${rc}')
				}
				rc = eg2_gpu_rmsnorm_res_scale_f32(d_v, lw.d_ple_post_norm, d_hidden, seq_len, eg2_hidden_size, eps, lw.layer_scalar, st)
				if rc != 0 {
					return error('EG2 layer ${l} ple_post_norm failed: rc=${rc}')
				}
			}
		}

		// Final RMSNorm (in-place) -> masked mean/last-pool + 768x512 projection + L2 norm.
		rc = eg2_gpu_rmsnorm_f32(d_hidden, e.d_final_norm, d_hidden, seq_len, eg2_hidden_size, eps, st)
		if rc != 0 {
			return error('EG2 final_norm failed: rc=${rc}')
		}
		rc = eg2_gpu_mean_pool_l2_f32(d_hidden, d_pool_mask, proj_w_ptr, d_out768, seq_len, eg2_hidden_size, eg2_embedding_dim, st)
		if rc != 0 {
			return error('EG2 mean_pool_l2 failed: rc=${rc}')
		}

		mut emb768 := []f32{len: eg2_embedding_dim}
		if using_mapped {
			rc_sync := cuda.stream_synchronize(st)
			if rc_sync != 0 {
				return error('EG2 stream_synchronize failed: rc=${rc_sync}')
			}
			gpu_synced = true
			unsafe {
				h_out := &f32(h_out768_io)
				for i := 0; i < eg2_embedding_dim; i++ {
					emb768[i] = h_out[i]
				}
			}
		} else {
			rc_d2h := cuda.memcpy_async(emb768.data, d_out768, u64(eg2_embedding_dim) * 4, cuda.cuda_memcpy_device_to_host, st)
			if rc_d2h != 0 {
				return error('EG2 out768 D2H failed: rc=${rc_d2h}')
			}
			rc_sync := cuda.stream_synchronize(st)
			if rc_sync != 0 {
				return error('EG2 stream_synchronize failed: rc=${rc_sync}')
			}
			gpu_synced = true
		}

		results << eg2_mrl_truncate_and_norm(emb768, dimensions)!
	}
	return results
}

// Host CPU fallback encoder (used when !cuda.is_cuda_enabled() or GPU weights unavailable).
fn (e &EmbeddingGemma2Engine) encode_embeddings_cpu(texts []string, dimensions int) ![][]f32 {
	mut results := [][]f32{cap: texts.len}
	embed_scale := f32(math.sqrt(f64(eg2_hidden_size)))

	for text in texts {
		ids := e.tok.encode_with_special(text)
		seq_len := ids.len
		if seq_len == 0 {
			results << eg2_mrl_truncate_and_norm([]f32{len: eg2_embedding_dim}, dimensions)!
			continue
		}

		// Token embedding lookup: unscaled raw_emb for PLE, scaled raw_emb * sqrt(512) for hidden.
		mut hidden := []f32{len: seq_len * eg2_hidden_size}
		mut raw_emb := []f32{len: seq_len * eg2_hidden_size}
		mut mask := []u8{len: seq_len, init: u8(1)}
		mut pool_mask := []u8{len: seq_len, init: u8(1)}
		if e.pooling_mode == 'last' {
			for t := 0; t < seq_len - 1; t++ {
				pool_mask[t] = u8(0)
			}
		}
		use_bf16_embed := e.embed_tokens_bf16.len > 0
		for t, id in ids {
			row_base := int(id) * eg2_hidden_size
			if use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens_bf16.len {
				for h := 0; h < eg2_hidden_size; h++ {
					v := eg2_bf16_to_f32(e.embed_tokens_bf16[row_base + h])
					raw_emb[t * eg2_hidden_size + h] = v
					hidden[t * eg2_hidden_size + h] = v * embed_scale
				}
			} else if !use_bf16_embed && row_base >= 0 && row_base + eg2_hidden_size <= e.embed_tokens.len {
				for h := 0; h < eg2_hidden_size; h++ {
					v := e.embed_tokens[row_base + h]
					raw_emb[t * eg2_hidden_size + h] = v
					hidden[t * eg2_hidden_size + h] = v * embed_scale
				}
			}
		}
		ple_slice_elems := eg2_hidden_size * eg2_hidden_size
		has_ple_global := e.ple_model_projection.len >= e.layers.len * ple_slice_elems && e.layers.len > 0
		inputs_embeds := if has_ple_global { raw_emb } else { []f32{} }

		// 24 transformer layers (heterogeneous head_dim / kv_heads / full vs sliding window).
		for l := 0; l < e.layers.len; l++ {
			lw := e.layers[l]
			n_heads := 4
			n_kv := eg2_num_kv_heads(l)
			hdim := eg2_head_dim(l)
			q_dim := n_heads * hdim
			kv_dim := n_kv * hdim
			theta := eg2_rope_theta_for(l)
			win := if eg2_is_full_attention(l) { 0 } else { eg2_sliding_window }

			mut q_all := []f32{len: seq_len * q_dim}
			mut k_all := []f32{len: seq_len * kv_dim}
			mut v_all := []f32{len: seq_len * kv_dim}

			for t := 0; t < seq_len; t++ {
				h_row := unsafe { hidden[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
				normed := eg2_rmsnorm_row(h_row, lw.input_layernorm, eg2_rms_norm_eps)
				mut q_vec := eg2_matvec(lw.q_proj, normed, q_dim, eg2_hidden_size)
				mut k_vec := eg2_matvec(lw.k_proj, normed, kv_dim, eg2_hidden_size)
				mut v_vec := eg2_matvec(lw.v_proj, normed, kv_dim, eg2_hidden_size)

				// Per-head Q/K RMSNorm + parameter-free V RMSNorm.
				for h := 0; h < n_heads; h++ {
					q_slice := unsafe { q_vec[h * hdim..(h + 1) * hdim] }
					qn := eg2_rmsnorm_row(q_slice, lw.q_norm, eg2_rms_norm_eps)
					for d := 0; d < hdim; d++ {
						q_vec[h * hdim + d] = qn[d]
					}
				}
				for h := 0; h < n_kv; h++ {
					k_slice := unsafe { k_vec[h * hdim..(h + 1) * hdim] }
					kn := eg2_rmsnorm_row(k_slice, lw.k_norm, eg2_rms_norm_eps)
					v_slice := unsafe { v_vec[h * hdim..(h + 1) * hdim] }
					vn := eg2_rmsnorm_row(v_slice, []f32{}, eg2_rms_norm_eps)
					for d := 0; d < hdim; d++ {
						k_vec[h * hdim + d] = kn[d]
						v_vec[h * hdim + d] = vn[d]
					}
				}
				eg2_apply_rope_inplace(mut q_vec, n_heads, hdim, t, theta)
				eg2_apply_rope_inplace(mut k_vec, n_kv, hdim, t, theta)

				for d := 0; d < q_dim; d++ {
					q_all[t * q_dim + d] = q_vec[d]
				}
				for d := 0; d < kv_dim; d++ {
					k_all[t * kv_dim + d] = k_vec[d]
					v_all[t * kv_dim + d] = v_vec[d]
				}
			}

			attn_out := eg2_attn_bidir_f32_host(q_all, k_all, v_all, mask, seq_len, n_heads, n_kv, hdim, win)

			for t := 0; t < seq_len; t++ {
				a_row := unsafe { attn_out[t * q_dim..(t + 1) * q_dim] }
				o_proj := eg2_matvec(lw.o_proj, a_row, eg2_hidden_size, q_dim)
				o_norm := eg2_rmsnorm_row(o_proj, lw.post_attention_layernorm, eg2_rms_norm_eps)
				for h := 0; h < eg2_hidden_size; h++ {
					hidden[t * eg2_hidden_size + h] += o_norm[h]
				}

				h_row := unsafe { hidden[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
				ff_in := eg2_rmsnorm_row(h_row, lw.pre_feedforward_layernorm, eg2_rms_norm_eps)
				gate := eg2_matvec(lw.gate_proj, ff_in, eg2_intermediate, eg2_hidden_size)
				up := eg2_matvec(lw.up_proj, ff_in, eg2_intermediate, eg2_hidden_size)
				act := eg2_geglu_tanh_f32_host(gate, up)
				down := eg2_matvec(lw.down_proj, act, eg2_hidden_size, eg2_intermediate)
				ff_out := eg2_rmsnorm_row(down, lw.post_feedforward_layernorm, eg2_rms_norm_eps)
				has_layer_ple := has_ple_global
					&& lw.ple_input_gate.len >= ple_slice_elems
					&& lw.ple_projection.len >= ple_slice_elems
				if has_layer_ple {
					for h := 0; h < eg2_hidden_size; h++ {
						hidden[t * eg2_hidden_size + h] += ff_out[h]
					}
					ple_w_l := unsafe { e.ple_model_projection[l * ple_slice_elems..(l + 1) * ple_slice_elems] }
					emb_row := unsafe { inputs_embeds[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
					pli_raw := eg2_matvec(ple_w_l, emb_row, eg2_hidden_size, eg2_hidden_size)
					pli := eg2_rmsnorm_row(pli_raw, e.ple_projection_norm, eg2_rms_norm_eps)
					h_ple_row := unsafe { hidden[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
					ple_gate := eg2_matvec(lw.ple_input_gate, h_ple_row, eg2_hidden_size, eg2_hidden_size)
					ple_act := eg2_geglu_tanh_f32_host(ple_gate, pli)
					ple_proj := eg2_matvec(lw.ple_projection, ple_act, eg2_hidden_size, eg2_hidden_size)
					ple_out := eg2_rmsnorm_row(ple_proj, lw.ple_post_norm, eg2_rms_norm_eps)
					for h := 0; h < eg2_hidden_size; h++ {
						hidden[t * eg2_hidden_size + h] = (hidden[t * eg2_hidden_size + h] + ple_out[h]) * lw.layer_scalar
					}
				} else {
					for h := 0; h < eg2_hidden_size; h++ {
						hidden[t * eg2_hidden_size + h] = (hidden[t * eg2_hidden_size + h] + ff_out[h]) * lw.layer_scalar
					}
				}
			}
		}

		// Final RMSNorm per token.
		for t := 0; t < seq_len; t++ {
			h_row := unsafe { hidden[t * eg2_hidden_size..(t + 1) * eg2_hidden_size] }
			normed := eg2_rmsnorm_row(h_row, e.final_norm, eg2_rms_norm_eps)
			for h := 0; h < eg2_hidden_size; h++ {
				hidden[t * eg2_hidden_size + h] = normed[h]
			}
		}

		// Masked mean/last-pool -> 768x512 projection -> L2 norm -> MRL truncate+renorm.
		emb768 := eg2_mean_pool_l2_host(hidden, pool_mask, e.embedding_projection, seq_len, eg2_hidden_size, eg2_embedding_dim)
		results << eg2_mrl_truncate_and_norm(emb768, dimensions)!
	}
	return results
}

// Explicit retrieval task alias for the EG2 encoder (canonical L0 enum in contracts).
pub type Eg2EncodeTask = contracts.Eg2EncodeTask

// encode_embeddings_task applies the caller-selected EG2 retrieval template to every
// input before encoding. It never infers task from pooling_mode and never treats a
// user-authored prefix as an opt-out: all inputs are formatted exactly once.
pub fn (e &EmbeddingGemma2Engine) encode_embeddings_task(texts []string, dimensions int, task Eg2EncodeTask) ![][]f32 {
	mut formatted := []string{cap: texts.len}
	for text in texts {
		match task {
			.query {
				formatted << tokenizer.eg2_format_query(text)
			}
			.document {
				formatted << tokenizer.eg2_format_document('', text)
			}
		}
	}
	return e.encode_embeddings(formatted, dimensions)
}

// End-to-end EmbeddingGemma-2 encoder:
// tokenize (<bos> ... <eos>) -> 24 bidirectional layers -> masked mean/last-pool
// -> 768x512 embedding_projection -> L2 norm -> MRL truncate+renorm (128/256/512/768).
// Retrieval formatting is the caller's explicit responsibility via
// encode_embeddings_task / encode_queries / encode_documents; this low-level API
// encodes preformatted token text verbatim.
pub fn (e &EmbeddingGemma2Engine) encode_embeddings(texts []string, dimensions int) ![][]f32 {
	// Validate requested MRL dimension up front before allocating GPU staging buffers.
	target := if dimensions <= 0 { eg2_embedding_dim } else { dimensions }
	mut dim_ok := false
	for d in eg2_mrl_dims {
		if d == target {
			dim_ok = true
			break
		}
	}
	if !dim_ok {
		return error('unsupported EG2 MRL dimensions ${dimensions}; expected one of 128, 256, 512, 768')
	}
	if cuda.is_cuda_enabled() && e.gpu_ready {
		if e.cpu_weights_released {
			return e.encode_embeddings_gpu(texts, dimensions)
		}
		gpu_out := e.encode_embeddings_gpu(texts, dimensions) or {
			eprintln('[eg2] GPU encode failed, falling back to CPU: ${err}')
			for lw in e.layers {
				if lw.exl3_q_proj.has_host() || lw.exl3_k_proj.has_host() || lw.exl3_v_proj.has_host()
					|| lw.exl3_o_proj.has_host() || lw.exl3_gate_proj.has_host() || lw.exl3_up_proj.has_host()
					|| lw.exl3_down_proj.has_host() {
					return error('eg2 GPU encode failed and CPU fallback cannot evaluate EXL3 weights: ${err}')
				}
			}
			return e.encode_embeddings_cpu(texts, dimensions)
		}
		return gpu_out
	}
	for lw in e.layers {
		if lw.exl3_q_proj.has_host() || lw.exl3_k_proj.has_host() || lw.exl3_v_proj.has_host()
			|| lw.exl3_o_proj.has_host() || lw.exl3_gate_proj.has_host() || lw.exl3_up_proj.has_host()
			|| lw.exl3_down_proj.has_host() {
			return error('eg2 GPU is not ready and CPU fallback cannot evaluate EXL3 weights')
		}
	}
	return e.encode_embeddings_cpu(texts, dimensions)
}

// Format retrieval queries using tokenizer.eg2_format_query and encode them.
pub fn (e &EmbeddingGemma2Engine) encode_queries(queries []string, dimensions int) ![][]f32 {
	return e.encode_embeddings_task(queries, dimensions, .query)
}

// Format retrieval documents using tokenizer.eg2_format_document and encode them.
pub fn (e &EmbeddingGemma2Engine) encode_documents(titles []string, contents []string, dimensions int) ![][]f32 {
	if titles.len != contents.len {
		return error('encode_documents: titles len ${titles.len} != contents len ${contents.len}')
	}
	mut formatted := []string{cap: contents.len}
	for i := 0; i < contents.len; i++ {
		formatted << tokenizer.eg2_format_document(titles[i], contents[i])
	}
	return e.encode_embeddings(formatted, dimensions)
}
