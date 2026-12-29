// Scope: GPU integration suite for EmbeddingGemma2 sliding/full attention, pooling, and Matryoshka output.
// Targets: tiny 2-layer GPU model, masked mean/last pooling, L2 norm, padded batches, BF16/EXL3 codebook checks.
// Invariants: strict pad isolation, batch-vs-single parity, and 5-run bit-exact repeatability.
module embed

import cuda
import loader.manifest as loader_manifest
import math
import os
import tokenizer

// ============================================================================
// Adversarial Suite 2: EmbeddingGemma-2 GPU Verification
//
// Tests a real tiny 2-layer GPU EmbeddingGemma2Model (Layer 0 = sliding-window
// w=4, Layer 1 = full bidirectional attention) against an independent pure-V
// FP64 CPU reference, plus end-to-end EmbeddingGemma2Engine GPU verification:
//   1. Sliding-window vs full bidirectional attention with padding mask
//      (proving padded tokens NEVER leak into valid token representations).
//   2. Masked mean-pooling + projection + L2 unit-norm (| ||v||_2 - 1.0 | < 1e-4).
//   3. Matryoshka truncation (dim=128 -> 64 and engine 768 -> 512/256/128) +
//      re-normalization to unit norm.
//   4. Variable-length padded batching (bsz=3, lengths [3, 7, 5] padded to 7)
//      vs 3 single-sequence runs (max_abs_err < 1e-4).
//   5. 5-run bit-exact repeatability on GPU.
// ============================================================================

struct TinyEg2Config {
	vocab_size int = 64
	hidden_dim int = 64
	inter_dim  int = 128
	n_heads    int = 4
	n_kv_heads int = 2
	head_dim   int = 16
	out_dim    int = 128
	eps        f64 = 1e-6
}

struct TinyEg2LayerHost {
	window_size                int
	rope_theta                 f64
	layer_scalar               f32
	input_layernorm            []f32
	post_attention_layernorm   []f32
	pre_feedforward_layernorm  []f32
	post_feedforward_layernorm []f32
	q_norm                     []f32
	k_norm                     []f32
	q_proj                     []f32
	k_proj                     []f32
	v_proj                     []f32
	o_proj                     []f32
	gate_proj                  []f32
	up_proj                    []f32
	down_proj                  []f32
}

struct TinyEg2LayerGpu {
	window_size                  int
	rope_theta                   f32
	layer_scalar                 f32
	d_input_layernorm            voidptr
	d_post_attention_layernorm   voidptr
	d_pre_feedforward_layernorm  voidptr
	d_post_feedforward_layernorm voidptr
	d_q_norm                     voidptr
	d_k_norm                     voidptr
	d_q_proj                     voidptr
	d_k_proj                     voidptr
	d_v_proj                     voidptr
	d_o_proj                     voidptr
	d_gate_proj                  voidptr
	d_up_proj                    voidptr
	d_down_proj                  voidptr
}

struct TinyEg2GpuModel {
	cfg                    TinyEg2Config
	embed_tokens           []f32
	final_norm             []f32
	embedding_projection   []f32
	host_layers            []TinyEg2LayerHost
	gpu_layers             []TinyEg2LayerGpu
	d_final_norm           voidptr
	d_embedding_projection voidptr
mut:
	allocs                 []voidptr
}

fn eg2_test_det_f32(n int, seed int, scale f32, bias f32) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		phase := f64(i * 17 + seed * 43 + 3) * 0.13720508
		v := f32(math.sin(phase) * 0.65 + math.cos(phase * 1.41421356) * 0.35) * scale + bias
		out[i] = v
	}
	return out
}

fn eg2_test_upload_f32(vals []f32, mut allocs []voidptr) !voidptr {
	bytes := u64(vals.len) * 4
	ptr := cuda.malloc_device(bytes)!
	allocs << ptr
	rc := cuda.memcpy_sync(ptr, vals.data, bytes, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		return error('eg2_test_upload_f32 memcpy_sync failed: rc=${rc}')
	}
	return ptr
}

fn eg2_test_free_allocs(allocs []voidptr) {
	for p in allocs {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
}

fn (mut m TinyEg2GpuModel) free() {
	eg2_test_free_allocs(m.allocs)
	m.allocs = []voidptr{}
}

fn build_tiny_2layer_eg2_gpu_model() !TinyEg2GpuModel {
	cfg := TinyEg2Config{}
	q_dim := cfg.n_heads * cfg.head_dim
	kv_dim := cfg.n_kv_heads * cfg.head_dim

	embed_tokens := eg2_test_det_f32(cfg.vocab_size * cfg.hidden_dim, 1, 0.25, 0.0)
	final_norm := eg2_test_det_f32(cfg.hidden_dim, 2, 0.08, 0.0)
	embedding_projection := eg2_test_det_f32(cfg.out_dim * cfg.hidden_dim, 3, 0.18, 0.0)

	// Layer 0: sliding-window w=4, theta=1e4
	// Layer 1: full bidirectional w=0, theta=1e6
	win_sizes := [4, 0]
	thetas := [f64(1e4), f64(1e6)]
	scalars := [f32(0.85), f32(1.15)]

	mut allocs := []voidptr{}
	d_final_norm := eg2_test_upload_f32(final_norm, mut allocs)!
	d_embedding_projection := eg2_test_upload_f32(embedding_projection, mut allocs)!

	mut host_layers := []TinyEg2LayerHost{cap: 2}
	mut gpu_layers := []TinyEg2LayerGpu{cap: 2}

	for l := 0; l < 2; l++ {
		base_seed := 100 + l * 31
		in_ln := eg2_test_det_f32(cfg.hidden_dim, base_seed + 1, 0.08, 0.0)
		post_attn_ln := eg2_test_det_f32(cfg.hidden_dim, base_seed + 2, 0.08, 0.0)
		pre_ffn_ln := eg2_test_det_f32(cfg.hidden_dim, base_seed + 3, 0.08, 0.0)
		post_ffn_ln := eg2_test_det_f32(cfg.hidden_dim, base_seed + 4, 0.08, 0.0)
		q_norm := eg2_test_det_f32(cfg.head_dim, base_seed + 5, 0.08, 0.0)
		k_norm := eg2_test_det_f32(cfg.head_dim, base_seed + 6, 0.08, 0.0)
		q_proj := eg2_test_det_f32(q_dim * cfg.hidden_dim, base_seed + 7, 0.16, 0.0)
		k_proj := eg2_test_det_f32(kv_dim * cfg.hidden_dim, base_seed + 8, 0.16, 0.0)
		v_proj := eg2_test_det_f32(kv_dim * cfg.hidden_dim, base_seed + 9, 0.16, 0.0)
		o_proj := eg2_test_det_f32(cfg.hidden_dim * q_dim, base_seed + 10, 0.16, 0.0)
		gate_proj := eg2_test_det_f32(cfg.inter_dim * cfg.hidden_dim, base_seed + 11, 0.14, 0.0)
		up_proj := eg2_test_det_f32(cfg.inter_dim * cfg.hidden_dim, base_seed + 12, 0.14, 0.0)
		down_proj := eg2_test_det_f32(cfg.hidden_dim * cfg.inter_dim, base_seed + 13, 0.14, 0.0)

		host_layers << TinyEg2LayerHost{
			window_size:                win_sizes[l]
			rope_theta:                 thetas[l]
			layer_scalar:               scalars[l]
			input_layernorm:            in_ln
			post_attention_layernorm:   post_attn_ln
			pre_feedforward_layernorm:  pre_ffn_ln
			post_feedforward_layernorm: post_ffn_ln
			q_norm:                     q_norm
			k_norm:                     k_norm
			q_proj:                     q_proj
			k_proj:                     k_proj
			v_proj:                     v_proj
			o_proj:                     o_proj
			gate_proj:                  gate_proj
			up_proj:                    up_proj
			down_proj:                  down_proj
		}

		gpu_layers << TinyEg2LayerGpu{
			window_size:                  win_sizes[l]
			rope_theta:                   f32(thetas[l])
			layer_scalar:                 scalars[l]
			d_input_layernorm:            eg2_test_upload_f32(in_ln, mut allocs)!
			d_post_attention_layernorm:   eg2_test_upload_f32(post_attn_ln, mut allocs)!
			d_pre_feedforward_layernorm:  eg2_test_upload_f32(pre_ffn_ln, mut allocs)!
			d_post_feedforward_layernorm: eg2_test_upload_f32(post_ffn_ln, mut allocs)!
			d_q_norm:                     eg2_test_upload_f32(q_norm, mut allocs)!
			d_k_norm:                     eg2_test_upload_f32(k_norm, mut allocs)!
			d_q_proj:                     eg2_test_upload_f32(q_proj, mut allocs)!
			d_k_proj:                     eg2_test_upload_f32(k_proj, mut allocs)!
			d_v_proj:                     eg2_test_upload_f32(v_proj, mut allocs)!
			d_o_proj:                     eg2_test_upload_f32(o_proj, mut allocs)!
			d_gate_proj:                  eg2_test_upload_f32(gate_proj, mut allocs)!
			d_up_proj:                    eg2_test_upload_f32(up_proj, mut allocs)!
			d_down_proj:                  eg2_test_upload_f32(down_proj, mut allocs)!
		}
	}

	return TinyEg2GpuModel{
		cfg:                    cfg
		embed_tokens:           embed_tokens
		final_norm:             final_norm
		embedding_projection:   embedding_projection
		host_layers:            host_layers
		gpu_layers:             gpu_layers
		d_final_norm:           d_final_norm
		d_embedding_projection: d_embedding_projection
		allocs:                 allocs
	}
}

// ============================================================================
// Independent Pure-V FP64 CPU Reference
// ============================================================================

fn eg2_ref_rmsnorm_f64(x []f64, w []f32, eps f64) []f64 {
	n := x.len
	mut sq := f64(0.0)
	for v in x {
		sq += v * v
	}
	inv := 1.0 / math.sqrt(sq / f64(n) + eps)
	mut out := []f64{len: n}
	for i := 0; i < n; i++ {
		scale := 1.0 + f64(w[i])
		out[i] = x[i] * inv * scale
	}
	return out
}

fn eg2_ref_matvec_f64(w []f32, x []f64, out_dim int, in_dim int) []f64 {
	mut out := []f64{len: out_dim}
	for r := 0; r < out_dim; r++ {
		base := r * in_dim
		mut acc := f64(0.0)
		for c := 0; c < in_dim; c++ {
			acc += f64(w[base + c]) * x[c]
		}
		out[r] = acc
	}
	return out
}

fn eg2_ref_rope_inplace_f64(mut vec []f64, n_heads int, head_dim int, pos int, theta f64) {
	half := head_dim / 2
	for h := 0; h < n_heads; h++ {
		base := h * head_dim
		for i := 0; i < half; i++ {
			freq := 1.0 / math.pow(theta, f64(2 * i) / f64(head_dim))
			ang := f64(pos) * freq
			cos_v := math.cos(ang)
			sin_v := math.sin(ang)
			x0 := vec[base + i]
			x1 := vec[base + i + half]
			vec[base + i] = x0 * cos_v - x1 * sin_v
			vec[base + i + half] = x0 * sin_v + x1 * cos_v
		}
	}
}

fn eg2_ref_geglu_tanh_f64(gate []f64, up []f64) []f64 {
	n := gate.len
	mut out := []f64{len: n}
	sqrt_2_over_pi := f64(0.7978845608028654)
	for i := 0; i < n; i++ {
		x := gate[i]
		inner := sqrt_2_over_pi * (x + 0.044715 * x * x * x)
		gelu := 0.5 * x * (1.0 + math.tanh(inner))
		out[i] = gelu * up[i]
	}
	return out
}

fn eg2_ref_attn_bidir_f64(q []f64, k []f64, v []f64, mask []u8, seq_len int, n_heads int, n_kv_heads int, head_dim int, window_size int) []f64 {
	mut out := []f64{len: seq_len * n_heads * head_dim}
	scale := 1.0 / math.sqrt(f64(head_dim))
	kv_group := n_heads / n_kv_heads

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
			kvh := qh / kv_group
			q_base := (qp * n_heads + qh) * head_dim

			mut max_sc := f64(-1e300)
			mut scores := []f64{len: k_end - k_start, init: f64(-1e300)}
			for kp := k_start; kp < k_end; kp++ {
				if mask.len == seq_len && mask[kp] == 0 {
					continue
				}
				k_base := (kp * n_kv_heads + kvh) * head_dim
				mut dot := f64(0.0)
				for d := 0; d < head_dim; d++ {
					dot += q[q_base + d] * k[k_base + d]
				}
				sc := dot * scale
				scores[kp - k_start] = sc
				if sc > max_sc {
					max_sc = sc
				}
			}

			mut sum_exp := f64(0.0)
			for kp := k_start; kp < k_end; kp++ {
				if mask.len == seq_len && mask[kp] == 0 {
					scores[kp - k_start] = 0.0
					continue
				}
				w := math.exp(scores[kp - k_start] - max_sc)
				scores[kp - k_start] = w
				sum_exp += w
			}
			inv_sum := if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 }
			for kp := k_start; kp < k_end; kp++ {
				w := scores[kp - k_start] * inv_sum
				if w == 0.0 {
					continue
				}
				v_base := (kp * n_kv_heads + kvh) * head_dim
				for d := 0; d < head_dim; d++ {
					out[q_base + d] += w * v[v_base + d]
				}
			}
		}
	}
	return out
}

fn eg2_ref_mean_pool_l2_f64(hidden []f64, mask []u8, proj_w []f32, seq_len int, hidden_dim int, out_dim int) []f64 {
	mut pooled := []f64{len: hidden_dim}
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
		inv := 1.0 / f64(valid)
		for h := 0; h < hidden_dim; h++ {
			pooled[h] *= inv
		}
	}
	mut out := eg2_ref_matvec_f64(proj_w, pooled, out_dim, hidden_dim)
	mut sq := f64(0.0)
	for v in out {
		sq += v * v
	}
	norm := math.sqrt(sq)
	if norm > 1e-12 {
		inv_n := 1.0 / norm
		for i := 0; i < out.len; i++ {
			out[i] *= inv_n
		}
	}
	return out
}

fn eg2_ref_mrl_truncate_norm_f64(vec []f64, target_dim int) []f64 {
	mut out := []f64{len: target_dim}
	mut sq := f64(0.0)
	for i := 0; i < target_dim; i++ {
		out[i] = vec[i]
		sq += vec[i] * vec[i]
	}
	norm := math.sqrt(sq)
	if norm > 1e-12 {
		inv := 1.0 / norm
		for i := 0; i < target_dim; i++ {
			out[i] *= inv
		}
	}
	return out
}

fn eg2_mrl_truncate_norm_any_f32(vec []f32, target_dim int) []f32 {
	mut out := []f32{len: target_dim}
	mut sq := f64(0.0)
	for i := 0; i < target_dim; i++ {
		out[i] = vec[i]
		sq += f64(vec[i]) * f64(vec[i])
	}
	norm := math.sqrt(sq)
	if norm > 1e-12 {
		inv := f32(1.0 / norm)
		for i := 0; i < target_dim; i++ {
			out[i] *= inv
		}
	}
	return out
}

// Pure-V FP64 reference forward pass from pre-built input hidden states [seq_len, hidden_dim].
// Allows testing arbitrary layer count (1 or 2) and optional window override for layer 0.
fn (m &TinyEg2GpuModel) forward_cpu_f64_from_hidden(init_hidden []f32, mask []u8, seq_len int, num_layers int, layer0_win_override int) ([]f64, []f64) {
	cfg := m.cfg
	q_dim := cfg.n_heads * cfg.head_dim
	kv_dim := cfg.n_kv_heads * cfg.head_dim

	mut hidden := []f64{len: seq_len * cfg.hidden_dim}
	for i := 0; i < hidden.len; i++ {
		hidden[i] = f64(init_hidden[i])
	}

	for l := 0; l < num_layers; l++ {
		lw := m.host_layers[l]
		win := if l == 0 && layer0_win_override >= 0 { layer0_win_override } else { lw.window_size }

		mut q_all := []f64{len: seq_len * q_dim}
		mut k_all := []f64{len: seq_len * kv_dim}
		mut v_all := []f64{len: seq_len * kv_dim}

		for t := 0; t < seq_len; t++ {
			h_row := unsafe { hidden[t * cfg.hidden_dim..(t + 1) * cfg.hidden_dim] }
			normed := eg2_ref_rmsnorm_f64(h_row, lw.input_layernorm, cfg.eps)
			mut q_vec := eg2_ref_matvec_f64(lw.q_proj, normed, q_dim, cfg.hidden_dim)
			mut k_vec := eg2_ref_matvec_f64(lw.k_proj, normed, kv_dim, cfg.hidden_dim)
			v_vec := eg2_ref_matvec_f64(lw.v_proj, normed, kv_dim, cfg.hidden_dim)

			for h := 0; h < cfg.n_heads; h++ {
				q_slice := unsafe { q_vec[h * cfg.head_dim..(h + 1) * cfg.head_dim] }
				qn := eg2_ref_rmsnorm_f64(q_slice, lw.q_norm, cfg.eps)
				for d := 0; d < cfg.head_dim; d++ {
					q_vec[h * cfg.head_dim + d] = qn[d]
				}
			}
			for h := 0; h < cfg.n_kv_heads; h++ {
				k_slice := unsafe { k_vec[h * cfg.head_dim..(h + 1) * cfg.head_dim] }
				kn := eg2_ref_rmsnorm_f64(k_slice, lw.k_norm, cfg.eps)
				for d := 0; d < cfg.head_dim; d++ {
					k_vec[h * cfg.head_dim + d] = kn[d]
				}
			}
			eg2_ref_rope_inplace_f64(mut q_vec, cfg.n_heads, cfg.head_dim, t, lw.rope_theta)
			eg2_ref_rope_inplace_f64(mut k_vec, cfg.n_kv_heads, cfg.head_dim, t, lw.rope_theta)

			for d := 0; d < q_dim; d++ {
				q_all[t * q_dim + d] = q_vec[d]
			}
			for d := 0; d < kv_dim; d++ {
				k_all[t * kv_dim + d] = k_vec[d]
				v_all[t * kv_dim + d] = v_vec[d]
			}
		}

		attn_out := eg2_ref_attn_bidir_f64(q_all, k_all, v_all, mask, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, win)

		for t := 0; t < seq_len; t++ {
			a_row := attn_out[t * q_dim..(t + 1) * q_dim]
			o_proj := eg2_ref_matvec_f64(lw.o_proj, a_row, cfg.hidden_dim, q_dim)
			o_norm := eg2_ref_rmsnorm_f64(o_proj, lw.post_attention_layernorm, cfg.eps)
			for h := 0; h < cfg.hidden_dim; h++ {
				hidden[t * cfg.hidden_dim + h] += o_norm[h]
			}

			h_row := unsafe { hidden[t * cfg.hidden_dim..(t + 1) * cfg.hidden_dim] }
			ff_in := eg2_ref_rmsnorm_f64(h_row, lw.pre_feedforward_layernorm, cfg.eps)
			gate := eg2_ref_matvec_f64(lw.gate_proj, ff_in, cfg.inter_dim, cfg.hidden_dim)
			up := eg2_ref_matvec_f64(lw.up_proj, ff_in, cfg.inter_dim, cfg.hidden_dim)
			act := eg2_ref_geglu_tanh_f64(gate, up)
			down := eg2_ref_matvec_f64(lw.down_proj, act, cfg.hidden_dim, cfg.inter_dim)
			ff_out := eg2_ref_rmsnorm_f64(down, lw.post_feedforward_layernorm, cfg.eps)
			for h := 0; h < cfg.hidden_dim; h++ {
				hidden[t * cfg.hidden_dim + h] = (hidden[t * cfg.hidden_dim + h] + ff_out[h]) * f64(lw.layer_scalar)
			}
		}
	}

	// Final RMSNorm
	for t := 0; t < seq_len; t++ {
		h_row := unsafe { hidden[t * cfg.hidden_dim..(t + 1) * cfg.hidden_dim] }
		normed := eg2_ref_rmsnorm_f64(h_row, m.final_norm, cfg.eps)
		for h := 0; h < cfg.hidden_dim; h++ {
			hidden[t * cfg.hidden_dim + h] = normed[h]
		}
	}

	emb := eg2_ref_mean_pool_l2_f64(hidden, mask, m.embedding_projection, seq_len, cfg.hidden_dim, cfg.out_dim)
	return hidden, emb
}

// ============================================================================
// GPU Forward Pass Using Production es_eg2_* CUDA Kernels
// ============================================================================

fn (m &TinyEg2GpuModel) build_input_hidden(ids []u32) []f32 {
	cfg := m.cfg
	seq_len := ids.len
	embed_scale := f32(math.sqrt(f64(cfg.hidden_dim)))
	mut hidden := []f32{len: seq_len * cfg.hidden_dim}
	for t, id in ids {
		row_base := int(id) * cfg.hidden_dim
		dst_base := t * cfg.hidden_dim
		if row_base >= 0 && row_base + cfg.hidden_dim <= m.embed_tokens.len {
			for h := 0; h < cfg.hidden_dim; h++ {
				hidden[dst_base + h] = m.embed_tokens[row_base + h] * embed_scale
			}
		}
	}
	return hidden
}

fn (m &TinyEg2GpuModel) forward_gpu_from_hidden(init_hidden []f32, mask []u8, seq_len int, num_layers int, layer0_win_override int) !([]f32, []f32) {
	cfg := m.cfg
	q_dim := cfg.n_heads * cfg.head_dim
	kv_dim := cfg.n_kv_heads * cfg.head_dim
	max_q_or_inter := if q_dim > cfg.inter_dim { q_dim } else { cfg.inter_dim }

	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	st := sp.compute

	hidden_bytes := u64(seq_len * cfg.hidden_dim) * 4
	q_bytes := u64(seq_len * max_q_or_inter) * 4
	kv_bytes := u64(seq_len * kv_dim) * 4
	act_bytes := u64(seq_len * cfg.inter_dim) * 4
	mask_bytes := u64(seq_len)
	out_bytes := u64(cfg.out_dim) * 4

	mut tmp_allocs := []voidptr{}
	defer {
		eg2_test_free_allocs(tmp_allocs)
	}

	d_hidden := cuda.malloc_device(hidden_bytes)!
	tmp_allocs << d_hidden
	d_normed := cuda.malloc_device(hidden_bytes)!
	tmp_allocs << d_normed
	d_q := cuda.malloc_device(q_bytes)!
	tmp_allocs << d_q
	d_k := cuda.malloc_device(kv_bytes)!
	tmp_allocs << d_k
	d_v := cuda.malloc_device(kv_bytes)!
	tmp_allocs << d_v
	d_attn_out := cuda.malloc_device(q_bytes)!
	tmp_allocs << d_attn_out
	d_act := cuda.malloc_device(act_bytes)!
	tmp_allocs << d_act
	d_mask := cuda.malloc_device(mask_bytes)!
	tmp_allocs << d_mask
	d_out := cuda.malloc_device(out_bytes)!
	tmp_allocs << d_out

	mut rc := cuda.memcpy_async(d_hidden, init_hidden.data, hidden_bytes, cuda.cuda_memcpy_host_to_device, st)
	if rc != 0 {
		return error('H2D hidden failed: rc=${rc}')
	}
	rc = cuda.memcpy_async(d_mask, mask.data, mask_bytes, cuda.cuda_memcpy_host_to_device, st)
	if rc != 0 {
		return error('H2D mask failed: rc=${rc}')
	}

	eps := f32(cfg.eps)
	attn_scale := f32(1.0 / math.sqrt(f64(cfg.head_dim)))

	for l := 0; l < num_layers; l++ {
		lw := m.gpu_layers[l]
		win := if l == 0 && layer0_win_override >= 0 { layer0_win_override } else { lw.window_size }

		rc = eg2_gpu_rmsnorm_f32(d_hidden, lw.d_input_layernorm, d_normed, seq_len, cfg.hidden_dim, eps, st)
		if rc != 0 {
			return error('layer ${l} input_layernorm failed: rc=${rc}')
		}
		rc = eg2_gpu_gemm_f32(d_normed, lw.d_q_proj, d_q, seq_len, cfg.hidden_dim, q_dim, st)
		if rc != 0 {
			return error('layer ${l} q_proj failed: rc=${rc}')
		}
		rc = eg2_gpu_gemm_f32(d_normed, lw.d_k_proj, d_k, seq_len, cfg.hidden_dim, kv_dim, st)
		if rc != 0 {
			return error('layer ${l} k_proj failed: rc=${rc}')
		}
		rc = eg2_gpu_gemm_f32(d_normed, lw.d_v_proj, d_v, seq_len, cfg.hidden_dim, kv_dim, st)
		if rc != 0 {
			return error('layer ${l} v_proj failed: rc=${rc}')
		}
		rc = eg2_gpu_rmsnorm_f32(d_q, lw.d_q_norm, d_q, seq_len * cfg.n_heads, cfg.head_dim, eps, st)
		if rc != 0 {
			return error('layer ${l} q_norm failed: rc=${rc}')
		}
		rc = eg2_gpu_rmsnorm_f32(d_k, lw.d_k_norm, d_k, seq_len * cfg.n_kv_heads, cfg.head_dim, eps, st)
		if rc != 0 {
			return error('layer ${l} k_norm failed: rc=${rc}')
		}
		rc = eg2_gpu_rope_f32(d_q, seq_len, cfg.n_heads, cfg.head_dim, lw.rope_theta, st)
		if rc != 0 {
			return error('layer ${l} q_rope failed: rc=${rc}')
		}
		rc = eg2_gpu_rope_f32(d_k, seq_len, cfg.n_kv_heads, cfg.head_dim, lw.rope_theta, st)
		if rc != 0 {
			return error('layer ${l} k_rope failed: rc=${rc}')
		}
		rc = eg2_gpu_attn_bidir_f32(d_q, d_k, d_v, d_mask, d_attn_out, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, win, attn_scale, st)
		if rc != 0 {
			return error('layer ${l} attn_bidir failed: rc=${rc}')
		}
		rc = eg2_gpu_gemm_f32(d_attn_out, lw.d_o_proj, d_normed, seq_len, q_dim, cfg.hidden_dim, st)
		if rc != 0 {
			return error('layer ${l} o_proj failed: rc=${rc}')
		}
		rc = eg2_gpu_rmsnorm_res_scale_f32(d_normed, lw.d_post_attention_layernorm, d_hidden, seq_len, cfg.hidden_dim, eps, f32(1.0), st)
		if rc != 0 {
			return error('layer ${l} post_attn_norm failed: rc=${rc}')
		}
		rc = eg2_gpu_rmsnorm_f32(d_hidden, lw.d_pre_feedforward_layernorm, d_normed, seq_len, cfg.hidden_dim, eps, st)
		if rc != 0 {
			return error('layer ${l} pre_ffn_norm failed: rc=${rc}')
		}
		rc = eg2_gpu_gemm_f32(d_normed, lw.d_gate_proj, d_q, seq_len, cfg.hidden_dim, cfg.inter_dim, st)
		if rc != 0 {
			return error('layer ${l} gate_proj failed: rc=${rc}')
		}
		rc = eg2_gpu_gemm_f32(d_normed, lw.d_up_proj, d_attn_out, seq_len, cfg.hidden_dim, cfg.inter_dim, st)
		if rc != 0 {
			return error('layer ${l} up_proj failed: rc=${rc}')
		}
		rc = eg2_gpu_geglu_tanh_f32(d_q, d_attn_out, d_act, seq_len * cfg.inter_dim, st)
		if rc != 0 {
			return error('layer ${l} geglu failed: rc=${rc}')
		}
		rc = eg2_gpu_gemm_f32(d_act, lw.d_down_proj, d_normed, seq_len, cfg.inter_dim, cfg.hidden_dim, st)
		if rc != 0 {
			return error('layer ${l} down_proj failed: rc=${rc}')
		}
		rc = eg2_gpu_rmsnorm_res_scale_f32(d_normed, lw.d_post_feedforward_layernorm, d_hidden, seq_len, cfg.hidden_dim, eps, lw.layer_scalar, st)
		if rc != 0 {
			return error('layer ${l} post_ffn_norm failed: rc=${rc}')
		}
	}

	// Final RMSNorm + masked mean-pool + projection + L2 norm.
	rc = eg2_gpu_rmsnorm_f32(d_hidden, m.d_final_norm, d_hidden, seq_len, cfg.hidden_dim, eps, st)
	if rc != 0 {
		return error('final_norm failed: rc=${rc}')
	}
	rc = eg2_gpu_mean_pool_l2_f32(d_hidden, d_mask, m.d_embedding_projection, d_out, seq_len, cfg.hidden_dim, cfg.out_dim, st)
	if rc != 0 {
		return error('mean_pool_l2 failed: rc=${rc}')
	}

	mut h_hidden := []f32{len: seq_len * cfg.hidden_dim}
	mut h_out := []f32{len: cfg.out_dim}
	rc = cuda.memcpy_async(h_hidden.data, d_hidden, hidden_bytes, cuda.cuda_memcpy_device_to_host, st)
	if rc != 0 {
		return error('D2H hidden failed: rc=${rc}')
	}
	rc = cuda.memcpy_async(h_out.data, d_out, out_bytes, cuda.cuda_memcpy_device_to_host, st)
	if rc != 0 {
		return error('D2H out failed: rc=${rc}')
	}
	rc = cuda.stream_synchronize(st)
	if rc != 0 {
		return error('stream_synchronize failed: rc=${rc}')
	}
	return h_hidden, h_out
}

fn eg2_test_l2_norm_f32(v []f32) f64 {
	mut sq := f64(0.0)
	for x in v {
		sq += f64(x) * f64(x)
	}
	return math.sqrt(sq)
}

fn eg2_test_max_abs_err_f32_f64(a []f32, b []f64) f64 {
	assert a.len == b.len
	mut mx := f64(0.0)
	for i := 0; i < a.len; i++ {
		d := math.abs(f64(a[i]) - b[i])
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn eg2_test_max_abs_err_f32_f32(a []f32, b []f32) f64 {
	assert a.len == b.len
	mut mx := f64(0.0)
	for i := 0; i < a.len; i++ {
		d := math.abs(f64(a[i]) - f64(b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

// ============================================================================
// Test 1: Sliding-Window (w=4) vs Full Bidirectional Attention + Pad Isolation
// ============================================================================

fn test_eg2_gpu_sliding_window_vs_full_attention_and_pad_isolation() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	mut m := build_tiny_2layer_eg2_gpu_model() or { panic(err) }
	defer {
		m.free()
	}

	// seq_len=12: tokens 0..8 valid (len 9 > 2*w+1 = 9), tokens 9..11 padded (mask=0).
	seq_len := 12
	valid_len := 9
	ids := [u32(2), 5, 11, 17, 23, 29, 31, 37, 41, 0, 0, 0]
	mask := [u8(1), 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]

	base_hidden := m.build_input_hidden(ids)

	// 1a. Layer 0 only (sliding-window w=4) vs independent FP64 CPU reference.
	gpu_h_l0, gpu_emb_l0 := m.forward_gpu_from_hidden(base_hidden, mask, seq_len, 1, 4) or {
		panic(err)
	}
	ref_h_l0, ref_emb_l0 := m.forward_cpu_f64_from_hidden(base_hidden, mask, seq_len, 1, 4)
	valid_elems := valid_len * m.cfg.hidden_dim
	err_l0_h := eg2_test_max_abs_err_f32_f64(gpu_h_l0[..valid_elems], ref_h_l0[..valid_elems])
	err_l0_e := eg2_test_max_abs_err_f32_f64(gpu_emb_l0, ref_emb_l0)
	assert err_l0_h < 1e-4, 'Layer 0 sliding-window hidden max_abs_err=${err_l0_h}'
	assert err_l0_e < 1e-4, 'Layer 0 sliding-window emb max_abs_err=${err_l0_e}'

	// 1b. Locality proof: perturb token 8 (distance 8 > w=4 from token 0).
	// Under w=4 sliding window, token 0 MUST be bit-exact unaffected; under w=0 full
	// bidirectional attention, token 0 MUST change significantly.
	mut perturbed_hidden := base_hidden.clone()
	for h := 0; h < m.cfg.hidden_dim; h++ {
		perturbed_hidden[8 * m.cfg.hidden_dim + h] += f32(25.0) * (if h % 2 == 0 {
			f32(1.0)
		} else {
			f32(-1.0)
		})
	}
	gpu_h_l0_pert_win, _ := m.forward_gpu_from_hidden(perturbed_hidden, mask, seq_len, 1, 4) or {
		panic(err)
	}
	// Token 0 slice [0..hidden_dim] must be bit-exact identical under w=4!
	for h := 0; h < m.cfg.hidden_dim; h++ {
		assert math.f32_bits(gpu_h_l0[h]) == math.f32_bits(gpu_h_l0_pert_win[h]), 'w=4 sliding window leaked distant token 8 into token 0 at dim ${h}'
	}

	// Under full bidirectional attention (w=0), token 0 MUST attend to token 8 and change.
	gpu_h_l0_full_base, _ := m.forward_gpu_from_hidden(base_hidden, mask, seq_len, 1, 0) or {
		panic(err)
	}
	gpu_h_l0_full_pert, _ := m.forward_gpu_from_hidden(perturbed_hidden, mask, seq_len, 1, 0) or {
		panic(err)
	}
	full_delta_tok0 := eg2_test_max_abs_err_f32_f32(gpu_h_l0_full_base[..m.cfg.hidden_dim], gpu_h_l0_full_pert[..m.cfg.hidden_dim])
	assert full_delta_tok0 > 1e-3, 'full bidirectional attention failed to attend from token 0 to token 8 (delta=${full_delta_tok0})'

	// 1c. Full 2-layer GPU model (Layer 0 w=4 + Layer 1 full bidirectional w=0) vs FP64 CPU ref.
	gpu_h_2l, gpu_emb_2l := m.forward_gpu_from_hidden(base_hidden, mask, seq_len, 2, -1) or {
		panic(err)
	}
	ref_h_2l, ref_emb_2l := m.forward_cpu_f64_from_hidden(base_hidden, mask, seq_len, 2, -1)
	err_2l_h := eg2_test_max_abs_err_f32_f64(gpu_h_2l[..valid_elems], ref_h_2l[..valid_elems])
	err_2l_e := eg2_test_max_abs_err_f32_f64(gpu_emb_2l, ref_emb_2l)
	assert err_2l_h < 1e-4, '2-layer GPU hidden max_abs_err=${err_2l_h}'
	assert err_2l_e < 1e-4, '2-layer GPU emb max_abs_err=${err_2l_e}'

	// 1d. Adversarial pad-token poisoning: inject massive values (+5000 / -5000) into
	// masked-out pad positions [9, 10, 11]. Valid token hidden states AND final embedding
	// MUST show ZERO leakage (bit-exact match vs clean pad positions).
	mut poisoned_hidden := base_hidden.clone()
	for t := valid_len; t < seq_len; t++ {
		for h := 0; h < m.cfg.hidden_dim; h++ {
			poisoned_hidden[t * m.cfg.hidden_dim + h] = if (t + h) % 2 == 0 {
				f32(5000.0)
			} else {
				f32(-5000.0)
			}
		}
	}
	gpu_h_poison, gpu_emb_poison := m.forward_gpu_from_hidden(poisoned_hidden, mask, seq_len, 2, -1) or {
		panic(err)
	}
	pad_leak_h := eg2_test_max_abs_err_f32_f32(gpu_h_2l[..valid_elems], gpu_h_poison[..valid_elems])
	pad_leak_e := eg2_test_max_abs_err_f32_f32(gpu_emb_2l, gpu_emb_poison)
	assert pad_leak_h < 1e-6, 'padded token values leaked into valid hidden states: max_diff=${pad_leak_h}'
	assert pad_leak_e < 1e-6, 'padded token values leaked into final embedding: max_diff=${pad_leak_e}'
	for i := 0; i < valid_elems; i++ {
		assert math.f32_bits(gpu_h_2l[i]) == math.f32_bits(gpu_h_poison[i]), 'valid hidden[${i}] not bit-exact under pad poisoning'
	}
	for i := 0; i < gpu_emb_2l.len; i++ {
		assert math.f32_bits(gpu_emb_2l[i]) == math.f32_bits(gpu_emb_poison[i]), 'embedding[${i}] not bit-exact under pad poisoning'
	}
}

// ============================================================================
// Test 2: Masked Mean-Pooling + Projection + L2 Unit-Norm
// ============================================================================

fn test_eg2_gpu_masked_mean_pool_projection_and_l2_norm() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	mut m := build_tiny_2layer_eg2_gpu_model() or { panic(err) }
	defer {
		m.free()
	}

	seq_len := 10
	masks := [
		[u8(1), 1, 1, 1, 1, 0, 0, 0, 0, 0], // prefix valid
		[u8(0), 1, 0, 1, 1, 0, 1, 0, 0, 1], // interspersed valid/pad
		[u8(0), 0, 0, 1, 0, 0, 0, 0, 0, 0], // single valid token
	]

	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	st := sp.compute

	hidden_bytes := u64(seq_len * m.cfg.hidden_dim) * 4
	mask_bytes := u64(seq_len)
	out_bytes := u64(m.cfg.out_dim) * 4

	mut tmp_allocs := []voidptr{}
	defer {
		eg2_test_free_allocs(tmp_allocs)
	}
	d_hidden := cuda.malloc_device(hidden_bytes) or { panic(err) }
	tmp_allocs << d_hidden
	d_mask := cuda.malloc_device(mask_bytes) or { panic(err) }
	tmp_allocs << d_mask
	d_out := cuda.malloc_device(out_bytes) or { panic(err) }
	tmp_allocs << d_out

	base_h := eg2_test_det_f32(seq_len * m.cfg.hidden_dim, 777, 1.2, 0.1)

	for ci, mask in masks {
		// Poison all masked-out rows with huge values to verify pooler ignores them completely.
		mut poisoned_h := base_h.clone()
		mut ref_h := []f64{len: poisoned_h.len}
		for t := 0; t < seq_len; t++ {
			for h := 0; h < m.cfg.hidden_dim; h++ {
				idx := t * m.cfg.hidden_dim + h
				if mask[t] == 0 {
					poisoned_h[idx] = f32(1e5) * (if h % 2 == 0 { f32(1.0) } else { f32(-1.0) })
				}
				ref_h[idx] = f64(poisoned_h[idx])
			}
		}

		assert cuda.memcpy_async(d_hidden, poisoned_h.data, hidden_bytes, cuda.cuda_memcpy_host_to_device, st) == 0
		assert cuda.memcpy_async(d_mask, mask.data, mask_bytes, cuda.cuda_memcpy_host_to_device, st) == 0
		assert eg2_gpu_mean_pool_l2_f32(d_hidden, d_mask, m.d_embedding_projection, d_out, seq_len, m.cfg.hidden_dim, m.cfg.out_dim, st) == 0

		mut gpu_out := []f32{len: m.cfg.out_dim}
		assert cuda.memcpy_async(gpu_out.data, d_out, out_bytes, cuda.cuda_memcpy_device_to_host, st) == 0
		assert cuda.stream_synchronize(st) == 0

		ref_out := eg2_ref_mean_pool_l2_f64(ref_h, mask, m.embedding_projection, seq_len, m.cfg.hidden_dim, m.cfg.out_dim)
		err := eg2_test_max_abs_err_f32_f64(gpu_out, ref_out)
		norm := eg2_test_l2_norm_f32(gpu_out)

		assert err < 1e-4, 'case ${ci}: mean_pool_l2 max_abs_err=${err}'
		assert math.abs(norm - 1.0) < 1e-4, 'case ${ci}: L2 norm=${norm} != 1.0'
	}
}

// ============================================================================
// Test 3: Matryoshka Truncation (128 -> 64 and Engine 768 -> 512/256/128) + Renorm
// ============================================================================

fn test_eg2_gpu_matryoshka_truncation_and_renorm() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	mut m := build_tiny_2layer_eg2_gpu_model() or { panic(err) }
	defer {
		m.free()
	}

	ids := [u32(2), 9, 14, 21, 33, 47, 1]
	mask := []u8{len: ids.len, init: u8(1)}
	init_h := m.build_input_hidden(ids)

	_, gpu_emb128 := m.forward_gpu_from_hidden(init_h, mask, ids.len, 2, -1) or { panic(err) }
	_, ref_emb128 := m.forward_cpu_f64_from_hidden(init_h, mask, ids.len, 2, -1)

	assert gpu_emb128.len == 128
	assert math.abs(eg2_test_l2_norm_f32(gpu_emb128) - 1.0) < 1e-4

	// Verify raw truncated prefix (before renorm) has norm strictly < 1.0 so renorm is non-trivial.
	raw_prefix64_norm := eg2_test_l2_norm_f32(gpu_emb128[..64])
	assert raw_prefix64_norm < 0.99, 'raw 64-dim prefix unexpectedly already unit norm: ${raw_prefix64_norm}'

	// Matryoshka truncation dim=128 -> 64 + L2 re-normalization.
	gpu_mrl64 := eg2_mrl_truncate_norm_any_f32(gpu_emb128, 64)
	ref_mrl64 := eg2_ref_mrl_truncate_norm_f64(ref_emb128, 64)
	assert gpu_mrl64.len == 64
	norm64 := eg2_test_l2_norm_f32(gpu_mrl64)
	err64 := eg2_test_max_abs_err_f32_f64(gpu_mrl64, ref_mrl64)
	assert math.abs(norm64 - 1.0) < 1e-4, 'MRL 128->64 norm=${norm64} != 1.0'
	assert err64 < 1e-4, 'MRL 128->64 max_abs_err=${err64}'

	// Also verify production eg2_mrl_truncate_and_norm across all official EG2 MRL dims
	// (768 -> 512, 256, 128) and error rejection for unsupported dims.
	emb768_raw := eg2_test_det_f32(eg2_embedding_dim, 909, 0.5, 0.0)
	emb768 := eg2_mrl_truncate_and_norm(emb768_raw, 768) or { panic(err) }
	assert math.abs(eg2_test_l2_norm_f32(emb768) - 1.0) < 1e-4

	mut emb768_f64 := []f64{len: eg2_embedding_dim}
	for i := 0; i < eg2_embedding_dim; i++ {
		emb768_f64[i] = f64(emb768[i])
	}
	for target_dim in [512, 256, 128] {
		got := eg2_mrl_truncate_and_norm(emb768, target_dim) or { panic(err) }
		ref := eg2_ref_mrl_truncate_norm_f64(emb768_f64, target_dim)
		assert got.len == target_dim
		assert math.abs(eg2_test_l2_norm_f32(got) - 1.0) < 1e-4
		assert eg2_test_max_abs_err_f32_f64(got, ref) < 1e-5
	}

	// Unsupported MRL dim must fail cleanly.
	mut rejected := false
	_ := eg2_mrl_truncate_and_norm(emb768, 64) or {
		rejected = true
		[]f32{}
	}
	assert rejected, 'eg2_mrl_truncate_and_norm should reject unsupported dim=64'
}

// ============================================================================
// Test 4: Variable-Length Padded Batch (bsz=3, lengths [3, 7, 5] padded to 7)
//         vs 3 Single-Sequence Unpadded Runs
// ============================================================================

fn test_eg2_gpu_variable_length_padded_batch_vs_single_seq() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	mut m := build_tiny_2layer_eg2_gpu_model() or { panic(err) }
	defer {
		m.free()
	}

	seqs := [
		[u32(2), 7, 1],                         // len 3
		[u32(2), 13, 19, 25, 31, 42, 1],        // len 7
		[u32(2), 4, 18, 55, 1],                 // len 5
	]
	max_len := 7

	for b, seq in seqs {
		seq_len := seq.len

		// Unpadded single-sequence GPU run (exact length, all-1 mask).
		single_mask := []u8{len: seq_len, init: u8(1)}
		single_hidden := m.build_input_hidden(seq)
		_, gpu_single := m.forward_gpu_from_hidden(single_hidden, single_mask, seq_len, 2, -1) or {
			panic(err)
		}

		// Padded batch-slot GPU run (padded to max_len=7 with adversarial pad tokens
		// and poisoned pad embeddings at t >= seq_len, mask[t] = 0).
		mut padded_ids := []u32{len: max_len, init: u32(63)}
		mut padded_mask := []u8{len: max_len, init: u8(0)}
		for t := 0; t < seq_len; t++ {
			padded_ids[t] = seq[t]
			padded_mask[t] = u8(1)
		}
		mut padded_hidden := m.build_input_hidden(padded_ids)
		for t := seq_len; t < max_len; t++ {
			for h := 0; h < m.cfg.hidden_dim; h++ {
				padded_hidden[t * m.cfg.hidden_dim + h] = f32(2500.0) * (if (b + t + h) % 2 == 0 {
					f32(1.0)
				} else {
					f32(-1.0)
				})
			}
		}

		_, gpu_padded := m.forward_gpu_from_hidden(padded_hidden, padded_mask, max_len, 2, -1) or {
			panic(err)
		}
		_, ref_single := m.forward_cpu_f64_from_hidden(single_hidden, single_mask, seq_len, 2, -1)

		batch_vs_single_err := eg2_test_max_abs_err_f32_f32(gpu_padded, gpu_single)
		padded_vs_ref_err := eg2_test_max_abs_err_f32_f64(gpu_padded, ref_single)
		norm_padded := eg2_test_l2_norm_f32(gpu_padded)
		norm_single := eg2_test_l2_norm_f32(gpu_single)

		assert batch_vs_single_err < 1e-4, 'batch[${b}] (len=${seq_len}, pad=${max_len}) vs single max_abs_err=${batch_vs_single_err}'
		assert padded_vs_ref_err < 1e-4, 'batch[${b}] vs FP64 CPU ref max_abs_err=${padded_vs_ref_err}'
		assert math.abs(norm_padded - 1.0) < 1e-4, 'batch[${b}] padded L2 norm=${norm_padded}'
		assert math.abs(norm_single - 1.0) < 1e-4, 'batch[${b}] single L2 norm=${norm_single}'
	}
}

// ============================================================================
// Test 5: 5-Run Bit-Exact GPU Repeatability + Production EmbeddingGemma2Engine
// ============================================================================

fn build_tiny_production_eg2_engine() EmbeddingGemma2Engine {
	pieces := [
		tokenizer.UnigramPiece{token: '<pad>', score: 0.0},
		tokenizer.UnigramPiece{token: '<eos>', score: 0.0},
		tokenizer.UnigramPiece{token: '<bos>', score: 0.0},
		tokenizer.UnigramPiece{token: '<unk>', score: 0.0},
		tokenizer.UnigramPiece{token: '\u2581hello', score: -1.0},
		tokenizer.UnigramPiece{token: '\u2581world', score: -1.0},
		tokenizer.UnigramPiece{token: '\u2581gpu', score: -1.0},
		tokenizer.UnigramPiece{token: '\u2581test', score: -1.0},
		tokenizer.UnigramPiece{token: '\u2581embedding', score: -1.0},
		tokenizer.UnigramPiece{token: '\u2581gemma', score: -1.0},
	]
	tok := tokenizer.new_unigram_tokenizer_from_pieces(pieces)
	vocab := 16

	mut layers := []Eg2LayerWeights{cap: 2}
	for l := 0; l < 2; l++ {
		hdim := eg2_head_dim(l)
		n_kv := eg2_num_kv_heads(l)
		q_dim := 4 * hdim
		kv_dim := n_kv * hdim
		s := 300 + l * 41
		layers << Eg2LayerWeights{
			input_layernorm:            eg2_test_det_f32(eg2_hidden_size, s + 1, 0.05, 0.0)
			post_attention_layernorm:   eg2_test_det_f32(eg2_hidden_size, s + 2, 0.05, 0.0)
			pre_feedforward_layernorm:  eg2_test_det_f32(eg2_hidden_size, s + 3, 0.05, 0.0)
			post_feedforward_layernorm: eg2_test_det_f32(eg2_hidden_size, s + 4, 0.05, 0.0)
			q_norm:                     eg2_test_det_f32(hdim, s + 5, 0.05, 0.0)
			k_norm:                     eg2_test_det_f32(hdim, s + 6, 0.05, 0.0)
			q_proj:                     eg2_test_det_f32(q_dim * eg2_hidden_size, s + 7, 0.04, 0.0)
			k_proj:                     eg2_test_det_f32(kv_dim * eg2_hidden_size, s + 8, 0.04, 0.0)
			v_proj:                     eg2_test_det_f32(kv_dim * eg2_hidden_size, s + 9, 0.04, 0.0)
			o_proj:                     eg2_test_det_f32(eg2_hidden_size * q_dim, s + 10, 0.04, 0.0)
			gate_proj:                  eg2_test_det_f32(eg2_intermediate * eg2_hidden_size, s + 11, 0.04, 0.0)
			up_proj:                    eg2_test_det_f32(eg2_intermediate * eg2_hidden_size, s + 12, 0.04, 0.0)
			down_proj:                  eg2_test_det_f32(eg2_hidden_size * eg2_intermediate, s + 13, 0.04, 0.0)
			layer_scalar:               if l == 0 { f32(0.9) } else { f32(1.1) }
		}
	}

	return EmbeddingGemma2Engine{
		model_dir:            'synthetic_test'
		tok:                  tok
		embed_tokens:         eg2_test_det_f32(vocab * eg2_hidden_size, 201, 0.12, 0.0)
		final_norm:           eg2_test_det_f32(eg2_hidden_size, 202, 0.05, 0.0)
		embedding_projection: eg2_test_det_f32(eg2_embedding_dim * eg2_hidden_size, 203, 0.05, 0.0)
		layers:               layers
	}
}

fn test_eg2_gpu_5run_bit_exact_repeatability() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	// Part A: 5-run bit-exact repeatability on the tiny 2-layer GPU model (w=4 + full).
	mut m := build_tiny_2layer_eg2_gpu_model() or { panic(err) }
	defer {
		m.free()
	}

	ids := [u32(2), 8, 15, 22, 34, 49, 1, 0, 0]
	mask := [u8(1), 1, 1, 1, 1, 1, 1, 0, 0]
	init_h := m.build_input_hidden(ids)

	h0, emb0 := m.forward_gpu_from_hidden(init_h, mask, ids.len, 2, -1) or { panic(err) }
	assert math.abs(eg2_test_l2_norm_f32(emb0) - 1.0) < 1e-4

	for run := 1; run < 5; run++ {
		hr, embr := m.forward_gpu_from_hidden(init_h, mask, ids.len, 2, -1) or { panic(err) }
		for i := 0; i < h0.len; i++ {
			assert math.f32_bits(hr[i]) == math.f32_bits(h0[i]), 'tiny 2-layer GPU hidden[${i}] drifted on run ${run}'
		}
		for i := 0; i < emb0.len; i++ {
			assert math.f32_bits(embr[i]) == math.f32_bits(emb0[i]), 'tiny 2-layer GPU emb[${i}] drifted on run ${run}'
		}
	}

	// Part B: End-to-end production EmbeddingGemma2Engine GPU vs CPU parity + 5-run bit-exact repeatability.
	mut eng := build_tiny_production_eg2_engine()
	texts := ['hello world', 'gpu test embedding gemma']

	// Capture CPU reference before GPU upload releases duplicate CPU layer weights.
	cpu_out_768 := eng.encode_embeddings_cpu(texts, 768) or { panic(err) }
	cpu_out_128 := eng.encode_embeddings_cpu(texts, 128) or { panic(err) }

	eg2_upload_weights_gpu(mut eng)
	defer {
		eng.free_gpu()
	}
	assert eng.gpu_ready, 'EmbeddingGemma2Engine failed to initialize GPU weight slab'

	gpu_run0_768 := eng.encode_embeddings(texts, 768) or { panic(err) }
	gpu_run0_128 := eng.encode_embeddings(texts, 128) or { panic(err) }

	assert gpu_run0_768.len == texts.len
	for b := 0; b < texts.len; b++ {
		err768 := eg2_test_max_abs_err_f32_f32(gpu_run0_768[b], cpu_out_768[b])
		err128 := eg2_test_max_abs_err_f32_f32(gpu_run0_128[b], cpu_out_128[b])
		assert err768 < 1e-4, 'EmbeddingGemma2Engine text[${b}] 768-dim GPU vs CPU err=${err768}'
		assert err128 < 1e-4, 'EmbeddingGemma2Engine text[${b}] 128-dim MRL GPU vs CPU err=${err128}'
		assert math.abs(eg2_test_l2_norm_f32(gpu_run0_768[b]) - 1.0) < 1e-4
		assert math.abs(eg2_test_l2_norm_f32(gpu_run0_128[b]) - 1.0) < 1e-4
	}

	// 5-run bit-exact repeatability on EmbeddingGemma2Engine.encode_embeddings.
	for run := 1; run < 5; run++ {
		gpu_run_r := eng.encode_embeddings(texts, 768) or { panic(err) }
		for b := 0; b < texts.len; b++ {
			for i := 0; i < gpu_run0_768[b].len; i++ {
				assert math.f32_bits(gpu_run_r[b][i]) == math.f32_bits(gpu_run0_768[b][i]), 'EmbeddingGemma2Engine text[${b}][${i}] drifted on run ${run}'
			}
		}
	}
}

fn test_eg2_gpu_pooling_last_vs_mean_and_bf16_embed_and_exl3() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	// 1. pooling_mode == 'last' GPU == CPU parity and differs from 'mean' on multi-token inputs.
	mut eng := build_tiny_production_eg2_engine()
	texts := ['hello world', 'gpu test embedding gemma']
	eng.pooling_mode = 'mean'
	cpu_mean := eng.encode_embeddings_cpu(texts, 768) or { panic(err) }
	eng.pooling_mode = 'last'
	cpu_last := eng.encode_embeddings_cpu(texts, 768) or { panic(err) }

	// Also verify BF16 compact embed_tokens_bf16 matches FP32 embed_tokens lookup.
	mut bf16_tbl := []u16{len: eng.embed_tokens.len}
	for i, v in eng.embed_tokens {
		bf16_tbl[i] = u16(math.f32_bits(v) >> 16)
	}
	eng.embed_tokens_bf16 = bf16_tbl
	eng.embed_tokens = []f32{}

	eg2_upload_weights_gpu(mut eng)
	defer {
		eng.free_gpu()
	}
	assert eng.gpu_ready

	eng.pooling_mode = 'last'
	gpu_last := eng.encode_embeddings(texts, 768) or { panic(err) }
	eng.pooling_mode = 'mean'
	gpu_mean := eng.encode_embeddings(texts, 768) or { panic(err) }

	for b := 0; b < texts.len; b++ {
		err_last := eg2_test_max_abs_err_f32_f32(gpu_last[b], cpu_last[b])
		err_mean := eg2_test_max_abs_err_f32_f32(gpu_mean[b], cpu_mean[b])
		assert err_last < 5e-3, 'text[${b}] last-pool BF16 GPU vs CPU err=${err_last}'
		assert err_mean < 5e-3, 'text[${b}] mean-pool BF16 GPU vs CPU err=${err_mean}'
		diff_ml := eg2_test_max_abs_err_f32_f32(gpu_last[b], gpu_mean[b])
		assert diff_ml > 1e-4, 'text[${b}] last-pool and mean-pool must differ on multi-token input'
		assert math.abs(eg2_test_l2_norm_f32(gpu_last[b]) - 1.0) < 1e-4
	}

	// 2. Eg2Exl3Linear GPU dequant+GEMM path: replace layer 0 q_proj with synthetic EXL3 trellis,
	// dequantize to dense FP32 once on GPU, and verify EXL3 engine == dense FP32 engine bit-closely.
	k_dim := eg2_hidden_size
	n_dim := 4 * eg2_head_dim(0) // 1024
	bpw := 5
	tiles := (k_dim / 16) * (n_dim / 16)
	mut trellis := []u8{len: tiles * 32 * bpw}
	mut rng := u32(0x13579BDF)
	for i := 0; i < trellis.len; i++ {
		rng ^= rng << 13
		rng ^= rng >> 17
		rng ^= rng << 5
		trellis[i] = u8(rng & 0xFF)
	}
	// Unit half scales (0x3C00 = 1.0f16)
	mut suh := []u8{len: k_dim * 2}
	for i := 0; i < k_dim; i++ {
		suh[i * 2] = 0x00
		suh[i * 2 + 1] = 0x3C
	}
	mut svh := []u8{len: n_dim * 2}
	for i := 0; i < n_dim; i++ {
		svh[i * 2] = 0x00
		svh[i * 2 + 1] = 0x3C
	}

	mut eng_exl3 := build_tiny_production_eg2_engine()
	eng_exl3.layers[0].q_proj = []f32{}
	eng_exl3.layers[0].exl3_q_proj = Eg2Exl3Linear{
		trellis: trellis.clone()
		suh:     suh.clone()
		svh:     svh.clone()
		k_dim:   k_dim
		n_dim:   n_dim
		bpw:     bpw
		cb:      0
	}
	eg2_upload_weights_gpu(mut eng_exl3)
	defer {
		eng_exl3.free_gpu()
	}
	assert eng_exl3.gpu_ready && eng_exl3.layers[0].exl3_q_proj.has_gpu()

	// Dequantize the same EXL3 matrix on GPU into host FP32 to build the exact dense reference engine.
	d_ref_w := cuda.malloc_device(u64(n_dim) * u64(k_dim) * 4) or { panic(err) }
	defer {
		cuda.free_device(d_ref_w)
	}
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	rc_dq := cuda.eg2_dequant_exl3_had_f32(eng_exl3.layers[0].exl3_q_proj.d_trellis,
		eng_exl3.layers[0].exl3_q_proj.d_suh, eng_exl3.layers[0].exl3_q_proj.d_svh,
		d_ref_w, k_dim, n_dim, bpw, 0, sp.compute)
	assert rc_dq == 0
	mut dense_q := []f32{len: n_dim * k_dim}
	assert sp.dma_d2h_sync(dense_q.data, d_ref_w, u64(dense_q.len) * 4) == 0

	mut eng_dense := build_tiny_production_eg2_engine()
	eng_dense.layers[0].q_proj = dense_q
	eg2_upload_weights_gpu(mut eng_dense)
	defer {
		eng_dense.free_gpu()
	}

	out_exl3 := eng_exl3.encode_embeddings(texts, 768) or { panic(err) }
	out_dense := eng_dense.encode_embeddings(texts, 768) or { panic(err) }
	for b := 0; b < texts.len; b++ {
		err_ex := eg2_test_max_abs_err_f32_f32(out_exl3[b], out_dense[b])
		assert err_ex < 1e-5, 'EXL3 vs dense EG2 text[${b}] max_err=${err_ex}'
	}
}

fn test_eg2_exl3_codebook_marker_detection() {
	// Verify eg2_try_load_exl3_linear detects cb=0 (none), cb=1 (.mcg), and cb=2 (.mul1).
	tmp := os.join_path(os.temp_dir(), 'es_test_eg2_cb_detect.bin')
	trellis_bytes := 64 * 32 * 5 // 128x128 @ 5bpw = 64 tiles * 32B * 5 = 10240 B
	os.write_file(tmp, []u8{len: trellis_bytes}.bytestr()) or { panic(err) }
	defer {
		os.rm(tmp) or {}
	}
	base_loc := loader_manifest.TensorLoc{
		shard_path:  tmp
		data_offset: 0
		meta:        loader_manifest.TensorMeta{
			dtype:  'I16'
			offset: 0
			length: u64(trellis_bytes)
		}
	}
	marker_loc := loader_manifest.TensorLoc{
		shard_path:  tmp
		data_offset: 0
		meta:        loader_manifest.TensorMeta{
			dtype:  'I32'
			offset: 0
			length: 4
		}
	}
	mut idx := map[string]loader_manifest.TensorLoc{}
	idx['language_model.layers.0.self_attn.q_proj.trellis'] = base_loc
	idx['language_model.layers.0.self_attn.k_proj.trellis'] = base_loc
	idx['language_model.layers.0.self_attn.k_proj.mcg'] = marker_loc
	idx['language_model.layers.0.self_attn.v_proj.trellis'] = base_loc
	idx['language_model.layers.0.self_attn.v_proj.mul1'] = marker_loc
	manifest := loader_manifest.ModelManifest{
		tensor_index: idx
	}
	q := eg2_try_load_exl3_linear(&manifest, 'layers.0.self_attn.q_proj', 128, 128) or { panic('q none') }
	k := eg2_try_load_exl3_linear(&manifest, 'layers.0.self_attn.k_proj', 128, 128) or { panic('k none') }
	v := eg2_try_load_exl3_linear(&manifest, 'layers.0.self_attn.v_proj', 128, 128) or { panic('v none') }
	assert q.cb == 0 && q.bpw == 5
	assert k.cb == 1 && k.bpw == 5
	assert v.cb == 2 && v.bpw == 5
}

fn test_eg2_invalidate_captured_before_free_zero_sync_failures() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut rt := Eg2GpuRuntime{
		streams:      cuda.new_stream_pair()
		streams_init: true
	}
	defer {
		rt.streams.destroy()
	}
	assert rt.streams.compute != unsafe { nil }
	assert rt.streams.aux != unsafe { nil }
	assert rt.streams.dma != unsafe { nil }
	rt.invalidate_captured_before_free()
	assert rt.sync_failures == 0, 'expected zero stream_synchronize failures, got ${rt.sync_failures}'
}
