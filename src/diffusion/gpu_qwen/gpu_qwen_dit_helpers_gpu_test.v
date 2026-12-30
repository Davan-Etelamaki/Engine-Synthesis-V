// Scope: GPU tests for qwen_dit_hash_bf16_device and H266 FA3 FP8 USE_FWHT=true enforcement.
// Targets: nil/empty hash guards, CPU FNV-1a parity, and FA3 FP8 FWHT outlier accuracy + dispatch parity.
// Invariants: exact hash match; USE_FWHT=true beats unrotated FP8 on outliers; caller false still runs FWHT.
module gpu_qwen

import cuda
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.gpu_weights
import math
import tokenizer

fn qdh_cpu_fnv1a64(bytes []u8) u64 {
	mut h := u64(14695981039346656037)
	for b in bytes {
		h ^= u64(b)
		h *= u64(1099511628211)
	}
	return h
}

fn test_qwen_dit_hash_bf16_device_parity_and_guards() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		cuda.stream_destroy(stream)
	}

	// Nil pointer and zero-byte inputs must fail fast.
	mut caught := false
	_ = gpu_weights.qwen_dit_hash_bf16_device(unsafe { nil }, 16, stream) or {
		caught = true
		u64(0)
	}
	assert caught, 'nil ptr must fail'

	buf_a := [u8(0x3c), 0x00, 0x3f, 0x80, 0xbe, 0x40, 0x41, 0x20, 0x01, 0x02, 0x03, 0x04, 0x05,
		0x06, 0x07, 0x08]
	buf_b := [u8(0x3c), 0x00, 0x3f, 0x80, 0xbe, 0x40, 0x41, 0x20, 0x01, 0x02, 0x03, 0x04, 0x05,
		0x06, 0x07, 0x09]
	d_a := cuda.malloc_device(u64(buf_a.len)) or { panic(err) }
	d_b := cuda.malloc_device(u64(buf_b.len)) or { panic(err) }
	defer {
		cuda.free_device(d_a)
		cuda.free_device(d_b)
	}

	caught = false
	_ = gpu_weights.qwen_dit_hash_bf16_device(d_a, 0, stream) or {
		caught = true
		u64(0)
	}
	assert caught, 'zero bytes must fail'

	assert cuda.memcpy_sync(d_a, unsafe { voidptr(buf_a.data) }, u64(buf_a.len), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_b, unsafe { voidptr(buf_b.data) }, u64(buf_b.len), cuda.cuda_memcpy_host_to_device) == 0

	h_a := gpu_weights.qwen_dit_hash_bf16_device(d_a, u64(buf_a.len), stream) or { panic(err) }
	h_b := gpu_weights.qwen_dit_hash_bf16_device(d_b, u64(buf_b.len), stream) or { panic(err) }
	assert h_a == qdh_cpu_fnv1a64(buf_a)
	assert h_b == qdh_cpu_fnv1a64(buf_b)
	assert h_a != h_b

	// NaN/Inf bit patterns must hash as raw bytes identically to the CPU oracle.
	buf_nan := [u8(0x7f), 0xc0, 0x00, 0x00, 0x7f, 0x80, 0x00, 0x00]
	d_nan := cuda.malloc_device(u64(buf_nan.len)) or { panic(err) }
	defer {
		cuda.free_device(d_nan)
	}
	assert cuda.memcpy_sync(d_nan, unsafe { voidptr(buf_nan.data) }, u64(buf_nan.len), cuda.cuda_memcpy_host_to_device) == 0
	h_nan := gpu_weights.qwen_dit_hash_bf16_device(d_nan, u64(buf_nan.len), stream) or { panic(err) }
	assert h_nan == qdh_cpu_fnv1a64(buf_nan), 'NaN/Inf bit-pattern hash mismatch: got=0x${h_nan:x}'
}

fn test_gpu_qwen_wave5_pub_fn_coverage() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	qwen_dit_checked_ok(0, 'ok') or { panic(err) }
	if _ := qwen_dit_checked_ok(1, 'err') {
		assert false, 'non-zero rc must fail qwen_dit_checked_ok'
	}
	if _ := qwen_dit_alloc_bf16(0) {
		assert false, 'zero alloc must fail qwen_dit_alloc_bf16'
	}
	d_ptr := qwen_dit_alloc_bf16(16) or { panic(err) }
	defer {
		cuda.free_device(d_ptr)
	}
	assert d_ptr != unsafe { nil }
	stream := cuda.Stream{}
	if _, _ := qwen_dit_patchify_device(unsafe { nil }, unsafe { nil }, 0, 0, 0, 2, stream) {
		assert false, 'nil patchify must fail'
	}
	mut te_w := gpu_weights.GpuModelWeights{}
	te_cfg := cpu_arch_te.QwenTextEncoderConfig{}
	tok := tokenizer.BpeTokenizer{}
	if _, _ := gpu_qwen_encode_prompt_device(mut te_w, &te_cfg, &tok, '', &core.PromptEmbeddingPatch{}, unsafe { nil }, stream) {
		assert false, 'empty qwen encode prompt must fail'
	}
	if _, _ := gpu_qwen_encode_tokens_tapped_device(mut te_w, &te_cfg, []int{}, &core.PromptEmbeddingPatch{}, []int{}, 0, []int{}, unsafe { nil }, stream) {
		assert false, 'empty qwen tapped tokens must fail'
	}
}

fn qdh_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 {
		return u16(u >> 16)
	}
	rb := u32(0x7fff) + ((u >> 16) & u32(1))
	return u16((u + rb) >> 16)
}

fn qdh_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn qdh_cpu_attn_oracle(q []u16, k []u16, v []u16, batch int, seq int, n_heads int, head_dim int, scale f64, is_causal bool) []f64 {
	mut out := []f64{len: batch * seq * n_heads * head_dim}
	row_stride := n_heads * head_dim
	for b in 0 .. batch {
		b_off := b * seq * row_stride
		for h in 0 .. n_heads {
			ho := h * head_dim
			for qi in 0 .. seq {
				q_base := b_off + qi * row_stride + ho
				k_lim := if is_causal { qi + 1 } else { seq }
				mut scores := []f64{len: k_lim}
				mut mx := -1e300
				for ki in 0 .. k_lim {
					k_base := b_off + ki * row_stride + ho
					mut dot := 0.0
					for d in 0 .. head_dim {
						dot += f64(qdh_bf16_to_f32(q[q_base + d])) * f64(qdh_bf16_to_f32(k[k_base + d]))
					}
					sc := dot * scale
					scores[ki] = sc
					if sc > mx {
						mx = sc
					}
				}
				mut denom := 0.0
				for ki in 0 .. k_lim {
					scores[ki] = math.exp(scores[ki] - mx)
					denom += scores[ki]
				}
				inv := if denom > 0.0 { 1.0 / denom } else { 0.0 }
				o_base := b_off + qi * row_stride + ho
				for d in 0 .. head_dim {
					mut acc := 0.0
					for ki in 0 .. k_lim {
						v_base := b_off + ki * row_stride + ho
						acc += scores[ki] * inv * f64(qdh_bf16_to_f32(v[v_base + d]))
					}
					out[o_base + d] = acc
				}
			}
		}
	}
	return out
}

fn qdh_err_vs_f64(got []u16, ref []f64) (f64, f64) {
	mut max_abs := 0.0
	mut sq_err := 0.0
	mut sq_ref := 0.0
	for i in 0 .. got.len {
		gv := f64(qdh_bf16_to_f32(got[i]))
		assert !math.is_nan(gv) && !math.is_inf(gv, 0), 'non-finite output at idx=${i}'
		rv := ref[i]
		diff := math.abs(gv - rv)
		if diff > max_abs {
			max_abs = diff
		}
		sq_err += diff * diff
		sq_ref += rv * rv
	}
	rel_l2 := if sq_ref > 0.0 { math.sqrt(sq_err / sq_ref) } else { math.sqrt(sq_err) }
	return max_abs, rel_l2
}

fn test_qwen_dit_fa3_fp8_fwht_outlier_accuracy() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		cuda.stream_destroy(stream)
	}

	batch := 2
	seq := 128
	n_heads := 2
	for head_dim in [64, 128] {
		total := batch * seq * n_heads * head_dim
		mut h_q := []u16{len: total}
		mut h_k := []u16{len: total}
		mut h_v := []u16{len: total}
		mut rng := u64(0x51a3f9c71d2b4e65) ^ u64(head_dim)
		next_u := fn [mut rng] () f32 {
			rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
			return f32(int((rng >> 40) & u64(0xFFFF)) - 32768) / f32(32768.0)
		}
		row_stride := n_heads * head_dim
		for b in 0 .. batch {
			for s in 0 .. seq {
				for h in 0 .. n_heads {
					base := b * seq * row_stride + s * row_stride + h * head_dim
					for d in 0 .. head_dim {
						mut qv := next_u() * f32(0.4)
						mut kv := next_u() * f32(0.4)
						// Continuous single-channel outlier matching real DiT activations (exposes E4M3 quantization loss without FWHT).
						if d == 0 {
							qv = f32(19.3) * next_u()
							kv = f32(19.3) * next_u()
						}
						h_q[base + d] = qdh_f32_to_bf16(qv)
						h_k[base + d] = qdh_f32_to_bf16(kv)
						h_v[base + d] = qdh_f32_to_bf16(next_u() * f32(1.0))
					}
				}
			}
		}
		bytes := u64(total * 2)
		d_q := cuda.malloc_device(bytes) or { panic(err) }
		d_k := cuda.malloc_device(bytes) or { panic(err) }
		d_v := cuda.malloc_device(bytes) or { panic(err) }
		d_no := cuda.malloc_device(bytes) or { panic(err) }
		d_fw := cuda.malloc_device(bytes) or { panic(err) }
		d_disp := cuda.malloc_device(bytes) or { panic(err) }
		defer {
			cuda.free_device(d_q)
			cuda.free_device(d_k)
			cuda.free_device(d_v)
			cuda.free_device(d_no)
			cuda.free_device(d_fw)
			cuda.free_device(d_disp)
		}
		assert cuda.memcpy_sync(d_q, h_q.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_k, h_k.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_v, h_v.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
		h_nan := []u16{len: total, init: u16(0x7fc0)}
		assert cuda.memcpy_sync(d_no, h_nan.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_fw, h_nan.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_disp, h_nan.data, bytes, cuda.cuda_memcpy_host_to_device) == 0

		// Unrotated FP8 (USE_FWHT=false) vs rotated FP8 (USE_FWHT=true) vs FP64 oracle.
		assert cuda.diff_fa3_fp8(d_no, d_q, d_k, d_v, 1, i32(seq), i32(seq), i32(n_heads), i32(n_heads), i32(head_dim), sm_scale, 0, 0, 0, stream) == 0
		assert cuda.diff_fa3_fp8(d_fw, d_q, d_k, d_v, 1, i32(seq), i32(seq), i32(n_heads), i32(n_heads), i32(head_dim), sm_scale, 0, 1, 0, stream) == 0
		qwen_dit_sdpa_dispatch(d_q, d_k, d_v, d_disp, seq, seq, n_heads, head_dim, 0, sm_scale, .fa3_fp8, false, stream) or { panic(err) }
		assert cuda.stream_synchronize(stream) == 0

		b1_elems := seq * n_heads * head_dim
		mut h_no := []u16{len: b1_elems}
		mut h_fw := []u16{len: b1_elems}
		mut h_disp := []u16{len: b1_elems}
		assert cuda.memcpy_sync(h_no.data, d_no, u64(b1_elems * 2), cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(h_fw.data, d_fw, u64(b1_elems * 2), cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(h_disp.data, d_disp, u64(b1_elems * 2), cuda.cuda_memcpy_device_to_host) == 0
		assert h_disp == h_fw, 'qwen_dit_sdpa_dispatch(.fa3_fp8, false) must enforce USE_FWHT=true (hd=${head_dim})'

		ref := qdh_cpu_attn_oracle(h_q[..b1_elems], h_k[..b1_elems], h_v[..b1_elems], 1, seq, n_heads, head_dim, f64(sm_scale), false)
		no_abs, no_rel := qdh_err_vs_f64(h_no, ref)
		fw_abs, fw_rel := qdh_err_vs_f64(h_fw, ref)
		assert fw_rel * 2.0 < no_rel, 'USE_FWHT=true must beat unrotated FP8 by >2x on outlier Q/K (hd=${head_dim}: fw_rel=${fw_rel} vs no_rel=${no_rel}, fw_abs=${fw_abs} vs no_abs=${no_abs})'
		assert fw_abs * 2.0 < no_abs, 'USE_FWHT=true max_abs must beat unrotated FP8 by >2x on outlier Q/K (hd=${head_dim}: fw_abs=${fw_abs} vs no_abs=${no_abs})'
		assert fw_rel < 0.12, 'USE_FWHT=true rel_l2 too high (hd=${head_dim}: ${fw_rel})'

		// Batched bsz=2 caller with use_hadamard=false: NaN-poison, enforce USE_FWHT=true, verify slot 1 vs oracle.
		b_bytes := u64(b1_elems * 2)
		assert cuda.memcpy_sync(d_fw, h_nan.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_disp, h_nan.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.diff_fa3_fp8(d_fw, d_q, d_k, d_v, i32(batch), i32(seq), i32(seq), i32(n_heads), i32(n_heads), i32(head_dim), sm_scale, 0, 1, 0, stream) == 0
		qwen_dit_sdpa_dispatch_batched(d_q, d_k, d_v, d_disp, batch, seq, seq, n_heads, head_dim, 0, sm_scale, .fa3_fp8, false, b_bytes, b_bytes, stream) or { panic(err) }
		assert cuda.stream_synchronize(stream) == 0
		mut h_fw_b2 := []u16{len: total}
		mut h_disp_b2 := []u16{len: total}
		assert cuda.memcpy_sync(h_fw_b2.data, d_fw, bytes, cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(h_disp_b2.data, d_disp, bytes, cuda.cuda_memcpy_device_to_host) == 0
		assert h_disp_b2 == h_fw_b2, 'qwen_dit_sdpa_dispatch_batched(.fa3_fp8, false) must enforce USE_FWHT=true (hd=${head_dim})'
		ref_b1 := qdh_cpu_attn_oracle(h_q[b1_elems..total], h_k[b1_elems..total], h_v[b1_elems..total], 1, seq, n_heads, head_dim, f64(sm_scale), false)
		_, b1_rel := qdh_err_vs_f64(h_disp_b2[b1_elems..total], ref_b1)
		assert b1_rel < 0.12, 'batched slot-1 USE_FWHT=true rel_l2 too high (hd=${head_dim}: ${b1_rel})'
		// Causal path (is_causal=1) with use_hadamard=false: NaN-poison, assert finite + causal FP64 oracle parity.
		assert cuda.memcpy_sync(d_fw, h_nan.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_disp, h_nan.data, bytes, cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.diff_fa3_fp8(d_fw, d_q, d_k, d_v, 1, i32(seq), i32(seq), i32(n_heads), i32(n_heads), i32(head_dim), sm_scale, 1, 1, 0, stream) == 0
		qwen_dit_sdpa_dispatch(d_q, d_k, d_v, d_disp, seq, seq, n_heads, head_dim, seq, sm_scale, .fa3_fp8, false, stream) or { panic(err) }
		assert cuda.stream_synchronize(stream) == 0
		assert cuda.memcpy_sync(h_fw.data, d_fw, b_bytes, cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(h_disp.data, d_disp, b_bytes, cuda.cuda_memcpy_device_to_host) == 0
		assert h_disp == h_fw, 'causal qwen_dit_sdpa_dispatch(.fa3_fp8, false) must enforce USE_FWHT=true (hd=${head_dim})'
		ref_causal := qdh_cpu_attn_oracle(h_q[..b1_elems], h_k[..b1_elems], h_v[..b1_elems], 1, seq, n_heads, head_dim, f64(sm_scale), true)
		_, causal_rel := qdh_err_vs_f64(h_disp, ref_causal)
		assert causal_rel < 0.12, 'causal USE_FWHT=true rel_l2 too high (hd=${head_dim}: ${causal_rel})'
		assert h_disp != h_no, 'causal output must differ from non-causal unrotated output (hd=${head_dim})'
		println('[h266] fa3_fp8 hd=${head_dim}: fwht_rel=${fw_rel:.6f} (abs=${fw_abs:.5f}) vs no_fwht_rel=${no_rel:.6f} (abs=${no_abs:.5f}) b1_rel=${b1_rel:.6f} causal_rel=${causal_rel:.6f}')
	}
}
