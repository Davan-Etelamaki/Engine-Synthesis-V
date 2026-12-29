// Device-resident single-head 2D spatial mid-block attention for GPU Qwen VAE.
// Eliminates all D2H/H2D host bounces using diff_transpose_2d_bf16,
// diff_gqa_sdpa_bf16 (c <= 256), and chunked cuBLAS BF16 GEMMs with
// diff_softmax_rows_bf16 (c > 256). Reuses QvaeScratch arena slots with zero
// per-call malloc_device calls and checked 64-bit byte sizing.
module gpu_qwen

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

const qvae_attn_sdpa_max_dim = 256
const qvae_attn_q_chunk = 512

// qvae_run_mid_attn executes single-head 2D spatial self-attention with RMSNorm2D
// (or GroupNorm), packed to_qkv (or separate to_q/to_k/to_v), and residual proj.
// Runs 100% on device with zero host round-trips and reuses QvaeScratch arena slots.
pub fn qvae_run_mid_attn(w &gpu_weights.GpuModelWeights, prefix string, d_in voidptr, c int, h int, wd int, cfg &cpu_arch.QwenVaeConfig, d_nonfinite &int, mut sc QvaeScratch, out_slot int, stream cuda.Stream) ! {
	if c <= 0 || h <= 0 || wd <= 0 {
		return error('gpu_qwen_vae: ${prefix} invalid dims (${c},${h},${wd})')
	}
	hw_u64 := core.checked_mul_u64(u64(h), u64(wd))!
	if hw_u64 == 0 || hw_u64 > u64(max_i32) {
		return error('gpu_qwen_vae: ${prefix} spatial area ${hw_u64} exceeds kernel i32 limit')
	}
	hw := int(hw_u64)
	eps := f32(cfg.eps)
	mat_elems := core.checked_mul_u64(u64(c), hw_u64)!
	mat_bytes := core.checked_mul_u64(mat_elems, u64(2))!

	norm := qvae_resolve_norm(w, '${prefix}.norm', c, cfg, stream)!
	defer {
		norm.free()
	}
	d_norm := sc.n1.ensure(mat_bytes)!
	qvae_apply_norm(d_in, d_norm, &norm, c, h, wd, eps, false, d_nonfinite, stream)!

	mut d_q_chw := voidptr(unsafe { nil })
	mut d_k_chw := voidptr(unsafe { nil })
	mut d_v_chw := voidptr(unsafe { nil })
	if '${prefix}.to_qkv.weight' in w.dense_tensors {
		d_qkv, qkv_c, qh, qw := qvae_run_conv_into(w, '${prefix}.to_qkv', d_norm, c, h, wd,
			1, 1, mut sc.attn_qkv, stream)!
		if qkv_c != 3 * c || qh != h || qw != wd {
			return error('gpu_qwen_vae: ${prefix}.to_qkv output dims (${qkv_c},${qh},${qw}) != (${3 * c},${h},${wd})')
		}
		d_q_chw = d_qkv
		d_k_chw = gpu_weights.gpu_ptr_add(d_qkv, mat_bytes)
		d_v_chw = gpu_weights.gpu_ptr_add(d_qkv, core.checked_mul_u64(mat_bytes, u64(2))!)
	} else {
		q_ptr, qc, qh, qw := qvae_run_conv_into(w, '${prefix}.to_q', d_norm, c, h, wd, 1, 1,
			mut sc.attn_q, stream)!
		k_ptr, kc, kh, kw := qvae_run_conv_into(w, '${prefix}.to_k', d_norm, c, h, wd, 1, 1,
			mut sc.attn_k, stream)!
		v_ptr, vc, vh, vw := qvae_run_conv_into(w, '${prefix}.to_v', d_norm, c, h, wd, 1, 1,
			mut sc.attn_v, stream)!
		if qc != c || kc != c || vc != c || qh != h || qw != wd || kh != h || kw != wd || vh != h
			|| vw != wd {
			return error('gpu_qwen_vae: ${prefix}.to_q/k/v shape mismatch')
		}
		d_q_chw = q_ptr
		d_k_chw = k_ptr
		d_v_chw = v_ptr
	}

	d_q_hwc := sc.attn_q_hwc.ensure(mat_bytes)!
	d_k_hwc := sc.attn_k_hwc.ensure(mat_bytes)!
	qvae_check_rc(cuda.diff_transpose_2d_bf16(d_q_chw, d_q_hwc, i32(c), i32(hw), stream),
		'${prefix}.transpose_q')!
	qvae_check_rc(cuda.diff_transpose_2d_bf16(d_k_chw, d_k_hwc, i32(c), i32(hw), stream),
		'${prefix}.transpose_k')!

	d_attn_hwc := sc.attn_hwc.ensure(mat_bytes)!
	sm_scale := f32(1.0 / math.sqrt(f64(c)))

	if c <= qvae_attn_sdpa_max_dim {
		d_v_hwc := sc.attn_v_hwc.ensure(mat_bytes)!
		qvae_check_rc(cuda.diff_transpose_2d_bf16(d_v_chw, d_v_hwc, i32(c), i32(hw), stream),
			'${prefix}.transpose_v')!
		rc_sdpa := cuda.diff_gqa_sdpa_bf16(d_q_hwc, d_k_hwc, d_v_hwc, d_attn_hwc, hw, hw, 1,
			1, c, 0, sm_scale, stream)
		qvae_check_rc(rc_sdpa, '${prefix}.gqa_sdpa')!
	} else {
		// Exact single-head attention for c > 256 (e.g., Qwen-Image 2.1 mid-block
		// c=768/1152) purely on device via chunked TensorCore BF16 GEMMs and
		// online FP32-accumulated row softmax (out-of-place to satisfy __restrict__).
		chunk_rows := if hw < qvae_attn_q_chunk { hw } else { qvae_attn_q_chunk }
		sc_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(chunk_rows), hw_u64)!, u64(2))!
		d_scores := sc.attn_scores.ensure(sc_bytes)!
		d_probs := sc.attn_probs.ensure(sc_bytes)!
		q_row_bytes := core.checked_mul_u64(u64(c), u64(2))!
		for q0 := 0; q0 < hw; q0 += chunk_rows {
			cur_q := if q0 + chunk_rows <= hw { chunk_rows } else { hw - q0 }
			q_ptr := gpu_weights.gpu_ptr_add(d_q_hwc, core.checked_mul_u64(u64(q0), q_row_bytes)!)
			rc_qk := cuda.diff_linear_bf16(q_ptr, d_k_hwc, unsafe { nil }, d_scores, cur_q, c,
				hw, stream)
			qvae_check_rc(rc_qk, '${prefix}.attn_qk_gemm')!
			rc_sm := cuda.diff_softmax_rows_bf16(d_scores, unsafe { nil }, d_probs, i32(cur_q),
				i32(hw), 1, sm_scale, stream)
			qvae_check_rc(rc_sm, '${prefix}.attn_softmax')!
			o_ptr := gpu_weights.gpu_ptr_add(d_attn_hwc, core.checked_mul_u64(u64(q0), q_row_bytes)!)
			rc_pv := cuda.diff_linear_bf16(d_probs, d_v_chw, unsafe { nil }, o_ptr, cur_q, hw,
				c, stream)
			qvae_check_rc(rc_pv, '${prefix}.attn_pv_gemm')!
		}
	}

	d_attn_chw := sc.attn_chw.ensure(mat_bytes)!
	qvae_check_rc(cuda.diff_transpose_2d_bf16(d_attn_hwc, d_attn_chw, i32(hw), i32(c), stream),
		'${prefix}.transpose_out')!

	proj_key := if '${prefix}.proj.weight' in w.dense_tensors {
		'${prefix}.proj'
	} else if '${prefix}.to_out.0.weight' in w.dense_tensors {
		'${prefix}.to_out.0'
	} else if '${prefix}.to_out.weight' in w.dense_tensors {
		'${prefix}.to_out'
	} else {
		return error('gpu_qwen_vae: missing mid_block attention output projection under ${prefix}')
	}
	d_proj, pc, _, _ := qvae_run_conv_into(w, proj_key, d_attn_chw, c, h, wd, 1, 1, mut sc.c1,
		stream)!
	if pc != c {
		return error('gpu_qwen_vae: ${proj_key} output channels ${pc} != ${c}')
	}
	d_out := sc.slot_ensure(out_slot, mat_bytes)!
	rc_res := cuda.diff_add_bias_bf16(d_in, d_proj, d_out, c, hw, 0, 1.0, stream)
	qvae_check_rc(rc_res, '${prefix} residual add')!
}
