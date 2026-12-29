module gpu_weights

import cuda
import diffusion.core

// adaln_modulate_bf16 computes (1 + scale) * LayerNorm(x, eps) + shift in BF16.
pub fn adaln_modulate_bf16(x voidptr, shift voidptr, scale voidptr, out voidptr, rows int, dim int, eps f32, stream cuda.Stream) ! {
	if x == unsafe { nil } || shift == unsafe { nil } || scale == unsafe { nil }
		|| out == unsafe { nil } {
		return error('adaln_modulate_bf16: x, shift, scale, and out must be non-nil')
	}
	if rows <= 0 || dim <= 0 {
		return error('adaln_modulate_bf16: invalid dims rows=${rows} dim=${dim}')
	}
	if eps <= 0.0 || !core.is_finite_f32(eps) {
		return error('adaln_modulate_bf16: invalid eps=${eps}')
	}
	rc := cuda.diff_adaln_modulate_bf16(x, shift, scale, out, rows, dim, eps, stream)
	if rc != 0 {
		return error('adaln_modulate_bf16: es_diff_adaln_modulate_bf16 failed rc=${rc}')
	}
}

// gated_residual_bf16 computes out = residual + gate * x in BF16 with FP32 accumulation.
pub fn gated_residual_bf16(residual voidptr, x voidptr, gate voidptr, out voidptr, rows int, dim int, stream cuda.Stream) ! {
	if residual == unsafe { nil } || x == unsafe { nil } || gate == unsafe { nil }
		|| out == unsafe { nil } {
		return error('gated_residual_bf16: residual, x, gate, and out must be non-nil')
	}
	if rows <= 0 || dim <= 0 {
		return error('gated_residual_bf16: invalid dims rows=${rows} dim=${dim}')
	}
	rc := cuda.diff_gated_residual_bf16(residual, x, gate, out, rows, dim, stream)
	if rc != 0 {
		return error('gated_residual_bf16: es_diff_gated_residual_bf16 failed rc=${rc}')
	}
}

// mrope_3d_bf16 applies 3D multi-axis rotary positional embeddings in-place on BF16 Q/K heads.
pub fn mrope_3d_bf16(qk voidptr, pos_3d &int, seq_len int, num_heads int, head_dim int, dim0 int, dim1 int, dim2 int, theta f32, stream cuda.Stream) ! {
	if qk == unsafe { nil } || pos_3d == unsafe { nil } {
		return error('mrope_3d_bf16: qk and pos_3d must be non-nil')
	}
	if seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim % 2 != 0 {
		return error('mrope_3d_bf16: invalid dims seq=${seq_len} heads=${num_heads} head_dim=${head_dim}')
	}
	if dim0 < 0 || dim1 < 0 || dim2 < 0 || dim0 % 2 != 0 || dim1 % 2 != 0 || dim2 % 2 != 0 {
		return error('mrope_3d_bf16: axis dims must be non-negative and even (${dim0},${dim1},${dim2})')
	}
	if dim0 + dim1 + dim2 != head_dim {
		return error('mrope_3d_bf16: sum of axis dims ${dim0 + dim1 + dim2} must equal head_dim=${head_dim}')
	}
	if theta <= 0.0 || !core.is_finite_f32(theta) {
		return error('mrope_3d_bf16: invalid theta=${theta}')
	}
	rc := cuda.diff_mrope_3d_bf16(qk, unsafe { &i32(pos_3d) }, seq_len, num_heads, head_dim,
		dim0, dim1, dim2, theta, stream)
	if rc != 0 {
		return error('mrope_3d_bf16: es_diff_mrope_3d_bf16 failed rc=${rc}')
	}
}

// mrope_4d_bf16 applies 4D multi-axis rotary positional embeddings in-place on BF16 Q/K heads.
pub fn mrope_4d_bf16(qk voidptr, pos_4d &int, seq_len int, num_heads int, head_dim int, dim0 int, dim1 int, dim2 int, dim3 int, theta f32, stream cuda.Stream) ! {
	if qk == unsafe { nil } || pos_4d == unsafe { nil } {
		return error('mrope_4d_bf16: qk and pos_4d must be non-nil')
	}
	if seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim % 2 != 0 {
		return error('mrope_4d_bf16: invalid dims seq=${seq_len} heads=${num_heads} head_dim=${head_dim}')
	}
	if dim0 < 0 || dim1 < 0 || dim2 < 0 || dim3 < 0 || dim0 % 2 != 0 || dim1 % 2 != 0
		|| dim2 % 2 != 0 || dim3 % 2 != 0 {
		return error('mrope_4d_bf16: axis dims must be non-negative and even (${dim0},${dim1},${dim2},${dim3})')
	}
	if dim0 + dim1 + dim2 + dim3 != head_dim {
		return error('mrope_4d_bf16: sum of axis dims ${dim0 + dim1 + dim2 + dim3} must equal head_dim=${head_dim}')
	}
	if theta <= 0.0 || !core.is_finite_f32(theta) {
		return error('mrope_4d_bf16: invalid theta=${theta}')
	}
	rc := cuda.diff_mrope_4d_bf16(qk, unsafe { &i32(pos_4d) }, seq_len, num_heads, head_dim,
		dim0, dim1, dim2, dim3, theta, stream)
	if rc != 0 {
		return error('mrope_4d_bf16: es_diff_mrope_4d_bf16 failed rc=${rc}')
	}
}

// mrope_3d_interleaved_bf16 applies 3D interleaved-pair rotary embeddings (Flux convention).
pub fn mrope_3d_interleaved_bf16(qk voidptr, pos_3d &int, seq_len int, num_heads int, head_dim int, dim0 int, dim1 int, dim2 int, theta f32, stream cuda.Stream) ! {
	if qk == unsafe { nil } || pos_3d == unsafe { nil } {
		return error('mrope_3d_interleaved_bf16: qk and pos_3d must be non-nil')
	}
	if seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim % 2 != 0 {
		return error('mrope_3d_interleaved_bf16: invalid dims seq=${seq_len} heads=${num_heads} head_dim=${head_dim}')
	}
	if dim0 < 0 || dim1 < 0 || dim2 < 0 || dim0 % 2 != 0 || dim1 % 2 != 0 || dim2 % 2 != 0 {
		return error('mrope_3d_interleaved_bf16: axis dims must be non-negative and even (${dim0},${dim1},${dim2})')
	}
	if dim0 + dim1 + dim2 != head_dim {
		return error('mrope_3d_interleaved_bf16: sum of axis dims ${dim0 + dim1 + dim2} must equal head_dim=${head_dim}')
	}
	if theta <= 0.0 || !core.is_finite_f32(theta) {
		return error('mrope_3d_interleaved_bf16: invalid theta=${theta}')
	}
	rc := cuda.diff_mrope_3d_interleaved_bf16(qk, unsafe { &i32(pos_3d) }, seq_len, num_heads,
		head_dim, dim0, dim1, dim2, theta, stream)
	if rc != 0 {
		return error('mrope_3d_interleaved_bf16: es_diff_mrope_3d_interleaved_bf16 failed rc=${rc}')
	}
}

// mrope_4d_interleaved_bf16 applies 4D interleaved-pair rotary embeddings (Flux.3 convention).
pub fn mrope_4d_interleaved_bf16(qk voidptr, pos_4d &int, seq_len int, num_heads int, head_dim int, dim0 int, dim1 int, dim2 int, dim3 int, theta f32, stream cuda.Stream) ! {
	if qk == unsafe { nil } || pos_4d == unsafe { nil } {
		return error('mrope_4d_interleaved_bf16: qk and pos_4d must be non-nil')
	}
	if seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || head_dim % 2 != 0 {
		return error('mrope_4d_interleaved_bf16: invalid dims seq=${seq_len} heads=${num_heads} head_dim=${head_dim}')
	}
	if dim0 < 0 || dim1 < 0 || dim2 < 0 || dim3 < 0 || dim0 % 2 != 0 || dim1 % 2 != 0
		|| dim2 % 2 != 0 || dim3 % 2 != 0 {
		return error('mrope_4d_interleaved_bf16: axis dims must be non-negative and even (${dim0},${dim1},${dim2},${dim3})')
	}
	if dim0 + dim1 + dim2 + dim3 != head_dim {
		return error('mrope_4d_interleaved_bf16: sum of axis dims ${dim0 + dim1 + dim2 + dim3} must equal head_dim=${head_dim}')
	}
	if theta <= 0.0 || !core.is_finite_f32(theta) {
		return error('mrope_4d_interleaved_bf16: invalid theta=${theta}')
	}
	rc := cuda.diff_mrope_4d_interleaved_bf16(qk, unsafe { &i32(pos_4d) }, seq_len, num_heads,
		head_dim, dim0, dim1, dim2, dim3, theta, stream)
	if rc != 0 {
		return error('mrope_4d_interleaved_bf16: es_diff_mrope_4d_interleaved_bf16 failed rc=${rc}')
	}
}

// cast_bf16_f16 converts n elements between BF16 and FP16 on device (dir=0: BF16->F16, dir=1: F16->BF16).
pub fn cast_bf16_f16(src voidptr, dst voidptr, n i64, dir int, stream cuda.Stream) ! {
	if src == unsafe { nil } || dst == unsafe { nil } {
		return error('cast_bf16_f16: src and dst must be non-nil')
	}
	if n <= 0 {
		return error('cast_bf16_f16: invalid element count n=${n}')
	}
	if dir != 0 && dir != 1 {
		return error('cast_bf16_f16: invalid dir=${dir} (expected 0=BF16->F16 or 1=F16->BF16)')
	}
	rc := cuda.diff_cast_bf16_f16(src, dst, n, dir, stream)
	if rc != 0 {
		return error('cast_bf16_f16: es_diff_cast_bf16_f16 failed rc=${rc}')
	}
}

// causal_mmdit_sdpa_bf16 computes scaled dot-product attention with an optional causal prefix mask.
pub fn causal_mmdit_sdpa_bf16(q voidptr, k voidptr, v voidptr, out voidptr, q_len int, kv_len int, num_heads int, head_dim int, causal_prefix_len int, sm_scale f32, stream cuda.Stream) ! {
	if q == unsafe { nil } || k == unsafe { nil } || v == unsafe { nil }
		|| out == unsafe { nil } {
		return error('causal_mmdit_sdpa_bf16: q, k, v, and out must be non-nil')
	}
	if q_len <= 0 || kv_len <= 0 || kv_len < q_len || num_heads <= 0 || head_dim <= 0
		|| head_dim > 256 {
		return error('causal_mmdit_sdpa_bf16: invalid dims q_len=${q_len} kv_len=${kv_len} heads=${num_heads} head_dim=${head_dim}')
	}
	if causal_prefix_len < 0 || causal_prefix_len > kv_len {
		return error('causal_mmdit_sdpa_bf16: causal_prefix_len=${causal_prefix_len} out of [0, ${kv_len}]')
	}
	if sm_scale <= 0.0 || !core.is_finite_f32(sm_scale) {
		return error('causal_mmdit_sdpa_bf16: invalid sm_scale=${sm_scale}')
	}
	rc := cuda.diff_causal_mmdit_sdpa_bf16(q, k, v, out, q_len, kv_len, num_heads, head_dim,
		causal_prefix_len, sm_scale, stream)
	if rc != 0 {
		return error('causal_mmdit_sdpa_bf16: es_diff_causal_mmdit_sdpa_bf16 failed rc=${rc}')
	}
}

// lora_apply_bf16 accumulates a low-rank delta scale * ((x @ A^T) @ B^T) onto out without modifying base weights.
pub fn lora_apply_bf16(x voidptr, out voidptr, a_mat voidptr, b_mat voidptr, tmp_rank &f32, rows int, in_dim int, out_dim int, rank int, scale f32, stream cuda.Stream) ! {
	if x == unsafe { nil } || out == unsafe { nil } || a_mat == unsafe { nil }
		|| b_mat == unsafe { nil } || tmp_rank == unsafe { nil } {
		return error('lora_apply_bf16: pointers must be non-nil')
	}
	if rows <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0 {
		return error('lora_apply_bf16: invalid dims rows=${rows} in=${in_dim} out=${out_dim} rank=${rank}')
	}
	if !core.is_finite_f32(scale) {
		return error('lora_apply_bf16: non-finite scale=${scale}')
	}
	rc := cuda.diff_lora_apply_bf16(x, out, a_mat, b_mat, tmp_rank, rows, in_dim, out_dim,
		rank, scale, stream)
	if rc != 0 {
		return error('lora_apply_bf16: es_diff_lora_apply_bf16 failed rc=${rc}')
	}
}

// cfg_combine_f32 combines unconditional and conditional FP32 predictions with optional std rescaling.
pub fn cfg_combine_f32(uncond &f32, cond &f32, out &f32, n i64, guidance_scale f32, rescale_phi f32, stream cuda.Stream) ! {
	if uncond == unsafe { nil } || cond == unsafe { nil } || out == unsafe { nil } {
		return error('cfg_combine_f32: uncond, cond, and out must be non-nil')
	}
	if n <= 0 {
		return error('cfg_combine_f32: invalid n=${n}')
	}
	if !core.is_finite_f32(guidance_scale) || !core.is_finite_f32(rescale_phi) {
		return error('cfg_combine_f32: non-finite guidance_scale or rescale_phi')
	}
	if rescale_phi < 0.0 || rescale_phi > 1.0 {
		return error('cfg_combine_f32: rescale_phi=${rescale_phi} out of [0, 1]')
	}
	rc := cuda.diff_cfg_combine_f32(uncond, cond, out, n, guidance_scale, rescale_phi,
		stream)
	if rc != 0 {
		return error('cfg_combine_f32: es_diff_cfg_combine_f32 failed rc=${rc}')
	}
}

// flow_euler_step_f32 advances FP32 latents by a single Euler step: out = x + dt * pred.
pub fn flow_euler_step_f32(x &f32, pred &f32, out &f32, n i64, dt f32, stream cuda.Stream) ! {
	if x == unsafe { nil } || pred == unsafe { nil } || out == unsafe { nil } {
		return error('flow_euler_step_f32: x, pred, and out must be non-nil')
	}
	if n <= 0 {
		return error('flow_euler_step_f32: invalid n=${n}')
	}
	if !core.is_finite_f32(dt) {
		return error('flow_euler_step_f32: non-finite dt=${dt}')
	}
	rc := cuda.diff_flow_euler_step_f32(x, pred, out, n, dt, stream)
	if rc != 0 {
		return error('flow_euler_step_f32: es_diff_flow_euler_step_f32 failed rc=${rc}')
	}
}

// dpmpp_2m_step_f32 advances FP32 latents with a second-order multistep update:
// out = c_x * x + c_cur * d_cur + c_prev * d_prev.
pub fn dpmpp_2m_step_f32(x &f32, d_cur &f32, d_prev &f32, out &f32, n i64, c_x f32, c_cur f32, c_prev f32, stream cuda.Stream) ! {
	if x == unsafe { nil } || d_cur == unsafe { nil } || out == unsafe { nil } {
		return error('dpmpp_2m_step_f32: x, d_cur, and out must be non-nil')
	}
	if c_prev != 0.0 && d_prev == unsafe { nil } {
		return error('dpmpp_2m_step_f32: d_prev must be non-nil when c_prev=${c_prev}')
	}
	if n <= 0 {
		return error('dpmpp_2m_step_f32: invalid n=${n}')
	}
	if !core.is_finite_f32(c_x) || !core.is_finite_f32(c_cur) || !core.is_finite_f32(c_prev) {
		return error('dpmpp_2m_step_f32: non-finite coefficient')
	}
	rc := cuda.diff_dpmpp_2m_step_f32(x, d_cur, d_prev, out, n, c_x, c_cur, c_prev, stream)
	if rc != 0 {
		return error('dpmpp_2m_step_f32: es_diff_dpmpp_2m_step_f32 failed rc=${rc}')
	}
}
