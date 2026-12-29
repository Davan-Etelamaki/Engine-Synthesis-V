module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels/types.h>
#include <es_kernels/diffusion.h>
#include <es_kernels/diffusion_ops.h>
#include <es_kernels/image_synth_ops.h>

// Diffusion VAE, DiT, LoRA, sampler, finite-check, and preprocessor C ABI declarations.
// Argument order and widths match kernels/include/es_kernels/diffusion.h (i32 for int32_t).
fn C.es_diff_groupnorm_silu_bf16(x voidptr, gamma voidptr, beta voidptr, out voidptr, n i32, c i32, hw i32, num_groups i32, eps f32, apply_silu i32, stream voidptr) i32
fn C.es_diff_rmsnorm_2d_gamma_bf16(x voidptr, gamma voidptr, out voidptr, n i32, c i32, hw i32, eps f32, apply_silu i32, stream voidptr) i32
fn C.es_diff_conv2d_bf16(x voidptr, weight voidptr, bias voidptr, out voidptr, n i32, c_in i32, h_in i32, w_in i32, c_out i32, kh i32, kw i32, stride_h i32, stride_w i32, pad_h i32, pad_w i32, stream voidptr) i32
fn C.es_diff_upsample2d_nearest_bf16(x voidptr, out voidptr, n i32, c i32, h_in i32, w_in i32, scale i32, stream voidptr) i32
fn C.es_diff_qwen21_res_shortcut_bf16(x_copy voidptr, out voidptr, n i32, in_c i32, out_c i32, h_in i32, w_in i32, factor_t i32, factor_s i32, mode i32, stream voidptr) i32
fn C.es_diff_channel_norm_bf16(x voidptr, mean &f32, std &f32, out voidptr, n i32, c i32, hw i32, inverse i32, stream voidptr) i32
fn C.es_diff_adaln_modulate_bf16(x voidptr, shift voidptr, scale voidptr, out voidptr, rows i32, dim i32, eps f32, stream voidptr) i32
fn C.es_diff_gated_residual_bf16(residual voidptr, x voidptr, gate voidptr, out voidptr, rows i32, dim i32, stream voidptr) i32
fn C.es_diff_mrope_3d_bf16(qk voidptr, pos_3d &i32, seq_len i32, num_heads i32, head_dim i32, dim0 i32, dim1 i32, dim2 i32, theta f32, stream voidptr) i32
fn C.es_diff_mrope_4d_bf16(qk voidptr, pos_4d &i32, seq_len i32, num_heads i32, head_dim i32, dim0 i32, dim1 i32, dim2 i32, dim3 i32, theta f32, stream voidptr) i32
fn C.es_diff_mrope_3d_interleaved_bf16(qk voidptr, pos_3d &i32, seq_len i32, num_heads i32, head_dim i32, dim0 i32, dim1 i32, dim2 i32, theta f32, stream voidptr) i32
fn C.es_diff_mrope_4d_interleaved_bf16(qk voidptr, pos_4d &i32, seq_len i32, num_heads i32, head_dim i32, dim0 i32, dim1 i32, dim2 i32, dim3 i32, theta f32, stream voidptr) i32
fn C.es_diff_causal_mmdit_sdpa_bf16(q voidptr, k voidptr, v voidptr, out voidptr, q_len i32, kv_len i32, num_heads i32, head_dim i32, causal_prefix_len i32, sm_scale f32, stream voidptr) i32
fn C.es_diff_lora_apply_bf16(x voidptr, out voidptr, a_mat voidptr, b_mat voidptr, tmp_rank &f32, rows i32, in_dim i32, out_dim i32, rank i32, scale f32, stream voidptr) i32
fn C.es_diff_cfg_combine_f32(uncond &f32, cond &f32, out &f32, n i64, guidance_scale f32, rescale_phi f32, stream voidptr) i32
fn C.es_diff_flow_euler_step_f32(x &f32, pred &f32, out &f32, n i64, dt f32, stream voidptr) i32
fn C.es_diff_dpmpp_2m_step_f32(x &f32, d_cur &f32, d_prev &f32, out &f32, n i64, c_x f32, c_cur f32, c_prev f32, stream voidptr) i32
fn C.es_diff_check_finite_bf16(x voidptr, n i64, d_nonfinite_count &i32, stream voidptr) i32
fn C.es_diff_check_finite_bf16_accum(x voidptr, n i64, d_nonfinite_count &i32, stream voidptr) i32
fn C.es_diff_cast_bf16_f16(src voidptr, dst voidptr, n i64, dir i32, stream voidptr) i32
fn C.es_diff_bf16_to_f16_row_prescale(src_bf16 voidptr, dst_f16 voidptr, d_row_exp &i32, rows i32, cols i32, stream voidptr) i32
fn C.es_diff_f16_to_bf16_row_unscale(src_f16 voidptr, dst_bf16 voidptr, d_row_exp &i32, rows i32, cols i32, stream voidptr) i32
fn C.es_diff_preproc_canny_u8(rgb_in &u8, rgb_out &u8, scratch_f32 &f32, h i32, w i32, low_thresh f32, high_thresh f32, stream voidptr) i32
fn C.es_diff_preproc_scribble_u8(rgb_in &u8, rgb_out &u8, h i32, w i32, invert i32, dilate_radius i32, threshold u8, stream voidptr) i32
fn C.es_diff_preproc_softedge_u8(rgb_in &u8, rgb_out &u8, h i32, w i32, gain f32, mode_lineart i32, stream voidptr) i32
fn C.es_diff_preproc_tile_u8(rgb_in &u8, rgb_out &u8, h i32, w i32, blur_radius i32, stream voidptr) i32
fn C.es_diff_rmsnorm_bf16(x voidptr, weight voidptr, residual_in voidptr, residual_out voidptr, out voidptr, rows i32, dim i32, eps f32, add_residual i32, stream voidptr) i32
fn C.es_diff_rmsnorm_per_head_bf16(x voidptr, weight voidptr, rows i32, num_heads i32, head_dim i32, eps f32, stream voidptr) i32
fn C.es_diff_layernorm_bf16(x voidptr, gamma voidptr, beta voidptr, out voidptr, rows i32, dim i32, eps f32, stream voidptr) i32
fn C.es_diff_swiglu_bf16(gate voidptr, up voidptr, out voidptr, rows i32, inter_dim i32, use_gelu i32, stream voidptr) i32
fn C.es_diff_act_bf16(x voidptr, out voidptr, n i64, act_kind i32, stream voidptr) i32
fn C.es_diff_add_bias_bf16(a voidptr, b voidptr, out voidptr, rows i32, dim i32, b_is_broadcast i32, scale_b f32, stream voidptr) i32
fn C.es_diff_sinusoidal_embed_bf16(t_val f32, out voidptr, dim i32, max_period f32, scale f32, flip_sin_to_cos i32, stream voidptr) i32
fn C.es_diff_embed_lookup_bf16(d_token_ids &i32, embed_w voidptr, out voidptr, seq_len i32, hidden_dim i32, vocab_size i32, stream voidptr) i32
fn C.es_diff_cast_bf16_f32(src voidptr, dst voidptr, n i64, f32_to_bf16 i32, stream voidptr) i32
fn C.es_diff_linear_bf16(x voidptr, w voidptr, bias voidptr, out voidptr, rows i32, k_dim i32, n_dim i32, stream voidptr) i32
fn C.es_diff_gqa_sdpa_bf16(q voidptr, k voidptr, v voidptr, out voidptr, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, is_causal i32, sm_scale f32, stream voidptr) i32
fn C.es_diff_fa3_bf16(out voidptr, q voidptr, k voidptr, v voidptr, batch i32, q_len i32, kv_len i32, n_q_heads i32, n_kv_heads i32, head_dim i32, scale f32, is_causal i32, force_bf16_path i32, stream voidptr) i32
fn C.es_diff_fa3_fp8(out voidptr, q voidptr, k voidptr, v voidptr, batch i32, q_len i32, kv_len i32, n_q_heads i32, n_kv_heads i32, head_dim i32, scale f32, is_causal i32, use_hadamard i32, force_bf16_path i32, stream voidptr) i32
fn C.es_diff_sage_attn2_bf16(out voidptr, q voidptr, k voidptr, v voidptr, batch i32, q_len i32, kv_len i32, n_q_heads i32, n_kv_heads i32, head_dim i32, scale f32, is_causal i32, force_sm87_pv_bf16 i32, stream voidptr) i32
fn C.es_diff_svdquant_pack_w4(w_bf16 voidptr, w_packed &u8, w_scale &f32, w_zero &f32, n i32, k i32, group_size i32, stream voidptr) i32
fn C.es_diff_svdquant_quant_act_w4(x_bf16 voidptr, x_packed &u8, x_scale &f32, x_zero &f32, m i32, k i32, group_size i32, stream voidptr) i32
fn C.es_diff_svdquant_w4a4_bf16(x_bf16 voidptr, w_packed &u8, w_scale &f32, w_zero &f32, l1_bf16 voidptr, l2_bf16 voidptr, bias_bf16 voidptr, out_bf16 voidptr, x_packed_scratch &u8, x_scale_scratch &f32, x_zero_scratch &f32, tmp_lr_scratch &f32, m i32, n i32, k i32, group_size i32, rank i32, symmetric i32, stream voidptr) i32
fn C.es_diff_linear_fp8_e4m3_bf16(x_bf16 voidptr, w_fp8 &u8, w_scale &f32, bias_bf16 voidptr, out_bf16 voidptr, x_fp8_scratch &u8, x_scale_scratch &f32, m i32, k i32, n i32, force_sm87_path i32, stream voidptr) i32
fn C.es_diff_heun_step_f32(x &f32, d1 &f32, d2 &f32, out &f32, n i64, dt f32, stream voidptr) i32
fn C.es_diff_unipc_bh2_step_f32(x &f32, d_cur &f32, d_prev &f32, out &f32, n i64, alpha_prev f32, sigma_prev f32, alpha_cur f32, sigma_cur f32, h_prev f32, is_corrector i32, stream voidptr) i32
fn C.es_diff_euler_a_step_f32(x &f32, d &f32, out &f32, n i64, sigma_from f32, sigma_to f32, eta f32, seed u64, step_idx u32, stream voidptr) i32
fn C.es_diff_dpmpp_2m_sde_step_f32(x &f32, d_cur &f32, d_prev &f32, out &f32, n i64, sigma_prev f32, sigma_cur f32, h_prev f32, eta f32, seed u64, step_idx u32, stream voidptr) i32
fn C.es_diff_ddim_step_f32(x &f32, eps_pred &f32, out &f32, n i64, alpha_bar_t f32, alpha_bar_prev f32, eta f32, seed u64, step_idx u32, stream voidptr) i32
fn C.es_diff_tanh_bf16(x voidptr, out voidptr, n i64, stream voidptr) i32
fn C.es_diff_sinusoidal_embed_ex_bf16(timesteps &f32, out voidptr, batch i32, dim i32, max_period f32, flip_sin_to_cos i32, denom_minus_one i32, stream voidptr) i32
fn C.es_diff_velocity_to_x0_f32(x &f32, v &f32, out &f32, n i64, sigma f32, stream voidptr) i32
fn C.es_diff_gated_res_adaln_bf16(residual voidptr, x voidptr, gate voidptr, shift voidptr, scale voidptr, res_out voidptr, norm_out voidptr, rows i32, dim i32, eps f32, stream voidptr) i32
fn C.es_diff_fp8_e4m3_to_bf16(src_fp8 &u8, dst_bf16 voidptr, n i64, stream voidptr) i32
fn C.es_diff_transpose_2d_bf16(src voidptr, dst voidptr, rows i32, cols i32, stream voidptr) i32
fn C.es_diff_patchify_bf16(src voidptr, dst voidptr, n i32, c i32, h i32, w i32, patch_size i32, stream voidptr) i32
fn C.es_diff_unpatchify_bf16(src voidptr, dst voidptr, n i32, c i32, h i32, w i32, patch_size i32, stream voidptr) i32
fn C.es_diff_softmax_rows_bf16(x voidptr, bias voidptr, out voidptr, rows i32, cols i32, bias_rows i32, scale f32, stream voidptr) i32
fn C.es_diff_eps_v_to_x0_f32(x &f32, pred &f32, out &f32, n i64, alpha f32, sigma f32, pred_kind i32, stream voidptr) i32
fn C.es_diff_edm_precond_f32(x &f32, model_out &f32, out &f32, n i64, c_skip f32, c_out f32, stream voidptr) i32
fn C.es_diff_ddim_x0_to_eps_f32(x &f32, x0 &f32, out &f32, n i64, alpha f32, sigma f32, stream voidptr) i32
fn C.es_diff_fill_u16(dst &u16, value u16, n i64, stream voidptr) i32
fn C.es_diff_broadcast_f32(dst &f32, value f32, n i64, stream voidptr) i32
fn C.es_diff_lora_apply_bf16_checked(x voidptr, out voidptr, a_mat voidptr, b_mat voidptr, tmp_rank voidptr, tmp_rank_bytes u64, rows i32, in_dim i32, out_dim i32, rank i32, scale f32, stream voidptr) i32
fn C.es_diff_spectral_balance_bf16(backbone_in voidptr, backbone_out voidptr, b_ch i32, skip_in voidptr, skip_out voidptr, s_ch i32, h i32, w i32, b_gain f32, s_gain f32, stream voidptr) i32
fn C.es_diff_resize_nchw_bilinear_f32(src &f32, dst &f32, c i32, src_h i32, src_w i32, dst_h i32, dst_w i32, stream voidptr) i32
fn C.es_diff_inpaint_blend_spatial_f32(x_next &f32, known &f32, mask_1ch &f32, out &f32, c i32, hw i32, soft_enabled i32, step_frac f32, schedule_bias f32, transition_contrast f32, preservation_strength f32, stream voidptr) i32
fn C.es_diff_rel_l1_delta_f32(curr &f32, prev &f32, n i64, norm_eps f64, d_out_rel_l1 &f32, d_tmp_pair &f64, stream voidptr) i32
fn C.es_diff_swiglu_strided_bf16(input voidptr, row_stride i32, gate_off i32, up_off i32, out voidptr, rows i32, inter_dim i32, use_gelu i32, stream voidptr) i32
fn C.es_diff_scatter_kv_pair_bf16(k_dst voidptr, v_dst voidptr, k_cond_img voidptr, v_cond_img voidptr, k_unc_img voidptr, v_unc_img voidptr, dst_cond_off_elems i64, dst_unc_off_elems i64, img_elems i64, stream voidptr) i32
fn C.es_diff_pack_control_129_bf16(ctrl_nchw_bf16 voidptr, raw_mask_hw &f32, init_nchw_bf16 voidptr, out_tok_129_bf16 voidptr, z_ch i32, hw i32, stream voidptr) i32
fn C.es_diff_taylorseer_record_f32(curr &f32, ring_buf &f32, order i32, step_gap i32, n i64, stream voidptr) i32
fn C.es_diff_taylorseer_forecast_f32(ring_buf &f32, out &f32, valid_order i32, delta_steps i32, n i64, stream voidptr) i32
fn C.es_diff_pag_combine_f32(cond &f32, uncond &f32, pert &f32, out &f32, cfg_scale f32, pag_scale f32, n i64, stream voidptr) i32
fn C.es_diff_cfg_zero_star_f32(cond &f32, uncond &f32, out &f32, cfg_scale f32, d_tmp_pair &f64, n i64, stream voidptr) i32

// diff_groupnorm_silu_bf16 applies GroupNorm with optional SiLU activation on NCHW BF16 tensors.
pub fn diff_groupnorm_silu_bf16(x voidptr, gamma voidptr, beta voidptr, out voidptr, n int, c int, hw int, num_groups int, eps f32, apply_silu int, stream Stream) int {
	return C.es_diff_groupnorm_silu_bf16(x, gamma, beta, out, n, c, hw, num_groups, eps,
		apply_silu, stream)
}

// diff_rmsnorm_2d_gamma_bf16 applies channel-wise RMSNorm across C with optional gamma and SiLU on NCHW BF16 tensors.
pub fn diff_rmsnorm_2d_gamma_bf16(x voidptr, gamma voidptr, out voidptr, n int, c int, hw int, eps f32, apply_silu int, stream Stream) int {
	return C.es_diff_rmsnorm_2d_gamma_bf16(x, gamma, out, n, c, hw, eps, apply_silu, stream)
}

// diff_conv2d_bf16 runs 2D convolution on NCHW BF16 tensors with optional bias.
pub fn diff_conv2d_bf16(x voidptr, weight voidptr, bias voidptr, out voidptr, n int, c_in int, h_in int, w_in int, c_out int, kh int, kw int, stride_h int, stride_w int, pad_h int, pad_w int, stream Stream) int {
	return C.es_diff_conv2d_bf16(x, weight, bias, out, n, c_in, h_in, w_in, c_out, kh, kw,
		stride_h, stride_w, pad_h, pad_w, stream)
}

// diff_upsample2d_nearest_bf16 performs nearest-neighbor 2D spatial upsampling on NCHW BF16 tensors.
pub fn diff_upsample2d_nearest_bf16(x voidptr, out voidptr, n int, c int, h_in int, w_in int, scale int, stream Stream) int {
	return C.es_diff_upsample2d_nearest_bf16(x, out, n, c, h_in, w_in, scale, stream)
}

// diff_qwen21_res_shortcut_bf16 adds a T=1 Qwen-Image 2.1 DupUp3D (mode=0) or AvgDown3D (mode=1) residual shortcut into out.
pub fn diff_qwen21_res_shortcut_bf16(x_copy voidptr, out voidptr, n int, in_c int, out_c int, h_in int, w_in int, factor_t int, factor_s int, mode int, stream Stream) int {
	return C.es_diff_qwen21_res_shortcut_bf16(x_copy, out, n, in_c, out_c, h_in, w_in,
		factor_t, factor_s, mode, stream)
}

// diff_channel_norm_bf16 normalizes (inverse=0) or denormalizes (inverse=1) NCHW BF16 tensors per channel.
pub fn diff_channel_norm_bf16(x voidptr, mean &f32, std &f32, out voidptr, n int, c int, hw int, inverse int, stream Stream) int {
	return C.es_diff_channel_norm_bf16(x, mean, std, out, n, c, hw, inverse, stream)
}

// diff_adaln_modulate_bf16 applies adaptive LayerNorm modulation: (1 + scale) * LN(x) + shift.
pub fn diff_adaln_modulate_bf16(x voidptr, shift voidptr, scale voidptr, out voidptr, rows int, dim int, eps f32, stream Stream) int {
	return C.es_diff_adaln_modulate_bf16(x, shift, scale, out, rows, dim, eps, stream)
}

// diff_gated_residual_bf16 computes out = residual + gate * x in BF16 with FP32 accumulation.
pub fn diff_gated_residual_bf16(residual voidptr, x voidptr, gate voidptr, out voidptr, rows int, dim int, stream Stream) int {
	return C.es_diff_gated_residual_bf16(residual, x, gate, out, rows, dim, stream)
}

// diff_mrope_3d_bf16 applies 3D multi-axis rotary positional embeddings in-place on BF16 Q/K vectors.
pub fn diff_mrope_3d_bf16(qk voidptr, pos_3d &i32, seq_len int, num_heads int, head_dim int, dim0 int, dim1 int, dim2 int, theta f32, stream Stream) int {
	return C.es_diff_mrope_3d_bf16(qk, pos_3d, seq_len, num_heads, head_dim, dim0, dim1,
		dim2, theta, stream)
}

// diff_mrope_4d_bf16 applies 4D multi-axis rotary positional embeddings in-place on BF16 Q/K vectors.
pub fn diff_mrope_4d_bf16(qk voidptr, pos_4d &i32, seq_len int, num_heads int, head_dim int, dim0 int, dim1 int, dim2 int, dim3 int, theta f32, stream Stream) int {
	return C.es_diff_mrope_4d_bf16(qk, pos_4d, seq_len, num_heads, head_dim, dim0, dim1,
		dim2, dim3, theta, stream)
}

// diff_mrope_3d_interleaved_bf16 applies 3D interleaved-pair rotary positional embeddings (Flux convention).
pub fn diff_mrope_3d_interleaved_bf16(qk voidptr, pos_3d &i32, seq_len int, num_heads int, head_dim int, dim0 int, dim1 int, dim2 int, theta f32, stream Stream) int {
	return C.es_diff_mrope_3d_interleaved_bf16(qk, pos_3d, seq_len, num_heads, head_dim,
		dim0, dim1, dim2, theta, stream)
}

// diff_mrope_4d_interleaved_bf16 applies 4D interleaved-pair rotary positional embeddings (Flux.3 convention).
pub fn diff_mrope_4d_interleaved_bf16(qk voidptr, pos_4d &i32, seq_len int, num_heads int, head_dim int, dim0 int, dim1 int, dim2 int, dim3 int, theta f32, stream Stream) int {
	return C.es_diff_mrope_4d_interleaved_bf16(qk, pos_4d, seq_len, num_heads, head_dim,
		dim0, dim1, dim2, dim3, theta, stream)
}

// diff_causal_mmdit_sdpa_bf16 computes scaled dot-product attention with an optional causal prefix.
pub fn diff_causal_mmdit_sdpa_bf16(q voidptr, k voidptr, v voidptr, out voidptr, q_len int, kv_len int, num_heads int, head_dim int, causal_prefix_len int, sm_scale f32, stream Stream) int {
	return C.es_diff_causal_mmdit_sdpa_bf16(q, k, v, out, q_len, kv_len, num_heads, head_dim,
		causal_prefix_len, sm_scale, stream)
}

// diff_lora_apply_bf16 adds scale * ((x @ A^T) @ B^T) onto out without mutating base weights.
pub fn diff_lora_apply_bf16(x voidptr, out voidptr, a_mat voidptr, b_mat voidptr, tmp_rank &f32, rows int, in_dim int, out_dim int, rank int, scale f32, stream Stream) int {
	return C.es_diff_lora_apply_bf16(x, out, a_mat, b_mat, tmp_rank, rows, in_dim, out_dim,
		rank, scale, stream)
}

// diff_cfg_combine_f32 combines unconditional and conditional FP32 predictions with optional rescale.
pub fn diff_cfg_combine_f32(uncond &f32, cond &f32, out &f32, n i64, guidance_scale f32, rescale_phi f32, stream Stream) int {
	return C.es_diff_cfg_combine_f32(uncond, cond, out, n, guidance_scale, rescale_phi,
		stream)
}

// diff_flow_euler_step_f32 computes out = x + dt * pred in FP32.
pub fn diff_flow_euler_step_f32(x &f32, pred &f32, out &f32, n i64, dt f32, stream Stream) int {
	return C.es_diff_flow_euler_step_f32(x, pred, out, n, dt, stream)
}

// diff_dpmpp_2m_step_f32 computes out = c_x * x + c_cur * d_cur + c_prev * d_prev in FP32.
pub fn diff_dpmpp_2m_step_f32(x &f32, d_cur &f32, d_prev &f32, out &f32, n i64, c_x f32, c_cur f32, c_prev f32, stream Stream) int {
	return C.es_diff_dpmpp_2m_step_f32(x, d_cur, d_prev, out, n, c_x, c_cur, c_prev, stream)
}

// diff_check_finite_bf16 counts NaN/Inf elements in a BF16 device buffer and writes the count to d_nonfinite_count.
pub fn diff_check_finite_bf16(x voidptr, n i64, d_nonfinite_count &i32, stream Stream) int {
	return C.es_diff_check_finite_bf16(x, n, d_nonfinite_count, stream)
}

// diff_check_finite_bf16_accum atomically adds the NaN/Inf count of x[0..n) to d_nonfinite_count without clearing it.
pub fn diff_check_finite_bf16_accum(x voidptr, n i64, d_nonfinite_count &i32, stream Stream) int {
	return C.es_diff_check_finite_bf16_accum(x, n, d_nonfinite_count, stream)
}

// diff_cast_bf16_f16 casts elements between BF16 and FP16 (dir=0: BF16->FP16, dir=1: FP16->BF16).
pub fn diff_cast_bf16_f16(src voidptr, dst voidptr, n i64, dir int, stream Stream) int {
	return C.es_diff_cast_bf16_f16(src, dst, n, dir, stream)
}

// diff_bf16_to_f16_row_prescale converts BF16 [rows, cols] to FP16 [rows, cols] with per-row power-of-2 prescaling.
pub fn diff_bf16_to_f16_row_prescale(src_bf16 voidptr, dst_f16 voidptr, d_row_exp &i32, rows i32, cols i32, stream Stream) int {
	return C.es_diff_bf16_to_f16_row_prescale(src_bf16, dst_f16, d_row_exp, rows, cols,
		stream)
}

// diff_f16_to_bf16_row_unscale converts FP16 [rows, cols] to BF16 [rows, cols] with per-row power-of-2 unscaling in FP32.
pub fn diff_f16_to_bf16_row_unscale(src_f16 voidptr, dst_bf16 voidptr, d_row_exp &i32, rows i32, cols i32, stream Stream) int {
	return C.es_diff_f16_to_bf16_row_unscale(src_f16, dst_bf16, d_row_exp, rows, cols,
		stream)
}

// diff_preproc_canny_u8 runs GPU Canny edge detection on an RGB8 HxWx3 image.
pub fn diff_preproc_canny_u8(rgb_in &u8, rgb_out &u8, scratch_f32 &f32, h int, w int, low_thresh f32, high_thresh f32, stream Stream) int {
	return C.es_diff_preproc_canny_u8(rgb_in, rgb_out, scratch_f32, h, w, low_thresh,
		high_thresh, stream)
}

// diff_preproc_scribble_u8 produces a binarized/dilated scribble conditioning map on an RGB8 image.
pub fn diff_preproc_scribble_u8(rgb_in &u8, rgb_out &u8, h int, w int, invert int, dilate_radius int, threshold u8, stream Stream) int {
	return C.es_diff_preproc_scribble_u8(rgb_in, rgb_out, h, w, invert, dilate_radius,
		threshold, stream)
}

// diff_preproc_softedge_u8 produces softedge (mode_lineart=0) or lineart (mode_lineart=1) maps on an RGB8 image.
pub fn diff_preproc_softedge_u8(rgb_in &u8, rgb_out &u8, h int, w int, gain f32, mode_lineart int, stream Stream) int {
	return C.es_diff_preproc_softedge_u8(rgb_in, rgb_out, h, w, gain, mode_lineart, stream)
}

// diff_preproc_tile_u8 produces a box-blurred tile conditioning map on an RGB8 image.
pub fn diff_preproc_tile_u8(rgb_in &u8, rgb_out &u8, h int, w int, blur_radius int, stream Stream) int {
	return C.es_diff_preproc_tile_u8(rgb_in, rgb_out, h, w, blur_radius, stream)
}

// diff_rmsnorm_bf16 applies BF16 RMSNorm with optional learned weight and fused residual addition.
pub fn diff_rmsnorm_bf16(x voidptr, weight voidptr, residual_in voidptr, residual_out voidptr, out voidptr, rows int, dim int, eps f32, add_residual int, stream Stream) int {
	return C.es_diff_rmsnorm_bf16(x, weight, residual_in, residual_out, out, rows, dim,
		eps, add_residual, stream)
}

// diff_rmsnorm_per_head_bf16 applies in-place per-head QK RMSNorm on BF16 [rows, num_heads, head_dim].
pub fn diff_rmsnorm_per_head_bf16(x voidptr, weight voidptr, rows int, num_heads int, head_dim int, eps f32, stream Stream) int {
	return C.es_diff_rmsnorm_per_head_bf16(x, weight, rows, num_heads, head_dim, eps,
		stream)
}

// diff_layernorm_bf16 applies affine LayerNorm on BF16 [rows, dim] with optional gamma/beta.
pub fn diff_layernorm_bf16(x voidptr, gamma voidptr, beta voidptr, out voidptr, rows int, dim int, eps f32, stream Stream) int {
	return C.es_diff_layernorm_bf16(x, gamma, beta, out, rows, dim, eps, stream)
}

// diff_swiglu_bf16 computes fused silu(gate)*up (use_gelu=0) or gelu_tanh(gate)*up (use_gelu!=0) in BF16.
pub fn diff_swiglu_bf16(gate voidptr, up voidptr, out voidptr, rows int, inter_dim int, use_gelu int, stream Stream) int {
	return C.es_diff_swiglu_bf16(gate, up, out, rows, inter_dim, use_gelu, stream)
}

// diff_act_bf16 applies elementwise BF16 activation (0=SiLU, 1=GELU_tanh, 2=QuickGELU, 3=ReLU).
pub fn diff_act_bf16(x voidptr, out voidptr, n i64, act_kind int, stream Stream) int {
	return C.es_diff_act_bf16(x, out, n, act_kind, stream)
}

// diff_add_bias_bf16 computes out = a + scale_b * b in BF16 with optional [dim] broadcast on b.
pub fn diff_add_bias_bf16(a voidptr, b voidptr, out voidptr, rows int, dim int, b_is_broadcast int, scale_b f32, stream Stream) int {
	return C.es_diff_add_bias_bf16(a, b, out, rows, dim, b_is_broadcast, scale_b, stream)
}

// diff_sinusoidal_embed_bf16 computes a device-side sinusoidal timestep embedding in BF16 [dim].
pub fn diff_sinusoidal_embed_bf16(t_val f32, out voidptr, dim int, max_period f32, scale f32, flip_sin_to_cos int, stream Stream) int {
	return C.es_diff_sinusoidal_embed_bf16(t_val, out, dim, max_period, scale, flip_sin_to_cos,
		stream)
}

// diff_embed_lookup_bf16 gathers BF16 token embeddings with zero-emission bounds checking.
pub fn diff_embed_lookup_bf16(d_token_ids &i32, embed_w voidptr, out voidptr, seq_len int, hidden_dim int, vocab_size int, stream Stream) int {
	return C.es_diff_embed_lookup_bf16(d_token_ids, embed_w, out, seq_len, hidden_dim,
		vocab_size, stream)
}

// diff_cast_bf16_f32 casts elements between BF16 and FP32 (f32_to_bf16=0: BF16->FP32, 1: FP32->BF16).
pub fn diff_cast_bf16_f32(src voidptr, dst voidptr, n i64, f32_to_bf16 int, stream Stream) int {
	return C.es_diff_cast_bf16_f32(src, dst, n, f32_to_bf16, stream)
}

// diff_linear_bf16 computes out = x @ w^T + bias via native BF16 TensorCore cuBLAS GEMM (FP32 compute).
pub fn diff_linear_bf16(x voidptr, w voidptr, bias voidptr, out voidptr, rows int, k_dim int, n_dim int, stream Stream) int {
	return C.es_diff_linear_bf16(x, w, bias, out, rows, k_dim, n_dim, stream)
}

// diff_gqa_sdpa_bf16 computes GQA / cross-attention / causal FlashAttention in BF16 with FP32 softmax.
pub fn diff_gqa_sdpa_bf16(q voidptr, k voidptr, v voidptr, out voidptr, q_len int, kv_len int, num_q_heads int, num_kv_heads int, head_dim int, is_causal int, sm_scale f32, stream Stream) int {
	return C.es_diff_gqa_sdpa_bf16(q, k, v, out, q_len, kv_len, num_q_heads, num_kv_heads,
		head_dim, is_causal, sm_scale, stream)
}

// diff_fa3_bf16 runs 3-stage warp-specialized BF16 FlashAttention-3 over BSHD tensors.
pub fn diff_fa3_bf16(out voidptr, q voidptr, k voidptr, v voidptr, batch i32, q_len i32, kv_len i32, n_q_heads i32, n_kv_heads i32, head_dim i32, scale f32, is_causal i32, force_bf16_path i32, stream Stream) int {
	return C.es_diff_fa3_bf16(out, q, k, v, batch, q_len, kv_len, n_q_heads, n_kv_heads,
		head_dim, scale, is_causal, force_bf16_path, stream)
}

// diff_fa3_fp8 runs 3-stage warp-specialized FP8 E4M3 FlashAttention-3 with optional Hadamard transform.
pub fn diff_fa3_fp8(out voidptr, q voidptr, k voidptr, v voidptr, batch i32, q_len i32, kv_len i32, n_q_heads i32, n_kv_heads i32, head_dim i32, scale f32, is_causal i32, use_hadamard i32, force_bf16_path i32, stream Stream) int {
	return C.es_diff_fa3_fp8(out, q, k, v, batch, q_len, kv_len, n_q_heads, n_kv_heads,
		head_dim, scale, is_causal, use_hadamard, force_bf16_path, stream)
}

// diff_sage_attn2_bf16 runs 3-stage SageAttention2 (INT8 QK^T + FP8/BF16 P*V with smoothing).
pub fn diff_sage_attn2_bf16(out voidptr, q voidptr, k voidptr, v voidptr, batch i32, q_len i32, kv_len i32, n_q_heads i32, n_kv_heads i32, head_dim i32, scale f32, is_causal i32, force_sm87_pv_bf16 i32, stream Stream) int {
	return C.es_diff_sage_attn2_bf16(out, q, k, v, batch, q_len, kv_len, n_q_heads, n_kv_heads,
		head_dim, scale, is_causal, force_sm87_pv_bf16, stream)
}

// diff_svdquant_pack_w4 packs BF16 weights [n, k] into group-scaled INT4 nibbles.
pub fn diff_svdquant_pack_w4(w_bf16 voidptr, w_packed &u8, w_scale &f32, w_zero &f32, n i32, k i32, group_size i32, stream Stream) int {
	return C.es_diff_svdquant_pack_w4(w_bf16, w_packed, w_scale, w_zero, n, k, group_size,
		stream)
}

// diff_svdquant_quant_act_w4 dynamically quantizes BF16 activations [m, k] into group-scaled INT4.
pub fn diff_svdquant_quant_act_w4(x_bf16 voidptr, x_packed &u8, x_scale &f32, x_zero &f32, m i32, k i32, group_size i32, stream Stream) int {
	return C.es_diff_svdquant_quant_act_w4(x_bf16, x_packed, x_scale, x_zero, m, k,
		group_size, stream)
}

// diff_svdquant_w4a4_bf16 runs fused SVDQuant W4A4 __dp4a GEMM with BF16 low-rank residual branch.
pub fn diff_svdquant_w4a4_bf16(x_bf16 voidptr, w_packed &u8, w_scale &f32, w_zero &f32, l1_bf16 voidptr, l2_bf16 voidptr, bias_bf16 voidptr, out_bf16 voidptr, x_packed_scratch &u8, x_scale_scratch &f32, x_zero_scratch &f32, tmp_lr_scratch &f32, m i32, n i32, k i32, group_size i32, rank i32, symmetric i32, stream Stream) int {
	return C.es_diff_svdquant_w4a4_bf16(x_bf16, w_packed, w_scale, w_zero, l1_bf16, l2_bf16,
		bias_bf16, out_bf16, x_packed_scratch, x_scale_scratch, x_zero_scratch,
		tmp_lr_scratch, m, n, k, group_size, rank, symmetric, stream)
}

// diff_linear_fp8_e4m3_bf16 runs FP8 E4M3 linear projection with dynamic per-token activation scaling.
pub fn diff_linear_fp8_e4m3_bf16(x_bf16 voidptr, w_fp8 &u8, w_scale &f32, bias_bf16 voidptr, out_bf16 voidptr, x_fp8_scratch &u8, x_scale_scratch &f32, m i32, k i32, n i32, force_sm87_path i32, stream Stream) int {
	return C.es_diff_linear_fp8_e4m3_bf16(x_bf16, w_fp8, w_scale, bias_bf16, out_bf16,
		x_fp8_scratch, x_scale_scratch, m, k, n, force_sm87_path, stream)
}

// diff_heun_step_f32 computes out = x + 0.5 * dt * (d1 + d2) in FP32.
pub fn diff_heun_step_f32(x &f32, d1 &f32, d2 &f32, out &f32, n i64, dt f32, stream Stream) int {
	return C.es_diff_heun_step_f32(x, d1, d2, out, n, dt, stream)
}

// diff_unipc_bh2_step_f32 runs a UniPC BH2 predictor or corrector step in half log-SNR space.
pub fn diff_unipc_bh2_step_f32(x &f32, d_cur &f32, d_prev &f32, out &f32, n i64, alpha_prev f32, sigma_prev f32, alpha_cur f32, sigma_cur f32, h_prev f32, is_corrector i32, stream Stream) int {
	return C.es_diff_unipc_bh2_step_f32(x, d_cur, d_prev, out, n, alpha_prev, sigma_prev,
		alpha_cur, sigma_cur, h_prev, is_corrector, stream)
}

// diff_euler_a_step_f32 runs an ancestral Euler step with deterministic Philox4x32-10 noise.
pub fn diff_euler_a_step_f32(x &f32, d &f32, out &f32, n i64, sigma_from f32, sigma_to f32, eta f32, seed u64, step_idx u32, stream Stream) int {
	return C.es_diff_euler_a_step_f32(x, d, out, n, sigma_from, sigma_to, eta, seed,
		step_idx, stream)
}

// diff_dpmpp_2m_sde_step_f32 runs a DPM++ 2M SDE step with deterministic Philox4x32-10 noise.
pub fn diff_dpmpp_2m_sde_step_f32(x &f32, d_cur &f32, d_prev &f32, out &f32, n i64, sigma_prev f32, sigma_cur f32, h_prev f32, eta f32, seed u64, step_idx u32, stream Stream) int {
	return C.es_diff_dpmpp_2m_sde_step_f32(x, d_cur, d_prev, out, n, sigma_prev, sigma_cur,
		h_prev, eta, seed, step_idx, stream)
}

// diff_ddim_step_f32 runs a DDIM step with optional eta > 0 stochasticity via Philox4x32-10 RNG.
pub fn diff_ddim_step_f32(x &f32, eps_pred &f32, out &f32, n i64, alpha_bar_t f32, alpha_bar_prev f32, eta f32, seed u64, step_idx u32, stream Stream) int {
	return C.es_diff_ddim_step_f32(x, eps_pred, out, n, alpha_bar_t, alpha_bar_prev, eta,
		seed, step_idx, stream)
}

// diff_tanh_bf16 applies exact FP32 tanhf(x) elementwise on BF16 tensors (supports x == out).
pub fn diff_tanh_bf16(x voidptr, out voidptr, n i64, stream Stream) int {
	return C.es_diff_tanh_bf16(x, out, n, stream)
}

// diff_sinusoidal_embed_ex_bf16 computes batched BF16 sinusoidal timestep embeddings [batch, dim].
pub fn diff_sinusoidal_embed_ex_bf16(timesteps &f32, out voidptr, batch i32, dim i32, max_period f32, flip_sin_to_cos i32, denom_minus_one i32, stream Stream) int {
	return C.es_diff_sinusoidal_embed_ex_bf16(timesteps, out, batch, dim, max_period,
		flip_sin_to_cos, denom_minus_one, stream)
}

// diff_velocity_to_x0_f32 computes out[i] = x[i] - sigma * v[i] in FP32.
pub fn diff_velocity_to_x0_f32(x &f32, v &f32, out &f32, n i64, sigma f32, stream Stream) int {
	return C.es_diff_velocity_to_x0_f32(x, v, out, n, sigma, stream)
}

// diff_gated_res_adaln_bf16 fuses res = residual + gate*x and norm_out = (1+scale)*LN(res)+shift.
pub fn diff_gated_res_adaln_bf16(residual voidptr, x voidptr, gate voidptr, shift voidptr, scale voidptr, res_out voidptr, norm_out voidptr, rows i32, dim i32, eps f32, stream Stream) int {
	return C.es_diff_gated_res_adaln_bf16(residual, x, gate, shift, scale, res_out, norm_out,
		rows, dim, eps, stream)
}

// diff_fp8_e4m3_to_bf16 converts FP8 E4M3FN bytes losslessly to BF16 (NaN/zero/subnormal safe).
pub fn diff_fp8_e4m3_to_bf16(src_fp8 &u8, dst_bf16 voidptr, n i64, stream Stream) int {
	return C.es_diff_fp8_e4m3_to_bf16(src_fp8, dst_bf16, n, stream)
}

// diff_transpose_2d_bf16 transposes a 2D BF16 matrix [rows, cols] -> [cols, rows] out-of-place.
pub fn diff_transpose_2d_bf16(src voidptr, dst voidptr, rows i32, cols i32, stream Stream) int {
	return C.es_diff_transpose_2d_bf16(src, dst, rows, cols, stream)
}

// diff_patchify_bf16 packs NCHW [n, c, h, w] BF16 into tokens [n, (h/p)*(w/p), c*p*p].
pub fn diff_patchify_bf16(src voidptr, dst voidptr, n i32, c i32, h i32, w i32, patch_size i32, stream Stream) int {
	return C.es_diff_patchify_bf16(src, dst, n, c, h, w, patch_size, stream)
}

// diff_unpatchify_bf16 unpacks tokens [n, (h/p)*(w/p), c*p*p] BF16 into NCHW [n, c, h, w].
pub fn diff_unpatchify_bf16(src voidptr, dst voidptr, n i32, c i32, h i32, w i32, patch_size i32, stream Stream) int {
	return C.es_diff_unpatchify_bf16(src, dst, n, c, h, w, patch_size, stream)
}

// diff_softmax_rows_bf16 computes online stable row softmax with optional additive bias.
pub fn diff_softmax_rows_bf16(x voidptr, bias voidptr, out voidptr, rows i32, cols i32, bias_rows i32, scale f32, stream Stream) int {
	return C.es_diff_softmax_rows_bf16(x, bias, out, rows, cols, bias_rows, scale, stream)
}

// diff_eps_v_to_x0_f32 converts prediction to x0 in FP32 (0=eps, 1=v_prediction, 2=flow).
pub fn diff_eps_v_to_x0_f32(x &f32, pred &f32, out &f32, n i64, alpha f32, sigma f32, pred_kind i32, stream Stream) int {
	return C.es_diff_eps_v_to_x0_f32(x, pred, out, n, alpha, sigma, pred_kind, stream)
}

// diff_edm_precond_f32 computes out = c_skip*x + c_out*model_out in FP32.
pub fn diff_edm_precond_f32(x &f32, model_out &f32, out &f32, n i64, c_skip f32, c_out f32, stream Stream) int {
	return C.es_diff_edm_precond_f32(x, model_out, out, n, c_skip, c_out, stream)
}

// diff_ddim_x0_to_eps_f32 computes zero-sigma-safe (x - alpha*x0)/sigma in FP32.
pub fn diff_ddim_x0_to_eps_f32(x &f32, x0 &f32, out &f32, n i64, alpha f32, sigma f32, stream Stream) int {
	return C.es_diff_ddim_x0_to_eps_f32(x, x0, out, n, alpha, sigma, stream)
}

// diff_fill_u16 fills a device uint16 buffer with a constant value.
pub fn diff_fill_u16(dst &u16, value u16, n i64, stream Stream) int {
	return C.es_diff_fill_u16(dst, value, n, stream)
}

// diff_broadcast_f32 broadcasts a scalar f32 value across a device buffer.
pub fn diff_broadcast_f32(dst &f32, value f32, n i64, stream Stream) int {
	return C.es_diff_broadcast_f32(dst, value, n, stream)
}

// diff_lora_apply_bf16_checked runs bounds-checked BF16 LoRA update: out += scale * (x @ A^T) @ B^T.
pub fn diff_lora_apply_bf16_checked(x voidptr, out voidptr, a_mat voidptr, b_mat voidptr, tmp_rank voidptr, tmp_rank_bytes u64, rows i32, in_dim i32, out_dim i32, rank i32, scale f32, stream Stream) int {
	return C.es_diff_lora_apply_bf16_checked(x, out, a_mat, b_mat, tmp_rank, tmp_rank_bytes,
		rows, in_dim, out_dim, rank, scale, stream)
}

// diff_spectral_balance_bf16 applies GPU FreeU spectral balance directly in BF16.
pub fn diff_spectral_balance_bf16(backbone_in voidptr, backbone_out voidptr, b_ch i32, skip_in voidptr, skip_out voidptr, s_ch i32, h i32, w i32, b_gain f32, s_gain f32, stream Stream) int {
	return C.es_diff_spectral_balance_bf16(backbone_in, backbone_out, b_ch, skip_in, skip_out,
		s_ch, h, w, b_gain, s_gain, stream)
}

// diff_resize_nchw_bilinear_f32 performs align-corners bilinear resize on NCHW FP32 tensors.
pub fn diff_resize_nchw_bilinear_f32(src &f32, dst &f32, c i32, src_h i32, src_w i32, dst_h i32, dst_w i32, stream Stream) int {
	return C.es_diff_resize_nchw_bilinear_f32(src, dst, c, src_h, src_w, dst_h, dst_w, stream)
}

// diff_inpaint_blend_spatial_f32 blends out = m*x_next + (1-m)*known with 1-ch spatial mask and optional soft-blend shaping.
pub fn diff_inpaint_blend_spatial_f32(x_next &f32, known &f32, mask_1ch &f32, out &f32, c i32, hw i32, soft_enabled i32, step_frac f32, schedule_bias f32, transition_contrast f32, preservation_strength f32, stream Stream) int {
	return C.es_diff_inpaint_blend_spatial_f32(x_next, known, mask_1ch, out, c, hw, soft_enabled,
		step_frac, schedule_bias, transition_contrast, preservation_strength, stream)
}

// diff_rel_l1_delta_f32 computes scalar sum(|curr-prev|)/(sum(|prev|)+norm_eps) in FP64 accumulation on GPU.
pub fn diff_rel_l1_delta_f32(curr &f32, prev &f32, n i64, norm_eps f64, d_out_rel_l1 &f32, d_tmp_pair &f64, stream Stream) int {
	return C.es_diff_rel_l1_delta_f32(curr, prev, n, norm_eps, d_out_rel_l1, d_tmp_pair, stream)
}

// diff_swiglu_strided_bf16 runs row-strided fused SwiGLU (use_gelu=0) or GeGLU (use_gelu!=0) without splitting copies.
pub fn diff_swiglu_strided_bf16(input voidptr, row_stride i32, gate_off i32, up_off i32, out voidptr, rows i32, inter_dim i32, use_gelu i32, stream Stream) int {
	return C.es_diff_swiglu_strided_bf16(input, row_stride, gate_off, up_off, out, rows,
		inter_dim, use_gelu, stream)
}

// diff_scatter_kv_pair_bf16 scatters cond/uncond K/V BF16 image tokens into KV buffers in 1 launch.
pub fn diff_scatter_kv_pair_bf16(k_dst voidptr, v_dst voidptr, k_cond_img voidptr, v_cond_img voidptr, k_unc_img voidptr, v_unc_img voidptr, dst_cond_off_elems i64, dst_unc_off_elems i64, img_elems i64, stream Stream) int {
	return C.es_diff_scatter_kv_pair_bf16(k_dst, v_dst, k_cond_img, v_cond_img, k_unc_img,
		v_unc_img, dst_cond_off_elems, dst_unc_off_elems, img_elems, stream)
}

// diff_pack_control_129_bf16 packs [64,H,W] BF16 control latent + optional F32 raw_mask + optional [64,H,W] BF16 init latent into [H*W, 129] BF16.
pub fn diff_pack_control_129_bf16(ctrl_nchw_bf16 voidptr, raw_mask_hw &f32, init_nchw_bf16 voidptr, out_tok_129_bf16 voidptr, z_ch i32, hw i32, stream Stream) int {
	return C.es_diff_pack_control_129_bf16(ctrl_nchw_bf16, raw_mask_hw, init_nchw_bf16,
		out_tok_129_bf16, z_ch, hw, stream)
}

// diff_taylorseer_record_f32 records a keyframe FP32 tensor [n] into a [order+1, n] device TaylorSeer derivative ring buffer.
pub fn diff_taylorseer_record_f32(curr &f32, ring_buf &f32, order i32, step_gap i32, n i64, stream Stream) int {
	return C.es_diff_taylorseer_record_f32(curr, ring_buf, order, step_gap, n, stream)
}

// diff_taylorseer_forecast_f32 forecasts an FP32 tensor [n] from a [valid_order+1, n] device TaylorSeer derivative ring buffer.
pub fn diff_taylorseer_forecast_f32(ring_buf &f32, out &f32, valid_order i32, delta_steps i32, n i64, stream Stream) int {
	return C.es_diff_taylorseer_forecast_f32(ring_buf, out, valid_order, delta_steps, n,
		stream)
}

// diff_pag_combine_f32 applies GPU-resident Perturbed-Attention Guidance (PAG) combine in FP32.
pub fn diff_pag_combine_f32(cond &f32, uncond &f32, pert &f32, out &f32, cfg_scale f32, pag_scale f32, n i64, stream Stream) int {
	return C.es_diff_pag_combine_f32(cond, uncond, pert, out, cfg_scale, pag_scale, n,
		stream)
}

// diff_cfg_zero_star_f32 applies GPU-resident CFG-Zero* optimal-scale guidance in FP32 with FP64 reduction.
pub fn diff_cfg_zero_star_f32(cond &f32, uncond &f32, out &f32, cfg_scale f32, d_tmp_pair &f64, n i64, stream Stream) int {
	return C.es_diff_cfg_zero_star_f32(cond, uncond, out, cfg_scale, d_tmp_pair, n, stream)
}

// --- Merged from src/cuda/ffi_image_ops.v (RGBA u8 image ops) ---
// RGBA u8 GPU image-ops C ABI declarations (interleaved [h, w, 4], optional u8 [h, w] mask).
// Argument order and widths match kernels/include/es_kernels/diffusion_ops.h (i32 for int32_t).
fn C.es_diff_img_tone_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, params_24 &f32, lut_rgb_768 &u8, stream voidptr) i32
fn C.es_diff_img_blur_sharpen_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, radius f32, amount f32, threshold f32, angle_deg f32, stream voidptr) i32
fn C.es_diff_img_fx_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, lut_rgb_768 &u8, stream voidptr) i32
fn C.es_diff_img_warp_rgba_u8(src &u8, dst &u8, w i32, h i32, mode i32, inv_h_9 &f32, strokes_7n &f32, num_strokes i32, stream voidptr) i32
fn C.es_diff_img_select_morph_u8(rgba &u8, mask_a &u8, mask_b &u8, dst_mask &u8, w i32, h i32, mode i32, params_8 &f32, stream voidptr) i32
fn C.es_diff_img_retouch_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, pts_2n &f32, num_pts i32, stream voidptr) i32

// diff_img_tone_rgba_u8 applies levels, curve LUT, white balance, shadows/highlights,
// color balance, vibrance, HSL, and bitmask tone ops on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_tone_rgba_u8(src &u8, dst &u8, mask &u8, w int, h int, params_24 &f32, lut_rgb_768 &u8, stream Stream) int {
	return C.es_diff_img_tone_rgba_u8(src, dst, mask, i32(w), i32(h), params_24, lut_rgb_768,
		stream)
}

// diff_img_blur_sharpen_rgba_u8 runs Gaussian (0), motion (1), surface/bilateral (2),
// or unsharp mask (3) filtering on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_blur_sharpen_rgba_u8(src &u8, dst &u8, mask &u8, w int, h int, mode int, radius f32, amount f32, threshold f32, angle_deg f32, stream Stream) int {
	return C.es_diff_img_blur_sharpen_rgba_u8(src, dst, mask, i32(w), i32(h), i32(mode),
		radius, amount, threshold, angle_deg, stream)
}

// diff_img_fx_rgba_u8 runs vignette (0), grain (1), pixelate (2), gradient_map (3),
// drop_shadow (4), outer_glow (5), or stroke (6) on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_fx_rgba_u8(src &u8, dst &u8, mask &u8, w int, h int, mode int, params_12 &f32, lut_rgb_768 &u8, stream Stream) int {
	return C.es_diff_img_fx_rgba_u8(src, dst, mask, i32(w), i32(h), i32(mode), params_12,
		lut_rgb_768, stream)
}

// diff_img_warp_rgba_u8 runs perspective homography (0) or liquify strokes (1)
// on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_warp_rgba_u8(src &u8, dst &u8, w int, h int, mode int, inv_h_9 &f32, strokes_7n &f32, num_strokes int, stream Stream) int {
	return C.es_diff_img_warp_rgba_u8(src, dst, i32(w), i32(h), i32(mode), inv_h_9, strokes_7n,
		i32(num_strokes), stream)
}

// diff_img_select_morph_u8 runs color_range (0), invert (1), grow (2), shrink (3),
// feather (4), border (5), union (6), subtract (7), or intersect (8) on u8 [h, w] masks.
pub fn diff_img_select_morph_u8(rgba &u8, mask_a &u8, mask_b &u8, dst_mask &u8, w int, h int, mode int, params_8 &f32, stream Stream) int {
	return C.es_diff_img_select_morph_u8(rgba, mask_a, mask_b, dst_mask, i32(w), i32(h),
		i32(mode), params_8, stream)
}

// diff_img_retouch_rgba_u8 runs brush (0), eraser (1), clone (2), heal (3), dodge (4),
// burn (5), gradient (6), or solid_fill (7) on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_retouch_rgba_u8(src &u8, dst &u8, mask &u8, w int, h int, mode int, params_12 &f32, pts_2n &f32, num_pts int, stream Stream) int {
	return C.es_diff_img_retouch_rgba_u8(src, dst, mask, i32(w), i32(h), i32(mode), params_12,
		pts_2n, i32(num_pts), stream)
}

// --- Merged from src/cuda/ffi_image_synth.v (image synthesis ops) ---
// Image-synthesis GPU kernel C ABI declarations matching kernels/include/es_kernels/image_synth_ops.h.
fn C.es_patchmatch_vote_f32(src_rgb &f32, nnf_xy &i32, nnf_dist &f32, mask &u8, dst_rgb &f32, w i32, h i32, patch_radius i32, weight_sigma f32, stream voidptr) int
fn C.es_jbu_mask_upsample_f32(low_mask &f32, guide_rgb &f32, out_mask &f32, low_w i32, low_h i32, high_w i32, high_h i32, radius i32, sigma_spatial f32, sigma_range f32, stream voidptr) int
fn C.es_geodesic_feather_step_f32(dist_in &f32, guide_rgb &f32, seed_mask &u8, dist_out &f32, w i32, h i32, spatial_step f32, color_weight f32, stream voidptr) int
fn C.es_premul_area_downscale_u8(src_rgba &u8, dst_rgba &u8, src_w i32, src_h i32, dst_w i32, dst_h i32, stream voidptr) int
fn C.es_lindeberg_gauss_sep_f32(src &f32, tmp &f32, dst &f32, w i32, h i32, channels i32, sigma f32, radius i32, stream voidptr) int

// patchmatch_vote_f32 runs parallel gather-based patch voting accumulation on [h, w, 3] RGB f32.
pub fn patchmatch_vote_f32(src_rgb &f32, nnf_xy &i32, nnf_dist &f32, mask &u8, dst_rgb &f32, w int, h int, patch_radius int, weight_sigma f32, stream Stream) int {
	$if cuda ? {
		return C.es_patchmatch_vote_f32(src_rgb, nnf_xy, nnf_dist, mask, dst_rgb, i32(w),
			i32(h), i32(patch_radius), weight_sigma, stream)
	} $else {
		return es_err_unsupported
	}
}

// jbu_mask_upsample_f32 runs uniform-window-skipping Joint-Bilateral Mask Upsampling.
pub fn jbu_mask_upsample_f32(low_mask &f32, guide_rgb &f32, out_mask &f32, low_w int, low_h int, high_w int, high_h int, radius int, sigma_spatial f32, sigma_range f32, stream Stream) int {
	$if cuda ? {
		return C.es_jbu_mask_upsample_f32(low_mask, guide_rgb, out_mask, i32(low_w), i32(low_h),
			i32(high_w), i32(high_h), i32(radius), sigma_spatial, sigma_range, stream)
	} $else {
		return es_err_unsupported
	}
}

// geodesic_feather_step_f32 runs one parallel gradient-weighted 8-connected geodesic relaxation step.
pub fn geodesic_feather_step_f32(dist_in &f32, guide_rgb &f32, seed_mask &u8, dist_out &f32, w int, h int, spatial_step f32, color_weight f32, stream Stream) int {
	$if cuda ? {
		return C.es_geodesic_feather_step_f32(dist_in, guide_rgb, seed_mask, dist_out,
			i32(w), i32(h), spatial_step, color_weight, stream)
	} $else {
		return es_err_unsupported
	}
}

// premul_area_downscale_u8 runs premultiplied-alpha exact box-area downscaling for RGBA8 images.
pub fn premul_area_downscale_u8(src_rgba &u8, dst_rgba &u8, src_w int, src_h int, dst_w int, dst_h int, stream Stream) int {
	$if cuda ? {
		return C.es_premul_area_downscale_u8(src_rgba, dst_rgba, i32(src_w), i32(src_h),
			i32(dst_w), i32(dst_h), stream)
	} $else {
		return es_err_unsupported
	}
}

// lindeberg_gauss_sep_f32 runs separable exact discrete scale-space Gaussian convolution (H + V).
pub fn lindeberg_gauss_sep_f32(src &f32, tmp &f32, dst &f32, w int, h int, channels int, sigma f32, radius int, stream Stream) int {
	$if cuda ? {
		return C.es_lindeberg_gauss_sep_f32(src, tmp, dst, i32(w), i32(h), i32(channels),
			sigma, i32(radius), stream)
	} $else {
		return es_err_unsupported
	}
}
