module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

// MXFP4/NVFP4 quantization, LoRA-interleaved MMA, EXL3 dual-dp4a GEMV & coop MoE,
// Log2 conditional-rescale & Split-D M4N2 attention, Cauchy-Schwarz cert top-k,
// LongRoPE frequency-switch guard, Euler-tree GDN, and Philox Gumbel-Max sampler.
fn C.es_moe_nvfp4_dynamic_quant_f16(x_f16 voidptr, out_fp4 &u8, out_sf_ue4m3 &u8, out_token_scales &f32, rows i32, k_dim i32, stream voidptr) int
fn C.es_ue8m0_ceil_scale_quant_f16(x_f16 voidptr, out_q &u8, out_sf_ue8m0 &u8, out_sf_inv &f32, active_rows i32, padded_rows i32, k_dim i32, is_fp8 i32, stream voidptr) int
fn C.es_lora_interleaved_w4a4_mma_f16(a_fp4 &u8, a_sf_ue4m3 &u8, b_fp4 &u8, b_sf_ue4m3 &u8, lora_a_f16 voidptr, lora_u_f16 voidptr, out_f16 voidptr, m_dim i32, n_dim i32, k_dim i32, r_dim i32, alpha f32, lora_scale f32, stream voidptr) int
fn C.es_mxfp4_fp8_int8_dequant_f16(w_fp4_u32 &u32, sf_ue8m0_u32 &u32, out_q8 &u8, num_groups i32, mode_int8 i32, exp_bias_shift i32, stream voidptr) int
fn C.es_sm120_multiwarp_mxmma_f16(a_fp4 &u8, a_sf &u8, b_fp4 &u8, b_sf &u8, out_f16 voidptr, m_dim i32, n_dim i32, k_dim i32, scale_vec_mode i32, alpha f32, stream voidptr) int
fn C.es_swap_ab_masked_moe_gemm_f16(a_fp4 &u8, a_sf_ue4m3 &u8, b_fp4 &u8, b_sf_ue4m3 &u8, masked_m &i32, out_f16 voidptr, num_experts i32, m_max i32, n_dim i32, k_dim i32, alpha f32, stream voidptr) int
fn C.es_exl3_dual_dp4a_mul1_gemv_f16(x_f16 voidptr, trellis_u32 &u32, y_f16 voidptr, m_dim i32, k_dim i32, n_dim i32, bits2 i32, residual_mode i32, stream voidptr) int
fn C.es_exl3_coop_decode_moe_f16(x_f16 voidptr, expert_ids &i32, routing_weights &f32, gate_trellis voidptr, up_trellis voidptr, down_trellis voidptr, gate_suh voidptr, gate_svh voidptr, up_svh voidptr, down_suh voidptr, down_svh voidptr, shared_gate_w_f16 voidptr, shared_out_f16 voidptr, out_f16 voidptr, scratch_f32 &f32, scratch_i32 &i32, bsz i32, top_k i32, hidden_dim i32, inter_dim i32, bits2 i32, gated i32, stream voidptr) int
fn C.es_attn_log2_cond_rescale_f16(q voidptr, k voidptr, v voidptr, out voidptr, d_rescale_cnt &u64, d_tile_cnt &u64, bsz i32, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, fp8_v_scale f32, causal i32, q_offset i32, stream voidptr) int
fn C.es_attn_splitd_m4n2_f16(q voidptr, k voidptr, v voidptr, out voidptr, bsz i32, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal i32, q_offset i32, stream voidptr) int
fn C.es_kv_cauchy_schwarz_build_err_f16(keys_exact voidptr, keys_q8 &i8, row_scales &f32, out_err_pad &f32, num_rows i32, dim i32, stream voidptr) int
fn C.es_kv_cauchy_schwarz_cert_topk_f16(queries voidptr, keys_q8 &i8, row_scales &f32, err_pad &f32, keys_exact voidptr, out_indices &i32, out_scores &f32, out_refined_cnt &i32, num_queries i32, num_rows i32, dim i32, top_k i32, disable_cert_refinement i32, stream voidptr) int
fn C.es_longrope_freq_switch_guard_f16(x voidptr, out voidptr, positions &i32, short_factors &f32, long_factors &f32, d_active_regime &i32, d_mismatch_flag &i32, num_tokens i32, num_heads i32, head_dim i32, rotary_dim i32, base_theta f32, original_max_pos i32, total_seq_len i32, cached_regime_id i32, lock_long_regime i32, stream voidptr) int
fn C.es_gdn_euler_tree_conv1d_f32(in_proj &f32, conv_state &f32, conv_weight &f32, conv_bias &f32, parent &i32, out_conv &f32, bsz i32, tree_size i32, channels i32, apply_silu i32, stream voidptr) int
fn C.es_gdn_euler_tree_wy_verify_f32(q &f32, k &f32, v &f32, g &f32, beta &f32, h0 &f32, trie_start &i32, trie_end &i32, out &f32, bsz i32, tree_size i32, num_k_heads i32, num_v_heads i32, head_dim_k i32, head_dim_v i32, stream voidptr) int
fn C.es_gdn_decay_halflife_telemetry_f32(a_log &f32, dt_bias &f32, in_proj_a &f32, in_proj_b &f32, token_pos &i32, state &f32, state_pos i32, out_lambda_static &f32, out_beta_open &f32, out_g_mean &f32, out_half_life &f32, out_state_rms &f32, out_bucket_rms_sum &f32, out_bucket_rms_cnt &u32, out_bucket_beta_sum &f32, out_bucket_g_sum &f32, out_bucket_tok_cnt &u32, num_heads i32, num_tokens i32, head_dim_k i32, head_dim_v i32, stream voidptr) int
fn C.es_philox_gumbel_max_sample_f32(out_tokens &i32, out_gumbel_noise &f32, out_revidx_offset &u32, out_revidx_word &u32, logits_f32 &f32, batch_size i32, vocab_size i32, temperature f32, seed u64, stream voidptr) int

// ============================================================================
// Public V Wrappers
// ============================================================================

pub fn moe_nvfp4_dynamic_quant_f16(x_f16 voidptr, out_fp4 &u8, out_sf_ue4m3 &u8, out_token_scales &f32, rows i32, k_dim i32, stream Stream) int {
	return C.es_moe_nvfp4_dynamic_quant_f16(x_f16, out_fp4, out_sf_ue4m3, out_token_scales, rows, k_dim, stream)
}

pub fn ue8m0_ceil_scale_quant_f16(x_f16 voidptr, out_q &u8, out_sf_ue8m0 &u8, out_sf_inv &f32, active_rows i32, padded_rows i32, k_dim i32, is_fp8 i32, stream Stream) int {
	return C.es_ue8m0_ceil_scale_quant_f16(x_f16, out_q, out_sf_ue8m0, out_sf_inv, active_rows, padded_rows, k_dim, is_fp8, stream)
}

pub fn lora_interleaved_w4a4_mma_f16(a_fp4 &u8, a_sf_ue4m3 &u8, b_fp4 &u8, b_sf_ue4m3 &u8, lora_a_f16 voidptr, lora_u_f16 voidptr, out_f16 voidptr, m_dim i32, n_dim i32, k_dim i32, r_dim i32, alpha f32, lora_scale f32, stream Stream) int {
	return C.es_lora_interleaved_w4a4_mma_f16(a_fp4, a_sf_ue4m3, b_fp4, b_sf_ue4m3, lora_a_f16, lora_u_f16, out_f16, m_dim, n_dim, k_dim, r_dim, alpha, lora_scale, stream)
}

pub fn mxfp4_fp8_int8_dequant_f16(w_fp4_u32 &u32, sf_ue8m0_u32 &u32, out_q8 &u8, num_groups i32, mode_int8 i32, exp_bias_shift i32, stream Stream) int {
	return C.es_mxfp4_fp8_int8_dequant_f16(w_fp4_u32, sf_ue8m0_u32, out_q8, num_groups, mode_int8, exp_bias_shift, stream)
}

pub fn sm120_multiwarp_mxmma_f16(a_fp4 &u8, a_sf &u8, b_fp4 &u8, b_sf &u8, out_f16 voidptr, m_dim i32, n_dim i32, k_dim i32, scale_vec_mode i32, alpha f32, stream Stream) int {
	return C.es_sm120_multiwarp_mxmma_f16(a_fp4, a_sf, b_fp4, b_sf, out_f16, m_dim, n_dim, k_dim, scale_vec_mode, alpha, stream)
}

pub fn swap_ab_masked_moe_gemm_f16(a_fp4 &u8, a_sf_ue4m3 &u8, b_fp4 &u8, b_sf_ue4m3 &u8, masked_m &i32, out_f16 voidptr, num_experts i32, m_max i32, n_dim i32, k_dim i32, alpha f32, stream Stream) int {
	return C.es_swap_ab_masked_moe_gemm_f16(a_fp4, a_sf_ue4m3, b_fp4, b_sf_ue4m3, masked_m, out_f16, num_experts, m_max, n_dim, k_dim, alpha, stream)
}

pub fn exl3_dual_dp4a_mul1_gemv_f16(x_f16 voidptr, trellis_u32 &u32, y_f16 voidptr, m_dim i32, k_dim i32, n_dim i32, bits2 i32, residual_mode i32, stream Stream) int {
	return C.es_exl3_dual_dp4a_mul1_gemv_f16(x_f16, trellis_u32, y_f16, m_dim, k_dim, n_dim, bits2, residual_mode, stream)
}

pub fn exl3_coop_decode_moe_f16(x_f16 voidptr, expert_ids &i32, routing_weights &f32, gate_trellis voidptr, up_trellis voidptr, down_trellis voidptr, gate_suh voidptr, gate_svh voidptr, up_svh voidptr, down_suh voidptr, down_svh voidptr, shared_gate_w_f16 voidptr, shared_out_f16 voidptr, out_f16 voidptr, scratch_f32 &f32, scratch_i32 &i32, bsz i32, top_k i32, hidden_dim i32, inter_dim i32, bits2 i32, gated i32, stream Stream) int {
	return C.es_exl3_coop_decode_moe_f16(x_f16, expert_ids, routing_weights, gate_trellis, up_trellis, down_trellis, gate_suh, gate_svh, up_svh, down_suh, down_svh, shared_gate_w_f16, shared_out_f16, out_f16, scratch_f32, scratch_i32, bsz, top_k, hidden_dim, inter_dim, bits2, gated, stream)
}

pub fn attn_log2_cond_rescale_f16(q voidptr, k voidptr, v voidptr, out voidptr, d_rescale_cnt &u64, d_tile_cnt &u64, bsz i32, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, fp8_v_scale f32, causal i32, q_offset i32, stream Stream) int {
	return C.es_attn_log2_cond_rescale_f16(q, k, v, out, d_rescale_cnt, d_tile_cnt, bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, fp8_v_scale, causal, q_offset, stream)
}

pub fn attn_splitd_m4n2_f16(q voidptr, k voidptr, v voidptr, out voidptr, bsz i32, q_len i32, kv_len i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal i32, q_offset i32, stream Stream) int {
	return C.es_attn_splitd_m4n2_f16(q, k, v, out, bsz, q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal, q_offset, stream)
}

pub fn kv_cauchy_schwarz_build_err_f16(keys_exact voidptr, keys_q8 &i8, row_scales &f32, out_err_pad &f32, num_rows i32, dim i32, stream Stream) int {
	return C.es_kv_cauchy_schwarz_build_err_f16(keys_exact, keys_q8, row_scales, out_err_pad, num_rows, dim, stream)
}

pub fn kv_cauchy_schwarz_cert_topk_f16(queries voidptr, keys_q8 &i8, row_scales &f32, err_pad &f32, keys_exact voidptr, out_indices &i32, out_scores &f32, out_refined_cnt &i32, num_queries i32, num_rows i32, dim i32, top_k i32, disable_cert_refinement i32, stream Stream) int {
	return C.es_kv_cauchy_schwarz_cert_topk_f16(queries, keys_q8, row_scales, err_pad, keys_exact, out_indices, out_scores, out_refined_cnt, num_queries, num_rows, dim, top_k, disable_cert_refinement, stream)
}

pub fn longrope_freq_switch_guard_f16(x voidptr, out voidptr, positions &i32, short_factors &f32, long_factors &f32, d_active_regime &i32, d_mismatch_flag &i32, num_tokens i32, num_heads i32, head_dim i32, rotary_dim i32, base_theta f32, original_max_pos i32, total_seq_len i32, cached_regime_id i32, lock_long_regime i32, stream Stream) int {
	return C.es_longrope_freq_switch_guard_f16(x, out, positions, short_factors, long_factors, d_active_regime, d_mismatch_flag, num_tokens, num_heads, head_dim, rotary_dim, base_theta, original_max_pos, total_seq_len, cached_regime_id, lock_long_regime, stream)
}

pub fn gdn_euler_tree_conv1d_f32(in_proj &f32, conv_state &f32, conv_weight &f32, conv_bias &f32, parent &i32, out_conv &f32, bsz i32, tree_size i32, channels i32, apply_silu i32, stream Stream) int {
	return C.es_gdn_euler_tree_conv1d_f32(in_proj, conv_state, conv_weight, conv_bias, parent, out_conv, bsz, tree_size, channels, apply_silu, stream)
}

pub fn gdn_euler_tree_wy_verify_f32(q &f32, k &f32, v &f32, g &f32, beta &f32, h0 &f32, trie_start &i32, trie_end &i32, out &f32, bsz i32, tree_size i32, num_k_heads i32, num_v_heads i32, head_dim_k i32, head_dim_v i32, stream Stream) int {
	return C.es_gdn_euler_tree_wy_verify_f32(q, k, v, g, beta, h0, trie_start, trie_end, out, bsz, tree_size, num_k_heads, num_v_heads, head_dim_k, head_dim_v, stream)
}

pub fn gdn_decay_halflife_telemetry_f32(a_log &f32, dt_bias &f32, in_proj_a &f32, in_proj_b &f32, token_pos &i32, state &f32, state_pos i32, out_lambda_static &f32, out_beta_open &f32, out_g_mean &f32, out_half_life &f32, out_state_rms &f32, out_bucket_rms_sum &f32, out_bucket_rms_cnt &u32, out_bucket_beta_sum &f32, out_bucket_g_sum &f32, out_bucket_tok_cnt &u32, num_heads i32, num_tokens i32, head_dim_k i32, head_dim_v i32, stream Stream) int {
	return C.es_gdn_decay_halflife_telemetry_f32(a_log, dt_bias, in_proj_a, in_proj_b, token_pos, state, state_pos, out_lambda_static, out_beta_open, out_g_mean, out_half_life, out_state_rms, out_bucket_rms_sum, out_bucket_rms_cnt, out_bucket_beta_sum, out_bucket_g_sum, out_bucket_tok_cnt, num_heads, num_tokens, head_dim_k, head_dim_v, stream)
}

pub fn philox_gumbel_max_sample_f32(out_tokens &i32, out_gumbel_noise &f32, out_revidx_offset &u32, out_revidx_word &u32, logits_f32 &f32, batch_size i32, vocab_size i32, temperature f32, seed u64, stream Stream) int {
	return C.es_philox_gumbel_max_sample_f32(out_tokens, out_gumbel_noise, out_revidx_offset, out_revidx_word, logits_f32, batch_size, vocab_size, temperature, seed, stream)
}
