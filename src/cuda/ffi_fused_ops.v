module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels.h>

// EXL3 bias-trick GEMV, PLE row trellis lookup, fused RMSNorm+Had128+NVFP4,
// branchless UE8M0x2 FP8 quant, micro-scale dequant
fn C.es_exl3_bias_trick_gemv_f16(trellis_states &u16, x_f16 voidptr, suh_f16 voidptr, svh_f16 voidptr, out_f16 voidptr, batch_size i32, m_dim i32, k_dim i32, global_scale f32, stream voidptr) int
fn C.es_ple_row_trellis_lookup_f16(trellis_table &u8, token_ids &i32, suh_f16 voidptr, svh_f16 voidptr, out_f16 voidptr, num_tokens i32, vocab_size i32, dim i32, bits_per_weight i32, codebook_id i32, stream voidptr) int
fn C.es_fused_res_rmsnorm_had128_nvfp4_f16(x_f16 voidptr, residual_f16 voidptr, gamma_f16 voidptr, residual_out_f16 voidptr, out_nvfp4 &u8, out_scales &u8, rows i32, cols i32, eps f32, global_scale f32, stream voidptr) int
fn C.es_quant_ue8m0x2_fp8_branchless_f16(x_f16 voidptr, out_fp8 &u8, out_ue8m0 &u8, rows i32, cols i32, round_mode i32, force_branchless i32, stream voidptr) int
fn C.es_micro_dequant_f16(src_bytes &u8, out_f16 voidptr, num_elems i32, mode i32, scale f32, stream voidptr) int

// Zero-stack enforcement, GPU LRU MoE cache, GDN fused M=1 gate, exp2-anchored WY
fn C.es_cuda_enforce_zero_stack_limit(kernel_func voidptr, out_prev_limit &u64, out_new_limit &u64, out_local_bytes &u64) int
fn C.es_moe_gpu_lru_cache_update(expert_slot &i32, slot_expert &i32, slot_stamp &u64, clock_dev &u64, req_experts &i32, out_slots &i32, out_miss_experts &i32, out_miss_slots &i32, out_miss_count &i32, num_experts i32, num_slots i32, num_req i32, stream voidptr) int
fn C.es_gdn_fused_gate_m1_f32(q &f32, k &f32, v &f32, a_raw &f32, b_raw &f32, a_log &f32, dt_bias &f32, state &f32, out &f32, num_heads i32, d_k i32, d_v i32, l2_norm i32, eps f32, stream voidptr) int
fn C.es_exp2_anchor_wy_f32(x &f32, k &f32, g_nat &f32, gc_log2_scratch &f32, a_out &f32, batch_heads i32, chunk_len i32, d_k i32, stream voidptr) int

// Folded RMSNorm split-K, sys acquire spin-wait, stacked sibling LoRA,
// shared Gumbel coupling, 3-bit LM-head MMA, no-smem FWHT128 swizzle,
// GDN compact decode prep, compensated BF16 pair dot
fn C.es_folded_rmsnorm_splitk_add_f16(x voidptr, w_folded voidptr, residual voidptr, d_workspace &f32, d_dep_counter &i32, d_done_counter &i32, y voidptr, rows i32, k_dim i32, n_dim i32, split_k i32, dep_target i32, epoch i32, eps f32, stream voidptr) int
fn C.es_sys_acquire_spin_wait_u64(d_counter &u64, target_val u64, max_spins u32, d_status_out &i32, d_observed_out &u64, stream voidptr) int
fn C.es_lora_stacked_sibling_blockdiag_f16(x voidptr, a_stacked voidptr, b_packed voidptr, d_rank_off &i32, d_rank_len &i32, d_out_off &i32, d_out_len &i32, d_b_off &i32, d_slice_scales &f32, d_mid_f32 &f32, y voidptr, rows i32, in_dim i32, total_out_dim i32, total_rank i32, num_slices i32, global_scale f32, bypass_flag i32, stream voidptr) int
fn C.es_shared_gumbel_couple_sample_f32(logits &f32, d_out_tokens &i32, d_out_scores &f32, batch_size i32, vocab_size i32, temperature f32, seed u64, base_counter u64, stream voidptr) int
fn C.es_lmhead_3bit_mma_f16(x voidptr, w_codes_3b &u8, w_scales_f16 voidptr, w_zeros_f16 voidptr, logits_f32 &f32, rows i32, vocab_size i32, k_dim i32, stream voidptr) int
fn C.es_fwht128_nosmem_swizzle_f16(x voidptr, scale_in voidptr, y voidptr, num_chunks i32, swizzle_out i32, stream voidptr) int
fn C.es_gdn_compact_decode_prep_f16(qkv_packed voidptr, a_raw voidptr, b_raw voidptr, a_log &f32, dt_bias &f32, q_out voidptr, k_out voidptr, v_out voidptr, g_out &f32, beta_out &f32, rows i32, num_heads i32, head_dim i32, val_dim i32, eps f32, stream voidptr) int
fn C.es_compensated_bf16_pair_dot_f32(a &f32, b &f32, out &f32, rows i32, n_dim i32, k_dim i32, stream voidptr) int

// GPU sort verify trie, FA2 biased SSMax attention, cumulant hull attention
fn C.es_gpu_sort_verify_trie_u32(d_root_tokens &u32, d_candidates &u32, d_out_tokens &u32, d_out_parents &i32, d_out_mask &u64, d_out_valid_count &i32, batch_size i32, num_cands i32, depth_k i32, tree_width i32, stream voidptr) int
fn C.es_fa2_bias_ssmax_f16(q voidptr, k voidptr, v voidptr, key_bias &f32, ssmax_sigma &f32, d_orig_pos &i32, d_kept_pos &i32, out voidptr, bsz i32, seqlen_q i32, seqlen_k i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal i32, ssmax_enabled i32, stream voidptr) int
fn C.es_cumulant_hull_attn_f16(q voidptr, k_raw voidptr, v_raw voidptr, k_bg_mean voidptr, v_bg_mean voidptr, k_bg_var &f32, bg_n_eff &f32, bg_excluded &u8, k_bg_peak voidptr, v_bg_peak voidptr, k_rel voidptr, k_dc_mean voidptr, psi_cos &f32, psi_sin &f32, center_cos &f32, center_sin &f32, out voidptr, d_page_scores &f32, bsz i32, n_raw i32, n_bg i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, tau_bg f32, c_max f32, stream voidptr) int

// Fused BF16 QKV and gate+up+SwiGLU GEMM
fn C.es_gemv_dense_bf16_qkv(x voidptr, wq voidptr, wk voidptr, wv voidptr, out_q voidptr, out_k voidptr, out_v voidptr, rows i32, k_dim i32, q_dim i32, kv_dim i32, stream voidptr) int
fn C.es_gemv_dense_bf16_batched_kv_proj(x voidptr, k_ws &voidptr, v_ws &voidptr, k_outs &voidptr, v_outs &voidptr, n_layers i32, rows i32, k_dim i32, kv_dim i32, stream voidptr) int
fn C.es_gemv_dense_bf16_gate_up_swiglu(x voidptr, wg voidptr, wu voidptr, out_bf16 voidptr, rows i32, k_dim i32, inter_dim i32, stream voidptr) int
fn C.es_quant_bf16_to_fp8_e4m3_rowwise(w_bf16 voidptr, w_fp8 &u8, scales_f32 &f32, rows_n i32, cols_k i32, stream voidptr) int
fn C.es_gemv_dense_bf16_fp8_gate_up_swiglu(x_bf16 voidptr, wg_fp8 &u8, sg_f32 &f32, wu_fp8 &u8, su_f32 &f32, out_bf16 voidptr, rows i32, k_dim i32, inter_dim i32, stream voidptr) int
fn C.es_gemv_dense_bf16_fp8(x_bf16 voidptr, w_fp8 &u8, s_f32 &f32, y_bf16 voidptr, rows i32, k_dim i32, n_dim i32, stream voidptr) int
fn C.es_quant_bf16_to_int8_rowwise(w_bf16 voidptr, w_i8 &u8, scales_f32 &f32, rows_n i32, cols_k i32, stream voidptr) int
fn C.es_gemv_dense_bf16_int8_gate_up_swiglu(x_bf16 voidptr, wg_i8 &u8, sg_f32 &f32, wu_i8 &u8, su_f32 &f32, out_bf16 voidptr, rows i32, k_dim i32, inter_dim i32, stream voidptr) int
fn C.es_gemv_dense_bf16_int8(x_bf16 voidptr, w_i8 &u8, s_f32 &f32, y_bf16 voidptr, rows i32, k_dim i32, n_dim i32, stream voidptr) int

// ============================================================================
// Public V Wrappers (20 fused quantization, MoE/GDN, split-K/LoRA, KV ops)
// ============================================================================

pub fn exl3_bias_trick_gemv_f16(trellis_states &u16, x_f16 voidptr, suh_f16 voidptr, svh_f16 voidptr, out_f16 voidptr, batch_size i32, m_dim i32, k_dim i32, global_scale f32, stream Stream) int {
	return C.es_exl3_bias_trick_gemv_f16(trellis_states, x_f16, suh_f16, svh_f16, out_f16, batch_size, m_dim, k_dim, global_scale, stream)
}

pub fn ple_row_trellis_lookup_f16(trellis_table &u8, token_ids &i32, suh_f16 voidptr, svh_f16 voidptr, out_f16 voidptr, num_tokens i32, vocab_size i32, dim i32, bits_per_weight i32, codebook_id i32, stream Stream) int {
	return C.es_ple_row_trellis_lookup_f16(trellis_table, token_ids, suh_f16, svh_f16, out_f16, num_tokens, vocab_size, dim, bits_per_weight, codebook_id, stream)
}

pub fn fused_res_rmsnorm_had128_nvfp4_f16(x_f16 voidptr, residual_f16 voidptr, gamma_f16 voidptr, residual_out_f16 voidptr, out_nvfp4 &u8, out_scales &u8, rows i32, cols i32, eps f32, global_scale f32, stream Stream) int {
	return C.es_fused_res_rmsnorm_had128_nvfp4_f16(x_f16, residual_f16, gamma_f16, residual_out_f16, out_nvfp4, out_scales, rows, cols, eps, global_scale, stream)
}

pub fn quant_ue8m0x2_fp8_branchless_f16(x_f16 voidptr, out_fp8 &u8, out_ue8m0 &u8, rows i32, cols i32, round_mode i32, force_branchless i32, stream Stream) int {
	return C.es_quant_ue8m0x2_fp8_branchless_f16(x_f16, out_fp8, out_ue8m0, rows, cols, round_mode, force_branchless, stream)
}

pub fn micro_dequant_f16(src_bytes &u8, out_f16 voidptr, num_elems i32, mode i32, scale f32, stream Stream) int {
	return C.es_micro_dequant_f16(src_bytes, out_f16, num_elems, mode, scale, stream)
}

pub fn cuda_enforce_zero_stack_limit(kernel_func voidptr, out_prev_limit &u64, out_new_limit &u64, out_local_bytes &u64) int {
	return C.es_cuda_enforce_zero_stack_limit(kernel_func, out_prev_limit, out_new_limit, out_local_bytes)
}

pub fn moe_gpu_lru_cache_update(expert_slot &i32, slot_expert &i32, slot_stamp &u64, clock_dev &u64, req_experts &i32, out_slots &i32, out_miss_experts &i32, out_miss_slots &i32, out_miss_count &i32, num_experts i32, num_slots i32, num_req i32, stream Stream) int {
	return C.es_moe_gpu_lru_cache_update(expert_slot, slot_expert, slot_stamp, clock_dev, req_experts, out_slots, out_miss_experts, out_miss_slots, out_miss_count, num_experts, num_slots, num_req, stream)
}

pub fn gdn_fused_gate_m1_f32(q &f32, k &f32, v &f32, a_raw &f32, b_raw &f32, a_log &f32, dt_bias &f32, state &f32, out &f32, num_heads i32, d_k i32, d_v i32, l2_norm i32, eps f32, stream Stream) int {
	return C.es_gdn_fused_gate_m1_f32(q, k, v, a_raw, b_raw, a_log, dt_bias, state, out, num_heads, d_k, d_v, l2_norm, eps, stream)
}

pub fn exp2_anchor_wy_f32(x &f32, k &f32, g_nat &f32, gc_log2_scratch &f32, a_out &f32, batch_heads i32, chunk_len i32, d_k i32, stream Stream) int {
	return C.es_exp2_anchor_wy_f32(x, k, g_nat, gc_log2_scratch, a_out, batch_heads, chunk_len, d_k, stream)
}

pub fn folded_rmsnorm_splitk_add_f16(x voidptr, w_folded voidptr, residual voidptr, d_workspace &f32, d_dep_counter &i32, d_done_counter &i32, y voidptr, rows i32, k_dim i32, n_dim i32, split_k i32, dep_target i32, epoch i32, eps f32, stream Stream) int {
	return C.es_folded_rmsnorm_splitk_add_f16(x, w_folded, residual, d_workspace, d_dep_counter, d_done_counter, y, rows, k_dim, n_dim, split_k, dep_target, epoch, eps, stream)
}

pub fn sys_acquire_spin_wait_u64(d_counter &u64, target_val u64, max_spins u32, d_status_out &i32, d_observed_out &u64, stream Stream) int {
	return C.es_sys_acquire_spin_wait_u64(d_counter, target_val, max_spins, d_status_out, d_observed_out, stream)
}

pub fn lora_stacked_sibling_blockdiag_f16(x voidptr, a_stacked voidptr, b_packed voidptr, d_rank_off &i32, d_rank_len &i32, d_out_off &i32, d_out_len &i32, d_b_off &i32, d_slice_scales &f32, d_mid_f32 &f32, y voidptr, rows i32, in_dim i32, total_out_dim i32, total_rank i32, num_slices i32, global_scale f32, bypass_flag i32, stream Stream) int {
	return C.es_lora_stacked_sibling_blockdiag_f16(x, a_stacked, b_packed, d_rank_off, d_rank_len, d_out_off, d_out_len, d_b_off, d_slice_scales, d_mid_f32, y, rows, in_dim, total_out_dim, total_rank, num_slices, global_scale, bypass_flag, stream)
}

pub fn shared_gumbel_couple_sample_f32(logits &f32, d_out_tokens &i32, d_out_scores &f32, batch_size i32, vocab_size i32, temperature f32, seed u64, base_counter u64, stream Stream) int {
	return C.es_shared_gumbel_couple_sample_f32(logits, d_out_tokens, d_out_scores, batch_size, vocab_size, temperature, seed, base_counter, stream)
}

pub fn lmhead_3bit_mma_f16(x voidptr, w_codes_3b &u8, w_scales_f16 voidptr, w_zeros_f16 voidptr, logits_f32 &f32, rows i32, vocab_size i32, k_dim i32, stream Stream) int {
	return C.es_lmhead_3bit_mma_f16(x, w_codes_3b, w_scales_f16, w_zeros_f16, logits_f32, rows, vocab_size, k_dim, stream)
}

pub fn fwht128_nosmem_swizzle_f16(x voidptr, scale_in voidptr, y voidptr, num_chunks i32, swizzle_out i32, stream Stream) int {
	return C.es_fwht128_nosmem_swizzle_f16(x, scale_in, y, num_chunks, swizzle_out, stream)
}

pub fn gdn_compact_decode_prep_f16(qkv_packed voidptr, a_raw voidptr, b_raw voidptr, a_log &f32, dt_bias &f32, q_out voidptr, k_out voidptr, v_out voidptr, g_out &f32, beta_out &f32, rows i32, num_heads i32, head_dim i32, val_dim i32, eps f32, stream Stream) int {
	return C.es_gdn_compact_decode_prep_f16(qkv_packed, a_raw, b_raw, a_log, dt_bias, q_out, k_out, v_out, g_out, beta_out, rows, num_heads, head_dim, val_dim, eps, stream)
}

pub fn compensated_bf16_pair_dot_f32(a &f32, b &f32, out &f32, rows i32, n_dim i32, k_dim i32, stream Stream) int {
	return C.es_compensated_bf16_pair_dot_f32(a, b, out, rows, n_dim, k_dim, stream)
}

pub fn gpu_sort_verify_trie_u32(d_root_tokens &u32, d_candidates &u32, d_out_tokens &u32, d_out_parents &i32, d_out_mask &u64, d_out_valid_count &i32, batch_size i32, num_cands i32, depth_k i32, tree_width i32, stream Stream) int {
	return C.es_gpu_sort_verify_trie_u32(d_root_tokens, d_candidates, d_out_tokens, d_out_parents, d_out_mask, d_out_valid_count, batch_size, num_cands, depth_k, tree_width, stream)
}

pub fn fa2_bias_ssmax_f16(q voidptr, k voidptr, v voidptr, key_bias &f32, ssmax_sigma &f32, d_orig_pos &i32, d_kept_pos &i32, out voidptr, bsz i32, seqlen_q i32, seqlen_k i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal i32, ssmax_enabled i32, stream Stream) int {
	return C.es_fa2_bias_ssmax_f16(q, k, v, key_bias, ssmax_sigma, d_orig_pos, d_kept_pos, out, bsz, seqlen_q, seqlen_k, num_q_heads, num_kv_heads, head_dim, sm_scale, causal, ssmax_enabled, stream)
}

pub fn cumulant_hull_attn_f16(q voidptr, k_raw voidptr, v_raw voidptr, k_bg_mean voidptr, v_bg_mean voidptr, k_bg_var &f32, bg_n_eff &f32, bg_excluded &u8, k_bg_peak voidptr, v_bg_peak voidptr, k_rel voidptr, k_dc_mean voidptr, psi_cos &f32, psi_sin &f32, center_cos &f32, center_sin &f32, out voidptr, d_page_scores &f32, bsz i32, n_raw i32, n_bg i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, tau_bg f32, c_max f32, stream Stream) int {
	return C.es_cumulant_hull_attn_f16(q, k_raw, v_raw, k_bg_mean, v_bg_mean, k_bg_var, bg_n_eff, bg_excluded, k_bg_peak, v_bg_peak, k_rel, k_dc_mean, psi_cos, psi_sin, center_cos, center_sin, out, d_page_scores, bsz, n_raw, n_bg, num_q_heads, num_kv_heads, head_dim, sm_scale, tau_bg, c_max, stream)
}

pub fn gemv_dense_bf16_qkv(x voidptr, wq voidptr, wk voidptr, wv voidptr, out_q voidptr, out_k voidptr, out_v voidptr, rows i32, k_dim i32, q_dim i32, kv_dim i32, stream Stream) int {
	return C.es_gemv_dense_bf16_qkv(x, wq, wk, wv, out_q, out_k, out_v, rows, k_dim, q_dim, kv_dim, stream)
}

pub fn gemv_dense_bf16_batched_kv_proj(x voidptr, k_ws &voidptr, v_ws &voidptr, k_outs &voidptr, v_outs &voidptr, n_layers i32, rows i32, k_dim i32, kv_dim i32, stream Stream) int {
	return C.es_gemv_dense_bf16_batched_kv_proj(x, k_ws, v_ws, k_outs, v_outs, n_layers, rows,
		k_dim, kv_dim, stream)
}

pub fn gemv_dense_bf16_gate_up_swiglu(x voidptr, wg voidptr, wu voidptr, out_bf16 voidptr, rows i32, k_dim i32, inter_dim i32, stream Stream) int {
	return C.es_gemv_dense_bf16_gate_up_swiglu(x, wg, wu, out_bf16, rows, k_dim, inter_dim, stream)
}

pub fn quant_bf16_to_fp8_e4m3_rowwise(w_bf16 voidptr, w_fp8 &u8, scales_f32 &f32, rows_n i32, cols_k i32, stream Stream) int {
	return C.es_quant_bf16_to_fp8_e4m3_rowwise(w_bf16, w_fp8, scales_f32, rows_n, cols_k, stream)
}

pub fn gemv_dense_bf16_fp8_gate_up_swiglu(x_bf16 voidptr, wg_fp8 &u8, sg_f32 &f32, wu_fp8 &u8, su_f32 &f32, out_bf16 voidptr, rows i32, k_dim i32, inter_dim i32, stream Stream) int {
	return C.es_gemv_dense_bf16_fp8_gate_up_swiglu(x_bf16, wg_fp8, sg_f32, wu_fp8, su_f32, out_bf16, rows, k_dim, inter_dim, stream)
}

pub fn gemv_dense_bf16_fp8(x_bf16 voidptr, w_fp8 &u8, s_f32 &f32, y_bf16 voidptr, rows i32, k_dim i32, n_dim i32, stream Stream) int {
	return C.es_gemv_dense_bf16_fp8(x_bf16, w_fp8, s_f32, y_bf16, rows, k_dim, n_dim, stream)
}

pub fn quant_bf16_to_int8_rowwise(w_bf16 voidptr, w_i8 &u8, scales_f32 &f32, rows_n i32, cols_k i32, stream Stream) int {
	return C.es_quant_bf16_to_int8_rowwise(w_bf16, w_i8, scales_f32, rows_n, cols_k, stream)
}

pub fn gemv_dense_bf16_int8_gate_up_swiglu(x_bf16 voidptr, wg_i8 &u8, sg_f32 &f32, wu_i8 &u8, su_f32 &f32, out_bf16 voidptr, rows i32, k_dim i32, inter_dim i32, stream Stream) int {
	return C.es_gemv_dense_bf16_int8_gate_up_swiglu(x_bf16, wg_i8, sg_f32, wu_i8, su_f32, out_bf16, rows, k_dim, inter_dim, stream)
}

pub fn gemv_dense_bf16_int8(x_bf16 voidptr, w_i8 &u8, s_f32 &f32, y_bf16 voidptr, rows i32, k_dim i32, n_dim i32, stream Stream) int {
	return C.es_gemv_dense_bf16_int8(x_bf16, w_i8, s_f32, y_bf16, rows, k_dim, n_dim, stream)
}
