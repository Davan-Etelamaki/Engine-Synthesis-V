module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels/types.h>
#include <es_kernels/gemv.h>
#include <es_kernels/kv_attn.h>
#include <es_kernels/moe.h>
#include <es_kernels/ops.h>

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

// --- Merged from src/cuda/ffi_block_factor_ops.v (block-factor/QR/Kronecker) ---
// Binary-factored XOR4 GEMV, MoE SwiGLU Kronecker-Hadamard NVFP4,
// GDN single-pass KQ step, Householder QR + Beta Lloyd-Max,
// Kronecker-LSTM chunked state, and Thin-M A-page dual-mode attention.
fn C.es_binary_xor4_factored_gemv_f16(x_f16 voidptr, s_g_f16 voidptr, u_bits &u32, s_l_f16 voidptr, v_bits &u32, s_h_f16 voidptr, z_scratch_f16 voidptr, y_f16 voidptr, m_dim i32, k_dim i32, r_dim i32, n_dim i32, stream voidptr) int
fn C.es_moe_swiglu_kronecker_had_nvfp4_f16(gate_f16 voidptr, up_f16 voidptr, token_idx &i32, router_w &f32, rad_signs &i8, out_q &u8, out_scales &u8, t_dim i32, q_dim i32, n_dim i32, stream voidptr) int
fn C.es_gdn_single_pass_kq_step_f32(state &f32, ring_snapshots &f32, k_in &f32, q_in &f32, v_in &f32, gamma_in &f32, beta_in &f32, o_out &f32, bh i32, d_k i32, d_v i32, ring_slot i32, ring_cap i32, stream voidptr) int
fn C.es_householder_qr_beta_lloydmax_f32(in_a &f32, out_q &f32, work_r &f32, qr_dim i32, out_centroids &f32, num_levels i32, lloyd_iters i32, k_in &f32, v_in &f32, k_q &i8, k_scale_f16 &u16, v_q &u8, v_scale_f16 &u16, contract_err_count &i32, kv_rows i32, kv_dim i32, stream voidptr) int
fn C.es_kronecker_lstm_chunk_f32(q_in &f32, k_in &f32, v_in &f32, g_in &f32, beta_in &f32, c_in &f32, state &f32, o_out &f32, bh i32, t_len i32, k_dim i32, v_dim i32, chunk_size i32, allow_neg_eig i32, beta_max f32, stream voidptr) int
fn C.es_thin_m_apage_dual_attn_f16(thin_a_f16 voidptr, thin_b_f16 voidptr, thin_c_f16 voidptr, thin_m i32, thin_n i32, thin_k i32, q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, k_new_f16 voidptr, v_new_f16 voidptr, cos_pos &f32, sin_pos &f32, split_partial_o &f32, split_partial_m &f32, split_partial_l &f32, o_out_f16 voidptr, b_dim i32, h_q i32, h_kv i32, seq_len i32, max_seq i32, head_dim i32, sm_count i32, max_splits i32, out_selected_mode &i32, out_selected_splits &i32, trace_buf voidptr, trace_cursor &u32, trace_cap u32, watchdog_limit u32, watchdog_faults &u32, trigger_watchdog_test i32, stream voidptr) int

// ============================================================================
// Public V Wrappers
// ============================================================================

pub fn binary_xor4_factored_gemv_f16(x_f16 voidptr, s_g_f16 voidptr, u_bits &u32, s_l_f16 voidptr, v_bits &u32, s_h_f16 voidptr, z_scratch_f16 voidptr, y_f16 voidptr, m_dim i32, k_dim i32, r_dim i32, n_dim i32, stream Stream) int {
	return C.es_binary_xor4_factored_gemv_f16(x_f16, s_g_f16, u_bits, s_l_f16, v_bits, s_h_f16, z_scratch_f16, y_f16, m_dim, k_dim, r_dim, n_dim, stream)
}

pub fn moe_swiglu_kronecker_had_nvfp4_f16(gate_f16 voidptr, up_f16 voidptr, token_idx &i32, router_w &f32, rad_signs &i8, out_q &u8, out_scales &u8, t_dim i32, q_dim i32, n_dim i32, stream Stream) int {
	return C.es_moe_swiglu_kronecker_had_nvfp4_f16(gate_f16, up_f16, token_idx, router_w, rad_signs, out_q, out_scales, t_dim, q_dim, n_dim, stream)
}

pub fn gdn_single_pass_kq_step_f32(state &f32, ring_snapshots &f32, k_in &f32, q_in &f32, v_in &f32, gamma_in &f32, beta_in &f32, o_out &f32, bh i32, d_k i32, d_v i32, ring_slot i32, ring_cap i32, stream Stream) int {
	return C.es_gdn_single_pass_kq_step_f32(state, ring_snapshots, k_in, q_in, v_in, gamma_in, beta_in, o_out, bh, d_k, d_v, ring_slot, ring_cap, stream)
}

pub fn householder_qr_beta_lloydmax_f32(in_a &f32, out_q &f32, work_r &f32, qr_dim i32, out_centroids &f32, num_levels i32, lloyd_iters i32, k_in &f32, v_in &f32, k_q &i8, k_scale_f16 &u16, v_q &u8, v_scale_f16 &u16, contract_err_count &i32, kv_rows i32, kv_dim i32, stream Stream) int {
	return C.es_householder_qr_beta_lloydmax_f32(in_a, out_q, work_r, qr_dim, out_centroids, num_levels, lloyd_iters, k_in, v_in, k_q, k_scale_f16, v_q, v_scale_f16, contract_err_count, kv_rows, kv_dim, stream)
}

pub fn kronecker_lstm_chunk_f32(q_in &f32, k_in &f32, v_in &f32, g_in &f32, beta_in &f32, c_in &f32, state &f32, o_out &f32, bh i32, t_len i32, k_dim i32, v_dim i32, chunk_size i32, allow_neg_eig i32, beta_max f32, stream Stream) int {
	return C.es_kronecker_lstm_chunk_f32(q_in, k_in, v_in, g_in, beta_in, c_in, state, o_out, bh, t_len, k_dim, v_dim, chunk_size, allow_neg_eig, beta_max, stream)
}

pub fn thin_m_apage_dual_attn_f16(thin_a_f16 voidptr, thin_b_f16 voidptr, thin_c_f16 voidptr, thin_m i32, thin_n i32, thin_k i32, q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, k_new_f16 voidptr, v_new_f16 voidptr, cos_pos &f32, sin_pos &f32, split_partial_o &f32, split_partial_m &f32, split_partial_l &f32, o_out_f16 voidptr, b_dim i32, h_q i32, h_kv i32, seq_len i32, max_seq i32, head_dim i32, sm_count i32, max_splits i32, out_selected_mode &i32, out_selected_splits &i32, trace_buf voidptr, trace_cursor &u32, trace_cap u32, watchdog_limit u32, watchdog_faults &u32, trigger_watchdog_test i32, stream Stream) int {
	return C.es_thin_m_apage_dual_attn_f16(thin_a_f16, thin_b_f16, thin_c_f16, thin_m, thin_n, thin_k, q_f16, k_cache_f16, v_cache_f16, k_new_f16, v_new_f16, cos_pos, sin_pos, split_partial_o, split_partial_m, split_partial_l, o_out_f16, b_dim, h_q, h_kv, seq_len, max_seq, head_dim, sm_count, max_splits, out_selected_mode, out_selected_splits, trace_buf, trace_cursor, trace_cap, watchdog_limit, watchdog_faults, trigger_watchdog_test, stream)
}

// --- Merged from src/cuda/ffi_givens_reservoir.v (Givens/swizzle/reservoir) ---
// Epilogue-fused next-layer NVFP4 quantization, Givens-rotation lop3 INT4
// dequantization, hardware swizzle-atom NHD layout routing, 2D raised-cosine
// bump bridge, and GPU Algorithm R reservoir sketch + top-K fire accumulator.
fn C.es_epilogue_nextlayer_nvfp4_quant_f16(acc_f32 &f32, wcscales &f32, bias &f32, smooth_next &f32, out_f16 voidptr, out_q_e2m1 &u8, out_scales_e4m3 &u8, tile_counters &u32, rows i32, cols i32, had_block_size i32, global_scale f32, stream voidptr) int
fn C.es_givens_rot_lop3_int4_dequant_f16(in_int4_packed &u32, in_f16 voidptr, scales &f32, pair_indices &i32, pair_angles &f32, dxxt_corr &f32, active_mask &i32, out_f16 voidptr, rows i32, cols i32, group_size i32, k_rot i32, reverse i32, is_routed_expert i32, stream voidptr) int
fn C.es_swizzle_atom_nhd_layout_f16(src_f16 voidptr, dst_f16 voidptr, out_atom_bytes &i32, batch_size i32, seq_len i32, num_heads i32, head_dim i32, src_stride_b i64, src_stride_n i64, src_stride_h i64, dst_stride_b i64, dst_stride_n i64, dst_stride_h i64, emit_swizzled i32, stream voidptr) int
fn C.es_raised_cosine_2d_bump_bridge_f32(write_coords &f32, read_coords &f32, retention_logits &f32, backbone_hidden &f32, bridge_readout &f32, out_write_cells &i32, out_write_phi &f32, out_read_cells &i32, out_read_phi &f32, out_alpha &f32, out_hidden &f32, out_cache_positions &i32, num_tokens i32, hidden_dim i32, bump_kind i32, bridge_gate_logit f32, num_soft_tokens i32, num_prompt_tokens i32, stream voidptr) int
fn C.es_gpu_algo_r_reservoir_sketch_f16(acts_f16 voidptr, abs_sum_f64 &f64, fire_counts_f64 &f64, sketch_f16 voidptr, n_tok i32, num_neurons i32, reservoir_cap i32, top_k i32, domain_id i32, num_domains i32, m_seen_before i64, rng_seed u64, store_abs i32, stream voidptr) int

// ============================================================================
// Public V Wrappers
// ============================================================================

pub fn epilogue_nextlayer_nvfp4_quant_f16(acc_f32 &f32, wcscales &f32, bias &f32, smooth_next &f32, out_f16 voidptr, out_q_e2m1 &u8, out_scales_e4m3 &u8, tile_counters &u32, rows i32, cols i32, had_block_size i32, global_scale f32, stream Stream) int {
	return C.es_epilogue_nextlayer_nvfp4_quant_f16(acc_f32, wcscales, bias, smooth_next, out_f16, out_q_e2m1, out_scales_e4m3, tile_counters, rows, cols, had_block_size, global_scale, stream)
}

pub fn givens_rot_lop3_int4_dequant_f16(in_int4_packed &u32, in_f16 voidptr, scales &f32, pair_indices &i32, pair_angles &f32, dxxt_corr &f32, active_mask &i32, out_f16 voidptr, rows i32, cols i32, group_size i32, k_rot i32, reverse i32, is_routed_expert i32, stream Stream) int {
	return C.es_givens_rot_lop3_int4_dequant_f16(in_int4_packed, in_f16, scales, pair_indices, pair_angles, dxxt_corr, active_mask, out_f16, rows, cols, group_size, k_rot, reverse, is_routed_expert, stream)
}

pub fn swizzle_atom_nhd_layout_f16(src_f16 voidptr, dst_f16 voidptr, out_atom_bytes &i32, batch_size i32, seq_len i32, num_heads i32, head_dim i32, src_stride_b i64, src_stride_n i64, src_stride_h i64, dst_stride_b i64, dst_stride_n i64, dst_stride_h i64, emit_swizzled i32, stream Stream) int {
	return C.es_swizzle_atom_nhd_layout_f16(src_f16, dst_f16, out_atom_bytes, batch_size, seq_len, num_heads, head_dim, src_stride_b, src_stride_n, src_stride_h, dst_stride_b, dst_stride_n, dst_stride_h, emit_swizzled, stream)
}

pub fn raised_cosine_2d_bump_bridge_f32(write_coords &f32, read_coords &f32, retention_logits &f32, backbone_hidden &f32, bridge_readout &f32, out_write_cells &i32, out_write_phi &f32, out_read_cells &i32, out_read_phi &f32, out_alpha &f32, out_hidden &f32, out_cache_positions &i32, num_tokens i32, hidden_dim i32, bump_kind i32, bridge_gate_logit f32, num_soft_tokens i32, num_prompt_tokens i32, stream Stream) int {
	return C.es_raised_cosine_2d_bump_bridge_f32(write_coords, read_coords, retention_logits, backbone_hidden, bridge_readout, out_write_cells, out_write_phi, out_read_cells, out_read_phi, out_alpha, out_hidden, out_cache_positions, num_tokens, hidden_dim, bump_kind, bridge_gate_logit, num_soft_tokens, num_prompt_tokens, stream)
}

pub fn gpu_algo_r_reservoir_sketch_f16(acts_f16 voidptr, abs_sum_f64 &f64, fire_counts_f64 &f64, sketch_f16 voidptr, n_tok i32, num_neurons i32, reservoir_cap i32, top_k i32, domain_id i32, num_domains i32, m_seen_before i64, rng_seed u64, store_abs i32, stream Stream) int {
	return C.es_gpu_algo_r_reservoir_sketch_f16(acts_f16, abs_sum_f64, fire_counts_f64, sketch_f16, n_tok, num_neurons, reservoir_cap, top_k, domain_id, num_domains, m_seen_before, rng_seed, store_abs, stream)
}
