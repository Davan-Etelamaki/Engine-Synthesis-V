module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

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
