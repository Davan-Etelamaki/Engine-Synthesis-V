module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

// Stream-K MoE, FP8 two-level promotion, Schur-replay NVFP4, register-shuffle WHT,
// hybrid sink attention, cell-parallel ranked GDN scan, MoE REAP audit, QDQ fragility,
// MTP chain metadata staging, KD-tree dual-bound pruning, and affine8 LUT32 scoring.
fn C.es_fused_smooth_nvfp4_lora_down_f16(x voidptr, smooth voidptr, lora_down voidptr, qout voidptr, oscales voidptr, lora_act &f32, d_regime_flag &i32, m_dim i32, k_dim i32, r_dim i32, k_splits i32, global_scale f32, stream voidptr) int
fn C.es_streamk_grouped_moe_expbias_f16(x voidptr, w_e2m1 voidptr, w_scales voidptr, expert_offsets &i32, y voidptr, partial_accum &f32, tile_counters &i32, d_tile_k_audit &i32, d_align_err_flag &i32, num_experts i32, total_tokens i32, n_dim i32, k_dim i32, num_ctas i32, stream voidptr) int
fn C.es_fp8_w8a8_twolevel_fp32_promo_f16(a_fp8 voidptr, b_fp8 voidptr, scale_a &f32, scale_b &f32, y voidptr, d_out_amax &f32, m_dim i32, n_dim i32, k_dim i32, disable_twolevel_promo i32, stream voidptr) int
fn C.es_nvfp4_schur_replay_scale_f32(w_f32 &f32, hessian_blocks &f32, qout voidptr, scales_e4m3 voidptr, out_losses &f32, m_dim i32, k_dim i32, global_scale f32, base_damping f32, disable_schur_replay i32, stream voidptr) int
fn C.es_wht_reg_shuffle_pow2_f16(x_in voidptr, x_out voidptr, mean_in &f32, mean_out &f32, num_rows i32, mean_rows i32, d_orig i32, d_pad i32, stream voidptr) int
fn C.es_attn_hybrid_sink_fp16_tail_q_f16(q voidptr, k_early voidptr, v_early voidptr, k_tail_q voidptr, v_tail_q voidptr, k_tail_scales voidptr, v_tail_scales voidptr, out voidptr, out_lse &f32, bsz i32, q_len i32, kv_len i32, n_early i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal i32, q_offset i32, tail_mode i32, stream voidptr) int
fn C.es_gdn_cell_parallel_ranked_scan_f32(write_cell_keys &i64, read_cell_keys &i64, k &f32, v &f32, q &f32, alpha &f32, beta &f32, phi_w &f32, phi_r &f32, cell_states &f32, out &f32, out_stats &i32, seq_len i32, cells_per_token i32, dim i32, num_cells_cap i32, crossover_ratio f32, force_mode i32, stream voidptr) int
fn C.es_moe_reap_corouting_audit_f32(topk_ids &i32, topk_weights &f32, expert_out_norms &f32, router_probs &f32, reap_importance &f32, expert_counts &i32, corouting_lift &f32, layer_metrics &f32, pruned_mask &i32, out_guard_counts &i32, num_tokens i32, num_experts i32, top_k i32, min_cooccur i32, prune_weight_thresh f32, stream voidptr) int
fn C.es_quant_fragility_qdq_audit_f32(base_logits &f32, quant_logits &f32, act_orig &f32, act_quant &f32, out_metrics &f32, seq_len i32, vocab_size i32, num_rows i32, channels i32, deployed_global_scale f32, stream voidptr) int
fn C.es_mtp_chain_graph_stage_meta_i32(packed_inputs &i64, page_table &i32, full_to_swa_map &i32, positions &i32, mrope_positions &i32, out_loc &i32, kv_lens &i32, indptr &i32, gather_kv_indices &i32, active_bs i32, padded_bs i32, num_steps i32, dummy_row i32, num_table_rows i32, max_seq_len i32, max_gather_total i32, shared_kv_readonly i32, stream voidptr) int
fn C.es_kv_kdtree_dual_bound_prune_f32(node_centroids &f32, node_radii &f64, node_aabb_min &f32, node_aabb_max &f32, node_left &i32, node_right &i32, node_leaf_offset &i32, node_leaf_count &i32, leaf_row_ids &i32, keys &f32, queries &f32, out_topk_ids &i32, out_topk_scores &f32, out_decoded_rows &i32, out_pruned_nodes &i32, num_queries i32, num_keys i32, num_nodes i32, dim i32, top_k i32, stream voidptr) int
fn C.es_kv_affine8_lut32_score_f32(codes &u8, scales &f32, precomputed_m &f32, queries &f32, out_scores &f32, num_queries i32, num_keys i32, dim i32, stream voidptr) int

// ============================================================================
// Public V Wrappers
// ============================================================================

pub fn fused_smooth_nvfp4_lora_down_f16(x voidptr, smooth voidptr, lora_down voidptr, qout voidptr, oscales voidptr, lora_act &f32, d_regime_flag &i32, m_dim i32, k_dim i32, r_dim i32, k_splits i32, global_scale f32, stream Stream) int {
	return C.es_fused_smooth_nvfp4_lora_down_f16(x, smooth, lora_down, qout, oscales, lora_act, d_regime_flag, m_dim, k_dim, r_dim, k_splits, global_scale, stream)
}

pub fn streamk_grouped_moe_expbias_f16(x voidptr, w_e2m1 voidptr, w_scales voidptr, expert_offsets &i32, y voidptr, partial_accum &f32, tile_counters &i32, d_tile_k_audit &i32, d_align_err_flag &i32, num_experts i32, total_tokens i32, n_dim i32, k_dim i32, num_ctas i32, stream Stream) int {
	return C.es_streamk_grouped_moe_expbias_f16(x, w_e2m1, w_scales, expert_offsets, y, partial_accum, tile_counters, d_tile_k_audit, d_align_err_flag, num_experts, total_tokens, n_dim, k_dim, num_ctas, stream)
}

pub fn fp8_w8a8_twolevel_fp32_promo_f16(a_fp8 voidptr, b_fp8 voidptr, scale_a &f32, scale_b &f32, y voidptr, d_out_amax &f32, m_dim i32, n_dim i32, k_dim i32, disable_twolevel_promo i32, stream Stream) int {
	return C.es_fp8_w8a8_twolevel_fp32_promo_f16(a_fp8, b_fp8, scale_a, scale_b, y, d_out_amax, m_dim, n_dim, k_dim, disable_twolevel_promo, stream)
}

pub fn nvfp4_schur_replay_scale_f32(w_f32 &f32, hessian_blocks &f32, qout voidptr, scales_e4m3 voidptr, out_losses &f32, m_dim i32, k_dim i32, global_scale f32, base_damping f32, disable_schur_replay i32, stream Stream) int {
	return C.es_nvfp4_schur_replay_scale_f32(w_f32, hessian_blocks, qout, scales_e4m3, out_losses, m_dim, k_dim, global_scale, base_damping, disable_schur_replay, stream)
}

pub fn wht_reg_shuffle_pow2_f16(x_in voidptr, x_out voidptr, mean_in &f32, mean_out &f32, num_rows i32, mean_rows i32, d_orig i32, d_pad i32, stream Stream) int {
	return C.es_wht_reg_shuffle_pow2_f16(x_in, x_out, mean_in, mean_out, num_rows, mean_rows, d_orig, d_pad, stream)
}

pub fn attn_hybrid_sink_fp16_tail_q_f16(q voidptr, k_early voidptr, v_early voidptr, k_tail_q voidptr, v_tail_q voidptr, k_tail_scales voidptr, v_tail_scales voidptr, out voidptr, out_lse &f32, bsz i32, q_len i32, kv_len i32, n_early i32, num_q_heads i32, num_kv_heads i32, head_dim i32, sm_scale f32, causal i32, q_offset i32, tail_mode i32, stream Stream) int {
	return C.es_attn_hybrid_sink_fp16_tail_q_f16(q, k_early, v_early, k_tail_q, v_tail_q, k_tail_scales, v_tail_scales, out, out_lse, bsz, q_len, kv_len, n_early, num_q_heads, num_kv_heads, head_dim, sm_scale, causal, q_offset, tail_mode, stream)
}

pub fn gdn_cell_parallel_ranked_scan_f32(write_cell_keys &i64, read_cell_keys &i64, k &f32, v &f32, q &f32, alpha &f32, beta &f32, phi_w &f32, phi_r &f32, cell_states &f32, out &f32, out_stats &i32, seq_len i32, cells_per_token i32, dim i32, num_cells_cap i32, crossover_ratio f32, force_mode i32, stream Stream) int {
	return C.es_gdn_cell_parallel_ranked_scan_f32(write_cell_keys, read_cell_keys, k, v, q, alpha, beta, phi_w, phi_r, cell_states, out, out_stats, seq_len, cells_per_token, dim, num_cells_cap, crossover_ratio, force_mode, stream)
}

pub fn moe_reap_corouting_audit_f32(topk_ids &i32, topk_weights &f32, expert_out_norms &f32, router_probs &f32, reap_importance &f32, expert_counts &i32, corouting_lift &f32, layer_metrics &f32, pruned_mask &i32, out_guard_counts &i32, num_tokens i32, num_experts i32, top_k i32, min_cooccur i32, prune_weight_thresh f32, stream Stream) int {
	return C.es_moe_reap_corouting_audit_f32(topk_ids, topk_weights, expert_out_norms, router_probs, reap_importance, expert_counts, corouting_lift, layer_metrics, pruned_mask, out_guard_counts, num_tokens, num_experts, top_k, min_cooccur, prune_weight_thresh, stream)
}

pub fn quant_fragility_qdq_audit_f32(base_logits &f32, quant_logits &f32, act_orig &f32, act_quant &f32, out_metrics &f32, seq_len i32, vocab_size i32, num_rows i32, channels i32, deployed_global_scale f32, stream Stream) int {
	return C.es_quant_fragility_qdq_audit_f32(base_logits, quant_logits, act_orig, act_quant, out_metrics, seq_len, vocab_size, num_rows, channels, deployed_global_scale, stream)
}

pub fn mtp_chain_graph_stage_meta_i32(packed_inputs &i64, page_table &i32, full_to_swa_map &i32, positions &i32, mrope_positions &i32, out_loc &i32, kv_lens &i32, indptr &i32, gather_kv_indices &i32, active_bs i32, padded_bs i32, num_steps i32, dummy_row i32, num_table_rows i32, max_seq_len i32, max_gather_total i32, shared_kv_readonly i32, stream Stream) int {
	return C.es_mtp_chain_graph_stage_meta_i32(packed_inputs, page_table, full_to_swa_map, positions, mrope_positions, out_loc, kv_lens, indptr, gather_kv_indices, active_bs, padded_bs, num_steps, dummy_row, num_table_rows, max_seq_len, max_gather_total, shared_kv_readonly, stream)
}

pub fn kv_kdtree_dual_bound_prune_f32(node_centroids &f32, node_radii &f64, node_aabb_min &f32, node_aabb_max &f32, node_left &i32, node_right &i32, node_leaf_offset &i32, node_leaf_count &i32, leaf_row_ids &i32, keys &f32, queries &f32, out_topk_ids &i32, out_topk_scores &f32, out_decoded_rows &i32, out_pruned_nodes &i32, num_queries i32, num_keys i32, num_nodes i32, dim i32, top_k i32, stream Stream) int {
	return C.es_kv_kdtree_dual_bound_prune_f32(node_centroids, node_radii, node_aabb_min, node_aabb_max, node_left, node_right, node_leaf_offset, node_leaf_count, leaf_row_ids, keys, queries, out_topk_ids, out_topk_scores, out_decoded_rows, out_pruned_nodes, num_queries, num_keys, num_nodes, dim, top_k, stream)
}

pub fn kv_affine8_lut32_score_f32(codes &u8, scales &f32, precomputed_m &f32, queries &f32, out_scores &f32, num_queries i32, num_keys i32, dim i32, stream Stream) int {
	return C.es_kv_affine8_lut32_score_f32(codes, scales, precomputed_m, queries, out_scores, num_queries, num_keys, dim, stream)
}
