module cuda

#flag -I @VMODROOT/kernels/include
#include "es_kernels.h"

@[typedef]
pub struct C.es_verify_packet_t {
pub mut:
	width     i32
	seq_id    i32
	base_pos  i32
	flags     i32
	draft_ids [8]i32
}

@[typedef]
pub struct C.es_graph_registry_profile_t {
pub mut:
	sm_arch              i32
	max_graph_batch      i32
	supports_pdl         i32
	supports_cond_switch i32
	verify_buckets       [3]i32
	l2_persist_mib       i32
}

@[typedef]
pub struct C.es_kv_sku_tuning_plan_t {
pub mut:
	decode_wave_target   i32
	l2_arena_mib         i32
	prompt_rows          i32
	swa_4warp_smem_bytes i32
	num_graph_buckets    i32
	graph_buckets        [10]i32
}

// MoE Routing
fn C.es_moe_singleton_share_f32(expert_ids &i32, expert_weights &f32, router_logits &f32, rows i32, top_k i32, num_experts i32, min_rows_thresh i32, max_logit_delta f32, out_swapped_count &i32, stream voidptr) int
fn C.es_moe_route_prior_soft_keep_f32(router_logits &f32, resident_mask &u8, prior_bias &f32, out_expert_ids &i32, out_weights &f32, rows i32, num_experts i32, top_k i32, resident_bonus f32, soft_route_thresh f32, keep_top_m i32, stream voidptr) int
fn C.es_moe_more_lookahead_f16(hidden_f16 voidptr, next_router_w_f16 voidptr, scratch_scores_f32 &f32, out_prefetch_ids &i32, out_prefetch_scores &f32, rows i32, hidden_dim i32, num_experts i32, prefetch_k i32, stream voidptr) int
fn C.es_moe_fused_router_shared_gu_f16(hidden_f16 voidptr, router_w_f16 voidptr, shared_gate_w_f16 voidptr, shared_up_w_f16 voidptr, out_expert_ids &i32, out_expert_weights &f32, out_shared_swiglu_f16 voidptr, rows i32, hidden_dim i32, shared_inter_dim i32, num_experts i32, top_k i32, stream voidptr) int
fn C.es_moe_monomoe_swapab_f16(x_f16 voidptr, w_f16 voidptr, y_f16 voidptr, m i32, n i32, k i32, stream voidptr) int
fn C.es_moe_prefetch_l2(expert_ptrs voidptr, expert_ids &i32, num_ids i32, bytes_per_expert u64, stream voidptr) int
fn C.es_moe_cluster_router_dsmem_f16(hidden_f16 voidptr, router_w_f16 voidptr, out_expert_ids &i32, out_expert_weights &f32, rows i32, hidden_dim i32, num_experts i32, top_k i32, stream voidptr) int

// MoE SM120 MMA & PDL Megakernel
fn C.es_moe_sm120_nvfp4_grouped_mma_f16(a_fp4 &u8, a_sf_ue4m3 &u8, b_fp4 &u8, b_sf_ue4m3 &u8, expert_offsets &i32, expert_ids &i32, out_f16 voidptr, num_active_experts i32, max_rows_per_expert i32, n i32, k i32, global_scale f32, stream voidptr) int
fn C.es_moe_sm120_mxfp8_grouped_mma_f16(a_e4m3 &u8, a_sf_ue8m0 &u8, b_e4m3 &u8, b_sf_ue8m0 &u8, expert_offsets &i32, expert_ids &i32, out_f16 voidptr, num_active_experts i32, max_rows_per_expert i32, n i32, k i32, stream voidptr) int
fn C.es_moe_sublayer_pdl_megakernel_f16(x_f16 voidptr, norm_w_f16 voidptr, gate_w_f16 voidptr, up_w_f16 voidptr, down_w_f16 voidptr, out_f16 voidptr, scratch_inter_f32 &f32, sentinel_epoch_buf &u32, rows i32, hidden_dim i32, inter_dim i32, eps f32, step_epoch u32, stream voidptr) int

// GEMV FP8 W8A8, Split-K & EXL3
fn C.es_fp8_w8a8_warmup_cache(stream voidptr) int
fn C.es_fp8_w8a8_linear_f16(a_e4m3 &u8, b_e4m3 &u8, scale_a f32, scale_b f32, epilogue_aux_f16 voidptr, out_f16 voidptr, m i32, n i32, k i32, epilogue_mode i32, a8_min_tokens i32, stream voidptr) int
fn C.es_gemv_splitk_det_f16(x_f16 voidptr, w_f16 voidptr, y_f16 voidptr, splitk_partials_f32 &f32, m i32, n i32, k i32, split_k i32, l2_cold_hint i32, stream voidptr) int
fn C.es_exl3_tall_m_relu2_f16(x_f16 voidptr, trellis_w &u32, suh_f16 voidptr, svh_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, bits i32, cb i32, apply_relu2 i32, mode3_fp32_accum i32, stream voidptr) int

// Norm/RoPE Cluster Mix
fn C.es_cluster_rmsnorm_mix_f16(x_f16 voidptr, residual_f16 voidptr, weight_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, eps f32, stream voidptr) int

// LM-Head Fused NVFP4 & Cluster-Major Readout
fn C.es_lmhead_nvfp4_fused_mask_top32(x_q &u8, x_sf &u8, x_gs &f32, w_q &u8, w_sf &u8, w_gs f32, grammar_mask &u32, out_top32_vals &f32, out_top32_ids &i32, scratch_vals &f32, scratch_ids &i32, b int, v int, k int, num_chunks int, stream voidptr) int
fn C.es_lmhead_cluster_major_readout_f16(x_f16 voidptr, centroids_f16 voidptr, cluster_offsets &i32, cluster_tok_ids &i32, w_clustered_f16 voidptr, grammar_mask &u32, out_vals &f32, out_ids &i32, b int, v int, k int, num_clusters int, top_clusters int, top_k int, stream voidptr) int

// Split-Vocab Sampler & CPU Exact Nucleus
fn C.es_split_vocab_gumbel_sample_f32(logits &f32, grammar_mask &u32, out_token_ids &i32, out_scores &f64, scratch_buf voidptr, scratch_bytes u64, b int, v int, temperature f32, top_k int, top_p f32, seed u64, seq_ids &u64, token_positions &u64, stream voidptr) int
fn C.es_sparse_subvocab_residual_sample_f32(p_sub &f32, q_sub &f32, sub_to_full &i32, out_full_ids &i32, out_residual_mass &f32, b int, m int, seed u64, seq_ids &u64, token_positions &u64, stream voidptr) int
fn C.es_cpu_simd16_argmax_f32(logits &f32, v int, out_id &i32, out_val &f32) int
fn C.es_cpu_exact_nucleus_f32(logits &f32, v int, temperature f32, top_k int, top_p f32, min_p f32, u01 f64, out_id &i32, out_prob &f64) int

// Conditional Graph Switch, Three-Stream Overlap & MemOp DMA
fn C.es_graph_switch_verify_create(out_handle &voidptr, d_width &i32, d_packet_tokens &i32, d_out_scores &f32, d_executed_width &i32) int
fn C.es_graph_switch_verify_launch(handle voidptr, host_pinned_packet &C.es_verify_packet_t, stream voidptr) int
fn C.es_graph_switch_verify_destroy(handle voidptr) int
fn C.es_three_stream_overlap_step(d_main &f32, d_aux &f32, d_bg &f32, d_out &f32, n int, main_stream voidptr, aux_stream voidptr, bg_stream voidptr) int
fn C.es_stream_write_value32_dma(host_mapped_flag &u32, value u32, out_used_driver_memop &i32, stream voidptr) int
fn C.es_graph_cost_probe_us(handle voidptr, host_pinned_packet &C.es_verify_packet_t, iters int, out_eager_us &f32, out_graph_us &f32, out_recommend_graph &i32, stream voidptr) int
fn C.es_graph_registry_select_profile(sm_major i32, sm_minor i32, sm_count i32, out_profile &C.es_graph_registry_profile_t) int

// QSA Fused Prepare, Ring Read, BM32 Indexer & Sparse Verify
fn C.es_qsa_fused_prepare_ring_f16(q_in_f16 voidptr, k_in_f16 voidptr, q_norm_w_f16 voidptr, k_norm_w_f16 voidptr, cos_table &f32, sin_table &f32, q_out_f16 voidptr, k_out_fp8 &u8, k_out_scales &f32, raw_k_ring_f16 voidptr, k_blocks_fp8 &u8, k_block_scales &f32, n_tok int, n_heads int, head_dim int, start_pos int, eps f32, stream voidptr) int
fn C.es_qsa_ring_read_slot_f16(raw_k_ring_f16 voidptr, out_k_f16 voidptr, pos int, n_heads int, head_dim int, stream voidptr) int
fn C.es_qsa_indexer_bm32_fp8_topk(q_idx_f16 voidptr, k_blk_fp8 &u8, k_blk_scales &f32, head_weights_f16 voidptr, out_block_ids &i32, out_scores &f32, scratch_scores &f32, scratch_meta voidptr, scratch_meta_bytes u64, num_blocks int, n_heads int, head_dim int, top_k int, stream voidptr) int
fn C.es_qsa_sparse_verify_splitk_f16(q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, sel_blocks &i32, out_f16 voidptr, scratch_partial_o &f32, scratch_partial_lse &f32, m int, n_heads int, n_kv_heads int, head_dim int, top_k int, block_tokens int, num_splits int, sm_scale f32, stream voidptr) int

// GDN Extended Ops
fn C.es_gdn_deferred_replay_flush_f32(s &f32, q_log &f32, k_log &f32, v_log &f32, g_log &f32, b_log &f32, y_out &f32, n_accepted int, h int, dk int, dv int, stream voidptr) int
fn C.es_gdn_tree_spec_conv_verify_f32(x_tree &f32, conv_state &f32, conv_w &f32, conv_out_tree &f32, s_root &f32, s_tree &f32, q_tree &f32, k_tree &f32, v_tree &f32, g_tree &f32, b_tree &f32, parent_idx &i32, y_tree &f32, n int, c int, k int, h int, dk int, dv int, stream voidptr) int
fn C.es_gdn_chunk32_bf16_splitk_wy_f32(s &f32, q_bf16 voidptr, k_bf16 voidptr, v_bf16 voidptr, g_f32 &f32, b_f32 &f32, y_out &f32, t int, h int, dk int, dv int, stream voidptr) int
fn C.es_gdn_per_key_channel_decay_pdl_f32(s &f32, q &f32, k &f32, v &f32, g_kc &f32, beta &f32, y_out &f32, h int, dk int, dv int, stream voidptr) int

// KV SKU Tuning, 4-Warp SWA Decode & PTHFA Int8 Attention
fn C.es_kv_sku_tuning_plan(sm_major i32, sm_minor i32, sm_count i32, seq_len i32, head_dim i32, out_plan &C.es_kv_sku_tuning_plan_t) int
fn C.es_kv_swa_4warp_decode_f16(q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, out_f16 voidptr, b int, n_heads int, n_kv_heads int, head_dim int, max_seq int, seq_len int, window_size int, sm_scale f32, stream voidptr) int
fn C.es_kv_pthfa_int8_attn_f16(q_f16 voidptr, k_i8 &i8, k_scale &f32, v_i8 &i8, v_scale &f32, out_f16 voidptr, b int, seq_q int, seq_k int, n_heads int, n_kv_heads int, head_dim int, causal int, q_pos_offset int, sm_scale f32, stream voidptr) int

// Dual-mode 4-warp SWA split-KV & NCM Multiscale Residual VQ
fn C.es_kv_swa_4warp_splitkv_f16(q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, out_f16 voidptr, scratch_partial_o &f32, scratch_partial_lse &f32, b int, n_heads int, n_kv_heads int, head_dim int, max_seq int, seq_len int, window_size int, mode int, max_splits int, sm_scale f32, stream voidptr) int
fn C.es_ncm_residual_vq_step_f16(residual_in_f16 voidptr, codebook_f16 voidptr, out_codes &i32, out_quantized_f16 voidptr, num_pos i32, codebook_size i32, dim i32, stream voidptr) int
fn C.es_ncm_upsample_accum_f16(coarse_f16 voidptr, accum_f16 voidptr, residual_inout_f16 voidptr, coarse_len i32, target_len i32, dim i32, mode_linear i32, stream voidptr) int

// ============================================================================
// Public V Wrappers (extended CUDA kernel entry points)
// ============================================================================

pub fn moe_singleton_share_f32(expert_ids &i32, expert_weights &f32, router_logits &f32, rows i32, top_k i32, num_experts i32, min_rows_thresh i32, max_logit_delta f32, out_swapped_count &i32, stream Stream) int {
	return C.es_moe_singleton_share_f32(expert_ids, expert_weights, router_logits, rows, top_k, num_experts, min_rows_thresh, max_logit_delta, out_swapped_count, stream)
}

pub fn moe_route_prior_soft_keep_f32(router_logits &f32, resident_mask &u8, prior_bias &f32, out_expert_ids &i32, out_weights &f32, rows i32, num_experts i32, top_k i32, resident_bonus f32, soft_route_thresh f32, keep_top_m i32, stream Stream) int {
	return C.es_moe_route_prior_soft_keep_f32(router_logits, resident_mask, prior_bias, out_expert_ids, out_weights, rows, num_experts, top_k, resident_bonus, soft_route_thresh, keep_top_m, stream)
}

pub fn moe_more_lookahead_f16(hidden_f16 voidptr, next_router_w_f16 voidptr, scratch_scores_f32 &f32, out_prefetch_ids &i32, out_prefetch_scores &f32, rows i32, hidden_dim i32, num_experts i32, prefetch_k i32, stream Stream) int {
	return C.es_moe_more_lookahead_f16(hidden_f16, next_router_w_f16, scratch_scores_f32, out_prefetch_ids, out_prefetch_scores, rows, hidden_dim, num_experts, prefetch_k, stream)
}

pub fn moe_fused_router_shared_gu_f16(hidden_f16 voidptr, router_w_f16 voidptr, shared_gate_w_f16 voidptr, shared_up_w_f16 voidptr, out_expert_ids &i32, out_expert_weights &f32, out_shared_swiglu_f16 voidptr, rows i32, hidden_dim i32, shared_inter_dim i32, num_experts i32, top_k i32, stream Stream) int {
	return C.es_moe_fused_router_shared_gu_f16(hidden_f16, router_w_f16, shared_gate_w_f16, shared_up_w_f16, out_expert_ids, out_expert_weights, out_shared_swiglu_f16, rows, hidden_dim, shared_inter_dim, num_experts, top_k, stream)
}

pub fn moe_monomoe_swapab_f16(x_f16 voidptr, w_f16 voidptr, y_f16 voidptr, m i32, n i32, k i32, stream Stream) int {
	return C.es_moe_monomoe_swapab_f16(x_f16, w_f16, y_f16, m, n, k, stream)
}

pub fn moe_prefetch_l2(expert_ptrs voidptr, expert_ids &i32, num_ids i32, bytes_per_expert u64, stream Stream) int {
	return C.es_moe_prefetch_l2(expert_ptrs, expert_ids, num_ids, bytes_per_expert, stream)
}

pub fn moe_cluster_router_dsmem_f16(hidden_f16 voidptr, router_w_f16 voidptr, out_expert_ids &i32, out_expert_weights &f32, rows i32, hidden_dim i32, num_experts i32, top_k i32, stream Stream) int {
	return C.es_moe_cluster_router_dsmem_f16(hidden_f16, router_w_f16, out_expert_ids, out_expert_weights, rows, hidden_dim, num_experts, top_k, stream)
}

pub fn moe_sm120_nvfp4_grouped_mma_f16(a_fp4 &u8, a_sf_ue4m3 &u8, b_fp4 &u8, b_sf_ue4m3 &u8, expert_offsets &i32, expert_ids &i32, out_f16 voidptr, num_active_experts i32, max_rows_per_expert i32, n i32, k i32, global_scale f32, stream Stream) int {
	return C.es_moe_sm120_nvfp4_grouped_mma_f16(a_fp4, a_sf_ue4m3, b_fp4, b_sf_ue4m3, expert_offsets, expert_ids, out_f16, num_active_experts, max_rows_per_expert, n, k, global_scale, stream)
}

pub fn moe_sm120_mxfp8_grouped_mma_f16(a_e4m3 &u8, a_sf_ue8m0 &u8, b_e4m3 &u8, b_sf_ue8m0 &u8, expert_offsets &i32, expert_ids &i32, out_f16 voidptr, num_active_experts i32, max_rows_per_expert i32, n i32, k i32, stream Stream) int {
	return C.es_moe_sm120_mxfp8_grouped_mma_f16(a_e4m3, a_sf_ue8m0, b_e4m3, b_sf_ue8m0, expert_offsets, expert_ids, out_f16, num_active_experts, max_rows_per_expert, n, k, stream)
}

pub fn moe_sublayer_pdl_megakernel_f16(x_f16 voidptr, norm_w_f16 voidptr, gate_w_f16 voidptr, up_w_f16 voidptr, down_w_f16 voidptr, out_f16 voidptr, scratch_inter_f32 &f32, sentinel_epoch_buf &u32, rows i32, hidden_dim i32, inter_dim i32, eps f32, step_epoch u32, stream Stream) int {
	return C.es_moe_sublayer_pdl_megakernel_f16(x_f16, norm_w_f16, gate_w_f16, up_w_f16, down_w_f16, out_f16, scratch_inter_f32, sentinel_epoch_buf, rows, hidden_dim, inter_dim, eps, step_epoch, stream)
}

pub fn fp8_w8a8_warmup_cache(stream Stream) int {
	return C.es_fp8_w8a8_warmup_cache(stream)
}

pub fn fp8_w8a8_linear_f16(a_e4m3 &u8, b_e4m3 &u8, scale_a f32, scale_b f32, epilogue_aux_f16 voidptr, out_f16 voidptr, m i32, n i32, k i32, epilogue_mode i32, a8_min_tokens i32, stream Stream) int {
	return C.es_fp8_w8a8_linear_f16(a_e4m3, b_e4m3, scale_a, scale_b, epilogue_aux_f16, out_f16, m, n, k, epilogue_mode, a8_min_tokens, stream)
}

pub fn gemv_splitk_det_f16(x_f16 voidptr, w_f16 voidptr, y_f16 voidptr, splitk_partials_f32 &f32, m i32, n i32, k i32, split_k i32, l2_cold_hint i32, stream Stream) int {
	return C.es_gemv_splitk_det_f16(x_f16, w_f16, y_f16, splitk_partials_f32, m, n, k, split_k, l2_cold_hint, stream)
}

pub fn exl3_tall_m_relu2_f16(x_f16 voidptr, trellis_w &u32, suh_f16 voidptr, svh_f16 voidptr, y_f16 voidptr, rows i32, k_dim i32, n_dim i32, bits i32, cb i32, apply_relu2 i32, mode3_fp32_accum i32, stream Stream) int {
	return C.es_exl3_tall_m_relu2_f16(x_f16, trellis_w, suh_f16, svh_f16, y_f16, rows, k_dim, n_dim, bits, cb, apply_relu2, mode3_fp32_accum, stream)
}

pub fn cluster_rmsnorm_mix_f16(x_f16 voidptr, residual_f16 voidptr, weight_f16 voidptr, out_f16 voidptr, rows i32, hidden_dim i32, eps f32, stream Stream) int {
	return C.es_cluster_rmsnorm_mix_f16(x_f16, residual_f16, weight_f16, out_f16, rows, hidden_dim, eps, stream)
}

pub fn lmhead_nvfp4_fused_mask_top32(x_q &u8, x_sf &u8, x_gs &f32, w_q &u8, w_sf &u8, w_gs f32, grammar_mask &u32, out_top32_vals &f32, out_top32_ids &i32, scratch_vals &f32, scratch_ids &i32, b int, v int, k int, num_chunks int, stream Stream) int {
	return C.es_lmhead_nvfp4_fused_mask_top32(x_q, x_sf, x_gs, w_q, w_sf, w_gs, grammar_mask, out_top32_vals, out_top32_ids, scratch_vals, scratch_ids, b, v, k, num_chunks, stream)
}

pub fn lmhead_cluster_major_readout_f16(x_f16 voidptr, centroids_f16 voidptr, cluster_offsets &i32, cluster_tok_ids &i32, w_clustered_f16 voidptr, grammar_mask &u32, out_vals &f32, out_ids &i32, b int, v int, k int, num_clusters int, top_clusters int, top_k int, stream Stream) int {
	return C.es_lmhead_cluster_major_readout_f16(x_f16, centroids_f16, cluster_offsets, cluster_tok_ids, w_clustered_f16, grammar_mask, out_vals, out_ids, b, v, k, num_clusters, top_clusters, top_k, stream)
}

pub fn split_vocab_gumbel_sample_f32(logits &f32, grammar_mask &u32, out_token_ids &i32, out_scores &f64, scratch_buf voidptr, scratch_bytes u64, b int, v int, temperature f32, top_k int, top_p f32, seed u64, seq_ids &u64, token_positions &u64, stream Stream) int {
	return C.es_split_vocab_gumbel_sample_f32(logits, grammar_mask, out_token_ids, out_scores, scratch_buf, scratch_bytes, b, v, temperature, top_k, top_p, seed, seq_ids, token_positions, stream)
}

pub fn sparse_subvocab_residual_sample_f32(p_sub &f32, q_sub &f32, sub_to_full &i32, out_full_ids &i32, out_residual_mass &f32, b int, m int, seed u64, seq_ids &u64, token_positions &u64, stream Stream) int {
	return C.es_sparse_subvocab_residual_sample_f32(p_sub, q_sub, sub_to_full, out_full_ids, out_residual_mass, b, m, seed, seq_ids, token_positions, stream)
}

pub fn cpu_simd16_argmax_f32(logits &f32, v int, out_id &i32, out_val &f32) int {
	return C.es_cpu_simd16_argmax_f32(logits, v, out_id, out_val)
}

pub fn cpu_exact_nucleus_f32(logits &f32, v int, temperature f32, top_k int, top_p f32, min_p f32, u01 f64, out_id &i32, out_prob &f64) int {
	return C.es_cpu_exact_nucleus_f32(logits, v, temperature, top_k, top_p, min_p, u01, out_id, out_prob)
}

pub fn graph_switch_verify_create(out_handle &voidptr, d_width &i32, d_packet_tokens &i32, d_out_scores &f32, d_executed_width &i32) int {
	return C.es_graph_switch_verify_create(out_handle, d_width, d_packet_tokens, d_out_scores, d_executed_width)
}

pub fn graph_switch_verify_launch(handle voidptr, host_pinned_packet &C.es_verify_packet_t, stream Stream) int {
	return C.es_graph_switch_verify_launch(handle, host_pinned_packet, stream)
}

pub fn graph_switch_verify_destroy(handle voidptr) int {
	return C.es_graph_switch_verify_destroy(handle)
}

pub fn three_stream_overlap_step(d_main &f32, d_aux &f32, d_bg &f32, d_out &f32, n int, main_stream Stream, aux_stream Stream, bg_stream Stream) int {
	return C.es_three_stream_overlap_step(d_main, d_aux, d_bg, d_out, n, main_stream, aux_stream, bg_stream)
}

pub fn stream_write_value32_dma(host_mapped_flag &u32, value u32, out_used_driver_memop &i32, stream Stream) int {
	return C.es_stream_write_value32_dma(host_mapped_flag, value, out_used_driver_memop, stream)
}

pub fn graph_cost_probe_us(handle voidptr, host_pinned_packet &C.es_verify_packet_t, iters int, out_eager_us &f32, out_graph_us &f32, out_recommend_graph &i32, stream Stream) int {
	return C.es_graph_cost_probe_us(handle, host_pinned_packet, iters, out_eager_us, out_graph_us, out_recommend_graph, stream)
}

pub fn graph_registry_select_profile(sm_major i32, sm_minor i32, sm_count i32, out_profile &C.es_graph_registry_profile_t) int {
	return C.es_graph_registry_select_profile(sm_major, sm_minor, sm_count, out_profile)
}

pub fn qsa_fused_prepare_ring_f16(q_in_f16 voidptr, k_in_f16 voidptr, q_norm_w_f16 voidptr, k_norm_w_f16 voidptr, cos_table &f32, sin_table &f32, q_out_f16 voidptr, k_out_fp8 &u8, k_out_scales &f32, raw_k_ring_f16 voidptr, k_blocks_fp8 &u8, k_block_scales &f32, n_tok int, n_heads int, head_dim int, start_pos int, eps f32, stream Stream) int {
	return C.es_qsa_fused_prepare_ring_f16(q_in_f16, k_in_f16, q_norm_w_f16, k_norm_w_f16, cos_table, sin_table, q_out_f16, k_out_fp8, k_out_scales, raw_k_ring_f16, k_blocks_fp8, k_block_scales, n_tok, n_heads, head_dim, start_pos, eps, stream)
}

pub fn qsa_ring_read_slot_f16(raw_k_ring_f16 voidptr, out_k_f16 voidptr, pos int, n_heads int, head_dim int, stream Stream) int {
	return C.es_qsa_ring_read_slot_f16(raw_k_ring_f16, out_k_f16, pos, n_heads, head_dim, stream)
}

pub fn qsa_indexer_bm32_fp8_topk(q_idx_f16 voidptr, k_blk_fp8 &u8, k_blk_scales &f32, head_weights_f16 voidptr, out_block_ids &i32, out_scores &f32, scratch_scores &f32, scratch_meta voidptr, scratch_meta_bytes u64, num_blocks int, n_heads int, head_dim int, top_k int, stream Stream) int {
	return C.es_qsa_indexer_bm32_fp8_topk(q_idx_f16, k_blk_fp8, k_blk_scales, head_weights_f16, out_block_ids, out_scores, scratch_scores, scratch_meta, scratch_meta_bytes, num_blocks, n_heads, head_dim, top_k, stream)
}

pub fn qsa_sparse_verify_splitk_f16(q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, sel_blocks &i32, out_f16 voidptr, scratch_partial_o &f32, scratch_partial_lse &f32, m int, n_heads int, n_kv_heads int, head_dim int, top_k int, block_tokens int, num_splits int, sm_scale f32, stream Stream) int {
	return C.es_qsa_sparse_verify_splitk_f16(q_f16, k_cache_f16, v_cache_f16, sel_blocks, out_f16, scratch_partial_o, scratch_partial_lse, m, n_heads, n_kv_heads, head_dim, top_k, block_tokens, num_splits, sm_scale, stream)
}

pub fn gdn_deferred_replay_flush_f32(s &f32, q_log &f32, k_log &f32, v_log &f32, g_log &f32, b_log &f32, y_out &f32, n_accepted int, h int, dk int, dv int, stream Stream) int {
	return C.es_gdn_deferred_replay_flush_f32(s, q_log, k_log, v_log, g_log, b_log, y_out, n_accepted, h, dk, dv, stream)
}

pub fn gdn_tree_spec_conv_verify_f32(x_tree &f32, conv_state &f32, conv_w &f32, conv_out_tree &f32, s_root &f32, s_tree &f32, q_tree &f32, k_tree &f32, v_tree &f32, g_tree &f32, b_tree &f32, parent_idx &i32, y_tree &f32, n int, c int, k int, h int, dk int, dv int, stream Stream) int {
	return C.es_gdn_tree_spec_conv_verify_f32(x_tree, conv_state, conv_w, conv_out_tree, s_root, s_tree, q_tree, k_tree, v_tree, g_tree, b_tree, parent_idx, y_tree, n, c, k, h, dk, dv, stream)
}

pub fn gdn_chunk32_bf16_splitk_wy_f32(s &f32, q_bf16 voidptr, k_bf16 voidptr, v_bf16 voidptr, g_f32 &f32, b_f32 &f32, y_out &f32, t int, h int, dk int, dv int, stream Stream) int {
	return C.es_gdn_chunk32_bf16_splitk_wy_f32(s, q_bf16, k_bf16, v_bf16, g_f32, b_f32, y_out, t, h, dk, dv, stream)
}

pub fn gdn_per_key_channel_decay_pdl_f32(s &f32, q &f32, k &f32, v &f32, g_kc &f32, beta &f32, y_out &f32, h int, dk int, dv int, stream Stream) int {
	return C.es_gdn_per_key_channel_decay_pdl_f32(s, q, k, v, g_kc, beta, y_out, h, dk, dv, stream)
}

pub fn kv_sku_tuning_plan(sm_major i32, sm_minor i32, sm_count i32, seq_len i32, head_dim i32, out_plan &C.es_kv_sku_tuning_plan_t) int {
	return C.es_kv_sku_tuning_plan(sm_major, sm_minor, sm_count, seq_len, head_dim, out_plan)
}

pub fn kv_swa_4warp_decode_f16(q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, out_f16 voidptr, b int, n_heads int, n_kv_heads int, head_dim int, max_seq int, seq_len int, window_size int, sm_scale f32, stream Stream) int {
	return C.es_kv_swa_4warp_decode_f16(q_f16, k_cache_f16, v_cache_f16, out_f16, b, n_heads, n_kv_heads, head_dim, max_seq, seq_len, window_size, sm_scale, stream)
}

pub fn kv_pthfa_int8_attn_f16(q_f16 voidptr, k_i8 &i8, k_scale &f32, v_i8 &i8, v_scale &f32, out_f16 voidptr, b int, seq_q int, seq_k int, n_heads int, n_kv_heads int, head_dim int, causal int, q_pos_offset int, sm_scale f32, stream Stream) int {
	return C.es_kv_pthfa_int8_attn_f16(q_f16, k_i8, k_scale, v_i8, v_scale, out_f16, b, seq_q, seq_k, n_heads, n_kv_heads, head_dim, causal, q_pos_offset, sm_scale, stream)
}

pub fn kv_swa_4warp_splitkv_f16(q_f16 voidptr, k_cache_f16 voidptr, v_cache_f16 voidptr, out_f16 voidptr, scratch_partial_o &f32, scratch_partial_lse &f32, b int, n_heads int, n_kv_heads int, head_dim int, max_seq int, seq_len int, window_size int, mode int, max_splits int, sm_scale f32, stream Stream) int {
	return C.es_kv_swa_4warp_splitkv_f16(q_f16, k_cache_f16, v_cache_f16, out_f16, scratch_partial_o, scratch_partial_lse, b, n_heads, n_kv_heads, head_dim, max_seq, seq_len, window_size, mode, max_splits, sm_scale, stream)
}

pub fn ncm_residual_vq_step_f16(residual_in_f16 voidptr, codebook_f16 voidptr, out_codes &i32, out_quantized_f16 voidptr, num_pos i32, codebook_size i32, dim i32, stream Stream) int {
	return C.es_ncm_residual_vq_step_f16(residual_in_f16, codebook_f16, out_codes, out_quantized_f16, num_pos, codebook_size, dim, stream)
}

pub fn ncm_upsample_accum_f16(coarse_f16 voidptr, accum_f16 voidptr, residual_inout_f16 voidptr, coarse_len i32, target_len i32, dim i32, mode_linear i32, stream Stream) int {
	return C.es_ncm_upsample_accum_f16(coarse_f16, accum_f16, residual_inout_f16, coarse_len, target_len, dim, mode_linear, stream)
}
