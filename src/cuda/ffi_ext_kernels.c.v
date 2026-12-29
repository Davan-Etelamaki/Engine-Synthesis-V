module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels/types.h>
#include <es_kernels/common.h>
#include <es_kernels/gdn.h>
#include <es_kernels/gemv.h>
#include <es_kernels/kv_attn.h>
#include <es_kernels/kv_cache.h>
#include <es_kernels/moe.h>
#include <es_kernels/ops.h>

@[typedef]
pub struct C.es_verify_packet_t {
pub mut:
	width     i32
	seq_id    i32
	base_pos  i32
	flags     i32
	draft_ids [8]i32
}

pub type EsVerifyPacket = C.es_verify_packet_t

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

pub type EsGraphRegistryProfile = C.es_graph_registry_profile_t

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

pub type EsKvSkuTuningPlan = C.es_kv_sku_tuning_plan_t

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
// Pass voidptr to C11 es_graph_switch_handle_t* out-param (implicit void* conversion).
@[nonnull: 'out_handle']
@[noescape: 'out_handle']
fn C.es_graph_switch_verify_create(out_handle voidptr, d_width &i32, d_packet_tokens &i32, d_out_scores &f32, d_executed_width &i32) int
// es_graph_switch_verify_launch issues async cudaMemcpyAsync H2D reads from host_pinned_packet without syncing.
fn C.es_graph_switch_verify_launch(handle voidptr, host_pinned_packet &EsVerifyPacket, stream voidptr) int
fn C.es_graph_switch_verify_destroy(handle voidptr) int
fn C.es_three_stream_overlap_step(d_main &f32, d_aux &f32, d_bg &f32, d_out &f32, n int, main_stream voidptr, aux_stream voidptr, bg_stream voidptr) int
fn C.es_stream_write_value32_dma(host_mapped_flag &u32, value u32, out_used_driver_memop &i32, stream voidptr) int
@[noescape: 'host_pinned_packet, out_eager_us, out_graph_us, out_recommend_graph']
fn C.es_graph_cost_probe_us(handle voidptr, host_pinned_packet &EsVerifyPacket, iters int, out_eager_us &f32, out_graph_us &f32, out_recommend_graph &i32, stream voidptr) int
@[nonnull: 'out_profile']
@[noescape: 'out_profile']
fn C.es_graph_registry_select_profile(sm_major i32, sm_minor i32, sm_count i32, out_profile &EsGraphRegistryProfile) int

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
@[nonnull: 'out_plan']
@[noescape: 'out_plan']
fn C.es_kv_sku_tuning_plan(sm_major i32, sm_minor i32, sm_count i32, seq_len i32, head_dim i32, out_plan &EsKvSkuTuningPlan) int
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
	return C.es_graph_switch_verify_create(voidptr(out_handle), d_width, d_packet_tokens, d_out_scores, d_executed_width)
}

pub fn graph_switch_verify_launch(handle voidptr, host_pinned_packet &EsVerifyPacket, stream Stream) int {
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

pub fn graph_cost_probe_us(handle voidptr, host_pinned_packet &EsVerifyPacket, iters int, out_eager_us &f32, out_graph_us &f32, out_recommend_graph &i32, stream Stream) int {
	return C.es_graph_cost_probe_us(handle, host_pinned_packet, iters, out_eager_us, out_graph_us, out_recommend_graph, stream)
}

pub fn graph_registry_select_profile(sm_major i32, sm_minor i32, sm_count i32, out_profile &EsGraphRegistryProfile) int {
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

pub fn kv_sku_tuning_plan(sm_major i32, sm_minor i32, sm_count i32, seq_len i32, head_dim i32, out_plan &EsKvSkuTuningPlan) int {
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

// --- Merged from src/cuda/ffi_mxfp4_splitd_gdn.v (MXFP4/SplitD/GDN/Philox) ---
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

// --- Merged from src/cuda/ffi_streamk_ranked_scan.v (Stream-K/ranked scan/KD-tree) ---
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

// --- Merged from src/cuda/ffi_qsa.v (QSA indexer and KV hot cache) ---
fn C.es_qsa_indexer_compress_4tok_f16(dst_blocks_f16 voidptr, src_keys_f16 voidptr, num_tokens int, n_heads int, head_dim int, compress_ratio int, stream voidptr) int
fn C.es_qsa_indexer_score_topk_f16(out_block_ids &i32, out_scores &f32, hot_page_recency &i32, q_idx_f16 voidptr, k_blocks_f16 voidptr, head_weights_f16 voidptr, num_blocks int, n_heads int, head_dim int, top_k int, page_blocks int, token_pos int, stream voidptr) int
fn C.es_kv_hot_cache_step_u32(hot_tags &u32, dirty_bm &u32, promote_bm &u32, promote_count &i32, promote_slots &i32, promote_blocks &u32, src_rows_u4 &u32, dst_host_rows_u4 &u32, out_slots &i32, out_promoted &i32, req_blocks &u32, n_reqs i32, num_sets i32, pin_blocks i32, dirty_bm_words i32, promote_bm_words i32, max_q i32, vec4_per_row u32, admit_mode u32, stream voidptr) int
fn C.es_kv_nvfp4_pack_row128(src_f32 &f32, dst_packed voidptr, dst_decoded_f32 &f32, n_rows i32, scaled_mode i32, stream voidptr) int
fn C.es_kv_spec_splitk_attn_128(q_f32 &f32, k_f32 &f32, v_f32 &f32, out_f32 &f32, out_v_skipped &i32, n_blocks i32, block_tokens i32, k_splits i32, sm_scale f32, enable_v_skip i32, stream voidptr) int
fn C.es_moe_lat8_dot_225bpw(blocks_ptr voidptr, lut32_ptr &u32, lut_size u32, x_f32 &f32, out_y_f32 &f32, out_rows i32, n_blocks i32, stream voidptr) int
fn C.es_kv_flash_decode_6tier_f32(q_f32 &f32, k_f32 &f32, v_f32 &f32, out_f32 &f32, seq_len i32, head_dim i32, num_tiers i32, sm_scale f32, stream voidptr) int
fn C.es_gdn_pingpong_b2_f32(src_m0 &f32, dst_m1 &f32, dst_m2 &f32, q0 &f32, k0 &f32, v0 &f32, q1 &f32, k1 &f32, v1 &f32, decay0 &f32, beta0 &f32, decay1 &f32, beta1 &f32, out_y0 &f32, out_y1 &f32, num_heads i32, dim i32, stream voidptr) int
fn C.es_common_dual_argmax_f32(logits0_f32 &f32, logits1_f32 &f32, vocab_size i32, out_pair_i32 &i32, stream voidptr) int
fn C.es_kv_wavefront_mask_f32(seed_key_f32 &f32, block_keys_f32 &f32, out_mask &u8, num_blocks i32, key_dim i32, coh_tau f32, stream voidptr) int

pub fn qsa_indexer_compress_4tok_f16(dst_blocks_f16 voidptr, src_keys_f16 voidptr, num_tokens int, n_heads int, head_dim int, compress_ratio int, stream Stream) int {
	return C.es_qsa_indexer_compress_4tok_f16(dst_blocks_f16, src_keys_f16, num_tokens, n_heads, head_dim, compress_ratio, stream)
}

pub fn qsa_indexer_score_topk_f16(out_block_ids &i32, out_scores &f32, hot_page_recency &i32, q_idx_f16 voidptr, k_blocks_f16 voidptr, head_weights_f16 voidptr, num_blocks int, n_heads int, head_dim int, top_k int, page_blocks int, token_pos int, stream Stream) int {
	return C.es_qsa_indexer_score_topk_f16(out_block_ids, out_scores, hot_page_recency, q_idx_f16, k_blocks_f16, head_weights_f16, num_blocks, n_heads, head_dim, top_k, page_blocks, token_pos, stream)
}

pub fn kv_hot_cache_step_u32(hot_tags &u32, dirty_bm &u32, promote_bm &u32, promote_count &i32, promote_slots &i32, promote_blocks &u32, src_rows_u4 &u32, dst_host_rows_u4 &u32, out_slots &i32, out_promoted &i32, req_blocks &u32, n_reqs i32, num_sets i32, pin_blocks i32, dirty_bm_words i32, promote_bm_words i32, max_q i32, vec4_per_row u32, admit_mode u32, stream Stream) int {
	return C.es_kv_hot_cache_step_u32(hot_tags, dirty_bm, promote_bm, promote_count, promote_slots, promote_blocks, src_rows_u4, dst_host_rows_u4, out_slots, out_promoted, req_blocks, n_reqs, num_sets, pin_blocks, dirty_bm_words, promote_bm_words, max_q, vec4_per_row, admit_mode, stream)
}

pub fn kv_nvfp4_pack_row128(src_f32 &f32, dst_packed voidptr, dst_decoded_f32 &f32, n_rows i32, scaled_mode i32, stream Stream) int {
	return C.es_kv_nvfp4_pack_row128(src_f32, dst_packed, dst_decoded_f32, n_rows, scaled_mode, stream)
}

pub fn kv_spec_splitk_attn_128(q_f32 &f32, k_f32 &f32, v_f32 &f32, out_f32 &f32, out_v_skipped &i32, n_blocks i32, block_tokens i32, k_splits i32, sm_scale f32, enable_v_skip i32, stream Stream) int {
	return C.es_kv_spec_splitk_attn_128(q_f32, k_f32, v_f32, out_f32, out_v_skipped, n_blocks, block_tokens, k_splits, sm_scale, enable_v_skip, stream)
}

pub fn moe_lat8_dot_225bpw(blocks_ptr voidptr, lut32_ptr &u32, lut_size u32, x_f32 &f32, out_y_f32 &f32, out_rows i32, n_blocks i32, stream Stream) int {
	return C.es_moe_lat8_dot_225bpw(blocks_ptr, lut32_ptr, lut_size, x_f32, out_y_f32, out_rows, n_blocks, stream)
}

pub fn kv_flash_decode_6tier_f32(q_f32 &f32, k_f32 &f32, v_f32 &f32, out_f32 &f32, seq_len i32, head_dim i32, num_tiers i32, sm_scale f32, stream Stream) int {
	return C.es_kv_flash_decode_6tier_f32(q_f32, k_f32, v_f32, out_f32, seq_len, head_dim, num_tiers, sm_scale, stream)
}

pub fn gdn_pingpong_b2_f32(src_m0 &f32, dst_m1 &f32, dst_m2 &f32, q0 &f32, k0 &f32, v0 &f32, q1 &f32, k1 &f32, v1 &f32, decay0 &f32, beta0 &f32, decay1 &f32, beta1 &f32, out_y0 &f32, out_y1 &f32, num_heads i32, dim i32, stream Stream) int {
	return C.es_gdn_pingpong_b2_f32(src_m0, dst_m1, dst_m2, q0, k0, v0, q1, k1, v1, decay0, beta0, decay1, beta1, out_y0, out_y1, num_heads, dim, stream)
}

pub fn common_dual_argmax_f32(logits0_f32 &f32, logits1_f32 &f32, vocab_size i32, out_pair_i32 &i32, stream Stream) int {
	return C.es_common_dual_argmax_f32(logits0_f32, logits1_f32, vocab_size, out_pair_i32, stream)
}

pub fn kv_wavefront_mask_f32(seed_key_f32 &f32, block_keys_f32 &f32, out_mask &u8, num_blocks i32, key_dim i32, coh_tau f32, stream Stream) int {
	return C.es_kv_wavefront_mask_f32(seed_key_f32, block_keys_f32, out_mask, num_blocks, key_dim, coh_tau, stream)
}

// --- Merged from src/cuda/ffi_aqua_kv.v (Aqua KV, SGF ReRoPE, penalties) ---
fn C.es_aqua_kv_predict_f16(x_a_f16 voidptr, x_b_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, out_f16 voidptr, num_tokens i32, d_in_a i32, d_in_b i32, d_out i32, stream voidptr) int
fn C.es_aqua_kv_quant_residual_2bit(y_f16 voidptr, y_pred_f16 voidptr, out_codes &u8, out_scales &f32, out_rec_f16 voidptr, num_tokens i32, dim i32, group_size i32, use_lloyd_max i32, stream voidptr) int
fn C.es_aqua_kv_dequant_reconstruct_f16(codes &u8, scales &f32, y_pred_f16 voidptr, out_rec_f16 voidptr, num_tokens i32, dim i32, group_size i32, use_lloyd_max i32, stream voidptr) int
fn C.es_aqua_kv_anchor_4bit_quant_f16(y_f16 voidptr, out_codes &u8, out_scales &f32, out_mins &f32, num_tokens i32, dim i32, group_size i32, stream voidptr) int
fn C.es_aqua_kv_anchor_4bit_dequant_f16(codes &u8, scales &f32, mins &f32, out_y_f16 voidptr, num_tokens i32, dim i32, group_size i32, stream voidptr) int
fn C.es_aqua_kv_fused_predict_dequant_f16(x_prev_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, codes &u8, scales &f32, mins &f32, out_rec_f16 voidptr, num_tokens i32, d_in i32, d_out i32, group_size i32, mode i32, stream voidptr) int
fn C.es_sgf_rerope_slots_f16(k_f16 voidptr, d_delta_pos &f32, n_slots i32, n_kv_heads i32, head_dim i32, rot_dim i32, rope_theta f32, yarn_factor f32, stream voidptr) int
fn C.es_apply_penalties_f32(logits &f32, history &i32, hist_lens &i32, rows i32, vocab_size i32, hist_stride i32, rep_penalty f32, freq_penalty f32, pres_penalty f32, stream voidptr) int

pub fn aqua_kv_predict_f16(x_a_f16 voidptr, x_b_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, out_f16 voidptr, num_tokens i32, d_in_a i32, d_in_b i32, d_out i32, stream Stream) int {
	$if cuda ? {
		return C.es_aqua_kv_predict_f16(x_a_f16, x_b_f16, weight_f16, bias_f16, out_f16, num_tokens, d_in_a, d_in_b, d_out, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_quant_residual_2bit(y_f16 voidptr, y_pred_f16 voidptr, out_codes &u8, out_scales &f32, out_rec_f16 voidptr, num_tokens i32, dim i32, group_size i32, use_lloyd_max bool, stream Stream) int {
	$if cuda ? {
		flag := if use_lloyd_max { i32(1) } else { i32(0) }
		return C.es_aqua_kv_quant_residual_2bit(y_f16, y_pred_f16, out_codes, out_scales, out_rec_f16, num_tokens, dim, group_size, flag, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_dequant_reconstruct_f16(codes &u8, scales &f32, y_pred_f16 voidptr, out_rec_f16 voidptr, num_tokens i32, dim i32, group_size i32, use_lloyd_max bool, stream Stream) int {
	$if cuda ? {
		flag := if use_lloyd_max { i32(1) } else { i32(0) }
		return C.es_aqua_kv_dequant_reconstruct_f16(codes, scales, y_pred_f16, out_rec_f16, num_tokens, dim, group_size, flag, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_anchor_4bit_quant_f16(y_f16 voidptr, out_codes &u8, out_scales &f32, out_mins &f32, num_tokens i32, dim i32, group_size i32, stream Stream) int {
	$if cuda ? {
		return C.es_aqua_kv_anchor_4bit_quant_f16(y_f16, out_codes, out_scales, out_mins, num_tokens, dim, group_size, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_anchor_4bit_dequant_f16(codes &u8, scales &f32, mins &f32, out_y_f16 voidptr, num_tokens i32, dim i32, group_size i32, stream Stream) int {
	$if cuda ? {
		return C.es_aqua_kv_anchor_4bit_dequant_f16(codes, scales, mins, out_y_f16, num_tokens, dim, group_size, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_fused_predict_dequant_f16(x_prev_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, codes &u8, scales &f32, mins &f32, out_rec_f16 voidptr, num_tokens i32, d_in i32, d_out i32, group_size i32, mode i32, stream Stream) int {
	$if cuda ? {
		return C.es_aqua_kv_fused_predict_dequant_f16(x_prev_f16, weight_f16, bias_f16, codes, scales, mins, out_rec_f16, num_tokens, d_in, d_out, group_size, mode, stream)
	} $else {
		return -1
	}
}

pub fn sgf_rerope_slots_f16(k_f16 voidptr, d_delta_pos &f32, n_slots i32, n_kv_heads i32, head_dim i32, rot_dim i32, rope_theta f32, yarn_factor f32, stream Stream) int {
	$if cuda ? {
		return C.es_sgf_rerope_slots_f16(k_f16, d_delta_pos, n_slots, n_kv_heads, head_dim, rot_dim,
			rope_theta, yarn_factor, stream)
	} $else {
		return -1
	}
}

pub fn apply_penalties_f32(logits &f32, history &i32, hist_lens &i32, rows i32, vocab_size i32, hist_stride i32, rep_penalty f32, freq_penalty f32, pres_penalty f32, stream Stream) int {
	$if cuda ? {
		return C.es_apply_penalties_f32(logits, history, hist_lens, rows, vocab_size, hist_stride,
			rep_penalty, freq_penalty, pres_penalty, stream)
	} $else {
		return -1
	}
}
