#ifndef ES_KERNELS_KV_ATTN_H
#define ES_KERNELS_KV_ATTN_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Paged, Flash, Split-KV, Cluster, Hydragen, and SealKV Attention Kernels */

/* Pre-allocate per-stream split-KV scratch before CUDA graph capture. */
es_status_t es_sealkv_prewarm_scratch(es_stream_t stream);

/* Online-dequant NVFP4 paged attention decode (reads SealKV sink/tail FP16 + sealed NVFP4).
 * sealkv_fp16 layout: [num_slots, 2, page_size, num_kv_heads, head_dim] (plane 0 = K, plane 1 = V). */
es_status_t es_nvfp4_paged_attn_decode(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    void* out,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* d_topk_indices,
    int32_t top_k,
    es_stream_t stream);

/* NVFP4 paged attention prefill (causal flash-style over paged NVFP4 KV cache). */
es_status_t es_nvfp4_paged_attn_prefill(    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    void* out,
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    es_stream_t stream);

/* Wide multi-row causal paged attention over NVFP4 + SealKV FP16 cache. */
es_status_t es_nvfp4_paged_attn_wide_verify(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    void* out,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t local_tail_pages,
    int32_t rows,
    es_stream_t stream);

/* Wide multi-row causal paged attention with fused sigmoid gate and Hadamard rotation. */
es_status_t es_nvfp4_paged_attn_wide_verify_gated(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    const void* gate_buf,
    const void* o_suh,
    void* out_had,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t local_tail_pages,
    int32_t rows,
    es_stream_t stream);

/* Multi-row causal Split-KV GQA decode attention over NVFP4 + SealKV FP16 cache.
 * prefer_shared_kv: 1 = force shared-KV kernel (rows 2..4), 0 = force rows-grid kernel, <0 = auto (est_kv_toks >= 2048). */
es_status_t es_nvfp4_paged_attn_decode_mr_ex(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    void* out,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t rows,
    int32_t prefer_shared_kv,
    es_stream_t stream);

/* Multi-row causal Split-KV GQA decode attention with fused sigmoid gate + o_proj suh Hadamard epilogue.
 * prefer_shared_kv: 1 = force shared-KV kernel (rows 2..4), 0 = force rows-grid kernel, <0 = auto (est_kv_toks >= 2048). */
es_status_t es_nvfp4_paged_attn_decode_mr_gated(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    const void* gate_buf,
    const void* o_suh,
    void* out_had,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t rows,
    int32_t prefer_shared_kv,
    es_stream_t stream);

/* Multi-row causal Split-KV GQA decode attention over NVFP4 + SealKV FP16 cache. */
es_status_t es_nvfp4_paged_attn_decode_mr(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    void* out,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* d_topk_indices,
    int32_t top_k,
    int32_t rows,
    es_stream_t stream);

/* 1-pass NVFP4 + SealKV FP16 paged KV dequantization into flat FP16 [kv_len, num_kv_heads, head_dim]. */
/* FlashAttention-2 flat FP16 causal GQA prefill kernel. */
es_status_t es_flash_attn_prefill_flat_f16(
    const void* q_f16,
    const void* k_flat_f16,
    const void* v_flat_f16,
    void* out_f16,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset,
    es_stream_t stream);

/* Wave R-A: Fused paged decode attention + sigmoid gate + suh + FWHT-128. */
es_status_t es_nvfp4_paged_attn_decode_gated_suh_had(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    es_stream_t stream);

/* Wave R-B: TreeWY paged decode attention + KV compaction + PLE tree verify/commit (arXiv:2608.20961). */
es_status_t es_nvfp4_paged_attn_decode_tree(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices,
    int32_t top_k, int32_t rows, const uint16_t* d_tree_mask, es_stream_t stream);

es_status_t es_kv_compact_accepted_path(
    void* k_nvfp4, void* k_scales_e4m3, void* v_nvfp4, void* v_scales_e4m3,
    void* sealkv_fp16, const int32_t* page_fp16_slot, const int32_t* d_block_table,
    const int32_t* d_accept_path, int32_t base_kv, int32_t keep_n, int32_t kv_num_layers,
    int64_t layer_k_stride, int64_t layer_ks_stride, int64_t layer_v_stride,
    int64_t layer_vs_stride, int64_t layer_sk_stride, int32_t max_seq_pages,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream);

/* Wave R-B: TriangleMix sparse QSA prefill (arXiv:2507.21526) & UniPrefill (arXiv:2605.06221). */
es_status_t es_flash_attn_prefill_triangle_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    int32_t sink_tokens, int32_t window_tokens, int32_t last_full_tokens, es_stream_t stream);

es_status_t es_flash_attn_prefill_scored_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    float* d_block_scores, es_stream_t stream);

/* Wave R-D3: Hydragen, RelaxKV, SpeCache, PillarAttn */
int es_hydragen_shared_prefix_qsa_f16(
    const void* q_f16, const void* k_nvfp4, const void* k_scales, const void* k_mean,
    const void* v_nvfp4, const void* v_scales, const void* sealkv_fp16, const int32_t* page_fp16_slot,
    const int32_t* shared_page_ids, int n_shared_pages, int shared_len, int B, int num_q_heads,
    int num_kv_heads, int head_dim, int page_size, float scale, void* o_prefix_f16,
    float* lse_prefix_f32, es_stream_t stream);

int es_hydragen_merge_prefix_suffix_f16(
    const void* o_pfx_f16, const float* lse_pfx, const void* o_sfx_f16, const float* lse_sfx,
    void* o_out_f16, int B, int num_q_heads, int head_dim, es_stream_t stream);

/* SealKV split-KV runtime cap and Async-Attn prefill shift */
void es_set_sealkv_max_splits(int32_t max_splits);

int es_attn_cluster_decode_f16(
    void* out_f16,
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    const void* gate_f16,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    es_stream_t stream);

int es_gr_cluster_norm_down_f16(
    void* out_f16,
    const void* streams_f16,
    const void* norm_w_f16,
    const void* down_w_f16,
    int rows,
    int n_streams,
    int dim,
    float eps,
    es_stream_t stream);

/* KV SKU Tuning, 4-Warp SWA Decode & PTHFA Int8 Attention */
es_status_t es_kv_sku_tuning_plan(
    int32_t sm_major,
    int32_t sm_minor,
    int32_t sm_count,
    int32_t seq_len,
    int32_t head_dim,
    es_kv_sku_tuning_plan_t* out_plan);

es_status_t es_kv_swa_4warp_decode_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    void* out_f16,
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    float sm_scale,
    es_stream_t stream);

es_status_t es_kv_pthfa_int8_attn_f16(
    const void* q_f16,
    const int8_t* k_i8,
    const float* k_scale,
    const int8_t* v_i8,
    const float* v_scale,
    void* out_f16,
    int B,
    int seq_q,
    int seq_k,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int causal,
    int q_pos_offset,
    float sm_scale,
    es_stream_t stream);

/* Dual-mode 4-warp SWA split-KV & Multiscale Residual VQ */
es_status_t es_kv_swa_4warp_splitkv_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    void* out_f16,
    float* scratch_partial_o,
    float* scratch_partial_lse,
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    int mode,
    int max_splits,
    float sm_scale,
    es_stream_t stream);

es_status_t es_kv_gqa_splitkv_verify_f16(
    const void* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_verify,
    const void* v_verify,
    const uint64_t* d_tree_mask,
    float* d_split_out,
    float* d_split_lse,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t verify_len,
    int32_t prefix_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_prefix_splits,
    float sm_scale,
    es_stream_t stream);

es_status_t es_gpu_sort_verify_trie_u32(
    const uint32_t* d_root_tokens,
    const uint32_t* d_candidates,
    uint32_t* d_out_tokens,
    int32_t* d_out_parents,
    uint64_t* d_out_mask,
    int32_t* d_out_valid_count,
    int32_t batch_size,
    int32_t num_cands,
    int32_t depth_k,
    int32_t tree_width,
    es_stream_t stream);

es_status_t es_fa2_bias_ssmax_f16(
    const void* q,
    const void* k,
    const void* v,
    const float* key_bias,
    const float* ssmax_sigma,
    const int32_t* d_orig_pos,
    const int32_t* d_kept_pos,
    void* out,
    int32_t bsz,
    int32_t seqlen_q,
    int32_t seqlen_k,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t ssmax_enabled,
    es_stream_t stream);

es_status_t es_cumulant_hull_attn_f16(
    const void* q,
    const void* k_raw,
    const void* v_raw,
    const void* k_bg_mean,
    const void* v_bg_mean,
    const float* k_bg_var,
    const float* bg_n_eff,
    const uint8_t* bg_excluded,
    const void* k_bg_peak,
    const void* v_bg_peak,
    const void* k_rel,
    const void* k_dc_mean,
    const float* psi_cos,
    const float* psi_sin,
    const float* center_cos,
    const float* center_sin,
    void* out,
    float* d_page_scores,
    int32_t bsz,
    int32_t n_raw,
    int32_t n_bg,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float tau_bg,
    float c_max,
    es_stream_t stream);

/* Log2 conditional-rescale & Split-D M4N2 attention, Cauchy-Schwarz cert top-k, LongRoPE guard */
es_status_t es_attn_log2_cond_rescale_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    uint64_t* d_rescale_cnt,
    uint64_t* d_tile_cnt,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float fp8_v_scale,
    int32_t causal,
    int32_t q_offset,
    es_stream_t stream);

es_status_t es_attn_splitd_m4n2_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    es_stream_t stream);

es_status_t es_kv_cauchy_schwarz_build_err_f16(
    const void* keys_exact,
    const int8_t* keys_q8,
    const float* row_scales,
    float* out_err_pad,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream);

es_status_t es_kv_cauchy_schwarz_cert_topk_f16(
    const void* queries,
    const int8_t* keys_q8,
    const float* row_scales,
    const float* err_pad,
    const void* keys_exact,
    int32_t* out_indices,
    float* out_scores,
    int32_t* out_refined_cnt,
    int32_t num_queries,
    int32_t num_rows,
    int32_t dim,
    int32_t top_k,
    int32_t disable_cert_refinement,
    es_stream_t stream);

es_status_t es_longrope_freq_switch_guard_f16(
    const void* x,
    void* out,
    const int32_t* positions,
    const float* short_factors,
    const float* long_factors,
    int32_t* d_active_regime,
    int32_t* d_mismatch_flag,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float base_theta,
    int32_t original_max_pos,
    int32_t total_seq_len,
    int32_t cached_regime_id,
    int32_t lock_long_regime,
    es_stream_t stream);

es_status_t es_wht_reg_shuffle_pow2_f16(
    const void* x_in,
    void* x_out,
    const float* mean_in,
    float* mean_out,
    int32_t num_rows,
    int32_t mean_rows,
    int32_t d_orig,
    int32_t d_pad,
    es_stream_t stream);

es_status_t es_attn_hybrid_sink_fp16_tail_q_f16(
    const void* q,
    const void* k_early,
    const void* v_early,
    const void* k_tail_q,
    const void* v_tail_q,
    const void* k_tail_scales,
    const void* v_tail_scales,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_early,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    int32_t tail_mode,
    es_stream_t stream);

/* Optional per-KV-head ring mask extension (0=full/quantized tail retained,
 * 1=strictly sink [0, sink_len) U recent ring [attend_len - window_len, attend_len)).
 * Passing is_streaming_head == NULL preserves es_attn_hybrid_sink_fp16_tail_q_f16 bit-identically. */
es_status_t es_attn_hybrid_sink_fp16_tail_q_masked_f16(
    const void* q,
    const void* k_early,
    const void* v_early,
    const void* k_tail_q,
    const void* v_tail_q,
    const void* k_tail_scales,
    const void* v_tail_scales,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_early,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    int32_t tail_mode,
    const uint8_t* is_streaming_head,
    int32_t sink_len,
    int32_t window_len,
    es_stream_t stream);

/* Tensor-core NVFP4 paged prefill GQA attention. */
int es_nvfp4_paged_prefill_gqa_tc(
    const void* q,
    const void* k_nvfp4,
    const void* k_scales,
    const void* k_mean,
    const void* v_nvfp4,
    const void* v_scales,
    const void* page_fp16_buf,
    const int32_t* page_fp16_slot,
    const int32_t* block_table,
    void* out,
    int32_t rows,
    int32_t start_pos,
    int32_t kv_len,
    int32_t max_seq_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* topk_indices,
    int32_t topk_k,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_KV_ATTN_H */
