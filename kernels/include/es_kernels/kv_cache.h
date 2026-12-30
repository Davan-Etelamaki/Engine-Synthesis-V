#ifndef ES_KERNELS_KV_CACHE_H
#define ES_KERNELS_KV_CACHE_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* KV Cache Append, SealKV Pack, QSA Indexer, Photon, and SpecCache Kernels */

/* SealKV: seal a page's FP16 open-tail slots into NVFP4 with per-page K channel mean
   subtraction. Reads the unified per-layer sealkv_fp16 arena ([slot*2]=K,[slot*2+1]=V)
   resolved through page_fp16_slot[phys]; sealed NVFP4 planes stay physical-page indexed. */
es_status_t es_sealkv_seal_page(
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    void* k_nvfp4,
    void* k_scales_e4m3,
    void* k_mean_fp16,
    void* v_nvfp4,
    void* v_scales_e4m3,
    int32_t num_pages,
    int32_t page_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    const int32_t* d_page_ids,
    es_stream_t stream);

/* Finding A fix: mirror one page's already-committed tokens from the per-layer
 * NVFP4 planes into its freshly assigned FP16 slot (exact recompute of the
 * decode reader's dequant path; the per-token fp16 append polishes the newest
 * entry afterwards). Row-0/single-sequence descriptor. */
es_status_t es_nvfp4_mirror_page(
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* v_nvfp4,
    const void* v_scales_e4m3,
    void* sealkv_fp16,
    const EsGraphDesc* desc,
    int32_t page_idx,
    int32_t phys,
    int32_t slot,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream);

/* Append new K/V tokens into SealKV FP16 staging slots: [num_slots, 2, page_size, num_kv_heads, head_dim]. */
es_status_t es_kv_append_fp16(
    const void* k_new,
    const void* v_new,
    void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const EsGraphDesc* desc,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream);

/* Append and online-quantize new K/V tokens directly into NVFP4 paged KV pool. */
es_status_t es_kv_append_nvfp4(
    const void* k_new,
    const void* v_new,
    void* k_nvfp4,
    void* k_scales_e4m3,
    const void* k_mean_fp16,
    void* v_nvfp4,
    void* v_scales_e4m3,
    const EsGraphDesc* desc,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream);

/* RetroAttention in-place FP16 output revision with FP32 accumulation:
 * attn_out[r, h, d] = (1.0f - alpha[r, h]) * attn_out[r, h, d] + alpha[r, h] * delta_out[r, h, d]. */
es_status_t es_retro_attn_revise_f16(
    void* attn_out,
    const void* delta_out,
    const float* alpha_weights,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    es_stream_t stream);

/* CompressKV GQA Semantic Retrieval Head (SRH) scorer: 1 block per Q head,
 * computes normalized dot product between q[qh] and k_sink[kvh] into head_scores[qh]. */
es_status_t es_compute_srh_head_scores_f32(
    const void* q,
    const void* k_sink,
    float* head_scores,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    es_stream_t stream);

/* PHOTON bottom-up context chunker: compresses each chunk_size fine FP16 K/V tokens
 * into 1 coarse latent K/V token via energy-weighted pooling in FP32, writing FP16. */
es_status_t es_photon_chunk_compress_f16(
    const void* k_fine,
    const void* v_fine,
    void* k_coarse,
    void* v_coarse,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    es_stream_t stream);

/* PHOTON top-down hierarchical decode attention: combines coarse latent stream (coarse_len)
 * and chunk-local fine window (fine_len) in a single online-softmax pass. */
es_status_t es_photon_hier_attn_decode_f16(
    const void* q,
    const void* k_fine,
    const void* v_fine,
    const void* k_coarse,
    const void* v_coarse,
    void* out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

/* PHOTON FP32 hyperconnection stream compressor: pools prefix rows by stride while preserving tail_keep rows verbatim. */
es_status_t es_photon_compress_streams_f32(
    const float* streams_in,
    float* streams_out,
    int32_t rows_in,
    int32_t tail_keep,
    int32_t stride,
    int32_t hidden_dim,
    int32_t hc_mult,
    es_stream_t stream);

/* Fused Q/K RMSNorm + YaRN RoPE + SealKV FP16/NVFP4 KV append (v2 with unit_offset, orig_max, page_fp16_slot). */
es_status_t es_qk_norm_rope_kv_append_v3(
    void* q_f16,
    void* k_f16,
    const void* v_f16,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* d_positions,
    const int32_t* d_block_table,
    const int32_t* d_page_fp16_slot,
    int32_t max_blocks,
    void* k_nvfp4,
    void* k_scales,
    void* v_nvfp4,
    void* v_scales,
    void* k_fp16_ring,
    void* v_fp16_ring,
    void* k_mean_fp16,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t tail_pages,
    int32_t rotary_dim,
    float theta,
    float yarn_factor,
    float yarn_mscale,
    float orig_max,
    float eps,
    int32_t unit_offset,
    void* k_pooled_minmax,
    const int32_t* d_slots,
    int32_t qsa_max_blocks,
    es_stream_t stream);

/* Wave R-A: SealKV KVarN outlier-aware seal + k_mean/k_std-restoring dequant. */
es_status_t es_sealkv_seal_page_kvarn(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16, void* k_std_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream);

es_status_t es_nvfp4_dequant_kv_layer_f16_kvarn(
    const void* k_nvfp4, const void* k_scales,
    const void* k_mean_fp16, const void* k_std_fp16,
    const void* v_nvfp4, const void* v_scales,
    const void* k_fp16_ring, const void* v_fp16_ring,
    const int32_t* d_block_table, const int32_t* d_page_fp16_slot,
    void* k_flat_f16, void* v_flat_f16,
    int32_t kv_len, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t tail_pages, es_stream_t stream);

es_status_t es_kv_append_nvfp4_indexed(
    const void* k_new, const void* v_new, void* k_nvfp4, void* k_scales_e4m3,
    const void* k_mean_fp16, void* v_nvfp4, void* v_scales_e4m3,
    const EsGraphDesc* desc, const int32_t* d_positions,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream);

/* Audit-fix: Slot-indexed multi-head QSA sparse + PHOTON fine-tail & coarse-to-fine page selector */
es_status_t es_qsa_stage_and_pool_v2(
    const void* k_new, void* k_pooled_minmax, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t bsz, int32_t new_tokens, int32_t max_blocks,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream);

es_status_t es_qsa_topk_v3(
    const void* q_f16, const void* k_minmax_f16, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t* d_topk_indices, int32_t bsz, int32_t max_blocks,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t topk_n, es_stream_t stream);

es_status_t es_photon_tail_append_f16(
    const void* k_new, const void* v_new, void* k_fine_ring, void* v_fine_ring,
    const int32_t* d_positions, int32_t rows, int32_t tail_cap,
    int32_t num_kv_heads, int32_t head_dim, es_stream_t stream);

es_status_t es_photon_select_pages_f16(
    const void* q_f16, const void* k_coarse_f16, const int32_t* d_seqlens,
    int32_t* d_topk_pages, int32_t coarse_len, int32_t chunk_size, int32_t page_size,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t topk_pages, es_stream_t stream);

int es_relaxkv_rerope_k_f16(
    const void* k_in_f16, void* k_out_f16, int num_tokens, int num_kv_heads,
    int head_dim, int rot_dim, int delta_pos, float rope_theta, float yarn_mscale,
    es_stream_t stream);

int es_specache_pack_k_2bit(
    const void* k_page_mean_f16, uint8_t* out_codes_2bit, void* out_scale_zero_f16,
    int num_pages, int num_kv_heads, int head_dim, es_stream_t stream);

int es_specache_score_pages_2bit(
    const void* q_f16, const uint8_t* codes_2bit, const void* scale_zero_f16,
    float* out_scores_f32, int num_pages, int num_q_heads, int num_kv_heads,
    int head_dim, es_stream_t stream);

int es_pillar_accumulate_scores_f16(
    const float* verify_page_scores, float* ema_page_scores, int num_pages,
    float ema_decay, es_stream_t stream);

int es_pillar_select_topk_pages(
    const float* ema_page_scores, int32_t* out_page_indices, int num_pages,
    int top_k, int sink_pages, int recent_pages, es_stream_t stream);

es_status_t es_async_attn_shift_prefill_f16(
    const void* in_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t shift_n,
    es_stream_t stream);

int es_qsa_indexer_compress_4tok_f16(
    void* dst_blocks_f16,
    const void* src_keys_f16,
    int num_tokens,
    int n_heads,
    int head_dim,
    int compress_ratio,
    es_stream_t stream);

int es_qsa_indexer_score_topk_f16(
    int* out_block_ids,
    float* out_scores,
    int* hot_page_recency,
    const void* q_idx_f16,
    const void* k_blocks_f16,
    const void* head_weights_f16,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    int page_blocks,
    int token_pos,
    es_stream_t stream);

/* QSA Fused Prepare, Ring Read, BM32 Indexer & Sparse Verify */
es_status_t es_qsa_fused_prepare_ring_f16(
    const void* q_in_f16,
    const void* k_in_f16,
    const void* q_norm_w_f16,
    const void* k_norm_w_f16,
    const float* cos_table,
    const float* sin_table,
    void* q_out_f16,
    uint8_t* k_out_fp8,
    float* k_out_scales,
    void* raw_k_ring_f16,
    uint8_t* k_blocks_fp8,
    float* k_block_scales,
    int n_tok,
    int n_heads,
    int head_dim,
    int start_pos,
    float eps,
    es_stream_t stream);

es_status_t es_qsa_ring_read_slot_f16(
    const void* raw_k_ring_f16,
    void* out_k_f16,
    int pos,
    int n_heads,
    int head_dim,
    es_stream_t stream);

es_status_t es_qsa_indexer_bm32_fp8_topk(
    const void* q_idx_f16,
    const uint8_t* k_blk_fp8,
    const float* k_blk_scales,
    const void* head_weights_f16,
    int32_t* out_block_ids,
    float* out_scores,
    float* scratch_scores,
    void* scratch_meta,
    size_t scratch_meta_bytes,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    es_stream_t stream);

es_status_t es_qsa_sparse_verify_splitk_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    const int32_t* sel_blocks,
    void* out_f16,
    float* scratch_partial_o,
    float* scratch_partial_lse,
    int M,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int top_k,
    int block_tokens,
    int num_splits,
    float sm_scale,
    es_stream_t stream);

es_status_t es_sealkv_cptc10_encode_f16(
    const void* src_f16,
    uint8_t* out_codes,
    void* out_meta_f16,
    int32_t num_vecs,
    int32_t head_dim,
    es_stream_t stream);

es_status_t es_sealkv_cptc10_decode_attn_f16(
    const void* q_f16,
    const void* sink_k_f16,
    const void* sink_v_f16,
    const uint8_t* sealed_k_codes,
    const void* sealed_k_meta_f16,
    const uint8_t* sealed_v_codes,
    const void* sealed_v_meta_f16,
    const void* ring_k_f16,
    const void* ring_v_f16,
    void* out_f16,
    int32_t seq_len,
    int32_t sink_len,
    int32_t sealed_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

/* Photon LSE hierarchical attention, QSA subblock8 max-score, guarded LoopCD */
es_status_t es_photon_lse_compress_f16(
    const void* k_fine,
    const void* v_fine,
    const void* q_probe,
    void* k_coarse,
    void* v_coarse,
    float* log_m_eff_out,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_photon_lse_hier_attn_f16(
    const void* q,
    const void* k_fine,
    const void* v_fine,
    const void* k_coarse,
    const void* v_coarse,
    const float* coarse_log_m_eff,
    void* out,
    float* lse_out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_photon_inclusion_exclusion_sub_f16(
    const void* q,
    void* o_total_io,
    float* lse_total_io,
    const void* k_coarse_sub,
    const void* v_coarse_sub,
    const float* log_m_eff_sub,
    const void* k_fine_add,
    const void* v_fine_add,
    int32_t rows,
    int32_t num_promoted,
    int32_t num_fine_add,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

es_status_t es_qsa_subblock8_pool_f16(
    const void* k_in_f16,
    void* k_rope_out_f16,
    void* k_sub_f16_out,
    void* k_sub_fp8_out,
    const int32_t* pos_dev,
    int32_t pos_is_per_token,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_base_theta,
    es_stream_t stream);

es_status_t es_qsa_subblock8_max_score_topk_f16(
    const void* q_f16,
    const void* k_sub_in,
    const int32_t* d_num_pages,
    float* page_scores_out,
    int32_t* topk_pages_out,
    int32_t* selected_k_out,
    int32_t bsz,
    int32_t max_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_is_fp8,
    float sm_scale,
    float mass_thresh,
    int32_t min_k,
    int32_t max_k,
    int32_t sink_pages,
    int32_t recent_pages,
    es_stream_t stream);

/* Dual-bound KD-tree top-k prune over FP32 keys/queries.
 * Contract: node_radii must be computed on the host in FP64 by widening
 * operands before subtraction (f64(key[d]) - f64(centroid[d])) so the
 * dual-bound ball radius remains conservative and sound. */
es_status_t es_kv_kdtree_dual_bound_prune_f32(
    const float* node_centroids,
    const double* node_radii,
    const float* node_aabb_min,
    const float* node_aabb_max,
    const int32_t* node_left,
    const int32_t* node_right,
    const int32_t* node_leaf_offset,
    const int32_t* node_leaf_count,
    const int32_t* leaf_row_ids,
    const float* keys,
    const float* queries,
    int32_t* out_topk_ids,
    float* out_topk_scores,
    int32_t* out_decoded_rows,
    int32_t* out_pruned_nodes,
    int32_t num_queries,
    int32_t num_keys,
    int32_t num_nodes,
    int32_t dim,
    int32_t top_k,
    es_stream_t stream);

es_status_t es_kv_affine8_lut32_score_f32(
    const uint8_t* codes,
    const float* scales,
    const float* precomputed_m,
    const float* queries,
    float* out_scores,
    int32_t num_queries,
    int32_t num_keys,
    int32_t dim,
    es_stream_t stream);

/* AQUA-KV (arXiv:2501.19392v4): cross-layer linear predictor + 2-bit residual codec */
es_status_t es_aqua_kv_predict_f16(
    const void* x_a_f16,
    const void* x_b_f16,
    const void* weight_f16,
    const void* bias_f16,
    void* out_f16,
    int32_t num_tokens,
    int32_t d_in_a,
    int32_t d_in_b,
    int32_t d_out,
    es_stream_t stream);

es_status_t es_aqua_kv_quant_residual_2bit(
    const void* y_f16,
    const void* y_pred_f16,
    uint8_t* out_codes,
    float* out_scales,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    int32_t use_lloyd_max,
    es_stream_t stream);

es_status_t es_aqua_kv_dequant_reconstruct_f16(
    const uint8_t* codes,
    const float* scales,
    const void* y_pred_f16,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    int32_t use_lloyd_max,
    es_stream_t stream);

es_status_t es_aqua_kv_anchor_4bit_quant_f16(
    const void* y_f16,
    uint8_t* out_codes,
    float* out_scales,
    float* out_mins,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    es_stream_t stream);

es_status_t es_aqua_kv_anchor_4bit_dequant_f16(
    const uint8_t* codes,
    const float* scales,
    const float* mins,
    void* out_y_f16,
    int32_t num_tokens,
    int32_t dim,
    int32_t group_size,
    es_stream_t stream);

es_status_t es_aqua_kv_fused_predict_dequant_f16(
    const void* x_prev_f16,
    const void* weight_f16,
    const void* bias_f16,
    const uint8_t* codes,
    const float* scales,
    const float* mins,
    void* out_rec_f16,
    int32_t num_tokens,
    int32_t d_in,
    int32_t d_out,
    int32_t group_size,
    int32_t mode,
    es_stream_t stream);

es_status_t es_sgf_rerope_slots_f16(
    void* k_f16,
    const float* d_delta_pos,
    int32_t n_slots,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rot_dim,
    float rope_theta,
    float yarn_factor,
    es_stream_t stream);

es_status_t es_qsa_repool_nvfp4_f16(
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const int32_t* d_block_table,
    void* k_pooled_minmax,
    int32_t slot,
    int32_t seq_len,
    int32_t max_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream);

/* Hot-slot 4-way cache step: probe, protect-decode/bypass/writeback admit, checked promote, DMA flush. */
es_status_t es_kv_hot_cache_step_u32(
    uint32_t* hot_tags,
    uint32_t* dirty_bm,
    uint32_t* promote_bm,
    int32_t* promote_count,
    int32_t* promote_slots,
    uint32_t* promote_blocks,
    const uint32_t* src_rows_u4,
    uint32_t* dst_host_rows_u4,
    int32_t* out_slots,
    int32_t* out_promoted,
    const uint32_t* req_blocks,
    int32_t n_reqs,
    int32_t num_sets,
    int32_t pin_blocks,
    int32_t dirty_bm_words,
    int32_t promote_bm_words,
    int32_t max_q,
    uint32_t vec4_per_row,
    uint32_t admit_mode,
    es_stream_t stream);

/* Pack (and optionally decode) 128-dim KV rows into 72 B Nvfp4Key128 or 76 B Nvfp4ScaledRow128. */
es_status_t es_kv_nvfp4_pack_row128(
    const float* src_f32,
    void* dst_packed,
    float* dst_decoded_f32,
    int32_t n_rows,
    int32_t scaled_mode,
    es_stream_t stream);

/* SPEC_QT=8 quad-partitioned Split-K attention (head_dim=128) with V_PAD=18 staging and V-skip. */
es_status_t es_kv_spec_splitk_attn_128(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    float* out_f32,
    int32_t* out_v_skipped,
    int32_t n_blocks,
    int32_t block_tokens,
    int32_t k_splits,
    float sm_scale,
    int32_t enable_v_skip,
    es_stream_t stream);

/* Single-dispatch 6-tier flash_decode: 0 barriers in token loop, 1 final merge barrier. */
es_status_t es_kv_flash_decode_6tier_f32(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    float* out_f32,
    int32_t seq_len,
    int32_t head_dim,
    int32_t num_tiers,
    float sm_scale,
    es_stream_t stream);

/* GPU coherence wavefront cosine-similarity mask kernel (coh_tau default 0.65, A1-#67). */
es_status_t es_kv_wavefront_mask_f32(
    const float* seed_key_f32,
    const float* block_keys_f32,
    uint8_t* out_mask,
    int32_t num_blocks,
    int32_t key_dim,
    float coh_tau,
    es_stream_t stream);

/* === Folded from es_kv_synth.h === */
/* ============================================================================
 * Engine-Synthesis KV Compaction, SWAR Trellis Codec, Dual-Axis Variance-
 * Balanced KV, Fixed-Max Scale-Shift Softmax, and Nibble-Paired V^T Kernels.
 *
 * All entry points are stateless and stream-safe: callers supply explicit
 * stream-keyed scratch buffers and an es_stream_t (ABI-identical to
 * cudaStream_t). Zero static per-device globals or thread_local scratch.
 * ============================================================================ */

/* Returns required device scratch size (bytes, 256B-aligned regions) for
 * es_kv_compact_prerope_f32. Returns 0 if arguments are invalid. */
size_t es_kv_compact_prerope_scratch_bytes(
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim);

/* Zero-copy GPU Pre-RoPE Semantic KV Compaction (arXiv:2606.03458):
 *   1. Inverse NeoX half-split RoPE on k_in -> k_pre, L2-normalized k_unit,
 *      and 4-bit orthogonal Walsh sign-hash over v_in.
 *   2. Tiled upper-triangular (mirrored symmetric) Gram similarity matrix.
 *   3. Single-CTA persistent O(N) exact bilinear Gram merge with zero-atomic
 *      1024-bit warp-ballot dirty bitmask + __ffs, sharpness preservation on
 *      asymmetric-mass merges, and bounded log-mass attention bias
 *      min(bias_alpha * ln(M), bias_max).
 *   4. Forward NeoX half-split RoPE materialize into k_out/v_out/out_pos.
 *
 * Layouts:
 *   k_in, v_in     : [num_heads, seq_len, head_dim] FP32
 *   pos_in         : [seq_len] int32 (optional; NULL -> 0..seq_len-1)
 *   k_out, v_out   : [num_heads, target_len, head_dim] FP32
 *   attn_bias_out  : [num_heads, target_len] FP32
 *   out_pos        : [num_heads, target_len] int32
 *   scratch        : caller-owned stream-keyed device buffer (>= scratch_bytes)
 * Constraints:
 *   1 <= seq_len <= 1024, 1 <= target_len <= seq_len,
 *   head_dim even in [16, 256], rope_theta > 0. */
es_status_t es_kv_compact_prerope_f32(
    const float* k_in,
    const float* v_in,
    const int32_t* pos_in,
    float* k_out,
    float* v_out,
    float* attn_bias_out,
    int32_t* out_pos,
    void* scratch,
    size_t scratch_bytes,
    int32_t num_heads,
    int32_t seq_len,
    int32_t target_len,
    int32_t head_dim,
    float rope_theta,
    float bias_alpha,
    float bias_max,
    float sharpen_gamma,
    es_stream_t stream);

/* Composed-RoPE Window Shift:
 * Applies in-place relative NeoX half-split RoPE rotation by delta_pos to
 * k_inout [num_heads, seq_len, head_dim] without inverse-RoPE round-trip. */
es_status_t es_kv_shift_rope_f32(
    float* k_inout,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    int32_t delta_pos,
    float rope_theta,
    es_stream_t stream);

/* Register-only __byte_perm SWAR Tail-Biting 16-State Trellis KV Encoder:
 * Encodes x_in [num_rows, dim] FP32 into 2-bit-per-element tail-biting trellis
 * symbols packed 4 per byte into codes_out [num_rows, dim / 4] and per-row
 * scales_out [num_rows]. Requires dim >= 4 and (dim % 4) == 0. */
es_status_t es_kv_trellis_encode_i8(
    const float* x_in,
    int8_t* codes_out,
    float* scales_out,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream);

/* Register-only __byte_perm SWAR Tail-Biting 16-State Trellis KV Decoder:
 * Decodes codes_in [num_rows, dim / 4] + scales_in [num_rows] into FP32
 * x_out [num_rows, dim] using pre-biased +64 dual-table uint32 immediates,
 * 4 values/instruction via __byte_perm, and zero-carry 32-bit add. */
es_status_t es_kv_trellis_decode_f32(
    const int8_t* codes_in,
    const float* scales_in,
    float* x_out,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream);

/* Returns required device scratch size (bytes) for es_kv_varbal_quant_k4v2. */
size_t es_kv_varbal_quant_scratch_bytes(
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim);

/* Calibration-free Dual-Axis Variance-Balanced KV Quantizer (arXiv:2612.20134):
 *   1. Normalized Sylvester Hadamard transform along head_dim on K.
 *   2. 8-iteration log-domain Sinkhorn balancing across (seq_len, head_dim).
 *   3. Absorbed-scale asymmetric RTN: K -> 4-bit [num_heads, seq_len, head_dim/2]
 *      with absorbed row scale in k_scale_out/k_zp_out and inverse col scale in
 *      col_scale_out [num_heads, head_dim]; V -> 2-bit [num_heads, seq_len, head_dim/4]
 *      with v_scale_out/v_zp_out [num_heads, seq_len].
 * Constraints: head_dim in {32, 64, 128}, seq_len >= 1. */
es_status_t es_kv_varbal_quant_k4v2(
    const float* k_in,
    const float* v_in,
    uint8_t* k4_out,
    float* k_scale_out,
    float* k_zp_out,
    uint8_t* v2_out,
    float* v_scale_out,
    float* v_zp_out,
    float* col_scale_out,
    void* scratch,
    size_t scratch_bytes,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    es_stream_t stream);

/* VQ_INDIRECT Per-Query Variance-Balanced Decode Attention with Fixed-Max +
 * Deferred Power-of-Two 2^r Scale-Shift Softmax:
 *   - Resolves each query q via req_row = req_row_ptr[q], len = seq_len_ptr[q].
 *   - Applies Sylvester Hadamard + col_scale[req_row, h, :] to q_in[q, h, :].
 *   - Computes global max via __reduce_max_sync on __float_as_int(fmaxf(x,0)),
 *     anchors integer log2 ceiling r_max for zero per-tile O rescaling, and
 *     uses FTZ-safe two-half pow2i scaling.
 * Layouts:
 *   q_in         : [num_queries, num_heads, head_dim] FP32
 *   k4_pool      : [num_reqs, num_heads, max_seq_len, head_dim / 2] uint8
 *   k_scale_pool : [num_reqs, num_heads, max_seq_len] FP32
 *   k_zp_pool    : [num_reqs, num_heads, max_seq_len] FP32
 *   v2_pool      : [num_reqs, num_heads, max_seq_len, head_dim / 4] uint8
 *   v_scale_pool : [num_reqs, num_heads, max_seq_len] FP32
 *   v_zp_pool    : [num_reqs, num_heads, max_seq_len] FP32
 *   col_scale_pool: [num_reqs, num_heads, head_dim] FP32
 *   req_row_ptr  : [num_queries] int32 (index in [0, num_reqs))
 *   seq_len_ptr  : [num_queries] int32 (length in [1, max_seq_len])
 *   out          : [num_queries, num_heads, head_dim] FP32 */
es_status_t es_kv_varbal_decode_indirect_f32(
    const float* q_in,
    const uint8_t* k4_pool,
    const float* k_scale_pool,
    const float* k_zp_pool,
    const uint8_t* v2_pool,
    const float* v_scale_pool,
    const float* v_zp_pool,
    const float* col_scale_pool,
    const int32_t* req_row_ptr,
    const int32_t* seq_len_ptr,
    float* out,
    int32_t num_queries,
    int32_t num_reqs,
    int32_t num_heads,
    int32_t max_seq_len,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream);

/* Race-free Even/Odd Nibble-Paired V^T Writer:
 * Quantizes v_in [num_heads, num_tokens, head_dim] (with per-token scale/zp
 * [num_heads, num_tokens]) into 4-bit transposed nibble-paired layout
 * vt_out [num_heads, head_dim, max_seq_len / 2] starting at start_pos.
 * Each byte k = pair_idx is owned by exactly one thread (even=low nibble,
 * odd=high nibble), eliminating RMW races without atomics. */
es_status_t es_kv_write_vt_nibble_paired(
    const float* v_in,
    const float* v_scale,
    const float* v_zp,
    uint8_t* vt_out,
    int32_t num_heads,
    int32_t head_dim,
    int32_t max_seq_len,
    int32_t start_pos,
    int32_t num_tokens,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_KV_CACHE_H */
