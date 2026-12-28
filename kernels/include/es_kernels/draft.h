#ifndef ES_KERNELS_DRAFT_H
#define ES_KERNELS_DRAFT_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* DFlash-2 Speculative Draft Kernels */

/* Speculative block drafter kernels (BF16 tap, dynamic conv, sliding KV ring, chain/tree select). */
int es_dflash2_tap_hc_mean_bf16(
    const float* streams_f32,
    const void* hidden_f16,
    void* tap_out,
    int bsz,
    int rows,
    int num_streams,
    int hidden_dim,
    int tap_slot,
    int num_taps,
    es_stream_t stream);

int es_dflash2_dynamic_conv_bf16(
    const void* x_in,
    const void* base_kernel,
    const void* dyn_proj_out,
    void* x_out,
    int bsz,
    int block_size,
    int hidden_dim,
    int group_size,
    int kernel_size,
    int side,
    es_stream_t stream);

int es_dflash2_kv_ring_append_bf16(
    const void* k_new,
    const void* v_new,
    void* k_ring,
    void* v_ring,
    const void* k_norm_w,
    const int32_t* slot_ids,
    const int32_t* ring_pos,
    int bsz,
    int n_new,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    es_stream_t stream);

int es_dflash2_kv_ring_append_multi_bf16(
    const void* const* k_news,
    const void* const* v_news,
    void* const* k_rings,
    void* const* v_rings,
    const void* const* k_norm_ws,
    int n_layers,
    const int32_t* slot_ids,
    const int32_t* ring_pos,
    int bsz,
    int n_new,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    es_stream_t stream);

int es_dflash2_bidir_sliding_attn_bf16(
    const void* q_in,
    const void* k_block,
    const void* v_block,
    const void* k_ring,
    const void* v_ring,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* slot_ids,
    const int32_t* ctx_lens,
    const int32_t* base_pos,
    void* attn_out,
    int bsz,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    es_stream_t stream);

/* Preallocate split-K scratch for DFlash2 sliding attention before any CUDA graph capture. */
int es_dflash2_prealloc_splitk_scratch(
    int max_bsz,
    int block_size,
    int num_q_heads,
    int head_dim,
    int ring_cap,
    es_stream_t stream);

int es_dflash2_select_chain_bf16(
    const float* logits_f32,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    es_stream_t stream);

int es_dflash2_select_tree_bf16(
    const float* logits_f32,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    int32_t root_token,
    int32_t* out_tokens,
    int32_t* out_parents,
    float* out_scores,
    int* out_count,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor,
    es_stream_t stream);

/* Embed draft block [root, mask, ..., mask] from FP16 table to BF16. */
es_status_t es_dflash2_embed_block_bf16(
    const int32_t* d_root_tokens,
    int32_t mask_token_id,
    const void* target_embed_f16,
    void* x_out_bf16,
    int32_t bsz,
    int32_t block_size,
    int32_t hidden_dim,
    int32_t vocab_size,
    es_stream_t stream);

/* BF16 SwiGLU activation: out = silu(gate) * up in FP32. */
es_status_t es_dflash2_swiglu_bf16(
    const void* gate_bf16,
    const void* up_bf16,
    void* out_bf16,
    int32_t rows,
    int32_t inter_dim,
    es_stream_t stream);

/* BF16 in-place residual add: dst += addend in FP32. */
es_status_t es_dflash2_residual_add_bf16(
    void* dst_bf16,
    const void* addend_bf16,
    int32_t elems,
    es_stream_t stream);

/* BF16 to FP16 elementwise cast. */
es_status_t es_dflash2_cast_bf16_to_f16(
    const void* src_bf16,
    void* dst_f16,
    int32_t elems,
    es_stream_t stream);

/* CUDA-graph-safe FP16 presence penalty over unique history token IDs prior to DFlash2 selection. */
int es_dflash2_apply_presence_penalty_f16(
    void* logits_f16,
    const int32_t* d_unique_ids,
    const int32_t* d_count,
    const float* d_penalty,
    int32_t rows,
    int32_t eff_vocab,
    int32_t short_vocab,
    es_stream_t stream);

/* 2-stage GPU-wide parallel Top-K + exact tail-LSE chain selector directly on FP16 logits. */
int es_dflash2_select_chain_f16(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

/* 2-stage FP16 chain selector over a short draft vocab with exact vocab-ID remap for codebooks. */
int es_dflash2_select_chain_f16_mapped(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    const int32_t* vocab_map,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

/* 2-stage FP16 tree selector over a short/full draft vocab with vocab-ID remap and deep-spine guarantee. */
int es_dflash2_select_tree_f16_mapped(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    int32_t root_token,
    const int32_t* vocab_map,
    int32_t* out_tokens,
    int32_t* out_parents,
    float* out_scores,
    int* out_count,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream);

/* Multi-row 32K INT8 draft LM head GEMM/GEMV producing FP16 logits [rows, draft_vocab_n]. */
es_status_t es_dflash2_draft_lm_head_32k_f16(
    const void* x_f16,
    const int8_t* draft_w_i8,
    const void* draft_scales_f16,
    void* out_logits_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t draft_vocab_n,
    es_stream_t stream);

int es_dflash2_dynamic_conv_res_rmsnorm_bf16(
    const void* x_in, const void* base_kernel, const void* dyn_proj_out,
    void* residual_io, const void* norm_w, void* norm_out,
    int bsz, int block_size, int hidden_dim, int group_size, int kernel_size, int side,
    float rms_eps, es_stream_t stream);

/* Closed-form bounded-mixture logit bias on post-temperature logits z = z_raw / T.
 * Validates 0 < alpha < 1, vocab > 0, 0 <= cand_id < vocab, num_stop_tokens >= 0.
 * Fail-closed no-op (leaves d_logits bit-identical, sets d_out_skipped[0] = 1) when
 * cand_id is masked (bit == 0), appears in d_stop_tokens, or z[cand_id] is non-finite.
 * Optional d_out_stats[5]: [0]=entropy_h, [1]=top1_logit, [2]=top2_logit, [3]=p_stop, [4]=delta_z. */
es_status_t es_draft_bounded_mixture_bias_f32(
    float* d_logits,
    const uint32_t* d_token_bitmask,
    const int32_t* d_stop_tokens,
    int32_t num_stop_tokens,
    int32_t vocab,
    int32_t cand_id,
    float alpha,
    int32_t* d_out_skipped,
    float* d_out_stats,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_DRAFT_H */
