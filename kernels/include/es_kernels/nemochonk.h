#ifndef ES_KERNELS_NEMOCHONK_H
#define ES_KERNELS_NEMOCHONK_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* NemoChonk architecture kernels (kernels/cuda/nemochonk/nc_ops.cu). */
es_status_t es_nc_wide_res_init_f16(
    const void* embed_f16, void* state_f16,
    int32_t rows, int32_t num_residuals, int32_t hidden_dim,
    es_stream_t stream);

es_status_t es_nc_wide_res_read_rmsnorm_f16(
    const void* state_f16, const float* read_logit_f32, const void* norm_weight_f16,
    void* out_f16, int32_t rows, int32_t num_residuals, int32_t hidden_dim,
    float eps, es_stream_t stream);

es_status_t es_nc_wide_res_write_f16(
    void* state_f16, const void* u_f16,
    const float* write_logit_f32, const float* retention_logit_f32, float max_forget,
    int32_t rows, int32_t num_residuals, int32_t hidden_dim,
    es_stream_t stream);

es_status_t es_nc_wide_res_write_read_rmsnorm_f16(
    void* state_f16, const void* u_f16,
    const float* write_logit_f32, const float* retention_logit_f32, float max_forget,
    const float* next_read_logit_f32, const void* next_norm_weight_f16, void* norm_out_f16,
    int32_t rows, int32_t num_residuals, int32_t hidden_dim, float eps,
    es_stream_t stream);

es_status_t es_nc_clamped_squared_relu_f16(
    const void* x_f16, void* out_f16, int64_t numel, float scale,
    es_stream_t stream);

es_status_t es_nc_router_norm_sigmoid_topk_f32(
    const void* x_f16, const void* gate_f16, const float* router_biases_f32,
    int32_t* out_ids, float* out_weights,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    float routed_scale, es_stream_t stream);

es_status_t es_nc_layernorm_bias_f16(
    const void* x_f16, const void* weight_f16, const void* bias_f16, void* out_f16,
    int32_t rows, int32_t hidden_dim, float eps, es_stream_t stream);

es_status_t es_nc_embed_lookup_int8_w32_f16(
    const int32_t* token_ids, const int8_t* weight_i8, const void* scales_f16, void* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t vocab_size, es_stream_t stream);

es_status_t es_nc_gemv_int8_w32_f16(
    const void* x_f16, const int8_t* weight_i8, const void* scales_f16, void* y_f16,
    int32_t rows, int32_t k_dim, int32_t n_dim, es_stream_t stream);

/* NemoChonk Gated Delta Product (GDP) and DSA kernels (nc_gdp.cu, nc_gdp_wy.cu, nc_dsa_indexer.cu, nc_dsa_attn.cu). */
es_status_t es_nc_gdp_step_f16(
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* w_beta,
    const void* w_decay,
    const void* wo_gate,
    const void* conv_w_q,
    const void* conv_w_k,
    const void* conv_w_v,
    const float* a_log,
    const float* dt_bias,
    const void* o_norm,
    void* conv_state_q,
    void* conv_state_k,
    void* conv_state_v,
    float* ssm_state,
    void* out,
    int32_t batch_size,
    int32_t seq_len,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream);

es_status_t es_nc_dsa_indexer_topk_f16(
    const void* q_idx,
    const void* k_idx,
    const void* w_idx,
    int32_t* out_topk_indices,
    int32_t num_queries,
    int32_t kv_len,
    int32_t q_pos_offset,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk,
    es_stream_t stream);

es_status_t es_nc_dsa_sparse_attn_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    const int32_t* idx_topk,
    void* out_f16,
    int32_t rows,
    int32_t kv_len,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t topk,
    float sm_scale,
    int32_t q_pos_offset,
    es_stream_t stream);

es_status_t es_nc_gdp_step_batched_f16(
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* w_beta,
    const void* w_decay,
    const void* wo_gate,
    const void* conv_w_q,
    const void* conv_w_k,
    const void* conv_w_v,
    const float* a_log,
    const float* dt_bias,
    const void* o_norm,
    void* const* conv_state_q_ptrs,
    void* const* conv_state_k_ptrs,
    void* const* conv_state_v_ptrs,
    void* const* ssm_state_ptrs,
    void* out,
    const int32_t* d_slot_ids,
    int32_t batch_size,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream);

es_status_t es_nc_gdp_step_verify_dpos_f16(
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* w_beta,
    const void* w_decay,
    const void* wo_gate,
    const void* conv_w_q,
    const void* conv_w_k,
    const void* conv_w_v,
    const float* a_log,
    const float* dt_bias,
    const void* o_norm,
    void* const* conv_state_q_ptrs,
    void* const* conv_state_k_ptrs,
    void* const* conv_state_v_ptrs,
    void* const* ssm_state_ptrs,
    void* const* verify_conv_q_ptrs,
    void* const* verify_conv_k_ptrs,
    void* const* verify_conv_v_ptrs,
    void* const* verify_ssm_ptrs,
    void* out,
    const int32_t* d_slot_ids,
    int32_t stride,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream);

es_status_t es_nc_dsa_kv_append_batched_dpos_f16(
    const void* k_in,
    const void* v_in,
    const void* idx_k_in,
    void* const* k_cache_ptrs,
    void* const* v_cache_ptrs,
    void* const* idx_k_cache_ptrs,
    const int32_t* d_slot_ids,
    const int32_t* d_positions,
    int32_t batch_size,
    int32_t kv_dim,
    int32_t idx_dim,
    int32_t kv_cap,
    es_stream_t stream);

es_status_t es_nc_dsa_indexer_topk_batched_dpos_f16(
    const void* q_idx,
    void* const* k_idx_cache_ptrs,
    const void* weights,
    int32_t* out_topk,
    const int32_t* d_slot_ids,
    const int32_t* d_positions,
    int32_t batch_size,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk,
    es_stream_t stream);

es_status_t es_nc_dsa_sparse_attn_batched_dpos_f16(
    const void* q_f16,
    void* const* k_cache_ptrs,
    void* const* v_cache_ptrs,
    const int32_t* idx_topk,
    void* out_f16,
    const int32_t* d_slot_ids,
    const int32_t* d_positions,
    int32_t batch_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t topk,
    float sm_scale,
    es_stream_t stream);

es_status_t es_nc_moe_mul24_w1_act_f16(
    const void* latent_in_f16,
    const int32_t* moe_ids,
    void* const* w1_trellis_ptrs,
    void* const* w1_suh_ptrs,
    void* const* w1_svh_ptrs,
    void* out_act_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale,
    es_stream_t stream);

es_status_t es_nc_moe_mul24_w2_accum_f16(
    const void* act_in_f16,
    const int32_t* moe_ids,
    const float* moe_weights,
    void* const* w2_trellis_ptrs,
    void* const* w2_suh_ptrs,
    void* const* w2_svh_ptrs,
    void* out_sum_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t moe_inter,
    int32_t latent_dim,
    es_stream_t stream);

es_status_t es_nc_gemv_exl3_mul24_decode_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bpw,
    es_stream_t stream);

/* NemoChonk native Blackwell MXFP4 MoE kernels (kernels/cuda/nemochonk/nc_moe_mxfp4.cu). */
es_status_t es_nc_moe_mxfp4_w1_act_f16(
    const void* latent_in_f16,
    const int32_t* moe_ids,
    void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs,
    void* out_act_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale,
    es_stream_t stream);

es_status_t es_nc_moe_mxfp4_w2_accum_f16(
    const void* act_in_f16,
    const int32_t* moe_ids,
    const float* moe_weights,
    void* const* w2_w_ptrs,
    void* const* w2_sc_ptrs,
    void* out_sum_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t moe_inter,
    int32_t latent_dim,
    es_stream_t stream);

es_status_t es_nc_moe_mxfp4_prewarm_scratch(
    int32_t max_rows,
    int32_t latent_dim,
    es_stream_t stream);

/* NemoChonk DSA capture-safe scratch prewarm helpers. */
es_status_t es_nc_dsa_indexer_prewarm_scratch(
    int32_t max_batch_size,
    es_stream_t stream);

es_status_t es_nc_dsa_attn_prewarm_scratch(
    int32_t max_batch_size,
    int32_t max_q_heads,
    int32_t max_head_dim,
    es_stream_t stream);

/* NemoChonk multi-row cb=5 4b/6b EXL3 GEMV, fused projections & persistent 6b lm_head. */
#ifndef ES_NC_GEMV_PROJ_T_DEFINED
#define ES_NC_GEMV_PROJ_T_DEFINED
typedef struct {
    const void* trellis;
    const void* suh_f16;
    const void* svh_f16;
    void*       y_f16;
    int32_t     n_dim;
    int32_t     bpw;
} es_nc_gemv_proj_t;
#endif

es_status_t es_nc_gemv_4b6b_prewarm_scratch(
    int32_t max_rows,
    int32_t max_sum_n,
    int32_t max_splitk,
    es_stream_t stream);

es_status_t es_nc_gemv_4b6b_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bpw,
    int32_t pool_id,
    es_stream_t stream);

es_status_t es_nc_gemv_4b6b_fused_f16(
    const void* x_f16,
    const es_nc_gemv_proj_t* projs,
    int32_t num_projs,
    int32_t rows,
    int32_t k_dim,
    int32_t pool_id,
    es_stream_t stream);

es_status_t es_nc_gemv_6b_lmhead_persistent_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t grid_ctas,
    es_stream_t stream);

/* NemoChonk FP8 DSA KV cache, MQA sparse attention, prefill GEMM, and paired dense GEMV. */
es_status_t es_nc_dsa_attn_mqa_prewarm_scratch(
    int32_t max_batch_size, int32_t max_q_heads, int32_t max_head_dim, es_stream_t stream);

es_status_t es_nc_dsa_sparse_attn_fp8(
    const void* q_f16, const void* k_fp8, const float* k_scale,
    const void* v_fp8, const float* v_scale, const int32_t* idx_topk, void* out_f16,
    int32_t rows, int32_t kv_len, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t topk, float sm_scale, int32_t q_pos_offset, es_stream_t stream);

es_status_t es_nc_dsa_sparse_attn_batched_dpos_fp8(
    const void* q_f16, void* const* k_fp8_ptrs, float* const* k_scale_ptrs,
    void* const* v_fp8_ptrs, float* const* v_scale_ptrs,
    const int32_t* idx_topk, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t topk, float sm_scale, es_stream_t stream);

es_status_t es_nc_dsa_kv_quant_append_fp8(
    const void* k_f16, const void* v_f16, const void* idx_k_f16,
    void* k_fp8, float* k_scale, void* v_fp8, float* v_scale,
    void* idx_k_fp8, float* idx_k_scale,
    int32_t rows, int32_t dst_pos, int32_t kv_heads, int32_t head_dim,
    int32_t idx_dim, int32_t kv_cap, es_stream_t stream);

es_status_t es_nc_dsa_kv_append_batched_dpos_fp8(
    const void* k_f16, const void* v_f16, const void* idx_k_f16,
    void* const* k_fp8_ptrs, float* const* k_scale_ptrs,
    void* const* v_fp8_ptrs, float* const* v_scale_ptrs,
    void* const* idx_k_fp8_ptrs, float* const* idx_k_scale_ptrs,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t kv_heads, int32_t head_dim,
    int32_t idx_dim, int32_t kv_cap, es_stream_t stream);

es_status_t es_nc_dsa_indexer_fp8_prewarm_scratch(
    int32_t max_batch_size, es_stream_t stream);

es_status_t es_nc_dsa_indexer_topk_fp8(
    const void* q_idx_f16, const void* k_idx_fp8, const float* k_idx_scale,
    const void* w_idx_f16, int32_t* out_topk,
    int32_t num_queries, int32_t kv_len, int32_t q_pos_offset,
    int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream);

es_status_t es_nc_dsa_indexer_topk_batched_dpos_fp8(
    const void* q_idx_f16, void* const* k_idx_fp8_ptrs, float* const* k_idx_scale_ptrs,
    const void* w_idx_f16, int32_t* out_topk,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream);

es_status_t es_nc_gemm_4b6b_prefill_f16(
    const void* x_f16, const void* trellis, const void* suh_f16, const void* svh_f16,
    void* work_x_f16, void* y_f16, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bpw, es_stream_t stream);

es_status_t es_nc_gemv_dense_pair_f16(
    const void* x_f16,
    const void* w_a_f16, void* y_a_f16, int32_t n_a,
    const void* w_b_f16, void* y_b_f16, int32_t n_b,
    int32_t rows, int32_t k_dim, es_stream_t stream);

/* Fused shortcut-MoE wide-res write + shortcut RMSNorm + optional next-layer RMSNorm (nc_ops_wide_res.cu).
 * shortcut_norm_weight_f16 == NULL emits unnormalized shortcut sum.
 * If any of next_read_logit_f32 / next_norm_weight_f16 / norm_out_f16 is NULL, next-layer read is skipped. */
es_status_t es_nc_wide_res_write_read_shortcut_rmsnorm_f16(
    void* state_f16,
    const void* u_f16,
    const float* write_logit_f32,
    const float* retention_logit_f32,
    float max_forget,
    const float* shortcut_read_logit_f32,
    const void* shortcut_norm_weight_f16,
    void* shortcut_out_f16,
    const float* next_read_logit_f32,
    const void* next_norm_weight_f16,
    void* norm_out_f16,
    int32_t rows,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps,
    es_stream_t stream);

/* Graph-safe batched GDP state commit/zero/copy kernels (kernels/cuda/nemochonk/nc_gdp_state.cu).
 * Indexing contract (device table-of-tables matching d_gdp_*_ptrs / d_verify_gdp_*_ptrs):
 *   - dst_*_ptrs and src_*_ptrs are device arrays of n_gdp void* pointers;
 *     entry [gidx] points to a device void* table indexed by [sid].
 *   - verify_*_ptrs are device arrays of n_gdp void* pointers;
 *     entry [gidx] points to a device void* table indexed by [sid * 8 + t_idx] (0 <= t_idx < 8).
 *   - Byte sizes are explicit (for NemoChonk CONV_S = 3:
 *     q = hv*dk*3*2, k = hv*n_hh*dk*3*2, v = hv*n_hh*dv*3*2, ssm = hv*dk*dv*4). */
es_status_t es_nc_gdp_commit_verify_slot(
    int32_t n_gdp,
    int32_t sid,
    int32_t t_idx,
    uint64_t conv_q_bytes,
    uint64_t conv_k_bytes,
    uint64_t conv_v_bytes,
    uint64_t ssm_bytes,
    void* const* dst_conv_q_ptrs,
    void* const* dst_conv_k_ptrs,
    void* const* dst_conv_v_ptrs,
    void* const* dst_ssm_ptrs,
    void* const* verify_conv_q_ptrs,
    void* const* verify_conv_k_ptrs,
    void* const* verify_conv_v_ptrs,
    void* const* verify_ssm_ptrs,
    es_stream_t stream);

es_status_t es_nc_gdp_zero_slot(
    int32_t n_gdp,
    int32_t sid,
    uint64_t conv_q_bytes,
    uint64_t conv_k_bytes,
    uint64_t conv_v_bytes,
    uint64_t ssm_bytes,
    void* const* dst_conv_q_ptrs,
    void* const* dst_conv_k_ptrs,
    void* const* dst_conv_v_ptrs,
    void* const* dst_ssm_ptrs,
    es_stream_t stream);

es_status_t es_nc_gdp_copy_slot(
    int32_t n_gdp,
    int32_t sid,
    uint64_t conv_q_bytes,
    uint64_t conv_k_bytes,
    uint64_t conv_v_bytes,
    uint64_t ssm_bytes,
    void* const* dst_conv_q_ptrs,
    void* const* dst_conv_k_ptrs,
    void* const* dst_conv_v_ptrs,
    void* const* dst_ssm_ptrs,
    void* const* src_conv_q_ptrs,
    void* const* src_conv_k_ptrs,
    void* const* src_conv_v_ptrs,
    void* const* src_ssm_ptrs,
    es_stream_t stream);

/* NemoChonk MTP 32K EXL3-6b shortlist argmax & draft-only FP8-E4M3 rowwise helpers
 * (kernels/cuda/nemochonk/nc_mtp_shortlist.cu). */
es_status_t es_nc_mtp_shortlist_argmax_6b_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    const int32_t* shortlist_blocks,
    int32_t num_short_blocks,
    int32_t k_dim,
    int32_t n_dim,
    int32_t* out_token_id,
    float* scratch_vals,
    int32_t* scratch_ids,
    es_stream_t stream);

/* Dynamic INT8 sub-vocab MTP LM-head argmax (1 <= active_cap <= 8192, e.g. 3072).
 * Evaluates active_w_i8[slot, k_dim] * x_f16[k_dim] * active_scales_f32[slot] and
 * emits global vocab id active_token_ids[best_slot] (slots with id < 0 are skipped).
 * scratch_vals / scratch_ids must hold at least ceil(active_cap / 16) elements (max 512). */
es_status_t es_nc_mtp_subvocab_int8_argmax_f16(
    const void* x_f16,
    const int8_t* active_w_i8,
    const float* active_scales_f32,
    const int32_t* active_token_ids,
    int32_t active_cap,
    int32_t k_dim,
    int32_t* out_token_id,
    float* scratch_vals,
    int32_t* scratch_ids,
    es_stream_t stream);

es_status_t es_nc_quant_f16_to_fp8_e4m3_rowwise(
    const void* src_f16,
    void* dst_fp8,
    float* row_scales_f32,
    int32_t rows,
    int32_t cols,
    es_stream_t stream);

es_status_t es_nc_gemv_fp8_e4m3_rowwise_f16(
    const void* x_f16,
    const void* w_fp8,
    const float* row_scales_f32,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream);

/* NemoChonk GDP WY prewarm, batched verify-dpos, additive rank-3m Unwrite, and TreeWY verify. */
es_status_t es_nc_gdp_wy_prewarm_scratch(
    int32_t max_batch_size,
    int32_t max_seq_len,
    int32_t h_v,
    es_stream_t stream);

es_status_t es_nc_gdp_step_verify_dpos_batched_f16(
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* w_beta,
    const void* w_decay,
    const void* wo_gate,
    const void* conv_w_q,
    const void* conv_w_k,
    const void* conv_w_v,
    const float* a_log,
    const float* dt_bias,
    const void* o_norm,
    void* const* conv_state_q_ptrs,
    void* const* conv_state_k_ptrs,
    void* const* conv_state_v_ptrs,
    void* const* ssm_state_ptrs,
    void* const* verify_conv_q_ptrs,
    void* const* verify_conv_k_ptrs,
    void* const* verify_conv_v_ptrs,
    void* const* verify_ssm_ptrs,
    void* out,
    const int32_t* d_slot_ids,
    int32_t batch_size,
    int32_t slot_id_stride,
    int32_t stride,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream);

/* Exact additive rank-3m Unwrite rollback for 3-Householder GDP state S[B, H_v, D_v, D_k].
 * Chronological inputs over m rejected tokens (1 <= m <= 64):
 *   u_log:     [B, m, H_v, 3, D_v] FP32 applied deltas d_j = beta_j * (v_j - S^(j) k_j)
 *   k_log:     [B, m, H_v, 3, D_k] FP32 unit keys k_j
 *   gamma_log: [B, m, H_v]         FP32 per-token decay factors gamma_t in (0, 1]
 *   gamma_min: stability guard (<= 0 defaults to 2^-8). Heads with Gamma_m < gamma_min or
 *              non-finite factors set fallback_flags[b*H_v+h] = 1 and restore ckpt_ssm if non-NULL. */
es_status_t es_nc_gdp_unwrite_rank3m_f32(
    float* ssm_state,
    const float* u_log,
    const float* k_log,
    const float* gamma_log,
    const float* ckpt_ssm,
    int32_t* fallback_flags,
    int32_t batch_size,
    int32_t m_steps,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    float gamma_min,
    es_stream_t stream);

/* Ancestor-masked TreeWY speculative GDP verify (1 <= num_nodes <= 16, topological parent_idx).
 *   q_norm:          [B, N, H_v, D_k]    FP16 normalized queries (already scaled by 1/sqrt(D_k))
 *   k_norm:          [B, N, H_v, 3, D_k] FP16 unit keys
 *   v_in:            [B, N, H_v, 3, D_v] FP16 values
 *   beta_in:         [B, N, H_v, 3]      FP16 post-sigmoid beta in (0, 1)
 *   g_step_in:       [B, N, H_v]         FP32 per-node log-decay g <= 0
 *   ssm_in:          [B, H_v, D_v, D_k]  FP32 initial state
 *   parent_idx:      [N]                 int32 topological parent (-1 for root, 0 <= p < u)
 *   out_raw:         [B, N, H_v, D_v]    FP16 unnormalized readout O_u = S_u q_u
 *   out_node_states: optional [B, N, H_v, D_v, D_k] FP32 post-node state S_u (may be NULL). */
es_status_t es_nc_gdp_wy_tree_verify_f16(
    const void* q_norm,
    const void* k_norm,
    const void* v_in,
    const void* beta_in,
    const float* g_step_in,
    const float* ssm_in,
    const int32_t* parent_idx,
    void* out_raw,
    float* out_node_states,
    int32_t batch_size,
    int32_t num_nodes,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream);

/* Exact bit-plane pruned LM-head (rows in [1..16] with want_full_logits == 0).
 * Reads top-2 bit-planes first to prune provably non-winning rows via exact box bounds;
 * automatically falls back to full exact evaluation when rows > 16 or want_full_logits != 0. */
es_status_t es_nc_gemv_lmhead_pruned_f16(
    const void* x_f16,
    const uint32_t* w_planes,
    const void* row_scales_f16,
    float* out_logits,
    int32_t* out_topk_ids,
    float* out_topk_vals,
    int32_t* out_survivor_counts,
    int32_t rows,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t num_planes,
    int32_t top_k,
    float softcap,
    int32_t want_full_logits,
    es_stream_t stream);

/* Fused QKV+Gate multi-output decode GEMV for 4-bit/6-bit trellis projections sharing suh.
 * When work_x_rot_f16 == NULL executes a single fused launch with in-CTA FWHT-128. */
es_status_t es_nc_gemv_4b6b_qkvgate_f16(
    const void* x_f16,
    const void* shared_suh_f16,
    const void* trellis_q, const void* svh_q_f16, void* y_q_f16, int32_t n_q, int32_t bpw_q,
    const void* trellis_k, const void* svh_k_f16, void* y_k_f16, int32_t n_k, int32_t bpw_k,
    const void* trellis_v, const void* svh_v_f16, void* y_v_f16, int32_t n_v, int32_t bpw_v,
    const void* trellis_g, const void* svh_g_f16, void* y_g_f16, int32_t n_g, int32_t bpw_g,
    void* work_x_rot_f16,
    int32_t rows,
    int32_t k_dim,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_NEMOCHONK_H */
