#ifndef ES_KERNELS_MOE_H
#define ES_KERNELS_MOE_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mixture-of-Experts (MoE) Routing, Grouped GEMM, and LRU Cache Kernels */

/* MoE routing + dynamic top_k confidence pruning + grouped GEMV (graph-safe, shared-mem routed).
 * expert_weights: [num_experts, hidden_dim, hidden_dim] fp16. */
es_status_t es_moe_route_and_gemv(
    const void* hidden,
    const void* router_logits,
    const void* expert_weights,
    void* out,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    float conf_prune_thresh,
    es_stream_t stream);

/* Qwen4Exp MoE router FP32 dot product + top-k softmax + optional shared_expert_gate sigmoid. */
es_status_t es_moe_topk_f32(
    const void* hidden_f16,
    const void* gate_w_f16,
    int32_t* out_expert_ids,
    float* out_weights,
    float* out_shared_gate,
    const void* shared_gate_w_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    float conf_prune_thresh,
    es_stream_t stream);

/* Qwen4Exp grouped EXL3 Hadamard+trellis SwiGLU MoE experts -> weighted sum in out_f16.
 * scratch must hold at least rows * top_k * inter_dim * sizeof(uint16_t) bytes. */
/* Mixed per-expert / per-projection EXL3 MoE experts:
 * gate_up_bpw in 1..8 selects uniform gate+up bit-width; 0 reads per-expert d_gate_bpw/d_up_bpw.
 * down_bpw in 1..8 selects uniform down bit-width; 0 reads per-expert d_down_bpw. */
es_status_t es_moe_experts_exl3_mixed(
    const void* hidden_f16,
    const int32_t* d_expert_ids,
    const float* d_weights,
    const void* const* d_gate_trellis,
    const void* const* d_gate_suh,
    const void* const* d_gate_svh,
    const void* const* d_up_trellis,
    const void* const* d_up_suh,
    const void* const* d_up_svh,
    const void* const* d_down_trellis,
    const void* const* d_down_suh,
    const void* const* d_down_svh,
    void* scratch,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    int32_t gate_up_bpw,
    int32_t down_bpw,
    const uint8_t* d_gate_bpw,
    const uint8_t* d_up_bpw,
    const uint8_t* d_down_bpw,
    int32_t cb,
    es_stream_t stream);

/* Commit a specific checkpointed verify step from GDN verify ring -> base (FP32 SSM state). */
/* Commit a specific checkpointed verify step from GDN verify ring -> base (FP16 SSM state). */
/* Pre-allocate MoE grouping and FP32 accumulation workspace for up to max_rows * top_k. */
es_status_t es_moe_prealloc_workspace(
    int32_t max_rows,
    int32_t hidden_dim,
    int32_t top_k,
    es_stream_t stream);

/* MoE router top-k with shared expert appended at slot top_k (expert id = num_experts). */
es_status_t es_moe_topk_with_shared_f32(
    const void* hidden_f16,
    const void* router_w_f16,
    const void* shared_gate_w_f16,
    int32_t* out_expert_ids,
    float* out_weights,
    float* out_shared_gate,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    int32_t norm_topk_prob,
    es_stream_t stream);

/* Wave R-B: MoE-Spec verification-time expert budgeting (arXiv:2602.16052).
 * root_stride pins every row where (row % root_stride) == 0 (e.g., rows for bsz==1,
 * or k+1 for uniform batched speculative verify). root_stride==1 is a lossless no-op;
 * root_stride<=0 fails closed with ES_ERR_INVALID_ARG. */
es_status_t es_moe_spec_budget_f32(
    int32_t* expert_ids, float* expert_weights,
    int32_t rows, int32_t stride, int32_t top_k,
    int32_t num_experts, int32_t budget_b, int32_t root_stride,
    es_stream_t stream);

void es_set_moe_ballot_verify_enabled(int32_t enabled);

int32_t es_get_moe_ballot_verify_enabled(void);

void es_set_moe_lda_enabled(int en);

int es_get_moe_lda_enabled(void);

int es_moe_expdec_smem_f16(
    void* out_f16,
    const void* x_f16,
    const void* w_f16,
    int rows,
    int in_dim,
    int out_dim,
    es_stream_t stream);

int es_moe_share_redirect_ids(
    int* expert_ids,
    float* expert_weights,
    int batch_size,
    int top_k,
    int num_experts,
    float min_ratio,
    es_stream_t stream);

int es_gemm_fp8_rowscaled_f16(
    void* out_f16,
    const void* x_f16,
    const void* w_fp8_e4m3,
    const float* row_scales,
    int rows,
    int in_dim,
    int out_dim,
    es_stream_t stream);

/* MoE Fused Routing */
es_status_t es_moe_singleton_share_f32(
    int32_t* expert_ids,
    float* expert_weights,
    const float* router_logits,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t min_rows_thresh,
    float max_logit_delta,
    int32_t* out_swapped_count,
    es_stream_t stream);

es_status_t es_moe_route_prior_soft_keep_f32(
    const float* router_logits,
    const uint8_t* resident_mask,
    const float* prior_bias,
    int32_t* out_expert_ids,
    float* out_weights,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    float resident_bonus,
    float soft_route_thresh,
    int32_t keep_top_m,
    es_stream_t stream);

es_status_t es_moe_more_lookahead_f16(
    const void* hidden_f16,
    const void* next_router_w_f16,
    float* scratch_scores_f32,
    int32_t* out_prefetch_ids,
    float* out_prefetch_scores,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t prefetch_k,
    es_stream_t stream);

es_status_t es_moe_fused_router_shared_gu_f16(
    const void* hidden_f16,
    const void* router_w_f16,
    const void* shared_gate_w_f16,
    const void* shared_up_w_f16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    void* out_shared_swiglu_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t shared_inter_dim,
    int32_t num_experts,
    int32_t top_k,
    es_stream_t stream);

es_status_t es_moe_monomoe_swapab_f16(
    const void* x_f16,
    const void* w_f16,
    void* y_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    es_stream_t stream);

es_status_t es_moe_prefetch_l2(
    const void* const* expert_ptrs,
    const int32_t* expert_ids,
    int32_t num_ids,
    size_t bytes_per_expert,
    es_stream_t stream);

es_status_t es_moe_cluster_router_dsmem_f16(
    const void* hidden_f16,
    const void* router_w_f16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    es_stream_t stream);

/* MoE SM120 MMA & PDL Megakernel */
es_status_t es_moe_sm120_nvfp4_grouped_mma_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3,
    const int32_t* expert_offsets,
    const int32_t* expert_ids,
    void* out_f16,
    int32_t num_active_experts,
    int32_t max_rows_per_expert,
    int32_t N,
    int32_t K,
    float global_scale,
    es_stream_t stream);

es_status_t es_moe_sm120_mxfp8_grouped_mma_f16(
    const uint8_t* a_e4m3,
    const uint8_t* a_sf_ue8m0,
    const uint8_t* b_e4m3,
    const uint8_t* b_sf_ue8m0,
    const int32_t* expert_offsets,
    const int32_t* expert_ids,
    void* out_f16,
    int32_t num_active_experts,
    int32_t max_rows_per_expert,
    int32_t N,
    int32_t K,
    es_stream_t stream);

es_status_t es_moe_sublayer_pdl_megakernel_f16(
    const void* x_f16,
    const void* norm_w_f16,
    const void* gate_w_f16,
    const void* up_w_f16,
    const void* down_w_f16,
    void* out_f16,
    float* scratch_inter_f32,
    uint32_t* sentinel_epoch_buf,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    float eps,
    uint32_t step_epoch,
    es_stream_t stream);

es_status_t es_cuda_enforce_zero_stack_limit(
    const void* kernel_func,
    size_t* out_prev_limit,
    size_t* out_new_limit,
    size_t* out_local_bytes);

es_status_t es_moe_gpu_lru_cache_update(
    int32_t* expert_slot,
    int32_t* slot_expert,
    uint64_t* slot_stamp,
    uint64_t* clock_dev,
    const int32_t* req_experts,
    int32_t* out_slots,
    int32_t* out_miss_experts,
    int32_t* out_miss_slots,
    int32_t* out_miss_count,
    int32_t num_experts,
    int32_t num_slots,
    int32_t num_req,
    es_stream_t stream);

es_status_t es_gdn_fused_gate_m1_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* a_raw,
    const float* b_raw,
    const float* a_log,
    const float* dt_bias,
    float* state,
    float* out,
    int32_t num_heads,
    int32_t d_k,
    int32_t d_v,
    int32_t l2_norm,
    float eps,
    es_stream_t stream);

es_status_t es_exp2_anchor_wy_f32(
    const float* x,
    const float* k,
    const float* g_nat,
    float* gc_log2_scratch,
    float* a_out,
    int32_t batch_heads,
    int32_t chunk_len,
    int32_t d_k,
    es_stream_t stream);

/* MXFP4/NVFP4 quantization, LoRA-interleaved MMA, EXL3 dual-dp4a GEMV & coop MoE */
es_status_t es_moe_nvfp4_dynamic_quant_f16(
    const void* x_f16,
    uint8_t* out_fp4,
    uint8_t* out_sf_ue4m3,
    float* out_token_scales,
    int32_t rows,
    int32_t K,
    es_stream_t stream);

/* Opt-in 2.25 bpw lut32 (BFE.S32) MoE dot kernel over EsLat8Block64 rows. */
es_status_t es_moe_lat8_dot_225bpw(
    const void* blocks_ptr,
    const uint32_t* lut32_ptr,
    uint32_t lut_size,
    const float* x_f32,
    float* out_y_f32,
    int32_t out_rows,
    int32_t n_blocks,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_MOE_H */
