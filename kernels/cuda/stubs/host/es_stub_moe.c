#include "es_kernels/moe.h"

/* CPU-only link stubs for MoE routing and expert kernels (moe). */

es_status_t es_moe_route_and_gemv(
    const void* hidden, const void* router_logits, const void* expert_weights,
    void* out, int32_t rows, int32_t hidden_dim, int32_t num_experts,
    int32_t top_k, float conf_prune_thresh, es_stream_t stream) {
    (void)hidden; (void)router_logits; (void)expert_weights; (void)out;
    (void)rows; (void)hidden_dim; (void)num_experts; (void)top_k;
    (void)conf_prune_thresh; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_topk_f32(
    const void* hidden_f16, const void* gate_w_f16, int32_t* out_expert_ids,
    float* out_weights, float* out_shared_gate, const void* shared_gate_w_f16,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    float conf_prune_thresh, es_stream_t stream) {
    (void)hidden_f16; (void)gate_w_f16; (void)out_expert_ids;
    (void)out_weights; (void)out_shared_gate; (void)shared_gate_w_f16;
    (void)rows; (void)hidden_dim; (void)num_experts; (void)top_k;
    (void)conf_prune_thresh; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_experts_exl3_mixed(
    const void* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh,
    const void* const* d_gate_svh, const void* const* d_up_trellis,
    const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh,
    const void* const* d_down_svh, void* scratch, void* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    int32_t cb, es_stream_t stream) {
    (void)hidden_f16; (void)d_expert_ids; (void)d_weights;
    (void)d_gate_trellis; (void)d_gate_suh; (void)d_gate_svh;
    (void)d_up_trellis; (void)d_up_suh; (void)d_up_svh;
    (void)d_down_trellis; (void)d_down_suh; (void)d_down_svh;
    (void)scratch; (void)out_f16; (void)rows; (void)hidden_dim;
    (void)inter_dim; (void)top_k; (void)gate_up_bpw; (void)down_bpw;
    (void)d_gate_bpw; (void)d_up_bpw; (void)d_down_bpw; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_prealloc_workspace(
    int32_t max_rows, int32_t hidden_dim, int32_t top_k, es_stream_t stream) {
    (void)max_rows; (void)hidden_dim; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_topk_with_shared_f32(
    const void* hidden_f16, const void* router_w_f16, const void* shared_gate_w_f16,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t norm_topk_prob, es_stream_t stream) {
    (void)hidden_f16; (void)router_w_f16; (void)shared_gate_w_f16;
    (void)out_expert_ids; (void)out_weights; (void)out_shared_gate;
    (void)rows; (void)hidden_dim; (void)num_experts; (void)top_k;
    (void)norm_topk_prob; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_spec_budget_f32(
    int32_t* expert_ids, float* expert_weights,
    int32_t rows, int32_t stride, int32_t top_k,
    int32_t num_experts, int32_t budget_b, int32_t root_stride,
    es_stream_t stream) {
    (void)expert_ids; (void)expert_weights; (void)rows; (void)stride;
    (void)top_k; (void)num_experts; (void)budget_b; (void)root_stride;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

void es_set_moe_ballot_verify_enabled(int32_t enabled) { (void)enabled; }

int32_t es_get_moe_ballot_verify_enabled(void) { return 0; }

void es_set_moe_lda_enabled(int en) { (void)en; }

int es_get_moe_lda_enabled(void) { return 0; }

es_status_t es_moe_singleton_share_f32(
    int32_t* expert_ids, float* expert_weights, const float* router_logits,
    int32_t rows, int32_t top_k, int32_t num_experts,
    int32_t min_rows_thresh, float max_logit_delta,
    int32_t* out_swapped_count, es_stream_t stream) {
    (void)expert_ids; (void)expert_weights; (void)router_logits;
    (void)rows; (void)top_k; (void)num_experts;
    (void)min_rows_thresh; (void)max_logit_delta;
    (void)out_swapped_count; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_route_prior_soft_keep_f32(
    const float* router_logits, const uint8_t* resident_mask, const float* prior_bias,
    int32_t* out_expert_ids, float* out_weights,
    int32_t rows, int32_t num_experts, int32_t top_k,
    float resident_bonus, float soft_route_thresh, int32_t keep_top_m,
    es_stream_t stream) {
    (void)router_logits; (void)resident_mask; (void)prior_bias;
    (void)out_expert_ids; (void)out_weights;
    (void)rows; (void)num_experts; (void)top_k;
    (void)resident_bonus; (void)soft_route_thresh; (void)keep_top_m;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_more_lookahead_f16(
    const void* hidden_f16, const void* next_router_w_f16,
    float* scratch_scores_f32, int32_t* out_prefetch_ids, float* out_prefetch_scores,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t prefetch_k,
    es_stream_t stream) {
    (void)hidden_f16; (void)next_router_w_f16;
    (void)scratch_scores_f32; (void)out_prefetch_ids; (void)out_prefetch_scores;
    (void)rows; (void)hidden_dim; (void)num_experts; (void)prefetch_k;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_fused_router_shared_gu_f16(
    const void* hidden_f16, const void* router_w_f16,
    const void* shared_gate_w_f16, const void* shared_up_w_f16,
    int32_t* out_expert_ids, float* out_expert_weights, void* out_shared_swiglu_f16,
    int32_t rows, int32_t hidden_dim, int32_t shared_inter_dim,
    int32_t num_experts, int32_t top_k, es_stream_t stream) {
    (void)hidden_f16; (void)router_w_f16;
    (void)shared_gate_w_f16; (void)shared_up_w_f16;
    (void)out_expert_ids; (void)out_expert_weights; (void)out_shared_swiglu_f16;
    (void)rows; (void)hidden_dim; (void)shared_inter_dim;
    (void)num_experts; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_monomoe_swapab_f16(
    const void* x_f16, const void* w_f16, void* y_f16,
    int32_t M, int32_t N, int32_t K, es_stream_t stream) {
    (void)x_f16; (void)w_f16; (void)y_f16;
    (void)M; (void)N; (void)K; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_prefetch_l2(
    const void* const* expert_ptrs, const int32_t* expert_ids,
    int32_t num_ids, size_t bytes_per_expert, es_stream_t stream) {
    (void)expert_ptrs; (void)expert_ids;
    (void)num_ids; (void)bytes_per_expert; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_cluster_router_dsmem_f16(
    const void* hidden_f16, const void* router_w_f16,
    int32_t* out_expert_ids, float* out_expert_weights,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    es_stream_t stream) {
    (void)hidden_f16; (void)router_w_f16;
    (void)out_expert_ids; (void)out_expert_weights;
    (void)rows; (void)hidden_dim; (void)num_experts; (void)top_k;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_sm120_nvfp4_grouped_mma_f16(
    const uint8_t* a_fp4, const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4, const uint8_t* b_sf_ue4m3,
    const int32_t* expert_offsets, const int32_t* expert_ids, void* out_f16,
    int32_t num_active_experts, int32_t max_rows_per_expert,
    int32_t N, int32_t K, float global_scale, es_stream_t stream) {
    (void)a_fp4; (void)a_sf_ue4m3; (void)b_fp4; (void)b_sf_ue4m3;
    (void)expert_offsets; (void)expert_ids; (void)out_f16;
    (void)num_active_experts; (void)max_rows_per_expert;
    (void)N; (void)K; (void)global_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_sm120_mxfp8_grouped_mma_f16(
    const uint8_t* a_e4m3, const uint8_t* a_sf_ue8m0,
    const uint8_t* b_e4m3, const uint8_t* b_sf_ue8m0,
    const int32_t* expert_offsets, const int32_t* expert_ids, void* out_f16,
    int32_t num_active_experts, int32_t max_rows_per_expert,
    int32_t N, int32_t K, es_stream_t stream) {
    (void)a_e4m3; (void)a_sf_ue8m0; (void)b_e4m3; (void)b_sf_ue8m0;
    (void)expert_offsets; (void)expert_ids; (void)out_f16;
    (void)num_active_experts; (void)max_rows_per_expert;
    (void)N; (void)K; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_sublayer_pdl_megakernel_f16(
    const void* x_f16, const void* norm_w_f16,
    const void* gate_w_f16, const void* up_w_f16, const void* down_w_f16,
    void* out_f16, float* scratch_inter_f32, uint32_t* sentinel_epoch_buf,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim,
    float eps, uint32_t step_epoch, es_stream_t stream) {
    (void)x_f16; (void)norm_w_f16;
    (void)gate_w_f16; (void)up_w_f16; (void)down_w_f16;
    (void)out_f16; (void)scratch_inter_f32; (void)sentinel_epoch_buf;
    (void)rows; (void)hidden_dim; (void)inter_dim;
    (void)eps; (void)step_epoch; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cuda_enforce_zero_stack_limit(
    const void* kernel_func, size_t* out_prev_limit,
    size_t* out_new_limit, size_t* out_local_bytes) {
    (void)kernel_func; (void)out_prev_limit;
    (void)out_new_limit; (void)out_local_bytes;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_gpu_lru_cache_update(
    int32_t* expert_slot, int32_t* slot_expert, uint64_t* slot_stamp,
    uint64_t* clock_dev, const int32_t* req_experts, int32_t* out_slots,
    int32_t* out_miss_experts, int32_t* out_miss_slots, int32_t* out_miss_count,
    int32_t num_experts, int32_t num_slots, int32_t num_req, es_stream_t stream) {
    (void)expert_slot; (void)slot_expert; (void)slot_stamp; (void)clock_dev;
    (void)req_experts; (void)out_slots; (void)out_miss_experts;
    (void)out_miss_slots; (void)out_miss_count; (void)num_experts;
    (void)num_slots; (void)num_req; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_fused_gate_m1_f32(
    const float* q, const float* k, const float* v, const float* a_raw,
    const float* b_raw, const float* a_log, const float* dt_bias,
    float* state, float* out, int32_t num_heads, int32_t d_k, int32_t d_v,
    int32_t l2_norm, float eps, es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)a_raw; (void)b_raw; (void)a_log;
    (void)dt_bias; (void)state; (void)out; (void)num_heads; (void)d_k;
    (void)d_v; (void)l2_norm; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exp2_anchor_wy_f32(
    const float* x, const float* k, const float* g_nat,
    float* gc_log2_scratch, float* a_out, int32_t batch_heads,
    int32_t chunk_len, int32_t d_k, es_stream_t stream) {
    (void)x; (void)k; (void)g_nat; (void)gc_log2_scratch; (void)a_out;
    (void)batch_heads; (void)chunk_len; (void)d_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_nvfp4_dynamic_quant_f16(
    const void* x_f16, uint8_t* out_fp4, uint8_t* out_sf_ue4m3,
    float* out_token_scales, int32_t rows, int32_t K, es_stream_t stream) {
    (void)x_f16; (void)out_fp4; (void)out_sf_ue4m3; (void)out_token_scales;
    (void)rows; (void)K; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_lat8_dot_225bpw(
    const void* blocks_ptr, const uint32_t* lut32_ptr, uint32_t lut_size,
    const float* x_f32, float* out_y_f32, int32_t out_rows, int32_t n_blocks,
    es_stream_t stream) {
    (void)blocks_ptr; (void)lut32_ptr; (void)lut_size; (void)x_f32;
    (void)out_y_f32; (void)out_rows; (void)n_blocks; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
