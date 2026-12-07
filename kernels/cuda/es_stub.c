#include "es_kernels.h"

/* CPU-only link stubs for offline conformance and host-engine wiring tests. */

es_status_t es_gemv_exl3(
    const void* x, const void* w_packed, const void* scales, void* y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream) {
    (void)x; (void)w_packed; (void)scales; (void)y;
    (void)rows; (void)k_dim; (void)n_dim;
    (void)bits_per_weight; (void)codebook_id; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_nvfp4(
    const void* x, const void* w_packed, const void* w_scales_e4m3,
    float global_scale, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    es_stream_t stream) {
    (void)x; (void)w_packed; (void)w_scales_e4m3; (void)global_scale; (void)y;
    (void)rows; (void)k_dim; (void)n_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_seal_page(
    const void* k_fp16, const void* v_fp16,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream) {
    (void)k_fp16; (void)v_fp16; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)num_pages; (void)page_size;
    (void)num_kv_heads; (void)head_dim; (void)d_page_ids; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_prefill(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const EsGraphDesc* desc, void* out,
    int32_t total_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t page_size, float sm_scale, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)desc; (void)out;
    (void)total_tokens; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_staged(
    const void* qkvz, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_heads, int32_t head_dim,
    int32_t staged_mode, es_stream_t stream) {
    (void)qkvz; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_state;
    (void)stage_conv_state; (void)stage_ssm_state;
    (void)d_slots; (void)out; (void)bsz; (void)seqlen;
    (void)num_heads; (void)head_dim; (void)staged_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_route_and_gemv(
    const void* hidden, const void* router_logits, const void* expert_weights,
    void* out, int32_t rows, int32_t hidden_dim, int32_t num_experts,
    int32_t top_k, float conf_prune_thresh, es_stream_t stream) {
    (void)hidden; (void)router_logits; (void)expert_weights; (void)out;
    (void)rows; (void)hidden_dim; (void)num_experts; (void)top_k;
    (void)conf_prune_thresh; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_topk(
    const void* q_idx, const void* k_idx, const int32_t* d_seqlens,
    int32_t* d_topk_indices, int32_t bsz, int32_t top_k, int32_t page_size,
    es_stream_t stream) {
    (void)q_idx; (void)k_idx; (void)d_seqlens; (void)d_topk_indices;
    (void)bsz; (void)top_k; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_mix(
    const void* x, const void* proj_h, const void* upx_h, const void* w_h,
    float rms_eps, void* dots, void* post_out, void* mixed_out,
    const void* y_prev, const void* post_prev,
    int32_t rows, int32_t hidden_dim, int32_t proj_m, es_stream_t stream) {
    (void)x; (void)proj_h; (void)upx_h; (void)w_h; (void)rms_eps;
    (void)dots; (void)post_out; (void)mixed_out; (void)y_prev; (void)post_prev;
    (void)rows; (void)hidden_dim; (void)proj_m; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
