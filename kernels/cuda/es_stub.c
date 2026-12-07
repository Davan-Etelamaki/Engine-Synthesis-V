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

es_status_t es_rmsnorm_f16(
    const void* x, const void* weight, void* residual, void* out,
    int32_t rows, int32_t hidden_dim, float eps,
    int32_t add_residual, int32_t unit_offset, es_stream_t stream) {
    (void)x; (void)weight; (void)residual; (void)out;
    (void)rows; (void)hidden_dim; (void)eps;
    (void)add_residual; (void)unit_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_rope_yarn_f16(
    void* q, void* k, const int32_t* d_positions,
    int32_t rows, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float base_theta,
    float yarn_scale, float yarn_attn_factor, float beta_fast,
    float beta_slow, int32_t orig_max_pos, es_stream_t stream) {
    (void)q; (void)k; (void)d_positions;
    (void)rows; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)rotary_dim; (void)base_theta;
    (void)yarn_scale; (void)yarn_attn_factor; (void)beta_fast;
    (void)beta_slow; (void)orig_max_pos; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_swiglu_f16(
    const void* gate, const void* up, void* out,
    int32_t rows, int32_t inter_dim, es_stream_t stream) {
    (void)gate; (void)up; (void)out;
    (void)rows; (void)inter_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_append_fp16(
    const void* k_new, const void* v_new, void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream) {
    (void)k_new; (void)v_new; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc;
    (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_append_nvfp4(
    const void* k_new, const void* v_new, void* k_nvfp4,
    void* k_scales_e4m3, const void* k_mean_fp16, void* v_nvfp4,
    void* v_scales_e4m3, const EsGraphDesc* desc,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream) {
    (void)k_new; (void)v_new; (void)k_nvfp4;
    (void)k_scales_e4m3; (void)k_mean_fp16; (void)v_nvfp4;
    (void)v_scales_e4m3; (void)desc;
    (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_stage_and_pool(
    const void* k_new, void* k_nvfp4, void* k_scales_e4m3,
    void* k_pooled_e4m3, const int32_t* d_seqlens, const int32_t* d_block_table,
    int32_t bsz, int32_t new_tokens, int32_t max_seq_pages,
    int32_t max_blocks, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t cr, es_stream_t stream) {
    (void)k_new; (void)k_nvfp4; (void)k_scales_e4m3;
    (void)k_pooled_e4m3; (void)d_seqlens; (void)d_block_table;
    (void)bsz; (void)new_tokens; (void)max_seq_pages;
    (void)max_blocks; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)cr; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sample_top_k_p(
    float* logits, const int32_t* d_history, const int32_t* d_hist_lens,
    int32_t* d_out_tokens, float* d_out_logprobs, int32_t bsz,
    int32_t vocab_size, int32_t history_stride, float temperature,
    int32_t top_k, float top_p, float rep_penalty, float freq_penalty,
    float pres_penalty, uint64_t rng_seed, es_stream_t stream) {
    (void)logits; (void)d_history; (void)d_hist_lens;
    (void)d_out_tokens; (void)d_out_logprobs; (void)bsz;
    (void)vocab_size; (void)history_stride; (void)temperature;
    (void)top_k; (void)top_p; (void)rep_penalty; (void)freq_penalty;
    (void)pres_penalty; (void)rng_seed; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_mtp_draft_step(
    const void* hidden, const void* tok_emb, const void* proj_w,
    const void* norm_w, const void* lm_head_w, void* next_hidden_out,
    float* logits_out, int32_t* draft_tok_out, int32_t bsz,
    int32_t hidden_dim, int32_t vocab_size, float rms_eps,
    es_stream_t stream) {
    (void)hidden; (void)tok_emb; (void)proj_w;
    (void)norm_w; (void)lm_head_w; (void)next_hidden_out;
    (void)logits_out; (void)draft_tok_out; (void)bsz;
    (void)hidden_dim; (void)vocab_size; (void)rms_eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
