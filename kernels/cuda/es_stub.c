#include "es_kernels.h"

/* CPU-only link stubs for offline conformance and host-engine wiring tests. */


es_status_t es_gemv_exl3_had(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream) {
    (void)x; (void)trellis; (void)suh; (void)svh; (void)work_x; (void)y;
    (void)rows; (void)k_dim; (void)n_dim;
    (void)bits_per_weight; (void)codebook_id; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_exl3_had_f16_scratch(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* w_f16_scratch, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream) {
    (void)x; (void)trellis; (void)suh; (void)svh; (void)work_x; (void)w_f16_scratch; (void)y;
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

es_status_t es_ple_inject_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream) {
    (void)streams_f32; (void)key_f16; (void)val_f16;
    (void)norm_key_w; (void)norm_query_w; (void)norm_conv_w;
    (void)conv1d_w; (void)conv_state; (void)d_slots;
    (void)rows; (void)hidden_dim; (void)hc_mult;
    (void)conv_k; (void)dilation; (void)max_slots; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_dense(
    const void* x, const void* w, void* y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t dtype,
    es_stream_t stream) {
    (void)x; (void)w; (void)y;
    (void)rows; (void)k_dim; (void)n_dim; (void)dtype; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_seal_page(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream) {
    (void)sealkv_fp16; (void)page_fp16_slot; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)num_pages; (void)page_size;
    (void)num_kv_heads; (void)head_dim; (void)d_page_ids; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_mirror_page(
    const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, void* sealkv_fp16,
    const EsGraphDesc* desc, int32_t page_idx, int32_t phys, int32_t slot,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream) {
    (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)desc; (void)page_idx; (void)phys; (void)slot;
    (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_prefill(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t total_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t page_size, float sm_scale, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16; (void)page_fp16_slot; (void)desc; (void)out;
    (void)total_tokens; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}


es_status_t es_gdn_step_v2(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_state;
    (void)stage_conv_state; (void)stage_ssm_state;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out; (void)bsz; (void)seqlen;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)staged_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_v2_f16state(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_state;
    (void)stage_conv_state; (void)stage_ssm_state;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out; (void)bsz; (void)seqlen;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)staged_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_state_pack_bf16(
    const void* ssm_f32, void* ssm_bf16, int64_t numel, es_stream_t stream) {
    (void)ssm_f32; (void)ssm_bf16; (void)numel; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_state_unpack_bf16(
    const void* ssm_bf16, void* ssm_f32, int64_t numel, es_stream_t stream) {
    (void)ssm_bf16; (void)ssm_f32; (void)numel; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_set_l2_persist_window(
    void* base_ptr, uint64_t num_bytes, float hit_ratio, es_stream_t stream) {
    (void)base_ptr; (void)num_bytes; (void)hit_ratio; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_reset_l2_persist_window(es_stream_t stream) {
    (void)stream;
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

es_status_t es_apply_token_bitmask_f32(
    float* logits, const uint32_t* bitmask, int32_t vocab_size,
    int32_t rows, es_stream_t stream) {
    (void)logits; (void)bitmask; (void)vocab_size; (void)rows; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_min_p_filter_f32(
    float* logits, int32_t vocab_size, int32_t rows,
    float min_p, float inv_temp, es_stream_t stream) {
    (void)logits; (void)vocab_size; (void)rows;
    (void)min_p; (void)inv_temp; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_top_k_p_filter_f32(
    float* logits, int32_t vocab_size, int32_t rows,
    float temperature, int32_t top_k, float top_p, es_stream_t stream) {
    (void)logits; (void)vocab_size; (void)rows;
    (void)temperature; (void)top_k; (void)top_p; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_host_alloc_mapped(
    void** host_ptr, void** dev_ptr, uint64_t bytes) {
    (void)host_ptr; (void)dev_ptr; (void)bytes;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_host_free_mapped(void* host_ptr) {
    (void)host_ptr;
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

es_status_t es_embed_lookup_f16(
    const int32_t* d_token_ids, const void* embed_w, void* out,
    int32_t rows, int32_t hidden_dim, int32_t vocab_size, es_stream_t stream) {
    (void)d_token_ids; (void)embed_w; (void)out;
    (void)rows; (void)hidden_dim; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_residual_add_f16(
    void* dst, const void* addend, int32_t elems, es_stream_t stream) {
    (void)dst; (void)addend; (void)elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_rmsnorm_per_head_f16(
    void* x, const void* weight, int32_t rows, int32_t num_heads,
    int32_t head_dim, float eps, int32_t unit_offset, es_stream_t stream) {
    (void)x; (void)weight; (void)rows; (void)num_heads;
    (void)head_dim; (void)eps; (void)unit_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_rmsnorm_grouped_f32_f16(
    const void* x, const void* weight, void* out_f16, int32_t rows_total,
    int32_t num_groups, int32_t group_dim, float eps, int32_t unit_offset,
    es_stream_t stream) {
    (void)x; (void)weight; (void)out_f16; (void)rows_total;
    (void)num_groups; (void)group_dim; (void)eps; (void)unit_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cast_f16_to_f32(
    const void* src, float* dst, int32_t elems, es_stream_t stream) {
    (void)src; (void)dst; (void)elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_hc_expand_f32(
    const void* x_f16, float* streams_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream) {
    (void)x_f16; (void)streams_f32; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_mix_f32(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, void* dots_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, es_stream_t stream) {
    (void)streams_f32; (void)hc_norm_w; (void)down_w; (void)up_w;
    (void)inject_w; (void)rms_eps; (void)post_out; (void)mixed_f16;
    (void)dots_f32; (void)rows; (void)hidden_dim; (void)hc_mult;
    (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quant_hc_int8_g128(
    const void* w_f16, int8_t* w_i8, void* scales_f16,
    int32_t rows, int32_t cols, es_stream_t stream) {
    (void)w_f16; (void)w_i8; (void)scales_f16;
    (void)rows; (void)cols; (void)stream;
    return ES_ERR_UNSUPPORTED;
}


es_status_t es_gr_mix_int8_f32(
    const float* streams_f32, const void* hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream) {
    (void)streams_f32; (void)hc_norm_w; (void)down_i8; (void)down_sc;
    (void)up_i8; (void)up_sc; (void)inject_i8; (void)inject_sc;
    (void)rms_eps; (void)post_out; (void)mixed_f16; (void)dots_f32;
    (void)rows; (void)hidden_dim; (void)hc_mult; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_f32(
    float* streams_f32, const void* sub_f16, const float* post_w,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, es_stream_t stream) {
    (void)streams_f32; (void)sub_f16; (void)post_w;
    (void)rows; (void)hidden_dim; (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_hc_collapse_f16(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, float rms_eps, void* out_f16, int32_t rows,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, es_stream_t stream) {
    (void)streams_f32; (void)hc_norm_w; (void)down_w; (void)up_w;
    (void)rms_eps; (void)out_f16; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_sigmoid_gate_f16(
    const void* q_interleaved, const void* attn_in, void* attn_out,
    int32_t rows, int32_t num_q_heads, int32_t head_dim, es_stream_t stream) {
    (void)q_interleaved; (void)attn_in; (void)attn_out;
    (void)rows; (void)num_q_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_gated_rmsnorm_f16(
    const void* x_f16, const void* weight_f16, const void* z_f16, void* out_f16,
    int32_t rows, int32_t num_heads, int32_t head_dim, float eps,
    int32_t unit_offset, int32_t is_sigmoid, es_stream_t stream) {
    (void)x_f16; (void)weight_f16; (void)z_f16; (void)out_f16;
    (void)rows; (void)num_heads; (void)head_dim; (void)eps;
    (void)unit_offset; (void)is_sigmoid; (void)stream;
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

es_status_t es_retro_attn_revise_f16(
    void* attn_out, const void* delta_out, const float* alpha_weights,
    int32_t rows, int32_t num_heads, int32_t head_dim, es_stream_t stream) {
    (void)attn_out; (void)delta_out; (void)alpha_weights;
    (void)rows; (void)num_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_compute_srh_head_scores_f32(
    const void* q, const void* k_sink, float* head_scores,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    es_stream_t stream) {
    (void)q; (void)k_sink; (void)head_scores;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_chunk_compress_f16(
    const void* k_fine, const void* v_fine, void* k_coarse, void* v_coarse,
    int32_t num_chunks, int32_t chunk_size, int32_t num_kv_heads,
    int32_t head_dim, es_stream_t stream) {
    (void)k_fine; (void)v_fine; (void)k_coarse; (void)v_coarse;
    (void)num_chunks; (void)chunk_size; (void)num_kv_heads;
    (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_hier_attn_decode_f16(
    const void* q, const void* k_fine, const void* v_fine,
    const void* k_coarse, const void* v_coarse, void* out,
    int32_t rows, int32_t fine_len, int32_t coarse_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)q; (void)k_fine; (void)v_fine; (void)k_coarse; (void)v_coarse;
    (void)out; (void)rows; (void)fine_len; (void)coarse_len;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_compress_streams_f32(
    const float* streams_in, float* streams_out,
    int32_t rows_in, int32_t tail_keep, int32_t stride,
    int32_t hidden_dim, int32_t hc_mult, es_stream_t stream) {
    (void)streams_in; (void)streams_out;
    (void)rows_in; (void)tail_keep; (void)stride;
    (void)hidden_dim; (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gate_scaled_residual_add_f16(
    void* dst, const void* addend, const float* gate_row,
    int32_t rows, int32_t hidden_dim, es_stream_t stream) {
    (void)dst; (void)addend; (void)gate_row;
    (void)rows; (void)hidden_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_deinterleave_q_gate_f16(
    const void* q_gate_interleaved, void* q_out, void* gate_out,
    int32_t rows, int32_t num_q_heads, int32_t head_dim, es_stream_t stream) {
    (void)q_gate_interleaved; (void)q_out; (void)gate_out;
    (void)rows; (void)num_q_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quantize_gr_up_repack_i8(
    const void* src_f16, void* dst_i8, void* dst_scales_f16,
    int32_t hc_mult, int32_t hidden_dim, int32_t lowrank, es_stream_t stream) {
    (void)src_f16; (void)dst_i8; (void)dst_scales_f16;
    (void)hc_mult; (void)hidden_dim; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_prealloc_verify(
    int32_t max_rows, int32_t hc_hidden, es_stream_t stream) {
    (void)max_rows; (void)hc_hidden; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_inject_verify_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream) {
    (void)streams_f32; (void)key_f16; (void)val_f16;
    (void)norm_key_w; (void)norm_query_w; (void)norm_conv_w;
    (void)conv1d_w; (void)conv_state; (void)d_slots;
    (void)rows; (void)hidden_dim; (void)hc_mult;
    (void)conv_k; (void)dilation; (void)max_slots; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_commit_verify_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    int32_t keep_n, int32_t conv_win, int32_t hc_hidden, es_stream_t stream) {
    (void)conv_state_dev; (void)stage_conv_state_dev;
    (void)keep_n; (void)conv_win; (void)hc_hidden; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cast_bf16_to_f16(
    const void* src_bf16, void* dst_f16, int64_t n, es_stream_t stream) {
    (void)src_bf16; (void)dst_f16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_proj_keep_capture_v2(
    const void* qkv, const void* a_proj, const void* b_proj, const void* base_conv_state,
    void* keep_qkv, void* keep_a, void* keep_b, void* conv_hist_init,
    const int32_t* d_slots, int32_t slot, int32_t rows,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t layer_idx, es_stream_t stream) {
    (void)qkv; (void)a_proj; (void)b_proj; (void)base_conv_state;
    (void)keep_qkv; (void)keep_a; (void)keep_b; (void)conv_hist_init;
    (void)d_slots; (void)slot; (void)rows;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)layer_idx; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_step_proj_keep_v2(
    const void* qkv, const void* conv_w, const void* conv_b,
    const void* base_conv_state, const void* base_ssm_state,
    void* spare_conv_state, void* spare_ssm_state,
    void* keep_qkv, void* keep_a, void* keep_b, void* conv_hist_init,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out, int32_t rows,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t state_is_f16, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_state;
    (void)spare_conv_state; (void)spare_ssm_state;
    (void)keep_qkv; (void)keep_a; (void)keep_b; (void)conv_hist_init;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out; (void)rows;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)state_is_f16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_proj_replay_v2(
    const void* keep_qkv, const void* keep_a, const void* keep_b, const void* conv_hist_init,
    const void* conv_w, const void* conv_b, const void* A_log, const void* dt_bias,
    void* base_conv_state, void* base_ssm_state, const int32_t* d_slots, int32_t slot, int32_t keep,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t state_is_f16, es_stream_t stream) {
    (void)keep_qkv; (void)keep_a; (void)keep_b; (void)conv_hist_init;
    (void)conv_w; (void)conv_b; (void)A_log; (void)dt_bias;
    (void)base_conv_state; (void)base_ssm_state; (void)d_slots; (void)slot; (void)keep;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)state_is_f16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_v2_ckpt(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_state;
    (void)stage_conv_state; (void)stage_ssm_state;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out; (void)bsz; (void)seqlen;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)staged_mode; (void)step_conv_stride_elems; (void)step_ssm_stride_elems;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_v2_f16state_ckpt(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_state;
    (void)stage_conv_state; (void)stage_ssm_state;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out; (void)bsz; (void)seqlen;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)staged_mode; (void)step_conv_stride_elems; (void)step_ssm_stride_elems;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}



es_status_t es_moe_prealloc_workspace(
    int32_t max_rows, int32_t hidden_dim, int32_t top_k, es_stream_t stream) {
    (void)max_rows; (void)hidden_dim; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_exl3_had_dual(
    const void* x_f16,
    const void* trellis_a, const void* suh_a, const void* svh_a, void* y_a_f16, int32_t n_a, int32_t bpw_a,
    const void* trellis_b, const void* suh_b, const void* svh_b, void* y_b_f16, int32_t n_b, int32_t bpw_b,
    int32_t rows, int32_t k, int32_t cb, es_stream_t stream) {
    (void)x_f16;
    (void)trellis_a; (void)suh_a; (void)svh_a; (void)y_a_f16; (void)n_a; (void)bpw_a;
    (void)trellis_b; (void)suh_b; (void)svh_b; (void)y_b_f16; (void)n_b; (void)bpw_b;
    (void)rows; (void)k; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_dense_dual(
    const void* x_f16,
    const void* w_a_f16, void* y_a_f16, int32_t n_a,
    const void* w_b_f16, void* y_b_f16, int32_t n_b,
    int32_t rows, int32_t k, es_stream_t stream) {
    (void)x_f16;
    (void)w_a_f16; (void)y_a_f16; (void)n_a;
    (void)w_b_f16; (void)y_b_f16; (void)n_b;
    (void)rows; (void)k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_exl3_had_qkv_deinterleave(
    const void* x_f16,
    const void* q_trellis, const void* q_suh, const void* q_svh,
    void* q_out_f16, void* gate_out_f16, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const void* k_trellis, const void* k_suh, const void* k_svh,
    void* k_out_f16, int32_t k_n, int32_t k_bpw,
    const void* v_trellis, const void* v_suh, const void* v_svh,
    void* v_out_f16, int32_t v_n, int32_t v_bpw,
    int32_t rows, int32_t k, int32_t cb, es_stream_t stream) {
    (void)x_f16;
    (void)q_trellis; (void)q_suh; (void)q_svh; (void)q_out_f16; (void)gate_out_f16; (void)q_n; (void)q_bpw; (void)head_dim;
    (void)k_trellis; (void)k_suh; (void)k_svh; (void)k_out_f16; (void)k_n; (void)k_bpw;
    (void)v_trellis; (void)v_suh; (void)v_svh; (void)v_out_f16; (void)v_n; (void)v_bpw;
    (void)rows; (void)k; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_exl3_argmax_f16(
    const void* x_f16, const void* trellis, const void* suh, const void* svh,
    int32_t* d_out_tok, int32_t k, int32_t n, int32_t bpw, int32_t cb,
    const uint16_t* d_hot_blocks, int32_t num_hot_blocks, es_stream_t stream) {
    (void)x_f16; (void)trellis; (void)suh; (void)svh;
    (void)d_out_tok; (void)k; (void)n; (void)bpw; (void)cb;
    (void)d_hot_blocks; (void)num_hot_blocks; (void)stream;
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



es_status_t es_attn_sigmoid_gate_suh_had_f16(
    const void* attn_f16, const void* gate_f16, const void* suh_f16,
    void* out_f16, int32_t rows, int32_t hidden_dim, es_stream_t stream) {
    (void)attn_f16; (void)gate_f16; (void)suh_f16;
    (void)out_f16; (void)rows; (void)hidden_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}


es_status_t es_gdn_gated_rmsnorm_suh_had_v2_f16(
    const void* y_f16, const void* z_f16, const void* norm_w_f16,
    const void* suh_f16, void* out_f16, int32_t rows, int32_t num_heads,
    int32_t head_dim, float eps, int32_t is_sigmoid, es_stream_t stream) {
    (void)y_f16; (void)z_f16; (void)norm_w_f16;
    (void)suh_f16; (void)out_f16; (void)rows; (void)num_heads;
    (void)head_dim; (void)eps; (void)is_sigmoid; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_and_norm_quant_int8_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, float rms_eps, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream) {
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32;
    (void)next_hc_norm_w; (void)rms_eps; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_mix_int8_prenorm_f32(
    const float* streams_f32, const void* hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream) {
    (void)streams_f32; (void)hc_norm_w; (void)down_i8; (void)down_sc;
    (void)up_i8; (void)up_sc; (void)inject_i8; (void)inject_sc;
    (void)rms_eps; (void)post_out; (void)mixed_f16; (void)dots_f32;
    (void)rows; (void)hidden_dim; (void)hc_mult; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_and_norm_prefill_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, float rms_eps, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream) {
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32;
    (void)next_hc_norm_w; (void)rms_eps; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_mix_prenorm_f32(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, void* dots_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, es_stream_t stream) {
    (void)streams_f32; (void)hc_norm_w; (void)down_w; (void)up_w;
    (void)inject_w; (void)rms_eps; (void)post_out; (void)mixed_f16;
    (void)dots_f32; (void)rows; (void)hidden_dim; (void)hc_mult;
    (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_inject_slot_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, int32_t slot,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream) {
    (void)streams_f32; (void)key_f16; (void)val_f16;
    (void)norm_key_w; (void)norm_query_w; (void)norm_conv_w;
    (void)conv1d_w; (void)conv_state; (void)slot;
    (void)rows; (void)hidden_dim; (void)hc_mult;
    (void)conv_k; (void)dilation; (void)max_slots; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_inject_verify_slot_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, int32_t slot,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream) {
    (void)streams_f32; (void)key_f16; (void)val_f16;
    (void)norm_key_w; (void)norm_query_w; (void)norm_conv_w;
    (void)conv1d_w; (void)conv_state; (void)slot;
    (void)rows; (void)hidden_dim; (void)hc_mult;
    (void)conv_k; (void)dilation; (void)max_slots; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_commit_step_all(
    void* base_conv, void* base_ssm, const void* stage_conv, const void* stage_ssm,
    int32_t step_idx, int32_t target_slot, int32_t max_slots,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    int64_t conv_elems_per_slot, int64_t ssm_elems_per_slot,
    int32_t num_layers, es_stream_t stream) {
    (void)base_conv; (void)base_ssm; (void)stage_conv; (void)stage_ssm;
    (void)step_idx; (void)target_slot; (void)max_slots;
    (void)step_conv_stride_elems; (void)step_ssm_stride_elems;
    (void)conv_elems_per_slot; (void)ssm_elems_per_slot;
    (void)num_layers; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_commit_step_all_f16state(
    void* base_conv, void* base_ssm, const void* stage_conv, const void* stage_ssm,
    int32_t step_idx, int32_t target_slot, int32_t max_slots,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    int64_t conv_elems_per_slot, int64_t ssm_elems_per_slot,
    int32_t num_layers, es_stream_t stream) {
    (void)base_conv; (void)base_ssm; (void)stage_conv; (void)stage_ssm;
    (void)step_idx; (void)target_slot; (void)max_slots;
    (void)step_conv_stride_elems; (void)step_ssm_stride_elems;
    (void)conv_elems_per_slot; (void)ssm_elems_per_slot;
    (void)num_layers; (void)stream;
    return ES_ERR_UNSUPPORTED;
}


es_status_t es_qk_norm_rope_kv_append_v3(
    void* q_f16, void* k_f16, const void* v_f16,
    const void* q_norm_w, const void* k_norm_w,
    const int32_t* d_positions, const int32_t* d_block_table,
    const int32_t* d_page_fp16_slot, int32_t max_blocks,
    void* k_nvfp4, void* k_scales, void* v_nvfp4, void* v_scales,
    void* k_fp16_ring, void* v_fp16_ring, void* k_mean_fp16,
    int32_t rows, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t tail_pages, int32_t rotary_dim,
    float theta, float yarn_factor, float yarn_mscale, float orig_max,
    float eps, int32_t unit_offset,
    void* k_pooled_minmax, const int32_t* d_slots, int32_t qsa_max_blocks,
    es_stream_t stream) {
    (void)q_f16; (void)k_f16; (void)v_f16;
    (void)q_norm_w; (void)k_norm_w;
    (void)d_positions; (void)d_block_table; (void)d_page_fp16_slot; (void)max_blocks;
    (void)k_nvfp4; (void)k_scales; (void)v_nvfp4; (void)v_scales;
    (void)k_fp16_ring; (void)v_fp16_ring; (void)k_mean_fp16;
    (void)rows; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)tail_pages; (void)rotary_dim;
    (void)theta; (void)yarn_factor; (void)yarn_mscale; (void)orig_max;
    (void)eps; (void)unit_offset; (void)k_pooled_minmax; (void)d_slots; (void)qsa_max_blocks;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_wide_verify(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)local_tail_pages; (void)rows; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_wide_verify_gated(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc;
    (void)gate_buf; (void)o_suh; (void)out_had;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)local_tail_pages; (void)rows; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_mr_ex(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, int32_t prefer_shared_kv, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)rows; (void)prefer_shared_kv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_mr(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k;
    (void)rows; (void)stream;
    return ES_ERR_UNSUPPORTED;
}


es_status_t es_flash_attn_prefill_flat_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16,
    void* out_f16, int32_t q_len, int32_t kv_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, int32_t causal_offset, es_stream_t stream) {
    (void)q_f16; (void)k_flat_f16; (void)v_flat_f16; (void)out_f16;
    (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)causal_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_gated_suh_had(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16; (void)page_fp16_slot; (void)desc;
    (void)gate_buf; (void)o_suh; (void)out_had; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_v2_f16state_fused_norm_had(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out_y_scratch,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16, void* out_had,
    float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b; (void)base_conv_state; (void)base_ssm_state;
    (void)stage_conv_state; (void)stage_ssm_state; (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out_y_scratch; (void)z_f16; (void)norm_w_f16; (void)suh_f16; (void)out_had;
    (void)norm_eps; (void)is_sigmoid; (void)bsz; (void)seqlen; (void)num_k_heads; (void)head_k_dim;
    (void)num_v_heads; (void)head_v_dim; (void)num_gdn_layers; (void)slots; (void)group_factor;
    (void)layer_idx; (void)staged_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_down_up_int8_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream) {
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32; (void)next_hc_norm_w;
    (void)down_i8; (void)down_sc; (void)up_i8; (void)up_sc; (void)inject_i8; (void)inject_sc;
    (void)rms_eps; (void)post_out; (void)mixed_f16; (void)dots_f32;
    (void)rows; (void)hidden_dim; (void)hc_mult; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_deltalog_step_f16state(
    const void* qkv, const void* a_proj, const void* b_proj,
    const void* conv_w, const void* conv_b, const void* a_log, const void* dt_bias,
    void* base_conv_state, const void* base_ssm_state, void* conv_ring,
    void* deltalog_k, void* deltalog_delta, void* deltalog_g,
    const int32_t* d_log_len, const int32_t* d_slots, const int32_t* d_parent_idx,
    void* out, int32_t bsz, int32_t seqlen, int32_t kh, int32_t vh,
    int32_t dk, int32_t dv, int32_t max_slots, int32_t window_w, int32_t layer_idx,
    es_stream_t stream) {
    (void)qkv; (void)a_proj; (void)b_proj; (void)conv_w; (void)conv_b; (void)a_log; (void)dt_bias;
    (void)base_conv_state; (void)base_ssm_state; (void)conv_ring;
    (void)deltalog_k; (void)deltalog_delta; (void)deltalog_g;
    (void)d_log_len; (void)d_slots; (void)d_parent_idx; (void)out;
    (void)bsz; (void)seqlen; (void)kh; (void)vh; (void)dk; (void)dv;
    (void)max_slots; (void)window_w; (void)layer_idx; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_deltalog_step_f32(
    const void* qkv, const void* a_proj, const void* b_proj,
    const void* conv_w, const void* conv_b, const void* a_log, const void* dt_bias,
    void* base_conv_state, const void* base_ssm_state, void* conv_ring,
    void* deltalog_k, void* deltalog_delta, void* deltalog_g,
    const int32_t* d_log_len, const int32_t* d_slots, const int32_t* d_parent_idx,
    void* out, int32_t bsz, int32_t seqlen, int32_t kh, int32_t vh,
    int32_t dk, int32_t dv, int32_t max_slots, int32_t window_w, int32_t layer_idx,
    es_stream_t stream) {
    (void)qkv; (void)a_proj; (void)b_proj; (void)conv_w; (void)conv_b; (void)a_log; (void)dt_bias;
    (void)base_conv_state; (void)base_ssm_state; (void)conv_ring;
    (void)deltalog_k; (void)deltalog_delta; (void)deltalog_g;
    (void)d_log_len; (void)d_slots; (void)d_parent_idx; (void)out;
    (void)bsz; (void)seqlen; (void)kh; (void)vh; (void)dk; (void)dv;
    (void)max_slots; (void)window_w; (void)layer_idx; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_deltalog_flush_all_f16state(
    void* base_conv_state, void* base_ssm_state, const void* conv_ring,
    const void* deltalog_k, const void* deltalog_delta, const void* deltalog_g,
    int32_t* d_log_len, int32_t target_slot, int32_t max_slots,
    int32_t num_gdn_layers, int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t window_w, es_stream_t stream) {
    (void)base_conv_state; (void)base_ssm_state; (void)conv_ring;
    (void)deltalog_k; (void)deltalog_delta; (void)deltalog_g;
    (void)d_log_len; (void)target_slot; (void)max_slots; (void)num_gdn_layers;
    (void)kh; (void)vh; (void)dk; (void)dv; (void)window_w; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_deltalog_flush_all_f32(
    void* base_conv_state, void* base_ssm_state, const void* conv_ring,
    const void* deltalog_k, const void* deltalog_delta, const void* deltalog_g,
    int32_t* d_log_len, int32_t target_slot, int32_t max_slots,
    int32_t num_gdn_layers, int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t window_w, es_stream_t stream) {
    (void)base_conv_state; (void)base_ssm_state; (void)conv_ring;
    (void)deltalog_k; (void)deltalog_delta; (void)deltalog_g;
    (void)d_log_len; (void)target_slot; (void)max_slots; (void)num_gdn_layers;
    (void)kh; (void)vh; (void)dk; (void)dv; (void)window_w; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_mtp_build_block_prototypes_exl3_f16(
    const void* trellis, const void* suh, const void* svh,
    void* block_proto_f16, int32_t k, int32_t n, int32_t bpw, int32_t cb,
    es_stream_t stream) {
    (void)trellis; (void)suh; (void)svh; (void)block_proto_f16;
    (void)k; (void)n; (void)bpw; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_mtp_select_hot_blocks_f16(
    const void* x_f16, const void* block_proto_f16,
    const uint16_t* pinned_blocks, int32_t num_pinned,
    uint16_t* out_hot_blocks, int32_t num_hot_blocks,
    int32_t nb, int32_t hidden_dim, es_stream_t stream) {
    (void)x_f16; (void)block_proto_f16; (void)pinned_blocks; (void)num_pinned;
    (void)out_hot_blocks; (void)num_hot_blocks; (void)nb; (void)hidden_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_seal_page_kvarn(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16, void* k_std_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream) {
    (void)sealkv_fp16; (void)page_fp16_slot; (void)k_nvfp4; (void)k_scales_e4m3;
    (void)k_mean_fp16; (void)k_std_fp16; (void)v_nvfp4; (void)v_scales_e4m3;
    (void)num_pages; (void)page_size; (void)num_kv_heads; (void)head_dim;
    (void)d_page_ids; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_dequant_kv_layer_f16_kvarn(
    const void* k_nvfp4, const void* k_scales,
    const void* k_mean_fp16, const void* k_std_fp16,
    const void* v_nvfp4, const void* v_scales,
    const void* k_fp16_ring, const void* v_fp16_ring,
    const int32_t* d_block_table, const int32_t* d_page_fp16_slot,
    void* k_flat_f16, void* v_flat_f16,
    int32_t kv_len, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t tail_pages, es_stream_t stream) {
    (void)k_nvfp4; (void)k_scales; (void)k_mean_fp16; (void)k_std_fp16;
    (void)v_nvfp4; (void)v_scales; (void)k_fp16_ring; (void)v_fp16_ring;
    (void)d_block_table; (void)d_page_fp16_slot; (void)k_flat_f16; (void)v_flat_f16;
    (void)kv_len; (void)num_kv_heads; (void)head_dim; (void)page_size; (void)tail_pages; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

void es_set_prefill_nvfp4_enabled(int32_t enabled) { (void)enabled; }
int32_t es_get_prefill_nvfp4_enabled(void) { return 0; }

es_status_t es_moe_spec_budget_f32(
    int32_t* expert_ids, float* expert_weights,
    int32_t rows, int32_t stride, int32_t top_k,
    int32_t num_experts, int32_t budget_b, es_stream_t stream) {
    (void)expert_ids; (void)expert_weights; (void)rows; (void)stride;
    (void)top_k; (void)num_experts; (void)budget_b; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_paged_attn_decode_tree(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices,
    int32_t top_k, int32_t rows, const uint16_t* d_tree_mask, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16; (void)page_fp16_slot;
    (void)desc; (void)out; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)d_topk_indices; (void)top_k; (void)rows;
    (void)d_tree_mask; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_compact_accepted_path(
    void* k_nvfp4, void* k_scales_e4m3, void* v_nvfp4, void* v_scales_e4m3,
    void* sealkv_fp16, const int32_t* page_fp16_slot, const int32_t* d_block_table,
    const int32_t* d_accept_path, int32_t base_kv, int32_t keep_n, int32_t kv_num_layers,
    int64_t layer_k_stride, int64_t layer_ks_stride, int64_t layer_v_stride,
    int64_t layer_vs_stride, int64_t layer_sk_stride, int32_t max_seq_pages,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream) {
    (void)k_nvfp4; (void)k_scales_e4m3; (void)v_nvfp4; (void)v_scales_e4m3;
    (void)sealkv_fp16; (void)page_fp16_slot; (void)d_block_table; (void)d_accept_path;
    (void)base_kv; (void)keep_n; (void)kv_num_layers; (void)layer_k_stride;
    (void)layer_ks_stride; (void)layer_v_stride; (void)layer_vs_stride; (void)layer_sk_stride;
    (void)max_seq_pages; (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_inject_verify_tree_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t conv_k,
    int32_t dilation, int32_t max_slots, float eps, const int32_t* d_parent_idx,
    es_stream_t stream) {
    (void)streams_f32; (void)key_f16; (void)val_f16; (void)norm_key_w; (void)norm_query_w;
    (void)norm_conv_w; (void)conv1d_w; (void)conv_state; (void)d_slots; (void)rows;
    (void)hidden_dim; (void)hc_mult; (void)conv_k; (void)dilation; (void)max_slots;
    (void)eps; (void)d_parent_idx; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_commit_verify_path_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    const int32_t* d_accept_path, int32_t keep_n, int32_t conv_win,
    int32_t hc_hidden, es_stream_t stream) {
    (void)conv_state_dev; (void)stage_conv_state_dev; (void)d_accept_path;
    (void)keep_n; (void)conv_win; (void)hc_hidden; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_flash_attn_prefill_triangle_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    int32_t sink_tokens, int32_t window_tokens, int32_t last_full_tokens, es_stream_t stream) {
    (void)q_f16; (void)k_flat_f16; (void)v_flat_f16; (void)out_f16;
    (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)causal_offset;
    (void)sink_tokens; (void)window_tokens; (void)last_full_tokens; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_flash_attn_prefill_scored_f16(
    const void* q_f16, const void* k_flat_f16, const void* v_flat_f16, void* out_f16,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal_offset,
    float* d_block_scores, es_stream_t stream) {
    (void)q_f16; (void)k_flat_f16; (void)v_flat_f16; (void)out_f16;
    (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)causal_offset; (void)d_block_scores; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_uniprefill_select_and_compact_f32(
    const float* d_block_scores, float* streams_f32, int32_t* d_positions,
    int32_t* h_out_kept_rows, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t block_size, int32_t sink_blocks, int32_t tail_blocks,
    float keep_ratio, es_stream_t stream) {
    (void)d_block_scores; (void)streams_f32; (void)d_positions; (void)h_out_kept_rows;
    (void)rows; (void)hidden_dim; (void)hc_mult; (void)block_size;
    (void)sink_blocks; (void)tail_blocks; (void)keep_ratio; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_append_nvfp4_indexed(
    const void* k_new, const void* v_new, void* k_nvfp4, void* k_scales_e4m3,
    const void* k_mean_fp16, void* v_nvfp4, void* v_scales_e4m3,
    const EsGraphDesc* desc, const int32_t* d_positions,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream) {
    (void)k_new; (void)v_new; (void)k_nvfp4; (void)k_scales_e4m3;
    (void)k_mean_fp16; (void)v_nvfp4; (void)v_scales_e4m3; (void)desc;
    (void)d_positions; (void)num_kv_heads; (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_state_quant_i8(
    const float* ssm_f32, int8_t* ssm_i8, float* ssm_scales,
    int64_t num_rows, int32_t dv, es_stream_t stream) {
    (void)ssm_f32; (void)ssm_i8; (void)ssm_scales; (void)num_rows; (void)dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_state_dequant_i8(
    const int8_t* ssm_i8, const float* ssm_scales, float* ssm_f32,
    int64_t num_rows, int32_t dv, es_stream_t stream) {
    (void)ssm_i8; (void)ssm_scales; (void)ssm_f32; (void)num_rows; (void)dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_v2_int8state(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, int8_t* base_ssm_i8, float* base_ssm_scales,
    void* stage_conv_state, int8_t* stage_ssm_i8, float* stage_ssm_scales,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b; (void)base_conv_state; (void)base_ssm_i8;
    (void)base_ssm_scales; (void)stage_conv_state; (void)stage_ssm_i8; (void)stage_ssm_scales;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias; (void)d_slots; (void)out;
    (void)bsz; (void)seqlen; (void)num_k_heads; (void)head_k_dim; (void)num_v_heads;
    (void)head_v_dim; (void)num_gdn_layers; (void)slots; (void)group_factor;
    (void)layer_idx; (void)staged_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_build_draft_lm_head_32k_exl3(
    const void* trellis, const void* suh, const void* svh,
    int8_t* out_w_i8, void* out_scales_f16, int32_t* out_token_ids,
    int32_t k, int32_t n, int32_t bpw, int32_t cb, int32_t draft_vocab_n,
    es_stream_t stream) {
    (void)trellis; (void)suh; (void)svh; (void)out_w_i8; (void)out_scales_f16;
    (void)out_token_ids; (void)k; (void)n; (void)bpw; (void)cb; (void)draft_vocab_n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}


es_status_t es_draft_lm_head_32k_argmax_v2(
    const void* x_f16, const int8_t* draft_w_i8, const void* draft_scales_f16,
    const int32_t* draft_token_ids, int32_t draft_vocab_n,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    const int32_t* d_supp_blocks, const int32_t* d_num_supp_blocks,
    int32_t k, int32_t n, int32_t bpw, int32_t cb,
    int32_t* d_out_token, es_stream_t stream) {
    (void)x_f16; (void)draft_w_i8; (void)draft_scales_f16; (void)draft_token_ids;
    (void)draft_vocab_n; (void)full_trellis; (void)full_suh; (void)full_svh;
    (void)d_supp_blocks; (void)d_num_supp_blocks; (void)k; (void)n; (void)bpw; (void)cb;
    (void)d_out_token; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_build_lm_head_screen_4bit_exl3(
    const void* trellis, const void* suh, const void* svh,
    uint8_t* out_hi_nibbles, void* out_scales_f16,
    int32_t k, int32_t n, int32_t bpw, int32_t cb, es_stream_t stream) {
    (void)trellis; (void)suh; (void)svh; (void)out_hi_nibbles; (void)out_scales_f16;
    (void)k; (void)n; (void)bpw; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lm_head_screen_argmax_f16(
    const void* x_f16, const uint8_t* hi_nibbles, const void* scales_f16,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    int32_t k, int32_t n, int32_t bpw, int32_t cb,
    int32_t* d_out_token, es_stream_t stream) {
    (void)x_f16; (void)hi_nibbles; (void)scales_f16; (void)full_trellis;
    (void)full_suh; (void)full_svh; (void)k; (void)n; (void)bpw; (void)cb;
    (void)d_out_token; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lm_head_screen_argmax_f16_rows(
    const void* x_f16, const uint8_t* hi_nibbles, const void* scales_f16,
    const void* full_trellis, const void* full_suh, const void* full_svh,
    int32_t rows, int32_t k, int32_t n, int32_t bpw, int32_t cb,
    int32_t* d_out_tokens, es_stream_t stream) {
    (void)x_f16; (void)hi_nibbles; (void)scales_f16; (void)full_trellis;
    (void)full_suh; (void)full_svh; (void)rows; (void)k; (void)n; (void)bpw;
    (void)cb; (void)d_out_tokens; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

void es_set_moe_ballot_verify_enabled(int32_t enabled) { (void)enabled; }
int32_t es_get_moe_ballot_verify_enabled(void) { return 0; }

es_status_t es_sample_top_k_p_raw_f16(
    const void* logits_f16, int32_t vocab_size,
    float temperature, int32_t top_k, float top_p, uint64_t rng_seed,
    int32_t* d_out_token, es_stream_t stream) {
    (void)logits_f16; (void)vocab_size; (void)temperature; (void)top_k;
    (void)top_p; (void)rng_seed; (void)d_out_token; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_argmax_f16_rows(
    const void* logits_f16, int32_t* d_out_tokens,
    int32_t rows, int32_t vocab_size, es_stream_t stream) {
    (void)logits_f16; (void)d_out_tokens; (void)rows; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_stage_and_pool_v2(
    const void* k_new, void* k_pooled_minmax, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t bsz, int32_t new_tokens, int32_t max_blocks,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream) {
    (void)k_new; (void)k_pooled_minmax; (void)d_seqlens; (void)d_slots;
    (void)bsz; (void)new_tokens; (void)max_blocks; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_topk_v3(
    const void* q_f16, const void* k_minmax_f16, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t* d_topk_indices, int32_t bsz, int32_t max_blocks,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t topk_n, es_stream_t stream) {
    (void)q_f16; (void)k_minmax_f16; (void)d_seqlens; (void)d_slots;
    (void)d_topk_indices; (void)bsz; (void)max_blocks; (void)num_q_heads;
    (void)num_kv_heads; (void)head_dim; (void)page_size; (void)topk_n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_tail_append_f16(
    const void* k_new, const void* v_new, void* k_fine_ring, void* v_fine_ring,
    const int32_t* d_positions, int32_t rows, int32_t tail_cap,
    int32_t num_kv_heads, int32_t head_dim, es_stream_t stream) {
    (void)k_new; (void)v_new; (void)k_fine_ring; (void)v_fine_ring;
    (void)d_positions; (void)rows; (void)tail_cap; (void)num_kv_heads;
    (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_select_pages_f16(
    const void* q_f16, const void* k_coarse_f16, const int32_t* d_seqlens,
    int32_t* d_topk_pages, int32_t coarse_len, int32_t chunk_size, int32_t page_size,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t topk_pages, es_stream_t stream) {
    (void)q_f16; (void)k_coarse_f16; (void)d_seqlens; (void)d_topk_pages;
    (void)coarse_len; (void)chunk_size; (void)page_size; (void)num_q_heads;
    (void)num_kv_heads; (void)head_dim; (void)topk_pages; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_v2_pack_int8_ef_from_f16(
    const void* ssm_f16, int8_t* ssm_i8, float* ssm_scales, uint8_t* ssm_err_i4,
    int64_t num_rows, int32_t dv, es_stream_t stream) {
    (void)ssm_f16; (void)ssm_i8; (void)ssm_scales; (void)ssm_err_i4;
    (void)num_rows; (void)dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_v2_unpack_int8_ef_to_f16(
    const int8_t* ssm_i8, const float* ssm_scales, const uint8_t* ssm_err_i4,
    void* ssm_f16, int64_t num_rows, int32_t dv, es_stream_t stream) {
    (void)ssm_i8; (void)ssm_scales; (void)ssm_err_i4; (void)ssm_f16;
    (void)num_rows; (void)dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_v2_decode_int8_ef_f16(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, int8_t* base_ssm_i8, float* base_ssm_scales, uint8_t* base_ssm_err_i4,
    void* stage_conv_state, int8_t* stage_ssm_i8, float* stage_ssm_scales, uint8_t* stage_ssm_err_i4,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_i8; (void)base_ssm_scales; (void)base_ssm_err_i4;
    (void)stage_conv_state; (void)stage_ssm_i8; (void)stage_ssm_scales; (void)stage_ssm_err_i4;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias; (void)d_slots; (void)out;
    (void)bsz; (void)seqlen; (void)num_k_heads; (void)head_k_dim; (void)num_v_heads;
    (void)head_v_dim; (void)num_gdn_layers; (void)slots; (void)group_factor;
    (void)layer_idx; (void)staged_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_suffix_replay_f16(
    const void* q_anchors, const void* k_anchors, const void* v_anchors,
    const float* alpha_anchors, const float* beta_anchors,
    void* state_out_f16, int n_anchors, int nh_v, int nh_k, int dk, int dv,
    es_stream_t stream) {
    (void)q_anchors; (void)k_anchors; (void)v_anchors; (void)alpha_anchors;
    (void)beta_anchors; (void)state_out_f16; (void)n_anchors; (void)nh_v;
    (void)nh_k; (void)dk; (void)dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_unwrite_track_delta_f16(
    void* u_buf_f32, const void* k_f16, float alpha, float beta,
    int nh_v, int nh_k, int dk, int rank, es_stream_t stream) {
    (void)u_buf_f32; (void)k_f16; (void)alpha; (void)beta;
    (void)nh_v; (void)nh_k; (void)dk; (void)rank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_unwrite_apply_f16(
    void* state_f16, const void* u_buf_f32, const void* v_buf_f32,
    int nh_v, int dk, int dv, int rank, es_stream_t stream) {
    (void)state_f16; (void)u_buf_f32; (void)v_buf_f32;
    (void)nh_v; (void)dk; (void)dv; (void)rank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

void es_set_nvfp4_4over6_enabled(int en) { (void)en; }
int es_get_nvfp4_4over6_enabled(void) { return 0; }
void es_set_moe_lda_enabled(int en) { (void)en; }
int es_get_moe_lda_enabled(void) { return 0; }

int es_hydragen_shared_prefix_qsa_f16(
    const void* q_f16, const void* k_nvfp4, const void* k_scales, const void* k_mean,
    const void* v_nvfp4, const void* v_scales, const void* sealkv_fp16, const int32_t* page_fp16_slot,
    const int32_t* shared_page_ids, int n_shared_pages, int shared_len, int B, int num_q_heads,
    int num_kv_heads, int head_dim, int page_size, float scale, void* o_prefix_f16,
    float* lse_prefix_f32, es_stream_t stream) {
    (void)q_f16; (void)k_nvfp4; (void)k_scales; (void)k_mean; (void)v_nvfp4;
    (void)v_scales; (void)sealkv_fp16; (void)page_fp16_slot; (void)shared_page_ids;
    (void)n_shared_pages; (void)shared_len; (void)B; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)page_size; (void)scale; (void)o_prefix_f16; (void)lse_prefix_f32;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_hydragen_merge_prefix_suffix_f16(
    const void* o_pfx_f16, const float* lse_pfx, const void* o_sfx_f16, const float* lse_sfx,
    void* o_out_f16, int B, int num_q_heads, int head_dim, es_stream_t stream) {
    (void)o_pfx_f16; (void)lse_pfx; (void)o_sfx_f16; (void)lse_sfx;
    (void)o_out_f16; (void)B; (void)num_q_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_relaxkv_rerope_k_f16(
    const void* k_in_f16, void* k_out_f16, int num_tokens, int num_kv_heads,
    int head_dim, int rot_dim, int delta_pos, float rope_theta, float yarn_mscale,
    es_stream_t stream) {
    (void)k_in_f16; (void)k_out_f16; (void)num_tokens; (void)num_kv_heads;
    (void)head_dim; (void)rot_dim; (void)delta_pos; (void)rope_theta;
    (void)yarn_mscale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_specache_pack_k_2bit(
    const void* k_page_mean_f16, uint8_t* out_codes_2bit, void* out_scale_zero_f16,
    int num_pages, int num_kv_heads, int head_dim, es_stream_t stream) {
    (void)k_page_mean_f16; (void)out_codes_2bit; (void)out_scale_zero_f16;
    (void)num_pages; (void)num_kv_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_specache_score_pages_2bit(
    const void* q_f16, const uint8_t* codes_2bit, const void* scale_zero_f16,
    float* out_scores_f32, int num_pages, int num_q_heads, int num_kv_heads,
    int head_dim, es_stream_t stream) {
    (void)q_f16; (void)codes_2bit; (void)scale_zero_f16; (void)out_scores_f32;
    (void)num_pages; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_pillar_accumulate_scores_f16(
    const float* verify_page_scores, float* ema_page_scores, int num_pages,
    float ema_decay, es_stream_t stream) {
    (void)verify_page_scores; (void)ema_page_scores; (void)num_pages;
    (void)ema_decay; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_pillar_select_topk_pages(
    const float* ema_page_scores, int32_t* out_page_indices, int num_pages,
    int top_k, int sink_pages, int recent_pages, es_stream_t stream) {
    (void)ema_page_scores; (void)out_page_indices; (void)num_pages;
    (void)top_k; (void)sink_pages; (void)recent_pages; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_apply_logit_bias_f32(
    float* logits, const int32_t* d_ids, const float* d_deltas,
    int32_t n, int32_t vocab_size, es_stream_t stream) {
    (void)logits; (void)d_ids; (void)d_deltas;
    (void)n; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_state_i8_dequant_f16(
    const int8_t* ssm_i8, const void* ssm_scales, void* ssm_f16_out,
    int32_t num_rows, int32_t dv, es_stream_t stream) {
    (void)ssm_i8; (void)ssm_scales; (void)ssm_f16_out;
    (void)num_rows; (void)dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_is_unified_memory(void) {
    return 0;
}

int es_eg2_gemm_f32(
    const float* x, const float* w, float* y,
    int rows, int in_dim, int out_dim, es_stream_t stream) {
    (void)x; (void)w; (void)y;
    (void)rows; (void)in_dim; (void)out_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_rmsnorm_f32(
    const float* x, const float* w, float* out,
    int rows, int dim, float eps, es_stream_t stream) {
    (void)x; (void)w; (void)out;
    (void)rows; (void)dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_rmsnorm_res_scale_f32(
    const float* x, const float* w, float* residual,
    int rows, int dim, float eps, float layer_scale, es_stream_t stream) {
    (void)x; (void)w; (void)residual;
    (void)rows; (void)dim; (void)eps; (void)layer_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_rope_f32(
    float* vec, int seq_len, int n_heads, int head_dim,
    float theta, es_stream_t stream) {
    (void)vec; (void)seq_len; (void)n_heads; (void)head_dim;
    (void)theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_geglu_tanh_f32(
    const float* gate, const float* up, float* out,
    int n, es_stream_t stream) {
    (void)gate; (void)up; (void)out; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_attn_bidir_f32(
    const float* Q, const float* K, const float* V,
    const uint8_t* mask, float* O,
    int seq_len, int n_heads, int n_kv_heads, int head_dim,
    int window_size, float scale, es_stream_t stream) {
    (void)Q; (void)K; (void)V; (void)mask; (void)O;
    (void)seq_len; (void)n_heads; (void)n_kv_heads; (void)head_dim;
    (void)window_size; (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_mean_pool_l2_f32(
    const float* hidden, const uint8_t* mask, const float* proj_w,
    float* out, int seq_len, int hidden_dim, int out_dim, es_stream_t stream) {
    (void)hidden; (void)mask; (void)proj_w; (void)out;
    (void)seq_len; (void)hidden_dim; (void)out_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_eg2_dequant_exl3_had_f32(
    const uint32_t* trellis, const void* suh, const void* svh,
    float* w_out_f32, int32_t k_dim, int32_t n_dim, int32_t bpw, int32_t cb,
    es_stream_t stream) {
    (void)trellis; (void)suh; (void)svh; (void)w_out_f32;
    (void)k_dim; (void)n_dim; (void)bpw; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

void es_set_sealkv_max_splits(int32_t max_splits) {
    (void)max_splits;
}


es_status_t es_async_attn_shift_prefill_f16(
    const void* in_f16, void* out_f16, int32_t rows, int32_t hidden_dim,
    int32_t shift_n, es_stream_t stream) {
    (void)in_f16; (void)out_f16; (void)rows; (void)hidden_dim;
    (void)shift_n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_layernorm_f16(
    void* dst_f16, const void* src_f16, const void* w_f16, const void* b_f16,
    int rows, int dim, float eps, void* stream) {
    (void)dst_f16; (void)src_f16; (void)w_f16; (void)b_f16;
    (void)rows; (void)dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_add_bias_f16(
    void* dst_f16, const void* bias_f16, int rows, int dim, void* stream) {
    (void)dst_f16; (void)bias_f16; (void)rows; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_add_residual_f16(
    void* dst_f16, const void* add_f16, int n, void* stream) {
    (void)dst_f16; (void)add_f16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_gelu_tanh_f16(
    void* dst_f16, const void* src_f16, int n, void* stream) {
    (void)dst_f16; (void)src_f16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_rope_2d_f16(
    void* q_f16, void* k_f16, const void* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, void* stream) {
    (void)q_f16; (void)k_f16; (void)inv_freq_f32;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_sdpa_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    int seq_len, int num_heads, int head_dim, void* stream) {
    (void)out_f16; (void)q_f16; (void)k_f16; (void)v_f16;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_bf16_to_f16(
    void* dst_f16, const void* src_bf16, int n, void* stream) {
    (void)dst_f16; (void)src_bf16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_split_qkv_f16(
    void* q_f16, void* k_f16, void* v_f16, const void* qkv_f16,
    int seq_len, int hidden_size, void* stream) {
    (void)q_f16; (void)k_f16; (void)v_f16; (void)qkv_f16;
    (void)seq_len; (void)hidden_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_rope_mrope_3d_yarn_f16(
    void* q_f16, void* k_f16,
    const int* pos_t, const int* pos_h, const int* pos_w,
    int n_toks, int n_q_heads, int n_kv_heads, int head_dim, int rot_dim,
    int sec_t, int sec_h, int sec_w, float rope_theta, float yarn_factor,
    float yarn_attn_factor, float beta_fast, float beta_slow, int orig_max_pos,
    void* stream) {
    (void)q_f16; (void)k_f16; (void)pos_t; (void)pos_h; (void)pos_w;
    (void)n_toks; (void)n_q_heads; (void)n_kv_heads; (void)head_dim; (void)rot_dim;
    (void)sec_t; (void)sec_h; (void)sec_w; (void)rope_theta; (void)yarn_factor;
    (void)yarn_attn_factor; (void)beta_fast; (void)beta_slow; (void)orig_max_pos;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_qsa_indexer_compress_4tok_f16(
    void* dst_blocks_f16, const void* src_keys_f16,
    int num_tokens, int n_heads, int head_dim, int compress_ratio,
    void* stream) {
    (void)dst_blocks_f16; (void)src_keys_f16;
    (void)num_tokens; (void)n_heads; (void)head_dim; (void)compress_ratio;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_qsa_indexer_score_topk_f16(
    int* out_block_ids, float* out_scores, int* hot_page_recency,
    const void* q_idx_f16, const void* k_blocks_f16, const void* head_weights_f16,
    int num_blocks, int n_heads, int head_dim, int top_k,
    int page_blocks, int token_pos, void* stream) {
    (void)out_block_ids; (void)out_scores; (void)hot_page_recency;
    (void)q_idx_f16; (void)k_blocks_f16; (void)head_weights_f16;
    (void)num_blocks; (void)n_heads; (void)head_dim; (void)top_k;
    (void)page_blocks; (void)token_pos; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_vision_resize_norm_patchify_f16(
    void* dst_patches_f16, const unsigned char* src_rgb_u8,
    int src_h, int src_w, int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2,
    void* stream) {
    (void)dst_patches_f16; (void)src_rgb_u8;
    (void)src_h; (void)src_w; (void)dst_h; (void)dst_w;
    (void)patch_size; (void)merge_size; (void)temporal_patch_size;
    (void)mean0; (void)mean1; (void)mean2;
    (void)inv_std0; (void)inv_std1; (void)inv_std2;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

/* ============================================================================
 * Extended CUDA Kernel CPU Stubs (39 entry points)
 * ============================================================================ */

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

es_status_t es_fp8_w8a8_warmup_cache(es_stream_t stream) {
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_fp8_w8a8_linear_f16(
    const uint8_t* a_e4m3, const uint8_t* b_e4m3,
    float scale_a, float scale_b, const void* epilogue_aux_f16, void* out_f16,
    int32_t M, int32_t N, int32_t K,
    int32_t epilogue_mode, int32_t a8_min_tokens, es_stream_t stream) {
    (void)a_e4m3; (void)b_e4m3; (void)scale_a; (void)scale_b;
    (void)epilogue_aux_f16; (void)out_f16;
    (void)M; (void)N; (void)K;
    (void)epilogue_mode; (void)a8_min_tokens; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_splitk_det_f16(
    const void* x_f16, const void* w_f16, void* y_f16, float* splitk_partials_f32,
    int32_t M, int32_t N, int32_t K, int32_t split_k, int32_t l2_cold_hint,
    es_stream_t stream) {
    (void)x_f16; (void)w_f16; (void)y_f16; (void)splitk_partials_f32;
    (void)M; (void)N; (void)K; (void)split_k; (void)l2_cold_hint;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exl3_tall_m_relu2_f16(
    const void* x_f16, const uint32_t* trellis_w,
    const void* suh_f16, const void* svh_f16, void* y_f16,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits, int32_t cb, int32_t apply_relu2, int32_t mode3_fp32_accum,
    es_stream_t stream) {
    (void)x_f16; (void)trellis_w; (void)suh_f16; (void)svh_f16; (void)y_f16;
    (void)rows; (void)k_dim; (void)n_dim;
    (void)bits; (void)cb; (void)apply_relu2; (void)mode3_fp32_accum;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cluster_rmsnorm_mix_f16(
    const void* x_f16, const void* residual_f16, const void* weight_f16, void* out_f16,
    int32_t rows, int32_t hidden_dim, float eps, es_stream_t stream) {
    (void)x_f16; (void)residual_f16; (void)weight_f16; (void)out_f16;
    (void)rows; (void)hidden_dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lmhead_nvfp4_fused_mask_top32(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_gs,
    const uint8_t* w_q, const uint8_t* w_sf, float w_gs,
    const uint32_t* grammar_mask, float* out_top32_vals, int32_t* out_top32_ids,
    float* scratch_vals, int32_t* scratch_ids,
    int B, int V, int K, int num_chunks, es_stream_t stream) {
    (void)x_q; (void)x_sf; (void)x_gs; (void)w_q; (void)w_sf; (void)w_gs;
    (void)grammar_mask; (void)out_top32_vals; (void)out_top32_ids;
    (void)scratch_vals; (void)scratch_ids;
    (void)B; (void)V; (void)K; (void)num_chunks; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lmhead_cluster_major_readout_f16(
    const void* x_f16, const void* centroids_f16,
    const int32_t* cluster_offsets, const int32_t* cluster_tok_ids,
    const void* w_clustered_f16, const uint32_t* grammar_mask,
    float* out_vals, int32_t* out_ids,
    int B, int V, int K, int num_clusters, int top_clusters, int top_k,
    es_stream_t stream) {
    (void)x_f16; (void)centroids_f16; (void)cluster_offsets; (void)cluster_tok_ids;
    (void)w_clustered_f16; (void)grammar_mask; (void)out_vals; (void)out_ids;
    (void)B; (void)V; (void)K; (void)num_clusters; (void)top_clusters; (void)top_k;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_split_vocab_gumbel_sample_f32(
    const float* logits, const uint32_t* grammar_mask,
    int32_t* out_token_ids, double* out_scores,
    void* scratch_buf, size_t scratch_bytes,
    int B, int V, float temperature, int top_k, float top_p,
    uint64_t seed, const uint64_t* seq_ids, const uint64_t* token_positions,
    es_stream_t stream) {
    (void)logits; (void)grammar_mask; (void)out_token_ids; (void)out_scores;
    (void)scratch_buf; (void)scratch_bytes;
    (void)B; (void)V; (void)temperature; (void)top_k; (void)top_p;
    (void)seed; (void)seq_ids; (void)token_positions; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sparse_subvocab_residual_sample_f32(
    const float* p_sub, const float* q_sub, const int32_t* sub_to_full,
    int32_t* out_full_ids, float* out_residual_mass,
    int B, int M, uint64_t seed,
    const uint64_t* seq_ids, const uint64_t* token_positions,
    es_stream_t stream) {
    (void)p_sub; (void)q_sub; (void)sub_to_full;
    (void)out_full_ids; (void)out_residual_mass;
    (void)B; (void)M; (void)seed; (void)seq_ids; (void)token_positions;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cpu_simd16_argmax_f32(
    const float* logits, int V, int32_t* out_id, float* out_val) {
    if (!logits || V <= 0 || !out_id) return ES_ERR_INVALID_ARG;
    int32_t best_id = 0;
    float best_v = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_id = i;
        }
    }
    *out_id = best_id;
    if (out_val) *out_val = best_v;
    return ES_OK;
}

es_status_t es_cpu_exact_nucleus_f32(
    const float* logits, int V, float temperature, int top_k,
    float top_p, float min_p, double u01, int32_t* out_id, double* out_prob) {
    (void)temperature; (void)top_k; (void)top_p; (void)min_p; (void)u01;
    if (!logits || V <= 0 || !out_id) return ES_ERR_INVALID_ARG;
    float best_v = 0.0f;
    es_status_t st = es_cpu_simd16_argmax_f32(logits, V, out_id, &best_v);
    if (st == ES_OK && out_prob) *out_prob = 1.0;
    return st;
}

es_status_t es_graph_switch_verify_create(
    void** out_handle, int32_t* d_width, int32_t* d_packet_tokens,
    float* d_out_scores, int32_t* d_executed_width) {
    (void)out_handle; (void)d_width; (void)d_packet_tokens;
    (void)d_out_scores; (void)d_executed_width;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_switch_verify_launch(
    void* handle, const es_verify_packet_t* host_pinned_packet, es_stream_t stream) {
    (void)handle; (void)host_pinned_packet; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_switch_verify_destroy(void* handle) {
    (void)handle;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_three_stream_overlap_step(
    float* d_main, float* d_aux, float* d_bg, float* d_out, int n,
    es_stream_t main_stream, es_stream_t aux_stream, es_stream_t bg_stream) {
    (void)d_main; (void)d_aux; (void)d_bg; (void)d_out; (void)n;
    (void)main_stream; (void)aux_stream; (void)bg_stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_stream_write_value32_dma(
    uint32_t* host_mapped_flag, uint32_t value,
    int32_t* out_used_driver_memop, es_stream_t stream) {
    (void)host_mapped_flag; (void)value; (void)out_used_driver_memop; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_cost_probe_us(
    void* handle, const es_verify_packet_t* host_pinned_packet, int iters,
    float* out_eager_us, float* out_graph_us, int32_t* out_recommend_graph,
    es_stream_t stream) {
    (void)handle; (void)host_pinned_packet; (void)iters;
    (void)out_eager_us; (void)out_graph_us; (void)out_recommend_graph; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_registry_select_profile(
    int32_t sm_major, int32_t sm_minor, int32_t sm_count,
    es_graph_registry_profile_t* out_profile) {
    if (!out_profile || sm_major <= 0 || sm_count <= 0) return ES_ERR_INVALID_ARG;
    out_profile->sm_arch = sm_major * 10 + sm_minor;
    out_profile->max_graph_batch = (sm_major >= 12) ? 64 : 32;
    out_profile->supports_pdl = (sm_major >= 9) ? 1 : 0;
    out_profile->supports_cond_switch = 1;
    out_profile->verify_buckets[0] = 2;
    out_profile->verify_buckets[1] = 4;
    out_profile->verify_buckets[2] = 8;
    out_profile->l2_persist_mib = (sm_major >= 12) ? ((sm_count >= 180) ? 32 : 24) : 16;
    return ES_OK;
}

es_status_t es_qsa_fused_prepare_ring_f16(
    const void* q_in_f16, const void* k_in_f16,
    const void* q_norm_w_f16, const void* k_norm_w_f16,
    const float* cos_table, const float* sin_table,
    void* q_out_f16, uint8_t* k_out_fp8, float* k_out_scales,
    void* raw_k_ring_f16, uint8_t* k_blocks_fp8, float* k_block_scales,
    int n_tok, int n_heads, int head_dim, int start_pos, float eps,
    es_stream_t stream) {
    (void)q_in_f16; (void)k_in_f16; (void)q_norm_w_f16; (void)k_norm_w_f16;
    (void)cos_table; (void)sin_table; (void)q_out_f16;
    (void)k_out_fp8; (void)k_out_scales; (void)raw_k_ring_f16;
    (void)k_blocks_fp8; (void)k_block_scales;
    (void)n_tok; (void)n_heads; (void)head_dim; (void)start_pos; (void)eps;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_ring_read_slot_f16(
    const void* raw_k_ring_f16, void* out_k_f16,
    int pos, int n_heads, int head_dim, es_stream_t stream) {
    (void)raw_k_ring_f16; (void)out_k_f16;
    (void)pos; (void)n_heads; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_indexer_bm32_fp8_topk(
    const void* q_idx_f16, const uint8_t* k_blk_fp8, const float* k_blk_scales,
    const void* head_weights_f16, int32_t* out_block_ids, float* out_scores,
    float* scratch_scores, void* scratch_meta, size_t scratch_meta_bytes,
    int num_blocks, int n_heads, int head_dim, int top_k, es_stream_t stream) {
    (void)q_idx_f16; (void)k_blk_fp8; (void)k_blk_scales; (void)head_weights_f16;
    (void)out_block_ids; (void)out_scores; (void)scratch_scores;
    (void)scratch_meta; (void)scratch_meta_bytes;
    (void)num_blocks; (void)n_heads; (void)head_dim; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_sparse_verify_splitk_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16,
    const int32_t* sel_blocks, void* out_f16,
    float* scratch_partial_o, float* scratch_partial_lse,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int top_k, int block_tokens, int num_splits, float sm_scale,
    es_stream_t stream) {
    (void)q_f16; (void)k_cache_f16; (void)v_cache_f16; (void)sel_blocks; (void)out_f16;
    (void)scratch_partial_o; (void)scratch_partial_lse;
    (void)M; (void)n_heads; (void)n_kv_heads; (void)head_dim;
    (void)top_k; (void)block_tokens; (void)num_splits; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_deferred_replay_flush_f32(
    float* S, const float* q_log, const float* k_log, const float* v_log,
    const float* g_log, const float* b_log, float* y_out,
    int n_accepted, int H, int Dk, int Dv, es_stream_t stream) {
    (void)S; (void)q_log; (void)k_log; (void)v_log;
    (void)g_log; (void)b_log; (void)y_out;
    (void)n_accepted; (void)H; (void)Dk; (void)Dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_tree_spec_conv_verify_f32(
    const float* x_tree, const float* conv_state, const float* conv_w,
    float* conv_out_tree, const float* S_root, float* S_tree,
    const float* q_tree, const float* k_tree, const float* v_tree,
    const float* g_tree, const float* b_tree, const int32_t* parent_idx,
    float* y_tree, int N, int C, int K, int H, int Dk, int Dv, es_stream_t stream) {
    (void)x_tree; (void)conv_state; (void)conv_w; (void)conv_out_tree;
    (void)S_root; (void)S_tree; (void)q_tree; (void)k_tree; (void)v_tree;
    (void)g_tree; (void)b_tree; (void)parent_idx; (void)y_tree;
    (void)N; (void)C; (void)K; (void)H; (void)Dk; (void)Dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_chunk32_bf16_splitk_wy_f32(
    float* S, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    const float* g_f32, const float* b_f32, float* y_out,
    int T, int H, int Dk, int Dv, es_stream_t stream) {
    (void)S; (void)q_bf16; (void)k_bf16; (void)v_bf16;
    (void)g_f32; (void)b_f32; (void)y_out;
    (void)T; (void)H; (void)Dk; (void)Dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_per_key_channel_decay_pdl_f32(
    float* S, const float* q, const float* k, const float* v,
    const float* g_kc, const float* beta, float* y_out,
    int H, int Dk, int Dv, es_stream_t stream) {
    (void)S; (void)q; (void)k; (void)v;
    (void)g_kc; (void)beta; (void)y_out;
    (void)H; (void)Dk; (void)Dv; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_sku_tuning_plan(
    int32_t sm_major, int32_t sm_minor, int32_t sm_count,
    int32_t seq_len, int32_t head_dim, es_kv_sku_tuning_plan_t* out_plan) {
    (void)sm_minor;
    if (!out_plan || sm_major <= 0 || sm_count <= 0 || seq_len <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t waves = sm_count * 4;
    out_plan->decode_wave_target = (waves > 192) ? waves : 192;
    out_plan->l2_arena_mib = (sm_major >= 12) ? ((sm_count >= 180) ? 32 : 24) : 16;
    out_plan->prompt_rows = (seq_len >= 4096) ? 128 : ((seq_len >= 512) ? 64 : 32);
    out_plan->swa_4warp_smem_bytes = 35584;
    out_plan->num_graph_buckets = 6;
    out_plan->graph_buckets[0] = 1;
    out_plan->graph_buckets[1] = 2;
    out_plan->graph_buckets[2] = 4;
    out_plan->graph_buckets[3] = 8;
    out_plan->graph_buckets[4] = 16;
    out_plan->graph_buckets[5] = 32;
    for (int i = 6; i < 10; ++i) out_plan->graph_buckets[i] = 0;
    return ES_OK;
}

es_status_t es_kv_swa_4warp_decode_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16, void* out_f16,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, int seq_len,
    int window_size, float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)k_cache_f16; (void)v_cache_f16; (void)out_f16;
    (void)B; (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)max_seq;
    (void)seq_len; (void)window_size; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_pthfa_int8_attn_f16(
    const void* q_f16, const int8_t* k_i8, const float* k_scale,
    const int8_t* v_i8, const float* v_scale, void* out_f16,
    int B, int seq_q, int seq_k, int n_heads, int n_kv_heads, int head_dim,
    int causal, int q_pos_offset, float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)k_i8; (void)k_scale; (void)v_i8; (void)v_scale; (void)out_f16;
    (void)B; (void)seq_q; (void)seq_k; (void)n_heads; (void)n_kv_heads; (void)head_dim;
    (void)causal; (void)q_pos_offset; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_swa_4warp_splitkv_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16, void* out_f16,
    float* scratch_partial_o, float* scratch_partial_lse,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, int seq_len,
    int window_size, int mode, int max_splits, float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)k_cache_f16; (void)v_cache_f16; (void)out_f16;
    (void)scratch_partial_o; (void)scratch_partial_lse;
    (void)B; (void)n_heads; (void)n_kv_heads; (void)head_dim; (void)max_seq; (void)seq_len;
    (void)window_size; (void)mode; (void)max_splits; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ncm_residual_vq_step_f16(
    const void* residual_in_f16, const void* codebook_f16,
    int32_t* out_codes, void* out_quantized_f16,
    int32_t num_pos, int32_t codebook_size, int32_t dim, es_stream_t stream) {
    (void)residual_in_f16; (void)codebook_f16; (void)out_codes; (void)out_quantized_f16;
    (void)num_pos; (void)codebook_size; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ncm_upsample_accum_f16(
    const void* coarse_f16, void* accum_f16, void* residual_inout_f16,
    int32_t coarse_len, int32_t target_len, int32_t dim, int32_t mode_linear, es_stream_t stream) {
    (void)coarse_f16; (void)accum_f16; (void)residual_inout_f16;
    (void)coarse_len; (void)target_len; (void)dim; (void)mode_linear; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_had128_tc_mma_f16(
    const void* x, void* y, const void* pre_scale, const void* post_scale,
    int32_t rows, int32_t cols, float scale, es_stream_t stream) {
    (void)x; (void)y; (void)pre_scale; (void)post_scale;
    (void)rows; (void)cols; (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exl3_pair_codebook_dequant_f16(
    const void* trellis_bytes, const void* scales_f16, void* out_f16,
    int32_t num_tiles, int32_t bits_x2, int32_t codebook_id, float global_scale, es_stream_t stream) {
    (void)trellis_bytes; (void)scales_f16; (void)out_f16;
    (void)num_tiles; (void)bits_x2; (void)codebook_id; (void)global_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lmhead_bitplane_prune_f16(
    const void* x_f16, const uint32_t* w_planes, const void* row_scales_f16,
    float* out_logits, int32_t* out_topk_ids, float* out_topk_vals, int32_t* out_survivor_count,
    int32_t vocab_size, int32_t k_dim, int32_t top_k, float softcap, es_stream_t stream) {
    (void)x_f16; (void)w_planes; (void)row_scales_f16;
    (void)out_logits; (void)out_topk_ids; (void)out_topk_vals; (void)out_survivor_count;
    (void)vocab_size; (void)k_dim; (void)top_k; (void)softcap; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_cptc10_encode_f16(
    const void* src_f16, uint8_t* out_codes, void* out_meta_f16,
    int32_t num_vecs, int32_t head_dim, es_stream_t stream) {
    (void)src_f16; (void)out_codes; (void)out_meta_f16;
    (void)num_vecs; (void)head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sealkv_cptc10_decode_attn_f16(
    const void* q_f16, const void* sink_k_f16, const void* sink_v_f16,
    const uint8_t* sealed_k_codes, const void* sealed_k_meta_f16,
    const uint8_t* sealed_v_codes, const void* sealed_v_meta_f16,
    const void* ring_k_f16, const void* ring_v_f16, void* out_f16,
    int32_t seq_len, int32_t sink_len, int32_t sealed_tokens,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)sink_k_f16; (void)sink_v_f16;
    (void)sealed_k_codes; (void)sealed_k_meta_f16;
    (void)sealed_v_codes; (void)sealed_v_meta_f16;
    (void)ring_k_f16; (void)ring_v_f16; (void)out_f16;
    (void)seq_len; (void)sink_len; (void)sealed_tokens;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_green_ctx_create_trio(
    int32_t transfer_sms, int32_t aux_sms, int32_t coscheduled_sm_count,
    void** out_compute_stream, void** out_transfer_stream, void** out_aux_stream,
    int32_t* out_active, int32_t* out_compute_sms, int32_t* out_transfer_sms, int32_t* out_aux_sms) {
    (void)transfer_sms; (void)aux_sms; (void)coscheduled_sm_count;
    (void)out_compute_stream; (void)out_transfer_stream; (void)out_aux_stream;
    (void)out_active; (void)out_compute_sms; (void)out_transfer_sms; (void)out_aux_sms;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_green_ctx_destroy_trio(
    void* compute_stream, void* transfer_stream, void* aux_stream) {
    (void)compute_stream; (void)transfer_stream; (void)aux_stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_graph_add_deps_flushed(
    void* graph, void* const* from_nodes, void* const* to_nodes,
    const int32_t* edge_types, int32_t num_deps, int32_t* out_flush_count) {
    (void)graph; (void)from_nodes; (void)to_nodes;
    (void)edge_types; (void)num_deps; (void)out_flush_count;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_state_lossless_encode_f32(
    const float* d_states, void* d_packets, uint32_t* d_packet_sizes,
    int32_t num_matrices, int32_t packet_stride_bytes, es_stream_t stream) {
    (void)d_states; (void)d_packets; (void)d_packet_sizes;
    (void)num_matrices; (void)packet_stride_bytes; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_state_lossless_decode_f32(
    const void* d_packets, float* d_states_out, int32_t* d_matrix_status,
    int32_t num_matrices, int32_t packet_stride_bytes, int32_t verify_crc_sync, es_stream_t stream) {
    (void)d_packets; (void)d_states_out; (void)d_matrix_status;
    (void)num_matrices; (void)packet_stride_bytes; (void)verify_crc_sync; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_gqa_splitkv_verify_f16(
    const void* q, const void* k_prefix, const void* v_prefix,
    const void* k_verify, const void* v_verify, const uint64_t* d_tree_mask,
    float* d_split_out, float* d_split_lse, void* out, float* out_lse,
    int32_t bsz, int32_t verify_len, int32_t prefix_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t num_prefix_splits, float sm_scale, es_stream_t stream) {
    (void)q; (void)k_prefix; (void)v_prefix; (void)k_verify; (void)v_verify;
    (void)d_tree_mask; (void)d_split_out; (void)d_split_lse; (void)out; (void)out_lse;
    (void)bsz; (void)verify_len; (void)prefix_len;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)num_prefix_splits; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_lse_compress_f16(
    const void* k_fine, const void* v_fine, const void* q_probe,
    void* k_coarse, void* v_coarse, float* log_m_eff_out,
    int32_t num_chunks, int32_t chunk_size, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)k_fine; (void)v_fine; (void)q_probe; (void)k_coarse; (void)v_coarse;
    (void)log_m_eff_out; (void)num_chunks; (void)chunk_size; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_lse_hier_attn_f16(
    const void* q, const void* k_fine, const void* v_fine,
    const void* k_coarse, const void* v_coarse, const float* coarse_log_m_eff,
    void* out, float* lse_out, int32_t rows, int32_t fine_len, int32_t coarse_len,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)q; (void)k_fine; (void)v_fine; (void)k_coarse; (void)v_coarse;
    (void)coarse_log_m_eff; (void)out; (void)lse_out; (void)rows; (void)fine_len;
    (void)coarse_len; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_photon_inclusion_exclusion_sub_f16(
    const void* q, void* o_total_io, float* lse_total_io,
    const void* k_coarse_sub, const void* v_coarse_sub, const float* log_m_eff_sub,
    const void* k_fine_add, const void* v_fine_add,
    int32_t rows, int32_t num_promoted, int32_t num_fine_add,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, es_stream_t stream) {
    (void)q; (void)o_total_io; (void)lse_total_io;
    (void)k_coarse_sub; (void)v_coarse_sub; (void)log_m_eff_sub;
    (void)k_fine_add; (void)v_fine_add; (void)rows; (void)num_promoted;
    (void)num_fine_add; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_subblock8_pool_f16(
    const void* k_in_f16, void* k_rope_out_f16, void* k_sub_f16_out, void* k_sub_fp8_out,
    const int32_t* pos_dev, int32_t pos_is_per_token, int32_t num_tokens,
    int32_t num_kv_heads, int32_t head_dim, int32_t rotary_dim,
    float rope_base_theta, es_stream_t stream) {
    (void)k_in_f16; (void)k_rope_out_f16; (void)k_sub_f16_out; (void)k_sub_fp8_out;
    (void)pos_dev; (void)pos_is_per_token; (void)num_tokens; (void)num_kv_heads;
    (void)head_dim; (void)rotary_dim; (void)rope_base_theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_qsa_subblock8_max_score_topk_f16(
    const void* q_f16, const void* k_sub_in, const int32_t* d_num_pages,
    float* page_scores_out, int32_t* topk_pages_out, int32_t* selected_k_out,
    int32_t bsz, int32_t max_pages, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t k_is_fp8, float sm_scale, float mass_thresh,
    int32_t min_k, int32_t max_k, int32_t sink_pages, int32_t recent_pages,
    es_stream_t stream) {
    (void)q_f16; (void)k_sub_in; (void)d_num_pages; (void)page_scores_out;
    (void)topk_pages_out; (void)selected_k_out; (void)bsz; (void)max_pages;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)k_is_fp8;
    (void)sm_scale; (void)mass_thresh; (void)min_k; (void)max_k;
    (void)sink_pages; (void)recent_pages; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_loopcd_extrapolate_guarded_f16(
    void* dst_f16, const void* h_cur_f16, const void* h_ref_f16,
    const uint8_t* think_mask_dev, int n_rows, int dim,
    float alpha, float outlier_rms_mult, int preserve_rms, void* stream) {
    (void)dst_f16; (void)h_cur_f16; (void)h_ref_f16; (void)think_mask_dev;
    (void)n_rows; (void)dim; (void)alpha; (void)outlier_rms_mult;
    (void)preserve_rms; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exl3_bias_trick_gemv_f16(
    const uint16_t* trellis_states, const void* x_f16, const void* suh_f16,
    const void* svh_f16, void* out_f16, int32_t batch_size, int32_t m_dim,
    int32_t k_dim, float global_scale, es_stream_t stream) {
    (void)trellis_states; (void)x_f16; (void)suh_f16; (void)svh_f16;
    (void)out_f16; (void)batch_size; (void)m_dim; (void)k_dim;
    (void)global_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_row_trellis_lookup_f16(
    const uint8_t* trellis_table, const int32_t* token_ids, const void* suh_f16,
    const void* svh_f16, void* out_f16, int32_t num_tokens, int32_t vocab_size,
    int32_t dim, int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream) {
    (void)trellis_table; (void)token_ids; (void)suh_f16; (void)svh_f16;
    (void)out_f16; (void)num_tokens; (void)vocab_size; (void)dim;
    (void)bits_per_weight; (void)codebook_id; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_fused_res_rmsnorm_had128_nvfp4_f16(
    const void* x_f16, const void* residual_f16, const void* gamma_f16,
    void* residual_out_f16, uint8_t* out_nvfp4, uint8_t* out_scales,
    int32_t rows, int32_t cols, float eps, float global_scale, es_stream_t stream) {
    (void)x_f16; (void)residual_f16; (void)gamma_f16; (void)residual_out_f16;
    (void)out_nvfp4; (void)out_scales; (void)rows; (void)cols;
    (void)eps; (void)global_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quant_ue8m0x2_fp8_branchless_f16(
    const void* x_f16, uint8_t* out_fp8, uint8_t* out_ue8m0,
    int32_t rows, int32_t cols, int32_t round_mode, int32_t force_branchless,
    es_stream_t stream) {
    (void)x_f16; (void)out_fp8; (void)out_ue8m0; (void)rows; (void)cols;
    (void)round_mode; (void)force_branchless; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_micro_dequant_f16(
    const uint8_t* src_bytes, void* out_f16, int32_t num_elems,
    int32_t mode, float scale, es_stream_t stream) {
    (void)src_bytes; (void)out_f16; (void)num_elems; (void)mode;
    (void)scale; (void)stream;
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

es_status_t es_folded_rmsnorm_splitk_add_f16(
    const void* x, const void* w_folded, const void* residual,
    float* d_workspace, int32_t* d_dep_counter, int32_t* d_done_counter,
    void* y, int32_t rows, int32_t k_dim, int32_t n_dim, int32_t split_k,
    int32_t dep_target, int32_t epoch, float eps, es_stream_t stream) {
    (void)x; (void)w_folded; (void)residual; (void)d_workspace;
    (void)d_dep_counter; (void)d_done_counter; (void)y; (void)rows;
    (void)k_dim; (void)n_dim; (void)split_k; (void)dep_target;
    (void)epoch; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sys_acquire_spin_wait_u64(
    const uint64_t* d_counter, uint64_t target_val, uint32_t max_spins,
    int32_t* d_status_out, uint64_t* d_observed_out, es_stream_t stream) {
    (void)d_counter; (void)target_val; (void)max_spins;
    (void)d_status_out; (void)d_observed_out; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lora_stacked_sibling_blockdiag_f16(
    const void* x, const void* a_stacked, const void* b_packed,
    const int32_t* d_rank_off, const int32_t* d_rank_len,
    const int32_t* d_out_off, const int32_t* d_out_len,
    const int32_t* d_b_off, const float* d_slice_scales,
    float* d_mid_f32, void* y, int32_t rows, int32_t in_dim,
    int32_t total_out_dim, int32_t total_rank, int32_t num_slices,
    float global_scale, int32_t bypass_flag, es_stream_t stream) {
    (void)x; (void)a_stacked; (void)b_packed; (void)d_rank_off;
    (void)d_rank_len; (void)d_out_off; (void)d_out_len; (void)d_b_off;
    (void)d_slice_scales; (void)d_mid_f32; (void)y; (void)rows;
    (void)in_dim; (void)total_out_dim; (void)total_rank; (void)num_slices;
    (void)global_scale; (void)bypass_flag; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_shared_gumbel_couple_sample_f32(
    const float* logits, int32_t* d_out_tokens, float* d_out_scores,
    int32_t batch_size, int32_t vocab_size, float temperature,
    uint64_t seed, uint64_t base_counter, es_stream_t stream) {
    (void)logits; (void)d_out_tokens; (void)d_out_scores;
    (void)batch_size; (void)vocab_size; (void)temperature;
    (void)seed; (void)base_counter; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lmhead_3bit_mma_f16(
    const void* x, const uint8_t* w_codes_3b, const void* w_scales_f16,
    const void* w_zeros_f16, float* logits_f32, int32_t rows,
    int32_t vocab_size, int32_t k_dim, es_stream_t stream) {
    (void)x; (void)w_codes_3b; (void)w_scales_f16; (void)w_zeros_f16;
    (void)logits_f32; (void)rows; (void)vocab_size; (void)k_dim;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_fwht128_nosmem_swizzle_f16(
    const void* x, const void* scale_in, void* y,
    int32_t num_chunks, int32_t swizzle_out, es_stream_t stream) {
    (void)x; (void)scale_in; (void)y; (void)num_chunks;
    (void)swizzle_out; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_compact_decode_prep_f16(
    const void* qkv_packed, const void* a_raw, const void* b_raw,
    const float* a_log, const float* dt_bias, void* q_out, void* k_out,
    void* v_out, float* g_out, float* beta_out, int32_t rows,
    int32_t num_heads, int32_t head_dim, int32_t val_dim,
    float eps, es_stream_t stream) {
    (void)qkv_packed; (void)a_raw; (void)b_raw; (void)a_log; (void)dt_bias;
    (void)q_out; (void)k_out; (void)v_out; (void)g_out; (void)beta_out;
    (void)rows; (void)num_heads; (void)head_dim; (void)val_dim;
    (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_compensated_bf16_pair_dot_f32(
    const float* a, const float* b, float* out,
    int32_t rows, int32_t n_dim, int32_t k_dim, es_stream_t stream) {
    (void)a; (void)b; (void)out; (void)rows; (void)n_dim; (void)k_dim;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gpu_sort_verify_trie_u32(
    const uint32_t* d_root_tokens, const uint32_t* d_candidates,
    uint32_t* d_out_tokens, int32_t* d_out_parents, uint64_t* d_out_mask,
    int32_t* d_out_valid_count, int32_t batch_size, int32_t num_cands,
    int32_t depth_k, int32_t tree_width, es_stream_t stream) {
    (void)d_root_tokens; (void)d_candidates; (void)d_out_tokens;
    (void)d_out_parents; (void)d_out_mask; (void)d_out_valid_count;
    (void)batch_size; (void)num_cands; (void)depth_k; (void)tree_width;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_fa2_bias_ssmax_f16(
    const void* q, const void* k, const void* v, const float* key_bias,
    const float* ssmax_sigma, const int32_t* d_orig_pos, const int32_t* d_kept_pos,
    void* out, int32_t bsz, int32_t seqlen_q, int32_t seqlen_k,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, int32_t causal, int32_t ssmax_enabled, es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)key_bias; (void)ssmax_sigma;
    (void)d_orig_pos; (void)d_kept_pos; (void)out; (void)bsz;
    (void)seqlen_q; (void)seqlen_k; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)causal; (void)ssmax_enabled;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_cumulant_hull_attn_f16(
    const void* q, const void* k_raw, const void* v_raw,
    const void* k_bg_mean, const void* v_bg_mean, const float* k_bg_var,
    const float* bg_n_eff, const uint8_t* bg_excluded, const void* k_bg_peak,
    const void* v_bg_peak, const void* k_rel, const void* k_dc_mean,
    const float* psi_cos, const float* psi_sin, const float* center_cos,
    const float* center_sin, void* out, float* d_page_scores,
    int32_t bsz, int32_t n_raw, int32_t n_bg, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t head_dim, float sm_scale,
    float tau_bg, float c_max, es_stream_t stream) {
    (void)q; (void)k_raw; (void)v_raw; (void)k_bg_mean; (void)v_bg_mean;
    (void)k_bg_var; (void)bg_n_eff; (void)bg_excluded; (void)k_bg_peak;
    (void)v_bg_peak; (void)k_rel; (void)k_dc_mean; (void)psi_cos; (void)psi_sin;
    (void)center_cos; (void)center_sin; (void)out; (void)d_page_scores;
    (void)bsz; (void)n_raw; (void)n_bg; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)tau_bg; (void)c_max; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_binary_xor4_factored_gemv_f16(
    const void* x_f16, const void* s_g_f16, const uint32_t* u_bits,
    const void* s_l_f16, const uint32_t* v_bits, const void* s_h_f16,
    void* z_scratch_f16, void* y_f16, int32_t M, int32_t K, int32_t R,
    int32_t N, es_stream_t stream) {
    (void)x_f16; (void)s_g_f16; (void)u_bits; (void)s_l_f16; (void)v_bits;
    (void)s_h_f16; (void)z_scratch_f16; (void)y_f16; (void)M; (void)K;
    (void)R; (void)N; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_swiglu_kronecker_had_nvfp4_f16(
    const void* gate_f16, const void* up_f16, const int32_t* token_idx,
    const float* router_w, const int8_t* rad_signs, uint8_t* out_q,
    uint8_t* out_scales, int32_t T, int32_t Q, int32_t N, es_stream_t stream) {
    (void)gate_f16; (void)up_f16; (void)token_idx; (void)router_w;
    (void)rad_signs; (void)out_q; (void)out_scales; (void)T; (void)Q;
    (void)N; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_single_pass_kq_step_f32(
    float* state, float* ring_snapshots, const float* k_in, const float* q_in,
    const float* v_in, const float* gamma_in, const float* beta_in,
    float* o_out, int32_t BH, int32_t Dk, int32_t Dv, int32_t ring_slot,
    int32_t ring_cap, es_stream_t stream) {
    (void)state; (void)ring_snapshots; (void)k_in; (void)q_in; (void)v_in;
    (void)gamma_in; (void)beta_in; (void)o_out; (void)BH; (void)Dk; (void)Dv;
    (void)ring_slot; (void)ring_cap; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_householder_qr_beta_lloydmax_f32(
    const float* in_a, float* out_q, float* work_r, int32_t qr_dim,
    float* out_centroids, int32_t num_levels, int32_t lloyd_iters,
    const float* k_in, const float* v_in, int8_t* k_q, uint16_t* k_scale_f16,
    uint8_t* v_q, uint16_t* v_scale_f16, int32_t* contract_err_count,
    int32_t kv_rows, int32_t kv_dim, es_stream_t stream) {
    (void)in_a; (void)out_q; (void)work_r; (void)qr_dim; (void)out_centroids;
    (void)num_levels; (void)lloyd_iters; (void)k_in; (void)v_in; (void)k_q;
    (void)k_scale_f16; (void)v_q; (void)v_scale_f16; (void)contract_err_count;
    (void)kv_rows; (void)kv_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kronecker_lstm_chunk_f32(
    const float* q_in, const float* k_in, const float* v_in, const float* g_in,
    const float* beta_in, const float* c_in, float* state, float* o_out,
    int32_t BH, int32_t T, int32_t K, int32_t V, int32_t chunk_size,
    int32_t allow_neg_eig, float beta_max, es_stream_t stream) {
    (void)q_in; (void)k_in; (void)v_in; (void)g_in; (void)beta_in; (void)c_in;
    (void)state; (void)o_out; (void)BH; (void)T; (void)K; (void)V;
    (void)chunk_size; (void)allow_neg_eig; (void)beta_max; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_thin_m_apage_dual_attn_f16(
    const void* thin_a_f16, const void* thin_b_f16, void* thin_c_f16,
    int32_t thin_M, int32_t thin_N, int32_t thin_K, const void* q_f16,
    void* k_cache_f16, void* v_cache_f16, const void* k_new_f16,
    const void* v_new_f16, const float* cos_pos, const float* sin_pos,
    float* split_partial_o, float* split_partial_m, float* split_partial_l,
    void* o_out_f16, int32_t B, int32_t Hq, int32_t Hkv, int32_t seq_len,
    int32_t max_seq, int32_t head_dim, int32_t sm_count, int32_t max_splits,
    int32_t* out_selected_mode, int32_t* out_selected_splits, void* trace_buf,
    uint32_t* trace_cursor, uint32_t trace_cap, uint32_t watchdog_limit,
    uint32_t* watchdog_faults, int32_t trigger_watchdog_test,
    es_stream_t stream) {
    (void)thin_a_f16; (void)thin_b_f16; (void)thin_c_f16; (void)thin_M;
    (void)thin_N; (void)thin_K; (void)q_f16; (void)k_cache_f16;
    (void)v_cache_f16; (void)k_new_f16; (void)v_new_f16; (void)cos_pos;
    (void)sin_pos; (void)split_partial_o; (void)split_partial_m;
    (void)split_partial_l; (void)o_out_f16; (void)B; (void)Hq; (void)Hkv;
    (void)seq_len; (void)max_seq; (void)head_dim; (void)sm_count;
    (void)max_splits; (void)out_selected_mode; (void)out_selected_splits;
    (void)trace_buf; (void)trace_cursor; (void)trace_cap; (void)watchdog_limit;
    (void)watchdog_faults; (void)trigger_watchdog_test; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_nvfp4_dynamic_quant_f16(
    const void* x_f16, uint8_t* out_fp4, uint8_t* out_sf_ue4m3,
    float* out_token_scales, int32_t rows, int32_t K, es_stream_t stream) {
    (void)x_f16; (void)out_fp4; (void)out_sf_ue4m3; (void)out_token_scales;
    (void)rows; (void)K; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ue8m0_ceil_scale_quant_f16(
    const void* x_f16, uint8_t* out_q, uint8_t* out_sf_ue8m0, float* out_sf_inv,
    int32_t active_rows, int32_t padded_rows, int32_t K, int32_t is_fp8,
    es_stream_t stream) {
    (void)x_f16; (void)out_q; (void)out_sf_ue8m0; (void)out_sf_inv;
    (void)active_rows; (void)padded_rows; (void)K; (void)is_fp8; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lora_interleaved_w4a4_mma_f16(
    const uint8_t* a_fp4, const uint8_t* a_sf_ue4m3, const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3, const void* lora_a_f16, const void* lora_u_f16,
    void* out_f16, int32_t M, int32_t N, int32_t K, int32_t R, float alpha,
    float lora_scale, es_stream_t stream) {
    (void)a_fp4; (void)a_sf_ue4m3; (void)b_fp4; (void)b_sf_ue4m3;
    (void)lora_a_f16; (void)lora_u_f16; (void)out_f16; (void)M; (void)N;
    (void)K; (void)R; (void)alpha; (void)lora_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_mxfp4_fp8_int8_dequant_f16(
    const uint32_t* w_fp4_u32, const uint32_t* sf_ue8m0_u32, uint8_t* out_q8,
    int32_t num_groups, int32_t mode_int8, int32_t exp_bias_shift,
    es_stream_t stream) {
    (void)w_fp4_u32; (void)sf_ue8m0_u32; (void)out_q8; (void)num_groups;
    (void)mode_int8; (void)exp_bias_shift; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_sm120_multiwarp_mxmma_f16(
    const uint8_t* a_fp4, const uint8_t* a_sf, const uint8_t* b_fp4,
    const uint8_t* b_sf, void* out_f16, int32_t M, int32_t N, int32_t K,
    int32_t scale_vec_mode, float alpha, es_stream_t stream) {
    (void)a_fp4; (void)a_sf; (void)b_fp4; (void)b_sf; (void)out_f16;
    (void)M; (void)N; (void)K; (void)scale_vec_mode; (void)alpha; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_swap_ab_masked_moe_gemm_f16(
    const uint8_t* a_fp4, const uint8_t* a_sf_ue4m3, const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3, const int32_t* masked_m, void* out_f16,
    int32_t num_experts, int32_t m_max, int32_t N, int32_t K, float alpha,
    es_stream_t stream) {
    (void)a_fp4; (void)a_sf_ue4m3; (void)b_fp4; (void)b_sf_ue4m3;
    (void)masked_m; (void)out_f16; (void)num_experts; (void)m_max;
    (void)N; (void)K; (void)alpha; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exl3_dual_dp4a_mul1_gemv_f16(
    const void* x_f16, const uint32_t* trellis_u32, void* y_f16, int32_t M,
    int32_t K, int32_t N, int32_t bits2, int32_t residual_mode,
    es_stream_t stream) {
    (void)x_f16; (void)trellis_u32; (void)y_f16; (void)M; (void)K; (void)N;
    (void)bits2; (void)residual_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exl3_coop_decode_moe_f16(
    const void* x_f16, const int32_t* expert_ids, const float* routing_weights,
    const uint32_t* const* gate_trellis, const uint32_t* const* up_trellis,
    const uint32_t* const* down_trellis, const void* const* gate_suh,
    const void* const* gate_svh, const void* const* up_svh,
    const void* const* down_suh, const void* const* down_svh,
    const void* shared_gate_w_f16, const void* shared_out_f16, void* out_f16,
    float* scratch_f32, int32_t* scratch_i32, int32_t bsz, int32_t top_k,
    int32_t hidden_dim, int32_t inter_dim, int32_t bits2, int32_t gated,
    es_stream_t stream) {
    (void)x_f16; (void)expert_ids; (void)routing_weights; (void)gate_trellis;
    (void)up_trellis; (void)down_trellis; (void)gate_suh; (void)gate_svh;
    (void)up_svh; (void)down_suh; (void)down_svh; (void)shared_gate_w_f16;
    (void)shared_out_f16; (void)out_f16; (void)scratch_f32; (void)scratch_i32;
    (void)bsz; (void)top_k; (void)hidden_dim; (void)inter_dim; (void)bits2;
    (void)gated; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_log2_cond_rescale_f16(
    const void* q, const void* k, const void* v, void* out,
    uint64_t* d_rescale_cnt, uint64_t* d_tile_cnt, int32_t bsz, int32_t q_len,
    int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    float sm_scale, float fp8_v_scale, int32_t causal, int32_t q_offset,
    es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)out; (void)d_rescale_cnt; (void)d_tile_cnt;
    (void)bsz; (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)sm_scale; (void)fp8_v_scale; (void)causal;
    (void)q_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_splitd_m4n2_f16(
    const void* q, const void* k, const void* v, void* out, int32_t bsz,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, float sm_scale, int32_t causal, int32_t q_offset,
    es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)out; (void)bsz; (void)q_len; (void)kv_len;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)sm_scale;
    (void)causal; (void)q_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_cauchy_schwarz_build_err_f16(
    const void* keys_exact, const int8_t* keys_q8, const float* row_scales,
    float* out_err_pad, int32_t num_rows, int32_t dim, es_stream_t stream) {
    (void)keys_exact; (void)keys_q8; (void)row_scales; (void)out_err_pad;
    (void)num_rows; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_cauchy_schwarz_cert_topk_f16(
    const void* queries, const int8_t* keys_q8, const float* row_scales,
    const float* err_pad, const void* keys_exact, int32_t* out_indices,
    float* out_scores, int32_t* out_refined_cnt, int32_t num_queries,
    int32_t num_rows, int32_t dim, int32_t top_k,
    int32_t disable_cert_refinement, es_stream_t stream) {
    (void)queries; (void)keys_q8; (void)row_scales; (void)err_pad;
    (void)keys_exact; (void)out_indices; (void)out_scores;
    (void)out_refined_cnt; (void)num_queries; (void)num_rows; (void)dim;
    (void)top_k; (void)disable_cert_refinement; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_longrope_freq_switch_guard_f16(
    const void* x, void* out, const int32_t* positions,
    const float* short_factors, const float* long_factors,
    int32_t* d_active_regime, int32_t* d_mismatch_flag, int32_t num_tokens,
    int32_t num_heads, int32_t head_dim, int32_t rotary_dim, float base_theta,
    int32_t original_max_pos, int32_t total_seq_len, int32_t cached_regime_id,
    int32_t lock_long_regime, es_stream_t stream) {
    (void)x; (void)out; (void)positions; (void)short_factors; (void)long_factors;
    (void)d_active_regime; (void)d_mismatch_flag; (void)num_tokens;
    (void)num_heads; (void)head_dim; (void)rotary_dim; (void)base_theta;
    (void)original_max_pos; (void)total_seq_len; (void)cached_regime_id;
    (void)lock_long_regime; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_euler_tree_conv1d_f32(
    const float* in_proj, const float* conv_state, const float* conv_weight,
    const float* conv_bias, const int32_t* parent, float* out_conv, int32_t bsz,
    int32_t tree_size, int32_t channels, int32_t apply_silu,
    es_stream_t stream) {
    (void)in_proj; (void)conv_state; (void)conv_weight; (void)conv_bias;
    (void)parent; (void)out_conv; (void)bsz; (void)tree_size; (void)channels;
    (void)apply_silu; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_euler_tree_wy_verify_f32(
    const float* q, const float* k, const float* v, const float* g,
    const float* beta, const float* h0, const int32_t* trie_start,
    const int32_t* trie_end, float* out, int32_t bsz, int32_t tree_size,
    int32_t num_k_heads, int32_t num_v_heads, int32_t head_dim_k,
    int32_t head_dim_v, es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)h0; (void)trie_start;
    (void)trie_end; (void)out; (void)bsz; (void)tree_size; (void)num_k_heads;
    (void)num_v_heads; (void)head_dim_k; (void)head_dim_v; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_decay_halflife_telemetry_f32(
    const float* a_log, const float* dt_bias, const float* in_proj_a,
    const float* in_proj_b, const int32_t* token_pos, const float* state,
    int32_t state_pos, float* out_lambda_static, float* out_beta_open,
    float* out_g_mean, float* out_half_life, float* out_state_rms,
    float* out_bucket_rms_sum, uint32_t* out_bucket_rms_cnt,
    float* out_bucket_beta_sum, float* out_bucket_g_sum,
    uint32_t* out_bucket_tok_cnt, int32_t num_heads, int32_t num_tokens,
    int32_t head_dim_k, int32_t head_dim_v, es_stream_t stream) {
    (void)a_log; (void)dt_bias; (void)in_proj_a; (void)in_proj_b;
    (void)token_pos; (void)state; (void)state_pos; (void)out_lambda_static;
    (void)out_beta_open; (void)out_g_mean; (void)out_half_life;
    (void)out_state_rms; (void)out_bucket_rms_sum; (void)out_bucket_rms_cnt;
    (void)out_bucket_beta_sum; (void)out_bucket_g_sum;
    (void)out_bucket_tok_cnt; (void)num_heads; (void)num_tokens;
    (void)head_dim_k; (void)head_dim_v; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_philox_gumbel_max_sample_f32(
    int32_t* out_tokens, float* out_gumbel_noise, uint32_t* out_revidx_offset,
    uint32_t* out_revidx_word, const float* logits_f32, int32_t batch_size,
    int32_t vocab_size, float temperature, uint64_t seed, void* stream) {
    (void)out_tokens; (void)out_gumbel_noise; (void)out_revidx_offset;
    (void)out_revidx_word; (void)logits_f32; (void)batch_size;
    (void)vocab_size; (void)temperature; (void)seed; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_fused_smooth_nvfp4_lora_down_f16(
    const void* x, const void* smooth, const void* lora_down, void* qout,
    void* oscales, float* lora_act, int32_t* d_regime_flag, int32_t M,
    int32_t K, int32_t R, int32_t k_splits, float global_scale,
    es_stream_t stream) {
    (void)x; (void)smooth; (void)lora_down; (void)qout; (void)oscales;
    (void)lora_act; (void)d_regime_flag; (void)M; (void)K; (void)R;
    (void)k_splits; (void)global_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_streamk_grouped_moe_expbias_f16(
    const void* x, const void* w_e2m1, const void* w_scales,
    const int32_t* expert_offsets, void* y, float* partial_accum,
    int32_t* tile_counters, int32_t* d_tile_k_audit, int32_t* d_align_err_flag,
    int32_t num_experts, int32_t total_tokens, int32_t N, int32_t K,
    int32_t num_ctas, es_stream_t stream) {
    (void)x; (void)w_e2m1; (void)w_scales; (void)expert_offsets; (void)y;
    (void)partial_accum; (void)tile_counters; (void)d_tile_k_audit;
    (void)d_align_err_flag; (void)num_experts; (void)total_tokens; (void)N;
    (void)K; (void)num_ctas; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_fp8_w8a8_twolevel_fp32_promo_f16(
    const void* a_fp8, const void* b_fp8, const float* scale_a,
    const float* scale_b, void* y, float* d_out_amax, int32_t M, int32_t N,
    int32_t K, int32_t disable_twolevel_promo, es_stream_t stream) {
    (void)a_fp8; (void)b_fp8; (void)scale_a; (void)scale_b; (void)y;
    (void)d_out_amax; (void)M; (void)N; (void)K; (void)disable_twolevel_promo;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nvfp4_schur_replay_scale_f32(
    const float* w_f32, const float* hessian_blocks, void* qout,
    void* scales_e4m3, float* out_losses, int32_t M, int32_t K,
    float global_scale, float base_damping, int32_t disable_schur_replay,
    es_stream_t stream) {
    (void)w_f32; (void)hessian_blocks; (void)qout; (void)scales_e4m3;
    (void)out_losses; (void)M; (void)K; (void)global_scale; (void)base_damping;
    (void)disable_schur_replay; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_wht_reg_shuffle_pow2_f16(
    const void* x_in, void* x_out, const float* mean_in, float* mean_out,
    int32_t num_rows, int32_t mean_rows, int32_t d_orig, int32_t d_pad,
    es_stream_t stream) {
    (void)x_in; (void)x_out; (void)mean_in; (void)mean_out; (void)num_rows;
    (void)mean_rows; (void)d_orig; (void)d_pad; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_attn_hybrid_sink_fp16_tail_q_f16(
    const void* q, const void* k_early, const void* v_early,
    const void* k_tail_q, const void* v_tail_q, const void* k_tail_scales,
    const void* v_tail_scales, void* out, float* out_lse, int32_t bsz,
    int32_t q_len, int32_t kv_len, int32_t n_early, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t head_dim, float sm_scale, int32_t causal,
    int32_t q_offset, int32_t tail_mode, es_stream_t stream) {
    (void)q; (void)k_early; (void)v_early; (void)k_tail_q; (void)v_tail_q;
    (void)k_tail_scales; (void)v_tail_scales; (void)out; (void)out_lse;
    (void)bsz; (void)q_len; (void)kv_len; (void)n_early; (void)num_q_heads;
    (void)num_kv_heads; (void)head_dim; (void)sm_scale; (void)causal;
    (void)q_offset; (void)tail_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_cell_parallel_ranked_scan_f32(
    const int64_t* write_cell_keys, const int64_t* read_cell_keys,
    const float* k, const float* v, const float* q, const float* alpha,
    const float* beta, const float* phi_w, const float* phi_r,
    float* cell_states, float* out, int32_t* out_stats, int32_t seq_len,
    int32_t cells_per_token, int32_t dim, int32_t num_cells_cap,
    float crossover_ratio, int32_t force_mode, es_stream_t stream) {
    (void)write_cell_keys; (void)read_cell_keys; (void)k; (void)v; (void)q;
    (void)alpha; (void)beta; (void)phi_w; (void)phi_r; (void)cell_states;
    (void)out; (void)out_stats; (void)seq_len; (void)cells_per_token;
    (void)dim; (void)num_cells_cap; (void)crossover_ratio; (void)force_mode;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_moe_reap_corouting_audit_f32(
    const int32_t* topk_ids, const float* topk_weights,
    const float* expert_out_norms, const float* router_probs,
    float* reap_importance, int32_t* expert_counts, float* corouting_lift,
    float* layer_metrics, int32_t* pruned_mask, int32_t* out_guard_counts,
    int32_t num_tokens, int32_t num_experts, int32_t top_k,
    int32_t min_cooccur, float prune_weight_thresh, es_stream_t stream) {
    (void)topk_ids; (void)topk_weights; (void)expert_out_norms;
    (void)router_probs; (void)reap_importance; (void)expert_counts;
    (void)corouting_lift; (void)layer_metrics; (void)pruned_mask;
    (void)out_guard_counts; (void)num_tokens; (void)num_experts; (void)top_k;
    (void)min_cooccur; (void)prune_weight_thresh; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quant_fragility_qdq_audit_f32(
    const float* base_logits, const float* quant_logits, const float* act_orig,
    const float* act_quant, float* out_metrics, int32_t seq_len,
    int32_t vocab_size, int32_t num_rows, int32_t channels,
    float deployed_global_scale, es_stream_t stream) {
    (void)base_logits; (void)quant_logits; (void)act_orig; (void)act_quant;
    (void)out_metrics; (void)seq_len; (void)vocab_size; (void)num_rows;
    (void)channels; (void)deployed_global_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_mtp_chain_graph_stage_meta_i32(
    const int64_t* packed_inputs, const int32_t* page_table,
    const int32_t* full_to_swa_map, int32_t* positions,
    int32_t* mrope_positions, int32_t* out_loc, int32_t* kv_lens,
    int32_t* indptr, int32_t* gather_kv_indices, int32_t active_bs,
    int32_t padded_bs, int32_t num_steps, int32_t dummy_row,
    int32_t num_table_rows, int32_t max_seq_len, int32_t max_gather_total,
    int32_t shared_kv_readonly, es_stream_t stream) {
    (void)packed_inputs; (void)page_table; (void)full_to_swa_map;
    (void)positions; (void)mrope_positions; (void)out_loc; (void)kv_lens;
    (void)indptr; (void)gather_kv_indices; (void)active_bs; (void)padded_bs;
    (void)num_steps; (void)dummy_row; (void)num_table_rows; (void)max_seq_len;
    (void)max_gather_total; (void)shared_kv_readonly; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_kdtree_dual_bound_prune_f32(
    const float* node_centroids, const double* node_radii,
    const float* node_aabb_min, const float* node_aabb_max,
    const int32_t* node_left, const int32_t* node_right,
    const int32_t* node_leaf_offset, const int32_t* node_leaf_count,
    const int32_t* leaf_row_ids, const float* keys, const float* queries,
    int32_t* out_topk_ids, float* out_topk_scores, int32_t* out_decoded_rows,
    int32_t* out_pruned_nodes, int32_t num_queries, int32_t num_keys,
    int32_t num_nodes, int32_t dim, int32_t top_k, es_stream_t stream) {
    (void)node_centroids; (void)node_radii; (void)node_aabb_min;
    (void)node_aabb_max; (void)node_left; (void)node_right;
    (void)node_leaf_offset; (void)node_leaf_count; (void)leaf_row_ids;
    (void)keys; (void)queries; (void)out_topk_ids; (void)out_topk_scores;
    (void)out_decoded_rows; (void)out_pruned_nodes; (void)num_queries;
    (void)num_keys; (void)num_nodes; (void)dim; (void)top_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_kv_affine8_lut32_score_f32(
    const uint8_t* codes, const float* scales, const float* precomputed_m,
    const float* queries, float* out_scores, int32_t num_queries,
    int32_t num_keys, int32_t dim, es_stream_t stream) {
    (void)codes; (void)scales; (void)precomputed_m; (void)queries;
    (void)out_scores; (void)num_queries; (void)num_keys; (void)dim;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_epilogue_nextlayer_nvfp4_quant_f16(
    const float* acc_f32, const float* wcscales, const float* bias,
    const float* smooth_next, void* out_f16, uint8_t* out_q_e2m1,
    uint8_t* out_scales_e4m3, uint32_t* tile_counters, int32_t rows,
    int32_t cols, int32_t had_block_size, float global_scale,
    es_stream_t stream) {
    (void)acc_f32; (void)wcscales; (void)bias; (void)smooth_next;
    (void)out_f16; (void)out_q_e2m1; (void)out_scales_e4m3; (void)tile_counters;
    (void)rows; (void)cols; (void)had_block_size; (void)global_scale;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_givens_rot_lop3_int4_dequant_f16(
    const uint32_t* in_int4_packed, const void* in_f16, const float* scales,
    const int32_t* pair_indices, const float* pair_angles,
    const float* dxxt_corr, const int32_t* active_mask, void* out_f16,
    int32_t rows, int32_t cols, int32_t group_size, int32_t k_rot,
    int32_t reverse, int32_t is_routed_expert, es_stream_t stream) {
    (void)in_int4_packed; (void)in_f16; (void)scales; (void)pair_indices;
    (void)pair_angles; (void)dxxt_corr; (void)active_mask; (void)out_f16;
    (void)rows; (void)cols; (void)group_size; (void)k_rot; (void)reverse;
    (void)is_routed_expert; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_swizzle_atom_nhd_layout_f16(
    const void* src_f16, void* dst_f16, int32_t* out_atom_bytes,
    int32_t batch_size, int32_t seq_len, int32_t num_heads, int32_t head_dim,
    int64_t src_stride_b, int64_t src_stride_n, int64_t src_stride_h,
    int64_t dst_stride_b, int64_t dst_stride_n, int64_t dst_stride_h,
    int32_t emit_swizzled, es_stream_t stream) {
    (void)src_f16; (void)dst_f16; (void)out_atom_bytes; (void)batch_size;
    (void)seq_len; (void)num_heads; (void)head_dim; (void)src_stride_b;
    (void)src_stride_n; (void)src_stride_h; (void)dst_stride_b;
    (void)dst_stride_n; (void)dst_stride_h; (void)emit_swizzled; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_raised_cosine_2d_bump_bridge_f32(
    const float* write_coords, const float* read_coords,
    const float* retention_logits, const float* backbone_hidden,
    const float* bridge_readout, int32_t* out_write_cells,
    float* out_write_phi, int32_t* out_read_cells, float* out_read_phi,
    float* out_alpha, float* out_hidden, int32_t* out_cache_positions,
    int32_t num_tokens, int32_t hidden_dim, int32_t bump_kind,
    float bridge_gate_logit, int32_t num_soft_tokens,
    int32_t num_prompt_tokens, es_stream_t stream) {
    (void)write_coords; (void)read_coords; (void)retention_logits;
    (void)backbone_hidden; (void)bridge_readout; (void)out_write_cells;
    (void)out_write_phi; (void)out_read_cells; (void)out_read_phi;
    (void)out_alpha; (void)out_hidden; (void)out_cache_positions;
    (void)num_tokens; (void)hidden_dim; (void)bump_kind;
    (void)bridge_gate_logit; (void)num_soft_tokens; (void)num_prompt_tokens;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gpu_algo_r_reservoir_sketch_f16(
    const void* acts_f16, double* abs_sum_f64, double* fire_counts_f64,
    void* sketch_f16, int32_t n_tok, int32_t num_neurons,
    int32_t reservoir_cap, int32_t top_k, int32_t domain_id,
    int32_t num_domains, int64_t m_seen_before, uint64_t rng_seed,
    int32_t store_abs, es_stream_t stream) {
    (void)acts_f16; (void)abs_sum_f64; (void)fire_counts_f64; (void)sketch_f16;
    (void)n_tok; (void)num_neurons; (void)reservoir_cap; (void)top_k;
    (void)domain_id; (void)num_domains; (void)m_seen_before; (void)rng_seed;
    (void)store_abs; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_tap_hc_mean_bf16(
    const float* streams_f32, const void* hidden_f16, void* tap_out,
    int bsz, int rows, int num_streams, int hidden_dim,
    int tap_slot, int num_taps, es_stream_t stream) {
    (void)streams_f32; (void)hidden_f16; (void)tap_out;
    (void)bsz; (void)rows; (void)num_streams; (void)hidden_dim;
    (void)tap_slot; (void)num_taps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_dynamic_conv_bf16(
    const void* x_in, const void* base_kernel, const void* dyn_proj_out,
    void* x_out, int bsz, int block_size, int hidden_dim,
    int group_size, int kernel_size, int side, es_stream_t stream) {
    (void)x_in; (void)base_kernel; (void)dyn_proj_out; (void)x_out;
    (void)bsz; (void)block_size; (void)hidden_dim;
    (void)group_size; (void)kernel_size; (void)side; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_kv_ring_append_bf16(
    const void* k_new, const void* v_new, void* k_ring, void* v_ring,
    const void* k_norm_w, const int32_t* slot_ids, const int32_t* ring_pos,
    int bsz, int n_new, int num_kv_heads, int head_dim, int ring_cap,
    float rope_theta, float rms_eps, es_stream_t stream) {
    (void)k_new; (void)v_new; (void)k_ring; (void)v_ring; (void)k_norm_w;
    (void)slot_ids; (void)ring_pos; (void)bsz; (void)n_new;
    (void)num_kv_heads; (void)head_dim; (void)ring_cap;
    (void)rope_theta; (void)rms_eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_bidir_sliding_attn_bf16(
    const void* q_in, const void* k_block, const void* v_block,
    const void* k_ring, const void* v_ring,
    const void* q_norm_w, const void* k_norm_w,
    const int32_t* slot_ids, const int32_t* ctx_lens, const int32_t* base_pos,
    void* attn_out, int bsz, int block_size, int num_q_heads, int num_kv_heads,
    int head_dim, int ring_cap, float rope_theta, float rms_eps,
    es_stream_t stream) {
    (void)q_in; (void)k_block; (void)v_block; (void)k_ring; (void)v_ring;
    (void)q_norm_w; (void)k_norm_w; (void)slot_ids; (void)ctx_lens; (void)base_pos;
    (void)attn_out; (void)bsz; (void)block_size; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)ring_cap; (void)rope_theta; (void)rms_eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_chain_bf16(
    const float* logits_f32, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, int32_t* out_tokens,
    float* out_probs, float* out_sum_sq,
    int bsz, int block_size, int vocab_size, int selector_rank, int top_k,
    es_stream_t stream) {
    (void)logits_f32; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_tokens; (void)out_tokens; (void)out_probs; (void)out_sum_sq;
    (void)bsz; (void)block_size; (void)vocab_size; (void)selector_rank; (void)top_k;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_chain_f16(
    const void* logits_f16, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, int32_t* out_tokens,
    float* out_probs, float* out_sum_sq,
    int bsz, int block_size, int vocab_size, int selector_rank, int top_k,
    int has_root_row, void* scratch_buf, es_stream_t stream) {
    (void)logits_f16; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_tokens; (void)out_tokens; (void)out_probs; (void)out_sum_sq;
    (void)bsz; (void)block_size; (void)vocab_size; (void)selector_rank; (void)top_k;
    (void)has_root_row; (void)scratch_buf; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_chain_f16_mapped(
    const void* logits_f16, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, const int32_t* vocab_map,
    int32_t* out_tokens, float* out_probs, float* out_sum_sq,
    int bsz, int block_size, int short_vocab_size, int full_vocab_size,
    int selector_rank, int top_k, int has_root_row, void* scratch_buf,
    es_stream_t stream) {
    (void)logits_f16; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_tokens; (void)vocab_map; (void)out_tokens; (void)out_probs;
    (void)out_sum_sq; (void)bsz; (void)block_size; (void)short_vocab_size;
    (void)full_vocab_size; (void)selector_rank; (void)top_k; (void)has_root_row;
    (void)scratch_buf; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_draft_lm_head_32k_f16(
    const void* x_f16, const int8_t* draft_w_i8,
    const void* draft_scales_f16, void* out_logits_f16,
    int32_t rows, int32_t k_dim, int32_t draft_vocab_n, es_stream_t stream) {
    (void)x_f16; (void)draft_w_i8; (void)draft_scales_f16; (void)out_logits_f16;
    (void)rows; (void)k_dim; (void)draft_vocab_n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_tree_bf16(
    const float* logits_f32, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    int32_t root_token, int32_t* out_tokens, int32_t* out_parents,
    float* out_scores, int* out_count,
    int block_size, int vocab_size, int selector_rank, int top_k,
    int max_nodes, int branch_factor, es_stream_t stream) {
    (void)logits_f32; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_token; (void)out_tokens; (void)out_parents; (void)out_scores; (void)out_count;
    (void)block_size; (void)vocab_size; (void)selector_rank; (void)top_k;
    (void)max_nodes; (void)branch_factor; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_dflash2_select_tree_f16_mapped(
    const void* logits_f16, const void* proj_hidden,
    const void* pred_cb, const void* succ_cb,
    int32_t root_token, const int32_t* vocab_map,
    int32_t* out_tokens, int32_t* out_parents,
    float* out_scores, int* out_count,
    int block_size, int short_vocab_size, int full_vocab_size,
    int selector_rank, int top_k, int max_nodes, int branch_factor,
    int has_root_row, void* scratch_buf, es_stream_t stream) {
    (void)logits_f16; (void)proj_hidden; (void)pred_cb; (void)succ_cb;
    (void)root_token; (void)vocab_map; (void)out_tokens; (void)out_parents;
    (void)out_scores; (void)out_count; (void)block_size; (void)short_vocab_size;
    (void)full_vocab_size; (void)selector_rank; (void)top_k; (void)max_nodes;
    (void)branch_factor; (void)has_root_row; (void)scratch_buf; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_embed_block_bf16(
    const int32_t* d_root_tokens, int32_t mask_token_id,
    const void* target_embed_f16, void* x_out_bf16,
    int32_t bsz, int32_t block_size, int32_t hidden_dim, int32_t vocab_size,
    es_stream_t stream) {
    (void)d_root_tokens; (void)mask_token_id; (void)target_embed_f16; (void)x_out_bf16;
    (void)bsz; (void)block_size; (void)hidden_dim; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_swiglu_bf16(
    const void* gate_bf16, const void* up_bf16, void* out_bf16,
    int32_t rows, int32_t inter_dim, es_stream_t stream) {
    (void)gate_bf16; (void)up_bf16; (void)out_bf16;
    (void)rows; (void)inter_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_residual_add_bf16(
    void* dst_bf16, const void* addend_bf16, int32_t elems, es_stream_t stream) {
    (void)dst_bf16; (void)addend_bf16; (void)elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_dflash2_cast_bf16_to_f16(
    const void* src_bf16, void* dst_f16, int32_t elems, es_stream_t stream) {
    (void)src_bf16; (void)dst_f16; (void)elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_tree_verify_strahler_v2(
    const void* qkv, const void* conv_w, const void* conv_b,
    const void* base_conv_state, const void* base_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* parent_idx, const int32_t* d_slots, int32_t slot,
    void* keep_qkv, void* keep_a, void* keep_b, void* conv_hist_init, void* out,
    int32_t num_nodes, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx, int32_t state_is_f16,
    es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b; (void)base_conv_state; (void)base_ssm_state;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias; (void)parent_idx;
    (void)d_slots; (void)slot; (void)keep_qkv; (void)keep_a; (void)keep_b;
    (void)conv_hist_init; (void)out; (void)num_nodes; (void)num_k_heads; (void)head_k_dim;
    (void)num_v_heads; (void)head_v_dim; (void)num_gdn_layers; (void)slots;
    (void)group_factor; (void)layer_idx; (void)state_is_f16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_tree_keep_commit_v2(
    const void* keep_qkv, const void* keep_a, const void* keep_b,
    const void* conv_hist_init, const void* conv_w, const void* conv_b,
    const void* A_log, const void* dt_bias,
    void* base_conv_state, void* base_ssm_state,
    const int32_t* accepted_nodes, const int32_t* d_slots, int32_t slot, int32_t keep,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t state_is_f16, es_stream_t stream) {
    (void)keep_qkv; (void)keep_a; (void)keep_b; (void)conv_hist_init;
    (void)conv_w; (void)conv_b; (void)A_log; (void)dt_bias;
    (void)base_conv_state; (void)base_ssm_state; (void)accepted_nodes;
    (void)d_slots; (void)slot; (void)keep; (void)num_k_heads; (void)head_k_dim;
    (void)num_v_heads; (void)head_v_dim; (void)num_gdn_layers; (void)slots;
    (void)group_factor; (void)layer_idx; (void)state_is_f16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_proj_replay_many_v2(
    const void* keep_qkv, const void* keep_a, const void* keep_b,
    const void* conv_hist_init, const void* conv_w, const void* conv_b,
    const void* A_log, const void* dt_bias,
    void* base_conv_state, void* base_ssm_state,
    const int32_t* d_slots, const int32_t* d_keep,
    int32_t num_lanes, int32_t lane_proj_stride,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t num_gdn_layers, int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t state_is_f16, es_stream_t stream) {
    (void)keep_qkv; (void)keep_a; (void)keep_b; (void)conv_hist_init;
    (void)conv_w; (void)conv_b; (void)A_log; (void)dt_bias;
    (void)base_conv_state; (void)base_ssm_state; (void)d_slots; (void)d_keep;
    (void)num_lanes; (void)lane_proj_stride; (void)num_k_heads; (void)head_k_dim;
    (void)num_v_heads; (void)head_v_dim; (void)num_gdn_layers; (void)slots;
    (void)group_factor; (void)layer_idx; (void)state_is_f16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_nvfp4_paged_prefill_gqa_tc(
    const void* q, const void* k_nvfp4, const void* k_scales, const void* k_mean,
    const void* v_nvfp4, const void* v_scales, const void* page_fp16_buf,
    const int32_t* page_fp16_slot, const int32_t* block_table, void* out,
    int32_t rows, int32_t start_pos, int32_t kv_len, int32_t max_seq_pages,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    float sm_scale, const int32_t* topk_indices, int32_t topk_k, void* stream) {
    (void)q; (void)k_nvfp4; (void)k_scales; (void)k_mean; (void)v_nvfp4; (void)v_scales;
    (void)page_fp16_buf; (void)page_fp16_slot; (void)block_table; (void)out;
    (void)rows; (void)start_pos; (void)kv_len; (void)max_seq_pages;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)page_size;
    (void)sm_scale; (void)topk_indices; (void)topk_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_prefill_kh_direct_v2(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, int32_t state_is_f16, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_state;
    (void)stage_conv_state; (void)stage_ssm_state;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out; (void)bsz; (void)seqlen;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)staged_mode; (void)state_is_f16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_v2_fp8s_state(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state, void* base_ssm_scales,
    void* stage_conv_state, void* stage_ssm_state, void* stage_ssm_scales,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, int32_t mode, uint64_t fp32_mask, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b;
    (void)base_conv_state; (void)base_ssm_state; (void)base_ssm_scales;
    (void)stage_conv_state; (void)stage_ssm_state; (void)stage_ssm_scales;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out; (void)bsz; (void)seqlen;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)staged_mode; (void)mode; (void)fp32_mask; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_and_norm_inject_prefill_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, const void* inject_w, int32_t inject_is_bf16,
    float rms_eps, float* post_out, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream) {
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32;
    (void)next_hc_norm_w; (void)inject_w; (void)inject_is_bf16;
    (void)rms_eps; (void)post_out; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_down_up_int8_f16inj_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc, const void* inject_f16,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream) {
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32;
    (void)next_hc_norm_w; (void)down_i8; (void)down_sc;
    (void)up_i8; (void)up_sc; (void)inject_f16;
    (void)rms_eps; (void)post_out; (void)mixed_f16; (void)dots_f32;
    (void)rows; (void)hidden_dim; (void)hc_mult; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_dense_bf16_qkv(
    const void* x, const void* wq, const void* wk, const void* wv,
    void* out_q, void* out_k, void* out_v,
    int32_t rows, int32_t k_dim, int32_t q_dim, int32_t kv_dim,
    es_stream_t stream) {
    (void)x; (void)wq; (void)wk; (void)wv;
    (void)out_q; (void)out_k; (void)out_v;
    (void)rows; (void)k_dim; (void)q_dim; (void)kv_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_dense_bf16_gate_up_swiglu(
    const void* x, const void* wg, const void* wu, void* out_bf16,
    int32_t rows, int32_t k_dim, int32_t inter_dim,
    es_stream_t stream) {
    (void)x; (void)wg; (void)wu; (void)out_bf16;
    (void)rows; (void)k_dim; (void)inter_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
