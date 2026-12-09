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

es_status_t es_gemv_exl3_had(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream) {
    (void)x; (void)trellis; (void)suh; (void)svh; (void)work_x; (void)y;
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
    int32_t page_size, float sm_scale, es_stream_t stream) {
    (void)q; (void)k_nvfp4; (void)k_scales_e4m3; (void)k_mean_fp16;
    (void)v_nvfp4; (void)v_scales_e4m3; (void)sealkv_fp16;
    (void)page_fp16_slot; (void)desc; (void)out;
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
    (void)page_size; (void)sm_scale; (void)stream;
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

es_status_t es_moe_experts_exl3(
    const void* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh,
    const void* const* d_gate_svh, const void* const* d_up_trellis,
    const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh,
    const void* const* d_down_svh, void* scratch, void* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t bpw, int32_t cb, es_stream_t stream) {
    (void)hidden_f16; (void)d_expert_ids; (void)d_weights;
    (void)d_gate_trellis; (void)d_gate_suh; (void)d_gate_svh;
    (void)d_up_trellis; (void)d_up_suh; (void)d_up_svh;
    (void)d_down_trellis; (void)d_down_suh; (void)d_down_svh;
    (void)scratch; (void)out_f16; (void)rows; (void)hidden_dim;
    (void)inter_dim; (void)top_k; (void)bpw; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_inject_f32(
    float* streams_f32, const float* ple_emb, const void* key_proj, const void* val_proj,
    const void* norm_key, const void* norm_qry, const void* norm_cnv, const void* conv1d,
    float* tmp_key, float* tmp_val, float* tmp_gated, float* state, float* state_next,
    const int32_t* slot_ids, int32_t rows, int32_t rps, int32_t nseg,
    int32_t ple_dim, int32_t hidden_dim, int32_t hc_mult, int32_t win, int32_t k_sz,
    int32_t dilation, int32_t norm_key_len, int32_t norm_qry_len, int32_t norm_cnv_len,
    int32_t conv_len, float eps, float gate_scale, es_stream_t stream) {
    (void)streams_f32; (void)ple_emb; (void)key_proj; (void)val_proj;
    (void)norm_key; (void)norm_qry; (void)norm_cnv; (void)conv1d;
    (void)tmp_key; (void)tmp_val; (void)tmp_gated; (void)state; (void)state_next;
    (void)slot_ids; (void)rows; (void)rps; (void)nseg;
    (void)ple_dim; (void)hidden_dim; (void)hc_mult; (void)win; (void)k_sz;
    (void)dilation; (void)norm_key_len; (void)norm_qry_len; (void)norm_cnv_len;
    (void)conv_len; (void)eps; (void)gate_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
