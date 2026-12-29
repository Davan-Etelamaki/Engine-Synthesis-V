#include "es_kernels/nemochonk.h"

/* CPU-only link stubs for NemoChonk kernels (nemochonk). */

es_status_t es_nc_clamped_squared_relu_f16(
    const void* x_f16, void* out_f16, int64_t numel, float scale,
    es_stream_t stream) {
    (void)x_f16; (void)out_f16; (void)numel; (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_attn_prewarm_scratch(
    int32_t max_batch_size,
    int32_t max_q_heads,
    int32_t max_head_dim,
    es_stream_t stream) {
    (void)max_batch_size; (void)max_q_heads; (void)max_head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_indexer_prewarm_scratch(
    int32_t max_batch_size,
    es_stream_t stream) {
    (void)max_batch_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_idx; (void)k_idx_cache_ptrs; (void)weights; (void)out_topk;
    (void)d_slot_ids; (void)d_positions; (void)batch_size; (void)h_idx;
    (void)d_idx; (void)topk; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_idx; (void)k_idx; (void)w_idx; (void)out_topk_indices;
    (void)num_queries; (void)kv_len; (void)q_pos_offset; (void)h_idx;
    (void)d_idx; (void)topk; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)k_in; (void)v_in; (void)idx_k_in; (void)k_cache_ptrs;
    (void)v_cache_ptrs; (void)idx_k_cache_ptrs; (void)d_slot_ids;
    (void)d_positions; (void)batch_size; (void)kv_dim; (void)idx_dim;
    (void)kv_cap; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_f16; (void)k_cache_ptrs; (void)v_cache_ptrs; (void)idx_topk;
    (void)out_f16; (void)d_slot_ids; (void)d_positions; (void)batch_size;
    (void)q_heads; (void)kv_heads; (void)head_dim; (void)topk; (void)sm_scale;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_f16; (void)k_cache_f16; (void)v_cache_f16; (void)idx_topk;
    (void)out_f16; (void)rows; (void)kv_len; (void)q_heads; (void)kv_heads;
    (void)head_dim; (void)topk; (void)sm_scale; (void)q_pos_offset;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_embed_lookup_int8_w32_f16(
    const int32_t* token_ids, const int8_t* weight_i8, const void* scales_f16, void* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t vocab_size, es_stream_t stream) {
    (void)token_ids; (void)weight_i8; (void)scales_f16; (void)out_f16;
    (void)rows; (void)hidden_dim; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_in; (void)k_in; (void)v_in; (void)w_beta; (void)w_decay;
    (void)wo_gate; (void)conv_w_q; (void)conv_w_k; (void)conv_w_v;
    (void)a_log; (void)dt_bias; (void)o_norm; (void)conv_state_q_ptrs;
    (void)conv_state_k_ptrs; (void)conv_state_v_ptrs; (void)ssm_state_ptrs;
    (void)out; (void)d_slot_ids; (void)batch_size; (void)h_v; (void)d_k;
    (void)d_v; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_in; (void)k_in; (void)v_in; (void)w_beta; (void)w_decay;
    (void)wo_gate; (void)conv_w_q; (void)conv_w_k; (void)conv_w_v;
    (void)a_log; (void)dt_bias; (void)o_norm; (void)conv_state_q;
    (void)conv_state_k; (void)conv_state_v; (void)ssm_state; (void)out;
    (void)batch_size; (void)seq_len; (void)h_v; (void)d_k; (void)d_v;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_in; (void)k_in; (void)v_in; (void)w_beta; (void)w_decay;
    (void)wo_gate; (void)conv_w_q; (void)conv_w_k; (void)conv_w_v;
    (void)a_log; (void)dt_bias; (void)o_norm; (void)conv_state_q_ptrs;
    (void)conv_state_k_ptrs; (void)conv_state_v_ptrs; (void)ssm_state_ptrs;
    (void)verify_conv_q_ptrs; (void)verify_conv_k_ptrs;
    (void)verify_conv_v_ptrs; (void)verify_ssm_ptrs; (void)out;
    (void)d_slot_ids; (void)stride; (void)h_v; (void)d_k; (void)d_v;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)x_f16; (void)trellis; (void)suh_f16; (void)svh_f16; (void)y_f16;
    (void)rows; (void)k_dim; (void)n_dim; (void)bpw; (void)pool_id; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_gemv_4b6b_fused_f16(
    const void* x_f16,
    const es_nc_gemv_proj_t* projs,
    int32_t num_projs,
    int32_t rows,
    int32_t k_dim,
    int32_t pool_id,
    es_stream_t stream) {
    (void)x_f16; (void)projs; (void)num_projs; (void)rows; (void)k_dim;
    (void)pool_id; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_gemv_4b6b_prewarm_scratch(
    int32_t max_rows,
    int32_t max_sum_n,
    int32_t max_splitk,
    es_stream_t stream) {
    (void)max_rows; (void)max_sum_n; (void)max_splitk; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)x_f16; (void)trellis; (void)suh_f16; (void)svh_f16; (void)y_f16;
    (void)rows; (void)k_dim; (void)n_dim; (void)grid_ctas; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_gemv_exl3_mul24_decode_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bpw,
    es_stream_t stream) {
    (void)x_f16; (void)trellis; (void)suh_f16; (void)svh_f16; (void)y_f16;
    (void)k_dim; (void)n_dim; (void)bpw; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_gemv_int8_w32_f16(
    const void* x_f16, const int8_t* weight_i8, const void* scales_f16, void* y_f16,
    int32_t rows, int32_t k_dim, int32_t n_dim, es_stream_t stream) {
    (void)x_f16; (void)weight_i8; (void)scales_f16; (void)y_f16; (void)rows;
    (void)k_dim; (void)n_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_layernorm_bias_f16(
    const void* x_f16, const void* weight_f16, const void* bias_f16, void* out_f16,
    int32_t rows, int32_t hidden_dim, float eps, es_stream_t stream) {
    (void)x_f16; (void)weight_f16; (void)bias_f16; (void)out_f16; (void)rows;
    (void)hidden_dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)latent_in_f16; (void)moe_ids; (void)w1_trellis_ptrs;
    (void)w1_suh_ptrs; (void)w1_svh_ptrs; (void)out_act_f16; (void)rows;
    (void)top_k; (void)num_experts; (void)latent_dim; (void)moe_inter;
    (void)clamp_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)act_in_f16; (void)moe_ids; (void)moe_weights; (void)w2_trellis_ptrs;
    (void)w2_suh_ptrs; (void)w2_svh_ptrs; (void)out_sum_f16; (void)rows;
    (void)top_k; (void)num_experts; (void)moe_inter; (void)latent_dim;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_moe_mxfp4_prewarm_scratch(
    int32_t max_rows,
    int32_t latent_dim,
    es_stream_t stream) {
    (void)max_rows; (void)latent_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)latent_in_f16; (void)moe_ids; (void)w1_w_ptrs; (void)w1_sc_ptrs;
    (void)out_act_f16; (void)rows; (void)top_k; (void)num_experts;
    (void)latent_dim; (void)moe_inter; (void)clamp_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)act_in_f16; (void)moe_ids; (void)moe_weights; (void)w2_w_ptrs;
    (void)w2_sc_ptrs; (void)out_sum_f16; (void)rows; (void)top_k;
    (void)num_experts; (void)moe_inter; (void)latent_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_router_norm_sigmoid_topk_f32(
    const void* x_f16, const void* gate_f16, const float* router_biases_f32,
    int32_t* out_ids, float* out_weights,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    float routed_scale, es_stream_t stream) {
    (void)x_f16; (void)gate_f16; (void)router_biases_f32; (void)out_ids;
    (void)out_weights; (void)rows; (void)hidden_dim; (void)num_experts;
    (void)top_k; (void)routed_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_wide_res_init_f16(
    const void* embed_f16, void* state_f16,
    int32_t rows, int32_t num_residuals, int32_t hidden_dim,
    es_stream_t stream) {
    (void)embed_f16; (void)state_f16; (void)rows; (void)num_residuals;
    (void)hidden_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_wide_res_read_rmsnorm_f16(
    const void* state_f16, const float* read_logit_f32, const void* norm_weight_f16,
    void* out_f16, int32_t rows, int32_t num_residuals, int32_t hidden_dim,
    float eps, es_stream_t stream) {
    (void)state_f16; (void)read_logit_f32; (void)norm_weight_f16;
    (void)out_f16; (void)rows; (void)num_residuals; (void)hidden_dim;
    (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_wide_res_write_f16(
    void* state_f16, const void* u_f16,
    const float* write_logit_f32, const float* retention_logit_f32, float max_forget,
    int32_t rows, int32_t num_residuals, int32_t hidden_dim,
    es_stream_t stream) {
    (void)state_f16; (void)u_f16; (void)write_logit_f32;
    (void)retention_logit_f32; (void)max_forget; (void)rows;
    (void)num_residuals; (void)hidden_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_wide_res_write_read_rmsnorm_f16(
    void* state_f16, const void* u_f16,
    const float* write_logit_f32, const float* retention_logit_f32, float max_forget,
    const float* next_read_logit_f32, const void* next_norm_weight_f16, void* norm_out_f16,
    int32_t rows, int32_t num_residuals, int32_t hidden_dim, float eps,
    es_stream_t stream) {
    (void)state_f16; (void)u_f16; (void)write_logit_f32;
    (void)retention_logit_f32; (void)max_forget; (void)next_read_logit_f32;
    (void)next_norm_weight_f16; (void)norm_out_f16; (void)rows;
    (void)num_residuals; (void)hidden_dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_attn_mqa_prewarm_scratch(
    int32_t max_batch_size, int32_t max_q_heads, int32_t max_head_dim, es_stream_t stream) {
    (void)max_batch_size; (void)max_q_heads; (void)max_head_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_sparse_attn_fp8(
    const void* q_f16, const void* k_fp8, const float* k_scale,
    const void* v_fp8, const float* v_scale, const int32_t* idx_topk, void* out_f16,
    int32_t rows, int32_t kv_len, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t topk, float sm_scale, int32_t q_pos_offset, es_stream_t stream) {
    (void)q_f16; (void)k_fp8; (void)k_scale; (void)v_fp8; (void)v_scale;
    (void)idx_topk; (void)out_f16; (void)rows; (void)kv_len; (void)q_heads;
    (void)kv_heads; (void)head_dim; (void)topk; (void)sm_scale; (void)q_pos_offset;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_sparse_attn_batched_dpos_fp8(
    const void* q_f16, void* const* k_fp8_ptrs, float* const* k_scale_ptrs,
    void* const* v_fp8_ptrs, float* const* v_scale_ptrs,
    const int32_t* idx_topk, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t topk, float sm_scale, es_stream_t stream) {
    (void)q_f16; (void)k_fp8_ptrs; (void)k_scale_ptrs; (void)v_fp8_ptrs; (void)v_scale_ptrs;
    (void)idx_topk; (void)out_f16; (void)d_slot_ids; (void)d_positions;
    (void)batch_size; (void)q_heads; (void)kv_heads; (void)head_dim; (void)topk;
    (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_kv_quant_append_fp8(
    const void* k_f16, const void* v_f16, const void* idx_k_f16,
    void* k_fp8, float* k_scale, void* v_fp8, float* v_scale,
    void* idx_k_fp8, float* idx_k_scale,
    int32_t rows, int32_t dst_pos, int32_t kv_heads, int32_t head_dim,
    int32_t idx_dim, int32_t kv_cap, es_stream_t stream) {
    (void)k_f16; (void)v_f16; (void)idx_k_f16; (void)k_fp8; (void)k_scale;
    (void)v_fp8; (void)v_scale; (void)idx_k_fp8; (void)idx_k_scale;
    (void)rows; (void)dst_pos; (void)kv_heads; (void)head_dim; (void)idx_dim;
    (void)kv_cap; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_kv_append_batched_dpos_fp8(
    const void* k_f16, const void* v_f16, const void* idx_k_f16,
    void* const* k_fp8_ptrs, float* const* k_scale_ptrs,
    void* const* v_fp8_ptrs, float* const* v_scale_ptrs,
    void* const* idx_k_fp8_ptrs, float* const* idx_k_scale_ptrs,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t kv_heads, int32_t head_dim,
    int32_t idx_dim, int32_t kv_cap, es_stream_t stream) {
    (void)k_f16; (void)v_f16; (void)idx_k_f16; (void)k_fp8_ptrs; (void)k_scale_ptrs;
    (void)v_fp8_ptrs; (void)v_scale_ptrs; (void)idx_k_fp8_ptrs; (void)idx_k_scale_ptrs;
    (void)d_slot_ids; (void)d_positions; (void)batch_size; (void)kv_heads;
    (void)head_dim; (void)idx_dim; (void)kv_cap; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_indexer_fp8_prewarm_scratch(
    int32_t max_batch_size, es_stream_t stream) {
    (void)max_batch_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_indexer_topk_fp8(
    const void* q_idx_f16, const void* k_idx_fp8, const float* k_idx_scale,
    const void* w_idx_f16, int32_t* out_topk,
    int32_t num_queries, int32_t kv_len, int32_t q_pos_offset,
    int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream) {
    (void)q_idx_f16; (void)k_idx_fp8; (void)k_idx_scale; (void)w_idx_f16;
    (void)out_topk; (void)num_queries; (void)kv_len; (void)q_pos_offset;
    (void)h_idx; (void)d_idx; (void)topk; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_dsa_indexer_topk_batched_dpos_fp8(
    const void* q_idx_f16, void* const* k_idx_fp8_ptrs, float* const* k_idx_scale_ptrs,
    const void* w_idx_f16, int32_t* out_topk,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream) {
    (void)q_idx_f16; (void)k_idx_fp8_ptrs; (void)k_idx_scale_ptrs; (void)w_idx_f16;
    (void)out_topk; (void)d_slot_ids; (void)d_positions; (void)batch_size;
    (void)h_idx; (void)d_idx; (void)topk; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_gemm_4b6b_prefill_f16(
    const void* x_f16, const void* trellis, const void* suh_f16, const void* svh_f16,
    void* work_x_f16, void* y_f16, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bpw, es_stream_t stream) {
    (void)x_f16; (void)trellis; (void)suh_f16; (void)svh_f16; (void)work_x_f16;
    (void)y_f16; (void)rows; (void)k_dim; (void)n_dim; (void)bpw; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_gemv_dense_pair_f16(
    const void* x_f16,
    const void* w_a_f16, void* y_a_f16, int32_t n_a,
    const void* w_b_f16, void* y_b_f16, int32_t n_b,
    int32_t rows, int32_t k_dim, es_stream_t stream) {
    (void)x_f16; (void)w_a_f16; (void)y_a_f16; (void)n_a;
    (void)w_b_f16; (void)y_b_f16; (void)n_b; (void)rows; (void)k_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)state_f16; (void)u_f16; (void)write_logit_f32; (void)retention_logit_f32;
    (void)max_forget; (void)shortcut_read_logit_f32; (void)shortcut_norm_weight_f16;
    (void)shortcut_out_f16; (void)next_read_logit_f32; (void)next_norm_weight_f16;
    (void)norm_out_f16; (void)rows; (void)num_residuals; (void)hidden_dim;
    (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)n_gdp; (void)sid; (void)t_idx; (void)conv_q_bytes; (void)conv_k_bytes;
    (void)conv_v_bytes; (void)ssm_bytes; (void)dst_conv_q_ptrs; (void)dst_conv_k_ptrs;
    (void)dst_conv_v_ptrs; (void)dst_ssm_ptrs; (void)verify_conv_q_ptrs;
    (void)verify_conv_k_ptrs; (void)verify_conv_v_ptrs; (void)verify_ssm_ptrs;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)n_gdp; (void)sid; (void)conv_q_bytes; (void)conv_k_bytes;
    (void)conv_v_bytes; (void)ssm_bytes; (void)dst_conv_q_ptrs; (void)dst_conv_k_ptrs;
    (void)dst_conv_v_ptrs; (void)dst_ssm_ptrs; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)n_gdp; (void)sid; (void)conv_q_bytes; (void)conv_k_bytes;
    (void)conv_v_bytes; (void)ssm_bytes; (void)dst_conv_q_ptrs; (void)dst_conv_k_ptrs;
    (void)dst_conv_v_ptrs; (void)dst_ssm_ptrs; (void)src_conv_q_ptrs;
    (void)src_conv_k_ptrs; (void)src_conv_v_ptrs; (void)src_ssm_ptrs;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)x_f16; (void)trellis; (void)suh_f16; (void)svh_f16;
    (void)shortlist_blocks; (void)num_short_blocks; (void)k_dim; (void)n_dim;
    (void)out_token_id; (void)scratch_vals; (void)scratch_ids; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)x_f16; (void)active_w_i8; (void)active_scales_f32; (void)active_token_ids;
    (void)active_cap; (void)k_dim; (void)out_token_id;
    (void)scratch_vals; (void)scratch_ids; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_quant_f16_to_fp8_e4m3_rowwise(
    const void* src_f16,
    void* dst_fp8,
    float* row_scales_f32,
    int32_t rows,
    int32_t cols,
    es_stream_t stream) {
    (void)src_f16; (void)dst_fp8; (void)row_scales_f32;
    (void)rows; (void)cols; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_gemv_fp8_e4m3_rowwise_f16(
    const void* x_f16,
    const void* w_fp8,
    const float* row_scales_f32,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream) {
    (void)x_f16; (void)w_fp8; (void)row_scales_f32; (void)y_f16;
    (void)rows; (void)k_dim; (void)n_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_nc_gdp_wy_prewarm_scratch(
    int32_t max_batch_size,
    int32_t max_seq_len,
    int32_t h_v,
    es_stream_t stream) {
    (void)max_batch_size; (void)max_seq_len; (void)h_v; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_in; (void)k_in; (void)v_in; (void)w_beta; (void)w_decay;
    (void)wo_gate; (void)conv_w_q; (void)conv_w_k; (void)conv_w_v;
    (void)a_log; (void)dt_bias; (void)o_norm; (void)conv_state_q_ptrs;
    (void)conv_state_k_ptrs; (void)conv_state_v_ptrs; (void)ssm_state_ptrs;
    (void)verify_conv_q_ptrs; (void)verify_conv_k_ptrs;
    (void)verify_conv_v_ptrs; (void)verify_ssm_ptrs; (void)out;
    (void)d_slot_ids; (void)batch_size; (void)slot_id_stride;
    (void)stride; (void)h_v; (void)d_k; (void)d_v; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)ssm_state; (void)u_log; (void)k_log; (void)gamma_log;
    (void)ckpt_ssm; (void)fallback_flags; (void)batch_size; (void)m_steps;
    (void)h_v; (void)d_k; (void)d_v; (void)gamma_min; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)q_norm; (void)k_norm; (void)v_in; (void)beta_in; (void)g_step_in;
    (void)ssm_in; (void)parent_idx; (void)out_raw; (void)out_node_states;
    (void)batch_size; (void)num_nodes; (void)h_v; (void)d_k; (void)d_v;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)x_f16; (void)w_planes; (void)row_scales_f16; (void)out_logits;
    (void)out_topk_ids; (void)out_topk_vals; (void)out_survivor_counts;
    (void)rows; (void)vocab_size; (void)k_dim; (void)num_planes; (void)top_k;
    (void)softcap; (void)want_full_logits; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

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
    es_stream_t stream) {
    (void)x_f16; (void)shared_suh_f16;
    (void)trellis_q; (void)svh_q_f16; (void)y_q_f16; (void)n_q; (void)bpw_q;
    (void)trellis_k; (void)svh_k_f16; (void)y_k_f16; (void)n_k; (void)bpw_k;
    (void)trellis_v; (void)svh_v_f16; (void)y_v_f16; (void)n_v; (void)bpw_v;
    (void)trellis_g; (void)svh_g_f16; (void)y_g_f16; (void)n_g; (void)bpw_g;
    (void)work_x_rot_f16; (void)rows; (void)k_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
