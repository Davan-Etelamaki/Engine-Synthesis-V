#include "es_kernels/diffusion.h"
#include "es_kernels/diffusion_ops.h"

/* Embedded-build CPU-only link stubs for diffusion kernels (diffusion). */

es_status_t es_diff_groupnorm_silu_bf16(
    const void* x, const void* gamma, const void* beta, void* out,
    int32_t n, int32_t c, int32_t hw, int32_t num_groups,
    float eps, int32_t apply_silu, es_stream_t stream) {
    (void)x; (void)gamma; (void)beta; (void)out;
    (void)n; (void)c; (void)hw; (void)num_groups;
    (void)eps; (void)apply_silu; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_rmsnorm_2d_gamma_bf16(
    const void* x, const void* gamma, void* out,
    int32_t n, int32_t c, int32_t hw,
    float eps, int32_t apply_silu, es_stream_t stream) {
    (void)x; (void)gamma; (void)out;
    (void)n; (void)c; (void)hw;
    (void)eps; (void)apply_silu; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_conv2d_bf16(
    const void* x, const void* weight, const void* bias, void* out,
    int32_t n, int32_t c_in, int32_t h_in, int32_t w_in,
    int32_t c_out, int32_t kh, int32_t kw,
    int32_t stride_h, int32_t stride_w, int32_t pad_h, int32_t pad_w,
    es_stream_t stream) {
    (void)x; (void)weight; (void)bias; (void)out;
    (void)n; (void)c_in; (void)h_in; (void)w_in;
    (void)c_out; (void)kh; (void)kw;
    (void)stride_h; (void)stride_w; (void)pad_h; (void)pad_w;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_upsample2d_nearest_bf16(
    const void* x, void* out,
    int32_t n, int32_t c, int32_t h_in, int32_t w_in,
    int32_t scale, es_stream_t stream) {
    (void)x; (void)out;
    (void)n; (void)c; (void)h_in; (void)w_in;
    (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_qwen21_res_shortcut_bf16(
    const void* x_copy, void* out,
    int32_t n, int32_t in_c, int32_t out_c,
    int32_t h_in, int32_t w_in,
    int32_t factor_t, int32_t factor_s, int32_t mode,
    es_stream_t stream) {
    (void)x_copy;
    (void)out;
    (void)n;
    (void)in_c;
    (void)out_c;
    (void)h_in;
    (void)w_in;
    (void)factor_t;
    (void)factor_s;
    (void)mode;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_channel_norm_bf16(
    const void* x, const float* mean, const float* std, void* out,
    int32_t n, int32_t c, int32_t hw, int32_t inverse,
    es_stream_t stream) {
    (void)x; (void)mean; (void)std; (void)out;
    (void)n; (void)c; (void)hw; (void)inverse; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_adaln_modulate_bf16(
    const void* x, const void* shift, const void* scale, void* out,
    int32_t rows, int32_t dim, float eps, es_stream_t stream) {
    (void)x; (void)shift; (void)scale; (void)out;
    (void)rows; (void)dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_gated_residual_bf16(
    const void* residual, const void* x, const void* gate, void* out,
    int32_t rows, int32_t dim, es_stream_t stream) {
    (void)residual; (void)x; (void)gate; (void)out;
    (void)rows; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_mrope_3d_bf16(
    void* qk, const int32_t* pos_3d,
    int32_t seq_len, int32_t num_heads, int32_t head_dim,
    int32_t dim0, int32_t dim1, int32_t dim2,
    float theta, es_stream_t stream) {
    (void)qk; (void)pos_3d;
    (void)seq_len; (void)num_heads; (void)head_dim;
    (void)dim0; (void)dim1; (void)dim2; (void)theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_mrope_4d_bf16(
    void* qk, const int32_t* pos_4d,
    int32_t seq_len, int32_t num_heads, int32_t head_dim,
    int32_t dim0, int32_t dim1, int32_t dim2, int32_t dim3,
    float theta, es_stream_t stream) {
    (void)qk; (void)pos_4d;
    (void)seq_len; (void)num_heads; (void)head_dim;
    (void)dim0; (void)dim1; (void)dim2; (void)dim3; (void)theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_mrope_3d_interleaved_bf16(
    void* qk, const int32_t* pos_3d,
    int32_t seq_len, int32_t num_heads, int32_t head_dim,
    int32_t dim0, int32_t dim1, int32_t dim2,
    float theta, es_stream_t stream) {
    (void)qk; (void)pos_3d;
    (void)seq_len; (void)num_heads; (void)head_dim;
    (void)dim0; (void)dim1; (void)dim2; (void)theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_mrope_4d_interleaved_bf16(
    void* qk, const int32_t* pos_4d,
    int32_t seq_len, int32_t num_heads, int32_t head_dim,
    int32_t dim0, int32_t dim1, int32_t dim2, int32_t dim3,
    float theta, es_stream_t stream) {
    (void)qk; (void)pos_4d;
    (void)seq_len; (void)num_heads; (void)head_dim;
    (void)dim0; (void)dim1; (void)dim2; (void)dim3; (void)theta; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_causal_mmdit_sdpa_bf16(
    const void* q, const void* k, const void* v, void* out,
    int32_t q_len, int32_t kv_len, int32_t num_heads, int32_t head_dim,
    int32_t causal_prefix_len, float sm_scale, es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)out;
    (void)q_len; (void)kv_len; (void)num_heads; (void)head_dim;
    (void)causal_prefix_len; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_lora_apply_bf16(
    const void* x, void* out, const void* a_mat, const void* b_mat,
    float* tmp_rank, int32_t rows, int32_t in_dim, int32_t out_dim,
    int32_t rank, float scale, es_stream_t stream) {
    (void)x; (void)out; (void)a_mat; (void)b_mat; (void)tmp_rank;
    (void)rows; (void)in_dim; (void)out_dim; (void)rank;
    (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_cfg_combine_f32(
    const float* uncond, const float* cond, float* out,
    int64_t n, float guidance_scale, float rescale_phi, es_stream_t stream) {
    (void)uncond; (void)cond; (void)out;
    (void)n; (void)guidance_scale; (void)rescale_phi; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_flow_euler_step_f32(
    const float* x, const float* pred, float* out,
    int64_t n, float dt, es_stream_t stream) {
    (void)x; (void)pred; (void)out;
    (void)n; (void)dt; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_dpmpp_2m_step_f32(
    const float* x, const float* d_cur, const float* d_prev, float* out,
    int64_t n, float c_x, float c_cur, float c_prev, es_stream_t stream) {
    (void)x; (void)d_cur; (void)d_prev; (void)out;
    (void)n; (void)c_x; (void)c_cur; (void)c_prev; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_check_finite_bf16(
    const void* x, int64_t n, int32_t* d_nonfinite_count, es_stream_t stream) {
    (void)x; (void)n; (void)d_nonfinite_count; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_check_finite_bf16_accum(
    const void* x, int64_t n, int32_t* d_nonfinite_count, es_stream_t stream) {
    (void)x; (void)n; (void)d_nonfinite_count; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_cast_bf16_f16(
    const void* src, void* dst, int64_t n, int32_t dir, es_stream_t stream) {
    (void)src; (void)dst; (void)n; (void)dir; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_bf16_to_f16_row_prescale(
    const void* src_bf16, void* dst_f16, int32_t* d_row_exp,
    int32_t rows, int32_t cols, es_stream_t stream) {
    (void)src_bf16; (void)dst_f16; (void)d_row_exp;
    (void)rows; (void)cols; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_f16_to_bf16_row_unscale(
    const void* src_f16, void* dst_bf16, const int32_t* d_row_exp,
    int32_t rows, int32_t cols, es_stream_t stream) {
    (void)src_f16; (void)dst_bf16; (void)d_row_exp;
    (void)rows; (void)cols; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_preproc_canny_u8(
    const uint8_t* rgb_in, uint8_t* rgb_out, float* scratch_f32,
    int32_t h, int32_t w, float low_thresh, float high_thresh,
    es_stream_t stream) {
    (void)rgb_in; (void)rgb_out; (void)scratch_f32;
    (void)h; (void)w; (void)low_thresh; (void)high_thresh; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_preproc_scribble_u8(
    const uint8_t* rgb_in, uint8_t* rgb_out,
    int32_t h, int32_t w, int32_t invert, int32_t dilate_radius,
    uint8_t threshold, es_stream_t stream) {
    (void)rgb_in; (void)rgb_out;
    (void)h; (void)w; (void)invert; (void)dilate_radius;
    (void)threshold; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_preproc_softedge_u8(
    const uint8_t* rgb_in, uint8_t* rgb_out,
    int32_t h, int32_t w, float gain, int32_t mode_lineart,
    es_stream_t stream) {
    (void)rgb_in; (void)rgb_out;
    (void)h; (void)w; (void)gain; (void)mode_lineart; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_preproc_tile_u8(
    const uint8_t* rgb_in, uint8_t* rgb_out,
    int32_t h, int32_t w, int32_t blur_radius, es_stream_t stream) {
    (void)rgb_in; (void)rgb_out;
    (void)h; (void)w; (void)blur_radius; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_rmsnorm_bf16(
    const void* x, const void* weight, const void* residual_in,
    void* residual_out, void* out, int32_t rows, int32_t dim,
    float eps, int32_t add_residual, es_stream_t stream) {
    (void)x; (void)weight; (void)residual_in; (void)residual_out; (void)out;
    (void)rows; (void)dim; (void)eps; (void)add_residual; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_rmsnorm_per_head_bf16(
    void* x, const void* weight, int32_t rows, int32_t num_heads,
    int32_t head_dim, float eps, es_stream_t stream) {
    (void)x; (void)weight; (void)rows; (void)num_heads;
    (void)head_dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_layernorm_bf16(
    const void* x, const void* gamma, const void* beta, void* out,
    int32_t rows, int32_t dim, float eps, es_stream_t stream) {
    (void)x; (void)gamma; (void)beta; (void)out;
    (void)rows; (void)dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_swiglu_bf16(
    const void* gate, const void* up, void* out,
    int32_t rows, int32_t inter_dim, int32_t use_gelu, es_stream_t stream) {
    (void)gate; (void)up; (void)out;
    (void)rows; (void)inter_dim; (void)use_gelu; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_act_bf16(
    const void* x, void* out, int64_t n, int32_t act_kind, es_stream_t stream) {
    (void)x; (void)out; (void)n; (void)act_kind; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_add_bias_bf16(
    const void* a, const void* b, void* out, int32_t rows, int32_t dim,
    int32_t b_is_broadcast, float scale_b, es_stream_t stream) {
    (void)a; (void)b; (void)out; (void)rows; (void)dim;
    (void)b_is_broadcast; (void)scale_b; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_sinusoidal_embed_bf16(
    float t_val, void* out, int32_t dim, float max_period,
    float scale, int32_t flip_sin_to_cos, es_stream_t stream) {
    (void)t_val; (void)out; (void)dim; (void)max_period;
    (void)scale; (void)flip_sin_to_cos; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_tanh_bf16(
    const void* x, void* out, int64_t n, es_stream_t stream) {
    (void)x; (void)out; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_sinusoidal_embed_ex_bf16(
    const float* timesteps, void* out, int32_t batch, int32_t dim,
    float max_period, int32_t flip_sin_to_cos, int32_t denom_minus_one, es_stream_t stream) {
    (void)timesteps; (void)out; (void)batch; (void)dim;
    (void)max_period; (void)flip_sin_to_cos; (void)denom_minus_one; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_embed_lookup_bf16(
    const int32_t* d_token_ids, const void* embed_w, void* out,
    int32_t seq_len, int32_t hidden_dim, int32_t vocab_size, es_stream_t stream) {
    (void)d_token_ids; (void)embed_w; (void)out;
    (void)seq_len; (void)hidden_dim; (void)vocab_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_cast_bf16_f32(
    const void* src, void* dst, int64_t n, int32_t f32_to_bf16, es_stream_t stream) {
    (void)src; (void)dst; (void)n; (void)f32_to_bf16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_linear_bf16(
    const void* x, const void* w, const void* bias, void* out,
    int32_t rows, int32_t k_dim, int32_t n_dim, es_stream_t stream) {
    (void)x; (void)w; (void)bias; (void)out;
    (void)rows; (void)k_dim; (void)n_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_gqa_sdpa_bf16(
    const void* q, const void* k, const void* v, void* out,
    int32_t q_len, int32_t kv_len, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t is_causal, float sm_scale, es_stream_t stream) {
    (void)q; (void)k; (void)v; (void)out;
    (void)q_len; (void)kv_len; (void)num_q_heads; (void)num_kv_heads;
    (void)head_dim; (void)is_causal; (void)sm_scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_fa3_bf16(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t force_bf16_path, es_stream_t stream) {
    (void)out; (void)q; (void)k; (void)v;
    (void)batch; (void)q_len; (void)kv_len; (void)n_q_heads; (void)n_kv_heads;
    (void)head_dim; (void)scale; (void)is_causal; (void)force_bf16_path; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_fa3_fp8(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t use_hadamard, int32_t force_bf16_path,
    es_stream_t stream) {
    (void)out; (void)q; (void)k; (void)v;
    (void)batch; (void)q_len; (void)kv_len; (void)n_q_heads; (void)n_kv_heads;
    (void)head_dim; (void)scale; (void)is_causal; (void)use_hadamard; (void)force_bf16_path;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_sage_attn2_bf16(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len, int32_t n_q_heads, int32_t n_kv_heads,
    int32_t head_dim, float scale, int32_t is_causal, int32_t force_sm87_pv_bf16, es_stream_t stream) {
    (void)out; (void)q; (void)k; (void)v;
    (void)batch; (void)q_len; (void)kv_len; (void)n_q_heads; (void)n_kv_heads;
    (void)head_dim; (void)scale; (void)is_causal; (void)force_sm87_pv_bf16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_svdquant_pack_w4(
    const void* w_bf16, uint8_t* w_packed, float* w_scale, float* w_zero,
    int32_t n, int32_t k, int32_t group_size, es_stream_t stream) {
    (void)w_bf16; (void)w_packed; (void)w_scale; (void)w_zero;
    (void)n; (void)k; (void)group_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_svdquant_quant_act_w4(
    const void* x_bf16, uint8_t* x_packed, float* x_scale, float* x_zero,
    int32_t m, int32_t k, int32_t group_size, es_stream_t stream) {
    (void)x_bf16; (void)x_packed; (void)x_scale; (void)x_zero;
    (void)m; (void)k; (void)group_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_svdquant_w4a4_bf16(
    const void* x_bf16, const uint8_t* w_packed, const float* w_scale, const float* w_zero,
    const void* l1_bf16, const void* l2_bf16, const void* bias_bf16, void* out_bf16,
    uint8_t* x_packed_scratch, float* x_scale_scratch, float* x_zero_scratch, float* tmp_lr_scratch,
    int32_t m, int32_t n, int32_t k, int32_t group_size, int32_t rank, int32_t symmetric,
    es_stream_t stream) {
    (void)x_bf16; (void)w_packed; (void)w_scale; (void)w_zero;
    (void)l1_bf16; (void)l2_bf16; (void)bias_bf16; (void)out_bf16;
    (void)x_packed_scratch; (void)x_scale_scratch; (void)x_zero_scratch; (void)tmp_lr_scratch;
    (void)m; (void)n; (void)k; (void)group_size; (void)rank; (void)symmetric;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_linear_fp8_e4m3_bf16(
    const void* x_bf16, const uint8_t* w_fp8, const float* w_scale, const void* bias_bf16,
    void* out_bf16, uint8_t* x_fp8_scratch, float* x_scale_scratch,
    int32_t m, int32_t k, int32_t n, int32_t force_sm87_path, es_stream_t stream) {
    (void)x_bf16; (void)w_fp8; (void)w_scale; (void)bias_bf16;
    (void)out_bf16; (void)x_fp8_scratch; (void)x_scale_scratch;
    (void)m; (void)k; (void)n; (void)force_sm87_path; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_heun_step_f32(
    const float* x, const float* d1, const float* d2, float* out,
    int64_t n, float dt, es_stream_t stream) {
    (void)x; (void)d1; (void)d2; (void)out;
    (void)n; (void)dt; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_unipc_bh2_step_f32(
    const float* x, const float* d_cur, const float* d_prev, float* out,
    int64_t n, float alpha_prev, float sigma_prev, float alpha_cur, float sigma_cur,
    float h_prev, int32_t is_corrector, es_stream_t stream) {
    (void)x; (void)d_cur; (void)d_prev; (void)out;
    (void)n; (void)alpha_prev; (void)sigma_prev; (void)alpha_cur; (void)sigma_cur;
    (void)h_prev; (void)is_corrector; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_euler_a_step_f32(
    const float* x, const float* d, float* out,
    int64_t n, float sigma_from, float sigma_to, float eta,
    uint64_t seed, uint32_t step_idx, es_stream_t stream) {
    (void)x; (void)d; (void)out;
    (void)n; (void)sigma_from; (void)sigma_to; (void)eta;
    (void)seed; (void)step_idx; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_dpmpp_2m_sde_step_f32(
    const float* x, const float* d_cur, const float* d_prev, float* out,
    int64_t n, float sigma_prev, float sigma_cur, float h_prev, float eta,
    uint64_t seed, uint32_t step_idx, es_stream_t stream) {
    (void)x; (void)d_cur; (void)d_prev; (void)out;
    (void)n; (void)sigma_prev; (void)sigma_cur; (void)h_prev; (void)eta;
    (void)seed; (void)step_idx; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_ddim_step_f32(
    const float* x, const float* eps_pred, float* out,
    int64_t n, float alpha_bar_t, float alpha_bar_prev, float eta,
    uint64_t seed, uint32_t step_idx, es_stream_t stream) {
    (void)x; (void)eps_pred; (void)out;
    (void)n; (void)alpha_bar_t; (void)alpha_bar_prev; (void)eta;
    (void)seed; (void)step_idx; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_velocity_to_x0_f32(
    const float* x, const float* v, float* out,
    int64_t n, float sigma, es_stream_t stream) {
    (void)x; (void)v; (void)out; (void)n; (void)sigma; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_gated_res_adaln_bf16(
    const void* residual, const void* x, const void* gate,
    const void* shift, const void* scale, void* res_out, void* norm_out,
    int32_t rows, int32_t dim, float eps, es_stream_t stream) {
    (void)residual; (void)x; (void)gate; (void)shift; (void)scale;
    (void)res_out; (void)norm_out; (void)rows; (void)dim; (void)eps; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_fp8_e4m3_to_bf16(
    const uint8_t* src_fp8, void* dst_bf16, int64_t n, es_stream_t stream) {
    (void)src_fp8; (void)dst_bf16; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_transpose_2d_bf16(
    const void* src, void* dst, int32_t rows, int32_t cols, es_stream_t stream) {
    (void)src; (void)dst; (void)rows; (void)cols; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_patchify_bf16(
    const void* src, void* dst, int32_t n, int32_t c, int32_t h, int32_t w,
    int32_t patch_size, es_stream_t stream) {
    (void)src; (void)dst; (void)n; (void)c; (void)h; (void)w;
    (void)patch_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_unpatchify_bf16(
    const void* src, void* dst, int32_t n, int32_t c, int32_t h, int32_t w,
    int32_t patch_size, es_stream_t stream) {
    (void)src; (void)dst; (void)n; (void)c; (void)h; (void)w;
    (void)patch_size; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_softmax_rows_bf16(
    const void* x, const void* bias, void* out, int32_t rows, int32_t cols,
    int32_t bias_rows, float scale, es_stream_t stream) {
    (void)x; (void)bias; (void)out; (void)rows; (void)cols;
    (void)bias_rows; (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_eps_v_to_x0_f32(
    const float* x, const float* pred, float* out, int64_t n,
    float alpha, float sigma, int32_t pred_kind, es_stream_t stream) {
    (void)x; (void)pred; (void)out; (void)n;
    (void)alpha; (void)sigma; (void)pred_kind; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_edm_precond_f32(
    const float* x, const float* model_out, float* out, int64_t n,
    float c_skip, float c_out, es_stream_t stream) {
    (void)x; (void)model_out; (void)out; (void)n; (void)c_skip; (void)c_out; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_ddim_x0_to_eps_f32(
    const float* x, const float* x0, float* out, int64_t n,
    float alpha, float sigma, es_stream_t stream) {
    (void)x; (void)x0; (void)out; (void)n; (void)alpha; (void)sigma; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_fill_u16(
    uint16_t* dst, uint16_t value, int64_t n, es_stream_t stream) {
    (void)dst; (void)value; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_broadcast_f32(
    float* dst, float value, int64_t n, es_stream_t stream) {
    (void)dst; (void)value; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_lora_apply_bf16_checked(
    const void* x, void* out, const void* a_mat, const void* b_mat,
    void* tmp_rank, size_t tmp_rank_bytes, int32_t rows, int32_t in_dim,
    int32_t out_dim, int32_t rank, float scale, es_stream_t stream) {
    (void)x; (void)out; (void)a_mat; (void)b_mat;
    (void)tmp_rank; (void)tmp_rank_bytes; (void)rows; (void)in_dim;
    (void)out_dim; (void)rank; (void)scale; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_swiglu_strided_bf16(
    const void* input, int32_t row_stride, int32_t gate_off, int32_t up_off,
    void* out, int32_t rows, int32_t inter_dim, int32_t use_gelu, es_stream_t stream) {
    (void)input; (void)row_stride; (void)gate_off; (void)up_off;
    (void)out; (void)rows; (void)inter_dim; (void)use_gelu; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_spectral_balance_bf16(
    const void* backbone_in, void* backbone_out, int32_t b_ch,
    const void* skip_in, void* skip_out, int32_t s_ch,
    int32_t h, int32_t w, float b_gain, float s_gain, es_stream_t stream) {
    (void)backbone_in; (void)backbone_out; (void)b_ch;
    (void)skip_in; (void)skip_out; (void)s_ch;
    (void)h; (void)w; (void)b_gain; (void)s_gain; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_resize_nchw_bilinear_f32(
    const float* src, float* dst, int32_t c,
    int32_t src_h, int32_t src_w, int32_t dst_h, int32_t dst_w,
    es_stream_t stream) {
    (void)src; (void)dst; (void)c;
    (void)src_h; (void)src_w; (void)dst_h; (void)dst_w; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_inpaint_blend_spatial_f32(
    const float* x_next, const float* known, const float* mask_1ch, float* out,
    int32_t c, int32_t hw, int32_t soft_enabled, float step_frac,
    float schedule_bias, float transition_contrast, float preservation_strength,
    es_stream_t stream) {
    (void)x_next; (void)known; (void)mask_1ch; (void)out;
    (void)c; (void)hw; (void)soft_enabled; (void)step_frac;
    (void)schedule_bias; (void)transition_contrast; (void)preservation_strength;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_rel_l1_delta_f32(
    const float* curr, const float* prev, int64_t n, double norm_eps,
    float* d_out_rel_l1, double* d_tmp_pair, es_stream_t stream) {
    (void)curr; (void)prev; (void)n; (void)norm_eps;
    (void)d_out_rel_l1; (void)d_tmp_pair; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_scatter_kv_pair_bf16(
    void* k_dst, void* v_dst,
    const void* k_cond_img, const void* v_cond_img,
    const void* k_unc_img, const void* v_unc_img,
    int64_t dst_cond_off_elems, int64_t dst_unc_off_elems,
    int64_t img_elems, es_stream_t stream) {
    (void)k_dst; (void)v_dst; (void)k_cond_img; (void)v_cond_img;
    (void)k_unc_img; (void)v_unc_img; (void)dst_cond_off_elems;
    (void)dst_unc_off_elems; (void)img_elems; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_pack_control_129_bf16(
    const void* ctrl_nchw_bf16, const float* raw_mask_hw, const void* init_nchw_bf16,
    void* out_tok_129_bf16, int32_t z_ch, int32_t hw, es_stream_t stream) {
    (void)ctrl_nchw_bf16; (void)raw_mask_hw; (void)init_nchw_bf16;
    (void)out_tok_129_bf16; (void)z_ch; (void)hw; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_taylorseer_record_f32(
    const float* curr, float* ring_buf, int32_t order, int32_t step_gap,
    int64_t n, es_stream_t stream) {
    (void)curr; (void)ring_buf; (void)order; (void)step_gap; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_taylorseer_forecast_f32(
    const float* ring_buf, float* out, int32_t valid_order, int32_t delta_steps,
    int64_t n, es_stream_t stream) {
    (void)ring_buf; (void)out; (void)valid_order; (void)delta_steps; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_pag_combine_f32(
    const float* cond, const float* uncond, const float* pert, float* out,
    float cfg_scale, float pag_scale, int64_t n, es_stream_t stream) {
    (void)cond; (void)uncond; (void)pert; (void)out;
    (void)cfg_scale; (void)pag_scale; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_diff_cfg_zero_star_f32(
    const float* cond, const float* uncond, float* out,
    float cfg_scale, double* d_tmp_pair, int64_t n, es_stream_t stream) {
    (void)cond; (void)uncond; (void)out; (void)cfg_scale;
    (void)d_tmp_pair; (void)n; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int32_t es_diff_img_tone_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, const float* params_24, const uint8_t* lut_rgb_768,
    es_stream_t stream) {
    (void)src;
    (void)dst;
    (void)mask;
    (void)w;
    (void)h;
    (void)params_24;
    (void)lut_rgb_768;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int32_t es_diff_img_blur_sharpen_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode, float radius, float amount,
    float threshold, float angle_deg, es_stream_t stream) {
    (void)src;
    (void)dst;
    (void)mask;
    (void)w;
    (void)h;
    (void)mode;
    (void)radius;
    (void)amount;
    (void)threshold;
    (void)angle_deg;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int32_t es_diff_img_fx_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode, const float* params_12,
    const uint8_t* lut_rgb_768, es_stream_t stream) {
    (void)src;
    (void)dst;
    (void)mask;
    (void)w;
    (void)h;
    (void)mode;
    (void)params_12;
    (void)lut_rgb_768;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int32_t es_diff_img_warp_rgba_u8(
    const uint8_t* src, uint8_t* dst, int32_t w, int32_t h, int32_t mode,
    const float* inv_h_9, const float* strokes_7n, int32_t num_strokes,
    es_stream_t stream) {
    (void)src;
    (void)dst;
    (void)w;
    (void)h;
    (void)mode;
    (void)inv_h_9;
    (void)strokes_7n;
    (void)num_strokes;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int32_t es_diff_img_select_morph_u8(
    const uint8_t* rgba, const uint8_t* mask_a, const uint8_t* mask_b,
    uint8_t* dst_mask, int32_t w, int32_t h, int32_t mode,
    const float* params_8, es_stream_t stream) {
    (void)rgba;
    (void)mask_a;
    (void)mask_b;
    (void)dst_mask;
    (void)w;
    (void)h;
    (void)mode;
    (void)params_8;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int32_t es_diff_img_retouch_rgba_u8(
    const uint8_t* src, uint8_t* dst, const uint8_t* mask,
    int32_t w, int32_t h, int32_t mode, const float* params_12,
    const float* pts_2n, int32_t num_pts, es_stream_t stream) {
    (void)src;
    (void)dst;
    (void)mask;
    (void)w;
    (void)h;
    (void)mode;
    (void)params_12;
    (void)pts_2n;
    (void)num_pts;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

size_t es_diff_live_workspace_bytes(es_stream_t stream) {
    (void)stream;
    return 0;
}

uint32_t es_diff_live_lt_handle_count(es_stream_t stream) {
    (void)stream;
    return 0;
}
