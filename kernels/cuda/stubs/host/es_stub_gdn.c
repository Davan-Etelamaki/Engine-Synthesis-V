#include "es_kernels/gdn.h"

/* CPU-only link stubs for gated delta net kernels (gdn). */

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

es_status_t es_gdn_gated_rmsnorm_f16(
    const void* x_f16, const void* weight_f16, const void* z_f16, void* out_f16,
    int32_t rows, int32_t num_heads, int32_t head_dim, float eps,
    int32_t unit_offset, int32_t is_sigmoid, es_stream_t stream) {
    (void)x_f16; (void)weight_f16; (void)z_f16; (void)out_f16;
    (void)rows; (void)num_heads; (void)head_dim; (void)eps;
    (void)unit_offset; (void)is_sigmoid; (void)stream;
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

es_status_t es_gdn_gated_rmsnorm_suh_had_v2_f16(
    const void* y_f16, const void* z_f16, const void* norm_w_f16,
    const void* suh_f16, void* out_f16, int32_t rows, int32_t num_heads,
    int32_t head_dim, float eps, int32_t is_sigmoid, es_stream_t stream) {
    (void)y_f16; (void)z_f16; (void)norm_w_f16;
    (void)suh_f16; (void)out_f16; (void)rows; (void)num_heads;
    (void)head_dim; (void)eps; (void)is_sigmoid; (void)stream;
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

es_status_t es_gdn_v2_prewarm_scratch(es_stream_t stream) {
    (void)stream;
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

es_status_t es_gdn_step_v2_f16state_ckpt_fused_norm_had(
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
    int32_t staged_mode, int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b; (void)base_conv_state; (void)base_ssm_state;
    (void)stage_conv_state; (void)stage_ssm_state; (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias;
    (void)d_slots; (void)out_y_scratch; (void)z_f16; (void)norm_w_f16; (void)suh_f16; (void)out_had;
    (void)norm_eps; (void)is_sigmoid; (void)bsz; (void)seqlen; (void)num_k_heads; (void)head_k_dim;
    (void)num_v_heads; (void)head_v_dim; (void)num_gdn_layers; (void)slots; (void)group_factor;
    (void)layer_idx; (void)staged_mode; (void)step_conv_stride_elems; (void)step_ssm_stride_elems; (void)stream;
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

es_status_t es_gdn_deltalog_step_f16state_fused_norm_had(
    const void* qkv, const void* a_proj, const void* b_proj,
    const void* conv_w, const void* conv_b, const void* a_log, const void* dt_bias,
    void* base_conv_state, const void* base_ssm_state, void* conv_ring,
    void* deltalog_k, void* deltalog_delta, void* deltalog_g,
    const int32_t* d_log_len, const int32_t* d_slots, const int32_t* d_parent_idx,
    void* out_y_scratch, const void* z_f16, const void* norm_w_f16, const void* suh_f16,
    void* out_had, float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t kh, int32_t vh,
    int32_t dk, int32_t dv, int32_t max_slots, int32_t window_w, int32_t layer_idx,
    es_stream_t stream) {
    (void)qkv; (void)a_proj; (void)b_proj; (void)conv_w; (void)conv_b; (void)a_log; (void)dt_bias;
    (void)base_conv_state; (void)base_ssm_state; (void)conv_ring;
    (void)deltalog_k; (void)deltalog_delta; (void)deltalog_g;
    (void)d_log_len; (void)d_slots; (void)d_parent_idx; (void)out_y_scratch;
    (void)z_f16; (void)norm_w_f16; (void)suh_f16; (void)out_had; (void)norm_eps; (void)is_sigmoid;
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

es_status_t es_gdn_state_i8_dequant_f16(
    const int8_t* ssm_i8, const void* ssm_scales, void* ssm_f16_out,
    int32_t num_rows, int32_t dv, es_stream_t stream) {
    (void)ssm_i8; (void)ssm_scales; (void)ssm_f16_out;
    (void)num_rows; (void)dv; (void)stream;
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

int es_gdn_proj_keep_capture_batch_v2(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* base_conv_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const int32_t* d_slots,
    int32_t slot,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t layer_idx,
    es_stream_t stream) {
    (void)qkv; (void)a_proj; (void)b_proj; (void)base_conv_state;
    (void)keep_qkv; (void)keep_a; (void)keep_b; (void)conv_hist_init;
    (void)d_slots; (void)slot; (void)bsz; (void)seqlen; (void)num_k_heads;
    (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)layer_idx; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

int es_gdn_step_proj_keep_batch_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    void* spare_conv_state,
    void* spare_ssm_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b; (void)base_conv_state;
    (void)base_ssm_state; (void)spare_conv_state; (void)spare_ssm_state;
    (void)keep_qkv; (void)keep_a; (void)keep_b; (void)conv_hist_init;
    (void)a_proj; (void)b_proj; (void)A_log; (void)dt_bias; (void)d_slots;
    (void)out; (void)bsz; (void)seqlen; (void)num_k_heads; (void)head_k_dim;
    (void)num_v_heads; (void)head_v_dim; (void)num_gdn_layers; (void)slots;
    (void)group_factor; (void)layer_idx; (void)state_is_f16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_v2_fp8s_state_fused_norm_had(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* base_ssm_scales,
    void* stage_conv_state,
    void* stage_ssm_state,
    void* stage_ssm_scales,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out_y_scratch,
    const void* z_f16,
    const void* norm_w_f16,
    const void* suh_f16,
    void* out_had,
    float norm_eps,
    int32_t is_sigmoid,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    int32_t mode,
    uint64_t fp32_mask,
    es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b; (void)base_conv_state;
    (void)base_ssm_state; (void)base_ssm_scales; (void)stage_conv_state;
    (void)stage_ssm_state; (void)stage_ssm_scales; (void)a_proj; (void)b_proj;
    (void)A_log; (void)dt_bias; (void)d_slots; (void)out_y_scratch;
    (void)z_f16; (void)norm_w_f16; (void)suh_f16; (void)out_had;
    (void)norm_eps; (void)is_sigmoid; (void)bsz; (void)seqlen;
    (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)staged_mode; (void)mode; (void)fp32_mask; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_step_v2_int8state_fused_norm_had(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, int8_t* base_ssm_i8, float* base_ssm_scales, uint8_t* base_ssm_err_i4,
    void* stage_conv_state, int8_t* stage_ssm_i8, float* stage_ssm_scales, uint8_t* stage_ssm_err_i4,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out_y_scratch,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16, void* out_had,
    float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream) {
    (void)qkv; (void)conv_w; (void)conv_b; (void)base_conv_state;
    (void)base_ssm_i8; (void)base_ssm_scales; (void)base_ssm_err_i4;
    (void)stage_conv_state; (void)stage_ssm_i8; (void)stage_ssm_scales;
    (void)stage_ssm_err_i4; (void)a_proj; (void)b_proj; (void)A_log;
    (void)dt_bias; (void)d_slots; (void)out_y_scratch; (void)z_f16;
    (void)norm_w_f16; (void)suh_f16; (void)out_had; (void)norm_eps;
    (void)is_sigmoid; (void)bsz; (void)seqlen; (void)num_k_heads;
    (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
    (void)num_gdn_layers; (void)slots; (void)group_factor; (void)layer_idx;
    (void)staged_mode; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gdn_pingpong_b2_f32(
    const float* src_m0, float* dst_m1, float* dst_m2,
    const float* q0, const float* k0, const float* v0,
    const float* q1, const float* k1, const float* v1,
    const float* decay0, const float* beta0,
    const float* decay1, const float* beta1,
    float* out_y0, float* out_y1, int32_t num_heads, int32_t dim,
    es_stream_t stream) {
    (void)src_m0; (void)dst_m1; (void)dst_m2;
    (void)q0; (void)k0; (void)v0; (void)q1; (void)k1; (void)v1;
    (void)decay0; (void)beta0; (void)decay1; (void)beta1;
    (void)out_y0; (void)out_y1; (void)num_heads; (void)dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
