#include "es_kernels/gemv.h"
#include "es_kernels/gr_mix.h"

/* CPU-only link stubs for GEMV and gr_mix/PLE kernels (gemv, gr_mix). */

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

es_status_t es_exlr8_tile_dequant_f32(
    const void* trellis_bytes, int32_t num_tiles, int32_t bits_code,
    int32_t codebook_id, float global_scale, void* out_f32, es_stream_t stream) {
    (void)trellis_bytes; (void)num_tiles; (void)bits_code; (void)codebook_id;
    (void)global_scale; (void)out_f32; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exlr8_tile_dequant_f16(
    const void* trellis_bytes, int32_t num_tiles, int32_t bits_code,
    int32_t codebook_id, const void* scales_f16, float global_scale, void* out_f16,
    es_stream_t stream) {
    (void)trellis_bytes; (void)num_tiles; (void)bits_code; (void)codebook_id;
    (void)scales_f16; (void)global_scale; (void)out_f16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exlr8_gemv_had(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_code, int32_t codebook_id, int32_t layout, es_stream_t stream) {
    (void)x; (void)trellis; (void)suh; (void)svh; (void)work_x; (void)y;
    (void)rows; (void)k_dim; (void)n_dim; (void)bits_code; (void)codebook_id;
    (void)layout; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exlr8_gemv_had_f16_scratch(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* w_f16_scratch, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_code, int32_t codebook_id, int32_t layout, es_stream_t stream) {
    (void)x; (void)trellis; (void)suh; (void)svh; (void)work_x; (void)w_f16_scratch; (void)y;
    (void)rows; (void)k_dim; (void)n_dim; (void)bits_code; (void)codebook_id;
    (void)layout; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exlr8_gemv_had_mixed(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_code, const uint8_t* unit_codebook_ids, int32_t num_units,
    int32_t unit_axis, int32_t layout, es_stream_t stream) {
    (void)x; (void)trellis; (void)suh; (void)svh; (void)work_x; (void)y;
    (void)rows; (void)k_dim; (void)n_dim; (void)bits_code; (void)unit_codebook_ids;
    (void)num_units; (void)unit_axis; (void)layout; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_exlr8_native_unit_dequant_f16(
    const void* unit_bytes, int32_t store, int32_t proj, int32_t hidden_dim,
    void* out_f16, es_stream_t stream) {
    (void)unit_bytes; (void)store; (void)proj; (void)hidden_dim;
    (void)out_f16; (void)stream;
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

es_status_t es_hc_expand_f32(
    const void* x_f16, float* streams_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream) {
    (void)x_f16; (void)streams_f32; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_embed_hc_expand_f32(
    const int32_t* d_token_ids, const void* embed_w, float* streams_f32,
    int32_t rows, int32_t hidden_dim, int32_t vocab_size,
    int32_t hc_mult, es_stream_t stream) {
    (void)d_token_ids; (void)embed_w; (void)streams_f32; (void)rows;
    (void)hidden_dim; (void)vocab_size; (void)hc_mult; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_mix_prewarm_scratch(es_stream_t stream) {
    (void)stream;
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

void es_set_prefill_nvfp4_enabled(int32_t enabled) { (void)enabled; }

int32_t es_get_prefill_nvfp4_enabled(void) { return 0; }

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

void es_set_nvfp4_4over6_enabled(int en) { (void)en; }

int es_get_nvfp4_4over6_enabled(void) { return 0; }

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

es_status_t es_gemv_dense_bf16_batched_kv_proj(
    const void* x, const void* const* k_ws, const void* const* v_ws,
    void* const* k_outs, void* const* v_outs, int32_t n_layers,
    int32_t rows, int32_t k_dim, int32_t kv_dim, es_stream_t stream) {
    (void)x; (void)k_ws; (void)v_ws; (void)k_outs; (void)v_outs;
    (void)n_layers; (void)rows; (void)k_dim; (void)kv_dim; (void)stream;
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

es_status_t es_gemv_exl3_had_dual_ab(
    const void* x_f16,
    const void* trellis_a,
    const void* suh_a,
    const void* svh_a,
    void* y_a_f16,
    int32_t n_a,
    int32_t bpw_a,
    const void* trellis_b,
    const void* suh_b,
    const void* svh_b,
    void* y_b_f16,
    int32_t n_b,
    int32_t bpw_b,
    const void* w_da_f16,
    void* y_da_f16,
    int32_t n_da,
    const void* w_db_f16,
    void* y_db_f16,
    int32_t n_db,
    int32_t rows,
    int32_t k,
    int32_t cb,
    es_stream_t stream) {
    (void)x_f16; (void)trellis_a; (void)suh_a; (void)svh_a; (void)y_a_f16;
    (void)n_a; (void)bpw_a; (void)trellis_b; (void)suh_b; (void)svh_b;
    (void)y_b_f16; (void)n_b; (void)bpw_b; (void)w_da_f16; (void)y_da_f16;
    (void)n_da; (void)w_db_f16; (void)y_db_f16; (void)n_db; (void)rows;
    (void)k; (void)cb; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    const uint8_t* down_i4,
    const void* down_sc,
    const uint8_t* up_i4,
    const void* up_sc,
    const void* inject_f16,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream) {
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32;
    (void)next_hc_norm_w; (void)down_i4; (void)down_sc; (void)up_i4;
    (void)up_sc; (void)inject_f16; (void)rms_eps; (void)post_out;
    (void)mixed_f16; (void)dots_f32; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_down_up_int4_fwht_f16inj_decode_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w,
    const uint8_t* down_i4, const void* down_sc,
    const uint8_t* up_i4, const void* up_sc,
    const void* inject_f16,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream) {
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32;
    (void)next_hc_norm_w; (void)down_i4; (void)down_sc; (void)up_i4;
    (void)up_sc; (void)inject_f16; (void)rms_eps; (void)post_out;
    (void)mixed_f16; (void)dots_f32; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gr_apply_down_up_int8_f16inj_batch_fast_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8,
    const void* down_sc,
    const int8_t* up_i8,
    const void* up_sc,
    const void* inject_f16,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream) {
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32;
    (void)next_hc_norm_w; (void)down_i8; (void)down_sc; (void)up_i8;
    (void)up_sc; (void)inject_f16; (void)rms_eps; (void)post_out;
    (void)mixed_f16; (void)dots_f32; (void)rows; (void)hidden_dim;
    (void)hc_mult; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quant_hc_int4_fwht128_down(
    const void* w_f16,
    uint8_t* w_i4,
    void* scales_f16,
    int32_t rows,
    int32_t cols,
    es_stream_t stream) {
    (void)w_f16; (void)w_i4; (void)scales_f16; (void)rows; (void)cols;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quantize_gr_up_fwht64_repack_i4(
    const void* src_f16,
    void* dst_i4,
    void* dst_scales_f16,
    int32_t hc_mult,
    int32_t hidden_dim,
    int32_t lowrank,
    es_stream_t stream) {
    (void)src_f16; (void)dst_i4; (void)dst_scales_f16; (void)hc_mult;
    (void)hidden_dim; (void)lowrank; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_dense_bf16_fp8(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const float* s_f32,
    void* y_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream) {
    (void)x_bf16; (void)w_fp8; (void)s_f32; (void)y_bf16; (void)rows;
    (void)k_dim; (void)n_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quant_bf16_to_int8_rowwise(
    const void* w_bf16, uint8_t* w_i8, float* scales_f32,
    int32_t rows_n, int32_t cols_k, es_stream_t stream) {
    (void)w_bf16; (void)w_i8; (void)scales_f32;
    (void)rows_n; (void)cols_k; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_dense_bf16_int8_gate_up_swiglu(
    const void* x_bf16, const uint8_t* wg_i8, const float* sg_f32,
    const uint8_t* wu_i8, const float* su_f32, void* out_bf16,
    int32_t rows, int32_t k_dim, int32_t inter_dim, es_stream_t stream) {
    (void)x_bf16; (void)wg_i8; (void)sg_f32; (void)wu_i8; (void)su_f32;
    (void)out_bf16; (void)rows; (void)k_dim; (void)inter_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_dense_bf16_int8(
    const void* x_bf16, const uint8_t* w_i8, const float* s_f32,
    void* y_bf16, int32_t rows, int32_t k_dim, int32_t n_dim,
    es_stream_t stream) {
    (void)x_bf16; (void)w_i8; (void)s_f32; (void)y_bf16;
    (void)rows; (void)k_dim; (void)n_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_dense_bf16_fp8_gate_up_swiglu(
    const void* x_bf16,
    const uint8_t* wg_fp8,
    const float* sg_f32,
    const uint8_t* wu_fp8,
    const float* su_f32,
    void* out_bf16,
    int32_t rows,
    int32_t k_dim,
    int32_t inter_dim,
    es_stream_t stream) {
    (void)x_bf16; (void)wg_fp8; (void)sg_f32; (void)wu_fp8; (void)su_f32;
    (void)out_bf16; (void)rows; (void)k_dim; (void)inter_dim; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_gemv_exl3_had_banded(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y,
    int32_t rows, int32_t k_dim, int32_t full_n_dim,
    int32_t band0_end, int32_t band1_start, int32_t band1_end,
    int32_t bits_per_weight, int32_t codebook_id, int32_t x_is_bf16, es_stream_t stream) {
    (void)x; (void)trellis; (void)suh; (void)svh; (void)work_x; (void)y;
    (void)rows; (void)k_dim; (void)full_n_dim; (void)band0_end;
    (void)band1_start; (void)band1_end; (void)bits_per_weight;
    (void)codebook_id; (void)x_is_bf16; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_commit_verify_offset_f32(
    void* conv_state_dev, const void* stage_conv_state_dev,
    int32_t keep_n, int32_t conv_win, int32_t hc_hidden, int32_t row_offset, es_stream_t stream) {
    (void)conv_state_dev; (void)stage_conv_state_dev; (void)keep_n;
    (void)conv_win; (void)hc_hidden; (void)row_offset; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_ple_inject_verify_batch_f32(
    float* streams_f32, const void* key_f16, const void* val_f16,
    const void* norm_key_w, const void* norm_query_w, const void* norm_conv_w,
    const void* conv1d_w, float* conv_state, const int32_t* d_slots,
    int32_t bsz, int32_t rows_per_seq, int32_t hidden_dim, int32_t hc_mult,
    int32_t conv_k, int32_t dilation, int32_t max_slots, float eps,
    es_stream_t stream) {
    (void)streams_f32; (void)key_f16; (void)val_f16; (void)norm_key_w;
    (void)norm_query_w; (void)norm_conv_w; (void)conv1d_w; (void)conv_state;
    (void)d_slots; (void)bsz; (void)rows_per_seq; (void)hidden_dim;
    (void)hc_mult; (void)conv_k; (void)dilation; (void)max_slots; (void)eps;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_quant_bf16_to_fp8_e4m3_rowwise(
    const void* w_bf16,
    uint8_t* w_fp8,
    float* scales_f32,
    int32_t rows_n,
    int32_t cols_k,
    es_stream_t stream) {
    (void)w_bf16; (void)w_fp8; (void)scales_f32; (void)rows_n; (void)cols_k;
    (void)stream;
    return ES_ERR_UNSUPPORTED;
}
