#include "es_kernels/image_synth_ops.h"

/* CPU-only link stubs for image-synthesis CUDA kernel symbols. */

es_status_t es_patchmatch_vote_f32(
    const float* src_rgb,
    const int32_t* nnf_xy,
    const float* nnf_dist,
    const uint8_t* mask,
    float* dst_rgb,
    int32_t w,
    int32_t h,
    int32_t patch_radius,
    float weight_sigma,
    es_stream_t stream) {
    (void)src_rgb; (void)nnf_xy; (void)nnf_dist; (void)mask; (void)dst_rgb;
    (void)w; (void)h; (void)patch_radius; (void)weight_sigma; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_jbu_mask_upsample_f32(
    const float* low_mask,
    const float* guide_rgb,
    float* out_mask,
    int32_t low_w,
    int32_t low_h,
    int32_t high_w,
    int32_t high_h,
    int32_t radius,
    float sigma_spatial,
    float sigma_range,
    es_stream_t stream) {
    (void)low_mask; (void)guide_rgb; (void)out_mask;
    (void)low_w; (void)low_h; (void)high_w; (void)high_h;
    (void)radius; (void)sigma_spatial; (void)sigma_range; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_geodesic_feather_step_f32(
    const float* dist_in,
    const float* guide_rgb,
    const uint8_t* seed_mask,
    float* dist_out,
    int32_t w,
    int32_t h,
    float spatial_step,
    float color_weight,
    es_stream_t stream) {
    (void)dist_in; (void)guide_rgb; (void)seed_mask; (void)dist_out;
    (void)w; (void)h; (void)spatial_step; (void)color_weight; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_premul_area_downscale_u8(
    const uint8_t* src_rgba,
    uint8_t* dst_rgba,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    es_stream_t stream) {
    (void)src_rgba; (void)dst_rgba;
    (void)src_w; (void)src_h; (void)dst_w; (void)dst_h; (void)stream;
    return ES_ERR_UNSUPPORTED;
}

es_status_t es_lindeberg_gauss_sep_f32(
    const float* src,
    float* tmp,
    float* dst,
    int32_t w,
    int32_t h,
    int32_t channels,
    float sigma,
    int32_t radius,
    es_stream_t stream) {
    (void)src; (void)tmp; (void)dst;
    (void)w; (void)h; (void)channels; (void)sigma; (void)radius; (void)stream;
    return ES_ERR_UNSUPPORTED;
}
