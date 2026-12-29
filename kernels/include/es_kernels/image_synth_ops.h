#ifndef ES_KERNELS_IMAGE_SYNTH_OPS_H
#define ES_KERNELS_IMAGE_SYNTH_OPS_H

#include "types.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Parallel gather-based patch voting accumulation for PatchMatch inpainting.
 * src_rgb:  [h, w, 3] float32 source image.
 * nnf_xy:   [h, w, 2] int32 nearest-neighbor center coordinates (sx, sy).
 * nnf_dist: optional [h, w] float32 patch distance (NULL => uniform weight 1.0).
 * mask:     optional [h, w] uint8 hole mask (NULL => vote all; 0 => passthrough).
 * dst_rgb:  [h, w, 3] float32 output image (must not alias src_rgb).
 * patch_radius: half patch size in [0, 16].
 * weight_sigma: Gaussian similarity bandwidth (>= 0; 0 => uniform weight 1.0).
 */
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
    es_stream_t stream);

/* Fast uniform-window-skipping Joint-Bilateral Mask Upsampling.
 * low_mask:  [low_h, low_w] float32 low-res mask in [0, 1].
 * guide_rgb: [high_h, high_w, 3] float32 high-res RGB guide.
 * out_mask:  [high_h, high_w] float32 upsampled mask in [0, 1].
 * radius:    bilateral window radius in low-res pixels, in [0, 8].
 * sigma_spatial, sigma_range: strictly positive finite Gaussian sigmas.
 */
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
    es_stream_t stream);

/* Parallel gradient-weighted geodesic relaxation step for edge-aware mask feathering.
 * dist_in:   [h, w] float32 current geodesic distance field (>= 0).
 * guide_rgb: [h, w, 3] float32 RGB guide image.
 * seed_mask: optional [h, w] uint8 fixed seed mask (non-zero => clamped to 0.0).
 * dist_out:  [h, w] float32 updated geodesic distance field (must not alias dist_in).
 * spatial_step: positive finite spatial step weight.
 * color_weight: non-negative finite color-gradient weight.
 */
es_status_t es_geodesic_feather_step_f32(
    const float* dist_in,
    const float* guide_rgb,
    const uint8_t* seed_mask,
    float* dist_out,
    int32_t w,
    int32_t h,
    float spatial_step,
    float color_weight,
    es_stream_t stream);

/* Premultiplied-alpha exact area (box integration) downscaling for RGBA8 images.
 * src_rgba: [src_h, src_w, 4] uint8 source image.
 * dst_rgba: [dst_h, dst_w, 4] uint8 destination image (must not alias src_rgba).
 * Requires dst_w <= src_w and dst_h <= src_h, all > 0.
 */
es_status_t es_premul_area_downscale_u8(
    const uint8_t* src_rgba,
    uint8_t* dst_rgba,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    es_stream_t stream);

/* Separable exact discrete scale-space Gaussian convolution (horizontal + vertical).
 * src:      [h, w, channels] float32 input image (channels in [1, 4]).
 * tmp:      [h, w, channels] float32 intermediate scratch buffer (distinct from src/dst).
 * dst:      [h, w, channels] float32 output image.
 * sigma:    non-negative finite standard deviation (0 => exact copy).
 * radius:   kernel half-width in [0, 64] (0 with sigma > 0 auto-selects ceil(4*sigma)).
 */
es_status_t es_lindeberg_gauss_sep_f32(
    const float* src,
    float* tmp,
    float* dst,
    int32_t w,
    int32_t h,
    int32_t channels,
    float sigma,
    int32_t radius,
    es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_IMAGE_SYNTH_OPS_H */
