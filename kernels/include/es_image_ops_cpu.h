#ifndef ES_IMAGE_OPS_CPU_H
#define ES_IMAGE_OPS_CPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Portable multi-threaded CPU RGBA u8 image-ops fallback (interleaved [h, w, 4],
 * optional u8 [h, w] mask where NULL = full canvas and 0..255 = linear blend).
 * All functions return 0 on success and non-zero on invalid args or OOM. */

int32_t es_img_tone_rgba_u8(
    const uint8_t* src,
    uint8_t* dst,
    const uint8_t* mask,
    int32_t w,
    int32_t h,
    const float* params_24,
    const uint8_t* lut_rgb_768);

int32_t es_img_blur_sharpen_rgba_u8(
    const uint8_t* src,
    uint8_t* dst,
    const uint8_t* mask,
    int32_t w,
    int32_t h,
    int32_t mode,
    float radius,
    float amount,
    float threshold,
    float angle_deg);

int32_t es_img_fx_rgba_u8(
    const uint8_t* src,
    uint8_t* dst,
    const uint8_t* mask,
    int32_t w,
    int32_t h,
    int32_t mode,
    const float* params_12,
    const uint8_t* lut_rgb_768);

int32_t es_img_warp_rgba_u8(
    const uint8_t* src,
    uint8_t* dst,
    int32_t w,
    int32_t h,
    int32_t mode,
    const float* inv_h_9,
    const float* strokes_7n,
    int32_t num_strokes);

int32_t es_img_select_morph_u8(
    const uint8_t* rgba,
    const uint8_t* mask_a,
    const uint8_t* mask_b,
    uint8_t* dst_mask,
    int32_t w,
    int32_t h,
    int32_t mode,
    const float* params_8);

int32_t es_img_retouch_rgba_u8(
    const uint8_t* src,
    uint8_t* dst,
    const uint8_t* mask,
    int32_t w,
    int32_t h,
    int32_t mode,
    const float* params_12,
    const float* pts_2n,
    int32_t num_pts);

#ifdef __cplusplus
}
#endif

#endif /* ES_IMAGE_OPS_CPU_H */
