#ifndef ES_KERNELS_H
#define ES_KERNELS_H

/* Umbrella header for all Engine-Synthesis CUDA kernel declarations.
 * Individual .cu translation units should include only the specific
 * es_kernels/<subsystem>.h header(s) they require for differential builds. */

#include "es_kernels/types.h"
#include "es_kernels/common.h"
#include "es_kernels/diffusion.h"
#include "es_kernels/draft.h"
#include "es_kernels/eg2.h"
#include "es_kernels/gdn.h"
#include "es_kernels/gemv.h"
#include "es_kernels/gr_mix.h"
#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"
#include "es_kernels/moe.h"
#include "es_kernels/nemochonk.h"
#include "es_kernels/ops.h"
#include "es_kernels/es_kv_synth.h"
#include "es_kernels/es_gdn_ops_synth.h"
#include "es_kernels/es_gemv_moe_synth.h"
#include "es_kernels/es_gemv_moe_gap.h"
#include "es_kernels/es_gdn_tp_gap.h"

#ifdef __cplusplus
extern "C" {
#endif

/* RGBA u8 image-ops GPU kernels (interleaved [h, w, 4], optional u8 [h, w] mask). */
int32_t es_diff_img_tone_rgba_u8(const uint8_t* src, uint8_t* dst, const uint8_t* mask, int32_t w, int32_t h, const float* params_24, const uint8_t* lut_rgb_768, es_stream_t stream);
int32_t es_diff_img_blur_sharpen_rgba_u8(const uint8_t* src, uint8_t* dst, const uint8_t* mask, int32_t w, int32_t h, int32_t mode, float radius, float amount, float threshold, float angle_deg, es_stream_t stream);
int32_t es_diff_img_fx_rgba_u8(const uint8_t* src, uint8_t* dst, const uint8_t* mask, int32_t w, int32_t h, int32_t mode, const float* params_12, const uint8_t* lut_rgb_768, es_stream_t stream);
int32_t es_diff_img_warp_rgba_u8(const uint8_t* src, uint8_t* dst, int32_t w, int32_t h, int32_t mode, const float* inv_h_9, const float* strokes_7n, int32_t num_strokes, es_stream_t stream);
int32_t es_diff_img_select_morph_u8(const uint8_t* rgba, const uint8_t* mask_a, const uint8_t* mask_b, uint8_t* dst_mask, int32_t w, int32_t h, int32_t mode, const float* params_8, es_stream_t stream);
int32_t es_diff_img_retouch_rgba_u8(const uint8_t* src, uint8_t* dst, const uint8_t* mask, int32_t w, int32_t h, int32_t mode, const float* params_12, const float* pts_2n, int32_t num_pts, es_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif /* ES_KERNELS_H */
