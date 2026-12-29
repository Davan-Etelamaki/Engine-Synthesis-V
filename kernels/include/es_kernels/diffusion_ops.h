#ifndef ES_KERNELS_DIFFUSION_OPS_H
#define ES_KERNELS_DIFFUSION_OPS_H

#include "types.h"
#include "image_synth_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Row-strided fused gated MLP activation in BF16 with FP32 arithmetic (zero copy).
 * input:    BF16 [rows, row_stride]
 * gate_off: column offset of gate slice [inter_dim] within each row
 * up_off:   column offset of up slice [inter_dim] within each row
 * out:      BF16 [rows, inter_dim] (must not alias input)
 * use_gelu == 0: out = silu(gate) * up; != 0: out = gelu_tanh(gate) * up. */
es_status_t es_diff_swiglu_strided_bf16(
    const void* input,
    int32_t row_stride,
    int32_t gate_off,
    int32_t up_off,
    void* out,
    int32_t rows,
    int32_t inter_dim,
    int32_t use_gelu,
    es_stream_t stream);

/* GPU FreeU spectral balance directly in BF16 (FP32 arithmetic, zero host bounce).
 * backbone_in/out: BF16 [b_ch, h, w] (may both be NULL to skip; in-place allowed).
 *   Scales first b_ch/2 channels by b_gain, copies remaining channels unchanged.
 * skip_in/out: BF16 [s_ch, h, w] (may both be NULL to skip; must be out-of-place).
 *   Separable 3-tap [0.25, 0.5, 0.25] low-pass with replicate borders;
 *   out = s_gain * low + (orig - low). */
es_status_t es_diff_spectral_balance_bf16(
    const void* backbone_in,
    void* backbone_out,
    int32_t b_ch,
    const void* skip_in,
    void* skip_out,
    int32_t s_ch,
    int32_t h,
    int32_t w,
    float b_gain,
    float s_gain,
    es_stream_t stream);

/* GPU NCHW bilinear latent resize in FP32 (align-corners matching CPU pipelines).
 * src: FP32 [c, src_h, src_w]; dst: FP32 [c, dst_h, dst_w].
 * src == dst is allowed only when src_h == dst_h && src_w == dst_w (no-op). */
es_status_t es_diff_resize_nchw_bilinear_f32(
    const float* src,
    float* dst,
    int32_t c,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_h,
    int32_t dst_w,
    es_stream_t stream);

/* Inpaint blend in FP32 with 1-channel spatial mask broadcast [hw] and optional
 * GPU soft-blend shaping matching compute_soft_blend_mask.
 * x_next, known, out: FP32 [c, hw] (x_next == out allowed).
 * mask_1ch:           FP32 [hw]. */
es_status_t es_diff_inpaint_blend_spatial_f32(
    const float* x_next,
    const float* known,
    const float* mask_1ch,
    float* out,
    int32_t c,
    int32_t hw,
    int32_t soft_enabled,
    float step_frac,
    float schedule_bias,
    float transition_contrast,
    float preservation_strength,
    es_stream_t stream);

/* GPU relative-L1 distance reduction for TeaCache / FBCache in FP64 accumulation.
 * Computes *d_out_rel_l1 = sum(|curr - prev|) / (sum(|prev|) + norm_eps).
 * d_tmp_pair: optional caller-owned 2-double device scratch for multi-CTA parallel
 *   reduction (NULL falls back to single-CTA deterministic reduction).
 * Propagates qNaN to *d_out_rel_l1 if any element in curr or prev is non-finite. */
es_status_t es_diff_rel_l1_delta_f32(
    const float* curr,
    const float* prev,
    int64_t n,
    double norm_eps,
    float* d_out_rel_l1,
    double* d_tmp_pair,
    es_stream_t stream);

/* Fused 4-way BF16 KV image-token scatter into cond/uncond KV buffers in 1 launch.
 * Copies img_elems BF16 values from each source buffer to:
 *   k_dst[dst_cond_off_elems .. +img_elems) = k_cond_img[0 .. +img_elems)
 *   v_dst[dst_cond_off_elems .. +img_elems) = v_cond_img[0 .. +img_elems)
 *   k_dst[dst_unc_off_elems  .. +img_elems) = k_unc_img[0 .. +img_elems)
 *   v_dst[dst_unc_off_elems  .. +img_elems) = v_unc_img[0 .. +img_elems)
 * Uses vectorized 16B uint4 transfers when all 8 endpoints are 16B aligned.
 * Rejects NULL pointers, negative offsets, img_elems <= 0, or any dest/dest or dest/src overlap. */
es_status_t es_diff_scatter_kv_pair_bf16(
    void* k_dst,
    void* v_dst,
    const void* k_cond_img,
    const void* v_cond_img,
    const void* k_unc_img,
    const void* v_unc_img,
    int64_t dst_cond_off_elems,
    int64_t dst_unc_off_elems,
    int64_t img_elems,
    es_stream_t stream);

/* Pack [64, H, W] BF16 control latent + optional [H, W] F32 raw_mask + optional
 * [64, H, W] BF16 init latent directly on device into [H*W, 129] BF16 tokens:
 *   ch[0..63]   = ctrl_nchw_bf16[c, t]
 *   ch[64]      = keep = (raw_mask_hw != NULL) ? (1.0f - raw_mask_hw[t]) : 1.0f
 *   ch[65..128] = (init_nchw_bf16 != NULL) ? (init_nchw_bf16[c, t] * keep) : 0.0f
 * Requires z_ch == 64, hw > 0, non-aliasing output. Writes qNaN across all 129 channels
 * of any token whose raw_mask_hw[t] is non-finite or outside [0.0f, 1.0f]. */
es_status_t es_diff_pack_control_129_bf16(
    const void* ctrl_nchw_bf16,
    const float* raw_mask_hw,
    const void* init_nchw_bf16,
    void* out_tok_129_bf16,
    int32_t z_ch,
    int32_t hw,
    es_stream_t stream);

/* Record a keyframe FP32 tensor [n] into a device TaylorSeer derivative ring buffer
 * of shape [order + 1, n] (row-major, zero-initialized before the first record):
 *   slot 0 = latest f(t_0)
 *   slot k = exact k-th local Taylor derivative f^(k)(t_0) matching FeatureForecastCache
 *            for uniform keyframe spacing step_gap > 0 (Newton backward divided differences
 *            converted to the local power basis in FP64).
 * Callers advance order monotonically from 0 on keyframe 0 up to max_order (<= 4) as
 * keyframes accumulate. Writes qNaN across all slots [0..order] of any non-finite element. */
es_status_t es_diff_taylorseer_record_f32(
    const float* curr,
    float* ring_buf,
    int32_t order,
    int32_t step_gap,
    int64_t n,
    es_stream_t stream);

/* Evaluate the truncated Taylor polynomial stored in ring_buf [valid_order + 1, n]:
 *   out[i] = sum_{k=0}^{valid_order} (ring_buf[k*n + i] / k!) * delta_steps^k
 * Computed in FP64 (exact match to FeatureForecastCache.forecast_step).
 * Requires valid_order in [0, 4], delta_steps >= 0, n > 0, non-aliasing out. */
es_status_t es_diff_taylorseer_forecast_f32(
    const float* ring_buf,
    float* out,
    int32_t valid_order,
    int32_t delta_steps,
    int64_t n,
    es_stream_t stream);

/* GPU-resident Perturbed-Attention Guidance (PAG) combine in FP32:
 *   When uncond != NULL:
 *     out = cond + (cfg_scale - 1.0) * (cond - uncond) + pag_scale * (cond - pert)
 *         = uncond + cfg_scale * (cond - uncond) + pag_scale * (cond - pert)
 *   When uncond == NULL (single-branch PAG):
 *     out = cond + pag_scale * (cond - pert)
 * Exact in-place out == cond / uncond / pert is allowed; partial overlaps are rejected. */
es_status_t es_diff_pag_combine_f32(
    const float* cond,
    const float* uncond,
    const float* pert,
    float* out,
    float cfg_scale,
    float pag_scale,
    int64_t n,
    es_stream_t stream);

/* GPU-resident CFG-Zero* optimal-scale guidance in FP32 (matching optimal_projection_scale_f64):
 *   s*  = (||uncond||_2^2 == 0) ? 0.0 : (<cond, uncond> / (||uncond||_2^2 + 1e-8))
 *   out = s* * uncond + cfg_scale * (cond - s* * uncond)
 * Inner products and s* use FP64 accumulation. d_tmp_pair is an optional caller-owned
 * 2-double device scratch buffer for multi-CTA parallel reduction (NULL or small n uses
 * a single-CTA deterministic kernel). Propagates qNaN if any input is non-finite. */
es_status_t es_diff_cfg_zero_star_f32(
    const float* cond,
    const float* uncond,
    float* out,
    float cfg_scale,
    double* d_tmp_pair,
    int64_t n,
    es_stream_t stream);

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

#endif /* ES_KERNELS_DIFFUSION_OPS_H */
