#ifndef ES_PREPROC_KERNELS_H
#define ES_PREPROC_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Row-major linear projection:
 * out[rows, out_dim] = x[rows, in_dim] @ w^T[out_dim, in_dim] + bias[out_dim].
 * bias may be NULL. Returns 0 on success, non-zero on invalid args or OOM. */
int32_t es_preproc_linear_f32(
    const float* x, int32_t rows, int32_t in_dim,
    const float* w, const float* bias, int32_t out_dim,
    float* out);

/* NCHW 2D convolution with optional groups and bias.
 * x: [c_in, h, w], weight: [c_out, c_in/groups, kh, kw], bias: [c_out] or NULL, out: [c_out, oh, ow].
 * Returns 0 on success, non-zero on invalid args or OOM. */
int32_t es_preproc_conv2d_nchw_f32(
    const float* x, int32_t c_in, int32_t h, int32_t w,
    const float* weight, const float* bias, int32_t c_out,
    int32_t kh, int32_t kw, int32_t stride, int32_t pad, int32_t groups,
    float* out);

/* NCHW 2D transposed convolution with optional bias.
 * x: [c_in, h, w], weight: [c_in, c_out, kh, kw], bias: [c_out] or NULL, out: [c_out, oh, ow].
 * Returns 0 on success, non-zero on invalid args or OOM. */
int32_t es_preproc_conv_transpose2d_nchw_f32(
    const float* x, int32_t c_in, int32_t h, int32_t w,
    const float* weight, const float* bias, int32_t c_out,
    int32_t kh, int32_t kw, int32_t stride, int32_t pad,
    float* out);

/* Strided multi-head scaled dot-product self-attention.
 * Q row i starts at q + i*q_stride; K/V row j start at k + j*k_stride / v + j*v_stride.
 * out: [n_q, dim] contiguous. Returns 0 on success, non-zero on invalid args or OOM. */
int32_t es_preproc_mhsa_f32(
    const float* q, int32_t q_stride,
    const float* k, int32_t k_stride,
    const float* v, int32_t v_stride,
    int32_t n_q, int32_t n_kv, int32_t dim, int32_t num_heads,
    float* out);

/* Parallel im2col producing row-major [nc, in_g*kh*kw] for pixels col0..col0+nc-1. */
int32_t es_preproc_im2col_nhwc_f32(
    const float* x_g, int32_t in_g, int32_t h, int32_t w,
    int32_t oh, int32_t ow, int32_t kh, int32_t kw,
    int32_t stride, int32_t pad, int32_t col0, int32_t nc,
    float* col_t);

/* Parallel transpose [nc, out_g] -> [out_g, out_hw] at column offset col0, plus optional bias[out_g]. */
int32_t es_preproc_transpose_add_bias_f32(
    const float* y_t, int32_t nc, int32_t out_g,
    const float* bias_g, int32_t col0, int32_t out_hw,
    float* out_g_buf);

/* Parallel scatter-add from col_t[in_hw, c_out*kh*kw] into out[c_out, oh, ow] initialized with bias. */
int32_t es_preproc_col2im_nhwc_f32(
    const float* col_t, int32_t h, int32_t w,
    int32_t c_out, int32_t oh, int32_t ow,
    int32_t kh, int32_t kw, int32_t stride, int32_t pad,
    const float* bias, float* out);

#ifdef __cplusplus
}
#endif

#endif /* ES_PREPROC_KERNELS_H */
