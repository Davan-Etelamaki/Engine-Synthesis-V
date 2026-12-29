// Diffusion VAE spatial resize, per-channel normalization, and residual shortcut
// CUDA kernels split from conv_vae.cu to keep translation units under 1500 LOC.
// All entry points validate arguments, use explicit streams, and avoid globals.

#include "diffusion/attn_dit/diffusion_common.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

int32_t grid_for_elems(int64_t n, int32_t block) {
    int64_t g = (n + block - 1) / block;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return static_cast<int32_t>(g);
}

__global__ void upsample2d_nearest_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t h_in,
    int32_t w_in,
    int32_t h_out,
    int32_t w_out,
    int32_t scale,
    int64_t total_out)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_out;
         idx += stride) {
        const int ow = static_cast<int>(idx % w_out);
        int64_t rem = idx / w_out;
        const int oh = static_cast<int>(rem % h_out);
        const int nc = static_cast<int>(rem / h_out);
        const int ih = oh / scale;
        const int iw = ow / scale;
        const int64_t in_idx = (static_cast<int64_t>(nc) * h_in + ih) * w_in + iw;
        out[idx] = x[in_idx];
    }
}

__global__ void channel_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ std_v,
    __nv_bfloat16* __restrict__ out,
    int32_t c,
    int32_t hw,
    int32_t inverse,
    int64_t total)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int ch = static_cast<int>((idx / hw) % c);
        const float xv = __bfloat162float(x[idx]);
        const float m = mean[ch];
        const float s = std_v[ch];
        if (!isfinite(m) || !isfinite(s) || s <= 0.0f) {
            out[idx] = __ushort_as_bfloat16(0x7FC0u);
        } else {
            const float y = inverse ? fmaf(xv, s, m) : ((xv - m) / s);
            out[idx] = __float2bfloat16_rn(y);
        }
    }
}

__global__ void qwen21_res_shortcut_dup_up_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_copy,
    __nv_bfloat16* __restrict__ out,
    int32_t in_c,
    int32_t out_c,
    int32_t h_in,
    int32_t w_in,
    int32_t h_out,
    int32_t w_out,
    int32_t factor_t,
    int32_t factor_s,
    int32_t repeats,
    int64_t total_out)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    const int64_t hw_out = static_cast<int64_t>(h_out) * w_out;
    const int64_t chw_out = static_cast<int64_t>(out_c) * hw_out;
    const int64_t ni = idx / chw_out;
    const int64_t rem0 = idx - ni * chw_out;
    const int32_t oc = static_cast<int32_t>(rem0 / hw_out);
    const int64_t rem1 = rem0 - static_cast<int64_t>(oc) * hw_out;
    const int32_t yo = static_cast<int32_t>(rem1 / w_out);
    const int32_t xo = static_cast<int32_t>(rem1 - static_cast<int64_t>(yo) * w_out);
    const int32_t yi = yo / factor_s;
    const int32_t dy = yo - yi * factor_s;
    const int32_t xi = xo / factor_s;
    const int32_t dx = xo - xi * factor_s;
    const int32_t t_sub = factor_t - 1;
    const int32_t rep_c = (((oc * factor_t + t_sub) * factor_s + dy) * factor_s + dx);
    const int32_t ic = rep_c / repeats;
    const int64_t x_idx = ((ni * in_c + ic) * h_in + yi) * w_in + xi;
    const float v = __bfloat162float(out[idx]) + __bfloat162float(x_copy[x_idx]);
    out[idx] = __float2bfloat16_rn(v);
}

__global__ void qwen21_res_shortcut_avg_down_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_copy,
    __nv_bfloat16* __restrict__ out,
    int32_t in_c,
    int32_t out_c,
    int32_t h_in,
    int32_t w_in,
    int32_t h_out,
    int32_t w_out,
    int32_t factor_t,
    int32_t factor_s,
    int32_t group_size,
    int64_t total_out)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    const int64_t hw_out = static_cast<int64_t>(h_out) * w_out;
    const int64_t chw_out = static_cast<int64_t>(out_c) * hw_out;
    const int64_t ni = idx / chw_out;
    const int64_t rem0 = idx - ni * chw_out;
    const int32_t oc = static_cast<int32_t>(rem0 / hw_out);
    const int64_t rem1 = rem0 - static_cast<int64_t>(oc) * hw_out;
    const int32_t yo = static_cast<int32_t>(rem1 / w_out);
    const int32_t xo = static_cast<int32_t>(rem1 - static_cast<int64_t>(yo) * w_out);
    const int32_t flat_base = oc * group_size;
    const int32_t t_keep = factor_t - 1;
    const int32_t y_base = yo * factor_s;
    const int32_t x_base = xo * factor_s;
    const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
    const int64_t n_base = ni * static_cast<int64_t>(in_c) * hw_in;
    float acc = 0.0f;
    for (int32_t g = 0; g < group_size; ++g) {
        const int32_t flat = flat_base + g;
        const int32_t dx = flat % factor_s;
        const int32_t q1 = flat / factor_s;
        const int32_t dy = q1 % factor_s;
        const int32_t q2 = q1 / factor_s;
        const int32_t t_sub = q2 % factor_t;
        if (t_sub != t_keep) continue;
        const int32_t ic = q2 / factor_t;
        const int64_t x_idx = n_base + static_cast<int64_t>(ic) * hw_in +
                              static_cast<int64_t>(y_base + dy) * w_in + (x_base + dx);
        acc += __bfloat162float(x_copy[x_idx]);
    }
    const float v = __bfloat162float(out[idx]) + acc / static_cast<float>(group_size);
    out[idx] = __float2bfloat16_rn(v);
}

}  // namespace

extern "C" es_status_t es_diff_upsample2d_nearest_bf16(
    const void* x,
    void* out,
    int32_t n,
    int32_t c,
    int32_t h_in,
    int32_t w_in,
    int32_t scale,
    es_stream_t stream)
{
    if (!x || !out || n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || scale <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t h_out_64 = static_cast<int64_t>(h_in) * scale;
    const int64_t w_out_64 = static_cast<int64_t>(w_in) * scale;
    if (h_out_64 > 2147483647LL || w_out_64 > 2147483647LL) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t h_out = static_cast<int32_t>(h_out_64);
    const int32_t w_out = static_cast<int32_t>(w_out_64);
    const int64_t total_out = static_cast<int64_t>(n) * c * h_out * w_out;
    const int threads = 256;
    const int blocks = grid_for_elems(total_out, threads);
    upsample2d_nearest_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        h_in, w_in, h_out, w_out, scale, total_out);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_channel_norm_bf16(
    const void* x,
    const float* mean,
    const float* std_v,
    void* out,
    int32_t n,
    int32_t c,
    int32_t hw,
    int32_t inverse,
    es_stream_t stream)
{
    if (!x || !mean || !std_v || !out || n <= 0 || c <= 0 || hw <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total = static_cast<int64_t>(n) * c * hw;
    const int threads = 256;
    const int blocks = grid_for_elems(total, threads);
    channel_norm_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        mean,
        std_v,
        static_cast<__nv_bfloat16*>(out),
        c, hw, inverse, total);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_qwen21_res_shortcut_bf16(
    const void* x_copy,
    void* out,
    int32_t n,
    int32_t in_c,
    int32_t out_c,
    int32_t h_in,
    int32_t w_in,
    int32_t factor_t,
    int32_t factor_s,
    int32_t mode,
    es_stream_t stream)
{
    if (!x_copy || !out || x_copy == out) return ES_ERR_INVALID_ARG;
    if (n <= 0 || in_c <= 0 || out_c <= 0 || h_in <= 0 || w_in <= 0) return ES_ERR_INVALID_ARG;
    if (factor_t <= 0 || factor_t > 16 || factor_s <= 0 || factor_s > 16) return ES_ERR_INVALID_ARG;
    if (mode != 0 && mode != 1) return ES_ERR_INVALID_ARG;
    const int64_t factor = static_cast<int64_t>(factor_t) * factor_s * factor_s;
    const int threads = 256;
    if (mode == 0) {
        const int64_t num = static_cast<int64_t>(out_c) * factor;
        if (num > 2147483647LL || (num % in_c) != 0) return ES_ERR_INVALID_ARG;
        const int64_t h_out_64 = static_cast<int64_t>(h_in) * factor_s;
        const int64_t w_out_64 = static_cast<int64_t>(w_in) * factor_s;
        if (h_out_64 > 2147483647LL || w_out_64 > 2147483647LL) return ES_ERR_INVALID_ARG;
        const int64_t hw_out_64 = h_out_64 * w_out_64;
        if (hw_out_64 > 0 && static_cast<int64_t>(out_c) > (INT64_MAX / hw_out_64)) return ES_ERR_INVALID_ARG;
        const int64_t chw_out_64 = static_cast<int64_t>(out_c) * hw_out_64;
        if (chw_out_64 > 0 && static_cast<int64_t>(n) > (INT64_MAX / chw_out_64)) return ES_ERR_INVALID_ARG;
        const int64_t total_out = static_cast<int64_t>(n) * chw_out_64;
        const int64_t blocks = (total_out + threads - 1) / threads;
        if (blocks <= 0 || blocks > 2147483647LL) return ES_ERR_INVALID_ARG;
        const int32_t repeats = static_cast<int32_t>(num / in_c);
        qwen21_res_shortcut_dup_up_bf16_kernel<<<static_cast<unsigned>(blocks), threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(x_copy), static_cast<__nv_bfloat16*>(out),
            in_c, out_c, h_in, w_in, static_cast<int32_t>(h_out_64), static_cast<int32_t>(w_out_64),
            factor_t, factor_s, repeats, total_out);
    } else {
        if ((h_in % factor_s) != 0 || (w_in % factor_s) != 0) return ES_ERR_INVALID_ARG;
        const int64_t num = static_cast<int64_t>(in_c) * factor;
        if (num > 2147483647LL || (num % out_c) != 0) return ES_ERR_INVALID_ARG;
        const int32_t h_out = h_in / factor_s;
        const int32_t w_out = w_in / factor_s;
        const int64_t hw_out_64 = static_cast<int64_t>(h_out) * w_out;
        const int64_t chw_out_64 = static_cast<int64_t>(out_c) * hw_out_64;
        if (chw_out_64 > 0 && static_cast<int64_t>(n) > (INT64_MAX / chw_out_64)) return ES_ERR_INVALID_ARG;
        const int64_t total_out = static_cast<int64_t>(n) * chw_out_64;
        const int64_t blocks = (total_out + threads - 1) / threads;
        if (blocks <= 0 || blocks > 2147483647LL) return ES_ERR_INVALID_ARG;
        const int32_t group_size = static_cast<int32_t>(num / out_c);
        qwen21_res_shortcut_avg_down_bf16_kernel<<<static_cast<unsigned>(blocks), threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            static_cast<const __nv_bfloat16*>(x_copy), static_cast<__nv_bfloat16*>(out),
            in_c, out_c, h_in, w_in, h_out, w_out,
            factor_t, factor_s, group_size, total_out);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
