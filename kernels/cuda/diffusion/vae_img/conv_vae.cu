// Diffusion VAE and convolutional CUDA kernels: vectorized GroupNorm (+ optional SiLU),
// channel-wise RMSNorm (+ optional SiLU), tiled 1x1 and 3x3 BF16 Conv2d with FP32
// accumulation, nearest-neighbor 2D upsampling, and per-channel latent normalization.
// All entry points validate arguments, use explicit streams, and avoid globals.

#include "conv_vae_tc.cuh"
#include "common/es_stream_scratch.cuh"
#include "diffusion/attn_dit/diffusion_common.cuh"
#include "diffusion/attn_dit/diffusion_lt.cuh"
#include "es_kernels/diffusion.h"
#include "gemv/dense_nvfp4/gemv_common.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

namespace {

__device__ __forceinline__ float fast_silu_f32(float y) {
    return es_diff_internal::safe_fast_silu_f32(y);
}

__device__ __forceinline__ float2 bf162_to_f2(uint32_t packed) {
    return es_diff_internal::bf162_to_f2(packed);
}

__device__ __forceinline__ uint32_t f2_to_bf162(float2 v) {
    return es_diff_internal::f2_to_bf162(v);
}

__device__ __forceinline__ void welford_push_u4_bf16(es_diff_internal::WelfordF32& wf, const uint4& u) {
    const float2 f0 = bf162_to_f2(u.x);
    const float2 f1 = bf162_to_f2(u.y);
    const float2 f2 = bf162_to_f2(u.z);
    const float2 f3 = bf162_to_f2(u.w);
    es_diff_internal::welford_push_f32(wf, f0.x);
    es_diff_internal::welford_push_f32(wf, f0.y);
    es_diff_internal::welford_push_f32(wf, f1.x);
    es_diff_internal::welford_push_f32(wf, f1.y);
    es_diff_internal::welford_push_f32(wf, f2.x);
    es_diff_internal::welford_push_f32(wf, f2.y);
    es_diff_internal::welford_push_f32(wf, f3.x);
    es_diff_internal::welford_push_f32(wf, f3.y);
}

__global__ void groupnorm_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ out,
    int32_t c,
    int32_t hw,
    int32_t c_per_group,
    float eps,
    int32_t apply_silu,
    int32_t vec8_ok)
{
    __shared__ es_diff_internal::WelfordF32 sh_w[32];

    const int g = blockIdx.x;
    const int n_idx = blockIdx.y;
    const int c_start = g * c_per_group;
    const int64_t group_elems = static_cast<int64_t>(c_per_group) * hw;
    const int64_t base = (static_cast<int64_t>(n_idx) * c + c_start) * hw;
    const float inv_count = 1.0f / static_cast<float>(group_elems);

    es_diff_internal::WelfordF32 wf = {0.0f, 0.0f, 0.0f};

    if (vec8_ok) {
        const int64_t hw8 = hw >> 3;
        const int64_t total8 = static_cast<int64_t>(c_per_group) * hw8;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x + base);
        for (int64_t i = threadIdx.x; i < total8; i += blockDim.x) {
            welford_push_u4_bf16(wf, xv8[i]);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < group_elems; idx += blockDim.x) {
            es_diff_internal::welford_push_f32(wf, __bfloat162float(x[base + idx]));
        }
    }

    const es_diff_internal::WelfordF32 tot = es_diff_internal::block_welford_f32(wf, sh_w);
    const float mean = tot.mean;
    const float var = fmaxf(tot.m2 * inv_count, 0.0f);
    const float rstd = rsqrtf(var + eps);

    if (vec8_ok) {
        const int hw8 = hw >> 3;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x + base);
        uint4* ov8 = reinterpret_cast<uint4*>(out + base);
        for (int c_off = 0; c_off < c_per_group; ++c_off) {
            const int ch = c_start + c_off;
            const float gv = gamma ? __bfloat162float(gamma[ch]) : 1.0f;
            const float bv = beta ? __bfloat162float(beta[ch]) : 0.0f;
            const float a = gv * rstd;
            const float b = fmaf(-mean, a, bv);
            const uint4* x_ch = xv8 + static_cast<int64_t>(c_off) * hw8;
            uint4* o_ch = ov8 + static_cast<int64_t>(c_off) * hw8;
            if (apply_silu) {
                for (int p = threadIdx.x; p < hw8; p += blockDim.x) {
                    const uint4 u = x_ch[p];
                    float2 f0 = bf162_to_f2(u.x);
                    float2 f1 = bf162_to_f2(u.y);
                    float2 f2 = bf162_to_f2(u.z);
                    float2 f3 = bf162_to_f2(u.w);
                    f0.x = fast_silu_f32(fmaf(f0.x, a, b));
                    f0.y = fast_silu_f32(fmaf(f0.y, a, b));
                    f1.x = fast_silu_f32(fmaf(f1.x, a, b));
                    f1.y = fast_silu_f32(fmaf(f1.y, a, b));
                    f2.x = fast_silu_f32(fmaf(f2.x, a, b));
                    f2.y = fast_silu_f32(fmaf(f2.y, a, b));
                    f3.x = fast_silu_f32(fmaf(f3.x, a, b));
                    f3.y = fast_silu_f32(fmaf(f3.y, a, b));
                    uint4 res;
                    res.x = f2_to_bf162(f0);
                    res.y = f2_to_bf162(f1);
                    res.z = f2_to_bf162(f2);
                    res.w = f2_to_bf162(f3);
                    o_ch[p] = res;
                }
            } else {
                for (int p = threadIdx.x; p < hw8; p += blockDim.x) {
                    const uint4 u = x_ch[p];
                    float2 f0 = bf162_to_f2(u.x);
                    float2 f1 = bf162_to_f2(u.y);
                    float2 f2 = bf162_to_f2(u.z);
                    float2 f3 = bf162_to_f2(u.w);
                    f0.x = fmaf(f0.x, a, b);
                    f0.y = fmaf(f0.y, a, b);
                    f1.x = fmaf(f1.x, a, b);
                    f1.y = fmaf(f1.y, a, b);
                    f2.x = fmaf(f2.x, a, b);
                    f2.y = fmaf(f2.y, a, b);
                    f3.x = fmaf(f3.x, a, b);
                    f3.y = fmaf(f3.y, a, b);
                    uint4 res;
                    res.x = f2_to_bf162(f0);
                    res.y = f2_to_bf162(f1);
                    res.z = f2_to_bf162(f2);
                    res.w = f2_to_bf162(f3);
                    o_ch[p] = res;
                }
            }
        }
    } else {
        for (int c_off = 0; c_off < c_per_group; ++c_off) {
            const int ch = c_start + c_off;
            const float gv = gamma ? __bfloat162float(gamma[ch]) : 1.0f;
            const float bv = beta ? __bfloat162float(beta[ch]) : 0.0f;
            const float a = gv * rstd;
            const float b = fmaf(-mean, a, bv);
            const __nv_bfloat16* x_ch = x + base + static_cast<int64_t>(c_off) * hw;
            __nv_bfloat16* o_ch = out + base + static_cast<int64_t>(c_off) * hw;
            for (int p = threadIdx.x; p < hw; p += blockDim.x) {
                float y = fmaf(__bfloat162float(x_ch[p]), a, b);
                if (apply_silu) y = fast_silu_f32(y);
                o_ch[p] = __float2bfloat16_rn(y);
            }
        }
    }
}

// Multi-block split-spatial GroupNorm reduction + apply (used when num_groups * batch < SM_count).
__global__ __launch_bounds__(256) void groupnorm_split_reduce_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    es_diff_internal::WelfordF32* __restrict__ partials,
    int32_t c,
    int32_t hw,
    int32_t c_per_group,
    int32_t num_groups,
    int32_t num_splits,
    int32_t vec8_ok)
{
    __shared__ es_diff_internal::WelfordF32 sh_w[32];
    const int s = blockIdx.x;
    const int g = blockIdx.y;
    const int n_idx = blockIdx.z;
    const int64_t group_elems = static_cast<int64_t>(c_per_group) * hw;
    const int64_t base = (static_cast<int64_t>(n_idx) * c + static_cast<int64_t>(g) * c_per_group) * hw;
    es_diff_internal::WelfordF32 wf = {0.0f, 0.0f, 0.0f};
    if (vec8_ok) {
        const int64_t total8 = group_elems >> 3;
        const int64_t chunk8 = (total8 + num_splits - 1) / num_splits;
        const int64_t start8 = static_cast<int64_t>(s) * chunk8;
        const int64_t end8 = ((start8 + chunk8) < total8) ? (start8 + chunk8) : total8;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x + base);
        for (int64_t i = start8 + threadIdx.x; i < end8; i += blockDim.x) {
            welford_push_u4_bf16(wf, xv8[i]);
        }
    } else {
        const int64_t chunk = (group_elems + num_splits - 1) / num_splits;
        const int64_t start = static_cast<int64_t>(s) * chunk;
        const int64_t end = ((start + chunk) < group_elems) ? (start + chunk) : group_elems;
        for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
            es_diff_internal::welford_push_f32(wf, __bfloat162float(x[base + i]));
        }
    }
    const es_diff_internal::WelfordF32 tot = es_diff_internal::block_welford_f32(wf, sh_w);
    if (threadIdx.x == 0) {
        partials[(static_cast<int64_t>(n_idx) * num_groups + g) * num_splits + s] = tot;
    }
}

__global__ __launch_bounds__(256) void groupnorm_split_apply_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    const es_diff_internal::WelfordF32* __restrict__ partials,
    __nv_bfloat16* __restrict__ out,
    int32_t c,
    int32_t hw,
    int32_t c_per_group,
    int32_t num_groups,
    int32_t num_splits,
    float eps,
    int32_t apply_silu,
    int32_t vec8_ok)
{
    __shared__ float sh_mean;
    __shared__ float sh_rstd;
    const int s = blockIdx.x;
    const int g = blockIdx.y;
    const int n_idx = blockIdx.z;
    const int c_start = g * c_per_group;
    const int64_t group_elems = static_cast<int64_t>(c_per_group) * hw;
    const int64_t base = (static_cast<int64_t>(n_idx) * c + c_start) * hw;

    if (threadIdx.x < 32) {
        es_diff_internal::WelfordF32 wf = {0.0f, 0.0f, 0.0f};
        const es_diff_internal::WelfordF32* prow =
            partials + (static_cast<int64_t>(n_idx) * num_groups + g) * num_splits;
        if (threadIdx.x < num_splits) wf = prow[threadIdx.x];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            es_diff_internal::WelfordF32 o;
            o.count = __shfl_xor_sync(0xFFFFFFFFu, wf.count, off);
            o.mean = __shfl_xor_sync(0xFFFFFFFFu, wf.mean, off);
            o.m2 = __shfl_xor_sync(0xFFFFFFFFu, wf.m2, off);
            es_diff_internal::chan_merge_f32(wf, o);
        }
        if (threadIdx.x == 0) {
            sh_mean = wf.mean;
            const float var = fmaxf(wf.m2 / static_cast<float>(group_elems), 0.0f);
            sh_rstd = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = sh_mean;
    const float rstd = sh_rstd;

    if (vec8_ok) {
        const int64_t total8 = group_elems >> 3;
        const int64_t chunk8 = (total8 + num_splits - 1) / num_splits;
        const int64_t start8 = static_cast<int64_t>(s) * chunk8;
        const int64_t end8 = ((start8 + chunk8) < total8) ? (start8 + chunk8) : total8;
        const int64_t hw8 = hw >> 3;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x + base);
        uint4* ov8 = reinterpret_cast<uint4*>(out + base);
        for (int64_t i = start8 + threadIdx.x; i < end8; i += blockDim.x) {
            const int c_off = static_cast<int>(i / hw8);
            const int ch = c_start + c_off;
            const float gv = gamma ? __bfloat162float(gamma[ch]) : 1.0f;
            const float bv = beta ? __bfloat162float(beta[ch]) : 0.0f;
            const float a = gv * rstd;
            const float b = fmaf(-mean, a, bv);
            const uint4 u = xv8[i];
            float2 f0 = bf162_to_f2(u.x), f1 = bf162_to_f2(u.y);
            float2 f2 = bf162_to_f2(u.z), f3 = bf162_to_f2(u.w);
            f0.x = fmaf(f0.x, a, b); f0.y = fmaf(f0.y, a, b);
            f1.x = fmaf(f1.x, a, b); f1.y = fmaf(f1.y, a, b);
            f2.x = fmaf(f2.x, a, b); f2.y = fmaf(f2.y, a, b);
            f3.x = fmaf(f3.x, a, b); f3.y = fmaf(f3.y, a, b);
            if (apply_silu) {
                f0.x = fast_silu_f32(f0.x); f0.y = fast_silu_f32(f0.y);
                f1.x = fast_silu_f32(f1.x); f1.y = fast_silu_f32(f1.y);
                f2.x = fast_silu_f32(f2.x); f2.y = fast_silu_f32(f2.y);
                f3.x = fast_silu_f32(f3.x); f3.y = fast_silu_f32(f3.y);
            }
            ov8[i] = make_uint4(f2_to_bf162(f0), f2_to_bf162(f1), f2_to_bf162(f2), f2_to_bf162(f3));
        }
    } else {
        const int64_t chunk = (group_elems + num_splits - 1) / num_splits;
        const int64_t start = static_cast<int64_t>(s) * chunk;
        const int64_t end = ((start + chunk) < group_elems) ? (start + chunk) : group_elems;
        for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
            const int ch = c_start + static_cast<int>(i / hw);
            const float gv = gamma ? __bfloat162float(gamma[ch]) : 1.0f;
            const float bv = beta ? __bfloat162float(beta[ch]) : 0.0f;
            float y = fmaf(__bfloat162float(x[base + i]), gv * rstd, fmaf(-mean, gv * rstd, bv));
            if (apply_silu) y = fast_silu_f32(y);
            out[base + i] = __float2bfloat16_rn(y);
        }
    }
}

// Channel-wise RMSNorm (+ optional SiLU) across C at each spatial pixel (n, p).
// VEC2 == 0: 1 BF16 pixel/lane (TILE_P = 32), maximizes SM count for moderate hw.
// VEC2 == 1: 2 BF16 pixels/lane (TILE_P = 64) via bfloat162 for wide hw.
template <int WARPS, int VEC2>
__global__ void rmsnorm_2d_gamma_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out,
    int32_t c,
    int32_t hw,
    float eps,
    int32_t apply_silu)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int n_idx = blockIdx.y;
    const float inv_c = 1.0f / static_cast<float>(c);
    const int64_t n_base = static_cast<int64_t>(n_idx) * c * hw;

    if constexpr (VEC2 == 1) {
        __shared__ float2 sh_sum[WARPS][32];
        const int hw2 = hw >> 1;
        const int p2 = blockIdx.x * 32 + tx;
        const bool active = (p2 < hw2);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + n_base);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out + n_base);

        float2 sum_sq = make_float2(0.0f, 0.0f);
        if (active) {
            for (int ch = ty; ch < c; ch += WARPS) {
                const float2 v = __bfloat1622float2(x2[static_cast<int64_t>(ch) * hw2 + p2]);
                sum_sq.x = fmaf(v.x, v.x, sum_sq.x);
                sum_sq.y = fmaf(v.y, v.y, sum_sq.y);
            }
        }
        sh_sum[ty][tx] = sum_sq;
        __syncthreads();
        if (ty == 0) {
            float2 tot = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                tot.x += sh_sum[w][tx].x;
                tot.y += sh_sum[w][tx].y;
            }
            sh_sum[0][tx] = make_float2(rsqrtf(tot.x * inv_c + eps), rsqrtf(tot.y * inv_c + eps));
        }
        __syncthreads();
        if (active) {
            const float2 rstd = sh_sum[0][tx];
            for (int ch = ty; ch < c; ch += WARPS) {
                const int64_t off = static_cast<int64_t>(ch) * hw2 + p2;
                const float g = gamma ? __bfloat162float(gamma[ch]) : 1.0f;
                const float2 v = __bfloat1622float2(x2[off]);
                float y0 = v.x * rstd.x * g;
                float y1 = v.y * rstd.y * g;
                if (apply_silu) {
                    y0 = fast_silu_f32(y0);
                    y1 = fast_silu_f32(y1);
                }
                o2[off] = __float22bfloat162_rn(make_float2(y0, y1));
            }
        }
    } else {
        __shared__ float sh_sum[WARPS][33]; // +1 pad avoids 32-bank stride
        const int p = blockIdx.x * 32 + tx;
        const bool active = (p < hw);
        const __nv_bfloat16* xn = x + n_base;
        __nv_bfloat16* on = out + n_base;

        float sum_sq = 0.0f;
        if (active) {
            for (int ch = ty; ch < c; ch += WARPS) {
                const float v = __bfloat162float(xn[static_cast<int64_t>(ch) * hw + p]);
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
        sh_sum[ty][tx] = sum_sq;
        __syncthreads();
        if (ty == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                tot += sh_sum[w][tx];
            }
            sh_sum[0][tx] = rsqrtf(tot * inv_c + eps);
        }
        __syncthreads();
        if (active) {
            const float rstd = sh_sum[0][tx];
            for (int ch = ty; ch < c; ch += WARPS) {
                const int64_t off = static_cast<int64_t>(ch) * hw + p;
                const float g = gamma ? __bfloat162float(gamma[ch]) : 1.0f;
                float y = __bfloat162float(xn[off]) * rstd * g;
                if (apply_silu) y = fast_silu_f32(y);
                on[off] = __float2bfloat16_rn(y);
            }
        }
    }
}

// Fast shared-memory tiled pointwise 1x1 stride-1 pad-0 convolution.
// Block computes [TILE_OC=32, TILE_HW=32] using 16x16 threads (2x2 outputs/thread).
__global__ void conv2d_1x1_s1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int32_t c_in,
    int32_t c_out,
    int32_t hw)
{
    constexpr int TILE_OC = 32;
    constexpr int TILE_HW = 32;
    constexpr int TILE_IC = 16;
    __shared__ __nv_bfloat16 sh_w[TILE_OC][TILE_IC];
    __shared__ __nv_bfloat16 sh_x[TILE_IC][TILE_HW];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int hw0 = blockIdx.x * TILE_HW;
    const int oc0 = blockIdx.y * TILE_OC;
    const int n_idx = blockIdx.z;

    const int64_t x_n_off = static_cast<int64_t>(n_idx) * c_in * hw;
    const int64_t o_n_off = static_cast<int64_t>(n_idx) * c_out * hw;

    float acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int oc = oc0 + ty + i * 16;
        const float b = (bias && oc < c_out) ? __bfloat162float(bias[oc]) : 0.0f;
        acc[i][0] = b;
        acc[i][1] = b;
    }

    for (int ic0 = 0; ic0 < c_in; ic0 += TILE_IC) {
        const int ic_lim = ((ic0 + TILE_IC) <= c_in) ? TILE_IC : (c_in - ic0);
        // Load sh_w[32][16] (512 elems, 2 per thread).
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 256;
            const int wr = idx >> 4;
            const int wc = idx & 15;
            const int oc = oc0 + wr;
            const int ic = ic0 + wc;
            sh_w[wr][wc] = (oc < c_out && ic < c_in)
                ? weight[static_cast<int64_t>(oc) * c_in + ic]
                : __float2bfloat16_rn(0.0f);
        }
        // Load sh_x[16][32] (512 elems, 2 per thread).
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 256;
            const int xr = idx >> 5;
            const int xc = idx & 31;
            const int ic = ic0 + xr;
            const int p = hw0 + xc;
            sh_x[xr][xc] = (ic < c_in && p < hw)
                ? x[x_n_off + static_cast<int64_t>(ic) * hw + p]
                : __float2bfloat16_rn(0.0f);
        }
        __syncthreads();

        for (int k = 0; k < ic_lim; ++k) {
            const float w0 = __bfloat162float(sh_w[ty][k]);
            const float w1 = __bfloat162float(sh_w[ty + 16][k]);
            const float x0 = __bfloat162float(sh_x[k][tx]);
            const float x1 = __bfloat162float(sh_x[k][tx + 16]);
            acc[0][0] = fmaf(w0, x0, acc[0][0]);
            acc[0][1] = fmaf(w0, x1, acc[0][1]);
            acc[1][0] = fmaf(w1, x0, acc[1][0]);
            acc[1][1] = fmaf(w1, x1, acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int oc = oc0 + ty + i * 16;
        if (oc < c_out) {
            const int64_t o_row = o_n_off + static_cast<int64_t>(oc) * hw;
            const int p0 = hw0 + tx;
            const int p1 = hw0 + tx + 16;
            if (p0 < hw) out[o_row + p0] = __float2bfloat16_rn(acc[i][0]);
            if (p1 < hw) out[o_row + p1] = __float2bfloat16_rn(acc[i][1]);
        }
    }
}

// Fast shared-memory halo-tiled kernel for 3x3 stride-1 zero-padded convolution.
// Each block computes [OC_TILE=4, TILE_H=8, TILE_W=16] using 16x8 threads (512 blocks
// at 64x64x64), reusing each loaded 3x3 input patch across 4 output channels in registers
// and sharing pre-converted FP32 weights across all 128 threads in shared memory.
__global__ void conv2d_3x3_s1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int32_t c_in,
    int32_t h_in,
    int32_t w_in,
    int32_t c_out,
    int32_t h_out,
    int32_t w_out,
    int32_t pad_h,
    int32_t pad_w,
    int32_t tiles_w)
{
    constexpr int TILE_W = 16;
    constexpr int TILE_H = 8;
    constexpr int HALO_W = TILE_W + 2;
    constexpr int HALO_H = TILE_H + 2;
    constexpr int HALO_SZ = HALO_H * HALO_W;
    constexpr int OC_TILE = 4;
    constexpr int IC_TILE = 16;
    constexpr int BLOCK_SZ = TILE_W * TILE_H;

    __shared__ float sh_x[IC_TILE][HALO_H][HALO_W];
    __shared__ float sh_w[OC_TILE][IC_TILE][9];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;

    const int tile_x = blockIdx.x % tiles_w;
    const int tile_y = blockIdx.x / tiles_w;
    const int oc0 = blockIdx.y * OC_TILE;
    const int n_idx = blockIdx.z;

    const int oh = tile_y * TILE_H + ty;
    const int ow = tile_x * TILE_W + tx;
    const int ih0 = tile_y * TILE_H - pad_h;
    const int iw0 = tile_x * TILE_W - pad_w;

    const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
    const int64_t x_n_off = static_cast<int64_t>(n_idx) * c_in * hw_in;

    float acc[OC_TILE];
    #pragma unroll
    for (int o = 0; o < OC_TILE; ++o) {
        const int oc = oc0 + o;
        acc[o] = (bias && oc < c_out) ? __bfloat162float(bias[oc]) : 0.0f;
    }

    for (int ic0 = 0; ic0 < c_in; ic0 += IC_TILE) {
        const int ic_lim = ((ic0 + IC_TILE) <= c_in) ? IC_TILE : (c_in - ic0);
        // Load and pre-convert sh_x[IC_TILE][HALO_H][HALO_W].
        for (int s = tid; s < IC_TILE * HALO_SZ; s += BLOCK_SZ) {
            const int ic_i = s / HALO_SZ;
            const int rem = s - ic_i * HALO_SZ;
            const int sy = rem / HALO_W;
            const int sx = rem - sy * HALO_W;
            const int ic = ic0 + ic_i;
            const int ih = ih0 + sy;
            const int iw = iw0 + sx;
            float v = 0.0f;
            if (ic < c_in && ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
                v = __bfloat162float(x[x_n_off + static_cast<int64_t>(ic) * hw_in + static_cast<int64_t>(ih) * w_in + iw]);
            }
            sh_x[ic_i][sy][sx] = v;
        }
        // Load and pre-convert sh_w[OC_TILE][IC_TILE][9].
        constexpr int W_TILE_SZ = OC_TILE * IC_TILE * 9;
        for (int s = tid; s < W_TILE_SZ; s += BLOCK_SZ) {
            const int o = s / (IC_TILE * 9);
            const int rem = s - o * (IC_TILE * 9);
            const int ic_i = rem / 9;
            const int k = rem - ic_i * 9;
            const int oc = oc0 + o;
            const int ic = ic0 + ic_i;
            sh_w[o][ic_i][k] = (oc < c_out && ic < c_in)
                ? __bfloat162float(weight[(static_cast<int64_t>(oc) * c_in + ic) * 9 + k])
                : 0.0f;
        }
        __syncthreads();

        for (int ic_i = 0; ic_i < ic_lim; ++ic_i) {
            const float x00 = sh_x[ic_i][ty + 0][tx + 0];
            const float x01 = sh_x[ic_i][ty + 0][tx + 1];
            const float x02 = sh_x[ic_i][ty + 0][tx + 2];
            const float x10 = sh_x[ic_i][ty + 1][tx + 0];
            const float x11 = sh_x[ic_i][ty + 1][tx + 1];
            const float x12 = sh_x[ic_i][ty + 1][tx + 2];
            const float x20 = sh_x[ic_i][ty + 2][tx + 0];
            const float x21 = sh_x[ic_i][ty + 2][tx + 1];
            const float x22 = sh_x[ic_i][ty + 2][tx + 2];

            #pragma unroll
            for (int o = 0; o < OC_TILE; ++o) {
                float a = acc[o];
                const float* wp = sh_w[o][ic_i];
                a = fmaf(x00, wp[0], a);
                a = fmaf(x01, wp[1], a);
                a = fmaf(x02, wp[2], a);
                a = fmaf(x10, wp[3], a);
                a = fmaf(x11, wp[4], a);
                a = fmaf(x12, wp[5], a);
                a = fmaf(x20, wp[6], a);
                a = fmaf(x21, wp[7], a);
                a = fmaf(x22, wp[8], a);
                acc[o] = a;
            }
        }
        __syncthreads();
    }

    if (oh < h_out && ow < w_out) {
        const int64_t hw_out = static_cast<int64_t>(h_out) * w_out;
        const int64_t base_o = (static_cast<int64_t>(n_idx) * c_out + oc0) * hw_out +
                               static_cast<int64_t>(oh) * w_out + ow;
        #pragma unroll
        for (int o = 0; o < OC_TILE; ++o) {
            if (oc0 + o < c_out) {
                out[base_o + static_cast<int64_t>(o) * hw_out] = __float2bfloat16_rn(acc[o]);
            }
        }
    }
}

__global__ void conv2d_general_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int32_t c_in,
    int32_t h_in,
    int32_t w_in,
    int32_t c_out,
    int32_t kh,
    int32_t kw,
    int32_t stride_h,
    int32_t stride_w,
    int32_t pad_h,
    int32_t pad_w,
    int32_t h_out,
    int32_t w_out,
    int64_t total_out)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;

    const int ow = static_cast<int>(idx % w_out);
    int64_t rem = idx / w_out;
    const int oh = static_cast<int>(rem % h_out);
    rem /= h_out;
    const int oc = static_cast<int>(rem % c_out);
    const int n_idx = static_cast<int>(rem / c_out);

    const int ih_base = oh * stride_h - pad_h;
    const int iw_base = ow * stride_w - pad_w;
    const int64_t khw = static_cast<int64_t>(kh) * kw;
    const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
    const int64_t x_n_off = static_cast<int64_t>(n_idx) * c_in * hw_in;
    const int64_t w_oc_off = static_cast<int64_t>(oc) * c_in * khw;

    float acc = bias ? __bfloat162float(bias[oc]) : 0.0f;
    for (int ic = 0; ic < c_in; ++ic) {
        const __nv_bfloat16* x_plane = x + x_n_off + static_cast<int64_t>(ic) * hw_in;
        const __nv_bfloat16* w_plane = weight + w_oc_off + static_cast<int64_t>(ic) * khw;
        for (int ky = 0; ky < kh; ++ky) {
            const int ih = ih_base + ky;
            if (ih < 0 || ih >= h_in) continue;
            const __nv_bfloat16* x_row = x_plane + static_cast<int64_t>(ih) * w_in;
            const __nv_bfloat16* w_row = w_plane + static_cast<int64_t>(ky) * kw;
            for (int kx = 0; kx < kw; ++kx) {
                const int iw = iw_base + kx;
                if (iw < 0 || iw >= w_in) continue;
                acc = fmaf(__bfloat162float(x_row[iw]), __bfloat162float(w_row[kx]), acc);
            }
        }
    }
    out[idx] = __float2bfloat16_rn(acc);
}

int32_t grid_for_elems(int64_t n, int32_t block) {
    int64_t g = (n + block - 1) / block;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return static_cast<int32_t>(g);
}

constexpr size_t kConvIm2colMaxBytes = 16ULL * 1024ULL * 1024ULL;
constexpr int kConvMaxStreams = 64;

struct ConvIm2colState {
    struct RetiredNode {
        __nv_bfloat16* ptr = nullptr;
        RetiredNode* next = nullptr;
        size_t bytes = 0;
    };
    std::mutex mu;
    cudaStream_t streams[16][kConvMaxStreams] = {};
    bool valid[16][kConvMaxStreams] = {};
    __nv_bfloat16* ptrs[16][kConvMaxStreams] = {};
    size_t caps[16][kConvMaxStreams] = {};
    bool pinned[16][kConvMaxStreams] = {};
    RetiredNode* retired[16] = {};
};
ConvIm2colState& conv_im2col_state() { static ConvIm2colState st; return st; }

static void conv_im2col_drain_dev(int dev) {
    if (dev < 0 || dev >= 16) return;
    auto& st = conv_im2col_state();
    ConvIm2colState::RetiredNode* head = nullptr;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        head = st.retired[dev];
        st.retired[dev] = nullptr;
    }
    if (!head) return;
    auto restore = [&]() {
        std::lock_guard<std::mutex> lock(st.mu);
        ConvIm2colState::RetiredNode* tail = head;
        while (tail->next) tail = tail->next;
        tail->next = st.retired[dev];
        st.retired[dev] = head;
    };
    int cur_dev = -1;
    bool switched = false;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        restore();
        return;
    }
    if (cur_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            restore();
            return;
        }
        switched = true;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        if (switched) (void)cudaSetDevice(cur_dev);
        restore();
        return;
    }
    while (head) {
        ConvIm2colState::RetiredNode* next = head->next;
        if (head->ptr) {
            if (cudaFree(head->ptr) != cudaSuccess) (void)cudaGetLastError();
        }
        delete head;
        head = next;
    }
    if (switched) (void)cudaSetDevice(cur_dev);
}

static void conv_im2col_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= 16) return;
    auto& st = conv_im2col_state();
    bool drain = false;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        for (int i = 0; i < kConvMaxStreams; ++i) {
            if (st.valid[dev][i] && st.streams[dev][i] == s) {
                st.pinned[dev][i] = false;
            }
        }
        drain = (st.retired[dev] != nullptr);
    }
    if (drain && es_internal::es_dev_active_captured_graphs(dev) == 0) {
        conv_im2col_drain_dev(dev);
    }
}

static void conv_im2col_on_release(int cur_dev, cudaStream_t s) {
    auto& st = conv_im2col_state();
    int32_t act[16] = {};
    for (int d = 0; d < 16; ++d) {
        if (s == nullptr || cur_dev < 0 || d == cur_dev) {
            act[d] = es_internal::es_dev_active_captured_graphs(d);
        }
    }
    void* to_free[16 * kConvMaxStreams];
    int free_dev[16 * kConvMaxStreams];
    int n_free = 0;
    bool drain[16] = {};
    {
        std::lock_guard<std::mutex> lock(st.mu);
        for (int d = 0; d < 16; ++d) {
            if (s != nullptr && cur_dev >= 0 && d != cur_dev) continue;
            bool touched = false;
            bool released_pinned = false;
            bool any_pinned_left = false;
            for (int i = 0; i < kConvMaxStreams; ++i) {
                if (!st.valid[d][i]) continue;
                if (st.streams[d][i] != s) {
                    if (st.pinned[d][i]) any_pinned_left = true;
                    continue;
                }
                touched = true;
                if (st.pinned[d][i]) released_pinned = true;
                if (st.ptrs[d][i] != nullptr) {
                    if (st.pinned[d][i] || act[d] > 0) {
                        st.retired[d] = new ConvIm2colState::RetiredNode{
                            st.ptrs[d][i], st.retired[d], st.caps[d][i]};
                    } else if (n_free < 16 * kConvMaxStreams) {
                        to_free[n_free] = st.ptrs[d][i];
                        free_dev[n_free] = d;
                        ++n_free;
                    }
                }
                st.streams[d][i] = nullptr;
                st.valid[d][i] = false;
                st.ptrs[d][i] = nullptr;
                st.caps[d][i] = 0;
                st.pinned[d][i] = false;
            }
            if (touched && !released_pinned && !any_pinned_left &&
                act[d] == 0 && st.retired[d] != nullptr) {
                drain[d] = true;
            }
        }
    }
    for (int i = 0; i < n_free; ++i) {
        es_internal::es_free_buf_on_dev(free_dev[i], to_free[i]);
    }
    for (int d = 0; d < 16; ++d) {
        if (drain[d]) conv_im2col_drain_dev(d);
    }
}

__nv_bfloat16* get_conv_im2col_scratch(size_t need_bytes, cudaStream_t s) {
    if (need_bytes == 0 || need_bytes > kConvIm2colMaxBytes) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(s, &capturing)) return nullptr;
    es_internal::es_register_stream_graph_unpin_cb(&conv_im2col_on_unpin);
    es_internal::es_register_stream_release_cb(&conv_im2col_on_release);
    auto& st = conv_im2col_state();
    std::lock_guard<std::mutex> lock(st.mu);
    int slot = -1;
    for (int i = 0; i < kConvMaxStreams; ++i) {
        if (st.valid[dev][i] && st.streams[dev][i] == s) {
            slot = i;
            break;
        }
    }
    if (slot < 0 && !capturing) {
        for (int i = 0; i < kConvMaxStreams; ++i) {
            if (!st.valid[dev][i]) {
                st.valid[dev][i] = true;
                st.streams[dev][i] = s;
                slot = i;
                break;
            }
        }
    }
    if (slot < 0) return nullptr;
    if (st.ptrs[dev][slot] && st.caps[dev][slot] >= need_bytes) {
        if (capturing) st.pinned[dev][slot] = true;
        return st.ptrs[dev][slot];
    }
    if (capturing) return nullptr;
    size_t alloc_bytes = kConvIm2colMaxBytes;
    __nv_bfloat16* p = nullptr;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        alloc_bytes = need_bytes;
    }
    if (st.ptrs[dev][slot]) {
        // Always retire replaced non-null buffers under st.mu so a concurrent host
        // thread holding the previous pointer on the same stream cannot UAF.
        st.retired[dev] = new ConvIm2colState::RetiredNode{
            st.ptrs[dev][slot], st.retired[dev], st.caps[dev][slot]};
    }
    st.ptrs[dev][slot] = p;
    st.caps[dev][slot] = alloc_bytes;
    return p;
}

// Direct BF16 TensorCore 3x3 stride-1 pad-1 conv kernel lives in conv_vae_tc.cuh
// (2-stage cp.async double-buffering, vectorized weight load, odd-width tail safety,
// fused bias + optional SiLU).

// Writes col[k_idx, p_off] for stride-1 conv2d with zero per-element div/mod.
// grid.x = output row within chunk, grid.y = c_in, grid.z = kh * kw.
__global__ void im2col_s1_bf16_chunk_kernel(
    const __nv_bfloat16* __restrict__ x_n,
    __nv_bfloat16* __restrict__ col,
    int32_t h_in, int32_t w_in, int32_t kw,
    int32_t pad_h, int32_t pad_w, int32_t w_out,
    int32_t p0, int32_t chunk_p, int32_t oh_start, int32_t num_rows)
{
    const int ic = blockIdx.y;
    const int kp = blockIdx.z;
    const int ky = kp / kw, kx = kp - ky * kw;
    const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
    const int64_t k_idx = static_cast<int64_t>(ic) * gridDim.z + kp;
    const __nv_bfloat16* x_ic = x_n + static_cast<int64_t>(ic) * hw_in;
    __nv_bfloat16* col_row = col + k_idx * chunk_p;
    const __nv_bfloat16 bf0 = __float2bfloat16_rn(0.0f);
    const int p_end = p0 + chunk_p;

    for (int r = blockIdx.x; r < num_rows; r += gridDim.x) {
        const int oh = oh_start + r;
        const int ih = oh - pad_h + ky;
        const int row_p0 = oh * w_out;
        const int pb = (p0 > row_p0) ? p0 : row_p0;
        const int pe = (p_end < row_p0 + w_out) ? p_end : (row_p0 + w_out);
        const int len = pe - pb;
        const int dst_off = pb - p0;
        const int ow_b = pb - row_p0;
        __nv_bfloat16* dst = col_row + dst_off;
        if (ih < 0 || ih >= h_in) {
            for (int j = threadIdx.x; j < len; j += blockDim.x) dst[j] = bf0;
            continue;
        }
        const __nv_bfloat16* xr = x_ic + static_cast<int64_t>(ih) * w_in;
        const int iw_b = ow_b - pad_w + kx;
        const bool dst_a = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
        if (dst_a && iw_b >= 0 && iw_b + len <= w_in &&
            ((reinterpret_cast<uintptr_t>(xr + iw_b) & 15u) == 0)) {
            const int l8 = len >> 3;
            uint4* d8 = reinterpret_cast<uint4*>(dst);
            const uint4* s8 = reinterpret_cast<const uint4*>(xr + iw_b);
            for (int j = threadIdx.x; j < l8; j += blockDim.x) d8[j] = s8[j];
            for (int j = (l8 << 3) + threadIdx.x; j < len; j += blockDim.x) dst[j] = xr[iw_b + j];
        } else {
            for (int j = threadIdx.x; j < len; j += blockDim.x) {
                const int iw = iw_b + j;
                dst[j] = (iw >= 0 && iw < w_in) ? xr[iw] : bf0;
            }
        }
    }
}

// Writes col[k_idx, p_off] for strided conv2d using grid.y = c_in, grid.z = kh * kw.
__global__ void im2col_bf16_chunk_kernel(
    const __nv_bfloat16* __restrict__ x_n,
    __nv_bfloat16* __restrict__ col,
    int32_t h_in, int32_t w_in, int32_t kw,
    int32_t stride_h, int32_t stride_w, int32_t pad_h, int32_t pad_w,
    int32_t w_out, int32_t p0, int32_t chunk_p)
{
    const int ic = blockIdx.y;
    const int kp = blockIdx.z;
    const int ky = kp / kw, kx = kp - ky * kw;
    const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
    const __nv_bfloat16* x_ic = x_n + static_cast<int64_t>(ic) * hw_in;
    __nv_bfloat16* col_row = col + (static_cast<int64_t>(ic) * gridDim.z + kp) * chunk_p;
    const __nv_bfloat16 bf0 = __float2bfloat16_rn(0.0f);
    const int stride = gridDim.x * blockDim.x;
    for (int p_off = blockIdx.x * blockDim.x + threadIdx.x; p_off < chunk_p; p_off += stride) {
        const int p = p0 + p_off;
        const int oh = p / w_out;
        const int ow = p - oh * w_out;
        const int ih = oh * stride_h - pad_h + ky;
        const int iw = ow * stride_w - pad_w + kx;
        col_row[p_off] = (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in)
            ? x_ic[static_cast<int64_t>(ih) * w_in + iw] : bf0;
    }
}

// Vectorized bias add (+ optional fused SiLU): grid.y = c_out, grid.z = n.
__global__ void conv2d_bias_add_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ bias,
    int32_t hw_out, int32_t vec8_ok, int32_t apply_silu)
{
    const int oc = blockIdx.y, n_idx = blockIdx.z;
    const float b = bias ? __bfloat162float(bias[oc]) : 0.0f;
    __nv_bfloat16* row = out + (static_cast<int64_t>(n_idx) * gridDim.y + oc) * hw_out;
    const int stride = gridDim.x * blockDim.x;
    if (vec8_ok) {
        const int hw8 = hw_out >> 3;
        uint4* rv = reinterpret_cast<uint4*>(row);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hw8; i += stride) {
            const uint4 u = rv[i];
            float2 f0 = bf162_to_f2(u.x), f1 = bf162_to_f2(u.y);
            float2 f2 = bf162_to_f2(u.z), f3 = bf162_to_f2(u.w);
            f0.x += b;
            f0.y += b;
            f1.x += b;
            f1.y += b;
            f2.x += b;
            f2.y += b;
            f3.x += b;
            f3.y += b;
            if (apply_silu) {
                f0.x = fast_silu_f32(f0.x); f0.y = fast_silu_f32(f0.y);
                f1.x = fast_silu_f32(f1.x); f1.y = fast_silu_f32(f1.y);
                f2.x = fast_silu_f32(f2.x); f2.y = fast_silu_f32(f2.y);
                f3.x = fast_silu_f32(f3.x); f3.y = fast_silu_f32(f3.y);
            }
            rv[i] = make_uint4(f2_to_bf162(f0), f2_to_bf162(f1), f2_to_bf162(f2), f2_to_bf162(f3));
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hw_out; i += stride) {
            float y = __bfloat162float(row[i]) + b;
            if (apply_silu) y = fast_silu_f32(y);
            row[i] = __float2bfloat16_rn(y);
        }
    }
}

}  // namespace
namespace es_internal {
size_t diff_conv_live_workspace_bytes(cudaStream_t stream) {
    auto& st = conv_im2col_state();
    std::lock_guard<std::mutex> lock(st.mu);
    size_t total = 0;
    for (int d = 0; d < 16; ++d) {
        for (int i = 0; i < kConvMaxStreams; ++i) {
            if (!st.valid[d][i]) continue;
            if (stream != nullptr && st.streams[d][i] != stream) continue;
            if (st.ptrs[d][i]) total += st.caps[d][i];
        }
        if (stream == nullptr) {
            for (auto* n = st.retired[d]; n; n = n->next) total += n->bytes;
        }
    }
    return total;
}

void release_diff_conv_vae_stream(cudaStream_t s) {
    if (!s) return;
    es_diff_internal::release_diff_lt_stream(s);
    int cur_dev = -1;
    const bool have_dev = es_pin_cur_device(cur_dev);
    (void)cudaStreamSynchronize(s);
    conv_im2col_on_release(have_dev ? cur_dev : -1, s);
}
}  // namespace es_internal

namespace {

es_status_t launch_conv2d_bias_add(
    void* out, const void* bias, int32_t n, int32_t c_out, int64_t hw_out, cudaStream_t s, int32_t apply_silu = 0)
{
    if (!bias && !apply_silu) return ES_OK;
    if (hw_out > 2147483647LL || c_out > 65535 || n > 65535) return ES_ERR_INVALID_ARG;
    const int32_t hw = static_cast<int32_t>(hw_out);
    const int32_t vec8 = (((reinterpret_cast<uintptr_t>(out) & 15u) == 0) && ((hw & 7) == 0)) ? 1 : 0;
    const int threads = 256;
    const int blocks_x = grid_for_elems(vec8 ? (hw >> 3) : hw, threads);
    const dim3 grid(static_cast<unsigned>(blocks_x), static_cast<unsigned>(c_out), static_cast<unsigned>(n));
    conv2d_bias_add_bf16_kernel<<<grid, threads, 0, s>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(bias), hw, vec8, apply_silu);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" es_status_t es_diff_groupnorm_silu_bf16(
    const void* x,
    const void* gamma,
    const void* beta,
    void* out,
    int32_t n,
    int32_t c,
    int32_t hw,
    int32_t num_groups,
    float eps,
    int32_t apply_silu,
    es_stream_t stream)
{
    if (!x || !out || n <= 0 || c <= 0 || hw <= 0 || num_groups <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((c % num_groups) != 0 || !isfinite(eps) || eps <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_groups > 65535 || n > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t c_per_group = c / num_groups;
    const int64_t group_elems = static_cast<int64_t>(c_per_group) * hw;
    const int32_t aligned16 =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) ? 1 : 0;
    const int32_t vec8_ok = (aligned16 && ((hw & 7) == 0)) ? 1 : 0;
    const int64_t work_items = vec8_ok ? (group_elems >> 3) : group_elems;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const es_diff_internal::DiffDevCap cap = es_diff_internal::query_dev_cap();
    const int32_t ng_batch = num_groups * n;
    if (cap.valid && ng_batch < cap.sm_count && work_items >= 1024) {
        int32_t num_splits = (cap.sm_count + ng_batch - 1) / ng_batch;
        if (num_splits > 32) num_splits = 32;
        const int32_t max_splits = static_cast<int32_t>(work_items / 256);
        if (num_splits > max_splits) num_splits = max_splits;
        if (num_splits >= 2) {
            const size_t part_bytes = static_cast<size_t>(ng_batch) * num_splits * sizeof(es_diff_internal::WelfordF32);
            auto* partials = static_cast<es_diff_internal::WelfordF32*>(
                es_diff_internal::diff_stream_scratch_get(
                    es_diff_internal::kDiffScratchGroupNormPartials, part_bytes, s));
            if (partials) {
                const dim3 grid_sp(static_cast<unsigned>(num_splits),
                                   static_cast<unsigned>(num_groups),
                                   static_cast<unsigned>(n));
                groupnorm_split_reduce_bf16_kernel<<<grid_sp, 256, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(x), partials, c, hw,
                    c_per_group, num_groups, num_splits, vec8_ok);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                groupnorm_split_apply_bf16_kernel<<<grid_sp, 256, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(x),
                    static_cast<const __nv_bfloat16*>(gamma),
                    static_cast<const __nv_bfloat16*>(beta),
                    partials, static_cast<__nv_bfloat16*>(out),
                    c, hw, c_per_group, num_groups, num_splits, eps, apply_silu, vec8_ok);
                return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
            }
        }
    }
    const int threads = (work_items >= 256) ? 256 : ((work_items >= 128) ? 128 : 64);
    const dim3 grid(static_cast<unsigned>(num_groups), static_cast<unsigned>(n));
    groupnorm_silu_bf16_kernel<<<grid, threads, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(gamma),
        static_cast<const __nv_bfloat16*>(beta),
        static_cast<__nv_bfloat16*>(out),
        c, hw, c_per_group, eps, apply_silu, vec8_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_rmsnorm_2d_gamma_bf16(
    const void* x,
    const void* gamma,
    void* out,
    int32_t n,
    int32_t c,
    int32_t hw,
    float eps,
    int32_t apply_silu,
    es_stream_t stream)
{
    if (!x || !out || n <= 0 || c <= 0 || hw <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (!isfinite(eps) || eps <= 0.0f || n > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const bool aligned4 =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 3u) == 0);
    const bool use_vec2 = aligned4 && ((hw & 1) == 0) && (static_cast<int64_t>(n) * (hw >> 6) >= 128);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (use_vec2) {
        const int32_t hw2 = hw >> 1;
        const dim3 block(32, 4);
        const dim3 grid(static_cast<unsigned>((hw2 + 31) / 32), static_cast<unsigned>(n));
        rmsnorm_2d_gamma_bf16_kernel<4, 1><<<grid, block, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gamma),
            static_cast<__nv_bfloat16*>(out),
            c, hw, eps, apply_silu);
    } else {
        const dim3 block(32, 4);
        const dim3 grid(static_cast<unsigned>((hw + 31) / 32), static_cast<unsigned>(n));
        rmsnorm_2d_gamma_bf16_kernel<4, 0><<<grid, block, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gamma),
            static_cast<__nv_bfloat16*>(out),
            c, hw, eps, apply_silu);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_conv2d_bf16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int32_t n,
    int32_t c_in,
    int32_t h_in,
    int32_t w_in,
    int32_t c_out,
    int32_t kh,
    int32_t kw,
    int32_t stride_h,
    int32_t stride_w,
    int32_t pad_h,
    int32_t pad_w,
    es_stream_t stream)
{
    if (!x || !weight || !out || x == out) return ES_ERR_INVALID_ARG;
    if (n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0) return ES_ERR_INVALID_ARG;
    if (kh <= 0 || kw <= 0 || stride_h <= 0 || stride_w <= 0) return ES_ERR_INVALID_ARG;
    if (pad_h < 0 || pad_w < 0) return ES_ERR_INVALID_ARG;
    const int64_t h_eff = static_cast<int64_t>(h_in) + 2LL * pad_h;
    const int64_t w_eff = static_cast<int64_t>(w_in) + 2LL * pad_w;
    if (h_eff < kh || w_eff < kw) return ES_ERR_INVALID_ARG;

    const int64_t h_out_64 = (h_eff - kh) / stride_h + 1LL;
    const int64_t w_out_64 = (w_eff - kw) / stride_w + 1LL;
    if (h_out_64 <= 0 || h_out_64 > 2147483647LL || w_out_64 <= 0 || w_out_64 > 2147483647LL) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t h_out = static_cast<int32_t>(h_out_64);
    const int32_t w_out = static_cast<int32_t>(w_out_64);
    const int64_t hw_in = static_cast<int64_t>(h_in) * w_in;
    const int64_t hw_out = static_cast<int64_t>(h_out) * w_out;
    const int64_t k_dim_64 = static_cast<int64_t>(c_in) * kh * kw;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    // Fast TensorCore path for 1x1 stride-1 pad-0 convolutions (zero im2col).
    const bool is_1x1_s1p0 = (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 &&
                              pad_h == 0 && pad_w == 0);
    if (is_1x1_s1p0 && x != out && c_in >= 8 && c_out >= 8 && hw_in >= 16 &&
        hw_in <= 2147483647LL) {
        const int32_t m = static_cast<int32_t>(hw_in);
        if (n == 1 && es_diff_internal::diff_lt_conv_row_bf16(weight, x, bias, out, c_out, m, c_in, m, s)) {
            return ES_OK;
        }
        cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(s);
        if (cublas_h) {
            const float alpha = 1.0f, beta = 0.0f;
            bool ok = false;
            if (n > 1) {
                const cublasStatus_t cst = cublasGemmStridedBatchedEx(
                    cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, m, c_out, c_in, &alpha,
                    x, CUDA_R_16BF, m, static_cast<int64_t>(c_in) * hw_in,
                    weight, CUDA_R_16BF, c_in, 0,
                    &beta, out, CUDA_R_16BF, m, static_cast<int64_t>(c_out) * hw_in,
                    n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                ok = (cst == CUBLAS_STATUS_SUCCESS);
            } else {
                const cublasStatus_t cst = cublasGemmEx(
                    cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, m, c_out, c_in, &alpha,
                    x, CUDA_R_16BF, m, weight, CUDA_R_16BF, c_in,
                    &beta, out, CUDA_R_16BF, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                ok = (cst == CUBLAS_STATUS_SUCCESS);
            }
            if (ok) return launch_conv2d_bias_add(out, bias, n, c_out, hw_out, s);
        }
    }

    // Direct BF16 TensorCore implicit-GEMM for 3x3 stride-1 pad-1 (zero im2col traffic).
    if (kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1 && pad_h == 1 && pad_w == 1 &&
        x != out && c_in >= 16 && c_out >= 16 && w_in >= 32 && ((w_in & 7) == 0) &&
        ((hw_in & 7) == 0) && n <= 65535 && ((c_out + 63) / 64) <= 65535 &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0)) {
        const int32_t tiles_w = (w_in + 31) / 32;
        const int32_t tiles_h8 = (h_in + 7) / 8;
        const int32_t tiles_h4 = (h_in + 3) / 4;
        const int32_t oc_blks = (c_out + 63) / 64;
        if (static_cast<int64_t>(tiles_w) * tiles_h8 * oc_blks * n >= 64 &&
            static_cast<int64_t>(tiles_w) * tiles_h8 <= 65535) {
            const dim3 grid(static_cast<unsigned>(tiles_w * tiles_h8), static_cast<unsigned>(oc_blks), static_cast<unsigned>(n));
            es_conv_tc::conv2d_3x3_s1p1_tc_bf16_kernel<8, false><<<grid, 256, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight),
                static_cast<const __nv_bfloat16*>(bias), static_cast<__nv_bfloat16*>(out), c_in, h_in, w_in, c_out, tiles_w);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        } else if (static_cast<int64_t>(tiles_w) * tiles_h4 <= 65535) {
            const dim3 grid(static_cast<unsigned>(tiles_w * tiles_h4), static_cast<unsigned>(oc_blks), static_cast<unsigned>(n));
            es_conv_tc::conv2d_3x3_s1p1_tc_bf16_kernel<4, false><<<grid, 256, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(weight),
                static_cast<const __nv_bfloat16*>(bias), static_cast<__nv_bfloat16*>(out), c_in, h_in, w_in, c_out, tiles_w);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }

    // Fast TensorCore path via bounded 16 MiB row-tile im2col (stream-keyed scratch).
    if (!is_1x1_s1p0 && x != out && c_out >= 8 && k_dim_64 >= 8 && hw_out >= 16 &&
        c_in <= 65535 && static_cast<int64_t>(kh) * kw <= 65535 &&
        hw_out <= 2147483647LL && k_dim_64 <= 2147483647LL) {
        const size_t k_row_bytes = static_cast<size_t>(k_dim_64) * sizeof(__nv_bfloat16);
        if (k_row_bytes <= kConvIm2colMaxBytes) {
            int64_t max_chunk_p = static_cast<int64_t>(kConvIm2colMaxBytes / k_row_bytes);
            if (max_chunk_p > hw_out) max_chunk_p = hw_out;
            if (max_chunk_p < hw_out && max_chunk_p >= 16) max_chunk_p &= ~15LL;
            const size_t need_bytes = static_cast<size_t>(max_chunk_p) * k_row_bytes;
            cublasHandle_t cublas_h = nullptr;
            bool cublas_h_queried = false;
            __nv_bfloat16* col = get_conv_im2col_scratch(need_bytes, s);
            if (col) {
                const float alpha = 1.0f, beta = 0.0f;
                const int32_t k_dim = static_cast<int32_t>(k_dim_64);
                const int32_t ldc = static_cast<int32_t>(hw_out);
                const int32_t chunk_lim = static_cast<int32_t>(max_chunk_p);
                const int32_t khw = kh * kw;
                const bool s1 = (stride_h == 1 && stride_w == 1);
                const bool defer_bias = (chunk_lim < ldc && bias != nullptr);
                const void* lt_bias = defer_bias ? nullptr : bias;
                bool ok = true;
                bool need_bias_add = defer_bias;
                for (int32_t ni = 0; ni < n && ok; ++ni) {
                    const __nv_bfloat16* x_ni =
                        static_cast<const __nv_bfloat16*>(x) + static_cast<int64_t>(ni) * c_in * hw_in;
                    __nv_bfloat16* o_ni =
                        static_cast<__nv_bfloat16*>(out) + static_cast<int64_t>(ni) * c_out * hw_out;
                    for (int32_t p0 = 0; p0 < ldc; p0 += chunk_lim) {
                        const int32_t chunk_p = ((p0 + chunk_lim) <= ldc) ? chunk_lim : (ldc - p0);
                        if (s1) {
                            const int32_t oh0 = p0 / w_out;
                            const int32_t num_rows = (p0 + chunk_p - 1) / w_out - oh0 + 1;
                            const dim3 ig(static_cast<unsigned>(num_rows > 65535 ? 65535 : num_rows),
                                          static_cast<unsigned>(c_in), static_cast<unsigned>(khw));
                            im2col_s1_bf16_chunk_kernel<<<ig, 128, 0, s>>>(
                                x_ni, col, h_in, w_in, kw, pad_h, pad_w, w_out, p0, chunk_p, oh0, num_rows);
                        } else {
                            const dim3 ig(static_cast<unsigned>(grid_for_elems(chunk_p, 128)),
                                          static_cast<unsigned>(c_in), static_cast<unsigned>(khw));
                            im2col_bf16_chunk_kernel<<<ig, 128, 0, s>>>(
                                x_ni, col, h_in, w_in, kw, stride_h, stride_w, pad_h, pad_w, w_out, p0, chunk_p);
                        }
                        if (cudaGetLastError() != cudaSuccess) { ok = false; break; }
                        if (!es_diff_internal::diff_lt_conv_row_bf16(weight, col, lt_bias, o_ni + p0, c_out, chunk_p, k_dim, ldc, s)) {
                            if (!cublas_h_queried) {
                                cublas_h = es_internal::get_es_cublas_handle(s);
                                cublas_h_queried = true;
                            }
                            if (!cublas_h) { ok = false; break; }
                            const cublasStatus_t cst = cublasGemmEx(
                                cublas_h, CUBLAS_OP_N, CUBLAS_OP_N, chunk_p, c_out, k_dim, &alpha,
                                col, CUDA_R_16BF, chunk_p, weight, CUDA_R_16BF, k_dim, &beta,
                                o_ni + p0, CUDA_R_16BF, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            if (cst != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
                            need_bias_add = true;
                        }
                    }
                }
                if (ok) return need_bias_add ? launch_conv2d_bias_add(out, bias, n, c_out, hw_out, s) : ES_OK;
            }
        }
    }

    if (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 &&
        pad_h == 0 && pad_w == 0 && n <= 65535 &&
        ((static_cast<int64_t>(c_out) + 31) / 32) <= 65535) {
        const int64_t hw = static_cast<int64_t>(h_in) * w_in;
        if (hw <= 65535LL * 32) {
            const dim3 block(16, 16);
            const dim3 grid(
                static_cast<unsigned>((hw + 31) / 32),
                static_cast<unsigned>((c_out + 31) / 32),
                static_cast<unsigned>(n));
            conv2d_1x1_s1_bf16_kernel<<<grid, block, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x),
                static_cast<const __nv_bfloat16*>(weight),
                static_cast<const __nv_bfloat16*>(bias),
                static_cast<__nv_bfloat16*>(out),
                c_in, c_out, static_cast<int32_t>(hw));
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }

    if (kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1 &&
        c_out <= 65535 && n <= 65535) {
        const int64_t tiles_w_64 = (static_cast<int64_t>(w_out) + 15LL) / 16LL;
        const int64_t tiles_h_64 = (static_cast<int64_t>(h_out) + 7LL) / 8LL;
        if (tiles_w_64 <= 0 || tiles_h_64 <= 0 || tiles_w_64 * tiles_h_64 > 2147483647LL) {
            return ES_ERR_INVALID_ARG;
        }
        const int32_t tiles_w = static_cast<int32_t>(tiles_w_64);
        const dim3 block(16, 8);
        const dim3 grid(
            static_cast<unsigned>(tiles_w_64 * tiles_h_64),
            static_cast<unsigned>((static_cast<int64_t>(c_out) + 3LL) / 4LL),
            static_cast<unsigned>(n));
        conv2d_3x3_s1_bf16_kernel<<<grid, block, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<const __nv_bfloat16*>(bias),
            static_cast<__nv_bfloat16*>(out),
            c_in, h_in, w_in, c_out, h_out, w_out, pad_h, pad_w, tiles_w);
    } else {
        const int64_t total_out =
            static_cast<int64_t>(n) * c_out * h_out * w_out;
        const int threads = 256;
        const int64_t blocks = (total_out + threads - 1) / threads;
        if (blocks <= 0 || blocks > 2147483647LL) return ES_ERR_INVALID_ARG;
        conv2d_general_bf16_kernel<<<static_cast<unsigned>(blocks), threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<const __nv_bfloat16*>(bias),
            static_cast<__nv_bfloat16*>(out),
            c_in, h_in, w_in, c_out, kh, kw,
            stride_h, stride_w, pad_h, pad_w,
            h_out, w_out, total_out);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
