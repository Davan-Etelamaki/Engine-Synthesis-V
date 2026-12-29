// Full-graph BF16 diffusion transformer and text-encoder CUDA kernels:
// RMSNorm (+ optional fused residual add), per-head QK RMSNorm, affine LayerNorm,
// SwiGLU/GeGLU, SiLU/GELU/QuickGELU activations, scaled/broadcast add, sinusoidal
// timestep embedding, bounds-checked token embedding lookup, vectorized BF16<->FP32
// cast, and native BF16 TensorCore linear projection via cuBLAS.
// All kernels accumulate in FP32, accept explicit streams, and have zero globals.

#include "diffusion/attn_dit/diffusion_common.cuh"
#include "diffusion/attn_dit/diffusion_lt.cuh"
#include "es_kernels/diffusion.h"
#include "gemv/dense_nvfp4/gemv_common.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float2 gops_bf162_to_f2(uint32_t packed) {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    return __bfloat1622float2(v);
}

__device__ __forceinline__ uint32_t gops_f2_to_bf162(float2 v) {
    const __nv_bfloat162 b = __float22bfloat162_rn(v);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ float silu_safe_f32(float x) {
    return es_diff_internal::safe_silu_f32(x);
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    return es_diff_internal::safe_gelu_tanh_f32(x);
}

__device__ __forceinline__ float block_sum_f32(float v, float* sh) {
    return es_diff_internal::block_sum_f32(v, sh);
}

__device__ __forceinline__ float apply_act_f32(float v, int32_t act_kind) {
    if (act_kind == 0) return es_diff_internal::safe_silu_f32(v);
    if (act_kind == 1) return es_diff_internal::safe_gelu_tanh_f32(v);
    if (act_kind == 2) return es_diff_internal::safe_quick_gelu_f32(v);
    return es_diff_internal::safe_relu_f32(v);
}

int32_t gops_grid_for_elems(int64_t n, int32_t block) {
    int64_t g = (n + block - 1) / block;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return static_cast<int32_t>(g);
}

// ---------------------------------------------------------------------------
// 1. RMSNorm (+ optional fused residual add) in BF16
// ---------------------------------------------------------------------------

template <int ADD_RES>
__global__ void rmsnorm_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ residual_in,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t dim,
    float eps)
{
    __shared__ float sh[32];
    const int dim8 = dim >> 3;
    const float inv_dim = 1.0f / static_cast<float>(dim);
    const uint4* wv8 = weight ? reinterpret_cast<const uint4*>(weight) : nullptr;
    const uint4 ones4 = make_uint4(0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);

    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t row_off = static_cast<int64_t>(row) * dim;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x + row_off);
        const uint4* rv_in8 = ADD_RES ? reinterpret_cast<const uint4*>(residual_in + row_off) : nullptr;
        uint4* rv_out8 = (ADD_RES && residual_out) ? reinterpret_cast<uint4*>(residual_out + row_off) : nullptr;
        uint4* ov8 = reinterpret_cast<uint4*>(out + row_off);

        const bool single_u4 = (dim8 <= blockDim.x);
        float2 c0 = make_float2(0.0f, 0.0f);
        float2 c1 = make_float2(0.0f, 0.0f);
        float2 c2 = make_float2(0.0f, 0.0f);
        float2 c3 = make_float2(0.0f, 0.0f);
        float local_sq = 0.0f;

        if (single_u4) {
            if (threadIdx.x < dim8) {
                const uint4 xu = xv8[threadIdx.x];
                c0 = gops_bf162_to_f2(xu.x);
                c1 = gops_bf162_to_f2(xu.y);
                c2 = gops_bf162_to_f2(xu.z);
                c3 = gops_bf162_to_f2(xu.w);
                if constexpr (ADD_RES) {
                    const uint4 ru = rv_in8[threadIdx.x];
                    const float2 r0 = gops_bf162_to_f2(ru.x);
                    const float2 r1 = gops_bf162_to_f2(ru.y);
                    const float2 r2 = gops_bf162_to_f2(ru.z);
                    const float2 r3 = gops_bf162_to_f2(ru.w);
                    c0.x += r0.x; c0.y += r0.y;
                    c1.x += r1.x; c1.y += r1.y;
                    c2.x += r2.x; c2.y += r2.y;
                    c3.x += r3.x; c3.y += r3.y;
                }
                local_sq = fmaf(c0.x, c0.x, local_sq);
                local_sq = fmaf(c0.y, c0.y, local_sq);
                local_sq = fmaf(c1.x, c1.x, local_sq);
                local_sq = fmaf(c1.y, c1.y, local_sq);
                local_sq = fmaf(c2.x, c2.x, local_sq);
                local_sq = fmaf(c2.y, c2.y, local_sq);
                local_sq = fmaf(c3.x, c3.x, local_sq);
                local_sq = fmaf(c3.y, c3.y, local_sq);
            }
        } else {
            for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
                const uint4 xu = xv8[i];
                float2 f0 = gops_bf162_to_f2(xu.x);
                float2 f1 = gops_bf162_to_f2(xu.y);
                float2 f2 = gops_bf162_to_f2(xu.z);
                float2 f3 = gops_bf162_to_f2(xu.w);
                if constexpr (ADD_RES) {
                    const uint4 ru = rv_in8[i];
                    const float2 r0 = gops_bf162_to_f2(ru.x);
                    const float2 r1 = gops_bf162_to_f2(ru.y);
                    const float2 r2 = gops_bf162_to_f2(ru.z);
                    const float2 r3 = gops_bf162_to_f2(ru.w);
                    f0.x += r0.x; f0.y += r0.y;
                    f1.x += r1.x; f1.y += r1.y;
                    f2.x += r2.x; f2.y += r2.y;
                    f3.x += r3.x; f3.y += r3.y;
                }
                local_sq = fmaf(f0.x, f0.x, local_sq);
                local_sq = fmaf(f0.y, f0.y, local_sq);
                local_sq = fmaf(f1.x, f1.x, local_sq);
                local_sq = fmaf(f1.y, f1.y, local_sq);
                local_sq = fmaf(f2.x, f2.x, local_sq);
                local_sq = fmaf(f2.y, f2.y, local_sq);
                local_sq = fmaf(f3.x, f3.x, local_sq);
                local_sq = fmaf(f3.y, f3.y, local_sq);
            }
        }

        const float tot_sq = block_sum_f32(local_sq, sh);
        const float rstd = rsqrtf(tot_sq * inv_dim + eps);

        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            float2 f0, f1, f2, f3;
            if (single_u4) {
                f0 = c0;
                f1 = c1;
                f2 = c2;
                f3 = c3;
            } else {
                const uint4 xu = xv8[i];
                f0 = gops_bf162_to_f2(xu.x);
                f1 = gops_bf162_to_f2(xu.y);
                f2 = gops_bf162_to_f2(xu.z);
                f3 = gops_bf162_to_f2(xu.w);
                if constexpr (ADD_RES) {
                    const uint4 ru = rv_in8[i];
                    const float2 r0 = gops_bf162_to_f2(ru.x);
                    const float2 r1 = gops_bf162_to_f2(ru.y);
                    const float2 r2 = gops_bf162_to_f2(ru.z);
                    const float2 r3 = gops_bf162_to_f2(ru.w);
                    f0.x += r0.x; f0.y += r0.y;
                    f1.x += r1.x; f1.y += r1.y;
                    f2.x += r2.x; f2.y += r2.y;
                    f3.x += r3.x; f3.y += r3.y;
                }
            }
            if constexpr (ADD_RES) {
                if (rv_out8) {
                    uint4 ro;
                    ro.x = gops_f2_to_bf162(f0);
                    ro.y = gops_f2_to_bf162(f1);
                    ro.z = gops_f2_to_bf162(f2);
                    ro.w = gops_f2_to_bf162(f3);
                    rv_out8[i] = ro;
                }
            }
            const uint4 wu = wv8 ? wv8[i] : ones4;
            const float2 w0 = gops_bf162_to_f2(wu.x);
            const float2 w1 = gops_bf162_to_f2(wu.y);
            const float2 w2 = gops_bf162_to_f2(wu.z);
            const float2 w3 = gops_bf162_to_f2(wu.w);
            f0.x *= rstd * w0.x; f0.y *= rstd * w0.y;
            f1.x *= rstd * w1.x; f1.y *= rstd * w1.y;
            f2.x *= rstd * w2.x; f2.y *= rstd * w2.y;
            f3.x *= rstd * w3.x; f3.y *= rstd * w3.y;
            uint4 res;
            res.x = gops_f2_to_bf162(f0);
            res.y = gops_f2_to_bf162(f1);
            res.z = gops_f2_to_bf162(f2);
            res.w = gops_f2_to_bf162(f3);
            ov8[i] = res;
        }
    }
}

__global__ void rmsnorm_scalar_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ residual_in,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t dim,
    float eps,
    int32_t add_residual)
{
    __shared__ float sh[32];
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t row_off = static_cast<int64_t>(row) * dim;
        float local_sq = 0.0f;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float v = __bfloat162float(x[row_off + d]);
            if (add_residual) v += __bfloat162float(residual_in[row_off + d]);
            local_sq = fmaf(v, v, local_sq);
        }
        const float tot_sq = block_sum_f32(local_sq, sh);
        const float rstd = rsqrtf(tot_sq * inv_dim + eps);
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float v = __bfloat162float(x[row_off + d]);
            if (add_residual) {
                v += __bfloat162float(residual_in[row_off + d]);
                if (residual_out) residual_out[row_off + d] = __float2bfloat16_rn(v);
            }
            const float w = weight ? __bfloat162float(weight[d]) : 1.0f;
            out[row_off + d] = __float2bfloat16_rn(v * rstd * w);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Per-head QK RMSNorm (in-place, single global read in registers)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void rmsnorm_head_u4_lane(
    __nv_bfloat16* __restrict__ row, const __nv_bfloat16* __restrict__ weight,
    int32_t head_dim, int32_t lane_idx, int32_t group_lanes,
    float inv_d, float eps, bool has_w_vec8) {
    const int hd8 = head_dim >> 3;
    float2 f0 = {}, f1 = {}, f2 = {}, f3 = {};
    float sq = 0.0f;
    uint4* rv8 = reinterpret_cast<uint4*>(row);
    const bool active = (lane_idx < hd8);
    if (active) {
        const uint4 u = rv8[lane_idx];
        f0 = gops_bf162_to_f2(u.x); f1 = gops_bf162_to_f2(u.y);
        f2 = gops_bf162_to_f2(u.z); f3 = gops_bf162_to_f2(u.w);
        sq = fmaf(f0.x, f0.x, sq); sq = fmaf(f0.y, f0.y, sq);
        sq = fmaf(f1.x, f1.x, sq); sq = fmaf(f1.y, f1.y, sq);
        sq = fmaf(f2.x, f2.x, sq); sq = fmaf(f2.y, f2.y, sq);
        sq = fmaf(f3.x, f3.x, sq); sq = fmaf(f3.y, f3.y, sq);
    }
    if (group_lanes == 16) {
        const uint32_t mask = ((threadIdx.x & 31) < 16) ? 0x0000FFFFu : 0xFFFF0000u;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(mask, sq, off);
    } else {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    if (active) {
        const float rstd = rsqrtf(sq * inv_d + eps);
        if (has_w_vec8) {
            const uint4 wu = weight ? reinterpret_cast<const uint4*>(weight)[lane_idx]
                                    : make_uint4(0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);
            const float2 w0 = gops_bf162_to_f2(wu.x), w1 = gops_bf162_to_f2(wu.y);
            const float2 w2 = gops_bf162_to_f2(wu.z), w3 = gops_bf162_to_f2(wu.w);
            f0.x *= rstd * w0.x;
            f0.y *= rstd * w0.y;
            f1.x *= rstd * w1.x;
            f1.y *= rstd * w1.y;
            f2.x *= rstd * w2.x;
            f2.y *= rstd * w2.y;
            f3.x *= rstd * w3.x;
            f3.y *= rstd * w3.y;
        } else {
            const int d0 = lane_idx << 3;
            f0.x *= rstd * __bfloat162float(weight[d0 + 0]); f0.y *= rstd * __bfloat162float(weight[d0 + 1]);
            f1.x *= rstd * __bfloat162float(weight[d0 + 2]); f1.y *= rstd * __bfloat162float(weight[d0 + 3]);
            f2.x *= rstd * __bfloat162float(weight[d0 + 4]); f2.y *= rstd * __bfloat162float(weight[d0 + 5]);
            f3.x *= rstd * __bfloat162float(weight[d0 + 6]); f3.y *= rstd * __bfloat162float(weight[d0 + 7]);
        }
        rv8[lane_idx] = make_uint4(
            gops_f2_to_bf162(f0), gops_f2_to_bf162(f1),
            gops_f2_to_bf162(f2), gops_f2_to_bf162(f3));
    }
}

__global__ void rmsnorm_per_head_u4_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    int64_t total_heads, int32_t head_dim, float eps, int32_t w_vec8_ok) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float inv_d = 1.0f / static_cast<float>(head_dim);
    if (head_dim == 128) {
        const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;
        for (int64_t rh = static_cast<int64_t>(blockIdx.x) * 8 + warp * 2 + (lane >> 4);
             rh < total_heads; rh += stride)
            rmsnorm_head_u4_lane(x + rh * 128, weight, 128, lane & 15, 16, inv_d, eps, w_vec8_ok != 0);
    } else {
        const int64_t stride = static_cast<int64_t>(gridDim.x) * 4;
        for (int64_t rh = static_cast<int64_t>(blockIdx.x) * 4 + warp;
             rh < total_heads; rh += stride)
            rmsnorm_head_u4_lane(x + rh * head_dim, weight, head_dim, lane, 32, inv_d, eps, w_vec8_ok != 0);
    }
}

__global__ void rmsnorm_per_head_warp_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    int64_t total_heads, int32_t head_dim, float eps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 4;
    const float inv_d = 1.0f / static_cast<float>(head_dim);
    for (int64_t rh = static_cast<int64_t>(blockIdx.x) * 4 + warp; rh < total_heads; rh += stride) {
        __nv_bfloat16* row = x + rh * head_dim;
        float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0, sq=0;
        if (lane<head_dim)     { v0=__bfloat162float(row[lane]);     sq=fmaf(v0,v0,sq); }
        if (lane+32<head_dim)  { v1=__bfloat162float(row[lane+32]);  sq=fmaf(v1,v1,sq); }
        if (lane+64<head_dim)  { v2=__bfloat162float(row[lane+64]);  sq=fmaf(v2,v2,sq); }
        if (lane+96<head_dim)  { v3=__bfloat162float(row[lane+96]);  sq=fmaf(v3,v3,sq); }
        if (lane+128<head_dim) { v4=__bfloat162float(row[lane+128]); sq=fmaf(v4,v4,sq); }
        if (lane+160<head_dim) { v5=__bfloat162float(row[lane+160]); sq=fmaf(v5,v5,sq); }
        if (lane+192<head_dim) { v6=__bfloat162float(row[lane+192]); sq=fmaf(v6,v6,sq); }
        if (lane+224<head_dim) { v7=__bfloat162float(row[lane+224]); sq=fmaf(v7,v7,sq); }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        const float rstd = rsqrtf(sq * inv_d + eps);
        auto st = [&](int d, float v) {
            row[d] = __float2bfloat16_rn(v * rstd * (weight ? __bfloat162float(weight[d]) : 1.0f));
        };
        if (lane<head_dim)     st(lane, v0);
        if (lane+32<head_dim)  st(lane+32, v1);
        if (lane+64<head_dim)  st(lane+64, v2);
        if (lane+96<head_dim)  st(lane+96, v3);
        if (lane+128<head_dim) st(lane+128, v4);
        if (lane+160<head_dim) st(lane+160, v5);
        if (lane+192<head_dim) st(lane+192, v6);
        if (lane+224<head_dim) st(lane+224, v7);
    }
}

__global__ void rmsnorm_per_head_block_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int64_t total_heads,
    int32_t head_dim,
    float eps)
{
    __shared__ float sh[32];
    const float inv_d = 1.0f / static_cast<float>(head_dim);
    for (int64_t rh = blockIdx.x; rh < total_heads; rh += gridDim.x) {
        __nv_bfloat16* row = x + rh * head_dim;
        float sq = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float v = __bfloat162float(row[d]);
            sq = fmaf(v, v, sq);
        }
        const float tot_sq = block_sum_f32(sq, sh);
        const float rstd = rsqrtf(tot_sq * inv_d + eps);
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float w = weight ? __bfloat162float(weight[d]) : 1.0f;
            const float v = __bfloat162float(row[d]);
            row[d] = __float2bfloat16_rn(v * rstd * w);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Affine LayerNorm in BF16
// ---------------------------------------------------------------------------

__global__ void layernorm_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t dim,
    float eps)
{
    __shared__ es_diff_internal::WelfordF32 sh_w[32];
    const int dim8 = dim >> 3;
    const float inv_dim = 1.0f / static_cast<float>(dim);
    const uint4* gv8 = gamma ? reinterpret_cast<const uint4*>(gamma) : nullptr;
    const uint4* bv8 = beta ? reinterpret_cast<const uint4*>(beta) : nullptr;
    const uint4 ones4 = make_uint4(0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t row_off = static_cast<int64_t>(row) * dim;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x + row_off);
        uint4* ov8 = reinterpret_cast<uint4*>(out + row_off);

        const bool single_u4 = (dim8 <= blockDim.x);
        float2 c0 = make_float2(0.0f, 0.0f);
        float2 c1 = make_float2(0.0f, 0.0f);
        float2 c2 = make_float2(0.0f, 0.0f);
        float2 c3 = make_float2(0.0f, 0.0f);
        es_diff_internal::WelfordF32 wf = {0.0f, 0.0f, 0.0f};

        if (single_u4) {
            if (threadIdx.x < dim8) {
                const uint4 u = xv8[threadIdx.x];
                c0 = gops_bf162_to_f2(u.x);
                c1 = gops_bf162_to_f2(u.y);
                c2 = gops_bf162_to_f2(u.z);
                c3 = gops_bf162_to_f2(u.w);
                es_diff_internal::welford_push_f32(wf, c0.x);
                es_diff_internal::welford_push_f32(wf, c0.y);
                es_diff_internal::welford_push_f32(wf, c1.x);
                es_diff_internal::welford_push_f32(wf, c1.y);
                es_diff_internal::welford_push_f32(wf, c2.x);
                es_diff_internal::welford_push_f32(wf, c2.y);
                es_diff_internal::welford_push_f32(wf, c3.x);
                es_diff_internal::welford_push_f32(wf, c3.y);
            }
        } else {
            for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
                const uint4 u = xv8[i];
                const float2 f0 = gops_bf162_to_f2(u.x);
                const float2 f1 = gops_bf162_to_f2(u.y);
                const float2 f2 = gops_bf162_to_f2(u.z);
                const float2 f3 = gops_bf162_to_f2(u.w);
                es_diff_internal::welford_push_f32(wf, f0.x);
                es_diff_internal::welford_push_f32(wf, f0.y);
                es_diff_internal::welford_push_f32(wf, f1.x);
                es_diff_internal::welford_push_f32(wf, f1.y);
                es_diff_internal::welford_push_f32(wf, f2.x);
                es_diff_internal::welford_push_f32(wf, f2.y);
                es_diff_internal::welford_push_f32(wf, f3.x);
                es_diff_internal::welford_push_f32(wf, f3.y);
            }
        }

        const es_diff_internal::WelfordF32 tot = es_diff_internal::block_welford_f32(wf, sh_w);
        const float mean = tot.mean;
        const float var = fmaxf(tot.m2 * inv_dim, 0.0f);
        const float rstd = rsqrtf(var + eps);

        for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
            float2 f0, f1, f2, f3;
            if (single_u4) {
                f0 = c0;
                f1 = c1;
                f2 = c2;
                f3 = c3;
            } else {
                const uint4 u = xv8[i];
                f0 = gops_bf162_to_f2(u.x);
                f1 = gops_bf162_to_f2(u.y);
                f2 = gops_bf162_to_f2(u.z);
                f3 = gops_bf162_to_f2(u.w);
            }
            const uint4 gu = gv8 ? gv8[i] : ones4;
            const uint4 bu = bv8 ? bv8[i] : zero4;
            const float2 g0 = gops_bf162_to_f2(gu.x);
            const float2 g1 = gops_bf162_to_f2(gu.y);
            const float2 g2 = gops_bf162_to_f2(gu.z);
            const float2 g3 = gops_bf162_to_f2(gu.w);
            const float2 b0 = gops_bf162_to_f2(bu.x);
            const float2 b1 = gops_bf162_to_f2(bu.y);
            const float2 b2 = gops_bf162_to_f2(bu.z);
            const float2 b3 = gops_bf162_to_f2(bu.w);
            f0.x = fmaf((f0.x - mean) * rstd, g0.x, b0.x);
            f0.y = fmaf((f0.y - mean) * rstd, g0.y, b0.y);
            f1.x = fmaf((f1.x - mean) * rstd, g1.x, b1.x);
            f1.y = fmaf((f1.y - mean) * rstd, g1.y, b1.y);
            f2.x = fmaf((f2.x - mean) * rstd, g2.x, b2.x);
            f2.y = fmaf((f2.y - mean) * rstd, g2.y, b2.y);
            f3.x = fmaf((f3.x - mean) * rstd, g3.x, b3.x);
            f3.y = fmaf((f3.y - mean) * rstd, g3.y, b3.y);
            uint4 res;
            res.x = gops_f2_to_bf162(f0);
            res.y = gops_f2_to_bf162(f1);
            res.z = gops_f2_to_bf162(f2);
            res.w = gops_f2_to_bf162(f3);
            ov8[i] = res;
        }
    }
}

__global__ void layernorm_scalar_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t dim,
    float eps)
{
    __shared__ es_diff_internal::WelfordF32 sh_w[32];
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t row_off = static_cast<int64_t>(row) * dim;
        es_diff_internal::WelfordF32 wf = {0.0f, 0.0f, 0.0f};
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            es_diff_internal::welford_push_f32(wf, __bfloat162float(x[row_off + d]));
        }
        const es_diff_internal::WelfordF32 tot = es_diff_internal::block_welford_f32(wf, sh_w);
        const float mean = tot.mean;
        const float var = fmaxf(tot.m2 * inv_dim, 0.0f);
        const float rstd = rsqrtf(var + eps);
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            const float norm = (__bfloat162float(x[row_off + d]) - mean) * rstd;
            const float gv = gamma ? __bfloat162float(gamma[d]) : 1.0f;
            const float bv = beta ? __bfloat162float(beta[d]) : 0.0f;
            out[row_off + d] = __float2bfloat16_rn(fmaf(norm, gv, bv));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. SwiGLU / GeGLU
// ---------------------------------------------------------------------------

template <int USE_GELU>
__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t total,
    int32_t vec8_ok)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec8_ok) {
        const int64_t n8 = total >> 3;
        const uint4* gv8 = reinterpret_cast<const uint4*>(gate);
        const uint4* uv8 = reinterpret_cast<const uint4*>(up);
        uint4* ov8 = reinterpret_cast<uint4*>(out);
        for (int64_t i = tid; i < n8; i += stride) {
            const uint4 gu = gv8[i];
            const uint4 uu = uv8[i];
            float2 g0 = gops_bf162_to_f2(gu.x);
            float2 g1 = gops_bf162_to_f2(gu.y);
            float2 g2 = gops_bf162_to_f2(gu.z);
            float2 g3 = gops_bf162_to_f2(gu.w);
            const float2 u0 = gops_bf162_to_f2(uu.x);
            const float2 u1 = gops_bf162_to_f2(uu.y);
            const float2 u2 = gops_bf162_to_f2(uu.z);
            const float2 u3 = gops_bf162_to_f2(uu.w);
            if constexpr (USE_GELU) {
                g0.x = gelu_tanh_f32(g0.x) * u0.x; g0.y = gelu_tanh_f32(g0.y) * u0.y;
                g1.x = gelu_tanh_f32(g1.x) * u1.x; g1.y = gelu_tanh_f32(g1.y) * u1.y;
                g2.x = gelu_tanh_f32(g2.x) * u2.x; g2.y = gelu_tanh_f32(g2.y) * u2.y;
                g3.x = gelu_tanh_f32(g3.x) * u3.x; g3.y = gelu_tanh_f32(g3.y) * u3.y;
            } else {
                g0.x = silu_safe_f32(g0.x) * u0.x; g0.y = silu_safe_f32(g0.y) * u0.y;
                g1.x = silu_safe_f32(g1.x) * u1.x; g1.y = silu_safe_f32(g1.y) * u1.y;
                g2.x = silu_safe_f32(g2.x) * u2.x; g2.y = silu_safe_f32(g2.y) * u2.y;
                g3.x = silu_safe_f32(g3.x) * u3.x; g3.y = silu_safe_f32(g3.y) * u3.y;
            }
            uint4 res;
            res.x = gops_f2_to_bf162(g0);
            res.y = gops_f2_to_bf162(g1);
            res.z = gops_f2_to_bf162(g2);
            res.w = gops_f2_to_bf162(g3);
            ov8[i] = res;
        }
        for (int64_t i = (n8 << 3) + tid; i < total; i += stride) {
            const float g = __bfloat162float(gate[i]);
            const float u = __bfloat162float(up[i]);
            const float a = USE_GELU ? gelu_tanh_f32(g) : silu_safe_f32(g);
            out[i] = __float2bfloat16_rn(a * u);
        }
    } else {
        for (int64_t i = tid; i < total; i += stride) {
            const float g = __bfloat162float(gate[i]);
            const float u = __bfloat162float(up[i]);
            const float a = USE_GELU ? gelu_tanh_f32(g) : silu_safe_f32(g);
            out[i] = __float2bfloat16_rn(a * u);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Elementwise activations (SiLU, GELU_tanh, QuickGELU)
// ---------------------------------------------------------------------------

__global__ void act_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n,
    int32_t act_kind,
    int32_t vec8_ok)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec8_ok) {
        const int64_t n8 = n >> 3;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x);
        uint4* ov8 = reinterpret_cast<uint4*>(out);
        for (int64_t i = tid; i < n8; i += stride) {
            const uint4 xu = xv8[i];
            float2 f0 = gops_bf162_to_f2(xu.x);
            float2 f1 = gops_bf162_to_f2(xu.y);
            float2 f2 = gops_bf162_to_f2(xu.z);
            float2 f3 = gops_bf162_to_f2(xu.w);
            f0.x = apply_act_f32(f0.x, act_kind); f0.y = apply_act_f32(f0.y, act_kind);
            f1.x = apply_act_f32(f1.x, act_kind); f1.y = apply_act_f32(f1.y, act_kind);
            f2.x = apply_act_f32(f2.x, act_kind); f2.y = apply_act_f32(f2.y, act_kind);
            f3.x = apply_act_f32(f3.x, act_kind); f3.y = apply_act_f32(f3.y, act_kind);
            uint4 res;
            res.x = gops_f2_to_bf162(f0);
            res.y = gops_f2_to_bf162(f1);
            res.z = gops_f2_to_bf162(f2);
            res.w = gops_f2_to_bf162(f3);
            ov8[i] = res;
        }
        for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
            out[i] = __float2bfloat16_rn(apply_act_f32(__bfloat162float(x[i]), act_kind));
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            out[i] = __float2bfloat16_rn(apply_act_f32(__bfloat162float(x[i]), act_kind));
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Scaled / Broadcast Add: out = a + scale_b * b
// ---------------------------------------------------------------------------

__global__ void add_bias_vec8_bf16_kernel(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
    int32_t rows, int32_t dim, int32_t b_is_broadcast, float scale_b)
{
    const int64_t dim8 = dim >> 3;
    const int64_t total8 = static_cast<int64_t>(rows) * dim8;
    const uint4* av8 = reinterpret_cast<const uint4*>(a);
    const uint4* bv8 = reinterpret_cast<const uint4*>(b);
    uint4* ov8 = reinterpret_cast<uint4*>(out);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total8;
         i += stride) {
        const uint4 au = av8[i];
        const uint4 bu = bv8[b_is_broadcast ? (i % dim8) : i];
        float2 a0 = gops_bf162_to_f2(au.x);
        float2 a1 = gops_bf162_to_f2(au.y);
        float2 a2 = gops_bf162_to_f2(au.z);
        float2 a3 = gops_bf162_to_f2(au.w);
        const float2 b0 = gops_bf162_to_f2(bu.x);
        const float2 b1 = gops_bf162_to_f2(bu.y);
        const float2 b2 = gops_bf162_to_f2(bu.z);
        const float2 b3 = gops_bf162_to_f2(bu.w);
        a0.x = fmaf(scale_b, b0.x, a0.x); a0.y = fmaf(scale_b, b0.y, a0.y);
        a1.x = fmaf(scale_b, b1.x, a1.x); a1.y = fmaf(scale_b, b1.y, a1.y);
        a2.x = fmaf(scale_b, b2.x, a2.x); a2.y = fmaf(scale_b, b2.y, a2.y);
        a3.x = fmaf(scale_b, b3.x, a3.x); a3.y = fmaf(scale_b, b3.y, a3.y);
        uint4 res;
        res.x = gops_f2_to_bf162(a0);
        res.y = gops_f2_to_bf162(a1);
        res.z = gops_f2_to_bf162(a2);
        res.w = gops_f2_to_bf162(a3);
        ov8[i] = res;
    }
}

__global__ void add_bias_scalar_bf16_kernel(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
    int64_t total, int32_t dim, int32_t b_is_broadcast, float scale_b)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total;
         i += stride) {
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[b_is_broadcast ? (i % dim) : i]);
        out[i] = __float2bfloat16_rn(fmaf(scale_b, bv, av));
    }
}

// ---------------------------------------------------------------------------
// 7. Sinusoidal timestep embedding in BF16
// ---------------------------------------------------------------------------

__global__ void tanh_bf16_kernel(const __nv_bfloat16* x, __nv_bfloat16* out, int64_t n, int32_t vec8_ok) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (vec8_ok) {
        const int64_t n8 = n >> 3;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x);
        uint4* ov8 = reinterpret_cast<uint4*>(out);
        for (int64_t i = tid; i < n8; i += stride) {
            const uint4 u = xv8[i];
            float2 f0 = gops_bf162_to_f2(u.x), f1 = gops_bf162_to_f2(u.y), f2 = gops_bf162_to_f2(u.z), f3 = gops_bf162_to_f2(u.w);
            f0.x = tanhf(f0.x);
            f0.y = tanhf(f0.y);
            f1.x = tanhf(f1.x);
            f1.y = tanhf(f1.y);
            f2.x = tanhf(f2.x);
            f2.y = tanhf(f2.y);
            f3.x = tanhf(f3.x);
            f3.y = tanhf(f3.y);
            ov8[i] = make_uint4(gops_f2_to_bf162(f0), gops_f2_to_bf162(f1), gops_f2_to_bf162(f2), gops_f2_to_bf162(f3));
        }
        for (int64_t i = (n8 << 3) + tid; i < n; i += stride) out[i] = __float2bfloat16_rn(tanhf(__bfloat162float(x[i])));
    } else {
        for (int64_t i = tid; i < n; i += stride) out[i] = __float2bfloat16_rn(tanhf(__bfloat162float(x[i])));
    }
}
__global__ void sinusoidal_embed_ex_bf16_kernel(
    const float* __restrict__ timesteps, __nv_bfloat16* __restrict__ out,
    int32_t batch, int32_t half, float neg_log_period_over_denom, int32_t flip_sin_to_cos) {
    const int32_t dim = half << 1, stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
    for (int32_t b = blockIdx.y; b < batch; b += gridDim.y) {
        const float t_val = timesteps[b];
        __nv_bfloat16* row = out + static_cast<int64_t>(b) * dim;
        for (int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < half; i += stride) {
            float s_val = 0.0f, c_val = 0.0f;
            sincosf(t_val * expf(neg_log_period_over_denom * static_cast<float>(i)), &s_val, &c_val);
            row[i] = __float2bfloat16_rn(flip_sin_to_cos ? c_val : s_val);
            row[i + half] = __float2bfloat16_rn(flip_sin_to_cos ? s_val : c_val);
        }
    }
}
__global__ void sinusoidal_embed_bf16_kernel(
    float t_scaled, __nv_bfloat16* __restrict__ out, int32_t half,
    float neg_log_period_over_half, int32_t flip_sin_to_cos) {
    const int32_t stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
    for (int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < half; i += stride) {
        float s_val = 0.0f, c_val = 0.0f;
        sincosf(t_scaled * expf(neg_log_period_over_half * static_cast<float>(i)), &s_val, &c_val);
        out[i] = __float2bfloat16_rn(flip_sin_to_cos ? c_val : s_val);
        out[i + half] = __float2bfloat16_rn(flip_sin_to_cos ? s_val : c_val);
    }
}

// ---------------------------------------------------------------------------
// 8. Device-side BF16 embedding lookup with strict bounds check
// ---------------------------------------------------------------------------

__global__ void embed_lookup_bf16_kernel(
    const int32_t* __restrict__ d_token_ids,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ out,
    int32_t seq_len,
    int32_t hidden_dim,
    int32_t vocab_size,
    int32_t vec8_ok)
{
    for (int s = blockIdx.x; s < seq_len; s += gridDim.x) {
        const int32_t tok = d_token_ids[s];
        const bool valid = (tok >= 0 && tok < vocab_size);
        const int64_t out_off = static_cast<int64_t>(s) * hidden_dim;
        if (vec8_ok) {
            const int dim8 = hidden_dim >> 3;
            uint4* ov8 = reinterpret_cast<uint4*>(out + out_off);
            if (valid) {
                const uint4* wv8 = reinterpret_cast<const uint4*>(
                    embed_w + static_cast<int64_t>(tok) * hidden_dim);
                for (int d = threadIdx.x; d < dim8; d += blockDim.x) {
                    ov8[d] = wv8[d];
                }
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (int d = threadIdx.x; d < dim8; d += blockDim.x) {
                    ov8[d] = z4;
                }
            }
        } else {
            __nv_bfloat16* o_row = out + out_off;
            if (valid) {
                const __nv_bfloat16* w_row = embed_w + static_cast<int64_t>(tok) * hidden_dim;
                for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
                    o_row[d] = w_row[d];
                }
            } else {
                const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
                for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
                    o_row[d] = z;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Vectorized BF16 <-> FP32 cast
// ---------------------------------------------------------------------------

template <int F32_TO_BF16>
__global__ void cast_bf16_f32_kernel(
    const void* __restrict__ src,
    void* __restrict__ dst,
    int64_t n,
    int32_t vec8_ok)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (F32_TO_BF16) {
        const float* s = static_cast<const float*>(src);
        __nv_bfloat16* d = static_cast<__nv_bfloat16*>(dst);
        if (vec8_ok) {
            const int64_t n8 = n >> 3;
            const float4* s4 = reinterpret_cast<const float4*>(s);
            uint4* d8 = reinterpret_cast<uint4*>(d);
            for (int64_t i = tid; i < n8; i += stride) {
                const float4 a = s4[i * 2];
                const float4 b = s4[i * 2 + 1];
                uint4 o;
                o.x = gops_f2_to_bf162(make_float2(a.x, a.y));
                o.y = gops_f2_to_bf162(make_float2(a.z, a.w));
                o.z = gops_f2_to_bf162(make_float2(b.x, b.y));
                o.w = gops_f2_to_bf162(make_float2(b.z, b.w));
                d8[i] = o;
            }
            for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
                d[i] = __float2bfloat16_rn(s[i]);
            }
        } else {
            for (int64_t i = tid; i < n; i += stride) {
                d[i] = __float2bfloat16_rn(s[i]);
            }
        }
    } else {
        const __nv_bfloat16* s = static_cast<const __nv_bfloat16*>(src);
        float* d = static_cast<float*>(dst);
        if (vec8_ok) {
            const int64_t n8 = n >> 3;
            const uint4* s8 = reinterpret_cast<const uint4*>(s);
            float4* d4 = reinterpret_cast<float4*>(d);
            for (int64_t i = tid; i < n8; i += stride) {
                const uint4 u = s8[i];
                const float2 f0 = gops_bf162_to_f2(u.x);
                const float2 f1 = gops_bf162_to_f2(u.y);
                const float2 f2 = gops_bf162_to_f2(u.z);
                const float2 f3 = gops_bf162_to_f2(u.w);
                d4[i * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
                d4[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
            for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
                d[i] = __bfloat162float(s[i]);
            }
        } else {
            for (int64_t i = tid; i < n; i += stride) {
                d[i] = __bfloat162float(s[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Direct BF16 linear fallback + dynamic cuBLASLt EPILOGUE_BIAS runtime
// ---------------------------------------------------------------------------

__global__ void linear_bf16_fallback_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    const int n_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int r_idx = blockIdx.y;
    if (r_idx >= rows || n_idx >= n_dim) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(r_idx) * k_dim;
    const __nv_bfloat16* wr = w + static_cast<int64_t>(n_idx) * k_dim;
    float acc = bias ? __bfloat162float(bias[n_idx]) : 0.0f;
    for (int k = 0; k < k_dim; ++k) {
        acc = fmaf(__bfloat162float(xr[k]), __bfloat162float(wr[k]), acc);
    }
    out[static_cast<int64_t>(r_idx) * n_dim + n_idx] = __float2bfloat16_rn(acc);
}

// ---------------------------------------------------------------------------
// 11. Accumulating non-finite BF16 counter (atomicAdd, no memset)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t count_nf_bf16x2(uint32_t u) {
    return ((u & 0x7F80u) == 0x7F80u) + ((u & 0x7F800000u) == 0x7F800000u);
}

__global__ void check_finite_bf16_accum_kernel(
    const uint16_t* __restrict__ x_bits, int64_t n, int32_t* __restrict__ d_cnt, int32_t vec8_ok) {
    __shared__ int32_t sh[32];
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int32_t lc = 0;
    if (vec8_ok) {
        const int64_t n8 = n >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x_bits);
        for (int64_t i = tid; i < n8; i += stride) {
            const uint4 u = x8[i];
            const int32_t c = count_nf_bf16x2(u.x) + count_nf_bf16x2(u.y) + count_nf_bf16x2(u.z) + count_nf_bf16x2(u.w);
            lc = es_diff_internal::sat_add_i32(lc, c);
        }
        for (int64_t i = (n8 << 3) + tid; i < n; i += stride) {
            if ((x_bits[i] & 0x7F80u) == 0x7F80u) lc = es_diff_internal::sat_add_i32(lc, 1);
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            if ((x_bits[i] & 0x7F80u) == 0x7F80u) lc = es_diff_internal::sat_add_i32(lc, 1);
        }
    }
    const int32_t tot = es_diff_internal::block_sum_sat_i32(lc, sh);
    if (threadIdx.x == 0 && tot > 0) {
        es_diff_internal::sat_atomic_add_i32(d_cnt, tot);
    }
}

}  // namespace

namespace es_internal {
void release_diff_graph_ops_stream(cudaStream_t s) {
    es_diff_internal::release_diff_lt_stream(s);
}
}  // namespace es_internal

extern "C" es_status_t es_diff_rmsnorm_bf16(
    const void* x, const void* weight, const void* residual_in, void* residual_out, void* out,
    int32_t rows, int32_t dim, float eps, int32_t add_residual, es_stream_t stream) {
    if (!x || !out || rows <= 0 || dim <= 0 || !isfinite(eps) || eps <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (add_residual != 0 && !residual_in) {
        return ES_ERR_INVALID_ARG;
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(x) |
                                 reinterpret_cast<uintptr_t>(out) |
                                 reinterpret_cast<uintptr_t>(weight) |
                                 (add_residual ? reinterpret_cast<uintptr_t>(residual_in) : 0u) |
                                 (add_residual ? reinterpret_cast<uintptr_t>(residual_out) : 0u);
    const bool use_vec8 = ((align_mask & 15u) == 0) && ((dim & 7) == 0);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int blocks = (rows > 65535) ? 65535 : rows;
    if (use_vec8) {
        const int dim8 = dim >> 3;
        const int threads = (dim8 > 256) ? 512 : ((dim8 > 128) ? 256 : ((dim8 > 64) ? 128 : 64));
        if (add_residual) {
            rmsnorm_vec8_bf16_kernel<1><<<blocks, threads, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x),
                static_cast<const __nv_bfloat16*>(weight),
                static_cast<const __nv_bfloat16*>(residual_in),
                static_cast<__nv_bfloat16*>(residual_out),
                static_cast<__nv_bfloat16*>(out),
                rows, dim, eps);
        } else {
            rmsnorm_vec8_bf16_kernel<0><<<blocks, threads, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x),
                static_cast<const __nv_bfloat16*>(weight),
                nullptr, nullptr,
                static_cast<__nv_bfloat16*>(out),
                rows, dim, eps);
        }
    } else {
        const int threads = (dim >= 256) ? 256 : ((dim >= 128) ? 128 : 64);
        rmsnorm_scalar_bf16_kernel<<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            static_cast<const __nv_bfloat16*>(residual_in),
            static_cast<__nv_bfloat16*>(residual_out),
            static_cast<__nv_bfloat16*>(out),
            rows, dim, eps, add_residual);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_rmsnorm_per_head_bf16(
    void* x, const void* weight, int32_t rows, int32_t num_heads, int32_t head_dim, float eps, es_stream_t stream) {
    if (!x || rows <= 0 || num_heads <= 0 || head_dim <= 0 || !isfinite(eps) || eps <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total_heads = static_cast<int64_t>(rows) * num_heads;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (head_dim <= 256) {
        const bool x_vec8 = (((reinterpret_cast<uintptr_t>(x) & 15u) == 0) && ((head_dim & 7) == 0));
        if (x_vec8) {
            const int32_t w_vec8 =
                (!weight || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0)) ? 1 : 0;
            const int64_t heads_per_block = (head_dim == 128) ? 8 : 4;
            const int64_t blocks64 = (total_heads + heads_per_block - 1) / heads_per_block;
            const int blocks = (blocks64 > 65535) ? 65535 : static_cast<int>(blocks64);
            rmsnorm_per_head_u4_bf16_kernel<<<blocks, 128, 0, s>>>(
                static_cast<__nv_bfloat16*>(x),
                static_cast<const __nv_bfloat16*>(weight),
                total_heads, head_dim, eps, w_vec8);
        } else {
            const int64_t blocks64 = (total_heads + 3) / 4;
            const int blocks = (blocks64 > 65535) ? 65535 : static_cast<int>(blocks64);
            rmsnorm_per_head_warp_bf16_kernel<<<blocks, 128, 0, s>>>(
                static_cast<__nv_bfloat16*>(x),
                static_cast<const __nv_bfloat16*>(weight),
                total_heads, head_dim, eps);
        }
    } else {
        const int blocks = (total_heads > 65535) ? 65535 : static_cast<int>(total_heads);
        const int threads = (head_dim >= 512) ? 256 : 128;
        rmsnorm_per_head_block_bf16_kernel<<<blocks, threads, 0, s>>>(
            static_cast<__nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(weight),
            total_heads, head_dim, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_layernorm_bf16(
    const void* x, const void* gamma, const void* beta, void* out,
    int32_t rows, int32_t dim, float eps, es_stream_t stream) {
    if (!x || !out || rows <= 0 || dim <= 0 || !isfinite(eps) || eps <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(x) |
                                 reinterpret_cast<uintptr_t>(out) |
                                 reinterpret_cast<uintptr_t>(gamma) |
                                 reinterpret_cast<uintptr_t>(beta);
    const bool use_vec8 = ((align_mask & 15u) == 0) && ((dim & 7) == 0);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int blocks = (rows > 65535) ? 65535 : rows;
    if (use_vec8) {
        const int dim8 = dim >> 3;
        const int threads = (dim8 > 256) ? 512 : ((dim8 > 128) ? 256 : ((dim8 > 64) ? 128 : 64));
        layernorm_vec8_bf16_kernel<<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gamma),
            static_cast<const __nv_bfloat16*>(beta),
            static_cast<__nv_bfloat16*>(out),
            rows, dim, eps);
    } else {
        const int threads = (dim >= 256) ? 256 : ((dim >= 128) ? 128 : 64);
        layernorm_scalar_bf16_kernel<<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gamma),
            static_cast<const __nv_bfloat16*>(beta),
            static_cast<__nv_bfloat16*>(out),
            rows, dim, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_swiglu_bf16(
    const void* gate, const void* up, void* out,
    int32_t rows, int32_t inter_dim, int32_t use_gelu, es_stream_t stream) {
    if (!gate || !up || !out || rows <= 0 || inter_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total = static_cast<int64_t>(rows) * inter_dim;
    const int32_t vec8_ok =
        (((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) |
           reinterpret_cast<uintptr_t>(out)) & 15u) == 0) ? 1 : 0;
    const int64_t work = vec8_ok ? ((total + 7) >> 3) : total;
    const int threads = 256;
    const int blocks = gops_grid_for_elems(work, threads);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (use_gelu) {
        swiglu_bf16_kernel<1><<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(gate),
            static_cast<const __nv_bfloat16*>(up),
            static_cast<__nv_bfloat16*>(out),
            total, vec8_ok);
    } else {
        swiglu_bf16_kernel<0><<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(gate),
            static_cast<const __nv_bfloat16*>(up),
            static_cast<__nv_bfloat16*>(out),
            total, vec8_ok);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

namespace {

template <int USE_GELU>
__global__ void swiglu_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ input,
    int32_t row_stride,
    int32_t gate_off,
    int32_t up_off,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t inter_dim,
    int32_t vec8_ok)
{
    const int64_t total = static_cast<int64_t>(rows) * inter_dim;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec8_ok) {
        const int32_t d8 = inter_dim >> 3;
        const int64_t total8 = static_cast<int64_t>(rows) * d8;
        for (int64_t i = tid; i < total8; i += stride) {
            const int64_t r = i / d8;
            const int32_t c8 = static_cast<int32_t>(i - r * d8);
            const int64_t row_base = r * row_stride;
            const uint4 gu = *reinterpret_cast<const uint4*>(input + row_base + gate_off + (c8 << 3));
            const uint4 uu = *reinterpret_cast<const uint4*>(input + row_base + up_off + (c8 << 3));
            float2 g0 = gops_bf162_to_f2(gu.x);
            float2 g1 = gops_bf162_to_f2(gu.y);
            float2 g2 = gops_bf162_to_f2(gu.z);
            float2 g3 = gops_bf162_to_f2(gu.w);
            const float2 u0 = gops_bf162_to_f2(uu.x);
            const float2 u1 = gops_bf162_to_f2(uu.y);
            const float2 u2 = gops_bf162_to_f2(uu.z);
            const float2 u3 = gops_bf162_to_f2(uu.w);
            if constexpr (USE_GELU) {
                g0.x = gelu_tanh_f32(g0.x) * u0.x; g0.y = gelu_tanh_f32(g0.y) * u0.y;
                g1.x = gelu_tanh_f32(g1.x) * u1.x; g1.y = gelu_tanh_f32(g1.y) * u1.y;
                g2.x = gelu_tanh_f32(g2.x) * u2.x; g2.y = gelu_tanh_f32(g2.y) * u2.y;
                g3.x = gelu_tanh_f32(g3.x) * u3.x; g3.y = gelu_tanh_f32(g3.y) * u3.y;
            } else {
                g0.x = silu_safe_f32(g0.x) * u0.x; g0.y = silu_safe_f32(g0.y) * u0.y;
                g1.x = silu_safe_f32(g1.x) * u1.x; g1.y = silu_safe_f32(g1.y) * u1.y;
                g2.x = silu_safe_f32(g2.x) * u2.x; g2.y = silu_safe_f32(g2.y) * u2.y;
                g3.x = silu_safe_f32(g3.x) * u3.x; g3.y = silu_safe_f32(g3.y) * u3.y;
            }
            reinterpret_cast<uint4*>(out)[i] = make_uint4(
                gops_f2_to_bf162(g0), gops_f2_to_bf162(g1),
                gops_f2_to_bf162(g2), gops_f2_to_bf162(g3));
        }
    } else {
        for (int64_t i = tid; i < total; i += stride) {
            const int64_t r = i / inter_dim;
            const int32_t c = static_cast<int32_t>(i - r * inter_dim);
            const int64_t row_base = r * row_stride;
            const float g = __bfloat162float(input[row_base + gate_off + c]);
            const float u = __bfloat162float(input[row_base + up_off + c]);
            const float act = USE_GELU ? gelu_tanh_f32(g) : silu_safe_f32(g);
            out[i] = __float2bfloat16_rn(act * u);
        }
    }
}

}  // namespace

extern "C" es_status_t es_diff_swiglu_strided_bf16(
    const void* input,
    int32_t row_stride,
    int32_t gate_off,
    int32_t up_off,
    void* out,
    int32_t rows,
    int32_t inter_dim,
    int32_t use_gelu,
    es_stream_t stream)
{
    if (!input || !out || input == out || rows <= 0 || inter_dim <= 0 || row_stride <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (gate_off < 0 || up_off < 0 ||
        static_cast<int64_t>(gate_off) + inter_dim > row_stride ||
        static_cast<int64_t>(up_off) + inter_dim > row_stride) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total = static_cast<int64_t>(rows) * inter_dim;
    const int32_t vec8_ok =
        (((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u &&
         ((row_stride | gate_off | up_off | inter_dim) & 7) == 0) ? 1 : 0;
    const int64_t work = vec8_ok ? (total >> 3) : total;
    const int threads = 256;
    const int blocks = gops_grid_for_elems(work, threads);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (use_gelu) {
        swiglu_strided_bf16_kernel<1><<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(input),
            row_stride, gate_off, up_off,
            static_cast<__nv_bfloat16*>(out),
            rows, inter_dim, vec8_ok);
    } else {
        swiglu_strided_bf16_kernel<0><<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(input),
            row_stride, gate_off, up_off,
            static_cast<__nv_bfloat16*>(out),
            rows, inter_dim, vec8_ok);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_act_bf16(
    const void* x,
    void* out,
    int64_t n,
    int32_t act_kind,
    es_stream_t stream)
{
    if (!x || !out || n <= 0 || act_kind < 0 || act_kind > 3) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t vec8_ok =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) ? 1 : 0;
    const int64_t work = vec8_ok ? ((n + 7) >> 3) : n;
    const int threads = 256;
    const int blocks = gops_grid_for_elems(work, threads);
    act_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<__nv_bfloat16*>(out),
        n, act_kind, vec8_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_add_bias_bf16(
    const void* a,
    const void* b,
    void* out,
    int32_t rows,
    int32_t dim,
    int32_t b_is_broadcast,
    float scale_b,
    es_stream_t stream)
{
    if (!a || !b || !out || rows <= 0 || dim <= 0 || !isfinite(scale_b)) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total = static_cast<int64_t>(rows) * dim;
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(a) |
                                 reinterpret_cast<uintptr_t>(b) |
                                 reinterpret_cast<uintptr_t>(out);
    const bool use_vec8 = ((align_mask & 15u) == 0) && ((dim & 7) == 0);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int threads = 256;
    if (use_vec8) {
        const int64_t total8 = total >> 3;
        const int blocks = gops_grid_for_elems(total8, threads);
        add_bias_vec8_bf16_kernel<<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(a),
            static_cast<const __nv_bfloat16*>(b),
            static_cast<__nv_bfloat16*>(out),
            rows, dim, b_is_broadcast, scale_b);
    } else {
        const int blocks = gops_grid_for_elems(total, threads);
        add_bias_scalar_bf16_kernel<<<blocks, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(a),
            static_cast<const __nv_bfloat16*>(b),
            static_cast<__nv_bfloat16*>(out),
            total, dim, b_is_broadcast, scale_b);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_tanh_bf16(const void* x, void* out, int64_t n, es_stream_t stream) {
    if (!x || !out || n <= 0) return ES_ERR_INVALID_ARG;
    const int32_t v8 = (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) ? 1 : 0;
    const int threads = 256, blocks = gops_grid_for_elems(v8 ? ((n + 7) >> 3) : n, threads);
    tanh_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), n, v8);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
extern "C" es_status_t es_diff_sinusoidal_embed_ex_bf16(
    const float* timesteps, void* out, int32_t batch, int32_t dim, float max_period,
    int32_t flip_sin_to_cos, int32_t denom_minus_one, es_stream_t stream) {
    if (!timesteps || !out || batch <= 0 || dim <= 0 || (dim & 1) != 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(max_period) || max_period <= 0.0f) return ES_ERR_INVALID_ARG;
    const int32_t half = dim >> 1, denom = denom_minus_one ? (half - 1) : half;
    if (denom <= 0) return ES_ERR_INVALID_ARG;
    const float nlpd = static_cast<float>(-log(static_cast<double>(max_period)) / static_cast<double>(denom));
    const int threads = (half >= 256) ? 256 : ((half >= 64) ? 64 : 32);
    const dim3 grid(static_cast<unsigned>(gops_grid_for_elems(half, threads)), static_cast<unsigned>((batch > 65535) ? 65535 : batch));
    sinusoidal_embed_ex_bf16_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        timesteps, static_cast<__nv_bfloat16*>(out), batch, half, nlpd, flip_sin_to_cos);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
extern "C" es_status_t es_diff_sinusoidal_embed_bf16(
    float t_val, void* out, int32_t dim, float max_period, float scale, int32_t flip_sin_to_cos, es_stream_t stream) {
    if (!out || dim <= 0 || (dim & 1) != 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(t_val) || !isfinite(max_period) || max_period <= 0.0f || !isfinite(scale)) return ES_ERR_INVALID_ARG;
    const int32_t half = dim >> 1;
    const float nlph = static_cast<float>(-log(static_cast<double>(max_period)) / static_cast<double>(half));
    const int threads = (half >= 256) ? 256 : ((half >= 64) ? 64 : 32), blocks = gops_grid_for_elems(half, threads);
    sinusoidal_embed_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        t_val * scale, static_cast<__nv_bfloat16*>(out), half, nlph, flip_sin_to_cos);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_embed_lookup_bf16(
    const int32_t* d_token_ids, const void* embed_w, void* out,
    int32_t seq_len, int32_t hidden_dim, int32_t vocab_size, es_stream_t stream) {
    if (!d_token_ids || !embed_w || !out || seq_len <= 0 || hidden_dim <= 0 || vocab_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t vec8_ok =
        (((reinterpret_cast<uintptr_t>(embed_w) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0 &&
         ((hidden_dim & 7) == 0)) ? 1 : 0;
    const int blocks = (seq_len > 65535) ? 65535 : seq_len;
    const int work = vec8_ok ? (hidden_dim >> 3) : hidden_dim;
    const int threads = (work >= 256) ? 256 : ((work >= 128) ? 128 : 64);
    embed_lookup_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        d_token_ids,
        static_cast<const __nv_bfloat16*>(embed_w),
        static_cast<__nv_bfloat16*>(out),
        seq_len, hidden_dim, vocab_size, vec8_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_cast_bf16_f32(
    const void* src, void* dst, int64_t n, int32_t f32_to_bf16, es_stream_t stream) {
    if (!src || !dst || n <= 0 || (f32_to_bf16 != 0 && f32_to_bf16 != 1)) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t vec8_ok =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0) ? 1 : 0;
    const int64_t work = vec8_ok ? ((n + 7) >> 3) : n;
    const int threads = 256;
    const int blocks = gops_grid_for_elems(work, threads);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (f32_to_bf16) {
        cast_bf16_f32_kernel<1><<<blocks, threads, 0, s>>>(src, dst, n, vec8_ok);
    } else {
        cast_bf16_f32_kernel<0><<<blocks, threads, 0, s>>>(src, dst, n, vec8_ok);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_linear_bf16(
    const void* x, const void* w, const void* bias, void* out,
    int32_t rows, int32_t k_dim, int32_t n_dim, es_stream_t stream) {
    if (!x || !w || !out || rows <= 0 || k_dim <= 0 || n_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (es_diff_internal::diff_lt_linear_bf16(x, w, bias, out, n_dim, rows, k_dim, 1.0f, 0.0f, s)) {
        return ES_OK;
    }
    cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(s);
    if (cublas_h) {
        // Row-major out[rows, n_dim] = x[rows, k_dim] @ w[n_dim, k_dim]^T
        // <=> Col-major out_col[n_dim, rows] = w_col[k_dim, n_dim]^T @ x_col[k_dim, rows].
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const cublasStatus_t cst = cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            n_dim, rows, k_dim,
            &alpha,
            w, CUDA_R_16BF, k_dim,
            x, CUDA_R_16BF, k_dim,
            &beta,
            out, CUDA_R_16BF, n_dim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cst == CUBLAS_STATUS_SUCCESS) {
            if (bias) {
                return es_diff_add_bias_bf16(out, bias, out, rows, n_dim, 1, 1.0f, stream);
            }
            return ES_OK;
        }
    }
    if (rows > 65535) return ES_ERR_INVALID_ARG;
    const dim3 block(128);
    const dim3 grid(static_cast<unsigned>((n_dim + 127) / 128), static_cast<unsigned>(rows));
    linear_bf16_fallback_kernel<<<grid, block, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out),
        rows, k_dim, n_dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_check_finite_bf16_accum(
    const void* x,
    int64_t n,
    int32_t* d_nonfinite_count,
    es_stream_t stream)
{
    if (!x || !d_nonfinite_count || n <= 0) return ES_ERR_INVALID_ARG;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int32_t vec8_ok = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) ? 1 : 0;
    const int64_t work = vec8_ok ? ((n + 7) >> 3) : n;
    const int threads = 256;
    const int blocks = gops_grid_for_elems(work, threads);
    check_finite_bf16_accum_kernel<<<blocks, threads, 0, s>>>(
        static_cast<const uint16_t*>(x), n, d_nonfinite_count, vec8_ok);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
