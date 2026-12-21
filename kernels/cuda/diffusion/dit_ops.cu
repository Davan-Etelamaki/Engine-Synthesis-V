// Diffusion transformer and adapter CUDA kernels: vectorized AdaLN modulation,
// gated residual addition, 3D/4D split-half rotary embeddings, tiled online-softmax
// mixed causal/bidirectional SDPA, and vectorized non-destructive BF16 LoRA apply.
// All entry points accumulate in FP32, accept explicit streams, and have zero globals.

#include "diffusion_common.cuh"
#include "diffusion_lt.cuh"
#include "dit_sdpa.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kDitLog2e = 1.4426950408889634f;

__device__ __forceinline__ float2 dit_bf162_to_f2(uint32_t packed) {
    return es_diff_internal::bf162_to_f2(packed);
}

__device__ __forceinline__ uint32_t dit_f2_to_bf162(float2 v) {
    return es_diff_internal::f2_to_bf162(v);
}

__device__ __forceinline__ void welford_push_u4_dit(es_diff_internal::WelfordF32& wf, const uint4& u) {
    const float2 f0 = dit_bf162_to_f2(u.x);
    const float2 f1 = dit_bf162_to_f2(u.y);
    const float2 f2 = dit_bf162_to_f2(u.z);
    const float2 f3 = dit_bf162_to_f2(u.w);
    es_diff_internal::welford_push_f32(wf, f0.x);
    es_diff_internal::welford_push_f32(wf, f0.y);
    es_diff_internal::welford_push_f32(wf, f1.x);
    es_diff_internal::welford_push_f32(wf, f1.y);
    es_diff_internal::welford_push_f32(wf, f2.x);
    es_diff_internal::welford_push_f32(wf, f2.y);
    es_diff_internal::welford_push_f32(wf, f3.x);
    es_diff_internal::welford_push_f32(wf, f3.y);
}

__global__ void adaln_modulate_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int32_t dim,
    float eps)
{
    __shared__ es_diff_internal::WelfordF32 sh_w[32];

    const int row = blockIdx.x;
    const int dim8 = dim >> 3;
    const int tid = threadIdx.x;
    const uint4* xv8 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * dim);
    uint4* ov8 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * dim);

    const bool single_u4 = (dim8 <= blockDim.x);
    uint4 u_cached = make_uint4(0u, 0u, 0u, 0u);
    es_diff_internal::WelfordF32 wf = {0.0f, 0.0f, 0.0f};

    if (single_u4) {
        if (tid < dim8) {
            u_cached = xv8[tid];
            welford_push_u4_dit(wf, u_cached);
        }
    } else {
        for (int i = tid; i < dim8; i += blockDim.x) {
            welford_push_u4_dit(wf, xv8[i]);
        }
    }

    const es_diff_internal::WelfordF32 tot = es_diff_internal::block_welford_f32(wf, sh_w);
    const float inv_dim = 1.0f / static_cast<float>(dim);
    const float mean = tot.mean;
    const float var = fmaxf(tot.m2 * inv_dim, 0.0f);
    const float rstd = rsqrtf(var + eps);

    const uint4* shv8 = shift ? reinterpret_cast<const uint4*>(shift) : nullptr;
    const uint4* scv8 = scale ? reinterpret_cast<const uint4*>(scale) : nullptr;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int i = tid; i < dim8; i += blockDim.x) {
        const uint4 u = single_u4 ? u_cached : xv8[i];
        const uint4 sc_u = scv8 ? scv8[i] : z4;
        const uint4 sh_u = shv8 ? shv8[i] : z4;

        float2 f0 = dit_bf162_to_f2(u.x);
        float2 f1 = dit_bf162_to_f2(u.y);
        float2 f2 = dit_bf162_to_f2(u.z);
        float2 f3 = dit_bf162_to_f2(u.w);

        const float2 sc0 = dit_bf162_to_f2(sc_u.x);
        const float2 sc1 = dit_bf162_to_f2(sc_u.y);
        const float2 sc2 = dit_bf162_to_f2(sc_u.z);
        const float2 sc3 = dit_bf162_to_f2(sc_u.w);

        const float2 sh0_v = dit_bf162_to_f2(sh_u.x);
        const float2 sh1_v = dit_bf162_to_f2(sh_u.y);
        const float2 sh2_v = dit_bf162_to_f2(sh_u.z);
        const float2 sh3_v = dit_bf162_to_f2(sh_u.w);

        f0.x = fmaf(1.0f + sc0.x, (f0.x - mean) * rstd, sh0_v.x);
        f0.y = fmaf(1.0f + sc0.y, (f0.y - mean) * rstd, sh0_v.y);
        f1.x = fmaf(1.0f + sc1.x, (f1.x - mean) * rstd, sh1_v.x);
        f1.y = fmaf(1.0f + sc1.y, (f1.y - mean) * rstd, sh1_v.y);
        f2.x = fmaf(1.0f + sc2.x, (f2.x - mean) * rstd, sh2_v.x);
        f2.y = fmaf(1.0f + sc2.y, (f2.y - mean) * rstd, sh2_v.y);
        f3.x = fmaf(1.0f + sc3.x, (f3.x - mean) * rstd, sh3_v.x);
        f3.y = fmaf(1.0f + sc3.y, (f3.y - mean) * rstd, sh3_v.y);

        uint4 res;
        res.x = dit_f2_to_bf162(f0);
        res.y = dit_f2_to_bf162(f1);
        res.z = dit_f2_to_bf162(f2);
        res.w = dit_f2_to_bf162(f3);
        ov8[i] = res;
    }
}

__global__ void adaln_modulate_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int32_t dim,
    float eps)
{
    __shared__ es_diff_internal::WelfordF32 sh_w[32];
    const int row = blockIdx.x;
    const int64_t row_off = static_cast<int64_t>(row) * dim;
    const float inv_dim = 1.0f / static_cast<float>(dim);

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
        const float sc = scale ? __bfloat162float(scale[d]) : 0.0f;
        const float sh = shift ? __bfloat162float(shift[d]) : 0.0f;
        out[row_off + d] = __float2bfloat16_rn(fmaf(1.0f + sc, norm, sh));
    }
}

__global__ void gated_residual_vec8_bf16_kernel(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* out,
    int32_t rows,
    int32_t dim8)
{
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c8 >= dim8) return;
    const uint4 gu = reinterpret_cast<const uint4*>(gate)[c8];
    const float2 g0 = dit_bf162_to_f2(gu.x);
    const float2 g1 = dit_bf162_to_f2(gu.y);
    const float2 g2 = dit_bf162_to_f2(gu.z);
    const float2 g3 = dit_bf162_to_f2(gu.w);
    const int64_t r_stride = dim8;
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        const int64_t off = static_cast<int64_t>(r) * r_stride + c8;
        const uint4 ru = reinterpret_cast<const uint4*>(residual)[off];
        const uint4 xu = reinterpret_cast<const uint4*>(x)[off];
        float2 rf0 = dit_bf162_to_f2(ru.x), rf1 = dit_bf162_to_f2(ru.y);
        float2 rf2 = dit_bf162_to_f2(ru.z), rf3 = dit_bf162_to_f2(ru.w);
        const float2 xf0 = dit_bf162_to_f2(xu.x), xf1 = dit_bf162_to_f2(xu.y);
        const float2 xf2 = dit_bf162_to_f2(xu.z), xf3 = dit_bf162_to_f2(xu.w);
        rf0.x = fmaf(g0.x, xf0.x, rf0.x); rf0.y = fmaf(g0.y, xf0.y, rf0.y);
        rf1.x = fmaf(g1.x, xf1.x, rf1.x); rf1.y = fmaf(g1.y, xf1.y, rf1.y);
        rf2.x = fmaf(g2.x, xf2.x, rf2.x); rf2.y = fmaf(g2.y, xf2.y, rf2.y);
        rf3.x = fmaf(g3.x, xf3.x, rf3.x); rf3.y = fmaf(g3.y, xf3.y, rf3.y);
        reinterpret_cast<uint4*>(out)[off] = make_uint4(
            dit_f2_to_bf162(rf0), dit_f2_to_bf162(rf1), dit_f2_to_bf162(rf2), dit_f2_to_bf162(rf3));
    }
}

__global__ void gated_residual_bf16_kernel(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* out,
    int32_t rows,
    int32_t dim)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const float gv = __bfloat162float(gate[d]);
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        const int64_t idx = static_cast<int64_t>(r) * dim + d;
        const float rv = __bfloat162float(residual[idx]);
        const float xv = __bfloat162float(x[idx]);
        out[idx] = __float2bfloat16_rn(fmaf(gv, xv, rv));
    }
}

// Fused gated residual + AdaLN modulation:
//   res = residual + gate * x (written to res_out if non-NULL)
//   norm_out = (1 + scale) * LN(res) + shift.
__global__ void gated_res_adaln_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ norm_out,
    int32_t dim,
    float eps)
{
    __shared__ es_diff_internal::WelfordF32 sh_w[32];
    const int row = blockIdx.x;
    const int dim8 = dim >> 3;
    const int tid = threadIdx.x;
    const int64_t row_off = static_cast<int64_t>(row) * dim;
    const uint4* rv8 = reinterpret_cast<const uint4*>(residual + row_off);
    const uint4* xv8 = reinterpret_cast<const uint4*>(x + row_off);
    const uint4* gv8 = reinterpret_cast<const uint4*>(gate);
    const uint4* shv8 = shift ? reinterpret_cast<const uint4*>(shift) : nullptr;
    const uint4* scv8 = scale ? reinterpret_cast<const uint4*>(scale) : nullptr;
    uint4* ro8 = res_out ? reinterpret_cast<uint4*>(res_out + row_off) : nullptr;
    uint4* no8 = reinterpret_cast<uint4*>(norm_out + row_off);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const bool single_u4 = (dim8 <= blockDim.x);
    float2 c0 = make_float2(0.0f, 0.0f), c1 = make_float2(0.0f, 0.0f);
    float2 c2 = make_float2(0.0f, 0.0f), c3 = make_float2(0.0f, 0.0f);
    es_diff_internal::WelfordF32 wf = {0.0f, 0.0f, 0.0f};

    auto compute_res_u4 = [&](int i, float2& f0, float2& f1, float2& f2, float2& f3) {
        const uint4 ru = rv8[i], xu = xv8[i], gu = gv8[i];
        f0 = dit_bf162_to_f2(ru.x); f1 = dit_bf162_to_f2(ru.y);
        f2 = dit_bf162_to_f2(ru.z); f3 = dit_bf162_to_f2(ru.w);
        const float2 xf0 = dit_bf162_to_f2(xu.x), xf1 = dit_bf162_to_f2(xu.y);
        const float2 xf2 = dit_bf162_to_f2(xu.z), xf3 = dit_bf162_to_f2(xu.w);
        const float2 g0 = dit_bf162_to_f2(gu.x), g1 = dit_bf162_to_f2(gu.y);
        const float2 g2 = dit_bf162_to_f2(gu.z), g3 = dit_bf162_to_f2(gu.w);
        f0.x = fmaf(g0.x, xf0.x, f0.x); f0.y = fmaf(g0.y, xf0.y, f0.y);
        f1.x = fmaf(g1.x, xf1.x, f1.x); f1.y = fmaf(g1.y, xf1.y, f1.y);
        f2.x = fmaf(g2.x, xf2.x, f2.x); f2.y = fmaf(g2.y, xf2.y, f2.y);
        f3.x = fmaf(g3.x, xf3.x, f3.x); f3.y = fmaf(g3.y, xf3.y, f3.y);
    };

    if (single_u4) {
        if (tid < dim8) {
            compute_res_u4(tid, c0, c1, c2, c3);
            if (ro8) ro8[tid] = make_uint4(dit_f2_to_bf162(c0), dit_f2_to_bf162(c1),
                                           dit_f2_to_bf162(c2), dit_f2_to_bf162(c3));
            es_diff_internal::welford_push_f32(wf, c0.x); es_diff_internal::welford_push_f32(wf, c0.y);
            es_diff_internal::welford_push_f32(wf, c1.x); es_diff_internal::welford_push_f32(wf, c1.y);
            es_diff_internal::welford_push_f32(wf, c2.x); es_diff_internal::welford_push_f32(wf, c2.y);
            es_diff_internal::welford_push_f32(wf, c3.x); es_diff_internal::welford_push_f32(wf, c3.y);
        }
    } else {
        for (int i = tid; i < dim8; i += blockDim.x) {
            float2 f0, f1, f2, f3;
            compute_res_u4(i, f0, f1, f2, f3);
            if (ro8) ro8[i] = make_uint4(dit_f2_to_bf162(f0), dit_f2_to_bf162(f1),
                                         dit_f2_to_bf162(f2), dit_f2_to_bf162(f3));
            es_diff_internal::welford_push_f32(wf, f0.x); es_diff_internal::welford_push_f32(wf, f0.y);
            es_diff_internal::welford_push_f32(wf, f1.x); es_diff_internal::welford_push_f32(wf, f1.y);
            es_diff_internal::welford_push_f32(wf, f2.x); es_diff_internal::welford_push_f32(wf, f2.y);
            es_diff_internal::welford_push_f32(wf, f3.x); es_diff_internal::welford_push_f32(wf, f3.y);
        }
    }

    const es_diff_internal::WelfordF32 tot = es_diff_internal::block_welford_f32(wf, sh_w);
    const float mean = tot.mean;
    const float rstd = rsqrtf(fmaxf(tot.m2 / static_cast<float>(dim), 0.0f) + eps);

    for (int i = tid; i < dim8; i += blockDim.x) {
        float2 f0, f1, f2, f3;
        if (single_u4) {
            f0 = c0; f1 = c1; f2 = c2; f3 = c3;
        } else {
            compute_res_u4(i, f0, f1, f2, f3);
        }
        const uint4 scu = scv8 ? scv8[i] : z4;
        const uint4 shu = shv8 ? shv8[i] : z4;
        const float2 sc0 = dit_bf162_to_f2(scu.x), sc1 = dit_bf162_to_f2(scu.y);
        const float2 sc2 = dit_bf162_to_f2(scu.z), sc3 = dit_bf162_to_f2(scu.w);
        const float2 sh0 = dit_bf162_to_f2(shu.x), sh1 = dit_bf162_to_f2(shu.y);
        const float2 sh2 = dit_bf162_to_f2(shu.z), sh3 = dit_bf162_to_f2(shu.w);
        f0.x = fmaf(1.0f + sc0.x, (f0.x - mean) * rstd, sh0.x);
        f0.y = fmaf(1.0f + sc0.y, (f0.y - mean) * rstd, sh0.y);
        f1.x = fmaf(1.0f + sc1.x, (f1.x - mean) * rstd, sh1.x);
        f1.y = fmaf(1.0f + sc1.y, (f1.y - mean) * rstd, sh1.y);
        f2.x = fmaf(1.0f + sc2.x, (f2.x - mean) * rstd, sh2.x);
        f2.y = fmaf(1.0f + sc2.y, (f2.y - mean) * rstd, sh2.y);
        f3.x = fmaf(1.0f + sc3.x, (f3.x - mean) * rstd, sh3.x);
        f3.y = fmaf(1.0f + sc3.y, (f3.y - mean) * rstd, sh3.y);
        no8[i] = make_uint4(dit_f2_to_bf162(f0), dit_f2_to_bf162(f1),
                            dit_f2_to_bf162(f2), dit_f2_to_bf162(f3));
    }
}

__global__ void gated_res_adaln_bf16_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ norm_out,
    int32_t dim,
    float eps)
{
    __shared__ es_diff_internal::WelfordF32 sh_w[32];
    const int64_t row_off = static_cast<int64_t>(blockIdx.x) * dim;
    es_diff_internal::WelfordF32 wf = {0.0f, 0.0f, 0.0f};
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float rv = __bfloat162float(residual[row_off + d]);
        const float xv = __bfloat162float(x[row_off + d]);
        const float gv = __bfloat162float(gate[d]);
        const float res = fmaf(gv, xv, rv);
        if (res_out) res_out[row_off + d] = __float2bfloat16_rn(res);
        es_diff_internal::welford_push_f32(wf, res);
    }
    const es_diff_internal::WelfordF32 tot = es_diff_internal::block_welford_f32(wf, sh_w);
    const float mean = tot.mean;
    const float rstd = rsqrtf(fmaxf(tot.m2 / static_cast<float>(dim), 0.0f) + eps);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float rv = __bfloat162float(residual[row_off + d]);
        const float xv = __bfloat162float(x[row_off + d]);
        const float gv = __bfloat162float(gate[d]);
        const float res = fmaf(gv, xv, rv);
        const float sc = scale ? __bfloat162float(scale[d]) : 0.0f;
        const float sh = shift ? __bfloat162float(shift[d]) : 0.0f;
        norm_out[row_off + d] = __float2bfloat16_rn(fmaf(1.0f + sc, (res - mean) * rstd, sh));
    }
}

__device__ __forceinline__ void dit_rope_sincos(double angle_d, float* s_out, float* c_out) {
    // Exact FP64 range reduction into [-pi, pi] avoids Cody-Waite/Payne-Hanek STACK spill
    // from libc sincosf while staying accurate at very large RoPE positions.
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double k = rint(angle_d * kInvTwoPi);
    const float red = static_cast<float>(fma(-k, kTwoPi, angle_d));
    __sincosf(red, s_out, c_out);
}

template <bool INTERLEAVED>
__global__ void mrope_3d_bf16_kernel(
    __nv_bfloat16* __restrict__ qk,
    const int32_t* __restrict__ pos_3d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    float neg2_log2_theta)
{
    const int half_d = head_dim >> 1;
    const int half0 = dim0 >> 1;
    const int half1 = dim1 >> 1;
    const int h = blockIdx.y;
    const int s = blockIdx.z;
    if (s >= seq_len || h >= num_heads) return;

    const int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= half_d) return;

    const int32_t p0 = pos_3d[static_cast<int64_t>(s) * 3 + 0];
    const int32_t p1 = pos_3d[static_cast<int64_t>(s) * 3 + 1];
    const int32_t p2 = pos_3d[static_cast<int64_t>(s) * 3 + 2];

    int i0 = 0;
    int i1 = 0;
    float angle = 0.0f;

    if (pair_idx < half0) {
        const int local_i = pair_idx;
        if constexpr (INTERLEAVED) {
            i0 = local_i << 1;
            i1 = i0 + 1;
        } else {
            i0 = local_i;
            i1 = local_i + half0;
        }
        const float inv_freq = exp2f(neg2_log2_theta * static_cast<float>(local_i) / static_cast<float>(dim0));
        angle = static_cast<float>(p0) * inv_freq;
    } else if (pair_idx < half0 + half1) {
        const int local_i = pair_idx - half0;
        if constexpr (INTERLEAVED) {
            i0 = dim0 + (local_i << 1);
            i1 = i0 + 1;
        } else {
            i0 = dim0 + local_i;
            i1 = dim0 + local_i + half1;
        }
        const float inv_freq = exp2f(neg2_log2_theta * static_cast<float>(local_i) / static_cast<float>(dim1));
        angle = static_cast<float>(p1) * inv_freq;
    } else {
        const int local_i = pair_idx - half0 - half1;
        const int off = dim0 + dim1;
        const int half2 = dim2 >> 1;
        if constexpr (INTERLEAVED) {
            i0 = off + (local_i << 1);
            i1 = i0 + 1;
        } else {
            i0 = off + local_i;
            i1 = off + local_i + half2;
        }
        const float inv_freq = exp2f(neg2_log2_theta * static_cast<float>(local_i) / static_cast<float>(dim2));
        angle = static_cast<float>(p2) * inv_freq;
    }

    float sin_v = 0.0f;
    float cos_v = 0.0f;
    dit_rope_sincos(static_cast<double>(angle), &sin_v, &cos_v);

    const int64_t base = (static_cast<int64_t>(s) * num_heads + h) * head_dim;
    const float x0 = __bfloat162float(qk[base + i0]);
    const float x1 = __bfloat162float(qk[base + i1]);
    qk[base + i0] = __float2bfloat16_rn(fmaf(x0, cos_v, -x1 * sin_v));
    qk[base + i1] = __float2bfloat16_rn(fmaf(x0, sin_v, x1 * cos_v));
}

template <bool INTERLEAVED>
__global__ void mrope_4d_bf16_kernel(
    __nv_bfloat16* __restrict__ qk,
    const int32_t* __restrict__ pos_4d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    int32_t dim3,
    float inv_dim0,
    float inv_dim1,
    float inv_dim2,
    float inv_dim3,
    int32_t pos_aligned16)
{
    const int half_d = head_dim >> 1;
    const int half0 = dim0 >> 1;
    const int half1 = dim1 >> 1;
    const int half2 = dim2 >> 1;
    const int half3 = dim3 >> 1;
    const int h = blockIdx.y;
    const int s = blockIdx.z;
    if (s >= seq_len || h >= num_heads) return;

    const int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= half_d) return;

    int32_t p0, p1, p2, p3;
    if (pos_aligned16) {
        const int4 pv = reinterpret_cast<const int4*>(pos_4d)[s];
        p0 = pv.x;
        p1 = pv.y;
        p2 = pv.z;
        p3 = pv.w;
    } else {
        const int64_t pb = static_cast<int64_t>(s) * 4;
        p0 = pos_4d[pb + 0];
        p1 = pos_4d[pb + 1];
        p2 = pos_4d[pb + 2];
        p3 = pos_4d[pb + 3];
    }

    int i0 = 0;
    int i1 = 0;
    float angle = 0.0f;

    if (pair_idx < half0) {
        const int local_i = pair_idx;
        if constexpr (INTERLEAVED) {
            i0 = local_i << 1;
            i1 = i0 + 1;
        } else {
            i0 = local_i;
            i1 = local_i + half0;
        }
        angle = static_cast<float>(p0) * exp2f(inv_dim0 * static_cast<float>(local_i));
    } else if (pair_idx < half0 + half1) {
        const int local_i = pair_idx - half0;
        if constexpr (INTERLEAVED) {
            i0 = dim0 + (local_i << 1);
            i1 = i0 + 1;
        } else {
            i0 = dim0 + local_i;
            i1 = dim0 + local_i + half1;
        }
        angle = static_cast<float>(p1) * exp2f(inv_dim1 * static_cast<float>(local_i));
    } else if (pair_idx < half0 + half1 + half2) {
        const int local_i = pair_idx - half0 - half1;
        const int off = dim0 + dim1;
        if constexpr (INTERLEAVED) {
            i0 = off + (local_i << 1);
            i1 = i0 + 1;
        } else {
            i0 = off + local_i;
            i1 = off + local_i + half2;
        }
        angle = static_cast<float>(p2) * exp2f(inv_dim2 * static_cast<float>(local_i));
    } else {
        const int local_i = pair_idx - half0 - half1 - half2;
        const int off = dim0 + dim1 + dim2;
        if constexpr (INTERLEAVED) {
            i0 = off + (local_i << 1);
            i1 = i0 + 1;
        } else {
            i0 = off + local_i;
            i1 = off + local_i + half3;
        }
        angle = static_cast<float>(p3) * exp2f(inv_dim3 * static_cast<float>(local_i));
    }

    float sin_v = 0.0f;
    float cos_v = 0.0f;
    dit_rope_sincos(static_cast<double>(angle), &sin_v, &cos_v);

    const int64_t base = (static_cast<int64_t>(s) * num_heads + h) * head_dim;
    const float x0 = __bfloat162float(qk[base + i0]);
    const float x1 = __bfloat162float(qk[base + i1]);
    qk[base + i0] = __float2bfloat16_rn(fmaf(x0, cos_v, -x1 * sin_v));
    qk[base + i1] = __float2bfloat16_rn(fmaf(x0, sin_v, x1 * cos_v));
}

// Stage 1: tmp_rank[r, k] = dot(x[r, :], a_mat[k, :]) in FP32.
// Each warp computes 2 rank entries simultaneously to halve global x reads.
__global__ void lora_stage1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ a_mat,
    float* __restrict__ tmp_rank,
    int32_t rows,
    int32_t in_dim,
    int32_t rank,
    int32_t vec8_ok)
{
    constexpr int WARPS_PER_BLOCK = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int k0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * 2;
    const int r = blockIdx.y;
    if (r >= rows || k0 >= rank) return;
    const bool has_k1 = (k0 + 1 < rank);

    const __nv_bfloat16* x_row = x + static_cast<int64_t>(r) * in_dim;
    const __nv_bfloat16* a0 = a_mat + static_cast<int64_t>(k0) * in_dim;
    const __nv_bfloat16* a1 = has_k1 ? (a0 + in_dim) : a0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (vec8_ok) {
        const int in8 = in_dim >> 3;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x_row);
        const uint4* a0v = reinterpret_cast<const uint4*>(a0);
        const uint4* a1v = reinterpret_cast<const uint4*>(a1);
        for (int i = lane; i < in8; i += 32) {
            const uint4 xu = xv8[i];
            const float2 fx0 = dit_bf162_to_f2(xu.x);
            const float2 fx1 = dit_bf162_to_f2(xu.y);
            const float2 fx2 = dit_bf162_to_f2(xu.z);
            const float2 fx3 = dit_bf162_to_f2(xu.w);

            const uint4 au0 = a0v[i];
            const float2 fa0 = dit_bf162_to_f2(au0.x);
            const float2 fa1 = dit_bf162_to_f2(au0.y);
            const float2 fa2 = dit_bf162_to_f2(au0.z);
            const float2 fa3 = dit_bf162_to_f2(au0.w);
            acc0 = fmaf(fx0.x, fa0.x, acc0);
            acc0 = fmaf(fx0.y, fa0.y, acc0);
            acc0 = fmaf(fx1.x, fa1.x, acc0);
            acc0 = fmaf(fx1.y, fa1.y, acc0);
            acc0 = fmaf(fx2.x, fa2.x, acc0);
            acc0 = fmaf(fx2.y, fa2.y, acc0);
            acc0 = fmaf(fx3.x, fa3.x, acc0);
            acc0 = fmaf(fx3.y, fa3.y, acc0);

            if (has_k1) {
                const uint4 au1 = a1v[i];
                const float2 fb0 = dit_bf162_to_f2(au1.x);
                const float2 fb1 = dit_bf162_to_f2(au1.y);
                const float2 fb2 = dit_bf162_to_f2(au1.z);
                const float2 fb3 = dit_bf162_to_f2(au1.w);
                acc1 = fmaf(fx0.x, fb0.x, acc1);
                acc1 = fmaf(fx0.y, fb0.y, acc1);
                acc1 = fmaf(fx1.x, fb1.x, acc1);
                acc1 = fmaf(fx1.y, fb1.y, acc1);
                acc1 = fmaf(fx2.x, fb2.x, acc1);
                acc1 = fmaf(fx2.y, fb2.y, acc1);
                acc1 = fmaf(fx3.x, fb3.x, acc1);
                acc1 = fmaf(fx3.y, fb3.y, acc1);
            }
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) {
            const float xv = __bfloat162float(x_row[i]);
            acc0 = fmaf(xv, __bfloat162float(a0[i]), acc0);
            if (has_k1) acc1 = fmaf(xv, __bfloat162float(a1[i]), acc1);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        tmp_rank[static_cast<int64_t>(r) * rank + k0] = acc0;
        if (has_k1) tmp_rank[static_cast<int64_t>(r) * rank + k0 + 1] = acc1;
    }
}

// Stage 2: out[r, o] += scale * dot(tmp_rank[r, :], b_mat[o, :]) in FP32.
// Cooperatively caches tmp_rank tiles in shared memory and uses uint4 loads for b_mat.
__global__ void lora_stage2_bf16_kernel(
    const float* __restrict__ tmp_rank,
    const __nv_bfloat16* __restrict__ b_mat,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t rank,
    float scale,
    int32_t b_vec8_ok)
{
    constexpr int TILE_R = 64;
    __shared__ float sh_t[TILE_R];

    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const float* t_row = tmp_rank + static_cast<int64_t>(r) * rank;
    const __nv_bfloat16* b_row = b_mat + static_cast<int64_t>(o) * rank;
    float acc = 0.0f;

    for (int k0 = 0; k0 < rank; k0 += TILE_R) {
        const int r_lim = ((k0 + TILE_R) <= rank) ? TILE_R : (rank - k0);
        for (int i = threadIdx.x; i < r_lim; i += blockDim.x) {
            sh_t[i] = t_row[k0 + i];
        }
        __syncthreads();

        if (r < rows && o < out_dim) {
            if (b_vec8_ok && ((r_lim & 7) == 0)) {
                const uint4* bv8 = reinterpret_cast<const uint4*>(b_row + k0);
                const int r8 = r_lim >> 3;
                for (int i = 0; i < r8; ++i) {
                    const uint4 bu = bv8[i];
                    const float2 b0 = dit_bf162_to_f2(bu.x);
                    const float2 b1 = dit_bf162_to_f2(bu.y);
                    const float2 b2 = dit_bf162_to_f2(bu.z);
                    const float2 b3 = dit_bf162_to_f2(bu.w);
                    const int base_k = i << 3;
                    acc = fmaf(sh_t[base_k + 0], b0.x, acc);
                    acc = fmaf(sh_t[base_k + 1], b0.y, acc);
                    acc = fmaf(sh_t[base_k + 2], b1.x, acc);
                    acc = fmaf(sh_t[base_k + 3], b1.y, acc);
                    acc = fmaf(sh_t[base_k + 4], b2.x, acc);
                    acc = fmaf(sh_t[base_k + 5], b2.y, acc);
                    acc = fmaf(sh_t[base_k + 6], b3.x, acc);
                    acc = fmaf(sh_t[base_k + 7], b3.y, acc);
                }
            } else {
                for (int i = 0; i < r_lim; ++i) {
                    acc = fmaf(sh_t[i], __bfloat162float(b_row[k0 + i]), acc);
                }
            }
        }
        __syncthreads();
    }

    if (r < rows && o < out_dim) {
        const int64_t out_idx = static_cast<int64_t>(r) * out_dim + o;
        const float prev = __bfloat162float(out[out_idx]);
        out[out_idx] = __float2bfloat16_rn(fmaf(scale, acc, prev));
    }
}

}  // namespace

static es_status_t launch_gqa_sdpa_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t causal_prefix_len,
    float sm_scale,
    es_stream_t stream)
{
    const float sm_scale_log2 = sm_scale * kDitLog2e;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (head_dim == 64 || head_dim == 128) {
        const es_diff_internal::DiffDevCap cap = es_diff_internal::query_dev_cap();
        if (cap.valid && cap.cc_major >= 8) {
            const int32_t vec8_ok =
                (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                   reinterpret_cast<uintptr_t>(v)) & 15u) == 0) ? 1 : 0;
            const int32_t out_aligned16 = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0) ? 1 : 0;
            const dim3 grid(static_cast<unsigned>((q_len + 63) / 64), static_cast<unsigned>(num_q_heads));
            if (head_dim == 64) {
                es_dit_sdpa::gqa_sdpa_mma_bf16_kernel<64><<<grid, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(q),
                    static_cast<const __nv_bfloat16*>(k),
                    static_cast<const __nv_bfloat16*>(v),
                    static_cast<__nv_bfloat16*>(out),
                    q_len, kv_len, num_q_heads, num_kv_heads, causal_prefix_len, sm_scale_log2, vec8_ok, out_aligned16);
            } else {
                es_dit_sdpa::gqa_sdpa_mma_bf16_kernel<128><<<grid, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(q),
                    static_cast<const __nv_bfloat16*>(k),
                    static_cast<const __nv_bfloat16*>(v),
                    static_cast<__nv_bfloat16*>(out),
                    q_len, kv_len, num_q_heads, num_kv_heads, causal_prefix_len, sm_scale_log2, vec8_ok, out_aligned16);
            }
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }

    const dim3 block(256);
    const dim3 grid(static_cast<unsigned>((q_len + 7) / 8), static_cast<unsigned>(num_q_heads));
    if (head_dim <= 128) {
        es_dit_sdpa::gqa_mmdit_sdpa_scalar_bf16_kernel<4, 32, 8><<<grid, block, 0, s>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v),
            static_cast<__nv_bfloat16*>(out),
            q_len, kv_len, num_q_heads, num_kv_heads, head_dim, causal_prefix_len, sm_scale_log2);
    } else {
        es_dit_sdpa::gqa_mmdit_sdpa_scalar_bf16_kernel<8, 16, 4><<<grid, block, 0, s>>>(
            static_cast<const __nv_bfloat16*>(q),
            static_cast<const __nv_bfloat16*>(k),
            static_cast<const __nv_bfloat16*>(v),
            static_cast<__nv_bfloat16*>(out),
            q_len, kv_len, num_q_heads, num_kv_heads, head_dim, causal_prefix_len, sm_scale_log2);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_adaln_modulate_bf16(
    const void* x,
    const void* shift,
    const void* scale,
    void* out,
    int32_t rows,
    int32_t dim,
    float eps,
    es_stream_t stream)
{
    if (!x || !out || rows <= 0 || dim <= 0 || !isfinite(eps) || eps <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out) |
           reinterpret_cast<uintptr_t>(shift) | reinterpret_cast<uintptr_t>(scale)) & 15u) == 0);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (aligned16 && ((dim & 7) == 0)) {
        const int32_t dim8 = dim >> 3;
        const int threads = (dim8 > 256) ? 512 : ((dim8 > 128) ? 256 : ((dim8 > 64) ? 128 : 64));
        adaln_modulate_vec8_bf16_kernel<<<static_cast<unsigned>(rows), threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(shift),
            static_cast<const __nv_bfloat16*>(scale),
            static_cast<__nv_bfloat16*>(out),
            dim, eps);
    } else {
        const int threads = (dim >= 256) ? 256 : ((dim >= 128) ? 128 : 64);
        adaln_modulate_bf16_kernel<<<static_cast<unsigned>(rows), threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(shift),
            static_cast<const __nv_bfloat16*>(scale),
            static_cast<__nv_bfloat16*>(out),
            dim, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_gated_residual_bf16(
    const void* residual,
    const void* x,
    const void* gate,
    void* out,
    int32_t rows,
    int32_t dim,
    es_stream_t stream)
{
    if (!residual || !x || !gate || !out || rows <= 0 || dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(residual) | reinterpret_cast<uintptr_t>(x) |
           reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const unsigned gy = static_cast<unsigned>((rows > 65535) ? 65535 : rows);
    if (aligned16 && ((dim & 7) == 0)) {
        const int32_t dim8 = dim >> 3;
        const int threads = (dim8 > 256) ? 256 : ((dim8 > 128) ? 128 : ((dim8 > 64) ? 64 : 32));
        const unsigned gx = static_cast<unsigned>((dim8 + threads - 1) / threads);
        const dim3 grid(gx, gy);
        gated_residual_vec8_bf16_kernel<<<grid, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            static_cast<__nv_bfloat16*>(out),
            rows, dim8);
    } else {
        const int threads = 256;
        const unsigned gx = static_cast<unsigned>((dim + threads - 1) / threads);
        const dim3 grid(gx, gy);
        gated_residual_bf16_kernel<<<grid, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            static_cast<__nv_bfloat16*>(out),
            rows, dim);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

template <bool INTERLEAVED>
static es_status_t launch_mrope_3d_bf16(
    void* qk,
    const int32_t* pos_3d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    float theta,
    es_stream_t stream)
{
    if (!qk || !pos_3d) return ES_ERR_INVALID_ARG;
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return ES_ERR_INVALID_ARG;
    if (dim0 < 0 || dim1 < 0 || dim2 < 0) return ES_ERR_INVALID_ARG;
    if ((dim0 & 1) || (dim1 & 1) || (dim2 & 1)) return ES_ERR_INVALID_ARG;
    if (static_cast<int64_t>(dim0) + dim1 + dim2 != head_dim) return ES_ERR_INVALID_ARG;
    if (!isfinite(theta) || theta <= 0.0f) return ES_ERR_INVALID_ARG;
    if (num_heads > 65535 || seq_len > 65535) return ES_ERR_INVALID_ARG;

    const float neg2_log2_theta = static_cast<float>(-2.0 * log2(static_cast<double>(theta)));
    const int32_t half_d = head_dim >> 1;
    const int threads = (half_d >= 64) ? 64 : 32;
    const int bx = (half_d + threads - 1) / threads;
    const ::dim3 grid(static_cast<unsigned>(bx), static_cast<unsigned>(num_heads), static_cast<unsigned>(seq_len));
    mrope_3d_bf16_kernel<INTERLEAVED><<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(qk),
        pos_3d,
        seq_len, num_heads, head_dim,
        dim0, dim1, dim2, neg2_log2_theta);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

template <bool INTERLEAVED>
static es_status_t launch_mrope_4d_bf16(
    void* qk,
    const int32_t* pos_4d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    int32_t dim3,
    float theta,
    es_stream_t stream)
{
    if (!qk || !pos_4d) return ES_ERR_INVALID_ARG;
    if (seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return ES_ERR_INVALID_ARG;
    if (dim0 < 0 || dim1 < 0 || dim2 < 0 || dim3 < 0) return ES_ERR_INVALID_ARG;
    if ((dim0 & 1) || (dim1 & 1) || (dim2 & 1) || (dim3 & 1)) return ES_ERR_INVALID_ARG;
    if (static_cast<int64_t>(dim0) + dim1 + dim2 + dim3 != head_dim) return ES_ERR_INVALID_ARG;
    if (!isfinite(theta) || theta <= 0.0f) return ES_ERR_INVALID_ARG;
    if (num_heads > 65535 || seq_len > 65535) return ES_ERR_INVALID_ARG;

    const double neg2_log2_theta = -2.0 * log2(static_cast<double>(theta));
    const float inv_dim0 = (dim0 > 0) ? static_cast<float>(neg2_log2_theta / static_cast<double>(dim0)) : 0.0f;
    const float inv_dim1 = (dim1 > 0) ? static_cast<float>(neg2_log2_theta / static_cast<double>(dim1)) : 0.0f;
    const float inv_dim2 = (dim2 > 0) ? static_cast<float>(neg2_log2_theta / static_cast<double>(dim2)) : 0.0f;
    const float inv_dim3 = (dim3 > 0) ? static_cast<float>(neg2_log2_theta / static_cast<double>(dim3)) : 0.0f;
    const int32_t pos_aligned16 = ((reinterpret_cast<uintptr_t>(pos_4d) & 15u) == 0) ? 1 : 0;

    const int32_t half_d = head_dim >> 1;
    const int threads = (half_d >= 64) ? 64 : 32;
    const int bx = (half_d + threads - 1) / threads;
    const ::dim3 grid(static_cast<unsigned>(bx), static_cast<unsigned>(num_heads), static_cast<unsigned>(seq_len));
    mrope_4d_bf16_kernel<INTERLEAVED><<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(qk),
        pos_4d,
        seq_len, num_heads, head_dim,
        dim0, dim1, dim2, dim3,
        inv_dim0, inv_dim1, inv_dim2, inv_dim3, pos_aligned16);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_mrope_3d_bf16(
    void* qk,
    const int32_t* pos_3d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    float theta,
    es_stream_t stream)
{
    return launch_mrope_3d_bf16<false>(qk, pos_3d, seq_len, num_heads, head_dim, dim0, dim1, dim2, theta, stream);
}

extern "C" es_status_t es_diff_mrope_4d_bf16(
    void* qk,
    const int32_t* pos_4d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    int32_t dim3,
    float theta,
    es_stream_t stream)
{
    return launch_mrope_4d_bf16<false>(qk, pos_4d, seq_len, num_heads, head_dim, dim0, dim1, dim2, dim3, theta, stream);
}

extern "C" es_status_t es_diff_mrope_3d_interleaved_bf16(
    void* qk,
    const int32_t* pos_3d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    float theta,
    es_stream_t stream)
{
    return launch_mrope_3d_bf16<true>(qk, pos_3d, seq_len, num_heads, head_dim, dim0, dim1, dim2, theta, stream);
}

extern "C" es_status_t es_diff_mrope_4d_interleaved_bf16(
    void* qk,
    const int32_t* pos_4d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    int32_t dim3,
    float theta,
    es_stream_t stream)
{
    return launch_mrope_4d_bf16<true>(qk, pos_4d, seq_len, num_heads, head_dim, dim0, dim1, dim2, dim3, theta, stream);
}

extern "C" es_status_t es_diff_causal_mmdit_sdpa_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t causal_prefix_len,
    float sm_scale,
    es_stream_t stream)
{
    if (!q || !k || !v || !out) return ES_ERR_INVALID_ARG;
    if (q_len <= 0 || kv_len <= 0 || kv_len < q_len) return ES_ERR_INVALID_ARG;
    if (num_heads <= 0 || head_dim <= 0 || head_dim > 256) return ES_ERR_INVALID_ARG;
    if (causal_prefix_len < 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(sm_scale) || sm_scale <= 0.0f) return ES_ERR_INVALID_ARG;
    if (num_heads > 65535) return ES_ERR_INVALID_ARG;

    return launch_gqa_sdpa_bf16(
        q, k, v, out, q_len, kv_len, num_heads, num_heads, head_dim,
        causal_prefix_len, sm_scale, stream);
}

extern "C" es_status_t es_diff_gqa_sdpa_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t is_causal,
    float sm_scale,
    es_stream_t stream)
{
    if (!q || !k || !v || !out) return ES_ERR_INVALID_ARG;
    if (q_len <= 0 || kv_len <= 0) return ES_ERR_INVALID_ARG;
    if (is_causal != 0 && kv_len < q_len) return ES_ERR_INVALID_ARG;
    if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (head_dim <= 0 || head_dim > 256 || num_q_heads > 65535) return ES_ERR_INVALID_ARG;
    if (!isfinite(sm_scale) || sm_scale <= 0.0f) return ES_ERR_INVALID_ARG;

    const int32_t causal_prefix_len = (is_causal != 0) ? 0x7FFFFFFF : 0;
    return launch_gqa_sdpa_bf16(
        q, k, v, out, q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
        causal_prefix_len, sm_scale, stream);
}

static es_status_t lora_apply_bf16_impl(
    const void* x,
    void* out,
    const void* a_mat,
    const void* b_mat,
    void* tmp_rank,
    size_t tmp_rank_bytes,
    bool has_tmp_bytes,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    int32_t rank,
    float scale,
    es_stream_t stream)
{
    if (!x || !out || !a_mat || !b_mat || !tmp_rank) return ES_ERR_INVALID_ARG;
    if (rows <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(scale)) return ES_ERR_INVALID_ARG;
    if (rows > 65535) return ES_ERR_INVALID_ARG;

    const size_t rows_sz = static_cast<size_t>(rows);
    const size_t rank_sz = static_cast<size_t>(rank);
    if (rank_sz > SIZE_MAX / rows_sz) return ES_ERR_INVALID_ARG;
    const size_t tmp_elems = rows_sz * rank_sz;
    if (tmp_elems > SIZE_MAX / sizeof(float)) return ES_ERR_INVALID_ARG;
    const size_t need_f32_bytes = tmp_elems * sizeof(float);
    if (has_tmp_bytes && tmp_rank_bytes < need_f32_bytes) return ES_ERR_INVALID_ARG;

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    // Route large-batch LoRA through cublasLt BF16 TensorCore GEMMs (fused alpha=scale, beta=1.0).
    // Uses first 2 * rows * rank bytes of raw void* tmp_rank as BF16 intermediate (checked above).
    if (rows >= 16) {
        if (es_diff_internal::diff_lt_linear_bf16(x, a_mat, nullptr, tmp_rank, rank, rows, in_dim, 1.0f, 0.0f, s) &&
            es_diff_internal::diff_lt_linear_bf16(tmp_rank, b_mat, nullptr, out, out_dim, rows, rank, scale, 1.0f, s)) {
            return ES_OK;
        }
    }

    float* tmp_f32 = static_cast<float*>(tmp_rank);
    const int32_t vec8_a =
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(a_mat)) & 15u) == 0 &&
         ((in_dim & 7) == 0)) ? 1 : 0;
    const int32_t vec8_b =
        ((reinterpret_cast<uintptr_t>(b_mat) & 15u) == 0 && ((rank & 7) == 0)) ? 1 : 0;

    const dim3 g1(static_cast<unsigned>((rank + 7) / 8), static_cast<unsigned>(rows));
    lora_stage1_bf16_kernel<<<g1, 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(a_mat),
        tmp_f32,
        rows, in_dim, rank, vec8_a);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    const int threads2 = 128;
    const dim3 g2(static_cast<unsigned>((out_dim + threads2 - 1) / threads2), static_cast<unsigned>(rows));
    lora_stage2_bf16_kernel<<<g2, threads2, 0, s>>>(
        tmp_f32,
        static_cast<const __nv_bfloat16*>(b_mat),
        static_cast<__nv_bfloat16*>(out),
        rows, out_dim, rank, scale, vec8_b);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_lora_apply_bf16_checked(
    const void* x,
    void* out,
    const void* a_mat,
    const void* b_mat,
    void* tmp_rank,
    size_t tmp_rank_bytes,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    int32_t rank,
    float scale,
    es_stream_t stream)
{
    return lora_apply_bf16_impl(
        x, out, a_mat, b_mat, tmp_rank, tmp_rank_bytes, true,
        rows, in_dim, out_dim, rank, scale, stream);
}

// Legacy ABI wrapper; prefer es_diff_lora_apply_bf16_checked for bounds verification.
extern "C" es_status_t es_diff_lora_apply_bf16(
    const void* x,
    void* out,
    const void* a_mat,
    const void* b_mat,
    float* tmp_rank,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    int32_t rank,
    float scale,
    es_stream_t stream)
{
    return lora_apply_bf16_impl(
        x, out, a_mat, b_mat, static_cast<void*>(tmp_rank), 0, false,
        rows, in_dim, out_dim, rank, scale, stream);
}

extern "C" es_status_t es_diff_gated_res_adaln_bf16(
    const void* residual,
    const void* x,
    const void* gate,
    const void* shift,
    const void* scale,
    void* res_out,
    void* norm_out,
    int32_t rows,
    int32_t dim,
    float eps,
    es_stream_t stream)
{
    if (!residual || !x || !gate || !norm_out || rows <= 0 || dim <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(eps) || eps <= 0.0f) return ES_ERR_INVALID_ARG;
    if (rows > 65535) return ES_ERR_INVALID_ARG;
    if (norm_out == residual || norm_out == x || norm_out == gate ||
        norm_out == shift || norm_out == scale ||
        (res_out != nullptr && (res_out == residual || res_out == x || res_out == gate ||
                                res_out == shift || res_out == scale || res_out == norm_out))) {
        return ES_ERR_INVALID_ARG;
    }

    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(residual) | reinterpret_cast<uintptr_t>(x) |
        reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(shift) |
        reinterpret_cast<uintptr_t>(scale) | reinterpret_cast<uintptr_t>(res_out) |
        reinterpret_cast<uintptr_t>(norm_out);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if ((align_mask & 15u) == 0u && ((dim & 7) == 0)) {
        const int32_t dim8 = dim >> 3;
        const int threads = (dim8 > 256) ? 512 : ((dim8 > 128) ? 256 : ((dim8 > 64) ? 128 : 64));
        gated_res_adaln_vec8_bf16_kernel<<<static_cast<unsigned>(rows), threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            static_cast<const __nv_bfloat16*>(shift),
            static_cast<const __nv_bfloat16*>(scale),
            static_cast<__nv_bfloat16*>(res_out),
            static_cast<__nv_bfloat16*>(norm_out),
            dim, eps);
    } else {
        const int threads = (dim >= 256) ? 256 : ((dim >= 128) ? 128 : 64);
        gated_res_adaln_bf16_kernel<<<static_cast<unsigned>(rows), threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(residual),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            static_cast<const __nv_bfloat16*>(shift),
            static_cast<const __nv_bfloat16*>(scale),
            static_cast<__nv_bfloat16*>(res_out),
            static_cast<__nv_bfloat16*>(norm_out),
            dim, eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
