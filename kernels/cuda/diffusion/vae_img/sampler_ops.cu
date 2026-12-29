// Diffusion sampler, precision-cast, and finite-guard CUDA kernels: classifier-free
// guidance combine (with optional single-CTA cooperative float4 std rescaling),
// flow-matching Euler step, second-order multistep update, Heun, UniPC BH2,
// ancestral Euler, DPM++ 2M SDE, DDIM (with deterministic Philox4x32-10 RNG),
// vectorized BF16<->FP16 cast, and BF16 non-finite counter. Zero mutable device globals.

#include "diffusion/attn_dit/diffusion_common.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void chan_merge_f64(
    double& na, double& ma, double& m2a,
    double nb, double mb, double m2b)
{
    if (nb == 0.0) return;
    if (na == 0.0) {
        na = nb;
        ma = mb;
        m2a = m2b;
        return;
    }
    const double delta = mb - ma;
    const double n_ab = na + nb;
    const double nb_over_nab = nb / n_ab;
    ma = fma(delta, nb_over_nab, ma);
    m2a = m2a + m2b + delta * delta * (na * nb_over_nab);
    na = n_ab;
}

__device__ __forceinline__ double block_m2_f64(
    double n_val, double mean_val, double m2_val,
    double* sh_n, double* sh_m, double* sh_m2)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double nb = __shfl_xor_sync(0xFFFFFFFFu, n_val, offset);
        const double mb = __shfl_xor_sync(0xFFFFFFFFu, mean_val, offset);
        const double m2b = __shfl_xor_sync(0xFFFFFFFFu, m2_val, offset);
        chan_merge_f64(n_val, mean_val, m2_val, nb, mb, m2b);
    }
    if (lane == 0) {
        sh_n[warp] = n_val;
        sh_m[warp] = mean_val;
        sh_m2[warp] = m2_val;
    }
    __syncthreads();
    if (warp == 0) {
        double tn = (lane < num_warps) ? sh_n[lane] : 0.0;
        double tm = (lane < num_warps) ? sh_m[lane] : 0.0;
        double tm2 = (lane < num_warps) ? sh_m2[lane] : 0.0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const double nb = __shfl_xor_sync(0xFFFFFFFFu, tn, offset);
            const double mb = __shfl_xor_sync(0xFFFFFFFFu, tm, offset);
            const double m2b = __shfl_xor_sync(0xFFFFFFFFu, tm2, offset);
            chan_merge_f64(tn, tm, tm2, nb, mb, m2b);
        }
        if (lane == 0) sh_m2[0] = tm2;
    }
    __syncthreads();
    return sh_m2[0];
}

__global__ void cfg_combine_basic_f32_kernel(
    const float* __restrict__ uncond,
    const float* __restrict__ cond,
    float* __restrict__ out,
    int64_t n,
    float guidance_scale)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        const float u = uncond[i];
        const float c = cond[i];
        out[i] = fmaf(guidance_scale, c - u, u);
    }
}

// Single-CTA cooperative CFG combine + std-ratio rescale (zero globals, zero scratch).
// Uses 2-pass float4 vectorized streaming with FP32 shifted moments per thread and
// FP64 Chan merge across the 1024-thread CTA to avoid SM120a FP64 inner-loop throttling.
__global__ void cfg_combine_rescale_f32_kernel(
    const float* __restrict__ uncond,
    const float* __restrict__ cond,
    float* __restrict__ out,
    int64_t n,
    float guidance_scale,
    float rescale_phi,
    int32_t vec4_ok)
{
    __shared__ double sh_n[32];
    __shared__ double sh_m[32];
    __shared__ double sh_m2[32];

    const double inv_n = 1.0 / static_cast<double>(n);

    // Numerically stable FP32 Welford online update per thread + FP64 Chan merge
    // across the 1024-thread CTA (avoids E[x^2]-E[x]^2 cancellation and SM120a FP64 throttling).
    float mc_f = 0.0f, m2c_f = 0.0f;
    float mg_f = 0.0f, m2g_f = 0.0f;
    int64_t t_n = 0;

    auto accum_elem = [&](float u, float c) {
        const float cfg = fmaf(guidance_scale, c - u, u);
        const int64_t n1 = t_n + 1;
        const float inv_n1 = 1.0f / static_cast<float>(n1);
        const float dc = c - mc_f;
        mc_f = fmaf(dc, inv_n1, mc_f);
        m2c_f = fmaf(dc, c - mc_f, m2c_f);
        const float dg = cfg - mg_f;
        mg_f = fmaf(dg, inv_n1, mg_f);
        m2g_f = fmaf(dg, cfg - mg_f, m2g_f);
        t_n = n1;
    };

    const int64_t n4 = vec4_ok ? (n >> 2) : 0;
    const int64_t tail_start = vec4_ok ? (n4 << 2) : 0;

    if (vec4_ok) {
        const float4* u4 = reinterpret_cast<const float4*>(uncond);
        const float4* c4 = reinterpret_cast<const float4*>(cond);
        const int64_t step = static_cast<int64_t>(blockDim.x);
        const int64_t i_unroll_end = n4 - step;
        int64_t i = threadIdx.x;
        for (; i < i_unroll_end; i += step * 2) {
            const float4 ua = u4[i];
            const float4 ca = c4[i];
            const float4 ub = u4[i + step];
            const float4 cb = c4[i + step];
            accum_elem(ua.x, ca.x);
            accum_elem(ua.y, ca.y);
            accum_elem(ua.z, ca.z);
            accum_elem(ua.w, ca.w);
            accum_elem(ub.x, cb.x);
            accum_elem(ub.y, cb.y);
            accum_elem(ub.z, cb.z);
            accum_elem(ub.w, cb.w);
        }
        for (; i < n4; i += step) {
            const float4 ua = u4[i];
            const float4 ca = c4[i];
            accum_elem(ua.x, ca.x);
            accum_elem(ua.y, ca.y);
            accum_elem(ua.z, ca.z);
            accum_elem(ua.w, ca.w);
        }
    }
    for (int64_t i = tail_start + threadIdx.x; i < n; i += blockDim.x) {
        accum_elem(uncond[i], cond[i]);
    }

    const double tn_d = static_cast<double>(t_n);
    const double mc = static_cast<double>(mc_f);
    const double m2c = fmax(static_cast<double>(m2c_f), 0.0);
    const double mg = static_cast<double>(mg_f);
    const double m2g = fmax(static_cast<double>(m2g_f), 0.0);

    const double tot_m2c = block_m2_f64(tn_d, mc, m2c, sh_n, sh_m, sh_m2);
    const double tot_m2g = block_m2_f64(tn_d, mg, m2g, sh_n, sh_m, sh_m2);

    const double std_cond = sqrt(tot_m2c * inv_n);
    const double std_cfg = sqrt(tot_m2g * inv_n);
    const float ratio = (std_cfg > 1e-12) ? static_cast<float>(std_cond / std_cfg) : 1.0f;
    const float factor = fmaf(rescale_phi, ratio - 1.0f, 1.0f);

    if (vec4_ok) {
        const float4* u4 = reinterpret_cast<const float4*>(uncond);
        const float4* c4 = reinterpret_cast<const float4*>(cond);
        float4* o4 = reinterpret_cast<float4*>(out);
        const int64_t step = static_cast<int64_t>(blockDim.x);
        const int64_t i_unroll_end = n4 - step;
        int64_t i = threadIdx.x;
        for (; i < i_unroll_end; i += step * 2) {
            const float4 ua = u4[i];
            const float4 ca = c4[i];
            const float4 ub = u4[i + step];
            const float4 cb = c4[i + step];
            o4[i] = make_float4(
                fmaf(guidance_scale, ca.x - ua.x, ua.x) * factor,
                fmaf(guidance_scale, ca.y - ua.y, ua.y) * factor,
                fmaf(guidance_scale, ca.z - ua.z, ua.z) * factor,
                fmaf(guidance_scale, ca.w - ua.w, ua.w) * factor);
            o4[i + step] = make_float4(
                fmaf(guidance_scale, cb.x - ub.x, ub.x) * factor,
                fmaf(guidance_scale, cb.y - ub.y, ub.y) * factor,
                fmaf(guidance_scale, cb.z - ub.z, ub.z) * factor,
                fmaf(guidance_scale, cb.w - ub.w, ub.w) * factor);
        }
        for (; i < n4; i += step) {
            const float4 ua = u4[i];
            const float4 ca = c4[i];
            o4[i] = make_float4(
                fmaf(guidance_scale, ca.x - ua.x, ua.x) * factor,
                fmaf(guidance_scale, ca.y - ua.y, ua.y) * factor,
                fmaf(guidance_scale, ca.z - ua.z, ua.z) * factor,
                fmaf(guidance_scale, ca.w - ua.w, ua.w) * factor);
        }
    }
    for (int64_t i = tail_start + threadIdx.x; i < n; i += blockDim.x) {
        const float u = uncond[i];
        const float c = cond[i];
        out[i] = fmaf(guidance_scale, c - u, u) * factor;
    }
}

__global__ void flow_euler_step_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ pred,
    float* __restrict__ out,
    int64_t n,
    float dt)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        out[i] = fmaf(dt, pred[i], x[i]);
    }
}

__global__ void dpmpp_2m_step_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ d_cur,
    const float* __restrict__ d_prev,
    float* __restrict__ out,
    int64_t n,
    float c_x,
    float c_cur,
    float c_prev)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        float acc = fmaf(c_cur, d_cur[i], c_x * x[i]);
        if (d_prev) {
            acc = fmaf(c_prev, d_prev[i], acc);
        }
        out[i] = acc;
    }
}

__global__ void check_finite_bf16_kernel(
    const uint16_t* __restrict__ x_bits,
    int64_t n,
    int32_t* __restrict__ d_nonfinite_count)
{
    __shared__ int32_t sh_warps[32];
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int32_t local_cnt = 0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        if ((x_bits[i] & 0x7F80u) == 0x7F80u) {
            local_cnt = es_diff_internal::sat_add_i32(local_cnt, 1);
        }
    }
    const int32_t block_cnt = es_diff_internal::block_sum_sat_i32(local_cnt, sh_warps);
    if (threadIdx.x == 0 && block_cnt > 0) {
        es_diff_internal::sat_atomic_add_i32(d_nonfinite_count, block_cnt);
    }
}

template <int DIR>
__global__ void cast_bf16_f16_kernel(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t n,
    int32_t vec8_ok)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (vec8_ok) {
        const int64_t n8 = n >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < n8; i += stride) {
            const uint4 u = s8[i];
            uint4 o;
            if constexpr (DIR == 0) {
                const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
                const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
                const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
                const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
                const __half2 h0 = __float22half2_rn(__bfloat1622float2(b0));
                const __half2 h1 = __float22half2_rn(__bfloat1622float2(b1));
                const __half2 h2 = __float22half2_rn(__bfloat1622float2(b2));
                const __half2 h3 = __float22half2_rn(__bfloat1622float2(b3));
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                o.z = *reinterpret_cast<const uint32_t*>(&h2);
                o.w = *reinterpret_cast<const uint32_t*>(&h3);
            } else {
                const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
                const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
                const __half2 h2 = *reinterpret_cast<const __half2*>(&u.z);
                const __half2 h3 = *reinterpret_cast<const __half2*>(&u.w);
                const __nv_bfloat162 b0 = __float22bfloat162_rn(__half22float2(h0));
                const __nv_bfloat162 b1 = __float22bfloat162_rn(__half22float2(h1));
                const __nv_bfloat162 b2 = __float22bfloat162_rn(__half22float2(h2));
                const __nv_bfloat162 b3 = __float22bfloat162_rn(__half22float2(h3));
                o.x = *reinterpret_cast<const uint32_t*>(&b0);
                o.y = *reinterpret_cast<const uint32_t*>(&b1);
                o.z = *reinterpret_cast<const uint32_t*>(&b2);
                o.w = *reinterpret_cast<const uint32_t*>(&b3);
            }
            d8[i] = o;
        }
        const int64_t tail_start = n8 << 3;
        for (int64_t i = tail_start + tid; i < n; i += stride) {
            if constexpr (DIR == 0) {
                const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&src[i]);
                const __half h = __float2half_rn(__bfloat162float(b));
                dst[i] = *reinterpret_cast<const uint16_t*>(&h);
            } else {
                const __half h = *reinterpret_cast<const __half*>(&src[i]);
                const __nv_bfloat16 b = __float2bfloat16_rn(__half2float(h));
                dst[i] = *reinterpret_cast<const uint16_t*>(&b);
            }
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            if constexpr (DIR == 0) {
                const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&src[i]);
                const __half h = __float2half_rn(__bfloat162float(b));
                dst[i] = *reinterpret_cast<const uint16_t*>(&h);
            } else {
                const __half h = *reinterpret_cast<const __half*>(&src[i]);
                const __nv_bfloat16 b = __float2bfloat16_rn(__half2float(h));
                dst[i] = *reinterpret_cast<const uint16_t*>(&b);
            }
        }
    }
}

__global__ __launch_bounds__(256) void bf16_to_f16_row_prescale_kernel(
    const uint16_t* __restrict__ src_bf16,
    uint16_t* __restrict__ dst_f16,
    int32_t* __restrict__ d_row_exp,
    int32_t rows,
    int32_t cols)
{
    __shared__ float sh_max[8];
    __shared__ int32_t sh_exp;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int32_t r = static_cast<int32_t>(blockIdx.x); r < rows; r += static_cast<int32_t>(gridDim.x)) {
        const uint16_t* srow = src_bf16 + static_cast<int64_t>(r) * cols;
        uint16_t* drow = dst_f16 + static_cast<int64_t>(r) * cols;
        const bool vec8 =
            ((((reinterpret_cast<uintptr_t>(srow) | reinterpret_cast<uintptr_t>(drow)) & 15u) == 0u) &&
             ((cols & 7) == 0));

        float lmax = 0.0f;
        int has_nf = 0;
        if (vec8) {
            const int n8 = cols >> 3;
            const uint4* s8 = reinterpret_cast<const uint4*>(srow);
            for (int i = tid; i < n8; i += 256) {
                const uint4 u = s8[i];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                if (!isfinite(f0.x) || !isfinite(f0.y) || !isfinite(f1.x) || !isfinite(f1.y) ||
                    !isfinite(f2.x) || !isfinite(f2.y) || !isfinite(f3.x) || !isfinite(f3.y)) {
                    has_nf = 1;
                } else {
                    lmax = fmaxf(lmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                    lmax = fmaxf(lmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    lmax = fmaxf(lmax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                    lmax = fmaxf(lmax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
                }
            }
        } else {
            for (int c = tid; c < cols; c += 256) {
                const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&srow[c]));
                if (!isfinite(v)) {
                    has_nf = 1;
                } else {
                    lmax = fmaxf(lmax, fabsf(v));
                }
            }
        }

        const int row_nf = __syncthreads_or(has_nf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        }
        if (lane == 0) sh_max[warp] = lmax;
        __syncthreads();
        if (tid == 0) {
            float m = sh_max[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) m = fmaxf(m, sh_max[w]);
            int32_t exp_r = 0;
            if (!row_nf && isfinite(m) && m > 8.0f) {
                int e = 0;
                frexpf(m, &e);
                exp_r = e - 3;
                if (exp_r < 0) exp_r = 0;
                if (exp_r > 120) exp_r = 120;
            }
            sh_exp = exp_r;
            d_row_exp[r] = exp_r;
        }
        __syncthreads();

        const int32_t exp_r = sh_exp;
        const float inv_sc = (exp_r > 0) ? ldexpf(1.0f, -exp_r) : 1.0f;
        if (vec8) {
            const int n8 = cols >> 3;
            const uint4* s8 = reinterpret_cast<const uint4*>(srow);
            uint4* d8 = reinterpret_cast<uint4*>(drow);
            for (int i = tid; i < n8; i += 256) {
                const uint4 u = s8[i];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                const __half2 h0 = __floats2half2_rn(f0.x * inv_sc, f0.y * inv_sc);
                const __half2 h1 = __floats2half2_rn(f1.x * inv_sc, f1.y * inv_sc);
                const __half2 h2 = __floats2half2_rn(f2.x * inv_sc, f2.y * inv_sc);
                const __half2 h3 = __floats2half2_rn(f3.x * inv_sc, f3.y * inv_sc);
                uint4 o;
                o.x = *reinterpret_cast<const uint32_t*>(&h0);
                o.y = *reinterpret_cast<const uint32_t*>(&h1);
                o.z = *reinterpret_cast<const uint32_t*>(&h2);
                o.w = *reinterpret_cast<const uint32_t*>(&h3);
                d8[i] = o;
            }
        } else {
            for (int c = tid; c < cols; c += 256) {
                const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&srow[c]));
                const __half h = __float2half_rn(v * inv_sc);
                drow[c] = *reinterpret_cast<const uint16_t*>(&h);
            }
        }
    }
}

__global__ __launch_bounds__(256) void f16_to_bf16_row_unscale_kernel(
    const uint16_t* __restrict__ src_f16,
    uint16_t* __restrict__ dst_bf16,
    const int32_t* __restrict__ d_row_exp,
    int32_t rows,
    int32_t cols)
{
    const int tid = static_cast<int>(threadIdx.x);
    for (int32_t r = static_cast<int32_t>(blockIdx.x); r < rows; r += static_cast<int32_t>(gridDim.x)) {
        const uint16_t* srow = src_f16 + static_cast<int64_t>(r) * cols;
        uint16_t* drow = dst_bf16 + static_cast<int64_t>(r) * cols;
        const int32_t exp_r = d_row_exp[r];
        const float sc = (exp_r > 0 && exp_r <= 120) ? ldexpf(1.0f, exp_r) : 1.0f;
        const bool vec8 =
            ((((reinterpret_cast<uintptr_t>(srow) | reinterpret_cast<uintptr_t>(drow)) & 15u) == 0u) &&
             ((cols & 7) == 0));
        if (vec8) {
            const int n8 = cols >> 3;
            const uint4* s8 = reinterpret_cast<const uint4*>(srow);
            uint4* d8 = reinterpret_cast<uint4*>(drow);
            for (int i = tid; i < n8; i += 256) {
                const uint4 u = s8[i];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
                uint4 o;
                o.x = *reinterpret_cast<const uint32_t*>(&b0);
                o.y = *reinterpret_cast<const uint32_t*>(&b1);
                o.z = *reinterpret_cast<const uint32_t*>(&b2);
                o.w = *reinterpret_cast<const uint32_t*>(&b3);
                d8[i] = o;
            }
        } else {
            for (int c = tid; c < cols; c += 256) {
                const float v = __half2float(*reinterpret_cast<const __half*>(&srow[c]));
                const __nv_bfloat16 b = __float2bfloat16_rn(v * sc);
                drow[c] = *reinterpret_cast<const uint16_t*>(&b);
            }
        }
    }
}

// Deterministic counter-based Philox4x32-10 PRNG + Box-Muller transform.
// Matches Random123 standard constants; zero host RNG state or synchronization.
constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;
constexpr float kTwoPiF = 6.2831853071795864769f;

__device__ __forceinline__ float2 philox4x32_10_normal2(
    uint64_t seed,
    uint32_t step_idx,
    uint64_t pair_idx)
{
    uint32_t c0 = static_cast<uint32_t>(pair_idx & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(pair_idx >> 32);
    uint32_t c2 = step_idx;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = __umulhi(kPhiloxM0, c0);
        const uint32_t lo0 = kPhiloxM0 * c0;
        const uint32_t hi1 = __umulhi(kPhiloxM1, c2);
        const uint32_t lo1 = kPhiloxM1 * c2;
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }

    // 23-bit mantissa mapping guarantees u1 in [2^-24, 1 - 2^-24] exactly in FP32.
    const float u1 = (static_cast<float>(c0 >> 9) + 0.5f) * (1.0f / 8388608.0f);
    const float u2 = static_cast<float>(c1 >> 8) * (1.0f / 16777216.0f);
    const float r = sqrtf(-2.0f * logf(u1));
    float s = 0.0f;
    float c = 0.0f;
    sincosf(kTwoPiF * u2, &s, &c);
    return make_float2(r * c, r * s);
}

__global__ void heun_step_f32_kernel(
    const float* x,
    const float* d1,
    const float* d2,
    float* out,
    int64_t n,
    float half_dt)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        out[i] = fmaf(half_dt, d1[i] + d2[i], x[i]);
    }
}

__global__ void linear_philox_step_f32_kernel(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float c_x,
    float c_cur,
    float c_prev,
    float noise_std,
    uint64_t seed,
    uint32_t step_idx)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (noise_std == 0.0f) {
        for (int64_t i = tid; i < n; i += stride) {
            float acc = fmaf(c_cur, d_cur[i], c_x * x[i]);
            if (d_prev) {
                acc = fmaf(c_prev, d_prev[i], acc);
            }
            out[i] = acc;
        }
        return;
    }

    const int64_t n_pairs = (n + 1) >> 1;
    for (int64_t p = tid; p < n_pairs; p += stride) {
        const float2 z = philox4x32_10_normal2(seed, step_idx, static_cast<uint64_t>(p));
        const int64_t i0 = p << 1;
        float acc0 = fmaf(c_cur, d_cur[i0], c_x * x[i0]);
        if (d_prev) {
            acc0 = fmaf(c_prev, d_prev[i0], acc0);
        }
        out[i0] = fmaf(noise_std, z.x, acc0);

        const int64_t i1 = i0 + 1;
        if (i1 < n) {
            float acc1 = fmaf(c_cur, d_cur[i1], c_x * x[i1]);
            if (d_prev) {
                acc1 = fmaf(c_prev, d_prev[i1], acc1);
            }
            out[i1] = fmaf(noise_std, z.y, acc1);
        }
    }
}

double unipc_phi2_f64(double hh) {
    // phi_2(hh) = (exp(hh) - 1) / hh - 1; Taylor avoids 0/0 cancellation near 0.
    if (fabs(hh) < 1e-5) {
        return hh * (0.5 + hh * ((1.0 / 6.0) + hh * ((1.0 / 24.0) + hh * (1.0 / 120.0))));
    }
    return expm1(hh) / hh - 1.0;
}

int32_t sampler_grid_for_elems(int64_t n, int32_t block) {
    int64_t g = (n + block - 1) / block;
    if (g < 1) g = 1;
    if (g > 65535) g = 65535;
    return static_cast<int32_t>(g);
}

}  // namespace

extern "C" es_status_t es_diff_cfg_combine_f32(
    const float* uncond,
    const float* cond,
    float* out,
    int64_t n,
    float guidance_scale,
    float rescale_phi,
    es_stream_t stream)
{
    if (!uncond || !cond || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(guidance_scale) || !isfinite(rescale_phi)) return ES_ERR_INVALID_ARG;
    if (rescale_phi < 0.0f || rescale_phi > 1.0f) return ES_ERR_INVALID_ARG;

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (rescale_phi == 0.0f) {
        const int threads = 256;
        const int blocks = sampler_grid_for_elems(n, threads);
        cfg_combine_basic_f32_kernel<<<blocks, threads, 0, s>>>(
            uncond, cond, out, n, guidance_scale);
    } else {
        const int32_t vec4_ok =
            (((reinterpret_cast<uintptr_t>(uncond) | reinterpret_cast<uintptr_t>(cond) |
               reinterpret_cast<uintptr_t>(out)) & 15u) == 0) ? 1 : 0;
        cfg_combine_rescale_f32_kernel<<<1, 1024, 0, s>>>(
            uncond, cond, out, n, guidance_scale, rescale_phi, vec4_ok);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_flow_euler_step_f32(
    const float* x,
    const float* pred,
    float* out,
    int64_t n,
    float dt,
    es_stream_t stream)
{
    if (!x || !pred || !out || n <= 0 || !isfinite(dt)) return ES_ERR_INVALID_ARG;
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(n, threads);
    flow_euler_step_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, pred, out, n, dt);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_dpmpp_2m_step_f32(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float c_x,
    float c_cur,
    float c_prev,
    es_stream_t stream)
{
    if (!x || !d_cur || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(c_x) || !isfinite(c_cur) || !isfinite(c_prev)) return ES_ERR_INVALID_ARG;
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(n, threads);
    dpmpp_2m_step_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, d_cur, d_prev, out, n, c_x, c_cur, c_prev);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

// Clears *d_nonfinite_count per C ABI contract (existing callers rely on zeroing).
// For multi-tensor zero-memset accumulation, callers should use es_diff_check_finite_bf16_accum.
extern "C" es_status_t es_diff_check_finite_bf16(
    const void* x,
    int64_t n,
    int32_t* d_nonfinite_count,
    es_stream_t stream)
{
    if (!x || !d_nonfinite_count || n <= 0) return ES_ERR_INVALID_ARG;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(d_nonfinite_count, 0, sizeof(int32_t), s) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(n, threads);
    check_finite_bf16_kernel<<<blocks, threads, 0, s>>>(
        static_cast<const uint16_t*>(x), n, d_nonfinite_count);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_cast_bf16_f16(
    const void* src,
    void* dst,
    int64_t n,
    int32_t dir,
    es_stream_t stream)
{
    if (!src || !dst || n <= 0 || (dir != 0 && dir != 1)) return ES_ERR_INVALID_ARG;
    const int32_t vec8_ok =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0) ? 1 : 0;
    const int64_t work = vec8_ok ? ((n + 7) >> 3) : n;
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(work, threads);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (dir == 0) {
        cast_bf16_f16_kernel<0><<<blocks, threads, 0, s>>>(
            static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), n, vec8_ok);
    } else {
        cast_bf16_f16_kernel<1><<<blocks, threads, 0, s>>>(
            static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), n, vec8_ok);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_bf16_to_f16_row_prescale(
    const void* src_bf16,
    void* dst_f16,
    int32_t* d_row_exp,
    int32_t rows,
    int32_t cols,
    es_stream_t stream)
{
    if (!src_bf16 || !dst_f16 || !d_row_exp || rows <= 0 || cols <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int blocks = (rows > 65535) ? 65535 : rows;
    bf16_to_f16_row_prescale_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(src_bf16),
        static_cast<uint16_t*>(dst_f16),
        d_row_exp,
        rows,
        cols);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_f16_to_bf16_row_unscale(
    const void* src_f16,
    void* dst_bf16,
    const int32_t* d_row_exp,
    int32_t rows,
    int32_t cols,
    es_stream_t stream)
{
    if (!src_f16 || !dst_bf16 || !d_row_exp || rows <= 0 || cols <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int blocks = (rows > 65535) ? 65535 : rows;
    f16_to_bf16_row_unscale_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(src_f16),
        static_cast<uint16_t*>(dst_bf16),
        d_row_exp,
        rows,
        cols);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_heun_step_f32(
    const float* x,
    const float* d1,
    const float* d2,
    float* out,
    int64_t n,
    float dt,
    es_stream_t stream)
{
    if (!x || !d1 || !d2 || !out || n <= 0 || !isfinite(dt)) return ES_ERR_INVALID_ARG;
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(n, threads);
    heun_step_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, d1, d2, out, n, dt * 0.5f);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_unipc_bh2_step_f32(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float alpha_prev,
    float sigma_prev,
    float alpha_cur,
    float sigma_cur,
    float h_prev,
    int32_t is_corrector,
    es_stream_t stream)
{
    if (!x || !d_cur || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(alpha_prev) || !isfinite(sigma_prev) ||
        !isfinite(alpha_cur) || !isfinite(sigma_cur) ||
        !isfinite(h_prev)) {
        return ES_ERR_INVALID_ARG;
    }
    if (alpha_prev <= 0.0f || sigma_prev <= 0.0f ||
        alpha_cur <= 0.0f || sigma_cur <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (is_corrector != 0 && !d_prev) return ES_ERR_INVALID_ARG;

    const double ap = static_cast<double>(alpha_prev);
    const double sp = static_cast<double>(sigma_prev);
    const double ac = static_cast<double>(alpha_cur);
    const double sc = static_cast<double>(sigma_cur);

    const double lambda_prev = log(ap / sp);
    const double lambda_cur = log(ac / sc);
    const double h = lambda_cur - lambda_prev;
    if (!isfinite(h) || h == 0.0) return ES_ERR_INVALID_ARG;

    // Data-prediction UniPC BH2 in half log-SNR space (arXiv:2302.04867):
    //   hh = -h, phi_1 = expm1(hh), B_h = expm1(hh), phi_2 = phi_1/hh - 1.
    //   For order 2, B_h cancels in b = phi_2 / B_h:
    //     predictor: x_t = (sc/sp)*x_s - ac*phi_1*m_s - ac*(phi_2/r1)*(m_s - m_prev)
    //     corrector: x_t = (sc/sp)*x_s - ac*phi_1*m_s - ac*phi_2*(m_t - m_s)
    const double hh = -h;
    const double phi_1 = expm1(hh);
    const double phi_2 = unipc_phi2_f64(hh);
    const double b_h = phi_1;
    const double c_x = sc / sp;
    double c_cur = 0.0;
    double c_prev = 0.0;

    if (is_corrector != 0) {
        const double rho_c = (b_h != 0.0) ? (phi_2 / b_h) : 0.5;
        const double corr_k = b_h * rho_c;
        c_cur = -ac * corr_k;
        c_prev = -ac * (phi_1 - corr_k);
    } else if (d_prev != nullptr) {
        const double hp = static_cast<double>(h_prev);
        if (hp == 0.0 || ((hp > 0.0) != (h > 0.0))) return ES_ERR_INVALID_ARG;
        const double r1 = hp / h;
        const double rho_p = (b_h != 0.0) ? (phi_2 / (b_h * r1)) : (0.5 / r1);
        const double pred_k = b_h * rho_p;
        c_cur = -ac * (phi_1 + pred_k);
        c_prev = ac * pred_k;
    } else {
        c_cur = -ac * phi_1;
        c_prev = 0.0;
    }

    if (!isfinite(c_x) || !isfinite(c_cur) || !isfinite(c_prev)) return ES_ERR_INVALID_ARG;

    const int threads = 256;
    const int blocks = sampler_grid_for_elems(n, threads);
    dpmpp_2m_step_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, d_cur, d_prev, out, n,
        static_cast<float>(c_x),
        static_cast<float>(c_cur),
        static_cast<float>(c_prev));
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_euler_a_step_f32(
    const float* x,
    const float* d,
    float* out,
    int64_t n,
    float sigma_from,
    float sigma_to,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream)
{
    if (!x || !d || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(sigma_from) || !isfinite(sigma_to) || !isfinite(eta)) return ES_ERR_INVALID_ARG;
    if (sigma_from <= 0.0f || sigma_to < 0.0f || sigma_to > sigma_from || eta < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }

    const double sf = static_cast<double>(sigma_from);
    const double st = static_cast<double>(sigma_to);
    const double e = static_cast<double>(eta);

    double sigma_up = 0.0;
    double sigma_down = st;
    if (st > 0.0 && e > 0.0) {
        const double sf2 = sf * sf;
        const double st2 = st * st;
        const double raw_up = e * sqrt(fmax(st2 * (sf2 - st2) / sf2, 0.0));
        sigma_up = (raw_up < st) ? raw_up : st;
        sigma_down = sqrt(fmax(st2 - sigma_up * sigma_up, 0.0));
    }
    const double dt = sigma_down - sf;

    const int64_t work = (sigma_up > 0.0) ? ((n + 1) >> 1) : n;
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(work, threads);
    linear_philox_step_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, d, nullptr, out, n,
        1.0f,
        static_cast<float>(dt),
        0.0f,
        static_cast<float>(sigma_up),
        seed,
        step_idx);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_dpmpp_2m_sde_step_f32(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float sigma_prev,
    float sigma_cur,
    float h_prev,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream)
{
    if (!x || !d_cur || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(sigma_prev) || !isfinite(sigma_cur) ||
        !isfinite(h_prev) || !isfinite(eta)) {
        return ES_ERR_INVALID_ARG;
    }
    if (sigma_prev <= 0.0f || sigma_cur < 0.0f || sigma_cur > sigma_prev || eta < 0.0f) return ES_ERR_INVALID_ARG;

    double c_x = 0.0;
    double c_cur = 1.0;
    double c_prev = 0.0;
    double noise_std = 0.0;

    if (sigma_cur > 0.0f) {
        const double sp = static_cast<double>(sigma_prev);
        const double sc = static_cast<double>(sigma_cur);
        const double e = static_cast<double>(eta);
        const double h = -log(sc / sp);
        if (!isfinite(h) || h == 0.0) return ES_ERR_INVALID_ARG;

        const double exp_eta_h = (e > 0.0) ? exp(-e * h) : 1.0;
        const double w_sde = -expm1(-(1.0 + e) * h);
        c_x = (sc / sp) * exp_eta_h;

        if (d_prev != nullptr) {
            const double hp = static_cast<double>(h_prev);
            if (hp == 0.0) return ES_ERR_INVALID_ARG;
            const double r = hp / h;
            const double k = 0.5 / r;
            c_cur = w_sde * (1.0 + k);
            c_prev = -w_sde * k;
        } else {
            c_cur = w_sde;
            c_prev = 0.0;
        }

        if (e > 0.0) {
            const double var_term = -expm1(-2.0 * e * h);
            if (var_term < -1e-7) return ES_ERR_INVALID_ARG;
            noise_std = sc * sqrt(fmax(var_term, 0.0));
        }
    }

    if (!isfinite(c_x) || !isfinite(c_cur) || !isfinite(c_prev) || !isfinite(noise_std)) {
        return ES_ERR_INVALID_ARG;
    }

    const int64_t work = (noise_std > 0.0) ? ((n + 1) >> 1) : n;
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(work, threads);
    linear_philox_step_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, d_cur, d_prev, out, n,
        static_cast<float>(c_x),
        static_cast<float>(c_cur),
        static_cast<float>(c_prev),
        static_cast<float>(noise_std),
        seed,
        step_idx);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_ddim_step_f32(
    const float* x,
    const float* eps_pred,
    float* out,
    int64_t n,
    float alpha_bar_t,
    float alpha_bar_prev,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream)
{
    if (!x || !eps_pred || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(alpha_bar_t) || !isfinite(alpha_bar_prev) || !isfinite(eta)) {
        return ES_ERR_INVALID_ARG;
    }
    if (alpha_bar_t <= 0.0f || alpha_bar_t > 1.0f ||
        alpha_bar_prev <= 0.0f || alpha_bar_prev > 1.0f ||
        alpha_bar_prev < alpha_bar_t || eta < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }

    const double abt = static_cast<double>(alpha_bar_t);
    const double abp = static_cast<double>(alpha_bar_prev);
    const double e = static_cast<double>(eta);

    double sigma_t = 0.0;
    if (e > 0.0 && abt < 1.0 && abp < 1.0) {
        const double ratio = (1.0 - abp) / (1.0 - abt);
        const double step_var = 1.0 - (abt / abp);
        sigma_t = e * sqrt(fmax(ratio * step_var, 0.0));
    }

    const double dir_var = (1.0 - abp) - sigma_t * sigma_t;
    if (dir_var < -1e-6) return ES_ERR_INVALID_ARG;

    const double c_x = sqrt(abp / abt);
    const double dir_xt = sqrt(fmax(dir_var, 0.0));
    const double c_eps = dir_xt - c_x * sqrt(fmax(1.0 - abt, 0.0));

    if (!isfinite(c_x) || !isfinite(c_eps) || !isfinite(sigma_t)) return ES_ERR_INVALID_ARG;

    const int64_t work = (sigma_t > 0.0) ? ((n + 1) >> 1) : n;
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(work, threads);
    linear_philox_step_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, eps_pred, nullptr, out, n,
        static_cast<float>(c_x),
        static_cast<float>(c_eps),
        0.0f,
        static_cast<float>(sigma_t),
        seed,
        step_idx);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

__global__ void velocity_to_x0_f32_kernel(
    const float* x, const float* v, float* out, int64_t n, float sigma)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        out[i] = fmaf(-sigma, v[i], x[i]);
    }
}

extern "C" es_status_t es_diff_velocity_to_x0_f32(
    const float* x, const float* v, float* out, int64_t n, float sigma, es_stream_t stream)
{
    if (!x || !v || !out || n <= 0 || !isfinite(sigma)) return ES_ERR_INVALID_ARG;
    const int threads = 256;
    const int blocks = sampler_grid_for_elems(n, threads);
    velocity_to_x0_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x, v, out, n, sigma);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
