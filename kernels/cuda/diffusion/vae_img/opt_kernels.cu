// Device-resident diffusion optimization kernels (all archs sm_87/sm_89/sm_120a):
//   - es_diff_scatter_kv_pair_bf16: 4-way vectorized BF16 KV image-token scatter
//   - es_diff_pack_control_129_bf16: tiled [64,H,W] -> [H*W,129] Fun-ControlNet packer
//   - es_diff_taylorseer_record_f32 / es_diff_taylorseer_forecast_f32: double-float df_t TaylorSeer ring + FP32 Horner forecast
//   - es_diff_pag_combine_f32 / es_diff_cfg_zero_star_f32: zero-bounce GPU guidance
// Zero mutable device globals; explicit stream handle; STACK:0 LOCAL:0.

#include "diffusion/attn_dit/diffusion_common.cuh"
#include "es_kernels/diffusion_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

using es_diff_internal::grid_for_elems;

constexpr int32_t kFunCtrlLatCh = 64;
constexpr int32_t kFunCtrlOutCh = 129;
constexpr int32_t kTaylorMaxOrder = 4;
constexpr double kCfgZeroStarEps = 1e-8;

// Pure FP32-pipe double-float (Dekker/Knuth EFT) arithmetic for TaylorSeer record.
struct df_t {
    float hi;
    float lo;
};

__device__ __forceinline__ df_t df_make(float hi, float lo) {
    return df_t{hi, lo};
}

__device__ __forceinline__ bool df_isfinite(df_t a) {
    return isfinite(a.hi) && isfinite(a.lo);
}

__device__ __forceinline__ df_t df_quick_two_sum(float a, float b) {
    const float s = __fadd_rn(a, b);
    const float e = __fsub_rn(b, __fsub_rn(s, a));
    return df_t{s, e};
}

__device__ __forceinline__ df_t df_two_sum(float a, float b) {
    const float s = __fadd_rn(a, b);
    const float v = __fsub_rn(s, a);
    const float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
    return df_t{s, e};
}

__device__ __forceinline__ df_t df_two_prod(float a, float b) {
    const float p = __fmul_rn(a, b);
    const float e = __fmaf_rn(a, b, -p);
    return df_t{p, e};
}

__device__ __forceinline__ df_t df_add(df_t a, df_t b) {
    const df_t s = df_two_sum(a.hi, b.hi);
    const df_t t = df_two_sum(a.lo, b.lo);
    const df_t c = df_quick_two_sum(s.hi, __fadd_rn(s.lo, t.hi));
    return df_quick_two_sum(c.hi, __fadd_rn(c.lo, t.lo));
}

__device__ __forceinline__ df_t df_sub(df_t a, df_t b) {
    return df_add(a, df_t{-b.hi, -b.lo});
}

__device__ __forceinline__ df_t df_mul(df_t a, df_t b) {
    const df_t p = df_two_prod(a.hi, b.hi);
    const float lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    return df_quick_two_sum(p.hi, lo);
}

__device__ __forceinline__ df_t df_mul_f32(df_t a, float b) {
    const df_t p = df_two_prod(a.hi, b);
    const float lo = __fmaf_rn(a.lo, b, p.lo);
    return df_quick_two_sum(p.hi, lo);
}

__device__ __forceinline__ df_t df_fma(df_t a, df_t b, df_t c) {
    return df_add(df_mul(a, b), c);
}

inline df_t split_f64_to_df(double x) {
    const float hi = static_cast<float>(x);
    const float lo = static_cast<float>(x - static_cast<double>(hi));
    return df_t{hi, lo};
}

__device__ __forceinline__ df_t taylor_inv_fact(int m) {
    if (m <= 1) {
        return df_make(1.0f, 0.0f);
    } else if (m == 2) {
        return df_make(0.5f, 0.0f);
    } else if (m == 3) {
        return df_make(0.1666666716337204f, -4.9670537517912475e-9f);
    }
    return df_make(0.0416666679084301f, -1.2417634379478119e-9f);
}

__device__ __forceinline__ float taylor_fact(int m) {
    if (m <= 1) {
        return 1.0f;
    } else if (m == 2) {
        return 2.0f;
    } else if (m == 3) {
        return 6.0f;
    }
    return 24.0f;
}

inline bool range_overflow(const void* ptr, size_t bytes) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    return addr > UINTPTR_MAX - bytes;
}

inline bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa < pb + b_bytes) && (pb < pa + a_bytes);
}

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// ============================================================================
// 1. es_diff_scatter_kv_pair_bf16
// ============================================================================

__global__ __launch_bounds__(256) void scatter_kv_pair_vec8_bf16_kernel(
    uint4* __restrict__ k_dst_cond,
    uint4* __restrict__ v_dst_cond,
    uint4* __restrict__ k_dst_unc,
    uint4* __restrict__ v_dst_unc,
    const uint4* __restrict__ k_src_cond,
    const uint4* __restrict__ v_src_cond,
    const uint4* __restrict__ k_src_unc,
    const uint4* __restrict__ v_src_unc,
    int64_t vec_n,
    int64_t tail_off,
    int64_t img_elems)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vec_n; i += stride) {
        const uint4 kc = k_src_cond[i];
        const uint4 vc = v_src_cond[i];
        const uint4 ku = k_src_unc[i];
        const uint4 vu = v_src_unc[i];
        k_dst_cond[i] = kc;
        v_dst_cond[i] = vc;
        k_dst_unc[i] = ku;
        v_dst_unc[i] = vu;
    }
    const int64_t t_idx = tail_off + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t_idx < img_elems) {
        reinterpret_cast<uint16_t*>(k_dst_cond)[t_idx] =
            reinterpret_cast<const uint16_t*>(k_src_cond)[t_idx];
        reinterpret_cast<uint16_t*>(v_dst_cond)[t_idx] =
            reinterpret_cast<const uint16_t*>(v_src_cond)[t_idx];
        reinterpret_cast<uint16_t*>(k_dst_unc)[t_idx] =
            reinterpret_cast<const uint16_t*>(k_src_unc)[t_idx];
        reinterpret_cast<uint16_t*>(v_dst_unc)[t_idx] =
            reinterpret_cast<const uint16_t*>(v_src_unc)[t_idx];
    }
}

__global__ __launch_bounds__(256) void scatter_kv_pair_scalar_bf16_kernel(
    uint16_t* __restrict__ k_dst_cond,
    uint16_t* __restrict__ v_dst_cond,
    uint16_t* __restrict__ k_dst_unc,
    uint16_t* __restrict__ v_dst_unc,
    const uint16_t* __restrict__ k_src_cond,
    const uint16_t* __restrict__ v_src_cond,
    const uint16_t* __restrict__ k_src_unc,
    const uint16_t* __restrict__ v_src_unc,
    int64_t img_elems)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < img_elems; i += stride) {
        const uint16_t kc = k_src_cond[i];
        const uint16_t vc = v_src_cond[i];
        const uint16_t ku = k_src_unc[i];
        const uint16_t vu = v_src_unc[i];
        k_dst_cond[i] = kc;
        v_dst_cond[i] = vc;
        k_dst_unc[i] = ku;
        v_dst_unc[i] = vu;
    }
}

// ============================================================================
// 2. es_diff_pack_control_129_bf16
// ============================================================================

// Shared-memory tiled transpose from NCHW [64, hw] -> token-major [hw, 129].
// Tile: 32 tokens per block, stride 33 in shared memory to avoid bank conflicts.
__global__ __launch_bounds__(256) void pack_control_129_bf16_kernel(
    const __nv_bfloat16* __restrict__ ctrl,
    const float* __restrict__ raw_mask,
    const __nv_bfloat16* __restrict__ init_lat,
    __nv_bfloat16* __restrict__ out,
    int32_t hw)
{
    __shared__ uint16_t sh_ctrl[kFunCtrlLatCh][33];
    __shared__ uint16_t sh_init[kFunCtrlLatCh][33];
    __shared__ float sh_keep[32];
    __shared__ uint8_t sh_bad[32];

    const int32_t t0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t tx = threadIdx.x;  // 0..31
    const int32_t ty = threadIdx.y;  // 0..7
    const int32_t t_load = t0 + tx;
    const bool t_load_valid = (t_load < hw);

    const bool has_mask = (raw_mask != nullptr);
    const bool has_init = (init_lat != nullptr);

    if (ty == 0) {
        if (t_load_valid && has_mask) {
            const float m = raw_mask[t_load];
            const bool bad = (!isfinite(m) || m < 0.0f || m > 1.0f);
            sh_bad[tx] = bad ? 1u : 0u;
            sh_keep[tx] = bad ? __int_as_float(0x7FC00000) : (1.0f - m);
        } else {
            sh_bad[tx] = 0u;
            // Pure ControlNet (no mask, no init_lat) must emit keep=0.0 so Fun-ControlNet
            // regenerates from control_latents instead of preserving an all-zero latent.
            sh_keep[tx] = has_init ? 1.0f : 0.0f;
        }
    }

    const int64_t hw64 = static_cast<int64_t>(hw);
    for (int32_t c = ty; c < kFunCtrlLatCh; c += 8) {
        uint16_t cv = 0u;
        uint16_t iv = 0u;
        if (t_load_valid) {
            const int64_t idx = static_cast<int64_t>(c) * hw64 + t_load;
            cv = *reinterpret_cast<const uint16_t*>(&ctrl[idx]);
            if (init_lat != nullptr) {
                iv = *reinterpret_cast<const uint16_t*>(&init_lat[idx]);
            }
        }
        sh_ctrl[c][tx] = cv;
        sh_init[c][tx] = iv;
    }
    __syncthreads();

    const __nv_bfloat16 bf_qnan = __ushort_as_bfloat16(0x7FC0u);
    const __nv_bfloat16 bf_zero = __ushort_as_bfloat16(0u);

    for (int32_t tl = ty; tl < 32; tl += 8) {
        const int32_t tg = t0 + tl;
        if (tg >= hw) break;
        __nv_bfloat16* row = out + static_cast<int64_t>(tg) * kFunCtrlOutCh;
        const bool bad = (sh_bad[tl] != 0u);
        const float keep = sh_keep[tl];

        if (bad) {
            row[tx] = bf_qnan;
            row[tx + 32] = bf_qnan;
            if (tx == 0) row[64] = bf_qnan;
            row[65 + tx] = bf_qnan;
            row[97 + tx] = bf_qnan;
        } else {
            row[tx] = __ushort_as_bfloat16(sh_ctrl[tx][tl]);
            row[tx + 32] = __ushort_as_bfloat16(sh_ctrl[tx + 32][tl]);
            if (tx == 0) {
                row[64] = __float2bfloat16_rn(keep);
            }
            if (!has_init) {
                row[65 + tx] = bf_zero;
                row[97 + tx] = bf_zero;
            } else if (!has_mask) {
                row[65 + tx] = __ushort_as_bfloat16(sh_init[tx][tl]);
                row[97 + tx] = __ushort_as_bfloat16(sh_init[tx + 32][tl]);
            } else {
                const float iv0 = __bfloat162float(__ushort_as_bfloat16(sh_init[tx][tl]));
                const float iv1 = __bfloat162float(__ushort_as_bfloat16(sh_init[tx + 32][tl]));
                row[65 + tx] = __float2bfloat16_rn(iv0 * keep);
                row[97 + tx] = __float2bfloat16_rn(iv1 * keep);
            }
        }
    }
}

// ============================================================================
// 3. es_diff_taylorseer_record_f32 & es_diff_taylorseer_forecast_f32
// ============================================================================

// Unrolled register-only double-float (df_t) TaylorSeer update matching FeatureForecastCache.
// All 1/(j*h) and 1/m! reciprocals are precomputed on host / compile-time as df_t pairs to run
// purely on the FP32 pipe (zero FP64 ALU ops on sm_87/sm_89/sm_120a) with ~48-bit accuracy.
template <int ORDER>
__device__ __forceinline__ void taylor_record_elem(
    const float* __restrict__ curr,
    float* __restrict__ ring,
    int64_t i,
    int64_t n,
    df_t h,
    df_t inv_jh1,
    df_t inv_jh2,
    df_t inv_jh3,
    df_t inv_jh4)
{
    const float qnan_f = __int_as_float(0x7FC00000);
    const float y0_f = curr[i];
    if (!isfinite(y0_f)) {
        #pragma unroll
        for (int k = 0; k <= ORDER; ++k) {
            ring[static_cast<int64_t>(k) * n + i] = qnan_f;
        }
        return;
    }
    if constexpr (ORDER == 0) {
        ring[i] = y0_f;
        return;
    }

    float d_old[ORDER + 1];
    bool bad = false;
    #pragma unroll
    for (int k = 0; k <= ORDER; ++k) {
        const float v = ring[static_cast<int64_t>(k) * n + i];
        if (!isfinite(v)) bad = true;
        d_old[k] = v;
    }
    if (bad) {
        #pragma unroll
        for (int k = 0; k <= ORDER; ++k) {
            ring[static_cast<int64_t>(k) * n + i] = qnan_f;
        }
        return;
    }

    // Reconstruct y_j = P_old(-(j-1)*h) via Horner in df_t, scaling by compile-time 1/m!.
    df_t tbl[ORDER + 1];
    tbl[0] = df_make(y0_f, 0.0f);
    tbl[1] = df_make(d_old[0], 0.0f);
    #pragma unroll
    for (int j = 2; j <= ORDER; ++j) {
        const df_t u = df_mul_f32(h, -static_cast<float>(j - 1));
        df_t acc = df_mul_f32(taylor_inv_fact(ORDER), d_old[ORDER]);
        #pragma unroll
        for (int m = ORDER - 1; m >= 0; --m) {
            acc = df_fma(acc, u, df_mul_f32(taylor_inv_fact(m), d_old[m]));
        }
        tbl[j] = acc;
        if (!df_isfinite(acc)) bad = true;
    }

    // Newton backward divided differences on nodes 0, -h, -2h, ..., -ORDER*h.
    df_t newton_a[ORDER + 1];
    newton_a[0] = tbl[0];
    #pragma unroll
    for (int j = 1; j <= ORDER; ++j) {
        const df_t inv_denom = (j == 1) ? inv_jh1 :
                               (j == 2) ? inv_jh2 :
                               (j == 3) ? inv_jh3 : inv_jh4;
        #pragma unroll
        for (int k = 0; k <= ORDER; ++k) {
            if (k < ORDER + 1 - j) {
                const df_t val = df_mul(df_sub(tbl[k], tbl[k + 1]), inv_denom);
                tbl[k] = val;
                if (!df_isfinite(val)) bad = true;
            }
        }
        newton_a[j] = tbl[0];
    }

    // Convert Newton basis at (0, -h, ..., -ORDER*h) to local power basis around t_0.
    // shifts[k] = 0 - (-k*h) = k*h.
    df_t power_c[ORDER + 1];
    #pragma unroll
    for (int m = 0; m <= ORDER; ++m) {
        power_c[m] = df_make(0.0f, 0.0f);
    }
    power_c[0] = newton_a[ORDER];
    #pragma unroll
    for (int k = ORDER - 1; k >= 0; --k) {
        const df_t dk = df_mul_f32(h, static_cast<float>(k));
        #pragma unroll
        for (int m = ORDER; m >= 1; --m) {
            power_c[m] = df_fma(dk, power_c[m], power_c[m - 1]);
        }
        power_c[0] = df_fma(dk, power_c[0], newton_a[k]);
    }

    float out_f[ORDER + 1];
    #pragma unroll
    for (int m = 0; m <= ORDER; ++m) {
        const df_t deriv = df_mul_f32(power_c[m], taylor_fact(m));
        if (!df_isfinite(deriv)) bad = true;
        out_f[m] = deriv.hi;
    }

    if (bad) {
        #pragma unroll
        for (int k = 0; k <= ORDER; ++k) {
            ring[static_cast<int64_t>(k) * n + i] = qnan_f;
        }
        return;
    }
    #pragma unroll
    for (int m = 0; m <= ORDER; ++m) {
        ring[static_cast<int64_t>(m) * n + i] = out_f[m];
    }
}

template <int ORDER>
__global__ __launch_bounds__(256) void taylorseer_record_f32_kernel(
    const float* __restrict__ curr,
    float* __restrict__ ring,
    int64_t n,
    df_t h,
    df_t inv_jh1,
    df_t inv_jh2,
    df_t inv_jh3,
    df_t inv_jh4)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        taylor_record_elem<ORDER>(curr, ring, i, n, h, inv_jh1, inv_jh2, inv_jh3, inv_jh4);
    }
}

// Plain FP32 factored Horner evaluation:
//   d_0 + s1 * (d_1 + s2 * (d_2 + s3 * (d_3 + s4 * d_4))), where s_k = delta / k.
template <int ORDER>
__global__ __launch_bounds__(256) void taylorseer_forecast_f32_kernel(
    const float* __restrict__ ring,
    float* __restrict__ out,
    int64_t n,
    float s1,
    float s2,
    float s3,
    float s4)
{
    const float qnan_f = __int_as_float(0x7FC00000);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float acc = 0.0f;
        bool bad = false;
        if constexpr (ORDER >= 4) {
            const float dv4 = ring[4 * n + i];
            if (!isfinite(dv4)) bad = true;
            acc = dv4;
        }
        if constexpr (ORDER >= 3) {
            const float dv3 = ring[3 * n + i];
            if (!isfinite(dv3)) bad = true;
            acc = (ORDER == 3) ? dv3 : fmaf(acc, s4, dv3);
        }
        if constexpr (ORDER >= 2) {
            const float dv2 = ring[2 * n + i];
            if (!isfinite(dv2)) bad = true;
            acc = (ORDER == 2) ? dv2 : fmaf(acc, s3, dv2);
        }
        if constexpr (ORDER >= 1) {
            const float dv1 = ring[n + i];
            if (!isfinite(dv1)) bad = true;
            acc = (ORDER == 1) ? dv1 : fmaf(acc, s2, dv1);
        }
        const float dv0 = ring[i];
        if (!isfinite(dv0)) bad = true;
        acc = (ORDER == 0) ? dv0 : fmaf(acc, s1, dv0);
        out[i] = (!bad && isfinite(acc)) ? acc : qnan_f;
    }
}

// ============================================================================
// 4. es_diff_pag_combine_f32 & es_diff_cfg_zero_star_f32
// ============================================================================

__device__ __forceinline__ float pag_elem_cfg(
    float c, float u, float p, float w_m1, float pag_scale)
{
    if (!isfinite(c) || !isfinite(u) || !isfinite(p)) {
        return __int_as_float(0x7FC00000);
    }
    const float v = c + w_m1 * (c - u) + pag_scale * (c - p);
    return isfinite(v) ? v : __int_as_float(0x7FC00000);
}

__device__ __forceinline__ float pag_elem_single(
    float c, float p, float pag_scale)
{
    if (!isfinite(c) || !isfinite(p)) {
        return __int_as_float(0x7FC00000);
    }
    const float v = c + pag_scale * (c - p);
    return isfinite(v) ? v : __int_as_float(0x7FC00000);
}

__global__ __launch_bounds__(256) void pag_combine_f32_kernel(
    const float* cond,
    const float* uncond,
    const float* pert,
    float* out,
    float w_m1,
    float pag_scale,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (uncond != nullptr) {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += stride) {
            out[i] = pag_elem_cfg(cond[i], uncond[i], pert[i], w_m1, pag_scale);
        }
    } else {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += stride) {
            out[i] = pag_elem_single(cond[i], pert[i], pag_scale);
        }
    }
}

__global__ __launch_bounds__(256) void pag_combine_vec4_f32_kernel(
    const float4* cond4,
    const float4* uncond4,
    const float4* pert4,
    float4* out4,
    float w_m1,
    float pag_scale,
    int64_t vec_n,
    int64_t tail_off,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (uncond4 != nullptr) {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < vec_n; i += stride) {
            const float4 c = cond4[i];
            const float4 u = uncond4[i];
            const float4 p = pert4[i];
            float4 o;
            o.x = pag_elem_cfg(c.x, u.x, p.x, w_m1, pag_scale);
            o.y = pag_elem_cfg(c.y, u.y, p.y, w_m1, pag_scale);
            o.z = pag_elem_cfg(c.z, u.z, p.z, w_m1, pag_scale);
            o.w = pag_elem_cfg(c.w, u.w, p.w, w_m1, pag_scale);
            out4[i] = o;
        }
        const int64_t t = tail_off + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (t < n) {
            const float* c = reinterpret_cast<const float*>(cond4);
            const float* u = reinterpret_cast<const float*>(uncond4);
            const float* p = reinterpret_cast<const float*>(pert4);
            reinterpret_cast<float*>(out4)[t] = pag_elem_cfg(c[t], u[t], p[t], w_m1, pag_scale);
        }
    } else {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < vec_n; i += stride) {
            const float4 c = cond4[i];
            const float4 p = pert4[i];
            float4 o;
            o.x = pag_elem_single(c.x, p.x, pag_scale);
            o.y = pag_elem_single(c.y, p.y, pag_scale);
            o.z = pag_elem_single(c.z, p.z, pag_scale);
            o.w = pag_elem_single(c.w, p.w, pag_scale);
            out4[i] = o;
        }
        const int64_t t = tail_off + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (t < n) {
            const float* c = reinterpret_cast<const float*>(cond4);
            const float* p = reinterpret_cast<const float*>(pert4);
            reinterpret_cast<float*>(out4)[t] = pag_elem_single(c[t], p[t], pag_scale);
        }
    }
}

__device__ __forceinline__ double block_sum_f64(double val, double* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0) sh[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double t = (lane < num_warps) ? sh[lane] : 0.0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, offset);
        }
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

__global__ __launch_bounds__(512) void cfg_zero_star_single_cta_kernel(
    const float* cond,
    const float* uncond,
    float* out,
    float cfg_scale,
    int64_t n)
{
    __shared__ double sh_dot[16];
    __shared__ double sh_nsq[16];
    double s_dot = 0.0;
    double s_nsq = 0.0;
    int nonfin = 0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float cv = cond[i];
        const float uv = uncond[i];
        if (!isfinite(cv) || !isfinite(uv)) {
            nonfin = 1;
        } else {
            const double cd = static_cast<double>(cv);
            const double ud = static_cast<double>(uv);
            s_dot += cd * ud;
            s_nsq += ud * ud;
        }
    }
    const int any_nonfin = __syncthreads_or(nonfin);
    const double tot_dot = block_sum_f64(s_dot, sh_dot);
    const double tot_nsq = block_sum_f64(s_nsq, sh_nsq);

    // Compute the FP64 division once per CTA instead of across all 512 threads.
    __shared__ double sh_s_star;
    __shared__ int sh_bad_s;
    if (threadIdx.x == 0) {
        const bool bad = (any_nonfin != 0) || !isfinite(tot_dot) || !isfinite(tot_nsq);
        double s_val = 0.0;
        if (!bad && tot_nsq != 0.0) {
            s_val = tot_dot / (tot_nsq + kCfgZeroStarEps);
        }
        sh_s_star = s_val;
        sh_bad_s = (bad || !isfinite(s_val)) ? 1 : 0;
    }
    __syncthreads();
    const double s_star = sh_s_star;
    const bool bad_s = (sh_bad_s != 0);
    const double w = static_cast<double>(cfg_scale);
    const float qnan_f = __int_as_float(0x7FC00000);

    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        if (bad_s) {
            out[i] = qnan_f;
        } else {
            const double su = s_star * static_cast<double>(uncond[i]);
            const double v = su + w * (static_cast<double>(cond[i]) - su);
            const float vf = static_cast<float>(v);
            out[i] = (isfinite(v) && isfinite(vf)) ? vf : qnan_f;
        }
    }
}

__global__ __launch_bounds__(256) void cfg_zero_star_accum_kernel(
    const float* __restrict__ cond,
    const float* __restrict__ uncond,
    int64_t n,
    double* __restrict__ d_tmp_pair)
{
    __shared__ double sh_dot[8];
    __shared__ double sh_nsq[8];
    double s_dot = 0.0;
    double s_nsq = 0.0;
    int nonfin = 0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const float cv = cond[i];
        const float uv = uncond[i];
        if (!isfinite(cv) || !isfinite(uv)) {
            nonfin = 1;
        } else {
            const double cd = static_cast<double>(cv);
            const double ud = static_cast<double>(uv);
            s_dot += cd * ud;
            s_nsq += ud * ud;
        }
    }
    const int any_nonfin = __syncthreads_or(nonfin);
    const double tot_dot = block_sum_f64(s_dot, sh_dot);
    const double tot_nsq = block_sum_f64(s_nsq, sh_nsq);
    if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
        if (any_nonfin || !isfinite(tot_dot) || !isfinite(tot_nsq)) {
            atomicExch(reinterpret_cast<unsigned long long*>(&d_tmp_pair[0]), 0x7FF8000000000000ULL);
        } else {
            if (tot_dot != 0.0) atomicAdd(&d_tmp_pair[0], tot_dot);
            if (tot_nsq != 0.0) atomicAdd(&d_tmp_pair[1], tot_nsq);
        }
#else
        (void)any_nonfin;
        (void)tot_dot;
        (void)tot_nsq;
        __trap();
#endif
    }
}

__global__ __launch_bounds__(256) void cfg_zero_star_combine_kernel(
    const float* cond,
    const float* uncond,
    float* out,
    const double* __restrict__ d_tmp_pair,
    float cfg_scale,
    int64_t n)
{
    // Load reduction pair and execute the single FP64 division once per CTA.
    __shared__ double sh_s_star;
    __shared__ int sh_bad_s;
    if (threadIdx.x == 0) {
        const double tot_dot = d_tmp_pair[0];
        const double tot_nsq = d_tmp_pair[1];
        const bool bad = !isfinite(tot_dot) || !isfinite(tot_nsq);
        double s_val = 0.0;
        if (!bad && tot_nsq != 0.0) {
            s_val = tot_dot / (tot_nsq + kCfgZeroStarEps);
        }
        sh_s_star = s_val;
        sh_bad_s = (bad || !isfinite(s_val)) ? 1 : 0;
    }
    __syncthreads();
    const double s_star = sh_s_star;
    const bool bad_s = (sh_bad_s != 0);
    const double w = static_cast<double>(cfg_scale);
    const float qnan_f = __int_as_float(0x7FC00000);

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        if (bad_s) {
            out[i] = qnan_f;
        } else {
            const double su = s_star * static_cast<double>(uncond[i]);
            const double v = su + w * (static_cast<double>(cond[i]) - su);
            const float vf = static_cast<float>(v);
            out[i] = (isfinite(v) && isfinite(vf)) ? vf : qnan_f;
        }
    }
}

}  // namespace

extern "C" es_status_t es_diff_scatter_kv_pair_bf16(
    void* k_dst,
    void* v_dst,
    const void* k_cond_img,
    const void* v_cond_img,
    const void* k_unc_img,
    const void* v_unc_img,
    int64_t dst_cond_off_elems,
    int64_t dst_unc_off_elems,
    int64_t img_elems,
    es_stream_t stream)
{
    if (!k_dst || !v_dst || !k_cond_img || !v_cond_img || !k_unc_img || !v_unc_img) {
        return ES_ERR_INVALID_ARG;
    }
    if (dst_cond_off_elems < 0 || dst_unc_off_elems < 0 || img_elems <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (img_elems > INT64_MAX / 2 ||
        dst_cond_off_elems > INT64_MAX / 2 - img_elems ||
        dst_unc_off_elems > INT64_MAX / 2 - img_elems) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t img_bytes = static_cast<size_t>(img_elems) * sizeof(uint16_t);
    const size_t cond_off_bytes = static_cast<size_t>(dst_cond_off_elems) * sizeof(uint16_t);
    const size_t unc_off_bytes = static_cast<size_t>(dst_unc_off_elems) * sizeof(uint16_t);

    if (range_overflow(k_dst, cond_off_bytes + img_bytes) ||
        range_overflow(v_dst, cond_off_bytes + img_bytes) ||
        range_overflow(k_dst, unc_off_bytes + img_bytes) ||
        range_overflow(v_dst, unc_off_bytes + img_bytes) ||
        range_overflow(k_cond_img, img_bytes) ||
        range_overflow(v_cond_img, img_bytes) ||
        range_overflow(k_unc_img, img_bytes) ||
        range_overflow(v_unc_img, img_bytes)) {
        return ES_ERR_INVALID_ARG;
    }

    uint8_t* d0 = static_cast<uint8_t*>(k_dst) + cond_off_bytes;
    uint8_t* d1 = static_cast<uint8_t*>(v_dst) + cond_off_bytes;
    uint8_t* d2 = static_cast<uint8_t*>(k_dst) + unc_off_bytes;
    uint8_t* d3 = static_cast<uint8_t*>(v_dst) + unc_off_bytes;
    const void* dsts[4] = {d0, d1, d2, d3};
    const void* srcs[4] = {k_cond_img, v_cond_img, k_unc_img, v_unc_img};

    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (ranges_overlap(dsts[i], img_bytes, dsts[j], img_bytes)) {
                return ES_ERR_INVALID_ARG;
            }
        }
        for (int j = 0; j < 4; ++j) {
            if (ranges_overlap(dsts[i], img_bytes, srcs[j], img_bytes)) {
                return ES_ERR_INVALID_ARG;
            }
        }
    }

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (is_aligned_16(d0) && is_aligned_16(d1) && is_aligned_16(d2) && is_aligned_16(d3) &&
        is_aligned_16(k_cond_img) && is_aligned_16(v_cond_img) &&
        is_aligned_16(k_unc_img) && is_aligned_16(v_unc_img) && img_elems >= 8) {
        const int64_t vec_n = img_elems >> 3;
        const int64_t tail_off = vec_n << 3;
        const int blocks = grid_for_elems(vec_n, 256);
        scatter_kv_pair_vec8_bf16_kernel<<<blocks, 256, 0, s>>>(
            reinterpret_cast<uint4*>(d0),
            reinterpret_cast<uint4*>(d1),
            reinterpret_cast<uint4*>(d2),
            reinterpret_cast<uint4*>(d3),
            reinterpret_cast<const uint4*>(k_cond_img),
            reinterpret_cast<const uint4*>(v_cond_img),
            reinterpret_cast<const uint4*>(k_unc_img),
            reinterpret_cast<const uint4*>(v_unc_img),
            vec_n, tail_off, img_elems);
    } else {
        const int blocks = grid_for_elems(img_elems, 256);
        scatter_kv_pair_scalar_bf16_kernel<<<blocks, 256, 0, s>>>(
            reinterpret_cast<uint16_t*>(d0),
            reinterpret_cast<uint16_t*>(d1),
            reinterpret_cast<uint16_t*>(d2),
            reinterpret_cast<uint16_t*>(d3),
            reinterpret_cast<const uint16_t*>(k_cond_img),
            reinterpret_cast<const uint16_t*>(v_cond_img),
            reinterpret_cast<const uint16_t*>(k_unc_img),
            reinterpret_cast<const uint16_t*>(v_unc_img),
            img_elems);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_pack_control_129_bf16(
    const void* ctrl_nchw_bf16,
    const float* raw_mask_hw,
    const void* init_nchw_bf16,
    void* out_tok_129_bf16,
    int32_t z_ch,
    int32_t hw,
    es_stream_t stream)
{
    if (!ctrl_nchw_bf16 || !out_tok_129_bf16) return ES_ERR_INVALID_ARG;
    if (z_ch != kFunCtrlLatCh || hw <= 0) return ES_ERR_INVALID_ARG;

    const size_t lat_bytes = static_cast<size_t>(kFunCtrlLatCh) * static_cast<size_t>(hw) * sizeof(uint16_t);
    const size_t mask_bytes = static_cast<size_t>(hw) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(hw) * static_cast<size_t>(kFunCtrlOutCh) * sizeof(uint16_t);

    if (range_overflow(ctrl_nchw_bf16, lat_bytes) ||
        range_overflow(out_tok_129_bf16, out_bytes) ||
        (raw_mask_hw && range_overflow(raw_mask_hw, mask_bytes)) ||
        (init_nchw_bf16 && range_overflow(init_nchw_bf16, lat_bytes))) {
        return ES_ERR_INVALID_ARG;
    }
    if (ranges_overlap(out_tok_129_bf16, out_bytes, ctrl_nchw_bf16, lat_bytes) ||
        (raw_mask_hw && ranges_overlap(out_tok_129_bf16, out_bytes, raw_mask_hw, mask_bytes)) ||
        (init_nchw_bf16 && ranges_overlap(out_tok_129_bf16, out_bytes, init_nchw_bf16, lat_bytes))) {
        return ES_ERR_INVALID_ARG;
    }

    const int64_t g64 = (static_cast<int64_t>(hw) + 31LL) / 32LL;
    if (g64 <= 0 || g64 > 2147483647LL) return ES_ERR_INVALID_ARG;
    const dim3 block(32, 8);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    pack_control_129_bf16_kernel<<<static_cast<unsigned>(g64), block, 0, s>>>(
        static_cast<const __nv_bfloat16*>(ctrl_nchw_bf16),
        raw_mask_hw,
        static_cast<const __nv_bfloat16*>(init_nchw_bf16),
        static_cast<__nv_bfloat16*>(out_tok_129_bf16),
        hw);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_taylorseer_record_f32(
    const float* curr,
    float* ring_buf,
    int32_t order,
    int32_t step_gap,
    int64_t n,
    es_stream_t stream)
{
    if (!curr || !ring_buf || n <= 0) return ES_ERR_INVALID_ARG;
    if (order < 0 || order > kTaylorMaxOrder || step_gap <= 0) return ES_ERR_INVALID_ARG;
    if (n > INT64_MAX / (static_cast<int64_t>(order + 1) * static_cast<int64_t>(sizeof(float)))) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t n_bytes = static_cast<size_t>(n) * sizeof(float);
    const size_t ring_bytes = static_cast<size_t>(order + 1) * n_bytes;
    if (range_overflow(curr, n_bytes) || range_overflow(ring_buf, ring_bytes)) {
        return ES_ERR_INVALID_ARG;
    }
    if (ranges_overlap(curr, n_bytes, ring_buf, ring_bytes)) {
        return ES_ERR_INVALID_ARG;
    }

    const int blocks = grid_for_elems(n, 256);
    const double hd = static_cast<double>(step_gap);
    const df_t h = split_f64_to_df(hd);
    const df_t inv_jh1 = split_f64_to_df(1.0 / hd);
    const df_t inv_jh2 = split_f64_to_df(1.0 / (2.0 * hd));
    const df_t inv_jh3 = split_f64_to_df(1.0 / (3.0 * hd));
    const df_t inv_jh4 = split_f64_to_df(1.0 / (4.0 * hd));
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    switch (order) {
        case 0: taylorseer_record_f32_kernel<0><<<blocks, 256, 0, s>>>(curr, ring_buf, n, h, inv_jh1, inv_jh2, inv_jh3, inv_jh4); break;
        case 1: taylorseer_record_f32_kernel<1><<<blocks, 256, 0, s>>>(curr, ring_buf, n, h, inv_jh1, inv_jh2, inv_jh3, inv_jh4); break;
        case 2: taylorseer_record_f32_kernel<2><<<blocks, 256, 0, s>>>(curr, ring_buf, n, h, inv_jh1, inv_jh2, inv_jh3, inv_jh4); break;
        case 3: taylorseer_record_f32_kernel<3><<<blocks, 256, 0, s>>>(curr, ring_buf, n, h, inv_jh1, inv_jh2, inv_jh3, inv_jh4); break;
        case 4: taylorseer_record_f32_kernel<4><<<blocks, 256, 0, s>>>(curr, ring_buf, n, h, inv_jh1, inv_jh2, inv_jh3, inv_jh4); break;
        default: return ES_ERR_INVALID_ARG;
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_taylorseer_forecast_f32(
    const float* ring_buf,
    float* out,
    int32_t valid_order,
    int32_t delta_steps,
    int64_t n,
    es_stream_t stream)
{
    if (!ring_buf || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (valid_order < 0 || valid_order > kTaylorMaxOrder || delta_steps < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (n > INT64_MAX / (static_cast<int64_t>(valid_order + 1) * static_cast<int64_t>(sizeof(float)))) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t n_bytes = static_cast<size_t>(n) * sizeof(float);
    const size_t ring_bytes = static_cast<size_t>(valid_order + 1) * n_bytes;
    if (range_overflow(ring_buf, ring_bytes) || range_overflow(out, n_bytes)) {
        return ES_ERR_INVALID_ARG;
    }
    if (ranges_overlap(ring_buf, ring_bytes, out, n_bytes)) {
        return ES_ERR_INVALID_ARG;
    }

    const int blocks = grid_for_elems(n, 256);
    const double d = static_cast<double>(delta_steps);
    const float s1 = static_cast<float>(d);
    const float s2 = static_cast<float>(d * 0.5);
    const float s3 = static_cast<float>(d / 3.0);
    const float s4 = static_cast<float>(d * 0.25);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int eff = (delta_steps == 0) ? 0 : valid_order;
    switch (eff) {
        case 0: taylorseer_forecast_f32_kernel<0><<<blocks, 256, 0, s>>>(ring_buf, out, n, s1, s2, s3, s4); break;
        case 1: taylorseer_forecast_f32_kernel<1><<<blocks, 256, 0, s>>>(ring_buf, out, n, s1, s2, s3, s4); break;
        case 2: taylorseer_forecast_f32_kernel<2><<<blocks, 256, 0, s>>>(ring_buf, out, n, s1, s2, s3, s4); break;
        case 3: taylorseer_forecast_f32_kernel<3><<<blocks, 256, 0, s>>>(ring_buf, out, n, s1, s2, s3, s4); break;
        case 4: taylorseer_forecast_f32_kernel<4><<<blocks, 256, 0, s>>>(ring_buf, out, n, s1, s2, s3, s4); break;
        default: return ES_ERR_INVALID_ARG;
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_pag_combine_f32(
    const float* cond,
    const float* uncond,
    const float* pert,
    float* out,
    float cfg_scale,
    float pag_scale,
    int64_t n,
    es_stream_t stream)
{
    if (!cond || !pert || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(cfg_scale) || !isfinite(pag_scale)) return ES_ERR_INVALID_ARG;
    if (n > INT64_MAX / static_cast<int64_t>(sizeof(float))) return ES_ERR_INVALID_ARG;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    if (range_overflow(cond, bytes) || range_overflow(pert, bytes) ||
        range_overflow(out, bytes) || (uncond && range_overflow(uncond, bytes))) {
        return ES_ERR_INVALID_ARG;
    }
    if ((out != cond && ranges_overlap(out, bytes, cond, bytes)) ||
        (out != pert && ranges_overlap(out, bytes, pert, bytes)) ||
        (uncond && out != uncond && ranges_overlap(out, bytes, uncond, bytes))) {
        return ES_ERR_INVALID_ARG;
    }

    const float w_m1 = cfg_scale - 1.0f;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (is_aligned_16(cond) && is_aligned_16(pert) && is_aligned_16(out) &&
        (!uncond || is_aligned_16(uncond)) && n >= 4) {
        const int64_t vec_n = n >> 2;
        const int64_t tail_off = vec_n << 2;
        const int blocks = grid_for_elems(vec_n, 256);
        pag_combine_vec4_f32_kernel<<<blocks, 256, 0, s>>>(
            reinterpret_cast<const float4*>(cond),
            reinterpret_cast<const float4*>(uncond),
            reinterpret_cast<const float4*>(pert),
            reinterpret_cast<float4*>(out),
            w_m1, pag_scale, vec_n, tail_off, n);
    } else {
        const int blocks = grid_for_elems(n, 256);
        pag_combine_f32_kernel<<<blocks, 256, 0, s>>>(
            cond, uncond, pert, out, w_m1, pag_scale, n);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_cfg_zero_star_f32(
    const float* cond,
    const float* uncond,
    float* out,
    float cfg_scale,
    double* d_tmp_pair,
    int64_t n,
    es_stream_t stream)
{
    if (!cond || !uncond || !out || n <= 0) return ES_ERR_INVALID_ARG;
    if (!isfinite(cfg_scale)) return ES_ERR_INVALID_ARG;
    if (n > INT64_MAX / static_cast<int64_t>(sizeof(float))) return ES_ERR_INVALID_ARG;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    const size_t scratch_bytes = 2 * sizeof(double);
    if (range_overflow(cond, bytes) || range_overflow(uncond, bytes) ||
        range_overflow(out, bytes) || (d_tmp_pair && range_overflow(d_tmp_pair, scratch_bytes))) {
        return ES_ERR_INVALID_ARG;
    }
    if ((out != cond && ranges_overlap(out, bytes, cond, bytes)) ||
        (out != uncond && ranges_overlap(out, bytes, uncond, bytes))) {
        return ES_ERR_INVALID_ARG;
    }
    if (d_tmp_pair && (reinterpret_cast<uintptr_t>(d_tmp_pair) & 7u) != 0u) {
        return ES_ERR_INVALID_ARG;
    }
    if (d_tmp_pair &&
        (ranges_overlap(d_tmp_pair, scratch_bytes, cond, bytes) ||
         ranges_overlap(d_tmp_pair, scratch_bytes, uncond, bytes) ||
         ranges_overlap(d_tmp_pair, scratch_bytes, out, bytes))) {
        return ES_ERR_INVALID_ARG;
    }

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (!d_tmp_pair || n <= 65536) {
        cfg_zero_star_single_cta_kernel<<<1, 512, 0, s>>>(cond, uncond, out, cfg_scale, n);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }
    if (cudaMemsetAsync(d_tmp_pair, 0, scratch_bytes, s) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    const int64_t b64 = (n + 255LL) / 256LL;
    const int acc_blocks = static_cast<int>((b64 > 1024LL) ? 1024LL : b64);
    cfg_zero_star_accum_kernel<<<acc_blocks, 256, 0, s>>>(cond, uncond, n, d_tmp_pair);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    const int cmb_blocks = grid_for_elems(n, 256);
    cfg_zero_star_combine_kernel<<<cmb_blocks, 256, 0, s>>>(
        cond, uncond, out, d_tmp_pair, cfg_scale, n);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
