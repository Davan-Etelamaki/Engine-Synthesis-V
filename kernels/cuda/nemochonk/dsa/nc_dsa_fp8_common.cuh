// FP8 E4M3FN and planar per-token-head F32 scale pack/unpack helpers for NemoChonk DSA.
// Reuses hardware cvt.rn.satfinite.e4m3x2.f32 and cvt.rn.f16x2.e4m3x2 on sm_89+/sm_120a
// with branchless software fallback matching the hardware RNE satfinite encoding bit-for-bit.
#pragma once

#include "common/es_nvfp4_4over6.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace es_nc_dsa_fp8 {

constexpr float kFp8E4m3Max = 448.0f;
constexpr float kFp8MinScale = 1e-6f;

__host__ __device__ __forceinline__ float nc_sanitize_f32(float x) {
    return (x == x) ? ((x > kFp8E4m3Max) ? kFp8E4m3Max : ((x < -kFp8E4m3Max) ? -kFp8E4m3Max : x)) : 0.0f;
}

__host__ __device__ __forceinline__ float nc_sanitize_scale(float s) {
    return (isfinite(s) && s > 0.0f) ? s : 0.0f;
}

__host__ __device__ __forceinline__ float nc_compute_row_scale(float amax) {
    if (!isfinite(amax) || amax <= 0.0f) {
        return kFp8MinScale;
    }
#ifdef __CUDA_ARCH__
    const float s = es_internal::es_fdiv448_rn_fast(amax);
#else
    const float s = amax / kFp8E4m3Max;
#endif
    return (s > kFp8MinScale) ? s : kFp8MinScale;
}

// Branchless FP32 -> E4M3FN RNE with satfinite semantics (matches PTX cvt.rn.satfinite.e4m3x2.f32).
__host__ __device__ __forceinline__ uint8_t nc_f32_to_e4m3fn_sw(float x) {
    uint32_t u = 0;
#ifdef __CUDA_ARCH__
    u = __float_as_uint(x);
#else
    memcpy(&u, &x, sizeof(u));
#endif
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    const uint32_t clamped = (au > 0x43E00000u) ? 0x43E00000u : au;
    float abs_x = 0.0f;
#ifdef __CUDA_ARCH__
    abs_x = __uint_as_float(clamped);
    const uint32_t sub_mag = __float_as_uint(abs_x + 16384.0f) - 0x46800000u;
#else
    memcpy(&abs_x, &clamped, sizeof(abs_x));
    const float shifted = abs_x + 16384.0f;
    uint32_t shifted_u = 0;
    memcpy(&shifted_u, &shifted, sizeof(shifted_u));
    const uint32_t sub_mag = shifted_u - 0x46800000u;
#endif
    const uint32_t round_bias = 0x7FFFFu + ((clamped >> 20) & 1u);
    const uint32_t norm_mag = (clamped - 0x3C000000u + round_bias) >> 20;
    const uint32_t mag = (clamped < 0x3C800000u) ? sub_mag : norm_mag;
    return static_cast<uint8_t>(sign | mag);
}

__host__ __device__ __forceinline__ float nc_e4m3fn_to_f32_sw(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0x0Fu && man == 0x07u) {
        uint32_t nan_u = 0x7FC00000u | sign;
#ifdef __CUDA_ARCH__
        return __uint_as_float(nan_u);
#else
        float r = 0.0f;
        memcpy(&r, &nan_u, sizeof(r));
        return r;
#endif
    }
    if (exp == 0u) {
        if (man == 0u) {
#ifdef __CUDA_ARCH__
            return __uint_as_float(sign);
#else
            float r = 0.0f;
            memcpy(&r, &sign, sizeof(r));
            return r;
#endif
        }
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    const uint32_t f32_u = sign | ((exp + 120u) << 23) | (man << 20);
#ifdef __CUDA_ARCH__
    return __uint_as_float(f32_u);
#else
    float r = 0.0f;
    memcpy(&r, &f32_u, sizeof(r));
    return r;
#endif
}

__device__ __forceinline__ uint16_t nc_f32x2_to_e4m3x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v0), "f"(v1));
    return packed;
#else
    const uint8_t b0 = nc_f32_to_e4m3fn_sw(v0);
    const uint8_t b1 = nc_f32_to_e4m3fn_sw(v1);
    return static_cast<uint16_t>(b0) | static_cast<uint16_t>(static_cast<uint16_t>(b1) << 8);
#endif
}

__device__ __forceinline__ uint32_t nc_e4m3x2_to_f16x2_bits(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_bits = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    return h2_bits;
#else
    const float f0 = nc_e4m3fn_to_f32_sw(static_cast<uint8_t>(packed & 0xFFu));
    const float f1 = nc_e4m3fn_to_f32_sw(static_cast<uint8_t>((packed >> 8) & 0xFFu));
    const __half2 h2 = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

// Quantize a pair of FP16 values with inv_scale into 2 packed E4M3FN bytes (NaN sanitized to 0).
__device__ __forceinline__ uint16_t nc_f16x2_to_e4m3x2_scaled(uint32_t h2_bits, float inv_scale) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    const float s0 = (f.x == f.x) ? f.x * inv_scale : 0.0f;
    const float s1 = (f.y == f.y) ? f.y * inv_scale : 0.0f;
    return nc_f32x2_to_e4m3x2(s0, s1);
}

// Quantize 8 FP16 values (one uint4) into 8 packed E4M3FN bytes (uint2).
__device__ __forceinline__ uint2 nc_f16x8_to_e4m3x8_scaled(uint4 h_u4, float inv_scale) {
    const uint16_t p0 = nc_f16x2_to_e4m3x2_scaled(h_u4.x, inv_scale);
    const uint16_t p1 = nc_f16x2_to_e4m3x2_scaled(h_u4.y, inv_scale);
    const uint16_t p2 = nc_f16x2_to_e4m3x2_scaled(h_u4.z, inv_scale);
    const uint16_t p3 = nc_f16x2_to_e4m3x2_scaled(h_u4.w, inv_scale);
    return make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
}

// Unpack 8 packed E4M3FN bytes (uint2) into 8 FP16 values (uint4) via 4x cvt.rn.f16x2.e4m3x2.
__device__ __forceinline__ uint4 nc_e4m3x8_to_f16x8_u4(uint2 packed) {
    uint4 out;
    out.x = nc_e4m3x2_to_f16x2_bits(static_cast<uint16_t>(packed.x & 0xFFFFu));
    out.y = nc_e4m3x2_to_f16x2_bits(static_cast<uint16_t>(packed.x >> 16));
    out.z = nc_e4m3x2_to_f16x2_bits(static_cast<uint16_t>(packed.y & 0xFFFFu));
    out.w = nc_e4m3x2_to_f16x2_bits(static_cast<uint16_t>(packed.y >> 16));
    return out;
}

// Unpack 16 packed E4M3FN bytes (uint4) into two uint4s of 8 FP16 values each.
__device__ __forceinline__ void nc_e4m3x16_to_f16x16_u4(uint4 raw, uint4& out_lo, uint4& out_hi) {
    out_lo = nc_e4m3x8_to_f16x8_u4(make_uint2(raw.x, raw.y));
    out_hi = nc_e4m3x8_to_f16x8_u4(make_uint2(raw.z, raw.w));
}

// Compute max finite abs value inside a uint4 of 8 FP16 values (NaNs ignored as 0).
__device__ __forceinline__ float nc_f16x8_absmax(uint4 h_u4) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&h_u4);
    float amax = 0.0f;
    #pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        if (isfinite(f.x)) amax = fmaxf(amax, fabsf(f.x));
        if (isfinite(f.y)) amax = fmaxf(amax, fabsf(f.y));
    }
    return amax;
}

// Dot product between 8 FP16 values unpacked from uint4 and 8 FP16 values in uint4.
__device__ __forceinline__ float nc_dot8_f16_u4(uint4 a_u4, uint4 b_u4) {
    const __half2* ah = reinterpret_cast<const __half2*>(&a_u4);
    const __half2* bh = reinterpret_cast<const __half2*>(&b_u4);
    float acc = 0.0f;
    #pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
        const float2 af = __half22float2(ah[i]);
        const float2 bf = __half22float2(bh[i]);
        acc = fmaf(af.x, bf.x, fmaf(af.y, bf.y, acc));
    }
    return acc;
}

__device__ __forceinline__ float nc_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float nc_subwarp_max_16(float v, uint32_t mask) {
    v = fmaxf(v, __shfl_xor_sync(mask, v, 8));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
    return v;
}

__device__ __forceinline__ float nc_subwarp_sum_16(float v, uint32_t mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

// Planar FP8 KV/indexer row pointer helpers.
__host__ __device__ __forceinline__ const uint8_t* nc_fp8_row(
    const uint8_t* base, int64_t row, int32_t stride) {
    return base + row * stride;
}

__host__ __device__ __forceinline__ uint8_t* nc_fp8_row_mut(
    uint8_t* base, int64_t row, int32_t stride) {
    return base + row * stride;
}

__host__ __device__ __forceinline__ float nc_load_scale_safe(const float* scales, int64_t idx) {
    if (!scales) return 0.0f;
    return nc_sanitize_scale(scales[idx]);
}

// Helper for verifying raw-FP8 pointer + 16B alignment.
__host__ __device__ __forceinline__ bool nc_is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// ============================================================================
// Lossless Mixed-Sign Cauchy-Schwarz + Box Upper-Bound Block Pruning Helpers
// ============================================================================
// Pre-scaled key convention: k_tilde[j, d] = k_scale[j] * e4m3fn(k_fp8[j, d]).
// Because k_scale[j] >= 0, sigma_j * max(0, dot(q_h, k_hat_j)) == max(0, dot(q_h, k_tilde_j)).
// Absorbing row scale eliminates intra-block scale-max looseness without losing exactness.

constexpr int32_t kDsaBlkSize = 64;
constexpr int32_t kDsaBlkShift = 6;
constexpr int32_t kDsaMaxDim = 128;
constexpr int32_t kDsaPruneMinKvLen = 4096;
constexpr uint32_t kDsaBlkUnprunable = 1u;
constexpr uint32_t kDsaBlkValid = 2u;

// Per-block summary digest (784 B per 64-token block -> ~4.82 MiB at 384K ctx).
// k_min rounded toward -inf, k_max rounded toward +inf so k_min[d] <= k_tilde[j, d] <= k_max[d]
// holds in exact real arithmetic for every finite token in FP16 range.
// r_block = max_{j in B} ||k_tilde_j - float(k_mean)||_2 * (1 + 16 * FLT_EPSILON).
struct alignas(16) NcDsaBlockDigest {
    __half k_mean[kDsaMaxDim];
    __half k_min[kDsaMaxDim];
    __half k_max[kDsaMaxDim];
    float r_block;
    uint32_t flags;
    int32_t dim;
    int32_t count;
};

__host__ __device__ __forceinline__ __half nc_f32_to_f16_rd(float x) {
#ifdef __CUDA_ARCH__
    return __float2half_rd(x);
#else
    if (!(x == x)) return __float2half_rn(0.0f);
    if (x > 65504.0f) return __float2half_rn(65504.0f);
    if (x < -65504.0f) return __float2half_rn(-65504.0f);
    __half h = __float2half_rn(x);
    if (__half2float(h) > x) {
        __half_raw hr = static_cast<__half_raw>(h);
        uint16_t u = hr.x;
        if ((u & 0x7FFFu) == 0u) {
            u = 0x8001u;
        } else if (u & 0x8000u) {
            u = static_cast<uint16_t>(u + 1u);
        } else {
            u = static_cast<uint16_t>(u - 1u);
        }
        hr.x = u;
        h = __half(hr);
    }
    return h;
#endif
}

__host__ __device__ __forceinline__ __half nc_f32_to_f16_ru(float x) {
#ifdef __CUDA_ARCH__
    return __float2half_ru(x);
#else
    if (!(x == x)) return __float2half_rn(0.0f);
    if (x > 65504.0f) return __float2half_rn(65504.0f);
    if (x < -65504.0f) return __float2half_rn(-65504.0f);
    __half h = __float2half_rn(x);
    if (__half2float(h) < x) {
        __half_raw hr = static_cast<__half_raw>(h);
        uint16_t u = hr.x;
        if ((u & 0x7FFFu) == 0u) {
            u = 0x0001u;
        } else if (u & 0x8000u) {
            u = static_cast<uint16_t>(u - 1u);
        } else {
            u = static_cast<uint16_t>(u + 1u);
        }
        hr.x = u;
        h = __half(hr);
    }
    return h;
#endif
}

struct NcDsaHeadDotBound {
    float lb_dot;
    float ub_dot;
    float lb_box;
    float ub_box;
    float lb_cs;
    float ub_cs;
};

// Finalize per-head dot-product interval [lb_dot, ub_dot] from reduced box & CS terms.
// eps_dot inflates both endpoints by 256 * FLT_EPSILON * mag + 1e-30f (> 4x Higham's
// worst-case inner-product rounding bound for D <= 128 across scalar/vec/TC orders).
__host__ __device__ __forceinline__ NcDsaHeadDotBound nc_dsa_finalize_head_bound(
    float box_lb, float box_ub, float abs_box_mag, float cs_mean, float cs_rad) {
    const float mag = fmaxf(abs_box_mag, fabsf(cs_mean) + cs_rad);
    const float eps_dot = 256.0f * FLT_EPSILON * mag + 1e-30f;
    NcDsaHeadDotBound b;
    b.lb_box = box_lb - eps_dot;
    b.ub_box = box_ub + eps_dot;
    b.lb_cs = cs_mean - cs_rad - eps_dot;
    b.ub_cs = cs_mean + cs_rad + eps_dot;
    b.lb_dot = fmaxf(b.lb_box, b.lb_cs);
    b.ub_dot = fminf(b.ub_box, b.ub_cs);
    return b;
}

// Mixed-sign weighted ReLU contribution upper bound for head h.
// When w_tilde >= 0: w_tilde * max(0, ub_dot).
// When w_tilde <  0: w_tilde * max(0, lb_dot)  (sign inversion required for soundness!).
__host__ __device__ __forceinline__ float nc_dsa_block_weighted_ub(
    float w_tilde, float lb_dot, float ub_dot) {
    const float relu_ub = fmaxf(0.0f, ub_dot);
    const float relu_lb = fmaxf(0.0f, lb_dot);
    return (w_tilde >= 0.0f) ? (w_tilde * relu_ub) : (w_tilde * relu_lb);
}

// Exact rounding-safe single-block upper bound on host or single thread.
__host__ __device__ __forceinline__ float nc_dsa_eval_block_ub_scalar(
    const __half* q_row, const float* w_tilde, const float* q_norms,
    int32_t h_idx, int32_t d_idx, const NcDsaBlockDigest& dig) {
    if ((dig.flags & kDsaBlkValid) == 0u || (dig.flags & kDsaBlkUnprunable) != 0u ||
        dig.dim != d_idx || dig.count != kDsaBlkSize) {
        return INFINITY;
    }
    const float r_blk = dig.r_block;
    if (!isfinite(r_blk) || r_blk < 0.0f) return INFINITY;
    float ub_sum = 0.0f;
    float eps_sum = 0.0f;
    for (int32_t h = 0; h < h_idx; ++h) {
        const float wh = w_tilde[h];
        const float qn = q_norms[h];
        if (!isfinite(wh) || !isfinite(qn)) return INFINITY;
        const __half* qh = q_row + h * d_idx;
        float box_lb = 0.0f, box_ub = 0.0f, abs_box = 0.0f, cs_mean = 0.0f;
        for (int32_t d = 0; d < d_idx; ++d) {
            const float qv = __half2float(qh[d]);
            if (!isfinite(qv)) return INFINITY;
            const float kmn = __half2float(dig.k_min[d]);
            const float kmx = __half2float(dig.k_max[d]);
            const float kmu = __half2float(dig.k_mean[d]);
            const float p_ub = (qv >= 0.0f) ? (qv * kmx) : (qv * kmn);
            const float p_lb = (qv >= 0.0f) ? (qv * kmn) : (qv * kmx);
            box_ub += p_ub;
            box_lb += p_lb;
            abs_box += fabsf(qv) * fmaxf(fabsf(kmn), fabsf(kmx));
            cs_mean = fmaf(qv, kmu, cs_mean);
        }
        const NcDsaHeadDotBound b = nc_dsa_finalize_head_bound(box_lb, box_ub, abs_box, cs_mean, qn * r_blk);
        const float w_ub = nc_dsa_block_weighted_ub(wh, b.lb_dot, b.ub_dot);
        ub_sum += w_ub;
        eps_sum += fabsf(wh) * fmaxf(fmaxf(0.0f, b.ub_dot), fmaxf(0.0f, b.lb_dot));
    }
    return ub_sum + 64.0f * FLT_EPSILON * eps_sum + 1e-30f;
}

// ============================================================================
// Exact Shared-Prefix Log-Sum-Exp (LSE) Prefix + Suffix Combine Helpers
// ============================================================================
// Associative exact decomposition in base-2 log space:
//   Unnormalized form (acc_o = sum_j exp2(s_j - m) * V_j):
//     m_new = max(m_acc, m_s), sc_old = exp2(m_acc - m_new), sc_new = exp2(m_s - m_new)
//     l_new = l_acc * sc_old + l_s * sc_new
//     o_new = o_acc * sc_old + o_s * sc_new
//   Normalized form (out_p = acc_p / l_p, lse_p = m_p + log2(l_p)):
//     m_new = max(lse_p, lse_s)
//     w_p = isfinite(lse_p) ? exp2(lse_p - m_new) : 0
//     w_s = isfinite(lse_s) ? exp2(lse_s - m_new) : 0
//     lse_new = m_new + log2(w_p + w_s)
//     out_new = (w_p * out_p + w_s * out_s) / (w_p + w_s)

__host__ __device__ __forceinline__ void nc_prefix_lse_weights_unnorm_log2(
    float m_a, float l_a, float m_b, float l_b,
    float& m_out, float& l_out, float& sc_a, float& sc_b) {
    const bool va = (l_a > 0.0f && isfinite(m_a));
    const bool vb = (l_b > 0.0f && isfinite(m_b));
    if (!va && !vb) {
        m_out = -INFINITY;
        l_out = 0.0f;
        sc_a = 0.0f;
        sc_b = 0.0f;
        return;
    }
    if (!va) {
        m_out = m_b;
        l_out = l_b;
        sc_a = 0.0f;
        sc_b = 1.0f;
        return;
    }
    if (!vb) {
        m_out = m_a;
        l_out = l_a;
        sc_a = 1.0f;
        sc_b = 0.0f;
        return;
    }
    m_out = fmaxf(m_a, m_b);
    sc_a = exp2f(m_a - m_out);
    sc_b = exp2f(m_b - m_out);
    l_out = fmaf(l_a, sc_a, l_b * sc_b);
}

__host__ __device__ __forceinline__ void nc_prefix_lse_weights_norm_log2(
    float lse_p, float lse_s, float& lse_out, float& wp, float& ws) {
    const bool vp = isfinite(lse_p);
    const bool vs = isfinite(lse_s);
    if (!vp && !vs) {
        lse_out = -INFINITY;
        wp = 0.0f;
        ws = 0.0f;
        return;
    }
    if (!vp) {
        lse_out = lse_s;
        wp = 0.0f;
        ws = 1.0f;
        return;
    }
    if (!vs) {
        lse_out = lse_p;
        wp = 1.0f;
        ws = 0.0f;
        return;
    }
    const float m = fmaxf(lse_p, lse_s);
    const float ep = exp2f(lse_p - m);
    const float es = exp2f(lse_s - m);
    const float denom = ep + es;
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    wp = ep * inv_d;
    ws = es * inv_d;
    lse_out = (denom > 0.0f) ? (m + log2f(denom)) : -INFINITY;
}

__host__ __device__ __forceinline__ void nc_prefix_lse_combine_norm_log2(
    const float* o_p, float lse_p, const float* o_s, float lse_s,
    float* o_out, float& lse_out, int32_t dim) {
    float wp = 0.0f, ws = 0.0f;
    nc_prefix_lse_weights_norm_log2(lse_p, lse_s, lse_out, wp, ws);
    for (int32_t d = 0; d < dim; ++d) {
        o_out[d] = fmaf(wp, o_p[d], ws * o_s[d]);
    }
}

__host__ __device__ __forceinline__ void nc_prefix_lse_combine_unnorm_log2(
    const float* o_p, float m_p, float l_p,
    const float* o_s, float m_s, float l_s,
    float* o_out, float& m_out, float& l_out, int32_t dim) {
    float sc_p = 0.0f, sc_s = 0.0f;
    nc_prefix_lse_weights_unnorm_log2(m_p, l_p, m_s, l_s, m_out, l_out, sc_p, sc_s);
    for (int32_t d = 0; d < dim; ++d) {
        o_out[d] = fmaf(sc_p, o_p[d], sc_s * o_s[d]);
    }
}

}  // namespace es_nc_dsa_fp8
