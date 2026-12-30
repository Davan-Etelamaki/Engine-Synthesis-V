#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace es_internal {

__device__ __forceinline__ uint8_t es_nvfp4_quant_e2m1x2_sw(float x0, float x1) {
    auto q1 = [](float v) -> uint8_t {
        float av = fabsf(v);
        uint8_t idx = (uint8_t)((av > 0.25f) + (av >= 0.75f) + (av > 1.25f) + (av >= 1.75f) +
                                (av > 2.50f) + (av >= 3.50f) + (av > 5.00f));
        return (uint8_t)(idx | ((__float_as_uint(v) >> 28) & 8u));
    };
    return (uint8_t)(q1(x0) | (uint8_t)(q1(x1) << 4));
}

__device__ __forceinline__ uint8_t es_nvfp4_quant_e2m1x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint16_t out_b = 0;
    asm("{ .reg .b8 __$t1; \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __$t1, %2, %1; \n"
        "  mov.b16 %0, {__$t1, 0}; }\n"
        : "=h"(out_b) : "f"(x0), "f"(x1));
    return (uint8_t)(out_b & 0xFFu);
#else
    return es_nvfp4_quant_e2m1x2_sw(x0, x1);
#endif
}

__device__ __forceinline__ float es_nvfp4_dequant_e2m1_scalar(uint8_t nib) {
    float v;
    switch (nib & 7u) {
        case 0: v = 0.0f; break;
        case 1: v = 0.5f; break;
        case 2: v = 1.0f; break;
        case 3: v = 1.5f; break;
        case 4: v = 2.0f; break;
        case 5: v = 3.0f; break;
        case 6: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ half2 es_nvfp4_dequant_e2m1x2_h2(uint8_t q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint16_t in_b = (uint16_t)q;
    uint32_t h2_bits = 0;
    asm("{ .reg .b8 __$lo, __$hi; \n"
        "  mov.b16 {__$lo, __$hi}, %1; \n"
        "  cvt.rn.f16x2.e2m1x2 %0, __$lo; }\n"
        : "=r"(h2_bits) : "h"(in_b));
    return *reinterpret_cast<const half2*>(&h2_bits);
#else
    const uint32_t aa = 0x3E3C3800u;
    const uint32_t bb = 0x46444240u;
    uint32_t c = (uint32_t)q;
    uint32_t s0 = c & 7u;
    uint32_t s1 = (c >> 4) & 7u;
    uint32_t d0, d1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d0) : "r"(aa), "r"(bb), "r"(s0));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(aa), "r"(bb), "r"(s1));
    uint32_t v1 = (d0 << 8) ^ ((c & 8u) << 12);
    uint32_t v2 = (d1 << 8) ^ ((c & 0x80u) << 8);
    uint32_t pk = (v1 & 0xFFFFu) | ((v2 & 0xFFFFu) << 16);
    return *reinterpret_cast<const half2*>(&pk);
#endif
}

__device__ __forceinline__ float2 es_nvfp4_dequant_e2m1x2(uint8_t q) {
    return __half22float2(es_nvfp4_dequant_e2m1x2_h2(q));
}

// Zero-division bit-exact IEEE-754 RN(x / 6.0f) helper (including subnormals, +/-0, +/-Inf, NaN).
// Requires -ftz=false for exact subnormal rounding.
// Only subnormal-grid inputs |x| < 2^-125 with |u| % 12 == 9 hit an exact halfway tie where
// |r| == 3 * 2^-149 and q is even; because kInv6 > 1/6, returning q preserves round-to-nearest-even.
__device__ __forceinline__ float es_fdiv6_rn_fast(float x) {
    constexpr float kInv6 = 1.0f / 6.0f;
    const float q = __fmul_rn(x, kInv6);
    const float r = __fmaf_rn(-6.0f, q, x);
    const bool keep_q = (!isfinite(r)) || (x == 0.0f) ||
                        (((__float_as_uint(r) & 0x7FFFFFFFu) == 3u) &&
                         ((__float_as_uint(q) & 1u) == 0u));
    return keep_q ? q : __fmaf_rn(r, kInv6, q);
}

// Zero-division bit-exact IEEE-754 RN(x / 448.0f) helper (including subnormals, +/-0, +/-Inf, NaN).
// Requires -ftz=false for exact subnormal rounding.
// 448 = 7 * 64 and kInv448 > 1/448. Only subnormal-grid inputs with |u| % 448 == 224 hit an exact
// halfway tie where |r| == 224 * 2^-149; returning q when q is even preserves round-to-nearest-even
// (and when q is odd, kInv448 > 1/448 pushes fmaf(r, kInv448, q) strictly to the even neighbor).
__device__ __forceinline__ float es_fdiv448_rn_fast(float x) {
    constexpr float kInv448 = 1.0f / 448.0f;
    const float q = __fmul_rn(x, kInv448);
    const float r = __fmaf_rn(-448.0f, q, x);
    const bool keep_q = (!isfinite(r)) || (x == 0.0f) ||
                        (((__float_as_uint(r) & 0x7FFFFFFFu) == 224u) &&
                         ((__float_as_uint(q) & 1u) == 0u));
    return keep_q ? q : __fmaf_rn(r, kInv448, q);
}

// Zero-division bit-exact IEEE-754 RN(x / 448.0f) for finite |x| >= 448.0f * FLT_MIN
// (normal result range: no zero, no Inf/NaN, no subnormal halfway tie).
__device__ __forceinline__ float es_fdiv448_rn_normal(float x) {
    constexpr float kInv448 = 1.0f / 448.0f;
    const float q = __fmul_rn(x, kInv448);
    return __fmaf_rn(__fmaf_rn(-448.0f, q, x), kInv448, q);
}

// Zero-division bit-exact IEEE-754 RN(x / 127.0f) helper (including subnormals, +/-0, +/-Inf, NaN).
// Requires -ftz=false for exact subnormal rounding.
// Because 127 is odd, no finite binary FP32 input hits an exact halfway tie.
__device__ __forceinline__ float es_fdiv127_rn_fast(float x) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const float q = __fmul_rn(x, kInv127);
    const float r = __fmaf_rn(-127.0f, q, x);
    const bool keep_q = (!isfinite(r)) || (x == 0.0f);
    return keep_q ? q : __fmaf_rn(r, kInv127, q);
}

// Zero-division bit-exact IEEE-754 RN(x / 127.0f) for finite |x| >= 127.0f * FLT_MIN.
__device__ __forceinline__ float es_fdiv127_rn_normal(float x) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const float q = __fmul_rn(x, kInv127);
    return __fmaf_rn(__fmaf_rn(-127.0f, q, x), kInv127, q);
}

// Zero-division bit-exact IEEE-754 RN(x / 2688.0f) helper (448 * 6 = 2688 = 21 * 128).
// Requires -ftz=false for exact subnormal rounding.
// kInv2688 > 1/2688. Only subnormal-grid inputs with |u| % 2688 == 1344 hit an exact halfway tie
// where |r| == 1344 * 2^-149; returning q when q is even preserves round-to-nearest-even.
__device__ __forceinline__ float es_fdiv2688_rn_fast(float x) {
    constexpr float kInv2688 = 1.0f / 2688.0f;
    const float q = __fmul_rn(x, kInv2688);
    const float r = __fmaf_rn(-2688.0f, q, x);
    const bool keep_q = (!isfinite(r)) || (x == 0.0f) ||
                        (((__float_as_uint(r) & 0x7FFFFFFFu) == 1344u) &&
                         ((__float_as_uint(q) & 1u) == 0u));
    return keep_q ? q : __fmaf_rn(r, kInv2688, q);
}

__device__ __forceinline__ uint8_t es_nvfp4_f32_to_ue4m3(float v) {
    float c = (v == v) ? fminf(fmaxf(v, 0.0f), 448.0f) : 0.0f;
    __nv_fp8_e4m3 f8(c);
    return (uint8_t)(f8.__x & 0x7Fu);
}

__device__ __forceinline__ float es_nvfp4_ue4m3_to_f32(uint8_t u) {
    __nv_fp8_e4m3 f8;
    f8.__x = (uint8_t)(u & 0x7Fu);
    return (float)f8;
}

// Convert two non-negative floats (v0, v1) to UE4M3 bytes and unpack both back to float.
// On sm_89+ / sm_120 this uses 2 PTX instructions (cvt.e4m3x2.f32 + cvt.f16x2.e4m3x2).
__device__ __forceinline__ void es_nvfp4_f32x2_to_ue4m3x2(
    float v0, float v1,
    uint8_t& u0, uint8_t& u1,
    float& f0, float& f1)
{
    v0 = (v0 == v0) ? fminf(fmaxf(v0, 0.0f), 448.0f) : 0.0f;
    v1 = (v1 == v1) ? fminf(fmaxf(v1, 0.0f), 448.0f) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(packed) : "f"(v0), "f"(v1));
    packed &= 0x7F7Fu;
    u0 = (uint8_t)(packed & 0x7Fu);
    u1 = (uint8_t)((packed >> 8) & 0x7Fu);
    uint32_t h2_bits = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed));
    const float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&h2_bits));
    f0 = s01.x;
    f1 = s01.y;
#else
    u0 = es_nvfp4_f32_to_ue4m3(v0);
    u1 = es_nvfp4_f32_to_ue4m3(v1);
    f0 = es_nvfp4_ue4m3_to_f32(u0);
    f1 = es_nvfp4_ue4m3_to_f32(u1);
#endif
}

// Core warp-level 4-lane x 4-float (= 16-element micro-block) NVFP4 quantizer with
// optional Four Over Six (4/6) adaptive block scaling (arXiv:2512.02010).
// Folds global_scale into inv6_g/inv4_g (eliminates 4 FMULs per micro-block), uses
// fast MUFU reciprocals (__frcp_rn), dual-scale e4m3x2 PTX conversion, and
// overflow-free half2 scaled-residual MSE (r = s * (u - d), |u - d| <= 1) with
// 2 packed half2 warp shuffles instead of 4 scalar float shuffles.
__device__ __forceinline__ void es_nvfp4_quant4_warp_raw(
    float x0, float x1, float x2, float x3,
    float amax_raw,
    float global_scale,
    int use_4over6,
    uint8_t& out_sf,
    uint8_t& out_q01,
    uint8_t& out_q23)
{
    amax_raw = fmaxf(amax_raw, __shfl_xor_sync(0xffffffffu, amax_raw, 1));
    amax_raw = fmaxf(amax_raw, __shfl_xor_sync(0xffffffffu, amax_raw, 2));
    const float amax = amax_raw * global_scale;

    if (!use_4over6) {
        const uint8_t sf6 = es_nvfp4_f32_to_ue4m3(es_fdiv6_rn_fast(amax));
        const float s6 = es_nvfp4_ue4m3_to_f32(sf6);
        const float inv6_g = (s6 > 0.0f) ? (global_scale * __frcp_rn(s6)) : 0.0f;
        out_sf = sf6;
        out_q01 = es_nvfp4_quant_e2m1x2(x0 * inv6_g, x1 * inv6_g);
        out_q23 = es_nvfp4_quant_e2m1x2(x2 * inv6_g, x3 * inv6_g);
        return;
    }

    uint8_t sf6 = 0, sf4 = 0;
    float s6 = 0.0f, s4 = 0.0f;
    es_nvfp4_f32x2_to_ue4m3x2(es_fdiv6_rn_fast(amax), amax * (1.0f / 4.0f), sf6, sf4, s6, s4);

    const float inv6_g = (s6 > 0.0f) ? (global_scale * __frcp_rn(s6)) : 0.0f;
    const float inv4_g = (s4 > 0.0f) ? (global_scale * __frcp_rn(s4)) : 0.0f;

    const float u6_0 = x0 * inv6_g;
    const float u6_1 = x1 * inv6_g;
    const float u6_2 = x2 * inv6_g;
    const float u6_3 = x3 * inv6_g;
    const uint8_t q6_01 = es_nvfp4_quant_e2m1x2(u6_0, u6_1);
    const uint8_t q6_23 = es_nvfp4_quant_e2m1x2(u6_2, u6_3);

    const float u4_0 = x0 * inv4_g;
    const float u4_1 = x1 * inv4_g;
    const float u4_2 = x2 * inv4_g;
    const float u4_3 = x3 * inv4_g;
    const uint8_t q4_01 = es_nvfp4_quant_e2m1x2(u4_0, u4_1);
    const uint8_t q4_23 = es_nvfp4_quant_e2m1x2(u4_2, u4_3);

    const float2 d6_01 = es_nvfp4_dequant_e2m1x2(q6_01);
    const float2 d6_23 = es_nvfp4_dequant_e2m1x2(q6_23);
    const float e6_0 = u6_0 - d6_01.x;
    const float e6_1 = u6_1 - d6_01.y;
    const float e6_2 = u6_2 - d6_23.x;
    const float e6_3 = u6_3 - d6_23.y;
    float mse6 = fmaf(e6_0, e6_0, fmaf(e6_1, e6_1, fmaf(e6_2, e6_2, e6_3 * e6_3)));

    const float2 d4_01 = es_nvfp4_dequant_e2m1x2(q4_01);
    const float2 d4_23 = es_nvfp4_dequant_e2m1x2(q4_23);
    const float e4_0 = u4_0 - d4_01.x;
    const float e4_1 = u4_1 - d4_01.y;
    const float e4_2 = u4_2 - d4_23.x;
    const float e4_3 = u4_3 - d4_23.y;
    float mse4 = fmaf(e4_0, e4_0, fmaf(e4_1, e4_1, fmaf(e4_2, e4_2, e4_3 * e4_3)));

    mse6 += __shfl_xor_sync(0xffffffffu, mse6, 1);
    mse6 += __shfl_xor_sync(0xffffffffu, mse6, 2);
    mse4 += __shfl_xor_sync(0xffffffffu, mse4, 1);
    mse4 += __shfl_xor_sync(0xffffffffu, mse4, 2);

    const bool pick4 = (sf6 == 0 && sf4 != 0) || ((s4 * s4 * mse4) < (s6 * s6 * mse6));
    out_sf = pick4 ? sf4 : sf6;
    out_q01 = pick4 ? q4_01 : q6_01;
    out_q23 = pick4 ? q4_23 : q6_23;
}

__device__ __forceinline__ void es_nvfp4_quant4_warp(
    float x0, float x1, float x2, float x3,
    float global_scale,
    int use_4over6,
    uint8_t& out_sf,
    uint8_t& out_q01,
    uint8_t& out_q23)
{
    const float amax_raw = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    es_nvfp4_quant4_warp_raw(x0, x1, x2, x3, amax_raw, global_scale, use_4over6, out_sf, out_q01, out_q23);
}

__device__ __forceinline__ void es_nvfp4_quant4_warp_h2(
    half2 x01, half2 x23,
    float global_scale,
    int use_4over6,
    uint8_t& out_sf,
    uint8_t& out_q01,
    uint8_t& out_q23)
{
    const half2 ax = __hmax2(__habs2(x01), __habs2(x23));
    const float amax_raw = fmaxf(__low2float(ax), __high2float(ax));
    const float2 lo = __half22float2(x01);
    const float2 hi = __half22float2(x23);
    es_nvfp4_quant4_warp_raw(lo.x, lo.y, hi.x, hi.y, amax_raw, global_scale, use_4over6, out_sf, out_q01, out_q23);
}

// Single-thread 16-element NVFP4 micro-block quantizer with optional 4/6 scaling.
__device__ __forceinline__ void es_nvfp4_quant16_thread(
    const float x[16],
    float global_scale,
    int use_4over6,
    uint8_t& out_sf,
    uint8_t out_q[8])
{
    float y[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        y[i] = x[i] * global_scale;
        amax = fmaxf(amax, fabsf(y[i]));
    }

    if (!use_4over6) {
        const uint8_t sf6 = es_nvfp4_f32_to_ue4m3(es_fdiv6_rn_fast(amax));
        const float s6 = es_nvfp4_ue4m3_to_f32(sf6);
        const float inv6 = (s6 > 0.0f) ? __frcp_rn(s6) : 0.0f;
        out_sf = sf6;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out_q[i] = es_nvfp4_quant_e2m1x2(y[2 * i] * inv6, y[2 * i + 1] * inv6);
        }
        return;
    }

    uint8_t sf6 = 0, sf4 = 0;
    float s6 = 0.0f, s4 = 0.0f;
    es_nvfp4_f32x2_to_ue4m3x2(es_fdiv6_rn_fast(amax), amax * (1.0f / 4.0f), sf6, sf4, s6, s4);
    const float inv6 = (s6 > 0.0f) ? __frcp_rn(s6) : 0.0f;
    const float inv4 = (s4 > 0.0f) ? __frcp_rn(s4) : 0.0f;

    uint8_t q6[8];
    uint8_t q4[8];
    float mse6 = 0.0f;
    float mse4 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float u6a = y[2 * i] * inv6;
        const float u6b = y[2 * i + 1] * inv6;
        const float u4a = y[2 * i] * inv4;
        const float u4b = y[2 * i + 1] * inv4;
        q6[i] = es_nvfp4_quant_e2m1x2(u6a, u6b);
        q4[i] = es_nvfp4_quant_e2m1x2(u4a, u4b);
        const float2 d6 = es_nvfp4_dequant_e2m1x2(q6[i]);
        const float2 d4 = es_nvfp4_dequant_e2m1x2(q4[i]);
        const float r6a = u6a - d6.x;
        const float r6b = u6b - d6.y;
        const float r4a = u4a - d4.x;
        const float r4b = u4b - d4.y;
        mse6 = fmaf(r6a, r6a, fmaf(r6b, r6b, mse6));
        mse4 = fmaf(r4a, r4a, fmaf(r4b, r4b, mse4));
    }

    const bool pick4 = (sf6 == 0 && sf4 != 0) || ((s4 * s4 * mse4) < (s6 * s6 * mse6));
    out_sf = pick4 ? sf4 : sf6;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_q[i] = pick4 ? q4[i] : q6[i];
}

// Single-thread register-only 16-element NVFP4 quantizer with adaptive 4/6 scale
// selection for KV cache pages (100% wire-compatible with FP8 E4M3 scales + E2M1 nibbles).
__device__ __forceinline__ void es_nvfp4_quant16_4over6(
    const float x[16],
    float amax,
    int use_4over6,
    __nv_fp8_e4m3& out_scale,
    uint8_t out_packed[8])
{
    const __nv_fp8_e4m3 sf6 = __nv_fp8_e4m3(fminf(es_fdiv6_rn_fast(amax), 448.0f));
    const float s6 = (float)sf6;
    const float inv6 = (s6 > 0.0f) ? (1.0f / s6) : 0.0f;

    if (!use_4over6) {
        out_scale = sf6;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            out_packed[b] = es_nvfp4_quant_e2m1x2(x[2 * b] * inv6, x[2 * b + 1] * inv6);
        }
        return;
    }

    const __nv_fp8_e4m3 sf4 = __nv_fp8_e4m3(fminf(amax * (1.0f / 4.0f), 448.0f));
    const float s4 = (float)sf4;
    const float inv4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;

    uint8_t q6[8];
    uint8_t q4[8];
    float mse6 = 0.0f;
    float mse4 = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float u6a = x[2 * b] * inv6;
        const float u6b = x[2 * b + 1] * inv6;
        const float u4a = x[2 * b] * inv4;
        const float u4b = x[2 * b + 1] * inv4;
        q6[b] = es_nvfp4_quant_e2m1x2(u6a, u6b);
        q4[b] = es_nvfp4_quant_e2m1x2(u4a, u4b);
        const float2 d6 = es_nvfp4_dequant_e2m1x2(q6[b]);
        const float2 d4 = es_nvfp4_dequant_e2m1x2(q4[b]);
        const float r6a = u6a - d6.x;
        const float r6b = u6b - d6.y;
        const float r4a = u4a - d4.x;
        const float r4b = u4b - d4.y;
        mse6 = fmaf(r6a, r6a, fmaf(r6b, r6b, mse6));
        mse4 = fmaf(r4a, r4a, fmaf(r4b, r4b, mse4));
    }

    const bool pick4 = (s6 == 0.0f && s4 > 0.0f) || ((s4 * s4 * mse4) < (s6 * s6 * mse6));
    out_scale = pick4 ? sf4 : sf6;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        out_packed[b] = pick4 ? q4[b] : q6[b];
    }
}

}  // namespace es_internal
