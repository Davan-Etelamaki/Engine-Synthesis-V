#pragma once

#include "es_kernels/gemv.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace gemv_lr_internal {


// ============================================================================
// Common Device Primitives (sm_87 / sm_89 / sm_120a)
// ============================================================================

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
__device__ __forceinline__ float decode_e2m1_nib(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}
#endif

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
__device__ __forceinline__ uint8_t encode_e2m1_scalar(float v) {
    float av = fabsf(v);
    uint8_t idx = (uint8_t)((av > 0.25f) + (av >= 0.75f) + (av > 1.25f) + (av >= 1.75f) +
                            (av > 2.50f) + (av >= 3.50f) + (av > 5.00f));
    return (uint8_t)(idx | ((__float_as_uint(v) >> 28) & 8u));
}
#endif

__device__ __forceinline__ uint8_t encode_e2m1x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint16_t out_b = 0;
    asm("{ .reg .b8 __$t1; \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __$t1, %2, %1; \n"
        "  mov.b16 %0, {__$t1, 0}; }\n"
        : "=h"(out_b) : "f"(x0), "f"(x1));
    return (uint8_t)(out_b & 0xFFu);
#else
    return (uint8_t)(encode_e2m1_scalar(x0) | (uint8_t)(encode_e2m1_scalar(x1) << 4));
#endif
}

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
__device__ __forceinline__ float decode_ue4m3(uint8_t u) {
    const uint8_t mag = (uint8_t)(u & 0x7Fu);
    if (mag == 0x7Fu) return 0.0f;
    __nv_fp8_e4m3 f8;
    f8.__x = mag;
    return (float)f8;
}

__device__ __forceinline__ float decode_ue8m0(uint8_t u) {
    if (u == 0x00u) return ldexpf(1.0f, -127);
    if (u == 0xFFu) return __int_as_float(0x7fc00000);
    return __uint_as_float((uint32_t)u << 23);
}
#endif

__device__ __forceinline__ float warp_redux_max_nonneg(float v) {
    uint32_t bits = __float_as_uint(fmaxf(v, 0.0f));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    bits = __reduce_max_sync(0xffffffffu, bits);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(0xffffffffu, bits, off);
        bits = (o > bits) ? o : bits;
    }
#endif
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0;
    (void)c1;
    (void)c2;
    (void)c3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ uint32_t pack_half2_u32(half h0, half h1) {
    half2 h2 = __halves2half2(h0, h1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// ============================================================================
// 1. 3-Instruction Carry-Bit Ceiling UE8M0 Scale Extraction & Quantization
// ============================================================================

__device__ __forceinline__ void ue8m0_ceil_scale_from_amax(
    float amax,
    bool is_fp8,
    uint8_t& out_sf_exp,
    float& out_sf_inv)
{
    if (!(amax > 0.0f)) {
        out_sf_exp = is_fp8 ? 105u : 1u;
        out_sf_inv = __uint_as_float((254u - (uint32_t)out_sf_exp) << 23);
        return;
    }
    if (!isfinite(amax)) {
        // +Inf: cap UE8M0 at max finite exponent 0xFE (2^127) with true reciprocal
        // 2^-127 (0x00400000u) so +Inf * sf_inv never yields NaN.
        out_sf_exp = 0xFEu;
        out_sf_inv = __uint_as_float(0x00400000u);
        return;
    }
    const uint32_t kQuantMaxMantissa = (is_fp8 ? 0x60u : 0x40u) << 16;
    const uint32_t kQuantMaxExponent = is_fp8 ? 8u : 2u;
    const uint32_t kMinSFExponent    = is_fp8 ? 105u : 1u;

    const uint32_t amax_bits = __float_as_uint(amax) & 0x7FFFFFFFu;
    const uint32_t rounded_exp = (amax_bits + 0x007FFFFFu - kQuantMaxMantissa) >> 23;
    const uint32_t floor_exp = kMinSFExponent + kQuantMaxExponent;
    uint32_t sf_exp = ((rounded_exp > floor_exp) ? rounded_exp : floor_exp) - kQuantMaxExponent;
    if (sf_exp >= 0xFFu) sf_exp = 0xFEu;  // Strictly forbid 0xFF (NaN in UE8M0)

    out_sf_exp = (uint8_t)sf_exp;
    out_sf_inv = (sf_exp == 0xFEu)
        ? __uint_as_float(0x00400000u)
        : __uint_as_float((254u - sf_exp) << 23);
}

// Grid: (padded_rows, K / 32, 1), block: 32 (1 warp = 1 group of 32 elements).


__device__ __forceinline__ uint32_t exl3_extract_window16(
    const uint32_t* __restrict__ tile,
    int32_t tile_u32,
    int32_t end_bit)
{
    const int32_t total_bits = tile_u32 * 32;
    int32_t start_bit = end_bit - 16;
    if (start_bit < 0) start_bit += total_bits;
    const int32_t w0_idx = start_bit >> 5;
    const int32_t w1_idx = (w0_idx + 1 == tile_u32) ? 0 : (w0_idx + 1);
    const int32_t shift = start_bit & 31;
    const uint32_t hi = tile[w0_idx];
    const uint32_t lo = tile[w1_idx];
    const uint32_t aligned = __funnelshift_l(lo, hi, shift);
    return aligned >> 16;
}

}  // namespace gemv_lr_internal
