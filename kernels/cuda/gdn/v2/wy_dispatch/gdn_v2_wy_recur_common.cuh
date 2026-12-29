#pragma once

#include "gdn/core/gdn_common.cuh"
#include "common/es_pdl.cuh"

namespace gdn_wy_recur_internal {

constexpr int GDN_KH_STEPS       = 32;
constexpr int GDN_KH_V_TILE      = 32;
constexpr int GDN_KH_V_STAGE     = 40;   // covers 32 elems + up to 7-elem alignment prefix
constexpr int GDN_KH_NUM_WARPS   = 8;
constexpr int GDN_KH_V_PER_WARP  = GDN_KH_V_TILE / GDN_KH_NUM_WARPS; // 4 V-cols/warp
constexpr int GDN_KH_K_PER_LANE  = GDN_MAX_D / 32;                   // 4 K-rows/lane -> 16 floats/thread
constexpr int GDN_KH_QK_DONE_CAP = 1024;
constexpr float GDN_LOG2E        = 1.4426950408889634f;

__device__ __forceinline__ float gdn_ex2_approx(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}


__device__ __forceinline__ void gdn_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gdn_cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void gdn_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
}

__device__ __forceinline__ void gdn_pow2_scale_from_amax(
    float amax, float& scale_out, float& inv_scale_out)
{
    if (amax <= 0.0f) {
        scale_out = 1.0f;
        inv_scale_out = 0.0f;
        return;
    }
    uint32_t e_raw = (__float_as_uint(amax) >> 23) & 0xFFu;
    if (e_raw < 1u) e_raw = 1u;
    if (e_raw > 253u) e_raw = 253u;
    scale_out = __uint_as_float(e_raw << 23);
    inv_scale_out = __uint_as_float((254u - e_raw) << 23);
}

// Exact Ozaki (hi, lo) FP16 split for a pair of FP32 values (~22-bit mantissa).
__device__ __forceinline__ void gdn_ozaki_split_f16x2(
    float x0, float x1, half2& hi_out, half2& lo_out)
{
    hi_out = __floats2half2_rn(x0, x1);
    const float2 r = __half22float2(hi_out);
    lo_out = __floats2half2_rn(x0 - r.x, x1 - r.y);
}

// 2-pass split-product MMA (ah*bl then ah*bh, when A has no lo component).
__device__ __forceinline__ void gdn_mma2_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t bh0, uint32_t bh1,
    uint32_t bl0, uint32_t bl1)
{
    gdn_mma_m16n8k16_f32_f16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1, d0, d1, d2, d3);
    gdn_mma_m16n8k16_f32_f16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1, d0, d1, d2, d3);
}

constexpr size_t GDN_WY_S3_OZAKI_SMEM =
    sizeof(GdnWyStage3Smem) + sizeof(half) * GDN_MAX_D * GDN_SH_V64_STRIDE;

__device__ __forceinline__ void kh_load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

__device__ __forceinline__ void kh_store_conv4_h2(half* ptr, half2 h0, half2 h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&h0);
        raw.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(ptr) = raw;
    } else {
        ptr[0] = __low2half(h0);
        ptr[1] = __high2half(h0);
        ptr[2] = __low2half(h1);
        ptr[3] = __high2half(h1);
    }
}

__device__ __forceinline__ float kh_conv4_shift_dot_f32(
    half2& c0, half2& c1, half2 w0, half2 w1, half x_new, float bias)
{
    c0 = __halves2half2(__high2half(c0), __low2half(c1));
    c1 = __halves2half2(__high2half(c1), x_new);
    float2 fc0 = __half22float2(c0);
    float2 fc1 = __half22float2(c1);
    float2 fw0 = __half22float2(w0);
    float2 fw1 = __half22float2(w1);
    return ((fc0.x * fw0.x + fc0.y * fw0.y) + (fc1.x * fw1.x + fc1.y * fw1.y)) + bias;
}


}  // namespace gdn_wy_recur_internal
