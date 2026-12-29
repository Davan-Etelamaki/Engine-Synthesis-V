#pragma once

#include "gdn/core/gdn_common.cuh"
#include "common/es_pdl.cuh"
#include <cuda_fp8.h>

namespace gdn_i8_internal {

constexpr int GDN_I8_GROUP = 64;     // 64 cols per FP32 scale -> 17 KB/head vs 32 KB FP16
constexpr int GDN_I8_V_TILE = 64;    // 1 quantization group per CTA (2 CTAs/head at dv=128)
constexpr int GDN_I8_V_VEC8 = 8;     // 8 threads x 8 int8s = 64 cols (8B uint2 coalesced)
constexpr int GDN_I8_K_THREADS = 32; // 8 x 32 = 256 threads (8 warps)
constexpr int GDN_I8_K_PER_THREAD = GDN_MAX_D / GDN_I8_K_THREADS; // 4 rows x 8 cols = 32 floats
constexpr int GDN_I8_NUM_WARPS = (GDN_I8_V_VEC8 * GDN_I8_K_THREADS) / 32; // 8 warps
constexpr int GDN_I8_QK_DONE_CAP = 1024;
constexpr int GDN_I8_V32_TILE = 32;
constexpr int GDN_I8_V32_VEC8 = 4;
constexpr int GDN_I8_V32_NUM_WARPS = (GDN_I8_V32_VEC8 * GDN_I8_K_THREADS) / 32; // 4 warps (128 threads)
constexpr int GDN_I8_V32_PAIR_CAP = 1024;
constexpr int GDN_I8_VHEAD_DONE_CAP = 512;
constexpr float GDN_I8_HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)



__device__ __forceinline__ void i8_store_cs_u2(void* ptr, uint2 pkt) {
    asm volatile(
        "st.global.cs.v2.u32 [%0], {%1, %2};"
        :: "l"(ptr), "r"(pkt.x), "r"(pkt.y)
        : "memory");
}

__device__ __forceinline__ void i8_store_cs_u32(void* ptr, uint32_t v) {
    asm volatile(
        "st.global.cs.u32 [%0], %1;"
        :: "l"(ptr), "r"(v)
        : "memory");
}

__device__ __forceinline__ void i8_shuffle_had_f4x32(
    float& h0, float& h1, float& h2, float& h3, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float sign = (lane_id & i) ? -1.0f : 1.0f;
        h0 = fmaf(sign, h0, __shfl_xor_sync(0xFFFFFFFFu, h0, i));
        h1 = fmaf(sign, h1, __shfl_xor_sync(0xFFFFFFFFu, h1, i));
        h2 = fmaf(sign, h2, __shfl_xor_sync(0xFFFFFFFFu, h2, i));
        h3 = fmaf(sign, h3, __shfl_xor_sync(0xFFFFFFFFu, h3, i));
    }
}

__device__ __forceinline__ void i8_store_out8(
    half* dst, const float o[8], int j_base, int v_dim)
{
    if (j_base + 7 < v_dim && (((uintptr_t)dst & 7u) == 0u)) {
        half2 h0 = __floats2half2_rn(o[0], o[1]);
        half2 h1 = __floats2half2_rn(o[2], o[3]);
        half2 h2 = __floats2half2_rn(o[4], o[5]);
        half2 h3 = __floats2half2_rn(o[6], o[7]);
        uint2 p0, p1;
        p0.x = *reinterpret_cast<const uint32_t*>(&h0);
        p0.y = *reinterpret_cast<const uint32_t*>(&h1);
        p1.x = *reinterpret_cast<const uint32_t*>(&h2);
        p1.y = *reinterpret_cast<const uint32_t*>(&h3);
        reinterpret_cast<uint2*>(dst)[0] = p0;
        reinterpret_cast<uint2*>(dst)[1] = p1;
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (j_base + c < v_dim) dst[c] = __float2half(o[c]);
        }
    }
}

__device__ __forceinline__ float i8_fast_expf(float x) {
    constexpr float LOG2E = 1.4426950408889634f;
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * LOG2E));
    return r;
}

// Upper-half 4-way butterfly reduction across offsets 16 and 8 (3 shuffles vs 8).
// Lane with (lane >> 3) == c receives sum over {lane, lane^8, lane^16, lane^24} of v_c.
__device__ __forceinline__ float gdn_i8_warp_sum4_hi(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    return (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
}

__device__ __forceinline__ void i8_load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

__device__ __forceinline__ void i8_store_conv4_h2(half* ptr, half2 h0, half2 h1) {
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

__device__ __forceinline__ float i8_conv4_shift_dot_f32(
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

__device__ __forceinline__ uint32_t pack_4xi8_rn(
    float v0, float v1, float v2, float v3, float inv_sc)
{
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_sc)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_sc)));
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

// Quantize 8 floats into 8x int8 (uint2) + 8x signed 4-bit residual [-7..+7] (uint32_t).
// Each 4-bit nibble uses two's complement (0 -> 0) scaled by 0.5 * step_i8 / 7.0f = sc / 14.0f.
__device__ __forceinline__ void pack_8xi8_ef4_rn(
    const float v[8], float sc, float inv_sc, float inv_err_sc,
    uint2& out_i8, uint32_t& out_err_i4)
{
    int q8[8];
    uint32_t epkt = 0u;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int q = max(-127, min(127, __float2int_rn(v[c] * inv_sc)));
        q8[c] = q;
        float r = v[c] - static_cast<float>(q) * sc;
        int e = max(-7, min(7, __float2int_rn(r * inv_err_sc)));
        epkt |= (static_cast<uint32_t>(e) & 0xFu) << (c * 4);
    }
    out_i8.x = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[0]))))
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[1]))) << 8)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[2]))) << 16)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[3]))) << 24);
    out_i8.y = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[4]))))
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[5]))) << 8)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[6]))) << 16)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q8[7]))) << 24);
    out_err_i4 = epkt;
}

__device__ __forceinline__ int decode_s4_nibble(uint32_t epkt, int idx) {
    return static_cast<int32_t>(epkt << (28 - idx * 4)) >> 28;
}

__device__ __forceinline__ void unpack_8xi8_ef4(
    uint2 pkt, uint32_t epkt, float sc, float out_v[8])
{
    const float sc_err = sc * (1.0f / 14.0f);
    out_v[0] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 0)), sc_err,
                    static_cast<float>(static_cast<int8_t>(pkt.x & 0xFFu)) * sc);
    out_v[1] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 1)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.x >> 8) & 0xFFu)) * sc);
    out_v[2] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 2)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.x >> 16) & 0xFFu)) * sc);
    out_v[3] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 3)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.x >> 24) & 0xFFu)) * sc);
    out_v[4] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 4)), sc_err,
                    static_cast<float>(static_cast<int8_t>(pkt.y & 0xFFu)) * sc);
    out_v[5] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 5)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.y >> 8) & 0xFFu)) * sc);
    out_v[6] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 6)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.y >> 16) & 0xFFu)) * sc);
    out_v[7] = fmaf(static_cast<float>(decode_s4_nibble(epkt, 7)), sc_err,
                    static_cast<float>(static_cast<int8_t>((pkt.y >> 24) & 0xFFu)) * sc);
}

cudaError_t launch_i8_qk_conv_update(
    const half* qkv,
    const half* src_conv,
    half* dst_conv,
    const int32_t* d_slots,
    int32_t bsz,
    int32_t seqlen,
    int32_t k_heads,
    int32_t k_dim,
    int32_t v_heads,
    int32_t v_dim,
    int64_t conv_per_ls,
    int32_t slots,
    int32_t layer_idx,
    cudaStream_t cu_stream);

cudaError_t launch_i8_commit(
    half* base_conv,
    int8_t* base_ssm_i8,
    float* base_ssm_scales,
    uint8_t* base_ssm_err_i4,
    const half* stage_conv,
    const int8_t* stage_ssm_i8,
    const float* stage_ssm_scales,
    const uint8_t* stage_ssm_err_i4,
    const int32_t* d_slots,
    int32_t bsz,
    int32_t slots,
    int32_t num_gdn_layers,
    int64_t conv_per_ls,
    int64_t ssm_per_ls,
    int64_t scale_per_ls,
    int64_t err_per_ls,
    cudaStream_t cu_stream);

cudaError_t launch_i8_step_v64(
    int qk_mode,
    bool use_ef4,
    bool fused_norm_had,
    const half* qkv,
    const half* conv_w,
    const half* conv_b,
    const half* src_conv,
    const int8_t* src_ssm_i8,
    const float* src_ssm_scales,
    const uint8_t* src_ssm_err_i4,
    half* dst_conv,
    int8_t* dst_ssm_i8,
    float* dst_ssm_scales,
    uint8_t* dst_ssm_err_i4,
    const half* a_proj,
    const half* b_proj,
    const float* A_log,
    const float* dt_bias,
    const int32_t* d_slots,
    half* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t k_heads,
    int32_t k_dim,
    int32_t v_heads,
    int32_t v_dim,
    int32_t group_factor,
    int64_t conv_per_ls,
    int64_t ssm_per_ls,
    int64_t scale_per_ls,
    int64_t err_per_ls,
    int32_t slots,
    int32_t layer_idx,
    const half* z_f16,
    const half* norm_w_f16,
    const half* suh_f16,
    half* out_had,
    float norm_eps,
    int32_t is_sigmoid,
    cudaStream_t cu_stream);

cudaError_t launch_i8_step_v32(
    int qk_mode,
    bool use_ef4,
    bool fused_norm_had,
    const half* qkv,
    const half* conv_w,
    const half* conv_b,
    const half* src_conv,
    const int8_t* src_ssm_i8,
    const float* src_ssm_scales,
    const uint8_t* src_ssm_err_i4,
    half* dst_conv,
    int8_t* dst_ssm_i8,
    float* dst_ssm_scales,
    uint8_t* dst_ssm_err_i4,
    const half* a_proj,
    const half* b_proj,
    const float* A_log,
    const float* dt_bias,
    const int32_t* d_slots,
    half* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t k_heads,
    int32_t k_dim,
    int32_t v_heads,
    int32_t v_dim,
    int32_t group_factor,
    int64_t conv_per_ls,
    int64_t ssm_per_ls,
    int64_t scale_per_ls,
    int64_t err_per_ls,
    int32_t slots,
    int32_t layer_idx,
    const half* z_f16,
    const half* norm_w_f16,
    const half* suh_f16,
    half* out_had,
    float norm_eps,
    int32_t is_sigmoid,
    cudaStream_t cu_stream);

}  // namespace gdn_i8_internal
