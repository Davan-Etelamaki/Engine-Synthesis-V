#pragma once

#include "gdn/core/gdn_common.cuh"
#include "common/es_pdl.cuh"

namespace gdn_dl_internal {

constexpr int DL_V_TILE       = 32;
constexpr int DL_V_VEC4       = 8;  // 8 threads x 4 cols = 32 v-cols per CTA
constexpr int DL_K_THREADS    = 32;
constexpr int DL_K_PER_THREAD = GDN_MAX_D / DL_K_THREADS;  // 4 rows/thread
constexpr int DL_NUM_WARPS    = (DL_V_VEC4 * DL_K_THREADS) / 32;  // 8 warps
constexpr int DL_MAX_SEQLEN   = 16;
constexpr int DL_QK_DONE_CAP  = 1024;
constexpr int DL_CHAIN_MAX_SLOTS = 64;
constexpr int DL_CHAIN_MAX_W = 256;
constexpr int DL_VHEAD_DONE_CAP = 512;
constexpr float DL_HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)


__device__ __forceinline__ void dl_shuffle_had_f4x32(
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

__device__ __forceinline__ float dl_silu_f(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float dl_sigmoid_f(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float dl_fast_expf(float x) {
    constexpr float LOG2E = 1.4426950408889634f;
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * LOG2E));
    return r;
}

// Non-finite contract for exp(g_end - g_j) and exp(g):
// - Finite inputs with finite difference/value return true dl_fast_expf (no 1.0 or [-104, 0] clamps).
// - Any NaN input, non-finite difference, or +Inf returns qNaN (0x7fc00000).
// - g_end == -Inf (or g == -Inf) returns 0.0f for complete cumulative decay reset.
__device__ __forceinline__ float dl_safe_exp_diff(float g_end, float g_j) {
    if (isnan(g_end) || isnan(g_j)) return __int_as_float(0x7fc00000);
    if (!isfinite(g_end) || !isfinite(g_j)) {
        return (isinf(g_end) && g_end < 0.0f) ? 0.0f : __int_as_float(0x7fc00000);
    }
    const float d = g_end - g_j;
    if (!isfinite(d)) return __int_as_float(0x7fc00000);
    return dl_fast_expf(d);
}

__device__ __forceinline__ float dl_safe_exp_decay(float g) {
    if (isnan(g)) return __int_as_float(0x7fc00000);
    if (isinf(g)) return (g < 0.0f) ? 0.0f : __int_as_float(0x7fc00000);
    return dl_fast_expf(g);
}

__device__ __forceinline__ float dl_safe_g_step(float a_log_v, float a_in, float dt_bias_v) {
    const float sp_in = a_in + dt_bias_v;
    if (!isfinite(a_log_v) || !isfinite(sp_in)) return __int_as_float(0x7fc00000);
    const float sp = softplus_f(sp_in);
    if (!isfinite(sp)) return __int_as_float(0x7fc00000);
    const float g = -dl_fast_expf(a_log_v) * sp;
    if (!isfinite(g)) return __int_as_float(0x7fc00000);
    return g;
}

__device__ __forceinline__ void dl_load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

__device__ __forceinline__ void dl_store_conv4_h2(half* ptr, half2 h0, half2 h1) {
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

__device__ __forceinline__ float dl_conv4_dot_f32(
    half2 c0, half2 c1, half2 w0, half2 w1, float bias)
{
    float2 fc0 = __half22float2(c0);
    float2 fc1 = __half22float2(c1);
    float2 fw0 = __half22float2(w0);
    float2 fw1 = __half22float2(w1);
    return ((fc0.x * fw0.x + fc0.y * fw0.y) + (fc1.x * fw1.x + fc1.y * fw1.y)) + bias;
}

__device__ __forceinline__ float dl_conv4_shift_dot_f32(
    half2& c0, half2& c1, half2 w0, half2 w1, half x_new, float bias)
{
    c0 = __halves2half2(__high2half(c0), __low2half(c1));
    c1 = __halves2half2(__high2half(c1), x_new);
    return dl_conv4_dot_f32(c0, c1, w0, w1, bias);
}

// Reconstructs causal K=4 conv window for a TreeWY node t from initial window
// (init0, init1) and up to 3 tree ancestors p1, p2, p3 in [0, t-1] (or -1).
__device__ __forceinline__ void dl_build_tree_conv4(
    half2 init0, half2 init1,
    const half* qkv_b, int width, int ch,
    int t, int p1, int p2, int p3,
    half2& out0, half2& out1)
{
    half xt = qkv_b[(int64_t)t * width + ch];
    if (p1 < 0) {
        out0 = __halves2half2(__high2half(init0), __low2half(init1));
        out1 = __halves2half2(__high2half(init1), xt);
    } else if (p2 < 0) {
        half x1 = qkv_b[(int64_t)p1 * width + ch];
        out0 = init1;
        out1 = __halves2half2(x1, xt);
    } else if (p3 < 0) {
        half x1 = qkv_b[(int64_t)p1 * width + ch];
        half x2 = qkv_b[(int64_t)p2 * width + ch];
        out0 = __halves2half2(__high2half(init1), x2);
        out1 = __halves2half2(x1, xt);
    } else {
        half x1 = qkv_b[(int64_t)p1 * width + ch];
        half x2 = qkv_b[(int64_t)p2 * width + ch];
        half x3 = qkv_b[(int64_t)p3 * width + ch];
        out0 = __halves2half2(x3, x2);
        out1 = __halves2half2(x1, xt);
    }
}

template <typename SsmT>
__device__ __forceinline__ void dl_load_ssm4(const SsmT* ptr, float out[4]);

template <>
__device__ __forceinline__ void dl_load_ssm4<float>(const float* ptr, float out[4]) {
    float4 v = *reinterpret_cast<const float4*>(ptr);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

template <>
__device__ __forceinline__ void dl_load_ssm4<half>(const half* ptr, float out[4]) {
    uint2 pkt = *reinterpret_cast<const uint2*>(ptr);
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
}

template <typename SsmT>
__device__ __forceinline__ float dl_load_ssm1(const SsmT* ptr);

template <>
__device__ __forceinline__ float dl_load_ssm1<float>(const float* ptr) { return *ptr; }

template <>
__device__ __forceinline__ float dl_load_ssm1<half>(const half* ptr) { return __half2float(*ptr); }

template <typename SsmT>
__device__ __forceinline__ void dl_store_ssm4(SsmT* ptr, const float in[4]);

template <>
__device__ __forceinline__ void dl_store_ssm4<float>(float* ptr, const float in[4]) {
    *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
}

template <>
__device__ __forceinline__ void dl_store_ssm4<half>(half* ptr, const float in[4]) {
    half2 h0 = __floats2half2_rn(in[0], in[1]);
    half2 h1 = __floats2half2_rn(in[2], in[3]);
    uint2 pkt;
    pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
    pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(ptr) = pkt;
}

template <typename SsmT>
__device__ __forceinline__ void dl_store_ssm1(SsmT* ptr, float v);

template <>
__device__ __forceinline__ void dl_store_ssm1<float>(float* ptr, float v) { *ptr = v; }

template <>
__device__ __forceinline__ void dl_store_ssm1<half>(half* ptr, float v) { *ptr = __float2half_rn(v); }



es_status_t launch_deltalog_step_dispatch(
    bool ssm_is_f16, bool fused_norm_had,
    const void* qkv, const void* a_proj, const void* b_proj,
    const void* conv_w, const void* conv_b,
    const void* a_log, const void* dt_bias,
    void* base_conv_state, const void* base_ssm_state,
    void* conv_ring, void* deltalog_k, void* deltalog_delta, void* deltalog_g,
    const int32_t* d_log_len, const int32_t* d_slots, const int32_t* d_parent_idx,
    void* out,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16,
    void* out_had, float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t max_slots, int32_t window_w, int32_t layer_idx,
    es_stream_t stream, const char* tag);

es_status_t launch_deltalog_flush_all_dispatch(
    bool ssm_is_f16,
    void* base_conv_state, void* base_ssm_state,
    const void* conv_ring, const void* deltalog_k,
    const void* deltalog_delta, const void* deltalog_g,
    int32_t* d_log_len, int32_t target_slot,
    int32_t max_slots, int32_t num_gdn_layers,
    int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t window_w, es_stream_t stream, const char* tag);

}  // namespace gdn_dl_internal
