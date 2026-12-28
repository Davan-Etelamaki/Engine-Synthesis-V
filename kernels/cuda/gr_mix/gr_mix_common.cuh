#pragma once

#include "common/es_pdl.cuh"
#include "common/es_stream_scratch.cuh"
#include "es_kernels/gr_mix.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <math.h>
#include <mutex>
#include <stdint.h>
#include <stdlib.h>

constexpr int GR_DECODE_MAX_K = 16384;
constexpr int GR_DECODE_MAX_M = 2048;
constexpr int GR_DECODE_SPLIT_K = 4;
constexpr int GR_INT8_SPLIT_K = 4;
constexpr int GR_SMALL_MAX_ROWS = 15;
constexpr int GR_DECODE_MAX_GROUPS = GR_DECODE_MAX_K / 128;
constexpr int GR_DECODE_MAX_HC = 64;

struct GrStaticBufs {
    half* norm_s_f16;
    float* down_partials;
    half* t_f16;
    float* inject_f32;
    int* splitk_done;
    int8_t* norm_s_i8;
    half* norm_s_sc;
};

struct GrPrefillPrenormState {
    half* buf = nullptr;
    size_t cap = 0;
    bool valid = false;
    bool post_valid = false;
    const float* streams_f32 = nullptr;
    const void* hc_norm_w = nullptr;
    const void* inject_w = nullptr;
    const float* post_out = nullptr;
    int32_t rows = 0;
    int32_t hidden_dim = 0;
    int32_t hc_mult = 0;
    float rms_eps = 0.0f;
    cudaStream_t stream = nullptr;
};

struct GrWorkspace {
    std::mutex mu;
    cublasHandle_t cublas = nullptr;
    void* dev_buf = nullptr;
    size_t dev_cap = 0;
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    GrPrefillPrenormState prenorm;
};

GrStaticBufs get_gr_static_bufs(cudaStream_t stream);
bool gr_prewarm_verify16_scratch(cudaStream_t stream);
GrWorkspace* gr_workspace(cudaStream_t stream);
inline bool gr_device_supports_pdl() { return es_internal::device_supports_pdl(); }
bool gr_stream_is_capturing(cudaStream_t stream);
void* gr_ensure_workspace_locked(GrWorkspace& ws, size_t need_bytes, cudaStream_t stream);
cublasHandle_t gr_ensure_cublas_locked(GrWorkspace& ws, cudaStream_t stream);

inline size_t gr_align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

template <typename KernelFunc, typename... Args>
inline cudaError_t launch_kernel_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args)
{
    return es_internal::launch_kernel_pdl(kernel, grid, block, smem_bytes, stream, args...);
}

__device__ __forceinline__ void gr_pdl_wait() {
    es_internal::es_pdl_wait();
}

__device__ __forceinline__ void gr_pdl_trigger() {
    es_internal::es_pdl_trigger_block();
}

__device__ __forceinline__ void gr_pdl_trigger_warp() {
    es_internal::es_pdl_trigger_warp();
}

__device__ __forceinline__ float gr_flush_hfma2_4(half2& a0, half2& a1, half2& a2, half2& a3) {
    float2 f0 = __half22float2(a0);
    float2 f1 = __half22float2(a1);
    float2 f2 = __half22float2(a2);
    float2 f3 = __half22float2(a3);
    a0 = __float2half2_rn(0.0f);
    a1 = __float2half2_rn(0.0f);
    a2 = __float2half2_rn(0.0f);
    a3 = __float2half2_rn(0.0f);
    return (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
}

__device__ __forceinline__ float gr_block_sum(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
    }
    if (lane == 0) sh_warps[warp_id] = val;
    __syncthreads();
    float t = (lane < num_warps) ? sh_warps[lane] : 0.0f;
    for (int m = 16; m > 0; m >>= 1) {
        t += __shfl_xor_sync(0xFFFFFFFFu, t, m);
    }
    __syncthreads();
    return t;
}

__device__ __forceinline__ float gr_warp_sum(float v) {
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    }
    return v;
}

__device__ __forceinline__ float gr_subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float gr_warp_max(float v) {
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    }
    return v;
}

__device__ __forceinline__ half gr_ldg_half(const half* ptr) {
    return __ldg(ptr);
}

__device__ __forceinline__ int8_t gr_quant1_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    return (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
}

__device__ __forceinline__ uint32_t gr_quant4_i8(
    float v0, float v1, float v2, float v3, float inv_scale)
{
    uint32_t b0 = (uint8_t)gr_quant1_i8(v0, inv_scale);
    uint32_t b1 = (uint8_t)gr_quant1_i8(v1, inv_scale);
    uint32_t b2 = (uint8_t)gr_quant1_i8(v2, inv_scale);
    uint32_t b3 = (uint8_t)gr_quant1_i8(v3, inv_scale);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ float4 load_half4_as_float4(const half* p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

__device__ __forceinline__ void gr_compute_rmr(
    const float* __restrict__ s_row,
    float* __restrict__ sh_rmr,
    float* __restrict__ sh_warps,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps)
{
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;
    bool vec4_ok = ((hidden_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0);
    int vec4_n = hidden_dim >> 2;

    if (num_warps >= hc_mult) {
        if (warp_id < hc_mult) {
            const float* sh_ptr = s_row + (int64_t)warp_id * hidden_dim;
            float sq = 0.0f;
            if (vec4_ok) {
                const float4* sh4 = reinterpret_cast<const float4*>(sh_ptr);
                for (int i = lane; i < vec4_n; i += 32) {
                    float4 v = sh4[i];
                    sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            } else {
                for (int d = lane; d < hidden_dim; d += 32) {
                    float v = sh_ptr[d];
                    sq += v * v;
                }
            }
            sq = gr_warp_sum(sq);
            if (lane == 0) sh_rmr[warp_id] = rsqrtf(sq / (float)hidden_dim + rms_eps);
        }
        __syncthreads();
        return;
    }

    for (int h = 0; h < hc_mult; ++h) {
        const float* sh_ptr = s_row + (int64_t)h * hidden_dim;
        float sq = 0.0f;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float v = sh_ptr[d];
            sq += v * v;
        }
        float total_sq = gr_block_sum(sq, sh_warps, num_warps);
        if (tid == 0) sh_rmr[h] = rsqrtf(total_sq / (float)hidden_dim + rms_eps);
        __syncthreads();
    }
}

// Cross-TU host launch helpers within gr_mix family
es_status_t gr_launch_norm_streams_to_f16(
    const float* streams_f32, const void* hc_norm_w, half* norm_s_f16,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, float rms_eps,
    cudaStream_t stream);

es_status_t gr_launch_decode_fast_path(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, float* t_out, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, cudaStream_t cu_stream);

es_status_t gr_launch_int8_decode_norm_general(
    const float* streams_f32, const void* hc_norm_w,
    half* norm_s_f16, int8_t* norm_s_i8, half* norm_s_sc,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, float rms_eps,
    int32_t k_pad, int32_t num_groups, bool use_pdl, cudaStream_t stream);

es_status_t gr_launch_int8_up_general(
    const int8_t* up_i8, const void* up_sc,
    const half* t_f16, const half* norm_s_f16,
    half* mixed_f16, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, cudaStream_t stream);

es_status_t gr_launch_int8_prefill_or_fallback(
    const float* streams_f32, const void* hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    cudaStream_t cu_stream);

es_status_t gr_launch_fp16_tc_fallback(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, float* dots_f32, float* rmr_buf,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    int32_t total_m, cudaStream_t cu_stream);

es_status_t gr_launch_fp16_small_fallback(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, float* dots_f32, float* rmr_buf,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    int32_t total_m, cudaStream_t cu_stream);

es_status_t gr_launch_fp16_single_block_fallback(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, int32_t rows, int32_t hidden_dim, int32_t hc_mult,
    int32_t lowrank, cudaStream_t cu_stream);
