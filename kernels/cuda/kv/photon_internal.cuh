#pragma once

// Shared internal constants and device reduction helpers for photon KV kernels.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace es_internal_photon {

constexpr float PHOTON_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float photon_ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

constexpr int32_t PHOTON_BLOCK_THREADS = 256;
constexpr int32_t PHOTON_NUM_WARPS = PHOTON_BLOCK_THREADS / 32;  // 8 warps
constexpr int32_t PHOTON_MAX_D_ITERS = 4;  // Supports head_dim <= 1024
constexpr int32_t PHOTON_DEFAULT_CHUNK_SIZE = 16;
constexpr int32_t PHOTON_SEL_MAX_PAGES = 8192;
constexpr float PHOTON_SCORE_BOUND = 1e30f;
constexpr float PHOTON_USED_SENTINEL = -3.402823466e+38f;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* sh_warp) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        sh_warp[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float w = (lane < num_warps) ? sh_warp[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) {
            sh_warp[0] = w;
        }
    }
    __syncthreads();
    return sh_warp[0];
}

__device__ __forceinline__ void block_reduce_sum2(
    float val_a,
    float val_b,
    float* sh_a,
    float* sh_b,
    float& out_a,
    float& out_b)
{
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    val_a = warp_reduce_sum(val_a);
    val_b = warp_reduce_sum(val_b);
    if (lane == 0) {
        sh_a[warp_id] = val_a;
        sh_b[warp_id] = val_b;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wa = (lane < num_warps) ? sh_a[lane] : 0.0f;
        float wb = (lane < num_warps) ? sh_b[lane] : 0.0f;
        wa = warp_reduce_sum(wa);
        wb = warp_reduce_sum(wb);
        if (lane == 0) {
            sh_a[0] = wa;
            sh_b[0] = wb;
        }
    }
    __syncthreads();
    out_a = sh_a[0];
    out_b = sh_b[0];
}

}  // namespace es_internal_photon
