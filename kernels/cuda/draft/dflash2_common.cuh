#pragma once

// Shared constants and device helpers for DFlash2 block-diffusion speculative drafting kernels.

#include "es_kernels/draft.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

constexpr int kDFlash2BlockThreads = 256;
constexpr int kDFlash2AttnThreads  = 128;
constexpr int kDFlash2MaxTopK      = 32;
constexpr int kDFlash2SelectChunks = 32;
constexpr int kDFlash2MaxHeadDim   = 256;
constexpr int kDFlash2MaxTreeBlock = 16;
constexpr int kDFlash2MaxTreeNodes = 15;
constexpr int kDFlash2MaxFrontier  = 64;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < NUM_WARPS) ? smem[lane] : -INFINITY;
        acc = warp_reduce_max(acc);
        if (lane == 0) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}
