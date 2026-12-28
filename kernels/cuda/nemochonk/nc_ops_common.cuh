// Shared stateless device and host inline helpers for NemoChonk residual, norm, and router kernels.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

namespace es_nc_ops {

__device__ __forceinline__ float nc_block_sum(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
    }
    if (lane == 0) {
        sh_warps[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, m);
        }
        if (lane == 0) {
            sh_warps[0] = t;
        }
    }
    __syncthreads();
    return sh_warps[0];
}

__device__ __forceinline__ float nc_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

inline bool nc_stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaError_t err = cudaStreamIsCapturing(stream, &st);
    if (err != cudaSuccess) {
        fprintf(stderr, "nc_stream_is_capturing: cudaStreamIsCapturing failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

__device__ __forceinline__ float nc_dot_f16_warp(
    const half* __restrict__ x_row,
    const half* __restrict__ g_row,
    int32_t hidden_dim,
    int32_t lane)
{
    float acc = 0.0f;
    if ((hidden_dim & 7) == 0 && ((((uintptr_t)x_row | (uintptr_t)g_row) & 15u) == 0)) {
        const uint4* x_v = reinterpret_cast<const uint4*>(x_row);
        const uint4* g_v = reinterpret_cast<const uint4*>(g_row);
        int32_t n_vec = hidden_dim >> 3;
        for (int32_t i = lane; i < n_vec; i += 32) {
            uint4 xv = __ldg(x_v + i);
            uint4 gv = __ldcs(g_v + i);
            float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
            float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gv.z));
            float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
            float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gv.w));
            acc = fmaf(x0.x, g0.x, acc);
            acc = fmaf(x0.y, g0.y, acc);
            acc = fmaf(x1.x, g1.x, acc);
            acc = fmaf(x1.y, g1.y, acc);
            acc = fmaf(x2.x, g2.x, acc);
            acc = fmaf(x2.y, g2.y, acc);
            acc = fmaf(x3.x, g3.x, acc);
            acc = fmaf(x3.y, g3.y, acc);
        }
    } else {
        for (int32_t k = lane; k < hidden_dim; k += 32) {
            acc = fmaf(__half2float(x_row[k]), __half2float(g_row[k]), acc);
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    return acc;
}

}  // namespace es_nc_ops
