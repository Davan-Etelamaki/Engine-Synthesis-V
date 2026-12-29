#pragma once

#include "gemv/dense_nvfp4/gemv_common.cuh"
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <dlfcn.h>
#include <mutex>
#include <stdlib.h>

namespace gemv_prefill_internal {

__device__ __forceinline__ float exl3_row_absmax_f16(
    const half* __restrict__ row_in, int32_t k_dim, int tid, bool aligned8)
{
    float local_max = 0.0f;
    if (aligned8) {
        const int n8 = k_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(row_in);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        half2 hmax = __float2half2_rn(0.0f);
        for (int i = tid; i < n8; i += 256) {
            uint4 q = __ldcs(x4 + i);
            half2 m0 = __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.x)),
                               __habs2(*reinterpret_cast<const half2*>(&q.y)));
            half2 m1 = __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.z)),
                               __habs2(*reinterpret_cast<const half2*>(&q.w)));
            hmax = __hmax2(hmax, __hmax2(m0, m1));
        }
        float2 mf = __half22float2(hmax);
        local_max = fmaxf(mf.x, mf.y);
#else
        for (int i = tid; i < n8; i += 256) {
            uint4 q = __ldcs(x4 + i);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
            float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
            local_max = fmaxf(local_max, fmaxf(m0, m1));
        }
#endif
    } else {
        for (int c = tid; c < k_dim; c += 256) {
            local_max = fmaxf(local_max, fabsf(__half2float(row_in[c])));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    return local_max;
}


bool try_exl3_dense_prefill_fast_ext(
    int32_t bits,
    cudaStream_t stream,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    cudaError_t* out_err);


cudaError_t launch_exl3_reconstruct_bits_ext(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, half* W_f16, int32_t n_dim, int32_t bits, int32_t cb,
    int32_t nt_off, int32_t n_dim_out);

cudaError_t launch_exl3_reconstruct_i8_bits_ext(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, int8_t* W_i8, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    int32_t nt_off);

}  // namespace gemv_prefill_internal
