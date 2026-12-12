#include "es_kernels/common.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__global__ __launch_bounds__(256) void cast_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    half* __restrict__ dst_f16,
    int64_t n,
    int32_t vec8_ok)
{
    int64_t tid = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    if (vec8_ok) {
        int64_t n8 = n >> 3;
        const uint4* src8 = reinterpret_cast<const uint4*>(src_bf16);
        uint4* dst8 = reinterpret_cast<uint4*>(dst_f16);
        for (int64_t i = tid; i < n8; i += stride) {
            uint4 in = src8[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&in.w));
            half2 h0 = __float22half2_rn(f0);
            half2 h1 = __float22half2_rn(f1);
            half2 h2 = __float22half2_rn(f2);
            half2 h3 = __float22half2_rn(f3);
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&h0);
            out.y = *reinterpret_cast<const uint32_t*>(&h1);
            out.z = *reinterpret_cast<const uint32_t*>(&h2);
            out.w = *reinterpret_cast<const uint32_t*>(&h3);
            dst8[i] = out;
        }
        int64_t tail_base = n8 << 3;
        if (tid < (n - tail_base)) {
            int64_t idx = tail_base + tid;
            dst_f16[idx] = __float2half_rn(__bfloat162float(src_bf16[idx]));
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            dst_f16[i] = __float2half_rn(__bfloat162float(src_bf16[i]));
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_cast_bf16_to_f16(
    const void* src_bf16, void* dst_f16, int64_t n, es_stream_t stream)
{
    if (!src_bf16 || !dst_f16 || n < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (n == 0) return ES_OK;
    int32_t vec8_ok = (((reinterpret_cast<uintptr_t>(src_bf16) & 15) == 0) &&
                       ((reinterpret_cast<uintptr_t>(dst_f16) & 15) == 0)) ? 1 : 0;
    int64_t work = vec8_ok ? ((n + 7) >> 3) : n;
    int64_t blocks64 = (work + 255) / 256;
    if (blocks64 < 1) blocks64 = 1;
    if (blocks64 > 65535) blocks64 = 65535;
    cast_bf16_to_f16_kernel<<<(unsigned)blocks64, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, (half*)dst_f16, n, vec8_ok);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
