#pragma once

#include "es_kernels/kv_attn.h"
#include "es_kernels/kv_cache.h"
#include "common/es_pdl.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ half2 decode_e2m1x2(uint8_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t out_pk = 0;
    uint16_t tmp = (uint16_t)byte_val;
    asm("{ .reg .b8 __$t1, __$tz; \n"
        "  mov.b16 {__$t1, __$tz}, %1; \n"
        "  cvt.rn.f16x2.e2m1x2 %0, __$t1; }\n"
        : "=r"(out_pk) : "h"(tmp));
    return *reinterpret_cast<const half2*>(&out_pk);
#else
    const uint32_t aa = 0x3E3C3800u;
    const uint32_t bb = 0x46444240u;
    uint32_t c = (uint32_t)byte_val;
    uint32_t s0 = c & 7u;
    uint32_t s1 = (c >> 4) & 7u;
    uint32_t d0, d1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d0) : "r"(aa), "r"(bb), "r"(s0));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(aa), "r"(bb), "r"(s1));
    uint32_t v1 = (d0 << 8) ^ ((c & 8u) << 12);
    uint32_t v2 = (d1 << 8) ^ ((c & 0x80u) << 8);
    uint32_t pk = (v1 & 0xFFFFu) | ((v2 & 0xFFFFu) << 16);
    return *reinterpret_cast<const half2*>(&pk);
#endif
}

__device__ __forceinline__ uint8_t quant_e2m1x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint16_t out_b = 0;
    asm("{ .reg .b8 __$t1; \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __$t1, %2, %1; \n"
        "  mov.b16 %0, {__$t1, 0}; }\n"
        : "=h"(out_b) : "f"(x0), "f"(x1));
    return (uint8_t)(out_b & 0xFFu);
#else
    auto q1 = [](float v) -> uint8_t {
        float av = fabsf(v);
        uint8_t idx = (av > 0.25f) + (av > 0.75f) + (av > 1.25f) + (av > 1.75f) +
                      (av > 2.50f) + (av > 3.50f) + (av > 5.00f);
        return idx | (v < 0.0f ? 8u : 0u);
    };
    return q1(x0) | (uint8_t)(q1(x1) << 4);
#endif
}

__device__ __forceinline__ float block_reduce_sum_warps(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    if (lane == 0) {
        sh_warps[warp_id] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp_id == 0) {
        total = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int mask = 16; mask > 0; mask >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, mask);
        }
        if (lane == 0) {
            sh_warps[0] = total;
        }
    }
    __syncthreads();
    return sh_warps[0];
}

static int sealkv_device_sm_count() {
    static std::atomic<int> cached[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 64;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
        sm = 64;
    }
    cached[dev].store(sm, std::memory_order_relaxed);
    return sm;
}

static inline bool sealkv_device_supports_pdl() {
    return es_internal::device_supports_pdl();
}

template <typename KernelFunc, typename... Args>
static inline cudaError_t sealkv_launch_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args)
{
    return es_internal::launch_kernel_pdl(kernel, grid, block, smem_bytes, stream, args...);
}

__device__ __forceinline__ void sealkv_pdl_wait() {
    es_internal::es_pdl_wait();
}

__device__ __forceinline__ void sealkv_pdl_trigger() {
    es_internal::es_pdl_trigger_block();
}

__device__ __forceinline__ uint4 decode_nvfp4_x8_k(uint32_t pk4, half2 ks_h2, uint4 km_u4) {
    const half2* km = reinterpret_cast<const half2*>(&km_u4);
    half2 h0 = __hfma2(decode_e2m1x2((uint8_t)(pk4 & 0xFFu)), ks_h2, km[0]);
    half2 h1 = __hfma2(decode_e2m1x2((uint8_t)((pk4 >> 8) & 0xFFu)), ks_h2, km[1]);
    half2 h2 = __hfma2(decode_e2m1x2((uint8_t)((pk4 >> 16) & 0xFFu)), ks_h2, km[2]);
    half2 h3 = __hfma2(decode_e2m1x2((uint8_t)((pk4 >> 24) & 0xFFu)), ks_h2, km[3]);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

__device__ __forceinline__ uint4 decode_nvfp4_x8_v(uint32_t pk4, half2 vs_h2) {
    half2 h0 = __hmul2(decode_e2m1x2((uint8_t)(pk4 & 0xFFu)), vs_h2);
    half2 h1 = __hmul2(decode_e2m1x2((uint8_t)((pk4 >> 8) & 0xFFu)), vs_h2);
    half2 h2 = __hmul2(decode_e2m1x2((uint8_t)((pk4 >> 16) & 0xFFu)), vs_h2);
    half2 h3 = __hmul2(decode_e2m1x2((uint8_t)((pk4 >> 24) & 0xFFu)), vs_h2);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

__device__ __forceinline__ uint2 decode_nvfp4_x4_v(uint16_t pk2, half2 vs_h2) {
    half2 h0 = __hmul2(decode_e2m1x2((uint8_t)(pk2 & 0xFFu)), vs_h2);
    half2 h1 = __hmul2(decode_e2m1x2((uint8_t)((pk2 >> 8) & 0xFFu)), vs_h2);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    return out;
}
