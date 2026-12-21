#pragma once

#include "gemv/gemv_common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdio.h>

namespace gemv_dense_internal {

constexpr int kBf16BatchedKvMaxLayers = 8;

__device__ __forceinline__ void es_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void es_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void es_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Multi-row BF16 SWAP_AB TensorCore GEMM for rows in 1..16.
// Each CTA computes 16 output columns x TM rows (TM=8 or 16) with 3-stage
// cp.async pipelining (kBk=128), PDL weight prefetch before grid sync, and
// in-kernel last-arriver split-K reduction when SPLIT_K > 1.

int choose_bf16_mr_split_k_ext(
    int n_tiles, int rows, int k_dim, size_t out_elems,
    float** out_buf, uint32_t** out_tickets = nullptr);

cudaError_t launch_bf16_mr_dispatch(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    float* d_sk_buf, uint32_t* d_sk_tickets,
    int rows, int k_dim, int n_dim, int split_k, cudaStream_t stream);

}  // namespace gemv_dense_internal
