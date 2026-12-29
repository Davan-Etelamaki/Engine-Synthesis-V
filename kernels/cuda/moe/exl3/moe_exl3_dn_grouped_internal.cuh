#pragma once

// Shared internal device helpers and launchers for grouped EXL3 MoE down projection.

#include "moe/routing/moe_common.cuh"

namespace es_internal_moe_dn {

__device__ __forceinline__ uint4 moe_ld_evict_first_128b_u32x4(const uint32_t* ptr, uint64_t l2_pol) {
#if ES_USE_L2_CACHE_HINT
    uint4 val;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr), "l"(static_cast<unsigned long long>(l2_pol)));
    return val;
#else
    (void)l2_pol;
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void moe_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ int32_t moe_dn_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void moe_dn_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                 :: "l"(addr), "r"(val)
                 : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

__device__ __forceinline__ void moe_dn_fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
    __threadfence();
#endif
}


cudaError_t launch_moe_dn_ksplit_w4_dispatch(
    int32_t bits, int32_t cb, cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_svh,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k, int32_t total_pairs,
    const uint8_t* d_down_bpw, half* det_partials, float* det_f32, uint8_t* pair_written,
    int32_t* d_max_row, float* dn_sk_partials, int32_t* dn_sk_done, int32_t split_k,
    half* fused_out_f16, int32_t* fused_done);

}  // namespace es_internal_moe_dn
