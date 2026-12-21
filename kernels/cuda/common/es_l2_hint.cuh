#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

// PTX L2 cache policy helpers (sm_80+, CUDA >= 13.4): mark read-once multi-GB
// weight streams as L2::evict_first + L1::no_allocate with 256B L2 prefetch so
// they never evict L2-resident GDN recurrent state, activations, or draft LM head.
// Guarded to CUDA >= 13.4 to avoid ptxas miscompilation of L2::cache_hint on
// older toolkits; falls back cleanly to __ldcs otherwise.

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define ES_USE_L2_CACHE_HINT 1
#else
#define ES_USE_L2_CACHE_HINT 0
#endif

__device__ __forceinline__ uint64_t es_evict_first_policy() {
#if ES_USE_L2_CACHE_HINT
    unsigned long long policy = 0ULL;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return static_cast<uint64_t>(policy);
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint32_t es_ld_evict_first_u32(const uint32_t* ptr, uint64_t policy) {
#if ES_USE_L2_CACHE_HINT
    uint32_t val;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
        : "=r"(val)
        : "l"(ptr), "l"(static_cast<unsigned long long>(policy)));
    return val;
#else
    (void)policy;
    return __ldcs(ptr);
#endif
}

__device__ __forceinline__ uint32_t es_ld_l1_evict_first_u32(const uint32_t* ptr, uint64_t policy) {
#if ES_USE_L2_CACHE_HINT
    uint32_t val;
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
        : "=r"(val)
        : "l"(ptr), "l"(static_cast<unsigned long long>(policy)));
    return val;
#else
    (void)policy;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint4 es_ld_evict_first_u32x4(const void* ptr, uint64_t policy) {
#if ES_USE_L2_CACHE_HINT
    uint4 val;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr), "l"(static_cast<unsigned long long>(policy)));
    return val;
#else
    (void)policy;
    return __ldcs(static_cast<const uint4*>(ptr));
#endif
}
