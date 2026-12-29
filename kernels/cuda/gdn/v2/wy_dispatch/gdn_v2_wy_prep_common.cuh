#pragma once

#include "gdn/core/gdn_common.cuh"
#include "common/es_pdl.cuh"

namespace gdn_wy_prep_internal {

constexpr float GDN_WY_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float gdn_wy_exp2_approx(float x_log2) {
#if defined(__CUDA_ARCH__)
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x_log2));
    return res;
#else
    return exp2f(x_log2);
#endif
}


}  // namespace gdn_wy_prep_internal
