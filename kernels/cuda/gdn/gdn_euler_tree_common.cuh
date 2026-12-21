#pragma once

#include "gdn_common.cuh"
#include "../common/es_pdl.cuh"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace gdn_euler_internal {

constexpr float GDN_EULER_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float gdn_euler_ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

}  // namespace gdn_euler_internal
