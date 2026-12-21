#pragma once

// Shared internal device helpers for DFlash2 kernel translation units.

#include "dflash2_common.cuh"

namespace es_internal_dflash2 {

__device__ __forceinline__ float dflash2_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// ============================================================================
// Shared QK-RMSNorm + Half-Split NEOX RoPE helper (used by ring append & attn)
// ============================================================================
__device__ __forceinline__ void apply_rmsnorm_rope_smem(
    float* s_vec,
    const __nv_bfloat16* __restrict__ norm_w,
    float* s_reduce,
    int head_dim,
    int pos,
    float rope_theta,
    float rms_eps)
{
    const int tid = (int)threadIdx.x;
    const int half_d = head_dim >> 1;

    float sq_sum = 0.0f;
    for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
        float v = s_vec[d];
        sq_sum += v * v;
    }
    const float total_sq = block_reduce_sum<kDFlash2AttnThreads / 32>(sq_sum, s_reduce);
    const float rms_inv = rsqrtf(total_sq / (float)head_dim + rms_eps);

    for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
        float w = (norm_w != nullptr) ? bf16_to_f32(norm_w[d]) : 1.0f;
        s_vec[d] = s_vec[d] * rms_inv * w;
    }
    __syncthreads();

    // Half-split RoPE: pair (i, i + half_d)
    for (int i = tid; i < half_d; i += kDFlash2AttnThreads) {
        const float exponent = -2.0f * (float)i / (float)head_dim;
        const float angle = (float)pos * powf(rope_theta, exponent);
        float s_ang = 0.0f;
        float c_ang = 0.0f;
        __sincosf(angle, &s_ang, &c_ang);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + half_d];
        s_vec[i]          = x0 * c_ang - x1 * s_ang;
        s_vec[i + half_d] = x1 * c_ang + x0 * s_ang;
    }
    __syncthreads();
}

}  // namespace es_internal_dflash2
