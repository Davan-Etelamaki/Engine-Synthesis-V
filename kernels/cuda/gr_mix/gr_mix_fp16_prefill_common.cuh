#pragma once

#include "gr_mix_common.cuh"
#include "../common/es_pdl.cuh"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <dlfcn.h>
#include <unordered_map>

namespace gr_pre_internal {

constexpr int GR_PREFILL_FUSED_THREADS = 256;
constexpr int GR_PREFILL_FUSED_MAX_V4 = 4;  // 256 * 4 * 4 = 4096 floats/stream in registers

constexpr float GRMIX_PRE_LOG2E = 1.4426950408889634f;
__device__ __forceinline__ float grmix_pre_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


cudaError_t launch_prefill_inject_f16(
    const half* norm_s_f16, const half* inject_w, float* post_tile,
    int32_t m_cur, int32_t k_i32, int32_t hc_mult, float inv_hc,
    dim3 inj_grid, cudaStream_t cu_stream);

cudaError_t launch_fused_up_lut_mix_prefill_f16(
    const half* t_f16, const half* up_w, const half* norm_s_f16, half* mixed_tile,
    int32_t m_cur, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    dim3 fused_grid, cudaStream_t cu_stream);

cudaError_t launch_gate_mix_f16_vec8_row(
    bool fuse_post_in_mix, int32_t hc_mult,
    const half* gate_f16, const half* norm_s_f16, const half* inject_w,
    float* post_tile, half* mixed_tile, int32_t m_cur, int32_t mix_threads,
    int32_t hidden_dim, cudaStream_t cu_stream);

cudaError_t launch_gate_mix_f16(
    const half* gate_f16, const half* norm_s_f16, half* mixed_tile,
    int32_t hidden_dim, int32_t hc_mult, int32_t m_cur, cudaStream_t cu_stream);

cudaError_t launch_apply_and_norm_inject_prefill_mma(
    bool do_apply, bool is_bf16,
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const uint16_t* inject_w,
    half* norm_s_f16, float* post_out, int32_t rows, int32_t hidden_dim,
    float rms_eps, dim3 grid, cudaStream_t cu_stream);

}  // namespace gr_pre_internal
