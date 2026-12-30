// Per-token intrinsic entropy-matched MoE router temperature solver T*(x),
// 8-round warp-shuffle warp_max_idx top-8 selector with lowest-ID tie-breaking,
// and hardware-exact branchless IEEE-RNE E2M1 quantizer.
// Zero __constant__ LUTs, zero static per-device globals, zero thread_local scratch.
// Portable across sm_87, sm_89, and sm_120a with STACK:0 LOCAL:0 register usage.

#include "es_kernels/gemv.h"

#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Warp Reduction Helpers
// ============================================================================

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, offset);
        v = (o > v) ? o : v;
    }
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void warp_max_idx(float& val, int32_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_val = __shfl_xor_sync(0xffffffffu, val, offset);
        const int32_t o_idx = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (o_val > val || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }
}

// ============================================================================
// 1. Per-Token Intrinsic Entropy-Matched MoE Router Temperature T*(x)
//    10 bisection steps on [0.05, 2.50] solving exp(H(softmax(r / T*))) == k_target
// ============================================================================

__global__ void __launch_bounds__(128) moe_entropy_temp_route_f32_kernel(
    const float* __restrict__ logits_f32,
    float* __restrict__ out_temp_f32,
    float* __restrict__ out_eff_k_f32,
    float* __restrict__ out_probs_f32,
    int32_t num_tokens,
    int32_t num_experts,
    float h_target)
{
    const int32_t warps_per_block = blockDim.x >> 5;
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t tok = blockIdx.x * warps_per_block + warp_id;
    if (tok >= num_tokens) return;

    const float* r_row = logits_f32 + static_cast<size_t>(tok) * static_cast<size_t>(num_experts);

    // Compute per-token max logit for numerically stable softmax.
    float local_max = -INFINITY;
    for (int32_t e = lane; e < num_experts; e += 32) {
        const float v = r_row[e];
        const float finite_v = isfinite(v) ? v : -INFINITY;
        if (finite_v > local_max) local_max = finite_v;
    }
    const float r_max = warp_max_f32(local_max);

    float lo = 0.05f;
    float hi = 2.50f;

    // 10 vectorized bisection steps on [0.05, 2.50].
    // Entropy H(softmax(r / T)) = log(sum_w) - (sum_wz / sum_w) is monotonic in T.
    #pragma unroll
    for (int step = 0; step < 10; ++step) {
        const float t_mid = 0.5f * (lo + hi);
        const float inv_t = 1.0f / t_mid;
        float sum_w = 0.0f;
        float sum_wz = 0.0f;
        for (int32_t e = lane; e < num_experts; e += 32) {
            const float v = r_row[e];
            const float z = isfinite(v) ? ((v - r_max) * inv_t) : -INFINITY;
            const float w = expf(z);
            sum_w += w;
            if (w > 0.0f) {
                sum_wz = fmaf(w, z, sum_wz);
            }
        }
        sum_w = warp_sum_f32(sum_w);
        sum_wz = warp_sum_f32(sum_wz);

        const float h_cur = (sum_w > 0.0f) ? (logf(sum_w) - (sum_wz / sum_w)) : 0.0f;
        if (h_cur < h_target) {
            lo = t_mid;
        } else {
            hi = t_mid;
        }
    }

    const float t_star = 0.5f * (lo + hi);
    const float inv_t_star = 1.0f / t_star;

    if (out_temp_f32 != nullptr && lane == 0) {
        out_temp_f32[tok] = t_star;
    }

    if (out_eff_k_f32 != nullptr || out_probs_f32 != nullptr) {
        float sum_w = 0.0f;
        float sum_wz = 0.0f;
        for (int32_t e = lane; e < num_experts; e += 32) {
            const float v = r_row[e];
            const float z = isfinite(v) ? ((v - r_max) * inv_t_star) : -INFINITY;
            const float w = expf(z);
            sum_w += w;
            if (w > 0.0f) {
                sum_wz = fmaf(w, z, sum_wz);
            }
        }
        sum_w = warp_sum_f32(sum_w);
        sum_wz = warp_sum_f32(sum_wz);

        if (out_eff_k_f32 != nullptr && lane == 0) {
            const float h_final = (sum_w > 0.0f) ? (logf(sum_w) - (sum_wz / sum_w)) : 0.0f;
            out_eff_k_f32[tok] = expf(h_final);
        }

        if (out_probs_f32 != nullptr) {
            float* p_row = out_probs_f32 + static_cast<size_t>(tok) * static_cast<size_t>(num_experts);
            const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            for (int32_t e = lane; e < num_experts; e += 32) {
                const float v = r_row[e];
                const float z = isfinite(v) ? ((v - r_max) * inv_t_star) : -INFINITY;
                p_row[e] = expf(z) * inv_sum;
            }
        }
    }
}

// ============================================================================
// 2. 8-Round Warp-Shuffle warp_max_idx Top-8 Selector (Lowest-ID Tie-Break)
// ============================================================================

__global__ void __launch_bounds__(128) moe_warp_top8_f32_kernel(
    const float* __restrict__ scores_f32,
    int32_t* __restrict__ out_ids_i32,
    float* __restrict__ out_weights_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t renorm)
{
    const int32_t warps_per_block = blockDim.x >> 5;
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t tok = blockIdx.x * warps_per_block + warp_id;
    if (tok >= num_tokens) return;

    const float* row = scores_f32 + static_cast<size_t>(tok) * static_cast<size_t>(num_experts);

    int32_t sel_ids[8];
    float sel_vals[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        sel_ids[r] = -1;
        sel_vals[r] = 0.0f;
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float best_val = -INFINITY;
        int32_t best_idx = INT_MAX;

        for (int32_t e = lane; e < num_experts; e += 32) {
            bool taken = false;
            #pragma unroll
            for (int p = 0; p < r; ++p) {
                if (sel_ids[p] == e) taken = true;
            }
            if (!taken) {
                const float raw = row[e];
                const float v = isnan(raw) ? -INFINITY : raw;
                if (v > best_val || (v == best_val && e < best_idx)) {
                    best_val = v;
                    best_idx = e;
                }
            }
        }

        warp_max_idx(best_val, best_idx);
        sel_ids[r] = best_idx;
        sel_vals[r] = best_val;
    }

    if (lane == 0) {
        int32_t* dst_ids = out_ids_i32 + static_cast<size_t>(tok) * 8u;
        float* dst_w = out_weights_f32 + static_cast<size_t>(tok) * 8u;
        if (renorm == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                dst_ids[r] = sel_ids[r];
                dst_w[r] = sel_vals[r];
            }
        } else {
            bool any_bad = false;
            bool any_neg = false;
            int fin_cnt = 0;
            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float v = sel_vals[r];
                if (!isfinite(v)) {
                    any_bad = true;
                } else {
                    ++fin_cnt;
                    if (v < 0.0f) {
                        any_neg = true;
                    } else {
                        sum += v;
                    }
                }
            }
            if (!any_neg && sum > 0.0f && isfinite(sum)) {
                const float denom = sum + 1e-20f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float v = sel_vals[r];
                    dst_ids[r] = sel_ids[r];
                    dst_w[r] = (isfinite(v) && v > 0.0f) ? (v / denom) : 0.0f;
                }
            } else if (any_bad && fin_cnt > 0) {
                const float u = 1.0f / static_cast<float>(fin_cnt);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    dst_ids[r] = sel_ids[r];
                    dst_w[r] = isfinite(sel_vals[r]) ? u : 0.0f;
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    dst_ids[r] = sel_ids[r];
                    dst_w[r] = 0.125f;
                }
            }
        }
    }
}

// ============================================================================
// 3. Hardware-Exact Branchless E2M1 Quantizer (NaN -> 7, -0.0 Sign Preserved)
// ============================================================================

__device__ __forceinline__ uint8_t quant_e2m1_branchless_nibble(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t sign = (bits >> 28) & 8u;
    const float ax = __uint_as_float(bits & 0x7FFFFFFFu);
    const uint32_t mag =
        static_cast<uint32_t>(!(ax <= 0.25f)) +
        static_cast<uint32_t>(!(ax <  0.75f)) +
        static_cast<uint32_t>(!(ax <= 1.25f)) +
        static_cast<uint32_t>(!(ax <  1.75f)) +
        static_cast<uint32_t>(!(ax <= 2.50f)) +
        static_cast<uint32_t>(!(ax <  3.50f)) +
        static_cast<uint32_t>(!(ax <= 5.00f));
    return static_cast<uint8_t>(sign | mag);
}

__global__ void __launch_bounds__(256) quant_e2m1_branchless_u8_kernel(
    const float* __restrict__ in_f32,
    uint8_t* __restrict__ out_packed_u8,
    int32_t num_bytes)
{
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;

    const int32_t base = idx << 1;
    const uint8_t lo = quant_e2m1_branchless_nibble(in_f32[base]);
    const uint8_t hi = quant_e2m1_branchless_nibble(in_f32[base + 1]);
    out_packed_u8[idx] = static_cast<uint8_t>(lo | (hi << 4));
}

}  // namespace

// ============================================================================
// C ABI Launchers
// ============================================================================

extern "C" {

es_status_t es_moe_entropy_temp_route_f32(
    const float* logits_f32,
    float* out_temp_f32,
    float* out_eff_k_f32,
    float* out_probs_f32,
    int32_t num_tokens,
    int32_t num_experts,
    float k_target,
    es_stream_t stream)
{
    if (logits_f32 == nullptr || num_tokens <= 0 || num_experts <= 0 ||
        !isfinite(k_target) || k_target <= 1.0f ||
        (out_temp_f32 == nullptr && out_eff_k_f32 == nullptr && out_probs_f32 == nullptr)) {
        return ES_ERR_INVALID_ARG;
    }
    const float h_target = logf(k_target);
    const int32_t warps_per_block = 4;  // 128 threads
    const int32_t blocks = (num_tokens + warps_per_block - 1) / warps_per_block;
    moe_entropy_temp_route_f32_kernel<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        logits_f32,
        out_temp_f32,
        out_eff_k_f32,
        out_probs_f32,
        num_tokens,
        num_experts,
        h_target);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

/* 8-round warp-shuffle warp_max_idx top-8 MoE selector with deterministic
 * lowest-ID tie-breaking.
 * scores_f32:      [num_tokens, num_experts] router scores/probabilities (num_experts >= 8);
 *                  NaN inputs are treated as -INFINITY during selection.
 * out_ids_i32:     [num_tokens, 8]           selected top-8 expert IDs.
 * out_weights_f32: [num_tokens, 8]           selected top-8 weights.
 * renorm:          non-zero to normalize non-negative top-8 weights via
 *                  v / (sum + 1e-20f) (continuous damping floor across subnormals,
 *                  exact +0.0f on zero/NaN/Inf slots when finite non-negative sum > 0);
 *                  if any selected slot is non-finite with no valid positive sum,
 *                  assigns 0.0f to non-finite slots and 1.0f / finite_count to finite
 *                  slots; otherwise falls back to uniform 0.125f on negative/mixed-sign,
 *                  exact-zero, -0.0f, overflowing-sum, or all-invalid rows. */
es_status_t es_moe_warp_top8_f32(
    const float* scores_f32,
    int32_t* out_ids_i32,
    float* out_weights_f32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t renorm,
    es_stream_t stream)
{
    if (scores_f32 == nullptr || out_ids_i32 == nullptr || out_weights_f32 == nullptr ||
        num_tokens <= 0 || num_experts < 8) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t warps_per_block = 4;  // 128 threads
    const int32_t blocks = (num_tokens + warps_per_block - 1) / warps_per_block;
    moe_warp_top8_f32_kernel<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        scores_f32,
        out_ids_i32,
        out_weights_f32,
        num_tokens,
        num_experts,
        renorm);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_quant_e2m1_branchless_u8(
    const float* in_f32,
    uint8_t* out_packed_u8,
    int32_t n,
    es_stream_t stream)
{
    if (in_f32 == nullptr || out_packed_u8 == nullptr || n <= 0 || (n & 1) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t num_bytes = n >> 1;
    const int32_t threads = 256;
    const int32_t blocks = (num_bytes + threads - 1) / threads;
    quant_e2m1_branchless_u8_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        in_f32,
        out_packed_u8,
        num_bytes);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
