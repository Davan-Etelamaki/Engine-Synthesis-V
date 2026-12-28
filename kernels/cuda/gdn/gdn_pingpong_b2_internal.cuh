#pragma once
// 2x-SM split ping-pong GDN B=2 recurrent state step helpers.
// Uses a single canonical scalar step helper (gdn_pp_step_1tok) shared between
// the sequential B=1 path and the B=2 ping-pong path so math is never duplicated.
// Invariants:
//   - Zero __ldg() on mutable state buffers (M0/M1/M2/done_flag).
//   - __threadfence() before publication atomics.
//   - Zero thread_local or static __device__ scratch; caller supplies stream-keyed buffers.
//   - Non-finite decay/beta/inputs are guarded cleanly.

#include "../common/es_stream_scratch.cuh"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace es_gdn_pp {

constexpr int32_t kMaxDim = 128;
constexpr int32_t kPingPongSplits = 2;  // 2x-SM split along V dimension

// Canonical single-token scalar delta-net column update for state column s[0..D-1]:
//   kv = sum_k s[k] * (decay * k_vec[k])
//   delta = beta * (v_val - kv)
//   s[k] <- decay * s[k] + delta * k_vec[k]
//   y_out = sum_k s[k] * q_vec[k]
// Shared verbatim by sequential B=1 and ping-pong B=2 paths.
__device__ __forceinline__ float gdn_pp_step_1tok(
    float* __restrict__ s_col,
    const float* __restrict__ q_vec,
    const float* __restrict__ k_vec,
    float v_val,
    float decay,
    float beta,
    int32_t dim)
{
    if (!s_col || !q_vec || !k_vec || dim <= 0 || dim > kMaxDim) return 0.0f;
    const float d_safe = isfinite(decay) ? decay : 0.0f;
    const float b_safe = isfinite(beta) ? beta : 0.0f;
    const float v_safe = isfinite(v_val) ? v_val : 0.0f;

    float kv = 0.0f;
    for (int32_t k = 0; k < dim; ++k) {
        const float sk = s_col[k] * d_safe;
        s_col[k] = sk;
        kv = fmaf(sk, k_vec[k], kv);
    }
    const float delta = b_safe * (v_safe - kv);
    float y_acc = 0.0f;
    for (int32_t k = 0; k < dim; ++k) {
        const float s_new = fmaf(delta, k_vec[k], s_col[k]);
        s_col[k] = s_new;
        y_acc = fmaf(s_new, q_vec[k], y_acc);
    }
    return y_acc;
}

// 2x-SM split ping-pong B=2 kernel body:
// Each CTA processes one (head, v_half) tile (v_half in {0, 1}), reading M0 once
// into shared/local registers, computing step 0 (M0 -> M1, y0) and step 1 (M1 -> M2, y1)
// via the canonical gdn_pp_step_1tok helper, writing M1 (if dst_m1 != nullptr) for
// rollback/reject parity, writing M2 for accept zero-copy swap, and publishing done_flag
// after __threadfence().
// Grid: (num_heads, 2), Block: (dim / 2).
__device__ __forceinline__ void gdn_pp_b2_cta_body(
    const float* __restrict__ src_m0,
    float* __restrict__ dst_m1,
    float* __restrict__ dst_m2,
    const float* __restrict__ q0,
    const float* __restrict__ k0,
    const float* __restrict__ v0,
    const float* __restrict__ q1,
    const float* __restrict__ k1,
    const float* __restrict__ v1,
    const float* __restrict__ decay0,
    const float* __restrict__ beta0,
    const float* __restrict__ decay1,
    const float* __restrict__ beta1,
    float* __restrict__ out_y0,
    float* __restrict__ out_y1,
    int32_t* __restrict__ done_flags,
    int32_t num_heads,
    int32_t dim,
    int32_t head_idx,
    int32_t v_half,
    int32_t local_v)
{
    if (head_idx < 0 || head_idx >= num_heads || v_half < 0 || v_half >= kPingPongSplits) return;
    if (dim <= 0 || dim > kMaxDim || (dim & 1) != 0) return;
    const int32_t half_d = dim >> 1;
    if (local_v < 0 || local_v >= half_d) return;

    const int32_t v_col = v_half * half_d + local_v;
    const size_t head_state_stride = static_cast<size_t>(dim) * static_cast<size_t>(dim);
    const size_t col_off = static_cast<size_t>(head_idx) * head_state_stride +
                           static_cast<size_t>(v_col) * static_cast<size_t>(dim);
    const size_t vec_off = static_cast<size_t>(head_idx) * static_cast<size_t>(dim);

    // Stage 1-column state directly in caller-provided SMEM tile (zero local spill!).
    extern __shared__ float sh_state[];
    float* s_col = sh_state + static_cast<size_t>(local_v) * static_cast<size_t>(dim);

    // Single read of mutable M0 (plain load, never __ldg).
    const volatile float* m0_col = reinterpret_cast<const volatile float*>(src_m0 + col_off);
    for (int32_t k = 0; k < dim; ++k) {
        s_col[k] = m0_col[k];
    }

    // Step 0: M0 -> M1
    const float y0 = gdn_pp_step_1tok(
        s_col, q0 + vec_off, k0 + vec_off, v0[vec_off + v_col],
        decay0[head_idx], beta0[head_idx], dim);
    if (dst_m1 != nullptr) {
        for (int32_t k = 0; k < dim; ++k) {
            dst_m1[col_off + k] = s_col[k];
        }
    }
    out_y0[vec_off + v_col] = y0;

    // Step 1: M1 -> M2 (reuses s_col in-place, zero second HBM read of M0!)
    const float y1 = gdn_pp_step_1tok(
        s_col, q1 + vec_off, k1 + vec_off, v1[vec_off + v_col],
        decay1[head_idx], beta1[head_idx], dim);
    if (dst_m2 != nullptr) {
        for (int32_t k = 0; k < dim; ++k) {
            dst_m2[col_off + k] = s_col[k];
        }
    }
    out_y1[vec_off + v_col] = y1;

    __syncthreads();
    if (local_v == 0 && done_flags != nullptr) {
        __threadfence();
        atomicAdd(done_flags + head_idx, 1);
    }
}

// Stream-keyed ping-pong publication counter scratch (zero thread_local / static __device__).
inline int32_t* acquire_pingpong_done_scratch(size_t num_heads, cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<int32_t>(
        s_slots, s_retired, s_mu, nullptr, 0u, num_heads, true, stream);
}

}  // namespace es_gdn_pp
