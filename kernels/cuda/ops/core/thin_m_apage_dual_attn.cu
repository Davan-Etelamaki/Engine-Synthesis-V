// Thin-M packed A-page helper + 1-wave dual-mode decode attention.

#include "es_kernels/ops.h"
#include "binary_factor_ops_internal.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// 7. Thin-M Packed A-Page Helper + 1-Wave Dual-Mode Decode Attention
//    (Head-Parallel vs Strided Split-KV with Fused RoPE+Append) +
//    Compile-Gated globaltimer Tracer & Stuck-Barrier Watchdog
// ============================================================================

#ifndef ES_ENABLE_KERNEL_TRACE
#define ES_ENABLE_KERNEL_TRACE 1
#endif

struct EsTraceEvent {
    uint32_t cta_id;
    uint32_t role_id;
    uint32_t event_tag;
    uint32_t extra;
    uint64_t timestamp_ns;
};

__device__ __forceinline__ void record_trace_event(
    EsTraceEvent* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t role_id,
    uint32_t event_tag,
    uint32_t extra)
{
#if ES_ENABLE_KERNEL_TRACE
    if (trace_buf != nullptr && trace_cursor != nullptr && trace_cap > 0) {
        const uint32_t pos = atomicAdd(trace_cursor, 1u);
        const uint32_t slot = pos % trace_cap;
        trace_buf[slot].cta_id = blockIdx.x + blockIdx.y * gridDim.x;
        trace_buf[slot].role_id = role_id;
        trace_buf[slot].event_tag = event_tag;
        trace_buf[slot].extra = extra;
        trace_buf[slot].timestamp_ns = es_internal_bfqrk::read_globaltimer_ns();
    }
#else
    (void)trace_buf;
    (void)trace_cursor;
    (void)trace_cap;
    (void)role_id;
    (void)event_tag;
    (void)extra;
#endif
}

// Explicit spin-wait barrier with watchdog: breaks out instead of hanging if
// spin count reaches watchdog_limit, logging a watchdog fault event.
__device__ __forceinline__ bool wait_phase_barrier_watchdog(
    volatile uint32_t* barrier_phase,
    uint32_t expected_phase,
    uint32_t watchdog_limit,
    uint32_t barrier_tag,
    EsTraceEvent* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t* watchdog_faults)
{
    uint32_t spins = 0u;
    while (*barrier_phase != expected_phase) {
        if (++spins >= watchdog_limit) {
            if (watchdog_faults != nullptr) {
                atomicAdd(watchdog_faults, 1u);
            }
            record_trace_event(
                trace_buf, trace_cursor, trace_cap,
                threadIdx.x >> 5, 0xBAD00000u | (barrier_tag & 0xFFFFu), spins);
            return false;
        }
        asm volatile("nanosleep.u32 64;");
    }
    return true;
}

// Thin-M packed A-page helper (M <= 64): packs kca k-tiles of Mg (multiple of 8)
// rows sequentially inside one 32 KiB SW128-style A-page so rows >= M safely
// overlap neighboring k-tiles' rows into discarded accumulator lanes.
__global__ void thin_m_apage_gemm_kernel(
    const half* __restrict__ A, // [M, K]
    const half* __restrict__ B, // [N, K] row-major (compute A * B^T)
    half* __restrict__ C,       // [M, N]
    int32_t M,
    int32_t N,
    int32_t K)
{
    constexpr int32_t kTileK = 64;
    const int32_t Mg = ((M + 7) / 8) * 8; // 8..64
    // Number of k-tiles packed into a single 32 KiB (16384 half) A-page
    const int32_t kca = max(1, min(16384 / (Mg * kTileK), (K + kTileK - 1) / kTileK));

    extern __shared__ half s_apage[]; // [kca * Mg * kTileK] <= 32 KiB

    const int32_t n_col = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                          static_cast<int32_t>(threadIdx.x);
    constexpr int32_t kRowTile = 8;
    for (int32_t m0 = 0; m0 < M; m0 += kRowTile) {
        const int32_t m_rem = min(kRowTile, M - m0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int32_t k_outer = 0; k_outer < K; k_outer += kca * kTileK) {
            const int32_t tiles_this_page =
                min(kca, (K - k_outer + kTileK - 1) / kTileK);
            // Pack tiles_this_page k-tiles of Mg rows into one contiguous A-page
            const int32_t total_elems = tiles_this_page * Mg * kTileK;
            for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total_elems;
                 idx += static_cast<int32_t>(blockDim.x)) {
                const int32_t kt = idx / (Mg * kTileK);
                const int32_t rem = idx % (Mg * kTileK);
                const int32_t r = rem / kTileK;
                const int32_t c = rem % kTileK;
                const int32_t k_idx = k_outer + kt * kTileK + c;
                // SW128-style 8-half XOR swizzle along k within each 8-row group
                const int32_t swz_c = c ^ ((r & 7) << 3);
                const int32_t dst = kt * (Mg * kTileK) + r * kTileK + swz_c;
                s_apage[dst] = (r < M && k_idx < K)
                                   ? A[static_cast<size_t>(r) * static_cast<size_t>(K) +
                                       static_cast<size_t>(k_idx)]
                                   : __float2half_rn(0.0f);
            }
            __syncthreads();

            if (n_col < N) {
                const half* b_row = B + static_cast<size_t>(n_col) * static_cast<size_t>(K);
                for (int32_t kt = 0; kt < tiles_this_page; ++kt) {
                    const int32_t k_base = k_outer + kt * kTileK;
                    const int32_t k_lim = min(kTileK, K - k_base);
                    const half* page_tile = s_apage + kt * (Mg * kTileK);
                    for (int32_t c = 0; c < k_lim; ++c) {
                        const float bv = __half2float(b_row[k_base + c]);
                        const int32_t swz_c = c ^ ((m0 & 7) << 3);
                        a0 += __half2float(page_tile[(m0 + 0) * kTileK + swz_c]) * bv;
                        if (m_rem > 1) a1 += __half2float(page_tile[(m0 + 1) * kTileK + (c ^ (((m0 + 1) & 7) << 3))]) * bv;
                        if (m_rem > 2) a2 += __half2float(page_tile[(m0 + 2) * kTileK + (c ^ (((m0 + 2) & 7) << 3))]) * bv;
                        if (m_rem > 3) a3 += __half2float(page_tile[(m0 + 3) * kTileK + (c ^ (((m0 + 3) & 7) << 3))]) * bv;
                        if (m_rem > 4) a4 += __half2float(page_tile[(m0 + 4) * kTileK + (c ^ (((m0 + 4) & 7) << 3))]) * bv;
                        if (m_rem > 5) a5 += __half2float(page_tile[(m0 + 5) * kTileK + (c ^ (((m0 + 5) & 7) << 3))]) * bv;
                        if (m_rem > 6) a6 += __half2float(page_tile[(m0 + 6) * kTileK + (c ^ (((m0 + 6) & 7) << 3))]) * bv;
                        if (m_rem > 7) a7 += __half2float(page_tile[(m0 + 7) * kTileK + (c ^ (((m0 + 7) & 7) << 3))]) * bv;
                    }
                }
            }
            __syncthreads();
        }

        if (n_col < N) {
            C[static_cast<size_t>(m0 + 0) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = __float2half_rn(a0);
            if (m_rem > 1) C[static_cast<size_t>(m0 + 1) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = __float2half_rn(a1);
            if (m_rem > 2) C[static_cast<size_t>(m0 + 2) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = __float2half_rn(a2);
            if (m_rem > 3) C[static_cast<size_t>(m0 + 3) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = __float2half_rn(a3);
            if (m_rem > 4) C[static_cast<size_t>(m0 + 4) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = __float2half_rn(a4);
            if (m_rem > 5) C[static_cast<size_t>(m0 + 5) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = __float2half_rn(a5);
            if (m_rem > 6) C[static_cast<size_t>(m0 + 6) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = __float2half_rn(a6);
            if (m_rem > 7) C[static_cast<size_t>(m0 + 7) * static_cast<size_t>(N) + static_cast<size_t>(n_col)] = __float2half_rn(a7);
        }
    }
}

__device__ __forceinline__ void apply_rope_pair(
    float x0, float x1, float cos_v, float sin_v, float& y0, float& y1)
{
    y0 = x0 * cos_v - x1 * sin_v;
    y1 = x0 * sin_v + x1 * cos_v;
}

// Mode 0: 1-wave strided split-KV decode attention (with fused RoPE+append on split 0)
__global__ void dual_attn_splitkv_kernel(
    const half* __restrict__ q_in,        // [B, Hq, D]
    half* __restrict__ k_cache,           // [B, Hkv, max_seq, D]
    half* __restrict__ v_cache,           // [B, Hkv, max_seq, D]
    const half* __restrict__ k_new,       // [B, Hkv, D] optional
    const half* __restrict__ v_new,       // [B, Hkv, D] optional
    const float* __restrict__ cos_pos,    // [D/2] optional RoPE cos
    const float* __restrict__ sin_pos,    // [D/2] optional RoPE sin
    float* __restrict__ partial_o,        // [B, Hq, splits, D]
    float* __restrict__ partial_m,        // [B, Hq, splits]
    float* __restrict__ partial_l,        // [B, Hq, splits]
    int32_t B,
    int32_t Hq,
    int32_t Hkv,
    int32_t seq_len,
    int32_t max_seq,
    int32_t D,
    int32_t splits,
    float scale,
    EsTraceEvent* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t watchdog_limit,
    uint32_t* watchdog_faults,
    int32_t trigger_watchdog_test)
{
    const int32_t b_hkv = static_cast<int32_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (b_hkv >= B * Hkv || s >= splits) return;

    const int32_t b = b_hkv / Hkv;
    const int32_t hkv = b_hkv % Hkv;
    const int32_t gqa = Hq / Hkv;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    __shared__ volatile uint32_t s_phase;
    if (tid == 0) {
        s_phase = 0u;
        record_trace_event(trace_buf, trace_cursor, trace_cap, 0u, 1u, static_cast<uint32_t>(s));
    }
    __syncthreads();

    extern __shared__ float smem[];
    float* s_knew = smem;       // [D]
    float* s_vnew = smem + D;   // [D]

    // Fused RoPE + KV-cache append for the newest token (pos = seq_len - 1) on split 0,
    // also staged into SMEM so split 0 attends it directly without global re-read.
    const bool has_new = (k_new != nullptr && v_new != nullptr && seq_len > 0);
    if (has_new) {
        const size_t new_off = static_cast<size_t>(b_hkv) * static_cast<size_t>(D);
        const size_t dst_off =
            (static_cast<size_t>(b_hkv) * static_cast<size_t>(max_seq) +
             static_cast<size_t>(seq_len - 1)) *
            static_cast<size_t>(D);
        for (int32_t i = tid; i < (D >> 1); i += static_cast<int32_t>(blockDim.x)) {
            const float k0 = __half2float(k_new[new_off + static_cast<size_t>(2 * i)]);
            const float k1 = __half2float(k_new[new_off + static_cast<size_t>(2 * i + 1)]);
            float rk0 = k0, rk1 = k1;
            if (cos_pos != nullptr && sin_pos != nullptr) {
                apply_rope_pair(k0, k1, cos_pos[i], sin_pos[i], rk0, rk1);
            }
            s_knew[2 * i] = rk0;
            s_knew[2 * i + 1] = rk1;
            const float v0 = __half2float(v_new[new_off + static_cast<size_t>(2 * i)]);
            const float v1 = __half2float(v_new[new_off + static_cast<size_t>(2 * i + 1)]);
            s_vnew[2 * i] = v0;
            s_vnew[2 * i + 1] = v1;
            if (s == 0) {
                k_cache[dst_off + static_cast<size_t>(2 * i)] = __float2half_rn(rk0);
                k_cache[dst_off + static_cast<size_t>(2 * i + 1)] = __float2half_rn(rk1);
                v_cache[dst_off + static_cast<size_t>(2 * i)] = __float2half_rn(v0);
                v_cache[dst_off + static_cast<size_t>(2 * i + 1)] = __float2half_rn(v1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (!trigger_watchdog_test) {
            s_phase = 1u;
        }
        wait_phase_barrier_watchdog(
            &s_phase, 1u, watchdog_limit, 1u,
            trace_buf, trace_cursor, trace_cap, watchdog_faults);
    }
    __syncthreads();

    const int32_t prefix_len = has_new ? (seq_len - 1) : seq_len;

    for (int32_t g = 0; g < gqa; ++g) {
        const int32_t hq = hkv * gqa + g;
        const half* q_ptr =
            q_in + (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                       static_cast<size_t>(D);

        float q_reg = (tid < D) ? __half2float(q_ptr[tid]) : 0.0f;
        // Apply RoPE to Q if cos/sin provided
        if (cos_pos != nullptr && sin_pos != nullptr && tid < D) {
            const int32_t pair = tid >> 1;
            const float q_other = __shfl_xor_sync(0xFFFFFFFFu, q_reg, 1);
            const float c = cos_pos[pair];
            const float sn = sin_pos[pair];
            q_reg = ((tid & 1) == 0) ? (q_reg * c - q_other * sn) : (q_other * sn + q_reg * c);
        }

        float m_val = -1e30f;
        float l_val = 0.0f;
        float o_val = 0.0f;

        // Strided loop over prefix_len
        for (int32_t pos = s; pos < prefix_len; pos += splits) {
            const size_t kv_off =
                (static_cast<size_t>(b_hkv) * static_cast<size_t>(max_seq) +
                 static_cast<size_t>(pos)) *
                static_cast<size_t>(D);
            const float k_val = (tid < D) ? __half2float(k_cache[kv_off + static_cast<size_t>(tid)]) : 0.0f;
            float dot = q_reg * k_val;
            // Warp/block reduce across D (supports D <= 128 via 4 warps)
            __shared__ float s_dot_w[4];
            dot = es_internal_bfqrk::warp_reduce_sum_f32(dot);
            if ((tid & 31) == 0) s_dot_w[tid >> 5] = dot;
            __syncthreads();
            float score = 0.0f;
            const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
            for (int32_t w = 0; w < nwarps; ++w) score += s_dot_w[w];
            score *= scale;

            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float p = expf(score - m_new);
            const float v_val = (tid < D) ? __half2float(v_cache[kv_off + static_cast<size_t>(tid)]) : 0.0f;
            o_val = o_val * alpha + p * v_val;
            l_val = l_val * alpha + p;
            m_val = m_new;
        }

        // Attend to the new token directly from SMEM on split 0 (zero global round-trip)
        if (has_new && s == 0) {
            const float k_val = (tid < D) ? s_knew[tid] : 0.0f;
            float dot = q_reg * k_val;
            __shared__ float s_dot_w[4];
            dot = es_internal_bfqrk::warp_reduce_sum_f32(dot);
            if ((tid & 31) == 0) s_dot_w[tid >> 5] = dot;
            __syncthreads();
            float score = 0.0f;
            const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
            for (int32_t w = 0; w < nwarps; ++w) score += s_dot_w[w];
            score *= scale;

            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float p = expf(score - m_new);
            const float v_val = (tid < D) ? s_vnew[tid] : 0.0f;
            o_val = o_val * alpha + p * v_val;
            l_val = l_val * alpha + p;
            m_val = m_new;
        }

        const size_t p_idx =
            (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                static_cast<size_t>(splits) +
            static_cast<size_t>(s);
        if (tid < D) {
            partial_o[p_idx * static_cast<size_t>(D) + static_cast<size_t>(tid)] = o_val;
        }
        if (tid == 0) {
            partial_m[p_idx] = m_val;
            partial_l[p_idx] = l_val;
        }
        __syncthreads();
    }

    if (tid == 0) {
        record_trace_event(trace_buf, trace_cursor, trace_cap, 0u, 2u, static_cast<uint32_t>(s));
    }
}

__global__ void dual_attn_splitkv_combine_kernel(
    const float* __restrict__ partial_o, // [B, Hq, splits, D]
    const float* __restrict__ partial_m, // [B, Hq, splits]
    const float* __restrict__ partial_l, // [B, Hq, splits]
    half* __restrict__ o_out,            // [B, Hq, D]
    int32_t B,
    int32_t Hq,
    int32_t splits,
    int32_t D)
{
    const int32_t b_hq = static_cast<int32_t>(blockIdx.x);
    if (b_hq >= B * Hq) return;
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (d >= D) return;

    const size_t base = static_cast<size_t>(b_hq) * static_cast<size_t>(splits);
    float m_max = -1e30f;
    for (int32_t s = 0; s < splits; ++s) {
        if (partial_l[base + static_cast<size_t>(s)] > 0.0f) {
            m_max = fmaxf(m_max, partial_m[base + static_cast<size_t>(s)]);
        }
    }

    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int32_t s = 0; s < splits; ++s) {
        const float ls = partial_l[base + static_cast<size_t>(s)];
        if (ls > 0.0f) {
            const float w = expf(partial_m[base + static_cast<size_t>(s)] - m_max);
            l_sum += ls * w;
            o_sum += partial_o[(base + static_cast<size_t>(s)) * static_cast<size_t>(D) +
                               static_cast<size_t>(d)] *
                     w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    o_out[static_cast<size_t>(b_hq) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
        __float2half_rn(o_sum * inv_l);
}

// Mode 1: Head-Parallel decode attention (4 KV heads per CTA, zero split-KV combine)
__global__ void dual_attn_head_parallel_kernel(
    const half* __restrict__ q_in,     // [B, Hq, D]
    half* __restrict__ k_cache,        // [B, Hkv, max_seq, D]
    half* __restrict__ v_cache,        // [B, Hkv, max_seq, D]
    const half* __restrict__ k_new,    // [B, Hkv, D] optional
    const half* __restrict__ v_new,    // [B, Hkv, D] optional
    const float* __restrict__ cos_pos, // [D/2] optional
    const float* __restrict__ sin_pos, // [D/2] optional
    half* __restrict__ o_out,          // [B, Hq, D]
    int32_t B,
    int32_t Hq,
    int32_t Hkv,
    int32_t seq_len,
    int32_t max_seq,
    int32_t D,
    float scale,
    EsTraceEvent* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap)
{
    const int32_t heads_per_cta = 4;
    const int32_t local_h = static_cast<int32_t>(threadIdx.y); // 0..3
    const int32_t b_hkv = static_cast<int32_t>(blockIdx.x) * heads_per_cta + local_h;
    if (b_hkv >= B * Hkv) return;

    const int32_t b = b_hkv / Hkv;
    const int32_t hkv = b_hkv % Hkv;
    const int32_t gqa = Hq / Hkv;
    const int32_t lane = static_cast<int32_t>(threadIdx.x); // 0..31

    if (local_h == 0 && lane == 0) {
        record_trace_event(trace_buf, trace_cursor, trace_cap, 1u, 10u, static_cast<uint32_t>(b_hkv));
    }

    const bool has_new = (k_new != nullptr && v_new != nullptr && seq_len > 0);
    const int32_t prefix_len = has_new ? (seq_len - 1) : seq_len;

    extern __shared__ float smem[];
    float* s_knew = smem + static_cast<size_t>(local_h) * static_cast<size_t>(2 * D);
    float* s_vnew = s_knew + D;

    if (has_new) {
        const size_t new_off = static_cast<size_t>(b_hkv) * static_cast<size_t>(D);
        const size_t dst_off =
            (static_cast<size_t>(b_hkv) * static_cast<size_t>(max_seq) +
             static_cast<size_t>(seq_len - 1)) *
            static_cast<size_t>(D);
        for (int32_t i = lane; i < (D >> 1); i += 32) {
            const float k0 = __half2float(k_new[new_off + static_cast<size_t>(2 * i)]);
            const float k1 = __half2float(k_new[new_off + static_cast<size_t>(2 * i + 1)]);
            float rk0 = k0, rk1 = k1;
            if (cos_pos != nullptr && sin_pos != nullptr) {
                apply_rope_pair(k0, k1, cos_pos[i], sin_pos[i], rk0, rk1);
            }
            s_knew[2 * i] = rk0;
            s_knew[2 * i + 1] = rk1;
            const float v0 = __half2float(v_new[new_off + static_cast<size_t>(2 * i)]);
            const float v1 = __half2float(v_new[new_off + static_cast<size_t>(2 * i + 1)]);
            s_vnew[2 * i] = v0;
            s_vnew[2 * i + 1] = v1;
            k_cache[dst_off + static_cast<size_t>(2 * i)] = __float2half_rn(rk0);
            k_cache[dst_off + static_cast<size_t>(2 * i + 1)] = __float2half_rn(rk1);
            v_cache[dst_off + static_cast<size_t>(2 * i)] = __float2half_rn(v0);
            v_cache[dst_off + static_cast<size_t>(2 * i + 1)] = __float2half_rn(v1);
        }
    }
    __syncwarp();

    for (int32_t g = 0; g < gqa; ++g) {
        const int32_t hq = hkv * gqa + g;
        const half* q_ptr =
            q_in + (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                       static_cast<size_t>(D);
        half* o_ptr =
            o_out + (static_cast<size_t>(b) * static_cast<size_t>(Hq) + static_cast<size_t>(hq)) *
                        static_cast<size_t>(D);

        // Each warp handles D <= 128 via up to 4 elements per lane
        float q_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t e = 0; e < 4; ++e) {
            const int32_t d = lane + e * 32;
            if (d < D) {
                q_vals[e] = __half2float(q_ptr[d]);
            }
        }
        if (cos_pos != nullptr && sin_pos != nullptr) {
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) {
                    const float q_other = __shfl_xor_sync(0xFFFFFFFFu, q_vals[e], 1);
                    const float c = cos_pos[d >> 1];
                    const float sn = sin_pos[d >> 1];
                    q_vals[e] = ((d & 1) == 0) ? (q_vals[e] * c - q_other * sn)
                                               : (q_other * sn + q_vals[e] * c);
                }
            }
        }

        float m_val = -1e30f;
        float l_val = 0.0f;

        for (int32_t pos = 0; pos < prefix_len; ++pos) {
            const size_t kv_off =
                (static_cast<size_t>(b_hkv) * static_cast<size_t>(max_seq) +
                 static_cast<size_t>(pos)) *
                static_cast<size_t>(D);
            float dot = 0.0f;
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) dot += q_vals[e] * __half2float(k_cache[kv_off + static_cast<size_t>(d)]);
            }
            const float score = es_internal_bfqrk::warp_reduce_sum_f32(dot) * scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float p = expf(score - m_new);
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) {
                    o_vals[e] = o_vals[e] * alpha +
                                p * __half2float(v_cache[kv_off + static_cast<size_t>(d)]);
                }
            }
            l_val = l_val * alpha + p;
            m_val = m_new;
        }

        if (has_new) {
            float dot = 0.0f;
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) dot += q_vals[e] * s_knew[d];
            }
            const float score = es_internal_bfqrk::warp_reduce_sum_f32(dot) * scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float p = expf(score - m_new);
            for (int32_t e = 0; e < 4; ++e) {
                const int32_t d = lane + e * 32;
                if (d < D) o_vals[e] = o_vals[e] * alpha + p * s_vnew[d];
            }
            l_val = l_val * alpha + p;
            m_val = m_new;
        }

        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        for (int32_t e = 0; e < 4; ++e) {
            const int32_t d = lane + e * 32;
            if (d < D) o_ptr[d] = __float2half_rn(o_vals[e] * inv_l);
        }
    }

    if (local_h == 0 && lane == 0) {
        record_trace_event(trace_buf, trace_cursor, trace_cap, 1u, 11u, static_cast<uint32_t>(b_hkv));
    }
}


} // namespace

extern "C" {

es_status_t es_thin_m_apage_dual_attn_f16(
    const void* thin_a_f16,
    const void* thin_b_f16,
    void* thin_c_f16,
    int32_t thin_M,
    int32_t thin_N,
    int32_t thin_K,
    const void* q_f16,
    void* k_cache_f16,
    void* v_cache_f16,
    const void* k_new_f16,
    const void* v_new_f16,
    const float* cos_pos,
    const float* sin_pos,
    float* split_partial_o,
    float* split_partial_m,
    float* split_partial_l,
    void* o_out_f16,
    int32_t B,
    int32_t Hq,
    int32_t Hkv,
    int32_t seq_len,
    int32_t max_seq,
    int32_t head_dim,
    int32_t sm_count,
    int32_t max_splits,
    int32_t* out_selected_mode,
    int32_t* out_selected_splits,
    void* trace_buf,
    uint32_t* trace_cursor,
    uint32_t trace_cap,
    uint32_t watchdog_limit,
    uint32_t* watchdog_faults,
    int32_t trigger_watchdog_test,
    es_stream_t stream)
{
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    // Optional Thin-M packed A-page GEMM helper (M <= 64)
    if (thin_a_f16 != nullptr && thin_b_f16 != nullptr && thin_c_f16 != nullptr) {
        if (thin_M <= 0 || thin_M > 64 || thin_N <= 0 || thin_K <= 0) {
            return ES_ERR_INVALID_ARG;
        }
        constexpr int32_t kTileK = 64;
        const int32_t Mg = ((thin_M + 7) / 8) * 8;
        const int32_t kca = max(1, min(16384 / (Mg * kTileK), (thin_K + kTileK - 1) / kTileK));
        const size_t smem_bytes = static_cast<size_t>(kca * Mg * kTileK) * sizeof(half);
        const uint32_t blocks = static_cast<uint32_t>((thin_N + 127) / 128);
        thin_m_apage_gemm_kernel<<<blocks, 128u, smem_bytes, cu_stream>>>(
            static_cast<const half*>(thin_a_f16),
            static_cast<const half*>(thin_b_f16),
            static_cast<half*>(thin_c_f16),
            thin_M, thin_N, thin_K);
    }

    // Dual-Mode 1-Wave Decode Attention (Head-Parallel vs Strided Split-KV)
    if (q_f16 != nullptr && k_cache_f16 != nullptr && v_cache_f16 != nullptr &&
        o_out_f16 != nullptr) {
        if (B <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0 ||
            seq_len <= 0 || max_seq < seq_len || head_dim <= 0 || head_dim > 128 ||
            (head_dim & 1) != 0 || sm_count <= 0 || max_splits <= 0) {
            return ES_ERR_INVALID_ARG;
        }

        const float scale = rsqrtf(static_cast<float>(head_dim));
        const int32_t total_kv_heads = B * Hkv;
        const bool use_head_parallel = (total_kv_heads > 2 * sm_count) && !trigger_watchdog_test;

        if (use_head_parallel) {
            if (out_selected_mode) *out_selected_mode = 1;
            if (out_selected_splits) *out_selected_splits = 1;
            const uint32_t blocks = static_cast<uint32_t>((total_kv_heads + 3) / 4);
            dim3 block(32u, 4u);
            const size_t smem_bytes = static_cast<size_t>(4 * 2 * head_dim) * sizeof(float);
            dual_attn_head_parallel_kernel<<<blocks, block, smem_bytes, cu_stream>>>(
                static_cast<const half*>(q_f16),
                static_cast<half*>(k_cache_f16),
                static_cast<half*>(v_cache_f16),
                static_cast<const half*>(k_new_f16),
                static_cast<const half*>(v_new_f16),
                cos_pos, sin_pos,
                static_cast<half*>(o_out_f16),
                B, Hq, Hkv, seq_len, max_seq, head_dim, scale,
                static_cast<EsTraceEvent*>(trace_buf), trace_cursor, trace_cap);
        } else {
            if (!split_partial_o || !split_partial_m || !split_partial_l) {
                return ES_ERR_INVALID_ARG;
            }
            // Strictly cap split-KV to 1 wave (splits <= sm_count / (B * Hkv))
            int32_t splits = sm_count / total_kv_heads;
            if (splits < 1) splits = 1;
            if (splits > max_splits) splits = max_splits;
            if (splits > seq_len) splits = seq_len;

            if (out_selected_mode) *out_selected_mode = 0;
            if (out_selected_splits) *out_selected_splits = splits;

            const uint32_t wd_lim = (watchdog_limit > 0u) ? watchdog_limit : (1u << 22);
            const uint32_t threads =
                static_cast<uint32_t>(min(128, max(32, ((head_dim + 31) / 32) * 32)));
            const size_t smem_bytes = static_cast<size_t>(2 * head_dim) * sizeof(float);
            dim3 grid(static_cast<uint32_t>(total_kv_heads), static_cast<uint32_t>(splits));
            dual_attn_splitkv_kernel<<<grid, threads, smem_bytes, cu_stream>>>(
                static_cast<const half*>(q_f16),
                static_cast<half*>(k_cache_f16),
                static_cast<half*>(v_cache_f16),
                static_cast<const half*>(k_new_f16),
                static_cast<const half*>(v_new_f16),
                cos_pos, sin_pos,
                split_partial_o, split_partial_m, split_partial_l,
                B, Hq, Hkv, seq_len, max_seq, head_dim, splits, scale,
                static_cast<EsTraceEvent*>(trace_buf), trace_cursor, trace_cap,
                wd_lim, watchdog_faults, trigger_watchdog_test);

            dual_attn_splitkv_combine_kernel<<<
                static_cast<uint32_t>(B * Hq), static_cast<uint32_t>(head_dim), 0, cu_stream>>>(
                split_partial_o, split_partial_m, split_partial_l,
                static_cast<half*>(o_out_f16),
                B, Hq, splits, head_dim);
        }
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
