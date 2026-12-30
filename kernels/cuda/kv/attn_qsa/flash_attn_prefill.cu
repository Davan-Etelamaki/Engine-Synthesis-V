#include "flash_attn_prefill_helpers.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

namespace {

using es_internal_flash_attn_prefill::Fa2FlatSmem;
using es_internal_flash_attn_prefill::Fa2FlatSmemBr64;
using es_internal_flash_attn_prefill::fa2_cp_async_16;
using es_internal_flash_attn_prefill::fa2_cp_async_commit;
using es_internal_flash_attn_prefill::fa2_cp_async_wait_all;
using es_internal_flash_attn_prefill::fa2_emit_scored_epilogue;
using es_internal_flash_attn_prefill::fa2_ensure_smem_attr;
using es_internal_flash_attn_prefill::fa2_load_kv_full_br64_async;
using es_internal_flash_attn_prefill::fa2_load_kv_half_async;
using es_internal_flash_attn_prefill::fa2_log2f;
using es_internal_flash_attn_prefill::fa2_online_softmax_pack_p;
using es_internal_flash_attn_prefill::fa2_pv_full_br64_mma;
using es_internal_flash_attn_prefill::fa2_pv_half_mma;
using es_internal_flash_attn_prefill::fa2_qk_full_br64_mma;
using es_internal_flash_attn_prefill::fa2_qk_half_mma;
using es_internal_flash_attn_prefill::fa2_score_smem_plan;
using es_internal_flash_attn_prefill::fa2_smem_u32;
using es_internal_flash_attn_prefill::fa2_swz_col8;

template <int HD, int BC, int MIN_CTAS, bool TRIANGLE = false, bool SCORED = false>
__global__ __launch_bounds__(256, SCORED ? 1 : MIN_CTAS) void flash_attn_prefill_flat_f16_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_flat_f16,
    const half* __restrict__ v_flat_f16,
    half* __restrict__ out_f16,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset,
    int32_t sink_tokens = 0,
    int32_t window_tokens = 0,
    int32_t last_full_tokens = 0,
    float* __restrict__ d_block_scores = nullptr,
    uint32_t* __restrict__ d_block_scores_u32 = nullptr,
    int32_t score_smem_blks = 0)
{
    static_assert(!(TRIANGLE && SCORED), "TRIANGLE and SCORED are mutually exclusive");
    extern __shared__ char smem_raw[];
    Fa2FlatSmem<HD, BC>& sm = *reinterpret_cast<Fa2FlatSmem<HD, BC>*>(smem_raw);

    constexpr int BR = 128;
    constexpr int D_HALF = HD / 2;
    constexpr int BC_TILES = BC / 8;          // 8 (BC=64)
    constexpr int BC_KSTEPS = BC / 16;        // 4 (BC=64)
    constexpr int O_TILES = HD / 8;           // 32 (HD=256) or 16 (HD=128)
    constexpr int HALF_NBLOCKS = D_HALF / 16; // 8 (HD=256) or 4 (HD=128)
    constexpr bool ALWAYS_TWO_HALVES = (HD == 256);

    // Reverse q_tile order so longest causal blocks launch first (eliminates tail wave),
    // with blockIdx.x = qh so adjacent CTAs sharing a KV head hit L2 concurrently.
    const int qh = (int)blockIdx.x;
    const int q_tile = (int)(gridDim.y - 1u - blockIdx.y);
    const int q_base = q_tile * BR;
    if (q_base >= q_len || qh >= num_q_heads) return;

    const int g_ratio = num_q_heads / num_kv_heads;
    const int kvh = qh / g_ratio;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;       // 0..7, each warp owns 16 Q rows & all BC/HD cols
    const int lane = tid & 31;
    const int m0 = warp_id * 16;
    const int group_id = lane >> 2;     // 0..7
    const int t_in_grp = lane & 3;      // 0..3
    const int r0 = m0 + group_id;
    const int r1 = r0 + 8;

    const int64_t q_row_stride = (int64_t)num_q_heads * head_dim;
    const int64_t kv_row_stride = (int64_t)num_kv_heads * head_dim;
    const bool q_aligned16 = ((head_dim & 7) == 0) && (((uintptr_t)q_f16 & 15u) == 0u);
    const bool kv_fast_aligned = (head_dim == HD) &&
                                 (((uintptr_t)k_flat_f16 & 15u) == 0u) &&
                                 (((uintptr_t)v_flat_f16 & 15u) == 0u);
    const half* k_head = k_flat_f16 + (int64_t)kvh * head_dim;
    const half* v_head = v_flat_f16 + (int64_t)kvh * head_dim;

    // 1. Load Q[q_base..q_base+127][0..HD-1] into sm.sh_Q via cp.async (stays in SMEM).
    {
        constexpr int VECS_PER_ROW = HD / 8;
        constexpr int TOTAL_VECS = BR * VECS_PER_ROW;
        constexpr int VEC_SHIFT = (VECS_PER_ROW == 32) ? 5 : 4;
        constexpr int VEC_MASK = VECS_PER_ROW - 1;
        const int64_t q_head_off = (int64_t)qh * head_dim;
        #pragma unroll
        for (int v = tid; v < TOTAL_VECS; v += 256) {
            int r = v >> VEC_SHIFT;
            int c8 = v & VEC_MASK;
            int qr = q_base + r;
            int d_off = c8 << 3;
            half* dst = &sm.sh_Q[r][fa2_swz_col8(r, c8)];
            if (qr < q_len && d_off + 7 < head_dim && q_aligned16) {
                fa2_cp_async_16(dst, q_f16 + (int64_t)qr * q_row_stride + q_head_off + d_off);
            } else if (qr < q_len && d_off < head_dim) {
                const half* src = q_f16 + (int64_t)qr * q_row_stride + q_head_off + d_off;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dst[e] = (d_off + e < head_dim) ? src[e] : __float2half_rn(0.0f);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        fa2_cp_async_commit();
    }

    float m_i[2] = {-1e30f, -1e30f};
    float l_i[2] = {0.0f, 0.0f};
    float o_acc[O_TILES][4];
    #pragma unroll
    for (int t = 0; t < O_TILES; ++t) {
        o_acc[t][0] = 0.0f;
        o_acc[t][1] = 0.0f;
        o_acc[t][2] = 0.0f;
        o_acc[t][3] = 0.0f;
    }

    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    const int q_max_in_tile = min(q_base + BR - 1, q_len - 1);
    const int k_limit = (causal_offset >= 0) ? min(kv_len, causal_offset + q_max_in_tile + 1) : kv_len;

    const int gq0 = q_base + r0;
    const int gq1 = q_base + r1;

    const bool is_sparse = TRIANGLE && (causal_offset >= 0) && (q_base + BR <= q_len - last_full_tokens);
    const int sink_end = is_sparse
        ? ((sink_tokens > 0) ? min(k_limit, ((sink_tokens + BC - 1) & ~(BC - 1))) : 0)
        : 0;
    const int win_raw = causal_offset + q_base - window_tokens;
    const int k_win_start = is_sparse
        ? max(sink_end, (win_raw > 0) ? (win_raw & ~(BC - 1)) : 0)
        : 0;
    const int k0_init = (is_sparse && sink_end == 0) ? k_win_start : 0;
    auto next_k_block = [&](int cur_k0) -> int {
        int nk = cur_k0 + BC;
        if constexpr (TRIANGLE) {
            if (is_sparse && nk == sink_end && k_win_start > sink_end) {
                nk = k_win_start;
            }
        }
        return nk;
    };

    // Prefetch K(k0_init, d=0..D_HALF-1) into sh_KV[0] while waiting for Q load.
    if (k0_init < k_limit) {
        fa2_load_kv_half_async<BC, D_HALF>(
            sm.sh_KV[0], k_head, k0_init, 0,
            kv_len, head_dim, kv_row_stride, kv_fast_aligned, tid);
    }
    fa2_cp_async_wait_all();
    __syncthreads();

    for (int k0 = k0_init; k0 < k_limit; k0 = next_k_block(k0)) {
        // Stage 1: Launch K(k0, d=D_HALF..HD-1) into sh_KV[1] overlapped with QK^T half 0.
        if (ALWAYS_TWO_HALVES || D_HALF < head_dim) {
            fa2_load_kv_half_async<BC, D_HALF>(
                sm.sh_KV[1], k_head, k0, D_HALF,
                kv_len, head_dim, kv_row_stride, kv_fast_aligned, tid);
        }

        union {
            float s[BC_TILES][4];
            uint32_t p[BC_KSTEPS][4];
        } sp;
        auto& s_acc = sp.s;
        auto& p_reg = sp.p;
        #pragma unroll
        for (int nt = 0; nt < BC_TILES; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }

        // QK^T half 0 (d = 0 .. D_HALF - 1) from sh_KV[0].
        {
            const int a_r = m0 + (lane & 15);
            const int a_lane_hi = lane >> 4;
            const int k_lane_r = ((lane >> 4) << 3) + (lane & 7);
            const int k_lane_c8 = (lane >> 3) & 1;
            fa2_qk_half_mma<HD, BC, D_HALF, BC_KSTEPS, BC_TILES>(
                s_acc, sm.sh_Q, sm.sh_KV[0], 0, a_r, a_lane_hi, k_lane_r, k_lane_c8);
        }

        // Wait for K(k0, d=D_HALF..HD-1) in sh_KV[1]; barrier frees sh_KV[0].
        if (ALWAYS_TWO_HALVES || D_HALF < head_dim) {
            fa2_cp_async_wait_all();
        }
        __syncthreads();

        // Stage 2: Launch V(k0, d=0..D_HALF-1) into sh_KV[0] overlapped with QK^T half 1 + softmax.
        fa2_load_kv_half_async<BC, D_HALF>(
            sm.sh_KV[0], v_head, k0, 0,
            kv_len, head_dim, kv_row_stride, kv_fast_aligned, tid);

        // QK^T half 1 (d = D_HALF .. HD - 1) from sh_KV[1].
        if (ALWAYS_TWO_HALVES || D_HALF < head_dim) {
            const int a_r = m0 + (lane & 15);
            const int a_lane_hi = lane >> 4;
            const int k_lane_r = ((lane >> 4) << 3) + (lane & 7);
            const int k_lane_c8 = (lane >> 3) & 1;
            fa2_qk_half_mma<HD, BC, D_HALF, BC_KSTEPS, BC_TILES>(
                s_acc, sm.sh_Q, sm.sh_KV[1], D_HALF, a_r, a_lane_hi, k_lane_r, k_lane_c8);
        }

        // 3. Causal mask + warp-local online softmax + register P packing (0 SMEM, 0 barriers).
        float rl0 = 0.0f;
        float rl1 = 0.0f;
        fa2_online_softmax_pack_p<BR, BC, BC_TILES, BC_KSTEPS, O_TILES>(
            s_acc, p_reg, o_acc, m_i, l_i, rl0, rl1,
            k0, k0_init, q_base, q_len, kv_len, causal_offset,
            gq0, gq1, t_in_grp, sm_scale_log2);

        if constexpr (SCORED) {
            if (score_smem_blks > 0 && k0 > 0) {
                const int blk = k0 >> 6;
                if (blk < score_smem_blks && t_in_grp == 0) {
                    const uint32_t base = fa2_smem_u32(sm.sh_Q) + (uint32_t)sizeof(Fa2FlatSmem<HD, BC>);
                    const uint32_t o0 = base + (uint32_t)((blk * BR + r0) * 2);
                    const uint32_t o1 = o0 + 16u;
                    const half h0 = __float2half_rn((gq0 < q_len && rl0 > 0.0f) ? (m_i[0] + fa2_log2f(rl0)) : -INFINITY);
                    const half h1 = __float2half_rn((gq1 < q_len && rl1 > 0.0f) ? (m_i[1] + fa2_log2f(rl1)) : -INFINITY);
                    asm volatile(
                        "st.shared.b16 [%0], %1;\n"
                        :: "r"(o0), "h"(*reinterpret_cast<const unsigned short*>(&h0))
                        : "memory");
                    asm volatile(
                        "st.shared.b16 [%0], %1;\n"
                        :: "r"(o1), "h"(*reinterpret_cast<const unsigned short*>(&h1))
                        : "memory");
                }
            }
        }

        // Wait for V(k0, d=0..D_HALF-1) in sh_KV[0]; barrier frees sh_KV[1].
        fa2_cp_async_wait_all();
        __syncthreads();

        // Stage 3: Launch V(k0, d=D_HALF..HD-1) into sh_KV[1] overlapped with PV half 0.
        if (ALWAYS_TWO_HALVES || D_HALF < head_dim) {
            fa2_load_kv_half_async<BC, D_HALF>(
                sm.sh_KV[1], v_head, k0, D_HALF,
                kv_len, head_dim, kv_row_stride, kv_fast_aligned, tid);
        }

        // 4a. O[16, 0..D_HALF-1] += P[16, BC] @ V[BC, 0..D_HALF-1] from sh_KV[0].
        fa2_pv_half_mma<HD, BC, D_HALF, BC_KSTEPS, HALF_NBLOCKS, O_TILES>(
            o_acc, p_reg, sm.sh_KV[0], 0, lane & 15, lane >> 4);

        // Wait for V(k0, d=D_HALF..HD-1) in sh_KV[1]; barrier frees sh_KV[0].
        if (ALWAYS_TWO_HALVES || D_HALF < head_dim) {
            fa2_cp_async_wait_all();
        }
        __syncthreads();

        // Stage 4: Launch K(next_k0, d=0..D_HALF-1) into sh_KV[0] overlapped with PV half 1.
        const int next_k0 = next_k_block(k0);
        if (next_k0 < k_limit) {
            fa2_load_kv_half_async<BC, D_HALF>(
                sm.sh_KV[0], k_head, next_k0, 0,
                kv_len, head_dim, kv_row_stride, kv_fast_aligned, tid);
        }

        // 4b. O[16, D_HALF..HD-1] += P[16, BC] @ V[BC, D_HALF..HD-1] from sh_KV[1].
        if (ALWAYS_TWO_HALVES || D_HALF < head_dim) {
            fa2_pv_half_mma<HD, BC, D_HALF, BC_KSTEPS, HALF_NBLOCKS, O_TILES>(
                o_acc, p_reg, sm.sh_KV[1], HALF_NBLOCKS * 2, lane & 15, lane >> 4);
        }

        // Wait for K(next_k0, d=0..D_HALF-1) in sh_KV[0]; barrier frees sh_KV[1].
        if (next_k0 < k_limit) {
            fa2_cp_async_wait_all();
            __syncthreads();
        }
    }

    if constexpr (SCORED) {
        if (d_block_scores_u32 != nullptr || d_block_scores != nullptr) {
            const half* sh_row_lse_ep = (score_smem_blks > 0)
                ? reinterpret_cast<const half*>(smem_raw + sizeof(Fa2FlatSmem<HD, BC>))
                : nullptr;
            fa2_emit_scored_epilogue<BR, HD, 256>(
                sm.sh_Q, reinterpret_cast<float*>(sm.sh_KV[0]), sh_row_lse_ep, k_head,
                q_base, q_len, kv_len, head_dim, kv_row_stride, causal_offset, sm_scale_log2,
                k_limit, score_smem_blks, r0, r1, gq0, gq1,
                m_i[0], m_i[1], l_i[0], l_i[1], tid, warp_id, lane, t_in_grp,
                d_block_scores, d_block_scores_u32);
        }
    }

    // 5. Epilogue: stage normalized half2 into sh_Q (free after K-loop) for coalesced 16B uint4 stores.
    float inv_l0 = (l_i[0] > 0.0f) ? (1.0f / l_i[0]) : 0.0f;
    float inv_l1 = (l_i[1] > 0.0f) ? (1.0f / l_i[1]) : 0.0f;
    const bool out_u4_ok = ((head_dim & 7) == 0) && (((uintptr_t)out_f16 & 15u) == 0u) && ((q_row_stride & 7) == 0);
    if (out_u4_ok) {
        __syncthreads();
        #pragma unroll
        for (int ot = 0; ot < O_TILES; ++ot) {
            int d0 = ot * 8 + (t_in_grp << 1);
            if (d0 + 1 < head_dim) {
                *reinterpret_cast<half2*>(&sm.sh_Q[r0][d0]) =
                    __floats2half2_rn(o_acc[ot][0] * inv_l0, o_acc[ot][1] * inv_l0);
                *reinterpret_cast<half2*>(&sm.sh_Q[r1][d0]) =
                    __floats2half2_rn(o_acc[ot][2] * inv_l1, o_acc[ot][3] * inv_l1);
            }
        }
        __syncthreads();
        const int vecs_per_row = head_dim >> 3;
        const int total_vecs = 128 * vecs_per_row;
        for (int idx = tid; idx < total_vecs; idx += 256) {
            int r = idx / vecs_per_row;
            int v = idx - r * vecs_per_row;
            int gq = q_base + r;
            if (gq < q_len) {
                half* dst = out_f16 + (int64_t)gq * q_row_stride + (int64_t)qh * head_dim + (v << 3);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&sm.sh_Q[r][v << 3]);
            }
        }
    } else {
        bool out_vec2_ok = ((head_dim & 1) == 0) && (((uintptr_t)out_f16 & 3u) == 0u);
        half* dst0 = (gq0 < q_len) ? (out_f16 + (int64_t)gq0 * q_row_stride + (int64_t)qh * head_dim) : nullptr;
        half* dst1 = (gq1 < q_len) ? (out_f16 + (int64_t)gq1 * q_row_stride + (int64_t)qh * head_dim) : nullptr;
        #pragma unroll
        for (int ot = 0; ot < O_TILES; ++ot) {
            int d0 = ot * 8 + (t_in_grp << 1);
            if (dst0 && d0 < head_dim) {
                if (out_vec2_ok && d0 + 1 < head_dim) {
                    *reinterpret_cast<half2*>(dst0 + d0) =
                        __floats2half2_rn(o_acc[ot][0] * inv_l0, o_acc[ot][1] * inv_l0);
                } else {
                    dst0[d0] = __float2half_rn(o_acc[ot][0] * inv_l0);
                    if (d0 + 1 < head_dim) {
                        dst0[d0 + 1] = __float2half_rn(o_acc[ot][1] * inv_l0);
                    }
                }
            }
            if (dst1 && d0 < head_dim) {
                if (out_vec2_ok && d0 + 1 < head_dim) {
                    *reinterpret_cast<half2*>(dst1 + d0) =
                        __floats2half2_rn(o_acc[ot][2] * inv_l1, o_acc[ot][3] * inv_l1);
                } else {
                    dst1[d0] = __float2half_rn(o_acc[ot][2] * inv_l1);
                    if (d0 + 1 < head_dim) {
                        dst1[d0 + 1] = __float2half_rn(o_acc[ot][3] * inv_l1);
                    }
                }
            }
        }
    }
}

// Low-CTA (short/medium prefill) 2-barrier full-HD kernel: BR=64, BC=64, 128 threads (4 warps).
// Doubles CTA count vs BR=128 to saturate high-SM GPUs and cuts per-KV-tile barriers from 4 to 2.
template <int HD, int MIN_CTAS, bool TRIANGLE = false, bool SCORED = false>
__global__ __launch_bounds__(128, MIN_CTAS) void flash_attn_prefill_flat_f16_br64_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_flat_f16,
    const half* __restrict__ v_flat_f16,
    half* __restrict__ out_f16,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    float sm_scale,
    int32_t causal_offset,
    int32_t sink_tokens = 0,
    int32_t window_tokens = 0,
    int32_t last_full_tokens = 0,
    float* __restrict__ d_block_scores = nullptr,
    uint32_t* __restrict__ d_block_scores_u32 = nullptr,
    int32_t score_smem_blks = 0)
{
    static_assert(!(TRIANGLE && SCORED), "TRIANGLE and SCORED are mutually exclusive");
    extern __shared__ char smem_raw[];
    Fa2FlatSmemBr64<HD>& sm = *reinterpret_cast<Fa2FlatSmemBr64<HD>*>(smem_raw);
    half* sh_row_lse = (SCORED && score_smem_blks > 0)
        ? reinterpret_cast<half*>(smem_raw + sizeof(Fa2FlatSmemBr64<HD>))
        : nullptr;

    constexpr int BR = 64;
    constexpr int BC = 64;
    constexpr int BC_TILES = BC / 8;
    constexpr int BC_KSTEPS = BC / 16;
    constexpr int O_TILES = HD / 8;
    constexpr int NBLOCKS = HD / 16;

    const int qh = (int)blockIdx.x;
    const int q_tile = (int)(gridDim.y - 1u - blockIdx.y);
    const int q_base = q_tile * BR;
    if (q_base >= q_len || qh >= num_q_heads) return;

    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m0 = warp_id * 16;
    const int group_id = lane >> 2;
    const int t_in_grp = lane & 3;
    const int r0 = m0 + group_id;
    const int r1 = r0 + 8;
    const int a_r = m0 + (lane & 15);
    const int a_lane_hi = lane >> 4;
    const int k_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int k_lane_c8 = (lane >> 3) & 1;
    const int v_lane_r16 = lane & 15;

    const int64_t q_row_stride = (int64_t)num_q_heads * HD;
    const int64_t kv_row_stride = (int64_t)num_kv_heads * HD;
    const half* k_head = k_flat_f16 + (int64_t)kvh * HD;
    const half* v_head = v_flat_f16 + (int64_t)kvh * HD;

    {
        constexpr int VECS_PER_ROW = HD / 8;
        constexpr int VEC_SHIFT = (VECS_PER_ROW == 32) ? 5 : 4;
        constexpr int VEC_MASK = VECS_PER_ROW - 1;
        constexpr int R_STEP = 128 >> VEC_SHIFT;
        constexpr int ITERS = BR / R_STEP;
        const int c8 = tid & VEC_MASK;
        int r = tid >> VEC_SHIFT;
        const int64_t q_head_off = (int64_t)qh * HD;
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            half* dst = &sm.sh_Q[r][fa2_swz_col8(r, c8)];
            int qr = q_base + r;
            if (qr < q_len) {
                fa2_cp_async_16(dst, q_f16 + (int64_t)qr * q_row_stride + q_head_off + (c8 << 3));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            r += R_STEP;
        }
        fa2_cp_async_commit();
    }

    float m_i[2] = {-1e30f, -1e30f};
    float l_i[2] = {0.0f, 0.0f};
    float o_acc[O_TILES][4];
    #pragma unroll
    for (int t = 0; t < O_TILES; ++t) {
        o_acc[t][0] = 0.0f;
        o_acc[t][1] = 0.0f;
        o_acc[t][2] = 0.0f;
        o_acc[t][3] = 0.0f;
    }

    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    const int q_max_in_tile = min(q_base + BR - 1, q_len - 1);
    const int k_limit = (causal_offset >= 0) ? min(kv_len, causal_offset + q_max_in_tile + 1) : kv_len;

    const int gq0 = q_base + r0;
    const int gq1 = q_base + r1;

    const bool is_sparse = TRIANGLE && (causal_offset >= 0) && (q_base + BR <= q_len - last_full_tokens);
    const int sink_end = is_sparse
        ? ((sink_tokens > 0) ? min(k_limit, ((sink_tokens + BC - 1) & ~(BC - 1))) : 0)
        : 0;
    const int win_raw = causal_offset + q_base - window_tokens;
    const int k_win_start = is_sparse
        ? max(sink_end, (win_raw > 0) ? (win_raw & ~(BC - 1)) : 0)
        : 0;
    const int k0_init = (is_sparse && sink_end == 0) ? k_win_start : 0;
    auto next_k_block = [&](int cur_k0) -> int {
        int nk = cur_k0 + BC;
        if constexpr (TRIANGLE) {
            if (is_sparse && nk == sink_end && k_win_start > sink_end) {
                nk = k_win_start;
            }
        }
        return nk;
    };

    if (k0_init < k_limit) {
        fa2_load_kv_full_br64_async<HD>(sm.sh_KV[0], k_head, k0_init, kv_len, kv_row_stride, tid);
    }
    fa2_cp_async_wait_all();
    __syncthreads();

    for (int k0 = k0_init; k0 < k_limit; k0 = next_k_block(k0)) {
        fa2_load_kv_full_br64_async<HD>(sm.sh_KV[1], v_head, k0, kv_len, kv_row_stride, tid);

        union {
            float s[BC_TILES][4];
            uint32_t p[BC_KSTEPS][4];
        } sp;
        auto& s_acc = sp.s;
        auto& p_reg = sp.p;
        #pragma unroll
        for (int nt = 0; nt < BC_TILES; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }

        fa2_qk_full_br64_mma<HD, BC_KSTEPS, BC_TILES>(
            s_acc, sm.sh_Q, sm.sh_KV[0], a_r, a_lane_hi, k_lane_r, k_lane_c8);

        float rl0 = 0.0f;
        float rl1 = 0.0f;
        fa2_online_softmax_pack_p<BR, BC, BC_TILES, BC_KSTEPS, O_TILES>(
            s_acc, p_reg, o_acc, m_i, l_i, rl0, rl1,
            k0, k0_init, q_base, q_len, kv_len, causal_offset,
            gq0, gq1, t_in_grp, sm_scale_log2);

        if constexpr (SCORED) {
            if (score_smem_blks > 0 && k0 > 0) {
                const int blk = k0 >> 6;
                if (blk < score_smem_blks && t_in_grp == 0) {
                    const float lb0 = (gq0 < q_len && rl0 > 0.0f) ? (m_i[0] + fa2_log2f(rl0)) : -INFINITY;
                    const float lb1 = (gq1 < q_len && rl1 > 0.0f) ? (m_i[1] + fa2_log2f(rl1)) : -INFINITY;
                    sh_row_lse[blk * BR + r0] = __float2half_rn(lb0);
                    sh_row_lse[blk * BR + r1] = __float2half_rn(lb1);
                }
            }
        }

        fa2_cp_async_wait_all();
        __syncthreads();

        const int next_k0 = next_k_block(k0);
        if (next_k0 < k_limit) {
            fa2_load_kv_full_br64_async<HD>(sm.sh_KV[0], k_head, next_k0, kv_len, kv_row_stride, tid);
        }

        fa2_pv_full_br64_mma<HD, BC_KSTEPS, NBLOCKS, O_TILES>(
            o_acc, p_reg, sm.sh_KV[1], v_lane_r16, a_lane_hi);

        if (next_k0 < k_limit) {
            fa2_cp_async_wait_all();
            __syncthreads();
        }
    }

    if constexpr (SCORED) {
        if (d_block_scores_u32 != nullptr || d_block_scores != nullptr) {
            fa2_emit_scored_epilogue<BR, HD, 128>(
                sm.sh_Q, reinterpret_cast<float*>(sm.sh_KV[1]), sh_row_lse, k_head,
                q_base, q_len, kv_len, HD, kv_row_stride, causal_offset, sm_scale_log2,
                k_limit, score_smem_blks, r0, r1, gq0, gq1,
                m_i[0], m_i[1], l_i[0], l_i[1], tid, warp_id, lane, t_in_grp,
                d_block_scores, d_block_scores_u32);
        }
    }

    float inv_l0 = (l_i[0] > 0.0f) ? (1.0f / l_i[0]) : 0.0f;
    float inv_l1 = (l_i[1] > 0.0f) ? (1.0f / l_i[1]) : 0.0f;
    if ((((uintptr_t)out_f16 & 15u) == 0u) && ((q_row_stride & 7) == 0)) {
        __syncthreads();
        #pragma unroll
        for (int ot = 0; ot < O_TILES; ++ot) {
            int d0 = ot * 8 + (t_in_grp << 1);
            *reinterpret_cast<half2*>(&sm.sh_KV[0][r0][d0]) =
                __floats2half2_rn(o_acc[ot][0] * inv_l0, o_acc[ot][1] * inv_l0);
            *reinterpret_cast<half2*>(&sm.sh_KV[0][r1][d0]) =
                __floats2half2_rn(o_acc[ot][2] * inv_l1, o_acc[ot][3] * inv_l1);
        }
        __syncthreads();
        constexpr int VECS_PER_ROW = HD >> 3;
        constexpr int TOTAL_VECS = 64 * VECS_PER_ROW;
        for (int idx = tid; idx < TOTAL_VECS; idx += 128) {
            int r = idx / VECS_PER_ROW;
            int v = idx - r * VECS_PER_ROW;
            int gq = q_base + r;
            if (gq < q_len) {
                half* dst = out_f16 + (int64_t)gq * q_row_stride + (int64_t)qh * HD + (v << 3);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&sm.sh_KV[0][r][v << 3]);
            }
        }
    } else {
        half* dst0 = (gq0 < q_len) ? (out_f16 + (int64_t)gq0 * q_row_stride + (int64_t)qh * HD) : nullptr;
        half* dst1 = (gq1 < q_len) ? (out_f16 + (int64_t)gq1 * q_row_stride + (int64_t)qh * HD) : nullptr;
        #pragma unroll
        for (int ot = 0; ot < O_TILES; ++ot) {
            int d0 = ot * 8 + (t_in_grp << 1);
            if (dst0) {
                *reinterpret_cast<half2*>(dst0 + d0) =
                    __floats2half2_rn(o_acc[ot][0] * inv_l0, o_acc[ot][1] * inv_l0);
            }
            if (dst1) {
                *reinterpret_cast<half2*>(dst1 + d0) =
                    __floats2half2_rn(o_acc[ot][2] * inv_l1, o_acc[ot][3] * inv_l1);
            }
        }
    }
}

constexpr int32_t kFa2DetBlockScoresCap = 8192;

uint32_t* get_fa2_block_scores_u32_buf(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<uint32_t>(
        s_slots, s_retired, s_mu, nullptr, 0u, (size_t)kFa2DetBlockScoresCap, false, stream);
}

__global__ void fa2_add_fixed_block_scores_kernel(
    float* __restrict__ d_block_scores,
    const uint32_t* __restrict__ d_block_scores_u32,
    int32_t num_blocks)
{
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < num_blocks) {
        d_block_scores[idx] += (float)d_block_scores_u32[idx] * (1.0f / 1024.0f);
    }
}

template <bool TRIANGLE, bool SCORED>
es_status_t fa2_prefill_dispatch(
    const void* q_f16,
    const void* k_flat_f16,
    const void* v_flat_f16,
    void* out_f16,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset,
    int32_t sink_tokens,
    int32_t window_tokens,
    int32_t last_full_tokens,
    float* d_block_scores,
    es_stream_t stream)
{
    if (!q_f16 || !k_flat_f16 || !v_flat_f16 || !out_f16 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256) {
        return ES_ERR_INVALID_ARG;
    }
    if (q_len <= 0 || kv_len <= 0) return ES_OK;
    const int64_t q_tiles_br64 = ((int64_t)q_len + 63) / 64;
    const int64_t q_tiles_br128 = ((int64_t)q_len + 127) / 128;
    if (q_tiles_br128 > 65535) return ES_ERR_INVALID_ARG;
    uint32_t* d_scores_u32 = nullptr;
    const int32_t num_score_blocks = (kv_len + 63) >> 6;
    if constexpr (SCORED) {
        if (d_block_scores != nullptr && num_score_blocks > 0 && num_score_blocks <= kFa2DetBlockScoresCap) {
            d_scores_u32 = get_fa2_block_scores_u32_buf((cudaStream_t)stream);
            if (d_scores_u32 != nullptr) {
                if (cudaMemsetAsync(d_scores_u32, 0, (size_t)num_score_blocks * sizeof(uint32_t), (cudaStream_t)stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            }
        }
    }
    const int64_t ctas_br128 = (int64_t)num_q_heads * q_tiles_br128;
    int sm_count = 128;
    {
        static std::atomic<int> cached_sm[16];
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
            int v = cached_sm[dev].load(std::memory_order_relaxed);
            if (v > 0) {
                sm_count = v;
            } else {
                int sm = 0;
                if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
                    cached_sm[dev].store(sm, std::memory_order_relaxed);
                    sm_count = sm;
                }
            }
        }
    }
    const bool aligned16 = ((((uintptr_t)q_f16 | (uintptr_t)k_flat_f16 | (uintptr_t)v_flat_f16) & 15u) == 0u) &&
                           (((uintptr_t)out_f16 & 3u) == 0u);
    if (head_dim <= 128) {
        if (head_dim == 128 && aligned16 && ctas_br128 < sm_count && q_tiles_br64 <= 65535) {
            size_t smem_br64_128 = 0;
            const int32_t s_blks = fa2_score_smem_plan(
                sizeof(Fa2FlatSmemBr64<128>), 64, num_score_blocks, SCORED && d_block_scores != nullptr, smem_br64_128);
            static std::atomic<size_t> attr_br64_128_cap[16];
            if (!fa2_ensure_smem_attr(attr_br64_128_cap,
                    flash_attn_prefill_flat_f16_br64_kernel<128, 2, TRIANGLE, SCORED>, smem_br64_128)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)num_q_heads, (unsigned)((q_len + 63) / 64), 1u);
            flash_attn_prefill_flat_f16_br64_kernel<128, 2, TRIANGLE, SCORED><<<grid, 128u, smem_br64_128, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_flat_f16, (const half*)v_flat_f16, (half*)out_f16,
                q_len, kv_len, num_q_heads, num_kv_heads, sm_scale, causal_offset,
                sink_tokens, window_tokens, last_full_tokens, d_block_scores, d_scores_u32, s_blks);
        } else {
            size_t smem_128 = 0;
            const int32_t s_blks = fa2_score_smem_plan(
                sizeof(Fa2FlatSmem<128, 64>), 128, num_score_blocks, SCORED && d_block_scores != nullptr, smem_128);
            static std::atomic<size_t> attr_128_cap[16];
            if (!fa2_ensure_smem_attr(attr_128_cap,
                    flash_attn_prefill_flat_f16_kernel<128, 64, 2, TRIANGLE, SCORED>, smem_128)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)num_q_heads, (unsigned)((q_len + 127) / 128), 1u);
            flash_attn_prefill_flat_f16_kernel<128, 64, 2, TRIANGLE, SCORED><<<grid, 256u, smem_128, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_flat_f16, (const half*)v_flat_f16, (half*)out_f16,
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal_offset,
                sink_tokens, window_tokens, last_full_tokens, d_block_scores, d_scores_u32, s_blks);
        }
    } else {
        if (head_dim == 256 && aligned16 && ctas_br128 < sm_count && q_tiles_br64 <= 65535) {
            size_t smem_br64_256 = 0;
            const int32_t s_blks = fa2_score_smem_plan(
                sizeof(Fa2FlatSmemBr64<256>), 64, num_score_blocks, SCORED && d_block_scores != nullptr, smem_br64_256);
            static std::atomic<size_t> attr_br64_256_cap[16];
            if (!fa2_ensure_smem_attr(attr_br64_256_cap,
                    flash_attn_prefill_flat_f16_br64_kernel<256, 1, TRIANGLE, SCORED>, smem_br64_256)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)num_q_heads, (unsigned)((q_len + 63) / 64), 1u);
            flash_attn_prefill_flat_f16_br64_kernel<256, 1, TRIANGLE, SCORED><<<grid, 128u, smem_br64_256, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_flat_f16, (const half*)v_flat_f16, (half*)out_f16,
                q_len, kv_len, num_q_heads, num_kv_heads, sm_scale, causal_offset,
                sink_tokens, window_tokens, last_full_tokens, d_block_scores, d_scores_u32, s_blks);
        } else {
            size_t smem_256 = 0;
            const int32_t s_blks = fa2_score_smem_plan(
                sizeof(Fa2FlatSmem<256, 64>), 128, num_score_blocks, SCORED && d_block_scores != nullptr, smem_256);
            static std::atomic<size_t> attr_256_cap[16];
            if (!fa2_ensure_smem_attr(attr_256_cap,
                    flash_attn_prefill_flat_f16_kernel<256, 64, 1, TRIANGLE, SCORED>, smem_256)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)num_q_heads, (unsigned)((q_len + 127) / 128), 1u);
            flash_attn_prefill_flat_f16_kernel<256, 64, 1, TRIANGLE, SCORED><<<grid, 256u, smem_256, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_flat_f16, (const half*)v_flat_f16, (half*)out_f16,
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal_offset,
                sink_tokens, window_tokens, last_full_tokens, d_block_scores, d_scores_u32, s_blks);
        }
    }
    if constexpr (SCORED) {
        if (d_scores_u32 != nullptr) {
            fa2_add_fixed_block_scores_kernel<<<(unsigned)((num_score_blocks + 255) / 256), 256u, 0, (cudaStream_t)stream>>>(
                d_block_scores, d_scores_u32, num_score_blocks);
        }
    }
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" {

es_status_t es_flash_attn_prefill_flat_f16(
    const void* q_f16,
    const void* k_flat_f16,
    const void* v_flat_f16,
    void* out_f16,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset,
    es_stream_t stream)
{
    return fa2_prefill_dispatch<false, false>(
        q_f16, k_flat_f16, v_flat_f16, out_f16,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
        sm_scale, causal_offset, 0, 0, 0, nullptr, stream);
}

es_status_t es_flash_attn_prefill_triangle_f16(
    const void* q_f16,
    const void* k_flat_f16,
    const void* v_flat_f16,
    void* out_f16,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset,
    int32_t sink_tokens,
    int32_t window_tokens,
    int32_t last_full_tokens,
    es_stream_t stream)
{
    if (sink_tokens < 0 || window_tokens < 0 || last_full_tokens < 0) {
        return ES_ERR_INVALID_ARG;
    }
    return fa2_prefill_dispatch<true, false>(
        q_f16, k_flat_f16, v_flat_f16, out_f16,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
        sm_scale, causal_offset, sink_tokens, window_tokens, last_full_tokens, nullptr, stream);
}

es_status_t es_flash_attn_prefill_scored_f16(
    const void* q_f16,
    const void* k_flat_f16,
    const void* v_flat_f16,
    void* out_f16,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal_offset,
    float* d_block_scores,
    es_stream_t stream)
{
    return fa2_prefill_dispatch<false, true>(
        q_f16, k_flat_f16, v_flat_f16, out_f16,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim,
        sm_scale, causal_offset, 0, 0, 0, d_block_scores, stream);
}

}  // extern "C"
