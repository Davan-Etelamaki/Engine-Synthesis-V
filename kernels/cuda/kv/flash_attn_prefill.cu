#include "sealkv_common.cuh"

namespace {

__device__ __forceinline__ float fa2_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int fa2_swz_col8(int row, int col8) {
    return (col8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ uint32_t fa2_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void fa2_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t saddr = fa2_smem_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void fa2_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fa2_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int BC, int D_HALF>
__device__ __forceinline__ void fa2_load_kv_half_async(
    half (&dst_buf)[BC][D_HALF],
    const half* __restrict__ src_head,
    int k0, int d0,
    int kv_len, int head_dim, int64_t kv_row_stride,
    bool fast_aligned, int tid)
{
    constexpr int VECS_PER_ROW = D_HALF / 8;
    constexpr int TOTAL_VECS = BC * VECS_PER_ROW;
    constexpr int VEC_SHIFT = (VECS_PER_ROW == 16) ? 4 : 3;
    constexpr int VEC_MASK = VECS_PER_ROW - 1;

    if (fast_aligned && (k0 + BC <= kv_len)) {
        const int c8 = tid & VEC_MASK;
        const int gd = d0 + (c8 << 3);
        const int r_step = 256 >> VEC_SHIFT;
        int kr = tid >> VEC_SHIFT;
        const half* src = src_head + (int64_t)(k0 + kr) * kv_row_stride + gd;
        const int64_t ptr_step = (int64_t)r_step * kv_row_stride;
        #pragma unroll
        for (int i = 0; i < TOTAL_VECS / 256; ++i) {
            half* dst = &dst_buf[kr][fa2_swz_col8(kr, c8)];
            fa2_cp_async_16(dst, src);
            kr += r_step;
            src += ptr_step;
        }
    } else {
        for (int v = tid; v < TOTAL_VECS; v += 256) {
            int kr = v >> VEC_SHIFT;
            int c8 = v & VEC_MASK;
            int gk = k0 + kr;
            int gd = d0 + (c8 << 3);
            half* dst = &dst_buf[kr][fa2_swz_col8(kr, c8)];
            if (gk < kv_len && gd + 7 < head_dim && fast_aligned) {
                fa2_cp_async_16(dst, src_head + (int64_t)gk * kv_row_stride + gd);
            } else if (gk < kv_len && gd < head_dim) {
                const half* src = src_head + (int64_t)gk * kv_row_stride + gd;
                for (int e = 0; e < 8; ++e) {
                    dst[e] = (gd + e < head_dim) ? src[e] : __float2half_rn(0.0f);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    fa2_cp_async_commit();
}

__device__ __forceinline__ void fa2_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void fa2_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void fa2_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

template <int HD, int BC>
struct Fa2FlatSmem {
    alignas(16) half sh_Q[128][HD];
    alignas(16) half sh_KV[2][BC][HD / 2];
};

template <int HD, int BC, int MIN_CTAS, bool TRIANGLE = false, bool SCORED = false>
__global__ __launch_bounds__(256, MIN_CTAS) void flash_attn_prefill_flat_f16_kernel(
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
    uint32_t* __restrict__ d_block_scores_u32 = nullptr)
{
    extern __shared__ char smem_raw[];
    Fa2FlatSmem<HD, BC>& sm = *reinterpret_cast<Fa2FlatSmem<HD, BC>*>(smem_raw);

    constexpr int BR = 128;
    constexpr int D_HALF = HD / 2;
    constexpr int BC_TILES = BC / 8;         // 8 (BC=64)
    constexpr int BC_KSTEPS = BC / 16;       // 4 (BC=64)
    constexpr int O_TILES = HD / 8;          // 32 (HD=256) or 16 (HD=128)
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
        o_acc[t][0] = 0.0f; o_acc[t][1] = 0.0f;
        o_acc[t][2] = 0.0f; o_acc[t][3] = 0.0f;
    }

    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    const int q_max_in_tile = min(q_base + BR - 1, q_len - 1);
    const int k_limit = (causal_offset >= 0) ? min(kv_len, causal_offset + q_max_in_tile + 1) : kv_len;

    const int gq0 = q_base + r0;
    const int gq1 = q_base + r1;
    const int max_k0 = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + gq0) : (kv_len - 1);
    const int max_k1 = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + gq1) : (kv_len - 1);

    const int a_r = m0 + (lane & 15);
    const int a_lane_hi = lane >> 4;
    const int k_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int k_lane_c8 = (lane >> 3) & 1;
    const int v_lane_r16 = lane & 15;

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

        float s_acc[BC_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < BC_TILES; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }

        // QK^T half 0 (d = 0 .. D_HALF - 1) from sh_KV[0], pipelining Q & K across ks.
        {
            uint32_t qa0, qa1, qa2, qa3;
            fa2_ldmatrix_x4(qa0, qa1, qa2, qa3,
                            fa2_smem_u32(&sm.sh_Q[a_r][fa2_swz_col8(a_r, a_lane_hi)]));
            uint32_t kb0, kb1, kb2, kb3;
            fa2_ldmatrix_x4(kb0, kb1, kb2, kb3,
                            fa2_smem_u32(&sm.sh_KV[0][k_lane_r][fa2_swz_col8(k_lane_r, k_lane_c8)]));
            #pragma unroll
            for (int ks = 0; ks < D_HALF; ks += 16) {
                const int b_c8 = (ks >> 3) + k_lane_c8;
                const bool has_next_ks = (ks + 16 < D_HALF);
                uint32_t nqa0, nqa1, nqa2, nqa3;
                #pragma unroll
                for (int nb = 0; nb < BC_KSTEPS; ++nb) {
                    uint32_t nkb0, nkb1, nkb2, nkb3;
                    if (nb + 1 < BC_KSTEPS) {
                        int nbr = (nb + 1) * 16 + k_lane_r;
                        fa2_ldmatrix_x4(nkb0, nkb1, nkb2, nkb3,
                                        fa2_smem_u32(&sm.sh_KV[0][nbr][fa2_swz_col8(nbr, b_c8)]));
                    } else if (has_next_ks) {
                        int na_c8 = ((ks + 16) >> 3) + a_lane_hi;
                        fa2_ldmatrix_x4(nqa0, nqa1, nqa2, nqa3,
                                        fa2_smem_u32(&sm.sh_Q[a_r][fa2_swz_col8(a_r, na_c8)]));
                        int nb_c8 = ((ks + 16) >> 3) + k_lane_c8;
                        fa2_ldmatrix_x4(nkb0, nkb1, nkb2, nkb3,
                                        fa2_smem_u32(&sm.sh_KV[0][k_lane_r][fa2_swz_col8(k_lane_r, nb_c8)]));
                    }
                    int nt0 = nb * 2;
                    int nt1 = nt0 + 1;
                    fa2_mma_m16n8k16(s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                                     qa0, qa1, qa2, qa3, kb0, kb1,
                                     s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3]);
                    fa2_mma_m16n8k16(s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                                     qa0, qa1, qa2, qa3, kb2, kb3,
                                     s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3]);
                    if (nb + 1 < BC_KSTEPS || has_next_ks) {
                        kb0 = nkb0; kb1 = nkb1; kb2 = nkb2; kb3 = nkb3;
                    }
                }
                if (has_next_ks) {
                    qa0 = nqa0; qa1 = nqa1; qa2 = nqa2; qa3 = nqa3;
                }
            }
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

        // QK^T half 1 (d = D_HALF .. HD - 1) from sh_KV[1], pipelining Q & K across ks.
        if (ALWAYS_TWO_HALVES || D_HALF < head_dim) {
            uint32_t qa0, qa1, qa2, qa3;
            fa2_ldmatrix_x4(qa0, qa1, qa2, qa3,
                            fa2_smem_u32(&sm.sh_Q[a_r][fa2_swz_col8(a_r, (D_HALF >> 3) + a_lane_hi)]));
            uint32_t kb0, kb1, kb2, kb3;
            fa2_ldmatrix_x4(kb0, kb1, kb2, kb3,
                            fa2_smem_u32(&sm.sh_KV[1][k_lane_r][fa2_swz_col8(k_lane_r, k_lane_c8)]));
            #pragma unroll
            for (int ks = 0; ks < D_HALF; ks += 16) {
                const int b_c8 = (ks >> 3) + k_lane_c8;
                const bool has_next_ks = (ks + 16 < D_HALF);
                uint32_t nqa0, nqa1, nqa2, nqa3;
                #pragma unroll
                for (int nb = 0; nb < BC_KSTEPS; ++nb) {
                    uint32_t nkb0, nkb1, nkb2, nkb3;
                    if (nb + 1 < BC_KSTEPS) {
                        int nbr = (nb + 1) * 16 + k_lane_r;
                        fa2_ldmatrix_x4(nkb0, nkb1, nkb2, nkb3,
                                        fa2_smem_u32(&sm.sh_KV[1][nbr][fa2_swz_col8(nbr, b_c8)]));
                    } else if (has_next_ks) {
                        int na_c8 = ((D_HALF + ks + 16) >> 3) + a_lane_hi;
                        fa2_ldmatrix_x4(nqa0, nqa1, nqa2, nqa3,
                                        fa2_smem_u32(&sm.sh_Q[a_r][fa2_swz_col8(a_r, na_c8)]));
                        int nb_c8 = ((ks + 16) >> 3) + k_lane_c8;
                        fa2_ldmatrix_x4(nkb0, nkb1, nkb2, nkb3,
                                        fa2_smem_u32(&sm.sh_KV[1][k_lane_r][fa2_swz_col8(k_lane_r, nb_c8)]));
                    }
                    int nt0 = nb * 2;
                    int nt1 = nt0 + 1;
                    fa2_mma_m16n8k16(s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                                     qa0, qa1, qa2, qa3, kb0, kb1,
                                     s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3]);
                    fa2_mma_m16n8k16(s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                                     qa0, qa1, qa2, qa3, kb2, kb3,
                                     s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3]);
                    if (nb + 1 < BC_KSTEPS || has_next_ks) {
                        kb0 = nkb0; kb1 = nkb1; kb2 = nkb2; kb3 = nkb3;
                    }
                }
                if (has_next_ks) {
                    qa0 = nqa0; qa1 = nqa1; qa2 = nqa2; qa3 = nqa3;
                }
            }
        }

        // 3. Causal mask + warp-local online softmax + register P packing (0 SMEM, 0 barriers).
        const bool full_tile = (k0 + BC <= kv_len) && (q_base + BR <= q_len) &&
                               (causal_offset < 0 || (k0 + BC - 1 <= causal_offset + q_base));
        float rm0 = -1e30f;
        float rm1 = -1e30f;
        if (full_tile) {
            #pragma unroll
            for (int nt = 0; nt < BC_TILES; ++nt) {
                rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
            rm0 *= sm_scale_log2;
            rm1 *= sm_scale_log2;
        } else {
            #pragma unroll
            for (int nt = 0; nt < BC_TILES; ++nt) {
                int gk0 = k0 + nt * 8 + (t_in_grp << 1);
                int gk1 = gk0 + 1;
                s_acc[nt][0] = (gq0 < q_len && gk0 <= max_k0) ? (s_acc[nt][0] * sm_scale_log2) : -1e30f;
                s_acc[nt][1] = (gq0 < q_len && gk1 <= max_k0) ? (s_acc[nt][1] * sm_scale_log2) : -1e30f;
                s_acc[nt][2] = (gq1 < q_len && gk0 <= max_k1) ? (s_acc[nt][2] * sm_scale_log2) : -1e30f;
                s_acc[nt][3] = (gq1 < q_len && gk1 <= max_k1) ? (s_acc[nt][3] * sm_scale_log2) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
        }

        float m_new0 = fmaxf(m_i[0], rm0);
        float m_new1 = fmaxf(m_i[1], rm1);
        float alpha0 = (m_i[0] > -1e29f && m_new0 > -1e29f) ? fa2_exp2f(m_i[0] - m_new0) : 0.0f;
        float alpha1 = (m_i[1] > -1e29f && m_new1 > -1e29f) ? fa2_exp2f(m_i[1] - m_new1) : 0.0f;

        // Skip O rescaling on first block (o_acc is 0) and on tiles where no row in the warp raised its max.
        if (k0 > k0_init) {
            if (__any_sync(0xFFFFFFFFu, m_new0 > m_i[0])) {
                #pragma unroll
                for (int t = 0; t < O_TILES; ++t) {
                    o_acc[t][0] *= alpha0;
                    o_acc[t][1] *= alpha0;
                }
            }
            if (__any_sync(0xFFFFFFFFu, m_new1 > m_i[1])) {
                #pragma unroll
                for (int t = 0; t < O_TILES; ++t) {
                    o_acc[t][2] *= alpha1;
                    o_acc[t][3] *= alpha1;
                }
            }
        }

        uint32_t p_reg[BC_KSTEPS][4];
        float rl0 = 0.0f;
        float rl1 = 0.0f;
        const float neg_m0 = -m_new0;
        const float neg_m1 = -m_new1;
        if (full_tile) {
            #pragma unroll
            for (int ks = 0; ks < BC_KSTEPS; ++ks) {
                int nt0 = ks * 2;
                int nt1 = nt0 + 1;
                float p00 = fa2_exp2f(fmaf(s_acc[nt0][0], sm_scale_log2, neg_m0));
                float p01 = fa2_exp2f(fmaf(s_acc[nt0][1], sm_scale_log2, neg_m0));
                float p02 = fa2_exp2f(fmaf(s_acc[nt0][2], sm_scale_log2, neg_m1));
                float p03 = fa2_exp2f(fmaf(s_acc[nt0][3], sm_scale_log2, neg_m1));
                float p10 = fa2_exp2f(fmaf(s_acc[nt1][0], sm_scale_log2, neg_m0));
                float p11 = fa2_exp2f(fmaf(s_acc[nt1][1], sm_scale_log2, neg_m0));
                float p12 = fa2_exp2f(fmaf(s_acc[nt1][2], sm_scale_log2, neg_m1));
                float p13 = fa2_exp2f(fmaf(s_acc[nt1][3], sm_scale_log2, neg_m1));
                rl0 += (p00 + p01) + (p10 + p11);
                rl1 += (p02 + p03) + (p12 + p13);
                half2 h0 = __floats2half2_rn(p00, p01);
                half2 h1 = __floats2half2_rn(p02, p03);
                half2 h2 = __floats2half2_rn(p10, p11);
                half2 h3 = __floats2half2_rn(p12, p13);
                p_reg[ks][0] = *reinterpret_cast<uint32_t*>(&h0);
                p_reg[ks][1] = *reinterpret_cast<uint32_t*>(&h1);
                p_reg[ks][2] = *reinterpret_cast<uint32_t*>(&h2);
                p_reg[ks][3] = *reinterpret_cast<uint32_t*>(&h3);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < BC_KSTEPS; ++ks) {
                int nt0 = ks * 2;
                int nt1 = nt0 + 1;
                float p00 = (s_acc[nt0][0] > -1e29f) ? fa2_exp2f(s_acc[nt0][0] + neg_m0) : 0.0f;
                float p01 = (s_acc[nt0][1] > -1e29f) ? fa2_exp2f(s_acc[nt0][1] + neg_m0) : 0.0f;
                float p02 = (s_acc[nt0][2] > -1e29f) ? fa2_exp2f(s_acc[nt0][2] + neg_m1) : 0.0f;
                float p03 = (s_acc[nt0][3] > -1e29f) ? fa2_exp2f(s_acc[nt0][3] + neg_m1) : 0.0f;
                float p10 = (s_acc[nt1][0] > -1e29f) ? fa2_exp2f(s_acc[nt1][0] + neg_m0) : 0.0f;
                float p11 = (s_acc[nt1][1] > -1e29f) ? fa2_exp2f(s_acc[nt1][1] + neg_m0) : 0.0f;
                float p12 = (s_acc[nt1][2] > -1e29f) ? fa2_exp2f(s_acc[nt1][2] + neg_m1) : 0.0f;
                float p13 = (s_acc[nt1][3] > -1e29f) ? fa2_exp2f(s_acc[nt1][3] + neg_m1) : 0.0f;
                rl0 += (p00 + p01) + (p10 + p11);
                rl1 += (p02 + p03) + (p12 + p13);
                half2 h0 = __floats2half2_rn(p00, p01);
                half2 h1 = __floats2half2_rn(p02, p03);
                half2 h2 = __floats2half2_rn(p10, p11);
                half2 h3 = __floats2half2_rn(p12, p13);
                p_reg[ks][0] = *reinterpret_cast<uint32_t*>(&h0);
                p_reg[ks][1] = *reinterpret_cast<uint32_t*>(&h1);
                p_reg[ks][2] = *reinterpret_cast<uint32_t*>(&h2);
                p_reg[ks][3] = *reinterpret_cast<uint32_t*>(&h3);
            }
        }
        rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 1);
        rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 2);
        rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 1);
        rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 2);
        l_i[0] = l_i[0] * alpha0 + rl0;
        l_i[1] = l_i[1] * alpha1 + rl1;
        m_i[0] = m_new0;
        m_i[1] = m_new1;

        if constexpr (SCORED) {
            if ((d_block_scores_u32 != nullptr || d_block_scores != nullptr) && k0 > 0) {
                float row_w = 0.0f;
                if (t_in_grp == 0) {
                    if (gq0 < q_len && l_i[0] > 0.0f) row_w += rl0 / l_i[0];
                    if (gq1 < q_len && l_i[1] > 0.0f) row_w += rl1 / l_i[1];
                }
                row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 4);
                row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 8);
                row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 16);
                if (lane == 0 && row_w > 0.0f) {
                    if (d_block_scores_u32 != nullptr) {
                        atomicAdd(&d_block_scores_u32[k0 >> 6], __float2uint_rn(row_w * 1024.0f));
                    } else {
                        atomicAdd(&d_block_scores[k0 >> 6], row_w);
                    }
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

        // 4a. O[16, 0..D_HALF-1] += P[16, BC] @ V[BC, 0..D_HALF-1] from sh_KV[0], pipelining V across ks.
        {
            uint32_t vb0, vb1, vb2, vb3;
            fa2_ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
                                  fa2_smem_u32(&sm.sh_KV[0][v_lane_r16][fa2_swz_col8(v_lane_r16, a_lane_hi)]));
            #pragma unroll
            for (int ks = 0; ks < BC_KSTEPS; ++ks) {
                const int vr = ks * 16 + v_lane_r16;
                const bool has_next_ks = (ks + 1 < BC_KSTEPS);
                uint32_t pa0 = p_reg[ks][0];
                uint32_t pa1 = p_reg[ks][1];
                uint32_t pa2 = p_reg[ks][2];
                uint32_t pa3 = p_reg[ks][3];
                #pragma unroll
                for (int nb = 0; nb < HALF_NBLOCKS; ++nb) {
                    uint32_t nvb0, nvb1, nvb2, nvb3;
                    if (nb + 1 < HALF_NBLOCKS) {
                        int nv_c8 = (nb + 1) * 2 + a_lane_hi;
                        fa2_ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3,
                                              fa2_smem_u32(&sm.sh_KV[0][vr][fa2_swz_col8(vr, nv_c8)]));
                    } else if (has_next_ks) {
                        int nvr = (ks + 1) * 16 + v_lane_r16;
                        fa2_ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3,
                                              fa2_smem_u32(&sm.sh_KV[0][nvr][fa2_swz_col8(nvr, a_lane_hi)]));
                    }
                    int ot0 = nb * 2;
                    int ot1 = ot0 + 1;
                    fa2_mma_m16n8k16(o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3],
                                     pa0, pa1, pa2, pa3, vb0, vb1,
                                     o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3]);
                    fa2_mma_m16n8k16(o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3],
                                     pa0, pa1, pa2, pa3, vb2, vb3,
                                     o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3]);
                    if (nb + 1 < HALF_NBLOCKS || has_next_ks) {
                        vb0 = nvb0; vb1 = nvb1; vb2 = nvb2; vb3 = nvb3;
                    }
                }
            }
        }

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

        // 4b. O[16, D_HALF..HD-1] += P[16, BC] @ V[BC, D_HALF..HD-1] from sh_KV[1], pipelining V across ks.
        if (ALWAYS_TWO_HALVES || D_HALF < head_dim) {
            uint32_t vb0, vb1, vb2, vb3;
            fa2_ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
                                  fa2_smem_u32(&sm.sh_KV[1][v_lane_r16][fa2_swz_col8(v_lane_r16, a_lane_hi)]));
            #pragma unroll
            for (int ks = 0; ks < BC_KSTEPS; ++ks) {
                const int vr = ks * 16 + v_lane_r16;
                const bool has_next_ks = (ks + 1 < BC_KSTEPS);
                uint32_t pa0 = p_reg[ks][0];
                uint32_t pa1 = p_reg[ks][1];
                uint32_t pa2 = p_reg[ks][2];
                uint32_t pa3 = p_reg[ks][3];
                #pragma unroll
                for (int nb = 0; nb < HALF_NBLOCKS; ++nb) {
                    uint32_t nvb0, nvb1, nvb2, nvb3;
                    if (nb + 1 < HALF_NBLOCKS) {
                        int nv_c8 = (nb + 1) * 2 + a_lane_hi;
                        fa2_ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3,
                                              fa2_smem_u32(&sm.sh_KV[1][vr][fa2_swz_col8(vr, nv_c8)]));
                    } else if (has_next_ks) {
                        int nvr = (ks + 1) * 16 + v_lane_r16;
                        fa2_ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3,
                                              fa2_smem_u32(&sm.sh_KV[1][nvr][fa2_swz_col8(nvr, a_lane_hi)]));
                    }
                    int ot0 = (HALF_NBLOCKS + nb) * 2;
                    int ot1 = ot0 + 1;
                    fa2_mma_m16n8k16(o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3],
                                     pa0, pa1, pa2, pa3, vb0, vb1,
                                     o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3]);
                    fa2_mma_m16n8k16(o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3],
                                     pa0, pa1, pa2, pa3, vb2, vb3,
                                     o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3]);
                    if (nb + 1 < HALF_NBLOCKS || has_next_ks) {
                        vb0 = nvb0; vb1 = nvb1; vb2 = nvb2; vb3 = nvb3;
                    }
                }
            }
        }

        // Wait for K(next_k0, d=0..D_HALF-1) in sh_KV[0]; barrier frees sh_KV[1].
        if (next_k0 < k_limit) {
            fa2_cp_async_wait_all();
            __syncthreads();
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
                    if (d0 + 1 < head_dim) dst0[d0 + 1] = __float2half_rn(o_acc[ot][1] * inv_l0);
                }
            }
            if (dst1 && d0 < head_dim) {
                if (out_vec2_ok && d0 + 1 < head_dim) {
                    *reinterpret_cast<half2*>(dst1 + d0) =
                        __floats2half2_rn(o_acc[ot][2] * inv_l1, o_acc[ot][3] * inv_l1);
                } else {
                    dst1[d0] = __float2half_rn(o_acc[ot][2] * inv_l1);
                    if (d0 + 1 < head_dim) dst1[d0 + 1] = __float2half_rn(o_acc[ot][3] * inv_l1);
                }
            }
        }
    }
}

// Low-CTA (short/medium prefill) 2-barrier full-HD kernel: BR=64, BC=64, 128 threads (4 warps).
// Doubles CTA count vs BR=128 to saturate high-SM GPUs and cuts per-KV-tile barriers from 4 to 2.
template <int HD>
struct Fa2FlatSmemBr64 {
    alignas(16) half sh_Q[64][HD];
    alignas(16) half sh_KV[2][64][HD];
};

template <int HD>
__device__ __forceinline__ void fa2_load_kv_full_br64_async(
    half (&dst_buf)[64][HD],
    const half* __restrict__ src_head,
    int k0, int kv_len, int64_t kv_row_stride, int tid)
{
    constexpr int VECS_PER_ROW = HD / 8;         // 32 (HD=256) or 16 (HD=128)
    constexpr int VEC_SHIFT = (VECS_PER_ROW == 32) ? 5 : 4;
    constexpr int VEC_MASK = VECS_PER_ROW - 1;
    constexpr int R_STEP = 128 >> VEC_SHIFT;     // 4 (HD=256) or 8 (HD=128)
    constexpr int ITERS = 64 / R_STEP;           // 16 (HD=256) or 8 (HD=128)
    const int c8 = tid & VEC_MASK;
    int kr = tid >> VEC_SHIFT;
    if (k0 + 64 <= kv_len) {
        const half* src = src_head + (int64_t)(k0 + kr) * kv_row_stride + (c8 << 3);
        const int64_t ptr_step = (int64_t)R_STEP * kv_row_stride;
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            fa2_cp_async_16(&dst_buf[kr][fa2_swz_col8(kr, c8)], src);
            kr += R_STEP;
            src += ptr_step;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            half* dst = &dst_buf[kr][fa2_swz_col8(kr, c8)];
            if (k0 + kr < kv_len) {
                fa2_cp_async_16(dst, src_head + (int64_t)(k0 + kr) * kv_row_stride + (c8 << 3));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            kr += R_STEP;
        }
    }
    fa2_cp_async_commit();
}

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
    uint32_t* __restrict__ d_block_scores_u32 = nullptr)
{
    extern __shared__ char smem_raw[];
    Fa2FlatSmemBr64<HD>& sm = *reinterpret_cast<Fa2FlatSmemBr64<HD>*>(smem_raw);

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
        o_acc[t][0] = 0.0f; o_acc[t][1] = 0.0f;
        o_acc[t][2] = 0.0f; o_acc[t][3] = 0.0f;
    }

    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    const int q_max_in_tile = min(q_base + BR - 1, q_len - 1);
    const int k_limit = (causal_offset >= 0) ? min(kv_len, causal_offset + q_max_in_tile + 1) : kv_len;

    const int gq0 = q_base + r0;
    const int gq1 = q_base + r1;
    const int max_k0 = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + gq0) : (kv_len - 1);
    const int max_k1 = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + gq1) : (kv_len - 1);

    const int a_r = m0 + (lane & 15);
    const int a_lane_hi = lane >> 4;
    const int k_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int k_lane_c8 = (lane >> 3) & 1;
    const int v_lane_r16 = lane & 15;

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

        float s_acc[BC_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < BC_TILES; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }

        {
            #pragma unroll 4
            for (int ks = 0; ks < HD; ks += 16) {
                int a_c8 = (ks >> 3) + a_lane_hi;
                uint32_t qa0, qa1, qa2, qa3;
                fa2_ldmatrix_x4(qa0, qa1, qa2, qa3,
                                fa2_smem_u32(&sm.sh_Q[a_r][fa2_swz_col8(a_r, a_c8)]));
                int b_c8 = (ks >> 3) + k_lane_c8;
                uint32_t kb0, kb1, kb2, kb3;
                fa2_ldmatrix_x4(kb0, kb1, kb2, kb3,
                                fa2_smem_u32(&sm.sh_KV[0][k_lane_r][fa2_swz_col8(k_lane_r, b_c8)]));
                #pragma unroll
                for (int nb = 0; nb < BC_KSTEPS; ++nb) {
                    uint32_t nkb0, nkb1, nkb2, nkb3;
                    if (nb + 1 < BC_KSTEPS) {
                        int nbr = (nb + 1) * 16 + k_lane_r;
                        fa2_ldmatrix_x4(nkb0, nkb1, nkb2, nkb3,
                                        fa2_smem_u32(&sm.sh_KV[0][nbr][fa2_swz_col8(nbr, b_c8)]));
                    }
                    int nt0 = nb * 2;
                    int nt1 = nt0 + 1;
                    fa2_mma_m16n8k16(s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                                     qa0, qa1, qa2, qa3, kb0, kb1,
                                     s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3]);
                    fa2_mma_m16n8k16(s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                                     qa0, qa1, qa2, qa3, kb2, kb3,
                                     s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3]);
                    if (nb + 1 < BC_KSTEPS) {
                        kb0 = nkb0; kb1 = nkb1; kb2 = nkb2; kb3 = nkb3;
                    }
                }
            }
        }

        const bool full_tile = (k0 + BC <= kv_len) && (q_base + BR <= q_len) &&
                               (causal_offset < 0 || (k0 + BC - 1 <= causal_offset + q_base));
        float rm0 = -1e30f;
        float rm1 = -1e30f;
        if (full_tile) {
            #pragma unroll
            for (int nt = 0; nt < BC_TILES; ++nt) {
                rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
            rm0 *= sm_scale_log2;
            rm1 *= sm_scale_log2;
        } else {
            #pragma unroll
            for (int nt = 0; nt < BC_TILES; ++nt) {
                int gk0 = k0 + nt * 8 + (t_in_grp << 1);
                int gk1 = gk0 + 1;
                s_acc[nt][0] = (gq0 < q_len && gk0 <= max_k0) ? (s_acc[nt][0] * sm_scale_log2) : -1e30f;
                s_acc[nt][1] = (gq0 < q_len && gk1 <= max_k0) ? (s_acc[nt][1] * sm_scale_log2) : -1e30f;
                s_acc[nt][2] = (gq1 < q_len && gk0 <= max_k1) ? (s_acc[nt][2] * sm_scale_log2) : -1e30f;
                s_acc[nt][3] = (gq1 < q_len && gk1 <= max_k1) ? (s_acc[nt][3] * sm_scale_log2) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
        }

        float m_new0 = fmaxf(m_i[0], rm0);
        float m_new1 = fmaxf(m_i[1], rm1);
        float alpha0 = (m_i[0] > -1e29f && m_new0 > -1e29f) ? fa2_exp2f(m_i[0] - m_new0) : 0.0f;
        float alpha1 = (m_i[1] > -1e29f && m_new1 > -1e29f) ? fa2_exp2f(m_i[1] - m_new1) : 0.0f;
        if (k0 > k0_init) {
            if (__any_sync(0xFFFFFFFFu, m_new0 > m_i[0])) {
                #pragma unroll
                for (int t = 0; t < O_TILES; ++t) { o_acc[t][0] *= alpha0; o_acc[t][1] *= alpha0; }
            }
            if (__any_sync(0xFFFFFFFFu, m_new1 > m_i[1])) {
                #pragma unroll
                for (int t = 0; t < O_TILES; ++t) { o_acc[t][2] *= alpha1; o_acc[t][3] *= alpha1; }
            }
        }

        uint32_t p_reg[BC_KSTEPS][4];
        float rl0 = 0.0f;
        float rl1 = 0.0f;
        const float neg_m0 = -m_new0;
        const float neg_m1 = -m_new1;
        if (full_tile) {
            #pragma unroll
            for (int ks = 0; ks < BC_KSTEPS; ++ks) {
                int nt0 = ks * 2, nt1 = nt0 + 1;
                float p00 = fa2_exp2f(fmaf(s_acc[nt0][0], sm_scale_log2, neg_m0));
                float p01 = fa2_exp2f(fmaf(s_acc[nt0][1], sm_scale_log2, neg_m0));
                float p02 = fa2_exp2f(fmaf(s_acc[nt0][2], sm_scale_log2, neg_m1));
                float p03 = fa2_exp2f(fmaf(s_acc[nt0][3], sm_scale_log2, neg_m1));
                float p10 = fa2_exp2f(fmaf(s_acc[nt1][0], sm_scale_log2, neg_m0));
                float p11 = fa2_exp2f(fmaf(s_acc[nt1][1], sm_scale_log2, neg_m0));
                float p12 = fa2_exp2f(fmaf(s_acc[nt1][2], sm_scale_log2, neg_m1));
                float p13 = fa2_exp2f(fmaf(s_acc[nt1][3], sm_scale_log2, neg_m1));
                rl0 += (p00 + p01) + (p10 + p11);
                rl1 += (p02 + p03) + (p12 + p13);
                half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p02, p03);
                half2 h2 = __floats2half2_rn(p10, p11), h3 = __floats2half2_rn(p12, p13);
                p_reg[ks][0] = *reinterpret_cast<uint32_t*>(&h0);
                p_reg[ks][1] = *reinterpret_cast<uint32_t*>(&h1);
                p_reg[ks][2] = *reinterpret_cast<uint32_t*>(&h2);
                p_reg[ks][3] = *reinterpret_cast<uint32_t*>(&h3);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < BC_KSTEPS; ++ks) {
                int nt0 = ks * 2, nt1 = nt0 + 1;
                float p00 = (s_acc[nt0][0] > -1e29f) ? fa2_exp2f(s_acc[nt0][0] + neg_m0) : 0.0f;
                float p01 = (s_acc[nt0][1] > -1e29f) ? fa2_exp2f(s_acc[nt0][1] + neg_m0) : 0.0f;
                float p02 = (s_acc[nt0][2] > -1e29f) ? fa2_exp2f(s_acc[nt0][2] + neg_m1) : 0.0f;
                float p03 = (s_acc[nt0][3] > -1e29f) ? fa2_exp2f(s_acc[nt0][3] + neg_m1) : 0.0f;
                float p10 = (s_acc[nt1][0] > -1e29f) ? fa2_exp2f(s_acc[nt1][0] + neg_m0) : 0.0f;
                float p11 = (s_acc[nt1][1] > -1e29f) ? fa2_exp2f(s_acc[nt1][1] + neg_m0) : 0.0f;
                float p12 = (s_acc[nt1][2] > -1e29f) ? fa2_exp2f(s_acc[nt1][2] + neg_m1) : 0.0f;
                float p13 = (s_acc[nt1][3] > -1e29f) ? fa2_exp2f(s_acc[nt1][3] + neg_m1) : 0.0f;
                rl0 += (p00 + p01) + (p10 + p11);
                rl1 += (p02 + p03) + (p12 + p13);
                half2 h0 = __floats2half2_rn(p00, p01), h1 = __floats2half2_rn(p02, p03);
                half2 h2 = __floats2half2_rn(p10, p11), h3 = __floats2half2_rn(p12, p13);
                p_reg[ks][0] = *reinterpret_cast<uint32_t*>(&h0);
                p_reg[ks][1] = *reinterpret_cast<uint32_t*>(&h1);
                p_reg[ks][2] = *reinterpret_cast<uint32_t*>(&h2);
                p_reg[ks][3] = *reinterpret_cast<uint32_t*>(&h3);
            }
        }
        rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 1);
        rl0 += __shfl_xor_sync(0xFFFFFFFFu, rl0, 2);
        rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 1);
        rl1 += __shfl_xor_sync(0xFFFFFFFFu, rl1, 2);
        l_i[0] = l_i[0] * alpha0 + rl0;
        l_i[1] = l_i[1] * alpha1 + rl1;
        m_i[0] = m_new0;
        m_i[1] = m_new1;

        if constexpr (SCORED) {
            if ((d_block_scores_u32 != nullptr || d_block_scores != nullptr) && k0 > 0) {
                float row_w = 0.0f;
                if (t_in_grp == 0) {
                    if (gq0 < q_len && l_i[0] > 0.0f) row_w += rl0 / l_i[0];
                    if (gq1 < q_len && l_i[1] > 0.0f) row_w += rl1 / l_i[1];
                }
                row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 4);
                row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 8);
                row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 16);
                if (lane == 0 && row_w > 0.0f) {
                    if (d_block_scores_u32 != nullptr) {
                        atomicAdd(&d_block_scores_u32[k0 >> 6], __float2uint_rn(row_w * 1024.0f));
                    } else {
                        atomicAdd(&d_block_scores[k0 >> 6], row_w);
                    }
                }
            }
        }

        fa2_cp_async_wait_all();
        __syncthreads();

        const int next_k0 = next_k_block(k0);
        if (next_k0 < k_limit) {
            fa2_load_kv_full_br64_async<HD>(sm.sh_KV[0], k_head, next_k0, kv_len, kv_row_stride, tid);
        }

        {
            uint32_t vb0, vb1, vb2, vb3;
            fa2_ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
                                  fa2_smem_u32(&sm.sh_KV[1][v_lane_r16][fa2_swz_col8(v_lane_r16, a_lane_hi)]));
            #pragma unroll
            for (int ks = 0; ks < BC_KSTEPS; ++ks) {
                const int vr = ks * 16 + v_lane_r16;
                const bool has_next_ks = (ks + 1 < BC_KSTEPS);
                uint32_t pa0 = p_reg[ks][0];
                uint32_t pa1 = p_reg[ks][1];
                uint32_t pa2 = p_reg[ks][2];
                uint32_t pa3 = p_reg[ks][3];
                #pragma unroll
                for (int nb = 0; nb < NBLOCKS; ++nb) {
                    uint32_t nvb0, nvb1, nvb2, nvb3;
                    if (nb + 1 < NBLOCKS) {
                        int nv_c8 = (nb + 1) * 2 + a_lane_hi;
                        fa2_ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3,
                                              fa2_smem_u32(&sm.sh_KV[1][vr][fa2_swz_col8(vr, nv_c8)]));
                    } else if (has_next_ks) {
                        int nvr = (ks + 1) * 16 + v_lane_r16;
                        fa2_ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3,
                                              fa2_smem_u32(&sm.sh_KV[1][nvr][fa2_swz_col8(nvr, a_lane_hi)]));
                    }
                    int ot0 = nb * 2;
                    int ot1 = ot0 + 1;
                    fa2_mma_m16n8k16(o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3],
                                     pa0, pa1, pa2, pa3, vb0, vb1,
                                     o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3]);
                    fa2_mma_m16n8k16(o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3],
                                     pa0, pa1, pa2, pa3, vb2, vb3,
                                     o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3]);
                    if (nb + 1 < NBLOCKS || has_next_ks) {
                        vb0 = nvb0; vb1 = nvb1; vb2 = nvb2; vb3 = nvb3;
                    }
                }
            }
        }

        if (next_k0 < k_limit) {
            fa2_cp_async_wait_all();
            __syncthreads();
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

template <typename KernelFunc>
static inline bool fa2_ensure_smem_attr(std::atomic<int> (&flags)[16], KernelFunc kernel, size_t smem_bytes) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (flags[dev].load(std::memory_order_relaxed) > 0) return true;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes) != cudaSuccess) {
        return false;
    }
    flags[dev].store(1, std::memory_order_relaxed);
    return true;
}

constexpr int32_t kFa2DetBlockScoresCap = 8192;
__device__ uint32_t g_fa2_block_scores_u32[kFa2DetBlockScoresCap];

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
    uint32_t* d_scores_u32 = nullptr;
    const int32_t num_score_blocks = (kv_len + 63) >> 6;
    if constexpr (SCORED) {
        if (d_block_scores != nullptr && num_score_blocks > 0 && num_score_blocks <= kFa2DetBlockScoresCap) {
            if (cudaGetSymbolAddress((void**)&d_scores_u32, g_fa2_block_scores_u32) == cudaSuccess && d_scores_u32) {
                if (cudaMemsetAsync(d_scores_u32, 0, (size_t)num_score_blocks * sizeof(uint32_t), (cudaStream_t)stream) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            } else {
                d_scores_u32 = nullptr;
            }
        }
    }
    const int ctas_br128 = num_q_heads * ((q_len + 127) / 128);
    const bool aligned16 = ((((uintptr_t)q_f16 | (uintptr_t)k_flat_f16 | (uintptr_t)v_flat_f16) & 15u) == 0u) &&
                           (((uintptr_t)out_f16 & 3u) == 0u);
    if (head_dim <= 128) {
        if (head_dim == 128 && aligned16 && ctas_br128 < 128) {
            constexpr size_t smem_br64_128 = sizeof(Fa2FlatSmemBr64<128>);
            static std::atomic<int> attr_br64_128_ok[16];
            if (!fa2_ensure_smem_attr(attr_br64_128_ok,
                    flash_attn_prefill_flat_f16_br64_kernel<128, 2, TRIANGLE, SCORED>, smem_br64_128)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)num_q_heads, (unsigned)((q_len + 63) / 64), 1u);
            flash_attn_prefill_flat_f16_br64_kernel<128, 2, TRIANGLE, SCORED><<<grid, 128u, smem_br64_128, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_flat_f16, (const half*)v_flat_f16, (half*)out_f16,
                q_len, kv_len, num_q_heads, num_kv_heads, sm_scale, causal_offset,
                sink_tokens, window_tokens, last_full_tokens, d_block_scores, d_scores_u32);
        } else {
            constexpr size_t smem_128 = sizeof(Fa2FlatSmem<128, 64>);
            static std::atomic<int> attr_128_ok[16];
            if (!fa2_ensure_smem_attr(attr_128_ok,
                    flash_attn_prefill_flat_f16_kernel<128, 64, 2, TRIANGLE, SCORED>, smem_128)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)num_q_heads, (unsigned)((q_len + 127) / 128), 1u);
            flash_attn_prefill_flat_f16_kernel<128, 64, 2, TRIANGLE, SCORED><<<grid, 256u, smem_128, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_flat_f16, (const half*)v_flat_f16, (half*)out_f16,
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal_offset,
                sink_tokens, window_tokens, last_full_tokens, d_block_scores, d_scores_u32);
        }
    } else {
        if (head_dim == 256 && aligned16 && ctas_br128 < 128) {
            constexpr size_t smem_br64_256 = sizeof(Fa2FlatSmemBr64<256>);
            static std::atomic<int> attr_br64_256_ok[16];
            if (!fa2_ensure_smem_attr(attr_br64_256_ok,
                    flash_attn_prefill_flat_f16_br64_kernel<256, 1, TRIANGLE, SCORED>, smem_br64_256)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)num_q_heads, (unsigned)((q_len + 63) / 64), 1u);
            flash_attn_prefill_flat_f16_br64_kernel<256, 1, TRIANGLE, SCORED><<<grid, 128u, smem_br64_256, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_flat_f16, (const half*)v_flat_f16, (half*)out_f16,
                q_len, kv_len, num_q_heads, num_kv_heads, sm_scale, causal_offset,
                sink_tokens, window_tokens, last_full_tokens, d_block_scores, d_scores_u32);
        } else {
            constexpr size_t smem_256 = sizeof(Fa2FlatSmem<256, 64>);
            static std::atomic<int> attr_256_ok[16];
            if (!fa2_ensure_smem_attr(attr_256_ok,
                    flash_attn_prefill_flat_f16_kernel<256, 64, 1, TRIANGLE, SCORED>, smem_256)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)num_q_heads, (unsigned)((q_len + 127) / 128), 1u);
            flash_attn_prefill_flat_f16_kernel<256, 64, 1, TRIANGLE, SCORED><<<grid, 256u, smem_256, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_flat_f16, (const half*)v_flat_f16, (half*)out_f16,
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal_offset,
                sink_tokens, window_tokens, last_full_tokens, d_block_scores, d_scores_u32);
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
