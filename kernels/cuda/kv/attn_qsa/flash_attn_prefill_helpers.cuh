#pragma once

// Internal PTX/SMEM helpers, MMA loops, softmax/epilogue helpers, and SMEM layouts
// for flat/triangle/scored FlashAttention prefill kernels.
// Included only by flash_attn_prefill.cu.

#include "kv/sealkv/sealkv_common.cuh"

namespace es_internal_flash_attn_prefill {

__device__ __forceinline__ float fa2_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fa2_log2f(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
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
    int k0,
    int d0,
    int kv_len,
    int head_dim,
    int64_t kv_row_stride,
    bool fast_aligned,
    int tid)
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

__device__ __forceinline__ void fa2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void fa2_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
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

template <int HD>
struct Fa2FlatSmemBr64 {
    alignas(16) half sh_Q[64][HD];
    alignas(16) half sh_KV[2][64][HD];
};

template <int HD>
__device__ __forceinline__ void fa2_load_kv_full_br64_async(
    half (&dst_buf)[64][HD],
    const half* __restrict__ src_head,
    int k0,
    int kv_len,
    int64_t kv_row_stride,
    int tid)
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

template <int BR, int HD, int THREADS>
__device__ __forceinline__ void fa2_emit_scored_epilogue(
    half (&sh_Q)[BR][HD],
    float* __restrict__ sh_blk_scores,
    const half* __restrict__ sh_row_lse,
    const half* __restrict__ k_head,
    int32_t q_base,
    int32_t q_len,
    int32_t kv_len,
    int32_t head_dim,
    int64_t kv_row_stride,
    int32_t causal_offset,
    float sm_scale_log2,
    int32_t k_limit,
    int32_t score_smem_blks,
    int32_t r0,
    int32_t r1,
    int32_t gq0,
    int32_t gq1,
    float m0,
    float m1,
    float l0,
    float l1,
    int tid,
    int warp_id,
    int lane,
    int t_in_grp,
    float* __restrict__ d_block_scores,
    uint32_t* __restrict__ d_block_scores_u32)
{
    constexpr int NUM_WARPS = THREADS / 32;
    __syncthreads();
    const int k_blk_end = (k_limit + 63) >> 6;
    const float lse_f0 = (gq0 < q_len && l0 > 0.0f) ? (m0 + fa2_log2f(l0)) : -INFINITY;
    const float lse_f1 = (gq1 < q_len && l1 > 0.0f) ? (m1 + fa2_log2f(l1)) : -INFINITY;
    if (sh_row_lse != nullptr) {
        const int blk_lim = min(score_smem_blks, k_blk_end);
        for (int blk = tid + 1; blk < blk_lim; blk += THREADS) {
            sh_blk_scores[blk] = 0.0f;
        }
        __syncthreads();
        for (int blk = 1; blk < blk_lim; ++blk) {
            float row_w = 0.0f;
            if (t_in_grp == 0) {
                if (gq0 < q_len && isfinite(lse_f0)) {
                    const float lb = __half2float(sh_row_lse[(size_t)blk * BR + r0]);
                    if (isfinite(lb)) {
                        row_w += fa2_exp2f(lb - lse_f0);
                    }
                }
                if (gq1 < q_len && isfinite(lse_f1)) {
                    const float lb = __half2float(sh_row_lse[(size_t)blk * BR + r1]);
                    if (isfinite(lb)) {
                        row_w += fa2_exp2f(lb - lse_f1);
                    }
                }
            }
            row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 4);
            row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 8);
            row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, 16);
            if (lane == 0 && row_w > 0.0f) {
                atomicAdd(&sh_blk_scores[blk], row_w);
            }
        }
        __syncthreads();
        for (int blk = tid + 1; blk < blk_lim; blk += THREADS) {
            const float v = sh_blk_scores[blk];
            if (v > 0.0f) {
                if (d_block_scores_u32 != nullptr) {
                    atomicAdd(&d_block_scores_u32[blk], __float2uint_rn(v * 1024.0f));
                } else {
                    atomicAdd(&d_block_scores[blk], v);
                }
            }
        }
        return;
    }
    if (t_in_grp == 0) {
        sh_blk_scores[r0] = lse_f0;
        sh_blk_scores[r1] = lse_f1;
    }
    float* sh_wsum = sh_blk_scores + BR;
    __syncthreads();
    #pragma unroll 1
    for (int blk = 1; blk < k_blk_end; ++blk) {
        const int k0 = blk << 6;
        float row_w = 0.0f;
        if (tid < BR && q_base + tid < q_len) {
            const float lse_f = sh_blk_scores[tid];
            if (isfinite(lse_f)) {
                const int max_k = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + q_base + tid) : (kv_len - 1);
                const int k_hi = min(k0 + 64, max_k + 1);
                #pragma unroll 1
                for (int gk = k0; gk < k_hi; ++gk) {
                    const half* kr = k_head + (int64_t)gk * kv_row_stride;
                    float dot = 0.0f;
                    #pragma unroll 1
                    for (int d = 0; d < head_dim; ++d) {
                        dot = fmaf(__half2float(sh_Q[tid][fa2_swz_col8(tid, d >> 3) + (d & 7)]),
                                   __half2float(kr[d]), dot);
                    }
                    row_w += fa2_exp2f(dot * sm_scale_log2 - lse_f);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            row_w += __shfl_xor_sync(0xFFFFFFFFu, row_w, off);
        }
        if (lane == 0) {
            sh_wsum[warp_id] = row_w;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < NUM_WARPS; ++w) {
                tot += sh_wsum[w];
            }
            if (tot > 0.0f) {
                if (d_block_scores_u32 != nullptr) {
                    atomicAdd(&d_block_scores_u32[blk], __float2uint_rn(tot * 1024.0f));
                } else {
                    atomicAdd(&d_block_scores[blk], tot);
                }
            }
        }
        __syncthreads();
    }
}

template <int HD, int BC, int D_HALF, int BC_KSTEPS, int BC_TILES>
__device__ __forceinline__ void fa2_qk_half_mma(
    float (&s_acc)[BC_TILES][4],
    half (&sh_Q)[128][HD],
    half (&sh_KV)[BC][D_HALF],
    int d_q_off,
    int a_r,
    int a_lane_hi,
    int k_lane_r,
    int k_lane_c8)
{
    if constexpr (HD == 256) {
        uint32_t qa0;
        uint32_t qa1;
        uint32_t qa2;
        uint32_t qa3;
        uint32_t kb0;
        uint32_t kb1;
        uint32_t kb2;
        uint32_t kb3;
        fa2_ldmatrix_x4(
            qa0, qa1, qa2, qa3,
            fa2_smem_u32(&sh_Q[a_r][fa2_swz_col8(a_r, (d_q_off >> 3) + a_lane_hi)]));
        fa2_ldmatrix_x4(
            kb0, kb1, kb2, kb3,
            fa2_smem_u32(&sh_KV[k_lane_r][fa2_swz_col8(k_lane_r, k_lane_c8)]));
        #pragma unroll
        for (int ks = 0; ks < D_HALF; ks += 16) {
            const int b_c8 = (ks >> 3) + k_lane_c8;
            const bool has_next_ks = (ks + 16 < D_HALF);
            uint32_t nqa0;
            uint32_t nqa1;
            uint32_t nqa2;
            uint32_t nqa3;
            #pragma unroll
            for (int nb = 0; nb < BC_KSTEPS; ++nb) {
                uint32_t nkb0;
                uint32_t nkb1;
                uint32_t nkb2;
                uint32_t nkb3;
                if (nb + 1 < BC_KSTEPS) {
                    int nbr = (nb + 1) * 16 + k_lane_r;
                    fa2_ldmatrix_x4(
                        nkb0, nkb1, nkb2, nkb3,
                        fa2_smem_u32(&sh_KV[nbr][fa2_swz_col8(nbr, b_c8)]));
                } else if (has_next_ks) {
                    int na_c8 = ((d_q_off + ks + 16) >> 3) + a_lane_hi;
                    fa2_ldmatrix_x4(
                        nqa0, nqa1, nqa2, nqa3,
                        fa2_smem_u32(&sh_Q[a_r][fa2_swz_col8(a_r, na_c8)]));
                    int nb_c8 = ((ks + 16) >> 3) + k_lane_c8;
                    fa2_ldmatrix_x4(
                        nkb0, nkb1, nkb2, nkb3,
                        fa2_smem_u32(&sh_KV[k_lane_r][fa2_swz_col8(k_lane_r, nb_c8)]));
                }
                int nt0 = nb * 2;
                int nt1 = nt0 + 1;
                fa2_mma_m16n8k16(
                    s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                    qa0, qa1, qa2, qa3, kb0, kb1,
                    s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3]);
                fa2_mma_m16n8k16(
                    s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                    qa0, qa1, qa2, qa3, kb2, kb3,
                    s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3]);
                if (nb + 1 < BC_KSTEPS || has_next_ks) {
                    kb0 = nkb0;
                    kb1 = nkb1;
                    kb2 = nkb2;
                    kb3 = nkb3;
                }
            }
            if (has_next_ks) {
                qa0 = nqa0;
                qa1 = nqa1;
                qa2 = nqa2;
                qa3 = nqa3;
            }
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < D_HALF; ks += 16) {
            uint32_t qa0;
            uint32_t qa1;
            uint32_t qa2;
            uint32_t qa3;
            fa2_ldmatrix_x4(
                qa0, qa1, qa2, qa3,
                fa2_smem_u32(&sh_Q[a_r][fa2_swz_col8(a_r, ((d_q_off + ks) >> 3) + a_lane_hi)]));
            const int b_c8 = (ks >> 3) + k_lane_c8;
            #pragma unroll
            for (int nb = 0; nb < BC_KSTEPS; ++nb) {
                uint32_t kb0;
                uint32_t kb1;
                uint32_t kb2;
                uint32_t kb3;
                int br = nb * 16 + k_lane_r;
                fa2_ldmatrix_x4(
                    kb0, kb1, kb2, kb3,
                    fa2_smem_u32(&sh_KV[br][fa2_swz_col8(br, b_c8)]));
                int nt0 = nb * 2;
                int nt1 = nt0 + 1;
                fa2_mma_m16n8k16(
                    s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                    qa0, qa1, qa2, qa3, kb0, kb1,
                    s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3]);
                fa2_mma_m16n8k16(
                    s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                    qa0, qa1, qa2, qa3, kb2, kb3,
                    s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3]);
            }
        }
    }
}

template <int HD, int BC, int D_HALF, int BC_KSTEPS, int HALF_NBLOCKS, int O_TILES>
__device__ __forceinline__ void fa2_pv_half_mma(
    float (&o_acc)[O_TILES][4],
    uint32_t (&p_reg)[BC_KSTEPS][4],
    half (&sh_KV)[BC][D_HALF],
    int ot_base,
    int v_lane_r16,
    int a_lane_hi)
{
    if constexpr (HD == 256) {
        uint32_t vb0;
        uint32_t vb1;
        uint32_t vb2;
        uint32_t vb3;
        fa2_ldmatrix_x4_trans(
            vb0, vb1, vb2, vb3,
            fa2_smem_u32(&sh_KV[v_lane_r16][fa2_swz_col8(v_lane_r16, a_lane_hi)]));
        #pragma unroll
        for (int ks = 0; ks < BC_KSTEPS; ++ks) {
            const int vr = ks * 16 + v_lane_r16;
            const bool has_next_ks = (ks + 1 < BC_KSTEPS);
            #pragma unroll
            for (int nb = 0; nb < HALF_NBLOCKS; ++nb) {
                uint32_t nvb0;
                uint32_t nvb1;
                uint32_t nvb2;
                uint32_t nvb3;
                if (nb + 1 < HALF_NBLOCKS) {
                    int nv_c8 = (nb + 1) * 2 + a_lane_hi;
                    fa2_ldmatrix_x4_trans(
                        nvb0, nvb1, nvb2, nvb3,
                        fa2_smem_u32(&sh_KV[vr][fa2_swz_col8(vr, nv_c8)]));
                } else if (has_next_ks) {
                    int nvr = (ks + 1) * 16 + v_lane_r16;
                    fa2_ldmatrix_x4_trans(
                        nvb0, nvb1, nvb2, nvb3,
                        fa2_smem_u32(&sh_KV[nvr][fa2_swz_col8(nvr, a_lane_hi)]));
                }
                int ot0 = ot_base + nb * 2;
                int ot1 = ot0 + 1;
                fa2_mma_m16n8k16(
                    o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3],
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], vb0, vb1,
                    o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3]);
                fa2_mma_m16n8k16(
                    o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3],
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], vb2, vb3,
                    o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3]);
                if (nb + 1 < HALF_NBLOCKS || has_next_ks) {
                    vb0 = nvb0;
                    vb1 = nvb1;
                    vb2 = nvb2;
                    vb3 = nvb3;
                }
            }
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < BC_KSTEPS; ++ks) {
            const int vr = ks * 16 + v_lane_r16;
            #pragma unroll
            for (int nb = 0; nb < HALF_NBLOCKS; ++nb) {
                uint32_t vb0;
                uint32_t vb1;
                uint32_t vb2;
                uint32_t vb3;
                fa2_ldmatrix_x4_trans(
                    vb0, vb1, vb2, vb3,
                    fa2_smem_u32(&sh_KV[vr][fa2_swz_col8(vr, nb * 2 + a_lane_hi)]));
                int ot0 = ot_base + nb * 2;
                int ot1 = ot0 + 1;
                fa2_mma_m16n8k16(
                    o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3],
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], vb0, vb1,
                    o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3]);
                fa2_mma_m16n8k16(
                    o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3],
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], vb2, vb3,
                    o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3]);
            }
        }
    }
}

template <int HD, int BC_KSTEPS, int BC_TILES>
__device__ __forceinline__ void fa2_qk_full_br64_mma(
    float (&s_acc)[BC_TILES][4],
    half (&sh_Q)[64][HD],
    half (&sh_K)[64][HD],
    int a_r,
    int a_lane_hi,
    int k_lane_r,
    int k_lane_c8)
{
    uint32_t qa0;
    uint32_t qa1;
    uint32_t qa2;
    uint32_t qa3;
    fa2_ldmatrix_x4(
        qa0, qa1, qa2, qa3,
        fa2_smem_u32(&sh_Q[a_r][fa2_swz_col8(a_r, a_lane_hi)]));
    uint32_t kb0;
    uint32_t kb1;
    uint32_t kb2;
    uint32_t kb3;
    fa2_ldmatrix_x4(
        kb0, kb1, kb2, kb3,
        fa2_smem_u32(&sh_K[k_lane_r][fa2_swz_col8(k_lane_r, k_lane_c8)]));
    #pragma unroll 4
    for (int ks = 0; ks < HD; ks += 16) {
        const int b_c8 = (ks >> 3) + k_lane_c8;
        const bool has_next_ks = (ks + 16 < HD);
        uint32_t nqa0;
        uint32_t nqa1;
        uint32_t nqa2;
        uint32_t nqa3;
        #pragma unroll
        for (int nb = 0; nb < BC_KSTEPS; ++nb) {
            uint32_t nkb0;
            uint32_t nkb1;
            uint32_t nkb2;
            uint32_t nkb3;
            if (nb + 1 < BC_KSTEPS) {
                int nbr = (nb + 1) * 16 + k_lane_r;
                fa2_ldmatrix_x4(
                    nkb0, nkb1, nkb2, nkb3,
                    fa2_smem_u32(&sh_K[nbr][fa2_swz_col8(nbr, b_c8)]));
            } else if (has_next_ks) {
                int na_c8 = ((ks + 16) >> 3) + a_lane_hi;
                fa2_ldmatrix_x4(
                    nqa0, nqa1, nqa2, nqa3,
                    fa2_smem_u32(&sh_Q[a_r][fa2_swz_col8(a_r, na_c8)]));
                int nb_c8 = ((ks + 16) >> 3) + k_lane_c8;
                fa2_ldmatrix_x4(
                    nkb0, nkb1, nkb2, nkb3,
                    fa2_smem_u32(&sh_K[k_lane_r][fa2_swz_col8(k_lane_r, nb_c8)]));
            }
            int nt0 = nb * 2;
            int nt1 = nt0 + 1;
            fa2_mma_m16n8k16(
                s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                qa0, qa1, qa2, qa3, kb0, kb1,
                s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3]);
            fa2_mma_m16n8k16(
                s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                qa0, qa1, qa2, qa3, kb2, kb3,
                s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3]);
            if (nb + 1 < BC_KSTEPS || has_next_ks) {
                kb0 = nkb0;
                kb1 = nkb1;
                kb2 = nkb2;
                kb3 = nkb3;
            }
        }
        if (has_next_ks) {
            qa0 = nqa0;
            qa1 = nqa1;
            qa2 = nqa2;
            qa3 = nqa3;
        }
    }
}

template <int HD, int BC_KSTEPS, int NBLOCKS, int O_TILES>
__device__ __forceinline__ void fa2_pv_full_br64_mma(
    float (&o_acc)[O_TILES][4],
    uint32_t (&p_reg)[BC_KSTEPS][4],
    half (&sh_V)[64][HD],
    int v_lane_r16,
    int a_lane_hi)
{
    uint32_t vb0;
    uint32_t vb1;
    uint32_t vb2;
    uint32_t vb3;
    fa2_ldmatrix_x4_trans(
        vb0, vb1, vb2, vb3,
        fa2_smem_u32(&sh_V[v_lane_r16][fa2_swz_col8(v_lane_r16, a_lane_hi)]));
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
            uint32_t nvb0;
            uint32_t nvb1;
            uint32_t nvb2;
            uint32_t nvb3;
            if (nb + 1 < NBLOCKS) {
                int nv_c8 = (nb + 1) * 2 + a_lane_hi;
                fa2_ldmatrix_x4_trans(
                    nvb0, nvb1, nvb2, nvb3,
                    fa2_smem_u32(&sh_V[vr][fa2_swz_col8(vr, nv_c8)]));
            } else if (has_next_ks) {
                int nvr = (ks + 1) * 16 + v_lane_r16;
                fa2_ldmatrix_x4_trans(
                    nvb0, nvb1, nvb2, nvb3,
                    fa2_smem_u32(&sh_V[nvr][fa2_swz_col8(nvr, a_lane_hi)]));
            }
            int ot0 = nb * 2;
            int ot1 = ot0 + 1;
            fa2_mma_m16n8k16(
                o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3],
                pa0, pa1, pa2, pa3, vb0, vb1,
                o_acc[ot0][0], o_acc[ot0][1], o_acc[ot0][2], o_acc[ot0][3]);
            fa2_mma_m16n8k16(
                o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3],
                pa0, pa1, pa2, pa3, vb2, vb3,
                o_acc[ot1][0], o_acc[ot1][1], o_acc[ot1][2], o_acc[ot1][3]);
            if (nb + 1 < NBLOCKS || has_next_ks) {
                vb0 = nvb0;
                vb1 = nvb1;
                vb2 = nvb2;
                vb3 = nvb3;
            }
        }
    }
}

template <int BR, int BC, int BC_TILES, int BC_KSTEPS, int O_TILES>
__device__ __forceinline__ void fa2_online_softmax_pack_p(
    float (&s_acc)[BC_TILES][4],
    uint32_t (&p_reg)[BC_KSTEPS][4],
    float (&o_acc)[O_TILES][4],
    float (&m_i)[2],
    float (&l_i)[2],
    float& out_rl0,
    float& out_rl1,
    int k0,
    int k0_init,
    int q_base,
    int q_len,
    int kv_len,
    int causal_offset,
    int gq0,
    int gq1,
    int t_in_grp,
    float sm_scale_log2)
{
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
        const int max_k0 = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + gq0) : (kv_len - 1);
        const int max_k1 = (causal_offset >= 0) ? min(kv_len - 1, causal_offset + gq1) : (kv_len - 1);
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

    float rl0 = 0.0f;
    float rl1 = 0.0f;
    const float neg_m0 = -m_new0;
    const float neg_m1 = -m_new1;
    if (full_tile) {
        #pragma unroll
        for (int ks = 0; ks < BC_KSTEPS; ++ks) {
            const int nt0 = ks * 2;
            const int nt1 = nt0 + 1;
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
            const int nt0 = ks * 2;
            const int nt1 = nt0 + 1;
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
    out_rl0 = rl0;
    out_rl1 = rl1;
}

template <typename KernelFunc>
static inline bool fa2_ensure_smem_attr(std::atomic<size_t> (&caps)[16], KernelFunc kernel, size_t smem_bytes) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (caps[dev].load(std::memory_order_relaxed) >= smem_bytes) return true;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes) != cudaSuccess) {
        return false;
    }
    caps[dev].store(smem_bytes, std::memory_order_relaxed);
    return true;
}

static inline size_t fa2_max_dyn_smem() {
    static std::atomic<size_t> cached[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 48128u;
    size_t v = cached[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && optin > 1024) {
        v = (size_t)(optin - 1024);
    } else {
        v = 48128u;
    }
    cached[dev].store(v, std::memory_order_relaxed);
    return v;
}

static inline int32_t fa2_score_smem_plan(
    size_t base_smem,
    int32_t br,
    int32_t num_score_blocks,
    bool scored,
    size_t& out_smem)
{
    out_smem = base_smem;
    if (!scored || num_score_blocks <= 1) return 0;
    const size_t extra = (size_t)num_score_blocks * (size_t)br * sizeof(half);
    if (base_smem + extra <= fa2_max_dyn_smem()) {
        out_smem = base_smem + extra;
        return num_score_blocks;
    }
    return 0;
}

}  // namespace es_internal_flash_attn_prefill
