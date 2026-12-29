// NemoChonk DSA KV append and sparse/tensor-core attention kernels.
#include "es_kernels/nemochonk.h"
#include "nemochonk/gdp_ops/nc_gdp_dsa_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

namespace es_nc_gdp_dsa {
bool nc_dsa_try_launch_mqa_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16,
    const int32_t* idx_topk, void* out_f16, int32_t rows, int32_t kv_len,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim, int32_t topk,
    float sm_scale, int32_t q_pos_offset, cudaStream_t cu_stream,
    es_status_t* out_status);
}

namespace {

using es_nc_gdp_dsa::nc_align256;
using es_nc_gdp_dsa::nc_cp_async16;
using es_nc_gdp_dsa::nc_cp_async_commit;
using es_nc_gdp_dsa::nc_cp_async_wait_all;
using es_nc_gdp_dsa::nc_ldmatrix_x4;
using es_nc_gdp_dsa::nc_ldmatrix_x4_trans;
using es_nc_gdp_dsa::nc_mma_m16n8k16_f32_f16;
using es_nc_gdp_dsa::nc_smem_u32addr;
using es_nc_gdp_dsa::nc_swiz128_col;
using es_nc_gdp_dsa::nc_warp_sum;

__global__ void nc_dsa_kv_append_batched_dpos_f16_kernel(
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ idx_k_in,
    void* const* __restrict__ k_cache_ptrs,
    void* const* __restrict__ v_cache_ptrs,
    void* const* __restrict__ idx_k_cache_ptrs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t kv_dim,
    int32_t idx_dim,
    int32_t kv_cap) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t sid = d_slot_ids[b];
    const int32_t pos = d_positions[b];
    if (sid < 0 || pos < 0 || pos >= kv_cap) {
        return;
    }
    __half* k_cache = reinterpret_cast<__half*>(k_cache_ptrs[sid]);
    __half* v_cache = reinterpret_cast<__half*>(v_cache_ptrs[sid]);
    if (!k_cache || !v_cache) {
        return;
    }
    const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (tid < kv_dim) {
        const int64_t src_off = static_cast<int64_t>(b) * kv_dim + tid;
        const int64_t dst_off = static_cast<int64_t>(pos) * kv_dim + tid;
        k_cache[dst_off] = k_in[src_off];
        v_cache[dst_off] = v_in[src_off];
    }
    if (idx_k_in && idx_k_cache_ptrs && tid < idx_dim) {
        __half* idx_k_cache = reinterpret_cast<__half*>(idx_k_cache_ptrs[sid]);
        if (idx_k_cache) {
            const int64_t isrc_off = static_cast<int64_t>(b) * idx_dim + tid;
            const int64_t idst_off = static_cast<int64_t>(pos) * idx_dim + tid;
            idx_k_cache[idst_off] = idx_k_in[isrc_off];
        }
    }
}

__device__ __forceinline__ void nc_dsa_sparse_attn_f16_impl(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16,
    int32_t kv_len,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t topk,
    float sm_scale,
    int32_t causal_limit) {
    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    __shared__ float smem_red[8];
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_acc[8][257]; // +1 pad avoids 32-bank stride

    const int32_t kvh = qh / (q_heads / kv_heads);
    const __half* q_vec = q_f16 + (static_cast<int64_t>(row) * q_heads + qh) * head_dim;
    __half* out_vec = out_f16 + (static_cast<int64_t>(row) * q_heads + qh) * head_dim;

    if (kv_len > topk && !idx_topk) {
        if (tid < head_dim) {
            out_vec[tid] = __float2half_rn(0.0f);
        }
        return;
    }

    // Fast path: head_dim is a multiple of 8 (<= 256) and pointers are 16B-aligned.
    // Each of the 8 warps processes a 1/8 strided slice of K/V tokens independently
    // using 128-bit (uint4 = 4x half2) loads and warp-level online softmax (0 barriers in loop).
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(q_vec) |
           reinterpret_cast<uintptr_t>(k_cache_f16) |
           reinterpret_cast<uintptr_t>(v_cache_f16) |
           reinterpret_cast<uintptr_t>(out_vec)) & 15u) == 0u);
    if ((head_dim & 7) == 0 && aligned16) {
        const int32_t n_vec8 = head_dim >> 3;
        const bool active = (lane < n_vec8);
        float q_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            const uint4 qv = reinterpret_cast<const uint4*>(q_vec)[lane];
            const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const float2 f = __half22float2(qh2[i]);
                q_r[2 * i] = f.x;
                q_r[2 * i + 1] = f.y;
            }
        }

        float m_val = -FLT_MAX;
        float l_val = 0.0f;

        if (kv_len <= topk) {
            const int64_t lim64 = static_cast<int64_t>(causal_limit) + 1;
            const int32_t end_t = (lim64 < static_cast<int64_t>(kv_len)) ? static_cast<int32_t>(lim64) : kv_len;
            for (int32_t t = warp; t < end_t; t += 8) {
                const int64_t kv_base = (static_cast<int64_t>(t) * kv_heads + kvh) * head_dim;
                float qk_part = 0.0f;
                if (active) {
                    const uint4 kv = reinterpret_cast<const uint4*>(k_cache_f16 + kv_base)[lane];
                    const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                    #pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        const float2 f = __half22float2(kh2[i]);
                        qk_part += q_r[2 * i] * f.x + q_r[2 * i + 1] * f.y;
                    }
                }
                const float score = nc_warp_sum(qk_part) * sm_scale;
                const float new_m = fmaxf(m_val, score);
                const float exp_old = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m);
                const float exp_new = expf(score - new_m);
                l_val = l_val * exp_old + exp_new;
                if (active) {
                    const uint4 vv = reinterpret_cast<const uint4*>(v_cache_f16 + kv_base)[lane];
                    const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
                    #pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        const float2 f = __half22float2(vh2[i]);
                        acc_r[2 * i] = acc_r[2 * i] * exp_old + exp_new * f.x;
                        acc_r[2 * i + 1] = acc_r[2 * i + 1] * exp_old + exp_new * f.y;
                    }
                }
                m_val = new_m;
            }
        } else {
            const int32_t* row_idx = idx_topk + static_cast<int64_t>(row) * topk;
            for (int32_t j = warp; j < topk; j += 8) {
                const int32_t t = row_idx[j];
                if (t < 0 || t >= kv_len || t > causal_limit) {
                    continue;
                }
                const int64_t kv_base = (static_cast<int64_t>(t) * kv_heads + kvh) * head_dim;
                float qk_part = 0.0f;
                if (active) {
                    const uint4 kv = reinterpret_cast<const uint4*>(k_cache_f16 + kv_base)[lane];
                    const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                    #pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        const float2 f = __half22float2(kh2[i]);
                        qk_part += q_r[2 * i] * f.x + q_r[2 * i + 1] * f.y;
                    }
                }
                const float score = nc_warp_sum(qk_part) * sm_scale;
                const float new_m = fmaxf(m_val, score);
                const float exp_old = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m);
                const float exp_new = expf(score - new_m);
                l_val = l_val * exp_old + exp_new;
                if (active) {
                    const uint4 vv = reinterpret_cast<const uint4*>(v_cache_f16 + kv_base)[lane];
                    const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
                    #pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        const float2 f = __half22float2(vh2[i]);
                        acc_r[2 * i] = acc_r[2 * i] * exp_old + exp_new * f.x;
                        acc_r[2 * i + 1] = acc_r[2 * i + 1] * exp_old + exp_new * f.y;
                    }
                }
                m_val = new_m;
            }
        }

        if (lane == 0) {
            smem_m[warp] = m_val;
            smem_l[warp] = l_val;
        }
        if (active) {
            #pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                smem_acc[warp][lane * 8 + i] = acc_r[i];
            }
        }
        __syncthreads();

        // Merge the 8 warps' online softmax states in warp 0 and write vectorized uint4 output.
        if (warp == 0 && active) {
            float m_global = -FLT_MAX;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) {
                m_global = fmaxf(m_global, smem_m[w]);
            }
            float l_total = 0.0f;
            float out_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) {
                const float lw = smem_l[w];
                if (lw > 0.0f) {
                    const float sc = expf(smem_m[w] - m_global);
                    l_total += lw * sc;
                    #pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        out_r[i] += smem_acc[w][lane * 8 + i] * sc;
                    }
                }
            }
            const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
            uint4 ov;
            __half2* oh2 = reinterpret_cast<__half2*>(&ov);
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                oh2[i] = __floats2half2_rn(out_r[2 * i] * inv_l, out_r[2 * i + 1] * inv_l);
            }
            reinterpret_cast<uint4*>(out_vec)[lane] = ov;
        }
        return;
    }

    const float q_reg = (tid < head_dim) ? __half2float(q_vec[tid]) : 0.0f;
    float acc_v = 0.0f;
    float m_val = -FLT_MAX;
    float l_val = 0.0f;

    if (kv_len <= topk) {
        const int64_t lim64 = static_cast<int64_t>(causal_limit) + 1;
        const int32_t end_t = (lim64 < static_cast<int64_t>(kv_len)) ? static_cast<int32_t>(lim64) : kv_len;
        for (int32_t t = 0; t < end_t; ++t) {
            const int64_t kv_base = (static_cast<int64_t>(t) * kv_heads + kvh) * head_dim;
            float qk_part = (tid < head_dim) ? (q_reg * __half2float(k_cache_f16[kv_base + tid])) : 0.0f;
            qk_part = nc_warp_sum(qk_part);
            if (lane == 0) {
                smem_red[warp] = qk_part;
            }
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = nc_warp_sum(s);
                if (lane == 0) {
                    smem_red[0] = s;
                }
            }
            __syncthreads();
            const float score = smem_red[0] * sm_scale;
            const float new_m = fmaxf(m_val, score);
            const float exp_old = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m);
            const float exp_new = expf(score - new_m);
            l_val = l_val * exp_old + exp_new;
            if (tid < head_dim) {
                acc_v = acc_v * exp_old + exp_new * __half2float(v_cache_f16[kv_base + tid]);
            }
            m_val = new_m;
        }
    } else {
        const int32_t* row_idx = idx_topk + static_cast<int64_t>(row) * topk;
        for (int32_t j = 0; j < topk; ++j) {
            const int32_t t = row_idx[j];
            if (t < 0 || t >= kv_len || t > causal_limit) {
                continue;
            }
            const int64_t kv_base = (static_cast<int64_t>(t) * kv_heads + kvh) * head_dim;
            float qk_part = (tid < head_dim) ? (q_reg * __half2float(k_cache_f16[kv_base + tid])) : 0.0f;
            qk_part = nc_warp_sum(qk_part);
            if (lane == 0) {
                smem_red[warp] = qk_part;
            }
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 8) ? smem_red[lane] : 0.0f;
                s = nc_warp_sum(s);
                if (lane == 0) {
                    smem_red[0] = s;
                }
            }
            __syncthreads();
            const float score = smem_red[0] * sm_scale;
            const float new_m = fmaxf(m_val, score);
            const float exp_old = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m);
            const float exp_new = expf(score - new_m);
            l_val = l_val * exp_old + exp_new;
            if (tid < head_dim) {
                acc_v = acc_v * exp_old + exp_new * __half2float(v_cache_f16[kv_base + tid]);
            }
            m_val = new_m;
        }
    }

    if (tid < head_dim) {
        const float out_val = (l_val > 0.0f) ? (acc_v / l_val) : 0.0f;
        out_vec[tid] = __float2half_rn(out_val);
    }
}

// FlashAttention-2-style Tensor Core (mma.sync.m16n8k16 FP16) causal prefill fast path.
// Handles dense causal attention (kv_len <= topk, rows >= 16) for HEAD_DIM = 128 or 256.
// HD=128: Block=128 (4 warps, 16 Q-rows x 128 D/warp). HD=256: Block=256 (8 warps, 2 warps/16-row splitting D 128/128).
// Static smem: 24 KB (HD=128) or 48 KB (HD=256) — zero dynamic smem, STACK:0, 33.3% occ on HD=256.
template <int32_t HEAD_DIM>
__global__ __launch_bounds__((HEAD_DIM == 256) ? 256 : 128, 2) void nc_dsa_sparse_attn_tc_f16_kernel(
    const __half* __restrict__ q_f16, const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16, __half* __restrict__ out_f16,
    int32_t rows, int32_t kv_len, int32_t q_heads, int32_t kv_heads, float sm_scale, int32_t q_pos_offset) {
    constexpr int32_t BLOCK_M = 64, BLOCK_N = 32;
    constexpr int32_t D_SPLIT = (HEAD_DIM == 256) ? 2 : 1;
    constexpr int32_t BLOCK_T = 128 * D_SPLIT;
    constexpr int32_t D_WARP = HEAD_DIM / D_SPLIT;       // 128 for both HD=128 and HD=256
    constexpr int32_t D_TILES_N8 = D_WARP / 8;           // 16
    constexpr int32_t D_TILES_N16 = D_WARP / 16;         // 8
    constexpr int32_t D_VEC8 = HEAD_DIM / 8;
    constexpr float LOG2E = 1.4426950408889634074f;
    alignas(16) __shared__ __half sh_Q[BLOCK_M][HEAD_DIM];
    alignas(16) __shared__ __half sh_KV[BLOCK_N][HEAD_DIM];
    const int32_t m_base = static_cast<int32_t>(blockIdx.x) * BLOCK_M, qh = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int32_t m_warp = (D_SPLIT == 2) ? (warp >> 1) : warp;
    const int32_t d_base = (D_SPLIT == 2) ? ((warp & 1) * D_WARP) : 0;
    const int32_t group_id = lane >> 2, t_in_grp = lane & 3, kvh = qh / (q_heads / kv_heads);
    const int32_t w_row_base = m_warp * 16, r0 = m_base + w_row_base + group_id, r1 = r0 + 8;
    const int64_t kv_stride = static_cast<int64_t>(kv_heads) * HEAD_DIM;
    const int64_t kvh_off = static_cast<int64_t>(kvh) * HEAD_DIM;
    for (int32_t idx = tid; idx < BLOCK_M * D_VEC8; idx += BLOCK_T) {
        const int32_t r = idx / D_VEC8, col = (idx - r * D_VEC8) << 3, sw_c = nc_swiz128_col(r, col), gr = m_base + r;
        if (gr < rows) nc_cp_async16(&sh_Q[r][sw_c], q_f16 + (static_cast<int64_t>(gr) * q_heads + qh) * HEAD_DIM + col);
        else *reinterpret_cast<uint4*>(&sh_Q[r][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
    }
    nc_cp_async_commit();
    nc_cp_async_wait_all();
    __syncthreads();
    const int32_t max_row = (m_base + BLOCK_M - 1 < rows - 1) ? (m_base + BLOCK_M - 1) : (rows - 1);
    const int32_t min_causal = q_pos_offset + m_base, max_causal = q_pos_offset + max_row;
    const int32_t end_t = (max_causal + 1 < kv_len) ? (max_causal + 1) : kv_len;
    const float sm_scale_log2 = sm_scale * LOG2E;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    float o_acc[D_TILES_N8][4];
    #pragma unroll
    for (int32_t nt = 0; nt < D_TILES_N8; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    const int32_t qm_row = w_row_base + (lane & 15), a_col_off = (lane >> 4) * 8;
    const int32_t k_row_off = (lane & 7) + ((lane >> 4) * 8), k_col_off = ((lane >> 3) & 1) * 8;
    const int32_t v_row_off = lane & 15, v_col_off = (lane >> 4) * 8;
    for (int32_t kv_start = 0; kv_start < end_t; kv_start += BLOCK_N) {
        for (int32_t idx = tid; idx < BLOCK_N * D_VEC8; idx += BLOCK_T) {
            const int32_t r = idx / D_VEC8, col = (idx - r * D_VEC8) << 3, sw_c = nc_swiz128_col(r, col), kt = kv_start + r;
            if (kt < kv_len) nc_cp_async16(&sh_KV[r][sw_c], k_cache_f16 + static_cast<int64_t>(kt) * kv_stride + kvh_off + col);
            else *reinterpret_cast<uint4*>(&sh_KV[r][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        nc_cp_async_commit();
        nc_cp_async_wait_all();
        __syncthreads();
        float s[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
        #pragma unroll 1
        for (int32_t ks = 0; ks < HEAD_DIM; ks += 16) {
            uint32_t qa0, qa1, qa2, qa3;
            nc_ldmatrix_x4(qa0, qa1, qa2, qa3, nc_smem_u32addr(&sh_Q[qm_row][nc_swiz128_col(qm_row, ks + a_col_off)]));
            #pragma unroll
            for (int32_t nb = 0; nb < 2; ++nb) {
                uint32_t kb0, kb1, kb2, kb3;
                const int32_t kr = nb * 16 + k_row_off;
                nc_ldmatrix_x4(kb0, kb1, kb2, kb3, nc_smem_u32addr(&sh_KV[kr][nc_swiz128_col(kr, ks + k_col_off)]));
                nc_mma_m16n8k16_f32_f16(s[nb*2+0][0], s[nb*2+0][1], s[nb*2+0][2], s[nb*2+0][3], qa0, qa1, qa2, qa3, kb0, kb1, s[nb*2+0][0], s[nb*2+0][1], s[nb*2+0][2], s[nb*2+0][3]);
                nc_mma_m16n8k16_f32_f16(s[nb*2+1][0], s[nb*2+1][1], s[nb*2+1][2], s[nb*2+1][3], qa0, qa1, qa2, qa3, kb2, kb3, s[nb*2+1][0], s[nb*2+1][1], s[nb*2+1][2], s[nb*2+1][3]);
            }
        }
        __syncthreads();
        for (int32_t idx = tid; idx < BLOCK_N * D_VEC8; idx += BLOCK_T) {
            const int32_t r = idx / D_VEC8, col = (idx - r * D_VEC8) << 3, sw_c = nc_swiz128_col(r, col), vt = kv_start + r;
            if (vt < kv_len) nc_cp_async16(&sh_KV[r][sw_c], v_cache_f16 + static_cast<int64_t>(vt) * kv_stride + kvh_off + col);
            else *reinterpret_cast<uint4*>(&sh_KV[r][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        nc_cp_async_commit();
        const bool full_tile = (kv_start + BLOCK_N <= kv_len) && (kv_start + BLOCK_N - 1 <= min_causal);
        const int32_t lim0 = (r0 < rows) ? (q_pos_offset + r0) : -1;
        const int32_t lim1 = (r1 < rows) ? (q_pos_offset + r1) : -1;
        float tmax0 = -FLT_MAX, tmax1 = -FLT_MAX;
        if (full_tile) {
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                s[j][0] *= sm_scale_log2;
                s[j][1] *= sm_scale_log2;
                s[j][2] *= sm_scale_log2;
                s[j][3] *= sm_scale_log2;
                tmax0 = fmaxf(tmax0, fmaxf(s[j][0], s[j][1])); tmax1 = fmaxf(tmax1, fmaxf(s[j][2], s[j][3]));
            }
        } else {
            #pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                const int32_t kc0 = kv_start + j * 8 + (t_in_grp << 1), kc1 = kc0 + 1;
                s[j][0] = (kc0 <= lim0 && kc0 < kv_len) ? (s[j][0] * sm_scale_log2) : -FLT_MAX;
                s[j][1] = (kc1 <= lim0 && kc1 < kv_len) ? (s[j][1] * sm_scale_log2) : -FLT_MAX;
                s[j][2] = (kc0 <= lim1 && kc0 < kv_len) ? (s[j][2] * sm_scale_log2) : -FLT_MAX;
                s[j][3] = (kc1 <= lim1 && kc1 < kv_len) ? (s[j][3] * sm_scale_log2) : -FLT_MAX;
                tmax0 = fmaxf(tmax0, fmaxf(s[j][0], s[j][1])); tmax1 = fmaxf(tmax1, fmaxf(s[j][2], s[j][3]));
            }
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1)); tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1)); tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));
        const float new_m0 = fmaxf(m0, tmax0), new_m1 = fmaxf(m1, tmax1);
        const float alpha0 = (m0 == -FLT_MAX || new_m0 == -FLT_MAX) ? 0.0f : exp2f(m0 - new_m0);
        const float alpha1 = (m1 == -FLT_MAX || new_m1 == -FLT_MAX) ? 0.0f : exp2f(m1 - new_m1);
        float l_tile0 = 0.0f, l_tile1 = 0.0f; uint32_t p_a[2][4];
        #pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const float p0 = (s[j][0] <= -1e30f || new_m0 == -FLT_MAX) ? 0.0f : exp2f(s[j][0] - new_m0);
            const float p1 = (s[j][1] <= -1e30f || new_m0 == -FLT_MAX) ? 0.0f : exp2f(s[j][1] - new_m0);
            const float p2 = (s[j][2] <= -1e30f || new_m1 == -FLT_MAX) ? 0.0f : exp2f(s[j][2] - new_m1);
            const float p3 = (s[j][3] <= -1e30f || new_m1 == -FLT_MAX) ? 0.0f : exp2f(s[j][3] - new_m1);
            l_tile0 += p0 + p1; l_tile1 += p2 + p3;
            const __half2 h01 = __floats2half2_rn(p0, p1), h23 = __floats2half2_rn(p2, p3);
            const int32_t kt = j >> 1, hi = (j & 1) << 1;
            p_a[kt][hi + 0] = *reinterpret_cast<const uint32_t*>(&h01); p_a[kt][hi + 1] = *reinterpret_cast<const uint32_t*>(&h23);
        }
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1); l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1); l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
        l0 = l0 * alpha0 + l_tile0;
        l1 = l1 * alpha1 + l_tile1;
        m0 = new_m0;
        m1 = new_m1;
        #pragma unroll
        for (int32_t nt = 0; nt < D_TILES_N8; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;
        }
        nc_cp_async_wait_all(); __syncthreads();
        #pragma unroll
        for (int32_t kt = 0; kt < 2; ++kt) {
            const int32_t kr = kt * 16 + v_row_off;
            #pragma unroll
            for (int32_t nb = 0; nb < D_TILES_N16; ++nb) {
                uint32_t vb0, vb1, vb2, vb3;
                nc_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, nc_smem_u32addr(&sh_KV[kr][nc_swiz128_col(kr, d_base + nb * 16 + v_col_off)]));
                nc_mma_m16n8k16_f32_f16(o_acc[nb*2+0][0], o_acc[nb*2+0][1], o_acc[nb*2+0][2], o_acc[nb*2+0][3], p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0, vb1, o_acc[nb*2+0][0], o_acc[nb*2+0][1], o_acc[nb*2+0][2], o_acc[nb*2+0][3]);
                nc_mma_m16n8k16_f32_f16(o_acc[nb*2+1][0], o_acc[nb*2+1][1], o_acc[nb*2+1][2], o_acc[nb*2+1][3], p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb2, vb3, o_acc[nb*2+1][0], o_acc[nb*2+1][1], o_acc[nb*2+1][2], o_acc[nb*2+1][3]);
            }
        }
        __syncthreads();
    }
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f, inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < rows) {
        __half* out_r0 = out_f16 + (static_cast<int64_t>(r0) * q_heads + qh) * HEAD_DIM + d_base;
        #pragma unroll
        for (int32_t nt = 0; nt < D_TILES_N8; ++nt) *reinterpret_cast<__half2*>(out_r0 + nt * 8 + (t_in_grp << 1)) = __floats2half2_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
    }
    if (r1 < rows) {
        __half* out_r1 = out_f16 + (static_cast<int64_t>(r1) * q_heads + qh) * HEAD_DIM + d_base;
        #pragma unroll
        for (int32_t nt = 0; nt < D_TILES_N8; ++nt) *reinterpret_cast<__half2*>(out_r1 + nt * 8 + (t_in_grp << 1)) = __floats2half2_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
    }
}

constexpr int32_t NC_DSA_SPLITKV_MAX_SPLITS = 16;
constexpr int32_t NC_DSA_SPLITKV_TARGET_CTAS = 256;
constexpr int32_t NC_DSA_SPLITKV_MIN_TOKS = 64;
constexpr float NC_DSA_LOG2E = 1.4426950408889634074f;

inline int32_t nc_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline int32_t nc_dsa_compute_num_splits(int32_t rows_or_batch, int32_t q_heads, int32_t eff_len) {
    if (rows_or_batch <= 0 || q_heads <= 0 || eff_len <= 0) {
        return 1;
    }
    const int32_t max_useful_s = nc_clamp_i32(
        static_cast<int32_t>((static_cast<int64_t>(eff_len) + NC_DSA_SPLITKV_MIN_TOKS - 1) / NC_DSA_SPLITKV_MIN_TOKS),
        1, NC_DSA_SPLITKV_MAX_SPLITS);
    const int64_t total_qh = static_cast<int64_t>(rows_or_batch) * q_heads;
    const int32_t target_s = static_cast<int32_t>(
        (static_cast<int64_t>(NC_DSA_SPLITKV_TARGET_CTAS) + total_qh - 1) / total_qh);
    return nc_clamp_i32(target_s, 1, max_useful_s);
}

struct NcDsaSplitKvBuffers {
    float* partial_out = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;
};

struct NcDsaSplitKvScratch {
    std::mutex mu;
    void* ptr = nullptr;
    size_t cap = 0;
    bool pinned_by_graph = false;
    struct RetiredNode {
        void* ptr;
        RetiredNode* next;
    };
    RetiredNode* retired = nullptr;
};

NcDsaSplitKvScratch& nc_dsa_splitkv_scratch(int dev_id, bool is_dpos) {
    static NcDsaSplitKvScratch s_devs[2][16];
    return s_devs[is_dpos ? 1 : 0][dev_id];
}

bool nc_dsa_ensure_splitkv_scratch(
    int32_t rows_or_batch,
    int32_t q_heads,
    int32_t num_splits,
    int32_t head_dim,
    bool is_dpos,
    cudaStream_t cu_stream,
    NcDsaSplitKvBuffers* out) {
    if (!out || rows_or_batch <= 0 || q_heads <= 0 || num_splits <= 0 || head_dim <= 0) {
        return false;
    }
    const int32_t alloc_rows = (is_dpos && rows_or_batch < 8) ? 8 : rows_or_batch;
    const size_t rows_sz = static_cast<size_t>(alloc_rows);
    const size_t qh_sz = static_cast<size_t>(q_heads);
    const size_t sp_sz = static_cast<size_t>(num_splits);
    const size_t hd_sz = static_cast<size_t>(head_dim);
    if (rows_sz > SIZE_MAX / qh_sz) {
        return false;
    }
    const size_t rqh = rows_sz * qh_sz;
    if (rqh > SIZE_MAX / sp_sz) {
        return false;
    }
    const size_t rqh_sp = rqh * sp_sz;
    if (hd_sz > SIZE_MAX / sizeof(float)) {
        return false;
    }
    const size_t hd_bytes = hd_sz * sizeof(float);
    if (rqh_sp > (SIZE_MAX - 255u) / sizeof(float) ||
        rqh_sp > (SIZE_MAX - 255u) / hd_bytes) {
        return false;
    }
    const size_t out_bytes = nc_align256(rqh_sp * hd_bytes);
    const size_t ml_bytes = nc_align256(rqh_sp * sizeof(float));
    if (out_bytes > SIZE_MAX - ml_bytes || out_bytes + ml_bytes > SIZE_MAX - ml_bytes) {
        return false;
    }
    const size_t need_bytes = out_bytes + ml_bytes + ml_bytes;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) {
        (void)cudaGetLastError();
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const bool capturing = (cap_status != cudaStreamCaptureStatusNone);
    NcDsaSplitKvScratch& s = nc_dsa_splitkv_scratch(dev_id, is_dpos);
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.cap < need_bytes || s.ptr == nullptr) {
        if (capturing) {
            return false;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (s.ptr != nullptr) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(p);
                return false;
            }
            if (s.pinned_by_graph) {
                // Keep pointers alive permanently if captured by any CUDA graph.
                auto* node = new NcDsaSplitKvScratch::RetiredNode{s.ptr, s.retired};
                s.retired = node;
            } else {
                if (cudaFree(s.ptr) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
            s.pinned_by_graph = false;
        }
        s.ptr = p;
        s.cap = need_bytes;
    }
    if (capturing) {
        s.pinned_by_graph = true;
    }

    uint8_t* base = static_cast<uint8_t*>(s.ptr);
    out->partial_out = reinterpret_cast<float*>(base);
    base += out_bytes;
    out->partial_m = reinterpret_cast<float*>(base);
    base += ml_bytes;
    out->partial_l = reinterpret_cast<float*>(base);
    return true;
}

__device__ __forceinline__ float nc_subwarp_sum_16(float v, uint32_t mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

template <int32_t HEAD_DIM, bool SPARSE>
__device__ __forceinline__ void nc_dsa_splitkv_stage1_vec_loop(
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ row_idx,
    const float (&q_r)[8],
    float (&acc_r)[8],
    float& m_val,
    float& l_val,
    int32_t s_start,
    int32_t s_end,
    int32_t sub_id,
    int32_t slane,
    uint32_t sw_mask,
    int32_t kv_len,
    int32_t kv_heads,
    int32_t kvh,
    int32_t causal_limit,
    float sm_scale_log2) {
    constexpr bool TWO_TOK = (HEAD_DIM == 128);
    constexpr int32_t N_SUB = TWO_TOK ? 8 : 4;
    const int64_t kv_stride = static_cast<int64_t>(kv_heads) * HEAD_DIM;
    const int64_t kvh_off = static_cast<int64_t>(kvh) * HEAD_DIM;
    const __half* k_head = k_cache_f16 + kvh_off;
    const __half* v_head = v_cache_f16 + kvh_off;
    for (int32_t j = s_start + sub_id; j < s_end; j += N_SUB) {
        const int32_t t = SPARSE ? __ldg(row_idx + j) : j;
        if (SPARSE && (t < 0 || t >= kv_len || t > causal_limit)) {
            continue;
        }
        const int64_t kv_base = static_cast<int64_t>(t) * kv_stride;
        const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_head + kv_base) + slane);
        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_head + kv_base) + slane);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
        float qk_part = 0.0f;
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const float2 f = __half22float2(kh2[i]);
            qk_part = fmaf(q_r[2 * i], f.x, qk_part);
            qk_part = fmaf(q_r[2 * i + 1], f.y, qk_part);
        }
        const float qk_sum = TWO_TOK ? nc_subwarp_sum_16(qk_part, sw_mask) : nc_warp_sum(qk_part);
        const float score = qk_sum * sm_scale_log2;
        const float new_m = fmaxf(m_val, score);
        float exp_old = 0.0f, exp_new = 0.0f;
        if (m_val == -INFINITY) {
            exp_new = 1.0f;
        } else {
            const float do_old = m_val - new_m, do_new = score - new_m;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp_old) : "f"(do_old));
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp_new) : "f"(do_new));
#else
            exp_old = exp2f(do_old); exp_new = exp2f(do_new);
#endif
        }
        l_val = fmaf(l_val, exp_old, exp_new);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const float2 f = __half22float2(vh2[i]);
            acc_r[2 * i] = fmaf(exp_new, f.x, acc_r[2 * i] * exp_old);
            acc_r[2 * i + 1] = fmaf(exp_new, f.y, acc_r[2 * i + 1] * exp_old);
        }
        m_val = new_m;
    }
}

// Stage 1 of capture-safe Split-KV FlashDecoding.
// Grid: (q_heads, rows_or_batch, num_splits), Block: 128 (4 warps).
// For HEAD_DIM=128, each warp runs 2 tokens in parallel across two 16-lane sub-warps.
// Writes unnormalized weighted V sum in log2-scaled softmax basis to partial_out.
template <int32_t HEAD_DIM>
__device__ __forceinline__ void nc_dsa_splitkv_stage1_impl(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ idx_topk,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t kv_len,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t topk,
    int32_t num_splits,
    float sm_scale,
    int32_t causal_limit,
    bool force_scalar) {
    constexpr bool TWO_TOK = (HEAD_DIM == 128);
    constexpr int32_t N_SUB = TWO_TOK ? 8 : 4;
    constexpr int32_t N_F4 = HEAD_DIM / 4;

    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t split_id = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int64_t ml_idx = (static_cast<int64_t>(row) * q_heads + qh) * num_splits + split_id;
    float4* p_out_f4 = reinterpret_cast<float4*>(partial_out + ml_idx * HEAD_DIM);

    const int64_t lim64 = (causal_limit < 0) ? 0 : (static_cast<int64_t>(causal_limit) + 1);
    const int32_t end_t = (lim64 < static_cast<int64_t>(kv_len)) ? static_cast<int32_t>(lim64) : kv_len;
    const int32_t tok_total = (kv_len <= topk) ? end_t : topk;

    if ((kv_len > topk && !idx_topk) || tok_total <= 0) {
        if (tid < N_F4) {
            p_out_f4[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (tid == 0) {
            partial_m[ml_idx] = -INFINITY;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    const int64_t chunk = (static_cast<int64_t>(tok_total) + num_splits - 1) / num_splits;
    const int64_t s_start64 = static_cast<int64_t>(split_id) * chunk;
    const int64_t s_end64 = (s_start64 + chunk < tok_total) ? (s_start64 + chunk) : tok_total;
    if (s_start64 >= s_end64) {
        if (tid < N_F4) {
            p_out_f4[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (tid == 0) {
            partial_m[ml_idx] = -INFINITY;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }
    const int32_t s_start = static_cast<int32_t>(s_start64);
    const int32_t s_end = static_cast<int32_t>(s_end64);

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t kvh = qh / (q_heads / kv_heads);
    const __half* q_vec = q_f16 + (static_cast<int64_t>(row) * q_heads + qh) * HEAD_DIM;
    const float sm_scale_log2 = sm_scale * NC_DSA_LOG2E;

    alignas(16) __shared__ float smem_acc[N_SUB][HEAD_DIM];
    __shared__ float smem_m[N_SUB];
    __shared__ float smem_l[N_SUB];
    __shared__ float smem_red[4];

    if (!force_scalar) {
        const int32_t sub_id = TWO_TOK ? (tid >> 4) : warp;
        const int32_t slane = TWO_TOK ? (lane & 15) : lane;
        const uint32_t sw_mask = TWO_TOK ? ((lane < 16) ? 0x0000ffffu : 0xffff0000u) : 0xffffffffu;

        float q_r[8];
        float acc_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_vec) + slane);
        const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const float2 f = __half22float2(qh2[i]);
            q_r[2 * i] = f.x;
            q_r[2 * i + 1] = f.y;
        }

        float m_val = -INFINITY;
        float l_val = 0.0f;

        if (kv_len <= topk) {
            nc_dsa_splitkv_stage1_vec_loop<HEAD_DIM, false>(
                k_cache_f16, v_cache_f16, nullptr, q_r, acc_r, m_val, l_val,
                s_start, s_end, sub_id, slane, sw_mask, kv_len, kv_heads, kvh, causal_limit, sm_scale_log2);
        } else {
            const int32_t* row_idx = idx_topk + static_cast<int64_t>(row) * topk;
            nc_dsa_splitkv_stage1_vec_loop<HEAD_DIM, true>(
                k_cache_f16, v_cache_f16, row_idx, q_r, acc_r, m_val, l_val,
                s_start, s_end, sub_id, slane, sw_mask, kv_len, kv_heads, kvh, causal_limit, sm_scale_log2);
        }

        if (slane == 0) {
            smem_m[sub_id] = m_val;
            smem_l[sub_id] = l_val;
        }
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            smem_acc[sub_id][slane * 8 + i] = acc_r[i];
        }
        __syncthreads();

        if (tid < N_F4) {
            float m_split = -INFINITY;
            #pragma unroll
            for (int32_t w = 0; w < N_SUB; ++w) {
                if (smem_l[w] > 0.0f) {
                    m_split = fmaxf(m_split, smem_m[w]);
                }
            }
            float l_split = 0.0f;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m_split != -INFINITY) {
                #pragma unroll
                for (int32_t w = 0; w < N_SUB; ++w) {
                    const float lw = smem_l[w];
                    if (lw > 0.0f) {
                        const float sc = exp2f(smem_m[w] - m_split);
                        l_split += lw * sc;
                        const float4 a = *reinterpret_cast<const float4*>(&smem_acc[w][tid * 4]);
                        acc.x = fmaf(a.x, sc, acc.x);
                        acc.y = fmaf(a.y, sc, acc.y);
                        acc.z = fmaf(a.z, sc, acc.z);
                        acc.w = fmaf(a.w, sc, acc.w);
                    }
                }
            }
            p_out_f4[tid] = acc;
            if (tid == 0) {
                partial_m[ml_idx] = (l_split > 0.0f) ? m_split : -INFINITY;
                partial_l[ml_idx] = l_split;
            }
        }
        return;
    }

    // Scalar fallback for per-slot misaligned K/V caches in batched_dpos.
    const float q0 = __half2float(q_vec[tid]);
    const float q1 = TWO_TOK ? 0.0f : __half2float(q_vec[tid + 128]);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;
    const int32_t* row_idx = (kv_len <= topk) ? nullptr : (idx_topk + static_cast<int64_t>(row) * topk);
    for (int32_t j = s_start; j < s_end; ++j) {
        const int32_t t = row_idx ? row_idx[j] : j;
        if (row_idx && (t < 0 || t >= kv_len || t > causal_limit)) {
            continue;
        }
        const int64_t kv_base = (static_cast<int64_t>(t) * kv_heads + kvh) * HEAD_DIM;
        float qk_part = q0 * __half2float(k_cache_f16[kv_base + tid]);
        if (!TWO_TOK) {
            qk_part = fmaf(q1, __half2float(k_cache_f16[kv_base + tid + 128]), qk_part);
        }
        qk_part = nc_warp_sum(qk_part);
        if (lane == 0) {
            smem_red[warp] = qk_part;
        }
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 4) ? smem_red[lane] : 0.0f;
            s = nc_warp_sum(s);
            if (lane == 0) {
                smem_red[0] = s;
            }
        }
        __syncthreads();
        const float score = smem_red[0] * sm_scale_log2;
        const float new_m = fmaxf(m_val, score);
        const float exp_old = (m_val == -INFINITY) ? 0.0f : exp2f(m_val - new_m);
        const float exp_new = exp2f(score - new_m);
        l_val = fmaf(l_val, exp_old, exp_new);
        acc0 = fmaf(exp_new, __half2float(v_cache_f16[kv_base + tid]), acc0 * exp_old);
        if (!TWO_TOK) {
            acc1 = fmaf(exp_new, __half2float(v_cache_f16[kv_base + tid + 128]), acc1 * exp_old);
        }
        m_val = new_m;
    }
    float* p_out = partial_out + ml_idx * HEAD_DIM;
    p_out[tid] = acc0;
    if (!TWO_TOK) {
        p_out[tid + 128] = acc1;
    }
    if (tid == 0) {
        partial_m[ml_idx] = (l_val > 0.0f) ? m_val : -INFINITY;
        partial_l[ml_idx] = l_val;
    }
}

template <int32_t HEAD_DIM>
__device__ __forceinline__ void nc_dsa_splitkv_combine_impl(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __half* __restrict__ out_f16,
    int32_t q_heads,
    int32_t num_splits) {
    constexpr int32_t ACTIVE_LANES = HEAD_DIM / 8;  // 16 (HD=128) or 32 (HD=256)
    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (lane >= ACTIVE_LANES) {
        return;
    }

    const int64_t base_s = (static_cast<int64_t>(row) * q_heads + qh) * num_splits;
    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float4* partial_out_f4 = reinterpret_cast<const float4*>(partial_out);

    for (int32_t s = 0; s < num_splits; ++s) {
        const float l_s = __ldg(partial_l + base_s + s);
        const float m_s = __ldg(partial_m + base_s + s);
        if (l_s <= 0.0f || m_s == -INFINITY) {
            continue;
        }
        const float4* p_s = partial_out_f4 + (base_s + s) * (HEAD_DIM / 4);
        const float4 v0 = __ldg(p_s + lane * 2 + 0);
        const float4 v1 = __ldg(p_s + lane * 2 + 1);
        const float new_m = fmaxf(m_acc, m_s);
        const float sc_old = (m_acc == -INFINITY) ? 0.0f : exp2f(m_acc - new_m);
        const float sc_new = exp2f(m_s - new_m);
        l_acc = fmaf(l_acc, sc_old, l_s * sc_new);
        o0[0] = fmaf(v0.x, sc_new, o0[0] * sc_old);
        o0[1] = fmaf(v0.y, sc_new, o0[1] * sc_old);
        o0[2] = fmaf(v0.z, sc_new, o0[2] * sc_old);
        o0[3] = fmaf(v0.w, sc_new, o0[3] * sc_old);
        o1[0] = fmaf(v1.x, sc_new, o1[0] * sc_old);
        o1[1] = fmaf(v1.y, sc_new, o1[1] * sc_old);
        o1[2] = fmaf(v1.z, sc_new, o1[2] * sc_old);
        o1[3] = fmaf(v1.w, sc_new, o1[3] * sc_old);
        m_acc = new_m;
    }

    const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    uint4 ov;
    __half2* oh2 = reinterpret_cast<__half2*>(&ov);
    oh2[0] = __floats2half2_rn(o0[0] * inv_l, o0[1] * inv_l);
    oh2[1] = __floats2half2_rn(o0[2] * inv_l, o0[3] * inv_l);
    oh2[2] = __floats2half2_rn(o1[0] * inv_l, o1[1] * inv_l);
    oh2[3] = __floats2half2_rn(o1[2] * inv_l, o1[3] * inv_l);
    __half* out_vec = out_f16 + (static_cast<int64_t>(row) * q_heads + qh) * HEAD_DIM;
    reinterpret_cast<uint4*>(out_vec)[lane] = ov;
}

template <int32_t HEAD_DIM>
__global__ void nc_dsa_splitkv_stage1_f16_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ idx_topk,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int32_t kv_len,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t topk,
    int32_t num_splits,
    float sm_scale,
    int32_t q_pos_offset) {
    nc_dsa_splitkv_stage1_impl<HEAD_DIM>(
        q_f16, k_cache_f16, v_cache_f16, idx_topk,
        partial_out, partial_m, partial_l,
        kv_len, q_heads, kv_heads, topk, num_splits, sm_scale,
        q_pos_offset + static_cast<int32_t>(blockIdx.y),
        false);
}

template <int32_t HEAD_DIM>
__global__ void nc_dsa_splitkv_combine_f16_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __half* __restrict__ out_f16,
    int32_t q_heads,
    int32_t num_splits) {
    nc_dsa_splitkv_combine_impl<HEAD_DIM>(
        partial_out, partial_m, partial_l, out_f16, q_heads, num_splits);
}

template <int32_t HEAD_DIM>
__global__ void nc_dsa_splitkv_stage1_batched_dpos_f16_kernel(
    const __half* __restrict__ q_f16,
    void* const* __restrict__ k_cache_ptrs,
    void* const* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ idx_topk,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t topk,
    int32_t num_splits,
    float sm_scale) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t sid = d_slot_ids[b];
    if (sid < 0) {
        return;
    }
    const __half* k_cache = reinterpret_cast<const __half*>(k_cache_ptrs[sid]);
    const __half* v_cache = reinterpret_cast<const __half*>(v_cache_ptrs[sid]);
    if (!k_cache || !v_cache) {
        return;
    }
    const int32_t pos = d_positions[b];
    if (pos < 0) {
        return;
    }
    const int64_t kv_len64 = static_cast<int64_t>(pos) + 1;
    if (kv_len64 > INT32_MAX) {
        return;
    }
    const int32_t kv_len = static_cast<int32_t>(kv_len64);
    if (kv_len > topk && !idx_topk) {
        return;
    }
    const bool kv_aligned16 =
        (((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 15u) == 0u);
    nc_dsa_splitkv_stage1_impl<HEAD_DIM>(
        q_f16, k_cache, v_cache, idx_topk,
        partial_out, partial_m, partial_l,
        kv_len, q_heads, kv_heads, topk, num_splits, sm_scale, pos,
        !kv_aligned16);
}

template <int32_t HEAD_DIM>
__global__ void nc_dsa_splitkv_combine_batched_dpos_f16_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    void* const* __restrict__ k_cache_ptrs,
    void* const* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t q_heads,
    int32_t topk,
    int32_t num_splits) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t sid = d_slot_ids[b];
    if (sid < 0) {
        return;
    }
    const void* k_cache = k_cache_ptrs[sid];
    const void* v_cache = v_cache_ptrs[sid];
    if (!k_cache || !v_cache) {
        return;
    }
    const int32_t pos = d_positions[b];
    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    constexpr int32_t ACTIVE_LANES = HEAD_DIM / 8;
    if (pos < 0) {
        if (lane < ACTIVE_LANES) {
            __half* out_vec = out_f16 + (static_cast<int64_t>(b) * q_heads + qh) * HEAD_DIM;
            reinterpret_cast<uint4*>(out_vec)[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const int64_t kv_len64 = static_cast<int64_t>(pos) + 1;
    if (kv_len64 > INT32_MAX) {
        return;
    }
    if (static_cast<int32_t>(kv_len64) > topk && !idx_topk) {
        if (lane < ACTIVE_LANES) {
            __half* out_vec = out_f16 + (static_cast<int64_t>(b) * q_heads + qh) * HEAD_DIM;
            reinterpret_cast<uint4*>(out_vec)[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    nc_dsa_splitkv_combine_impl<HEAD_DIM>(
        partial_out, partial_m, partial_l, out_f16, q_heads, num_splits);
}

__global__ void nc_dsa_sparse_attn_f16_kernel(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16,
    int32_t kv_len,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t topk,
    float sm_scale,
    int32_t q_pos_offset) {
    nc_dsa_sparse_attn_f16_impl(
        q_f16, k_cache_f16, v_cache_f16, idx_topk, out_f16,
        kv_len, q_heads, kv_heads, head_dim, topk, sm_scale,
        q_pos_offset + static_cast<int32_t>(blockIdx.y));
}

__global__ void nc_dsa_sparse_attn_batched_dpos_f16_kernel(
    const __half* __restrict__ q_f16,
    void* const* __restrict__ k_cache_ptrs,
    void* const* __restrict__ v_cache_ptrs,
    const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t topk,
    float sm_scale) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t sid = d_slot_ids[b];
    if (sid < 0) {
        return;
    }
    const __half* k_cache = reinterpret_cast<const __half*>(k_cache_ptrs[sid]);
    const __half* v_cache = reinterpret_cast<const __half*>(v_cache_ptrs[sid]);
    if (!k_cache || !v_cache) {
        return;
    }
    const int32_t pos = d_positions[b];
    if (pos < 0) {
        const int32_t qh = static_cast<int32_t>(blockIdx.x);
        __half* out_vec = out_f16 + (static_cast<int64_t>(b) * q_heads + qh) * head_dim;
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
            out_vec[d] = __float2half_rn(0.0f);
        }
        return;
    }
    const int64_t kv_len64 = static_cast<int64_t>(pos) + 1;
    if (kv_len64 > INT32_MAX) {
        return;
    }
    nc_dsa_sparse_attn_f16_impl(
        q_f16, k_cache, v_cache, idx_topk, out_f16,
        static_cast<int32_t>(kv_len64), q_heads, kv_heads, head_dim, topk, sm_scale, pos);
}

template <int32_t HEAD_DIM>
es_status_t nc_dsa_launch_splitkv_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16,
    const int32_t* idx_topk, void* out_f16, const NcDsaSplitKvBuffers& scratch,
    int32_t rows, int32_t kv_len, int32_t q_heads, int32_t kv_heads,
    int32_t topk, int32_t num_splits, float sm_scale, int32_t q_pos_offset,
    cudaStream_t cu_stream) {
    const dim3 s1_grid(static_cast<uint32_t>(q_heads), static_cast<uint32_t>(rows), static_cast<uint32_t>(num_splits));
    const dim3 s2_grid(static_cast<uint32_t>(q_heads), static_cast<uint32_t>(rows), 1);
    nc_dsa_splitkv_stage1_f16_kernel<HEAD_DIM><<<s1_grid, dim3(128, 1, 1), 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_f16), reinterpret_cast<const __half*>(k_cache_f16),
        reinterpret_cast<const __half*>(v_cache_f16), idx_topk,
        scratch.partial_out, scratch.partial_m, scratch.partial_l,
        kv_len, q_heads, kv_heads, topk, num_splits, sm_scale, q_pos_offset);
    if (cudaGetLastError() != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    nc_dsa_splitkv_combine_f16_kernel<HEAD_DIM><<<s2_grid, dim3(32, 1, 1), 0, cu_stream>>>(
        scratch.partial_out, scratch.partial_m, scratch.partial_l,
        reinterpret_cast<__half*>(out_f16), q_heads, num_splits);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

template <int32_t HEAD_DIM>
es_status_t nc_dsa_launch_splitkv_dpos_f16(
    const void* q_f16, void* const* k_cache_ptrs, void* const* v_cache_ptrs,
    const int32_t* idx_topk, void* out_f16, const int32_t* d_slot_ids,
    const int32_t* d_positions, const NcDsaSplitKvBuffers& scratch,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads,
    int32_t topk, int32_t num_splits, float sm_scale, cudaStream_t cu_stream) {
    const dim3 s1_grid(static_cast<uint32_t>(q_heads), static_cast<uint32_t>(batch_size), static_cast<uint32_t>(num_splits));
    const dim3 s2_grid(static_cast<uint32_t>(q_heads), static_cast<uint32_t>(batch_size), 1);
    nc_dsa_splitkv_stage1_batched_dpos_f16_kernel<HEAD_DIM><<<s1_grid, dim3(128, 1, 1), 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_f16), k_cache_ptrs, v_cache_ptrs, idx_topk,
        scratch.partial_out, scratch.partial_m, scratch.partial_l,
        d_slot_ids, d_positions, q_heads, kv_heads, topk, num_splits, sm_scale);
    if (cudaGetLastError() != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    nc_dsa_splitkv_combine_batched_dpos_f16_kernel<HEAD_DIM><<<s2_grid, dim3(32, 1, 1), 0, cu_stream>>>(
        scratch.partial_out, scratch.partial_m, scratch.partial_l,
        k_cache_ptrs, v_cache_ptrs, idx_topk, reinterpret_cast<__half*>(out_f16),
        d_slot_ids, d_positions, q_heads, topk, num_splits);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" es_status_t es_nc_dsa_attn_prewarm_scratch(
    int32_t max_batch_size,
    int32_t max_q_heads,
    int32_t max_head_dim,
    es_stream_t stream) {
    if (max_batch_size <= 0 || max_batch_size > 64 ||
        max_q_heads <= 0 || max_q_heads > 128 ||
        (max_head_dim != 128 && max_head_dim != 256)) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t splits_b1 = nc_dsa_compute_num_splits(1, max_q_heads, 2048);
    const int32_t splits_bmax = nc_dsa_compute_num_splits(max_batch_size, max_q_heads, 2048);
    const int32_t max_splits = (splits_b1 > splits_bmax) ? splits_b1 : splits_bmax;
    NcDsaSplitKvBuffers scratch{};
    if (!nc_dsa_ensure_splitkv_scratch(max_batch_size, max_q_heads, max_splits, max_head_dim,
            true, reinterpret_cast<cudaStream_t>(stream), &scratch)) {
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

extern "C" es_status_t es_nc_dsa_sparse_attn_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    const int32_t* idx_topk,
    void* out_f16,
    int32_t rows,
    int32_t kv_len,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t topk,
    float sm_scale,
    int32_t q_pos_offset,
    es_stream_t stream) {
    if (!q_f16 || !k_cache_f16 || !v_cache_f16 || !out_f16) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0 || kv_len <= 0 || q_heads <= 0 || kv_heads <= 0 ||
        (q_heads % kv_heads) != 0 || head_dim <= 0 || head_dim > 256 || topk <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (kv_len > topk && !idx_topk) {
        return ES_ERR_INVALID_ARG;
    }

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(q_f16) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(k_cache_f16) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(v_cache_f16) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_f16) & 15u) == 0);
    if (kv_len <= topk && rows >= 16 && aligned16 && (head_dim == 128 || head_dim == 256)) {
        const dim3 tc_grid(static_cast<uint32_t>((rows + 63) / 64), static_cast<uint32_t>(q_heads), 1);
        if (head_dim == 256) {
            nc_dsa_sparse_attn_tc_f16_kernel<256><<<tc_grid, dim3(256, 1, 1), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const __half*>(q_f16), reinterpret_cast<const __half*>(k_cache_f16),
                reinterpret_cast<const __half*>(v_cache_f16), reinterpret_cast<__half*>(out_f16),
                rows, kv_len, q_heads, kv_heads, sm_scale, q_pos_offset);
        } else {
            nc_dsa_sparse_attn_tc_f16_kernel<128><<<tc_grid, dim3(128, 1, 1), 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const __half*>(q_f16), reinterpret_cast<const __half*>(k_cache_f16),
                reinterpret_cast<const __half*>(v_cache_f16), reinterpret_cast<__half*>(out_f16),
                rows, kv_len, q_heads, kv_heads, sm_scale, q_pos_offset);
        }
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    if (kv_len > topk && aligned16 && (head_dim == 256 || head_dim == 128) &&
        ((q_heads / kv_heads) % 16) == 0) {
        es_status_t mqa_st = ES_OK;
        if (es_nc_gdp_dsa::nc_dsa_try_launch_mqa_f16(
                q_f16, k_cache_f16, v_cache_f16, idx_topk, out_f16,
                rows, kv_len, q_heads, kv_heads, head_dim, topk,
                sm_scale, q_pos_offset, reinterpret_cast<cudaStream_t>(stream), &mqa_st)) {
            return mqa_st;
        }
    }

    if (aligned16 && (head_dim == 128 || head_dim == 256)) {
        const int32_t eff_len = (kv_len < topk) ? kv_len : topk;
        const int32_t num_splits = nc_dsa_compute_num_splits(rows, q_heads, eff_len);
        cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
        NcDsaSplitKvBuffers scratch;
        if (num_splits > 1 &&
            nc_dsa_ensure_splitkv_scratch(rows, q_heads, num_splits, head_dim, false, cu_stream, &scratch)) {
            return (head_dim == 256)
                ? nc_dsa_launch_splitkv_f16<256>(q_f16, k_cache_f16, v_cache_f16, idx_topk, out_f16, scratch,
                    rows, kv_len, q_heads, kv_heads, topk, num_splits, sm_scale, q_pos_offset, cu_stream)
                : nc_dsa_launch_splitkv_f16<128>(q_f16, k_cache_f16, v_cache_f16, idx_topk, out_f16, scratch,
                    rows, kv_len, q_heads, kv_heads, topk, num_splits, sm_scale, q_pos_offset, cu_stream);
        }
    }

    const dim3 grid(static_cast<uint32_t>(q_heads), static_cast<uint32_t>(rows), 1);
    const dim3 block(256, 1, 1);
    nc_dsa_sparse_attn_f16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(q_f16), reinterpret_cast<const __half*>(k_cache_f16),
        reinterpret_cast<const __half*>(v_cache_f16), idx_topk, reinterpret_cast<__half*>(out_f16),
        kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, q_pos_offset);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_nc_dsa_kv_append_batched_dpos_f16(
    const void* k_in, const void* v_in, const void* idx_k_in,
    void* const* k_cache_ptrs, void* const* v_cache_ptrs, void* const* idx_k_cache_ptrs,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t kv_dim, int32_t idx_dim, int32_t kv_cap,
    es_stream_t stream) {
    if (!k_in || !v_in || !k_cache_ptrs || !v_cache_ptrs || !d_slot_ids || !d_positions) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || kv_dim <= 0 || idx_dim < 0 || kv_cap <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t max_dim = (kv_dim > idx_dim) ? kv_dim : idx_dim;
    const dim3 grid(static_cast<uint32_t>((max_dim + 255) / 256), static_cast<uint32_t>(batch_size), 1);
    const dim3 block(256, 1, 1);
    nc_dsa_kv_append_batched_dpos_f16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(k_in), reinterpret_cast<const __half*>(v_in),
        reinterpret_cast<const __half*>(idx_k_in), k_cache_ptrs, v_cache_ptrs, idx_k_cache_ptrs,
        d_slot_ids, d_positions, kv_dim, idx_dim, kv_cap);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_nc_dsa_sparse_attn_batched_dpos_f16(
    const void* q_f16, void* const* k_cache_ptrs, void* const* v_cache_ptrs,
    const int32_t* idx_topk, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t q_heads, int32_t kv_heads, int32_t head_dim, int32_t topk,
    float sm_scale, es_stream_t stream) {
    if (!q_f16 || !k_cache_ptrs || !v_cache_ptrs || !out_f16 || !d_slot_ids || !d_positions) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256 || topk <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const bool q_out_aligned16 =
        (((reinterpret_cast<uintptr_t>(q_f16) | reinterpret_cast<uintptr_t>(out_f16)) & 15u) == 0u);
    if (q_out_aligned16 && (head_dim == 128 || head_dim == 256)) {
        const int32_t num_splits = nc_dsa_compute_num_splits(batch_size, q_heads, topk);
        cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
        NcDsaSplitKvBuffers scratch;
        if (num_splits > 1 &&
            nc_dsa_ensure_splitkv_scratch(batch_size, q_heads, num_splits, head_dim, true, cu_stream, &scratch)) {
            return (head_dim == 256)
                ? nc_dsa_launch_splitkv_dpos_f16<256>(q_f16, k_cache_ptrs, v_cache_ptrs, idx_topk, out_f16,
                    d_slot_ids, d_positions, scratch, batch_size, q_heads, kv_heads, topk, num_splits, sm_scale, cu_stream)
                : nc_dsa_launch_splitkv_dpos_f16<128>(q_f16, k_cache_ptrs, v_cache_ptrs, idx_topk, out_f16,
                    d_slot_ids, d_positions, scratch, batch_size, q_heads, kv_heads, topk, num_splits, sm_scale, cu_stream);
        }
    }

    const dim3 grid(static_cast<uint32_t>(q_heads), static_cast<uint32_t>(batch_size), 1);
    const dim3 block(256, 1, 1);
    nc_dsa_sparse_attn_batched_dpos_f16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(q_f16), k_cache_ptrs, v_cache_ptrs, idx_topk,
        reinterpret_cast<__half*>(out_f16), d_slot_ids, d_positions,
        q_heads, kv_heads, head_dim, topk, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
