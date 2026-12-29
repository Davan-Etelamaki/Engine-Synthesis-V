// NemoChonk DSA MQA-grouped (BLOCK_M=16) Tensor Core sparse-gather attention kernels.
// Supports FP16 and FP8 (e4m3fn + planar f32 per-token-head scale) KV caches with Split-KV
// decode and dense-causal prefix bypass for head dimensions 128 and 256.
#include "es_kernels/nemochonk.h"
#include "nc_dsa_fp8_common.cuh"
#include "nemochonk/gdp_ops/nc_gdp_dsa_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

namespace {

using es_nc_dsa_fp8::nc_e4m3fn_to_f32_sw;
using es_nc_dsa_fp8::nc_e4m3x16_to_f16x16_u4;
using es_nc_dsa_fp8::nc_is_aligned16;
using es_nc_dsa_fp8::nc_load_scale_safe;
using es_nc_dsa_fp8::nc_warp_max;
using es_nc_gdp_dsa::nc_align256;
using es_nc_gdp_dsa::nc_cp_async16;
using es_nc_gdp_dsa::nc_cp_async_commit;
using es_nc_gdp_dsa::nc_cp_async_wait_all;
using es_nc_gdp_dsa::nc_ldmatrix_x2;
using es_nc_gdp_dsa::nc_ldmatrix_x4;
using es_nc_gdp_dsa::nc_ldmatrix_x4_trans;
using es_nc_gdp_dsa::nc_mma_m16n8k16_f32_f16;
using es_nc_gdp_dsa::nc_smem_u32addr;
using es_nc_gdp_dsa::nc_swiz128_col;
using es_nc_gdp_dsa::nc_warp_sum;

constexpr float NC_MQA_LOG2E = 1.4426950408889634074f;
constexpr int32_t NC_MQA_MAX_SPLITS = 64;
constexpr int32_t NC_MQA_TARGET_CTAS = 192;
constexpr int32_t NC_MQA_MIN_TOKS = 32;

inline int32_t nc_mqa_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline int32_t nc_mqa_compute_num_splits(int32_t rows, int32_t n_groups, int32_t eff_len) {
    if (rows <= 0 || n_groups <= 0 || eff_len <= 0) return 1;
    const int64_t total_ctas = static_cast<int64_t>(rows) * n_groups;
    if (total_ctas >= NC_MQA_TARGET_CTAS) return 1;
    const int32_t max_useful = nc_mqa_clamp_i32(
        static_cast<int32_t>((static_cast<int64_t>(eff_len) + NC_MQA_MIN_TOKS - 1) / NC_MQA_MIN_TOKS),
        1, NC_MQA_MAX_SPLITS);
    const int32_t target = static_cast<int32_t>((static_cast<int64_t>(NC_MQA_TARGET_CTAS) + total_ctas - 1) / total_ctas);
    return nc_mqa_clamp_i32(target, 1, max_useful);
}

struct NcDsaMqaSplitBuffers {
    float* partial_out = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;
};

struct NcDsaMqaSplitScratch {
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

NcDsaMqaSplitScratch& nc_mqa_split_scratch(int dev_id, bool is_dpos) {
    static NcDsaMqaSplitScratch s_devs[2][16];
    return s_devs[is_dpos ? 1 : 0][dev_id];
}

bool nc_mqa_ensure_split_scratch(int32_t rows, int32_t q_heads, int32_t num_splits, int32_t head_dim,
                                 bool is_dpos, cudaStream_t cu_stream, NcDsaMqaSplitBuffers* out) {
    if (!out || rows <= 0 || q_heads <= 0 || num_splits <= 0 || head_dim <= 0) return false;
    const int32_t alloc_rows = (is_dpos && rows < 8) ? 8 : rows;
    const size_t rqh_sz = static_cast<size_t>(alloc_rows) * static_cast<size_t>(q_heads);
    const size_t sp_sz = static_cast<size_t>(num_splits);
    const size_t hd_bytes = static_cast<size_t>(head_dim) * sizeof(float);
    if (rqh_sz > SIZE_MAX / sp_sz) return false;
    const size_t rqh_sp = rqh_sz * sp_sz;
    if (rqh_sp > (SIZE_MAX - 255u) / hd_bytes || rqh_sp > (SIZE_MAX - 255u) / sizeof(float)) return false;
    const size_t out_bytes = nc_align256(rqh_sp * hd_bytes);
    const size_t ml_bytes = nc_align256(rqh_sp * sizeof(float));
    if (out_bytes > SIZE_MAX - ml_bytes || out_bytes + ml_bytes > SIZE_MAX - ml_bytes) return false;
    const size_t need_bytes = out_bytes + ml_bytes + ml_bytes;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) { (void)cudaGetLastError(); return false; }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    const bool capturing = (cap_status != cudaStreamCaptureStatusNone);
    NcDsaMqaSplitScratch& s = nc_mqa_split_scratch(dev_id, is_dpos);
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.cap < need_bytes || s.ptr == nullptr) {
        if (capturing) return false;
        void* p = nullptr;
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (s.ptr != nullptr) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(p);
                return false;
            }
            if (s.pinned_by_graph) s.retired = new NcDsaMqaSplitScratch::RetiredNode{s.ptr, s.retired};
            else if (cudaFree(s.ptr) != cudaSuccess) (void)cudaGetLastError();
            s.pinned_by_graph = false;
        }
        s.ptr = p;
        s.cap = need_bytes;
    }
    if (capturing) s.pinned_by_graph = true;
    uint8_t* base = static_cast<uint8_t*>(s.ptr);
    out->partial_out = reinterpret_cast<float*>(base); base += out_bytes;
    out->partial_m = reinterpret_cast<float*>(base); base += ml_bytes;
    out->partial_l = reinterpret_cast<float*>(base);
    return true;
}

__device__ __forceinline__ int32_t nc_mqa_swiz_p(int32_t row, int32_t col) { return col ^ ((row & 3) << 3); }

__device__ __forceinline__ float nc_mqa_ex2_ftz(float x) {
    float r = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
#else
    r = exp2f(x);
#endif
    return r;
}

template <bool IS_FP8> struct NcMqaFp8Smem;
template <> struct NcMqaFp8Smem<false> { uint32_t unused; };
template <> struct NcMqaFp8Smem<true> {
    float kscale[32];
    float vscale[32];
};

// Loads 32 KV tokens of HEAD_DIM into swizzled smem (single KV load shared by 16 Q heads).
template <int32_t HEAD_DIM, bool IS_FP8>
__device__ __forceinline__ void nc_mqa_load_kv_tile(
    __half (&sh_kv)[32][HEAD_DIM], const int32_t (&sh_idx)[32],
    const void* __restrict__ kv_ptr, int32_t kv_heads, int32_t kvh, int32_t tid) {
    if constexpr (!IS_FP8) {
        constexpr int32_t D_VEC8 = HEAD_DIM / 8;
        const __half* __restrict__ kv_f16 = reinterpret_cast<const __half*>(kv_ptr);
        for (int32_t idx = tid; idx < 32 * D_VEC8; idx += 128) {
            const int32_t r = idx / D_VEC8, col = (idx - r * D_VEC8) << 3;
            const int32_t sw_c = nc_swiz128_col(r, col), t = sh_idx[r];
            if (t >= 0) nc_cp_async16(&sh_kv[r][sw_c], kv_f16 + (static_cast<int64_t>(t) * kv_heads + kvh) * HEAD_DIM + col);
            else *reinterpret_cast<uint4*>(&sh_kv[r][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        nc_cp_async_commit();
    } else {
        constexpr int32_t D_VEC16 = HEAD_DIM / 16;
        const uint8_t* __restrict__ kv_fp8 = reinterpret_cast<const uint8_t*>(kv_ptr);
        const bool base_aligned16 = nc_is_aligned16(kv_fp8);
        for (int32_t idx = tid; idx < 32 * D_VEC16; idx += 128) {
            const int32_t r = idx / D_VEC16, col = (idx - r * D_VEC16) << 4;
            const int32_t sw_c0 = nc_swiz128_col(r, col), sw_c1 = nc_swiz128_col(r, col + 8), t = sh_idx[r];
            if (t >= 0) {
                const uint8_t* src = kv_fp8 + (static_cast<int64_t>(t) * kv_heads + kvh) * HEAD_DIM + col;
                uint4 raw;
                if (base_aligned16) raw = __ldg(reinterpret_cast<const uint4*>(src));
                else {
                    uint8_t tmp[16];
                    #pragma unroll
                    for (int32_t k = 0; k < 16; ++k) tmp[k] = __ldg(src + k);
                    memcpy(&raw, tmp, 16);
                }
                uint4 h_lo, h_hi;
                nc_e4m3x16_to_f16x16_u4(raw, h_lo, h_hi);
                *reinterpret_cast<uint4*>(&sh_kv[r][sw_c0]) = h_lo;
                *reinterpret_cast<uint4*>(&sh_kv[r][sw_c1]) = h_hi;
            } else {
                *reinterpret_cast<uint4*>(&sh_kv[r][sw_c0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_kv[r][sw_c1]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

// Core MQA-grouped BLOCK_M=16 Tensor Core sparse-gather implementation.
// Grid: (rows, kv_heads * (q_per_kv / 16), num_splits), Block: 128 (4 warps).
// Static smem (HD=256): ~42.5 KiB (double-buffered sh_KV), o_acc = 32 regs/thr, STACK:0.
template <int32_t HEAD_DIM, bool IS_FP8, bool SPLIT_KV>
__device__ __forceinline__ void nc_dsa_attn_mqa_tc_impl(
    const __half* __restrict__ q_f16, const void* __restrict__ k_cache, const float* __restrict__ k_scale,
    const void* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16, float* __restrict__ partial_out, float* __restrict__ partial_m,
    float* __restrict__ partial_l, int32_t kv_len, int32_t q_heads, int32_t kv_heads, int32_t topk,
    int32_t num_splits, float sm_scale, int32_t q_pos_offset, int32_t row, int32_t causal_limit) {
    constexpr int32_t BLOCK_N = 32, D_VEC8 = HEAD_DIM / 8, D_PER_WARP = HEAD_DIM / 4;
    constexpr int32_t D_TILES_N16 = D_PER_WARP / 16, D_TILES_N8 = D_PER_WARP / 8;

    alignas(16) __shared__ __half sh_Q[16][HEAD_DIM];
    alignas(16) __shared__ __half sh_KV[2][BLOCK_N][HEAD_DIM];
    alignas(16) __shared__ __half sh_P[16][BLOCK_N];
    __shared__ float sh_m[4][16], sh_l[4][16];
    __shared__ int32_t sh_idx[BLOCK_N];
    __shared__ NcMqaFp8Smem<IS_FP8> sh_fp8;

    const int32_t group_id_blk = static_cast<int32_t>(blockIdx.y);
    const int32_t split_id = SPLIT_KV ? static_cast<int32_t>(blockIdx.z) : 0;
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int32_t group_id = lane >> 2, t_in_grp = lane & 3;
    const int32_t groups_per_kv = (q_heads / kv_heads) / 16;
    const int32_t kvh = group_id_blk / groups_per_kv, qh_base = group_id_blk * 16;
    const int32_t row0 = group_id, row1 = group_id + 8, qh0 = qh_base + row0, qh1 = qh_base + row1;

    const bool dense_bypass = (kv_len <= topk) || (q_pos_offset == 0 && causal_limit < topk);
    const int64_t lim64 = (causal_limit < 0) ? 0 : (static_cast<int64_t>(causal_limit) + 1);
    const int32_t end_dense = (lim64 < static_cast<int64_t>(kv_len)) ? static_cast<int32_t>(lim64) : kv_len;
    const int32_t tok_total = dense_bypass ? end_dense : topk;

    auto write_empty = [&]() {
        const int32_t c_base = warp * D_PER_WARP;
        if constexpr (SPLIT_KV) {
            const int64_t ml0 = (static_cast<int64_t>(row) * q_heads + qh0) * num_splits + split_id;
            const int64_t ml1 = (static_cast<int64_t>(row) * q_heads + qh1) * num_splits + split_id;
            float* po0 = partial_out + ml0 * HEAD_DIM + c_base;
            float* po1 = partial_out + ml1 * HEAD_DIM + c_base;
            #pragma unroll
            for (int32_t nt = 0; nt < D_TILES_N8; ++nt) {
                const int32_t c0 = nt * 8 + (t_in_grp << 1);
                *reinterpret_cast<float2*>(po0 + c0) = make_float2(0.0f, 0.0f);
                *reinterpret_cast<float2*>(po1 + c0) = make_float2(0.0f, 0.0f);
            }
            if (warp == 0 && t_in_grp == 0) {
                partial_m[ml0] = -INFINITY; partial_l[ml0] = 0.0f;
                partial_m[ml1] = -INFINITY; partial_l[ml1] = 0.0f;
            }
        } else {
            __half* o0 = out_f16 + (static_cast<int64_t>(row) * q_heads + qh0) * HEAD_DIM + c_base;
            __half* o1 = out_f16 + (static_cast<int64_t>(row) * q_heads + qh1) * HEAD_DIM + c_base;
            const __half2 z = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int32_t nt = 0; nt < D_TILES_N8; ++nt) {
                const int32_t c0 = nt * 8 + (t_in_grp << 1);
                *reinterpret_cast<__half2*>(o0 + c0) = z;
                *reinterpret_cast<__half2*>(o1 + c0) = z;
            }
        }
    };

    if ((!dense_bypass && !idx_topk) || tok_total <= 0) { write_empty(); return; }

    int32_t s_start = 0, s_end = tok_total;
    if constexpr (SPLIT_KV) {
        const int64_t total_tiles = (static_cast<int64_t>(tok_total) + BLOCK_N - 1) / BLOCK_N;
        const int64_t tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        const int64_t st = static_cast<int64_t>(split_id) * tiles_per_split * BLOCK_N;
        const int64_t en = st + tiles_per_split * BLOCK_N;
        s_start = static_cast<int32_t>(st);
        s_end = (en < tok_total) ? static_cast<int32_t>(en) : tok_total;
        if (s_start >= s_end) { write_empty(); return; }
    }

    for (int32_t idx = tid; idx < 16 * D_VEC8; idx += 128) {
        const int32_t r = idx / D_VEC8, col = (idx - r * D_VEC8) << 3;
        nc_cp_async16(&sh_Q[r][nc_swiz128_col(r, col)],
                      q_f16 + (static_cast<int64_t>(row) * q_heads + qh_base + r) * HEAD_DIM + col);
    }
    nc_cp_async_commit();
    nc_cp_async_wait_all();
    __syncthreads();

    const float sm_scale_log2 = sm_scale * NC_MQA_LOG2E;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f, ov0 = 0.0f, ov1 = 0.0f;
    float o_acc[D_TILES_N8][4];
    #pragma unroll
    for (int32_t nt = 0; nt < D_TILES_N8; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;

    const int32_t qm_row = lane & 15, a_col_off = (lane >> 4) * 8;
    const int32_t k_row_off = warp * 8 + (lane & 7), k_col_off = ((lane >> 3) & 1) * 8;
    const int32_t v_row_off = lane & 15, v_col_off = (lane >> 4) * 8, w_d_base = warp * D_PER_WARP;
    const int32_t tc0 = warp * 8 + (t_in_grp << 1), tc1 = tc0 + 1;
    const int32_t* row_idx = dense_bypass ? nullptr : (idx_topk + static_cast<int64_t>(row) * topk);

    for (int32_t kv_start = s_start; kv_start < s_end; kv_start += BLOCK_N) {
        if (tid < BLOCK_N) {
            const int32_t j = kv_start + tid;
            int32_t t = -1;
            if (j < s_end) {
                t = dense_bypass ? j : __ldg(row_idx + j);
                if (t < 0 || t >= kv_len || t > causal_limit) t = -1;
            }
            sh_idx[tid] = t;
            if constexpr (IS_FP8) {
                if (t >= 0) {
                    const int64_t sc_off = static_cast<int64_t>(t) * kv_heads + kvh;
                    sh_fp8.kscale[tid] = nc_load_scale_safe(k_scale, sc_off);
                    sh_fp8.vscale[tid] = nc_load_scale_safe(v_scale, sc_off);
                } else { sh_fp8.kscale[tid] = 0.0f; sh_fp8.vscale[tid] = 0.0f; }
            }
        }
        __syncthreads();

        nc_mqa_load_kv_tile<HEAD_DIM, IS_FP8>(sh_KV[0], sh_idx, k_cache, kv_heads, kvh, tid);
        if constexpr (!IS_FP8) nc_cp_async_wait_all();
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll 1
        for (int32_t ks = 0; ks < HEAD_DIM; ks += 16) {
            uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
            nc_ldmatrix_x4(qa0, qa1, qa2, qa3, nc_smem_u32addr(&sh_Q[qm_row][nc_swiz128_col(qm_row, ks + a_col_off)]));
            nc_ldmatrix_x2(kb0, kb1, nc_smem_u32addr(&sh_KV[0][k_row_off][nc_swiz128_col(k_row_off, ks + k_col_off)]));
            nc_mma_m16n8k16_f32_f16(s0, s1, s2, s3, qa0, qa1, qa2, qa3, kb0, kb1, s0, s1, s2, s3);
        }
        if constexpr (!IS_FP8) nc_mqa_load_kv_tile<HEAD_DIM, false>(sh_KV[1], sh_idx, v_cache, kv_heads, kvh, tid);

        const bool valid0 = (sh_idx[tc0] >= 0), valid1 = (sh_idx[tc1] >= 0);
        float ksc0 = sm_scale_log2, ksc1 = sm_scale_log2;
        if constexpr (IS_FP8) { ksc0 = sm_scale_log2 * sh_fp8.kscale[tc0]; ksc1 = sm_scale_log2 * sh_fp8.kscale[tc1]; }
        s0 = valid0 ? (s0 * ksc0) : -FLT_MAX; s1 = valid1 ? (s1 * ksc1) : -FLT_MAX;
        s2 = valid0 ? (s2 * ksc0) : -FLT_MAX; s3 = valid1 ? (s3 * ksc1) : -FLT_MAX;

        float wm0 = fmaxf(s0, s1);
        wm0 = fmaxf(wm0, __shfl_xor_sync(0xffffffffu, wm0, 1)); wm0 = fmaxf(wm0, __shfl_xor_sync(0xffffffffu, wm0, 2));
        float wm1 = fmaxf(s2, s3);
        wm1 = fmaxf(wm1, __shfl_xor_sync(0xffffffffu, wm1, 1)); wm1 = fmaxf(wm1, __shfl_xor_sync(0xffffffffu, wm1, 2));
        if (t_in_grp == 0) { sh_m[warp][row0] = wm0; sh_m[warp][row1] = wm1; }
        __syncthreads();

        const float tmax0 = fmaxf(fmaxf(sh_m[0][row0], sh_m[1][row0]), fmaxf(sh_m[2][row0], sh_m[3][row0]));
        const float tmax1 = fmaxf(fmaxf(sh_m[0][row1], sh_m[1][row1]), fmaxf(sh_m[2][row1], sh_m[3][row1]));
        const float new_m0 = fmaxf(m0, tmax0), new_m1 = fmaxf(m1, tmax1);
        const bool first0 = (m0 == -FLT_MAX), first1 = (m1 == -FLT_MAX);
        const float alpha0 = (first0 || new_m0 == -FLT_MAX) ? 0.0f : nc_mqa_ex2_ftz(m0 - new_m0);
        const float alpha1 = (first1 || new_m1 == -FLT_MAX) ? 0.0f : nc_mqa_ex2_ftz(m1 - new_m1);
        const float p0 = (s0 <= -1e30f || new_m0 == -FLT_MAX) ? 0.0f : nc_mqa_ex2_ftz(s0 - new_m0);
        const float p1 = (s1 <= -1e30f || new_m0 == -FLT_MAX) ? 0.0f : nc_mqa_ex2_ftz(s1 - new_m0);
        const float p2 = (s2 <= -1e30f || new_m1 == -FLT_MAX) ? 0.0f : nc_mqa_ex2_ftz(s2 - new_m1);
        const float p3 = (s3 <= -1e30f || new_m1 == -FLT_MAX) ? 0.0f : nc_mqa_ex2_ftz(s3 - new_m1);
        float lw0 = p0 + p1;
        lw0 += __shfl_xor_sync(0xffffffffu, lw0, 1);
        lw0 += __shfl_xor_sync(0xffffffffu, lw0, 2);
        float lw1 = p2 + p3;
        lw1 += __shfl_xor_sync(0xffffffffu, lw1, 1);
        lw1 += __shfl_xor_sync(0xffffffffu, lw1, 2);
        if (t_in_grp == 0) { sh_l[warp][row0] = lw0; sh_l[warp][row1] = lw1; }

        // Factor v_scale out of FP16 sh_P via running safe scale s_cur = max(ov * alpha, tile_vmax).
        float o_alpha0 = alpha0, o_alpha1 = alpha1, pv0 = p0, pv1 = p1, pv2 = p2, pv3 = p3;
        if constexpr (IS_FP8) {
            const float tile_vmax = nc_warp_max(sh_fp8.vscale[lane]);
            const float s_old0 = ov0 * alpha0, s_old1 = ov1 * alpha1;
            const float s_cur0 = fmaxf(s_old0, tile_vmax), s_cur1 = fmaxf(s_old1, tile_vmax);
            const float inv_s0 = (s_cur0 > 0.0f) ? (1.0f / s_cur0) : 0.0f;
            const float inv_s1 = (s_cur1 > 0.0f) ? (1.0f / s_cur1) : 0.0f;
            o_alpha0 = s_old0 * inv_s0;
            o_alpha1 = s_old1 * inv_s1;
            const float vs0 = sh_fp8.vscale[tc0], vs1 = sh_fp8.vscale[tc1];
            pv0 = p0 * (vs0 * inv_s0); pv1 = p1 * (vs1 * inv_s0);
            pv2 = p2 * (vs0 * inv_s1); pv3 = p3 * (vs1 * inv_s1);
            ov0 = s_cur0; ov1 = s_cur1;
        }
        *reinterpret_cast<__half2*>(&sh_P[row0][nc_mqa_swiz_p(row0, tc0)]) = __floats2half2_rn(pv0, pv1);
        *reinterpret_cast<__half2*>(&sh_P[row1][nc_mqa_swiz_p(row1, tc0)]) = __floats2half2_rn(pv2, pv3);

        if (!first0 || !first1) {
            #pragma unroll
            for (int32_t nt = 0; nt < D_TILES_N8; ++nt) {
                o_acc[nt][0] *= o_alpha0; o_acc[nt][1] *= o_alpha0;
                o_acc[nt][2] *= o_alpha1; o_acc[nt][3] *= o_alpha1;
            }
        }
        if constexpr (IS_FP8) nc_mqa_load_kv_tile<HEAD_DIM, true>(sh_KV[1], sh_idx, v_cache, kv_heads, kvh, tid);
        else nc_cp_async_wait_all();
        __syncthreads();

        l0 = l0 * alpha0 + (sh_l[0][row0] + sh_l[1][row0] + sh_l[2][row0] + sh_l[3][row0]);
        l1 = l1 * alpha1 + (sh_l[0][row1] + sh_l[1][row1] + sh_l[2][row1] + sh_l[3][row1]);
        m0 = new_m0; m1 = new_m1;

        #pragma unroll
        for (int32_t kt = 0; kt < 2; ++kt) {
            uint32_t pa0, pa1, pa2, pa3;
            nc_ldmatrix_x4(pa0, pa1, pa2, pa3, nc_smem_u32addr(&sh_P[qm_row][nc_mqa_swiz_p(qm_row, kt * 16 + a_col_off)]));
            const int32_t kr = kt * 16 + v_row_off;
            #pragma unroll
            for (int32_t nb = 0; nb < D_TILES_N16; ++nb) {
                uint32_t vb0, vb1, vb2, vb3;
                nc_ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
                    nc_smem_u32addr(&sh_KV[1][kr][nc_swiz128_col(kr, w_d_base + nb * 16 + v_col_off)]));
                nc_mma_m16n8k16_f32_f16(
                    o_acc[nb * 2 + 0][0], o_acc[nb * 2 + 0][1], o_acc[nb * 2 + 0][2], o_acc[nb * 2 + 0][3],
                    pa0, pa1, pa2, pa3, vb0, vb1,
                    o_acc[nb * 2 + 0][0], o_acc[nb * 2 + 0][1], o_acc[nb * 2 + 0][2], o_acc[nb * 2 + 0][3]);
                nc_mma_m16n8k16_f32_f16(
                    o_acc[nb * 2 + 1][0], o_acc[nb * 2 + 1][1], o_acc[nb * 2 + 1][2], o_acc[nb * 2 + 1][3],
                    pa0, pa1, pa2, pa3, vb2, vb3,
                    o_acc[nb * 2 + 1][0], o_acc[nb * 2 + 1][1], o_acc[nb * 2 + 1][2], o_acc[nb * 2 + 1][3]);
            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT_KV) {
        const float sc0 = IS_FP8 ? ov0 : 1.0f, sc1 = IS_FP8 ? ov1 : 1.0f;
        const int64_t ml0 = (static_cast<int64_t>(row) * q_heads + qh0) * num_splits + split_id;
        const int64_t ml1 = (static_cast<int64_t>(row) * q_heads + qh1) * num_splits + split_id;
        float* po0 = partial_out + ml0 * HEAD_DIM + w_d_base;
        float* po1 = partial_out + ml1 * HEAD_DIM + w_d_base;
        #pragma unroll
        for (int32_t nt = 0; nt < D_TILES_N8; ++nt) {
            const int32_t c0 = nt * 8 + (t_in_grp << 1);
            *reinterpret_cast<float2*>(po0 + c0) = make_float2(o_acc[nt][0] * sc0, o_acc[nt][1] * sc0);
            *reinterpret_cast<float2*>(po1 + c0) = make_float2(o_acc[nt][2] * sc1, o_acc[nt][3] * sc1);
        }
        if (warp == 0 && t_in_grp == 0) {
            partial_m[ml0] = (l0 > 0.0f) ? m0 : -INFINITY; partial_l[ml0] = l0;
            partial_m[ml1] = (l1 > 0.0f) ? m1 : -INFINITY; partial_l[ml1] = l1;
        }
    } else {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f, inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const float sc0 = IS_FP8 ? (ov0 * inv_l0) : inv_l0, sc1 = IS_FP8 ? (ov1 * inv_l1) : inv_l1;
        __half* out_r0 = out_f16 + (static_cast<int64_t>(row) * q_heads + qh0) * HEAD_DIM + w_d_base;
        __half* out_r1 = out_f16 + (static_cast<int64_t>(row) * q_heads + qh1) * HEAD_DIM + w_d_base;
        #pragma unroll
        for (int32_t nt = 0; nt < D_TILES_N8; ++nt) {
            const int32_t c0 = nt * 8 + (t_in_grp << 1);
            *reinterpret_cast<__half2*>(out_r0 + c0) = __floats2half2_rn(o_acc[nt][0] * sc0, o_acc[nt][1] * sc0);
            *reinterpret_cast<__half2*>(out_r1 + c0) = __floats2half2_rn(o_acc[nt][2] * sc1, o_acc[nt][3] * sc1);
        }
    }
}

template <int32_t HEAD_DIM, bool IS_FP8, bool SPLIT_KV>
__global__ __launch_bounds__(128, 2) void nc_dsa_attn_mqa_tc_kernel(
    const __half* __restrict__ q_f16, const void* __restrict__ k_cache, const float* __restrict__ k_scale,
    const void* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16, float* __restrict__ partial_out, float* __restrict__ partial_m,
    float* __restrict__ partial_l, int32_t kv_len, int32_t q_heads, int32_t kv_heads, int32_t topk,
    int32_t num_splits, float sm_scale, int32_t q_pos_offset) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    nc_dsa_attn_mqa_tc_impl<HEAD_DIM, IS_FP8, SPLIT_KV>(
        q_f16, k_cache, k_scale, v_cache, v_scale, idx_topk, out_f16, partial_out, partial_m, partial_l,
        kv_len, q_heads, kv_heads, topk, num_splits, sm_scale, q_pos_offset, row, q_pos_offset + row);
}

template <int32_t HEAD_DIM, bool SPLIT_KV>
__global__ __launch_bounds__(128, 2) void nc_dsa_attn_mqa_tc_dpos_fp8_kernel(
    const __half* __restrict__ q_f16, void* const* __restrict__ k_fp8_ptrs, float* const* __restrict__ k_scale_ptrs,
    void* const* __restrict__ v_fp8_ptrs, float* const* __restrict__ v_scale_ptrs, const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16, float* __restrict__ partial_out, float* __restrict__ partial_m,
    float* __restrict__ partial_l, const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_positions,
    int32_t q_heads, int32_t kv_heads, int32_t topk, int32_t num_splits, float sm_scale) {
    const int32_t b = static_cast<int32_t>(blockIdx.x), sid = d_slot_ids[b];
    if (sid < 0) return;
    const void *k_fp8 = k_fp8_ptrs[sid], *v_fp8 = v_fp8_ptrs[sid];
    const float *k_sc = k_scale_ptrs[sid], *v_sc = v_scale_ptrs[sid];
    if (!k_fp8 || !v_fp8 || !k_sc || !v_sc) return;
    const int32_t pos = d_positions[b], qh_base = static_cast<int32_t>(blockIdx.y) * 16;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (pos < 0 || static_cast<int64_t>(pos) + 1 > INT32_MAX) {
        if constexpr (SPLIT_KV) {
            const int32_t split_id = static_cast<int32_t>(blockIdx.z);
            if (tid == 0) for (int32_t r = 0; r < 16; ++r) {
                const int64_t ml = (static_cast<int64_t>(b) * q_heads + qh_base + r) * num_splits + split_id;
                partial_m[ml] = -INFINITY; partial_l[ml] = 0.0f;
            }
        } else {
            for (int32_t idx = tid; idx < 16 * (HEAD_DIM / 8); idx += 128) {
                const int32_t r = idx / (HEAD_DIM / 8), c8 = idx - r * (HEAD_DIM / 8);
                reinterpret_cast<uint4*>(out_f16 + (static_cast<int64_t>(b) * q_heads + qh_base + r) * HEAD_DIM)[c8] =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }
    nc_dsa_attn_mqa_tc_impl<HEAD_DIM, true, SPLIT_KV>(
        q_f16, k_fp8, k_sc, v_fp8, v_sc, idx_topk, out_f16, partial_out, partial_m, partial_l,
        pos + 1, q_heads, kv_heads, topk, num_splits, sm_scale, pos, b, pos);
}

template <int32_t HEAD_DIM>
__device__ __forceinline__ void nc_mqa_split_combine_impl(
    const float* __restrict__ partial_out, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, __half* __restrict__ out_f16, int32_t q_heads, int32_t num_splits) {
    constexpr int32_t ACTIVE_LANES = HEAD_DIM / 8;
    const int32_t qh = static_cast<int32_t>(blockIdx.x), row = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const bool lane_active = (lane < ACTIVE_LANES);
    const int64_t base_s = (static_cast<int64_t>(row) * q_heads + qh) * num_splits;
    const float4* po_f4 = reinterpret_cast<const float4*>(partial_out) + base_s * (HEAD_DIM / 4) + lane * 2;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float l_acc = 0.0f;
    if (num_splits <= 64) {
        // Two-pass warp-parallel combine: 2 parallel ex2.approx.ftz instead of 2*num_splits serial exp2f.
        const bool v0_in = (lane < num_splits);
        const bool v1_in = (lane + 32 < num_splits);
        const float l0 = v0_in ? __ldg(partial_l + base_s + lane) : 0.0f;
        const float m0 = (v0_in && l0 > 0.0f) ? __ldg(partial_m + base_s + lane) : -INFINITY;
        const float l1 = v1_in ? __ldg(partial_l + base_s + lane + 32) : 0.0f;
        const float m1 = (v1_in && l1 > 0.0f) ? __ldg(partial_m + base_s + lane + 32) : -INFINITY;
        const float m_ok0 = isfinite(m0) ? m0 : -INFINITY;
        const float m_ok1 = isfinite(m1) ? m1 : -INFINITY;
        const float m_global = nc_warp_max(fmaxf(m_ok0, m_ok1));
        const float w0 = (m_ok0 > -INFINITY && m_global > -INFINITY) ? nc_mqa_ex2_ftz(m_ok0 - m_global) : 0.0f;
        const float w1 = (m_ok1 > -INFINITY && m_global > -INFINITY) ? nc_mqa_ex2_ftz(m_ok1 - m_global) : 0.0f;
        l_acc = nc_warp_sum(fmaf(l0, w0, l1 * w1));
        const int32_t hi0 = (num_splits < 32) ? num_splits : 32;
        #pragma unroll 4
        for (int32_t s = 0; s < hi0; ++s) {
            const float ws = __shfl_sync(0xffffffffu, w0, s);
            if (ws != 0.0f && lane_active) {
                const float4* p_s = po_f4 + static_cast<int64_t>(s) * (HEAD_DIM / 4);
                const float4 a = __ldg(p_s + 0), b = __ldg(p_s + 1);
                o0[0] = fmaf(a.x, ws, o0[0]); o0[1] = fmaf(a.y, ws, o0[1]);
                o0[2] = fmaf(a.z, ws, o0[2]); o0[3] = fmaf(a.w, ws, o0[3]);
                o1[0] = fmaf(b.x, ws, o1[0]); o1[1] = fmaf(b.y, ws, o1[1]);
                o1[2] = fmaf(b.z, ws, o1[2]); o1[3] = fmaf(b.w, ws, o1[3]);
            }
        }
        #pragma unroll 4
        for (int32_t s = 32; s < num_splits; ++s) {
            const float ws = __shfl_sync(0xffffffffu, w1, s - 32);
            if (ws != 0.0f && lane_active) {
                const float4* p_s = po_f4 + static_cast<int64_t>(s) * (HEAD_DIM / 4);
                const float4 a = __ldg(p_s + 0), b = __ldg(p_s + 1);
                o0[0] = fmaf(a.x, ws, o0[0]); o0[1] = fmaf(a.y, ws, o0[1]);
                o0[2] = fmaf(a.z, ws, o0[2]); o0[3] = fmaf(a.w, ws, o0[3]);
                o1[0] = fmaf(b.x, ws, o1[0]); o1[1] = fmaf(b.y, ws, o1[1]);
                o1[2] = fmaf(b.z, ws, o1[2]); o1[3] = fmaf(b.w, ws, o1[3]);
            }
        }
    } else if (lane_active) {
        float m_acc = -INFINITY;
        for (int32_t s = 0; s < num_splits; ++s) {
            const float l_s = __ldg(partial_l + base_s + s), m_s = __ldg(partial_m + base_s + s);
            if (l_s <= 0.0f || !isfinite(m_s)) continue;
            const float4* p_s = po_f4 + static_cast<int64_t>(s) * (HEAD_DIM / 4);
            const float4 a = __ldg(p_s + 0), b = __ldg(p_s + 1);
            const float new_m = fmaxf(m_acc, m_s);
            const float sc_old = (m_acc == -INFINITY) ? 0.0f : nc_mqa_ex2_ftz(m_acc - new_m);
            const float sc_new = nc_mqa_ex2_ftz(m_s - new_m);
            l_acc = fmaf(l_acc, sc_old, l_s * sc_new);
            o0[0] = fmaf(a.x, sc_new, o0[0] * sc_old); o0[1] = fmaf(a.y, sc_new, o0[1] * sc_old);
            o0[2] = fmaf(a.z, sc_new, o0[2] * sc_old); o0[3] = fmaf(a.w, sc_new, o0[3] * sc_old);
            o1[0] = fmaf(b.x, sc_new, o1[0] * sc_old); o1[1] = fmaf(b.y, sc_new, o1[1] * sc_old);
            o1[2] = fmaf(b.z, sc_new, o1[2] * sc_old); o1[3] = fmaf(b.w, sc_new, o1[3] * sc_old);
            m_acc = new_m;
        }
    }
    if (lane_active) {
        const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
        uint4 ov;
        __half2* oh2 = reinterpret_cast<__half2*>(&ov);
        oh2[0] = __floats2half2_rn(o0[0] * inv_l, o0[1] * inv_l);
        oh2[1] = __floats2half2_rn(o0[2] * inv_l, o0[3] * inv_l);
        oh2[2] = __floats2half2_rn(o1[0] * inv_l, o1[1] * inv_l);
        oh2[3] = __floats2half2_rn(o1[2] * inv_l, o1[3] * inv_l);
        reinterpret_cast<uint4*>(out_f16 + (static_cast<int64_t>(row) * q_heads + qh) * HEAD_DIM)[lane] = ov;
    }
}

template <int32_t HEAD_DIM>
__global__ void nc_mqa_split_combine_kernel(
    const float* __restrict__ po, const float* __restrict__ pm, const float* __restrict__ pl,
    __half* __restrict__ out_f16, int32_t q_heads, int32_t num_splits) {
    nc_mqa_split_combine_impl<HEAD_DIM>(po, pm, pl, out_f16, q_heads, num_splits);
}

template <int32_t HEAD_DIM>
__global__ void nc_mqa_split_combine_dpos_kernel(
    const float* __restrict__ po, const float* __restrict__ pm, const float* __restrict__ pl,
    void* const* __restrict__ k_fp8_ptrs, void* const* __restrict__ v_fp8_ptrs,
    const int32_t* __restrict__ idx_topk, __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_positions,
    int32_t q_heads, int32_t topk, int32_t num_splits) {
    const int32_t b = static_cast<int32_t>(blockIdx.y), sid = d_slot_ids[b];
    if (sid < 0 || !k_fp8_ptrs[sid] || !v_fp8_ptrs[sid]) return;
    const int32_t pos = d_positions[b], qh = static_cast<int32_t>(blockIdx.x), lane = static_cast<int32_t>(threadIdx.x);
    if (pos < 0 || (static_cast<int64_t>(pos) + 1 > topk && !idx_topk)) {
        if (lane < HEAD_DIM / 8)
            reinterpret_cast<uint4*>(out_f16 + (static_cast<int64_t>(b) * q_heads + qh) * HEAD_DIM)[lane] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    nc_mqa_split_combine_impl<HEAD_DIM>(po, pm, pl, out_f16, q_heads, num_splits);
}

// Exact shared-prefix + private-suffix LSE combine helper (internal, zero ABI export).
// Combines normalized prefix attention (o_prefix, lse_prefix) with private suffix (o_suffix, lse_suffix)
// using exact base-2 log-sum-exp weighting: O = (2^(lse_p - m) * O_p + 2^(lse_s - m) * O_s) / sum.
__global__ void nc_mqa_prefix_lse_combine_kernel(
    const __half* __restrict__ o_prefix, const float* __restrict__ lse_prefix,
    const __half* __restrict__ o_suffix, const float* __restrict__ lse_suffix,
    __half* __restrict__ o_out, float* __restrict__ lse_out, int32_t head_dim) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    float lse_comb = -INFINITY, wp = 0.0f, ws = 0.0f;
    es_nc_dsa_fp8::nc_prefix_lse_weights_norm_log2(lse_prefix[row], lse_suffix[row], lse_comb, wp, ws);
    const int64_t base = row * head_dim;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += static_cast<int32_t>(blockDim.x)) {
        const float op = o_prefix ? __half2float(o_prefix[base + d]) : 0.0f;
        const float os = o_suffix ? __half2float(o_suffix[base + d]) : 0.0f;
        o_out[base + d] = __float2half_rn(fmaf(wp, op, ws * os));
    }
    if (lse_out && threadIdx.x == 0) lse_out[row] = lse_comb;
}

// Generic scalar FP8 fallback for misaligned pointers or non-{128,256} / non-MQA16 shapes.
__device__ __forceinline__ void nc_dsa_sparse_attn_fp8_scalar_impl(
    const __half* __restrict__ q_f16, const uint8_t* __restrict__ k_fp8, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_fp8, const float* __restrict__ v_scale, const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16, int32_t kv_len, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t topk, float sm_scale, int32_t causal_limit) {
    const int32_t qh = static_cast<int32_t>(blockIdx.x), row = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    __shared__ float smem_red[8];
    const int32_t kvh = qh / (q_heads / kv_heads);
    const __half* q_vec = q_f16 + (static_cast<int64_t>(row) * q_heads + qh) * head_dim;
    __half* out_vec = out_f16 + (static_cast<int64_t>(row) * q_heads + qh) * head_dim;
    if (kv_len > topk && !idx_topk) { if (tid < head_dim) out_vec[tid] = __float2half_rn(0.0f); return; }
    const float q_reg = (tid < head_dim) ? __half2float(q_vec[tid]) : 0.0f;
    float acc_v = 0.0f, m_val = -FLT_MAX, l_val = 0.0f;
    const int64_t lim64 = (causal_limit < 0) ? 0 : (static_cast<int64_t>(causal_limit) + 1);
    const int32_t end_t = (lim64 < static_cast<int64_t>(kv_len)) ? static_cast<int32_t>(lim64) : kv_len;
    const int32_t tok_n = (kv_len <= topk) ? end_t : topk;
    const int32_t* row_idx = (kv_len <= topk) ? nullptr : (idx_topk + static_cast<int64_t>(row) * topk);
    for (int32_t j = 0; j < tok_n; ++j) {
        const int32_t t = row_idx ? row_idx[j] : j;
        if (t < 0 || t >= kv_len || t > causal_limit) continue;
        const int64_t sc_off = static_cast<int64_t>(t) * kv_heads + kvh, kv_base = sc_off * head_dim;
        const float k_sc = nc_load_scale_safe(k_scale, sc_off), v_sc = nc_load_scale_safe(v_scale, sc_off);
        float qk_part = nc_warp_sum((tid < head_dim) ? (q_reg * nc_e4m3fn_to_f32_sw(k_fp8[kv_base + tid])) : 0.0f);
        if (lane == 0) smem_red[warp] = qk_part;
        __syncthreads();
        if (warp == 0) { float s = nc_warp_sum((lane < 8) ? smem_red[lane] : 0.0f); if (lane == 0) smem_red[0] = s; }
        __syncthreads();
        const float score = smem_red[0] * k_sc * sm_scale, new_m = fmaxf(m_val, score);
        const float exp_old = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m), exp_new = expf(score - new_m);
        l_val = l_val * exp_old + exp_new;
        if (tid < head_dim) acc_v = acc_v * exp_old + exp_new * (nc_e4m3fn_to_f32_sw(v_fp8[kv_base + tid]) * v_sc);
        m_val = new_m;
        __syncthreads();
    }
    if (tid < head_dim) out_vec[tid] = __float2half_rn((l_val > 0.0f) ? (acc_v / l_val) : 0.0f);
}

__global__ void nc_dsa_sparse_attn_fp8_scalar_kernel(
    const __half* __restrict__ q_f16, const uint8_t* __restrict__ k_fp8, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_fp8, const float* __restrict__ v_scale, const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16, int32_t kv_len, int32_t q_heads, int32_t kv_heads, int32_t head_dim,
    int32_t topk, float sm_scale, int32_t q_pos_offset) {
    nc_dsa_sparse_attn_fp8_scalar_impl(q_f16, k_fp8, k_scale, v_fp8, v_scale, idx_topk, out_f16,
                                       kv_len, q_heads, kv_heads, head_dim, topk, sm_scale,
                                       q_pos_offset + static_cast<int32_t>(blockIdx.y));
}

__global__ void nc_dsa_sparse_attn_dpos_fp8_scalar_kernel(
    const __half* __restrict__ q_f16, void* const* __restrict__ k_fp8_ptrs, float* const* __restrict__ k_scale_ptrs,
    void* const* __restrict__ v_fp8_ptrs, float* const* __restrict__ v_scale_ptrs, const int32_t* __restrict__ idx_topk,
    __half* __restrict__ out_f16, const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_positions,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim, int32_t topk, float sm_scale) {
    const int32_t b = static_cast<int32_t>(blockIdx.y), sid = d_slot_ids[b];
    if (sid < 0) return;
    const uint8_t* k_fp8 = reinterpret_cast<const uint8_t*>(k_fp8_ptrs[sid]);
    const uint8_t* v_fp8 = reinterpret_cast<const uint8_t*>(v_fp8_ptrs[sid]);
    const float *k_sc = k_scale_ptrs[sid], *v_sc = v_scale_ptrs[sid];
    if (!k_fp8 || !v_fp8 || !k_sc || !v_sc) return;
    const int32_t pos = d_positions[b];
    if (pos < 0) {
        const int32_t qh = static_cast<int32_t>(blockIdx.x);
        __half* ov = out_f16 + (static_cast<int64_t>(b) * q_heads + qh) * head_dim;
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_dim; d += 256) ov[d] = __float2half_rn(0.0f);
        return;
    }
    if (static_cast<int64_t>(pos) + 1 > INT32_MAX) return;
    nc_dsa_sparse_attn_fp8_scalar_impl(q_f16, k_fp8, k_sc, v_fp8, v_sc, idx_topk, out_f16,
                                       pos + 1, q_heads, kv_heads, head_dim, topk, sm_scale, pos);
}

template <int32_t HEAD_DIM, bool IS_FP8>
es_status_t nc_mqa_launch_host(
    const void* q_f16, const void* k_cache, const float* k_scale, const void* v_cache, const float* v_scale,
    const int32_t* idx_topk, void* out_f16, int32_t rows, int32_t kv_len, int32_t q_heads,
    int32_t kv_heads, int32_t topk, float sm_scale, int32_t q_pos_offset, cudaStream_t cu_stream) {
    const int32_t n_groups = kv_heads * ((q_heads / kv_heads) / 16);
    const int32_t num_splits = nc_mqa_compute_num_splits(rows, n_groups, (kv_len < topk) ? kv_len : topk);
    const dim3 block(128, 1, 1);
    if (num_splits > 1) {
        NcDsaMqaSplitBuffers scratch{};
        if (nc_mqa_ensure_split_scratch(rows, q_heads, num_splits, HEAD_DIM, false, cu_stream, &scratch)) {
            nc_dsa_attn_mqa_tc_kernel<HEAD_DIM, IS_FP8, true><<<dim3(rows, n_groups, num_splits), block, 0, cu_stream>>>(
                reinterpret_cast<const __half*>(q_f16), k_cache, k_scale, v_cache, v_scale, idx_topk,
                reinterpret_cast<__half*>(out_f16), scratch.partial_out, scratch.partial_m, scratch.partial_l,
                kv_len, q_heads, kv_heads, topk, num_splits, sm_scale, q_pos_offset);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_mqa_split_combine_kernel<HEAD_DIM><<<dim3(q_heads, rows, 1), dim3(32, 1, 1), 0, cu_stream>>>(
                scratch.partial_out, scratch.partial_m, scratch.partial_l,
                reinterpret_cast<__half*>(out_f16), q_heads, num_splits);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }
    nc_dsa_attn_mqa_tc_kernel<HEAD_DIM, IS_FP8, false><<<dim3(rows, n_groups, 1), block, 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_f16), k_cache, k_scale, v_cache, v_scale, idx_topk,
        reinterpret_cast<__half*>(out_f16), nullptr, nullptr, nullptr,
        kv_len, q_heads, kv_heads, topk, 1, sm_scale, q_pos_offset);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

template <int32_t HEAD_DIM>
es_status_t nc_mqa_launch_dpos_fp8(
    const void* q_f16, void* const* k_fp8_ptrs, float* const* k_scale_ptrs,
    void* const* v_fp8_ptrs, float* const* v_scale_ptrs, const int32_t* idx_topk, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions, int32_t batch_size, int32_t q_heads,
    int32_t kv_heads, int32_t topk, float sm_scale, cudaStream_t cu_stream) {
    const int32_t n_groups = kv_heads * ((q_heads / kv_heads) / 16);
    const int32_t num_splits = nc_mqa_compute_num_splits(batch_size, n_groups, topk);
    const dim3 block(128, 1, 1);
    if (num_splits > 1) {
        NcDsaMqaSplitBuffers scratch{};
        if (nc_mqa_ensure_split_scratch(batch_size, q_heads, num_splits, HEAD_DIM, true, cu_stream, &scratch)) {
            nc_dsa_attn_mqa_tc_dpos_fp8_kernel<HEAD_DIM, true><<<dim3(batch_size, n_groups, num_splits), block, 0, cu_stream>>>(
                reinterpret_cast<const __half*>(q_f16), k_fp8_ptrs, k_scale_ptrs, v_fp8_ptrs, v_scale_ptrs,
                idx_topk, reinterpret_cast<__half*>(out_f16), scratch.partial_out, scratch.partial_m,
                scratch.partial_l, d_slot_ids, d_positions, q_heads, kv_heads, topk, num_splits, sm_scale);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_mqa_split_combine_dpos_kernel<HEAD_DIM><<<dim3(q_heads, batch_size, 1), dim3(32, 1, 1), 0, cu_stream>>>(
                scratch.partial_out, scratch.partial_m, scratch.partial_l, k_fp8_ptrs, v_fp8_ptrs,
                idx_topk, reinterpret_cast<__half*>(out_f16), d_slot_ids, d_positions, q_heads, topk, num_splits);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }
    nc_dsa_attn_mqa_tc_dpos_fp8_kernel<HEAD_DIM, false><<<dim3(batch_size, n_groups, 1), block, 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_f16), k_fp8_ptrs, k_scale_ptrs, v_fp8_ptrs, v_scale_ptrs,
        idx_topk, reinterpret_cast<__half*>(out_f16), nullptr, nullptr, nullptr,
        d_slot_ids, d_positions, q_heads, kv_heads, topk, 1, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

namespace es_nc_gdp_dsa {

bool nc_dsa_try_launch_mqa_f16(
    const void* q_f16, const void* k_cache_f16, const void* v_cache_f16,
    const int32_t* idx_topk, void* out_f16, int32_t rows, int32_t kv_len,
    int32_t q_heads, int32_t kv_heads, int32_t head_dim, int32_t topk,
    float sm_scale, int32_t q_pos_offset, cudaStream_t cu_stream, es_status_t* out_status) {
    if (!out_status || (head_dim != 128 && head_dim != 256)) return false;
    if ((q_heads % kv_heads) != 0 || ((q_heads / kv_heads) % 16) != 0) return false;
    if (!nc_is_aligned16(q_f16) || !nc_is_aligned16(k_cache_f16) ||
        !nc_is_aligned16(v_cache_f16) || !nc_is_aligned16(out_f16)) return false;
    *out_status = (head_dim == 256)
        ? nc_mqa_launch_host<256, false>(q_f16, k_cache_f16, nullptr, v_cache_f16, nullptr, idx_topk,
                                         out_f16, rows, kv_len, q_heads, kv_heads, topk, sm_scale, q_pos_offset, cu_stream)
        : nc_mqa_launch_host<128, false>(q_f16, k_cache_f16, nullptr, v_cache_f16, nullptr, idx_topk,
                                         out_f16, rows, kv_len, q_heads, kv_heads, topk, sm_scale, q_pos_offset, cu_stream);
    return true;
}

es_status_t nc_dsa_prefix_lse_combine_f16(
    const void* o_prefix_f16, const float* lse_prefix,
    const void* o_suffix_f16, const float* lse_suffix,
    void* o_out_f16, float* lse_out,
    int32_t num_rows_heads, int32_t head_dim, cudaStream_t cu_stream) {
    if (!lse_prefix || !lse_suffix || !o_out_f16 || num_rows_heads <= 0 || head_dim <= 0) return ES_ERR_INVALID_ARG;
    const dim3 grid(static_cast<uint32_t>(num_rows_heads), 1, 1);
    const dim3 block(static_cast<uint32_t>((head_dim < 256) ? ((head_dim + 31) & ~31) : 256), 1, 1);
    nc_mqa_prefix_lse_combine_kernel<<<grid, block, 0, cu_stream>>>(
        reinterpret_cast<const __half*>(o_prefix_f16), lse_prefix,
        reinterpret_cast<const __half*>(o_suffix_f16), lse_suffix,
        reinterpret_cast<__half*>(o_out_f16), lse_out, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace es_nc_gdp_dsa

extern "C" es_status_t es_nc_dsa_attn_mqa_prewarm_scratch(
    int32_t max_batch_size, int32_t max_q_heads, int32_t max_head_dim, es_stream_t stream) {
    if (max_batch_size <= 0 || max_batch_size > 64 || max_q_heads <= 0 || max_q_heads > 128 ||
        (max_head_dim != 128 && max_head_dim != 256)) return ES_ERR_INVALID_ARG;
    NcDsaMqaSplitBuffers scratch{};
    return nc_mqa_ensure_split_scratch(max_batch_size, max_q_heads, NC_MQA_MAX_SPLITS, max_head_dim,
                                       true, reinterpret_cast<cudaStream_t>(stream), &scratch) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_nc_dsa_sparse_attn_fp8(
    const void* q_f16, const void* k_fp8, const float* k_scale, const void* v_fp8, const float* v_scale,
    const int32_t* idx_topk, void* out_f16, int32_t rows, int32_t kv_len, int32_t q_heads,
    int32_t kv_heads, int32_t head_dim, int32_t topk, float sm_scale, int32_t q_pos_offset, es_stream_t stream) {
    if (!q_f16 || !k_fp8 || !k_scale || !v_fp8 || !v_scale || !out_f16) return ES_ERR_INVALID_ARG;
    if (rows <= 0 || kv_len <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256 || topk <= 0) return ES_ERR_INVALID_ARG;
    if (kv_len > topk && !idx_topk) return ES_ERR_INVALID_ARG;

    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const bool mqa16_ok = ((q_heads / kv_heads) % 16) == 0 && (head_dim == 128 || head_dim == 256) &&
                          nc_is_aligned16(q_f16) && nc_is_aligned16(k_fp8) &&
                          nc_is_aligned16(v_fp8) && nc_is_aligned16(out_f16);
    if (mqa16_ok) {
        return (head_dim == 256)
            ? nc_mqa_launch_host<256, true>(q_f16, k_fp8, k_scale, v_fp8, v_scale, idx_topk, out_f16,
                                            rows, kv_len, q_heads, kv_heads, topk, sm_scale, q_pos_offset, cu_stream)
            : nc_mqa_launch_host<128, true>(q_f16, k_fp8, k_scale, v_fp8, v_scale, idx_topk, out_f16,
                                            rows, kv_len, q_heads, kv_heads, topk, sm_scale, q_pos_offset, cu_stream);
    }
    nc_dsa_sparse_attn_fp8_scalar_kernel<<<dim3(q_heads, rows, 1), dim3(256, 1, 1), 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_f16), reinterpret_cast<const uint8_t*>(k_fp8), k_scale,
        reinterpret_cast<const uint8_t*>(v_fp8), v_scale, idx_topk, reinterpret_cast<__half*>(out_f16),
        kv_len, q_heads, kv_heads, head_dim, topk, sm_scale, q_pos_offset);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_nc_dsa_sparse_attn_batched_dpos_fp8(
    const void* q_f16, void* const* k_fp8_ptrs, float* const* k_scale_ptrs,
    void* const* v_fp8_ptrs, float* const* v_scale_ptrs, const int32_t* idx_topk, void* out_f16,
    const int32_t* d_slot_ids, const int32_t* d_positions, int32_t batch_size, int32_t q_heads,
    int32_t kv_heads, int32_t head_dim, int32_t topk, float sm_scale, es_stream_t stream) {
    if (!q_f16 || !k_fp8_ptrs || !k_scale_ptrs || !v_fp8_ptrs || !v_scale_ptrs ||
        !out_f16 || !d_slot_ids || !d_positions) return ES_ERR_INVALID_ARG;
    if (batch_size <= 0 || q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256 || topk <= 0) return ES_ERR_INVALID_ARG;

    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const bool mqa16_ok = ((q_heads / kv_heads) % 16) == 0 && (head_dim == 128 || head_dim == 256) &&
                          nc_is_aligned16(q_f16) && nc_is_aligned16(out_f16);
    if (mqa16_ok) {
        return (head_dim == 256)
            ? nc_mqa_launch_dpos_fp8<256>(q_f16, k_fp8_ptrs, k_scale_ptrs, v_fp8_ptrs, v_scale_ptrs, idx_topk,
                                          out_f16, d_slot_ids, d_positions, batch_size, q_heads, kv_heads, topk, sm_scale, cu_stream)
            : nc_mqa_launch_dpos_fp8<128>(q_f16, k_fp8_ptrs, k_scale_ptrs, v_fp8_ptrs, v_scale_ptrs, idx_topk,
                                          out_f16, d_slot_ids, d_positions, batch_size, q_heads, kv_heads, topk, sm_scale, cu_stream);
    }
    nc_dsa_sparse_attn_dpos_fp8_scalar_kernel<<<dim3(q_heads, batch_size, 1), dim3(256, 1, 1), 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_f16), k_fp8_ptrs, k_scale_ptrs, v_fp8_ptrs, v_scale_ptrs,
        idx_topk, reinterpret_cast<__half*>(out_f16), d_slot_ids, d_positions,
        q_heads, kv_heads, head_dim, topk, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
