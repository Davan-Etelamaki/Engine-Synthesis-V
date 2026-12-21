// NemoChonk DSA FP8 (e4m3fn + planar f32 scale) KV quant-append and TC indexer top-k kernels.
// Supports h_idx up to 16, rows_hi-only radix scratch allocation, causal prefix bypass,
// and mma.sync.m16n8k16 tiled scoring for prefill (rows_hi >= 16, d_idx == 128).
#include "es_kernels/nemochonk.h"
#include "nc_dsa_fp8_common.cuh"
#include "nc_gdp_dsa_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <mutex>
#include <stdint.h>
namespace {
using es_nc_dsa_fp8::kDsaBlkShift; using es_nc_dsa_fp8::kDsaBlkSize; using es_nc_dsa_fp8::kDsaBlkUnprunable;
using es_nc_dsa_fp8::kDsaBlkValid; using es_nc_dsa_fp8::kDsaMaxDim; using es_nc_dsa_fp8::kDsaPruneMinKvLen;
using es_nc_dsa_fp8::nc_compute_row_scale; using es_nc_dsa_fp8::nc_dsa_block_weighted_ub; using es_nc_dsa_fp8::nc_dsa_finalize_head_bound;
using es_nc_dsa_fp8::nc_dot8_f16_u4; using es_nc_dsa_fp8::nc_e4m3fn_to_f32_sw; using es_nc_dsa_fp8::nc_e4m3x16_to_f16x16_u4;
using es_nc_dsa_fp8::nc_f16x8_absmax; using es_nc_dsa_fp8::nc_f16x8_to_e4m3x8_scaled; using es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw;
using es_nc_dsa_fp8::nc_f32_to_f16_rd; using es_nc_dsa_fp8::nc_f32_to_f16_ru; using es_nc_dsa_fp8::nc_is_aligned16;
using es_nc_dsa_fp8::nc_load_scale_safe; using es_nc_dsa_fp8::nc_warp_max; using es_nc_dsa_fp8::NcDsaBlockDigest;
using es_nc_dsa_fp8::NcDsaHeadDotBound; using es_nc_gdp_dsa::nc_align256; using es_nc_gdp_dsa::nc_cp_async16;
using es_nc_gdp_dsa::nc_cp_async_commit; using es_nc_gdp_dsa::nc_cp_async_wait_all; using es_nc_gdp_dsa::nc_ldmatrix_x2;
using es_nc_gdp_dsa::nc_ldmatrix_x4; using es_nc_gdp_dsa::nc_mma_m16n8k16_f32_f16; using es_nc_gdp_dsa::nc_smem_u32addr;
using es_nc_gdp_dsa::nc_swiz128_col;

constexpr int32_t NC_FP8_TOPK_DPOS_MAX_SCORES = 524288, NC_FP8_RADIX_MAX_CTAS = 256, NC_FP8_MAX_H_IDX = 16;
// 12+10+10 radix split (shifts 20, 10, 0) cuts pass-1/2 collisions with warp-aggregated __match_any_sync histograms.
constexpr int32_t NC_FP8_RADIX_BINS0 = 4096, NC_FP8_RADIX_BINS1 = 1024, NC_FP8_RADIX_BINS2 = 1024;

struct alignas(256) NcFp8RadixState {
    uint32_t hist0[NC_FP8_RADIX_BINS0], hist1[NC_FP8_RADIX_BINS1], hist2[NC_FP8_RADIX_BINS2];
    uint32_t prefix, prefix_mask;
    int32_t need_k, eq_total, gt_count, eq_needed, out_pos, eq_rem;
    int32_t cta_eq_cnt[NC_FP8_RADIX_MAX_CTAS], cta_eq_off[NC_FP8_RADIX_MAX_CTAS];
};

struct NcFp8TopkBuffers { float* scores = nullptr; NcFp8RadixState* states = nullptr; float* cand_scores = nullptr; int32_t* cand_idx = nullptr; };

struct NcFp8TopkScratch {
    std::mutex mu; void* ptr = nullptr; size_t cap = 0; bool pinned_by_graph = false;
    struct RetiredNode { void* ptr; RetiredNode* next; }; RetiredNode* retired = nullptr;
};
NcFp8TopkScratch& nc_fp8_topk_scratch(int dev_id, bool is_dpos) { static NcFp8TopkScratch s_devs[2][16]; return s_devs[is_dpos ? 1 : 0][dev_id]; }

bool nc_fp8_grow_scratch(NcFp8TopkScratch& s, size_t need, cudaStream_t cu_stream, void** out_ptr) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.cap < need || !s.ptr) {
        if (capturing) return false;
        void* p = nullptr;
        if (cudaMalloc(&p, need) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (s.ptr) {
            if (cudaDeviceSynchronize() != cudaSuccess) { (void)cudaGetLastError(); (void)cudaFree(p); return false; }
            if (s.pinned_by_graph) s.retired = new NcFp8TopkScratch::RetiredNode{s.ptr, s.retired};
            else if (cudaFree(s.ptr) != cudaSuccess) (void)cudaGetLastError();
            s.pinned_by_graph = false;
        }
        s.ptr = p; s.cap = need;
    }
    if (capturing) s.pinned_by_graph = true;
    *out_ptr = s.ptr;
    return true;
}

bool nc_fp8_ensure_topk_scratch(int32_t num_rows, int32_t score_stride, bool is_dpos,
                                cudaStream_t cu_stream, NcFp8TopkBuffers* out) {
    if (!out || num_rows <= 0 || score_stride <= 0) return false;
    const int32_t alloc_rows = (is_dpos && num_rows < 8) ? 8 : num_rows;
    const size_t r_sz = static_cast<size_t>(alloc_rows), s_sz = static_cast<size_t>(score_stride);
    if (r_sz > ((SIZE_MAX - 255u) / sizeof(float)) / s_sz || r_sz > (SIZE_MAX - 255u) / sizeof(NcFp8RadixState) ||
        r_sz > (SIZE_MAX - 255u) / (2048u * sizeof(float))) return false;
    const size_t sc_b = nc_align256(r_sz * s_sz * sizeof(float)), st_b = nc_align256(r_sz * sizeof(NcFp8RadixState));
    const size_t cs_b = nc_align256(r_sz * 2048u * sizeof(float)), ci_b = nc_align256(r_sz * 2048u * sizeof(int32_t));
    if (sc_b > SIZE_MAX - st_b || sc_b + st_b > SIZE_MAX - cs_b || sc_b + st_b + cs_b > SIZE_MAX - ci_b) return false;
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) { (void)cudaGetLastError(); return false; }
    void* raw = nullptr;
    if (!nc_fp8_grow_scratch(nc_fp8_topk_scratch(dev_id, is_dpos), sc_b + st_b + cs_b + ci_b, cu_stream, &raw)) return false;
    uint8_t* base = static_cast<uint8_t*>(raw);
    out->scores = reinterpret_cast<float*>(base); base += sc_b;
    out->states = reinterpret_cast<NcFp8RadixState*>(base); base += st_b;
    out->cand_scores = reinterpret_cast<float*>(base); base += cs_b;
    out->cand_idx = reinterpret_cast<int32_t*>(base);
    return true;
}

__device__ __forceinline__ void nc_quant_row_f16_to_fp8_warp(
    const __half* __restrict__ src, uint8_t* __restrict__ dst, float* __restrict__ dst_scale, int32_t dim, int32_t lane) {
    const bool vec8_ok = ((dim & 7) == 0) && nc_is_aligned16(src) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
    float amax = 0.0f;
    if (vec8_ok) {
        const int32_t n_u4 = dim >> 3;
        const uint4* su4 = reinterpret_cast<const uint4*>(src);
        for (int32_t i = lane; i < n_u4; i += 32) amax = fmaxf(amax, nc_f16x8_absmax(__ldg(su4 + i)));
        const float scale = nc_compute_row_scale(nc_warp_max(amax)), inv_s = 1.0f / scale;
        if (lane == 0) *dst_scale = scale;
        uint2* du2 = reinterpret_cast<uint2*>(dst);
        for (int32_t i = lane; i < n_u4; i += 32) du2[i] = nc_f16x8_to_e4m3x8_scaled(__ldg(su4 + i), inv_s);
        return;
    }
    for (int32_t i = lane; i < dim; i += 32) { const float v = __half2float(src[i]); if (isfinite(v)) amax = fmaxf(amax, fabsf(v)); }
    const float scale = nc_compute_row_scale(nc_warp_max(amax)), inv_s = 1.0f / scale;
    if (lane == 0) *dst_scale = scale;
    for (int32_t i = lane; i < dim; i += 32) { const float v = __half2float(src[i]); dst[i] = nc_f32_to_e4m3fn_sw((v == v) ? (v * inv_s) : 0.0f); }
}

__device__ __forceinline__ bool nc_idx_k_ok(const __half* ik, void* const* ikp, float* const* iks, int32_t sid) {
    return ik && ikp && iks && ikp[sid] && iks[sid];
}

__global__ void nc_dsa_kv_quant_append_fp8_kernel(
    const __half* __restrict__ k_f16, const __half* __restrict__ v_f16, const __half* __restrict__ idx_k_f16,
    uint8_t* __restrict__ k_fp8, float* __restrict__ k_scale, uint8_t* __restrict__ v_fp8, float* __restrict__ v_scale,
    uint8_t* __restrict__ idx_k_fp8, float* __restrict__ idx_k_scale,
    int32_t dst_pos, int32_t kv_heads, int32_t head_dim, int32_t idx_dim, int32_t has_idx) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t unit = static_cast<int32_t>(blockIdx.y) * 4 + (static_cast<int32_t>(threadIdx.x) >> 5), lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (unit >= 2 * kv_heads + has_idx) return;
    const int64_t pos = static_cast<int64_t>(dst_pos) + r;
    if (unit < kv_heads) {
        const int64_t src_off = (static_cast<int64_t>(r) * kv_heads + unit) * head_dim, dst_sc = pos * kv_heads + unit;
        nc_quant_row_f16_to_fp8_warp(k_f16 + src_off, k_fp8 + dst_sc * head_dim, k_scale + dst_sc, head_dim, lane);
    } else if (unit < 2 * kv_heads) {
        const int64_t src_off = (static_cast<int64_t>(r) * kv_heads + (unit - kv_heads)) * head_dim, dst_sc = pos * kv_heads + (unit - kv_heads);
        nc_quant_row_f16_to_fp8_warp(v_f16 + src_off, v_fp8 + dst_sc * head_dim, v_scale + dst_sc, head_dim, lane);
    } else nc_quant_row_f16_to_fp8_warp(idx_k_f16 + static_cast<int64_t>(r) * idx_dim, idx_k_fp8 + pos * idx_dim, idx_k_scale + pos, idx_dim, lane);
}

__global__ void nc_dsa_kv_append_batched_dpos_fp8_kernel(
    const __half* __restrict__ k_f16, const __half* __restrict__ v_f16, const __half* __restrict__ idx_k_f16,
    void* const* __restrict__ k_fp8_ptrs, float* const* __restrict__ k_scale_ptrs,
    void* const* __restrict__ v_fp8_ptrs, float* const* __restrict__ v_scale_ptrs,
    void* const* __restrict__ idx_k_fp8_ptrs, float* const* __restrict__ idx_k_scale_ptrs,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_positions,
    int32_t kv_heads, int32_t head_dim, int32_t idx_dim, int32_t kv_cap, int32_t has_idx) {
    const int32_t b = static_cast<int32_t>(blockIdx.x), sid = d_slot_ids[b], pos = d_positions[b];
    if (sid < 0 || pos < 0 || pos >= kv_cap) return;
    const int32_t unit = static_cast<int32_t>(blockIdx.y) * 4 + (static_cast<int32_t>(threadIdx.x) >> 5), lane = static_cast<int32_t>(threadIdx.x) & 31;
    if (unit >= 2 * kv_heads + has_idx) return;
    if (unit < kv_heads) {
        uint8_t* kc = reinterpret_cast<uint8_t*>(k_fp8_ptrs[sid]); float* ks = k_scale_ptrs[sid]; if (!kc || !ks) return;
        const int64_t src_off = (static_cast<int64_t>(b) * kv_heads + unit) * head_dim, dst_sc = static_cast<int64_t>(pos) * kv_heads + unit;
        nc_quant_row_f16_to_fp8_warp(k_f16 + src_off, kc + dst_sc * head_dim, ks + dst_sc, head_dim, lane);
    } else if (unit < 2 * kv_heads) {
        uint8_t* vc = reinterpret_cast<uint8_t*>(v_fp8_ptrs[sid]); float* vs = v_scale_ptrs[sid]; if (!vc || !vs) return;
        const int32_t kvh = unit - kv_heads;
        const int64_t src_off = (static_cast<int64_t>(b) * kv_heads + kvh) * head_dim, dst_sc = static_cast<int64_t>(pos) * kv_heads + kvh;
        nc_quant_row_f16_to_fp8_warp(v_f16 + src_off, vc + dst_sc * head_dim, vs + dst_sc, head_dim, lane);
    } else if (nc_idx_k_ok(idx_k_f16, idx_k_fp8_ptrs, idx_k_scale_ptrs, sid)) {
        nc_quant_row_f16_to_fp8_warp(idx_k_f16 + static_cast<int64_t>(b) * idx_dim, reinterpret_cast<uint8_t*>(idx_k_fp8_ptrs[sid]) + static_cast<int64_t>(pos) * idx_dim, idx_k_scale_ptrs[sid] + pos, idx_dim, lane);
    }
}

__device__ __forceinline__ uint32_t nc_fp8_float_to_ord(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float nc_fp8_ord_to_float(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ float nc_fp8_subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 2); v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void nc_fp8_hist_add(uint32_t* hist, uint32_t bin, bool active) {
    const uint32_t am = __ballot_sync(0xffffffffu, active);
    if (!am || !active) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t m = __match_any_sync(am, bin);
    if ((threadIdx.x & 31u) == static_cast<uint32_t>(__ffs(m) - 1)) atomicAdd(hist + bin, static_cast<uint32_t>(__popc(m)));
#else
    atomicAdd(hist + bin, 1u);
#endif
}

__device__ __forceinline__ float nc_fp8_score_one_token(
    const uint8_t* __restrict__ k_vec, float k_sc, const __half* __restrict__ q_row,
    const __half* __restrict__ w_row, float w_scale, int32_t h_idx, int32_t d_idx, bool vec16_ok) {
    float total = 0.0f;
    if (vec16_ok) {
        const int32_t d_u4 = d_idx >> 4;
        const uint4* k_u4 = reinterpret_cast<const uint4*>(k_vec);
        for (int32_t h = 0; h < h_idx; ++h) {
            const uint4* q_u4 = reinterpret_cast<const uint4*>(q_row + h * d_idx);
            float dot = 0.0f;
            for (int32_t d = 0; d < d_u4; ++d) {
                uint4 h_lo, h_hi;
                nc_e4m3x16_to_f16x16_u4(__ldg(k_u4 + d), h_lo, h_hi);
                dot += nc_dot8_f16_u4(h_lo, __ldg(q_u4 + d * 2 + 0)) + nc_dot8_f16_u4(h_hi, __ldg(q_u4 + d * 2 + 1));
            }
            total += (__half2float(w_row[h]) * w_scale) * fmaxf(0.0f, dot);
        }
    } else {
        for (int32_t h = 0; h < h_idx; ++h) {
            const __half* q_ptr = q_row + h * d_idx;
            float dot = 0.0f;
            for (int32_t d = 0; d < d_idx; ++d) dot = fmaf(__half2float(q_ptr[d]), nc_e4m3fn_to_f32_sw(k_vec[d]), dot);
            total += (__half2float(w_row[h]) * w_scale) * fmaxf(0.0f, dot);
        }
    }
    return total * k_sc;
}

__global__ void nc_fp8_fill_causal_prefix_kernel(
    int32_t* __restrict__ out_topk, int32_t prefix_rows, int32_t kv_len, int32_t q_pos_offset, int32_t topk) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= prefix_rows) return;
    const int64_t valid64 = static_cast<int64_t>(q_pos_offset) + r + 1;
    const int32_t valid_len = (valid64 <= 0) ? 0 : ((valid64 < kv_len) ? static_cast<int32_t>(valid64) : kv_len);
    int32_t* out_row = out_topk + static_cast<int64_t>(r) * topk;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < topk; i += 256) out_row[i] = (i < valid_len) ? i : -1;
}

// Tensor Core tiled FP8 indexer scorer for prefill (rows_hi >= 16, d_idx == 128).
// Reads & dequants K[32, 128] once per 16 query rows (16x less HBM traffic) and fuses
// L2 pass-0 histogram atomicAdd directly into states[r_hi].hist0.
__global__ __launch_bounds__(128, 4) void nc_fp8_idx_score_tc_kernel(
    const __half* __restrict__ q_idx, const uint8_t* __restrict__ k_idx_fp8, const float* __restrict__ k_idx_scale,
    const __half* __restrict__ w_idx, float* __restrict__ scores, NcFp8RadixState* __restrict__ states,
    int32_t rows_hi, int32_t kv_len, int32_t q_pos_offset_hi, int32_t h_idx, int32_t topk) {
    constexpr int32_t BLOCK_M = 16, BLOCK_N = 32, D_IDX = 128;
    alignas(16) __shared__ __half sh_K[BLOCK_N][D_IDX];
    alignas(16) __shared__ __half sh_Q[BLOCK_M][D_IDX];
    __shared__ float sh_ksc[BLOCK_N], sh_w[BLOCK_M];

    const int32_t r_base = static_cast<int32_t>(blockIdx.y) * BLOCK_M;
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int32_t group_id = lane >> 2, t_in_grp = lane & 3, row0 = group_id, row1 = group_id + 8, gr0 = r_base + row0, gr1 = r_base + row1;
    const int32_t last_r = (r_base + BLOCK_M - 1 < rows_hi - 1) ? (r_base + BLOCK_M - 1) : (rows_hi - 1);
    const int64_t max_v64 = static_cast<int64_t>(q_pos_offset_hi) + last_r + 1;
    const int32_t max_valid = (max_v64 < kv_len) ? static_cast<int32_t>(max_v64) : kv_len;
    if (max_valid <= 0) return;
    const int64_t v0_64 = static_cast<int64_t>(q_pos_offset_hi) + gr0 + 1, v1_64 = static_cast<int64_t>(q_pos_offset_hi) + gr1 + 1;
    const int32_t valid0 = (gr0 < rows_hi && v0_64 > 0) ? ((v0_64 < kv_len) ? static_cast<int32_t>(v0_64) : kv_len) : 0;
    const int32_t valid1 = (gr1 < rows_hi && v1_64 > 0) ? ((v1_64 < kv_len) ? static_cast<int32_t>(v1_64) : kv_len) : 0;
    const bool act0 = (gr0 < rows_hi && valid0 > topk), act1 = (gr1 < rows_hi && valid1 > topk);
    const float w_scale = rsqrtf(static_cast<float>(h_idx * D_IDX));
    const int32_t qm_row = lane & 15, a_col_off = (lane >> 4) * 8, k_row_off = warp * 8 + (lane & 7), k_col_off = ((lane >> 3) & 1) * 8;
    const int32_t col0 = warp * 8 + (t_in_grp << 1), col1 = col0 + 1, total_tiles = (max_valid + BLOCK_N - 1) / BLOCK_N;

    for (int32_t tile = static_cast<int32_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int32_t>(gridDim.x)) {
        const int32_t j_base = tile * BLOCK_N;
        if (tid < BLOCK_N) sh_ksc[tid] = (j_base + tid < max_valid) ? nc_load_scale_safe(k_idx_scale, j_base + tid) : 0.0f;
        for (int32_t idx = tid; idx < BLOCK_N * (D_IDX / 16); idx += 128) {
            const int32_t r = idx >> 3, col = (idx & 7) << 4, j = j_base + r;
            const int32_t sw_c0 = nc_swiz128_col(r, col), sw_c1 = nc_swiz128_col(r, col + 8);
            if (j < max_valid) {
                uint4 h_lo, h_hi;
                nc_e4m3x16_to_f16x16_u4(__ldg(reinterpret_cast<const uint4*>(k_idx_fp8 + static_cast<int64_t>(j) * D_IDX + col)), h_lo, h_hi);
                *reinterpret_cast<uint4*>(&sh_K[r][sw_c0]) = h_lo;
                *reinterpret_cast<uint4*>(&sh_K[r][sw_c1]) = h_hi;
            } else {
                *reinterpret_cast<uint4*>(&sh_K[r][sw_c0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_K[r][sw_c1]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int32_t h = 0; h < h_idx; ++h) {
            if (tid < BLOCK_M) {
                const int32_t gr = r_base + tid;
                sh_w[tid] = (gr < rows_hi) ? (__half2float(w_idx[static_cast<int64_t>(gr) * h_idx + h]) * w_scale) : 0.0f;
            }
            for (int32_t idx = tid; idx < BLOCK_M * (D_IDX / 8); idx += 128) {
                const int32_t r = idx >> 4, col = (idx & 15) << 3, gr = r_base + r, sw_c = nc_swiz128_col(r, col);
                if (gr < rows_hi) nc_cp_async16(&sh_Q[r][sw_c], q_idx + (static_cast<int64_t>(gr) * h_idx + h) * D_IDX + col);
                else *reinterpret_cast<uint4*>(&sh_Q[r][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
            nc_cp_async_commit(); nc_cp_async_wait_all(); __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int32_t ks = 0; ks < D_IDX; ks += 16) {
                uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
                nc_ldmatrix_x4(qa0, qa1, qa2, qa3, nc_smem_u32addr(&sh_Q[qm_row][nc_swiz128_col(qm_row, ks + a_col_off)]));
                nc_ldmatrix_x2(kb0, kb1, nc_smem_u32addr(&sh_K[k_row_off][nc_swiz128_col(k_row_off, ks + k_col_off)]));
                nc_mma_m16n8k16_f32_f16(d0, d1, d2, d3, qa0, qa1, qa2, qa3, kb0, kb1, d0, d1, d2, d3);
            }
            const float wr0 = sh_w[row0], wr1 = sh_w[row1];
            acc0 += wr0 * fmaxf(0.0f, d0); acc1 += wr0 * fmaxf(0.0f, d1);
            acc2 += wr1 * fmaxf(0.0f, d2); acc3 += wr1 * fmaxf(0.0f, d3);
            __syncthreads();
        }
        const float ks0 = sh_ksc[col0], ks1 = sh_ksc[col1];
        const int32_t j0 = j_base + col0, j1 = j_base + col1;
        if (act0) {
            float* sr0 = scores + static_cast<int64_t>(gr0) * kv_len; uint32_t* h0 = states[gr0].hist0;
            if (j0 < valid0) { const float s = acc0 * ks0; sr0[j0] = s; atomicAdd(&h0[nc_fp8_float_to_ord(s) >> 20], 1u); }
            if (j1 < valid0) { const float s = acc1 * ks1; sr0[j1] = s; atomicAdd(&h0[nc_fp8_float_to_ord(s) >> 20], 1u); }
        }
        if (act1) {
            float* sr1 = scores + static_cast<int64_t>(gr1) * kv_len; uint32_t* h1 = states[gr1].hist0;
            if (j0 < valid1) { const float s = acc2 * ks0; sr1[j0] = s; atomicAdd(&h1[nc_fp8_float_to_ord(s) >> 20], 1u); }
            if (j1 < valid1) { const float s = acc3 * ks1; sr1[j1] = s; atomicAdd(&h1[nc_fp8_float_to_ord(s) >> 20], 1u); }
        }
    }
}

// High-bandwidth vectorized FP8 indexer scorer (decode & small-batch, h_idx up to 16).
__device__ __forceinline__ void nc_fp8_score_vec_impl(
    const __half* __restrict__ q_row, const uint8_t* __restrict__ k_idx_fp8, const float* __restrict__ k_idx_scale,
    const __half* __restrict__ w_row, float* __restrict__ scores_row, uint32_t* __restrict__ hist0_row,
    int32_t valid_len, int32_t h_idx, int32_t d_idx, int32_t topk) {
    if (valid_len <= topk) return;
    __shared__ uint32_t smem_hist0[NC_FP8_RADIX_BINS0];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (hist0_row) { for (int32_t i = tid; i < NC_FP8_RADIX_BINS0; i += 256) smem_hist0[i] = 0u; __syncthreads(); }

    const float w_scale = (d_idx > 0 && h_idx > 0) ? rsqrtf(static_cast<float>(d_idx * h_idx)) : 0.0f;
    const bool vec16_ok = (h_idx > 0) && ((d_idx & 15) == 0) && nc_is_aligned16(q_row) && nc_is_aligned16(k_idx_fp8);
    if (vec16_ok && d_idx == 128 && h_idx <= 4) {
        const int32_t group = tid >> 4, lane16 = tid & 15;
        auto load_qf = [&](int32_t h, float (&qf)[8]) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_row + h * 128) + lane16);
            const __half2* qh = reinterpret_cast<const __half2*>(&qv);
            for (int32_t u = 0; u < 4; ++u) { const float2 f = __half22float2(qh[u]); qf[2*u] = f.x; qf[2*u+1] = f.y; }
        };
        float q0[8]={}, q1[8]={}, q2[8]={}, q3[8]={};
        const float w0 = (0 < h_idx) ? (__half2float(__ldg(w_row + 0)) * w_scale) : 0.0f;
        const float w1 = (1 < h_idx) ? (__half2float(__ldg(w_row + 1)) * w_scale) : 0.0f;
        const float w2 = (2 < h_idx) ? (__half2float(__ldg(w_row + 2)) * w_scale) : 0.0f;
        const float w3 = (3 < h_idx) ? (__half2float(__ldg(w_row + 3)) * w_scale) : 0.0f;
        if (0 < h_idx) load_qf(0, q0); if (1 < h_idx) load_qf(1, q1); if (2 < h_idx) load_qf(2, q2); if (3 < h_idx) load_qf(3, q3);
        const uint2* k_u2 = reinterpret_cast<const uint2*>(k_idx_fp8);
        auto hsum16 = [](float v) { v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 2); return v + __shfl_xor_sync(0xffffffffu, v, 1); };
        for (int32_t j_base = static_cast<int32_t>(blockIdx.x) * 16; j_base < valid_len; j_base += static_cast<int32_t>(gridDim.x) * 16) {
            const int32_t j = j_base + group; const bool in_b = (j < valid_len);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (in_b) {
                const uint4 kh_u4 = es_nc_dsa_fp8::nc_e4m3x8_to_f16x8_u4(__ldg(k_u2 + static_cast<int64_t>(j) * 16 + lane16));
                const __half2* kh = reinterpret_cast<const __half2*>(&kh_u4);
                for (int32_t u = 0; u < 4; ++u) {
                    const float2 kf = __half22float2(kh[u]);
                    d0 = fmaf(q0[2*u], kf.x, fmaf(q0[2*u+1], kf.y, d0)); d1 = fmaf(q1[2*u], kf.x, fmaf(q1[2*u+1], kf.y, d1));
                    d2 = fmaf(q2[2*u], kf.x, fmaf(q2[2*u+1], kf.y, d2)); d3 = fmaf(q3[2*u], kf.x, fmaf(q3[2*u+1], kf.y, d3));
                }
            }
            d0 = hsum16(d0); d1 = hsum16(d1); d2 = hsum16(d2); d3 = hsum16(d3);
            const bool emit = in_b && (lane16 == 0);
            uint32_t bin = 0u;
            if (emit) {
                const float s = (w0 * fmaxf(0.0f, d0) + w1 * fmaxf(0.0f, d1) + w2 * fmaxf(0.0f, d2) + w3 * fmaxf(0.0f, d3)) * nc_load_scale_safe(k_idx_scale, j);
                scores_row[j] = s; bin = nc_fp8_float_to_ord(s) >> 20;
            }
            if (hist0_row) nc_fp8_hist_add(smem_hist0, bin, emit);
        }
    } else if (vec16_ok && d_idx == 128) {
        const int32_t group = tid >> 3, lane8 = tid & 7;
        for (int32_t j_base = static_cast<int32_t>(blockIdx.x) * 32; j_base < valid_len; j_base += static_cast<int32_t>(gridDim.x) * 32) {
            const int32_t j = j_base + group;
            const bool in_b = (j < valid_len);
            uint4 h_lo = make_uint4(0u,0u,0u,0u), h_hi = h_lo;
            if (in_b) nc_e4m3x16_to_f16x16_u4(__ldg(reinterpret_cast<const uint4*>(k_idx_fp8 + static_cast<int64_t>(j) * 128) + lane8), h_lo, h_hi);
            float score = 0.0f;
            for (int32_t h = 0; h < h_idx; ++h) {
                const uint4* q = reinterpret_cast<const uint4*>(q_row + h * 128) + lane8 * 2;
            const float d = in_b ? (nc_dot8_f16_u4(h_lo, __ldg(q)) + nc_dot8_f16_u4(h_hi, __ldg(q + 1))) : 0.0f;
            score += (__half2float(__ldg(w_row + h)) * w_scale) * fmaxf(0.0f, nc_fp8_subwarp8_sum(d));
            }
            const bool emit = in_b && (lane8 == 0); uint32_t bin = 0u;
            if (emit) { const float s = score * nc_load_scale_safe(k_idx_scale, j); scores_row[j] = s; bin = nc_fp8_float_to_ord(s) >> 20; }
            if (hist0_row) nc_fp8_hist_add(smem_hist0, bin, emit);
        }
    } else {
        for (int32_t j_base = static_cast<int32_t>(blockIdx.x) * 256; j_base < valid_len; j_base += static_cast<int32_t>(gridDim.x) * 256) {
            const int32_t j = j_base + tid; const bool in_b = (j < valid_len); uint32_t bin = 0u;
            if (in_b) {
                const float s = nc_fp8_score_one_token(k_idx_fp8 + static_cast<int64_t>(j) * d_idx, nc_load_scale_safe(k_idx_scale, j), q_row, w_row, w_scale, h_idx, d_idx, vec16_ok);
                scores_row[j] = s; bin = nc_fp8_float_to_ord(s) >> 20;
            }
            if (hist0_row) nc_fp8_hist_add(smem_hist0, bin, in_b);
        }
    }
    if (hist0_row) {
        __syncthreads();
        for (int32_t i = tid; i < NC_FP8_RADIX_BINS0; i += 256) { const uint32_t c = smem_hist0[i]; if (c) atomicAdd(&hist0_row[i], c); }
    }
}

__device__ __forceinline__ uint64_t nc_fp8_pack_key(uint32_t ok, uint32_t inv) { return (static_cast<uint64_t>(ok) << 32) | inv; }

__device__ __forceinline__ void nc_fp8_bitonic_warp_step(uint64_t& kv, int32_t j, int32_t lane, bool desc) {
    const uint64_t other = (static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(kv >> 32), j)) << 32) |
                           __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(kv), j);
    if ((desc != ((lane & j) != 0)) ? (other > kv) : (other < kv)) kv = other;
}

__device__ __forceinline__ void nc_fp8_bitonic_sort_topk(float* sc, int32_t* idx_arr, int32_t topk, int32_t tid) {
    int32_t n = 1; while (n < topk) n <<= 1;
    uint32_t *ok = reinterpret_cast<uint32_t*>(sc), *inv = reinterpret_cast<uint32_t*>(idx_arr);
    for (int32_t i = tid; i < n; i += 256) {
        const int32_t id = (i < topk) ? idx_arr[i] : -1;
        ok[i] = (id >= 0) ? (nc_fp8_float_to_ord(sc[i]) + 1u) : 0u;
        inv[i] = (id >= 0) ? ~static_cast<uint32_t>(id) : 0u;
    }
    __syncthreads();
    const int32_t lane = tid & 31, warp = tid >> 5, ng = (n + 31) >> 5;
    for (int32_t g = warp; g < ng; g += 8) {
        const int32_t i = (g << 5) + lane; const bool act = (i < n);
        uint64_t kv = act ? nc_fp8_pack_key(ok[i], inv[i]) : 0ull;
        #pragma unroll
        for (int32_t k = 2; k <= 32; k <<= 1) if (k <= n) {
            const bool desc = ((i & k) == 0);
            #pragma unroll
            for (int32_t j = k >> 1; j > 0; j >>= 1) nc_fp8_bitonic_warp_step(kv, j, lane, desc);
        }
        if (act) { ok[i] = static_cast<uint32_t>(kv >> 32); inv[i] = static_cast<uint32_t>(kv); }
    }
    __syncthreads();
    for (int32_t k = 64; k <= n; k <<= 1) {
        for (int32_t j = k >> 1; j >= 32; j >>= 1) {
            for (int32_t pr = tid; pr < (n >> 1); pr += 256) {
                const int32_t p = ((pr & ~(j - 1)) << 1) | (pr & (j - 1)), q = p | j;
                const uint64_t kvp = nc_fp8_pack_key(ok[p], inv[p]), kvq = nc_fp8_pack_key(ok[q], inv[q]);
                if (((p & k) == 0) ? (kvq > kvp) : (kvp > kvq)) {
                    ok[p] = static_cast<uint32_t>(kvq >> 32); inv[p] = static_cast<uint32_t>(kvq);
                    ok[q] = static_cast<uint32_t>(kvp >> 32); inv[q] = static_cast<uint32_t>(kvp);
                }
            }
            __syncthreads();
        }
        for (int32_t g = warp; g < ng; g += 8) {
            const int32_t i = (g << 5) + lane; const bool act = (i < n);
            uint64_t kv = act ? nc_fp8_pack_key(ok[i], inv[i]) : 0ull;
            #pragma unroll
            for (int32_t j = 16; j > 0; j >>= 1) nc_fp8_bitonic_warp_step(kv, j, lane, (i & k) == 0);
            if (act) { ok[i] = static_cast<uint32_t>(kv >> 32); inv[i] = static_cast<uint32_t>(kv); }
        }
        __syncthreads();
    }
    for (int32_t i = tid; i < topk; i += 256) idx_arr[i] = static_cast<int32_t>(~inv[i]);
    __syncthreads();
}

__device__ __forceinline__ void nc_fp8_cta_range(int32_t cid, int32_t ncta, int32_t vlen, int32_t* lo, int32_t* hi) {
    const int64_t tv4 = (static_cast<int64_t>(vlen) + 3) >> 2, per = (tv4 + ncta - 1) / ncta;
    const int64_t l = (static_cast<int64_t>(cid) * per) << 2, h = (static_cast<int64_t>(cid + 1) * per) << 2;
    *lo = (l < vlen) ? static_cast<int32_t>(l) : vlen;
    *hi = (h < vlen) ? static_cast<int32_t>(h) : vlen;
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__device__ __forceinline__ void nc_fp8_radix_select_impl(NcFp8RadixState* __restrict__ st, int32_t vlen, int32_t topk) {
    if (vlen <= topk) return;
    const uint32_t* hist = (PASS == 0) ? st->hist0 : ((PASS == 1) ? st->hist1 : st->hist2);
    const uint32_t pfx = (PASS == 0) ? 0u : st->prefix, pmask = (PASS == 0) ? 0u : st->prefix_mask;
    const int32_t need_k = (PASS == 0) ? topk : st->need_k;
    constexpr int32_t BPT = NUM_BINS / 256;
    __shared__ uint32_t sh_ws[8], sh_we[8];
    const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    uint32_t vals[BPT], my_sum = 0u;
    #pragma unroll
    for (int32_t i = 0; i < BPT; ++i) { vals[i] = hist[(NUM_BINS - 1) - (tid * BPT + i)]; my_sum += vals[i]; }
    uint32_t scan = my_sum;
    #pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) { const uint32_t p = __shfl_up_sync(0xffffffffu, scan, off); if (lane >= off) scan += p; }
    if (lane == 31) sh_ws[warp] = scan;
    __syncthreads();
    if (warp == 0) {
        uint32_t ws = (lane < 8) ? sh_ws[lane] : 0u, wscan = ws;
        #pragma unroll
        for (int32_t off = 1; off < 8; off <<= 1) { const uint32_t p = __shfl_up_sync(0xffffffffu, wscan, off); if (lane >= off) wscan += p; }
        if (lane < 8) sh_we[lane] = wscan - ws;
    }
    __syncthreads();
    const uint32_t ex = sh_we[warp] + (scan - my_sum), tgt = static_cast<uint32_t>(need_k);
    if (ex < tgt && tgt <= ex + my_sum) {
        int32_t rem = static_cast<int32_t>(tgt - ex);
        #pragma unroll
        for (int32_t i = 0; i < BPT; ++i) {
            if (static_cast<uint32_t>(rem) <= vals[i]) {
                st->prefix = pfx | (static_cast<uint32_t>((NUM_BINS - 1) - (tid * BPT + i)) << SHIFT);
                st->prefix_mask = pmask | (static_cast<uint32_t>(NUM_BINS - 1) << SHIFT);
                st->need_k = rem;
                if constexpr (PASS == 2) { st->eq_total = static_cast<int32_t>(vals[i]); st->eq_needed = rem; st->gt_count = topk - rem; st->out_pos = 0; st->eq_rem = rem; }
                break;
            }
            rem -= static_cast<int32_t>(vals[i]);
        }
    }
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__device__ __forceinline__ void nc_fp8_radix_hist_f32_impl(
    const float* __restrict__ sr, NcFp8RadixState* __restrict__ st, int32_t vlen, int32_t topk) {
    if (vlen <= topk) return;
    int32_t j_lo = 0, j_hi = 0; nc_fp8_cta_range(static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(gridDim.x), vlen, &j_lo, &j_hi);
    if (j_lo >= j_hi) return;
    __shared__ uint32_t sh[NUM_BINS];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = tid; i < NUM_BINS; i += 256) sh[i] = 0u;
    __syncthreads();
    const uint32_t pfx = st->prefix, mask = st->prefix_mask, bm = static_cast<uint32_t>(NUM_BINS - 1);
    if (nc_is_aligned16(sr)) {
        const int32_t fe = j_hi & ~3;
        for (int32_t base = j_lo; base < fe; base += 1024) {
            const int32_t j = base + (tid << 2); const bool ok = (j < fe);
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (ok) { const float4 v = *reinterpret_cast<const float4*>(sr + j); k0 = nc_fp8_float_to_ord(v.x); k1 = nc_fp8_float_to_ord(v.y); k2 = nc_fp8_float_to_ord(v.z); k3 = nc_fp8_float_to_ord(v.w); }
            nc_fp8_hist_add(sh, (k0 >> SHIFT) & bm, ok && ((k0 & mask) == pfx)); nc_fp8_hist_add(sh, (k1 >> SHIFT) & bm, ok && ((k1 & mask) == pfx));
            nc_fp8_hist_add(sh, (k2 >> SHIFT) & bm, ok && ((k2 & mask) == pfx)); nc_fp8_hist_add(sh, (k3 >> SHIFT) & bm, ok && ((k3 & mask) == pfx));
        }
        if (fe < j_hi) { const int32_t j = fe + tid; uint32_t k = 0u; const bool ok = (j < j_hi); if (ok) k = nc_fp8_float_to_ord(sr[j]); nc_fp8_hist_add(sh, (k >> SHIFT) & bm, ok && ((k & mask) == pfx)); }
    } else {
        for (int32_t base = j_lo; base < j_hi; base += 256) { const int32_t j = base + tid; uint32_t k = 0u; const bool ok = (j < j_hi); if (ok) k = nc_fp8_float_to_ord(sr[j]); nc_fp8_hist_add(sh, (k >> SHIFT) & bm, ok && ((k & mask) == pfx)); }
    }
    __syncthreads();
    uint32_t* dst = (PASS == 1) ? st->hist1 : st->hist2;
    for (int32_t i = tid; i < NUM_BINS; i += 256) if (sh[i]) atomicAdd(&dst[i], sh[i]);
}

__device__ __forceinline__ void nc_fp8_radix_gather_impl(
    const float* __restrict__ sr, NcFp8RadixState* __restrict__ st,
    float* __restrict__ cs, int32_t* __restrict__ ci, int32_t vlen, int32_t topk) {
    if (vlen <= topk) return;
    int32_t j_lo = 0, j_hi = 0; nc_fp8_cta_range(static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(gridDim.x), vlen, &j_lo, &j_hi);
    if (j_lo >= j_hi) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const uint32_t tk = st->prefix;
    const bool tie = (st->eq_total != st->eq_needed);
    const int32_t limit = tie ? st->gt_count : topk;
    int32_t my_eq = 0;
    auto emit_s = [&](int32_t j, bool in_b) {
        float s = 0.0f; bool take = false;
        if (in_b) { s = sr[j]; const uint32_t k = nc_fp8_float_to_ord(s); take = tie ? (k > tk) : (k >= tk); if (tie && k == tk) ++my_eq; }
        const uint32_t wm = __ballot_sync(0xffffffffu, take);
        if (wm) {
            int32_t wb = (lane == 0) ? atomicAdd(&st->out_pos, __popc(wm)) : 0;
            wb = __shfl_sync(0xffffffffu, wb, 0);
            if (take) { const int32_t d = wb + __popc(wm & ((1u << lane) - 1u)); if (d < limit) { cs[d] = s; ci[d] = j; } }
        }
    };
    if (nc_is_aligned16(sr)) {
        const int32_t fe = j_hi & ~3;
        for (int32_t base = j_lo; base < fe; base += 1024) {
            const int32_t j = base + (tid << 2); float4 v{}; bool t0=0,t1=0,t2=0,t3=0;
            if (j < fe) {
                v = *reinterpret_cast<const float4*>(sr + j);
                const uint32_t k0=nc_fp8_float_to_ord(v.x), k1=nc_fp8_float_to_ord(v.y), k2=nc_fp8_float_to_ord(v.z), k3=nc_fp8_float_to_ord(v.w);
                if (tie) { t0=k0>tk; my_eq+=k0==tk; t1=k1>tk; my_eq+=k1==tk; t2=k2>tk; my_eq+=k2==tk; t3=k3>tk; my_eq+=k3==tk; }
                else { t0=k0>=tk; t1=k1>=tk; t2=k2>=tk; t3=k3>=tk; }
            }
            if (__ballot_sync(0xffffffffu, t0|t1|t2|t3)) {
                const int32_t cnt = t0+t1+t2+t3; int32_t ws = cnt;
                #pragma unroll
                for (int32_t off = 1; off < 32; off <<= 1) { const int32_t p = __shfl_up_sync(0xffffffffu, ws, off); if (lane >= off) ws += p; }
                int32_t wb = (lane == 31) ? atomicAdd(&st->out_pos, ws) : 0; wb = __shfl_sync(0xffffffffu, wb, 31);
                int32_t d = wb + (ws - cnt);
                if (t0) { if (d < limit) { cs[d] = v.x; ci[d] = j; } ++d; }
                if (t1) { if (d < limit) { cs[d] = v.y; ci[d] = j+1; } ++d; }
                if (t2) { if (d < limit) { cs[d] = v.z; ci[d] = j+2; } ++d; }
                if (t3 && d < limit) { cs[d] = v.w; ci[d] = j+3; }
            }
        }
        if (fe < j_hi) emit_s(fe + tid, fe + tid < j_hi);
    } else for (int32_t base = j_lo; base < j_hi; base += 256) emit_s(base + tid, base + tid < j_hi);
    if (tie) {
        __shared__ int32_t sh_eq[8];
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) my_eq += __shfl_xor_sync(0xffffffffu, my_eq, off);
        if (lane == 0) sh_eq[warp] = my_eq; __syncthreads();
        if (warp == 0) {
            int32_t v = (lane < 8) ? sh_eq[lane] : 0;
            #pragma unroll
            for (int32_t off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) st->cta_eq_cnt[static_cast<int32_t>(blockIdx.x)] = v;
        }
    }
}

struct NcFp8RadixFinalizeSmem {
    float scores[2048]; int32_t idx[2048], cta_eq_cnt[NC_FP8_RADIX_MAX_CTAS], cta_eq_off[NC_FP8_RADIX_MAX_CTAS], warp_eq[8], eq_rem;
};

__device__ __forceinline__ void nc_fp8_radix_finalize_impl(
    const float* __restrict__ sr, const NcFp8RadixState* __restrict__ st,
    const float* __restrict__ cs, const int32_t* __restrict__ ci,
    int32_t* __restrict__ out_row, int32_t vlen, int32_t topk, int32_t ncta, NcFp8RadixFinalizeSmem& smem) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (vlen <= topk) { for (int32_t i = tid; i < topk; i += 256) out_row[i] = (i < vlen) ? i : -1; return; }
    const uint32_t tk = st->prefix;
    const int32_t eq_tot = st->eq_total, eq_need = st->eq_needed, gt = st->gt_count;
    const int32_t copy_n = (eq_tot == eq_need) ? topk : gt;
    for (int32_t i = tid; i < copy_n; i += 256) { smem.scores[i] = cs[i]; smem.idx[i] = ci[i]; }
    if (eq_tot != eq_need) {
        if (tid < ncta) smem.cta_eq_cnt[tid] = st->cta_eq_cnt[tid]; __syncthreads();
        if (tid == 0) { int32_t run = 0; for (int32_t c = 0; c < ncta; ++c) { smem.cta_eq_off[c] = run; run += smem.cta_eq_cnt[c]; } smem.eq_rem = eq_need; }
        __syncthreads();
        const int32_t lane = tid & 31, warp = tid >> 5;
        for (int32_t c = 0; c < ncta; ++c) {
            if (smem.eq_rem <= 0 || smem.cta_eq_off[c] >= eq_need) break;
            if (smem.cta_eq_cnt[c] == 0) continue;
            int32_t j_lo = 0, j_hi = 0; nc_fp8_cta_range(c, ncta, vlen, &j_lo, &j_hi);
            for (int32_t base = j_lo; base < j_hi; base += 256) {
                const int32_t j = base + tid; const bool m = (j < j_hi) && (nc_fp8_float_to_ord(sr[j]) == tk);
                const uint32_t wm = __ballot_sync(0xffffffffu, m); if (lane == 0) smem.warp_eq[warp] = __popc(wm); __syncthreads();
                const int32_t rem = smem.eq_rem; if (rem <= 0) break;
                int32_t wo = 0; for (int32_t w = 0; w < 8; ++w) if (w < warp) wo += smem.warp_eq[w];
                const int32_t rk = wo + __popc(wm & ((1u << lane) - 1u));
                if (m && rk < rem && gt + (eq_need - rem) + rk < topk) { smem.scores[gt + (eq_need - rem) + rk] = sr[j]; smem.idx[gt + (eq_need - rem) + rk] = j; }
                __syncthreads();
                if (tid == 0) { int32_t t = 0; for (int32_t w = 0; w < 8; ++w) t += smem.warp_eq[w]; smem.eq_rem = rem - t; }
                __syncthreads(); if (smem.eq_rem <= 0) break;
            }
        }
    }
    nc_fp8_bitonic_sort_topk(smem.scores, smem.idx, topk, tid);
    for (int32_t i = tid; i < topk; i += 256) out_row[i] = smem.idx[i];
}
struct NcFp8TopkSmem {
    uint32_t hist[256]; int32_t warp_eq[8]; float scores[2048]; int32_t idx[2048];
    uint32_t prefix, prefix_mask; int32_t need_k, eq_total, out_pos, eq_rem;
};

__device__ __forceinline__ void nc_fp8_topk_1cta_impl(
    const __half* __restrict__ qr, const uint8_t* __restrict__ kf, const float* __restrict__ ks,
    const __half* __restrict__ wr, int32_t* __restrict__ out_r, int32_t vlen, int32_t h_idx, int32_t d_idx,
    int32_t topk, NcFp8TopkSmem& smem) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (vlen <= topk) { for (int32_t i = tid; i < topk; i += 256) out_r[i] = (i < vlen) ? i : -1; return; }
    const float w_scale = (d_idx > 0 && h_idx > 0) ? rsqrtf(static_cast<float>(d_idx * h_idx)) : 0.0f;
    const bool vec16 = (h_idx > 0) && ((d_idx & 15) == 0) && nc_is_aligned16(qr) && nc_is_aligned16(kf);
    if (tid == 0) { smem.prefix = 0u; smem.prefix_mask = 0u; smem.need_k = topk; smem.eq_total = 0; smem.out_pos = 0; }
    #pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t shift = 24 - pass * 8; smem.hist[tid] = 0u; __syncthreads();
        const uint32_t pfx = smem.prefix, mask = smem.prefix_mask;
        for (int32_t j = tid; j < vlen; j += 256) {
            const uint32_t k = nc_fp8_float_to_ord(nc_fp8_score_one_token(kf + static_cast<int64_t>(j) * d_idx, nc_load_scale_safe(ks, j), qr, wr, w_scale, h_idx, d_idx, vec16));
            if ((k & mask) == pfx) atomicAdd(&smem.hist[(k >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = smem.need_k; uint32_t ch = 0u;
            for (int32_t b = 255; b >= 0; --b) {
                if (static_cast<uint32_t>(rem) <= smem.hist[b]) { ch = b; if (shift == 0) smem.eq_total = static_cast<int32_t>(smem.hist[b]); break; }
                rem -= static_cast<int32_t>(smem.hist[b]);
            }
            smem.prefix = pfx | (ch << shift); smem.prefix_mask = mask | (0xffu << shift); smem.need_k = rem;
        }
        __syncthreads();
    }
    const uint32_t tk = smem.prefix; const int32_t eq_need = smem.need_k, eq_tot = smem.eq_total, gt = topk - eq_need;
    if (eq_tot == eq_need) {
        for (int32_t j = tid; j < vlen; j += 256) {
            const float s = nc_fp8_score_one_token(kf + static_cast<int64_t>(j) * d_idx, nc_load_scale_safe(ks, j), qr, wr, w_scale, h_idx, d_idx, vec16);
            if (nc_fp8_float_to_ord(s) >= tk) { const int32_t d = atomicAdd(&smem.out_pos, 1); if (d < topk) { smem.scores[d] = s; smem.idx[d] = j; } }
        }
        __syncthreads();
    } else {
        for (int32_t j = tid; j < vlen; j += 256) {
            const float s = nc_fp8_score_one_token(kf + static_cast<int64_t>(j) * d_idx, nc_load_scale_safe(ks, j), qr, wr, w_scale, h_idx, d_idx, vec16);
            if (nc_fp8_float_to_ord(s) > tk) { const int32_t d = atomicAdd(&smem.out_pos, 1); if (d < gt) { smem.scores[d] = s; smem.idx[d] = j; } }
        }
        if (tid == 0) smem.eq_rem = eq_need; __syncthreads();
        const int32_t lane = tid & 31, warp = tid >> 5;
        for (int32_t base = 0; base < vlen; base += 256) {
            const int32_t j = base + tid; float s = 0.0f; bool m = false;
            if (j < vlen) { s = nc_fp8_score_one_token(kf + static_cast<int64_t>(j) * d_idx, nc_load_scale_safe(ks, j), qr, wr, w_scale, h_idx, d_idx, vec16); m = (nc_fp8_float_to_ord(s) == tk); }
            const uint32_t wm = __ballot_sync(0xffffffffu, m); if (lane == 0) smem.warp_eq[warp] = __popc(wm); __syncthreads();
            const int32_t rem = smem.eq_rem; if (rem <= 0) break;
            int32_t wo = 0; for (int32_t w = 0; w < 8; ++w) if (w < warp) wo += smem.warp_eq[w];
            const int32_t rk = wo + __popc(wm & ((1u << lane) - 1u));
            if (m && rk < rem && gt + (eq_need - rem) + rk < topk) { smem.scores[gt + (eq_need - rem) + rk] = s; smem.idx[gt + (eq_need - rem) + rk] = j; }
            __syncthreads();
            if (tid == 0) { int32_t t = 0; for (int32_t w = 0; w < 8; ++w) t += smem.warp_eq[w]; smem.eq_rem = rem - t; }
            __syncthreads(); if (smem.eq_rem <= 0) break;
        }
    }
    nc_fp8_bitonic_sort_topk(smem.scores, smem.idx, topk, tid);
    for (int32_t i = tid; i < topk; i += 256) out_r[i] = smem.idx[i];
}

__device__ __forceinline__ int32_t nc_fp8_vlen(int32_t r, int32_t kv_len, int32_t q_off) {
    const int64_t v = static_cast<int64_t>(q_off) + r + 1;
    const int64_t mv = (v < kv_len) ? v : kv_len;
    return (mv > 0) ? static_cast<int32_t>(mv) : 0;
}

__device__ __forceinline__ int32_t nc_fp8_dpos_vlen(void* const* kp, float* const* sp, const int32_t* sids, const int32_t* pos_a, int32_t b, int32_t topk, int32_t stride) {
    const int32_t sid = sids[b];
    if (sid < 0 || !kp[sid] || !sp[sid] || pos_a[b] < 0) return -1;
    const int64_t v = static_cast<int64_t>(pos_a[b]) + 1;
    return (v <= topk || v > stride) ? -1 : static_cast<int32_t>(v);
}

__global__ __launch_bounds__(256, 4) void nc_fp8_score_vec_k(const __half* q, const uint8_t* k, const float* ks, const __half* w, float* sc, NcFp8RadixState* st, int32_t kv, int32_t qo, int32_t h, int32_t d, int32_t topk) { const int32_t r = static_cast<int32_t>(blockIdx.y); nc_fp8_score_vec_impl(q + static_cast<int64_t>(r) * h * d, k, ks, w + static_cast<int64_t>(r) * h, sc + static_cast<int64_t>(r) * kv, st[r].hist0, nc_fp8_vlen(r, kv, qo), h, d, topk); }
template <int32_t P, int32_t B, int32_t S> __global__ __launch_bounds__(256, 4) void nc_fp8_sel_k(NcFp8RadixState* st, int32_t kv, int32_t qo, int32_t topk) { const int32_t r = static_cast<int32_t>(blockIdx.x); nc_fp8_radix_select_impl<P, B, S>(&st[r], nc_fp8_vlen(r, kv, qo), topk); }
template <int32_t P, int32_t B, int32_t S> __global__ __launch_bounds__(256, 4) void nc_fp8_hist_k(const float* sc, NcFp8RadixState* st, int32_t kv, int32_t qo, int32_t topk) { const int32_t r = static_cast<int32_t>(blockIdx.y); nc_fp8_radix_hist_f32_impl<P, B, S>(sc + static_cast<int64_t>(r) * kv, &st[r], nc_fp8_vlen(r, kv, qo), topk); }
__global__ __launch_bounds__(256, 4) void nc_fp8_gath_k(const float* sc, NcFp8RadixState* st, float* cs, int32_t* ci, int32_t kv, int32_t qo, int32_t topk) { const int32_t r = static_cast<int32_t>(blockIdx.y); nc_fp8_radix_gather_impl(sc + static_cast<int64_t>(r) * kv, &st[r], cs + static_cast<int64_t>(r) * 2048, ci + static_cast<int64_t>(r) * 2048, nc_fp8_vlen(r, kv, qo), topk); }
__global__ __launch_bounds__(256, 2) void nc_fp8_fin_k(const float* sc, const NcFp8RadixState* st, const float* cs, const int32_t* ci, int32_t* out, int32_t kv, int32_t qo, int32_t topk, int32_t ncta) {
    __shared__ NcFp8RadixFinalizeSmem smem; const int32_t r = static_cast<int32_t>(blockIdx.x);
    nc_fp8_radix_finalize_impl(sc + static_cast<int64_t>(r) * kv, &st[r], cs + static_cast<int64_t>(r) * 2048, ci + static_cast<int64_t>(r) * 2048, out + static_cast<int64_t>(r) * topk, nc_fp8_vlen(r, kv, qo), topk, ncta, smem);
}
__global__ __launch_bounds__(256, 4) void nc_fp8_score_dpos_k(const __half* q, void* const* kp, float* const* sp, const __half* w, float* sc, NcFp8RadixState* st, const int32_t* sids, const int32_t* pos, int32_t h, int32_t d, int32_t topk, int32_t stride) { const int32_t b = static_cast<int32_t>(blockIdx.y), vl = nc_fp8_dpos_vlen(kp, sp, sids, pos, b, topk, stride); if (vl < 0) return; nc_fp8_score_vec_impl(q + static_cast<int64_t>(b) * h * d, reinterpret_cast<const uint8_t*>(kp[sids[b]]), sp[sids[b]], w + static_cast<int64_t>(b) * h, sc + static_cast<int64_t>(b) * stride, st[b].hist0, vl, h, d, topk); }
template <int32_t P, int32_t B, int32_t S> __global__ __launch_bounds__(256, 4) void nc_fp8_sel_dpos_k(void* const* kp, float* const* sp, NcFp8RadixState* st, const int32_t* sids, const int32_t* pos, int32_t topk, int32_t stride) { const int32_t b = static_cast<int32_t>(blockIdx.y), vl = nc_fp8_dpos_vlen(kp, sp, sids, pos, b, topk, stride); if (vl < 0) return; nc_fp8_radix_select_impl<P, B, S>(&st[b], vl, topk); }
template <int32_t P, int32_t B, int32_t S> __global__ __launch_bounds__(256, 4) void nc_fp8_hist_dpos_k(void* const* kp, float* const* sp, const float* sc, NcFp8RadixState* st, const int32_t* sids, const int32_t* pos, int32_t topk, int32_t stride) { const int32_t b = static_cast<int32_t>(blockIdx.y), vl = nc_fp8_dpos_vlen(kp, sp, sids, pos, b, topk, stride); if (vl < 0) return; nc_fp8_radix_hist_f32_impl<P, B, S>(sc + static_cast<int64_t>(b) * stride, &st[b], vl, topk); }
__global__ __launch_bounds__(256, 4) void nc_fp8_gath_dpos_k(void* const* kp, float* const* sp, const float* sc, NcFp8RadixState* st, float* cs, int32_t* ci, const int32_t* sids, const int32_t* pos, int32_t topk, int32_t stride) { const int32_t b = static_cast<int32_t>(blockIdx.y), vl = nc_fp8_dpos_vlen(kp, sp, sids, pos, b, topk, stride); if (vl < 0) return; nc_fp8_radix_gather_impl(sc + static_cast<int64_t>(b) * stride, &st[b], cs + static_cast<int64_t>(b) * 2048, ci + static_cast<int64_t>(b) * 2048, vl, topk); }
__global__ __launch_bounds__(256, 2) void nc_fp8_fin_dpos_k(const __half* q, void* const* kp, float* const* sp, const __half* w, const float* sc, const NcFp8RadixState* st, const float* cs, const int32_t* ci, int32_t* out, const int32_t* sids, const int32_t* pos, int32_t h, int32_t d, int32_t topk, int32_t stride, int32_t ncta) {
    __shared__ union { NcFp8RadixFinalizeSmem radix; NcFp8TopkSmem fb; } smem;
    const int32_t b = static_cast<int32_t>(blockIdx.y), sid = sids[b];
    if (sid < 0 || !kp[sid] || !sp[sid]) return;
    int32_t* orow = out + static_cast<int64_t>(b) * topk;
    if (pos[b] < 0) { for (int32_t i = static_cast<int32_t>(threadIdx.x); i < topk; i += 256) orow[i] = -1; return; }
    const int64_t v = static_cast<int64_t>(pos[b]) + 1;
    if (v > stride) { if (v <= INT32_MAX) nc_fp8_topk_1cta_impl(q + static_cast<int64_t>(b) * h * d, reinterpret_cast<const uint8_t*>(kp[sid]), sp[sid], w + static_cast<int64_t>(b) * h, orow, static_cast<int32_t>(v), h, d, topk, smem.fb); return; }
    nc_fp8_radix_finalize_impl(sc + static_cast<int64_t>(b) * stride, &st[b], cs + static_cast<int64_t>(b) * 2048, ci + static_cast<int64_t>(b) * 2048, orow, static_cast<int32_t>(v), topk, ncta, smem.radix);
}
__global__ void nc_fp8_1cta_k(const __half* q, const uint8_t* k, const float* ks, const __half* w, int32_t* out, int32_t kv, int32_t qo, int32_t h, int32_t d, int32_t topk) {
    __shared__ NcFp8TopkSmem smem; const int32_t r = static_cast<int32_t>(blockIdx.x);
    nc_fp8_topk_1cta_impl(q + static_cast<int64_t>(r) * h * d, k, ks, w + static_cast<int64_t>(r) * h, out + static_cast<int64_t>(r) * topk, nc_fp8_vlen(r, kv, qo), h, d, topk, smem);
}
__global__ void nc_fp8_1cta_dpos_k(const __half* q, void* const* kp, float* const* sp, const __half* w, int32_t* out, const int32_t* sids, const int32_t* pos, int32_t h, int32_t d, int32_t topk) {
    __shared__ NcFp8TopkSmem smem; const int32_t b = static_cast<int32_t>(blockIdx.y), sid = sids[b];
    if (sid < 0 || !kp[sid] || !sp[sid]) return;
    const int64_t v = (pos[b] >= 0) ? (static_cast<int64_t>(pos[b]) + 1) : 0;
    if (v > INT32_MAX) return;
    nc_fp8_topk_1cta_impl(q + static_cast<int64_t>(b) * h * d, reinterpret_cast<const uint8_t*>(kp[sid]), sp[sid], w + static_cast<int64_t>(b) * h, out + static_cast<int64_t>(b) * topk, static_cast<int32_t>(v), h, d, topk, smem);
}

// Lossless mixed-sign Cauchy-Schwarz + Box block pruning cache & kernels (B=64).
constexpr int32_t NC_FP8_DIGEST_SLOTS = 16;

struct alignas(256) NcFp8PruneState {
    float tau_k; uint32_t tau_ord;
    int32_t disable_prune, surv_count, seed_block_offset, num_all_blocks, num_words, pad;
};
struct NcFp8PruneBuffers { NcFp8PruneState* states = nullptr; int32_t* surv_blocks = nullptr; uint32_t* surv_bits = nullptr; };

bool nc_fp8_ensure_prune_scratch(int32_t num_rows, int32_t max_blocks, cudaStream_t cu_stream, NcFp8PruneBuffers* out) {
    static NcFp8TopkScratch s_devs[16];
    if (!out || num_rows <= 0 || max_blocks <= 0) return false;
    const size_t r_sz = static_cast<size_t>(num_rows), b_sz = static_cast<size_t>(max_blocks), w_sz = (b_sz + 31u) >> 5;
    if (r_sz > (SIZE_MAX - 255u) / sizeof(NcFp8PruneState) ||
        r_sz > ((SIZE_MAX - 255u) / sizeof(int32_t)) / b_sz || r_sz > ((SIZE_MAX - 255u) / sizeof(uint32_t)) / w_sz) return false;
    const size_t st_b = nc_align256(r_sz * sizeof(NcFp8PruneState)), sb_b = nc_align256(r_sz * b_sz * sizeof(int32_t)), sw_b = nc_align256(r_sz * w_sz * sizeof(uint32_t));
    if (st_b > SIZE_MAX - sb_b || st_b + sb_b > SIZE_MAX - sw_b) return false;
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) { (void)cudaGetLastError(); return false; }
    void* raw = nullptr;
    if (!nc_fp8_grow_scratch(s_devs[dev_id], st_b + sb_b + sw_b, cu_stream, &raw)) return false;
    uint8_t* base = static_cast<uint8_t*>(raw);
    out->states = reinterpret_cast<NcFp8PruneState*>(base); base += st_b;
    out->surv_blocks = reinterpret_cast<int32_t*>(base); base += sb_b;
    out->surv_bits = reinterpret_cast<uint32_t*>(base);
    return true;
}

struct NcFp8DigestEntry {
    const void* k_idx_fp8 = nullptr; const float* k_idx_scale = nullptr;
    int32_t d_idx = 0, valid_pos = 0, cap_blocks = 0, built_blocks = 0;
    uint64_t last_use = 0; bool pinned_by_graph = false; bool dpos_dirty = false; NcDsaBlockDigest* d_digests = nullptr;
};
struct NcFp8DigestTable {
    std::mutex mu; uint64_t tick = 0; NcFp8DigestEntry slots[NC_FP8_DIGEST_SLOTS];
    struct RetiredNode { void* ptr; RetiredNode* next; }; RetiredNode* retired = nullptr;
};
NcFp8DigestTable& nc_fp8_digest_table(int dev_id) { static NcFp8DigestTable s_tables[16]; return s_tables[dev_id]; }

void nc_fp8_digest_mark_dpos_dirty() {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) { (void)cudaGetLastError(); return; }
    NcFp8DigestTable& tbl = nc_fp8_digest_table(dev_id);
    std::lock_guard<std::mutex> lock(tbl.mu);
    for (int32_t i = 0; i < NC_FP8_DIGEST_SLOTS; ++i) {
        if (tbl.slots[i].k_idx_fp8) tbl.slots[i].dpos_dirty = true;
    }
}

void nc_fp8_digest_on_append(const void* idx_k_fp8, const float* idx_k_scale, int32_t dst_pos, int32_t rows, int32_t idx_dim) {
    if (!idx_k_fp8 || !idx_k_scale || dst_pos < 0 || rows <= 0 || idx_dim <= 0 || idx_dim > kDsaMaxDim) return;
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) { (void)cudaGetLastError(); return; }
    NcFp8DigestTable& tbl = nc_fp8_digest_table(dev_id);
    std::lock_guard<std::mutex> lock(tbl.mu);
    const uint64_t now = ++tbl.tick;
    int32_t hit = -1, empty = -1, lru = -1; uint64_t lru_tick = UINT64_MAX;
    for (int32_t i = 0; i < NC_FP8_DIGEST_SLOTS; ++i) {
        NcFp8DigestEntry& e = tbl.slots[i];
        if (e.k_idx_fp8 == idx_k_fp8) { hit = i; break; }
        if (!e.k_idx_fp8 && empty < 0) empty = i;
        if (!e.pinned_by_graph && e.last_use < lru_tick) { lru_tick = e.last_use; lru = i; }
    }
    if (hit < 0) {
        if (dst_pos != 0) return;
        hit = (empty >= 0) ? empty : lru; if (hit < 0) return;
        NcFp8DigestEntry& e = tbl.slots[hit];
        e.k_idx_fp8 = idx_k_fp8; e.k_idx_scale = idx_k_scale; e.d_idx = idx_dim; e.valid_pos = rows; e.built_blocks = 0; e.dpos_dirty = false; e.last_use = now;
        return;
    }
    NcFp8DigestEntry& e = tbl.slots[hit]; e.last_use = now;
    if (e.k_idx_scale != idx_k_scale || e.d_idx != idx_dim) { e.k_idx_scale = idx_k_scale; e.d_idx = idx_dim; e.valid_pos = (dst_pos == 0) ? rows : 0; e.built_blocks = 0; if (dst_pos == 0) e.dpos_dirty = false; return; }
    if (dst_pos == 0) { e.valid_pos = rows; e.built_blocks = 0; e.dpos_dirty = false; }
    else if (!e.dpos_dirty && dst_pos <= e.valid_pos) {
        const int32_t inv_blk = dst_pos >> kDsaBlkShift;
        if (inv_blk < e.built_blocks) e.built_blocks = inv_blk;
        if (static_cast<int64_t>(dst_pos) + rows > e.valid_pos) e.valid_pos = dst_pos + rows;
    } else { e.valid_pos = 0; e.built_blocks = 0; }
}

__global__ __launch_bounds__(128, 4) void nc_fp8_build_block_digests_kernel(
    const uint8_t* __restrict__ k_idx_fp8, const float* __restrict__ k_idx_scale,
    NcDsaBlockDigest* __restrict__ digests, int32_t b_start, int32_t d_idx) {
    __shared__ uint8_t sh_k8[kDsaBlkSize * kDsaMaxDim];
    __shared__ float sh_ksc[kDsaBlkSize], sh_mu[kDsaMaxDim], sh_rmax[2];
    __shared__ int32_t sh_bad;
    const int32_t b = b_start + static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
    const int64_t t0 = static_cast<int64_t>(b) * kDsaBlkSize;
    if (tid == 0) sh_bad = 0;
    if (tid < kDsaBlkSize) { const float sc = nc_load_scale_safe(k_idx_scale, t0 + tid); sh_ksc[tid] = sc; if (!isfinite(sc)) atomicOr(&sh_bad, 1); }
    if (d_idx == kDsaMaxDim && nc_is_aligned16(k_idx_fp8)) {
        const uint4* src = reinterpret_cast<const uint4*>(k_idx_fp8 + t0 * kDsaMaxDim); uint4* dst = reinterpret_cast<uint4*>(sh_k8);
        for (int32_t i = tid; i < (kDsaBlkSize * kDsaMaxDim) / 16; i += 128) dst[i] = __ldg(src + i);
    } else {
        for (int32_t i = tid; i < kDsaBlkSize * d_idx; i += 128) { const int32_t j = i / d_idx, d = i - j * d_idx; sh_k8[j * kDsaMaxDim + d] = k_idx_fp8[(t0 + j) * d_idx + d]; }
    }
    __syncthreads();
    NcDsaBlockDigest& dig = digests[b];
    if (tid < d_idx) {
        float sum = 0.0f, mn = INFINITY, mx = -INFINITY; int32_t bad = 0;
        for (int32_t j = 0; j < kDsaBlkSize; ++j) {
            const float kv = sh_ksc[j] * nc_e4m3fn_to_f32_sw(sh_k8[j * kDsaMaxDim + tid]);
            if (!isfinite(kv) || fabsf(kv) > 65504.0f) { bad = 1; break; }
            sum += kv; mn = fminf(mn, kv); mx = fmaxf(mx, kv);
        }
        if (bad) { atomicOr(&sh_bad, 1); sh_mu[tid] = 0.0f; dig.k_mean[tid] = dig.k_min[tid] = dig.k_max[tid] = __float2half_rn(0.0f); }
        else {
            const __half h_mu = __float2half_rn(sum * (1.0f / static_cast<float>(kDsaBlkSize))); const float mu_f = __half2float(h_mu);
            sh_mu[tid] = mu_f; dig.k_mean[tid] = h_mu; dig.k_min[tid] = nc_f32_to_f16_rd(mn); dig.k_max[tid] = nc_f32_to_f16_ru(mx);
            if (!isfinite(mu_f)) atomicOr(&sh_bad, 1);
        }
    }
    __syncthreads();
    float dist_sq = 0.0f;
    if (tid < kDsaBlkSize && sh_bad == 0) {
        const float sc = sh_ksc[tid]; const uint8_t* row = sh_k8 + tid * kDsaMaxDim;
        for (int32_t d = 0; d < d_idx; ++d) { const float diff = sc * nc_e4m3fn_to_f32_sw(row[d]) - sh_mu[d]; dist_sq = fmaf(diff, diff, dist_sq); }
    }
    const float wmax = nc_warp_max(dist_sq);
    if ((tid & 31) == 0 && (tid >> 5) < 2) sh_rmax[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0) {
        const float r_sq = fmaxf(sh_rmax[0], sh_rmax[1]); const bool ok = (sh_bad == 0) && isfinite(r_sq) && (r_sq >= 0.0f);
        dig.r_block = ok ? (sqrtf(r_sq) * (1.0f + 16.0f * FLT_EPSILON) + 1e-30f) : INFINITY;
        dig.flags = kDsaBlkValid | (ok ? 0u : kDsaBlkUnprunable); dig.dim = d_idx; dig.count = kDsaBlkSize;
    }
}

bool nc_fp8_digest_prepare_for_topk(const void* k_idx_fp8, const float* k_idx_scale, int32_t d_idx, int32_t kv_len,
                                    cudaStream_t cu_stream, NcDsaBlockDigest** out_digests, int32_t* out_built_blocks) {
    if (!out_digests || !out_built_blocks || kv_len <= kDsaPruneMinKvLen || d_idx <= 0 || d_idx > kDsaMaxDim) return false;
    const int32_t need_blocks = kv_len >> kDsaBlkShift; if (need_blocks <= 0) return false;
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) { (void)cudaGetLastError(); return false; }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    NcFp8DigestTable& tbl = nc_fp8_digest_table(dev_id);
    std::lock_guard<std::mutex> lock(tbl.mu);
    NcFp8DigestEntry* found = nullptr;
    for (int32_t i = 0; i < NC_FP8_DIGEST_SLOTS; ++i) {
        NcFp8DigestEntry& e = tbl.slots[i];
        if (e.k_idx_fp8 == k_idx_fp8 && e.k_idx_scale == k_idx_scale && e.d_idx == d_idx) { found = &e; break; }
    }
    if (!found || found->dpos_dirty || found->valid_pos < kv_len) return false;
    found->last_use = ++tbl.tick;
    if (found->cap_blocks < need_blocks || !found->d_digests) {
        if (capturing) return false;
        const int32_t new_cap = (need_blocks < 256) ? 256 : (need_blocks + (need_blocks >> 2));
        if (static_cast<size_t>(new_cap) > SIZE_MAX / sizeof(NcDsaBlockDigest)) return false;
        NcDsaBlockDigest* p = nullptr;
        if (cudaMalloc(&p, static_cast<size_t>(new_cap) * sizeof(NcDsaBlockDigest)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (found->d_digests) {
            if (cudaDeviceSynchronize() != cudaSuccess) { (void)cudaGetLastError(); (void)cudaFree(p); return false; }
            if (found->pinned_by_graph) tbl.retired = new NcFp8DigestTable::RetiredNode{found->d_digests, tbl.retired};
            else if (cudaFree(found->d_digests) != cudaSuccess) (void)cudaGetLastError();
            found->pinned_by_graph = false;
        }
        found->d_digests = p; found->cap_blocks = new_cap; found->built_blocks = 0;
    }
    if (found->built_blocks < need_blocks) {
        if (capturing) return false;
        nc_fp8_build_block_digests_kernel<<<dim3(static_cast<uint32_t>(need_blocks - found->built_blocks), 1, 1), dim3(128, 1, 1), 0, cu_stream>>>(
            reinterpret_cast<const uint8_t*>(k_idx_fp8), k_idx_scale, found->d_digests, found->built_blocks, d_idx);
        if (cudaGetLastError() != cudaSuccess) return false;
        found->built_blocks = need_blocks;
    }
    if (capturing) found->pinned_by_graph = true;
    *out_digests = found->d_digests; *out_built_blocks = found->built_blocks;
    return true;
}

__global__ __launch_bounds__(256, 2) void nc_fp8_prune_seed_score_k(
    const __half* __restrict__ q_idx, const uint8_t* __restrict__ k_idx_fp8, const float* __restrict__ k_idx_scale,
    const __half* __restrict__ w_idx, float* __restrict__ scores, NcFp8RadixState* __restrict__ states,
    NcFp8PruneState* __restrict__ pstates, int32_t* __restrict__ surv_blocks, uint32_t* __restrict__ surv_bits,
    int32_t kv_len, int32_t q_pos_offset, int32_t h_idx, int32_t d_idx, int32_t topk, int32_t max_blocks) {
    __shared__ uint32_t sh_hist[256], sh_hist0[NC_FP8_RADIX_BINS0], sh_pfx, sh_pmask;
    __shared__ int32_t sh_need_k, sh_nonfin;
    const int32_t r = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
    const int32_t vlen = nc_fp8_vlen(r, kv_len, q_pos_offset); if (vlen <= topk) return;
    const int32_t num_all = (vlen + kDsaBlkSize - 1) >> kDsaBlkShift, num_words = (num_all + 31) >> 5;
    const int32_t seed_blk_lo = (vlen - topk) >> kDsaBlkShift, seed_start = seed_blk_lo << kDsaBlkShift;
    const int32_t seed_n = vlen - seed_start, num_seed_blks = num_all - seed_blk_lo, max_words = (max_blocks + 31) >> 5;
    for (int32_t i = tid; i < NC_FP8_RADIX_BINS0; i += 256) sh_hist0[i] = 0u;
    if (tid == 0) { sh_pfx = 0u; sh_pmask = 0u; sh_need_k = topk; sh_nonfin = 0; }
    int32_t* row_sb = surv_blocks + static_cast<int64_t>(r) * max_blocks;
    uint32_t* row_sw = surv_bits + static_cast<int64_t>(r) * max_words;
    for (int32_t i = tid; i < num_seed_blks; i += 256) row_sb[i] = seed_blk_lo + i;
    for (int32_t w = tid; w < num_words; w += 256) {
        const int32_t b0 = w << 5; uint32_t mask = 0u;
        if (b0 + 32 > seed_blk_lo && b0 < num_all) {
            const int32_t lo = (seed_blk_lo > b0) ? (seed_blk_lo - b0) : 0, hi = (num_all < b0 + 32) ? (num_all - b0) : 32;
            mask = ((hi == 32) ? 0xFFFFFFFFu : ((1u << hi) - 1u)) & ~((lo == 0) ? 0u : ((1u << lo) - 1u));
        }
        row_sw[w] = mask;
    }
    __syncthreads();
    const __half* qr = q_idx + static_cast<int64_t>(r) * h_idx * d_idx;
    const __half* wr = w_idx + static_cast<int64_t>(r) * h_idx;
    float* sr = scores + static_cast<int64_t>(r) * kv_len;
    const float w_scale = (d_idx > 0 && h_idx > 0) ? rsqrtf(static_cast<float>(d_idx * h_idx)) : 0.0f;
    const bool vec16 = (h_idx > 0) && ((d_idx & 15) == 0) && nc_is_aligned16(qr) && nc_is_aligned16(k_idx_fp8);
    int32_t local_nf = 0; uint32_t local_min_ord = 0xffffffffu;
    if (d_idx == 128 && h_idx <= 4 && nc_is_aligned16(qr) && nc_is_aligned16(k_idx_fp8)) {
        const int32_t grp = tid >> 4, lane16 = tid & 15;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        const uint4 q0 = (0 < h_idx) ? __ldg(reinterpret_cast<const uint4*>(qr + 0 * 128) + lane16) : z4;
        const uint4 q1 = (1 < h_idx) ? __ldg(reinterpret_cast<const uint4*>(qr + 1 * 128) + lane16) : z4;
        const uint4 q2 = (2 < h_idx) ? __ldg(reinterpret_cast<const uint4*>(qr + 2 * 128) + lane16) : z4;
        const uint4 q3 = (3 < h_idx) ? __ldg(reinterpret_cast<const uint4*>(qr + 3 * 128) + lane16) : z4;
        const float w0 = (0 < h_idx) ? (__half2float(__ldg(wr + 0)) * w_scale) : 0.0f, w1 = (1 < h_idx) ? (__half2float(__ldg(wr + 1)) * w_scale) : 0.0f;
        const float w2 = (2 < h_idx) ? (__half2float(__ldg(wr + 2)) * w_scale) : 0.0f, w3 = (3 < h_idx) ? (__half2float(__ldg(wr + 3)) * w_scale) : 0.0f;
        const uint2* k_u2 = reinterpret_cast<const uint2*>(k_idx_fp8);
        auto hsum16 = [](float v) { v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 2); return v + __shfl_xor_sync(0xffffffffu, v, 1); };
        for (int32_t j_base = seed_start; j_base < vlen; j_base += 16) {
            const int32_t j = j_base + grp; const bool in_b = (j < vlen);
            const uint4 kh = in_b ? es_nc_dsa_fp8::nc_e4m3x8_to_f16x8_u4(__ldg(k_u2 + static_cast<int64_t>(j) * 16 + lane16)) : z4;
            const float d0 = hsum16(in_b ? nc_dot8_f16_u4(q0, kh) : 0.0f), d1 = hsum16(in_b ? nc_dot8_f16_u4(q1, kh) : 0.0f);
            const float d2 = hsum16(in_b ? nc_dot8_f16_u4(q2, kh) : 0.0f), d3 = hsum16(in_b ? nc_dot8_f16_u4(q3, kh) : 0.0f);
            const bool emit = in_b && (lane16 == 0); uint32_t bin = 0u;
            if (emit) {
                const float s = (w0 * fmaxf(0.0f, d0) + w1 * fmaxf(0.0f, d1) + w2 * fmaxf(0.0f, d2) + w3 * fmaxf(0.0f, d3)) * nc_load_scale_safe(k_idx_scale, j);
                sr[j] = s; if (!isfinite(s)) ++local_nf;
                const uint32_t ord = nc_fp8_float_to_ord(s); if (ord < local_min_ord) local_min_ord = ord;
                bin = ord >> 20;
            }
            nc_fp8_hist_add(sh_hist0, bin, emit);
        }
    } else if (d_idx == 128 && nc_is_aligned16(qr) && nc_is_aligned16(k_idx_fp8)) {
        const int32_t grp = tid >> 4, lane16 = tid & 15;
        const uint4* q_u4 = reinterpret_cast<const uint4*>(qr); const uint2* k_u2 = reinterpret_cast<const uint2*>(k_idx_fp8);
        auto hsum16 = [](float v) { v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 2); return v + __shfl_xor_sync(0xffffffffu, v, 1); };
        for (int32_t j_base = seed_start; j_base < vlen; j_base += 16) {
            const int32_t j = j_base + grp; const bool in_b = (j < vlen);
            const uint4 kh = in_b ? es_nc_dsa_fp8::nc_e4m3x8_to_f16x8_u4(__ldg(k_u2 + static_cast<int64_t>(j) * 16 + lane16)) : make_uint4(0u, 0u, 0u, 0u);
            float sc_acc = 0.0f;
            for (int32_t h = 0; h < h_idx; ++h) {
                const float d = hsum16(in_b ? nc_dot8_f16_u4(__ldg(q_u4 + h * 16 + lane16), kh) : 0.0f);
                sc_acc += (__half2float(__ldg(wr + h)) * w_scale) * fmaxf(0.0f, d);
            }
            const bool emit = in_b && (lane16 == 0); uint32_t bin = 0u;
            if (emit) {
                const float s = sc_acc * nc_load_scale_safe(k_idx_scale, j);
                sr[j] = s; if (!isfinite(s)) ++local_nf;
                const uint32_t ord = nc_fp8_float_to_ord(s); if (ord < local_min_ord) local_min_ord = ord;
                bin = ord >> 20;
            }
            nc_fp8_hist_add(sh_hist0, bin, emit);
        }
    } else {
        for (int32_t j_base = seed_start; j_base < vlen; j_base += 256) {
            const int32_t j = j_base + tid; const bool in_b = (j < vlen); uint32_t bin = 0u;
            if (in_b) {
                const float s = nc_fp8_score_one_token(k_idx_fp8 + static_cast<int64_t>(j) * d_idx, nc_load_scale_safe(k_idx_scale, j), qr, wr, w_scale, h_idx, d_idx, vec16);
                sr[j] = s; if (!isfinite(s)) ++local_nf;
                const uint32_t ord = nc_fp8_float_to_ord(s); if (ord < local_min_ord) local_min_ord = ord;
                bin = ord >> 20;
            }
            nc_fp8_hist_add(sh_hist0, bin, in_b);
        }
    }
    if (local_nf) atomicAdd(&sh_nonfin, local_nf);
    __syncthreads();
    uint32_t* h0 = states[r].hist0;
    for (int32_t i = tid; i < NC_FP8_RADIX_BINS0; i += 256) { const uint32_t c = sh_hist0[i]; if (c) atomicAdd(&h0[i], c); }
    if (seed_n == topk) {
        // When seed_n == topk (e.g., 384K/2048), tau_k is the exact minimum finite seed score (0 extra global reads).
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) { const uint32_t o = __shfl_xor_sync(0xffffffffu, local_min_ord, off); if (o < local_min_ord) local_min_ord = o; }
        if ((tid & 31) == 0) sh_hist[tid >> 5] = local_min_ord;
        __syncthreads();
        if (tid == 0) {
            uint32_t tau_ord = sh_hist[0];
            #pragma unroll
            for (int32_t w = 1; w < 8; ++w) if (sh_hist[w] < tau_ord) tau_ord = sh_hist[w];
            const bool can_p = (sh_nonfin == 0) && (tau_ord != 0u);
            const float tau_k = can_p ? nc_fp8_ord_to_float(tau_ord) : -INFINITY;
            const bool ok_f = can_p && isfinite(tau_k);
            pstates[r] = {ok_f ? tau_k : -INFINITY, ok_f ? tau_ord : 0u, ok_f ? 0 : 1, num_seed_blks, num_seed_blks, num_all, num_words, 0};
        }
        return;
    }
    #pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t shift = 24 - pass * 8; sh_hist[tid] = 0u; __syncthreads();
        const uint32_t pfx = sh_pfx, mask = sh_pmask;
        for (int32_t j_base = seed_start; j_base < vlen; j_base += 256) {
            const int32_t j = j_base + tid; const bool in_b = (j < vlen); uint32_t k = 0u;
            if (in_b) k = nc_fp8_float_to_ord(sr[j]);
            nc_fp8_hist_add(sh_hist, (k >> shift) & 0xFFu, in_b && ((k & mask) == pfx));
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = sh_need_k; uint32_t ch = 0u;
            for (int32_t b = 255; b >= 0; --b) { if (static_cast<uint32_t>(rem) <= sh_hist[b]) { ch = static_cast<uint32_t>(b); break; } rem -= static_cast<int32_t>(sh_hist[b]); }
            sh_pfx = pfx | (ch << shift); sh_pmask = mask | (0xFFu << shift); sh_need_k = rem;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const uint32_t tau_ord = sh_pfx;
        const bool can_p = (seed_n - sh_nonfin >= topk) && (tau_ord != 0u);
        const float tau_k = can_p ? nc_fp8_ord_to_float(tau_ord) : -INFINITY;
        const bool ok_f = can_p && isfinite(tau_k);
        pstates[r] = {ok_f ? tau_k : -INFINITY, ok_f ? tau_ord : 0u, ok_f ? 0 : 1, num_seed_blks, num_seed_blks, num_all, num_words, 0};
    }
}

__global__ __launch_bounds__(256, 4) void nc_fp8_prune_blocks_k(
    const __half* __restrict__ q_idx, const __half* __restrict__ w_idx,
    const NcDsaBlockDigest* __restrict__ digests, int32_t built_blocks,
    NcFp8PruneState* __restrict__ pstates, int32_t* __restrict__ surv_blocks, uint32_t* __restrict__ surv_bits,
    int32_t kv_len, int32_t q_pos_offset, int32_t h_idx, int32_t d_idx, int32_t topk, int32_t max_blocks) {
    alignas(16) __shared__ __half sh_q[NC_FP8_MAX_H_IDX][kDsaMaxDim];
    __shared__ float sh_w[NC_FP8_MAX_H_IDX], sh_qn[NC_FP8_MAX_H_IDX]; __shared__ int32_t sh_force_keep;
    const int32_t r = static_cast<int32_t>(blockIdx.y), vlen = nc_fp8_vlen(r, kv_len, q_pos_offset);
    if (vlen <= topk) return;
    const int32_t seed_blk_lo = (vlen - topk) >> kDsaBlkShift; if (seed_blk_lo <= 0) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31, max_words = (max_blocks + 31) >> 5;
    NcFp8PruneState* pst = &pstates[r];
    if (pst->disable_prune != 0) return;  // Rebase x Convoy bailout: direct linear scan downstream.
    const int32_t surv_thresh = (pst->num_all_blocks * 3) >> 2;
    if (tid == 0) sh_force_keep = 0;
    const float w_scale = (d_idx > 0 && h_idx > 0) ? rsqrtf(static_cast<float>(d_idx * h_idx)) : 0.0f;
    const __half* qr = q_idx + static_cast<int64_t>(r) * h_idx * d_idx;
    const __half* wr = w_idx + static_cast<int64_t>(r) * h_idx;
    for (int32_t i = tid; i < h_idx * d_idx; i += 256) { const int32_t h = i / d_idx, d = i - h * d_idx; const __half qh = qr[i]; sh_q[h][d] = qh; if (!isfinite(__half2float(qh))) atomicOr(&sh_force_keep, 1); }
    if (tid < h_idx) { const float wt = __half2float(wr[tid]) * w_scale; sh_w[tid] = wt; if (!isfinite(wt)) atomicOr(&sh_force_keep, 1); }
    __syncthreads();
    for (int32_t h = warp; h < h_idx; h += 8) {
        float ns = 0.0f; for (int32_t d = lane; d < d_idx; d += 32) { const float qv = __half2float(sh_q[h][d]); ns = fmaf(qv, qv, ns); }
        ns = es_nc_gdp_dsa::nc_warp_sum(ns);
        if (lane == 0) { const float qn = sqrtf(ns); sh_qn[h] = qn; if (!isfinite(qn)) atomicOr(&sh_force_keep, 1); }
    }
    __syncthreads();
    const bool force_keep = (sh_force_keep != 0); const float tau_k = pst->tau_k;
    int32_t* row_sb = surv_blocks + static_cast<int64_t>(r) * max_blocks;
    uint32_t* row_sw = surv_bits + static_cast<int64_t>(r) * max_words;
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) * 8, global_warp = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    for (int32_t b = global_warp; b < seed_blk_lo; b += total_warps) {
        if (pst->disable_prune != 0) return;  // Early bailout once survivors exceed 75%.
        bool keep = force_keep || (b >= built_blocks);
        if (!keep) {
            const NcDsaBlockDigest& dig = digests[b]; const float r_blk = dig.r_block;
            if ((dig.flags & kDsaBlkValid) == 0u || (dig.flags & kDsaBlkUnprunable) != 0u || dig.dim != d_idx || dig.count != kDsaBlkSize || !isfinite(r_blk) || r_blk < 0.0f) keep = true;
            else {
                float ub_sum = 0.0f, eps_sum = 0.0f;
                if (d_idx == 128) {
                    const float2 mn0 = __half22float2(*reinterpret_cast<const __half2*>(dig.k_min + lane * 2));
                    const float2 mn1 = __half22float2(*reinterpret_cast<const __half2*>(dig.k_min + 64 + lane * 2));
                    const float2 mx0 = __half22float2(*reinterpret_cast<const __half2*>(dig.k_max + lane * 2));
                    const float2 mx1 = __half22float2(*reinterpret_cast<const __half2*>(dig.k_max + 64 + lane * 2));
                    const float2 mu0 = __half22float2(*reinterpret_cast<const __half2*>(dig.k_mean + lane * 2));
                    const float2 mu1 = __half22float2(*reinterpret_cast<const __half2*>(dig.k_mean + 64 + lane * 2));
                    const float am0 = fmaxf(fabsf(mn0.x), fabsf(mx0.x)), am1 = fmaxf(fabsf(mn0.y), fabsf(mx0.y));
                    const float am2 = fmaxf(fabsf(mn1.x), fabsf(mx1.x)), am3 = fmaxf(fabsf(mn1.y), fabsf(mx1.y));
                    for (int32_t h = 0; h < h_idx; ++h) {
                        const float wh = sh_w[h];
                        const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&sh_q[h][lane * 2]));
                        const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&sh_q[h][64 + lane * 2]));
                        const float bu = ((q0.x >= 0.0f) ? q0.x * mx0.x : q0.x * mn0.x) + ((q0.y >= 0.0f) ? q0.y * mx0.y : q0.y * mn0.y)
                                       + ((q1.x >= 0.0f) ? q1.x * mx1.x : q1.x * mn1.x) + ((q1.y >= 0.0f) ? q1.y * mx1.y : q1.y * mn1.y);
                        const float bl = (wh < 0.0f) ? (((q0.x >= 0.0f) ? q0.x * mn0.x : q0.x * mx0.x) + ((q0.y >= 0.0f) ? q0.y * mn0.y : q0.y * mx0.y)
                                                      + ((q1.x >= 0.0f) ? q1.x * mn1.x : q1.x * mx1.x) + ((q1.y >= 0.0f) ? q1.y * mn1.y : q1.y * mx1.y)) : 0.0f;
                        const float ab = fabsf(q0.x) * am0 + fabsf(q0.y) * am1 + fabsf(q1.x) * am2 + fabsf(q1.y) * am3;
                        const float cm = fmaf(q0.x, mu0.x, fmaf(q0.y, mu0.y, fmaf(q1.x, mu1.x, q1.y * mu1.y)));
                        const NcDsaHeadDotBound hb = nc_dsa_finalize_head_bound(
                            (wh < 0.0f) ? es_nc_gdp_dsa::nc_warp_sum(bl) : 0.0f, es_nc_gdp_dsa::nc_warp_sum(bu),
                            es_nc_gdp_dsa::nc_warp_sum(ab), es_nc_gdp_dsa::nc_warp_sum(cm), sh_qn[h] * r_blk);
                        ub_sum += nc_dsa_block_weighted_ub(wh, hb.lb_dot, hb.ub_dot);
                        eps_sum += fabsf(wh) * ((wh >= 0.0f) ? fmaxf(0.0f, hb.ub_dot) : fmaxf(fmaxf(0.0f, hb.ub_dot), fmaxf(0.0f, hb.lb_dot)));
                    }
                } else {
                    for (int32_t h = 0; h < h_idx; ++h) {
                        const float wh = sh_w[h]; float bl = 0.0f, bu = 0.0f, ab = 0.0f, cm = 0.0f;
                        for (int32_t d = lane; d < d_idx; d += 32) {
                            const float qv = __half2float(sh_q[h][d]), kmn = __half2float(dig.k_min[d]), kmx = __half2float(dig.k_max[d]), kmu = __half2float(dig.k_mean[d]);
                            bu += (qv >= 0.0f) ? qv * kmx : qv * kmn; if (wh < 0.0f) bl += (qv >= 0.0f) ? qv * kmn : qv * kmx;
                            ab += fabsf(qv) * fmaxf(fabsf(kmn), fabsf(kmx)); cm = fmaf(qv, kmu, cm);
                        }
                        const NcDsaHeadDotBound hb = nc_dsa_finalize_head_bound(
                            (wh < 0.0f) ? es_nc_gdp_dsa::nc_warp_sum(bl) : 0.0f, es_nc_gdp_dsa::nc_warp_sum(bu),
                            es_nc_gdp_dsa::nc_warp_sum(ab), es_nc_gdp_dsa::nc_warp_sum(cm), sh_qn[h] * r_blk);
                        ub_sum += nc_dsa_block_weighted_ub(wh, hb.lb_dot, hb.ub_dot);
                        eps_sum += fabsf(wh) * ((wh >= 0.0f) ? fmaxf(0.0f, hb.ub_dot) : fmaxf(fmaxf(0.0f, hb.ub_dot), fmaxf(0.0f, hb.lb_dot)));
                    }
                }
                keep = !((ub_sum + 64.0f * FLT_EPSILON * eps_sum + 1e-30f) < tau_k);
            }
        }
        if (keep && lane == 0) {
            const int32_t pos = atomicAdd(&pst->surv_count, 1); row_sb[pos] = b; atomicOr(&row_sw[b >> 5], 1u << (b & 31));
            if (pos + 1 > surv_thresh) atomicExch(&pst->disable_prune, 1);
        }
    }
}

template <int32_t MODE>
__global__ __launch_bounds__(256, 4) void nc_fp8_score_pruned_k(
    const __half* __restrict__ q_idx, const uint8_t* __restrict__ k_idx_fp8, const float* __restrict__ k_idx_scale,
    const __half* __restrict__ w_idx, float* __restrict__ scores, NcFp8RadixState* __restrict__ states,
    const NcFp8PruneState* __restrict__ pstates, const int32_t* __restrict__ surv_blocks,
    int32_t kv_len, int32_t q_pos_offset, int32_t h_idx, int32_t d_idx, int32_t topk, int32_t max_blocks) {
    const int32_t r = static_cast<int32_t>(blockIdx.y), vlen = nc_fp8_vlen(r, kv_len, q_pos_offset);
    if (vlen <= topk) return;
    const NcFp8PruneState pst = pstates[r];
    const bool low_prune = (pst.disable_prune != 0) || (pst.surv_count * 4 > pst.num_all_blocks * 3);
    const int32_t seed_blk_lo = (vlen - topk) >> kDsaBlkShift, seed_start = seed_blk_lo << kDsaBlkShift;
    const int32_t si_start = low_prune ? 0 : pst.seed_block_offset, si_end = low_prune ? seed_blk_lo : pst.surv_count;
    if (si_start >= si_end) return;
    __shared__ uint32_t smem_hist0[NC_FP8_RADIX_BINS0];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = tid; i < NC_FP8_RADIX_BINS0; i += 256) smem_hist0[i] = 0u;
    __syncthreads();
    const __half* qr = q_idx + static_cast<int64_t>(r) * h_idx * d_idx;
    const __half* wr = w_idx + static_cast<int64_t>(r) * h_idx;
    float* sr = scores + static_cast<int64_t>(r) * kv_len;
    const int32_t* row_sb = surv_blocks + static_cast<int64_t>(r) * max_blocks;
    const float w_scale = (d_idx > 0 && h_idx > 0) ? rsqrtf(static_cast<float>(d_idx * h_idx)) : 0.0f;
    if constexpr (MODE == 0) {
        const int32_t group = tid >> 4, lane16 = tid & 15;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        const uint4 q0 = (0 < h_idx) ? __ldg(reinterpret_cast<const uint4*>(qr + 0 * 128) + lane16) : z4;
        const uint4 q1 = (1 < h_idx) ? __ldg(reinterpret_cast<const uint4*>(qr + 1 * 128) + lane16) : z4;
        const uint4 q2 = (2 < h_idx) ? __ldg(reinterpret_cast<const uint4*>(qr + 2 * 128) + lane16) : z4;
        const uint4 q3 = (3 < h_idx) ? __ldg(reinterpret_cast<const uint4*>(qr + 3 * 128) + lane16) : z4;
        const float w0 = (0 < h_idx) ? (__half2float(__ldg(wr + 0)) * w_scale) : 0.0f, w1 = (1 < h_idx) ? (__half2float(__ldg(wr + 1)) * w_scale) : 0.0f;
        const float w2 = (2 < h_idx) ? (__half2float(__ldg(wr + 2)) * w_scale) : 0.0f, w3 = (3 < h_idx) ? (__half2float(__ldg(wr + 3)) * w_scale) : 0.0f;
        const uint2* k_u2 = reinterpret_cast<const uint2*>(k_idx_fp8);
        auto hsum16 = [](float v) { v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 2); return v + __shfl_xor_sync(0xffffffffu, v, 1); };
        for (int32_t si = si_start + static_cast<int32_t>(blockIdx.x); si < si_end; si += static_cast<int32_t>(gridDim.x)) {
            const int32_t j0 = (low_prune ? si : row_sb[si]) << kDsaBlkShift;
            for (int32_t off = 0; off < kDsaBlkSize; off += 16) {
                const int32_t j = j0 + off + group;
                const uint4 kh_u4 = es_nc_dsa_fp8::nc_e4m3x8_to_f16x8_u4(__ldg(k_u2 + static_cast<int64_t>(j) * 16 + lane16));
                const float d0 = hsum16(nc_dot8_f16_u4(q0, kh_u4)), d1 = hsum16(nc_dot8_f16_u4(q1, kh_u4));
                const float d2 = hsum16(nc_dot8_f16_u4(q2, kh_u4)), d3 = hsum16(nc_dot8_f16_u4(q3, kh_u4));
                uint32_t bin = 0u;
                if (lane16 == 0) { const float s = (w0 * fmaxf(0.0f, d0) + w1 * fmaxf(0.0f, d1) + w2 * fmaxf(0.0f, d2) + w3 * fmaxf(0.0f, d3)) * nc_load_scale_safe(k_idx_scale, j); sr[j] = s; bin = nc_fp8_float_to_ord(s) >> 20; }
                nc_fp8_hist_add(smem_hist0, bin, lane16 == 0);
            }
        }
    } else if constexpr (MODE == 1) {
        const int32_t group = tid >> 3, lane8 = tid & 7;
        for (int32_t si = si_start + static_cast<int32_t>(blockIdx.x); si < si_end; si += static_cast<int32_t>(gridDim.x)) {
            const int32_t j0 = (low_prune ? si : row_sb[si]) << kDsaBlkShift;
            for (int32_t off = 0; off < kDsaBlkSize; off += 32) {
                const int32_t j = j0 + off + group; uint4 h_lo, h_hi;
                nc_e4m3x16_to_f16x16_u4(__ldg(reinterpret_cast<const uint4*>(k_idx_fp8 + static_cast<int64_t>(j) * 128) + lane8), h_lo, h_hi);
                float score = 0.0f;
                for (int32_t h = 0; h < h_idx; ++h) { const uint4* q = reinterpret_cast<const uint4*>(qr + h * 128) + lane8 * 2; score += (__half2float(__ldg(wr + h)) * w_scale) * fmaxf(0.0f, nc_fp8_subwarp8_sum(nc_dot8_f16_u4(h_lo, __ldg(q)) + nc_dot8_f16_u4(h_hi, __ldg(q + 1)))); }
                uint32_t bin = 0u;
                if (lane8 == 0) { const float s = score * nc_load_scale_safe(k_idx_scale, j); sr[j] = s; bin = nc_fp8_float_to_ord(s) >> 20; }
                nc_fp8_hist_add(smem_hist0, bin, lane8 == 0);
            }
        }
    } else {
        const bool vec16_ok = (h_idx > 0) && ((d_idx & 15) == 0) && nc_is_aligned16(qr) && nc_is_aligned16(k_idx_fp8);
        for (int32_t si = si_start + static_cast<int32_t>(blockIdx.x); si < si_end; si += static_cast<int32_t>(gridDim.x)) {
            const bool emit = (tid < kDsaBlkSize); uint32_t bin = 0u;
            if (emit) {
                const int32_t j = ((low_prune ? si : row_sb[si]) << kDsaBlkShift) + tid;
                const float s = nc_fp8_score_one_token(k_idx_fp8 + static_cast<int64_t>(j) * d_idx, nc_load_scale_safe(k_idx_scale, j), qr, wr, w_scale, h_idx, d_idx, vec16_ok);
                sr[j] = s; bin = nc_fp8_float_to_ord(s) >> 20;
            }
            nc_fp8_hist_add(smem_hist0, bin, emit);
        }
    }
    (void)seed_start;
    __syncthreads();
    uint32_t* h0 = states[r].hist0;
    for (int32_t i = tid; i < NC_FP8_RADIX_BINS0; i += 256) { const uint32_t c = smem_hist0[i]; if (c) atomicAdd(&h0[i], c); }
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__global__ __launch_bounds__(256, 4) void nc_fp8_hist_pruned_k(
    const float* __restrict__ scores, NcFp8RadixState* __restrict__ states,
    const NcFp8PruneState* __restrict__ pstates, const int32_t* __restrict__ surv_blocks,
    int32_t kv_len, int32_t q_pos_offset, int32_t topk, int32_t max_blocks) {
    const int32_t r = static_cast<int32_t>(blockIdx.y), vlen = nc_fp8_vlen(r, kv_len, q_pos_offset);
    if (vlen <= topk) return;
    const NcFp8PruneState pst = pstates[r];
    if (pst.disable_prune != 0 || pst.surv_count * 4 > pst.num_all_blocks * 3) { nc_fp8_radix_hist_f32_impl<PASS, NUM_BINS, SHIFT>(scores + static_cast<int64_t>(r) * kv_len, &states[r], vlen, topk); return; }
    __shared__ uint32_t sh[NUM_BINS];
    const int32_t tid = static_cast<int32_t>(threadIdx.x), sub = tid >> 6, bt = tid & 63;
    for (int32_t i = tid; i < NUM_BINS; i += 256) sh[i] = 0u;
    __syncthreads();
    NcFp8RadixState* st = &states[r];
    const uint32_t pfx = st->prefix, mask = st->prefix_mask, bm = static_cast<uint32_t>(NUM_BINS - 1);
    const float* sr = scores + static_cast<int64_t>(r) * kv_len;
    const int32_t* row_sb = surv_blocks + static_cast<int64_t>(r) * max_blocks;
    const int32_t n_surv = pst.surv_count;
    for (int32_t si_base = static_cast<int32_t>(blockIdx.x) * 4; si_base < n_surv; si_base += static_cast<int32_t>(gridDim.x) * 4) {
        const int32_t si = si_base + sub; bool ok = false; uint32_t k = 0u;
        if (si < n_surv) { const int32_t j = (row_sb[si] << kDsaBlkShift) + bt; if (j < vlen) { k = nc_fp8_float_to_ord(sr[j]); ok = ((k & mask) == pfx); } }
        nc_fp8_hist_add(sh, (k >> SHIFT) & bm, ok);
    }
    __syncthreads();
    uint32_t* dst = (PASS == 1) ? st->hist1 : st->hist2;
    for (int32_t i = tid; i < NUM_BINS; i += 256) if (sh[i]) atomicAdd(&dst[i], sh[i]);
}

__global__ __launch_bounds__(256, 4) void nc_fp8_gath_pruned_k(
    const float* __restrict__ scores, NcFp8RadixState* __restrict__ states,
    float* __restrict__ cand_scores, int32_t* __restrict__ cand_idx,
    const NcFp8PruneState* __restrict__ pstates, const int32_t* __restrict__ surv_blocks,
    int32_t kv_len, int32_t q_pos_offset, int32_t topk, int32_t max_blocks) {
    const int32_t r = static_cast<int32_t>(blockIdx.y), vlen = nc_fp8_vlen(r, kv_len, q_pos_offset);
    if (vlen <= topk) return;
    const NcFp8PruneState pst = pstates[r];
    if (pst.disable_prune != 0 || pst.surv_count * 4 > pst.num_all_blocks * 3) { nc_fp8_radix_gather_impl(scores + static_cast<int64_t>(r) * kv_len, &states[r], cand_scores + static_cast<int64_t>(r) * 2048, cand_idx + static_cast<int64_t>(r) * 2048, vlen, topk); return; }
    const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = tid & 31, sub = tid >> 6, bt = tid & 63;
    NcFp8RadixState* st = &states[r];
    const uint32_t tk = st->prefix; const bool tie = (st->eq_total != st->eq_needed);
    const int32_t limit = tie ? st->gt_count : topk, n_surv = pst.surv_count;
    const float* sr = scores + static_cast<int64_t>(r) * kv_len;
    float* cs = cand_scores + static_cast<int64_t>(r) * 2048; int32_t* ci = cand_idx + static_cast<int64_t>(r) * 2048;
    const int32_t* row_sb = surv_blocks + static_cast<int64_t>(r) * max_blocks;
    for (int32_t si_base = static_cast<int32_t>(blockIdx.x) * 4; si_base < n_surv; si_base += static_cast<int32_t>(gridDim.x) * 4) {
        const int32_t si = si_base + sub; float s = 0.0f; bool take = false; int32_t j = 0;
        if (si < n_surv) { j = (row_sb[si] << kDsaBlkShift) + bt; if (j < vlen) { s = sr[j]; const uint32_t k = nc_fp8_float_to_ord(s); take = tie ? (k > tk) : (k >= tk); } }
        const uint32_t wm = __ballot_sync(0xffffffffu, take);
        if (wm) {
            int32_t wb = (lane == 0) ? atomicAdd(&st->out_pos, __popc(wm)) : 0; wb = __shfl_sync(0xffffffffu, wb, 0);
            if (take) { const int32_t d = wb + __popc(wm & ((1u << lane) - 1u)); if (d < limit) { cs[d] = s; ci[d] = j; } }
        }
    }
}

__global__ __launch_bounds__(256, 2) void nc_fp8_fin_pruned_k(
    const float* __restrict__ scores, const NcFp8RadixState* __restrict__ states,
    const float* __restrict__ cand_scores, const int32_t* __restrict__ cand_idx,
    const NcFp8PruneState* __restrict__ pstates, const uint32_t* __restrict__ surv_bits,
    int32_t* __restrict__ out_topk, int32_t kv_len, int32_t q_pos_offset, int32_t topk, int32_t max_blocks) {
    __shared__ NcFp8RadixFinalizeSmem smem;
    const int32_t r = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x), vlen = nc_fp8_vlen(r, kv_len, q_pos_offset);
    int32_t* out_row = out_topk + static_cast<int64_t>(r) * topk;
    if (vlen <= topk) { for (int32_t i = tid; i < topk; i += 256) out_row[i] = (i < vlen) ? i : -1; return; }
    const NcFp8PruneState pst = pstates[r]; const bool low_prune = (pst.disable_prune != 0) || (pst.surv_count * 4 > pst.num_all_blocks * 3);
    const NcFp8RadixState* st = &states[r]; const float* sr = scores + static_cast<int64_t>(r) * kv_len;
    const float* cs = cand_scores + static_cast<int64_t>(r) * 2048; const int32_t* ci = cand_idx + static_cast<int64_t>(r) * 2048;
    const uint32_t tk = st->prefix; const int32_t eq_tot = st->eq_total, eq_need = st->eq_needed, gt = st->gt_count;
    for (int32_t i = tid; i < ((eq_tot == eq_need) ? topk : gt); i += 256) { smem.scores[i] = cs[i]; smem.idx[i] = ci[i]; }
    if (eq_tot != eq_need) {
        if (tid == 0) smem.eq_rem = eq_need; __syncthreads();
        const int32_t num_all = pst.num_all_blocks, max_words = (max_blocks + 31) >> 5, lane = tid & 31, warp = tid >> 5;
        const uint32_t* row_sw = surv_bits + static_cast<int64_t>(r) * max_words;
        for (int32_t b = 0; b < num_all; ++b) {
            if (smem.eq_rem <= 0) break;
            if (!low_prune && (row_sw[b >> 5] & (1u << (b & 31))) == 0u) continue;
            const int32_t j = (b << kDsaBlkShift) + tid;
            const bool m = (tid < kDsaBlkSize) && (j < vlen) && (nc_fp8_float_to_ord(sr[j]) == tk);
            const uint32_t wm = __ballot_sync(0xffffffffu, m); if (lane == 0) smem.warp_eq[warp] = __popc(wm); __syncthreads();
            const int32_t rem = smem.eq_rem; if (rem <= 0) break;
            int32_t wo = 0;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) if (w < warp) wo += smem.warp_eq[w];
            const int32_t rk = wo + __popc(wm & ((1u << lane) - 1u));
            if (m && rk < rem && gt + (eq_need - rem) + rk < topk) { smem.scores[gt + (eq_need - rem) + rk] = sr[j]; smem.idx[gt + (eq_need - rem) + rk] = j; }
            __syncthreads();
            if (tid == 0) { int32_t t = 0; for (int32_t w = 0; w < 8; ++w) t += smem.warp_eq[w]; smem.eq_rem = rem - t; }
            __syncthreads();
        }
    }
    nc_fp8_bitonic_sort_topk(smem.scores, smem.idx, topk, tid);
    for (int32_t i = tid; i < topk; i += 256) out_row[i] = smem.idx[i];
}

}  // namespace

extern "C" es_status_t es_nc_dsa_kv_quant_append_fp8(
    const void* k_f16, const void* v_f16, const void* idx_k_f16,
    void* k_fp8, float* k_scale, void* v_fp8, float* v_scale, void* idx_k_fp8, float* idx_k_scale,
    int32_t rows, int32_t dst_pos, int32_t kv_heads, int32_t head_dim, int32_t idx_dim, int32_t kv_cap, es_stream_t stream) {
    if (!k_f16 || !v_f16 || !k_fp8 || !k_scale || !v_fp8 || !v_scale) return ES_ERR_INVALID_ARG;
    if (rows <= 0 || dst_pos < 0 || kv_heads <= 0 || head_dim <= 0 || idx_dim < 0 || kv_cap <= 0 || static_cast<int64_t>(dst_pos) + rows > kv_cap) return ES_ERR_INVALID_ARG;
    const int32_t has_idx = (idx_k_f16 && idx_k_fp8 && idx_k_scale && idx_dim > 0) ? 1 : 0;
    const dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>((2 * kv_heads + has_idx + 3) / 4), 1);
    nc_dsa_kv_quant_append_fp8_kernel<<<grid, dim3(128, 1, 1), 0, reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const __half*>(k_f16), reinterpret_cast<const __half*>(v_f16), reinterpret_cast<const __half*>(idx_k_f16), reinterpret_cast<uint8_t*>(k_fp8), k_scale, reinterpret_cast<uint8_t*>(v_fp8), v_scale, reinterpret_cast<uint8_t*>(idx_k_fp8), idx_k_scale, dst_pos, kv_heads, head_dim, idx_dim, has_idx);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    if (has_idx) nc_fp8_digest_on_append(idx_k_fp8, idx_k_scale, dst_pos, rows, idx_dim);
    return ES_OK;
}
extern "C" es_status_t es_nc_dsa_kv_append_batched_dpos_fp8(const void* k_f16, const void* v_f16, const void* idx_k_f16, void* const* k_fp8_ptrs, float* const* k_scale_ptrs, void* const* v_fp8_ptrs, float* const* v_scale_ptrs, void* const* idx_k_fp8_ptrs, float* const* idx_k_scale_ptrs, const int32_t* d_slot_ids, const int32_t* d_positions, int32_t batch_size, int32_t kv_heads, int32_t head_dim, int32_t idx_dim, int32_t kv_cap, es_stream_t stream) {
    if (batch_size == 0 && idx_dim > 0 && kv_heads == 0 && head_dim == 0 && kv_cap == 0 &&
        !k_f16 && !v_f16 && !idx_k_f16 && !k_fp8_ptrs && !k_scale_ptrs && !v_fp8_ptrs && !v_scale_ptrs &&
        !idx_k_fp8_ptrs && !idx_k_scale_ptrs && !d_slot_ids && !d_positions) {
        nc_fp8_digest_mark_dpos_dirty(); return ES_OK;
    }
    if (!k_f16 || !v_f16 || !k_fp8_ptrs || !k_scale_ptrs || !v_fp8_ptrs || !v_scale_ptrs || !d_slot_ids || !d_positions) return ES_ERR_INVALID_ARG;
    if (batch_size <= 0 || kv_heads <= 0 || head_dim <= 0 || idx_dim < 0 || kv_cap <= 0) return ES_ERR_INVALID_ARG;
    const int32_t has_idx = (idx_k_f16 && idx_k_fp8_ptrs && idx_k_scale_ptrs && idx_dim > 0) ? 1 : 0;
    const dim3 grid(static_cast<uint32_t>(batch_size), static_cast<uint32_t>((2 * kv_heads + has_idx + 3) / 4), 1);
    nc_dsa_kv_append_batched_dpos_fp8_kernel<<<grid, dim3(128, 1, 1), 0, reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const __half*>(k_f16), reinterpret_cast<const __half*>(v_f16), reinterpret_cast<const __half*>(idx_k_f16), k_fp8_ptrs, k_scale_ptrs, v_fp8_ptrs, v_scale_ptrs, idx_k_fp8_ptrs, idx_k_scale_ptrs, d_slot_ids, d_positions, kv_heads, head_dim, idx_dim, kv_cap, has_idx);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    if (has_idx) nc_fp8_digest_mark_dpos_dirty();
    return ES_OK;
}
extern "C" es_status_t es_nc_dsa_indexer_fp8_prewarm_scratch(int32_t max_batch_size, es_stream_t stream) {
    if (max_batch_size <= 0 || max_batch_size > 64) return ES_ERR_INVALID_ARG;
    NcFp8TopkBuffers bufs{};
    return nc_fp8_ensure_topk_scratch(max_batch_size, NC_FP8_TOPK_DPOS_MAX_SCORES, true, reinterpret_cast<cudaStream_t>(stream), &bufs) ? ES_OK : ES_ERR_CUDA;
}
extern "C" es_status_t es_nc_dsa_indexer_topk_fp8(
    const void* q_idx_f16, const void* k_idx_fp8, const float* k_idx_scale, const void* w_idx_f16,
    int32_t* out_topk, int32_t num_queries, int32_t kv_len, int32_t q_pos_offset,
    int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream) {
    if (!q_idx_f16 || !k_idx_fp8 || !k_idx_scale || !w_idx_f16 || !out_topk) return ES_ERR_INVALID_ARG;
    if (num_queries <= 0 || kv_len <= 0 || h_idx <= 0 || h_idx > NC_FP8_MAX_H_IDX || d_idx <= 0 || d_idx > 128 || topk <= 0 || topk > 2048) return ES_ERR_INVALID_ARG;
    const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const dim3 block(256, 1, 1);
    int32_t prefix_rows = 0;
    if (kv_len <= topk) prefix_rows = num_queries;
    else if (q_pos_offset >= 0 && q_pos_offset < topk) prefix_rows = (num_queries < topk - q_pos_offset) ? num_queries : (topk - q_pos_offset);
    if (prefix_rows > 0) {
        nc_fp8_fill_causal_prefix_kernel<<<dim3(prefix_rows, 1, 1), block, 0, cs>>>(out_topk, prefix_rows, kv_len, q_pos_offset, topk);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }
    const int32_t rows_hi = num_queries - prefix_rows;
    if (rows_hi <= 0) return ES_OK;
    const int32_t qo_hi = q_pos_offset + prefix_rows;
    const __half* q_hi = reinterpret_cast<const __half*>(q_idx_f16) + static_cast<int64_t>(prefix_rows) * h_idx * d_idx;
    const __half* w_hi = reinterpret_cast<const __half*>(w_idx_f16) + static_cast<int64_t>(prefix_rows) * h_idx;
    int32_t* out_hi = out_topk + static_cast<int64_t>(prefix_rows) * topk;
    NcFp8TopkBuffers bufs{};
    if (nc_fp8_ensure_topk_scratch(rows_hi, kv_len, false, cs, &bufs)) {
        if (cudaMemsetAsync(bufs.states, 0, static_cast<size_t>(rows_hi) * sizeof(NcFp8RadixState), cs) != cudaSuccess) { (void)cudaGetLastError(); return ES_ERR_CUDA; }
        const int32_t max_tiles = (kv_len + 255) / 256;
        int32_t tgt_s = (rows_hi == 1) ? NC_FP8_RADIX_MAX_CTAS : ((188 + rows_hi - 1) / rows_hi);
        if (tgt_s > NC_FP8_RADIX_MAX_CTAS) tgt_s = NC_FP8_RADIX_MAX_CTAS;
        if (tgt_s < 1) tgt_s = 1;
        const int32_t splits = (max_tiles < tgt_s) ? max_tiles : tgt_s;
        const dim3 sg(splits, rows_hi, 1), xg(rows_hi, 1, 1);

        // Lossless mixed-sign CS + Box block pruning for long-context decode/small-batch (L > 4096).
        // Automatically falls back to exact full scan when L <= 4096, rows_hi >= 16 (TC prefill),
        // or block digests are not populated.
        if (rows_hi < 16 && kv_len > kDsaPruneMinKvLen && d_idx <= kDsaMaxDim) {
            NcDsaBlockDigest* d_digests = nullptr;
            int32_t built_blocks = 0;
            const int32_t max_blocks = (kv_len + kDsaBlkSize - 1) >> kDsaBlkShift;
            NcFp8PruneBuffers pbufs{};
            if (nc_fp8_digest_prepare_for_topk(k_idx_fp8, k_idx_scale, d_idx, kv_len, cs, &d_digests, &built_blocks) &&
                nc_fp8_ensure_prune_scratch(rows_hi, max_blocks, cs, &pbufs)) {
                int32_t prune_ctas = (max_blocks + 7) / 8;
                if (prune_ctas > 188) prune_ctas = 188;
                if (prune_ctas < 1) prune_ctas = 1;
                const dim3 pg(static_cast<uint32_t>(prune_ctas), static_cast<uint32_t>(rows_hi), 1);
                nc_fp8_prune_seed_score_k<<<xg, block, 0, cs>>>(q_hi, reinterpret_cast<const uint8_t*>(k_idx_fp8), k_idx_scale, w_hi, bufs.scores, bufs.states, pbufs.states, pbufs.surv_blocks, pbufs.surv_bits, kv_len, qo_hi, h_idx, d_idx, topk, max_blocks);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                nc_fp8_prune_blocks_k<<<pg, block, 0, cs>>>(q_hi, w_hi, d_digests, built_blocks, pbufs.states, pbufs.surv_blocks, pbufs.surv_bits, kv_len, qo_hi, h_idx, d_idx, topk, max_blocks);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                const bool v16 = (d_idx == 128) && nc_is_aligned16(q_hi) && nc_is_aligned16(k_idx_fp8);
                if (v16 && h_idx <= 4) nc_fp8_score_pruned_k<0><<<sg, block, 0, cs>>>(q_hi, reinterpret_cast<const uint8_t*>(k_idx_fp8), k_idx_scale, w_hi, bufs.scores, bufs.states, pbufs.states, pbufs.surv_blocks, kv_len, qo_hi, h_idx, d_idx, topk, max_blocks);
                else if (v16) nc_fp8_score_pruned_k<1><<<sg, block, 0, cs>>>(q_hi, reinterpret_cast<const uint8_t*>(k_idx_fp8), k_idx_scale, w_hi, bufs.scores, bufs.states, pbufs.states, pbufs.surv_blocks, kv_len, qo_hi, h_idx, d_idx, topk, max_blocks);
                else nc_fp8_score_pruned_k<2><<<sg, block, 0, cs>>>(q_hi, reinterpret_cast<const uint8_t*>(k_idx_fp8), k_idx_scale, w_hi, bufs.scores, bufs.states, pbufs.states, pbufs.surv_blocks, kv_len, qo_hi, h_idx, d_idx, topk, max_blocks);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                nc_fp8_sel_k<0, NC_FP8_RADIX_BINS0, 20><<<xg, block, 0, cs>>>(bufs.states, kv_len, qo_hi, topk);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                nc_fp8_hist_pruned_k<1, NC_FP8_RADIX_BINS1, 10><<<sg, block, 0, cs>>>(bufs.scores, bufs.states, pbufs.states, pbufs.surv_blocks, kv_len, qo_hi, topk, max_blocks);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                nc_fp8_sel_k<1, NC_FP8_RADIX_BINS1, 10><<<xg, block, 0, cs>>>(bufs.states, kv_len, qo_hi, topk);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                nc_fp8_hist_pruned_k<2, NC_FP8_RADIX_BINS2, 0><<<sg, block, 0, cs>>>(bufs.scores, bufs.states, pbufs.states, pbufs.surv_blocks, kv_len, qo_hi, topk, max_blocks);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                nc_fp8_sel_k<2, NC_FP8_RADIX_BINS2, 0><<<xg, block, 0, cs>>>(bufs.states, kv_len, qo_hi, topk);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                nc_fp8_gath_pruned_k<<<sg, block, 0, cs>>>(bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx, pbufs.states, pbufs.surv_blocks, kv_len, qo_hi, topk, max_blocks);
                if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
                nc_fp8_fin_pruned_k<<<xg, block, 0, cs>>>(bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx, pbufs.states, pbufs.surv_bits, out_hi, kv_len, qo_hi, topk, max_blocks);
                return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
            }
        }

        if (rows_hi >= 16 && d_idx == 128 && nc_is_aligned16(q_hi) && nc_is_aligned16(k_idx_fp8)) {
            const uint32_t mb = (rows_hi + 15) / 16, nt = (kv_len + 31) / 32;
            const uint32_t ts = (mb >= 188u) ? 1u : (((188u + mb - 1u) / mb < nt) ? (188u + mb - 1u) / mb : nt);
            nc_fp8_idx_score_tc_kernel<<<dim3(ts ? ts : 1u, mb, 1), dim3(128, 1, 1), 0, cs>>>(q_hi, reinterpret_cast<const uint8_t*>(k_idx_fp8), k_idx_scale, w_hi, bufs.scores, bufs.states, rows_hi, kv_len, qo_hi, h_idx, topk);
        } else {
            nc_fp8_score_vec_k<<<sg, block, 0, cs>>>(q_hi, reinterpret_cast<const uint8_t*>(k_idx_fp8), k_idx_scale, w_hi, bufs.scores, bufs.states, kv_len, qo_hi, h_idx, d_idx, topk);
        }
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_sel_k<0, NC_FP8_RADIX_BINS0, 20><<<xg, block, 0, cs>>>(bufs.states, kv_len, qo_hi, topk);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_hist_k<1, NC_FP8_RADIX_BINS1, 10><<<sg, block, 0, cs>>>(bufs.scores, bufs.states, kv_len, qo_hi, topk);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_sel_k<1, NC_FP8_RADIX_BINS1, 10><<<xg, block, 0, cs>>>(bufs.states, kv_len, qo_hi, topk);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_hist_k<2, NC_FP8_RADIX_BINS2, 0><<<sg, block, 0, cs>>>(bufs.scores, bufs.states, kv_len, qo_hi, topk);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_sel_k<2, NC_FP8_RADIX_BINS2, 0><<<xg, block, 0, cs>>>(bufs.states, kv_len, qo_hi, topk);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_gath_k<<<sg, block, 0, cs>>>(bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx, kv_len, qo_hi, topk);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_fin_k<<<xg, block, 0, cs>>>(bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx, out_hi, kv_len, qo_hi, topk, splits);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }
    nc_fp8_1cta_k<<<dim3(rows_hi, 1, 1), block, 0, cs>>>(q_hi, reinterpret_cast<const uint8_t*>(k_idx_fp8), k_idx_scale, w_hi, out_hi, kv_len, qo_hi, h_idx, d_idx, topk);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_nc_dsa_indexer_topk_batched_dpos_fp8(
    const void* q_idx_f16, void* const* k_idx_fp8_ptrs, float* const* k_idx_scale_ptrs,
    const void* w_idx_f16, int32_t* out_topk, const int32_t* d_slot_ids, const int32_t* d_positions,
    int32_t batch_size, int32_t h_idx, int32_t d_idx, int32_t topk, es_stream_t stream) {
    if (!q_idx_f16 || !k_idx_fp8_ptrs || !k_idx_scale_ptrs || !w_idx_f16 || !out_topk || !d_slot_ids || !d_positions) return ES_ERR_INVALID_ARG;
    if (batch_size <= 0 || h_idx <= 0 || h_idx > NC_FP8_MAX_H_IDX || d_idx <= 0 || d_idx > 128 || topk <= 0 || topk > 2048) return ES_ERR_INVALID_ARG;
    const dim3 block(256, 1, 1);
    const cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    NcFp8TopkBuffers bufs{};
    if (nc_fp8_ensure_topk_scratch(batch_size, NC_FP8_TOPK_DPOS_MAX_SCORES, true, cs, &bufs)) {
        if (cudaMemsetAsync(bufs.states, 0, static_cast<size_t>(batch_size) * sizeof(NcFp8RadixState), cs) != cudaSuccess) { (void)cudaGetLastError(); return ES_ERR_CUDA; }
        int32_t splits = (batch_size == 1) ? NC_FP8_RADIX_MAX_CTAS : ((188 + batch_size - 1) / batch_size);
        if (splits > NC_FP8_RADIX_MAX_CTAS) splits = NC_FP8_RADIX_MAX_CTAS;
        if (splits < 8) splits = 8;
        const dim3 sg(splits, batch_size, 1), xg(1, batch_size, 1);
        const __half* qh = reinterpret_cast<const __half*>(q_idx_f16); const __half* wh = reinterpret_cast<const __half*>(w_idx_f16);
        nc_fp8_score_dpos_k<<<sg, block, 0, cs>>>(qh, k_idx_fp8_ptrs, k_idx_scale_ptrs, wh, bufs.scores, bufs.states, d_slot_ids, d_positions, h_idx, d_idx, topk, NC_FP8_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_sel_dpos_k<0, NC_FP8_RADIX_BINS0, 20><<<xg, block, 0, cs>>>(k_idx_fp8_ptrs, k_idx_scale_ptrs, bufs.states, d_slot_ids, d_positions, topk, NC_FP8_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_hist_dpos_k<1, NC_FP8_RADIX_BINS1, 10><<<sg, block, 0, cs>>>(k_idx_fp8_ptrs, k_idx_scale_ptrs, bufs.scores, bufs.states, d_slot_ids, d_positions, topk, NC_FP8_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_sel_dpos_k<1, NC_FP8_RADIX_BINS1, 10><<<xg, block, 0, cs>>>(k_idx_fp8_ptrs, k_idx_scale_ptrs, bufs.states, d_slot_ids, d_positions, topk, NC_FP8_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_hist_dpos_k<2, NC_FP8_RADIX_BINS2, 0><<<sg, block, 0, cs>>>(k_idx_fp8_ptrs, k_idx_scale_ptrs, bufs.scores, bufs.states, d_slot_ids, d_positions, topk, NC_FP8_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_sel_dpos_k<2, NC_FP8_RADIX_BINS2, 0><<<xg, block, 0, cs>>>(k_idx_fp8_ptrs, k_idx_scale_ptrs, bufs.states, d_slot_ids, d_positions, topk, NC_FP8_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_gath_dpos_k<<<sg, block, 0, cs>>>(k_idx_fp8_ptrs, k_idx_scale_ptrs, bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx, d_slot_ids, d_positions, topk, NC_FP8_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_fp8_fin_dpos_k<<<xg, block, 0, cs>>>(qh, k_idx_fp8_ptrs, k_idx_scale_ptrs, wh, bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx, out_topk, d_slot_ids, d_positions, h_idx, d_idx, topk, NC_FP8_TOPK_DPOS_MAX_SCORES, splits);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }
    nc_fp8_1cta_dpos_k<<<dim3(1, batch_size, 1), block, 0, cs>>>(reinterpret_cast<const __half*>(q_idx_f16), k_idx_fp8_ptrs, k_idx_scale_ptrs, reinterpret_cast<const __half*>(w_idx_f16), out_topk, d_slot_ids, d_positions, h_idx, d_idx, topk);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
