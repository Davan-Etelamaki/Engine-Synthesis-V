#pragma once
// FP8 DSA indexer block-pruning constants and device helpers.
// Caller must include common/es_stream_scratch.cuh at file scope before this header.
using es_nc_dsa_fp8::kDsaBlkShift;
using es_nc_dsa_fp8::kDsaBlkSize;
using es_nc_dsa_fp8::kDsaBlkUnprunable;
using es_nc_dsa_fp8::kDsaBlkValid;
using es_nc_dsa_fp8::kDsaMaxDim;
using es_nc_dsa_fp8::kDsaPruneMinKvLen;
using es_nc_dsa_fp8::nc_compute_row_scale;
using es_nc_dsa_fp8::nc_dsa_block_weighted_ub;
using es_nc_dsa_fp8::nc_dsa_finalize_head_bound;
using es_nc_dsa_fp8::nc_dot8_f16_u4;
using es_nc_dsa_fp8::nc_e4m3fn_to_f32_sw;
using es_nc_dsa_fp8::nc_e4m3x16_to_f16x16_u4;
using es_nc_dsa_fp8::nc_f16x8_absmax;
using es_nc_dsa_fp8::nc_f16x8_to_e4m3x8_scaled;
using es_nc_dsa_fp8::nc_f32_to_e4m3fn_sw;
using es_nc_dsa_fp8::nc_f32_to_f16_rd;
using es_nc_dsa_fp8::nc_f32_to_f16_ru;
using es_nc_dsa_fp8::nc_is_aligned16;
using es_nc_dsa_fp8::nc_load_scale_safe;
using es_nc_dsa_fp8::nc_warp_max;
using es_nc_dsa_fp8::NcDsaBlockDigest;
using es_nc_dsa_fp8::NcDsaHeadDotBound;
using es_nc_gdp_dsa::nc_align256;
using es_nc_gdp_dsa::nc_cp_async16;
using es_nc_gdp_dsa::nc_cp_async_commit;
using es_nc_gdp_dsa::nc_cp_async_wait_all;
using es_nc_gdp_dsa::nc_ldmatrix_x2;
using es_nc_gdp_dsa::nc_ldmatrix_x4;
using es_nc_gdp_dsa::nc_mma_m16n8k16_f32_f16;
using es_nc_gdp_dsa::nc_smem_u32addr;
using es_nc_gdp_dsa::nc_swiz128_col;

constexpr int32_t NC_FP8_TOPK_DPOS_MAX_SCORES = 524288, NC_FP8_RADIX_MAX_CTAS = 256, NC_FP8_MAX_H_IDX = 16;
// 12+10+10 radix split (shifts 20, 10, 0) cuts pass-1/2 collisions with warp-aggregated __match_any_sync histograms.
constexpr int32_t NC_FP8_RADIX_BINS0 = 4096, NC_FP8_RADIX_BINS1 = 1024, NC_FP8_RADIX_BINS2 = 1024;
constexpr size_t kDsaPrefillMaxScratchBytes = 64u * 1024u * 1024u;
constexpr size_t kDsaPrefillMinAllocBytes = kDsaPrefillMaxScratchBytes;

struct alignas(256) NcFp8RadixState {
    uint32_t hist0[NC_FP8_RADIX_BINS0], hist1[NC_FP8_RADIX_BINS1], hist2[NC_FP8_RADIX_BINS2];
    uint32_t prefix, prefix_mask;
    int32_t need_k, eq_total, gt_count, eq_needed, out_pos, eq_rem;
    int32_t cta_eq_cnt[NC_FP8_RADIX_MAX_CTAS], cta_eq_off[NC_FP8_RADIX_MAX_CTAS];
};

struct NcFp8TopkBuffers {
    float* scores = nullptr;
    NcFp8RadixState* states = nullptr;
    float* cand_scores = nullptr;
    int32_t* cand_idx = nullptr;
};

inline int32_t nc_fp8_prefill_tile_rows(int32_t kv_len) {
    if (kv_len <= 0) return 1;
    const size_t s_sz = static_cast<size_t>(kv_len);
    if (s_sz > (SIZE_MAX - 255u) / sizeof(float)) return 1;
    const size_t sc_1 = nc_align256(s_sz * sizeof(float));
    const size_t st_1 = nc_align256(sizeof(NcFp8RadixState));
    const size_t cs_1 = nc_align256(2048u * sizeof(float));
    const size_t ci_1 = nc_align256(2048u * sizeof(int32_t));
    if (sc_1 > SIZE_MAX - st_1 || sc_1 + st_1 > SIZE_MAX - cs_1 || sc_1 + st_1 + cs_1 > SIZE_MAX - ci_1) return 1;
    const size_t per_row_bytes = sc_1 + st_1 + cs_1 + ci_1;
    if (per_row_bytes == 0u || per_row_bytes >= kDsaPrefillMaxScratchBytes) return 1;
    int32_t max_chunk = static_cast<int32_t>(kDsaPrefillMaxScratchBytes / per_row_bytes);
    if (max_chunk >= 16) max_chunk &= ~15;
    return (max_chunk > 0) ? max_chunk : 1;
}

inline bool nc_fp8_ensure_topk_scratch(int32_t num_rows, int32_t score_stride, bool is_dpos,
                                       cudaStream_t cu_stream, NcFp8TopkBuffers* out) {
    if (!out || num_rows <= 0 || score_stride <= 0) return false;
    const int32_t alloc_rows = (is_dpos && num_rows < 8) ? 8 : num_rows;
    const size_t r_sz = static_cast<size_t>(alloc_rows), s_sz = static_cast<size_t>(score_stride);
    if (r_sz > ((SIZE_MAX - 255u) / sizeof(float)) / s_sz || r_sz > (SIZE_MAX - 255u) / sizeof(NcFp8RadixState) ||
        r_sz > (SIZE_MAX - 255u) / (2048u * sizeof(float))) return false;
    const size_t sc_b = nc_align256(r_sz * s_sz * sizeof(float)), st_b = nc_align256(r_sz * sizeof(NcFp8RadixState));
    const size_t cs_b = nc_align256(r_sz * 2048u * sizeof(float)), ci_b = nc_align256(r_sz * 2048u * sizeof(int32_t));
    if (sc_b > SIZE_MAX - st_b || sc_b + st_b > SIZE_MAX - cs_b || sc_b + st_b + cs_b > SIZE_MAX - ci_b) return false;
    const size_t need_bytes = sc_b + st_b + cs_b + ci_b;
    const size_t alloc_bytes = (!is_dpos && need_bytes < kDsaPrefillMinAllocBytes) ? kDsaPrefillMinAllocBytes : need_bytes;
    static std::mutex s_mu[2];
    static es_internal::EsStreamBufSlot s_slots[2][es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_ret[2][es_internal::kEsMaxDevices] = {};
    const int bucket = is_dpos ? 1 : 0;
    uint8_t* base = es_internal::es_get_stream_buf_slot<uint8_t>(
        s_slots[bucket], s_ret[bucket], s_mu[bucket], nullptr, 0u, alloc_bytes, false, cu_stream);
    if (!base) return false;
    out->scores = reinterpret_cast<float*>(base);
    base += sc_b;
    out->states = reinterpret_cast<NcFp8RadixState*>(base);
    base += st_b;
    out->cand_scores = reinterpret_cast<float*>(base);
    base += cs_b;
    out->cand_idx = reinterpret_cast<int32_t*>(base);
    return true;
}

struct alignas(256) NcFp8PruneState {
    float tau_k;
    uint32_t tau_ord;
    int32_t disable_prune;
    int32_t surv_count;
    int32_t seed_block_offset;
    int32_t num_all_blocks;
    int32_t num_words;
    int32_t pad;
};

struct NcFp8PruneBuffers {
    NcFp8PruneState* states = nullptr;
    int32_t* surv_blocks = nullptr;
    uint32_t* surv_bits = nullptr;
};

static inline bool nc_fp8_ensure_prune_scratch(
    int32_t num_rows, int32_t max_blocks, cudaStream_t cu_stream, NcFp8PruneBuffers* out)
{
    if (!out || num_rows <= 0 || max_blocks <= 0) return false;
    const size_t r_sz = static_cast<size_t>(num_rows);
    const size_t b_sz = static_cast<size_t>(max_blocks);
    const size_t w_sz = (b_sz + 31u) >> 5;
    if (r_sz > (SIZE_MAX - 255u) / sizeof(NcFp8PruneState) ||
        r_sz > ((SIZE_MAX - 255u) / sizeof(int32_t)) / b_sz ||
        r_sz > ((SIZE_MAX - 255u) / sizeof(uint32_t)) / w_sz) {
        return false;
    }
    const size_t st_b = nc_align256(r_sz * sizeof(NcFp8PruneState));
    const size_t sb_b = nc_align256(r_sz * b_sz * sizeof(int32_t));
    const size_t sw_b = nc_align256(r_sz * w_sz * sizeof(uint32_t));
    if (st_b > SIZE_MAX - sb_b || st_b + sb_b > SIZE_MAX - sw_b) return false;
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    uint8_t* base = es_internal::es_get_stream_buf_slot<uint8_t>(
        s_slots, s_ret, s_mu, nullptr, 0u, st_b + sb_b + sw_b, false, cu_stream);
    if (!base) return false;
    out->states = reinterpret_cast<NcFp8PruneState*>(base);
    base += st_b;
    out->surv_blocks = reinterpret_cast<int32_t*>(base);
    base += sb_b;
    out->surv_bits = reinterpret_cast<uint32_t*>(base);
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
        uint8_t* kc = reinterpret_cast<uint8_t*>(k_fp8_ptrs[sid]);
        float* ks = k_scale_ptrs[sid];
        if (!kc || !ks) return;
        const int64_t src_off = (static_cast<int64_t>(b) * kv_heads + unit) * head_dim, dst_sc = static_cast<int64_t>(pos) * kv_heads + unit;
        nc_quant_row_f16_to_fp8_warp(k_f16 + src_off, kc + dst_sc * head_dim, ks + dst_sc, head_dim, lane);
    } else if (unit < 2 * kv_heads) {
        uint8_t* vc = reinterpret_cast<uint8_t*>(v_fp8_ptrs[sid]);
        float* vs = v_scale_ptrs[sid];
        if (!vc || !vs) return;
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
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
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
            nc_cp_async_commit();
            nc_cp_async_wait_all();
            __syncthreads();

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
            if (j0 < valid0) {
                const float s = acc0 * ks0;
                sr0[j0] = s;
                atomicAdd(&h0[nc_fp8_float_to_ord(s) >> 20], 1u);
            }
            if (j1 < valid0) {
                const float s = acc1 * ks1;
                sr0[j1] = s;
                atomicAdd(&h0[nc_fp8_float_to_ord(s) >> 20], 1u);
            }
        }
        if (act1) {
            float* sr1 = scores + static_cast<int64_t>(gr1) * kv_len; uint32_t* h1 = states[gr1].hist0;
            if (j0 < valid1) {
                const float s = acc2 * ks0;
                sr1[j0] = s;
                atomicAdd(&h1[nc_fp8_float_to_ord(s) >> 20], 1u);
            }
            if (j1 < valid1) {
                const float s = acc3 * ks1;
                sr1[j1] = s;
                atomicAdd(&h1[nc_fp8_float_to_ord(s) >> 20], 1u);
            }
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
    if (hist0_row) {
        for (int32_t i = tid; i < NC_FP8_RADIX_BINS0; i += 256) {
            smem_hist0[i] = 0u;
        }
        __syncthreads();
    }

    const float w_scale = (d_idx > 0 && h_idx > 0) ? rsqrtf(static_cast<float>(d_idx * h_idx)) : 0.0f;
    const bool vec16_ok = (h_idx > 0) && ((d_idx & 15) == 0) && nc_is_aligned16(q_row) && nc_is_aligned16(k_idx_fp8);
    if (vec16_ok && d_idx == 128 && h_idx <= 4) {
        const int32_t group = tid >> 4, lane16 = tid & 15;
        auto load_qf = [&](int32_t h, float (&qf)[8]) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_row + h * 128) + lane16);
            const __half2* qh = reinterpret_cast<const __half2*>(&qv);
            for (int32_t u = 0; u < 4; ++u) {
                const float2 f = __half22float2(qh[u]);
                qf[2*u] = f.x;
                qf[2*u+1] = f.y;
            }
        };
        float q0[8]={}, q1[8]={}, q2[8]={}, q3[8]={};
        const float w0 = (0 < h_idx) ? (__half2float(__ldg(w_row + 0)) * w_scale) : 0.0f;
        const float w1 = (1 < h_idx) ? (__half2float(__ldg(w_row + 1)) * w_scale) : 0.0f;
        const float w2 = (2 < h_idx) ? (__half2float(__ldg(w_row + 2)) * w_scale) : 0.0f;
        const float w3 = (3 < h_idx) ? (__half2float(__ldg(w_row + 3)) * w_scale) : 0.0f;
        if (0 < h_idx) load_qf(0, q0);
        if (1 < h_idx) load_qf(1, q1);
        if (2 < h_idx) load_qf(2, q2);
        if (3 < h_idx) load_qf(3, q3);
        const uint2* k_u2 = reinterpret_cast<const uint2*>(k_idx_fp8);
        auto hsum16 = [](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            return v + __shfl_xor_sync(0xffffffffu, v, 1);
        };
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
            d0 = hsum16(d0);
            d1 = hsum16(d1);
            d2 = hsum16(d2);
            d3 = hsum16(d3);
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
            if (emit) {
                const float s = score * nc_load_scale_safe(k_idx_scale, j);
                scores_row[j] = s;
                bin = nc_fp8_float_to_ord(s) >> 20;
            }
            if (hist0_row) nc_fp8_hist_add(smem_hist0, bin, emit);
        }
    } else {
        for (int32_t j_base = static_cast<int32_t>(blockIdx.x) * 256; j_base < valid_len; j_base += static_cast<int32_t>(gridDim.x) * 256) {
            const int32_t j = j_base + tid;
            const bool in_b = (j < valid_len);
            uint32_t bin = 0u;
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
