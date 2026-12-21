// NemoChonk DSA indexer scoring and multi-CTA 11/11/10-bit radix top-k selection kernels.
#include "es_kernels/nemochonk.h"
#include "nc_gdp_dsa_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

namespace {

using es_nc_gdp_dsa::nc_align256;

constexpr int32_t NC_DSA_TOPK_DPOS_MAX_SCORES = 524288;
constexpr int32_t NC_DSA_RADIX_MAX_CTAS = 256;
constexpr int32_t NC_DSA_RADIX_BINS0 = 2048;  // bits [31:21]
constexpr int32_t NC_DSA_RADIX_BINS1 = 2048;  // bits [20:10]
constexpr int32_t NC_DSA_RADIX_BINS2 = 1024;  // bits [9:0]

struct alignas(256) NcDsaRadixState {
    uint32_t hist0[NC_DSA_RADIX_BINS0];
    uint32_t hist1[NC_DSA_RADIX_BINS1];
    uint32_t hist2[NC_DSA_RADIX_BINS2];
    uint32_t prefix;
    uint32_t prefix_mask;
    int32_t need_k;
    int32_t eq_total;
    int32_t gt_count;
    int32_t eq_needed;
    int32_t out_pos;
    int32_t eq_rem;
    int32_t cta_eq_cnt[NC_DSA_RADIX_MAX_CTAS];
    int32_t cta_eq_off[NC_DSA_RADIX_MAX_CTAS];
};

struct NcDsaTopkBuffers {
    float* scores = nullptr;
    NcDsaRadixState* states = nullptr;
    float* cand_scores = nullptr;
    int32_t* cand_idx = nullptr;
};

struct NcDsaTopkScratch {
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

NcDsaTopkScratch& nc_dsa_topk_scratch(int dev_id, bool is_dpos) {
    static NcDsaTopkScratch s_devs[2][16];
    return s_devs[is_dpos ? 1 : 0][dev_id];
}

bool nc_dsa_ensure_topk_scratch(
    int32_t num_rows,
    int32_t score_stride,
    bool is_dpos,
    cudaStream_t cu_stream,
    NcDsaTopkBuffers* out) {
    if (!out || num_rows <= 0 || score_stride <= 0) {
        return false;
    }
    const int32_t alloc_rows = (is_dpos && num_rows < 8) ? 8 : num_rows;
    const size_t rows_sz = static_cast<size_t>(alloc_rows);
    const size_t stride_sz = static_cast<size_t>(score_stride);
    if (rows_sz > ((SIZE_MAX - 255u) / sizeof(float)) / stride_sz ||
        rows_sz > (SIZE_MAX - 255u) / sizeof(NcDsaRadixState) ||
        rows_sz > (SIZE_MAX - 255u) / (2048u * sizeof(float))) {
        return false;
    }
    const size_t scores_bytes = nc_align256(rows_sz * stride_sz * sizeof(float));
    const size_t states_bytes = nc_align256(rows_sz * sizeof(NcDsaRadixState));
    const size_t cand_scores_bytes = nc_align256(rows_sz * 2048u * sizeof(float));
    const size_t cand_idx_bytes = nc_align256(rows_sz * 2048u * sizeof(int32_t));
    if (scores_bytes > SIZE_MAX - states_bytes ||
        scores_bytes + states_bytes > SIZE_MAX - cand_scores_bytes ||
        scores_bytes + states_bytes + cand_scores_bytes > SIZE_MAX - cand_idx_bytes) {
        return false;
    }
    const size_t need_bytes = scores_bytes + states_bytes + cand_scores_bytes + cand_idx_bytes;

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) {
        (void)cudaGetLastError();
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    NcDsaTopkScratch& s = nc_dsa_topk_scratch(dev_id, is_dpos);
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
                auto* node = new NcDsaTopkScratch::RetiredNode{s.ptr, s.retired};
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
    out->scores = reinterpret_cast<float*>(base);
    base += scores_bytes;
    out->states = reinterpret_cast<NcDsaRadixState*>(base);
    base += states_bytes;
    out->cand_scores = reinterpret_cast<float*>(base);
    base += cand_scores_bytes;
    out->cand_idx = reinterpret_cast<int32_t*>(base);
    return true;
}

__device__ __forceinline__ float nc_dsa_halfwarp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t nc_dsa_float_to_ord(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float nc_dsa_dot8_u4(const uint4 kv, const uint4 qv) {
    const __half2* kh = reinterpret_cast<const __half2*>(&kv);
    const __half2* qh = reinterpret_cast<const __half2*>(&qv);
    float acc = 0.0f;
    #pragma unroll
    for (int32_t u = 0; u < 4; ++u) {
        const float2 kf = __half22float2(kh[u]);
        const float2 qf = __half22float2(qh[u]);
        acc = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, acc));
    }
    return acc;
}

__device__ __forceinline__ float nc_dsa_score_one_token_f16(
    const __half* __restrict__ k_vec,
    const __half* __restrict__ q0_ptr,
    const __half* __restrict__ q1_ptr,
    const __half* __restrict__ q2_ptr,
    const __half* __restrict__ q3_ptr,
    float w0,
    float w1,
    float w2,
    float w3,
    int32_t h_idx,
    int32_t d_idx,
    bool vec8_ok,
    bool vec2_ok) {
    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    if (vec8_ok) {
        const uint4* k_u4 = reinterpret_cast<const uint4*>(k_vec);
        const uint4* q0_u4 = reinterpret_cast<const uint4*>(q0_ptr);
        const uint4* q1_u4 = reinterpret_cast<const uint4*>(q1_ptr);
        const uint4* q2_u4 = reinterpret_cast<const uint4*>(q2_ptr);
        const uint4* q3_u4 = reinterpret_cast<const uint4*>(q3_ptr);
        const int32_t d_u4 = d_idx >> 3;
        #pragma unroll 1
        for (int32_t d = 0; d < d_u4; ++d) {
            const uint4 kv = k_u4[d];
            d0 += nc_dsa_dot8_u4(kv, q0_u4[d]);
            d1 += nc_dsa_dot8_u4(kv, q1_u4[d]);
            d2 += nc_dsa_dot8_u4(kv, q2_u4[d]);
            d3 += nc_dsa_dot8_u4(kv, q3_u4[d]);
        }
    } else if (vec2_ok) {
        const __half2* k_h2 = reinterpret_cast<const __half2*>(k_vec);
        const __half2* q0_h2 = reinterpret_cast<const __half2*>(q0_ptr);
        const __half2* q1_h2 = reinterpret_cast<const __half2*>(q1_ptr);
        const __half2* q2_h2 = reinterpret_cast<const __half2*>(q2_ptr);
        const __half2* q3_h2 = reinterpret_cast<const __half2*>(q3_ptr);
        const int32_t d_h2 = d_idx >> 1;
        #pragma unroll 4
        for (int32_t d = 0; d < d_h2; ++d) {
            const float2 kf = __half22float2(k_h2[d]);
            const float2 q0f = __half22float2(q0_h2[d]);
            const float2 q1f = __half22float2(q1_h2[d]);
            const float2 q2f = __half22float2(q2_h2[d]);
            const float2 q3f = __half22float2(q3_h2[d]);
            d0 = fmaf(q0f.x, kf.x, fmaf(q0f.y, kf.y, d0));
            d1 = fmaf(q1f.x, kf.x, fmaf(q1f.y, kf.y, d1));
            d2 = fmaf(q2f.x, kf.x, fmaf(q2f.y, kf.y, d2));
            d3 = fmaf(q3f.x, kf.x, fmaf(q3f.y, kf.y, d3));
        }
    } else if (h_idx > 0) {
        #pragma unroll 4
        for (int32_t d = 0; d < d_idx; ++d) {
            const float kv = __half2float(k_vec[d]);
            d0 += __half2float(q0_ptr[d]) * kv;
            d1 += __half2float(q1_ptr[d]) * kv;
            d2 += __half2float(q2_ptr[d]) * kv;
            d3 += __half2float(q3_ptr[d]) * kv;
        }
    }
    return w0 * fmaxf(0.0f, d0) +
           w1 * fmaxf(0.0f, d1) +
           w2 * fmaxf(0.0f, d2) +
           w3 * fmaxf(0.0f, d3);
}

// Stage 1: Multi-CTA parallel indexer scoring with 100% coalesced uint4 loads on (d_idx=128, h_idx=4)
// and fused pass-0 (11-bit MSB) histogram accumulation into hist0_row when non-null.
__device__ __forceinline__ void nc_dsa_indexer_score_f16_impl(
    const __half* __restrict__ q_row,
    const __half* __restrict__ k_idx,
    const __half* __restrict__ w_row,
    float* __restrict__ scores_row,
    uint32_t* __restrict__ hist0_row,
    int32_t valid_len,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk) {
    if (valid_len <= topk) return;

    __shared__ uint32_t smem_hist0[NC_DSA_RADIX_BINS0];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (hist0_row != nullptr) {
        for (int32_t i = tid; i < NC_DSA_RADIX_BINS0; i += 256) smem_hist0[i] = 0u;
        __syncthreads();
    }

    const float weights_scale = (d_idx > 0 && h_idx > 0)
        ? rsqrtf(static_cast<float>(d_idx * h_idx))
        : 0.0f;
    const float w0 = (0 < h_idx) ? (__half2float(w_row[0]) * weights_scale) : 0.0f;
    const float w1 = (1 < h_idx) ? (__half2float(w_row[1]) * weights_scale) : 0.0f;
    const float w2 = (2 < h_idx) ? (__half2float(w_row[2]) * weights_scale) : 0.0f;
    const float w3 = (3 < h_idx) ? (__half2float(w_row[3]) * weights_scale) : 0.0f;

    const __half* q0_ptr = q_row;
    const __half* q1_ptr = (1 < h_idx) ? (q_row + d_idx) : q_row;
    const __half* q2_ptr = (2 < h_idx) ? (q_row + 2 * d_idx) : q_row;
    const __half* q3_ptr = (3 < h_idx) ? (q_row + 3 * d_idx) : q_row;

    const bool vec8_ok = (h_idx > 0) && ((d_idx & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(q_row) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(k_idx) & 15u) == 0);

    if (vec8_ok && d_idx == 128 && h_idx == 4) {
        // 16 threads per token (16 consecutive uint4 = 256B = 2 full cache lines),
        // 16 token groups per 256-thread block.
        const int32_t group = tid >> 4;
        const int32_t lane16 = tid & 15;
        const uint4* q0_u4 = reinterpret_cast<const uint4*>(q0_ptr) + lane16;
        const uint4* q1_u4 = reinterpret_cast<const uint4*>(q1_ptr) + lane16;
        const uint4* q2_u4 = reinterpret_cast<const uint4*>(q2_ptr) + lane16;
        const uint4* q3_u4 = reinterpret_cast<const uint4*>(q3_ptr) + lane16;

        constexpr int32_t GROUPS_PER_CTA = 16;
        const int32_t j_tile_base = static_cast<int32_t>(blockIdx.x) * GROUPS_PER_CTA;
        const int32_t j_tile_step = static_cast<int32_t>(gridDim.x) * GROUPS_PER_CTA;
        for (int32_t j_base = j_tile_base; j_base < valid_len; j_base += j_tile_step) {
            const int32_t j = j_base + group;
            const bool in_bounds = (j < valid_len);
            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
            if (in_bounds) {
                const uint4 kv = reinterpret_cast<const uint4*>(k_idx + static_cast<int64_t>(j) * 128)[lane16];
                d0 = nc_dsa_dot8_u4(kv, *q0_u4);
                d1 = nc_dsa_dot8_u4(kv, *q1_u4);
                d2 = nc_dsa_dot8_u4(kv, *q2_u4);
                d3 = nc_dsa_dot8_u4(kv, *q3_u4);
            }
            d0 = nc_dsa_halfwarp_sum(d0);
            d1 = nc_dsa_halfwarp_sum(d1);
            d2 = nc_dsa_halfwarp_sum(d2);
            d3 = nc_dsa_halfwarp_sum(d3);
            if (in_bounds && lane16 == 0) {
                const float s =
                    w0 * fmaxf(0.0f, d0) +
                    w1 * fmaxf(0.0f, d1) +
                    w2 * fmaxf(0.0f, d2) +
                    w3 * fmaxf(0.0f, d3);
                scores_row[j] = s;
                if (hist0_row != nullptr) {
                    atomicAdd(&smem_hist0[nc_dsa_float_to_ord(s) >> 21], 1u);
                }
            }
        }
    } else {
        const bool vec2_ok = (h_idx > 0) && ((d_idx & 1) == 0) &&
                             ((reinterpret_cast<uintptr_t>(q_row) & 3u) == 0) &&
                             ((reinterpret_cast<uintptr_t>(k_idx) & 3u) == 0);
        const int32_t j_start = static_cast<int32_t>(blockIdx.x) * 256 + tid;
        const int32_t j_step = static_cast<int32_t>(gridDim.x) * 256;
        for (int32_t j = j_start; j < valid_len; j += j_step) {
            const __half* k_vec = k_idx + static_cast<int64_t>(j) * d_idx;
            const float s = nc_dsa_score_one_token_f16(
                k_vec, q0_ptr, q1_ptr, q2_ptr, q3_ptr,
                w0, w1, w2, w3, h_idx, d_idx, vec8_ok, vec2_ok);
            scores_row[j] = s;
            if (hist0_row != nullptr) {
                atomicAdd(&smem_hist0[nc_dsa_float_to_ord(s) >> 21], 1u);
            }
        }
    }

    if (hist0_row != nullptr) {
        __syncthreads();
        for (int32_t i = tid; i < NC_DSA_RADIX_BINS0; i += 256) {
            const uint32_t c = smem_hist0[i];
            if (c != 0u) atomicAdd(&hist0_row[i], c);
        }
    }
}

__device__ __forceinline__ uint64_t nc_dsa_pack_key(uint32_t ord_key, uint32_t inv_idx) {
    return (static_cast<uint64_t>(ord_key) << 32) | static_cast<uint64_t>(inv_idx);
}

__device__ __forceinline__ void nc_dsa_bitonic_warp_step(
    uint64_t& kv, int32_t j, int32_t lane, bool want_desc) {
    const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(kv), j);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(kv >> 32), j);
    const uint64_t other = (static_cast<uint64_t>(hi) << 32) | lo;
    const bool take_better = (want_desc != ((lane & j) != 0));
    if (take_better ? (other > kv) : (other < kv)) kv = other;
}

__device__ __forceinline__ void nc_dsa_bitonic_sort_topk(
    float* smem_scores, int32_t* smem_idx, int32_t topk, int32_t tid) {
    int32_t sort_n = 1;
    while (sort_n < topk) sort_n <<= 1;
    uint32_t* smem_ok = reinterpret_cast<uint32_t*>(smem_scores);
    uint32_t* smem_inv = reinterpret_cast<uint32_t*>(smem_idx);
    for (int32_t i = tid; i < sort_n; i += 256) {
        const int32_t id = (i < topk) ? smem_idx[i] : -1;
        const bool valid = (id >= 0);
        smem_ok[i] = valid ? (nc_dsa_float_to_ord(smem_scores[i]) + 1u) : 0u;
        smem_inv[i] = valid ? ~static_cast<uint32_t>(id) : 0u;
    }
    __syncthreads();

    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t n_groups = (sort_n + 31) >> 5;
    for (int32_t g = warp; g < n_groups; g += 8) {
        const int32_t idx = (g << 5) + lane;
        const bool active = (idx < sort_n);
        uint64_t kv = active ? nc_dsa_pack_key(smem_ok[idx], smem_inv[idx]) : 0ull;
        #pragma unroll
        for (int32_t k = 2; k <= 32; k <<= 1) {
            if (k <= sort_n) {
                const bool want_desc = ((idx & k) == 0);
                #pragma unroll
                for (int32_t j = k >> 1; j > 0; j >>= 1) {
                    nc_dsa_bitonic_warp_step(kv, j, lane, want_desc);
                }
            }
        }
        if (active) {
            smem_ok[idx] = static_cast<uint32_t>(kv >> 32);
            smem_inv[idx] = static_cast<uint32_t>(kv);
        }
    }
    __syncthreads();

    const int32_t half_n = sort_n >> 1;
    for (int32_t k = 64; k <= sort_n; k <<= 1) {
        for (int32_t j = k >> 1; j >= 32; j >>= 1) {
            const int32_t low_mask = j - 1;
            for (int32_t pair = tid; pair < half_n; pair += 256) {
                const int32_t p = ((pair & ~low_mask) << 1) | (pair & low_mask);
                const int32_t q = p | j;
                const bool want_desc = ((p & k) == 0);
                const uint64_t kvp = nc_dsa_pack_key(smem_ok[p], smem_inv[p]);
                const uint64_t kvq = nc_dsa_pack_key(smem_ok[q], smem_inv[q]);
                if (want_desc ? (kvq > kvp) : (kvp > kvq)) {
                    smem_ok[p] = static_cast<uint32_t>(kvq >> 32);
                    smem_inv[p] = static_cast<uint32_t>(kvq);
                    smem_ok[q] = static_cast<uint32_t>(kvp >> 32);
                    smem_inv[q] = static_cast<uint32_t>(kvp);
                }
            }
            __syncthreads();
        }
        for (int32_t g = warp; g < n_groups; g += 8) {
            const int32_t idx = (g << 5) + lane;
            const bool active = (idx < sort_n);
            uint64_t kv = active ? nc_dsa_pack_key(smem_ok[idx], smem_inv[idx]) : 0ull;
            const bool want_desc = ((idx & k) == 0);
            #pragma unroll
            for (int32_t j = 16; j > 0; j >>= 1) {
                nc_dsa_bitonic_warp_step(kv, j, lane, want_desc);
            }
            if (active) {
                smem_ok[idx] = static_cast<uint32_t>(kv >> 32);
                smem_inv[idx] = static_cast<uint32_t>(kv);
            }
        }
        __syncthreads();
    }
    for (int32_t i = tid; i < topk; i += 256) {
        smem_idx[i] = static_cast<int32_t>(~smem_inv[i]);
    }
    __syncthreads();
}

struct NcDsaTopkSmem {
    uint32_t hist[256];
    int32_t warp_eq[8];
    float scores[2048];
    int32_t idx[2048];
    uint32_t prefix;
    uint32_t prefix_mask;
    int32_t need_k;
    int32_t eq_total;
    int32_t out_pos;
    int32_t eq_rem;
};

__device__ __forceinline__ void nc_dsa_cta_range(
    int32_t cta_id,
    int32_t num_ctas,
    int32_t valid_len,
    int32_t* j_lo,
    int32_t* j_hi) {
    const int64_t total_vec4 = (static_cast<int64_t>(valid_len) + 3) >> 2;
    const int64_t vec4_per_cta = (total_vec4 + num_ctas - 1) / num_ctas;
    const int64_t lo = (static_cast<int64_t>(cta_id) * vec4_per_cta) << 2;
    const int64_t hi = (static_cast<int64_t>(cta_id + 1) * vec4_per_cta) << 2;
    *j_lo = (lo < valid_len) ? static_cast<int32_t>(lo) : valid_len;
    *j_hi = (hi < valid_len) ? static_cast<int32_t>(hi) : valid_len;
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__device__ __forceinline__ void nc_dsa_radix_select_impl(
    NcDsaRadixState* __restrict__ st,
    int32_t valid_len,
    int32_t topk) {
    if (valid_len <= topk) return;
    const uint32_t* hist = (PASS == 0) ? st->hist0 : ((PASS == 1) ? st->hist1 : st->hist2);
    const uint32_t prev_pfx = (PASS == 0) ? 0u : st->prefix;
    const uint32_t prev_mask = (PASS == 0) ? 0u : st->prefix_mask;
    const int32_t need_k = (PASS == 0) ? topk : st->need_k;
    constexpr uint32_t BIN_MASK = static_cast<uint32_t>(NUM_BINS - 1);
    constexpr int32_t BINS_PER_THR = NUM_BINS / 256;

    __shared__ uint32_t sh_warp_sum[8];
    __shared__ uint32_t sh_warp_excl[8];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;

    uint32_t vals[BINS_PER_THR];
    uint32_t my_sum = 0u;
    const int32_t base_desc = tid * BINS_PER_THR;
    #pragma unroll
    for (int32_t i = 0; i < BINS_PER_THR; ++i) {
        const int32_t bin = (NUM_BINS - 1) - (base_desc + i);
        const uint32_t c = hist[bin];
        vals[i] = c;
        my_sum += c;
    }

    uint32_t scan = my_sum;
    #pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += prev;
    }
    if (lane == 31) sh_warp_sum[warp] = scan;
    __syncthreads();

    if (warp == 0) {
        uint32_t ws = (lane < 8) ? sh_warp_sum[lane] : 0u;
        uint32_t wscan = ws;
        #pragma unroll
        for (int32_t off = 1; off < 8; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, wscan, off);
            if (lane >= off) wscan += prev;
        }
        if (lane < 8) sh_warp_excl[lane] = wscan - ws;
    }
    __syncthreads();

    const uint32_t thr_excl = sh_warp_excl[warp] + (scan - my_sum);
    const uint32_t thr_incl = thr_excl + my_sum;
    const uint32_t target = static_cast<uint32_t>(need_k);
    if (thr_excl < target && target <= thr_incl) {
        int32_t rem = static_cast<int32_t>(target - thr_excl);
        #pragma unroll
        for (int32_t i = 0; i < BINS_PER_THR; ++i) {
            const uint32_t c = vals[i];
            if (static_cast<uint32_t>(rem) <= c) {
                const uint32_t chosen = static_cast<uint32_t>((NUM_BINS - 1) - (base_desc + i));
                st->prefix = prev_pfx | (chosen << SHIFT);
                st->prefix_mask = prev_mask | (BIN_MASK << SHIFT);
                st->need_k = rem;
                if constexpr (PASS == 2) {
                    st->eq_total = static_cast<int32_t>(c);
                    st->eq_needed = rem;
                    st->gt_count = topk - rem;
                    st->out_pos = 0;
                    st->eq_rem = rem;
                }
                break;
            }
            rem -= static_cast<int32_t>(c);
        }
    }
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__device__ __forceinline__ void nc_dsa_radix_hist_f32_impl(
    const float* __restrict__ scores_row,
    NcDsaRadixState* __restrict__ st,
    int32_t valid_len,
    int32_t topk) {
    if (valid_len <= topk) return;
    int32_t j_lo = 0, j_hi = 0;
    nc_dsa_cta_range(static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(gridDim.x), valid_len, &j_lo, &j_hi);
    if (j_lo >= j_hi) return;

    __shared__ uint32_t smem_hist[NUM_BINS];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = tid; i < NUM_BINS; i += 256) smem_hist[i] = 0u;
    __syncthreads();

    const uint32_t pfx = st->prefix;
    const uint32_t mask = st->prefix_mask;
    constexpr uint32_t BIN_MASK = static_cast<uint32_t>(NUM_BINS - 1);

    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(scores_row) & 15u) == 0u);
    if (vec4_ok) {
        const int32_t full_end = j_hi & ~3;
        for (int32_t j = j_lo + (tid << 2); j < full_end; j += 1024) {
            const float4 v = *reinterpret_cast<const float4*>(scores_row + j);
            const uint32_t k0 = nc_dsa_float_to_ord(v.x);
            const uint32_t k1 = nc_dsa_float_to_ord(v.y);
            const uint32_t k2 = nc_dsa_float_to_ord(v.z);
            const uint32_t k3 = nc_dsa_float_to_ord(v.w);
            if ((k0 & mask) == pfx) atomicAdd(&smem_hist[(k0 >> SHIFT) & BIN_MASK], 1u);
            if ((k1 & mask) == pfx) atomicAdd(&smem_hist[(k1 >> SHIFT) & BIN_MASK], 1u);
            if ((k2 & mask) == pfx) atomicAdd(&smem_hist[(k2 >> SHIFT) & BIN_MASK], 1u);
            if ((k3 & mask) == pfx) atomicAdd(&smem_hist[(k3 >> SHIFT) & BIN_MASK], 1u);
        }
        if (full_end + tid < j_hi) {
            const uint32_t key = nc_dsa_float_to_ord(scores_row[full_end + tid]);
            if ((key & mask) == pfx) atomicAdd(&smem_hist[(key >> SHIFT) & BIN_MASK], 1u);
        }
    } else {
        for (int32_t j = j_lo + tid; j < j_hi; j += 256) {
            const uint32_t key = nc_dsa_float_to_ord(scores_row[j]);
            if ((key & mask) == pfx) atomicAdd(&smem_hist[(key >> SHIFT) & BIN_MASK], 1u);
        }
    }

    __syncthreads();
    uint32_t* dst_hist = (PASS == 1) ? st->hist1 : st->hist2;
    for (int32_t i = tid; i < NUM_BINS; i += 256) {
        const uint32_t c = smem_hist[i];
        if (c != 0u) atomicAdd(&dst_hist[i], c);
    }
}

__device__ __forceinline__ void nc_dsa_radix_gather_f32_impl(
    const float* __restrict__ scores_row,
    NcDsaRadixState* __restrict__ st,
    float* __restrict__ cand_scores,
    int32_t* __restrict__ cand_idx,
    int32_t valid_len,
    int32_t topk) {
    if (valid_len <= topk) return;
    int32_t j_lo = 0, j_hi = 0;
    nc_dsa_cta_range(static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(gridDim.x), valid_len, &j_lo, &j_hi);
    if (j_lo >= j_hi) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const uint32_t thresh_key = st->prefix;
    const int32_t eq_total = st->eq_total;
    const int32_t eq_needed = st->eq_needed;
    const int32_t gt_count = st->gt_count;
    const bool need_tiebreak = (eq_total != eq_needed);
    const int32_t limit = need_tiebreak ? gt_count : topk;
    int32_t my_eq = 0;

    auto emit_scalar = [&](int32_t j, bool in_b) {
        float s = 0.0f;
        bool take = false;
        if (in_b) {
            s = scores_row[j];
            const uint32_t key = nc_dsa_float_to_ord(s);
            if (need_tiebreak) {
                take = (key > thresh_key);
                if (key == thresh_key) ++my_eq;
            } else {
                take = (key >= thresh_key);
            }
        }
        const uint32_t wmask = __ballot_sync(0xffffffffu, take);
        if (wmask != 0u) {
            int32_t wbase = (lane == 0) ? atomicAdd(&st->out_pos, __popc(wmask)) : 0;
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (take) {
                const int32_t dst = wbase + __popc(wmask & ((1u << lane) - 1u));
                if (dst < limit) { cand_scores[dst] = s; cand_idx[dst] = j; }
            }
        }
    };

    if ((reinterpret_cast<uintptr_t>(scores_row) & 15u) == 0u) {
        const int32_t full_end = j_hi & ~3;
        for (int32_t base = j_lo; base < full_end; base += 1024) {
            const int32_t j = base + (tid << 2);
            float4 v{};
            bool t0 = false, t1 = false, t2 = false, t3 = false;
            if (j < full_end) {
                v = *reinterpret_cast<const float4*>(scores_row + j);
                const uint32_t k0 = nc_dsa_float_to_ord(v.x);
                const uint32_t k1 = nc_dsa_float_to_ord(v.y);
                const uint32_t k2 = nc_dsa_float_to_ord(v.z);
                const uint32_t k3 = nc_dsa_float_to_ord(v.w);
                if (need_tiebreak) {
                    t0 = (k0 > thresh_key); my_eq += (k0 == thresh_key);
                    t1 = (k1 > thresh_key); my_eq += (k1 == thresh_key);
                    t2 = (k2 > thresh_key); my_eq += (k2 == thresh_key);
                    t3 = (k3 > thresh_key); my_eq += (k3 == thresh_key);
                } else {
                    t0 = (k0 >= thresh_key); t1 = (k1 >= thresh_key);
                    t2 = (k2 >= thresh_key); t3 = (k3 >= thresh_key);
                }
            }
            if (__ballot_sync(0xffffffffu, t0 | t1 | t2 | t3) != 0u) {
                const int32_t cnt = static_cast<int32_t>(t0) + static_cast<int32_t>(t1) +
                                    static_cast<int32_t>(t2) + static_cast<int32_t>(t3);
                int32_t wsum = cnt;
                #pragma unroll
                for (int32_t off = 1; off < 32; off <<= 1) {
                    const int32_t prev = __shfl_up_sync(0xffffffffu, wsum, off);
                    if (lane >= off) wsum += prev;
                }
                int32_t wbase = (lane == 31) ? atomicAdd(&st->out_pos, wsum) : 0;
                wbase = __shfl_sync(0xffffffffu, wbase, 31);
                int32_t dst = wbase + (wsum - cnt);
                if (t0) { if (dst < limit) { cand_scores[dst] = v.x; cand_idx[dst] = j; } ++dst; }
                if (t1) { if (dst < limit) { cand_scores[dst] = v.y; cand_idx[dst] = j + 1; } ++dst; }
                if (t2) { if (dst < limit) { cand_scores[dst] = v.z; cand_idx[dst] = j + 2; } ++dst; }
                if (t3 && dst < limit) { cand_scores[dst] = v.w; cand_idx[dst] = j + 3; }
            }
        }
        if (full_end < j_hi) {
            const int32_t jt = full_end + tid;
            emit_scalar(jt, jt < j_hi);
        }
    } else {
        for (int32_t base = j_lo; base < j_hi; base += 256) {
            const int32_t j = base + tid;
            emit_scalar(j, j < j_hi);
        }
    }

    if (need_tiebreak) {
        __shared__ int32_t sh_eq[8];
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) my_eq += __shfl_xor_sync(0xffffffffu, my_eq, off);
        if (lane == 0) sh_eq[warp] = my_eq;
        __syncthreads();
        if (warp == 0) {
            int32_t v = (lane < 8) ? sh_eq[lane] : 0;
            #pragma unroll
            for (int32_t off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) st->cta_eq_cnt[static_cast<int32_t>(blockIdx.x)] = v;
        }
    }
}

struct NcDsaRadixFinalizeSmem {
    float scores[2048];
    int32_t idx[2048];
    int32_t cta_eq_cnt[NC_DSA_RADIX_MAX_CTAS];
    int32_t cta_eq_off[NC_DSA_RADIX_MAX_CTAS];
    int32_t warp_eq[8];
    int32_t eq_rem;
};

__device__ __forceinline__ void nc_dsa_radix_finalize_sort_impl(
    const float* __restrict__ scores_row,
    const NcDsaRadixState* __restrict__ st,
    const float* __restrict__ cand_scores,
    const int32_t* __restrict__ cand_idx,
    int32_t* __restrict__ out_row,
    int32_t valid_len,
    int32_t topk,
    int32_t num_ctas,
    NcDsaRadixFinalizeSmem& smem) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (valid_len <= topk) {
        for (int32_t i = tid; i < topk; i += 256) out_row[i] = (i < valid_len) ? i : -1;
        return;
    }

    const uint32_t thresh_key = st->prefix;
    const int32_t eq_total = st->eq_total;
    const int32_t eq_needed = st->eq_needed;
    const int32_t gt_count = st->gt_count;
    const int32_t copy_n = (eq_total == eq_needed) ? topk : gt_count;

    for (int32_t i = tid; i < copy_n; i += 256) {
        smem.scores[i] = cand_scores[i];
        smem.idx[i] = cand_idx[i];
    }

    if (eq_total != eq_needed) {
        if (tid < num_ctas) smem.cta_eq_cnt[tid] = st->cta_eq_cnt[tid];
        __syncthreads();
        if (tid == 0) {
            int32_t running = 0;
            for (int32_t c = 0; c < num_ctas; ++c) {
                smem.cta_eq_off[c] = running;
                running += smem.cta_eq_cnt[c];
            }
            smem.eq_rem = eq_needed;
        }
        __syncthreads();

        const int32_t lane = tid & 31;
        const int32_t warp = tid >> 5;
        for (int32_t c = 0; c < num_ctas; ++c) {
            if (smem.eq_rem <= 0 || smem.cta_eq_off[c] >= eq_needed) break;
            if (smem.cta_eq_cnt[c] == 0) continue;
            int32_t j_lo = 0, j_hi = 0;
            nc_dsa_cta_range(c, num_ctas, valid_len, &j_lo, &j_hi);
            for (int32_t base = j_lo; base < j_hi; base += 256) {
                const int32_t j = base + tid;
                const bool match = (j < j_hi) && (nc_dsa_float_to_ord(scores_row[j]) == thresh_key);
                const uint32_t wmask = __ballot_sync(0xffffffffu, match);
                if (lane == 0) smem.warp_eq[warp] = __popc(wmask);
                __syncthreads();
                const int32_t rem = smem.eq_rem;
                if (rem <= 0) break;
                int32_t warp_off = 0;
                #pragma unroll
                for (int32_t w = 0; w < 8; ++w) if (w < warp) warp_off += smem.warp_eq[w];
                const int32_t rank = warp_off + __popc(wmask & ((1u << lane) - 1u));
                if (match && rank < rem) {
                    const int32_t dst = gt_count + (eq_needed - rem) + rank;
                    if (dst < topk) { smem.scores[dst] = scores_row[j]; smem.idx[dst] = j; }
                }
                __syncthreads();
                if (tid == 0) {
                    int32_t total = 0;
                    #pragma unroll
                    for (int32_t w = 0; w < 8; ++w) total += smem.warp_eq[w];
                    smem.eq_rem = rem - total;
                }
                __syncthreads();
                if (smem.eq_rem <= 0) break;
            }
        }
    }

    nc_dsa_bitonic_sort_topk(smem.scores, smem.idx, topk, tid);
    for (int32_t i = tid; i < topk; i += 256) out_row[i] = smem.idx[i];
}

// Zero-scratch 1-CTA fallback: 4-pass 8-bit MSB radix select (10 barriers) + single final sort.
__device__ __forceinline__ void nc_dsa_indexer_topk_f16_impl(
    const __half* __restrict__ q_row,
    const __half* __restrict__ k_idx,
    const __half* __restrict__ w_row,
    int32_t* __restrict__ out_row,
    int32_t valid_len,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk,
    NcDsaTopkSmem& smem) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (valid_len <= topk) {
        for (int32_t i = tid; i < topk; i += 256) {
            out_row[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const float weights_scale = (d_idx > 0 && h_idx > 0)
        ? rsqrtf(static_cast<float>(d_idx * h_idx))
        : 0.0f;
    const float w0 = (0 < h_idx) ? (__half2float(w_row[0]) * weights_scale) : 0.0f;
    const float w1 = (1 < h_idx) ? (__half2float(w_row[1]) * weights_scale) : 0.0f;
    const float w2 = (2 < h_idx) ? (__half2float(w_row[2]) * weights_scale) : 0.0f;
    const float w3 = (3 < h_idx) ? (__half2float(w_row[3]) * weights_scale) : 0.0f;

    const __half* q0_ptr = q_row;
    const __half* q1_ptr = (1 < h_idx) ? (q_row + d_idx) : q_row;
    const __half* q2_ptr = (2 < h_idx) ? (q_row + 2 * d_idx) : q_row;
    const __half* q3_ptr = (3 < h_idx) ? (q_row + 3 * d_idx) : q_row;

    const bool vec8_ok = (h_idx > 0) && ((d_idx & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(q_row) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(k_idx) & 15u) == 0);
    const bool vec2_ok = (h_idx > 0) && ((d_idx & 1) == 0) &&
                         ((reinterpret_cast<uintptr_t>(q_row) & 3u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(k_idx) & 3u) == 0);

    if (tid == 0) {
        smem.prefix = 0u;
        smem.prefix_mask = 0u;
        smem.need_k = topk;
        smem.eq_total = 0;
        smem.out_pos = 0;
    }

    #pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t shift = 24 - pass * 8;
        smem.hist[tid] = 0u;
        __syncthreads();

        const uint32_t pfx = smem.prefix;
        const uint32_t mask = smem.prefix_mask;
        for (int32_t j = tid; j < valid_len; j += 256) {
            const float s = nc_dsa_score_one_token_f16(
                k_idx + static_cast<int64_t>(j) * d_idx,
                q0_ptr, q1_ptr, q2_ptr, q3_ptr,
                w0, w1, w2, w3, h_idx, d_idx, vec8_ok, vec2_ok);
            const uint32_t key = nc_dsa_float_to_ord(s);
            if ((key & mask) == pfx) {
                atomicAdd(&smem.hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t rem = smem.need_k;
            uint32_t chosen = 0u;
            for (int32_t b = 255; b >= 0; --b) {
                const uint32_t c = smem.hist[b];
                if (static_cast<uint32_t>(rem) <= c) {
                    chosen = static_cast<uint32_t>(b);
                    if (shift == 0) {
                        smem.eq_total = static_cast<int32_t>(c);
                    }
                    break;
                }
                rem -= static_cast<int32_t>(c);
            }
            smem.prefix = pfx | (chosen << shift);
            smem.prefix_mask = mask | (0xffu << shift);
            smem.need_k = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh_key = smem.prefix;
    const int32_t eq_needed = smem.need_k;
    const int32_t eq_total = smem.eq_total;
    const int32_t gt_count = topk - eq_needed;

    if (eq_total == eq_needed) {
        for (int32_t j = tid; j < valid_len; j += 256) {
            const float s = nc_dsa_score_one_token_f16(
                k_idx + static_cast<int64_t>(j) * d_idx,
                q0_ptr, q1_ptr, q2_ptr, q3_ptr,
                w0, w1, w2, w3, h_idx, d_idx, vec8_ok, vec2_ok);
            if (nc_dsa_float_to_ord(s) >= thresh_key) {
                const int32_t dst = atomicAdd(&smem.out_pos, 1);
                if (dst < topk) { smem.scores[dst] = s; smem.idx[dst] = j; }
            }
        }
        __syncthreads();
    } else {
        for (int32_t j = tid; j < valid_len; j += 256) {
            const float s = nc_dsa_score_one_token_f16(
                k_idx + static_cast<int64_t>(j) * d_idx,
                q0_ptr, q1_ptr, q2_ptr, q3_ptr,
                w0, w1, w2, w3, h_idx, d_idx, vec8_ok, vec2_ok);
            if (nc_dsa_float_to_ord(s) > thresh_key) {
                const int32_t dst = atomicAdd(&smem.out_pos, 1);
                if (dst < gt_count) { smem.scores[dst] = s; smem.idx[dst] = j; }
            }
        }
        if (tid == 0) smem.eq_rem = eq_needed;
        __syncthreads();

        const int32_t lane = tid & 31;
        const int32_t warp = tid >> 5;
        for (int32_t base = 0; base < valid_len; base += 256) {
            const int32_t j = base + tid;
            float s = 0.0f;
            bool match = false;
            if (j < valid_len) {
                s = nc_dsa_score_one_token_f16(
                    k_idx + static_cast<int64_t>(j) * d_idx,
                    q0_ptr, q1_ptr, q2_ptr, q3_ptr,
                    w0, w1, w2, w3, h_idx, d_idx, vec8_ok, vec2_ok);
                match = (nc_dsa_float_to_ord(s) == thresh_key);
            }
            const uint32_t wmask = __ballot_sync(0xffffffffu, match);
            if (lane == 0) smem.warp_eq[warp] = __popc(wmask);
            __syncthreads();
            const int32_t rem = smem.eq_rem;
            if (rem <= 0) break;
            int32_t warp_off = 0;
            #pragma unroll
            for (int32_t w = 0; w < 8; ++w) if (w < warp) warp_off += smem.warp_eq[w];
            const int32_t rank = warp_off + __popc(wmask & ((1u << lane) - 1u));
            if (match && rank < rem) {
                const int32_t dst = gt_count + (eq_needed - rem) + rank;
                if (dst < topk) { smem.scores[dst] = s; smem.idx[dst] = j; }
            }
            __syncthreads();
            if (tid == 0) {
                int32_t total = 0;
                #pragma unroll
                for (int32_t w = 0; w < 8; ++w) total += smem.warp_eq[w];
                smem.eq_rem = rem - total;
            }
            __syncthreads();
            if (smem.eq_rem <= 0) break;
        }
    }

    nc_dsa_bitonic_sort_topk(smem.scores, smem.idx, topk, tid);
    for (int32_t i = tid; i < topk; i += 256) out_row[i] = smem.idx[i];
}

__global__ __launch_bounds__(256, 4) void nc_dsa_indexer_score_f16_kernel(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ k_idx,
    const __half* __restrict__ w_idx,
    float* __restrict__ scores,
    NcDsaRadixState* __restrict__ states,
    int32_t kv_len,
    int32_t q_pos_offset,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk) {
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    const int32_t causal_pos = q_pos_offset + r;
    const int64_t valid64 = static_cast<int64_t>(causal_pos) + 1;
    const int64_t max_valid64 = (valid64 < static_cast<int64_t>(kv_len)) ? valid64 : static_cast<int64_t>(kv_len);
    const int32_t valid_len = (max_valid64 > 0) ? static_cast<int32_t>(max_valid64) : 0;
    const __half* q_row = q_idx + static_cast<int64_t>(r) * (h_idx * d_idx);
    const __half* w_row = w_idx + static_cast<int64_t>(r) * h_idx;
    float* scores_row = scores + static_cast<int64_t>(r) * kv_len;
    nc_dsa_indexer_score_f16_impl(q_row, k_idx, w_row, scores_row, states[r].hist0, valid_len, h_idx, d_idx, topk);
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__global__ __launch_bounds__(256, 4) void nc_dsa_radix_select_kernel(
    NcDsaRadixState* __restrict__ states,
    int32_t kv_len,
    int32_t q_pos_offset,
    int32_t topk) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t causal_pos = q_pos_offset + r;
    const int64_t valid64 = static_cast<int64_t>(causal_pos) + 1;
    const int64_t max_valid64 = (valid64 < static_cast<int64_t>(kv_len)) ? valid64 : static_cast<int64_t>(kv_len);
    const int32_t valid_len = (max_valid64 > 0) ? static_cast<int32_t>(max_valid64) : 0;
    nc_dsa_radix_select_impl<PASS, NUM_BINS, SHIFT>(&states[r], valid_len, topk);
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__global__ __launch_bounds__(256, 4) void nc_dsa_radix_hist_f32_kernel(
    const float* __restrict__ scores,
    NcDsaRadixState* __restrict__ states,
    int32_t kv_len,
    int32_t q_pos_offset,
    int32_t topk) {
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    const int32_t causal_pos = q_pos_offset + r;
    const int64_t valid64 = static_cast<int64_t>(causal_pos) + 1;
    const int64_t max_valid64 = (valid64 < static_cast<int64_t>(kv_len)) ? valid64 : static_cast<int64_t>(kv_len);
    const int32_t valid_len = (max_valid64 > 0) ? static_cast<int32_t>(max_valid64) : 0;
    const float* scores_row = scores + static_cast<int64_t>(r) * kv_len;
    nc_dsa_radix_hist_f32_impl<PASS, NUM_BINS, SHIFT>(scores_row, &states[r], valid_len, topk);
}

__global__ __launch_bounds__(256, 4) void nc_dsa_radix_gather_f32_kernel(
    const float* __restrict__ scores,
    NcDsaRadixState* __restrict__ states,
    float* __restrict__ cand_scores,
    int32_t* __restrict__ cand_idx,
    int32_t kv_len,
    int32_t q_pos_offset,
    int32_t topk) {
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    const int32_t causal_pos = q_pos_offset + r;
    const int64_t valid64 = static_cast<int64_t>(causal_pos) + 1;
    const int64_t max_valid64 = (valid64 < static_cast<int64_t>(kv_len)) ? valid64 : static_cast<int64_t>(kv_len);
    const int32_t valid_len = (max_valid64 > 0) ? static_cast<int32_t>(max_valid64) : 0;
    const float* scores_row = scores + static_cast<int64_t>(r) * kv_len;
    nc_dsa_radix_gather_f32_impl(
        scores_row, &states[r],
        cand_scores + static_cast<int64_t>(r) * 2048,
        cand_idx + static_cast<int64_t>(r) * 2048,
        valid_len, topk);
}

__global__ __launch_bounds__(256, 2) void nc_dsa_radix_finalize_sort_kernel(
    const float* __restrict__ scores,
    const NcDsaRadixState* __restrict__ states,
    const float* __restrict__ cand_scores,
    const int32_t* __restrict__ cand_idx,
    int32_t* __restrict__ out_topk_indices,
    int32_t kv_len,
    int32_t q_pos_offset,
    int32_t topk,
    int32_t num_ctas) {
    __shared__ NcDsaRadixFinalizeSmem smem;
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t causal_pos = q_pos_offset + r;
    const int64_t valid64 = static_cast<int64_t>(causal_pos) + 1;
    const int64_t max_valid64 = (valid64 < static_cast<int64_t>(kv_len)) ? valid64 : static_cast<int64_t>(kv_len);
    const int32_t valid_len = (max_valid64 > 0) ? static_cast<int32_t>(max_valid64) : 0;
    const float* scores_row = scores + static_cast<int64_t>(r) * kv_len;
    int32_t* out_row = out_topk_indices + static_cast<int64_t>(r) * topk;
    nc_dsa_radix_finalize_sort_impl(
        scores_row, &states[r],
        cand_scores + static_cast<int64_t>(r) * 2048,
        cand_idx + static_cast<int64_t>(r) * 2048,
        out_row, valid_len, topk, num_ctas, smem);
}

__device__ __forceinline__ int32_t nc_dsa_dpos_valid_len(
    void* const* __restrict__ k_idx_cache_ptrs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t b,
    int32_t topk,
    int32_t score_stride) {
    const int32_t sid = d_slot_ids[b];
    if (sid < 0 || !k_idx_cache_ptrs[sid]) return -1;
    const int32_t pos = d_positions[b];
    if (pos < 0) return -1;
    const int64_t valid_len64 = static_cast<int64_t>(pos) + 1;
    if (valid_len64 <= topk || valid_len64 > score_stride) return -1;
    return static_cast<int32_t>(valid_len64);
}

__global__ __launch_bounds__(256, 4) void nc_dsa_indexer_score_batched_dpos_f16_kernel(
    const __half* __restrict__ q_idx,
    void* const* __restrict__ k_idx_cache_ptrs,
    const __half* __restrict__ w_idx,
    float* __restrict__ scores,
    NcDsaRadixState* __restrict__ states,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk,
    int32_t score_stride) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t valid_len = nc_dsa_dpos_valid_len(k_idx_cache_ptrs, d_slot_ids, d_positions, b, topk, score_stride);
    if (valid_len < 0) return;
    const __half* k_idx = reinterpret_cast<const __half*>(k_idx_cache_ptrs[d_slot_ids[b]]);
    const __half* q_row = q_idx + static_cast<int64_t>(b) * (h_idx * d_idx);
    const __half* w_row = w_idx + static_cast<int64_t>(b) * h_idx;
    float* scores_row = scores + static_cast<int64_t>(b) * score_stride;
    nc_dsa_indexer_score_f16_impl(q_row, k_idx, w_row, scores_row, states[b].hist0, valid_len, h_idx, d_idx, topk);
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__global__ __launch_bounds__(256, 4) void nc_dsa_radix_select_dpos_kernel(
    void* const* __restrict__ k_idx_cache_ptrs,
    NcDsaRadixState* __restrict__ states,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t topk,
    int32_t score_stride) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t valid_len = nc_dsa_dpos_valid_len(k_idx_cache_ptrs, d_slot_ids, d_positions, b, topk, score_stride);
    if (valid_len < 0) return;
    nc_dsa_radix_select_impl<PASS, NUM_BINS, SHIFT>(&states[b], valid_len, topk);
}

template <int32_t PASS, int32_t NUM_BINS, int32_t SHIFT>
__global__ __launch_bounds__(256, 4) void nc_dsa_radix_hist_dpos_f32_kernel(
    void* const* __restrict__ k_idx_cache_ptrs,
    const float* __restrict__ scores,
    NcDsaRadixState* __restrict__ states,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t topk,
    int32_t score_stride) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t valid_len = nc_dsa_dpos_valid_len(k_idx_cache_ptrs, d_slot_ids, d_positions, b, topk, score_stride);
    if (valid_len < 0) return;
    const float* scores_row = scores + static_cast<int64_t>(b) * score_stride;
    nc_dsa_radix_hist_f32_impl<PASS, NUM_BINS, SHIFT>(scores_row, &states[b], valid_len, topk);
}

__global__ __launch_bounds__(256, 4) void nc_dsa_radix_gather_dpos_f32_kernel(
    void* const* __restrict__ k_idx_cache_ptrs,
    const float* __restrict__ scores,
    NcDsaRadixState* __restrict__ states,
    float* __restrict__ cand_scores,
    int32_t* __restrict__ cand_idx,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t topk,
    int32_t score_stride) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t valid_len = nc_dsa_dpos_valid_len(k_idx_cache_ptrs, d_slot_ids, d_positions, b, topk, score_stride);
    if (valid_len < 0) return;
    const float* scores_row = scores + static_cast<int64_t>(b) * score_stride;
    nc_dsa_radix_gather_f32_impl(
        scores_row, &states[b],
        cand_scores + static_cast<int64_t>(b) * 2048,
        cand_idx + static_cast<int64_t>(b) * 2048,
        valid_len, topk);
}

__global__ __launch_bounds__(256, 2) void nc_dsa_radix_finalize_dpos_kernel(
    const __half* __restrict__ q_idx,
    void* const* __restrict__ k_idx_cache_ptrs,
    const __half* __restrict__ w_idx,
    const float* __restrict__ scores,
    const NcDsaRadixState* __restrict__ states,
    const float* __restrict__ cand_scores,
    const int32_t* __restrict__ cand_idx,
    int32_t* __restrict__ out_topk_indices,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk,
    int32_t score_stride,
    int32_t num_ctas) {
    __shared__ union {
        NcDsaRadixFinalizeSmem radix;
        NcDsaTopkSmem fb;
    } smem;
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t sid = d_slot_ids[b];
    if (sid < 0) return;
    const __half* k_idx = reinterpret_cast<const __half*>(k_idx_cache_ptrs[sid]);
    if (!k_idx) return;
    const int32_t pos = d_positions[b];
    int32_t* out_row = out_topk_indices + static_cast<int64_t>(b) * topk;
    if (pos < 0) {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < topk; i += 256) out_row[i] = -1;
        return;
    }
    const int64_t valid_len64 = static_cast<int64_t>(pos) + 1;
    if (valid_len64 > score_stride) {
        if (valid_len64 > INT32_MAX) return;
        const __half* q_row = q_idx + static_cast<int64_t>(b) * (h_idx * d_idx);
        const __half* w_row = w_idx + static_cast<int64_t>(b) * h_idx;
        nc_dsa_indexer_topk_f16_impl(q_row, k_idx, w_row, out_row, static_cast<int32_t>(valid_len64), h_idx, d_idx, topk, smem.fb);
        return;
    }
    const float* scores_row = scores + static_cast<int64_t>(b) * score_stride;
    nc_dsa_radix_finalize_sort_impl(
        scores_row, &states[b],
        cand_scores + static_cast<int64_t>(b) * 2048,
        cand_idx + static_cast<int64_t>(b) * 2048,
        out_row, static_cast<int32_t>(valid_len64), topk, num_ctas, smem.radix);
}

__global__ void nc_dsa_indexer_topk_f16_kernel(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ k_idx,
    const __half* __restrict__ w_idx,
    int32_t* __restrict__ out_topk_indices,
    int32_t kv_len,
    int32_t q_pos_offset,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk) {
    __shared__ NcDsaTopkSmem smem;
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t causal_pos = q_pos_offset + r;
    const int64_t valid64 = static_cast<int64_t>(causal_pos) + 1;
    const int64_t max_valid64 = (valid64 < static_cast<int64_t>(kv_len)) ? valid64 : static_cast<int64_t>(kv_len);
    const int32_t valid_len = (max_valid64 > 0) ? static_cast<int32_t>(max_valid64) : 0;
    const __half* q_row = q_idx + static_cast<int64_t>(r) * (h_idx * d_idx);
    const __half* w_row = w_idx + static_cast<int64_t>(r) * h_idx;
    int32_t* out_row = out_topk_indices + static_cast<int64_t>(r) * topk;
    nc_dsa_indexer_topk_f16_impl(q_row, k_idx, w_row, out_row, valid_len, h_idx, d_idx, topk, smem);
}

__global__ void nc_dsa_indexer_topk_batched_dpos_f16_kernel(
    const __half* __restrict__ q_idx,
    void* const* __restrict__ k_idx_cache_ptrs,
    const __half* __restrict__ w_idx,
    int32_t* __restrict__ out_topk_indices,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk) {
    __shared__ NcDsaTopkSmem smem;
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t sid = d_slot_ids[b];
    if (sid < 0) return;
    const __half* k_idx = reinterpret_cast<const __half*>(k_idx_cache_ptrs[sid]);
    if (!k_idx) return;
    const int32_t pos = d_positions[b];
    const int64_t valid_len64 = (pos >= 0) ? (static_cast<int64_t>(pos) + 1) : 0;
    if (valid_len64 > INT32_MAX) return;
    const int32_t valid_len = static_cast<int32_t>(valid_len64);
    const __half* q_row = q_idx + static_cast<int64_t>(b) * (h_idx * d_idx);
    const __half* w_row = w_idx + static_cast<int64_t>(b) * h_idx;
    int32_t* out_row = out_topk_indices + static_cast<int64_t>(b) * topk;
    nc_dsa_indexer_topk_f16_impl(q_row, k_idx, w_row, out_row, valid_len, h_idx, d_idx, topk, smem);
}

}  // namespace

extern "C" es_status_t es_nc_dsa_indexer_prewarm_scratch(
    int32_t max_batch_size,
    es_stream_t stream) {
    if (max_batch_size <= 0 || max_batch_size > 64) {
        return ES_ERR_INVALID_ARG;
    }
    NcDsaTopkBuffers bufs{};
    if (!nc_dsa_ensure_topk_scratch(
            max_batch_size,
            NC_DSA_TOPK_DPOS_MAX_SCORES,
            true,
            reinterpret_cast<cudaStream_t>(stream),
            &bufs)) {
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

extern "C" es_status_t es_nc_dsa_indexer_topk_f16(
    const void* q_idx,
    const void* k_idx,
    const void* w_idx,
    int32_t* out_topk_indices,
    int32_t num_queries,
    int32_t kv_len,
    int32_t q_pos_offset,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk,
    es_stream_t stream) {
    if (!q_idx || !k_idx || !w_idx || !out_topk_indices) return ES_ERR_INVALID_ARG;
    if (num_queries <= 0 || kv_len <= 0 || h_idx <= 0 || h_idx > 4 ||
        d_idx <= 0 || d_idx > 128 || topk <= 0 || topk > 2048) return ES_ERR_INVALID_ARG;

    const dim3 block(256, 1, 1);
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (kv_len > topk) {
        NcDsaTopkBuffers bufs{};
        if (nc_dsa_ensure_topk_scratch(num_queries, kv_len, false, cu_stream, &bufs)) {
            if (cudaMemsetAsync(
                    bufs.states,
                    0,
                    static_cast<size_t>(num_queries) * sizeof(NcDsaRadixState),
                    cu_stream) != cudaSuccess) {
                (void)cudaGetLastError();
                return ES_ERR_CUDA;
            }
            const int32_t max_tiles = (kv_len + 255) / 256;
            int32_t target_splits = (num_queries == 1) ? NC_DSA_RADIX_MAX_CTAS : ((188 + num_queries - 1) / num_queries);
            if (target_splits > NC_DSA_RADIX_MAX_CTAS) target_splits = NC_DSA_RADIX_MAX_CTAS;
            if (target_splits < 1) target_splits = 1;
            const int32_t splits = (max_tiles < target_splits) ? max_tiles : target_splits;
            const dim3 score_grid(static_cast<uint32_t>(splits), static_cast<uint32_t>(num_queries), 1);
            const dim3 sel_grid(static_cast<uint32_t>(num_queries), 1, 1);
            nc_dsa_indexer_score_f16_kernel<<<score_grid, block, 0, cu_stream>>>(
                reinterpret_cast<const __half*>(q_idx),
                reinterpret_cast<const __half*>(k_idx),
                reinterpret_cast<const __half*>(w_idx),
                bufs.scores,
                bufs.states,
                kv_len,
                q_pos_offset,
                h_idx,
                d_idx,
                topk);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_dsa_radix_select_kernel<0, NC_DSA_RADIX_BINS0, 21><<<sel_grid, block, 0, cu_stream>>>(
                bufs.states, kv_len, q_pos_offset, topk);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_dsa_radix_hist_f32_kernel<1, NC_DSA_RADIX_BINS1, 10><<<score_grid, block, 0, cu_stream>>>(
                bufs.scores, bufs.states, kv_len, q_pos_offset, topk);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_dsa_radix_select_kernel<1, NC_DSA_RADIX_BINS1, 10><<<sel_grid, block, 0, cu_stream>>>(
                bufs.states, kv_len, q_pos_offset, topk);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_dsa_radix_hist_f32_kernel<2, NC_DSA_RADIX_BINS2, 0><<<score_grid, block, 0, cu_stream>>>(
                bufs.scores, bufs.states, kv_len, q_pos_offset, topk);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_dsa_radix_select_kernel<2, NC_DSA_RADIX_BINS2, 0><<<sel_grid, block, 0, cu_stream>>>(
                bufs.states, kv_len, q_pos_offset, topk);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_dsa_radix_gather_f32_kernel<<<score_grid, block, 0, cu_stream>>>(
                bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx,
                kv_len, q_pos_offset, topk);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_dsa_radix_finalize_sort_kernel<<<sel_grid, block, 0, cu_stream>>>(
                bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx,
                out_topk_indices, kv_len, q_pos_offset, topk, splits);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }

    const dim3 grid(static_cast<uint32_t>(num_queries), 1, 1);
    nc_dsa_indexer_topk_f16_kernel<<<grid, block, 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_idx),
        reinterpret_cast<const __half*>(k_idx),
        reinterpret_cast<const __half*>(w_idx),
        out_topk_indices,
        kv_len,
        q_pos_offset,
        h_idx,
        d_idx,
        topk);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}


extern "C" es_status_t es_nc_dsa_indexer_topk_batched_dpos_f16(
    const void* q_idx,
    void* const* k_idx_cache_ptrs,
    const void* weights,
    int32_t* out_topk,
    const int32_t* d_slot_ids,
    const int32_t* d_positions,
    int32_t batch_size,
    int32_t h_idx,
    int32_t d_idx,
    int32_t topk,
    es_stream_t stream) {
    if (!q_idx || !k_idx_cache_ptrs || !weights || !out_topk || !d_slot_ids || !d_positions) return ES_ERR_INVALID_ARG;
    if (batch_size <= 0 || h_idx <= 0 || h_idx > 4 ||
        d_idx <= 0 || d_idx > 128 || topk <= 0 || topk > 2048) return ES_ERR_INVALID_ARG;
    const dim3 block(256, 1, 1);
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    NcDsaTopkBuffers bufs{};
    if (nc_dsa_ensure_topk_scratch(batch_size, NC_DSA_TOPK_DPOS_MAX_SCORES, true, cu_stream, &bufs)) {
        if (cudaMemsetAsync(
                bufs.states,
                0,
                static_cast<size_t>(batch_size) * sizeof(NcDsaRadixState),
                cu_stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return ES_ERR_CUDA;
        }
        int32_t splits = (batch_size == 1) ? NC_DSA_RADIX_MAX_CTAS : ((188 + batch_size - 1) / batch_size);
        if (splits > NC_DSA_RADIX_MAX_CTAS) splits = NC_DSA_RADIX_MAX_CTAS;
        if (splits < 8) splits = 8;
        const dim3 score_grid(static_cast<uint32_t>(splits), static_cast<uint32_t>(batch_size), 1);
        const dim3 sel_grid(1, static_cast<uint32_t>(batch_size), 1);
        nc_dsa_indexer_score_batched_dpos_f16_kernel<<<score_grid, block, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(q_idx),
            k_idx_cache_ptrs,
            reinterpret_cast<const __half*>(weights),
            bufs.scores,
            bufs.states,
            d_slot_ids,
            d_positions,
            h_idx,
            d_idx,
            topk,
            NC_DSA_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_dsa_radix_select_dpos_kernel<0, NC_DSA_RADIX_BINS0, 21><<<sel_grid, block, 0, cu_stream>>>(
            k_idx_cache_ptrs, bufs.states, d_slot_ids, d_positions, topk, NC_DSA_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_dsa_radix_hist_dpos_f32_kernel<1, NC_DSA_RADIX_BINS1, 10><<<score_grid, block, 0, cu_stream>>>(
            k_idx_cache_ptrs, bufs.scores, bufs.states, d_slot_ids, d_positions, topk, NC_DSA_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_dsa_radix_select_dpos_kernel<1, NC_DSA_RADIX_BINS1, 10><<<sel_grid, block, 0, cu_stream>>>(
            k_idx_cache_ptrs, bufs.states, d_slot_ids, d_positions, topk, NC_DSA_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_dsa_radix_hist_dpos_f32_kernel<2, NC_DSA_RADIX_BINS2, 0><<<score_grid, block, 0, cu_stream>>>(
            k_idx_cache_ptrs, bufs.scores, bufs.states, d_slot_ids, d_positions, topk, NC_DSA_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_dsa_radix_select_dpos_kernel<2, NC_DSA_RADIX_BINS2, 0><<<sel_grid, block, 0, cu_stream>>>(
            k_idx_cache_ptrs, bufs.states, d_slot_ids, d_positions, topk, NC_DSA_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_dsa_radix_gather_dpos_f32_kernel<<<score_grid, block, 0, cu_stream>>>(
            k_idx_cache_ptrs, bufs.scores, bufs.states, bufs.cand_scores, bufs.cand_idx,
            d_slot_ids, d_positions, topk, NC_DSA_TOPK_DPOS_MAX_SCORES);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        nc_dsa_radix_finalize_dpos_kernel<<<sel_grid, block, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(q_idx),
            k_idx_cache_ptrs,
            reinterpret_cast<const __half*>(weights),
            bufs.scores,
            bufs.states,
            bufs.cand_scores,
            bufs.cand_idx,
            out_topk,
            d_slot_ids,
            d_positions,
            h_idx,
            d_idx,
            topk,
            NC_DSA_TOPK_DPOS_MAX_SCORES,
            splits);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    const dim3 grid(1, static_cast<uint32_t>(batch_size), 1);
    nc_dsa_indexer_topk_batched_dpos_f16_kernel<<<grid, block, 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_idx),
        k_idx_cache_ptrs,
        reinterpret_cast<const __half*>(weights),
        out_topk,
        d_slot_ids,
        d_positions,
        h_idx,
        d_idx,
        topk);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

