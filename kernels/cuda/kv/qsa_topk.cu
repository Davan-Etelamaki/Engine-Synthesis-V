#include "es_kernels/kv_cache.h"
#include "common/es_pdl.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int32_t QSA_IDX_DIM = 64;
constexpr int32_t QSA_SH_MAX_PAGES = 8192;
constexpr int32_t QSA_STAGE2_MAX_CAND = 4096;
constexpr int32_t QSA_STAGE1_MAX_B = 8;
constexpr float QSA_SCORE_BOUND = 1e30f;
constexpr float QSA_USED_SENTINEL = -3.402823466e+38f;

__device__ float g_qsa_cand_scores[QSA_STAGE1_MAX_B * QSA_STAGE2_MAX_CAND];
__device__ int32_t g_qsa_cand_pages[QSA_STAGE1_MAX_B * QSA_STAGE2_MAX_CAND];

__device__ __forceinline__ float qsa_sanitize_score(float v) {
    if (v > QSA_SCORE_BOUND) return QSA_SCORE_BOUND;
    if (v >= -QSA_SCORE_BOUND) return v;
    return -QSA_SCORE_BOUND;
}

__device__ __forceinline__ bool qsa_score_better(
    float sc, int32_t p, float best_sc, int32_t best_p)
{
    if (p < 0) return false;
    if (best_p < 0) return true;
    return (sc > best_sc) || (sc == best_sc && p < best_p);
}

// Order-preserving float32 -> descending uint32 key (bucket 0 = largest score).
// Normalizes -0.0f to +0.0f so equal IEEE-754 scores map to identical keys.
__device__ __forceinline__ uint32_t qsa_float_to_desc_key(float x) {
    if (x == 0.0f) x = 0.0f;
    uint32_t u = __float_as_uint(x);
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
    return ~(u ^ mask);
}

// Vectorized 128-bit (uint4 = 16B) page scoring helpers for 128B coalescing.
__device__ __forceinline__ float qsa_score_v1_page(
    const __nv_fp8_e4m3* __restrict__ kp,
    const float* __restrict__ sh_q)
{
    const uint4* kp4 = reinterpret_cast<const uint4*>(kp);
    float dot = 0.0f;
    #pragma unroll 1
    for (int g = 0; g < QSA_IDX_DIM / 16; ++g) {
        const uint4 v = __ldg(kp4 + g);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        const int base = g * 16;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            __nv_fp8_e4m3 f0, f1, f2, f3;
            f0.__x = static_cast<uint8_t>(u);
            f1.__x = static_cast<uint8_t>(u >> 8);
            f2.__x = static_cast<uint8_t>(u >> 16);
            f3.__x = static_cast<uint8_t>(u >> 24);
            dot = fmaf(sh_q[base + w * 4 + 0], (float)f0, dot);
            dot = fmaf(sh_q[base + w * 4 + 1], (float)f1, dot);
            dot = fmaf(sh_q[base + w * 4 + 2], (float)f2, dot);
            dot = fmaf(sh_q[base + w * 4 + 3], (float)f3, dot);
        }
    }
    return qsa_sanitize_score(dot);
}

__device__ __forceinline__ float qsa_score_v2_page(
    const half* __restrict__ k_min,
    const float* __restrict__ sh_q)
{
    const uint4* kmin4 = reinterpret_cast<const uint4*>(k_min);
    const uint4* kmax4 = reinterpret_cast<const uint4*>(k_min + QSA_IDX_DIM);
    float score = 0.0f;
    #pragma unroll 1
    for (int g = 0; g < QSA_IDX_DIM / 8; ++g) {
        const uint4 mn = __ldg(kmin4 + g);
        const uint4 mx = __ldg(kmax4 + g);
        const uint32_t mnw[4] = {mn.x, mn.y, mn.z, mn.w};
        const uint32_t mxw[4] = {mx.x, mx.y, mx.z, mx.w};
        const int base = g * 8;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float2 kmn = __half22float2(*reinterpret_cast<const half2*>(&mnw[w]));
            const float2 kmx = __half22float2(*reinterpret_cast<const half2*>(&mxw[w]));
            const float q0 = sh_q[base + w * 2 + 0];
            const float q1 = sh_q[base + w * 2 + 1];
            score += fmaxf(q0 * kmn.x, q0 * kmx.x);
            score += fmaxf(q1 * kmn.y, q1 * kmx.y);
        }
    }
    return qsa_sanitize_score(score);
}

__device__ __forceinline__ float qsa_score_v3_page(
    const half* __restrict__ k_min,
    const float* __restrict__ sh_q_min,
    const float* __restrict__ sh_q_max)
{
    const uint4* kmin4 = reinterpret_cast<const uint4*>(k_min);
    const uint4* kmax4 = reinterpret_cast<const uint4*>(k_min + QSA_IDX_DIM);
    float score = 0.0f;
    #pragma unroll 1
    for (int g = 0; g < QSA_IDX_DIM / 8; ++g) {
        const uint4 mn = __ldg(kmin4 + g);
        const uint4 mx = __ldg(kmax4 + g);
        const uint32_t mnw[4] = {mn.x, mn.y, mn.z, mn.w};
        const uint32_t mxw[4] = {mx.x, mx.y, mx.z, mx.w};
        const int base = g * 8;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float2 kmn = __half22float2(*reinterpret_cast<const half2*>(&mnw[w]));
            const float2 kmx = __half22float2(*reinterpret_cast<const half2*>(&mxw[w]));
            const float qmn0 = sh_q_min[base + w * 2 + 0];
            const float qmx0 = sh_q_max[base + w * 2 + 0];
            const float qmn1 = sh_q_min[base + w * 2 + 1];
            const float qmx1 = sh_q_max[base + w * 2 + 1];
            score += fmaxf(fmaxf(qmn0 * kmn.x, qmn0 * kmx.x), fmaxf(qmx0 * kmn.x, qmx0 * kmx.x));
            score += fmaxf(fmaxf(qmn1 * kmn.y, qmn1 * kmx.y), fmaxf(qmx1 * kmn.y, qmx1 * kmx.y));
        }
    }
    return qsa_sanitize_score(score);
}

// 3-pass 11-bit AIR radix Top-K selector (11 + 11 + 10 = 32 bits).
// Selects exact top `need_k` indices in [0, n_items) with lowest-index tie-breaking
// (matching qsa_score_better), writing chosen indices into out_indices[0..need_k-1].
template <typename ScoreFn>
__device__ void qsa_radix_select_topk(
    int32_t n_items,
    int32_t need_k,
    int32_t* out_indices,
    uint32_t* sh_hist,
    ScoreFn score_fn)
{
    __shared__ uint32_t sh_wscan[32];
    __shared__ uint32_t sh_thresh_bkt;
    __shared__ int32_t sh_strict_cnt;
    __shared__ int32_t sh_out_cnt;
    __shared__ int32_t sh_block_cnt;

    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = nthreads >> 5;

    if (need_k <= 0) return;
    if (tid == 0) sh_out_cnt = 0;
    __syncthreads();

    uint32_t prefix = 0u;
    uint32_t prefix_mask = 0u;
    int32_t rem_k = need_k;

    for (int pass = 0; pass < 3; ++pass) {
        const int start_bit = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const uint32_t num_buckets = (pass < 2) ? 2048u : 1024u;
        const uint32_t bucket_mask = num_buckets - 1u;

        for (uint32_t b = (uint32_t)tid; b < num_buckets; b += (uint32_t)nthreads) {
            sh_hist[b] = 0u;
        }
        if (tid == 0) {
            sh_thresh_bkt = num_buckets;
            sh_strict_cnt = 0;
        }
        __syncthreads();

        for (int i = tid; i < n_items; i += nthreads) {
            float sc = score_fn(i);
            if (sc > QSA_USED_SENTINEL) {
                uint32_t key = qsa_float_to_desc_key(sc);
                if ((key & prefix_mask) == prefix) {
                    uint32_t bkt = (key >> start_bit) & bucket_mask;
                    atomicAdd(&sh_hist[bkt], 1u);
                }
            }
        }
        __syncthreads();

        // Block-wide exclusive prefix sum over sh_hist[0..num_buckets-1] to locate threshold bucket.
        const uint32_t per_t = (num_buckets + (uint32_t)nthreads - 1u) / (uint32_t)nthreads;
        const uint32_t b_start = (uint32_t)tid * per_t;
        const uint32_t b_end = (b_start + per_t < num_buckets) ? (b_start + per_t) : num_buckets;
        uint32_t t_sum = 0u;
        for (uint32_t b = b_start; b < b_end; ++b) t_sum += sh_hist[b];

        uint32_t t_incl = t_sum;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, t_incl, d);
            if (lane >= d) t_incl += prev;
        }
        if (lane == 31) sh_wscan[warp_id] = t_incl;
        __syncthreads();

        if (warp_id == 0) {
            uint32_t wv = (lane < num_warps) ? sh_wscan[lane] : 0u;
            uint32_t wincl = wv;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, wincl, d);
                if (lane >= d) wincl += prev;
            }
            if (lane < num_warps) sh_wscan[lane] = wincl - wv;
        }
        __syncthreads();

        uint32_t excl = sh_wscan[warp_id] + (t_incl - t_sum);
        for (uint32_t b = b_start; b < b_end; ++b) {
            uint32_t next = excl + sh_hist[b];
            if (excl < (uint32_t)rem_k && next >= (uint32_t)rem_k) {
                sh_thresh_bkt = b;
                sh_strict_cnt = (int32_t)excl;
            }
            excl = next;
        }
        if (b_start < num_buckets && b_end == num_buckets && excl < (uint32_t)rem_k) {
            sh_thresh_bkt = num_buckets;
            sh_strict_cnt = (int32_t)excl;
        }
        __syncthreads();

        const uint32_t thresh_bkt = sh_thresh_bkt;
        const int32_t strict_cnt = sh_strict_cnt;
        if (strict_cnt > 0) {
            for (int i = tid; i < n_items; i += nthreads) {
                float sc = score_fn(i);
                if (sc > QSA_USED_SENTINEL) {
                    uint32_t key = qsa_float_to_desc_key(sc);
                    if ((key & prefix_mask) == prefix) {
                        uint32_t bkt = (key >> start_bit) & bucket_mask;
                        if (bkt < thresh_bkt) {
                            int32_t pos = atomicAdd(&sh_out_cnt, 1);
                            if (pos < need_k) out_indices[pos] = i;
                        }
                    }
                }
            }
            __syncthreads();
        }

        rem_k -= strict_cnt;
        if (rem_k <= 0 || thresh_bkt >= num_buckets) {
            break;
        }
        prefix |= (thresh_bkt << start_bit);
        prefix_mask |= (bucket_mask << start_bit);
        __syncthreads();
    }

    // Exact lowest-index tie-breaking for elements sharing the final 32-bit threshold score.
    int32_t out_base = sh_out_cnt;
    if (rem_k > 0 && prefix_mask == 0xFFFFFFFFu) {
        for (int base = 0; base < n_items && rem_k > 0; base += nthreads) {
            int i = base + tid;
            bool match = false;
            if (i < n_items) {
                float sc = score_fn(i);
                if (sc > QSA_USED_SENTINEL && qsa_float_to_desc_key(sc) == prefix) {
                    match = true;
                }
            }
            uint32_t wmask = __ballot_sync(0xFFFFFFFFu, match);
            int w_cnt = __popc(wmask);
            if (lane == 0) sh_wscan[warp_id] = (uint32_t)w_cnt;
            __syncthreads();
            if (warp_id == 0) {
                uint32_t wv = (lane < num_warps) ? sh_wscan[lane] : 0u;
                uint32_t wincl = wv;
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, wincl, d);
                    if (lane >= d) wincl += prev;
                }
                if (lane < num_warps) sh_wscan[lane] = wincl - wv;
                if (lane == num_warps - 1) sh_block_cnt = (int32_t)wincl;
            }
            __syncthreads();
            if (match) {
                uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
                int32_t rank = (int32_t)sh_wscan[warp_id] + __popc(wmask & lane_mask);
                if (rank < rem_k && (out_base + rank) < need_k) {
                    out_indices[out_base + rank] = i;
                }
            }
            int32_t taken = (sh_block_cnt < rem_k) ? sh_block_cnt : rem_k;
            out_base += taken;
            rem_k -= taken;
            __syncthreads();
        }
    }

    for (int i = out_base + tid; i < need_k; i += nthreads) {
        out_indices[i] = -1;
    }
    __syncthreads();
}

__global__ __launch_bounds__(256) void qsa_topk_kernel(
    const half* __restrict__ q_idx,
    const __nv_fp8_e4m3* __restrict__ k_idx,
    const int32_t* __restrict__ d_seqlens,
    int32_t* __restrict__ d_topk_indices,
    int32_t bsz,
    int32_t top_k,
    int32_t page_size)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_q[QSA_IDX_DIM];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_scores[QSA_SH_MAX_PAGES];

    int b = blockIdx.x;
    if (b >= bsz) {
        es_internal::es_pdl_trigger_block();
        return;
    }
    int tid = threadIdx.x;
    int seqlen = d_seqlens ? d_seqlens[b] : -1;
    // Include the active frontier page (seqlen / page_size) so tokens appended
    // at page boundaries (seqlen % page_size == 0) are always covered.
    int n_pages = (d_seqlens && seqlen >= 0) ? (seqlen / page_size + 1) : 0;
    int k_cap = top_k < 1024 ? top_k : 1024;

    if (!q_idx || !k_idx || n_pages <= k_cap) {
        int eff_k = n_pages < top_k ? n_pages : top_k;
        for (int k = tid; k < top_k; k += blockDim.x) {
            int p = -1;
            if (k < eff_k) {
                p = (n_pages <= top_k) ? k : ((k == 0) ? 0 : (n_pages - eff_k + k));
            }
            d_topk_indices[(int64_t)b * top_k + k] = p;
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    // Compute contiguous page base offset for batch item b
    int64_t base_page = 0;
    for (int j = 0; j < b; ++j) {
        int sj = d_seqlens[j];
        if (sj >= 0) base_page += (sj / page_size + 1);
    }

    // Cache q_idx[b, 0..63] in shared memory
    if (tid < QSA_IDX_DIM) {
        sh_q[tid] = __half2float(q_idx[(int64_t)b * QSA_IDX_DIM + tid]);
    }
    if (tid == 0) {
        // Always pin sink page 0 and active frontier page n_pages - 1
        sh_chosen[0] = 0;
        if (k_cap > 1) sh_chosen[1] = n_pages - 1;
    }
    __syncthreads();

    int start_slot = (k_cap > 1) ? 2 : 1;
    __shared__ uint32_t sh_hist[2048];

    bool use_cached_scores = (n_pages <= QSA_SH_MAX_PAGES);
    if (use_cached_scores) {
        // Compute dot-product scores once per page into shared memory
        for (int p = tid; p < n_pages; p += blockDim.x) {
            if (p == 0 || p == n_pages - 1) {
                sh_scores[p] = QSA_USED_SENTINEL;
            } else {
                sh_scores[p] = qsa_score_v1_page(k_idx + (base_page + p) * QSA_IDX_DIM, sh_q);
            }
        }
        __syncthreads();
        qsa_radix_select_topk(
            n_pages, k_cap - start_slot, sh_chosen + start_slot, sh_hist,
            [&](int p) -> float { return sh_scores[p]; });
    } else {
        qsa_radix_select_topk(
            n_pages, k_cap - start_slot, sh_chosen + start_slot, sh_hist,
            [&](int p) -> float {
                if (p == 0 || p == n_pages - 1) return QSA_USED_SENTINEL;
                return qsa_score_v1_page(k_idx + (base_page + p) * QSA_IDX_DIM, sh_q);
            });
    }

    // Sort chosen page indices ascending via parallel bitonic sort
    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += blockDim.x) {
                int i = ((idx & ~mask) << 1) | (idx & mask);
                int j = i | stride;
                bool ascending = ((i & size) == 0);
                int32_t vi = sh_chosen[i];
                int32_t vj = sh_chosen[j];
                if (ascending ? (vi > vj) : (vi < vj)) {
                    sh_chosen[i] = vj;
                    sh_chosen[j] = vi;
                }
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < top_k; k += blockDim.x) {
        d_topk_indices[(int64_t)b * top_k + k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
    es_internal::es_pdl_trigger_block();
}

__global__ __launch_bounds__(256) void qsa_topk_v2_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_minmax_f16,
    const int32_t* __restrict__ d_seqlens,
    int32_t* __restrict__ d_topk_indices,
    int32_t bsz,
    int32_t max_blocks,
    int32_t q_row_stride,
    int32_t page_size,
    int32_t topk_n)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_q[QSA_IDX_DIM];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_scores[QSA_SH_MAX_PAGES];
    __shared__ uint32_t sh_hist[2048];

    int b = blockIdx.x;
    if (b >= bsz) {
        es_internal::es_pdl_trigger_block();
        return;
    }
    int tid = threadIdx.x;
    int seqlen = d_seqlens ? d_seqlens[b] : -1;
    int n_pages = (d_seqlens && seqlen >= 0) ? (seqlen / page_size + 1) : 0;
    if (n_pages > max_blocks) n_pages = max_blocks;
    int k_cap = topk_n < 1024 ? topk_n : 1024;

    if (!q_f16 || !k_minmax_f16 || n_pages <= k_cap) {
        int eff_k = n_pages < topk_n ? n_pages : topk_n;
        for (int k = tid; k < topk_n; k += blockDim.x) {
            int p = -1;
            if (k < eff_k) {
                p = (n_pages <= topk_n) ? k : ((k == 0) ? 0 : (n_pages - eff_k + k));
            }
            d_topk_indices[(int64_t)b * topk_n + k] = p;
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    int64_t base_page = (int64_t)b * max_blocks;
    const half* q_ptr = q_f16 + (int64_t)b * q_row_stride;

    if (tid < QSA_IDX_DIM) {
        sh_q[tid] = (tid < q_row_stride) ? __half2float(q_ptr[tid]) : 0.0f;
    }
    if (tid == 0) {
        sh_chosen[0] = 0;
        if (k_cap > 1) sh_chosen[1] = n_pages - 1;
    }
    __syncthreads();

    int start_slot = (k_cap > 1) ? 2 : 1;

    bool use_cached_scores = (n_pages <= QSA_SH_MAX_PAGES);
    if (use_cached_scores) {
        for (int p = tid; p < n_pages; p += blockDim.x) {
            if (p == 0 || p == n_pages - 1) {
                sh_scores[p] = QSA_USED_SENTINEL;
            } else {
                sh_scores[p] = qsa_score_v2_page(k_minmax_f16 + (base_page + p) * (2 * QSA_IDX_DIM), sh_q);
            }
        }
        __syncthreads();
        qsa_radix_select_topk(
            n_pages, k_cap - start_slot, sh_chosen + start_slot, sh_hist,
            [&](int p) -> float { return sh_scores[p]; });
    } else {
        qsa_radix_select_topk(
            n_pages, k_cap - start_slot, sh_chosen + start_slot, sh_hist,
            [&](int p) -> float {
                if (p == 0 || p == n_pages - 1) return QSA_USED_SENTINEL;
                return qsa_score_v2_page(k_minmax_f16 + (base_page + p) * (2 * QSA_IDX_DIM), sh_q);
            });
    }

    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += blockDim.x) {
                int i = ((idx & ~mask) << 1) | (idx & mask);
                int j = i | stride;
                bool ascending = ((i & size) == 0);
                int32_t vi = sh_chosen[i];
                int32_t vj = sh_chosen[j];
                if (ascending ? (vi > vj) : (vi < vj)) {
                    sh_chosen[i] = vj;
                    sh_chosen[j] = vi;
                }
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < topk_n; k += blockDim.x) {
        d_topk_indices[(int64_t)b * topk_n + k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
    es_internal::es_pdl_trigger_block();
}

__global__ __launch_bounds__(256) void qsa_topk_v3_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_minmax_f16,
    const int32_t* __restrict__ d_seqlens,
    const int32_t* __restrict__ d_slots,
    int32_t* __restrict__ d_topk_indices,
    int32_t bsz,
    int32_t max_blocks,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t topk_n)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_q_min[QSA_IDX_DIM];
    __shared__ float sh_q_max[QSA_IDX_DIM];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_scores[QSA_SH_MAX_PAGES];
    __shared__ uint32_t sh_hist[2048];

    int b = (int)blockIdx.x;
    if (b >= bsz) {
        es_internal::es_pdl_trigger_block();
        return;
    }
    int tid = (int)threadIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0) {
        for (int k = tid; k < topk_n; k += blockDim.x) {
            d_topk_indices[(int64_t)b * topk_n + k] = -1;
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    int seqlen = d_seqlens ? d_seqlens[b] : -1;
    int n_pages = (d_seqlens && seqlen >= 0) ? (seqlen / page_size + 1) : 0;
    if (n_pages > max_blocks) n_pages = max_blocks;
    int k_cap = topk_n < 1024 ? topk_n : 1024;

    if (!q_f16 || !k_minmax_f16 || n_pages <= k_cap) {
        int eff_k = n_pages < topk_n ? n_pages : topk_n;
        for (int k = tid; k < topk_n; k += blockDim.x) {
            int p = -1;
            if (k < eff_k) {
                p = (n_pages <= topk_n) ? k : ((k == 0) ? 0 : (n_pages - eff_k + k));
            }
            d_topk_indices[(int64_t)b * topk_n + k] = p;
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    int64_t base_page = (int64_t)slot * max_blocks;
    int64_t q_row_stride = (int64_t)num_q_heads * head_dim;
    const half* q_ptr = q_f16 + (int64_t)b * q_row_stride;

    if (tid < QSA_IDX_DIM) {
        int per_h = QSA_IDX_DIM / num_kv_heads;
        if (per_h < 1) per_h = 1;
        int d_step = head_dim / per_h;
        if (d_step < 1) d_step = 1;
        int h = tid / per_h;
        int j = tid - h * per_h;
        int dim_idx = j * d_step;
        if (h < num_kv_heads && dim_idx < head_dim) {
            int gqa_ratio = num_q_heads / num_kv_heads;
            int qh0 = h * gqa_ratio;
            float qmn = __half2float(q_ptr[(int64_t)qh0 * head_dim + dim_idx]);
            float qmx = qmn;
            for (int g = 1; g < gqa_ratio; ++g) {
                float qv = __half2float(q_ptr[(int64_t)(qh0 + g) * head_dim + dim_idx]);
                qmn = fminf(qmn, qv);
                qmx = fmaxf(qmx, qv);
            }
            sh_q_min[tid] = qmn;
            sh_q_max[tid] = qmx;
        } else {
            sh_q_min[tid] = 0.0f;
            sh_q_max[tid] = 0.0f;
        }
    }

    // Always pin sink page 0 and the last 2 active frontier pages.
    int start_slot = (k_cap >= 3) ? 3 : ((k_cap >= 2) ? 2 : 1);
    if (tid == 0) {
        sh_chosen[0] = 0;
        if (k_cap >= 2) sh_chosen[1] = n_pages - 1;
        if (k_cap >= 3) sh_chosen[2] = n_pages - 2;
    }
    __syncthreads();

    bool use_cached_scores = (n_pages <= QSA_SH_MAX_PAGES);
    if (use_cached_scores) {
        for (int p = tid; p < n_pages; p += blockDim.x) {
            bool pinned = (p == 0) ||
                          (k_cap >= 2 && p == n_pages - 1) ||
                          (k_cap >= 3 && p == n_pages - 2);
            if (pinned) {
                sh_scores[p] = QSA_USED_SENTINEL;
            } else {
                sh_scores[p] = qsa_score_v3_page(
                    k_minmax_f16 + (base_page + p) * (2 * QSA_IDX_DIM), sh_q_min, sh_q_max);
            }
        }
        __syncthreads();
        qsa_radix_select_topk(
            n_pages, k_cap - start_slot, sh_chosen + start_slot, sh_hist,
            [&](int p) -> float { return sh_scores[p]; });
    } else {
        qsa_radix_select_topk(
            n_pages, k_cap - start_slot, sh_chosen + start_slot, sh_hist,
            [&](int p) -> float {
                bool pinned = (p == 0) ||
                              (k_cap >= 2 && p == n_pages - 1) ||
                              (k_cap >= 3 && p == n_pages - 2);
                if (pinned) return QSA_USED_SENTINEL;
                return qsa_score_v3_page(
                    k_minmax_f16 + (base_page + p) * (2 * QSA_IDX_DIM), sh_q_min, sh_q_max);
            });
    }

    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += blockDim.x) {
                int i = ((idx & ~mask) << 1) | (idx & mask);
                int j = i | stride;
                bool ascending = ((i & size) == 0);
                int32_t vi = sh_chosen[i];
                int32_t vj = sh_chosen[j];
                if (ascending ? (vi > vj) : (vi < vj)) {
                    sh_chosen[i] = vj;
                    sh_chosen[j] = vi;
                }
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < topk_n; k += blockDim.x) {
        d_topk_indices[(int64_t)b * topk_n + k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
    es_internal::es_pdl_trigger_block();
}

// ---------------------------------------------------------------------------
// 2-Stage Multi-CTA Parallel Page Scorer + Block-Top-K Selection for 393k+ contexts
// (max_blocks > QSA_SH_MAX_PAGES). Scales across all SMs instead of single-CTA O(top_k*N).
// ---------------------------------------------------------------------------
template <bool IS_V3>
__global__ __launch_bounds__(256) void qsa_topk_stage1_chunk_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_minmax_f16,
    const int32_t* __restrict__ d_seqlens,
    const int32_t* __restrict__ d_slots,
    int32_t bsz,
    int32_t max_blocks,
    int32_t q_row_stride_or_nqh,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t k_cap,
    int32_t num_chunks,
    int32_t chunk_pages)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_q_min[QSA_IDX_DIM];
    __shared__ float sh_q_max[QSA_IDX_DIM];
    __shared__ float sh_scores[QSA_SH_MAX_PAGES];
    __shared__ int32_t sh_chosen_lp[1024];
    __shared__ uint32_t sh_hist[2048];

    const int chunk_id = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (b >= bsz || chunk_id >= num_chunks) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    const int cand_base = b * QSA_STAGE2_MAX_CAND + chunk_id * k_cap;
    const int slot = IS_V3 ? (d_slots ? d_slots[b] : b) : b;
    const int seqlen = d_seqlens ? d_seqlens[b] : -1;
    int n_pages = (d_seqlens && seqlen >= 0) ? (seqlen / page_size + 1) : 0;
    if (n_pages > max_blocks) n_pages = max_blocks;

    const int p_start = chunk_id * chunk_pages;
    int p_end = p_start + chunk_pages;
    if (p_end > n_pages) p_end = n_pages;
    const int local_n = (p_end > p_start) ? (p_end - p_start) : 0;

    if (slot < 0 || !q_f16 || !k_minmax_f16 || n_pages <= k_cap || local_n <= 0) {
        for (int k = tid; k < k_cap; k += blockDim.x) {
            g_qsa_cand_scores[cand_base + k] = QSA_USED_SENTINEL;
            g_qsa_cand_pages[cand_base + k] = -1;
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    if constexpr (IS_V3) {
        int num_q_heads = q_row_stride_or_nqh;
        const half* q_ptr = q_f16 + (int64_t)b * num_q_heads * head_dim;
        if (tid < QSA_IDX_DIM) {
            int per_h = QSA_IDX_DIM / num_kv_heads;
            if (per_h < 1) per_h = 1;
            int d_step = head_dim / per_h;
            if (d_step < 1) d_step = 1;
            int h = tid / per_h;
            int j = tid - h * per_h;
            int dim_idx = j * d_step;
            if (h < num_kv_heads && dim_idx < head_dim) {
                int gqa_ratio = num_q_heads / num_kv_heads;
                int qh0 = h * gqa_ratio;
                float qmn = __half2float(q_ptr[(int64_t)qh0 * head_dim + dim_idx]);
                float qmx = qmn;
                for (int g = 1; g < gqa_ratio; ++g) {
                    float qv = __half2float(q_ptr[(int64_t)(qh0 + g) * head_dim + dim_idx]);
                    qmn = fminf(qmn, qv);
                    qmx = fmaxf(qmx, qv);
                }
                sh_q_min[tid] = qmn;
                sh_q_max[tid] = qmx;
            } else {
                sh_q_min[tid] = 0.0f;
                sh_q_max[tid] = 0.0f;
            }
        }
    } else {
        int q_row_stride = q_row_stride_or_nqh;
        const half* q_ptr = q_f16 + (int64_t)b * q_row_stride;
        if (tid < QSA_IDX_DIM) {
            sh_q_min[tid] = (tid < q_row_stride) ? __half2float(q_ptr[tid]) : 0.0f;
        }
    }
    __syncthreads();

    const int64_t base_page = (int64_t)slot * max_blocks;
    for (int lp = tid; lp < local_n; lp += blockDim.x) {
        int p = p_start + lp;
        bool pinned = IS_V3
            ? ((p == 0) || (k_cap >= 2 && p == n_pages - 1) || (k_cap >= 3 && p == n_pages - 2))
            : ((p == 0) || (k_cap >= 2 && p == n_pages - 1));
        if (pinned) {
            sh_scores[lp] = QSA_USED_SENTINEL;
        } else {
            const half* k_min = k_minmax_f16 + (base_page + p) * (2 * QSA_IDX_DIM);
            if constexpr (IS_V3) {
                sh_scores[lp] = qsa_score_v3_page(k_min, sh_q_min, sh_q_max);
            } else {
                sh_scores[lp] = qsa_score_v2_page(k_min, sh_q_min);
            }
        }
    }
    __syncthreads();

    const int take_n = (local_n < k_cap) ? local_n : k_cap;
    qsa_radix_select_topk(
        local_n, take_n, sh_chosen_lp, sh_hist,
        [&](int lp) -> float { return sh_scores[lp]; });
    for (int s = tid; s < take_n; s += blockDim.x) {
        int32_t lp = sh_chosen_lp[s];
        if (lp >= 0 && lp < local_n) {
            g_qsa_cand_scores[cand_base + s] = sh_scores[lp];
            g_qsa_cand_pages[cand_base + s] = p_start + lp;
        } else {
            g_qsa_cand_scores[cand_base + s] = QSA_USED_SENTINEL;
            g_qsa_cand_pages[cand_base + s] = -1;
        }
    }
    for (int s = take_n + tid; s < k_cap; s += blockDim.x) {
        g_qsa_cand_scores[cand_base + s] = QSA_USED_SENTINEL;
        g_qsa_cand_pages[cand_base + s] = -1;
    }
    es_internal::es_pdl_trigger_block();
}

template <bool IS_V3>
__global__ __launch_bounds__(256) void qsa_topk_stage2_merge_kernel(
    const int32_t* __restrict__ d_seqlens,
    const int32_t* __restrict__ d_slots,
    int32_t* __restrict__ d_topk_indices,
    int32_t bsz,
    int32_t max_blocks,
    int32_t page_size,
    int32_t topk_n,
    int32_t k_cap,
    int32_t num_chunks,
    bool has_inputs)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_scores[QSA_STAGE2_MAX_CAND];
    __shared__ int32_t sh_pages[QSA_STAGE2_MAX_CAND];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];
    __shared__ int32_t sh_warp_ci[32];

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (b >= bsz) {
        es_internal::es_pdl_trigger_block();
        return;
    }
    if constexpr (IS_V3) {
        int slot = d_slots ? d_slots[b] : b;
        if (slot < 0) {
            for (int k = tid; k < topk_n; k += blockDim.x) {
                d_topk_indices[(int64_t)b * topk_n + k] = -1;
            }
            es_internal::es_pdl_trigger_block();
            return;
        }
    }

    int seqlen = d_seqlens ? d_seqlens[b] : -1;
    int n_pages = (d_seqlens && seqlen >= 0) ? (seqlen / page_size + 1) : 0;
    if (n_pages > max_blocks) n_pages = max_blocks;

    if (!has_inputs || n_pages <= k_cap) {
        int eff_k = n_pages < topk_n ? n_pages : topk_n;
        for (int k = tid; k < topk_n; k += blockDim.x) {
            int p = -1;
            if (k < eff_k) {
                p = (n_pages <= topk_n) ? k : ((k == 0) ? 0 : (n_pages - eff_k + k));
            }
            d_topk_indices[(int64_t)b * topk_n + k] = p;
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    const int total_cand = num_chunks * k_cap;
    const int cand_base = b * QSA_STAGE2_MAX_CAND;
    for (int i = tid; i < total_cand; i += blockDim.x) {
        sh_scores[i] = g_qsa_cand_scores[cand_base + i];
        sh_pages[i] = g_qsa_cand_pages[cand_base + i];
    }

    int start_slot = IS_V3
        ? ((k_cap >= 3) ? 3 : ((k_cap >= 2) ? 2 : 1))
        : ((k_cap >= 2) ? 2 : 1);
    if (tid == 0) {
        sh_chosen[0] = 0;
        if (k_cap >= 2) sh_chosen[1] = n_pages - 1;
        if (IS_V3 && k_cap >= 3) sh_chosen[2] = n_pages - 2;
    }
    __syncthreads();

    const int num_warps = blockDim.x >> 5;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    for (int out_slot = start_slot; out_slot < k_cap; ++out_slot) {
        float best_score = QSA_USED_SENTINEL;
        int32_t best_page = -1;
        int32_t best_ci = -1;
        for (int ci = tid; ci < total_cand; ci += blockDim.x) {
            float sc = sh_scores[ci];
            int32_t pg = sh_pages[ci];
            if (pg >= 0 && sc > QSA_USED_SENTINEL && qsa_score_better(sc, pg, best_score, best_page)) {
                best_score = sc;
                best_page = pg;
                best_ci = ci;
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
            int32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_ci, m);
            if (qsa_score_better(ov, oi, best_score, best_page)) {
                best_score = ov;
                best_page = oi;
                best_ci = oc;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_page;
            sh_warp_ci[warp_id] = best_ci;
        }
        __syncthreads();
        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : QSA_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            int32_t wc = (lane < num_warps) ? sh_warp_ci[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                int32_t oc = __shfl_xor_sync(0xFFFFFFFFu, wc, m);
                if (qsa_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                    wc = oc;
                }
            }
            if (lane == 0) {
                sh_chosen[out_slot] = wi;
                if (wc >= 0 && wc < total_cand) {
                    sh_scores[wc] = QSA_USED_SENTINEL;
                    sh_pages[wc] = -1;
                }
            }
        }
        __syncthreads();
    }

    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += blockDim.x) {
                int i = ((idx & ~mask) << 1) | (idx & mask);
                int j = i | stride;
                bool ascending = ((i & size) == 0);
                int32_t vi = sh_chosen[i];
                int32_t vj = sh_chosen[j];
                if (ascending ? (vi > vj) : (vi < vj)) {
                    sh_chosen[i] = vj;
                    sh_chosen[j] = vi;
                }
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < topk_n; k += blockDim.x) {
        d_topk_indices[(int64_t)b * topk_n + k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
    es_internal::es_pdl_trigger_block();
}

}  // namespace

extern "C" {

es_status_t es_qsa_topk_v3(
    const void* q_f16,
    const void* k_minmax_f16,
    const int32_t* d_seqlens,
    const int32_t* d_slots,
    int32_t* d_topk_indices,
    int32_t bsz,
    int32_t max_blocks,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t topk_n,
    es_stream_t stream)
{
    if (!d_topk_indices || bsz <= 0 || max_blocks <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || page_size <= 0 || topk_n <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int threads = 256;
    int k_cap = topk_n < 1024 ? topk_n : 1024;
    if (max_blocks > QSA_SH_MAX_PAGES && bsz <= QSA_STAGE1_MAX_B) {
        int max_chunks = QSA_STAGE2_MAX_CAND / k_cap;
        int min_chunks = (max_blocks + QSA_SH_MAX_PAGES - 1) / QSA_SH_MAX_PAGES;
        if (min_chunks <= max_chunks) {
            int want = (max_blocks + 511) / 512;
            int num_chunks = want < min_chunks ? min_chunks : (want > max_chunks ? max_chunks : want);
            int chunk_pages = (max_blocks + num_chunks - 1) / num_chunks;
            cudaError_t err = es_internal::launch_kernel_pdl(
                qsa_topk_stage1_chunk_kernel<true>,
                dim3((unsigned)num_chunks, (unsigned)bsz, 1), dim3((unsigned)threads, 1, 1),
                0, (cudaStream_t)stream,
                (const half*)q_f16, (const half*)k_minmax_f16, d_seqlens, d_slots,
                bsz, max_blocks, num_q_heads, num_kv_heads, head_dim, page_size, k_cap, num_chunks, chunk_pages);
            if (err != cudaSuccess) return ES_ERR_CUDA;
            err = es_internal::launch_kernel_pdl(
                qsa_topk_stage2_merge_kernel<true>,
                dim3((unsigned)bsz, 1, 1), dim3((unsigned)threads, 1, 1),
                0, (cudaStream_t)stream,
                d_seqlens, d_slots, d_topk_indices,
                bsz, max_blocks, page_size, topk_n, k_cap, num_chunks,
                (q_f16 != nullptr && k_minmax_f16 != nullptr));
            return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
    }
    return es_internal::launch_kernel_pdl(
               qsa_topk_v3_kernel, dim3((unsigned)bsz, 1, 1), dim3((unsigned)threads, 1, 1), 0, (cudaStream_t)stream,
               (const half*)q_f16, (const half*)k_minmax_f16, d_seqlens, d_slots, d_topk_indices,
               bsz, max_blocks, num_q_heads, num_kv_heads, head_dim, page_size, topk_n) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

}  // extern "C"
