// Photon tail append, page selection, and pillar score/top-k kernels.

#include "es_kernels/kv_cache.h"
#include "common/es_stream_scratch.cuh"
#include "photon_internal.cuh"
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>

using namespace es_internal_photon;

namespace {

__device__ __forceinline__ float photon_sanitize_score(float v) {
    if (v > PHOTON_SCORE_BOUND) return PHOTON_SCORE_BOUND;
    if (v >= -PHOTON_SCORE_BOUND) return v;
    return -PHOTON_SCORE_BOUND;
}

__device__ __forceinline__ bool photon_score_better(
    float sc, int32_t p, float best_sc, int32_t best_p)
{
    if (p < 0) return false;
    if (best_p < 0) return true;
    return (sc > best_sc) || (sc == best_sc && p < best_p);
}

// Graph-safe ring-buffer append for PHOTON uncompressed fine tail.
// Copies k_new[r, h, d] / v_new[r, h, d] -> k_fine_ring[pos % tail_cap, h, d] / v_fine_ring[...].
__global__ void photon_tail_append_f16_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_fine_ring,
    half* __restrict__ v_fine_ring,
    const int32_t* __restrict__ d_positions,
    int32_t rows,
    int32_t tail_cap,
    int32_t num_kv_heads,
    int32_t head_dim)
{
    int32_t r = (int32_t)blockIdx.x;
    int32_t h = (int32_t)blockIdx.y;
    if (r >= rows || h >= num_kv_heads) return;

    int32_t pos = d_positions ? d_positions[r] : r;
    if (pos < 0) return;
    int32_t slot_idx = pos % tail_cap;

    int64_t src_off = ((int64_t)r * num_kv_heads + h) * head_dim;
    int64_t dst_off = ((int64_t)slot_idx * num_kv_heads + h) * head_dim;
    const half* ks = k_new + src_off;
    const half* vs = v_new + src_off;
    half* kd = k_fine_ring + dst_off;
    half* vd = v_fine_ring + dst_off;

    int tid = (int)threadIdx.x;
    int stride = (int)blockDim.x;

    bool ok16 = ((head_dim & 7) == 0) &&
                (((uintptr_t)ks & 15u) == 0u) && (((uintptr_t)vs & 15u) == 0u) &&
                (((uintptr_t)kd & 15u) == 0u) && (((uintptr_t)vd & 15u) == 0u);
    if (ok16) {
        int vecs = head_dim >> 3;
        const uint4* ks4 = reinterpret_cast<const uint4*>(ks);
        const uint4* vs4 = reinterpret_cast<const uint4*>(vs);
        uint4* kd4 = reinterpret_cast<uint4*>(kd);
        uint4* vd4 = reinterpret_cast<uint4*>(vd);
        for (int v = tid; v < vecs; v += stride) {
            kd4[v] = ks4[v];
            vd4[v] = vs4[v];
        }
        return;
    }

    bool ok4 = ((head_dim & 1) == 0) &&
               (((uintptr_t)ks & 3u) == 0u) && (((uintptr_t)vs & 3u) == 0u) &&
               (((uintptr_t)kd & 3u) == 0u) && (((uintptr_t)vd & 3u) == 0u);
    if (ok4) {
        int vecs = head_dim >> 1;
        const half2* ks2 = reinterpret_cast<const half2*>(ks);
        const half2* vs2 = reinterpret_cast<const half2*>(vs);
        half2* kd2 = reinterpret_cast<half2*>(kd);
        half2* vd2 = reinterpret_cast<half2*>(vd);
        for (int v = tid; v < vecs; v += stride) {
            kd2[v] = ks2[v];
            vd2[v] = vs2[v];
        }
        return;
    }

    for (int d = tid; d < head_dim; d += stride) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

// Warp-uniform scorer for a single page p over all coarse chunks mapping to p.
__device__ __forceinline__ float photon_score_page_warp(
    const half* __restrict__ q,
    const half* __restrict__ k_coarse,
    int32_t p,
    int32_t coarse_len,
    int32_t chunk_size,
    int32_t page_size,
    int32_t num_kv_heads,
    int32_t gqa_ratio,
    int32_t head_dim,
    bool vec2_ok,
    int lane)
{
    int64_t tok_lo = (int64_t)p * page_size;
    int64_t tok_hi = tok_lo + page_size;
    int32_t c_start = (int32_t)(tok_lo / chunk_size);
    int32_t c_end = (int32_t)((tok_hi + chunk_size - 1) / chunk_size);
    if (c_start < 0) c_start = 0;
    if (c_end > coarse_len) c_end = coarse_len;
    if (c_start >= c_end) return -PHOTON_SCORE_BOUND;

    float best_page_score = -PHOTON_SCORE_BOUND;
    int32_t hd2 = head_dim >> 1;

    for (int32_t c = c_start; c < c_end; ++c) {
        float chunk_score = 0.0f;
        for (int32_t kh = 0; kh < num_kv_heads; ++kh) {
            const half* k_ptr = k_coarse + ((int64_t)c * num_kv_heads + kh) * head_dim;
            float max_dot = -PHOTON_SCORE_BOUND;
            int32_t qh_base = kh * gqa_ratio;
            if (vec2_ok && hd2 <= 128) {
                const half2* k2 = reinterpret_cast<const half2*>(k_ptr);
                float2 k_reg[4];
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int32_t d2 = lane + (it << 5);
                    k_reg[it] = (d2 < hd2) ? __half22float2(k2[d2]) : make_float2(0.0f, 0.0f);
                }
                for (int32_t g = 0; g < gqa_ratio; ++g) {
                    const half2* q2 = reinterpret_cast<const half2*>(q + (int64_t)(qh_base + g) * head_dim);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        int32_t d2 = lane + (it << 5);
                        if (d2 < hd2) {
                            float2 qv = __half22float2(q2[d2]);
                            dot = fmaf(qv.x, k_reg[it].x, fmaf(qv.y, k_reg[it].y, dot));
                        }
                    }
                    dot = es_internal_photon::warp_reduce_sum(dot);
                    if (g == 0 || dot > max_dot) {
                        max_dot = dot;
                    }
                }
            } else {
                for (int32_t g = 0; g < gqa_ratio; ++g) {
                    const half* q_ptr = q + (int64_t)(qh_base + g) * head_dim;
                    float dot = 0.0f;
                    if (vec2_ok) {
                        const half2* q2 = reinterpret_cast<const half2*>(q_ptr);
                        const half2* k2 = reinterpret_cast<const half2*>(k_ptr);
                        for (int32_t d2 = lane; d2 < hd2; d2 += 32) {
                            float2 qv = __half22float2(q2[d2]);
                            float2 kv = __half22float2(k2[d2]);
                            dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, dot));
                        }
                    } else {
                        for (int32_t d = lane; d < head_dim; d += 32) {
                            dot = fmaf(__half2float(q_ptr[d]), __half2float(k_ptr[d]), dot);
                        }
                    }
                    dot = es_internal_photon::warp_reduce_sum(dot);
                    if (g == 0 || dot > max_dot) {
                        max_dot = dot;
                    }
                }
            }
            chunk_score += max_dot;
        }
        if (c == c_start || chunk_score > best_page_score) {
            best_page_score = chunk_score;
        }
    }
    return photon_sanitize_score(best_page_score);
}

// Single-block CUDA-graph-safe coarse-to-fine PHOTON page selector.
__global__ void photon_select_pages_f16_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_coarse_f16,
    const int32_t* __restrict__ d_seqlens,
    int32_t* __restrict__ d_topk_pages,
    int32_t coarse_len,
    int32_t chunk_size,
    int32_t page_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t topk_pages)
{
    __shared__ float sh_page_scores[PHOTON_SEL_MAX_PAGES];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = (int)(blockDim.x >> 5);

    int32_t seqlen = d_seqlens ? d_seqlens[0] : (coarse_len * chunk_size);
    int32_t n_pages = (seqlen > 0) ? ((seqlen + page_size - 1) / page_size) : 0;
    int32_t k_cap = topk_pages < 1024 ? topk_pages : 1024;

    if (n_pages <= k_cap) {
        for (int k = tid; k < topk_pages; k += (int)blockDim.x) {
            d_topk_pages[k] = (k < n_pages) ? k : -1;
        }
        return;
    }

    int32_t start_slot = (k_cap >= 3) ? 3 : ((k_cap >= 2) ? 2 : 1);
    if (tid == 0) {
        sh_chosen[0] = 0;
        if (k_cap >= 2) sh_chosen[1] = n_pages - 1;
        if (k_cap >= 3) sh_chosen[2] = n_pages - 2;
    }
    __syncthreads();

    int32_t gqa_ratio = num_q_heads / num_kv_heads;
    bool vec2_ok = ((head_dim & 1) == 0) &&
                   (((uintptr_t)q_f16 & 3u) == 0u) &&
                   (((uintptr_t)k_coarse_f16 & 3u) == 0u);
    bool use_cached = (n_pages <= PHOTON_SEL_MAX_PAGES);

    if (use_cached) {
        for (int32_t p = warp_id; p < n_pages; p += num_warps) {
            bool pinned = (p == 0) ||
                          (k_cap >= 2 && p == n_pages - 1) ||
                          (k_cap >= 3 && p == n_pages - 2);
            if (pinned) {
                if (lane == 0) sh_page_scores[p] = PHOTON_USED_SENTINEL;
            } else {
                float sc = (coarse_len > 0 && q_f16 && k_coarse_f16)
                    ? photon_score_page_warp(
                          q_f16, k_coarse_f16, p, coarse_len, chunk_size, page_size,
                          num_kv_heads, gqa_ratio, head_dim, vec2_ok, lane)
                    : -PHOTON_SCORE_BOUND;
                if (lane == 0) sh_page_scores[p] = sc;
            }
        }
        __syncthreads();
    }

    for (int32_t out_slot = start_slot; out_slot < k_cap; ++out_slot) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_page = -1;

        if (use_cached) {
            for (int32_t p = tid; p < n_pages; p += (int)blockDim.x) {
                float sc = sh_page_scores[p];
                if (sc > PHOTON_USED_SENTINEL && photon_score_better(sc, p, best_score, best_page)) {
                    best_score = sc;
                    best_page = p;
                }
            }
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
                if (photon_score_better(ov, oi, best_score, best_page)) {
                    best_score = ov;
                    best_page = oi;
                }
            }
            if (lane == 0) {
                sh_warp_val[warp_id] = best_score;
                sh_warp_idx[warp_id] = best_page;
            }
        } else {
            for (int32_t p = warp_id; p < n_pages; p += num_warps) {
                bool used = (p == 0) ||
                            (k_cap >= 2 && p == n_pages - 1) ||
                            (k_cap >= 3 && p == n_pages - 2);
                if (!used) {
                    for (int32_t s = start_slot; s < out_slot; ++s) {
                        if (sh_chosen[s] == p) {
                            used = true;
                            break;
                        }
                    }
                }
                if (!used) {
                    float sc = (coarse_len > 0 && q_f16 && k_coarse_f16)
                        ? photon_score_page_warp(
                              q_f16, k_coarse_f16, p, coarse_len, chunk_size, page_size,
                              num_kv_heads, gqa_ratio, head_dim, vec2_ok, lane)
                        : -PHOTON_SCORE_BOUND;
                    if (lane == 0 && photon_score_better(sc, p, best_score, best_page)) {
                        best_score = sc;
                        best_page = p;
                    }
                }
            }
            if (lane == 0) {
                sh_warp_val[warp_id] = best_score;
                sh_warp_idx[warp_id] = best_page;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sh_chosen[out_slot] = wi;
                if (use_cached && wi >= 0 && wi < n_pages) {
                    sh_page_scores[wi] = PHOTON_USED_SENTINEL;
                }
            }
        }
        __syncthreads();
    }

    // Sort chosen page indices ascending via parallel bitonic sort
    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += (int)blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += (int)blockDim.x) {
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

    for (int k = tid; k < topk_pages; k += (int)blockDim.x) {
        d_topk_pages[k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
}

// SparseSpec / PillarAttn (arXiv:2512.01278) verification-score EMA accumulator.
// Updates ema_page_scores[p] = ema_decay * ema_page_scores[p] + (1 - ema_decay) * verify_page_scores[p].
__global__ void pillar_accumulate_scores_kernel(
    const float* __restrict__ verify_page_scores,
    float* __restrict__ ema_page_scores,
    int num_pages,
    float ema_decay,
    float one_minus_decay)
{
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= num_pages) return;
    float prev = ema_page_scores[p];
    float cur = verify_page_scores[p];
    ema_page_scores[p] = fmaf(ema_decay, prev, one_minus_decay * cur);
}

// SparseSpec / PillarAttn (arXiv:2512.01278) top-k pillar page selector.
// Always retains [0 .. sink_pages - 1] and [num_pages - recent_pages .. num_pages - 1],
// fills remaining slots up to top_k with highest EMA-scored middle pages, and sorts ascending.
__global__ void pillar_select_topk_pages_kernel(
    const float* __restrict__ ema_page_scores,
    int32_t* __restrict__ out_page_indices,
    int num_pages,
    int top_k,
    int sink_pages,
    int recent_pages)
{
    __shared__ float sh_scores[PHOTON_SEL_MAX_PAGES];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = (int)(blockDim.x >> 5);

    int k_cap = (top_k < 1024) ? top_k : 1024;

    if (num_pages <= k_cap) {
        for (int k = tid; k < top_k; k += (int)blockDim.x) {
            out_page_indices[k] = (k < num_pages) ? k : -1;
        }
        return;
    }

    int eff_sink = sink_pages;
    if (eff_sink < 0) eff_sink = 0;
    if (eff_sink > k_cap) eff_sink = k_cap;

    int rem_after_sink = k_cap - eff_sink;
    int eff_recent = recent_pages;
    if (eff_recent < 0) eff_recent = 0;
    if (eff_recent > rem_after_sink) eff_recent = rem_after_sink;
    int recent_start = num_pages - eff_recent;
    if (recent_start < eff_sink) {
        recent_start = eff_sink;
        eff_recent = num_pages - recent_start;
    }

    int pinned_count = eff_sink + eff_recent;
    for (int i = tid; i < eff_sink; i += (int)blockDim.x) {
        sh_chosen[i] = i;
    }
    for (int i = tid; i < eff_recent; i += (int)blockDim.x) {
        sh_chosen[eff_sink + i] = recent_start + i;
    }

    bool use_cached = (num_pages <= PHOTON_SEL_MAX_PAGES);
    if (use_cached) {
        for (int p = tid; p < num_pages; p += (int)blockDim.x) {
            bool pinned = (p < eff_sink) || (p >= recent_start);
            sh_scores[p] = pinned ? PHOTON_USED_SENTINEL : photon_sanitize_score(ema_page_scores[p]);
        }
    }
    __syncthreads();

    for (int out_slot = pinned_count; out_slot < k_cap; ++out_slot) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_page = -1;

        if (use_cached) {
            for (int p = tid; p < num_pages; p += (int)blockDim.x) {
                float sc = sh_scores[p];
                if (sc > PHOTON_USED_SENTINEL && photon_score_better(sc, p, best_score, best_page)) {
                    best_score = sc;
                    best_page = p;
                }
            }
        } else {
            for (int p = eff_sink + tid; p < recent_start; p += (int)blockDim.x) {
                bool used = false;
                for (int s = pinned_count; s < out_slot; ++s) {
                    if (sh_chosen[s] == p) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    float sc = photon_sanitize_score(ema_page_scores[p]);
                    if (photon_score_better(sc, p, best_score, best_page)) {
                        best_score = sc;
                        best_page = p;
                    }
                }
            }
        }

        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
            if (photon_score_better(ov, oi, best_score, best_page)) {
                best_score = ov;
                best_page = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_page;
        }
        __syncthreads();

        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sh_chosen[out_slot] = wi;
                if (use_cached && wi >= 0 && wi < num_pages) {
                    sh_scores[wi] = PHOTON_USED_SENTINEL;
                }
            }
        }
        __syncthreads();
    }

    // Sort chosen page indices ascending via parallel bitonic sort
    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += (int)blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += (int)blockDim.x) {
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

    for (int k = tid; k < top_k; k += (int)blockDim.x) {
        out_page_indices[k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
}

// ---------------------------------------------------------------------------
// 2-Stage Multi-CTA Parallel Page Scorer + Block-Top-K Selection for 393k+ contexts
// (n_pages > PHOTON_SEL_MAX_PAGES). Stage 2 SMEM <= 36 KB (<= 48 KB on all archs).
// ---------------------------------------------------------------------------
constexpr int32_t PHOTON_STAGE2_MAX_CAND = 4096;

struct PhotonCandScratch {
    float scores[PHOTON_STAGE2_MAX_CAND];
    int32_t pages[PHOTON_STAGE2_MAX_CAND];
};

PhotonCandScratch* get_photon_cand_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<PhotonCandScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, false, stream);
}

__global__ void photon_select_pages_stage1_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_coarse_f16,
    const int32_t* __restrict__ d_seqlens,
    float* __restrict__ cand_scores,
    int32_t* __restrict__ cand_pages,
    int32_t coarse_len,
    int32_t chunk_size,
    int32_t page_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_cap,
    int32_t num_chunks,
    int32_t chunk_pages)
{
    __shared__ float sh_scores[PHOTON_SEL_MAX_PAGES];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    const int chunk_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);
    if (chunk_id >= num_chunks) return;

    const int cand_base = chunk_id * k_cap;
    int32_t seqlen = d_seqlens ? d_seqlens[0] : (coarse_len * chunk_size);
    int32_t n_pages = (seqlen > 0) ? ((seqlen + page_size - 1) / page_size) : 0;
    const int p_start = chunk_id * chunk_pages;
    int p_end = p_start + chunk_pages;
    if (p_end > n_pages) p_end = n_pages;
    const int local_n = (p_end > p_start) ? (p_end - p_start) : 0;

    if (n_pages <= k_cap || local_n <= 0) {
        for (int k = tid; k < k_cap; k += (int)blockDim.x) {
            cand_scores[cand_base + k] = PHOTON_USED_SENTINEL;
            cand_pages[cand_base + k] = -1;
        }
        return;
    }

    int32_t gqa_ratio = num_q_heads / num_kv_heads;
    bool vec2_ok = ((head_dim & 1) == 0) &&
                   (((uintptr_t)q_f16 & 3u) == 0u) &&
                   (((uintptr_t)k_coarse_f16 & 3u) == 0u);

    for (int32_t lp = warp_id; lp < local_n; lp += num_warps) {
        int32_t p = p_start + lp;
        bool pinned = (p == 0) ||
                      (k_cap >= 2 && p == n_pages - 1) ||
                      (k_cap >= 3 && p == n_pages - 2);
        if (pinned) {
            if (lane == 0) sh_scores[lp] = PHOTON_USED_SENTINEL;
        } else {
            float sc = (coarse_len > 0 && q_f16 && k_coarse_f16)
                ? photon_score_page_warp(
                      q_f16, k_coarse_f16, p, coarse_len, chunk_size, page_size,
                      num_kv_heads, gqa_ratio, head_dim, vec2_ok, lane)
                : -PHOTON_SCORE_BOUND;
            if (lane == 0) sh_scores[lp] = sc;
        }
    }
    __syncthreads();

    const int take_n = (local_n < k_cap) ? local_n : k_cap;
    for (int s = 0; s < take_n; ++s) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_p = -1;
        for (int lp = tid; lp < local_n; lp += (int)blockDim.x) {
            float sc = sh_scores[lp];
            if (sc > PHOTON_USED_SENTINEL && photon_score_better(sc, p_start + lp, best_score, best_p)) {
                best_score = sc;
                best_p = p_start + lp;
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_p, m);
            if (photon_score_better(ov, oi, best_score, best_p)) {
                best_score = ov;
                best_p = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_p;
        }
        __syncthreads();
        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                cand_scores[cand_base + s] = wv;
                cand_pages[cand_base + s] = wi;
                if (wi >= p_start && wi < p_end) {
                    sh_scores[wi - p_start] = PHOTON_USED_SENTINEL;
                }
            }
        }
        __syncthreads();
    }
    for (int s = take_n + tid; s < k_cap; s += (int)blockDim.x) {
        cand_scores[cand_base + s] = PHOTON_USED_SENTINEL;
        cand_pages[cand_base + s] = -1;
    }
}

__global__ void pillar_select_stage1_kernel(
    const float* __restrict__ ema_page_scores,
    float* __restrict__ cand_scores,
    int32_t* __restrict__ cand_pages,
    int num_pages,
    int k_cap,
    int eff_sink,
    int recent_start,
    int num_chunks,
    int chunk_pages)
{
    __shared__ float sh_scores[PHOTON_SEL_MAX_PAGES];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    const int chunk_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);
    if (chunk_id >= num_chunks) return;

    const int cand_base = chunk_id * k_cap;
    const int p_start = chunk_id * chunk_pages;
    int p_end = p_start + chunk_pages;
    if (p_end > num_pages) p_end = num_pages;
    const int local_n = (p_end > p_start) ? (p_end - p_start) : 0;

    if (num_pages <= k_cap || local_n <= 0) {
        for (int k = tid; k < k_cap; k += (int)blockDim.x) {
            cand_scores[cand_base + k] = PHOTON_USED_SENTINEL;
            cand_pages[cand_base + k] = -1;
        }
        return;
    }

    for (int lp = tid; lp < local_n; lp += (int)blockDim.x) {
        int p = p_start + lp;
        bool pinned = (p < eff_sink) || (p >= recent_start);
        sh_scores[lp] = pinned ? PHOTON_USED_SENTINEL : photon_sanitize_score(ema_page_scores[p]);
    }
    __syncthreads();

    const int take_n = (local_n < k_cap) ? local_n : k_cap;
    for (int s = 0; s < take_n; ++s) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_p = -1;
        for (int lp = tid; lp < local_n; lp += (int)blockDim.x) {
            float sc = sh_scores[lp];
            if (sc > PHOTON_USED_SENTINEL && photon_score_better(sc, p_start + lp, best_score, best_p)) {
                best_score = sc;
                best_p = p_start + lp;
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_p, m);
            if (photon_score_better(ov, oi, best_score, best_p)) {
                best_score = ov;
                best_p = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_p;
        }
        __syncthreads();
        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                cand_scores[cand_base + s] = wv;
                cand_pages[cand_base + s] = wi;
                if (wi >= p_start && wi < p_end) {
                    sh_scores[wi - p_start] = PHOTON_USED_SENTINEL;
                }
            }
        }
        __syncthreads();
    }
    for (int s = take_n + tid; s < k_cap; s += (int)blockDim.x) {
        cand_scores[cand_base + s] = PHOTON_USED_SENTINEL;
        cand_pages[cand_base + s] = -1;
    }
}

__global__ void photon_select_stage2_merge_kernel(
    const int32_t* __restrict__ d_seqlens,
    const float* __restrict__ cand_scores,
    const int32_t* __restrict__ cand_pages,
    int32_t* __restrict__ out_page_indices,
    int32_t fallback_n_pages,
    int32_t page_size,
    int32_t top_k,
    int32_t k_cap,
    int32_t sink_pages,
    int32_t recent_pages,
    int32_t num_chunks)
{
    __shared__ float sh_scores[PHOTON_STAGE2_MAX_CAND];
    __shared__ int32_t sh_pages[PHOTON_STAGE2_MAX_CAND];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];
    __shared__ int32_t sh_warp_ci[32];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);

    int32_t n_pages = fallback_n_pages;
    if (d_seqlens && page_size > 0) {
        int32_t seqlen = d_seqlens[0];
        n_pages = (seqlen > 0) ? ((seqlen + page_size - 1) / page_size) : 0;
    }

    if (n_pages <= k_cap) {
        for (int k = tid; k < top_k; k += (int)blockDim.x) {
            out_page_indices[k] = (k < n_pages) ? k : -1;
        }
        return;
    }

    int eff_sink = sink_pages;
    if (eff_sink < 0) eff_sink = 0;
    if (eff_sink > k_cap) eff_sink = k_cap;
    int rem_after_sink = k_cap - eff_sink;
    int eff_recent = recent_pages;
    if (eff_recent < 0) eff_recent = 0;
    if (eff_recent > rem_after_sink) eff_recent = rem_after_sink;
    int recent_start = n_pages - eff_recent;
    if (recent_start < eff_sink) {
        recent_start = eff_sink;
        eff_recent = n_pages - recent_start;
    }
    int pinned_count = eff_sink + eff_recent;
    for (int i = tid; i < eff_sink; i += (int)blockDim.x) {
        sh_chosen[i] = i;
    }
    for (int i = tid; i < eff_recent; i += (int)blockDim.x) {
        sh_chosen[eff_sink + i] = recent_start + i;
    }

    const int total_cand = num_chunks * k_cap;
    for (int i = tid; i < total_cand; i += (int)blockDim.x) {
        sh_scores[i] = cand_scores[i];
        sh_pages[i] = cand_pages[i];
    }
    __syncthreads();

    for (int out_slot = pinned_count; out_slot < k_cap; ++out_slot) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_page = -1;
        int32_t best_ci = -1;
        for (int ci = tid; ci < total_cand; ci += (int)blockDim.x) {
            float sc = sh_scores[ci];
            int32_t pg = sh_pages[ci];
            if (pg >= 0 && sc > PHOTON_USED_SENTINEL && photon_score_better(sc, pg, best_score, best_page)) {
                best_score = sc;
                best_page = pg;
                best_ci = ci;
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
            int32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_ci, m);
            if (photon_score_better(ov, oi, best_score, best_page)) {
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
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            int32_t wc = (lane < num_warps) ? sh_warp_ci[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                int32_t oc = __shfl_xor_sync(0xFFFFFFFFu, wc, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                    wc = oc;
                }
            }
            if (lane == 0) {
                sh_chosen[out_slot] = wi;
                if (wc >= 0 && wc < total_cand) {
                    sh_scores[wc] = PHOTON_USED_SENTINEL;
                    sh_pages[wc] = -1;
                }
            }
        }
        __syncthreads();
    }

    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += (int)blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += (int)blockDim.x) {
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

    for (int k = tid; k < top_k; k += (int)blockDim.x) {
        out_page_indices[k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
}


}  // namespace

extern "C" {

es_status_t es_photon_tail_append_f16(
    const void* k_new,
    const void* v_new,
    void* k_fine_ring,
    void* v_fine_ring,
    const int32_t* d_positions,
    int32_t rows,
    int32_t tail_cap,
    int32_t num_kv_heads,
    int32_t head_dim,
    es_stream_t stream)
{
    if (!k_new || !v_new || !k_fine_ring || !v_fine_ring ||
        rows < 0 || tail_cap <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    dim3 grid((unsigned)rows, (unsigned)num_kv_heads, 1);
    dim3 block(128, 1, 1);
    photon_tail_append_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)k_new, (const half*)v_new,
        (half*)k_fine_ring, (half*)v_fine_ring,
        d_positions, rows, tail_cap, num_kv_heads, head_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_photon_select_pages_f16(
    const void* q_f16,
    const void* k_coarse_f16,
    const int32_t* d_seqlens,
    int32_t* d_topk_pages,
    int32_t coarse_len,
    int32_t chunk_size,
    int32_t page_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t topk_pages,
    es_stream_t stream)
{
    if (!d_topk_pages || coarse_len < 0 || chunk_size <= 0 || page_size <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || topk_pages <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (coarse_len > 0 && (!q_f16 || !k_coarse_f16)) {
        return ES_ERR_INVALID_ARG;
    }
    int64_t est_pages = ((int64_t)coarse_len * chunk_size + page_size - 1) / page_size;
    int32_t k_cap = topk_pages < 1024 ? topk_pages : 1024;
    if (est_pages > PHOTON_SEL_MAX_PAGES) {
        int32_t max_chunks = PHOTON_STAGE2_MAX_CAND / k_cap;
        int32_t min_chunks = (int32_t)((est_pages + PHOTON_SEL_MAX_PAGES - 1) / PHOTON_SEL_MAX_PAGES);
        if (min_chunks <= max_chunks) {
            int32_t want = (int32_t)((est_pages + 511) / 512);
            int32_t num_chunks = want < min_chunks ? min_chunks : (want > max_chunks ? max_chunks : want);
            int32_t chunk_pages = (int32_t)((est_pages + num_chunks - 1) / num_chunks);
            PhotonCandScratch* ws = get_photon_cand_scratch((cudaStream_t)stream);
            if (!ws) return ES_ERR_CUDA;
            photon_select_pages_stage1_kernel<<<(unsigned)num_chunks, 256u, 0, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_coarse_f16, d_seqlens,
                ws->scores, ws->pages,
                coarse_len, chunk_size, page_size, num_q_heads, num_kv_heads, head_dim,
                k_cap, num_chunks, chunk_pages);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            photon_select_stage2_merge_kernel<<<1, 256u, 0, (cudaStream_t)stream>>>(
                d_seqlens, ws->scores, ws->pages, d_topk_pages, (int32_t)est_pages, page_size,
                topk_pages, k_cap, 1, 2, num_chunks);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
    }
    photon_select_pages_f16_kernel<<<1, 512u, 0, (cudaStream_t)stream>>>(
        (const half*)q_f16, (const half*)k_coarse_f16, d_seqlens, d_topk_pages,
        coarse_len, chunk_size, page_size,
        num_q_heads, num_kv_heads, head_dim, topk_pages);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

int es_pillar_accumulate_scores_f16(
    const float* verify_page_scores,
    float* ema_page_scores,
    int num_pages,
    float ema_decay,
    es_stream_t stream)
{
    if (!verify_page_scores || !ema_page_scores || num_pages < 0 ||
        ema_decay < 0.0f || ema_decay > 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_pages == 0) return ES_OK;
    int threads = 256;
    int blocks = (num_pages + threads - 1) / threads;
    pillar_accumulate_scores_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        verify_page_scores, ema_page_scores, num_pages, ema_decay, 1.0f - ema_decay);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

int es_pillar_select_topk_pages(
    const float* ema_page_scores,
    int32_t* out_page_indices,
    int num_pages,
    int top_k,
    int sink_pages,
    int recent_pages,
    es_stream_t stream)
{
    if (!ema_page_scores || !out_page_indices || num_pages < 0 ||
        top_k <= 0 || sink_pages < 0 || recent_pages < 0) {
        return ES_ERR_INVALID_ARG;
    }
    int k_cap = (top_k < 1024) ? top_k : 1024;
    if (num_pages > PHOTON_SEL_MAX_PAGES) {
        int max_chunks = PHOTON_STAGE2_MAX_CAND / k_cap;
        int min_chunks = (num_pages + PHOTON_SEL_MAX_PAGES - 1) / PHOTON_SEL_MAX_PAGES;
        if (min_chunks <= max_chunks) {
            int want = (num_pages + 511) / 512;
            int num_chunks = want < min_chunks ? min_chunks : (want > max_chunks ? max_chunks : want);
            int chunk_pages = (num_pages + num_chunks - 1) / num_chunks;
            int eff_sink = sink_pages > k_cap ? k_cap : sink_pages;
            int rem_after_sink = k_cap - eff_sink;
            int eff_recent = recent_pages > rem_after_sink ? rem_after_sink : recent_pages;
            int recent_start = num_pages - eff_recent;
            if (recent_start < eff_sink) recent_start = eff_sink;
            PhotonCandScratch* ws = get_photon_cand_scratch((cudaStream_t)stream);
            if (!ws) return ES_ERR_CUDA;
            pillar_select_stage1_kernel<<<(unsigned)num_chunks, 256u, 0, (cudaStream_t)stream>>>(
                ema_page_scores, ws->scores, ws->pages, num_pages, k_cap, eff_sink, recent_start, num_chunks, chunk_pages);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            photon_select_stage2_merge_kernel<<<1, 256u, 0, (cudaStream_t)stream>>>(
                (const int32_t*)nullptr, ws->scores, ws->pages, out_page_indices, num_pages, 0,
                top_k, k_cap, sink_pages, recent_pages, num_chunks);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
    }
    pillar_select_topk_pages_kernel<<<1, 512u, 0, (cudaStream_t)stream>>>(
        ema_page_scores, out_page_indices, num_pages, top_k, sink_pages, recent_pages);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}


}  // extern "C"
