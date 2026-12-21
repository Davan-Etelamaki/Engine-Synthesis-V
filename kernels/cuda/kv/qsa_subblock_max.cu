#include "es_kernels/kv_cache.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int32_t QSA_SB8_SUBBLOCK_SIZE = 8;
constexpr int32_t QSA_SB8_SUBBLOCKS_PER_PAGE = 8;  // 8 * 8 = 64 tokens per page
constexpr int32_t QSA_SB8_MAX_PAGES = 4096;        // Up to 262,144 tokens (256K context)
constexpr int32_t QSA_SB8_MAX_K = 1024;
constexpr float QSA_SB8_SCORE_BOUND = 1e30f;
constexpr float QSA_SB8_USED_SENTINEL = -3.402823466e+38f;

// Cody-Waite range-reduced sincos for long-context RoPE precision (e.g. pos >= 200,000).
// Splits 2*pi = TWO_PI_HI + TWO_PI_LO so fractional phase modulo 2*pi avoids catastrophic
// cancellation at large sequence positions.
__device__ __forceinline__ void cody_waite_sincos_rope(
    int32_t pos,
    int32_t pair_idx,
    int32_t rotary_dim,
    float base_theta,
    float& out_sin,
    float& out_cos)
{
    constexpr double INV_HALF_PI = 0.63661977236758134308;
    constexpr double HALF_PI_HI  = 1.57079632673412561417;
    constexpr double HALF_PI_MID = 6.07710050630396597660e-11;
    constexpr double HALF_PI_LO  = 2.02226624879595063155e-21;

    double exponent = -2.0 * (double)pair_idx / (double)rotary_dim;
    double inv_freq = exp(exponent * log((double)base_theta));
    double angle = (double)pos * inv_freq;
    double qd = rint(angle * INV_HALF_PI);
    double r = fma(-qd, HALF_PI_HI, angle);
    r = fma(-qd, HALF_PI_MID, r);
    r = fma(-qd, HALF_PI_LO, r);
    double r2 = r * r;
    double sr = r * (1.0 + r2 * (-1.0/6.0 + r2 * (1.0/120.0 + r2 * (-1.0/5040.0 + r2 * (1.0/362880.0 + r2 * (-1.0/39916800.0 + r2 * (1.0/6227020800.0)))))));
    double cr = 1.0 + r2 * (-0.5 + r2 * (1.0/24.0 + r2 * (-1.0/720.0 + r2 * (1.0/40320.0 + r2 * (-1.0/3628800.0 + r2 * (1.0/479001600.0 + r2 * (-1.0/87178291200.0)))))));
    int quad = static_cast<int>(static_cast<int64_t>(qd)) & 3;
    double ds = (quad & 1) ? cr : sr;
    double dc = (quad & 1) ? -sr : cr;
    if (quad & 2) { ds = -ds; dc = -dc; }
    out_sin = (float)ds;
    out_cos = (float)dc;
}

__device__ __forceinline__ float qsa_sb8_sanitize(float v) {
    if (v > QSA_SB8_SCORE_BOUND) return QSA_SB8_SCORE_BOUND;
    if (v >= -QSA_SB8_SCORE_BOUND) return v;
    return -QSA_SB8_SCORE_BOUND;
}

__device__ __forceinline__ bool qsa_sb8_better(
    float sc, int32_t p, float best_sc, int32_t best_p)
{
    if (p < 0) return false;
    if (best_p < 0) return true;
    return (sc > best_sc) || (sc == best_sc && p < best_p);
}

__device__ __forceinline__ float qsa_sb8_block_reduce_max(float val, float* sh_warp) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp_id = (int)(threadIdx.x >> 5);
    const int num_warps = (int)(blockDim.x >> 5);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
    }
    if (lane == 0) sh_warp[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float w = (lane < num_warps) ? sh_warp[lane] : -1e30f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, off));
        }
        if (lane == 0) sh_warp[0] = w;
    }
    __syncthreads();
    return sh_warp[0];
}

__device__ __forceinline__ float qsa_sb8_block_reduce_sum(float val, float* sh_warp) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp_id = (int)(threadIdx.x >> 5);
    const int num_warps = (int)(blockDim.x >> 5);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0) sh_warp[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float w = (lane < num_warps) ? sh_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w += __shfl_xor_sync(0xFFFFFFFFu, w, off);
        }
        if (lane == 0) sh_warp[0] = w;
    }
    __syncthreads();
    return sh_warp[0];
}

// Pools 8-token sub-blocks of keys into FP16 and/or FP8 E4M3 semantic summaries,
// optionally applying Cody-Waite range-reduced NEOX RoPE with device-side pos_dev.
__global__ __launch_bounds__(256)
void qsa_subblock8_pool_f16_kernel(
    const half* __restrict__ k_in,
    half* __restrict__ k_rope_out,
    half* __restrict__ k_sub_f16_out,
    __nv_fp8_e4m3* __restrict__ k_sub_fp8_out,
    const int32_t* __restrict__ pos_dev,
    int32_t pos_is_per_token,
    int32_t num_tokens,
    int32_t num_subblocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_base_theta)
{
    const int32_t sb = (int32_t)blockIdx.x;
    const int32_t kvh = (int32_t)blockIdx.y;
    if (sb >= num_subblocks || kvh >= num_kv_heads) return;

    const int tid = (int)threadIdx.x;
    const int32_t tok_start = sb * QSA_SB8_SUBBLOCK_SIZE;
    int32_t tok_end = tok_start + QSA_SB8_SUBBLOCK_SIZE;
    if (tok_end > num_tokens) tok_end = num_tokens;
    const int32_t count = tok_end - tok_start;
    if (count <= 0) return;

    const float inv_count = 1.0f / (float)count;
    const int64_t kv_stride = (int64_t)num_kv_heads * head_dim;
    const int64_t kvh_off = (int64_t)kvh * head_dim;
    const int64_t sub_off = (int64_t)sb * kv_stride + kvh_off;

    const int32_t half_rot = rotary_dim >> 1;

    // 1. Rotary dimensions (NEOX pair layout: d and d + half_rot)
    for (int32_t pair = tid; pair < half_rot; pair += (int32_t)blockDim.x) {
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        for (int32_t t = tok_start; t < tok_end; ++t) {
            int32_t pos = t;
            if (pos_dev) {
                pos = pos_is_per_token ? pos_dev[t] : (pos_dev[0] + t);
            }
            float s = 0.0f;
            float c = 1.0f;
            cody_waite_sincos_rope(pos, pair, rotary_dim, rope_base_theta, s, c);

            int64_t tok_off = (int64_t)t * kv_stride + kvh_off;
            float x = __half2float(k_in[tok_off + pair]);
            float y = __half2float(k_in[tok_off + pair + half_rot]);
            float rx = fmaf(x, c, -y * s);
            float ry = fmaf(y, c,  x * s);

            if (k_rope_out) {
                k_rope_out[tok_off + pair] = __float2half_rn(rx);
                k_rope_out[tok_off + pair + half_rot] = __float2half_rn(ry);
            }
            sum_x += rx;
            sum_y += ry;
        }
        float mx = sum_x * inv_count;
        float my = sum_y * inv_count;
        if (k_sub_f16_out) {
            k_sub_f16_out[sub_off + pair] = __float2half_rn(mx);
            k_sub_f16_out[sub_off + pair + half_rot] = __float2half_rn(my);
        }
        if (k_sub_fp8_out) {
            k_sub_fp8_out[sub_off + pair] = __nv_fp8_e4m3(mx);
            k_sub_fp8_out[sub_off + pair + half_rot] = __nv_fp8_e4m3(my);
        }
    }

    // 2. Non-rotary dimensions (or all dimensions when rotary_dim == 0)
    const int32_t passthrough_start = half_rot * 2;
    for (int32_t d = passthrough_start + tid; d < head_dim; d += (int32_t)blockDim.x) {
        float sum = 0.0f;
        for (int32_t t = tok_start; t < tok_end; ++t) {
            int64_t tok_off = (int64_t)t * kv_stride + kvh_off;
            float v = __half2float(k_in[tok_off + d]);
            if (k_rope_out) {
                k_rope_out[tok_off + d] = __float2half_rn(v);
            }
            sum += v;
        }
        float mv = sum * inv_count;
        if (k_sub_f16_out) {
            k_sub_f16_out[sub_off + d] = __float2half_rn(mv);
        }
        if (k_sub_fp8_out) {
            k_sub_fp8_out[sub_off + d] = __nv_fp8_e4m3(mv);
        }
    }
}

// Scores each 8-token sub-block against query, reduces via MAX over the 8 sub-blocks
// of each 64-token page, and selects dynamic top-K pages covering cumulative softmax
// mass >= mass_thresh within [min_k, max_k] with zero host sync.
__global__ __launch_bounds__(256)
void qsa_subblock8_max_score_topk_f16_kernel(
    const half* __restrict__ q_f16,
    const void* __restrict__ k_sub_in,
    const int32_t* __restrict__ d_num_pages,
    float* __restrict__ page_scores_out,
    int32_t* __restrict__ topk_pages_out,
    int32_t* __restrict__ selected_k_out,
    int32_t bsz,
    int32_t max_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_is_fp8,
    float sm_scale,
    float mass_thresh,
    int32_t min_k,
    int32_t max_k,
    int32_t sink_pages,
    int32_t recent_pages)
{
    const int32_t b = (int32_t)blockIdx.x;
    if (b >= bsz) return;

    __shared__ float sh_scores[QSA_SB8_MAX_PAGES];
    __shared__ float sh_probs[QSA_SB8_MAX_PAGES];
    __shared__ int32_t sh_chosen[QSA_SB8_MAX_K];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);

    int32_t n_pages = d_num_pages ? d_num_pages[b] : max_pages;
    if (n_pages < 0) n_pages = 0;
    if (n_pages > max_pages) n_pages = max_pages;

    if (n_pages == 0) {
        if (selected_k_out && tid == 0) selected_k_out[b] = 0;
        for (int32_t i = tid; i < max_k; i += (int32_t)blockDim.x) {
            topk_pages_out[(int64_t)b * max_k + i] = -1;
        }
        return;
    }

    const int32_t gqa_group = num_q_heads / num_kv_heads;
    const float inv_hq = 1.0f / (float)num_q_heads;
    const int64_t kv_stride = (int64_t)num_kv_heads * head_dim;
    const int64_t q_batch_off = (int64_t)b * num_q_heads * head_dim;
    const half* k_sub_f16 = reinterpret_cast<const half*>(k_sub_in);
    const __nv_fp8_e4m3* k_sub_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(k_sub_in);

    // Step 1: Compute per-page score = max_{sb in 0..7} mean_{qh} (q . k_sub[p*8 + sb]) * sm_scale
    float local_max = -1e30f;
    for (int32_t p = tid; p < n_pages; p += (int32_t)blockDim.x) {
        float best_sb_score = -1e30f;
        const int64_t page_sb_base = (int64_t)p * QSA_SB8_SUBBLOCKS_PER_PAGE;
        for (int32_t sb = 0; sb < QSA_SB8_SUBBLOCKS_PER_PAGE; ++sb) {
            const int64_t sb_off = (page_sb_base + sb) * kv_stride;
            float head_sum = 0.0f;
            for (int32_t qh = 0; qh < num_q_heads; ++qh) {
                const int32_t kvh = qh / gqa_group;
                const half* qp = q_f16 + q_batch_off + (int64_t)qh * head_dim;
                const int64_t k_off = sb_off + (int64_t)kvh * head_dim;
                float dot = 0.0f;
                if (k_is_fp8) {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        dot = fmaf(__half2float(qp[d]), (float)k_sub_fp8[k_off + d], dot);
                    }
                } else {
                    for (int32_t d = 0; d < head_dim; ++d) {
                        dot = fmaf(__half2float(qp[d]), __half2float(k_sub_f16[k_off + d]), dot);
                    }
                }
                head_sum += dot * sm_scale;
            }
            float sb_score = head_sum * inv_hq;
            if (sb == 0 || sb_score > best_sb_score) {
                best_sb_score = sb_score;
            }
        }
        float sanitized = qsa_sb8_sanitize(best_sb_score);
        sh_scores[p] = sanitized;
        if (page_scores_out) {
            page_scores_out[(int64_t)b * max_pages + p] = sanitized;
        }
        local_max = fmaxf(local_max, sanitized);
    }
    __syncthreads();

    // Step 2: Softmax probabilities over all n_pages
    float global_max = qsa_sb8_block_reduce_max(local_max, sh_warp_val);
    float local_z = 0.0f;
    for (int32_t p = tid; p < n_pages; p += (int32_t)blockDim.x) {
        float w = expf(sh_scores[p] - global_max);
        sh_probs[p] = w;
        local_z += w;
    }
    float total_z = qsa_sb8_block_reduce_sum(local_z, sh_warp_val);
    float inv_z = (total_z > 0.0f) ? (1.0f / total_z) : 0.0f;
    for (int32_t p = tid; p < n_pages; p += (int32_t)blockDim.x) {
        sh_probs[p] *= inv_z;
    }
    __syncthreads();

    // Step 3: Dynamic top-K selection with sink/recent pinning and cumulative softmax mass threshold
    int32_t eff_max_k = max_k;
    if (eff_max_k > n_pages) eff_max_k = n_pages;
    if (eff_max_k > QSA_SB8_MAX_K) eff_max_k = QSA_SB8_MAX_K;

    int32_t eff_min_k = min_k;
    if (eff_min_k < 1) eff_min_k = 1;
    if (eff_min_k > eff_max_k) eff_min_k = eff_max_k;

    int32_t eff_sink = sink_pages;
    if (eff_sink < 0) eff_sink = 0;
    if (eff_sink > eff_max_k) eff_sink = eff_max_k;

    int32_t eff_recent = recent_pages;
    if (eff_recent < 0) eff_recent = 0;
    if (eff_recent > eff_max_k - eff_sink) eff_recent = eff_max_k - eff_sink;

    int32_t recent_start = n_pages - eff_recent;
    if (recent_start < eff_sink) {
        recent_start = eff_sink;
        eff_recent = n_pages - recent_start;
    }

    float local_pinned_mass = 0.0f;
    for (int32_t i = tid; i < eff_sink; i += (int32_t)blockDim.x) {
        sh_chosen[i] = i;
        local_pinned_mass += sh_probs[i];
        sh_scores[i] = QSA_SB8_USED_SENTINEL;
    }
    for (int32_t i = tid; i < eff_recent; i += (int32_t)blockDim.x) {
        int32_t p = recent_start + i;
        sh_chosen[eff_sink + i] = p;
        local_pinned_mass += sh_probs[p];
        sh_scores[p] = QSA_SB8_USED_SENTINEL;
    }
    float cum_mass = qsa_sb8_block_reduce_sum(local_pinned_mass, sh_warp_val);
    int32_t chosen_count = eff_sink + eff_recent;

    // Greedy top-score selection until both chosen_count >= eff_min_k and cum_mass >= mass_thresh
    while (chosen_count < eff_max_k &&
           (chosen_count < eff_min_k || cum_mass < mass_thresh)) {
        float best_score = QSA_SB8_USED_SENTINEL;
        int32_t best_page = -1;
        for (int32_t p = tid; p < n_pages; p += (int32_t)blockDim.x) {
            float sc = sh_scores[p];
            if (sc > QSA_SB8_USED_SENTINEL && qsa_sb8_better(sc, p, best_score, best_page)) {
                best_score = sc;
                best_page = p;
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
            if (qsa_sb8_better(ov, oi, best_score, best_page)) {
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
            float wv = (lane < num_warps) ? sh_warp_val[lane] : QSA_SB8_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (qsa_sb8_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sh_warp_idx[0] = wi;
            }
        }
        __syncthreads();

        int32_t picked = sh_warp_idx[0];
        if (picked < 0) break;
        cum_mass += sh_probs[picked];
        if (tid == 0) {
            sh_chosen[chosen_count] = picked;
            sh_scores[picked] = QSA_SB8_USED_SENTINEL;
        }
        ++chosen_count;
        __syncthreads();
    }

    // Step 4: Sort chosen page indices ascending via parallel bitonic sort
    int32_t sort_n = 1;
    while (sort_n < chosen_count) sort_n <<= 1;
    for (int32_t i = chosen_count + tid; i < sort_n; i += (int32_t)blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int32_t size = 2; size <= sort_n; size <<= 1) {
        for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
            int32_t mask = stride - 1;
            for (int32_t idx = tid; idx < (sort_n >> 1); idx += (int32_t)blockDim.x) {
                int32_t i = ((idx & ~mask) << 1) | (idx & mask);
                int32_t j = i | stride;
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

    if (selected_k_out && tid == 0) {
        selected_k_out[b] = chosen_count;
    }
    for (int32_t i = tid; i < max_k; i += (int32_t)blockDim.x) {
        topk_pages_out[(int64_t)b * max_k + i] = (i < chosen_count) ? sh_chosen[i] : -1;
    }
}

}  // namespace

extern "C" {

es_status_t es_qsa_subblock8_pool_f16(
    const void* k_in_f16,
    void* k_rope_out_f16,
    void* k_sub_f16_out,
    void* k_sub_fp8_out,
    const int32_t* pos_dev,
    int32_t pos_is_per_token,
    int32_t num_tokens,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float rope_base_theta,
    es_stream_t stream)
{
    if (!k_in_f16 || (!k_sub_f16_out && !k_sub_fp8_out && !k_rope_out_f16) ||
        num_tokens < 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        rotary_dim < 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rotary_dim > 0 && rope_base_theta <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return ES_OK;
    }
    int32_t num_subblocks = (num_tokens + QSA_SB8_SUBBLOCK_SIZE - 1) / QSA_SB8_SUBBLOCK_SIZE;
    dim3 grid((unsigned)num_subblocks, (unsigned)num_kv_heads, 1);
    qsa_subblock8_pool_f16_kernel<<<grid, 256u, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const half*>(k_in_f16),
        reinterpret_cast<half*>(k_rope_out_f16),
        reinterpret_cast<half*>(k_sub_f16_out),
        reinterpret_cast<__nv_fp8_e4m3*>(k_sub_fp8_out),
        pos_dev,
        pos_is_per_token,
        num_tokens,
        num_subblocks,
        num_kv_heads,
        head_dim,
        rotary_dim,
        rope_base_theta);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_qsa_subblock8_max_score_topk_f16(
    const void* q_f16,
    const void* k_sub_in,
    const int32_t* d_num_pages,
    float* page_scores_out,
    int32_t* topk_pages_out,
    int32_t* selected_k_out,
    int32_t bsz,
    int32_t max_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_is_fp8,
    float sm_scale,
    float mass_thresh,
    int32_t min_k,
    int32_t max_k,
    int32_t sink_pages,
    int32_t recent_pages,
    es_stream_t stream)
{
    if (!q_f16 || !k_sub_in || !topk_pages_out ||
        bsz < 0 || max_pages < 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim <= 0 ||
        min_k < 0 || max_k <= 0 || sink_pages < 0 || recent_pages < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (max_pages > QSA_SB8_MAX_PAGES || max_k > QSA_SB8_MAX_K) {
        return ES_ERR_UNSUPPORTED;
    }
    if (bsz == 0) {
        return ES_OK;
    }
    qsa_subblock8_max_score_topk_f16_kernel<<<(unsigned)bsz, 256u, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const half*>(q_f16),
        k_sub_in,
        d_num_pages,
        page_scores_out,
        topk_pages_out,
        selected_k_out,
        bsz,
        max_pages,
        num_q_heads,
        num_kv_heads,
        head_dim,
        k_is_fp8,
        sm_scale,
        mass_thresh,
        min_k,
        max_k,
        sink_pages,
        recent_pages);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
