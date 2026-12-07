#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ float splitmix64_u01(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    // Map upper 24 bits to [0, 1)
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float sample_block_sum(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
    }
    if (lane == 0) sh_warps[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, m);
        }
        if (lane == 0) sh_warps[0] = t;
    }
    __syncthreads();
    return sh_warps[0];
}

__device__ __forceinline__ void sample_block_max_idx(
    float val, int32_t idx, float* sh_val, int32_t* sh_idx,
    int num_warps, float* out_val, int32_t* out_idx)
{
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, m);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, m);
        if (ov > val || (ov == val && oi >= 0 && (idx < 0 || oi < idx))) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        sh_val[warp_id] = val;
        sh_idx[warp_id] = idx;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < num_warps) ? sh_val[lane] : -1e30f;
        int32_t wi = (lane < num_warps) ? sh_idx[lane] : -1;
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
            if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            sh_val[0] = wv;
            sh_idx[0] = wi;
        }
    }
    __syncthreads();
    *out_val = sh_val[0];
    *out_idx = sh_idx[0];
}

__global__ void apply_penalties_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ d_history,
    const int32_t* __restrict__ d_hist_lens,
    int32_t vocab_size,
    int32_t history_stride,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int hlen = d_hist_lens ? d_hist_lens[b] : 0;
    if (hlen <= 0) return;
    if (hlen > history_stride) hlen = history_stride;

    const int32_t* hist = d_history + (int64_t)b * history_stride;
    float* row_logits = logits + (int64_t)b * vocab_size;

    for (int i = tid; i < hlen; i += blockDim.x) {
        int32_t tok = hist[i];
        if (tok < 0 || tok >= vocab_size) continue;

        // Apply frequency penalty per occurrence
        if (freq_penalty != 0.0f) {
            atomicAdd(&row_logits[tok], -freq_penalty);
        }

        // Apply presence + repetition penalty only on first occurrence in history
        bool is_first = true;
        for (int j = 0; j < i; ++j) {
            if (hist[j] == tok) {
                is_first = false;
                break;
            }
        }
        if (is_first) {
            if (pres_penalty != 0.0f) {
                atomicAdd(&row_logits[tok], -pres_penalty);
            }
            if (rep_penalty != 1.0f && rep_penalty > 0.0f) {
                float cur = row_logits[tok];
                row_logits[tok] = (cur > 0.0f) ? (cur / rep_penalty) : (cur * rep_penalty);
            }
        }
    }
}

__global__ void sample_top_k_p_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    int32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    uint64_t rng_seed)
{
    __shared__ float sh_warps[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_cand_val[256];
    __shared__ int32_t sh_cand_id[256];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x >> 5;
    const float* row = logits + (int64_t)b * vocab_size;

    // 1. Find global max & min logit
    float lmax = -1e30f;
    float lmin = 1e30f;
    int32_t lmax_id = 0;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float lv = row[v];
        if (lv > lmax) {
            lmax = lv;
            lmax_id = v;
        }
        lmin = fminf(lmin, lv);
    }
    float global_max = -1e30f;
    int32_t argmax_id = 0;
    sample_block_max_idx(lmax, lmax_id, sh_warps, sh_idx, num_warps, &global_max, &argmax_id);

    // Compute unscaled logsumexp for accurate logprobs when requested
    float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    float local_sum_exp = 0.0f;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        local_sum_exp += expf((row[v] - global_max) * inv_temp);
    }
    float total_sum_exp = sample_block_sum(local_sum_exp, sh_warps, num_warps);
    float log_z = global_max * inv_temp + logf(fmaxf(total_sum_exp, 1e-20f));

    if (temperature <= 0.0f || top_k == 1) {
        if (tid == 0) {
            d_out_tokens[b] = argmax_id;
            if (d_out_logprobs) {
                d_out_logprobs[b] = row[argmax_id] - (global_max + logf(fmaxf(total_sum_exp, 1e-20f)));
            }
        }
        return;
    }

    // 2. Top-k shortlist path when 1 < top_k <= 256
    if (top_k > 1 && top_k <= 256) {
        float cand_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1e30f;
            int32_t bi = -1;
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                bool used = false;
                for (int p = 0; p < k; ++p) {
                    if (sh_cand_id[p] == v) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    float lv = row[v];
                    if (lv > bv) {
                        bv = lv;
                        bi = v;
                    }
                }
            }
            float best_v = -1e30f;
            int32_t best_i = -1;
            sample_block_max_idx(bv, bi, sh_warps, sh_idx, num_warps, &best_v, &best_i);
            if (tid == 0) {
                float prob = expf((best_v - global_max) * inv_temp);
                sh_cand_id[k] = best_i;
                sh_cand_val[k] = prob;
                cand_sum += prob;
            }
            __syncthreads();
        }
        if (tid == 0) {
            float p_cut = (top_p > 0.0f && top_p < 1.0f) ? (top_p * cand_sum) : cand_sum;
            float u = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL)) * p_cut;
            float cdf = 0.0f;
            int32_t chosen = sh_cand_id[0];
            for (int k = 0; k < top_k; ++k) {
                cdf += sh_cand_val[k];
                if (cdf >= u) {
                    chosen = sh_cand_id[k];
                    break;
                }
            }
            d_out_tokens[b] = chosen;
            if (d_out_logprobs) {
                d_out_logprobs[b] = row[chosen] * inv_temp - log_z;
            }
        }
        return;
    }

    // 3. Full-vocab binary search for top-p threshold tau
    float min_neg = -lmin;
    float global_min = 0.0f;
    int32_t dummy_idx = 0;
    sample_block_max_idx(min_neg, 0, sh_warps, sh_idx, num_warps, &global_min, &dummy_idx);
    global_min = -global_min;

    float lo = global_min;
    float hi = global_max;
    float target_mass = ((top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f) * total_sum_exp;
    for (int it = 0; it < 20; ++it) {
        float mid = 0.5f * (lo + hi);
        float partial = 0.0f;
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float lv = row[v];
            if (lv >= mid) {
                partial += expf((lv - global_max) * inv_temp);
            }
        }
        float mass = sample_block_sum(partial, sh_warps, num_warps);
        if (mass > target_mass) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float tau = lo;
    float kept_partial = 0.0f;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float lv = row[v];
        if (lv >= tau) kept_partial += expf((lv - global_max) * inv_temp);
    }
    float kept_mass = sample_block_sum(kept_partial, sh_warps, num_warps);
    float u_target = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL)) * kept_mass;

    // Parallel warp scan over kept tokens to select the sample deterministically without dynamic alloc
    float prefix_base = 0.0f;
    if (tid == 0) sh_cand_id[0] = argmax_id;
    __syncthreads();
    for (int base = 0; base < vocab_size; base += blockDim.x) {
        int v = base + tid;
        float w = (v < vocab_size && row[v] >= tau) ? expf((row[v] - global_max) * inv_temp) : 0.0f;
        sh_cand_val[tid] = w;
        __syncthreads();
        if (tid == 0) {
            for (int j = 0; j < blockDim.x && (base + j) < vocab_size; ++j) {
                prefix_base += sh_cand_val[j];
                if (prefix_base >= u_target) {
                    sh_cand_id[0] = base + j;
                    prefix_base = -1e30f;  // mark found
                    break;
                }
            }
        }
        __syncthreads();
        if (prefix_base < 0.0f) break;
    }

    if (tid == 0) {
        int32_t chosen = sh_cand_id[0];
        d_out_tokens[b] = chosen;
        if (d_out_logprobs) {
            d_out_logprobs[b] = row[chosen] * inv_temp - log_z;
        }
    }
}

__global__ void mtp_fusion_proj_kernel(
    const half* __restrict__ hidden,
    const half* __restrict__ tok_emb,
    const half* __restrict__ proj_w,
    const half* __restrict__ norm_w,
    half* __restrict__ next_hidden,
    int32_t hidden_dim,
    float rms_eps)
{
    __shared__ float sh_warps[32];
    __shared__ float sh_h[2048];
    __shared__ float sh_e[2048];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x >> 5;
    int64_t row_off = (int64_t)b * hidden_dim;

    // 1. RMSNorm hidden and tok_emb independently
    float h_sq = 0.0f, e_sq = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float hv = __half2float(hidden[row_off + d]);
        float ev = tok_emb ? __half2float(tok_emb[row_off + d]) : 0.0f;
        h_sq += hv * hv;
        e_sq += ev * ev;
    }
    float inv_h = rsqrtf(sample_block_sum(h_sq, sh_warps, num_warps) / (float)hidden_dim + rms_eps);
    float inv_e = tok_emb ? rsqrtf(sample_block_sum(e_sq, sh_warps, num_warps) / (float)hidden_dim + rms_eps) : 0.0f;

    if (hidden_dim <= 2048) {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float nw = norm_w ? __half2float(norm_w[d]) : 1.0f;
            sh_h[d] = __half2float(hidden[row_off + d]) * inv_h * nw;
            sh_e[d] = tok_emb ? (__half2float(tok_emb[row_off + d]) * inv_e * nw) : 0.0f;
        }
        __syncthreads();
    }

    int64_t proj_stride = (int64_t)2 * hidden_dim;
    for (int col = tid; col < hidden_dim; col += blockDim.x) {
        const half* w_col = proj_w + (int64_t)col * proj_stride;
        float acc = 0.0f;
        if (hidden_dim <= 2048) {
            for (int k = 0; k < hidden_dim; ++k) {
                acc += sh_h[k] * __half2float(w_col[k]);
                acc += sh_e[k] * __half2float(w_col[hidden_dim + k]);
            }
        } else {
            for (int k = 0; k < hidden_dim; ++k) {
                float nw = norm_w ? __half2float(norm_w[k]) : 1.0f;
                float hv = __half2float(hidden[row_off + k]) * inv_h * nw;
                float ev = tok_emb ? (__half2float(tok_emb[row_off + k]) * inv_e * nw) : 0.0f;
                acc += hv * __half2float(w_col[k]) + ev * __half2float(w_col[hidden_dim + k]);
            }
        }
        next_hidden[row_off + col] = __float2half(acc);
    }
}

__global__ void mtp_lm_head_kernel(
    const half* __restrict__ next_hidden,
    const half* __restrict__ lm_head_w,
    float* __restrict__ logits_out,
    int32_t hidden_dim,
    int32_t vocab_size)
{
    int b = blockIdx.y;
    int v = blockIdx.x * blockDim.y + threadIdx.y;
    if (v >= vocab_size) return;

    int lane = threadIdx.x;
    const half* h_row = next_hidden + (int64_t)b * hidden_dim;
    const half* w_row = lm_head_w + (int64_t)v * hidden_dim;
    float acc = 0.0f;
    for (int k = lane; k < hidden_dim; k += 32) {
        acc += __half2float(h_row[k]) * __half2float(w_row[k]);
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    if (lane == 0) {
        logits_out[(int64_t)b * vocab_size + v] = acc;
    }
}

__global__ void mtp_argmax_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ draft_tok_out,
    int32_t vocab_size)
{
    __shared__ float sh_warps[32];
    __shared__ int32_t sh_idx[32];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x >> 5;
    const float* row = logits + (int64_t)b * vocab_size;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float lv = row[v];
        if (lv > best_v) {
            best_v = lv;
            best_i = v;
        }
    }
    float gmax = -1e30f;
    int32_t gid = 0;
    sample_block_max_idx(best_v, best_i, sh_warps, sh_idx, num_warps, &gmax, &gid);
    if (tid == 0) draft_tok_out[b] = gid;
}

}  // namespace

extern "C" {

es_status_t es_sample_top_k_p(
    float* logits, const int32_t* d_history, const int32_t* d_hist_lens,
    int32_t* d_out_tokens, float* d_out_logprobs, int32_t bsz,
    int32_t vocab_size, int32_t history_stride, float temperature,
    int32_t top_k, float top_p, float rep_penalty, float freq_penalty,
    float pres_penalty, uint64_t rng_seed, es_stream_t stream)
{
    if (!logits || !d_out_tokens || vocab_size <= 0) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    if (d_history && d_hist_lens && history_stride > 0 &&
        (rep_penalty != 1.0f || freq_penalty != 0.0f || pres_penalty != 0.0f)) {
        apply_penalties_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
            logits, d_history, d_hist_lens, vocab_size, history_stride,
            rep_penalty, freq_penalty, pres_penalty);
    }
    sample_top_k_p_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
        logits, d_out_tokens, d_out_logprobs, vocab_size, temperature,
        top_k, top_p, rng_seed);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_mtp_draft_step(
    const void* hidden, const void* tok_emb, const void* proj_w,
    const void* norm_w, const void* lm_head_w, void* next_hidden_out,
    float* logits_out, int32_t* draft_tok_out, int32_t bsz,
    int32_t hidden_dim, int32_t vocab_size, float rms_eps,
    es_stream_t stream)
{
    if (!hidden || !proj_w || !next_hidden_out || hidden_dim <= 0) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    mtp_fusion_proj_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
        (const half*)hidden, (const half*)tok_emb, (const half*)proj_w,
        (const half*)norm_w, (half*)next_hidden_out, hidden_dim, rms_eps);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    if (lm_head_w && logits_out && vocab_size > 0) {
        dim3 block(32, 8, 1);
        dim3 grid((unsigned)((vocab_size + 7) / 8), (unsigned)bsz, 1);
        mtp_lm_head_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const half*)next_hidden_out, (const half*)lm_head_w, logits_out,
            hidden_dim, vocab_size);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

        if (draft_tok_out) {
            mtp_argmax_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                logits_out, draft_tok_out, vocab_size);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

}  // extern "C"
