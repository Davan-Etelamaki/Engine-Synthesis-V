// Token penalties, bitmask, logit bias, min-p, top-k-32, and fallback sampling kernels.

#include "sample_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

using namespace es_internal_sample;

namespace {

struct SampleWorkScratch {
    float minp_partial_val[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
    float topk32_partial_val[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
    int32_t topk32_partial_idx[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
    float topk32_partial_sum[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
    uint64_t topk32_partial_keys[ARGMAX_GRID_X * 32];
};

static SampleWorkScratch* get_sample_work_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<SampleWorkScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, false, stream);
}

constexpr int PENALTY_SMEM_SLOTS = 4096;  // 32 KiB shared memory (load factor <= 0.5 for hlen <= 2048)

__device__ __forceinline__ void apply_penalty_to_logit(
    float* row_logits, int32_t tok, int32_t count,
    float rep_penalty, float freq_penalty, float pres_penalty)
{
    float cur = row_logits[tok];
    if (rep_penalty != 1.0f && rep_penalty > 0.0f) {
        cur = (cur > 0.0f) ? (cur / rep_penalty) : (cur * rep_penalty);
    }
    if (pres_penalty != 0.0f) {
        cur -= pres_penalty;
    }
    if (freq_penalty != 0.0f) {
        cur -= freq_penalty * (float)count;
    }
    row_logits[tok] = cur;
}

__global__ void apply_penalties_smem_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ d_history,
    const int32_t* __restrict__ d_hist_lens,
    int32_t vocab_size,
    int32_t history_stride,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty)
{
    __shared__ int32_t sh_key[PENALTY_SMEM_SLOTS];
    __shared__ int32_t sh_cnt[PENALTY_SMEM_SLOTS];

    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    int hlen = d_hist_lens ? d_hist_lens[b] : 0;
    if (hlen <= 0) return;
    if (hlen > history_stride) hlen = history_stride;

    for (int s = tid; s < PENALTY_SMEM_SLOTS; s += blockDim.x) {
        sh_key[s] = -1;
        atomicExch(&sh_cnt[s], 0);
    }
    __syncthreads();

    const int32_t* hist = d_history + (int64_t)b * history_stride;
    constexpr uint32_t MASK = (uint32_t)(PENALTY_SMEM_SLOTS - 1);
    for (int i = tid; i < hlen; i += blockDim.x) {
        const int32_t tok = hist[i];
        if (tok < 0 || tok >= vocab_size) continue;
        uint32_t slot = ((uint32_t)tok * 2654435761u) & MASK;
        for (int p = 0; p < PENALTY_SMEM_SLOTS; ++p) {
            int32_t prev = atomicCAS(&sh_key[slot], -1, tok);
            if (prev == -1 || prev == tok) {
                atomicAdd(&sh_cnt[slot], 1);
                break;
            }
            slot = (slot + 1u) & MASK;
        }
    }
    __syncthreads();

    float* row_logits = logits + (int64_t)b * vocab_size;
    for (int s = tid; s < PENALTY_SMEM_SLOTS; s += blockDim.x) {
        const int32_t tok = sh_key[s];
        if (tok >= 0) {
            apply_penalty_to_logit(row_logits, tok, sh_cnt[s], rep_penalty, freq_penalty, pres_penalty);
        }
    }
}

__global__ void apply_penalties_gmem_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ d_history,
    const int32_t* __restrict__ d_hist_lens,
    int32_t* __restrict__ g_keys,
    int32_t* __restrict__ g_cnts,
    int32_t table_cap,
    int32_t vocab_size,
    int32_t history_stride,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty)
{
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    int hlen = d_hist_lens ? d_hist_lens[b] : 0;
    if (hlen <= 0) return;
    if (hlen > history_stride) hlen = history_stride;

    int32_t* keys = g_keys + (int64_t)b * table_cap;
    int32_t* cnts = g_cnts + (int64_t)b * table_cap;
    for (int s = tid; s < table_cap; s += blockDim.x) {
        keys[s] = -1;
        atomicExch(&cnts[s], 0);
    }
    __syncthreads();

    const int32_t* hist = d_history + (int64_t)b * history_stride;
    const uint32_t mask = (uint32_t)(table_cap - 1);
    for (int i = tid; i < hlen; i += blockDim.x) {
        const int32_t tok = hist[i];
        if (tok < 0 || tok >= vocab_size) continue;
        uint32_t slot = ((uint32_t)tok * 2654435761u) & mask;
        for (int p = 0; p < table_cap; ++p) {
            int32_t prev = atomicCAS(&keys[slot], -1, tok);
            if (prev == -1 || prev == tok) {
                atomicAdd(&cnts[slot], 1);
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
    __syncthreads();

    float* row_logits = logits + (int64_t)b * vocab_size;
    for (int s = tid; s < table_cap; s += blockDim.x) {
        const int32_t tok = keys[s];
        if (tok >= 0) {
            apply_penalty_to_logit(row_logits, tok, cnts[s], rep_penalty, freq_penalty, pres_penalty);
        }
    }
}

static bool get_penalty_gmem_table(
    int32_t bsz, int32_t table_cap, cudaStream_t stream,
    int32_t** out_keys, int32_t** out_cnts)
{
    if (bsz <= 0 || table_cap <= 0) return false;
    const size_t need_elems = (size_t)bsz * (size_t)table_cap;
    static std::mutex s_mu_k, s_mu_c;
    static es_internal::EsStreamBufSlot s_slots_k[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsStreamBufSlot s_slots_c[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret_k[es_internal::kEsMaxDevices] = {};
    static es_internal::EsRetiredBuf* s_ret_c[es_internal::kEsMaxDevices] = {};
    int32_t* pk = es_internal::es_get_stream_buf_slot<int32_t>(
        s_slots_k, s_ret_k, s_mu_k, nullptr, 0u, need_elems, false, stream);
    int32_t* pc = es_internal::es_get_stream_buf_slot<int32_t>(
        s_slots_c, s_ret_c, s_mu_c, nullptr, 0u, need_elems, false, stream);
    if (!pk || !pc) return false;
    *out_keys = pk;
    *out_cnts = pc;
    return true;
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

        bool is_first = true;
        for (int j = 0; j < i; ++j) {
            if (hist[j] == tok) {
                is_first = false;
                break;
            }
        }
        if (!is_first) continue;

        int count = 1;
        if (freq_penalty != 0.0f) {
            for (int j = i + 1; j < hlen; ++j) {
                if (hist[j] == tok) ++count;
            }
        }
        apply_penalty_to_logit(row_logits, tok, count, rep_penalty, freq_penalty, pres_penalty);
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

    // 1. Find global max & min over finite logits only
    float lmax = -INFINITY;
    float lmin = INFINITY;
    int32_t lmax_id = -1;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float lv = row[v];
        if (isfinite(lv)) {
            if (lv > lmax || (lv == lmax && (lmax_id < 0 || v < lmax_id))) {
                lmax = lv;
                lmax_id = v;
            }
            lmin = fminf(lmin, lv);
        }
    }
    float global_max = -INFINITY;
    int32_t argmax_id = -1;
    sample_block_max_idx(lmax, lmax_id, sh_warps, sh_idx, num_warps, &global_max, &argmax_id);

    if (!isfinite(global_max) || argmax_id < 0) {
        if (tid == 0) {
            d_out_tokens[b] = -1;
            if (d_out_logprobs) d_out_logprobs[b] = 0.0f;
        }
        return;
    }

    // Compute unscaled logsumexp for accurate logprobs when requested
    float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    float local_sum_exp = 0.0f;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float lv = row[v];
        if (isfinite(lv)) {
            local_sum_exp += expf((lv - global_max) * inv_temp);
        }
    }
    float total_sum_exp = sample_block_sum(local_sum_exp, sh_warps, num_warps);
    float log_z = global_max * inv_temp + logf(fmaxf(total_sum_exp, 1e-20f));

    if (temperature <= 0.0f || top_k == 1) {
        if (tid == 0) {
            d_out_tokens[b] = argmax_id;
            if (d_out_logprobs) {
                d_out_logprobs[b] = row[argmax_id] * inv_temp - log_z;
            }
        }
        return;
    }

    if (top_k > 256) return;
    // 2. Top-k shortlist path when 1 < top_k <= 256
    if (top_k > 1 && top_k <= 256) {
        float cand_sum = 0.0f;
        int k_eff = 0;
        for (int k = 0; k < top_k; ++k) {
            float bv = -INFINITY;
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
                    if (isfinite(lv) && (lv > bv || (lv == bv && (bi < 0 || v < bi)))) {
                        bv = lv;
                        bi = v;
                    }
                }
            }
            float best_v = -INFINITY;
            int32_t best_i = -1;
            sample_block_max_idx(bv, bi, sh_warps, sh_idx, num_warps, &best_v, &best_i);
            if (best_i < 0 || !isfinite(best_v)) {
                break;
            }
            if (tid == 0) {
                float prob = expf((best_v - global_max) * inv_temp);
                sh_cand_id[k] = best_i;
                sh_cand_val[k] = prob;
                cand_sum += prob;
            }
            k_eff = k + 1;
            __syncthreads();
        }
        if (tid == 0) {
            int32_t chosen = argmax_id;
            if (k_eff > 0 && cand_sum > 0.0f) {
                float p_cut = (top_p > 0.0f && top_p < 1.0f) ? (top_p * cand_sum) : cand_sum;
                float kept_sum = 0.0f;
                int keep_n = 0;
                for (int k = 0; k < k_eff; ++k) {
                    if (k == 0 || kept_sum < p_cut) {
                        kept_sum += sh_cand_val[k];
                        keep_n = k + 1;
                    } else {
                        break;
                    }
                }
                float u = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL)) * kept_sum;
                float cdf = 0.0f;
                chosen = sh_cand_id[0];
                for (int k = 0; k < keep_n; ++k) {
                    cdf += sh_cand_val[k];
                    if (cdf >= u) {
                        chosen = sh_cand_id[k];
                        break;
                    }
                }
            }
            if (chosen < 0) chosen = argmax_id;
            d_out_tokens[b] = chosen;
            if (d_out_logprobs) {
                d_out_logprobs[b] = row[chosen] * inv_temp - log_z;
            }
        }
        return;
    }

    // 3. Full-vocab binary search for top-p threshold tau over finite logits
    float global_min = sample_block_min(lmin, sh_warps, num_warps);
    if (!isfinite(global_min)) global_min = global_max;

    float lo = global_min;
    float hi = global_max;
    float target_mass = ((top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f) * total_sum_exp;
    for (int it = 0; it < 20; ++it) {
        float mid = lo + 0.5f * (hi - lo);
        float partial = 0.0f;
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float lv = row[v];
            if (isfinite(lv) && lv >= mid) {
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
        if (isfinite(lv) && lv >= tau) kept_partial += expf((lv - global_max) * inv_temp);
    }
    float kept_mass = sample_block_sum(kept_partial, sh_warps, num_warps);
    float u_target = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL)) * kept_mass;

    // Parallel warp scan over kept tokens to select the sample deterministically without dynamic alloc
    __shared__ int sh_done;
    float prefix_base = 0.0f;
    if (tid == 0) {
        sh_cand_id[0] = argmax_id;
        sh_done = 0;
    }
    __syncthreads();
    for (int base = 0; base < vocab_size; base += blockDim.x) {
        int v = base + tid;
        float w = 0.0f;
        if (v < vocab_size) {
            float lv = row[v];
            if (isfinite(lv) && lv >= tau) {
                w = expf((lv - global_max) * inv_temp);
            }
        }
        sh_cand_val[tid] = w;
        __syncthreads();
        if (tid == 0) {
            for (int j = 0; j < blockDim.x && (base + j) < vocab_size; ++j) {
                prefix_base += sh_cand_val[j];
                if (prefix_base >= u_target) {
                    sh_cand_id[0] = base + j;
                    sh_done = 1;
                    break;
                }
            }
        }
        __syncthreads();
        if (sh_done) break;
    }

    if (tid == 0) {
        int32_t chosen = sh_cand_id[0];
        if (chosen < 0) chosen = argmax_id;
        d_out_tokens[b] = chosen;
        if (d_out_logprobs) {
            d_out_logprobs[b] = row[chosen] * inv_temp - log_z;
        }
    }
}

__device__ __forceinline__ float sample_block_max(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, m));
    }
    if (lane == 0) sh_warps[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < num_warps) ? sh_warps[lane] : -INFINITY;
        for (int m = 16; m > 0; m >>= 1) {
            t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, m));
        }
        if (lane == 0) sh_warps[0] = t;
    }
    __syncthreads();
    return sh_warps[0];
}

__global__ void apply_token_bitmask_kernel(
    float* __restrict__ logits,
    const uint32_t* __restrict__ bitmask,
    int32_t vocab_size,
    int32_t words)
{
    int row = blockIdx.y;
    int tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= vocab_size) return;

    uint32_t word = bitmask[(int64_t)row * words + (tok >> 5)];
    if (((word >> (tok & 31)) & 1u) == 0u) {
        logits[(int64_t)row * vocab_size + tok] = -INFINITY;
    }
}


__global__ void min_p_max_stage1_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    SampleWorkScratch* __restrict__ ws)
{
    __shared__ float sh_warps[32];
    const int row = (int)blockIdx.y;
    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);
    const float* row_logits = logits + (int64_t)row * vocab_size;
    const int stride = (int)(gridDim.x * blockDim.x);
    const int start = cta * (int)blockDim.x + tid;

    float lmax = -INFINITY;
    if ((((uintptr_t)row_logits) & 15u) == 0u) {
        const int vec_n = vocab_size >> 2;
        const float4* ptr4 = reinterpret_cast<const float4*>(row_logits);
        for (int vi = start; vi < vec_n; vi += stride) {
            float4 v4 = ptr4[vi];
            if (v4.x > lmax) lmax = v4.x;
            if (v4.y > lmax) lmax = v4.y;
            if (v4.z > lmax) lmax = v4.z;
            if (v4.w > lmax) lmax = v4.w;
        }
        for (int v = (vec_n << 2) + start; v < vocab_size; v += stride) {
            float lv = row_logits[v];
            if (lv > lmax) lmax = lv;
        }
    } else {
        for (int v = start; v < vocab_size; v += stride) {
            float lv = row_logits[v];
            if (lv > lmax) lmax = lv;
        }
    }

    float bmax = sample_block_max(lmax, sh_warps, num_warps);
    if (tid == 0) {
        ws->minp_partial_val[row * ARGMAX_GRID_X + cta] = bmax;
    }
}

__global__ void min_p_max_stage2_kernel(SampleWorkScratch* __restrict__ ws)
{
    __shared__ float sh_warps[32];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);
    const float v = (tid < ARGMAX_GRID_X) ? ws->minp_partial_val[row * ARGMAX_GRID_X + tid] : -INFINITY;
    float gmax = sample_block_max(v, sh_warps, num_warps);
    if (tid == 0) {
        ws->minp_partial_val[row * ARGMAX_GRID_X] = gmax;
    }
}

__global__ void min_p_apply_kernel(
    float* __restrict__ logits,
    int32_t vocab_size,
    float log_min_p_div_inv_temp,
    const SampleWorkScratch* __restrict__ ws)
{
    const int row = (int)blockIdx.y;
    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float max_logit = ws->minp_partial_val[row * ARGMAX_GRID_X];
    if (!isfinite(max_logit)) return;

    const float threshold = max_logit + log_min_p_div_inv_temp;
    float* row_logits = logits + (int64_t)row * vocab_size;
    const int stride = (int)(gridDim.x * blockDim.x);
    const int start = cta * (int)blockDim.x + tid;

    if ((((uintptr_t)row_logits) & 15u) == 0u) {
        const int vec_n = vocab_size >> 2;
        float4* ptr4 = reinterpret_cast<float4*>(row_logits);
        for (int vi = start; vi < vec_n; vi += stride) {
            float4 v4 = ptr4[vi];
            if (v4.x < threshold) v4.x = -INFINITY;
            if (v4.y < threshold) v4.y = -INFINITY;
            if (v4.z < threshold) v4.z = -INFINITY;
            if (v4.w < threshold) v4.w = -INFINITY;
            ptr4[vi] = v4;
        }
        for (int v = (vec_n << 2) + start; v < vocab_size; v += stride) {
            if (row_logits[v] < threshold) row_logits[v] = -INFINITY;
        }
    } else {
        for (int v = start; v < vocab_size; v += stride) {
            if (row_logits[v] < threshold) row_logits[v] = -INFINITY;
        }
    }
}

__global__ void min_p_filter_kernel(
    float* __restrict__ logits,
    int32_t vocab_size,
    float min_p,
    float inv_temp)
{
    __shared__ float sh_warps[32];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x >> 5;
    float* row_logits = logits + (int64_t)row * vocab_size;

    float lmax = -INFINITY;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float lv = row_logits[v];
        if (lv > lmax) {
            lmax = lv;
        }
    }

    float max_logit = sample_block_max(lmax, sh_warps, num_warps);
    if (min_p > 0.0f && isfinite(max_logit)) {
        float threshold = max_logit + logf(min_p) / inv_temp;
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            if (row_logits[v] < threshold) {
                row_logits[v] = -INFINITY;
            }
        }
    }
}


__global__ void apply_logit_bias_f32_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ d_ids,
    const float* __restrict__ d_deltas,
    int32_t n,
    int32_t vocab_size)
{
    const int32_t idx = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int32_t tok = d_ids[idx];
    if (tok >= 0 && tok < vocab_size) {
        atomicAdd(&logits[tok], d_deltas[idx]);
    }
}

__global__ void top_k_p_filter_fallback_kernel(
    float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    int32_t top_k,
    float top_p)
{
    __shared__ float sh_warps[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_cand_val[256];
    __shared__ int32_t sh_cand_id[256];
    __shared__ int32_t sh_keep_n;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    float* row = logits + (int64_t)b * vocab_size;

    float lmax = -INFINITY;
    float lmin = INFINITY;
    int32_t lmax_id = -1;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        float lv = row[v];
        if (isfinite(lv)) {
            if (lv > lmax || (lv == lmax && (lmax_id < 0 || v < lmax_id))) {
                lmax = lv;
                lmax_id = v;
            }
            lmin = fminf(lmin, lv);
        }
    }
    float global_max = -INFINITY;
    int32_t argmax_id = -1;
    sample_block_max_idx(lmax, lmax_id, sh_warps, sh_idx, num_warps, &global_max, &argmax_id);
    if (!isfinite(global_max) || argmax_id < 0) return;

    if (top_k > 256) return;
    if (top_k > 0 && top_k <= 256) {
        float cand_sum = 0.0f;
        int k_eff = 0;
        for (int k = 0; k < top_k; ++k) {
            float bv = -INFINITY;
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
                    if (isfinite(lv) && (lv > bv || (lv == bv && (bi < 0 || v < bi)))) {
                        bv = lv;
                        bi = v;
                    }
                }
            }
            float best_v = -INFINITY;
            int32_t best_i = -1;
            sample_block_max_idx(bv, bi, sh_warps, sh_idx, num_warps, &best_v, &best_i);
            if (best_i < 0 || !isfinite(best_v)) break;
            if (tid == 0) {
                sh_cand_id[k] = best_i;
                sh_cand_val[k] = best_v;
                cand_sum += expf((best_v - global_max) * inv_temp);
            }
            k_eff = k + 1;
            __syncthreads();
        }
        if (tid == 0) {
            int keep_n = k_eff;
            if (top_p > 0.0f && top_p < 1.0f && cand_sum > 0.0f) {
                float p_cut = top_p * cand_sum;
                float kept_sum = 0.0f;
                keep_n = 0;
                for (int k = 0; k < k_eff; ++k) {
                    if (k == 0 || kept_sum < p_cut) {
                        kept_sum += expf((sh_cand_val[k] - global_max) * inv_temp);
                        keep_n = k + 1;
                    } else {
                        break;
                    }
                }
            }
            sh_keep_n = keep_n;
        }
        __syncthreads();
        const int keep_n = sh_keep_n;
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            row[v] = -INFINITY;
        }
        __syncthreads();
        if (tid < keep_n) {
            int32_t id = sh_cand_id[tid];
            if (id >= 0 && id < vocab_size) {
                row[id] = sh_cand_val[tid];
            }
        }
        return;
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        float local_sum = 0.0f;
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float lv = row[v];
            if (isfinite(lv)) local_sum += expf((lv - global_max) * inv_temp);
        }
        float total_sum = sample_block_sum(local_sum, sh_warps, num_warps);
        float global_min = sample_block_min(lmin, sh_warps, num_warps);
        if (!isfinite(global_min)) global_min = global_max;
        float lo = global_min;
        float hi = global_max;
        float target_mass = top_p * total_sum;
        for (int it = 0; it < 24; ++it) {
            float mid = lo + 0.5f * (hi - lo);
            float partial = 0.0f;
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                float lv = row[v];
                if (isfinite(lv) && lv >= mid) {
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
        for (int v = tid; v < vocab_size; v += blockDim.x) {
            float lv = row[v];
            if (v != argmax_id && isfinite(lv) && lv < tau) {
                row[v] = -INFINITY;
            }
        }
    }
}

__device__ __forceinline__ uint64_t topk32_pack_key(float lv, int32_t id) {
    if (!isfinite(lv) || id < 0) return 0ULL;
    return (static_cast<uint64_t>(float_to_ordered_u32(lv)) << 32) |
           static_cast<uint64_t>(~static_cast<uint32_t>(id));
}

__device__ __forceinline__ float topk32_unpack_val(uint64_t key) {
    if (key == 0ULL) return -INFINITY;
    uint32_t u = static_cast<uint32_t>(key >> 32);
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ int32_t topk32_unpack_id(uint64_t key) {
    if (key == 0ULL) return -1;
    return static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFULL));
}

__device__ __forceinline__ uint64_t warp_bitonic_sort_asc_u64(uint64_t val, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
            const bool is_hi = ((lane & stride) != 0);
            const bool keep_max = (asc == is_hi);
            val = keep_max ? (val > other ? val : other) : (val < other ? val : other);
        }
    }
    return val;
}

__device__ __forceinline__ uint64_t warp_bitonic_merge_desc_u64(uint64_t val, int lane) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
        const bool is_hi = ((lane & stride) != 0);
        val = is_hi ? (val < other ? val : other) : (val > other ? val : other);
    }
    return val;
}

__device__ __forceinline__ uint64_t warp_merge_unsorted_topk32(
    uint64_t top_key, uint64_t cand, int lane)
{
    cand = warp_bitonic_sort_asc_u64(cand, lane);
    uint64_t m = (top_key > cand) ? top_key : cand;
    return warp_bitonic_merge_desc_u64(m, lane);
}

__device__ __forceinline__ uint64_t warp_merge_sorted_asc_topk32(
    uint64_t top_key, uint64_t other_asc, int lane)
{
    uint64_t m = (top_key > other_asc) ? top_key : other_asc;
    return warp_bitonic_merge_desc_u64(m, lane);
}


template <bool NEED_LOGPROB>
__global__ void sample_topk32_stage1_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    int32_t top_k,
    SampleWorkScratch* __restrict__ ws)
{
    constexpr int NUM_WARPS = 8;
    __shared__ uint64_t sh_keys[NUM_WARPS][33]; // +1 pad avoids 32-bank stride
    __shared__ float sh_val[NUM_WARPS];
    __shared__ int32_t sh_idx[NUM_WARPS];
    __shared__ float sh_sum[NUM_WARPS];

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_lane = top_k - 1;

    uint64_t top_key = 0ULL;
    uint64_t thresh = 0ULL;
    float thresh_f = -INFINITY;

    float lmax = -INFINITY;
    int32_t lmax_id = -1;
    float lsum = 0.0f;

    auto merge_candidate = [&](float lv, int32_t id) {
        const bool ok = isfinite(lv) && (lv >= thresh_f);
        if (__any_sync(0xFFFFFFFFu, ok)) {
            uint64_t ck = ok ? topk32_pack_key(lv, id) : 0ULL;
            if (__any_sync(0xFFFFFFFFu, ck > thresh)) {
                top_key = warp_merge_unsorted_topk32(top_key, ck, lane);
                thresh = __shfl_sync(0xFFFFFFFFu, top_key, k_lane);
                thresh_f = topk32_unpack_val(thresh);
            }
        }
    };

    const int warp_start = (cta * NUM_WARPS + warp_id) * 32;
    const int warp_stride = ARGMAX_GRID_X * 256;

    if ((((uintptr_t)logits) & 15u) == 0u) {
        const int vec_n = vocab_size >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(logits);
        for (int base_vi = warp_start; base_vi < vec_n; base_vi += warp_stride) {
            const int vi = base_vi + lane;
            const bool valid = (vi < vec_n);
            const float4 v4 = valid ? row4[vi] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const int base = vi << 2;
            if constexpr (NEED_LOGPROB) {
                if (valid) {
                    if (isfinite(v4.x)) argmax_accum_elem(v4.x, base, inv_temp, lmax, lmax_id, lsum);
                    if (isfinite(v4.y)) argmax_accum_elem(v4.y, base + 1, inv_temp, lmax, lmax_id, lsum);
                    if (isfinite(v4.z)) argmax_accum_elem(v4.z, base + 2, inv_temp, lmax, lmax_id, lsum);
                    if (isfinite(v4.w)) argmax_accum_elem(v4.w, base + 3, inv_temp, lmax, lmax_id, lsum);
                }
            }
            const bool any_hit = valid && (
                (isfinite(v4.x) && v4.x >= thresh_f) ||
                (isfinite(v4.y) && v4.y >= thresh_f) ||
                (isfinite(v4.z) && v4.z >= thresh_f) ||
                (isfinite(v4.w) && v4.w >= thresh_f));
            if (__any_sync(0xFFFFFFFFu, any_hit)) {
                merge_candidate(valid ? v4.x : -INFINITY, base);
                merge_candidate(valid ? v4.y : -INFINITY, base + 1);
                merge_candidate(valid ? v4.z : -INFINITY, base + 2);
                merge_candidate(valid ? v4.w : -INFINITY, base + 3);
            }
        }
        const int tail_start = (vec_n << 2) + warp_start;
        for (int base_v = tail_start; base_v < vocab_size; base_v += warp_stride) {
            const int v = base_v + lane;
            const float lv = (v < vocab_size) ? logits[v] : -INFINITY;
            if constexpr (NEED_LOGPROB) {
                if (v < vocab_size && isfinite(lv)) {
                    argmax_accum_elem(lv, v, inv_temp, lmax, lmax_id, lsum);
                }
            }
            merge_candidate(lv, v);
        }
    } else {
        for (int base_v = warp_start; base_v < vocab_size; base_v += warp_stride) {
            const int v = base_v + lane;
            const float lv = (v < vocab_size) ? logits[v] : -INFINITY;
            if constexpr (NEED_LOGPROB) {
                if (v < vocab_size && isfinite(lv)) {
                    argmax_accum_elem(lv, v, inv_temp, lmax, lmax_id, lsum);
                }
            }
            merge_candidate(lv, v);
        }
    }

    sh_keys[warp_id][lane] = top_key;
    __syncthreads();

    if (warp_id == 0) {
        uint64_t merged = sh_keys[0][lane];
        #pragma unroll
        for (int w = 1; w < NUM_WARPS; ++w) {
            uint64_t other_asc = sh_keys[w][31 - lane];
            merged = warp_merge_sorted_asc_topk32(merged, other_asc, lane);
        }
        ws->topk32_partial_keys[cta * 32 + lane] = merged;
    }

    if constexpr (NEED_LOGPROB) {
        float best_v = -INFINITY;
        int32_t best_i = -1;
        float best_s = 0.0f;
        sample_block_max_idx_lse<false>(
            lmax, lmax_id, lsum, inv_temp,
            sh_val, sh_idx, sh_sum, NUM_WARPS,
            &best_v, &best_i, &best_s);
        if (tid == 0) {
            ws->topk32_partial_val[cta] = best_v;
            ws->topk32_partial_idx[cta] = best_i;
            ws->topk32_partial_sum[cta] = best_s;
        }
    }
}

template <bool NEED_LOGPROB>
__global__ void sample_topk32_stage2_kernel(
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    float inv_temp,
    int32_t top_k,
    float top_p,
    uint64_t rng_seed,
    const SampleWorkScratch* __restrict__ ws)
{
    constexpr int NUM_WARPS = 8;
    constexpr int CTAS_PER_WARP = ARGMAX_GRID_X / NUM_WARPS;
    __shared__ uint64_t sh_keys[NUM_WARPS][33]; // +1 pad avoids 32-bank stride
    __shared__ float sh_sel_val[32];
    __shared__ float sh_sel_prob[32];
    __shared__ int32_t sh_sel_id[32];
    __shared__ float sh_val[NUM_WARPS];
    __shared__ int32_t sh_idx[NUM_WARPS];
    __shared__ float sh_sum[NUM_WARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int cta_start = warp_id * CTAS_PER_WARP;
    uint64_t top_key = ws->topk32_partial_keys[cta_start * 32 + lane];
    #pragma unroll
    for (int i = 1; i < CTAS_PER_WARP; ++i) {
        uint64_t other_asc = ws->topk32_partial_keys[(cta_start + i) * 32 + (31 - lane)];
        top_key = warp_merge_sorted_asc_topk32(top_key, other_asc, lane);
    }

    sh_keys[warp_id][lane] = top_key;
    __syncthreads();

    float log_z = 0.0f;
    if constexpr (NEED_LOGPROB) {
        float v = (tid < ARGMAX_GRID_X) ? ws->topk32_partial_val[tid] : -INFINITY;
        int32_t idx = (tid < ARGMAX_GRID_X) ? ws->topk32_partial_idx[tid] : -1;
        float s = (tid < ARGMAX_GRID_X) ? ws->topk32_partial_sum[tid] : 0.0f;
        float best_v = -INFINITY;
        int32_t best_i = -1;
        float best_s = 0.0f;
        sample_block_max_idx_lse<false>(
            v, idx, s, inv_temp,
            sh_val, sh_idx, sh_sum, NUM_WARPS,
            &best_v, &best_i, &best_s);
        if (tid == 0) {
            log_z = (best_s > 0.0f && isfinite(best_v))
                        ? (best_v * inv_temp + logf(best_s))
                        : 0.0f;
        }
    }

    if (warp_id == 0) {
        uint64_t merged = sh_keys[0][lane];
        #pragma unroll
        for (int w = 1; w < NUM_WARPS; ++w) {
            uint64_t other_asc = sh_keys[w][31 - lane];
            merged = warp_merge_sorted_asc_topk32(merged, other_asc, lane);
        }

        const float val = topk32_unpack_val(merged);
        const int32_t id = topk32_unpack_id(merged);
        const float gmax = __shfl_sync(0xFFFFFFFFu, val, 0);

        if (lane < top_k) {
            sh_sel_id[lane] = id;
            sh_sel_val[lane] = val;
            sh_sel_prob[lane] = (id >= 0 && isfinite(gmax))
                                    ? expf((val - gmax) * inv_temp)
                                    : 0.0f;
        }
        __syncwarp();

        if (lane == 0) {
            int k_eff = 0;
            float cand_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                if (sh_sel_id[k] < 0) break;
                cand_sum += sh_sel_prob[k];
                ++k_eff;
            }
            if (k_eff <= 0 || !(cand_sum > 0.0f) || !isfinite(cand_sum)) {
                d_out_tokens[0] = 0;
                if constexpr (NEED_LOGPROB) {
                    if (d_out_logprobs) d_out_logprobs[0] = 0.0f;
                }
                return;
            }
            const float p_cut = (top_p > 0.0f && top_p < 1.0f) ? (top_p * cand_sum) : cand_sum;
            float kept_sum = 0.0f;
            int keep_n = 0;
            for (int k = 0; k < k_eff; ++k) {
                if (k == 0 || kept_sum < p_cut) {
                    kept_sum += sh_sel_prob[k];
                    keep_n = k + 1;
                } else {
                    break;
                }
            }
            const float u = splitmix64_u01(rng_seed ^ 1ULL) * kept_sum;
            float cdf = 0.0f;
            int32_t chosen = sh_sel_id[0];
            float chosen_val = sh_sel_val[0];
            for (int k = 0; k < keep_n; ++k) {
                cdf += sh_sel_prob[k];
                if (cdf >= u) {
                    chosen = sh_sel_id[k];
                    chosen_val = sh_sel_val[k];
                    break;
                }
            }
            if (chosen < 0) chosen = 0;
            d_out_tokens[0] = chosen;
            if constexpr (NEED_LOGPROB) {
                if (d_out_logprobs) {
                    d_out_logprobs[0] = chosen_val * inv_temp - log_z;
                }
            }
        }
    }
}

template <bool NEED_LOGPROB>
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    SampleWorkScratch* __restrict__ ws)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];

    int b = blockIdx.y;
    int cta = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x >> 5;
    const float* row = logits + (int64_t)b * vocab_size;

    float lmax = -INFINITY;
    int32_t lmax_id = -1;
    float lsum = 0.0f;
    int stride = gridDim.x * blockDim.x;
    int start = cta * blockDim.x + tid;

    // Vectorized float4 pass when row pointer is 16-byte aligned.
    if ((((uintptr_t)row) & 15u) == 0u) {
        int vec_n = vocab_size >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int vi = start; vi < vec_n; vi += stride) {
            float4 v4 = row4[vi];
            int base = vi << 2;
            if constexpr (NEED_LOGPROB) {
                argmax_accum_elem(v4.x, base, inv_temp, lmax, lmax_id, lsum);
                argmax_accum_elem(v4.y, base + 1, inv_temp, lmax, lmax_id, lsum);
                argmax_accum_elem(v4.z, base + 2, inv_temp, lmax, lmax_id, lsum);
                argmax_accum_elem(v4.w, base + 3, inv_temp, lmax, lmax_id, lsum);
            } else {
                if (v4.x > lmax) { lmax = v4.x; lmax_id = base; }
                if (v4.y > lmax) { lmax = v4.y; lmax_id = base + 1; }
                if (v4.z > lmax) { lmax = v4.z; lmax_id = base + 2; }
                if (v4.w > lmax) { lmax = v4.w; lmax_id = base + 3; }
            }
        }
        int tail_start = (vec_n << 2) + start;
        for (int v = tail_start; v < vocab_size; v += stride) {
            float lv = row[v];
            if constexpr (NEED_LOGPROB) {
                argmax_accum_elem(lv, v, inv_temp, lmax, lmax_id, lsum);
            } else {
                if (lv > lmax) { lmax = lv; lmax_id = v; }
            }
        }
    } else {
        for (int v = start; v < vocab_size; v += stride) {
            float lv = row[v];
            if constexpr (NEED_LOGPROB) {
                argmax_accum_elem(lv, v, inv_temp, lmax, lmax_id, lsum);
            } else {
                if (lv > lmax) { lmax = lv; lmax_id = v; }
            }
        }
    }

    float best_v = -INFINITY;
    int32_t best_i = -1;
    if constexpr (NEED_LOGPROB) {
        float best_s = 0.0f;
        sample_block_max_idx_lse<false>(
            lmax, lmax_id, lsum, inv_temp,
            sh_val, sh_idx, sh_sum, num_warps,
            &best_v, &best_i, &best_s);
        if (tid == 0) {
            int out_off = b * ARGMAX_GRID_X + cta;
            ws->topk32_partial_val[out_off] = best_v;
            ws->topk32_partial_idx[out_off] = best_i;
            ws->topk32_partial_sum[out_off] = best_s;
        }
    } else {
        sample_block_max_idx<false>(lmax, lmax_id, sh_val, sh_idx, num_warps, &best_v, &best_i);
        if (tid == 0) {
            int out_off = b * ARGMAX_GRID_X + cta;
            ws->topk32_partial_val[out_off] = best_v;
            ws->topk32_partial_idx[out_off] = best_i;
        }
    }
}

template <bool NEED_LOGPROB>
__global__ void argmax_stage2_kernel(
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    float inv_temp,
    const SampleWorkScratch* __restrict__ ws)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x >> 5;
    int base = b * ARGMAX_GRID_X;

    float v = (tid < ARGMAX_GRID_X) ? ws->topk32_partial_val[base + tid] : -INFINITY;
    int32_t idx = (tid < ARGMAX_GRID_X) ? ws->topk32_partial_idx[base + tid] : -1;

    float gmax = -INFINITY;
    int32_t gid = -1;
    if constexpr (NEED_LOGPROB) {
        float s = (tid < ARGMAX_GRID_X) ? ws->topk32_partial_sum[base + tid] : 0.0f;
        float gsum = 0.0f;
        sample_block_max_idx_lse<false>(
            v, idx, s, inv_temp,
            sh_val, sh_idx, sh_sum, num_warps,
            &gmax, &gid, &gsum);
        if (tid == 0) {
            if (d_out_tokens) d_out_tokens[b] = (gid >= 0) ? gid : -1;
            if (d_out_logprobs) {
                d_out_logprobs[b] = -logf(fmaxf(gsum, 1e-20f));
            }
        }
    } else {
        sample_block_max_idx<false>(v, idx, sh_val, sh_idx, num_warps, &gmax, &gid);
        if (tid == 0) {
            if (d_out_tokens) d_out_tokens[b] = (gid >= 0) ? gid : -1;
        }
    }
}


}  // namespace

namespace es_internal_sample {

void launch_argmax_f32(
    const float* logits, int32_t* d_out_tokens, float* d_out_logprobs,
    int32_t bsz, int32_t vocab_size, float inv_temp, cudaStream_t stream)
{
    dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)bsz, 1u);
    SampleWorkScratch* ws = get_sample_work_scratch(stream);
    if (!ws) {
        sample_top_k_p_kernel<<<(unsigned)bsz, 256, 0, stream>>>(
            logits, d_out_tokens, d_out_logprobs, vocab_size, 0.0f, 1, 1.0f, 0ULL);
        return;
    }
    if (d_out_logprobs != nullptr) {
        argmax_stage1_kernel<true><<<grid1, 256, 0, stream>>>(
            logits, vocab_size, inv_temp, ws);
        argmax_stage2_kernel<true><<<(unsigned)bsz, ARGMAX_GRID_X, 0, stream>>>(
            d_out_tokens, d_out_logprobs, inv_temp, ws);
    } else {
        argmax_stage1_kernel<false><<<grid1, 256, 0, stream>>>(
            logits, vocab_size, 1.0f, ws);
        argmax_stage2_kernel<false><<<(unsigned)bsz, ARGMAX_GRID_X, 0, stream>>>(
            d_out_tokens, nullptr, 1.0f, ws);
    }
}

void launch_sample_topk32(
    const float* logits, int32_t* d_out_tokens, float* d_out_logprobs,
    int32_t vocab_size, float inv_temp, int32_t top_k, float top_p,
    uint64_t rng_seed, cudaStream_t stream)
{
    SampleWorkScratch* ws = get_sample_work_scratch(stream);
    if (!ws) {
        const float temp = (inv_temp > 0.0f) ? (1.0f / inv_temp) : 0.0f;
        sample_top_k_p_kernel<<<1u, 256, 0, stream>>>(
            logits, d_out_tokens, d_out_logprobs, vocab_size, temp, top_k, top_p, rng_seed);
        return;
    }
    if (d_out_logprobs != nullptr) {
        sample_topk32_stage1_kernel<true><<<ARGMAX_GRID_X, 256, 0, stream>>>(
            logits, vocab_size, inv_temp, top_k, ws);
        sample_topk32_stage2_kernel<true><<<1, 256, 0, stream>>>(
            d_out_tokens, d_out_logprobs, inv_temp, top_k, top_p, rng_seed, ws);
    } else {
        sample_topk32_stage1_kernel<false><<<ARGMAX_GRID_X, 256, 0, stream>>>(
            logits, vocab_size, inv_temp, top_k, ws);
        sample_topk32_stage2_kernel<false><<<1, 256, 0, stream>>>(
            d_out_tokens, nullptr, inv_temp, top_k, top_p, rng_seed, ws);
    }
}

void launch_sample_top_k_p_fallback(
    const float* logits, int32_t* d_out_tokens, float* d_out_logprobs,
    int32_t bsz, int32_t vocab_size, float temperature,
    int32_t top_k, float top_p, uint64_t rng_seed, cudaStream_t stream)
{
    sample_top_k_p_kernel<<<(unsigned)bsz, 256, 0, stream>>>(
        logits, d_out_tokens, d_out_logprobs, vocab_size, temperature,
        top_k, top_p, rng_seed);
}

void launch_top_k_p_filter_fallback(
    float* logits, int32_t rows, int32_t vocab_size,
    float inv_temp, int32_t top_k, float top_p, cudaStream_t stream)
{
    top_k_p_filter_fallback_kernel<<<(unsigned)rows, 256, 0, stream>>>(
        logits, vocab_size, inv_temp, top_k, top_p);
}

}  // namespace es_internal_sample

bool es_ops_try_fast_argmax_f32(
    const float* logits, int32_t* d_out_tokens, int32_t bsz,
    int32_t vocab_size, cudaStream_t stream)
{
    if (bsz > ARGMAX_MAX_BSZ || vocab_size < 4096) return false;
    SampleWorkScratch* ws = get_sample_work_scratch(stream);
    if (!ws) return false;
    dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)bsz, 1u);
    argmax_stage1_kernel<false><<<grid1, 256, 0, stream>>>(
        logits, vocab_size, 1.0f, ws);
    argmax_stage2_kernel<false><<<(unsigned)bsz, ARGMAX_GRID_X, 0, stream>>>(
        d_out_tokens, nullptr, 1.0f, ws);
    return true;
}


extern "C" {

es_status_t es_apply_penalties_f32(
    float* logits, const int32_t* history, const int32_t* hist_lens,
    int32_t rows, int32_t vocab_size, int32_t hist_stride,
    float rep_penalty, float freq_penalty, float pres_penalty,
    es_stream_t stream)
{
    if (!logits || vocab_size <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    const bool has_penalty = (rep_penalty != 1.0f || freq_penalty != 0.0f || pres_penalty != 0.0f);
    if (has_penalty) {
        if (!history || !hist_lens || hist_stride <= 0) {
            return ES_ERR_INVALID_ARG;
        }
        cudaStream_t cu_stream = (cudaStream_t)stream;
        if (hist_stride <= (PENALTY_SMEM_SLOTS / 2)) {
            apply_penalties_smem_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
                logits, history, hist_lens, vocab_size, hist_stride,
                rep_penalty, freq_penalty, pres_penalty);
        } else {
            int32_t table_cap = PENALTY_SMEM_SLOTS;
            while (table_cap < hist_stride * 2 && table_cap < (1 << 24)) table_cap <<= 1;
            int32_t* g_keys = nullptr;
            int32_t* g_cnts = nullptr;
            if (get_penalty_gmem_table(rows, table_cap, cu_stream, &g_keys, &g_cnts)) {
                apply_penalties_gmem_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
                    logits, history, hist_lens, g_keys, g_cnts, table_cap,
                    vocab_size, hist_stride, rep_penalty, freq_penalty, pres_penalty);
            } else {
                apply_penalties_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
                    logits, history, hist_lens, vocab_size, hist_stride,
                    rep_penalty, freq_penalty, pres_penalty);
            }
        }
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_apply_token_bitmask_f32(
    float* logits, const uint32_t* bitmask, int32_t vocab_size,
    int32_t rows, es_stream_t stream)
{
    if (!logits || !bitmask || vocab_size <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;

    int32_t words = (vocab_size + 31) >> 5;
    dim3 block(256, 1, 1);
    dim3 grid((unsigned)((vocab_size + 255) / 256), (unsigned)rows, 1);
    apply_token_bitmask_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        logits, bitmask, vocab_size, words);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_min_p_filter_f32(
    float* logits, int32_t vocab_size, int32_t rows,
    float min_p, float inv_temp, es_stream_t stream)
{
    if (!logits || vocab_size <= 0 ||
        !(min_p >= 0.0f && min_p <= 1.0f) ||
        !(inv_temp > 0.0f) || !isfinite(inv_temp)) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0 || min_p == 0.0f) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (rows <= ARGMAX_MAX_BSZ && vocab_size >= 4096) {
        SampleWorkScratch* ws = get_sample_work_scratch(cu_stream);
        if (ws != nullptr) {
            dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)rows, 1u);
            min_p_max_stage1_kernel<<<grid1, 256, 0, cu_stream>>>(logits, vocab_size, ws);
            min_p_max_stage2_kernel<<<(unsigned)rows, ARGMAX_GRID_X, 0, cu_stream>>>(ws);
            min_p_apply_kernel<<<grid1, 256, 0, cu_stream>>>(
                logits, vocab_size, logf(min_p) / inv_temp, ws);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
    }

    min_p_filter_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
        logits, vocab_size, min_p, inv_temp);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_apply_logit_bias_f32(
    float* logits, const int32_t* d_ids, const float* d_deltas,
    int32_t n, int32_t vocab_size, es_stream_t stream)
{
    if (!logits || vocab_size <= 0 || n < 0) return ES_ERR_INVALID_ARG;
    if (n == 0) return ES_OK;
    if (!d_ids || !d_deltas) return ES_ERR_INVALID_ARG;

    dim3 block(256, 1, 1);
    dim3 grid((unsigned)((n + 255) / 256), 1, 1);
    apply_logit_bias_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        logits, d_ids, d_deltas, n, vocab_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
