#include "es_kernels/common.h"
#include "es_pdl.cuh"
#include "es_pdl_restrict.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <vector>

namespace {

constexpr int SV_CTAS = 128;
constexpr int SV_THREADS = 256;
constexpr int SV_WARPS = SV_THREADS / 32;
constexpr int SV_HIST_BINS = 256;
constexpr float SV_HIST_SPAN = 16.0f;
constexpr int SV_SPARSE_CAP = 384;
constexpr float SV_SPARSE_LOG_THRESH = -14.0f;

// 64-bit SplitMix64 keyed strictly by (seed, seq_id, token_pos, vocab_id).
// Position-keyed invariance: identical Gumbel noise across speculative widths K=1,4,8.
__host__ __device__ __forceinline__ uint64_t es_splitmix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ __forceinline__ double es_pos_keyed_u01_f64(
    uint64_t seed, uint64_t seq_id, uint64_t token_pos, uint64_t vocab_id)
{
    uint64_t h = es_splitmix64(seed ^ 0x243f6a8885a308d3ULL);
    h = es_splitmix64(h ^ (seq_id * 0x9e3779b97f4a7c15ULL));
    h = es_splitmix64(h ^ (token_pos * 0xbf58476d1ce4e5b9ULL));
    h = es_splitmix64(h ^ (vocab_id * 0x94d049bb133111ebULL));
    // 53-bit uniform in (0, 1) strictly avoiding 0 and 1 for safe -log(-log(u)).
    const uint64_t mant = (h >> 11) | 1ULL;
    const double u = (double)mant * (1.0 / 9007199254740992.0); // 2^-53
    return (u >= 1.0) ? (1.0 - 1.1102230246251565e-16) : u;
}

__host__ __device__ __forceinline__ double es_pos_keyed_gumbel_f64(
    uint64_t seed, uint64_t seq_id, uint64_t token_pos, uint64_t vocab_id)
{
    const double u = es_pos_keyed_u01_f64(seed, seq_id, token_pos, vocab_id);
    return -log(-log(u));
}

__device__ __forceinline__ bool sv_mask_allowed(const uint32_t* mask_row, int32_t vid) {
    if (!mask_row) return true;
    return ((mask_row[vid >> 5] >> (vid & 31)) & 1u) != 0u;
}

__device__ __forceinline__ bool sv_better_f64(double va, int32_t ia, double vb, int32_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

// Stage 1: 128 CTAs per batch row compute partial max logit.
__global__ __launch_bounds__(SV_THREADS) void sv_stage1_max_kernel(
    const float* ES_PDL_RESTRICT logits,
    const uint32_t* ES_PDL_RESTRICT grammar_mask,
    float* ES_PDL_RESTRICT partial_max,
    int V)
{
    const int b = (int)blockIdx.y;
    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mask_words = (V + 31) >> 5;
    const float* row = logits + (int64_t)b * V;
    const uint32_t* mask_row = grammar_mask ? (grammar_mask + (int64_t)b * mask_words) : nullptr;

    const int chunk = (V + SV_CTAS - 1) / SV_CTAS;
    const int start = cta * chunk;
    const int end = (start + chunk < V) ? (start + chunk) : V;

    es_internal::es_pdl_wait();

    float mx = -FLT_MAX;
    for (int v = start + tid; v < end; v += SV_THREADS) {
        if (!sv_mask_allowed(mask_row, v)) continue;
        float val = row[v];
        if (isfinite(val) && val > mx) mx = val;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    __shared__ float sh_w[SV_WARPS];
    if (lane == 0) sh_w[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < SV_WARPS) ? sh_w[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0) {
            partial_max[b * SV_CTAS + cta] = v;
        }
    }
    es_internal::es_pdl_trigger_block();
}

// Stage 2: 128 CTAs per batch row build 256-bin histogram of scaled logits & exp sums,
// plus warp-ballot sparse-tail candidate compaction (__any_sync + __ballot_sync + single-lane atomicAdd).
__global__ __launch_bounds__(SV_THREADS) void sv_stage2_hist_kernel(
    const float* ES_PDL_RESTRICT logits,
    const uint32_t* ES_PDL_RESTRICT grammar_mask,
    const float* ES_PDL_RESTRICT partial_max,
    float* ES_PDL_RESTRICT global_max_out,
    uint32_t* ES_PDL_RESTRICT hist_counts,
    float* ES_PDL_RESTRICT hist_exps,
    uint32_t* ES_PDL_RESTRICT cand_cnt,
    float* ES_PDL_RESTRICT cand_z_sum,
    int32_t* ES_PDL_RESTRICT cand_ids,
    float* ES_PDL_RESTRICT cand_vals,
    int V,
    float inv_temp)
{
    es_internal::es_pdl_wait();
    const int b = (int)blockIdx.y;
    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int mask_words = (V + 31) >> 5;
    const float* row = logits + (int64_t)b * V;
    const uint32_t* mask_row = grammar_mask ? (grammar_mask + (int64_t)b * mask_words) : nullptr;

    // Reduce 128 partial maxes in every CTA (tiny, avoids an extra launch).
    __shared__ float sh_max;
    __shared__ float sh_w[SV_WARPS];
    float local_m = (tid < SV_CTAS) ? partial_max[b * SV_CTAS + tid] : -FLT_MAX;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_m = fmaxf(local_m, __shfl_xor_sync(0xFFFFFFFFu, local_m, off));
    }
    if (lane == 0) sh_w[warp] = local_m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < SV_WARPS) ? sh_w[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0) {
            sh_max = v;
            if (cta == 0) global_max_out[b] = v;
        }
    }
    __syncthreads();

    __shared__ uint32_t sh_cnt[SV_HIST_BINS];
    __shared__ float sh_exp[SV_HIST_BINS];
    atomicExch(&sh_cnt[tid], 0u);
    atomicExch(&sh_exp[tid], 0.0f);
    __syncthreads();

    const float gmax = sh_max;
    const int chunk = (V + SV_CTAS - 1) / SV_CTAS;
    const int start = cta * chunk;
    const int end = (start + chunk < V) ? (start + chunk) : V;
    const int chunk_len = (end > start) ? (end - start) : 0;
    const int chunk_pad = ((chunk_len + SV_THREADS - 1) / SV_THREADS) * SV_THREADS;
    uint32_t* cnt_ptr = cand_cnt + b;
    int32_t* row_cids = cand_ids + (int64_t)b * SV_SPARSE_CAP;
    float* row_cvals = cand_vals + (int64_t)b * SV_SPARSE_CAP;
    float local_cand_z = 0.0f;

    for (int off = 0; off < chunk_pad; off += SV_THREADS) {
        const int v = start + off + tid;
        bool keep = false;
        float val = 0.0f;
        if (v < end && sv_mask_allowed(mask_row, v)) {
            val = row[v];
            if (isfinite(val)) {
                float diff = (gmax - val) * inv_temp;
                if (!isfinite(diff) || diff < 0.0f) diff = 0.0f;
                const float ev = __expf(-diff);
                int bin = (int)(diff * ((float)(SV_HIST_BINS - 1) / SV_HIST_SPAN));
                if (bin < 0) bin = 0;
                if (bin >= SV_HIST_BINS) bin = SV_HIST_BINS - 1;
                atomicAdd(&sh_cnt[bin], 1u);
                atomicAdd(&sh_exp[bin], ev);
                if (-diff > SV_SPARSE_LOG_THRESH) {
                    keep = true;
                    local_cand_z += ev;
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, keep)) {
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
            const int n_warp = __popc(mask);
            uint32_t dst_base = 0u;
            if (lane == 0) {
                dst_base = atomicAdd(cnt_ptr, (uint32_t)n_warp);
            }
            dst_base = __shfl_sync(0xFFFFFFFFu, dst_base, 0);
            if (keep) {
                const uint32_t dst = dst_base + (uint32_t)__popc(mask & ((1u << lane) - 1u));
                if (dst < (uint32_t)SV_SPARSE_CAP) {
                    row_cids[dst] = v;
                    row_cvals[dst] = val;
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_cand_z += __shfl_xor_sync(0xFFFFFFFFu, local_cand_z, off);
    }
    if (lane == 0) sh_w[warp] = local_cand_z;
    __syncthreads();
    if (warp == 0) {
        float cz = (lane < SV_WARPS) ? sh_w[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            cz += __shfl_xor_sync(0xFFFFFFFFu, cz, off);
        }
        if (lane == 0 && cz > 0.0f) {
            atomicAdd(&cand_z_sum[b], cz);
        }
    }

    atomicAdd(&hist_counts[b * SV_HIST_BINS + tid], sh_cnt[tid]);
    atomicAdd(&hist_exps[b * SV_HIST_BINS + tid], sh_exp[tid]);
    es_internal::es_pdl_trigger_block();
}

// Stage 3: 1 CTA per batch row resolves 256-bin top_k / top_p cutoff threshold
// via 8-step parallel inclusive prefix sum (Eberly, GPGPU Programming, Ch. 7 §7.4)
// and verifies the exact sparse-tail mass certificate (Z_cand >= req_mass * Z_full && cnt <= cap).
__global__ __launch_bounds__(SV_HIST_BINS) void sv_stage3_cutoff_kernel(
    const float* ES_PDL_RESTRICT global_max,
    const uint32_t* ES_PDL_RESTRICT hist_counts,
    const float* ES_PDL_RESTRICT hist_exps,
    const uint32_t* ES_PDL_RESTRICT cand_cnt,
    const float* ES_PDL_RESTRICT cand_z_sum,
    float* ES_PDL_RESTRICT cutoff_out,
    int32_t* ES_PDL_RESTRICT sparse_ok_out,
    int top_k,
    float top_p,
    float inv_temp)
{
    es_internal::es_pdl_wait();
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;

    if (top_k <= 0 && (top_p <= 0.0f || top_p >= 1.0f)) {
        if (tid == 0) {
            cutoff_out[b] = -FLT_MAX;
            sparse_ok_out[b] = 0;
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    __shared__ uint32_t sh_cnt[SV_HIST_BINS];
    __shared__ double sh_exp[SV_HIST_BINS];
    sh_cnt[tid] = hist_counts[b * SV_HIST_BINS + tid];
    sh_exp[tid] = (double)hist_exps[b * SV_HIST_BINS + tid];
    __syncthreads();

    // 8-step (log2 256) parallel inclusive prefix sum in shared memory.
    #pragma unroll
    for (int offset = 1; offset < SV_HIST_BINS; offset <<= 1) {
        uint32_t add_c = (tid >= offset) ? sh_cnt[tid - offset] : 0u;
        double add_e = (tid >= offset) ? sh_exp[tid - offset] : 0.0;
        __syncthreads();
        sh_cnt[tid] += add_c;
        sh_exp[tid] += add_e;
        __syncthreads();
    }

    const double total_exp = sh_exp[SV_HIST_BINS - 1];
    if (total_exp <= 0.0) {
        if (tid == 0) {
            cutoff_out[b] = -FLT_MAX;
            sparse_ok_out[b] = 0;
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    const double p_thresh = (double)top_p * total_exp;
    const bool k_hit = (top_k > 0 && (int)sh_cnt[tid] >= top_k);
    const bool p_hit = (top_p > 0.0f && top_p < 1.0f && sh_exp[tid] >= p_thresh);
    int my_bin = (k_hit || p_hit) ? tid : (SV_HIST_BINS - 1);

    // Parallel min-reduction across all 256 threads to find the minimum passing bin index.
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_bin = min(my_bin, __shfl_xor_sync(0xFFFFFFFFu, my_bin, off));
    }
    __shared__ int sh_min[SV_WARPS];
    if (lane == 0) sh_min[warp] = my_bin;
    __syncthreads();

    if (warp == 0) {
        int v = (lane < SV_WARPS) ? sh_min[lane] : (SV_HIST_BINS - 1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0) {
            const float gmax = global_max[b];
            // Convert bin right-edge back to raw logit cutoff.
            const float max_diff = ((float)(v + 1) / (float)(SV_HIST_BINS - 1)) * SV_HIST_SPAN;
            cutoff_out[b] = (v == SV_HIST_BINS - 1) ? -FLT_MAX : (gmax - (max_diff / inv_temp));

            const uint32_t cnt = cand_cnt[b];
            const bool cnt_ok = (cnt > 0u && cnt <= (uint32_t)SV_SPARSE_CAP);
            const bool has_topp = (top_p > 0.0f && top_p < 0.9999f);
            const double req_mass = has_topp ? (double)top_p : 0.999999;
            const double z_cand = (double)cand_z_sum[b];
            const bool topp_ok = (z_cand >= req_mass * total_exp);
            const bool topk_ok = (top_k <= 0) || (cnt >= (uint32_t)top_k) || (has_topp && topp_ok);
            sparse_ok_out[b] = (cnt_ok && topk_ok && topp_ok && (max_diff < -SV_SPARSE_LOG_THRESH)) ? 1 : 0;
        }
    }
    es_internal::es_pdl_trigger_block();
}

// Stage 4: 128 CTAs per batch row perform 64-bit position-keyed Gumbel-max over passing tokens.
// Uses sparse-tail compacted candidates when the exact mass certificate holds; exact full-V fallback otherwise.
__global__ __launch_bounds__(SV_THREADS) void sv_stage4_gumbel_chunk_kernel(
    const float* ES_PDL_RESTRICT logits,
    const uint32_t* ES_PDL_RESTRICT grammar_mask,
    const float* ES_PDL_RESTRICT cutoff_in,
    const int32_t* ES_PDL_RESTRICT sparse_ok_in,
    const uint32_t* ES_PDL_RESTRICT cand_cnt,
    const int32_t* ES_PDL_RESTRICT cand_ids,
    const float* ES_PDL_RESTRICT cand_vals,
    double* ES_PDL_RESTRICT chunk_best_score,
    int32_t* ES_PDL_RESTRICT chunk_best_id,
    int V,
    float inv_temp,
    uint64_t seed,
    const uint64_t* ES_PDL_RESTRICT seq_ids,
    const uint64_t* ES_PDL_RESTRICT token_positions,
    int greedy_mode)
{
    es_internal::es_pdl_wait();
    const int b = (int)blockIdx.y;
    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mask_words = (V + 31) >> 5;
    const float* row = logits + (int64_t)b * V;
    const uint32_t* mask_row = grammar_mask ? (grammar_mask + (int64_t)b * mask_words) : nullptr;
    const float cutoff = cutoff_in[b];
    const uint64_t seq_id = seq_ids ? seq_ids[b] : (uint64_t)b;
    const uint64_t tpos = token_positions ? token_positions[b] : 0ULL;

    double best_s = -DBL_MAX;
    int32_t best_id = INT_MAX;
    if (sparse_ok_in[b] != 0) {
        if (cta == 0) {
            const uint32_t cnt = cand_cnt[b];
            const int32_t* row_cids = cand_ids + (int64_t)b * SV_SPARSE_CAP;
            const float* row_cvals = cand_vals + (int64_t)b * SV_SPARSE_CAP;
            for (uint32_t i = (uint32_t)tid; i < cnt; i += SV_THREADS) {
                const int32_t v = row_cids[i];
                const float val = row_cvals[i];
                if (!isfinite(val) || val < cutoff) continue;
                double score = greedy_mode
                    ? (double)val
                    : ((double)val * (double)inv_temp + es_pos_keyed_gumbel_f64(seed, seq_id, tpos, (uint64_t)v));
                if (sv_better_f64(score, v, best_s, best_id)) {
                    best_s = score;
                    best_id = v;
                }
            }
        }
    } else {
        const int chunk = (V + SV_CTAS - 1) / SV_CTAS;
        const int start = cta * chunk;
        const int end = (start + chunk < V) ? (start + chunk) : V;

        for (int v = start + tid; v < end; v += SV_THREADS) {
            if (!sv_mask_allowed(mask_row, v)) continue;
            float val = row[v];
            if (!isfinite(val) || val < cutoff) continue;
            double score = greedy_mode
                ? (double)val
                : ((double)val * (double)inv_temp + es_pos_keyed_gumbel_f64(seed, seq_id, tpos, (uint64_t)v));
            if (sv_better_f64(score, v, best_s, best_id)) {
                best_s = score;
                best_id = v;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
        int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        if (sv_better_f64(os, oid, best_s, best_id)) {
            best_s = os;
            best_id = oid;
        }
    }
    __shared__ double sh_s[SV_WARPS];
    __shared__ int32_t sh_id[SV_WARPS];
    if (lane == 0) {
        sh_s[warp] = best_s;
        sh_id[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        double ws = (lane < SV_WARPS) ? sh_s[lane] : -DBL_MAX;
        int32_t wid = (lane < SV_WARPS) ? sh_id[lane] : INT_MAX;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            double os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
            int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, wid, off);
            if (sv_better_f64(os, oid, ws, wid)) {
                ws = os;
                wid = oid;
            }
        }
        if (lane == 0) {
            chunk_best_score[b * SV_CTAS + cta] = ws;
            chunk_best_id[b * SV_CTAS + cta] = wid;
        }
    }
    es_internal::es_pdl_trigger_block();
}

// Stage 5: Final 1-CTA reduction across 128 chunks.
__global__ __launch_bounds__(128) void sv_stage5_final_kernel(
    const double* ES_PDL_RESTRICT chunk_best_score,
    const int32_t* ES_PDL_RESTRICT chunk_best_id,
    int32_t* ES_PDL_RESTRICT out_token_ids,
    double* ES_PDL_RESTRICT out_scores)
{
    es_internal::es_pdl_wait();
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    double s = chunk_best_score[b * SV_CTAS + tid];
    int32_t id = chunk_best_id[b * SV_CTAS + tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
        int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, off);
        if (sv_better_f64(os, oid, s, id)) {
            s = os;
            id = oid;
        }
    }
    __shared__ double sh_s[4];
    __shared__ int32_t sh_id[4];
    if (lane == 0) {
        sh_s[warp] = s;
        sh_id[warp] = id;
    }
    __syncthreads();
    if (warp == 0) {
        double ws = (lane < 4) ? sh_s[lane] : -DBL_MAX;
        int32_t wid = (lane < 4) ? sh_id[lane] : INT_MAX;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            double os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
            int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, wid, off);
            if (sv_better_f64(os, oid, ws, wid)) {
                ws = os;
                wid = oid;
            }
        }
        if (lane == 0) {
            out_token_ids[b] = (wid == INT_MAX) ? -1 : wid;
            if (out_scores) out_scores[b] = ws;
        }
    }
}

// Sparse sub-vocab residual sampler: norm(max(0, p_sub - q_sub)) mapped via sub_to_full[M].
__global__ __launch_bounds__(256) void sparse_subvocab_residual_kernel(
    const float* __restrict__ p_sub,
    const float* __restrict__ q_sub,
    const int32_t* __restrict__ sub_to_full,
    int32_t* __restrict__ out_full_ids,
    float* __restrict__ out_residual_mass,
    int M,
    uint64_t seed,
    const uint64_t* __restrict__ seq_ids,
    const uint64_t* __restrict__ token_positions)
{
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* pr = p_sub + (int64_t)b * M;
    const float* qr = q_sub + (int64_t)b * M;

    // Thread 0 executes exact FP64 cumulative residual scan (M <= 4096 -> < 10 us, bit-exact).
    if (tid != 0) return;
    double mass = 0.0;
    for (int i = 0; i < M; ++i) {
        double d = (double)pr[i] - (double)qr[i];
        if (d > 0.0) mass += d;
    }
    if (out_residual_mass) out_residual_mass[b] = (float)mass;
    const uint64_t seq_id = seq_ids ? seq_ids[b] : (uint64_t)b;
    const uint64_t tpos = token_positions ? token_positions[b] : 0ULL;
    const double u = es_pos_keyed_u01_f64(seed ^ 0x517cc1b727220a95ULL, seq_id, tpos, 0ULL);

    if (mass <= 0.0) {
        // Fallback to argmax of p_sub if p == q everywhere.
        int best_i = 0;
        float best_p = pr[0];
        for (int i = 1; i < M; ++i) {
            if (pr[i] > best_p) {
                best_p = pr[i];
                best_i = i;
            }
        }
        out_full_ids[b] = sub_to_full[best_i];
        return;
    }
    const double target = u * mass;
    double acc = 0.0;
    int chosen = M - 1;
    for (int i = 0; i < M; ++i) {
        double d = (double)pr[i] - (double)qr[i];
        if (d > 0.0) {
            acc += d;
            chosen = i;
            if (acc >= target) break;
        }
    }
    out_full_ids[b] = sub_to_full[chosen];
}

} // namespace

extern "C" {

// Scratch layout requirement per batch row (bytes):
//   partial_max: 128 * 4 = 512 B
//   global_max:  4 B (aligned 16)
//   cutoff:      4 B (aligned 16)
//   hist_counts: 256 * 4 = 1024 B
//   hist_exps:   256 * 4 = 1024 B
//   chunk_score: 128 * 8 = 1024 B
//   chunk_id:    128 * 4 = 512 B
// Total per batch row <= 4608 bytes (we require >= B * 8192 bytes).
es_status_t es_split_vocab_gumbel_sample_f32(
    const float* logits,
    const uint32_t* grammar_mask,
    int32_t* out_token_ids,
    double* out_scores,
    void* scratch_buf,
    size_t scratch_bytes,
    int B,
    int V,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed,
    const uint64_t* seq_ids,
    const uint64_t* token_positions,
    es_stream_t stream)
{
    if (!logits || !out_token_ids || !scratch_buf || B <= 0 || B > 65535 || V <= 0 ||
        !isfinite(temperature) ||
        scratch_bytes < (size_t)B * 8192u) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    uint8_t* base = reinterpret_cast<uint8_t*>(scratch_buf);
    float* partial_max = reinterpret_cast<float*>(base);
    float* global_max = reinterpret_cast<float*>(base + (size_t)B * SV_CTAS * sizeof(float));
    float* cutoff = reinterpret_cast<float*>(base + (size_t)B * (SV_CTAS + 4) * sizeof(float));
    uint32_t* hist_counts = reinterpret_cast<uint32_t*>(base + (size_t)B * (SV_CTAS + 8) * sizeof(float));
    float* hist_exps = reinterpret_cast<float*>(base + (size_t)B * (SV_CTAS + 8 + SV_HIST_BINS) * sizeof(float));
    size_t off_dbl = ((size_t)B * (SV_CTAS + 8 + 2 * SV_HIST_BINS) * sizeof(float) + 7u) & ~7u;
    double* chunk_score = reinterpret_cast<double*>(base + off_dbl);
    int32_t* chunk_id = reinterpret_cast<int32_t*>(base + off_dbl + (size_t)B * SV_CTAS * sizeof(double));
    size_t off_sparse = (off_dbl + (size_t)B * SV_CTAS * (sizeof(double) + sizeof(int32_t)) + 15u) & ~15u;
    uint32_t* cand_cnt = reinterpret_cast<uint32_t*>(base + off_sparse);
    float* cand_z_sum = reinterpret_cast<float*>(base + off_sparse + (size_t)B * sizeof(uint32_t));
    int32_t* sparse_ok = reinterpret_cast<int32_t*>(base + off_sparse + (size_t)B * (sizeof(uint32_t) + sizeof(float)));
    size_t off_cands = (off_sparse + (size_t)B * 3u * sizeof(uint32_t) + 15u) & ~15u;
    int32_t* cand_ids = reinterpret_cast<int32_t*>(base + off_cands);
    float* cand_vals = reinterpret_cast<float*>(base + off_cands + (size_t)B * SV_SPARSE_CAP * sizeof(int32_t));

    cudaError_t err = cudaMemsetAsync(hist_counts, 0, (size_t)B * SV_HIST_BINS * sizeof(uint32_t), cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = cudaMemsetAsync(hist_exps, 0, (size_t)B * SV_HIST_BINS * sizeof(float), cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = cudaMemsetAsync(cand_cnt, 0, (size_t)B * 3u * sizeof(uint32_t), cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    const int greedy = (temperature <= 0.0f) ? 1 : 0;
    const float inv_temp = greedy ? 1.0f : (1.0f / temperature);

    dim3 grid_split(SV_CTAS, (unsigned int)B, 1u);
    dim3 block_256(SV_THREADS, 1u, 1u);
    dim3 grid_one(1u, (unsigned int)B, 1u);

    err = es_internal::launch_kernel_pdl(
        sv_stage1_max_kernel, grid_split, block_256, 0, cu_stream,
        logits, grammar_mask, partial_max, V);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    err = es_internal::launch_kernel_pdl(
        sv_stage2_hist_kernel, grid_split, block_256, 0, cu_stream,
        logits, grammar_mask, partial_max, global_max, hist_counts, hist_exps,
        cand_cnt, cand_z_sum, cand_ids, cand_vals, V, inv_temp);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    err = es_internal::launch_kernel_pdl(
        sv_stage3_cutoff_kernel, grid_one, dim3(SV_HIST_BINS, 1u, 1u), 0, cu_stream,
        global_max, hist_counts, hist_exps, cand_cnt, cand_z_sum, cutoff, sparse_ok,
        greedy ? 0 : top_k, greedy ? 1.0f : top_p, inv_temp);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    err = es_internal::launch_kernel_pdl(
        sv_stage4_gumbel_chunk_kernel, grid_split, block_256, 0, cu_stream,
        logits, grammar_mask, cutoff, sparse_ok, cand_cnt, cand_ids, cand_vals,
        chunk_score, chunk_id, V, inv_temp, seed, seq_ids, token_positions, greedy);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    err = es_internal::launch_kernel_pdl(
        sv_stage5_final_kernel, grid_one, dim3(128u, 1u, 1u), 0, cu_stream,
        chunk_score, chunk_id, out_token_ids, out_scores);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_sparse_subvocab_residual_sample_f32(
    const float* p_sub,
    const float* q_sub,
    const int32_t* sub_to_full,
    int32_t* out_full_ids,
    float* out_residual_mass,
    int B,
    int M,
    uint64_t seed,
    const uint64_t* seq_ids,
    const uint64_t* token_positions,
    es_stream_t stream)
{
    if (!p_sub || !q_sub || !sub_to_full || !out_full_ids || B <= 0 || M <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    sparse_subvocab_residual_kernel<<<(unsigned int)B, 256u, 0, (cudaStream_t)stream>>>(
        p_sub, q_sub, sub_to_full, out_full_ids, out_residual_mass, M, seed, seq_ids, token_positions);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

// 16-lane unrolled SIMD-friendly CPU argmax with deterministic lowest-ID tie-break.
es_status_t es_cpu_simd16_argmax_f32(
    const float* logits,
    int V,
    int32_t* out_id,
    float* out_val)
{
    if (!logits || V <= 0 || !out_id) return ES_ERR_INVALID_ARG;
    float lane_v[16];
    int32_t lane_id[16];
    for (int l = 0; l < 16; ++l) {
        lane_v[l] = -FLT_MAX;
        lane_id[l] = INT_MAX;
    }
    int i = 0;
    for (; i + 16 <= V; i += 16) {
        for (int l = 0; l < 16; ++l) {
            float v = logits[i + l];
            if (!std::isnan(v) && (v > lane_v[l] || (v == lane_v[l] && (i + l) < lane_id[l]))) {
                lane_v[l] = v;
                lane_id[l] = i + l;
            }
        }
    }
    float best_v = -FLT_MAX;
    int32_t best_id = INT_MAX;
    for (int l = 0; l < 16; ++l) {
        if (lane_id[l] != INT_MAX &&
            (lane_v[l] > best_v || (lane_v[l] == best_v && lane_id[l] < best_id))) {
            best_v = lane_v[l];
            best_id = lane_id[l];
        }
    }
    for (; i < V; ++i) {
        float v = logits[i];
        if (!std::isnan(v) && (v > best_v || (v == best_v && i < best_id))) {
            best_v = v;
            best_id = i;
        }
    }
    *out_id = (best_id == INT_MAX) ? -1 : best_id;
    if (out_val) *out_val = best_v;
    return ES_OK;
}

// CPU bounded-heap exact nucleus (top-k + min-p + top-p) sampler in FP64.
es_status_t es_cpu_exact_nucleus_f32(
    const float* logits,
    int V,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    double u01,
    int32_t* out_id,
    double* out_prob)
{
    if (!logits || V <= 0 || !out_id) return ES_ERR_INVALID_ARG;
    if (temperature <= 0.0f) {
        float best_v = -FLT_MAX;
        es_status_t st = es_cpu_simd16_argmax_f32(logits, V, out_id, &best_v);
        if (out_prob) *out_prob = (*out_id >= 0) ? 1.0 : 0.0;
        return st;
    }

    struct Cand {
        float val;
        int32_t id;
    };
    auto better = [](const Cand& a, const Cand& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    };
    // Min-heap comparator (worst element on top so we can pop in O(log K)).
    auto min_heap_cmp = [&](const Cand& a, const Cand& b) {
        return better(a, b);
    };

    const int eff_k = (top_k > 0 && top_k < V) ? top_k : V;
    std::vector<Cand> cands;
    cands.reserve((size_t)eff_k);
    if (eff_k < V) {
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (!std::isfinite(v)) continue;
            Cand c{v, i};
            if ((int)cands.size() < eff_k) {
                cands.push_back(c);
                if ((int)cands.size() == eff_k) {
                    std::make_heap(cands.begin(), cands.end(), min_heap_cmp);
                }
            } else if (better(c, cands.front())) {
                std::pop_heap(cands.begin(), cands.end(), min_heap_cmp);
                cands.back() = c;
                std::push_heap(cands.begin(), cands.end(), min_heap_cmp);
            }
        }
    } else {
        for (int i = 0; i < V; ++i) {
            float v = logits[i];
            if (!std::isfinite(v)) continue;
            cands.push_back(Cand{v, i});
        }
    }
    if (cands.empty()) {
        *out_id = -1;
        if (out_prob) *out_prob = 0.0;
        return ES_OK;
    }
    std::sort(cands.begin(), cands.end(), better);

    const double inv_t = 1.0 / (double)temperature;
    const double max_l = (double)cands[0].val * inv_t;
    if (!std::isfinite(inv_t) || !std::isfinite(max_l)) {
        *out_id = cands[0].id;
        if (out_prob) *out_prob = 1.0;
        return ES_OK;
    }
    std::vector<double> probs(cands.size());
    double sum_e = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double d = (double)cands[i].val * inv_t - max_l;
        double e = std::isfinite(d) ? std::exp(d) : 0.0;
        probs[i] = e;
        sum_e += e;
    }
    if (!(sum_e > 0.0) || !std::isfinite(sum_e)) {
        *out_id = cands[0].id;
        if (out_prob) *out_prob = 1.0;
        return ES_OK;
    }
    for (double& p : probs) p /= sum_e;

    size_t keep = cands.size();
    if (min_p > 0.0f && min_p < 1.0f && keep > 1) {
        double thresh = (double)min_p * probs[0];
        size_t k_min = 1;
        while (k_min < keep && probs[k_min] >= thresh) ++k_min;
        keep = k_min;
    }
    if (top_p > 0.0f && top_p < 1.0f && keep > 1) {
        double cum = 0.0;
        size_t k_p = 0;
        for (size_t i = 0; i < keep; ++i) {
            cum += probs[i];
            k_p = i + 1;
            if (cum >= (double)top_p) break;
        }
        keep = (k_p < 1) ? 1 : k_p;
    }

    double norm = 0.0;
    for (size_t i = 0; i < keep; ++i) norm += probs[i];
    double u = (u01 < 0.0) ? 0.0 : ((u01 >= 1.0) ? 0.999999999999 : u01);
    double target = u * norm;
    double acc = 0.0;
    size_t chosen = keep - 1;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= target) {
            chosen = i;
            break;
        }
    }
    *out_id = cands[chosen].id;
    if (out_prob) *out_prob = probs[chosen] / norm;
    return ES_OK;
}

} // extern "C"
