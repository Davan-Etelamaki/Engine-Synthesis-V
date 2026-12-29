#include "es_kernels/moe.h"
#include "common/es_pdl.cuh"
#include <atomic>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float MOE_LOG2E = 1.4426950408889634f;
__device__ __forceinline__ float moe_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// ============================================================================
// Batch Singleton-Expert Sharing
// Reduces unique expert weight loads at high batch (>= min_rows_thresh) by
// redirecting singleton experts (count == 1) to an already-active popular
// expert (count >= 2) when the router logit delta is within max_logit_delta,
// preserving exact L1 weight sum per row.
// ============================================================================
__global__ void moe_singleton_share_f32_kernel(
    int32_t* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    const float* __restrict__ router_logits,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    float max_logit_delta,
    int32_t* __restrict__ out_swapped_count)
{
    extern __shared__ int32_t sh_counts[];
    const int tid = (int)threadIdx.x;

    for (int e = tid; e < num_experts; e += (int)blockDim.x) {
        atomicExch(&sh_counts[e], 0);
    }
    __syncthreads();

    const int total_slots = rows * top_k;
    for (int idx = tid; idx < total_slots; idx += (int)blockDim.x) {
        int32_t eid = expert_ids[idx];
        if (eid >= 0 && eid < num_experts) {
            atomicAdd(&sh_counts[eid], 1);
        }
    }
    __syncthreads();

    int local_swaps = 0;
    for (int r = tid; r < rows; r += (int)blockDim.x) {
        int32_t* r_ids = expert_ids + (int64_t)r * top_k;
        float* r_wts = expert_weights + (int64_t)r * top_k;
        const float* r_logits = router_logits + (int64_t)r * num_experts;

        float orig_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            orig_sum += r_wts[k];
        }

        bool row_changed = false;
        for (int k = 0; k < top_k; ++k) {
            int32_t eid = r_ids[k];
            if (eid < 0 || eid >= num_experts) continue;
            if (sh_counts[eid] != 1) continue;

            float orig_l = r_logits[eid];
            float best_l = -1e30f;
            int32_t best_alt = -1;

            for (int e = 0; e < num_experts; ++e) {
                if (sh_counts[e] < 2) continue;
                float cand_l = r_logits[e];
                if (orig_l - cand_l > max_logit_delta) continue;

                bool already_in_row = false;
                for (int j = 0; j < top_k; ++j) {
                    if (r_ids[j] == e) {
                        already_in_row = true;
                        break;
                    }
                }
                if (already_in_row) continue;

                if (cand_l > best_l || (cand_l == best_l && (best_alt < 0 || e < best_alt))) {
                    best_l = cand_l;
                    best_alt = e;
                }
            }

            if (best_alt >= 0) {
                r_ids[k] = best_alt;
                // Update weight proportionally by exp(best_l - orig_l)
                r_wts[k] = r_wts[k] * moe_ex2_approx((best_l - orig_l) * MOE_LOG2E);
                row_changed = true;
                ++local_swaps;
            }
        }

        if (row_changed && orig_sum > 0.0f) {
            float new_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) new_sum += r_wts[k];
            if (new_sum > 0.0f) {
                float scale = orig_sum / new_sum;
                for (int k = 0; k < top_k; ++k) r_wts[k] *= scale;
            }
        }
    }

    if (out_swapped_count && local_swaps > 0) {
        atomicAdd(out_swapped_count, local_swaps);
    }
}

// ============================================================================
// Warp-Cooperative Top-K + Softmax Helper (Zero Stack Spill)
// Must be called by all 32 lanes of a single warp (lane = threadIdx.x & 31).
// Mutates sh_logits[best_e] = -INFINITY for selected experts.
// ============================================================================
__device__ __forceinline__ void es_warp_topk_softmax_from_smem(
    float* sh_logits,
    int32_t* sh_top_ids,
    float* sh_top_vals,
    int32_t* dst_ids,
    float* dst_wts,
    int32_t num_experts,
    int32_t top_k,
    int lane)
{
    const int k_lim = top_k < 32 ? top_k : 32;
    for (int k = 0; k < k_lim; ++k) {
        float best_v = -INFINITY;
        int32_t best_e = -1;
        for (int e = lane; e < num_experts; e += 32) {
            float v = sh_logits[e];
            if (isnan(v)) v = -INFINITY;
            if (best_e < 0 || v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (oe >= 0 && (best_e < 0 || ov > best_v || (ov == best_v && oe < best_e))) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            sh_top_ids[k] = best_e;
            sh_top_vals[k] = best_v;
            if (best_e >= 0) {
                sh_logits[best_e] = -INFINITY;
            }
        }
        __syncwarp();
    }

    const float mx = sh_top_vals[0];
    float p = 0.0f;
    if (lane < k_lim && sh_top_ids[lane] >= 0) {
        p = moe_ex2_approx((sh_top_vals[lane] - mx) * MOE_LOG2E);
    }
    float sum = p;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    const float inv = (sum > 0.0f) ? __fdividef(1.0f, sum) : 0.0f;
    if (lane < k_lim) {
        dst_ids[lane] = sh_top_ids[lane];
        dst_wts[lane] = p * inv;
    }
}

// ============================================================================
// Cache-Conditioned MoE Routing, Soft-Route Post-Pass, & Expert-Keep
// One warp per row (4 warps / 128 threads per CTA), zero local stack arrays.
// ============================================================================
__global__ void moe_route_prior_soft_keep_f32_kernel(
    const float* __restrict__ router_logits,
    const uint8_t* __restrict__ resident_mask,
    const float* __restrict__ prior_bias,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    float resident_bonus,
    float soft_route_thresh,
    int32_t keep_top_m)
{
    constexpr int WARPS = 4;
    constexpr int MAX_K = 32;
    __shared__ int32_t sh_ids[WARPS][MAX_K];
    __shared__ float sh_vals[WARPS][MAX_K];
    __shared__ float sh_probs[WARPS][MAX_K];

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int r = (int)blockIdx.x * WARPS + warp;
    if (r >= rows) return;

    const float* logits = router_logits + (int64_t)r * num_experts;
    int32_t* dst_ids = out_expert_ids + (int64_t)r * top_k;
    float* dst_wts = out_weights + (int64_t)r * top_k;
    const int k_lim = top_k < MAX_K ? top_k : MAX_K;

    // 1. Warp-cooperative top-K over cache-conditioned logits
    for (int k = 0; k < k_lim; ++k) {
        float best_v = -INFINITY;
        int32_t best_e = -1;
        for (int e = lane; e < num_experts; e += 32) {
            bool used = false;
            for (int j = 0; j < k; ++j) {
                if (sh_ids[warp][j] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            float v = logits[e];
            if (resident_mask && resident_mask[e]) v += resident_bonus;
            if (prior_bias) v += prior_bias[e];
            if (isnan(v)) v = -INFINITY;
            if (best_e < 0 || v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (oe >= 0 && (best_e < 0 || ov > best_v || (ov == best_v && oe < best_e))) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            sh_ids[warp][k] = best_e;
            sh_vals[warp][k] = best_v;
        }
        __syncwarp();
    }

    // 2. Warp-cooperative softmax over selected top-k
    {
        const float max_v = sh_vals[warp][0];
        float p = (lane < k_lim && sh_ids[warp][lane] >= 0) ? moe_ex2_approx((sh_vals[warp][lane] - max_v) * MOE_LOG2E) : 0.0f;
        float sum_exp = p;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_exp += __shfl_xor_sync(0xFFFFFFFFu, sum_exp, off);
        }
        const float inv_sum = (sum_exp > 0.0f) ? __fdividef(1.0f, sum_exp) : 0.0f;
        if (lane < k_lim) {
            sh_probs[warp][lane] = p * inv_sum;
        }
        __syncwarp();
    }

    // 3. Soft-route post-pass + expert-keep:
    // Slots [0, keep_top_m) are unconditionally protected.
    // Slots [keep_top_m, k_lim) that are non-resident and have prob < soft_route_thresh
    // may be swapped to the highest-scoring resident expert not already selected.
    if (resident_mask && soft_route_thresh > 0.0f) {
        const int m_keep = keep_top_m < 0 ? 0 : (keep_top_m > k_lim ? k_lim : keep_top_m);
        bool swapped = false;
        for (int k = m_keep; k < k_lim; ++k) {
            const int32_t eid = sh_ids[warp][k];
            if (eid < 0 || resident_mask[eid]) continue;
            if (sh_probs[warp][k] >= soft_route_thresh) continue;

            float best_rv = -INFINITY;
            int32_t best_re = -1;
            for (int e = lane; e < num_experts; e += 32) {
                if (!resident_mask[e]) continue;
                bool used = false;
                for (int j = 0; j < k_lim; ++j) {
                    if (sh_ids[warp][j] == e) {
                        used = true;
                        break;
                    }
                }
                if (used) continue;
                float v = logits[e] + resident_bonus + (prior_bias ? prior_bias[e] : 0.0f);
                if (isnan(v)) v = -INFINITY;
                if (best_re < 0 || v > best_rv || (v == best_rv && e < best_re)) {
                    best_rv = v;
                    best_re = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_rv, off);
                int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_re, off);
                if (oe >= 0 && (best_re < 0 || ov > best_rv || (ov == best_rv && oe < best_re))) {
                    best_rv = ov;
                    best_re = oe;
                }
            }
            if (best_re >= 0) {
                if (lane == 0) {
                    sh_ids[warp][k] = best_re;
                    sh_vals[warp][k] = best_rv;
                }
                swapped = true;
                __syncwarp();
            }
        }
        if (swapped) {
            float mx = (lane < k_lim && sh_ids[warp][lane] >= 0) ? sh_vals[warp][lane] : -1e30f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            }
            float p = (lane < k_lim && sh_ids[warp][lane] >= 0) ? moe_ex2_approx((sh_vals[warp][lane] - mx) * MOE_LOG2E) : 0.0f;
            float se = p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
            }
            const float is = (se > 0.0f) ? __fdividef(1.0f, se) : 0.0f;
            if (lane < k_lim) {
                sh_probs[warp][lane] = p * is;
            }
            __syncwarp();
        }
    }

    if (lane < k_lim) {
        dst_ids[lane] = sh_ids[warp][lane];
        dst_wts[lane] = sh_probs[warp][lane];
    }
}

// ============================================================================
// 1-Layer-Ahead Speculative Expert Lookahead Router
// Computes batch-aggregated next-layer router scores and selects top prefetch_k
// experts to prefetch into L2 / VRAM cache.
// ============================================================================
__global__ void moe_more_lookahead_stage1_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ next_router_w_f16,
    float* __restrict__ expert_scores,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts)
{
    const int e = (int)blockIdx.x * (int)blockDim.y + (int)threadIdx.y;
    const int lane = (int)threadIdx.x;
    if (e >= num_experts) return;

    const half* w_row = next_router_w_f16 + (int64_t)e * hidden_dim;
    float max_score = -1e30f;
    for (int r = 0; r < rows; ++r) {
        const half* x_row = hidden_f16 + (int64_t)r * hidden_dim;
        float acc = 0.0f;
        for (int k = lane; k < hidden_dim; k += 32) {
            acc += __half2float(x_row[k]) * __half2float(w_row[k]);
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
        }
        if (acc > max_score) max_score = acc;
    }
    if (lane == 0) {
        expert_scores[e] = max_score;
    }
}

__global__ __launch_bounds__(128)
void moe_more_lookahead_topk_kernel(
    const float* __restrict__ expert_scores,
    int32_t* __restrict__ out_prefetch_ids,
    float* __restrict__ out_prefetch_scores,
    int32_t num_experts,
    int32_t prefetch_k)
{
    if (blockIdx.x != 0) return;
    constexpr int kWarps = 4;
    __shared__ float sh_wval[kWarps];
    __shared__ int32_t sh_wid[kWarps];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int k = 0; k < prefetch_k; ++k) {
        float best_v = -1e30f;
        int32_t best_e = -1;
        for (int e = tid; e < num_experts; e += 128) {
            bool used = false;
            for (int j = 0; j < k; ++j) {
                if (out_prefetch_ids[j] == e) { used = true; break; }
            }
            if (used) continue;
            float v = expert_scores[e];
            if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe >= 0 && (best_e < 0 || oe < best_e))) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            sh_wval[warp] = best_v;
            sh_wid[warp] = best_e;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sh_wval[lane] : -1e30f;
            int32_t e = (lane < kWarps) ? sh_wid[lane] : -1;
            #pragma unroll
            for (int off = kWarps / 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, e, off);
                if (ov > v || (ov == v && oe >= 0 && (e < 0 || oe < e))) {
                    v = ov;
                    e = oe;
                }
            }
            if (lane == 0) {
                out_prefetch_ids[k] = e;
                if (out_prefetch_scores) out_prefetch_scores[k] = v;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Fused MoE Router + Shared-Expert Gate/Up SwiGLU
// Grid.y = rows. BlockIdx.x == 0 computes router top-k + softmax for row;
// BlockIdx.x >= 1 computes shared-expert gate/up SwiGLU columns for row.
// ============================================================================
__global__ void moe_fused_router_shared_gu_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ router_w_f16,
    const half* __restrict__ shared_gate_w_f16,
    const half* __restrict__ shared_up_w_f16,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    half* __restrict__ out_shared_swiglu_f16,
    int32_t hidden_dim,
    int32_t shared_inter_dim,
    int32_t num_experts,
    int32_t top_k)
{
    const int row = (int)blockIdx.y;
    const half* x = hidden_f16 + (int64_t)row * hidden_dim;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    constexpr int WARPS = 4;

    if (blockIdx.x == 0) {
        // Router block: compute all expert logits, then warp 0 selects top-k + softmax
        extern __shared__ float sh_logits[];
        for (int e = warp; e < num_experts; e += WARPS) {
            const half* rw = router_w_f16 + (int64_t)e * hidden_dim;
            float acc = 0.0f;
            for (int k = lane; k < hidden_dim; k += 32) {
                acc += __half2float(x[k]) * __half2float(rw[k]);
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
            }
            if (lane == 0) sh_logits[e] = acc;
        }
        __syncthreads();

        if (warp == 0) {
            __shared__ int32_t sh_top_ids[32];
            __shared__ float sh_top_vals[32];
            es_warp_topk_softmax_from_smem(
                sh_logits, sh_top_ids, sh_top_vals,
                out_expert_ids + (int64_t)row * top_k,
                out_expert_weights + (int64_t)row * top_k,
                num_experts, top_k, lane);
        }
        return;
    }

    // Shared-expert Gate/Up SwiGLU blocks (blockIdx.x >= 1)
    const int col = ((int)blockIdx.x - 1) * WARPS + warp;
    if (col >= shared_inter_dim) return;

    const half* wg = shared_gate_w_f16 + (int64_t)col * hidden_dim;
    const half* wu = shared_up_w_f16 + (int64_t)col * hidden_dim;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int k = lane; k < hidden_dim; k += 32) {
        float xv = __half2float(x[k]);
        acc_g += xv * __half2float(wg[k]);
        acc_u += xv * __half2float(wu[k]);
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, m);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, m);
    }
    if (lane == 0) {
        float silu = __fdividef(acc_g, 1.0f + moe_ex2_approx((-acc_g) * MOE_LOG2E));
        out_shared_swiglu_f16[(int64_t)row * shared_inter_dim + col] = __float2half_rn(silu * acc_u);
    }
}

// ============================================================================
// Weight-Major SwapAB MoE GEMV (M = 1..8), Coalesced uint4 Loads
// Reads each weight row W[n, 0..K-1] ONCE via 128-bit uint4 vector loads and
// accumulates outputs for all M tokens simultaneously in registers.
// ============================================================================
template <int MAX_M>
__global__ __launch_bounds__(128)
void moe_monomoe_swapab_f16_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ w_f16,
    half* __restrict__ y_f16,
    int32_t M,
    int32_t N,
    int32_t K)
{
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 4 + warp;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const half* w_row = w_f16 + (int64_t)n * K;
    const bool aligned_u4 = ((K & 7) == 0) &&
                            ((((uintptr_t)x_f16) & 15u) == 0u) &&
                            ((((uintptr_t)w_f16) & 15u) == 0u);
    if (aligned_u4) {
        const int k_vec = K >> 3;  // 8 halfs = 16 bytes = uint4
        for (int kv = lane; kv < k_vec; kv += 32) {
            const uint4 wv = reinterpret_cast<const uint4*>(w_row)[kv];
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            const float2 w0 = __half22float2(wh[0]);
            const float2 w1 = __half22float2(wh[1]);
            const float2 w2 = __half22float2(wh[2]);
            const float2 w3 = __half22float2(wh[3]);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4 xv = reinterpret_cast<const uint4*>(x_f16 + (int64_t)m * K)[kv];
                    const half2* xh = reinterpret_cast<const half2*>(&xv);
                    const float2 x0 = __half22float2(xh[0]);
                    const float2 x1 = __half22float2(xh[1]);
                    const float2 x2 = __half22float2(xh[2]);
                    const float2 x3 = __half22float2(xh[3]);
                    acc[m] = fmaf(x0.x, w0.x, acc[m]);
                    acc[m] = fmaf(x0.y, w0.y, acc[m]);
                    acc[m] = fmaf(x1.x, w1.x, acc[m]);
                    acc[m] = fmaf(x1.y, w1.y, acc[m]);
                    acc[m] = fmaf(x2.x, w2.x, acc[m]);
                    acc[m] = fmaf(x2.y, w2.y, acc[m]);
                    acc[m] = fmaf(x3.x, w3.x, acc[m]);
                    acc[m] = fmaf(x3.y, w3.y, acc[m]);
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float wv = __half2float(w_row[k]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    acc[m] = fmaf(__half2float(x_f16[(int64_t)m * K + k]), wv, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                y_f16[(int64_t)m * N + n] = __float2half_rn(v);
            }
        }
    }
}

// ============================================================================
// Expert L2 Cache Prefetch Warmup Kernel
// Issues non-blocking L2 cache prefetches on 128-byte cache-line strides.
// ============================================================================
__global__ void moe_prefetch_l2_kernel(
    const void* const* __restrict__ expert_ptrs,
    const int32_t* __restrict__ expert_ids,
    int32_t num_ids,
    size_t bytes_per_expert)
{
    const int idx = (int)blockIdx.x;
    if (idx >= num_ids) return;
    const int32_t eid = expert_ids[idx];
    if (eid < 0) return;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(expert_ptrs[eid]);
    if (!base) return;

    const size_t stride = (size_t)blockDim.x * 128ULL;
    for (size_t off = (size_t)threadIdx.x * 128ULL; off < bytes_per_expert; off += stride) {
        const uint8_t* addr = base + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(addr));
#else
        (void)addr;
#endif
    }
}

// ============================================================================
// Thread-Block Cluster DSMEM Router (4-CTA Cluster + mapa.shared::cluster)
// Splits hidden_dim across 4 CTAs in a cluster. Each CTA computes partial
// router dot-products for all experts into its shared memory, synchronizes
// the cluster, then CTA 0 gathers & sums across all 4 CTAs' DSMEM via
// cluster.map_shared_rank() (mapa.shared::cluster) and emits top-k + softmax.
// ============================================================================
__global__ void moe_cluster_router_dsmem_f16_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ router_w_f16,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const unsigned int rank = cluster.block_rank();
    const unsigned int cluster_sz = cluster.num_blocks();
#else
    const unsigned int rank = 0u;
    const unsigned int cluster_sz = 1u;
#endif

    const int row = (int)blockIdx.y;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    constexpr int WARPS = 4;

    extern __shared__ float sh_partial[];

    const int k_chunk = (hidden_dim + (int)cluster_sz - 1) / (int)cluster_sz;
    const int k_begin = (int)rank * k_chunk;
    const int k_end = (k_begin + k_chunk < hidden_dim) ? (k_begin + k_chunk) : hidden_dim;

    const half* x = hidden_f16 + (int64_t)row * hidden_dim;

    for (int e = warp; e < num_experts; e += WARPS) {
        const half* rw = router_w_f16 + (int64_t)e * hidden_dim;
        float acc = 0.0f;
        for (int k = k_begin + lane; k < k_end; k += 32) {
            acc += __half2float(x[k]) * __half2float(rw[k]);
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
        }
        if (lane == 0) {
            sh_partial[e] = acc;
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cluster.sync();
#else
    __syncthreads();
#endif

    // Rank 0 reduces partial logits across all cluster CTAs using DSMEM (mapa.shared::cluster)
    if (rank == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        for (int e = (int)threadIdx.x; e < num_experts; e += (int)blockDim.x) {
            float total = sh_partial[e];
            for (unsigned int peer = 1; peer < cluster_sz; ++peer) {
                const float* peer_smem = cluster.map_shared_rank(sh_partial, peer);
                total += peer_smem[e];
            }
            sh_partial[e] = total;
        }
        __syncthreads();
#endif

        if (warp == 0) {
            __shared__ int32_t sh_top_ids[32];
            __shared__ float sh_top_vals[32];
            es_warp_topk_softmax_from_smem(
                sh_partial, sh_top_ids, sh_top_vals,
                out_expert_ids + (int64_t)row * top_k,
                out_expert_weights + (int64_t)row * top_k,
                num_experts, top_k, lane);
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cluster.sync();
#endif
}

}  // namespace

extern "C" {

es_status_t es_moe_singleton_share_f32(
    int32_t* expert_ids,
    float* expert_weights,
    const float* router_logits,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t min_rows_thresh,
    float max_logit_delta,
    int32_t* out_swapped_count,
    es_stream_t stream)
{
    if (!expert_ids || !expert_weights || !router_logits ||
        rows < 0 || top_k <= 0 || num_experts <= 0 || max_logit_delta < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (out_swapped_count) {
        cudaError_t cerr = cudaMemsetAsync(out_swapped_count, 0, sizeof(int32_t), (cudaStream_t)stream);
        if (cerr != cudaSuccess) return ES_ERR_CUDA;
    }
    if (rows < min_rows_thresh || rows <= 1) {
        return ES_OK;
    }
    const size_t smem_bytes = (size_t)num_experts * sizeof(int32_t);
    if (smem_bytes > 48000u) return ES_ERR_UNSUPPORTED;

    moe_singleton_share_f32_kernel<<<1, 256, smem_bytes, (cudaStream_t)stream>>>(
        expert_ids, expert_weights, router_logits,
        rows, top_k, num_experts, max_logit_delta, out_swapped_count);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_route_prior_soft_keep_f32(
    const float* router_logits,
    const uint8_t* resident_mask,
    const float* prior_bias,
    int32_t* out_expert_ids,
    float* out_weights,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    float resident_bonus,
    float soft_route_thresh,
    int32_t keep_top_m,
    es_stream_t stream)
{
    if (!router_logits || !out_expert_ids || !out_weights ||
        rows <= 0 || num_experts <= 0 || top_k <= 0 || top_k > 32 || top_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }
    const int threads = 128;
    const int blocks = (rows + 3) / 4;
    moe_route_prior_soft_keep_f32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        router_logits, resident_mask, prior_bias,
        out_expert_ids, out_weights,
        rows, num_experts, top_k, resident_bonus, soft_route_thresh, keep_top_m);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_more_lookahead_f16(
    const void* hidden_f16,
    const void* next_router_w_f16,
    float* scratch_scores_f32,
    int32_t* out_prefetch_ids,
    float* out_prefetch_scores,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t prefetch_k,
    es_stream_t stream)
{
    if (!hidden_f16 || !next_router_w_f16 || !scratch_scores_f32 || !out_prefetch_ids ||
        rows <= 0 || hidden_dim <= 0 || num_experts <= 0 ||
        prefetch_k <= 0 || prefetch_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 block(32, 4, 1);
    dim3 grid((unsigned)((num_experts + 3) / 4), 1, 1);
    moe_more_lookahead_stage1_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)hidden_f16, (const half*)next_router_w_f16,
        scratch_scores_f32, rows, hidden_dim, num_experts);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    moe_more_lookahead_topk_kernel<<<1, 128, 0, (cudaStream_t)stream>>>(
        scratch_scores_f32, out_prefetch_ids, out_prefetch_scores, num_experts, prefetch_k);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_fused_router_shared_gu_f16(
    const void* hidden_f16,
    const void* router_w_f16,
    const void* shared_gate_w_f16,
    const void* shared_up_w_f16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    void* out_shared_swiglu_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t shared_inter_dim,
    int32_t num_experts,
    int32_t top_k,
    es_stream_t stream)
{
    if (!hidden_f16 || !router_w_f16 || !shared_gate_w_f16 || !shared_up_w_f16 ||
        !out_expert_ids || !out_expert_weights || !out_shared_swiglu_f16 ||
        rows <= 0 || hidden_dim <= 0 || shared_inter_dim <= 0 ||
        num_experts <= 0 || top_k <= 0 || top_k > 32 || top_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t smem_bytes = (size_t)num_experts * sizeof(float);
    if (smem_bytes > 48000u) return ES_ERR_UNSUPPORTED;

    const int shared_blocks = (shared_inter_dim + 3) / 4;
    dim3 grid((unsigned)(1 + shared_blocks), (unsigned)rows, 1);
    dim3 block(128, 1, 1);
    moe_fused_router_shared_gu_kernel<<<grid, block, smem_bytes, (cudaStream_t)stream>>>(
        (const half*)hidden_f16, (const half*)router_w_f16,
        (const half*)shared_gate_w_f16, (const half*)shared_up_w_f16,
        out_expert_ids, out_expert_weights, (half*)out_shared_swiglu_f16,
        hidden_dim, shared_inter_dim, num_experts, top_k);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_monomoe_swapab_f16(
    const void* x_f16,
    const void* w_f16,
    void* y_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    es_stream_t stream)
{
    if (!x_f16 || !w_f16 || !y_f16 || M <= 0 || M > 8 || N <= 0 || K <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)((N + 3) / 4), 1, 1);
    dim3 block(128, 1, 1);
    if (M <= 4) {
        moe_monomoe_swapab_f16_kernel<4><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const half*)x_f16, (const half*)w_f16, (half*)y_f16, M, N, K);
    } else {
        moe_monomoe_swapab_f16_kernel<8><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const half*)x_f16, (const half*)w_f16, (half*)y_f16, M, N, K);
    }
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_prefetch_l2(
    const void* const* expert_ptrs,
    const int32_t* expert_ids,
    int32_t num_ids,
    size_t bytes_per_expert,
    es_stream_t stream)
{
    if (!expert_ptrs || !expert_ids || num_ids < 0) return ES_ERR_INVALID_ARG;
    if (num_ids == 0 || bytes_per_expert == 0) return ES_OK;
    moe_prefetch_l2_kernel<<<(unsigned)num_ids, 128, 0, (cudaStream_t)stream>>>(
        expert_ptrs, expert_ids, num_ids, bytes_per_expert);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_cluster_router_dsmem_f16(
    const void* hidden_f16,
    const void* router_w_f16,
    int32_t* out_expert_ids,
    float* out_expert_weights,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    es_stream_t stream)
{
    if (!hidden_f16 || !router_w_f16 || !out_expert_ids || !out_expert_weights ||
        rows <= 0 || hidden_dim <= 0 || num_experts <= 0 ||
        top_k <= 0 || top_k > 32 || top_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t smem_bytes = (size_t)num_experts * sizeof(float);
    if (smem_bytes > 48000u) return ES_ERR_UNSUPPORTED;

    static std::atomic<int> s_cc_major[16] = {};
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        int cached_maj = s_cc_major[dev].load(std::memory_order_relaxed);
        if (cached_maj == 0) {
            int m = 0;
            cached_maj = (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && m > 0) ? m : 8;
            s_cc_major[dev].store(cached_maj, std::memory_order_relaxed);
        }
        major = cached_maj;
    }
    const unsigned int cluster_x = (major >= 9) ? 4u : 1u;

    dim3 grid(cluster_x, (unsigned)rows, 1u);
    dim3 block(128u, 1u, 1u);
    if (cluster_x > 1u) {
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = cluster_x;
        attrs[0].val.clusterDim.y = 1u;
        attrs[0].val.clusterDim.z = 1u;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem_bytes;
        cfg.stream = (cudaStream_t)stream;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        cudaError_t err = cudaLaunchKernelEx(
            &cfg, moe_cluster_router_dsmem_f16_kernel,
            (const half*)hidden_f16, (const half*)router_w_f16,
            out_expert_ids, out_expert_weights,
            hidden_dim, num_experts, top_k);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    moe_cluster_router_dsmem_f16_kernel<<<grid, block, smem_bytes, (cudaStream_t)stream>>>(
        (const half*)hidden_f16, (const half*)router_w_f16,
        out_expert_ids, out_expert_weights,
        hidden_dim, num_experts, top_k);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
