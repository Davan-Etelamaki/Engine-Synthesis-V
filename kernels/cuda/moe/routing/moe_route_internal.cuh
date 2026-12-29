#pragma once

// Shared internal constants, inline helpers, and launchers for MoE router top-k TUs.

#include "es_kernels/types.h"
#include "common/es_pdl.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace es_internal_moe_route {

constexpr float MOE_LOG2E = 1.4426950408889634f;
__device__ __forceinline__ float moe_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Fixed-address device scratch for router logits [chunk_rows, num_experts].
// 2048 * 1024 floats = 8 MiB (fits 4096x512 in 1 shot); avoids cudaMalloc and stays 100% CUDA-graph safe.
constexpr int32_t kRouterScratchElems = 2048 * 1024;
constexpr int64_t kRouterMaxDynamicElems = 16384LL * 1024LL;
constexpr int32_t kRouterSplitK = 4;
constexpr int32_t kRouterMaxExperts = 1024;
constexpr int32_t kRouterPartialStride = kRouterMaxExperts + 4;  // +1 for optional shared_gate, padded to 4-float (16B) alignment
constexpr int32_t kRouterMaxFusedRows = 16;
constexpr int32_t kRouterSharedScratchRows = 16384;
constexpr int32_t kRouterFastMaxTopK = 32;
constexpr int32_t kTfRouteStride = 520;        // 512 experts + 1 shared_gate, padded to 8-float (32B) alignment

__device__ __forceinline__ float dot_f16_vec8_warp(
    const half* __restrict__ h_row,
    const half* __restrict__ w_row,
    int32_t hidden_dim,
    int lane)
{
    float dot = 0.0f;
    bool vec8_ok = ((hidden_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(h_row) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
    if (vec8_ok) {
        int n8 = hidden_dim >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(h_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma unroll 4
        for (int c = lane; c < n8; c += 32) {
            uint4 hv = h4[c];
            uint4 wv = __ldcs(w4 + c);
            float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
            float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
            float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
            float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
            float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&hv.z));
            float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
            float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&hv.w));
            float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
            acc0 = fmaf(h0.x, w0.x, fmaf(h0.y, w0.y, acc0));
            acc1 = fmaf(h1.x, w1.x, fmaf(h1.y, w1.y, acc1));
            acc2 = fmaf(h2.x, w2.x, fmaf(h2.y, w2.y, acc2));
            acc3 = fmaf(h3.x, w3.x, fmaf(h3.y, w3.y, acc3));
        }
        dot = (acc0 + acc1) + (acc2 + acc3);
    } else if (((hidden_dim & 1) == 0) &&
               ((reinterpret_cast<uintptr_t>(h_row) & 3) == 0) &&
               ((reinterpret_cast<uintptr_t>(w_row) & 3) == 0)) {
        int n2 = hidden_dim >> 1;
        const half2* h2 = reinterpret_cast<const half2*>(h_row);
        const half2* w2 = reinterpret_cast<const half2*>(w_row);
        for (int c = lane; c < n2; c += 32) {
            float2 hf = __half22float2(h2[c]);
            float2 wf = __half22float2(w2[c]);
            dot = fmaf(hf.x, wf.x, fmaf(hf.y, wf.y, dot));
        }
    } else {
        for (int d = lane; d < hidden_dim; d += 32) {
            dot = fmaf(__half2float(h_row[d]), __half2float(w_row[d]), dot);
        }
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
    }
    return dot;
}

// Confidence-based dynamic top-K pruning with optional Layer-wise Distribution Alignment
// (arXiv:2609.09241): scales surviving weights by RMS-preserving sqrt(sum_sq_all / sum_sq_kept)
// clamped to [1.0, tot_w / cum_w] instead of naive L1 tot_w / cum_w.
__device__ __forceinline__ void moe_apply_conf_prune(
    int32_t* ids,
    float* wts,
    int32_t top_k,
    float tot_w,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    if (conf_prune_thresh <= 0.0f || conf_prune_thresh >= 1.0f || top_k <= 2 || tot_w <= 0.0f) return;
    float target_mass = conf_prune_thresh * tot_w;
    float cum_w = 0.0f;
    float sum_sq_all = 0.0f;
    float sum_sq_kept = 0.0f;
    int keep = 0;
    for (int k = 0; k < top_k; ++k) {
        float w = wts[k];
        sum_sq_all += w * w;
        if (keep == k && !(k >= 2 && cum_w >= target_mass)) {
            cum_w += w;
            sum_sq_kept += w * w;
            keep = k + 1;
        }
    }
    if (keep < top_k && cum_w > 0.0f) {
        float l1_scale = tot_w / cum_w;
        float scale = l1_scale;
        if (lda_enabled && sum_sq_kept > 0.0f) {
            float lda_scale = sqrtf(sum_sq_all / sum_sq_kept);
            scale = fminf(fmaxf(lda_scale, 1.0f), l1_scale);
        }
        for (int k = 0; k < keep; ++k) wts[k] *= scale;
        for (int k = keep; k < top_k; ++k) {
            ids[k] = -1;
            wts[k] = 0.0f;
        }
    }
}

// 1-warp (32-thread, 0-__syncthreads()) top-k + softmax + optional confidence pruning.
// Register-resident for num_experts <= 512; uses per-warp SMEM slice for 513..1024.
__device__ __forceinline__ void moe_warp_topk_finalize(
    const float* __restrict__ row_logits,
    const float* __restrict__ partials_row_base,
    int32_t split_k,
    float* __restrict__ warp_smem,
    int32_t* __restrict__ ids_out,
    float* __restrict__ wts_out,
    float* __restrict__ out_shared_gate,
    const float* __restrict__ in_shared_gate,
    int32_t row,
    int32_t num_experts,
    int32_t top_k,
    int32_t append_shared,
    int32_t has_shared,
    int32_t norm_topk_prob,
    float conf_prune_thresh,
    int32_t lda_enabled,
    int lane)
{
    if (lane == 0) {
        float sg_val = 0.0f;
        if (partials_row_base != nullptr && has_shared) {
            float sg_dot = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                sg_dot += partials_row_base[sk * kRouterPartialStride + num_experts];
            }
            sg_val = __fdividef(1.0f, 1.0f + moe_ex2_approx((-sg_dot) * MOE_LOG2E));
            if (out_shared_gate != nullptr) {
                out_shared_gate[row] = sg_val;
            }
        } else if (partials_row_base == nullptr && has_shared && in_shared_gate != nullptr) {
            sg_val = in_shared_gate[row];
        }
        if (append_shared) {
            if (has_shared) {
                ids_out[top_k] = num_experts;
                wts_out[top_k] = sg_val;
            } else {
                ids_out[top_k] = -1;
                wts_out[top_k] = 0.0f;
            }
        }
    }

    float max_l = -1e30f;
    float sum_all_e = 0.0f;

    if (num_experts <= 512) {
        float rv[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int e = lane + j * 32;
            if (e < num_experts) {
                float val = 0.0f;
                if (partials_row_base != nullptr) {
                    for (int sk = 0; sk < split_k; ++sk) {
                        val += partials_row_base[sk * kRouterPartialStride + e];
                    }
                } else {
                    val = row_logits[e];
                }
                rv[j] = val;
                max_l = fmaxf(max_l, val);
            } else {
                rv[j] = -1e30f;
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, m));
        }

        if (!norm_topk_prob) {
            float lsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (lane + j * 32 < num_experts) {
                    lsum += moe_ex2_approx((rv[j] - max_l) * MOE_LOG2E);
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            }
            sum_all_e = lsum;
        }

        for (int k = 0; k < top_k; ++k) {
            float best_val = -1e30f;
            int best_idx = -1;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int e = lane + j * 32;
                float v = rv[j];
                if (e < num_experts && (v > best_val || (v == best_val && (best_idx < 0 || e < best_idx)))) {
                    best_val = v;
                    best_idx = e;
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
                if (ov > best_val || (ov == best_val && oi >= 0 && (best_idx < 0 || oi < best_idx))) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
            if (lane == 0) {
                ids_out[k] = best_idx;
                wts_out[k] = best_val;
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (lane + j * 32 == best_idx) {
                    rv[j] = -1e30f;
                }
            }
        }
    } else {
        for (int e = lane; e < num_experts; e += 32) {
            float val = 0.0f;
            if (partials_row_base != nullptr) {
                for (int sk = 0; sk < split_k; ++sk) {
                    val += partials_row_base[sk * kRouterPartialStride + e];
                }
            } else {
                val = row_logits[e];
            }
            warp_smem[e] = val;
            max_l = fmaxf(max_l, val);
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, m));
        }

        if (!norm_topk_prob) {
            float lsum = 0.0f;
            for (int e = lane; e < num_experts; e += 32) {
                lsum += moe_ex2_approx((warp_smem[e] - max_l) * MOE_LOG2E);
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            }
            sum_all_e = lsum;
        }

        for (int k = 0; k < top_k; ++k) {
            float best_val = -1e30f;
            int best_idx = -1;
            for (int e = lane; e < num_experts; e += 32) {
                float v = warp_smem[e];
                if (v > best_val || (v == best_val && (best_idx < 0 || e < best_idx))) {
                    best_val = v;
                    best_idx = e;
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
                if (ov > best_val || (ov == best_val && oi >= 0 && (best_idx < 0 || oi < best_idx))) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
            if (lane == 0) {
                ids_out[k] = best_idx;
                wts_out[k] = best_val;
                if (best_idx >= 0) warp_smem[best_idx] = -1e30f;
            }
            __syncwarp();
        }
    }

    if (lane == 0) {
        float sum_e = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float ev = (ids_out[k] >= 0) ? moe_ex2_approx((wts_out[k] - max_l) * MOE_LOG2E) : 0.0f;
            wts_out[k] = ev;
            sum_e += ev;
        }
        float denom = norm_topk_prob ? sum_e : sum_all_e;
        float inv_sum = __fdividef(1.0f, denom + 1e-20f);
        float tot_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float w = wts_out[k] * inv_sum;
            wts_out[k] = w;
            tot_w += w;
        }
        moe_apply_conf_prune(ids_out, wts_out, top_k, tot_w, conf_prune_thresh, lda_enabled);
    }
}

__device__ __forceinline__ uint32_t moe_f32_to_ordered_u32(float f) {
    if (isnan(f)) f = -INFINITY;
    if (f == 0.0f) f = 0.0f;
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float moe_ordered_u32_to_f32(uint32_t u) {
    uint32_t mask = ((u >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ uint64_t moe_pack_key(float v, int e) {
    return ((uint64_t)moe_f32_to_ordered_u32(v) << 16) | (uint64_t)(0xFFFFu - (uint32_t)e);
}


es_status_t launch_moe_route_1wave(
    const void* hidden_f16, const void* gate_w_f16, const void* shared_gate_w_f16,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t top_k, int32_t out_stride,
    int32_t append_shared, int32_t norm_topk_prob, float conf_prune_thresh,
    int32_t lda_enabled, cudaStream_t cu_stream);

es_status_t launch_moe_route_tf_v2_splitk(
    const void* hidden_f16, const void* gate_w_f16, const half* sg_w,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t out_stride, int32_t append_shared, int32_t hs, int32_t norm_topk_prob,
    float conf_prune_thresh, int32_t lda_enabled, cudaStream_t cu_stream);

es_status_t launch_moe_route_tf_v2_fused(
    const void* hidden_f16, const void* gate_w_f16, const half* sg_w,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t out_stride, int32_t append_shared, int32_t hs, int32_t norm_topk_prob,
    float conf_prune_thresh, int32_t lda_enabled, cudaStream_t cu_stream);

es_status_t launch_moe_route_splitk_or_fused(
    const void* hidden_f16, const void* gate_w_f16, const half* sg_w,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t out_stride, int32_t append_shared, int32_t hs, int32_t norm_topk_prob,
    float conf_prune_thresh, int32_t lda_enabled, cudaStream_t cu_stream);

}  // namespace es_internal_moe_route
