#include "es_kernels/moe.h"
#include "common/es_pdl.cuh"
#include <atomic>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <mma.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

namespace {

using namespace nvcuda;

// Fixed-address device scratch for router logits [chunk_rows, num_experts].
// 2048 * 1024 floats = 8 MiB (fits 4096x512 in 1 shot); avoids cudaMalloc and stays 100% CUDA-graph safe.
constexpr int32_t kRouterScratchElems = 2048 * 1024;
constexpr int64_t kRouterMaxDynamicElems = 16384LL * 1024LL;
constexpr int32_t kRouterSplitK = 4;
constexpr int32_t kRouterMaxExperts = 1024;
constexpr int32_t kRouterPartialStride = kRouterMaxExperts + 4;  // +1 for optional shared_gate, padded to 4-float (16B) alignment
constexpr int32_t kRouterMaxFusedRows = 16;
constexpr int32_t kRouterSharedScratchRows = 16384;
__device__ alignas(256) float g_moe_router_logits[kRouterScratchElems];
__device__ alignas(16) float g_moe_router_partials[kRouterMaxFusedRows * kRouterSplitK * kRouterPartialStride];
__device__ float g_moe_shared_gate_scratch[kRouterSharedScratchRows];

struct MoeRouterScratch {
    std::mutex mu;
    float* d_logits = nullptr;
    int64_t cap_elems = 0;
};

static MoeRouterScratch& moe_router_scratch() {
    static MoeRouterScratch* st = new MoeRouterScratch[16]();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    return st[dev];
}

static bool moe_stream_is_capturing(cudaStream_t stream);

static float* moe_get_dynamic_logits(int64_t need_elems, cudaStream_t stream) {
    if (need_elems <= kRouterScratchElems || need_elems > kRouterMaxDynamicElems) {
        return nullptr;
    }
    MoeRouterScratch& st = moe_router_scratch();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.d_logits && st.cap_elems >= need_elems) {
        return st.d_logits;
    }
    if (moe_stream_is_capturing(stream)) {
        return nullptr;
    }
    float* new_buf = nullptr;
    if (cudaMalloc(&new_buf, (size_t)need_elems * sizeof(float)) != cudaSuccess || !new_buf) {
        return nullptr;
    }
    if (st.d_logits) {
        cudaStreamSynchronize(stream);
        cudaFree(st.d_logits);
    }
    st.d_logits = new_buf;
    st.cap_elems = need_elems;
    return st.d_logits;
}

struct MoeCublasState {
    std::mutex mu;
    cublasHandle_t handle = nullptr;
};

static MoeCublasState& moe_cublas_state() {
    static MoeCublasState* st = new MoeCublasState[16]();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    return st[dev];
}

static bool moe_stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
}

static cublasHandle_t moe_ensure_cublas_locked(MoeCublasState& st, cudaStream_t stream) {
    if (!st.handle) {
        if (moe_stream_is_capturing(stream)) {
            return nullptr;
        }
        if (cublasCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
            st.handle = nullptr;
            return nullptr;
        }
        cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
    }
    if (cublasSetStream(st.handle, stream) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    return st.handle;
}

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

static std::atomic<int> g_moe_lda_enabled{1};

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
            sg_val = 1.0f / (1.0f + expf(-sg_dot));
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
                    lsum += expf(rv[j] - max_l);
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
                lsum += expf(warp_smem[e] - max_l);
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
            float ev = (ids_out[k] >= 0) ? expf(wts_out[k] - max_l) : 0.0f;
            wts_out[k] = ev;
            sum_e += ev;
        }
        float denom = norm_topk_prob ? sum_e : sum_all_e;
        float inv_sum = 1.0f / (denom + 1e-20f);
        float tot_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float w = wts_out[k] * inv_sum;
            wts_out[k] = w;
            tot_w += w;
        }
        moe_apply_conf_prune(ids_out, wts_out, top_k, tot_w, conf_prune_thresh, lda_enabled);
    }
}

// Zero-atomic router GEMV for decode rows = 1..16 with weight reuse across all rows
// in a single __ldcs pass and __hfma2 inner-loop math, PDL-chained to warp top-k.
template <int MAX_R, int WARPS_PER_CTA = 4>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void moe_router_gemv_splitk_v2_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    const half* __restrict__ shared_gate_w_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t has_shared,
    int32_t split_k)
{
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int e = (int)blockIdx.x * WARPS_PER_CTA + warp;
    int sk = (int)blockIdx.y;

    const half* w_row = nullptr;
    if (e < num_experts) {
        w_row = gate_w_f16 + (int64_t)e * hidden_dim;
    } else if (e == num_experts && has_shared && shared_gate_w_f16) {
        w_row = shared_gate_w_f16;
    }

    bool vec8_ok = (w_row != nullptr) &&
                   ((hidden_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(hidden_f16) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
    int n8 = hidden_dim >> 3;
    int c_start = 0;
    int c_end = n8;
    if (vec8_ok && split_k > 1) {
        int chunk = (n8 + split_k - 1) / split_k;
        c_start = sk * chunk;
        c_end = c_start + chunk;
        if (c_end > n8) c_end = n8;
    }
    const int c0 = c_start + lane;
    uint4 pre_wv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_wv1 = make_uint4(0u, 0u, 0u, 0u);
    if (vec8_ok && c0 < c_end) {
        const uint4* w4_pre = reinterpret_cast<const uint4*>(w_row);
        pre_wv0 = __ldcs(w4_pre + c0);
        if constexpr (MAX_R == 1) {
            if (c0 + 32 < c_end) {
                pre_wv1 = __ldcs(w4_pre + c0 + 32);
            }
        }
    }

    es_internal::es_pdl_wait();

    if (w_row != nullptr) {
        float acc[MAX_R];
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) acc[r] = 0.0f;

        if (vec8_ok) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
            const uint4* h4 = reinterpret_cast<const uint4*>(hidden_f16);
            if constexpr (MAX_R == 1) {
                float a0 = 0.0f, a1 = 0.0f;
                int c = c0;
                uint4 wv0 = pre_wv0;
                uint4 wv1 = pre_wv1;
                for (; c + 32 < c_end; c += 64) {
                    uint4 hv0 = __ldg(h4 + c);
                    uint4 hv1 = __ldg(h4 + c + 32);
                    uint4 nxt0 = (c + 64 < c_end) ? __ldcs(w4 + c + 64) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 nxt1 = (c + 96 < c_end) ? __ldcs(w4 + c + 96) : make_uint4(0u, 0u, 0u, 0u);
                    {
                        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv0.x), *reinterpret_cast<const half2*>(&wv0.x));
                        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv0.y), *reinterpret_cast<const half2*>(&wv0.y));
                        p0 = __hfma2(*reinterpret_cast<const half2*>(&hv0.z), *reinterpret_cast<const half2*>(&wv0.z), p0);
                        p1 = __hfma2(*reinterpret_cast<const half2*>(&hv0.w), *reinterpret_cast<const half2*>(&wv0.w), p1);
                        float2 pf = __half22float2(__hadd2(p0, p1));
                        a0 += pf.x + pf.y;
                    }
                    {
                        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv1.x), *reinterpret_cast<const half2*>(&wv1.x));
                        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv1.y), *reinterpret_cast<const half2*>(&wv1.y));
                        p0 = __hfma2(*reinterpret_cast<const half2*>(&hv1.z), *reinterpret_cast<const half2*>(&wv1.z), p0);
                        p1 = __hfma2(*reinterpret_cast<const half2*>(&hv1.w), *reinterpret_cast<const half2*>(&wv1.w), p1);
                        float2 pf = __half22float2(__hadd2(p0, p1));
                        a1 += pf.x + pf.y;
                    }
                    wv0 = nxt0;
                    wv1 = nxt1;
                }
                if (c < c_end) {
                    uint4 hv0 = __ldg(h4 + c);
                    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv0.x), *reinterpret_cast<const half2*>(&wv0.x));
                    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv0.y), *reinterpret_cast<const half2*>(&wv0.y));
                    p0 = __hfma2(*reinterpret_cast<const half2*>(&hv0.z), *reinterpret_cast<const half2*>(&wv0.z), p0);
                    p1 = __hfma2(*reinterpret_cast<const half2*>(&hv0.w), *reinterpret_cast<const half2*>(&wv0.w), p1);
                    float2 pf = __half22float2(__hadd2(p0, p1));
                    a0 += pf.x + pf.y;
                }
                acc[0] = a0 + a1;
            } else {
                uint4 wv = pre_wv0;
                #pragma unroll 1
                for (int c = c0; c < c_end; c += 32) {
                    uint4 wv_nxt = (c + 32 < c_end) ? __ldcs(w4 + c + 32) : make_uint4(0u, 0u, 0u, 0u);
                    const half2 w0 = *reinterpret_cast<const half2*>(&wv.x);
                    const half2 w1 = *reinterpret_cast<const half2*>(&wv.y);
                    const half2 w2 = *reinterpret_cast<const half2*>(&wv.z);
                    const half2 w3 = *reinterpret_cast<const half2*>(&wv.w);
                    const uint4* hr = h4 + c;
                    #pragma unroll
                    for (int r = 0; r < MAX_R; ++r) {
                        if (r < rows) {
                            uint4 hv = __ldg(hr);
                            const half2 h0 = *reinterpret_cast<const half2*>(&hv.x);
                            const half2 h1 = *reinterpret_cast<const half2*>(&hv.y);
                            const half2 h2 = *reinterpret_cast<const half2*>(&hv.z);
                            const half2 h3 = *reinterpret_cast<const half2*>(&hv.w);
                            half2 p0 = __hmul2(h0, w0);
                            half2 p1 = __hmul2(h1, w1);
                            p0 = __hfma2(h2, w2, p0);
                            p1 = __hfma2(h3, w3, p1);
                            float2 pf = __half22float2(__hadd2(p0, p1));
                            acc[r] += pf.x + pf.y;
                        }
                        hr += n8;
                    }
                    wv = wv_nxt;
                }
            }
        } else {
            int d_start = 0;
            int d_end = hidden_dim;
            if (split_k > 1) {
                int chunk = (hidden_dim + split_k - 1) / split_k;
                d_start = sk * chunk;
                d_end = d_start + chunk;
                if (d_end > hidden_dim) d_end = hidden_dim;
            }
            for (int d = d_start + lane; d < d_end; d += 32) {
                float wf = __half2float(w_row[d]);
                #pragma unroll
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < rows) {
                        acc[r] = fmaf(__half2float(hidden_f16[(int64_t)r * hidden_dim + d]), wf, acc[r]);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (r < rows) {
                float dot = acc[r];
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
                }
                if (lane == 0) {
                    g_moe_router_partials[(r * split_k + sk) * kRouterPartialStride + e] = dot;
                }
            }
        }
    }

    if constexpr (WARPS_PER_CTA == 1) {
        es_internal::es_pdl_trigger_warp();
    } else {
        es_internal::es_pdl_trigger();
    }
}

// Single-warp (32-thread, 0-__syncthreads()) register-resident top-K + softmax for decode rows = 1..8 (1 CTA per row).
// For num_experts <= 512, each lane holds up to 16 expert logits in registers with a 16-bit alive bitmask;
// each top-K iteration runs a 5-step warp shuffle reduction with zero block barriers.
constexpr int32_t kRouterFastMaxTopK = 32;

__device__ __forceinline__ uint32_t moe_f32_to_ordered_u32(float f) {
    if (isnan(f)) f = -FLT_MAX;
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

__global__ __launch_bounds__(32) void moe_topk_select_warp_splitk_f32_kernel(
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t has_shared,
    int32_t norm_topk_prob,
    float conf_prune_thresh,
    int32_t lda_enabled,
    int32_t split_k)
{
    __shared__ float sh_top_v[kRouterFastMaxTopK];
    __shared__ int32_t sh_top_i[kRouterFastMaxTopK];

    int r = (int)blockIdx.x;
    if (r >= rows) {
        es_internal::es_pdl_wait();
        es_internal::es_pdl_trigger_warp();
        return;
    }

    int lane = (int)threadIdx.x;

    const float* partials_row_base = g_moe_router_partials + (int64_t)(r * split_k) * kRouterPartialStride;
    int32_t* ids_out = out_expert_ids + (int64_t)r * out_stride;
    float* wts_out = out_weights + (int64_t)r * out_stride;

    es_internal::es_pdl_wait();

    float sg_val = 0.0f;
    if (lane == 0 && has_shared) {
        float sg_dot = 0.0f;
        if (split_k == 1) {
            sg_dot = partials_row_base[num_experts];
        } else {
            for (int sk = 0; sk < split_k; ++sk) {
                sg_dot += partials_row_base[sk * kRouterPartialStride + num_experts];
            }
        }
        sg_val = 1.0f / (1.0f + expf(-sg_dot));
    }

    float sum_all_e = 0.0f;
    float max_l = -FLT_MAX;
    int my_id = -1;
    float my_val = -FLT_MAX;
    float my_ev = 0.0f;
    float sum_e = 0.0f;

    if (num_experts <= 512) {
        uint64_t keys[16];
        uint64_t lane_best = 0ull;
        const bool vec4_ok = ((num_experts & 3) == 0);
        const int n4 = num_experts >> 2;
        if ((split_k == 1 || split_k == 2) && vec4_ok) {
            const float4* p4_0 = reinterpret_cast<const float4*>(partials_row_base);
            const float4* p4_1 = reinterpret_cast<const float4*>(partials_row_base + kRouterPartialStride);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v_idx = j * 32 + lane;
                if (v_idx < n4) {
                    int base_e = v_idx * 4;
                    float4 v4 = p4_0[v_idx];
                    if (split_k == 2) {
                        float4 b = p4_1[v_idx];
                        v4.x += b.x; v4.y += b.y; v4.z += b.z; v4.w += b.w;
                    }
                    uint64_t k0 = moe_pack_key(v4.x, base_e + 0);
                    uint64_t k1 = moe_pack_key(v4.y, base_e + 1);
                    uint64_t k2 = moe_pack_key(v4.z, base_e + 2);
                    uint64_t k3 = moe_pack_key(v4.w, base_e + 3);
                    keys[j * 4 + 0] = k0; lane_best = (k0 > lane_best) ? k0 : lane_best;
                    keys[j * 4 + 1] = k1; lane_best = (k1 > lane_best) ? k1 : lane_best;
                    keys[j * 4 + 2] = k2; lane_best = (k2 > lane_best) ? k2 : lane_best;
                    keys[j * 4 + 3] = k3; lane_best = (k3 > lane_best) ? k3 : lane_best;
                } else {
                    keys[j * 4 + 0] = 0ull; keys[j * 4 + 1] = 0ull;
                    keys[j * 4 + 2] = 0ull; keys[j * 4 + 3] = 0ull;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int e = lane + i * 32;
                if (e < num_experts) {
                    float v;
                    if (split_k == 1) {
                        v = partials_row_base[e];
                    } else {
                        float s = 0.0f;
                        for (int sk = 0; sk < split_k; ++sk) {
                            s += partials_row_base[sk * kRouterPartialStride + e];
                        }
                        v = s;
                    }
                    uint64_t kv = ((uint64_t)moe_f32_to_ordered_u32(v) << 16) | (uint64_t)(0xFFFFu - (uint32_t)e);
                    keys[i] = kv;
                    lane_best = (kv > lane_best) ? kv : lane_best;
                } else {
                    keys[i] = 0ull;
                }
            }
        }

        for (int k = 0; k < top_k; ++k) {
            uint64_t best = lane_best;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, m);
                best = (other > best) ? other : best;
            }
            if (k == 0) {
                max_l = (best != 0ull) ? moe_ordered_u32_to_f32((uint32_t)(best >> 16)) : -FLT_MAX;
            }
            if (lane == k && best != 0ull) {
                my_val = moe_ordered_u32_to_f32((uint32_t)(best >> 16));
                my_id = (int)(0xFFFFu - (uint32_t)(best & 0xFFFFu));
            }
            if (k + 1 < top_k && lane_best == best) {
                uint64_t nb = 0ull;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    uint64_t kv = (keys[i] == best) ? 0ull : keys[i];
                    keys[i] = kv;
                    nb = (kv > nb) ? kv : nb;
                }
                lane_best = nb;
            }
        }

        my_ev = (lane < top_k && my_id >= 0) ? expf(my_val - max_l) : 0.0f;
        sum_e = my_ev;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);
        }

        if (!norm_topk_prob) {
            // Remaining non-top-k logits stay in keys[]; clear the final top-k winner before summing.
            uint64_t last_best = lane_best;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, last_best, m);
                last_best = (other > last_best) ? other : last_best;
            }
            float lsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint64_t kv = keys[i];
                if (kv != 0ull && kv != last_best) {
                    float v = moe_ordered_u32_to_f32((uint32_t)(kv >> 16));
                    lsum += expf(v - max_l);
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            }
            sum_all_e = lsum + sum_e;
        }
    } else {
        // 32-thread stride fallback for num_experts > 512 (zero __syncthreads()).
        for (int k = 0; k < top_k; ++k) {
            float bv = -FLT_MAX;
            int bi = -1;
            for (int e = lane; e < num_experts; e += 32) {
                bool used = false;
                for (int p = 0; p < k; ++p) {
                    if (e == sh_top_i[p]) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    float v = 0.0f;
                    if (split_k == 1) {
                        v = partials_row_base[e];
                    } else {
                        for (int sk = 0; sk < split_k; ++sk) {
                            v += partials_row_base[sk * kRouterPartialStride + e];
                        }
                    }
                    if (bi < 0 || v > bv || (v == bv && e < bi)) {
                        bv = v;
                        bi = e;
                    }
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sh_top_v[k] = bv;
                sh_top_i[k] = bi;
            }
            __syncwarp();
        }
        max_l = sh_top_v[0];
        if (lane < top_k) {
            my_id = sh_top_i[lane];
            my_val = sh_top_v[lane];
        }

        my_ev = (lane < top_k && my_id >= 0) ? expf(my_val - max_l) : 0.0f;
        sum_e = my_ev;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);
        }

        if (!norm_topk_prob) {
            float lsum = 0.0f;
            for (int e = lane; e < num_experts; e += 32) {
                float v = 0.0f;
                if (split_k == 1) {
                    v = partials_row_base[e];
                } else {
                    for (int sk = 0; sk < split_k; ++sk) {
                        v += partials_row_base[sk * kRouterPartialStride + e];
                    }
                }
                lsum += expf(v - max_l);
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            }
            sum_all_e = lsum;
        }
    }

    float denom = norm_topk_prob ? sum_e : sum_all_e;
    float inv_sum = 1.0f / (denom + 1e-20f);
    float my_w = (lane < top_k) ? (my_ev * inv_sum) : 0.0f;

    if (conf_prune_thresh > 0.0f && top_k > 2) {
        if (lane < top_k) {
            sh_top_i[lane] = my_id;
            sh_top_v[lane] = my_w;
        }
        __syncwarp();
        if (lane == 0) {
            float tot_w = 0.0f;
            for (int k = 0; k < top_k; ++k) tot_w += sh_top_v[k];
            moe_apply_conf_prune(sh_top_i, sh_top_v, top_k, tot_w, conf_prune_thresh, lda_enabled);
        }
        __syncwarp();
        if (lane < top_k) {
            my_id = sh_top_i[lane];
            my_w = sh_top_v[lane];
        }
    }

    if (lane < top_k) {
        ids_out[lane] = my_id;
        wts_out[lane] = my_w;
    }

    if (lane == 0) {
        if (has_shared && out_shared_gate != nullptr) {
            out_shared_gate[r] = sg_val;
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

    es_internal::es_pdl_trigger_warp();
}

// Warp-per-row 0-barrier top-k selection for prefill / batched rows (4 rows per CTA).
// Uses 0 dynamic SMEM when num_experts <= 512 (register-resident) and 4 * num_experts floats otherwise.
__global__ __launch_bounds__(128) void moe_topk_select_warp_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    const float* __restrict__ in_shared_gate,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t has_shared,
    int32_t norm_topk_prob,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    es_internal::es_pdl_wait();
    extern __shared__ float s_warp_logits[];

    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int row = (int)blockIdx.x * 4 + warp;
    if (row < rows) {
        float* warp_smem = (num_experts > 512) ? (s_warp_logits + (size_t)warp * num_experts) : nullptr;
        moe_warp_topk_finalize(
            logits + (int64_t)row * num_experts,
            nullptr,
            1,
            warp_smem,
            out_expert_ids + (int64_t)row * out_stride,
            out_weights + (int64_t)row * out_stride,
            nullptr,
            in_shared_gate,
            row,
            num_experts,
            top_k,
            append_shared,
            has_shared,
            norm_topk_prob,
            conf_prune_thresh,
            lda_enabled,
            lane);
    }
    es_internal::es_pdl_trigger();
}

// Multi-CTA vectorized GEMV for small rows (e.g. rows=9..15):
// 4 warps/CTA (128 threads), 1 warp per expert (+1 extra warp for optional shared_gate).
__global__ void moe_router_gemv_f16_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    float* __restrict__ out_logits,
    float* __restrict__ out_shared_gate,
    const half* __restrict__ shared_gate_w_f16,
    int32_t hidden_dim,
    int32_t num_experts)
{
    es_internal::es_pdl_wait();
    int row = (int)blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = (int)blockIdx.x * 4 + warp;
    const half* h_row = hidden_f16 + (int64_t)row * hidden_dim;

    if (e < num_experts) {
        const half* w_row = gate_w_f16 + (int64_t)e * hidden_dim;
        float dot = dot_f16_vec8_warp(h_row, w_row, hidden_dim, lane);
        if (lane == 0) {
            out_logits[(int64_t)row * num_experts + e] = dot;
        }
    } else if (e == num_experts && out_shared_gate && shared_gate_w_f16) {
        float dot = dot_f16_vec8_warp(h_row, shared_gate_w_f16, hidden_dim, lane);
        if (lane == 0) {
            out_shared_gate[row] = 1.0f / (1.0f + expf(-dot));
        }
    }
    es_internal::es_pdl_trigger();
}

// Standalone vectorized shared_gate kernel used alongside cuBLAS/WMMA GEMM path (rows >= 16).
__global__ void moe_shared_gate_f16_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ shared_gate_w_f16,
    float* __restrict__ out_shared_gate,
    int32_t rows,
    int32_t hidden_dim)
{
    es_internal::es_pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + warp;
    if (row < rows) {
        const half* h_row = hidden_f16 + (int64_t)row * hidden_dim;
        // Pass shared_gate_w_f16 as cached arg0 and h_row as streaming (__ldcs) arg1.
        float dot = dot_f16_vec8_warp(shared_gate_w_f16, h_row, hidden_dim, lane);
        if (lane == 0) {
            out_shared_gate[row] = 1.0f / (1.0f + expf(-dot));
        }
    }
    es_internal::es_pdl_trigger();
}

// Tensor Core WMMA GEMM (m16n16k16, FP16 -> FP32) for prefill (rows >= 16):
// Tile: BM=64, BN=64, BK=32; 4 warps/CTA (2x2 warp grid, each warp computes 2x2 WMMA tiles).
__global__ void moe_router_gemm_wmma_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    float* __restrict__ out_logits,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int BK_PAD = 40;  // +8 halfs avoids shared memory bank conflicts

    __shared__ half sA[BM][BK_PAD];
    __shared__ half sB[BN][BK_PAD];
    __shared__ float sC[BM][BN];

    int block_m = (int)blockIdx.y * BM;
    int block_n = (int)blockIdx.x * BN;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int warp_m = (warp >> 1) * 32;
    int warp_n = (warp & 1) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    const bool k_aligned8 = ((hidden_dim & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(hidden_f16) & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(gate_w_f16) & 15) == 0);

    for (int k0 = 0; k0 < hidden_dim; k0 += BK) {
        // 128 threads load 64x32 = 2048 halfs (16 halfs = 2 uint4 per thread)
        if (k_aligned8 && (k0 + BK <= hidden_dim)) {
            int r0 = tid >> 2;         // 0..31
            int c8 = (tid & 3) << 3;   // 0, 8, 16, 24
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int r = r0 + pass * 32;
                int gm = block_m + r;
                if (gm < rows) {
                    *reinterpret_cast<uint4*>(&sA[r][c8]) =
                        *reinterpret_cast<const uint4*>(hidden_f16 + (int64_t)gm * hidden_dim + k0 + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sA[r][c8]) = make_uint4(0, 0, 0, 0);
                }
                int gn = block_n + r;
                if (gn < num_experts) {
                    *reinterpret_cast<uint4*>(&sB[r][c8]) =
                        *reinterpret_cast<const uint4*>(gate_w_f16 + (int64_t)gn * hidden_dim + k0 + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sB[r][c8]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += 128) {
                int r = idx >> 5;
                int c = idx & 31;
                int gm = block_m + r;
                int gk = k0 + c;
                sA[r][c] = (gm < rows && gk < hidden_dim)
                               ? hidden_f16[(int64_t)gm * hidden_dim + gk]
                               : __float2half(0.0f);
                int gn = block_n + r;
                sB[r][c] = (gn < num_experts && gk < hidden_dim)
                               ? gate_w_f16[(int64_t)gn * hidden_dim + gk]
                               : __float2half(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(a_frag[i], &sA[warp_m + i * 16][ks], BK_PAD);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::load_matrix_sync(b_frag[j], &sB[warp_n + j * 16][ks], BK_PAD);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(&sC[warp_m + i * 16][warp_n + j * 16], acc[i][j], BN, wmma::mem_row_major);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < BM * BN; idx += 128) {
        int r = idx >> 6;
        int c = idx & 63;
        int gm = block_m + r;
        int gn = block_n + c;
        if (gm < rows && gn < num_experts) {
            out_logits[(int64_t)gm * num_experts + gn] = sC[r][c];
        }
    }
}

__global__ void moe_topk_f32_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    const half* __restrict__ shared_gate_w_f16,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t norm_topk_prob,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    extern __shared__ float smem[];
    float* sh_logits = smem;                      // [num_experts]
    float* sh_red = sh_logits + num_experts;      // [32]
    float* sh_x = sh_red + 32;                    // [hidden_dim] when hidden_dim <= 8192

    int row = (int)blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;
    const half* h_row = hidden_f16 + (int64_t)row * hidden_dim;
    bool use_smem_x = (hidden_dim <= 8192);

    if (use_smem_x) {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            sh_x[d] = __half2float(h_row[d]);
        }
        __syncthreads();
    }

    // 1. FP32 dot product for every expert (matches router_dtype=float)
    bool vec2_w = ((hidden_dim & 1) == 0) &&
                  ((reinterpret_cast<uintptr_t>(gate_w_f16) & 3) == 0) &&
                  (use_smem_x || ((reinterpret_cast<uintptr_t>(h_row) & 3) == 0));
    int half_d = hidden_dim >> 1;

    for (int e = warp; e < num_experts; e += num_warps) {
        const half* w_row = gate_w_f16 + (int64_t)e * hidden_dim;
        float dot = 0.0f;
        if (vec2_w) {
            const half2* w2 = reinterpret_cast<const half2*>(w_row);
            if (use_smem_x) {
                const float2* x2 = reinterpret_cast<const float2*>(sh_x);
                for (int c = lane; c < half_d; c += 32) {
                    float2 xf = x2[c];
                    float2 wf = __half22float2(w2[c]);
                    dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
                }
            } else {
                const half2* x2 = reinterpret_cast<const half2*>(h_row);
                for (int c = lane; c < half_d; c += 32) {
                    float2 xf = __half22float2(x2[c]);
                    float2 wf = __half22float2(w2[c]);
                    dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
                }
            }
        } else {
            for (int d = lane; d < hidden_dim; d += 32) {
                float xv = use_smem_x ? sh_x[d] : __half2float(h_row[d]);
                dot = fmaf(xv, __half2float(w_row[d]), dot);
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        }
        if (lane == 0) {
            sh_logits[e] = dot;
        }
    }

    // Optional shared_expert_gate sigmoid(hidden @ shared_gate_w)
    if ((out_shared_gate || append_shared) && shared_gate_w_f16) {
        float sg_dot = 0.0f;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float xv = use_smem_x ? sh_x[d] : __half2float(h_row[d]);
            sg_dot = fmaf(xv, __half2float(shared_gate_w_f16[d]), sg_dot);
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sg_dot += __shfl_xor_sync(0xFFFFFFFFu, sg_dot, m);
        }
        if (lane == 0) sh_red[warp] = sg_dot;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < num_warps) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
            }
            if (lane == 0) {
                float sg_val = 1.0f / (1.0f + expf(-tot));
                sh_red[0] = sg_val;
                if (out_shared_gate) {
                    out_shared_gate[row] = sg_val;
                }
            }
        }
    }
    __syncthreads();

    // 2. Top-k selection + softmax over selected top-k logits in warp 0
    if (warp == 0) {
        float max_l = -1e30f;
        for (int e = lane; e < num_experts; e += 32) {
            max_l = fmaxf(max_l, sh_logits[e]);
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, m));
        }

        float sum_all_e = 0.0f;
        if (!norm_topk_prob) {
            for (int e = lane; e < num_experts; e += 32) {
                sum_all_e += expf(sh_logits[e] - max_l);
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                sum_all_e += __shfl_xor_sync(0xFFFFFFFFu, sum_all_e, m);
            }
        }

        int32_t* ids_out = out_expert_ids + (int64_t)row * out_stride;
        float* wts_out = out_weights + (int64_t)row * out_stride;

        for (int k = 0; k < top_k; ++k) {
            float best_val = -1e30f;
            int best_idx = -1;
            for (int e = lane; e < num_experts; e += 32) {
                float val = sh_logits[e];
                if (val > best_val || (val == best_val && (best_idx < 0 || e < best_idx))) {
                    best_val = val;
                    best_idx = e;
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float other_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
                int other_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
                if (other_val > best_val || (other_val == best_val && other_idx >= 0 && (best_idx < 0 || other_idx < best_idx))) {
                    best_val = other_val;
                    best_idx = other_idx;
                }
            }
            if (lane == 0) {
                ids_out[k] = best_idx;
                wts_out[k] = best_val;
                if (best_idx >= 0) sh_logits[best_idx] = -1e30f;
            }
            __syncwarp();
        }

        if (lane == 0) {
            float sum_e = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float ev = (ids_out[k] >= 0) ? expf(wts_out[k] - max_l) : 0.0f;
                wts_out[k] = ev;
                sum_e += ev;
            }
            float denom = norm_topk_prob ? sum_e : sum_all_e;
            float inv_sum = 1.0f / (denom + 1e-20f);
            float tot_w = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float w = wts_out[k] * inv_sum;
                wts_out[k] = w;
                tot_w += w;
            }
            moe_apply_conf_prune(ids_out, wts_out, top_k, tot_w, conf_prune_thresh, lda_enabled);
            if (append_shared) {
                if (shared_gate_w_f16) {
                    ids_out[top_k] = num_experts;
                    wts_out[top_k] = sh_red[0];
                } else {
                    ids_out[top_k] = -1;
                    wts_out[top_k] = 0.0f;
                }
            }
        }
    }
}

static es_status_t moe_topk_dispatch(
    const void* hidden_f16, const void* gate_w_f16, int32_t* out_expert_ids,
    float* out_weights, float* out_shared_gate, const void* shared_gate_w_f16,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t append_shared, int32_t norm_topk_prob,
    float conf_prune_thresh, cudaStream_t cu_stream)
{
    if (!hidden_f16 || !gate_w_f16 || !out_expert_ids || !out_weights ||
        hidden_dim <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    int32_t out_stride = append_shared ? (top_k + 1) : top_k;
    bool has_shared = (shared_gate_w_f16 != nullptr) && (out_shared_gate != nullptr || append_shared != 0);
    const int32_t lda_enabled = g_moe_lda_enabled.load(std::memory_order_relaxed);

    if (rows <= kRouterMaxFusedRows && num_experts <= kRouterMaxExperts && top_k <= kRouterFastMaxTopK) {
        int32_t total_warps = num_experts + (has_shared ? 1 : 0);
        // For multi-row decode (rows >= 2) with E <= 512, 1 warp/CTA with split_k=1 gives
        // 513 CTAs (saturates all SMs), zero block barriers (PDL warp trigger), and halves partial traffic.
        const bool use_1w_sk1 = (rows >= 2) && (total_warps >= 256) && (total_warps <= 513);
        int32_t split_k = use_1w_sk1
            ? 1
            : ((hidden_dim >= 2048 && (hidden_dim & 7) == 0 && total_warps <= 513) ? 2 : 1);
        const half* sg_w = has_shared ? (const half*)shared_gate_w_f16 : nullptr;
        const int32_t hs = has_shared ? 1 : 0;
        auto launch_v2 = [&](auto kfn, dim3 g, unsigned int b) {
            return es_internal::launch_kernel_pdl(kfn, g, dim3(b, 1u, 1u), 0, cu_stream,
                (const half*)hidden_f16, (const half*)gate_w_f16, sg_w, rows, hidden_dim, num_experts, hs, split_k);
        };
        cudaError_t err = cudaSuccess;
        if (use_1w_sk1) {
            dim3 g((unsigned int)total_warps, 1u, 1u);
            err = (rows <= 4) ? launch_v2(moe_router_gemv_splitk_v2_kernel<4, 1>, g, 32u)
                : (rows <= 8) ? launch_v2(moe_router_gemv_splitk_v2_kernel<8, 1>, g, 32u)
                : launch_v2(moe_router_gemv_splitk_v2_kernel<16, 1>, g, 32u);
        } else {
            dim3 g((unsigned int)((total_warps + 1) / 2), (unsigned)split_k, 1u);
            err = (rows == 1) ? launch_v2(moe_router_gemv_splitk_v2_kernel<1, 2>, g, 64u)
                : (rows <= 4) ? launch_v2(moe_router_gemv_splitk_v2_kernel<4, 2>, g, 64u)
                : (rows <= 8) ? launch_v2(moe_router_gemv_splitk_v2_kernel<8, 2>, g, 64u)
                : launch_v2(moe_router_gemv_splitk_v2_kernel<16, 2>, g, 64u);
        }
        if (err != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        err = es_internal::launch_kernel_pdl(
            moe_topk_select_warp_splitk_f32_kernel, dim3((unsigned)rows, 1, 1), dim3(32, 1, 1), 0, cu_stream,
            out_expert_ids, out_weights, out_shared_gate,
            rows, num_experts, top_k, out_stride,
            append_shared, has_shared ? 1 : 0, norm_topk_prob,
            conf_prune_thresh, lda_enabled, split_k);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    if (num_experts <= kRouterMaxExperts) {
        int64_t need_elems = (int64_t)rows * (int64_t)num_experts;
        float* d_logits = moe_get_dynamic_logits(need_elems, cu_stream);
        int64_t logits_cap = need_elems;
        if (!d_logits) {
            if (cudaGetSymbolAddress((void**)&d_logits, g_moe_router_logits) != cudaSuccess || !d_logits) {
                return ES_ERR_CUDA;
            }
            logits_cap = kRouterScratchElems;
        }
        float* d_sg_scratch = nullptr;
        if (has_shared && !out_shared_gate) {
            if (cudaGetSymbolAddress((void**)&d_sg_scratch, g_moe_shared_gate_scratch) != cudaSuccess || !d_sg_scratch) {
                return ES_ERR_CUDA;
            }
        }
        int32_t max_chunk_rows = (int32_t)(logits_cap / num_experts);
        if (has_shared && !out_shared_gate && max_chunk_rows > kRouterSharedScratchRows) {
            max_chunk_rows = kRouterSharedScratchRows;
        }
        if (max_chunk_rows < 1) max_chunk_rows = 1;

        const size_t topk_smem = (num_experts > 512) ? ((size_t)4 * (size_t)num_experts * sizeof(float)) : 0;

        for (int32_t row0 = 0; row0 < rows; row0 += max_chunk_rows) {
            int32_t chunk_rows = rows - row0;
            if (chunk_rows > max_chunk_rows) chunk_rows = max_chunk_rows;

            const half* h_ptr = (const half*)hidden_f16 + (int64_t)row0 * hidden_dim;
            int32_t* ids_ptr = out_expert_ids + (int64_t)row0 * out_stride;
            float* wts_ptr = out_weights + (int64_t)row0 * out_stride;
            float* sg_ptr = has_shared ? (out_shared_gate ? (out_shared_gate + row0) : d_sg_scratch) : nullptr;

            if (chunk_rows >= 16) {
                bool gemm_done = false;
                {
                    MoeCublasState& cst_state = moe_cublas_state();
                    std::lock_guard<std::mutex> lock(cst_state.mu);
                    cublasHandle_t cublas_h = moe_ensure_cublas_locked(cst_state, cu_stream);
                    if (cublas_h != nullptr) {
                        const float alpha = 1.0f;
                        const float beta = 0.0f;
                        cublasStatus_t cst = cublasGemmEx(
                            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            num_experts, chunk_rows, hidden_dim,
                            &alpha,
                            gate_w_f16, CUDA_R_16F, hidden_dim,
                            h_ptr, CUDA_R_16F, hidden_dim,
                            &beta,
                            d_logits, CUDA_R_32F, num_experts,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        gemm_done = (cst == CUBLAS_STATUS_SUCCESS);
                    }
                }
                if (!gemm_done) {
                    dim3 grid((unsigned)((num_experts + 63) / 64), (unsigned)((chunk_rows + 63) / 64), 1);
                    if (es_internal::launch_kernel_pdl(
                            moe_router_gemm_wmma_kernel, grid, dim3(128, 1, 1), 0, cu_stream,
                            h_ptr, (const half*)gate_w_f16, d_logits,
                            chunk_rows, hidden_dim, num_experts) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                }
                if (has_shared) {
                    unsigned sg_grid = (unsigned)((chunk_rows + 3) / 4);
                    if (es_internal::launch_kernel_pdl(
                            moe_shared_gate_f16_kernel, dim3(sg_grid, 1, 1), dim3(128, 1, 1), 0, cu_stream,
                            h_ptr, (const half*)shared_gate_w_f16, sg_ptr,
                            chunk_rows, hidden_dim) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                }
            } else {
                int32_t total_warps = num_experts + (has_shared ? 1 : 0);
                dim3 grid((unsigned)((total_warps + 3) / 4), (unsigned)chunk_rows, 1);
                if (es_internal::launch_kernel_pdl(
                        moe_router_gemv_f16_kernel, grid, dim3(128, 1, 1), 0, cu_stream,
                        h_ptr, (const half*)gate_w_f16, d_logits,
                        sg_ptr, has_shared ? (const half*)shared_gate_w_f16 : nullptr,
                        hidden_dim, num_experts) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            }

            unsigned topk_grid = (unsigned)((chunk_rows + 3) / 4);
            if (es_internal::launch_kernel_pdl(
                    moe_topk_select_warp_f32_kernel, dim3(topk_grid, 1, 1), dim3(128, 1, 1), topk_smem, cu_stream,
                    (const float*)d_logits, ids_ptr, wts_ptr,
                    (const float*)sg_ptr, chunk_rows,
                    num_experts, top_k, out_stride, append_shared,
                    has_shared ? 1 : 0, norm_topk_prob,
                    conf_prune_thresh, lda_enabled) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        return ES_OK;
    }

    int threads = 512;
    size_t smem = (size_t)(num_experts + 32 + (hidden_dim <= 8192 ? hidden_dim : 0)) * sizeof(float);
    if (smem > 48000) {
        cudaFuncSetAttribute(moe_topk_f32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    if (es_internal::launch_kernel_pdl(
            moe_topk_f32_kernel, dim3((unsigned)rows, 1, 1), dim3((unsigned)threads, 1, 1), smem, cu_stream,
            (const half*)hidden_f16, (const half*)gate_w_f16, out_expert_ids, out_weights,
            out_shared_gate, (const half*)shared_gate_w_f16,
            hidden_dim, num_experts, top_k, out_stride, append_shared, norm_topk_prob,
            conf_prune_thresh, lda_enabled) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

// 1-CTA PDL-chained MoE-Spec expert budgeting (arXiv:2602.16052).
// Operates in-place on [rows, stride] expert_ids / expert_weights:
// - Pins all top_k routed experts of row 0 (preserves root token exactness).
// - Never touches folded shared expert slots (k >= top_k or eid == num_experts).
// - Accumulates total routing weight per expert across rows 0..rows-1 and keeps
//   pinned row-0 experts + highest-weight remaining experts up to budget_b unique
//   routed experts total.
// - Drops pruned slots to (eid = -1, weight = 0.0f) and renormalizes surviving
//   routed weights per row to preserve each row's original routed weight sum.
__global__ __launch_bounds__(256) void moe_spec_budget_f32_kernel(
    int32_t* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    int32_t rows,
    int32_t stride,
    int32_t top_k,
    int32_t num_experts,
    int32_t budget_b)
{
    es_internal::es_pdl_wait();

    extern __shared__ float sh_raw[];
    float* sh_score = sh_raw;
    uint8_t* sh_keep = reinterpret_cast<uint8_t*>(sh_score + num_experts);

    __shared__ float sh_warp_val[8];
    __shared__ int32_t sh_warp_idx[8];
    __shared__ int32_t sh_pinned_cnt;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < num_experts; e += 256) {
        sh_score[e] = 0.0f;
        sh_keep[e] = 0u;
    }
    if (tid == 0) {
        sh_pinned_cnt = 0;
    }
    __syncthreads();

    // Pin all routed experts of row 0.
    if (tid == 0) {
        int32_t pinned = 0;
        for (int k = 0; k < top_k; ++k) {
            int32_t eid = expert_ids[k];
            if (eid >= 0 && eid < num_experts && sh_keep[eid] == 0u) {
                sh_keep[eid] = 2u;
                ++pinned;
            }
        }
        sh_pinned_cnt = pinned;
    }

    // Accumulate total weight per routed expert across rows 0..rows-1.
    const int total_slots = rows * top_k;
    for (int idx = tid; idx < total_slots; idx += 256) {
        int r = idx / top_k;
        int k = idx - r * top_k;
        int64_t off = (int64_t)r * stride + k;
        int32_t eid = expert_ids[off];
        float w = expert_weights[off];
        if (eid >= 0 && eid < num_experts && w > 0.0f) {
            atomicAdd(&sh_score[eid], w);
        }
    }
    __syncthreads();

    // Greedily keep top remaining non-pinned routed experts up to budget_b.
    const int32_t remaining = (budget_b > sh_pinned_cnt) ? (budget_b - sh_pinned_cnt) : 0;
    for (int iter = 0; iter < remaining; ++iter) {
        float best_val = 0.0f;
        int32_t best_idx = -1;
        for (int e = tid; e < num_experts; e += 256) {
            if (sh_keep[e] == 0u) {
                float sc = sh_score[e];
                if (sc > best_val || (sc > 0.0f && sc == best_val && (best_idx < 0 || e < best_idx))) {
                    best_val = sc;
                    best_idx = e;
                }
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
            if (oi >= 0 && (best_idx < 0 || ov > best_val || (ov == best_val && oi < best_idx))) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp] = best_val;
            sh_warp_idx[warp] = best_idx;
        }
        __syncthreads();

        if (warp == 0) {
            float gv = (lane < 8) ? sh_warp_val[lane] : 0.0f;
            int32_t gi = (lane < 8) ? sh_warp_idx[lane] : -1;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
                if (oi >= 0 && (gi < 0 || ov > gv || (ov == gv && oi < gi))) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0) {
                if (gi >= 0) {
                    sh_keep[gi] = 1u;
                }
                sh_warp_idx[0] = gi;
            }
        }
        __syncthreads();
        if (sh_warp_idx[0] < 0) {
            break;
        }
    }

    // Prune dropped routed experts on rows 1..rows-1 and renormalize surviving weights.
    for (int r = 1 + tid; r < rows; r += 256) {
        int32_t* r_ids = expert_ids + (int64_t)r * stride;
        float* r_wts = expert_weights + (int64_t)r * stride;
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int32_t eid = r_ids[k];
            float w = r_wts[k];
            if (eid >= 0 && eid < num_experts) {
                orig_sum += w;
                if (sh_keep[eid] != 0u) {
                    kept_sum += w;
                } else {
                    r_ids[k] = -1;
                    r_wts[k] = 0.0f;
                }
            }
        }
        if (kept_sum > 0.0f && orig_sum > 0.0f && kept_sum != orig_sum) {
            float scale = orig_sum / kept_sum;
            for (int k = 0; k < top_k; ++k) {
                int32_t eid = r_ids[k];
                if (eid >= 0 && eid < num_experts) {
                    r_wts[k] *= scale;
                }
            }
        }
    }

    es_internal::es_pdl_trigger();
}

}  // namespace

extern "C" {

void es_set_moe_lda_enabled(int en) {
    g_moe_lda_enabled.store(en ? 1 : 0, std::memory_order_relaxed);
}

int es_get_moe_lda_enabled(void) {
    return g_moe_lda_enabled.load(std::memory_order_relaxed);
}

es_status_t es_moe_spec_budget_f32(
    int32_t* expert_ids, float* expert_weights, int32_t rows, int32_t stride,
    int32_t top_k, int32_t num_experts, int32_t budget_b, es_stream_t stream)
{
    if (!expert_ids || !expert_weights || rows < 0 || stride <= 0 ||
        top_k <= 0 || top_k > stride || num_experts <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 1 || budget_b <= 0 || budget_b >= num_experts) return ES_OK;
    const size_t smem_bytes = (size_t)num_experts * (sizeof(float) + sizeof(uint8_t));
    if (smem_bytes > 48000u) return ES_ERR_UNSUPPORTED;
    cudaError_t err = es_internal::launch_kernel_pdl(
        moe_spec_budget_f32_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), smem_bytes,
        (cudaStream_t)stream, expert_ids, expert_weights, rows, stride, top_k, num_experts, budget_b);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_topk_f32(
    const void* hidden_f16, const void* gate_w_f16, int32_t* out_expert_ids,
    float* out_weights, float* out_shared_gate, const void* shared_gate_w_f16,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    float conf_prune_thresh, es_stream_t stream)
{
    return moe_topk_dispatch(hidden_f16, gate_w_f16, out_expert_ids, out_weights,
        out_shared_gate, shared_gate_w_f16, rows, hidden_dim, num_experts, top_k,
        0, 1, conf_prune_thresh, (cudaStream_t)stream);
}

es_status_t es_moe_topk_with_shared_f32(
    const void* hidden_f16, const void* router_w_f16, const void* shared_gate_w_f16,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t norm_topk_prob, void* stream)
{
    return moe_topk_dispatch(hidden_f16, router_w_f16, out_expert_ids, out_weights,
        out_shared_gate, shared_gate_w_f16, rows, hidden_dim, num_experts, top_k,
        1, norm_topk_prob, 0.0f, (cudaStream_t)stream);
}

}  // extern "C"
