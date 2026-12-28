// NemoChonk 4b/6b Extensions — kernels/cuda/nemochonk/nc_gemv_4b6b_ext.cu.
// 1. Rank #3: Certified exact bit-plane pruned LM-head (rows=1..16, num_planes in {4,6},
//    greedy argmax & top-K <= 64, lossless tight interval B&B, full-read fallback).
// 2. Fused QKV+Gate multi-output decode GEMV (1 shared input FWHT-128 + 1 launch covering
//    Q, K, V, Gate for GDP layers; early-prefetch PDL + hoisted kSFix + double-buffered tile).

#include "es_kernels/nemochonk.h"
#include "common/es_l2_hint.cuh"
#include "common/es_pdl.cuh"
#include "common/es_stream_scratch.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <limits.h>
#include <mutex>
#include <stdint.h>

namespace {

constexpr float   kExtInvSqrt128      = 0.08838834764831843f;
constexpr float   kExtSFix            = 4.0f * 887.0f / 131072.0f;
constexpr float   kSoftcapSafeRatio   = 8.3f;

constexpr int32_t kPruneMaxRows       = 16;
constexpr int32_t kPruneMaxCtas       = 64;
constexpr int32_t kPruneMaxTopK       = 64;
constexpr int32_t kPruneMaxKDim       = 16384;
constexpr int32_t kQkvgMaxRows        = 8;

constexpr int32_t kPruneRowBlkStride  = kPruneMaxCtas * kPruneMaxTopK;

struct NcLmPruneScratch {
    float*   blk_lb   = nullptr;
    float*   blk_vals = nullptr;
    int32_t* blk_ids  = nullptr;
    float*   tau      = nullptr;
    int32_t* surv     = nullptr;
};

static bool get_nc_lm_prune_scratch(cudaStream_t stream, NcLmPruneScratch* out) {
    *out = {};
    constexpr size_t kArrBytes = (size_t)kPruneMaxRows * (size_t)kPruneRowBlkStride * sizeof(float);
    constexpr size_t kOffLb = 0;
    constexpr size_t kOffVals = kOffLb + kArrBytes;
    constexpr size_t kOffIds = kOffVals + kArrBytes;
    constexpr size_t kOffTau = kOffIds + kArrBytes;
    constexpr size_t kOffSurv = kOffTau + (size_t)kPruneMaxRows * sizeof(float);
    constexpr size_t kTotalBytes = kOffSurv + (size_t)kPruneMaxRows * sizeof(int32_t);
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    uint8_t* base = es_internal::es_get_stream_buf_slot<uint8_t>(
        s_slots, s_retired, s_mu, nullptr, 0, kTotalBytes, true, stream);
    if (!base) {
        fprintf(stderr, "[nc_gemv_4b6b_ext] lm prune stream scratch unavailable\n");
        return false;
    }
    NcLmPruneScratch sc{};
    sc.blk_lb   = reinterpret_cast<float*>(base + kOffLb);
    sc.blk_vals = reinterpret_cast<float*>(base + kOffVals);
    sc.blk_ids  = reinterpret_cast<int32_t*>(base + kOffIds);
    sc.tau      = reinterpret_cast<float*>(base + kOffTau);
    sc.surv     = reinterpret_cast<int32_t*>(base + kOffSurv);
    *out = sc;
    return true;
}

__device__ __forceinline__ uint32_t ext_unpack_4bits_to_s8x4(uint32_t w, int shift) {
    return (((w >> shift) & 0xFu) * 0x00204081u) & 0x01010101u;
}

__device__ __forceinline__ int32_t ext_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
    return __dp4a((int32_t)a, (int32_t)b, c);
}

__device__ __forceinline__ float ext_apply_softcap(float z, float softcap) {
    return (softcap > 0.0f) ? (softcap * tanhf(z / softcap)) : z;
}

// ============================================================================
// Rank #3: Certified Exact Bit-Plane Pruned LM-Head (rows=1..16, P in {4, 6})
// ============================================================================
// Exact decomposition for P-bit unsigned plane value u = sum_{p=0}^{P-1} 2^p b_p:
//   q = u - 2^(P-1) = (2^(P-1) b_{P-1} + 2^(P-2) b_{P-2} - 2^(P-1)) + r,
//   where r = sum_{p=0}^{P-3} 2^p b_p in [0, R_max] with R_max = 2^(P-2) - 1.
// Thus R_max * sum_{x<0} x <= sum_k r_k x_k <= R_max * sum_{x>0} x (exact box bound).
// Combined with rigorous delta_x rounding margin and signed row_scale handling,
// every true logit satisfies lb <= z <= ub, guaranteeing 0 missed top-K winners.

template <int PLANES>
__global__ __launch_bounds__(128)
void nc_lm_screen_hi2_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_planes,
    const half* __restrict__ row_scales_f16,
    float* __restrict__ out_logits,
    float* __restrict__ blk_lb,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t top_k)
{
    static_assert(PLANES == 4 || PLANES == 6, "PLANES must be 4 or 6");
    constexpr int32_t kHalfBias = 1 << (PLANES - 1);
    constexpr int32_t kQtrBias  = 1 << (PLANES - 2);
    constexpr int32_t kRMax     = kQtrBias - 1;

    extern __shared__ uint8_t smem_raw[];
    int8_t* sh_qhi = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* sh_qlo = sh_qhi + k_dim;
    float*  sh_red = reinterpret_cast<float*>(smem_raw + ((2 * k_dim + 15) & ~15));
    float*  sh_lb  = sh_red + 128;

    const int tid = (int)threadIdx.x;
    const int row_m = (int)blockIdx.y;
    const half* __restrict__ x_row = x_f16 + (size_t)row_m * (size_t)k_dim;
    float* __restrict__ out_row = out_logits + (size_t)row_m * (size_t)vocab_size;

    // 1. amax across k_dim.
    float local_amax = 0.0f;
    for (int k = tid; k < k_dim; k += 128) {
        local_amax = fmaxf(local_amax, fabsf(__half2float(x_row[k])));
    }
    sh_red[tid] = local_amax;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sh_red[tid] = fmaxf(sh_red[tid], sh_red[tid + s]);
        __syncthreads();
    }
    const float amax = sh_red[0];
    const float delta_x = (amax > 0.0f) ? (amax / 16128.0f) : 0.0f;
    const float inv_delta = (delta_x > 0.0f) ? (1.0f / delta_x) : 0.0f;

    // 2. Quantize x into exact 14-bit signed split q = 128 * q_hi + q_lo and compute S+, S-, sum_q, sum_|x|.
    float local_sum_q = 0.0f;
    float local_pos_x = 0.0f;
    float local_neg_x = 0.0f;
    for (int k = tid; k < k_dim; k += 128) {
        const float xf = __half2float(x_row[k]);
        int32_t q = (int32_t)rintf(xf * inv_delta);
        if (q > 16128) q = 16128;
        if (q < -16128) q = -16128;
        const int32_t q_hi = q >> 7;
        const int32_t q_lo = q - (q_hi << 7);
        sh_qhi[k] = (int8_t)q_hi;
        sh_qlo[k] = (int8_t)q_lo;
        local_sum_q += (float)q;
        if (xf > 0.0f) local_pos_x += xf;
        else local_neg_x += xf;
    }

    auto block_reduce_sum = [&](float val) -> float {
        sh_red[tid] = val;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) sh_red[tid] += sh_red[tid + s];
            __syncthreads();
        }
        const float out = sh_red[0];
        __syncthreads();
        return out;
    };

    const float sum_q = block_reduce_sum(local_sum_q);
    const float sum_pos_x = block_reduce_sum(local_pos_x);
    const float sum_neg_x = block_reduce_sum(local_neg_x);
    const float sum_abs_x = sum_pos_x - sum_neg_x;

    if (tid < top_k) {
        sh_lb[tid] = -1e30f;
    }
    __syncthreads();

    const int32_t k_words = k_dim >> 5;
    const size_t plane_stride = (size_t)vocab_size * (size_t)k_words;
    const uint32_t* __restrict__ p_hi  = w_planes;
    const uint32_t* __restrict__ p_mid = w_planes + plane_stride;

    const float r_lo_shift = (float)kRMax * sum_neg_x;
    const float r_hi_shift = (float)kRMax * sum_pos_x;
    const float quant_margin_base =
        0.5f * delta_x * (float)kHalfBias * (float)k_dim +
        1e-3f * (float)(kHalfBias + kRMax) * sum_abs_x;

    const int32_t stride = (int32_t)gridDim.x * 128;
    for (int32_t base = (int32_t)blockIdx.x * 128; base < vocab_size; base += stride) {
        const int32_t v = base + tid;
        float lb = -1e30f;
        if (v < vocab_size) {
            const size_t off = (size_t)v * (size_t)k_words;
            int32_t d_hi_h = 0, d_hi_l = 0;
            int32_t d_md_h = 0, d_md_l = 0;
            for (int32_t kw = 0; kw < k_words; ++kw) {
                const uint32_t whi = __ldg(p_hi + off + kw);
                const uint32_t wmd = __ldg(p_mid + off + kw);
                const int32_t kb = kw << 5;
                #pragma unroll
                for (int s = 0; s < 32; s += 4) {
                    const uint32_t qh4 = *reinterpret_cast<const uint32_t*>(sh_qhi + kb + s);
                    const uint32_t ql4 = *reinterpret_cast<const uint32_t*>(sh_qlo + kb + s);
                    const uint32_t bh = ext_unpack_4bits_to_s8x4(whi, s);
                    const uint32_t bm = ext_unpack_4bits_to_s8x4(wmd, s);
                    d_hi_h = ext_dp4a_s8(bh, qh4, d_hi_h);
                    d_hi_l = ext_dp4a_s8(bh, ql4, d_hi_l);
                    d_md_h = ext_dp4a_s8(bm, qh4, d_md_h);
                    d_md_l = ext_dp4a_s8(bm, ql4, d_md_l);
                }
            }
            const float dot_hi = 128.0f * (float)d_hi_h + (float)d_hi_l;
            const float dot_md = 128.0f * (float)d_md_h + (float)d_md_l;
            const float d_hi_f = delta_x * (
                (float)kHalfBias * dot_hi +
                (float)kQtrBias * dot_md -
                (float)kHalfBias * sum_q);
            const float lo_raw = d_hi_f + r_lo_shift;
            const float hi_raw = d_hi_f + r_hi_shift;
            const float alpha = __half2float(__ldg(row_scales_f16 + v));
            const float a_abs = fabsf(alpha);
            const float margin = a_abs * quant_margin_base + 1e-3f;
            float ub;
            if (alpha >= 0.0f) {
                lb = alpha * lo_raw - margin;
                ub = alpha * hi_raw + margin;
            } else {
                lb = alpha * hi_raw - margin;
                ub = alpha * lo_raw + margin;
            }
            out_row[v] = ub;
        }
        sh_red[tid] = lb;
        __syncthreads();

        if (tid == 0) {
            for (int i = 0; i < 128; ++i) {
                const float c = sh_red[i];
                if (c > sh_lb[top_k - 1]) {
                    int pos = top_k - 1;
                    while (pos > 0 && c > sh_lb[pos - 1]) {
                        sh_lb[pos] = sh_lb[pos - 1];
                        --pos;
                    }
                    sh_lb[pos] = c;
                }
            }
        }
        __syncthreads();
    }

    if (tid < top_k) {
        blk_lb[(size_t)row_m * (size_t)kPruneRowBlkStride + (size_t)blockIdx.x * kPruneMaxTopK + tid] = sh_lb[tid];
    }
}

__global__ __launch_bounds__(32)
void nc_lm_reduce_tau_kernel(
    const float* __restrict__ blk_lb,
    float* __restrict__ tau_buf,
    int32_t* __restrict__ surv_buf,
    int32_t num_ctas,
    int32_t top_k,
    float softcap)
{
    const int lane = (int)threadIdx.x;
    const int row_m = (int)blockIdx.x;
    const float* row_lb = blk_lb + (size_t)row_m * (size_t)kPruneRowBlkStride;
    const int total = num_ctas * top_k;

    __shared__ uint8_t sh_used[kPruneMaxCtas * kPruneMaxTopK];
    for (int idx = lane; idx < num_ctas * kPruneMaxTopK; idx += 32) {
        sh_used[idx] = 0u;
    }
    __syncwarp();

    float tau = -1e30f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int best_flat = -1;
        for (int idx = lane; idx < total; idx += 32) {
            const int b = idx / top_k;
            const int i = idx - b * top_k;
            const int flat = b * kPruneMaxTopK + i;
            if (sh_used[flat]) continue;
            const float v = row_lb[flat];
            if (v > best_v || (v == best_v && (best_flat < 0 || flat < best_flat))) {
                best_v = v;
                best_flat = flat;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int of = __shfl_xor_sync(0xFFFFFFFFu, best_flat, off);
            if (ov > best_v || (ov == best_v && of >= 0 && (best_flat < 0 || of < best_flat))) {
                best_v = ov;
                best_flat = of;
            }
        }
        if (lane == 0 && best_flat >= 0) {
            sh_used[best_flat] = 1u;
            tau = best_v;
        }
        __syncwarp();
    }

    if (lane == 0) {
        if (softcap > 0.0f) {
            const float safe_cap = kSoftcapSafeRatio * softcap;
            if (tau > safe_cap) tau = safe_cap;
        }
        tau_buf[row_m] = tau;
        surv_buf[row_m] = 0;
    }
}

template <int PLANES, bool FALLBACK_FULL>
__global__ __launch_bounds__(128)
void nc_lm_eval_survivors_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_planes,
    const half* __restrict__ row_scales_f16,
    float* __restrict__ out_logits,
    const float* __restrict__ tau_buf,
    int32_t* __restrict__ surv_buf,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t top_k,
    float softcap)
{
    static_assert(PLANES == 4 || PLANES == 6, "PLANES must be 4 or 6");
    constexpr int32_t kHalfBias = 1 << (PLANES - 1);

    __shared__ float   sh_vals[kPruneMaxTopK];
    __shared__ int32_t sh_ids[kPruneMaxTopK];
    __shared__ float   sh_row_val[128];
    __shared__ int32_t sh_row_id[128];

    const int tid = (int)threadIdx.x;
    const int row_m = (int)blockIdx.y;
    const half* __restrict__ x_row = x_f16 + (size_t)row_m * (size_t)k_dim;
    float* __restrict__ out_row = out_logits + (size_t)row_m * (size_t)vocab_size;

    if (tid < top_k) {
        sh_vals[tid] = -1e30f;
        sh_ids[tid] = -1;
    }
    __syncthreads();

    if constexpr (FALLBACK_FULL) {
        if (blockIdx.x == 0 && tid == 0) {
            atomicExch(&surv_buf[row_m], vocab_size);
        }
    }

    const float tau = FALLBACK_FULL ? -INFINITY : tau_buf[row_m];
    const int32_t k_words = k_dim >> 5;
    const size_t plane_stride = (size_t)vocab_size * (size_t)k_words;

    const int32_t stride = (int32_t)gridDim.x * 128;
    for (int32_t base = (int32_t)blockIdx.x * 128; base < vocab_size; base += stride) {
        const int32_t v = base + tid;
        float val = -INFINITY;
        int32_t vid = -1;

        if (v < vocab_size) {
            const bool keep = FALLBACK_FULL || (out_row[v] >= tau);
            if (keep) {
                if constexpr (!FALLBACK_FULL) {
                    atomicAdd(&surv_buf[row_m], 1);
                }
                const size_t off = (size_t)v * (size_t)k_words;
                float acc = 0.0f;
                for (int32_t kw = 0; kw < k_words; ++kw) {
                    uint32_t wp[PLANES];
                    #pragma unroll
                    for (int p = 0; p < PLANES; ++p) {
                        wp[p] = __ldg(w_planes + (size_t)p * plane_stride + off + kw);
                    }
                    const int32_t kb = kw << 5;
                    #pragma unroll 4
                    for (int b = 0; b < 32; ++b) {
                        int32_t u = 0;
                        #pragma unroll
                        for (int p = 0; p < PLANES; ++p) {
                            u = (u << 1) | (int32_t)((wp[p] >> b) & 1u);
                        }
                        acc = fmaf((float)(u - kHalfBias), __half2float(__ldg(x_row + kb + b)), acc);
                    }
                }
                const float alpha = __half2float(__ldg(row_scales_f16 + v));
                val = ext_apply_softcap(acc * alpha, softcap);
                out_row[v] = val;
                vid = v;
            } else {
                out_row[v] = -INFINITY;
            }
        }

        sh_row_val[tid] = val;
        sh_row_id[tid] = vid;
        __syncthreads();

        if (tid == 0) {
            for (int i = 0; i < 128; ++i) {
                const int32_t cid = sh_row_id[i];
                if (cid < 0) continue;
                const float cv = sh_row_val[i];
                if (cv > sh_vals[top_k - 1] || (cv == sh_vals[top_k - 1] && cid < sh_ids[top_k - 1])) {
                    int pos = top_k - 1;
                    while (pos > 0 && (cv > sh_vals[pos - 1] || (cv == sh_vals[pos - 1] && cid < sh_ids[pos - 1]))) {
                        sh_vals[pos] = sh_vals[pos - 1];
                        sh_ids[pos] = sh_ids[pos - 1];
                        --pos;
                    }
                    sh_vals[pos] = cv;
                    sh_ids[pos] = cid;
                }
            }
        }
        __syncthreads();
    }

    if (tid < top_k) {
        const size_t base_off = (size_t)row_m * (size_t)kPruneRowBlkStride + (size_t)blockIdx.x * kPruneMaxTopK + tid;
        blk_vals[base_off] = sh_vals[tid];
        blk_ids[base_off]  = sh_ids[tid];
    }
}

__global__ __launch_bounds__(32)
void nc_lm_finalize_topk_kernel(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    const int32_t* __restrict__ surv_buf,
    int32_t num_ctas,
    int32_t top_k,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_vals,
    int32_t* __restrict__ out_survivor_counts)
{
    const int lane = (int)threadIdx.x;
    const int row_m = (int)blockIdx.x;
    const float* row_vals = blk_vals + (size_t)row_m * (size_t)kPruneRowBlkStride;
    const int32_t* row_ids = blk_ids + (size_t)row_m * (size_t)kPruneRowBlkStride;
    int32_t* dst_id = out_topk_ids + (size_t)row_m * (size_t)top_k;
    float* dst_v = out_topk_vals + (size_t)row_m * (size_t)top_k;
    const int total = num_ctas * top_k;

    __shared__ uint8_t sh_used[kPruneMaxCtas * kPruneMaxTopK];
    for (int idx = lane; idx < num_ctas * kPruneMaxTopK; idx += 32) {
        sh_used[idx] = 0u;
    }
    __syncwarp();

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int32_t best_id = -1;
        int best_flat = -1;
        for (int idx = lane; idx < total; idx += 32) {
            const int b = idx / top_k;
            const int i = idx - b * top_k;
            const int flat = b * kPruneMaxTopK + i;
            if (sh_used[flat]) continue;
            const int32_t cid = row_ids[flat];
            if (cid < 0) continue;
            const float cv = row_vals[flat];
            if (cv > best_v || (cv == best_v && (best_id < 0 || cid < best_id))) {
                best_v = cv;
                best_id = cid;
                best_flat = flat;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            const int of = __shfl_xor_sync(0xFFFFFFFFu, best_flat, off);
            if (ov > best_v || (ov == best_v && oid >= 0 && (best_id < 0 || oid < best_id))) {
                best_v = ov;
                best_id = oid;
                best_flat = of;
            }
        }
        if (lane == 0) {
            if (best_flat >= 0) sh_used[best_flat] = 1u;
            dst_v[k] = best_v;
            dst_id[k] = best_id;
        }
        __syncwarp();
    }
    if (lane == 0 && out_survivor_counts != nullptr) {
        out_survivor_counts[row_m] = surv_buf[row_m];
    }
}

template <int PLANES>
static es_status_t launch_lmhead_pruned_typed(
    const half* x,
    const uint32_t* w_planes,
    const half* row_scales,
    float* out_logits,
    int32_t* out_topk_ids,
    float* out_topk_vals,
    int32_t* out_survivor_counts,
    int32_t rows,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t top_k,
    float softcap,
    int32_t want_full_logits,
    cudaStream_t s)
{
    NcLmPruneScratch sc{};
    if (!get_nc_lm_prune_scratch(s, &sc)) return ES_ERR_CUDA;

    const int32_t want_ctas = (vocab_size + 127) / 128;
    const int32_t num_ctas = (want_ctas < kPruneMaxCtas) ? want_ctas : kPruneMaxCtas;
    const size_t smem_bytes =
        (size_t)((2 * k_dim + 15) & ~15) + (128 + kPruneMaxTopK) * sizeof(float);

    const bool use_pruned = (want_full_logits == 0) && (rows <= kPruneMaxRows);
    for (int32_t r0 = 0; r0 < rows; r0 += kPruneMaxRows) {
        const int32_t chunk = (rows - r0 > kPruneMaxRows) ? kPruneMaxRows : (rows - r0);
        const half* x_c = x + (size_t)r0 * (size_t)k_dim;
        float* logits_c = out_logits + (size_t)r0 * (size_t)vocab_size;
        int32_t* ids_c = out_topk_ids + (size_t)r0 * (size_t)top_k;
        float* vals_c = out_topk_vals + (size_t)r0 * (size_t)top_k;
        int32_t* surv_c = out_survivor_counts ? (out_survivor_counts + r0) : nullptr;
        dim3 grid((uint32_t)num_ctas, (uint32_t)chunk, 1u);
        dim3 block(128u, 1u, 1u);

        if (use_pruned) {
            nc_lm_screen_hi2_kernel<PLANES><<<grid, block, smem_bytes, s>>>(
                x_c, w_planes, row_scales, logits_c, sc.blk_lb, vocab_size, k_dim, top_k);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_lm_reduce_tau_kernel<<<(uint32_t)chunk, 32u, 0, s>>>(
                sc.blk_lb, sc.tau, sc.surv, num_ctas, top_k, softcap);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            nc_lm_eval_survivors_kernel<PLANES, false><<<grid, block, 0, s>>>(
                x_c, w_planes, row_scales, logits_c,
                sc.tau, sc.surv, sc.blk_vals, sc.blk_ids,
                vocab_size, k_dim, top_k, softcap);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        } else {
            nc_lm_eval_survivors_kernel<PLANES, true><<<grid, block, 0, s>>>(
                x_c, w_planes, row_scales, logits_c,
                sc.tau, sc.surv, sc.blk_vals, sc.blk_ids,
                vocab_size, k_dim, top_k, softcap);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        }
        nc_lm_finalize_topk_kernel<<<(uint32_t)chunk, 32u, 0, s>>>(
            sc.blk_vals, sc.blk_ids, sc.surv, num_ctas, top_k, ids_c, vals_c, surv_c);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }
    return ES_OK;
}

// ============================================================================
// Fused QKV+Gate Multi-Output Decode GEMV (1 shared FWHT-128 + 1 launch)
// ============================================================================

struct NcQkvgDesc {
    const uint32_t* trellis;
    const half*     svh_f16;
    half*           y_f16;
    int32_t         n_dim;
    int32_t         bpw;
};

struct NcQkvgPack {
    NcQkvgDesc projs[4];
    int32_t    nb_off[4];
    int32_t    total_nb;
};

__device__ __forceinline__ float2 ext_decode_mul24_raw_f32x2(uint32_t x0, uint32_t x1) {
    const uint32_t p0 = (x0 & 0xffffu) * 0x00DCD12Du;
    const uint32_t p1 = (x1 & 0xffffu) * 0x00DCD12Du;
    const int32_t q0 = ((int32_t)__dp4a(p0, 0x01010101u, 0u) - 509) >> 2;
    const int32_t q1 = ((int32_t)__dp4a(p1, 0x01010101u, 0u) - 509) >> 2;
    return make_float2((float)q0, (float)q1);
}

__device__ __forceinline__ void ext_extract_bpw4_words(uint32_t b, uint32_t a, uint32_t w[8]) {
    const uint32_t s = __funnelshift_r(b, a, 20);
    const uint32_t b4 = b >> 4;
    const uint32_t s4 = s >> 4;
    w[7] = __byte_perm(b, 0u, 0x4410u);
    w[6] = __byte_perm(b4, 0u, 0x4410u);
    w[5] = __byte_perm(b, 0u, 0x4421u);
    w[4] = __byte_perm(b4, 0u, 0x4421u);
    w[3] = b >> 16;
    w[2] = __byte_perm(s, 0u, 0x4410u);
    w[1] = __byte_perm(s4, 0u, 0x4410u);
    w[0] = __byte_perm(s, 0u, 0x4421u);
}

__device__ __forceinline__ void ext_fwht128_inreg(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool hi = (lane & s) != 0;
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, s);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, s);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, s);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, s);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    v0 *= kExtInvSqrt128;
    v1 *= kExtInvSqrt128;
    v2 *= kExtInvSqrt128;
    v3 *= kExtInvSqrt128;
}

__global__ __launch_bounds__(128)
void nc_qkvg_had128_once_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ suh_f16,
    half* __restrict__ x_rot_f16,
    int32_t rows,
    int32_t k_dim)
{
    const int kb = (int)blockIdx.x;
    const int warp_id = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int k_off = kb * 128 + lane * 4;
    const bool aligned8 = ((((uintptr_t)x_f16 | (uintptr_t)suh_f16 | (uintptr_t)x_rot_f16) & 7u) == 0u);

    es_internal::es_pdl_wait();

    float s0, s1, s2, s3;
    if (aligned8) {
        const uint2 sq = *reinterpret_cast<const uint2*>(suh_f16 + k_off);
        const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        s0 = sf0.x;
        s1 = sf0.y;
        s2 = sf1.x;
        s3 = sf1.y;
    } else {
        s0 = __half2float(suh_f16[k_off + 0]); s1 = __half2float(suh_f16[k_off + 1]);
        s2 = __half2float(suh_f16[k_off + 2]); s3 = __half2float(suh_f16[k_off + 3]);
    }

    for (int row = (int)blockIdx.y * 4 + warp_id; row < rows; row += (int)gridDim.y * 4) {
        const size_t base = (size_t)row * (size_t)k_dim + (size_t)k_off;
        float v0, v1, v2, v3;
        if (aligned8) {
            const uint2 xq = *reinterpret_cast<const uint2*>(x_f16 + base);
            const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            v0 = xf0.x * s0;
            v1 = xf0.y * s1;
            v2 = xf1.x * s2;
            v3 = xf1.y * s3;
        } else {
            v0 = __half2float(x_f16[base + 0]) * s0; v1 = __half2float(x_f16[base + 1]) * s1;
            v2 = __half2float(x_f16[base + 2]) * s2; v3 = __half2float(x_f16[base + 3]) * s3;
        }
        ext_fwht128_inreg(v0, v1, v2, v3, lane);
        if (aligned8) {
            const half2 h0 = __floats2half2_rn(v0, v1);
            const half2 h1 = __floats2half2_rn(v2, v3);
            uint2 u{*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
            *reinterpret_cast<uint2*>(x_rot_f16 + base) = u;
        } else {
            x_rot_f16[base + 0] = __float2half_rn(v0); x_rot_f16[base + 1] = __float2half_rn(v1);
            x_rot_f16[base + 2] = __float2half_rn(v2); x_rot_f16[base + 3] = __float2half_rn(v3);
        }
    }

    es_internal::es_pdl_trigger();
}

template <int ROWS_TILE>
__device__ __forceinline__ void ext_accum_pair(
    const float* __restrict__ sh_x_cur, int x_off, float2 f0, float2 f1,
    float acc0[ROWS_TILE], float acc1[ROWS_TILE])
{
    #pragma unroll
    for (int r = 0; r < ROWS_TILE; ++r) {
        const float2 xv = *reinterpret_cast<const float2*>(sh_x_cur + r * 128 + x_off);
        acc0[r] = __fmaf_rn(xv.x, f0.x, acc0[r]);
        acc0[r] = __fmaf_rn(xv.y, f0.y, acc0[r]);
        acc1[r] = __fmaf_rn(xv.x, f1.x, acc1[r]);
        acc1[r] = __fmaf_rn(xv.y, f1.y, acc1[r]);
    }
}

template <int ROWS_TILE, int BPW>
__device__ __forceinline__ void ext_decode_accum_two(
    const float* __restrict__ sh_x_cur, const uint32_t* __restrict__ sh_tw,
    int x_base, int lane, int prev_lane, float acc0[ROWS_TILE], float acc1[ROWS_TILE])
{
    constexpr int TILE_U32 = 8 * BPW;
    const uint32_t* __restrict__ t0 = sh_tw;
    const uint32_t* __restrict__ t1 = sh_tw + TILE_U32;
    if constexpr (BPW == 4) {
        uint32_t w0[8], w1[8];
        ext_extract_bpw4_words(t0[lane], t0[prev_lane], w0);
        ext_extract_bpw4_words(t1[lane], t1[prev_lane], w1);
        ext_accum_pair<ROWS_TILE>(sh_x_cur, x_base + 0, ext_decode_mul24_raw_f32x2(w0[0], w0[1]), ext_decode_mul24_raw_f32x2(w1[0], w1[1]), acc0, acc1);
        ext_accum_pair<ROWS_TILE>(sh_x_cur, x_base + 2, ext_decode_mul24_raw_f32x2(w0[2], w0[3]), ext_decode_mul24_raw_f32x2(w1[2], w1[3]), acc0, acc1);
        ext_accum_pair<ROWS_TILE>(sh_x_cur, x_base + 4, ext_decode_mul24_raw_f32x2(w0[4], w0[5]), ext_decode_mul24_raw_f32x2(w1[4], w1[5]), acc0, acc1);
        ext_accum_pair<ROWS_TILE>(sh_x_cur, x_base + 6, ext_decode_mul24_raw_f32x2(w0[6], w0[7]), ext_decode_mul24_raw_f32x2(w1[6], w1[7]), acc0, acc1);
    } else {
        const int k = lane >> 1;
        const bool even = ((lane & 1) == 0);
        auto ld_lo = [&](const uint32_t* __restrict__ tw, uint32_t out[4]) {
            if (even) {
                const uint32_t u0 = tw[(k == 0) ? 47 : (3 * k - 1)], u1 = tw[3 * k];
                out[0] = __funnelshift_r(u1, u0, 26); out[1] = __funnelshift_r(u1, u0, 20);
                out[2] = u1 >> 14; out[3] = u1 >> 8;
            } else {
                const uint32_t u0 = tw[3 * k + 1], u1 = tw[3 * k + 2];
                out[0] = u0 >> 10; out[1] = u0 >> 4;
                out[2] = __funnelshift_r(u1, u0, 30); out[3] = __funnelshift_r(u1, u0, 24);
            }
        };
        auto ld_hi = [&](const uint32_t* __restrict__ tw, uint32_t out[4]) {
            if (even) {
                const uint32_t u1 = tw[3 * k], u2 = tw[3 * k + 1];
                out[0] = u1 >> 2; out[1] = __funnelshift_r(u2, u1, 28);
                out[2] = __funnelshift_r(u2, u1, 22); out[3] = u2 >> 16;
            } else {
                const uint32_t u0 = tw[3 * k + 1], u1 = tw[3 * k + 2];
                out[0] = __funnelshift_r(u1, u0, 18); out[1] = u1 >> 12;
                out[2] = u1 >> 6; out[3] = u1;
            }
        };
        uint32_t a[4], b[4];
        ld_lo(t0, a); ld_lo(t1, b);
        ext_accum_pair<ROWS_TILE>(sh_x_cur, x_base + 0, ext_decode_mul24_raw_f32x2(a[0], a[1]), ext_decode_mul24_raw_f32x2(b[0], b[1]), acc0, acc1);
        ext_accum_pair<ROWS_TILE>(sh_x_cur, x_base + 2, ext_decode_mul24_raw_f32x2(a[2], a[3]), ext_decode_mul24_raw_f32x2(b[2], b[3]), acc0, acc1);
        ld_hi(t0, a); ld_hi(t1, b);
        ext_accum_pair<ROWS_TILE>(sh_x_cur, x_base + 4, ext_decode_mul24_raw_f32x2(a[0], a[1]), ext_decode_mul24_raw_f32x2(b[0], b[1]), acc0, acc1);
        ext_accum_pair<ROWS_TILE>(sh_x_cur, x_base + 6, ext_decode_mul24_raw_f32x2(a[2], a[3]), ext_decode_mul24_raw_f32x2(b[2], b[3]), acc0, acc1);
    }
}

template <int ROWS_TILE, int BPW, bool SKIP_FWHT>
__device__ __forceinline__ void ext_qkvg_compute(
    const half* __restrict__ x_f16,
    const half* __restrict__ suh_f16,
    const uint32_t* __restrict__ trellis,
    int32_t active_rows, int32_t k_dim, int32_t ntiles, int32_t nt_base,
    bool x_aligned8, bool s_aligned8, bool t_aligned16, uint64_t l2_pol,
    int warp_id, int lane,
    float sh_x[2][ROWS_TILE][128], uint32_t* sh_tile_warp,
    float acc0[ROWS_TILE], float acc1[ROWS_TILE])
{
    constexpr int TILE_U32 = 8 * BPW;
    constexpr int TILE_U4  = 2 * BPW;
    const int total_kb = k_dim >> 7;
    const int r_base = 8 * (lane >> 4);
    const int prev_lane = (lane - 1) & 31;
    const size_t kt_row_stride = (size_t)ntiles * (size_t)TILE_U32;

    #pragma unroll
    for (int r = 0; r < ROWS_TILE; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    for (int kb = 0; kb < total_kb; ++kb) {
        const int buf = kb & 1;
        #pragma unroll 1
        for (int r = warp_id; r < ROWS_TILE; r += 4) {
            if (r < active_rows) {
                const int k_off = kb * 128 + lane * 4;
                const half* xr = x_f16 + (size_t)r * (size_t)k_dim + k_off;
                float v0, v1, v2, v3;
                if (x_aligned8) {
                    const uint2 xq = *reinterpret_cast<const uint2*>(xr);
                    const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
                    const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
                    v0 = xf0.x;
                    v1 = xf0.y;
                    v2 = xf1.x;
                    v3 = xf1.y;
                } else {
                    v0 = __half2float(xr[0]); v1 = __half2float(xr[1]);
                    v2 = __half2float(xr[2]); v3 = __half2float(xr[3]);
                }
                if constexpr (!SKIP_FWHT) {
                    if (suh_f16 != nullptr) {
                        if (s_aligned8) {
                            const uint2 sq = *reinterpret_cast<const uint2*>(suh_f16 + k_off);
                            const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
                            const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
                            v0 *= sf0.x;
                            v1 *= sf0.y;
                            v2 *= sf1.x;
                            v3 *= sf1.y;
                        } else {
                            v0 *= __half2float(suh_f16[k_off + 0]); v1 *= __half2float(suh_f16[k_off + 1]);
                            v2 *= __half2float(suh_f16[k_off + 2]); v3 *= __half2float(suh_f16[k_off + 3]);
                        }
                    }
                    ext_fwht128_inreg(v0, v1, v2, v3, lane);
                }
                reinterpret_cast<float4*>(sh_x[buf][r])[lane] = make_float4(v0, v1, v2, v3);
            }
        }
        __syncthreads();

        const float* sh_x_cur = &sh_x[buf][0][0];
        const uint32_t* tp_base = trellis + ((size_t)kb * 8u * kt_row_stride) + (size_t)nt_base * (size_t)TILE_U32;
        #pragma unroll 1
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const uint32_t* tp0 = tp_base + (size_t)kt_loc * kt_row_stride;
            if (t_aligned16) {
                if (lane < 2 * TILE_U4) {
                    reinterpret_cast<uint4*>(sh_tile_warp)[lane] =
                        es_ld_evict_first_u32x4(tp0 + lane * 4, l2_pol);
                }
            } else {
                for (int i = lane; i < 2 * TILE_U32; i += 32) sh_tile_warp[i] = __ldcs(tp0 + i);
            }
            __syncwarp();
            ext_decode_accum_two<ROWS_TILE, BPW>(sh_x_cur, sh_tile_warp, kt_loc * 16 + r_base, lane, prev_lane, acc0, acc1);
            __syncwarp();
        }
    }
}

template <int ROWS_TILE, int BPW_MODE, bool SKIP_FWHT>
__global__ __launch_bounds__(128, (BPW_MODE != 4 && ROWS_TILE == 8) ? 4 : 5)
void nc_qkvg_gemv_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ shared_suh_f16,
    NcQkvgPack pack,
    int32_t active_rows,
    int32_t k_dim)
{
    constexpr int MAX_TILE_U32 = (BPW_MODE == 4) ? 32 : 48;
    const int global_nb = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int proj_idx = 0;
    if (global_nb >= pack.nb_off[3]) proj_idx = 3;
    else if (global_nb >= pack.nb_off[2]) proj_idx = 2;
    else if (global_nb >= pack.nb_off[1]) proj_idx = 1;

    const NcQkvgDesc proj = pack.projs[proj_idx];
    const int local_nb = global_nb - pack.nb_off[proj_idx];
    const int n_dim = proj.n_dim;
    const int n_base = local_nb * 128;
    const int ntiles = n_dim >> 4;
    const int nt_base = local_nb * 8 + warp_id * 2;

    alignas(16) __shared__ float sh_x[2][ROWS_TILE][128];
    alignas(16) __shared__ uint32_t sh_tile[4][2 * MAX_TILE_U32];

    const uint64_t l2_pol = es_evict_first_policy();
    const bool x_aligned8 = ((((uintptr_t)x_f16) & 7u) == 0u);
    const bool s_aligned8 = (!SKIP_FWHT) && (shared_suh_f16 != nullptr) && ((((uintptr_t)shared_suh_f16) & 7u) == 0u);
    const bool svh_aligned8 = (proj.svh_f16 != nullptr) && ((((uintptr_t)proj.svh_f16) & 7u) == 0u);
    const bool y_aligned8 = ((((uintptr_t)proj.y_f16) & 7u) == 0u);
    const bool t_aligned16 = ((((uintptr_t)proj.trellis) & 15u) == 0u);

    // Non-LM-head QKV+Gate skips reg-bloating decode prefetch (empirical sm_120 ablation).
    es_internal::es_pdl_wait();

    float acc0[ROWS_TILE], acc1[ROWS_TILE];
    if constexpr (BPW_MODE == 4) {
        ext_qkvg_compute<ROWS_TILE, 4, SKIP_FWHT>(
            x_f16, shared_suh_f16, proj.trellis, active_rows, k_dim, ntiles, nt_base,
            x_aligned8, s_aligned8, t_aligned16, l2_pol, warp_id, lane,
            sh_x, sh_tile[warp_id], acc0, acc1);
    } else if constexpr (BPW_MODE == 6) {
        ext_qkvg_compute<ROWS_TILE, 6, SKIP_FWHT>(
            x_f16, shared_suh_f16, proj.trellis, active_rows, k_dim, ntiles, nt_base,
            x_aligned8, s_aligned8, t_aligned16, l2_pol, warp_id, lane,
            sh_x, sh_tile[warp_id], acc0, acc1);
    } else {
        if (proj.bpw == 4) {
            ext_qkvg_compute<ROWS_TILE, 4, SKIP_FWHT>(
                x_f16, shared_suh_f16, proj.trellis, active_rows, k_dim, ntiles, nt_base,
                x_aligned8, s_aligned8, t_aligned16, l2_pol, warp_id, lane,
                sh_x, sh_tile[warp_id], acc0, acc1);
        } else {
            ext_qkvg_compute<ROWS_TILE, 6, SKIP_FWHT>(
                x_f16, shared_suh_f16, proj.trellis, active_rows, k_dim, ntiles, nt_base,
                x_aligned8, s_aligned8, t_aligned16, l2_pol, warp_id, lane,
                sh_x, sh_tile[warp_id], acc0, acc1);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_TILE; ++r) {
        acc0[r] = (acc0[r] + __shfl_xor_sync(0xffffffffu, acc0[r], 16)) * kExtSFix;
        acc1[r] = (acc1[r] + __shfl_xor_sync(0xffffffffu, acc1[r], 16)) * kExtSFix;
    }
    __syncthreads();

    if (lane < 16) {
        #pragma unroll
        for (int r = 0; r < ROWS_TILE; ++r) {
            if (r < active_rows) {
                sh_x[0][r][warp_id * 32 + lane] = acc0[r];
                sh_x[0][r][warp_id * 32 + 16 + lane] = acc1[r];
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < ROWS_TILE; ++r) {
        if ((r & 3) == warp_id && r < active_rows) {
            const float4 vf = reinterpret_cast<const float4*>(sh_x[0][r])[lane];
            float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
            ext_fwht128_inreg(v0, v1, v2, v3, lane);
            const int col = n_base + lane * 4;
            if (proj.svh_f16 != nullptr) {
                if (svh_aligned8) {
                    const uint2 sq = *reinterpret_cast<const uint2*>(proj.svh_f16 + col);
                    const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
                    const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
                    v0 *= sf0.x;
                    v1 *= sf0.y;
                    v2 *= sf1.x;
                    v3 *= sf1.y;
                } else {
                    v0 *= __half2float(proj.svh_f16[col + 0]); v1 *= __half2float(proj.svh_f16[col + 1]);
                    v2 *= __half2float(proj.svh_f16[col + 2]); v3 *= __half2float(proj.svh_f16[col + 3]);
                }
            }
            half* y_out = proj.y_f16 + (size_t)r * (size_t)n_dim + col;
            if (y_aligned8) {
                const half2 h0 = __floats2half2_rn(v0, v1);
                const half2 h1 = __floats2half2_rn(v2, v3);
                uint2 u{*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
                *reinterpret_cast<uint2*>(y_out) = u;
            } else {
                y_out[0] = __float2half_rn(v0); y_out[1] = __float2half_rn(v1);
                y_out[2] = __float2half_rn(v2); y_out[3] = __float2half_rn(v3);
            }
        }
    }

    es_internal::es_pdl_trigger();
}

template <int BPW_MODE, bool SKIP_FWHT>
static es_status_t dispatch_qkvg_rows(
    const half* x, const half* suh, const NcQkvgPack& pack,
    int32_t rows, int32_t k_dim, cudaStream_t s)
{
    dim3 grid((uint32_t)pack.total_nb, 1u, 1u);
    dim3 block(128u, 1u, 1u);
    cudaError_t err;
    if (rows == 1) {
        err = es_internal::launch_kernel_pdl(nc_qkvg_gemv_kernel<1, BPW_MODE, SKIP_FWHT>, grid, block, 0, s, x, suh, pack, rows, k_dim);
    } else if (rows == 2) {
        err = es_internal::launch_kernel_pdl(nc_qkvg_gemv_kernel<2, BPW_MODE, SKIP_FWHT>, grid, block, 0, s, x, suh, pack, rows, k_dim);
    } else if (rows <= 4) {
        err = es_internal::launch_kernel_pdl(nc_qkvg_gemv_kernel<4, BPW_MODE, SKIP_FWHT>, grid, block, 0, s, x, suh, pack, rows, k_dim);
    } else if (rows <= 6) {
        err = es_internal::launch_kernel_pdl(nc_qkvg_gemv_kernel<6, BPW_MODE, SKIP_FWHT>, grid, block, 0, s, x, suh, pack, rows, k_dim);
    } else {
        err = es_internal::launch_kernel_pdl(nc_qkvg_gemv_kernel<8, BPW_MODE, SKIP_FWHT>, grid, block, 0, s, x, suh, pack, rows, k_dim);
    }
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" {

// Certified exact bit-plane pruned LM-head (Rank #3).
// - rows in [1..16] with want_full_logits == 0: reads top-2 bit-planes first to prune
//   provably non-winning vocab rows via exact box lower/upper bounds (0 missed winners).
// - rows > 16 or want_full_logits != 0: automatic exact full-read fallback.
// - num_planes in {4, 6}; out_logits shape [rows, vocab_size]; top_k in [1..64].
es_status_t es_nc_gemv_lmhead_pruned_f16(
    const void*     x_f16,
    const uint32_t* w_planes,
    const void*     row_scales_f16,
    float*          out_logits,
    int32_t*        out_topk_ids,
    float*          out_topk_vals,
    int32_t*        out_survivor_counts,
    int32_t         rows,
    int32_t         vocab_size,
    int32_t         k_dim,
    int32_t         num_planes,
    int32_t         top_k,
    float           softcap,
    int32_t         want_full_logits,
    es_stream_t     stream)
{
    if (!x_f16 || !w_planes || !row_scales_f16 || !out_logits ||
        !out_topk_ids || !out_topk_vals ||
        rows < 0 || vocab_size <= 0 ||
        k_dim <= 0 || (k_dim & 31) != 0 || k_dim > kPruneMaxKDim ||
        (num_planes != 4 && num_planes != 6) ||
        top_k < 1 || top_k > kPruneMaxTopK || top_k > vocab_size) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;

    const half* x = reinterpret_cast<const half*>(x_f16);
    const half* rs = reinterpret_cast<const half*>(row_scales_f16);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (num_planes == 4) {
        return launch_lmhead_pruned_typed<4>(
            x, w_planes, rs, out_logits, out_topk_ids, out_topk_vals,
            out_survivor_counts, rows, vocab_size, k_dim, top_k, softcap, want_full_logits, s);
    }
    return launch_lmhead_pruned_typed<6>(
        x, w_planes, rs, out_logits, out_topk_ids, out_topk_vals,
        out_survivor_counts, rows, vocab_size, k_dim, top_k, softcap, want_full_logits, s);
}

// Fused QKV+Gate multi-output decode GEMV for the 32 GDP layers.
// - When work_x_rot_f16 != NULL and shared_suh_f16 != NULL: executes 1 shared input FWHT-128
//   prologue kernel + 1 fused QKV+Gate GEMV kernel (zero duplicated input Hadamard).
// - When work_x_rot_f16 == NULL: executes 1 single fused GEMV launch (in-CTA shared FWHT-128).
// - When shared_suh_f16 == NULL: consumes pre-rotated x_f16 directly in 1 single launch.
es_status_t es_nc_gemv_4b6b_qkvgate_f16(
    const void* x_f16,
    const void* shared_suh_f16,
    const void* trellis_q, const void* svh_q_f16, void* y_q_f16, int32_t n_q, int32_t bpw_q,
    const void* trellis_k, const void* svh_k_f16, void* y_k_f16, int32_t n_k, int32_t bpw_k,
    const void* trellis_v, const void* svh_v_f16, void* y_v_f16, int32_t n_v, int32_t bpw_v,
    const void* trellis_g, const void* svh_g_f16, void* y_g_f16, int32_t n_g, int32_t bpw_g,
    void*       work_x_rot_f16,
    int32_t     rows,
    int32_t     k_dim,
    es_stream_t stream)
{
    if (!x_f16 || !trellis_q || !y_q_f16 || !trellis_k || !y_k_f16 ||
        !trellis_v || !y_v_f16 || !trellis_g || !y_g_f16 ||
        rows < 0 || rows > kQkvgMaxRows ||
        k_dim <= 0 || (k_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t ns[4] = {n_q, n_k, n_v, n_g};
    const int32_t bpws[4] = {bpw_q, bpw_k, bpw_v, bpw_g};
    bool has4 = false, has6 = false;
    int64_t total_nb = 0;
    for (int i = 0; i < 4; ++i) {
        if (ns[i] <= 0 || (ns[i] & 127) != 0 || (bpws[i] != 4 && bpws[i] != 6)) {
            return ES_ERR_INVALID_ARG;
        }
        total_nb += (int64_t)(ns[i] >> 7);
        if (bpws[i] == 4) has4 = true;
        else has6 = true;
    }
    if (total_nb > INT32_MAX) return ES_ERR_INVALID_ARG;
    if (rows == 0) return ES_OK;

    NcQkvgPack pack{};
    pack.projs[0] = {reinterpret_cast<const uint32_t*>(trellis_q), reinterpret_cast<const half*>(svh_q_f16), reinterpret_cast<half*>(y_q_f16), n_q, bpw_q};
    pack.projs[1] = {reinterpret_cast<const uint32_t*>(trellis_k), reinterpret_cast<const half*>(svh_k_f16), reinterpret_cast<half*>(y_k_f16), n_k, bpw_k};
    pack.projs[2] = {reinterpret_cast<const uint32_t*>(trellis_v), reinterpret_cast<const half*>(svh_v_f16), reinterpret_cast<half*>(y_v_f16), n_v, bpw_v};
    pack.projs[3] = {reinterpret_cast<const uint32_t*>(trellis_g), reinterpret_cast<const half*>(svh_g_f16), reinterpret_cast<half*>(y_g_f16), n_g, bpw_g};
    pack.nb_off[0] = 0;
    pack.nb_off[1] = n_q >> 7;
    pack.nb_off[2] = pack.nb_off[1] + (n_k >> 7);
    pack.nb_off[3] = pack.nb_off[2] + (n_v >> 7);
    pack.total_nb = (int32_t)total_nb;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const half* x = reinterpret_cast<const half*>(x_f16);
    const half* suh = reinterpret_cast<const half*>(shared_suh_f16);

    const bool skip_fwht = (suh == nullptr) || (work_x_rot_f16 != nullptr);
    const half* x_eff = x;
    if (suh != nullptr && work_x_rot_f16 != nullptr) {
        half* xr = reinterpret_cast<half*>(work_x_rot_f16);
        int32_t gy = (rows + 3) / 4;
        if (gy > 65535) gy = 65535;
        dim3 h_grid((uint32_t)(k_dim >> 7), (uint32_t)gy, 1u);
        dim3 h_block(128u, 1u, 1u);
        cudaError_t h_err = es_internal::launch_kernel_pdl(
            nc_qkvg_had128_once_kernel, h_grid, h_block, 0, s, x, suh, xr, rows, k_dim);
        if (h_err != cudaSuccess) return ES_ERR_CUDA;
        x_eff = xr;
    }

    if (has4 && !has6) {
        return skip_fwht
            ? dispatch_qkvg_rows<4, true>(x_eff, nullptr, pack, rows, k_dim, s)
            : dispatch_qkvg_rows<4, false>(x_eff, suh, pack, rows, k_dim, s);
    }
    if (has6 && !has4) {
        return skip_fwht
            ? dispatch_qkvg_rows<6, true>(x_eff, nullptr, pack, rows, k_dim, s)
            : dispatch_qkvg_rows<6, false>(x_eff, suh, pack, rows, k_dim, s);
    }
    return skip_fwht
        ? dispatch_qkvg_rows<0, true>(x_eff, nullptr, pack, rows, k_dim, s)
        : dispatch_qkvg_rows<0, false>(x_eff, suh, pack, rows, k_dim, s);
}

}  // extern "C"
