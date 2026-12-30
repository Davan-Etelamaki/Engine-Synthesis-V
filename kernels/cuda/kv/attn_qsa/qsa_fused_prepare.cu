#include "es_kernels/kv_cache.h"
#include "common/es_pdl.cuh"
#include "common/es_nvfp4_4over6.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int QSA_RING_SLOTS = 16;
constexpr int QSA_RING_MASK = QSA_RING_SLOTS - 1;
constexpr int QSA_COMPRESS_RATIO = 4;
constexpr int QSA_BM32 = 32;
constexpr int QSA_THREADS = 256;
constexpr float QSA_PREP_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float qsa_prep_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Order-preserving float -> uint32 key for radix selection.
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ bool qsa_better(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

__device__ __forceinline__ float qsa_block_sum(float v, float* sh_red, int d, int n_threads) {
    if (n_threads >= 32) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        }
    } else {
        const unsigned int active = (1u << n_threads) - 1u;
        for (int mask = n_threads >> 1; mask > 0; mask >>= 1) {
            v += __shfl_xor_sync(active, v, mask);
        }
    }
    if (n_threads <= 32) return v;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int n_warps = (n_threads + 31) >> 5;
    if (lane == 0) sh_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < n_warps) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
        }
        if (lane == 0) sh_red[0] = s;
    }
    __syncthreads();
    const float total = sh_red[0];
    // Prevent the next call in a loop from overwriting sh_red before all warps read sh_red[0].
    __syncthreads();
    return total;
}

__device__ __forceinline__ void qsa_block_sum2(
    float v0, float v1, float* sh_red, int d, int n_threads, float& out0, float& out1)
{
    if (n_threads >= 32) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        }
    } else {
        const unsigned int active = (1u << n_threads) - 1u;
        for (int mask = n_threads >> 1; mask > 0; mask >>= 1) {
            v0 += __shfl_xor_sync(active, v0, mask);
            v1 += __shfl_xor_sync(active, v1, mask);
        }
    }
    if (n_threads <= 32) {
        out0 = v0;
        out1 = v1;
        return;
    }
    const int lane = d & 31;
    const int warp = d >> 5;
    const int n_warps = (n_threads + 31) >> 5;
    if (lane == 0) {
        sh_red[warp] = v0;
        sh_red[8 + warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        float s0 = (lane < n_warps) ? sh_red[lane] : 0.0f;
        float s1 = (lane < n_warps) ? sh_red[8 + lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, mask);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, mask);
        }
        if (lane == 0) {
            sh_red[0] = s0;
            sh_red[8] = s1;
        }
    }
    __syncthreads();
    out0 = sh_red[0];
    out1 = sh_red[8];
}

__device__ __forceinline__ float qsa_block_max(float v, float* sh_red, int d, int n_threads) {
    if (n_threads >= 32) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
        }
    } else {
        const unsigned int active = (1u << n_threads) - 1u;
        for (int mask = n_threads >> 1; mask > 0; mask >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(active, v, mask));
        }
    }
    if (n_threads <= 32) return v;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int n_warps = (n_threads + 31) >> 5;
    if (lane == 0) sh_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < n_warps) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
        }
        if (lane == 0) sh_red[0] = m;
    }
    __syncthreads();
    const float total = sh_red[0];
    // Prevent the next call in a loop from overwriting sh_red before all warps read sh_red[0].
    __syncthreads();
    return total;
}

// One-launch fused QSA prepare:
//   1. Per-head RMSNorm on Q and K
//   2. Rotary position embedding (RoPE) on Q and K
//   3. Write normalized+RoPEd Q (FP16) and K (FP8 E4M3 + per-token-head scale)
//   4. Append raw post-norm+RoPE K into rollback-safe 16-slot raw-key ring
//   5. Whenever (pos + 1) % 4 == 0, fuse 4-token block compression into FP8 E4M3 + scale
// Grid: (n_heads, n_tok), Block: head_dim (power of 2, <= 256).
__global__ __launch_bounds__(QSA_THREADS) void qsa_fused_prepare_ring_f16_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ k_in,
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    half* __restrict__ q_out_f16,
    uint8_t* __restrict__ k_out_fp8,
    float* __restrict__ k_out_scales,
    half* __restrict__ raw_k_ring,         // [16, n_heads, head_dim]
    uint8_t* __restrict__ k_blocks_fp8,    // [max_blocks, n_heads, head_dim]
    float* __restrict__ k_block_scales,    // [max_blocks, n_heads]
    int n_tok,
    int n_heads,
    int head_dim,
    int start_pos,
    float eps)
{
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (h >= n_heads || t >= n_tok || d >= head_dim) return;

    const int pos = start_pos + t;
    const int64_t tok_h_off = ((int64_t)t * n_heads + h) * head_dim;
    const int half_d = head_dim >> 1;
    const int pair_idx = (d < half_d) ? d : (d - half_d);
    const int ring_slot = pos & QSA_RING_MASK;
    const int64_t ring_off = ((int64_t)ring_slot * n_heads + h) * head_dim;

    extern __shared__ float sh[];
    float* sh_q = sh;                    // [head_dim]
    float* sh_k = sh_q + head_dim;       // [head_dim]
    float* sh_red = sh_k + head_dim;     // [head_dim]

    // Pre-PDL independent weight & RoPE table loads.
    const float qw = __half2float(__ldg(q_norm_w + d));
    const float kw = __half2float(__ldg(k_norm_w + d));
    const float c = __ldg(cos_table + (int64_t)pos * half_d + pair_idx);
    const float s = __ldg(sin_table + (int64_t)pos * half_d + pair_idx);
    const float inv_head_dim = 1.0f / (float)head_dim;

    es_internal::es_pdl_wait();

    const float qv = __half2float(q_in[tok_h_off + d]);
    const float kv = __half2float(k_in[tok_h_off + d]);

    // RMSNorm Q & K fused into a single block reduction pass.
    float q_sum, k_sum;
    qsa_block_sum2(qv * qv, kv * kv, sh_red, d, head_dim, q_sum, k_sum);
    const float q_inv_rms = rsqrtf(fmaf(q_sum, inv_head_dim, eps));
    const float k_inv_rms = rsqrtf(fmaf(k_sum, inv_head_dim, eps));
    sh_q[d] = (qv * q_inv_rms) * qw;
    sh_k[d] = (kv * k_inv_rms) * kw;
    __syncthreads();

    // RoPE (NeoX half-split layout)
    float q_rot, k_rot;
    if (d < half_d) {
        q_rot = fmaf(sh_q[d], c, -sh_q[d + half_d] * s);
        k_rot = fmaf(sh_k[d], c, -sh_k[d + half_d] * s);
    } else {
        q_rot = fmaf(sh_q[d - half_d], s, sh_q[d] * c);
        k_rot = fmaf(sh_k[d - half_d], s, sh_k[d] * c);
    }
    q_out_f16[tok_h_off + d] = __float2half_rn(q_rot);

    // Store raw post-norm+RoPE K into rollback-safe 16-slot ring.
    const half k_rot_h = __float2half_rn(k_rot);
    raw_k_ring[ring_off + d] = k_rot_h;

    // Compute per-token-head absmax for FP8 E4M3 quantization of K.
    const float k_amax = qsa_block_max(fabsf(k_rot), sh_red, d, head_dim);
    const float k_scale = fmaxf(es_internal::es_fdiv448_rn_fast(k_amax), 1e-6f);
    if (d == 0) {
        k_out_scales[(int64_t)t * n_heads + h] = k_scale;
    }
    const float inv_k_scale = __fdividef(1.0f, k_scale);
    __nv_fp8_e4m3 k_f8(fminf(fmaxf(k_rot * inv_k_scale, -448.0f), 448.0f));
    k_out_fp8[tok_h_off + d] = k_f8.__x;

    // Fused 4-token block compression when completing a 4-token block (when n_tok == 1
    // or all prior 3 slots are already in raw_k_ring).
    if (((pos + 1) & (QSA_COMPRESS_RATIO - 1)) == 0 && k_blocks_fp8 && k_block_scales && n_tok == 1) {
        const int blk_id = pos / QSA_COMPRESS_RATIO;
        const int64_t ring_stride = (int64_t)n_heads * head_dim;
        const int64_t h_off = (int64_t)h * head_dim + d;
        float avg = __half2float(k_rot_h);
        #pragma unroll
        for (int r = 1; r < QSA_COMPRESS_RATIO; ++r) {
            const int rslot = (pos - r) & QSA_RING_MASK;
            avg += __half2float(raw_k_ring[(int64_t)rslot * ring_stride + h_off]);
        }
        avg *= (1.0f / (float)QSA_COMPRESS_RATIO);

        const float b_amax = qsa_block_max(fabsf(avg), sh_red, d, head_dim);
        const float b_scale = fmaxf(es_internal::es_fdiv448_rn_fast(b_amax), 1e-6f);
        if (d == 0) {
            k_block_scales[(int64_t)blk_id * n_heads + h] = b_scale;
        }
        const float inv_b_scale = __fdividef(1.0f, b_scale);
        __nv_fp8_e4m3 b_f8(fminf(fmaxf(avg * inv_b_scale, -448.0f), 448.0f));
        k_blocks_fp8[((int64_t)blk_id * n_heads + h) * head_dim + d] = b_f8.__x;
    }
    es_internal::es_pdl_trigger();
}

// Multi-token 4-tok block compression helper (called after multi-token prepare when n_tok > 1).
__global__ __launch_bounds__(QSA_THREADS) void qsa_compress_ring_blocks_kernel(
    const half* __restrict__ raw_k_ring,
    uint8_t* __restrict__ k_blocks_fp8,
    float* __restrict__ k_block_scales,
    int start_pos,
    int n_tok,
    int n_heads,
    int head_dim)
{
    const int h = (int)blockIdx.x;
    const int b_local = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (h >= n_heads || d >= head_dim) return;

    const int first_blk = start_pos / QSA_COMPRESS_RATIO;
    const int last_end_pos = start_pos + n_tok - 1;
    const int blk_id = first_blk + b_local;
    const int blk_end_pos = blk_id * QSA_COMPRESS_RATIO + (QSA_COMPRESS_RATIO - 1);
    if (blk_end_pos > last_end_pos) return;

    extern __shared__ float sh_red[];

    es_internal::es_pdl_wait();

    const int64_t ring_stride = (int64_t)n_heads * head_dim;
    const int64_t h_off = (int64_t)h * head_dim + d;
    float avg = 0.0f;
    #pragma unroll
    for (int r = 0; r < QSA_COMPRESS_RATIO; ++r) {
        const int rslot = (blk_end_pos - r) & QSA_RING_MASK;
        avg += __half2float(raw_k_ring[(int64_t)rslot * ring_stride + h_off]);
    }
    avg *= (1.0f / (float)QSA_COMPRESS_RATIO);

    const float b_amax = qsa_block_max(fabsf(avg), sh_red, d, head_dim);
    const float b_scale = fmaxf(es_internal::es_fdiv448_rn_fast(b_amax), 1e-6f);
    if (d == 0) {
        k_block_scales[(int64_t)blk_id * n_heads + h] = b_scale;
    }
    const float inv_b_scale = __fdividef(1.0f, b_scale);
    __nv_fp8_e4m3 b_f8(fminf(fmaxf(avg * inv_b_scale, -448.0f), 448.0f));
    k_blocks_fp8[((int64_t)blk_id * n_heads + h) * head_dim + d] = b_f8.__x;
    es_internal::es_pdl_trigger();
}

// Rollback-safe readback from 16-slot raw-key ring: verifies that rolling back `rollback_tokens`
// from `spec_end_pos` preserves the pre-speculation raw keys in the ring (valid for rollback <= 16).
__global__ void qsa_ring_read_slot_kernel(
    const half* __restrict__ raw_k_ring,
    half* __restrict__ out_k_f16,
    int pos,
    int n_heads,
    int head_dim)
{
    const int h = (int)blockIdx.x;
    const int d = (int)threadIdx.x;
    if (h >= n_heads || d >= head_dim) return;
    const int slot = pos & QSA_RING_MASK;
    const int64_t src_off = ((int64_t)slot * n_heads + h) * head_dim + d;
    const int64_t dst_off = (int64_t)h * head_dim + d;
    es_internal::es_pdl_wait();
    out_k_f16[dst_off] = raw_k_ring[src_off];
    es_internal::es_pdl_trigger();
}

// FP8 BM32 QSA Indexer Pass 1: scores all blocks in BM32 tiles (32 blocks/CTA).
// Writes raw block scores [num_blocks] for either fast Top-K or >65K radix-select fallback.
__global__ __launch_bounds__(QSA_BM32 * 4) void qsa_indexer_bm32_score_fp8_kernel(
    const half* __restrict__ q_idx,         // [n_heads, head_dim]
    const uint8_t* __restrict__ k_blk_fp8,  // [num_blocks, n_heads, head_dim]
    const float* __restrict__ k_blk_scales, // [num_blocks, n_heads]
    const half* __restrict__ head_weights,  // [n_heads] (optional)
    float* __restrict__ out_all_scores,     // [num_blocks]
    int num_blocks,
    int n_heads,
    int head_dim)
{
    const int blk_base = (int)blockIdx.x * QSA_BM32;
    const int local_b = (int)threadIdx.y; // 0..31
    const int lane_g = (int)threadIdx.x;  // 0..3
    const int b = blk_base + local_b;

    es_internal::es_pdl_wait();

    const bool valid_b = (b < num_blocks);
    float partial = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        float hw = 0.0f;
        float ks = 0.0f;
        float dot = 0.0f;
        if (valid_b) {
            hw = head_weights ? __half2float(__ldg(head_weights + h)) : 1.0f;
            ks = k_blk_scales[(int64_t)b * n_heads + h];
            const half* q_ptr = q_idx + (int64_t)h * head_dim;
            const uint8_t* k_ptr = k_blk_fp8 + ((int64_t)b * n_heads + h) * head_dim;
            if ((head_dim & 15) == 0) {
                for (int d = lane_g * 4; d < head_dim; d += 16) {
                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_ptr + d);
                    const uint2 q4 = *reinterpret_cast<const uint2*>(q_ptr + d);
                    const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&q4.x));
                    const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&q4.y));
                    __nv_fp8_e4m3 f0, f1, f2, f3;
                    f0.__x = static_cast<uint8_t>(k4);
                    f1.__x = static_cast<uint8_t>(k4 >> 8);
                    f2.__x = static_cast<uint8_t>(k4 >> 16);
                    f3.__x = static_cast<uint8_t>(k4 >> 24);
                    dot = fmaf(q01.x, (float)f0, dot);
                    dot = fmaf(q01.y, (float)f1, dot);
                    dot = fmaf(q23.x, (float)f2, dot);
                    dot = fmaf(q23.y, (float)f3, dot);
                }
            } else {
                for (int d = lane_g; d < head_dim; d += 4) {
                    __nv_fp8_e4m3 f8;
                    f8.__x = k_ptr[d];
                    dot = fmaf(__half2float(q_ptr[d]), (float)f8, dot);
                }
            }
        }
        // Reduce across the 4-thread group for this block; all 32 lanes participate.
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        if (valid_b && lane_g == 0) {
            const float relu_s = fmaxf(dot * ks, 0.0f);
            partial = fmaf(relu_s, hw, partial);
        }
    }
    if (valid_b && lane_g == 0) {
        out_all_scores[b] = partial;
    }
    es_internal::es_pdl_trigger();
}

// Radix-select fallback for >65K blocks (or explicit radix path):
// 4-pass MSB-first 8-bit radix selection finds the exact K-th largest threshold in O(N),
// then extracts exact Top-K (sorted descending with deterministic lowest-ID tie-break).
__global__ __launch_bounds__(QSA_THREADS) void qsa_radix_init_kernel(
    uint32_t* __restrict__ hist256,
    uint32_t* __restrict__ d_prefix_val,
    uint32_t* __restrict__ d_remaining_k,
    uint32_t* __restrict__ d_count_gt,
    uint32_t* __restrict__ d_count_eq,
    uint32_t top_k)
{
    es_internal::es_pdl_wait();
    const int tid = (int)threadIdx.x;
    if (tid < 256) {
        hist256[tid] = 0u;
    }
    if (tid == 0) {
        *d_prefix_val = 0u;
        *d_remaining_k = top_k;
        *d_count_gt = 0u;
        *d_count_eq = 0u;
    }
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(QSA_THREADS) void qsa_radix_hist_pass_kernel(
    const float* __restrict__ scores,
    uint32_t* __restrict__ hist256,
    const uint32_t* __restrict__ d_prefix_val,
    int num_blocks,
    int shift,
    uint32_t prefix_mask)
{
    __shared__ uint32_t sh_h[256];
    const int tid = (int)threadIdx.x;
    atomicExch(&sh_h[tid], 0u);
    const int stride = (int)gridDim.x * (int)blockDim.x;
    const int start_i = (int)blockIdx.x * (int)blockDim.x + tid;
    __syncthreads();

    es_internal::es_pdl_wait();
    const uint32_t prefix_val = *d_prefix_val;

    for (int i = start_i; i < num_blocks; i += stride) {
        uint32_t key = float_to_ordered_u32(scores[i]);
        if ((key & prefix_mask) == prefix_val) {
            uint32_t bucket = (key >> shift) & 0xFFu;
            atomicAdd(&sh_h[bucket], 1u);
        }
    }
    __syncthreads();
    atomicAdd(&hist256[tid], sh_h[tid]);
    es_internal::es_pdl_trigger();
}

// Single-warp (32-lane) radix step: scans hist256[255..0] in parallel, updates
// *d_prefix_val and *d_remaining_k, and clears hist256[0..255] in parallel for
// the next pass (eliminates host sync, D2H copy, cudaMemsetAsync, and <<<1,1>>>).
__global__ __launch_bounds__(32) void qsa_radix_step_kernel(
    uint32_t* __restrict__ hist256,
    uint32_t* __restrict__ d_prefix_val,
    uint32_t* __restrict__ d_remaining_k,
    int shift)
{
    if (blockIdx.x != 0) return;
    const int lane = (int)threadIdx.x;
    es_internal::es_pdl_wait();

    uint32_t rem = *d_remaining_k;
    uint32_t chunk_acc = 0u;
    int chosen_bucket = 0;
    bool found = false;

    #pragma unroll
    for (int chunk = 7; chunk >= 0; --chunk) {
        const int b = chunk * 32 + lane;
        const uint32_t c = hist256[b];
        hist256[b] = 0u;

        // Inclusive suffix sum across the 32 lanes (lane 31 down to lane 0).
        uint32_t inc = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t n = __shfl_down_sync(0xFFFFFFFFu, inc, off);
            if (lane + off < 32) inc += n;
        }
        const uint32_t chunk_total = __shfl_sync(0xFFFFFFFFu, inc, 0);
        if (!found && chunk_acc + chunk_total >= rem) {
            const uint32_t prev_acc = chunk_acc + inc - c;
            const uint32_t cur_acc = chunk_acc + inc;
            const bool hit = (cur_acc >= rem) && (prev_acc < rem);
            const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, hit);
            if (hit_mask != 0u) {
                const int win_lane = 31 - __clz(hit_mask);
                const uint32_t win_prev = __shfl_sync(0xFFFFFFFFu, prev_acc, win_lane);
                chosen_bucket = chunk * 32 + win_lane;
                rem -= win_prev;
                found = true;
            }
        }
        chunk_acc += chunk_total;
    }

    if (lane == 0) {
        *d_prefix_val |= ((uint32_t)chosen_bucket << shift);
        *d_remaining_k = rem;
    }
    __syncwarp();
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(QSA_THREADS) void qsa_radix_collect_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ d_thresh_key,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores,
    uint32_t* __restrict__ d_count_gt,
    int32_t* __restrict__ eq_ids,
    uint32_t* __restrict__ d_count_eq,
    int num_blocks,
    int top_k)
{
    const int stride = (int)gridDim.x * (int)blockDim.x;
    const int start_i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    es_internal::es_pdl_wait();
    const uint32_t thresh = *d_thresh_key;
    for (int i = start_i; i < num_blocks; i += stride) {
        uint32_t key = float_to_ordered_u32(scores[i]);
        if (key > thresh) {
            uint32_t pos = atomicAdd(d_count_gt, 1u);
            if ((int)pos < top_k) {
                out_ids[pos] = i;
                out_scores[pos] = scores[i];
            }
        } else if (key == thresh) {
            uint32_t pos = atomicAdd(d_count_eq, 1u);
            if ((int)pos < top_k) {
                eq_ids[pos] = i;
            }
        }
    }
    es_internal::es_pdl_trigger();
}

__global__ void qsa_radix_finalize_sort_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_scores,
    const uint32_t* __restrict__ d_count_gt,
    int32_t* __restrict__ eq_ids,
    const uint32_t* __restrict__ d_count_eq,
    int top_k)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    es_internal::es_pdl_wait();
    int n_gt = (int)(*d_count_gt);
    if (n_gt > top_k) n_gt = top_k;
    int n_eq = (int)(*d_count_eq);
    if (n_eq > top_k) n_eq = top_k;

    // Sort eq_ids ascending so lowest block ID wins ties deterministically.
    for (int i = 1; i < n_eq; ++i) {
        int32_t v = eq_ids[i];
        int j = i - 1;
        while (j >= 0 && eq_ids[j] > v) {
            eq_ids[j + 1] = eq_ids[j];
            --j;
        }
        eq_ids[j + 1] = v;
    }
    int cur = n_gt;
    for (int i = 0; i < n_eq && cur < top_k; ++i) {
        out_ids[cur] = eq_ids[i];
        out_scores[cur] = scores[eq_ids[i]];
        ++cur;
    }
    // Sort final [0, cur) descending by (score, -id).
    for (int i = 1; i < cur; ++i) {
        float sv = out_scores[i];
        int32_t idv = out_ids[i];
        int j = i - 1;
        while (j >= 0 && qsa_better(sv, idv, out_scores[j], out_ids[j])) {
            out_scores[j + 1] = out_scores[j];
            out_ids[j + 1] = out_ids[j];
            --j;
        }
        out_scores[j + 1] = sv;
        out_ids[j + 1] = idv;
    }
    es_internal::es_pdl_trigger();
}

// Sparse Verify Split-K Attention:
// Pass 1: Each CTA computes one split of selected_blocks for (q_row, head).
__global__ __launch_bounds__(QSA_THREADS) void qsa_sparse_verify_splitk_pass1_kernel(
    const half* __restrict__ q,               // [M, n_heads, head_dim]
    const half* __restrict__ k_cache,         // [total_tokens, n_kv_heads, head_dim]
    const half* __restrict__ v_cache,         // [total_tokens, n_kv_heads, head_dim]
    const int32_t* __restrict__ sel_blocks,   // [M, top_k]
    float* __restrict__ partial_o,            // [M, n_heads, num_splits, head_dim]
    float* __restrict__ partial_lse,          // [M, n_heads, num_splits]
    int M,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int top_k,
    int block_tokens,
    int num_splits,
    float sm_scale)
{
    const int m = (int)blockIdx.z;
    const int h = (int)blockIdx.y;
    const int sp = (int)blockIdx.x;
    const int d = (int)threadIdx.x;
    if (m >= M || h >= n_heads || sp >= num_splits || d >= head_dim) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const half* q_ptr = q + ((int64_t)m * n_heads + h) * head_dim;
    const int blks_per_split = (top_k + num_splits - 1) / num_splits;
    const int b_start = sp * blks_per_split;
    const int b_end = (b_start + blks_per_split < top_k) ? (b_start + blks_per_split) : top_k;
    const int64_t po_off = ((((int64_t)m * n_heads + h) * num_splits) + sp) * head_dim + d;
    const int64_t lse_off = ((int64_t)m * n_heads + h) * num_splits + sp;

    extern __shared__ float sh_dot[];

    es_internal::es_pdl_wait();

    const float qv_scaled = __half2float(q_ptr[d]) * sm_scale;
    const int32_t* sel_row = sel_blocks + (int64_t)m * top_k;
    const int64_t kv_tok_stride = (int64_t)n_kv_heads * head_dim;
    const int64_t kv_h_off = (int64_t)kv_h * head_dim + d;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_i = 0.0f;

    for (int bi = b_start; bi < b_end; ++bi) {
        const int blk_id = sel_row[bi];
        if (blk_id < 0) continue;
        int64_t kv_off = (int64_t)blk_id * block_tokens * kv_tok_stride + kv_h_off;
        for (int t = 0; t < block_tokens; ++t, kv_off += kv_tok_stride) {
            const float score = qsa_block_sum(qv_scaled * __half2float(k_cache[kv_off]), sh_dot, d, head_dim);
            float alpha, p, m_new;
            if (score > m_i) {
                m_new = score;
                alpha = (m_i == -FLT_MAX) ? 0.0f : qsa_prep_ex2_approx((m_i - score) * QSA_PREP_LOG2E);
                p = 1.0f;
            } else {
                m_new = m_i;
                alpha = 1.0f;
                p = qsa_prep_ex2_approx((score - m_i) * QSA_PREP_LOG2E);
            }
            l_i = fmaf(l_i, alpha, p);
            o_i = fmaf(o_i, alpha, p * __half2float(v_cache[kv_off]));
            m_i = m_new;
        }
    }

    partial_o[po_off] = (l_i > 0.0f) ? __fdividef(o_i, l_i) : 0.0f;
    if (d == 0) {
        partial_lse[lse_off] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -FLT_MAX;
    }
    es_internal::es_pdl_trigger();
}

// Pass 2: Combine split-K partial outputs using exact log-sum-exp weights.
__global__ __launch_bounds__(QSA_THREADS) void qsa_sparse_verify_splitk_combine_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    half* __restrict__ out_f16,
    int M,
    int n_heads,
    int head_dim,
    int num_splits)
{
    const int m = (int)blockIdx.y;
    const int h = (int)blockIdx.x;
    const int d = (int)threadIdx.x;
    if (m >= M || h >= n_heads || d >= head_dim) return;

    const float* lse_row = partial_lse + ((int64_t)m * n_heads + h) * num_splits;
    const int64_t out_off = ((int64_t)m * n_heads + h) * head_dim + d;
    const int64_t po_base = ((int64_t)m * n_heads + h) * num_splits;

    es_internal::es_pdl_wait();

    float max_lse = -FLT_MAX;
    #pragma unroll 4
    for (int sp = 0; sp < num_splits; ++sp) {
        max_lse = fmaxf(max_lse, lse_row[sp]);
    }
    if (max_lse == -FLT_MAX) {
        out_f16[out_off] = __float2half_rn(0.0f);
    } else {
        float sum_w = 0.0f;
        float acc = 0.0f;
        const float* po_ptr = partial_o + po_base * head_dim + d;
        #pragma unroll 4
        for (int sp = 0; sp < num_splits; ++sp, po_ptr += head_dim) {
            float lse = lse_row[sp];
            if (lse == -FLT_MAX) continue;
            float w = qsa_prep_ex2_approx((lse - max_lse) * QSA_PREP_LOG2E);
            sum_w += w;
            acc = fmaf(w, *po_ptr, acc);
        }
        out_f16[out_off] = __float2half_rn(__fdividef(acc, sum_w));
    }
    es_internal::es_pdl_trigger();
}

} // namespace

extern "C" {

es_status_t es_qsa_fused_prepare_ring_f16(
    const void* q_in_f16,
    const void* k_in_f16,
    const void* q_norm_w_f16,
    const void* k_norm_w_f16,
    const float* cos_table,
    const float* sin_table,
    void* q_out_f16,
    uint8_t* k_out_fp8,
    float* k_out_scales,
    void* raw_k_ring_f16,
    uint8_t* k_blocks_fp8,
    float* k_block_scales,
    int n_tok,
    int n_heads,
    int head_dim,
    int start_pos,
    float eps,
    es_stream_t stream)
{
    if (!q_in_f16 || !k_in_f16 || !q_norm_w_f16 || !k_norm_w_f16 || !cos_table || !sin_table ||
        !q_out_f16 || !k_out_fp8 || !k_out_scales || !raw_k_ring_f16 ||
        n_tok <= 0 || n_tok > 65535 || n_heads <= 0 || n_heads > 65535 ||
        start_pos < 0 || start_pos > INT_MAX - (n_tok - 1) ||
        head_dim <= 0 || (head_dim & (head_dim - 1)) != 0 || head_dim > 256 ||
        !isfinite(eps) || eps < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const size_t smem = (size_t)3 * (size_t)head_dim * sizeof(float);
    if (es_internal::launch_kernel_pdl(
            qsa_fused_prepare_ring_f16_kernel,
            dim3((unsigned int)n_heads, (unsigned int)n_tok, 1u),
            dim3((unsigned int)head_dim, 1u, 1u),
            smem, cu_stream,
            reinterpret_cast<const half*>(q_in_f16),
            reinterpret_cast<const half*>(k_in_f16),
            reinterpret_cast<const half*>(q_norm_w_f16),
            reinterpret_cast<const half*>(k_norm_w_f16),
            cos_table, sin_table,
            reinterpret_cast<half*>(q_out_f16),
            k_out_fp8, k_out_scales,
            reinterpret_cast<half*>(raw_k_ring_f16),
            k_blocks_fp8, k_block_scales,
            n_tok, n_heads, head_dim, start_pos, eps) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    if (n_tok > 1 && k_blocks_fp8 && k_block_scales) {
        const int first_blk = start_pos / QSA_COMPRESS_RATIO;
        const int last_blk = (start_pos + n_tok - 1) / QSA_COMPRESS_RATIO;
        const int n_blks = last_blk - first_blk + 1;
        if (es_internal::launch_kernel_pdl(
                qsa_compress_ring_blocks_kernel,
                dim3((unsigned int)n_heads, (unsigned int)n_blks, 1u),
                dim3((unsigned int)head_dim, 1u, 1u),
                (size_t)head_dim * sizeof(float), cu_stream,
                reinterpret_cast<const half*>(raw_k_ring_f16),
                k_blocks_fp8, k_block_scales, start_pos, n_tok, n_heads, head_dim) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

es_status_t es_qsa_ring_read_slot_f16(
    const void* raw_k_ring_f16,
    void* out_k_f16,
    int pos,
    int n_heads,
    int head_dim,
    es_stream_t stream)
{
    if (!raw_k_ring_f16 || !out_k_f16 || pos < 0 || n_heads <= 0 || head_dim <= 0 || head_dim > 256) {
        return ES_ERR_INVALID_ARG;
    }
    return (es_internal::launch_kernel_pdl(
                qsa_ring_read_slot_kernel,
                dim3((unsigned int)n_heads, 1u, 1u),
                dim3((unsigned int)head_dim, 1u, 1u),
                0, (cudaStream_t)stream,
                reinterpret_cast<const half*>(raw_k_ring_f16),
                reinterpret_cast<half*>(out_k_f16),
                pos, n_heads, head_dim) == cudaSuccess)
        ? ES_OK : ES_ERR_CUDA;
}

// FP8 BM32 QSA Indexer + Radix-Select (>65K blocks safe) Top-K.
// scratch_scores must hold num_blocks floats; scratch_meta must hold >= 4096 bytes + top_k * 4 bytes.
es_status_t es_qsa_indexer_bm32_fp8_topk(
    const void* q_idx_f16,
    const uint8_t* k_blk_fp8,
    const float* k_blk_scales,
    const void* head_weights_f16,
    int32_t* out_block_ids,
    float* out_scores,
    float* scratch_scores,
    void* scratch_meta,
    size_t scratch_meta_bytes,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    es_stream_t stream)
{
    if (!q_idx_f16 || !k_blk_fp8 || !k_blk_scales || !out_block_ids || !out_scores ||
        !scratch_scores || !scratch_meta || num_blocks <= 0 || n_heads <= 0 || head_dim <= 0 ||
        top_k <= 0 || top_k > num_blocks || scratch_meta_bytes < 4096u + (size_t)top_k * sizeof(int32_t)) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;

    // Step 1: BM32 FP8 block scoring.
    const int grid_bm32 = (num_blocks + QSA_BM32 - 1) / QSA_BM32;
    if (es_internal::launch_kernel_pdl(
            qsa_indexer_bm32_score_fp8_kernel,
            dim3((unsigned int)grid_bm32, 1u, 1u),
            dim3(4u, QSA_BM32, 1u),
            0, cu_stream,
            reinterpret_cast<const half*>(q_idx_f16),
            k_blk_fp8, k_blk_scales,
            reinterpret_cast<const half*>(head_weights_f16),
            scratch_scores, num_blocks, n_heads, head_dim) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    // Step 2: 4-pass 8-bit MSB radix-select (handles arbitrary num_blocks, including >65K).
    uint8_t* meta = reinterpret_cast<uint8_t*>(scratch_meta);
    uint32_t* d_hist = reinterpret_cast<uint32_t*>(meta);            // 1024 B
    uint32_t* d_prefix = reinterpret_cast<uint32_t*>(meta + 1024);   // 4 B
    uint32_t* d_rem_k = reinterpret_cast<uint32_t*>(meta + 1028);    // 4 B
    uint32_t* d_cnt_gt = reinterpret_cast<uint32_t*>(meta + 1032);   // 4 B
    uint32_t* d_cnt_eq = reinterpret_cast<uint32_t*>(meta + 1036);   // 4 B
    int32_t* d_eq_ids = reinterpret_cast<int32_t*>(meta + 2048);     // top_k * 4 B

    if (es_internal::launch_kernel_pdl(
            qsa_radix_init_kernel,
            dim3(1u, 1u, 1u),
            dim3((unsigned int)QSA_THREADS, 1u, 1u),
            0, cu_stream,
            d_hist, d_prefix, d_rem_k, d_cnt_gt, d_cnt_eq, (uint32_t)top_k) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    int grid_r = (num_blocks + QSA_THREADS - 1) / QSA_THREADS;
    if (grid_r > 256) grid_r = 256;

    uint32_t prefix_mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (es_internal::launch_kernel_pdl(
                qsa_radix_hist_pass_kernel,
                dim3((unsigned int)grid_r, 1u, 1u),
                dim3((unsigned int)QSA_THREADS, 1u, 1u),
                0, cu_stream,
                scratch_scores, d_hist, d_prefix, num_blocks, shift, prefix_mask) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        if (es_internal::launch_kernel_pdl(
                qsa_radix_step_kernel,
                dim3(1u, 1u, 1u), dim3(32u, 1u, 1u),
                0, cu_stream,
                d_hist, d_prefix, d_rem_k, shift) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        prefix_mask |= (0xFFu << shift);
    }

    if (es_internal::launch_kernel_pdl(
            qsa_radix_collect_kernel,
            dim3((unsigned int)grid_r, 1u, 1u),
            dim3((unsigned int)QSA_THREADS, 1u, 1u),
            0, cu_stream,
            scratch_scores, d_prefix, out_block_ids, out_scores, d_cnt_gt, d_eq_ids, d_cnt_eq, num_blocks, top_k) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    return (es_internal::launch_kernel_pdl(
                qsa_radix_finalize_sort_kernel,
                dim3(1u, 1u, 1u), dim3(1u, 1u, 1u),
                0, cu_stream,
                scratch_scores, out_block_ids, out_scores, d_cnt_gt, d_eq_ids, d_cnt_eq, top_k) == cudaSuccess)
        ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_qsa_sparse_verify_splitk_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    const int32_t* sel_blocks,
    void* out_f16,
    float* scratch_partial_o,
    float* scratch_partial_lse,
    int M,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int top_k,
    int block_tokens,
    int num_splits,
    float sm_scale,
    es_stream_t stream)
{
    if (!q_f16 || !k_cache_f16 || !v_cache_f16 || !sel_blocks || !out_f16 ||
        !scratch_partial_o || !scratch_partial_lse ||
        M <= 0 || M > 65535 || n_heads <= 0 || n_heads > 65535 || n_kv_heads <= 0 ||
        (n_heads % n_kv_heads) != 0 ||
        head_dim <= 0 || (head_dim & (head_dim - 1)) != 0 || head_dim > 256 ||
        top_k <= 0 || block_tokens <= 0 || num_splits <= 0 || !isfinite(sm_scale)) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (es_internal::launch_kernel_pdl(
            qsa_sparse_verify_splitk_pass1_kernel,
            dim3((unsigned int)num_splits, (unsigned int)n_heads, (unsigned int)M),
            dim3((unsigned int)head_dim, 1u, 1u),
            (size_t)head_dim * sizeof(float), cu_stream,
            reinterpret_cast<const half*>(q_f16),
            reinterpret_cast<const half*>(k_cache_f16),
            reinterpret_cast<const half*>(v_cache_f16),
            sel_blocks, scratch_partial_o, scratch_partial_lse,
            M, n_heads, n_kv_heads, head_dim, top_k, block_tokens, num_splits, sm_scale) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    return (es_internal::launch_kernel_pdl(
                qsa_sparse_verify_splitk_combine_kernel,
                dim3((unsigned int)n_heads, (unsigned int)M, 1u),
                dim3((unsigned int)head_dim, 1u, 1u),
                0, cu_stream,
                scratch_partial_o, scratch_partial_lse,
                reinterpret_cast<half*>(out_f16),
                M, n_heads, head_dim, num_splits) == cudaSuccess)
        ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
