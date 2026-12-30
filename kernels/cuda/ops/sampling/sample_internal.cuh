#pragma once

// Shared constants, state struct, inline device helpers, and internal launchers for sample TUs.

#include "es_kernels/ops.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace es_internal_sample {

__device__ __forceinline__ bool raw_topk_better(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    if (ia < 0) return false;
    if (ib < 0) return true;
    return ia < ib;
}

__device__ __forceinline__ float splitmix64_u01(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    // Clamp upper 24 bits to [1, 2^24 - 1] -> [2^-24, 1 - 2^-24] so -log(-log(u)) is strictly finite.
    uint32_t hi24 = (uint32_t)(x >> 40);
    if (hi24 == 0u) hi24 = 1u;
    if (hi24 > 0x00FFFFFFu) hi24 = 0x00FFFFFFu;
    return (float)hi24 * 5.9604644775390625e-8f;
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

template <bool BROADCAST = true>
__device__ __forceinline__ void sample_block_max_idx(
    float val, int32_t idx, float* sh_val, int32_t* sh_idx,
    int num_warps, float* out_val, int32_t* out_idx)
{
    int lane = threadIdx.x & 31, warp_id = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, m);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, m);
        if (ov > val || (ov == val && oi >= 0 && (idx < 0 || oi < idx))) { val = ov; idx = oi; }
    }
    if (lane == 0) { sh_val[warp_id] = val; sh_idx[warp_id] = idx; }
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < num_warps) ? sh_val[lane] : -INFINITY;
        int32_t wi = (lane < num_warps) ? sh_idx[lane] : -1;
        for (int m = (num_warps > 8 ? 16 : 4); m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
            if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            if constexpr (BROADCAST) { sh_val[0] = wv; sh_idx[0] = wi; }
            else { *out_val = wv; *out_idx = wi; }
        }
    }
    if constexpr (BROADCAST) {
        __syncthreads();
        *out_val = sh_val[0];
        *out_idx = sh_idx[0];
    }
}

__device__ __forceinline__ void argmax_accum_elem(
    float lv, int32_t id, float inv_temp,
    float& lmax, int32_t& lmax_id, float& lsum)
{
    if (lv > lmax) {
        lsum = (lsum > 0.0f) ? (lsum * expf((lmax - lv) * inv_temp) + 1.0f) : 1.0f;
        lmax = lv;
        lmax_id = id;
    } else if (lv > -INFINITY) {
        lsum += (lv == lmax) ? 1.0f : expf((lv - lmax) * inv_temp);
    }
}

__device__ __forceinline__ void combine_max_idx_lse(
    float& val, int32_t& idx, float& sum,
    float ov, int32_t oi, float os,
    float inv_temp)
{
    if (os <= 0.0f) {
        if (ov > val || (ov == val && oi >= 0 && (idx < 0 || oi < idx))) {
            val = ov;
            idx = oi;
        }
        return;
    }
    if (sum <= 0.0f) {
        val = ov;
        idx = oi;
        sum = os;
        return;
    }
    if (ov > val) {
        sum = sum * expf((val - ov) * inv_temp) + os;
        val = ov;
        idx = oi;
    } else if (val > ov) {
        sum = sum + os * expf((ov - val) * inv_temp);
    } else {
        sum = sum + os;
        if (oi >= 0 && (idx < 0 || oi < idx)) {
            idx = oi;
        }
    }
}

template <bool BROADCAST = true>
__device__ __forceinline__ void sample_block_max_idx_lse(
    float val, int32_t idx, float sum, float inv_temp,
    float* sh_val, int32_t* sh_idx, float* sh_sum,
    int num_warps, float* out_val, int32_t* out_idx, float* out_sum)
{
    int lane = threadIdx.x & 31, warp_id = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        combine_max_idx_lse(val, idx, sum, __shfl_xor_sync(0xFFFFFFFFu, val, m),
            __shfl_xor_sync(0xFFFFFFFFu, idx, m), __shfl_xor_sync(0xFFFFFFFFu, sum, m), inv_temp);
    }
    if (lane == 0) {
        sh_val[warp_id] = val;
        sh_idx[warp_id] = idx;
        sh_sum[warp_id] = sum;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < num_warps) ? sh_val[lane] : -INFINITY;
        int32_t wi = (lane < num_warps) ? sh_idx[lane] : -1;
        float ws = (lane < num_warps) ? sh_sum[lane] : 0.0f;
        for (int m = (num_warps > 8 ? 16 : 4); m > 0; m >>= 1) {
            combine_max_idx_lse(wv, wi, ws, __shfl_xor_sync(0xFFFFFFFFu, wv, m),
                __shfl_xor_sync(0xFFFFFFFFu, wi, m), __shfl_xor_sync(0xFFFFFFFFu, ws, m), inv_temp);
        }
        if (lane == 0) {
            if constexpr (BROADCAST) {
                sh_val[0] = wv;
                sh_idx[0] = wi;
                sh_sum[0] = ws;
            }
            else {
                *out_val = wv;
                *out_idx = wi;
                *out_sum = ws;
            }
        }
    }
    if constexpr (BROADCAST) {
        __syncthreads();
        *out_val = sh_val[0];
        *out_idx = sh_idx[0];
        *out_sum = sh_sum[0];
    }
}

__device__ __forceinline__ void sample_block_max_idx_lse_min_tid0(
    float val, int32_t idx, float sum, float mn, float inv_temp,
    float* sh_val, int32_t* sh_idx, float* sh_sum, float* sh_min,
    int num_warps, float* out_val, int32_t* out_idx, float* out_sum, float* out_min)
{
    int lane = threadIdx.x & 31, warp_id = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, m));
        combine_max_idx_lse(val, idx, sum, __shfl_xor_sync(0xFFFFFFFFu, val, m),
            __shfl_xor_sync(0xFFFFFFFFu, idx, m), __shfl_xor_sync(0xFFFFFFFFu, sum, m), inv_temp);
    }
    if (lane == 0) {
        sh_val[warp_id] = val;
        sh_idx[warp_id] = idx;
        sh_sum[warp_id] = sum;
        sh_min[warp_id] = mn;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < num_warps) ? sh_val[lane] : -INFINITY;
        int32_t wi = (lane < num_warps) ? sh_idx[lane] : -1;
        float ws = (lane < num_warps) ? sh_sum[lane] : 0.0f;
        float wm = (lane < num_warps) ? sh_min[lane] : INFINITY;
        for (int m = (num_warps > 8 ? 16 : 4); m > 0; m >>= 1) {
            wm = fminf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, m));
            combine_max_idx_lse(wv, wi, ws, __shfl_xor_sync(0xFFFFFFFFu, wv, m),
                __shfl_xor_sync(0xFFFFFFFFu, wi, m), __shfl_xor_sync(0xFFFFFFFFu, ws, m), inv_temp);
        }
        if (lane == 0) {
            *out_val = wv;
            *out_idx = wi;
            *out_sum = ws;
            *out_min = wm;
        }
    }
}

constexpr int ARGMAX_GRID_X = 128;
constexpr int ARGMAX_MAX_BSZ = 128;
constexpr int SAMPLE_HIST_BINS = 256;
constexpr int SAMPLE_CAND_MAX = 1024;

struct SampleRowState {
    float global_max;
    float total_sum;
    float log_z;
    float mass_above;
    float target_mass;
    int32_t argmax_id;
    uint32_t u_lo;
    uint32_t u_hi;
    uint32_t shift;
    uint32_t cnt_above;
    uint32_t cnt_in_bin;
    int32_t tie_cutoff_id;
    int32_t tie_cutoff_cta;
    uint32_t tie_rem_in_cta;
    uint32_t done;
    uint32_t refine_done;
};

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    uint32_t mask = (uint32_t)(-((int32_t)(u >> 31))) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    uint32_t mask = ((o >> 31) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(o ^ mask);
}

__device__ __forceinline__ int sample_clz_u32(uint32_t x) {
    uint32_t r = 0u;
    asm("clz.b32 %0, %1;" : "=r"(r) : "r"(x));
    return static_cast<int>(r);
}

__device__ __forceinline__ uint32_t calc_hist_shift(uint32_t diff) {
    if (diff < (uint32_t)SAMPLE_HIST_BINS) return 0u;
    return 24u - static_cast<uint32_t>(sample_clz_u32(diff));
}

__device__ __forceinline__ float sample_block_min(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xFFFFFFFFu, val, m));
    }
    if (lane == 0) sh_warps[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < num_warps) ? sh_warps[lane] : INFINITY;
        for (int m = 16; m > 0; m >>= 1) {
            t = fminf(t, __shfl_xor_sync(0xFFFFFFFFu, t, m));
        }
        if (lane == 0) sh_warps[0] = t;
    }
    __syncthreads();
    return sh_warps[0];
}

void launch_argmax_f32(
    const float* logits, int32_t* d_out_tokens, float* d_out_logprobs,
    int32_t bsz, int32_t vocab_size, float inv_temp, cudaStream_t stream);

void launch_sample_topk32(
    const float* logits, int32_t* d_out_tokens, float* d_out_logprobs,
    int32_t vocab_size, float inv_temp, int32_t top_k, float top_p,
    uint64_t rng_seed, cudaStream_t stream);

void launch_sample_top_k_p_fallback(
    const float* logits, int32_t* d_out_tokens, float* d_out_logprobs,
    int32_t bsz, int32_t vocab_size, float temperature,
    int32_t top_k, float top_p, uint64_t rng_seed, cudaStream_t stream);

void launch_top_k_p_filter_fallback(
    float* logits, int32_t rows, int32_t vocab_size,
    float inv_temp, int32_t top_k, float top_p, cudaStream_t stream);

}  // namespace es_internal_sample
