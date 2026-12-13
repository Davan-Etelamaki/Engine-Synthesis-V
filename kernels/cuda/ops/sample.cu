#include "es_kernels/ops.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>

namespace {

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
    if constexpr (BROADCAST) { __syncthreads(); *out_val = sh_val[0]; *out_idx = sh_idx[0]; }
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
    if (lane == 0) { sh_val[warp_id] = val; sh_idx[warp_id] = idx; sh_sum[warp_id] = sum; }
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
            if constexpr (BROADCAST) { sh_val[0] = wv; sh_idx[0] = wi; sh_sum[0] = ws; }
            else { *out_val = wv; *out_idx = wi; *out_sum = ws; }
        }
    }
    if constexpr (BROADCAST) { __syncthreads(); *out_val = sh_val[0]; *out_idx = sh_idx[0]; *out_sum = sh_sum[0]; }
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
    if (lane == 0) { sh_val[warp_id] = val; sh_idx[warp_id] = idx; sh_sum[warp_id] = sum; sh_min[warp_id] = mn; }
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
        if (lane == 0) { *out_val = wv; *out_idx = wi; *out_sum = ws; *out_min = wm; }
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
    uint32_t done;
    uint32_t refine_done;
};

__device__ float g_argmax_partial_val[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
__device__ int32_t g_argmax_partial_idx[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
__device__ float g_argmax_partial_sum[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
__device__ float g_sample_partial_min[ARGMAX_MAX_BSZ * ARGMAX_GRID_X];
__device__ float g_sample_hist_mass[ARGMAX_MAX_BSZ * SAMPLE_HIST_BINS];
__device__ uint32_t g_sample_hist_cnt[ARGMAX_MAX_BSZ * SAMPLE_HIST_BINS];
__device__ SampleRowState g_sample_state[ARGMAX_MAX_BSZ];
__device__ float g_sample_cand_val[ARGMAX_MAX_BSZ * SAMPLE_CAND_MAX];
__device__ int32_t g_sample_cand_id[ARGMAX_MAX_BSZ * SAMPLE_CAND_MAX];
__device__ uint32_t g_sample_strict_cnt[ARGMAX_MAX_BSZ];
__device__ uint32_t g_sample_bnd_cnt[ARGMAX_MAX_BSZ];

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    uint32_t mask = (uint32_t)(-((int32_t)(u >> 31))) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint32_t calc_hist_shift(uint32_t diff) {
    if (diff < (uint32_t)SAMPLE_HIST_BINS) return 0u;
    return (uint32_t)(24 - __clz(diff));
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

template <bool NEED_LOGPROB>
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp)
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
            g_argmax_partial_val[out_off] = best_v;
            g_argmax_partial_idx[out_off] = best_i;
            g_argmax_partial_sum[out_off] = best_s;
        }
    } else {
        sample_block_max_idx<false>(lmax, lmax_id, sh_val, sh_idx, num_warps, &best_v, &best_i);
        if (tid == 0) {
            int out_off = b * ARGMAX_GRID_X + cta;
            g_argmax_partial_val[out_off] = best_v;
            g_argmax_partial_idx[out_off] = best_i;
        }
    }
}

template <bool NEED_LOGPROB>
__global__ void argmax_stage2_kernel(
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    float inv_temp)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = blockDim.x >> 5;
    int base = b * ARGMAX_GRID_X;

    float v = (tid < ARGMAX_GRID_X) ? g_argmax_partial_val[base + tid] : -INFINITY;
    int32_t idx = (tid < ARGMAX_GRID_X) ? g_argmax_partial_idx[base + tid] : -1;

    float gmax = -INFINITY;
    int32_t gid = -1;
    if constexpr (NEED_LOGPROB) {
        float s = (tid < ARGMAX_GRID_X) ? g_argmax_partial_sum[base + tid] : 0.0f;
        float gsum = 0.0f;
        sample_block_max_idx_lse<false>(
            v, idx, s, inv_temp,
            sh_val, sh_idx, sh_sum, num_warps,
            &gmax, &gid, &gsum);
        if (tid == 0) {
            if (d_out_tokens) d_out_tokens[b] = (gid >= 0) ? gid : 0;
            if (d_out_logprobs) {
                d_out_logprobs[b] = -logf(fmaxf(gsum, 1e-20f));
            }
        }
    } else {
        sample_block_max_idx<false>(v, idx, sh_val, sh_idx, num_warps, &gmax, &gid);
        if (tid == 0) {
            if (d_out_tokens) d_out_tokens[b] = (gid >= 0) ? gid : 0;
        }
    }
}

__global__ void sample_stats_stage1_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];
    __shared__ float sh_min[32];

    const int b = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    const float* row = logits + (int64_t)b * vocab_size;

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);

    float lmax = -INFINITY;
    int32_t lmax_id = -1;
    float lsum = 0.0f;
    float lmin = INFINITY;

    auto process_elem = [&](float lv, int32_t id) {
        if (isfinite(lv)) {
            argmax_accum_elem(lv, id, inv_temp, lmax, lmax_id, lsum);
            lmin = fminf(lmin, lv);
        }
    };

    if (c_start < c_end) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(row + c_start);
        int head_rem = (int)((16u - (base_addr & 15u)) & 15u);
        bool can_vec = ((head_rem & 3) == 0);
        if (can_vec) {
            int head_elems = head_rem >> 2;
            int vec_start = min(c_end, c_start + head_elems);
            for (int v = c_start + tid; v < vec_start; v += blockDim.x) {
                process_elem(row[v], v);
            }
            int vec_n = (c_end - vec_start) >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(row + vec_start);
            for (int vi = tid; vi < vec_n; vi += blockDim.x) {
                float4 v4 = ptr4[vi];
                int base = vec_start + (vi << 2);
                process_elem(v4.x, base);
                process_elem(v4.y, base + 1);
                process_elem(v4.z, base + 2);
                process_elem(v4.w, base + 3);
            }
            int tail_start = vec_start + (vec_n << 2);
            for (int v = tail_start + tid; v < c_end; v += blockDim.x) {
                process_elem(row[v], v);
            }
        } else {
            for (int v = c_start + tid; v < c_end; v += blockDim.x) {
                process_elem(row[v], v);
            }
        }
    }

    float best_v = -INFINITY;
    int32_t best_i = -1;
    float best_s = 0.0f;
    float best_min = INFINITY;
    sample_block_max_idx_lse_min_tid0(
        lmax, lmax_id, lsum, lmin, inv_temp,
        sh_val, sh_idx, sh_sum, sh_min, num_warps,
        &best_v, &best_i, &best_s, &best_min);
    if (tid == 0) {
        const int out_off = b * ARGMAX_GRID_X + cta;
        g_argmax_partial_val[out_off] = best_v;
        g_argmax_partial_idx[out_off] = best_i;
        g_argmax_partial_sum[out_off] = best_s;
        g_sample_partial_min[out_off] = best_min;
    }
}

__global__ void sample_pure_temp_stage2_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    int32_t vocab_size,
    float inv_temp,
    uint64_t rng_seed)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];
    __shared__ float sh_cta_w[ARGMAX_GRID_X];
    __shared__ float sh_w[256];
    __shared__ int32_t sh_target_cta;
    __shared__ float sh_u_rem;
    __shared__ int32_t sh_chosen;
    __shared__ int32_t sh_done;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    const int base = b * ARGMAX_GRID_X;

    float v = (tid < ARGMAX_GRID_X) ? g_argmax_partial_val[base + tid] : -INFINITY;
    int32_t idx = (tid < ARGMAX_GRID_X) ? g_argmax_partial_idx[base + tid] : -1;
    float s = (tid < ARGMAX_GRID_X) ? g_argmax_partial_sum[base + tid] : 0.0f;

    float gmax = -INFINITY;
    int32_t gid = -1;
    float gsum = 0.0f;
    sample_block_max_idx_lse(
        v, idx, s, inv_temp,
        sh_val, sh_idx, sh_sum, num_warps,
        &gmax, &gid, &gsum);

    if (tid < ARGMAX_GRID_X) {
        sh_cta_w[tid] = (s > 0.0f && isfinite(v) && isfinite(gmax))
                            ? (s * expf((v - gmax) * inv_temp))
                            : 0.0f;
    }
    __syncthreads();

    if (!isfinite(gmax) || gsum <= 0.0f || gid < 0) {
        if (tid == 0) {
            if (d_out_tokens) d_out_tokens[b] = (gid >= 0) ? gid : 0;
            if (d_out_logprobs) d_out_logprobs[b] = 0.0f;
        }
        return;
    }

    if (tid == 0) {
        float u_target = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL)) * gsum;
        float pref = 0.0f;
        int32_t t_cta = ARGMAX_GRID_X - 1;
        float rem = 0.0f;
        for (int c = 0; c < ARGMAX_GRID_X; ++c) {
            float cw = sh_cta_w[c];
            if (pref + cw >= u_target && cw > 0.0f) {
                t_cta = c;
                rem = u_target - pref;
                break;
            }
            pref += cw;
        }
        sh_target_cta = t_cta;
        sh_u_rem = rem;
        sh_chosen = gid;
        sh_done = 0;
    }
    __syncthreads();

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = sh_target_cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);
    const float* row = logits + (int64_t)b * vocab_size;
    float pref = 0.0f;
    const float u_rem = sh_u_rem;

    for (int pos = c_start; pos < c_end; pos += blockDim.x) {
        int tok = pos + tid;
        float w = 0.0f;
        if (tok < c_end) {
            float lv = row[tok];
            if (isfinite(lv)) w = expf((lv - gmax) * inv_temp);
        }
        sh_w[tid] = w;
        __syncthreads();
        if (tid == 0) {
            for (int j = 0; j < blockDim.x && (pos + j) < c_end; ++j) {
                pref += sh_w[j];
                if (pref >= u_rem) {
                    sh_chosen = pos + j;
                    sh_done = 1;
                    break;
                }
            }
        }
        __syncthreads();
        if (sh_done) break;
    }

    if (tid == 0) {
        int32_t chosen = sh_chosen;
        float log_z = gmax * inv_temp + logf(fmaxf(gsum, 1e-20f));
        d_out_tokens[b] = chosen;
        if (d_out_logprobs) {
            d_out_logprobs[b] = row[chosen] * inv_temp - log_z;
        }
    }
}

__global__ void sample_stats_stage2_kernel(
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    float inv_temp,
    float top_p)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];
    __shared__ float sh_min[32];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    const int base = b * ARGMAX_GRID_X;

    // Clear per-row histogram buffers for the upcoming pass.
    if (tid < SAMPLE_HIST_BINS) {
        g_sample_hist_mass[b * SAMPLE_HIST_BINS + tid] = 0.0f;
        g_sample_hist_cnt[b * SAMPLE_HIST_BINS + tid] = 0u;
    }

    float v = (tid < ARGMAX_GRID_X) ? g_argmax_partial_val[base + tid] : -INFINITY;
    int32_t idx = (tid < ARGMAX_GRID_X) ? g_argmax_partial_idx[base + tid] : -1;
    float s = (tid < ARGMAX_GRID_X) ? g_argmax_partial_sum[base + tid] : 0.0f;
    float mn = (tid < ARGMAX_GRID_X) ? g_sample_partial_min[base + tid] : INFINITY;

    float gmax = -INFINITY;
    int32_t gid = -1;
    float gsum = 0.0f;
    float gmin = INFINITY;
    sample_block_max_idx_lse_min_tid0(
        v, idx, s, mn, inv_temp,
        sh_val, sh_idx, sh_sum, sh_min, num_warps,
        &gmax, &gid, &gsum, &gmin);

    if (tid == 0) {
        g_sample_strict_cnt[b] = 0u;
        g_sample_bnd_cnt[b] = 0u;
        SampleRowState st;
        st.global_max = gmax;
        st.total_sum = gsum;
        st.log_z = gmax * inv_temp + logf(fmaxf(gsum, 1e-20f));
        st.mass_above = 0.0f;
        st.target_mass = ((top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f) * gsum;
        st.argmax_id = gid;
        st.cnt_above = 0u;
        st.cnt_in_bin = 0u;
        if (!isfinite(gmax) || !isfinite(gmin) || gsum <= 0.0f || gid < 0) {
            st.u_lo = 0u;
            st.u_hi = 0u;
            st.shift = 0u;
            st.done = 1u;
            st.refine_done = 1u;
            if (d_out_tokens) d_out_tokens[b] = (gid >= 0) ? gid : 0;
            if (d_out_logprobs) d_out_logprobs[b] = 0.0f;
        } else {
            st.u_hi = float_to_ordered_u32(gmax);
            st.u_lo = float_to_ordered_u32(gmin);
            st.shift = calc_hist_shift(st.u_hi - st.u_lo);
            st.done = 0u;
            st.refine_done = (st.u_lo == st.u_hi) ? 1u : 0u;
        }
        g_sample_state[b] = st;
    }
}

template <bool IS_TOPP>
__global__ void sample_hist_pass_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp)
{
    __shared__ float sh_mass[SAMPLE_HIST_BINS];
    __shared__ uint32_t sh_cnt[SAMPLE_HIST_BINS];

    const int b = blockIdx.y;
    const SampleRowState st = g_sample_state[b];
    if (st.done || st.refine_done) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_lo = st.u_lo;
    const uint32_t u_hi = st.u_hi;
    const uint32_t shift = st.shift;
    const float gmax = st.global_max;

    if constexpr (IS_TOPP) {
        sh_mass[tid] = 0.0f;
    } else {
        sh_cnt[tid] = 0u;
    }
    __syncthreads();

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);

    auto accum = [&](float lv) {
        if (isfinite(lv)) {
            uint32_t u = float_to_ordered_u32(lv);
            if (u >= u_lo && u <= u_hi) {
                uint32_t bin = (u_hi - u) >> shift;
                if constexpr (IS_TOPP) {
                    atomicAdd(&sh_mass[bin], expf((lv - gmax) * inv_temp));
                } else {
                    atomicAdd(&sh_cnt[bin], 1u);
                }
            }
        }
    };

    if (c_start < c_end) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(row + c_start);
        int head_rem = (int)((16u - (base_addr & 15u)) & 15u);
        if ((head_rem & 3) == 0) {
            int head_elems = head_rem >> 2;
            int vec_start = min(c_end, c_start + head_elems);
            for (int v = c_start + tid; v < vec_start; v += blockDim.x) {
                accum(row[v]);
            }
            int vec_n = (c_end - vec_start) >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(row + vec_start);
            for (int vi = tid; vi < vec_n; vi += blockDim.x) {
                float4 v4 = ptr4[vi];
                accum(v4.x);
                accum(v4.y);
                accum(v4.z);
                accum(v4.w);
            }
            int tail_start = vec_start + (vec_n << 2);
            for (int v = tail_start + tid; v < c_end; v += blockDim.x) {
                accum(row[v]);
            }
        } else {
            for (int v = c_start + tid; v < c_end; v += blockDim.x) {
                accum(row[v]);
            }
        }
    }
    __syncthreads();

    if constexpr (IS_TOPP) {
        float m = sh_mass[tid];
        if (m > 0.0f) {
            atomicAdd(&g_sample_hist_mass[b * SAMPLE_HIST_BINS + tid], m);
        }
    } else {
        uint32_t c = sh_cnt[tid];
        if (c > 0u) {
            atomicAdd(&g_sample_hist_cnt[b * SAMPLE_HIST_BINS + tid], c);
        }
    }
}

template <bool IS_TOPP>
__global__ void sample_hist_step_kernel(int32_t top_k)
{
    __shared__ float sh_mass[SAMPLE_HIST_BINS];
    __shared__ uint32_t sh_cnt[SAMPLE_HIST_BINS];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState* st_ptr = &g_sample_state[b];
    if (st_ptr->done || st_ptr->refine_done) return;

    if constexpr (IS_TOPP) {
        sh_mass[tid] = g_sample_hist_mass[b * SAMPLE_HIST_BINS + tid];
        g_sample_hist_mass[b * SAMPLE_HIST_BINS + tid] = 0.0f;
    } else {
        sh_cnt[tid] = g_sample_hist_cnt[b * SAMPLE_HIST_BINS + tid];
        g_sample_hist_cnt[b * SAMPLE_HIST_BINS + tid] = 0u;
    }
    __syncthreads();

    if (tid == 0) {
        SampleRowState* st = &g_sample_state[b];
        uint32_t u_lo = st->u_lo;
        uint32_t u_hi = st->u_hi;
        uint32_t shift = st->shift;
        if constexpr (IS_TOPP) {
            float mass_above = st->mass_above;
            float target_mass = st->target_mass;
            float cum = mass_above;
            int b_cut = -1;
            int last_nz = 0;
            #pragma unroll 1
            for (int i = 0; i < SAMPLE_HIST_BINS; ++i) {
                float mi = sh_mass[i];
                if (mi > 0.0f) last_nz = i;
                if (cum + mi >= target_mass) {
                    b_cut = i;
                    break;
                }
                cum += mi;
            }
            if (b_cut < 0) {
                b_cut = last_nz;
                cum = mass_above;
                #pragma unroll 1
                for (int i = 0; i < b_cut; ++i) cum += sh_mass[i];
            }
            st->mass_above = cum;
            uint64_t hi_off = (uint64_t)b_cut << shift;
            uint64_t lo_off = (((uint64_t)(b_cut + 1) << shift) - 1ULL);
            uint32_t new_hi = (uint32_t)((uint64_t)u_hi - hi_off);
            uint32_t new_lo = ((uint64_t)(u_hi - u_lo) >= lo_off)
                                  ? (uint32_t)((uint64_t)u_hi - lo_off)
                                  : u_lo;
            st->u_hi = new_hi;
            st->u_lo = new_lo;
            st->shift = calc_hist_shift(new_hi - new_lo);
            if (new_lo == new_hi) st->refine_done = 1u;
        } else {
            uint32_t cnt_above = st->cnt_above;
            uint32_t total_in_range = 0u;
            #pragma unroll 1
            for (int i = 0; i < SAMPLE_HIST_BINS; ++i) total_in_range += sh_cnt[i];
            if (cnt_above + total_in_range <= (uint32_t)top_k) {
                st->cnt_above = 0u;
                st->cnt_in_bin = cnt_above + total_in_range;
                st->u_hi = float_to_ordered_u32(st->global_max);
                st->shift = 0u;
                st->refine_done = 1u;
            } else {
                uint32_t cum = cnt_above;
                int b_cut = SAMPLE_HIST_BINS - 1;
                #pragma unroll 1
                for (int i = 0; i < SAMPLE_HIST_BINS; ++i) {
                    uint32_t ci = sh_cnt[i];
                    if (cum + ci >= (uint32_t)top_k) {
                        b_cut = i;
                        break;
                    }
                    cum += ci;
                }
                st->cnt_above = cum;
                st->cnt_in_bin = sh_cnt[b_cut];
                uint64_t hi_off = (uint64_t)b_cut << shift;
                uint64_t lo_off = (((uint64_t)(b_cut + 1) << shift) - 1ULL);
                uint32_t new_hi = (uint32_t)((uint64_t)u_hi - hi_off);
                uint32_t new_lo = ((uint64_t)(u_hi - u_lo) >= lo_off)
                                      ? (uint32_t)((uint64_t)u_hi - lo_off)
                                      : u_lo;
                st->u_hi = new_hi;
                st->u_lo = new_lo;
                st->shift = calc_hist_shift(new_hi - new_lo);
                if (new_lo == new_hi) st->refine_done = 1u;
            }
        }
    }
}

__global__ void sample_top_p_cta_mass_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp)
{
    __shared__ float sh_warps[32];

    const int b = blockIdx.y;
    const SampleRowState st = g_sample_state[b];
    if (st.done) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    const float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_tau = st.u_lo;
    const float gmax = st.global_max;

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);

    float local_sum = 0.0f;
    auto accum = [&](float lv) {
        if (isfinite(lv) && float_to_ordered_u32(lv) >= u_tau) {
            local_sum += expf((lv - gmax) * inv_temp);
        }
    };

    if (c_start < c_end) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(row + c_start);
        int head_rem = (int)((16u - (base_addr & 15u)) & 15u);
        if ((head_rem & 3) == 0) {
            int head_elems = head_rem >> 2;
            int vec_start = min(c_end, c_start + head_elems);
            for (int v = c_start + tid; v < vec_start; v += blockDim.x) {
                accum(row[v]);
            }
            int vec_n = (c_end - vec_start) >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(row + vec_start);
            for (int vi = tid; vi < vec_n; vi += blockDim.x) {
                float4 v4 = ptr4[vi];
                accum(v4.x);
                accum(v4.y);
                accum(v4.z);
                accum(v4.w);
            }
            int tail_start = vec_start + (vec_n << 2);
            for (int v = tail_start + tid; v < c_end; v += blockDim.x) {
                accum(row[v]);
            }
        } else {
            for (int v = c_start + tid; v < c_end; v += blockDim.x) {
                accum(row[v]);
            }
        }
    }

    float cta_mass = sample_block_sum(local_sum, sh_warps, num_warps);
    if (tid == 0) {
        g_argmax_partial_sum[b * ARGMAX_GRID_X + cta] = cta_mass;
    }
}

__global__ void sample_top_p_select_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    int32_t vocab_size,
    float inv_temp,
    uint64_t rng_seed)
{
    __shared__ float sh_cta_w[ARGMAX_GRID_X];
    __shared__ float sh_w[256];
    __shared__ int32_t sh_target_cta;
    __shared__ float sh_u_rem;
    __shared__ int32_t sh_chosen;
    __shared__ int32_t sh_done;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState st = g_sample_state[b];
    if (st.done) return;

    if (tid < ARGMAX_GRID_X) {
        sh_cta_w[tid] = g_argmax_partial_sum[b * ARGMAX_GRID_X + tid];
    }
    __syncthreads();

    if (tid == 0) {
        float kept_mass = 0.0f;
        for (int c = 0; c < ARGMAX_GRID_X; ++c) kept_mass += sh_cta_w[c];
        float u_target = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL)) * kept_mass;
        float pref = 0.0f;
        int32_t t_cta = ARGMAX_GRID_X - 1;
        float rem = 0.0f;
        for (int c = 0; c < ARGMAX_GRID_X; ++c) {
            float cw = sh_cta_w[c];
            if (pref + cw >= u_target && cw > 0.0f) {
                t_cta = c;
                rem = u_target - pref;
                break;
            }
            pref += cw;
        }
        sh_target_cta = t_cta;
        sh_u_rem = rem;
        sh_chosen = st.argmax_id;
        sh_done = (kept_mass <= 0.0f) ? 1 : 0;
    }
    __syncthreads();

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = sh_target_cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);
    const float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_tau = st.u_lo;
    const float gmax = st.global_max;
    const float u_rem = sh_u_rem;
    float pref = 0.0f;

    if (!sh_done) {
        for (int pos = c_start; pos < c_end; pos += blockDim.x) {
            int tok = pos + tid;
            float w = 0.0f;
            if (tok < c_end) {
                float lv = row[tok];
                if (isfinite(lv) && float_to_ordered_u32(lv) >= u_tau) {
                    w = expf((lv - gmax) * inv_temp);
                }
            }
            sh_w[tid] = w;
            __syncthreads();
            if (tid == 0) {
                for (int j = 0; j < blockDim.x && (pos + j) < c_end; ++j) {
                    pref += sh_w[j];
                    if (pref >= u_rem) {
                        sh_chosen = pos + j;
                        sh_done = 1;
                        break;
                    }
                }
            }
            __syncthreads();
            if (sh_done) break;
        }
    }

    if (tid == 0) {
        int32_t chosen = sh_chosen;
        d_out_tokens[b] = chosen;
        if (d_out_logprobs) {
            d_out_logprobs[b] = row[chosen] * inv_temp - st.log_z;
        }
    }
}

__global__ void sample_topk_collect_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size)
{
    const int b = blockIdx.y;
    const SampleRowState st = g_sample_state[b];
    if (st.done) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_lo = st.u_lo;
    const uint32_t u_hi = st.u_hi;
    const uint32_t cnt_above = st.cnt_above;
    const int cand_base = b * SAMPLE_CAND_MAX;

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);

    auto collect = [&](float lv, int32_t id) {
        if (isfinite(lv)) {
            uint32_t u = float_to_ordered_u32(lv);
            if (u > u_hi) {
                uint32_t pos = atomicAdd(&g_sample_strict_cnt[b], 1u);
                if (pos < cnt_above && pos < (uint32_t)SAMPLE_CAND_MAX) {
                    g_sample_cand_val[cand_base + pos] = lv;
                    g_sample_cand_id[cand_base + pos] = id;
                }
            } else if (u >= u_lo) {
                uint32_t pos = atomicAdd(&g_sample_bnd_cnt[b], 1u);
                uint32_t slot = cnt_above + pos;
                if (slot < (uint32_t)SAMPLE_CAND_MAX) {
                    g_sample_cand_val[cand_base + slot] = lv;
                    g_sample_cand_id[cand_base + slot] = id;
                }
            }
        }
    };

    if (c_start < c_end) {
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(row + c_start);
        int head_rem = (int)((16u - (base_addr & 15u)) & 15u);
        if ((head_rem & 3) == 0) {
            int head_elems = head_rem >> 2;
            int vec_start = min(c_end, c_start + head_elems);
            for (int v = c_start + tid; v < vec_start; v += blockDim.x) {
                collect(row[v], v);
            }
            int vec_n = (c_end - vec_start) >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(row + vec_start);
            for (int vi = tid; vi < vec_n; vi += blockDim.x) {
                float4 v4 = ptr4[vi];
                int base = vec_start + (vi << 2);
                collect(v4.x, base);
                collect(v4.y, base + 1);
                collect(v4.z, base + 2);
                collect(v4.w, base + 3);
            }
            int tail_start = vec_start + (vec_n << 2);
            for (int v = tail_start + tid; v < c_end; v += blockDim.x) {
                collect(row[v], v);
            }
        } else {
            for (int v = c_start + tid; v < c_end; v += blockDim.x) {
                collect(row[v], v);
            }
        }
    }
}

__global__ void sample_topk_finalize_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_logprobs,
    int32_t vocab_size,
    float inv_temp,
    int32_t top_k,
    float top_p,
    uint64_t rng_seed)
{
    __shared__ float sh_cand_val[SAMPLE_CAND_MAX];
    __shared__ int32_t sh_cand_id[SAMPLE_CAND_MAX];
    __shared__ float sh_sel_prob[256];
    __shared__ int32_t sh_sel_id[256];
    __shared__ uint32_t sh_cnt[SAMPLE_HIST_BINS];
    __shared__ uint32_t sh_exact_u;
    __shared__ int32_t sh_n_cand;
    __shared__ uint32_t sh_tie_rem;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState st = g_sample_state[b];
    if (st.done) return;

    const float* row = logits + (int64_t)b * vocab_size;
    const int cand_base = b * SAMPLE_CAND_MAX;
    const uint32_t strict_n = min(g_sample_strict_cnt[b], st.cnt_above);
    const uint32_t bnd_total = g_sample_bnd_cnt[b];

    int total_n = 0;
    if (st.cnt_above + bnd_total <= (uint32_t)SAMPLE_CAND_MAX) {
        // Fast path: all strict + boundary candidates fit in g_sample_cand.
        total_n = (int)(strict_n + bnd_total);
        for (int i = tid; i < (int)strict_n; i += blockDim.x) {
            sh_cand_val[i] = g_sample_cand_val[cand_base + i];
            sh_cand_id[i] = g_sample_cand_id[cand_base + i];
        }
        for (int i = tid; i < (int)bnd_total; i += blockDim.x) {
            sh_cand_val[strict_n + i] = g_sample_cand_val[cand_base + st.cnt_above + i];
            sh_cand_id[strict_n + i] = g_sample_cand_id[cand_base + st.cnt_above + i];
        }
        __syncthreads();
    } else {
        // Boundary tie overflow path: after 3 radix passes u_hi - u_lo <= 255 ULPs.
        for (int i = tid; i < (int)strict_n; i += blockDim.x) {
            sh_cand_val[i] = g_sample_cand_val[cand_base + i];
            sh_cand_id[i] = g_sample_cand_id[cand_base + i];
        }
        sh_cnt[tid] = 0u;
        __syncthreads();

        const uint32_t u_lo = st.u_lo;
        const uint32_t u_hi = st.u_hi;
        if (u_lo < u_hi) {
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                float lv = row[v];
                if (isfinite(lv)) {
                    uint32_t u = float_to_ordered_u32(lv);
                    if (u >= u_lo && u <= u_hi) {
                        atomicAdd(&sh_cnt[u_hi - u], 1u);
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t cum = strict_n;
            uint32_t u_ex = u_lo;
            if (u_lo < u_hi) {
                uint32_t diff = u_hi - u_lo;
                for (uint32_t d = 0; d <= diff; ++d) {
                    if (cum + sh_cnt[d] >= (uint32_t)top_k) {
                        u_ex = u_hi - d;
                        break;
                    }
                    cum += sh_cnt[d];
                }
            }
            sh_exact_u = u_ex;
            sh_n_cand = (int)strict_n;
            sh_tie_rem = ((uint32_t)top_k > cum) ? ((uint32_t)top_k - cum) : 0u;
        }
        __syncthreads();

        const uint32_t u_ex = sh_exact_u;
        for (int pos = 0; pos < vocab_size; pos += blockDim.x) {
            int v = pos + tid;
            float lv = (v < vocab_size) ? row[v] : -INFINITY;
            uint32_t u = isfinite(lv) ? float_to_ordered_u32(lv) : 0u;
            int flag = 0;
            if (v < vocab_size && isfinite(lv)) {
                if (u > u_ex && u <= u_hi) flag = 2;
                else if (u == u_ex) flag = 1;
            }
            sh_cnt[tid] = (uint32_t)flag;
            __syncthreads();
            if (tid == 0) {
                for (int j = 0; j < blockDim.x && (pos + j) < vocab_size; ++j) {
                    uint32_t f = sh_cnt[j];
                    if (f == 2u && sh_n_cand < SAMPLE_CAND_MAX) {
                        int slot = sh_n_cand++;
                        sh_cand_val[slot] = row[pos + j];
                        sh_cand_id[slot] = pos + j;
                    } else if (f == 1u && sh_tie_rem > 0u && sh_n_cand < SAMPLE_CAND_MAX) {
                        int slot = sh_n_cand++;
                        sh_cand_val[slot] = row[pos + j];
                        sh_cand_id[slot] = pos + j;
                        --sh_tie_rem;
                    }
                }
            }
            __syncthreads();
            if (sh_n_cand >= top_k && sh_tie_rem == 0u && u_ex == u_hi) break;
        }
        total_n = sh_n_cand;
    }

    const int k_eff = min(top_k, total_n);
    if (k_eff <= 0) {
        if (tid == 0) {
            d_out_tokens[b] = (st.argmax_id >= 0) ? st.argmax_id : 0;
            if (d_out_logprobs) d_out_logprobs[b] = 0.0f;
        }
        return;
    }

    // Block bitonic sort over n_pow2 <= SAMPLE_CAND_MAX in descending (logit, -id) order.
    int n_pow2 = 1;
    while (n_pow2 < total_n && n_pow2 < SAMPLE_CAND_MAX) n_pow2 <<= 1;
    for (int i = total_n + tid; i < n_pow2; i += blockDim.x) {
        sh_cand_val[i] = -INFINITY;
        sh_cand_id[i] = -1;
    }
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0);
                    const float vi = sh_cand_val[i];
                    const int32_t ii = sh_cand_id[i];
                    const float vj = sh_cand_val[ixj];
                    const int32_t ij = sh_cand_id[ixj];
                    const bool j_better = raw_topk_better(vj, ij, vi, ii);
                    if (desc ? j_better : (!j_better && (vj != vi || ij != ii))) {
                        sh_cand_val[i] = vj;
                        sh_cand_id[i] = ij;
                        sh_cand_val[ixj] = vi;
                        sh_cand_id[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < k_eff) {
        sh_sel_id[tid] = sh_cand_id[tid];
        sh_sel_prob[tid] = expf((sh_cand_val[tid] - st.global_max) * inv_temp);
    }
    __syncthreads();

    if (tid == 0) {
        float cand_sum = 0.0f;
        for (int k = 0; k < k_eff; ++k) cand_sum += sh_sel_prob[k];
        float p_cut = (top_p > 0.0f && top_p < 1.0f) ? (top_p * cand_sum) : cand_sum;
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
        float u = splitmix64_u01(rng_seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL + 1ULL)) * kept_sum;
        float cdf = 0.0f;
        int32_t chosen = sh_sel_id[0];
        for (int k = 0; k < keep_n; ++k) {
            cdf += sh_sel_prob[k];
            if (cdf >= u) {
                chosen = sh_sel_id[k];
                break;
            }
        }
        if (chosen < 0) chosen = (st.argmax_id >= 0) ? st.argmax_id : 0;
        d_out_tokens[b] = chosen;
        if (d_out_logprobs) {
            d_out_logprobs[b] = row[chosen] * inv_temp - st.log_z;
        }
    }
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
        sh_cnt[s] = 0;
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
        cnts[s] = 0;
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
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    const size_t need_elems = (size_t)bsz * (size_t)table_cap;
    static std::mutex mu;
    static int32_t* d_keys[16] = {};
    static int32_t* d_cnts[16] = {};
    static size_t caps[16] = {};
    std::lock_guard<std::mutex> lock(mu);
    if (caps[dev] >= need_elems) {
        *out_keys = d_keys[dev];
        *out_cnts = d_cnts[dev];
        return true;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (d_keys[dev] || d_cnts[dev]) {
        cudaStreamSynchronize(stream);
        if (d_keys[dev]) { cudaFree(d_keys[dev]); d_keys[dev] = nullptr; }
        if (d_cnts[dev]) { cudaFree(d_cnts[dev]); d_cnts[dev] = nullptr; }
        caps[dev] = 0;
    }
    int32_t* pk = nullptr;
    int32_t* pc = nullptr;
    if (cudaMalloc(&pk, need_elems * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&pc, need_elems * sizeof(int32_t)) != cudaSuccess) {
        if (pk) cudaFree(pk);
        if (pc) cudaFree(pc);
        return false;
    }
    d_keys[dev] = pk;
    d_cnts[dev] = pc;
    caps[dev] = need_elems;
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
            d_out_tokens[b] = 0;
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
        float mid = 0.5f * (lo + hi);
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
    int32_t vocab_size)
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
        g_argmax_partial_val[row * ARGMAX_GRID_X + cta] = bmax;
    }
}

__global__ void min_p_max_stage2_kernel()
{
    __shared__ float sh_warps[32];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);
    const float v = (tid < ARGMAX_GRID_X) ? g_argmax_partial_val[row * ARGMAX_GRID_X + tid] : -INFINITY;
    float gmax = sample_block_max(v, sh_warps, num_warps);
    if (tid == 0) {
        g_argmax_partial_val[row * ARGMAX_GRID_X] = gmax;
    }
}

__global__ void min_p_apply_kernel(
    float* __restrict__ logits,
    int32_t vocab_size,
    float log_min_p_div_inv_temp)
{
    const int row = (int)blockIdx.y;
    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float max_logit = g_argmax_partial_val[row * ARGMAX_GRID_X];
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
        logits[tok] += d_deltas[idx];
    }
}

__global__ void sample_topk_filter_resolve_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    float inv_temp,
    int32_t top_k,
    float top_p)
{
    __shared__ float sh_cand_val[SAMPLE_CAND_MAX];
    __shared__ int32_t sh_cand_id[SAMPLE_CAND_MAX];
    __shared__ float sh_sel_prob[256];
    __shared__ uint32_t sh_cnt[SAMPLE_HIST_BINS];
    __shared__ uint32_t sh_exact_u;
    __shared__ int32_t sh_n_cand;
    __shared__ uint32_t sh_tie_rem;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const SampleRowState st = g_sample_state[b];
    if (st.done) return;

    const float* row = logits + (int64_t)b * vocab_size;
    const int cand_base = b * SAMPLE_CAND_MAX;
    const uint32_t strict_n = min(g_sample_strict_cnt[b], st.cnt_above);
    const uint32_t bnd_total = g_sample_bnd_cnt[b];

    int total_n = 0;
    if (st.cnt_above + bnd_total <= (uint32_t)SAMPLE_CAND_MAX) {
        total_n = (int)(strict_n + bnd_total);
        for (int i = tid; i < (int)strict_n; i += blockDim.x) {
            sh_cand_val[i] = g_sample_cand_val[cand_base + i];
            sh_cand_id[i] = g_sample_cand_id[cand_base + i];
        }
        for (int i = tid; i < (int)bnd_total; i += blockDim.x) {
            sh_cand_val[strict_n + i] = g_sample_cand_val[cand_base + st.cnt_above + i];
            sh_cand_id[strict_n + i] = g_sample_cand_id[cand_base + st.cnt_above + i];
        }
        __syncthreads();
    } else {
        for (int i = tid; i < (int)strict_n; i += blockDim.x) {
            sh_cand_val[i] = g_sample_cand_val[cand_base + i];
            sh_cand_id[i] = g_sample_cand_id[cand_base + i];
        }
        sh_cnt[tid] = 0u;
        __syncthreads();

        const uint32_t u_lo = st.u_lo;
        const uint32_t u_hi = st.u_hi;
        if (u_lo < u_hi) {
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                float lv = row[v];
                if (isfinite(lv)) {
                    uint32_t u = float_to_ordered_u32(lv);
                    if (u >= u_lo && u <= u_hi) {
                        atomicAdd(&sh_cnt[u_hi - u], 1u);
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t cum = strict_n;
            uint32_t u_ex = u_lo;
            if (u_lo < u_hi) {
                uint32_t diff = u_hi - u_lo;
                for (uint32_t d = 0; d <= diff; ++d) {
                    if (cum + sh_cnt[d] >= (uint32_t)top_k) {
                        u_ex = u_hi - d;
                        break;
                    }
                    cum += sh_cnt[d];
                }
            }
            sh_exact_u = u_ex;
            sh_n_cand = (int)strict_n;
            sh_tie_rem = ((uint32_t)top_k > cum) ? ((uint32_t)top_k - cum) : 0u;
        }
        __syncthreads();

        const uint32_t u_ex = sh_exact_u;
        for (int pos = 0; pos < vocab_size; pos += blockDim.x) {
            int v = pos + tid;
            float lv = (v < vocab_size) ? row[v] : -INFINITY;
            uint32_t u = isfinite(lv) ? float_to_ordered_u32(lv) : 0u;
            int flag = 0;
            if (v < vocab_size && isfinite(lv)) {
                if (u > u_ex && u <= u_hi) flag = 2;
                else if (u == u_ex) flag = 1;
            }
            sh_cnt[tid] = (uint32_t)flag;
            __syncthreads();
            if (tid == 0) {
                for (int j = 0; j < blockDim.x && (pos + j) < vocab_size; ++j) {
                    uint32_t f = sh_cnt[j];
                    if (f == 2u && sh_n_cand < SAMPLE_CAND_MAX) {
                        int slot = sh_n_cand++;
                        sh_cand_val[slot] = row[pos + j];
                        sh_cand_id[slot] = pos + j;
                    } else if (f == 1u && sh_tie_rem > 0u && sh_n_cand < SAMPLE_CAND_MAX) {
                        int slot = sh_n_cand++;
                        sh_cand_val[slot] = row[pos + j];
                        sh_cand_id[slot] = pos + j;
                        --sh_tie_rem;
                    }
                }
            }
            __syncthreads();
            if (sh_n_cand >= top_k && sh_tie_rem == 0u && u_ex == u_hi) break;
        }
        total_n = sh_n_cand;
    }

    const int k_eff = min(top_k, total_n);
    if (k_eff <= 0) {
        if (tid == 0) {
            g_sample_strict_cnt[b] = 0u;
        }
        return;
    }

    int n_pow2 = 1;
    while (n_pow2 < total_n && n_pow2 < SAMPLE_CAND_MAX) n_pow2 <<= 1;
    for (int i = total_n + tid; i < n_pow2; i += blockDim.x) {
        sh_cand_val[i] = -INFINITY;
        sh_cand_id[i] = -1;
    }
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0);
                    const float vi = sh_cand_val[i];
                    const int32_t ii = sh_cand_id[i];
                    const float vj = sh_cand_val[ixj];
                    const int32_t ij = sh_cand_id[ixj];
                    const bool j_better = raw_topk_better(vj, ij, vi, ii);
                    if (desc ? j_better : (!j_better && (vj != vi || ij != ii))) {
                        sh_cand_val[i] = vj;
                        sh_cand_id[i] = ij;
                        sh_cand_val[ixj] = vi;
                        sh_cand_id[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < k_eff) {
        sh_sel_prob[tid] = expf((sh_cand_val[tid] - st.global_max) * inv_temp);
    }
    __syncthreads();

    if (tid == 0) {
        int keep_n = k_eff;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cand_sum = 0.0f;
            for (int k = 0; k < k_eff; ++k) cand_sum += sh_sel_prob[k];
            float p_cut = top_p * cand_sum;
            float kept_sum = 0.0f;
            keep_n = 0;
            for (int k = 0; k < k_eff; ++k) {
                if (k == 0 || kept_sum < p_cut) {
                    kept_sum += sh_sel_prob[k];
                    keep_n = k + 1;
                } else {
                    break;
                }
            }
        }
        g_sample_strict_cnt[b] = (uint32_t)keep_n;
    }
    __syncthreads();

    const int keep_n = (int)g_sample_strict_cnt[b];
    if (tid < keep_n) {
        g_sample_cand_id[cand_base + tid] = sh_cand_id[tid];
        g_sample_cand_val[cand_base + tid] = sh_cand_val[tid];
    }
}

__global__ void sample_mask_all_minus_inf_kernel(
    float* __restrict__ logits,
    int32_t vocab_size)
{
    const int b = blockIdx.y;
    const SampleRowState st = g_sample_state[b];
    if (st.done) return;
    if (g_sample_strict_cnt[b] == 0u) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = logits + (int64_t)b * vocab_size;
    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);
    for (int v = c_start + tid; v < c_end; v += blockDim.x) {
        row[v] = -INFINITY;
    }
}

__global__ void sample_scatter_kept_kernel(
    float* __restrict__ logits,
    int32_t vocab_size)
{
    const int b = blockIdx.x;
    const SampleRowState st = g_sample_state[b];
    if (st.done) return;
    const int keep_n = (int)g_sample_strict_cnt[b];
    if (keep_n <= 0) return;

    const int tid = threadIdx.x;
    if (tid < keep_n) {
        const int cand_base = b * SAMPLE_CAND_MAX;
        const int32_t id = g_sample_cand_id[cand_base + tid];
        const float val = g_sample_cand_val[cand_base + tid];
        if (id >= 0 && id < vocab_size) {
            logits[(int64_t)b * vocab_size + id] = val;
        }
    }
}

__global__ void sample_top_p_mask_kernel(
    float* __restrict__ logits,
    int32_t vocab_size)
{
    const int b = blockIdx.y;
    const SampleRowState st = g_sample_state[b];
    if (st.done) return;

    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = logits + (int64_t)b * vocab_size;
    const uint32_t u_tau = st.u_lo;
    const int32_t argmax_id = st.argmax_id;

    const int chunk = (vocab_size + ARGMAX_GRID_X - 1) / ARGMAX_GRID_X;
    const int c_start = cta * chunk;
    const int c_end = min(vocab_size, c_start + chunk);
    for (int v = c_start + tid; v < c_end; v += blockDim.x) {
        float lv = row[v];
        if (v != argmax_id && isfinite(lv) && float_to_ordered_u32(lv) < u_tau) {
            row[v] = -INFINITY;
        }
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
            float mid = 0.5f * (lo + hi);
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

}  // namespace

bool es_ops_try_fast_argmax_f32(
    const float* logits, int32_t* d_out_tokens, int32_t bsz,
    int32_t vocab_size, cudaStream_t stream)
{
    if (bsz > ARGMAX_MAX_BSZ || vocab_size < 4096) return false;
    dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)bsz, 1u);
    argmax_stage1_kernel<false><<<grid1, 256, 0, stream>>>(
        logits, vocab_size, 1.0f);
    argmax_stage2_kernel<false><<<(unsigned)bsz, ARGMAX_GRID_X, 0, stream>>>(
        d_out_tokens, nullptr, 1.0f);
    return true;
}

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
        cudaStream_t cu_stream = (cudaStream_t)stream;
        if (history_stride <= (PENALTY_SMEM_SLOTS / 2)) {
            apply_penalties_smem_kernel<<<(unsigned)bsz, 256, 0, cu_stream>>>(
                logits, d_history, d_hist_lens, vocab_size, history_stride,
                rep_penalty, freq_penalty, pres_penalty);
        } else {
            int32_t table_cap = PENALTY_SMEM_SLOTS;
            while (table_cap < history_stride * 2 && table_cap < (1 << 24)) table_cap <<= 1;
            int32_t* g_keys = nullptr;
            int32_t* g_cnts = nullptr;
            if (get_penalty_gmem_table(bsz, table_cap, cu_stream, &g_keys, &g_cnts)) {
                apply_penalties_gmem_kernel<<<(unsigned)bsz, 256, 0, cu_stream>>>(
                    logits, d_history, d_hist_lens, g_keys, g_cnts, table_cap,
                    vocab_size, history_stride, rep_penalty, freq_penalty, pres_penalty);
            } else {
                apply_penalties_kernel<<<(unsigned)bsz, 256, 0, cu_stream>>>(
                    logits, d_history, d_hist_lens, vocab_size, history_stride,
                    rep_penalty, freq_penalty, pres_penalty);
            }
        }
    }
    if (bsz <= ARGMAX_MAX_BSZ && vocab_size >= 4096) {
        dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)bsz, 1u);
        if (temperature <= 0.0f || top_k == 1) {
            if (d_out_logprobs != nullptr) {
                float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
                argmax_stage1_kernel<true><<<grid1, 256, 0, (cudaStream_t)stream>>>(
                    logits, vocab_size, inv_temp);
                argmax_stage2_kernel<true><<<(unsigned)bsz, ARGMAX_GRID_X, 0, (cudaStream_t)stream>>>(
                    d_out_tokens, d_out_logprobs, inv_temp);
            } else {
                argmax_stage1_kernel<false><<<grid1, 256, 0, (cudaStream_t)stream>>>(
                    logits, vocab_size, 1.0f);
                argmax_stage2_kernel<false><<<(unsigned)bsz, ARGMAX_GRID_X, 0, (cudaStream_t)stream>>>(
                    d_out_tokens, nullptr, 1.0f);
            }
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }

        const float inv_temp = 1.0f / temperature;
        sample_stats_stage1_kernel<<<grid1, 256, 0, (cudaStream_t)stream>>>(
            logits, vocab_size, inv_temp);

        if (top_k > 1 && top_k <= 256) {
            // Multi-CTA exact top-k (+ optional top-p): 3-pass 256-bin radix histogram + parallel collect.
            sample_stats_stage2_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                d_out_tokens, d_out_logprobs, inv_temp, top_p);
            for (int pass = 0; pass < 3; ++pass) {
                sample_hist_pass_kernel<false><<<grid1, 256, 0, (cudaStream_t)stream>>>(
                    logits, vocab_size, inv_temp);
                sample_hist_step_kernel<false><<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(top_k);
            }
            sample_topk_collect_kernel<<<grid1, 256, 0, (cudaStream_t)stream>>>(logits, vocab_size);
            sample_topk_finalize_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                logits, d_out_tokens, d_out_logprobs, vocab_size, inv_temp, top_k, top_p, rng_seed);
        } else if (top_p <= 0.0f || top_p >= 1.0f) {
            // Pure temperature sampling: 2-stage multi-CTA without nucleus search.
            sample_pure_temp_stage2_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                logits, d_out_tokens, d_out_logprobs, vocab_size, inv_temp, rng_seed);
        } else {
            // Multi-CTA top-p nucleus sampling: 3-pass 256-bin mass histogram + chunked CDF select.
            sample_stats_stage2_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                d_out_tokens, d_out_logprobs, inv_temp, top_p);
            for (int pass = 0; pass < 3; ++pass) {
                sample_hist_pass_kernel<true><<<grid1, 256, 0, (cudaStream_t)stream>>>(
                    logits, vocab_size, inv_temp);
                sample_hist_step_kernel<true><<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(top_k);
            }
            sample_top_p_cta_mass_kernel<<<grid1, 256, 0, (cudaStream_t)stream>>>(
                logits, vocab_size, inv_temp);
            sample_top_p_select_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
                logits, d_out_tokens, d_out_logprobs, vocab_size, inv_temp, rng_seed);
        }
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    sample_top_k_p_kernel<<<(unsigned)bsz, 256, 0, (cudaStream_t)stream>>>(
        logits, d_out_tokens, d_out_logprobs, vocab_size, temperature,
        top_k, top_p, rng_seed);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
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
        dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)rows, 1u);
        min_p_max_stage1_kernel<<<grid1, 256, 0, cu_stream>>>(logits, vocab_size);
        min_p_max_stage2_kernel<<<(unsigned)rows, ARGMAX_GRID_X, 0, cu_stream>>>();
        min_p_apply_kernel<<<grid1, 256, 0, cu_stream>>>(
            logits, vocab_size, logf(min_p) / inv_temp);
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    min_p_filter_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
        logits, vocab_size, min_p, inv_temp);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_top_k_p_filter_f32(
    float* logits, int32_t vocab_size, int32_t rows,
    float temperature, int32_t top_k, float top_p, es_stream_t stream)
{
    if (!logits || vocab_size <= 0 || rows < 0 ||
        !(temperature > 0.0f) || !isfinite(temperature)) {
        return ES_ERR_INVALID_ARG;
    }
    const bool has_topk = (top_k > 0);
    const bool has_topp = (top_p > 0.0f && top_p < 1.0f);
    if (rows == 0 || (!has_topk && !has_topp)) {
        return ES_OK;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const float inv_temp = 1.0f / temperature;

    if (rows <= ARGMAX_MAX_BSZ && vocab_size >= 4096) {
        dim3 grid1((unsigned)ARGMAX_GRID_X, (unsigned)rows, 1u);
        sample_stats_stage1_kernel<<<grid1, 256, 0, cu_stream>>>(
            logits, vocab_size, inv_temp);
        sample_stats_stage2_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
            nullptr, nullptr, inv_temp, top_p);
        if (top_k > 0 && top_k <= 256) {
            for (int pass = 0; pass < 3; ++pass) {
                sample_hist_pass_kernel<false><<<grid1, 256, 0, cu_stream>>>(
                    logits, vocab_size, inv_temp);
                sample_hist_step_kernel<false><<<(unsigned)rows, 256, 0, cu_stream>>>(top_k);
            }
            sample_topk_collect_kernel<<<grid1, 256, 0, cu_stream>>>(logits, vocab_size);
            sample_topk_filter_resolve_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
                logits, vocab_size, inv_temp, top_k, top_p);
            sample_mask_all_minus_inf_kernel<<<grid1, 256, 0, cu_stream>>>(logits, vocab_size);
            sample_scatter_kept_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(logits, vocab_size);
        } else {
            for (int pass = 0; pass < 3; ++pass) {
                sample_hist_pass_kernel<true><<<grid1, 256, 0, cu_stream>>>(
                    logits, vocab_size, inv_temp);
                sample_hist_step_kernel<true><<<(unsigned)rows, 256, 0, cu_stream>>>(top_k);
            }
            sample_top_p_mask_kernel<<<grid1, 256, 0, cu_stream>>>(logits, vocab_size);
        }
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    top_k_p_filter_fallback_kernel<<<(unsigned)rows, 256, 0, cu_stream>>>(
        logits, vocab_size, inv_temp, top_k, top_p);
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

namespace {

constexpr int RAW_TOPK_GRID_X = 32;
__device__ float g_raw_topk_val[RAW_TOPK_GRID_X * 32];
__device__ int32_t g_raw_topk_idx[RAW_TOPK_GRID_X * 32];

__device__ __forceinline__ void raw_warp_bitonic_sort_desc(float& val, int32_t& idx, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, val, stride);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, stride);
            const bool is_upper = ((lane & stride) != 0);
            const bool want_larger = (dir != is_upper);
            const bool other_larger = raw_topk_better(ov, oi, val, idx);
            if (want_larger ? other_larger : (!other_larger && (ov != val || oi != idx))) {
                val = ov;
                idx = oi;
            }
        }
    }
}

// Merge two ALREADY-SORTED descending 32-lane warp sequences into top-32 descending (6 shuffles).
__device__ __forceinline__ void raw_warp_merge_sorted_top32(
    float& top_v, int32_t& top_i, float sorted_v, int32_t sorted_i, int lane)
{
    const float rev_v = __shfl_sync(0xffffffffu, sorted_v, 31 - lane);
    const int32_t rev_i = __shfl_sync(0xffffffffu, sorted_i, 31 - lane);
    if (raw_topk_better(rev_v, rev_i, top_v, top_i)) {
        top_v = rev_v;
        top_i = rev_i;
    }
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, top_v, stride);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, top_i, stride);
        const bool is_upper = ((lane & stride) != 0);
        const bool other_larger = raw_topk_better(ov, oi, top_v, top_i);
        if ((!is_upper) ? other_larger : (!other_larger && (ov != top_v || oi != top_i))) {
            top_v = ov;
            top_i = oi;
        }
    }
}

__device__ __forceinline__ void raw_warp_bitonic_merge_top32(
    float& top_v, int32_t& top_i, float cand_v, int32_t cand_i, int lane)
{
    raw_warp_bitonic_sort_desc(cand_v, cand_i, lane);
    raw_warp_merge_sorted_top32(top_v, top_i, cand_v, cand_i, lane);
}

__global__ __launch_bounds__(256)
void raw_f16_argmax_stage1_kernel(const half* __restrict__ logits, int32_t vocab_size) {
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];

    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);
    const int stride = (int)(gridDim.x * blockDim.x);
    const int start = cta * (int)blockDim.x + tid;

    float lmax = -INFINITY;
    int32_t lmax_id = -1;

    auto upd = [&](float v, int32_t id) {
        if (v > lmax || (v == lmax && (lmax_id < 0 || id < lmax_id))) {
            lmax = v;
            lmax_id = id;
        }
    };

    if ((((uintptr_t)logits) & 15u) == 0u) {
        const int vec_n = vocab_size >> 3;
        const uint4* ptr8 = reinterpret_cast<const uint4*>(logits);
        for (int vi = start; vi < vec_n; vi += stride) {
            const uint4 raw = ptr8[vi];
            const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
            const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
            const half2 h2 = *reinterpret_cast<const half2*>(&raw.z);
            const half2 h3 = *reinterpret_cast<const half2*>(&raw.w);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            const int base = vi << 3;
            upd(f0.x, base + 0); upd(f0.y, base + 1);
            upd(f1.x, base + 2); upd(f1.y, base + 3);
            upd(f2.x, base + 4); upd(f2.y, base + 5);
            upd(f3.x, base + 6); upd(f3.y, base + 7);
        }
        const int tail_start = (vec_n << 3) + start;
        for (int v = tail_start; v < vocab_size; v += stride) {
            upd(__half2float(logits[v]), v);
        }
    } else {
        for (int v = start; v < vocab_size; v += stride) {
            upd(__half2float(logits[v]), v);
        }
    }

    float best_v = -INFINITY;
    int32_t best_i = -1;
    sample_block_max_idx<false>(lmax, lmax_id, sh_val, sh_idx, num_warps, &best_v, &best_i);
    if (tid == 0) {
        g_raw_topk_val[cta] = best_v;
        g_raw_topk_idx[cta] = best_i;
    }
}

__global__ __launch_bounds__(32)
void raw_f16_argmax_stage2_kernel(int32_t* __restrict__ d_out_token) {
    const int tid = (int)threadIdx.x;
    float v = (tid < RAW_TOPK_GRID_X) ? g_raw_topk_val[tid] : -INFINITY;
    int32_t i = (tid < RAW_TOPK_GRID_X) ? g_raw_topk_idx[tid] : -1;

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, m);
        if (ov > v || (ov == v && oi >= 0 && (i < 0 || oi < i))) {
            v = ov;
            i = oi;
        }
    }
    if (tid == 0) {
        *d_out_token = (i >= 0) ? i : 0;
    }
}

__global__ __launch_bounds__(128)
void raw_f16_topk_stage1_kernel(
    const half* __restrict__ logits,
    int32_t vocab_size,
    int32_t eff_k)
{
    __shared__ float sh_cv[4][32];
    __shared__ int32_t sh_ci[4][32];

    const int cta = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int warp_global = cta * 4 + warp;
    const int total_warps = (int)gridDim.x * 4;
    const int k_last = eff_k - 1;

    float top_v = -INFINITY;
    int32_t top_i = -1;
    float thresh = -INFINITY;
    int cand_cnt = 0;

    auto push_elem = [&](float lv, int32_t id) {
        bool pass = (id >= 0) && isfinite(lv) && (lv >= thresh);
        uint32_t mask = __ballot_sync(0xffffffffu, pass);
        if (mask == 0u) return;

        int n_pass = __popc(mask);
        if (cand_cnt + n_pass > 32) {
            const float cv = (lane < cand_cnt) ? sh_cv[warp][lane] : -INFINITY;
            const int32_t ci = (lane < cand_cnt) ? sh_ci[warp][lane] : -1;
            raw_warp_bitonic_merge_top32(top_v, top_i, cv, ci, lane);
            thresh = __shfl_sync(0xffffffffu, top_v, k_last);
            cand_cnt = 0;

            pass = (id >= 0) && isfinite(lv) && (lv >= thresh);
            mask = __ballot_sync(0xffffffffu, pass);
            if (mask == 0u) return;
            n_pass = __popc(mask);
        }

        const int rank = __popc(mask & ((1u << lane) - 1u));
        if (pass) {
            sh_cv[warp][cand_cnt + rank] = lv;
            sh_ci[warp][cand_cnt + rank] = id;
        }
        cand_cnt += n_pass;
        if (cand_cnt == 32) {
            const float cv = sh_cv[warp][lane];
            const int32_t ci = sh_ci[warp][lane];
            raw_warp_bitonic_merge_top32(top_v, top_i, cv, ci, lane);
            thresh = __shfl_sync(0xffffffffu, top_v, k_last);
            cand_cnt = 0;
        }
    };

    if ((((uintptr_t)logits) & 15u) == 0u) {
        const int vec_n = vocab_size >> 3;
        const uint4* ptr8 = reinterpret_cast<const uint4*>(logits);
        bool seeded = false;
        for (int vw = warp_global; vw * 32 < vec_n; vw += total_warps) {
            const int vi = vw * 32 + lane;
            uint4 raw = {0u, 0u, 0u, 0u};
            bool any_pass = false;
            if (vi < vec_n) {
                raw = ptr8[vi];
                const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
                const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
                const half2 h2 = *reinterpret_cast<const half2*>(&raw.z);
                const half2 h3 = *reinterpret_cast<const half2*>(&raw.w);
                const half2 m01 = __hmax2(h0, h1);
                const half2 m23 = __hmax2(h2, h3);
                const half2 m03 = __hmax2(m01, m23);
                const float2 mf = __half22float2(m03);
                const float max8 = fmaxf(mf.x, mf.y);
                any_pass = (!seeded) || (max8 >= thresh);
            }
            if (__ballot_sync(0xffffffffu, any_pass) == 0u) continue;

            const int base = vi << 3;
            int j_start = 0;
            if (!seeded) {
                float v0 = any_pass ? __half2float(__low2half(*reinterpret_cast<const half2*>(&raw.x))) : -INFINITY;
                int32_t id0 = any_pass ? base : -1;
                top_v = (id0 >= 0 && isfinite(v0)) ? v0 : -INFINITY;
                top_i = (id0 >= 0 && isfinite(v0)) ? id0 : -1;
                raw_warp_bitonic_sort_desc(top_v, top_i, lane);
                thresh = __shfl_sync(0xffffffffu, top_v, k_last);
                seeded = true;
                j_start = 1;
            }
            #pragma unroll 1
            for (int j = j_start; j < 8; ++j) {
                float vj = -INFINITY;
                int32_t idj = -1;
                if (any_pass) {
                    uint32_t word = (j < 4) ? ((j < 2) ? raw.x : raw.y) : ((j < 6) ? raw.z : raw.w);
                    half2 h2 = *reinterpret_cast<const half2*>(&word);
                    vj = __half2float((j & 1) ? __high2half(h2) : __low2half(h2));
                    idj = base + j;
                }
                push_elem(vj, idj);
            }
        }
        if (cta == 0 && warp == 0) {
            const int v = (vec_n << 3) + lane;
            const bool valid = (v < vocab_size);
            push_elem(valid ? __half2float(logits[v]) : -INFINITY, valid ? v : -1);
        }
    } else {
        for (int vw = warp_global; vw * 32 < vocab_size; vw += total_warps) {
            const int v = vw * 32 + lane;
            const bool valid = (v < vocab_size);
            push_elem(valid ? __half2float(logits[v]) : -INFINITY, valid ? v : -1);
        }
    }

    if (cand_cnt > 0) {
        const float cv = (lane < cand_cnt) ? sh_cv[warp][lane] : -INFINITY;
        const int32_t ci = (lane < cand_cnt) ? sh_ci[warp][lane] : -1;
        raw_warp_bitonic_merge_top32(top_v, top_i, cv, ci, lane);
    }

    sh_cv[warp][lane] = top_v;
    sh_ci[warp][lane] = top_i;
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            raw_warp_merge_sorted_top32(top_v, top_i, sh_cv[w][lane], sh_ci[w][lane], lane);
        }
        g_raw_topk_val[cta * 32 + lane] = (lane < eff_k) ? top_v : -INFINITY;
        g_raw_topk_idx[cta * 32 + lane] = (lane < eff_k) ? top_i : -1;
    }
}

__global__ __launch_bounds__(128)
void raw_f16_topk_stage2_kernel(
    int32_t eff_k,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    int32_t* __restrict__ d_out_token)
{
    __shared__ float sh_v[4][32];
    __shared__ int32_t sh_i[4][32];

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);

    // Each block's output in g_raw_topk_* is ALREADY sorted descending!
    float top_v = g_raw_topk_val[warp * 32 + lane];
    int32_t top_i = g_raw_topk_idx[warp * 32 + lane];

    #pragma unroll
    for (int b = warp + 4; b < RAW_TOPK_GRID_X; b += 4) {
        const float cv = g_raw_topk_val[b * 32 + lane];
        const int32_t ci = g_raw_topk_idx[b * 32 + lane];
        raw_warp_merge_sorted_top32(top_v, top_i, cv, ci, lane);
    }

    sh_v[warp][lane] = top_v;
    sh_i[warp][lane] = top_i;
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            raw_warp_merge_sorted_top32(top_v, top_i, sh_v[w][lane], sh_i[w][lane], lane);
        }

        const bool valid = (lane < eff_k) && (top_i >= 0) && isfinite(top_v);
        const float scaled = valid ? (top_v / temperature) : -INFINITY;
        const float max_s = __shfl_sync(0xffffffffu, scaled, 0);

        float p = valid ? expf(scaled - max_s) : 0.0f;
        float p_sum = p;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, m);
        }
        p = (p_sum > 0.0f) ? (p / p_sum) : (lane == 0 ? 1.0f : 0.0f);

        float cdf = p;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
            if (lane >= off) cdf += prev;
        }

        const float prev_cdf = cdf - p;
        const bool keep = valid && (lane == 0 || top_p <= 0.0f || top_p >= 1.0f || prev_cdf < top_p);
        const float kp = keep ? p : 0.0f;

        float kept_sum = kp;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            kept_sum += __shfl_xor_sync(0xffffffffu, kept_sum, m);
        }
        float kept_cdf = kp;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, kept_cdf, off);
            if (lane >= off) kept_cdf += prev;
        }

        const float u = splitmix64_u01(rng_seed) * kept_sum;
        const uint32_t ge_mask = __ballot_sync(0xffffffffu, keep && (kept_cdf >= u));
        const int chosen_lane = ge_mask ? (__ffs((int)ge_mask) - 1) : 0;
        const int32_t chosen_id = __shfl_sync(0xffffffffu, top_i, chosen_lane);
        if (lane == 0) {
            *d_out_token = (chosen_id >= 0) ? chosen_id : 0;
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_sample_top_k_p_raw_f16(
    const void* logits_f16,
    int32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    uint64_t rng_seed,
    int32_t* d_out_token,
    es_stream_t stream)
{
    if (!logits_f16 || !d_out_token || vocab_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const half* logits = reinterpret_cast<const half*>(logits_f16);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (temperature <= 0.0f || top_k == 1) {
        raw_f16_argmax_stage1_kernel<<<RAW_TOPK_GRID_X, 256, 0, cu_stream>>>(logits, vocab_size);
        raw_f16_argmax_stage2_kernel<<<1, RAW_TOPK_GRID_X, 0, cu_stream>>>(d_out_token);
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    if (top_k < 1 || top_k > 32) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t eff_k = (top_k < vocab_size) ? top_k : vocab_size;
    raw_f16_topk_stage1_kernel<<<RAW_TOPK_GRID_X, 128, 0, cu_stream>>>(logits, vocab_size, eff_k);
    raw_f16_topk_stage2_kernel<<<1, 128, 0, cu_stream>>>(eff_k, temperature, top_p, rng_seed, d_out_token);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"

namespace {

__device__ __forceinline__ float leviathan_counter_u01(uint64_t seed, uint64_t counter) {
    return splitmix64_u01(seed ^ ((counter + 1ULL) * 0x9E3779B97F4A7C15ULL));
}

__device__ __forceinline__ void leviathan_row_stats_f16(
    const half* __restrict__ row,
    int32_t vocab,
    float inv_temp,
    bool need_lse,
    float* sh_val,
    int32_t* sh_idx,
    float* sh_sum,
    float* out_max,
    int32_t* out_idx,
    float* out_sum)
{
    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);
    float lmax = -INFINITY;
    int32_t lmax_id = -1;
    float lsum = 0.0f;

    if ((((uintptr_t)row) & 3u) == 0u) {
        const int vec_n = vocab >> 1;
        const half2* row2 = reinterpret_cast<const half2*>(row);
        for (int vi = tid; vi < vec_n; vi += (int)blockDim.x) {
            const float2 f2 = __half22float2(row2[vi]);
            const int base = vi << 1;
            if (isfinite(f2.x)) {
                if (need_lse) {
                    argmax_accum_elem(f2.x, base, inv_temp, lmax, lmax_id, lsum);
                } else if (f2.x > lmax || (f2.x == lmax && (lmax_id < 0 || base < lmax_id))) {
                    lmax = f2.x;
                    lmax_id = base;
                }
            }
            if (isfinite(f2.y)) {
                if (need_lse) {
                    argmax_accum_elem(f2.y, base + 1, inv_temp, lmax, lmax_id, lsum);
                } else if (f2.y > lmax || (f2.y == lmax && (lmax_id < 0 || (base + 1) < lmax_id))) {
                    lmax = f2.y;
                    lmax_id = base + 1;
                }
            }
        }
        const int tail = vec_n << 1;
        if (tail < vocab && tid == 0) {
            const float lv = __half2float(row[tail]);
            if (isfinite(lv)) {
                if (need_lse) {
                    argmax_accum_elem(lv, tail, inv_temp, lmax, lmax_id, lsum);
                } else if (lv > lmax || (lv == lmax && (lmax_id < 0 || tail < lmax_id))) {
                    lmax = lv;
                    lmax_id = tail;
                }
            }
        }
    } else {
        for (int v = tid; v < vocab; v += (int)blockDim.x) {
            const float lv = __half2float(row[v]);
            if (isfinite(lv)) {
                if (need_lse) {
                    argmax_accum_elem(lv, v, inv_temp, lmax, lmax_id, lsum);
                } else if (lv > lmax || (lv == lmax && (lmax_id < 0 || v < lmax_id))) {
                    lmax = lv;
                    lmax_id = v;
                }
            }
        }
    }

    if (need_lse) {
        sample_block_max_idx_lse(
            lmax, lmax_id, lsum, inv_temp,
            sh_val, sh_idx, sh_sum, num_warps,
            out_max, out_idx, out_sum);
    } else {
        sample_block_max_idx(
            lmax, lmax_id, sh_val, sh_idx, num_warps,
            out_max, out_idx);
        *out_sum = 0.0f;
    }
}

// Warp/block-parallel CDF sampler over a full vocabulary row (256 threads/CTA).
// When residual_mode is true, samples from normalized residual
//   r(v) = max(0, p(v) - q_i * 1[v == d_i])  where p(v) = exp((row[v]-gmax)*inv_temp) * inv_gsum.
// When residual_mode is false, samples from unnormalized exp((row[v]-gmax)*inv_temp).
// Uses warp-shuffle inclusive scan + 8-warp shared prefix sum (zero serial thread-0 CDF loop).
__device__ __forceinline__ int32_t leviathan_parallel_cdf_sample_f16(
    const half* __restrict__ row,
    int32_t vocab,
    float gmax,
    float inv_temp,
    float inv_gsum,
    bool residual_mode,
    int32_t reject_tok,
    float reject_q,
    float target_u,
    int32_t fallback_tok,
    float* __restrict__ sh_warp_sum,
    int32_t* __restrict__ sh_warp_meta)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);

    __shared__ float sh_tile_total;
    __shared__ int32_t sh_chosen;
    __shared__ int32_t sh_done;

    if (tid == 0) {
        sh_chosen = fallback_tok;
        sh_done = 0;
    }
    __syncthreads();

    float pref = 0.0f;
    int32_t last_nz = fallback_tok;

    for (int32_t pos = 0; pos < vocab; pos += (int32_t)blockDim.x) {
        const int32_t v = pos + tid;
        float w = 0.0f;
        if (v < vocab) {
            const float lv = __half2float(row[v]);
            if (isfinite(lv)) {
                if (residual_mode) {
                    const float pv = expf((lv - gmax) * inv_temp) * inv_gsum;
                    w = (v == reject_tok) ? fmaxf(0.0f, pv - reject_q) : pv;
                } else {
                    w = expf((lv - gmax) * inv_temp);
                }
            }
        }

        // 1. Warp-level inclusive prefix sum via shuffle.
        float warp_pref = w;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float up = __shfl_up_sync(0xFFFFFFFFu, warp_pref, offset);
            if (lane >= offset) {
                warp_pref += up;
            }
        }

        // Track last non-zero token index in this warp for rounding-tail fallback.
        const uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, w > 0.0f);
        if (lane == 31) {
            sh_warp_sum[warp_id] = warp_pref;
            sh_warp_meta[warp_id] = nz_mask ? (pos + (warp_id << 5) + (31 - __clz(nz_mask))) : -1;
        }
        __syncthreads();

        // 2. Exclusive prefix sum across the 8 warps in warp 0.
        if (warp_id == 0) {
            float ws = (lane < num_warps) ? sh_warp_sum[lane] : 0.0f;
            float winc = ws;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const float up = __shfl_up_sync(0xFFFFFFFFu, winc, offset);
                if (lane >= offset) {
                    winc += up;
                }
            }
            if (lane < num_warps) {
                sh_warp_sum[lane] = winc - ws;
            }
            if (lane == num_warps - 1) {
                sh_tile_total = winc;
            }
            if (lane == 0) {
                for (int k = num_warps - 1; k >= 0; --k) {
                    if (sh_warp_meta[k] >= 0) {
                        last_nz = sh_warp_meta[k];
                        break;
                    }
                }
            }
        }
        __syncthreads();

        const float tile_total = sh_tile_total;
        if (pref + tile_total >= target_u) {
            const float cdf = pref + sh_warp_sum[warp_id] + warp_pref;
            const bool hit = (v < vocab) && (w > 0.0f) && (cdf >= target_u);
            const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, hit);
            if (lane == 0) {
                sh_warp_meta[warp_id] = hit_mask ? (pos + (warp_id << 5) + (__ffs(hit_mask) - 1)) : vocab;
            }
            __syncthreads();
            if (tid == 0) {
                int32_t best = vocab;
                for (int k = 0; k < num_warps; ++k) {
                    if (sh_warp_meta[k] < best) {
                        best = sh_warp_meta[k];
                    }
                }
                if (best < vocab) {
                    sh_chosen = best;
                    sh_done = 1;
                }
            }
            __syncthreads();
            if (sh_done) {
                break;
            }
        }
        pref += tile_total;
    }

    if (tid == 0 && !sh_done) {
        sh_chosen = last_nz;
    }
    __syncthreads();
    return sh_chosen;
}

__global__ __launch_bounds__(256)
void spec_leviathan_verify_f16_kernel(
    int32_t* __restrict__ out_accepted_count,
    int32_t* __restrict__ out_bonus_token,
    const half* __restrict__ target_logits_f16,
    const int32_t* __restrict__ draft_tokens,
    const float* __restrict__ draft_probs,
    int32_t draft_len,
    int32_t vocab,
    float temperature,
    uint64_t seed)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];

    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);

    if (temperature <= 0.0f) {
        for (int32_t i = 0; i < draft_len; ++i) {
            const half* row = target_logits_f16 + (size_t)i * (size_t)vocab;
            float gmax = -INFINITY;
            int32_t gid = -1;
            float gsum = 0.0f;
            leviathan_row_stats_f16(row, vocab, 1.0f, false, sh_val, sh_idx, sh_sum, &gmax, &gid, &gsum);
            const int32_t best_tok = (gid >= 0) ? gid : 0;
            if (best_tok != draft_tokens[i]) {
                if (tid == 0) {
                    out_accepted_count[0] = i;
                    out_bonus_token[0] = best_tok;
                }
                return;
            }
        }
        const half* bonus_row = target_logits_f16 + (size_t)draft_len * (size_t)vocab;
        float gmax = -INFINITY;
        int32_t gid = -1;
        float gsum = 0.0f;
        leviathan_row_stats_f16(bonus_row, vocab, 1.0f, false, sh_val, sh_idx, sh_sum, &gmax, &gid, &gsum);
        if (tid == 0) {
            out_accepted_count[0] = draft_len;
            out_bonus_token[0] = (gid >= 0) ? gid : 0;
        }
        return;
    }

    const float inv_temp = 1.0f / temperature;
    for (int32_t i = 0; i < draft_len; ++i) {
        const half* row = target_logits_f16 + (size_t)i * (size_t)vocab;
        float gmax = -INFINITY;
        int32_t gid = -1;
        float gsum = 0.0f;
        leviathan_row_stats_f16(row, vocab, inv_temp, true, sh_val, sh_idx, sh_sum, &gmax, &gid, &gsum);

        const int32_t d_i = draft_tokens[i];
        const float q_i = draft_probs[i];
        float p_d = 0.0f;
        if (d_i >= 0 && d_i < vocab && isfinite(gmax) && gsum > 0.0f) {
            const float lv_d = __half2float(row[d_i]);
            if (isfinite(lv_d)) {
                p_d = expf((lv_d - gmax) * inv_temp) / gsum;
            }
        }
        const float u = leviathan_counter_u01(seed, (uint64_t)i);
        const float accept_prob = fminf(1.0f, p_d / fmaxf(q_i, 1e-12f));
        if (u < accept_prob) {
            continue;
        }

        // First rejection at position i: compute exact full-vocab residual norm(max(0, p(v) - q(v))).
        float local_rsum = 0.0f;
        if (isfinite(gmax) && gsum > 0.0f) {
            const float inv_gsum = 1.0f / gsum;
            for (int v = tid; v < vocab; v += (int)blockDim.x) {
                const float lv = __half2float(row[v]);
                float pv = isfinite(lv) ? (expf((lv - gmax) * inv_temp) * inv_gsum) : 0.0f;
                float rv = (v == d_i) ? fmaxf(0.0f, pv - q_i) : pv;
                local_rsum += rv;
            }
        }
        const float rsum = sample_block_sum(local_rsum, sh_val, num_warps);
        const int32_t fallback_tok = (gid >= 0) ? gid : 0;
        if (rsum <= 0.0f || !isfinite(rsum)) {
            if (tid == 0) {
                out_accepted_count[0] = i;
                out_bonus_token[0] = fallback_tok;
            }
            return;
        }

        const float u_bonus = leviathan_counter_u01(seed, (uint64_t)(draft_len + 1)) * rsum;
        const int32_t chosen = leviathan_parallel_cdf_sample_f16(
            row, vocab, gmax, inv_temp, 1.0f / gsum,
            true, d_i, q_i, u_bonus, fallback_tok,
            sh_val, sh_idx);
        if (tid == 0) {
            out_accepted_count[0] = i;
            out_bonus_token[0] = chosen;
        }
        return;
    }

    // All draft_len tokens accepted: parallel-CDF sample bonus token from row draft_len.
    const half* bonus_row = target_logits_f16 + (size_t)draft_len * (size_t)vocab;
    float gmax = -INFINITY;
    int32_t gid = -1;
    float gsum = 0.0f;
    leviathan_row_stats_f16(bonus_row, vocab, inv_temp, true, sh_val, sh_idx, sh_sum, &gmax, &gid, &gsum);
    const int32_t fallback_tok = (gid >= 0) ? gid : 0;
    if (!isfinite(gmax) || gsum <= 0.0f) {
        if (tid == 0) {
            out_accepted_count[0] = draft_len;
            out_bonus_token[0] = fallback_tok;
        }
        return;
    }

    const float u_bonus = leviathan_counter_u01(seed, (uint64_t)(draft_len + 1)) * gsum;
    const int32_t chosen = leviathan_parallel_cdf_sample_f16(
        bonus_row, vocab, gmax, inv_temp, 1.0f,
        false, -1, 0.0f, u_bonus, fallback_tok,
        sh_val, sh_idx);
    if (tid == 0) {
        out_accepted_count[0] = draft_len;
        out_bonus_token[0] = chosen;
    }
}

}  // namespace

extern "C" int es_spec_leviathan_verify_f16(
    int* out_accepted_count,
    int* out_bonus_token,
    const void* target_logits_f16,
    const int* draft_tokens,
    const float* draft_probs,
    int draft_len,
    int vocab,
    float temperature,
    float top_p,
    int top_k,
    unsigned long long seed,
    void* stream)
{
    (void)top_p;
    (void)top_k;
    if (!out_accepted_count || !out_bonus_token || !target_logits_f16 ||
        draft_len < 0 || vocab <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (draft_len > 0 && !draft_tokens) {
        return ES_ERR_INVALID_ARG;
    }
    if (draft_len > 0 && temperature > 0.0f && !draft_probs) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    spec_leviathan_verify_f16_kernel<<<1, 256, 0, cu_stream>>>(
        out_accepted_count,
        out_bonus_token,
        reinterpret_cast<const half*>(target_logits_f16),
        draft_tokens,
        draft_probs,
        draft_len,
        vocab,
        temperature,
        (uint64_t)seed);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

namespace {

constexpr int LEV_MAX_DRAFT = 32;
constexpr int LEV_GRID_X = 64;

__device__ float g_lev_part_max[LEV_MAX_DRAFT * LEV_GRID_X];
__device__ float g_lev_part_sum[LEV_MAX_DRAFT * LEV_GRID_X];
__device__ int32_t g_lev_part_idx[LEV_MAX_DRAFT * LEV_GRID_X];

__global__ void spec_leviathan_accept_stage1_f32(
    const float* __restrict__ logits_f32,
    int vocab,
    float inv_temp)
{
    const int row_i = (int)blockIdx.y;
    const int cta_x = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);

    const float* row = logits_f32 + (size_t)row_i * (size_t)vocab;
    const int stride = (int)blockDim.x * LEV_GRID_X;
    const int start = cta_x * (int)blockDim.x + tid;

    float lmax = -INFINITY;
    int32_t lidx = -1;
    float lsum = 0.0f;
    for (int v = start; v < vocab; v += stride) {
        const float lv = row[v];
        if (!isfinite(lv)) continue;
        if (lv > lmax) {
            if (isfinite(lmax)) {
                lsum = lsum * expf((lmax - lv) * inv_temp) + 1.0f;
            } else {
                lsum = 1.0f;
            }
            lmax = lv;
            lidx = v;
        } else {
            lsum += expf((lv - lmax) * inv_temp);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        float os = __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        if (om > lmax || (om == lmax && oi >= 0 && (lidx < 0 || oi < lidx))) {
            if (isfinite(lmax)) {
                lsum = os + lsum * expf((lmax - om) * inv_temp);
            } else {
                lsum = os;
            }
            lmax = om;
            lidx = oi;
        } else if (isfinite(om)) {
            lsum += os * expf((om - lmax) * inv_temp);
        }
    }

    __shared__ float sh_m[32];
    __shared__ float sh_s[32];
    __shared__ int32_t sh_i[32];
    if (lane == 0) {
        sh_m[warp] = lmax;
        sh_s[warp] = lsum;
        sh_i[warp] = lidx;
    }
    __syncthreads();

    if (warp == 0) {
        float wm = (lane < num_warps) ? sh_m[lane] : -INFINITY;
        float ws = (lane < num_warps) ? sh_s[lane] : 0.0f;
        int32_t wi = (lane < num_warps) ? sh_i[lane] : -1;
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (om > wm || (om == wm && oi >= 0 && (wi < 0 || oi < wi))) {
                if (isfinite(wm)) {
                    ws = os + ws * expf((wm - om) * inv_temp);
                } else {
                    ws = os;
                }
                wm = om;
                wi = oi;
            } else if (isfinite(om)) {
                ws += os * expf((om - wm) * inv_temp);
            }
        }
        if (lane == 0) {
            const int slot = row_i * LEV_GRID_X + cta_x;
            g_lev_part_max[slot] = wm;
            g_lev_part_sum[slot] = ws;
            g_lev_part_idx[slot] = wi;
        }
    }
}

__global__ void spec_leviathan_accept_stage2_f32(
    int* __restrict__ out_accepted_count,
    float* __restrict__ logits_f32,
    const int* __restrict__ draft_tokens,
    int draft_len,
    int vocab,
    float temperature,
    uint64_t seed)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

    __shared__ float sh_m[8];
    __shared__ float sh_s[8];
    __shared__ int32_t sh_i[8];
    __shared__ int sh_stop;

    if (tid == 0) sh_stop = 0;
    __syncthreads();

    for (int i = 0; i < draft_len; ++i) {
        const int base = i * LEV_GRID_X;
        float wm = (tid < LEV_GRID_X) ? g_lev_part_max[base + tid] : -INFINITY;
        float ws = (tid < LEV_GRID_X) ? g_lev_part_sum[base + tid] : 0.0f;
        int32_t wi = (tid < LEV_GRID_X) ? g_lev_part_idx[base + tid] : -1;

        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (om > wm || (om == wm && oi >= 0 && (wi < 0 || oi < wi))) {
                if (isfinite(wm)) {
                    ws = os + ws * expf((wm - om) * inv_temp);
                } else {
                    ws = os;
                }
                wm = om;
                wi = oi;
            } else if (isfinite(om)) {
                ws += os * expf((om - wm) * inv_temp);
            }
        }
        if (lane == 0 && warp < 8) {
            sh_m[warp] = wm;
            sh_s[warp] = ws;
            sh_i[warp] = wi;
        }
        __syncthreads();

        if (tid == 0) {
            float gmax = sh_m[0];
            float gsum = sh_s[0];
            int32_t gidx = sh_i[0];
            for (int w = 1; w < 2; ++w) {
                float om = sh_m[w];
                float os = sh_s[w];
                int32_t oi = sh_i[w];
                if (om > gmax || (om == gmax && oi >= 0 && (gidx < 0 || oi < gidx))) {
                    if (isfinite(gmax)) {
                        gsum = os + gsum * expf((gmax - om) * inv_temp);
                    } else {
                        gsum = os;
                    }
                    gmax = om;
                    gidx = oi;
                } else if (isfinite(om)) {
                    gsum += os * expf((om - gmax) * inv_temp);
                }
            }
            const int32_t d_i = draft_tokens[i];
            bool accepted = false;
            if (temperature <= 0.0f) {
                accepted = (d_i >= 0 && d_i == gidx);
            } else if (d_i >= 0 && d_i < vocab && isfinite(gmax) && gsum > 0.0f) {
                const float lv_d = logits_f32[(size_t)i * (size_t)vocab + (size_t)d_i];
                if (isfinite(lv_d)) {
                    const float w_d = expf((lv_d - gmax) * inv_temp);
                    const float p_d = w_d / gsum;
                    const float u = leviathan_counter_u01(seed, (uint64_t)i);
                    if (p_d >= 1.0f - 1e-6f || u < p_d) {
                        accepted = true;
                    } else if (gsum > w_d * 1.00001f) {
                        // Exact Leviathan residual for Dirac drafter q(d_i)=1:
                        // r(v) = max(0, p(v) - 1[v==d_i]) -> mask d_i to -INF.
                        logits_f32[(size_t)i * (size_t)vocab + (size_t)d_i] = -INFINITY;
                    }
                }
            }
            if (!accepted) {
                out_accepted_count[0] = i;
                sh_stop = 1;
            }
        }
        __syncthreads();
        if (sh_stop) return;
    }
    if (tid == 0) {
        out_accepted_count[0] = draft_len;
    }
}

}  // namespace

extern "C" int es_spec_leviathan_accept_f32(
    int* out_accepted_count,
    float* logits_f32,
    const int* draft_tokens,
    int draft_len,
    int vocab,
    float temperature,
    unsigned long long seed,
    void* stream)
{
    if (!out_accepted_count || !logits_f32 || draft_len < 0 || draft_len > LEV_MAX_DRAFT || vocab <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (draft_len == 0) {
        cudaStream_t cu_stream = (cudaStream_t)stream;
        cudaError_t err = cudaMemsetAsync(out_accepted_count, 0, sizeof(int), cu_stream);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    if (!draft_tokens) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    dim3 grid1((unsigned)LEV_GRID_X, (unsigned)draft_len, 1u);
    spec_leviathan_accept_stage1_f32<<<grid1, 256, 0, cu_stream>>>(logits_f32, vocab, inv_temp);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    spec_leviathan_accept_stage2_f32<<<1, 64, 0, cu_stream>>>(
        out_accepted_count, logits_f32, draft_tokens, draft_len, vocab, temperature, (uint64_t)seed);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

namespace {

constexpr uint32_t PHILOX_M4X32_0 = 0xD2511F53u;
constexpr uint32_t PHILOX_M4X32_1 = 0xCD9E8D57u;
constexpr uint32_t PHILOX_W32_0   = 0x9E3779B9u;
constexpr uint32_t PHILOX_W32_1   = 0xBB67AE85u;
constexpr uint32_t PHILOX_GUMBEL_BLOCK_SIZE = 1024u;

__device__ __forceinline__ void philox4x32_10_device(
    uint32_t offset,
    uint32_t batch_row,
    uint64_t seed,
    uint32_t out_w[4])
{
    uint32_t c0 = offset;
    uint32_t c1 = batch_row;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
    uint32_t k1 = (uint32_t)(seed >> 32);

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)PHILOX_M4X32_0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)PHILOX_M4X32_1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)(p0 & 0xFFFFFFFFu);
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)(p1 & 0xFFFFFFFFu);
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        if (r < 9) {
            k0 += PHILOX_W32_0;
            k1 += PHILOX_W32_1;
        }
    }
    out_w[0] = c0;
    out_w[1] = c1;
    out_w[2] = c2;
    out_w[3] = c3;
}

__device__ __forceinline__ float philox_word_to_open_u01(uint32_t w) {
    uint32_t hi24 = w >> 8;
    if (hi24 == 0u) hi24 = 1u;
    // hi24 in [1, 2^24 - 1] -> exact FP32 in [2^-24, 1 - 2^-24].
    return (float)hi24 * 5.9604644775390625e-8f;
}

__device__ __forceinline__ float philox_word_to_gumbel_f32(uint32_t w) {
    float u = philox_word_to_open_u01(w);
    return -logf(-logf(u));
}

__device__ __forceinline__ void philox_gumbel_revidx_device(
    uint32_t logit_idx,
    uint32_t vocab_size,
    uint32_t* out_offset,
    uint32_t* out_word)
{
    uint32_t tid = logit_idx % PHILOX_GUMBEL_BLOCK_SIZE;
    uint32_t blk = logit_idx / PHILOX_GUMBEL_BLOCK_SIZE;
    uint32_t stride = (vocab_size + 4u * PHILOX_GUMBEL_BLOCK_SIZE - 1u) / (4u * PHILOX_GUMBEL_BLOCK_SIZE);
    *out_offset = stride * tid + (blk >> 2);
    *out_word = blk & 3u;
}

__global__ void philox_gumbel_max_sample_kernel(
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_gumbel_noise,
    uint32_t* __restrict__ out_revidx_offset,
    uint32_t* __restrict__ out_revidx_word,
    const float* __restrict__ logits_f32,
    int32_t vocab_size,
    float temperature,
    uint64_t seed)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_gumbel[32];

    const uint32_t b = (uint32_t)blockIdx.x;
    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t v_u32 = (uint32_t)vocab_size;
    const uint32_t stride = (v_u32 + 4u * PHILOX_GUMBEL_BLOCK_SIZE - 1u) / (4u * PHILOX_GUMBEL_BLOCK_SIZE);
    const float* row = logits_f32 + (size_t)b * (size_t)vocab_size;
    const bool greedy = (temperature <= 0.0f);
    const float inv_temp = greedy ? 1.0f : (1.0f / temperature);

    float best_score = -INFINITY;
    int32_t best_id = -1;
    float best_gumbel = 0.0f;

    for (uint32_t g = 0u; g < stride; ++g) {
        uint32_t offset = stride * tid + g;
        uint32_t w[4];
        philox4x32_10_device(offset, b, seed, w);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t blk = (g << 2) + k;
            uint32_t id = blk * PHILOX_GUMBEL_BLOCK_SIZE + tid;
            if (id < v_u32) {
                float lv = row[id];
                if (isfinite(lv)) {
                    float g_noise = greedy ? 0.0f : philox_word_to_gumbel_f32(w[k]);
                    float score = greedy ? lv : (lv * inv_temp + g_noise);
                    int32_t id_i32 = (int32_t)id;
                    if (score > best_score || (score == best_score && (best_id < 0 || id_i32 < best_id))) {
                        best_score = score;
                        best_id = id_i32;
                        best_gumbel = g_noise;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, m);
        float og = __shfl_xor_sync(0xFFFFFFFFu, best_gumbel, m);
        if (ov > best_score || (ov == best_score && oi >= 0 && (best_id < 0 || oi < best_id))) {
            best_score = ov;
            best_id = oi;
            best_gumbel = og;
        }
    }
    if (lane == 0u) {
        sh_val[warp_id] = best_score;
        sh_idx[warp_id] = best_id;
        sh_gumbel[warp_id] = best_gumbel;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float wv = sh_val[lane];
        int32_t wi = sh_idx[lane];
        float wg = sh_gumbel[lane];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
            float og = __shfl_xor_sync(0xFFFFFFFFu, wg, m);
            if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                wv = ov;
                wi = oi;
                wg = og;
            }
        }
        if (lane == 0u) {
            int32_t chosen = (wi >= 0) ? wi : 0;
            out_tokens[b] = chosen;
            if (out_gumbel_noise) {
                out_gumbel_noise[b] = (wi >= 0) ? wg : 0.0f;
            }
            if (out_revidx_offset || out_revidx_word) {
                uint32_t rev_off = 0u;
                uint32_t rev_word = 0u;
                philox_gumbel_revidx_device((uint32_t)chosen, v_u32, &rev_off, &rev_word);
                if (out_revidx_offset) out_revidx_offset[b] = rev_off;
                if (out_revidx_word) out_revidx_word[b] = rev_word;
            }
        }
    }
}

}  // namespace

extern "C" int es_philox_gumbel_max_sample_f32(
    int32_t* out_tokens,
    float* out_gumbel_noise,
    uint32_t* out_revidx_offset,
    uint32_t* out_revidx_word,
    const float* logits_f32,
    int32_t batch_size,
    int32_t vocab_size,
    float temperature,
    uint64_t seed,
    void* stream)
{
    if (!out_tokens || !logits_f32 || batch_size < 0 || vocab_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return ES_OK;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    philox_gumbel_max_sample_kernel<<<(unsigned)batch_size, PHILOX_GUMBEL_BLOCK_SIZE, 0, cu_stream>>>(
        out_tokens,
        out_gumbel_noise,
        out_revidx_offset,
        out_revidx_word,
        logits_f32,
        vocab_size,
        temperature,
        seed);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}
