#include "es_kernels/kv_cache.h"
#include <atomic>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int32_t PHOTON_BLOCK_THREADS = 256;
constexpr int32_t PHOTON_NUM_WARPS = PHOTON_BLOCK_THREADS / 32;  // 8 warps
constexpr int32_t PHOTON_MAX_D_ITERS = 4;  // Supports head_dim <= 1024
constexpr int32_t PHOTON_DEFAULT_CHUNK_SIZE = 16;
std::atomic<int32_t> g_photon_chunk_size{PHOTON_DEFAULT_CHUNK_SIZE};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* sh_warp) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        sh_warp[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float w = (lane < num_warps) ? sh_warp[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) {
            sh_warp[0] = w;
        }
    }
    __syncthreads();
    return sh_warp[0];
}

__device__ __forceinline__ void block_reduce_sum2(
    float val_a,
    float val_b,
    float* sh_a,
    float* sh_b,
    float& out_a,
    float& out_b)
{
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    val_a = warp_reduce_sum(val_a);
    val_b = warp_reduce_sum(val_b);
    if (lane == 0) {
        sh_a[warp_id] = val_a;
        sh_b[warp_id] = val_b;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wa = (lane < num_warps) ? sh_a[lane] : 0.0f;
        float wb = (lane < num_warps) ? sh_b[lane] : 0.0f;
        wa = warp_reduce_sum(wa);
        wb = warp_reduce_sum(wb);
        if (lane == 0) {
            sh_a[0] = wa;
            sh_b[0] = wb;
        }
    }
    __syncthreads();
    out_a = sh_a[0];
    out_b = sh_b[0];
}

// Vectorized half2 norm-weighted convex-hull-clamped chunk compressor.
// Guarantees per-coordinate bounds [min_t, max_t] and ||k_coarse||_2 <= max_t ||k_t||_2
// (and same for v_coarse), preventing coarse keys from outscoring exact needle tokens.
template <int D2_ITERS>
__global__ void photon_chunk_compress_f16_vec2_kernel(
    const half2* __restrict__ k_fine2,
    const half2* __restrict__ v_fine2,
    half2* __restrict__ k_coarse2,
    half2* __restrict__ v_coarse2,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim2)
{
    int32_t chunk_idx = (int32_t)blockIdx.x;
    int32_t kvh = (int32_t)blockIdx.y;
    if (kvh >= num_kv_heads || chunk_idx >= num_chunks) return;

    __shared__ float sh_k[PHOTON_NUM_WARPS];
    __shared__ float sh_v[PHOTON_NUM_WARPS];

    int tid = (int)threadIdx.x;
    float k_acc_x[D2_ITERS], k_acc_y[D2_ITERS];
    float v_acc_x[D2_ITERS], v_acc_y[D2_ITERS];
    float k_min_x[D2_ITERS], k_min_y[D2_ITERS];
    float k_max_x[D2_ITERS], k_max_y[D2_ITERS];
    float v_min_x[D2_ITERS], v_min_y[D2_ITERS];
    float v_max_x[D2_ITERS], v_max_y[D2_ITERS];

    #pragma unroll
    for (int it = 0; it < D2_ITERS; ++it) {
        k_acc_x[it] = 0.0f; k_acc_y[it] = 0.0f;
        v_acc_x[it] = 0.0f; v_acc_y[it] = 0.0f;
        k_min_x[it] = 0.0f; k_min_y[it] = 0.0f;
        k_max_x[it] = 0.0f; k_max_y[it] = 0.0f;
        v_min_x[it] = 0.0f; v_min_y[it] = 0.0f;
        v_max_x[it] = 0.0f; v_max_y[it] = 0.0f;
    }

    int64_t kv_stride2 = (int64_t)num_kv_heads * head_dim2;
    int64_t kvh_off2 = (int64_t)kvh * head_dim2;
    int64_t chunk_tok_base = (int64_t)chunk_idx * chunk_size;
    float w_sum = 0.0f;
    float max_k_norm = 0.0f;
    float max_v_norm = 0.0f;

    for (int32_t t = 0; t < chunk_size; ++t) {
        int64_t tok_off2 = (chunk_tok_base + t) * kv_stride2 + kvh_off2;
        float kx[D2_ITERS], ky[D2_ITERS];
        float vx[D2_ITERS], vy[D2_ITERS];
        float local_k_sq = 0.0f;
        float local_v_sq = 0.0f;

        #pragma unroll
        for (int it = 0; it < D2_ITERS; ++it) {
            int d2 = tid + it * PHOTON_BLOCK_THREADS;
            if (d2 < head_dim2) {
                float2 kv = __half22float2(k_fine2[tok_off2 + d2]);
                float2 vv = __half22float2(v_fine2[tok_off2 + d2]);
                kx[it] = kv.x; ky[it] = kv.y;
                vx[it] = vv.x; vy[it] = vv.y;
                local_k_sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, local_k_sq));
                local_v_sq = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, local_v_sq));
            } else {
                kx[it] = 0.0f; ky[it] = 0.0f;
                vx[it] = 0.0f; vy[it] = 0.0f;
            }
        }

        float total_k_sq = 0.0f;
        float total_v_sq = 0.0f;
        block_reduce_sum2(local_k_sq, local_v_sq, sh_k, sh_v, total_k_sq, total_v_sq);
        float k_norm = sqrtf(total_k_sq);
        float v_norm = sqrtf(total_v_sq);
        max_k_norm = fmaxf(max_k_norm, k_norm);
        max_v_norm = fmaxf(max_v_norm, v_norm);

        float weight = k_norm + 1e-6f;
        w_sum += weight;

        #pragma unroll
        for (int it = 0; it < D2_ITERS; ++it) {
            k_acc_x[it] = fmaf(weight, kx[it], k_acc_x[it]);
            k_acc_y[it] = fmaf(weight, ky[it], k_acc_y[it]);
            v_acc_x[it] = fmaf(weight, vx[it], v_acc_x[it]);
            v_acc_y[it] = fmaf(weight, vy[it], v_acc_y[it]);
            if (t == 0) {
                k_min_x[it] = kx[it]; k_max_x[it] = kx[it];
                k_min_y[it] = ky[it]; k_max_y[it] = ky[it];
                v_min_x[it] = vx[it]; v_max_x[it] = vx[it];
                v_min_y[it] = vy[it]; v_max_y[it] = vy[it];
            } else {
                k_min_x[it] = fminf(k_min_x[it], kx[it]);
                k_max_x[it] = fmaxf(k_max_x[it], kx[it]);
                k_min_y[it] = fminf(k_min_y[it], ky[it]);
                k_max_y[it] = fmaxf(k_max_y[it], ky[it]);
                v_min_x[it] = fminf(v_min_x[it], vx[it]);
                v_max_x[it] = fmaxf(v_max_x[it], vx[it]);
                v_min_y[it] = fminf(v_min_y[it], vy[it]);
                v_max_y[it] = fmaxf(v_max_y[it], vy[it]);
            }
        }
    }

    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    float local_ck_sq = 0.0f;
    float local_cv_sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < D2_ITERS; ++it) {
        int d2 = tid + it * PHOTON_BLOCK_THREADS;
        if (d2 < head_dim2) {
            k_acc_x[it] = fminf(fmaxf(k_acc_x[it] * inv_w, k_min_x[it]), k_max_x[it]);
            k_acc_y[it] = fminf(fmaxf(k_acc_y[it] * inv_w, k_min_y[it]), k_max_y[it]);
            v_acc_x[it] = fminf(fmaxf(v_acc_x[it] * inv_w, v_min_x[it]), v_max_x[it]);
            v_acc_y[it] = fminf(fmaxf(v_acc_y[it] * inv_w, v_min_y[it]), v_max_y[it]);
            local_ck_sq = fmaf(k_acc_x[it], k_acc_x[it], fmaf(k_acc_y[it], k_acc_y[it], local_ck_sq));
            local_cv_sq = fmaf(v_acc_x[it], v_acc_x[it], fmaf(v_acc_y[it], v_acc_y[it], local_cv_sq));
        }
    }

    float ck_sq = 0.0f;
    float cv_sq = 0.0f;
    block_reduce_sum2(local_ck_sq, local_cv_sq, sh_k, sh_v, ck_sq, cv_sq);
    float ck_norm = sqrtf(ck_sq);
    float cv_norm = sqrtf(cv_sq);
    float k_clamp = (ck_norm > max_k_norm && ck_norm > 0.0f) ? (max_k_norm / ck_norm) : 1.0f;
    float v_clamp = (cv_norm > max_v_norm && cv_norm > 0.0f) ? (max_v_norm / cv_norm) : 1.0f;

    int64_t out_off2 = (int64_t)chunk_idx * kv_stride2 + kvh_off2;
    #pragma unroll
    for (int it = 0; it < D2_ITERS; ++it) {
        int d2 = tid + it * PHOTON_BLOCK_THREADS;
        if (d2 < head_dim2) {
            k_coarse2[out_off2 + d2] = __float22half2_rn(
                make_float2(k_acc_x[it] * k_clamp, k_acc_y[it] * k_clamp));
            v_coarse2[out_off2 + d2] = __float22half2_rn(
                make_float2(v_acc_x[it] * v_clamp, v_acc_y[it] * v_clamp));
        }
    }
}

// Scalar fallback for odd head_dim or non-4B-aligned pointers.
__global__ void photon_chunk_compress_f16_scalar_kernel(
    const half* __restrict__ k_fine,
    const half* __restrict__ v_fine,
    half* __restrict__ k_coarse,
    half* __restrict__ v_coarse,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim)
{
    int32_t chunk_idx = (int32_t)blockIdx.x;
    int32_t kvh = (int32_t)blockIdx.y;
    if (kvh >= num_kv_heads || chunk_idx >= num_chunks) return;

    __shared__ float sh_k[PHOTON_NUM_WARPS];
    __shared__ float sh_v[PHOTON_NUM_WARPS];

    int tid = (int)threadIdx.x;
    float k_acc[PHOTON_MAX_D_ITERS];
    float v_acc[PHOTON_MAX_D_ITERS];
    float k_min[PHOTON_MAX_D_ITERS];
    float k_max[PHOTON_MAX_D_ITERS];
    float v_min[PHOTON_MAX_D_ITERS];
    float v_max[PHOTON_MAX_D_ITERS];

    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        k_acc[it] = 0.0f; v_acc[it] = 0.0f;
        k_min[it] = 0.0f; k_max[it] = 0.0f;
        v_min[it] = 0.0f; v_max[it] = 0.0f;
    }

    int64_t kv_stride = (int64_t)num_kv_heads * head_dim;
    int64_t chunk_tok_base = (int64_t)chunk_idx * chunk_size;
    float w_sum = 0.0f;
    float max_k_norm = 0.0f;
    float max_v_norm = 0.0f;

    for (int32_t t = 0; t < chunk_size; ++t) {
        int64_t tok_off = (chunk_tok_base + t) * kv_stride + (int64_t)kvh * head_dim;
        float k_vals[PHOTON_MAX_D_ITERS];
        float v_vals[PHOTON_MAX_D_ITERS];
        float local_k_sq = 0.0f;
        float local_v_sq = 0.0f;

        #pragma unroll
        for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
            int d = tid + it * PHOTON_BLOCK_THREADS;
            if (d < head_dim) {
                float kf = __half2float(k_fine[tok_off + d]);
                float vf = __half2float(v_fine[tok_off + d]);
                k_vals[it] = kf;
                v_vals[it] = vf;
                local_k_sq = fmaf(kf, kf, local_k_sq);
                local_v_sq = fmaf(vf, vf, local_v_sq);
            } else {
                k_vals[it] = 0.0f;
                v_vals[it] = 0.0f;
            }
        }

        float total_k_sq = 0.0f;
        float total_v_sq = 0.0f;
        block_reduce_sum2(local_k_sq, local_v_sq, sh_k, sh_v, total_k_sq, total_v_sq);
        float k_norm = sqrtf(total_k_sq);
        float v_norm = sqrtf(total_v_sq);
        max_k_norm = fmaxf(max_k_norm, k_norm);
        max_v_norm = fmaxf(max_v_norm, v_norm);

        float weight = k_norm + 1e-6f;
        w_sum += weight;

        #pragma unroll
        for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
            k_acc[it] = fmaf(weight, k_vals[it], k_acc[it]);
            v_acc[it] = fmaf(weight, v_vals[it], v_acc[it]);
            if (t == 0) {
                k_min[it] = k_vals[it]; k_max[it] = k_vals[it];
                v_min[it] = v_vals[it]; v_max[it] = v_vals[it];
            } else {
                k_min[it] = fminf(k_min[it], k_vals[it]);
                k_max[it] = fmaxf(k_max[it], k_vals[it]);
                v_min[it] = fminf(v_min[it], v_vals[it]);
                v_max[it] = fmaxf(v_max[it], v_vals[it]);
            }
        }
    }

    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    float local_ck_sq = 0.0f;
    float local_cv_sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        if (d < head_dim) {
            k_acc[it] = fminf(fmaxf(k_acc[it] * inv_w, k_min[it]), k_max[it]);
            v_acc[it] = fminf(fmaxf(v_acc[it] * inv_w, v_min[it]), v_max[it]);
            local_ck_sq = fmaf(k_acc[it], k_acc[it], local_ck_sq);
            local_cv_sq = fmaf(v_acc[it], v_acc[it], local_cv_sq);
        }
    }

    float ck_sq = 0.0f;
    float cv_sq = 0.0f;
    block_reduce_sum2(local_ck_sq, local_cv_sq, sh_k, sh_v, ck_sq, cv_sq);
    float ck_norm = sqrtf(ck_sq);
    float cv_norm = sqrtf(cv_sq);
    float k_clamp = (ck_norm > max_k_norm && ck_norm > 0.0f) ? (max_k_norm / ck_norm) : 1.0f;
    float v_clamp = (cv_norm > max_v_norm && cv_norm > 0.0f) ? (max_v_norm / cv_norm) : 1.0f;

    int64_t out_off = (int64_t)chunk_idx * kv_stride + (int64_t)kvh * head_dim;
    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        if (d < head_dim) {
            k_coarse[out_off + d] = __float2half(k_acc[it] * k_clamp);
            v_coarse[out_off + d] = __float2half(v_acc[it] * v_clamp);
        }
    }
}

// Multi-warp token-parallel hierarchical decode attention with coalesced half2 loads.
// Each of the 8 warps scans strided slices of coarse_len (with +logf(chunk_size) bias)
// and fine_len (exact W_tail, supporting up to 2,048+ tokens with zero inner barriers),
// then merges warp-local online-softmax states once at the end.
template <int D2_ITERS>
__global__ void photon_hier_attn_decode_f16_vec2_kernel(
    const half2* __restrict__ q2,
    const half2* __restrict__ k_fine2,
    const half2* __restrict__ v_fine2,
    const half2* __restrict__ k_coarse2,
    const half2* __restrict__ v_coarse2,
    half2* __restrict__ out2,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim2,
    float sm_scale,
    float coarse_log_bias)
{
    int32_t row = (int32_t)blockIdx.x;
    int32_t qh = (int32_t)blockIdx.y;
    if (qh >= num_q_heads || row >= rows) return;

    __shared__ float sh_m[PHOTON_NUM_WARPS];
    __shared__ float sh_l[PHOTON_NUM_WARPS];
    __shared__ float2 sh_acc[PHOTON_NUM_WARPS][32];

    int lane = (int)(threadIdx.x & 31);
    int warp_id = (int)(threadIdx.x >> 5);
    int32_t gqa_group = num_q_heads / num_kv_heads;
    int32_t kvh = qh / gqa_group;

    int64_t q_off2 = ((int64_t)row * num_q_heads + qh) * head_dim2;
    float qx[D2_ITERS], qy[D2_ITERS];
    float ax[D2_ITERS], ay[D2_ITERS];

    #pragma unroll
    for (int it = 0; it < D2_ITERS; ++it) {
        int d2 = lane + it * 32;
        if (d2 < head_dim2) {
            float2 qv = __half22float2(q2[q_off2 + d2]);
            qx[it] = qv.x;
            qy[it] = qv.y;
        } else {
            qx[it] = 0.0f;
            qy[it] = 0.0f;
        }
        ax[it] = 0.0f;
        ay[it] = 0.0f;
    }

    int64_t kv_stride2 = (int64_t)num_kv_heads * head_dim2;
    int64_t kvh_off2 = (int64_t)kvh * head_dim2;
    float m_w = -1e30f;
    float l_w = 0.0f;

    // Pass 1: coarse compressed chunks with +logf((float)chunk_size) mass bias
    if (coarse_len > 0 && k_coarse2 != nullptr && v_coarse2 != nullptr) {
        for (int32_t t = warp_id; t < coarse_len; t += PHOTON_NUM_WARPS) {
            int64_t tok_off2 = (int64_t)t * kv_stride2 + kvh_off2;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < D2_ITERS; ++it) {
                int d2 = lane + it * 32;
                if (d2 < head_dim2) {
                    float2 kv = __half22float2(k_coarse2[tok_off2 + d2]);
                    dot = fmaf(qx[it], kv.x, fmaf(qy[it], kv.y, dot));
                }
            }
            float score = warp_reduce_sum(dot) * sm_scale + coarse_log_bias;
            float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
            float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            #pragma unroll
            for (int it = 0; it < D2_ITERS; ++it) {
                int d2 = lane + it * 32;
                if (d2 < head_dim2) {
                    float2 vv = __half22float2(v_coarse2[tok_off2 + d2]);
                    ax[it] = fmaf(p, vv.x, ax[it] * alpha);
                    ay[it] = fmaf(p, vv.y, ay[it] * alpha);
                }
            }
        }
    }

    // Pass 2: exact uncompressed trailing window W_tail (unbiased, causal when rows > 1)
    int32_t fine_limit = (rows > 1 && fine_len >= rows) ? (fine_len - rows + row + 1) : fine_len;
    if (fine_limit < 0) fine_limit = 0;
    if (fine_limit > fine_len) fine_limit = fine_len;
    if (fine_limit > 0 && k_fine2 != nullptr && v_fine2 != nullptr) {
        for (int32_t t = warp_id; t < fine_limit; t += PHOTON_NUM_WARPS) {
            int64_t tok_off2 = (int64_t)t * kv_stride2 + kvh_off2;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < D2_ITERS; ++it) {
                int d2 = lane + it * 32;
                if (d2 < head_dim2) {
                    float2 kv = __half22float2(k_fine2[tok_off2 + d2]);
                    dot = fmaf(qx[it], kv.x, fmaf(qy[it], kv.y, dot));
                }
            }
            float score = warp_reduce_sum(dot) * sm_scale;
            float m_new = (l_w > 0.0f) ? fmaxf(m_w, score) : score;
            float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;
            #pragma unroll
            for (int it = 0; it < D2_ITERS; ++it) {
                int d2 = lane + it * 32;
                if (d2 < head_dim2) {
                    float2 vv = __half22float2(v_fine2[tok_off2 + d2]);
                    ax[it] = fmaf(p, vv.x, ax[it] * alpha);
                    ay[it] = fmaf(p, vv.y, ay[it] * alpha);
                }
            }
        }
    }

    // Multi-warp online-softmax merge across the 8 warps
    if (lane == 0) {
        sh_m[warp_id] = m_w;
        sh_l[warp_id] = l_w;
    }
    __syncthreads();

    float m_global = -1e30f;
    bool has_any = false;
    #pragma unroll
    for (int w = 0; w < PHOTON_NUM_WARPS; ++w) {
        if (sh_l[w] > 0.0f) {
            m_global = has_any ? fmaxf(m_global, sh_m[w]) : sh_m[w];
            has_any = true;
        }
    }
    float l_global = 0.0f;
    #pragma unroll
    for (int w = 0; w < PHOTON_NUM_WARPS; ++w) {
        if (sh_l[w] > 0.0f) {
            l_global += sh_l[w] * expf(sh_m[w] - m_global);
        }
    }
    float my_scale = (l_w > 0.0f) ? expf(m_w - m_global) : 0.0f;
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    #pragma unroll
    for (int it = 0; it < D2_ITERS; ++it) {
        sh_acc[warp_id][lane] = make_float2(ax[it] * my_scale, ay[it] * my_scale);
        __syncthreads();
        if (warp_id == 0) {
            int d2 = lane + it * 32;
            if (d2 < head_dim2) {
                float sum_x = 0.0f;
                float sum_y = 0.0f;
                #pragma unroll
                for (int w = 0; w < PHOTON_NUM_WARPS; ++w) {
                    float2 v = sh_acc[w][lane];
                    sum_x += v.x;
                    sum_y += v.y;
                }
                out2[q_off2 + d2] = __float22half2_rn(make_float2(sum_x * inv_l, sum_y * inv_l));
            }
        }
        __syncthreads();
    }
}

// Scalar fallback for odd head_dim or non-4B-aligned pointers.
__global__ void photon_hier_attn_decode_f16_scalar_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_fine,
    const half* __restrict__ v_fine,
    const half* __restrict__ k_coarse,
    const half* __restrict__ v_coarse,
    half* __restrict__ out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float coarse_log_bias)
{
    int32_t row = (int32_t)blockIdx.x;
    int32_t qh = (int32_t)blockIdx.y;
    if (qh >= num_q_heads || row >= rows) return;

    __shared__ float sh_warp[PHOTON_NUM_WARPS];

    int tid = (int)threadIdx.x;
    int32_t gqa_group = num_q_heads / num_kv_heads;
    int32_t kvh = qh / gqa_group;

    int64_t q_off = ((int64_t)row * num_q_heads + qh) * head_dim;
    float q_reg[PHOTON_MAX_D_ITERS];
    float acc[PHOTON_MAX_D_ITERS];
    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        q_reg[it] = (d < head_dim) ? __half2float(q[q_off + d]) : 0.0f;
        acc[it] = 0.0f;
    }

    int64_t kv_stride = (int64_t)num_kv_heads * head_dim;
    int64_t kvh_off = (int64_t)kvh * head_dim;
    float m_i = -1e30f;
    float l_i = 0.0f;

    if (coarse_len > 0 && k_coarse != nullptr && v_coarse != nullptr) {
        for (int32_t t = 0; t < coarse_len; ++t) {
            int64_t tok_off = (int64_t)t * kv_stride + kvh_off;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    dot = fmaf(q_reg[it], __half2float(k_coarse[tok_off + d]), dot);
                }
            }
            float score = block_reduce_sum(dot, sh_warp) * sm_scale + coarse_log_bias;
            float m_new = (l_i > 0.0f) ? fmaxf(m_i, score) : score;
            float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    acc[it] = fmaf(p, __half2float(v_coarse[tok_off + d]), acc[it] * alpha);
                }
            }
        }
    }

    int32_t fine_limit = (rows > 1 && fine_len >= rows) ? (fine_len - rows + row + 1) : fine_len;
    if (fine_limit < 0) fine_limit = 0;
    if (fine_limit > fine_len) fine_limit = fine_len;
    if (fine_limit > 0 && k_fine != nullptr && v_fine != nullptr) {
        for (int32_t t = 0; t < fine_limit; ++t) {
            int64_t tok_off = (int64_t)t * kv_stride + kvh_off;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    dot = fmaf(q_reg[it], __half2float(k_fine[tok_off + d]), dot);
                }
            }
            float score = block_reduce_sum(dot, sh_warp) * sm_scale;
            float m_new = (l_i > 0.0f) ? fmaxf(m_i, score) : score;
            float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    acc[it] = fmaf(p, __half2float(v_fine[tok_off + d]), acc[it] * alpha);
                }
            }
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        if (d < head_dim) {
            out[q_off + d] = __float2half(acc[it] * inv_l);
        }
    }
}

// Bottom-up hierarchical stream compression.
// Compresses [0 .. prefix_rows) by stride via L2-energy-preserving norm-weighted pooling
// and copies [prefix_rows .. rows_in) verbatim into [compressed_prefix .. compressed_prefix + tail).
__global__ void photon_compress_streams_f32_kernel(
    const float* __restrict__ streams_in,
    float* __restrict__ streams_out,
    int32_t prefix_rows,
    int32_t compressed_prefix,
    int32_t rows_out,
    int32_t stride,
    int32_t hidden_dim,
    int32_t hc_mult)
{
    int32_t out_row = (int32_t)blockIdx.x;
    int32_t h = (int32_t)blockIdx.y;
    if (h >= hc_mult || out_row >= rows_out) return;

    __shared__ float sh_warp[PHOTON_NUM_WARPS];

    int tid = (int)threadIdx.x;
    int64_t row_stride = (int64_t)hc_mult * hidden_dim;
    int64_t h_off = (int64_t)h * hidden_dim;
    float* out_ptr = streams_out + (int64_t)out_row * row_stride + h_off;

    // Exact trailing tail copy
    if (out_row >= compressed_prefix) {
        int32_t in_row = prefix_rows + (out_row - compressed_prefix);
        const float* in_ptr = streams_in + (int64_t)in_row * row_stride + h_off;
        if (in_ptr == out_ptr) return;
        for (int32_t d = tid; d < hidden_dim; d += PHOTON_BLOCK_THREADS) {
            out_ptr[d] = in_ptr[d];
        }
        return;
    }

    int32_t t_start = out_row * stride;
    int32_t t_end = t_start + stride;
    if (t_end > prefix_rows) {
        t_end = prefix_rows;
    }
    int32_t chunk_len = t_end - t_start;
    if (chunk_len <= 1) {
        const float* in_ptr = streams_in + (int64_t)t_start * row_stride + h_off;
        if (in_ptr != out_ptr) {
            for (int32_t d = tid; d < hidden_dim; d += PHOTON_BLOCK_THREADS) {
                out_ptr[d] = in_ptr[d];
            }
        }
        return;
    }

    // Norm-weighted accumulation into out_ptr with chunk RMS L2 energy tracking
    float w_sum = 0.0f;
    float energy_sq_sum = 0.0f;
    for (int32_t t = t_start; t < t_end; ++t) {
        const float* in_ptr = streams_in + (int64_t)t * row_stride + h_off;
        float local_sq = 0.0f;
        for (int32_t d = tid; d < hidden_dim; d += PHOTON_BLOCK_THREADS) {
            float v = in_ptr[d];
            local_sq = fmaf(v, v, local_sq);
        }
        float sq_t = block_reduce_sum(local_sq, sh_warp);
        float w_t = sqrtf(sq_t) + 1e-6f;
        w_sum += w_t;
        energy_sq_sum += sq_t;

        if (t == t_start) {
            for (int32_t d = tid; d < hidden_dim; d += PHOTON_BLOCK_THREADS) {
                out_ptr[d] = w_t * in_ptr[d];
            }
        } else {
            for (int32_t d = tid; d < hidden_dim; d += PHOTON_BLOCK_THREADS) {
                out_ptr[d] = fmaf(w_t, in_ptr[d], out_ptr[d]);
            }
        }
    }

    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    float local_y_sq = 0.0f;
    for (int32_t d = tid; d < hidden_dim; d += PHOTON_BLOCK_THREADS) {
        float y = out_ptr[d] * inv_w;
        local_y_sq = fmaf(y, y, local_y_sq);
    }
    float y_norm = sqrtf(block_reduce_sum(local_y_sq, sh_warp));
    float target_rms_norm = sqrtf(energy_sq_sum / (float)chunk_len);
    float gain = 1.0f;
    if (y_norm > 1e-6f) {
        gain = fminf(target_rms_norm / y_norm, sqrtf((float)chunk_len));
    }
    float final_scale = inv_w * gain;
    for (int32_t d = tid; d < hidden_dim; d += PHOTON_BLOCK_THREADS) {
        out_ptr[d] *= final_scale;
    }
}

inline bool is_aligned4(const void* p) {
    return (((uintptr_t)p) & 3u) == 0u;
}

constexpr int32_t PHOTON_SEL_MAX_PAGES = 8192;
constexpr float PHOTON_SCORE_BOUND = 1e30f;
constexpr float PHOTON_USED_SENTINEL = -3.402823466e+38f;

__device__ __forceinline__ float photon_sanitize_score(float v) {
    if (v > PHOTON_SCORE_BOUND) return PHOTON_SCORE_BOUND;
    if (v >= -PHOTON_SCORE_BOUND) return v;
    return -PHOTON_SCORE_BOUND;
}

__device__ __forceinline__ bool photon_score_better(
    float sc, int32_t p, float best_sc, int32_t best_p)
{
    if (p < 0) return false;
    if (best_p < 0) return true;
    return (sc > best_sc) || (sc == best_sc && p < best_p);
}

// Graph-safe ring-buffer append for PHOTON uncompressed fine tail.
// Copies k_new[r, h, d] / v_new[r, h, d] -> k_fine_ring[pos % tail_cap, h, d] / v_fine_ring[...].
__global__ void photon_tail_append_f16_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_fine_ring,
    half* __restrict__ v_fine_ring,
    const int32_t* __restrict__ d_positions,
    int32_t rows,
    int32_t tail_cap,
    int32_t num_kv_heads,
    int32_t head_dim)
{
    int32_t r = (int32_t)blockIdx.x;
    int32_t h = (int32_t)blockIdx.y;
    if (r >= rows || h >= num_kv_heads) return;

    int32_t pos = d_positions ? d_positions[r] : r;
    if (pos < 0) return;
    int32_t slot_idx = pos % tail_cap;

    int64_t src_off = ((int64_t)r * num_kv_heads + h) * head_dim;
    int64_t dst_off = ((int64_t)slot_idx * num_kv_heads + h) * head_dim;
    const half* ks = k_new + src_off;
    const half* vs = v_new + src_off;
    half* kd = k_fine_ring + dst_off;
    half* vd = v_fine_ring + dst_off;

    int tid = (int)threadIdx.x;
    int stride = (int)blockDim.x;

    bool ok16 = ((head_dim & 7) == 0) &&
                (((uintptr_t)ks & 15u) == 0u) && (((uintptr_t)vs & 15u) == 0u) &&
                (((uintptr_t)kd & 15u) == 0u) && (((uintptr_t)vd & 15u) == 0u);
    if (ok16) {
        int vecs = head_dim >> 3;
        const uint4* ks4 = reinterpret_cast<const uint4*>(ks);
        const uint4* vs4 = reinterpret_cast<const uint4*>(vs);
        uint4* kd4 = reinterpret_cast<uint4*>(kd);
        uint4* vd4 = reinterpret_cast<uint4*>(vd);
        for (int v = tid; v < vecs; v += stride) {
            kd4[v] = ks4[v];
            vd4[v] = vs4[v];
        }
        return;
    }

    bool ok4 = ((head_dim & 1) == 0) &&
               (((uintptr_t)ks & 3u) == 0u) && (((uintptr_t)vs & 3u) == 0u) &&
               (((uintptr_t)kd & 3u) == 0u) && (((uintptr_t)vd & 3u) == 0u);
    if (ok4) {
        int vecs = head_dim >> 1;
        const half2* ks2 = reinterpret_cast<const half2*>(ks);
        const half2* vs2 = reinterpret_cast<const half2*>(vs);
        half2* kd2 = reinterpret_cast<half2*>(kd);
        half2* vd2 = reinterpret_cast<half2*>(vd);
        for (int v = tid; v < vecs; v += stride) {
            kd2[v] = ks2[v];
            vd2[v] = vs2[v];
        }
        return;
    }

    for (int d = tid; d < head_dim; d += stride) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

// Warp-uniform scorer for a single page p over all coarse chunks mapping to p.
__device__ __forceinline__ float photon_score_page_warp(
    const half* __restrict__ q,
    const half* __restrict__ k_coarse,
    int32_t p,
    int32_t coarse_len,
    int32_t chunk_size,
    int32_t page_size,
    int32_t num_kv_heads,
    int32_t gqa_ratio,
    int32_t head_dim,
    bool vec2_ok,
    int lane)
{
    int64_t tok_lo = (int64_t)p * page_size;
    int64_t tok_hi = tok_lo + page_size;
    int32_t c_start = (int32_t)(tok_lo / chunk_size);
    int32_t c_end = (int32_t)((tok_hi + chunk_size - 1) / chunk_size);
    if (c_start < 0) c_start = 0;
    if (c_end > coarse_len) c_end = coarse_len;
    if (c_start >= c_end) return -PHOTON_SCORE_BOUND;

    float best_page_score = -PHOTON_SCORE_BOUND;
    int32_t hd2 = head_dim >> 1;

    for (int32_t c = c_start; c < c_end; ++c) {
        float chunk_score = 0.0f;
        for (int32_t kh = 0; kh < num_kv_heads; ++kh) {
            const half* k_ptr = k_coarse + ((int64_t)c * num_kv_heads + kh) * head_dim;
            float max_dot = -PHOTON_SCORE_BOUND;
            int32_t qh_base = kh * gqa_ratio;
            if (vec2_ok && hd2 <= 128) {
                const half2* k2 = reinterpret_cast<const half2*>(k_ptr);
                float2 k_reg[4];
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int32_t d2 = lane + (it << 5);
                    k_reg[it] = (d2 < hd2) ? __half22float2(k2[d2]) : make_float2(0.0f, 0.0f);
                }
                for (int32_t g = 0; g < gqa_ratio; ++g) {
                    const half2* q2 = reinterpret_cast<const half2*>(q + (int64_t)(qh_base + g) * head_dim);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        int32_t d2 = lane + (it << 5);
                        if (d2 < hd2) {
                            float2 qv = __half22float2(q2[d2]);
                            dot = fmaf(qv.x, k_reg[it].x, fmaf(qv.y, k_reg[it].y, dot));
                        }
                    }
                    dot = warp_reduce_sum(dot);
                    if (g == 0 || dot > max_dot) {
                        max_dot = dot;
                    }
                }
            } else {
                for (int32_t g = 0; g < gqa_ratio; ++g) {
                    const half* q_ptr = q + (int64_t)(qh_base + g) * head_dim;
                    float dot = 0.0f;
                    if (vec2_ok) {
                        const half2* q2 = reinterpret_cast<const half2*>(q_ptr);
                        const half2* k2 = reinterpret_cast<const half2*>(k_ptr);
                        for (int32_t d2 = lane; d2 < hd2; d2 += 32) {
                            float2 qv = __half22float2(q2[d2]);
                            float2 kv = __half22float2(k2[d2]);
                            dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, dot));
                        }
                    } else {
                        for (int32_t d = lane; d < head_dim; d += 32) {
                            dot = fmaf(__half2float(q_ptr[d]), __half2float(k_ptr[d]), dot);
                        }
                    }
                    dot = warp_reduce_sum(dot);
                    if (g == 0 || dot > max_dot) {
                        max_dot = dot;
                    }
                }
            }
            chunk_score += max_dot;
        }
        if (c == c_start || chunk_score > best_page_score) {
            best_page_score = chunk_score;
        }
    }
    return photon_sanitize_score(best_page_score);
}

// Single-block CUDA-graph-safe coarse-to-fine PHOTON page selector.
__global__ void photon_select_pages_f16_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_coarse_f16,
    const int32_t* __restrict__ d_seqlens,
    int32_t* __restrict__ d_topk_pages,
    int32_t coarse_len,
    int32_t chunk_size,
    int32_t page_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t topk_pages)
{
    __shared__ float sh_page_scores[PHOTON_SEL_MAX_PAGES];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = (int)(blockDim.x >> 5);

    int32_t seqlen = d_seqlens ? d_seqlens[0] : (coarse_len * chunk_size);
    int32_t n_pages = (seqlen > 0) ? ((seqlen + page_size - 1) / page_size) : 0;
    int32_t k_cap = topk_pages < 1024 ? topk_pages : 1024;

    if (n_pages <= k_cap) {
        for (int k = tid; k < topk_pages; k += (int)blockDim.x) {
            d_topk_pages[k] = (k < n_pages) ? k : -1;
        }
        return;
    }

    int32_t start_slot = (k_cap >= 3) ? 3 : ((k_cap >= 2) ? 2 : 1);
    if (tid == 0) {
        sh_chosen[0] = 0;
        if (k_cap >= 2) sh_chosen[1] = n_pages - 1;
        if (k_cap >= 3) sh_chosen[2] = n_pages - 2;
    }
    __syncthreads();

    int32_t gqa_ratio = num_q_heads / num_kv_heads;
    bool vec2_ok = ((head_dim & 1) == 0) &&
                   (((uintptr_t)q_f16 & 3u) == 0u) &&
                   (((uintptr_t)k_coarse_f16 & 3u) == 0u);
    bool use_cached = (n_pages <= PHOTON_SEL_MAX_PAGES);

    if (use_cached) {
        for (int32_t p = warp_id; p < n_pages; p += num_warps) {
            bool pinned = (p == 0) ||
                          (k_cap >= 2 && p == n_pages - 1) ||
                          (k_cap >= 3 && p == n_pages - 2);
            if (pinned) {
                if (lane == 0) sh_page_scores[p] = PHOTON_USED_SENTINEL;
            } else {
                float sc = (coarse_len > 0 && q_f16 && k_coarse_f16)
                    ? photon_score_page_warp(
                          q_f16, k_coarse_f16, p, coarse_len, chunk_size, page_size,
                          num_kv_heads, gqa_ratio, head_dim, vec2_ok, lane)
                    : -PHOTON_SCORE_BOUND;
                if (lane == 0) sh_page_scores[p] = sc;
            }
        }
        __syncthreads();
    }

    for (int32_t out_slot = start_slot; out_slot < k_cap; ++out_slot) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_page = -1;

        if (use_cached) {
            for (int32_t p = tid; p < n_pages; p += (int)blockDim.x) {
                float sc = sh_page_scores[p];
                if (sc > PHOTON_USED_SENTINEL && photon_score_better(sc, p, best_score, best_page)) {
                    best_score = sc;
                    best_page = p;
                }
            }
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
                if (photon_score_better(ov, oi, best_score, best_page)) {
                    best_score = ov;
                    best_page = oi;
                }
            }
            if (lane == 0) {
                sh_warp_val[warp_id] = best_score;
                sh_warp_idx[warp_id] = best_page;
            }
        } else {
            for (int32_t p = warp_id; p < n_pages; p += num_warps) {
                bool used = (p == 0) ||
                            (k_cap >= 2 && p == n_pages - 1) ||
                            (k_cap >= 3 && p == n_pages - 2);
                if (!used) {
                    for (int32_t s = start_slot; s < out_slot; ++s) {
                        if (sh_chosen[s] == p) {
                            used = true;
                            break;
                        }
                    }
                }
                if (!used) {
                    float sc = (coarse_len > 0 && q_f16 && k_coarse_f16)
                        ? photon_score_page_warp(
                              q_f16, k_coarse_f16, p, coarse_len, chunk_size, page_size,
                              num_kv_heads, gqa_ratio, head_dim, vec2_ok, lane)
                        : -PHOTON_SCORE_BOUND;
                    if (lane == 0 && photon_score_better(sc, p, best_score, best_page)) {
                        best_score = sc;
                        best_page = p;
                    }
                }
            }
            if (lane == 0) {
                sh_warp_val[warp_id] = best_score;
                sh_warp_idx[warp_id] = best_page;
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sh_chosen[out_slot] = wi;
                if (use_cached && wi >= 0 && wi < n_pages) {
                    sh_page_scores[wi] = PHOTON_USED_SENTINEL;
                }
            }
        }
        __syncthreads();
    }

    // Sort chosen page indices ascending via parallel bitonic sort
    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += (int)blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += (int)blockDim.x) {
                int i = ((idx & ~mask) << 1) | (idx & mask);
                int j = i | stride;
                bool ascending = ((i & size) == 0);
                int32_t vi = sh_chosen[i];
                int32_t vj = sh_chosen[j];
                if (ascending ? (vi > vj) : (vi < vj)) {
                    sh_chosen[i] = vj;
                    sh_chosen[j] = vi;
                }
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < topk_pages; k += (int)blockDim.x) {
        d_topk_pages[k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
}

// SparseSpec / PillarAttn (arXiv:2512.01278) verification-score EMA accumulator.
// Updates ema_page_scores[p] = ema_decay * ema_page_scores[p] + (1 - ema_decay) * verify_page_scores[p].
__global__ void pillar_accumulate_scores_kernel(
    const float* __restrict__ verify_page_scores,
    float* __restrict__ ema_page_scores,
    int num_pages,
    float ema_decay,
    float one_minus_decay)
{
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= num_pages) return;
    float prev = ema_page_scores[p];
    float cur = verify_page_scores[p];
    ema_page_scores[p] = fmaf(ema_decay, prev, one_minus_decay * cur);
}

// SparseSpec / PillarAttn (arXiv:2512.01278) top-k pillar page selector.
// Always retains [0 .. sink_pages - 1] and [num_pages - recent_pages .. num_pages - 1],
// fills remaining slots up to top_k with highest EMA-scored middle pages, and sorts ascending.
__global__ void pillar_select_topk_pages_kernel(
    const float* __restrict__ ema_page_scores,
    int32_t* __restrict__ out_page_indices,
    int num_pages,
    int top_k,
    int sink_pages,
    int recent_pages)
{
    __shared__ float sh_scores[PHOTON_SEL_MAX_PAGES];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = (int)(blockDim.x >> 5);

    int k_cap = (top_k < 1024) ? top_k : 1024;

    if (num_pages <= k_cap) {
        for (int k = tid; k < top_k; k += (int)blockDim.x) {
            out_page_indices[k] = (k < num_pages) ? k : -1;
        }
        return;
    }

    int eff_sink = sink_pages;
    if (eff_sink < 0) eff_sink = 0;
    if (eff_sink > k_cap) eff_sink = k_cap;

    int rem_after_sink = k_cap - eff_sink;
    int eff_recent = recent_pages;
    if (eff_recent < 0) eff_recent = 0;
    if (eff_recent > rem_after_sink) eff_recent = rem_after_sink;
    int recent_start = num_pages - eff_recent;
    if (recent_start < eff_sink) {
        recent_start = eff_sink;
        eff_recent = num_pages - recent_start;
    }

    int pinned_count = eff_sink + eff_recent;
    for (int i = tid; i < eff_sink; i += (int)blockDim.x) {
        sh_chosen[i] = i;
    }
    for (int i = tid; i < eff_recent; i += (int)blockDim.x) {
        sh_chosen[eff_sink + i] = recent_start + i;
    }

    bool use_cached = (num_pages <= PHOTON_SEL_MAX_PAGES);
    if (use_cached) {
        for (int p = tid; p < num_pages; p += (int)blockDim.x) {
            bool pinned = (p < eff_sink) || (p >= recent_start);
            sh_scores[p] = pinned ? PHOTON_USED_SENTINEL : photon_sanitize_score(ema_page_scores[p]);
        }
    }
    __syncthreads();

    for (int out_slot = pinned_count; out_slot < k_cap; ++out_slot) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_page = -1;

        if (use_cached) {
            for (int p = tid; p < num_pages; p += (int)blockDim.x) {
                float sc = sh_scores[p];
                if (sc > PHOTON_USED_SENTINEL && photon_score_better(sc, p, best_score, best_page)) {
                    best_score = sc;
                    best_page = p;
                }
            }
        } else {
            for (int p = eff_sink + tid; p < recent_start; p += (int)blockDim.x) {
                bool used = false;
                for (int s = pinned_count; s < out_slot; ++s) {
                    if (sh_chosen[s] == p) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    float sc = photon_sanitize_score(ema_page_scores[p]);
                    if (photon_score_better(sc, p, best_score, best_page)) {
                        best_score = sc;
                        best_page = p;
                    }
                }
            }
        }

        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
            if (photon_score_better(ov, oi, best_score, best_page)) {
                best_score = ov;
                best_page = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_page;
        }
        __syncthreads();

        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sh_chosen[out_slot] = wi;
                if (use_cached && wi >= 0 && wi < num_pages) {
                    sh_scores[wi] = PHOTON_USED_SENTINEL;
                }
            }
        }
        __syncthreads();
    }

    // Sort chosen page indices ascending via parallel bitonic sort
    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += (int)blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += (int)blockDim.x) {
                int i = ((idx & ~mask) << 1) | (idx & mask);
                int j = i | stride;
                bool ascending = ((i & size) == 0);
                int32_t vi = sh_chosen[i];
                int32_t vj = sh_chosen[j];
                if (ascending ? (vi > vj) : (vi < vj)) {
                    sh_chosen[i] = vj;
                    sh_chosen[j] = vi;
                }
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < top_k; k += (int)blockDim.x) {
        out_page_indices[k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
}

// ---------------------------------------------------------------------------
// 2-Stage Multi-CTA Parallel Page Scorer + Block-Top-K Selection for 393k+ contexts
// (n_pages > PHOTON_SEL_MAX_PAGES). Stage 2 SMEM <= 36 KB (<= 48 KB on all archs).
// ---------------------------------------------------------------------------
constexpr int32_t PHOTON_STAGE2_MAX_CAND = 4096;
__device__ float g_photon_cand_scores[PHOTON_STAGE2_MAX_CAND];
__device__ int32_t g_photon_cand_pages[PHOTON_STAGE2_MAX_CAND];

__global__ void photon_select_pages_stage1_kernel(
    const half* __restrict__ q_f16,
    const half* __restrict__ k_coarse_f16,
    const int32_t* __restrict__ d_seqlens,
    int32_t coarse_len,
    int32_t chunk_size,
    int32_t page_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t k_cap,
    int32_t num_chunks,
    int32_t chunk_pages)
{
    __shared__ float sh_scores[PHOTON_SEL_MAX_PAGES];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    const int chunk_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);
    if (chunk_id >= num_chunks) return;

    const int cand_base = chunk_id * k_cap;
    int32_t seqlen = d_seqlens ? d_seqlens[0] : (coarse_len * chunk_size);
    int32_t n_pages = (seqlen > 0) ? ((seqlen + page_size - 1) / page_size) : 0;
    const int p_start = chunk_id * chunk_pages;
    int p_end = p_start + chunk_pages;
    if (p_end > n_pages) p_end = n_pages;
    const int local_n = (p_end > p_start) ? (p_end - p_start) : 0;

    if (n_pages <= k_cap || local_n <= 0) {
        for (int k = tid; k < k_cap; k += (int)blockDim.x) {
            g_photon_cand_scores[cand_base + k] = PHOTON_USED_SENTINEL;
            g_photon_cand_pages[cand_base + k] = -1;
        }
        return;
    }

    int32_t gqa_ratio = num_q_heads / num_kv_heads;
    bool vec2_ok = ((head_dim & 1) == 0) &&
                   (((uintptr_t)q_f16 & 3u) == 0u) &&
                   (((uintptr_t)k_coarse_f16 & 3u) == 0u);

    for (int32_t lp = warp_id; lp < local_n; lp += num_warps) {
        int32_t p = p_start + lp;
        bool pinned = (p == 0) ||
                      (k_cap >= 2 && p == n_pages - 1) ||
                      (k_cap >= 3 && p == n_pages - 2);
        if (pinned) {
            if (lane == 0) sh_scores[lp] = PHOTON_USED_SENTINEL;
        } else {
            float sc = (coarse_len > 0 && q_f16 && k_coarse_f16)
                ? photon_score_page_warp(
                      q_f16, k_coarse_f16, p, coarse_len, chunk_size, page_size,
                      num_kv_heads, gqa_ratio, head_dim, vec2_ok, lane)
                : -PHOTON_SCORE_BOUND;
            if (lane == 0) sh_scores[lp] = sc;
        }
    }
    __syncthreads();

    const int take_n = (local_n < k_cap) ? local_n : k_cap;
    for (int s = 0; s < take_n; ++s) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_p = -1;
        for (int lp = tid; lp < local_n; lp += (int)blockDim.x) {
            float sc = sh_scores[lp];
            if (sc > PHOTON_USED_SENTINEL && photon_score_better(sc, p_start + lp, best_score, best_p)) {
                best_score = sc;
                best_p = p_start + lp;
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_p, m);
            if (photon_score_better(ov, oi, best_score, best_p)) {
                best_score = ov;
                best_p = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_p;
        }
        __syncthreads();
        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                g_photon_cand_scores[cand_base + s] = wv;
                g_photon_cand_pages[cand_base + s] = wi;
                if (wi >= p_start && wi < p_end) {
                    sh_scores[wi - p_start] = PHOTON_USED_SENTINEL;
                }
            }
        }
        __syncthreads();
    }
    for (int s = take_n + tid; s < k_cap; s += (int)blockDim.x) {
        g_photon_cand_scores[cand_base + s] = PHOTON_USED_SENTINEL;
        g_photon_cand_pages[cand_base + s] = -1;
    }
}

__global__ void pillar_select_stage1_kernel(
    const float* __restrict__ ema_page_scores,
    int num_pages,
    int k_cap,
    int eff_sink,
    int recent_start,
    int num_chunks,
    int chunk_pages)
{
    __shared__ float sh_scores[PHOTON_SEL_MAX_PAGES];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    const int chunk_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);
    if (chunk_id >= num_chunks) return;

    const int cand_base = chunk_id * k_cap;
    const int p_start = chunk_id * chunk_pages;
    int p_end = p_start + chunk_pages;
    if (p_end > num_pages) p_end = num_pages;
    const int local_n = (p_end > p_start) ? (p_end - p_start) : 0;

    if (num_pages <= k_cap || local_n <= 0) {
        for (int k = tid; k < k_cap; k += (int)blockDim.x) {
            g_photon_cand_scores[cand_base + k] = PHOTON_USED_SENTINEL;
            g_photon_cand_pages[cand_base + k] = -1;
        }
        return;
    }

    for (int lp = tid; lp < local_n; lp += (int)blockDim.x) {
        int p = p_start + lp;
        bool pinned = (p < eff_sink) || (p >= recent_start);
        sh_scores[lp] = pinned ? PHOTON_USED_SENTINEL : photon_sanitize_score(ema_page_scores[p]);
    }
    __syncthreads();

    const int take_n = (local_n < k_cap) ? local_n : k_cap;
    for (int s = 0; s < take_n; ++s) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_p = -1;
        for (int lp = tid; lp < local_n; lp += (int)blockDim.x) {
            float sc = sh_scores[lp];
            if (sc > PHOTON_USED_SENTINEL && photon_score_better(sc, p_start + lp, best_score, best_p)) {
                best_score = sc;
                best_p = p_start + lp;
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_p, m);
            if (photon_score_better(ov, oi, best_score, best_p)) {
                best_score = ov;
                best_p = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_p;
        }
        __syncthreads();
        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                g_photon_cand_scores[cand_base + s] = wv;
                g_photon_cand_pages[cand_base + s] = wi;
                if (wi >= p_start && wi < p_end) {
                    sh_scores[wi - p_start] = PHOTON_USED_SENTINEL;
                }
            }
        }
        __syncthreads();
    }
    for (int s = take_n + tid; s < k_cap; s += (int)blockDim.x) {
        g_photon_cand_scores[cand_base + s] = PHOTON_USED_SENTINEL;
        g_photon_cand_pages[cand_base + s] = -1;
    }
}

__global__ void photon_select_stage2_merge_kernel(
    const int32_t* __restrict__ d_seqlens,
    int32_t* __restrict__ out_page_indices,
    int32_t fallback_n_pages,
    int32_t page_size,
    int32_t top_k,
    int32_t k_cap,
    int32_t sink_pages,
    int32_t recent_pages,
    int32_t num_chunks)
{
    __shared__ float sh_scores[PHOTON_STAGE2_MAX_CAND];
    __shared__ int32_t sh_pages[PHOTON_STAGE2_MAX_CAND];
    __shared__ int32_t sh_chosen[1024];
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];
    __shared__ int32_t sh_warp_ci[32];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);

    int32_t n_pages = fallback_n_pages;
    if (d_seqlens && page_size > 0) {
        int32_t seqlen = d_seqlens[0];
        n_pages = (seqlen > 0) ? ((seqlen + page_size - 1) / page_size) : 0;
    }

    if (n_pages <= k_cap) {
        for (int k = tid; k < top_k; k += (int)blockDim.x) {
            out_page_indices[k] = (k < n_pages) ? k : -1;
        }
        return;
    }

    int eff_sink = sink_pages;
    if (eff_sink < 0) eff_sink = 0;
    if (eff_sink > k_cap) eff_sink = k_cap;
    int rem_after_sink = k_cap - eff_sink;
    int eff_recent = recent_pages;
    if (eff_recent < 0) eff_recent = 0;
    if (eff_recent > rem_after_sink) eff_recent = rem_after_sink;
    int recent_start = n_pages - eff_recent;
    if (recent_start < eff_sink) {
        recent_start = eff_sink;
        eff_recent = n_pages - recent_start;
    }
    int pinned_count = eff_sink + eff_recent;
    for (int i = tid; i < eff_sink; i += (int)blockDim.x) {
        sh_chosen[i] = i;
    }
    for (int i = tid; i < eff_recent; i += (int)blockDim.x) {
        sh_chosen[eff_sink + i] = recent_start + i;
    }

    const int total_cand = num_chunks * k_cap;
    for (int i = tid; i < total_cand; i += (int)blockDim.x) {
        sh_scores[i] = g_photon_cand_scores[i];
        sh_pages[i] = g_photon_cand_pages[i];
    }
    __syncthreads();

    for (int out_slot = pinned_count; out_slot < k_cap; ++out_slot) {
        float best_score = PHOTON_USED_SENTINEL;
        int32_t best_page = -1;
        int32_t best_ci = -1;
        for (int ci = tid; ci < total_cand; ci += (int)blockDim.x) {
            float sc = sh_scores[ci];
            int32_t pg = sh_pages[ci];
            if (pg >= 0 && sc > PHOTON_USED_SENTINEL && photon_score_better(sc, pg, best_score, best_page)) {
                best_score = sc;
                best_page = pg;
                best_ci = ci;
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
            int32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_ci, m);
            if (photon_score_better(ov, oi, best_score, best_page)) {
                best_score = ov;
                best_page = oi;
                best_ci = oc;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_page;
            sh_warp_ci[warp_id] = best_ci;
        }
        __syncthreads();
        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : PHOTON_USED_SENTINEL;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            int32_t wc = (lane < num_warps) ? sh_warp_ci[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                int32_t oc = __shfl_xor_sync(0xFFFFFFFFu, wc, m);
                if (photon_score_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                    wc = oc;
                }
            }
            if (lane == 0) {
                sh_chosen[out_slot] = wi;
                if (wc >= 0 && wc < total_cand) {
                    sh_scores[wc] = PHOTON_USED_SENTINEL;
                    sh_pages[wc] = -1;
                }
            }
        }
        __syncthreads();
    }

    int sort_n = 1;
    while (sort_n < k_cap) sort_n <<= 1;
    for (int i = k_cap + tid; i < sort_n; i += (int)blockDim.x) {
        sh_chosen[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int mask = stride - 1;
            for (int idx = tid; idx < (sort_n >> 1); idx += (int)blockDim.x) {
                int i = ((idx & ~mask) << 1) | (idx & mask);
                int j = i | stride;
                bool ascending = ((i & size) == 0);
                int32_t vi = sh_chosen[i];
                int32_t vj = sh_chosen[j];
                if (ascending ? (vi > vj) : (vi < vj)) {
                    sh_chosen[i] = vj;
                    sh_chosen[j] = vi;
                }
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < top_k; k += (int)blockDim.x) {
        out_page_indices[k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
}

// ============================================================================
// LSE-weighted hierarchical KV compression & attention with
// per-chunk/head effective multiplicity log(m_eff), m_eff = min(T, exp(H(p))).
// ============================================================================

constexpr int32_t PHOTON_LSE_SH_SCORES = 1024;

__global__ void photon_lse_compress_f16_kernel(
    const half* __restrict__ k_fine,
    const half* __restrict__ v_fine,
    const half* __restrict__ q_probe,
    half* __restrict__ k_coarse,
    half* __restrict__ v_coarse,
    float* __restrict__ log_m_eff_out,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale)
{
    const int32_t chunk_idx = (int32_t)blockIdx.x;
    const int32_t kvh = (int32_t)blockIdx.y;
    if (chunk_idx >= num_chunks || kvh >= num_kv_heads) return;

    __shared__ float sh_warp[PHOTON_NUM_WARPS];
    __shared__ float sh_scores[PHOTON_LSE_SH_SCORES];

    const int tid = (int)threadIdx.x;
    const int64_t kv_stride = (int64_t)num_kv_heads * head_dim;
    const int64_t kvh_off = (int64_t)kvh * head_dim;
    const int64_t chunk_tok_base = (int64_t)chunk_idx * chunk_size;

    float q_reg[PHOTON_MAX_D_ITERS];
    float k_acc[PHOTON_MAX_D_ITERS];
    float v_acc[PHOTON_MAX_D_ITERS];
    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        q_reg[it] = (q_probe && d < head_dim) ? __half2float(q_probe[kvh_off + d]) : 0.0f;
        k_acc[it] = 0.0f;
        v_acc[it] = 0.0f;
    }

    // Pass 1: compute per-token probe logits s_t and max logit m
    float m_val = -1e30f;
    for (int32_t t = 0; t < chunk_size; ++t) {
        int64_t tok_off = (chunk_tok_base + t) * kv_stride + kvh_off;
        float local_dot = 0.0f;
        #pragma unroll
        for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
            int d = tid + it * PHOTON_BLOCK_THREADS;
            if (d < head_dim) {
                float kf = __half2float(k_fine[tok_off + d]);
                if (q_probe) {
                    local_dot = fmaf(q_reg[it], kf, local_dot);
                } else {
                    local_dot = fmaf(kf, kf, local_dot);
                }
            }
        }
        float red = block_reduce_sum(local_dot, sh_warp);
        float s_t = q_probe ? (red * sm_scale) : (sqrtf(fmaxf(red, 0.0f)) * sm_scale);
        if (t == 0 || s_t > m_val) {
            m_val = s_t;
        }
        if (t < PHOTON_LSE_SH_SCORES && tid == 0) {
            sh_scores[t] = s_t;
        }
    }
    __syncthreads();

    // Pass 2: partition function Z = sum exp(s_t - m) and Shannon entropy H(p)
    float z_sum = 0.0f;
    float p_log_p_sum = 0.0f;
    if (chunk_size <= PHOTON_LSE_SH_SCORES) {
        float local_z = 0.0f;
        for (int32_t t = tid; t < chunk_size; t += PHOTON_BLOCK_THREADS) {
            local_z += expf(sh_scores[t] - m_val);
        }
        z_sum = block_reduce_sum(local_z, sh_warp);
        float inv_z = (z_sum > 0.0f) ? (1.0f / z_sum) : 0.0f;

        float local_h = 0.0f;
        for (int32_t t = tid; t < chunk_size; t += PHOTON_BLOCK_THREADS) {
            float p = expf(sh_scores[t] - m_val) * inv_z;
            if (p > 1e-30f) {
                local_h = fmaf(-p, logf(p), local_h);
            }
            sh_scores[t] = p;
        }
        p_log_p_sum = block_reduce_sum(local_h, sh_warp);
        __syncthreads();

        // Pass 3: softmax-weighted centroid k_coarse = sum p_t k_t, v_coarse = sum p_t v_t
        for (int32_t t = 0; t < chunk_size; ++t) {
            float p = sh_scores[t];
            int64_t tok_off = (chunk_tok_base + t) * kv_stride + kvh_off;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    k_acc[it] = fmaf(p, __half2float(k_fine[tok_off + d]), k_acc[it]);
                    v_acc[it] = fmaf(p, __half2float(v_fine[tok_off + d]), v_acc[it]);
                }
            }
        }
    } else {
        // Fallback for chunk_size > 1024: recompute logits without shared buffer overflow
        for (int32_t t = 0; t < chunk_size; ++t) {
            int64_t tok_off = (chunk_tok_base + t) * kv_stride + kvh_off;
            float local_dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    float kf = __half2float(k_fine[tok_off + d]);
                    local_dot = q_probe ? fmaf(q_reg[it], kf, local_dot) : fmaf(kf, kf, local_dot);
                }
            }
            float red = block_reduce_sum(local_dot, sh_warp);
            float s_t = q_probe ? (red * sm_scale) : (sqrtf(fmaxf(red, 0.0f)) * sm_scale);
            z_sum += expf(s_t - m_val);
        }
        float inv_z = (z_sum > 0.0f) ? (1.0f / z_sum) : 0.0f;
        for (int32_t t = 0; t < chunk_size; ++t) {
            int64_t tok_off = (chunk_tok_base + t) * kv_stride + kvh_off;
            float local_dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    float kf = __half2float(k_fine[tok_off + d]);
                    local_dot = q_probe ? fmaf(q_reg[it], kf, local_dot) : fmaf(kf, kf, local_dot);
                }
            }
            float red = block_reduce_sum(local_dot, sh_warp);
            float s_t = q_probe ? (red * sm_scale) : (sqrtf(fmaxf(red, 0.0f)) * sm_scale);
            float p = expf(s_t - m_val) * inv_z;
            if (p > 1e-30f) {
                p_log_p_sum = fmaf(-p, logf(p), p_log_p_sum);
            }
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    k_acc[it] = fmaf(p, __half2float(k_fine[tok_off + d]), k_acc[it]);
                    v_acc[it] = fmaf(p, __half2float(v_fine[tok_off + d]), v_acc[it]);
                }
            }
        }
    }

    // m_eff = min(T, exp(H(p))) => log(m_eff) = min(log(T), max(0, H(p)))
    float max_h = logf((float)chunk_size);
    float h_clamped = fminf(fmaxf(p_log_p_sum, 0.0f), max_h);
    if (tid == 0) {
        log_m_eff_out[(int64_t)chunk_idx * num_kv_heads + kvh] = h_clamped;
    }

    int64_t out_off = (int64_t)chunk_idx * kv_stride + kvh_off;
    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        if (d < head_dim) {
            k_coarse[out_off + d] = __float2half_rn(k_acc[it]);
            v_coarse[out_off + d] = __float2half_rn(v_acc[it]);
        }
    }
}

__global__ void photon_lse_hier_attn_f16_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_fine,
    const half* __restrict__ v_fine,
    const half* __restrict__ k_coarse,
    const half* __restrict__ v_coarse,
    const float* __restrict__ coarse_log_m_eff,
    half* __restrict__ out,
    float* __restrict__ lse_out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale)
{
    const int32_t row = (int32_t)blockIdx.x;
    const int32_t qh = (int32_t)blockIdx.y;
    if (row >= rows || qh >= num_q_heads) return;

    __shared__ float sh_warp[PHOTON_NUM_WARPS];

    const int tid = (int)threadIdx.x;
    const int32_t gqa_group = num_q_heads / num_kv_heads;
    const int32_t kvh = qh / gqa_group;
    const int64_t q_off = ((int64_t)row * num_q_heads + qh) * head_dim;

    float q_reg[PHOTON_MAX_D_ITERS];
    float acc[PHOTON_MAX_D_ITERS];
    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        q_reg[it] = (d < head_dim) ? __half2float(q[q_off + d]) : 0.0f;
        acc[it] = 0.0f;
    }

    const int64_t kv_stride = (int64_t)num_kv_heads * head_dim;
    const int64_t kvh_off = (int64_t)kvh * head_dim;
    float m_i = -1e30f;
    float l_i = 0.0f;

    // Pass 1: coarse chunks with per-chunk/head log(m_eff) multiplicity bias
    if (coarse_len > 0 && k_coarse != nullptr && v_coarse != nullptr) {
        for (int32_t t = 0; t < coarse_len; ++t) {
            int64_t tok_off = (int64_t)t * kv_stride + kvh_off;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    dot = fmaf(q_reg[it], __half2float(k_coarse[tok_off + d]), dot);
                }
            }
            float bias = coarse_log_m_eff ? coarse_log_m_eff[(int64_t)t * num_kv_heads + kvh] : 0.0f;
            float score = block_reduce_sum(dot, sh_warp) * sm_scale + bias;
            float m_new = (l_i > 0.0f) ? fmaxf(m_i, score) : score;
            float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    acc[it] = fmaf(p, __half2float(v_coarse[tok_off + d]), acc[it] * alpha);
                }
            }
        }
    }

    // Pass 2: fine tokens (causal when rows > 1 and fine_len >= rows)
    int32_t fine_limit = (rows > 1 && fine_len >= rows) ? (fine_len - rows + row + 1) : fine_len;
    if (fine_limit < 0) fine_limit = 0;
    if (fine_limit > fine_len) fine_limit = fine_len;
    if (fine_limit > 0 && k_fine != nullptr && v_fine != nullptr) {
        for (int32_t t = 0; t < fine_limit; ++t) {
            int64_t tok_off = (int64_t)t * kv_stride + kvh_off;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    dot = fmaf(q_reg[it], __half2float(k_fine[tok_off + d]), dot);
                }
            }
            float score = block_reduce_sum(dot, sh_warp) * sm_scale;
            float m_new = (l_i > 0.0f) ? fmaxf(m_i, score) : score;
            float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    acc[it] = fmaf(p, __half2float(v_fine[tok_off + d]), acc[it] * alpha);
                }
            }
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        if (d < head_dim) {
            out[q_off + d] = __float2half_rn(acc[it] * inv_l);
        }
    }
    if (lse_out && tid == 0) {
        lse_out[(int64_t)row * num_q_heads + qh] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1e30f;
    }
}

// ============================================================================
// Exact inclusion-exclusion subtraction when expanding promoted
// coarse chunks into exact fine tokens, with numerical guard for lse_sub ~= lse_total.
// ============================================================================

__global__ void photon_inclusion_exclusion_sub_f16_kernel(
    const half* __restrict__ q,
    half* __restrict__ o_total_io,
    float* __restrict__ lse_total_io,
    const half* __restrict__ k_coarse_sub,
    const half* __restrict__ v_coarse_sub,
    const float* __restrict__ log_m_eff_sub,
    const half* __restrict__ k_fine_add,
    const half* __restrict__ v_fine_add,
    int32_t rows,
    int32_t num_promoted,
    int32_t num_fine_add,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale)
{
    const int32_t row = (int32_t)blockIdx.x;
    const int32_t qh = (int32_t)blockIdx.y;
    if (row >= rows || qh >= num_q_heads) return;

    __shared__ float sh_warp[PHOTON_NUM_WARPS];

    const int tid = (int)threadIdx.x;
    const int32_t gqa_group = num_q_heads / num_kv_heads;
    const int32_t kvh = qh / gqa_group;
    const int64_t q_off = ((int64_t)row * num_q_heads + qh) * head_dim;
    const int64_t kv_stride = (int64_t)num_kv_heads * head_dim;
    const int64_t kvh_off = (int64_t)kvh * head_dim;

    float q_reg[PHOTON_MAX_D_ITERS];
    float o_tot[PHOTON_MAX_D_ITERS];
    float acc_sub[PHOTON_MAX_D_ITERS];
    float acc_add[PHOTON_MAX_D_ITERS];

    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        q_reg[it] = (d < head_dim) ? __half2float(q[q_off + d]) : 0.0f;
        o_tot[it] = (d < head_dim) ? __half2float(o_total_io[q_off + d]) : 0.0f;
        acc_sub[it] = 0.0f;
        acc_add[it] = 0.0f;
    }

    // 1. Compute combined coarse contribution (o_sub, lse_sub) to subtract
    float m_sub = -1e30f;
    float l_sub = 0.0f;
    if (num_promoted > 0 && k_coarse_sub != nullptr && v_coarse_sub != nullptr) {
        for (int32_t c = 0; c < num_promoted; ++c) {
            int64_t tok_off = (int64_t)c * kv_stride + kvh_off;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    dot = fmaf(q_reg[it], __half2float(k_coarse_sub[tok_off + d]), dot);
                }
            }
            float bias = log_m_eff_sub ? log_m_eff_sub[(int64_t)c * num_kv_heads + kvh] : 0.0f;
            float score = block_reduce_sum(dot, sh_warp) * sm_scale + bias;
            float m_new = (l_sub > 0.0f) ? fmaxf(m_sub, score) : score;
            float alpha = (l_sub > 0.0f) ? expf(m_sub - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_sub = l_sub * alpha + p;
            m_sub = m_new;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    acc_sub[it] = fmaf(p, __half2float(v_coarse_sub[tok_off + d]), acc_sub[it] * alpha);
                }
            }
        }
    }
    float lse_sub = (l_sub > 0.0f) ? (m_sub + logf(l_sub)) : -1e30f;
    float inv_l_sub = (l_sub > 0.0f) ? (1.0f / l_sub) : 0.0f;

    // 2. Compute exact fine-token contribution (o_add, lse_add) to add
    float m_add = -1e30f;
    float l_add = 0.0f;
    if (num_fine_add > 0 && k_fine_add != nullptr && v_fine_add != nullptr) {
        for (int32_t t = 0; t < num_fine_add; ++t) {
            int64_t tok_off = (int64_t)t * kv_stride + kvh_off;
            float dot = 0.0f;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    dot = fmaf(q_reg[it], __half2float(k_fine_add[tok_off + d]), dot);
                }
            }
            float score = block_reduce_sum(dot, sh_warp) * sm_scale;
            float m_new = (l_add > 0.0f) ? fmaxf(m_add, score) : score;
            float alpha = (l_add > 0.0f) ? expf(m_add - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_add = l_add * alpha + p;
            m_add = m_new;
            #pragma unroll
            for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
                int d = tid + it * PHOTON_BLOCK_THREADS;
                if (d < head_dim) {
                    acc_add[it] = fmaf(p, __half2float(v_fine_add[tok_off + d]), acc_add[it] * alpha);
                }
            }
        }
    }
    float lse_add = (l_add > 0.0f) ? (m_add + logf(l_add)) : -1e30f;
    float inv_l_add = (l_add > 0.0f) ? (1.0f / l_add) : 0.0f;

    // 3. Exact inclusion-exclusion in shifted log-space with near-cancellation guard
    const float lse_tot = lse_total_io[(int64_t)row * num_q_heads + qh];
    const bool has_tot = (lse_tot > -1e29f);
    const bool has_sub = (l_sub > 0.0f);
    const bool has_add = (l_add > 0.0f);

    float m_ref = -1e30f;
    if (has_tot) m_ref = fmaxf(m_ref, lse_tot);
    if (has_add) m_ref = fmaxf(m_ref, lse_add);
    if (has_sub) m_ref = fmaxf(m_ref, lse_sub);

    float z_tot = has_tot ? expf(lse_tot - m_ref) : 0.0f;
    float z_sub = has_sub ? expf(lse_sub - m_ref) : 0.0f;
    float z_add = has_add ? expf(lse_add - m_ref) : 0.0f;

    float z_rem = z_tot - z_sub;
    // Guard against catastrophic cancellation when lse_sub ~= lse_total
    const bool collapsed_rem = (!has_tot) || (z_rem <= 1e-6f * fmaxf(z_tot, 1e-30f));

    float z_new = collapsed_rem ? z_add : (z_rem + z_add);
    float lse_new = (z_new > 1e-30f) ? (m_ref + logf(z_new)) : -1e30f;
    float inv_z_new = (z_new > 1e-30f) ? (1.0f / z_new) : 0.0f;

    #pragma unroll
    for (int it = 0; it < PHOTON_MAX_D_ITERS; ++it) {
        int d = tid + it * PHOTON_BLOCK_THREADS;
        if (d < head_dim) {
            float o_add_d = acc_add[it] * inv_l_add;
            float out_d = 0.0f;
            if (z_new > 1e-30f) {
                if (collapsed_rem) {
                    out_d = o_add_d;
                } else {
                    float o_sub_d = acc_sub[it] * inv_l_sub;
                    float num = fmaf(z_tot, o_tot[it], fmaf(-z_sub, o_sub_d, z_add * o_add_d));
                    out_d = num * inv_z_new;
                }
            }
            o_total_io[q_off + d] = __float2half_rn(out_d);
        }
    }
    if (tid == 0) {
        lse_total_io[(int64_t)row * num_q_heads + qh] = lse_new;
    }
}

}  // namespace

extern "C" {

es_status_t es_photon_chunk_compress_f16(
    const void* k_fine,
    const void* v_fine,
    void* k_coarse,
    void* v_coarse,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    es_stream_t stream)
{
    if (!k_fine || !v_fine || !k_coarse || !v_coarse ||
        num_chunks <= 0 || chunk_size <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (head_dim > PHOTON_BLOCK_THREADS * PHOTON_MAX_D_ITERS) {
        return ES_ERR_UNSUPPORTED;
    }
    g_photon_chunk_size.store(chunk_size, std::memory_order_relaxed);
    dim3 grid((unsigned)num_chunks, (unsigned)num_kv_heads);
    bool vec2_ok = ((head_dim & 1) == 0) &&
                   is_aligned4(k_fine) && is_aligned4(v_fine) &&
                   is_aligned4(k_coarse) && is_aligned4(v_coarse);
    if (vec2_ok) {
        int32_t head_dim2 = head_dim >> 1;
        if (head_dim2 <= PHOTON_BLOCK_THREADS) {
            photon_chunk_compress_f16_vec2_kernel<1><<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
                (const half2*)k_fine, (const half2*)v_fine,
                (half2*)k_coarse, (half2*)v_coarse,
                num_chunks, chunk_size, num_kv_heads, head_dim2);
        } else {
            photon_chunk_compress_f16_vec2_kernel<2><<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
                (const half2*)k_fine, (const half2*)v_fine,
                (half2*)k_coarse, (half2*)v_coarse,
                num_chunks, chunk_size, num_kv_heads, head_dim2);
        }
    } else {
        photon_chunk_compress_f16_scalar_kernel<<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
            (const half*)k_fine, (const half*)v_fine,
            (half*)k_coarse, (half*)v_coarse,
            num_chunks, chunk_size, num_kv_heads, head_dim);
    }
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_photon_hier_attn_decode_f16(
    const void* q,
    const void* k_fine,
    const void* v_fine,
    const void* k_coarse,
    const void* v_coarse,
    void* out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream)
{
    if (!q || !out || rows <= 0 || fine_len < 0 || coarse_len < 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        (num_q_heads % num_kv_heads) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((fine_len > 0 && (!k_fine || !v_fine)) ||
        (coarse_len > 0 && (!k_coarse || !v_coarse))) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows > 1 && fine_len > 0 && fine_len < rows) {
        return ES_ERR_INVALID_ARG;
    }
    if (head_dim > PHOTON_BLOCK_THREADS * PHOTON_MAX_D_ITERS) {
        return ES_ERR_UNSUPPORTED;
    }
    int32_t chunk_size = g_photon_chunk_size.load(std::memory_order_relaxed);
    if (chunk_size < 1) {
        chunk_size = PHOTON_DEFAULT_CHUNK_SIZE;
    }
    float coarse_log_bias = logf((float)chunk_size);
    dim3 grid((unsigned)rows, (unsigned)num_q_heads);

    bool vec2_ok = ((head_dim & 1) == 0) &&
                   is_aligned4(q) && is_aligned4(out) &&
                   (fine_len == 0 || (is_aligned4(k_fine) && is_aligned4(v_fine))) &&
                   (coarse_len == 0 || (is_aligned4(k_coarse) && is_aligned4(v_coarse)));
    if (vec2_ok) {
        int32_t head_dim2 = head_dim >> 1;
        if (head_dim2 <= 64) {
            photon_hier_attn_decode_f16_vec2_kernel<2><<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
                (const half2*)q, (const half2*)k_fine, (const half2*)v_fine,
                (const half2*)k_coarse, (const half2*)v_coarse, (half2*)out,
                rows, fine_len, coarse_len, num_q_heads, num_kv_heads, head_dim2, sm_scale, coarse_log_bias);
        } else if (head_dim2 <= 128) {
            photon_hier_attn_decode_f16_vec2_kernel<4><<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
                (const half2*)q, (const half2*)k_fine, (const half2*)v_fine,
                (const half2*)k_coarse, (const half2*)v_coarse, (half2*)out,
                rows, fine_len, coarse_len, num_q_heads, num_kv_heads, head_dim2, sm_scale, coarse_log_bias);
        } else if (head_dim2 <= 256) {
            photon_hier_attn_decode_f16_vec2_kernel<8><<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
                (const half2*)q, (const half2*)k_fine, (const half2*)v_fine,
                (const half2*)k_coarse, (const half2*)v_coarse, (half2*)out,
                rows, fine_len, coarse_len, num_q_heads, num_kv_heads, head_dim2, sm_scale, coarse_log_bias);
        } else {
            photon_hier_attn_decode_f16_vec2_kernel<16><<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
                (const half2*)q, (const half2*)k_fine, (const half2*)v_fine,
                (const half2*)k_coarse, (const half2*)v_coarse, (half2*)out,
                rows, fine_len, coarse_len, num_q_heads, num_kv_heads, head_dim2, sm_scale, coarse_log_bias);
        }
    } else {
        photon_hier_attn_decode_f16_scalar_kernel<<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
            (const half*)q,
            (const half*)k_fine, (const half*)v_fine,
            (const half*)k_coarse, (const half*)v_coarse,
            (half*)out,
            rows, fine_len, coarse_len,
            num_q_heads, num_kv_heads, head_dim, sm_scale, coarse_log_bias);
    }
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_photon_compress_streams_f32(
    const float* streams_in,
    float* streams_out,
    int32_t rows_in,
    int32_t tail_keep,
    int32_t stride,
    int32_t hidden_dim,
    int32_t hc_mult,
    es_stream_t stream)
{
    if (!streams_in || !streams_out || streams_in == streams_out ||
        rows_in <= 0 || tail_keep < 0 || stride <= 0 ||
        hidden_dim <= 0 || hc_mult <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t eff_tail = (tail_keep > rows_in) ? rows_in : tail_keep;
    int32_t prefix_rows = rows_in - eff_tail;
    int32_t compressed_prefix = (prefix_rows > 0) ? ((prefix_rows + stride - 1) / stride) : 0;
    int32_t rows_out = compressed_prefix + eff_tail;
    if (rows_out <= 0) {
        return ES_OK;
    }
    dim3 grid((unsigned)rows_out, (unsigned)hc_mult);
    photon_compress_streams_f32_kernel<<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
        streams_in, streams_out,
        prefix_rows, compressed_prefix, rows_out,
        stride, hidden_dim, hc_mult);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_photon_tail_append_f16(
    const void* k_new,
    const void* v_new,
    void* k_fine_ring,
    void* v_fine_ring,
    const int32_t* d_positions,
    int32_t rows,
    int32_t tail_cap,
    int32_t num_kv_heads,
    int32_t head_dim,
    es_stream_t stream)
{
    if (!k_new || !v_new || !k_fine_ring || !v_fine_ring ||
        rows < 0 || tail_cap <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    dim3 grid((unsigned)rows, (unsigned)num_kv_heads, 1);
    dim3 block(128, 1, 1);
    photon_tail_append_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)k_new, (const half*)v_new,
        (half*)k_fine_ring, (half*)v_fine_ring,
        d_positions, rows, tail_cap, num_kv_heads, head_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_photon_select_pages_f16(
    const void* q_f16,
    const void* k_coarse_f16,
    const int32_t* d_seqlens,
    int32_t* d_topk_pages,
    int32_t coarse_len,
    int32_t chunk_size,
    int32_t page_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t topk_pages,
    es_stream_t stream)
{
    if (!d_topk_pages || coarse_len < 0 || chunk_size <= 0 || page_size <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || topk_pages <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (coarse_len > 0 && (!q_f16 || !k_coarse_f16)) {
        return ES_ERR_INVALID_ARG;
    }
    int64_t est_pages = ((int64_t)coarse_len * chunk_size + page_size - 1) / page_size;
    int32_t k_cap = topk_pages < 1024 ? topk_pages : 1024;
    if (est_pages > PHOTON_SEL_MAX_PAGES) {
        int32_t max_chunks = PHOTON_STAGE2_MAX_CAND / k_cap;
        int32_t min_chunks = (int32_t)((est_pages + PHOTON_SEL_MAX_PAGES - 1) / PHOTON_SEL_MAX_PAGES);
        if (min_chunks <= max_chunks) {
            int32_t want = (int32_t)((est_pages + 511) / 512);
            int32_t num_chunks = want < min_chunks ? min_chunks : (want > max_chunks ? max_chunks : want);
            int32_t chunk_pages = (int32_t)((est_pages + num_chunks - 1) / num_chunks);
            photon_select_pages_stage1_kernel<<<(unsigned)num_chunks, 256u, 0, (cudaStream_t)stream>>>(
                (const half*)q_f16, (const half*)k_coarse_f16, d_seqlens,
                coarse_len, chunk_size, page_size, num_q_heads, num_kv_heads, head_dim,
                k_cap, num_chunks, chunk_pages);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            photon_select_stage2_merge_kernel<<<1, 256u, 0, (cudaStream_t)stream>>>(
                d_seqlens, d_topk_pages, (int32_t)est_pages, page_size,
                topk_pages, k_cap, 1, 2, num_chunks);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
    }
    photon_select_pages_f16_kernel<<<1, 512u, 0, (cudaStream_t)stream>>>(
        (const half*)q_f16, (const half*)k_coarse_f16, d_seqlens, d_topk_pages,
        coarse_len, chunk_size, page_size,
        num_q_heads, num_kv_heads, head_dim, topk_pages);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

int es_pillar_accumulate_scores_f16(
    const float* verify_page_scores,
    float* ema_page_scores,
    int num_pages,
    float ema_decay,
    es_stream_t stream)
{
    if (!verify_page_scores || !ema_page_scores || num_pages < 0 ||
        ema_decay < 0.0f || ema_decay > 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_pages == 0) return ES_OK;
    int threads = 256;
    int blocks = (num_pages + threads - 1) / threads;
    pillar_accumulate_scores_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        verify_page_scores, ema_page_scores, num_pages, ema_decay, 1.0f - ema_decay);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

int es_pillar_select_topk_pages(
    const float* ema_page_scores,
    int32_t* out_page_indices,
    int num_pages,
    int top_k,
    int sink_pages,
    int recent_pages,
    es_stream_t stream)
{
    if (!ema_page_scores || !out_page_indices || num_pages < 0 ||
        top_k <= 0 || sink_pages < 0 || recent_pages < 0) {
        return ES_ERR_INVALID_ARG;
    }
    int k_cap = (top_k < 1024) ? top_k : 1024;
    if (num_pages > PHOTON_SEL_MAX_PAGES) {
        int max_chunks = PHOTON_STAGE2_MAX_CAND / k_cap;
        int min_chunks = (num_pages + PHOTON_SEL_MAX_PAGES - 1) / PHOTON_SEL_MAX_PAGES;
        if (min_chunks <= max_chunks) {
            int want = (num_pages + 511) / 512;
            int num_chunks = want < min_chunks ? min_chunks : (want > max_chunks ? max_chunks : want);
            int chunk_pages = (num_pages + num_chunks - 1) / num_chunks;
            int eff_sink = sink_pages > k_cap ? k_cap : sink_pages;
            int rem_after_sink = k_cap - eff_sink;
            int eff_recent = recent_pages > rem_after_sink ? rem_after_sink : recent_pages;
            int recent_start = num_pages - eff_recent;
            if (recent_start < eff_sink) recent_start = eff_sink;
            pillar_select_stage1_kernel<<<(unsigned)num_chunks, 256u, 0, (cudaStream_t)stream>>>(
                ema_page_scores, num_pages, k_cap, eff_sink, recent_start, num_chunks, chunk_pages);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            photon_select_stage2_merge_kernel<<<1, 256u, 0, (cudaStream_t)stream>>>(
                (const int32_t*)nullptr, out_page_indices, num_pages, 0,
                top_k, k_cap, sink_pages, recent_pages, num_chunks);
            return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
    }
    pillar_select_topk_pages_kernel<<<1, 512u, 0, (cudaStream_t)stream>>>(
        ema_page_scores, out_page_indices, num_pages, top_k, sink_pages, recent_pages);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_photon_lse_compress_f16(
    const void* k_fine,
    const void* v_fine,
    const void* q_probe,
    void* k_coarse,
    void* v_coarse,
    float* log_m_eff_out,
    int32_t num_chunks,
    int32_t chunk_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream)
{
    if (!k_fine || !v_fine || !k_coarse || !v_coarse || !log_m_eff_out ||
        num_chunks <= 0 || chunk_size <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (head_dim > PHOTON_BLOCK_THREADS * PHOTON_MAX_D_ITERS) {
        return ES_ERR_UNSUPPORTED;
    }
    dim3 grid((unsigned)num_chunks, (unsigned)num_kv_heads);
    photon_lse_compress_f16_kernel<<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
        (const half*)k_fine, (const half*)v_fine, (const half*)q_probe,
        (half*)k_coarse, (half*)v_coarse, log_m_eff_out,
        num_chunks, chunk_size, num_kv_heads, head_dim, sm_scale);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_photon_lse_hier_attn_f16(
    const void* q,
    const void* k_fine,
    const void* v_fine,
    const void* k_coarse,
    const void* v_coarse,
    const float* coarse_log_m_eff,
    void* out,
    float* lse_out,
    int32_t rows,
    int32_t fine_len,
    int32_t coarse_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream)
{
    if (!q || !out || rows <= 0 || fine_len < 0 || coarse_len < 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        (num_q_heads % num_kv_heads) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((fine_len > 0 && (!k_fine || !v_fine)) ||
        (coarse_len > 0 && (!k_coarse || !v_coarse))) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows > 1 && fine_len > 0 && fine_len < rows) {
        return ES_ERR_INVALID_ARG;
    }
    if (head_dim > PHOTON_BLOCK_THREADS * PHOTON_MAX_D_ITERS) {
        return ES_ERR_UNSUPPORTED;
    }
    dim3 grid((unsigned)rows, (unsigned)num_q_heads);
    photon_lse_hier_attn_f16_kernel<<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
        (const half*)q,
        (const half*)k_fine, (const half*)v_fine,
        (const half*)k_coarse, (const half*)v_coarse,
        coarse_log_m_eff,
        (half*)out, lse_out,
        rows, fine_len, coarse_len,
        num_q_heads, num_kv_heads, head_dim, sm_scale);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_photon_inclusion_exclusion_sub_f16(
    const void* q,
    void* o_total_io,
    float* lse_total_io,
    const void* k_coarse_sub,
    const void* v_coarse_sub,
    const float* log_m_eff_sub,
    const void* k_fine_add,
    const void* v_fine_add,
    int32_t rows,
    int32_t num_promoted,
    int32_t num_fine_add,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    es_stream_t stream)
{
    if (!q || !o_total_io || !lse_total_io ||
        rows <= 0 || num_promoted < 0 || num_fine_add < 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        (num_q_heads % num_kv_heads) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((num_promoted > 0 && (!k_coarse_sub || !v_coarse_sub)) ||
        (num_fine_add > 0 && (!k_fine_add || !v_fine_add))) {
        return ES_ERR_INVALID_ARG;
    }
    if (head_dim > PHOTON_BLOCK_THREADS * PHOTON_MAX_D_ITERS) {
        return ES_ERR_UNSUPPORTED;
    }
    if (num_promoted == 0 && num_fine_add == 0) {
        return ES_OK;
    }
    dim3 grid((unsigned)rows, (unsigned)num_q_heads);
    photon_inclusion_exclusion_sub_f16_kernel<<<grid, (unsigned)PHOTON_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
        (const half*)q,
        (half*)o_total_io, lse_total_io,
        (const half*)k_coarse_sub, (const half*)v_coarse_sub, log_m_eff_sub,
        (const half*)k_fine_add, (const half*)v_fine_add,
        rows, num_promoted, num_fine_add,
        num_q_heads, num_kv_heads, head_dim, sm_scale);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
