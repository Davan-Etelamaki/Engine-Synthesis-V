#include "es_kernels/moe.h"
#include "common/es_pdl.cuh"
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

__device__ __forceinline__ void moe_fused_conf_prune(
    int32_t* s_ids, float* s_wts, int k_lim, float conf_prune_thresh, int32_t lda_enabled)
{
    if (conf_prune_thresh <= 0.0f || conf_prune_thresh >= 1.0f || k_lim <= 6) return;
    float tot_w = 0.0f;
    float top6_w = 0.0f;
    float sum_sq_all = 0.0f;
    float sum_sq_kept = 0.0f;
    for (int k = 0; k < k_lim; ++k) {
        float w = s_wts[k];
        tot_w += w;
        sum_sq_all += w * w;
        if (k < 6) {
            top6_w += w;
            sum_sq_kept += w * w;
        }
    }
    if (top6_w >= conf_prune_thresh * tot_w && top6_w > 0.0f) {
        float l1_scale = tot_w / top6_w;
        float scale = l1_scale;
        if (lda_enabled && sum_sq_kept > 0.0f) {
            float lda_scale = sqrtf(sum_sq_all / sum_sq_kept);
            scale = fminf(fmaxf(lda_scale, 1.0f), l1_scale);
        }
        for (int k = 0; k < 6; ++k) s_wts[k] *= scale;
        for (int k = 6; k < k_lim; ++k) {
            s_ids[k] = -1;
            s_wts[k] = 0.0f;
        }
    }
}

__global__ void moe_fused_route_gemv_kernel(
    const half* __restrict__ hidden,
    const float* __restrict__ router_logits,
    const half* __restrict__ expert_weights,
    half* __restrict__ out,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    __shared__ int32_t s_ids[32];
    __shared__ float s_wts[32];
    __shared__ float sh_cand_val[8 * 32];
    __shared__ int32_t sh_cand_idx[8 * 32];
    __shared__ float sh_wmax[8];
    __shared__ float sh_wsum[8];

    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int warp_id = threadIdx.y;
    int k_lim = top_k < 32 ? top_k : 32;
    const float* logits = router_logits + (int64_t)row * num_experts;

    es_internal::es_pdl_wait();

    if (num_experts <= 1024) {
        int stride_e = (num_experts <= 512) ? 64 : 128;
        int n_it = (num_experts <= 512) ? 2 : 4;
        int e_base = warp_id * stride_e;
        float rv[4];
        float w_max = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int e = e_base + (j << 5) + lane;
            if (j < n_it && e < num_experts) {
                float v = logits[e];
                if (isnan(v)) v = -INFINITY;
                rv[j] = v;
                if (v > w_max) w_max = v;
            } else {
                rv[j] = -INFINITY;
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            w_max = fmaxf(w_max, __shfl_xor_sync(0xFFFFFFFFu, w_max, m));
        }
        if (lane == 0) sh_wmax[warp_id] = w_max;
        __syncthreads();

        float max_l = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            max_l = fmaxf(max_l, sh_wmax[w]);
        }
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int e = e_base + (j << 5) + lane;
            if (j < n_it && e < num_experts && !isnan(rv[j])) {
                lsum += (isinf(max_l) && max_l > 0.0f) ? (rv[j] == max_l ? 1.0f : 0.0f)
                                                       : moe_ex2_approx((rv[j] - max_l) * MOE_LOG2E);
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
        }
        if (lane == 0) sh_wsum[warp_id] = lsum;

        for (int k = 0; k < k_lim; ++k) {
            float best_val = -INFINITY;
            int best_idx = -1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int e = e_base + (j << 5) + lane;
                float v = rv[j];
                if (j < n_it && e < num_experts && (best_idx < 0 || v > best_val || (v == best_val && e < best_idx))) {
                    best_val = v;
                    best_idx = e;
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
                if (oi >= 0 && (best_idx < 0 || ov > best_val || (ov == best_val && oi < best_idx))) {
                    best_val = ov;
                    best_idx = oi;
                }
            }
            if (lane == 0) {
                sh_cand_val[warp_id * k_lim + k] = best_val;
                sh_cand_idx[warp_id * k_lim + k] = best_idx;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (e_base + (j << 5) + lane == best_idx) {
                    rv[j] = -INFINITY;
                }
            }
        }
        __syncthreads();

        if (warp_id == 0) {
            float sum_all = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum_all += sh_wsum[w];
            float inv_sum = sum_all > 0.0f ? __fdividef(1.0f, sum_all) : 1.0f;

            int n_cand = 8 * k_lim;
            for (int k = 0; k < k_lim; ++k) {
                float best_val = -INFINITY;
                int best_idx = -1;
                int best_pos = -1;
                for (int p = lane; p < n_cand; p += 32) {
                    float v = sh_cand_val[p];
                    int idx = sh_cand_idx[p];
                    if (idx >= 0 && (best_idx < 0 || v > best_val || (v == best_val && idx < best_idx))) {
                        best_val = v;
                        best_idx = idx;
                        best_pos = p;
                    }
                }
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
                    int oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
                    int op = __shfl_xor_sync(0xFFFFFFFFu, best_pos, m);
                    if (oi >= 0 && (best_idx < 0 || ov > best_val || (ov == best_val && oi < best_idx))) {
                        best_val = ov;
                        best_idx = oi;
                        best_pos = op;
                    }
                }
                if (lane == 0) {
                    s_ids[k] = best_idx;
                    float ev = (isinf(max_l) && max_l > 0.0f) ? (best_val == max_l ? 1.0f : 0.0f)
                                                              : moe_ex2_approx((best_val - max_l) * MOE_LOG2E);
                    float prob = (best_idx >= 0) ? (ev * inv_sum) : 0.0f;
                    s_wts[k] = prob > 0.0f ? prob : 0.0f;
                    if (best_pos >= 0) {
                        sh_cand_val[best_pos] = -INFINITY;
                        sh_cand_idx[best_pos] = -1;
                    }
                }
                __syncwarp();
            }

            if (lane == 0) {
                moe_fused_conf_prune(s_ids, s_wts, k_lim, conf_prune_thresh, lda_enabled);
            }
        }
    } else if (warp_id == 0) {
        float local_max = -INFINITY;
        for (int e = lane; e < num_experts; e += 32) {
            float v = logits[e];
            if (isnan(v)) v = -INFINITY;
            if (v > local_max) local_max = v;
        }
        for (int m = 16; m > 0; m >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, m));
        }
        float max_l = local_max;

        float local_sum = 0.0f;
        for (int e = lane; e < num_experts; e += 32) {
            float v = logits[e];
            if (isnan(v)) v = -INFINITY;
            local_sum += (isinf(max_l) && max_l > 0.0f) ? (v == max_l ? 1.0f : 0.0f)
                                                        : moe_ex2_approx((v - max_l) * MOE_LOG2E);
        }
        for (int m = 16; m > 0; m >>= 1) {
            local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, m);
        }
        float inv_sum = local_sum > 0.0f ? __fdividef(1.0f, local_sum) : 1.0f;

        for (int k = 0; k < k_lim; ++k) {
            float best_val = -1.0f;
            int best_idx = -1;
            for (int e = lane; e < num_experts; e += 32) {
                bool used = false;
                for (int p = 0; p < k; ++p) {
                    if (s_ids[p] == e) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    float v = logits[e];
                    if (isnan(v)) v = -INFINITY;
                    float ev = (isinf(max_l) && max_l > 0.0f) ? (v == max_l ? 1.0f : 0.0f)
                                                              : moe_ex2_approx((v - max_l) * MOE_LOG2E);
                    float prob = ev * inv_sum;
                    if (prob > best_val) {
                        best_val = prob;
                        best_idx = e;
                    }
                }
            }
            for (int m = 16; m > 0; m >>= 1) {
                float other_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
                int other_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
                if (other_val > best_val || (other_val == best_val && other_idx >= 0 && (best_idx < 0 || other_idx < best_idx))) {
                    best_val = other_val;
                    best_idx = other_idx;
                }
            }
            if (lane == 0) {
                s_ids[k] = best_idx;
                s_wts[k] = best_val > 0.0f ? best_val : 0.0f;
            }
            __syncwarp();
        }

        if (lane == 0) {
            moe_fused_conf_prune(s_ids, s_wts, k_lim, conf_prune_thresh, lda_enabled);
        }
    }
    __syncthreads();

    if (col >= hidden_dim) return;

    const half* h_row = hidden + (int64_t)row * hidden_dim;
    if (!expert_weights) {
        if (lane == 0) {
            float w_sum = 0.0f;
            for (int k = 0; k < k_lim; ++k) {
                if (s_ids[k] >= 0) w_sum += s_wts[k];
            }
            out[(int64_t)row * hidden_dim + col] = __float2half(__half2float(h_row[col]) * w_sum);
        }
        return;
    }

    int64_t exp_stride = (int64_t)hidden_dim * hidden_dim;
    float col_acc = 0.0f;
    bool aligned2 = ((hidden_dim & 1) == 0) &&
                    ((reinterpret_cast<uintptr_t>(h_row) & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(expert_weights) & 3) == 0);

    for (int k = 0; k < k_lim; ++k) {
        int eid = s_ids[k];
        float rw = s_wts[k];
        if (eid < 0 || rw == 0.0f) continue;

        const half* w_row = expert_weights + (int64_t)eid * exp_stride + (int64_t)col * hidden_dim;
        float dot = 0.0f;
        if (aligned2) {
            int half_h = hidden_dim >> 1;
            const half2* h2 = reinterpret_cast<const half2*>(h_row);
            const half2* w2 = reinterpret_cast<const half2*>(w_row);
            for (int i = lane; i < half_h; i += 32) {
                float2 hf = __half22float2(h2[i]);
                float2 wf = __half22float2(w2[i]);
                dot += hf.x * wf.x + hf.y * wf.y;
            }
        } else {
            for (int i = lane; i < hidden_dim; i += 32) {
                dot += __half2float(h_row[i]) * __half2float(w_row[i]);
            }
        }
        for (int m = 16; m > 0; m >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        }
        if (lane == 0) {
            col_acc += dot * rw;
        }
    }
    if (lane == 0) {
        out[(int64_t)row * hidden_dim + col] = __float2half(col_acc);
    }
}

}  // namespace

extern "C" {

es_status_t es_moe_route_and_gemv(
    const void* hidden, const void* router_logits, const void* expert_weights,
    void* out, int32_t rows, int32_t hidden_dim, int32_t num_experts,
    int32_t top_k, float conf_prune_thresh, es_stream_t stream)
{
    if (!hidden || !router_logits || !out || hidden_dim <= 0 || num_experts <= 0 || top_k <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    if (rows > 65535) return ES_ERR_INVALID_ARG;
    const int32_t lda_enabled = es_get_moe_lda_enabled();
    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((hidden_dim + 7) / 8), (unsigned)rows, 1);
    return es_internal::launch_kernel_pdl(
               moe_fused_route_gemv_kernel, grid, block, 0, (cudaStream_t)stream,
               (const half*)hidden, (const float*)router_logits, (const half*)expert_weights,
               (half*)out, hidden_dim, num_experts, top_k, conf_prune_thresh, lda_enabled) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

}  // extern "C"
