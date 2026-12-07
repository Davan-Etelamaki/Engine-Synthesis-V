#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__global__ void moe_fused_route_gemv_kernel(
    const half* __restrict__ hidden,
    const float* __restrict__ router_logits,
    const half* __restrict__ expert_weights,
    half* __restrict__ out,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    float conf_prune_thresh)
{
    __shared__ int32_t s_ids[32];
    __shared__ float s_wts[32];

    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int warp_id = threadIdx.y;
    int k_lim = top_k < 32 ? top_k : 32;

    if (warp_id == 0) {
        const float* logits = router_logits + (int64_t)row * num_experts;

        float local_max = -1e30f;
        for (int e = lane; e < num_experts; e += 32) {
            local_max = fmaxf(local_max, logits[e]);
        }
        for (int m = 16; m > 0; m >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, m));
        }
        float max_l = local_max;

        float local_sum = 0.0f;
        for (int e = lane; e < num_experts; e += 32) {
            local_sum += expf(logits[e] - max_l);
        }
        for (int m = 16; m > 0; m >>= 1) {
            local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, m);
        }
        float inv_sum = local_sum > 0.0f ? (1.0f / local_sum) : 1.0f;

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
                    float prob = expf(logits[e] - max_l) * inv_sum;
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
            float tot_w = 0.0f;
            float top6_w = 0.0f;
            for (int k = 0; k < k_lim; ++k) {
                tot_w += s_wts[k];
                if (k < 6) top6_w += s_wts[k];
            }
            if (conf_prune_thresh > 0.0f && k_lim > 6 && top6_w >= conf_prune_thresh * tot_w && top6_w > 0.0f) {
                float scale = tot_w / top6_w;
                for (int k = 0; k < 6; ++k) s_wts[k] *= scale;
                for (int k = 6; k < k_lim; ++k) {
                    s_ids[k] = -1;
                    s_wts[k] = 0.0f;
                }
            }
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
    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((hidden_dim + 7) / 8), (unsigned)rows, 1);
    moe_fused_route_gemv_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)hidden, (const float*)router_logits, (const half*)expert_weights,
        (half*)out, hidden_dim, num_experts, top_k, conf_prune_thresh);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
