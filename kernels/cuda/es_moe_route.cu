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
    float conf_prune_thresh)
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
    if (out_shared_gate && shared_gate_w_f16) {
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
                out_shared_gate[row] = 1.0f / (1.0f + expf(-tot));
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

        int32_t* ids_out = out_expert_ids + (int64_t)row * top_k;
        float* wts_out = out_weights + (int64_t)row * top_k;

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
            float inv_sum = 1.0f / (sum_e + 1e-20f);
            float tot_w = 0.0f;
            float top6_w = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float w = wts_out[k] * inv_sum;
                wts_out[k] = w;
                tot_w += w;
                if (k < 6) top6_w += w;
            }
            if (conf_prune_thresh > 0.0f && top_k > 6 && top6_w >= conf_prune_thresh * tot_w && top6_w > 0.0f) {
                float scale = tot_w / top6_w;
                for (int k = 0; k < 6; ++k) wts_out[k] *= scale;
                for (int k = 6; k < top_k; ++k) {
                    ids_out[k] = -1;
                    wts_out[k] = 0.0f;
                }
            }
        }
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

es_status_t es_moe_topk_f32(
    const void* hidden_f16, const void* gate_w_f16, int32_t* out_expert_ids,
    float* out_weights, float* out_shared_gate, const void* shared_gate_w_f16,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    float conf_prune_thresh, es_stream_t stream)
{
    if (!hidden_f16 || !gate_w_f16 || !out_expert_ids || !out_weights ||
        hidden_dim <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    int threads = 512;
    size_t smem = (size_t)(num_experts + 32 + (hidden_dim <= 8192 ? hidden_dim : 0)) * sizeof(float);
    if (smem > 48000) {
        cudaFuncSetAttribute(moe_topk_f32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    moe_topk_f32_kernel<<<(unsigned)rows, (unsigned)threads, smem, (cudaStream_t)stream>>>(
        (const half*)hidden_f16, (const half*)gate_w_f16, out_expert_ids, out_weights,
        out_shared_gate, (const half*)shared_gate_w_f16,
        hidden_dim, num_experts, top_k, conf_prune_thresh);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
