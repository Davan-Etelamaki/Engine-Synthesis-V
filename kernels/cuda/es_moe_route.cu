#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__global__ void moe_route_prune_kernel(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    int32_t num_experts,
    int32_t top_k,
    float conf_prune_thresh)
{
    int row = blockIdx.x;
    if (threadIdx.x != 0) return;

    const float* logits = router_logits + (int64_t)row * num_experts;
    float max_l = -1e30f;
    for (int e = 0; e < num_experts; ++e) max_l = fmaxf(max_l, logits[e]);
    float sum_e = 0.0f;
    for (int e = 0; e < num_experts; ++e) sum_e += expf(logits[e] - max_l);

    int chosen[16];
    float weights[16];
    int k_lim = top_k < 16 ? top_k : 16;
    for (int k = 0; k < k_lim; ++k) {
        int best_e = -1;
        float best_w = -1.0f;
        for (int e = 0; e < num_experts; ++e) {
            bool used = false;
            for (int p = 0; p < k; ++p) if (chosen[p] == e) used = true;
            if (used) continue;
            float p_e = expf(logits[e] - max_l) / sum_e;
            if (p_e > best_w) {
                best_w = p_e;
                best_e = e;
            }
        }
        chosen[k] = best_e;
        weights[k] = best_w;
    }

    float tot_w = 0.0f, top6_w = 0.0f;
    for (int k = 0; k < k_lim; ++k) {
        tot_w += weights[k];
        if (k < 6) top6_w += weights[k];
    }
    if (conf_prune_thresh > 0.0f && k_lim > 6 && top6_w >= conf_prune_thresh * tot_w && top6_w > 0.0f) {
        float scale = tot_w / top6_w;
        for (int k = 0; k < 6; ++k) weights[k] *= scale;
        for (int k = 6; k < k_lim; ++k) {
            chosen[k] = -1;
            weights[k] = 0.0f;
        }
    }
    for (int k = 0; k < k_lim; ++k) {
        expert_ids[(int64_t)row * k_lim + k] = chosen[k];
        expert_weights[(int64_t)row * k_lim + k] = weights[k];
    }
}

__global__ void moe_weighted_accum_kernel(
    const half* __restrict__ hidden,
    const half* __restrict__ expert_weights,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ routing_w,
    half* __restrict__ out,
    int32_t hidden_dim,
    int32_t top_k)
{
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (d >= hidden_dim) return;

    float hval = __half2float(hidden[(int64_t)row * hidden_dim + d]);
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int eid = expert_ids[(int64_t)row * top_k + k];
        float rw = routing_w[(int64_t)row * top_k + k];
        if (eid < 0 || rw == 0.0f) continue;
        float ew = expert_weights ? __half2float(expert_weights[(int64_t)eid * hidden_dim + d]) : 1.0f;
        acc += hval * ew * rw;
    }
    out[(int64_t)row * hidden_dim + d] = __float2half(acc);
}

}  // namespace

extern "C" {

es_status_t es_moe_route_and_gemv(
    const void* hidden, const void* router_logits, const void* expert_weights,
    void* out, int32_t rows, int32_t hidden_dim, int32_t num_experts,
    int32_t top_k, float conf_prune_thresh, es_stream_t stream)
{
    if (!hidden || !router_logits || !out || rows <= 0 || hidden_dim <= 0 || num_experts <= 0 || top_k <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    if (cudaMallocAsync(&d_ids, (size_t)rows * top_k * sizeof(int32_t), (cudaStream_t)stream) != cudaSuccess)
        return ES_ERR_CUDA;
    if (cudaMallocAsync(&d_wts, (size_t)rows * top_k * sizeof(float), (cudaStream_t)stream) != cudaSuccess) {
        cudaFreeAsync(d_ids, (cudaStream_t)stream);
        return ES_ERR_CUDA;
    }
    moe_route_prune_kernel<<<(unsigned)rows, 1, 0, (cudaStream_t)stream>>>(
        (const float*)router_logits, d_ids, d_wts, num_experts, top_k, conf_prune_thresh);
    int threads = hidden_dim < 1024 ? hidden_dim : 1024;
    moe_weighted_accum_kernel<<<(unsigned)rows, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)hidden, (const half*)expert_weights, d_ids, d_wts, (half*)out, hidden_dim, top_k);
    cudaFreeAsync(d_ids, (cudaStream_t)stream);
    cudaFreeAsync(d_wts, (cudaStream_t)stream);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
