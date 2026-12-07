#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ float gr_block_sum(float val, float* sh_warps, int num_warps) {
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

__global__ void gr_mix_kernel(
    const half* __restrict__ x,
    const float* __restrict__ proj_h,
    const float* __restrict__ upx_h,
    const float* __restrict__ w_h,
    float rms_eps,
    float* __restrict__ dots,
    float* __restrict__ post_out,
    half* __restrict__ mixed_out,
    const half* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    int32_t hidden_dim,
    int32_t proj_m)
{
    __shared__ float sh_warps[32];
    __shared__ float sh_gates[64];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t row_off = (int64_t)row * hidden_dim;

    // 1. Block-wide RMSNorm energy over full hidden_dim
    float local_sq = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float xv = __half2float(x[row_off + d]);
        float yp = y_prev ? __half2float(y_prev[row_off + d]) : 0.0f;
        float v = xv + yp;
        local_sq += v * v;
    }
    float total_sq = gr_block_sum(local_sq, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

    // 2. Dynamic hyperconnection gate projection (dots[row, m]) when proj_h & proj_m > 0
    int m_lim = (proj_h && proj_m > 0) ? (proj_m < 64 ? proj_m : 64) : 0;
    for (int m = 0; m < m_lim; ++m) {
        float local_dot = 0.0f;
        const float* p_row = proj_h + (int64_t)m * hidden_dim;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float xv = __half2float(x[row_off + d]);
            float yp = y_prev ? __half2float(y_prev[row_off + d]) : 0.0f;
            float norm = (xv + yp) * inv_rms * (w_h ? w_h[d] : 1.0f);
            local_dot += norm * p_row[d];
        }
        float dsum = gr_block_sum(local_dot, sh_warps, num_warps);
        float gate = tanhf(dsum / (float)hidden_dim);
        if (tid == 0) {
            sh_gates[m] = gate;
            if (dots) {
                dots[(int64_t)row * proj_m + m] = gate;
            }
        }
        __syncthreads();
    }

    // 3. Mix normalized residual with hyperconnection up-projection + ping-pong post slot
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float xv = __half2float(x[row_off + d]);
        float yp = y_prev ? __half2float(y_prev[row_off + d]) : 0.0f;
        float pp = post_prev ? post_prev[row_off + d] : 0.0f;
        float w = w_h ? w_h[d] : 1.0f;
        float norm = (xv + yp) * inv_rms * w;

        float hc_mix = 0.0f;
        if (upx_h && m_lim > 0) {
            for (int m = 0; m < m_lim; ++m) {
                hc_mix += sh_gates[m] * upx_h[(int64_t)m * hidden_dim + d];
            }
        }
        float out_val = norm + pp * w + hc_mix;
        if (post_out) post_out[row_off + d] = out_val;
        if (mixed_out) mixed_out[row_off + d] = __float2half(out_val);
    }
}

}  // namespace

extern "C" {

es_status_t es_gr_mix(
    const void* x, const void* proj_h, const void* upx_h, const void* w_h,
    float rms_eps, void* dots, void* post_out, void* mixed_out,
    const void* y_prev, const void* post_prev,
    int32_t rows, int32_t hidden_dim, int32_t proj_m, es_stream_t stream)
{
    if (!x || hidden_dim <= 0) return ES_ERR_INVALID_ARG;
    if (post_out && post_prev && post_out == post_prev) return ES_ERR_INVALID_ARG;  // no-alias fence
    if (rows <= 0) return ES_OK;
    int threads = 256;
    if (hidden_dim < threads) {
        threads = ((hidden_dim + 31) / 32) * 32;
    }
    gr_mix_kernel<<<(unsigned)rows, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const float*)proj_h, (const float*)upx_h, (const float*)w_h,
        rms_eps, (float*)dots, (float*)post_out, (half*)mixed_out,
        (const half*)y_prev, (const float*)post_prev, hidden_dim, proj_m);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
