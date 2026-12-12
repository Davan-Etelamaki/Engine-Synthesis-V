#include "es_kernels/ops.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int NCM_VQ_THREADS = 128; // 4 warps
constexpr int NCM_VQ_WARPS = NCM_VQ_THREADS / 32;
constexpr int NCM_VQ_SH_U_CAP = 2048; // 8 KiB FP32 cache for input residual vector

// Exact nearest-codebook L2 quantization kernel:
//   r_k^i = argmin_j ||u_k^i - e_{k,j}||_2^2
// FP32 distance accumulation with deterministic lowest-index tie-break.
// Grid: num_pos, Block: 128 (4 warps).
__global__ __launch_bounds__(NCM_VQ_THREADS) void ncm_residual_vq_step_f16_kernel(
    const half* __restrict__ residual_in, // [num_pos, dim]
    const half* __restrict__ codebook,    // [codebook_size, dim]
    int32_t* __restrict__ out_codes,      // [num_pos]
    half* __restrict__ out_quantized,     // [num_pos, dim]
    int32_t num_pos,
    int32_t codebook_size,
    int32_t dim)
{
    const int32_t pos = (int32_t)blockIdx.x;
    if (pos >= num_pos) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_u[NCM_VQ_SH_U_CAP];
    __shared__ float sh_warp_dist[NCM_VQ_WARPS];
    __shared__ int32_t sh_warp_idx[NCM_VQ_WARPS];
    __shared__ int32_t sh_best_idx;

    const half* u_ptr = residual_in + (int64_t)pos * dim;
    const int32_t cached_dim = (dim < NCM_VQ_SH_U_CAP) ? dim : NCM_VQ_SH_U_CAP;
    for (int32_t d = tid; d < cached_dim; d += NCM_VQ_THREADS) {
        sh_u[d] = __half2float(u_ptr[d]);
    }
    __syncthreads();

    float best_dist = FLT_MAX;
    int32_t best_idx = 0;
    bool has_best = false;

    for (int32_t j = warp; j < codebook_size; j += NCM_VQ_WARPS) {
        const half* cb_ptr = codebook + (int64_t)j * dim;
        float dist = 0.0f;
        for (int32_t d = lane; d < dim; d += 32) {
            const float u_val = (d < NCM_VQ_SH_U_CAP) ? sh_u[d] : __half2float(u_ptr[d]);
            const float diff = u_val - __half2float(cb_ptr[d]);
            dist = fmaf(diff, diff, dist);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dist += __shfl_xor_sync(0xFFFFFFFFu, dist, off);
        }
        if (lane == 0) {
            if (!has_best || dist < best_dist || (dist == best_dist && j < best_idx)) {
                best_dist = dist;
                best_idx = j;
                has_best = true;
            }
        }
    }

    if (lane == 0) {
        sh_warp_dist[warp] = has_best ? best_dist : FLT_MAX;
        sh_warp_idx[warp] = has_best ? best_idx : codebook_size;
    }
    __syncthreads();

    if (tid == 0) {
        float g_dist = FLT_MAX;
        int32_t g_idx = 0;
        bool g_has = false;
        for (int w = 0; w < NCM_VQ_WARPS; ++w) {
            const int32_t wi = sh_warp_idx[w];
            if (wi >= codebook_size) continue;
            const float wd = sh_warp_dist[w];
            if (!g_has || wd < g_dist || (wd == g_dist && wi < g_idx)) {
                g_dist = wd;
                g_idx = wi;
                g_has = true;
            }
        }
        sh_best_idx = g_idx;
        out_codes[pos] = g_idx;
    }
    __syncthreads();

    const int32_t chosen = sh_best_idx;
    const half* chosen_cb = codebook + (int64_t)chosen * dim;
    half* out_q = out_quantized + (int64_t)pos * dim;
    for (int32_t d = tid; d < dim; d += NCM_VQ_THREADS) {
        out_q[d] = chosen_cb[d];
    }
}

// Multiscale reconstruction operator R_k (nearest or linear interpolation)
// updating cumulative reconstruction and remaining residual simultaneously:
//   z_hat^{(k)} = z_hat^{(k-1)} + R_k(e_k(r_k))
//   z^{(k)}     = z^{(k-1)}     - R_k(e_k(r_k))
// Preserves exact conservation: z_hat^{(k)} + z^{(k)} == z^{(0)}.
__global__ void ncm_upsample_accum_f16_kernel(
    const half* __restrict__ coarse,      // [coarse_len, dim]
    half* __restrict__ accum,             // [target_len, dim]
    half* __restrict__ residual_inout,    // [target_len, dim]
    int32_t coarse_len,
    int32_t target_len,
    int32_t dim,
    int32_t mode_linear)
{
    const int64_t total = (int64_t)target_len * dim;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int32_t t = (int32_t)(idx / dim);
    const int32_t d = (int32_t)(idx - (int64_t)t * dim);

    float up = 0.0f;
    if (mode_linear == 0 || coarse_len == 1 || target_len == 1) {
        int32_t src = (int32_t)(((int64_t)t * coarse_len) / target_len);
        if (src >= coarse_len) src = coarse_len - 1;
        up = __half2float(coarse[(int64_t)src * dim + d]);
    } else {
        const float pos = ((float)t * (float)(coarse_len - 1)) / (float)(target_len - 1);
        int32_t i0 = (int32_t)floorf(pos);
        if (i0 < 0) i0 = 0;
        if (i0 >= coarse_len) i0 = coarse_len - 1;
        const int32_t i1 = (i0 + 1 < coarse_len) ? (i0 + 1) : (coarse_len - 1);
        const float w1 = pos - (float)i0;
        const float w0 = 1.0f - w1;
        const float v0 = __half2float(coarse[(int64_t)i0 * dim + d]);
        const float v1 = __half2float(coarse[(int64_t)i1 * dim + d]);
        up = fmaf(w1, v1, w0 * v0);
    }

    const float cur_acc = __half2float(accum[idx]);
    const float cur_rem = __half2float(residual_inout[idx]);
    const float sum_before = cur_acc + cur_rem;
    half new_acc_h = __float2half_rn(cur_acc + up);
    half new_rem_h = __float2half_rn(sum_before - __half2float(new_acc_h));
    if (fabsf(__half2float(new_acc_h)) <= fabsf(__half2float(new_rem_h))) {
        new_acc_h = __float2half_rn(sum_before - __half2float(new_rem_h));
    }
    accum[idx] = new_acc_h;
    residual_inout[idx] = new_rem_h;
}

} // namespace

extern "C" {

es_status_t es_ncm_residual_vq_step_f16(
    const void* residual_in_f16,
    const void* codebook_f16,
    int32_t* out_codes,
    void* out_quantized_f16,
    int32_t num_pos,
    int32_t codebook_size,
    int32_t dim,
    es_stream_t stream)
{
    if (!residual_in_f16 || !codebook_f16 || !out_codes || !out_quantized_f16 ||
        num_pos <= 0 || codebook_size <= 0 || dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    ncm_residual_vq_step_f16_kernel<<<
        (unsigned int)num_pos, NCM_VQ_THREADS, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const half*>(residual_in_f16),
        reinterpret_cast<const half*>(codebook_f16),
        out_codes,
        reinterpret_cast<half*>(out_quantized_f16),
        num_pos, codebook_size, dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_ncm_upsample_accum_f16(
    const void* coarse_f16,
    void* accum_f16,
    void* residual_inout_f16,
    int32_t coarse_len,
    int32_t target_len,
    int32_t dim,
    int32_t mode_linear,
    es_stream_t stream)
{
    if (!coarse_f16 || !accum_f16 || !residual_inout_f16 ||
        coarse_len <= 0 || target_len <= 0 || dim <= 0 ||
        (mode_linear != 0 && mode_linear != 1)) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total = (int64_t)target_len * dim;
    const unsigned int threads = 256u;
    const unsigned int blocks = (unsigned int)((total + threads - 1) / threads);
    ncm_upsample_accum_f16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const half*>(coarse_f16),
        reinterpret_cast<half*>(accum_f16),
        reinterpret_cast<half*>(residual_inout_f16),
        coarse_len, target_len, dim, mode_linear);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
