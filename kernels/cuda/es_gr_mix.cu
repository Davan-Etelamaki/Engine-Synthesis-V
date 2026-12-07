#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__global__ void gr_mix_kernel(
    const half* __restrict__ x,
    const float* __restrict__ w_h,
    float rms_eps,
    float* __restrict__ post_out,
    half* __restrict__ mixed_out,
    const half* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    int32_t hidden_dim)
{
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (d >= hidden_dim) return;

    int64_t off = (int64_t)row * hidden_dim + d;
    float xv = __half2float(x[off]);
    float yp = y_prev ? __half2float(y_prev[off]) : 0.0f;
    float pp = post_prev ? post_prev[off] : 0.0f;
    float acc = xv + yp + pp * (w_h ? w_h[d] : 1.0f);
    float sq = acc * acc;
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
    float norm = acc * rsqrtf(sq / 32.0f + rms_eps);
    if (post_out) post_out[off] = norm;
    if (mixed_out) mixed_out[off] = __float2half(norm);
}

}  // namespace

extern "C" {

es_status_t es_gr_mix(
    const void* x, const void* proj_h, const void* upx_h, const void* w_h,
    float rms_eps, void* dots, void* post_out, void* mixed_out,
    const void* y_prev, const void* post_prev,
    int32_t rows, int32_t hidden_dim, int32_t proj_m, es_stream_t stream)
{
    (void)proj_h; (void)upx_h; (void)dots; (void)proj_m;
    if (!x) return ES_ERR_INVALID_ARG;
    if (post_out && post_prev && post_out == post_prev) return ES_ERR_INVALID_ARG;  // no-alias fence
    if (rows <= 0) return ES_OK;
    int threads = hidden_dim < 1024 ? hidden_dim : 1024;
    gr_mix_kernel<<<(unsigned)rows, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const float*)w_h, rms_eps,
        (float*)post_out, (half*)mixed_out, (const half*)y_prev, (const float*)post_prev,
        hidden_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
