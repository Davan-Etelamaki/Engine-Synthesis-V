#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__global__ void gdn_step_staged_kernel(
    const half* __restrict__ qkvz,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    half* __restrict__ base_conv_state,
    float* __restrict__ base_ssm_state,
    half* __restrict__ stage_conv_state,
    float* __restrict__ stage_ssm_state,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,
    int32_t seqlen,
    int32_t num_heads,
    int32_t head_dim,
    int32_t staged_mode)
{
    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int slot = d_slots ? d_slots[b] : b;
    half* conv_dst = (staged_mode && stage_conv_state) ? stage_conv_state : base_conv_state;
    float* ssm_dst = (staged_mode && stage_ssm_state) ? stage_ssm_state : base_ssm_state;

    int dim = num_heads * head_dim;
    int cidx = h * head_dim + d;
    int64_t conv_base = ((int64_t)slot * dim + cidx) * 4;
    int64_t ssm_idx = ((int64_t)slot * num_heads + h) * head_dim + d;

    float st = ssm_dst ? ssm_dst[ssm_idx] : 0.0f;
    for (int t = 0; t < seqlen; ++t) {
        int64_t qoff = ((int64_t)b * seqlen + t) * dim + cidx;
        float x = __half2float(qkvz[qoff]);
        // Causal k=4 shift + SiLU + simple decay recurrence
        float c0 = __half2float(conv_dst[conv_base + 1]);
        float c1 = __half2float(conv_dst[conv_base + 2]);
        float c2 = __half2float(conv_dst[conv_base + 3]);
        conv_dst[conv_base + 0] = __float2half(c0);
        conv_dst[conv_base + 1] = __float2half(c1);
        conv_dst[conv_base + 2] = __float2half(c2);
        conv_dst[conv_base + 3] = __float2half(x);

        float acc = c0 * __half2float(conv_w[cidx * 4 + 0])
                  + c1 * __half2float(conv_w[cidx * 4 + 1])
                  + c2 * __half2float(conv_w[cidx * 4 + 2])
                  + x  * __half2float(conv_w[cidx * 4 + 3])
                  + (conv_b ? __half2float(conv_b[cidx]) : 0.0f);
        float silu = acc / (1.0f + expf(-acc));
        st = st * 0.99f + silu;
        out[qoff] = __float2half(st);
    }
    if (ssm_dst) ssm_dst[ssm_idx] = st;
}

}  // namespace

extern "C" {

es_status_t es_gdn_step_staged(
    const void* qkvz, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_heads, int32_t head_dim,
    int32_t staged_mode, es_stream_t stream)
{
    if (!qkvz || !conv_w || !base_conv_state || !out) return ES_ERR_INVALID_ARG;
    if (bsz <= 0 || seqlen <= 0) return ES_OK;
    dim3 grid((unsigned)bsz, (unsigned)num_heads, 1);
    dim3 block((unsigned)head_dim, 1, 1);
    gdn_step_staged_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)qkvz, (const half*)conv_w, (const half*)conv_b,
        (half*)base_conv_state, (float*)base_ssm_state,
        (half*)stage_conv_state, (float*)stage_ssm_state,
        d_slots, (half*)out, seqlen, num_heads, head_dim, staged_mode);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
