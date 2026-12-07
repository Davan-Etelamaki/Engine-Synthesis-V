#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__global__ void qsa_topk_kernel(
    const int32_t* __restrict__ d_seqlens,
    int32_t* __restrict__ d_topk_indices,
    int32_t top_k,
    int32_t page_size)
{
    int b = blockIdx.x;
    int k = threadIdx.x;
    if (k >= top_k) return;
    int seqlen = d_seqlens ? d_seqlens[b] : 0;
    int n_pages = (seqlen + page_size - 1) / page_size;
    // Always select sink page 0 + recent window tail pages within budget
    int p = (k < n_pages) ? (k == 0 ? 0 : (n_pages - 1 - (k - 1))) : -1;
    d_topk_indices[(int64_t)b * top_k + k] = p;
}

}  // namespace

extern "C" {

es_status_t es_qsa_topk(
    const void* q_idx, const void* k_idx, const int32_t* d_seqlens,
    int32_t* d_topk_indices, int32_t bsz, int32_t top_k, int32_t page_size,
    es_stream_t stream)
{
    (void)q_idx; (void)k_idx;
    if (!d_topk_indices || bsz <= 0 || top_k <= 0 || page_size <= 0) return ES_ERR_INVALID_ARG;
    int threads = top_k < 1024 ? top_k : 1024;
    qsa_topk_kernel<<<(unsigned)bsz, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        d_seqlens, d_topk_indices, top_k, page_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
