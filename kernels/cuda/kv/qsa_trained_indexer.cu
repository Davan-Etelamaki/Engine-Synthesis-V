#include "es_kernels/kv_cache.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int QSA_IDX_MAX_TOPK = 512;
constexpr int QSA_IDX_SORT_N = 1024;
constexpr int QSA_IDX_BLOCK_THREADS = 512;
constexpr int QSA_IDX_SH_Q_CAP = 2048;

__global__ void qsa_indexer_compress_4tok_f16_kernel(
    half* __restrict__ dst_blocks,
    const half* __restrict__ src_keys,
    int num_blocks,
    int n_heads,
    int head_dim,
    int compress_ratio)
{
    int64_t token_stride = (int64_t)n_heads * head_dim;
    int64_t total = (int64_t)num_blocks * token_stride;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float inv_cr = 1.0f / (float)compress_ratio;

    for (int64_t i = idx; i < total; i += stride) {
        int64_t b = i / token_stride;
        int64_t rem = i - b * token_stride;
        int64_t base = b * (int64_t)compress_ratio * token_stride + rem;
        float acc = 0.0f;
        for (int t = 0; t < compress_ratio; ++t) {
            acc += __half2float(src_keys[base + (int64_t)t * token_stride]);
        }
        dst_blocks[i] = __float2half_rn(acc * inv_cr);
    }
}

__device__ __forceinline__ bool qsa_idx_better(float sa, int ia, float sb, int ib) {
    if (sa != sb) return sa > sb;
    return ia < ib;
}

__device__ __forceinline__ void qsa_bitonic_sort_1024(
    float* sh_scores,
    int* sh_ids,
    int tid)
{
    for (int k = 2; k <= QSA_IDX_SORT_N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int low_mask = j - 1;
            int i = ((tid & ~low_mask) << 1) | (tid & low_mask);
            int ixj = i | j;
            bool want_i_better = ((i & k) == 0);
            float si = sh_scores[i];
            int idi = sh_ids[i];
            float sj = sh_scores[ixj];
            int idj = sh_ids[ixj];
            bool i_is_better = qsa_idx_better(si, idi, sj, idj);
            if (want_i_better ? !i_is_better : i_is_better) {
                sh_scores[i] = sj;
                sh_ids[i] = idj;
                sh_scores[ixj] = si;
                sh_ids[ixj] = idi;
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(QSA_IDX_BLOCK_THREADS) void qsa_indexer_score_topk_f16_kernel(
    int* __restrict__ out_block_ids,
    float* __restrict__ out_scores,
    int* __restrict__ hot_page_recency,
    const half* __restrict__ q_idx,
    const half* __restrict__ k_blocks,
    const half* __restrict__ head_weights,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    int page_blocks,
    int token_pos)
{
    __shared__ float sh_scores[QSA_IDX_SORT_N];
    __shared__ int sh_ids[QSA_IDX_SORT_N];
    __shared__ float sh_q[QSA_IDX_SH_Q_CAP];

    int tid = (int)threadIdx.x;
    int q_elems = n_heads * head_dim;
    bool use_sh_q = (q_elems <= QSA_IDX_SH_Q_CAP);
    if (use_sh_q) {
        for (int idx = tid; idx < q_elems; idx += QSA_IDX_BLOCK_THREADS) {
            sh_q[idx] = __half2float(q_idx[idx]);
        }
    }

    sh_scores[tid] = -INFINITY;
    sh_ids[tid] = INT_MAX;
    sh_scores[QSA_IDX_MAX_TOPK + tid] = -INFINITY;
    sh_ids[QSA_IDX_MAX_TOPK + tid] = INT_MAX;
    __syncthreads();

    for (int base = 0; base < num_blocks; base += QSA_IDX_MAX_TOPK) {
        int b = base + tid;
        float score = -INFINITY;
        int bid = INT_MAX;
        if (b < num_blocks) {
            float acc = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                float dot = 0.0f;
                const half* k_ptr = k_blocks + ((int64_t)b * n_heads + h) * head_dim;
                if (use_sh_q) {
                    const float* q_ptr = sh_q + h * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += q_ptr[d] * __half2float(k_ptr[d]);
                    }
                } else {
                    const half* q_ptr = q_idx + (int64_t)h * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += __half2float(q_ptr[d]) * __half2float(k_ptr[d]);
                    }
                }
                float relu_dot = fmaxf(0.0f, dot);
                float w = (head_weights != nullptr) ? __half2float(head_weights[h]) : 1.0f;
                acc += w * relu_dot;
            }
            score = acc;
            bid = b;
        }
        sh_scores[QSA_IDX_MAX_TOPK + tid] = score;
        sh_ids[QSA_IDX_MAX_TOPK + tid] = bid;
        __syncthreads();

        qsa_bitonic_sort_1024(sh_scores, sh_ids, tid);
    }

    int k_out = (top_k < num_blocks) ? top_k : num_blocks;
    if (tid < k_out) {
        int chosen = sh_ids[tid];
        out_block_ids[tid] = chosen;
        if (out_scores != nullptr) {
            out_scores[tid] = sh_scores[tid];
        }
        if (hot_page_recency != nullptr && page_blocks > 0 && chosen >= 0) {
            atomicMax(&hot_page_recency[chosen / page_blocks], token_pos);
        }
    }
}

} // namespace

extern "C" int es_qsa_indexer_compress_4tok_f16(
    void* dst_blocks_f16,
    const void* src_keys_f16,
    int num_tokens,
    int n_heads,
    int head_dim,
    int compress_ratio,
    void* stream)
{
    if (!dst_blocks_f16 || !src_keys_f16 || num_tokens < 0 || n_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int cr = (compress_ratio > 0) ? compress_ratio : 4;
    int num_blocks = num_tokens / cr;
    if (num_blocks <= 0) {
        return ES_OK;
    }

    int64_t total = (int64_t)num_blocks * n_heads * head_dim;
    int threads = 256;
    int64_t blocks64 = (total + threads - 1) / threads;
    int blocks = (blocks64 > 65535) ? 65535 : (int)blocks64;

    qsa_indexer_compress_4tok_f16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<half*>(dst_blocks_f16),
        reinterpret_cast<const half*>(src_keys_f16),
        num_blocks,
        n_heads,
        head_dim,
        cr);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" int es_qsa_indexer_score_topk_f16(
    int* out_block_ids,
    float* out_scores,
    int* hot_page_recency,
    const void* q_idx_f16,
    const void* k_blocks_f16,
    const void* head_weights_f16,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    int page_blocks,
    int token_pos,
    void* stream)
{
    if (!out_block_ids || !q_idx_f16 || !k_blocks_f16 ||
        num_blocks < 0 || n_heads <= 0 || head_dim <= 0 ||
        top_k <= 0 || top_k > QSA_IDX_MAX_TOPK) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_blocks == 0) {
        return ES_OK;
    }

    qsa_indexer_score_topk_f16_kernel<<<1, QSA_IDX_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
        out_block_ids,
        out_scores,
        hot_page_recency,
        reinterpret_cast<const half*>(q_idx_f16),
        reinterpret_cast<const half*>(k_blocks_f16),
        reinterpret_cast<const half*>(head_weights_f16),
        num_blocks,
        n_heads,
        head_dim,
        top_k,
        page_blocks,
        token_pos);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
