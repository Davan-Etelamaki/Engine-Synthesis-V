#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr int32_t QSA_IDX_DIM = 64;
// Lockstep: V-side cuda.qsa_idx_dim (src/cuda/ffi.v) and the qwen4_exp load-time
// indexer gate assume this pooled row width. Change both sides together.
static_assert(QSA_IDX_DIM == 64, "QSA pooled row width must equal cuda.qsa_idx_dim (V side)");

__global__ void qsa_topk_kernel(
    const half* __restrict__ q_idx,
    const __nv_fp8_e4m3* __restrict__ k_idx,
    const int32_t* __restrict__ d_seqlens,
    int32_t* __restrict__ d_topk_indices,
    int32_t bsz,
    int32_t top_k,
    int32_t page_size)
{
    __shared__ float sh_q[QSA_IDX_DIM];
    __shared__ int32_t sh_chosen[1024];

    int b = blockIdx.x;
    if (b >= bsz) return;
    int tid = threadIdx.x;
    int seqlen = d_seqlens ? d_seqlens[b] : 0;
    int n_pages = seqlen > 0 ? (seqlen + page_size - 1) / page_size : 0;
    int k_cap = top_k < 1024 ? top_k : 1024;

    if (!q_idx || !k_idx || n_pages <= k_cap) {
        for (int k = tid; k < top_k; k += blockDim.x) {
            int p = (k < n_pages) ? (k == 0 ? 0 : (n_pages - 1 - (k - 1))) : -1;
            d_topk_indices[(int64_t)b * top_k + k] = p;
        }
        return;
    }

    // Compute contiguous page base offset for batch item b
    int64_t base_page = 0;
    if (d_seqlens) {
        for (int j = 0; j < b; ++j) {
            int sj = d_seqlens[j];
            if (sj > 0) base_page += (sj + page_size - 1) / page_size;
        }
    }

    // Cache q_idx[b, 0..63] in shared memory
    if (tid < QSA_IDX_DIM) {
        sh_q[tid] = __half2float(q_idx[(int64_t)b * QSA_IDX_DIM + tid]);
    }
    if (tid == 0) {
        // Always pin sink page 0 and most recent page n_pages - 1
        sh_chosen[0] = 0;
        if (k_cap > 1) sh_chosen[1] = n_pages - 1;
    }
    __syncthreads();

    int start_slot = (k_cap > 1) ? 2 : 1;
    int num_warps = blockDim.x >> 5;
    __shared__ float sh_warp_val[32];
    __shared__ int32_t sh_warp_idx[32];

    for (int slot = start_slot; slot < k_cap; ++slot) {
        float best_score = -1e30f;
        int32_t best_page = -1;

        for (int p = tid; p < n_pages; p += blockDim.x) {
            // Skip sink (0) and tail (n_pages - 1) and already chosen pages
            bool used = (p == 0 || p == n_pages - 1);
            if (!used) {
                for (int s = start_slot; s < slot; ++s) {
                    if (sh_chosen[s] == p) {
                        used = true;
                        break;
                    }
                }
            }
            if (!used) {
                const __nv_fp8_e4m3* kp = k_idx + (base_page + p) * QSA_IDX_DIM;
                float dot = 0.0f;
                #pragma unroll 8
                for (int d = 0; d < QSA_IDX_DIM; ++d) {
                    dot += sh_q[d] * (float)kp[d];
                }
                if (dot > best_score) {
                    best_score = dot;
                    best_page = p;
                }
            }
        }

        // Block-wide argmax reduction
        int lane = tid & 31;
        int warp_id = tid >> 5;
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_page, m);
            if (ov > best_score || (ov == best_score && oi >= 0 && (best_page < 0 || oi < best_page))) {
                best_score = ov;
                best_page = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_score;
            sh_warp_idx[warp_id] = best_page;
        }
        __syncthreads();

        if (warp_id == 0) {
            float wv = (lane < num_warps) ? sh_warp_val[lane] : -1e30f;
            int32_t wi = (lane < num_warps) ? sh_warp_idx[lane] : -1;
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                sh_chosen[slot] = wi;
            }
        }
        __syncthreads();
    }

    for (int k = tid; k < top_k; k += blockDim.x) {
        d_topk_indices[(int64_t)b * top_k + k] = (k < k_cap) ? sh_chosen[k] : -1;
    }
}

}  // namespace

extern "C" {

es_status_t es_qsa_topk(
    const void* q_idx, const void* k_idx, const int32_t* d_seqlens,
    int32_t* d_topk_indices, int32_t bsz, int32_t top_k, int32_t page_size,
    es_stream_t stream)
{
    if (!d_topk_indices || bsz <= 0 || top_k <= 0 || page_size <= 0) return ES_ERR_INVALID_ARG;
    int threads = 256;
    qsa_topk_kernel<<<(unsigned)bsz, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)q_idx, (const __nv_fp8_e4m3*)k_idx, d_seqlens, d_topk_indices, bsz, top_k, page_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
