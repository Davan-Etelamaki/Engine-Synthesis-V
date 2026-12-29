#include "es_kernels/ops.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <mutex>

namespace {

constexpr int32_t UNIPREFILL_SMEM_MAX_MID = 4096;

struct UniPrefillScratch {
    int32_t* d_kept_blocks = nullptr;
    int32_t kept_cap = 0;
    float* d_sort_scores = nullptr;
    int32_t* d_sort_idx = nullptr;
    int32_t sort_cap = 0;
};

static std::mutex g_uniprefill_mu;
static UniPrefillScratch g_uniprefill_scratch[16];

static cudaError_t ensure_uniprefill_scratch(
    int dev,
    int32_t need_kept,
    int32_t need_sort,
    cudaStream_t stream,
    int32_t** out_kept,
    float** out_scores,
    int32_t** out_idx)
{
    if (dev < 0 || dev >= 16) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(g_uniprefill_mu);
    UniPrefillScratch& sc = g_uniprefill_scratch[dev];
    const bool grow_kept = (need_kept > sc.kept_cap);
    const bool grow_sort = (need_sort > sc.sort_cap);
    if (grow_kept || grow_sort) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return cudaErrorStreamCaptureUnsupported;
        }
    }
    if (grow_kept) {
        int32_t new_cap = (need_kept < 256) ? 256 : need_kept;
        int32_t* ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, (size_t)new_cap * sizeof(int32_t));
        if (err != cudaSuccess) return err;
        if (sc.d_kept_blocks) {
            cudaStreamSynchronize(stream);
            cudaFree(sc.d_kept_blocks);
        }
        sc.d_kept_blocks = ptr;
        sc.kept_cap = new_cap;
    }
    if (grow_sort) {
        int32_t new_cap = need_sort;
        float* sp = nullptr;
        int32_t* ip = nullptr;
        cudaError_t err = cudaMalloc(&sp, (size_t)new_cap * sizeof(float));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&ip, (size_t)new_cap * sizeof(int32_t));
        if (err != cudaSuccess) {
            cudaFree(sp);
            return err;
        }
        if (sc.d_sort_scores || sc.d_sort_idx) {
            cudaStreamSynchronize(stream);
            if (sc.d_sort_scores) cudaFree(sc.d_sort_scores);
            if (sc.d_sort_idx) cudaFree(sc.d_sort_idx);
        }
        sc.d_sort_scores = sp;
        sc.d_sort_idx = ip;
        sc.sort_cap = new_cap;
    }
    *out_kept = sc.d_kept_blocks;
    if (out_scores) *out_scores = sc.d_sort_scores;
    if (out_idx) *out_idx = sc.d_sort_idx;
    return cudaSuccess;
}

__device__ __forceinline__ int32_t next_pow2_i32(int32_t n) {
    int32_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

__device__ __forceinline__ void bitonic_sort_score_desc(
    float* scores,
    int32_t* idxs,
    int32_t p_len,
    int tid)
{
    for (int32_t k = 2; k <= p_len; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t i = tid; i < p_len; i += 256) {
                int32_t ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    float si = scores[i];
                    float sj = scores[ixj];
                    int32_t ii = idxs[i];
                    int32_t ij = idxs[ixj];
                    bool i_valid = (ii < 0x7FFFFFFF);
                    bool j_valid = (ij < 0x7FFFFFFF);
                    bool i_better = (i_valid != j_valid) ? i_valid : ((si > sj) || (si == sj && ii < ij));
                    if ((asc && !i_better) || (!asc && i_better)) {
                        scores[i] = sj;
                        scores[ixj] = si;
                        idxs[i] = ij;
                        idxs[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void bitonic_sort_idx_asc(
    int32_t* idxs,
    int32_t p_len,
    int tid)
{
    for (int32_t k = 2; k <= p_len; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t i = tid; i < p_len; i += 256) {
                int32_t ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    int32_t ii = idxs[i];
                    int32_t ij = idxs[ixj];
                    bool i_better = (ii < ij);
                    if ((asc && !i_better) || (!asc && i_better)) {
                        idxs[i] = ij;
                        idxs[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void uniprefill_select_blocks_impl(
    const float* __restrict__ d_block_scores,
    int32_t* __restrict__ d_kept_blocks,
    float* work_scores,
    int32_t* work_idxs,
    int32_t n_blocks,
    int32_t sink_b,
    int32_t tail_b,
    int32_t n_mid,
    int32_t k_mid)
{
    const int tid = (int)threadIdx.x;

    // Pin sink blocks [0 .. sink_b - 1] and tail blocks [n_blocks - tail_b .. n_blocks - 1].
    for (int i = tid; i < sink_b; i += 256) {
        d_kept_blocks[i] = i;
    }
    const int tail_dst_base = sink_b + k_mid;
    const int tail_src_base = n_blocks - tail_b;
    for (int i = tid; i < tail_b; i += 256) {
        d_kept_blocks[tail_dst_base + i] = tail_src_base + i;
    }

    if (k_mid <= 0 || n_mid <= 0) return;

    const int32_t p_mid = next_pow2_i32(n_mid);
    for (int32_t i = tid; i < p_mid; i += 256) {
        if (i < n_mid) {
            int32_t blk = sink_b + i;
            float s = d_block_scores[blk];
            work_scores[i] = isnan(s) ? -INFINITY : s;
            work_idxs[i] = blk;
        } else {
            work_scores[i] = -INFINITY;
            work_idxs[i] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    bitonic_sort_score_desc(work_scores, work_idxs, p_mid, tid);

    const int32_t p_k = next_pow2_i32(k_mid);
    for (int32_t i = k_mid + tid; i < p_k; i += 256) {
        work_idxs[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    bitonic_sort_idx_asc(work_idxs, p_k, tid);

    for (int32_t i = tid; i < k_mid; i += 256) {
        d_kept_blocks[sink_b + i] = work_idxs[i];
    }
}

__global__ __launch_bounds__(256) void uniprefill_select_blocks_smem_kernel(
    const float* __restrict__ d_block_scores,
    int32_t* __restrict__ d_kept_blocks,
    int32_t n_blocks,
    int32_t sink_b,
    int32_t tail_b,
    int32_t n_mid,
    int32_t k_mid)
{
    __shared__ float sh_scores[UNIPREFILL_SMEM_MAX_MID];
    __shared__ int32_t sh_idxs[UNIPREFILL_SMEM_MAX_MID];
    uniprefill_select_blocks_impl(
        d_block_scores, d_kept_blocks, sh_scores, sh_idxs,
        n_blocks, sink_b, tail_b, n_mid, k_mid);
}

__global__ __launch_bounds__(256) void uniprefill_select_blocks_gmem_kernel(
    const float* __restrict__ d_block_scores,
    int32_t* __restrict__ d_kept_blocks,
    float* __restrict__ g_scores,
    int32_t* __restrict__ g_idxs,
    int32_t n_blocks,
    int32_t sink_b,
    int32_t tail_b,
    int32_t n_mid,
    int32_t k_mid)
{
    uniprefill_select_blocks_impl(
        d_block_scores, d_kept_blocks, g_scores, g_idxs,
        n_blocks, sink_b, tail_b, n_mid, k_mid);
}

// Column-parallel race-free in-place compaction: each thread owns one float4 column
// and iterates dst_b in strictly ascending order (d_kept_blocks[dst_b] >= dst_b).
__global__ __launch_bounds__(256) void uniprefill_compact_f32_vec4_kernel(
    float4* __restrict__ streams_f4,
    const int32_t* __restrict__ d_kept_blocks,
    int32_t rows,
    int32_t kept_rows,
    int32_t kept_blocks,
    int32_t block_size,
    int64_t row_stride4)
{
    const int64_t col4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col4 >= row_stride4) return;

    for (int32_t dst_b = 0; dst_b < kept_blocks; ++dst_b) {
        const int32_t src_b = d_kept_blocks[dst_b];
        if (src_b == dst_b) continue;
        const int32_t src_base = src_b * block_size;
        const int32_t dst_base = dst_b * block_size;
        const int32_t len = min(block_size, min(rows - src_base, kept_rows - dst_base));
        for (int32_t r = 0; r < len; ++r) {
            streams_f4[(int64_t)(dst_base + r) * row_stride4 + col4] =
                streams_f4[(int64_t)(src_base + r) * row_stride4 + col4];
        }
    }
}

__global__ __launch_bounds__(256) void uniprefill_compact_f32_scalar_kernel(
    float* __restrict__ streams_f32,
    const int32_t* __restrict__ d_kept_blocks,
    int32_t rows,
    int32_t kept_rows,
    int32_t kept_blocks,
    int32_t block_size,
    int64_t row_stride)
{
    const int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= row_stride) return;

    for (int32_t dst_b = 0; dst_b < kept_blocks; ++dst_b) {
        const int32_t src_b = d_kept_blocks[dst_b];
        if (src_b == dst_b) continue;
        const int32_t src_base = src_b * block_size;
        const int32_t dst_base = dst_b * block_size;
        const int32_t len = min(block_size, min(rows - src_base, kept_rows - dst_base));
        for (int32_t r = 0; r < len; ++r) {
            streams_f32[(int64_t)(dst_base + r) * row_stride + col] =
                streams_f32[(int64_t)(src_base + r) * row_stride + col];
        }
    }
}

__global__ __launch_bounds__(256) void uniprefill_compact_positions_kernel(
    int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ d_kept_blocks,
    int32_t rows,
    int32_t kept_rows,
    int32_t kept_blocks,
    int32_t block_size)
{
    const int tid = (int)threadIdx.x;
    for (int32_t dst_b = 0; dst_b < kept_blocks; ++dst_b) {
        const int32_t src_b = d_kept_blocks[dst_b];
        if (src_b == dst_b) continue;
        const int32_t src_base = src_b * block_size;
        const int32_t dst_base = dst_b * block_size;
        const int32_t len = min(block_size, min(rows - src_base, kept_rows - dst_base));
        for (int32_t r = tid; r < len; r += 256) {
            d_positions[dst_base + r] = d_positions[src_base + r];
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" {

es_status_t es_uniprefill_select_and_compact_f32(
    const float* d_block_scores,
    float* streams_f32,
    int32_t* d_positions,
    int32_t* h_out_kept_rows,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t block_size,
    int32_t sink_blocks,
    int32_t tail_blocks,
    float keep_ratio,
    es_stream_t stream)
{
    if (!d_block_scores || !streams_f32 || hidden_dim <= 0 || hc_mult <= 0 || block_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) {
        if (h_out_kept_rows) *h_out_kept_rows = 0;
        return ES_OK;
    }

    const int32_t n_blocks = (rows + block_size - 1) / block_size;
    const int32_t sink_b = (sink_blocks < 0) ? 0 : (sink_blocks > n_blocks ? n_blocks : sink_blocks);
    const int32_t tail_b = (tail_blocks < 0) ? 0 : (tail_blocks > (n_blocks - sink_b) ? (n_blocks - sink_b) : tail_blocks);

    float clamped_ratio = (keep_ratio < 0.0f) ? 0.0f : (keep_ratio > 1.0f ? 1.0f : keep_ratio);
    int32_t kept_blocks = (int32_t)lroundf((float)n_blocks * clamped_ratio);
    if (kept_blocks < sink_b + tail_b) kept_blocks = sink_b + tail_b;
    if (kept_blocks > n_blocks) kept_blocks = n_blocks;

    if (kept_blocks >= n_blocks) {
        if (h_out_kept_rows) *h_out_kept_rows = rows;
        return ES_OK;
    }

    const int32_t full_blocks = rows / block_size;
    const int32_t last_len = rows - (n_blocks - 1) * block_size;
    const int32_t n_mid = (tail_b > 0)
        ? (n_blocks - sink_b - tail_b)
        : ((full_blocks > sink_b) ? (full_blocks - sink_b) : 0);
    const int32_t k_mid = (kept_blocks - sink_b - tail_b > n_mid) ? n_mid : (kept_blocks - sink_b - tail_b);
    const int32_t eff_kept_blocks = sink_b + k_mid + tail_b;
    const int32_t kept_rows = (tail_b > 0)
        ? ((eff_kept_blocks - 1) * block_size + last_len)
        : (eff_kept_blocks * block_size);

    if (h_out_kept_rows) *h_out_kept_rows = kept_rows;
    if (eff_kept_blocks <= 0) return ES_OK;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return ES_ERR_CUDA;

    int32_t p_mid = 1;
    while (p_mid < n_mid) p_mid <<= 1;
    const bool use_smem = (p_mid <= UNIPREFILL_SMEM_MAX_MID);

    cudaStream_t cu_stream = (cudaStream_t)stream;
    int32_t* d_kept_blocks = nullptr;
    float* d_sort_scores = nullptr;
    int32_t* d_sort_idx = nullptr;
    if (ensure_uniprefill_scratch(
            dev, eff_kept_blocks, use_smem ? 0 : p_mid, cu_stream,
            &d_kept_blocks, &d_sort_scores, &d_sort_idx) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    if (use_smem) {
        uniprefill_select_blocks_smem_kernel<<<1u, 256u, 0, cu_stream>>>(
            d_block_scores, d_kept_blocks, n_blocks, sink_b, tail_b, n_mid, k_mid);
    } else {
        uniprefill_select_blocks_gmem_kernel<<<1u, 256u, 0, cu_stream>>>(
            d_block_scores, d_kept_blocks, d_sort_scores, d_sort_idx,
            n_blocks, sink_b, tail_b, n_mid, k_mid);
    }

    const int64_t row_stride = (int64_t)hc_mult * (int64_t)hidden_dim;
    if (((row_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(streams_f32) & 15u) == 0u)) {
        const int64_t row_stride4 = row_stride >> 2;
        const unsigned grid_x = (unsigned)((row_stride4 + 255) / 256);
        uniprefill_compact_f32_vec4_kernel<<<grid_x, 256u, 0, cu_stream>>>(
            reinterpret_cast<float4*>(streams_f32), d_kept_blocks,
            rows, kept_rows, eff_kept_blocks, block_size, row_stride4);
    } else {
        const unsigned grid_x = (unsigned)((row_stride + 255) / 256);
        uniprefill_compact_f32_scalar_kernel<<<grid_x, 256u, 0, cu_stream>>>(
            streams_f32, d_kept_blocks,
            rows, kept_rows, eff_kept_blocks, block_size, row_stride);
    }

    if (d_positions != nullptr) {
        uniprefill_compact_positions_kernel<<<1u, 256u, 0, cu_stream>>>(
            d_positions, d_kept_blocks, rows, kept_rows, eff_kept_blocks, block_size);
    }

    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
