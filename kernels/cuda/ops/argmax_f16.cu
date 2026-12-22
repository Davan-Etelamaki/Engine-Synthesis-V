#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "es_kernels/ops.h"
#include "../common/es_pdl.cuh"
#include "../common/es_stream_scratch.cuh"
#include <mutex>

namespace {

constexpr int ARGMAX_F16_MAX_ROWS = 512;
constexpr int ARGMAX_F16_GRID_X = 64;

struct ArgmaxF16Scratch {
    float val[ARGMAX_F16_MAX_ROWS * ARGMAX_F16_GRID_X];
    int32_t idx[ARGMAX_F16_MAX_ROWS * ARGMAX_F16_GRID_X];
};

static ArgmaxF16Scratch* get_argmax_f16_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<ArgmaxF16Scratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, false, stream);
}

__device__ __forceinline__ bool argmax_f16_better(
    float va, int32_t ia, float vb, int32_t ib)
{
    if (va > vb) return true;
    if (va == vb && ia >= 0 && (ib < 0 || ia < ib)) return true;
    return false;
}

__device__ __forceinline__ void argmax_f16_block_reduce(
    float val, int32_t idx,
    float* sh_val, int32_t* sh_idx,
    int num_warps,
    float* out_val, int32_t* out_idx)
{
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, mask);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, mask);
        if (argmax_f16_better(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        sh_val[warp] = val;
        sh_idx[warp] = idx;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < num_warps) ? sh_val[lane] : -INFINITY;
        int32_t bi = (lane < num_warps) ? sh_idx[lane] : -1;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (argmax_f16_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            *out_val = bv;
            *out_idx = bi;
        }
    }
}

__device__ __forceinline__ void argmax_f16_scan_row(
    const half* __restrict__ row,
    int32_t vocab_size,
    int start,
    int stride,
    float* out_lmax,
    int32_t* out_lmax_id)
{
    float lmax = -INFINITY;
    int32_t lmax_id = -1;

    auto upd = [&](float v, int32_t id) {
        if (argmax_f16_better(v, id, lmax, lmax_id)) {
            lmax = v;
            lmax_id = id;
        }
    };

    if ((((uintptr_t)row) & 15u) == 0u) {
        const int vec_n = vocab_size >> 3;
        const uint4* ptr8 = reinterpret_cast<const uint4*>(row);
        for (int vi = start; vi < vec_n; vi += stride) {
            const uint4 raw = ptr8[vi];
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
            const int base = vi << 3;
            upd(f0.x, base + 0); upd(f0.y, base + 1);
            upd(f1.x, base + 2); upd(f1.y, base + 3);
            upd(f2.x, base + 4); upd(f2.y, base + 5);
            upd(f3.x, base + 6); upd(f3.y, base + 7);
        }
        const int tail_start = (vec_n << 3) + start;
        for (int v = tail_start; v < vocab_size; v += stride) {
            upd(__half2float(row[v]), v);
        }
    } else {
        for (int v = start; v < vocab_size; v += stride) {
            upd(__half2float(row[v]), v);
        }
    }

    *out_lmax = lmax;
    *out_lmax_id = lmax_id;
}

__global__ __launch_bounds__(256)
void argmax_f16_rows_stage1_kernel(
    const half* __restrict__ logits,
    int32_t vocab_size,
    ArgmaxF16Scratch* __restrict__ ws)
{
    __shared__ float sh_val[8];
    __shared__ int32_t sh_idx[8];

    es_internal::es_pdl_wait();

    const int r = (int)blockIdx.y;
    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int stride = (int)(gridDim.x * blockDim.x);
    const int start = cta * (int)blockDim.x + tid;
    const half* row = logits + (int64_t)r * vocab_size;

    float lmax = -INFINITY;
    int32_t lmax_id = -1;
    argmax_f16_scan_row(row, vocab_size, start, stride, &lmax, &lmax_id);

    float best_v = -INFINITY;
    int32_t best_i = -1;
    argmax_f16_block_reduce(lmax, lmax_id, sh_val, sh_idx, 8, &best_v, &best_i);
    if (tid == 0) {
        const int out_off = r * ARGMAX_F16_GRID_X + cta;
        ws->val[out_off] = best_v;
        ws->idx[out_off] = best_i;
    }
    es_internal::es_pdl_trigger_block();
}

__global__ __launch_bounds__(ARGMAX_F16_GRID_X)
void argmax_f16_rows_stage2_kernel(
    int32_t* __restrict__ d_out_tokens,
    const ArgmaxF16Scratch* __restrict__ ws) {
    __shared__ float sh_val[4];
    __shared__ int32_t sh_idx[4];

    es_internal::es_pdl_wait();

    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int base = r * ARGMAX_F16_GRID_X;

    const float v = (tid < ARGMAX_F16_GRID_X) ? ws->val[base + tid] : -INFINITY;
    const int32_t idx = (tid < ARGMAX_F16_GRID_X) ? ws->idx[base + tid] : -1;

    float gmax = -INFINITY;
    int32_t gid = -1;
    argmax_f16_block_reduce(v, idx, sh_val, sh_idx, ARGMAX_F16_GRID_X >> 5, &gmax, &gid);
    if (tid == 0) {
        d_out_tokens[r] = (gid >= 0) ? gid : 0;
    }
}

__global__ __launch_bounds__(256)
void argmax_f16_rows_single_kernel(
    const half* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    int32_t vocab_size)
{
    __shared__ float sh_val[8];
    __shared__ int32_t sh_idx[8];

    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const half* row = logits + (int64_t)r * vocab_size;

    float lmax = -INFINITY;
    int32_t lmax_id = -1;
    argmax_f16_scan_row(row, vocab_size, tid, (int)blockDim.x, &lmax, &lmax_id);

    float gmax = -INFINITY;
    int32_t gid = -1;
    argmax_f16_block_reduce(lmax, lmax_id, sh_val, sh_idx, 8, &gmax, &gid);
    if (tid == 0) {
        d_out_tokens[r] = (gid >= 0) ? gid : 0;
    }
}

}  // namespace

extern "C" {

es_status_t es_argmax_f16_rows(
    const void* logits_f16,
    int32_t* d_out_tokens,
    int32_t rows,
    int32_t vocab_size,
    es_stream_t stream)
{
    if (!logits_f16 || !d_out_tokens || vocab_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) {
        return ES_OK;
    }
    const half* logits = reinterpret_cast<const half*>(logits_f16);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (rows <= ARGMAX_F16_MAX_ROWS && vocab_size >= 4096) {
        ArgmaxF16Scratch* ws = get_argmax_f16_scratch(cu_stream);
        if (!ws) return ES_ERR_CUDA;
        dim3 grid1((unsigned)ARGMAX_F16_GRID_X, (unsigned)rows, 1u);
        cudaError_t err = es_internal::launch_kernel_pdl(
            argmax_f16_rows_stage1_kernel,
            grid1, dim3(256u, 1u, 1u), 0, cu_stream,
            logits, vocab_size, ws);
        if (err != cudaSuccess) return ES_ERR_CUDA;
        err = es_internal::launch_kernel_pdl(
            argmax_f16_rows_stage2_kernel,
            dim3((unsigned)rows, 1u, 1u), dim3((unsigned)ARGMAX_F16_GRID_X, 1u, 1u), 0, cu_stream,
            d_out_tokens, ws);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    argmax_f16_rows_single_kernel<<<(unsigned)rows, 256u, 0, cu_stream>>>(
        logits, d_out_tokens, vocab_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
