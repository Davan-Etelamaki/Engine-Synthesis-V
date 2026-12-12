#include "es_kernels/moe.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

// ---------------------------------------------------------------------------
// 1. EXPDEC Shared-Memory Activation Staging (rows <= 16 per row-tile)
//    x_f16:   [rows, in_dim]
//    w_f16:   [out_dim, in_dim]
//    out_f16: [rows, out_dim]
// Stages multi-row activations in bank-conflict-free shared memory
// (__shared__ half s_x[16][TILE_K + 8]) so each weight read is amortized
// across all rows in the tile.
// ---------------------------------------------------------------------------

static constexpr int kExpdecMaxRows = 16;
static constexpr int kExpdecTileK = 128;
static constexpr int kExpdecPadK = 8;
static constexpr int kExpdecThreads = 128;

__global__ void moe_expdec_smem_f16_kernel(
    half* __restrict__ out_f16,
    const half* __restrict__ x_f16,
    const half* __restrict__ w_f16,
    int rows,
    int in_dim,
    int out_dim)
{
    __shared__ half s_x[kExpdecMaxRows][kExpdecTileK + kExpdecPadK];

    const int row_base = (int)blockIdx.y * kExpdecMaxRows;
    const int tile_rows = (row_base + kExpdecMaxRows <= rows) ? kExpdecMaxRows : (rows - row_base);
    const int out_col = (int)blockIdx.x * kExpdecThreads + (int)threadIdx.x;

    float acc[kExpdecMaxRows];
    #pragma unroll
    for (int r = 0; r < kExpdecMaxRows; ++r) {
        acc[r] = 0.0f;
    }

    for (int k0 = 0; k0 < in_dim; k0 += kExpdecTileK) {
        const int k_lim = (k0 + kExpdecTileK <= in_dim) ? kExpdecTileK : (in_dim - k0);

        // Cooperatively stage [tile_rows, k_lim] activations into padded SMEM.
        for (int r = 0; r < tile_rows; ++r) {
            const half* x_row = x_f16 + (size_t)(row_base + r) * (size_t)in_dim + (size_t)k0;
            if ((int)threadIdx.x < k_lim) {
                s_x[r][threadIdx.x] = x_row[threadIdx.x];
            } else if ((int)threadIdx.x < kExpdecTileK) {
                s_x[r][threadIdx.x] = __float2half(0.0f);
            }
        }
        __syncthreads();

        if (out_col < out_dim) {
            const half* w_row = w_f16 + (size_t)out_col * (size_t)in_dim + (size_t)k0;
            for (int k = 0; k < k_lim; ++k) {
                const float wv = __half2float(w_row[k]);
                #pragma unroll
                for (int r = 0; r < kExpdecMaxRows; ++r) {
                    if (r < tile_rows) {
                        acc[r] = fmaf(__half2float(s_x[r][k]), wv, acc[r]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (out_col < out_dim) {
        for (int r = 0; r < tile_rows; ++r) {
            out_f16[(size_t)(row_base + r) * (size_t)out_dim + (size_t)out_col] = __float2half_rn(acc[r]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Routed-MoE-Reduce + Gated-Shared-Expert Kernel
//    routed_f16:      [rows, top_k, dim]
//    weights_f32:     [rows, top_k]
//    shared_f16:      [rows, dim] or nullptr
//    shared_gate_f16: [rows, dim] or nullptr
//    out_f16:         [rows, dim]
// ---------------------------------------------------------------------------

__global__ void moe_reduce_gated_shared_f16_kernel(
    half* __restrict__ out_f16,
    const half* __restrict__ routed_f16,
    const float* __restrict__ weights_f32,
    const half* __restrict__ shared_f16,
    const half* __restrict__ shared_gate_f16,
    int rows,
    int top_k,
    int dim,
    int deterministic)
{
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)rows * (size_t)dim;
    if (idx >= total) return;

    const int r = (int)(idx / (size_t)dim);
    const int d = (int)(idx % (size_t)dim);
    const float* w_row = weights_f32 + (size_t)r * (size_t)top_k;
    const size_t base_r = (size_t)r * (size_t)top_k * (size_t)dim;

    float acc = 0.0f;
    if (deterministic) {
        for (int k = 0; k < top_k; ++k) {
            float v = __half2float(routed_f16[base_r + (size_t)k * (size_t)dim + (size_t)d]);
            float prod = __fmul_rn(w_row[k], v);
            acc = __fadd_rn(acc, prod);
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            float v = __half2float(routed_f16[base_r + (size_t)k * (size_t)dim + (size_t)d]);
            acc = fmaf(w_row[k], v, acc);
        }
    }

    if (shared_f16 != nullptr) {
        float sv = __half2float(shared_f16[idx]);
        float g = 1.0f;
        if (shared_gate_f16 != nullptr) {
            float gv = __half2float(shared_gate_f16[idx]);
            g = 1.0f / (1.0f + expf(-gv));
        }
        if (deterministic) {
            acc = __fadd_rn(acc, __fmul_rn(g, sv));
        } else {
            acc = fmaf(g, sv, acc);
        }
    }

    out_f16[idx] = __float2half_rn(acc);
}

// ---------------------------------------------------------------------------
// 3. moe-share Cross-Request Singleton Expert Redirect
//    When batch_size >= 17, redirects singleton experts (count == 1) to a
//    co-active shared expert (count >= 2) of the same token if that shared
//    expert's router weight >= min_ratio * orig_weight.
// ---------------------------------------------------------------------------

__global__ void moe_share_redirect_ids_kernel(
    int* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    int batch_size,
    int top_k,
    int num_experts,
    float min_ratio)
{
    extern __shared__ int s_counts[];

    for (int e = (int)threadIdx.x; e < num_experts; e += (int)blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();

    const int total_slots = batch_size * top_k;
    for (int i = (int)threadIdx.x; i < total_slots; i += (int)blockDim.x) {
        int eid = expert_ids[i];
        if (eid >= 0 && eid < num_experts) {
            atomicAdd(&s_counts[eid], 1);
        }
    }
    __syncthreads();

    for (int b = (int)threadIdx.x; b < batch_size; b += (int)blockDim.x) {
        int* row_ids = expert_ids + b * top_k;
        float* row_w = expert_weights + b * top_k;

        for (int k = 0; k < top_k; ++k) {
            int orig_id = row_ids[k];
            if (orig_id < 0 || orig_id >= num_experts) continue;
            if (s_counts[orig_id] != 1) continue;

            float orig_w = row_w[k];
            float thresh_w = min_ratio * orig_w;
            int best_id = -1;
            float best_w = -1.0f;

            for (int j = 0; j < top_k; ++j) {
                if (j == k) continue;
                int cand_id = row_ids[j];
                if (cand_id < 0 || cand_id >= num_experts) continue;
                if (s_counts[cand_id] < 2) continue;
                float cand_w = row_w[j];
                if (cand_w >= thresh_w) {
                    if (best_id < 0 || cand_w > best_w || (cand_w == best_w && cand_id < best_id)) {
                        best_id = cand_id;
                        best_w = cand_w;
                    }
                }
            }

            if (best_id >= 0) {
                row_ids[k] = best_id;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Row-Scaled FP8 E4M3FN Dense Linear Kernel
//    x_f16:        [rows, in_dim]
//    w_fp8_e4m3:   [out_dim, in_dim] (uint8_t OCP FP8 E4M3FN)
//    row_scales:   [out_dim] (float32, or nullptr -> 1.0f)
//    out_f16:      [rows, out_dim]
// ---------------------------------------------------------------------------

__device__ __forceinline__ float decode_fp8_e4m3fn(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7) << 31;
    uint32_t exp = (uint32_t)((b >> 3) & 0x0Fu);
    uint32_t mant = (uint32_t)(b & 0x07u);
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        float v = (float)mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    uint32_t f_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f_bits);
}

static constexpr int kFp8TileK = 128;
static constexpr int kFp8Threads = 128;

__global__ void gemm_fp8_rowscaled_f16_kernel(
    half* __restrict__ out_f16,
    const half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8_e4m3,
    const float* __restrict__ row_scales,
    int rows,
    int in_dim,
    int out_dim)
{
    __shared__ float s_x[kFp8TileK];

    const int row = (int)blockIdx.y;
    const int out_col = (int)blockIdx.x * kFp8Threads + (int)threadIdx.x;
    if (row >= rows) return;

    float acc = 0.0f;
    const half* x_row = x_f16 + (size_t)row * (size_t)in_dim;
    const uint8_t* w_row = (out_col < out_dim)
                               ? (w_fp8_e4m3 + (size_t)out_col * (size_t)in_dim)
                               : nullptr;

    for (int k0 = 0; k0 < in_dim; k0 += kFp8TileK) {
        const int k_lim = (k0 + kFp8TileK <= in_dim) ? kFp8TileK : (in_dim - k0);
        if ((int)threadIdx.x < k_lim) {
            s_x[threadIdx.x] = __half2float(x_row[k0 + (int)threadIdx.x]);
        }
        __syncthreads();

        if (w_row != nullptr) {
            const uint8_t* wp = w_row + k0;
            int k = 0;
            for (; k + 3 < k_lim; k += 4) {
                acc = fmaf(s_x[k + 0], decode_fp8_e4m3fn(wp[k + 0]), acc);
                acc = fmaf(s_x[k + 1], decode_fp8_e4m3fn(wp[k + 1]), acc);
                acc = fmaf(s_x[k + 2], decode_fp8_e4m3fn(wp[k + 2]), acc);
                acc = fmaf(s_x[k + 3], decode_fp8_e4m3fn(wp[k + 3]), acc);
            }
            for (; k < k_lim; ++k) {
                acc = fmaf(s_x[k], decode_fp8_e4m3fn(wp[k]), acc);
            }
        }
        __syncthreads();
    }

    if (out_col < out_dim) {
        float sc = row_scales ? row_scales[out_col] : 1.0f;
        out_f16[(size_t)row * (size_t)out_dim + (size_t)out_col] = __float2half_rn(acc * sc);
    }
}

}  // namespace

extern "C" {

int es_moe_expdec_smem_f16(
    void* out_f16,
    const void* x_f16,
    const void* w_f16,
    int rows,
    int in_dim,
    int out_dim,
    void* stream)
{
    if (!out_f16 || !x_f16 || !w_f16 || rows <= 0 || in_dim <= 0 || out_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    dim3 grid((unsigned int)((out_dim + kExpdecThreads - 1) / kExpdecThreads),
              (unsigned int)((rows + kExpdecMaxRows - 1) / kExpdecMaxRows),
              1u);
    moe_expdec_smem_f16_kernel<<<grid, kExpdecThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<half*>(out_f16),
        reinterpret_cast<const half*>(x_f16),
        reinterpret_cast<const half*>(w_f16),
        rows,
        in_dim,
        out_dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int es_moe_reduce_gated_shared_f16(
    void* out_f16,
    const void* routed_f16,
    const float* weights_f32,
    const void* shared_f16,
    const void* shared_gate_f16,
    int rows,
    int top_k,
    int dim,
    int deterministic,
    void* stream)
{
    if (!out_f16 || !routed_f16 || !weights_f32 || rows <= 0 || top_k <= 0 || dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    const size_t total = (size_t)rows * (size_t)dim;
    const unsigned int threads = 256u;
    const unsigned int blocks = (unsigned int)((total + threads - 1u) / threads);
    moe_reduce_gated_shared_f16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<half*>(out_f16),
        reinterpret_cast<const half*>(routed_f16),
        weights_f32,
        reinterpret_cast<const half*>(shared_f16),
        reinterpret_cast<const half*>(shared_gate_f16),
        rows,
        top_k,
        dim,
        deterministic ? 1 : 0);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int es_moe_share_redirect_ids(
    int* expert_ids,
    float* expert_weights,
    int batch_size,
    int top_k,
    int num_experts,
    float min_ratio,
    void* stream)
{
    if (!expert_ids || !expert_weights || batch_size <= 0 || top_k <= 0 || num_experts <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size < 17) {
        return ES_OK;
    }
    if (min_ratio <= 0.0f) {
        min_ratio = 0.9f;
    }
    if (num_experts > 10240) {
        return ES_ERR_INVALID_ARG;
    }

    const size_t smem_bytes = (size_t)num_experts * sizeof(int);
    moe_share_redirect_ids_kernel<<<1u, 256u, smem_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(
        expert_ids,
        expert_weights,
        batch_size,
        top_k,
        num_experts,
        min_ratio);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int es_gemm_fp8_rowscaled_f16(
    void* out_f16,
    const void* x_f16,
    const void* w_fp8_e4m3,
    const float* row_scales,
    int rows,
    int in_dim,
    int out_dim,
    void* stream)
{
    if (!out_f16 || !x_f16 || !w_fp8_e4m3 || rows <= 0 || in_dim <= 0 || out_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    dim3 grid((unsigned int)((out_dim + kFp8Threads - 1) / kFp8Threads),
              (unsigned int)rows,
              1u);
    gemm_fp8_rowscaled_f16_kernel<<<grid, kFp8Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<half*>(out_f16),
        reinterpret_cast<const half*>(x_f16),
        reinterpret_cast<const uint8_t*>(w_fp8_e4m3),
        row_scales,
        rows,
        in_dim,
        out_dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
