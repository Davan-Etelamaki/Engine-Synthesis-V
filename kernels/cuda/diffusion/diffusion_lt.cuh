// Shared cublasLt GEMM dispatch and stream-keyed scratch pool for diffusion kernels.
// Uses an open-addressed hash-table algo cache and cached per-device handles/caps.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace es_diff_internal {

enum DiffScratchPool : int {
    kDiffScratchSageMeans = 0,
    kDiffScratchGroupNormPartials = 1,
    kDiffScratchFp8OutF32 = 2,
    kDiffScratchPoolCount = 3,
};

// Allocates or reuses a stream-keyed device scratch buffer (graph-capture safe:
// pins existing buffers during capture, retires old buffers on grow, returns
// nullptr if capture requires a new allocation).
void* diff_stream_scratch_get(int pool_id, size_t need_bytes, cudaStream_t s);

// Releases all cublasLt workspaces and scratch pools bound to stream s.
void release_diff_lt_stream(cudaStream_t s);

// Row-major BF16 GEMM with FP32 compute:
//   out[n_rows, m_out] = alpha * (x[n_rows, k_dim] @ w[m_out, k_dim]^T) + beta * out + bias[m_out]
// Note: when bias != nullptr, beta must be 0.0f (cublasLt EPILOGUE_BIAS contract).
bool diff_lt_linear_bf16(
    const void* x,
    const void* w,
    const void* bias,
    void* out,
    int32_t m_out,
    int32_t n_rows,
    int32_t k_dim,
    float alpha,
    float beta,
    cudaStream_t s);

// Row-major BF16 GEMM with FP32 output (used for SVDQuant X @ L1 low-rank branch):
//   out_f32[n_rows, m_out] = x[n_rows, k_dim] @ w[m_out, k_dim]^T (col-major w transposed)
// When trans_w == false, w has row-major shape [k_dim, m_out] (X @ L1 layout).
bool diff_lt_gemm_bf16_to_f32(
    const void* x,
    const void* w,
    float* out_f32,
    int32_t n_rows,
    int32_t m_out,
    int32_t k_dim,
    bool trans_w,
    cudaStream_t s);

// Row-major BF16 conv2d GEMM with fused bias:
//   out[m_c, n_p] = weight[m_c, k] @ x_col[k, n_p] + bias[m_c]
bool diff_lt_conv_row_bf16(
    const void* weight,
    const void* x_col,
    const void* bias,
    void* out,
    int32_t m_c,
    int32_t n_p,
    int32_t k,
    int32_t ldc,
    cudaStream_t s);

// Row-major FP8 E4M3 GEMM -> FP32 output (unscaled raw dot product; requires sm_89+):
//   out_f32[m, n] = x_fp8[m, k] @ w_fp8[n, k]^T
bool diff_lt_gemm_fp8_to_f32(
    const uint8_t* x_fp8,
    const uint8_t* w_fp8,
    float* out_f32,
    int32_t m,
    int32_t n,
    int32_t k,
    cudaStream_t s);

}  // namespace es_diff_internal
