#include "gemv/gemv_common.cuh"
#include <stdio.h>

namespace {

template <int SPLIT_K>
__global__ __launch_bounds__(128)
void gemv_dense_f16_splitk_kernel(
    const half* __restrict__ x, const half* __restrict__ w, float* __restrict__ partials,
    int k_dim, int n_dim)
{
    const int col = (int)blockIdx.x * 4 + (int)threadIdx.y;
    const int sk = (int)blockIdx.y;
    if (col >= n_dim) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int k_blocks8 = k_dim >> 3;
    const int b_per_sk = (k_blocks8 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * b_per_sk) << 3;
    int k_end = ((sk + 1) * b_per_sk) << 3;
    if (sk == SPLIT_K - 1 || k_end > k_dim) k_end = k_dim;

    const half* wr = w + (size_t)col * k_dim;
    float acc = 0.f;
    if ((k_dim & 7) == 0 && (((uintptr_t)x | (uintptr_t)wr) & 15) == 0) {
        for (int k = k_start + (int)threadIdx.x * 8; k < k_end; k += 32 * 8) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x + k);
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const half2* xp = reinterpret_cast<const half2*>(&xv);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __half22float2(xp[i]);
                const float2 wf = __half22float2(wp[i]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int k = k_start + (int)threadIdx.x; k < k_end; k += 32) {
            acc = fmaf(__half2float(x[k]), __half2float(wr[k]), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) partials[(size_t)sk * n_dim + col] = acc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int SPLIT_K>
__global__ __launch_bounds__(256)
void gemv_dense_f16_splitk_finalize_kernel(
    const float* __restrict__ partials, half* __restrict__ y, int n_dim)
{
    const int col = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if (col >= n_dim) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    float sum = 0.f;
    #pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        sum += partials[(size_t)sk * n_dim + col];
    }
    y[col] = __float2half(sum);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ __launch_bounds__(128)
void gemv_dense_f16_dual_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w_a, half* __restrict__ y_a, int32_t n_a,
    const half* __restrict__ w_b, half* __restrict__ y_b, int32_t n_b,
    int32_t k_dim)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    const int col_g = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    const bool is_b = (col_g >= n_a);
    const int col = is_b ? (col_g - n_a) : col_g;
    const int n_cur = is_b ? n_b : n_a;
    if (col >= n_cur) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const half* xr = x + (size_t)row * k_dim;
    const half* wr = (is_b ? w_b : w_a) + (size_t)col * k_dim;
    float acc = 0.0f;
    if ((k_dim & 7) == 0 && (((uintptr_t)xr | (uintptr_t)wr) & 15) == 0) {
        for (int k = (int)threadIdx.x * 8; k < k_dim; k += 128 * 8) {
            const uint4 xv = *reinterpret_cast<const uint4*>(xr + k);
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const half2* xp = reinterpret_cast<const half2*>(&xv);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __half22float2(xp[i]);
                const float2 wf = __half22float2(wp[i]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int k = (int)threadIdx.x; k < k_dim; k += 128) {
            acc = fmaf(__half2float(xr[k]), __half2float(wr[k]), acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    __shared__ float sh_w[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sh_w[warp] = acc;
    __syncthreads();

    if (threadIdx.x == 0) {
        float sum = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
        half* y = is_b ? y_b : y_a;
        y[(size_t)row * n_cur + col] = __float2half_rn(sum);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void gemv_dense_f16_kernel(
    const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ y,
    int k_dim, int n_dim)
{
    const int col = blockIdx.x * 8 + threadIdx.y;
    const int row = blockIdx.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    if (col < n_dim) {
        const half* xr = x + (size_t)row * k_dim;
        const half* wr = w + (size_t)col * k_dim;
        float acc = 0.f;
        if ((k_dim & 7) == 0 && (((uintptr_t)xr | (uintptr_t)wr) & 15) == 0) {
            const int k_vec = k_dim & ~7;
            // 16 B-aligned lanes: k must stay ≡ 0 (mod 8 elems). Row strides are
            // 16 B multiples, so lane starts at threadIdx.x*8 with warp stride
            // 32*8; full coverage preserved, every uint4 load aligned. (boot #2
            // postmortem: k = threadIdx.x made 28/32 lanes misaligned -> 716.)
            for (int k = threadIdx.x * 8; k < k_vec; k += 32 * 8) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xr + k);
                const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
                const half2* xp = reinterpret_cast<const half2*>(&xv);
                const half2* wp = reinterpret_cast<const half2*>(&wv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __half22float2(xp[i]);
                    const float2 wf = __half22float2(wp[i]);
                    acc = fmaf(xf.x, wf.x, acc);
                    acc = fmaf(xf.y, wf.y, acc);
                }
            }
        } else {
            for (int k = threadIdx.x; k < k_dim; k += 32) {
                acc = fmaf(__half2float(xr[k]), __half2float(wr[k]), acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0) y[(size_t)row * n_dim + col] = __float2half(acc);
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void gemv_dense_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    const int col = blockIdx.x;
    const int row = blockIdx.y;
    if (col >= n_dim || row >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)row * k_dim;
    const __nv_bfloat16* wr = w + (size_t)col * k_dim;
    float acc = 0.0f;
    if ((((uintptr_t)xr | (uintptr_t)wr) & 15) == 0 && (k_dim & 7) == 0) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const int k8 = k_dim >> 3;
        for (int i = threadIdx.x; i < k8; i += 32) {
            uint4 xv = x4[i];
            uint4 wv = __ldcs(w4 + i);
            float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            acc = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, acc));
            acc = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc));
            acc = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, acc));
            acc = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc));
        }
    } else {
        for (int k = threadIdx.x; k < k_dim; k += 32) {
            acc = fmaf(__bfloat162float(xr[k]), __bfloat162float(wr[k]), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) y[(size_t)row * n_dim + col] = __float2bfloat16(acc);
}

}  // namespace

extern "C" {

es_status_t es_gemv_dense(
    const void* x, const void* w, void* y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t dtype,
    es_stream_t stream)
{
    if (!x || !w || !y || k_dim <= 0 || n_dim <= 0) return ES_ERR_INVALID_ARG;
    if (dtype != 0 && dtype != 1) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (dtype == 1) {
        if (rows >= 16) {
            cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(cu_stream);
            if (cublas_h) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                cublasStatus_t cst = cublasGemmEx(
                    cublas_h,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    n_dim, rows, k_dim,
                    &alpha,
                    w, CUDA_R_16BF, k_dim,
                    x, CUDA_R_16BF, k_dim,
                    &beta,
                    y, CUDA_R_16BF, n_dim,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (cst == CUBLAS_STATUS_SUCCESS) return ES_OK;
            }
        }
        gemv_dense_bf16_kernel<<<dim3((unsigned)n_dim, (unsigned)rows, 1), 32, 0, cu_stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y,
            rows, k_dim, n_dim);
        cudaError_t err = cudaGetLastError();
        return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }
    if (rows >= 16) {
        cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(cu_stream);
        if (cublas_h) {
            // Row-major Y[rows, N] = X[rows, K] @ W[N, K]^T
            // <=> Col-major Y^T[N, rows] = (W^T[K, N])^T @ X^T[K, rows] (TN).
            const float alpha = 1.0f;
            const float beta = 0.0f;
            cublasStatus_t cst = cublasGemmEx(
                cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                n_dim, rows, k_dim,
                &alpha,
                w, CUDA_R_16F, k_dim,
                x, CUDA_R_16F, k_dim,
                &beta,
                y, CUDA_R_16F, n_dim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (cst == CUBLAS_STATUS_SUCCESS) {
                return ES_OK;
            }
        }
    }

    if (rows == 1 && n_dim <= (int32_t)es_internal::DENSE_SPLITK_MAX_N && k_dim >= 1024) {
        float* d_sk_buf = es_internal::get_dense_splitk_f32();
        if (d_sk_buf) {
            dim3 sk_block(32, 4, 1);
            dim3 sk_grid((unsigned)((n_dim + 3) / 4), (unsigned)es_internal::DENSE_SPLITK_K, 1);
            cudaError_t err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_splitk_kernel<es_internal::DENSE_SPLITK_K>,
                sk_grid, sk_block, 0, cu_stream,
                (const half*)x, (const half*)w, d_sk_buf, k_dim, n_dim);
            if (err != cudaSuccess) {
                fprintf(stderr, "[es_gemv_dense] splitk launch failed: %s\n", cudaGetErrorString(err));
                return ES_ERR_CUDA;
            }
            err = es_internal::launch_kernel_pdl(
                gemv_dense_f16_splitk_finalize_kernel<es_internal::DENSE_SPLITK_K>,
                dim3(1, 1, 1), dim3(256, 1, 1), 0, cu_stream,
                d_sk_buf, (half*)y, n_dim);
            if (err != cudaSuccess) {
                fprintf(stderr, "[es_gemv_dense] splitk finalize failed: %s\n", cudaGetErrorString(err));
                return ES_ERR_CUDA;
            }
            return ES_OK;
        }
    }

    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((n_dim + 7) / 8), (unsigned)rows, 1);
    const cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_f16_kernel, grid, block, 0, cu_stream,
        (const half*)x, (const half*)w, (half*)y, k_dim, n_dim);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gemv_dense] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_gemv_dense_dual(
    const void* x_f16,
    const void* w_a_f16, void* y_a_f16, int32_t n_a,
    const void* w_b_f16, void* y_b_f16, int32_t n_b,
    int32_t rows, int32_t k, es_stream_t stream)
{
    if (!x_f16 || !w_a_f16 || !y_a_f16 || !w_b_f16 || !y_b_f16 ||
        k <= 0 || n_a <= 0 || n_b <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    if (rows >= 16) {
        es_status_t st = es_gemv_dense(x_f16, w_a_f16, y_a_f16, rows, k, n_a, 0, stream);
        if (st != ES_OK) return st;
        return es_gemv_dense(x_f16, w_b_f16, y_b_f16, rows, k, n_b, 0, stream);
    }

    dim3 grid((unsigned)(n_a + n_b), (unsigned)rows, 1);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gemv_dense_f16_dual_kernel,
        grid, dim3(128, 1, 1), 0, (cudaStream_t)stream,
        (const half*)x_f16,
        (const half*)w_a_f16, (half*)y_a_f16, n_a,
        (const half*)w_b_f16, (half*)y_b_f16, n_b,
        k);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
