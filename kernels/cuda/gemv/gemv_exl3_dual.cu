#include "gemv/gemv_common.cuh"
#include "gemv/gemv_wide_common.cuh"
#include "common/es_l2_hint.cuh"

namespace {

static int get_dual_sm_count() {
    static int cached = 0;
    if (cached == 0) {
        int dev = 0;
        int sm = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sm > 0) {
            cached = sm;
        } else {
            cached = 128;
        }
    }
    return cached;
}

template <int bits, int cb>
__global__ __launch_bounds__(256, (bits == 3 && cb == 2) ? 2 : 3)
void exl3_gemv_fast_wide_dual_same_lo_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b,
    int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    __shared__ uint32_t sh_tile[1][1];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int total_h128 = k_dim >> 7;
        const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

    if (!is_b) {
        exl3_wide_nt8_compute<bits, cb>(
            X, trellis_a, suh_a, k_dim, n_a, blk * 8,
            sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
    } else {
        exl3_wide_nt8_compute<bits, cb>(
            X, trellis_b, suh_b, k_dim, n_b, blk * 8,
            sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
    }

    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const bool is_b_ep = ((int)blockIdx.x >= (n_a >> 7));
        const int blk_ep = is_b_ep ? ((int)blockIdx.x - (n_a >> 7)) : (int)blockIdx.x;
        const int n0 = blk_ep * 128;
        const half* svh = is_b_ep ? svh_b : svh_a;
        if (splitk_partials != nullptr) {
            const int sk = (int)blockIdx.y;
            const size_t total_n = (size_t)n_a + (size_t)n_b;
            const size_t col_base = (size_t)blockIdx.x * 128;
            const int c = lane * 4;
            float v0 = sh_out[c + 0];
            float v1 = sh_out[c + 1];
            float v2 = sh_out[c + 2];
            float v3 = sh_out[c + 3];
            reinterpret_cast<float4*>(splitk_partials + (size_t)sk * total_n + col_base)[lane] =
                make_float4(v0, v1, v2, v3);
            if (splitk_done != nullptr) {
                __threadfence();
                __syncwarp();
                int arrived = 0;
                if (lane == 0) {
                    arrived = atomicAdd(&splitk_done[blockIdx.x], 1);
                }
                const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == (int)gridDim.y - 1);
                if (is_last) {
                    const int num_sk = (int)gridDim.y;
                    const float4 my_v = make_float4(v0, v1, v2, v3);
                    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
                    for (int s = 0; s < num_sk; ++s) {
                        float4 part = (s == sk) ? my_v : __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + (size_t)s * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    es_store_128_half_warp((is_b_ep ? Y_b : Y_a) + n0, outv, lane);
                    __syncwarp();
                    if (lane == 0) {
                        atomicExch(&splitk_done[blockIdx.x], 0);
                    }
                    __threadfence();
                }
            }
        } else {
            es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
            es_store_128_half_warp((is_b_ep ? Y_b : Y_a) + n0, outv, lane);
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int bits, int cb>
__global__ __launch_bounds__(256, 2)
void exl3_gemv_fast_wide_dual_same_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b,
    int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 64 : 1];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const int row = (splitk_partials != nullptr) ? 0 : (int)blockIdx.y;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int total_h128 = k_dim >> 7;
        const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

    const half* X_row = X + (size_t)row * k_dim;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* suh = is_b ? suh_b : suh_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    half* Y_row = (is_b ? Y_b : Y_a) + (size_t)row * n_dim;

    const int nt_base = blk * 8;
    exl3_wide_nt8_compute<bits, cb>(
        X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);

    if (splitk_partials != nullptr) {
        if ((threadIdx.x >> 5) == 0) {
            const int lane = threadIdx.x & 31;
            const int sk = (int)blockIdx.y;
            const size_t total_n = (size_t)n_a + (size_t)n_b;
            const size_t col_base = (size_t)blockIdx.x * 128;
            const int c = lane * 4;
            float v0 = sh_out[c + 0];
            float v1 = sh_out[c + 1];
            float v2 = sh_out[c + 2];
            float v3 = sh_out[c + 3];
            reinterpret_cast<float4*>(splitk_partials + (size_t)sk * total_n + col_base)[lane] =
                make_float4(v0, v1, v2, v3);
            if (splitk_done != nullptr) {
                __threadfence();
                __syncwarp();
                int arrived = 0;
                if (lane == 0) {
                    arrived = atomicAdd(&splitk_done[blockIdx.x], 1);
                }
                const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == (int)gridDim.y - 1);
                if (is_last) {
                    const int num_sk = (int)gridDim.y;
                    const float4 my_v = make_float4(v0, v1, v2, v3);
                    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
                    for (int s = 0; s < num_sk; ++s) {
                        float4 part = (s == sk) ? my_v : __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + (size_t)s * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    const int n0 = nt_base * 16;
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    es_store_128_half_warp(Y_row + n0, outv, lane);
                    __syncwarp();
                    if (lane == 0) {
                        atomicExch(&splitk_done[blockIdx.x], 0);
                    }
                    __threadfence();
                }
            }
        }
    } else if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int n0 = nt_base * 16;
        es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
        es_store_128_half_warp(Y_row + n0, outv, lane);
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int cb>
__global__ __launch_bounds__(256)
void exl3_gemv_fast_wide_dual_dyn_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b, int32_t bpw_b,
    int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    __shared__ uint32_t sh_tile[8][64];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const int row = (splitk_partials != nullptr) ? 0 : (int)blockIdx.y;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int total_h128 = k_dim >> 7;
        const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

    const half* X_row = X + (size_t)row * k_dim;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* suh = is_b ? suh_b : suh_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    const int32_t bpw = is_b ? bpw_b : bpw_a;
    half* Y_row = (is_b ? Y_b : Y_a) + (size_t)row * n_dim;

    const int nt_base = blk * 8;
    switch (bpw) {
        case 3: exl3_wide_nt8_compute<3, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 4: exl3_wide_nt8_compute<4, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 5: exl3_wide_nt8_compute<5, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 6: exl3_wide_nt8_compute<6, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        default: exl3_wide_nt8_compute<8, cb>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
    }

    if (splitk_partials != nullptr) {
        if ((threadIdx.x >> 5) == 0) {
            const int lane = threadIdx.x & 31;
            const int sk = (int)blockIdx.y;
            const size_t total_n = (size_t)n_a + (size_t)n_b;
            const size_t col_base = (size_t)blockIdx.x * 128;
            const int c = lane * 4;
            float v0 = sh_out[c + 0];
            float v1 = sh_out[c + 1];
            float v2 = sh_out[c + 2];
            float v3 = sh_out[c + 3];
            reinterpret_cast<float4*>(splitk_partials + (size_t)sk * total_n + col_base)[lane] =
                make_float4(v0, v1, v2, v3);
            if (splitk_done != nullptr) {
                __threadfence();
                __syncwarp();
                int arrived = 0;
                if (lane == 0) {
                    arrived = atomicAdd(&splitk_done[blockIdx.x], 1);
                }
                const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == (int)gridDim.y - 1);
                if (is_last) {
                    const int num_sk = (int)gridDim.y;
                    const float4 my_v = make_float4(v0, v1, v2, v3);
                    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
                    for (int s = 0; s < num_sk; ++s) {
                        float4 part = (s == sk) ? my_v : __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + (size_t)s * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    const int n0 = nt_base * 16;
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    es_store_128_half_warp(Y_row + n0, outv, lane);
                    __syncwarp();
                    if (lane == 0) {
                        atomicExch(&splitk_done[blockIdx.x], 0);
                    }
                    __threadfence();
                }
            }
        }
    } else if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int n0 = nt_base * 16;
        es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
        es_store_128_half_warp(Y_row + n0, outv, lane);
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int bits, int cb>
__global__ __launch_bounds__(128, 3)
void exl3_gemv_mma_dual_same_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* suh = is_b ? suh_b : suh_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    half* Y_out = is_b ? Y_b : Y_a;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int k_unit = (suh != nullptr) ? 128 : 64;
        const int num_units = k_dim / k_unit;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = sk * u_per_sk * k_unit;
        k_end = (sk + 1) * u_per_sk * k_unit;
        if (k_end > k_dim) k_end = k_dim;
    }

    const int nt_base = blk * 8;
    const int n0 = nt_base * 16;
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const size_t col_base = (size_t)blockIdx.x * 128;

    for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
        const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
        float acc[8][2][4];
        exl3_mma_nt8_compute<bits, cb>(
            X + (size_t)m0 * k_dim, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
        const int done_idx = pass * (int)gridDim.x + (int)blockIdx.x;
        exl3_mma_nt8_epilogue(
            acc, sh, sh_last, m0, cur_rows, rows, n0, svh,
            splitk_partials, splitk_done, done_idx, total_n, col_base,
            [&](int row, es_half4 outv, int lane) {
                es_store_128_half_warp(Y_out + (size_t)row * n_dim + n0, outv, lane);
            });
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb>
__global__ __launch_bounds__(128, 2)
void exl3_gemv_mma_dual_dyn_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b, int32_t bpw_b,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* suh = is_b ? suh_b : suh_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    const int32_t bpw = is_b ? bpw_b : bpw_a;
    half* Y_out = is_b ? Y_b : Y_a;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int k_unit = (suh != nullptr) ? 128 : 64;
        const int num_units = k_dim / k_unit;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = sk * u_per_sk * k_unit;
        k_end = (sk + 1) * u_per_sk * k_unit;
        if (k_end > k_dim) k_end = k_dim;
    }

    const int nt_base = blk * 8;
    const int n0 = nt_base * 16;
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const size_t col_base = (size_t)blockIdx.x * 128;

    for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
        const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
        float acc[8][2][4];
        const half* X_pass = X + (size_t)m0 * k_dim;
        switch (bpw) {
            case 3: exl3_mma_nt8_compute<3, cb>(X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            case 4: exl3_mma_nt8_compute<4, cb>(X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            case 5: exl3_mma_nt8_compute<5, cb>(X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            case 6: exl3_mma_nt8_compute<6, cb>(X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            default: exl3_mma_nt8_compute<8, cb>(X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
        }
        const int done_idx = pass * (int)gridDim.x + (int)blockIdx.x;
        exl3_mma_nt8_epilogue(
            acc, sh, sh_last, m0, cur_rows, rows, n0, svh,
            splitk_partials, splitk_done, done_idx, total_n, col_base,
            [&](int row, es_half4 outv, int lane) {
                es_store_128_half_warp(Y_out + (size_t)row * n_dim + n0, outv, lane);
            });
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int cb>
__device__ __forceinline__ void dual_l1_mr_load_and_dq_tile(
    const uint32_t* __restrict__ tp,
    int lane,
    uint64_t l2_pol,
    half2 f0[2],
    half2 f1[2])
{
    if constexpr (bits == 3) {
        uint32_t w0 = (lane < 24) ? es_ld_evict_first_u32(tp + lane, l2_pol) : 0u;
        es_dq_shfl<3, cb>(w0, lane, f0, f1);
    } else if constexpr (bits == 4) {
        uint32_t w0 = es_ld_evict_first_u32(tp + lane, l2_pol);
        es_dq_shfl<4, cb>(w0, lane, f0, f1);
    } else if constexpr (bits == 5) {
        uint32_t w0 = es_ld_evict_first_u32(tp + lane, l2_pol);
        uint32_t w1 = (lane < 8) ? es_ld_evict_first_u32(tp + 32 + lane, l2_pol) : 0u;
        es_dq5_shfl<cb>(w0, w1, lane, f0, f1);
    } else if constexpr (bits == 6) {
        uint32_t w0 = es_ld_evict_first_u32(tp + lane, l2_pol);
        uint32_t w1 = (lane < 16) ? es_ld_evict_first_u32(tp + 32 + lane, l2_pol) : 0u;
        int i0 = (48 * lane + 1526) >> 5;
        if (i0 >= 48) i0 -= 48;
        int i1 = (i0 == 47) ? 0 : i0 + 1;
        int i2 = (i1 == 47) ? 0 : i1 + 1;
        int r = (lane & 1) ? 6 : 22;
        auto shfl_w = [&](int idx) -> uint32_t {
            uint32_t a = __shfl_sync(0xffffffffu, w0, idx & 31);
            uint32_t b = __shfl_sync(0xffffffffu, w1, idx & 31);
            return (idx < 32) ? a : b;
        };
        es_dq6_from_words<cb>(shfl_w(i0), shfl_w(i1), shfl_w(i2), r, f0, f1);
    } else {
        uint32_t u1 = es_ld_evict_first_u32(tp + lane * 2, l2_pol);
        uint32_t u2 = es_ld_evict_first_u32(tp + lane * 2 + 1, l2_pol);
        uint32_t u0 = __shfl_sync(0xffffffffu, u2, (lane + 31) & 31);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = u2 & 0xffffu;
        ES_BFE16_IMM(w6, u2, 8); ES_BFE16_IMM(w5, u2, 16);
        ES_FSHF_IMM(w4, u2, u1, 24); w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        ES_BFE16_IMM(w2, u1, 8); ES_BFE16_IMM(w1, u1, 16);
        ES_FSHF_IMM(w0, u1, u0, 24); w0 &= 0xffffu;
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    }
}

template <int bits, int cb, int MAX_ROWS>
__device__ __forceinline__ void dual_l1_mr_compute_core(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_base,
    int32_t k_start,
    int32_t k_end,
    float acc0[MAX_ROWS][2],
    float acc1[MAX_ROWS][2])
{
    constexpr int TILE_U32 = 8 * bits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kl = lane & 3;
    const int ntiles = n_dim >> 4;
    const uint64_t l2_pol = es_evict_first_policy();
    const int kt_start = k_start >> 4;
    const int kt_end = k_end >> 4;
    const int my_nt = nt_base + warp * 2;

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        acc0[r][0] = 0.0f; acc0[r][1] = 0.0f;
        acc1[r][0] = 0.0f; acc1[r][1] = 0.0f;
    }

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const uint32_t* tp_base = B32 + ((size_t)kt * ntiles + my_nt) * TILE_U32;
        const size_t x_koff = (size_t)kt * 16;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            half2 f0[2], f1[2];
            dual_l1_mr_load_and_dq_tile<bits, cb>(tp_base + (size_t)t * TILE_U32, lane, l2_pol, f0, f1);
            const float2 f0_0 = __half22float2(f0[0]);
            const float2 f0_1 = __half22float2(f0[1]);
            const float2 f1_0 = __half22float2(f1[0]);
            const float2 f1_1 = __half22float2(f1[1]);
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    const half2* xp = reinterpret_cast<const half2*>(X + (size_t)r * k_dim + x_koff);
                    const float2 a0 = __half22float2(__ldg(xp + kl));
                    const float2 a1 = __half22float2(__ldg(xp + kl + 4));
                    acc0[r][t] = fmaf(a0.x, f0_0.x, fmaf(a0.y, f0_0.y, fmaf(a1.x, f0_1.x, fmaf(a1.y, f0_1.y, acc0[r][t]))));
                    acc1[r][t] = fmaf(a0.x, f1_0.x, fmaf(a0.y, f1_0.y, fmaf(a1.x, f1_1.x, fmaf(a1.y, f1_1.y, acc1[r][t]))));
                }
            }
        }
    }
}

template <int MAX_ROWS>
__device__ __forceinline__ void dual_l1_mr_epilogue(
    const float acc0[MAX_ROWS][2],
    const float acc1[MAX_ROWS][2],
    float sh_out[128],
    const half* __restrict__ svh,
    half* __restrict__ Y_out,
    int32_t rows,
    int32_t n_dim,
    int32_t n0,
    size_t total_n,
    size_t col_base,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kl = lane & 3;
    const int col_in_tile = lane >> 2;
    const bool use_splitk = (splitk_partials != nullptr);
    const int sk = use_splitk ? (int)blockIdx.y : 0;
    const int num_sk = use_splitk ? (int)gridDim.y : 1;

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r >= rows) break;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float s0 = acc0[r][t];
            float s1 = acc1[r][t];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if (kl == 0) {
                const int col = (warp * 2 + t) * 16 + col_in_tile;
                sh_out[col] = s0;
                sh_out[col + 8] = s1;
            }
        }
        __syncthreads();
        if (warp == 0) {
            if (use_splitk) {
                const int c = lane * 4;
                reinterpret_cast<float4*>(
                    splitk_partials + ((size_t)sk * (size_t)rows + (size_t)r) * total_n + col_base)[lane] =
                    make_float4(sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3]);
            } else {
                es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
                es_store_128_half_warp(Y_out + (size_t)r * n_dim + n0, outv, lane);
            }
        }
        if (r + 1 < rows) __syncthreads();
    }

    if (use_splitk && warp == 0 && splitk_done != nullptr) {
        __threadfence();
        __syncwarp();
        int arrived = 0;
        if (lane == 0) {
            arrived = atomicAdd(&splitk_done[blockIdx.x], 1);
        }
        const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == num_sk - 1);
        if (is_last) {
            #pragma unroll 1
            for (int r = 0; r < rows; ++r) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (int s = 0; s < num_sk; ++s) {
                    float4 part = __ldcg(
                        reinterpret_cast<const float4*>(
                            splitk_partials + ((size_t)s * (size_t)rows + (size_t)r) * total_n + col_base) + lane);
                    v0 += part.x;
                    v1 += part.y;
                    v2 += part.z;
                    v3 += part.w;
                }
                es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                es_store_128_half_warp(Y_out + (size_t)r * n_dim + n0, outv, lane);
            }
            __syncwarp();
            if (lane == 0) {
                atomicExch(&splitk_done[blockIdx.x], 0);
            }
            __threadfence();
        }
    }
}

template <int bits, int cb, int MAX_ROWS>
__global__ __launch_bounds__(128, (MAX_ROWS <= 4) ? 6 : 4)
void exl3_gemv_l1_mr_dual_same_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    __shared__ float sh_out[128];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    half* Y_out = is_b ? Y_b : Y_a;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int num_units = k_dim >> 6;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = (sk * u_per_sk) << 6;
        k_end = ((sk + 1) * u_per_sk) << 6;
        if (k_end > k_dim) k_end = k_dim;
    }

    const int nt_base = blk * 8;
    const int n0 = nt_base * 16;
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const size_t col_base = (size_t)blockIdx.x * 128;

    float acc0[MAX_ROWS][2];
    float acc1[MAX_ROWS][2];
    dual_l1_mr_compute_core<bits, cb, MAX_ROWS>(
        X, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1);

    dual_l1_mr_epilogue<MAX_ROWS>(
        acc0, acc1, sh_out, svh, Y_out, rows, n_dim, n0, total_n, col_base,
        splitk_partials, splitk_done);
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb, int MAX_ROWS>
__global__ __launch_bounds__(128, (MAX_ROWS <= 4) ? 4 : 3)
void exl3_gemv_l1_mr_dual_dyn_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b, int32_t bpw_b,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    __shared__ float sh_out[128];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    const int32_t bpw = is_b ? bpw_b : bpw_a;
    half* Y_out = is_b ? Y_b : Y_a;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int num_units = k_dim >> 6;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = (sk * u_per_sk) << 6;
        k_end = ((sk + 1) * u_per_sk) << 6;
        if (k_end > k_dim) k_end = k_dim;
    }

    const int nt_base = blk * 8;
    const int n0 = nt_base * 16;
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const size_t col_base = (size_t)blockIdx.x * 128;

    float acc0[MAX_ROWS][2];
    float acc1[MAX_ROWS][2];
    switch (bpw) {
        case 3: dual_l1_mr_compute_core<3, cb, MAX_ROWS>(X, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1); break;
        case 4: dual_l1_mr_compute_core<4, cb, MAX_ROWS>(X, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1); break;
        case 5: dual_l1_mr_compute_core<5, cb, MAX_ROWS>(X, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1); break;
        case 6: dual_l1_mr_compute_core<6, cb, MAX_ROWS>(X, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1); break;
        default: dual_l1_mr_compute_core<8, cb, MAX_ROWS>(X, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1); break;
    }

    dual_l1_mr_epilogue<MAX_ROWS>(
        acc0, acc1, sh_out, svh, Y_out, rows, n_dim, n0, total_n, col_base,
        splitk_partials, splitk_done);
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb>
static cudaError_t launch_exl3_wide_dual_cb(
    cudaStream_t stream,
    const half* X,
    const uint32_t* trellis_a, const half* suh_a, const half* svh_a, half* Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* trellis_b, const half* suh_b, const half* svh_b, half* Y_b, int32_t n_b, int32_t bpw_b,
    int32_t rows, int32_t k_dim)
{
    const unsigned blocks_x = (unsigned)((n_a >> 7) + (n_b >> 7));
    const half* fast_x = X;
    const half* fast_suh_a = suh_a;
    const half* fast_suh_b = suh_b;
    if (suh_a != nullptr && suh_a == suh_b &&
        (rows > 1 || blocks_x > 256) &&
        (size_t)rows * (size_t)k_dim <= es_internal::HAD_X_SCRATCH_CAP) {
        half* d_had_x = es_internal::get_had_x_scratch();
        if (d_had_x) {
            constexpr float r_scale = 0.088388347648f;
            cudaError_t herr = es_internal::es_exl3_launch_had128(
                true, false, false, true,
                X, d_had_x, suh_a, r_scale, rows, k_dim, stream);
            if (herr != cudaSuccess) return herr;
            fast_x = d_had_x;
            fast_suh_a = nullptr;
            fast_suh_b = nullptr;
        }
    }
    if (rows == 1) {
        const size_t total_n = (size_t)n_a + (size_t)n_b;
        const int sm = get_dual_sm_count();
        const int occ = (bpw_a == bpw_b && bpw_a <= 4 && !(bpw_a == 3 && cb == 2)) ? 3 : 2;
        const int wave_ctas = sm * occ;
        const int total_h128 = k_dim >> 7;
        int dual_split_k = 1;
        if (blocks_x > 0 && blocks_x <= (unsigned)es_internal::EXL3_SPLITK_DONE_CAP &&
            k_dim >= 1024 && (k_dim & 127) == 0 && (int)blocks_x < wave_ctas) {
            int max_sk = wave_ctas / (int)blocks_x;
            const int h_cap = total_h128 / 2;
            const int buf_sk = (int)(es_internal::EXL3_SPLITK_BUF_CAP / total_n);
            if (max_sk > h_cap) max_sk = h_cap;
            if (max_sk > buf_sk) max_sk = buf_sk;
            if (max_sk > 16) max_sk = 16;
            if (max_sk > 1) {
                const int h_per_sk = (total_h128 + max_sk - 1) / max_sk;
                dual_split_k = (total_h128 + h_per_sk - 1) / h_per_sk;
            }
        }
        if (dual_split_k > 1 &&
            (size_t)dual_split_k * total_n <= es_internal::EXL3_SPLITK_BUF_CAP) {
            float* d_sk_buf = es_internal::get_exl3_splitk_buf();
            int32_t* d_sk_done = es_internal::get_exl3_splitk_done();
            if (d_sk_buf && d_sk_done) {
                dim3 sk_grid(blocks_x, (unsigned)dual_split_k, 1);
                if (bpw_a == bpw_b) {
                    switch (bpw_a) {
                        case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_lo_kernel<3, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, d_sk_buf, d_sk_done);
                        case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_lo_kernel<4, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, d_sk_buf, d_sk_done);
                        case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_kernel<5, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, d_sk_buf, d_sk_done);
                        case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_kernel<6, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, d_sk_buf, d_sk_done);
                        case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_kernel<8, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, d_sk_buf, d_sk_done);
                        default: return cudaErrorInvalidValue;
                    }
                }
                return es_internal::launch_kernel_pdl(
                    exl3_gemv_fast_wide_dual_dyn_kernel<cb>, sk_grid, dim3(256, 1, 1), 0, stream,
                    fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, bpw_a,
                    trellis_b, fast_suh_b, svh_b, Y_b, n_b, bpw_b, k_dim, d_sk_buf, d_sk_done);
            }
        }
        dim3 grid(blocks_x, 1, 1);
        float* no_sk = nullptr;
        int32_t* no_done = nullptr;
        if (bpw_a == bpw_b) {
            switch (bpw_a) {
                case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_lo_kernel<3, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, no_sk, no_done);
                case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_lo_kernel<4, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, no_sk, no_done);
                case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_kernel<5, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, no_sk, no_done);
                case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_kernel<6, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, no_sk, no_done);
                case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_dual_same_kernel<8, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, no_sk, no_done);
                default: return cudaErrorInvalidValue;
            }
        }
        return es_internal::launch_kernel_pdl(
            exl3_gemv_fast_wide_dual_dyn_kernel<cb>, grid, dim3(256, 1, 1), 0, stream,
            fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, bpw_a,
            trellis_b, fast_suh_b, svh_b, Y_b, n_b, bpw_b, k_dim, no_sk, no_done);
    }
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const int sm = get_dual_sm_count();
    int mma_split_k = es_choose_mma_splitk(
        (int)blocks_x, k_dim, rows, total_n, sm, fast_suh_a != nullptr || fast_suh_b != nullptr);
    float* d_sk_buf = nullptr;
    int32_t* d_sk_done = nullptr;
    if (mma_split_k > 1) {
        d_sk_buf = es_internal::get_mma_splitk_buf();
        d_sk_done = es_internal::get_mma_splitk_done();
        if (!d_sk_buf || !d_sk_done) {
            mma_split_k = 1;
            d_sk_buf = nullptr;
            d_sk_done = nullptr;
        }
    }
    dim3 mma_grid(blocks_x, (unsigned)mma_split_k, 1);
    if (rows >= 2 && rows <= 8 && fast_suh_a == nullptr && fast_suh_b == nullptr) {
        if (rows <= 4) {
            if (bpw_a == bpw_b) {
                switch (bpw_a) {
                    case 3: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<3, cb, 4>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                    case 4: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<4, cb, 4>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                    case 5: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<5, cb, 4>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                    case 6: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<6, cb, 4>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                    case 8: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<8, cb, 4>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                    default: return cudaErrorInvalidValue;
                }
            }
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_dual_dyn_kernel<cb, 4>, mma_grid, dim3(128, 1, 1), 0, stream,
                fast_x, trellis_a, svh_a, Y_a, n_a, bpw_a,
                trellis_b, svh_b, Y_b, n_b, bpw_b, rows, k_dim, d_sk_buf, d_sk_done);
        }
        if (bpw_a == bpw_b) {
            switch (bpw_a) {
                case 3: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<3, cb, 8>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                case 4: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<4, cb, 8>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                case 5: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<5, cb, 8>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                case 6: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<6, cb, 8>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                case 8: return es_internal::launch_kernel_pdl(exl3_gemv_l1_mr_dual_same_kernel<8, cb, 8>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
                default: return cudaErrorInvalidValue;
            }
        }
        return es_internal::launch_kernel_pdl(
            exl3_gemv_l1_mr_dual_dyn_kernel<cb, 8>, mma_grid, dim3(128, 1, 1), 0, stream,
            fast_x, trellis_a, svh_a, Y_a, n_a, bpw_a,
            trellis_b, svh_b, Y_b, n_b, bpw_b, rows, k_dim, d_sk_buf, d_sk_done);
    }
    if (bpw_a == bpw_b) {
        switch (bpw_a) {
            case 3: return es_internal::launch_kernel_pdl(exl3_gemv_mma_dual_same_kernel<3, cb>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
            case 4: return es_internal::launch_kernel_pdl(exl3_gemv_mma_dual_same_kernel<4, cb>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
            case 5: return es_internal::launch_kernel_pdl(exl3_gemv_mma_dual_same_kernel<5, cb>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
            case 6: return es_internal::launch_kernel_pdl(exl3_gemv_mma_dual_same_kernel<6, cb>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
            case 8: return es_internal::launch_kernel_pdl(exl3_gemv_mma_dual_same_kernel<8, cb>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim, d_sk_buf, d_sk_done);
            default: return cudaErrorInvalidValue;
        }
    }
    return es_internal::launch_kernel_pdl(
        exl3_gemv_mma_dual_dyn_kernel<cb>, mma_grid, dim3(128, 1, 1), 0, stream,
        fast_x, trellis_a, fast_suh_a, svh_a, Y_a, n_a, bpw_a,
        trellis_b, fast_suh_b, svh_b, Y_b, n_b, bpw_b, rows, k_dim, d_sk_buf, d_sk_done);
}

}  // namespace

extern "C" {

es_status_t es_gemv_exl3_had_dual(
    const void* x_f16,
    const void* trellis_a, const void* suh_a, const void* svh_a, void* y_a_f16, int32_t n_a, int32_t bpw_a,
    const void* trellis_b, const void* suh_b, const void* svh_b, void* y_b_f16, int32_t n_b, int32_t bpw_b,
    int32_t rows, int32_t k, int32_t cb, es_stream_t stream)
{
    if (!x_f16 || !trellis_a || !y_a_f16 || !trellis_b || !y_b_f16 ||
        k <= 0 || n_a <= 0 || n_b <= 0 || (k & 15) != 0 || (n_a & 15) != 0 || (n_b & 15) != 0 ||
        bpw_a < 1 || bpw_a > 8 || bpw_b < 1 || bpw_b > 8 || cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    auto bpw_wide_ok = [](int32_t b) { return b == 3 || b == 4 || b == 5 || b == 6 || b == 8; };
    if (rows <= 32 && (k & 127) == 0 && (n_a & 127) == 0 && (n_b & 127) == 0 &&
        bpw_wide_ok(bpw_a) && bpw_wide_ok(bpw_b)) {
        cudaError_t err = cudaSuccess;
        switch (cb) {
            case 0: err = launch_exl3_wide_dual_cb<0>(cu_stream, (const half*)x_f16, (const uint32_t*)trellis_a, (const half*)suh_a, (const half*)svh_a, (half*)y_a_f16, n_a, bpw_a, (const uint32_t*)trellis_b, (const half*)suh_b, (const half*)svh_b, (half*)y_b_f16, n_b, bpw_b, rows, k); break;
            case 1: err = launch_exl3_wide_dual_cb<1>(cu_stream, (const half*)x_f16, (const uint32_t*)trellis_a, (const half*)suh_a, (const half*)svh_a, (half*)y_a_f16, n_a, bpw_a, (const uint32_t*)trellis_b, (const half*)suh_b, (const half*)svh_b, (half*)y_b_f16, n_b, bpw_b, rows, k); break;
            case 2: err = launch_exl3_wide_dual_cb<2>(cu_stream, (const half*)x_f16, (const uint32_t*)trellis_a, (const half*)suh_a, (const half*)svh_a, (half*)y_a_f16, n_a, bpw_a, (const uint32_t*)trellis_b, (const half*)suh_b, (const half*)svh_b, (half*)y_b_f16, n_b, bpw_b, rows, k); break;
            default: return ES_ERR_INVALID_ARG;
        }
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    void* work_x = nullptr;
    if (suh_a || suh_b) {
        if ((size_t)rows * (size_t)k <= es_internal::HAD_X_SCRATCH_CAP) {
            half* d_had = es_internal::get_had_x_scratch();
            if (!d_had) return ES_ERR_CUDA;
            work_x = d_had;
        } else {
            work_x = es_internal::get_aux_f16_scratch(0, (size_t)rows * (size_t)k * sizeof(half), cu_stream);
            if (!work_x) return ES_ERR_CUDA;
        }
    }
    es_status_t st = es_gemv_exl3_had(x_f16, trellis_a, suh_a, svh_a, work_x, y_a_f16, rows, k, n_a, bpw_a, cb, stream);
    if (st != ES_OK) return st;
    return es_gemv_exl3_had(x_f16, trellis_b, suh_b, svh_b, work_x, y_b_f16, rows, k, n_b, bpw_b, cb, stream);
}

}  // extern "C"
