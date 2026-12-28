#include "gemv/gemv_exl3_dual_helpers.cuh"

namespace {

using es_dual_detail::dual_bpw_wide_ok;
using es_dual_detail::dual_compute_k_range;
using es_dual_detail::dual_dense_ab_cta_compute;
using es_dual_detail::dual_fast_wide_splitk_epilogue;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
using es_dual_detail::dual_pdl_prefetch_dense;
using es_dual_detail::dual_pdl_prefetch_trellis;
#endif
using es_dual_detail::exl3_gemv_l1_mr_dual_dyn_kernel;
using es_dual_detail::exl3_gemv_mma_dual_dyn_kernel;
using es_dual_detail::get_dual_had_x_group_scratch;
using es_dual_detail::get_dual_sm_count;
using es_dual_detail::launch_dual_l1_mr_same;

template <int bits, int cb>
__global__ __launch_bounds__(256, (bits <= 4) ? 3 : 2)
void exl3_gemv_fast_wide_dual_same_lo_kernel(
    const half* __restrict__ X_a, const half* __restrict__ X_b,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a,
    const half* __restrict__ svh_a, half* __restrict__ Y_a, int32_t n_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b,
    const half* __restrict__ svh_b, half* __restrict__ Y_b, int32_t n_b, int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr, int32_t* __restrict__ splitk_done = nullptr,
    const half* __restrict__ X_orig = nullptr,
    const half* __restrict__ w_da = nullptr, half* __restrict__ y_da = nullptr, int32_t n_da = 0,
    const half* __restrict__ w_db = nullptr, half* __restrict__ y_db = nullptr, int32_t n_db = 0)
{
    const int blocks_a = n_a >> 7;
    const int blocks_ab = blocks_a + (n_b >> 7);
    if ((int)blockIdx.x >= blocks_ab) {
        const int dense_blk =
            ((int)blockIdx.x - blocks_ab) * (int)gridDim.y + (int)blockIdx.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        dual_pdl_prefetch_dense(w_da, y_da, n_da, w_db, y_db, n_db, k_dim, dense_blk);
#endif
        es_internal::es_pdl_wait();
        dual_dense_ab_cta_compute(
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db, 1, k_dim, dense_blk);
        es_internal::es_pdl_trigger();
        return;
    }

    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_out[128];
    __shared__ uint32_t sh_tile[1][1];

    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    dual_compute_k_range(k_dim, 7, splitk_partials != nullptr, k_start, k_end);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    dual_pdl_prefetch_trellis(
        is_b ? trellis_b : trellis_a, is_b ? Y_b : Y_a,
        k_dim, k_start, k_end, is_b ? n_b : n_a, blk * 8, bits);
    cudaGridDependencySynchronize();
#endif

    {
        const half* X_cur = is_b ? X_b : X_a;
        const uint32_t* B_cur = is_b ? trellis_b : trellis_a;
        const half* suh_cur = is_b ? suh_b : suh_a;
        const int32_t n_cur = is_b ? n_b : n_a;
        exl3_wide_nt8_compute<bits, cb, (bits == 4)>(
            X_cur, B_cur, suh_cur, k_dim, n_cur, blk * 8,
            sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
    }

    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const bool is_b_ep = ((int)blockIdx.x >= (n_a >> 7));
        const int blk_ep = is_b_ep ? ((int)blockIdx.x - (n_a >> 7)) : (int)blockIdx.x;
        const int n0 = blk_ep * 128;
        const half* svh = is_b_ep ? svh_b : svh_a;
        if (splitk_partials != nullptr) {
            dual_fast_wide_splitk_epilogue(
                sh_out, svh, is_b_ep ? Y_b : Y_a, n0,
                (size_t)n_a + (size_t)n_b, (size_t)blockIdx.x * 128,
                splitk_partials, splitk_done);
        } else {
            es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
            es_store_128_half_warp((is_b_ep ? Y_b : Y_a) + n0, outv, lane);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int cb>
__global__ __launch_bounds__(256, 2)
void exl3_gemv_fast_wide_dual_same_kernel(
    const half* __restrict__ X_a, const half* __restrict__ X_b,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a,
    const half* __restrict__ svh_a, half* __restrict__ Y_a, int32_t n_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b,
    const half* __restrict__ svh_b, half* __restrict__ Y_b, int32_t n_b, int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr, int32_t* __restrict__ splitk_done = nullptr,
    const half* __restrict__ X_orig = nullptr,
    const half* __restrict__ w_da = nullptr, half* __restrict__ y_da = nullptr, int32_t n_da = 0,
    const half* __restrict__ w_db = nullptr, half* __restrict__ y_db = nullptr, int32_t n_db = 0)
{
    const int blocks_ab = (n_a >> 7) + (n_b >> 7);
    if ((int)blockIdx.x >= blocks_ab) {
        const int dense_blk =
            ((int)blockIdx.x - blocks_ab) * (int)gridDim.y + (int)blockIdx.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        dual_pdl_prefetch_dense(w_da, y_da, n_da, w_db, y_db, n_db, k_dim, dense_blk);
#endif
        es_internal::es_pdl_wait();
        dual_dense_ab_cta_compute(
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db, 1, k_dim, dense_blk);
        es_internal::es_pdl_trigger();
        return;
    }

    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 6) ? 8 : 1][(bits > 6) ? 68 : 1]; // +4 pad (16B aligned)

    {
        const int blocks_a = n_a >> 7;
        const bool is_b = ((int)blockIdx.x >= blocks_a);
        const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;

        int32_t k_start = 0;
        int32_t k_end = k_dim;
        dual_compute_k_range(k_dim, 7, splitk_partials != nullptr, k_start, k_end);

        const uint32_t* B32 = is_b ? trellis_b : trellis_a;
        const half* suh = is_b ? suh_b : suh_a;
        const int32_t n_dim = is_b ? n_b : n_a;
        const int nt_base = blk * 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        dual_pdl_prefetch_trellis(
            B32, is_b ? Y_b : Y_a, k_dim, k_start, k_end, n_dim, nt_base, bits);
        es_internal::es_pdl_wait();
#endif

        if constexpr (bits == 5 && cb != 2) {
            if (is_b) {
                exl3_wide_nt8_compute<bits, cb>(
                    X_b, trellis_b, suh_b, k_dim, n_b, nt_base,
                    sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            } else {
                exl3_wide_nt8_compute<bits, cb>(
                    X_a, trellis_a, suh_a, k_dim, n_a, nt_base,
                    sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            }
        } else {
            const half* X_row = is_b ? X_b : X_a;
            exl3_wide_nt8_compute<bits, cb>(
                X_row, B32, suh, k_dim, n_dim, nt_base,
                sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
        }
    }

    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const bool is_b_ep = ((int)blockIdx.x >= (n_a >> 7));
        const int blk_ep = is_b_ep ? ((int)blockIdx.x - (n_a >> 7)) : (int)blockIdx.x;
        const int n0 = blk_ep * 128;
        const half* svh = is_b_ep ? svh_b : svh_a;
        if (splitk_partials != nullptr) {
            dual_fast_wide_splitk_epilogue(
                sh_out, svh, is_b_ep ? Y_b : Y_a, n0,
                (size_t)n_a + (size_t)n_b, (size_t)blockIdx.x * 128,
                splitk_partials, splitk_done);
        } else {
            es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
            es_store_128_half_warp((is_b_ep ? Y_b : Y_a) + n0, outv, lane);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb>
__global__ __launch_bounds__(256)
void exl3_gemv_fast_wide_dual_dyn_kernel(
    const half* __restrict__ X_a, const half* __restrict__ X_b,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a,
    const half* __restrict__ svh_a, half* __restrict__ Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b,
    const half* __restrict__ svh_b, half* __restrict__ Y_b, int32_t n_b, int32_t bpw_b,
    int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr, int32_t* __restrict__ splitk_done = nullptr,
    const half* __restrict__ X_orig = nullptr,
    const half* __restrict__ w_da = nullptr, half* __restrict__ y_da = nullptr, int32_t n_da = 0,
    const half* __restrict__ w_db = nullptr, half* __restrict__ y_db = nullptr, int32_t n_db = 0)
{
    const int blocks_a = n_a >> 7;
    const int blocks_ab = blocks_a + (n_b >> 7);
    if ((int)blockIdx.x >= blocks_ab) {
        const int dense_blk =
            ((int)blockIdx.x - blocks_ab) * (int)gridDim.y + (int)blockIdx.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        dual_pdl_prefetch_dense(w_da, y_da, n_da, w_db, y_db, n_db, k_dim, dense_blk);
#endif
        es_internal::es_pdl_wait();
        dual_dense_ab_cta_compute(
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db, 1, k_dim, dense_blk);
        es_internal::es_pdl_trigger();
        return;
    }

    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_out[128];
    __shared__ uint32_t sh_tile[8][68]; // +4 pad (16B aligned) avoids bank conflicts

    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const int row = (splitk_partials != nullptr) ? 0 : (int)blockIdx.y;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    dual_compute_k_range(k_dim, 7, splitk_partials != nullptr, k_start, k_end);

    const half* X_row = (is_b ? X_b : X_a) + (size_t)row * k_dim;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* suh = is_b ? suh_b : suh_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    const int32_t bpw = is_b ? bpw_b : bpw_a;
    half* Y_row = (is_b ? Y_b : Y_a) + (size_t)row * n_dim;

    const int nt_base = blk * 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    dual_pdl_prefetch_trellis(B32, Y_row, k_dim, k_start, k_end, n_dim, nt_base, bpw);
    cudaGridDependencySynchronize();
#endif
    switch (bpw) {
        case 3:
            exl3_wide_nt8_compute<3, cb>(
                X_row, B32, suh, k_dim, n_dim, nt_base,
                sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            break;
        case 4:
            exl3_wide_nt8_compute<4, cb>(
                X_row, B32, suh, k_dim, n_dim, nt_base,
                sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            break;
        case 5:
            exl3_wide_nt8_compute<5, cb>(
                X_row, B32, suh, k_dim, n_dim, nt_base,
                sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            break;
        case 6:
            exl3_wide_nt8_compute<6, cb>(
                X_row, B32, suh, k_dim, n_dim, nt_base,
                sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            break;
        default:
            exl3_wide_nt8_compute<8, cb>(
                X_row, B32, suh, k_dim, n_dim, nt_base,
                sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
            break;
    }

    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int n0 = nt_base * 16;
        if (splitk_partials != nullptr) {
            dual_fast_wide_splitk_epilogue(
                sh_out, svh, Y_row, n0,
                (size_t)n_a + (size_t)n_b, (size_t)blockIdx.x * 128,
                splitk_partials, splitk_done);
        } else {
            es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
            es_store_128_half_warp(Y_row + n0, outv, lane);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define ES_DUAL_MMA_NO_SUH_MIN_BLOCKS 3
#else
#define ES_DUAL_MMA_NO_SUH_MIN_BLOCKS 4
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define ES_DUAL_MMA_SUH_MIN_BLOCKS(bits, cb) \
    (((bits) == 5 && (cb) == 1) || ((bits) == 6 && (cb) == 2) ? 2 : 3)
#else
#define ES_DUAL_MMA_SUH_MIN_BLOCKS(bits, cb) \
    (((bits) == 5 && (cb) == 1) ? 2 : 3)
#endif

template <int bits, int cb, bool HAS_SUH, bool R8 = false>
__global__ __launch_bounds__(
    128,
    (HAS_SUH ? ES_DUAL_MMA_SUH_MIN_BLOCKS(bits, cb) : (R8 ? ((bits <= 4) ? 4 : 3) : 3)))
void exl3_gemv_mma_dual_same_kernel(
    const half* __restrict__ X_a, const half* __restrict__ X_b,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a,
    const half* __restrict__ svh_a, half* __restrict__ Y_a, int32_t n_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b,
    const half* __restrict__ svh_b, half* __restrict__ Y_b, int32_t n_b,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done,
    const half* __restrict__ X_orig = nullptr,
    const half* __restrict__ w_da = nullptr, half* __restrict__ y_da = nullptr, int32_t n_da = 0,
    const half* __restrict__ w_db = nullptr, half* __restrict__ y_db = nullptr, int32_t n_db = 0)
{
    const int blocks_a = n_a >> 7;
    const int blocks_ab = blocks_a + (n_b >> 7);
    if ((int)blockIdx.x >= blocks_ab) {
        es_internal::es_pdl_wait();
        const int dense_blk =
            ((int)blockIdx.x - blocks_ab) * (int)gridDim.y + (int)blockIdx.y;
        dual_dense_ab_cta_compute(
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db, rows, k_dim, dense_blk);
        es_internal::es_pdl_trigger();
        return;
    }

    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* suh = HAS_SUH ? (is_b ? suh_b : suh_a) : nullptr;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    half* Y_out = is_b ? Y_b : Y_a;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    constexpr int k_shift = HAS_SUH ? 7 : 6;
    dual_compute_k_range(k_dim, k_shift, splitk_partials != nullptr, k_start, k_end);

    const int nt_base = blk * 8;
    const int n0 = nt_base * 16;
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const size_t col_base = (size_t)blockIdx.x * 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const half* X_cur = is_b ? X_b : X_a;
    if constexpr (R8 && !HAS_SUH) {
        float acc[8][2][2];
        if constexpr (bits >= 3 && bits <= 6) {
            exl3_mma_z_nt8_compute_r8<bits, cb, 4, false>(
                X_cur, B32, nullptr, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
        } else {
            exl3_mma_nt8_compute_r8<bits, cb>(
                X_cur, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
        }
        exl3_mma_nt8_epilogue_r8(
            acc, sh, sh_last, 0, rows, rows, n0, svh,
            splitk_partials, splitk_done, (int)blockIdx.x, total_n, col_base,
            [&](int row, es_half4 outv, int lane) {
                es_store_128_half_warp(Y_out + (size_t)row * n_dim + n0, outv, lane);
            });
    } else {
        for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
            const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
            float acc[8][2][4];
            exl3_mma_nt8_compute<bits, cb>(
                X_cur + (size_t)m0 * k_dim, B32, HAS_SUH ? suh : nullptr,
                cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
            const int done_idx = pass * (int)gridDim.x + (int)blockIdx.x;
            exl3_mma_nt8_epilogue(
                acc, sh, sh_last, m0, cur_rows, rows, n0, svh,
                splitk_partials, splitk_done, done_idx, total_n, col_base,
                [&](int row, es_half4 outv, int lane) {
                    es_store_128_half_warp(Y_out + (size_t)row * n_dim + n0, outv, lane);
                });
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int cb>
static inline cudaError_t launch_dual_fast_wide_same_one(
    dim3 grid, cudaStream_t stream,
    const half* fast_x_a, const half* fast_x_b,
    const uint32_t* trellis_a, const half* fast_suh_a, const half* svh_a,
    half* Y_a, int32_t n_a,
    const uint32_t* trellis_b, const half* fast_suh_b, const half* svh_b,
    half* Y_b, int32_t n_b, int32_t k_dim, float* sk_buf, int32_t* sk_done,
    const half* X_orig, const half* w_da, half* y_da, int32_t n_da,
    const half* w_db, half* y_db, int32_t n_db)
{
    if constexpr (bits <= 4) {
        return es_internal::launch_kernel_pdl(
            exl3_gemv_fast_wide_dual_same_lo_kernel<bits, cb>, grid, dim3(256, 1, 1), 0, stream,
            fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
            trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, sk_buf, sk_done,
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
    } else {
        return es_internal::launch_kernel_pdl(
            exl3_gemv_fast_wide_dual_same_kernel<bits, cb>, grid, dim3(256, 1, 1), 0, stream,
            fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
            trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, sk_buf, sk_done,
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
    }
}

template <int cb>
static cudaError_t launch_dual_fast_wide_same(
    int32_t bpw, dim3 grid, cudaStream_t stream,
    const half* fast_x_a, const half* fast_x_b,
    const uint32_t* trellis_a, const half* fast_suh_a, const half* svh_a,
    half* Y_a, int32_t n_a,
    const uint32_t* trellis_b, const half* fast_suh_b, const half* svh_b,
    half* Y_b, int32_t n_b, int32_t k_dim, float* sk_buf, int32_t* sk_done,
    const half* X_orig, const half* w_da, half* y_da, int32_t n_da,
    const half* w_db, half* y_db, int32_t n_db)
{
    switch (bpw) {
        case 3:
            return launch_dual_fast_wide_same_one<3, cb>(
                grid, stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, sk_buf, sk_done,
                X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        case 4:
            return launch_dual_fast_wide_same_one<4, cb>(
                grid, stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, sk_buf, sk_done,
                X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        case 5:
            return launch_dual_fast_wide_same_one<5, cb>(
                grid, stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, sk_buf, sk_done,
                X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        case 6:
            return launch_dual_fast_wide_same_one<6, cb>(
                grid, stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, sk_buf, sk_done,
                X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        case 8:
            return launch_dual_fast_wide_same_one<8, cb>(
                grid, stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, k_dim, sk_buf, sk_done,
                X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int cb, bool HAS_SUH, bool R8>
static cudaError_t launch_dual_mma_same(
    int32_t bpw, dim3 grid, cudaStream_t stream,
    const half* fast_x_a, const half* fast_x_b,
    const uint32_t* trellis_a, const half* fast_suh_a, const half* svh_a,
    half* Y_a, int32_t n_a,
    const uint32_t* trellis_b, const half* fast_suh_b, const half* svh_b,
    half* Y_b, int32_t n_b, int32_t rows, int32_t k_dim, float* sk_buf, int32_t* sk_done,
    const half* X_orig, const half* w_da, half* y_da, int32_t n_da,
    const half* w_db, half* y_db, int32_t n_db)
{
    switch (bpw) {
        case 3:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_dual_same_kernel<3, cb, HAS_SUH, R8>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim,
                sk_buf, sk_done, X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        case 4:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_dual_same_kernel<4, cb, HAS_SUH, R8>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim,
                sk_buf, sk_done, X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        case 5:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_dual_same_kernel<5, cb, HAS_SUH, R8>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim,
                sk_buf, sk_done, X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        case 6:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_dual_same_kernel<6, cb, HAS_SUH, R8>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim,
                sk_buf, sk_done, X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        case 8:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_dual_same_kernel<8, cb, HAS_SUH, R8>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b, rows, k_dim,
                sk_buf, sk_done, X_orig, w_da, y_da, n_da, w_db, y_db, n_db);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int cb>
static cudaError_t launch_exl3_wide_dual_cb(
    cudaStream_t stream, const half* X,
    const uint32_t* trellis_a, const half* suh_a, const half* svh_a,
    half* Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* trellis_b, const half* suh_b, const half* svh_b,
    half* Y_b, int32_t n_b, int32_t bpw_b, int32_t rows, int32_t k_dim,
    const half* w_da = nullptr, half* y_da = nullptr, int32_t n_da = 0,
    const half* w_db = nullptr, half* y_db = nullptr, int32_t n_db = 0)
{
    const unsigned blocks_x = (unsigned)((n_a >> 7) + (n_b >> 7));
    const bool dense_ok =
        w_da != nullptr && y_da != nullptr && w_db != nullptr && y_db != nullptr &&
        n_da > 0 && n_db > 0 && (n_da + n_db) <= 128;
    const unsigned dense_blocks = dense_ok ? (unsigned)((n_da + n_db + 3) >> 2) : 0u;
    const unsigned grid_x = blocks_x + dense_blocks;
    const half* fast_x_a = X;
    const half* fast_x_b = X;
    const half* fast_suh_a = suh_a;
    const half* fast_suh_b = suh_b;
    const size_t x_elems = (size_t)rows * (size_t)k_dim;
    int dual_split_k = 1;
    if (rows == 1) {
        const size_t total_n = (size_t)n_a + (size_t)n_b;
        const int sm = get_dual_sm_count();
        const int occ =
            (bpw_a == bpw_b && bpw_a <= 4 && !(bpw_a == 3 && cb == 2)) ? 3 : 2;
        const int wave_ctas = sm * occ;
        const int total_h128 = k_dim >> 7;
        if (blocks_x > 0 &&
            blocks_x <= (unsigned)es_internal::EXL3_SPLITK_DONE_CAP &&
            k_dim >= 1024 && (k_dim & 127) == 0 && (int)blocks_x < wave_ctas) {
            int max_sk = wave_ctas / (int)blocks_x;
            if (max_sk == 2 && (int)blocks_x * 2 < 2 * sm) {
                max_sk = 3;
            }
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
    }
    const bool pre_rot_ok =
        (rows >= 6 && get_dual_sm_count() >= 164) || rows > 8 || blocks_x > 256;
    if (suh_a != nullptr && suh_a == suh_b && pre_rot_ok &&
        x_elems <= es_internal::HAD_X_SCRATCH_CAP) {
        half* d_had_x = es_internal::get_had_x_scratch(stream);
        if (d_had_x) {
            constexpr float r_scale = 0.088388347648f;
            cudaError_t herr = es_internal::es_exl3_launch_had128(
                true, false, false, true, X, d_had_x, suh_a, r_scale, rows, k_dim, stream);
            if (herr != cudaSuccess) return herr;
            fast_x_a = d_had_x;
            fast_x_b = d_had_x;
            fast_suh_a = nullptr;
            fast_suh_b = nullptr;
        }
    } else if ((suh_a != nullptr || suh_b != nullptr) && pre_rot_ok &&
               2ULL * x_elems <= es_internal::HAD_X_GROUP_SCRATCH_CAP) {
        half* d_had_x = nullptr;
        cudaError_t sc_err = get_dual_had_x_group_scratch(stream, &d_had_x);
        if (sc_err != cudaSuccess) return sc_err;
        if (d_had_x) {
            constexpr float r_scale = 0.088388347648f;
            cudaError_t herr = es_internal::es_exl3_launch_had128_group<2>(
                X, d_had_x, suh_a, suh_b, nullptr, r_scale, rows, k_dim, stream);
            if (herr != cudaSuccess) return herr;
            if (suh_a != nullptr) {
                fast_x_a = d_had_x;
                fast_suh_a = nullptr;
            }
            if (suh_b != nullptr) {
                fast_x_b = d_had_x + x_elems;
                fast_suh_b = nullptr;
            }
        }
    }
    if (rows == 1) {
        const size_t total_n = (size_t)n_a + (size_t)n_b;
        if (dual_split_k > 1 &&
            (size_t)dual_split_k * total_n <= es_internal::EXL3_SPLITK_BUF_CAP) {
            float* d_sk_buf = es_internal::get_exl3_splitk_buf(stream);
            int32_t* d_sk_done = es_internal::get_exl3_splitk_done(stream);
            if (d_sk_buf && d_sk_done) {
                const unsigned dense_grid_x =
                    (dense_blocks + (unsigned)dual_split_k - 1u) / (unsigned)dual_split_k;
                dim3 sk_grid(blocks_x + dense_grid_x, (unsigned)dual_split_k, 1);
                if (bpw_a == bpw_b) {
                    return launch_dual_fast_wide_same<cb>(
                        bpw_a, sk_grid, stream, fast_x_a, fast_x_b,
                        trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                        trellis_b, fast_suh_b, svh_b, Y_b, n_b,
                        k_dim, d_sk_buf, d_sk_done, X, w_da, y_da, n_da, w_db, y_db, n_db);
                }
                return es_internal::launch_kernel_pdl(
                    exl3_gemv_fast_wide_dual_dyn_kernel<cb>, sk_grid, dim3(256, 1, 1), 0, stream,
                    fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a, bpw_a,
                    trellis_b, fast_suh_b, svh_b, Y_b, n_b, bpw_b,
                    k_dim, d_sk_buf, d_sk_done, X, w_da, y_da, n_da, w_db, y_db, n_db);
            }
        }
        dim3 grid(grid_x, 1, 1);
        if (bpw_a == bpw_b) {
            return launch_dual_fast_wide_same<cb>(
                bpw_a, grid, stream, fast_x_a, fast_x_b,
                trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b,
                k_dim, nullptr, nullptr, X, w_da, y_da, n_da, w_db, y_db, n_db);
        }
        return es_internal::launch_kernel_pdl(
            exl3_gemv_fast_wide_dual_dyn_kernel<cb>, grid, dim3(256, 1, 1), 0, stream,
            fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a, bpw_a,
            trellis_b, fast_suh_b, svh_b, Y_b, n_b, bpw_b,
            k_dim, nullptr, nullptr, X, w_da, y_da, n_da, w_db, y_db, n_db);
    }
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const int sm = get_dual_sm_count();
    const bool bpw_same = (bpw_a == bpw_b);
    const bool mma_no_suh = (fast_suh_a == nullptr && fast_suh_b == nullptr);
    int mma_split_k = es_choose_mma_splitk(
        (int)blocks_x, k_dim, rows, total_n, sm, !mma_no_suh,
        (bpw_same || (mma_no_suh && rows <= 8)) ? 4 : 3);
    if (bpw_same && mma_split_k < 4 && sm >= 160 && rows >= 2 && rows <= 8 &&
        blocks_x > 0 && blocks_x <= 160) {
        const int k_unit = mma_no_suh ? 64 : 128;
        if ((k_dim % k_unit) == 0 && (k_dim / k_unit) >= 4 &&
            (size_t)blocks_x <= (size_t)es_internal::MMA_SPLITK_DONE_CAP &&
            4ULL * (size_t)rows * total_n <= es_internal::MMA_SPLITK_BUF_CAP) {
            mma_split_k = 4;
        }
    }
    if (mma_split_k < 2 && sm >= 164 && rows >= 2 && rows <= 8 &&
        blocks_x > 0 && blocks_x <= 128) {
        const int k_unit = mma_no_suh ? 64 : 128;
        if ((k_dim % k_unit) == 0 && (k_dim / k_unit) >= 2 &&
            (size_t)blocks_x <= (size_t)es_internal::MMA_SPLITK_DONE_CAP &&
            2ULL * (size_t)rows * total_n <= es_internal::MMA_SPLITK_BUF_CAP) {
            mma_split_k = 2;
        }
    }
    float* d_sk_buf = nullptr;
    int32_t* d_sk_done = nullptr;
    if (mma_split_k > 1) {
        d_sk_buf = es_internal::get_mma_splitk_buf(stream);
        d_sk_done = es_internal::get_mma_splitk_done(stream);
        if (!d_sk_buf || !d_sk_done) {
            mma_split_k = 1;
            d_sk_buf = nullptr;
            d_sk_done = nullptr;
        }
    }
    const unsigned mma_dense_grid_x =
        (dense_blocks + (unsigned)mma_split_k - 1u) / (unsigned)mma_split_k;
    dim3 mma_grid(blocks_x + mma_dense_grid_x, (unsigned)mma_split_k, 1);
    if (dense_blocks == 0 && rows >= 2 && rows <= 3 &&
        fast_suh_a == nullptr && fast_suh_b == nullptr &&
        !(bpw_a == 6 && bpw_b == 6)) {
        if (bpw_a == bpw_b) {
            return launch_dual_l1_mr_same<cb, 4>(
                bpw_a, mma_grid, stream, fast_x_a, fast_x_b,
                trellis_a, svh_a, Y_a, n_a, trellis_b, svh_b, Y_b, n_b,
                rows, k_dim, d_sk_buf, d_sk_done);
        }
        return es_internal::launch_kernel_pdl(
            exl3_gemv_l1_mr_dual_dyn_kernel<cb, 4>, mma_grid, dim3(128, 1, 1), 0, stream,
            fast_x_a, fast_x_b, trellis_a, svh_a, Y_a, n_a, bpw_a,
            trellis_b, svh_b, Y_b, n_b, bpw_b, rows, k_dim, d_sk_buf, d_sk_done);
    }
    if (bpw_a == bpw_b) {
        const bool mma_has_suh = (fast_suh_a != nullptr || fast_suh_b != nullptr);
        if (mma_has_suh) {
            return launch_dual_mma_same<cb, true, false>(
                bpw_a, mma_grid, stream, fast_x_a, fast_x_b,
                trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b,
                rows, k_dim, d_sk_buf, d_sk_done, X, w_da, y_da, n_da, w_db, y_db, n_db);
        }
        if (rows <= 8) {
            return launch_dual_mma_same<cb, false, true>(
                bpw_a, mma_grid, stream, fast_x_a, fast_x_b,
                trellis_a, fast_suh_a, svh_a, Y_a, n_a,
                trellis_b, fast_suh_b, svh_b, Y_b, n_b,
                rows, k_dim, d_sk_buf, d_sk_done, X, w_da, y_da, n_da, w_db, y_db, n_db);
        }
        return launch_dual_mma_same<cb, false, false>(
            bpw_a, mma_grid, stream, fast_x_a, fast_x_b,
            trellis_a, fast_suh_a, svh_a, Y_a, n_a,
            trellis_b, fast_suh_b, svh_b, Y_b, n_b,
            rows, k_dim, d_sk_buf, d_sk_done, X, w_da, y_da, n_da, w_db, y_db, n_db);
    }
    if (fast_suh_a != nullptr || fast_suh_b != nullptr) {
        return es_internal::launch_kernel_pdl(
            exl3_gemv_mma_dual_dyn_kernel<cb, true>, mma_grid, dim3(128, 1, 1), 0, stream,
            fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a, bpw_a,
            trellis_b, fast_suh_b, svh_b, Y_b, n_b, bpw_b, rows, k_dim,
            d_sk_buf, d_sk_done, X, w_da, y_da, n_da, w_db, y_db, n_db);
    }
    if (rows <= 8) {
        return es_internal::launch_kernel_pdl(
            exl3_gemv_mma_dual_dyn_kernel<cb, false, true>, mma_grid, dim3(128, 1, 1), 0, stream,
            fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a, bpw_a,
            trellis_b, fast_suh_b, svh_b, Y_b, n_b, bpw_b, rows, k_dim,
            d_sk_buf, d_sk_done, X, w_da, y_da, n_da, w_db, y_db, n_db);
    }
    return es_internal::launch_kernel_pdl(
        exl3_gemv_mma_dual_dyn_kernel<cb, false, false>, mma_grid, dim3(128, 1, 1), 0, stream,
        fast_x_a, fast_x_b, trellis_a, fast_suh_a, svh_a, Y_a, n_a, bpw_a,
        trellis_b, fast_suh_b, svh_b, Y_b, n_b, bpw_b, rows, k_dim,
        d_sk_buf, d_sk_done, X, w_da, y_da, n_da, w_db, y_db, n_db);
}

static cudaError_t dispatch_exl3_wide_dual_cb(
    int32_t cb, cudaStream_t stream, const half* X,
    const uint32_t* trellis_a, const half* suh_a, const half* svh_a,
    half* Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* trellis_b, const half* suh_b, const half* svh_b,
    half* Y_b, int32_t n_b, int32_t bpw_b, int32_t rows, int32_t k_dim,
    const half* w_da = nullptr, half* y_da = nullptr, int32_t n_da = 0,
    const half* w_db = nullptr, half* y_db = nullptr, int32_t n_db = 0)
{
    switch (cb) {
        case 0:
            return launch_exl3_wide_dual_cb<0>(
                stream, X, trellis_a, suh_a, svh_a, Y_a, n_a, bpw_a,
                trellis_b, suh_b, svh_b, Y_b, n_b, bpw_b,
                rows, k_dim, w_da, y_da, n_da, w_db, y_db, n_db);
        case 1:
            return launch_exl3_wide_dual_cb<1>(
                stream, X, trellis_a, suh_a, svh_a, Y_a, n_a, bpw_a,
                trellis_b, suh_b, svh_b, Y_b, n_b, bpw_b,
                rows, k_dim, w_da, y_da, n_da, w_db, y_db, n_db);
        case 2:
            return launch_exl3_wide_dual_cb<2>(
                stream, X, trellis_a, suh_a, svh_a, Y_a, n_a, bpw_a,
                trellis_b, suh_b, svh_b, Y_b, n_b, bpw_b,
                rows, k_dim, w_da, y_da, n_da, w_db, y_db, n_db);
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" {

es_status_t es_gemv_exl3_had_dual(
    const void* x_f16,
    const void* trellis_a, const void* suh_a, const void* svh_a,
    void* y_a_f16, int32_t n_a, int32_t bpw_a,
    const void* trellis_b, const void* suh_b, const void* svh_b,
    void* y_b_f16, int32_t n_b, int32_t bpw_b,
    int32_t rows, int32_t k, int32_t cb, es_stream_t stream)
{
    if (!x_f16 || !trellis_a || !y_a_f16 || !trellis_b || !y_b_f16 ||
        k <= 0 || n_a <= 0 || n_b <= 0 ||
        (k & 15) != 0 || (n_a & 15) != 0 || (n_b & 15) != 0 ||
        bpw_a < 1 || bpw_a > 8 || bpw_b < 1 || bpw_b > 8 || cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) {
        return ES_OK;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (rows <= 63 && (k & 127) == 0 && (n_a & 127) == 0 && (n_b & 127) == 0 &&
        dual_bpw_wide_ok(bpw_a) && dual_bpw_wide_ok(bpw_b)) {
        cudaError_t err = dispatch_exl3_wide_dual_cb(
            cb, cu_stream, (const half*)x_f16,
            (const uint32_t*)trellis_a, (const half*)suh_a, (const half*)svh_a,
            (half*)y_a_f16, n_a, bpw_a,
            (const uint32_t*)trellis_b, (const half*)suh_b, (const half*)svh_b,
            (half*)y_b_f16, n_b, bpw_b, rows, k);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    void* work_x = nullptr;
    if (suh_a || suh_b) {
        if ((size_t)rows * (size_t)k <= es_internal::HAD_X_SCRATCH_CAP) {
            half* d_had = es_internal::get_had_x_scratch(cu_stream);
            if (!d_had) return ES_ERR_CUDA;
            work_x = d_had;
        } else {
            const size_t x_bytes = (size_t)rows * (size_t)k * sizeof(half);
            work_x = es_internal::get_aux_f16_scratch(0, x_bytes, cu_stream);
            if (!work_x) return ES_ERR_CUDA;
        }
    }
    es_status_t st = es_gemv_exl3_had(
        x_f16, trellis_a, suh_a, svh_a, work_x, y_a_f16, rows, k, n_a, bpw_a, cb, stream);
    if (st != ES_OK) {
        return st;
    }
    return es_gemv_exl3_had(
        x_f16, trellis_b, suh_b, svh_b, work_x, y_b_f16, rows, k, n_b, bpw_b, cb, stream);
}

es_status_t es_gemv_exl3_had_dual_ab(
    const void* x_f16,
    const void* trellis_a, const void* suh_a, const void* svh_a,
    void* y_a_f16, int32_t n_a, int32_t bpw_a,
    const void* trellis_b, const void* suh_b, const void* svh_b,
    void* y_b_f16, int32_t n_b, int32_t bpw_b,
    const void* w_da_f16, void* y_da_f16, int32_t n_da,
    const void* w_db_f16, void* y_db_f16, int32_t n_db,
    int32_t rows, int32_t k, int32_t cb, es_stream_t stream)
{
    if (!x_f16 || !trellis_a || !y_a_f16 || !trellis_b || !y_b_f16 ||
        !w_da_f16 || !y_da_f16 || !w_db_f16 || !y_db_f16 ||
        k <= 0 || n_a <= 0 || n_b <= 0 || n_da <= 0 || n_db <= 0 ||
        (k & 15) != 0 || (n_a & 15) != 0 || (n_b & 15) != 0 ||
        bpw_a < 1 || bpw_a > 8 || bpw_b < 1 || bpw_b > 8 || cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) {
        return ES_OK;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (rows >= 1 && rows <= 16 && (k & 127) == 0 && (n_a & 127) == 0 && (n_b & 127) == 0 &&
        (n_da + n_db) <= 128 && dual_bpw_wide_ok(bpw_a) && dual_bpw_wide_ok(bpw_b)) {
        cudaError_t err = dispatch_exl3_wide_dual_cb(
            cb, cu_stream, (const half*)x_f16,
            (const uint32_t*)trellis_a, (const half*)suh_a, (const half*)svh_a,
            (half*)y_a_f16, n_a, bpw_a,
            (const uint32_t*)trellis_b, (const half*)suh_b, (const half*)svh_b,
            (half*)y_b_f16, n_b, bpw_b, rows, k,
            (const half*)w_da_f16, (half*)y_da_f16, n_da,
            (const half*)w_db_f16, (half*)y_db_f16, n_db);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    es_status_t st = es_gemv_exl3_had_dual(
        x_f16, trellis_a, suh_a, svh_a, y_a_f16, n_a, bpw_a,
        trellis_b, suh_b, svh_b, y_b_f16, n_b, bpw_b, rows, k, cb, stream);
    if (st != ES_OK) {
        return st;
    }
    return es_gemv_dense_dual(
        x_f16, w_da_f16, y_da_f16, n_da, w_db_f16, y_db_f16, n_db, rows, k, stream);
}

}  // extern "C"

namespace es_internal {

void release_gemv_exl3_dual_stream(cudaStream_t s) {
    es_dual_detail::release_dual_had_x_group_scratch(s);
}

}  // namespace es_internal
