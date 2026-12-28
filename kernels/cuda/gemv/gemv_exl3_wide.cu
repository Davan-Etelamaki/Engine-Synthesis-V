#include "gemv/gemv_exl3_wide_helpers.cuh"

namespace {

using es_wide_detail::exl3_splitk_finalize_svh_kernel;
using es_wide_detail::launch_exl3_l1_mr_nt8_inst;
using es_wide_detail::launch_exl3_mma_nt8_banded_inst;
using es_wide_detail::wide_compute_k_range;
using es_wide_detail::wide_dq4_prmt;
using es_wide_detail::wide_fast_load_slice;
using es_wide_detail::wide_mr_splitk_finalize_warp0;
using es_wide_detail::wide_nt8_splitk_epilogue;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
using es_wide_detail::wide_pdl_prefetch_u4;
#endif

// Wide NT=8 (128 cols/CTA = exact 1 FWHT-128 block) decode kernel for rows == 1:
// Supports bits 3, 4, 5, 6, 8 with optional in-kernel atomic Split-K and fused svh FWHT-128.
template <int bits, int cb>
__global__ __launch_bounds__(256, (bits <= 4) ? 3 : 2)
void exl3_gemv_fast_wide_nt8_kernel(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    const half* __restrict__ suh, const half* __restrict__ svh, half* __restrict__ Y,
    int32_t k_dim, int32_t n_dim,
    float* __restrict__ splitk_partials = nullptr, int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 68 : 1]; // +4 pad (16B aligned)

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    wide_compute_k_range(k_dim, 7, splitk_partials != nullptr, k_start, k_end);

    const int nt_base = (int)blockIdx.x * 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int ntiles = n_dim >> 4;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && nt_base + 8 <= ntiles &&
            (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
            const uint64_t l2_pol = es_evict_first_policy();
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, l2_pol);
            if constexpr (bits >= 4) {
                pf_tag ^= wide_pdl_prefetch_u4(bp0 + 128 + lane * 4, l2_pol);
            } else if (lane < 16) {
                pf_tag ^= wide_pdl_prefetch_u4(bp0 + 128 + lane * 4, l2_pol);
            }
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    exl3_wide_nt8_compute<bits, cb, (bits == 3 || bits == 5)>(
        X, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out,
        k_start, k_end);

    if ((threadIdx.x >> 5) == 0) {
        if (splitk_partials != nullptr) {
            wide_nt8_splitk_epilogue(sh_out, svh, Y, n_dim, splitk_partials, splitk_done);
        } else {
            const int n0 = (int)blockIdx.x * 128;
            const int lane = threadIdx.x & 31;
            es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
            es_store_128_half_warp(Y + n0, outv, lane);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

// Wide multi-N-tile decode kernel for rows == 1 (NT=2 for bits 3/4/5, NT=4 for bits 4/5).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define ES_WIDE_FAST_MIN_BLOCKS(bits, cb, NT) \
    (((bits) == 5 && (NT) == 4) \
         ? 2 \
         : (((bits) <= 4 && (NT) == 2 && !((bits) == 3 && (cb) == 2)) ? 4 : 3))
#else
#define ES_WIDE_FAST_MIN_BLOCKS(bits, cb, NT) \
    (((bits) == 5 && (NT) == 4) ? 2 : (((bits) <= 4 && (NT) == 2) ? 4 : 3))
#endif

template <int bits, int cb, int WK, int NT>
__global__ __launch_bounds__(WK * 32, ES_WIDE_FAST_MIN_BLOCKS(bits, cb, NT))
void exl3_gemv_fast_wide_kernel(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    const half* __restrict__ suh, const half* __restrict__ svh, half* __restrict__ Y,
    int32_t k_dim, int32_t n_dim, float* __restrict__ splitk_partials = nullptr)
{
    (void)svh;
    static_assert(
        ((bits == 3 && NT == 2) || ((bits == 4 || bits == 5) && (NT == 2 || NT == 4))),
        "wide kernel supports bits 3 (NT=2) and bits 4/5 (NT=2/4)");
    constexpr int TILE_U32 = 8 * bits;
    constexpr int CHUNK_K = 2048;
    constexpr int PF = 2;
    constexpr int NW = (bits == 3) ? 2 : ((bits == 4) ? NT : ((NT == 4) ? 5 : 3));
    constexpr float r_scale = 0.088388347648f;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    wide_compute_k_range(k_dim, 7, splitk_partials != nullptr, k_start, k_end);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = (int)blockIdx.x * NT;
    const int ntiles = n_dim >> 4;
    const int kl = lane & 3;

    __shared__ half2 sh_x[CHUNK_K / 2];
    __shared__ float sh_red[WK][NT * 16];

    float acc0[NT] = {};
    float acc1[NT] = {};
    const uint64_t l2_pol = es_evict_first_policy();
    const bool aligned16 = ((((uintptr_t)B32) & 15u) == 0u);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    const int kt0 = (k_start >> 4) + warp;
    if (kt0 < (k_end >> 4) && aligned16) {
        const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
        constexpr int TOTAL_U4 = (NT * TILE_U32) >> 2;
        if (lane < TOTAL_U4) {
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, l2_pol);
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
        int chunk_len = k_end - k0;
        if (chunk_len > CHUNK_K) {
            chunk_len = CHUNK_K;
        }

        if (suh) {
            int num_h128 = chunk_len >> 7;
            for (int hb = warp; hb < num_h128; hb += WK) {
                int koff = k0 + hb * 128;
                es_half4 v = ((const es_half4*)(X + koff))[lane];
                es_half4 s = ((const es_half4*)(suh + koff))[lane];
                v.x = __hmul2(v.x, s.x);
                v.y = __hmul2(v.y, s.y);
                float v0 = __half2float(__low2half(v.x));
                float v1 = __half2float(__high2half(v.x));
                float v2 = __half2float(__low2half(v.y));
                float v3 = __half2float(__high2half(v.y));
                float s0 = v0 + v1;
                float d0 = v0 - v1;
                float s1 = v2 + v3;
                float d1 = v2 - v3;
                float h0 = s0 + s1;
                float h1 = d0 + d1;
                float h2 = s0 - s1;
                float h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                ((es_half4*)(&sh_x[hb * 64]))[lane] = v;
            }
            __syncthreads();
        }

        const half2* x_k0 = reinterpret_cast<const half2*>(X + k0);
        const int kt_base = k0 >> 4;
        const int chunk_kt = chunk_len >> 4;
        const int my_kt = (chunk_kt - warp + WK - 1) / WK;
        const size_t slice_stride = (size_t)ntiles * TILE_U32;
        const uint32_t* bp = B32 + ((size_t)(kt_base + warp) * ntiles + nt_base) * TILE_U32;

        const half2 hzero = __half2half2(__ushort_as_half(0));
        half2 hacc0[NT];
        half2 hacc1[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            hacc0[t] = hzero;
            hacc1[t] = hzero;
        }

        uint32_t pf[PF][NW];
        #pragma unroll
        for (int d = 0; d < PF; ++d) {
            if (d < my_kt) {
                wide_fast_load_slice<bits, NT, NW>(
                    bp + (size_t)d * WK * slice_stride, lane, aligned16, l2_pol, pf[d]);
            }
        }

        for (int ib = 0; ib < my_kt; ib += PF) {
            #pragma unroll
            for (int d = 0; d < PF; ++d) {
                int i = ib + d;
                if (i >= my_kt) {
                    break;
                }
                uint32_t cur[NW];
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    cur[w] = pf[d][w];
                }
                if (i + PF < my_kt) {
                    wide_fast_load_slice<bits, NT, NW>(
                        bp + (size_t)(i + PF) * WK * slice_stride,
                        lane, aligned16, l2_pol, pf[d]);
                }

                int tk = warp + i * WK;
                const int x_idx = tk * 8 + kl;
                half2 a0 = suh ? sh_x[x_idx] : x_k0[x_idx];
                half2 a1 = suh ? sh_x[x_idx + 4] : x_k0[x_idx + 4];

                if constexpr (bits == 3) {
                    half2 f0[2];
                    half2 f1[2];
                    es_dq_shfl<3, cb>(cur[0], lane, f0, f1);
                    hacc0[0] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[0]));
                    hacc1[0] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[0]));

                    uint32_t s1a = __shfl_sync(0xffffffffu, cur[0], (lane + 24) & 31);
                    uint32_t s1b = __shfl_sync(0xffffffffu, cur[1], (lane + 24) & 31);
                    es_dq_shfl<3, cb>((lane < 8) ? s1a : s1b, lane, f0, f1);
                    hacc0[1] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[1]));
                    hacc1[1] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[1]));
                } else if constexpr (bits == 4) {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        half2 f0[2];
                        half2 f1[2];
                        const uint32_t prev_b =
                            __shfl_sync(0xffffffffu, cur[t], (lane + 31) & 31);
                        wide_dq4_prmt<cb>(cur[t], prev_b, f0, f1);
                        hacc0[t] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[t]));
                        hacc1[t] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[t]));
                    }
                } else {
                    half2 f0[2];
                    half2 f1[2];
                    es_dq5_shfl<cb>(cur[0], cur[1], lane, f0, f1);
                    hacc0[0] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[0]));
                    hacc1[0] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[0]));

                    uint32_t s1a = __shfl_sync(0xffffffffu, cur[1], (lane + 8) & 31);
                    uint32_t s1b = __shfl_sync(0xffffffffu, cur[2], (lane + 8) & 31);
                    es_dq5_shfl<cb>((lane < 24) ? s1a : s1b, s1b, lane, f0, f1);
                    hacc0[1] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[1]));
                    hacc1[1] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[1]));

                    if constexpr (NT >= 4) {
                        uint32_t s2a = __shfl_sync(0xffffffffu, cur[2], (lane + 16) & 31);
                        uint32_t s2b = __shfl_sync(0xffffffffu, cur[3], (lane + 16) & 31);
                        es_dq5_shfl<cb>((lane < 16) ? s2a : s2b, s2b, lane, f0, f1);
                        hacc0[2] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[2]));
                        hacc1[2] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[2]));

                        uint32_t s3a = __shfl_sync(0xffffffffu, cur[3], (lane + 24) & 31);
                        uint32_t s3b = __shfl_sync(0xffffffffu, cur[4], (lane + 24) & 31);
                        es_dq5_shfl<cb>((lane < 8) ? s3a : s3b, s3b, lane, f0, f1);
                        hacc0[3] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[3]));
                        hacc1[3] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[3]));
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float2 fz0 = __half22float2(hacc0[t]);
                float2 fz1 = __half22float2(hacc1[t]);
                acc0[t] += fz0.x + fz0.y;
                acc1[t] += fz1.x + fz1.y;
                hacc0[t] = hzero;
                hacc1[t] = hzero;
            }
        }
        if (suh && k0 + CHUNK_K < k_end) {
            __syncthreads();
        }
    }

    const int col_in_tile = lane >> 2;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s0 = acc0[t];
        float s1 = acc1[t];
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if (kl == 0) {
            sh_red[warp][t * 16 + col_in_tile] = s0;
            sh_red[warp][t * 16 + col_in_tile + 8] = s1;
        }
    }
    __syncthreads();

    constexpr int OUT_COLS = NT * 16;
    if ((int)threadIdx.x < OUT_COLS) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            sum += sh_red[w][threadIdx.x];
        }
        if (splitk_partials != nullptr) {
            const int sk = (int)blockIdx.y;
            const size_t off =
                (size_t)sk * (size_t)n_dim + (size_t)nt_base * 16 + threadIdx.x;
            splitk_partials[off] = sum;
        } else {
            Y[(size_t)nt_base * 16 + threadIdx.x] = __float2half_rn(sum);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int cb, int MAX_ROWS>
__global__ __launch_bounds__(256, (MAX_ROWS <= 4) ? 2 : 1)
void exl3_gemv_fast_wide_mr_kernel(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    const half* __restrict__ suh, const half* __restrict__ svh, half* __restrict__ Y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    float* __restrict__ splitk_partials = nullptr, int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[MAX_ROWS][260]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_red[8][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 68 : 1]; // +4 pad (16B aligned)

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    wide_compute_k_range(k_dim, 7, splitk_partials != nullptr, k_start, k_end);

    const int nt_base = (int)blockIdx.x * 8;
    const int n0 = nt_base * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int ntiles = n_dim >> 4;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && nt_base + 8 <= ntiles &&
            (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
            const uint64_t l2_pol = es_evict_first_policy();
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, l2_pol);
            if constexpr (bits >= 4) {
                pf_tag ^= wide_pdl_prefetch_u4(bp0 + 128 + lane * 4, l2_pol);
            } else if (lane < 16) {
                pf_tag ^= wide_pdl_prefetch_u4(bp0 + 128 + lane * 4, l2_pol);
            }
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    float acc0[MAX_ROWS][8];
    float acc1[MAX_ROWS][8];
    exl3_wide_nt8_compute_mr<bits, cb, MAX_ROWS>(
        X, B32, suh, rows, k_dim, n_dim, nt_base, sh_x, &sh_tile[0][0],
        acc0, acc1, k_start, k_end);

    const bool use_splitk = (splitk_partials != nullptr);
    const int sk = use_splitk ? (int)blockIdx.y : 0;
    const int num_sk = use_splitk ? (int)gridDim.y : 1;
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r >= rows) {
            break;
        }
        exl3_wide_nt8_reduce_row(acc0[r], acc1[r], sh_red, sh_out);
        if ((threadIdx.x >> 5) == 0) {
            const int lane = threadIdx.x & 31;
            if (use_splitk) {
                const int c = lane * 4;
                const size_t off =
                    ((size_t)sk * (size_t)rows + (size_t)r) * (size_t)n_dim + n0;
                reinterpret_cast<float4*>(splitk_partials + off)[lane] =
                    make_float4(sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3]);
            } else {
                es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
                es_store_128_half_warp(Y + (size_t)r * n_dim + n0, outv, lane);
            }
        }
        if (r + 1 < rows) {
            __syncthreads();
        }
    }
    if (use_splitk && (threadIdx.x >> 5) == 0 && splitk_done != nullptr) {
        wide_mr_splitk_finalize_warp0(
            svh, Y, rows, n_dim, n0, num_sk, splitk_partials, splitk_done);
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int MAX_ROWS>
static cudaError_t launch_exl3_fast_wide_mr_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_mr_kernel<bits, 0, MAX_ROWS>, grid, block, 0, stream,
                X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_mr_kernel<bits, 1, MAX_ROWS>, grid, block, 0, stream,
                X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_mr_kernel<bits, 2, MAX_ROWS>, grid, block, 0, stream,
                X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits>
static cudaError_t launch_exl3_fast_wide_nt8_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_nt8_kernel<bits, 0>, grid, block, 0, stream,
                X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials, splitk_done);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_nt8_kernel<bits, 1>, grid, block, 0, stream,
                X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials, splitk_done);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_nt8_kernel<bits, 2>, grid, block, 0, stream,
                X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials, splitk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits, int NT>
static cudaError_t launch_exl3_fast_wide_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t k_dim, int32_t n_dim, int32_t cb, float* splitk_partials = nullptr)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_kernel<bits, 0, 8, NT>, grid, block, 0, stream,
                X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_kernel<bits, 1, 8, NT>, grid, block, 0, stream,
                X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_kernel<bits, 2, 8, NT>, grid, block, 0, stream,
                X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials);
        default:
            return cudaErrorInvalidValue;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define ES_WIDE_MMA_NT8_MIN_BLOCKS(bits, cb, HAS_SUH, R8) \
    ((HAS_SUH) ? (((bits) == 6 && (cb) == 2) ? 2 : 3) : (((R8) && (bits) != 4) ? 5 : 4))
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define ES_WIDE_MMA_NT8_MIN_BLOCKS(bits, cb, HAS_SUH, R8) \
    ((HAS_SUH) \
         ? 3 \
         : (((R8) && (bits) != 4 && (bits) != 5) \
                ? 5 \
                : ((!(R8) && (bits) == 3 && (cb) == 0) ? 3 : 4)))
#else
#define ES_WIDE_MMA_NT8_MIN_BLOCKS(bits, cb, HAS_SUH, R8) \
    ((HAS_SUH) ? 3 : (((R8) && (bits) != 4) ? 5 : 4))
#endif

template <int bits, int cb, bool HAS_SUH, bool R8 = false>
__global__ __launch_bounds__(128, ES_WIDE_MMA_NT8_MIN_BLOCKS(bits, cb, HAS_SUH, R8))
void exl3_gemv_mma_nt8_kernel(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    const half* __restrict__ suh, const half* __restrict__ svh, half* __restrict__ Y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done)
{
    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    constexpr int k_shift = HAS_SUH ? 7 : 6;
    wide_compute_k_range(k_dim, k_shift, splitk_partials != nullptr, k_start, k_end);

    const int nt_base = (int)blockIdx.x * 8;
    const int n0 = nt_base * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int ntiles = n_dim >> 4;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && nt_base + 8 <= ntiles &&
            (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
            const uint64_t l2_pol = es_evict_first_policy();
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, l2_pol);
            if constexpr (bits >= 4) {
                pf_tag ^= wide_pdl_prefetch_u4(bp0 + 128 + lane * 4, l2_pol);
            } else if (lane < 16) {
                pf_tag ^= wide_pdl_prefetch_u4(bp0 + 128 + lane * 4, l2_pol);
            }
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    const half* suh_arg = HAS_SUH ? suh : nullptr;
    if constexpr (R8 && !HAS_SUH) {
        float acc[8][2][2];
        exl3_mma_nt8_compute_r8<bits, cb>(
            X, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
        const size_t col_base = (size_t)n0;
        exl3_mma_nt8_epilogue_r8(
            acc, sh, sh_last, 0, rows, rows, n0, svh,
            splitk_partials, splitk_done, (int)blockIdx.x, (size_t)n_dim, col_base,
            [&](int row, es_half4 outv, int lane) {
                es_store_128_half_warp(Y + (size_t)row * n_dim + n0, outv, lane);
            });
    } else {
        for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
            const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
            float acc[8][2][4];
            exl3_mma_nt8_compute<bits, cb>(
                X + (size_t)m0 * k_dim, B32, suh_arg, cur_rows, k_dim, n_dim, nt_base,
                sh, acc, k_start, k_end);
            const size_t col_base = (size_t)n0;
            const int done_idx = pass * (int)gridDim.x + (int)blockIdx.x;
            exl3_mma_nt8_epilogue(
                acc, sh, sh_last, m0, cur_rows, rows, n0, svh,
                splitk_partials, splitk_done, done_idx, (size_t)n_dim, col_base,
                [&](int row, es_half4 outv, int lane) {
                    es_store_128_half_warp(Y + (size_t)row * n_dim + n0, outv, lane);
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

template <int bits, bool HAS_SUH, bool R8 = false>
static cudaError_t launch_exl3_mma_nt8_suh(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_kernel<bits, 0, HAS_SUH, R8>, grid, block, 0, stream,
                X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_kernel<bits, 1, HAS_SUH, R8>, grid, block, 0, stream,
                X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_kernel<bits, 2, HAS_SUH, R8>, grid, block, 0, stream,
                X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits>
static cudaError_t launch_exl3_mma_nt8_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    if (suh == nullptr) {
        if (rows <= 8) {
            return launch_exl3_mma_nt8_suh<bits, false, true>(
                grid, block, stream, X, B32, nullptr, svh, Y,
                rows, k_dim, n_dim, cb, splitk_partials, splitk_done);
        }
        return launch_exl3_mma_nt8_suh<bits, false, false>(
            grid, block, stream, X, B32, nullptr, svh, Y,
            rows, k_dim, n_dim, cb, splitk_partials, splitk_done);
    }
    return launch_exl3_mma_nt8_suh<bits, true>(
        grid, block, stream, X, B32, suh, svh, Y,
        rows, k_dim, n_dim, cb, splitk_partials, splitk_done);
}

}  // namespace

namespace es_internal {

cudaError_t launch_exl3_fast_wide_cb(
    int32_t bits, int32_t nt, dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t k_dim, int32_t n_dim, int32_t cb)
{
    if (nt == 8) {
        // Zero-atomic N-split wave-fill when svh == nullptr (no 128-col FWHT required).
        if (grid.y > 1 && svh == nullptr && (bits == 4 || bits == 5)) {
            if (grid.y >= 4) {
                dim3 nsplit_grid(grid.x * 4u, 1u, 1u);
                if (bits == 4) {
                    return ::launch_exl3_fast_wide_cb<4, 2>(
                        nsplit_grid, block, stream, X, B32, suh, nullptr, Y,
                        k_dim, n_dim, cb);
                }
                return ::launch_exl3_fast_wide_cb<5, 2>(
                    nsplit_grid, block, stream, X, B32, suh, nullptr, Y,
                    k_dim, n_dim, cb);
            }
            dim3 nsplit_grid(grid.x * 2u, 1u, 1u);
            if (bits == 4) {
                return ::launch_exl3_fast_wide_cb<4, 4>(
                    nsplit_grid, block, stream, X, B32, suh, nullptr, Y,
                    k_dim, n_dim, cb);
            }
            return ::launch_exl3_fast_wide_cb<5, 4>(
                nsplit_grid, block, stream, X, B32, suh, nullptr, Y,
                k_dim, n_dim, cb);
        }
        float* sk_buf = nullptr;
        int32_t* sk_done = nullptr;
        if (grid.y > 1) {
            if (grid.x > (unsigned)WIDE_SPLITK_DONE_CAP ||
                (size_t)grid.y * (size_t)n_dim > WIDE_SPLITK_BUF_CAP ||
                !get_wide_splitk_ptrs(stream, &sk_buf, &sk_done) ||
                !sk_buf || !sk_done) {
                grid.y = 1;
                sk_buf = nullptr;
                sk_done = nullptr;
            }
        }
        switch (bits) {
            case 3:
                return ::launch_exl3_fast_wide_nt8_inst<3>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    k_dim, n_dim, cb, sk_buf, sk_done);
            case 4:
                return ::launch_exl3_fast_wide_nt8_inst<4>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    k_dim, n_dim, cb, sk_buf, sk_done);
            case 5:
                return ::launch_exl3_fast_wide_nt8_inst<5>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    k_dim, n_dim, cb, sk_buf, sk_done);
            case 6:
                return ::launch_exl3_fast_wide_nt8_inst<6>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    k_dim, n_dim, cb, sk_buf, sk_done);
            case 8:
                return ::launch_exl3_fast_wide_nt8_inst<8>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    k_dim, n_dim, cb, sk_buf, sk_done);
            default:
                return cudaErrorInvalidValue;
        }
    }
    if (nt == 4) {
        switch (bits) {
            case 4:
                return ::launch_exl3_fast_wide_cb<4, 4>(
                    grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb);
            case 5:
                return ::launch_exl3_fast_wide_cb<5, 4>(
                    grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb);
            default:
                return cudaErrorInvalidValue;
        }
    }
    if (nt == 2) {
        float* sk_buf = nullptr;
        int32_t* sk_done = nullptr;
        if (grid.y > 1) {
            if (grid.y > 4 ||
                (size_t)grid.y * (size_t)n_dim > WIDE_SPLITK_BUF_CAP ||
                !get_wide_splitk_ptrs(stream, &sk_buf, &sk_done) ||
                !sk_buf) {
                return cudaErrorInvalidValue;
            }
        }
        cudaError_t err = cudaErrorInvalidValue;
        switch (bits) {
            case 3:
                err = ::launch_exl3_fast_wide_cb<3, 2>(
                    grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb, sk_buf);
                break;
            case 4:
                err = ::launch_exl3_fast_wide_cb<4, 2>(
                    grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb, sk_buf);
                break;
            case 5:
                err = ::launch_exl3_fast_wide_cb<5, 2>(
                    grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb, sk_buf);
                break;
            default:
                return cudaErrorInvalidValue;
        }
        if (err != cudaSuccess || !sk_buf) {
            return err;
        }
        dim3 fin_grid((unsigned)((n_dim + 127) / 128), 1u, 1u);
        switch (grid.y) {
            case 2:
                return launch_kernel_pdl(
                    exl3_splitk_finalize_svh_kernel<2>,
                    fin_grid, dim3(32, 1, 1), 0, stream, sk_buf, svh, Y, n_dim);
            case 3:
                return launch_kernel_pdl(
                    exl3_splitk_finalize_svh_kernel<3>,
                    fin_grid, dim3(32, 1, 1), 0, stream, sk_buf, svh, Y, n_dim);
            case 4:
                return launch_kernel_pdl(
                    exl3_splitk_finalize_svh_kernel<4>,
                    fin_grid, dim3(32, 1, 1), 0, stream, sk_buf, svh, Y, n_dim);
            default:
                return cudaErrorInvalidValue;
        }
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_exl3_fast_wide_mr_cb(
    int32_t bits, int32_t max_rows, dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb)
{
    float* sk_buf = nullptr;
    int32_t* sk_done = nullptr;
    if (grid.y > 1) {
        if (grid.x > (unsigned)WIDE_SPLITK_DONE_CAP ||
            (size_t)grid.y * (size_t)rows * (size_t)n_dim > WIDE_SPLITK_BUF_CAP ||
            !get_wide_splitk_ptrs(stream, &sk_buf, &sk_done) ||
            !sk_buf || !sk_done) {
            grid.y = 1;
            sk_buf = nullptr;
            sk_done = nullptr;
        }
    }
    if (max_rows <= 4) {
        switch (bits) {
            case 3:
                return ::launch_exl3_fast_wide_mr_inst<3, 4>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 4:
                return ::launch_exl3_fast_wide_mr_inst<4, 4>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 5:
                return ::launch_exl3_fast_wide_mr_inst<5, 4>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 6:
                return ::launch_exl3_fast_wide_mr_inst<6, 4>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 8:
                return ::launch_exl3_fast_wide_mr_inst<8, 4>(
                    grid, block, stream, X, B32, suh, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            default:
                return cudaErrorInvalidValue;
        }
    }
    switch (bits) {
        case 3:
            return ::launch_exl3_fast_wide_mr_inst<3, 8>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 4:
            return ::launch_exl3_fast_wide_mr_inst<4, 8>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 5:
            return ::launch_exl3_fast_wide_mr_inst<5, 8>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 6:
            return ::launch_exl3_fast_wide_mr_inst<6, 8>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 8:
            return ::launch_exl3_fast_wide_mr_inst<8, 8>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

cudaError_t launch_exl3_splitk_finalize_svh(
    dim3 grid, dim3 block, cudaStream_t stream,
    const float* partials, const half* svh, half* Y, int32_t n_dim)
{
    return launch_kernel_pdl(
        exl3_splitk_finalize_svh_kernel<EXL3_SPLITK_MAX>,
        grid, block, 0, stream, partials, svh, Y, n_dim);
}

cudaError_t launch_exl3_mma_had_cb(
    int32_t bits, dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb)
{
    float* sk_buf = nullptr;
    int32_t* sk_done = nullptr;
    if (grid.y > 1) {
        const size_t num_passes = (size_t)((rows + 15) / 16);
        sk_buf = get_mma_splitk_buf(stream);
        sk_done = get_mma_splitk_done(stream);
        if (num_passes * (size_t)grid.x > (size_t)MMA_SPLITK_DONE_CAP ||
            (size_t)grid.y * (size_t)rows * (size_t)n_dim > MMA_SPLITK_BUF_CAP ||
            !sk_buf || !sk_done) {
            grid.y = 1;
            sk_buf = nullptr;
            sk_done = nullptr;
        }
    }
    if (rows >= 2 && rows <= 3 && suh == nullptr && n_dim < 2048) {
        switch (bits) {
            case 3:
                return launch_exl3_l1_mr_nt8_inst<3, 4>(
                    grid, block, stream, X, B32, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 4:
                return launch_exl3_l1_mr_nt8_inst<4, 4>(
                    grid, block, stream, X, B32, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 5:
                return launch_exl3_l1_mr_nt8_inst<5, 4>(
                    grid, block, stream, X, B32, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 6:
                return launch_exl3_l1_mr_nt8_inst<6, 4>(
                    grid, block, stream, X, B32, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 8:
                return launch_exl3_l1_mr_nt8_inst<8, 4>(
                    grid, block, stream, X, B32, svh, Y,
                    rows, k_dim, n_dim, cb, sk_buf, sk_done);
            default:
                return cudaErrorInvalidValue;
        }
    }
    switch (bits) {
        case 3:
            return ::launch_exl3_mma_nt8_inst<3>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 4:
            return ::launch_exl3_mma_nt8_inst<4>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 5:
            return ::launch_exl3_mma_nt8_inst<5>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 6:
            return ::launch_exl3_mma_nt8_inst<6>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 8:
            return ::launch_exl3_mma_nt8_inst<8>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, n_dim, cb, sk_buf, sk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

cudaError_t launch_exl3_mma_had_banded_cb(
    int32_t bits, dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t full_n_dim,
    int32_t band0_end, int32_t band1_start, int32_t band1_end, int32_t cb)
{
    switch (bits) {
        case 3:
            return launch_exl3_mma_nt8_banded_inst<3>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, cb);
        case 4:
            return launch_exl3_mma_nt8_banded_inst<4>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, cb);
        case 5:
            return launch_exl3_mma_nt8_banded_inst<5>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, cb);
        case 6:
            return launch_exl3_mma_nt8_banded_inst<6>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, cb);
        case 8:
            return launch_exl3_mma_nt8_banded_inst<8>(
                grid, block, stream, X, B32, suh, svh, Y,
                rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, cb);
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace es_internal
