#pragma once
#include "gemv/dense_nvfp4/gemv_common.cuh"

namespace {

// FP32ACC selects the accumulation domain: false (legacy bands rows<=1/<=4)
// packs per-thread partials into half2 HFMA2 chains flushed to fp32 every PF
// tiles; true keeps full-precision fp32 FFMA chains, matching the fp32
// accumulation domain of the tensor-core path so near-tie argmax outcomes on
// knife-edge prompts agree with it (the half2 packing otherwise re-rounds
// partial sums and can flip such an argmax on its own).
template <int bits, int cb, int WK, int ROWS, int PF = 4, bool FP32ACC = false>
__global__ __launch_bounds__(WK * 32, (WK == 8 && ROWS <= 2 && bits <= 7) ? 4 : ((WK == 8) ? 2 : 1))
void exl3_gemv_fast_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    half* __restrict__ Y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    float* __restrict__ splitk_out)
{
    constexpr int TILE_U32 = 8 * bits;
    constexpr int CHUNK_K = (ROWS <= 4) ? 2048 : ((ROWS <= 8) ? 1024 : 512);
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x;
    const int ntiles = n_dim >> 4;
    const int kl = lane & 3;

    int k_start = 0;
    int k_end = k_dim;
    if (splitk_out != nullptr) {
        int sk = (int)blockIdx.y;
        int num_sk = (int)gridDim.y;
        int total_h128 = k_dim >> 7;
        int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

    __shared__ half2 sh_x[ROWS][CHUNK_K / 2];
    __shared__ float sh_red[WK][ROWS][16];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 5 ? WK : 1][bits > 5 ? 64 : 1];

    float acc0[ROWS] = {};
    float acc1[ROWS] = {};

    // Prefetch first 2 K-tiles of static read-only weights before PDL wait so
    // initial DRAM latency overlaps with the upstream kernel's epilogue (0 data
    // hazard: weights are immutable; activations X are only read after PDL wait).
    const size_t slice_stride = (size_t)ntiles * TILE_U32;
    const int first_chunk_len = (k_end - k_start > CHUNK_K) ? CHUNK_K : (k_end - k_start);
    const int first_my_kt = ((first_chunk_len >> 4) - warp + WK - 1) / WK;
    const bool has_first_tile = (k_start < k_end) && (first_my_kt > 0);
    const uint32_t* first_bp = B32 + ((size_t)((k_start >> 4) + warp) * ntiles + nt) * TILE_U32 + lane;
    uint32_t pre_w0 = 0u;
    [[maybe_unused]] uint32_t pre_w0_d1 = 0u;
    [[maybe_unused]] uint32_t pre_w1 = 0u;
    if (has_first_tile) {
        if constexpr (bits <= 4) {
            if constexpr (TILE_U32 < 32) {
                pre_w0 = (lane < TILE_U32) ? __ldcs(first_bp) : 0u;
                if (first_my_kt > 1) {
                    pre_w0_d1 = (lane < TILE_U32) ? __ldcs(first_bp + (size_t)WK * slice_stride) : 0u;
                }
            } else {
                pre_w0 = __ldcs(first_bp);
                if (first_my_kt > 1) {
                    pre_w0_d1 = __ldcs(first_bp + (size_t)WK * slice_stride);
                }
            }
        } else if constexpr (bits == 5) {
            const uint32_t* tp0 = first_bp - lane;
            pre_w0 = __ldcs(tp0 + lane);
            pre_w1 = (lane < 8) ? __ldcs(tp0 + 32 + lane) : 0u;
        } else {
            const uint32_t* tp0 = first_bp - lane;
            pre_w0 = __ldcs(tp0 + lane);
            pre_w1 = (lane + 32 < TILE_U32) ? __ldcs(tp0 + lane + 32) : 0u;
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
        int chunk_len = k_end - k0;
        if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

        if (suh) {
            int num_h128 = chunk_len >> 7;
            for (int idx = warp; idx < rows * num_h128; idx += WK) {
                int r = idx / num_h128;
                int hb = idx % num_h128;
                int koff = k0 + hb * 128;
                es_half4 v = ((const es_half4*)(X + (size_t)r * k_dim + koff))[lane];
                es_half4 s = ((const es_half4*)(suh + koff))[lane];
                v.x = __hmul2(v.x, s.x);
                v.y = __hmul2(v.y, s.y);
                float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
                float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
                float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                ((es_half4*)(&sh_x[r][hb * 64]))[lane] = v;
            }
        } else {
            int chunk_h2 = chunk_len >> 1;
            const half2* x2 = reinterpret_cast<const half2*>(X + k0);
            int k_h2_stride = k_dim >> 1;
            for (int idx = threadIdx.x; idx < rows * chunk_h2; idx += WK * 32) {
                int r = idx / chunk_h2;
                int c = idx % chunk_h2;
                sh_x[r][c] = x2[(size_t)r * k_h2_stride + c];
            }
        }
        __syncthreads();

        const int kt_base = k0 >> 4;
        const int chunk_kt = chunk_len >> 4;
        const int my_kt = (chunk_kt - warp + WK - 1) / WK;
        const uint32_t* bp = B32 + ((size_t)(kt_base + warp) * ntiles + nt) * TILE_U32 + lane;

        if constexpr (bits <= 4) {
            auto ld_b = [&](int step) -> uint32_t {
                if constexpr (TILE_U32 < 32) {
                    return lane < TILE_U32 ? __ldcs(bp + (size_t)step * WK * slice_stride) : 0u;
                } else {
                    return __ldcs(bp + (size_t)step * WK * slice_stride);
                }
            };
            uint32_t pf[PF];
            #pragma unroll
            for (int d = 0; d < PF; ++d) {
                if (d == 0 && k0 == k_start && my_kt > 0) {
                    pf[0] = pre_w0;
                } else if (d == 1 && k0 == k_start && my_kt > 1) {
                    pf[1] = pre_w0_d1;
                } else if (d < my_kt) {
                    pf[d] = ld_b(d);
                }
            }
            const half2 hzero = __half2half2(__ushort_as_half(0));
            [[maybe_unused]] half2 hacc0[ROWS], hacc1[ROWS];
            if constexpr (!FP32ACC) {
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    hacc0[r] = hzero;
                    hacc1[r] = hzero;
                }
            }
            for (int ib = 0; ib < my_kt; ib += PF) {
                #pragma unroll
                for (int d = 0; d < PF; ++d) {
                    int i = ib + d;
                    if (i >= my_kt) break;
                    uint32_t wl = pf[d];
                    if (i + PF < my_kt) pf[d] = ld_b(i + PF);
                    int tk = warp + i * WK;
                    half2 f0[2], f1[2];
                    es_dq_shfl<bits, cb>(wl, lane, f0, f1);
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        if (ROWS == 1 || r < rows) {
                            half2 a0 = sh_x[r][tk * 8 + kl];
                            half2 a1 = sh_x[r][tk * 8 + kl + 4];
                            if constexpr (FP32ACC) {
                                float2 a0f = __half22float2(a0), a1f = __half22float2(a1);
                                float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                                float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                                acc0[r] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[r]))));
                                acc1[r] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[r]))));
                            } else {
                                hacc0[r] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[r]));
                                hacc1[r] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[r]));
                            }
                        }
                    }
                }
                if constexpr (!FP32ACC) {
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        if (ROWS == 1 || r < rows) {
                            float2 fz0 = __half22float2(hacc0[r]);
                            float2 fz1 = __half22float2(hacc1[r]);
                            acc0[r] += fz0.x + fz0.y;
                            acc1[r] += fz1.x + fz1.y;
                            hacc0[r] = hzero;
                            hacc1[r] = hzero;
                        }
                    }
                }
            }
        } else if constexpr (bits == 5) {
            if (my_kt > 0) {
                uint32_t cur_lo, cur_hi;
                if (k0 == k_start) {
                    cur_lo = pre_w0;
                    cur_hi = pre_w1;
                } else {
                    const uint32_t* tp0 = bp - lane;
                    cur_lo = __ldcs(tp0 + lane);
                    cur_hi = (lane < 8) ? __ldcs(tp0 + 32 + lane) : 0u;
                }
                const half2 hzero = __half2half2(__ushort_as_half(0));
                [[maybe_unused]] half2 hacc0[ROWS], hacc1[ROWS];
                if constexpr (!FP32ACC) {
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        hacc0[r] = hzero;
                        hacc1[r] = hzero;
                    }
                }
                #pragma unroll 1
                for (int i = 0; i < my_kt; ++i) {
                    uint32_t nxt_lo = 0u, nxt_hi = 0u;
                    if (i + 1 < my_kt) {
                        const uint32_t* tpn = bp + (size_t)(i + 1) * WK * slice_stride - lane;
                        nxt_lo = __ldcs(tpn + lane);
                        if (lane < 8) {
                            nxt_hi = __ldcs(tpn + 32 + lane);
                        }
                    }
                    half2 f0[2], f1[2];
                    es_dq5_shfl<cb>(cur_lo, cur_hi, lane, f0, f1);
                    cur_lo = nxt_lo;
                    cur_hi = nxt_hi;
                    int tk = warp + i * WK;
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        if (ROWS == 1 || r < rows) {
                            half2 a0 = sh_x[r][tk * 8 + kl];
                            half2 a1 = sh_x[r][tk * 8 + kl + 4];
                            if constexpr (FP32ACC) {
                                float2 a0f = __half22float2(a0), a1f = __half22float2(a1);
                                float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                                float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                                acc0[r] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[r]))));
                                acc1[r] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[r]))));
                            } else {
                                hacc0[r] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[r]));
                                hacc1[r] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[r]));
                            }
                        }
                    }
                    if constexpr (!FP32ACC) {
                        if (((i + 1) & (PF - 1)) == 0 || i + 1 == my_kt) {
                            #pragma unroll
                            for (int r = 0; r < ROWS; ++r) {
                                if (ROWS == 1 || r < rows) {
                                    float2 fz0 = __half22float2(hacc0[r]);
                                    float2 fz1 = __half22float2(hacc1[r]);
                                    acc0[r] += fz0.x + fz0.y;
                                    acc1[r] += fz1.x + fz1.y;
                                    hacc0[r] = hzero;
                                    hacc1[r] = hzero;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (my_kt > 0) {
                uint32_t cur_lo, cur_hi;
                if (k0 == k_start) {
                    cur_lo = pre_w0;
                    cur_hi = pre_w1;
                } else {
                    const uint32_t* tp0 = bp - lane;
                    cur_lo = __ldcs(tp0 + lane);
                    cur_hi = (lane + 32 < TILE_U32) ? __ldcs(tp0 + lane + 32) : 0u;
                }
                const half2 hzero = __half2half2(__ushort_as_half(0));
                [[maybe_unused]] half2 hacc0[ROWS], hacc1[ROWS];
                if constexpr (!FP32ACC) {
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        hacc0[r] = hzero;
                        hacc1[r] = hzero;
                    }
                }
                #pragma unroll 1
                for (int i = 0; i < my_kt; ++i) {
                    uint32_t nxt_lo = 0u, nxt_hi = 0u;
                    if (i + 1 < my_kt) {
                        const uint32_t* tpn = bp + (size_t)(i + 1) * WK * slice_stride - lane;
                        nxt_lo = __ldcs(tpn + lane);
                        if (lane + 32 < TILE_U32) {
                            nxt_hi = __ldcs(tpn + lane + 32);
                        }
                    }
                    sh_tile[warp][lane] = cur_lo;
                    if (lane + 32 < TILE_U32) {
                        sh_tile[warp][lane + 32] = cur_hi;
                    }
                    __syncwarp();
                    half2 f0[2], f1[2];
                    es_dq_dispatch<bits, cb>(sh_tile[warp], lane << 3, f0, f1);
                    __syncwarp();
                    cur_lo = nxt_lo;
                    cur_hi = nxt_hi;
                    int tk = warp + i * WK;
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        if (ROWS == 1 || r < rows) {
                            half2 a0 = sh_x[r][tk * 8 + kl];
                            half2 a1 = sh_x[r][tk * 8 + kl + 4];
                            if constexpr (FP32ACC) {
                                float2 a0f = __half22float2(a0), a1f = __half22float2(a1);
                                float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                                float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                                acc0[r] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[r]))));
                                acc1[r] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[r]))));
                            } else {
                                hacc0[r] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[r]));
                                hacc1[r] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[r]));
                            }
                        }
                    }
                    if constexpr (!FP32ACC) {
                        if (((i + 1) & (PF - 1)) == 0 || i + 1 == my_kt) {
                            #pragma unroll
                            for (int r = 0; r < ROWS; ++r) {
                                if (ROWS == 1 || r < rows) {
                                    float2 fz0 = __half22float2(hacc0[r]);
                                    float2 fz1 = __half22float2(hacc1[r]);
                                    acc0[r] += fz0.x + fz0.y;
                                    acc1[r] += fz1.x + fz1.y;
                                    hacc0[r] = hzero;
                                    hacc1[r] = hzero;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (k0 + CHUNK_K < k_end) __syncthreads();
    }

    const int col_in_tile = lane >> 2;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (ROWS == 1 || r < rows) {
            float s0 = acc0[r], s1 = acc1[r];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if (kl == 0) {
                sh_red[warp][r][col_in_tile] = s0;
                sh_red[warp][r][col_in_tile + 8] = s1;
            }
        }
    }
    __syncthreads();

    const int total_out = rows * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += WK * 32) {
        int r = idx >> 4;
        int c = idx & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            sum += sh_red[w][r][c];
        }
        if (splitk_out != nullptr) {
            splitk_out[((size_t)r * (size_t)gridDim.y + (size_t)blockIdx.y) * (size_t)n_dim + nt * 16 + c] = sum;
        } else {
            Y[(size_t)r * n_dim + nt * 16 + c] = __float2half_rn(sum);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int bits, int WK, int ROWS, bool FP32ACC = false>
static cudaError_t launch_exl3_fast_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_out = nullptr)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_kernel<bits, 0, WK, ROWS, 4, FP32ACC>,
                grid, block, 0, stream, X, B32, suh, Y, rows, k_dim, n_dim, splitk_out);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_kernel<bits, 1, WK, ROWS, 4, FP32ACC>,
                grid, block, 0, stream, X, B32, suh, Y, rows, k_dim, n_dim, splitk_out);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_kernel<bits, 2, WK, ROWS, 4, FP32ACC>,
                grid, block, 0, stream, X, B32, suh, Y, rows, k_dim, n_dim, splitk_out);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int WK, int ROWS, bool FP32ACC = false>
static cudaError_t launch_exl3_fast_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    float* splitk_out = nullptr)
{
    switch (bits) {
        case 1: return launch_exl3_fast_cb<1, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb, splitk_out);
        case 2: return launch_exl3_fast_cb<2, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb, splitk_out);
        case 3: return launch_exl3_fast_cb<3, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb, splitk_out);
        case 4: return launch_exl3_fast_cb<4, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb, splitk_out);
        case 5: return launch_exl3_fast_cb<5, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb, splitk_out);
        case 6: return launch_exl3_fast_cb<6, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb, splitk_out);
        case 7: return launch_exl3_fast_cb<7, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb, splitk_out);
        case 8: return launch_exl3_fast_cb<8, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb, splitk_out);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace
