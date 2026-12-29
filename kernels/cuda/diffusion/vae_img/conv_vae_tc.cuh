// Direct BF16 TensorCore implicit-GEMM 3x3 stride-1 pad-1 convolution kernel
// with 2-stage cp.async.cg.shared.global double-buffering for input halo tiles,
// vectorized weight loading, odd-width tail safety, and fused bias + optional SiLU.
#pragma once

#include "diffusion/attn_dit/diffusion_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace es_conv_tc {

__device__ __forceinline__ uint32_t cvtc_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cvtc_cp_async16(void* sm, const void* gm, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;\n"
                 :: "r"(cvtc_smem(sm)), "l"(gm), "r"(src_bytes));
#else
    *reinterpret_cast<uint4*>(sm) =
        (src_bytes == 16) ? *reinterpret_cast<const uint4*>(gm) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cvtc_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cvtc_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint32_t cvtc_pack_bf162(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <int TILE_H, bool APPLY_SILU>
__global__ __launch_bounds__(256, 2) void conv2d_3x3_s1p1_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int32_t c_in,
    int32_t h_in,
    int32_t w_in,
    int32_t c_out,
    int32_t tiles_w)
{
    constexpr int BLOCK_OC = 64;
    constexpr int H_HALVES = TILE_H / 4;
    constexpr int TILE_W = 32;
    constexpr int HALO_H = TILE_H + 2;
    constexpr int IC_TILE = 16;
    constexpr int K_PAD = 18;
    constexpr int NUM_THREADS = 256;

    // Total static SMEM (TILE_H=8): 20 KiB + 1.25 KiB + 20.25 KiB = 41.5 KiB <= 48 KiB.
    __shared__ __align__(16) uint16_t sh_x[2][IC_TILE][HALO_H][TILE_W];
    __shared__ __align__(16) uint16_t sh_h[2][IC_TILE][HALO_H][2];
    __shared__ __align__(16) __nv_bfloat16 sh_w[9][BLOCK_OC][K_PAD];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int warp_oc = (warp >> 2) * 32;
    const int oh_base = warp & 3;

    const int ty_blk = blockIdx.x / tiles_w;
    const int tx_blk = blockIdx.x - ty_blk * tiles_w;
    const int oc0 = blockIdx.y * BLOCK_OC;
    const int n_idx = blockIdx.z;
    const int oh0 = ty_blk * TILE_H;
    const int ow0 = tx_blk * TILE_W;
    const int64_t hw = static_cast<int64_t>(h_in) * w_in;
    const __nv_bfloat16* x_n = x + static_cast<int64_t>(n_idx) * c_in * hw;
    const __nv_bfloat16 bf0 = __float2bfloat16_rn(0.0f);

    float acc[H_HALVES][2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int oc_a = oc0 + warp_oc + m * 16 + gid;
        const int oc_b = oc_a + 8;
        const float ba = (bias && oc_a < c_out) ? __bfloat162float(bias[oc_a]) : 0.0f;
        const float bb = (bias && oc_b < c_out) ? __bfloat162float(bias[oc_b]) : 0.0f;
        #pragma unroll
        for (int hh = 0; hh < H_HALVES; ++hh) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[hh][m][n][0] = ba;
                acc[hh][m][n][1] = ba;
                acc[hh][m][n][2] = bb;
                acc[hh][m][n][3] = bb;
            }
        }
    }

    // Issue helper: stage 2-stage cp.async for interior [IC_TILE][HALO_H][32]
    // and load 1-element left/right halo columns.
    const int lx_gx = (tid & 3) << 3;
    const int lx_ic = (tid >> 2) & 15;
    const int lx_sy0 = tid >> 6;
    const int h_side = tid & 1;
    const int h_ic = (tid >> 1) & 15;
    const int h_sy0 = tid >> 5;
    const bool full_w_interior = (ow0 + TILE_W <= w_in);

    auto issue_x_stage = [&](int stage, int ic0) {
        if (full_w_interior) {
            #pragma unroll
            for (int wv = 0; wv < H_HALVES + 1; ++wv) {
                const int sy = lx_sy0 + wv * 4;
                if (sy < HALO_H) {
                    const int ic = ic0 + lx_ic;
                    const int ih = oh0 - 1 + sy;
                    const int iw = ow0 + lx_gx;
                    const int valid = (ic < c_in && ih >= 0 && ih < h_in) ? 16 : 0;
                    const void* gm = x_n + static_cast<int64_t>(valid ? ic : 0) * hw
                                         + static_cast<int64_t>(valid ? ih : 0) * w_in
                                         + (valid ? iw : 0);
                    cvtc_cp_async16(&sh_x[stage][lx_ic][sy][lx_gx], gm, valid);
                }
            }
            cvtc_cp_commit();
        } else {
            #pragma unroll
            for (int wv = 0; wv < H_HALVES + 1; ++wv) {
                const int sy = lx_sy0 + wv * 4;
                if (sy < HALO_H) {
                    const int ic = ic0 + lx_ic;
                    const int ih = oh0 - 1 + sy;
                    const int iw = ow0 + lx_gx;
                    const uint16_t* xr = (ic < c_in && ih >= 0 && ih < h_in)
                        ? reinterpret_cast<const uint16_t*>(x_n + static_cast<int64_t>(ic) * hw + static_cast<int64_t>(ih) * w_in)
                        : nullptr;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        sh_x[stage][lx_ic][sy][lx_gx + k] = (xr && iw + k < w_in) ? xr[iw + k] : 0u;
                    }
                }
            }
        }
        #pragma unroll
        for (int wv = 0; wv < H_HALVES; ++wv) {
            const int h_sy = h_sy0 + wv * 8;
            if (h_sy < HALO_H) {
                const int ic = ic0 + h_ic;
                const int ih = oh0 - 1 + h_sy;
                const int iw = h_side ? (ow0 + TILE_W) : (ow0 - 1);
                sh_h[stage][h_ic][h_sy][h_side] =
                    (ic < c_in && ih >= 0 && ih < h_in && iw >= 0 && iw < w_in)
                        ? *reinterpret_cast<const uint16_t*>(
                              x_n + static_cast<int64_t>(ic) * hw + static_cast<int64_t>(ih) * w_in + iw)
                        : 0u;
            }
        }
    };

    const int num_ic_tiles = (c_in + IC_TILE - 1) / IC_TILE;
    const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) && ((c_in & 7) == 0);
    if (num_ic_tiles > 0) {
        issue_x_stage(0, 0);
    }

    for (int t = 0; t < num_ic_tiles; ++t) {
        const int cur = t & 1;
        const int ic0 = t * IC_TILE;
        if (t + 1 < num_ic_tiles) {
            issue_x_stage(cur ^ 1, (t + 1) * IC_TILE);
        }

        // Vectorized weight load: each (oc_i, ic_i) holds 9 BF16 filter taps.
        // When weight is 16B aligned and c_in % 8 == 0, load 16-byte chunks per oc row.
        if (w_aligned16 && ic0 + IC_TILE <= c_in) {
            const int oc_step = NUM_THREADS / 16;  // 16 rows/iter
            const int oc_base = tid >> 4;
            const int sub = tid & 15;
            #pragma unroll
            for (int ro = 0; ro < BLOCK_OC; ro += oc_step) {
                const int oc_i = oc_base + ro;
                const int oc = oc0 + oc_i;
                if (oc < c_out) {
                    const __nv_bfloat16* w_row = weight + (static_cast<int64_t>(oc) * c_in + ic0) * 9;
                    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
                    {
                        const uint4 u = wv[sub];
                        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
                        int ic_i = (sub == 0) ? 0 : ((sub <= 9) ? (sub - 1) : (sub - 2));
                        int tap = sub * 8 - ic_i * 9;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            sh_w[tap][oc_i][ic_i] = p[e];
                            if (++tap == 9) { tap = 0; ++ic_i; }
                        }
                    }
                    if (sub < 2) {
                        const uint4 u = wv[16 + sub];
                        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
                        int ic_i = 14 + sub;
                        int tap = 2 - sub;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            sh_w[tap][oc_i][ic_i] = p[e];
                            if (++tap == 9) { tap = 0; ++ic_i; }
                        }
                    }
                } else {
                    const int ic_i = sub;
                    #pragma unroll
                    for (int tap = 0; tap < 9; ++tap) sh_w[tap][oc_i][ic_i] = bf0;
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int pair = tid + p * NUM_THREADS;
                const int oc_i = pair >> 4;
                const int ic_i = pair & 15;
                const int oc = oc0 + oc_i;
                const int ic = ic0 + ic_i;
                if (oc < c_out && ic < c_in) {
                    const __nv_bfloat16* wp = weight + (static_cast<int64_t>(oc) * c_in + ic) * 9;
                    #pragma unroll
                    for (int tap = 0; tap < 9; ++tap) sh_w[tap][oc_i][ic_i] = wp[tap];
                } else {
                    #pragma unroll
                    for (int tap = 0; tap < 9; ++tap) sh_w[tap][oc_i][ic_i] = bf0;
                }
            }
        }

        if (full_w_interior) {
            if (t + 1 < num_ic_tiles) cvtc_cp_wait<1>();
            else cvtc_cp_wait<0>();
        }
        __syncthreads();

        auto load_x_tap = [&](int ic_i, int sy, int sxc) -> uint16_t {
            if (sxc == 0) return sh_h[cur][ic_i][sy][0];
            if (sxc == TILE_W + 1) return sh_h[cur][ic_i][sy][1];
            return sh_x[cur][ic_i][sy][sxc - 1];
        };

        const int kt = tig << 1;
        // Keep ky rolled (kx/hh/n/m remain unrolled) so REG <= 128 with zero spills (2 blocks/SM).
        #pragma unroll 1
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int tap = ky * 3 + kx;
                uint32_t a[2][4];
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int r0 = warp_oc + m * 16 + gid;
                    const int r1 = r0 + 8;
                    a[m][0] = *reinterpret_cast<const uint32_t*>(&sh_w[tap][r0][kt]);
                    a[m][1] = *reinterpret_cast<const uint32_t*>(&sh_w[tap][r1][kt]);
                    a[m][2] = *reinterpret_cast<const uint32_t*>(&sh_w[tap][r0][kt + 8]);
                    a[m][3] = *reinterpret_cast<const uint32_t*>(&sh_w[tap][r1][kt + 8]);
                }
                #pragma unroll
                for (int hh = 0; hh < H_HALVES; ++hh) {
                    const int sy = oh_base + hh * 4 + ky;
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int sxc = n * 8 + gid + kx;
                        const uint32_t b0 = cvtc_pack_bf162(load_x_tap(kt, sy, sxc), load_x_tap(kt + 1, sy, sxc));
                        const uint32_t b1 = cvtc_pack_bf162(load_x_tap(kt + 8, sy, sxc), load_x_tap(kt + 9, sy, sxc));
                        #pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(acc[hh][m][n][0]), "+f"(acc[hh][m][n][1]),
                                  "+f"(acc[hh][m][n][2]), "+f"(acc[hh][m][n][3])
                                : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                                  "r"(b0), "r"(b1));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int hh = 0; hh < H_HALVES; ++hh) {
        const int oh = oh0 + oh_base + hh * 4;
        if (oh < h_in) {
            const int64_t o_n = static_cast<int64_t>(n_idx) * c_out * hw + static_cast<int64_t>(oh) * w_in;
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int oc_a = oc0 + warp_oc + m * 16 + gid;
                const int oc_b = oc_a + 8;
                const bool va = (oc_a < c_out);
                const bool vb = (oc_b < c_out);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int ow = ow0 + n * 8 + (tig << 1);
                    float v0 = acc[hh][m][n][0], v1 = acc[hh][m][n][1];
                    float v2 = acc[hh][m][n][2], v3 = acc[hh][m][n][3];
                    if constexpr (APPLY_SILU) {
                        v0 = es_diff_internal::safe_fast_silu_f32(v0);
                        v1 = es_diff_internal::safe_fast_silu_f32(v1);
                        v2 = es_diff_internal::safe_fast_silu_f32(v2);
                        v3 = es_diff_internal::safe_fast_silu_f32(v3);
                    }
                    if (ow + 1 < w_in) {
                        if (va) {
                            *reinterpret_cast<uint32_t*>(out + o_n + static_cast<int64_t>(oc_a) * hw + ow) =
                                es_diff_internal::f2_to_bf162(make_float2(v0, v1));
                        }
                        if (vb) {
                            *reinterpret_cast<uint32_t*>(out + o_n + static_cast<int64_t>(oc_b) * hw + ow) =
                                es_diff_internal::f2_to_bf162(make_float2(v2, v3));
                        }
                    } else if (ow < w_in) {
                        if (va) out[o_n + static_cast<int64_t>(oc_a) * hw + ow] = __float2bfloat16_rn(v0);
                        if (vb) out[o_n + static_cast<int64_t>(oc_b) * hw + ow] = __float2bfloat16_rn(v2);
                    }
                }
            }
        }
    }
}

}  // namespace es_conv_tc
