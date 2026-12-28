// Compacted active-expert WMMA/MMA prefill kernels (W1, W2) for NemoChonk MXFP4 MoE.
#include "es_kernels/nemochonk.h"
#include "nc_moe_mxfp4_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

namespace {

using namespace es_nc_mxfp4;

// Compacted M=32, N=64, K=64 Active-Expert MXFP4 Tensor Core Prefill (W1)
template <bool SORTED_ACT>
__global__ void __launch_bounds__(128, 4)
nc_moe_mxfp4_w1_wmma_m64_f16_kernel(
    const half* __restrict__ latent_in_f16,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_rk,
    const int32_t* __restrict__ wl_eid,
    const int32_t* __restrict__ wl_tbase,
    const int32_t* __restrict__ wl_total,
    void* const* __restrict__ w1_w_ptrs,
    void* const* __restrict__ w1_sc_ptrs,
    half* __restrict__ out_act_f16,
    int32_t top_k,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale,
    float inv_clamp_scale,
    int32_t swap_grid)
{
    const int wl_idx = swap_grid ? (int)blockIdx.y : (int)blockIdx.x;
    if (wl_idx >= *wl_total) return;

    const int eid = wl_eid[wl_idx];
    const int t_base = wl_tbase[wl_idx];
    const int start = offsets[eid];
    const int end = offsets[eid + 1];
    const int count = end - start;
    const int tile_m = (count - t_base < 32) ? (count - t_base) : 32;
    if (tile_m <= 0) return;

    const int n_base = (swap_grid ? (int)blockIdx.x : (int)blockIdx.y) * 64;
    if (n_base >= moe_inter) return;

    const uint8_t* w_base = static_cast<const uint8_t*>(w1_w_ptrs[eid]);
    const uint8_t* sc_base = static_cast<const uint8_t*>(w1_sc_ptrs[eid]);
    if (!w_base || !sc_base) {
        for (int idx = threadIdx.x; idx < tile_m * 64; idx += 128) {
            const int m = idx >> 6;
            const int n_loc = idx & 63;
            const int n = n_base + n_loc;
            if (n < moe_inter) {
                const int64_t out_row = SORTED_ACT ? (int64_t)(start + t_base + m) : (int64_t)sorted_rk[start + t_base + m];
                out_act_f16[out_row * moe_inter + n] = __float2half_rn(0.0f);
            }
        }
        return;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kStages = 3;
    __shared__ alignas(16) half sh_a[kStages][32][64];
    __shared__ alignas(16) uint8_t sh_b[kStages][2][64][16];
    __shared__ alignas(16) float sh_sfb[kStages][2][64];
#else
    __shared__ union {
        struct {
            alignas(16) half x[32][64];
            alignas(16) half w[64][64];
        } sm;
        alignas(16) float out[32][64];
    } sh;
#endif
    __shared__ int32_t sh_rk[32];
    __shared__ int32_t sh_r[32];

    if (threadIdx.x < 32) {
        if (threadIdx.x < tile_m) {
            const int rk = sorted_rk[start + t_base + threadIdx.x];
            sh_rk[threadIdx.x] = rk;
            sh_r[threadIdx.x] = rk / top_k;
        } else {
            sh_rk[threadIdx.x] = 0;
            sh_r[threadIdx.x] = 0;
        }
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int num_groups = latent_dim >> 5;

    const int w_n_loc = threadIdx.x >> 1;
    const int w_g_loc = threadIdx.x & 1;
    const int w_n = n_base + w_n_loc;
    const uint4* w_lane_u4 = (w_n < moe_inter)
        ? reinterpret_cast<const uint4*>(w_base + (int64_t)w_n * (latent_dim >> 1))
        : nullptr;
    const uint8_t* sc_lane = (w_n < moe_inter)
        ? (sc_base + (int64_t)w_n * num_groups)
        : nullptr;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;
    const int warp_n = warp_id;  // 1x4 warp layout: each warp owns M=32, N=16
    const int rm0 = g_lane;
    const int rm1 = g_lane + 8;
    const uint32_t shft = (uint32_t)(t_lane * 8);
    const int a_row0 = lane & 15;
    const int a_row1 = 16 + a_row0;
    const int a_k_lane = lane >> 4;
    const int a_swz0 = a_row0 & 7;
    const int a_swz1 = a_row1 & 7;
    const int64_t x_row_stride = (int64_t)(num_groups << 5);

    const int i0_m = threadIdx.x >> 3;
    const int i0_k = threadIdx.x & 7;
    const int i1_m = (threadIdx.x + 128) >> 3;
    const int i1_k = i0_k;
    const int i0_k_swz = nc_mxfp4_swz_a_u4(i0_m, i0_k) << 3;
    const int i1_k_swz = nc_mxfp4_swz_a_u4(i1_m, i1_k) << 3;
    const bool i0_in_m = (i0_m < tile_m);
    const bool i1_in_m = (i1_m < tile_m);
    const half* i0_src_base = latent_in_f16 + (int64_t)sh_r[i0_m] * x_row_stride + (i0_k << 3);
    const half* i1_src_base = latent_in_f16 + (int64_t)sh_r[i1_m] * x_row_stride + (i1_k << 3);
    const uint4* w_safe_ptr = reinterpret_cast<const uint4*>(w_base);
    const bool aligned16 = ((((uintptr_t)latent_in_f16 | (uintptr_t)w_base) & 15u) == 0u);

    float c[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto compute_stage = [&](int st, bool m16_only) {
        #pragma unroll
        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int k_base_u4 = g_loc << 2;
            uint32_t a0[2][4], a1[2][4];
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ku4 = k_base_u4 + (kh << 1) + a_k_lane;
                nc_mxfp4_ldmatrix_x4(
                    a0[kh][0], a0[kh][1], a0[kh][2], a0[kh][3],
                    nc_mxfp4_cvta_smem(&sh_a[st][a_row0][(ku4 ^ a_swz0) << 3]));
            }
            if (!m16_only) {
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ku4 = k_base_u4 + (kh << 1) + a_k_lane;
                    nc_mxfp4_ldmatrix_x4(
                        a1[kh][0], a1[kh][1], a1[kh][2], a1[kh][3],
                        nc_mxfp4_cvta_smem(&sh_a[st][a_row1][(ku4 ^ a_swz1) << 3]));
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int n_j = warp_n * 16 + ni * 8;
                const int rn = n_j + g_lane;
                const uint4 w_pack = *reinterpret_cast<const uint4*>(&sh_b[st][g_loc][rn][0]);
                const uint32_t b00 = nc_mxfp4_cvt_byte_shift(w_pack.x, shft);
                const uint32_t b01 = nc_mxfp4_cvt_byte_shift(w_pack.y, shft);
                const uint32_t b10 = nc_mxfp4_cvt_byte_shift(w_pack.z, shft);
                const uint32_t b11 = nc_mxfp4_cvt_byte_shift(w_pack.w, shft);
                const float2 sc = *reinterpret_cast<const float2*>(&sh_sfb[st][g_loc][n_j + t_lane * 2]);

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0[0][0]), "r"(a0[0][1]), "r"(a0[0][2]), "r"(a0[0][3]),
                      "r"(b00), "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0[1][0]), "r"(a0[1][1]), "r"(a0[1][2]), "r"(a0[1][3]),
                      "r"(b10), "r"(b11));
                c[0][ni][0] = fmaf(t0, sc.x, c[0][ni][0]);
                c[0][ni][1] = fmaf(t1, sc.y, c[0][ni][1]);
                c[0][ni][2] = fmaf(t2, sc.x, c[0][ni][2]);
                c[0][ni][3] = fmaf(t3, sc.y, c[0][ni][3]);

                if (!m16_only) {
                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                        : "r"(a1[0][0]), "r"(a1[0][1]), "r"(a1[0][2]), "r"(a1[0][3]),
                          "r"(b00), "r"(b01));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                        : "r"(a1[1][0]), "r"(a1[1][1]), "r"(a1[1][2]), "r"(a1[1][3]),
                          "r"(b10), "r"(b11));
                    c[1][ni][0] = fmaf(u0, sc.x, c[1][ni][0]);
                    c[1][ni][1] = fmaf(u1, sc.y, c[1][ni][1]);
                    c[1][ni][2] = fmaf(u2, sc.x, c[1][ni][2]);
                    c[1][ni][3] = fmaf(u3, sc.y, c[1][ni][3]);
                }
            }
        }
    };

    const bool m16_only = (tile_m <= 16);
    const int num_tiles = (num_groups + 1) >> 1;
    if (aligned16 && num_tiles > 0) {
        const uint64_t w_policy = nc_mxfp4_l2_evict_first_policy();
        auto issue_async = [&](int st, int g_base) {
            const int k_base = g_base << 5;
            const bool k_ok = (i0_k < 4) || ((g_base + 1) < num_groups);
            const bool v0 = i0_in_m && k_ok;
            nc_mxfp4_cp_async_16_z(
                nc_mxfp4_cvta_smem(&sh_a[st][i0_m][i0_k_swz]),
                v0 ? (const void*)(i0_src_base + k_base) : (const void*)latent_in_f16,
                v0 ? 16 : 0);
            if (!m16_only) {
                const bool v1 = i1_in_m && k_ok;
                nc_mxfp4_cp_async_16_z(
                    nc_mxfp4_cvta_smem(&sh_a[st][i1_m][i1_k_swz]),
                    v1 ? (const void*)(i1_src_base + k_base) : (const void*)latent_in_f16,
                    v1 ? 16 : 0);
            }
            const int g = g_base + w_g_loc;
            const bool bv = (w_lane_u4 != nullptr) && (g < num_groups);
            nc_mxfp4_cp_async_16_z_evict(
                nc_mxfp4_cvta_smem(&sh_b[st][w_g_loc][w_n_loc][0]),
                bv ? (const void*)&w_lane_u4[g] : (const void*)w_safe_ptr,
                bv ? 16 : 0, w_policy);
        };

        // 3-stage race-free pipeline (1 __syncthreads() per K=64 tile).
        #pragma unroll
        for (int s = 0; s < kStages - 1; ++s) {
            if (s < num_tiles) {
                const int gb = s << 1;
                const int g_s = gb + w_g_loc;
                const uint8_t sc = (w_lane_u4 != nullptr && g_s < num_groups)
                    ? nc_mxfp4_ld_evict_first_u8(&sc_lane[g_s]) : 0u;
                issue_async(s, gb);
                nc_mxfp4_cp_async_commit();
                sh_sfb[s][w_g_loc][w_n_loc] = nc_ue8m0_to_f32(sc);
            }
        }
        if (num_tiles > 1) {
            nc_mxfp4_cp_async_wait<1>();
        } else {
            nc_mxfp4_cp_async_wait<0>();
        }
        __syncthreads();

        int cur = 0;
        int nxt = kStages - 1;
        for (int t = 0; t < num_tiles; ++t) {
            const int nxt_t = t + kStages - 1;
            uint8_t sc_nxt = 0u;
            if (nxt_t < num_tiles) {
                const int gb_nxt = nxt_t << 1;
                const int g_nxt = gb_nxt + w_g_loc;
                if (w_lane_u4 != nullptr && g_nxt < num_groups) {
                    sc_nxt = nc_mxfp4_ld_evict_first_u8(&sc_lane[g_nxt]);
                }
                issue_async(nxt, gb_nxt);
                nc_mxfp4_cp_async_commit();
            }
            compute_stage(cur, m16_only);
            if (nxt_t < num_tiles) {
                sh_sfb[nxt][w_g_loc][w_n_loc] = nc_ue8m0_to_f32(sc_nxt);
            }
            if (t + 1 < num_tiles) {
                if (nxt_t < num_tiles) {
                    nc_mxfp4_cp_async_wait<1>();
                } else {
                    nc_mxfp4_cp_async_wait<0>();
                }
                __syncthreads();
            }
            if (++cur == kStages) cur = 0;
            if (++nxt == kStages) nxt = 0;
        }
    } else {
        for (int g_base = 0; g_base < num_groups; g_base += 2) {
            const int k_base = g_base << 5;
            const bool has_g1 = (g_base + 1) < num_groups;
            const bool k_ok = (i0_k < 4) || has_g1;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                sh_a[0][i0_m][i0_k_swz + e] = (i0_in_m && k_ok) ? i0_src_base[k_base + e] : __float2half_rn(0.0f);
                if (!m16_only) {
                    sh_a[0][i1_m][i1_k_swz + e] = (i1_in_m && k_ok) ? i1_src_base[k_base + e] : __float2half_rn(0.0f);
                }
            }
            const int g = g_base + w_g_loc;
            const bool bv = (w_n < moe_inter) && (g < num_groups);
            const uint8_t* wb = bv ? (w_base + (int64_t)w_n * (latent_dim >> 1) + (g << 4)) : nullptr;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                sh_b[0][w_g_loc][w_n_loc][e] = bv ? wb[e] : 0u;
            }
            sh_sfb[0][w_g_loc][w_n_loc] = bv
                ? nc_ue8m0_to_f32(nc_mxfp4_ld_evict_first_u8(&sc_lane[g]))
                : 0.0f;
            __syncthreads();
            compute_stage(0, m16_only);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = mi * 16 + rm0;
        const int gm1 = mi * 16 + rm1;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gn0 = n_base + warp_n * 16 + ni * 8 + t_lane * 2;
            const int gn1 = gn0 + 1;
            if (gm0 < tile_m) {
                const int64_t row_off = (SORTED_ACT ? (int64_t)(start + t_base + gm0) : (int64_t)sh_rk[gm0]) * moe_inter;
                if (gn1 < moe_inter) {
                    const float y0 = nc_mxfp4_relu_tanh2(c[mi][ni][0], clamp_scale, inv_clamp_scale);
                    const float y1 = nc_mxfp4_relu_tanh2(c[mi][ni][1], clamp_scale, inv_clamp_scale);
                    *reinterpret_cast<half2*>(&out_act_f16[row_off + gn0]) = __floats2half2_rn(y0, y1);
                } else if (gn0 < moe_inter) {
                    out_act_f16[row_off + gn0] = __float2half_rn(
                        nc_mxfp4_relu_tanh2(c[mi][ni][0], clamp_scale, inv_clamp_scale));
                }
            }
            if (gm1 < tile_m) {
                const int64_t row_off = (SORTED_ACT ? (int64_t)(start + t_base + gm1) : (int64_t)sh_rk[gm1]) * moe_inter;
                if (gn1 < moe_inter) {
                    const float y0 = nc_mxfp4_relu_tanh2(c[mi][ni][2], clamp_scale, inv_clamp_scale);
                    const float y1 = nc_mxfp4_relu_tanh2(c[mi][ni][3], clamp_scale, inv_clamp_scale);
                    *reinterpret_cast<half2*>(&out_act_f16[row_off + gn0]) = __floats2half2_rn(y0, y1);
                } else if (gn0 < moe_inter) {
                    out_act_f16[row_off + gn0] = __float2half_rn(
                        nc_mxfp4_relu_tanh2(c[mi][ni][2], clamp_scale, inv_clamp_scale));
                }
            }
        }
    }
#else
    const int warp_m = (warp_id >> 1) * 16;
    const int warp_n = (warp_id & 1) * 32;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag[2];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        nvcuda::wmma::fill_fragment(c_frag[ni], 0.0f);
    }

    for (int g_base = 0; g_base < num_groups; g_base += 2) {
        const int k_base = g_base * 32;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * 128 + threadIdx.x;
            const int m_idx = idx >> 3;
            const int k_u4 = idx & 7;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&sh.sm.x[m_idx][0]);
            if (m_idx < tile_m && (k_base + k_u4 * 8) < latent_dim) {
                const uint4* src_u4 = reinterpret_cast<const uint4*>(
                    latent_in_f16 + (int64_t)sh_r[m_idx] * latent_dim + k_base);
                dst_u4[k_u4] = src_u4[k_u4];
            } else {
                dst_u4[k_u4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const int g = g_base + w_g_loc;
        uint4* sh_w_u4 = reinterpret_cast<uint4*>(&sh.sm.w[w_n_loc][w_g_loc * 32]);
        if (w_lane_u4 != nullptr && g < num_groups) {
            const uint4 w_pack = nc_mxfp4_ld_evict_first_u32x4(&w_lane_u4[g]);
            const float sc = nc_ue8m0_to_f32(sc_lane[g]);
            sh_w_u4[0] = nc_mxfp4_decode8_to_u4(w_pack.x, sc);
            sh_w_u4[1] = nc_mxfp4_decode8_to_u4(w_pack.y, sc);
            sh_w_u4[2] = nc_mxfp4_decode8_to_u4(w_pack.z, sc);
            sh_w_u4[3] = nc_mxfp4_decode8_to_u4(w_pack.w, sc);
        } else {
            sh_w_u4[0] = make_uint4(0u, 0u, 0u, 0u);
            sh_w_u4[1] = make_uint4(0u, 0u, 0u, 0u);
            sh_w_u4[2] = make_uint4(0u, 0u, 0u, 0u);
            sh_w_u4[3] = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 64; k_step += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major> b_frag[2];
            nvcuda::wmma::load_matrix_sync(a_frag, &sh.sm.x[warp_m][k_step], 64);
            nvcuda::wmma::load_matrix_sync(b_frag[0], &sh.sm.w[warp_n][k_step], 64);
            nvcuda::wmma::load_matrix_sync(b_frag[1], &sh.sm.w[warp_n + 16][k_step], 64);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                nvcuda::wmma::mma_sync(c_frag[ni], a_frag, b_frag[ni], c_frag[ni]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        nvcuda::wmma::store_matrix_sync(
            &sh.out[warp_m][warp_n + ni * 16],
            c_frag[ni], 64, nvcuda::wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < tile_m * 64; idx += 128) {
        const int m = idx >> 6;
        const int n_loc = idx & 63;
        const int n = n_base + n_loc;
        if (n < moe_inter) {
            const float y = nc_mxfp4_relu_tanh2(sh.out[m][n_loc], clamp_scale, inv_clamp_scale);
            const int64_t out_row = SORTED_ACT ? (int64_t)(start + t_base + m) : (int64_t)sh_rk[m];
            out_act_f16[out_row * moe_inter + n] = __float2half_rn(y);
        }
    }
#endif
}

// Compacted M=32, N={64,128}, K=64 Active-Expert MXFP4 Tensor Core Prefill (W2)
template <bool SORTED_ACT, int N_TILE, bool DET_PARTIALS>
__global__ void __launch_bounds__(N_TILE * 2, (N_TILE == 64 ? 4 : 2))
nc_moe_mxfp4_w2_wmma_m64_f32_kernel(
    const half* __restrict__ act_in_f16,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_rk,
    const int32_t* __restrict__ wl_eid,
    const int32_t* __restrict__ wl_tbase,
    const int32_t* __restrict__ wl_total,
    const float* __restrict__ moe_weights,
    void* const* __restrict__ w2_w_ptrs,
    void* const* __restrict__ w2_sc_ptrs,
    float* __restrict__ out_sum_f32,
    int32_t top_k,
    int32_t moe_inter,
    int32_t latent_dim,
    int32_t split_k,
    int32_t swap_grid)
{
    static_assert(N_TILE == 64 || N_TILE == 128, "N_TILE must be 64 or 128");
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    constexpr int kThreads = N_TILE * 2;
#endif
    const int wl_idx = swap_grid ? (int)blockIdx.y : (int)blockIdx.x;
    if (wl_idx >= *wl_total) return;

    const int eid = wl_eid[wl_idx];
    const int t_base = wl_tbase[wl_idx];
    const int start = offsets[eid];
    const int end = offsets[eid + 1];
    const int count = end - start;
    const int tile_m = (count - t_base < 32) ? (count - t_base) : 32;
    if (tile_m <= 0) return;

    const int n_base = (swap_grid ? (int)blockIdx.x : (int)blockIdx.y) * N_TILE;
    if (n_base >= latent_dim) return;

    const uint8_t* w_base = static_cast<const uint8_t*>(w2_w_ptrs[eid]);
    const uint8_t* sc_base = static_cast<const uint8_t*>(w2_sc_ptrs[eid]);
    if (!w_base || !sc_base) {
        if constexpr (DET_PARTIALS) {
            const int64_t split_z = (int64_t)blockIdx.z;
            for (int idx = threadIdx.x; idx < tile_m * N_TILE; idx += (N_TILE * 2)) {
                const int m = idx / N_TILE;
                const int n_loc = idx & (N_TILE - 1);
                const int n = n_base + n_loc;
                if (n < latent_dim) {
                    const int64_t rk = (int64_t)sorted_rk[start + t_base + m];
                    atomicExch(&out_sum_f32[(rk * split_k + split_z) * latent_dim + n], 0.0f);
                }
            }
        }
        return;
    }

    const int num_groups = moe_inter >> 5;
    const int groups_per_split = (num_groups + split_k - 1) / split_k;
    const int g_start = (int)blockIdx.z * groups_per_split;
    if (g_start >= num_groups) {
        if constexpr (DET_PARTIALS) {
            const int64_t split_z = (int64_t)blockIdx.z;
            for (int idx = threadIdx.x; idx < tile_m * N_TILE; idx += (N_TILE * 2)) {
                const int m = idx / N_TILE;
                const int n_loc = idx & (N_TILE - 1);
                const int n = n_base + n_loc;
                if (n < latent_dim) {
                    const int64_t rk = (int64_t)sorted_rk[start + t_base + m];
                    atomicExch(&out_sum_f32[(rk * split_k + split_z) * latent_dim + n], 0.0f);
                }
            }
        }
        return;
    }
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kStages = 3;
    __shared__ alignas(16) half sh_a[kStages][32][64];
    __shared__ alignas(16) uint8_t sh_b[kStages][2][N_TILE][16];
    __shared__ alignas(16) float sh_sfb[kStages][2][N_TILE];
#else
    __shared__ union {
        struct {
            alignas(16) half x[32][64];
            alignas(16) half w[N_TILE][64];
        } sm;
        alignas(16) float out[32][N_TILE];
    } sh;
#endif
    __shared__ int32_t sh_rk[32];
    __shared__ int32_t sh_r[32];
    __shared__ float sh_wt[32];

    if (threadIdx.x < 32) {
        if (threadIdx.x < tile_m) {
            const int rk = sorted_rk[start + t_base + threadIdx.x];
            sh_rk[threadIdx.x] = rk;
            sh_r[threadIdx.x] = rk / top_k;
            sh_wt[threadIdx.x] = moe_weights[rk];
        } else {
            sh_rk[threadIdx.x] = 0;
            sh_r[threadIdx.x] = 0;
            sh_wt[threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;

    const int w_n_loc = threadIdx.x >> 1;
    const int w_g_loc = threadIdx.x & 1;
    const int w_n = n_base + w_n_loc;
    const uint4* w_lane_u4 = (w_n < latent_dim)
        ? reinterpret_cast<const uint4*>(w_base + (int64_t)w_n * (moe_inter >> 1))
        : nullptr;
    const uint8_t* sc_lane = (w_n < latent_dim)
        ? (sc_base + (int64_t)w_n * num_groups)
        : nullptr;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;
    const int warp_n = warp_id;  // 1x4 (N=64) or 1x8 (N=128): each warp owns M=32, N=16
    const int rm0 = g_lane;
    const int rm1 = g_lane + 8;
    const uint32_t shft = (uint32_t)(t_lane * 8);
    const int a_row0 = lane & 15;
    const int a_row1 = 16 + a_row0;
    const int a_k_lane = lane >> 4;
    const int a_swz0 = a_row0 & 7;
    const int a_swz1 = a_row1 & 7;

    const int i0_m = threadIdx.x >> 3;
    const int i0_k = threadIdx.x & 7;
    const int i1_m = (threadIdx.x + 128) >> 3;
    const int i1_k = i0_k;
    const int i0_k_swz = nc_mxfp4_swz_a_u4(i0_m, i0_k) << 3;
    const int i1_k_swz = (N_TILE == 64) ? (nc_mxfp4_swz_a_u4(i1_m, i1_k) << 3) : 0;
    const bool i0_in_m = (i0_m < tile_m);
    const bool i1_in_m = (N_TILE == 64) && (i1_m < tile_m);
    const half* i0_src_base = act_in_f16 + (SORTED_ACT ? (int64_t)(start + t_base + i0_m) : (int64_t)sh_rk[i0_m]) * moe_inter + (i0_k << 3);
    const half* i1_src_base = (N_TILE == 64)
        ? (act_in_f16 + (SORTED_ACT ? (int64_t)(start + t_base + i1_m) : (int64_t)sh_rk[i1_m]) * moe_inter + (i1_k << 3))
        : act_in_f16;
    const uint4* w_safe_ptr = reinterpret_cast<const uint4*>(w_base);
    const bool aligned16 = ((((uintptr_t)act_in_f16 | (uintptr_t)w_base) & 15u) == 0u);

    float c[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto compute_stage = [&](int st, bool m16_only) {
        #pragma unroll
        for (int g_loc = 0; g_loc < 2; ++g_loc) {
            const int k_base_u4 = g_loc << 2;
            uint32_t a0[2][4], a1[2][4];
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ku4 = k_base_u4 + (kh << 1) + a_k_lane;
                nc_mxfp4_ldmatrix_x4(
                    a0[kh][0], a0[kh][1], a0[kh][2], a0[kh][3],
                    nc_mxfp4_cvta_smem(&sh_a[st][a_row0][(ku4 ^ a_swz0) << 3]));
            }
            if (!m16_only) {
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ku4 = k_base_u4 + (kh << 1) + a_k_lane;
                    nc_mxfp4_ldmatrix_x4(
                        a1[kh][0], a1[kh][1], a1[kh][2], a1[kh][3],
                        nc_mxfp4_cvta_smem(&sh_a[st][a_row1][(ku4 ^ a_swz1) << 3]));
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int n_j = warp_n * 16 + ni * 8;
                const int rn = n_j + g_lane;
                const uint4 w_pack = *reinterpret_cast<const uint4*>(&sh_b[st][g_loc][rn][0]);
                const uint32_t b00 = nc_mxfp4_cvt_byte_shift(w_pack.x, shft);
                const uint32_t b01 = nc_mxfp4_cvt_byte_shift(w_pack.y, shft);
                const uint32_t b10 = nc_mxfp4_cvt_byte_shift(w_pack.z, shft);
                const uint32_t b11 = nc_mxfp4_cvt_byte_shift(w_pack.w, shft);
                const float2 sc = *reinterpret_cast<const float2*>(&sh_sfb[st][g_loc][n_j + t_lane * 2]);

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0[0][0]), "r"(a0[0][1]), "r"(a0[0][2]), "r"(a0[0][3]),
                      "r"(b00), "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                    : "r"(a0[1][0]), "r"(a0[1][1]), "r"(a0[1][2]), "r"(a0[1][3]),
                      "r"(b10), "r"(b11));
                c[0][ni][0] = fmaf(t0, sc.x, c[0][ni][0]);
                c[0][ni][1] = fmaf(t1, sc.y, c[0][ni][1]);
                c[0][ni][2] = fmaf(t2, sc.x, c[0][ni][2]);
                c[0][ni][3] = fmaf(t3, sc.y, c[0][ni][3]);

                if (!m16_only) {
                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                        : "r"(a1[0][0]), "r"(a1[0][1]), "r"(a1[0][2]), "r"(a1[0][3]),
                          "r"(b00), "r"(b01));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                        : "r"(a1[1][0]), "r"(a1[1][1]), "r"(a1[1][2]), "r"(a1[1][3]),
                          "r"(b10), "r"(b11));
                    c[1][ni][0] = fmaf(u0, sc.x, c[1][ni][0]);
                    c[1][ni][1] = fmaf(u1, sc.y, c[1][ni][1]);
                    c[1][ni][2] = fmaf(u2, sc.x, c[1][ni][2]);
                    c[1][ni][3] = fmaf(u3, sc.y, c[1][ni][3]);
                }
            }
        }
    };

    const bool m16_only = (tile_m <= 16);
    const int k_limit = g_end * 32;
    const int num_tiles = (g_end - g_start + 1) >> 1;
    if (aligned16 && num_tiles > 0) {
        const uint64_t w_policy = nc_mxfp4_l2_evict_first_policy();
        auto issue_async = [&](int st, int g_base) {
            const int k_base = g_base << 5;
            const bool k_ok = (k_base + (i0_k << 3)) < k_limit;
            const bool v0 = i0_in_m && k_ok;
            nc_mxfp4_cp_async_16_z(
                nc_mxfp4_cvta_smem(&sh_a[st][i0_m][i0_k_swz]),
                v0 ? (const void*)(i0_src_base + k_base) : (const void*)act_in_f16,
                v0 ? 16 : 0);
            if constexpr (N_TILE == 64) {
                if (!m16_only) {
                    const bool v1 = i1_in_m && k_ok;
                    nc_mxfp4_cp_async_16_z(
                        nc_mxfp4_cvta_smem(&sh_a[st][i1_m][i1_k_swz]),
                        v1 ? (const void*)(i1_src_base + k_base) : (const void*)act_in_f16,
                        v1 ? 16 : 0);
                }
            }
            const int g = g_base + w_g_loc;
            const bool bv = (w_lane_u4 != nullptr) && (g < g_end);
            nc_mxfp4_cp_async_16_z_evict(
                nc_mxfp4_cvta_smem(&sh_b[st][w_g_loc][w_n_loc][0]),
                bv ? (const void*)&w_lane_u4[g] : (const void*)w_safe_ptr,
                bv ? 16 : 0, w_policy);
        };

        // 3-stage race-free pipeline (1 __syncthreads() per K=64 tile).
        #pragma unroll
        for (int s = 0; s < kStages - 1; ++s) {
            if (s < num_tiles) {
                const int gb = g_start + (s << 1);
                const int g_s = gb + w_g_loc;
                const uint8_t sc = (w_lane_u4 != nullptr && g_s < g_end)
                    ? nc_mxfp4_ld_evict_first_u8(&sc_lane[g_s]) : 0u;
                issue_async(s, gb);
                nc_mxfp4_cp_async_commit();
                sh_sfb[s][w_g_loc][w_n_loc] = nc_ue8m0_to_f32(sc);
            }
        }
        if (num_tiles > 1) {
            nc_mxfp4_cp_async_wait<1>();
        } else {
            nc_mxfp4_cp_async_wait<0>();
        }
        __syncthreads();

        int cur = 0;
        int nxt = kStages - 1;
        for (int t = 0; t < num_tiles; ++t) {
            const int nxt_t = t + kStages - 1;
            uint8_t sc_nxt = 0u;
            if (nxt_t < num_tiles) {
                const int gb_nxt = g_start + (nxt_t << 1);
                const int g_nxt = gb_nxt + w_g_loc;
                if (w_lane_u4 != nullptr && g_nxt < g_end) {
                    sc_nxt = nc_mxfp4_ld_evict_first_u8(&sc_lane[g_nxt]);
                }
                issue_async(nxt, gb_nxt);
                nc_mxfp4_cp_async_commit();
            }
            compute_stage(cur, m16_only);
            if (nxt_t < num_tiles) {
                sh_sfb[nxt][w_g_loc][w_n_loc] = nc_ue8m0_to_f32(sc_nxt);
            }
            if (t + 1 < num_tiles) {
                if (nxt_t < num_tiles) {
                    nc_mxfp4_cp_async_wait<1>();
                } else {
                    nc_mxfp4_cp_async_wait<0>();
                }
                __syncthreads();
            }
            if (++cur == kStages) cur = 0;
            if (++nxt == kStages) nxt = 0;
        }
    } else {
        for (int g_base = g_start; g_base < g_end; g_base += 2) {
            const int k_base = g_base << 5;
            const bool k_ok = (k_base + (i0_k << 3)) < k_limit;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                sh_a[0][i0_m][i0_k_swz + e] = (i0_in_m && k_ok) ? i0_src_base[k_base + e] : __float2half_rn(0.0f);
                if constexpr (N_TILE == 64) {
                    if (!m16_only) {
                        sh_a[0][i1_m][i1_k_swz + e] = (i1_in_m && k_ok) ? i1_src_base[k_base + e] : __float2half_rn(0.0f);
                    }
                }
            }
            const int g = g_base + w_g_loc;
            const bool bv = (w_n < latent_dim) && (g < g_end);
            const uint8_t* wb = bv ? (w_base + (int64_t)w_n * (moe_inter >> 1) + (g << 4)) : nullptr;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                sh_b[0][w_g_loc][w_n_loc][e] = bv ? wb[e] : 0u;
            }
            sh_sfb[0][w_g_loc][w_n_loc] = bv
                ? nc_ue8m0_to_f32(nc_mxfp4_ld_evict_first_u8(&sc_lane[g]))
                : 0.0f;
            __syncthreads();
            compute_stage(0, m16_only);
            __syncthreads();
        }
    }

    const bool vec2_ok = ((latent_dim & 1) == 0) && (((uintptr_t)out_sum_f32 & 7u) == 0u);
    const int64_t split_z = (int64_t)blockIdx.z;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = mi * 16 + rm0;
        const int gm1 = mi * 16 + rm1;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gn0 = n_base + warp_n * 16 + ni * 8 + t_lane * 2;
            const int gn1 = gn0 + 1;
            if (gm0 < tile_m) {
                const float wt = sh_wt[gm0];
                if constexpr (DET_PARTIALS) {
                    const int64_t row_off = ((int64_t)sh_rk[gm0] * split_k + split_z) * latent_dim;
                    const float v0 = (wt != 0.0f) ? (c[mi][ni][0] * wt) : 0.0f;
                    const float v1 = (wt != 0.0f) ? (c[mi][ni][1] * wt) : 0.0f;
                    if (vec2_ok && gn1 < latent_dim) {
                        nc_mxfp4_st_v2_f32(&out_sum_f32[row_off + gn0], v0, v1);
                    } else {
                        if (gn0 < latent_dim) out_sum_f32[row_off + gn0] = v0;
                        if (gn1 < latent_dim) out_sum_f32[row_off + gn1] = v1;
                    }
                } else if (wt != 0.0f) {
                    const int64_t row_off = (int64_t)sh_r[gm0] * latent_dim;
                    if (vec2_ok && gn1 < latent_dim) {
                        nc_mxfp4_red_add_v2_f32(&out_sum_f32[row_off + gn0], c[mi][ni][0] * wt, c[mi][ni][1] * wt);
                    } else {
                        if (gn0 < latent_dim) nc_mxfp4_red_add_f32(&out_sum_f32[row_off + gn0], c[mi][ni][0] * wt);
                        if (gn1 < latent_dim) nc_mxfp4_red_add_f32(&out_sum_f32[row_off + gn1], c[mi][ni][1] * wt);
                    }
                }
            }
            if (gm1 < tile_m) {
                const float wt = sh_wt[gm1];
                if constexpr (DET_PARTIALS) {
                    const int64_t row_off = ((int64_t)sh_rk[gm1] * split_k + split_z) * latent_dim;
                    const float v0 = (wt != 0.0f) ? (c[mi][ni][2] * wt) : 0.0f;
                    const float v1 = (wt != 0.0f) ? (c[mi][ni][3] * wt) : 0.0f;
                    if (vec2_ok && gn1 < latent_dim) {
                        nc_mxfp4_st_v2_f32(&out_sum_f32[row_off + gn0], v0, v1);
                    } else {
                        if (gn0 < latent_dim) out_sum_f32[row_off + gn0] = v0;
                        if (gn1 < latent_dim) out_sum_f32[row_off + gn1] = v1;
                    }
                } else if (wt != 0.0f) {
                    const int64_t row_off = (int64_t)sh_r[gm1] * latent_dim;
                    if (vec2_ok && gn1 < latent_dim) {
                        nc_mxfp4_red_add_v2_f32(&out_sum_f32[row_off + gn0], c[mi][ni][2] * wt, c[mi][ni][3] * wt);
                    } else {
                        if (gn0 < latent_dim) nc_mxfp4_red_add_f32(&out_sum_f32[row_off + gn0], c[mi][ni][2] * wt);
                        if (gn1 < latent_dim) nc_mxfp4_red_add_f32(&out_sum_f32[row_off + gn1], c[mi][ni][3] * wt);
                    }
                }
            }
        }
    }
#else
    const int warp_m = (N_TILE == 64) ? ((warp_id >> 1) * 16) : ((warp_id >> 2) * 16);
    const int warp_n = (N_TILE == 64) ? ((warp_id & 1) * 32) : ((warp_id & 3) * 32);

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag[2];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        nvcuda::wmma::fill_fragment(c_frag[ni], 0.0f);
    }

    for (int g_base = g_start; g_base < g_end; g_base += 2) {
        const int k_base = g_base * 32;
        const int k_limit = g_end * 32;
        for (int idx = threadIdx.x; idx < 32 * 8; idx += kThreads) {
            const int m_idx = idx >> 3;
            const int k_u4 = idx & 7;
            uint4* dst_u4 = reinterpret_cast<uint4*>(&sh.sm.x[m_idx][0]);
            if (m_idx < tile_m && (k_base + k_u4 * 8) < k_limit) {
                const int64_t in_row = SORTED_ACT ? (int64_t)(start + t_base + m_idx) : (int64_t)sh_rk[m_idx];
                const uint4* src_u4 = reinterpret_cast<const uint4*>(
                    act_in_f16 + in_row * moe_inter + k_base);
                dst_u4[k_u4] = src_u4[k_u4];
            } else {
                dst_u4[k_u4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const int g = g_base + w_g_loc;
        uint4* sh_w_u4 = reinterpret_cast<uint4*>(&sh.sm.w[w_n_loc][w_g_loc * 32]);
        if (w_lane_u4 != nullptr && g < g_end) {
            const uint4 w_pack = nc_mxfp4_ld_evict_first_u32x4(&w_lane_u4[g]);
            const float sc = nc_ue8m0_to_f32(sc_lane[g]);
            sh_w_u4[0] = nc_mxfp4_decode8_to_u4(w_pack.x, sc);
            sh_w_u4[1] = nc_mxfp4_decode8_to_u4(w_pack.y, sc);
            sh_w_u4[2] = nc_mxfp4_decode8_to_u4(w_pack.z, sc);
            sh_w_u4[3] = nc_mxfp4_decode8_to_u4(w_pack.w, sc);
        } else {
            sh_w_u4[0] = make_uint4(0u, 0u, 0u, 0u);
            sh_w_u4[1] = make_uint4(0u, 0u, 0u, 0u);
            sh_w_u4[2] = make_uint4(0u, 0u, 0u, 0u);
            sh_w_u4[3] = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < 64; k_step += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major> b_frag[2];
            nvcuda::wmma::load_matrix_sync(a_frag, &sh.sm.x[warp_m][k_step], 64);
            nvcuda::wmma::load_matrix_sync(b_frag[0], &sh.sm.w[warp_n][k_step], 64);
            nvcuda::wmma::load_matrix_sync(b_frag[1], &sh.sm.w[warp_n + 16][k_step], 64);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                nvcuda::wmma::mma_sync(c_frag[ni], a_frag, b_frag[ni], c_frag[ni]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        nvcuda::wmma::store_matrix_sync(
            &sh.out[warp_m][warp_n + ni * 16],
            c_frag[ni], N_TILE, nvcuda::wmma::mem_row_major);
    }
    __syncthreads();

    const int64_t split_z = (int64_t)blockIdx.z;
    for (int idx = threadIdx.x; idx < tile_m * N_TILE; idx += kThreads) {
        const int m = idx / N_TILE;
        const int n_loc = idx & (N_TILE - 1);
        const int n = n_base + n_loc;
        if (n < latent_dim) {
            const float wt = sh_wt[m];
            if constexpr (DET_PARTIALS) {
                out_sum_f32[((int64_t)sh_rk[m] * split_k + split_z) * latent_dim + n] =
                    (wt != 0.0f) ? (sh.out[m][n_loc] * wt) : 0.0f;
            } else if (wt != 0.0f) {
                atomicAdd(&out_sum_f32[(int64_t)sh_r[m] * latent_dim + n], sh.out[m][n_loc] * wt);
            }
        }
    }
#endif
}

}  // namespace

namespace es_nc_mxfp4 {

void launch_w1_wmma_m32(
    dim3 grid, dim3 block, cudaStream_t cu_stream,
    const half* latent_in_f16, const NcMoeGroupView& grp, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t top_k, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale, float inv_clamp_scale, int32_t swap_grid,
    bool sorted_act) {
    if (sorted_act) {
        nc_moe_mxfp4_w1_wmma_m64_f16_kernel<true><<<grid, block, 0, cu_stream>>>(
            latent_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
            w1_w_ptrs, w1_sc_ptrs, out_act_f16, top_k, latent_dim, moe_inter,
            clamp_scale, inv_clamp_scale, swap_grid);
    } else {
        nc_moe_mxfp4_w1_wmma_m64_f16_kernel<false><<<grid, block, 0, cu_stream>>>(
            latent_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
            w1_w_ptrs, w1_sc_ptrs, out_act_f16, top_k, latent_dim, moe_inter,
            clamp_scale, inv_clamp_scale, swap_grid);
    }
}

template <bool DET_PARTIALS>
static void dispatch_w2_wmma_m32(
    dim3 grid, dim3 block, cudaStream_t cu_stream,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t top_k, int32_t moe_inter, int32_t latent_dim, int32_t split_k,
    int32_t swap_grid, bool sorted_act, bool use_n128) {
    if (use_n128) {
        if (sorted_act) {
            nc_moe_mxfp4_w2_wmma_m64_f32_kernel<true, 128, DET_PARTIALS><<<grid, block, 0, cu_stream>>>(
                act_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, top_k, moe_inter, latent_dim,
                split_k, swap_grid);
        } else {
            nc_moe_mxfp4_w2_wmma_m64_f32_kernel<false, 128, DET_PARTIALS><<<grid, block, 0, cu_stream>>>(
                act_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, top_k, moe_inter, latent_dim,
                split_k, swap_grid);
        }
    } else if (sorted_act) {
        nc_moe_mxfp4_w2_wmma_m64_f32_kernel<true, 64, DET_PARTIALS><<<grid, block, 0, cu_stream>>>(
            act_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
            moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, top_k, moe_inter, latent_dim,
            split_k, swap_grid);
    } else {
        nc_moe_mxfp4_w2_wmma_m64_f32_kernel<false, 64, DET_PARTIALS><<<grid, block, 0, cu_stream>>>(
            act_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
            moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, top_k, moe_inter, latent_dim,
            split_k, swap_grid);
    }
}

void launch_w2_wmma_m32(
    dim3 grid, dim3 block, cudaStream_t cu_stream,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t top_k, int32_t moe_inter, int32_t latent_dim, int32_t split_k,
    int32_t swap_grid, bool sorted_act, bool use_n128, bool det_partials) {
    if (det_partials) {
        dispatch_w2_wmma_m32<true>(
            grid, block, cu_stream, act_in_f16, grp, moe_weights, w2_w_ptrs, w2_sc_ptrs,
            scratch, top_k, moe_inter, latent_dim, split_k, swap_grid, sorted_act, use_n128);
    } else {
        dispatch_w2_wmma_m32<false>(
            grid, block, cu_stream, act_in_f16, grp, moe_weights, w2_w_ptrs, w2_sc_ptrs,
            scratch, top_k, moe_inter, latent_dim, split_k, swap_grid, sorted_act, use_n128);
    }
}

}  // namespace es_nc_mxfp4
