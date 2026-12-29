#pragma once
#include "es_kernels/types.h"
#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "common/es_l2_hint.cuh"
#include "common/es_pdl.cuh"
#include "moe/prefill_cache/moe_workspace_lifecycle.cuh"
#include <atomic>
#include <cstdio>
#include <mutex>

inline constexpr int32_t MOE_MAX_EXPERTS = 2048;
inline constexpr int32_t MOE_GROUP_TM = 64;
inline constexpr size_t MOE_SPLITK_PARTIALS_CAP = 1048576;  // 4 MiB static scratch (graph-capture safe)
inline constexpr size_t MOE_DECODE_OUT_F32_CAP = 16 * 8192;  // 512 KiB static scratch (graph-capture safe)
inline constexpr int32_t MOE_DECODE_DONE_CHUNKS = 64;  // supports hidden_dim <= 8192, rows <= 16

template <bool EVICT_FIRST>
__device__ __forceinline__ uint32_t moe_ld_w(const uint32_t* ptr, uint64_t l2_pol) {
    if constexpr (EVICT_FIRST) {
        return es_ld_evict_first_u32(ptr, l2_pol);
    } else {
        (void)l2_pol;
        return __ldcs(ptr);
    }
}

__device__ __forceinline__ void moe_fwht128_warp(
    float& v0, float& v1, float& v2, float& v3, int lane, float scale = 0.088388347648f)
{
    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
    v0 = h0 * scale;
    v1 = h1 * scale;
    v2 = h2 * scale;
    v3 = h3 * scale;
}

__device__ __forceinline__ void moe_load_had_chunk(
    const half* __restrict__ src,
    const half* __restrict__ suh,
    half2* sh_dst,
    int32_t k0,
    int32_t chunk_len,
    int32_t warp_idx,
    int32_t num_warps,
    int32_t lane)
{
    constexpr float r_scale = 0.088388347648f;
    if (suh) {
        int num_h128 = chunk_len >> 7;
        for (int hb = warp_idx; hb < num_h128; hb += num_warps) {
            int koff = k0 + hb * 128;
            es_half4 v = ((const es_half4*)(src + koff))[lane];
            es_half4 s = ((const es_half4*)(suh + koff))[lane];
            v.x = __hmul2(v.x, s.x);
            v.y = __hmul2(v.y, s.y);
            float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
            float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
            moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
            v.x = __floats2half2_rn(v0, v1);
            v.y = __floats2half2_rn(v2, v3);
            ((es_half4*)(sh_dst + hb * 64))[lane] = v;
        }
    } else {
        int chunk_h2 = chunk_len >> 1;
        const half2* s2 = reinterpret_cast<const half2*>(src + k0);
        int tid_in_grp = warp_idx * 32 + lane;
        int grp_threads = num_warps * 32;
        for (int c = tid_in_grp; c < chunk_h2; c += grp_threads) {
            sh_dst[c] = s2[c];
        }
    }
}

template <int bits, int cb>
__device__ __forceinline__ void moe_decode_tile(
    const uint32_t* __restrict__ tp,
    uint32_t* sh_tile_warp,
    int lane,
    half2 f0[2],
    half2 f1[2])
{
    constexpr int TILE_U32 = 8 * bits;
    if constexpr (bits <= 4) {
        uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
        es_dq_shfl<bits, cb>(wl, lane, f0, f1);
    } else if constexpr (bits == 5) {
        uint32_t wl = __ldcs(tp + lane);
        uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
        es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
    } else if constexpr (bits == 6) {
        (void)sh_tile_warp;
        constexpr int LW = es_lw<6>();
        int word0 = 0, offset0 = 0;
        es_lane_start<6>(lane, word0, offset0);
        (void)offset0;
        uint32_t w[LW];
        #pragma unroll
        for (int q = 0; q < LW; ++q) {
            int wi = word0 + q;
            if (wi >= TILE_U32) wi -= TILE_U32;
            w[q] = __ldcs(tp + wi);
        }
        es_decode_lane_z<6, cb>(w, lane, f0, f1);
    } else {
        sh_tile_warp[lane] = __ldcs(tp + lane);
        if (lane + 32 < TILE_U32) {
            sh_tile_warp[lane + 32] = __ldcs(tp + lane + 32);
        }
        __syncwarp();
        es_dq_dispatch<bits, cb>(sh_tile_warp, lane << 3, f0, f1);
        __syncwarp();
    }
}

template <int cb>
__device__ __forceinline__ void moe_decode_tile_dyn(
    int bits,
    const uint32_t* __restrict__ tp,
    uint32_t* sh_tile_warp,
    int lane,
    half2 f0[2],
    half2 f1[2])
{
    switch (bits) {
        case 3: moe_decode_tile<3, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        case 4: moe_decode_tile<4, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        case 2: moe_decode_tile<2, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        case 5: moe_decode_tile<5, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        case 6: moe_decode_tile<6, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        case 1: moe_decode_tile<1, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        case 7: moe_decode_tile<7, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        default: moe_decode_tile<8, cb>(tp, sh_tile_warp, lane, f0, f1); break;
    }
}

template <int cb>
__device__ __forceinline__ void moe_decode_tile_slow(
    int bits,
    const uint32_t* __restrict__ tp,
    uint32_t* sh_tile_warp,
    int lane,
    half2 f0[2],
    half2 f1[2])
{
    switch (bits) {
        case 6: moe_decode_tile<6, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        case 1: moe_decode_tile<1, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        case 7: moe_decode_tile<7, cb>(tp, sh_tile_warp, lane, f0, f1); break;
        default: moe_decode_tile<8, cb>(tp, sh_tile_warp, lane, f0, f1); break;
    }
}

template <int cb, int J>
__device__ __forceinline__ void moe_dq5_shfl_pair(
    uint32_t reg_lo, uint32_t reg_hi, int i0, int i1, int i2, int r,
    half2 f0[2], half2 f1[2])
{
    constexpr int base = J * 40;
    constexpr int split = (J + 1) * 32;
    const int g0 = base + i0;
    const int g1 = base + i1;
    const int g2 = base + i2;
    const uint32_t a0 = __shfl_sync(0xffffffffu, reg_lo, g0 & 31);
    const uint32_t b0 = __shfl_sync(0xffffffffu, reg_hi, g0 & 31);
    const uint32_t u0 = (g0 < split) ? a0 : b0;
    const uint32_t a1 = __shfl_sync(0xffffffffu, reg_lo, g1 & 31);
    const uint32_t b1 = __shfl_sync(0xffffffffu, reg_hi, g1 & 31);
    const uint32_t u1 = (g1 < split) ? a1 : b1;
    const uint32_t a2 = __shfl_sync(0xffffffffu, reg_lo, g2 & 31);
    const uint32_t b2 = __shfl_sync(0xffffffffu, reg_hi, g2 & 31);
    const uint32_t u2 = (g2 < split) ? a2 : b2;
    es_dq5_from_words<cb>(u0, u1, u2, r, f0, f1);
}

template <int B, int cb, int WNT, int WK, bool USE_H2_ACC = true, bool EVICT_FIRST = false>
__device__ __forceinline__ void moe_chunk_shfl_loop(
    const uint32_t* __restrict__ trellis,
    const half2* __restrict__ sh_x,
    int kt_base,
    int chunk_kt,
    int nt_base,
    int ntiles,
    int warp,
    int lane,
    int kl,
    float acc0[WNT],
    float acc1[WNT])
{
    constexpr int B_TILE_U32 = 8 * B;
    const int my_kt = (chunk_kt - warp + WK - 1) / WK;
    if (my_kt <= 0) return;

    const size_t slice_stride = (size_t)ntiles * B_TILE_U32;
    const uint32_t* bp = trellis + ((size_t)(kt_base + warp) * ntiles + nt_base) * B_TILE_U32;
    const uint64_t l2_pol = EVICT_FIRST ? es_evict_first_policy() : 0ULL;

    const half2 z2 = __float2half2_rn(0.0f);
    half2 h0[USE_H2_ACC ? WNT : 1], h1[USE_H2_ACC ? WNT : 1];
    if constexpr (USE_H2_ACC) {
        #pragma unroll
        for (int t = 0; t < WNT; ++t) {
            h0[t] = z2;
            h1[t] = z2;
        }
    }

    auto accum_h2 = [&](int t, half2 a0, half2 a1, const half2 f0[2], const half2 f1[2]) {
        if constexpr (USE_H2_ACC) {
            h0[t] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], h0[t]));
            h1[t] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], h1[t]));
        } else {
            const half2 p0 = __hfma2(a0, f0[0], __hmul2(a1, f0[1]));
            const half2 p1 = __hfma2(a0, f1[0], __hmul2(a1, f1[1]));
            const float2 fp0 = __half22float2(p0);
            const float2 fp1 = __half22float2(p1);
            acc0[t] += fp0.x + fp0.y;
            acc1[t] += fp1.x + fp1.y;
        }
    };
    auto flush_h2 = [&]() {
        if constexpr (USE_H2_ACC) {
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                const float2 fp0 = __half22float2(h0[t]);
                const float2 fp1 = __half22float2(h1[t]);
                acc0[t] += fp0.x + fp0.y;
                acc1[t] += fp1.x + fp1.y;
                h0[t] = z2;
                h1[t] = z2;
            }
        }
    };

    if constexpr (B == 3 && (WNT % 4) == 0) {
        if (nt_base + WNT <= ntiles) {
            if constexpr (WNT == 8) {
                const size_t step_u32 = (size_t)WK * slice_stride;
                const uint32_t* tp = bp;
                for (int i = 0; i < my_kt; ++i) {
                    const int tk = warp + i * WK;
                    const half2 a0 = sh_x[tk * 8 + kl];
                    const half2 a1 = sh_x[tk * 8 + kl + 4];
                    #pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        uint32_t r0 = moe_ld_w<EVICT_FIRST>(tp + (g * 3 + 0) * 32 + lane, l2_pol);
                        uint32_t r1 = moe_ld_w<EVICT_FIRST>(tp + (g * 3 + 1) * 32 + lane, l2_pol);
                        uint32_t r2 = moe_ld_w<EVICT_FIRST>(tp + (g * 3 + 2) * 32 + lane, l2_pol);
                        uint32_t wt[4];
                        es_unpack4_3bpw(r0, r1, r2, lane, wt[0], wt[1], wt[2], wt[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            half2 f0[2], f1[2];
                            es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                            accum_h2(g * 4 + j, a0, a1, f0, f1);
                        }
                    }
                    if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                    tp += step_u32;
                }
            } else {
                constexpr int NW = (WNT / 4) * 3;  // 3 for WNT=4
                uint32_t raw[NW];
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    raw[w] = moe_ld_w<EVICT_FIRST>(bp + w * 32 + lane, l2_pol);
                }
                for (int i = 0; i < my_kt; ++i) {
                    uint32_t nxt[NW];
                    if (i + 1 < my_kt) {
                        const uint32_t* tp_nxt = bp + (size_t)(i + 1) * WK * slice_stride;
                        #pragma unroll
                        for (int w = 0; w < NW; ++w) {
                            nxt[w] = moe_ld_w<EVICT_FIRST>(tp_nxt + w * 32 + lane, l2_pol);
                        }
                    }
                    const int tk = warp + i * WK;
                    const half2 a0 = sh_x[tk * 8 + kl];
                    const half2 a1 = sh_x[tk * 8 + kl + 4];
                    #pragma unroll
                    for (int g = 0; g < WNT / 4; ++g) {
                        uint32_t wt[4];
                        es_unpack4_3bpw(raw[g * 3 + 0], raw[g * 3 + 1], raw[g * 3 + 2], lane, wt[0], wt[1], wt[2], wt[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            half2 f0[2], f1[2];
                            es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                            accum_h2(g * 4 + j, a0, a1, f0, f1);
                        }
                    }
                    if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                    if (i + 1 < my_kt) {
                        #pragma unroll
                        for (int w = 0; w < NW; ++w) raw[w] = nxt[w];
                    }
                }
            }
        } else {
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                const int tk = warp + i * WK;
                const half2 a0 = sh_x[tk * 8 + kl];
                const half2 a1 = sh_x[tk * 8 + kl + 4];
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    if (nt_base + t >= ntiles) break;
                    uint32_t ww = (lane < 24) ? moe_ld_w<EVICT_FIRST>(tp + (size_t)t * 24 + lane, l2_pol) : 0u;
                    half2 f0[2], f1[2];
                    es_dq_shfl<3, cb>(ww, lane, f0, f1);
                    accum_h2(t, a0, a1, f0, f1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
            }
        }
    } else if constexpr (B == 2 && (WNT % 2) == 0) {
        if (nt_base + WNT <= ntiles) {
            if constexpr (WNT == 8) {
                const size_t step_u32 = (size_t)WK * slice_stride;
                const uint32_t* tp = bp;
                for (int i = 0; i < my_kt; ++i) {
                    const int tk = warp + i * WK;
                    const half2 a0 = sh_x[tk * 8 + kl];
                    const half2 a1 = sh_x[tk * 8 + kl + 4];
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        uint32_t r0 = moe_ld_w<EVICT_FIRST>(tp + g * 32 + lane, l2_pol);
                        uint32_t w1 = __shfl_sync(0xffffffffu, r0, (lane + 16) & 31);
                        half2 f0[2], f1[2];
                        es_dq_shfl<2, cb>(r0, lane, f0, f1);
                        accum_h2(g * 2 + 0, a0, a1, f0, f1);
                        es_dq_shfl<2, cb>(w1, lane, f0, f1);
                        accum_h2(g * 2 + 1, a0, a1, f0, f1);
                    }
                    if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                    tp += step_u32;
                }
            } else {
                constexpr int NW = WNT / 2;  // 2 for WNT=4
                uint32_t raw[NW];
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    raw[w] = moe_ld_w<EVICT_FIRST>(bp + w * 32 + lane, l2_pol);
                }
                for (int i = 0; i < my_kt; ++i) {
                    uint32_t nxt[NW];
                    if (i + 1 < my_kt) {
                        const uint32_t* tp_nxt = bp + (size_t)(i + 1) * WK * slice_stride;
                        #pragma unroll
                        for (int w = 0; w < NW; ++w) {
                            nxt[w] = moe_ld_w<EVICT_FIRST>(tp_nxt + w * 32 + lane, l2_pol);
                        }
                    }
                    const int tk = warp + i * WK;
                    const half2 a0 = sh_x[tk * 8 + kl];
                    const half2 a1 = sh_x[tk * 8 + kl + 4];
                    #pragma unroll
                    for (int g = 0; g < NW; ++g) {
                        uint32_t w0 = raw[g];
                        uint32_t w1 = __shfl_sync(0xffffffffu, raw[g], (lane + 16) & 31);
                        half2 f0[2], f1[2];
                        es_dq_shfl<2, cb>(w0, lane, f0, f1);
                        accum_h2(g * 2 + 0, a0, a1, f0, f1);
                        es_dq_shfl<2, cb>(w1, lane, f0, f1);
                        accum_h2(g * 2 + 1, a0, a1, f0, f1);
                    }
                    if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                    if (i + 1 < my_kt) {
                        #pragma unroll
                        for (int w = 0; w < NW; ++w) raw[w] = nxt[w];
                    }
                }
            }
        } else {
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                const int tk = warp + i * WK;
                const half2 a0 = sh_x[tk * 8 + kl];
                const half2 a1 = sh_x[tk * 8 + kl + 4];
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    if (nt_base + t >= ntiles) break;
                    uint32_t ww = (lane < 16) ? moe_ld_w<EVICT_FIRST>(tp + (size_t)t * 16 + lane, l2_pol) : 0u;
                    half2 f0[2], f1[2];
                    es_dq_shfl<2, cb>(ww, lane, f0, f1);
                    accum_h2(t, a0, a1, f0, f1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
            }
        }
    } else if constexpr (B == 4) {
        if (WNT == 4 && nt_base + 4 <= ntiles) {
            uint32_t raw[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) raw[t] = moe_ld_w<EVICT_FIRST>(bp + t * 32 + lane, l2_pol);
            for (int i = 0; i < my_kt; ++i) {
                uint32_t nxt[4];
                if (i + 1 < my_kt) {
                    const uint32_t* tp_nxt = bp + (size_t)(i + 1) * WK * slice_stride;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) nxt[t] = moe_ld_w<EVICT_FIRST>(tp_nxt + t * 32 + lane, l2_pol);
                }
                const int tk = warp + i * WK;
                const half2 a0 = sh_x[tk * 8 + kl];
                const half2 a1 = sh_x[tk * 8 + kl + 4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<4, cb>(raw[t], lane, f0, f1);
                    accum_h2(t, a0, a1, f0, f1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                if (i + 1 < my_kt) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) raw[t] = nxt[t];
                }
            }
        } else if (WNT == 8 && nt_base + 8 <= ntiles) {
            uint32_t buf0[4], buf1[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) buf0[t] = moe_ld_w<EVICT_FIRST>(bp + t * 32 + lane, l2_pol);
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                #pragma unroll
                for (int t = 0; t < 4; ++t) buf1[t] = moe_ld_w<EVICT_FIRST>(tp + (t + 4) * 32 + lane, l2_pol);
                const int tk = warp + i * WK;
                const half2 a0 = sh_x[tk * 8 + kl];
                const half2 a1 = sh_x[tk * 8 + kl + 4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<4, cb>(buf0[t], lane, f0, f1);
                    accum_h2(t, a0, a1, f0, f1);
                }
                if (i + 1 < my_kt) {
                    const uint32_t* tp_nxt = bp + (size_t)(i + 1) * WK * slice_stride;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) buf0[t] = moe_ld_w<EVICT_FIRST>(tp_nxt + t * 32 + lane, l2_pol);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<4, cb>(buf1[t], lane, f0, f1);
                    accum_h2(t + 4, a0, a1, f0, f1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
            }
        } else {
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                const int tk = warp + i * WK;
                const half2 a0 = sh_x[tk * 8 + kl];
                const half2 a1 = sh_x[tk * 8 + kl + 4];
                #pragma unroll
                for (int tb = 0; tb < WNT; tb += 4) {
                    uint32_t wd[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int t = tb + j;
                        wd[j] = (nt_base + t < ntiles) ? moe_ld_w<EVICT_FIRST>(tp + (size_t)t * 32 + lane, l2_pol) : 0u;
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int t = tb + j;
                        if (nt_base + t >= ntiles) break;
                        half2 f0[2], f1[2];
                        es_dq_shfl<4, cb>(wd[j], lane, f0, f1);
                        accum_h2(t, a0, a1, f0, f1);
                    }
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
            }
        }
    } else if constexpr (B == 5 && (WNT % 4) == 0) {
        if (nt_base + WNT <= ntiles) {
            int i0 = (40 * lane + 1269) >> 5;
            if (i0 >= 40) i0 -= 40;
            const int i1 = (i0 == 39) ? 0 : i0 + 1;
            const int i2 = (i1 == 39) ? 0 : i1 + 1;
            const int r = (8 * lane + 21) & 31;

            if constexpr (WNT == 8) {
                uint32_t buf0[5], buf1[5];
                #pragma unroll
                for (int w = 0; w < 5; ++w) buf0[w] = moe_ld_w<EVICT_FIRST>(bp + w * 32 + lane, l2_pol);
                for (int i = 0; i < my_kt; ++i) {
                    const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) buf1[w] = moe_ld_w<EVICT_FIRST>(tp + 160 + w * 32 + lane, l2_pol);
                    const int tk = warp + i * WK;
                    const half2 a0 = sh_x[tk * 8 + kl];
                    const half2 a1 = sh_x[tk * 8 + kl + 4];
                    half2 f0[2], f1[2];
                    moe_dq5_shfl_pair<cb, 0>(buf0[0], buf0[1], i0, i1, i2, r, f0, f1); accum_h2(0, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 1>(buf0[1], buf0[2], i0, i1, i2, r, f0, f1); accum_h2(1, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 2>(buf0[2], buf0[3], i0, i1, i2, r, f0, f1); accum_h2(2, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 3>(buf0[3], buf0[4], i0, i1, i2, r, f0, f1); accum_h2(3, a0, a1, f0, f1);
                    if (i + 1 < my_kt) {
                        const uint32_t* tp_nxt = bp + (size_t)(i + 1) * WK * slice_stride;
                        #pragma unroll
                        for (int w = 0; w < 5; ++w) buf0[w] = moe_ld_w<EVICT_FIRST>(tp_nxt + w * 32 + lane, l2_pol);
                    }
                    moe_dq5_shfl_pair<cb, 0>(buf1[0], buf1[1], i0, i1, i2, r, f0, f1); accum_h2(4, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 1>(buf1[1], buf1[2], i0, i1, i2, r, f0, f1); accum_h2(5, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 2>(buf1[2], buf1[3], i0, i1, i2, r, f0, f1); accum_h2(6, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 3>(buf1[3], buf1[4], i0, i1, i2, r, f0, f1); accum_h2(7, a0, a1, f0, f1);
                    if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                }
            } else {
                uint32_t cur[5];
                #pragma unroll
                for (int w = 0; w < 5; ++w) cur[w] = moe_ld_w<EVICT_FIRST>(bp + w * 32 + lane, l2_pol);
                for (int i = 0; i < my_kt; ++i) {
                    uint32_t nxt[5];
                    if (i + 1 < my_kt) {
                        const uint32_t* tp_nxt = bp + (size_t)(i + 1) * WK * slice_stride;
                        #pragma unroll
                        for (int w = 0; w < 5; ++w) nxt[w] = moe_ld_w<EVICT_FIRST>(tp_nxt + w * 32 + lane, l2_pol);
                    }
                    const int tk = warp + i * WK;
                    const half2 a0 = sh_x[tk * 8 + kl];
                    const half2 a1 = sh_x[tk * 8 + kl + 4];
                    half2 f0[2], f1[2];
                    moe_dq5_shfl_pair<cb, 0>(cur[0], cur[1], i0, i1, i2, r, f0, f1); accum_h2(0, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 1>(cur[1], cur[2], i0, i1, i2, r, f0, f1); accum_h2(1, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 2>(cur[2], cur[3], i0, i1, i2, r, f0, f1); accum_h2(2, a0, a1, f0, f1);
                    moe_dq5_shfl_pair<cb, 3>(cur[3], cur[4], i0, i1, i2, r, f0, f1); accum_h2(3, a0, a1, f0, f1);
                    if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                    if (i + 1 < my_kt) {
                        #pragma unroll
                        for (int w = 0; w < 5; ++w) cur[w] = nxt[w];
                    }
                }
            }
        } else {
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                const int tk = warp + i * WK;
                const half2 a0 = sh_x[tk * 8 + kl];
                const half2 a1 = sh_x[tk * 8 + kl + 4];
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    if (nt_base + t >= ntiles) break;
                    uint32_t wl = moe_ld_w<EVICT_FIRST>(tp + (size_t)t * 40 + lane, l2_pol);
                    uint32_t wh = (lane < 8) ? moe_ld_w<EVICT_FIRST>(tp + (size_t)t * 40 + 32 + lane, l2_pol) : 0u;
                    half2 f0[2], f1[2];
                    es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
                    accum_h2(t, a0, a1, f0, f1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
            }
        }
    } else if constexpr (B == 6) {
        constexpr int LW = es_lw<6>();
        int word0 = 0, offset0 = 0;
        es_lane_start<6>(lane, word0, offset0);
        (void)offset0;
        int widx[LW];
        #pragma unroll
        for (int q = 0; q < LW; ++q) {
            int wi = word0 + q;
            widx[q] = (wi >= 48) ? (wi - 48) : wi;
        }
        for (int i = 0; i < my_kt; ++i) {
            const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
            const int tk = warp + i * WK;
            const half2 a0 = sh_x[tk * 8 + kl];
            const half2 a1 = sh_x[tk * 8 + kl + 4];
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                if (nt_base + t >= ntiles) break;
                const uint32_t* tp_t = tp + (size_t)t * 48u;
                uint32_t w[LW];
                #pragma unroll
                for (int q = 0; q < LW; ++q) {
                    w[q] = moe_ld_w<EVICT_FIRST>(tp_t + widx[q], l2_pol);
                }
                half2 f0[2], f1[2];
                es_decode_lane_z<6, cb>(w, lane, f0, f1);
                accum_h2(t, a0, a1, f0, f1);
            }
            if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
        }
    } else {
        static_assert(B <= 4, "moe_chunk_shfl_loop fallback requires B <= 4");
        for (int i = 0; i < my_kt; ++i) {
            const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
            const int tk = warp + i * WK;
            const half2 a0 = sh_x[tk * 8 + kl];
            const half2 a1 = sh_x[tk * 8 + kl + 4];
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                if (nt_base + t >= ntiles) break;
                uint32_t ww = (B_TILE_U32 == 32 || lane < B_TILE_U32) ? moe_ld_w<EVICT_FIRST>(tp + (size_t)t * B_TILE_U32 + lane, l2_pol) : 0u;
                half2 f0[2], f1[2];
                es_dq_shfl<B, cb>(ww, lane, f0, f1);
                accum_h2(t, a0, a1, f0, f1);
            }
            if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
        }
    }
}

template <int B, int cb, int WNT, int WK = 8, bool USE_H2_ACC = true, bool EVICT_FIRST = false>
__device__ __forceinline__ void moe_splitk_shfl_step(
    const uint32_t* __restrict__ w_trellis,
    const half2* __restrict__ sh_x,
    int kt_base,
    int chunk_kt,
    int nt_base,
    int ntiles,
    int warp,
    int lane,
    int kl,
    float acc0[WNT],
    float acc1[WNT])
{
    moe_chunk_shfl_loop<B, cb, WNT, WK, USE_H2_ACC, EVICT_FIRST>(
        w_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
}

template <int B, int cb, int WNT, int WK = 8, bool USE_H2_ACC = true, bool EVICT_FIRST = false>
__device__ __forceinline__ void moe_down_shfl_step(
    const uint32_t* __restrict__ d_trellis,
    const half2* __restrict__ sh_x,
    int kt_base,
    int chunk_kt,
    int nt_base,
    int ntiles,
    int warp,
    int lane,
    int kl,
    float acc0[WNT],
    float acc1[WNT])
{
    moe_chunk_shfl_loop<B, cb, WNT, WK, USE_H2_ACC, EVICT_FIRST>(
        d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
}

__device__ __forceinline__ void moe_finalize_svh_warp(
    const float sh_red[8][132],
    const half* __restrict__ svh,
    int32_t n0,
    int32_t lane,
    float out_vals[4])
{
    constexpr float r_scale = 0.088388347648f;
    int c = lane * 4;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        v0 += sh_red[w][c + 0];
        v1 += sh_red[w][c + 1];
        v2 += sh_red[w][c + 2];
        v3 += sh_red[w][c + 3];
    }
    if (svh) {
        moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
        es_half4 sc = ((const es_half4*)(svh + n0))[lane];
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        v0 *= sc0.x;
        v1 *= sc0.y;
        v2 *= sc1.x;
        v3 *= sc1.y;
    }
    out_vals[0] = v0;
    out_vals[1] = v1;
    out_vals[2] = v2;
    out_vals[3] = v3;
}

__device__ __forceinline__ void moe_finalize_svh_128(
    const float sh_in[128],
    const half* __restrict__ svh,
    int32_t n0,
    int32_t lane,
    float out_vals[4])
{
    constexpr float r_scale = 0.088388347648f;
    int c = lane * 4;
    float v0 = sh_in[c + 0];
    float v1 = sh_in[c + 1];
    float v2 = sh_in[c + 2];
    float v3 = sh_in[c + 3];
    if (svh) {
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        es_half4 sc = ((const es_half4*)(svh + n0))[lane];
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        v0 = (h0 * r_scale) * sc0.x;
        v1 = (h1 * r_scale) * sc0.y;
        v2 = (h2 * r_scale) * sc1.x;
        v3 = (h3 * r_scale) * sc1.y;
    }
    out_vals[0] = v0;
    out_vals[1] = v1;
    out_vals[2] = v2;
    out_vals[3] = v3;
}



[[maybe_unused]] __device__ __forceinline__ void es_mma_m16n8k16(
    float c[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void es_mma_m16n8k16_f16_zero(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z)
    );
}

__device__ __forceinline__ void es_mma_m16n8k16_f16_acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void es_mma_f16_flush(float c[4], uint32_t d0, uint32_t d1) {
    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
    c[0] += f01.x;
    c[1] += f01.y;
    c[2] += f23.x;
    c[3] += f23.y;
}

struct MoeRuntimeWorkspace {
    int32_t* counts = nullptr;
    int32_t* offsets = nullptr;
    int32_t* write_pos = nullptr;
    int32_t* d_num_tiles = nullptr;
    int32_t* sorted_pairs = nullptr;
    int32_t* tile_eid = nullptr;
    int32_t* tile_start = nullptr;
    int32_t* tile_len = nullptr;
    int32_t cap_pairs = 0;
    int32_t* dec_sorted_pairs = nullptr;
    int32_t* dec_tile_eid = nullptr;
    int32_t* dec_tile_start = nullptr;
    int32_t* dec_tile_len = nullptr;
    int32_t dec_cap_pairs = 0;
    int32_t* prefill_sorted_pairs = nullptr;
    int32_t* prefill_tile_eid = nullptr;
    int32_t* prefill_tile_start = nullptr;
    int32_t* prefill_tile_len = nullptr;
    int32_t prefill_cap_pairs = 0;
    float* out_f32 = nullptr;
    size_t cap_out_f32 = 0;
    float* dec_out_f32 = nullptr;
    size_t dec_cap_out_f32 = 0;
    float* prefill_out_f32 = nullptr;
    size_t prefill_cap_out_f32 = 0;
    float* decode_det_partials = nullptr;
    size_t cap_decode_det_partials = 0;
    half* prefill_det_partials = nullptr;
    size_t cap_prefill_det_partials = 0;
    half* dec_prefill_det_partials = nullptr;
    size_t dec_cap_prefill_det_partials = 0;
    half* prefill_grow_det_partials = nullptr;
    size_t prefill_cap_grow_det_partials = 0;

    // Grouped-cuBLAS MoE prefill workspace (rows >= 512, uniform & mixed bpw).
    half* cublas_x_buf = nullptr;
    size_t cap_cublas_x = 0;
    half* cublas_inter_buf = nullptr;
    size_t cap_cublas_inter = 0;
    uint8_t* cublas_x_fp8_buf = nullptr;
    size_t cap_cublas_x_fp8 = 0;
    half* cublas_x_up_f16_buf = nullptr;
    size_t cap_cublas_x_up_f16 = 0;
    int32_t* d_batch_eids = nullptr;
    int32_t* d_batch_pair_off = nullptr;
    int32_t* d_batch_loc_off = nullptr;
    int32_t* d_batch_counts = nullptr;
    uint32_t* d_fp8_scales = nullptr;
    void** d_ptr_w = nullptr;
    void** d_ptr_x = nullptr;
    void** d_ptr_gate = nullptr;
    void** d_ptr_up = nullptr;
    std::atomic<bool> pinned_by_graph{false};
    es_internal::EsRetiredBuf** dev_retired = nullptr;
    std::mutex* dev_retired_mu = nullptr;
    int owner_dev = 0;

    void retire_or_free(void* p) {
        if (!p) return;
        const bool must_retire =
            pinned_by_graph.load(std::memory_order_acquire) ||
            (es_internal::es_dev_active_captured_graphs(owner_dev) > 0);
        if (must_retire) {
            if (!dev_retired || !dev_retired_mu) {
                fprintf(stderr,
                        "[moe_ws] retire_or_free: missing retired list/mutex on dev=%d; leaking ptr safely rather than UAF\n",
                        owner_dev);
                return;
            }
            std::lock_guard<std::mutex> lock(*dev_retired_mu);
            es_internal::moe_retire_or_free_ptr(p, owner_dev, dev_retired, true);
        } else {
            es_internal::moe_retire_or_free_ptr(p, owner_dev, nullptr, false);
        }
    }

    void destroy(int dev, es_internal::EsRetiredBuf** retired_head, bool must_retire) {
        auto rf = [&](auto*& p) {
            if (p) {
                es_internal::moe_retire_or_free_ptr(p, dev, retired_head, must_retire);
                p = nullptr;
            }
        };
        rf(counts);
        rf(offsets);
        rf(write_pos);
        rf(d_num_tiles);
        rf(dec_sorted_pairs);
        rf(dec_tile_eid);
        rf(dec_tile_start);
        rf(dec_tile_len);
        rf(prefill_sorted_pairs);
        rf(prefill_tile_eid);
        rf(prefill_tile_start);
        rf(prefill_tile_len);
        rf(dec_out_f32);
        rf(prefill_out_f32);
        rf(decode_det_partials);
        rf(dec_prefill_det_partials);
        rf(prefill_grow_det_partials);
        rf(cublas_x_buf);
        rf(cublas_inter_buf);
        rf(cublas_x_fp8_buf);
        rf(cublas_x_up_f16_buf);
        rf(d_batch_eids);
        rf(d_batch_pair_off);
        rf(d_batch_loc_off);
        rf(d_batch_counts);
        rf(d_fp8_scales);
        rf(d_ptr_w);
        rf(d_ptr_x);
        rf(d_ptr_gate);
        rf(d_ptr_up);
        sorted_pairs = nullptr;
        tile_eid = nullptr;
        tile_start = nullptr;
        tile_len = nullptr;
        cap_pairs = 0;
        dec_cap_pairs = 0;
        prefill_cap_pairs = 0;
        out_f32 = nullptr;
        cap_out_f32 = 0;
        dec_cap_out_f32 = 0;
        prefill_cap_out_f32 = 0;
        cap_decode_det_partials = 0;
        prefill_det_partials = nullptr;
        cap_prefill_det_partials = 0;
        dec_cap_prefill_det_partials = 0;
        prefill_cap_grow_det_partials = 0;
        cap_cublas_x = 0;
        cap_cublas_inter = 0;
        cap_cublas_x_fp8 = 0;
        cap_cublas_x_up_f16 = 0;
        pinned_by_graph.store(false, std::memory_order_release);
        dev_retired = nullptr;
        dev_retired_mu = nullptr;
        owner_dev = 0;
    }

    static cudaError_t check_not_capturing(const char* op, cudaStream_t s) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaError_t cap_err = cudaStreamIsCapturing(s, &cap_status);
        if (cap_err != cudaSuccess) {
            fprintf(stderr, "[moe_ws] %s: cudaStreamIsCapturing failed: %s\n",
                    op, cudaGetErrorString(cap_err));
            return cap_err;
        }
        if (cap_status != cudaStreamCaptureStatusNone) {
            fprintf(stderr, "[moe_ws] %s: refusing workspace alloc/sync during stream capture\n", op);
            return cudaErrorStreamCaptureUnsupported;
        }
        return cudaSuccess;
    }

    static cudaError_t sync_stream_before_free(const char* op, cudaStream_t s) {
        cudaError_t cap_err = check_not_capturing(op, s);
        if (cap_err != cudaSuccess) return cap_err;
        cudaError_t sync_err = cudaStreamSynchronize(s);
        if (sync_err != cudaSuccess) {
            fprintf(stderr, "[moe_ws] %s: cudaStreamSynchronize failed: %s\n",
                    op, cudaGetErrorString(sync_err));
        }
        return sync_err;
    }

    cudaError_t ensure_fp8_batch(
        size_t need_x_f16_halfs,
        size_t need_x_up_f16_halfs,
        size_t need_x_fp8_bytes,
        size_t need_inter_halfs,
        cudaStream_t s)
    {
        cudaError_t err = ensure_cublas_batch(need_x_f16_halfs, need_inter_halfs, s);
        if (err != cudaSuccess) return err;
        const bool grow_fp8 = (need_x_fp8_bytes > cap_cublas_x_fp8 || !cublas_x_fp8_buf);
        const bool grow_up = (need_x_up_f16_halfs > 0 &&
                              (need_x_up_f16_halfs > cap_cublas_x_up_f16 || !cublas_x_up_f16_buf));
        if (!d_batch_counts || grow_fp8 || grow_up) {
            err = check_not_capturing("ensure_fp8_batch", s);
            if (err != cudaSuccess) return err;
        }
        size_t up_bytes = 0;
        if (!es_internal::moe_checked_mul_sz(need_x_up_f16_halfs, sizeof(half), &up_bytes)) {
            return cudaErrorMemoryAllocation;
        }
        int32_t* new_counts = nullptr;
        uint32_t* new_scales = nullptr;
        uint8_t* new_fp8 = nullptr;
        half* new_up = nullptr;
        auto rollback = [&]() {
            if (new_counts) (void)cudaFree(new_counts);
            if (new_scales) (void)cudaFree(new_scales);
            if (new_fp8) (void)cudaFree(new_fp8);
            if (new_up) (void)cudaFree(new_up);
        };
        if (!d_batch_counts) {
            err = cudaMalloc(&new_counts, MOE_MAX_EXPERTS * sizeof(int32_t));
            if (err != cudaSuccess) { rollback(); return err; }
            err = cudaMalloc(&new_scales, 8 * sizeof(uint32_t));
            if (err != cudaSuccess) { rollback(); return err; }
        }
        if (grow_fp8) {
            err = cudaMalloc(&new_fp8, need_x_fp8_bytes);
            if (err != cudaSuccess) { rollback(); return err; }
        }
        if (grow_up) {
            err = cudaMalloc(&new_up, up_bytes);
            if (err != cudaSuccess) { rollback(); return err; }
        }
        if ((grow_fp8 && cublas_x_fp8_buf) || (grow_up && cublas_x_up_f16_buf)) {
            err = sync_stream_before_free("ensure_fp8_batch", s);
            if (err != cudaSuccess) { rollback(); return err; }
        }
        if (new_counts) {
            d_batch_counts = new_counts;
            d_fp8_scales = new_scales;
        }
        if (grow_fp8) {
            retire_or_free(cublas_x_fp8_buf);
            cublas_x_fp8_buf = new_fp8;
            cap_cublas_x_fp8 = need_x_fp8_bytes;
        }
        if (grow_up) {
            retire_or_free(cublas_x_up_f16_buf);
            cublas_x_up_f16_buf = new_up;
            cap_cublas_x_up_f16 = need_x_up_f16_halfs;
        }
        return cudaSuccess;
    }

    cudaError_t ensure_cublas_batch(size_t need_x_halfs, size_t need_inter_halfs, cudaStream_t s) {
        cudaError_t err = check_not_capturing("ensure_cublas_batch", s);
        if (err != cudaSuccess) return err;
        int32_t* new_eids = nullptr;
        int32_t* new_pair_off = nullptr;
        int32_t* new_loc_off = nullptr;
        void** new_ptr_w = nullptr;
        void** new_ptr_x = nullptr;
        void** new_ptr_gate = nullptr;
        void** new_ptr_up = nullptr;
        half* new_x = nullptr;
        half* new_inter = nullptr;
        auto rollback = [&]() {
            if (new_eids) (void)cudaFree(new_eids);
            if (new_pair_off) (void)cudaFree(new_pair_off);
            if (new_loc_off) (void)cudaFree(new_loc_off);
            if (new_ptr_w) (void)cudaFree(new_ptr_w);
            if (new_ptr_x) (void)cudaFree(new_ptr_x);
            if (new_ptr_gate) (void)cudaFree(new_ptr_gate);
            if (new_ptr_up) (void)cudaFree(new_ptr_up);
            if (new_x) (void)cudaFree(new_x);
            if (new_inter) (void)cudaFree(new_inter);
        };
        if (!d_batch_eids) {
            if ((err = cudaMalloc(&new_eids, MOE_MAX_EXPERTS * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_pair_off, MOE_MAX_EXPERTS * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_loc_off, (2 * MOE_MAX_EXPERTS) * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_ptr_w, MOE_MAX_EXPERTS * sizeof(void*))) != cudaSuccess ||
                (err = cudaMalloc(&new_ptr_x, MOE_MAX_EXPERTS * sizeof(void*))) != cudaSuccess ||
                (err = cudaMalloc(&new_ptr_gate, MOE_MAX_EXPERTS * sizeof(void*))) != cudaSuccess ||
                (err = cudaMalloc(&new_ptr_up, MOE_MAX_EXPERTS * sizeof(void*))) != cudaSuccess) {
                rollback();
                return err;
            }
        }
        size_t x_bytes = 0, inter_bytes = 0;
        if (!es_internal::moe_checked_mul_sz(need_x_halfs, sizeof(half), &x_bytes) ||
            !es_internal::moe_checked_mul_sz(need_inter_halfs, sizeof(half), &inter_bytes)) {
            rollback();
            return cudaErrorMemoryAllocation;
        }
        const bool grow_x = (need_x_halfs > cap_cublas_x || !cublas_x_buf);
        if (grow_x) {
            err = cudaMalloc(&new_x, x_bytes);
            if (err != cudaSuccess) { rollback(); return err; }
        }
        const bool grow_inter = (need_inter_halfs > cap_cublas_inter || !cublas_inter_buf);
        if (grow_inter) {
            err = cudaMalloc(&new_inter, inter_bytes);
            if (err != cudaSuccess) { rollback(); return err; }
        }
        if ((grow_x && cublas_x_buf) || (grow_inter && cublas_inter_buf)) {
            err = sync_stream_before_free("ensure_cublas_batch", s);
            if (err != cudaSuccess) { rollback(); return err; }
        }
        if (new_eids) {
            d_batch_eids = new_eids;
            d_batch_pair_off = new_pair_off;
            d_batch_loc_off = new_loc_off;
            d_ptr_w = new_ptr_w;
            d_ptr_x = new_ptr_x;
            d_ptr_gate = new_ptr_gate;
            d_ptr_up = new_ptr_up;
        }
        if (grow_x) {
            retire_or_free(cublas_x_buf);
            cublas_x_buf = new_x;
            cap_cublas_x = need_x_halfs;
        }
        if (grow_inter) {
            retire_or_free(cublas_inter_buf);
            cublas_inter_buf = new_inter;
            cap_cublas_inter = need_inter_halfs;
        }
        return cudaSuccess;
    }

    cudaError_t ensure_out_f32(size_t need_floats, cudaStream_t s) {
        size_t need_bytes = 0;
        if (!es_internal::moe_checked_mul_sz(need_floats, sizeof(float), &need_bytes)) return cudaErrorMemoryAllocation;
        if (!dec_out_f32) {
            cudaError_t cap_err = check_not_capturing("ensure_out_f32", s);
            if (cap_err != cudaSuccess) return cap_err;
            size_t init_cap = need_floats < 65536 ? 65536 : need_floats;
            size_t init_bytes = 0;
            if (!es_internal::moe_checked_mul_sz(init_cap, sizeof(float), &init_bytes)) return cudaErrorMemoryAllocation;
            cudaError_t err = cudaMalloc(&dec_out_f32, init_bytes);
            if (err != cudaSuccess) return err;
            dec_cap_out_f32 = init_cap;
        }
        if (need_floats <= dec_cap_out_f32) {
            out_f32 = dec_out_f32;
            cap_out_f32 = dec_cap_out_f32;
            return cudaSuccess;
        }
        if (need_floats > prefill_cap_out_f32 || !prefill_out_f32) {
            cudaError_t err = check_not_capturing("ensure_out_f32", s);
            if (err != cudaSuccess) return err;
            float* new_buf = nullptr;
            err = cudaMalloc(&new_buf, need_bytes);
            if (err != cudaSuccess) return err;
            if (prefill_out_f32) {
                err = sync_stream_before_free("ensure_out_f32", s);
                if (err != cudaSuccess) { (void)cudaFree(new_buf); return err; }
                retire_or_free(prefill_out_f32);
            }
            prefill_out_f32 = new_buf;
            prefill_cap_out_f32 = need_floats;
        }
        out_f32 = prefill_out_f32;
        cap_out_f32 = prefill_cap_out_f32;
        return cudaSuccess;
    }

    cudaError_t ensure_decode_det_partials(size_t need_floats, cudaStream_t s) {
        if (decode_det_partials != nullptr) {
            return (need_floats <= cap_decode_det_partials) ? cudaSuccess : cudaErrorMemoryAllocation;
        }
        cudaError_t cap_err = check_not_capturing("ensure_decode_det_partials", s);
        if (cap_err != cudaSuccess) return cap_err;
        size_t new_cap = need_floats < 1048576 ? 1048576 : need_floats;
        size_t new_bytes = 0;
        if (!es_internal::moe_checked_mul_sz(new_cap, sizeof(float), &new_bytes)) return cudaErrorMemoryAllocation;
        cudaError_t err = cudaMalloc(&decode_det_partials, new_bytes);
        if (err != cudaSuccess) return err;
        cap_decode_det_partials = new_cap;
        return cudaSuccess;
    }

    cudaError_t ensure_prefill_det_partials(size_t need_halfs, cudaStream_t s) {
        size_t need_bytes = 0;
        if (!es_internal::moe_checked_mul_sz(need_halfs, sizeof(half), &need_bytes)) return cudaErrorMemoryAllocation;
        if (!dec_prefill_det_partials) {
            cudaError_t cap_err = check_not_capturing("ensure_prefill_det_partials", s);
            if (cap_err != cudaSuccess) return cap_err;
            size_t init_cap = need_halfs < 524288 ? 524288 : need_halfs;
            size_t init_bytes = 0;
            if (!es_internal::moe_checked_mul_sz(init_cap, sizeof(half), &init_bytes)) return cudaErrorMemoryAllocation;
            cudaError_t err = cudaMalloc(&dec_prefill_det_partials, init_bytes);
            if (err != cudaSuccess) return err;
            dec_cap_prefill_det_partials = init_cap;
        }
        if (need_halfs <= dec_cap_prefill_det_partials) {
            prefill_det_partials = dec_prefill_det_partials;
            cap_prefill_det_partials = dec_cap_prefill_det_partials;
            return cudaSuccess;
        }
        if (need_halfs > prefill_cap_grow_det_partials || !prefill_grow_det_partials) {
            cudaError_t err = check_not_capturing("ensure_prefill_det_partials", s);
            if (err != cudaSuccess) return err;
            half* new_buf = nullptr;
            err = cudaMalloc(&new_buf, need_bytes);
            if (err != cudaSuccess) return err;
            if (prefill_grow_det_partials) {
                err = sync_stream_before_free("ensure_prefill_det_partials", s);
                if (err != cudaSuccess) { (void)cudaFree(new_buf); return err; }
                retire_or_free(prefill_grow_det_partials);
            }
            prefill_grow_det_partials = new_buf;
            prefill_cap_grow_det_partials = need_halfs;
        }
        prefill_det_partials = prefill_grow_det_partials;
        cap_prefill_det_partials = prefill_cap_grow_det_partials;
        return cudaSuccess;
    }

    cudaError_t ensure_group(int32_t total_pairs, cudaStream_t s = nullptr) {
        if (total_pairs <= 0) return cudaErrorInvalidValue;
        size_t tp_bytes = 0;
        if (!es_internal::moe_checked_mul_sz((size_t)total_pairs, sizeof(int32_t), &tp_bytes)) return cudaErrorMemoryAllocation;
        if (!counts || !dec_sorted_pairs) {
            cudaError_t cap_err = check_not_capturing("ensure_group", s);
            if (cap_err != cudaSuccess) return cap_err;
        }
        if (!counts) {
            int32_t* new_counts = nullptr;
            int32_t* new_offsets = nullptr;
            int32_t* new_write_pos = nullptr;
            int32_t* new_num_tiles = nullptr;
            cudaError_t err = cudaSuccess;
            if ((err = cudaMalloc(&new_counts, MOE_MAX_EXPERTS * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_offsets, (MOE_MAX_EXPERTS + 1) * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_write_pos, MOE_MAX_EXPERTS * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_num_tiles, sizeof(int32_t))) != cudaSuccess) {
                if (new_counts) (void)cudaFree(new_counts);
                if (new_offsets) (void)cudaFree(new_offsets);
                if (new_write_pos) (void)cudaFree(new_write_pos);
                if (new_num_tiles) (void)cudaFree(new_num_tiles);
                return err;
            }
            counts = new_counts;
            offsets = new_offsets;
            write_pos = new_write_pos;
            d_num_tiles = new_num_tiles;
        }
        if (!dec_sorted_pairs) {
            int32_t init_cap = total_pairs < 4096 ? 4096 : total_pairs;
            int32_t* new_sp = nullptr;
            int32_t* new_eid = nullptr;
            int32_t* new_st = nullptr;
            int32_t* new_len = nullptr;
            cudaError_t err = cudaSuccess;
            if ((err = cudaMalloc(&new_sp, (size_t)init_cap * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_eid, (size_t)init_cap * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_st, (size_t)init_cap * sizeof(int32_t))) != cudaSuccess ||
                (err = cudaMalloc(&new_len, (size_t)init_cap * sizeof(int32_t))) != cudaSuccess) {
                if (new_sp) (void)cudaFree(new_sp);
                if (new_eid) (void)cudaFree(new_eid);
                if (new_st) (void)cudaFree(new_st);
                if (new_len) (void)cudaFree(new_len);
                return err;
            }
            dec_sorted_pairs = new_sp;
            dec_tile_eid = new_eid;
            dec_tile_start = new_st;
            dec_tile_len = new_len;
            dec_cap_pairs = init_cap;
        }
        if (total_pairs <= dec_cap_pairs) {
            sorted_pairs = dec_sorted_pairs;
            tile_eid = dec_tile_eid;
            tile_start = dec_tile_start;
            tile_len = dec_tile_len;
            cap_pairs = dec_cap_pairs;
            return cudaSuccess;
        }
        if (total_pairs > prefill_cap_pairs || !prefill_sorted_pairs) {
            cudaError_t err = check_not_capturing("ensure_group", s);
            if (err != cudaSuccess) return err;
            int32_t* new_sp = nullptr;
            int32_t* new_eid = nullptr;
            int32_t* new_st = nullptr;
            int32_t* new_len = nullptr;
            auto rollback_prefill = [&]() {
                if (new_sp) (void)cudaFree(new_sp);
                if (new_eid) (void)cudaFree(new_eid);
                if (new_st) (void)cudaFree(new_st);
                if (new_len) (void)cudaFree(new_len);
            };
            if ((err = cudaMalloc(&new_sp, tp_bytes)) != cudaSuccess ||
                (err = cudaMalloc(&new_eid, tp_bytes)) != cudaSuccess ||
                (err = cudaMalloc(&new_st, tp_bytes)) != cudaSuccess ||
                (err = cudaMalloc(&new_len, tp_bytes)) != cudaSuccess) {
                rollback_prefill();
                return err;
            }
            if (prefill_sorted_pairs || prefill_tile_eid || prefill_tile_start || prefill_tile_len) {
                err = sync_stream_before_free("ensure_group", s);
                if (err != cudaSuccess) {
                    rollback_prefill();
                    return err;
                }
            }
            retire_or_free(prefill_sorted_pairs);
            retire_or_free(prefill_tile_eid);
            retire_or_free(prefill_tile_start);
            retire_or_free(prefill_tile_len);
            prefill_sorted_pairs = new_sp;
            prefill_tile_eid = new_eid;
            prefill_tile_start = new_st;
            prefill_tile_len = new_len;
            prefill_cap_pairs = total_pairs;
        }
        sorted_pairs = prefill_sorted_pairs;
        tile_eid = prefill_tile_eid;
        tile_start = prefill_tile_start;
        tile_len = prefill_tile_len;
        cap_pairs = prefill_cap_pairs;
        return cudaSuccess;
    }
};


namespace es_internal {

struct MoeStaticBufs {
    float* splitk_partials;
    float* decode_out_f32;
    int* down_done;
};

bool get_moe_static_bufs_stream(MoeStaticBufs* out, cudaStream_t stream);
bool get_moe_static_bufs(MoeStaticBufs* out);

cudaError_t launch_exl3_reconstruct_fp8_batch_bits(
    int32_t cb,
    dim3 grid, dim3 block, cudaStream_t stream,
    const void* const* d_trellis_arr, const int32_t* d_batch_eids,
    void* W_fp8_base, int32_t k_dim, int32_t n_dim, int32_t bits,
    const uint8_t* d_bpw = nullptr);

cudaError_t launch_moe_gu_grouped(
    int32_t bits, int32_t cb,
    cudaStream_t stream,
    dim3 gu_grid,
    const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw);

cudaError_t launch_moe_dn_grouped(
    int32_t bits, int32_t cb,
    cudaStream_t stream,
    dim3 dn_grid,
    const MoeRuntimeWorkspace& ws,
    const half* act_buf, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* det_partials = nullptr);

cudaError_t launch_moe_gu_decode(
    int32_t bits, int32_t cb,
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw);

cudaError_t launch_moe_dn_decode(
    int32_t bits, int32_t cb, int32_t split_k,
    cudaStream_t stream,
    dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* fused_out_f16 = nullptr,
    int* done_counters = nullptr,
    float* det_partials = nullptr);

cudaError_t launch_moe_gu_splitk_finalize(
    int32_t split_k,
    cudaStream_t stream,
    dim3 fin_grid,
    const float* partials,
    const int32_t* d_expert_ids,
    const float* d_weights,
    const void* const* d_gate_svh,
    const void* const* d_up_svh,
    half* act_buf,
    int32_t inter_dim,
    int32_t top_k);

cudaError_t launch_moe_det_reduce_f16_to_f16(
    const half* det_partials,
    const int32_t* d_expert_ids,
    const float* d_weights,
    half* out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t hidden_dim,
    cudaStream_t stream);

// MoeDetScratchTable and get_moe_det_scratch live in moe_workspace_lifecycle.cuh.

cudaError_t launch_moe_det_reduce_to_f32(
    const float* det_partials,
    float* out_f32,
    int32_t hidden_dim,
    int32_t dn_nchunks,
    int32_t total_contributors,
    int32_t rows,
    cudaStream_t stream);

cudaError_t launch_moe_svh_scatter_add_padded_f16(
    cudaStream_t stream,
    const half* down_out,
    const float* d_weights,
    const int32_t* sorted_pairs,
    const int32_t* d_batch_eids,
    const int32_t* d_batch_pair_off,
    const int32_t* d_batch_counts,
    const void* const* d_down_svh,
    half* out_f16,
    int32_t B,
    int32_t max_c,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k,
    half* det_partials = nullptr);

}  // namespace es_internal
