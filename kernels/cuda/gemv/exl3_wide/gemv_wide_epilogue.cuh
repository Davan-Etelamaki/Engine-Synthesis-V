#pragma once
#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "common/es_l2_hint.cuh"
#include "gemv_wide_decode.cuh"
#include "gemv_wide_tiles.cuh"

template <int bits, int cb, int WK = 4, bool HAS_SUH = true>
__device__ __forceinline__ void exl3_mma_z_nt8_compute_r8(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    int32_t cur_rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_base,
    Exl3MmaSmem& sh,
    float acc[8][2][2],
    int32_t k_start,
    int32_t k_end)
{
    static_assert(bits == 3 || bits == 4 || bits == 5 || bits == 6,
                  "exl3_mma_z_nt8_compute_r8 supports bits in {3, 4, 5, 6}");
    constexpr int NT = 8;
    constexpr int TILE_U32 = 8 * bits;
    constexpr int LW = es_lw<bits>();
    constexpr int SR = NT * LW;
    constexpr float r_scale = 0.088388347648f;

    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            acc[i][h][0] = 0.0f;
            acc[i][h][1] = 0.0f;
        }
    }

    if (k_start < k_end) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int ntiles = n_dim >> 4;
        const size_t slice_stride = (size_t)ntiles * TILE_U32;
        const uint64_t l2_pol = es_evict_first_policy();

        const int r0 = (g < cur_rows) ? g : (cur_rows - 1);

        int word0 = 0, offset0 = 0;
        es_lane_start<bits>(lane, word0, offset0);
        (void)offset0;
        int widx[LW];
        #pragma unroll
        for (int q = 0; q < LW; ++q) {
            const int wi = word0 + q;
            widx[q] = (wi >= TILE_U32) ? (wi - TILE_U32) : wi;
        }

        auto load_step_z = [&](const uint32_t* tp, uint32_t (&buf)[SR]) {
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint32_t* tjp = tp + (size_t)j * TILE_U32;
                #pragma unroll
                for (int q = 0; q < LW; ++q) {
                    buf[j * LW + q] = es_ld_l1_evict_first_u32(tjp + widx[q], l2_pol);
                }
            }
        };

        auto mma_tile_cs = [&](int j, const uint32_t a[4], const half2 f0[2], const half2 f1[2], float cs) {
            uint32_t b0[2] = {
                *reinterpret_cast<const uint32_t*>(&f0[0]),
                *reinterpret_cast<const uint32_t*>(&f0[1])
            };
            uint32_t b1[2] = {
                *reinterpret_cast<const uint32_t*>(&f1[0]),
                *reinterpret_cast<const uint32_t*>(&f1[1])
            };
            if (__builtin_expect(cs == 1.0f, 1)) {
                es_mma_m16n8k16_f32_f16_r8(acc[j][0], a, b0);
                es_mma_m16n8k16_f32_f16_r8(acc[j][1], a, b1);
            } else {
                float c0[2] = {0.0f, 0.0f};
                float c1[2] = {0.0f, 0.0f};
                es_mma_m16n8k16_f32_f16_r8(c0, a, b0);
                es_mma_m16n8k16_f32_f16_r8(c1, a, b1);
                acc[j][0][0] = fmaf(c0[0], cs, acc[j][0][0]);
                acc[j][0][1] = fmaf(c0[1], cs, acc[j][0][1]);
                acc[j][1][0] = fmaf(c1[0], cs, acc[j][1][0]);
                acc[j][1][1] = fmaf(c1[1], cs, acc[j][1][1]);
            }
        };
        auto mma_tile = [&](int j, const uint32_t a[4], const half2 f0[2], const half2 f1[2]) {
            mma_tile_cs(j, a, f0, f1, 1.0f);
        };

        if (!HAS_SUH || suh == nullptr) {
            const half* x0 = X + (size_t)r0 * k_dim;
            const int kt_start = k_start >> 4;
            const int num_kt = (k_end - k_start) >> 4;
            const int my_kt = (num_kt > warp) ? ((num_kt - warp + WK - 1) / WK) : 0;
            if (my_kt > 0) {
                const size_t step_u32 = (size_t)WK * slice_stride;
                const uint32_t* bp = B32 + ((size_t)(kt_start + warp) * ntiles + nt_base) * TILE_U32;

                if constexpr (bits == 3) {
                    const int w0 = widx[0];
                    const int w1 = widx[1];
                    uint32_t* sh_s0 = reinterpret_cast<uint32_t*>(&sh) + warp * 192;
                    uint32_t* sh_s1 = sh_s0 + 96;
                    if ((((uintptr_t)B32) & 15u) == 0u) {
                        const uint32_t* p = bp + lane * 4;
                        if (lane < 24) {
                            reinterpret_cast<uint4*>(sh_s0)[lane] = es_ld_evict_first_u32x4(p, l2_pol);
                        }
                        __syncwarp();
                        #pragma unroll 1
                        for (int i = 0; i < my_kt; ++i) {
                            uint4 q1 = (lane < 24) ? es_ld_evict_first_u32x4(p + 96, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                            const int kt = kt_start + warp + i * WK;
                            uint32_t a[4] = {
                                *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t),
                                0u,
                                *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8),
                                0u
                            };
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t* tile_s = sh_s0 + j * 24;
                                uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                                half2 f0[2], f1[2];
                                es_decode_lane_z<3, cb>(w, lane, f0, f1);
                                mma_tile(j, a, f0, f1);
                            }
                            if (lane < 24) {
                                reinterpret_cast<uint4*>(sh_s1)[lane] = q1;
                            }
                            __syncwarp();
                            p += step_u32;
                            uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
                            if (i + 1 < my_kt && lane < 24) {
                                q0 = es_ld_evict_first_u32x4(p, l2_pol);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t* tile_s = sh_s1 + j * 24;
                                uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                                half2 f0[2], f1[2];
                                es_decode_lane_z<3, cb>(w, lane, f0, f1);
                                mma_tile(4 + j, a, f0, f1);
                            }
                            if (i + 1 < my_kt) {
                                if (lane < 24) {
                                    reinterpret_cast<uint4*>(sh_s0)[lane] = q0;
                                }
                                __syncwarp();
                            }
                        }
                    } else {
                        const uint32_t* p = bp + lane;
                        sh_s0[lane + 0 * 32] = es_ld_evict_first_u32(p + 0 * 32, l2_pol);
                        sh_s0[lane + 1 * 32] = es_ld_evict_first_u32(p + 1 * 32, l2_pol);
                        sh_s0[lane + 2 * 32] = es_ld_evict_first_u32(p + 2 * 32, l2_pol);
                        __syncwarp();
                        #pragma unroll 1
                        for (int i = 0; i < my_kt; ++i) {
                            uint32_t r3 = es_ld_evict_first_u32(p + 3 * 32, l2_pol);
                            uint32_t r4 = es_ld_evict_first_u32(p + 4 * 32, l2_pol);
                            uint32_t r5 = es_ld_evict_first_u32(p + 5 * 32, l2_pol);
                            const int kt = kt_start + warp + i * WK;
                            uint32_t a[4] = {
                                *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t),
                                0u,
                                *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8),
                                0u
                            };
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t* tile_s = sh_s0 + j * 24;
                                uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                                half2 f0[2], f1[2];
                                es_decode_lane_z<3, cb>(w, lane, f0, f1);
                                mma_tile(j, a, f0, f1);
                            }
                            sh_s1[lane + 0 * 32] = r3;
                            sh_s1[lane + 1 * 32] = r4;
                            sh_s1[lane + 2 * 32] = r5;
                            __syncwarp();
                            p += step_u32;
                            uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
                            if (i + 1 < my_kt) {
                                r0 = es_ld_evict_first_u32(p + 0 * 32, l2_pol);
                                r1 = es_ld_evict_first_u32(p + 1 * 32, l2_pol);
                                r2 = es_ld_evict_first_u32(p + 2 * 32, l2_pol);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t* tile_s = sh_s1 + j * 24;
                                uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                                half2 f0[2], f1[2];
                                es_decode_lane_z<3, cb>(w, lane, f0, f1);
                                mma_tile(4 + j, a, f0, f1);
                            }
                            if (i + 1 < my_kt) {
                                sh_s0[lane + 0 * 32] = r0;
                                sh_s0[lane + 1 * 32] = r1;
                                sh_s0[lane + 2 * 32] = r2;
                                __syncwarp();
                            }
                        }
                    }
                } else if constexpr (bits == 4) {
                    if ((((uintptr_t)B32) & 15u) == 0u) {
                        uint4 v0 = es_ld_evict_first_u32x4(bp + lane * 4, l2_pol);
                        uint4 v1 = es_ld_evict_first_u32x4(bp + 128 + lane * 4, l2_pol);
                        #pragma unroll 1
                        for (int i = 0; i < my_kt; ++i) {
                            uint4 nxt0 = make_uint4(0u, 0u, 0u, 0u);
                            uint4 nxt1 = make_uint4(0u, 0u, 0u, 0u);
                            if (i + 1 < my_kt) {
                                const uint32_t* tp_nxt = bp + (size_t)(i + 1) * step_u32;
                                nxt0 = es_ld_evict_first_u32x4(tp_nxt + lane * 4, l2_pol);
                                nxt1 = es_ld_evict_first_u32x4(tp_nxt + 128 + lane * 4, l2_pol);
                            }
                            const int kt = kt_start + warp + i * WK;
                            uint32_t a[4] = {
                                *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t),
                                0u,
                                *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8),
                                0u
                            };
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                half2 f0[2], f1[2];
                                es_dq_shfl<4, cb>(es_shfl_u32x4_word(v0, j, lane), lane, f0, f1);
                                mma_tile(j, a, f0, f1);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                half2 f0[2], f1[2];
                                es_dq_shfl<4, cb>(es_shfl_u32x4_word(v1, j, lane), lane, f0, f1);
                                mma_tile(4 + j, a, f0, f1);
                            }
                            if (i + 1 < my_kt) {
                                v0 = nxt0;
                                v1 = nxt1;
                            }
                        }
                    } else {
                        uint32_t raw[NT];
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            raw[j] = es_ld_evict_first_u32(bp + j * 32 + lane, l2_pol);
                        }
                        #pragma unroll 1
                        for (int i = 0; i < my_kt; ++i) {
                            uint32_t nxt[NT];
                            if (i + 1 < my_kt) {
                                const uint32_t* tp_nxt = bp + (size_t)(i + 1) * step_u32;
                                #pragma unroll
                                for (int j = 0; j < NT; ++j) {
                                    nxt[j] = es_ld_evict_first_u32(tp_nxt + j * 32 + lane, l2_pol);
                                }
                            }
                            const int kt = kt_start + warp + i * WK;
                            uint32_t a[4] = {
                                *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t),
                                0u,
                                *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8),
                                0u
                            };
                            #pragma unroll
                            for (int j = 0; j < NT; ++j) {
                                half2 f0[2], f1[2];
                                es_dq_shfl<4, cb>(raw[j], lane, f0, f1);
                                mma_tile(j, a, f0, f1);
                            }
                            if (i + 1 < my_kt) {
                                #pragma unroll
                                for (int j = 0; j < NT; ++j) raw[j] = nxt[j];
                            }
                        }
                    }
                } else {
                    uint32_t cur[SR], nxt[SR];
                    load_step_z(bp, cur);

                    #pragma unroll 1
                    for (int i = 0; i < my_kt; ++i) {
                        const int kt = kt_start + warp + i * WK;
                        uint32_t a[4];
                        a[0] = *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t);
                        a[1] = 0u;
                        a[2] = *reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8);
                        a[3] = 0u;

                        if (i + 1 < my_kt) {
                            load_step_z(bp + (size_t)(i + 1) * step_u32, nxt);
                        }

                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            uint32_t w[LW];
                            #pragma unroll
                            for (int q = 0; q < LW; ++q) w[q] = cur[j * LW + q];
                            half2 f0[2], f1[2];
                            es_decode_lane_z<bits, cb>(w, lane, f0, f1);
                            mma_tile(j, a, f0, f1);
                        }

                        if (i + 1 < my_kt) {
                            #pragma unroll
                            for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
                        }
                    }
                }
            }
        } else if constexpr (HAS_SUH) {
            float* sh_cs = sh.k.cs;
            const size_t step_u32 = (size_t)WK * slice_stride;

            for (int k0 = k_start; k0 < k_end; k0 += 128) {
                es_half4 s = ((const es_half4*)(suh + k0))[lane];
                for (int r = warp; r < cur_rows; r += WK) {
                    es_half4 v = ((const es_half4*)(X + (size_t)r * k_dim + k0))[lane];
                    float v0 = __half2float(__low2half(v.x)) * __half2float(__low2half(s.x));
                    float v1 = __half2float(__high2half(v.x)) * __half2float(__high2half(s.x));
                    float v2 = __half2float(__low2half(v.y)) * __half2float(__low2half(s.y));
                    float v3 = __half2float(__high2half(v.y)) * __half2float(__high2half(s.y));
                    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                    es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                    h0 *= r_scale;
                    h1 *= r_scale;
                    h2 *= r_scale;
                    h3 *= r_scale;
                    float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                    #pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
                    }
                    float inv_s = 1.0f;
                    float out_s = 1.0f;
                    if (__builtin_expect(amax > 2048.0f, 0)) {
                        int e = 0;
                        frexpf(amax / 2048.0f, &e);
                        if (e > 0) {
                            inv_s = ldexpf(1.0f, -e);
                            out_s = ldexpf(1.0f, e);
                        }
                    }
                    if (lane == 0) sh_cs[r] = out_s;
                    v.x = __floats2half2_rn(h0 * inv_s, h1 * inv_s);
                    v.y = __floats2half2_rn(h2 * inv_s, h3 * inv_s);
                    ((es_half4*)(&sh.k.x[r][0]))[lane] = v;
                }
                __syncthreads();

                const int kt_base = (k0 >> 4) + warp;
                const uint32_t* bp = B32 + ((size_t)kt_base * ntiles + nt_base) * TILE_U32;

                if constexpr (bits == 3) {
                    const int w0 = widx[0];
                    const int w1 = widx[1];
                    uint32_t* sh_s0 = reinterpret_cast<uint32_t*>(&sh.k.x[8][0]) + warp * 192;
                    uint32_t* sh_s1 = sh_s0 + 96;
                    const uint32_t* p = bp;
                    const bool aligned16 = ((((uintptr_t)B32) & 15u) == 0u);
                    #pragma unroll 1
                    for (int step = 0; step < 2; ++step) {
                        const int tk = warp + step * WK;
                        const uint32_t a[4] = {
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t]),
                            0u,
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t + 4]),
                            0u
                        };
                        const float cs = sh_cs[r0];
                        if (aligned16) {
                            if (lane < 24) {
                                reinterpret_cast<uint4*>(sh_s0)[lane] = es_ld_evict_first_u32x4(p + lane * 4, l2_pol);
                                reinterpret_cast<uint4*>(sh_s1)[lane] = es_ld_evict_first_u32x4(p + 96 + lane * 4, l2_pol);
                            }
                        } else {
                            sh_s0[lane + 0 * 32] = es_ld_evict_first_u32(p + lane + 0 * 32, l2_pol);
                            sh_s0[lane + 1 * 32] = es_ld_evict_first_u32(p + lane + 1 * 32, l2_pol);
                            sh_s0[lane + 2 * 32] = es_ld_evict_first_u32(p + lane + 2 * 32, l2_pol);
                            sh_s1[lane + 0 * 32] = es_ld_evict_first_u32(p + lane + 3 * 32, l2_pol);
                            sh_s1[lane + 1 * 32] = es_ld_evict_first_u32(p + lane + 4 * 32, l2_pol);
                            sh_s1[lane + 2 * 32] = es_ld_evict_first_u32(p + lane + 5 * 32, l2_pol);
                        }
                        __syncwarp();
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t* tile_s = sh_s0 + j * 24;
                            uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                            half2 f0[2], f1[2];
                            es_decode_lane_z<3, cb>(w, lane, f0, f1);
                            mma_tile_cs(j, a, f0, f1, cs);
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t* tile_s = sh_s1 + j * 24;
                            uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                            half2 f0[2], f1[2];
                            es_decode_lane_z<3, cb>(w, lane, f0, f1);
                            mma_tile_cs(4 + j, a, f0, f1, cs);
                        }
                        p += step_u32;
                    }
                } else if constexpr (bits == 4) {
                    const uint32_t* p = bp;
                    const bool aligned16 = ((((uintptr_t)B32) & 15u) == 0u);
                    #pragma unroll 1
                    for (int step = 0; step < 2; ++step) {
                        const int tk = warp + step * WK;
                        const uint32_t a[4] = {
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t]),
                            0u,
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t + 4]),
                            0u
                        };
                        const float cs = sh_cs[r0];
                        if (aligned16) {
                            uint4 v0 = es_ld_evict_first_u32x4(p + lane * 4, l2_pol);
                            uint4 v1 = es_ld_evict_first_u32x4(p + 128 + lane * 4, l2_pol);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                half2 f0[2], f1[2];
                                es_dq_shfl<4, cb>(es_shfl_u32x4_word(v0, j, lane), lane, f0, f1);
                                mma_tile_cs(j, a, f0, f1, cs);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                half2 f0[2], f1[2];
                                es_dq_shfl<4, cb>(es_shfl_u32x4_word(v1, j, lane), lane, f0, f1);
                                mma_tile_cs(4 + j, a, f0, f1, cs);
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < NT; ++j) {
                                uint32_t raw_j = es_ld_evict_first_u32(p + j * 32 + lane, l2_pol);
                                half2 f0[2], f1[2];
                                es_dq_shfl<4, cb>(raw_j, lane, f0, f1);
                                mma_tile_cs(j, a, f0, f1, cs);
                            }
                        }
                        p += step_u32;
                    }
                } else {
                    const uint32_t* p = bp;
                    #pragma unroll 1
                    for (int step = 0; step < 2; ++step) {
                        const int tk = warp + step * WK;
                        uint32_t cur[SR];
                        load_step_z(p, cur);
                        const uint32_t a[4] = {
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t]),
                            0u,
                            *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t + 4]),
                            0u
                        };
                        const float cs = sh_cs[r0];
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            uint32_t w[LW];
                            #pragma unroll
                            for (int q = 0; q < LW; ++q) w[q] = cur[j * LW + q];
                            half2 f0[2], f1[2];
                            es_decode_lane_z<bits, cb>(w, lane, f0, f1);
                            mma_tile_cs(j, a, f0, f1, cs);
                        }
                        p += step_u32;
                    }
                }
                if (k0 + 128 < k_end) __syncthreads();
            }
        }
        if constexpr (bits == 3) {
            __syncthreads();
        }
    }
}

template <typename StoreRowFn>
__device__ __forceinline__ void exl3_mma_nt8_epilogue(
    const float acc[8][2][4],
    Exl3MmaSmem& sh,
    int& sh_last,
    int32_t m0,
    int32_t cur_rows,
    int32_t total_rows,
    int32_t n0,
    const half* __restrict__ svh,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done,
    int32_t done_idx,
    size_t total_n,
    size_t col_base,
    StoreRowFn store_row,
    const int32_t* __restrict__ row_exp = nullptr,
    float* __restrict__ red_smem = nullptr,
    int32_t red_row_stride = 8,
    float svh_r_scale = 0.088388347648f,
    float plain_scale = 1.0f)
{
    constexpr int WK = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sk = (int)blockIdx.y;
    const int num_sk = (int)gridDim.y;
    auto red_ptr = [&](int w, int r, int c) -> float* {
        return (red_smem != nullptr)
            ? (red_smem + ((size_t)w * (size_t)red_row_stride + (size_t)r) * 132 + c)
            : &sh.red[w][r][c];
    };

    for (int rlo = 0; rlo < cur_rows; rlo += 8) {
        const int rn = (cur_rows - rlo < 8) ? (cur_rows - rlo) : 8;
        __syncthreads();
        if (g < rn) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(red_ptr(warp, g, col)) =
                        (rlo == 0) ? make_float2(acc[i][h][0], acc[i][h][1])
                                   : make_float2(acc[i][h][2], acc[i][h][3]);
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < rn; r += WK) {
            float4 s = *reinterpret_cast<const float4*>(red_ptr(0, r, lane * 4));
            #pragma unroll
            for (int w = 1; w < WK; ++w) {
                const float4 q = *reinterpret_cast<const float4*>(red_ptr(w, r, lane * 4));
                s.x += q.x;
                s.y += q.y;
                s.z += q.z;
                s.w += q.w;
            }
            if (splitk_partials == nullptr) {
                if (row_exp != nullptr) {
                    const int32_t e = row_exp[m0 + rlo + r];
                    if (e > 0) {
                        const float rs = ldexpf(1.0f, e);
                        s.x *= rs;
                        s.y *= rs;
                        s.z *= rs;
                        s.w *= rs;
                    }
                }
                es_half4 outv = exl3_wide_svh_f4_warp0(
                    s.x, s.y, s.z, s.w, svh, n0, lane, svh_r_scale, plain_scale);
                store_row(m0 + rlo + r, outv, lane);
            } else {
                reinterpret_cast<float4*>(
                    splitk_partials + ((size_t)sk * (size_t)total_rows + (size_t)(m0 + rlo + r)) * total_n + col_base)[lane] = s;
            }
        }
    }
    if (splitk_partials == nullptr) {
        __syncthreads();
        return;
    }

    if (splitk_partials != nullptr && splitk_done != nullptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
        if (warp < cur_rows) {
            __threadfence();
        }
#endif
        __syncthreads();
        if (threadIdx.x == 0) {
            sh_last = (es_mma_atom_add_acq_rel_gpu(&splitk_done[done_idx], 1) == num_sk - 1) ? 1 : 0;
        }
        __syncthreads();
        if (sh_last) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
            if (warp < cur_rows) {
                __threadfence();
            }
#endif
            for (int r = warp; r < cur_rows; r += WK) {
                float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll 4
                for (int q = 0; q < num_sk; ++q) {
                    const float4 u = __ldcg(
                        reinterpret_cast<const float4*>(
                            splitk_partials + ((size_t)q * (size_t)total_rows + (size_t)(m0 + r)) * total_n + col_base) + lane);
                    s.x += u.x;
                    s.y += u.y;
                    s.z += u.z;
                    s.w += u.w;
                }
                if (row_exp != nullptr) {
                    const int32_t e = row_exp[m0 + r];
                    if (e > 0) {
                        const float rs = ldexpf(1.0f, e);
                        s.x *= rs;
                        s.y *= rs;
                        s.z *= rs;
                        s.w *= rs;
                    }
                }
                es_half4 outv = exl3_wide_svh_f4_warp0(
                    s.x, s.y, s.z, s.w, svh, n0, lane, svh_r_scale, plain_scale);
                store_row(m0 + r, outv, lane);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                es_mma_st_release_gpu(&splitk_done[done_idx], 0);
            }
        }
        __syncthreads();
    }
}

template <typename StoreRowFn>
__device__ __forceinline__ void exl3_mma_nt8_epilogue_r8(
    const float acc[8][2][2],
    Exl3MmaSmem& sh,
    int& sh_last,
    int32_t m0,
    int32_t cur_rows,
    int32_t total_rows,
    int32_t n0,
    const half* __restrict__ svh,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done,
    int32_t done_idx,
    size_t total_n,
    size_t col_base,
    StoreRowFn store_row,
    const int32_t* __restrict__ row_exp = nullptr,
    float* __restrict__ red_smem = nullptr,
    int32_t red_row_stride = 8,
    float svh_r_scale = 0.088388347648f,
    float plain_scale = 1.0f)
{
    constexpr int WK = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sk = (int)blockIdx.y;
    const int num_sk = (int)gridDim.y;
    auto red_ptr = [&](int w, int r, int c) -> float* {
        return (red_smem != nullptr)
            ? (red_smem + ((size_t)w * (size_t)red_row_stride + (size_t)r) * 132 + c)
            : &sh.red[w][r][c];
    };

    __syncthreads();
    if (g < cur_rows) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                *reinterpret_cast<float2*>(red_ptr(warp, g, col)) =
                    make_float2(acc[i][h][0], acc[i][h][1]);
            }
        }
    }
    __syncthreads();

    for (int r = warp; r < cur_rows; r += WK) {
        float4 s = *reinterpret_cast<const float4*>(red_ptr(0, r, lane * 4));
        #pragma unroll
        for (int w = 1; w < WK; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(red_ptr(w, r, lane * 4));
            s.x += q.x;
            s.y += q.y;
            s.z += q.z;
            s.w += q.w;
        }
        if (splitk_partials == nullptr) {
            if (row_exp != nullptr) {
                const int32_t e = row_exp[m0 + r];
                if (e > 0) {
                    const float rs = ldexpf(1.0f, e);
                    s.x *= rs;
                    s.y *= rs;
                    s.z *= rs;
                    s.w *= rs;
                }
            }
            es_half4 outv = exl3_wide_svh_f4_warp0(
                s.x, s.y, s.z, s.w, svh, n0, lane, svh_r_scale, plain_scale);
            store_row(m0 + r, outv, lane);
        } else {
            reinterpret_cast<float4*>(
                splitk_partials + ((size_t)sk * (size_t)total_rows + (size_t)(m0 + r)) * total_n + col_base)[lane] = s;
        }
    }
    if (splitk_partials == nullptr) {
        return;
    }

    if (splitk_done != nullptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
        if (warp < cur_rows) {
            __threadfence();
        }
#endif
        __syncthreads();
        if (threadIdx.x == 0) {
            sh_last = (es_mma_atom_add_acq_rel_gpu(&splitk_done[done_idx], 1) == num_sk - 1) ? 1 : 0;
        }
        __syncthreads();
        if (sh_last) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
            if (warp < cur_rows) {
                __threadfence();
            }
#endif
            for (int r = warp; r < cur_rows; r += WK) {
                float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll 4
                for (int q = 0; q < num_sk; ++q) {
                    const float4 u = __ldcg(
                        reinterpret_cast<const float4*>(
                            splitk_partials + ((size_t)q * (size_t)total_rows + (size_t)(m0 + r)) * total_n + col_base) + lane);
                    s.x += u.x;
                    s.y += u.y;
                    s.z += u.z;
                    s.w += u.w;
                }
                if (row_exp != nullptr) {
                    const int32_t e = row_exp[m0 + r];
                    if (e > 0) {
                        const float rs = ldexpf(1.0f, e);
                        s.x *= rs;
                        s.y *= rs;
                        s.z *= rs;
                        s.w *= rs;
                    }
                }
                es_half4 outv = exl3_wide_svh_f4_warp0(
                    s.x, s.y, s.z, s.w, svh, n0, lane, svh_r_scale, plain_scale);
                store_row(m0 + r, outv, lane);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                es_mma_st_release_gpu(&splitk_done[done_idx], 0);
            }
        }
    }
}

