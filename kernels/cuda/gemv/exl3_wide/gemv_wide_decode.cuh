#pragma once
#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "common/es_l2_hint.cuh"

__device__ __forceinline__ uint32_t es_shfl_u32x4_word(uint4 v, int block_idx, int lane) {
    const int src = (block_idx << 3) + (lane >> 2);
    const uint32_t sx = __shfl_sync(0xffffffffu, v.x, src);
    const uint32_t sy = __shfl_sync(0xffffffffu, v.y, src);
    const uint32_t sz = __shfl_sync(0xffffffffu, v.z, src);
    const uint32_t sw = __shfl_sync(0xffffffffu, v.w, src);
    return (lane & 2) ? ((lane & 1) ? sw : sz) : ((lane & 1) ? sy : sx);
}

template <int cb, int J>
__device__ __forceinline__ void exl3_dq5_shfl_pair(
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

// Shared NT=8 (128 cols/CTA = exact 1 FWHT-128 block) compute core for fused multi-matrix decode and argmax.
template <int bits, int cb, bool DIRECT_F32_ACC = false>
__device__ __forceinline__ void exl3_wide_nt8_compute(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_base,
    half2 sh_x[1024],
    float sh_red[8][132],
    uint32_t* sh_tile_flat,
    float sh_out[128],
    int32_t k_start = 0,
    int32_t k_end = -1)
{
    constexpr int WK = 8;
    constexpr int NT = 8;
    constexpr int TILE_U32 = 8 * bits;
    constexpr int CHUNK_K = 2048;
    constexpr float r_scale = 0.088388347648f;

    if (k_end < 0) k_end = k_dim;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ntiles = n_dim >> 4;
    const int kl = lane & 3;

    float acc0[NT] = {};
    float acc1[NT] = {};
    const uint64_t l2_pol = es_evict_first_policy();

    for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
        int chunk_len = k_end - k0;
        if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

        if (suh) {
            int num_h128 = chunk_len >> 7;
            for (int hb = warp; hb < num_h128; hb += WK) {
                int koff = k0 + hb * 128;
                es_half4 v = ((const es_half4*)(X + koff))[lane];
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
                ((es_half4*)(&sh_x[hb * 64]))[lane] = v;
            }
            __syncthreads();
        }
        const half2* x_k0 = reinterpret_cast<const half2*>(X + k0);
        auto load_x2 = [&](int idx) -> half2 {
            return suh ? sh_x[idx] : x_k0[idx];
        };

        const int kt_base = k0 >> 4;
        const int chunk_kt = chunk_len >> 4;
        const int my_kt = (chunk_kt - warp + WK - 1) / WK;
        const size_t slice_stride = (size_t)ntiles * TILE_U32;
        const uint32_t* bp = B32 + ((size_t)(kt_base + warp) * ntiles + nt_base) * TILE_U32;

        const half2 z2 = __float2half2_rn(0.0f);
        half2 h0[DIRECT_F32_ACC ? 1 : NT], h1[DIRECT_F32_ACC ? 1 : NT];
        if constexpr (!DIRECT_F32_ACC) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                h0[t] = z2;
                h1[t] = z2;
            }
        }
        auto accum_nt = [&](int t, half2 a0, half2 a1, const half2 f0[2], const half2 f1[2]) {
            if constexpr (DIRECT_F32_ACC) {
                const float2 a0f = __half22float2(a0);
                const float2 a1f = __half22float2(a1);
                const float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                const float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                acc0[t] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[t]))));
                acc1[t] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[t]))));
            } else {
                h0[t] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], h0[t]));
                h1[t] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], h1[t]));
            }
        };
        auto flush_nt = [&]() {
            if constexpr (!DIRECT_F32_ACC) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float2 fp0 = __half22float2(h0[t]);
                    const float2 fp1 = __half22float2(h1[t]);
                    acc0[t] += fp0.x + fp0.y;
                    acc1[t] += fp1.x + fp1.y;
                    h0[t] = z2;
                    h1[t] = z2;
                }
            }
        };

        if constexpr (bits == 3) {
            if (my_kt > 0) {
                const size_t step_u32 = (size_t)WK * slice_stride;
                const uint32_t* tp = bp;
                if ((((uintptr_t)B32) & 15u) == 0u) {
                    uint4 q0 = (lane < 24) ? es_ld_evict_first_u32x4(tp + lane * 4, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                    #pragma unroll 1
                    for (int i = 0; i < my_kt; ++i) {
                        uint4 q1 = (lane < 24) ? es_ld_evict_first_u32x4(tp + 96 + lane * 4, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                        int tk = warp + i * WK;
                        half2 a0 = load_x2(tk * 8 + kl);
                        half2 a1 = load_x2(tk * 8 + kl + 4);
                        uint32_t wt[4];
                        es_unpack4_3bpw(
                            es_shfl_u32x4_word(q0, 0, lane),
                            es_shfl_u32x4_word(q0, 1, lane),
                            es_shfl_u32x4_word(q0, 2, lane),
                            lane, wt[0], wt[1], wt[2], wt[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            half2 f0[2], f1[2];
                            es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                            accum_nt(j, a0, a1, f0, f1);
                        }
                        tp += step_u32;
                        if (i + 1 < my_kt && lane < 24) {
                            q0 = es_ld_evict_first_u32x4(tp + lane * 4, l2_pol);
                        }
                        es_unpack4_3bpw(
                            es_shfl_u32x4_word(q1, 0, lane),
                            es_shfl_u32x4_word(q1, 1, lane),
                            es_shfl_u32x4_word(q1, 2, lane),
                            lane, wt[0], wt[1], wt[2], wt[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            half2 f0[2], f1[2];
                            es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                            accum_nt(4 + j, a0, a1, f0, f1);
                        }
                        if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
                    }
                } else {
                    for (int i = 0; i < my_kt; ++i) {
                        const uint32_t* tp_i = tp + (size_t)i * step_u32;
                        uint32_t buf[3];
                        #pragma unroll
                        for (int w = 0; w < 3; ++w) {
                            buf[w] = es_ld_evict_first_u32(tp_i + w * 32 + lane, l2_pol);
                        }
                        int tk = warp + i * WK;
                        half2 a0 = load_x2(tk * 8 + kl);
                        half2 a1 = load_x2(tk * 8 + kl + 4);
                        uint32_t wt[4];
                        es_unpack4_3bpw(buf[0], buf[1], buf[2], lane, wt[0], wt[1], wt[2], wt[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            half2 f0[2], f1[2];
                            es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                            accum_nt(j, a0, a1, f0, f1);
                        }
                        #pragma unroll
                        for (int w = 0; w < 3; ++w) {
                            buf[w] = es_ld_evict_first_u32(tp_i + (w + 3) * 32 + lane, l2_pol);
                        }
                        es_unpack4_3bpw(buf[0], buf[1], buf[2], lane, wt[0], wt[1], wt[2], wt[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            half2 f0[2], f1[2];
                            es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                            accum_nt(4 + j, a0, a1, f0, f1);
                        }
                        if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
                    }
                }
            }
        } else if constexpr (bits == 4) {
            if (my_kt > 0) {
                if ((((uintptr_t)B32) & 15u) == 0u) {
                    const size_t step_u32 = (size_t)WK * slice_stride;
                    const uint32_t* tp = bp;
                    uint4 v0 = es_ld_evict_first_u32x4(tp + lane * 4, l2_pol);
                    #pragma unroll 1
                    for (int i = 0; i < my_kt; ++i) {
                        uint4 v1 = es_ld_evict_first_u32x4(tp + 128 + lane * 4, l2_pol);
                        int tk = warp + i * WK;
                        half2 a0 = load_x2(tk * 8 + kl);
                        half2 a1 = load_x2(tk * 8 + kl + 4);
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            half2 f0[2], f1[2];
                            es_dq_shfl<4, cb>(es_shfl_u32x4_word(v0, t, lane), lane, f0, f1);
                            accum_nt(t, a0, a1, f0, f1);
                        }
                        tp += step_u32;
                        if (i + 1 < my_kt) {
                            v0 = es_ld_evict_first_u32x4(tp + lane * 4, l2_pol);
                        }
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            half2 f0[2], f1[2];
                            es_dq_shfl<4, cb>(es_shfl_u32x4_word(v1, t, lane), lane, f0, f1);
                            accum_nt(4 + t, a0, a1, f0, f1);
                        }
                        if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
                    }
                } else {
                    for (int i = 0; i < my_kt; ++i) {
                        const uint32_t* tp_cur = bp + (size_t)i * WK * slice_stride;
                        int tk = warp + i * WK;
                        half2 a0 = load_x2(tk * 8 + kl);
                        half2 a1 = load_x2(tk * 8 + kl + 4);
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            uint32_t raw_t = es_ld_evict_first_u32(tp_cur + t * 32 + lane, l2_pol);
                            half2 f0[2], f1[2];
                            es_dq_shfl<4, cb>(raw_t, lane, f0, f1);
                            accum_nt(t, a0, a1, f0, f1);
                        }
                        if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
                    }
                }
            }
        } else if constexpr (bits >= 1 && bits <= 4) {
            const bool lane_in = (TILE_U32 == 32 || lane < TILE_U32);
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                uint32_t cur[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    cur[t] = lane_in ? es_ld_evict_first_u32(tp + (size_t)t * TILE_U32 + lane, l2_pol) : 0u;
                }
                int tk = warp + i * WK;
                half2 a0 = load_x2(tk * 8 + kl);
                half2 a1 = load_x2(tk * 8 + kl + 4);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<bits, cb>(cur[t], lane, f0, f1);
                    accum_nt(t, a0, a1, f0, f1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
            }
        } else if constexpr (bits == 5) {
            if (my_kt > 0) {
                int i0 = (40 * lane + 1269) >> 5;
                if (i0 >= 40) i0 -= 40;
                const int r = (8 * lane + 21) & 31;

                const size_t step_u32 = (size_t)WK * slice_stride;
                const uint32_t* tp = bp;
                uint32_t buf0[5], buf1[5];
                #pragma unroll
                for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);

                for (int i = 0; i < my_kt; ++i) {
                    const int i1 = (i0 == 39) ? 0 : i0 + 1;
                    const int i2 = (i1 == 39) ? 0 : i1 + 1;
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) buf1[w] = es_ld_evict_first_u32(tp + 160 + w * 32 + lane, l2_pol);
                    int tk = warp + i * WK;
                    half2 a0 = load_x2(tk * 8 + kl);
                    half2 a1 = load_x2(tk * 8 + kl + 4);
                    half2 f0[2], f1[2];

                    exl3_dq5_shfl_pair<cb, 0>(buf0[0], buf0[1], i0, i1, i2, r, f0, f1); accum_nt(0, a0, a1, f0, f1);
                    exl3_dq5_shfl_pair<cb, 1>(buf0[1], buf0[2], i0, i1, i2, r, f0, f1); accum_nt(1, a0, a1, f0, f1);
                    exl3_dq5_shfl_pair<cb, 2>(buf0[2], buf0[3], i0, i1, i2, r, f0, f1); accum_nt(2, a0, a1, f0, f1);
                    exl3_dq5_shfl_pair<cb, 3>(buf0[3], buf0[4], i0, i1, i2, r, f0, f1); accum_nt(3, a0, a1, f0, f1);

                    tp += step_u32;
                    if (i + 1 < my_kt) {
                        #pragma unroll
                        for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                    }

                    exl3_dq5_shfl_pair<cb, 0>(buf1[0], buf1[1], i0, i1, i2, r, f0, f1); accum_nt(4, a0, a1, f0, f1);
                    exl3_dq5_shfl_pair<cb, 1>(buf1[1], buf1[2], i0, i1, i2, r, f0, f1); accum_nt(5, a0, a1, f0, f1);
                    exl3_dq5_shfl_pair<cb, 2>(buf1[2], buf1[3], i0, i1, i2, r, f0, f1); accum_nt(6, a0, a1, f0, f1);
                    exl3_dq5_shfl_pair<cb, 3>(buf1[3], buf1[4], i0, i1, i2, r, f0, f1); accum_nt(7, a0, a1, f0, f1);

                    if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
                }
            }
        } else if constexpr (bits == 6) {
            if (my_kt > 0) {
                int word0 = 0, offset0 = 0;
                es_lane_start<6>(lane, word0, offset0);
                (void)offset0;
                int widx[3];
                #pragma unroll
                for (int q = 0; q < 3; ++q) {
                    const int wi = word0 + q;
                    widx[q] = (wi >= TILE_U32) ? (wi - TILE_U32) : wi;
                }

                auto load2 = [&](const uint32_t* p, int t0, uint32_t (&buf)[6]) {
                    const uint32_t* p0 = p + (size_t)t0 * TILE_U32;
                    const uint32_t* p1 = p0 + TILE_U32;
                    #pragma unroll
                    for (int q = 0; q < 3; ++q) buf[q] = es_ld_l1_evict_first_u32(p0 + widx[q], l2_pol);
                    #pragma unroll
                    for (int q = 0; q < 3; ++q) buf[3 + q] = es_ld_l1_evict_first_u32(p1 + widx[q], l2_pol);
                };
                auto decode2 = [&](const uint32_t (&buf)[6], int t0, half2 a0, half2 a1) {
                    uint32_t w0[3] = {buf[0], buf[1], buf[2]};
                    uint32_t w1[3] = {buf[3], buf[4], buf[5]};
                    half2 f0[2], f1[2];
                    es_decode_lane_z<6, cb>(w0, lane, f0, f1);
                    accum_nt(t0, a0, a1, f0, f1);
                    es_decode_lane_z<6, cb>(w1, lane, f0, f1);
                    accum_nt(t0 + 1, a0, a1, f0, f1);
                };

                const size_t step_u32 = (size_t)WK * slice_stride;
                const uint32_t* tp = bp;
                uint32_t buf0[6], buf1[6];
                load2(tp, 0, buf0);

                for (int i = 0; i < my_kt; ++i) {
                    int tk = warp + i * WK;
                    half2 a0 = load_x2(tk * 8 + kl);
                    half2 a1 = load_x2(tk * 8 + kl + 4);

                    load2(tp, 2, buf1);
                    decode2(buf0, 0, a0, a1);

                    load2(tp, 4, buf0);
                    decode2(buf1, 2, a0, a1);

                    load2(tp, 6, buf1);
                    decode2(buf0, 4, a0, a1);

                    tp += step_u32;
                    if (i + 1 < my_kt) {
                        load2(tp, 0, buf0);
                    }
                    decode2(buf1, 6, a0, a1);

                    if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
                }
            }
        } else {
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp_base = bp + (size_t)i * WK * slice_stride;
                int tk = warp + i * WK;
                half2 a0 = load_x2(tk * 8 + kl);
                half2 a1 = load_x2(tk * 8 + kl + 4);
                uint32_t* sh_tw = sh_tile_flat + warp * 68;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint32_t* tp = tp_base + (size_t)t * TILE_U32;
                    sh_tw[lane] = es_ld_evict_first_u32(tp + lane, l2_pol);
                    if (lane + 32 < TILE_U32) {
                        sh_tw[lane + 32] = es_ld_evict_first_u32(tp + lane + 32, l2_pol);
                    }
                    __syncwarp();
                    half2 f0[2], f1[2];
                    es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
                    __syncwarp();
                    accum_nt(t, a0, a1, f0, f1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
            }
        }
        if (suh && k0 + CHUNK_K < k_end) __syncthreads();
    }

    const int col_in_tile = lane >> 2;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s0 = acc0[t], s1 = acc1[t];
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

    if ((int)threadIdx.x < 128) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            sum += sh_red[w][threadIdx.x];
        }
        sh_out[threadIdx.x] = sum;
    }
    __syncthreads();
}

__device__ __forceinline__ es_half4 exl3_wide_svh_f4_warp0(
    float v0, float v1, float v2, float v3,
    const half* __restrict__ svh,
    int32_t n0,
    int lane,
    float svh_r_scale = 0.088388347648f,
    float plain_scale = 1.0f)
{
    es_half4 outv;
    if (svh) {
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1;
        float h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        es_half4 sc = ((const es_half4*)(svh + n0))[lane];
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        outv.x = __floats2half2_rn((h0 * svh_r_scale) * sc0.x, (h1 * svh_r_scale) * sc0.y);
        outv.y = __floats2half2_rn((h2 * svh_r_scale) * sc1.x, (h3 * svh_r_scale) * sc1.y);
    } else {
        if (plain_scale != 1.0f) {
            v0 *= plain_scale;
            v1 *= plain_scale;
            v2 *= plain_scale;
            v3 *= plain_scale;
        }
        outv.x = __floats2half2_rn(v0, v1);
        outv.y = __floats2half2_rn(v2, v3);
    }
    return outv;
}

__device__ __forceinline__ es_half4 exl3_wide_nt8_svh_warp0(
    const float sh_out[128],
    const half* __restrict__ svh,
    int32_t n0,
    int lane)
{
    const int c = lane * 4;
    return exl3_wide_svh_f4_warp0(
        sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3], svh, n0, lane);
}

__device__ __forceinline__ void exl3_wide_nt8_reduce_row(
    const float acc0_r[8],
    const float acc1_r[8],
    float sh_red[8][132],
    float sh_out[128])
{
    constexpr int WK = 8;
    constexpr int NT = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kl = lane & 3;
    const int col_in_tile = lane >> 2;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s0 = acc0_r[t], s1 = acc1_r[t];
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

    if ((int)threadIdx.x < 128) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            sum += sh_red[w][threadIdx.x];
        }
        sh_out[threadIdx.x] = sum;
    }
    __syncthreads();
}

template <int bits, int cb, int MAX_ROWS>
__device__ __forceinline__ void exl3_wide_nt8_compute_mr(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    int32_t cur_rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_base,
    half2 sh_x[MAX_ROWS][260],
    uint32_t* sh_tile_flat,
    float acc0[MAX_ROWS][8],
    float acc1[MAX_ROWS][8],
    int32_t k_start = 0,
    int32_t k_end = -1)
{
    constexpr int WK = 8;
    constexpr int NT = 8;
    constexpr int TILE_U32 = 8 * bits;
    constexpr int CHUNK_K = 512;
    constexpr float r_scale = 0.088388347648f;

    if (k_end < 0) k_end = k_dim;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ntiles = n_dim >> 4;
    const int kl = lane & 3;

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc0[r][t] = 0.0f;
            acc1[r][t] = 0.0f;
        }
    }

    auto accum_tile = [&](int t, const half2 f0[2], const half2 f1[2],
                          const half2 ax0[MAX_ROWS], const half2 ax1[MAX_ROWS]) {
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r < cur_rows) {
                const half2 p0 = __hfma2(ax0[r], f0[0], __hmul2(ax1[r], f0[1]));
                const half2 p1 = __hfma2(ax0[r], f1[0], __hmul2(ax1[r], f1[1]));
                const float2 fp0 = __half22float2(p0);
                const float2 fp1 = __half22float2(p1);
                acc0[r][t] += fp0.x + fp0.y;
                acc1[r][t] += fp1.x + fp1.y;
            }
        }
    };

    for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
        int chunk_len = k_end - k0;
        if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

        if (suh) {
            const int num_h128 = chunk_len >> 7;
            const int total_hb = cur_rows * num_h128;
            for (int idx = warp; idx < total_hb; idx += WK) {
                const int r = idx / num_h128;
                const int hb = idx - r * num_h128;
                const int koff = k0 + hb * 128;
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
            const int chunk_h2 = chunk_len >> 1;
            for (int r = 0; r < cur_rows; ++r) {
                const half2* x2 = reinterpret_cast<const half2*>(X + (size_t)r * k_dim + k0);
                for (int idx = threadIdx.x; idx < chunk_h2; idx += WK * 32) {
                    sh_x[r][idx] = x2[idx];
                }
            }
        }
        __syncthreads();

        const int kt_base = k0 >> 4;
        const int chunk_kt = chunk_len >> 4;
        const int my_kt = (chunk_kt - warp + WK - 1) / WK;
        const size_t slice_stride = (size_t)ntiles * TILE_U32;
        const uint32_t* bp = B32 + ((size_t)(kt_base + warp) * ntiles + nt_base) * TILE_U32;

        if constexpr (bits == 3) {
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                uint32_t raw[6];
                #pragma unroll
                for (int w = 0; w < 6; ++w) {
                    raw[w] = __ldcs(tp + w * 32 + lane);
                }
                const int tk = warp + i * WK;
                half2 ax0[MAX_ROWS], ax1[MAX_ROWS];
                #pragma unroll
                for (int r = 0; r < MAX_ROWS; ++r) {
                    if (r < cur_rows) {
                        ax0[r] = sh_x[r][tk * 8 + kl];
                        ax1[r] = sh_x[r][tk * 8 + kl + 4];
                    }
                }
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t wt[4];
                    es_unpack4_3bpw(raw[g * 3 + 0], raw[g * 3 + 1], raw[g * 3 + 2], lane, wt[0], wt[1], wt[2], wt[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        half2 f0[2], f1[2];
                        es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                        accum_tile(g * 4 + j, f0, f1, ax0, ax1);
                    }
                }
            }
        } else if constexpr (bits >= 1 && bits <= 4) {
            const bool lane_in = (TILE_U32 == 32 || lane < TILE_U32);
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                uint32_t cur[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    cur[t] = lane_in ? __ldcs(tp + (size_t)t * TILE_U32 + lane) : 0u;
                }
                const int tk = warp + i * WK;
                half2 ax0[MAX_ROWS], ax1[MAX_ROWS];
                #pragma unroll
                for (int r = 0; r < MAX_ROWS; ++r) {
                    if (r < cur_rows) {
                        ax0[r] = sh_x[r][tk * 8 + kl];
                        ax1[r] = sh_x[r][tk * 8 + kl + 4];
                    }
                }
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<bits, cb>(cur[t], lane, f0, f1);
                    accum_tile(t, f0, f1, ax0, ax1);
                }
            }
        } else if constexpr (bits == 5) {
            int i0 = (40 * lane + 1269) >> 5;
            if (i0 >= 40) i0 -= 40;
            const int i1 = (i0 == 39) ? 0 : i0 + 1;
            const int i2 = (i1 == 39) ? 0 : i1 + 1;
            const int r_sh = (8 * lane + 21) & 31;
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride;
                const int tk = warp + i * WK;
                half2 ax0[MAX_ROWS], ax1[MAX_ROWS];
                #pragma unroll
                for (int r = 0; r < MAX_ROWS; ++r) {
                    if (r < cur_rows) {
                        ax0[r] = sh_x[r][tk * 8 + kl];
                        ax1[r] = sh_x[r][tk * 8 + kl + 4];
                    }
                }
                half2 f0[2], f1[2];
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t cur[5];
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) cur[w] = __ldcs(tp + g * 160 + w * 32 + lane);
                    const int t0 = g * 4;
                    exl3_dq5_shfl_pair<cb, 0>(cur[0], cur[1], i0, i1, i2, r_sh, f0, f1); accum_tile(t0 + 0, f0, f1, ax0, ax1);
                    exl3_dq5_shfl_pair<cb, 1>(cur[1], cur[2], i0, i1, i2, r_sh, f0, f1); accum_tile(t0 + 1, f0, f1, ax0, ax1);
                    exl3_dq5_shfl_pair<cb, 2>(cur[2], cur[3], i0, i1, i2, r_sh, f0, f1); accum_tile(t0 + 2, f0, f1, ax0, ax1);
                    exl3_dq5_shfl_pair<cb, 3>(cur[3], cur[4], i0, i1, i2, r_sh, f0, f1); accum_tile(t0 + 3, f0, f1, ax0, ax1);
                }
            }
        } else {
            uint32_t* sh_tw = sh_tile_flat + warp * 68;
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp_base = bp + (size_t)i * WK * slice_stride;
                const int tk = warp + i * WK;
                half2 ax0[MAX_ROWS], ax1[MAX_ROWS];
                #pragma unroll
                for (int r = 0; r < MAX_ROWS; ++r) {
                    if (r < cur_rows) {
                        ax0[r] = sh_x[r][tk * 8 + kl];
                        ax1[r] = sh_x[r][tk * 8 + kl + 4];
                    }
                }
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint32_t* tp = tp_base + (size_t)t * TILE_U32;
                    sh_tw[lane] = __ldcs(tp + lane);
                    if (lane + 32 < TILE_U32) {
                        sh_tw[lane + 32] = __ldcs(tp + lane + 32);
                    }
                    __syncwarp();
                    half2 f0[2], f1[2];
                    es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
                    __syncwarp();
                    accum_tile(t, f0, f1, ax0, ax1);
                }
            }
        }
        if (suh && k0 + CHUNK_K < k_end) __syncthreads();
    }
}

