#pragma once
#include "gemv/gemv_common.cuh"
#include "common/es_l2_hint.cuh"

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
template <int bits, int cb>
__device__ __forceinline__ void exl3_wide_nt8_compute(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_base,
    half2 sh_x[1024],
    float sh_red[8][128],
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
        } else {
            int chunk_h2 = chunk_len >> 1;
            const half2* x2 = reinterpret_cast<const half2*>(X + k0);
            for (int idx = threadIdx.x; idx < chunk_h2; idx += WK * 32) {
                sh_x[idx] = x2[idx];
            }
        }
        __syncthreads();

        const int kt_base = k0 >> 4;
        const int chunk_kt = chunk_len >> 4;
        const int my_kt = (chunk_kt - warp + WK - 1) / WK;
        const size_t slice_stride = (size_t)ntiles * TILE_U32;
        const uint32_t* bp = B32 + ((size_t)(kt_base + warp) * ntiles + nt_base) * TILE_U32;

        const half2 z2 = __float2half2_rn(0.0f);
        half2 h0[NT], h1[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            h0[t] = z2;
            h1[t] = z2;
        }
        auto accum_nt = [&](int t, half2 a0, half2 a1, const half2 f0[2], const half2 f1[2]) {
            h0[t] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], h0[t]));
            h1[t] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], h1[t]));
        };
        auto flush_nt = [&]() {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float2 fp0 = __half22float2(h0[t]);
                const float2 fp1 = __half22float2(h1[t]);
                acc0[t] += fp0.x + fp0.y;
                acc1[t] += fp1.x + fp1.y;
                h0[t] = z2;
                h1[t] = z2;
            }
        };

        if constexpr (bits == 3) {
            if (my_kt > 0) {
                const size_t step_u32 = (size_t)WK * slice_stride;
                const uint32_t* tp = bp;
                uint32_t buf0[3], buf1[3];
                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                }
                for (int i = 0; i < my_kt; ++i) {
                    #pragma unroll
                    for (int w = 0; w < 3; ++w) {
                        buf1[w] = es_ld_evict_first_u32(tp + (w + 3) * 32 + lane, l2_pol);
                    }
                    int tk = warp + i * WK;
                    half2 a0 = sh_x[tk * 8 + kl];
                    half2 a1 = sh_x[tk * 8 + kl + 4];
                    uint32_t wt[4];
                    es_unpack4_3bpw(buf0[0], buf0[1], buf0[2], lane, wt[0], wt[1], wt[2], wt[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        half2 f0[2], f1[2];
                        es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                        accum_nt(j, a0, a1, f0, f1);
                    }
                    tp += step_u32;
                    if (i + 1 < my_kt) {
                        #pragma unroll
                        for (int w = 0; w < 3; ++w) {
                            buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                        }
                    }
                    es_unpack4_3bpw(buf1[0], buf1[1], buf1[2], lane, wt[0], wt[1], wt[2], wt[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        half2 f0[2], f1[2];
                        es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                        accum_nt(4 + j, a0, a1, f0, f1);
                    }
                    if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
                }
            }
        } else if constexpr (bits == 4) {
            if (my_kt > 0) {
                uint32_t raw[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    raw[t] = es_ld_evict_first_u32(bp + t * 32 + lane, l2_pol);
                }
                for (int i = 0; i < my_kt; ++i) {
                    uint32_t nxt[NT];
                    if (i + 1 < my_kt) {
                        const uint32_t* tp_nxt = bp + (size_t)(i + 1) * WK * slice_stride;
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            nxt[t] = es_ld_evict_first_u32(tp_nxt + t * 32 + lane, l2_pol);
                        }
                    }
                    int tk = warp + i * WK;
                    half2 a0 = sh_x[tk * 8 + kl];
                    half2 a1 = sh_x[tk * 8 + kl + 4];
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        half2 f0[2], f1[2];
                        es_dq_shfl<4, cb>(raw[t], lane, f0, f1);
                        accum_nt(t, a0, a1, f0, f1);
                    }
                    if ((i & 3) == 3 || i + 1 == my_kt) flush_nt();
                    if (i + 1 < my_kt) {
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) raw[t] = nxt[t];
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
                half2 a0 = sh_x[tk * 8 + kl];
                half2 a1 = sh_x[tk * 8 + kl + 4];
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
                const int i1 = (i0 == 39) ? 0 : i0 + 1;
                const int i2 = (i1 == 39) ? 0 : i1 + 1;
                const int r = (8 * lane + 21) & 31;

                const size_t step_u32 = (size_t)WK * slice_stride;
                const uint32_t* tp = bp;
                uint32_t buf0[5], buf1[5];
                #pragma unroll
                for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);

                for (int i = 0; i < my_kt; ++i) {
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) buf1[w] = es_ld_evict_first_u32(tp + 160 + w * 32 + lane, l2_pol);
                    int tk = warp + i * WK;
                    half2 a0 = sh_x[tk * 8 + kl];
                    half2 a1 = sh_x[tk * 8 + kl + 4];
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
        } else {
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp_base = bp + (size_t)i * WK * slice_stride;
                int tk = warp + i * WK;
                half2 a0 = sh_x[tk * 8 + kl];
                half2 a1 = sh_x[tk * 8 + kl + 4];
                uint32_t* sh_tw = sh_tile_flat + warp * 64;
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
        if (k0 + CHUNK_K < k_end) __syncthreads();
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
    int lane)
{
    constexpr float r_scale = 0.088388347648f;
    es_half4 outv;
    if (svh) {
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1;
        float h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        outv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        outv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
        es_half4 sc = ((const es_half4*)(svh + n0))[lane];
        outv.x = __hmul2(outv.x, sc.x);
        outv.y = __hmul2(outv.y, sc.y);
    } else {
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
    float sh_red[8][128],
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
    half2 sh_x[MAX_ROWS][256],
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
            uint32_t* sh_tw = sh_tile_flat + warp * 64;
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
        if (k0 + CHUNK_K < k_end) __syncthreads();
    }
}

namespace es_internal {

inline constexpr int MMA_SPLITK_MAX = 16;
inline constexpr int32_t MMA_SPLITK_DONE_CAP = 1024;
inline constexpr size_t MMA_SPLITK_BUF_CAP = 2097152ULL;

float* get_mma_splitk_buf();
int32_t* get_mma_splitk_done();

cudaError_t launch_exl3_mma_had_cb(
    int32_t bits,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb);

}  // namespace es_internal

inline int es_choose_mma_splitk(
    int blocks_x, int k_dim, int rows, size_t total_n, int sm, bool has_suh)
{
    if (blocks_x <= 0 || rows <= 0 || total_n == 0) return 1;
    const int num_passes = (rows + 15) / 16;
    if ((size_t)num_passes * (size_t)blocks_x > (size_t)es_internal::MMA_SPLITK_DONE_CAP) {
        return 1;
    }
    const int k_unit = has_suh ? 128 : 64;
    if ((k_dim % k_unit) != 0) return 1;
    const int num_units = k_dim / k_unit;
    if (num_units < 4) return 1;
    const int wave_ctas = sm * 3;
    if (blocks_x >= wave_ctas) return 1;
    int max_sk = wave_ctas / blocks_x;
    const int u_cap = num_units / 2;
    if (max_sk > u_cap) max_sk = u_cap;
    if (max_sk > es_internal::MMA_SPLITK_MAX) max_sk = es_internal::MMA_SPLITK_MAX;
    const size_t row_n = (size_t)rows * total_n;
    const int buf_sk = (int)(es_internal::MMA_SPLITK_BUF_CAP / row_n);
    if (max_sk > buf_sk) max_sk = buf_sk;
    if (max_sk <= 1) return 1;
    const int u_per_sk = (num_units + max_sk - 1) / max_sk;
    const int best_sk = (num_units + u_per_sk - 1) / u_per_sk;
    return (best_sk > 1) ? best_sk : 1;
}

union __align__(16) Exl3MmaSmem {
    float red[4][8][128];
    struct {
        half2 x[16][64];
        uint32_t tile[4][64];
    } k;
};

__device__ __forceinline__ int32_t es_mma_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void es_mma_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                 :: "l"(addr), "r"(val)
                 : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

__device__ __forceinline__ void es_mma_m16n8k16_f32_f16(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
#else
    (void)d; (void)a; (void)b;
#endif
}

// On-the-fly EXL3 trellis decode + mma.sync.aligned.m16n8k16 compute core for 1..16 rows.
// WK = 4 warps (128 threads), NT = 8 N-tiles (128 output cols = 1 exact FWHT-128 block).
// Uses 64 FP32 accumulator regs/thread for all 1..16 rows and 16 KiB shared memory total.
template <int bits, int cb>
__device__ __forceinline__ void exl3_mma_nt8_compute(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    int32_t cur_rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t nt_base,
    Exl3MmaSmem& sh,
    float acc[8][2][4],
    int32_t k_start,
    int32_t k_end)
{
    constexpr int WK = 4;
    constexpr int NT = 8;
    constexpr int TILE_U32 = 8 * bits;
    constexpr float r_scale = 0.088388347648f;

    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[i][h][c] = 0.0f;
            }
        }
    }
    if (k_start >= k_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ntiles = n_dim >> 4;
    const size_t slice_stride = (size_t)ntiles * TILE_U32;
    const uint64_t l2_pol = es_evict_first_policy();

    const int r0 = (g < cur_rows) ? g : (cur_rows - 1);
    const int r1 = (g + 8 < cur_rows) ? (g + 8) : (cur_rows - 1);

    auto mma_tile = [&](int j, const uint32_t a[4], const half2 f0[2], const half2 f1[2]) {
        uint32_t b0[2] = {
            *reinterpret_cast<const uint32_t*>(&f0[0]),
            *reinterpret_cast<const uint32_t*>(&f0[1])
        };
        uint32_t b1[2] = {
            *reinterpret_cast<const uint32_t*>(&f1[0]),
            *reinterpret_cast<const uint32_t*>(&f1[1])
        };
        es_mma_m16n8k16_f32_f16(acc[j][0], a, b0);
        es_mma_m16n8k16_f32_f16(acc[j][1], a, b1);
    };

    if (suh == nullptr) {
        const half* x0 = X + (size_t)r0 * k_dim;
        const half* x1 = X + (size_t)r1 * k_dim;
        const int kt_start = k_start >> 4;
        const int num_kt = (k_end - k_start) >> 4;
        const int my_kt = (num_kt > warp) ? ((num_kt - warp + WK - 1) / WK) : 0;
        if (my_kt <= 0) return;

        const size_t step_u32 = (size_t)WK * slice_stride;
        const uint32_t* bp = B32 + ((size_t)(kt_start + warp) * ntiles + nt_base) * TILE_U32;

        auto load_x = [&](int kt, uint32_t a[4]) {
            a[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
            a[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
            a[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
            a[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));
        };

        if constexpr (bits == 3) {
            const uint32_t* tp = bp;
            uint32_t buf0[3], buf1[3];
            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
            }
            for (int i = 0; i < my_kt; ++i) {
                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    buf1[w] = es_ld_evict_first_u32(tp + (w + 3) * 32 + lane, l2_pol);
                }
                uint32_t a[4];
                load_x(kt_start + warp + i * WK, a);
                uint32_t wt[4];
                es_unpack4_3bpw(buf0[0], buf0[1], buf0[2], lane, wt[0], wt[1], wt[2], wt[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
                tp += step_u32;
                if (i + 1 < my_kt) {
                    #pragma unroll
                    for (int w = 0; w < 3; ++w) {
                        buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                    }
                }
                es_unpack4_3bpw(buf1[0], buf1[1], buf1[2], lane, wt[0], wt[1], wt[2], wt[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                    mma_tile(4 + j, a, f0, f1);
                }
            }
        } else if constexpr (bits == 4) {
            uint32_t raw[NT];
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                raw[j] = es_ld_evict_first_u32(bp + j * 32 + lane, l2_pol);
            }
            for (int i = 0; i < my_kt; ++i) {
                uint32_t nxt[NT];
                if (i + 1 < my_kt) {
                    const uint32_t* tp_nxt = bp + (size_t)(i + 1) * step_u32;
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        nxt[j] = es_ld_evict_first_u32(tp_nxt + j * 32 + lane, l2_pol);
                    }
                }
                uint32_t a[4];
                load_x(kt_start + warp + i * WK, a);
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
        } else if constexpr (bits == 5) {
            int i0 = (40 * lane + 1269) >> 5;
            if (i0 >= 40) i0 -= 40;
            const int i1 = (i0 == 39) ? 0 : i0 + 1;
            const int i2 = (i1 == 39) ? 0 : i1 + 1;
            const int r_sh = (8 * lane + 21) & 31;

            const uint32_t* tp = bp;
            uint32_t buf0[5], buf1[5];
            #pragma unroll
            for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);

            for (int i = 0; i < my_kt; ++i) {
                #pragma unroll
                for (int w = 0; w < 5; ++w) buf1[w] = es_ld_evict_first_u32(tp + 160 + w * 32 + lane, l2_pol);
                uint32_t a[4];
                load_x(kt_start + warp + i * WK, a);
                half2 f0[2], f1[2];

                exl3_dq5_shfl_pair<cb, 0>(buf0[0], buf0[1], i0, i1, i2, r_sh, f0, f1); mma_tile(0, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 1>(buf0[1], buf0[2], i0, i1, i2, r_sh, f0, f1); mma_tile(1, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 2>(buf0[2], buf0[3], i0, i1, i2, r_sh, f0, f1); mma_tile(2, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 3>(buf0[3], buf0[4], i0, i1, i2, r_sh, f0, f1); mma_tile(3, a, f0, f1);

                tp += step_u32;
                if (i + 1 < my_kt) {
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) buf0[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                }

                exl3_dq5_shfl_pair<cb, 0>(buf1[0], buf1[1], i0, i1, i2, r_sh, f0, f1); mma_tile(4, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 1>(buf1[1], buf1[2], i0, i1, i2, r_sh, f0, f1); mma_tile(5, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 2>(buf1[2], buf1[3], i0, i1, i2, r_sh, f0, f1); mma_tile(6, a, f0, f1);
                exl3_dq5_shfl_pair<cb, 3>(buf1[3], buf1[4], i0, i1, i2, r_sh, f0, f1); mma_tile(7, a, f0, f1);
            }
        } else if constexpr (bits <= 2) {
            const bool lane_in = (lane < TILE_U32);
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * step_u32;
                uint32_t cur[NT];
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    cur[j] = lane_in ? es_ld_evict_first_u32(tp + (size_t)j * TILE_U32 + lane, l2_pol) : 0u;
                }
                uint32_t a[4];
                load_x(kt_start + warp + i * WK, a);
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<bits, cb>(cur[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
            }
        } else {
            uint32_t* sh_tw = sh.k.tile[warp];
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp_base = bp + (size_t)i * step_u32;
                uint32_t a[4];
                load_x(kt_start + warp + i * WK, a);
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t* tp = tp_base + (size_t)j * TILE_U32;
                    sh_tw[lane] = es_ld_evict_first_u32(tp + lane, l2_pol);
                    if (lane + 32 < TILE_U32) {
                        sh_tw[lane + 32] = es_ld_evict_first_u32(tp + lane + 32, l2_pol);
                    }
                    __syncwarp();
                    half2 f0[2], f1[2];
                    es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
                    __syncwarp();
                    mma_tile(j, a, f0, f1);
                }
            }
        }
        return;
    }

    // Fused suh FWHT-128 path (when X could not be pre-rotated into static scratch).
    for (int k0 = k_start; k0 < k_end; k0 += 128) {
        es_half4 s = ((const es_half4*)(suh + k0))[lane];
        for (int r = warp; r < cur_rows; r += WK) {
            es_half4 v = ((const es_half4*)(X + (size_t)r * k_dim + k0))[lane];
            v.x = __hmul2(v.x, s.x);
            v.y = __hmul2(v.y, s.y);
            float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
            float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
            float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
            v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
            ((es_half4*)(&sh.k.x[r][0]))[lane] = v;
        }
        __syncthreads();

        const int kt_base = k0 >> 4;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int tk = warp + step * WK;
            const uint32_t* tp = B32 + ((size_t)(kt_base + tk) * ntiles + nt_base) * TILE_U32;
            uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t]),
                *reinterpret_cast<const uint32_t*>(&sh.k.x[r1][tk * 8 + t]),
                *reinterpret_cast<const uint32_t*>(&sh.k.x[r0][tk * 8 + t + 4]),
                *reinterpret_cast<const uint32_t*>(&sh.k.x[r1][tk * 8 + t + 4])
            };
            if constexpr (bits == 3) {
                uint32_t raw[6];
                #pragma unroll
                for (int w = 0; w < 6; ++w) raw[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                #pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    uint32_t wt[4];
                    es_unpack4_3bpw(raw[grp * 3 + 0], raw[grp * 3 + 1], raw[grp * 3 + 2], lane, wt[0], wt[1], wt[2], wt[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        half2 f0[2], f1[2];
                        es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                        mma_tile(grp * 4 + j, a, f0, f1);
                    }
                }
            } else if constexpr (bits == 4) {
                uint32_t cur[NT];
                #pragma unroll
                for (int j = 0; j < NT; ++j) cur[j] = es_ld_evict_first_u32(tp + j * 32 + lane, l2_pol);
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<4, cb>(cur[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
            } else if constexpr (bits == 5) {
                int i0 = (40 * lane + 1269) >> 5;
                if (i0 >= 40) i0 -= 40;
                const int i1 = (i0 == 39) ? 0 : i0 + 1;
                const int i2 = (i1 == 39) ? 0 : i1 + 1;
                const int r_sh = (8 * lane + 21) & 31;
                half2 f0[2], f1[2];
                #pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    uint32_t cur[5];
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) cur[w] = es_ld_evict_first_u32(tp + grp * 160 + w * 32 + lane, l2_pol);
                    const int t0 = grp * 4;
                    exl3_dq5_shfl_pair<cb, 0>(cur[0], cur[1], i0, i1, i2, r_sh, f0, f1); mma_tile(t0 + 0, a, f0, f1);
                    exl3_dq5_shfl_pair<cb, 1>(cur[1], cur[2], i0, i1, i2, r_sh, f0, f1); mma_tile(t0 + 1, a, f0, f1);
                    exl3_dq5_shfl_pair<cb, 2>(cur[2], cur[3], i0, i1, i2, r_sh, f0, f1); mma_tile(t0 + 2, a, f0, f1);
                    exl3_dq5_shfl_pair<cb, 3>(cur[3], cur[4], i0, i1, i2, r_sh, f0, f1); mma_tile(t0 + 3, a, f0, f1);
                }
            } else if constexpr (bits <= 2) {
                const bool lane_in = (lane < TILE_U32);
                uint32_t cur[NT];
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    cur[j] = lane_in ? es_ld_evict_first_u32(tp + (size_t)j * TILE_U32 + lane, l2_pol) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<bits, cb>(cur[j], lane, f0, f1);
                    mma_tile(j, a, f0, f1);
                }
            } else {
                uint32_t* sh_tw = sh.k.tile[warp];
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t* tjp = tp + (size_t)j * TILE_U32;
                    sh_tw[lane] = es_ld_evict_first_u32(tjp + lane, l2_pol);
                    if (lane + 32 < TILE_U32) {
                        sh_tw[lane + 32] = es_ld_evict_first_u32(tjp + lane + 32, l2_pol);
                    }
                    __syncwarp();
                    half2 f0[2], f1[2];
                    es_dq_dispatch<bits, cb>(sh_tw, lane << 3, f0, f1);
                    __syncwarp();
                    mma_tile(j, a, f0, f1);
                }
            }
        }
        if (k0 + 128 < k_end) __syncthreads();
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
    StoreRowFn store_row)
{
    constexpr int WK = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sk = (int)blockIdx.y;
    const int num_sk = (int)gridDim.y;

    for (int rlo = 0; rlo < cur_rows; rlo += 8) {
        const int rn = (cur_rows - rlo < 8) ? (cur_rows - rlo) : 8;
        __syncthreads();
        if (g < rn) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&sh.red[warp][g][col]) =
                        (rlo == 0) ? make_float2(acc[i][h][0], acc[i][h][1])
                                   : make_float2(acc[i][h][2], acc[i][h][3]);
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < rn; r += WK) {
            float4 s = *reinterpret_cast<const float4*>(&sh.red[0][r][lane * 4]);
            #pragma unroll
            for (int w = 1; w < WK; ++w) {
                const float4 q = *reinterpret_cast<const float4*>(&sh.red[w][r][lane * 4]);
                s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
            }
            if (splitk_partials == nullptr) {
                es_half4 outv = exl3_wide_svh_f4_warp0(s.x, s.y, s.z, s.w, svh, n0, lane);
                store_row(m0 + rlo + r, outv, lane);
            } else {
                reinterpret_cast<float4*>(
                    splitk_partials + ((size_t)sk * (size_t)total_rows + (size_t)(m0 + rlo + r)) * total_n + col_base)[lane] = s;
            }
        }
    }

    if (splitk_partials != nullptr && splitk_done != nullptr) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            sh_last = (es_mma_atom_add_acq_rel_gpu(&splitk_done[done_idx], 1) == num_sk - 1) ? 1 : 0;
        }
        __syncthreads();
        if (sh_last) {
            __threadfence();
            for (int r = warp; r < cur_rows; r += WK) {
                float4 s = __ldcg(
                    reinterpret_cast<const float4*>(
                        splitk_partials + (size_t)(m0 + r) * total_n + col_base) + lane);
                for (int q = 1; q < num_sk; ++q) {
                    const float4 u = __ldcg(
                        reinterpret_cast<const float4*>(
                            splitk_partials + ((size_t)q * (size_t)total_rows + (size_t)(m0 + r)) * total_n + col_base) + lane);
                    s.x += u.x; s.y += u.y; s.z += u.z; s.w += u.w;
                }
                es_half4 outv = exl3_wide_svh_f4_warp0(s.x, s.y, s.z, s.w, svh, n0, lane);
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

