#include "gr_mix_int8_decode_common.cuh"

using namespace gr_i8_dec_internal;

namespace {

template <int R_TILE, int SH_T_CAP, int SPLIT_K, bool UPDATE_STREAMS = false, int D_TILE = 8>
__global__ __launch_bounds__(128, (R_TILE <= 2) ? 8 : ((R_TILE <= 8) ? 5 : 4)) void gr_mix_up_int8_decode_v2_kernel(
    const int8_t* __restrict__ up_i8,
    const half* __restrict__ up_sc,
    const half* __restrict__ t_f16_in,
    const float* __restrict__ down_partials_in,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    float* __restrict__ inject_f32_out,
    const half* __restrict__ norm_s_f16_in,
    half* __restrict__ mixed_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    int32_t total_m,
    float* __restrict__ streams_f32_upd = nullptr,
    const half* __restrict__ sub_f16_upd = nullptr,
    const float* __restrict__ prev_post_upd = nullptr)
{
    __shared__ alignas(16) int8_t sh_t[R_TILE][SH_T_CAP];
    __shared__ float sh_t_sc[R_TILE];
    __shared__ float sh_mix[4][R_TILE][D_TILE];
    __shared__ float sh_wmax[4];

    int tid = (int)threadIdx.x;
    int4 pre_u0 = make_int4(0, 0, 0, 0);
    int4 pre_u1 = make_int4(0, 0, 0, 0);
    // Issue first up_i8 tile L2 prefetch + load before es_pdl_wait() to overlap with prior kernel tail.
    if constexpr (R_TILE < 4 && SH_T_CAP <= 512) {
        const int pw = tid >> 5, pl = tid & 31;
        if (((hidden_dim & 15) == 0) && ((lowrank & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(up_i8) & 15) == 0) &&
            pw < hc_mult && (lowrank >> 4) >= 4) {
            const int d_blk0 = (int)blockIdx.x;
            const int k_grp0 = pl >> 3;
            if constexpr (D_TILE == 16 && R_TILE == 1) {
                const int d_sub0 = pl & 7;
                const int4* tile0 = reinterpret_cast<const int4*>(up_i8)
                    + (((int64_t)pw * (hidden_dim >> 4) + d_blk0) * (lowrank >> 4)) * 16;
                if (d_sub0 == 0) {
                    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(tile0 + k_grp0 * 16));
                    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(tile0 + k_grp0 * 16 + 8));
                }
                pre_u0 = __ldcs(tile0 + k_grp0 * 16 + d_sub0);
                pre_u1 = __ldcs(tile0 + k_grp0 * 16 + 8 + d_sub0);
            } else {
                const int d_loc0 = ((d_blk0 & 1) << 3) + (pl & 7);
                const int4* tile0 = reinterpret_cast<const int4*>(up_i8)
                    + (((int64_t)pw * (hidden_dim >> 4) + (d_blk0 >> 1)) * (lowrank >> 4)) * 16;
                if ((pl & 7) == 0) {
                    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(tile0 + k_grp0 * 16 + ((d_blk0 & 1) << 3)));
                }
                pre_u0 = __ldcs(tile0 + (0 + k_grp0) * 16 + d_loc0);
            }
        }
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    int r_base = (int)blockIdx.y * R_TILE;
    int r_count = rows - r_base;
    if (r_count > R_TILE) r_count = R_TILE;
    float inv_hc = __fdividef(1.0f, (float)hc_mult);

    int d_blk = (int)blockIdx.x;
    int d_tile = (D_TILE == 16) ? d_blk : (d_blk >> 1);
    int d_half = (D_TILE == 16) ? 0 : ((d_blk & 1) << 3);
    int d_base = (D_TILE == 16) ? (d_blk << 4) : (d_blk << 3);
    int d_sub = lane & 7;
    int d_local = d_half + d_sub;
    int k_grp = lane >> 3;
    int d = d_base + d_sub;
    bool valid_d = (d < hidden_dim);
    bool repacked = ((hidden_dim & 15) == 0) && ((lowrank & 15) == 0);
    bool repacked_vec16 = repacked && ((reinterpret_cast<uintptr_t>(up_i8) & 15) == 0);
    es_internal::es_pdl_wait();

    // Reduce down_partials (or direct quantize of t_f16) into sh_t.
    {
        int lowrank_pad = (lowrank + 15) & ~15;
        if (lowrank_pad > SH_T_CAP) lowrank_pad = SH_T_CAP;
        if (down_partials_in != nullptr) {
            if constexpr (R_TILE == 1 && SH_T_CAP <= 512) {
                int r = r_base;
                int64_t row_part_off = (int64_t)r * SPLIT_K * total_m;
                if (lowrank <= 384) {
                    float tv[3], local_max = 0.0f;
                    #pragma unroll
                    for (int it = 0; it < 3; ++it) {
                        int i = tid + (it << 7);
                        if (i < lowrank) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                            float scaled = dot * inv_hc, t_val = scaled * gr_fast_sigmoid(scaled);
                            tv[it] = t_val;
                            local_max = fmaxf(local_max, fabsf(t_val));
                            if (blockIdx.x == 0 && t_out) t_out[(int64_t)r * lowrank + i] = t_val;
                        } else tv[it] = 0.0f;
                    }
                    local_max = gr_warp_max(local_max);
                    if (lane == 0) sh_wmax[warp] = local_max;
                    __syncthreads();
                    float block_max = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
                    float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
                    float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
                    if (tid == 0) sh_t_sc[0] = t_sc;
                    #pragma unroll
                    for (int it = 0; it < 3; ++it) {
                        int i = tid + (it << 7);
                        if (i < lowrank_pad) sh_t[0][i] = (i < lowrank) ? gr_quant1_i8(tv[it], inv_t_sc) : (int8_t)0;
                    }
                } else {
                    float tv[4], local_max = 0.0f;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        int i = tid + (it << 7);
                        if (i < lowrank) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                            float scaled = dot * inv_hc, t_val = scaled * gr_fast_sigmoid(scaled);
                            tv[it] = t_val;
                            local_max = fmaxf(local_max, fabsf(t_val));
                            if (blockIdx.x == 0 && t_out) t_out[(int64_t)r * lowrank + i] = t_val;
                        } else tv[it] = 0.0f;
                    }
                    local_max = gr_warp_max(local_max);
                    if (lane == 0) sh_wmax[warp] = local_max;
                    __syncthreads();
                    float block_max = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
                    float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
                    float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
                    if (tid == 0) sh_t_sc[0] = t_sc;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        int i = tid + (it << 7);
                        if (i < lowrank_pad) sh_t[0][i] = (i < lowrank) ? gr_quant1_i8(tv[it], inv_t_sc) : (int8_t)0;
                    }
                }
                if (blockIdx.x == 0 && warp == 0 && total_m > lowrank) {
                    int n_inj = total_m - lowrank;
                    for (int h_idx = lane; h_idx < n_inj; h_idx += 32) {
                        int j = lowrank + h_idx;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + j);
                        float p_val = 2.0f * gr_fast_sigmoid(dot * inv_hc);
                        if (inject_f32_out) inject_f32_out[(int64_t)r * GR_DECODE_MAX_HC + h_idx] = p_val;
                        if (post_out) post_out[(int64_t)r * hc_mult + h_idx] = p_val;
                    }
                }
            } else {
                #pragma unroll 1
                for (int rr = warp; rr < r_count; rr += 4) {
                    int r = r_base + rr;
                    int64_t row_part_off = (int64_t)r * SPLIT_K * total_m;
                    if (SH_T_CAP <= 512 && lowrank <= 384) {
                        float tv[12];
                        float local_max = 0.0f;
                        #pragma unroll
                        for (int it = 0; it < 12; ++it) {
                            int i = lane + (it << 5);
                            if (i < lowrank) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (int s = 0; s < SPLIT_K; ++s) {
                                    dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                                }
                                float scaled = dot * inv_hc;
                                float t_val = scaled * gr_fast_sigmoid(scaled);
                                tv[it] = t_val;
                                local_max = fmaxf(local_max, fabsf(t_val));
                                if (blockIdx.x == 0 && t_out) t_out[(int64_t)r * lowrank + i] = t_val;
                            } else {
                                tv[it] = 0.0f;
                            }
                        }
                        local_max = gr_warp_max(local_max);
                        half sc_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(local_max));
                        float t_sc = __half2float(sc_h);
                        float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
                        if (lane == 0) sh_t_sc[rr] = t_sc;
                        #pragma unroll
                        for (int it = 0; it < 12; ++it) {
                            int i = lane + (it << 5);
                            if (i < lowrank_pad) sh_t[rr][i] = (i < lowrank) ? gr_quant1_i8(tv[it], inv_t_sc) : (int8_t)0;
                        }
                    } else {
                        float local_max = 0.0f;
                        for (int i = lane; i < lowrank; i += 32) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                            float scaled = dot * inv_hc, t_val = scaled * gr_fast_sigmoid(scaled);
                            local_max = fmaxf(local_max, fabsf(t_val));
                            if (blockIdx.x == 0 && t_out) t_out[(int64_t)r * lowrank + i] = t_val;
                        }
                        local_max = gr_warp_max(local_max);
                        float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(local_max)));
                        float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
                        if (lane == 0) sh_t_sc[rr] = t_sc;
                        for (int i = lane; i < lowrank_pad; i += 32) {
                            if (i < lowrank) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                                float scaled = dot * inv_hc;
                                sh_t[rr][i] = gr_quant1_i8(scaled * gr_fast_sigmoid(scaled), inv_t_sc);
                            } else sh_t[rr][i] = (int8_t)0;
                        }
                    }
                    if (blockIdx.x == 0 && total_m > lowrank) {
                        int n_inj = total_m - lowrank;
                        for (int h_idx = lane; h_idx < n_inj; h_idx += 32) {
                            int j = lowrank + h_idx;
                            float dot = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + j);
                            float p_val = 2.0f * gr_fast_sigmoid(dot * inv_hc);
                            if (inject_f32_out) inject_f32_out[(int64_t)r * GR_DECODE_MAX_HC + h_idx] = p_val;
                            if (post_out) post_out[(int64_t)r * hc_mult + h_idx] = p_val;
                        }
                    }
                }
            }
        } else {
            const half* t_base_ptr = t_f16_in;
            for (int rr = warp; rr < r_count; rr += 4) {
                const half* t_src = t_base_ptr + (int64_t)(r_base + rr) * lowrank;
                float local_max = 0.0f;
                for (int i = lane; i < lowrank; i += 32) local_max = fmaxf(local_max, fabsf(__half2float(gr_ldg_half(t_src + i))));
                local_max = gr_warp_max(local_max);
                float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(local_max)));
                float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
                if (lane == 0) sh_t_sc[rr] = t_sc;
                for (int i = lane; i < lowrank_pad; i += 32)
                    sh_t[rr][i] = (i < lowrank) ? gr_quant1_i8(__half2float(gr_ldg_half(t_src + i)), inv_t_sc) : (int8_t)0;
            }
        }
    }
    __syncthreads();

    // 8 outputs/CTA: 4 k-groups (lane >> 3) x 8 consecutive outputs (lane & 7) per warp.
    // 8 contiguous int4 loads per k-group = 128B full cache-line coalescing, 2x CTA count for SM saturation.
    if constexpr (D_TILE == 16 && R_TILE == 1) {
        if (k_grp < 2 && warp >= hc_mult && r_count > 0) {
            sh_mix[warp][0][(k_grp << 3) + d_sub] = 0.0f;
        }
    } else if (k_grp == 0 && warp >= hc_mult) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) sh_mix[warp][rr][d_sub] = 0.0f;
        }
    }

    auto finish_up_h = [&](int32_t h, int (&idot)[R_TILE]) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) {
                idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 16);
                idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 8);
            }
        }
        if (valid_d) {
            int64_t row_idx = (int64_t)h * hidden_dim + d;
            float usc = __half2float(gr_ldg_half(up_sc + row_idx));
            auto store_rr = [&](int rr, int idot_v) {
                if (rr < r_count) {
                    int r = r_base + rr;
                    if constexpr (UPDATE_STREAMS && R_TILE > 1) {
                        float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                        float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + d));
                        int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                        streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                    }
                    float g_acc = (float)idot_v * (usc * sh_t_sc[rr]);
                    float gate = gr_fast_sigmoid(g_acc);
                    float normed = __half2float(gr_ldg_half(
                        norm_s_f16_in + (int64_t)r * hc_mult * hidden_dim + row_idx));
                    sh_mix[warp][rr][d_sub] = (h == warp) ? (gate * normed) : fmaf(gate, normed, sh_mix[warp][rr][d_sub]);
                }
            };
            if constexpr (R_TILE <= 2) {
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) { if ((rr & 3) == k_grp) store_rr(rr, idot[rr]); }
            } else if constexpr (R_TILE <= 4) {
                int v = (k_grp == 0) ? idot[0] : ((k_grp == 1) ? idot[1] : ((k_grp == 2) ? idot[2] : idot[3]));
                store_rr(k_grp, v);
            } else {
                int v0 = (k_grp == 0) ? idot[0] : ((k_grp == 1) ? idot[1] : ((k_grp == 2) ? idot[2] : idot[3]));
                int v1 = (k_grp == 0) ? idot[4] : ((k_grp == 1) ? idot[5] : ((k_grp == 2) ? idot[6] : idot[7]));
                #pragma unroll 1
                for (int g = 0; g < 2; ++g) store_rr(k_grp + (g << 2), (g == 0) ? v0 : v1);
            }
        }
    };

    if (repacked_vec16) {
        const int hd16 = hidden_dim >> 4;
        const int lr16 = lowrank >> 4;
        const int4* u16_base = reinterpret_cast<const int4*>(up_i8);
        if constexpr (R_TILE >= 4) {
            const int gid = lane >> 2, tid4 = lane & 3, n0 = tid4 << 1;
            const bool has_r0 = (gid < R_TILE) && (gid < r_count);
            const bool has_r8 = (R_TILE > 8) && (gid + 8 < r_count);
            const uint32_t* t_row0 = has_r0 ? reinterpret_cast<const uint32_t*>(sh_t[(R_TILE >= 8) ? gid : (gid & (R_TILE - 1))]) : nullptr;
            const uint32_t* t_row8 = has_r8 ? reinterpret_cast<const uint32_t*>(sh_t[(R_TILE > 8) ? (gid + 8) : 0]) : nullptr;
            for (int32_t h = warp; h < hc_mult; h += 4) {
                const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                    u16_base + (((int64_t)h * hd16 + d_tile) * lr16) * 16);
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                #pragma unroll 2
                for (int kt = 0; kt < lr16; kt += 2) {
                    uint32_t a0 = has_r0 ? t_row0[(kt << 2) + tid4] : 0u;
                    uint32_t a1 = has_r8 ? t_row8[(kt << 2) + tid4] : 0u;
                    uint32_t a2 = (has_r0 && (kt + 1 < lr16)) ? t_row0[((kt + 1) << 2) + tid4] : 0u;
                    uint32_t a3 = (has_r8 && (kt + 1 < lr16)) ? t_row8[((kt + 1) << 2) + tid4] : 0u;
                    uint32_t b0 = __ldcs(tile_u32 + ((kt * 16 + d_half + gid) << 2) + tid4);
                    uint32_t b1 = (kt + 1 < lr16) ? __ldcs(tile_u32 + (((kt + 1) * 16 + d_half + gid) << 2) + tid4) : 0u;
                    gr_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
                }
                auto store_rn = [&](int rr, int n, int idot_v, float usc, float pw) {
                    int dd = d_base + n;
                    if (rr < r_count && dd < hidden_dim) {
                        int r = r_base + rr;
                        int64_t row_idx = (int64_t)h * hidden_dim + dd;
                        if constexpr (UPDATE_STREAMS) {
                            float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + dd));
                            int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                            streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                        }
                        float gate = gr_fast_sigmoid((float)idot_v * (usc * sh_t_sc[rr]));
                        float normed = __half2float(gr_ldg_half(norm_s_f16_in + (int64_t)r * hc_mult * hidden_dim + row_idx));
                        sh_mix[warp][rr][n] = (h == warp) ? (gate * normed) : fmaf(gate, normed, sh_mix[warp][rr][n]);
                    }
                };
                float usc0 = (d_base + n0 < hidden_dim) ? __half2float(gr_ldg_half(up_sc + (int64_t)h * hidden_dim + d_base + n0)) : 0.0f;
                float usc1 = (d_base + n0 + 1 < hidden_dim) ? __half2float(gr_ldg_half(up_sc + (int64_t)h * hidden_dim + d_base + n0 + 1)) : 0.0f;
                if (has_r0) {
                    float pw0 = UPDATE_STREAMS ? __ldg(prev_post_upd + (int64_t)(r_base + gid) * hc_mult + h) : 0.0f;
                    store_rn(gid, n0, c0, usc0, pw0);
                    store_rn(gid, n0 + 1, c1, usc1, pw0);
                }
                if constexpr (R_TILE > 8) {
                    if (has_r8) {
                        float pw8 = UPDATE_STREAMS ? __ldg(prev_post_upd + (int64_t)(r_base + gid + 8) * hc_mult + h) : 0.0f;
                        store_rn(gid + 8, n0, c2, usc0, pw8);
                        store_rn(gid + 8, n0 + 1, c3, usc1, pw8);
                    }
                }
            }
        } else if constexpr (D_TILE == 16 && R_TILE == 1) {
            for (int32_t h = warp; h < hc_mult; h += 4) {
                const int4* tile_ptr = u16_base + (((int64_t)h * hd16 + d_tile) * lr16) * 16;
                int idot0 = 0, idot1 = 0;
                int kt = 0;
                if constexpr (SH_T_CAP <= 512) {
                    if (lr16 >= 4) {
                        int4 cur0 = (h == warp) ? pre_u0 : __ldcs(tile_ptr + k_grp * 16 + d_sub);
                        int4 cur1 = (h == warp) ? pre_u1 : __ldcs(tile_ptr + k_grp * 16 + 8 + d_sub);
                        for (; kt + 7 < lr16; kt += 4) {
                            int4 nxt0 = __ldcs(tile_ptr + (kt + 4 + k_grp) * 16 + d_sub);
                            int4 nxt1 = __ldcs(tile_ptr + (kt + 4 + k_grp) * 16 + 8 + d_sub);
                            int4 tv = reinterpret_cast<const int4*>(sh_t[0])[kt + k_grp];
                            idot0 = gr_dp4a_i4(tv, cur0, idot0);
                            idot1 = gr_dp4a_i4(tv, cur1, idot1);
                            cur0 = nxt0;
                            cur1 = nxt1;
                        }
                        int4 tv = reinterpret_cast<const int4*>(sh_t[0])[kt + k_grp];
                        idot0 = gr_dp4a_i4(tv, cur0, idot0);
                        idot1 = gr_dp4a_i4(tv, cur1, idot1);
                        kt += 4;
                    }
                } else {
                    for (; kt + 3 < lr16; kt += 4) {
                        int4 uv0 = __ldcs(tile_ptr + (kt + k_grp) * 16 + d_sub);
                        int4 uv1 = __ldcs(tile_ptr + (kt + k_grp) * 16 + 8 + d_sub);
                        int4 tv = reinterpret_cast<const int4*>(sh_t[0])[kt + k_grp];
                        idot0 = gr_dp4a_i4(tv, uv0, idot0);
                        idot1 = gr_dp4a_i4(tv, uv1, idot1);
                    }
                }
                if (kt + k_grp < lr16) {
                    int4 uv0 = __ldcs(tile_ptr + (kt + k_grp) * 16 + d_sub);
                    int4 uv1 = __ldcs(tile_ptr + (kt + k_grp) * 16 + 8 + d_sub);
                    int4 tv = reinterpret_cast<const int4*>(sh_t[0])[kt + k_grp];
                    idot0 = gr_dp4a_i4(tv, uv0, idot0);
                    idot1 = gr_dp4a_i4(tv, uv1, idot1);
                }
                idot0 += __shfl_xor_sync(0xFFFFFFFFu, idot0, 16);
                idot0 += __shfl_xor_sync(0xFFFFFFFFu, idot0, 8);
                idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 16);
                idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 8);
                if (k_grp < 2 && r_count > 0) {
                    int d_out = (k_grp << 3) + d_sub;
                    int dd = d_base + d_out;
                    int idot_v = (k_grp == 0) ? idot0 : idot1;
                    int r = r_base;
                    int64_t row_idx = (int64_t)h * hidden_dim + dd;
                    float usc = __half2float(gr_ldg_half(up_sc + row_idx));
                    float g_acc = (float)idot_v * (usc * sh_t_sc[0]);
                    float gate = gr_fast_sigmoid(g_acc);
                    float normed = __half2float(gr_ldg_half(
                        norm_s_f16_in + (int64_t)r * hc_mult * hidden_dim + row_idx));
                    sh_mix[warp][0][d_out] = (h == warp) ? (gate * normed) : fmaf(gate, normed, sh_mix[warp][0][d_out]);
                }
            }
        } else {
        for (int32_t h = warp; h < hc_mult; h += 4) {
            const int4* tile_ptr = u16_base + (((int64_t)h * hd16 + d_tile) * lr16) * 16;
            int idot[R_TILE];
            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) idot[rr] = 0;
            int kt = 0;
            if constexpr (R_TILE <= 8 && SH_T_CAP <= 512) {
                if (lr16 >= 4) {
                    int4 cur0 = (h == warp) ? pre_u0 : __ldcs(tile_ptr + k_grp * 16 + d_local);
                    for (; kt + 7 < lr16; kt += 4) {
                        int4 nxt0 = __ldcs(tile_ptr + (kt + 4 + k_grp) * 16 + d_local);
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr)
                            idot[rr] = gr_dp4a_i4(reinterpret_cast<const int4*>(sh_t[rr])[kt + k_grp], cur0, idot[rr]);
                        cur0 = nxt0;
                    }
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr)
                        idot[rr] = gr_dp4a_i4(reinterpret_cast<const int4*>(sh_t[rr])[kt + k_grp], cur0, idot[rr]);
                    kt += 4;
                }
            } else {
                for (; kt + 3 < lr16; kt += 4) {
                    int4 uv = __ldcs(tile_ptr + (kt + k_grp) * 16 + d_local);
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr)
                        idot[rr] = gr_dp4a_i4(reinterpret_cast<const int4*>(sh_t[rr])[kt + k_grp], uv, idot[rr]);
                }
            }
            if (kt + k_grp < lr16) {
                int4 uv = __ldcs(tile_ptr + (kt + k_grp) * 16 + d_local);
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    idot[rr] = gr_dp4a_i4(reinterpret_cast<const int4*>(sh_t[rr])[kt + k_grp], uv, idot[rr]);
                }
            }
            finish_up_h(h, idot);
        }
        }
    } else {
        for (int32_t h = warp; h < hc_mult; h += 4) {
            for (int rr = 0; rr < r_count; ++rr) {
                int id = 0;
                if (repacked) {
                    const int8_t* tile_ptr = up_i8 + ((((int64_t)h * (hidden_dim >> 4) + d_tile) * (lowrank >> 4)) * 16) * 16;
                    for (int kt = k_grp; kt < (lowrank >> 4); kt += 4) {
                        const int8_t* up_k = tile_ptr + ((int64_t)kt * 16 + d_local) * 16;
                        const int8_t* tk = sh_t[rr] + (kt << 4);
                        #pragma unroll
                        for (int b = 0; b < 16; ++b) id += (int)tk[b] * (int)up_k[b];
                    }
                } else if (valid_d) {
                    const int8_t* up_row = up_i8 + ((int64_t)h * hidden_dim + d) * lowrank;
                    for (int i = k_grp; i < lowrank; i += 4) id += (int)sh_t[rr][i] * (int)up_row[i];
                }
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 16);
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 8);
                if (valid_d && k_grp == 0) {
                    int r = r_base + rr;
                    int64_t row_idx = (int64_t)h * hidden_dim + d;
                    float usc = __half2float(gr_ldg_half(up_sc + row_idx));
                    if constexpr (UPDATE_STREAMS && R_TILE > 1) {
                        float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                        float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + d));
                        int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                        streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                    }
                    float gate = gr_fast_sigmoid((float)id * (usc * sh_t_sc[rr]));
                    float normed = __half2float(gr_ldg_half(norm_s_f16_in + (int64_t)r * hc_mult * hidden_dim + row_idx));
                    sh_mix[warp][rr][d_sub] = (h == warp) ? (gate * normed) : fmaf(gate, normed, sh_mix[warp][rr][d_sub]);
                }
            }
        }
    }

    if constexpr (UPDATE_STREAMS && R_TILE == 1) {
        if (r_count > 0) {
            constexpr int N_VEC4 = D_TILE >> 2;
            const int r = r_base;
            const half* sub_row = sub_f16_upd + (int64_t)r * hidden_dim + d_base;
            const bool vec4_ok = (d_base + D_TILE <= hidden_dim) &&
                ((hidden_dim & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(streams_f32_upd) & 15) == 0) &&
                ((reinterpret_cast<uintptr_t>(sub_row) & 7) == 0);
            if (vec4_ok) {
                if (lane < N_VEC4) {
                    const float4 sub_v = load_half4_as_float4(sub_row + (lane << 2));
                    for (int32_t h = warp; h < hc_mult; h += 4) {
                        const float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                        float4* s4 = reinterpret_cast<float4*>(
                            streams_f32_upd + ((int64_t)r * hc_mult + h) * hidden_dim + d_base);
                        float4 cur = s4[lane];
                        cur.x = fmaf(pw, sub_v.x, cur.x);
                        cur.y = fmaf(pw, sub_v.y, cur.y);
                        cur.z = fmaf(pw, sub_v.z, cur.z);
                        cur.w = fmaf(pw, sub_v.w, cur.w);
                        s4[lane] = cur;
                    }
                }
            } else if (lane < D_TILE && d_base + lane < hidden_dim) {
                const float sub_v = __half2float(gr_ldg_half(sub_row + lane));
                for (int32_t h = warp; h < hc_mult; h += 4) {
                    const float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                    const int64_t s_idx = ((int64_t)r * hc_mult + h) * hidden_dim + d_base + lane;
                    streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                }
            }
        }
    }

    __syncthreads();

    if constexpr (D_TILE == 16 && R_TILE == 1) {
        if (tid < 2 && r_count > 0) {
            int off = tid << 3;
            float s[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                s[u] = (sh_mix[0][0][off + u] + sh_mix[1][0][off + u] + sh_mix[2][0][off + u] + sh_mix[3][0][off + u]) * inv_hc;
            }
            half2 o0 = __floats2half2_rn(s[0], s[1]), o1 = __floats2half2_rn(s[2], s[3]);
            half2 o2 = __floats2half2_rn(s[4], s[5]), o3 = __floats2half2_rn(s[6], s[7]);
            uint4 out = make_uint4(
                *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
            *reinterpret_cast<uint4*>(mixed_f16 + (int64_t)r_base * hidden_dim + d_base + off) = out;
        }
    } else if (d_base + 8 <= hidden_dim &&
        ((hidden_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(mixed_f16 + d_base) & 15) == 0)) {
        if (tid < r_count) {
            int rr = tid;
            float s[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                s[u] = (sh_mix[0][rr][u] + sh_mix[1][rr][u] + sh_mix[2][rr][u] + sh_mix[3][rr][u]) * inv_hc;
            }
            half2 o0 = __floats2half2_rn(s[0], s[1]), o1 = __floats2half2_rn(s[2], s[3]);
            half2 o2 = __floats2half2_rn(s[4], s[5]), o3 = __floats2half2_rn(s[6], s[7]);
            uint4 out = make_uint4(
                *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
            *reinterpret_cast<uint4*>(mixed_f16 + (int64_t)(r_base + rr) * hidden_dim + d_base) = out;
        }
    } else if (tid < r_count * 8) {
        int rr = tid >> 3;
        int dl = tid & 7;
        if (d_base + dl < hidden_dim) {
            float tot = sh_mix[0][rr][dl] + sh_mix[1][rr][dl] + sh_mix[2][rr][dl] + sh_mix[3][rr][dl];
            mixed_f16[(int64_t)(r_base + rr) * hidden_dim + d_base + dl] = __float2half_rn(tot * inv_hc);
        }
    }
    gr_pdl_trigger();
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void gr_fwht128_halfwarp(float (&v)[8], int hlane) {
    {
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        float a4 = v[4] + v[5], a5 = v[4] - v[5];
        float a6 = v[6] + v[7], a7 = v[6] - v[7];
        float b0 = a0 + a2, b2 = a0 - a2;
        float b1 = a1 + a3, b3 = a1 - a3;
        float b4 = a4 + a6, b6 = a4 - a6;
        float b5 = a5 + a7, b7 = a5 - a7;
        v[0] = b0 + b4; v[4] = b0 - b4;
        v[1] = b1 + b5; v[5] = b1 - b5;
        v[2] = b2 + b6; v[6] = b2 - b6;
        v[3] = b3 + b7; v[7] = b3 - b7;
    }
    #pragma unroll
    for (int delta = 1; delta <= 8; delta <<= 1) {
        const bool hi = ((hlane & delta) != 0);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[k], delta);
            v[k] = hi ? (other - v[k]) : (v[k] + other);
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831844f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] *= INV_SQRT128;
    }
}
#endif

__device__ __forceinline__ void gr_fwht64_warp(float& v0, float& v1, int lane) {
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a;
    v1 = b;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        const bool hi = ((lane & delta) != 0);
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, delta);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, delta);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    constexpr float INV_SQRT64 = 0.125f;
    v0 *= INV_SQRT64;
    v1 *= INV_SQRT64;
}

__device__ __forceinline__ int gr_warp_sum_i32(int v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    }
    return v;
}

// 2-kernel 0-spin INT4 c=1 decode Kernel 1 (sm_90+ 4-CTA cluster):
// Apply + RMSNorm + FWHT-128 + INT8 quant + INT4 Down GEMV + exact FP16 Inject + DSMEM reduce.
__global__ __launch_bounds__(320, 2) void gr_norm_down_cluster_int4_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    const uint8_t* __restrict__ down_i4,
    const half* __restrict__ down_sc,
    const half* __restrict__ inject_f16,
    float rms_eps,
    int32_t total_m,
    GrStaticBufs bufs)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int NUM_WARPS = 10;
    constexpr int CTA_N = 10;
    constexpr int H_DIM = 2560;
    constexpr int K_DIM = 4 * H_DIM;
    constexpr int LR = 320;
    __shared__ alignas(16) int8_t sh_s_i8[H_DIM];
    __shared__ alignas(16) half sh_s_f16[H_DIM];
    __shared__ float sh_warps[NUM_WARPS];
    __shared__ int32_t sh_isum[NUM_WARPS];
    __shared__ float sh_cta[3][CTA_N];

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int s = (int)cluster.block_rank();
    const int group = (int)blockIdx.x >> 2;
    const int n_groups = (int)gridDim.x >> 2;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half_warp = tid >> 4;
    const int hlane = tid & 15;
    const int d8_idx = (half_warp << 4) + hlane;
    const int j = group * CTA_N + warp;
    const bool valid_j = (warp < CTA_N) && (j < total_m);
    const bool is_exact_inj = (j >= LR) && (inject_f16 != nullptr);
    const bool cta_has_exact_inj = (inject_f16 != nullptr) && ((group * CTA_N + CTA_N) > LR);
    const int64_t h_off = (int64_t)s * H_DIM;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + h_off) : nullptr;
    const bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));
    const bool write_norm_f16 = (half_warp == group || (group == 0 && half_warp >= n_groups));

    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    const uint4 nw_u4 = (nw_ptr && vec8_nw)
        ? __ldg(reinterpret_cast<const uint4*>(nw_ptr) + d8_idx)
        : make_uint4(0u, 0u, 0u, 0u);

    const uint64_t l2_pol = es_evict_first_policy();
    const uint4* w0_ptr = nullptr;
    uint4 pre_w0 = make_uint4(0u, 0u, 0u, 0u);
    if (valid_j && !is_exact_inj) {
        w0_ptr = reinterpret_cast<const uint4*>(
            down_i4 + (int64_t)j * (K_DIM >> 1) + (int64_t)(s * 2) * 640);
        pre_w0 = es_ld_evict_first_u32x4(w0_ptr + lane, l2_pol);
    }

    es_internal::es_pdl_wait();

    const float* s_ptr = streams_f32 + h_off;
    const bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    const bool vec8_sub = ((reinterpret_cast<uintptr_t>(sublayer_out_f16) & 15) == 0);
    const float pw = prev_post_f32[s];

    float4 sv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    gr_load_apply8(s_ptr, sublayer_out_f16, pw, d8_idx, vec4_s, vec8_sub, sv0, sv1);
    float sq = fmaf(sv0.x, sv0.x, fmaf(sv0.y, sv0.y, fmaf(sv0.z, sv0.z, fmaf(sv0.w, sv0.w,
               fmaf(sv1.x, sv1.x, fmaf(sv1.y, sv1.y, fmaf(sv1.z, sv1.z, sv1.w * sv1.w)))))));

    const float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps);
    const float rmr = rsqrtf(fmaf(total_sq, 1.0f / (float)H_DIM, rms_eps));

    float v[8];
    if (nw_ptr && vec8_nw) {
        float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.x));
        float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.y));
        float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.z));
        float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.w));
        v[0] = sv0.x * rmr * (1.0f + n0.x); v[1] = sv0.y * rmr * (1.0f + n0.y);
        v[2] = sv0.z * rmr * (1.0f + n1.x); v[3] = sv0.w * rmr * (1.0f + n1.y);
        v[4] = sv1.x * rmr * (1.0f + n2.x); v[5] = sv1.y * rmr * (1.0f + n2.y);
        v[6] = sv1.z * rmr * (1.0f + n3.x); v[7] = sv1.w * rmr * (1.0f + n3.y);
    } else {
        gr_norm8_apply_weight(sv0, sv1, nw_ptr, d8_idx, false, true, rmr, v);
    }
    if (write_norm_f16) gr_store_f16_8(bufs.norm_s_f16 + h_off, d8_idx, v);
    if (cta_has_exact_inj) gr_store_f16_8(sh_s_f16, d8_idx, v);

    gr_fwht128_halfwarp(v, hlane);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = gr_warp_max(amax);
    if (lane == 0) sh_warps[warp] = amax;
    __syncthreads();

    const float bmax0 = fmaxf(fmaxf(sh_warps[0], sh_warps[1]), fmaxf(fmaxf(sh_warps[2], sh_warps[3]), sh_warps[4]));
    const float bmax1 = fmaxf(fmaxf(sh_warps[5], sh_warps[6]), fmaxf(fmaxf(sh_warps[7], sh_warps[8]), sh_warps[9]));
    const float sc0_f = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(bmax0)));
    const float sc1_f = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(bmax1)));
    const float inv_sc = (warp < 5)
        ? ((sc0_f > 0.0f) ? __fdividef(1.0f, sc0_f) : 0.0f)
        : ((sc1_f > 0.0f) ? __fdividef(1.0f, sc1_f) : 0.0f);

    uint32_t lo = 0u, hi = 0u;
    int lsum = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int8_t q0 = gr_quant1_i8(v[k], inv_sc);
        const int8_t q1 = gr_quant1_i8(v[k + 4], inv_sc);
        lsum += (int)q0 + (int)q1;
        lo |= (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << (k * 8));
        hi |= (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << (k * 8));
    }
    reinterpret_cast<uint2*>(sh_s_i8)[d8_idx] = make_uint2(lo, hi);
    lsum = gr_warp_sum_i32(lsum);
    if (lane == 0) sh_isum[warp] = lsum;
    __syncthreads();

    const int32_t xsum0 = sh_isum[0] + sh_isum[1] + sh_isum[2] + sh_isum[3] + sh_isum[4];
    const int32_t xsum1 = sh_isum[5] + sh_isum[6] + sh_isum[7] + sh_isum[8] + sh_isum[9];

    float f_acc = 0.0f;
    if (valid_j) {
        if (is_exact_inj) {
            const half* inj_row = inject_f16 + (int64_t)(j - LR) * K_DIM + h_off;
            if ((reinterpret_cast<uintptr_t>(inj_row) & 15) == 0) {
                const uint4* w8 = reinterpret_cast<const uint4*>(inj_row);
                for (int c = lane; c < (H_DIM >> 3); c += 32) {
                    f_acc = gr_dot_f16x8(reinterpret_cast<const uint4*>(sh_s_f16)[c], __ldg(w8 + c), f_acc);
                }
            } else {
                for (int d = lane; d < H_DIM; d += 32) {
                    f_acc = fmaf(__half2float(sh_s_f16[d]), __half2float(__ldg(inj_row + d)), f_acc);
                }
            }
            f_acc = gr_warp_sum(f_acc);
        } else {
            const int4* s0_ptr = reinterpret_cast<const int4*>(sh_s_i8);
            const int4* s1_ptr = s0_ptr + 80;
            const uint4* w1_ptr = w0_ptr + 40;

            auto dp4a_i4_nib = [](int4 s_lo, int4 s_hi, uint4 p, int acc) -> int {
                int4 p_lo = make_int4(
                    static_cast<int>(p.x & 0x0F0F0F0Fu), static_cast<int>(p.y & 0x0F0F0F0Fu),
                    static_cast<int>(p.z & 0x0F0F0F0Fu), static_cast<int>(p.w & 0x0F0F0F0Fu));
                int4 p_hi = make_int4(
                    static_cast<int>((p.x >> 4) & 0x0F0F0F0Fu), static_cast<int>((p.y >> 4) & 0x0F0F0F0Fu),
                    static_cast<int>((p.z >> 4) & 0x0F0F0F0Fu), static_cast<int>((p.w >> 4) & 0x0F0F0F0Fu));
                acc = gr_dp4a_i4(s_lo, p_lo, acc);
                return gr_dp4a_i4(s_hi, p_hi, acc);
            };

            int isum0 = dp4a_i4_nib(s0_ptr[lane * 2], s0_ptr[lane * 2 + 1], pre_w0, 0);
            if (lane < 8) {
                const int k2 = lane + 32;
                isum0 = dp4a_i4_nib(s0_ptr[k2 * 2], s0_ptr[k2 * 2 + 1], es_ld_evict_first_u32x4(w0_ptr + k2, l2_pol), isum0);
            }
            isum0 = gr_warp_sum_i32(isum0);

            int isum1 = dp4a_i4_nib(s1_ptr[lane * 2], s1_ptr[lane * 2 + 1], es_ld_evict_first_u32x4(w1_ptr + lane, l2_pol), 0);
            if (lane < 8) {
                const int k2 = lane + 32;
                isum1 = dp4a_i4_nib(s1_ptr[k2 * 2], s1_ptr[k2 * 2 + 1], es_ld_evict_first_u32x4(w1_ptr + k2, l2_pol), isum1);
            }
            isum1 = gr_warp_sum_i32(isum1);

            const float wsc0 = __half2float(gr_ldg_half(down_sc + (int64_t)j * 8 + s * 2 + 0));
            const float wsc1 = __half2float(gr_ldg_half(down_sc + (int64_t)j * 8 + s * 2 + 1));
            f_acc = fmaf((float)(isum0 - 8 * xsum0), wsc0 * sc0_f,
                         (float)(isum1 - 8 * xsum1) * (wsc1 * sc1_f));
        }
    }

    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (s != 0 && valid_j && lane == 0) {
        *cluster.map_shared_rank(&sh_cta[s - 1][warp], 0) = f_acc;
    }
    cluster.sync();
    if (s == 0 && valid_j && lane == 0) {
        bufs.down_partials[j] = f_acc + sh_cta[0][warp] + sh_cta[1][warp] + sh_cta[2][warp];
    }
#else
    (void)streams_f32;
    (void)sublayer_out_f16;
    (void)prev_post_f32;
    (void)next_hc_norm_w;
    (void)down_i4;
    (void)down_sc;
    (void)inject_f16;
    (void)rms_eps;
    (void)total_m;
    (void)bufs;
#endif
    es_internal::es_pdl_trigger_block();
}

// 2-kernel 0-spin INT4 c=1 decode Kernel 2 (grid = 160, block = 160):
// 5-warp parallel SiLU + FWHT-64 + INT8 quant + 4-warp INT4 Up GEMV + streams_f32 writeback + mixed_f16 store.
__global__ __launch_bounds__(160, 6) void gr_mix_up_int4_decode_v2_kernel(
    const uint8_t* __restrict__ up_i4,
    const half* __restrict__ up_sc,
    const float* __restrict__ down_partials_in,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    float* __restrict__ inject_f32_out,
    const half* __restrict__ norm_s_f16_in,
    half* __restrict__ mixed_f16,
    int32_t total_m,
    float* __restrict__ streams_f32_upd,
    const half* __restrict__ sub_f16_upd,
    const float* __restrict__ prev_post_upd)
{
    constexpr int H_DIM = 2560;
    constexpr int LR = 320;
    constexpr int HD16 = H_DIM >> 4;  // 160
    constexpr int LR32 = LR >> 5;     // 10

    __shared__ alignas(16) int8_t sh_t[LR];
    __shared__ float sh_wmax[5];
    __shared__ int32_t sh_wsum[5];
    __shared__ float sh_mix[4][16];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_blk = (int)blockIdx.x;
    const int k_grp = lane >> 3;
    const int d_sub = lane & 7;

    // Preload first two up_i4 tiles (ks = k_grp, k_grp + 4) on warps 0..3 before es_pdl_wait().
    const uint64_t l2_pol = es_evict_first_policy();
    const uint4* tile0 = nullptr;
    uint4 pre_p0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_p1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_p0_4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_p1_4 = make_uint4(0u, 0u, 0u, 0u);
    if (warp < 4) {
        tile0 = reinterpret_cast<const uint4*>(up_i4)
            + (((int64_t)warp * HD16 + d_blk) * LR32) * 16;
        pre_p0 = es_ld_evict_first_u32x4(tile0 + k_grp * 16 + d_sub, l2_pol);
        pre_p1 = es_ld_evict_first_u32x4(tile0 + k_grp * 16 + 8 + d_sub, l2_pol);
        pre_p0_4 = es_ld_evict_first_u32x4(tile0 + (k_grp + 4) * 16 + d_sub, l2_pol);
        pre_p1_4 = es_ld_evict_first_u32x4(tile0 + (k_grp + 4) * 16 + 8 + d_sub, l2_pol);
    }

    es_internal::es_pdl_wait();

    // SiLU + FWHT-64 over 5 blocks of 64 in parallel (warps 0..4 handle blocks 0..4).
    const int i0 = warp * 64 + lane * 2;
    const int i1 = i0 + 1;
    const float s0 = __ldg(down_partials_in + i0) * 0.25f;
    const float s1 = __ldg(down_partials_in + i1) * 0.25f;
    float t0 = s0 * gr_fast_sigmoid(s0);
    float t1 = s1 * gr_fast_sigmoid(s1);
    if (d_blk == 0 && t_out) {
        t_out[i0] = t0;
        t_out[i1] = t1;
    }
    gr_fwht64_warp(t0, t1, lane);
    const float wmax = gr_warp_max(fmaxf(fabsf(t0), fabsf(t1)));
    if (lane == 0) sh_wmax[warp] = wmax;
    __syncthreads();

    const float block_max = fmaxf(
        fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3])),
        sh_wmax[4]);
    const float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
    const float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;

    const int8_t q0 = gr_quant1_i8(t0, inv_t_sc);
    const int8_t q1 = gr_quant1_i8(t1, inv_t_sc);
    sh_t[i0] = q0;
    sh_t[i1] = q1;
    const int wsum = gr_warp_sum_i32((int)q0 + (int)q1);
    if (lane == 0) sh_wsum[warp] = wsum;

    if (d_blk == 0 && warp == 4 && total_m > LR && lane < 4) {
        const float p_val = 2.0f * gr_fast_sigmoid(__ldg(down_partials_in + LR + lane) * 0.25f);
        if (inject_f32_out) inject_f32_out[lane] = p_val;
        if (post_out) post_out[lane] = p_val;
    }
    __syncthreads();

    if (warp < 4) {
        const int32_t t_sum = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3] + sh_wsum[4];
        const int4* t16 = reinterpret_cast<const int4*>(sh_t);

        auto dp4a_i4_nib = [](int4 t_lo, int4 t_hi, uint4 p, int acc) -> int {
            int4 p_lo = make_int4(
                static_cast<int>(p.x & 0x0F0F0F0Fu), static_cast<int>(p.y & 0x0F0F0F0Fu),
                static_cast<int>(p.z & 0x0F0F0F0Fu), static_cast<int>(p.w & 0x0F0F0F0Fu));
            int4 p_hi = make_int4(
                static_cast<int>((p.x >> 4) & 0x0F0F0F0Fu), static_cast<int>((p.y >> 4) & 0x0F0F0F0Fu),
                static_cast<int>((p.z >> 4) & 0x0F0F0F0Fu), static_cast<int>((p.w >> 4) & 0x0F0F0F0Fu));
            acc = gr_dp4a_i4(t_lo, p_lo, acc);
            return gr_dp4a_i4(t_hi, p_hi, acc);
        };

        int idot0 = dp4a_i4_nib(t16[k_grp * 2], t16[k_grp * 2 + 1], pre_p0, 0);
        int idot1 = dp4a_i4_nib(t16[k_grp * 2], t16[k_grp * 2 + 1], pre_p1, 0);

        uint4 p0_8 = make_uint4(0u, 0u, 0u, 0u);
        uint4 p1_8 = make_uint4(0u, 0u, 0u, 0u);
        if (k_grp < 2) {
            const int ks8 = k_grp + 8;
            p0_8 = es_ld_evict_first_u32x4(tile0 + ks8 * 16 + d_sub, l2_pol);
            p1_8 = es_ld_evict_first_u32x4(tile0 + ks8 * 16 + 8 + d_sub, l2_pol);
        }

        {
            const int ks = k_grp + 4;
            idot0 = dp4a_i4_nib(t16[ks * 2], t16[ks * 2 + 1], pre_p0_4, idot0);
            idot1 = dp4a_i4_nib(t16[ks * 2], t16[ks * 2 + 1], pre_p1_4, idot1);
        }
        if (k_grp < 2) {
            const int ks = k_grp + 8;
            idot0 = dp4a_i4_nib(t16[ks * 2], t16[ks * 2 + 1], p0_8, idot0);
            idot1 = dp4a_i4_nib(t16[ks * 2], t16[ks * 2 + 1], p1_8, idot1);
        }

        idot0 += __shfl_xor_sync(0xFFFFFFFFu, idot0, 16);
        idot0 += __shfl_xor_sync(0xFFFFFFFFu, idot0, 8);
        idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 16);
        idot1 += __shfl_xor_sync(0xFFFFFFFFu, idot1, 8);

        if (k_grp < 2) {
            const int col = (k_grp << 3) + d_sub;
            const int d = (d_blk << 4) + col;
            const int idot_v = (k_grp == 0) ? idot0 : idot1;
            const int64_t row_idx = (int64_t)warp * H_DIM + d;
            const float pw = __ldg(prev_post_upd + warp);
            const float sub_v = __half2float(gr_ldg_half(sub_f16_upd + d));
            streams_f32_upd[row_idx] = fmaf(pw, sub_v, streams_f32_upd[row_idx]);
            const float usc = __half2float(gr_ldg_half(up_sc + row_idx));
            const float g_acc = (float)(idot_v - 8 * t_sum) * (usc * t_sc);
            const float gate = gr_fast_sigmoid(g_acc);
            const float normed = __half2float(gr_ldg_half(norm_s_f16_in + row_idx));
            sh_mix[warp][col] = gate * normed;
        }
    }
    __syncthreads();

    if (tid < 16) {
        const float sum = (sh_mix[0][tid] + sh_mix[1][tid] + sh_mix[2][tid] + sh_mix[3][tid]) * 0.25f;
        mixed_f16[(d_blk << 4) + tid] = __float2half_rn(sum);
    }
    es_internal::es_pdl_trigger_block();
}

}  // namespace

namespace gr_i8_dec_internal {

cudaError_t launch_mix_up_int8_decode_v2(
    int r_tile, int sh_t_cap, int split_k, bool update_streams,
    const int8_t* up_i8, const half* up_sc, const half* t_f16,
    const float* down_partials, float* post_out, float* dots_f32,
    float* inject_f32, const half* norm_s_f16, half* mixed_f16,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m,
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    cudaStream_t cu_stream)
{
    auto go = [&](auto rt_tag, auto cap_tag, auto sk_tag, auto upd_tag) -> cudaError_t {
        constexpr int RT = decltype(rt_tag)::value;
        constexpr int CAP = decltype(cap_tag)::value;
        constexpr int SK = decltype(sk_tag)::value;
        constexpr bool UPD = decltype(upd_tag)::value;
        dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)((rows + RT - 1) / RT), 1u);
        return launch_kernel_pdl(
            gr_mix_up_int8_decode_v2_kernel<RT, CAP, SK, UPD>, up_grid, dim3(128), 0, cu_stream,
            up_i8, up_sc, t_f16, down_partials,
            post_out, dots_f32, inject_f32, norm_s_f16, mixed_f16,
            rows, hidden_dim, hc_mult, lowrank, total_m,
            streams_f32, sublayer_out_f16, prev_post_f32);
    };
    if (!update_streams && split_k == GR_INT8_SPLIT_K) {
        if (sh_t_cap == GR_DECODE_MAX_M && r_tile == 1) {
            return go(std::integral_constant<int, 1>{}, std::integral_constant<int, GR_DECODE_MAX_M>{},
                      std::integral_constant<int, GR_INT8_SPLIT_K>{}, std::integral_constant<bool, false>{});
        }
        if (sh_t_cap == 512) {
            switch (r_tile) {
                case 1:  return go(std::integral_constant<int, 1>{},  std::integral_constant<int, 512>{}, std::integral_constant<int, GR_INT8_SPLIT_K>{}, std::integral_constant<bool, false>{});
                case 2:  return go(std::integral_constant<int, 2>{},  std::integral_constant<int, 512>{}, std::integral_constant<int, GR_INT8_SPLIT_K>{}, std::integral_constant<bool, false>{});
                case 4:  return go(std::integral_constant<int, 4>{},  std::integral_constant<int, 512>{}, std::integral_constant<int, GR_INT8_SPLIT_K>{}, std::integral_constant<bool, false>{});
                case 8:  return go(std::integral_constant<int, 8>{},  std::integral_constant<int, 512>{}, std::integral_constant<int, GR_INT8_SPLIT_K>{}, std::integral_constant<bool, false>{});
                case 16: return go(std::integral_constant<int, 16>{}, std::integral_constant<int, 512>{}, std::integral_constant<int, GR_INT8_SPLIT_K>{}, std::integral_constant<bool, false>{});
                default: return cudaErrorInvalidValue;
            }
        }
    }
    if (update_streams && sh_t_cap == 512) {
        if (split_k == GR_INT8_SPLIT_K && r_tile == 1) {
            return go(std::integral_constant<int, 1>{}, std::integral_constant<int, 512>{},
                      std::integral_constant<int, GR_INT8_SPLIT_K>{}, std::integral_constant<bool, true>{});
        }
        if (split_k == 1) {
            switch (r_tile) {
                case 2:  return go(std::integral_constant<int, 2>{},  std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{}, std::integral_constant<bool, true>{});
                case 4:  return go(std::integral_constant<int, 4>{},  std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{}, std::integral_constant<bool, true>{});
                case 8:  return go(std::integral_constant<int, 8>{},  std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{}, std::integral_constant<bool, true>{});
                case 16: return go(std::integral_constant<int, 16>{}, std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{}, std::integral_constant<bool, true>{});
                default: return cudaErrorInvalidValue;
            }
        }
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_int4_cluster_and_up(
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const uint8_t* down_i4, const half* down_sc,
    const uint8_t* up_i4, const half* up_sc, const half* inject_f16,
    float rms_eps, float* post_out, float* dots_f32, half* mixed_f16,
    int32_t total_m, const GrStaticBufs& bufs, cudaStream_t cu_stream)
{
    constexpr int N_PER_CTA = 10;
    dim3 g1((unsigned)((total_m + N_PER_CTA - 1) / N_PER_CTA) * 4u, 1u, 1u);
    cudaError_t l1_err = launch_kernel_cluster_pdl(
        gr_norm_down_cluster_int4_kernel,
        g1, dim3(320), 4u, 0, cu_stream,
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
        down_i4, down_sc, inject_f16,
        rms_eps, total_m, bufs);
    if (l1_err != cudaSuccess) return l1_err;

    dim3 g2((unsigned)(2560 >> 4), 1u, 1u);
    return launch_kernel_pdl(
        gr_mix_up_int4_decode_v2_kernel,
        g2, dim3(160), 0, cu_stream,
        up_i4, up_sc, (const float*)bufs.down_partials,
        post_out, dots_f32, bufs.inject_f32,
        (const half*)bufs.norm_s_f16, mixed_f16,
        total_m, streams_f32, sublayer_out_f16, prev_post_f32);
}

}  // namespace gr_i8_dec_internal
