#include "gr_mix_int8_decode_common.cuh"

using namespace gr_i8_dec_internal;

namespace {

// SM90+ 4-CTA cluster DSMEM multi-row fused apply + RMSNorm + INT8 quant + Down + Inject GEMV.
// Cluster dim (4,1,1): cluster rank s (0..3) owns stream h = s; each CTA reads down_i8 once per
// R_TILE rows, reduces warp dot products into rank 0's SMEM via DSMEM, and rank 0 writes the
// single reduced FP32 partial per (r, j) for SPLIT_K=1 gr_mix_up_int8_decode_v2_kernel.
template <int BLOCK_THREADS, int R_TILE, bool EXACT_INJECT_F16 = false, int CTA_N = (R_TILE >= 4) ? 8 : (BLOCK_THREADS >> 5)>
__global__ __launch_bounds__(BLOCK_THREADS, (R_TILE == 2 || R_TILE == 4) ? 3 : 2) void gr_norm_down_cluster_int8_kernel(
    const float* __restrict__ streams_f32, const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32, const half* __restrict__ next_hc_norm_w,
    const int8_t* __restrict__ down_i8, const half* __restrict__ down_sc,
    const int8_t* __restrict__ inject_i8, const half* __restrict__ inject_sc,
    const half* __restrict__ inject_f16, float rms_eps, int32_t rows,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m, GrStaticBufs bufs)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    constexpr int NUM_HALF_WARPS = BLOCK_THREADS >> 4;
    constexpr int MAX_GROUPS_H = NUM_HALF_WARPS;
    constexpr int G_ITERS = (MAX_GROUPS_H + NUM_HALF_WARPS - 1) / NUM_HALF_WARPS;
    static_assert(CTA_N <= NUM_WARPS, "CTA_N must not exceed NUM_WARPS");
    constexpr bool USE_SH_F16 = EXACT_INJECT_F16 && (R_TILE < 4);
    constexpr bool USE_REG_INJ = EXACT_INJECT_F16 && (R_TILE >= 4);
    __shared__ alignas(16) int8_t sh_s_i8[R_TILE][MAX_GROUPS_H * 128];
    __shared__ float sh_s_sc[R_TILE][MAX_GROUPS_H];
    __shared__ float sh_warps[2][NUM_WARPS];
    __shared__ float sh_cta[3][CTA_N][R_TILE];
    __shared__ alignas(16) half sh_s_f16[USE_SH_F16 ? R_TILE : 1][USE_SH_F16 ? (MAX_GROUPS_H * 128) : 1];
    __shared__ float sh_inj[USE_REG_INJ ? 8 : 1][USE_REG_INJ ? R_TILE : 1];
    __shared__ float sh_inj_w[USE_REG_INJ ? NUM_WARPS : 1][USE_REG_INJ ? 8 : 1];

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int s = (int)cluster.block_rank();
    const int group = (int)blockIdx.x >> 2;
    const int n_groups = (int)gridDim.x >> 2;
    const int r_base = (int)blockIdx.y * R_TILE;
    int r_count = rows - r_base;
    if (r_count > R_TILE) r_count = R_TILE;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g_per_h = hidden_dim >> 7, j = group * CTA_N + warp;
    const bool valid_j = (warp < CTA_N) && (j < total_m), is_exact_inj = EXACT_INJECT_F16 && (j >= lowrank) && (inject_f16 != nullptr);
    const int k_dim = hc_mult * hidden_dim, num_groups = hc_mult * g_per_h;
    const int g_start = s * g_per_h, g_end = g_start + g_per_h;
    const int grp_in_warp = lane >> 3, glane = lane & 7, g0 = g_start + grp_in_warp;
    const int64_t h_off = (int64_t)s * hidden_dim;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + h_off) : nullptr;
    const bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));
    const int half_warp = tid >> 4, hlane = tid & 15, d8_idx = (half_warp << 4) + hlane;
    const bool valid_g = (half_warp < g_per_h);

    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    uint4 nw_u4[G_ITERS];
    #pragma unroll
    for (int gi = 0; gi < G_ITERS; ++gi) {
        const int g_loc = half_warp + gi * NUM_HALF_WARPS;
        const int d8_i = (g_loc << 4) + hlane;
        nw_u4[gi] = (g_loc < g_per_h && nw_ptr && vec8_nw)
            ? __ldg(reinterpret_cast<const uint4*>(nw_ptr) + d8_i) : make_uint4(0u, 0u, 0u, 0u);
    }
    const int8_t* w_row = nullptr;
    const half* w_sc_row = nullptr;
    bool vec16_ok = false, has_pre0 = false, has_pre1 = false;
    int4 pre_wv0 = make_int4(0, 0, 0, 0), pre_wv1 = make_int4(0, 0, 0, 0);
    if constexpr (R_TILE < 4) {
        if (valid_j && !is_exact_inj) {
            w_row = (j < lowrank) ? (down_i8 + (int64_t)j * k_dim) : (inject_i8 + (int64_t)(j - lowrank) * k_dim);
            w_sc_row = (j < lowrank) ? (down_sc + (int64_t)j * num_groups) : (inject_sc + (int64_t)(j - lowrank) * num_groups);
            vec16_ok = ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
            if (vec16_ok) {
                const int4* w16 = reinterpret_cast<const int4*>(w_row);
                if (g0 + 4 < g_end) {
                    if (glane == 0) {
                        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(w16 + (g0 << 3)));
                        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(w16 + ((g0 + 4) << 3)));
                    }
                    pre_wv0 = __ldcs(w16 + (g0 << 3) + glane);
                    pre_wv1 = __ldcs(w16 + ((g0 + 4) << 3) + glane);
                    has_pre1 = true;
                } else if (g0 < g_end) {
                    if (glane == 0) {
                        asm volatile("prefetch.global.L2 [%0];\n" :: "l"(w16 + (g0 << 3)));
                    }
                    pre_wv0 = __ldcs(w16 + (g0 << 3) + glane);
                    has_pre0 = true;
                }
            }
        }
    }

    gr_pdl_wait();

    const bool cta_has_exact_inj = EXACT_INJECT_F16 && (inject_f16 != nullptr) &&
        ((group * CTA_N + CTA_N) > lowrank);
    const float inv_hidden = 1.0f / (float)hidden_dim;
    #pragma unroll 1
    for (int rr = 0; rr < r_count; ++rr) {
        const int r = r_base + rr;
        const int64_t offset = (int64_t)r * k_dim + h_off;
        const float* s_ptr = streams_f32 + offset;
        const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;
        const bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
        const bool vec8_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 15) == 0);
        const float pw = prev_post_f32[(int64_t)r * hc_mult + s];
        float4 sv0[G_ITERS], sv1[G_ITERS];
        float sq = 0.0f;
        #pragma unroll
        for (int gi = 0; gi < G_ITERS; ++gi) {
            sv0[gi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sv1[gi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int g_loc = half_warp + gi * NUM_HALF_WARPS;
            const int d8_i = (g_loc << 4) + hlane;
            if (g_loc < g_per_h) {
                gr_load_apply8(s_ptr, sub_ptr, pw, d8_i, vec4_s, vec8_sub, sv0[gi], sv1[gi]);
                sq = fmaf(sv0[gi].x, sv0[gi].x, fmaf(sv0[gi].y, sv0[gi].y, fmaf(sv0[gi].z, sv0[gi].z, fmaf(sv0[gi].w, sv0[gi].w,
                     fmaf(sv1[gi].x, sv1[gi].x, fmaf(sv1[gi].y, sv1[gi].y, fmaf(sv1[gi].z, sv1[gi].z, fmaf(sv1[gi].w, sv1[gi].w, sq))))))));
            }
        }
        const float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps[rr & 1]);
        const float rmr = rsqrtf(fmaf(total_sq, inv_hidden, rms_eps));
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int gi = 0; gi < G_ITERS; ++gi) {
            const int g_loc = half_warp + gi * NUM_HALF_WARPS;
            const int d8_i = (g_loc << 4) + hlane;
            const bool vg = (g_loc < g_per_h);
            const bool write_norm_f16 = (g_loc == group || (group == 0 && g_loc >= n_groups));
            if (vg) {
                if (nw_ptr && vec8_nw) {
                    float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4[gi].x)), n1 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4[gi].y));
                    float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4[gi].z)), n3 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4[gi].w));
                    v[0] = sv0[gi].x * rmr * (1.0f + n0.x); v[1] = sv0[gi].y * rmr * (1.0f + n0.y);
                    v[2] = sv0[gi].z * rmr * (1.0f + n1.x); v[3] = sv0[gi].w * rmr * (1.0f + n1.y);
                    v[4] = sv1[gi].x * rmr * (1.0f + n2.x); v[5] = sv1[gi].y * rmr * (1.0f + n2.y);
                    v[6] = sv1[gi].z * rmr * (1.0f + n3.x); v[7] = sv1[gi].w * rmr * (1.0f + n3.y);
                } else {
                    gr_norm8_apply_weight(sv0[gi], sv1[gi], nw_ptr, d8_i, false, true, rmr, v);
                }
                if (write_norm_f16) gr_store_f16_8(bufs.norm_s_f16 + offset, d8_i, v);
                if constexpr (USE_SH_F16) {
                    if (cta_has_exact_inj) gr_store_f16_8(sh_s_f16[rr], d8_i, v);
                }
            }
            gr_quant128_halfwarp(v, vg, hlane, g_loc,
                reinterpret_cast<int4*>(sh_s_i8[rr]), nullptr, sh_s_sc[rr]);
        }
        if constexpr (USE_REG_INJ) {
            if (cta_has_exact_inj) {
                uint4 sv_f16 = make_uint4(0u, 0u, 0u, 0u);
                if (valid_g) {
                    half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]), h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
                    sv_f16 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1), *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                }
                for (int k = 0; k < 8; ++k) {
                    const int j_inj = group * 8 + k;
                    if (j_inj >= lowrank && j_inj < total_m) {
                        const half* inj_row = inject_f16 + (int64_t)(j_inj - lowrank) * k_dim + h_off;
                        float ia = 0.0f;
                        if (valid_g) {
                            if ((reinterpret_cast<uintptr_t>(inj_row) & 15) == 0) ia = gr_dot_f16x8(sv_f16, __ldg(reinterpret_cast<const uint4*>(inj_row) + d8_idx), 0.0f);
                            else {
                                const half* sp = reinterpret_cast<const half*>(&sv_f16);
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) ia = fmaf(__half2float(sp[e]), __half2float(__ldg(inj_row + (d8_idx << 3) + e)), ia);
                            }
                        }
                        ia = gr_warp_sum(ia);
                        if (lane == 0) sh_inj_w[warp][k] = ia;
                    }
                }
                __syncthreads();
                if (tid < 8 && group * 8 + tid >= lowrank && group * 8 + tid < total_m) {
                    float s_inj = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) s_inj += sh_inj_w[w][tid];
                    sh_inj[tid][rr] = s_inj;
                }
            }
        }
    }
    __syncthreads();

    if constexpr (R_TILE >= 4) {
        const int j_base = group * 8, gid = lane >> 2, tid4 = lane & 3, n0 = tid4 << 1;
        const bool has_r0 = (gid < R_TILE) && (gid < r_count);
        const bool has_r8 = (R_TILE > 8) && (gid + 8 < r_count);
        const int r0_idx = (R_TILE >= 8) ? gid : (gid & (R_TILE - 1));
        const int r8_idx = (R_TILE > 8) ? (gid + 8) : 0;
        const int j_b = j_base + gid;
        const bool j_b_i8 = (j_b < total_m) && (!EXACT_INJECT_F16 || j_b < lowrank || inject_f16 == nullptr);
        const int8_t* wb_row = j_b_i8 ? ((j_b < lowrank) ? (down_i8 + (int64_t)j_b * k_dim) : (inject_i8 + (int64_t)(j_b - lowrank) * k_dim)) : nullptr;
        const int j_n0 = j_base + n0, j_n1 = j_n0 + 1;
        const half* sc_n0 = (j_n0 < total_m && (!EXACT_INJECT_F16 || j_n0 < lowrank || !inject_f16)) ? ((j_n0 < lowrank) ? (down_sc + (int64_t)j_n0 * num_groups) : (inject_sc + (int64_t)(j_n0 - lowrank) * num_groups)) : nullptr;
        const half* sc_n1 = (j_n1 < total_m && (!EXACT_INJECT_F16 || j_n1 < lowrank || !inject_f16)) ? ((j_n1 < lowrank) ? (down_sc + (int64_t)j_n1 * num_groups) : (inject_sc + (int64_t)(j_n1 - lowrank) * num_groups)) : nullptr;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        for (int g = g_start + warp; g < g_end; g += NUM_WARPS) {
            const int gl = g - g_start;
            const uint32_t* a_row0 = has_r0 ? reinterpret_cast<const uint32_t*>(sh_s_i8[r0_idx] + (gl << 7)) : nullptr;
            const uint32_t* a_row8 = has_r8 ? reinterpret_cast<const uint32_t*>(sh_s_i8[r8_idx] + (gl << 7)) : nullptr;
            const uint32_t* b_ptr = wb_row ? reinterpret_cast<const uint32_t*>(wb_row + (g << 7)) : nullptr;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = (ks << 3) + tid4;
                uint32_t a0 = has_r0 ? a_row0[ko] : 0u;
                uint32_t a1 = has_r8 ? a_row8[ko] : 0u;
                uint32_t a2 = has_r0 ? a_row0[ko + 4] : 0u;
                uint32_t a3 = has_r8 ? a_row8[ko + 4] : 0u;
                uint32_t b0 = b_ptr ? __ldcs(b_ptr + ko) : 0u;
                uint32_t b1 = b_ptr ? __ldcs(b_ptr + ko + 4) : 0u;
                gr_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            float wsc0 = sc_n0 ? __half2float(gr_ldg_half(sc_n0 + g)) : 0.0f;
            float wsc1 = sc_n1 ? __half2float(gr_ldg_half(sc_n1 + g)) : 0.0f;
            if (has_r0) {
                float sa0 = sh_s_sc[r0_idx][gl];
                f0 = fmaf((float)c0, sa0 * wsc0, f0); f1 = fmaf((float)c1, sa0 * wsc1, f1);
            }
            if constexpr (R_TILE > 8) {
                if (has_r8) {
                    float sa8 = sh_s_sc[r8_idx][gl];
                    f2 = fmaf((float)c2, sa8 * wsc0, f2); f3 = fmaf((float)c3, sa8 * wsc1, f3);
                }
            }
        }
        __syncthreads();
        float* sh_red = reinterpret_cast<float*>(sh_s_i8);
        if (gid < R_TILE) {
            sh_red[(warp * R_TILE + r0_idx) * 8 + n0] = f0;
            sh_red[(warp * R_TILE + r0_idx) * 8 + n0 + 1] = f1;
        }
        if constexpr (R_TILE > 8) {
            sh_red[(warp * R_TILE + r8_idx) * 8 + n0] = f2;
            sh_red[(warp * R_TILE + r8_idx) * 8 + n0 + 1] = f3;
        }
        __syncthreads();
        float val = 0.0f;
        const int rr_o = tid >> 3, n_o = tid & 7, j_o = j_base + n_o;
        const bool valid_o = (tid < R_TILE * 8) && (rr_o < r_count) && (j_o < total_m);
        if (valid_o) {
            if (USE_REG_INJ && j_o >= lowrank && inject_f16 != nullptr) {
                val = sh_inj[n_o][rr_o];
            } else {
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) val += sh_red[(w * R_TILE + rr_o) * 8 + n_o];
            }
        }
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (s != 0 && valid_o) *cluster.map_shared_rank(&sh_cta[s - 1][n_o][rr_o], 0) = val;
        cluster.sync();
        if (s == 0 && valid_o) {
            bufs.down_partials[(int64_t)(r_base + rr_o) * total_m + j_o] =
                val + sh_cta[0][n_o][rr_o] + sh_cta[1][n_o][rr_o] + sh_cta[2][n_o][rr_o];
        }
        gr_pdl_trigger();
    } else {

    float f_acc[R_TILE];
    #pragma unroll
    for (int rr = 0; rr < R_TILE; ++rr) f_acc[rr] = 0.0f;

    if (valid_j) {
        if constexpr (EXACT_INJECT_F16) {
            if (is_exact_inj) {
                const half* inj_row = inject_f16 + (int64_t)(j - lowrank) * k_dim + h_off;
                if ((reinterpret_cast<uintptr_t>(inj_row) & 15) == 0) {
                    const uint4* w8 = reinterpret_cast<const uint4*>(inj_row);
                    const int d8_lim = hidden_dim >> 3;
                    for (int c = lane; c < d8_lim; c += 32) {
                        uint4 wv = __ldg(w8 + c);
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            f_acc[rr] = gr_dot_f16x8(reinterpret_cast<const uint4*>(sh_s_f16[rr])[c], wv, f_acc[rr]);
                        }
                    }
                } else {
                    for (int d = lane; d < hidden_dim; d += 32) {
                        float wv = __half2float(__ldg(inj_row + d));
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            f_acc[rr] = fmaf(__half2float(sh_s_f16[rr][d]), wv, f_acc[rr]);
                        }
                    }
                }
            }
        }
        if (!is_exact_inj) {
            if (vec16_ok) {
                const int4* w16 = reinterpret_cast<const int4*>(w_row);
                auto acc_g = [&](int g_idx, int4 wv) {
                    const int gl = g_idx - g_start;
                    const float wsc = __half2float(gr_ldg_half(w_sc_row + g_idx));
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr) {
                        int4 sv = reinterpret_cast<const int4*>(sh_s_i8[rr])[(gl << 3) + glane];
                        f_acc[rr] = fmaf((float)gr_dp4a_i4(sv, wv), sh_s_sc[rr][gl] * wsc, f_acc[rr]);
                    }
                };
                int g = g0;
                if (has_pre1) {
                    int4 wv0 = pre_wv0, wv1 = pre_wv1;
                    for (; g + 12 < g_end; g += 8) {
                        int4 nxt0 = __ldcs(w16 + ((g + 8) << 3) + glane);
                        int4 nxt1 = __ldcs(w16 + ((g + 12) << 3) + glane);
                        acc_g(g, wv0);
                        acc_g(g + 4, wv1);
                        wv0 = nxt0; wv1 = nxt1;
                    }
                    int4 tail_wv = (g + 8 < g_end) ? __ldcs(w16 + ((g + 8) << 3) + glane) : make_int4(0, 0, 0, 0);
                    acc_g(g, wv0);
                    acc_g(g + 4, wv1);
                    if (g + 8 < g_end) {
                        acc_g(g + 8, tail_wv);
                        g += 12;
                    } else {
                        g += 8;
                    }
                } else if (has_pre0) {
                    acc_g(g, pre_wv0);
                    g += 4;
                }
                for (; g < g_end; g += 4) acc_g(g, __ldcs(w16 + (g << 3) + glane));
            } else {
                for (int g = g_start; g < g_end; ++g) {
                    const int gl = g - g_start;
                    const int k_base = g * 128;
                    const float wsc = __half2float(w_sc_row[g]);
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr) {
                        if (rr < r_count) {
                            int id = 0;
                            for (int i = lane; i < 128; i += 32) id += (int)sh_s_i8[rr][gl * 128 + i] * (int)w_row[k_base + i];
                            f_acc[rr] = fmaf((float)id, sh_s_sc[rr][gl] * wsc, f_acc[rr]);
                        }
                    }
                }
            }
        }
    }

    if (valid_j) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) f_acc[rr] = gr_warp_sum(f_acc[rr]);
        }
    }
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (s != 0 && valid_j && lane == 0) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) *cluster.map_shared_rank(&sh_cta[s - 1][warp][rr], 0) = f_acc[rr];
        }
    }
    cluster.sync();
    if (s == 0 && valid_j && lane == 0) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) {
                float sum = f_acc[rr] + sh_cta[0][warp][rr] + sh_cta[1][warp][rr] + sh_cta[2][warp][rr];
                bufs.down_partials[(int64_t)(r_base + rr) * total_m + j] = sum;
            }
        }
    }
    gr_pdl_trigger();
    }
#else
    (void)streams_f32;
    (void)sublayer_out_f16;
    (void)prev_post_f32;
    (void)next_hc_norm_w;
    (void)down_i8;
    (void)down_sc;
    (void)inject_i8;
    (void)inject_sc;
    (void)inject_f16;
    (void)rms_eps;
    (void)rows;
    (void)hidden_dim;
    (void)hc_mult;
    (void)lowrank;
    (void)total_m;
    (void)bufs;
#endif
}

// Non-cluster single-row (rows == 1) fused apply + RMSNorm + INT8 quant + Down + Inject GEMV.
// Grid: (ceil(total_m / 4), hc_mult, 1), block = 128 (4 warps, CTA_N = 4).
// Writes L2-resident SPLIT_K=4 partials directly to bufs.down_partials[s * total_m + j]
// with no DSMEM or cluster barriers; consumed by SPLIT_K=4 gr_mix_up_int8_decode_v2_kernel.
template <bool EXACT_INJECT_F16 = false>
__global__ __launch_bounds__(128, 4) void gr_norm_down_splitk_r1_int8_kernel(
    const float* __restrict__ streams_f32, const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32, const half* __restrict__ next_hc_norm_w,
    const int8_t* __restrict__ down_i8, const half* __restrict__ down_sc,
    const int8_t* __restrict__ inject_i8, const half* __restrict__ inject_sc,
    const half* __restrict__ inject_f16, float rms_eps,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m, GrStaticBufs bufs)
{
    constexpr int NUM_WARPS = 4;
    constexpr int NUM_HALF_WARPS = 8;
    constexpr int CTA_N = 4;
    constexpr int MAX_GROUPS_H = 20;
    constexpr int G_ITERS = 3;
    __shared__ alignas(16) int8_t sh_s_i8[MAX_GROUPS_H * 128];
    __shared__ float sh_s_sc[MAX_GROUPS_H];
    __shared__ float sh_warps[NUM_WARPS];
    __shared__ alignas(16) half sh_s_f16[EXACT_INJECT_F16 ? (MAX_GROUPS_H * 128) : 1];

    const int group = (int)blockIdx.x;
    const int n_groups = (int)gridDim.x;
    const int s = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g_per_h = hidden_dim >> 7, j = group * CTA_N + warp;
    const bool valid_j = (j < total_m);
    const bool is_exact_inj = EXACT_INJECT_F16 && (j >= lowrank) && (inject_f16 != nullptr);
    const int k_dim = hc_mult * hidden_dim, num_groups = hc_mult * g_per_h;
    const int g_start = s * g_per_h, g_end = g_start + g_per_h;
    const int grp_in_warp = lane >> 3, glane = lane & 7, g0 = g_start + grp_in_warp;
    const int64_t h_off = (int64_t)s * hidden_dim;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + h_off) : nullptr;
    const bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));
    const int half_warp = tid >> 4, hlane = tid & 15;

    uint4 nw_u4[G_ITERS];
    #pragma unroll
    for (int gi = 0; gi < G_ITERS; ++gi) {
        const int g_loc = half_warp + gi * NUM_HALF_WARPS;
        const int d8_i = (g_loc << 4) + hlane;
        nw_u4[gi] = (g_loc < g_per_h && nw_ptr && vec8_nw)
            ? __ldg(reinterpret_cast<const uint4*>(nw_ptr) + d8_i) : make_uint4(0u, 0u, 0u, 0u);
    }

    const int8_t* w_row = nullptr;
    const half* w_sc_row = nullptr;
    bool vec16_ok = false, has_pre0 = false, has_pre1 = false;
    int4 pre_wv0 = make_int4(0, 0, 0, 0), pre_wv1 = make_int4(0, 0, 0, 0);
    if (valid_j && !is_exact_inj) {
        w_row = (j < lowrank) ? (down_i8 + (int64_t)j * k_dim) : (inject_i8 + (int64_t)(j - lowrank) * k_dim);
        w_sc_row = (j < lowrank) ? (down_sc + (int64_t)j * num_groups) : (inject_sc + (int64_t)(j - lowrank) * num_groups);
        vec16_ok = ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
        if (vec16_ok) {
            const int4* w16 = reinterpret_cast<const int4*>(w_row);
            if (g0 + 4 < g_end) {
                if (glane == 0) {
                    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(w16 + (g0 << 3)));
                    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(w16 + ((g0 + 4) << 3)));
                }
                pre_wv0 = __ldcs(w16 + (g0 << 3) + glane);
                pre_wv1 = __ldcs(w16 + ((g0 + 4) << 3) + glane);
                has_pre1 = true;
            } else if (g0 < g_end) {
                if (glane == 0) {
                    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(w16 + (g0 << 3)));
                }
                pre_wv0 = __ldcs(w16 + (g0 << 3) + glane);
                has_pre0 = true;
            }
        }
    }

    es_internal::es_pdl_wait();

    const bool cta_has_exact_inj = EXACT_INJECT_F16 && (inject_f16 != nullptr) &&
        ((group * CTA_N + CTA_N) > lowrank);
    const float inv_hidden = 1.0f / (float)hidden_dim;
    const float* s_ptr = streams_f32 + h_off;
    const half* sub_ptr = sublayer_out_f16;
    const bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    const bool vec8_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 15) == 0);
    const float pw = prev_post_f32[s];
    float4 sv0[G_ITERS], sv1[G_ITERS];
    float sq = 0.0f;
    #pragma unroll
    for (int gi = 0; gi < G_ITERS; ++gi) {
        sv0[gi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sv1[gi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int g_loc = half_warp + gi * NUM_HALF_WARPS;
        const int d8_i = (g_loc << 4) + hlane;
        if (g_loc < g_per_h) {
            gr_load_apply8(s_ptr, sub_ptr, pw, d8_i, vec4_s, vec8_sub, sv0[gi], sv1[gi]);
            sq = fmaf(sv0[gi].x, sv0[gi].x, fmaf(sv0[gi].y, sv0[gi].y, fmaf(sv0[gi].z, sv0[gi].z, fmaf(sv0[gi].w, sv0[gi].w,
                 fmaf(sv1[gi].x, sv1[gi].x, fmaf(sv1[gi].y, sv1[gi].y, fmaf(sv1[gi].z, sv1[gi].z, fmaf(sv1[gi].w, sv1[gi].w, sq))))))));
        }
    }
    const float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps);
    const float rmr = rsqrtf(fmaf(total_sq, inv_hidden, rms_eps));
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int gi = 0; gi < G_ITERS; ++gi) {
        const int g_loc = half_warp + gi * NUM_HALF_WARPS;
        const int d8_i = (g_loc << 4) + hlane;
        const bool vg = (g_loc < g_per_h);
        const bool write_norm_f16 = (g_loc == group || (group == 0 && g_loc >= n_groups));
        if (vg) {
            if (nw_ptr && vec8_nw) {
                float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4[gi].x)), n1 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4[gi].y));
                float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4[gi].z)), n3 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4[gi].w));
                v[0] = sv0[gi].x * rmr * (1.0f + n0.x); v[1] = sv0[gi].y * rmr * (1.0f + n0.y);
                v[2] = sv0[gi].z * rmr * (1.0f + n1.x); v[3] = sv0[gi].w * rmr * (1.0f + n1.y);
                v[4] = sv1[gi].x * rmr * (1.0f + n2.x); v[5] = sv1[gi].y * rmr * (1.0f + n2.y);
                v[6] = sv1[gi].z * rmr * (1.0f + n3.x); v[7] = sv1[gi].w * rmr * (1.0f + n3.y);
            } else {
                gr_norm8_apply_weight(sv0[gi], sv1[gi], nw_ptr, d8_i, false, true, rmr, v);
            }
            if (write_norm_f16) gr_store_f16_8(bufs.norm_s_f16 + h_off, d8_i, v);
            if constexpr (EXACT_INJECT_F16) {
                if (cta_has_exact_inj) gr_store_f16_8(sh_s_f16, d8_i, v);
            }
        }
        gr_quant128_halfwarp(v, vg, hlane, g_loc,
            reinterpret_cast<int4*>(sh_s_i8), nullptr, sh_s_sc);
    }
    __syncthreads();

    float f_acc = 0.0f;
    if (valid_j) {
        if constexpr (EXACT_INJECT_F16) {
            if (is_exact_inj) {
                const half* inj_row = inject_f16 + (int64_t)(j - lowrank) * k_dim + h_off;
                if ((reinterpret_cast<uintptr_t>(inj_row) & 15) == 0) {
                    const uint4* w8 = reinterpret_cast<const uint4*>(inj_row);
                    const int d8_lim = hidden_dim >> 3;
                    for (int c = lane; c < d8_lim; c += 32) {
                        uint4 wv = __ldg(w8 + c);
                        f_acc = gr_dot_f16x8(reinterpret_cast<const uint4*>(sh_s_f16)[c], wv, f_acc);
                    }
                } else {
                    for (int d = lane; d < hidden_dim; d += 32) {
                        f_acc = fmaf(__half2float(sh_s_f16[d]), __half2float(__ldg(inj_row + d)), f_acc);
                    }
                }
            }
        }
        if (!is_exact_inj) {
            if (vec16_ok) {
                const int4* w16 = reinterpret_cast<const int4*>(w_row);
                auto acc_g = [&](int g_idx, int4 wv) {
                    const int gl = g_idx - g_start;
                    const float wsc = __half2float(gr_ldg_half(w_sc_row + g_idx));
                    int4 sv = reinterpret_cast<const int4*>(sh_s_i8)[(gl << 3) + glane];
                    f_acc = fmaf((float)gr_dp4a_i4(sv, wv), sh_s_sc[gl] * wsc, f_acc);
                };
                int g = g0;
                if (has_pre1) {
                    int4 wv0 = pre_wv0, wv1 = pre_wv1;
                    for (; g + 12 < g_end; g += 8) {
                        int4 nxt0 = __ldcs(w16 + ((g + 8) << 3) + glane);
                        int4 nxt1 = __ldcs(w16 + ((g + 12) << 3) + glane);
                        acc_g(g, wv0);
                        acc_g(g + 4, wv1);
                        wv0 = nxt0; wv1 = nxt1;
                    }
                    int4 tail_wv = (g + 8 < g_end) ? __ldcs(w16 + ((g + 8) << 3) + glane) : make_int4(0, 0, 0, 0);
                    acc_g(g, wv0);
                    acc_g(g + 4, wv1);
                    if (g + 8 < g_end) {
                        acc_g(g + 8, tail_wv);
                        g += 12;
                    } else {
                        g += 8;
                    }
                } else if (has_pre0) {
                    acc_g(g, pre_wv0);
                    g += 4;
                }
                for (; g < g_end; g += 4) acc_g(g, __ldcs(w16 + (g << 3) + glane));
            } else {
                for (int g = g_start; g < g_end; ++g) {
                    const int gl = g - g_start;
                    const int k_base = g * 128;
                    const float wsc = __half2float(w_sc_row[g]);
                    int id = 0;
                    for (int i = lane; i < 128; i += 32) id += (int)sh_s_i8[gl * 128 + i] * (int)w_row[k_base + i];
                    f_acc = fmaf((float)id, sh_s_sc[gl] * wsc, f_acc);
                }
            }
        }
        f_acc = gr_warp_sum(f_acc);
        if (lane == 0) bufs.down_partials[(int64_t)s * total_m + j] = f_acc;
    }
    es_internal::es_pdl_trigger();
}

}  // namespace

namespace gr_i8_dec_internal {

cudaError_t launch_norm_down_cluster_int8(
    int block_threads, int r_tile, bool exact_inject_f16,
    const float* streams_f32, const half* sublayer_out_f16,
    const float* prev_post_f32, const half* next_hc_norm_w,
    const int8_t* down_i8, const half* down_sc,
    const int8_t* inject_i8, const half* inject_sc,
    const half* inject_f16, float rms_eps, int32_t rows,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m,
    const GrStaticBufs& bufs, cudaStream_t cu_stream)
{
    auto go = [&](auto bt_tag, auto rt_tag, auto ex_tag) -> cudaError_t {
        constexpr int BT = decltype(bt_tag)::value;
        constexpr int RT = decltype(rt_tag)::value;
        constexpr bool EX = decltype(ex_tag)::value;
        unsigned ry = (unsigned)((rows + RT - 1) / RT);
        constexpr int N_PER_CTA = (BT == 256) ? 8 : ((RT >= 4) ? 8 : 10);
        dim3 g((unsigned)((total_m + N_PER_CTA - 1) / N_PER_CTA) * 4u, ry, 1u);
        return launch_kernel_cluster_pdl(
            gr_norm_down_cluster_int8_kernel<BT, RT, EX>,
            g, dim3(BT), 4u, 0, cu_stream,
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i8, down_sc, inject_i8, inject_sc, inject_f16,
            rms_eps, rows, hidden_dim, hc_mult, lowrank, total_m, bufs);
    };
    auto disp_rt = [&](auto bt_tag, auto ex_tag) -> cudaError_t {
        switch (r_tile) {
            case 2:  return go(bt_tag, std::integral_constant<int, 2>{},  ex_tag);
            case 4:  return go(bt_tag, std::integral_constant<int, 4>{},  ex_tag);
            case 8:  return go(bt_tag, std::integral_constant<int, 8>{},  ex_tag);
            case 16: return go(bt_tag, std::integral_constant<int, 16>{}, ex_tag);
            default: return cudaErrorInvalidValue;
        }
    };
    if (block_threads == 256) {
        return exact_inject_f16
            ? disp_rt(std::integral_constant<int, 256>{}, std::integral_constant<bool, true>{})
            : disp_rt(std::integral_constant<int, 256>{}, std::integral_constant<bool, false>{});
    }
    if (block_threads == 320) {
        return exact_inject_f16
            ? disp_rt(std::integral_constant<int, 320>{}, std::integral_constant<bool, true>{})
            : disp_rt(std::integral_constant<int, 320>{}, std::integral_constant<bool, false>{});
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_norm_down_splitk_r1_int8(
    bool exact_inject_f16,
    const float* streams_f32, const half* sublayer_out_f16,
    const float* prev_post_f32, const half* next_hc_norm_w,
    const int8_t* down_i8, const half* down_sc,
    const int8_t* inject_i8, const half* inject_sc,
    const half* inject_f16, float rms_eps,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m,
    const GrStaticBufs& bufs, cudaStream_t cu_stream)
{
    dim3 g((unsigned)((total_m + 3) / 4), (unsigned)GR_INT8_SPLIT_K, 1u);
    if (exact_inject_f16) {
        return launch_kernel_pdl(
            gr_norm_down_splitk_r1_int8_kernel<true>,
            g, dim3(128), 0, cu_stream,
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i8, down_sc, inject_i8, inject_sc, inject_f16,
            rms_eps, hidden_dim, hc_mult, lowrank, total_m, bufs);
    }
    return launch_kernel_pdl(
        gr_norm_down_splitk_r1_int8_kernel<false>,
        g, dim3(128), 0, cu_stream,
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
        down_i8, down_sc, inject_i8, inject_sc, inject_f16,
        rms_eps, hidden_dim, hc_mult, lowrank, total_m, bufs);
}

}  // namespace gr_i8_dec_internal
