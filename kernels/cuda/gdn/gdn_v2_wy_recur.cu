#include "gdn_v2_wy_recur_common.cuh"

using namespace gdn_wy_recur_internal;

namespace {

// ---------------------------------------------------------------------------
// WY Stage 3 (general V-head per CTA) with per-K-slice power-of-two FP32
// dynamic scaling on sh_S (eliminating plain FP16 state overflow/underflow).
// ---------------------------------------------------------------------------
template <bool F16_STATE>
__global__ __launch_bounds__(256, 2)
void gdn_v2_wy_stage3_recur_v3_kernel(
    const half* __restrict__ q_norm,      // [bsz, k_heads, seg_len, k_dim] FP16
    const half* __restrict__ k_norm,      // [bsz, k_heads, seg_len, k_dim] FP16
    const half* __restrict__ u_wy,        // [bsz, v_heads, seg_len, v_dim] FP16
    const half* __restrict__ w_wy,        // [bsz, v_heads, seg_len, k_dim] FP16
    const half* __restrict__ m_qk,        // [bsz, v_heads, num_chunks, 64, 64] FP16
    const float* __restrict__ g_cumsum,   // [bsz, v_heads, seg_len] FP32
    const void* src_ssm_raw,
    void* dst_ssm_raw,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,               // [bsz * total_seqlen, v_heads * v_dim]
    int32_t tok_offset,
    int32_t seg_len,
    int32_t total_seqlen,
    int32_t num_chunks,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int32_t group_factor,
    int64_t ssm_per_ls,
    int32_t slots, int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    extern __shared__ char smem_raw[];
    GdnWyStage3Smem& sm = *reinterpret_cast<GdnWyStage3Smem*>(smem_raw);
    auto& sh_S_lo = *reinterpret_cast<half (*)[GDN_MAX_D][GDN_SH_V64_STRIDE]>(
        smem_raw + sizeof(GdnWyStage3Smem));
    __shared__ float sh_s_scale[8];

    int b = blockIdx.x;
    int h = blockIdx.y;
    int vt = blockIdx.z;
    int tx = threadIdx.x;                 // lane 0..31
    int ty = threadIdx.y;                 // warp_id 0..7
    int tid = ty * 32 + tx;
    int group_id = tx >> 2;               // 0..7
    int t_in_grp = tx & 3;                // 0..3
    int j_tile_base = vt * GDN_WY_V_TILE;

    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    int kg = h / group_factor;
    int64_t ls = (int64_t)layer_idx * slots + slot;
    int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;

    constexpr int S_NT = GDN_WY_V_TILE / 8;     // 4 m16n8 tiles for v_tile = 32
    constexpr int S_NB = GDN_WY_V_TILE / 16;    // 2 m16n16 ldmatrix_x4_trans blocks
    constexpr int W_V_COLS = GDN_WY_V_TILE / 2; // 16 cols per warp_n (4x2 warp grid)
    constexpr int W_NT = W_V_COLS / 8;          // 2 m16n8 tiles per warp
    constexpr int W_NB = W_V_COLS / 16;         // 1 m16n16 ldmatrix_x4_trans block per warp

    const int s_r0 = ty * 16 + group_id;
    const int s_r1 = s_r0 + 8;
    float s_acc[S_NT][4];
    if constexpr (F16_STATE) {
        const half* ss_head = static_cast<const half*>(src_ssm_raw) + ssm_head_off;
        const bool src_vec2_ok = ((v_dim & 1) == 0) && (((uintptr_t)ss_head & 3u) == 0u);
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            int c0 = nt * 8 + (t_in_grp << 1);
            int j0 = j_tile_base + c0;
            int j1 = j0 + 1;
            if (src_vec2_ok && j1 < v_dim) {
                if (s_r0 < k_dim) {
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(ss_head + (int64_t)s_r0 * v_dim + j0));
                    s_acc[nt][0] = f2.x; s_acc[nt][1] = f2.y;
                } else {
                    s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
                }
                if (s_r1 < k_dim) {
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(ss_head + (int64_t)s_r1 * v_dim + j0));
                    s_acc[nt][2] = f2.x; s_acc[nt][3] = f2.y;
                } else {
                    s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
                }
            } else {
                s_acc[nt][0] = (s_r0 < k_dim && j0 < v_dim) ? __half2float(ss_head[(int64_t)s_r0 * v_dim + j0]) : 0.0f;
                s_acc[nt][1] = (s_r0 < k_dim && j1 < v_dim) ? __half2float(ss_head[(int64_t)s_r0 * v_dim + j1]) : 0.0f;
                s_acc[nt][2] = (s_r1 < k_dim && j0 < v_dim) ? __half2float(ss_head[(int64_t)s_r1 * v_dim + j0]) : 0.0f;
                s_acc[nt][3] = (s_r1 < k_dim && j1 < v_dim) ? __half2float(ss_head[(int64_t)s_r1 * v_dim + j1]) : 0.0f;
            }
        }
    } else {
        const float* ss_head = static_cast<const float*>(src_ssm_raw) + ssm_head_off;
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            int c0 = nt * 8 + (t_in_grp << 1);
            int j0 = j_tile_base + c0;
            int j1 = j0 + 1;
            s_acc[nt][0] = (s_r0 < k_dim && j0 < v_dim) ? ss_head[(int64_t)s_r0 * v_dim + j0] : 0.0f;
            s_acc[nt][1] = (s_r0 < k_dim && j1 < v_dim) ? ss_head[(int64_t)s_r0 * v_dim + j1] : 0.0f;
            s_acc[nt][2] = (s_r1 < k_dim && j0 < v_dim) ? ss_head[(int64_t)s_r1 * v_dim + j0] : 0.0f;
            s_acc[nt][3] = (s_r1 < k_dim && j1 < v_dim) ? ss_head[(int64_t)s_r1 * v_dim + j1] : 0.0f;
        }
    }

    const int warp_m = ty >> 1;
    const int warp_n = ty & 1;
    const int m_tile = warp_m * 16;
    const int n_tile_base = warp_n * W_V_COLS;
    const int a_ld_row = m_tile + (tx & 15);
    const int a_ld_col_off = (tx >> 4) * 8;
    const int b_ld_row_off = tx & 15;
    const int out_r0 = m_tile + group_id;
    const int out_r1 = out_r0 + 8;

    const int ks_ld_row_off = ((tx >> 4) * 8) + (tx & 7);
    const int ks_ld_col = ty * 16 + (((tx >> 3) & 1) * 8);
    const int u_ld_col_off = (tx >> 4) * 8;

    int64_t out_row_dim = (int64_t)v_heads * v_dim;
    int64_t qk_head_base = ((int64_t)b * k_heads + kg) * seg_len * k_dim;
    int64_t vh_head_base = ((int64_t)b * v_heads + h) * seg_len;
    int64_t m_head_base  = ((int64_t)b * v_heads + h) * num_chunks * (GDN_WY_CHUNK * GDN_WY_CHUNK);

    const bool wq_vec8_ok = (k_dim == GDN_MAX_D) && (((uintptr_t)w_wy & 15u) == 0u) && (((uintptr_t)q_norm & 15u) == 0u);
    const bool k_vec8_ok  = (k_dim == GDN_MAX_D) && (((uintptr_t)k_norm & 15u) == 0u);
    const bool u_vec8_ok  = ((v_dim & 7) == 0) && (j_tile_base + GDN_WY_V_TILE <= v_dim) && (((uintptr_t)u_wy & 15u) == 0u);
    const bool u_vec2_ok  = ((v_dim & 1) == 0) && (((uintptr_t)u_wy & 3u) == 0u);
    const bool o_vec8_ok  = ((v_dim & 7) == 0) && (j_tile_base + GDN_WY_V_TILE <= v_dim) && (((uintptr_t)out & 15u) == 0u) && ((out_row_dim & 7) == 0);
    const bool o_vec2_ok  = ((v_dim & 1) == 0) && (((uintptr_t)out & 3u) == 0u);

    const int ld_r_base = tid >> 4;
    const int ld_c_off  = (tid & 15) << 3;
    const int u_r = tid >> 2;
    const int u_c = (tid & 3) << 3;

    for (int c = 0; c < num_chunks; ++c) {
        int t0 = c * GDN_WY_CHUNK;
        int clen = seg_len - t0;
        if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

        // 1. Async-load W_c, Q_c, U_c while dynamically scaling FP32 S -> sm.sh_S.S.
        const bool use_cp_wq = wq_vec8_ok;
        #pragma unroll
        for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
            int sw_c = gdn_swiz128_col(t, ld_c_off);
            if (t < clen) {
                const half* w_row = w_wy + (vh_head_base + (t0 + t)) * k_dim;
                const half* q_row = q_norm + qk_head_base + (int64_t)(t0 + t) * k_dim;
                if (use_cp_wq) {
                    gdn_cp_async_cg_16(&sm.sh_mat0[t][sw_c], w_row + ld_c_off);
                    gdn_cp_async_cg_16(&sm.sh_mat1[t][sw_c], q_row + ld_c_off);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int d = ld_c_off + e;
                        sm.sh_mat0[t][sw_c + e] = (d < k_dim) ? w_row[d] : __float2half_rn(0.0f);
                        sm.sh_mat1[t][sw_c + e] = (d < k_dim) ? q_row[d] : __float2half_rn(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sh_mat0[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm.sh_mat1[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (u_vec8_ok) {
            if (u_r < clen) {
                const half* u_row = u_wy + (vh_head_base + (t0 + u_r)) * v_dim + j_tile_base + u_c;
                gdn_cp_async_cg_16(&sm.sh_Uh[u_r][u_c], u_row);
            } else {
                *reinterpret_cast<uint4*>(&sm.sh_Uh[u_r][u_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < GDN_WY_CHUNK) {
            sm.sh_g[tid] = (tid < clen) ? (g_cumsum[vh_head_base + (t0 + tid)] * GDN_LOG2E) : 0.0f;
        }

        // Per-16-K-row power-of-two dynamic scaling prevents FP16 overflow/underflow
        // while keeping s_acc exact FP32 in registers.
        float slice_amax = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            float m0 = fmaxf(fabsf(s_acc[nt][0]), fabsf(s_acc[nt][1]));
            float m1 = fmaxf(fabsf(s_acc[nt][2]), fabsf(s_acc[nt][3]));
            slice_amax = fmaxf(slice_amax, fmaxf(m0, m1));
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            slice_amax = fmaxf(slice_amax, __shfl_xor_sync(0xFFFFFFFFu, slice_amax, mask));
        }
        float s_sc = 1.0f, s_inv = 0.0f;
        gdn_pow2_scale_from_amax(slice_amax, s_sc, s_inv);
        if (tx == 0) sh_s_scale[ty] = s_sc;
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            int c0 = nt * 8 + (t_in_grp << 1);
            half2 hi0, lo0, hi1, lo1;
            gdn_ozaki_split_f16x2(s_acc[nt][0] * s_inv, s_acc[nt][1] * s_inv, hi0, lo0);
            gdn_ozaki_split_f16x2(s_acc[nt][2] * s_inv, s_acc[nt][3] * s_inv, hi1, lo1);
            *reinterpret_cast<half2*>(&sm.sh_S.S[s_r0][c0]) = hi0;
            *reinterpret_cast<half2*>(&sh_S_lo[s_r0][c0])   = lo0;
            *reinterpret_cast<half2*>(&sm.sh_S.S[s_r1][c0]) = hi1;
            *reinterpret_cast<half2*>(&sh_S_lo[s_r1][c0])   = lo1;
        }
        if (use_cp_wq || u_vec8_ok) gdn_cp_async_wait_all();
        __syncthreads();

        // 2a. U_new = U - W @ S_{c-1} (3-pass Ozaki split-product MMA with per-K-slice rescaling).
        {
            float ws[W_NT][4] = {{0}};
            #pragma unroll
            for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                if (ks >= k_dim) break;
                const float k_sc = sh_s_scale[ks >> 4];
                uint32_t wa0, wa1, wa2, wa3;
                gdn_ldmatrix_x4(wa0, wa1, wa2, wa3,
                                gdn_smem_u32addr(&sm.sh_mat0[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                #pragma unroll
                for (int nb = 0; nb < W_NB; ++nb) {
                    uint32_t bh0, bh1, bh2, bh3;
                    uint32_t bl0, bl1, bl2, bl3;
                    gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3,
                                          gdn_smem_u32addr(&sm.sh_S.S[ks + b_ld_row_off][n_tile_base + nb * 16 + u_ld_col_off]));
                    gdn_ldmatrix_x4_trans(bl0, bl1, bl2, bl3,
                                          gdn_smem_u32addr(&sh_S_lo[ks + b_ld_row_off][n_tile_base + nb * 16 + u_ld_col_off]));
                    float t0a = 0.0f, t1a = 0.0f, t2a = 0.0f, t3a = 0.0f;
                    gdn_mma2_m16n8k16_f32_f16(t0a, t1a, t2a, t3a,
                                              wa0, wa1, wa2, wa3,
                                              bh0, bh1, bl0, bl1);
                    ws[nb*2+0][0] = fmaf(t0a, k_sc, ws[nb*2+0][0]);
                    ws[nb*2+0][1] = fmaf(t1a, k_sc, ws[nb*2+0][1]);
                    ws[nb*2+0][2] = fmaf(t2a, k_sc, ws[nb*2+0][2]);
                    ws[nb*2+0][3] = fmaf(t3a, k_sc, ws[nb*2+0][3]);

                    float t0b = 0.0f, t1b = 0.0f, t2b = 0.0f, t3b = 0.0f;
                    gdn_mma2_m16n8k16_f32_f16(t0b, t1b, t2b, t3b,
                                              wa0, wa1, wa2, wa3,
                                              bh2, bh3, bl2, bl3);
                    ws[nb*2+1][0] = fmaf(t0b, k_sc, ws[nb*2+1][0]);
                    ws[nb*2+1][1] = fmaf(t1b, k_sc, ws[nb*2+1][1]);
                    ws[nb*2+1][2] = fmaf(t2b, k_sc, ws[nb*2+1][2]);
                    ws[nb*2+1][3] = fmaf(t3b, k_sc, ws[nb*2+1][3]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < W_NT; ++nt) {
                int out_c0 = n_tile_base + nt * 8 + (t_in_grp << 1);
                int out_j0 = j_tile_base + out_c0;
                int out_j1 = out_j0 + 1;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (u_vec8_ok) {
                    if (out_r0 < clen) {
                        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sm.sh_Uh[out_r0][out_c0]));
                        u0 = f2.x - ws[nt][0]; u1 = f2.y - ws[nt][1];
                    }
                    if (out_r1 < clen) {
                        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sm.sh_Uh[out_r1][out_c0]));
                        u2 = f2.x - ws[nt][2]; u3 = f2.y - ws[nt][3];
                    }
                } else {
                    if (out_r0 < clen) {
                        const half* ur0 = u_wy + (vh_head_base + (t0 + out_r0)) * v_dim;
                        if (u_vec2_ok && out_j1 < v_dim) {
                            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(ur0 + out_j0));
                            u0 = f2.x - ws[nt][0]; u1 = f2.y - ws[nt][1];
                        } else {
                            if (out_j0 < v_dim) u0 = __half2float(ur0[out_j0]) - ws[nt][0];
                            if (out_j1 < v_dim) u1 = __half2float(ur0[out_j1]) - ws[nt][1];
                        }
                    }
                    if (out_r1 < clen) {
                        const half* ur1 = u_wy + (vh_head_base + (t0 + out_r1)) * v_dim;
                        if (u_vec2_ok && out_j1 < v_dim) {
                            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(ur1 + out_j0));
                            u2 = f2.x - ws[nt][2]; u3 = f2.y - ws[nt][3];
                        } else {
                            if (out_j0 < v_dim) u2 = __half2float(ur1[out_j0]) - ws[nt][2];
                            if (out_j1 < v_dim) u3 = __half2float(ur1[out_j1]) - ws[nt][3];
                        }
                    }
                }
                *reinterpret_cast<half2*>(&sm.sh_Uh[out_r0][out_c0]) = __floats2half2_rn(u0, u1);
                *reinterpret_cast<half2*>(&sm.sh_Uh[out_r1][out_c0]) = __floats2half2_rn(u2, u3);
            }
        }

        // 2b. O_inter = exp(g_c) * (Q @ S_{c-1}) in FP32 registers o_acc[W_NT][4] (3-pass Ozaki).
        float o_acc[W_NT][4] = {{0}};
        #pragma unroll
        for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
            if (ks >= k_dim) break;
            const float k_sc = sh_s_scale[ks >> 4];
            uint32_t qa0, qa1, qa2, qa3;
            gdn_ldmatrix_x4(qa0, qa1, qa2, qa3,
                            gdn_smem_u32addr(&sm.sh_mat1[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
            #pragma unroll
            for (int nb = 0; nb < W_NB; ++nb) {
                uint32_t bh0, bh1, bh2, bh3;
                uint32_t bl0, bl1, bl2, bl3;
                gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3,
                                      gdn_smem_u32addr(&sm.sh_S.S[ks + b_ld_row_off][n_tile_base + nb * 16 + u_ld_col_off]));
                gdn_ldmatrix_x4_trans(bl0, bl1, bl2, bl3,
                                      gdn_smem_u32addr(&sh_S_lo[ks + b_ld_row_off][n_tile_base + nb * 16 + u_ld_col_off]));
                float t0a = 0.0f, t1a = 0.0f, t2a = 0.0f, t3a = 0.0f;
                gdn_mma2_m16n8k16_f32_f16(t0a, t1a, t2a, t3a,
                                          qa0, qa1, qa2, qa3,
                                          bh0, bh1, bl0, bl1);
                o_acc[nb*2+0][0] = fmaf(t0a, k_sc, o_acc[nb*2+0][0]);
                o_acc[nb*2+0][1] = fmaf(t1a, k_sc, o_acc[nb*2+0][1]);
                o_acc[nb*2+0][2] = fmaf(t2a, k_sc, o_acc[nb*2+0][2]);
                o_acc[nb*2+0][3] = fmaf(t3a, k_sc, o_acc[nb*2+0][3]);

                float t0b = 0.0f, t1b = 0.0f, t2b = 0.0f, t3b = 0.0f;
                gdn_mma2_m16n8k16_f32_f16(t0b, t1b, t2b, t3b,
                                          qa0, qa1, qa2, qa3,
                                          bh2, bh3, bl2, bl3);
                o_acc[nb*2+1][0] = fmaf(t0b, k_sc, o_acc[nb*2+1][0]);
                o_acc[nb*2+1][1] = fmaf(t1b, k_sc, o_acc[nb*2+1][1]);
                o_acc[nb*2+1][2] = fmaf(t2b, k_sc, o_acc[nb*2+1][2]);
                o_acc[nb*2+1][3] = fmaf(t3b, k_sc, o_acc[nb*2+1][3]);
            }
        }
        float q_dec0 = gdn_ex2_approx(fminf(sm.sh_g[out_r0], 0.0f));
        float q_dec1 = gdn_ex2_approx(fminf(sm.sh_g[out_r1], 0.0f));
        #pragma unroll
        for (int nt = 0; nt < W_NT; ++nt) {
            o_acc[nt][0] *= q_dec0; o_acc[nt][1] *= q_dec0;
            o_acc[nt][2] *= q_dec1; o_acc[nt][3] *= q_dec1;
        }
        __syncthreads();

        // 3. Load K_c -> sh_mat0 and compute M_qk on-the-fly (or load precomputed M_qk).
        float g_last = sm.sh_g[clen - 1];
        if (m_qk == nullptr) {
            #pragma unroll
            for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
                int sw_c = gdn_swiz128_col(t, ld_c_off);
                if (t < clen) {
                    const half* k_row = k_norm + qk_head_base + (int64_t)(t0 + t) * k_dim;
                    if (k_vec8_ok) {
                        gdn_cp_async_cg_16(&sm.sh_mat0[t][sw_c], k_row + ld_c_off);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            int d = ld_c_off + e;
                            sm.sh_mat0[t][sw_c + e] = (d < k_dim) ? k_row[d] : __float2half_rn(0.0f);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.sh_mat0[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (k_vec8_ok) gdn_cp_async_wait_all();
            __syncthreads();

            const int n_warp_c = warp_n * 32;
            const int b_ld_col_off = ((tx >> 3) & 1) * 8;
            const float g_r0 = sm.sh_g[out_r0];
            const float g_r1 = sm.sh_g[out_r1];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int n_tile = n_warp_c + nt * 8;
                float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                if (n_tile < m_tile + 16) {
                    int b_ld_row = n_tile + (tx & 7);
                    #pragma unroll
                    for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                        if (ks >= k_dim) break;
                        uint32_t a0, a1, a2, a3, b0, b1;
                        gdn_ldmatrix_x4(a0, a1, a2, a3,
                                        gdn_smem_u32addr(&sm.sh_mat1[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                        gdn_ldmatrix_x2(b0, b1,
                                        gdn_smem_u32addr(&sm.sh_mat0[b_ld_row][gdn_swiz128_col(b_ld_row, ks + b_ld_col_off)]));
                        gdn_mma_m16n8k16_f32_f16(m0, m1, m2, m3, a0, a1, a2, a3, b0, b1, m0, m1, m2, m3);
                    }
                }
                int j0 = n_tile + (t_in_grp << 1);
                int j1 = j0 + 1;
                float g_j0 = sm.sh_g[j0];
                float g_j1 = sm.sh_g[j1];
                float v00 = (out_r0 < clen && j0 <= out_r0) ? (gdn_ex2_approx(fminf(g_r0 - g_j0, 0.0f)) * m0) : 0.0f;
                float v01 = (out_r0 < clen && j1 <= out_r0) ? (gdn_ex2_approx(fminf(g_r0 - g_j1, 0.0f)) * m1) : 0.0f;
                float v10 = (out_r1 < clen && j0 <= out_r1) ? (gdn_ex2_approx(fminf(g_r1 - g_j0, 0.0f)) * m2) : 0.0f;
                float v11 = (out_r1 < clen && j1 <= out_r1) ? (gdn_ex2_approx(fminf(g_r1 - g_j1, 0.0f)) * m3) : 0.0f;
                *reinterpret_cast<half2*>(&sm.sh_S.Mh[out_r0][j0]) = __floats2half2_rn(v00, v01);
                *reinterpret_cast<half2*>(&sm.sh_S.Mh[out_r1][j0]) = __floats2half2_rn(v10, v11);
            }
            __syncthreads();

            #pragma unroll
            for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
                if (t < clen) {
                    int sw_c = gdn_swiz128_col(t, ld_c_off);
                    float k_decay = gdn_ex2_approx(fminf(g_last - sm.sh_g[t], 0.0f));
                    uint4 pkt = *reinterpret_cast<const uint4*>(&sm.sh_mat0[t][sw_c]);
                    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&pkt.z));
                    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&pkt.w));
                    half2 h0 = __floats2half2_rn(f0.x * k_decay, f0.y * k_decay);
                    half2 h1 = __floats2half2_rn(f1.x * k_decay, f1.y * k_decay);
                    half2 h2 = __floats2half2_rn(f2.x * k_decay, f2.y * k_decay);
                    half2 h3 = __floats2half2_rn(f3.x * k_decay, f3.y * k_decay);
                    pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
                    pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
                    pkt.z = *reinterpret_cast<const uint32_t*>(&h2);
                    pkt.w = *reinterpret_cast<const uint32_t*>(&h3);
                    *reinterpret_cast<uint4*>(&sm.sh_mat0[t][sw_c]) = pkt;
                }
            }
            __syncthreads();
        } else {
            int64_t m_chunk_base = m_head_base + (int64_t)c * (GDN_WY_CHUNK * GDN_WY_CHUNK);
            const half* m_src = m_qk + m_chunk_base;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int vec_idx = tid + p * 256;
                int mr = vec_idx >> 3;
                int mc = (vec_idx & 7) << 3;
                gdn_cp_async_cg_16(&sm.sh_S.Mh[mr][mc], m_src + mr * GDN_WY_CHUNK + mc);
            }
            #pragma unroll
            for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
                int sw_c = gdn_swiz128_col(t, ld_c_off);
                if (t < clen) {
                    float k_decay = gdn_ex2_approx(fminf(g_last - sm.sh_g[t], 0.0f));
                    const half* k_row = k_norm + qk_head_base + (int64_t)(t0 + t) * k_dim;
                    if (k_vec8_ok) {
                        uint4 pkt = *reinterpret_cast<const uint4*>(k_row + ld_c_off);
                        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
                        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
                        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&pkt.z));
                        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&pkt.w));
                        half2 h0 = __floats2half2_rn(f0.x * k_decay, f0.y * k_decay);
                        half2 h1 = __floats2half2_rn(f1.x * k_decay, f1.y * k_decay);
                        half2 h2 = __floats2half2_rn(f2.x * k_decay, f2.y * k_decay);
                        half2 h3 = __floats2half2_rn(f3.x * k_decay, f3.y * k_decay);
                        uint4 out_pkt;
                        out_pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
                        out_pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
                        out_pkt.z = *reinterpret_cast<const uint32_t*>(&h2);
                        out_pkt.w = *reinterpret_cast<const uint32_t*>(&h3);
                        *reinterpret_cast<uint4*>(&sm.sh_mat0[t][sw_c]) = out_pkt;
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            int d = ld_c_off + e;
                            sm.sh_mat0[t][sw_c + e] = (d < k_dim)
                                ? __float2half_rn(__half2float(k_row[d]) * k_decay)
                                : __float2half_rn(0.0f);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.sh_mat0[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            gdn_cp_async_wait_all();
            __syncthreads();
        }

        // 4. Exact FP32 state update in registers: S_c = exp(g_last) * S_{c-1} + K_scaled^T @ U_new.
        float chunk_decay = gdn_ex2_approx(fminf(g_last, 0.0f));
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            s_acc[nt][0] *= chunk_decay; s_acc[nt][1] *= chunk_decay;
            s_acc[nt][2] *= chunk_decay; s_acc[nt][3] *= chunk_decay;
        }
        #pragma unroll
        for (int ks = 0; ks < GDN_WY_CHUNK; ks += 16) {
            if (ks >= clen) break;
            uint32_t ka0, ka1, ka2, ka3;
            int kr = ks + ks_ld_row_off;
            gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3,
                                  gdn_smem_u32addr(&sm.sh_mat0[kr][gdn_swiz128_col(kr, ks_ld_col)]));
            #pragma unroll
            for (int nb = 0; nb < S_NB; ++nb) {
                uint32_t ub0, ub1, ub2, ub3;
                gdn_ldmatrix_x4_trans(ub0, ub1, ub2, ub3,
                                      gdn_smem_u32addr(&sm.sh_Uh[ks + b_ld_row_off][nb * 16 + u_ld_col_off]));
                gdn_mma_m16n8k16_f32_f16(s_acc[nb*2+0][0], s_acc[nb*2+0][1], s_acc[nb*2+0][2], s_acc[nb*2+0][3],
                                         ka0, ka1, ka2, ka3, ub0, ub1,
                                         s_acc[nb*2+0][0], s_acc[nb*2+0][1], s_acc[nb*2+0][2], s_acc[nb*2+0][3]);
                gdn_mma_m16n8k16_f32_f16(s_acc[nb*2+1][0], s_acc[nb*2+1][1], s_acc[nb*2+1][2], s_acc[nb*2+1][3],
                                         ka0, ka1, ka2, ka3, ub2, ub3,
                                         s_acc[nb*2+1][0], s_acc[nb*2+1][1], s_acc[nb*2+1][2], s_acc[nb*2+1][3]);
            }
        }

        // 5. Final chunk output: O = O_inter + M_qk @ U_new via Tensor Cores.
        #pragma unroll
        for (int ks = 0; ks < GDN_WY_CHUNK; ks += 16) {
            if (ks >= clen || ks >= m_tile + 16) break;
            uint32_t ma0, ma1, ma2, ma3;
            gdn_ldmatrix_x4(ma0, ma1, ma2, ma3,
                            gdn_smem_u32addr(&sm.sh_S.Mh[a_ld_row][ks + a_ld_col_off]));
            #pragma unroll
            for (int nb = 0; nb < W_NB; ++nb) {
                uint32_t ub0, ub1, ub2, ub3;
                gdn_ldmatrix_x4_trans(ub0, ub1, ub2, ub3,
                                      gdn_smem_u32addr(&sm.sh_Uh[ks + b_ld_row_off][n_tile_base + nb * 16 + u_ld_col_off]));
                gdn_mma_m16n8k16_f32_f16(o_acc[nb*2+0][0], o_acc[nb*2+0][1], o_acc[nb*2+0][2], o_acc[nb*2+0][3],
                                         ma0, ma1, ma2, ma3, ub0, ub1,
                                         o_acc[nb*2+0][0], o_acc[nb*2+0][1], o_acc[nb*2+0][2], o_acc[nb*2+0][3]);
                gdn_mma_m16n8k16_f32_f16(o_acc[nb*2+1][0], o_acc[nb*2+1][1], o_acc[nb*2+1][2], o_acc[nb*2+1][3],
                                         ma0, ma1, ma2, ma3, ub2, ub3,
                                         o_acc[nb*2+1][0], o_acc[nb*2+1][1], o_acc[nb*2+1][2], o_acc[nb*2+1][3]);
            }
        }
        if (o_vec8_ok) {
            __syncthreads();
            #pragma unroll
            for (int nt = 0; nt < W_NT; ++nt) {
                int c0 = n_tile_base + nt * 8 + (t_in_grp << 1);
                *reinterpret_cast<half2*>(&sm.sh_Uh[out_r0][c0]) = __floats2half2_rn(o_acc[nt][0], o_acc[nt][1]);
                *reinterpret_cast<half2*>(&sm.sh_Uh[out_r1][c0]) = __floats2half2_rn(o_acc[nt][2], o_acc[nt][3]);
            }
            __syncthreads();
            if (u_r < clen) {
                int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + u_r);
                half* ob = out + tok * out_row_dim + (int64_t)h * v_dim + j_tile_base + u_c;
                *reinterpret_cast<uint4*>(ob) = *reinterpret_cast<const uint4*>(&sm.sh_Uh[u_r][u_c]);
            }
            __syncthreads();
        } else {
            if (out_r0 < clen) {
                int64_t tok0 = (int64_t)b * total_seqlen + (tok_offset + t0 + out_r0);
                half* ob0 = out + tok0 * out_row_dim + (int64_t)h * v_dim;
                #pragma unroll
                for (int nt = 0; nt < W_NT; ++nt) {
                    int out_j0 = j_tile_base + n_tile_base + nt * 8 + (t_in_grp << 1);
                    if (o_vec2_ok && out_j0 + 1 < v_dim) {
                        *reinterpret_cast<half2*>(ob0 + out_j0) = __floats2half2_rn(o_acc[nt][0], o_acc[nt][1]);
                    } else {
                        if (out_j0 < v_dim) ob0[out_j0] = __float2half_rn(o_acc[nt][0]);
                        if (out_j0 + 1 < v_dim) ob0[out_j0 + 1] = __float2half_rn(o_acc[nt][1]);
                    }
                }
            }
            if (out_r1 < clen) {
                int64_t tok1 = (int64_t)b * total_seqlen + (tok_offset + t0 + out_r1);
                half* ob1 = out + tok1 * out_row_dim + (int64_t)h * v_dim;
                #pragma unroll
                for (int nt = 0; nt < W_NT; ++nt) {
                    int out_j0 = j_tile_base + n_tile_base + nt * 8 + (t_in_grp << 1);
                    if (o_vec2_ok && out_j0 + 1 < v_dim) {
                        *reinterpret_cast<half2*>(ob1 + out_j0) = __floats2half2_rn(o_acc[nt][2], o_acc[nt][3]);
                    } else {
                        if (out_j0 < v_dim) ob1[out_j0] = __float2half_rn(o_acc[nt][2]);
                        if (out_j0 + 1 < v_dim) ob1[out_j0 + 1] = __float2half_rn(o_acc[nt][3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (dst_ssm_raw) {
        if constexpr (F16_STATE) {
            half* ds_head = static_cast<half*>(dst_ssm_raw) + ssm_head_off;
            const bool dst_vec2_ok = ((v_dim & 1) == 0) && (((uintptr_t)ds_head & 3u) == 0u);
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                int c0 = nt * 8 + (t_in_grp << 1);
                int j0 = j_tile_base + c0;
                int j1 = j0 + 1;
                if (dst_vec2_ok && j1 < v_dim) {
                    if (s_r0 < k_dim) {
                        *reinterpret_cast<half2*>(ds_head + (int64_t)s_r0 * v_dim + j0) =
                            __floats2half2_rn(s_acc[nt][0], s_acc[nt][1]);
                    }
                    if (s_r1 < k_dim) {
                        *reinterpret_cast<half2*>(ds_head + (int64_t)s_r1 * v_dim + j0) =
                            __floats2half2_rn(s_acc[nt][2], s_acc[nt][3]);
                    }
                } else {
                    if (s_r0 < k_dim) {
                        if (j0 < v_dim) ds_head[(int64_t)s_r0 * v_dim + j0] = __float2half_rn(s_acc[nt][0]);
                        if (j1 < v_dim) ds_head[(int64_t)s_r0 * v_dim + j1] = __float2half_rn(s_acc[nt][1]);
                    }
                    if (s_r1 < k_dim) {
                        if (j0 < v_dim) ds_head[(int64_t)s_r1 * v_dim + j0] = __float2half_rn(s_acc[nt][2]);
                        if (j1 < v_dim) ds_head[(int64_t)s_r1 * v_dim + j1] = __float2half_rn(s_acc[nt][3]);
                    }
                }
            }
        } else {
            float* ds_head = static_cast<float*>(dst_ssm_raw) + ssm_head_off;
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                int c0 = nt * 8 + (t_in_grp << 1);
                int j0 = j_tile_base + c0;
                int j1 = j0 + 1;
                if (s_r0 < k_dim) {
                    if (j0 < v_dim) ds_head[(int64_t)s_r0 * v_dim + j0] = s_acc[nt][0];
                    if (j1 < v_dim) ds_head[(int64_t)s_r0 * v_dim + j1] = s_acc[nt][1];
                }
                if (s_r1 < k_dim) {
                    if (j0 < v_dim) ds_head[(int64_t)s_r1 * v_dim + j0] = s_acc[nt][2];
                    if (j1 < v_dim) ds_head[(int64_t)s_r1 * v_dim + j1] = s_acc[nt][3];
                }
            }
        }
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// WY Stage 3 (K-head-grouped CTA for GF = 2 or 3, V_TILE = 16):
// Shares Q_c and K_c in SMEM across all GF V-heads belonging to the same K-head
// (cutting Q/K DRAM loads by GFx), keeps exact FP32 s_acc[GF][2][4] in registers,
// and uses per-K-slice power-of-two dynamic scaling on sh_S.
// ---------------------------------------------------------------------------
struct GdnWyStage3KhSmem {
    alignas(16) half sh_Q[GDN_WY_CHUNK][GDN_MAX_D];       // 16,384 B (swizzled)
    alignas(16) half sh_K[GDN_WY_CHUNK][GDN_MAX_D];       // 16,384 B (swizzled, read-only across GF)
    alignas(16) half sh_W[GDN_WY_CHUNK][GDN_MAX_D];       // 16,384 B (swizzled, per V-head)
    union {
        alignas(16) half S[GDN_MAX_D][24];                //  6,144 B (16 + 8 pad)
        alignas(16) half Mh[GDN_WY_CHUNK][GDN_SH_C_STRIDE]; // 9,216 B
    } sh_S;
    alignas(16) half sh_Uh[GDN_WY_CHUNK][24];             //  3,072 B (U_new)
    alignas(16) half sh_Uh_sc[GDN_WY_CHUNK][24];          //  3,072 B (exp(g_last - g_t) * U_new)
    float sh_g[GDN_WY_CHUNK];                             //    256 B
    float sh_s_scale[8];                                  //     32 B
};

template <bool F16_STATE, int GF>
__global__ __launch_bounds__(256, 1)
void gdn_v2_wy_stage3_recur_kh_kernel(
    const half* __restrict__ q_norm,
    const half* __restrict__ k_norm,
    const half* __restrict__ u_wy,
    const half* __restrict__ w_wy,
    const float* __restrict__ g_cumsum,
    const void* src_ssm_raw,
    void* dst_ssm_raw,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,
    int32_t tok_offset,
    int32_t seg_len,
    int32_t total_seqlen,
    int32_t num_chunks,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int64_t ssm_per_ls,
    int32_t slots, int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    extern __shared__ char smem_raw[];
    GdnWyStage3KhSmem& sm = *reinterpret_cast<GdnWyStage3KhSmem*>(smem_raw);

    constexpr int KH_V_TILE = 16;
    constexpr int S_NT = 2;       // 16 / 8

    const int b = blockIdx.x;
    const int kg = blockIdx.y;
    const int vt = blockIdx.z;
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7
    const int tid = ty * 32 + tx;
    const int group_id = tx >> 2; // 0..7
    const int t_in_grp = tx & 3;  // 0..3
    const int j_tile_base = vt * KH_V_TILE;

    const int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    const int64_t ls = (int64_t)layer_idx * slots + slot;
    const int s_r0 = ty * 16 + group_id;
    const int s_r1 = s_r0 + 8;

    float s_acc[GF][S_NT][4];
    #pragma unroll
    for (int g = 0; g < GF; ++g) {
        int h = kg * GF + g;
        int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;
        if constexpr (F16_STATE) {
            const half* ss_head = static_cast<const half*>(src_ssm_raw) + ssm_head_off;
            const bool vec2_ok = ((v_dim & 1) == 0) && ((j_tile_base & 1) == 0) && (((uintptr_t)ss_head & 3u) == 0u);
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                int c0 = nt * 8 + (t_in_grp << 1);
                int j0 = j_tile_base + c0;
                if (vec2_ok && j0 + 1 < v_dim) {
                    if (s_r0 < k_dim) {
                        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(ss_head + (int64_t)s_r0 * v_dim + j0));
                        s_acc[g][nt][0] = f0.x;
                        s_acc[g][nt][1] = f0.y;
                    } else {
                        s_acc[g][nt][0] = 0.0f;
                        s_acc[g][nt][1] = 0.0f;
                    }
                    if (s_r1 < k_dim) {
                        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(ss_head + (int64_t)s_r1 * v_dim + j0));
                        s_acc[g][nt][2] = f1.x;
                        s_acc[g][nt][3] = f1.y;
                    } else {
                        s_acc[g][nt][2] = 0.0f;
                        s_acc[g][nt][3] = 0.0f;
                    }
                } else {
                    int j1 = j0 + 1;
                    s_acc[g][nt][0] = (s_r0 < k_dim && j0 < v_dim) ? __half2float(ss_head[(int64_t)s_r0 * v_dim + j0]) : 0.0f;
                    s_acc[g][nt][1] = (s_r0 < k_dim && j1 < v_dim) ? __half2float(ss_head[(int64_t)s_r0 * v_dim + j1]) : 0.0f;
                    s_acc[g][nt][2] = (s_r1 < k_dim && j0 < v_dim) ? __half2float(ss_head[(int64_t)s_r1 * v_dim + j0]) : 0.0f;
                    s_acc[g][nt][3] = (s_r1 < k_dim && j1 < v_dim) ? __half2float(ss_head[(int64_t)s_r1 * v_dim + j1]) : 0.0f;
                }
            }
        } else {
            const float* ss_head = static_cast<const float*>(src_ssm_raw) + ssm_head_off;
            const bool vec2_ok = ((v_dim & 1) == 0) && ((j_tile_base & 1) == 0) && (((uintptr_t)ss_head & 7u) == 0u);
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                int c0 = nt * 8 + (t_in_grp << 1);
                int j0 = j_tile_base + c0;
                if (vec2_ok && j0 + 1 < v_dim) {
                    if (s_r0 < k_dim) {
                        float2 f0 = *reinterpret_cast<const float2*>(ss_head + (int64_t)s_r0 * v_dim + j0);
                        s_acc[g][nt][0] = f0.x;
                        s_acc[g][nt][1] = f0.y;
                    } else {
                        s_acc[g][nt][0] = 0.0f;
                        s_acc[g][nt][1] = 0.0f;
                    }
                    if (s_r1 < k_dim) {
                        float2 f1 = *reinterpret_cast<const float2*>(ss_head + (int64_t)s_r1 * v_dim + j0);
                        s_acc[g][nt][2] = f1.x;
                        s_acc[g][nt][3] = f1.y;
                    } else {
                        s_acc[g][nt][2] = 0.0f;
                        s_acc[g][nt][3] = 0.0f;
                    }
                } else {
                    int j1 = j0 + 1;
                    s_acc[g][nt][0] = (s_r0 < k_dim && j0 < v_dim) ? ss_head[(int64_t)s_r0 * v_dim + j0] : 0.0f;
                    s_acc[g][nt][1] = (s_r0 < k_dim && j1 < v_dim) ? ss_head[(int64_t)s_r0 * v_dim + j1] : 0.0f;
                    s_acc[g][nt][2] = (s_r1 < k_dim && j0 < v_dim) ? ss_head[(int64_t)s_r1 * v_dim + j0] : 0.0f;
                    s_acc[g][nt][3] = (s_r1 < k_dim && j1 < v_dim) ? ss_head[(int64_t)s_r1 * v_dim + j1] : 0.0f;
                }
            }
        }
    }

    const int warp_m = ty >> 1;   // 0..3
    const int warp_n = ty & 1;    // 0..1
    const int m_tile = warp_m * 16;
    const int n_tile_base = warp_n * 8;
    const int a_ld_row = m_tile + (tx & 15);
    const int a_ld_col_off = (tx >> 4) * 8;
    const int b_ld_row_off = tx & 15;
    const int out_r0 = m_tile + group_id;
    const int out_r1 = out_r0 + 8;

    const int ks_ld_row_off = ((tx >> 4) * 8) + (tx & 7);
    const int ks_ld_col = ty * 16 + (((tx >> 3) & 1) * 8);
    const int u_ld_col_off = (tx >> 4) * 8;

    const int64_t out_row_dim = (int64_t)v_heads * v_dim;
    const int64_t qk_head_base = ((int64_t)b * k_heads + kg) * seg_len * k_dim;
    const bool qk_vec8_ok = (k_dim == GDN_MAX_D) && (((uintptr_t)q_norm & 15u) == 0u) && (((uintptr_t)k_norm & 15u) == 0u);
    const bool w_vec8_ok  = (k_dim == GDN_MAX_D) && (((uintptr_t)w_wy & 15u) == 0u);
    const bool u_vec8_ok  = ((v_dim & 7) == 0) && (j_tile_base + KH_V_TILE <= v_dim) && (((uintptr_t)u_wy & 15u) == 0u);
    const bool o_vec8_ok  = ((v_dim & 7) == 0) && (j_tile_base + KH_V_TILE <= v_dim) && (((uintptr_t)out & 15u) == 0u) && ((out_row_dim & 7) == 0);

    const int ld_r_base = tid >> 4;        // 0..15
    const int ld_c_off  = (tid & 15) << 3; // 0, 8, ..., 120
    const int u_r = tid >> 1;              // 0..127 (64 rows x 2 uint4/row = 128)
    const int u_c = (tid & 1) << 3;        // 0, 8

    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * GDN_WY_CHUNK;
        int clen = seg_len - t0;
        if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

        // Load Q_c and K_c ONCE per chunk for all GF V-heads.
        #pragma unroll
        for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
            int sw_c = gdn_swiz128_col(t, ld_c_off);
            if (t < clen) {
                const half* q_row = q_norm + qk_head_base + (int64_t)(t0 + t) * k_dim;
                const half* k_row = k_norm + qk_head_base + (int64_t)(t0 + t) * k_dim;
                if (qk_vec8_ok) {
                    gdn_cp_async_cg_16(&sm.sh_Q[t][sw_c], q_row + ld_c_off);
                    gdn_cp_async_cg_16(&sm.sh_K[t][sw_c], k_row + ld_c_off);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int d = ld_c_off + e;
                        sm.sh_Q[t][sw_c + e] = (d < k_dim) ? q_row[d] : __float2half_rn(0.0f);
                        sm.sh_K[t][sw_c + e] = (d < k_dim) ? k_row[d] : __float2half_rn(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sh_Q[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm.sh_K[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (qk_vec8_ok) gdn_cp_async_wait_all();
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < GF; ++g) {
            const int h = kg * GF + g;
            const int64_t vh_head_base = ((int64_t)b * v_heads + h) * seg_len;

            // Load W_c, U_c, g_c and dynamically scale S_{g} into sm.sh_S.S.
            #pragma unroll
            for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
                int sw_c = gdn_swiz128_col(t, ld_c_off);
                if (t < clen) {
                    const half* w_row = w_wy + (vh_head_base + (t0 + t)) * k_dim;
                    if (w_vec8_ok) {
                        gdn_cp_async_cg_16(&sm.sh_W[t][sw_c], w_row + ld_c_off);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            int d = ld_c_off + e;
                            sm.sh_W[t][sw_c + e] = (d < k_dim) ? w_row[d] : __float2half_rn(0.0f);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.sh_W[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (u_r < GDN_WY_CHUNK) {
                if (u_r < clen) {
                    const half* u_row = u_wy + (vh_head_base + (t0 + u_r)) * v_dim + j_tile_base + u_c;
                    if (u_vec8_ok) {
                        gdn_cp_async_cg_16(&sm.sh_Uh[u_r][u_c], u_row);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            int jj = j_tile_base + u_c + e;
                            sm.sh_Uh[u_r][u_c + e] = (jj < v_dim) ? u_wy[(vh_head_base + (t0 + u_r)) * v_dim + jj] : __float2half_rn(0.0f);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.sh_Uh[u_r][u_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < GDN_WY_CHUNK) {
                sm.sh_g[tid] = (tid < clen) ? (g_cumsum[vh_head_base + (t0 + tid)] * GDN_LOG2E) : 0.0f;
            }

            float slice_amax = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                float m0 = fmaxf(fabsf(s_acc[g][nt][0]), fabsf(s_acc[g][nt][1]));
                float m1 = fmaxf(fabsf(s_acc[g][nt][2]), fabsf(s_acc[g][nt][3]));
                slice_amax = fmaxf(slice_amax, fmaxf(m0, m1));
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                slice_amax = fmaxf(slice_amax, __shfl_xor_sync(0xFFFFFFFFu, slice_amax, mask));
            }
            float s_sc = 1.0f, s_inv = 0.0f;
            gdn_pow2_scale_from_amax(slice_amax, s_sc, s_inv);
            if (tx == 0) sm.sh_s_scale[ty] = s_sc;
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                int c0 = nt * 8 + (t_in_grp << 1);
                *reinterpret_cast<half2*>(&sm.sh_S.S[s_r0][c0]) =
                    __floats2half2_rn(s_acc[g][nt][0] * s_inv, s_acc[g][nt][1] * s_inv);
                *reinterpret_cast<half2*>(&sm.sh_S.S[s_r1][c0]) =
                    __floats2half2_rn(s_acc[g][nt][2] * s_inv, s_acc[g][nt][3] * s_inv);
            }
            if (w_vec8_ok || u_vec8_ok) gdn_cp_async_wait_all();
            __syncthreads();

            const float g_last = sm.sh_g[clen - 1];
            const float u_dec0 = (out_r0 < clen) ? gdn_ex2_approx(fminf(g_last - sm.sh_g[out_r0], 0.0f)) : 0.0f;
            const float u_dec1 = (out_r1 < clen) ? gdn_ex2_approx(fminf(g_last - sm.sh_g[out_r1], 0.0f)) : 0.0f;

            // 2a. U_new = U - W @ S and U_scaled = exp(g_last - g_t) * U_new (keeps sh_K untouched!).
            {
                float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                    if (ks >= k_dim) break;
                    const float k_sc = sm.sh_s_scale[ks >> 4];
                    uint32_t wa0, wa1, wa2, wa3, b0, b1;
                    gdn_ldmatrix_x4(wa0, wa1, wa2, wa3,
                                    gdn_smem_u32addr(&sm.sh_W[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                    gdn_ldmatrix_x2_trans(b0, b1,
                                          gdn_smem_u32addr(&sm.sh_S.S[ks + b_ld_row_off][n_tile_base]));
                    float t0a = 0.0f, t1a = 0.0f, t2a = 0.0f, t3a = 0.0f;
                    gdn_mma_m16n8k16_f32_f16(t0a, t1a, t2a, t3a, wa0, wa1, wa2, wa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                    ws0 = fmaf(t0a, k_sc, ws0);
                    ws1 = fmaf(t1a, k_sc, ws1);
                    ws2 = fmaf(t2a, k_sc, ws2);
                    ws3 = fmaf(t3a, k_sc, ws3);
                }
                int out_c0 = n_tile_base + (t_in_grp << 1);
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (out_r0 < clen) {
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sm.sh_Uh[out_r0][out_c0]));
                    u0 = f2.x - ws0; u1 = f2.y - ws1;
                }
                if (out_r1 < clen) {
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sm.sh_Uh[out_r1][out_c0]));
                    u2 = f2.x - ws2; u3 = f2.y - ws3;
                }
                *reinterpret_cast<half2*>(&sm.sh_Uh[out_r0][out_c0]) = __floats2half2_rn(u0, u1);
                *reinterpret_cast<half2*>(&sm.sh_Uh[out_r1][out_c0]) = __floats2half2_rn(u2, u3);
                *reinterpret_cast<half2*>(&sm.sh_Uh_sc[out_r0][out_c0]) = __floats2half2_rn(u0 * u_dec0, u1 * u_dec0);
                *reinterpret_cast<half2*>(&sm.sh_Uh_sc[out_r1][out_c0]) = __floats2half2_rn(u2 * u_dec1, u3 * u_dec1);
            }

            // 2b. O_inter = exp(g_c) * (Q @ S_{c-1}).
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                if (ks >= k_dim) break;
                const float k_sc = sm.sh_s_scale[ks >> 4];
                uint32_t qa0, qa1, qa2, qa3, b0, b1;
                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3,
                                gdn_smem_u32addr(&sm.sh_Q[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                gdn_ldmatrix_x2_trans(b0, b1,
                                      gdn_smem_u32addr(&sm.sh_S.S[ks + b_ld_row_off][n_tile_base]));
                float t0a = 0.0f, t1a = 0.0f, t2a = 0.0f, t3a = 0.0f;
                gdn_mma_m16n8k16_f32_f16(t0a, t1a, t2a, t3a, qa0, qa1, qa2, qa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                o0 = fmaf(t0a, k_sc, o0);
                o1 = fmaf(t1a, k_sc, o1);
                o2 = fmaf(t2a, k_sc, o2);
                o3 = fmaf(t3a, k_sc, o3);
            }
            float q_dec0 = gdn_ex2_approx(fminf(sm.sh_g[out_r0], 0.0f));
            float q_dec1 = gdn_ex2_approx(fminf(sm.sh_g[out_r1], 0.0f));
            o0 *= q_dec0; o1 *= q_dec0;
            o2 *= q_dec1; o3 *= q_dec1;
            __syncthreads();

            // 3. M_qk = causal(exp(g_i - g_j) * (Q @ K^T)) from shared SMEM Q/K -> sm.sh_S.Mh.
            {
                const int n_warp_c = warp_n * 32;
                const int b_ld_col_off = ((tx >> 3) & 1) * 8;
                const float g_r0 = sm.sh_g[out_r0];
                const float g_r1 = sm.sh_g[out_r1];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int n_tile = n_warp_c + nt * 8;
                    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                    if (n_tile < m_tile + 16) {
                        int b_ld_row = n_tile + (tx & 7);
                        #pragma unroll
                        for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                            if (ks >= k_dim) break;
                            uint32_t a0, a1, a2, a3, b0, b1;
                            gdn_ldmatrix_x4(a0, a1, a2, a3,
                                            gdn_smem_u32addr(&sm.sh_Q[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                            gdn_ldmatrix_x2(b0, b1,
                                            gdn_smem_u32addr(&sm.sh_K[b_ld_row][gdn_swiz128_col(b_ld_row, ks + b_ld_col_off)]));
                            gdn_mma_m16n8k16_f32_f16(m0, m1, m2, m3, a0, a1, a2, a3, b0, b1, m0, m1, m2, m3);
                        }
                    }
                    int j0 = n_tile + (t_in_grp << 1);
                    int j1 = j0 + 1;
                    float g_j0 = sm.sh_g[j0];
                    float g_j1 = sm.sh_g[j1];
                    float v00 = (out_r0 < clen && j0 <= out_r0) ? (gdn_ex2_approx(fminf(g_r0 - g_j0, 0.0f)) * m0) : 0.0f;
                    float v01 = (out_r0 < clen && j1 <= out_r0) ? (gdn_ex2_approx(fminf(g_r0 - g_j1, 0.0f)) * m1) : 0.0f;
                    float v10 = (out_r1 < clen && j0 <= out_r1) ? (gdn_ex2_approx(fminf(g_r1 - g_j0, 0.0f)) * m2) : 0.0f;
                    float v11 = (out_r1 < clen && j1 <= out_r1) ? (gdn_ex2_approx(fminf(g_r1 - g_j1, 0.0f)) * m3) : 0.0f;
                    *reinterpret_cast<half2*>(&sm.sh_S.Mh[out_r0][j0]) = __floats2half2_rn(v00, v01);
                    *reinterpret_cast<half2*>(&sm.sh_S.Mh[out_r1][j0]) = __floats2half2_rn(v10, v11);
                }
            }
            __syncthreads();

            // 4. Exact FP32 state update: S_c = exp(g_last) * S_{c-1} + K^T @ U_scaled.
            float chunk_decay = gdn_ex2_approx(fminf(g_last, 0.0f));
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                s_acc[g][nt][0] *= chunk_decay; s_acc[g][nt][1] *= chunk_decay;
                s_acc[g][nt][2] *= chunk_decay; s_acc[g][nt][3] *= chunk_decay;
            }
            #pragma unroll
            for (int ks = 0; ks < GDN_WY_CHUNK; ks += 16) {
                if (ks >= clen) break;
                uint32_t ka0, ka1, ka2, ka3, ub0, ub1, ub2, ub3;
                int kr = ks + ks_ld_row_off;
                gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3,
                                      gdn_smem_u32addr(&sm.sh_K[kr][gdn_swiz128_col(kr, ks_ld_col)]));
                gdn_ldmatrix_x4_trans(ub0, ub1, ub2, ub3,
                                      gdn_smem_u32addr(&sm.sh_Uh_sc[ks + b_ld_row_off][u_ld_col_off]));
                gdn_mma_m16n8k16_f32_f16(s_acc[g][0][0], s_acc[g][0][1], s_acc[g][0][2], s_acc[g][0][3],
                                         ka0, ka1, ka2, ka3, ub0, ub1,
                                         s_acc[g][0][0], s_acc[g][0][1], s_acc[g][0][2], s_acc[g][0][3]);
                gdn_mma_m16n8k16_f32_f16(s_acc[g][1][0], s_acc[g][1][1], s_acc[g][1][2], s_acc[g][1][3],
                                         ka0, ka1, ka2, ka3, ub2, ub3,
                                         s_acc[g][1][0], s_acc[g][1][1], s_acc[g][1][2], s_acc[g][1][3]);
            }

            // 5. Final chunk output: O = O_inter + M_qk @ U_new.
            #pragma unroll
            for (int ks = 0; ks < GDN_WY_CHUNK; ks += 16) {
                if (ks >= clen || ks >= m_tile + 16) break;
                uint32_t ma0, ma1, ma2, ma3, ub0, ub1;
                gdn_ldmatrix_x4(ma0, ma1, ma2, ma3,
                                gdn_smem_u32addr(&sm.sh_S.Mh[a_ld_row][ks + a_ld_col_off]));
                gdn_ldmatrix_x2_trans(ub0, ub1,
                                      gdn_smem_u32addr(&sm.sh_Uh[ks + b_ld_row_off][n_tile_base]));
                gdn_mma_m16n8k16_f32_f16(o0, o1, o2, o3, ma0, ma1, ma2, ma3, ub0, ub1, o0, o1, o2, o3);
            }

            if (o_vec8_ok) {
                __syncthreads();
                int c0 = n_tile_base + (t_in_grp << 1);
                *reinterpret_cast<half2*>(&sm.sh_Uh[out_r0][c0]) = __floats2half2_rn(o0, o1);
                *reinterpret_cast<half2*>(&sm.sh_Uh[out_r1][c0]) = __floats2half2_rn(o2, o3);
                __syncthreads();
                if (u_r < clen) {
                    int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + u_r);
                    half* ob = out + tok * out_row_dim + (int64_t)h * v_dim + j_tile_base + u_c;
                    *reinterpret_cast<uint4*>(ob) = *reinterpret_cast<const uint4*>(&sm.sh_Uh[u_r][u_c]);
                }
                __syncthreads();
            } else {
                if (out_r0 < clen) {
                    int64_t tok0 = (int64_t)b * total_seqlen + (tok_offset + t0 + out_r0);
                    half* ob0 = out + tok0 * out_row_dim + (int64_t)h * v_dim;
                    int out_j0 = j_tile_base + n_tile_base + (t_in_grp << 1);
                    if (out_j0 < v_dim) ob0[out_j0] = __float2half_rn(o0);
                    if (out_j0 + 1 < v_dim) ob0[out_j0 + 1] = __float2half_rn(o1);
                }
                if (out_r1 < clen) {
                    int64_t tok1 = (int64_t)b * total_seqlen + (tok_offset + t0 + out_r1);
                    half* ob1 = out + tok1 * out_row_dim + (int64_t)h * v_dim;
                    int out_j0 = j_tile_base + n_tile_base + (t_in_grp << 1);
                    if (out_j0 < v_dim) ob1[out_j0] = __float2half_rn(o2);
                    if (out_j0 + 1 < v_dim) ob1[out_j0 + 1] = __float2half_rn(o3);
                }
                __syncthreads();
            }
        }
    }

    if (dst_ssm_raw) {
        #pragma unroll
        for (int g = 0; g < GF; ++g) {
            int h = kg * GF + g;
            int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;
            if constexpr (F16_STATE) {
                half* ds_head = static_cast<half*>(dst_ssm_raw) + ssm_head_off;
                const bool vec2_ok = ((v_dim & 1) == 0) && ((j_tile_base & 1) == 0) && (((uintptr_t)ds_head & 3u) == 0u);
                #pragma unroll
                for (int nt = 0; nt < S_NT; ++nt) {
                    int c0 = nt * 8 + (t_in_grp << 1);
                    int j0 = j_tile_base + c0;
                    if (vec2_ok && j0 + 1 < v_dim) {
                        if (s_r0 < k_dim) {
                            *reinterpret_cast<half2*>(ds_head + (int64_t)s_r0 * v_dim + j0) =
                                __floats2half2_rn(s_acc[g][nt][0], s_acc[g][nt][1]);
                        }
                        if (s_r1 < k_dim) {
                            *reinterpret_cast<half2*>(ds_head + (int64_t)s_r1 * v_dim + j0) =
                                __floats2half2_rn(s_acc[g][nt][2], s_acc[g][nt][3]);
                        }
                    } else {
                        int j1 = j0 + 1;
                        if (s_r0 < k_dim) {
                            if (j0 < v_dim) ds_head[(int64_t)s_r0 * v_dim + j0] = __float2half_rn(s_acc[g][nt][0]);
                            if (j1 < v_dim) ds_head[(int64_t)s_r0 * v_dim + j1] = __float2half_rn(s_acc[g][nt][1]);
                        }
                        if (s_r1 < k_dim) {
                            if (j0 < v_dim) ds_head[(int64_t)s_r1 * v_dim + j0] = __float2half_rn(s_acc[g][nt][2]);
                            if (j1 < v_dim) ds_head[(int64_t)s_r1 * v_dim + j1] = __float2half_rn(s_acc[g][nt][3]);
                        }
                    }
                }
            } else {
                float* ds_head = static_cast<float*>(dst_ssm_raw) + ssm_head_off;
                const bool vec2_ok = ((v_dim & 1) == 0) && ((j_tile_base & 1) == 0) && (((uintptr_t)ds_head & 7u) == 0u);
                #pragma unroll
                for (int nt = 0; nt < S_NT; ++nt) {
                    int c0 = nt * 8 + (t_in_grp << 1);
                    int j0 = j_tile_base + c0;
                    if (vec2_ok && j0 + 1 < v_dim) {
                        if (s_r0 < k_dim) {
                            *reinterpret_cast<float2*>(ds_head + (int64_t)s_r0 * v_dim + j0) =
                                make_float2(s_acc[g][nt][0], s_acc[g][nt][1]);
                        }
                        if (s_r1 < k_dim) {
                            *reinterpret_cast<float2*>(ds_head + (int64_t)s_r1 * v_dim + j0) =
                                make_float2(s_acc[g][nt][2], s_acc[g][nt][3]);
                        }
                    } else {
                        int j1 = j0 + 1;
                        if (s_r0 < k_dim) {
                            if (j0 < v_dim) ds_head[(int64_t)s_r0 * v_dim + j0] = s_acc[g][nt][0];
                            if (j1 < v_dim) ds_head[(int64_t)s_r0 * v_dim + j1] = s_acc[g][nt][1];
                        }
                        if (s_r1 < k_dim) {
                            if (j0 < v_dim) ds_head[(int64_t)s_r1 * v_dim + j0] = s_acc[g][nt][2];
                            if (j1 < v_dim) ds_head[(int64_t)s_r1 * v_dim + j1] = s_acc[g][nt][3];
                        }
                    }
                }
            }
        }
    }
    gdn_pdl_trigger();
}


}  // namespace

es_status_t gdn_launch_wy_stage3_recur_f32(
    const half* d_q_norm, const half* d_k_norm, const half* d_vu,
    const half* d_w_wy, const half* d_m_qk, const float* d_g_cumsum,
    const float* seg_src_ssm, float* dst_ssm, const int32_t* d_slots, half* out,
    int32_t bsz, int32_t tok_offset, int32_t seg_len, int32_t seqlen, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    cudaStream_t cu_stream)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return ES_ERR_CUDA;

    // Group V-heads sharing a K-head into one CTA for GF in {2, 3} when m_qk is on-the-fly.
    if (d_m_qk == nullptr && (gf == 2 || gf == 3) && (head_v_dim & 15) == 0) {
        constexpr size_t kh_smem = sizeof(GdnWyStage3KhSmem);
        static std::atomic<int> kh_f32_gf2_ok[16];
        static std::atomic<int> kh_f32_gf3_ok[16];
        int kh_v_tiles = head_v_dim / 16;
        dim3 kh_grid((unsigned)bsz, (unsigned)num_k_heads, (unsigned)kh_v_tiles);
        dim3 kh_block(32, 8, 1);
        cudaError_t err_kh = cudaSuccess;
        if (gf == 2) {
            if (kh_f32_gf2_ok[dev].load(std::memory_order_relaxed) == 0) {
                if (cudaFuncSetAttribute(gdn_v2_wy_stage3_recur_kh_kernel<false, 2>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kh_smem) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                kh_f32_gf2_ok[dev].store(1, std::memory_order_relaxed);
            }
            err_kh = gdn_launch_kernel_pdl(
                gdn_v2_wy_stage3_recur_kh_kernel<false, 2>, kh_grid, kh_block, kh_smem, cu_stream,
                d_q_norm, d_k_norm, d_vu, d_w_wy, d_g_cumsum,
                (const void*)seg_src_ssm, (void*)dst_ssm, d_slots, out,
                tok_offset, seg_len, seqlen, num_chunks,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                ssm_per_ls, slots, layer_idx);
        } else {
            if (kh_f32_gf3_ok[dev].load(std::memory_order_relaxed) == 0) {
                if (cudaFuncSetAttribute(gdn_v2_wy_stage3_recur_kh_kernel<false, 3>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kh_smem) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                kh_f32_gf3_ok[dev].store(1, std::memory_order_relaxed);
            }
            err_kh = gdn_launch_kernel_pdl(
                gdn_v2_wy_stage3_recur_kh_kernel<false, 3>, kh_grid, kh_block, kh_smem, cu_stream,
                d_q_norm, d_k_norm, d_vu, d_w_wy, d_g_cumsum,
                (const void*)seg_src_ssm, (void*)dst_ssm, d_slots, out,
                tok_offset, seg_len, seqlen, num_chunks,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                ssm_per_ls, slots, layer_idx);
        }
        if (err_kh != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2:wy_s3_kh] launch failed: %s\n", cudaGetErrorString(err_kh));
            return ES_ERR_CUDA;
        }
        return ES_OK;
    }

    constexpr size_t s3_smem = GDN_WY_S3_OZAKI_SMEM;
    static std::atomic<int> s3_f32_attr_ok[16];
    if (s3_f32_attr_ok[dev].load(std::memory_order_relaxed) == 0) {
        if (cudaFuncSetAttribute(gdn_v2_wy_stage3_recur_v3_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s3_smem) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        s3_f32_attr_ok[dev].store(1, std::memory_order_relaxed);
    }
    int wy_v_tiles = (head_v_dim + GDN_WY_V_TILE - 1) / GDN_WY_V_TILE;
    dim3 s3_grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)wy_v_tiles);
    dim3 s3_block(32, 8, 1);
    const cudaError_t err3 = gdn_launch_kernel_pdl(
        gdn_v2_wy_stage3_recur_v3_kernel<false>, s3_grid, s3_block, s3_smem, cu_stream,
        d_q_norm, d_k_norm, d_vu, d_w_wy, d_m_qk, d_g_cumsum,
        (const void*)seg_src_ssm, (void*)dst_ssm, d_slots, out,
        tok_offset, seg_len, seqlen, num_chunks,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        ssm_per_ls, slots, layer_idx);
    if (err3 != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2:wy_s3] launch failed: %s\n", cudaGetErrorString(err3));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t gdn_launch_wy_stage3_recur_f16(
    const half* d_q_norm, const half* d_k_norm, const half* d_vu,
    const half* d_w_wy, const half* d_m_qk, const float* d_g_cumsum,
    const half* seg_src_ssm, half* dst_ssm, const int32_t* d_slots, half* out,
    int32_t bsz, int32_t tok_offset, int32_t seg_len, int32_t seqlen, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    cudaStream_t cu_stream)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return ES_ERR_CUDA;

    if (d_m_qk == nullptr && (gf == 2 || gf == 3) && (head_v_dim & 15) == 0) {
        constexpr size_t kh_smem = sizeof(GdnWyStage3KhSmem);
        static std::atomic<int> kh_f16_gf2_ok[16];
        static std::atomic<int> kh_f16_gf3_ok[16];
        int kh_v_tiles = head_v_dim / 16;
        dim3 kh_grid((unsigned)bsz, (unsigned)num_k_heads, (unsigned)kh_v_tiles);
        dim3 kh_block(32, 8, 1);
        cudaError_t err_kh = cudaSuccess;
        if (gf == 2) {
            if (kh_f16_gf2_ok[dev].load(std::memory_order_relaxed) == 0) {
                if (cudaFuncSetAttribute(gdn_v2_wy_stage3_recur_kh_kernel<true, 2>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kh_smem) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                kh_f16_gf2_ok[dev].store(1, std::memory_order_relaxed);
            }
            err_kh = gdn_launch_kernel_pdl(
                gdn_v2_wy_stage3_recur_kh_kernel<true, 2>, kh_grid, kh_block, kh_smem, cu_stream,
                d_q_norm, d_k_norm, d_vu, d_w_wy, d_g_cumsum,
                (const void*)seg_src_ssm, (void*)dst_ssm, d_slots, out,
                tok_offset, seg_len, seqlen, num_chunks,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                ssm_per_ls, slots, layer_idx);
        } else {
            if (kh_f16_gf3_ok[dev].load(std::memory_order_relaxed) == 0) {
                if (cudaFuncSetAttribute(gdn_v2_wy_stage3_recur_kh_kernel<true, 3>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kh_smem) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
                kh_f16_gf3_ok[dev].store(1, std::memory_order_relaxed);
            }
            err_kh = gdn_launch_kernel_pdl(
                gdn_v2_wy_stage3_recur_kh_kernel<true, 3>, kh_grid, kh_block, kh_smem, cu_stream,
                d_q_norm, d_k_norm, d_vu, d_w_wy, d_g_cumsum,
                (const void*)seg_src_ssm, (void*)dst_ssm, d_slots, out,
                tok_offset, seg_len, seqlen, num_chunks,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                ssm_per_ls, slots, layer_idx);
        }
        if (err_kh != cudaSuccess) {
            fprintf(stderr, "[es_gdn_step_v2_f16state:wy_s3_kh] launch failed: %s\n", cudaGetErrorString(err_kh));
            return ES_ERR_CUDA;
        }
        return ES_OK;
    }

    constexpr size_t s3_smem = GDN_WY_S3_OZAKI_SMEM;
    static std::atomic<int> s3_f16_attr_ok[16];
    if (s3_f16_attr_ok[dev].load(std::memory_order_relaxed) == 0) {
        if (cudaFuncSetAttribute(gdn_v2_wy_stage3_recur_v3_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s3_smem) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        s3_f16_attr_ok[dev].store(1, std::memory_order_relaxed);
    }
    int wy_v_tiles = (head_v_dim + GDN_WY_V_TILE - 1) / GDN_WY_V_TILE;
    dim3 s3_grid((unsigned)bsz, (unsigned)num_v_heads, (unsigned)wy_v_tiles);
    dim3 s3_block(32, 8, 1);
    const cudaError_t err3 = gdn_launch_kernel_pdl(
        gdn_v2_wy_stage3_recur_v3_kernel<true>, s3_grid, s3_block, s3_smem, cu_stream,
        d_q_norm, d_k_norm, d_vu, d_w_wy, d_m_qk, d_g_cumsum,
        (const void*)seg_src_ssm, (void*)dst_ssm, d_slots, out,
        tok_offset, seg_len, seqlen, num_chunks,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        ssm_per_ls, slots, layer_idx);
    if (err3 != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2_f16state:wy_s3] launch failed: %s\n", cudaGetErrorString(err3));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}
