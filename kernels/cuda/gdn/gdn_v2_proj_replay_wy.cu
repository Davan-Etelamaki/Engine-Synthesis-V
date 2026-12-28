#include "gdn_v2_wy_prep_common.cuh"

using namespace gdn_wy_prep_internal;

namespace {

__device__ __forceinline__ void wy_store_conv4_h2(half* ptr, half2 h0, half2 h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&h0);
        raw.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(ptr) = raw;
    } else {
        ptr[0] = __low2half(h0);
        ptr[1] = __high2half(h0);
        ptr[2] = __low2half(h1);
        ptr[3] = __high2half(h1);
    }
}

template <typename SsmT>
__device__ __forceinline__ float wy_load_ssm1(const SsmT* ptr);
template <> __device__ __forceinline__ float wy_load_ssm1<float>(const float* ptr) { return *ptr; }
template <> __device__ __forceinline__ float wy_load_ssm1<half>(const half* ptr) { return __half2float(*ptr); }

template <typename SsmT>
__device__ __forceinline__ void wy_store_ssm1(SsmT* ptr, float v);
template <> __device__ __forceinline__ void wy_store_ssm1<float>(float* ptr, float v) { *ptr = v; }
template <> __device__ __forceinline__ void wy_store_ssm1<half>(half* ptr, float v) { *ptr = __float2half_rn(v); }

__device__ __forceinline__ void wy_pow2_scale_from_amax(
    float amax, float& scale_out, float& inv_scale_out)
{
    if (amax <= 0.0f) {
        scale_out = 1.0f;
        inv_scale_out = 0.0f;
        return;
    }
    uint32_t e_raw = (__float_as_uint(amax) >> 23) & 0xFFu;
    if (e_raw < 1u) e_raw = 1u;
    if (e_raw > 253u) e_raw = 253u;
    scale_out = __uint_as_float(e_raw << 23);
    inv_scale_out = __uint_as_float((254u - e_raw) << 23);
}

// Chunkwise WY Stage 1 prep for partial-accept replay (keep >= 32):
// computes k_norm, v_act, g_cumsum, beta_out (skips q_norm) and updates base_conv_state.
__global__ __launch_bounds__(128)
void gdn_proj_replay_wy_prep_kernel(
    const half* __restrict__ keep_qkv,
    const half* __restrict__ keep_a,
    const half* __restrict__ keep_b,
    const half* __restrict__ conv_hist_init,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    half* __restrict__ base_conv_state,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ k_norm,
    half* __restrict__ v_act,
    float* __restrict__ g_cumsum,
    float* __restrict__ beta_out,
    int32_t slot_arg,
    int32_t keep,
    int32_t num_chunks,
    int32_t kh, int32_t dk,
    int32_t vh, int32_t dv,
    int32_t slots, int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_k2[2][4];
    __shared__ float sh_g_w0;

    const int c = (int)blockIdx.x;
    const int by = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int slot = d_slots ? d_slots[0] : slot_arg;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    const int t0 = c * GDN_WY_CHUNK;
    int clen = keep - t0;
    if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;
    const int conv_dim = 2 * kh * dk + vh * dv;
    const int64_t conv_per_ls = (int64_t)conv_dim * GDN_K;
    const int64_t ls = (int64_t)layer_idx * slots + slot;

    if (by < kh) {
        const int kg = by;
        const int lane = tid & 31;
        const int warp_id = tid >> 5;
        const bool active = (tid < dk);
        const int kci = k_col(kg, tid, kh, dk);

        float ck[GDN_K] = {0, 0, 0, 0};
        if (active) {
            #pragma unroll
            for (int p = 1; p < GDN_K; ++p) {
                int src_t = t0 + p - GDN_K;
                ck[p] = (src_t < 0)
                    ? __half2float(conv_hist_init[(int64_t)kci * 3 + (3 + src_t)])
                    : __half2float(keep_qkv[(int64_t)src_t * conv_dim + kci]);
            }
        }
        const int64_t k_base = ((int64_t)kg * keep + t0) * dk;
        const bool vec2_ok = ((dk & 1) == 0) && (((uintptr_t)k_norm & 3u) == 0u);
        for (int u = 0; u < clen; ++u) {
            float kv = 0.0f;
            if (active) {
                ck[0] = ck[1];
                ck[1] = ck[2];
                ck[2] = ck[3];
                ck[3] = __half2float(keep_qkv[(int64_t)(t0 + u) * conv_dim + kci]);
                const half* kwr = conv_w + (int64_t)kci * GDN_K;
                float wk0 = __half2float(__ldg(&kwr[0])), wk1 = __half2float(__ldg(&kwr[1]));
                float wk2 = __half2float(__ldg(&kwr[2])), wk3 = __half2float(__ldg(&kwr[3]));
                float bk = conv_b ? __half2float(__ldg(&conv_b[kci])) : 0.0f;
                kv = silu_f(((ck[0]*wk0 + ck[1]*wk1) + (ck[2]*wk2 + ck[3]*wk3)) + bk);
            }
            float k2 = kv * kv;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            int buf = u & 1;
            if (lane == 0) sh_k2[buf][warp_id] = k2;
            __syncthreads();
            float k_out = 0.0f;
            if (active) {
                float kn = (sh_k2[buf][0] + sh_k2[buf][1]) + (sh_k2[buf][2] + sh_k2[buf][3]);
                k_out = kv * rsqrtf(kn + 1e-6f);
            }
            if (vec2_ok) {
                float k_hi = __shfl_down_sync(0xFFFFFFFFu, k_out, 1);
                if (active && ((tid & 1) == 0)) {
                    *reinterpret_cast<half2*>(k_norm + k_base + (int64_t)u * dk + tid) =
                        __floats2half2_rn(k_out, k_hi);
                }
            } else if (active) {
                k_norm[k_base + (int64_t)u * dk + tid] = __float2half_rn(k_out);
            }
        }
        if (c == num_chunks - 1 && base_conv_state && active) {
            half* dst_c = base_conv_state + ls * conv_per_ls;
            const int qci = q_col(kg, tid, kh, dk);
            const int tb = keep - GDN_K;
            wy_store_conv4_h2(
                dst_c + (int64_t)kci * GDN_K,
                __halves2half2(keep_qkv[(int64_t)(tb + 0) * conv_dim + kci], keep_qkv[(int64_t)(tb + 1) * conv_dim + kci]),
                __halves2half2(keep_qkv[(int64_t)(tb + 2) * conv_dim + kci], keep_qkv[(int64_t)(tb + 3) * conv_dim + kci]));
            wy_store_conv4_h2(
                dst_c + (int64_t)qci * GDN_K,
                __halves2half2(keep_qkv[(int64_t)(tb + 0) * conv_dim + qci], keep_qkv[(int64_t)(tb + 1) * conv_dim + qci]),
                __halves2half2(keep_qkv[(int64_t)(tb + 2) * conv_dim + qci], keep_qkv[(int64_t)(tb + 3) * conv_dim + qci]));
        }
        gdn_pdl_trigger();
        return;
    }

    const int h = by - kh;
    float g_val = 0.0f, b_val = 0.0f;
    if (tid < GDN_WY_CHUNK) {
        if (tid < clen) {
            int64_t tok = t0 + tid;
            float a_in = __half2float(keep_a[tok * vh + h]);
            float b_in = __half2float(keep_b[tok * vh + h]);
            g_val = -gdn_wy_exp2_approx(A_log[h] * GDN_WY_LOG2E) * softplus_f(a_in + dt_bias[h]);
            b_val = sigmoid_f(b_in);
        }
        int lane = tid & 31;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
            if (lane >= off) g_val += prev;
        }
        if (tid == 31) sh_g_w0 = g_val;
    }
    __syncthreads();
    if (tid < clen) {
        if (tid >= 32) g_val += sh_g_w0;
        int64_t bh_t = (int64_t)h * keep + (t0 + tid);
        g_cumsum[bh_t] = g_val;
        beta_out[bh_t] = b_val;
    }

    const bool v_active = (tid < dv);
    const int cvc = v_active ? v_col(h, tid, kh, dk, dv) : 0;
    float cv[GDN_K] = {0, 0, 0, 0};
    if (v_active) {
        #pragma unroll
        for (int p = 1; p < GDN_K; ++p) {
            int src_t = t0 + p - GDN_K;
            cv[p] = (src_t < 0)
                ? __half2float(conv_hist_init[(int64_t)cvc * 3 + (3 + src_t)])
                : __half2float(keep_qkv[(int64_t)src_t * conv_dim + cvc]);
        }
    }
    const int64_t v_base = ((int64_t)h * keep + t0) * dv;
    const bool vec2_v = ((dv & 1) == 0) && (((uintptr_t)v_act & 3u) == 0u);
    for (int u = 0; u < clen; ++u) {
        float vv = 0.0f;
        if (v_active) {
            cv[0] = cv[1];
            cv[1] = cv[2];
            cv[2] = cv[3];
            cv[3] = __half2float(keep_qkv[(int64_t)(t0 + u) * conv_dim + cvc]);
            const half* wr = conv_w + (int64_t)cvc * GDN_K;
            float wv0 = __half2float(__ldg(&wr[0])), wv1 = __half2float(__ldg(&wr[1]));
            float wv2 = __half2float(__ldg(&wr[2])), wv3 = __half2float(__ldg(&wr[3]));
            float bv = conv_b ? __half2float(__ldg(&conv_b[cvc])) : 0.0f;
            vv = silu_f(((cv[0]*wv0 + cv[1]*wv1) + (cv[2]*wv2 + cv[3]*wv3)) + bv);
        }
        if (vec2_v) {
            float vv_hi = __shfl_down_sync(0xFFFFFFFFu, vv, 1);
            if (v_active && ((tid & 1) == 0)) {
                *reinterpret_cast<half2*>(v_act + v_base + (int64_t)u * dv + tid) =
                    __floats2half2_rn(vv, vv_hi);
            }
        } else if (v_active) {
            v_act[v_base + (int64_t)u * dv + tid] = __float2half_rn(vv);
        }
    }
    if (c == num_chunks - 1 && base_conv_state && v_active) {
        half* dst_c = base_conv_state + ls * conv_per_ls;
        const int tb = keep - GDN_K;
        wy_store_conv4_h2(
            dst_c + (int64_t)cvc * GDN_K,
            __halves2half2(keep_qkv[(int64_t)(tb + 0) * conv_dim + cvc], keep_qkv[(int64_t)(tb + 1) * conv_dim + cvc]),
            __halves2half2(keep_qkv[(int64_t)(tb + 2) * conv_dim + cvc], keep_qkv[(int64_t)(tb + 3) * conv_dim + cvc]));
    }
    gdn_pdl_trigger();
}

// Chunkwise WY Stage 3 state-only advancement for partial-accept replay (skips Q@S & output).
template <typename SsmT>
__global__ __launch_bounds__(256, 2)
void gdn_proj_replay_wy_state_kernel(
    const half* __restrict__ k_norm,
    const half* __restrict__ u_wy,
    const half* __restrict__ w_wy,
    const float* __restrict__ g_cumsum,
    SsmT* __restrict__ base_ssm_state,
    const int32_t* __restrict__ d_slots,
    int32_t slot_arg,
    int32_t keep,
    int32_t num_chunks,
    int32_t dk, int32_t vh, int32_t dv,
    int32_t gf, int32_t slots, int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    __shared__ alignas(16) half sh_mat0[GDN_WY_CHUNK][GDN_MAX_D];
    __shared__ alignas(16) half sh_S[GDN_MAX_D][GDN_SH_V64_STRIDE];
    __shared__ alignas(16) half sh_Uh[GDN_WY_CHUNK][GDN_SH_V64_STRIDE];
    __shared__ float sh_g[GDN_WY_CHUNK];
    __shared__ float sh_s_scale[8];

    const int slot = d_slots ? d_slots[0] : slot_arg;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    const int h = (int)blockIdx.x;
    const int vt = (int)blockIdx.y;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const int tid = ty * 32 + tx;
    const int group_id = tx >> 2;
    const int t_in_grp = tx & 3;
    const int j_tile_base = vt * GDN_WY_V_TILE;
    const int kg = h / gf;

    const int64_t ls = (int64_t)layer_idx * slots + slot;
    const int64_t ssm_per_ls = (int64_t)vh * dk * dv;
    SsmT* ss_head = base_ssm_state + ls * ssm_per_ls + (int64_t)h * dk * dv;

    constexpr int S_NT = GDN_WY_V_TILE / 8;
    constexpr int S_NB = GDN_WY_V_TILE / 16;
    constexpr int W_V_COLS = GDN_WY_V_TILE / 2;
    constexpr int W_NT = W_V_COLS / 8;
    constexpr int W_NB = W_V_COLS / 16;

    const int s_r0 = ty * 16 + group_id;
    const int s_r1 = s_r0 + 8;
    float s_acc[S_NT][4];
    #pragma unroll
    for (int nt = 0; nt < S_NT; ++nt) {
        int j0 = j_tile_base + nt * 8 + (t_in_grp << 1);
        int j1 = j0 + 1;
        s_acc[nt][0] = (s_r0 < dk && j0 < dv) ? wy_load_ssm1<SsmT>(ss_head + (int64_t)s_r0 * dv + j0) : 0.0f;
        s_acc[nt][1] = (s_r0 < dk && j1 < dv) ? wy_load_ssm1<SsmT>(ss_head + (int64_t)s_r0 * dv + j1) : 0.0f;
        s_acc[nt][2] = (s_r1 < dk && j0 < dv) ? wy_load_ssm1<SsmT>(ss_head + (int64_t)s_r1 * dv + j0) : 0.0f;
        s_acc[nt][3] = (s_r1 < dk && j1 < dv) ? wy_load_ssm1<SsmT>(ss_head + (int64_t)s_r1 * dv + j1) : 0.0f;
    }

    const int warp_m = ty >> 1;
    const int warp_n = ty & 1;
    const int m_tile = warp_m * 16;
    const int n_tile_base = warp_n * W_V_COLS;
    const int a_ld_row = m_tile + (tx & 15);
    const int a_ld_col_off = (tx >> 4) * 8;
    const int b_ld_row_off = tx & 15;
    const int u_ld_col_off = (tx >> 4) * 8;
    const int ks_ld_row_off = ((tx >> 4) * 8) + (tx & 7);
    const int ks_ld_col = ty * 16 + (((tx >> 3) & 1) * 8);
    const int out_r0 = m_tile + group_id;
    const int out_r1 = out_r0 + 8;
    const int ld_r_base = tid >> 4;
    const int ld_c_off = (tid & 15) << 3;
    const int u_r = tid >> 2;
    const int u_c = (tid & 3) << 3;

    const int64_t k_head_base = (int64_t)kg * keep * dk;
    const int64_t vh_head_base = (int64_t)h * keep;
    const bool w_vec8_ok = (dk == GDN_MAX_D) && (((uintptr_t)w_wy & 15u) == 0u);
    const bool k_vec8_ok = (dk == GDN_MAX_D) && (((uintptr_t)k_norm & 15u) == 0u);
    const bool u_vec8_ok = ((dv & 7) == 0) && (j_tile_base + GDN_WY_V_TILE <= dv) &&
                           (((uintptr_t)u_wy & 15u) == 0u);

    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * GDN_WY_CHUNK;
        int clen = keep - t0;
        if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

        #pragma unroll
        for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
            int sw_c = gdn_swiz128_col(t, ld_c_off);
            if (t < clen) {
                const half* w_row = w_wy + (vh_head_base + (t0 + t)) * dk;
                if (w_vec8_ok) {
                    gdn_cp_async_cg_16(&sh_mat0[t][sw_c], w_row + ld_c_off);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int d = ld_c_off + e;
                        sh_mat0[t][sw_c + e] = (d < dk) ? w_row[d] : __float2half_rn(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sh_mat0[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (u_vec8_ok) {
            if (u_r < clen) {
                gdn_cp_async_cg_16(&sh_Uh[u_r][u_c], u_wy + (vh_head_base + (t0 + u_r)) * dv + j_tile_base + u_c);
            } else {
                *reinterpret_cast<uint4*>(&sh_Uh[u_r][u_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < GDN_WY_CHUNK) {
            sh_g[tid] = (tid < clen) ? (g_cumsum[vh_head_base + (t0 + tid)] * GDN_WY_LOG2E) : 0.0f;
        }

        float slice_amax = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            slice_amax = fmaxf(slice_amax, fmaxf(fmaxf(fabsf(s_acc[nt][0]), fabsf(s_acc[nt][1])),
                                                 fmaxf(fabsf(s_acc[nt][2]), fabsf(s_acc[nt][3]))));
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            slice_amax = fmaxf(slice_amax, __shfl_xor_sync(0xFFFFFFFFu, slice_amax, mask));
        }
        float s_sc = 1.0f, s_inv = 0.0f;
        wy_pow2_scale_from_amax(slice_amax, s_sc, s_inv);
        if (tx == 0) sh_s_scale[ty] = s_sc;
        #pragma unroll
        for (int nt = 0; nt < S_NT; ++nt) {
            int c0 = nt * 8 + (t_in_grp << 1);
            *reinterpret_cast<half2*>(&sh_S[s_r0][c0]) = __floats2half2_rn(s_acc[nt][0] * s_inv, s_acc[nt][1] * s_inv);
            *reinterpret_cast<half2*>(&sh_S[s_r1][c0]) = __floats2half2_rn(s_acc[nt][2] * s_inv, s_acc[nt][3] * s_inv);
        }
        if (w_vec8_ok || u_vec8_ok) gdn_cp_async_wait_all();
        __syncthreads();

        float ws[W_NT][4] = {{0}};
        #pragma unroll
        for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
            if (ks >= dk) break;
            const float k_sc = sh_s_scale[ks >> 4];
            uint32_t wa0, wa1, wa2, wa3;
            gdn_ldmatrix_x4(wa0, wa1, wa2, wa3,
                            gdn_smem_u32addr(&sh_mat0[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
            #pragma unroll
            for (int nb = 0; nb < W_NB; ++nb) {
                uint32_t b0, b1, b2, b3;
                gdn_ldmatrix_x4_trans(b0, b1, b2, b3,
                                      gdn_smem_u32addr(&sh_S[ks + b_ld_row_off][n_tile_base + nb * 16 + u_ld_col_off]));
                float t0a = 0.0f, t1a = 0.0f, t2a = 0.0f, t3a = 0.0f;
                gdn_mma_m16n8k16_f32_f16(t0a, t1a, t2a, t3a, wa0, wa1, wa2, wa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                ws[nb*2+0][0] = fmaf(t0a, k_sc, ws[nb*2+0][0]);
                ws[nb*2+0][1] = fmaf(t1a, k_sc, ws[nb*2+0][1]);
                ws[nb*2+0][2] = fmaf(t2a, k_sc, ws[nb*2+0][2]);
                ws[nb*2+0][3] = fmaf(t3a, k_sc, ws[nb*2+0][3]);

                float t0b = 0.0f, t1b = 0.0f, t2b = 0.0f, t3b = 0.0f;
                gdn_mma_m16n8k16_f32_f16(t0b, t1b, t2b, t3b, wa0, wa1, wa2, wa3, b2, b3, 0.0f, 0.0f, 0.0f, 0.0f);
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
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sh_Uh[out_r0][out_c0]));
                    u0 = f2.x - ws[nt][0]; u1 = f2.y - ws[nt][1];
                }
                if (out_r1 < clen) {
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sh_Uh[out_r1][out_c0]));
                    u2 = f2.x - ws[nt][2]; u3 = f2.y - ws[nt][3];
                }
            } else {
                if (out_r0 < clen) {
                    const half* ur0 = u_wy + (vh_head_base + (t0 + out_r0)) * dv;
                    if (out_j0 < dv) u0 = __half2float(ur0[out_j0]) - ws[nt][0];
                    if (out_j1 < dv) u1 = __half2float(ur0[out_j1]) - ws[nt][1];
                }
                if (out_r1 < clen) {
                    const half* ur1 = u_wy + (vh_head_base + (t0 + out_r1)) * dv;
                    if (out_j0 < dv) u2 = __half2float(ur1[out_j0]) - ws[nt][2];
                    if (out_j1 < dv) u3 = __half2float(ur1[out_j1]) - ws[nt][3];
                }
            }
            *reinterpret_cast<half2*>(&sh_Uh[out_r0][out_c0]) = __floats2half2_rn(u0, u1);
            *reinterpret_cast<half2*>(&sh_Uh[out_r1][out_c0]) = __floats2half2_rn(u2, u3);
        }
        __syncthreads();

        const float g_last = sh_g[clen - 1];
        #pragma unroll
        for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
            int sw_c = gdn_swiz128_col(t, ld_c_off);
            if (t < clen) {
                float k_decay = gdn_wy_exp2_approx(fminf(g_last - sh_g[t], 0.0f));
                const half* k_row = k_norm + k_head_base + (int64_t)(t0 + t) * dk;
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
                    *reinterpret_cast<uint4*>(&sh_mat0[t][sw_c]) = out_pkt;
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int d = ld_c_off + e;
                        sh_mat0[t][sw_c + e] = (d < dk)
                            ? __float2half_rn(__half2float(k_row[d]) * k_decay)
                            : __float2half_rn(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sh_mat0[t][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const float chunk_decay = gdn_wy_exp2_approx(fminf(g_last, 0.0f));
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
                                  gdn_smem_u32addr(&sh_mat0[kr][gdn_swiz128_col(kr, ks_ld_col)]));
            #pragma unroll
            for (int nb = 0; nb < S_NB; ++nb) {
                uint32_t ub0, ub1, ub2, ub3;
                gdn_ldmatrix_x4_trans(ub0, ub1, ub2, ub3,
                                      gdn_smem_u32addr(&sh_Uh[ks + b_ld_row_off][nb * 16 + u_ld_col_off]));
                gdn_mma_m16n8k16_f32_f16(s_acc[nb*2+0][0], s_acc[nb*2+0][1], s_acc[nb*2+0][2], s_acc[nb*2+0][3],
                                         ka0, ka1, ka2, ka3, ub0, ub1,
                                         s_acc[nb*2+0][0], s_acc[nb*2+0][1], s_acc[nb*2+0][2], s_acc[nb*2+0][3]);
                gdn_mma_m16n8k16_f32_f16(s_acc[nb*2+1][0], s_acc[nb*2+1][1], s_acc[nb*2+1][2], s_acc[nb*2+1][3],
                                         ka0, ka1, ka2, ka3, ub2, ub3,
                                         s_acc[nb*2+1][0], s_acc[nb*2+1][1], s_acc[nb*2+1][2], s_acc[nb*2+1][3]);
            }
        }
        if (c + 1 < num_chunks) __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < S_NT; ++nt) {
        int j0 = j_tile_base + nt * 8 + (t_in_grp << 1);
        int j1 = j0 + 1;
        if (s_r0 < dk) {
            if (j0 < dv) wy_store_ssm1<SsmT>(ss_head + (int64_t)s_r0 * dv + j0, s_acc[nt][0]);
            if (j1 < dv) wy_store_ssm1<SsmT>(ss_head + (int64_t)s_r0 * dv + j1, s_acc[nt][1]);
        }
        if (s_r1 < dk) {
            if (j0 < dv) wy_store_ssm1<SsmT>(ss_head + (int64_t)s_r1 * dv + j0, s_acc[nt][2]);
            if (j1 < dv) wy_store_ssm1<SsmT>(ss_head + (int64_t)s_r1 * dv + j1, s_acc[nt][3]);
        }
    }
    gdn_pdl_trigger();
}

}  // namespace

es_status_t gdn_launch_proj_replay_wy(
    const half* keep_qkv, const half* keep_a, const half* keep_b,
    const half* conv_hist_init, const half* conv_w, const half* conv_b,
    const float* A_log, const float* dt_bias,
    half* base_conv_state, void* base_ssm_state,
    const int32_t* d_slots, int32_t slot, int32_t keep,
    int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int32_t slots, int32_t layer_idx, int32_t state_is_f16,
    void* scratch_base, cudaStream_t cu_stream)
{
    const int32_t num_chunks = (keep + GDN_WY_CHUNK - 1) / GDN_WY_CHUNK;
    const size_t sz_k  = align256((size_t)num_k_heads * keep * head_k_dim * sizeof(half));
    const size_t sz_vu = align256((size_t)num_v_heads * keep * head_v_dim * sizeof(half));
    const size_t sz_w  = align256((size_t)num_v_heads * keep * head_k_dim * sizeof(half));
    const size_t sz_g  = align256((size_t)num_v_heads * keep * sizeof(float));

    char* base_c = static_cast<char*>(scratch_base);
    half*  d_k_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_k;
    half*  d_vu       = reinterpret_cast<half*>(base_c);  base_c += sz_vu;
    half*  d_w_wy     = reinterpret_cast<half*>(base_c);  base_c += sz_w;
    float* d_g_cumsum = reinterpret_cast<float*>(base_c); base_c += sz_g;
    float* d_beta_out = reinterpret_cast<float*>(base_c);

    dim3 s1_grid((unsigned)num_chunks, (unsigned)(num_k_heads + num_v_heads), 1);
    cudaError_t err1 = gdn_launch_kernel_pdl(
        gdn_proj_replay_wy_prep_kernel, s1_grid, dim3(128, 1, 1), 0, cu_stream,
        keep_qkv, keep_a, keep_b, conv_hist_init, conv_w, conv_b,
        A_log, dt_bias, base_conv_state, d_slots,
        d_k_norm, d_vu, d_g_cumsum, d_beta_out,
        slot, keep, num_chunks,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, slots, layer_idx);
    if (err1 != cudaSuccess) {
        fprintf(stderr, "[es_gdn_proj_replay_v2:wy_prep] launch failed: %s\n", cudaGetErrorString(err1));
        return ES_ERR_CUDA;
    }

    es_status_t st2 = gdn_launch_wy_stage2_factor(
        d_k_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
        d_w_wy, nullptr, nullptr,
        1, keep, num_chunks,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        gf, 1, "es_gdn_proj_replay_v2", cu_stream);
    if (st2 != ES_OK) return st2;

    const int wy_v_tiles = (head_v_dim + GDN_WY_V_TILE - 1) / GDN_WY_V_TILE;
    dim3 s3_grid((unsigned)num_v_heads, (unsigned)wy_v_tiles, 1);
    dim3 s3_block(32, 8, 1);
    cudaError_t err3 = state_is_f16
        ? gdn_launch_kernel_pdl(
              gdn_proj_replay_wy_state_kernel<half>, s3_grid, s3_block, 0, cu_stream,
              d_k_norm, d_vu, d_w_wy, d_g_cumsum,
              (half*)base_ssm_state, d_slots, slot, keep, num_chunks,
              head_k_dim, num_v_heads, head_v_dim, gf, slots, layer_idx)
        : gdn_launch_kernel_pdl(
              gdn_proj_replay_wy_state_kernel<float>, s3_grid, s3_block, 0, cu_stream,
              d_k_norm, d_vu, d_w_wy, d_g_cumsum,
              (float*)base_ssm_state, d_slots, slot, keep, num_chunks,
              head_k_dim, num_v_heads, head_v_dim, gf, slots, layer_idx);
    if (err3 != cudaSuccess) {
        fprintf(stderr, "[es_gdn_proj_replay_v2:wy_state] launch failed: %s\n", cudaGetErrorString(err3));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

