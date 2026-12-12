#include "gdn_common.cuh"
#include <atomic>

namespace {

constexpr int GDN_KH_STEPS       = 32;
constexpr int GDN_KH_V_TILE      = 32;
constexpr int GDN_KH_V_STAGE     = 40;   // covers 32 elems + up to 7-elem alignment prefix
constexpr int GDN_KH_NUM_WARPS   = 8;
constexpr int GDN_KH_V_PER_WARP  = GDN_KH_V_TILE / GDN_KH_NUM_WARPS; // 4 V-cols/warp
constexpr int GDN_KH_K_PER_LANE  = GDN_MAX_D / 32;                   // 4 K-rows/lane -> 16 floats/thread
constexpr int GDN_KH_QK_DONE_CAP = 1024;

__device__ int g_gdn_kh_qk_done[GDN_KH_QK_DONE_CAP];

__device__ __forceinline__ void gdn_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gdn_cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void gdn_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
}

__device__ __forceinline__ void gdn_pow2_scale_from_amax(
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

__device__ __forceinline__ void kh_load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

__device__ __forceinline__ void kh_store_conv4_h2(half* ptr, half2 h0, half2 h1) {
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

__device__ __forceinline__ float kh_conv4_shift_dot_f32(
    half2& c0, half2& c1, half2 w0, half2 w1, half x_new, float bias)
{
    c0 = __halves2half2(__high2half(c0), __low2half(c1));
    c1 = __halves2half2(__high2half(c1), x_new);
    float2 fc0 = __half22float2(c0);
    float2 fc1 = __half22float2(c1);
    float2 fw0 = __half22float2(w0);
    float2 fw1 = __half22float2(w1);
    return ((fc0.x * fw0.x + fc0.y * fw0.y) + (fc1.x * fw1.x + fc1.y * fw1.y)) + bias;
}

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
    gdn_pdl_wait();
    extern __shared__ char smem_raw[];
    GdnWyStage3Smem& sm = *reinterpret_cast<GdnWyStage3Smem*>(smem_raw);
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
            sm.sh_g[tid] = (tid < clen) ? g_cumsum[vh_head_base + (t0 + tid)] : 0.0f;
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
            *reinterpret_cast<half2*>(&sm.sh_S.S[s_r0][c0]) =
                __floats2half2_rn(s_acc[nt][0] * s_inv, s_acc[nt][1] * s_inv);
            *reinterpret_cast<half2*>(&sm.sh_S.S[s_r1][c0]) =
                __floats2half2_rn(s_acc[nt][2] * s_inv, s_acc[nt][3] * s_inv);
        }
        if (use_cp_wq || u_vec8_ok) gdn_cp_async_wait_all();
        __syncthreads();

        // 2a. U_new = U - W @ S_{c-1} (accumulated in FP32 with per-K-slice rescaling).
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
                    uint32_t b0, b1, b2, b3;
                    gdn_ldmatrix_x4_trans(b0, b1, b2, b3,
                                          gdn_smem_u32addr(&sm.sh_S.S[ks + b_ld_row_off][n_tile_base + nb * 16 + u_ld_col_off]));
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

        // 2b. O_inter = exp(g_c) * (Q @ S_{c-1}) in FP32 registers o_acc[W_NT][4].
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
                uint32_t b0, b1, b2, b3;
                gdn_ldmatrix_x4_trans(b0, b1, b2, b3,
                                      gdn_smem_u32addr(&sm.sh_S.S[ks + b_ld_row_off][n_tile_base + nb * 16 + u_ld_col_off]));
                float t0a = 0.0f, t1a = 0.0f, t2a = 0.0f, t3a = 0.0f;
                gdn_mma_m16n8k16_f32_f16(t0a, t1a, t2a, t3a, qa0, qa1, qa2, qa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                o_acc[nb*2+0][0] = fmaf(t0a, k_sc, o_acc[nb*2+0][0]);
                o_acc[nb*2+0][1] = fmaf(t1a, k_sc, o_acc[nb*2+0][1]);
                o_acc[nb*2+0][2] = fmaf(t2a, k_sc, o_acc[nb*2+0][2]);
                o_acc[nb*2+0][3] = fmaf(t3a, k_sc, o_acc[nb*2+0][3]);

                float t0b = 0.0f, t1b = 0.0f, t2b = 0.0f, t3b = 0.0f;
                gdn_mma_m16n8k16_f32_f16(t0b, t1b, t2b, t3b, qa0, qa1, qa2, qa3, b2, b3, 0.0f, 0.0f, 0.0f, 0.0f);
                o_acc[nb*2+1][0] = fmaf(t0b, k_sc, o_acc[nb*2+1][0]);
                o_acc[nb*2+1][1] = fmaf(t1b, k_sc, o_acc[nb*2+1][1]);
                o_acc[nb*2+1][2] = fmaf(t2b, k_sc, o_acc[nb*2+1][2]);
                o_acc[nb*2+1][3] = fmaf(t3b, k_sc, o_acc[nb*2+1][3]);
            }
        }
        float q_dec0 = __expf(fminf(sm.sh_g[out_r0], 0.0f));
        float q_dec1 = __expf(fminf(sm.sh_g[out_r1], 0.0f));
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
                float v00 = (out_r0 < clen && j0 <= out_r0) ? (__expf(fminf(g_r0 - g_j0, 0.0f)) * m0) : 0.0f;
                float v01 = (out_r0 < clen && j1 <= out_r0) ? (__expf(fminf(g_r0 - g_j1, 0.0f)) * m1) : 0.0f;
                float v10 = (out_r1 < clen && j0 <= out_r1) ? (__expf(fminf(g_r1 - g_j0, 0.0f)) * m2) : 0.0f;
                float v11 = (out_r1 < clen && j1 <= out_r1) ? (__expf(fminf(g_r1 - g_j1, 0.0f)) * m3) : 0.0f;
                *reinterpret_cast<half2*>(&sm.sh_S.Mh[out_r0][j0]) = __floats2half2_rn(v00, v01);
                *reinterpret_cast<half2*>(&sm.sh_S.Mh[out_r1][j0]) = __floats2half2_rn(v10, v11);
            }
            __syncthreads();

            #pragma unroll
            for (int t = ld_r_base; t < GDN_WY_CHUNK; t += 16) {
                if (t < clen) {
                    int sw_c = gdn_swiz128_col(t, ld_c_off);
                    float k_decay = __expf(fminf(g_last - sm.sh_g[t], 0.0f));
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
                    float k_decay = __expf(fminf(g_last - sm.sh_g[t], 0.0f));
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
        float chunk_decay = __expf(fminf(g_last, 0.0f));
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
    gdn_pdl_wait();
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
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                int c0 = nt * 8 + (t_in_grp << 1);
                int j0 = j_tile_base + c0;
                int j1 = j0 + 1;
                s_acc[g][nt][0] = (s_r0 < k_dim && j0 < v_dim) ? __half2float(ss_head[(int64_t)s_r0 * v_dim + j0]) : 0.0f;
                s_acc[g][nt][1] = (s_r0 < k_dim && j1 < v_dim) ? __half2float(ss_head[(int64_t)s_r0 * v_dim + j1]) : 0.0f;
                s_acc[g][nt][2] = (s_r1 < k_dim && j0 < v_dim) ? __half2float(ss_head[(int64_t)s_r1 * v_dim + j0]) : 0.0f;
                s_acc[g][nt][3] = (s_r1 < k_dim && j1 < v_dim) ? __half2float(ss_head[(int64_t)s_r1 * v_dim + j1]) : 0.0f;
            }
        } else {
            const float* ss_head = static_cast<const float*>(src_ssm_raw) + ssm_head_off;
            #pragma unroll
            for (int nt = 0; nt < S_NT; ++nt) {
                int c0 = nt * 8 + (t_in_grp << 1);
                int j0 = j_tile_base + c0;
                int j1 = j0 + 1;
                s_acc[g][nt][0] = (s_r0 < k_dim && j0 < v_dim) ? ss_head[(int64_t)s_r0 * v_dim + j0] : 0.0f;
                s_acc[g][nt][1] = (s_r0 < k_dim && j1 < v_dim) ? ss_head[(int64_t)s_r0 * v_dim + j1] : 0.0f;
                s_acc[g][nt][2] = (s_r1 < k_dim && j0 < v_dim) ? ss_head[(int64_t)s_r1 * v_dim + j0] : 0.0f;
                s_acc[g][nt][3] = (s_r1 < k_dim && j1 < v_dim) ? ss_head[(int64_t)s_r1 * v_dim + j1] : 0.0f;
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
                sm.sh_g[tid] = (tid < clen) ? g_cumsum[vh_head_base + (t0 + tid)] : 0.0f;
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
            const float u_dec0 = (out_r0 < clen) ? __expf(fminf(g_last - sm.sh_g[out_r0], 0.0f)) : 0.0f;
            const float u_dec1 = (out_r1 < clen) ? __expf(fminf(g_last - sm.sh_g[out_r1], 0.0f)) : 0.0f;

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
            float q_dec0 = __expf(fminf(sm.sh_g[out_r0], 0.0f));
            float q_dec1 = __expf(fminf(sm.sh_g[out_r1], 0.0f));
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
                    float v00 = (out_r0 < clen && j0 <= out_r0) ? (__expf(fminf(g_r0 - g_j0, 0.0f)) * m0) : 0.0f;
                    float v01 = (out_r0 < clen && j1 <= out_r0) ? (__expf(fminf(g_r0 - g_j1, 0.0f)) * m1) : 0.0f;
                    float v10 = (out_r1 < clen && j0 <= out_r1) ? (__expf(fminf(g_r1 - g_j0, 0.0f)) * m2) : 0.0f;
                    float v11 = (out_r1 < clen && j1 <= out_r1) ? (__expf(fminf(g_r1 - g_j1, 0.0f)) * m3) : 0.0f;
                    *reinterpret_cast<half2*>(&sm.sh_S.Mh[out_r0][j0]) = __floats2half2_rn(v00, v01);
                    *reinterpret_cast<half2*>(&sm.sh_S.Mh[out_r1][j0]) = __floats2half2_rn(v10, v11);
                }
            }
            __syncthreads();

            // 4. Exact FP32 state update: S_c = exp(g_last) * S_{c-1} + K^T @ U_scaled.
            float chunk_decay = __expf(fminf(g_last, 0.0f));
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
                #pragma unroll
                for (int nt = 0; nt < S_NT; ++nt) {
                    int c0 = nt * 8 + (t_in_grp << 1);
                    int j0 = j_tile_base + c0;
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
            } else {
                float* ds_head = static_cast<float*>(dst_ssm_raw) + ssm_head_off;
                #pragma unroll
                for (int nt = 0; nt < S_NT; ++nt) {
                    int c0 = nt * 8 + (t_in_grp << 1);
                    int j0 = j_tile_base + c0;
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
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 1-Wave SM-Scaled K-Head-Aligned Direct Recurrent Prefill Scan:
// grid = (num_k_heads * cpk, bsz, 1), block = (32, 8, 1) = 256 threads.
// Every CTA stays within ONE K-head (kg = blockIdx.x / cpk), splitting
// V_total = gf * head_v_dim evenly across cpk CTAs.
// Double-buffered cp.async staging (STEPS = 32) for Q, K, and V tiles,
// warp-per-V-column pure-register FP32 state s_reg[4][4] (STACK == 0).
// ---------------------------------------------------------------------------
struct GdnKhDirectSmem {
    alignas(16) half sh_q[2][GDN_KH_STEPS][GDN_MAX_D];       // 16,384 B
    alignas(16) half sh_k[2][GDN_KH_STEPS][GDN_MAX_D];       // 16,384 B
    alignas(16) half sh_v[2][GDN_KH_STEPS][GDN_KH_V_STAGE];  //  5,120 B
    alignas(16) half sh_out[GDN_KH_STEPS][GDN_KH_V_TILE];    //  2,048 B
    alignas(16) half2 sh_qk_init[4][GDN_MAX_D];              //  2,048 B
    float sh_qn[GDN_MAX_D];                                   //    512 B
    float sh_kn[GDN_MAX_D];                                   //    512 B
    float sh_vv[GDN_KH_V_TILE];                               //    128 B
    float sh_decay[GDN_MAX_V_HEADS];                          //    256 B
    float sh_beta[GDN_MAX_V_HEADS];                           //    256 B
    float sh_warps[16];                                       //     64 B
    int   sh_is_last;                                         //      4 B
};

template <bool F16_STATE, int WRITE_QK_CONV>
__global__ __launch_bounds__(256, 2)
void gdn_prefill_kh_direct_v2_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const half* src_conv,
    const void* src_ssm_raw,
    half* dst_conv,
    void* dst_ssm_raw,
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,
    int32_t seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int32_t gf, int32_t cpk,
    int64_t conv_per_ls, int64_t ssm_per_ls,
    int32_t slots, int32_t layer_idx)
{
    gdn_pdl_wait();
    __shared__ GdnKhDirectSmem sm;

    const int lane    = threadIdx.x;                  // 0..31
    const int warp_id = threadIdx.y;                  // 0..7
    const int tid     = warp_id * 32 + lane;          // 0..255
    const int kg      = blockIdx.x / cpk;
    const int c_idx   = blockIdx.x - kg * cpk;
    const int b       = blockIdx.y;

    const int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots || kg >= k_heads) {
        gdn_pdl_trigger();
        return;
    }

    if constexpr (WRITE_QK_CONV == 2) {
        if (tid == 0) sm.sh_is_last = 0;
    }

    const int width = 2 * k_heads * k_dim + v_heads * v_dim;
    const int64_t out_row_dim = (int64_t)v_heads * v_dim;
    const int64_t ls = (int64_t)layer_idx * slots + slot;
    const int v_total = gf * v_dim;
    const int v_start = (c_idx * v_total) / cpk;
    const int v_end   = ((c_idx + 1) * v_total) / cpk;

    const int q_base_col = kg * k_dim;
    const int k_base_col = k_heads * k_dim + kg * k_dim;
    const int v_kg_col   = 2 * k_heads * k_dim + kg * v_total;
    const int out_kg_col = kg * v_total;

    const bool qk_active = (tid < k_dim);
    const int qci = q_base_col + tid;
    const int kci = k_base_col + tid;

    half2 wq0 = __float2half2_rn(0.0f), wq1 = __float2half2_rn(0.0f);
    half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
    float bq = 0.0f, bk = 0.0f;

    const half* cs_base = src_conv + ls * conv_per_ls;
    if (qk_active) {
        kh_load_conv4_h2(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
        kh_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) {
            bq = __half2float(conv_b[qci]);
            bk = __half2float(conv_b[kci]);
        }
        half2 cq0_i, cq1_i, ck0_i, ck1_i;
        kh_load_conv4_h2(cs_base + (int64_t)qci * GDN_K, cq0_i, cq1_i);
        kh_load_conv4_h2(cs_base + (int64_t)kci * GDN_K, ck0_i, ck1_i);
        sm.sh_qk_init[0][tid] = cq0_i;
        sm.sh_qk_init[1][tid] = cq1_i;
        sm.sh_qk_init[2][tid] = ck0_i;
        sm.sh_qk_init[3][tid] = ck1_i;
    }

    // Threads 160..160+gf-1 cache per-V-head A_log and dt_bias in registers.
    float neg_exp_a_log = 0.0f;
    float dt_bias_g = 0.0f;
    const int g_tid = tid - 160;
    if (g_tid >= 0 && g_tid < gf) {
        int h_g = kg * gf + g_tid;
        neg_exp_a_log = -expf(A_log[h_g]);
        dt_bias_g = dt_bias[h_g];
    }

    // Ensure every CTA has read src_conv for Q/K before any CTA can become the in-place writer.
    __syncthreads();
    if constexpr (WRITE_QK_CONV == 2) {
        if (tid == 0) {
            int qk_idx = b * k_heads + kg;
            int arrived = atomicAdd(&g_gdn_kh_qk_done[qk_idx], 1) + 1;
            if (arrived == cpk) {
                atomicExch(&g_gdn_kh_qk_done[qk_idx], 0);
                sm.sh_is_last = 1;
            }
        }
        __syncthreads();
    }

    const float q_scale = rsqrtf((float)k_dim);
    const bool qkv_cp_ok = (k_dim == GDN_MAX_D) && ((width & 7) == 0) && (((uintptr_t)qkv & 15u) == 0u);
    const int num_tiles = (seqlen + GDN_KH_STEPS - 1) / GDN_KH_STEPS;

    // Outer strip loop guarantees s_reg[4][4] (16 floats/thread, STACK == 0) for any cpk.
    // For NV=32, NK=16, D=128 on 128/170/188-SM GPUs (cpk >= 8), v_end - v_start <= 32 -> 1 iteration.
    for (int strip_base = v_start; strip_base < v_end; strip_base += GDN_KH_V_TILE) {
        int strip_len = v_end - strip_base;
        if (strip_len > GDN_KH_V_TILE) strip_len = GDN_KH_V_TILE;
        const bool is_last_strip = (strip_base + GDN_KH_V_TILE >= v_end);

        const int v_load_base = strip_base & ~7;
        const int v_load_off  = strip_base - v_load_base; // 0..7
        const int v_load_end  = ((strip_base + strip_len + 7) & ~7);
        const int v_load_vecs = (v_load_end - v_load_base) >> 3; // 1..5 uint4s/step

        // Threads 128..159 own V conv state for this strip.
        const int v_tid = tid - 128;
        const bool v_conv_active = (v_tid >= 0) && (v_tid < strip_len);
        const int cvc = v_kg_col + strip_base + (v_conv_active ? v_tid : 0);
        half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
        half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
        float bv = 0.0f;
        if (v_conv_active) {
            kh_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
            if (conv_b) bv = __half2float(conv_b[cvc]);
            kh_load_conv4_h2(cs_base + (int64_t)cvc * GDN_K, cv0, cv1);
        }

        half2 cq0 = qk_active ? sm.sh_qk_init[0][tid] : __float2half2_rn(0.0f);
        half2 cq1 = qk_active ? sm.sh_qk_init[1][tid] : __float2half2_rn(0.0f);
        half2 ck0 = qk_active ? sm.sh_qk_init[2][tid] : __float2half2_rn(0.0f);
        half2 ck1 = qk_active ? sm.sh_qk_init[3][tid] : __float2half2_rn(0.0f);

        // Each warp owns 4 V-columns in this strip: v_local = warp_id * 4 + c.
        // Each lane holds 4 K-rows: i = lane + m * 32 (exact FP32 registers, STACK == 0).
        float s_reg[GDN_KH_V_PER_WARP][GDN_KH_K_PER_LANE];
        #pragma unroll
        for (int c = 0; c < GDN_KH_V_PER_WARP; ++c) {
            int v_local = warp_id * GDN_KH_V_PER_WARP + c;
            if (v_local < strip_len) {
                int gv = strip_base + v_local;
                int h_loc = gv / v_dim;
                int j = gv - h_loc * v_dim;
                int h = kg * gf + h_loc;
                int64_t head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;
                #pragma unroll
                for (int m = 0; m < GDN_KH_K_PER_LANE; ++m) {
                    int i = lane + m * 32;
                    if (i < k_dim) {
                        if constexpr (F16_STATE) {
                            s_reg[c][m] = __half2float(static_cast<const half*>(src_ssm_raw)[head_off + (int64_t)i * v_dim + j]);
                        } else {
                            s_reg[c][m] = static_cast<const float*>(src_ssm_raw)[head_off + (int64_t)i * v_dim + j];
                        }
                    } else {
                        s_reg[c][m] = 0.0f;
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < GDN_KH_K_PER_LANE; ++m) s_reg[c][m] = 0.0f;
            }
        }

        auto stage_tile = [&](int tile_idx, int buf) {
            const int t_start = tile_idx * GDN_KH_STEPS;
            int t_len = seqlen - t_start;
            if (t_len > GDN_KH_STEPS) t_len = GDN_KH_STEPS;
            if (qkv_cp_ok) {
                // 32 steps x 16 uint4s = 512 -> 2 cp.async per thread for Q and K.
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int idx = tid + p * 256;
                    int s = idx >> 4;
                    int d = (idx & 15) << 3;
                    if (s < t_len) {
                        const half* row = qkv + ((int64_t)b * seqlen + (t_start + s)) * width;
                        gdn_cp_async_cg_16(&sm.sh_q[buf][s][d], row + q_base_col + d);
                        gdn_cp_async_cg_16(&sm.sh_k[buf][s][d], row + k_base_col + d);
                    }
                }
                const int total_v_vecs = t_len * v_load_vecs;
                if (tid < total_v_vecs) {
                    int s = tid / v_load_vecs;
                    int vc = (tid - s * v_load_vecs) << 3;
                    const half* row = qkv + ((int64_t)b * seqlen + (t_start + s)) * width;
                    gdn_cp_async_cg_16(&sm.sh_v[buf][s][vc], row + v_kg_col + v_load_base + vc);
                }
                gdn_cp_async_commit();
            } else {
                for (int s = warp_id; s < t_len; s += 8) {
                    const half* row = qkv + ((int64_t)b * seqlen + (t_start + s)) * width;
                    for (int d = lane; d < k_dim; d += 32) {
                        sm.sh_q[buf][s][d] = row[q_base_col + d];
                        sm.sh_k[buf][s][d] = row[k_base_col + d];
                    }
                    if (lane < strip_len) {
                        sm.sh_v[buf][s][v_load_off + lane] = row[v_kg_col + strip_base + lane];
                    }
                }
            }
        };

        int buf = 0;
        stage_tile(0, 0);

        for (int tile = 0; tile < num_tiles; ++tile) {
            if (tile + 1 < num_tiles) {
                stage_tile(tile + 1, buf ^ 1);
            }
            if (qkv_cp_ok) {
                if (tile + 1 < num_tiles) {
                    gdn_cp_async_wait_group<1>();
                } else {
                    gdn_cp_async_wait_group<0>();
                }
            }
            __syncthreads();

            const int t_start = tile * GDN_KH_STEPS;
            int t_len = seqlen - t_start;
            if (t_len > GDN_KH_STEPS) t_len = GDN_KH_STEPS;

            #pragma unroll 1
            for (int s = 0; s < t_len; ++s) {
                const int64_t tok = (int64_t)b * seqlen + (t_start + s);

                float qv = 0.0f, kv = 0.0f;
                if (qk_active) {
                    qv = silu_f(kh_conv4_shift_dot_f32(cq0, cq1, wq0, wq1, sm.sh_q[buf][s][tid], bq));
                    kv = silu_f(kh_conv4_shift_dot_f32(ck0, ck1, wk0, wk1, sm.sh_k[buf][s][tid], bk));
                }
                float q2 = qv * qv;
                float k2 = kv * kv;
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
                    k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
                }
                if (lane == 0 && warp_id < 4) {
                    sm.sh_warps[warp_id] = q2;
                    sm.sh_warps[4 + warp_id] = k2;
                }

                if (v_conv_active) {
                    half xv = sm.sh_v[buf][s][v_load_off + v_tid];
                    sm.sh_vv[v_tid] = silu_f(kh_conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv));
                }

                if (g_tid >= 0 && g_tid < gf) {
                    int h_g = kg * gf + g_tid;
                    float a_in = __half2float(a_proj[tok * v_heads + h_g]);
                    float b_in = __half2float(b_proj[tok * v_heads + h_g]);
                    float g_val = neg_exp_a_log * softplus_f(a_in + dt_bias_g);
                    sm.sh_decay[g_tid] = expf(g_val);
                    sm.sh_beta[g_tid]  = sigmoid_f(b_in);
                }
                __syncthreads();

                if (qk_active) {
                    float qn = (sm.sh_warps[0] + sm.sh_warps[1]) + (sm.sh_warps[2] + sm.sh_warps[3]);
                    float kn = (sm.sh_warps[4] + sm.sh_warps[5]) + (sm.sh_warps[6] + sm.sh_warps[7]);
                    sm.sh_qn[tid] = (qv * rsqrtf(qn + 1e-6f)) * q_scale;
                    sm.sh_kn[tid] = kv * rsqrtf(kn + 1e-6f);
                }
                __syncthreads();

                // Pure-warp recurrence across 4 V-columns (ZERO __syncthreads inside!).
                #pragma unroll
                for (int c = 0; c < GDN_KH_V_PER_WARP; ++c) {
                    int v_local = warp_id * GDN_KH_V_PER_WARP + c;
                    if (v_local < strip_len) {
                        int gv = strip_base + v_local;
                        int h_loc = gv / v_dim;
                        float decay = sm.sh_decay[h_loc];
                        float beta  = sm.sh_beta[h_loc];
                        float vv    = sm.sh_vv[v_local];

                        float vp = 0.0f;
                        #pragma unroll
                        for (int m = 0; m < GDN_KH_K_PER_LANE; ++m) {
                            int i = lane + m * 32;
                            float ki = (i < k_dim) ? sm.sh_kn[i] : 0.0f;
                            s_reg[c][m] *= decay;
                            vp = fmaf(s_reg[c][m], ki, vp);
                        }
                        #pragma unroll
                        for (int mask = 16; mask > 0; mask >>= 1) {
                            vp += __shfl_xor_sync(0xFFFFFFFFu, vp, mask);
                        }

                        float delta = beta * (vv - vp);
                        float op = 0.0f;
                        #pragma unroll
                        for (int m = 0; m < GDN_KH_K_PER_LANE; ++m) {
                            int i = lane + m * 32;
                            float ki = (i < k_dim) ? sm.sh_kn[i] : 0.0f;
                            float qi = (i < k_dim) ? sm.sh_qn[i] : 0.0f;
                            float sv = fmaf(ki, delta, s_reg[c][m]);
                            s_reg[c][m] = sv;
                            op = fmaf(sv, qi, op);
                        }
                        #pragma unroll
                        for (int mask = 16; mask > 0; mask >>= 1) {
                            op += __shfl_xor_sync(0xFFFFFFFFu, op, mask);
                        }
                        if (lane == 0) {
                            sm.sh_out[s][v_local] = __float2half_rn(op);
                        }
                    }
                }
                __syncthreads();
            }

            // Coalesced FP16 output store for this 32-step tile.
            for (int s = warp_id; s < t_len; s += 8) {
                if (lane < strip_len) {
                    int64_t tok = (int64_t)b * seqlen + (t_start + s);
                    out[tok * out_row_dim + out_kg_col + strip_base + lane] = sm.sh_out[s][lane];
                }
            }
            __syncthreads();
            buf ^= 1;
        }

        // Persist updated SSM state and V conv state for this strip.
        if (dst_ssm_raw) {
            #pragma unroll
            for (int c = 0; c < GDN_KH_V_PER_WARP; ++c) {
                int v_local = warp_id * GDN_KH_V_PER_WARP + c;
                if (v_local < strip_len) {
                    int gv = strip_base + v_local;
                    int h_loc = gv / v_dim;
                    int j = gv - h_loc * v_dim;
                    int h = kg * gf + h_loc;
                    int64_t head_off = ls * ssm_per_ls + (int64_t)h * k_dim * v_dim;
                    #pragma unroll
                    for (int m = 0; m < GDN_KH_K_PER_LANE; ++m) {
                        int i = lane + m * 32;
                        if (i < k_dim) {
                            if constexpr (F16_STATE) {
                                static_cast<half*>(dst_ssm_raw)[head_off + (int64_t)i * v_dim + j] =
                                    __float2half_rn(s_reg[c][m]);
                            } else {
                                static_cast<float*>(dst_ssm_raw)[head_off + (int64_t)i * v_dim + j] =
                                    s_reg[c][m];
                            }
                        }
                    }
                }
            }
        }

        if (dst_conv) {
            half* wdst = dst_conv + ls * conv_per_ls;
            if (v_conv_active) {
                kh_store_conv4_h2(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
            }
            if (is_last_strip && qk_active) {
                if constexpr (WRITE_QK_CONV == 1) {
                    if (c_idx == 0) {
                        kh_store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                        kh_store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
                    }
                } else if constexpr (WRITE_QK_CONV == 2) {
                    if (sm.sh_is_last) {
                        kh_store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                        kh_store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
                    }
                }
            }
        }
        __syncthreads();
    }

    gdn_pdl_trigger();
}

static int gdn_get_sm_count_cached() {
    static std::atomic<int> sm_cache[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    int cached = sm_cache[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
    int sm_count = 128;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_count <= 0) {
        sm_count = 128;
    }
    sm_cache[dev].store(sm_count, std::memory_order_relaxed);
    return sm_count;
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

    constexpr size_t s3_smem = sizeof(GdnWyStage3Smem);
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

    constexpr size_t s3_smem = sizeof(GdnWyStage3Smem);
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

extern "C" es_status_t es_gdn_prefill_kh_direct_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    void* base_conv_state,
    void* base_ssm_state,
    void* stage_conv_state,
    void* stage_ssm_state,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t staged_mode,
    int32_t state_is_f16,
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return ES_ERR_INVALID_ARG;
    }
    const int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    const int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t conv_per_ls = (int64_t)width * GDN_K;
    const int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_state || !stage_conv_state || !stage_ssm_state) {
            return ES_ERR_INVALID_ARG;
        }
        return state_is_f16
            ? gdn_launch_commit_f16state(
                  (half*)base_conv_state, (half*)base_ssm_state,
                  (const half*)stage_conv_state, (const half*)stage_ssm_state,
                  d_slots, bsz, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, cu_stream)
            : gdn_launch_commit_f32(
                  (half*)base_conv_state, (float*)base_ssm_state,
                  (const half*)stage_conv_state, (const float*)stage_ssm_state,
                  d_slots, bsz, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, cu_stream);
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) && (!stage_conv_state || !stage_ssm_state)) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const void* src_ssm  = (staged_mode == 2) ? stage_ssm_state : base_ssm_state;
    half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    void* dst_ssm  = (staged_mode != 0) ? stage_ssm_state : base_ssm_state;

    const int sm_count = gdn_get_sm_count_cached();
    int cpk = sm_count / num_k_heads;
    if (cpk < 3) cpk = 3;
    if (cpk > 32) cpk = 32;
    const int v_total = gf * head_v_dim;
    if (cpk > v_total) cpk = v_total;

    const int qk_mode = (dst_conv == nullptr)
        ? 0
        : ((src_conv != dst_conv)
            ? 1
            : (((int64_t)bsz * num_k_heads <= GDN_KH_QK_DONE_CAP) ? 2 : 0));

    dim3 grid((unsigned)(num_k_heads * cpk), (unsigned)bsz, 1);
    dim3 block(32, 8, 1);
    cudaError_t err = cudaSuccess;

    if (state_is_f16) {
        if (qk_mode == 2) {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<true, 2>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx);
        } else if (qk_mode == 1) {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<true, 1>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx);
        } else {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<true, 0>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx);
        }
    } else {
        if (qk_mode == 2) {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<false, 2>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx);
        } else if (qk_mode == 1) {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<false, 1>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx);
        } else {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<false, 0>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx);
        }
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_prefill_kh_direct_v2] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }

    if (qk_mode == 0 && dst_conv != nullptr && seqlen >= GDN_K) {
        return gdn_launch_all_conv_update(
            (const half*)qkv, dst_conv, d_slots, bsz, seqlen, width,
            conv_per_ls, slots, layer_idx, "es_gdn_prefill_kh_direct_v2", cu_stream);
    }
    return ES_OK;
}
