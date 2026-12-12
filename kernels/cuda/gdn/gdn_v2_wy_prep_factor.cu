#include "gdn_common.cuh"

namespace {

constexpr float GDN_WY_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float gdn_wy_exp2_approx(float x_log2) {
#if defined(__CUDA_ARCH__)
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x_log2));
    return res;
#else
    return exp2f(x_log2);
#endif
}

__global__ void gdn_v2_all_conv_update_kernel(
    const half* __restrict__ qkv,
    half* __restrict__ dst_conv,
    const int32_t* __restrict__ d_slots,
    int32_t seqlen,
    int32_t width,
    int64_t conv_per_ls,
    int32_t slots, int32_t layer_idx)
{
    gdn_pdl_wait();
    int b = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    if (col < width && slot >= 0 && slot < slots) {
        int64_t ls = (int64_t)layer_idx * slots + slot;
        half* wdst = dst_conv + ls * conv_per_ls + (int64_t)col * GDN_K;
        int t_base = seqlen - GDN_K;
        #pragma unroll
        for (int p = 0; p < GDN_K; ++p) {
            int64_t tok = (int64_t)b * seqlen + (t_base + p);
            wdst[p] = qkv[tok * width + col];
        }
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// WY Stage 1 — Parallel Causal Conv1d + SiLU + L2-Norm + Gate/Beta Prep.
// grid = (num_chunks, num_k_heads + num_v_heads, bsz), block = 128 (4 warps).
//   blockIdx.y < num_k_heads: computes q_norm, k_norm for k-head kg.
//   blockIdx.y >= num_k_heads: computes v_act, per-chunk g_cumsum, beta_out
//     for v-head h = blockIdx.y - num_k_heads.
// src_conv is read-only here; gdn_v2_all_conv_update_kernel persists dst_conv.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void gdn_v2_wy_stage1_prep_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const half* __restrict__ src_conv,
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ q_norm,        // [bsz, k_heads, seg_len, k_dim] FP16
    half* __restrict__ k_norm,        // [bsz, k_heads, seg_len, k_dim] FP16
    half* __restrict__ v_act,         // [bsz, v_heads, seg_len, v_dim] FP16
    float* __restrict__ g_cumsum,     // [bsz, v_heads, seg_len] FP32
    float* __restrict__ beta_out,     // [bsz, v_heads, seg_len] FP32
    int32_t tok_offset,
    int32_t seg_len,
    int32_t total_seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int64_t conv_per_ls,
    int32_t slots, int32_t layer_idx)
{
    gdn_pdl_wait();
    __shared__ float sh_q2[2][4];
    __shared__ float sh_k2[2][4];
    __shared__ float sh_g_w0;

    int c = blockIdx.x;
    int by = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;

    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    int t0 = c * GDN_WY_CHUNK;
    int clen = seg_len - t0;
    if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

    int width = 2 * k_heads * k_dim + v_heads * v_dim;
    int64_t ls = (int64_t)layer_idx * slots + slot;
    const half* cs = src_conv + ls * conv_per_ls;

    if (by < k_heads) {
        int kg = by;
        int lane = tid & 31;
        int warp_id = tid >> 5;
        bool active = (tid < k_dim);

        int qci = q_col(kg, tid, k_heads, k_dim);
        int kci = k_col(kg, tid, k_heads, k_dim);

        float cq[GDN_K] = {0, 0, 0, 0};
        float ck[GDN_K] = {0, 0, 0, 0};
        float wq[GDN_K] = {1, 0, 0, 0};
        float wk[GDN_K] = {1, 0, 0, 0};
        float bq = 0.0f, bk = 0.0f;

        if (active) {
            const half* qwr = conv_w + (int64_t)qci * GDN_K;
            const half* kwr = conv_w + (int64_t)kci * GDN_K;
            if ((((uintptr_t)qwr | (uintptr_t)kwr) & 7u) == 0u) {
                uint2 qw = *reinterpret_cast<const uint2*>(qwr);
                uint2 kw = *reinterpret_cast<const uint2*>(kwr);
                float2 qf0 = __half22float2(*reinterpret_cast<const half2*>(&qw.x));
                float2 qf1 = __half22float2(*reinterpret_cast<const half2*>(&qw.y));
                float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&kw.x));
                float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&kw.y));
                wq[0] = qf0.x; wq[1] = qf0.y; wq[2] = qf1.x; wq[3] = qf1.y;
                wk[0] = kf0.x; wk[1] = kf0.y; wk[2] = kf1.x; wk[3] = kf1.y;
            } else {
                #pragma unroll
                for (int p = 0; p < GDN_K; ++p) {
                    wq[p] = __half2float(qwr[p]);
                    wk[p] = __half2float(kwr[p]);
                }
            }
            if (conv_b) {
                bq = __half2float(conv_b[qci]);
                bk = __half2float(conv_b[kci]);
            }
            #pragma unroll
            for (int p = 1; p < GDN_K; ++p) {
                int src_t = (tok_offset + t0) + p - GDN_K;
                if (src_t < 0) {
                    cq[p] = __half2float(cs[(int64_t)qci * GDN_K + (GDN_K + src_t)]);
                    ck[p] = __half2float(cs[(int64_t)kci * GDN_K + (GDN_K + src_t)]);
                } else {
                    int64_t tok = (int64_t)b * total_seqlen + src_t;
                    cq[p] = __half2float(qkv[tok * width + qci]);
                    ck[p] = __half2float(qkv[tok * width + kci]);
                }
            }
        }

        float q_scale = rsqrtf((float)k_dim);
        int64_t qk_base = (((int64_t)b * k_heads + kg) * seg_len + t0) * k_dim;
        bool vec2_store = ((k_dim & 1) == 0) && (((uintptr_t)q_norm & 3u) == 0u) && (((uintptr_t)k_norm & 3u) == 0u);

        for (int u = 0; u < clen; ++u) {
            float qv = 0.0f, kv = 0.0f;
            if (active) {
                int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + u);
                const half* row = qkv + tok * width;
                cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = cq[3]; cq[3] = __half2float(row[qci]);
                ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ck[3]; ck[3] = __half2float(row[kci]);
                qv = silu_f(((cq[0]*wq[0] + cq[1]*wq[1]) + (cq[2]*wq[2] + cq[3]*wq[3])) + bq);
                kv = silu_f(((ck[0]*wk[0] + ck[1]*wk[1]) + (ck[2]*wk[2] + ck[3]*wk[3])) + bk);
            }

            float q2 = qv * qv;
            float k2 = kv * kv;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            }
            int buf = u & 1;
            if (lane == 0) {
                sh_q2[buf][warp_id] = q2;
                sh_k2[buf][warp_id] = k2;
            }
            __syncthreads();

            float q_out = 0.0f, k_out = 0.0f;
            if (active) {
                float qn = (sh_q2[buf][0] + sh_q2[buf][1]) + (sh_q2[buf][2] + sh_q2[buf][3]);
                float kn = (sh_k2[buf][0] + sh_k2[buf][1]) + (sh_k2[buf][2] + sh_k2[buf][3]);
                q_out = (qv * rsqrtf(qn + 1e-6f)) * q_scale;
                k_out = kv * rsqrtf(kn + 1e-6f);
            }
            if (vec2_store) {
                float q_hi = __shfl_down_sync(0xFFFFFFFFu, q_out, 1);
                float k_hi = __shfl_down_sync(0xFFFFFFFFu, k_out, 1);
                if (active && ((tid & 1) == 0)) {
                    int64_t dst_off = qk_base + (int64_t)u * k_dim + tid;
                    *reinterpret_cast<half2*>(q_norm + dst_off) = __floats2half2_rn(q_out, q_hi);
                    *reinterpret_cast<half2*>(k_norm + dst_off) = __floats2half2_rn(k_out, k_hi);
                }
            } else if (active) {
                int64_t dst_off = qk_base + (int64_t)u * k_dim + tid;
                q_norm[dst_off] = __float2half_rn(q_out);
                k_norm[dst_off] = __float2half_rn(k_out);
            }
        }
        gdn_pdl_trigger();
        return;
    }

    // V-head CTA: compute 64-wide g_cumsum + beta_out (warps 0..1) and v_act FP16 (all threads).
    int h = by - k_heads;
    float g_val = 0.0f;
    float b_val = 0.0f;
    if (tid < GDN_WY_CHUNK) {
        if (tid < clen) {
            int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + tid);
            float a_in = __half2float(a_proj[tok * v_heads + h]);
            float b_in = __half2float(b_proj[tok * v_heads + h]);
            g_val = -gdn_wy_exp2_approx(A_log[h] * GDN_WY_LOG2E) * softplus_f(a_in + dt_bias[h]);
            b_val = sigmoid_f(b_in);
        }
        int lane = tid & 31;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFu, g_val, offset);
            if (lane >= offset) g_val += prev;
        }
        if (tid == 31) sh_g_w0 = g_val;
    }
    __syncthreads();
    if (tid < clen) {
        if (tid >= 32) g_val += sh_g_w0;
        int64_t bh_t = ((int64_t)b * v_heads + h) * seg_len + (t0 + tid);
        g_cumsum[bh_t] = g_val;
        beta_out[bh_t] = b_val;
    }

    bool v_active = (tid < v_dim);
    int cvc = v_active ? v_col(h, tid, k_heads, k_dim, v_dim) : 0;
    float cv[GDN_K] = {0, 0, 0, 0};
    float wv[GDN_K] = {1, 0, 0, 0};
    float bv = 0.0f;

    if (v_active) {
        const half* wr = conv_w + (int64_t)cvc * GDN_K;
        #pragma unroll
        for (int p = 0; p < GDN_K; ++p) wv[p] = __half2float(wr[p]);
        if (conv_b) bv = __half2float(conv_b[cvc]);

        #pragma unroll
        for (int p = 1; p < GDN_K; ++p) {
            int src_t = (tok_offset + t0) + p - GDN_K;
            if (src_t < 0) {
                cv[p] = __half2float(cs[(int64_t)cvc * GDN_K + (GDN_K + src_t)]);
            } else {
                int64_t tok = (int64_t)b * total_seqlen + src_t;
                cv[p] = __half2float(qkv[tok * width + cvc]);
            }
        }
    }

    int64_t v_base = (((int64_t)b * v_heads + h) * seg_len + t0) * v_dim;
    bool vec2_v = ((v_dim & 1) == 0) && (((uintptr_t)v_act & 3u) == 0u);
    for (int u = 0; u < clen; ++u) {
        float vv = 0.0f;
        if (v_active) {
            int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + u);
            cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = cv[3]; cv[3] = __half2float(qkv[tok * width + cvc]);
            vv = silu_f(((cv[0]*wv[0] + cv[1]*wv[1]) + (cv[2]*wv[2] + cv[3]*wv[3])) + bv);
        }
        if (vec2_v) {
            float vv_hi = __shfl_down_sync(0xFFFFFFFFu, vv, 1);
            if (v_active && ((tid & 1) == 0)) {
                *reinterpret_cast<half2*>(v_act + v_base + (int64_t)u * v_dim + tid) =
                    __floats2half2_rn(vv, vv_hi);
            }
        } else if (v_active) {
            v_act[v_base + (int64_t)u * v_dim + tid] = __float2half_rn(vv);
        }
    }
    gdn_pdl_trigger();
}

__global__ __launch_bounds__(256, 2)
void gdn_v2_wy_stage2_factor_kernel(
    const half* __restrict__ q_norm,      // [bsz, k_heads, seg_len, k_dim] FP16
    const half* __restrict__ k_norm,      // [bsz, k_heads, seg_len, k_dim] FP16
    half* __restrict__ v_u_inout,         // in: v_act, out: u_wy [bsz, v_heads, seg_len, v_dim] FP16
    const float* __restrict__ g_cumsum,   // [bsz, v_heads, seg_len] FP32
    const float* __restrict__ beta_in,    // [bsz, v_heads, seg_len] FP32
    half* __restrict__ w_wy,              // [bsz, v_heads, seg_len, k_dim] FP16
    half* __restrict__ m_qk,              // [bsz, v_heads, num_chunks, 64, 64] FP16 (nullable: Stage 3 computes on-the-fly)
    const int32_t* __restrict__ d_slots,
    int32_t seg_len,
    int32_t num_chunks,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int32_t group_factor,
    int32_t slots)
{
    gdn_pdl_wait();
    extern __shared__ char smem_raw[];
    GdnWyStage2Smem& sm = *reinterpret_cast<GdnWyStage2Smem*>(smem_raw);

    int c = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_grp = lane & 3;

    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    int kg = h / group_factor;
    int t0 = c * GDN_WY_CHUNK;
    int clen = seg_len - t0;
    if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

    // Async-load K_c [64, k_dim] into XOR-swizzled sm.sh_KV while loading sh_g/sh_beta/sh_beta_eg.
    int64_t qk_base = (((int64_t)b * k_heads + kg) * seg_len + t0) * k_dim;
    const bool k_vec8_ok = (k_dim == GDN_MAX_D) && (((uintptr_t)k_norm & 15u) == 0u);
    {
        int r_base = tid >> 4;        // 0..15
        int c_off = (tid & 15) << 3;  // 0, 8, ..., 120
        #pragma unroll
        for (int u = r_base; u < GDN_WY_CHUNK; u += 16) {
            int sw_c = gdn_swiz128_col(u, c_off);
            if (u < clen) {
                const half* k_row = k_norm + qk_base + (int64_t)u * k_dim;
                if (k_vec8_ok) {
                    gdn_cp_async_cg_16(&sm.sh_KV[u][sw_c], k_row + c_off);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int d = c_off + e;
                        sm.sh_KV[u][sw_c + e] = (d < k_dim) ? k_row[d] : __float2half_rn(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sh_KV[u][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    int64_t bh_g_base = ((int64_t)b * v_heads + h) * seg_len + t0;
    if (tid < GDN_WY_CHUNK) {
        if (tid < clen) {
            float gv = g_cumsum[bh_g_base + tid] * GDN_WY_LOG2E;
            float bv = beta_in[bh_g_base + tid];
            sm.sh_g[tid] = gv;
            sm.sh_beta[tid] = bv;
            sm.sh_beta_eg[tid] = bv * gdn_wy_exp2_approx(fminf(gv, 0.0f));
        } else {
            sm.sh_g[tid] = 0.0f;
            sm.sh_beta[tid] = 0.0f;
            sm.sh_beta_eg[tid] = 0.0f;
        }
    }
    if (k_vec8_ok) gdn_cp_async_wait_all();
    __syncthreads();

    // Phase 1: Strictly lower-triangular A[i][j] = beta[i] * exp(g[i] - g[j]) * (k[i] . k[j])
    // via Tensor Core K[64, 128] @ K^T[128, 64] (4x2 warp grid, 4 m16n8 tiles per warp).
    const int warp_m = warp_id >> 1;    // 0..3
    const int warp_n = warp_id & 1;     // 0..1
    const int m_tile = warp_m * 16;
    const int n_warp_c = warp_n * 32;
    const int a_ld_row = m_tile + (lane & 15);
    const int a_ld_col_off = (lane >> 4) * 8;
    const int b_ld_col_off = ((lane >> 3) & 1) * 8;
    const int r0_p1 = m_tile + group_id;
    const int r1_p1 = r0_p1 + 8;
    const float beta_r0 = sm.sh_beta[r0_p1];
    const float beta_r1 = sm.sh_beta[r1_p1];
    const float g_r0 = sm.sh_g[r0_p1];
    const float g_r1 = sm.sh_g[r1_p1];

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int n_tile = n_warp_c + nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (n_tile < m_tile + 16) {
            int b_ld_row = n_tile + (lane & 7);
            #pragma unroll
            for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                if (ks >= k_dim) break;
                uint32_t a0, a1, a2, a3, b0, b1;
                gdn_ldmatrix_x4(a0, a1, a2, a3,
                                gdn_smem_u32addr(&sm.sh_KV[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                gdn_ldmatrix_x2(b0, b1,
                                gdn_smem_u32addr(&sm.sh_KV[b_ld_row][gdn_swiz128_col(b_ld_row, ks + b_ld_col_off)]));
                gdn_mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
        }
        int j0 = n_tile + (t_in_grp << 1);
        int j1 = j0 + 1;
        float g_j0 = sm.sh_g[j0];
        float g_j1 = sm.sh_g[j1];
        sm.sh_aux.A[r0_p1][gdn_swiz64f_col(r0_p1, j0)] = (r0_p1 < clen && j0 < r0_p1) ? (beta_r0 * gdn_wy_exp2_approx(fminf(g_r0 - g_j0, 0.0f)) * c0) : 0.0f;
        sm.sh_aux.A[r0_p1][gdn_swiz64f_col(r0_p1, j1)] = (r0_p1 < clen && j1 < r0_p1) ? (beta_r0 * gdn_wy_exp2_approx(fminf(g_r0 - g_j1, 0.0f)) * c1) : 0.0f;
        sm.sh_aux.A[r1_p1][gdn_swiz64f_col(r1_p1, j0)] = (r1_p1 < clen && j0 < r1_p1) ? (beta_r1 * gdn_wy_exp2_approx(fminf(g_r1 - g_j0, 0.0f)) * c2) : 0.0f;
        sm.sh_aux.A[r1_p1][gdn_swiz64f_col(r1_p1, j1)] = (r1_p1 < clen && j1 < r1_p1) ? (beta_r1 * gdn_wy_exp2_approx(fminf(g_r1 - g_j1, 0.0f)) * c3) : 0.0f;
    }

    // Initialize T = I while syncing A.
    for (int idx = tid; idx < GDN_WY_CHUNK * GDN_WY_CHUNK; idx += 256) {
        int r = idx >> 6;
        int col = idx & 63;
        sm.sh_T[r][gdn_swiz64f_col(r, col)] = (r == col) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Phase 2: Exact 64x64 FP32 lower-triangular inversion T = (I + A)^{-1}.
    // Step 2a: Warps 0..3 invert the four 16x16 diagonal blocks in parallel.
    if (warp_id < 4) {
        int blk_off = warp_id * 16;
        int j = lane;
        for (int r = 1; r < 16; ++r) {
            if (j < r) {
                float sum = 0.0f;
                int row_r = blk_off + r;
                int col_j = blk_off + j;
                for (int m = j; m < r; ++m) {
                    int row_m = blk_off + m;
                    sum = fmaf(sm.sh_aux.A[row_r][gdn_swiz64f_col(row_r, row_m)],
                               sm.sh_T[row_m][gdn_swiz64f_col(row_m, col_j)], sum);
                }
                sm.sh_T[row_r][gdn_swiz64f_col(row_r, col_j)] = -sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Step 2b: Off-diagonal 16x16 blocks T_10 = -T_11 * A_10 * T_00 and T_32 = -T_33 * A_32 * T_22.
    {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int off = (idx >> 8) * 32;
            int r = (idx >> 4) & 15;
            int col = idx & 15;
            int row_r = off + 16 + r;
            int col_c = off + col;
            float b_val = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m >= col) {
                    int row_m = off + m;
                    b_val = fmaf(sm.sh_aux.A[row_r][gdn_swiz64f_col(row_r, row_m)],
                                 sm.sh_T[row_m][gdn_swiz64f_col(row_m, col_c)], b_val);
                }
            }
            sm.sh_T[row_r][gdn_swiz64f_col(row_r, col_c)] = b_val;
        }
    }
    __syncthreads();
    {
        float tv[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int off = (idx >> 8) * 32;
            int r = (idx >> 4) & 15;
            int col = idx & 15;
            int row_r = off + 16 + r;
            int col_c = off + col;
            float t_val = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m <= r) {
                    int row_m = off + 16 + m;
                    t_val = fmaf(sm.sh_T[row_r][gdn_swiz64f_col(row_r, row_m)],
                                 sm.sh_T[row_m][gdn_swiz64f_col(row_m, col_c)], t_val);
                }
            }
            tv[p] = -t_val;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int off = (idx >> 8) * 32;
            int r = (idx >> 4) & 15;
            int col = idx & 15;
            int row_r = off + 16 + r;
            int col_c = off + col;
            sm.sh_T[row_r][gdn_swiz64f_col(row_r, col_c)] = tv[p];
        }
    }
    __syncthreads();

    // Step 2c: Off-diagonal 32x32 quadrant T_bot_top = -T_bot * A_bot_top * T_top.
    {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int r = idx >> 5;
            int col = idx & 31;
            int row_r = 32 + r;
            float b_val = 0.0f;
            for (int m = col; m < 32; ++m) {
                b_val = fmaf(sm.sh_aux.A[row_r][gdn_swiz64f_col(row_r, m)],
                             sm.sh_T[m][gdn_swiz64f_col(m, col)], b_val);
            }
            sm.sh_T[row_r][gdn_swiz64f_col(row_r, col)] = b_val;
        }
    }
    __syncthreads();
    {
        float tv[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int r = idx >> 5;
            int col = idx & 31;
            int row_r = 32 + r;
            float t_val = 0.0f;
            for (int m = 0; m <= r; ++m) {
                int row_m = 32 + m;
                t_val = fmaf(sm.sh_T[row_r][gdn_swiz64f_col(row_r, row_m)],
                             sm.sh_T[row_m][gdn_swiz64f_col(row_m, col)], t_val);
            }
            tv[p] = -t_val;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int r = idx >> 5;
            int col = idx & 31;
            int row_r = 32 + r;
            sm.sh_T[row_r][gdn_swiz64f_col(row_r, col)] = tv[p];
        }
    }
    __syncthreads();

    // Phase 3: Prepare T_w[i, j] = T[i, j] * beta[j] * exp(g[j]) in sm.sh_aux.Th
    // and compute W[64, k_dim] = T_w @ K via Tensor Cores.
    for (int idx = tid; idx < GDN_WY_CHUNK * GDN_WY_CHUNK; idx += 256) {
        int r = idx >> 6;
        int col = idx & 63;
        float tw = (r < clen && col <= r) ? (sm.sh_T[r][gdn_swiz64f_col(r, col)] * sm.sh_beta_eg[col]) : 0.0f;
        sm.sh_aux.Th[r][col] = __float2half_rn(tw);
    }
    __syncthreads();

    const int n_warp_d = warp_n * 64;
    const int kv_ld_row_off = lane & 15;
    const int kv_ld_col_off = (lane >> 4) * 8;
    int64_t w_base = (((int64_t)b * v_heads + h) * seg_len + t0) * k_dim;
    const bool w_vec2_ok = ((k_dim & 1) == 0) && (((uintptr_t)w_wy & 3u) == 0u);
    if (m_tile < clen && n_warp_d < k_dim) {
        int r0 = m_tile + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int n_off = 0; n_off < 64; n_off += 16) {
            int col_base = n_warp_d + n_off;
            if (col_base >= k_dim) break;
            float w0_0 = 0.0f, w1_0 = 0.0f, w2_0 = 0.0f, w3_0 = 0.0f;
            float w0_1 = 0.0f, w1_1 = 0.0f, w2_1 = 0.0f, w3_1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < GDN_WY_CHUNK; ks += 16) {
                if (ks > m_tile || ks >= clen) break;
                uint32_t ta0, ta1, ta2, ta3, kb0, kb1, kb2, kb3;
                gdn_ldmatrix_x4(ta0, ta1, ta2, ta3,
                                gdn_smem_u32addr(&sm.sh_aux.Th[a_ld_row][ks + a_ld_col_off]));
                int kvr = ks + kv_ld_row_off;
                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3,
                                      gdn_smem_u32addr(&sm.sh_KV[kvr][gdn_swiz128_col(kvr, col_base + kv_ld_col_off)]));
                gdn_mma_m16n8k16_f32_f16(w0_0, w1_0, w2_0, w3_0, ta0, ta1, ta2, ta3, kb0, kb1, w0_0, w1_0, w2_0, w3_0);
                gdn_mma_m16n8k16_f32_f16(w0_1, w1_1, w2_1, w3_1, ta0, ta1, ta2, ta3, kb2, kb3, w0_1, w1_1, w2_1, w3_1);
            }
            int d0 = col_base + (t_in_grp << 1);
            int d2 = d0 + 8;
            if (r0 < clen) {
                half* wr0 = w_wy + w_base + (int64_t)r0 * k_dim;
                if (w_vec2_ok && d2 + 1 < k_dim) {
                    *reinterpret_cast<half2*>(wr0 + d0) = __floats2half2_rn(w0_0, w1_0);
                    *reinterpret_cast<half2*>(wr0 + d2) = __floats2half2_rn(w0_1, w1_1);
                } else {
                    if (d0 < k_dim) wr0[d0] = __float2half_rn(w0_0);
                    if (d0 + 1 < k_dim) wr0[d0 + 1] = __float2half_rn(w1_0);
                    if (d2 < k_dim) wr0[d2] = __float2half_rn(w0_1);
                    if (d2 + 1 < k_dim) wr0[d2 + 1] = __float2half_rn(w1_1);
                }
            }
            if (r1 < clen) {
                half* wr1 = w_wy + w_base + (int64_t)r1 * k_dim;
                if (w_vec2_ok && d2 + 1 < k_dim) {
                    *reinterpret_cast<half2*>(wr1 + d0) = __floats2half2_rn(w2_0, w3_0);
                    *reinterpret_cast<half2*>(wr1 + d2) = __floats2half2_rn(w2_1, w3_1);
                } else {
                    if (d0 < k_dim) wr1[d0] = __float2half_rn(w2_0);
                    if (d0 + 1 < k_dim) wr1[d0 + 1] = __float2half_rn(w3_0);
                    if (d2 < k_dim) wr1[d2] = __float2half_rn(w2_1);
                    if (d2 + 1 < k_dim) wr1[d2 + 1] = __float2half_rn(w3_1);
                }
            }
        }
    }
    __syncthreads();

    // Phase 4: Only compute M_qk[64, 64] into DRAM if m_qk != nullptr (Stage 3 computes it on-the-fly otherwise).
    if (m_qk != nullptr) {
        const bool q_vec8_ok = (k_dim == GDN_MAX_D) && (((uintptr_t)q_norm & 15u) == 0u);
        {
            int r_base = tid >> 4;
            int c_off = (tid & 15) << 3;
            #pragma unroll
            for (int u = r_base; u < GDN_WY_CHUNK; u += 16) {
                int sw_c = gdn_swiz128_col(u, c_off);
                if (u < clen) {
                    const half* q_row = q_norm + qk_base + (int64_t)u * k_dim;
                    if (q_vec8_ok) {
                        gdn_cp_async_cg_16(&sm.sh_aux.Q[u][sw_c], q_row + c_off);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            int d = c_off + e;
                            sm.sh_aux.Q[u][sw_c + e] = (d < k_dim) ? q_row[d] : __float2half_rn(0.0f);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.sh_aux.Q[u][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (q_vec8_ok) gdn_cp_async_wait_all();
        __syncthreads();

        int64_t m_base = (((int64_t)b * v_heads + h) * num_chunks + c) * (GDN_WY_CHUNK * GDN_WY_CHUNK);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int n_tile = n_warp_c + nt * 8;
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            if (n_tile < m_tile + 16) {
                int b_ld_row = n_tile + (lane & 7);
                #pragma unroll
                for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                    if (ks >= k_dim) break;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    gdn_ldmatrix_x4(a0, a1, a2, a3,
                                    gdn_smem_u32addr(&sm.sh_aux.Q[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                    gdn_ldmatrix_x2(b0, b1,
                                    gdn_smem_u32addr(&sm.sh_KV[b_ld_row][gdn_swiz128_col(b_ld_row, ks + b_ld_col_off)]));
                    gdn_mma_m16n8k16_f32_f16(m0, m1, m2, m3, a0, a1, a2, a3, b0, b1, m0, m1, m2, m3);
                }
            }
            int j0 = n_tile + (t_in_grp << 1);
            int j1 = j0 + 1;
            float g_j0 = sm.sh_g[j0];
            float g_j1 = sm.sh_g[j1];
            float v00 = (r0_p1 < clen && j0 <= r0_p1) ? (gdn_wy_exp2_approx(fminf(g_r0 - g_j0, 0.0f)) * m0) : 0.0f;
            float v01 = (r0_p1 < clen && j1 <= r0_p1) ? (gdn_wy_exp2_approx(fminf(g_r0 - g_j1, 0.0f)) * m1) : 0.0f;
            float v10 = (r1_p1 < clen && j0 <= r1_p1) ? (gdn_wy_exp2_approx(fminf(g_r1 - g_j0, 0.0f)) * m2) : 0.0f;
            float v11 = (r1_p1 < clen && j1 <= r1_p1) ? (gdn_wy_exp2_approx(fminf(g_r1 - g_j1, 0.0f)) * m3) : 0.0f;
            *reinterpret_cast<half2*>(m_qk + m_base + r0_p1 * GDN_WY_CHUNK + j0) = __floats2half2_rn(v00, v01);
            *reinterpret_cast<half2*>(m_qk + m_base + r1_p1 * GDN_WY_CHUNK + j0) = __floats2half2_rn(v10, v11);
        }
        __syncthreads();
    }

    // Phase 5: Load T into sm.sh_aux.Th and (beta * V_c) into XOR-swizzled sm.sh_KV (uint4), then U = T @ (beta * V_c).
    for (int idx = tid; idx < GDN_WY_CHUNK * GDN_WY_CHUNK; idx += 256) {
        int r = idx >> 6;
        int col = idx & 63;
        float t_val = (r < clen && col <= r) ? sm.sh_T[r][gdn_swiz64f_col(r, col)] : 0.0f;
        sm.sh_aux.Th[r][col] = __float2half_rn(t_val);
    }
    int64_t v_base = (((int64_t)b * v_heads + h) * seg_len + t0) * v_dim;
    const bool v_vec8_ok = (v_dim == GDN_MAX_D) && (((uintptr_t)v_u_inout & 15u) == 0u);
    {
        int r_base = tid >> 4;
        int c_off = (tid & 15) << 3;
        #pragma unroll
        for (int u = r_base; u < GDN_WY_CHUNK; u += 16) {
            int sw_c = gdn_swiz128_col(u, c_off);
            if (u < clen) {
                const half* v_row = v_u_inout + v_base + (int64_t)u * v_dim;
                float bu = sm.sh_beta[u];
                if (v_vec8_ok) {
                    uint4 pkt = *reinterpret_cast<const uint4*>(v_row + c_off);
                    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&pkt.z));
                    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&pkt.w));
                    half2 h0 = __floats2half2_rn(f0.x * bu, f0.y * bu);
                    half2 h1 = __floats2half2_rn(f1.x * bu, f1.y * bu);
                    half2 h2 = __floats2half2_rn(f2.x * bu, f2.y * bu);
                    half2 h3 = __floats2half2_rn(f3.x * bu, f3.y * bu);
                    uint4 out_pkt;
                    out_pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
                    out_pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
                    out_pkt.z = *reinterpret_cast<const uint32_t*>(&h2);
                    out_pkt.w = *reinterpret_cast<const uint32_t*>(&h3);
                    *reinterpret_cast<uint4*>(&sm.sh_KV[u][sw_c]) = out_pkt;
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int d = c_off + e;
                        sm.sh_KV[u][sw_c + e] = (d < v_dim)
                            ? __float2half_rn(__half2float(v_row[d]) * bu)
                            : __float2half_rn(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sh_KV[u][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    const bool u_vec2_ok = ((v_dim & 1) == 0) && (((uintptr_t)v_u_inout & 3u) == 0u);
    if (m_tile < clen && n_warp_d < v_dim) {
        int r0 = m_tile + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int n_off = 0; n_off < 64; n_off += 16) {
            int col_base = n_warp_d + n_off;
            if (col_base >= v_dim) break;
            float u0_0 = 0.0f, u1_0 = 0.0f, u2_0 = 0.0f, u3_0 = 0.0f;
            float u0_1 = 0.0f, u1_1 = 0.0f, u2_1 = 0.0f, u3_1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < GDN_WY_CHUNK; ks += 16) {
                if (ks > m_tile || ks >= clen) break;
                uint32_t ta0, ta1, ta2, ta3, vb0, vb1, vb2, vb3;
                gdn_ldmatrix_x4(ta0, ta1, ta2, ta3,
                                gdn_smem_u32addr(&sm.sh_aux.Th[a_ld_row][ks + a_ld_col_off]));
                int kvr = ks + kv_ld_row_off;
                gdn_ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
                                      gdn_smem_u32addr(&sm.sh_KV[kvr][gdn_swiz128_col(kvr, col_base + kv_ld_col_off)]));
                gdn_mma_m16n8k16_f32_f16(u0_0, u1_0, u2_0, u3_0, ta0, ta1, ta2, ta3, vb0, vb1, u0_0, u1_0, u2_0, u3_0);
                gdn_mma_m16n8k16_f32_f16(u0_1, u1_1, u2_1, u3_1, ta0, ta1, ta2, ta3, vb2, vb3, u0_1, u1_1, u2_1, u3_1);
            }
            int d0 = col_base + (t_in_grp << 1);
            int d2 = d0 + 8;
            if (r0 < clen) {
                half* ur0 = v_u_inout + v_base + (int64_t)r0 * v_dim;
                if (u_vec2_ok && d2 + 1 < v_dim) {
                    *reinterpret_cast<half2*>(ur0 + d0) = __floats2half2_rn(u0_0, u1_0);
                    *reinterpret_cast<half2*>(ur0 + d2) = __floats2half2_rn(u0_1, u1_1);
                } else {
                    if (d0 < v_dim) ur0[d0] = __float2half_rn(u0_0);
                    if (d0 + 1 < v_dim) ur0[d0 + 1] = __float2half_rn(u1_0);
                    if (d2 < v_dim) ur0[d2] = __float2half_rn(u0_1);
                    if (d2 + 1 < v_dim) ur0[d2 + 1] = __float2half_rn(u1_1);
                }
            }
            if (r1 < clen) {
                half* ur1 = v_u_inout + v_base + (int64_t)r1 * v_dim;
                if (u_vec2_ok && d2 + 1 < v_dim) {
                    *reinterpret_cast<half2*>(ur1 + d0) = __floats2half2_rn(u2_0, u3_0);
                    *reinterpret_cast<half2*>(ur1 + d2) = __floats2half2_rn(u2_1, u3_1);
                } else {
                    if (d0 < v_dim) ur1[d0] = __float2half_rn(u2_0);
                    if (d0 + 1 < v_dim) ur1[d0 + 1] = __float2half_rn(u3_0);
                    if (d2 < v_dim) ur1[d2] = __float2half_rn(u2_1);
                    if (d2 + 1 < v_dim) ur1[d2 + 1] = __float2half_rn(u3_1);
                }
            }
        }
    }
    gdn_pdl_trigger();
}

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
    gdn_pdl_wait();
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
        float wk[GDN_K] = {1, 0, 0, 0};
        float bk = 0.0f;
        if (active) {
            const half* kwr = conv_w + (int64_t)kci * GDN_K;
            #pragma unroll
            for (int p = 0; p < GDN_K; ++p) wk[p] = __half2float(kwr[p]);
            if (conv_b) bk = __half2float(conv_b[kci]);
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
                ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ck[3];
                ck[3] = __half2float(keep_qkv[(int64_t)(t0 + u) * conv_dim + kci]);
                kv = silu_f(((ck[0]*wk[0] + ck[1]*wk[1]) + (ck[2]*wk[2] + ck[3]*wk[3])) + bk);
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
    float wv[GDN_K] = {1, 0, 0, 0};
    float bv = 0.0f;
    if (v_active) {
        const half* wr = conv_w + (int64_t)cvc * GDN_K;
        #pragma unroll
        for (int p = 0; p < GDN_K; ++p) wv[p] = __half2float(wr[p]);
        if (conv_b) bv = __half2float(conv_b[cvc]);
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
            cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = cv[3];
            cv[3] = __half2float(keep_qkv[(int64_t)(t0 + u) * conv_dim + cvc]);
            vv = silu_f(((cv[0]*wv[0] + cv[1]*wv[1]) + (cv[2]*wv[2] + cv[3]*wv[3])) + bv);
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
    gdn_pdl_wait();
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

es_status_t gdn_launch_wy_stage1_prep(
    const half* qkv, const half* conv_w, const half* conv_b,
    const half* src_conv, const half* a_proj, const half* b_proj,
    const float* A_log, const float* dt_bias, const int32_t* d_slots,
    half* d_q_norm, half* d_k_norm, half* d_vu, float* d_g_cumsum, float* d_beta_out,
    int32_t bsz, int32_t tok_offset, int32_t seg_len, int32_t seqlen, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int64_t conv_per_ls, int32_t slots, int32_t layer_idx,
    const char* tag, cudaStream_t cu_stream)
{
    dim3 s1_grid((unsigned)num_chunks, (unsigned)(num_k_heads + num_v_heads), (unsigned)bsz);
    const cudaError_t err1 = gdn_launch_kernel_pdl(
        gdn_v2_wy_stage1_prep_kernel, s1_grid, dim3(128, 1, 1), 0, cu_stream,
        qkv, conv_w, conv_b, src_conv, a_proj, b_proj,
        A_log, dt_bias, d_slots,
        d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
        tok_offset, seg_len, seqlen,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        conv_per_ls, slots, layer_idx);
    if (err1 != cudaSuccess) {
        fprintf(stderr, "[%s:wy_s1] launch failed: %s\n", tag, cudaGetErrorString(err1));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t gdn_launch_wy_stage2_factor(
    const half* d_q_norm, const half* d_k_norm, half* d_vu,
    const float* d_g_cumsum, const float* d_beta_out,
    half* d_w_wy, half* d_m_qk, const int32_t* d_slots,
    int32_t bsz, int32_t seg_len, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int32_t slots, const char* tag, cudaStream_t cu_stream)
{
    constexpr size_t s2_smem = sizeof(GdnWyStage2Smem);
    static std::atomic<int> s2_attr_ok[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return ES_ERR_CUDA;
    if (s2_attr_ok[dev].load(std::memory_order_relaxed) == 0) {
        if (cudaFuncSetAttribute(gdn_v2_wy_stage2_factor_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s2_smem) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        s2_attr_ok[dev].store(1, std::memory_order_relaxed);
    }
    dim3 s2_grid((unsigned)num_chunks, (unsigned)num_v_heads, (unsigned)bsz);
    const cudaError_t err2 = gdn_launch_kernel_pdl(
        gdn_v2_wy_stage2_factor_kernel, s2_grid, dim3(256, 1, 1), s2_smem, cu_stream,
        d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
        d_w_wy, d_m_qk, d_slots,
        seg_len, num_chunks,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, slots);
    if (err2 != cudaSuccess) {
        fprintf(stderr, "[%s:wy_s2] launch failed: %s\n", tag, cudaGetErrorString(err2));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t gdn_launch_all_conv_update(
    const half* qkv, half* dst_conv, const int32_t* d_slots,
    int32_t bsz, int32_t seqlen, int32_t width,
    int64_t conv_per_ls, int32_t slots, int32_t layer_idx,
    const char* tag, cudaStream_t cu_stream)
{
    dim3 conv_grid((unsigned)bsz, (unsigned)((width + 255) / 256), 1);
    const cudaError_t err_c = gdn_launch_kernel_pdl(
        gdn_v2_all_conv_update_kernel, conv_grid, dim3(256, 1, 1), 0, cu_stream,
        qkv, dst_conv, d_slots, seqlen, width,
        conv_per_ls, slots, layer_idx);
    if (err_c != cudaSuccess) {
        fprintf(stderr, "[%s:all_conv] launch failed: %s\n", tag, cudaGetErrorString(err_c));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}
