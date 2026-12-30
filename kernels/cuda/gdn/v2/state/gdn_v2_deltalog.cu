#include "gdn_v2_deltalog_common.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

using namespace gdn_dl_internal;

namespace {

struct DeltaLogStreamScratch {
    int qk_done[DL_QK_DONE_CAP];
    int32_t chain_parent[DL_CHAIN_MAX_SLOTS * DL_CHAIN_MAX_W];
    int32_t vhead_done[DL_VHEAD_DONE_CAP];
    alignas(16) half y_scratch[DL_VHEAD_DONE_CAP * 128];
};

static DeltaLogStreamScratch* get_deltalog_stream_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<DeltaLogStreamScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}


// Fallback Q/K in-place conv update when conv_ring == nullptr and bsz*kh > DL_QK_DONE_CAP.
__global__ void gdn_deltalog_qk_conv_fallback_kernel(
    const half* __restrict__ qkv,
    half* __restrict__ base_conv,
    const int32_t* __restrict__ d_slots,
    int32_t seqlen,
    int32_t kh, int32_t dk,
    int32_t vh, int32_t dv,
    int64_t conv_per_ls,
    int32_t max_slots,
    int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    int b = blockIdx.x;
    int kg = blockIdx.y;
    int i = threadIdx.x;
    if (i >= dk || !base_conv) {
        gdn_pdl_trigger();
        return;
    }
    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= max_slots) {
        gdn_pdl_trigger();
        return;
    }
    int width = 2 * kh * dk + vh * dv;
    int64_t ls = (int64_t)layer_idx * max_slots + slot;
    int qci = q_col(kg, i, kh, dk);
    int kci = k_col(kg, i, kh, dk);
    half* cs = base_conv + ls * conv_per_ls;
    half2 cq0, cq1, ck0, ck1;
    dl_load_conv4_h2(cs + (int64_t)qci * GDN_K, cq0, cq1);
    dl_load_conv4_h2(cs + (int64_t)kci * GDN_K, ck0, ck1);
    for (int t = 0; t < seqlen; ++t) {
        const half* row = qkv + ((int64_t)b * seqlen + t) * width;
        cq0 = __halves2half2(__high2half(cq0), __low2half(cq1));
        cq1 = __halves2half2(__high2half(cq1), row[qci]);
        ck0 = __halves2half2(__high2half(ck0), __low2half(ck1));
        ck1 = __halves2half2(__high2half(ck1), row[kci]);
    }
    dl_store_conv4_h2(cs + (int64_t)qci * GDN_K, cq0, cq1);
    dl_store_conv4_h2(cs + (int64_t)kci * GDN_K, ck0, ck1);
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// DeltaLog Step Kernel (arXiv:2608.15533):
//   S_r = exp(G_r) * S_0 + sum_{j=0}^{r-1} exp(G_r - G_{j+1}) * k_j * delta_j^T
// Streams base_ssm_state S_0 ONCE read-only, replays r + t compact log entries
// (or TreeWY ancestor chain via d_parent_idx), appends (k_t, delta_t, G_t) to
// log entries r..r+seqlen-1, and writes ZERO bytes to base_ssm_state.
// grid = (bsz, vh, ceil(dv / 32)), block = (8, 32, 1).
// ---------------------------------------------------------------------------
template <typename SsmT, bool SEQ1, bool HAS_CONV_RING, bool HAS_PARENT_IDX, int INPLACE_QK_MODE, bool FUSED_NORM_HAD = false>
__global__ __launch_bounds__(256, 2) void gdn_v2_deltalog_step_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    half* __restrict__ base_conv_state,
    const SsmT* __restrict__ base_ssm_state,
    half* __restrict__ conv_ring,
    half* __restrict__ deltalog_k,
    float* __restrict__ deltalog_delta,
    float* __restrict__ deltalog_g,
    const int32_t* __restrict__ d_log_len,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_parent_idx,
    half* __restrict__ out,
    const half* __restrict__ z_f16,
    const half* __restrict__ norm_w_f16,
    const half* __restrict__ suh_f16,
    half* __restrict__ out_had,
    float norm_eps,
    int32_t is_sigmoid,
    int32_t seqlen_arg,
    int32_t kh, int32_t dk,
    int32_t vh, int32_t dv,
    int32_t gf,
    int32_t max_slots,
    int32_t window_w,
    int32_t layer_idx,
    DeltaLogStreamScratch* __restrict__ ws)
{
    gdn_pdl_wait();

    const int seqlen = SEQ1 ? 1 : seqlen_arg;

    // Dynamic SMEM layout (all 4B aligned):
    //   sh_q         [seqlen * dk]
    //   sh_k         [seqlen * dk]
    //   sh_v         [seqlen * DL_V_TILE]
    //   sh_S0k       [seqlen * DL_V_TILE]
    //   sh_S0q       [seqlen * DL_V_TILE]
    //   sh_delta_new [seqlen * DL_V_TILE]
    //   sh_red       [2 * DL_NUM_WARPS * DL_V_TILE]
    //   sh_g_step    [seqlen]
    //   sh_beta      [seqlen]
    //   sh_G_new     [seqlen]
    //   sh_warps     [2 * DL_NUM_WARPS]
    //   sh_cjk       [window_w]
    //   sh_cjq       [window_w]
    //   sh_anc_idx   [window_w]  (int32_t)
    extern __shared__ float smem[];
    float* sh_q         = smem;
    float* sh_k         = sh_q + (size_t)seqlen * dk;
    float* sh_v         = sh_k + (size_t)seqlen * dk;
    float* sh_S0k       = sh_v + (size_t)seqlen * DL_V_TILE;
    float* sh_S0q       = sh_S0k + (size_t)seqlen * DL_V_TILE;
    float* sh_delta_new = sh_S0q + (size_t)seqlen * DL_V_TILE;
    float* sh_red       = sh_delta_new + (size_t)seqlen * DL_V_TILE;
    float* sh_g_step    = sh_red + 2 * DL_NUM_WARPS * DL_V_TILE;
    float* sh_beta      = sh_g_step + seqlen;
    float* sh_G_new     = sh_beta + seqlen;
    float* sh_warps     = sh_G_new + seqlen;
    float* sh_cjk       = sh_warps + 2 * DL_NUM_WARPS;
    float* sh_cjq       = sh_cjk + window_w;
    int32_t* sh_anc_idx = reinterpret_cast<int32_t*>(sh_cjq + window_w);
    __shared__ int sh_is_last;
    __shared__ int sh_n_anc;
    __shared__ float sh_kq_self;

    int b  = blockIdx.x;
    int h  = blockIdx.y;
    int vt = blockIdx.z;
    int kg = h / gf;
    int tx = threadIdx.x;                  // 0..7
    int ty = threadIdx.y;                  // 0..31
    int tid = ty * DL_V_VEC4 + tx;         // 0..255
    int lane = tid & 31;
    int warp_id = tid >> 5;                // 0..7
    int j_base = vt * DL_V_TILE + (tx << 2);
    int j_col  = vt * DL_V_TILE + tid;

    int slot = d_slots ? d_slots[b] : b;
    bool slot_live = (slot >= 0 && slot < max_slots);
    int r = (slot_live && d_log_len) ? d_log_len[slot] : 0;
    if (r < 0 || r + seqlen > window_w) slot_live = false;

    bool v_any_active  = (j_base < dv);
    bool v_full4       = (j_base + 3 < dv);
    bool qk_active     = (tid < dk);
    bool v_conv_active = (tid < DL_V_TILE) && (j_col < dv);
    bool v_live        = slot_live && v_any_active;
    bool qk_live       = slot_live && qk_active;
    bool v_conv_live   = slot_live && v_conv_active;
    bool qk_writer     = qk_live && (vt == 0) && (h == kg * gf);

    if constexpr (!HAS_CONV_RING && INPLACE_QK_MODE == 2) {
        if (tid == 0) sh_is_last = 0;
    }

    int width = 2 * kh * dk + vh * dv;
    int64_t conv_per_ls = (int64_t)width * GDN_K;
    int64_t ssm_per_ls  = (int64_t)vh * dk * dv;
    int64_t ls = (int64_t)layer_idx * max_slots + slot;

    int cvc = v_col(h, j_col, kh, dk, dv);
    int qci = q_col(kg, tid, kh, dk);
    int kci = k_col(kg, tid, kh, dk);

    // -----------------------------------------------------------------------
    // Phase 1: Conv1D (K=4) + SiLU + L2 norm + gate/decay prep for t=0..seqlen-1
    // -----------------------------------------------------------------------
    {
        half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
        half2 cq0 = __float2half2_rn(0.0f), cq1 = __float2half2_rn(0.0f);
        half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);
        half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
        half2 wq0 = __float2half2_rn(0.0f), wq1 = __float2half2_rn(0.0f);
        half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
        float bv = 0.0f, bq = 0.0f, bk = 0.0f;

        if (v_conv_live) {
            dl_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
            if (conv_b) bv = __half2float(conv_b[cvc]);
        }
        if (qk_live) {
            dl_load_conv4_h2(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
            dl_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
            if (conv_b) {
                bq = __half2float(conv_b[qci]);
                bk = __half2float(conv_b[kci]);
            }
        }
        if (slot_live) {
            const half* src_conv = nullptr;
            if constexpr (HAS_CONV_RING) {
                src_conv = (r > 0)
                    ? (conv_ring + (ls * window_w + (r - 1)) * conv_per_ls)
                    : (base_conv_state + ls * conv_per_ls);
            } else {
                src_conv = base_conv_state + ls * conv_per_ls;
            }
            if (v_conv_active) {
                dl_load_conv4_h2(src_conv + (int64_t)cvc * GDN_K, cv0, cv1);
            }
            if (qk_active) {
                dl_load_conv4_h2(src_conv + (int64_t)qci * GDN_K, cq0, cq1);
                dl_load_conv4_h2(src_conv + (int64_t)kci * GDN_K, ck0, ck1);
            }
        }

        const half* qkv_b = qkv + (int64_t)b * seqlen * width;
        float q_scale = rsqrtf((float)dk);

        for (int t = 0; t < seqlen; ++t) {
            int64_t tok = (int64_t)b * seqlen + t;
            const half* row = qkv_b + (int64_t)t * width;

            half2 cur_v0, cur_v1, cur_q0, cur_q1, cur_k0, cur_k1;
            float vv = 0.0f, qv = 0.0f, kv = 0.0f;

            if constexpr (HAS_PARENT_IDX) {
                int p1 = (d_parent_idx[t] < t) ? d_parent_idx[t] : -1;
                int p2 = (p1 >= 0 && d_parent_idx[p1] < p1) ? d_parent_idx[p1] : -1;
                int p3 = (p2 >= 0 && d_parent_idx[p2] < p2) ? d_parent_idx[p2] : -1;
                if (v_conv_live) {
                    dl_build_tree_conv4(cv0, cv1, qkv_b, width, cvc, t, p1, p2, p3, cur_v0, cur_v1);
                    vv = silu_f(dl_conv4_dot_f32(cur_v0, cur_v1, wv0, wv1, bv));
                }
                if (qk_live) {
                    dl_build_tree_conv4(cq0, cq1, qkv_b, width, qci, t, p1, p2, p3, cur_q0, cur_q1);
                    dl_build_tree_conv4(ck0, ck1, qkv_b, width, kci, t, p1, p2, p3, cur_k0, cur_k1);
                    qv = silu_f(dl_conv4_dot_f32(cur_q0, cur_q1, wq0, wq1, bq));
                    kv = silu_f(dl_conv4_dot_f32(cur_k0, cur_k1, wk0, wk1, bk));
                }
            } else {
                if (v_conv_live) {
                    vv = silu_f(dl_conv4_shift_dot_f32(cv0, cv1, wv0, wv1, row[cvc], bv));
                    cur_v0 = cv0; cur_v1 = cv1;
                }
                if (qk_live) {
                    qv = silu_f(dl_conv4_shift_dot_f32(cq0, cq1, wq0, wq1, row[qci], bq));
                    kv = silu_f(dl_conv4_shift_dot_f32(ck0, ck1, wk0, wk1, row[kci], bk));
                    cur_q0 = cq0; cur_q1 = cq1;
                    cur_k0 = ck0; cur_k1 = ck1;
                }
            }

            if (tid < DL_V_TILE) {
                sh_v[t * DL_V_TILE + tid] = v_conv_live ? vv : 0.0f;
            }

            if constexpr (HAS_CONV_RING) {
                if (slot_live) {
                    half* dst_conv_t = conv_ring + (ls * window_w + (r + t)) * conv_per_ls;
                    if (v_conv_active) {
                        dl_store_conv4_h2(dst_conv_t + (int64_t)cvc * GDN_K, cur_v0, cur_v1);
                    }
                    if (qk_writer) {
                        dl_store_conv4_h2(dst_conv_t + (int64_t)qci * GDN_K, cur_q0, cur_q1);
                        dl_store_conv4_h2(dst_conv_t + (int64_t)kci * GDN_K, cur_k0, cur_k1);
                    }
                }
            }

            // Fused q/k L2 norm reduction + gate/decay prep in one barrier.
            float q2 = qv * qv;
            float k2 = kv * kv;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            }
            if (lane == 0) {
                sh_warps[warp_id] = q2;
                sh_warps[DL_NUM_WARPS + warp_id] = k2;
            }
            if (tid == 0 && slot_live) {
                float a_in = __half2float(a_proj[tok * vh + h]);
                float b_in = __half2float(b_proj[tok * vh + h]);
                sh_g_step[t] = dl_safe_g_step(a_log[h], a_in, dt_bias[h]);
                sh_beta[t]   = isnan(b_in) ? __int_as_float(0x7fc00000)
                                           : (isinf(b_in) ? (b_in > 0.0f ? 1.0f : 0.0f) : sigmoid_f(b_in));
            }
            __syncthreads();

            if constexpr (!HAS_CONV_RING && INPLACE_QK_MODE == 2) {
                if (t == 0 && tid == 0) {
                    int qk_idx = b * kh + kg;
                    int expected = gf * (int)gridDim.z;
                    int arrived = atomicAdd(&ws->qk_done[qk_idx], 1) + 1;
                    if (arrived == expected) {
                        atomicExch(&ws->qk_done[qk_idx], 0);
                        sh_is_last = 1;
                    }
                }
            }

            if (qk_live) {
                float qn = (sh_warps[0] + sh_warps[1]) + (sh_warps[2] + sh_warps[3])
                         + (sh_warps[4] + sh_warps[5]) + (sh_warps[6] + sh_warps[7]);
                float kn = (sh_warps[8] + sh_warps[9]) + (sh_warps[10] + sh_warps[11])
                         + (sh_warps[12] + sh_warps[13]) + (sh_warps[14] + sh_warps[15]);
                float q_norm = (qv * rsqrtf(qn + 1e-6f)) * q_scale;
                float k_norm = kv * rsqrtf(kn + 1e-6f);
                sh_q[t * dk + tid] = q_norm;
                sh_k[t * dk + tid] = k_norm;
                if (qk_writer) {
                    int64_t k_off = ((ls * window_w + (r + t)) * kh + kg) * dk + tid;
                    deltalog_k[k_off] = __float2half_rn(k_norm);
                }
            }
            __syncthreads();
        }

        if constexpr (!HAS_CONV_RING) {
            if (slot_live && base_conv_state) {
                half* wdst = base_conv_state + ls * conv_per_ls;
                if (v_conv_active) {
                    dl_store_conv4_h2(wdst + (int64_t)cvc * GDN_K, cv0, cv1);
                }
                if constexpr (INPLACE_QK_MODE == 2) {
                    if (sh_is_last && qk_active) {
                        dl_store_conv4_h2(wdst + (int64_t)qci * GDN_K, cq0, cq1);
                        dl_store_conv4_h2(wdst + (int64_t)kci * GDN_K, ck0, ck1);
                    }
                }
            }
        }
    }

    const int64_t out_row_dim = (int64_t)vh * dv;
    const int64_t log_k_base  = (ls * window_w) * kh * dk;
    const int64_t log_d_base  = (ls * window_w) * vh * dv;
    const int64_t log_g_base  = (ls * window_w) * vh;

    // -----------------------------------------------------------------------
    // Phase 2 + 3: Stream base_ssm_state S_0 ONCE read-only, replay compact log,
    //              and emit delta_t, G_t, out_t.
    // -----------------------------------------------------------------------
    const int64_t ssm_head_off = ls * ssm_per_ls + (int64_t)h * dk * dv;
    const SsmT* ss_head = base_ssm_state + ssm_head_off;
    constexpr uintptr_t align_mask = (sizeof(SsmT) == 4) ? 15u : 7u;
    bool vec4_ok = v_live && v_full4 && ((dv & 3) == 0) && (((uintptr_t)ss_head & align_mask) == 0u);

    if constexpr (SEQ1 && !HAS_PARENT_IDX) {
        // Fast 4-barrier total path for seqlen == 1 linear decode:
        // Stream S_0 on-the-fly (no s_reg[4][4]), fuse S0k/S0q reduction +
        // ancestor dot products + k_0^T q_0 in parallel before a single barrier.
        float ak[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float bq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (v_live) {
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                int i = ty + m * DL_K_THREADS;
                if (i < dk) {
                    float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (vec4_ok) {
                        dl_load_ssm4<SsmT>(ss_head + (int64_t)i * dv + j_base, sv);
                    } else {
                        const SsmT* row_s = ss_head + (int64_t)i * dv;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (j_base + c < dv) sv[c] = dl_load_ssm1<SsmT>(row_s + j_base + c);
                        }
                    }
                    float ki = sh_k[i];
                    float qi = sh_q[i];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        ak[c] = fmaf(sv[c], ki, ak[c]);
                        bq[c] = fmaf(sv[c], qi, bq[c]);
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            ak[c] += __shfl_xor_sync(0xFFFFFFFFu, ak[c], 16);
            ak[c] += __shfl_xor_sync(0xFFFFFFFFu, ak[c], 8);
            bq[c] += __shfl_xor_sync(0xFFFFFFFFu, bq[c], 16);
            bq[c] += __shfl_xor_sync(0xFFFFFFFFu, bq[c], 8);
        }
        if ((ty & 3) == 0) {
            int base_red = warp_id * DL_V_TILE + (tx << 2);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                sh_red[base_red + c] = ak[c];
                sh_red[DL_NUM_WARPS * DL_V_TILE + base_red + c] = bq[c];
            }
        }
        if (tid == 0 && slot_live) {
            float G_parent = (r > 0) ? deltalog_g[log_g_base + (int64_t)(r - 1) * vh + h] : 0.0f;
            float G_end_0 = G_parent + sh_g_step[0];
            sh_G_new[0] = G_end_0;
            if (vt == 0) deltalog_g[log_g_base + (int64_t)r * vh + h] = G_end_0;
        }
        __syncthreads();

        if (!slot_live) {
            gdn_pdl_trigger();
            return;
        }

        const float G_end_0 = sh_G_new[0];
        // Compute S0k/S0q reduction on warp 0, k0^T q0 on warp 0, and ancestor dots across all 8 warps.
        if (tid < DL_V_TILE) {
            float sk = ((sh_red[0 * DL_V_TILE + tid] + sh_red[1 * DL_V_TILE + tid])
                      + (sh_red[2 * DL_V_TILE + tid] + sh_red[3 * DL_V_TILE + tid]))
                     + ((sh_red[4 * DL_V_TILE + tid] + sh_red[5 * DL_V_TILE + tid])
                      + (sh_red[6 * DL_V_TILE + tid] + sh_red[7 * DL_V_TILE + tid]));
            const float* red_q = sh_red + DL_NUM_WARPS * DL_V_TILE;
            float sq = ((red_q[0 * DL_V_TILE + tid] + red_q[1 * DL_V_TILE + tid])
                      + (red_q[2 * DL_V_TILE + tid] + red_q[3 * DL_V_TILE + tid]))
                     + ((red_q[4 * DL_V_TILE + tid] + red_q[5 * DL_V_TILE + tid])
                      + (red_q[6 * DL_V_TILE + tid] + red_q[7 * DL_V_TILE + tid]));
            sh_S0k[tid] = sk;
            sh_S0q[tid] = sq;
        }
        if (warp_id == 0) {
            float kq_s = 0.0f;
            for (int i = lane; i < dk; i += 32) {
                kq_s = fmaf(sh_k[i], sh_q[i], kq_s);
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                kq_s += __shfl_xor_sync(0xFFFFFFFFu, kq_s, mask);
            }
            if (lane == 0) sh_kq_self = kq_s;
        }
        for (int j = warp_id; j < r; j += DL_NUM_WARPS) {
            const half* kj = deltalog_k + log_k_base + ((int64_t)j * kh + kg) * dk;
            float dot_kk = 0.0f;
            float dot_kq = 0.0f;
            for (int i = lane; i < dk; i += 32) {
                float kji = __half2float(kj[i]);
                dot_kk = fmaf(kji, sh_k[i], dot_kk);
                dot_kq = fmaf(kji, sh_q[i], dot_kq);
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                dot_kk += __shfl_xor_sync(0xFFFFFFFFu, dot_kk, mask);
                dot_kq += __shfl_xor_sync(0xFFFFFFFFu, dot_kq, mask);
            }
            if (lane == 0) {
                float w = dl_safe_exp_diff(G_end_0, deltalog_g[log_g_base + (int64_t)j * vh + h]);
                sh_cjk[j] = w * dot_kk;
                sh_cjq[j] = w * dot_kq;
            }
        }
        if (tid == 0 && h == 0 && vt == 0 && slot >= 0 && slot < DL_CHAIN_MAX_SLOTS && r < DL_CHAIN_MAX_W) {
            ws->chain_parent[slot * DL_CHAIN_MAX_W + r] = r - 1;
        }
        __syncthreads();

        if (v_conv_live) {
            float exp_G0 = dl_safe_exp_decay(G_end_0);
            float v_pred = exp_G0 * sh_S0k[tid];
            float o_acc  = exp_G0 * sh_S0q[tid];
            for (int j = 0; j < r; ++j) {
                float dj = deltalog_delta[log_d_base + ((int64_t)j * vh + h) * dv + j_col];
                v_pred = fmaf(sh_cjk[j], dj, v_pred);
                o_acc  = fmaf(sh_cjq[j], dj, o_acc);
            }
            float delta_0 = sh_beta[0] * (sh_v[tid] - v_pred);
            float o_val   = fmaf(sh_kq_self, delta_0, o_acc);
            deltalog_delta[log_d_base + ((int64_t)r * vh + h) * dv + j_col] = delta_0;
            if constexpr (FUSED_NORM_HAD) {
                if (out != nullptr) {
                    out[(int64_t)b * out_row_dim + (int64_t)h * dv + j_col] = __float2half(o_val);
                } else {
                    ws->y_scratch[(int64_t)(b * vh + h) * 128 + j_col] = __float2half(o_val);
                }
            } else {
                out[(int64_t)b * out_row_dim + (int64_t)h * dv + j_col] = __float2half(o_val);
            }
        }
    } else {
        // Multi-token (seqlen=2..16 or TreeWY): load S_0 ONCE into s_reg[4][4], dot against all t.
        {
            float s_reg[DL_K_PER_THREAD][4];
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) s_reg[m][c] = 0.0f;
            }
            if (v_live) {
                if (vec4_ok) {
                    #pragma unroll
                    for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                        int i = ty + m * DL_K_THREADS;
                        if (i < dk) {
                            dl_load_ssm4<SsmT>(ss_head + (int64_t)i * dv + j_base, s_reg[m]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                        int i = ty + m * DL_K_THREADS;
                        if (i < dk) {
                            const SsmT* row_s = ss_head + (int64_t)i * dv;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (j_base + c < dv) s_reg[m][c] = dl_load_ssm1<SsmT>(row_s + j_base + c);
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < seqlen; ++t) {
                float ak[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float bq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (v_live) {
                    const float* kt = sh_k + t * dk;
                    const float* qt = sh_q + t * dk;
                    #pragma unroll
                    for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                        int i = ty + m * DL_K_THREADS;
                        if (i < dk) {
                            float ki = kt[i];
                            float qi = qt[i];
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                ak[c] = fmaf(s_reg[m][c], ki, ak[c]);
                                bq[c] = fmaf(s_reg[m][c], qi, bq[c]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    ak[c] += __shfl_xor_sync(0xFFFFFFFFu, ak[c], 16);
                    ak[c] += __shfl_xor_sync(0xFFFFFFFFu, ak[c], 8);
                    bq[c] += __shfl_xor_sync(0xFFFFFFFFu, bq[c], 16);
                    bq[c] += __shfl_xor_sync(0xFFFFFFFFu, bq[c], 8);
                }
                if ((ty & 3) == 0) {
                    int base_red = warp_id * DL_V_TILE + (tx << 2);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sh_red[base_red + c] = ak[c];
                        sh_red[DL_NUM_WARPS * DL_V_TILE + base_red + c] = bq[c];
                    }
                }
                __syncthreads();
                if (tid < DL_V_TILE) {
                    float sk = ((sh_red[0 * DL_V_TILE + tid] + sh_red[1 * DL_V_TILE + tid])
                              + (sh_red[2 * DL_V_TILE + tid] + sh_red[3 * DL_V_TILE + tid]))
                             + ((sh_red[4 * DL_V_TILE + tid] + sh_red[5 * DL_V_TILE + tid])
                              + (sh_red[6 * DL_V_TILE + tid] + sh_red[7 * DL_V_TILE + tid]));
                    const float* red_q = sh_red + DL_NUM_WARPS * DL_V_TILE;
                    float sq = ((red_q[0 * DL_V_TILE + tid] + red_q[1 * DL_V_TILE + tid])
                              + (red_q[2 * DL_V_TILE + tid] + red_q[3 * DL_V_TILE + tid]))
                             + ((red_q[4 * DL_V_TILE + tid] + red_q[5 * DL_V_TILE + tid])
                              + (red_q[6 * DL_V_TILE + tid] + red_q[7 * DL_V_TILE + tid]));
                    sh_S0k[t * DL_V_TILE + tid] = sk;
                    sh_S0q[t * DL_V_TILE + tid] = sq;
                }
                if (t == 0 && tid == 0 && slot_live) {
                    // Pre-populate all sh_G_new[0..seqlen-1] in one shot (topological order).
                    float G_pre = (r > 0) ? deltalog_g[log_g_base + (int64_t)(r - 1) * vh + h] : 0.0f;
                    for (int u = 0; u < seqlen; ++u) {
                        int raw_ip = HAS_PARENT_IDX ? d_parent_idx[u] : (u - 1);
                        int ip = (raw_ip >= 0 && raw_ip < u) ? raw_ip : -1;
                        float gp = (ip >= 0) ? sh_G_new[ip] : G_pre;
                        float gu = gp + sh_g_step[u];
                        sh_G_new[u] = gu;
                        if (vt == 0) deltalog_g[log_g_base + (int64_t)(r + u) * vh + h] = gu;
                        if (h == 0 && vt == 0 && slot < DL_CHAIN_MAX_SLOTS && (r + u) < DL_CHAIN_MAX_W) {
                            ws->chain_parent[slot * DL_CHAIN_MAX_W + (r + u)] = (ip >= 0) ? (r + ip) : (r - 1);
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (!slot_live) {
            gdn_pdl_trigger();
            return;
        }

        for (int t = 0; t < seqlen; ++t) {
            int n_anc = r + t;
            if constexpr (HAS_PARENT_IDX) {
                if (tid == 0) {
                    int na = 0;
                    for (int j = 0; j < r && na < window_w; ++j) sh_anc_idx[na++] = j;
                    int cur = d_parent_idx[t];
                    int prev_cur = t;
                    while (cur >= 0 && cur < prev_cur && na < window_w) {
                        sh_anc_idx[na++] = r + cur;
                        prev_cur = cur;
                        cur = d_parent_idx[cur];
                    }
                    sh_n_anc = na;
                }
                __syncthreads();
                n_anc = sh_n_anc;
            }

            const float G_end_t = sh_G_new[t];
            const float* kt = sh_k + t * dk;
            const float* qt = sh_q + t * dk;

            if (warp_id == 0) {
                float kq_s = 0.0f;
                for (int i = lane; i < dk; i += 32) {
                    kq_s = fmaf(kt[i], qt[i], kq_s);
                }
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    kq_s += __shfl_xor_sync(0xFFFFFFFFu, kq_s, mask);
                }
                if (lane == 0) sh_kq_self = kq_s;
            }

            for (int u = warp_id; u < n_anc; u += DL_NUM_WARPS) {
                int j = HAS_PARENT_IDX ? sh_anc_idx[u] : u;
                float dot_kk = 0.0f;
                float dot_kq = 0.0f;
                float G_j = 0.0f;
                if (j < r) {
                    const half* kj = deltalog_k + log_k_base + ((int64_t)j * kh + kg) * dk;
                    for (int i = lane; i < dk; i += 32) {
                        float kji = __half2float(kj[i]);
                        dot_kk = fmaf(kji, kt[i], dot_kk);
                        dot_kq = fmaf(kji, qt[i], dot_kq);
                    }
                    G_j = deltalog_g[log_g_base + (int64_t)j * vh + h];
                } else {
                    int loc = j - r;
                    const float* kj = sh_k + loc * dk;
                    for (int i = lane; i < dk; i += 32) {
                        float kji = kj[i];
                        dot_kk = fmaf(kji, kt[i], dot_kk);
                        dot_kq = fmaf(kji, qt[i], dot_kq);
                    }
                    G_j = sh_G_new[loc];
                }
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    dot_kk += __shfl_xor_sync(0xFFFFFFFFu, dot_kk, mask);
                    dot_kq += __shfl_xor_sync(0xFFFFFFFFu, dot_kq, mask);
                }
                if (lane == 0) {
                    float w = dl_safe_exp_diff(G_end_t, G_j);
                    sh_cjk[u] = w * dot_kk;
                    sh_cjq[u] = w * dot_kq;
                }
            }
            __syncthreads();

            if (v_conv_live) {
                float exp_Gt = dl_safe_exp_decay(G_end_t);
                float v_pred = exp_Gt * sh_S0k[t * DL_V_TILE + tid];
                float o_acc  = exp_Gt * sh_S0q[t * DL_V_TILE + tid];

                for (int u = 0; u < n_anc; ++u) {
                    int j = HAS_PARENT_IDX ? sh_anc_idx[u] : u;
                    float dj;
                    if (j < r) {
                        dj = deltalog_delta[log_d_base + ((int64_t)j * vh + h) * dv + j_col];
                    } else {
                        dj = sh_delta_new[(j - r) * DL_V_TILE + tid];
                    }
                    v_pred = fmaf(sh_cjk[u], dj, v_pred);
                    o_acc  = fmaf(sh_cjq[u], dj, o_acc);
                }

                float delta_t = sh_beta[t] * (sh_v[t * DL_V_TILE + tid] - v_pred);
                float o_val   = fmaf(sh_kq_self, delta_t, o_acc);

                sh_delta_new[t * DL_V_TILE + tid] = delta_t;
                deltalog_delta[log_d_base + ((int64_t)(r + t) * vh + h) * dv + j_col] = delta_t;

                int64_t tok = (int64_t)b * seqlen + t;
                if constexpr (FUSED_NORM_HAD) {
                    if (out != nullptr) {
                        out[tok * out_row_dim + (int64_t)h * dv + j_col] = __float2half(o_val);
                    } else {
                        ws->y_scratch[(int64_t)(tok * vh + h) * 128 + j_col] = __float2half(o_val);
                    }
                } else {
                    out[tok * out_row_dim + (int64_t)h * dv + j_col] = __float2half(o_val);
                }
            }
            if (t + 1 < seqlen) __syncthreads();
        }
    }

    if constexpr (FUSED_NORM_HAD) {
        if (out_had != nullptr) {
            __shared__ bool sh_dl_is_last;
            __syncthreads();
            const int vh_idx = b * vh + h;
            if (warp_id == 0) {
                bool is_last = true;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __syncwarp();
                unsigned int arrived = 0u;
                if (lane == 0) {
                    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                                 : "=r"(arrived) : "l"(&ws->vhead_done[vh_idx]), "r"(1u) : "memory");
                }
                __syncwarp();
                is_last = ((int)__shfl_sync(0xFFFFFFFFu, arrived, 0) == (int)gridDim.z - 1);
#else
                __threadfence();
                __syncwarp();
                int arrived = 0;
                if (lane == 0) {
                    arrived = atomicAdd(&ws->vhead_done[vh_idx], 1);
                }
                __syncwarp();
                is_last = (__shfl_sync(0xFFFFFFFFu, arrived, 0) == (int)gridDim.z - 1);
                if (is_last) {
                    __threadfence();
                }
#endif
                if (lane == 0) {
                    sh_dl_is_last = is_last;
                }
            }
            __syncthreads();
            if (sh_dl_is_last) {
                const int head_off = lane * 4;
                float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
                if (norm_w_f16) {
                    if ((reinterpret_cast<uintptr_t>(norm_w_f16 + head_off) & 7u) == 0u) {
                        uint2 wv = __ldg(reinterpret_cast<const uint2*>(norm_w_f16 + head_off));
                        float2 wp0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                        float2 wp1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                        w0 = wp0.x;
                        w1 = wp0.y;
                        w2 = wp1.x;
                        w3 = wp1.y;
                    } else {
                        w0 = __half2float(__ldg(norm_w_f16 + head_off + 0));
                        w1 = __half2float(__ldg(norm_w_f16 + head_off + 1));
                        w2 = __half2float(__ldg(norm_w_f16 + head_off + 2));
                        w3 = __half2float(__ldg(norm_w_f16 + head_off + 3));
                    }
                }

                float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
                if (suh_f16) {
                    const int suh_off = h * 128 + head_off;
                    if ((reinterpret_cast<uintptr_t>(suh_f16 + suh_off) & 7u) == 0u) {
                        uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh_f16 + suh_off));
                        float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                        float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                        s0 = sp0.x;
                        s1 = sp0.y;
                        s2 = sp1.x;
                        s3 = sp1.y;
                    } else {
                        s0 = __half2float(__ldg(suh_f16 + suh_off + 0));
                        s1 = __half2float(__ldg(suh_f16 + suh_off + 1));
                        s2 = __half2float(__ldg(suh_f16 + suh_off + 2));
                        s3 = __half2float(__ldg(suh_f16 + suh_off + 3));
                    }
                }
                const float ws0 = w0 * s0;
                const float ws1 = w1 * s1;
                const float ws2 = w2 * s2;
                const float ws3 = w3 * s3;

                #pragma unroll 1
                for (int t = warp_id; t < seqlen; t += DL_NUM_WARPS) {
                    const int64_t tok = (int64_t)b * seqlen + t;
                    const half* z_head = z_f16 + tok * out_row_dim + (int64_t)h * 128;
                    const half* y_head = out
                        ? (out + tok * out_row_dim + (int64_t)h * 128)
                        : (ws->y_scratch + (int64_t)(tok * vh + h) * 128);

                    float y0, y1, y2, y3;
                    if ((reinterpret_cast<uintptr_t>(y_head + head_off) & 7u) == 0u) {
                        uint2 yv = __ldcg(reinterpret_cast<const uint2*>(y_head + head_off));
                        float2 yp0 = __half22float2(*reinterpret_cast<const half2*>(&yv.x));
                        float2 yp1 = __half22float2(*reinterpret_cast<const half2*>(&yv.y));
                        y0 = yp0.x;
                        y1 = yp0.y;
                        y2 = yp1.x;
                        y3 = yp1.y;
                    } else {
                        y0 = __half2float(__ldcg(y_head + head_off + 0));
                        y1 = __half2float(__ldcg(y_head + head_off + 1));
                        y2 = __half2float(__ldcg(y_head + head_off + 2));
                        y3 = __half2float(__ldcg(y_head + head_off + 3));
                    }

                    float z0, z1, z2, z3;
                    if ((reinterpret_cast<uintptr_t>(z_head + head_off) & 7u) == 0u) {
                        uint2 zv = *reinterpret_cast<const uint2*>(z_head + head_off);
                        float2 zp0 = __half22float2(*reinterpret_cast<const half2*>(&zv.x));
                        float2 zp1 = __half22float2(*reinterpret_cast<const half2*>(&zv.y));
                        z0 = zp0.x;
                        z1 = zp0.y;
                        z2 = zp1.x;
                        z3 = zp1.y;
                    } else {
                        z0 = __half2float(z_head[head_off + 0]); z1 = __half2float(z_head[head_off + 1]);
                        z2 = __half2float(z_head[head_off + 2]); z3 = __half2float(z_head[head_off + 3]);
                    }

                    float sq0 = fmaf(y0, y0, y1 * y1);
                    float sq1 = fmaf(y2, y2, y3 * y3);
                    float sq = sq0 + sq1;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
                    }
                    float inv_rms = rsqrtf(fmaf(sq, 1.0f / 128.0f, norm_eps));

                    float g0 = is_sigmoid ? dl_sigmoid_f(z0) : dl_silu_f(z0);
                    float g1 = is_sigmoid ? dl_sigmoid_f(z1) : dl_silu_f(z1);
                    float g2 = is_sigmoid ? dl_sigmoid_f(z2) : dl_silu_f(z2);
                    float g3 = is_sigmoid ? dl_sigmoid_f(z3) : dl_silu_f(z3);

                    float v0 = (y0 * inv_rms) * (ws0 * g0);
                    float v1 = (y1 * inv_rms) * (ws1 * g1);
                    float v2 = (y2 * inv_rms) * (ws2 * g2);
                    float v3 = (y3 * inv_rms) * (ws3 * g3);

                    float t0 = v0 + v1, d0 = v0 - v1;
                    float t1 = v2 + v3, d1 = v2 - v3;
                    float h0 = t0 + t1, h1 = d0 + d1, h2 = t0 - t1, h3 = d0 - d1;
                    dl_shuffle_had_f4x32(h0, h1, h2, h3, lane);

                    half2 o0 = __floats2half2_rn(h0 * DL_HAD128_SCALE, h1 * DL_HAD128_SCALE);
                    half2 o1 = __floats2half2_rn(h2 * DL_HAD128_SCALE, h3 * DL_HAD128_SCALE);
                    uint32_t u0 = *reinterpret_cast<const uint32_t*>(&o0);
                    uint32_t u1 = *reinterpret_cast<const uint32_t*>(&o1);
                    uint32_t n0 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
                    uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, u1, 1);

                    half* out_head = out_had + tok * out_row_dim + (int64_t)h * 128;
                    if ((reinterpret_cast<uintptr_t>(out_head) & 15u) == 0u) {
                        if ((lane & 1) == 0) {
                            reinterpret_cast<uint4*>(out_head)[lane >> 1] = make_uint4(u0, u1, n0, n1);
                        }
                    } else {
                        out_head[head_off + 0] = __low2half(o0);
                        out_head[head_off + 1] = __high2half(o0);
                        out_head[head_off + 2] = __low2half(o1);
                        out_head[head_off + 3] = __high2half(o1);
                    }
                }
                __syncthreads();
                if (warp_id == 0 && lane == 0) {
                    atomicExch(&ws->vhead_done[vh_idx], 0);
                }
            }
        }
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// DeltaLog Multi-Layer Flush Kernel:
//   Single launch across all GDN layers for target_slot:
//   grid = (num_gdn_layers, vh, ceil(dv / 32)), block = (8, 32, 1).
//   Materializes:
//     S_new = exp(G_r) * S_0 + sum_{j=0}^{r-1} exp(G_r - G_{j+1}) * k_j * delta_j^T
//   and optionally commits conv_ring[ls, r-1] -> base_conv_state[ls].
// ---------------------------------------------------------------------------
template <typename SsmT>
__global__ __launch_bounds__(256, 2) void gdn_v2_deltalog_flush_all_kernel(
    half* __restrict__ base_conv_state,
    SsmT* __restrict__ base_ssm_state,
    const half* __restrict__ conv_ring,
    const half* __restrict__ deltalog_k,
    const float* __restrict__ deltalog_delta,
    const float* __restrict__ deltalog_g,
    const int32_t* __restrict__ d_log_len,
    int32_t target_slot,
    int32_t max_slots,
    int32_t kh, int32_t dk,
    int32_t vh, int32_t dv,
    int32_t gf,
    int32_t window_w,
    const DeltaLogStreamScratch* __restrict__ ws)
{
    es_internal::es_pdl_wait();

    if (target_slot < 0 || target_slot >= max_slots || window_w <= 0) {
        gdn_pdl_trigger();
        return;
    }
    int r = d_log_len ? d_log_len[target_slot] : 0;
    if (r <= 0) {
        gdn_pdl_trigger();
        return;
    }
    if (r > window_w) r = window_w;

    __shared__ float sh_k[GDN_MAX_D];
    __shared__ float sh_d[DL_V_TILE];
    __shared__ int32_t sh_chain[DL_CHAIN_MAX_W];
    __shared__ int sh_chain_len;

    int L  = blockIdx.x;
    int h  = blockIdx.y;
    int vt = blockIdx.z;
    int kg = h / gf;
    int tx = threadIdx.x;                  // 0..7
    int ty = threadIdx.y;                  // 0..31
    int tid = ty * DL_V_VEC4 + tx;         // 0..255
    int j_base = vt * DL_V_TILE + (tx << 2);
    int j_col  = vt * DL_V_TILE + tid;

    if (tid == 0) {
        if (target_slot >= 0 && target_slot < DL_CHAIN_MAX_SLOTS && r <= DL_CHAIN_MAX_W) {
            int n = 0;
            int cur = r - 1;
            int prev = r;
            while (cur >= 0 && cur < prev && n < r) {
                sh_chain[n++] = cur;
                prev = cur;
                cur = ws->chain_parent[target_slot * DL_CHAIN_MAX_W + cur];
            }
            sh_chain_len = n;
        } else {
            sh_chain_len = -1;
        }
    }
    __syncthreads();

    bool v_any_active = (j_base < dv);
    bool v_full4      = (j_base + 3 < dv);

    int64_t ls = (int64_t)L * max_slots + target_slot;
    int64_t ssm_per_ls = (int64_t)vh * dk * dv;
    int64_t log_k_base = (ls * window_w) * kh * dk;
    int64_t log_d_base = (ls * window_w) * vh * dv;
    int64_t log_g_base = (ls * window_w) * vh;

    float G_r = deltalog_g[log_g_base + (int64_t)(r - 1) * vh + h];
    float decay_r = dl_safe_exp_decay(G_r);

    SsmT* ss_head = base_ssm_state + ls * ssm_per_ls + (int64_t)h * dk * dv;
    constexpr uintptr_t align_mask = (sizeof(SsmT) == 4) ? 15u : 7u;
    bool vec4_ok = v_any_active && v_full4 && ((dv & 3) == 0) && (((uintptr_t)ss_head & align_mask) == 0u);

    float s_reg[DL_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < DL_K_PER_THREAD; ++m) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) s_reg[m][c] = 0.0f;
    }

    if (v_any_active) {
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                int i = ty + m * DL_K_THREADS;
                if (i < dk) {
                    dl_load_ssm4<SsmT>(ss_head + (int64_t)i * dv + j_base, s_reg[m]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) s_reg[m][c] *= decay_r;
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                int i = ty + m * DL_K_THREADS;
                if (i < dk) {
                    const SsmT* row_s = ss_head + (int64_t)i * dv;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < dv) {
                            s_reg[m][c] = dl_load_ssm1<SsmT>(row_s + j_base + c) * decay_r;
                        }
                    }
                }
            }
        }
    }

    const int n_fold = (sh_chain_len >= 0) ? sh_chain_len : r;
    for (int ci = 0; ci < n_fold; ++ci) {
        int j = (sh_chain_len >= 0) ? sh_chain[n_fold - 1 - ci] : ci;
        float w_j = dl_safe_exp_diff(G_r, deltalog_g[log_g_base + (int64_t)j * vh + h]);
        if (tid < dk) {
            sh_k[tid] = __half2float(deltalog_k[log_k_base + ((int64_t)j * kh + kg) * dk + tid]) * w_j;
        }
        if (tid < DL_V_TILE) {
            sh_d[tid] = (j_col < dv)
                ? deltalog_delta[log_d_base + ((int64_t)j * vh + h) * dv + j_col]
                : 0.0f;
        }
        __syncthreads();

        if (v_any_active) {
            float d0 = sh_d[(tx << 2) + 0];
            float d1 = sh_d[(tx << 2) + 1];
            float d2 = sh_d[(tx << 2) + 2];
            float d3 = sh_d[(tx << 2) + 3];
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                int i = ty + m * DL_K_THREADS;
                if (i < dk) {
                    float ki = sh_k[i];
                    s_reg[m][0] = fmaf(ki, d0, s_reg[m][0]);
                    s_reg[m][1] = fmaf(ki, d1, s_reg[m][1]);
                    s_reg[m][2] = fmaf(ki, d2, s_reg[m][2]);
                    s_reg[m][3] = fmaf(ki, d3, s_reg[m][3]);
                }
            }
        }
        __syncthreads();
    }

    if (v_any_active) {
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                int i = ty + m * DL_K_THREADS;
                if (i < dk) {
                    dl_store_ssm4<SsmT>(ss_head + (int64_t)i * dv + j_base, s_reg[m]);
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                int i = ty + m * DL_K_THREADS;
                if (i < dk) {
                    SsmT* row_d = ss_head + (int64_t)i * dv;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < dv) dl_store_ssm1<SsmT>(row_d + j_base + c, s_reg[m][c]);
                    }
                }
            }
        }
    }

    // Commit conv_ring[ls, r-1] -> base_conv_state[ls] if provided.
    if (base_conv_state && conv_ring) {
        int width = 2 * kh * dk + vh * dv;
        int64_t conv_per_ls = (int64_t)width * GDN_K;
        const half* src_c = conv_ring + (ls * window_w + (r - 1)) * conv_per_ls;
        half* dst_c = base_conv_state + ls * conv_per_ls;
        if (tid < DL_V_TILE && j_col < dv) {
            int cvc = v_col(h, j_col, kh, dk, dv);
            half2 h0, h1;
            dl_load_conv4_h2(src_c + (int64_t)cvc * GDN_K, h0, h1);
            dl_store_conv4_h2(dst_c + (int64_t)cvc * GDN_K, h0, h1);
        }
        if (vt == 0 && h == kg * gf && tid < dk) {
            int qci = q_col(kg, tid, kh, dk);
            int kci = k_col(kg, tid, kh, dk);
            half2 q0, q1, k0, k1;
            dl_load_conv4_h2(src_c + (int64_t)qci * GDN_K, q0, q1);
            dl_load_conv4_h2(src_c + (int64_t)kci * GDN_K, k0, k1);
            dl_store_conv4_h2(dst_c + (int64_t)qci * GDN_K, q0, q1);
            dl_store_conv4_h2(dst_c + (int64_t)kci * GDN_K, k0, k1);
        }
    }

    gdn_pdl_trigger();
}

__global__ void gdn_v2_deltalog_reset_len_kernel(
    int32_t* __restrict__ d_log_len, int32_t target_slot, int32_t max_slots) {
    es_internal::es_pdl_wait();
    if (d_log_len && target_slot >= 0 && target_slot < max_slots) d_log_len[target_slot] = 0;
    gdn_pdl_trigger();
}



template <typename SsmT, bool FUSED_NORM_HAD = false>
es_status_t launch_deltalog_step(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* conv_w,
    const void* conv_b,
    const void* a_log,
    const void* dt_bias,
    void* base_conv_state,
    const void* base_ssm_state,
    void* conv_ring,
    void* deltalog_k,
    void* deltalog_delta,
    void* deltalog_g,
    const int32_t* d_log_len,
    const int32_t* d_slots,
    const int32_t* d_parent_idx,
    void* out,
    const void* z_f16,
    const void* norm_w_f16,
    const void* suh_f16,
    void* out_had,
    float norm_eps,
    int32_t is_sigmoid,
    int32_t bsz,
    int32_t seqlen,
    int32_t kh,
    int32_t vh,
    int32_t dk,
    int32_t dv,
    int32_t max_slots,
    int32_t window_w,
    int32_t layer_idx,
    es_stream_t stream,
    const char* tag)
{
    if (!qkv || !a_proj || !b_proj || !conv_w || !a_log || !dt_bias ||
        !base_conv_state || !base_ssm_state ||
        !deltalog_k || !deltalog_delta || !deltalog_g) {
        return ES_ERR_INVALID_ARG;
    }
    if constexpr (FUSED_NORM_HAD) {
        if (!z_f16 || !out_had || dv != 128) {
            return ES_ERR_INVALID_ARG;
        }
    } else {
        if (!out) {
            return ES_ERR_INVALID_ARG;
        }
    }
    if (bsz <= 0) return ES_OK;
    if (seqlen <= 0 || seqlen > DL_MAX_SEQLEN ||
        kh <= 0 || vh <= 0 || vh > GDN_MAX_V_HEADS || (vh % kh) != 0 ||
        dk <= 0 || dk > GDN_MAX_D || dv <= 0 || dv > GDN_MAX_D ||
        max_slots <= 0 || window_w <= 0 || layer_idx < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if constexpr (FUSED_NORM_HAD) {
        if ((int64_t)bsz * vh > DL_VHEAD_DONE_CAP ||
            (out == nullptr && (int64_t)bsz * seqlen * vh > DL_VHEAD_DONE_CAP)) {
            return ES_ERR_INVALID_ARG;
        }
    }

    int32_t gf = vh / kh;
    int v_tiles = (dv + DL_V_TILE - 1) / DL_V_TILE;
    dim3 grid((unsigned)bsz, (unsigned)vh, (unsigned)v_tiles);
    dim3 block((unsigned)DL_V_VEC4, (unsigned)DL_K_THREADS, 1);

    size_t smem_floats = (size_t)seqlen * (2 * (size_t)dk + 4 * (size_t)DL_V_TILE + 3)
                       + (size_t)(2 * DL_NUM_WARPS * DL_V_TILE)
                       + (size_t)(2 * DL_NUM_WARPS)
                       + (size_t)(3 * window_w);
    size_t smem_bytes = smem_floats * sizeof(float);

    cudaStream_t cu_stream = (cudaStream_t)stream;
    DeltaLogStreamScratch* ws = get_deltalog_stream_scratch(cu_stream);
    if (!ws) return ES_ERR_CUDA;
    const bool has_ring = (conv_ring != nullptr);
    const bool has_parent = (d_parent_idx != nullptr);
    if (has_parent && !has_ring) {
        return ES_ERR_INVALID_ARG;
    }
    const bool use_atomic_qk = (!has_ring) && ((int64_t)bsz * kh <= DL_QK_DONE_CAP);

    auto launch = [&](auto kernel) -> cudaError_t {
        if (smem_bytes > 49152u) {
            cudaError_t attr_err = cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            if (attr_err != cudaSuccess) return attr_err;
        }
        return gdn_launch_kernel_pdl(
            kernel, grid, block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)a_proj, (const half*)b_proj,
            (const half*)conv_w, (const half*)conv_b,
            (const float*)a_log, (const float*)dt_bias,
            (half*)base_conv_state, (const SsmT*)base_ssm_state,
            (half*)conv_ring,
            (half*)deltalog_k, (float*)deltalog_delta, (float*)deltalog_g,
            d_log_len, d_slots, d_parent_idx,
            (half*)out,
            (const half*)z_f16, (const half*)norm_w_f16, (const half*)suh_f16,
            (half*)out_had, norm_eps, is_sigmoid,
            seqlen, kh, dk, vh, dv, gf, max_slots, window_w, layer_idx, ws);
    };

    cudaError_t err = cudaSuccess;
    if (seqlen == 1 && !has_parent) {
        if (has_ring) {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, true, true, false, 0, FUSED_NORM_HAD>);
        } else if (use_atomic_qk) {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, true, false, false, 2, FUSED_NORM_HAD>);
        } else {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, true, false, false, 0, FUSED_NORM_HAD>);
        }
    } else if (has_parent) {
        if (has_ring) {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, false, true, true, 0, FUSED_NORM_HAD>);
        } else if (use_atomic_qk) {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, false, false, true, 2, FUSED_NORM_HAD>);
        } else {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, false, false, true, 0, FUSED_NORM_HAD>);
        }
    } else {
        if (has_ring) {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, false, true, false, 0, FUSED_NORM_HAD>);
        } else if (use_atomic_qk) {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, false, false, false, 2, FUSED_NORM_HAD>);
        } else {
            err = launch(gdn_v2_deltalog_step_kernel<SsmT, false, false, false, 0, FUSED_NORM_HAD>);
        }
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "[%s] launch failed: %s\n", tag, cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }

    if (!has_ring && !use_atomic_qk) {
        int64_t conv_per_ls = (int64_t)(2 * kh * dk + vh * dv) * GDN_K;
        dim3 qk_grid((unsigned)bsz, (unsigned)kh, 1);
        dim3 qk_block((unsigned)(((dk + 31) / 32) * 32), 1, 1);
        cudaError_t err_q = gdn_launch_kernel_pdl(
            gdn_deltalog_qk_conv_fallback_kernel, qk_grid, qk_block, 0, cu_stream,
            (const half*)qkv, (half*)base_conv_state, d_slots,
            seqlen, kh, dk, vh, dv, conv_per_ls, max_slots, layer_idx);
        if (err_q != cudaSuccess) {
            fprintf(stderr, "[%s:qk_conv] launch failed: %s\n", tag, cudaGetErrorString(err_q));
            return ES_ERR_CUDA;
        }
    }

    return ES_OK;
}

template <typename SsmT>
es_status_t launch_deltalog_flush_all(
    void* base_conv_state,
    void* base_ssm_state,
    const void* conv_ring,
    const void* deltalog_k,
    const void* deltalog_delta,
    const void* deltalog_g,
    int32_t* d_log_len,
    int32_t target_slot,
    int32_t max_slots,
    int32_t num_gdn_layers,
    int32_t kh,
    int32_t vh,
    int32_t dk,
    int32_t dv,
    int32_t window_w,
    es_stream_t stream,
    const char* tag)
{
    if (!base_ssm_state || !deltalog_k || !deltalog_delta || !deltalog_g || !d_log_len) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_gdn_layers <= 0) return ES_OK;
    if (target_slot < 0 || max_slots <= 0 || target_slot >= max_slots ||
        kh <= 0 || vh <= 0 || vh > GDN_MAX_V_HEADS || (vh % kh) != 0 ||
        dk <= 0 || dk > GDN_MAX_D || dv <= 0 || dv > GDN_MAX_D ||
        window_w <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    int32_t gf = vh / kh;
    int v_tiles = (dv + DL_V_TILE - 1) / DL_V_TILE;
    dim3 grid((unsigned)num_gdn_layers, (unsigned)vh, (unsigned)v_tiles);
    dim3 block((unsigned)DL_V_VEC4, (unsigned)DL_K_THREADS, 1);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    DeltaLogStreamScratch* ws = get_deltalog_stream_scratch(cu_stream);
    if (!ws) return ES_ERR_CUDA;

    cudaError_t err = gdn_launch_kernel_pdl(
        gdn_v2_deltalog_flush_all_kernel<SsmT>, grid, block, 0, cu_stream,
        (half*)base_conv_state, (SsmT*)base_ssm_state, (const half*)conv_ring,
        (const half*)deltalog_k, (const float*)deltalog_delta, (const float*)deltalog_g,
        (const int32_t*)d_log_len,
        target_slot, max_slots, kh, dk, vh, dv, gf, window_w, ws);
    if (err != cudaSuccess) {
        fprintf(stderr, "[%s] flush launch failed: %s\n", tag, cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }

    cudaError_t err_r = gdn_launch_kernel_pdl(
        gdn_v2_deltalog_reset_len_kernel, dim3(1, 1, 1), dim3(1, 1, 1), 0, cu_stream,
        d_log_len, target_slot, max_slots);
    if (err_r != cudaSuccess) {
        fprintf(stderr, "[%s:reset] launch failed: %s\n", tag, cudaGetErrorString(err_r));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // namespace


namespace gdn_dl_internal {

es_status_t launch_deltalog_step_dispatch(
    bool ssm_is_f16, bool fused_norm_had,
    const void* qkv, const void* a_proj, const void* b_proj,
    const void* conv_w, const void* conv_b,
    const void* a_log, const void* dt_bias,
    void* base_conv_state, const void* base_ssm_state,
    void* conv_ring, void* deltalog_k, void* deltalog_delta, void* deltalog_g,
    const int32_t* d_log_len, const int32_t* d_slots, const int32_t* d_parent_idx,
    void* out,
    const void* z_f16, const void* norm_w_f16, const void* suh_f16,
    void* out_had, float norm_eps, int32_t is_sigmoid,
    int32_t bsz, int32_t seqlen, int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t max_slots, int32_t window_w, int32_t layer_idx,
    es_stream_t stream, const char* tag)
{
    if (ssm_is_f16) {
        if (fused_norm_had) {
            return launch_deltalog_step<half, true>(
                qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias,
                base_conv_state, base_ssm_state, conv_ring,
                deltalog_k, deltalog_delta, deltalog_g,
                d_log_len, d_slots, d_parent_idx, out,
                z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid,
                bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx,
                stream, tag);
        }
        return launch_deltalog_step<half, false>(
            qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias,
            base_conv_state, base_ssm_state, conv_ring,
            deltalog_k, deltalog_delta, deltalog_g,
            d_log_len, d_slots, d_parent_idx, out,
            z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid,
            bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx,
            stream, tag);
    }
    return launch_deltalog_step<float, false>(
        qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias,
        base_conv_state, base_ssm_state, conv_ring,
        deltalog_k, deltalog_delta, deltalog_g,
        d_log_len, d_slots, d_parent_idx, out,
        z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid,
        bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx,
        stream, tag);
}

es_status_t launch_deltalog_flush_all_dispatch(
    bool ssm_is_f16,
    void* base_conv_state, void* base_ssm_state,
    const void* conv_ring, const void* deltalog_k,
    const void* deltalog_delta, const void* deltalog_g,
    int32_t* d_log_len, int32_t target_slot,
    int32_t max_slots, int32_t num_gdn_layers,
    int32_t kh, int32_t vh, int32_t dk, int32_t dv,
    int32_t window_w, es_stream_t stream, const char* tag)
{
    if (ssm_is_f16) {
        return launch_deltalog_flush_all<half>(
            base_conv_state, base_ssm_state, conv_ring,
            deltalog_k, deltalog_delta, deltalog_g, d_log_len,
            target_slot, max_slots, num_gdn_layers, kh, vh, dk, dv, window_w, stream, tag);
    }
    return launch_deltalog_flush_all<float>(
        base_conv_state, base_ssm_state, conv_ring,
        deltalog_k, deltalog_delta, deltalog_g, d_log_len,
        target_slot, max_slots, num_gdn_layers, kh, vh, dk, dv, window_w, stream, tag);
}

}  // namespace gdn_dl_internal
