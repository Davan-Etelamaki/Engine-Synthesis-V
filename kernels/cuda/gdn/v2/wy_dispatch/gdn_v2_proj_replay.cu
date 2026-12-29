#include "gdn/v2/state/gdn_v2_deltalog_common.cuh"

using namespace gdn_dl_internal;

namespace {

constexpr int DL_REPLAY_MAX_LANES = 16;

__device__ __forceinline__ float dl_warp_sum4_hi(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    return (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
}

// Batched multi-lane single-launch graphable projection replay kernel:
// For each lane b in 0..num_lanes-1:
//   slot = d_slots[b], keep = d_keep[b] (0..lane_proj_stride).
//   Skips lanes with keep <= 0 without touching base_conv_state or base_ssm_state.
// grid = (vh, ceil(dv / 32), num_lanes), block = (8, 32, 1) = 256 threads.
template <typename SsmT>
__global__ __launch_bounds__(256, 2) void gdn_proj_replay_many_kernel(
    const half* __restrict__ keep_qkv,
    const half* __restrict__ keep_a,
    const half* __restrict__ keep_b,
    const half* __restrict__ conv_hist_init,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    half* __restrict__ base_conv_state,
    SsmT* __restrict__ base_ssm_state,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ d_keep,
    int32_t lane_proj_stride,
    int32_t kh,
    int32_t dk,
    int32_t vh,
    int32_t dv,
    int32_t gf,
    int32_t slots,
    int32_t layer_idx)
{
    es_internal::es_pdl_wait();

    __shared__ float sh_k[GDN_MAX_D];
    __shared__ float sh_vv[DL_V_TILE];
    __shared__ float sh_red_v[DL_NUM_WARPS * DL_V_TILE];
    __shared__ float sh_warps[DL_NUM_WARPS];
    __shared__ float sh_scalar[2];

    const int b    = blockIdx.z;
    const int slot = d_slots[b];
    const int keep = d_keep[b];
    if (slot < 0 || slot >= slots || keep <= 0 || keep > lane_proj_stride) {
        gdn_pdl_trigger();
        return;
    }

    const int h  = blockIdx.x;
    const int vt = blockIdx.y;
    const int kg = h / gf;
    const int tx = threadIdx.x;                 // 0..7
    const int ty = threadIdx.y;                 // 0..31
    const int tid = ty * DL_V_VEC4 + tx;        // 0..255
    const int lane = tid & 31;
    const int warp_id = tid >> 5;               // 0..7
    const int j_base = vt * DL_V_TILE + (tx << 2);
    const int j_conv = vt * DL_V_TILE + tid;

    const bool v_any_active  = (j_base < dv);
    const bool v_full4       = (j_base + 3 < dv);
    const bool k_active      = (tid < dk);
    const bool v_conv_active = (tid < DL_V_TILE) && (j_conv < dv);

    const int conv_dim = 2 * kh * dk + vh * dv;
    const int64_t conv_per_ls = (int64_t)conv_dim * GDN_K;
    const int64_t ssm_per_ls  = (int64_t)vh * dk * dv;
    const int64_t ls = (int64_t)layer_idx * slots + slot;

    const half* lane_qkv  = keep_qkv + (int64_t)b * lane_proj_stride * conv_dim;
    const half* lane_a    = keep_a   + (int64_t)b * lane_proj_stride * vh;
    const half* lane_b    = keep_b   + (int64_t)b * lane_proj_stride * vh;
    const half* lane_hist = conv_hist_init + (int64_t)b * conv_dim * 3;

    const int cvc = v_col(h, j_conv, kh, dk, dv);
    const int kci = k_col(kg, tid, kh, dk);

    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);
    half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
    half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
    float bv = 0.0f, bk = 0.0f;

    if (v_conv_active) {
        dl_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(conv_b[cvc]);
        const half* hv = lane_hist + (int64_t)cvc * 3;
        cv0 = __halves2half2(__float2half(0.0f), hv[0]);
        cv1 = __halves2half2(hv[1], hv[2]);
    }
    if (k_active) {
        dl_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) bk = __half2float(conv_b[kci]);
        const half* hk = lane_hist + (int64_t)kci * 3;
        ck0 = __halves2half2(__float2half(0.0f), hk[0]);
        ck1 = __halves2half2(hk[1], hk[2]);
    }

    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if (tid == 0) {
        neg_exp_a_log = -dl_fast_expf(A_log[h]);
        dt_bias_h = dt_bias[h];
    }

    SsmT* ss_head = base_ssm_state + ls * ssm_per_ls + (int64_t)h * dk * dv;
    constexpr uintptr_t align_mask = (sizeof(SsmT) == 4) ? 15u : 7u;
    const bool vec4_ok = v_any_active && v_full4 && ((dv & 3) == 0) &&
                         (((uintptr_t)ss_head & align_mask) == 0u);

    float s_reg[DL_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < DL_K_PER_THREAD; ++m) {
        s_reg[m][0] = 0.0f;
        s_reg[m][1] = 0.0f;
        s_reg[m][2] = 0.0f;
        s_reg[m][3] = 0.0f;
    }

    if (v_any_active) {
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
                        if (j_base + c < dv) {
                            s_reg[m][c] = dl_load_ssm1<SsmT>(row_s + j_base + c);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll 1
    for (int t = 0; t < keep; ++t) {
        const half* row = lane_qkv + (int64_t)t * conv_dim;

        if (tid < DL_V_TILE) {
            half xv = v_conv_active ? row[cvc] : __float2half(0.0f);
            float vv = v_conv_active
                ? silu_f(dl_conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv))
                : 0.0f;
            sh_vv[tid] = vv;
        }

        float kv = 0.0f;
        if (k_active) {
            kv = silu_f(dl_conv4_shift_dot_f32(ck0, ck1, wk0, wk1, row[kci], bk));
        }

        float k2 = kv * kv;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
        }
        if (lane == 0) {
            sh_warps[warp_id] = k2;
        }
        if (tid == 0) {
            float a_in = __half2float(lane_a[(int64_t)t * vh + h]);
            float b_in = __half2float(lane_b[(int64_t)t * vh + h]);
            float g = neg_exp_a_log * softplus_f(a_in + dt_bias_h);
            sh_scalar[0] = dl_fast_expf(g);
            sh_scalar[1] = sigmoid_f(b_in);
        }
        __syncthreads();

        if (k_active) {
            float kn = (sh_warps[0] + sh_warps[1]) + (sh_warps[2] + sh_warps[3])
                     + (sh_warps[4] + sh_warps[5]) + (sh_warps[6] + sh_warps[7]);
            sh_k[tid] = kv * rsqrtf(kn + 1e-6f);
        }
        __syncthreads();

        const float decay = sh_scalar[0];
        const float beta  = sh_scalar[1];

        float vp0 = 0.0f, vp1 = 0.0f, vp2 = 0.0f, vp3 = 0.0f;
        if (v_any_active) {
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                int i = ty + m * DL_K_THREADS;
                if (i < dk) {
                    float ki = sh_k[i];
                    s_reg[m][0] *= decay;
                    s_reg[m][1] *= decay;
                    s_reg[m][2] *= decay;
                    s_reg[m][3] *= decay;
                    vp0 = fmaf(s_reg[m][0], ki, vp0);
                    vp1 = fmaf(s_reg[m][1], ki, vp1);
                    vp2 = fmaf(s_reg[m][2], ki, vp2);
                    vp3 = fmaf(s_reg[m][3], ki, vp3);
                }
            }
        }
        sh_red_v[warp_id * DL_V_TILE + (tx << 2) + (ty & 3)] =
            dl_warp_sum4_hi(vp0, vp1, vp2, vp3, lane);
        __syncthreads();

        float delta0, delta1, delta2, delta3;
        {
            const int c0 = (tx << 2);
            float p0 = ((sh_red_v[0 * DL_V_TILE + c0 + 0] + sh_red_v[1 * DL_V_TILE + c0 + 0])
                      + (sh_red_v[2 * DL_V_TILE + c0 + 0] + sh_red_v[3 * DL_V_TILE + c0 + 0]))
                     + ((sh_red_v[4 * DL_V_TILE + c0 + 0] + sh_red_v[5 * DL_V_TILE + c0 + 0])
                      + (sh_red_v[6 * DL_V_TILE + c0 + 0] + sh_red_v[7 * DL_V_TILE + c0 + 0]));
            float p1 = ((sh_red_v[0 * DL_V_TILE + c0 + 1] + sh_red_v[1 * DL_V_TILE + c0 + 1])
                      + (sh_red_v[2 * DL_V_TILE + c0 + 1] + sh_red_v[3 * DL_V_TILE + c0 + 1]))
                     + ((sh_red_v[4 * DL_V_TILE + c0 + 1] + sh_red_v[5 * DL_V_TILE + c0 + 1])
                      + (sh_red_v[6 * DL_V_TILE + c0 + 1] + sh_red_v[7 * DL_V_TILE + c0 + 1]));
            float p2 = ((sh_red_v[0 * DL_V_TILE + c0 + 2] + sh_red_v[1 * DL_V_TILE + c0 + 2])
                      + (sh_red_v[2 * DL_V_TILE + c0 + 2] + sh_red_v[3 * DL_V_TILE + c0 + 2]))
                     + ((sh_red_v[4 * DL_V_TILE + c0 + 2] + sh_red_v[5 * DL_V_TILE + c0 + 2])
                      + (sh_red_v[6 * DL_V_TILE + c0 + 2] + sh_red_v[7 * DL_V_TILE + c0 + 2]));
            float p3 = ((sh_red_v[0 * DL_V_TILE + c0 + 3] + sh_red_v[1 * DL_V_TILE + c0 + 3])
                      + (sh_red_v[2 * DL_V_TILE + c0 + 3] + sh_red_v[3 * DL_V_TILE + c0 + 3]))
                     + ((sh_red_v[4 * DL_V_TILE + c0 + 3] + sh_red_v[5 * DL_V_TILE + c0 + 3])
                      + (sh_red_v[6 * DL_V_TILE + c0 + 3] + sh_red_v[7 * DL_V_TILE + c0 + 3]));
            delta0 = beta * (sh_vv[c0 + 0] - p0);
            delta1 = beta * (sh_vv[c0 + 1] - p1);
            delta2 = beta * (sh_vv[c0 + 2] - p2);
            delta3 = beta * (sh_vv[c0 + 3] - p3);
        }

        if (v_any_active) {
            #pragma unroll
            for (int m = 0; m < DL_K_PER_THREAD; ++m) {
                int i = ty + m * DL_K_THREADS;
                if (i < dk) {
                    float ki = sh_k[i];
                    s_reg[m][0] = fmaf(ki, delta0, s_reg[m][0]);
                    s_reg[m][1] = fmaf(ki, delta1, s_reg[m][1]);
                    s_reg[m][2] = fmaf(ki, delta2, s_reg[m][2]);
                    s_reg[m][3] = fmaf(ki, delta3, s_reg[m][3]);
                }
            }
        }

        if (t + 1 < keep) {
            __syncthreads();
        }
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
                        if (j_base + c < dv) {
                            dl_store_ssm1<SsmT>(row_d + j_base + c, s_reg[m][c]);
                        }
                    }
                }
            }
        }
    }

    if (base_conv_state) {
        half* dst_c = base_conv_state + ls * conv_per_ls;
        if (v_conv_active) {
            dl_store_conv4_h2(dst_c + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if (vt == 0 && h == kg * gf && k_active) {
            dl_store_conv4_h2(dst_c + (int64_t)kci * GDN_K, ck0, ck1);

            const int qci = q_col(kg, tid, kh, dk);
            half nq[GDN_K];
            #pragma unroll
            for (int p = 0; p < GDN_K; ++p) {
                int src_idx = keep - GDN_K + p;
                if (src_idx < 0) {
                    nq[p] = lane_hist[(int64_t)qci * 3 + (3 + src_idx)];
                } else {
                    nq[p] = lane_qkv[(int64_t)src_idx * conv_dim + qci];
                }
            }
            dl_store_conv4_h2(
                dst_c + (int64_t)qci * GDN_K,
                __halves2half2(nq[0], nq[1]),
                __halves2half2(nq[2], nq[3]));
        }
    }

    gdn_pdl_trigger();
}

}  // namespace

extern "C" {


es_status_t es_gdn_deltalog_step_f16state(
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
    int32_t bsz,
    int32_t seqlen,
    int32_t kh,
    int32_t vh,
    int32_t dk,
    int32_t dv,
    int32_t max_slots,
    int32_t window_w,
    int32_t layer_idx,
    es_stream_t stream)
{
    return launch_deltalog_step_dispatch(true, false,
        qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias,
        base_conv_state, base_ssm_state, conv_ring,
        deltalog_k, deltalog_delta, deltalog_g,
        d_log_len, d_slots, d_parent_idx, out,
        nullptr, nullptr, nullptr, nullptr, 0.0f, 0,
        bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx, stream,
        "es_gdn_deltalog_step_f16state");
}

es_status_t es_gdn_deltalog_step_f16state_fused_norm_had(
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
    void* out_y_scratch,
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
    es_stream_t stream)
{
    if (dv == 128 && bsz > 0 && (int64_t)bsz * vh <= DL_VHEAD_DONE_CAP &&
        (out_y_scratch != nullptr || (int64_t)bsz * seqlen * vh <= DL_VHEAD_DONE_CAP)) {
        return launch_deltalog_step_dispatch(true, true,
            qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias,
            base_conv_state, base_ssm_state, conv_ring,
            deltalog_k, deltalog_delta, deltalog_g,
            d_log_len, d_slots, d_parent_idx, out_y_scratch,
            z_f16, norm_w_f16, suh_f16, out_had, norm_eps, is_sigmoid,
            bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx, stream,
            "es_gdn_deltalog_step_f16state_fused_norm_had");
    }
    void* y_buf = out_y_scratch ? out_y_scratch : out_had;
    es_status_t st = es_gdn_deltalog_step_f16state(
        qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias,
        base_conv_state, base_ssm_state, conv_ring,
        deltalog_k, deltalog_delta, deltalog_g,
        d_log_len, d_slots, d_parent_idx, y_buf,
        bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx, stream);
    if (st != ES_OK) return st;
    return es_gdn_gated_rmsnorm_suh_had_v2_f16(
        y_buf, z_f16, norm_w_f16, suh_f16, out_had,
        bsz * seqlen, vh, dv, norm_eps, is_sigmoid, stream);
}

es_status_t es_gdn_deltalog_step_f32(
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
    int32_t bsz,
    int32_t seqlen,
    int32_t kh,
    int32_t vh,
    int32_t dk,
    int32_t dv,
    int32_t max_slots,
    int32_t window_w,
    int32_t layer_idx,
    es_stream_t stream)
{
    return launch_deltalog_step_dispatch(false, false,
        qkv, a_proj, b_proj, conv_w, conv_b, a_log, dt_bias,
        base_conv_state, base_ssm_state, conv_ring,
        deltalog_k, deltalog_delta, deltalog_g,
        d_log_len, d_slots, d_parent_idx, out,
        nullptr, nullptr, nullptr, nullptr, 0.0f, 0,
        bsz, seqlen, kh, vh, dk, dv, max_slots, window_w, layer_idx, stream,
        "es_gdn_deltalog_step_f32");
}

es_status_t es_gdn_deltalog_flush_all_f16state(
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
    es_stream_t stream)
{
    return launch_deltalog_flush_all_dispatch(true,
        base_conv_state, base_ssm_state, conv_ring,
        deltalog_k, deltalog_delta, deltalog_g, d_log_len,
        target_slot, max_slots, num_gdn_layers, kh, vh, dk, dv, window_w, stream,
        "es_gdn_deltalog_flush_all_f16state");
}

es_status_t es_gdn_deltalog_flush_all_f32(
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
    es_stream_t stream)
{
    return launch_deltalog_flush_all_dispatch(false,
        base_conv_state, base_ssm_state, conv_ring,
        deltalog_k, deltalog_delta, deltalog_g, d_log_len,
        target_slot, max_slots, num_gdn_layers, kh, vh, dk, dv, window_w, stream,
        "es_gdn_deltalog_flush_all_f32");
}




int es_gdn_proj_replay_many_v2(
    const void* keep_qkv,
    const void* keep_a,
    const void* keep_b,
    const void* conv_hist_init,
    const void* conv_w,
    const void* conv_b,
    const void* A_log,
    const void* dt_bias,
    void* base_conv_state,
    void* base_ssm_state,
    const int32_t* d_slots,
    const int32_t* d_keep,
    int32_t num_lanes,
    int32_t lane_proj_stride,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream)
{
    if (num_lanes < 0 || num_lanes > DL_REPLAY_MAX_LANES ||
        lane_proj_stride <= 0 ||
        num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        num_gdn_layers <= 0 || slots <= 0 ||
        layer_idx < 0 || layer_idx >= num_gdn_layers ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (num_lanes == 0) return (int)ES_OK;
    if (!keep_qkv || !keep_a || !keep_b || !conv_hist_init ||
        !conv_w || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state ||
        !d_slots || !d_keep) {
        return (int)ES_ERR_INVALID_ARG;
    }

    const int32_t gf = (group_factor > 0) ? group_factor : (num_v_heads / num_k_heads);
    const int v_tiles = (head_v_dim + DL_V_TILE - 1) / DL_V_TILE;
    dim3 grid((unsigned)num_v_heads, (unsigned)v_tiles, (unsigned)num_lanes);
    dim3 block((unsigned)DL_V_VEC4, (unsigned)DL_K_THREADS, 1);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    cudaError_t err = state_is_f16
        ? gdn_launch_kernel_pdl(
              gdn_proj_replay_many_kernel<half>, grid, block, 0, cu_stream,
              (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
              (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
              (const float*)A_log, (const float*)dt_bias,
              (half*)base_conv_state, (half*)base_ssm_state,
              d_slots, d_keep, lane_proj_stride,
              num_k_heads, head_k_dim, num_v_heads, head_v_dim,
              gf, slots, layer_idx)
        : gdn_launch_kernel_pdl(
              gdn_proj_replay_many_kernel<float>, grid, block, 0, cu_stream,
              (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
              (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
              (const float*)A_log, (const float*)dt_bias,
              (half*)base_conv_state, (float*)base_ssm_state,
              d_slots, d_keep, lane_proj_stride,
              num_k_heads, head_k_dim, num_v_heads, head_v_dim,
              gf, slots, layer_idx);

    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_proj_replay_many_v2] launch failed: %s\n",
                cudaGetErrorString(err));
        return (int)ES_ERR_CUDA;
    }
    return (int)ES_OK;
}

}  // extern "C"
