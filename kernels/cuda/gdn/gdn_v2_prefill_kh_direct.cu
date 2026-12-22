#include "gdn_v2_wy_recur_common.cuh"
#include "common/es_stream_scratch.cuh"
#include <atomic>
#include <mutex>

using namespace gdn_wy_recur_internal;

namespace {

struct GdnKhDirectStreamScratch {
    int qk_done[GDN_KH_QK_DONE_CAP];
};

static GdnKhDirectStreamScratch* get_gdn_kh_stream_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<GdnKhDirectStreamScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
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
    int32_t slots, int32_t layer_idx,
    GdnKhDirectStreamScratch* __restrict__ ws)
{
    es_internal::es_pdl_wait();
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
        neg_exp_a_log = -gdn_ex2_approx(A_log[h_g] * GDN_LOG2E);
        dt_bias_g = dt_bias[h_g];
    }

    // Ensure every CTA has read src_conv for Q/K before any CTA can become the in-place writer.
    __syncthreads();
    if constexpr (WRITE_QK_CONV == 2) {
        if (tid == 0) {
            int qk_idx = b * k_heads + kg;
            int arrived = atomicAdd(&ws->qk_done[qk_idx], 1) + 1;
            if (arrived == cpk) {
                atomicExch(&ws->qk_done[qk_idx], 0);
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
        int h_loc_reg[GDN_KH_V_PER_WARP];
        #pragma unroll
        for (int c = 0; c < GDN_KH_V_PER_WARP; ++c) {
            int v_local = warp_id * GDN_KH_V_PER_WARP + c;
            if (v_local < strip_len) {
                int gv = strip_base + v_local;
                int h_loc = gv / v_dim;
                h_loc_reg[c] = h_loc;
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
                h_loc_reg[c] = 0;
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
                    sm.sh_decay[g_tid] = gdn_ex2_approx(g_val * GDN_LOG2E);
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
                        int h_loc = h_loc_reg[c];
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

    GdnKhDirectStreamScratch* ws = get_gdn_kh_stream_scratch(cu_stream);
    if (!ws) return ES_ERR_CUDA;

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
                conv_per_ls, ssm_per_ls, slots, layer_idx, ws);
        } else if (qk_mode == 1) {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<true, 1>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx, ws);
        } else {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<true, 0>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx, ws);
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
                conv_per_ls, ssm_per_ls, slots, layer_idx, ws);
        } else if (qk_mode == 1) {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<false, 1>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx, ws);
        } else {
            err = gdn_launch_kernel_pdl(
                gdn_prefill_kh_direct_v2_kernel<false, 0>, grid, block, 0, cu_stream,
                (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                src_conv, src_ssm, dst_conv, dst_ssm,
                (const half*)a_proj, (const half*)b_proj,
                (const float*)A_log, (const float*)dt_bias,
                d_slots, (half*)out, seqlen,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, cpk,
                conv_per_ls, ssm_per_ls, slots, layer_idx, ws);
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
