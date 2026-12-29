// Split-K GEMV + warp top-k select and fused GEMV/top-k MoE router kernels.

#include "moe_route_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

using namespace es_internal_moe_route;

namespace {

static float* moe_router_get_partials_stream(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots, s_ret, s_mu, nullptr, 0u,
        (size_t)kRouterMaxFusedRows * (size_t)kRouterSplitK * (size_t)kRouterPartialStride,
        false, stream);
}

static unsigned int* moe_router_get_done_stream(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<unsigned int>(
        s_slots, s_ret, s_mu, nullptr, 0u, 1u, true, stream);
}

// Zero-atomic router GEMV for decode rows = 1..16 with weight reuse across all rows
// in a single __ldcs pass and __hfma2 inner-loop math, PDL-chained to warp top-k.
template <int MAX_R, int WARPS_PER_CTA = 4>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void moe_router_gemv_splitk_v2_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    const half* __restrict__ shared_gate_w_f16,
    float* __restrict__ partials,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t has_shared,
    int32_t split_k)
{
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int e = (int)blockIdx.x * WARPS_PER_CTA + warp;
    int sk = (int)blockIdx.y;

    const half* w_row = nullptr;
    if (e < num_experts) {
        w_row = gate_w_f16 + (int64_t)e * hidden_dim;
    } else if (e == num_experts && has_shared && shared_gate_w_f16) {
        w_row = shared_gate_w_f16;
    }

    bool vec8_ok = (w_row != nullptr) &&
                   ((hidden_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(hidden_f16) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
    int n8 = hidden_dim >> 3;
    int c_start = 0;
    int c_end = n8;
    if (vec8_ok && split_k > 1) {
        int chunk = (n8 + split_k - 1) / split_k;
        c_start = sk * chunk;
        c_end = c_start + chunk;
        if (c_end > n8) c_end = n8;
    }
    const int c0 = c_start + lane;
    uint4 pre_wv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_wv1 = make_uint4(0u, 0u, 0u, 0u);
    if (vec8_ok && c0 < c_end) {
        const uint4* w4_pre = reinterpret_cast<const uint4*>(w_row);
        pre_wv0 = __ldcs(w4_pre + c0);
        if constexpr (MAX_R == 1) {
            if (c0 + 32 < c_end) {
                pre_wv1 = __ldcs(w4_pre + c0 + 32);
            }
        }
    }

    es_internal::es_pdl_wait();

    if (w_row != nullptr) {
        float acc[MAX_R];
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) acc[r] = 0.0f;

        if (vec8_ok) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
            const uint4* h4 = reinterpret_cast<const uint4*>(hidden_f16);
            if constexpr (MAX_R == 1) {
                float a0 = 0.0f, a1 = 0.0f;
                int c = c0;
                uint4 wv0 = pre_wv0;
                uint4 wv1 = pre_wv1;
                for (; c + 32 < c_end; c += 64) {
                    uint4 hv0 = h4[c];
                    uint4 hv1 = h4[c + 32];
                    uint4 nxt0 = (c + 64 < c_end) ? __ldcs(w4 + c + 64) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 nxt1 = (c + 96 < c_end) ? __ldcs(w4 + c + 96) : make_uint4(0u, 0u, 0u, 0u);
                    {
                        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv0.x), *reinterpret_cast<const half2*>(&wv0.x));
                        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv0.y), *reinterpret_cast<const half2*>(&wv0.y));
                        p0 = __hfma2(*reinterpret_cast<const half2*>(&hv0.z), *reinterpret_cast<const half2*>(&wv0.z), p0);
                        p1 = __hfma2(*reinterpret_cast<const half2*>(&hv0.w), *reinterpret_cast<const half2*>(&wv0.w), p1);
                        float2 pf = __half22float2(__hadd2(p0, p1));
                        a0 += pf.x + pf.y;
                    }
                    {
                        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv1.x), *reinterpret_cast<const half2*>(&wv1.x));
                        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv1.y), *reinterpret_cast<const half2*>(&wv1.y));
                        p0 = __hfma2(*reinterpret_cast<const half2*>(&hv1.z), *reinterpret_cast<const half2*>(&wv1.z), p0);
                        p1 = __hfma2(*reinterpret_cast<const half2*>(&hv1.w), *reinterpret_cast<const half2*>(&wv1.w), p1);
                        float2 pf = __half22float2(__hadd2(p0, p1));
                        a1 += pf.x + pf.y;
                    }
                    wv0 = nxt0;
                    wv1 = nxt1;
                }
                if (c < c_end) {
                    uint4 hv0 = h4[c];
                    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv0.x), *reinterpret_cast<const half2*>(&wv0.x));
                    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv0.y), *reinterpret_cast<const half2*>(&wv0.y));
                    p0 = __hfma2(*reinterpret_cast<const half2*>(&hv0.z), *reinterpret_cast<const half2*>(&wv0.z), p0);
                    p1 = __hfma2(*reinterpret_cast<const half2*>(&hv0.w), *reinterpret_cast<const half2*>(&wv0.w), p1);
                    float2 pf = __half22float2(__hadd2(p0, p1));
                    a0 += pf.x + pf.y;
                }
                acc[0] = a0 + a1;
            } else {
                uint4 wv = pre_wv0;
                const uint4* wp = w4 + c0;
                const uint4* hp = h4 + c0;
                #pragma unroll 1
                for (int c = c0; c < c_end; c += 32, wp += 32, hp += 32) {
                    uint4 wv_nxt = (c + 32 < c_end) ? __ldcs(wp + 32) : make_uint4(0u, 0u, 0u, 0u);
                    const half2 w0 = *reinterpret_cast<const half2*>(&wv.x);
                    const half2 w1 = *reinterpret_cast<const half2*>(&wv.y);
                    const half2 w2 = *reinterpret_cast<const half2*>(&wv.z);
                    const half2 w3 = *reinterpret_cast<const half2*>(&wv.w);
                    const uint4* hr = hp;
                    #pragma unroll
                    for (int r = 0; r < MAX_R; ++r) {
                        if (r < rows) {
                            uint4 hv = *hr;
                            const half2 h0 = *reinterpret_cast<const half2*>(&hv.x);
                            const half2 h1 = *reinterpret_cast<const half2*>(&hv.y);
                            const half2 h2 = *reinterpret_cast<const half2*>(&hv.z);
                            const half2 h3 = *reinterpret_cast<const half2*>(&hv.w);
                            half2 p0 = __hmul2(h0, w0);
                            half2 p1 = __hmul2(h1, w1);
                            p0 = __hfma2(h2, w2, p0);
                            p1 = __hfma2(h3, w3, p1);
                            float2 pf = __half22float2(__hadd2(p0, p1));
                            acc[r] += pf.x + pf.y;
                        }
                        hr += n8;
                    }
                    wv = wv_nxt;
                }
            }
        } else {
            int d_start = 0;
            int d_end = hidden_dim;
            if (split_k > 1) {
                int chunk = (hidden_dim + split_k - 1) / split_k;
                d_start = sk * chunk;
                d_end = d_start + chunk;
                if (d_end > hidden_dim) d_end = hidden_dim;
            }
            #pragma unroll 1
            for (int d = d_start + lane; d < d_end; d += 32) {
                float wf = __half2float(w_row[d]);
                #pragma unroll
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < rows) acc[r] = fmaf(__half2float(hidden_f16[(int64_t)r * hidden_dim + d]), wf, acc[r]);
                }
            }
        }

        float* dst = partials + sk * kRouterPartialStride + e;
        const int32_t dst_stride = split_k * kRouterPartialStride;
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r, dst += dst_stride) {
            if (r < rows) {
                float dot = acc[r];
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
                }
                if (lane == 0) {
                    *dst = dot;
                }
            }
        }
    }

    if constexpr (WARPS_PER_CTA == 1) {
        es_internal::es_pdl_trigger_warp();
    } else {
        es_internal::es_pdl_trigger();
    }
}

// Single-warp (32-thread, 0-__syncthreads()) register-resident top-K + softmax for decode rows = 1..8 (1 CTA per row).
// For num_experts <= 512, each lane holds up to 16 expert logits in registers with a 16-bit alive bitmask;
// each top-K iteration runs a 5-step warp shuffle reduction with zero block barriers.


__global__ __launch_bounds__(32) void moe_topk_select_warp_splitk_f32_kernel(
    const float* __restrict__ partials,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t has_shared,
    int32_t norm_topk_prob,
    float conf_prune_thresh,
    int32_t lda_enabled,
    int32_t split_k)
{
    __shared__ float sh_top_v[kRouterFastMaxTopK];
    __shared__ int32_t sh_top_i[kRouterFastMaxTopK];

    int r = (int)blockIdx.x;
    if (r >= rows) {
        es_internal::es_pdl_wait();
        es_internal::es_pdl_trigger_warp();
        return;
    }

    int lane = (int)threadIdx.x;

    const float* partials_row_base = partials + (int64_t)(r * split_k) * kRouterPartialStride;
    int32_t* ids_out = out_expert_ids + (int64_t)r * out_stride;
    float* wts_out = out_weights + (int64_t)r * out_stride;

    es_internal::es_pdl_wait();

    float sg_val = 0.0f;
    if (lane == 0 && has_shared) {
        float sg_dot = 0.0f;
        if (split_k == 1) {
            sg_dot = partials_row_base[num_experts];
        } else {
            for (int sk = 0; sk < split_k; ++sk) {
                sg_dot += partials_row_base[sk * kRouterPartialStride + num_experts];
            }
        }
        sg_val = __fdividef(1.0f, 1.0f + moe_ex2_approx((-sg_dot) * MOE_LOG2E));
    }

    float sum_all_e = 0.0f;
    float max_l = -FLT_MAX;
    int my_id = -1;
    float my_val = -FLT_MAX;
    float my_ev = 0.0f;
    float sum_e = 0.0f;

    if (num_experts <= 512) {
        float vals[16];
        uint32_t alive_mask = 0u;
        float lane_best_v = -FLT_MAX;
        int lane_best_slot = -1, lane_best_e = -1;
        const bool use_vec4 = ((num_experts & 3) == 0);
        const int n4 = num_experts >> 2;
        if (use_vec4) {
            const float4* p4 = reinterpret_cast<const float4*>(partials_row_base);
            const int stride4 = kRouterPartialStride >> 2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v_idx = j * 32 + lane;
                if (v_idx < n4) {
                    int base_e = v_idx * 4;
                    float4 v4 = p4[v_idx];
                    #pragma unroll 1
                    for (int sk = 1; sk < split_k; ++sk) {
                        float4 b = p4[sk * stride4 + v_idx];
                        v4.x += b.x;
                        v4.y += b.y;
                        v4.z += b.z;
                        v4.w += b.w;
                    }
                    float vv[4] = { isnan(v4.x) ? -FLT_MAX : v4.x, isnan(v4.y) ? -FLT_MAX : v4.y,
                                    isnan(v4.z) ? -FLT_MAX : v4.z, isnan(v4.w) ? -FLT_MAX : v4.w };
                    alive_mask |= (0xFu << (j * 4));
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        int slot = j * 4 + s, e = base_e + s;
                        vals[slot] = vv[s];
                        if (lane_best_slot < 0 || vv[s] > lane_best_v || (vv[s] == lane_best_v && e < lane_best_e)) {
                            lane_best_v = vv[s];
                            lane_best_slot = slot;
                            lane_best_e = e;
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int e = lane + i * 32;
                if (e < num_experts) {
                    float v = partials_row_base[e];
                    #pragma unroll 1
                    for (int sk = 1; sk < split_k; ++sk) v += partials_row_base[sk * kRouterPartialStride + e];
                    if (isnan(v)) v = -FLT_MAX;
                    vals[i] = v;
                    alive_mask |= (1u << i);
                    if (lane_best_slot < 0 || v > lane_best_v || (v == lane_best_v && e < lane_best_e)) {
                        lane_best_v = v;
                        lane_best_slot = i;
                        lane_best_e = e;
                    }
                }
            }
        }

        uint64_t lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;
        for (int k = 0; k < top_k; ++k) {
            uint64_t best = lane_best_key;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, m);
                best = (other > best) ? other : best;
            }
            if (k == 0) max_l = (best != 0ull) ? moe_ordered_u32_to_f32((uint32_t)(best >> 16)) : -FLT_MAX;
            if (lane == k && best != 0ull) {
                my_val = moe_ordered_u32_to_f32((uint32_t)(best >> 16));
                my_id = (int)(0xFFFFu - (uint32_t)(best & 0xFFFFu));
            }
            if (lane_best_key == best && lane_best_slot >= 0) {
                alive_mask &= ~(1u << lane_best_slot);
                if (k + 1 < top_k) {
                    lane_best_v = -FLT_MAX;
                    lane_best_slot = -1;
                    lane_best_e = -1;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        if ((alive_mask >> i) & 1u) {
                            int e = use_vec4 ? (((i >> 2) * 32 + lane) * 4 + (i & 3)) : (lane + i * 32);
                            float v = vals[i];
                            if (lane_best_slot < 0 || v > lane_best_v || (v == lane_best_v && e < lane_best_e)) {
                                lane_best_v = v;
                                lane_best_slot = i;
                                lane_best_e = e;
                            }
                        }
                    }
                    lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;
                }
            }
        }

        my_ev = (lane < top_k && my_id >= 0) ? moe_ex2_approx((my_val - max_l) * MOE_LOG2E) : 0.0f;
        sum_e = my_ev;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);

        if (!norm_topk_prob) {
            float lsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) if ((alive_mask >> i) & 1u) lsum += moe_ex2_approx((vals[i] - max_l) * MOE_LOG2E);
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            sum_all_e = lsum + sum_e;
        }
    } else {
        // 32-thread stride fallback for num_experts > 512 (zero __syncthreads()).
        for (int k = 0; k < top_k; ++k) {
            float bv = -FLT_MAX;
            int bi = -1;
            for (int e = lane; e < num_experts; e += 32) {
                bool used = false;
                for (int p = 0; p < k; ++p) {
                    if (e == sh_top_i[p]) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    float v = 0.0f;
                    if (split_k == 1) {
                        v = partials_row_base[e];
                    } else {
                        for (int sk = 0; sk < split_k; ++sk) {
                            v += partials_row_base[sk * kRouterPartialStride + e];
                        }
                    }
                    if (bi < 0 || v > bv || (v == bv && e < bi)) {
                        bv = v;
                        bi = e;
                    }
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sh_top_v[k] = bv;
                sh_top_i[k] = bi;
            }
            __syncwarp();
        }
        max_l = sh_top_v[0];
        if (lane < top_k) {
            my_id = sh_top_i[lane];
            my_val = sh_top_v[lane];
        }

        my_ev = (lane < top_k && my_id >= 0) ? moe_ex2_approx((my_val - max_l) * MOE_LOG2E) : 0.0f;
        sum_e = my_ev;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);
        }

        if (!norm_topk_prob) {
            float lsum = 0.0f;
            for (int e = lane; e < num_experts; e += 32) {
                float v = 0.0f;
                if (split_k == 1) {
                    v = partials_row_base[e];
                } else {
                    for (int sk = 0; sk < split_k; ++sk) {
                        v += partials_row_base[sk * kRouterPartialStride + e];
                    }
                }
                lsum += moe_ex2_approx((v - max_l) * MOE_LOG2E);
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            }
            sum_all_e = lsum;
        }
    }

    float denom = norm_topk_prob ? sum_e : sum_all_e;
    float inv_sum = __fdividef(1.0f, denom + 1e-20f);
    float my_w = (lane < top_k) ? (my_ev * inv_sum) : 0.0f;

    if (conf_prune_thresh > 0.0f && top_k > 2) {
        if (lane < top_k) {
            sh_top_i[lane] = my_id;
            sh_top_v[lane] = my_w;
        }
        __syncwarp();
        if (lane == 0) {
            float tot_w = 0.0f;
            for (int k = 0; k < top_k; ++k) tot_w += sh_top_v[k];
            moe_apply_conf_prune(sh_top_i, sh_top_v, top_k, tot_w, conf_prune_thresh, lda_enabled);
        }
        __syncwarp();
        if (lane < top_k) {
            my_id = sh_top_i[lane];
            my_w = sh_top_v[lane];
        }
    }

    if (lane < top_k) {
        ids_out[lane] = my_id;
        wts_out[lane] = my_w;
    }

    if (lane == 0) {
        if (has_shared && out_shared_gate != nullptr) {
            out_shared_gate[r] = sg_val;
        }
        if (append_shared) {
            if (has_shared) {
                ids_out[top_k] = num_experts;
                wts_out[top_k] = sg_val;
            } else {
                ids_out[top_k] = -1;
                wts_out[top_k] = 0.0f;
            }
        }
    }

    es_internal::es_pdl_trigger_warp();
}

// Single-kernel split_k=1 multi-CTA router GEMV + last-CTA inline warp top-k for decode rows = 1..16.
// Eliminates the second kernel launch and inter-kernel grid barrier while keeping L2-coherent __ldcg reads.
template <int MAX_R, int WARPS_PER_CTA = 2>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 1) void moe_router_gemv_topk_fused_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    const half* __restrict__ shared_gate_w_f16,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    unsigned int* __restrict__ done_counter,
    float* __restrict__ partials,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t has_shared,
    int32_t norm_topk_prob,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    __shared__ int sh_is_last;
    __shared__ float sh_top_v[WARPS_PER_CTA][kRouterFastMaxTopK];
    __shared__ int32_t sh_top_i[WARPS_PER_CTA][kRouterFastMaxTopK];

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int e = (int)blockIdx.x * WARPS_PER_CTA + warp;

    const half* w_row = nullptr;
    if (e < num_experts) {
        w_row = gate_w_f16 + (int64_t)e * hidden_dim;
    } else if (e == num_experts && has_shared && shared_gate_w_f16) {
        w_row = shared_gate_w_f16;
    }

    bool vec8_ok = (w_row != nullptr) &&
                   ((hidden_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(hidden_f16) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
    int n8 = hidden_dim >> 3;
    const int c0 = lane;
    uint4 pre_wv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pre_wv1 = make_uint4(0u, 0u, 0u, 0u);
    if (vec8_ok && c0 < n8) {
        const uint4* w4_pre = reinterpret_cast<const uint4*>(w_row);
        pre_wv0 = __ldcs(w4_pre + c0);
        if constexpr (MAX_R == 1) {
            if (c0 + 32 < n8) {
                pre_wv1 = __ldcs(w4_pre + c0 + 32);
            }
        }
    }

    es_internal::es_pdl_wait();

    if (w_row != nullptr) {
        float acc[MAX_R];
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) acc[r] = 0.0f;

        if (vec8_ok) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
            const uint4* h4 = reinterpret_cast<const uint4*>(hidden_f16);
            if constexpr (MAX_R == 1) {
                float a0 = 0.0f, a1 = 0.0f;
                int c = c0;
                uint4 wv0 = pre_wv0;
                uint4 wv1 = pre_wv1;
                for (; c + 32 < n8; c += 64) {
                    uint4 hv0 = h4[c];
                    uint4 hv1 = h4[c + 32];
                    uint4 nxt0 = (c + 64 < n8) ? __ldcs(w4 + c + 64) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 nxt1 = (c + 96 < n8) ? __ldcs(w4 + c + 96) : make_uint4(0u, 0u, 0u, 0u);
                    {
                        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv0.x), *reinterpret_cast<const half2*>(&wv0.x));
                        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv0.y), *reinterpret_cast<const half2*>(&wv0.y));
                        p0 = __hfma2(*reinterpret_cast<const half2*>(&hv0.z), *reinterpret_cast<const half2*>(&wv0.z), p0);
                        p1 = __hfma2(*reinterpret_cast<const half2*>(&hv0.w), *reinterpret_cast<const half2*>(&wv0.w), p1);
                        float2 pf = __half22float2(__hadd2(p0, p1));
                        a0 += pf.x + pf.y;
                    }
                    {
                        half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv1.x), *reinterpret_cast<const half2*>(&wv1.x));
                        half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv1.y), *reinterpret_cast<const half2*>(&wv1.y));
                        p0 = __hfma2(*reinterpret_cast<const half2*>(&hv1.z), *reinterpret_cast<const half2*>(&wv1.z), p0);
                        p1 = __hfma2(*reinterpret_cast<const half2*>(&hv1.w), *reinterpret_cast<const half2*>(&wv1.w), p1);
                        float2 pf = __half22float2(__hadd2(p0, p1));
                        a1 += pf.x + pf.y;
                    }
                    wv0 = nxt0;
                    wv1 = nxt1;
                }
                if (c < n8) {
                    uint4 hv0 = h4[c];
                    half2 p0 = __hmul2(*reinterpret_cast<const half2*>(&hv0.x), *reinterpret_cast<const half2*>(&wv0.x));
                    half2 p1 = __hmul2(*reinterpret_cast<const half2*>(&hv0.y), *reinterpret_cast<const half2*>(&wv0.y));
                    p0 = __hfma2(*reinterpret_cast<const half2*>(&hv0.z), *reinterpret_cast<const half2*>(&wv0.z), p0);
                    p1 = __hfma2(*reinterpret_cast<const half2*>(&hv0.w), *reinterpret_cast<const half2*>(&wv0.w), p1);
                    float2 pf = __half22float2(__hadd2(p0, p1));
                    a0 += pf.x + pf.y;
                }
                acc[0] = a0 + a1;
            } else {
                uint4 wv = pre_wv0;
                const uint4* wp = w4 + c0;
                const uint4* hp = h4 + c0;
                #pragma unroll 1
                for (int c = c0; c < n8; c += 32, wp += 32, hp += 32) {
                    uint4 wv_nxt = (c + 32 < n8) ? __ldcs(wp + 32) : make_uint4(0u, 0u, 0u, 0u);
                    const half2 w0 = *reinterpret_cast<const half2*>(&wv.x);
                    const half2 w1 = *reinterpret_cast<const half2*>(&wv.y);
                    const half2 w2 = *reinterpret_cast<const half2*>(&wv.z);
                    const half2 w3 = *reinterpret_cast<const half2*>(&wv.w);
                    const uint4* hr = hp;
                    #pragma unroll
                    for (int r = 0; r < MAX_R; ++r) {
                        if (r < rows) {
                            uint4 hv = *hr;
                            const half2 h0 = *reinterpret_cast<const half2*>(&hv.x);
                            const half2 h1 = *reinterpret_cast<const half2*>(&hv.y);
                            const half2 h2 = *reinterpret_cast<const half2*>(&hv.z);
                            const half2 h3 = *reinterpret_cast<const half2*>(&hv.w);
                            half2 p0 = __hmul2(h0, w0);
                            half2 p1 = __hmul2(h1, w1);
                            p0 = __hfma2(h2, w2, p0);
                            p1 = __hfma2(h3, w3, p1);
                            float2 pf = __half22float2(__hadd2(p0, p1));
                            acc[r] += pf.x + pf.y;
                        }
                        hr += n8;
                    }
                    wv = wv_nxt;
                }
            }
        } else {
            #pragma unroll 1
            for (int d = lane; d < hidden_dim; d += 32) {
                float wf = __half2float(w_row[d]);
                #pragma unroll
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < rows) acc[r] = fmaf(__half2float(hidden_f16[(int64_t)r * hidden_dim + d]), wf, acc[r]);
                }
            }
        }

        float* dst = partials + e;
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r, dst += kRouterPartialStride) {
            if (r < rows) {
                float dot = acc[r];
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
                }
                if (lane == 0) {
                    *dst = dot;
                }
            }
        }
    }

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
    if (warp == 0) {
        __threadfence();
    }
#endif
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        unsigned int prev;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                     : "=r"(prev) : "l"(&done_counter[0]), "r"(1u) : "memory");
#else
        __threadfence();
        unsigned int prev = atomicAdd(&done_counter[0], 1u);
#endif
        bool is_last = (prev + 1u == gridDim.x);
        if (is_last) atomicExch(&done_counter[0], 0u);
        sh_is_last = is_last ? 1 : 0;
    }
    __syncthreads();

    if (!sh_is_last) {
        es_internal::es_pdl_trigger();
        return;
    }

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
    __threadfence();
#endif

    float* top_v = sh_top_v[warp];
    int32_t* top_i = sh_top_i[warp];

    for (int r = warp; r < rows; r += WARPS_PER_CTA) {
        const float* partials_row_base = partials + (int64_t)r * kRouterPartialStride;
        int32_t* ids_out = out_expert_ids + (int64_t)r * out_stride;
        float* wts_out = out_weights + (int64_t)r * out_stride;

        float sg_val = 0.0f;
        if (lane == 0 && has_shared) {
            float sg_dot = __ldcg(&partials_row_base[num_experts]);
            sg_val = __fdividef(1.0f, 1.0f + moe_ex2_approx((-sg_dot) * MOE_LOG2E));
        }

        float sum_all_e = 0.0f;
        float max_l = -FLT_MAX;
        int my_id = -1;
        float my_val = -FLT_MAX;
        float my_ev = 0.0f;
        float sum_e = 0.0f;

        if (num_experts <= 512) {
            float vals[16];
            uint32_t alive_mask = 0u;
            float lane_best_v = -FLT_MAX;
            int lane_best_slot = -1, lane_best_e = -1;
            const bool use_vec4 = ((num_experts & 3) == 0);
            const int n4 = num_experts >> 2;
            if (use_vec4) {
                const float4* p4_0 = reinterpret_cast<const float4*>(partials_row_base);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int v_idx = j * 32 + lane;
                    if (v_idx < n4) {
                        int base_e = v_idx * 4;
                        float4 v4 = __ldcg(p4_0 + v_idx);
                        float vv[4] = { isnan(v4.x) ? -FLT_MAX : v4.x, isnan(v4.y) ? -FLT_MAX : v4.y,
                                        isnan(v4.z) ? -FLT_MAX : v4.z, isnan(v4.w) ? -FLT_MAX : v4.w };
                        alive_mask |= (0xFu << (j * 4));
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            int slot = j * 4 + s, ex = base_e + s;
                            vals[slot] = vv[s];
                            if (lane_best_slot < 0 || vv[s] > lane_best_v || (vv[s] == lane_best_v && ex < lane_best_e)) {
                                lane_best_v = vv[s];
                                lane_best_slot = slot;
                                lane_best_e = ex;
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int ex = lane + i * 32;
                    if (ex < num_experts) {
                        float v = __ldcg(&partials_row_base[ex]);
                        if (isnan(v)) v = -FLT_MAX;
                        vals[i] = v;
                        alive_mask |= (1u << i);
                        if (lane_best_slot < 0 || v > lane_best_v || (v == lane_best_v && ex < lane_best_e)) {
                            lane_best_v = v;
                            lane_best_slot = i;
                            lane_best_e = ex;
                        }
                    }
                }
            }

            uint64_t lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;
            for (int k = 0; k < top_k; ++k) {
                uint64_t best = lane_best_key;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, m);
                    best = (other > best) ? other : best;
                }
                if (k == 0) max_l = (best != 0ull) ? moe_ordered_u32_to_f32((uint32_t)(best >> 16)) : -FLT_MAX;
                if (lane == k && best != 0ull) {
                    my_val = moe_ordered_u32_to_f32((uint32_t)(best >> 16));
                    my_id = (int)(0xFFFFu - (uint32_t)(best & 0xFFFFu));
                }
                if (lane_best_key == best && lane_best_slot >= 0) {
                    alive_mask &= ~(1u << lane_best_slot);
                    if (k + 1 < top_k) {
                        lane_best_v = -FLT_MAX;
                        lane_best_slot = -1;
                        lane_best_e = -1;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            if ((alive_mask >> i) & 1u) {
                                int ex = use_vec4 ? (((i >> 2) * 32 + lane) * 4 + (i & 3)) : (lane + i * 32);
                                float v = vals[i];
                                if (lane_best_slot < 0 || v > lane_best_v || (v == lane_best_v && ex < lane_best_e)) {
                                    lane_best_v = v;
                                    lane_best_slot = i;
                                    lane_best_e = ex;
                                }
                            }
                        }
                        lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;
                    }
                }
            }

            my_ev = (lane < top_k && my_id >= 0) ? moe_ex2_approx((my_val - max_l) * MOE_LOG2E) : 0.0f;
            sum_e = my_ev;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);

            if (!norm_topk_prob) {
                float lsum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) if ((alive_mask >> i) & 1u) lsum += moe_ex2_approx((vals[i] - max_l) * MOE_LOG2E);
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
                sum_all_e = lsum + sum_e;
            }
        } else {
            for (int k = 0; k < top_k; ++k) {
                float bv = -FLT_MAX;
                int bi = -1;
                for (int ex = lane; ex < num_experts; ex += 32) {
                    bool used = false;
                    for (int p = 0; p < k; ++p) {
                        if (ex == top_i[p]) {
                            used = true;
                            break;
                        }
                    }
                    if (!used) {
                        float v = __ldcg(&partials_row_base[ex]);
                        if (bi < 0 || v > bv || (v == bv && ex < bi)) {
                            bv = v;
                            bi = ex;
                        }
                    }
                }
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
                    int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
                    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    top_v[k] = bv;
                    top_i[k] = bi;
                }
                __syncwarp();
            }
            max_l = top_v[0];
            if (lane < top_k) {
                my_id = top_i[lane];
                my_val = top_v[lane];
            }

            my_ev = (lane < top_k && my_id >= 0) ? moe_ex2_approx((my_val - max_l) * MOE_LOG2E) : 0.0f;
            sum_e = my_ev;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);
            }

            if (!norm_topk_prob) {
                float lsum = 0.0f;
                for (int ex = lane; ex < num_experts; ex += 32) {
                    float v = __ldcg(&partials_row_base[ex]);
                    lsum += moe_ex2_approx((v - max_l) * MOE_LOG2E);
                }
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
                }
                sum_all_e = lsum;
            }
        }

        float denom = norm_topk_prob ? sum_e : sum_all_e;
        float inv_sum = __fdividef(1.0f, denom + 1e-20f);
        float my_w = (lane < top_k) ? (my_ev * inv_sum) : 0.0f;

        if (conf_prune_thresh > 0.0f && top_k > 2) {
            if (lane < top_k) {
                top_i[lane] = my_id;
                top_v[lane] = my_w;
            }
            __syncwarp();
            if (lane == 0) {
                float tot_w = 0.0f;
                for (int k = 0; k < top_k; ++k) tot_w += top_v[k];
                moe_apply_conf_prune(top_i, top_v, top_k, tot_w, conf_prune_thresh, lda_enabled);
            }
            __syncwarp();
            if (lane < top_k) {
                my_id = top_i[lane];
                my_w = top_v[lane];
            }
        }

        if (lane < top_k) {
            ids_out[lane] = my_id;
            wts_out[lane] = my_w;
        }

        if (lane == 0) {
            if (has_shared && out_shared_gate != nullptr) {
                out_shared_gate[r] = sg_val;
            }
            if (append_shared) {
                if (has_shared) {
                    ids_out[top_k] = num_experts;
                    wts_out[top_k] = sg_val;
                } else {
                    ids_out[top_k] = -1;
                    wts_out[top_k] = 0.0f;
                }
            }
        }
    }

    __syncthreads();
    es_internal::es_pdl_trigger();
}

// Lean single-kernel fused router GEMV + last-CTA warp top-k for rows == 1, num_experts <= 512.
// Uses 4 warps/CTA (128 threads), split_k = 2, and compile-time NORM_TOPK/HAS_PRUNE specialization.

// Single-kernel Fused Tensor-Core MMA Router (m16n8k16) + Last-CTA 8-Warp Parallel Top-K for rows = 2..8.
// Replaces the 2-kernel splitk_v2 + topk_select pair for num_experts <= 512, (hidden_dim & 15) == 0, top_k <= 32.

// Warp-per-row 0-barrier top-k selection for prefill / batched rows (4 rows per CTA).
// Uses 0 dynamic SMEM when num_experts <= 512 (register-resident) and 4 * num_experts floats otherwise.

}  // namespace

namespace es_internal_moe_route {

es_status_t launch_moe_route_splitk_or_fused(
    const void* hidden_f16, const void* gate_w_f16, const half* sg_w,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t out_stride, int32_t append_shared, int32_t hs, int32_t norm_topk_prob,
    float conf_prune_thresh, int32_t lda_enabled, cudaStream_t cu_stream)
{
    int32_t total_warps = num_experts + hs;
    float* d_partials = moe_router_get_partials_stream(cu_stream);
    if (!d_partials) return ES_ERR_CUDA;
    if (rows < 4) {
        unsigned int* d_done = moe_router_get_done_stream(cu_stream);
        if (!d_done) return ES_ERR_CUDA;
        dim3 grid((unsigned int)((total_warps + 1) / 2), 1u, 1u);
        auto launch_fused = [&](auto kfn) {
            return es_internal::launch_kernel_pdl(kfn, grid, dim3(64u, 1u, 1u), 0, cu_stream,
                (const half*)hidden_f16, (const half*)gate_w_f16, sg_w,
                out_expert_ids, out_weights, out_shared_gate, d_done, d_partials,
                rows, hidden_dim, num_experts, top_k, out_stride,
                append_shared, hs, norm_topk_prob, conf_prune_thresh, lda_enabled);
        };
        cudaError_t err = (rows == 1) ? launch_fused(moe_router_gemv_topk_fused_kernel<1, 2>)
                                      : launch_fused(moe_router_gemv_topk_fused_kernel<4, 2>);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    const int32_t split_k = kRouterSplitK;
    dim3 gemv_grid((unsigned int)((total_warps + 1) / 2), (unsigned int)split_k, 1u);
    auto launch_splitk = [&](auto kfn) {
        return es_internal::launch_kernel_pdl(kfn, gemv_grid, dim3(64u, 1u, 1u), 0, cu_stream,
            (const half*)hidden_f16, (const half*)gate_w_f16, sg_w, d_partials,
            rows, hidden_dim, num_experts, hs, split_k);
    };
    cudaError_t err = (rows <= 4) ? launch_splitk(moe_router_gemv_splitk_v2_kernel<4, 2>)
                    : (rows <= 8) ? launch_splitk(moe_router_gemv_splitk_v2_kernel<8, 2>)
                                  : launch_splitk(moe_router_gemv_splitk_v2_kernel<16, 2>);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = es_internal::launch_kernel_pdl(
        moe_topk_select_warp_splitk_f32_kernel, dim3((unsigned int)rows, 1u, 1u), dim3(32u, 1u, 1u), 0, cu_stream,
        (const float*)d_partials, out_expert_ids, out_weights, out_shared_gate,
        rows, num_experts, top_k, out_stride,
        append_shared, hs, norm_topk_prob, conf_prune_thresh, lda_enabled, split_k);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // namespace es_internal_moe_route
