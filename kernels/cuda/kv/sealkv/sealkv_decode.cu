#include "sealkv_decode_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include <atomic>
#include <mutex>

using namespace es_internal_sealkv;

namespace {

static std::atomic<int32_t> g_sealkv_max_splits{0};

struct SealKvSplitScratch {
    float m[SPLITKV_MAX_ROW_SPLITS * SPLITKV_MAX_QH];
    float l[SPLITKV_MAX_ROW_SPLITS * SPLITKV_MAX_QH];
    alignas(16) float o[SPLITKV_MAX_ROW_SPLITS * SPLITKV_MAX_QH * SPLITKV_MAX_HD];
};

SealKvSplitScratch* get_splitkv_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<SealKvSplitScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, false, stream);
}


template <int MAX_HEAD_DIM, bool MULTI_ROW_CAUSAL = false, bool TREE_MASK = false, bool FUSED_SINGLE_SPLIT = false>
__global__ void nvfp4_paged_decode_gqa_splitkv_part_kernel(
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    EsGraphDesc desc,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* __restrict__ d_topk_indices,
    int32_t top_k,
    int32_t num_splits,
    int32_t mr_rows = 1,
    const uint16_t* __restrict__ d_tree_mask = nullptr,
    const half* __restrict__ gate_buf = nullptr,
    const half* __restrict__ o_suh = nullptr,
    half* out_had = nullptr,
    SealKvSplitScratch* __restrict__ ws = nullptr)
{
    sealkv_pdl_wait();
    constexpr int ELEMS = MAX_HEAD_DIM / 32;
    constexpr int PAIRS = ELEMS / 2;
    constexpr int TILE_T = 16;

    // 16 KB for MAX_HEAD_DIM=256 (8 KB for MAX_HEAD_DIM=128).
    // Scaled E2M1 * E4M3 values are exact in FP16, so K and V are decoded once
    // per tile into shared memory and reused across all G query heads.
    __shared__ alignas(16) half sh_k[TILE_T][MAX_HEAD_DIM];
    __shared__ alignas(16) half sh_v[TILE_T][MAX_HEAD_DIM];

    const int q_row = blockIdx.x;
    const int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
    const int batch_row = (desc.active_rows > 1 && extra > 0) ? (q_row / extra) : 0;
    const int t_in_lane = (desc.active_rows > 1 && extra > 0) ? (q_row - batch_row * extra) : q_row;
    const int row = (MULTI_ROW_CAUSAL || TREE_MASK) ? batch_row : q_row;
    if ((MULTI_ROW_CAUSAL || TREE_MASK) ? (q_row >= mr_rows) : (row >= desc.active_rows)) {
        sealkv_pdl_trigger();
        return;
    }
    const int kvh = blockIdx.y;
    const int split_id = blockIdx.z;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int nw = blockDim.y;
    const int g_ratio = num_q_heads / num_kv_heads;
    const int qh = kvh * g_ratio + warp_id;
    const bool owns_q = (warp_id < g_ratio);
    const int slot = q_row * num_splits + split_id;

    int seqlen = 0;
    int base_kv = 0;
    uint16_t row_mask = 0xFFFFu;
    if constexpr (TREE_MASK) {
        int total_kv = desc.d_cache_seqlens[0] + extra;
        base_kv = total_kv - mr_rows;
        seqlen = total_kv;
        row_mask = d_tree_mask[q_row];
    } else if constexpr (MULTI_ROW_CAUSAL) {
        seqlen = (desc.active_rows > 1 && extra > 0)
            ? (desc.d_cache_seqlens[batch_row] + t_in_lane + 1)
            : (desc.d_cache_seqlens[0] + extra - mr_rows + q_row + 1);
    } else {
        seqlen = desc.d_cache_seqlens[row] + desc.extra_tokens;
    }
    if (seqlen <= 0) {
        if constexpr (FUSED_SINGLE_SPLIT) {
            if (owns_q) {
                const int64_t q_base = ((int64_t)q_row * num_q_heads + qh) * head_dim;
                for (int d = lane; d < head_dim; d += 32) {
                    out_had[q_base + d] = __float2half(0.0f);
                }
            }
        }
        sealkv_pdl_trigger();
        return;
    }

    const int top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
    const int eff_splits = compute_eff_splits(seqlen, desc.max_seq_pages, page_size, top_k_active, num_splits);
    if (split_id >= eff_splits) {
        sealkv_pdl_trigger();
        return;
    }

    const int n_pages = min((seqlen + page_size - 1) / page_size, desc.max_seq_pages);
    const bool use_topk = (top_k_active > 0 && top_k < n_pages);
    const int loop_n = use_topk ? top_k : n_pages;
    const int total_vtoks = use_topk ? (loop_n * page_size) : min(seqlen, n_pages * page_size);

    const int base_t = total_vtoks / eff_splits;
    const int rem_t = total_vtoks - base_t * eff_splits;
    const int vtok_start = split_id * base_t + min(split_id, rem_t);
    const int vtok_end = vtok_start + base_t + (split_id < rem_t ? 1 : 0);

    if (vtok_start >= vtok_end) {
        if constexpr (FUSED_SINGLE_SPLIT) {
            if (owns_q) {
                const int64_t q_base = ((int64_t)q_row * num_q_heads + qh) * head_dim;
                for (int d = lane; d < head_dim; d += 32) {
                    out_had[q_base + d] = __float2half(0.0f);
                }
            }
        } else if (owns_q && lane == 0) {
            const int part_idx = qh * SPLITKV_MAX_ROW_SPLITS + slot;
            ws->m[part_idx] = -1e30f;
            ws->l[part_idx] = 0.0f;
        }
        sealkv_pdl_trigger();
        return;
    }

    const int d_base = lane * ELEMS;
    const bool vec_ok = ((head_dim & (ELEMS - 1)) == 0);
    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;

    float2 qv[PAIRS];
    float2 o_acc[PAIRS];
    #pragma unroll
    for (int b = 0; b < PAIRS; ++b) {
        qv[b] = make_float2(0.0f, 0.0f);
        o_acc[b] = make_float2(0.0f, 0.0f);
    }
    if (owns_q) {
        const int64_t q_base = ((int64_t)q_row * num_q_heads + qh) * head_dim;
        if (vec_ok) {
            if (d_base < head_dim) {
                if constexpr (ELEMS == 8) {
                    uint4 qu = *reinterpret_cast<const uint4*>(q + q_base + d_base);
                    const half2* qh2 = reinterpret_cast<const half2*>(&qu);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        float2 qf = __half22float2(qh2[b]);
                        qv[b] = make_float2(qf.x * sm_scale_log2, qf.y * sm_scale_log2);
                    }
                } else {
                    uint2 qu = *reinterpret_cast<const uint2*>(q + q_base + d_base);
                    const half2* qh2 = reinterpret_cast<const half2*>(&qu);
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        float2 qf = __half22float2(qh2[b]);
                        qv[b] = make_float2(qf.x * sm_scale_log2, qf.y * sm_scale_log2);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int b = 0; b < PAIRS; ++b) {
                int d0 = d_base + b * 2;
                int d1 = d0 + 1;
                qv[b].x = (d0 < head_dim) ? (__half2float(q[q_base + d0]) * sm_scale_log2) : 0.0f;
                qv[b].y = (d1 < head_dim) ? (__half2float(q[q_base + d1]) * sm_scale_log2) : 0.0f;
            }
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const int blocks_per_head = head_dim / 16;
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
    const int64_t pk_tok_stride = (int64_t)num_kv_heads * (head_dim / 2);
    const int64_t sc_tok_stride = (int64_t)num_kv_heads * blocks_per_head;
    const int64_t pk_kvh_off = (int64_t)kvh * (head_dim / 2);
    const int64_t sc_kvh_off = (int64_t)kvh * blocks_per_head;

    // Resolve page bounds once outside the loop (zero per-iteration integer division).
    const int pi_start = vtok_start / page_size;
    const int t_first = vtok_start - pi_start * page_size;
    const int pi_last = (vtok_end - 1) / page_size;
    const int t_last_end = vtok_end - pi_last * page_size;
    const int bt_step = (nw <= 8) ? ((TILE_T / nw) * nw) : nw;

    for (int pi = pi_start; pi <= pi_last; ++pi) {
        const int p = use_topk ? d_topk_indices[(int64_t)row * top_k + pi] : pi;
        if (p < 0 || p >= n_pages) continue;
        const int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p];
        if (phys < 0) continue;
        const int page_tok_end = min(page_size, seqlen - p * page_size);
        const int t_start = (pi == pi_start) ? t_first : 0;
        const int t_end = min(page_tok_end, (pi == pi_last) ? t_last_end : page_size);
        if (t_start >= t_end) continue;

        const int fp16_slot = (page_fp16_slot && sealkv_fp16) ? page_fp16_slot[phys] : -1;
        float q_km_dot = 0.0f;

        if (fp16_slot < 0 && k_mean != nullptr) {
            // Load physical page k_mean once into sh_k[0] and share across all G query heads.
            if (warp_id == 0) {
                const int64_t km_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim;
                if (vec_ok) {
                    if (d_base < head_dim) {
                        if constexpr (ELEMS == 8) {
                            *reinterpret_cast<uint4*>(&sh_k[0][d_base]) =
                                *reinterpret_cast<const uint4*>(k_mean + km_base + d_base);
                        } else {
                            *reinterpret_cast<uint2*>(&sh_k[0][d_base]) =
                                *reinterpret_cast<const uint2*>(k_mean + km_base + d_base);
                        }
                    } else {
                        if constexpr (ELEMS == 8) {
                            *reinterpret_cast<uint4*>(&sh_k[0][d_base]) = make_uint4(0u, 0u, 0u, 0u);
                        } else {
                            *reinterpret_cast<uint2*>(&sh_k[0][d_base]) = make_uint2(0u, 0u);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int b = 0; b < PAIRS; ++b) {
                        int d0 = d_base + b * 2;
                        int d1 = d0 + 1;
                        half m0 = (d0 < head_dim) ? k_mean[km_base + d0] : __float2half(0.0f);
                        half m1 = (d1 < head_dim) ? k_mean[km_base + d1] : __float2half(0.0f);
                        *reinterpret_cast<half2*>(&sh_k[0][d0]) = __halves2half2(m0, m1);
                    }
                }
            }
            __syncthreads();
            if (owns_q) {
                float km_dot = 0.0f;
                if constexpr (ELEMS == 8) {
                    uint4 mu = *reinterpret_cast<const uint4*>(&sh_k[0][d_base]);
                    const half2* mh = reinterpret_cast<const half2*>(&mu);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        float2 mf = __half22float2(mh[b]);
                        km_dot = fmaf(qv[b].x, mf.x, km_dot);
                        km_dot = fmaf(qv[b].y, mf.y, km_dot);
                    }
                } else {
                    uint2 mu = *reinterpret_cast<const uint2*>(&sh_k[0][d_base]);
                    const half2* mh = reinterpret_cast<const half2*>(&mu);
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        float2 mf = __half22float2(mh[b]);
                        km_dot = fmaf(qv[b].x, mf.x, km_dot);
                        km_dot = fmaf(qv[b].y, mf.y, km_dot);
                    }
                }
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    km_dot += __shfl_xor_sync(0xFFFFFFFFu, km_dot, mask);
                }
                q_km_dot = km_dot;
            }
            __syncthreads();
        }

        const int64_t page_tok_base = (int64_t)phys * page_size;
        const int64_t k_plane = (fp16_slot >= 0) ? (((int64_t)fp16_slot * 2 + 0) * slot_plane_stride) : 0;
        const int64_t v_plane = (fp16_slot >= 0) ? (((int64_t)fp16_slot * 2 + 1) * slot_plane_stride) : 0;

        for (int t_tile = t_start; t_tile < t_end; t_tile += bt_step) {
            const int bt_valid = min(bt_step, t_end - t_tile);

            // Stage 1: cooperatively batch-load K/V + scales and decode once into sh_k/sh_v.
            if (fp16_slot >= 0) {
                for (int j = warp_id; j < bt_valid; j += nw) {
                    const int t = t_tile + j;
                    const int64_t tok_off = ((int64_t)t * num_kv_heads + kvh) * head_dim;
                    if (vec_ok) {
                        if (d_base < head_dim) {
                            if constexpr (ELEMS == 8) {
                                uint4 ku = *reinterpret_cast<const uint4*>(sealkv_fp16 + k_plane + tok_off + d_base);
                                uint4 vu = *reinterpret_cast<const uint4*>(sealkv_fp16 + v_plane + tok_off + d_base);
                                *reinterpret_cast<uint4*>(&sh_k[j][d_base]) = ku;
                                *reinterpret_cast<uint4*>(&sh_v[j][d_base]) = vu;
                            } else {
                                uint2 ku = *reinterpret_cast<const uint2*>(sealkv_fp16 + k_plane + tok_off + d_base);
                                uint2 vu = *reinterpret_cast<const uint2*>(sealkv_fp16 + v_plane + tok_off + d_base);
                                *reinterpret_cast<uint2*>(&sh_k[j][d_base]) = ku;
                                *reinterpret_cast<uint2*>(&sh_v[j][d_base]) = vu;
                            }
                        } else {
                            if constexpr (ELEMS == 8) {
                                *reinterpret_cast<uint4*>(&sh_k[j][d_base]) = make_uint4(0u, 0u, 0u, 0u);
                                *reinterpret_cast<uint4*>(&sh_v[j][d_base]) = make_uint4(0u, 0u, 0u, 0u);
                            } else {
                                *reinterpret_cast<uint2*>(&sh_k[j][d_base]) = make_uint2(0u, 0u);
                                *reinterpret_cast<uint2*>(&sh_v[j][d_base]) = make_uint2(0u, 0u);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int b = 0; b < PAIRS; ++b) {
                            int d0 = d_base + b * 2;
                            int d1 = d0 + 1;
                            half k0 = (d0 < head_dim) ? sealkv_fp16[k_plane + tok_off + d0] : __float2half(0.0f);
                            half k1 = (d1 < head_dim) ? sealkv_fp16[k_plane + tok_off + d1] : __float2half(0.0f);
                            half v0 = (d0 < head_dim) ? sealkv_fp16[v_plane + tok_off + d0] : __float2half(0.0f);
                            half v1 = (d1 < head_dim) ? sealkv_fp16[v_plane + tok_off + d1] : __float2half(0.0f);
                            *reinterpret_cast<half2*>(&sh_k[j][d0]) = __halves2half2(k0, k1);
                            *reinterpret_cast<half2*>(&sh_v[j][d0]) = __halves2half2(v0, v1);
                        }
                    }
                }
            } else {
                for (int j = warp_id; j < bt_valid; j += nw) {
                    const int t = t_tile + j;
                    const int64_t tok_pk_base = (page_tok_base + t) * pk_tok_stride + pk_kvh_off;
                    const int64_t tok_sc_base = (page_tok_base + t) * sc_tok_stride + sc_kvh_off;
                    if (vec_ok) {
                        if (d_base < head_dim) {
                            if constexpr (ELEMS == 8) {
                                // Issue all 4 global loads back-to-back before decode to overlap HBM latency.
                                const uint32_t k_pk4 = *reinterpret_cast<const uint32_t*>(k_nvfp4 + tok_pk_base + (d_base >> 1));
                                const uint32_t v_pk4 = *reinterpret_cast<const uint32_t*>(v_nvfp4 + tok_pk_base + (d_base >> 1));
                                const __nv_fp8_e4m3 ks_fp8 = k_scales[tok_sc_base + (d_base >> 4)];
                                const __nv_fp8_e4m3 vs_fp8 = v_scales[tok_sc_base + (d_base >> 4)];
                                const half2 ks_h2 = __half2half2(static_cast<half>(ks_fp8));
                                const half2 vs_h2 = __half2half2(static_cast<half>(vs_fp8));
                                *reinterpret_cast<uint4*>(&sh_k[j][d_base]) = decode_nvfp4_x8_v(k_pk4, ks_h2);
                                *reinterpret_cast<uint4*>(&sh_v[j][d_base]) = decode_nvfp4_x8_v(v_pk4, vs_h2);
                            } else {
                                const uint16_t k_pk2 = *reinterpret_cast<const uint16_t*>(k_nvfp4 + tok_pk_base + (d_base >> 1));
                                const uint16_t v_pk2 = *reinterpret_cast<const uint16_t*>(v_nvfp4 + tok_pk_base + (d_base >> 1));
                                const __nv_fp8_e4m3 ks_fp8 = k_scales[tok_sc_base + (d_base >> 4)];
                                const __nv_fp8_e4m3 vs_fp8 = v_scales[tok_sc_base + (d_base >> 4)];
                                const half2 ks_h2 = __half2half2(static_cast<half>(ks_fp8));
                                const half2 vs_h2 = __half2half2(static_cast<half>(vs_fp8));
                                *reinterpret_cast<uint2*>(&sh_k[j][d_base]) = decode_nvfp4_x4_v(k_pk2, ks_h2);
                                *reinterpret_cast<uint2*>(&sh_v[j][d_base]) = decode_nvfp4_x4_v(v_pk2, vs_h2);
                            }
                        } else {
                            if constexpr (ELEMS == 8) {
                                *reinterpret_cast<uint4*>(&sh_k[j][d_base]) = make_uint4(0u, 0u, 0u, 0u);
                                *reinterpret_cast<uint4*>(&sh_v[j][d_base]) = make_uint4(0u, 0u, 0u, 0u);
                            } else {
                                *reinterpret_cast<uint2*>(&sh_k[j][d_base]) = make_uint2(0u, 0u);
                                *reinterpret_cast<uint2*>(&sh_v[j][d_base]) = make_uint2(0u, 0u);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int b = 0; b < PAIRS; ++b) {
                            int d0 = d_base + b * 2;
                            int d1 = d0 + 1;
                            half2 kh = __floats2half2_rn(0.0f, 0.0f);
                            half2 vh = __floats2half2_rn(0.0f, 0.0f);
                            if (d0 < head_dim) {
                                int64_t pk_off = tok_pk_base + (d0 >> 1);
                                int64_t sc_off = tok_sc_base + (d0 >> 4);
                                uint8_t kb = k_nvfp4[pk_off];
                                uint8_t vb = v_nvfp4[pk_off];
                                __nv_fp8_e4m3 ks_fp8 = k_scales[sc_off];
                                __nv_fp8_e4m3 vs_fp8 = v_scales[sc_off];
                                kh = __hmul2(decode_e2m1x2(kb), __half2half2(static_cast<half>(ks_fp8)));
                                vh = __hmul2(decode_e2m1x2(vb), __half2half2(static_cast<half>(vs_fp8)));
                                if (d1 >= head_dim) {
                                    kh = __halves2half2(kh.x, __float2half(0.0f));
                                    vh = __halves2half2(vh.x, __float2half(0.0f));
                                }
                            }
                            *reinterpret_cast<half2*>(&sh_k[j][d0]) = kh;
                            *reinterpret_cast<half2*>(&sh_v[j][d0]) = vh;
                        }
                    }
                }
            }
            __syncthreads();

            // Stage 2: each warp scores its assigned Q head against all bt_valid decoded K/V tokens.
            if (owns_q) {
                for (int j = 0; j < bt_valid; ++j) {
                    if constexpr (TREE_MASK) {
                        const int pos = p * page_size + t_tile + j;
                        if (pos >= base_kv) {
                            const int k = pos - base_kv;
                            if (k >= 16 || (((row_mask >> k) & 1u) == 0u)) {
                                continue;
                            }
                        }
                    }
                    float dot = 0.0f;
                    float2 vf[PAIRS];
                    if constexpr (ELEMS == 8) {
                        uint4 ku = *reinterpret_cast<const uint4*>(&sh_k[j][d_base]);
                        uint4 vu = *reinterpret_cast<const uint4*>(&sh_v[j][d_base]);
                        const half2* kh = reinterpret_cast<const half2*>(&ku);
                        const half2* vh = reinterpret_cast<const half2*>(&vu);
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            float2 kf = __half22float2(kh[b]);
                            vf[b] = __half22float2(vh[b]);
                            dot = fmaf(qv[b].x, kf.x, dot);
                            dot = fmaf(qv[b].y, kf.y, dot);
                        }
                    } else {
                        uint2 ku = *reinterpret_cast<const uint2*>(&sh_k[j][d_base]);
                        uint2 vu = *reinterpret_cast<const uint2*>(&sh_v[j][d_base]);
                        const half2* kh = reinterpret_cast<const half2*>(&ku);
                        const half2* vh = reinterpret_cast<const half2*>(&vu);
                        #pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            float2 kf = __half22float2(kh[b]);
                            vf[b] = __half22float2(vh[b]);
                            dot = fmaf(qv[b].x, kf.x, dot);
                            dot = fmaf(qv[b].y, kf.y, dot);
                        }
                    }
                    #pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
                    }
                    const float score = dot + q_km_dot;
                    const float m_new = fmaxf(m_max, score);
                    const float alpha = exp2f(m_max - m_new);
                    const float w = exp2f(score - m_new);
                    l_sum = fmaf(l_sum, alpha, w);
                    #pragma unroll
                    for (int b = 0; b < PAIRS; ++b) {
                        o_acc[b].x = fmaf(w, vf[b].x, o_acc[b].x * alpha);
                        o_acc[b].y = fmaf(w, vf[b].y, o_acc[b].y * alpha);
                    }
                    m_max = m_new;
                }
            }
            __syncthreads();
        }
    }

    if constexpr (FUSED_SINGLE_SPLIT) {
        if constexpr (MAX_HEAD_DIM == 256) {
            __syncthreads();
        }
        if (owns_q) {
            const int64_t q_base = ((int64_t)q_row * num_q_heads + qh) * head_dim;
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            if constexpr (MAX_HEAD_DIM == 128) {
                const int64_t col_base = (int64_t)qh * head_dim + lane * 4;
                const int64_t g_off = q_base + lane * 4;
                float g0, g1, g2, g3;
                if ((reinterpret_cast<uintptr_t>(gate_buf + g_off) & 7u) == 0u) {
                    uint2 gv = *reinterpret_cast<const uint2*>(gate_buf + g_off);
                    float2 gp0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
                    float2 gp1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
                    g0 = gp0.x;
                    g1 = gp0.y;
                    g2 = gp1.x;
                    g3 = gp1.y;
                } else {
                    g0 = __half2float(gate_buf[g_off + 0]); g1 = __half2float(gate_buf[g_off + 1]);
                    g2 = __half2float(gate_buf[g_off + 2]); g3 = __half2float(gate_buf[g_off + 3]);
                }
                float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
                if (o_suh != nullptr) {
                    if ((reinterpret_cast<uintptr_t>(o_suh + col_base) & 7u) == 0u) {
                        uint2 sv = *reinterpret_cast<const uint2*>(o_suh + col_base);
                        float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                        float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                        s0 = sp0.x;
                        s1 = sp0.y;
                        s2 = sp1.x;
                        s3 = sp1.y;
                    } else {
                        s0 = __half2float(o_suh[col_base + 0]); s1 = __half2float(o_suh[col_base + 1]);
                        s2 = __half2float(o_suh[col_base + 2]); s3 = __half2float(o_suh[col_base + 3]);
                    }
                }
                float a0 = o_acc[0].x * inv_l;
                float a1 = o_acc[0].y * inv_l;
                float a2 = o_acc[1].x * inv_l;
                float a3 = o_acc[1].y * inv_l;
                float v0 = (a0 / (1.0f + expf(-g0))) * s0;
                float v1 = (a1 / (1.0f + expf(-g1))) * s1;
                float v2 = (a2 / (1.0f + expf(-g2))) * s2;
                float v3 = (a3 / (1.0f + expf(-g3))) * s3;

                float t0 = v0 + v1, d0 = v0 - v1;
                float t1 = v2 + v3, d1 = v2 - v3;
                float h0 = t0 + t1, h1 = d0 + d1, h2 = t0 - t1, h3 = d0 - d1;
                sealkv_shuffle_had_f4x32(h0, h1, h2, h3, lane);

                half2 oh0 = __floats2half2_rn(h0 * SEALKV_HAD128_SCALE, h1 * SEALKV_HAD128_SCALE);
                half2 oh1 = __floats2half2_rn(h2 * SEALKV_HAD128_SCALE, h3 * SEALKV_HAD128_SCALE);
                uint32_t u0 = *reinterpret_cast<const uint32_t*>(&oh0);
                uint32_t u1 = *reinterpret_cast<const uint32_t*>(&oh1);
                uint32_t n0 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
                uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, u1, 1);

                half* out_blk = out_had + q_base;
                if ((reinterpret_cast<uintptr_t>(out_blk) & 15u) == 0u) {
                    if ((lane & 1) == 0) {
                        reinterpret_cast<uint4*>(out_blk)[lane >> 1] = make_uint4(u0, u1, n0, n1);
                    }
                } else {
                    out_blk[lane * 4 + 0] = __low2half(oh0);
                    out_blk[lane * 4 + 1] = __high2half(oh0);
                    out_blk[lane * 4 + 2] = __low2half(oh1);
                    out_blk[lane * 4 + 3] = __high2half(oh1);
                }
            } else {
                float* sh_o = reinterpret_cast<float*>(sh_k) + warp_id * 256;
                *reinterpret_cast<float4*>(sh_o + d_base + 0) =
                    make_float4(o_acc[0].x, o_acc[0].y, o_acc[1].x, o_acc[1].y);
                *reinterpret_cast<float4*>(sh_o + d_base + 4) =
                    make_float4(o_acc[2].x, o_acc[2].y, o_acc[3].x, o_acc[3].y);
                __syncwarp();
                const int n_h128 = head_dim >> 7;
                #pragma unroll
                for (int b128 = 0; b128 < 2; ++b128) {
                    if (b128 < n_h128) {
                        const int blk_off = b128 * 128;
                        const int64_t col_base = (int64_t)qh * head_dim + blk_off + lane * 4;
                        const int64_t g_off = q_base + blk_off + lane * 4;
                        float g0, g1, g2, g3;
                        if ((reinterpret_cast<uintptr_t>(gate_buf + g_off) & 7u) == 0u) {
                            uint2 gv = *reinterpret_cast<const uint2*>(gate_buf + g_off);
                            float2 gp0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
                            float2 gp1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
                            g0 = gp0.x;
                            g1 = gp0.y;
                            g2 = gp1.x;
                            g3 = gp1.y;
                        } else {
                            g0 = __half2float(gate_buf[g_off + 0]); g1 = __half2float(gate_buf[g_off + 1]);
                            g2 = __half2float(gate_buf[g_off + 2]); g3 = __half2float(gate_buf[g_off + 3]);
                        }
                        float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
                        if (o_suh != nullptr) {
                            if ((reinterpret_cast<uintptr_t>(o_suh + col_base) & 7u) == 0u) {
                                uint2 sv = *reinterpret_cast<const uint2*>(o_suh + col_base);
                                float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                                float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                                s0 = sp0.x;
                                s1 = sp0.y;
                                s2 = sp1.x;
                                s3 = sp1.y;
                            } else {
                                s0 = __half2float(o_suh[col_base + 0]); s1 = __half2float(o_suh[col_base + 1]);
                                s2 = __half2float(o_suh[col_base + 2]); s3 = __half2float(o_suh[col_base + 3]);
                            }
                        }
                        float4 ov = *reinterpret_cast<const float4*>(sh_o + blk_off + lane * 4);
                        float a0 = ov.x * inv_l;
                        float a1 = ov.y * inv_l;
                        float a2 = ov.z * inv_l;
                        float a3 = ov.w * inv_l;
                        float v0 = (a0 / (1.0f + expf(-g0))) * s0;
                        float v1 = (a1 / (1.0f + expf(-g1))) * s1;
                        float v2 = (a2 / (1.0f + expf(-g2))) * s2;
                        float v3 = (a3 / (1.0f + expf(-g3))) * s3;

                        float t0 = v0 + v1, d0 = v0 - v1;
                        float t1 = v2 + v3, d1 = v2 - v3;
                        float h0 = t0 + t1, h1 = d0 + d1, h2 = t0 - t1, h3 = d0 - d1;
                        sealkv_shuffle_had_f4x32(h0, h1, h2, h3, lane);

                        half2 oh0 = __floats2half2_rn(h0 * SEALKV_HAD128_SCALE, h1 * SEALKV_HAD128_SCALE);
                        half2 oh1 = __floats2half2_rn(h2 * SEALKV_HAD128_SCALE, h3 * SEALKV_HAD128_SCALE);
                        uint32_t u0 = *reinterpret_cast<const uint32_t*>(&oh0);
                        uint32_t u1 = *reinterpret_cast<const uint32_t*>(&oh1);
                        uint32_t n0 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
                        uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, u1, 1);

                        half* out_blk = out_had + q_base + blk_off;
                        if ((reinterpret_cast<uintptr_t>(out_blk) & 15u) == 0u) {
                            if ((lane & 1) == 0) {
                                reinterpret_cast<uint4*>(out_blk)[lane >> 1] = make_uint4(u0, u1, n0, n1);
                            }
                        } else {
                            out_blk[lane * 4 + 0] = __low2half(oh0);
                            out_blk[lane * 4 + 1] = __high2half(oh0);
                            out_blk[lane * 4 + 2] = __low2half(oh1);
                            out_blk[lane * 4 + 3] = __high2half(oh1);
                        }
                    }
                }
            }
        }
    } else if (owns_q) {
        const int part_idx = qh * SPLITKV_MAX_ROW_SPLITS + slot;
        if (lane == 0) {
            ws->m[part_idx] = m_max;
            ws->l[part_idx] = l_sum;
        }
        if (l_sum > 0.0f) {
            float* o_dst = ws->o + (int64_t)part_idx * SPLITKV_MAX_HD;
            if (vec_ok) {
                if (d_base < head_dim) {
                    if constexpr (ELEMS == 8) {
                        *reinterpret_cast<float4*>(o_dst + d_base + 0) =
                            make_float4(o_acc[0].x, o_acc[0].y, o_acc[1].x, o_acc[1].y);
                        *reinterpret_cast<float4*>(o_dst + d_base + 4) =
                            make_float4(o_acc[2].x, o_acc[2].y, o_acc[3].x, o_acc[3].y);
                    } else {
                        *reinterpret_cast<float4*>(o_dst + d_base) =
                            make_float4(o_acc[0].x, o_acc[0].y, o_acc[1].x, o_acc[1].y);
                    }
                }
            } else {
                #pragma unroll
                for (int b = 0; b < PAIRS; ++b) {
                    int d0 = d_base + b * 2;
                    int d1 = d0 + 1;
                    if (d0 < head_dim) o_dst[d0] = o_acc[b].x;
                    if (d1 < head_dim) o_dst[d1] = o_acc[b].y;
                }
            }
        }
    }
    sealkv_pdl_trigger();
}

template <bool MULTI_ROW = false, bool TREE_MASK = false, bool WIDE_VERIFY = false>
__global__ void nvfp4_paged_decode_splitkv_combine_kernel(
    EsGraphDesc desc,
    half* out,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t top_k_active,
    int32_t num_splits,
    int32_t mr_rows = 1,
    const half* __restrict__ gate_buf = nullptr,
    const half* __restrict__ o_suh = nullptr,
    half* out_had = nullptr,
    const SealKvSplitScratch* __restrict__ ws = nullptr)
{
    sealkv_pdl_wait();
    __shared__ float sh_scale[SPLITKV_MAX_SPLITS];
    __shared__ int32_t sh_active_idx[SPLITKV_MAX_SPLITS];

    const int row = blockIdx.x;
    if ((MULTI_ROW || TREE_MASK || WIDE_VERIFY) ? (row >= mr_rows) : (row >= desc.active_rows)) {
        sealkv_pdl_trigger();
        return;
    }
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t q_base = ((int64_t)row * num_q_heads + qh) * head_dim;

    int seqlen = 0;
    if constexpr (TREE_MASK) {
        int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
        seqlen = desc.d_cache_seqlens[0] + extra;
    } else if constexpr (MULTI_ROW || WIDE_VERIFY) {
        int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
        int batch_row = (desc.active_rows > 1 && extra > 0) ? (row / extra) : 0;
        int t_in_lane = (desc.active_rows > 1 && extra > 0) ? (row - batch_row * extra) : row;
        seqlen = (desc.active_rows > 1 && extra > 0)
            ? (desc.d_cache_seqlens[batch_row] + t_in_lane + 1)
            : (desc.d_cache_seqlens[0] + extra - mr_rows + row + 1);
    } else {
        seqlen = desc.d_cache_seqlens[row] + desc.extra_tokens;
    }
    if (seqlen <= 0) {
        half* zero_dst = (gate_buf != nullptr && out_had != nullptr) ? out_had : out;
        #pragma unroll
        for (int di = 0; di < 8; ++di) {
            int d = di * 32 + lane;
            if (d < head_dim) {
                zero_dst[q_base + d] = __float2half(0.0f);
            }
        }
        sealkv_pdl_trigger();
        return;
    }

    const int eff_splits = WIDE_VERIFY
        ? num_splits
        : compute_eff_splits(seqlen, desc.max_seq_pages, page_size, top_k_active, num_splits);
    const int base_idx = qh * SPLITKV_MAX_ROW_SPLITS + row * num_splits;

    // Multi-pass reduction across active eff_splits only (CUDA-graph safe).
    float m_local = -1e30f;
    for (int s = lane; s < eff_splits; s += 32) {
        float sl = ws->l[base_idx + s];
        if (sl > 0.0f) {
            m_local = fmaxf(m_local, ws->m[base_idx + s]);
        }
    }
    float m_global = m_local;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        m_global = fmaxf(m_global, __shfl_xor_sync(0xFFFFFFFFu, m_global, mask));
    }

    float l_local = 0.0f;
    int active_count = 0;
    for (int s_base = 0; s_base < eff_splits; s_base += 32) {
        int s = s_base + lane;
        float sl = (s < eff_splits) ? ws->l[base_idx + s] : 0.0f;
        bool is_active = (sl > 0.0f);
        float sc = is_active ? exp2f(ws->m[base_idx + s] - m_global) : 0.0f;
        l_local += sl * sc;
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_active);
        if (is_active) {
            int pos = active_count + __popc(mask & ((1u << lane) - 1u));
            sh_active_idx[pos] = s;
            sh_scale[pos] = sc;
        }
        active_count += __popc(mask);
    }
    __syncwarp();

    float l_global = l_local;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        l_global += __shfl_xor_sync(0xFFFFFFFFu, l_global, mask);
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    if (gate_buf != nullptr && out_had != nullptr && (head_dim & 127) == 0) {
        // Contiguous float4 accumulation per 128-dim block for direct in-register
        // sigmoid(gate) * suh + FWHT-128 with zero shared-memory transpose.
        const int n_h128 = head_dim >> 7;
        float o_tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int ai = 0; ai < active_count; ++ai) {
            const int s = sh_active_idx[ai];
            const float sc = sh_scale[ai];
            const float* o_ptr = ws->o + (int64_t)(base_idx + s) * SPLITKV_MAX_HD;
            #pragma unroll
            for (int b128 = 0; b128 < 2; ++b128) {
                if (b128 < n_h128) {
                    float4 ov = *reinterpret_cast<const float4*>(o_ptr + b128 * 128 + lane * 4);
                    o_tot[b128 * 4 + 0] = fmaf(ov.x, sc, o_tot[b128 * 4 + 0]);
                    o_tot[b128 * 4 + 1] = fmaf(ov.y, sc, o_tot[b128 * 4 + 1]);
                    o_tot[b128 * 4 + 2] = fmaf(ov.z, sc, o_tot[b128 * 4 + 2]);
                    o_tot[b128 * 4 + 3] = fmaf(ov.w, sc, o_tot[b128 * 4 + 3]);
                }
            }
        }
        #pragma unroll
        for (int b128 = 0; b128 < 2; ++b128) {
            if (b128 < n_h128) {
                const int blk_off = b128 * 128;
                const int64_t col_base = (int64_t)qh * head_dim + blk_off + lane * 4;
                const int64_t g_off = q_base + blk_off + lane * 4;
                float g0, g1, g2, g3;
                if ((reinterpret_cast<uintptr_t>(gate_buf + g_off) & 7u) == 0u) {
                    uint2 gv = *reinterpret_cast<const uint2*>(gate_buf + g_off);
                    float2 gp0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
                    float2 gp1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
                    g0 = gp0.x;
                    g1 = gp0.y;
                    g2 = gp1.x;
                    g3 = gp1.y;
                } else {
                    g0 = __half2float(gate_buf[g_off + 0]); g1 = __half2float(gate_buf[g_off + 1]);
                    g2 = __half2float(gate_buf[g_off + 2]); g3 = __half2float(gate_buf[g_off + 3]);
                }
                float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
                if (o_suh != nullptr) {
                    if ((reinterpret_cast<uintptr_t>(o_suh + col_base) & 7u) == 0u) {
                        uint2 sv = *reinterpret_cast<const uint2*>(o_suh + col_base);
                        float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                        float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                        s0 = sp0.x;
                        s1 = sp0.y;
                        s2 = sp1.x;
                        s3 = sp1.y;
                    } else {
                        s0 = __half2float(o_suh[col_base + 0]); s1 = __half2float(o_suh[col_base + 1]);
                        s2 = __half2float(o_suh[col_base + 2]); s3 = __half2float(o_suh[col_base + 3]);
                    }
                }
                float a0 = o_tot[b128 * 4 + 0] * inv_l;
                float a1 = o_tot[b128 * 4 + 1] * inv_l;
                float a2 = o_tot[b128 * 4 + 2] * inv_l;
                float a3 = o_tot[b128 * 4 + 3] * inv_l;
                float v0 = (a0 / (1.0f + expf(-g0))) * s0;
                float v1 = (a1 / (1.0f + expf(-g1))) * s1;
                float v2 = (a2 / (1.0f + expf(-g2))) * s2;
                float v3 = (a3 / (1.0f + expf(-g3))) * s3;

                float t0 = v0 + v1, d0 = v0 - v1;
                float t1 = v2 + v3, d1 = v2 - v3;
                float h0 = t0 + t1, h1 = d0 + d1, h2 = t0 - t1, h3 = d0 - d1;
                sealkv_shuffle_had_f4x32(h0, h1, h2, h3, lane);

                half2 oh0 = __floats2half2_rn(h0 * SEALKV_HAD128_SCALE, h1 * SEALKV_HAD128_SCALE);
                half2 oh1 = __floats2half2_rn(h2 * SEALKV_HAD128_SCALE, h3 * SEALKV_HAD128_SCALE);
                uint32_t u0 = *reinterpret_cast<const uint32_t*>(&oh0);
                uint32_t u1 = *reinterpret_cast<const uint32_t*>(&oh1);
                uint32_t n0 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
                uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, u1, 1);

                half* out_blk = out_had + q_base + blk_off;
                if ((reinterpret_cast<uintptr_t>(out_blk) & 15u) == 0u) {
                    if ((lane & 1) == 0) {
                        reinterpret_cast<uint4*>(out_blk)[lane >> 1] = make_uint4(u0, u1, n0, n1);
                    }
                } else {
                    out_blk[lane * 4 + 0] = __low2half(oh0);
                    out_blk[lane * 4 + 1] = __high2half(oh0);
                    out_blk[lane * 4 + 2] = __low2half(oh1);
                    out_blk[lane * 4 + 3] = __high2half(oh1);
                }
            }
        }
        sealkv_pdl_trigger();
        return;
    }

    // Accumulate active splits into registers; all warp syncs are hoisted above this loop.
    float o_tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int ai = 0; ai < active_count; ++ai) {
        const int s = sh_active_idx[ai];
        const float sc = sh_scale[ai];
        const float* o_ptr = ws->o + (int64_t)(base_idx + s) * SPLITKV_MAX_HD;
        #pragma unroll
        for (int di = 0; di < 8; ++di) {
            int d = di * 32 + lane;
            if (d < head_dim) {
                o_tot[di] = fmaf(o_ptr[d], sc, o_tot[di]);
            }
        }
    }
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
        int d = di * 32 + lane;
        if (d < head_dim) {
            out[q_base + d] = __float2half(o_tot[di] * inv_l);
        }
    }
    sealkv_pdl_trigger();
}

}  // namespace

namespace es_internal_sealkv {

bool get_splitkv_buffers(cudaStream_t stream, float** out_m, float** out_l, float** out_o) {
    SealKvSplitScratch* ws = get_splitkv_scratch(stream);
    if (!ws) return false;
    *out_m = ws->m;
    *out_l = ws->l;
    *out_o = ws->o;
    return true;
}

int32_t get_sealkv_max_splits() {
    return g_sealkv_max_splits.load(std::memory_order_relaxed);
}

cudaError_t launch_gqa_splitkv_part_mr(
    const half* q, const uint8_t* k_nvfp4, const __nv_fp8_e4m3* k_scales_e4m3,
    const half* k_mean_fp16, const uint8_t* v_nvfp4, const __nv_fp8_e4m3* v_scales_e4m3,
    const half* sealkv_fp16, const int32_t* page_fp16_slot, const EsGraphDesc& desc,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t num_splits, int32_t rows, dim3 grid_part, dim3 block_part, cudaStream_t stream)
{
    SealKvSplitScratch* ws = get_splitkv_scratch(stream);
    if (!ws) return cudaErrorMemoryAllocation;
    if (head_dim <= 128) {
        return sealkv_launch_pdl(
            nvfp4_paged_decode_gqa_splitkv_part_kernel<128, true>, grid_part, block_part, 0, stream,
            q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3,
            sealkv_fp16, page_fp16_slot, desc,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, num_splits, rows, (const uint16_t*)nullptr,
            (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
    }
    return sealkv_launch_pdl(
        nvfp4_paged_decode_gqa_splitkv_part_kernel<256, true>, grid_part, block_part, 0, stream,
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3,
        sealkv_fp16, page_fp16_slot, desc,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
        d_topk_indices, top_k, num_splits, rows, (const uint16_t*)nullptr,
        (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
}

cudaError_t launch_splitkv_combine_mr(
    const EsGraphDesc& desc, half* out, int32_t num_q_heads, int32_t head_dim,
    int32_t page_size, int32_t top_k_active, int32_t num_splits, int32_t rows,
    const half* gate_buf, const half* o_suh, half* out_had, cudaStream_t stream)
{
    SealKvSplitScratch* ws = get_splitkv_scratch(stream);
    if (!ws) return cudaErrorMemoryAllocation;
    dim3 grid_comb((unsigned)rows, (unsigned)num_q_heads, 1u);
    dim3 block_comb(32u, 1u, 1u);
    return sealkv_launch_pdl(
        nvfp4_paged_decode_splitkv_combine_kernel<true>, grid_comb, block_comb, 0, stream,
        desc, out, num_q_heads, head_dim, page_size, top_k_active, num_splits, rows,
        gate_buf, o_suh, out_had, ws);
}

cudaError_t launch_splitkv_combine_wide(
    const EsGraphDesc& desc, half* out, int32_t num_q_heads, int32_t head_dim,
    int32_t page_size, int32_t top_k_active, int32_t num_splits, int32_t rows,
    const half* gate_buf, const half* o_suh, half* out_had, cudaStream_t stream)
{
    SealKvSplitScratch* ws = get_splitkv_scratch(stream);
    if (!ws) return cudaErrorMemoryAllocation;
    dim3 grid_comb((unsigned)rows, (unsigned)num_q_heads, 1u);
    dim3 block_comb(32u, 1u, 1u);
    return sealkv_launch_pdl(
        nvfp4_paged_decode_splitkv_combine_kernel<true, false, true>,
        grid_comb, block_comb, 0, stream,
        desc, out, num_q_heads, head_dim, page_size, top_k_active, num_splits, rows,
        gate_buf, o_suh, out_had, ws);
}

}  // namespace es_internal_sealkv

extern "C" {

void es_set_sealkv_max_splits(int32_t max_splits) {
    if (max_splits < 0) max_splits = 0;
    if (max_splits > SPLITKV_MAX_SPLITS) max_splits = SPLITKV_MAX_SPLITS;
    g_sealkv_max_splits.store(max_splits, std::memory_order_relaxed);
}


extern "C" es_status_t es_sealkv_prewarm_scratch(es_stream_t stream) {
    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (es_internal::es_is_stream_capturing(cu_stream)) {
        return ES_ERR_INVALID_ARG;
    }
    return get_splitkv_scratch(cu_stream) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nvfp4_paged_attn_decode(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k, es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc || !out ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    const int g_ratio = (num_q_heads % num_kv_heads == 0) ? (num_q_heads / num_kv_heads) : 0;
    if (g_ratio >= 1 && g_ratio <= 16 &&
        desc->bucket_rows <= (SPLITKV_MAX_ROW_SPLITS / 2) &&
        num_q_heads <= SPLITKV_MAX_QH &&
        head_dim <= SPLITKV_MAX_HD) {
        int sm_count = sealkv_device_sm_count();
        int hw_max_splits = (sm_count + 1) / 2;
        if (hw_max_splits < 4) hw_max_splits = 4;
        if (hw_max_splits > SPLITKV_MAX_SPLITS) hw_max_splits = SPLITKV_MAX_SPLITS;
        int32_t user_cap = g_sealkv_max_splits.load(std::memory_order_relaxed);
        if (user_cap > 0 && user_cap < hw_max_splits) hw_max_splits = user_cap;
        int target_ctas = sm_count;
        int max_splits_for_rows = SPLITKV_MAX_ROW_SPLITS / desc->bucket_rows;
        if (max_splits_for_rows > hw_max_splits) max_splits_for_rows = hw_max_splits;
        if (max_splits_for_rows > SPLITKV_MAX_SPLITS) max_splits_for_rows = SPLITKV_MAX_SPLITS;

        int64_t est_kv_toks = (int64_t)desc->max_seq_pages * page_size;
        if (d_topk_indices != nullptr && top_k > 0) {
            int64_t tk_toks = (int64_t)top_k * page_size;
            if (tk_toks < est_kv_toks) est_kv_toks = tk_toks;
        }
        int ctx_cap = (int)((est_kv_toks + 31) / 32);
        if (ctx_cap < 2) ctx_cap = 2;

        int num_splits = target_ctas / (desc->bucket_rows * num_kv_heads);
        if (num_splits > max_splits_for_rows) num_splits = max_splits_for_rows;
        if (num_splits > ctx_cap) num_splits = ctx_cap;
        if (num_splits < 2) num_splits = 2;

        SealKvSplitScratch* ws = get_splitkv_scratch((cudaStream_t)stream);
        if (!ws) return ES_ERR_CUDA;
        int nw = (g_ratio < 4) ? 4 : g_ratio;
        dim3 grid_part((unsigned)desc->bucket_rows, (unsigned)num_kv_heads, (unsigned)num_splits);
        dim3 block_part(32u, (unsigned)nw, 1u);
        cudaError_t err = cudaSuccess;
        if (head_dim <= 128) {
            err = sealkv_launch_pdl(
                nvfp4_paged_decode_gqa_splitkv_part_kernel<128, false>, grid_part, block_part, 0, (cudaStream_t)stream,
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot, *desc,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                d_topk_indices, top_k, num_splits, 1, (const uint16_t*)nullptr,
                (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
        } else {
            err = sealkv_launch_pdl(
                nvfp4_paged_decode_gqa_splitkv_part_kernel<256, false>, grid_part, block_part, 0, (cudaStream_t)stream,
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot, *desc,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                d_topk_indices, top_k, num_splits, 1, (const uint16_t*)nullptr,
                (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;
        const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
        dim3 grid_comb((unsigned)desc->bucket_rows, (unsigned)num_q_heads, 1u);
        dim3 block_comb(32u, 1u, 1u);
        err = sealkv_launch_pdl(
            nvfp4_paged_decode_splitkv_combine_kernel<false>, grid_comb, block_comb, 0, (cudaStream_t)stream,
            *desc, (half*)out, num_q_heads, head_dim, page_size, top_k_active, num_splits, 1,
            (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    es_internal_sealkv::launch_paged_decode_fallback(
        (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
        (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
        (const half*)sealkv_fp16, page_fp16_slot, *desc, (half*)out,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k,
        (cudaStream_t)stream);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}


es_status_t es_nvfp4_paged_attn_decode_tree(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, const uint16_t* d_tree_mask, es_stream_t stream)
{
    if (!d_tree_mask) {
        return es_nvfp4_paged_attn_decode_mr(
            q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
            page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim,
            page_size, sm_scale, d_topk_indices, top_k, rows, stream);
    }
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc || !out ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 ||
        page_size <= 0 || rows < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    const int g_ratio = (num_q_heads % num_kv_heads == 0) ? (num_q_heads / num_kv_heads) : 0;
    if (g_ratio < 1 || g_ratio > 16 || rows > 16 ||
        num_q_heads > SPLITKV_MAX_QH || head_dim > SPLITKV_MAX_HD) {
        return ES_ERR_UNSUPPORTED;
    }

    int sm_count = sealkv_device_sm_count();
    int hw_max_splits = (sm_count + 1) / 2;
    if (hw_max_splits < 4) hw_max_splits = 4;
    if (hw_max_splits > SPLITKV_MAX_SPLITS) hw_max_splits = SPLITKV_MAX_SPLITS;
    int32_t user_cap = g_sealkv_max_splits.load(std::memory_order_relaxed);
    if (user_cap > 0 && user_cap < hw_max_splits) hw_max_splits = user_cap;
    int target_ctas = sm_count;
    int max_splits_for_rows = SPLITKV_MAX_ROW_SPLITS / rows;
    if (max_splits_for_rows > hw_max_splits) max_splits_for_rows = hw_max_splits;
    if (max_splits_for_rows > SPLITKV_MAX_SPLITS) max_splits_for_rows = SPLITKV_MAX_SPLITS;

    int64_t est_kv_toks = (int64_t)desc->max_seq_pages * page_size;
    if (d_topk_indices != nullptr && top_k > 0) {
        int64_t tk_toks = (int64_t)top_k * page_size;
        if (tk_toks < est_kv_toks) est_kv_toks = tk_toks;
    }
    int ctx_cap = (int)((est_kv_toks + 31) / 32);
    if (ctx_cap < 2) ctx_cap = 2;

    int num_splits = (target_ctas + rows * num_kv_heads - 1) / (rows * num_kv_heads);
    if (num_splits > max_splits_for_rows) num_splits = max_splits_for_rows;
    if (num_splits > ctx_cap) num_splits = ctx_cap;
    if (num_splits < 2) num_splits = 2;

    SealKvSplitScratch* ws = get_splitkv_scratch((cudaStream_t)stream);
    if (!ws) return ES_ERR_CUDA;
    int nw = (g_ratio < 4) ? 4 : g_ratio;
    dim3 grid_part((unsigned)rows, (unsigned)num_kv_heads, (unsigned)num_splits);
    dim3 block_part(32u, (unsigned)nw, 1u);
    cudaError_t err = cudaSuccess;
    if (head_dim <= 128) {
        err = sealkv_launch_pdl(
            nvfp4_paged_decode_gqa_splitkv_part_kernel<128, false, true>, grid_part, block_part, 0,
            (cudaStream_t)stream,
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, num_splits, rows, d_tree_mask,
            (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
    } else {
        err = sealkv_launch_pdl(
            nvfp4_paged_decode_gqa_splitkv_part_kernel<256, false, true>, grid_part, block_part, 0,
            (cudaStream_t)stream,
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, num_splits, rows, d_tree_mask,
            (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
    }
    if (err != cudaSuccess) return ES_ERR_CUDA;
    const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
    dim3 grid_comb((unsigned)rows, (unsigned)num_q_heads, 1u);
    dim3 block_comb(32u, 1u, 1u);
    err = sealkv_launch_pdl(
        nvfp4_paged_decode_splitkv_combine_kernel<false, true>, grid_comb, block_comb, 0,
        (cudaStream_t)stream,
        *desc, (half*)out, num_q_heads, head_dim, page_size, top_k_active, num_splits, rows,
        (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}


es_status_t es_nvfp4_paged_attn_decode_gated_suh_had(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc ||
        !gate_buf || !out_had ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 ||
        (head_dim & 127) != 0 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    const int g_ratio = (num_q_heads % num_kv_heads == 0) ? (num_q_heads / num_kv_heads) : 0;
    if (g_ratio >= 1 && g_ratio <= 16 &&
        desc->bucket_rows <= (SPLITKV_MAX_ROW_SPLITS / 2) &&
        num_q_heads <= SPLITKV_MAX_QH &&
        head_dim <= SPLITKV_MAX_HD) {
        int sm_count = sealkv_device_sm_count();
        int hw_max_splits = (sm_count + 1) / 2;
        if (hw_max_splits < 4) hw_max_splits = 4;
        if (hw_max_splits > SPLITKV_MAX_SPLITS) hw_max_splits = SPLITKV_MAX_SPLITS;
        int32_t user_cap = g_sealkv_max_splits.load(std::memory_order_relaxed);
        if (user_cap > 0 && user_cap < hw_max_splits) hw_max_splits = user_cap;
        int target_ctas = sm_count;
        int max_splits_for_rows = SPLITKV_MAX_ROW_SPLITS / desc->bucket_rows;
        if (max_splits_for_rows > hw_max_splits) max_splits_for_rows = hw_max_splits;
        if (max_splits_for_rows > SPLITKV_MAX_SPLITS) max_splits_for_rows = SPLITKV_MAX_SPLITS;

        int64_t est_kv_toks = (int64_t)desc->max_seq_pages * page_size;
        if (d_topk_indices != nullptr && top_k > 0) {
            int64_t tk_toks = (int64_t)top_k * page_size;
            if (tk_toks < est_kv_toks) est_kv_toks = tk_toks;
        }
        int ctx_cap = (int)((est_kv_toks + 31) / 32);
        if (ctx_cap < 2) ctx_cap = 2;

        int num_splits = target_ctas / (desc->bucket_rows * num_kv_heads);
        if (num_splits > max_splits_for_rows) num_splits = max_splits_for_rows;
        if (num_splits > ctx_cap) num_splits = ctx_cap;
        if (num_splits < 2) num_splits = 2;

        int nw = (g_ratio < 4) ? 4 : g_ratio;
        dim3 block_part(32u, (unsigned)nw, 1u);
        if (desc->bucket_rows == 1 && est_kv_toks <= 512 && (head_dim & 127) == 0 &&
            gate_buf != nullptr && out_had != nullptr) {
            dim3 grid_part((unsigned)desc->bucket_rows, (unsigned)num_kv_heads, 1u);
            cudaError_t err = cudaSuccess;
            if (head_dim <= 128) {
                err = sealkv_launch_pdl(
                    nvfp4_paged_decode_gqa_splitkv_part_kernel<128, false, false, true>, grid_part, block_part, 0, (cudaStream_t)stream,
                    (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                    (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                    (const half*)sealkv_fp16, page_fp16_slot, *desc,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                    d_topk_indices, top_k, 1, 1, (const uint16_t*)nullptr,
                    (const half*)gate_buf, (const half*)o_suh, (half*)out_had, nullptr);
            } else {
                err = sealkv_launch_pdl(
                    nvfp4_paged_decode_gqa_splitkv_part_kernel<256, false, false, true>, grid_part, block_part, 0, (cudaStream_t)stream,
                    (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                    (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                    (const half*)sealkv_fp16, page_fp16_slot, *desc,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                    d_topk_indices, top_k, 1, 1, (const uint16_t*)nullptr,
                    (const half*)gate_buf, (const half*)o_suh, (half*)out_had, nullptr);
            }
            return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
        SealKvSplitScratch* ws = get_splitkv_scratch((cudaStream_t)stream);
        if (!ws) return ES_ERR_CUDA;
        dim3 grid_part((unsigned)desc->bucket_rows, (unsigned)num_kv_heads, (unsigned)num_splits);
        cudaError_t err = cudaSuccess;
        if (head_dim <= 128) {
            err = sealkv_launch_pdl(
                nvfp4_paged_decode_gqa_splitkv_part_kernel<128, false>, grid_part, block_part, 0, (cudaStream_t)stream,
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot, *desc,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                d_topk_indices, top_k, num_splits, 1, (const uint16_t*)nullptr,
                (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
        } else {
            err = sealkv_launch_pdl(
                nvfp4_paged_decode_gqa_splitkv_part_kernel<256, false>, grid_part, block_part, 0, (cudaStream_t)stream,
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot, *desc,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                d_topk_indices, top_k, num_splits, 1, (const uint16_t*)nullptr,
                (const half*)nullptr, (const half*)nullptr, (half*)nullptr, ws);
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;
        const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
        dim3 grid_comb((unsigned)desc->bucket_rows, (unsigned)num_q_heads, 1u);
        dim3 block_comb(32u, 1u, 1u);
        err = sealkv_launch_pdl(
            nvfp4_paged_decode_splitkv_combine_kernel<false>, grid_comb, block_comb, 0, (cudaStream_t)stream,
            *desc, (half*)out_had, num_q_heads, head_dim, page_size, top_k_active, num_splits, 1,
            (const half*)gate_buf, (const half*)o_suh, (half*)out_had, ws);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    es_status_t st = es_nvfp4_paged_attn_decode(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
        page_fp16_slot, desc, out_had, num_q_heads, num_kv_heads, head_dim,
        page_size, sm_scale, d_topk_indices, top_k, stream);
    if (st != ES_OK) return st;
    if (static_cast<int64_t>(num_q_heads) * head_dim > INT32_MAX) {
        return ES_ERR_INVALID_ARG;
    }
    return es_attn_sigmoid_gate_suh_had_f16(
        out_had, gate_buf, o_suh, out_had, desc->bucket_rows, num_q_heads * head_dim, stream);
}

// SealKV frontier mirror (Finding A fix). When a physical page first receives an FP16
// slot (decode step at/near the frontier), tokens already resident in that page —

}  // extern "C"
