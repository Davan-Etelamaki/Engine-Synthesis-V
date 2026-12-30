// Multi-row shared-KV SealKV decode and accepted-path KV compaction kernels.

#include "sealkv_decode_internal.cuh"
#include "common/es_nvfp4_4over6.cuh"

using namespace es_internal_sealkv;

namespace {

constexpr int TREE_COMPACT_MAX_KEEP = 16;
constexpr int TREE_COMPACT_MAX_HD = 256;

template <int MAX_HEAD_DIM, int MAX_ROWS>
__global__ void nvfp4_paged_decode_gqa_shared_kv_mr_part_kernel(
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
    int32_t mr_rows,
    float* __restrict__ g_splitkv_m,
    float* __restrict__ g_splitkv_l,
    float* __restrict__ g_splitkv_o)
{
    sealkv_pdl_wait();
    constexpr int ELEMS = MAX_HEAD_DIM / 32;
    constexpr int PAIRS = ELEMS / 2;
    constexpr int TILE_T = 16;

    // 8 KiB for MAX_HEAD_DIM=128, 16 KiB for MAX_HEAD_DIM=256 (fits within 48 KiB default smem).
    __shared__ alignas(16) half sh_k[TILE_T][MAX_HEAD_DIM];
    __shared__ alignas(16) half sh_v[TILE_T][MAX_HEAD_DIM];

    if (mr_rows <= 0 || mr_rows > MAX_ROWS) {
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

    const int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
    const int total_kv = desc.d_cache_seqlens[0] + extra;
    const int base_kv = total_kv - mr_rows;
    const int max_seqlen = total_kv;
    if (max_seqlen <= 0) {
        sealkv_pdl_trigger();
        return;
    }

    const int top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
    const int min_seqlen = (base_kv + 1 > 1) ? (base_kv + 1) : 1;
    const int eff_splits = compute_eff_splits(min_seqlen, desc.max_seq_pages, page_size, top_k_active, num_splits);
    const int eff_splits_max = compute_eff_splits(max_seqlen, desc.max_seq_pages, page_size, top_k_active, num_splits);
    if (split_id >= eff_splits) {
        if (split_id < eff_splits_max && owns_q && lane == 0) {
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < mr_rows) {
                    const int slot = r * num_splits + split_id;
                    const int part_idx = qh * SPLITKV_MAX_ROW_SPLITS + slot;
                    g_splitkv_m[part_idx] = -1e30f;
                    g_splitkv_l[part_idx] = 0.0f;
                }
            }
        }
        sealkv_pdl_trigger();
        return;
    }

    const int n_pages = min((max_seqlen + page_size - 1) / page_size, desc.max_seq_pages);
    const bool use_topk = (top_k_active > 0 && top_k < n_pages);
    const int loop_n = use_topk ? top_k : n_pages;
    const int total_vtoks = use_topk ? (loop_n * page_size) : min(max_seqlen, n_pages * page_size);

    const int base_t = total_vtoks / eff_splits;
    const int rem_t = total_vtoks - base_t * eff_splits;
    const int vtok_start = split_id * base_t + min(split_id, rem_t);
    const int vtok_end = vtok_start + base_t + (split_id < rem_t ? 1 : 0);

    if (vtok_start >= vtok_end) {
        if (owns_q && lane == 0) {
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < mr_rows) {
                    const int slot = r * num_splits + split_id;
                    const int part_idx = qh * SPLITKV_MAX_ROW_SPLITS + slot;
                    g_splitkv_m[part_idx] = -1e30f;
                    g_splitkv_l[part_idx] = 0.0f;
                }
            }
        }
        sealkv_pdl_trigger();
        return;
    }

    const int d_base = lane * ELEMS;
    const bool vec_ok = ((head_dim & (ELEMS - 1)) == 0);
    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    const int64_t q_row_stride = (int64_t)num_q_heads * head_dim;
    const int64_t q_head_off = (int64_t)qh * head_dim;

    auto load_q_row = [&](int r, float2 (&dst)[PAIRS]) {
        const int64_t q_base = (int64_t)r * q_row_stride + q_head_off;
        if (vec_ok) {
            if (d_base < head_dim) {
                if constexpr (ELEMS == 8) {
                    uint4 qu = *reinterpret_cast<const uint4*>(q + q_base + d_base);
                    const half2* qh2 = reinterpret_cast<const half2*>(&qu);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        float2 qf = __half22float2(qh2[b]);
                        dst[b] = make_float2(qf.x * sm_scale_log2, qf.y * sm_scale_log2);
                    }
                } else {
                    uint2 qu = *reinterpret_cast<const uint2*>(q + q_base + d_base);
                    const half2* qh2 = reinterpret_cast<const half2*>(&qu);
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        float2 qf = __half22float2(qh2[b]);
                        dst[b] = make_float2(qf.x * sm_scale_log2, qf.y * sm_scale_log2);
                    }
                }
            } else {
                #pragma unroll
                for (int b = 0; b < PAIRS; ++b) dst[b] = make_float2(0.0f, 0.0f);
            }
        } else {
            #pragma unroll
            for (int b = 0; b < PAIRS; ++b) {
                int d0 = d_base + b * 2;
                int d1 = d0 + 1;
                dst[b].x = (d0 < head_dim) ? (__half2float(q[q_base + d0]) * sm_scale_log2) : 0.0f;
                dst[b].y = (d1 < head_dim) ? (__half2float(q[q_base + d1]) * sm_scale_log2) : 0.0f;
            }
        }
    };

    // Keep qv in registers for MAX_HEAD_DIM <= 128; load from L1 per tile for MAX_HEAD_DIM == 256 to prevent spilling.
    float2 qv_reg[(ELEMS == 4) ? MAX_ROWS : 1][PAIRS];
    float2 o_acc[MAX_ROWS][PAIRS];
    float m_max[MAX_ROWS];
    float l_sum[MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
        #pragma unroll
        for (int b = 0; b < PAIRS; ++b) {
            o_acc[r][b] = make_float2(0.0f, 0.0f);
        }
    }
    if constexpr (ELEMS == 4) {
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (owns_q && r < mr_rows) {
                load_q_row(r, qv_reg[r]);
            } else {
                #pragma unroll
                for (int b = 0; b < PAIRS; ++b) qv_reg[r][b] = make_float2(0.0f, 0.0f);
            }
        }
    }

    const int blocks_per_head = head_dim / 16;
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
    const int64_t pk_tok_stride = (int64_t)num_kv_heads * (head_dim / 2);
    const int64_t sc_tok_stride = (int64_t)num_kv_heads * blocks_per_head;
    const int64_t pk_kvh_off = (int64_t)kvh * (head_dim / 2);
    const int64_t sc_kvh_off = (int64_t)kvh * blocks_per_head;

    const int pi_start = vtok_start / page_size;
    const int t_first = vtok_start - pi_start * page_size;
    const int pi_last = (vtok_end - 1) / page_size;
    const int t_last_end = vtok_end - pi_last * page_size;
    const int bt_step = (nw <= 8) ? ((TILE_T / nw) * nw) : nw;

    for (int pi = pi_start; pi <= pi_last; ++pi) {
        const int p = use_topk ? d_topk_indices[pi] : pi;
        if (p < 0 || p >= n_pages) continue;
        const int phys = desc.d_block_table[p];
        if (phys < 0) continue;
        const int page_tok_end = min(page_size, max_seqlen - p * page_size);
        const int t_start = (pi == pi_start) ? t_first : 0;
        const int t_end = min(page_tok_end, (pi == pi_last) ? t_last_end : page_size);
        if (t_start >= t_end) continue;

        const int fp16_slot = (page_fp16_slot && sealkv_fp16) ? page_fp16_slot[phys] : -1;
        float q_km_dot[MAX_ROWS];
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) q_km_dot[r] = 0.0f;

        if (fp16_slot < 0 && k_mean != nullptr) {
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
                float2 mf[PAIRS];
                if constexpr (ELEMS == 8) {
                    uint4 mu = *reinterpret_cast<const uint4*>(&sh_k[0][d_base]);
                    const half2* mh = reinterpret_cast<const half2*>(&mu);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) mf[b] = __half22float2(mh[b]);
                } else {
                    uint2 mu = *reinterpret_cast<const uint2*>(&sh_k[0][d_base]);
                    const half2* mh = reinterpret_cast<const half2*>(&mu);
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) mf[b] = __half22float2(mh[b]);
                }
                #pragma unroll
                for (int r = 0; r < MAX_ROWS; ++r) {
                    if (r >= mr_rows) break;
                    float km_dot = 0.0f;
                    if constexpr (ELEMS == 4) {
                        #pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            km_dot = fmaf(qv_reg[r][b].x, mf[b].x, km_dot);
                            km_dot = fmaf(qv_reg[r][b].y, mf[b].y, km_dot);
                        }
                    } else {
                        float2 qr[PAIRS];
                        load_q_row(r, qr);
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            km_dot = fmaf(qr[b].x, mf[b].x, km_dot);
                            km_dot = fmaf(qr[b].y, mf[b].y, km_dot);
                        }
                    }
                    #pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        km_dot += __shfl_xor_sync(0xFFFFFFFFu, km_dot, mask);
                    }
                    q_km_dot[r] = km_dot;
                }
            }
            __syncthreads();
        }

        const int64_t page_tok_base = (int64_t)phys * page_size;
        const int64_t k_plane = (fp16_slot >= 0) ? (((int64_t)fp16_slot * 2 + 0) * slot_plane_stride) : 0;
        const int64_t v_plane = (fp16_slot >= 0) ? (((int64_t)fp16_slot * 2 + 1) * slot_plane_stride) : 0;

        for (int t_tile = t_start; t_tile < t_end; t_tile += bt_step) {
            const int bt_valid = min(bt_step, t_end - t_tile);

            // Stage 1: cooperatively load and decode each KV tile ONCE into sh_k/sh_v.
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

            // Stage 2: each warp scores all mr_rows queries for its Q head against the shared KV tile.
            if (owns_q) {
                if constexpr (ELEMS == 4) {
                    for (int j = 0; j < bt_valid; ++j) {
                        const int tok_pos = p * page_size + t_tile + j;
                        uint2 ku = *reinterpret_cast<const uint2*>(&sh_k[j][d_base]);
                        uint2 vu = *reinterpret_cast<const uint2*>(&sh_v[j][d_base]);
                        const half2* kh = reinterpret_cast<const half2*>(&ku);
                        const half2* vh = reinterpret_cast<const half2*>(&vu);
                        float2 kf[2], vf[2];
                        #pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            kf[b] = __half22float2(kh[b]);
                            vf[b] = __half22float2(vh[b]);
                        }
                        #pragma unroll
                        for (int r = 0; r < MAX_ROWS; ++r) {
                            if (r < mr_rows && tok_pos < base_kv + r + 1) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (int b = 0; b < 2; ++b) {
                                    dot = fmaf(qv_reg[r][b].x, kf[b].x, dot);
                                    dot = fmaf(qv_reg[r][b].y, kf[b].y, dot);
                                }
                                #pragma unroll
                                for (int mask = 16; mask > 0; mask >>= 1) {
                                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
                                }
                                const float score = dot + q_km_dot[r];
                                const float m_new = fmaxf(m_max[r], score);
                                const float alpha = exp2f(m_max[r] - m_new);
                                const float w = exp2f(score - m_new);
                                l_sum[r] = fmaf(l_sum[r], alpha, w);
                                #pragma unroll
                                for (int b = 0; b < 2; ++b) {
                                    o_acc[r][b].x = fmaf(w, vf[b].x, o_acc[r][b].x * alpha);
                                    o_acc[r][b].y = fmaf(w, vf[b].y, o_acc[r][b].y * alpha);
                                }
                                m_max[r] = m_new;
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < MAX_ROWS; ++r) {
                        if (r >= mr_rows) break;
                        const int row_limit = base_kv + r + 1;
                        if (p * page_size + t_tile >= row_limit) continue;
                        float2 qr[4];
                        load_q_row(r, qr);
                        for (int j = 0; j < bt_valid; ++j) {
                            if (p * page_size + t_tile + j >= row_limit) break;
                            uint4 ku = *reinterpret_cast<const uint4*>(&sh_k[j][d_base]);
                            uint4 vu = *reinterpret_cast<const uint4*>(&sh_v[j][d_base]);
                            const half2* kh = reinterpret_cast<const half2*>(&ku);
                            const half2* vh = reinterpret_cast<const half2*>(&vu);
                            float dot = 0.0f;
                            float2 vf[4];
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                float2 kf = __half22float2(kh[b]);
                                vf[b] = __half22float2(vh[b]);
                                dot = fmaf(qr[b].x, kf.x, dot);
                                dot = fmaf(qr[b].y, kf.y, dot);
                            }
                            #pragma unroll
                            for (int mask = 16; mask > 0; mask >>= 1) {
                                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
                            }
                            const float score = dot + q_km_dot[r];
                            const float m_new = fmaxf(m_max[r], score);
                            const float alpha = exp2f(m_max[r] - m_new);
                            const float w = exp2f(score - m_new);
                            l_sum[r] = fmaf(l_sum[r], alpha, w);
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                o_acc[r][b].x = fmaf(w, vf[b].x, o_acc[r][b].x * alpha);
                                o_acc[r][b].y = fmaf(w, vf[b].y, o_acc[r][b].y * alpha);
                            }
                            m_max[r] = m_new;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Stage 3: write partial (m, l, o) per row to the shared split-KV combine layout.
    if (owns_q) {
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r >= mr_rows) break;
            const int slot = r * num_splits + split_id;
            const int part_idx = qh * SPLITKV_MAX_ROW_SPLITS + slot;
            if (lane == 0) {
                g_splitkv_m[part_idx] = m_max[r];
                g_splitkv_l[part_idx] = l_sum[r];
            }
            if (l_sum[r] > 0.0f) {
                float* o_dst = g_splitkv_o + (int64_t)part_idx * SPLITKV_MAX_HD;
                if (vec_ok) {
                    if (d_base < head_dim) {
                        if constexpr (ELEMS == 8) {
                            *reinterpret_cast<float4*>(o_dst + d_base + 0) =
                                make_float4(o_acc[r][0].x, o_acc[r][0].y, o_acc[r][1].x, o_acc[r][1].y);
                            *reinterpret_cast<float4*>(o_dst + d_base + 4) =
                                make_float4(o_acc[r][2].x, o_acc[r][2].y, o_acc[r][3].x, o_acc[r][3].y);
                        } else {
                            *reinterpret_cast<float4*>(o_dst + d_base) =
                                make_float4(o_acc[r][0].x, o_acc[r][0].y, o_acc[r][1].x, o_acc[r][1].y);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int b = 0; b < PAIRS; ++b) {
                        int d0 = d_base + b * 2;
                        int d1 = d0 + 1;
                        if (d0 < head_dim) o_dst[d0] = o_acc[r][b].x;
                        if (d1 < head_dim) o_dst[d1] = o_acc[r][b].y;
                    }
                }
            }
        }
    }
    sealkv_pdl_trigger();
}


__global__ __launch_bounds__(128) void kv_compact_accepted_path_kernel(
    uint8_t* __restrict__ k_nvfp4,
    uint8_t* __restrict__ k_scales,
    uint8_t* __restrict__ v_nvfp4,
    uint8_t* __restrict__ v_scales,
    half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    const int32_t* __restrict__ d_block_table,
    const int32_t* __restrict__ d_accept_path,
    int32_t base_kv,
    int32_t keep_n,
    int64_t layer_k_stride,
    int64_t layer_ks_stride,
    int64_t layer_v_stride,
    int64_t layer_vs_stride,
    int64_t layer_sk_stride,
    int32_t max_seq_pages,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    const half* __restrict__ k_mean_fp16 = nullptr,
    int64_t layer_km_stride = 0)
{
    sealkv_pdl_wait();

    __shared__ half sh_k_f16[TREE_COMPACT_MAX_KEEP][TREE_COMPACT_MAX_HD];
    __shared__ half sh_v_f16[TREE_COMPACT_MAX_KEEP][TREE_COMPACT_MAX_HD];
    __shared__ uint8_t sh_k_pk[TREE_COMPACT_MAX_KEEP][TREE_COMPACT_MAX_HD / 2];
    __shared__ uint8_t sh_v_pk[TREE_COMPACT_MAX_KEEP][TREE_COMPACT_MAX_HD / 2];
    __shared__ uint8_t sh_k_sc[TREE_COMPACT_MAX_KEEP][TREE_COMPACT_MAX_HD / 16];
    __shared__ uint8_t sh_v_sc[TREE_COMPACT_MAX_KEEP][TREE_COMPACT_MAX_HD / 16];
    __shared__ int32_t sh_src_phys[TREE_COMPACT_MAX_KEEP];
    __shared__ uint8_t sh_valid[TREE_COMPACT_MAX_KEEP];

    const int layer = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;

    const int pk_bytes = head_dim >> 1;
    const int sc_bytes = head_dim >> 4;
    const int64_t pk_tok_stride = (int64_t)num_kv_heads * pk_bytes;
    const int64_t sc_tok_stride = (int64_t)num_kv_heads * sc_bytes;
    const int64_t pk_kvh_off = (int64_t)kvh * pk_bytes;
    const int64_t sc_kvh_off = (int64_t)kvh * sc_bytes;
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

    const bool has_nvfp4 = (k_nvfp4 != nullptr && k_scales != nullptr &&
                            v_nvfp4 != nullptr && v_scales != nullptr);
    const bool has_fp16 = (sealkv_fp16 != nullptr && page_fp16_slot != nullptr &&
                           layer_sk_stride > 0);
    const bool has_kmean = (k_mean_fp16 != nullptr && layer_km_stride > 0);

    uint8_t* lk_pk = has_nvfp4 ? (k_nvfp4 + (int64_t)layer * layer_k_stride) : nullptr;
    __nv_fp8_e4m3* lk_sc = has_nvfp4 ? reinterpret_cast<__nv_fp8_e4m3*>(k_scales + (int64_t)layer * layer_ks_stride) : nullptr;
    uint8_t* lv_pk = has_nvfp4 ? (v_nvfp4 + (int64_t)layer * layer_v_stride) : nullptr;
    __nv_fp8_e4m3* lv_sc = has_nvfp4 ? reinterpret_cast<__nv_fp8_e4m3*>(v_scales + (int64_t)layer * layer_vs_stride) : nullptr;
    half* l_sk = has_fp16
        ? reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(sealkv_fp16) + (int64_t)layer * layer_sk_stride)
        : nullptr;
    const half* l_km = has_kmean
        ? reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(k_mean_fp16) + (int64_t)layer * layer_km_stride)
        : nullptr;

    // Phase 1: reconstruct FP16 K/V for all accepted source slots into shared memory.
    for (int i = 0; i < keep_n; ++i) {
        const int src_pos = base_kv + d_accept_path[i];
        const int src_p = src_pos / page_size;
        const int src_t = src_pos - src_p * page_size;
        const int src_phys = (src_pos >= 0 && src_p < max_seq_pages) ? d_block_table[src_p] : -1;

        if (tid == 0) {
            sh_valid[i] = 0u;
            sh_src_phys[i] = src_phys;
        }
        if (src_phys >= 0) {
            if (has_nvfp4) {
                const int64_t tok_pk_base = ((int64_t)src_phys * page_size + src_t) * pk_tok_stride + pk_kvh_off;
                const int64_t tok_sc_base = ((int64_t)src_phys * page_size + src_t) * sc_tok_stride + sc_kvh_off;
                for (int b = tid; b < pk_bytes; b += 128) {
                    sh_k_pk[i][b] = lk_pk[tok_pk_base + b];
                    sh_v_pk[i][b] = lv_pk[tok_pk_base + b];
                }
                for (int s = tid; s < sc_bytes; s += 128) {
                    sh_k_sc[i][s] = reinterpret_cast<const uint8_t*>(lk_sc)[tok_sc_base + s];
                    sh_v_sc[i][s] = reinterpret_cast<const uint8_t*>(lv_sc)[tok_sc_base + s];
                }
            }
            const int src_slot = has_fp16 ? page_fp16_slot[src_phys] : -1;
            if (has_fp16 && src_slot >= 0) {
                if (tid == 0) sh_valid[i] = 1u;
                const int64_t tok_off = ((int64_t)src_t * num_kv_heads + kvh) * head_dim;
                const int64_t k_off = ((int64_t)src_slot * 2 + 0) * slot_plane_stride + tok_off;
                const int64_t v_off = ((int64_t)src_slot * 2 + 1) * slot_plane_stride + tok_off;
                for (int d = tid; d < head_dim; d += 128) {
                    sh_k_f16[i][d] = l_sk[k_off + d];
                    sh_v_f16[i][d] = l_sk[v_off + d];
                }
            } else if (has_nvfp4) {
                if (tid == 0) sh_valid[i] = 1u;
                const int64_t tok_pk_base = ((int64_t)src_phys * page_size + src_t) * pk_tok_stride + pk_kvh_off;
                const int64_t tok_sc_base = ((int64_t)src_phys * page_size + src_t) * sc_tok_stride + sc_kvh_off;
                const int64_t km_base = ((int64_t)src_phys * num_kv_heads + kvh) * head_dim;
                for (int b = tid; b < pk_bytes; b += 128) {
                    const int blk = b >> 3;
                    const int d0 = b << 1;
                    const float ks = (float)lk_sc[tok_sc_base + blk];
                    const float vs = (float)lv_sc[tok_sc_base + blk];
                    half2 kh = decode_e2m1x2(lk_pk[tok_pk_base + b]);
                    half2 vh = decode_e2m1x2(lv_pk[tok_pk_base + b]);
                    float2 kf = __half22float2(kh);
                    float2 vf = __half22float2(vh);
                    float km0 = l_km ? __half2float(l_km[km_base + d0]) : 0.0f;
                    float km1 = l_km ? __half2float(l_km[km_base + d0 + 1]) : 0.0f;
                    sh_k_f16[i][d0]     = __float2half_rn(kf.x * ks + km0);
                    sh_k_f16[i][d0 + 1] = __float2half_rn(kf.y * ks + km1);
                    sh_v_f16[i][d0]     = __float2half_rn(vf.x * vs);
                    sh_v_f16[i][d0 + 1] = __float2half_rn(vf.y * vs);
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: write FP16 if dst_slot >= 0 AND re-quantize against k_mean[dst_phys] if writing NVFP4.
    for (int i = 0; i < keep_n; ++i) {
        if (d_accept_path[i] == i) continue;
        if (!sh_valid[i]) continue;
        const int dst_pos = base_kv + i;
        const int dst_p = dst_pos / page_size;
        const int dst_t = dst_pos - dst_p * page_size;
        const int dst_phys = (dst_pos >= 0 && dst_p < max_seq_pages) ? d_block_table[dst_p] : -1;
        if (dst_phys < 0) continue;

        if (has_fp16) {
            const int dst_slot = page_fp16_slot[dst_phys];
            if (dst_slot >= 0) {
                const int64_t tok_off = ((int64_t)dst_t * num_kv_heads + kvh) * head_dim;
                const int64_t k_off = ((int64_t)dst_slot * 2 + 0) * slot_plane_stride + tok_off;
                const int64_t v_off = ((int64_t)dst_slot * 2 + 1) * slot_plane_stride + tok_off;
                for (int d = tid; d < head_dim; d += 128) {
                    l_sk[k_off + d] = sh_k_f16[i][d];
                    l_sk[v_off + d] = sh_v_f16[i][d];
                }
            }
        }
        if (has_nvfp4) {
            const int64_t tok_pk_base = ((int64_t)dst_phys * page_size + dst_t) * pk_tok_stride + pk_kvh_off;
            const int64_t tok_sc_base = ((int64_t)dst_phys * page_size + dst_t) * sc_tok_stride + sc_kvh_off;
            if (sh_src_phys[i] == dst_phys) {
                for (int b = tid; b < pk_bytes; b += 128) {
                    lk_pk[tok_pk_base + b] = sh_k_pk[i][b];
                    lv_pk[tok_pk_base + b] = sh_v_pk[i][b];
                }
                for (int s = tid; s < sc_bytes; s += 128) {
                    reinterpret_cast<uint8_t*>(lk_sc)[tok_sc_base + s] = sh_k_sc[i][s];
                    reinterpret_cast<uint8_t*>(lv_sc)[tok_sc_base + s] = sh_v_sc[i][s];
                }
            } else {
                const int64_t km_base = ((int64_t)dst_phys * num_kv_heads + kvh) * head_dim;
                for (int blk = tid; blk < sc_bytes; blk += 128) {
                    const int d_base = blk << 4;
                    float kv[16], vv[16];
                    float kamax = 0.0f, vamax = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        float km = l_km ? __half2float(l_km[km_base + d_base + e]) : 0.0f;
                        kv[e] = __half2float(sh_k_f16[i][d_base + e]) - km;
                        vv[e] = __half2float(sh_v_f16[i][d_base + e]);
                        kamax = fmaxf(kamax, fabsf(kv[e]));
                        vamax = fmaxf(vamax, fabsf(vv[e]));
                    }
                    __nv_fp8_e4m3 ks = __nv_fp8_e4m3(fminf(es_internal::es_fdiv6_rn_fast(kamax), 448.0f));
                    __nv_fp8_e4m3 vs = __nv_fp8_e4m3(fminf(es_internal::es_fdiv6_rn_fast(vamax), 448.0f));
                    float kden = ((float)ks == 0.0f) ? 1.0f : (float)ks;
                    float vden = ((float)vs == 0.0f) ? 1.0f : (float)vs;
                    lk_sc[tok_sc_base + blk] = ks;
                    lv_sc[tok_sc_base + blk] = vs;
                    const int64_t pk_off = tok_pk_base + (int64_t)blk * 8;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        lk_pk[pk_off + p] = quant_e2m1x2(kv[2 * p] / kden, kv[2 * p + 1] / kden);
                        lv_pk[pk_off + p] = quant_e2m1x2(vv[2 * p] / vden, vv[2 * p + 1] / vden);
                    }
                }
            }
        }
    }

    sealkv_pdl_trigger();
}


template <int SPLIT_Y, int MAX_HEAD_DIM>
__global__ void nvfp4_paged_decode_splitkv_kernel(
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    EsGraphDesc desc,
    half* __restrict__ out,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* __restrict__ d_topk_indices,
    int32_t top_k)
{
    constexpr int ELEMS = MAX_HEAD_DIM / 32;
    constexpr int PAIRS = ELEMS / 2;
    __shared__ float sh_m[SPLIT_Y];
    __shared__ float sh_l[SPLIT_Y];
    __shared__ float sh_o[SPLIT_Y][MAX_HEAD_DIM];

    int row = blockIdx.x;
    if (row >= desc.active_rows) return;
    int qh = blockIdx.y;
    int kvh = qh / (num_q_heads / num_kv_heads);
    int lane = threadIdx.x;
    int ty = threadIdx.y;

    int seqlen = desc.d_cache_seqlens[row] + desc.extra_tokens;
    const int64_t q_base = ((int64_t)row * num_q_heads + qh) * head_dim;
    if (seqlen <= 0) {
        if (ty == 0) {
            for (int d = lane; d < head_dim; d += 32) {
                out[q_base + d] = __float2half(0.0f);
            }
        }
        return;
    }

    const int d_base = lane * ELEMS;
    const bool vec_ok = ((head_dim & (ELEMS - 1)) == 0);
    float2 qv[PAIRS];
    float2 o_acc[PAIRS];
    if (vec_ok) {
        if (d_base < head_dim) {
            if constexpr (ELEMS == 8) {
                uint4 qu = *reinterpret_cast<const uint4*>(q + q_base + d_base);
                const half2* qh2 = reinterpret_cast<const half2*>(&qu);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    qv[b] = __half22float2(qh2[b]);
                    o_acc[b] = make_float2(0.0f, 0.0f);
                }
            } else {
                uint2 qu = *reinterpret_cast<const uint2*>(q + q_base + d_base);
                const half2* qh2 = reinterpret_cast<const half2*>(&qu);
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    qv[b] = __half22float2(qh2[b]);
                    o_acc[b] = make_float2(0.0f, 0.0f);
                }
            }
        } else {
            #pragma unroll
            for (int b = 0; b < PAIRS; ++b) {
                qv[b] = make_float2(0.0f, 0.0f);
                o_acc[b] = make_float2(0.0f, 0.0f);
            }
        }
    } else {
        #pragma unroll
        for (int b = 0; b < PAIRS; ++b) {
            int d0 = d_base + b * 2;
            int d1 = d0 + 1;
            qv[b].x = (d0 < head_dim) ? __half2float(q[q_base + d0]) : 0.0f;
            qv[b].y = (d1 < head_dim) ? __half2float(q[q_base + d1]) : 0.0f;
            o_acc[b] = make_float2(0.0f, 0.0f);
        }
    }

    sm_scale *= 1.4426950408889634f;
    float m_max = -1e30f, l_sum = 0.0f;
    int n_pages = min((seqlen + page_size - 1) / page_size, desc.max_seq_pages);
    int blocks_per_head = head_dim / 16;
    int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
    const int64_t pk_tok_stride = (int64_t)num_kv_heads * (head_dim / 2);
    const int64_t sc_tok_stride = (int64_t)num_kv_heads * blocks_per_head;
    const int64_t pk_kvh_off = (int64_t)kvh * (head_dim / 2);
    const int64_t sc_kvh_off = (int64_t)kvh * blocks_per_head;

    bool use_topk = (d_topk_indices != nullptr && top_k > 0 && top_k < n_pages);
    int loop_n = use_topk ? top_k : n_pages;

    for (int pi = 0; pi < loop_n; ++pi) {
        int p = use_topk ? d_topk_indices[(int64_t)row * top_k + pi] : pi;
        if (p < 0 || p >= n_pages) continue;
        int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p];
        if (phys < 0) continue;
        int fp16_slot = (page_fp16_slot && sealkv_fp16) ? page_fp16_slot[phys] : -1;
        int tok_end = min(page_size, seqlen - p * page_size);

        if (fp16_slot >= 0) {
            const int64_t k_plane = ((int64_t)fp16_slot * 2 + 0) * slot_plane_stride;
            const int64_t v_plane = ((int64_t)fp16_slot * 2 + 1) * slot_plane_stride;
            for (int t = ty; t < tok_end; t += SPLIT_Y) {
                int64_t tok_off = ((int64_t)t * num_kv_heads + kvh) * head_dim;
                decode_process_token_fp16<MAX_HEAD_DIM>(
                    qv, o_acc, m_max, l_sum, sealkv_fp16,
                    k_plane + tok_off, v_plane + tok_off,
                    lane, head_dim, vec_ok, sm_scale);
            }
        } else {
            const int64_t km_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim;
            float q_km_dot = decode_compute_q_km_dot<MAX_HEAD_DIM>(qv, k_mean, km_base, lane, head_dim, vec_ok);
            const int64_t page_tok_base = (int64_t)phys * page_size;
            for (int t = ty; t < tok_end; t += SPLIT_Y) {
                int64_t tok_pk_base = (page_tok_base + t) * pk_tok_stride + pk_kvh_off;
                int64_t tok_sc_base = (page_tok_base + t) * sc_tok_stride + sc_kvh_off;
                decode_process_token_vec<MAX_HEAD_DIM>(
                    qv, o_acc, m_max, l_sum,
                    k_nvfp4, k_scales, v_nvfp4, v_scales,
                    tok_pk_base, tok_sc_base,
                    lane, head_dim, vec_ok, q_km_dot, sm_scale);
            }
        }
    }

    if (lane == 0) {
        sh_m[ty] = m_max;
        sh_l[ty] = l_sum;
    }
    #pragma unroll
    for (int b = 0; b < PAIRS; ++b) {
        int d0 = d_base + b * 2;
        int d1 = d0 + 1;
        if (d0 < head_dim) sh_o[ty][d0] = o_acc[b].x;
        if (d1 < head_dim) sh_o[ty][d1] = o_acc[b].y;
    }
    __syncthreads();

    if (ty == 0) {
        float m_global = -1e30f;
        #pragma unroll
        for (int s = 0; s < SPLIT_Y; ++s) {
            if (sh_l[s] > 0.0f) {
                m_global = fmaxf(m_global, sh_m[s]);
            }
        }
        float l_global = 0.0f;
        float scale_s[SPLIT_Y];
        #pragma unroll
        for (int s = 0; s < SPLIT_Y; ++s) {
            if (sh_l[s] > 0.0f) {
                scale_s[s] = exp2f(sh_m[s] - m_global);
                l_global += sh_l[s] * scale_s[s];
            } else {
                scale_s[s] = 0.0f;
            }
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float o_tot = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLIT_Y; ++s) {
                o_tot = fmaf(sh_o[s][d], scale_s[s], o_tot);
            }
            out[q_base + d] = __float2half(o_tot * inv_l);
        }
    }
}

__global__ void nvfp4_paged_decode_kernel(
    const half* __restrict__ q,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    EsGraphDesc desc,
    half* __restrict__ out,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale,
    const int32_t* __restrict__ d_topk_indices,
    int32_t top_k)
{
    __shared__ float sh_warps[32];
    int row = blockIdx.x;
    if (row >= desc.active_rows) return;  // Bucket boundary clamp
    int qh = blockIdx.y;
    int kvh = qh / (num_q_heads / num_kv_heads);
    int d = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    bool active_d = (d < head_dim);

    int seqlen = desc.d_cache_seqlens[row] + desc.extra_tokens;
    if (seqlen <= 0) {
        if (active_d) {
            out[((int64_t)row * num_q_heads + qh) * head_dim + d] = __float2half(0.0f);
        }
        return;
    }

    float qv = active_d ? __half2float(q[((int64_t)row * num_q_heads + qh) * head_dim + d]) : 0.0f;
    sm_scale *= 1.4426950408889634f;
    float m_max = -1e30f, l_sum = 0.0f;
    float o_acc = 0.0f;
    int n_pages = min((seqlen + page_size - 1) / page_size, desc.max_seq_pages);
    int blocks_per_head = head_dim / 16;
    int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

    bool use_topk = (d_topk_indices != nullptr && top_k > 0 && top_k < n_pages);
    int loop_n = use_topk ? top_k : n_pages;
    for (int pi = 0; pi < loop_n; ++pi) {
        int p = use_topk ? d_topk_indices[(int64_t)row * top_k + pi] : pi;
        if (p < 0 || p >= n_pages) continue;
        int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p];
        if (phys < 0) continue;
        int fp16_slot = page_fp16_slot ? page_fp16_slot[phys] : -1;
        int tok_end = min(page_size, seqlen - p * page_size);
        float km = (active_d && k_mean) ? __half2float(k_mean[((int64_t)phys * num_kv_heads + kvh) * head_dim + d]) : 0.0f;

        for (int t = 0; t < tok_end; ++t) {
            float kv = 0.0f, vv = 0.0f;
            if (active_d) {
                if (fp16_slot >= 0 && sealkv_fp16) {
                    int64_t tok_off = ((int64_t)t * num_kv_heads + kvh) * head_dim + d;
                    int64_t k_off = ((int64_t)fp16_slot * 2 + 0) * slot_plane_stride + tok_off;
                    int64_t v_off = ((int64_t)fp16_slot * 2 + 1) * slot_plane_stride + tok_off;
                    kv = __half2float(sealkv_fp16[k_off]);
                    vv = __half2float(sealkv_fp16[v_off]);
                } else {
                    int64_t pk_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * (head_dim / 2)) + (int64_t)kvh * (head_dim / 2) + (d / 2);
                    int64_t sc_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * blocks_per_head) + (int64_t)kvh * blocks_per_head + (d / 16);
                    half2 kd = decode_e2m1x2(k_nvfp4[pk_off]);
                    half2 vd = decode_e2m1x2(v_nvfp4[pk_off]);
                    float k_elem = (d & 1) ? __half2float(kd.y) : __half2float(kd.x);
                    float v_elem = (d & 1) ? __half2float(vd.y) : __half2float(vd.x);
                    kv = k_elem * (float)k_scales[sc_off] + km;
                    vv = v_elem * (float)v_scales[sc_off];
                }
            }
            float prod = block_reduce_sum_warps(qv * kv, sh_warps, num_warps);
            float score = prod * sm_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = exp2f(m_max - m_new);
            float w = exp2f(score - m_new);
            l_sum = l_sum * alpha + w;
            o_acc = o_acc * alpha + w * vv;
            m_max = m_new;
        }
    }
    if (active_d) {
        out[((int64_t)row * num_q_heads + qh) * head_dim + d] = __float2half(l_sum > 0.0f ? (o_acc / l_sum) : 0.0f);
    }
}

// Compacts non-contiguous accepted TreeWY KV slots [base_kv + path[0..keep_n-1]]
// into contiguous [base_kv .. base_kv + keep_n - 1] across all QSA layers.
// Phase 1 reconstructs FP16 K/V (from FP16 slot if src_slot >= 0, else dequantizes NVFP4 + k_mean[src_phys]).
// Phase 2 writes FP16 if dst_slot >= 0 AND re-quantizes against k_mean[dst_phys] if NVFP4 is enabled.


}  // namespace

namespace es_internal_sealkv {

void launch_paged_decode_fallback(
    const half* q, const uint8_t* k_nvfp4, const __nv_fp8_e4m3* k_scales_e4m3,
    const half* k_mean_fp16, const uint8_t* v_nvfp4, const __nv_fp8_e4m3* v_scales_e4m3,
    const half* sealkv_fp16, const int32_t* page_fp16_slot, const EsGraphDesc& desc, half* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    cudaStream_t stream)
{
    dim3 grid((unsigned)desc.bucket_rows, (unsigned)num_q_heads, 1);
    if (head_dim <= 128) {
        dim3 block(32u, 8u, 1u);
        nvfp4_paged_decode_splitkv_kernel<8, 128><<<grid, block, 0, stream>>>(
            q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3,
            sealkv_fp16, page_fp16_slot, desc, out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k);
    } else if (head_dim <= 256) {
        dim3 block(32u, 8u, 1u);
        nvfp4_paged_decode_splitkv_kernel<8, 256><<<grid, block, 0, stream>>>(
            q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3,
            sealkv_fp16, page_fp16_slot, desc, out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k);
    } else {
        int threads = ((head_dim + 31) / 32) * 32;
        dim3 block((unsigned)threads, 1, 1);
        nvfp4_paged_decode_kernel<<<grid, block, 0, stream>>>(
            q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3,
            sealkv_fp16, page_fp16_slot, desc, out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k);
    }
}

}  // namespace es_internal_sealkv

extern "C" {

static es_status_t launch_nvfp4_paged_decode_mr_impl(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    void* out, const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, int32_t prefer_shared_kv, es_stream_t stream)
{
    const bool fused_gate = (gate_buf != nullptr && out_had != nullptr);
    if (rows == 0) return ES_OK;
    if (rows == 1) {
        if (fused_gate) {
            return es_nvfp4_paged_attn_decode_gated_suh_had(
                q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
                page_fp16_slot, desc, gate_buf, o_suh, out_had, num_q_heads, num_kv_heads, head_dim,
                page_size, sm_scale, d_topk_indices, top_k, stream);
        }
        return es_nvfp4_paged_attn_decode(
            q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
            page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim,
            page_size, sm_scale, d_topk_indices, top_k, stream);
    }
    const int g_ratio = (num_q_heads % num_kv_heads == 0) ? (num_q_heads / num_kv_heads) : 0;
    if (g_ratio >= 1 && g_ratio <= 16 &&
        rows <= 8 &&
        num_q_heads <= SPLITKV_MAX_QH &&
        head_dim <= SPLITKV_MAX_HD) {
        int sm_count = sealkv_device_sm_count();
        int hw_max_splits = (sm_count + 1) / 2;
        if (hw_max_splits < 4) hw_max_splits = 4;
        if (hw_max_splits > SPLITKV_MAX_SPLITS) hw_max_splits = SPLITKV_MAX_SPLITS;
        int32_t user_cap = es_internal_sealkv::get_sealkv_max_splits();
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

        int nw = (g_ratio < 4) ? 4 : g_ratio;
        int num_splits = 2;
        cudaError_t err = cudaSuccess;
        const bool use_shared_kv = (rows >= 2 && rows <= 4) &&
            (desc->active_rows <= 1) &&
            ((prefer_shared_kv > 0) || (prefer_shared_kv < 0 && est_kv_toks >= 2048));
        if (use_shared_kv) {
            float* d_skv_m = nullptr;
            float* d_skv_l = nullptr;
            float* d_skv_o = nullptr;
            if (!es_internal_sealkv::get_splitkv_buffers((cudaStream_t)stream, &d_skv_m, &d_skv_l, &d_skv_o)) return ES_ERR_CUDA;
            num_splits = (target_ctas + num_kv_heads - 1) / num_kv_heads;
            if (num_splits > max_splits_for_rows) num_splits = max_splits_for_rows;
            if (num_splits > ctx_cap) num_splits = ctx_cap;
            if (num_splits < 2) num_splits = 2;

            dim3 grid_part(1u, (unsigned)num_kv_heads, (unsigned)num_splits);
            dim3 block_part(32u, (unsigned)nw, 1u);
            if (head_dim <= 128) {
                err = sealkv_launch_pdl(
                    nvfp4_paged_decode_gqa_shared_kv_mr_part_kernel<128, 4>, grid_part, block_part, 0, (cudaStream_t)stream,
                    (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                    (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                    (const half*)sealkv_fp16, page_fp16_slot, *desc,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                    d_topk_indices, top_k, num_splits, rows, d_skv_m, d_skv_l, d_skv_o);
            } else {
                err = sealkv_launch_pdl(
                    nvfp4_paged_decode_gqa_shared_kv_mr_part_kernel<256, 4>, grid_part, block_part, 0, (cudaStream_t)stream,
                    (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                    (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                    (const half*)sealkv_fp16, page_fp16_slot, *desc,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                    d_topk_indices, top_k, num_splits, rows, d_skv_m, d_skv_l, d_skv_o);
            }
        } else {
            num_splits = (target_ctas + rows * num_kv_heads - 1) / (rows * num_kv_heads);
            if (num_splits > max_splits_for_rows) num_splits = max_splits_for_rows;
            if (num_splits > ctx_cap) num_splits = ctx_cap;
            if (num_splits < 2) num_splits = 2;

            dim3 grid_part((unsigned)rows, (unsigned)num_kv_heads, (unsigned)num_splits);
            dim3 block_part(32u, (unsigned)nw, 1u);
            err = es_internal_sealkv::launch_gqa_splitkv_part_mr(
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot, *desc,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                d_topk_indices, top_k, num_splits, rows, grid_part, block_part, (cudaStream_t)stream);
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;
        const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
        err = es_internal_sealkv::launch_splitkv_combine_mr(
            *desc, (half*)out, num_q_heads, head_dim, page_size, top_k_active, num_splits, rows,
            (const half*)gate_buf, (const half*)o_suh, (half*)out_had, (cudaStream_t)stream);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    if (g_ratio >= 1 && g_ratio <= 16 &&
        rows > 8 && rows <= WIDE_VERIFY_MAX_ROWS &&
        num_q_heads <= SPLITKV_MAX_QH &&
        head_dim <= SPLITKV_MAX_HD) {
        return es_internal_sealkv::launch_nvfp4_paged_wide_verify_impl(
            q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
            page_fp16_slot, desc, out, gate_buf, o_suh, out_had,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, 0, rows, stream);
    }
    es_status_t st = es_nvfp4_paged_attn_prefill(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3,
        sealkv_fp16, page_fp16_slot, desc, out, rows,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, stream);
    if (st != ES_OK || !fused_gate) return st;
    if (static_cast<int64_t>(num_q_heads) * head_dim > INT32_MAX) {
        return ES_ERR_INVALID_ARG;
    }
    return es_attn_sigmoid_gate_suh_had_f16(
        out, gate_buf, o_suh, out_had, rows, num_q_heads * head_dim, stream);
}

es_status_t es_nvfp4_paged_attn_decode_mr_ex(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, int32_t prefer_shared_kv, es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc || !out ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 || page_size <= 0 || rows < 0) {
        return ES_ERR_INVALID_ARG;
    }
    return launch_nvfp4_paged_decode_mr_impl(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
        page_fp16_slot, desc, out, nullptr, nullptr, nullptr,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k,
        rows, prefer_shared_kv, stream);
}

es_status_t es_nvfp4_paged_attn_decode_mr_gated(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, int32_t prefer_shared_kv, es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc ||
        !gate_buf || !out_had ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 ||
        (head_dim & 127) != 0 || page_size <= 0 || rows < 0) {
        return ES_ERR_INVALID_ARG;
    }
    return launch_nvfp4_paged_decode_mr_impl(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
        page_fp16_slot, desc, out_had, gate_buf, o_suh, out_had,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k,
        rows, prefer_shared_kv, stream);
}


es_status_t es_nvfp4_paged_attn_decode_mr(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t rows, es_stream_t stream)
{
    return es_nvfp4_paged_attn_decode_mr_ex(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
        page_fp16_slot, desc, out, num_q_heads, num_kv_heads, head_dim,
        page_size, sm_scale, d_topk_indices, top_k, rows, -1, stream);
}


es_status_t es_kv_compact_accepted_path(
    void* k_nvfp4,
    void* k_scales_e4m3,
    void* v_nvfp4,
    void* v_scales_e4m3,
    void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const int32_t* d_block_table,
    const int32_t* d_accept_path,
    int32_t base_kv,
    int32_t keep_n,
    int32_t kv_num_layers,
    int64_t layer_k_stride,
    int64_t layer_ks_stride,
    int64_t layer_v_stride,
    int64_t layer_vs_stride,
    int64_t layer_sk_stride,
    int32_t max_seq_pages,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream)
{
    if (!d_block_table || !d_accept_path || base_kv < 0 || keep_n < 0 || kv_num_layers < 0 ||
        max_seq_pages <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim & 15) != 0 ||
        page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (keep_n == 0 || kv_num_layers == 0) return ES_OK;
    if (keep_n > TREE_COMPACT_MAX_KEEP || head_dim > TREE_COMPACT_MAX_HD) {
        return ES_ERR_UNSUPPORTED;
    }
    dim3 grid((unsigned)kv_num_layers, (unsigned)num_kv_heads, 1u);
    dim3 block(128u, 1u, 1u);
    cudaError_t err = sealkv_launch_pdl(
        kv_compact_accepted_path_kernel, grid, block, 0, (cudaStream_t)stream,
        (uint8_t*)k_nvfp4, (uint8_t*)k_scales_e4m3, (uint8_t*)v_nvfp4, (uint8_t*)v_scales_e4m3,
        (half*)sealkv_fp16, page_fp16_slot, d_block_table, d_accept_path,
        base_kv, keep_n, layer_k_stride, layer_ks_stride, layer_v_stride, layer_vs_stride,
        layer_sk_stride, max_seq_pages, num_kv_heads, head_dim, page_size,
        (const half*)nullptr, int64_t(0));
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}


}  // extern "C"
