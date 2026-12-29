// Wide speculative verification SealKV GQA split-KV attention kernel.

#include "sealkv_decode_internal.cuh"

using namespace es_internal_sealkv;

namespace {

template <int MAX_HEAD_DIM, int ROW_TILE>
__global__ void nvfp4_paged_wide_verify_gqa_splitkv_part_kernel(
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
    int32_t local_tail_pages,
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

    __shared__ alignas(16) half sh_k[TILE_T][MAX_HEAD_DIM];
    __shared__ alignas(16) half sh_v[TILE_T][MAX_HEAD_DIM];

    const int row_tile = (int)blockIdx.x;
    const int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
    const bool is_batched = (desc.active_rows > 1 && extra > 0);
    int batch_row = 0;
    int t_tile_start = 0;
    int row_start = 0;
    int tile_rows = 0;
    if (is_batched) {
        const int tiles_per_lane = (extra + ROW_TILE - 1) / ROW_TILE;
        batch_row = row_tile / tiles_per_lane;
        const int tile_in_lane = row_tile - batch_row * tiles_per_lane;
        t_tile_start = tile_in_lane * ROW_TILE;
        row_start = batch_row * extra + t_tile_start;
        if (batch_row >= desc.active_rows || row_start >= mr_rows) {
            sealkv_pdl_trigger();
            return;
        }
        tile_rows = min(ROW_TILE, min(extra - t_tile_start, mr_rows - row_start));
    } else {
        row_start = row_tile * ROW_TILE;
        if (row_start >= mr_rows) {
            sealkv_pdl_trigger();
            return;
        }
        tile_rows = min(ROW_TILE, mr_rows - row_start);
    }

    const int kvh = (int)blockIdx.y;
    const int split_id = (int)blockIdx.z;
    const int lane = (int)threadIdx.x;
    const int warp_id = (int)threadIdx.y;
    const int nw = (int)blockDim.y;
    const int g_ratio = num_q_heads / num_kv_heads;
    const int qh = kvh * g_ratio + warp_id;
    const bool owns_q = (warp_id < g_ratio);

    const int total_kv = desc.d_cache_seqlens[batch_row] + extra;
    const int base_kv = is_batched ? desc.d_cache_seqlens[batch_row] : (total_kv - mr_rows);
    const int row_base_kv = is_batched ? (base_kv + t_tile_start) : (base_kv + row_start);
    const int tile_max_seqlen = row_base_kv + tile_rows;

    auto write_empty_tile = [&]() {
        if (owns_q && lane == 0) {
            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                if (r < tile_rows) {
                    const int slot = (row_start + r) * num_splits + split_id;
                    const int part_idx = qh * SPLITKV_MAX_ROW_SPLITS + slot;
                    g_splitkv_m[part_idx] = -1e30f;
                    g_splitkv_l[part_idx] = 0.0f;
                }
            }
        }
    };

    if (total_kv <= 0 || tile_max_seqlen <= 0) {
        write_empty_tile();
        sealkv_pdl_trigger();
        return;
    }

    const int total_pages = min((total_kv + page_size - 1) / page_size, desc.max_seq_pages);
    const int n_pages = min((tile_max_seqlen + page_size - 1) / page_size, desc.max_seq_pages);
    const int verify_start_page = (base_kv > 0) ? (base_kv / page_size) : 0;
    int tail_start_page = verify_start_page;
    if (local_tail_pages > 0) {
        int tail_by_param = total_pages - local_tail_pages;
        if (tail_by_param < 0) tail_by_param = 0;
        if (tail_by_param < tail_start_page) tail_start_page = tail_by_param;
    }
    if (tail_start_page > n_pages) tail_start_page = n_pages;
    const int tail_pages = n_pages - tail_start_page;

    const bool use_topk = (d_topk_indices != nullptr && top_k > 0 && top_k < tail_start_page);
    const int total_vpages = use_topk ? (top_k + tail_pages) : n_pages;
    const int total_vtoks = use_topk ? (total_vpages * page_size) : min(tile_max_seqlen, n_pages * page_size);

    const int eff_splits = compute_wide_eff_splits(total_vtoks, num_splits);
    if (split_id >= eff_splits) {
        write_empty_tile();
        sealkv_pdl_trigger();
        return;
    }

    const int base_t = total_vtoks / eff_splits;
    const int rem_t = total_vtoks - base_t * eff_splits;
    const int vtok_start = split_id * base_t + min(split_id, rem_t);
    const int vtok_end = vtok_start + base_t + (split_id < rem_t ? 1 : 0);

    if (vtok_start >= vtok_end) {
        write_empty_tile();
        sealkv_pdl_trigger();
        return;
    }

    const int d_base = lane * ELEMS;
    const bool vec_ok = ((head_dim & (ELEMS - 1)) == 0);
    const float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    const int64_t q_row_stride = (int64_t)num_q_heads * head_dim;
    const int64_t q_head_off = (int64_t)qh * head_dim;

    auto load_q_row = [&](int r_local, float2 (&dst)[PAIRS]) {
        const int64_t q_base = (int64_t)(row_start + r_local) * q_row_stride + q_head_off;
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

    // Keep qv in registers for MAX_HEAD_DIM <= 128; load from L1 per row for MAX_HEAD_DIM == 256 to prevent spilling.
    float2 qv_reg[(ELEMS == 4) ? ROW_TILE : 1][PAIRS];
    float2 o_acc[ROW_TILE][PAIRS];
    float m_max[ROW_TILE];
    float l_sum[ROW_TILE];
    #pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
        #pragma unroll
        for (int b = 0; b < PAIRS; ++b) {
            o_acc[r][b] = make_float2(0.0f, 0.0f);
        }
    }
    if constexpr (ELEMS == 4) {
        #pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            if (owns_q && r < tile_rows) {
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
        int p = pi;
        if (use_topk) {
            if (pi < top_k) {
                p = d_topk_indices[(int64_t)batch_row * top_k + pi];
                if (p < 0 || p >= tail_start_page) continue;
            } else {
                p = tail_start_page + (pi - top_k);
                if (p < 0 || p >= n_pages) continue;
            }
        } else {
            if (p < 0 || p >= n_pages) continue;
        }
        const int phys = desc.d_block_table[(int64_t)batch_row * desc.max_seq_pages + p];
        if (phys < 0) continue;
        const int page_tok_end = min(page_size, tile_max_seqlen - p * page_size);
        const int t_start = (pi == pi_start) ? t_first : 0;
        const int t_end = min(page_tok_end, (pi == pi_last) ? t_last_end : page_size);
        if (t_start >= t_end) continue;

        const int fp16_slot = (page_fp16_slot && sealkv_fp16) ? page_fp16_slot[phys] : -1;
        float q_km_dot[ROW_TILE];
        #pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) q_km_dot[r] = 0.0f;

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
                for (int r = 0; r < ROW_TILE; ++r) {
                    if (r >= tile_rows) break;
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

            // Stage 1: cooperatively load and decode each KV tile once into sh_k/sh_v.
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

            // Stage 2: each warp scores all tile_rows queries for its Q head with exact per-row causal masking.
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
                        for (int r = 0; r < ROW_TILE; ++r) {
                            if (r < tile_rows && tok_pos < row_base_kv + r + 1) {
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
                    for (int r = 0; r < ROW_TILE; ++r) {
                        if (r >= tile_rows) break;
                        const int row_limit = row_base_kv + r + 1;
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
        for (int r = 0; r < ROW_TILE; ++r) {
            if (r >= tile_rows) break;
            const int slot = (row_start + r) * num_splits + split_id;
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

}  // namespace

namespace es_internal_sealkv {

es_status_t launch_nvfp4_paged_wide_verify_impl(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    void* out, const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream)
{
    const int g_ratio = (num_q_heads % num_kv_heads == 0) ? (num_q_heads / num_kv_heads) : 0;
    if (g_ratio < 1 || g_ratio > 16 ||
        rows <= 0 || rows > WIDE_VERIFY_MAX_ROWS ||
        num_q_heads > SPLITKV_MAX_QH ||
        head_dim > SPLITKV_MAX_HD) {
        return ES_ERR_UNSUPPORTED;
    }

    const int row_tiles = (desc->active_rows > 1 && desc->extra_tokens > 0)
        ? (desc->active_rows * ((desc->extra_tokens + WIDE_VERIFY_ROW_TILE - 1) / WIDE_VERIFY_ROW_TILE))
        : ((rows + WIDE_VERIFY_ROW_TILE - 1) / WIDE_VERIFY_ROW_TILE);
    const int sm_count = sealkv_device_sm_count();
    int hw_max_splits = (sm_count + 1) / 2;
    if (hw_max_splits < 4) hw_max_splits = 4;
    if (hw_max_splits > SPLITKV_MAX_SPLITS) hw_max_splits = SPLITKV_MAX_SPLITS;
    int32_t user_cap = es_internal_sealkv::get_sealkv_max_splits();
    if (user_cap > 0 && user_cap < hw_max_splits) hw_max_splits = user_cap;

    int max_splits_for_rows = SPLITKV_MAX_ROW_SPLITS / rows;
    if (max_splits_for_rows > hw_max_splits) max_splits_for_rows = hw_max_splits;
    if (max_splits_for_rows > SPLITKV_MAX_SPLITS) max_splits_for_rows = SPLITKV_MAX_SPLITS;
    if (max_splits_for_rows < 1) max_splits_for_rows = 1;

    int64_t est_kv_toks = (int64_t)desc->max_seq_pages * page_size;
    if (d_topk_indices != nullptr && top_k > 0) {
        int64_t tail_est_pages = (local_tail_pages > 0)
            ? (int64_t)local_tail_pages
            : (int64_t)((rows + page_size - 1) / page_size + 1);
        int64_t tk_toks = ((int64_t)top_k + tail_est_pages) * page_size;
        if (tk_toks < est_kv_toks) est_kv_toks = tk_toks;
    }
    int ctx_cap = (int)((est_kv_toks + 63) / 64);
    if (ctx_cap < 1) ctx_cap = 1;

    const int base_ctas = row_tiles * num_kv_heads;
    int num_splits = (sm_count + base_ctas - 1) / base_ctas;
    if (num_splits > max_splits_for_rows) num_splits = max_splits_for_rows;
    if (num_splits > ctx_cap) num_splits = ctx_cap;
    if (num_splits < 2 && max_splits_for_rows >= 2 && ctx_cap >= 2) num_splits = 2;
    if (num_splits < 1) num_splits = 1;

    const int nw = (g_ratio < 4) ? 4 : g_ratio;
    dim3 grid_part((unsigned)row_tiles, (unsigned)num_kv_heads, (unsigned)num_splits);
    dim3 block_part(32u, (unsigned)nw, 1u);
    float* d_skv_m = nullptr;
    float* d_skv_l = nullptr;
    float* d_skv_o = nullptr;
    if (!es_internal_sealkv::get_splitkv_buffers((cudaStream_t)stream, &d_skv_m, &d_skv_l, &d_skv_o)) return ES_ERR_CUDA;
    cudaError_t err = cudaSuccess;
    if (head_dim <= 128) {
        err = sealkv_launch_pdl(
            nvfp4_paged_wide_verify_gqa_splitkv_part_kernel<128, WIDE_VERIFY_ROW_TILE>,
            grid_part, block_part, 0, (cudaStream_t)stream,
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, local_tail_pages, num_splits, rows, d_skv_m, d_skv_l, d_skv_o);
    } else {
        err = sealkv_launch_pdl(
            nvfp4_paged_wide_verify_gqa_splitkv_part_kernel<256, WIDE_VERIFY_ROW_TILE>,
            grid_part, block_part, 0, (cudaStream_t)stream,
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, local_tail_pages, num_splits, rows, d_skv_m, d_skv_l, d_skv_o);
    }
    if (err != cudaSuccess) return ES_ERR_CUDA;

    const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
    err = es_internal_sealkv::launch_splitkv_combine_wide(
        *desc, (half*)out, num_q_heads, head_dim, page_size, top_k_active, num_splits, rows,
        (const half*)gate_buf, (const half*)o_suh, (half*)out_had, (cudaStream_t)stream);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // namespace es_internal_sealkv

extern "C" {

es_status_t es_nvfp4_paged_attn_wide_verify(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc || !out ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 ||
        page_size <= 0 || local_tail_pages < 0 || rows < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    return es_internal_sealkv::launch_nvfp4_paged_wide_verify_impl(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
        page_fp16_slot, desc, out, nullptr, nullptr, nullptr,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
        d_topk_indices, top_k, local_tail_pages, rows, stream);
}

es_status_t es_nvfp4_paged_attn_wide_verify_gated(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc ||
        !gate_buf || !out_had ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 ||
        (head_dim & 127) != 0 || page_size <= 0 || local_tail_pages < 0 || rows < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    return es_internal_sealkv::launch_nvfp4_paged_wide_verify_impl(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
        page_fp16_slot, desc, out_had, gate_buf, o_suh, out_had,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
        d_topk_indices, top_k, local_tail_pages, rows, stream);
}


}  // extern "C"
