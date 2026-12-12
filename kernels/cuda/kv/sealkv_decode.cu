#include "sealkv_common.cuh"
#include "es_kernels/ops.h"
#include <atomic>

namespace {

constexpr int SPLITKV_MAX_ROW_SPLITS = 1024;
constexpr int SPLITKV_MAX_QH = 32;
constexpr int SPLITKV_MAX_SPLITS = 96;
constexpr int SPLITKV_MAX_HD = 256;
constexpr int WIDE_VERIFY_MAX_ROWS = 256;
constexpr int WIDE_VERIFY_ROW_TILE = 4;

static std::atomic<int32_t> g_sealkv_max_splits{0};

__device__ float g_splitkv_m[SPLITKV_MAX_ROW_SPLITS * SPLITKV_MAX_QH];
__device__ float g_splitkv_l[SPLITKV_MAX_ROW_SPLITS * SPLITKV_MAX_QH];
alignas(16) __device__ float g_splitkv_o[SPLITKV_MAX_ROW_SPLITS * SPLITKV_MAX_QH * SPLITKV_MAX_HD];

constexpr float SEALKV_HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ void sealkv_shuffle_had_f4x32(
    float& h0, float& h1, float& h2, float& h3, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t h01 = (uint64_t)i0 | (((uint64_t)i1) << 32);
        uint64_t h23 = (uint64_t)i2 | (((uint64_t)i3) << 32);
        uint64_t ph01 = __shfl_xor_sync(0xFFFFFFFFu, h01, i);
        uint64_t ph23 = __shfl_xor_sync(0xFFFFFFFFu, h23, i);
        float ph0 = __uint_as_float((uint32_t)(ph01 & 0xFFFFFFFFu));
        float ph1 = __uint_as_float((uint32_t)(ph01 >> 32));
        float ph2 = __uint_as_float((uint32_t)(ph23 & 0xFFFFFFFFu));
        float ph3 = __uint_as_float((uint32_t)(ph23 >> 32));
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        i0 ^= sfm & 0x80000000u;
        i1 ^= sfm & 0x80000000u;
        i2 ^= sfm & 0x80000000u;
        i3 ^= sfm & 0x80000000u;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}


template <int MAX_HEAD_DIM>
__device__ __forceinline__ void decode_process_token_vec(
    const float2 (&qv)[MAX_HEAD_DIM / 64],
    float2 (&o_acc)[MAX_HEAD_DIM / 64],
    float& m_max,
    float& l_sum,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    int64_t tok_pk_base,
    int64_t tok_sc_base,
    int lane,
    int head_dim,
    bool vec_ok,
    float q_km_dot,
    float sm_scale)
{
    constexpr int ELEMS = MAX_HEAD_DIM / 32;
    constexpr int PAIRS = ELEMS / 2;
    const int d_base = lane * ELEMS;

    float2 vf[PAIRS];
    float dot = 0.0f;
    float vs = 1.0f;

    if (vec_ok) {
        if (d_base < head_dim) {
            const int64_t sc_off = tok_sc_base + (d_base >> 4);
            const float ks = (float)k_scales[sc_off];
            vs = (float)v_scales[sc_off];
            float lane_dot = 0.0f;
            if constexpr (ELEMS == 8) {
                uint32_t k_pk4 = *reinterpret_cast<const uint32_t*>(k_nvfp4 + tok_pk_base + (d_base >> 1));
                uint32_t v_pk4 = *reinterpret_cast<const uint32_t*>(v_nvfp4 + tok_pk_base + (d_base >> 1));
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 kf = __half22float2(decode_e2m1x2((uint8_t)((k_pk4 >> (b * 8)) & 0xFFu)));
                    vf[b] = __half22float2(decode_e2m1x2((uint8_t)((v_pk4 >> (b * 8)) & 0xFFu)));
                    lane_dot = fmaf(qv[b].x, kf.x, lane_dot);
                    lane_dot = fmaf(qv[b].y, kf.y, lane_dot);
                }
            } else {
                uint16_t k_pk2 = *reinterpret_cast<const uint16_t*>(k_nvfp4 + tok_pk_base + (d_base >> 1));
                uint16_t v_pk2 = *reinterpret_cast<const uint16_t*>(v_nvfp4 + tok_pk_base + (d_base >> 1));
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float2 kf = __half22float2(decode_e2m1x2((uint8_t)((k_pk2 >> (b * 8)) & 0xFFu)));
                    vf[b] = __half22float2(decode_e2m1x2((uint8_t)((v_pk2 >> (b * 8)) & 0xFFu)));
                    lane_dot = fmaf(qv[b].x, kf.x, lane_dot);
                    lane_dot = fmaf(qv[b].y, kf.y, lane_dot);
                }
            }
            dot = lane_dot * ks;
        } else {
            #pragma unroll
            for (int b = 0; b < PAIRS; ++b) vf[b] = make_float2(0.0f, 0.0f);
        }
    } else {
        #pragma unroll
        for (int b = 0; b < PAIRS; ++b) {
            int d0 = d_base + b * 2;
            int d1 = d0 + 1;
            vf[b] = make_float2(0.0f, 0.0f);
            if (d0 < head_dim) {
                int64_t pk_off = tok_pk_base + (d0 >> 1);
                int64_t sc_off = tok_sc_base + (d0 >> 4);
                float ks = (float)k_scales[sc_off];
                float vs_e = (float)v_scales[sc_off];
                float2 kf = __half22float2(decode_e2m1x2(k_nvfp4[pk_off]));
                float2 vfe = __half22float2(decode_e2m1x2(v_nvfp4[pk_off]));
                dot = fmaf(qv[b].x, kf.x * ks, dot);
                vf[b].x = vfe.x * vs_e;
                if (d1 < head_dim) {
                    dot = fmaf(qv[b].y, kf.y * ks, dot);
                    vf[b].y = vfe.y * vs_e;
                }
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
    }
    float score = (dot + q_km_dot) * sm_scale;
    float m_new = fmaxf(m_max, score);
    float alpha = exp2f(m_max - m_new);
    float w = exp2f(score - m_new);
    l_sum = l_sum * alpha + w;
    float w_vs = w * vs;
    #pragma unroll
    for (int b = 0; b < PAIRS; ++b) {
        o_acc[b].x = fmaf(w_vs, vf[b].x, o_acc[b].x * alpha);
        o_acc[b].y = fmaf(w_vs, vf[b].y, o_acc[b].y * alpha);
    }
    m_max = m_new;
}

template <int MAX_HEAD_DIM>
__device__ __forceinline__ void decode_process_token_fp16(
    const float2 (&qv)[MAX_HEAD_DIM / 64],
    float2 (&o_acc)[MAX_HEAD_DIM / 64],
    float& m_max,
    float& l_sum,
    const half* __restrict__ sealkv_fp16,
    int64_t k_base,
    int64_t v_base,
    int lane,
    int head_dim,
    bool vec_ok,
    float sm_scale)
{
    constexpr int ELEMS = MAX_HEAD_DIM / 32;
    constexpr int PAIRS = ELEMS / 2;
    const int d_base = lane * ELEMS;

    float2 vf[PAIRS];
    float dot = 0.0f;

    if (vec_ok) {
        if (d_base < head_dim) {
            if constexpr (ELEMS == 8) {
                uint4 ku = *reinterpret_cast<const uint4*>(sealkv_fp16 + k_base + d_base);
                uint4 vu = *reinterpret_cast<const uint4*>(sealkv_fp16 + v_base + d_base);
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
                uint2 ku = *reinterpret_cast<const uint2*>(sealkv_fp16 + k_base + d_base);
                uint2 vu = *reinterpret_cast<const uint2*>(sealkv_fp16 + v_base + d_base);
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
        } else {
            #pragma unroll
            for (int b = 0; b < PAIRS; ++b) vf[b] = make_float2(0.0f, 0.0f);
        }
    } else {
        #pragma unroll
        for (int b = 0; b < PAIRS; ++b) {
            int d0 = d_base + b * 2;
            int d1 = d0 + 1;
            vf[b] = make_float2(0.0f, 0.0f);
            if (d0 < head_dim) {
                dot = fmaf(qv[b].x, __half2float(sealkv_fp16[k_base + d0]), dot);
                vf[b].x = __half2float(sealkv_fp16[v_base + d0]);
                if (d1 < head_dim) {
                    dot = fmaf(qv[b].y, __half2float(sealkv_fp16[k_base + d1]), dot);
                    vf[b].y = __half2float(sealkv_fp16[v_base + d1]);
                }
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
    }
    float score = dot * sm_scale;
    float m_new = fmaxf(m_max, score);
    float alpha = exp2f(m_max - m_new);
    float w = exp2f(score - m_new);
    l_sum = l_sum * alpha + w;
    #pragma unroll
    for (int b = 0; b < PAIRS; ++b) {
        o_acc[b].x = fmaf(w, vf[b].x, o_acc[b].x * alpha);
        o_acc[b].y = fmaf(w, vf[b].y, o_acc[b].y * alpha);
    }
    m_max = m_new;
}

template <int MAX_HEAD_DIM>
__device__ __forceinline__ float decode_compute_q_km_dot(
    const float2 (&qv)[MAX_HEAD_DIM / 64],
    const half* __restrict__ k_mean,
    int64_t km_base,
    int lane,
    int head_dim,
    bool vec_ok)
{
    constexpr int ELEMS = MAX_HEAD_DIM / 32;
    constexpr int PAIRS = ELEMS / 2;
    const int d_base = lane * ELEMS;
    float km_dot = 0.0f;
    if (k_mean) {
        if (vec_ok) {
            if (d_base < head_dim) {
                if constexpr (ELEMS == 8) {
                    uint4 mu = *reinterpret_cast<const uint4*>(k_mean + km_base + d_base);
                    const half2* mh = reinterpret_cast<const half2*>(&mu);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        float2 mf = __half22float2(mh[b]);
                        km_dot = fmaf(qv[b].x, mf.x, km_dot);
                        km_dot = fmaf(qv[b].y, mf.y, km_dot);
                    }
                } else {
                    uint2 mu = *reinterpret_cast<const uint2*>(k_mean + km_base + d_base);
                    const half2* mh = reinterpret_cast<const half2*>(&mu);
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        float2 mf = __half22float2(mh[b]);
                        km_dot = fmaf(qv[b].x, mf.x, km_dot);
                        km_dot = fmaf(qv[b].y, mf.y, km_dot);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int b = 0; b < PAIRS; ++b) {
                int d0 = d_base + b * 2;
                int d1 = d0 + 1;
                if (d0 < head_dim) km_dot = fmaf(qv[b].x, __half2float(k_mean[km_base + d0]), km_dot);
                if (d1 < head_dim) km_dot = fmaf(qv[b].y, __half2float(k_mean[km_base + d1]), km_dot);
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            km_dot += __shfl_xor_sync(0xFFFFFFFFu, km_dot, mask);
        }
    }
    return km_dot;
}

__device__ __forceinline__ int compute_eff_splits(
    int seqlen,
    int max_seq_pages,
    int page_size,
    int top_k_active,
    int num_splits)
{
    int eff_toks = seqlen;
    int cap_toks = max_seq_pages * page_size;
    if (cap_toks < eff_toks) eff_toks = cap_toks;
    if (top_k_active > 0) {
        int tk_toks = top_k_active * page_size;
        if (tk_toks < eff_toks) eff_toks = tk_toks;
    }
    int eff_splits = (eff_toks + 63) / 64;
    if (eff_splits < 1) eff_splits = 1;
    if (eff_splits > num_splits) eff_splits = num_splits;
    return eff_splits;
}

template <int MAX_HEAD_DIM, bool MULTI_ROW_CAUSAL = false, bool TREE_MASK = false>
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
    const uint16_t* __restrict__ d_tree_mask = nullptr)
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
    const int row = (MULTI_ROW_CAUSAL || TREE_MASK) ? 0 : q_row;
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
        int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
        int total_kv = desc.d_cache_seqlens[0] + extra;
        base_kv = total_kv - mr_rows;
        seqlen = total_kv;
        row_mask = d_tree_mask[q_row];
    } else if constexpr (MULTI_ROW_CAUSAL) {
        int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
        int total_kv = desc.d_cache_seqlens[0] + extra;
        seqlen = total_kv - mr_rows + q_row + 1;
    } else {
        seqlen = desc.d_cache_seqlens[row] + desc.extra_tokens;
    }
    if (seqlen <= 0) {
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
        if (owns_q && lane == 0) {
            const int part_idx = qh * SPLITKV_MAX_ROW_SPLITS + slot;
            g_splitkv_m[part_idx] = -1e30f;
            g_splitkv_l[part_idx] = 0.0f;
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
        const int64_t q_base = (int64_t)q_row * num_q_heads * head_dim + qh * head_dim;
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

    if (owns_q) {
        const int part_idx = qh * SPLITKV_MAX_ROW_SPLITS + slot;
        if (lane == 0) {
            g_splitkv_m[part_idx] = m_max;
            g_splitkv_l[part_idx] = l_sum;
        }
        if (l_sum > 0.0f) {
            float* o_dst = g_splitkv_o + (int64_t)part_idx * SPLITKV_MAX_HD;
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
    int32_t mr_rows)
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

__device__ __forceinline__ int compute_wide_eff_splits(int total_vtoks, int num_splits) {
    int eff_splits = (total_vtoks + 63) / 64;
    if (eff_splits < 1) eff_splits = 1;
    if (eff_splits > num_splits) eff_splits = num_splits;
    return eff_splits;
}

// GQA-packed Split-KV multi-row causal verify kernel supporting rows in 1..128.
// Grid: (ceil(mr_rows / ROW_TILE), num_kv_heads, num_splits)
// Block: (32, max(4, g_ratio), 1)
// Supports optional QSA sparse top-K page selection unioned with the local tail window.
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
    int32_t mr_rows)
{
    sealkv_pdl_wait();
    constexpr int ELEMS = MAX_HEAD_DIM / 32;
    constexpr int PAIRS = ELEMS / 2;
    constexpr int TILE_T = 16;

    __shared__ alignas(16) half sh_k[TILE_T][MAX_HEAD_DIM];
    __shared__ alignas(16) half sh_v[TILE_T][MAX_HEAD_DIM];

    const int row_tile = (int)blockIdx.x;
    const int row_start = row_tile * ROW_TILE;
    if (row_start >= mr_rows) {
        sealkv_pdl_trigger();
        return;
    }
    const int tile_rows = min(ROW_TILE, mr_rows - row_start);

    const int kvh = (int)blockIdx.y;
    const int split_id = (int)blockIdx.z;
    const int lane = (int)threadIdx.x;
    const int warp_id = (int)threadIdx.y;
    const int nw = (int)blockDim.y;
    const int g_ratio = num_q_heads / num_kv_heads;
    const int qh = kvh * g_ratio + warp_id;
    const bool owns_q = (warp_id < g_ratio);

    const int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
    const int total_kv = desc.d_cache_seqlens[0] + extra;
    const int base_kv = total_kv - mr_rows;
    const int tile_max_seqlen = base_kv + row_start + tile_rows;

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
                p = d_topk_indices[pi];
                if (p < 0 || p >= tail_start_page) continue;
            } else {
                p = tail_start_page + (pi - top_k);
                if (p < 0 || p >= n_pages) continue;
            }
        } else {
            if (p < 0 || p >= n_pages) continue;
        }
        const int phys = desc.d_block_table[p];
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
                            if (r < tile_rows && tok_pos < base_kv + row_start + r + 1) {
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
                        const int row_limit = base_kv + row_start + r + 1;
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
    half* out_had = nullptr)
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
    const int64_t q_base = (int64_t)row * num_q_heads * head_dim + qh * head_dim;

    int seqlen = 0;
    if constexpr (TREE_MASK) {
        int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
        seqlen = desc.d_cache_seqlens[0] + extra;
    } else if constexpr (MULTI_ROW || WIDE_VERIFY) {
        int extra = (desc.extra_tokens > 0) ? desc.extra_tokens : mr_rows;
        int total_kv = desc.d_cache_seqlens[0] + extra;
        seqlen = total_kv - mr_rows + row + 1;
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
        float sl = g_splitkv_l[base_idx + s];
        if (sl > 0.0f) {
            m_local = fmaxf(m_local, g_splitkv_m[base_idx + s]);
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
        float sl = (s < eff_splits) ? g_splitkv_l[base_idx + s] : 0.0f;
        bool is_active = (sl > 0.0f);
        float sc = is_active ? exp2f(g_splitkv_m[base_idx + s] - m_global) : 0.0f;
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
            const float* o_ptr = g_splitkv_o + (int64_t)(base_idx + s) * SPLITKV_MAX_HD;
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
                const int col_base = qh * head_dim + blk_off + lane * 4;
                const int64_t g_off = q_base + blk_off + lane * 4;
                float g0, g1, g2, g3;
                if ((reinterpret_cast<uintptr_t>(gate_buf + g_off) & 7u) == 0u) {
                    uint2 gv = *reinterpret_cast<const uint2*>(gate_buf + g_off);
                    float2 gp0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
                    float2 gp1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
                    g0 = gp0.x; g1 = gp0.y; g2 = gp1.x; g3 = gp1.y;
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
                        s0 = sp0.x; s1 = sp0.y; s2 = sp1.x; s3 = sp1.y;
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
        const float* o_ptr = g_splitkv_o + (int64_t)(base_idx + s) * SPLITKV_MAX_HD;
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
    const int64_t q_base = (int64_t)row * num_q_heads * head_dim + qh * head_dim;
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
            out[(int64_t)row * num_q_heads * head_dim + qh * head_dim + d] = __float2half(0.0f);
        }
        return;
    }

    float qv = active_d ? __half2float(q[(int64_t)row * num_q_heads * head_dim + qh * head_dim + d]) : 0.0f;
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
                    int64_t pk_off = ((int64_t)phys * page_size + t) * (num_kv_heads * (head_dim / 2)) + kvh * (head_dim / 2) + (d / 2);
                    int64_t sc_off = ((int64_t)phys * page_size + t) * (num_kv_heads * blocks_per_head) + kvh * blocks_per_head + (d / 16);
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
        out[(int64_t)row * num_q_heads * head_dim + qh * head_dim + d] = __float2half(l_sum > 0.0f ? (o_acc / l_sum) : 0.0f);
    }
}

constexpr int TREE_COMPACT_MAX_KEEP = 16;
constexpr int TREE_COMPACT_MAX_HD = 256;

// Compacts non-contiguous accepted TreeWY KV slots [base_kv + path[0..keep_n-1]]
// into contiguous [base_kv .. base_kv + keep_n - 1] across all QSA layers.
// Phase 1 reconstructs FP16 K/V (from FP16 slot if src_slot >= 0, else dequantizes NVFP4 + k_mean[src_phys]).
// Phase 2 writes FP16 if dst_slot >= 0 AND re-quantizes against k_mean[dst_phys] if NVFP4 is enabled.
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
                    __nv_fp8_e4m3 ks = __nv_fp8_e4m3(fminf(kamax / 6.0f, 448.0f));
                    __nv_fp8_e4m3 vs = __nv_fp8_e4m3(fminf(vamax / 6.0f, 448.0f));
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

    const int row_tiles = (rows + WIDE_VERIFY_ROW_TILE - 1) / WIDE_VERIFY_ROW_TILE;
    const int sm_count = sealkv_device_sm_count();
    int hw_max_splits = (sm_count + 1) / 2;
    if (hw_max_splits < 4) hw_max_splits = 4;
    if (hw_max_splits > SPLITKV_MAX_SPLITS) hw_max_splits = SPLITKV_MAX_SPLITS;
    int32_t user_cap = g_sealkv_max_splits.load(std::memory_order_relaxed);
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
    cudaError_t err = cudaSuccess;
    if (head_dim <= 128) {
        err = sealkv_launch_pdl(
            nvfp4_paged_wide_verify_gqa_splitkv_part_kernel<128, WIDE_VERIFY_ROW_TILE>,
            grid_part, block_part, 0, (cudaStream_t)stream,
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, local_tail_pages, num_splits, rows);
    } else {
        err = sealkv_launch_pdl(
            nvfp4_paged_wide_verify_gqa_splitkv_part_kernel<256, WIDE_VERIFY_ROW_TILE>,
            grid_part, block_part, 0, (cudaStream_t)stream,
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, local_tail_pages, num_splits, rows);
    }
    if (err != cudaSuccess) return ES_ERR_CUDA;

    const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
    dim3 grid_comb((unsigned)rows, (unsigned)num_q_heads, 1u);
    dim3 block_comb(32u, 1u, 1u);
    err = sealkv_launch_pdl(
        nvfp4_paged_decode_splitkv_combine_kernel<true, false, true>,
        grid_comb, block_comb, 0, (cudaStream_t)stream,
        *desc, (half*)out, num_q_heads, head_dim, page_size, top_k_active, num_splits, rows,
        (const half*)gate_buf, (const half*)o_suh, (half*)out_had);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" {

void es_set_sealkv_max_splits(int32_t max_splits) {
    if (max_splits < 0) max_splits = 0;
    if (max_splits > SPLITKV_MAX_SPLITS) max_splits = SPLITKV_MAX_SPLITS;
    g_sealkv_max_splits.store(max_splits, std::memory_order_relaxed);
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
                d_topk_indices, top_k, num_splits, 1, (const uint16_t*)nullptr);
        } else {
            err = sealkv_launch_pdl(
                nvfp4_paged_decode_gqa_splitkv_part_kernel<256, false>, grid_part, block_part, 0, (cudaStream_t)stream,
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot, *desc,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                d_topk_indices, top_k, num_splits, 1, (const uint16_t*)nullptr);
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;
        const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
        dim3 grid_comb((unsigned)desc->bucket_rows, (unsigned)num_q_heads, 1u);
        dim3 block_comb(32u, 1u, 1u);
        err = sealkv_launch_pdl(
            nvfp4_paged_decode_splitkv_combine_kernel<false>, grid_comb, block_comb, 0, (cudaStream_t)stream,
            *desc, (half*)out, num_q_heads, head_dim, page_size, top_k_active, num_splits, 1,
            (const half*)nullptr, (const half*)nullptr, (half*)nullptr);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    dim3 grid((unsigned)desc->bucket_rows, (unsigned)num_q_heads, 1);
    if (head_dim <= 128) {
        dim3 block(32u, 8u, 1u);
        nvfp4_paged_decode_splitkv_kernel<8, 128><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc, (half*)out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k);
    } else if (head_dim <= 256) {
        dim3 block(32u, 8u, 1u);
        nvfp4_paged_decode_splitkv_kernel<8, 256><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc, (half*)out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k);
    } else {
        int threads = ((head_dim + 31) / 32) * 32;
        dim3 block((unsigned)threads, 1, 1);
        nvfp4_paged_decode_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc, (half*)out,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, d_topk_indices, top_k);
    }
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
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
    if (rows == 0) return ES_OK;
    if (rows == 1) {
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

        int nw = (g_ratio < 4) ? 4 : g_ratio;
        int num_splits = 2;
        cudaError_t err = cudaSuccess;
        const bool use_shared_kv = (rows >= 2 && rows <= 4) &&
            ((prefer_shared_kv > 0) || (prefer_shared_kv < 0 && est_kv_toks >= 2048));
        if (use_shared_kv) {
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
                    d_topk_indices, top_k, num_splits, rows);
            } else {
                err = sealkv_launch_pdl(
                    nvfp4_paged_decode_gqa_shared_kv_mr_part_kernel<256, 4>, grid_part, block_part, 0, (cudaStream_t)stream,
                    (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                    (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                    (const half*)sealkv_fp16, page_fp16_slot, *desc,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                    d_topk_indices, top_k, num_splits, rows);
            }
        } else {
            num_splits = (target_ctas + rows * num_kv_heads - 1) / (rows * num_kv_heads);
            if (num_splits > max_splits_for_rows) num_splits = max_splits_for_rows;
            if (num_splits > ctx_cap) num_splits = ctx_cap;
            if (num_splits < 2) num_splits = 2;

            dim3 grid_part((unsigned)rows, (unsigned)num_kv_heads, (unsigned)num_splits);
            dim3 block_part(32u, (unsigned)nw, 1u);
            if (head_dim <= 128) {
                err = sealkv_launch_pdl(
                    nvfp4_paged_decode_gqa_splitkv_part_kernel<128, true>, grid_part, block_part, 0, (cudaStream_t)stream,
                    (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                    (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                    (const half*)sealkv_fp16, page_fp16_slot, *desc,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                    d_topk_indices, top_k, num_splits, rows, (const uint16_t*)nullptr);
            } else {
                err = sealkv_launch_pdl(
                    nvfp4_paged_decode_gqa_splitkv_part_kernel<256, true>, grid_part, block_part, 0, (cudaStream_t)stream,
                    (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                    (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                    (const half*)sealkv_fp16, page_fp16_slot, *desc,
                    num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                    d_topk_indices, top_k, num_splits, rows, (const uint16_t*)nullptr);
            }
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;
        const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
        dim3 grid_comb((unsigned)rows, (unsigned)num_q_heads, 1u);
        dim3 block_comb(32u, 1u, 1u);
        err = sealkv_launch_pdl(
            nvfp4_paged_decode_splitkv_combine_kernel<true>, grid_comb, block_comb, 0, (cudaStream_t)stream,
            *desc, (half*)out, num_q_heads, head_dim, page_size, top_k_active, num_splits, rows,
            (const half*)nullptr, (const half*)nullptr, (half*)nullptr);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    if (g_ratio >= 1 && g_ratio <= 16 &&
        rows > 8 && rows <= WIDE_VERIFY_MAX_ROWS &&
        num_q_heads <= SPLITKV_MAX_QH &&
        head_dim <= SPLITKV_MAX_HD) {
        return launch_nvfp4_paged_wide_verify_impl(
            q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
            page_fp16_slot, desc, out, nullptr, nullptr, nullptr,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, 0, rows, stream);
    }
    return es_nvfp4_paged_attn_prefill(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3,
        sealkv_fp16, page_fp16_slot, desc, out, rows,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, stream);
}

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
    return launch_nvfp4_paged_wide_verify_impl(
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
    return launch_nvfp4_paged_wide_verify_impl(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
        page_fp16_slot, desc, out_had, gate_buf, o_suh, out_had,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
        d_topk_indices, top_k, local_tail_pages, rows, stream);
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
            d_topk_indices, top_k, num_splits, rows, d_tree_mask);
    } else {
        err = sealkv_launch_pdl(
            nvfp4_paged_decode_gqa_splitkv_part_kernel<256, false, true>, grid_part, block_part, 0,
            (cudaStream_t)stream,
            (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
            (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
            (const half*)sealkv_fp16, page_fp16_slot, *desc,
            num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
            d_topk_indices, top_k, num_splits, rows, d_tree_mask);
    }
    if (err != cudaSuccess) return ES_ERR_CUDA;
    const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
    dim3 grid_comb((unsigned)rows, (unsigned)num_q_heads, 1u);
    dim3 block_comb(32u, 1u, 1u);
    err = sealkv_launch_pdl(
        nvfp4_paged_decode_splitkv_combine_kernel<false, true>, grid_comb, block_comb, 0,
        (cudaStream_t)stream,
        *desc, (half*)out, num_q_heads, head_dim, page_size, top_k_active, num_splits, rows,
        (const half*)nullptr, (const half*)nullptr, (half*)nullptr);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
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
                d_topk_indices, top_k, num_splits, 1, (const uint16_t*)nullptr);
        } else {
            err = sealkv_launch_pdl(
                nvfp4_paged_decode_gqa_splitkv_part_kernel<256, false>, grid_part, block_part, 0, (cudaStream_t)stream,
                (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
                (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
                (const half*)sealkv_fp16, page_fp16_slot, *desc,
                num_q_heads, num_kv_heads, head_dim, page_size, sm_scale,
                d_topk_indices, top_k, num_splits, 1, (const uint16_t*)nullptr);
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;
        const int32_t top_k_active = (d_topk_indices != nullptr && top_k > 0) ? top_k : 0;
        dim3 grid_comb((unsigned)desc->bucket_rows, (unsigned)num_q_heads, 1u);
        dim3 block_comb(32u, 1u, 1u);
        err = sealkv_launch_pdl(
            nvfp4_paged_decode_splitkv_combine_kernel<false>, grid_comb, block_comb, 0, (cudaStream_t)stream,
            *desc, (half*)out_had, num_q_heads, head_dim, page_size, top_k_active, num_splits, 1,
            (const half*)gate_buf, (const half*)o_suh, (half*)out_had);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    es_status_t st = es_nvfp4_paged_attn_decode(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3, sealkv_fp16,
        page_fp16_slot, desc, out_had, num_q_heads, num_kv_heads, head_dim,
        page_size, sm_scale, d_topk_indices, top_k, stream);
    if (st != ES_OK) return st;
    return es_attn_sigmoid_gate_suh_had_f16(
        out_had, gate_buf, o_suh, out_had, desc->bucket_rows, num_q_heads * head_dim, (void*)stream);
}

// SealKV frontier mirror (Finding A fix). When a physical page first receives an FP16
// slot (decode step at/near the frontier), tokens already resident in that page —

}  // extern "C"
