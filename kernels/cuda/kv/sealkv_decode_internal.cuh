#pragma once

// Shared internal constants, inline helpers, and cross-TU launchers for SealKV decode.

#include "sealkv_common.cuh"
#include "es_kernels/ops.h"

namespace es_internal_sealkv {

constexpr int SPLITKV_MAX_ROW_SPLITS = 1024;
constexpr int SPLITKV_MAX_QH = 32;
constexpr int SPLITKV_MAX_SPLITS = 96;
constexpr int SPLITKV_MAX_HD = 256;
constexpr int WIDE_VERIFY_MAX_ROWS = 256;
constexpr int WIDE_VERIFY_ROW_TILE = 4;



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
int32_t get_sealkv_max_splits();
bool get_splitkv_buffers(cudaStream_t stream, float** out_m, float** out_l, float** out_o);

cudaError_t launch_gqa_splitkv_part_mr(
    const half* q, const uint8_t* k_nvfp4, const __nv_fp8_e4m3* k_scales_e4m3,
    const half* k_mean_fp16, const uint8_t* v_nvfp4, const __nv_fp8_e4m3* v_scales_e4m3,
    const half* sealkv_fp16, const int32_t* page_fp16_slot, const EsGraphDesc& desc,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t num_splits, int32_t rows, dim3 grid_part, dim3 block_part, cudaStream_t stream);

cudaError_t launch_splitkv_combine_mr(
    const EsGraphDesc& desc, half* out, int32_t num_q_heads, int32_t head_dim,
    int32_t page_size, int32_t top_k_active, int32_t num_splits, int32_t rows,
    const half* gate_buf, const half* o_suh, half* out_had, cudaStream_t stream);

cudaError_t launch_splitkv_combine_wide(
    const EsGraphDesc& desc, half* out, int32_t num_q_heads, int32_t head_dim,
    int32_t page_size, int32_t top_k_active, int32_t num_splits, int32_t rows,
    const half* gate_buf, const half* o_suh, half* out_had, cudaStream_t stream);

void launch_paged_decode_fallback(
    const half* q, const uint8_t* k_nvfp4, const __nv_fp8_e4m3* k_scales_e4m3,
    const half* k_mean_fp16, const uint8_t* v_nvfp4, const __nv_fp8_e4m3* v_scales_e4m3,
    const half* sealkv_fp16, const int32_t* page_fp16_slot, const EsGraphDesc& desc, half* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    cudaStream_t stream);

es_status_t launch_nvfp4_paged_wide_verify_impl(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    void* out, const void* gate_buf, const void* o_suh, void* out_had,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, const int32_t* d_topk_indices, int32_t top_k,
    int32_t local_tail_pages, int32_t rows, es_stream_t stream);

}  // namespace es_internal_sealkv
