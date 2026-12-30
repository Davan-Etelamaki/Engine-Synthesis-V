#include "kv/sealkv/sealkv_common.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

namespace {

constexpr int HYDRAGEN_THREADS = 256;
constexpr int HYDRAGEN_WARPS = HYDRAGEN_THREADS / 32;  // 8 warps
constexpr int HYDRAGEN_TK = 16;                        // tokens staged per SMEM tile
constexpr int HYDRAGEN_MAX_HD = 256;
constexpr int HYDRAGEN_MAX_SPLITS = 32;
constexpr int HYDRAGEN_MAX_SLOTS = 8192;               // B * num_q_heads * num_splits <= 8192

struct HydragenScratch {
    float lse[HYDRAGEN_MAX_SLOTS];
    alignas(16) float o[HYDRAGEN_MAX_SLOTS * HYDRAGEN_MAX_HD];
};

static HydragenScratch* get_hydragen_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<HydragenScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, false, stream);
}

__device__ __forceinline__ float hydragen_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

// Hydragen / BatchLLM shared-prefix NVFP4 batched QSA kernel.
// Grid: (num_kv_heads, num_splits, num_q_tiles)
// Block: 256 threads (8 warps).
// Each CTA cooperatively loads & dequantizes each shared NVFP4 KV token tile (TK=16) ONCE into
// shared memory, then scores all Q_TILE = HYDRAGEN_WARPS * Q_PER_WARP queries against it
// simultaneously (online softmax per (b, qh)), eliminating B-1 redundant DRAM reads of the prefix.
template <int MAX_HD, int Q_PER_WARP>
__global__ __launch_bounds__(HYDRAGEN_THREADS, (MAX_HD == 128) ? 3 : 2) void hydragen_shared_prefix_nvfp4_kernel(
    const half* __restrict__ q_f16,
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const int32_t* __restrict__ shared_page_ids,
    int n_shared_pages,
    int shared_len,
    int B,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    float scale,
    int num_splits,
    half* __restrict__ o_out_f16,
    float* __restrict__ lse_out_f32,
    const half* __restrict__ sealkv_fp16 = nullptr,
    const int32_t* __restrict__ page_fp16_slot = nullptr,
    HydragenScratch* __restrict__ ws = nullptr)
{
    sealkv_pdl_wait();

    constexpr int ELEMS = MAX_HD / 32;  // 4 for hd<=128, 8 for hd<=256
    constexpr int Q_TILE = HYDRAGEN_WARPS * Q_PER_WARP;

    __shared__ alignas(16) float sh_k[HYDRAGEN_TK][MAX_HD];
    __shared__ alignas(16) float sh_v[HYDRAGEN_TK][MAX_HD];
    __shared__ float sh_kmean[MAX_HD];

    const int kvh = (int)blockIdx.x;
    const int split_id = (int)blockIdx.y;
    const int q_tile_id = (int)blockIdx.z;
    const int gqa_group = num_q_heads / num_kv_heads;
    const int total_q_for_kvh = B * gqa_group;
    const int q_tile_base = q_tile_id * Q_TILE;
    if (kvh >= num_kv_heads || split_id >= num_splits || q_tile_base >= total_q_for_kvh) {
        sealkv_pdl_trigger();
        return;
    }

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    // Token-level split range [tok_start, tok_end) within [0, shared_len)
    const int toks_per_split = (shared_len + num_splits - 1) / num_splits;
    const int tok_start = split_id * toks_per_split;
    int tok_end = tok_start + toks_per_split;
    if (tok_end > shared_len) tok_end = shared_len;

    const int d_base = lane * ELEMS;

    float q_reg[Q_PER_WARP][ELEMS];
    float o_acc[Q_PER_WARP][ELEMS];
    float m_max[Q_PER_WARP];
    float l_sum[Q_PER_WARP];
    int q_b[Q_PER_WARP];
    int q_h[Q_PER_WARP];
    bool q_valid[Q_PER_WARP];

    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
        int local_q = q_tile_base + warp_id * Q_PER_WARP + qi;
        q_valid[qi] = (local_q < total_q_for_kvh);
        m_max[qi] = -1e30f;
        l_sum[qi] = 0.0f;
        if (q_valid[qi]) {
            int b = local_q / gqa_group;
            int g = local_q - b * gqa_group;
            int qh = kvh * gqa_group + g;
            q_b[qi] = b;
            q_h[qi] = qh;
            const half* q_ptr = q_f16 + ((int64_t)b * num_q_heads + qh) * head_dim;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                int d = d_base + e;
                q_reg[qi][e] = (d < head_dim) ? __half2float(q_ptr[d]) : 0.0f;
                o_acc[qi][e] = 0.0f;
            }
        } else {
            q_b[qi] = 0;
            q_h[qi] = 0;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                q_reg[qi][e] = 0.0f;
                o_acc[qi][e] = 0.0f;
            }
        }
    }

    const int blocks_per_head = head_dim >> 4;
    const int64_t tok_pk_stride = (int64_t)num_kv_heads * (head_dim >> 1);
    const int64_t tok_sc_stride = (int64_t)num_kv_heads * blocks_per_head;
    const int64_t kvh_pk_off = (int64_t)kvh * (head_dim >> 1);
    const int64_t kvh_sc_off = (int64_t)kvh * blocks_per_head;
    const int pairs_per_tok = head_dim >> 1;
    const int u32_per_tok = pairs_per_tok >> 2;

    if (tok_start < tok_end) {
        const int pg_start = tok_start / page_size;
        int pg_end = (tok_end - 1) / page_size + 1;
        if (pg_end > n_shared_pages) pg_end = n_shared_pages;

        for (int pg = pg_start; pg < pg_end; ++pg) {
            const int phys = shared_page_ids[pg];
            if (phys < 0) continue;

            const int pg_tok_lo = pg * page_size;
            const int pg_tok_hi = pg_tok_lo + page_size;
            const int seg_lo = (tok_start > pg_tok_lo) ? (tok_start - pg_tok_lo) : 0;
            const int seg_hi = ((tok_end < pg_tok_hi) ? tok_end : pg_tok_hi) - pg_tok_lo;
            if (seg_lo >= seg_hi) continue;

            const int fp16_slot = (sealkv_fp16 && page_fp16_slot) ? page_fp16_slot[phys] : -1;

            // Load per-page k_mean ONCE into shared memory (only needed for NVFP4 sealed pages)
            if (fp16_slot < 0 && k_mean) {
                const half* km_ptr = k_mean + ((int64_t)phys * num_kv_heads + kvh) * head_dim;
                for (int d = tid; d < head_dim; d += HYDRAGEN_THREADS) {
                    sh_kmean[d] = __half2float(km_ptr[d]);
                }
            } else {
                for (int d = tid; d < head_dim; d += HYDRAGEN_THREADS) {
                    sh_kmean[d] = 0.0f;
                }
            }
            __syncthreads();

            float q_km_dot[Q_PER_WARP];
            #pragma unroll
            for (int qi = 0; qi < Q_PER_WARP; ++qi) {
                float dsum = 0.0f;
                if (fp16_slot < 0 && q_valid[qi] && k_mean) {
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        int d = d_base + e;
                        if (d < head_dim) {
                            dsum = fmaf(q_reg[qi][e], sh_kmean[d], dsum);
                        }
                    }
                    dsum = hydragen_warp_sum(dsum);
                }
                q_km_dot[qi] = dsum;
            }

            const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

            // Stream through [seg_lo, seg_hi) in tiles of HYDRAGEN_TK = 16
            for (int t0 = seg_lo; t0 < seg_hi; t0 += HYDRAGEN_TK) {
                int tile_toks = seg_hi - t0;
                if (tile_toks > HYDRAGEN_TK) tile_toks = HYDRAGEN_TK;

                if (fp16_slot >= 0) {
                    const int total_elems = tile_toks * head_dim;
                    for (int idx = tid; idx < total_elems; idx += HYDRAGEN_THREADS) {
                        int lt = idx / head_dim;
                        int d = idx - lt * head_dim;
                        int64_t tok_off = ((int64_t)(t0 + lt) * num_kv_heads + kvh) * head_dim + d;
                        sh_k[lt][d] = __half2float(sealkv_fp16[((int64_t)fp16_slot * 2 + 0) * slot_plane_stride + tok_off]);
                        sh_v[lt][d] = __half2float(sealkv_fp16[((int64_t)fp16_slot * 2 + 1) * slot_plane_stride + tok_off]);
                    }
                } else if ((pairs_per_tok & 3) == 0) {
                    const int total_u32 = tile_toks * u32_per_tok;
                    for (int idx = tid; idx < total_u32; idx += HYDRAGEN_THREADS) {
                        int lt = idx / u32_per_tok;
                        int c4 = idx - lt * u32_per_tok;
                        int d0 = c4 << 3;
                        int64_t tok_global = (int64_t)phys * page_size + (t0 + lt);
                        int64_t pk_off = tok_global * tok_pk_stride + kvh_pk_off + (c4 << 2);
                        int64_t sc_off = tok_global * tok_sc_stride + kvh_sc_off + (d0 >> 4);
                        float ks = (float)k_scales[sc_off];
                        uint32_t k_pk4 = *reinterpret_cast<const uint32_t*>(k_nvfp4 + pk_off);
                        float2 kf0 = __half22float2(decode_e2m1x2((uint8_t)(k_pk4 & 0xFFu)));
                        float2 kf1 = __half22float2(decode_e2m1x2((uint8_t)((k_pk4 >> 8) & 0xFFu)));
                        *reinterpret_cast<float4*>(&sh_k[lt][d0 + 0]) =
                            make_float4(kf0.x * ks, kf0.y * ks, kf1.x * ks, kf1.y * ks);
                        float2 kf2 = __half22float2(decode_e2m1x2((uint8_t)((k_pk4 >> 16) & 0xFFu)));
                        float2 kf3 = __half22float2(decode_e2m1x2((uint8_t)((k_pk4 >> 24) & 0xFFu)));
                        *reinterpret_cast<float4*>(&sh_k[lt][d0 + 4]) =
                            make_float4(kf2.x * ks, kf2.y * ks, kf3.x * ks, kf3.y * ks);
                    }
                    for (int idx = tid; idx < total_u32; idx += HYDRAGEN_THREADS) {
                        int lt = idx / u32_per_tok;
                        int c4 = idx - lt * u32_per_tok;
                        int d0 = c4 << 3;
                        int64_t tok_global = (int64_t)phys * page_size + (t0 + lt);
                        int64_t pk_off = tok_global * tok_pk_stride + kvh_pk_off + (c4 << 2);
                        int64_t sc_off = tok_global * tok_sc_stride + kvh_sc_off + (d0 >> 4);
                        float vs = (float)v_scales[sc_off];
                        uint32_t v_pk4 = *reinterpret_cast<const uint32_t*>(v_nvfp4 + pk_off);
                        float2 vf0 = __half22float2(decode_e2m1x2((uint8_t)(v_pk4 & 0xFFu)));
                        float2 vf1 = __half22float2(decode_e2m1x2((uint8_t)((v_pk4 >> 8) & 0xFFu)));
                        *reinterpret_cast<float4*>(&sh_v[lt][d0 + 0]) =
                            make_float4(vf0.x * vs, vf0.y * vs, vf1.x * vs, vf1.y * vs);
                        float2 vf2 = __half22float2(decode_e2m1x2((uint8_t)((v_pk4 >> 16) & 0xFFu)));
                        float2 vf3 = __half22float2(decode_e2m1x2((uint8_t)((v_pk4 >> 24) & 0xFFu)));
                        *reinterpret_cast<float4*>(&sh_v[lt][d0 + 4]) =
                            make_float4(vf2.x * vs, vf2.y * vs, vf3.x * vs, vf3.y * vs);
                    }
                } else {
                    const int total_bytes = tile_toks * pairs_per_tok;
                    for (int idx = tid; idx < total_bytes; idx += HYDRAGEN_THREADS) {
                        int lt = idx / pairs_per_tok;
                        int byte_i = idx - lt * pairs_per_tok;
                        int d0 = byte_i << 1;
                        int64_t tok_global = (int64_t)phys * page_size + (t0 + lt);
                        int64_t pk_off = tok_global * tok_pk_stride + kvh_pk_off + byte_i;
                        int64_t sc_off = tok_global * tok_sc_stride + kvh_sc_off + (d0 >> 4);
                        float ks = (float)k_scales[sc_off];
                        float vs = (float)v_scales[sc_off];
                        float2 kf = __half22float2(decode_e2m1x2(k_nvfp4[pk_off]));
                        float2 vf = __half22float2(decode_e2m1x2(v_nvfp4[pk_off]));
                        sh_k[lt][d0 + 0] = kf.x * ks;
                        sh_k[lt][d0 + 1] = kf.y * ks;
                        sh_v[lt][d0 + 0] = vf.x * vs;
                        sh_v[lt][d0 + 1] = vf.y * vs;
                    }
                }
                __syncthreads();

                // Each warp scores all Q_PER_WARP queries against the SMEM tile
                for (int lt = 0; lt < tile_toks; ++lt) {
                    float kv[ELEMS];
                    float vv[ELEMS];
                    if constexpr (ELEMS == 4) {
                        float4 k4 = (d_base < head_dim) ? *reinterpret_cast<const float4*>(&sh_k[lt][d_base]) : make_float4(0.f, 0.f, 0.f, 0.f);
                        float4 v4 = (d_base < head_dim) ? *reinterpret_cast<const float4*>(&sh_v[lt][d_base]) : make_float4(0.f, 0.f, 0.f, 0.f);
                        kv[0] = k4.x;
                        kv[1] = k4.y;
                        kv[2] = k4.z;
                        kv[3] = k4.w;
                        vv[0] = v4.x;
                        vv[1] = v4.y;
                        vv[2] = v4.z;
                        vv[3] = v4.w;
                    } else {
                        float4 k4a = (d_base < head_dim) ? *reinterpret_cast<const float4*>(&sh_k[lt][d_base]) : make_float4(0.f, 0.f, 0.f, 0.f);
                        float4 k4b = (d_base + 4 < head_dim) ? *reinterpret_cast<const float4*>(&sh_k[lt][d_base + 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
                        float4 v4a = (d_base < head_dim) ? *reinterpret_cast<const float4*>(&sh_v[lt][d_base]) : make_float4(0.f, 0.f, 0.f, 0.f);
                        float4 v4b = (d_base + 4 < head_dim) ? *reinterpret_cast<const float4*>(&sh_v[lt][d_base + 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
                        kv[0] = k4a.x;
                        kv[1] = k4a.y;
                        kv[2] = k4a.z;
                        kv[3] = k4a.w;
                        kv[4] = k4b.x;
                        kv[5] = k4b.y;
                        kv[6] = k4b.z;
                        kv[7] = k4b.w;
                        vv[0] = v4a.x;
                        vv[1] = v4a.y;
                        vv[2] = v4a.z;
                        vv[3] = v4a.w;
                        vv[4] = v4b.x;
                        vv[5] = v4b.y;
                        vv[6] = v4b.z;
                        vv[7] = v4b.w;
                    }

                    #pragma unroll
                    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
                        if (!q_valid[qi]) continue;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) {
                            dot = fmaf(q_reg[qi][e], kv[e], dot);
                        }
                        dot = hydragen_warp_sum(dot);
                        float score = (dot + q_km_dot[qi]) * scale;
                        float m_new = fmaxf(m_max[qi], score);
                        float alpha = __expf(m_max[qi] - m_new);
                        float w = __expf(score - m_new);
                        l_sum[qi] = fmaf(l_sum[qi], alpha, w);
                        m_max[qi] = m_new;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) {
                            o_acc[qi][e] = fmaf(w, vv[e], o_acc[qi][e] * alpha);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Write out results (directly if num_splits == 1, or into Split-KV workspace)
    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
        if (!q_valid[qi]) continue;
        int64_t bq = (int64_t)q_b[qi] * num_q_heads + q_h[qi];
        float lse = (l_sum[qi] > 0.0f) ? (m_max[qi] + logf(l_sum[qi])) : -1e30f;
        float inv_l = (l_sum[qi] > 0.0f) ? (1.0f / l_sum[qi]) : 0.0f;

        if (num_splits == 1) {
            half* o_dst = o_out_f16 + bq * head_dim;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                int d = d_base + e;
                if (d < head_dim) {
                    o_dst[d] = __float2half_rn(o_acc[qi][e] * inv_l);
                }
            }
            if (lane == 0 && lse_out_f32) {
                lse_out_f32[bq] = lse;
            }
        } else {
            int64_t slot = bq * num_splits + split_id;
            float* o_dst = ws->o + slot * HYDRAGEN_MAX_HD;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                int d = d_base + e;
                if (d < head_dim) {
                    o_dst[d] = o_acc[qi][e] * inv_l;
                }
            }
            if (lane == 0) {
                ws->lse[slot] = lse;
            }
        }
    }

    sealkv_pdl_trigger();
}

// Split-KV reduction kernel for Hydragen shared-prefix attention.
__global__ void hydragen_splitkv_reduce_kernel(
    half* __restrict__ o_out_f16,
    float* __restrict__ lse_out_f32,
    int total_bq,
    int num_splits,
    int head_dim,
    const HydragenScratch* __restrict__ ws)
{
    sealkv_pdl_wait();
    int bq = (int)blockIdx.x;
    if (bq >= total_bq) {
        sealkv_pdl_trigger();
        return;
    }
    int tid = (int)threadIdx.x;

    float m_global = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float lse_s = ws->lse[(int64_t)bq * num_splits + s];
        if (lse_s > m_global) m_global = lse_s;
    }

    float denom = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float lse_s = ws->lse[(int64_t)bq * num_splits + s];
        if (lse_s > -1e29f) {
            denom += __expf(lse_s - m_global);
        }
    }

    float lse_final = (denom > 0.0f) ? (m_global + logf(denom)) : -1e30f;
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    if (tid == 0 && lse_out_f32) {
        lse_out_f32[bq] = lse_final;
    }

    half* o_dst = o_out_f16 + (int64_t)bq * head_dim;
    for (int d = tid; d < head_dim; d += (int)blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float lse_s = ws->lse[(int64_t)bq * num_splits + s];
            if (lse_s > -1e29f) {
                float w = __expf(lse_s - m_global);
                acc = fmaf(w, ws->o[((int64_t)bq * num_splits + s) * HYDRAGEN_MAX_HD + d], acc);
            }
        }
        o_dst[d] = __float2half_rn(acc * inv_denom);
    }

    sealkv_pdl_trigger();
}

// Exact log-sum-exp merge of prefix and suffix attention outputs:
// m = max(lse_p, lse_s), wp = exp(lse_p - m), ws = exp(lse_s - m),
// O = (wp * O_p + ws * O_s) / (wp + ws).
__global__ void hydragen_merge_prefix_suffix_f16_kernel(
    const half* __restrict__ o_pfx,
    const float* __restrict__ lse_pfx,
    const half* __restrict__ o_sfx,
    const float* __restrict__ lse_sfx,
    half* __restrict__ o_out,
    int total_bq,
    int head_dim)
{
    sealkv_pdl_wait();
    int bq = (int)blockIdx.x;
    if (bq >= total_bq) {
        sealkv_pdl_trigger();
        return;
    }
    int tid = (int)threadIdx.x;

    float lp = lse_pfx[bq];
    float ls = lse_sfx[bq];
    float m = fmaxf(lp, ls);
    float wp = (lp > -1e29f) ? __expf(lp - m) : 0.0f;
    float ws = (ls > -1e29f) ? __expf(ls - m) : 0.0f;
    float denom = wp + ws;
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float fp = wp * inv_denom;
    float fs = ws * inv_denom;

    int64_t row_off = (int64_t)bq * head_dim;
    const half* op = o_pfx + row_off;
    const half* os = o_sfx + row_off;
    half* od = o_out + row_off;

    bool vec2_ok = ((head_dim & 1) == 0) &&
                   (((uintptr_t)op & 3u) == 0u) &&
                   (((uintptr_t)os & 3u) == 0u) &&
                   (((uintptr_t)od & 3u) == 0u);
    if (vec2_ok) {
        int hd2 = head_dim >> 1;
        const half2* op2 = reinterpret_cast<const half2*>(op);
        const half2* os2 = reinterpret_cast<const half2*>(os);
        half2* od2 = reinterpret_cast<half2*>(od);
        for (int d2 = tid; d2 < hd2; d2 += (int)blockDim.x) {
            float2 vp = __half22float2(op2[d2]);
            float2 vs = __half22float2(os2[d2]);
            od2[d2] = __floats2half2_rn(fp * vp.x + fs * vs.x, fp * vp.y + fs * vs.y);
        }
    } else {
        for (int d = tid; d < head_dim; d += (int)blockDim.x) {
            float vp = __half2float(op[d]);
            float vs = __half2float(os[d]);
            od[d] = __float2half_rn(fp * vp + fs * vs);
        }
    }
    sealkv_pdl_trigger();
}

}  // namespace

extern "C" {

int es_hydragen_shared_prefix_qsa_f16(
    const void* q_f16,
    const void* k_nvfp4,
    const void* k_scales,
    const void* k_mean,
    const void* v_nvfp4,
    const void* v_scales,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const int32_t* shared_page_ids,
    int n_shared_pages,
    int shared_len,
    int B,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    float scale,
    void* o_prefix_f16,
    float* lse_prefix_f32,
    es_stream_t stream)
{
    if (!q_f16 || !k_nvfp4 || !k_scales || !v_nvfp4 || !v_scales || !shared_page_ids ||
        !o_prefix_f16 || B <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim <= 0 || head_dim > HYDRAGEN_MAX_HD ||
        (head_dim % 16) != 0 || page_size <= 0 || n_shared_pages < 0 || shared_len < 0) {
        return ES_ERR_INVALID_ARG;
    }

    int64_t total_bq_64 = (int64_t)B * num_q_heads;
    int gqa_group = num_q_heads / num_kv_heads;
    int64_t total_q_for_kvh_64 = (int64_t)B * gqa_group;
    if (total_bq_64 > INT32_MAX || total_q_for_kvh_64 > INT32_MAX) {
        return ES_ERR_INVALID_ARG;
    }
    int total_bq = (int)total_bq_64;

    // Choose split count to saturate SMs (~64-128 tokens/split) while respecting workspace cap
    int num_splits = 1;
    if (shared_len >= 128 && total_bq <= HYDRAGEN_MAX_SLOTS) {
        int sm_cap = sealkv_device_sm_count();
        int max_fit = HYDRAGEN_MAX_SLOTS / total_bq;
        if (max_fit > HYDRAGEN_MAX_SPLITS) max_fit = HYDRAGEN_MAX_SPLITS;
        if (max_fit > sm_cap) max_fit = sm_cap;
        int64_t want = ((int64_t)shared_len + 127) / 128;
        if (want > max_fit) want = max_fit;
        if (want < 1) want = 1;
        num_splits = (int)want;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    HydragenScratch* ws = nullptr;
    if (num_splits > 1) {
        ws = get_hydragen_scratch(cu_stream);
        if (!ws) num_splits = 1;
    }
    cudaError_t err = cudaSuccess;

    if (head_dim <= 128) {
        constexpr int Q_PER_WARP = 2;
        constexpr int Q_TILE = HYDRAGEN_WARPS * Q_PER_WARP;  // 16 queries per CTA
        int64_t num_q_tiles = (total_q_for_kvh_64 + Q_TILE - 1) / Q_TILE;
        if (num_q_tiles > 65535) return ES_ERR_INVALID_ARG;
        dim3 grid((unsigned)num_kv_heads, (unsigned)num_splits, (unsigned)num_q_tiles);
        dim3 block(HYDRAGEN_THREADS, 1, 1);
        err = sealkv_launch_pdl(
            hydragen_shared_prefix_nvfp4_kernel<128, Q_PER_WARP>,
            grid, block, 0, cu_stream,
            (const half*)q_f16,
            (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales, (const half*)k_mean,
            (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
            shared_page_ids, n_shared_pages, shared_len,
            B, num_q_heads, num_kv_heads, head_dim, page_size, scale,
            num_splits, (half*)o_prefix_f16, lse_prefix_f32,
            (const half*)sealkv_fp16, page_fp16_slot, ws);
    } else {
        constexpr int Q_PER_WARP = 1;
        constexpr int Q_TILE = HYDRAGEN_WARPS * Q_PER_WARP;  // 8 queries per CTA
        int64_t num_q_tiles = (total_q_for_kvh_64 + Q_TILE - 1) / Q_TILE;
        if (num_q_tiles > 65535) return ES_ERR_INVALID_ARG;
        dim3 grid((unsigned)num_kv_heads, (unsigned)num_splits, (unsigned)num_q_tiles);
        dim3 block(HYDRAGEN_THREADS, 1, 1);
        err = sealkv_launch_pdl(
            hydragen_shared_prefix_nvfp4_kernel<256, Q_PER_WARP>,
            grid, block, 0, cu_stream,
            (const half*)q_f16,
            (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales, (const half*)k_mean,
            (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
            shared_page_ids, n_shared_pages, shared_len,
            B, num_q_heads, num_kv_heads, head_dim, page_size, scale,
            num_splits, (half*)o_prefix_f16, lse_prefix_f32,
            (const half*)sealkv_fp16, page_fp16_slot, ws);
    }
    if (err != cudaSuccess) return ES_ERR_CUDA;

    if (num_splits > 1) {
        int red_threads = (head_dim <= 128) ? 128 : 256;
        err = sealkv_launch_pdl(
            hydragen_splitkv_reduce_kernel,
            dim3((unsigned)total_bq, 1, 1), dim3((unsigned)red_threads, 1, 1),
            0, cu_stream,
            (half*)o_prefix_f16, lse_prefix_f32, total_bq, num_splits, head_dim, ws);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }

    return ES_OK;
}

int es_hydragen_merge_prefix_suffix_f16(
    const void* o_pfx_f16,
    const float* lse_pfx,
    const void* o_sfx_f16,
    const float* lse_sfx,
    void* o_out_f16,
    int B,
    int num_q_heads,
    int head_dim,
    es_stream_t stream)
{
    if (!o_pfx_f16 || !lse_pfx || !o_sfx_f16 || !lse_sfx || !o_out_f16 ||
        B <= 0 || num_q_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int64_t total_bq_64 = (int64_t)B * num_q_heads;
    if (total_bq_64 > INT32_MAX) {
        return ES_ERR_INVALID_ARG;
    }
    int total_bq = (int)total_bq_64;
    int threads = (head_dim <= 128) ? 64 : 128;
    cudaError_t err = sealkv_launch_pdl(
        hydragen_merge_prefix_suffix_f16_kernel,
        dim3((unsigned)total_bq, 1, 1), dim3((unsigned)threads, 1, 1),
        0, (cudaStream_t)stream,
        (const half*)o_pfx_f16, lse_pfx,
        (const half*)o_sfx_f16, lse_sfx,
        (half*)o_out_f16, total_bq, head_dim);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
