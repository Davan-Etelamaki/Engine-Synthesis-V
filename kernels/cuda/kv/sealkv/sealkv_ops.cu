#include "sealkv_common.cuh"
#include "common/es_nvfp4_4over6.cuh"

extern "C" int es_get_nvfp4_4over6_enabled(void);

namespace {

__global__ __launch_bounds__(128) void sealkv_seal_kernel(
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    uint8_t* __restrict__ k_nvfp4,
    __nv_fp8_e4m3* __restrict__ k_scales,
    half* __restrict__ k_mean,
    uint8_t* __restrict__ v_nvfp4,
    __nv_fp8_e4m3* __restrict__ v_scales,
    const int32_t* __restrict__ page_ids,
    int32_t num_pages,
    int32_t page_size,
    int32_t num_kv_heads,
    int32_t head_dim,
    half* __restrict__ k_std = nullptr,
    int use_4over6 = 1)
{
    int blocks_per_head = head_dim >> 4;
    int pairs_per_cta = (blocks_per_head <= 128) ? (128 / blocks_per_head) : 1;
    int local_pair = (blocks_per_head <= 128) ? ((int)threadIdx.x / blocks_per_head) : 0;
    if (local_pair >= pairs_per_cta) return;
    int d_start = (blocks_per_head <= 128) ? ((int)threadIdx.x - local_pair * blocks_per_head) : (int)threadIdx.x;
    int d_step = (blocks_per_head <= 128) ? blocks_per_head : 128;

    int64_t pair_idx = (int64_t)blockIdx.x * pairs_per_cta + local_pair;
    int64_t p_idx_64 = pair_idx / num_kv_heads;
    int64_t h_64 = pair_idx - p_idx_64 * num_kv_heads;
    if (p_idx_64 < 0 || p_idx_64 >= num_pages) return;
    const int p_idx = (int)p_idx_64;
    const int h = (int)h_64;

    int pid = page_ids ? page_ids[p_idx] : p_idx;  // physical page id
    if (pid < 0) return;
    int slot = page_fp16_slot ? page_fp16_slot[pid] : -1;
    if (slot < 0) return;  // page has no FP16 open tail — nothing to seal from

    int64_t stride_tok = (int64_t)num_kv_heads * head_dim;
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
    float inv_p = 1.0f / (float)page_size;

    for (int d_blk = d_start; d_blk < blocks_per_head; d_blk += d_step) {
        int64_t page_base = (int64_t)slot * 2 * slot_plane_stride + (int64_t)h * head_dim + d_blk * 16;

        // 1. Per-page K channel mean (and optional two-pass RMS/std for KVarN / BitDecoding-FP4)
        float mean_acc[16] = {0};
        for (int t = 0; t < page_size; ++t) {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                mean_acc[e] += __half2float(sealkv_fp16[page_base + (int64_t)t * stride_tok + e]);
            }
        }
        int64_t mean_base = ((int64_t)pid * num_kv_heads + h) * head_dim + d_blk * 16;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            half mh = __float2half(mean_acc[e] * inv_p);
            k_mean[mean_base + e] = mh;
            mean_acc[e] = __half2float(mh);
        }

        float rms_ch[16];
        if (k_std) {
            float var_acc[16] = {0};
            for (int t = 0; t < page_size; ++t) {
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    float d = __half2float(sealkv_fp16[page_base + (int64_t)t * stride_tok + e]) - mean_acc[e];
                    var_acc[e] += d * d;
                }
            }
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                half sh = __float2half(fmaxf(sqrtf(var_acc[e] * inv_p), 1e-3f));
                k_std[mean_base + e] = sh;
                rms_ch[e] = fmaxf(__half2float(sh), 1e-3f);
            }
        }

        // 2. Quantize (K - k_mean) [/ k_std when KVarN std plane is active] and V per 16-elem block
        for (int t = 0; t < page_size; ++t) {
            float kv[16], vv[16];
            float kamax = 0.0f, vamax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                float centered = __half2float(sealkv_fp16[page_base + (int64_t)t * stride_tok + e]) - mean_acc[e];
                kv[e] = k_std ? (centered / rms_ch[e]) : centered;
                vv[e] = __half2float(sealkv_fp16[page_base + slot_plane_stride + (int64_t)t * stride_tok + e]);
                kamax = fmaxf(kamax, fabsf(kv[e]));
                vamax = fmaxf(vamax, fabsf(vv[e]));
            }
            __nv_fp8_e4m3 ks, vs;
            uint8_t kpk[8], vpk[8];
            es_internal::es_nvfp4_quant16_4over6(kv, kamax, use_4over6, ks, kpk);
            es_internal::es_nvfp4_quant16_4over6(vv, vamax, use_4over6, vs, vpk);

            int64_t sc_off = ((int64_t)pid * page_size + t) * ((int64_t)num_kv_heads * blocks_per_head) + (int64_t)h * blocks_per_head + d_blk;
            k_scales[sc_off] = ks;
            v_scales[sc_off] = vs;

            int64_t pk_off = ((int64_t)pid * page_size + t) * ((int64_t)num_kv_heads * (head_dim / 2)) + (int64_t)h * (head_dim / 2) + d_blk * 8;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                k_nvfp4[pk_off + b] = kpk[b];
                v_nvfp4[pk_off + b] = vpk[b];
            }
        }
    }
}

__global__ void retro_attn_revise_f16_kernel(
    half* __restrict__ attn_out,
    const half* __restrict__ delta_out,
    const float* __restrict__ alpha_weights,
    int32_t num_heads,
    int32_t head_dim)
{
    int row = blockIdx.x;
    int h = blockIdx.y;
    int64_t head_idx = (int64_t)row * num_heads + h;
    float alpha = alpha_weights[head_idx];
    float one_minus_alpha = 1.0f - alpha;
    int64_t base = head_idx * head_dim;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float cur = __half2float(attn_out[base + d]);
        float del = __half2float(delta_out[base + d]);
        attn_out[base + d] = __float2half(fmaf(one_minus_alpha, cur, alpha * del));
    }
}

__global__ void compute_srh_head_scores_f32_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_sink,
    float* __restrict__ head_scores,
    int32_t group_size,
    int32_t head_dim)
{
    __shared__ float sh_warps[32];
    int qh = blockIdx.x;
    int kvh = qh / group_size;
    int num_warps = (blockDim.x + 31) >> 5;

    const half* q_ptr = q + (int64_t)qh * head_dim;
    const half* k_ptr = k_sink + (int64_t)kvh * head_dim;

    float dot = 0.0f;
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float qv = __half2float(q_ptr[d]);
        float kv = __half2float(k_ptr[d]);
        dot = fmaf(qv, kv, dot);
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }

    float total_dot = block_reduce_sum_warps(dot, sh_warps, num_warps);
    float total_q_sq = block_reduce_sum_warps(q_sq, sh_warps, num_warps);
    float total_k_sq = block_reduce_sum_warps(k_sq, sh_warps, num_warps);

    if (threadIdx.x == 0) {
        float denom = sqrtf(total_q_sq) * sqrtf(total_k_sq);
        head_scores[qh] = (denom > 1e-6f) ? (total_dot / denom) : 0.0f;
    }
}

// zeros for them. Mirror the existing page content from the per-layer NVFP4 planes into
// the slot's K/V planes using the decode reader's exact fallback arithmetic
// (decode_e2m1x2 + e4m3 block scale + fp16 k_mean add for K only), so the plane
// bit-reproduces what the per-token fallback would have produced. Later appends polish
// the freshest token with exact FP16 (they run after this kernel on the same stream).
// Frontiers are a bsz==1 decode concept, hence row 0 for the sequence length.
__global__ void nvfp4_mirror_page_kernel(
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    half* __restrict__ sealkv_fp16,
    const EsGraphDesc desc,
    int32_t page_idx, int32_t phys, int32_t slot,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size)
{
    // Full-page sweep: page-local source/destination indexing is in-range by
    // construction, unused tail entries are overwritten by the same-stream
    // exact-FP16 appends, and readers only consume tokens < seqlen. Deliberately
    // no d_cache_seqlens/extra_tokens read: removes the dependency on a
    // host-carried device pointer being populated at pass-top on every path.
    (void)desc;
    const int tok_end = page_size;
    if (tok_end <= 0) return;
    const int pairs_per_head = head_dim / 2;
    const int64_t pairs_per_tok = (int64_t)num_kv_heads * pairs_per_head;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)tok_end * pairs_per_tok) return;
    const int t = (int)(idx / pairs_per_tok);
    const int64_t rem = idx - (int64_t)t * pairs_per_tok;
    const int kvh = (int)(rem / pairs_per_head);
    const int pr = (int)(rem - (int64_t)kvh * pairs_per_head);
    const int blocks_per_head = head_dim / 16;
    const int64_t pk_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * pairs_per_head)
                         + (int64_t)kvh * pairs_per_head + pr;
    const int64_t sc_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * blocks_per_head)
                         + (int64_t)kvh * blocks_per_head + (pr / 8);
    const float s_k = (float)k_scales[sc_off];
    const float s_v = (float)v_scales[sc_off];
    const half2 kd = decode_e2m1x2(k_nvfp4[pk_off]);
    const half2 vd = decode_e2m1x2(v_nvfp4[pk_off]);
    float km0 = 0.0f, km1 = 0.0f;
    if (k_mean) {
        const half* mp = k_mean + (((int64_t)phys * num_kv_heads + kvh) * head_dim) + (int64_t)pr * 2;
        km0 = __half2float(mp[0]);
        km1 = __half2float(mp[1]);
    }
    const half2 kh = __floats2half2_rn(__half2float(kd.x) * s_k + km0, __half2float(kd.y) * s_k + km1);
    const half2 vh = __floats2half2_rn(__half2float(vd.x) * s_v, __half2float(vd.y) * s_v);
    const int64_t stride = (int64_t)page_size * num_kv_heads * head_dim;
    const int64_t tok_off = ((int64_t)t * num_kv_heads + kvh) * head_dim + (int64_t)pr * 2;
    reinterpret_cast<half2*>(sealkv_fp16 + ((int64_t)slot * 2 + 0) * stride + tok_off)[0] = kh;
    reinterpret_cast<half2*>(sealkv_fp16 + ((int64_t)slot * 2 + 1) * stride + tok_off)[0] = vh;
}

// ---------------------------------------------------------------------------
// Fast NVFP4 (+ SealKV FP16 open-tail) -> flat FP16 [kv_len, num_kv_heads, head_dim]
// dequantization kernel for FlashAttention-2 flat prefill.
// 128 threads/CTA, coalesced 16B uint4 stores.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void nvfp4_dequant_kv_layer_f16_kernel(
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const half* __restrict__ k_std,
    const uint8_t* __restrict__ v_nvfp4,
    const __nv_fp8_e4m3* __restrict__ v_scales,
    const half* __restrict__ k_fp16_ring,
    const half* __restrict__ v_fp16_ring,
    const int32_t* __restrict__ d_block_table,
    const int32_t* __restrict__ d_page_fp16_slot,
    half* __restrict__ k_flat_f16,
    half* __restrict__ v_flat_f16,
    int32_t kv_len,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t tail_pages)
{
    int vecs_per_head = head_dim >> 3;
    int toks_per_cta = (vecs_per_head <= 128) ? (128 / vecs_per_head) : 1;
    int local_tok = (vecs_per_head <= 128) ? ((int)threadIdx.x / vecs_per_head) : 0;
    if (local_tok >= toks_per_cta) return;
    int v_start = (vecs_per_head <= 128) ? ((int)threadIdx.x - local_tok * vecs_per_head) : (int)threadIdx.x;
    int v_step  = (vecs_per_head <= 128) ? vecs_per_head : 128;

    int tok = (int)blockIdx.x * toks_per_cta + local_tok;
    int kvh = (int)blockIdx.y;
    if (tok >= kv_len || kvh >= num_kv_heads) return;

    int p_idx = tok / page_size;
    int t = tok - p_idx * page_size;
    int phys = d_block_table ? d_block_table[p_idx] : p_idx;
    if (phys < 0) return;

    int64_t flat_head_base = ((int64_t)tok * num_kv_heads + kvh) * head_dim;
    int blocks_per_head = head_dim >> 4;
    int total_pages = (kv_len + page_size - 1) / page_size;

    // Check SealKV / FP16 open-tail first.
    int fp16_slot = -1;
    bool interleaved_sealkv = false;
    if (d_page_fp16_slot && k_fp16_ring) {
        fp16_slot = d_page_fp16_slot[phys];
        interleaved_sealkv = (!v_fp16_ring || v_fp16_ring == k_fp16_ring);
    } else if (!d_page_fp16_slot && k_fp16_ring && v_fp16_ring && tail_pages > 0 &&
               p_idx >= total_pages - tail_pages) {
        fp16_slot = p_idx % tail_pages;
        interleaved_sealkv = false;
    }

    if (fp16_slot >= 0) {
        const int64_t plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
        const int64_t tok_off = ((int64_t)t * num_kv_heads + kvh) * head_dim;
        const half* ks_src = interleaved_sealkv
            ? (k_fp16_ring + ((int64_t)fp16_slot * 2 + 0) * plane_stride + tok_off)
            : (k_fp16_ring + (int64_t)fp16_slot * plane_stride + tok_off);
        const half* vs_src = interleaved_sealkv
            ? (k_fp16_ring + ((int64_t)fp16_slot * 2 + 1) * plane_stride + tok_off)
            : (v_fp16_ring + (int64_t)fp16_slot * plane_stride + tok_off);
        for (int v = v_start; v < vecs_per_head; v += v_step) {
            int d_base = v << 3;
            half* kd = k_flat_f16 + flat_head_base + d_base;
            half* vd = v_flat_f16 + flat_head_base + d_base;
            const half* ks = ks_src + d_base;
            const half* vs = vs_src + d_base;
            const uintptr_t align_mask = reinterpret_cast<uintptr_t>(kd) |
                                         reinterpret_cast<uintptr_t>(vd) |
                                         reinterpret_cast<uintptr_t>(ks) |
                                         reinterpret_cast<uintptr_t>(vs);
            if ((align_mask & 15u) == 0u) {
                *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<const uint4*>(ks);
                *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<const uint4*>(vs);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kd[i] = ks[i];
                    vd[i] = vs[i];
                }
            }
        }
        return;
    }

    int64_t sc_head_base = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * blocks_per_head)
                         + (int64_t)kvh * blocks_per_head;
    int64_t pk_head_base = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * (head_dim >> 1))
                         + (int64_t)kvh * (head_dim >> 1);
    int64_t mean_head_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim;

    for (int v = v_start; v < vecs_per_head; v += v_step) {
        int d_base = v << 3;
        int d_blk = v >> 1;
        float ks = (float)k_scales[sc_head_base + d_blk];
        float vs = (float)v_scales[sc_head_base + d_blk];
        half2 ks_h2 = __float2half2_rn(ks);
        half2 vs_h2 = __float2half2_rn(vs);
        uint32_t k_pk4 = *reinterpret_cast<const uint32_t*>(k_nvfp4 + pk_head_base + (v << 2));
        uint32_t v_pk4 = *reinterpret_cast<const uint32_t*>(v_nvfp4 + pk_head_base + (v << 2));
        uint4 k_out;
        if (k_std) {
            uint4 std_u4 = *reinterpret_cast<const uint4*>(k_std + mean_head_base + d_base);
            uint4 km_u4 = k_mean ? *reinterpret_cast<const uint4*>(k_mean + mean_head_base + d_base)
                                 : make_uint4(0u, 0u, 0u, 0u);
            const half2* std_h2 = reinterpret_cast<const half2*>(&std_u4);
            const half2* km_h2 = reinterpret_cast<const half2*>(&km_u4);
            half2 h0 = __hfma2(decode_e2m1x2((uint8_t)(k_pk4 & 0xFFu)), __hmul2(ks_h2, std_h2[0]), km_h2[0]);
            half2 h1 = __hfma2(decode_e2m1x2((uint8_t)((k_pk4 >> 8) & 0xFFu)), __hmul2(ks_h2, std_h2[1]), km_h2[1]);
            half2 h2 = __hfma2(decode_e2m1x2((uint8_t)((k_pk4 >> 16) & 0xFFu)), __hmul2(ks_h2, std_h2[2]), km_h2[2]);
            half2 h3 = __hfma2(decode_e2m1x2((uint8_t)((k_pk4 >> 24) & 0xFFu)), __hmul2(ks_h2, std_h2[3]), km_h2[3]);
            k_out.x = *reinterpret_cast<const uint32_t*>(&h0);
            k_out.y = *reinterpret_cast<const uint32_t*>(&h1);
            k_out.z = *reinterpret_cast<const uint32_t*>(&h2);
            k_out.w = *reinterpret_cast<const uint32_t*>(&h3);
        } else if (k_mean) {
            uint4 km_u4 = *reinterpret_cast<const uint4*>(k_mean + mean_head_base + d_base);
            k_out = decode_nvfp4_x8_k(k_pk4, ks_h2, km_u4);
        } else {
            k_out = decode_nvfp4_x8_v(k_pk4, ks_h2);
        }
        *reinterpret_cast<uint4*>(k_flat_f16 + flat_head_base + d_base) = k_out;
        *reinterpret_cast<uint4*>(v_flat_f16 + flat_head_base + d_base) = decode_nvfp4_x8_v(v_pk4, vs_h2);
    }
}

// ---------------------------------------------------------------------------
// FlashAttention-2 Flat FP16 Prefill Kernel (BQ = 64, BK = 64, cp.async, Q in SMEM).
// 8 warps (256 threads), 4x2 warp grid, __launch_bounds__(256, 2) => REG <= 128,
// 0 register spills, 2-3 CTAs/SM, causal, GQA-grouped.

}  // namespace

extern "C" {

es_status_t es_sealkv_seal_page_kvarn(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16, void* k_std_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream)
{
    if (!sealkv_fp16 || !k_nvfp4 || !k_scales_e4m3 || !k_mean_fp16 || !v_nvfp4 || !v_scales_e4m3 ||
        page_size <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 16) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_pages <= 0) return ES_OK;
    constexpr int64_t kMaxSlotPlaneStride = INT64_MAX / 2;
    if (page_size > kMaxSlotPlaneStride / head_dim ||
        num_kv_heads > (kMaxSlotPlaneStride / head_dim) / page_size) {
        return ES_ERR_INVALID_ARG;
    }
    int blocks_per_head = head_dim >> 4;
    int pairs_per_cta = (blocks_per_head <= 128) ? (128 / blocks_per_head) : 1;
    if (num_pages > INT64_MAX / num_kv_heads) {
        return ES_ERR_INVALID_ARG;
    }
    int64_t total_pairs = (int64_t)num_pages * num_kv_heads;
    if (total_pairs > INT64_MAX - (pairs_per_cta - 1)) {
        return ES_ERR_INVALID_ARG;
    }
    int64_t grid_x = (total_pairs + pairs_per_cta - 1) / pairs_per_cta;
    if (grid_x > 2147483647LL) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)grid_x, 1, 1);
    dim3 block(128, 1, 1);
    sealkv_seal_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)sealkv_fp16, page_fp16_slot,
        (uint8_t*)k_nvfp4, (__nv_fp8_e4m3*)k_scales_e4m3, (half*)k_mean_fp16,
        (uint8_t*)v_nvfp4, (__nv_fp8_e4m3*)v_scales_e4m3,
        d_page_ids, num_pages, page_size, num_kv_heads, head_dim, (half*)k_std_fp16,
        es_get_nvfp4_4over6_enabled());
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_sealkv_seal_page(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream)
{
    return es_sealkv_seal_page_kvarn(
        sealkv_fp16, page_fp16_slot,
        k_nvfp4, k_scales_e4m3, k_mean_fp16, nullptr,
        v_nvfp4, v_scales_e4m3,
        num_pages, page_size, num_kv_heads, head_dim, d_page_ids, stream);
}

es_status_t es_nvfp4_mirror_page(
    const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, void* sealkv_fp16,
    const EsGraphDesc* desc, int32_t page_idx, int32_t phys, int32_t slot,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream)
{
    if (!k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !sealkv_fp16 || !desc ||
        page_idx < 0 || phys < 0 || slot < 0 || (head_dim % 16) != 0 ||
        num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    // Launch upper bound for a full page; validate via division before multiplying.
    const int64_t pairs_per_head = head_dim / 2;
    constexpr int64_t kMaxTotal = 2147483647LL * 256LL;
    if (page_size > kMaxTotal / pairs_per_head ||
        num_kv_heads > (kMaxTotal / pairs_per_head) / page_size) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total = (int64_t)page_size * num_kv_heads * pairs_per_head;
    const int threads = 256;
    const int64_t blocks = (total + threads - 1) / threads;
    if (blocks > 2147483647LL) {
        return ES_ERR_INVALID_ARG;
    }
    nvfp4_mirror_page_kernel<<<(unsigned)blocks, threads, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3, (const half*)k_mean_fp16,
        (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3, (half*)sealkv_fp16,
        *desc, page_idx, phys, slot, num_kv_heads, head_dim, page_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_retro_attn_revise_f16(
    void* attn_out,
    const void* delta_out,
    const float* alpha_weights,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    es_stream_t stream)
{
    if (!attn_out || !delta_out || !alpha_weights || num_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int threads = ((head_dim + 31) / 32) * 32;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    dim3 grid((unsigned)rows, (unsigned)num_heads, 1);
    dim3 block((unsigned)threads, 1, 1);
    retro_attn_revise_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (half*)attn_out, (const half*)delta_out, alpha_weights, num_heads, head_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_compute_srh_head_scores_f32(
    const void* q,
    const void* k_sink,
    float* head_scores,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    es_stream_t stream)
{
    if (!q || !k_sink || !head_scores ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int threads = ((head_dim + 31) / 32) * 32;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    dim3 grid((unsigned)num_q_heads, 1, 1);
    dim3 block((unsigned)threads, 1, 1);
    compute_srh_head_scores_f32_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)q, (const half*)k_sink, head_scores, num_q_heads / num_kv_heads, head_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nvfp4_dequant_kv_layer_f16_kvarn(
    const void* k_nvfp4,
    const void* k_scales,
    const void* k_mean_fp16,
    const void* k_std_fp16,
    const void* v_nvfp4,
    const void* v_scales,
    const void* k_fp16_ring,
    const void* v_fp16_ring,
    const int32_t* d_block_table,
    const int32_t* d_page_fp16_slot,
    void* k_flat_f16,
    void* v_flat_f16,
    int32_t kv_len,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t tail_pages,
    es_stream_t stream)
{
    if (!k_nvfp4 || !k_scales || !v_nvfp4 || !v_scales || !k_flat_f16 || !v_flat_f16 ||
        num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 16) != 0 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (kv_len <= 0) return ES_OK;
    int vecs_per_head = head_dim >> 3;
    int toks_per_cta = (vecs_per_head <= 128) ? (128 / vecs_per_head) : 1;
    int grid_x = (kv_len + toks_per_cta - 1) / toks_per_cta;
    dim3 grid((unsigned)grid_x, (unsigned)num_kv_heads, 1u);
    dim3 block(128u, 1u, 1u);
    nvfp4_dequant_kv_layer_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales,
        (const half*)k_mean_fp16, (const half*)k_std_fp16,
        (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales,
        (const half*)k_fp16_ring, (const half*)v_fp16_ring,
        d_block_table, d_page_fp16_slot,
        (half*)k_flat_f16, (half*)v_flat_f16,
        kv_len, num_kv_heads, head_dim, page_size, tail_pages);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"

namespace {

__global__ void qsa_repool_nvfp4_f16_kernel(
    const uint8_t* __restrict__ k_nvfp4,
    const __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    const int32_t* __restrict__ d_block_table,
    half* __restrict__ k_pooled_minmax,
    int32_t slot,
    int32_t seq_len,
    int32_t max_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size)
{
    sealkv_pdl_wait();
    constexpr int QSA_POOL_DIM = 64;
    const int blk = (int)blockIdx.x;
    const int c = (int)threadIdx.x;
    if (c < QSA_POOL_DIM && slot >= 0 && blk < max_blocks) {
        const int64_t page_base = ((int64_t)slot * max_blocks + blk) * (2 * QSA_POOL_DIM);
        const int phys = d_block_table[blk];
        int tok_end = seq_len - blk * page_size;
        if (tok_end > page_size) tok_end = page_size;
        int per_h = QSA_POOL_DIM / num_kv_heads;
        if (per_h < 1) per_h = 1;
        int d_step = head_dim / per_h;
        if (d_step < 1) d_step = 1;
        const int h = c / per_h;
        const int j = c - h * per_h;
        const int dim_idx = j * d_step;
        const bool valid = (phys >= 0 && tok_end > 0 && h < num_kv_heads && dim_idx < head_dim);
        if (!valid) {
            const half z = __ushort_as_half(0);
            k_pooled_minmax[page_base + c] = z;
            k_pooled_minmax[page_base + QSA_POOL_DIM + c] = z;
        } else {
            const int fp16_slot = (sealkv_fp16 != nullptr && page_fp16_slot != nullptr)
                ? page_fp16_slot[phys] : -1;
            const int pairs_per_head = head_dim / 2;
            const int blocks_per_head = head_dim / 16;
            const int pr = dim_idx >> 1;
            const int is_hi = dim_idx & 1;
            const float km = (k_mean != nullptr)
                ? __half2float(k_mean[((int64_t)phys * num_kv_heads + h) * head_dim + dim_idx])
                : 0.0f;
            const int64_t fp16_stride = (int64_t)page_size * num_kv_heads * head_dim;
            float cur_min = 0.0f;
            float cur_max = 0.0f;
            for (int t = 0; t < tok_end; ++t) {
                float kv;
                if (fp16_slot >= 0) {
                    const int64_t tok_off = ((int64_t)t * num_kv_heads + h) * head_dim + dim_idx;
                    kv = __half2float(sealkv_fp16[((int64_t)fp16_slot * 2) * fp16_stride + tok_off]);
                } else {
                    const int64_t pk_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * pairs_per_head)
                                         + (int64_t)h * pairs_per_head + pr;
                    const int64_t sc_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * blocks_per_head)
                                         + (int64_t)h * blocks_per_head + (pr >> 3);
                    const half2 kd = decode_e2m1x2(k_nvfp4[pk_off]);
                    const float s_k = (float)k_scales[sc_off];
                    kv = __half2float(is_hi ? kd.y : kd.x) * s_k + km;
                }
                if (t == 0) {
                    cur_min = kv;
                    cur_max = kv;
                } else {
                    cur_min = fminf(cur_min, kv);
                    cur_max = fmaxf(cur_max, kv);
                }
            }
            k_pooled_minmax[page_base + c] = __float2half_rn(cur_min);
            k_pooled_minmax[page_base + QSA_POOL_DIM + c] = __float2half_rn(cur_max);
        }
    }
    sealkv_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_qsa_repool_nvfp4_f16(
    const void* k_nvfp4,
    const void* k_scales_e4m3,
    const void* k_mean_fp16,
    const void* sealkv_fp16,
    const int32_t* page_fp16_slot,
    const int32_t* d_block_table,
    void* k_pooled_minmax,
    int32_t slot,
    int32_t seq_len,
    int32_t max_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    es_stream_t stream)
{
    if (!k_nvfp4 || !k_scales_e4m3 || !d_block_table || !k_pooled_minmax ||
        slot < 0 || max_blocks <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        (head_dim % 16) != 0 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (seq_len <= 0) return ES_OK;
    int n_pages = (seq_len + page_size - 1) / page_size;
    if (n_pages > max_blocks) n_pages = max_blocks;
    if (n_pages <= 0) return ES_OK;
    dim3 grid((unsigned)n_pages, 1u, 1u);
    dim3 block(64u, 1u, 1u);
    cudaError_t err = sealkv_launch_pdl(
        qsa_repool_nvfp4_f16_kernel, grid, block, 0, (cudaStream_t)stream,
        (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
        (const half*)k_mean_fp16, (const half*)sealkv_fp16,
        page_fp16_slot, d_block_table, (half*)k_pooled_minmax,
        slot, seq_len, max_blocks, num_kv_heads, head_dim, page_size);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
