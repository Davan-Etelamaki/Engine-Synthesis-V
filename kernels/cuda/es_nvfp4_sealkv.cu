#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ half2 decode_e2m1x2(uint8_t byte_val) {
#if __CUDA_ARCH__ >= 1200
    uint32_t out_pk = 0;
    uint32_t in_b = (uint32_t)byte_val;
    asm("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(out_pk) : "r"(in_b));
    return *reinterpret_cast<const half2*>(&out_pk);
#else
    const uint32_t aa = 0x3E3C3800u;
    const uint32_t bb = 0x46444240u;
    uint32_t c = (uint32_t)byte_val;
    uint32_t s0 = c & 7u;
    uint32_t s1 = (c >> 4) & 7u;
    uint32_t d0, d1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d0) : "r"(aa), "r"(bb), "r"(s0));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(aa), "r"(bb), "r"(s1));
    uint32_t v1 = (d0 << 8) ^ ((c & 8u) << 12);
    uint32_t v2 = (d1 << 8) ^ ((c & 0x80u) << 8);
    uint32_t pk = (v1 & 0xFFFFu) | ((v2 & 0xFFFFu) << 16);
    return *reinterpret_cast<const half2*>(&pk);
#endif
}

__device__ __forceinline__ uint8_t quant_e2m1x2(float x0, float x1) {
#if __CUDA_ARCH__ >= 1200
    uint16_t out_b = 0;
    asm("cvt.rn.satfinite.e2m1x2.f32 %0, %1, %2;" : "=h"(out_b) : "f"(x1), "f"(x0));
    return (uint8_t)(out_b & 0xFFu);
#else
    auto q1 = [](float v) -> uint8_t {
        float av = fabsf(v);
        uint8_t idx = (av > 0.25f) + (av > 0.75f) + (av > 1.25f) + (av > 1.75f) +
                      (av > 2.50f) + (av > 3.50f) + (av > 5.00f);
        return idx | (v < 0.0f ? 8u : 0u);
    };
    return q1(x0) | (uint8_t)(q1(x1) << 4);
#endif
}

__global__ void sealkv_seal_kernel(
    const half* __restrict__ k_fp16,
    const half* __restrict__ v_fp16,
    uint8_t* __restrict__ k_nvfp4,
    __nv_fp8_e4m3* __restrict__ k_scales,
    half* __restrict__ k_mean,
    uint8_t* __restrict__ v_nvfp4,
    __nv_fp8_e4m3* __restrict__ v_scales,
    const int32_t* __restrict__ page_ids,
    int32_t page_size,
    int32_t num_kv_heads,
    int32_t head_dim)
{
    int p_idx = blockIdx.x;
    int pid = page_ids ? page_ids[p_idx] : p_idx;
    int h = blockIdx.y;
    int d_blk = threadIdx.x;  // 16 elements per thread group
    if (d_blk * 16 >= head_dim) return;

    int stride_tok = num_kv_heads * head_dim;
    int64_t page_base = (int64_t)pid * page_size * stride_tok + (int64_t)h * head_dim + d_blk * 16;

    // 1. Per-page K channel mean across page_size tokens (BMS)
    float mean_acc[16] = {0};
    for (int t = 0; t < page_size; ++t) {
        for (int e = 0; e < 16; ++e) {
            mean_acc[e] += __half2float(k_fp16[page_base + (int64_t)t * stride_tok + e]);
        }
    }
    float inv_p = 1.0f / (float)page_size;
    int64_t mean_base = ((int64_t)pid * num_kv_heads + h) * head_dim + d_blk * 16;
    for (int e = 0; e < 16; ++e) {
        mean_acc[e] *= inv_p;
        k_mean[mean_base + e] = __float2half(mean_acc[e]);
    }

    // 2. Quantize (K - k_mean) and V per 16-elem block
    for (int t = 0; t < page_size; ++t) {
        float kv[16], vv[16];
        float kamax = 0.0f, vamax = 0.0f;
        for (int e = 0; e < 16; ++e) {
            kv[e] = __half2float(k_fp16[page_base + (int64_t)t * stride_tok + e]) - mean_acc[e];
            vv[e] = __half2float(v_fp16[page_base + (int64_t)t * stride_tok + e]);
            kamax = fmaxf(kamax, fabsf(kv[e]));
            vamax = fmaxf(vamax, fabsf(vv[e]));
        }
        __nv_fp8_e4m3 ks = __nv_fp8_e4m3(fminf(kamax / 6.0f, 448.0f));
        __nv_fp8_e4m3 vs = __nv_fp8_e4m3(fminf(vamax / 6.0f, 448.0f));
        float kden = (float)ks == 0.0f ? 1.0f : (float)ks;
        float vden = (float)vs == 0.0f ? 1.0f : (float)vs;

        int64_t sc_off = ((int64_t)pid * page_size + t) * (num_kv_heads * (head_dim / 16)) + h * (head_dim / 16) + d_blk;
        k_scales[sc_off] = ks;
        v_scales[sc_off] = vs;

        int64_t pk_off = ((int64_t)pid * page_size + t) * (num_kv_heads * (head_dim / 2)) + h * (head_dim / 2) + d_blk * 8;
        for (int b = 0; b < 8; ++b) {
            k_nvfp4[pk_off + b] = quant_e2m1x2(kv[2 * b] / kden, kv[2 * b + 1] / kden);
            v_nvfp4[pk_off + b] = quant_e2m1x2(vv[2 * b] / vden, vv[2 * b + 1] / vden);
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
    float sm_scale)
{
    int row = blockIdx.x;
    if (row >= desc.active_rows) return;  // MFlashKV bucket boundary clamp
    int qh = blockIdx.y;
    int kvh = qh / (num_q_heads / num_kv_heads);
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int seqlen = desc.d_cache_seqlens[row] + desc.extra_tokens;
    if (seqlen <= 0) {
        out[(int64_t)row * num_q_heads * head_dim + qh * head_dim + d] = __float2half(0.0f);
        return;
    }

    float qv = __half2float(q[(int64_t)row * num_q_heads * head_dim + qh * head_dim + d]);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;
    int n_pages = (seqlen + page_size - 1) / page_size;
    int blocks_per_head = head_dim / 16;

    for (int p = 0; p < n_pages; ++p) {
        int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p];
        int fp16_slot = page_fp16_slot ? page_fp16_slot[phys] : -1;
        int tok_end = min(page_size, seqlen - p * page_size);
        float km = k_mean ? __half2float(k_mean[((int64_t)phys * num_kv_heads + kvh) * head_dim + d]) : 0.0f;

        for (int t = 0; t < tok_end; ++t) {
            float kv, vv;
            if (fp16_slot >= 0 && sealkv_fp16) {
                int64_t off = ((int64_t)fp16_slot * page_size + t) * (num_kv_heads * head_dim) + kvh * head_dim + d;
                kv = __half2float(sealkv_fp16[off]);
                vv = __half2float(sealkv_fp16[off]);  // unified K/V staging slot layout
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
            // Warp-reduce dot product across head_dim
            float prod = qv * kv;
            for (int mask = 16; mask > 0; mask >>= 1) {
                prod += __shfl_xor_sync(0xFFFFFFFFu, prod, mask);
            }
            float score = prod * sm_scale;
            float m_new = fmaxf(m_max, score);
            float alpha = expf(m_max - m_new);
            float w = expf(score - m_new);
            l_sum = l_sum * alpha + w;
            o_acc = o_acc * alpha + w * vv;
            m_max = m_new;
        }
    }
    out[(int64_t)row * num_q_heads * head_dim + qh * head_dim + d] = __float2half(l_sum > 0.0f ? (o_acc / l_sum) : 0.0f);
}

}  // namespace

extern "C" {

es_status_t es_sealkv_seal_page(
    const void* k_fp16, const void* v_fp16,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream)
{
    if (!k_fp16 || !v_fp16 || !k_nvfp4 || !k_scales_e4m3 || !k_mean_fp16 || !v_nvfp4 || !v_scales_e4m3) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_pages <= 0) return ES_OK;
    dim3 grid((unsigned)num_pages, (unsigned)num_kv_heads, 1);
    dim3 block((unsigned)(head_dim / 16), 1, 1);
    sealkv_seal_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)k_fp16, (const half*)v_fp16,
        (uint8_t*)k_nvfp4, (__nv_fp8_e4m3*)k_scales_e4m3, (half*)k_mean_fp16,
        (uint8_t*)v_nvfp4, (__nv_fp8_e4m3*)v_scales_e4m3,
        d_page_ids, page_size, num_kv_heads, head_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nvfp4_paged_attn_decode(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc, void* out,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, float sm_scale, es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc || !out) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    dim3 grid((unsigned)desc->bucket_rows, (unsigned)num_q_heads, 1);
    dim3 block((unsigned)head_dim, 1, 1);
    nvfp4_paged_decode_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
        (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
        (const half*)sealkv_fp16, page_fp16_slot, *desc, (half*)out,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nvfp4_paged_attn_prefill(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, const EsGraphDesc* desc, void* out,
    int32_t total_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t page_size, float sm_scale, es_stream_t stream)
{
    (void)total_tokens;
    return es_nvfp4_paged_attn_decode(
        q, k_nvfp4, k_scales_e4m3, k_mean_fp16, v_nvfp4, v_scales_e4m3,
        nullptr, nullptr, desc, out, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale, stream);
}

}  // extern "C"
