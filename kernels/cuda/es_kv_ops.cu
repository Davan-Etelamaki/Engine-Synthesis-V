#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ uint8_t kv_quant_e2m1x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint16_t out_b = 0;
    asm("{ .reg .b8 __$t1; \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __$t1, %2, %1; \n"
        "  mov.b16 %0, {__$t1, 0}; }\n"
        : "=h"(out_b) : "f"(x0), "f"(x1));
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

__global__ void kv_append_fp16_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    EsGraphDesc desc,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size)
{
    int row = blockIdx.x;
    if (row >= desc.active_rows) return;
    int kvh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int extra = desc.extra_tokens > 0 ? desc.extra_tokens : 1;
    int base_pos = desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0;
    int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

    for (int t_off = 0; t_off < extra; ++t_off) {
        int pos = base_pos + t_off;
        int p_idx = pos / page_size;
        int t = pos % page_size;
        if (p_idx >= desc.max_seq_pages) continue;
        int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p_idx];
        if (phys < 0) continue;
        int slot = page_fp16_slot ? page_fp16_slot[phys] : phys;
        if (slot < 0) continue;

        int64_t src_off = (((int64_t)row * extra + t_off) * num_kv_heads + kvh) * head_dim + d;
        int64_t tok_off = ((int64_t)t * num_kv_heads + kvh) * head_dim + d;
        sealkv_fp16[((int64_t)slot * 2 + 0) * slot_plane_stride + tok_off] = k_new[src_off];
        sealkv_fp16[((int64_t)slot * 2 + 1) * slot_plane_stride + tok_off] = v_new[src_off];
    }
}

__global__ void kv_append_nvfp4_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    uint8_t* __restrict__ k_nvfp4,
    __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    uint8_t* __restrict__ v_nvfp4,
    __nv_fp8_e4m3* __restrict__ v_scales,
    EsGraphDesc desc,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size)
{
    int row = blockIdx.x;
    if (row >= desc.active_rows) return;
    int kvh = blockIdx.y;
    int d_blk = threadIdx.x;  // 16 elements per thread
    if (d_blk * 16 >= head_dim) return;

    int extra = desc.extra_tokens > 0 ? desc.extra_tokens : 1;
    int base_pos = desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0;
    int blocks_per_head = head_dim / 16;

    for (int t_off = 0; t_off < extra; ++t_off) {
        int pos = base_pos + t_off;
        int p_idx = pos / page_size;
        int t = pos % page_size;
        if (p_idx >= desc.max_seq_pages) continue;
        int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p_idx];
        if (phys < 0) continue;

        int64_t src_base = (((int64_t)row * extra + t_off) * num_kv_heads + kvh) * head_dim + d_blk * 16;
        int64_t mean_base = ((int64_t)phys * num_kv_heads + kvh) * head_dim + d_blk * 16;

        float kv[16], vv[16];
        float kamax = 0.0f, vamax = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            float km = k_mean ? __half2float(k_mean[mean_base + e]) : 0.0f;
            kv[e] = __half2float(k_new[src_base + e]) - km;
            vv[e] = __half2float(v_new[src_base + e]);
            kamax = fmaxf(kamax, fabsf(kv[e]));
            vamax = fmaxf(vamax, fabsf(vv[e]));
        }
        __nv_fp8_e4m3 ks = __nv_fp8_e4m3(fminf(kamax / 6.0f, 448.0f));
        __nv_fp8_e4m3 vs = __nv_fp8_e4m3(fminf(vamax / 6.0f, 448.0f));
        float kden = (float)ks == 0.0f ? 1.0f : (float)ks;
        float vden = (float)vs == 0.0f ? 1.0f : (float)vs;

        int64_t sc_off = ((int64_t)phys * page_size + t) * (num_kv_heads * blocks_per_head) + kvh * blocks_per_head + d_blk;
        k_scales[sc_off] = ks;
        v_scales[sc_off] = vs;

        int64_t pk_off = ((int64_t)phys * page_size + t) * (num_kv_heads * (head_dim / 2)) + kvh * (head_dim / 2) + d_blk * 8;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            k_nvfp4[pk_off + b] = kv_quant_e2m1x2(kv[2 * b] / kden, kv[2 * b + 1] / kden);
            v_nvfp4[pk_off + b] = kv_quant_e2m1x2(vv[2 * b] / vden, vv[2 * b + 1] / vden);
        }
    }
}

__global__ void qsa_stage_and_pool_kernel(
    const half* __restrict__ k_new,
    uint8_t* __restrict__ k_nvfp4,
    __nv_fp8_e4m3* __restrict__ k_scales,
    __nv_fp8_e4m3* __restrict__ k_pooled,
    const int32_t* __restrict__ d_seqlens,
    const int32_t* __restrict__ d_block_table,
    int32_t new_tokens,
    int32_t max_seq_pages,
    int32_t max_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t cr)
{
    int b = blockIdx.x;
    int kvh = blockIdx.y;
    int d_blk = threadIdx.x;  // 16 elements per thread
    if (d_blk * 16 >= head_dim) return;

    int prev_seqlen = d_seqlens ? d_seqlens[b] : 0;
    int total_seqlen = prev_seqlen + new_tokens;
    int total_blocks = (total_seqlen <= 0) ? 0 : (cr <= 1 ? total_seqlen : ((total_seqlen + cr - 2) / cr + 1));
    if (total_blocks > max_blocks) total_blocks = max_blocks;
    int blocks_per_head = head_dim / 16;

    for (int t_off = 0; t_off < new_tokens; ++t_off) {
        int pos = prev_seqlen + t_off;
        int p_idx = pos / page_size;
        int t = pos % page_size;
        int64_t src_base = (((int64_t)b * new_tokens + t_off) * num_kv_heads + kvh) * head_dim + d_blk * 16;

        float kv[16];
        float kamax = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            kv[e] = __half2float(k_new[src_base + e]);
            kamax = fmaxf(kamax, fabsf(kv[e]));
        }

        // 1. Store raw_k in NVFP4 paged pool. Nil planes = stage-only mode
        //    (indexer pooled band update, no raw staging) — see launcher.
        if (k_nvfp4 && k_scales && p_idx < max_seq_pages) {
            int phys = d_block_table[(int64_t)b * max_seq_pages + p_idx];
            if (phys >= 0) {
                __nv_fp8_e4m3 ks = __nv_fp8_e4m3(fminf(kamax / 6.0f, 448.0f));
                float kden = (float)ks == 0.0f ? 1.0f : (float)ks;
                int64_t sc_off = ((int64_t)phys * page_size + t) * (num_kv_heads * blocks_per_head) + kvh * blocks_per_head + d_blk;
                k_scales[sc_off] = ks;
                int64_t pk_off = ((int64_t)phys * page_size + t) * (num_kv_heads * (head_dim / 2)) + kvh * (head_dim / 2) + d_blk * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    k_nvfp4[pk_off + i] = kv_quant_e2m1x2(kv[2 * i] / kden, kv[2 * i + 1] / kden);
                }
            }
        }

        // 2. Update pooled FP8 E4M3 block covering (seqlen + cr - 2) // cr + 1 blocks cleanly
        int blk = (cr <= 1) ? pos : ((pos == 0) ? 0 : ((pos - 1) / cr + 1));
        if (blk < total_blocks) {
            int blk_start = (cr <= 1) ? blk : ((blk == 0) ? 0 : (1 + (blk - 1) * cr));
            int count_in_blk = pos - blk_start + 1;
            int64_t pool_base = (((int64_t)b * max_blocks + blk) * num_kv_heads + kvh) * head_dim + d_blk * 16;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                float updated;
                if (count_in_blk <= 1) {
                    updated = kv[e];
                } else {
                    float prev_p = (float)k_pooled[pool_base + e];
                    updated = prev_p + (kv[e] - prev_p) / (float)count_in_blk;
                }
                updated = fminf(fmaxf(updated, -448.0f), 448.0f);
                k_pooled[pool_base + e] = __nv_fp8_e4m3(updated);
            }
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_kv_append_fp16(
    const void* k_new, const void* v_new, void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream)
{
    if (!k_new || !v_new || !sealkv_fp16 || !desc || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    dim3 grid((unsigned)desc->bucket_rows, (unsigned)num_kv_heads, 1);
    dim3 block((unsigned)head_dim, 1, 1);
    kv_append_fp16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)k_new, (const half*)v_new, (half*)sealkv_fp16,
        page_fp16_slot, *desc, num_kv_heads, head_dim, page_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_append_nvfp4(
    const void* k_new, const void* v_new, void* k_nvfp4,
    void* k_scales_e4m3, const void* k_mean_fp16, void* v_nvfp4,
    void* v_scales_e4m3, const EsGraphDesc* desc,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream)
{
    if (!k_new || !v_new || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc ||
        num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 16) != 0 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    dim3 grid((unsigned)desc->bucket_rows, (unsigned)num_kv_heads, 1);
    dim3 block((unsigned)(head_dim / 16), 1, 1);
    kv_append_nvfp4_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)k_new, (const half*)v_new,
        (uint8_t*)k_nvfp4, (__nv_fp8_e4m3*)k_scales_e4m3, (const half*)k_mean_fp16,
        (uint8_t*)v_nvfp4, (__nv_fp8_e4m3*)v_scales_e4m3,
        *desc, num_kv_heads, head_dim, page_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_qsa_stage_and_pool(
    const void* k_new, void* k_nvfp4, void* k_scales_e4m3,
    void* k_pooled_e4m3, const int32_t* d_seqlens, const int32_t* d_block_table,
    int32_t bsz, int32_t new_tokens, int32_t max_seq_pages,
    int32_t max_blocks, int32_t num_kv_heads, int32_t head_dim,
    int32_t page_size, int32_t cr, es_stream_t stream)
{
    // Stage-only mode: k_nvfp4/k_scales_e4m3 may BOTH be nil (indexer pooled-band
    // update without raw NVFP4 staging). Either-but-not-both is still a bug.
    if (!k_new || !k_pooled_e4m3 || !d_block_table ||
        ((k_nvfp4 == nullptr) != (k_scales_e4m3 == nullptr)) ||
        num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 16) != 0 || page_size <= 0 || cr <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (bsz <= 0 || new_tokens <= 0) return ES_OK;
    dim3 grid((unsigned)bsz, (unsigned)num_kv_heads, 1);
    dim3 block((unsigned)(head_dim / 16), 1, 1);
    qsa_stage_and_pool_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)k_new, (uint8_t*)k_nvfp4, (__nv_fp8_e4m3*)k_scales_e4m3,
        (__nv_fp8_e4m3*)k_pooled_e4m3, d_seqlens, d_block_table,
        new_tokens, max_seq_pages, max_blocks, num_kv_heads, head_dim, page_size, cr);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
