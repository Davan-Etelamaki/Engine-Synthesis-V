#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ half2 decode_e2m1x2(uint8_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t out_pk = 0;
    uint16_t tmp = (uint16_t)byte_val;
    asm("{ .reg .b8 __$t1, __$tz; \n"
        "  mov.b16 {__$t1, __$tz}, %1; \n"
        "  cvt.rn.f16x2.e2m1x2 %0, __$t1; }\n"
        : "=r"(out_pk) : "h"(tmp));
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

__device__ __forceinline__ float block_reduce_sum_warps(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    if (lane == 0) {
        sh_warps[warp_id] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp_id == 0) {
        total = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int mask = 16; mask > 0; mask >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, mask);
        }
        if (lane == 0) {
            sh_warps[0] = total;
        }
    }
    __syncthreads();
    return sh_warps[0];
}

__global__ void sealkv_seal_kernel(
    const half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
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
    int pid = page_ids ? page_ids[p_idx] : p_idx;  // physical page id
    if (pid < 0) return;
    int slot = page_fp16_slot ? page_fp16_slot[pid] : -1;
    if (slot < 0) return;  // page has no FP16 open tail — nothing to seal from
    int h = blockIdx.y;
    int d_blk = threadIdx.x;  // 16 elements per thread
    if (d_blk * 16 >= head_dim) return;

    int stride_tok = num_kv_heads * head_dim;
    // Unified FP16 sink layout (matches kv_append_fp16 / attention kernels):
    // K plane at (slot*2+0), V plane at (slot*2+1), each plane
    // page_size*num_kv_heads*head_dim halves — per-layer base chosen by the caller.
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
    int64_t page_base = (int64_t)slot * 2 * slot_plane_stride + (int64_t)h * head_dim + d_blk * 16;

    // 1. Per-page K channel mean across page_size tokens (BMS)
    float mean_acc[16] = {0};
    for (int t = 0; t < page_size; ++t) {
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            mean_acc[e] += __half2float(sealkv_fp16[page_base + (int64_t)t * stride_tok + e]);
        }
    }
    float inv_p = 1.0f / (float)page_size;
    int64_t mean_base = ((int64_t)pid * num_kv_heads + h) * head_dim + d_blk * 16;
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        mean_acc[e] *= inv_p;
        k_mean[mean_base + e] = __float2half(mean_acc[e]);
    }

    // 2. Quantize (K - k_mean) and V per 16-elem block
    for (int t = 0; t < page_size; ++t) {
        float kv[16], vv[16];
        float kamax = 0.0f, vamax = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            kv[e] = __half2float(sealkv_fp16[page_base + (int64_t)t * stride_tok + e]) - mean_acc[e];
            vv[e] = __half2float(sealkv_fp16[page_base + slot_plane_stride + (int64_t)t * stride_tok + e]);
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
        #pragma unroll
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
    __shared__ float sh_warps[32];
    int row = blockIdx.x;
    if (row >= desc.active_rows) return;  // MFlashKV bucket boundary clamp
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
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;
    int n_pages = (seqlen + page_size - 1) / page_size;
    int blocks_per_head = head_dim / 16;
    int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

    for (int p = 0; p < n_pages; ++p) {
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
            float alpha = expf(m_max - m_new);
            float w = expf(score - m_new);
            l_sum = l_sum * alpha + w;
            o_acc = o_acc * alpha + w * vv;
            m_max = m_new;
        }
    }
    if (active_d) {
        out[(int64_t)row * num_q_heads * head_dim + qh * head_dim + d] = __float2half(l_sum > 0.0f ? (o_acc / l_sum) : 0.0f);
    }
}

__global__ void nvfp4_paged_prefill_kernel(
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
    int32_t total_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float sm_scale)
{
    __shared__ float sh_warps[32];
    int tok_global = blockIdx.x;
    if (tok_global >= total_tokens || desc.active_rows <= 0) return;

    int qh = blockIdx.y;
    int kvh = qh / (num_q_heads / num_kv_heads);
    int d = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    bool active_d = (d < head_dim);

    int chunk_toks = (desc.extra_tokens > 0) ? desc.extra_tokens : max(1, total_tokens / desc.active_rows);
    int row = tok_global / chunk_toks;
    if (row >= desc.active_rows) row = desc.active_rows - 1;
    int q_tok = tok_global - row * chunk_toks;

    int prefix_len = desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0;
    int kv_limit = prefix_len + q_tok + 1;  // Causal mask boundary
    if (kv_limit <= 0) {
        if (active_d) {
            out[(int64_t)tok_global * num_q_heads * head_dim + qh * head_dim + d] = __float2half(0.0f);
        }
        return;
    }

    float qv = active_d ? __half2float(q[(int64_t)tok_global * num_q_heads * head_dim + qh * head_dim + d]) : 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;
    int n_pages = (kv_limit + page_size - 1) / page_size;
    int blocks_per_head = head_dim / 16;
    // SealKV FP16 open tail: same layout and branch condition as the decode kernel —
    // K at (slot*2+0), V at (slot*2+1), each plane page_size*num_kv_heads*head_dim halves.
    const int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;

    for (int p = 0; p < n_pages; ++p) {
        int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p];
        if (phys < 0) continue;
        int fp16_slot = (page_fp16_slot && sealkv_fp16) ? page_fp16_slot[phys] : -1;
        int tok_end = min(page_size, kv_limit - p * page_size);
        float km = (active_d && k_mean) ? __half2float(k_mean[((int64_t)phys * num_kv_heads + kvh) * head_dim + d]) : 0.0f;

        for (int t = 0; t < tok_end; ++t) {
            float kv = 0.0f, vv = 0.0f;
            if (active_d) {
                if (fp16_slot >= 0) {
                    int64_t tok_off = ((int64_t)t * num_kv_heads + kvh) * head_dim + d;
                    kv = __half2float(sealkv_fp16[((int64_t)fp16_slot * 2 + 0) * slot_plane_stride + tok_off]);
                    vv = __half2float(sealkv_fp16[((int64_t)fp16_slot * 2 + 1) * slot_plane_stride + tok_off]);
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
            float alpha = expf(m_max - m_new);
            float w = expf(score - m_new);
            l_sum = l_sum * alpha + w;
            o_acc = o_acc * alpha + w * vv;
            m_max = m_new;
        }
    }
    if (active_d) {
        out[(int64_t)tok_global * num_q_heads * head_dim + qh * head_dim + d] = __float2half(l_sum > 0.0f ? (o_acc / l_sum) : 0.0f);
    }
}

}  // namespace

extern "C" {

es_status_t es_sealkv_seal_page(
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    void* k_nvfp4, void* k_scales_e4m3, void* k_mean_fp16,
    void* v_nvfp4, void* v_scales_e4m3,
    int32_t num_pages, int32_t page_size, int32_t num_kv_heads, int32_t head_dim,
    const int32_t* d_page_ids, es_stream_t stream)
{
    if (!sealkv_fp16 || !k_nvfp4 || !k_scales_e4m3 || !k_mean_fp16 || !v_nvfp4 || !v_scales_e4m3 ||
        page_size <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim % 16) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_pages <= 0) return ES_OK;
    dim3 grid((unsigned)num_pages, (unsigned)num_kv_heads, 1);
    dim3 block((unsigned)(head_dim / 16), 1, 1);
    sealkv_seal_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)sealkv_fp16, page_fp16_slot,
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
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc || !out ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    int threads = ((head_dim + 31) / 32) * 32;
    dim3 grid((unsigned)desc->bucket_rows, (unsigned)num_q_heads, 1);
    dim3 block((unsigned)threads, 1, 1);
    nvfp4_paged_decode_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
        (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
        (const half*)sealkv_fp16, page_fp16_slot, *desc, (half*)out,
        num_q_heads, num_kv_heads, head_dim, page_size, sm_scale);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

// SealKV frontier mirror (Finding A fix). When a physical page first receives an FP16
// slot (decode step at/near the frontier), tokens already resident in that page —
// prefill-era or boundary-crossing ones — never entered the FP16 plane, yet the decode
// reader switches to the whole plane the moment page_fp16_slot[phys] >= 0 and would read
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
    const int pairs_per_tok = num_kv_heads * pairs_per_head;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tok_end * pairs_per_tok) return;
    const int t = idx / pairs_per_tok;
    const int rem = idx - t * pairs_per_tok;
    const int kvh = rem / pairs_per_head;
    const int pr = rem - kvh * pairs_per_head;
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

es_status_t es_nvfp4_mirror_page(
    const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3, void* sealkv_fp16,
    const EsGraphDesc* desc, int32_t page_idx, int32_t phys, int32_t slot,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream)
{
    if (!k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !sealkv_fp16 || !desc ||
        page_idx < 0 || phys < 0 || slot < 0 || head_dim % 2 != 0 ||
        num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    // Launch upper bound for a full page; the kernel clamps to the live sequence length.
    const int total = page_size * num_kv_heads * (head_dim / 2);
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    nvfp4_mirror_page_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3, (const half*)k_mean_fp16,
        (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3, (half*)sealkv_fp16,
        *desc, page_idx, phys, slot, num_kv_heads, head_dim, page_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nvfp4_paged_attn_prefill(
    const void* q, const void* k_nvfp4, const void* k_scales_e4m3, const void* k_mean_fp16,
    const void* v_nvfp4, const void* v_scales_e4m3,
    const void* sealkv_fp16, const int32_t* page_fp16_slot,
    const EsGraphDesc* desc, void* out,
    int32_t total_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t page_size, float sm_scale, es_stream_t stream)
{
    if (!q || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc || !out ||
        num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    // The FP16 open-tail pair is optional as a unit: either both present or both null.
    if ((!sealkv_fp16) != (!page_fp16_slot)) return ES_ERR_INVALID_ARG;
    if (total_tokens <= 0 || desc->active_rows <= 0) return ES_OK;
    int threads = ((head_dim + 31) / 32) * 32;
    dim3 grid((unsigned)total_tokens, (unsigned)num_q_heads, 1);
    dim3 block((unsigned)threads, 1, 1);
    nvfp4_paged_prefill_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)q, (const uint8_t*)k_nvfp4, (const __nv_fp8_e4m3*)k_scales_e4m3,
        (const half*)k_mean_fp16, (const uint8_t*)v_nvfp4, (const __nv_fp8_e4m3*)v_scales_e4m3,
        (const half*)sealkv_fp16, page_fp16_slot,
        *desc, (half*)out, total_tokens, num_q_heads, num_kv_heads, head_dim, page_size, sm_scale);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
