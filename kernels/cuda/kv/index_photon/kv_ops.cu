#include "es_kernels/kv_cache.h"
#include "common/es_pdl.cuh"
#include "common/es_nvfp4_4over6.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" int es_get_nvfp4_4over6_enabled(void);

namespace {

constexpr float ES_KV_PI = 3.14159265358979323846f;

__device__ __forceinline__ void kv_pdl_trigger() {
    es_internal::es_pdl_trigger_block();
}

__device__ __forceinline__ void kv_copy_head_fp16(
    half* __restrict__ dst,
    const half* __restrict__ src,
    int32_t head_dim,
    int tid)
{
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if (head_dim >= 8 && (align_mask & 15u) == 0u) {
        const int vecs = head_dim >> 3;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (int v = tid; v < vecs; v += (int)blockDim.x) {
            d4[v] = s4[v];
        }
        const int tail_start = vecs << 3;
        for (int t = tail_start + tid; t < head_dim; t += (int)blockDim.x) {
            dst[t] = src[t];
        }
    } else if (head_dim >= 2 && (align_mask & 3u) == 0u) {
        const int vecs = head_dim >> 1;
        half2* d2 = reinterpret_cast<half2*>(dst);
        const half2* s2 = reinterpret_cast<const half2*>(src);
        for (int v = tid; v < vecs; v += (int)blockDim.x) {
            d2[v] = s2[v];
        }
        const int tail_start = vecs << 1;
        for (int t = tail_start + tid; t < head_dim; t += (int)blockDim.x) {
            dst[t] = src[t];
        }
    } else {
        for (int t = tid; t < head_dim; t += (int)blockDim.x) {
            dst[t] = src[t];
        }
    }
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
    es_internal::es_pdl_wait();
    int row = blockIdx.x;
    int kvh = blockIdx.y;
    int d = threadIdx.x;
    if (row < desc.active_rows) {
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

            int64_t src_base = (((int64_t)row * extra + t_off) * num_kv_heads + kvh) * head_dim;
            int64_t tok_base = ((int64_t)t * num_kv_heads + kvh) * head_dim;
            kv_copy_head_fp16(
                sealkv_fp16 + ((int64_t)slot * 2 + 0) * slot_plane_stride + tok_base,
                k_new + src_base, head_dim, d);
            kv_copy_head_fp16(
                sealkv_fp16 + ((int64_t)slot * 2 + 1) * slot_plane_stride + tok_base,
                v_new + src_base, head_dim, d);
        }
    }
    kv_pdl_trigger();
}

__global__ void kv_append_fp16_prefill_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ sealkv_fp16,
    const int32_t* __restrict__ page_fp16_slot,
    EsGraphDesc desc,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size)
{
    es_internal::es_pdl_wait();
    int t_off = blockIdx.x;
    int kvh = blockIdx.y;
    int row = blockIdx.z;
    int d = threadIdx.x;
    if (row < desc.active_rows && t_off < desc.extra_tokens) {
        int extra = desc.extra_tokens;
        int base_pos = desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0;
        int pos = base_pos + t_off;
        int p_idx = pos / page_size;
        int t = pos % page_size;
        if (p_idx < desc.max_seq_pages) {
            int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p_idx];
            if (phys >= 0) {
                int slot = page_fp16_slot ? page_fp16_slot[phys] : phys;
                if (slot >= 0) {
                    int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
                    int64_t src_base = (((int64_t)row * extra + t_off) * num_kv_heads + kvh) * head_dim;
                    int64_t tok_base = ((int64_t)t * num_kv_heads + kvh) * head_dim;
                    kv_copy_head_fp16(
                        sealkv_fp16 + ((int64_t)slot * 2 + 0) * slot_plane_stride + tok_base,
                        k_new + src_base, head_dim, d);
                    kv_copy_head_fp16(
                        sealkv_fp16 + ((int64_t)slot * 2 + 1) * slot_plane_stride + tok_base,
                        v_new + src_base, head_dim, d);
                }
            }
        }
    }
    kv_pdl_trigger();
}

__global__ __launch_bounds__(128) void kv_append_nvfp4_kernel(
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
    int32_t page_size,
    int use_4over6 = 1)
{
    es_internal::es_pdl_wait();
    int blocks_per_head = head_dim >> 4;
    int pairs_per_cta = (blocks_per_head <= 128) ? (128 / blocks_per_head) : 1;
    int local_pair = (blocks_per_head <= 128) ? ((int)threadIdx.x / blocks_per_head) : 0;
    int d_start = (blocks_per_head <= 128) ? ((int)threadIdx.x - local_pair * blocks_per_head) : (int)threadIdx.x;
    int d_step = (blocks_per_head <= 128) ? blocks_per_head : 128;

    int64_t pair_idx = (int64_t)blockIdx.x * pairs_per_cta + local_pair;
    int64_t row = pair_idx / num_kv_heads;
    int64_t kvh = pair_idx - row * num_kv_heads;

    if (local_pair < pairs_per_cta && row >= 0 && row < desc.active_rows) {
        int extra = desc.extra_tokens > 0 ? desc.extra_tokens : 1;
        int base_pos = desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0;

        for (int t_off = 0; t_off < extra; ++t_off) {
            int pos = base_pos + t_off;
            int p_idx = pos / page_size;
            int t = pos % page_size;
            if (p_idx >= desc.max_seq_pages) continue;
            int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p_idx];
            if (phys < 0) continue;

            for (int d_blk = d_start; d_blk < blocks_per_head; d_blk += d_step) {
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
                __nv_fp8_e4m3 ks, vs;
                uint8_t kpk[8], vpk[8];
                es_internal::es_nvfp4_quant16_4over6(kv, kamax, use_4over6, ks, kpk);
                es_internal::es_nvfp4_quant16_4over6(vv, vamax, use_4over6, vs, vpk);

                int64_t sc_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * blocks_per_head) + (int64_t)kvh * blocks_per_head + d_blk;
                k_scales[sc_off] = ks;
                v_scales[sc_off] = vs;

                int64_t pk_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * (head_dim / 2)) + (int64_t)kvh * (head_dim / 2) + d_blk * 8;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    k_nvfp4[pk_off + b] = kpk[b];
                    v_nvfp4[pk_off + b] = vpk[b];
                }
            }
        }
    }
    kv_pdl_trigger();
}

__global__ __launch_bounds__(128) void kv_append_nvfp4_prefill_kernel(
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
    int32_t page_size,
    int use_4over6 = 1)
{
    es_internal::es_pdl_wait();
    int blocks_per_head = head_dim >> 4;
    int toks_per_cta = (blocks_per_head <= 128) ? (128 / blocks_per_head) : 1;
    int local_tok = (blocks_per_head <= 128) ? ((int)threadIdx.x / blocks_per_head) : 0;
    int d_start = (blocks_per_head <= 128) ? ((int)threadIdx.x - local_tok * blocks_per_head) : (int)threadIdx.x;
    int d_step = (blocks_per_head <= 128) ? blocks_per_head : 128;

    int64_t t_off = (int64_t)blockIdx.x * toks_per_cta + local_tok;
    int kvh = (int)blockIdx.y;
    int row = (int)blockIdx.z;

    if (local_tok < toks_per_cta && row < desc.active_rows && t_off >= 0 && t_off < desc.extra_tokens) {
        int extra = desc.extra_tokens;
        int base_pos = desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0;

        int pos = base_pos + (int)t_off;
        int p_idx = pos / page_size;
        int t = pos % page_size;
        if (p_idx < desc.max_seq_pages) {
            int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p_idx];
            if (phys >= 0) {
                for (int d_blk = d_start; d_blk < blocks_per_head; d_blk += d_step) {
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
                    __nv_fp8_e4m3 ks, vs;
                    uint8_t kpk[8], vpk[8];
                    es_internal::es_nvfp4_quant16_4over6(kv, kamax, use_4over6, ks, kpk);
                    es_internal::es_nvfp4_quant16_4over6(vv, vamax, use_4over6, vs, vpk);

                    int64_t sc_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * blocks_per_head) + (int64_t)kvh * blocks_per_head + d_blk;
                    k_scales[sc_off] = ks;
                    v_scales[sc_off] = vs;

                    int64_t pk_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * (head_dim / 2)) + (int64_t)kvh * (head_dim / 2) + d_blk * 8;
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        k_nvfp4[pk_off + b] = kpk[b];
                        v_nvfp4[pk_off + b] = vpk[b];
                    }
                }
            }
        }
    }
    kv_pdl_trigger();
}

__global__ __launch_bounds__(128) void kv_append_nvfp4_indexed_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    uint8_t* __restrict__ k_nvfp4,
    __nv_fp8_e4m3* __restrict__ k_scales,
    const half* __restrict__ k_mean,
    uint8_t* __restrict__ v_nvfp4,
    __nv_fp8_e4m3* __restrict__ v_scales,
    EsGraphDesc desc,
    const int32_t* __restrict__ d_positions,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int use_4over6 = 1)
{
    es_internal::es_pdl_wait();
    int blocks_per_head = head_dim >> 4;
    int toks_per_cta = (blocks_per_head <= 128) ? (128 / blocks_per_head) : 1;
    int local_tok = (blocks_per_head <= 128) ? ((int)threadIdx.x / blocks_per_head) : 0;
    int d_start = (blocks_per_head <= 128) ? ((int)threadIdx.x - local_tok * blocks_per_head) : (int)threadIdx.x;
    int d_step = (blocks_per_head <= 128) ? blocks_per_head : 128;

    int extra = desc.extra_tokens > 0 ? desc.extra_tokens : 1;
    int64_t t_off = (int64_t)blockIdx.x * toks_per_cta + local_tok;
    int kvh = (int)blockIdx.y;
    int row = (int)blockIdx.z;

    if (local_tok < toks_per_cta && row < desc.active_rows && t_off >= 0 && t_off < extra) {
        int pos = d_positions
            ? d_positions[(int64_t)row * extra + t_off]
            : ((desc.d_cache_seqlens ? desc.d_cache_seqlens[row] : 0) + (int)t_off);
        if (pos >= 0) {
            int p_idx = pos / page_size;
            int t = pos % page_size;
            if (p_idx < desc.max_seq_pages) {
                int phys = desc.d_block_table[(int64_t)row * desc.max_seq_pages + p_idx];
                if (phys >= 0) {
                    for (int d_blk = d_start; d_blk < blocks_per_head; d_blk += d_step) {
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
                        __nv_fp8_e4m3 ks, vs;
                        uint8_t kpk[8], vpk[8];
                        es_internal::es_nvfp4_quant16_4over6(kv, kamax, use_4over6, ks, kpk);
                        es_internal::es_nvfp4_quant16_4over6(vv, vamax, use_4over6, vs, vpk);

                        int64_t sc_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * blocks_per_head) + (int64_t)kvh * blocks_per_head + d_blk;
                        k_scales[sc_off] = ks;
                        v_scales[sc_off] = vs;

                        int64_t pk_off = ((int64_t)phys * page_size + t) * ((int64_t)num_kv_heads * (head_dim / 2)) + (int64_t)kvh * (head_dim / 2) + d_blk * 8;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            k_nvfp4[pk_off + b] = kpk[b];
                            v_nvfp4[pk_off + b] = vpk[b];
                        }
                    }
                }
            }
        }
    }
    kv_pdl_trigger();
}

constexpr int32_t QSA_POOL_DIM = 64;

__device__ __forceinline__ void store_f16_vec8_from_sh(
    half* __restrict__ dst,
    const float* __restrict__ sh_src,
    int32_t head_dim,
    int tid)
{
    if (((head_dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        int vecs = head_dim >> 3;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int v = tid; v < vecs; v += 128) {
            int base = v << 3;
            half2 h0 = __floats2half2_rn(sh_src[base + 0], sh_src[base + 1]);
            half2 h1 = __floats2half2_rn(sh_src[base + 2], sh_src[base + 3]);
            half2 h2 = __floats2half2_rn(sh_src[base + 4], sh_src[base + 5]);
            half2 h3 = __floats2half2_rn(sh_src[base + 6], sh_src[base + 7]);
            uint4 pkt;
            pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
            pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
            pkt.z = *reinterpret_cast<const uint32_t*>(&h2);
            pkt.w = *reinterpret_cast<const uint32_t*>(&h3);
            d4[v] = pkt;
        }
    } else {
        for (int d = tid; d < head_dim; d += 128) {
            dst[d] = __float2half_rn(sh_src[d]);
        }
    }
}

__device__ __forceinline__ void copy_f16_vec8(
    half* __restrict__ dst,
    const half* __restrict__ src,
    int32_t head_dim,
    int tid)
{
    if (((head_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
        int vecs = head_dim >> 3;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (int v = tid; v < vecs; v += 128) {
            d4[v] = s4[v];
        }
    } else {
        for (int d = tid; d < head_dim; d += 128) {
            dst[d] = src[d];
        }
    }
}

// Single-launch fused QK RMSNorm + YaRN RoPE + FP16 ring / SealKV slot & NVFP4 KV append.
// Grid: (rows, num_q_heads + num_kv_heads), Block: 128 (4 warps).
__global__ __launch_bounds__(128) void qk_norm_rope_kv_append_kernel(
    half* __restrict__ q_f16,
    half* __restrict__ k_f16,
    const half* __restrict__ v_f16,
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ d_block_table,
    const int32_t* __restrict__ d_page_fp16_slot,
    int32_t max_blocks,
    uint8_t* __restrict__ k_nvfp4,
    __nv_fp8_e4m3* __restrict__ k_scales,
    uint8_t* __restrict__ v_nvfp4,
    __nv_fp8_e4m3* __restrict__ v_scales,
    half* __restrict__ k_fp16_ring,
    half* __restrict__ v_fp16_ring,
    const half* __restrict__ k_mean_fp16,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t tail_pages,
    int32_t rotary_dim,
    float theta,
    float yarn_factor,
    float yarn_mscale,
    float low_freq_dim,
    float high_freq_dim,
    float eps,
    int32_t unit_offset,
    half* __restrict__ k_pooled_minmax,
    const int32_t* __restrict__ d_slots,
    int32_t qsa_max_blocks,
    int32_t rows,
    int use_4over6 = 1)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_buf[512];
    __shared__ float sh_warps[4];

    int row = (int)blockIdx.x;
    int bh = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    bool is_q = (bh < num_q_heads);
    int h = is_q ? bh : (bh - num_q_heads);

    half* x_ptr = is_q
        ? (q_f16 + ((int64_t)row * num_q_heads + h) * head_dim)
        : (k_f16 + ((int64_t)row * num_kv_heads + h) * head_dim);
    const half* w_ptr = is_q ? q_norm_w : k_norm_w;

    float sq_sum = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
        float v = __half2float(x_ptr[d]);
        sh_buf[d] = v;
        sq_sum = fmaf(v, v, sq_sum);
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        sq_sum += __shfl_xor_sync(0xFFFFFFFFu, sq_sum, m);
    }
    if (lane == 0) sh_warps[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 4) ? sh_warps[lane] : 0.0f;
        #pragma unroll
        for (int m = 2; m > 0; m >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, m);
        }
        if (lane == 0) sh_warps[0] = rsqrtf(t / (float)head_dim + eps);
    }
    __syncthreads();
    float inv_rms = sh_warps[0];
    float w_bias = (unit_offset != 0) ? 1.0f : 0.0f;

    for (int d = tid; d < head_dim; d += 128) {
        float w = w_ptr ? (__half2float(w_ptr[d]) + w_bias) : 1.0f;
        sh_buf[d] = sh_buf[d] * inv_rms * w;
    }
    __syncthreads();

    // YaRN RoPE
    int half_rot = rotary_dim >> 1;
    int32_t pos = d_positions ? d_positions[row] : row;
    float mscale = (yarn_mscale > 0.0f) ? yarn_mscale : 1.0f;
    // Cody-Waite double-precision range reduction + pure-ALU FP64 Taylor sincos (STACK:0).
    auto cw_sincos_f32 = [](double angle, float& out_s, float& out_c) {
        constexpr double INV_HALF_PI = 0.63661977236758134308;
        constexpr double HALF_PI_HI  = 1.57079632673412561417;
        constexpr double HALF_PI_MID = 6.07710050630396597660e-11;
        constexpr double HALF_PI_LO  = 2.02226624879595063155e-21;
        double qd = rint(angle * INV_HALF_PI);
        double r = ((angle - qd * HALF_PI_HI) - qd * HALF_PI_MID) - qd * HALF_PI_LO;
        double r2 = r * r;
        double sr = r * (1.0 + r2 * (-1.0/6.0 + r2 * (1.0/120.0 + r2 * (-1.0/5040.0 + r2 * (1.0/362880.0 + r2 * (-1.0/39916800.0 + r2 * (1.0/6227020800.0)))))));
        double cr = 1.0 + r2 * (-0.5 + r2 * (1.0/24.0 + r2 * (-1.0/720.0 + r2 * (1.0/40320.0 + r2 * (-1.0/3628800.0 + r2 * (1.0/479001600.0 + r2 * (-1.0/87178291200.0)))))));
        int quad = static_cast<int>(static_cast<int64_t>(qd)) & 3;
        double ds = (quad & 1) ? cr : sr;
        double dc = (quad & 1) ? -sr : cr;
        if (quad & 2) { ds = -ds; dc = -dc; }
        out_s = static_cast<float>(ds);
        out_c = static_cast<float>(dc);
    };
    for (int pair = tid; pair < half_rot; pair += 128) {
        float freq = 1.0f / powf(theta, (2.0f * (float)pair) / (float)rotary_dim);
        float inv_freq = freq;
        if (yarn_factor > 1.0f) {
            float denom = fmaxf(high_freq_dim - low_freq_dim, 1e-5f);
            float gamma = fminf(fmaxf(((float)pair - low_freq_dim) / denom, 0.0f), 1.0f);
            inv_freq = gamma * (freq / yarn_factor) + (1.0f - gamma) * freq;
        }
        float c, s;
        cw_sincos_f32((double)pos * (double)inv_freq, s, c);
        c *= mscale;
        s *= mscale;
        float x0 = sh_buf[pair];
        float x1 = sh_buf[pair + half_rot];
        sh_buf[pair] = x0 * c - x1 * s;
        sh_buf[pair + half_rot] = x1 * c + x0 * s;
    }
    __syncthreads();

    // Write normalized+rotated Q or K back to global memory with STG.128
    store_f16_vec8_from_sh(x_ptr, sh_buf, head_dim, tid);

    if (!is_q && page_size > 0 && pos >= 0) {
        int p_idx = pos / page_size;
        int t = pos % page_size;
        const half* v_ptr = v_f16 ? (v_f16 + ((int64_t)row * num_kv_heads + h) * head_dim) : nullptr;

        const bool single_seq_bt = (max_blocks < 0);
        const int eff_max_blocks = single_seq_bt ? -max_blocks : max_blocks;
        const int bt_row = single_seq_bt ? 0 : row;
        int phys = -1;
        if (d_block_table && eff_max_blocks > 0 && p_idx < eff_max_blocks) {
            phys = d_block_table[(int64_t)bt_row * eff_max_blocks + p_idx];
        }

        if (d_page_fp16_slot && phys >= 0 && k_fp16_ring) {
            int slot = d_page_fp16_slot[phys];
            if (slot >= 0) {
                int64_t tok_off = ((int64_t)t * num_kv_heads + h) * head_dim;
                if (!v_fp16_ring || v_fp16_ring == k_fp16_ring) {
                    int64_t slot_plane_stride = (int64_t)page_size * num_kv_heads * head_dim;
                    store_f16_vec8_from_sh(
                        k_fp16_ring + ((int64_t)slot * 2 + 0) * slot_plane_stride + tok_off,
                        sh_buf, head_dim, tid);
                    if (v_ptr) {
                        copy_f16_vec8(
                            k_fp16_ring + ((int64_t)slot * 2 + 1) * slot_plane_stride + tok_off,
                            v_ptr, head_dim, tid);
                    }
                } else {
                    int64_t ring_off = (((int64_t)slot * page_size + t) * num_kv_heads + h) * head_dim;
                    store_f16_vec8_from_sh(k_fp16_ring + ring_off, sh_buf, head_dim, tid);
                    if (v_ptr) {
                        copy_f16_vec8(v_fp16_ring + ring_off, v_ptr, head_dim, tid);
                    }
                }
            }
        } else if (k_fp16_ring && tail_pages > 0) {
            int ring_slot = p_idx % tail_pages;
            int64_t ring_off = (((int64_t)ring_slot * page_size + t) * num_kv_heads + h) * head_dim;
            store_f16_vec8_from_sh(k_fp16_ring + ring_off, sh_buf, head_dim, tid);
            if (v_fp16_ring && v_ptr) {
                copy_f16_vec8(v_fp16_ring + ring_off, v_ptr, head_dim, tid);
            }
        }

        if (phys >= 0 && k_nvfp4 && k_scales && v_nvfp4 && v_scales && v_ptr &&
            (head_dim % 16) == 0) {
            int blocks_per_head = head_dim / 16;
            if (tid < blocks_per_head) {
                int d_blk = tid;
                int64_t mean_base = ((int64_t)phys * num_kv_heads + h) * head_dim + d_blk * 16;
                float kv[16], vv[16];
                float kamax = 0.0f, vamax = 0.0f;
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    float km = k_mean_fp16 ? __half2float(k_mean_fp16[mean_base + e]) : 0.0f;
                    float k_rounded = __half2float(__float2half_rn(sh_buf[d_blk * 16 + e]));
                    kv[e] = k_rounded - km;
                    vv[e] = __half2float(v_ptr[d_blk * 16 + e]);
                    kamax = fmaxf(kamax, fabsf(kv[e]));
                    vamax = fmaxf(vamax, fabsf(vv[e]));
                }
                __nv_fp8_e4m3 ks, vs;
                uint8_t kpk[8], vpk[8];
                es_internal::es_nvfp4_quant16_4over6(kv, kamax, use_4over6, ks, kpk);
                es_internal::es_nvfp4_quant16_4over6(vv, vamax, use_4over6, vs, vpk);

                // Host bounds num_q_heads + num_kv_heads <= 65535 and head_dim <= 512,
                // so per-token strides fit in int32 (<= 16.8M) without extra registers.
                int64_t sc_off = ((int64_t)phys * page_size + t) * (num_kv_heads * blocks_per_head) + h * blocks_per_head + d_blk;
                k_scales[sc_off] = ks;
                v_scales[sc_off] = vs;

                int64_t pk_off = ((int64_t)phys * page_size + t) * (num_kv_heads * (head_dim / 2)) + h * (head_dim / 2) + d_blk * 8;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    k_nvfp4[pk_off + b] = kpk[b];
                    v_nvfp4[pk_off + b] = vpk[b];
                }
            }
        }
        // Guard fused k_pooled_minmax update to rows == 1 or multi-slot (!single_seq_bt)
        // so multiple CTAs for the same sequence never race on k_pooled_minmax.
        if ((rows == 1 || !single_seq_bt) && k_pooled_minmax && qsa_max_blocks > 0 && p_idx >= 0 && p_idx < qsa_max_blocks) {
            int slot = d_slots ? d_slots[bt_row] : bt_row;
            if (slot >= 0) {
                int per_h = QSA_POOL_DIM / num_kv_heads;
                if (per_h < 1) per_h = 1;
                int d_step = head_dim / per_h;
                if (d_step < 1) d_step = 1;
                int64_t page_base = ((int64_t)slot * qsa_max_blocks + p_idx) * (2 * QSA_POOL_DIM);
                if (tid < per_h) {
                    int c = h * per_h + tid;
                    int dim_idx = tid * d_step;
                    if (c < QSA_POOL_DIM) {
                        if (dim_idx < head_dim) {
                            half hv = __float2half_rn(sh_buf[dim_idx]);
                            if (t == 0) {
                                k_pooled_minmax[page_base + c] = hv;
                                k_pooled_minmax[page_base + QSA_POOL_DIM + c] = hv;
                            } else {
                                float kv = __half2float(hv);
                                float cur_min = __half2float(k_pooled_minmax[page_base + c]);
                                float cur_max = __half2float(k_pooled_minmax[page_base + QSA_POOL_DIM + c]);
                                k_pooled_minmax[page_base + c] = __float2half_rn(fminf(cur_min, kv));
                                k_pooled_minmax[page_base + QSA_POOL_DIM + c] = __float2half_rn(fmaxf(cur_max, kv));
                            }
                        } else {
                            half z = __ushort_as_half(0);
                            k_pooled_minmax[page_base + c] = z;
                            k_pooled_minmax[page_base + QSA_POOL_DIM + c] = z;
                        }
                    }
                }
                int covered = num_kv_heads * per_h;
                if (h == 0 && covered < QSA_POOL_DIM && tid >= covered && tid < QSA_POOL_DIM) {
                    half z = __ushort_as_half(0);
                    k_pooled_minmax[page_base + tid] = z;
                    k_pooled_minmax[page_base + QSA_POOL_DIM + tid] = z;
                }
            }
        }
    }
    kv_pdl_trigger();
}

// Quest per-page min/max key envelopes in [bsz, max_blocks, 2, 64] FP16:
// first 64 halves = elementwise min across page tokens for dims 0..63,
// next 64 halves = elementwise max across page tokens for dims 0..63.


// Slot-indexed multi-head QSA per-page min/max key envelopes in [slots, max_blocks, 2, 64] FP16.
// Distributes the 64 pooled channels evenly across all num_kv_heads with strided head_dim sampling.
__global__ void qsa_stage_and_pool_v2_kernel(
    const half* __restrict__ k_new,
    half* __restrict__ k_pooled_minmax,
    const int32_t* __restrict__ d_seqlens,
    const int32_t* __restrict__ d_slots,
    int32_t new_tokens,
    int32_t max_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size)
{
    es_internal::es_pdl_wait();
    int b = (int)blockIdx.x;
    int c = (int)threadIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    if (c < QSA_POOL_DIM && slot >= 0) {
        int prev_seqlen = d_seqlens ? d_seqlens[b] : 0;
        if (prev_seqlen < 0) prev_seqlen = 0;

        int per_h = QSA_POOL_DIM / num_kv_heads;
        if (per_h < 1) per_h = 1;
        int d_step = head_dim / per_h;
        if (d_step < 1) d_step = 1;
        int h = c / per_h;
        int j = c - h * per_h;
        int dim_idx = j * d_step;
        bool valid = (h < num_kv_heads && dim_idx < head_dim);

        int64_t tok_stride = (int64_t)num_kv_heads * head_dim;
        int64_t ch_off = (int64_t)h * head_dim + dim_idx;

        for (int t_off = 0; t_off < new_tokens; ++t_off) {
            int pos = prev_seqlen + t_off;
            int blk = pos / page_size;
            if (blk >= max_blocks) break;

            int page_tok = pos - blk * page_size;
            int64_t page_base = ((int64_t)slot * max_blocks + blk) * (2 * QSA_POOL_DIM);
            if (valid) {
                int64_t src_idx = ((int64_t)b * new_tokens + t_off) * tok_stride + ch_off;
                float kv = __half2float(k_new[src_idx]);
                if (page_tok == 0) {
                    half hv = __float2half_rn(kv);
                    k_pooled_minmax[page_base + c] = hv;
                    k_pooled_minmax[page_base + QSA_POOL_DIM + c] = hv;
                } else {
                    float cur_min = __half2float(k_pooled_minmax[page_base + c]);
                    float cur_max = __half2float(k_pooled_minmax[page_base + QSA_POOL_DIM + c]);
                    k_pooled_minmax[page_base + c] = __float2half_rn(fminf(cur_min, kv));
                    k_pooled_minmax[page_base + QSA_POOL_DIM + c] = __float2half_rn(fmaxf(cur_max, kv));
                }
            } else {
                half z = __ushort_as_half(0);
                k_pooled_minmax[page_base + c] = z;
                k_pooled_minmax[page_base + QSA_POOL_DIM + c] = z;
            }
        }
    }
    kv_pdl_trigger();
}

__global__ void qsa_stage_and_pool_prefill_v2_kernel(
    const half* __restrict__ k_new,
    half* __restrict__ k_pooled_minmax,
    const int32_t* __restrict__ d_seqlens,
    const int32_t* __restrict__ d_slots,
    int32_t new_tokens,
    int32_t max_blocks,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size)
{
    es_internal::es_pdl_wait();
    int b = (int)blockIdx.y;
    int c = (int)threadIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    if (c < QSA_POOL_DIM && slot >= 0) {
        int prev_seqlen = d_seqlens ? d_seqlens[b] : 0;
        if (prev_seqlen < 0) prev_seqlen = 0;
        int seq_end = prev_seqlen + new_tokens;
        int total_blocks = (seq_end <= 0) ? 0 : ((seq_end + page_size - 1) / page_size);
        if (total_blocks > max_blocks) total_blocks = max_blocks;

        int first_blk = prev_seqlen / page_size;
        int blk = first_blk + (int)blockIdx.x;
        if (blk >= 0 && blk < total_blocks) {
            int blk_start = blk * page_size;
            int blk_end = blk_start + page_size;

            int tok_start = blk_start > prev_seqlen ? blk_start : prev_seqlen;
            int tok_end = blk_end < seq_end ? blk_end : seq_end;
            if (tok_start < tok_end) {
                int prev_count = tok_start - blk_start;
                int64_t page_base = ((int64_t)slot * max_blocks + blk) * (2 * QSA_POOL_DIM);

                int per_h = QSA_POOL_DIM / num_kv_heads;
                if (per_h < 1) per_h = 1;
                int d_step = head_dim / per_h;
                if (d_step < 1) d_step = 1;
                int h = c / per_h;
                int j = c - h * per_h;
                int dim_idx = j * d_step;
                bool valid = (h < num_kv_heads && dim_idx < head_dim);

                if (valid) {
                    float mn = (prev_count <= 0) ? 3.402823466e+38f : __half2float(k_pooled_minmax[page_base + c]);
                    float mx = (prev_count <= 0) ? -3.402823466e+38f : __half2float(k_pooled_minmax[page_base + QSA_POOL_DIM + c]);
                    int64_t tok_stride = (int64_t)num_kv_heads * head_dim;
                    int64_t base_src = ((int64_t)b * new_tokens) * tok_stride + (int64_t)h * head_dim + dim_idx;
                    for (int pos = tok_start; pos < tok_end; ++pos) {
                        int t_off = pos - prev_seqlen;
                        float kv = __half2float(k_new[base_src + (int64_t)t_off * tok_stride]);
                        mn = fminf(mn, kv);
                        mx = fmaxf(mx, kv);
                    }
                    k_pooled_minmax[page_base + c] = __float2half_rn(mn);
                    k_pooled_minmax[page_base + QSA_POOL_DIM + c] = __float2half_rn(mx);
                } else {
                    half z = __ushort_as_half(0);
                    k_pooled_minmax[page_base + c] = z;
                    k_pooled_minmax[page_base + QSA_POOL_DIM + c] = z;
                }
            }
        }
    }
    kv_pdl_trigger();
}

__device__ __forceinline__ void es_cody_waite_sincos(double pos, double inv_freq, float* out_s, float* out_c) {
    constexpr double INV_HALF_PI = 0.63661977236758134308;
    constexpr double HALF_PI_HI  = 1.57079632673412561417;
    constexpr double HALF_PI_MID = 6.07710050630396597660e-11;
    constexpr double HALF_PI_LO  = 2.02226624879595063155e-21;
    double angle = pos * inv_freq;
    double qd = rint(angle * INV_HALF_PI);
    double r = ((angle - qd * HALF_PI_HI) - qd * HALF_PI_MID) - qd * HALF_PI_LO;
    double r2 = r * r;
    double sr = r * (1.0 + r2 * (-1.0/6.0 + r2 * (1.0/120.0 + r2 * (-1.0/5040.0 + r2 * (1.0/362880.0 + r2 * (-1.0/39916800.0 + r2 * (1.0/6227020800.0)))))));
    double cr = 1.0 + r2 * (-0.5 + r2 * (1.0/24.0 + r2 * (-1.0/720.0 + r2 * (1.0/40320.0 + r2 * (-1.0/3628800.0 + r2 * (1.0/479001600.0 + r2 * (-1.0/87178291200.0)))))));
    int quad = static_cast<int>(static_cast<int64_t>(qd)) & 3;
    double ds = (quad & 1) ? cr : sr;
    double dc = (quad & 1) ? -sr : cr;
    if (quad & 2) { ds = -ds; dc = -dc; }
    *out_s = static_cast<float>(ds);
    *out_c = static_cast<float>(dc);
}

// RelaxKV (arXiv:2609.33503) delta-RoPE rotation for position-independent chunk reuse.
// Applies exact NEOX YaRN RoPE rotation by delta_pos = new_pos - old_pos to cached FP16 K vectors
// without re-applying mscale (already baked into cached K). Supports in-place (k_out == k_in).
__global__ void relaxkv_rerope_k_f16_kernel(
    const half* k_in,
    half* k_out,
    int num_tokens,
    int num_kv_heads,
    int head_dim,
    int rot_dim,
    int delta_pos,
    float rope_theta,
    float yarn_factor,
    float low_freq_dim,
    float high_freq_dim)
{
    es_internal::es_pdl_wait();
    int tok = (int)blockIdx.x;
    int kvh = (int)blockIdx.y;
    if (tok < num_tokens && kvh < num_kv_heads) {
        int tid = (int)threadIdx.x;
        int half_rot = rot_dim >> 1;
        int64_t base = ((int64_t)tok * num_kv_heads + kvh) * head_dim;
        const half* src = k_in + base;
        half* dst = k_out + base;

        for (int pair = tid; pair < half_rot; pair += (int)blockDim.x) {
            float freq = 1.0f / powf(rope_theta, (2.0f * (float)pair) / (float)rot_dim);
            float inv_freq = freq;
            if (yarn_factor > 1.0f) {
                float denom = fmaxf(high_freq_dim - low_freq_dim, 1e-5f);
                float gamma = fminf(fmaxf(((float)pair - low_freq_dim) / denom, 0.0f), 1.0f);
                inv_freq = gamma * (freq / yarn_factor) + (1.0f - gamma) * freq;
            }
            float s, c;
            es_cody_waite_sincos((double)delta_pos, (double)inv_freq, &s, &c);
            float x0 = __half2float(src[pair]);
            float x1 = __half2float(src[pair + half_rot]);
            dst[pair] = __float2half_rn(x0 * c - x1 * s);
            dst[pair + half_rot] = __float2half_rn(x1 * c + x0 * s);
        }

        if (dst != src) {
            for (int d = rot_dim + tid; d < head_dim; d += (int)blockDim.x) {
                dst[d] = src[d];
            }
        }
    }
    kv_pdl_trigger();
}

// SGF Orbital Memory per-slot in-place delta-RoPE rotation.
// Applies per-slot d_delta_pos[slot] with NeoX rotate-half, YaRN ramping, and
// partial-rotary tail preservation (d >= rot_dim left untouched in-place).
__global__ void sgf_rerope_slots_f16_kernel(
    half* K_f16,
    const float* __restrict__ d_delta_pos,
    int n_slots,
    int n_kv_heads,
    int head_dim,
    int rot_dim,
    float rope_theta,
    float yarn_factor,
    float low_freq_dim,
    float high_freq_dim)
{
    es_internal::es_pdl_wait();
    int slot = (int)blockIdx.x;
    int kvh = (int)blockIdx.y;
    if (slot < n_slots && kvh < n_kv_heads) {
        float delta_pos = d_delta_pos[slot];
        if (fabsf(delta_pos) >= 1e-7f) {
            int tid = (int)threadIdx.x;
            int half_rot = rot_dim >> 1;
            int64_t base = ((int64_t)slot * n_kv_heads + kvh) * head_dim;
            half* vec = K_f16 + base;

            for (int pair = tid; pair < half_rot; pair += (int)blockDim.x) {
                float freq = 1.0f / powf(rope_theta, (2.0f * (float)pair) / (float)rot_dim);
                float inv_freq = freq;
                if (yarn_factor > 1.0f) {
                    float denom = fmaxf(high_freq_dim - low_freq_dim, 1e-5f);
                    float gamma = fminf(fmaxf(((float)pair - low_freq_dim) / denom, 0.0f), 1.0f);
                    inv_freq = gamma * (freq / yarn_factor) + (1.0f - gamma) * freq;
                }
                float s, c;
                es_cody_waite_sincos((double)delta_pos, (double)inv_freq, &s, &c);
                float x0 = __half2float(vec[pair]);
                float x1 = __half2float(vec[pair + half_rot]);
                vec[pair] = __float2half_rn(x0 * c - x1 * s);
                vec[pair + half_rot] = __float2half_rn(x1 * c + x0 * s);
            }
        }
    }
    kv_pdl_trigger();
}

__global__ void async_attn_shift_prefill_f16_vec2_kernel(
    const half2* __restrict__ in_h2,
    half2* __restrict__ out_h2,
    int32_t rows,
    int32_t h2_dim,
    int32_t shift_n)
{
    es_internal::es_pdl_wait();
    const int r = (int)blockIdx.x;
    if (r < rows) {
        const int64_t dst_base = (int64_t)r * h2_dim;
        if (r < shift_n) {
            const half2 z = __halves2half2(__ushort_as_half(0), __ushort_as_half(0));
            for (int d = (int)threadIdx.x; d < h2_dim; d += (int)blockDim.x) {
                out_h2[dst_base + d] = z;
            }
        } else {
            const int64_t src_base = (int64_t)(r - shift_n) * h2_dim;
            for (int d = (int)threadIdx.x; d < h2_dim; d += (int)blockDim.x) {
                out_h2[dst_base + d] = in_h2[src_base + d];
            }
        }
    }
    kv_pdl_trigger();
}

__global__ void async_attn_shift_prefill_f16_scalar_kernel(
    const half* __restrict__ in_f16,
    half* __restrict__ out_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t shift_n)
{
    es_internal::es_pdl_wait();
    const int r = (int)blockIdx.x;
    if (r < rows) {
        const int64_t dst_base = (int64_t)r * hidden_dim;
        if (r < shift_n) {
            const half z = __ushort_as_half(0);
            for (int d = (int)threadIdx.x; d < hidden_dim; d += (int)blockDim.x) {
                out_f16[dst_base + d] = z;
            }
        } else {
            const int64_t src_base = (int64_t)(r - shift_n) * hidden_dim;
            for (int d = (int)threadIdx.x; d < hidden_dim; d += (int)blockDim.x) {
                out_f16[dst_base + d] = in_f16[src_base + d];
            }
        }
    }
    kv_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_kv_append_fp16(
    const void* k_new, const void* v_new, void* sealkv_fp16,
    const int32_t* page_fp16_slot, const EsGraphDesc* desc,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream)
{
    if (!k_new || !v_new || !sealkv_fp16 || !desc || num_kv_heads <= 0 || num_kv_heads > 65535 || head_dim <= 0 || head_dim > 1024 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    dim3 block((unsigned)head_dim, 1, 1);
    if (desc->extra_tokens > 1) {
        int active = desc->active_rows < desc->bucket_rows ? desc->active_rows : desc->bucket_rows;
        if (active <= 0) return ES_OK;
        if (active > 65535) return ES_ERR_INVALID_ARG;
        dim3 grid((unsigned)desc->extra_tokens, (unsigned)num_kv_heads, (unsigned)active);
        return es_internal::launch_kernel_pdl(
                   kv_append_fp16_prefill_kernel, grid, block, 0, (cudaStream_t)stream,
                   (const half*)k_new, (const half*)v_new, (half*)sealkv_fp16,
                   page_fp16_slot, *desc, num_kv_heads, head_dim, page_size) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    } else {
        dim3 grid((unsigned)desc->bucket_rows, (unsigned)num_kv_heads, 1);
        return es_internal::launch_kernel_pdl(
                   kv_append_fp16_kernel, grid, block, 0, (cudaStream_t)stream,
                   (const half*)k_new, (const half*)v_new, (half*)sealkv_fp16,
                   page_fp16_slot, *desc, num_kv_heads, head_dim, page_size) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    }
}

es_status_t es_kv_append_nvfp4(
    const void* k_new, const void* v_new, void* k_nvfp4,
    void* k_scales_e4m3, const void* k_mean_fp16, void* v_nvfp4,
    void* v_scales_e4m3, const EsGraphDesc* desc,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream)
{
    if (!k_new || !v_new || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc ||
        num_kv_heads <= 0 || num_kv_heads > 65535 || head_dim <= 0 || (head_dim % 16) != 0 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    int blocks_per_head = head_dim >> 4;
    if (desc->extra_tokens > 1) {
        int active = desc->active_rows < desc->bucket_rows ? desc->active_rows : desc->bucket_rows;
        if (active <= 0) return ES_OK;
        if (active > 65535) return ES_ERR_INVALID_ARG;
        int toks_per_cta = (blocks_per_head <= 128) ? (128 / blocks_per_head) : 1;
        int64_t grid_x = ((int64_t)desc->extra_tokens + toks_per_cta - 1) / toks_per_cta;
        if (grid_x > 2147483647LL) {
            return ES_ERR_INVALID_ARG;
        }
        dim3 grid((unsigned)grid_x, (unsigned)num_kv_heads, (unsigned)active);
        dim3 block(128, 1, 1);
        return es_internal::launch_kernel_pdl(
                   kv_append_nvfp4_prefill_kernel, grid, block, 0, (cudaStream_t)stream,
                   (const half*)k_new, (const half*)v_new,
                   (uint8_t*)k_nvfp4, (__nv_fp8_e4m3*)k_scales_e4m3, (const half*)k_mean_fp16,
                   (uint8_t*)v_nvfp4, (__nv_fp8_e4m3*)v_scales_e4m3,
                   *desc, num_kv_heads, head_dim, page_size, es_get_nvfp4_4over6_enabled()) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    } else {
        int pairs_per_cta = (blocks_per_head <= 128) ? (128 / blocks_per_head) : 1;
        if (desc->bucket_rows > INT64_MAX / num_kv_heads) {
            return ES_ERR_INVALID_ARG;
        }
        int64_t total_pairs = (int64_t)desc->bucket_rows * num_kv_heads;
        if (total_pairs > INT64_MAX - (pairs_per_cta - 1)) {
            return ES_ERR_INVALID_ARG;
        }
        int64_t grid_x = (total_pairs + pairs_per_cta - 1) / pairs_per_cta;
        if (grid_x > 2147483647LL) {
            return ES_ERR_INVALID_ARG;
        }
        dim3 block(128, 1, 1);
        dim3 grid((unsigned)grid_x, 1, 1);
        return es_internal::launch_kernel_pdl(
                   kv_append_nvfp4_kernel, grid, block, 0, (cudaStream_t)stream,
                   (const half*)k_new, (const half*)v_new,
                   (uint8_t*)k_nvfp4, (__nv_fp8_e4m3*)k_scales_e4m3, (const half*)k_mean_fp16,
                   (uint8_t*)v_nvfp4, (__nv_fp8_e4m3*)v_scales_e4m3,
                   *desc, num_kv_heads, head_dim, page_size, es_get_nvfp4_4over6_enabled()) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    }
}

es_status_t es_kv_append_nvfp4_indexed(
    const void* k_new, const void* v_new, void* k_nvfp4,
    void* k_scales_e4m3, const void* k_mean_fp16, void* v_nvfp4,
    void* v_scales_e4m3, const EsGraphDesc* desc,
    const int32_t* d_positions,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size,
    es_stream_t stream)
{
    if (!k_new || !v_new || !k_nvfp4 || !k_scales_e4m3 || !v_nvfp4 || !v_scales_e4m3 || !desc ||
        num_kv_heads <= 0 || num_kv_heads > 65535 || head_dim <= 0 || (head_dim % 16) != 0 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (desc->bucket_rows <= 0) return ES_OK;
    int active = desc->active_rows < desc->bucket_rows ? desc->active_rows : desc->bucket_rows;
    if (active <= 0) return ES_OK;
    if (active > 65535) return ES_ERR_INVALID_ARG;
    int extra = desc->extra_tokens > 0 ? desc->extra_tokens : 1;
    int blocks_per_head = head_dim >> 4;
    int toks_per_cta = (blocks_per_head <= 128) ? (128 / blocks_per_head) : 1;
    int64_t grid_x = ((int64_t)extra + toks_per_cta - 1) / toks_per_cta;
    if (grid_x > 2147483647LL) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)grid_x, (unsigned)num_kv_heads, (unsigned)active);
    dim3 block(128, 1, 1);
    return es_internal::launch_kernel_pdl(
               kv_append_nvfp4_indexed_kernel, grid, block, 0, (cudaStream_t)stream,
               (const half*)k_new, (const half*)v_new,
               (uint8_t*)k_nvfp4, (__nv_fp8_e4m3*)k_scales_e4m3, (const half*)k_mean_fp16,
               (uint8_t*)v_nvfp4, (__nv_fp8_e4m3*)v_scales_e4m3,
               *desc, d_positions, num_kv_heads, head_dim, page_size, es_get_nvfp4_4over6_enabled()) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_qk_norm_rope_kv_append_v3(
    void* q_f16,
    void* k_f16,
    const void* v_f16,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* d_positions,
    const int32_t* d_block_table,
    const int32_t* d_page_fp16_slot,
    int32_t max_blocks,
    void* k_nvfp4,
    void* k_scales,
    void* v_nvfp4,
    void* v_scales,
    void* k_fp16_ring,
    void* v_fp16_ring,
    void* k_mean_fp16,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t page_size,
    int32_t tail_pages,
    int32_t rotary_dim,
    float theta,
    float yarn_factor,
    float yarn_mscale,
    float orig_max,
    float eps,
    int32_t unit_offset,
    void* k_pooled_minmax,
    const int32_t* d_slots,
    int32_t qsa_max_blocks,
    es_stream_t stream)
{
    if (!q_f16 || !k_f16 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (int64_t)num_q_heads + (int64_t)num_kv_heads > 65535 ||
        head_dim <= 0 || head_dim > 512 || rotary_dim <= 0 ||
        rotary_dim > head_dim || (rotary_dim & 1) != 0 || theta <= 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    if (rows > 1 && max_blocks > 0 && k_fp16_ring != nullptr && d_page_fp16_slot == nullptr) {
        return ES_ERR_INVALID_ARG;
    }

    float log_base = logf(theta);
    float orig_f = (orig_max > 0.0f) ? orig_max : 32768.0f;
    float bf = 32.0f;
    float bs = 1.0f;
    float low_dim = floorf(((float)rotary_dim * logf(orig_f / (bf * 2.0f * ES_KV_PI))) / (2.0f * log_base));
    float high_dim = ceilf(((float)rotary_dim * logf(orig_f / (bs * 2.0f * ES_KV_PI))) / (2.0f * log_base));

    dim3 grid((unsigned)rows, (unsigned)(num_q_heads + num_kv_heads), 1);
    dim3 block(128, 1, 1);
    return es_internal::launch_kernel_pdl(
               qk_norm_rope_kv_append_kernel, grid, block, 0, (cudaStream_t)stream,
               (half*)q_f16, (half*)k_f16, (const half*)v_f16,
               (const half*)q_norm_w, (const half*)k_norm_w,
               d_positions, d_block_table, d_page_fp16_slot, max_blocks,
               (uint8_t*)k_nvfp4, (__nv_fp8_e4m3*)k_scales,
               (uint8_t*)v_nvfp4, (__nv_fp8_e4m3*)v_scales,
               (half*)k_fp16_ring, (half*)v_fp16_ring, (const half*)k_mean_fp16,
               num_q_heads, num_kv_heads, head_dim, page_size, tail_pages,
               rotary_dim, theta, yarn_factor, yarn_mscale, low_dim, high_dim,
               eps, unit_offset, (half*)k_pooled_minmax, d_slots, qsa_max_blocks, rows,
               es_get_nvfp4_4over6_enabled()) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_qsa_stage_and_pool_v2(
    const void* k_new, void* k_pooled_minmax, const int32_t* d_seqlens, const int32_t* d_slots,
    int32_t bsz, int32_t new_tokens, int32_t max_blocks,
    int32_t num_kv_heads, int32_t head_dim, int32_t page_size, es_stream_t stream)
{
    if (!k_new || !k_pooled_minmax ||
        num_kv_heads <= 0 || head_dim <= 0 || page_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (bsz <= 0 || new_tokens <= 0 || max_blocks <= 0) return ES_OK;
    dim3 block((unsigned)QSA_POOL_DIM, 1, 1);
    if (new_tokens > 1) {
        if (bsz > 65535) return ES_ERR_INVALID_ARG;
        int max_touched_blocks = (new_tokens - 2) / page_size + 2;
        if (max_touched_blocks > max_blocks) max_touched_blocks = max_blocks;
        dim3 grid((unsigned)max_touched_blocks, (unsigned)bsz, 1);
        return es_internal::launch_kernel_pdl(
                   qsa_stage_and_pool_prefill_v2_kernel, grid, block, 0, (cudaStream_t)stream,
                   (const half*)k_new, (half*)k_pooled_minmax, d_seqlens, d_slots,
                   new_tokens, max_blocks, num_kv_heads, head_dim, page_size) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    } else {
        dim3 grid((unsigned)bsz, 1, 1);
        return es_internal::launch_kernel_pdl(
                   qsa_stage_and_pool_v2_kernel, grid, block, 0, (cudaStream_t)stream,
                   (const half*)k_new, (half*)k_pooled_minmax, d_seqlens, d_slots,
                   new_tokens, max_blocks, num_kv_heads, head_dim, page_size) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    }
}

int es_relaxkv_rerope_k_f16(
    const void* k_in_f16,
    void* k_out_f16,
    int num_tokens,
    int num_kv_heads,
    int head_dim,
    int rot_dim,
    int delta_pos,
    float rope_theta,
    float yarn_mscale,
    es_stream_t stream)
{
    if (!k_in_f16 || !k_out_f16 || num_tokens < 0 || num_kv_heads <= 0 || num_kv_heads > 65535 ||
        head_dim <= 0 || rot_dim <= 0 || rot_dim > head_dim ||
        (rot_dim & 1) != 0 || rope_theta <= 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) return ES_OK;
    if (delta_pos == 0 && k_in_f16 == k_out_f16) {
        return ES_OK;
    }
    // Derive YaRN factor from yarn_mscale = 1 + 0.1 * ln(factor) when > 1.0f,
    // without re-multiplying K by mscale (mscale is already applied in cached K).
    float yarn_factor = (yarn_mscale > 1.0f) ? expf((yarn_mscale - 1.0f) * 10.0f) : 1.0f;
    float log_base = logf(rope_theta);
    float orig_f = 32768.0f;
    float low_dim = floorf(((float)rot_dim * logf(orig_f / (32.0f * 2.0f * ES_KV_PI))) / (2.0f * log_base));
    float high_dim = ceilf(((float)rot_dim * logf(orig_f / (1.0f * 2.0f * ES_KV_PI))) / (2.0f * log_base));

    int half_rot = rot_dim >> 1;
    int tail = head_dim - rot_dim;
    int work = (half_rot > tail) ? half_rot : tail;
    int threads = 128;
    if (work <= 32) threads = 32;
    else if (work <= 64) threads = 64;
    else if (work > 128) threads = 256;

    dim3 grid((unsigned)num_tokens, (unsigned)num_kv_heads, 1);
    dim3 block((unsigned)threads, 1, 1);
    return es_internal::launch_kernel_pdl(
               relaxkv_rerope_k_f16_kernel, grid, block, 0, (cudaStream_t)stream,
               (const half*)k_in_f16, (half*)k_out_f16,
               num_tokens, num_kv_heads, head_dim, rot_dim,
               delta_pos, rope_theta, yarn_factor, low_dim, high_dim) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_sgf_rerope_slots_f16(
    void* k_f16,
    const float* d_delta_pos,
    int32_t n_slots,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rot_dim,
    float rope_theta,
    float yarn_factor,
    es_stream_t stream)
{
    if (!k_f16 || !d_delta_pos || n_slots < 0 || n_kv_heads <= 0 || n_kv_heads > 65535 ||
        head_dim <= 0 || rot_dim <= 0 || rot_dim > head_dim ||
        (rot_dim & 1) != 0 || rope_theta <= 1.0f || yarn_factor <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (n_slots == 0) {
        return ES_OK;
    }
    float log_base = logf(rope_theta);
    float orig_f = 32768.0f;
    float low_dim = floorf(((float)rot_dim * logf(orig_f / (32.0f * 2.0f * ES_KV_PI))) / (2.0f * log_base));
    float high_dim = ceilf(((float)rot_dim * logf(orig_f / (1.0f * 2.0f * ES_KV_PI))) / (2.0f * log_base));

    int half_rot = rot_dim >> 1;
    int threads = 128;
    if (half_rot <= 32) threads = 32;
    else if (half_rot <= 64) threads = 64;
    else if (half_rot > 128) threads = 256;

    dim3 grid((unsigned)n_slots, (unsigned)n_kv_heads, 1);
    dim3 block((unsigned)threads, 1, 1);
    return es_internal::launch_kernel_pdl(
               sgf_rerope_slots_f16_kernel, grid, block, 0, (cudaStream_t)stream,
               (half*)k_f16, d_delta_pos,
               n_slots, n_kv_heads, head_dim, rot_dim,
               rope_theta, yarn_factor, low_dim, high_dim) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_async_attn_shift_prefill_f16(
    const void* in_f16,
    void* out_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t shift_n,
    es_stream_t stream)
{
    if (!in_f16 || !out_f16 || rows < 0 || hidden_dim <= 0 || shift_n < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (shift_n > 0 && in_f16 == out_f16) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return ES_OK;
    }
    if (shift_n == 0 && in_f16 == out_f16) {
        return ES_OK;
    }

    const bool vec2_ok = ((hidden_dim & 1) == 0) &&
                         ((reinterpret_cast<uintptr_t>(in_f16) & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_f16) & 3u) == 0u);
    dim3 grid((unsigned)rows, 1u, 1u);
    if (vec2_ok) {
        const int32_t h2_dim = hidden_dim >> 1;
        int threads = ((h2_dim + 31) / 32) * 32;
        if (threads > 256) threads = 256;
        if (threads < 32) threads = 32;
        dim3 block((unsigned)threads, 1u, 1u);
        return es_internal::launch_kernel_pdl(
                   async_attn_shift_prefill_f16_vec2_kernel, grid, block, 0, (cudaStream_t)stream,
                   reinterpret_cast<const half2*>(in_f16),
                   reinterpret_cast<half2*>(out_f16),
                   rows, h2_dim, shift_n) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    }
    int threads = ((hidden_dim + 31) / 32) * 32;
    if (threads > 256) threads = 256;
    if (threads < 32) threads = 32;
    dim3 block((unsigned)threads, 1u, 1u);
    return es_internal::launch_kernel_pdl(
               async_attn_shift_prefill_f16_scalar_kernel, grid, block, 0, (cudaStream_t)stream,
               reinterpret_cast<const half*>(in_f16),
               reinterpret_cast<half*>(out_f16),
               rows, hidden_dim, shift_n) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

}  // extern "C"
