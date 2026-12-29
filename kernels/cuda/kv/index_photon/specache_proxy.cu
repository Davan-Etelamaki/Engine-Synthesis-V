#include "kv/sealkv/sealkv_common.cuh"

namespace {

__device__ __forceinline__ float specache_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float specache_warp_min(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

__device__ __forceinline__ float specache_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

__device__ __forceinline__ uint8_t specache_quant_2bit(float v, float zero, float inv_scale) {
    float qf = rintf((v - zero) * inv_scale);
    int qi = (int)qf;
    if (qi < 0) qi = 0;
    if (qi > 3) qi = 3;
    return (uint8_t)qi;
}

// SpeCache (arXiv:2503.16163) 2-bit asymmetric packer for per-page summary keys.
// Packs [num_pages, num_kv_heads, head_dim] FP16 ->
//   out_codes_2bit:     [num_pages, num_kv_heads, head_dim / 4] uint8 (4 codes/byte, 8x compression)
//   out_scale_zero_f16: [num_pages, num_kv_heads, 2] FP16 (half2: .x = scale, .y = zero)
// Grid: (ceil(num_pages * num_kv_heads / 4), 1), Block: 128 (4 warps per CTA, 1 warp per (page, kvh)).
__global__ __launch_bounds__(128) void specache_pack_k_2bit_kernel(
    const half* __restrict__ k_page_mean,
    uint8_t* __restrict__ out_codes,
    half2* __restrict__ out_scale_zero,
    int num_pages,
    int num_kv_heads,
    int head_dim)
{
    sealkv_pdl_wait();
    int warp_in_cta = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int64_t pk_head_idx = (int64_t)blockIdx.x * 4 + warp_in_cta;
    int64_t total_heads = (int64_t)num_pages * num_kv_heads;
    if (pk_head_idx < total_heads) {
        int bytes_per_head = head_dim >> 2;
        const half* src = k_page_mean + pk_head_idx * head_dim;
        uint8_t* dst = out_codes + pk_head_idx * bytes_per_head;

        float local_min = 3.402823466e+38f;
        float local_max = -3.402823466e+38f;
        for (int d = lane; d < head_dim; d += 32) {
            float v = __half2float(src[d]);
            local_min = fminf(local_min, v);
            local_max = fmaxf(local_max, v);
        }

        float vmin = specache_warp_min(local_min);
        float vmax = specache_warp_max(local_max);
        float scale = (vmax > vmin) ? ((vmax - vmin) / 3.0f) : 0.0f;
        float zero = vmin;

        half2 sz = __floats2half2_rn(scale, zero);
        if (lane == 0) {
            out_scale_zero[pk_head_idx] = sz;
        }

        float2 szf = __half22float2(sz);
        float scale_q = szf.x;
        float zero_q = szf.y;
        float inv_scale = (scale_q > 1e-8f) ? (1.0f / scale_q) : 0.0f;

        for (int b = lane; b < bytes_per_head; b += 32) {
            int d0 = b << 2;
            float v0 = __half2float(src[d0 + 0]);
            float v1 = __half2float(src[d0 + 1]);
            float v2 = __half2float(src[d0 + 2]);
            float v3 = __half2float(src[d0 + 3]);
            uint8_t c0 = specache_quant_2bit(v0, zero_q, inv_scale);
            uint8_t c1 = specache_quant_2bit(v1, zero_q, inv_scale);
            uint8_t c2 = specache_quant_2bit(v2, zero_q, inv_scale);
            uint8_t c3 = specache_quant_2bit(v3, zero_q, inv_scale);
            dst[b] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
    }
    sealkv_pdl_trigger();
}

// Fast GPU 2-bit proxy page scorer (4 warps / 128 threads per CTA, 1 warp per page).
// Unpacks 2-bit asymmetric codes in registers once per (page, kvh), scores all GQA query heads
// in the group, takes max_g per kvh, and sums across kvh (scaled by 1/sqrt(head_dim)).
template <int BYTES_PER_LANE>
__global__ __launch_bounds__(128) void specache_score_pages_2bit_fast_kernel(
    const half* __restrict__ q_f16,
    const uint8_t* __restrict__ codes_2bit,
    const half2* __restrict__ scale_zero,
    float* __restrict__ out_scores,
    int num_pages,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float inv_sqrt_hd)
{
    sealkv_pdl_wait();
    int warp_in_cta = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int page = (int)blockIdx.x * 4 + warp_in_cta;
    if (page < num_pages) {
        int gqa_ratio = num_q_heads / num_kv_heads;
        int bytes_per_head = head_dim >> 2;
        float page_score = 0.0f;

        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            int64_t pk_head_idx = (int64_t)page * num_kv_heads + kvh;
            float2 sz = __half22float2(scale_zero[pk_head_idx]);
            float scale = sz.x;
            float zero = sz.y;
            const uint8_t* c_ptr = codes_2bit + pk_head_idx * bytes_per_head;

            float kh_val[BYTES_PER_LANE][4];
            #pragma unroll
            for (int it = 0; it < BYTES_PER_LANE; ++it) {
                int b = lane + it * 32;
                if (b < bytes_per_head) {
                    uint8_t byte_v = c_ptr[b];
                    kh_val[it][0] = fmaf(scale, (float)(byte_v & 3u), zero);
                    kh_val[it][1] = fmaf(scale, (float)((byte_v >> 2) & 3u), zero);
                    kh_val[it][2] = fmaf(scale, (float)((byte_v >> 4) & 3u), zero);
                    kh_val[it][3] = fmaf(scale, (float)((byte_v >> 6) & 3u), zero);
                } else {
                    kh_val[it][0] = 0.0f;
                    kh_val[it][1] = 0.0f;
                    kh_val[it][2] = 0.0f;
                    kh_val[it][3] = 0.0f;
                }
            }

            int qh_base = kvh * gqa_ratio;
            float max_dot = -1e30f;
            for (int g = 0; g < gqa_ratio; ++g) {
                const half* q_ptr = q_f16 + (int64_t)(qh_base + g) * head_dim;
                const half2* q2_ptr = reinterpret_cast<const half2*>(q_ptr);
                float dot = 0.0f;
                #pragma unroll
                for (int it = 0; it < BYTES_PER_LANE; ++it) {
                    int b = lane + it * 32;
                    if (b < bytes_per_head) {
                        int h2_idx = b << 1;
                        float2 q01 = __half22float2(q2_ptr[h2_idx + 0]);
                        float2 q23 = __half22float2(q2_ptr[h2_idx + 1]);
                        dot = fmaf(q01.x, kh_val[it][0], dot);
                        dot = fmaf(q01.y, kh_val[it][1], dot);
                        dot = fmaf(q23.x, kh_val[it][2], dot);
                        dot = fmaf(q23.y, kh_val[it][3], dot);
                    }
                }
                dot = specache_warp_sum(dot);
                if (g == 0 || dot > max_dot) {
                    max_dot = dot;
                }
            }
            page_score += max_dot;
        }

        if (lane == 0) {
            out_scores[page] = page_score * inv_sqrt_hd;
        }
    }
    sealkv_pdl_trigger();
}

// Generic fallback for head_dim > 256 or unaligned q_f16 (4 warps / 128 threads per CTA)
__global__ __launch_bounds__(128) void specache_score_pages_2bit_generic_kernel(
    const half* __restrict__ q_f16,
    const uint8_t* __restrict__ codes_2bit,
    const half2* __restrict__ scale_zero,
    float* __restrict__ out_scores,
    int num_pages,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float inv_sqrt_hd)
{
    sealkv_pdl_wait();
    int warp_in_cta = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int page = (int)blockIdx.x * 4 + warp_in_cta;
    if (page < num_pages) {
        int gqa_ratio = num_q_heads / num_kv_heads;
        int bytes_per_head = head_dim >> 2;
        float page_score = 0.0f;

        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            int64_t pk_head_idx = (int64_t)page * num_kv_heads + kvh;
            float2 sz = __half22float2(scale_zero[pk_head_idx]);
            float scale = sz.x;
            float zero = sz.y;
            const uint8_t* c_ptr = codes_2bit + pk_head_idx * bytes_per_head;

            int qh_base = kvh * gqa_ratio;
            float max_dot = -1e30f;
            for (int g = 0; g < gqa_ratio; ++g) {
                const half* q_ptr = q_f16 + (int64_t)(qh_base + g) * head_dim;
                float dot = 0.0f;
                for (int b = lane; b < bytes_per_head; b += 32) {
                    uint8_t byte_v = c_ptr[b];
                    int d0 = b << 2;
                    dot = fmaf(__half2float(q_ptr[d0 + 0]), fmaf(scale, (float)(byte_v & 3u), zero), dot);
                    dot = fmaf(__half2float(q_ptr[d0 + 1]), fmaf(scale, (float)((byte_v >> 2) & 3u), zero), dot);
                    dot = fmaf(__half2float(q_ptr[d0 + 2]), fmaf(scale, (float)((byte_v >> 4) & 3u), zero), dot);
                    dot = fmaf(__half2float(q_ptr[d0 + 3]), fmaf(scale, (float)((byte_v >> 6) & 3u), zero), dot);
                }
                dot = specache_warp_sum(dot);
                if (g == 0 || dot > max_dot) {
                    max_dot = dot;
                }
            }
            page_score += max_dot;
        }

        if (lane == 0) {
            out_scores[page] = page_score * inv_sqrt_hd;
        }
    }
    sealkv_pdl_trigger();
}

}  // namespace

extern "C" {

int es_specache_pack_k_2bit(
    const void* k_page_mean_f16,
    uint8_t* out_codes_2bit,
    void* out_scale_zero_f16,
    int num_pages,
    int num_kv_heads,
    int head_dim,
    es_stream_t stream)
{
    if (!k_page_mean_f16 || !out_codes_2bit || !out_scale_zero_f16 ||
        num_pages < 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim & 3) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_pages == 0) return ES_OK;
    int64_t total_heads = (int64_t)num_pages * num_kv_heads;
    int64_t grid_x = (total_heads + 3) / 4;
    dim3 grid((unsigned)grid_x, 1, 1);
    dim3 block(128, 1, 1);
    cudaError_t err = sealkv_launch_pdl(
        specache_pack_k_2bit_kernel, grid, block, 0, (cudaStream_t)stream,
        (const half*)k_page_mean_f16, out_codes_2bit, (half2*)out_scale_zero_f16,
        num_pages, num_kv_heads, head_dim);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int es_specache_score_pages_2bit(
    const void* q_f16,
    const uint8_t* codes_2bit,
    const void* scale_zero_f16,
    float* out_scores_f32,
    int num_pages,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    es_stream_t stream)
{
    if (!q_f16 || !codes_2bit || !scale_zero_f16 || !out_scores_f32 ||
        num_pages < 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim <= 0 || (head_dim & 3) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_pages == 0) return ES_OK;

    float inv_sqrt_hd = rsqrtf((float)head_dim);
    dim3 grid((unsigned)((num_pages + 3) / 4), 1, 1);
    dim3 block(128, 1, 1);
    bool aligned4 = (((uintptr_t)q_f16 & 3u) == 0u);
    cudaError_t err = cudaSuccess;

    if (aligned4 && head_dim <= 128) {
        err = sealkv_launch_pdl(
            specache_score_pages_2bit_fast_kernel<1>, grid, block, 0, (cudaStream_t)stream,
            (const half*)q_f16, codes_2bit, (const half2*)scale_zero_f16,
            out_scores_f32, num_pages, num_q_heads, num_kv_heads, head_dim, inv_sqrt_hd);
    } else if (aligned4 && head_dim <= 256) {
        err = sealkv_launch_pdl(
            specache_score_pages_2bit_fast_kernel<2>, grid, block, 0, (cudaStream_t)stream,
            (const half*)q_f16, codes_2bit, (const half2*)scale_zero_f16,
            out_scores_f32, num_pages, num_q_heads, num_kv_heads, head_dim, inv_sqrt_hd);
    } else {
        err = sealkv_launch_pdl(
            specache_score_pages_2bit_generic_kernel, grid, block, 0, (cudaStream_t)stream,
            (const half*)q_f16, codes_2bit, (const half2*)scale_zero_f16,
            out_scores_f32, num_pages, num_q_heads, num_kv_heads, head_dim, inv_sqrt_hd);
    }
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
