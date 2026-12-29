#include "es_kernels/kv_attn.h"
#include "common/es_nvfp4_4over6.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float WHT_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float wht_ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// ============================================================================
// Kernel 5: Zero-SMEM Register-Only Warp-Shuffle Walsh-Hadamard Transform
//           for Arbitrary Power-of-2 D <= 512 + Linear Mean-Vector Pre-Rotation
// ============================================================================

template <int kW>
__device__ __forceinline__ void es_wht_warp_butterfly(float (&x)[kW / 32], int lane) {
    static_assert((kW & (kW - 1)) == 0 && kW >= 32 && kW <= 512,
                  "WHT block width must be a power of 2 in [32, 512]");
    constexpr int kVec = kW / 32;

    // Stage 1: In-lane register butterflies for dist >= 32 (zero shuffles, zero SMEM).
    #pragma unroll
    for (int dist = kW >> 1; dist >= 32; dist >>= 1) {
        const int stride_j = dist >> 5;
        #pragma unroll
        for (int j = 0; j < kVec; ++j) {
            const int jj = j ^ stride_j;
            if (j < jj) {
                const float a = x[j];
                const float b = x[jj];
                x[j] = a + b;
                x[jj] = a - b;
            }
        }
    }

    // Stage 2: Warp-shuffle butterflies for dist < 32 using branchless FMA.
    #pragma unroll
    for (int dist = 16; dist >= 1; dist >>= 1) {
        const float sign = (lane & dist) ? -1.0f : 1.0f;
        #pragma unroll
        for (int j = 0; j < kVec; ++j) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, x[j], dist);
            x[j] = __fmaf_rn(x[j], sign, other);
        }
    }
}

template <int kW, typename T>
__global__ void wht_reg_shuffle_kernel(
    const T* __restrict__ in_ptr,
    T* __restrict__ out_ptr,
    int num_rows,
    int d_orig,
    int d_pad)
{
    constexpr int kVec = kW / 32;
    const int blocks_per_row = d_pad / kW;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;

    const int row = warp_global / blocks_per_row;
    const int blk = warp_global - row * blocks_per_row;
    if (row >= num_rows) return;

    const int col_base = blk * kW;
    const T* row_in = in_ptr + static_cast<size_t>(row) * static_cast<size_t>(d_orig);
    T* row_out = out_ptr + static_cast<size_t>(row) * static_cast<size_t>(d_pad);

    float x[kVec];
    #pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const int col = col_base + lane + (j << 5);
        if (col < d_orig) {
            if constexpr (sizeof(T) == 2) {
                x[j] = __half2float(row_in[col]);
            } else {
                x[j] = row_in[col];
            }
        } else {
            x[j] = 0.0f;
        }
    }

    es_wht_warp_butterfly<kW>(x, lane);

    const float inv_sqrt_w = rsqrtf(static_cast<float>(kW));
    #pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const int col = col_base + lane + (j << 5);
        const float val = x[j] * inv_sqrt_w;
        if constexpr (sizeof(T) == 2) {
            row_out[col] = __float2half_rn(val);
        } else {
            row_out[col] = val;
        }
    }
}

template <typename T>
es_status_t launch_wht_typed(
    const T* in_ptr,
    T* out_ptr,
    int32_t num_rows,
    int32_t d_orig,
    int32_t d_pad,
    int32_t w_block,
    cudaStream_t cu_stream)
{
    const int blocks_per_row = d_pad / w_block;
    const int total_warps = num_rows * blocks_per_row;
    constexpr int kWarpsPerCta = 4;
    const int grid = (total_warps + kWarpsPerCta - 1) / kWarpsPerCta;
    const int threads = kWarpsPerCta * 32;

    switch (w_block) {
        case 32:
            wht_reg_shuffle_kernel<32, T><<<grid, threads, 0, cu_stream>>>(
                in_ptr, out_ptr, num_rows, d_orig, d_pad);
            break;
        case 64:
            wht_reg_shuffle_kernel<64, T><<<grid, threads, 0, cu_stream>>>(
                in_ptr, out_ptr, num_rows, d_orig, d_pad);
            break;
        case 128:
            wht_reg_shuffle_kernel<128, T><<<grid, threads, 0, cu_stream>>>(
                in_ptr, out_ptr, num_rows, d_orig, d_pad);
            break;
        case 256:
            wht_reg_shuffle_kernel<256, T><<<grid, threads, 0, cu_stream>>>(
                in_ptr, out_ptr, num_rows, d_orig, d_pad);
            break;
        case 512:
            wht_reg_shuffle_kernel<512, T><<<grid, threads, 0, cu_stream>>>(
                in_ptr, out_ptr, num_rows, d_orig, d_pad);
            break;
        default:
            return ES_ERR_INVALID_ARG;
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

// ============================================================================
// Kernel 6: Two-Stage Hybrid Attention (Early FP16 Sink Stage-1 +
//           Long-Context Tail FP8/NVFP4 Stage-2 Merged via Exact Online LSE)
// ============================================================================

__device__ __forceinline__ float es_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float es_dequant_fp8_elem(uint8_t byte_val, float scale) {
    __nv_fp8_e4m3 f8;
    f8.__x = byte_val;
    return static_cast<float>(f8) * scale;
}

__device__ __forceinline__ float es_dequant_nvfp4_elem(
    const uint8_t* packed_row,
    const uint8_t* scale_row,
    int d)
{
    const uint8_t byte_val = packed_row[d >> 1];
    const uint8_t nib = (d & 1) ? static_cast<uint8_t>(byte_val >> 4)
                                : static_cast<uint8_t>(byte_val & 0x0Fu);
    const uint8_t sc_u8 = scale_row[d >> 4] & 0x7Fu;
    __nv_fp8_e4m3 f8;
    f8.__x = (sc_u8 >= 0x7Fu) ? 0x7Eu : sc_u8;
    return es_internal::es_nvfp4_dequant_e2m1_scalar(nib) * static_cast<float>(f8);
}

template <int kHeadDim>
__global__ void attn_hybrid_sink_fp16_tail_q_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_early,
    const half* __restrict__ v_early,
    const uint8_t* __restrict__ k_tail_q,
    const uint8_t* __restrict__ v_tail_q,
    const void* __restrict__ k_tail_scales,
    const void* __restrict__ v_tail_scales,
    half* __restrict__ out,
    float* __restrict__ out_lse,
    int bsz,
    int q_len,
    int kv_len,
    int n_early,
    int num_q_heads,
    int num_kv_heads,
    float sm_scale,
    int causal,
    int q_offset,
    int tail_mode,
    const uint8_t* __restrict__ is_streaming_head,
    int sink_len,
    int window_len)
{
    constexpr int kVec = kHeadDim / 32;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;

    const int total_q = bsz * q_len * num_q_heads;
    if (warp_global >= total_q) return;

    const int qh = warp_global % num_q_heads;
    const int tmp = warp_global / num_q_heads;
    const int qi = tmp % q_len;
    const int b = tmp / q_len;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa_ratio;

    const int attend_len = (causal != 0)
        ? ((q_offset + qi + 1 < kv_len) ? (q_offset + qi + 1) : kv_len)
        : kv_len;
    const bool is_streaming =
        (is_streaming_head != nullptr && kvh >= 0 && kvh < num_kv_heads) &&
        (is_streaming_head[kvh] != 0u);
    const int sink_end = (sink_len < attend_len) ? sink_len : attend_len;
    const int win_start = (window_len >= attend_len) ? 0 : (attend_len - window_len);

    const size_t q_base = ((static_cast<size_t>(b) * q_len + qi) * num_q_heads + qh) * kHeadDim;
    float q_reg[kVec];
    #pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const int d = lane + (j << 5);
        q_reg[j] = __half2float(q[q_base + d]) * sm_scale;
    }

    // ------------------------------------------------------------------------
    // Stage 1: Exact FP16 Attention over Early Sink Tokens [0, early_end)
    // ------------------------------------------------------------------------
    const int early_end = (n_early < attend_len) ? n_early : attend_len;
    float m1 = -INFINITY;
    float l1 = 0.0f;
    float o1[kVec];
    #pragma unroll
    for (int j = 0; j < kVec; ++j) o1[j] = 0.0f;

    if (early_end > 0) {
        if (k_early == nullptr || v_early == nullptr) {
            __trap();
        }
        const size_t b_early_base = static_cast<size_t>(b) * n_early * num_kv_heads * kHeadDim;
        for (int t = 0; t < early_end; ++t) {
            if (is_streaming && t >= sink_end && t < win_start) {
                if (win_start >= early_end) break;
                t = win_start - 1;
                continue;
            }
            const size_t kv_off = b_early_base +
                (static_cast<size_t>(t) * num_kv_heads + kvh) * kHeadDim;
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < kVec; ++j) {
                const int d = lane + (j << 5);
                dot = __fmaf_rn(q_reg[j], __half2float(k_early[kv_off + d]), dot);
            }
            const float score = es_warp_sum_f32(dot);
            const float m_new = fmaxf(m1, score);
            const float alpha = (l1 > 0.0f) ? wht_ex2_approx((m1 - m_new) * WHT_LOG2E) : 0.0f;
            const float p = wht_ex2_approx((score - m_new) * WHT_LOG2E);
            l1 = l1 * alpha + p;
            #pragma unroll
            for (int j = 0; j < kVec; ++j) {
                const int d = lane + (j << 5);
                o1[j] = __fmaf_rn(p, __half2float(v_early[kv_off + d]), o1[j] * alpha);
            }
            m1 = m_new;
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Quantized Tail Attention over [n_early, attend_len)
    //          tail_mode == 0: FP8-E4M3 with per-(b,t,kvh) FP32 scale
    //          tail_mode == 1: NVFP4-E2M1x2 with per-16-elem UE4M3 scales
    // ------------------------------------------------------------------------
    const int tail_len_total = kv_len - n_early;
    const int tail_attend = (attend_len > n_early) ? (attend_len - n_early) : 0;
    float m2 = -INFINITY;
    float l2 = 0.0f;
    float o2[kVec];
    #pragma unroll
    for (int j = 0; j < kVec; ++j) o2[j] = 0.0f;

    if (tail_attend > 0 && k_tail_q != nullptr && v_tail_q != nullptr) {
        if (tail_mode == 0) {
            const float* k_sc = reinterpret_cast<const float*>(k_tail_scales);
            const float* v_sc = reinterpret_cast<const float*>(v_tail_scales);
            for (int t = 0; t < tail_attend; ++t) {
                const int kv_idx = n_early + t;
                if (is_streaming && kv_idx >= sink_end && kv_idx < win_start) {
                    const int jump = win_start - n_early;
                    if (jump >= tail_attend) break;
                    t = jump - 1;
                    continue;
                }
                const size_t head_idx = (static_cast<size_t>(b) * tail_len_total + t) * num_kv_heads + kvh;
                const size_t kv_off = head_idx * kHeadDim;
                const float ks = k_sc[head_idx];
                const float vs = v_sc[head_idx];

                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const int d = lane + (j << 5);
                    dot = __fmaf_rn(q_reg[j], es_dequant_fp8_elem(k_tail_q[kv_off + d], ks), dot);
                }
                const float score = es_warp_sum_f32(dot);
                const float m_new = fmaxf(m2, score);
                const float alpha = (l2 > 0.0f) ? wht_ex2_approx((m2 - m_new) * WHT_LOG2E) : 0.0f;
                const float p = wht_ex2_approx((score - m_new) * WHT_LOG2E);
                l2 = l2 * alpha + p;
                #pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const int d = lane + (j << 5);
                    o2[j] = __fmaf_rn(p, es_dequant_fp8_elem(v_tail_q[kv_off + d], vs), o2[j] * alpha);
                }
                m2 = m_new;
            }
        } else {
            const uint8_t* k_sc = reinterpret_cast<const uint8_t*>(k_tail_scales);
            const uint8_t* v_sc = reinterpret_cast<const uint8_t*>(v_tail_scales);
            const int num_sblocks = kHeadDim >> 4;
            for (int t = 0; t < tail_attend; ++t) {
                const int kv_idx = n_early + t;
                if (is_streaming && kv_idx >= sink_end && kv_idx < win_start) {
                    const int jump = win_start - n_early;
                    if (jump >= tail_attend) break;
                    t = jump - 1;
                    continue;
                }
                const size_t head_idx = (static_cast<size_t>(b) * tail_len_total + t) * num_kv_heads + kvh;
                const uint8_t* kp = k_tail_q + head_idx * (kHeadDim >> 1);
                const uint8_t* vp = v_tail_q + head_idx * (kHeadDim >> 1);
                const uint8_t* ksp = k_sc + head_idx * num_sblocks;
                const uint8_t* vsp = v_sc + head_idx * num_sblocks;

                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const int d = lane + (j << 5);
                    dot = __fmaf_rn(q_reg[j], es_dequant_nvfp4_elem(kp, ksp, d), dot);
                }
                const float score = es_warp_sum_f32(dot);
                const float m_new = fmaxf(m2, score);
                const float alpha = (l2 > 0.0f) ? wht_ex2_approx((m2 - m_new) * WHT_LOG2E) : 0.0f;
                const float p = wht_ex2_approx((score - m_new) * WHT_LOG2E);
                l2 = l2 * alpha + p;
                #pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const int d = lane + (j << 5);
                    o2[j] = __fmaf_rn(p, es_dequant_nvfp4_elem(vp, vsp, d), o2[j] * alpha);
                }
                m2 = m_new;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Exact Online-Softmax LSE Merge of Stage 1 and Stage 2
    // ------------------------------------------------------------------------
    const float m_merged = fmaxf(m1, m2);
    const float w1 = (l1 > 0.0f) ? wht_ex2_approx((m1 - m_merged) * WHT_LOG2E) : 0.0f;
    const float w2 = (l2 > 0.0f) ? wht_ex2_approx((m2 - m_merged) * WHT_LOG2E) : 0.0f;
    const float l_total = w1 * l1 + w2 * l2;
    const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;

    #pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const int d = lane + (j << 5);
        const float merged_val = (w1 * o1[j] + w2 * o2[j]) * inv_l;
        out[q_base + d] = __float2half_rn(merged_val);
    }

    if (out_lse != nullptr && lane == 0) {
        const size_t lse_idx = (static_cast<size_t>(b) * q_len + qi) * num_q_heads + qh;
        out_lse[lse_idx] = (l_total > 0.0f) ? (m_merged + logf(l_total)) : -INFINITY;
    }
}

} // namespace

// ============================================================================
// Pure C11 ABI Exports
// ============================================================================

extern "C" {

es_status_t es_wht_reg_shuffle_pow2_f16(
    const void* x_in,
    void* x_out,
    const float* mean_in,
    float* mean_out,
    int32_t num_rows,
    int32_t mean_rows,
    int32_t d_orig,
    int32_t d_pad,
    es_stream_t stream)
{
    if (d_orig <= 0 || d_pad < d_orig) return ES_ERR_INVALID_ARG;
    const bool is_pow2_le512 = (d_pad >= 32 && d_pad <= 512 && (d_pad & (d_pad - 1)) == 0);
    const bool is_block64 = (d_pad > 512 && (d_pad % 64) == 0);
    if (!is_pow2_le512 && !is_block64) return ES_ERR_INVALID_ARG;

    const int32_t w_block = is_pow2_le512 ? d_pad : 64;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (x_in != nullptr || x_out != nullptr) {
        if (!x_in || !x_out || num_rows <= 0) return ES_ERR_INVALID_ARG;
        es_status_t st = launch_wht_typed<half>(
            reinterpret_cast<const half*>(x_in),
            reinterpret_cast<half*>(x_out),
            num_rows, d_orig, d_pad, w_block, cu_stream);
        if (st != ES_OK) return st;
    }

    if (mean_in != nullptr || mean_out != nullptr) {
        if (!mean_in || !mean_out || mean_rows <= 0) return ES_ERR_INVALID_ARG;
        es_status_t st = launch_wht_typed<float>(
            mean_in, mean_out, mean_rows, d_orig, d_pad, w_block, cu_stream);
        if (st != ES_OK) return st;
    }

    return ES_OK;
}

es_status_t es_attn_hybrid_sink_fp16_tail_q_masked_f16(
    const void* q,
    const void* k_early,
    const void* v_early,
    const void* k_tail_q,
    const void* v_tail_q,
    const void* k_tail_scales,
    const void* v_tail_scales,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_early,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    int32_t tail_mode,
    const uint8_t* is_streaming_head,
    int32_t sink_len,
    int32_t window_len,
    es_stream_t stream)
{
    if (!q || !out) return ES_ERR_INVALID_ARG;
    if (bsz <= 0 || q_len <= 0 || kv_len <= 0 || n_early < 0 || n_early > kv_len) {
        return ES_ERR_INVALID_ARG;
    }
    if (sink_len < 0 || window_len < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (tail_mode != 0 && tail_mode != 1) return ES_ERR_INVALID_ARG;
    if (n_early > 0 && (!k_early || !v_early)) return ES_ERR_INVALID_ARG;
    if (kv_len > n_early && (!k_tail_q || !v_tail_q || !k_tail_scales || !v_tail_scales)) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int total_warps = bsz * q_len * num_q_heads;
    constexpr int kWarpsPerCta = 4;
    const int grid = (total_warps + kWarpsPerCta - 1) / kWarpsPerCta;
    const int threads = kWarpsPerCta * 32;

    switch (head_dim) {
        case 64:
            attn_hybrid_sink_fp16_tail_q_kernel<64><<<grid, threads, 0, cu_stream>>>(
                reinterpret_cast<const half*>(q),
                reinterpret_cast<const half*>(k_early),
                reinterpret_cast<const half*>(v_early),
                reinterpret_cast<const uint8_t*>(k_tail_q),
                reinterpret_cast<const uint8_t*>(v_tail_q),
                k_tail_scales, v_tail_scales,
                reinterpret_cast<half*>(out), out_lse,
                bsz, q_len, kv_len, n_early, num_q_heads, num_kv_heads,
                sm_scale, causal, q_offset, tail_mode,
                is_streaming_head, sink_len, window_len);
            break;
        case 128:
            attn_hybrid_sink_fp16_tail_q_kernel<128><<<grid, threads, 0, cu_stream>>>(
                reinterpret_cast<const half*>(q),
                reinterpret_cast<const half*>(k_early),
                reinterpret_cast<const half*>(v_early),
                reinterpret_cast<const uint8_t*>(k_tail_q),
                reinterpret_cast<const uint8_t*>(v_tail_q),
                k_tail_scales, v_tail_scales,
                reinterpret_cast<half*>(out), out_lse,
                bsz, q_len, kv_len, n_early, num_q_heads, num_kv_heads,
                sm_scale, causal, q_offset, tail_mode,
                is_streaming_head, sink_len, window_len);
            break;
        case 256:
            attn_hybrid_sink_fp16_tail_q_kernel<256><<<grid, threads, 0, cu_stream>>>(
                reinterpret_cast<const half*>(q),
                reinterpret_cast<const half*>(k_early),
                reinterpret_cast<const half*>(v_early),
                reinterpret_cast<const uint8_t*>(k_tail_q),
                reinterpret_cast<const uint8_t*>(v_tail_q),
                k_tail_scales, v_tail_scales,
                reinterpret_cast<half*>(out), out_lse,
                bsz, q_len, kv_len, n_early, num_q_heads, num_kv_heads,
                sm_scale, causal, q_offset, tail_mode,
                is_streaming_head, sink_len, window_len);
            break;
        default:
            return ES_ERR_UNSUPPORTED;
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_attn_hybrid_sink_fp16_tail_q_f16(
    const void* q,
    const void* k_early,
    const void* v_early,
    const void* k_tail_q,
    const void* v_tail_q,
    const void* k_tail_scales,
    const void* v_tail_scales,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_early,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    int32_t tail_mode,
    es_stream_t stream)
{
    return es_attn_hybrid_sink_fp16_tail_q_masked_f16(
        q, k_early, v_early, k_tail_q, v_tail_q, k_tail_scales, v_tail_scales,
        out, out_lse, bsz, q_len, kv_len, n_early, num_q_heads, num_kv_heads,
        head_dim, sm_scale, causal, q_offset, tail_mode,
        nullptr, n_early, kv_len, stream);
}

} // extern "C"
