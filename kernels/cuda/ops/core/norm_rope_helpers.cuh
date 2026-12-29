#pragma once

// Shared packing/reduction/RoPE helpers and internal RMSNorm/RoPE kernels.
// Included only by norm_rope.cu.

#include "es_kernels/ops.h"
#include "common/es_pdl.cuh"
#include <cooperative_groups.h>
#include "gemv/dense_nvfp4/gemv_common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace es_internal_norm_rope {

constexpr float ES_PI = 3.14159265358979323846f;
constexpr float ES_HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ uint4 pack_f8_to_u4(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7)
{
    half2 h0 = __floats2half2_rn(f0, f1);
    half2 h1 = __floats2half2_rn(f2, f3);
    half2 h2 = __floats2half2_rn(f4, f5);
    half2 h3 = __floats2half2_rn(f6, f7);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

__device__ __forceinline__ void unpack_u4_to_f8(
    uint4 v,
    float& f0, float& f1, float& f2, float& f3,
    float& f4, float& f5, float& f6, float& f7)
{
    float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    f0 = p0.x;
    f1 = p0.y;
    f2 = p1.x;
    f3 = p1.y;
    f4 = p2.x;
    f5 = p2.y;
    f6 = p3.x;
    f7 = p3.y;
}

__device__ __forceinline__ float norm_block_sum(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
    }
    if (lane == 0) {
        sh_warps[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, m);
        }
        if (lane == 0) {
            sh_warps[0] = t;
        }
    }
    __syncthreads();
    return sh_warps[0];
}

__device__ __forceinline__ void rope_cs_pair(
    int pair, int32_t pos, float neg_log2_base_over_half_rot,
    float yarn_scale, float yarn_attn_factor,
    float low_freq_dim, float high_freq_dim,
    float& c, float& s)
{
    float freq = exp2f(neg_log2_base_over_half_rot * (float)pair);
    float inv_freq = freq;
    if (yarn_scale > 1.0f) {
        float denom = fmaxf(high_freq_dim - low_freq_dim, 1e-5f);
        float gamma = fminf(fmaxf(((float)pair - low_freq_dim) / denom, 0.0f), 1.0f);
        inv_freq = gamma * (freq / yarn_scale) + (1.0f - gamma) * freq;
    }
    float angle = (float)pos * inv_freq;
    float sv;
    float cv;
    __sincosf(angle, &sv, &cv);
    c = cv * yarn_attn_factor;
    s = sv * yarn_attn_factor;
}

__global__ void rmsnorm_f16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ weight,
    half* __restrict__ residual,
    half* __restrict__ out,
    int32_t hidden_dim,
    float eps,
    int32_t add_residual,
    int32_t unit_offset)
{
    __shared__ float sh_warps[32];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t row_off = (int64_t)row * hidden_dim;
    const half* x_row = x + row_off;
    half* res_row = residual ? (residual + row_off) : nullptr;
    half* out_row = out + row_off;

    es_internal::es_pdl_wait();

    bool vec8_ok = ((hidden_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) &&
                   (!weight || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u)) &&
                   (!add_residual || !res_row || ((reinterpret_cast<uintptr_t>(res_row) & 15u) == 0u));

    float sq_sum = 0.0f;
    if (vec8_ok) {
        constexpr int MAX_REG_VECS = 4;
        int vecs = hidden_dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        uint4* r4 = reinterpret_cast<uint4*>(res_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        uint4* o4 = reinterpret_cast<uint4*>(out_row);

        if (vecs <= MAX_REG_VECS * (int)blockDim.x) {
            uint4 reg_v[MAX_REG_VECS];
            #pragma unroll
            for (int k = 0; k < MAX_REG_VECS; ++k) {
                int v = tid + k * (int)blockDim.x;
                if (v < vecs) {
                    float x0, x1, x2, x3, x4v, x5, x6, x7;
                    uint4 xv = x4[v];
                    unpack_u4_to_f8(xv, x0, x1, x2, x3, x4v, x5, x6, x7);
                    if (add_residual && r4) {
                        float r0, r1, r2, r3, r4v, r5, r6, r7;
                        unpack_u4_to_f8(r4[v], r0, r1, r2, r3, r4v, r5, r6, r7);
                        x0 += r0;
                        x1 += r1;
                        x2 += r2;
                        x3 += r3;
                        x4v += r4v;
                        x5 += r5;
                        x6 += r6;
                        x7 += r7;
                        xv = pack_f8_to_u4(x0, x1, x2, x3, x4v, x5, x6, x7);
                        r4[v] = xv;
                        unpack_u4_to_f8(xv, x0, x1, x2, x3, x4v, x5, x6, x7);
                    }
                    reg_v[k] = xv;
                    sq_sum += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 +
                              x4v * x4v + x5 * x5 + x6 * x6 + x7 * x7;
                }
            }
            float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
            float inv_rms = rsqrtf(total_sq / (float)hidden_dim + eps);
            float bias = unit_offset ? 1.0f : 0.0f;

            #pragma unroll
            for (int k = 0; k < MAX_REG_VECS; ++k) {
                int v = tid + k * (int)blockDim.x;
                if (v < vecs) {
                    float s0, s1, s2, s3, s4, s5, s6, s7;
                    unpack_u4_to_f8(reg_v[k], s0, s1, s2, s3, s4, s5, s6, s7);
                    if (w4) {
                        float w0, w1, w2, w3, w4v, w5, w6, w7;
                        unpack_u4_to_f8(w4[v], w0, w1, w2, w3, w4v, w5, w6, w7);
                        o4[v] = pack_f8_to_u4(
                            s0 * inv_rms * (w0 + bias), s1 * inv_rms * (w1 + bias),
                            s2 * inv_rms * (w2 + bias), s3 * inv_rms * (w3 + bias),
                            s4 * inv_rms * (w4v + bias), s5 * inv_rms * (w5 + bias),
                            s6 * inv_rms * (w6 + bias), s7 * inv_rms * (w7 + bias));
                    } else {
                        o4[v] = pack_f8_to_u4(
                            s0 * inv_rms, s1 * inv_rms, s2 * inv_rms, s3 * inv_rms,
                            s4 * inv_rms, s5 * inv_rms, s6 * inv_rms, s7 * inv_rms);
                    }
                }
            }
        } else {
            if (add_residual && r4) {
                for (int v = tid; v < vecs; v += blockDim.x) {
                    float x0, x1, x2, x3, x4v, x5, x6, x7;
                    float r0, r1, r2, r3, r4v, r5, r6, r7;
                    unpack_u4_to_f8(x4[v], x0, x1, x2, x3, x4v, x5, x6, x7);
                    unpack_u4_to_f8(r4[v], r0, r1, r2, r3, r4v, r5, r6, r7);
                    x0 += r0;
                    x1 += r1;
                    x2 += r2;
                    x3 += r3;
                    x4v += r4v;
                    x5 += r5;
                    x6 += r6;
                    x7 += r7;
                    uint4 xv = pack_f8_to_u4(x0, x1, x2, x3, x4v, x5, x6, x7);
                    r4[v] = xv;
                    unpack_u4_to_f8(xv, x0, x1, x2, x3, x4v, x5, x6, x7);
                    sq_sum += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 +
                              x4v * x4v + x5 * x5 + x6 * x6 + x7 * x7;
                }
            } else {
                for (int v = tid; v < vecs; v += blockDim.x) {
                    float x0, x1, x2, x3, x4v, x5, x6, x7;
                    unpack_u4_to_f8(x4[v], x0, x1, x2, x3, x4v, x5, x6, x7);
                    sq_sum += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 +
                              x4v * x4v + x5 * x5 + x6 * x6 + x7 * x7;
                }
            }

            float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
            float inv_rms = rsqrtf(total_sq / (float)hidden_dim + eps);
            float bias = unit_offset ? 1.0f : 0.0f;

            const uint4* src4 = (add_residual && r4) ? reinterpret_cast<const uint4*>(r4) : x4;
            for (int v = tid; v < vecs; v += blockDim.x) {
                float s0, s1, s2, s3, s4, s5, s6, s7;
                unpack_u4_to_f8(src4[v], s0, s1, s2, s3, s4, s5, s6, s7);
                if (w4) {
                    float w0, w1, w2, w3, w4v, w5, w6, w7;
                    unpack_u4_to_f8(w4[v], w0, w1, w2, w3, w4v, w5, w6, w7);
                    o4[v] = pack_f8_to_u4(
                        s0 * inv_rms * (w0 + bias), s1 * inv_rms * (w1 + bias),
                        s2 * inv_rms * (w2 + bias), s3 * inv_rms * (w3 + bias),
                        s4 * inv_rms * (w4v + bias), s5 * inv_rms * (w5 + bias),
                        s6 * inv_rms * (w6 + bias), s7 * inv_rms * (w7 + bias));
                } else {
                    o4[v] = pack_f8_to_u4(
                        s0 * inv_rms, s1 * inv_rms, s2 * inv_rms, s3 * inv_rms,
                        s4 * inv_rms, s5 * inv_rms, s6 * inv_rms, s7 * inv_rms);
                }
            }
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    if (add_residual && res_row) {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float v = __half2float(x_row[d]) + __half2float(res_row[d]);
            half vh = __float2half(v);
            res_row[d] = vh;
            float vr = __half2float(vh);
            sq_sum += vr * vr;
        }
    } else {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float v = __half2float(x_row[d]);
            sq_sum += v * v;
        }
    }

    float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_sq / (float)hidden_dim + eps);
    float bias = unit_offset ? 1.0f : 0.0f;

    const half* src = (add_residual && res_row) ? res_row : x_row;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float v = __half2float(src[d]);
        float w = weight ? (__half2float(weight[d]) + bias) : 1.0f;
        out_row[d] = __float2half(v * inv_rms * w);
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void rope_yarn_f16_vec8_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const int32_t* __restrict__ d_positions,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float neg_log2_base_over_half_rot,
    float yarn_scale,
    float yarn_attn_factor,
    float low_freq_dim,
    float high_freq_dim,
    int32_t heads_per_cta)
{
    es_internal::es_pdl_wait();

    const int row = (int)blockIdx.x;
    const int h_start = (int)blockIdx.y * heads_per_cta;
    const int max_heads = (num_q_heads > num_kv_heads) ? num_q_heads : num_kv_heads;
    const int h_end = (h_start + heads_per_cta < max_heads) ? (h_start + heads_per_cta) : max_heads;
    const int pair = (int)threadIdx.x;
    const int half_rot = rotary_dim >> 1;

    if (pair < half_rot) {
        const int32_t pos = d_positions ? d_positions[row] : row;
        float c;
        float s;
        rope_cs_pair(pair, pos, neg_log2_base_over_half_rot,
                     yarn_scale, yarn_attn_factor, low_freq_dim, high_freq_dim, c, s);

        const int q_end = (h_end < num_q_heads) ? h_end : num_q_heads;
        for (int h = h_start; h < q_end; ++h) {
            half* qh = q + ((int64_t)row * num_q_heads + h) * head_dim;
            float q0 = __half2float(qh[pair]);
            float q1 = __half2float(qh[pair + half_rot]);
            qh[pair] = __float2half_rn(q0 * c - q1 * s);
            qh[pair + half_rot] = __float2half_rn(q1 * c + q0 * s);
        }

        if (k) {
            const int k_end = (h_end < num_kv_heads) ? h_end : num_kv_heads;
            for (int h = h_start; h < k_end; ++h) {
                half* kh = k + ((int64_t)row * num_kv_heads + h) * head_dim;
                float k0 = __half2float(kh[pair]);
                float k1 = __half2float(kh[pair + half_rot]);
                kh[pair] = __float2half_rn(k0 * c - k1 * s);
                kh[pair + half_rot] = __float2half_rn(k1 * c + k0 * s);
            }
        }
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void rmsnorm_per_head_f16_kernel(
    half* __restrict__ x,
    const half* __restrict__ weight,
    int32_t head_dim,
    float eps,
    int32_t unit_offset)
{
    __shared__ float sh_warps[32];
    int64_t slice_idx = (int64_t)blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    half* row_ptr = x + slice_idx * head_dim;

    es_internal::es_pdl_wait();

    bool vec8_ok = ((head_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) &&
                   (!weight || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u));

    float sq_sum = 0.0f;
    if (vec8_ok) {
        int vecs = head_dim >> 3;
        uint4* r4 = reinterpret_cast<uint4*>(row_ptr);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight);
        if (vecs <= (int)blockDim.x) {
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
            float x4v = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f;
            if (tid < vecs) {
                unpack_u4_to_f8(r4[tid], x0, x1, x2, x3, x4v, x5, x6, x7);
                sq_sum = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 +
                         x4v * x4v + x5 * x5 + x6 * x6 + x7 * x7;
            }
            float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
            float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);
            float bias = unit_offset ? 1.0f : 0.0f;
            if (tid < vecs) {
                if (w4) {
                    float w0, w1, w2, w3, w4v, w5, w6, w7;
                    unpack_u4_to_f8(w4[tid], w0, w1, w2, w3, w4v, w5, w6, w7);
                    r4[tid] = pack_f8_to_u4(
                        x0 * inv_rms * (w0 + bias), x1 * inv_rms * (w1 + bias),
                        x2 * inv_rms * (w2 + bias), x3 * inv_rms * (w3 + bias),
                        x4v * inv_rms * (w4v + bias), x5 * inv_rms * (w5 + bias),
                        x6 * inv_rms * (w6 + bias), x7 * inv_rms * (w7 + bias));
                } else {
                    r4[tid] = pack_f8_to_u4(
                        x0 * inv_rms, x1 * inv_rms, x2 * inv_rms, x3 * inv_rms,
                        x4v * inv_rms, x5 * inv_rms, x6 * inv_rms, x7 * inv_rms);
                }
            }
        } else {
            for (int v = tid; v < vecs; v += blockDim.x) {
                float x0, x1, x2, x3, x4v, x5, x6, x7;
                unpack_u4_to_f8(r4[v], x0, x1, x2, x3, x4v, x5, x6, x7);
                sq_sum += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 +
                          x4v * x4v + x5 * x5 + x6 * x6 + x7 * x7;
            }
            float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
            float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);
            float bias = unit_offset ? 1.0f : 0.0f;
            for (int v = tid; v < vecs; v += blockDim.x) {
                float x0, x1, x2, x3, x4v, x5, x6, x7;
                unpack_u4_to_f8(r4[v], x0, x1, x2, x3, x4v, x5, x6, x7);
                if (w4) {
                    float w0, w1, w2, w3, w4v, w5, w6, w7;
                    unpack_u4_to_f8(w4[v], w0, w1, w2, w3, w4v, w5, w6, w7);
                    r4[v] = pack_f8_to_u4(
                        x0 * inv_rms * (w0 + bias), x1 * inv_rms * (w1 + bias),
                        x2 * inv_rms * (w2 + bias), x3 * inv_rms * (w3 + bias),
                        x4v * inv_rms * (w4v + bias), x5 * inv_rms * (w5 + bias),
                        x6 * inv_rms * (w6 + bias), x7 * inv_rms * (w7 + bias));
                } else {
                    r4[v] = pack_f8_to_u4(
                        x0 * inv_rms, x1 * inv_rms, x2 * inv_rms, x3 * inv_rms,
                        x4v * inv_rms, x5 * inv_rms, x6 * inv_rms, x7 * inv_rms);
                }
            }
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float v = __half2float(row_ptr[d]);
        sq_sum += v * v;
    }

    float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);
    float bias = unit_offset ? 1.0f : 0.0f;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float v = __half2float(row_ptr[d]);
        float w = weight ? (__half2float(weight[d]) + bias) : 1.0f;
        row_ptr[d] = __float2half_rn(v * inv_rms * w);
    }
    es_internal::es_pdl_trigger_block();
}

// Grouped RMSNorm reading FP32 streams [rows_total, group_dim] laid out as
// [row][group] and writing FP16. Slice s belongs to group s % num_groups,
// selecting weight[g * group_dim + d].
__global__ void rmsnorm_grouped_f32_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__ weight,
    half* __restrict__ out,
    int32_t group_dim,
    int32_t num_groups,
    float eps,
    int32_t unit_offset)
{
    __shared__ float sh_warps[32];
    int64_t slice_idx = (int64_t)blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    const float* row_ptr = x + slice_idx * (int64_t)group_dim;
    half* out_ptr = out + slice_idx * (int64_t)group_dim;
    const half* w_ptr = weight ? (weight + (slice_idx % num_groups) * (int64_t)group_dim) : nullptr;

    es_internal::es_pdl_wait();

    bool vec8_ok = ((group_dim & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u) &&
                   (!w_ptr || ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u));

    float sq_sum = 0.0f;
    if (vec8_ok) {
        int vecs = group_dim >> 3;
        const float4* x4 = reinterpret_cast<const float4*>(row_ptr);
        for (int v = tid; v < vecs; v += blockDim.x) {
            float4 a = x4[2 * v];
            float4 b = x4[2 * v + 1];
            sq_sum += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w +
                      b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
        float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
        float inv_rms = rsqrtf(total_sq / (float)group_dim + eps);
        float bias = unit_offset ? 1.0f : 0.0f;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_ptr);
        uint4* o4 = reinterpret_cast<uint4*>(out_ptr);
        for (int v = tid; v < vecs; v += blockDim.x) {
            float4 a = x4[2 * v];
            float4 b = x4[2 * v + 1];
            if (w4) {
                float w0, w1, w2, w3, w4v, w5, w6, w7;
                unpack_u4_to_f8(w4[v], w0, w1, w2, w3, w4v, w5, w6, w7);
                o4[v] = pack_f8_to_u4(
                    a.x * inv_rms * (w0 + bias), a.y * inv_rms * (w1 + bias),
                    a.z * inv_rms * (w2 + bias), a.w * inv_rms * (w3 + bias),
                    b.x * inv_rms * (w4v + bias), b.y * inv_rms * (w5 + bias),
                    b.z * inv_rms * (w6 + bias), b.w * inv_rms * (w7 + bias));
            } else {
                o4[v] = pack_f8_to_u4(
                    a.x * inv_rms, a.y * inv_rms, a.z * inv_rms, a.w * inv_rms,
                    b.x * inv_rms, b.y * inv_rms, b.z * inv_rms, b.w * inv_rms);
            }
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    for (int d = tid; d < group_dim; d += blockDim.x) {
        float v = row_ptr[d];
        sq_sum += v * v;
    }

    float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_sq / (float)group_dim + eps);
    float bias = unit_offset ? 1.0f : 0.0f;

    for (int d = tid; d < group_dim; d += blockDim.x) {
        float v = row_ptr[d];
        float w = w_ptr ? (__half2float(w_ptr[d]) + bias) : 1.0f;
        out_ptr[d] = __float2half_rn(v * inv_rms * w);
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void rope_mrope_3d_f16_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rot_dim,
    int32_t sec_h,
    int32_t sec_w,
    float neg_log2_base_over_half_rot,
    float yarn_scale,
    float yarn_attn_factor,
    float low_freq_dim,
    float high_freq_dim,
    int32_t heads_per_cta)
{
    es_internal::es_pdl_wait();

    const int tok = (int)blockIdx.x;
    const int h_start = (int)blockIdx.y * heads_per_cta;
    const int max_heads = (n_q_heads > n_kv_heads) ? n_q_heads : n_kv_heads;
    const int h_end = (h_start + heads_per_cta < max_heads) ? (h_start + heads_per_cta) : max_heads;
    const int d = (int)threadIdx.x;
    const int half_rot = rot_dim >> 1;

    if (d < half_rot) {
        int32_t p;
        if ((d % 3) == 1 && d < 3 * sec_h) {
            p = pos_h[tok];
        } else if ((d % 3) == 2 && d < 3 * sec_w) {
            p = pos_w[tok];
        } else {
            p = pos_t[tok];
        }
        float c;
        float s;
        rope_cs_pair(d, p, neg_log2_base_over_half_rot,
                     yarn_scale, yarn_attn_factor, low_freq_dim, high_freq_dim, c, s);

        const int q_end = (h_end < n_q_heads) ? h_end : n_q_heads;
        for (int h = h_start; h < q_end; ++h) {
            half* qh = q + ((int64_t)tok * n_q_heads + h) * head_dim;
            float q0 = __half2float(qh[d]);
            float q1 = __half2float(qh[d + half_rot]);
            qh[d] = __float2half_rn(q0 * c - q1 * s);
            qh[d + half_rot] = __float2half_rn(q1 * c + q0 * s);
        }

        if (k) {
            const int k_end = (h_end < n_kv_heads) ? h_end : n_kv_heads;
            for (int h = h_start; h < k_end; ++h) {
                half* kh = k + ((int64_t)tok * n_kv_heads + h) * head_dim;
                float k0 = __half2float(kh[d]);
                float k1 = __half2float(kh[d + half_rot]);
                kh[d] = __float2half_rn(k0 * c - k1 * s);
                kh[d + half_rot] = __float2half_rn(k1 * c + k0 * s);
            }
        }
    }
    es_internal::es_pdl_trigger_block();
}

// 4-CTA Thread-Block Cluster DSMEM RMSNorm + Residual Mix
// Splits hidden_dim across 4 CTAs in a cluster, exchanges local sum-of-squares
// via mapa.shared::cluster (cluster.map_shared_rank), and writes normalized mix.
__global__ void cluster_rmsnorm_mix_f16_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ residual_f16,
    const half* __restrict__ weight_f16,
    half* __restrict__ out_f16,
    int32_t hidden_dim,
    float eps)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const unsigned int rank = cluster.block_rank();
    const unsigned int cluster_sz = cluster.num_blocks();
#else
    const unsigned int rank = 0u;
    const unsigned int cluster_sz = 1u;
#endif

    __shared__ float sh_warp_ss[8];
    __shared__ float sh_cta_ss;

    const int row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5;

    const int chunk = (hidden_dim + (int)cluster_sz - 1) / (int)cluster_sz;
    const int c_begin = (int)rank * chunk;
    const int c_end = (c_begin + chunk < hidden_dim) ? (c_begin + chunk) : hidden_dim;

    const half* x = x_f16 + (int64_t)row * hidden_dim;
    const half* res = residual_f16 ? (residual_f16 + (int64_t)row * hidden_dim) : nullptr;
    half* out = out_f16 + (int64_t)row * hidden_dim;

    float ss = 0.0f;
    for (int i = c_begin + tid; i < c_end; i += (int)blockDim.x) {
        float v = __half2float(x[i]) + (res ? __half2float(res[i]) : 0.0f);
        ss += v * v;
    }

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    }
    if (lane == 0) {
        sh_warp_ss[warp] = ss;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            total += sh_warp_ss[w];
        }
        sh_cta_ss = total;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cluster.sync();
    float global_ss = 0.0f;
    for (unsigned int peer = 0; peer < cluster_sz; ++peer) {
        const float* peer_ss = cluster.map_shared_rank(&sh_cta_ss, peer);
        global_ss += *peer_ss;
    }
#else
    __syncthreads();
    float global_ss = sh_cta_ss;
#endif

    const float inv_rms = rsqrtf(global_ss / (float)hidden_dim + eps);

    for (int i = c_begin + tid; i < c_end; i += (int)blockDim.x) {
        float v = __half2float(x[i]) + (res ? __half2float(res[i]) : 0.0f);
        float w = weight_f16 ? __half2float(weight_f16[i]) : 1.0f;
        out[i] = __float2half_rn(v * inv_rms * w);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cluster.sync();
#endif
}

}  // namespace es_internal_norm_rope
