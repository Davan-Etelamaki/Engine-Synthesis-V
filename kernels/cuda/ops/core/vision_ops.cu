#include "es_kernels/ops.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float vision_block_sum(float val, float* sh_warps, int num_warps) {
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

__global__ void vision_layernorm_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ src,
    const half* __restrict__ w,
    const half* __restrict__ b,
    int dim,
    float eps)
{
    __shared__ float sh_warps[32];
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int num_warps = ((int)blockDim.x + 31) >> 5;
    const half* s_row = src + (int64_t)row * dim;
    half* d_row = dst + (int64_t)row * dim;

    float sum = 0.0f;
    for (int d = tid; d < dim; d += (int)blockDim.x) {
        sum += __half2float(s_row[d]);
    }
    float mean = vision_block_sum(sum, sh_warps, num_warps) / (float)dim;

    float var_sum = 0.0f;
    for (int d = tid; d < dim; d += (int)blockDim.x) {
        float diff = __half2float(s_row[d]) - mean;
        var_sum += diff * diff;
    }
    float var = vision_block_sum(var_sum, sh_warps, num_warps) / (float)dim;
    float inv_std = rsqrtf(var + eps);

    for (int d = tid; d < dim; d += (int)blockDim.x) {
        float x = __half2float(s_row[d]);
        float norm = (x - mean) * inv_std;
        float wv = w ? __half2float(w[d]) : 1.0f;
        float bv = b ? __half2float(b[d]) : 0.0f;
        d_row[d] = __float2half_rn(norm * wv + bv);
    }
}

__global__ void vision_add_bias_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ bias,
    int64_t total,
    int dim)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int col = (int)(idx % (int64_t)dim);
        float v = __half2float(dst[idx]) + __half2float(bias[col]);
        dst[idx] = __float2half_rn(v);
    }
}

__global__ void vision_add_residual_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ add,
    int64_t n)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __half2float(dst[idx]) + __half2float(add[idx]);
        dst[idx] = __float2half_rn(v);
    }
}

__global__ void vision_gelu_tanh_f16_kernel(
    half* dst,
    const half* src,
    int64_t n)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = __half2float(src[idx]);
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        float y = 0.5f * x * (1.0f + tanhf(inner));
        dst[idx] = __float2half_rn(y);
    }
}

__global__ void vision_rope_2d_f16_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const float* __restrict__ inv_freq,
    int seq_len,
    int num_heads,
    int head_dim)
{
    int half_d = head_dim >> 1;
    int64_t total_pairs = (int64_t)seq_len * num_heads * half_d;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }
    int j = (int)(idx % half_d);
    int64_t sh = idx / half_d;
    int h = (int)(sh % num_heads);
    int s = (int)(sh / num_heads);

    float theta = inv_freq[(int64_t)s * half_d + j];
    float sv, cv;
    __sincosf(theta, &sv, &cv);

    int64_t base = ((int64_t)s * num_heads + h) * head_dim;
    if (q) {
        float q0 = __half2float(q[base + j]);
        float q1 = __half2float(q[base + j + half_d]);
        q[base + j] = __float2half_rn(q0 * cv - q1 * sv);
        q[base + j + half_d] = __float2half_rn(q1 * cv + q0 * sv);
    }
    if (k) {
        float k0 = __half2float(k[base + j]);
        float k1 = __half2float(k[base + j + half_d]);
        k[base + j] = __float2half_rn(k0 * cv - k1 * sv);
        k[base + j + half_d] = __float2half_rn(k1 * cv + k0 * sv);
    }
}

// Bidirectional multi-head SDPA with tiled K/V in shared memory and FP32 online softmax.
// Layout: [seq_len, num_heads, head_dim], head_dim <= 128.
// Tensor Core path (mma.sync.aligned.m16n8k16) for head_dim in {80, 128};
// scalar fallback for arbitrary head_dim.
constexpr int SDPA_WARPS = 4;
constexpr int SDPA_BK = 32;
constexpr int SDPA_MAX_D = 128;

constexpr int SDPA_TC_WARPS = 4;
constexpr int SDPA_TC_BM = 64;
constexpr int SDPA_TC_BN = 32;

__device__ __forceinline__ uint32_t vision_pack_f16x2(half a, half b) {
    uint32_t lo = (uint32_t)__half_as_ushort(a);
    uint32_t hi = (uint32_t)__half_as_ushort(b);
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t vision_pack_f32_to_f16x2(float a, float b) {
    return vision_pack_f16x2(__float2half_rn(a), __float2half_rn(b));
}

__device__ __forceinline__ void vision_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0; (void)b1;
#endif
}

template <int HEAD_DIM>
__global__ void vision_sdpa_tc_f16_kernel(
    half* __restrict__ out,
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    int seq_len,
    int num_heads,
    float scale)
{
    constexpr int SH_STRIDE = HEAD_DIM + 8;
    constexpr int NUM_D_TILES = HEAD_DIM / 8;

    __shared__ half sh_q[SDPA_TC_BM][SH_STRIDE];
    __shared__ half sh_k[SDPA_TC_BN][SH_STRIDE];
    __shared__ half sh_v[SDPA_TC_BN][SH_STRIDE];

    const int h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int block_q_base = (int)blockIdx.x * SDPA_TC_BM;
    const int warp_q_off = warp_id * 16;
    const int warp_q_base = block_q_base + warp_q_off;
    const int64_t stride_s = (int64_t)num_heads * HEAD_DIM;
    const int64_t head_off = (int64_t)h * HEAD_DIM;
    const half h_zero = __float2half_rn(0.0f);

    // Load Q tile [SDPA_TC_BM, HEAD_DIM] into shared memory once per block.
    constexpr int total_q_elems = SDPA_TC_BM * HEAD_DIM;
    for (int idx = tid; idx < total_q_elems; idx += SDPA_TC_WARPS * 32) {
        int r = idx / HEAD_DIM;
        int d = idx - r * HEAD_DIM;
        int q_row = block_q_base + r;
        sh_q[r][d] = (q_row < seq_len)
            ? q[(int64_t)q_row * stride_s + head_off + d]
            : h_zero;
    }
    __syncthreads();

    float acc[NUM_D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < NUM_D_TILES; ++dt) {
        acc[dt][0] = 0.0f;
        acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f;
        acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    constexpr int total_kv_elems = SDPA_TC_BN * HEAD_DIM;
    for (int k_start = 0; k_start < seq_len; k_start += SDPA_TC_BN) {
        for (int idx = tid; idx < total_kv_elems; idx += SDPA_TC_WARPS * 32) {
            int r = idx / HEAD_DIM;
            int d = idx - r * HEAD_DIM;
            int k_row = k_start + r;
            if (k_row < seq_len) {
                int64_t kv_off = (int64_t)k_row * stride_s + head_off + d;
                sh_k[r][d] = k[kv_off];
                sh_v[r][d] = v[kv_off];
            } else {
                sh_k[r][d] = h_zero;
                sh_v[r][d] = h_zero;
            }
        }
        __syncthreads();

        if (warp_q_base < seq_len) {
            #pragma unroll
            for (int kb = 0; kb < SDPA_TC_BN; kb += 16) {
                int k_sub = k_start + kb;
                if (k_sub >= seq_len) {
                    break;
                }

                float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;

                #pragma unroll
                for (int kd = 0; kd < HEAD_DIM; kd += 16) {
                    const int c0 = kd + 2 * tid_in_group;
                    const int c8 = c0 + 8;
                    uint32_t qa0 = vision_pack_f16x2(sh_q[warp_q_off + group_id][c0],
                                                     sh_q[warp_q_off + group_id][c0 + 1]);
                    uint32_t qa1 = vision_pack_f16x2(sh_q[warp_q_off + group_id + 8][c0],
                                                     sh_q[warp_q_off + group_id + 8][c0 + 1]);
                    uint32_t qa2 = vision_pack_f16x2(sh_q[warp_q_off + group_id][c8],
                                                     sh_q[warp_q_off + group_id][c8 + 1]);
                    uint32_t qa3 = vision_pack_f16x2(sh_q[warp_q_off + group_id + 8][c8],
                                                     sh_q[warp_q_off + group_id + 8][c8 + 1]);

                    uint32_t kb0_0 = vision_pack_f16x2(sh_k[kb + group_id][c0],
                                                       sh_k[kb + group_id][c0 + 1]);
                    uint32_t kb0_1 = vision_pack_f16x2(sh_k[kb + group_id][c8],
                                                       sh_k[kb + group_id][c8 + 1]);
                    vision_mma_m16n8k16_f32_f16(s0_0, s0_1, s0_2, s0_3,
                                                qa0, qa1, qa2, qa3, kb0_0, kb0_1);

                    uint32_t kb1_0 = vision_pack_f16x2(sh_k[kb + 8 + group_id][c0],
                                                       sh_k[kb + 8 + group_id][c0 + 1]);
                    uint32_t kb1_1 = vision_pack_f16x2(sh_k[kb + 8 + group_id][c8],
                                                       sh_k[kb + 8 + group_id][c8 + 1]);
                    vision_mma_m16n8k16_f32_f16(s1_0, s1_1, s1_2, s1_3,
                                                qa0, qa1, qa2, qa3, kb1_0, kb1_1);
                }

                // Scale and mask out-of-bounds key positions.
                const int col0 = k_sub + 2 * tid_in_group;
                const int col1 = col0 + 1;
                const int col2 = col0 + 8;
                const int col3 = col0 + 9;
                s0_0 = (col0 < seq_len) ? (s0_0 * scale) : -1e30f;
                s0_1 = (col1 < seq_len) ? (s0_1 * scale) : -1e30f;
                s0_2 = (col0 < seq_len) ? (s0_2 * scale) : -1e30f;
                s0_3 = (col1 < seq_len) ? (s0_3 * scale) : -1e30f;
                s1_0 = (col2 < seq_len) ? (s1_0 * scale) : -1e30f;
                s1_1 = (col3 < seq_len) ? (s1_1 * scale) : -1e30f;
                s1_2 = (col2 < seq_len) ? (s1_2 * scale) : -1e30f;
                s1_3 = (col3 < seq_len) ? (s1_3 * scale) : -1e30f;

                // Online softmax over the 4 lanes sharing each query row (group_id and group_id + 8).
                float rm0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
                float new_m0 = fmaxf(m0, rm0);
                float alpha0 = expf(m0 - new_m0);

                float rm1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));
                float new_m1 = fmaxf(m1, rm1);
                float alpha1 = expf(m1 - new_m1);

                float p0_0 = expf(s0_0 - new_m0);
                float p0_1 = expf(s0_1 - new_m0);
                float p0_2 = expf(s1_0 - new_m0);
                float p0_3 = expf(s1_1 - new_m0);

                float p1_0 = expf(s0_2 - new_m1);
                float p1_1 = expf(s0_3 - new_m1);
                float p1_2 = expf(s1_2 - new_m1);
                float p1_3 = expf(s1_3 - new_m1);

                float sum0 = p0_0 + p0_1 + p0_2 + p0_3;
                sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
                sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
                l0 = l0 * alpha0 + sum0;
                m0 = new_m0;

                float sum1 = p1_0 + p1_1 + p1_2 + p1_3;
                sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
                sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
                l1 = l1 * alpha1 + sum1;
                m1 = new_m1;

                uint32_t pa0 = vision_pack_f32_to_f16x2(p0_0, p0_1);
                uint32_t pa1 = vision_pack_f32_to_f16x2(p1_0, p1_1);
                uint32_t pa2 = vision_pack_f32_to_f16x2(p0_2, p0_3);
                uint32_t pa3 = vision_pack_f32_to_f16x2(p1_2, p1_3);

                const int vr0 = kb + 2 * tid_in_group;
                const int vr8 = vr0 + 8;

                #pragma unroll
                for (int dt = 0; dt < NUM_D_TILES; ++dt) {
                    acc[dt][0] *= alpha0;
                    acc[dt][1] *= alpha0;
                    acc[dt][2] *= alpha1;
                    acc[dt][3] *= alpha1;

                    const int d_col = dt * 8 + group_id;
                    uint32_t vb0 = vision_pack_f16x2(sh_v[vr0][d_col], sh_v[vr0 + 1][d_col]);
                    uint32_t vb1 = vision_pack_f16x2(sh_v[vr8][d_col], sh_v[vr8 + 1][d_col]);
                    vision_mma_m16n8k16_f32_f16(
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                        pa0, pa1, pa2, pa3, vb0, vb1);
                }
            }
        }
        __syncthreads();
    }

    const int q_row0 = warp_q_base + group_id;
    const int q_row1 = warp_q_base + group_id + 8;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (q_row0 < seq_len) {
        half* o_ptr0 = out + (int64_t)q_row0 * stride_s + head_off;
        #pragma unroll
        for (int dt = 0; dt < NUM_D_TILES; ++dt) {
            int col = dt * 8 + 2 * tid_in_group;
            o_ptr0[col] = __float2half_rn(acc[dt][0] * inv_l0);
            o_ptr0[col + 1] = __float2half_rn(acc[dt][1] * inv_l0);
        }
    }
    if (q_row1 < seq_len) {
        half* o_ptr1 = out + (int64_t)q_row1 * stride_s + head_off;
        #pragma unroll
        for (int dt = 0; dt < NUM_D_TILES; ++dt) {
            int col = dt * 8 + 2 * tid_in_group;
            o_ptr1[col] = __float2half_rn(acc[dt][2] * inv_l1);
            o_ptr1[col + 1] = __float2half_rn(acc[dt][3] * inv_l1);
        }
    }
}

__global__ void vision_sdpa_f16_kernel(
    half* __restrict__ out,
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    int seq_len,
    int num_heads,
    int head_dim,
    float scale)
{
    __shared__ half sh_k[SDPA_BK][SDPA_MAX_D];
    __shared__ half sh_v[SDPA_BK][SDPA_MAX_D];

    int h = (int)blockIdx.y;
    int warp_id = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int qi = (int)blockIdx.x * SDPA_WARPS + warp_id;
    int64_t stride_s = (int64_t)num_heads * head_dim;
    int64_t head_off = (int64_t)h * head_dim;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (qi < seq_len) {
        const half* q_ptr = q + (int64_t)qi * stride_s + head_off;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < head_dim) {
                q_reg[r] = __half2float(q_ptr[d]);
            }
        }
    }

    float m_val = -1e30f;
    float l_sum = 0.0f;

    int tid = (int)threadIdx.x;
    for (int k_start = 0; k_start < seq_len; k_start += SDPA_BK) {
        int tile_len = seq_len - k_start;
        if (tile_len > SDPA_BK) {
            tile_len = SDPA_BK;
        }
        int total_load = tile_len * head_dim;
        for (int idx = tid; idx < total_load; idx += SDPA_WARPS * 32) {
            int tk = idx / head_dim;
            int d = idx - tk * head_dim;
            int64_t kv_off = (int64_t)(k_start + tk) * stride_s + head_off + d;
            sh_k[tk][d] = k[kv_off];
            sh_v[tk][d] = v[kv_off];
        }
        __syncthreads();

        if (qi < seq_len) {
            for (int tk = 0; tk < tile_len; ++tk) {
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) {
                        dot += q_reg[r] * __half2float(sh_k[tk][d]);
                    }
                }
                for (int m = 16; m > 0; m >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
                }
                float score = dot * scale;
                float new_m = fmaxf(m_val, score);
                float alpha = expf(m_val - new_m);
                float p = expf(score - new_m);
                l_sum = l_sum * alpha + p;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) {
                        acc[r] = acc[r] * alpha + p * __half2float(sh_v[tk][d]);
                    }
                }
                m_val = new_m;
            }
        }
        __syncthreads();
    }

    if (qi < seq_len) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        half* o_ptr = out + (int64_t)qi * stride_s + head_off;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < head_dim) {
                o_ptr[d] = __float2half_rn(acc[r] * inv_l);
            }
        }
    }
}

__global__ void vision_transpose_merge_f16_kernel(
    const half* __restrict__ src,
    half* __restrict__ dst,
    int32_t num_tokens,
    int32_t merge_sq,
    int32_t h_dim)
{
    int32_t d = (int32_t)blockIdx.x * (int32_t)blockDim.x + (int32_t)threadIdx.x;
    if (d >= h_dim) {
        return;
    }
    int64_t slice = (int64_t)merge_sq * (int64_t)h_dim;
    int64_t h64 = (int64_t)h_dim;
    int64_t msq64 = (int64_t)merge_sq;
    for (int32_t t = (int32_t)blockIdx.y; t < num_tokens; t += (int32_t)gridDim.y) {
        const half* src_t = src + (int64_t)t * slice;
        half* dst_t = dst + (int64_t)t * slice;
        if (merge_sq == 4 && (((uintptr_t)dst_t) & 7u) == 0) {
            uint32_t lo = (uint32_t)__half_as_ushort(src_t[d]) |
                          ((uint32_t)__half_as_ushort(src_t[h64 + d]) << 16);
            uint32_t hi = (uint32_t)__half_as_ushort(src_t[2 * h64 + d]) |
                          ((uint32_t)__half_as_ushort(src_t[3 * h64 + d]) << 16);
            uint2 packed;
            packed.x = lo;
            packed.y = hi;
            reinterpret_cast<uint2*>(dst_t)[d] = packed;
        } else {
            half* dst_col = dst_t + (int64_t)d * msq64;
            for (int32_t m = 0; m < merge_sq; ++m) {
                dst_col[m] = src_t[(int64_t)m * h64 + d];
            }
        }
    }
}

__global__ void vision_bf16_to_f16_kernel(
    half* dst,
    const __nv_bfloat16* src,
    int64_t n)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half_rn(__bfloat162float(src[idx]));
    }
}

__global__ void vision_split_qkv_f16_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    half* __restrict__ v,
    const half* __restrict__ qkv,
    int64_t total,
    int hidden_size)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int64_t s = idx / hidden_size;
        int d = (int)(idx - s * hidden_size);
        int64_t base = s * (int64_t)(3 * hidden_size) + d;
        q[idx] = qkv[base];
        k[idx] = qkv[base + hidden_size];
        v[idx] = qkv[base + 2 * hidden_size];
    }
}

__device__ __forceinline__ float vision_bicubic_weight(float x) {
    float ax = fabsf(x);
    if (ax <= 1.0f) {
        return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
    }
    return 0.0f;
}

__global__ void vision_resize_norm_patchify_f16_kernel(
    half* __restrict__ dst_patches,
    const unsigned char* __restrict__ src_rgb,
    int src_h,
    int src_w,
    int dst_h,
    int dst_w,
    int patch_size,
    int merge_size,
    int temporal_patch_size,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2)
{
    int64_t total_pixels = (int64_t)dst_h * dst_w;
    int64_t pix_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pix_idx >= total_pixels) {
        return;
    }

    int iy = (int)(pix_idx / dst_w);
    int ix = (int)(pix_idx - (int64_t)iy * dst_w);

    float rgb_v[3];
    if (dst_h == src_h && dst_w == src_w) {
        int64_t p = ((int64_t)iy * src_w + ix) * 3;
        rgb_v[0] = (float)src_rgb[p];
        rgb_v[1] = (float)src_rgb[p + 1];
        rgb_v[2] = (float)src_rgb[p + 2];
    } else if (dst_h <= src_h && dst_w <= src_w) {
        // Fractional box-coverage area average matching CPU resize_rgb_area_avg.
        float scale_y = (float)src_h / (float)dst_h;
        float scale_x = (float)src_w / (float)dst_w;
        float y0 = (float)iy * scale_y;
        float y1 = (float)(iy + 1) * scale_y;
        float x0 = (float)ix * scale_x;
        float x1 = (float)(ix + 1) * scale_x;

        int sy_start = (int)floorf(y0);
        int sy_end = (int)ceilf(y1) - 1;
        if (sy_start < 0) sy_start = 0;
        if (sy_end >= src_h) sy_end = src_h - 1;
        if (sy_end < sy_start) sy_end = sy_start;

        int sx_start = (int)floorf(x0);
        int sx_end = (int)ceilf(x1) - 1;
        if (sx_start < 0) sx_start = 0;
        if (sx_end >= src_w) sx_end = src_w - 1;
        if (sx_end < sx_start) sx_end = sx_start;

        float w_sum_x = 0.0f;
        for (int sx = sx_start; sx <= sx_end; ++sx) {
            float lo = ((float)sx > x0) ? (float)sx : x0;
            float hi = ((float)(sx + 1) < x1) ? (float)(sx + 1) : x1;
            if (hi > lo) w_sum_x += (hi - lo);
        }
        float inv_wx = (w_sum_x > 0.0f) ? (1.0f / w_sum_x) : 1.0f;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float w_sum_y = 0.0f;
        for (int sy = sy_start; sy <= sy_end; ++sy) {
            float lo_y = ((float)sy > y0) ? (float)sy : y0;
            float hi_y = ((float)(sy + 1) < y1) ? (float)(sy + 1) : y1;
            float wy = (hi_y > lo_y) ? (hi_y - lo_y) : 0.0f;
            w_sum_y += wy;
            float row0 = 0.0f;
            float row1 = 0.0f;
            float row2 = 0.0f;
            int64_t row_base = (int64_t)sy * src_w;
            for (int sx = sx_start; sx <= sx_end; ++sx) {
                float lo_x = ((float)sx > x0) ? (float)sx : x0;
                float hi_x = ((float)(sx + 1) < x1) ? (float)(sx + 1) : x1;
                float wx = (hi_x > lo_x) ? (hi_x - lo_x) : 0.0f;
                int64_t p = (row_base + sx) * 3;
                row0 += wx * (float)src_rgb[p];
                row1 += wx * (float)src_rgb[p + 1];
                row2 += wx * (float)src_rgb[p + 2];
            }
            acc0 += wy * (row0 * inv_wx);
            acc1 += wy * (row1 * inv_wx);
            acc2 += wy * (row2 * inv_wx);
        }
        float inv_wy = (w_sum_y > 0.0f) ? (1.0f / w_sum_y) : 1.0f;
        rgb_v[0] = fminf(fmaxf(acc0 * inv_wy, 0.0f), 255.0f);
        rgb_v[1] = fminf(fmaxf(acc1 * inv_wy, 0.0f), 255.0f);
        rgb_v[2] = fminf(fmaxf(acc2 * inv_wy, 0.0f), 255.0f);
    } else {
        float scale_y = (float)src_h / (float)dst_h;
        float scale_x = (float)src_w / (float)dst_w;
        float filter_scale_y = fmaxf(scale_y, 1.0f);
        float filter_scale_x = fmaxf(scale_x, 1.0f);
        float support_y = 2.0f * filter_scale_y;
        float support_x = 2.0f * filter_scale_x;
        float inv_fs_y = 1.0f / filter_scale_y;
        float inv_fs_x = 1.0f / filter_scale_x;

        int radius_y = (int)ceilf(support_y);
        if (radius_y > 24) {
            radius_y = 24;
        }
        int radius_x = (int)ceilf(support_x);
        if (radius_x > 24) {
            radius_x = 24;
        }

        float cy = ((float)iy + 0.5f) * scale_y - 0.5f;
        float cx = ((float)ix + 0.5f) * scale_x - 0.5f;
        int yc = (int)floorf(cy);
        int xc = (int)floorf(cx);

        int y_start = yc - radius_y;
        if (y_start < 0) {
            y_start = 0;
        }
        int y_end = yc + radius_y;
        if (y_end >= src_h) {
            y_end = src_h - 1;
        }
        int x_start = xc - radius_x;
        if (x_start < 0) {
            x_start = 0;
        }
        int x_end = xc + radius_x;
        if (x_end >= src_w) {
            x_end = src_w - 1;
        }

        float w_sum_x = 0.0f;
        for (int sx = x_start; sx <= x_end; ++sx) {
            w_sum_x += vision_bicubic_weight(((float)sx - cx) * inv_fs_x);
        }

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float w_sum_y = 0.0f;
        for (int sy = y_start; sy <= y_end; ++sy) {
            float wy = vision_bicubic_weight(((float)sy - cy) * inv_fs_y);
            w_sum_y += wy;
            float row0 = 0.0f;
            float row1 = 0.0f;
            float row2 = 0.0f;
            int64_t row_base = (int64_t)sy * src_w;
            for (int sx = x_start; sx <= x_end; ++sx) {
                float wx = vision_bicubic_weight(((float)sx - cx) * inv_fs_x);
                int64_t p = (row_base + sx) * 3;
                row0 += wx * (float)src_rgb[p];
                row1 += wx * (float)src_rgb[p + 1];
                row2 += wx * (float)src_rgb[p + 2];
            }
            acc0 += wy * row0;
            acc1 += wy * row1;
            acc2 += wy * row2;
        }
        float w_total = w_sum_y * w_sum_x;
        if (w_total != 0.0f) {
            float inv_w = 1.0f / w_total;
            rgb_v[0] = fminf(fmaxf(acc0 * inv_w, 0.0f), 255.0f);
            rgb_v[1] = fminf(fmaxf(acc1 * inv_w, 0.0f), 255.0f);
            rgb_v[2] = fminf(fmaxf(acc2 * inv_w, 0.0f), 255.0f);
        } else {
            int ny = (yc < 0) ? 0 : ((yc >= src_h) ? (src_h - 1) : yc);
            int nx = (xc < 0) ? 0 : ((xc >= src_w) ? (src_w - 1) : xc);
            int64_t p = ((int64_t)ny * src_w + nx) * 3;
            rgb_v[0] = (float)src_rgb[p];
            rgb_v[1] = (float)src_rgb[p + 1];
            rgb_v[2] = (float)src_rgb[p + 2];
        }
    }

    float means[3] = {mean0, mean1, mean2};
    float inv_stds[3] = {inv_std0, inv_std1, inv_std2};
    const float inv255 = 1.0f / 255.0f;

    int grid_w = dst_w / patch_size;
    int gw_m = grid_w / merge_size;

    int gy = iy / patch_size;
    int py = iy - gy * patch_size;
    int gx = ix / patch_size;
    int px = ix - gx * patch_size;

    int bh = gy / merge_size;
    int mh = gy - bh * merge_size;
    int bw = gx / merge_size;
    int mw = gx - bw * merge_size;

    int64_t row_idx = (((int64_t)bh * gw_m + bw) * merge_size + mh) * merge_size + mw;
    int64_t patch_dim = (int64_t)3 * temporal_patch_size * patch_size * patch_size;
    int64_t row_base = row_idx * patch_dim;
    int64_t ps_sq = (int64_t)patch_size * patch_size;
    int64_t pix_in_patch = (int64_t)py * patch_size + px;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float norm_v = (rgb_v[c] * inv255 - means[c]) * inv_stds[c];
        half h_val = __float2half_rn(norm_v);
        int64_t c_base = row_base + (int64_t)c * temporal_patch_size * ps_sq + pix_in_patch;
        for (int t = 0; t < temporal_patch_size; ++t) {
            dst_patches[c_base + (int64_t)t * ps_sq] = h_val;
        }
    }
}

bool vision_device_supports_mma_sm80() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return false;
    }
    static int8_t cached_major[64] = {};
    int8_t maj = cached_major[dev];
    if (maj == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || attr <= 0) {
            return false;
        }
        maj = (attr > 127) ? 127 : (int8_t)attr;
        cached_major[dev] = maj;
    }
    return maj >= 8;
}

__global__ void vision_f16_to_bf16_kernel(
    __nv_bfloat16* dst,
    const half* src,
    int64_t n)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(__half2float(src[idx]));
    }
}

__global__ void vision_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ bias,
    int64_t total,
    int dim)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int col = (int)(idx % (int64_t)dim);
        float v = __bfloat162float(dst[idx]) + __bfloat162float(bias[col]);
        dst[idx] = __float2bfloat16_rn(v);
    }
}

__global__ void vision_gelu_tanh_bf16_kernel(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    int64_t n)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = __bfloat162float(src[idx]);
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        float y = 0.5f * x * (1.0f + tanhf(inner));
        dst[idx] = __float2bfloat16_rn(y);
    }
}

__global__ void vision_rope_2d_interleaved_bf16_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ inv_freq,
    int seq_len,
    int num_heads,
    int head_dim)
{
    int half_d = head_dim >> 1;
    int64_t total_pairs = (int64_t)seq_len * num_heads * half_d;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }
    int j = (int)(idx % half_d);
    int64_t sh = idx / half_d;
    int h = (int)(sh % num_heads);
    int s = (int)(sh / num_heads);

    float theta = inv_freq[(int64_t)s * half_d + j];
    float sv, cv;
    __sincosf(theta, &sv, &cv);

    int64_t base = ((int64_t)s * num_heads + h) * head_dim + (int64_t)2 * j;
    if (q) {
        float q0 = __bfloat162float(q[base]);
        float q1 = __bfloat162float(q[base + 1]);
        q[base] = __float2bfloat16_rn(q0 * cv - q1 * sv);
        q[base + 1] = __float2bfloat16_rn(q1 * cv + q0 * sv);
    }
    if (k) {
        float k0 = __bfloat162float(k[base]);
        float k1 = __bfloat162float(k[base + 1]);
        k[base] = __float2bfloat16_rn(k0 * cv - k1 * sv);
        k[base + 1] = __float2bfloat16_rn(k1 * cv + k0 * sv);
    }
}

__global__ void vision_sdpa_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    int seq_len,
    int num_heads,
    int head_dim,
    float scale)
{
    __shared__ __nv_bfloat16 sh_k[SDPA_BK][SDPA_MAX_D];
    __shared__ __nv_bfloat16 sh_v[SDPA_BK][SDPA_MAX_D];

    int h = (int)blockIdx.y;
    int warp_id = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int qi = (int)blockIdx.x * SDPA_WARPS + warp_id;
    int64_t stride_s = (int64_t)num_heads * head_dim;
    int64_t head_off = (int64_t)h * head_dim;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (qi < seq_len) {
        const __nv_bfloat16* q_ptr = q + (int64_t)qi * stride_s + head_off;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < head_dim) {
                q_reg[r] = __bfloat162float(q_ptr[d]);
            }
        }
    }

    float m_val = -1e30f;
    float l_sum = 0.0f;

    int tid = (int)threadIdx.x;
    for (int k_start = 0; k_start < seq_len; k_start += SDPA_BK) {
        int tile_len = seq_len - k_start;
        if (tile_len > SDPA_BK) {
            tile_len = SDPA_BK;
        }
        int total_load = tile_len * head_dim;
        for (int idx = tid; idx < total_load; idx += SDPA_WARPS * 32) {
            int tk = idx / head_dim;
            int d = idx - tk * head_dim;
            int64_t kv_off = (int64_t)(k_start + tk) * stride_s + head_off + d;
            sh_k[tk][d] = k[kv_off];
            sh_v[tk][d] = v[kv_off];
        }
        __syncthreads();

        if (qi < seq_len) {
            for (int tk = 0; tk < tile_len; ++tk) {
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) {
                        dot += q_reg[r] * __bfloat162float(sh_k[tk][d]);
                    }
                }
                for (int m = 16; m > 0; m >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
                }
                float score = dot * scale;
                float new_m = fmaxf(m_val, score);
                float alpha = expf(m_val - new_m);
                float p = expf(score - new_m);
                l_sum = l_sum * alpha + p;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) {
                        acc[r] = acc[r] * alpha + p * __bfloat162float(sh_v[tk][d]);
                    }
                }
                m_val = new_m;
            }
        }
        __syncthreads();
    }

    if (qi < seq_len) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* o_ptr = out + (int64_t)qi * stride_s + head_off;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < head_dim) {
                o_ptr[d] = __float2bfloat16_rn(acc[r] * inv_l);
            }
        }
    }
}

}  // namespace

extern "C" {

int es_vision_layernorm_f16(
    void* dst_f16, const void* src_f16, const void* w_f16, const void* b_f16,
    int rows, int dim, float eps, es_stream_t stream)
{
    if (!dst_f16 || !src_f16 || rows < 0 || dim <= 0) {
        return 1;
    }
    if (rows == 0) {
        return 0;
    }
    int threads = 256;
    if (dim < 256) {
        threads = 128;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_layernorm_f16_kernel<<<(unsigned)rows, (unsigned)threads, 0, cu_stream>>>(
        (half*)dst_f16, (const half*)src_f16, (const half*)w_f16, (const half*)b_f16, dim, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_add_bias_f16(
    void* dst_f16, const void* bias_f16, int rows, int dim, es_stream_t stream)
{
    if (!dst_f16 || rows < 0 || dim <= 0) {
        return 1;
    }
    if (!bias_f16 || rows == 0) {
        return 0;
    }
    int64_t total = (int64_t)rows * dim;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_add_bias_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (half*)dst_f16, (const half*)bias_f16, total, dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_add_residual_f16(
    void* dst_f16, const void* add_f16, int n, es_stream_t stream)
{
    if (!dst_f16 || !add_f16 || n < 0) {
        return 1;
    }
    if (n == 0) {
        return 0;
    }
    int threads = 256;
    int blocks = (int)(((int64_t)n + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_add_residual_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (half*)dst_f16, (const half*)add_f16, (int64_t)n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_gelu_tanh_f16(
    void* dst_f16, const void* src_f16, int n, es_stream_t stream)
{
    if (!dst_f16 || !src_f16 || n < 0) {
        return 1;
    }
    if (n == 0) {
        return 0;
    }
    int threads = 256;
    int blocks = (int)(((int64_t)n + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_gelu_tanh_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (half*)dst_f16, (const half*)src_f16, (int64_t)n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_rope_2d_f16(
    void* q_f16, void* k_f16, const void* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, es_stream_t stream)
{
    if (!inv_freq_f32 || seq_len < 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return 1;
    }
    if (seq_len == 0 || (!q_f16 && !k_f16)) {
        return 0;
    }
    int64_t total_pairs = (int64_t)seq_len * num_heads * (head_dim >> 1);
    int threads = 256;
    int blocks = (int)((total_pairs + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_rope_2d_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (half*)q_f16, (half*)k_f16, (const float*)inv_freq_f32, seq_len, num_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_transpose_merge_f16(
    const void* src_f16, void* dst_f16,
    int32_t num_tokens, int32_t merge_sq, int32_t h_dim, es_stream_t stream)
{
    if (!src_f16 || !dst_f16 || src_f16 == dst_f16 ||
        num_tokens < 0 || merge_sq <= 0 || h_dim <= 0) {
        return 1;
    }
    if (num_tokens == 0) {
        return 0;
    }
    int threads = 256;
    unsigned bx = (unsigned)((h_dim + threads - 1) / threads);
    unsigned by = (unsigned)(num_tokens < 65535 ? num_tokens : 65535);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_transpose_merge_f16_kernel<<<dim3(bx, by, 1), (unsigned)threads, 0, cu_stream>>>(
        (const half*)src_f16, (half*)dst_f16, num_tokens, merge_sq, h_dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_sdpa_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    int seq_len, int num_heads, int head_dim, es_stream_t stream)
{
    if (!out_f16 || !q_f16 || !k_f16 || !v_f16 ||
        seq_len < 0 || num_heads <= 0 || head_dim <= 0 || head_dim > SDPA_MAX_D) {
        return 1;
    }
    if (seq_len == 0) {
        return 0;
    }
    float scale = 1.0f / sqrtf((float)head_dim);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const bool use_tc = vision_device_supports_mma_sm80();
    if (use_tc && head_dim == 80) {
        dim3 block(SDPA_TC_WARPS * 32, 1, 1);
        dim3 grid((unsigned)((seq_len + SDPA_TC_BM - 1) / SDPA_TC_BM), (unsigned)num_heads, 1);
        vision_sdpa_tc_f16_kernel<80><<<grid, block, 0, cu_stream>>>(
            (half*)out_f16, (const half*)q_f16, (const half*)k_f16, (const half*)v_f16,
            seq_len, num_heads, scale);
        return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
    }
    if (use_tc && head_dim == 128) {
        dim3 block(SDPA_TC_WARPS * 32, 1, 1);
        dim3 grid((unsigned)((seq_len + SDPA_TC_BM - 1) / SDPA_TC_BM), (unsigned)num_heads, 1);
        vision_sdpa_tc_f16_kernel<128><<<grid, block, 0, cu_stream>>>(
            (half*)out_f16, (const half*)q_f16, (const half*)k_f16, (const half*)v_f16,
            seq_len, num_heads, scale);
        return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
    }
    dim3 block(SDPA_WARPS * 32, 1, 1);
    dim3 grid((unsigned)((seq_len + SDPA_WARPS - 1) / SDPA_WARPS), (unsigned)num_heads, 1);
    vision_sdpa_f16_kernel<<<grid, block, 0, cu_stream>>>(
        (half*)out_f16, (const half*)q_f16, (const half*)k_f16, (const half*)v_f16,
        seq_len, num_heads, head_dim, scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_bf16_to_f16(
    void* dst_f16, const void* src_bf16, int n, es_stream_t stream)
{
    if (!dst_f16 || !src_bf16 || n < 0) {
        return 1;
    }
    if (n == 0) {
        return 0;
    }
    int threads = 256;
    int blocks = (int)(((int64_t)n + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_bf16_to_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (half*)dst_f16, (const __nv_bfloat16*)src_bf16, (int64_t)n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_split_qkv_f16(
    void* q_f16, void* k_f16, void* v_f16, const void* qkv_f16,
    int seq_len, int hidden_size, es_stream_t stream)
{
    if (!q_f16 || !k_f16 || !v_f16 || !qkv_f16 || seq_len < 0 || hidden_size <= 0) {
        return 1;
    }
    if (seq_len == 0) {
        return 0;
    }
    int64_t total = (int64_t)seq_len * hidden_size;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_split_qkv_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (half*)q_f16, (half*)k_f16, (half*)v_f16, (const half*)qkv_f16, total, hidden_size);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_resize_norm_patchify_f16(
    void* dst_patches_f16,
    const unsigned char* src_rgb_u8,
    int src_h, int src_w,
    int dst_h, int dst_w,
    int patch_size, int merge_size, int temporal_patch_size,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2,
    es_stream_t stream)
{
    if (!dst_patches_f16 || !src_rgb_u8 ||
        src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0 ||
        patch_size <= 0 || merge_size <= 0 || temporal_patch_size <= 0) {
        return 1;
    }
    int factor = patch_size * merge_size;
    if ((dst_h % factor) != 0 || (dst_w % factor) != 0) {
        return 1;
    }
    int64_t total_pixels = (int64_t)dst_h * dst_w;
    int threads = 256;
    int blocks = (int)((total_pixels + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_resize_norm_patchify_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (half*)dst_patches_f16, src_rgb_u8,
        src_h, src_w, dst_h, dst_w,
        patch_size, merge_size, temporal_patch_size,
        mean0, mean1, mean2,
        inv_std0, inv_std1, inv_std2);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_f16_to_bf16(
    void* dst_bf16, const void* src_f16, int n, es_stream_t stream)
{
    if (!dst_bf16 || !src_f16 || n < 0) {
        return 1;
    }
    if (n == 0) {
        return 0;
    }
    int threads = 256;
    int blocks = (int)(((int64_t)n + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_f16_to_bf16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (__nv_bfloat16*)dst_bf16, (const half*)src_f16, (int64_t)n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_add_bias_bf16(
    void* dst_bf16, const void* bias_bf16, int rows, int dim, es_stream_t stream)
{
    if (!dst_bf16 || rows < 0 || dim <= 0) {
        return 1;
    }
    if (!bias_bf16 || rows == 0) {
        return 0;
    }
    int64_t total = (int64_t)rows * dim;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_add_bias_bf16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (__nv_bfloat16*)dst_bf16, (const __nv_bfloat16*)bias_bf16, total, dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_gelu_tanh_bf16(
    void* dst_bf16, const void* src_bf16, int n, es_stream_t stream)
{
    if (!dst_bf16 || !src_bf16 || n < 0) {
        return 1;
    }
    if (n == 0) {
        return 0;
    }
    int threads = 256;
    int blocks = (int)(((int64_t)n + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_gelu_tanh_bf16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (__nv_bfloat16*)dst_bf16, (const __nv_bfloat16*)src_bf16, (int64_t)n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_rope_2d_interleaved_bf16(
    void* q_bf16, void* k_bf16, const float* inv_freq_f32,
    int seq_len, int num_heads, int head_dim, es_stream_t stream)
{
    if (!inv_freq_f32 || seq_len < 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return 1;
    }
    if (seq_len == 0 || (!q_bf16 && !k_bf16)) {
        return 0;
    }
    int64_t total_pairs = (int64_t)seq_len * num_heads * (head_dim >> 1);
    int threads = 256;
    int blocks = (int)((total_pairs + threads - 1) / threads);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_rope_2d_interleaved_bf16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, cu_stream>>>(
        (__nv_bfloat16*)q_bf16, (__nv_bfloat16*)k_bf16, inv_freq_f32, seq_len, num_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_sdpa_bf16(
    void* out_bf16, const void* q_bf16, const void* k_bf16, const void* v_bf16,
    int seq_len, int num_heads, int head_dim, es_stream_t stream)
{
    if (!out_bf16 || !q_bf16 || !k_bf16 || !v_bf16 ||
        seq_len < 0 || num_heads <= 0 || head_dim <= 0 || head_dim > SDPA_MAX_D) {
        return 1;
    }
    if (seq_len == 0) {
        return 0;
    }
    float scale = 1.0f / sqrtf((float)head_dim);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    dim3 block(SDPA_WARPS * 32, 1, 1);
    dim3 grid((unsigned)((seq_len + SDPA_WARPS - 1) / SDPA_WARPS), (unsigned)num_heads, 1);
    vision_sdpa_bf16_kernel<<<grid, block, 0, cu_stream>>>(
        (__nv_bfloat16*)out_bf16, (const __nv_bfloat16*)q_bf16,
        (const __nv_bfloat16*)k_bf16, (const __nv_bfloat16*)v_bf16,
        seq_len, num_heads, head_dim, scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

}  // extern "C"
