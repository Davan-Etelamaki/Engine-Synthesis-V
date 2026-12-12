#include "es_kernels/gdn.h"
#include "common/es_pdl.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float ES_GDN_HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ void gdn_shuffle_had_f4x32(
    float& h0, float& h1, float& h2, float& h3, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t h01 = (uint64_t)i0 | (((uint64_t)i1) << 32);
        uint64_t h23 = (uint64_t)i2 | (((uint64_t)i3) << 32);
        uint64_t ph01 = __shfl_xor_sync(0xFFFFFFFFu, h01, i);
        uint64_t ph23 = __shfl_xor_sync(0xFFFFFFFFu, h23, i);
        float ph0 = __uint_as_float((uint32_t)(ph01 & 0xFFFFFFFFu));
        float ph1 = __uint_as_float((uint32_t)(ph01 >> 32));
        float ph2 = __uint_as_float((uint32_t)(ph23 & 0xFFFFFFFFu));
        float ph3 = __uint_as_float((uint32_t)(ph23 >> 32));
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        i0 ^= sfm & 0x80000000u;
        i1 ^= sfm & 0x80000000u;
        i2 ^= sfm & 0x80000000u;
        i3 ^= sfm & 0x80000000u;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float block_sum_f(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    if (lane == 0) {
        sh_warps[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int mask = 16; mask > 0; mask >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, mask);
        }
        if (lane == 0) sh_warps[0] = total;
    }
    __syncthreads();
    return sh_warps[0];
}

__global__ void gdn_commit_stage_kernel(
    half* __restrict__ base_conv_state,
    float* __restrict__ base_ssm_state,
    const half* __restrict__ stage_conv_state,
    const float* __restrict__ stage_ssm_state,
    const int32_t* __restrict__ d_slots,
    int32_t num_heads,
    int32_t head_dim)
{
    es_internal::es_pdl_wait();
    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    if (d < head_dim && slot >= 0) {
        int dim = num_heads * head_dim;
        int cidx = h * head_dim + d;
        for (int p = 0; p < 3; ++p) {
            int64_t conv_off = ((int64_t)slot * (3 * dim) + p * dim + cidx) * 4;
            for (int k = 0; k < 4; ++k) {
                base_conv_state[conv_off + k] = stage_conv_state[conv_off + k];
            }
        }
        int64_t ssm_base = (((int64_t)slot * num_heads + h) * head_dim) * head_dim;
        for (int i = 0; i < head_dim; ++i) {
            base_ssm_state[ssm_base + (int64_t)i * head_dim + d] =
                stage_ssm_state[ssm_base + (int64_t)i * head_dim + d];
        }
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void gdn_step_staged_kernel(
    const half* __restrict__ qkvz,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    half* __restrict__ base_conv_state,
    float* __restrict__ base_ssm_state,
    half* __restrict__ stage_conv_state,
    float* __restrict__ stage_ssm_state,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ out,
    int32_t seqlen,
    int32_t num_heads,
    int32_t head_dim,
    int32_t staged_mode)
{
    es_internal::es_pdl_wait();
    // Shared memory layout: sh_q[head_dim], sh_k[head_dim], sh_warps[32]
    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_k = smem + head_dim;
    float* sh_warps = smem + 2 * head_dim;

    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;

    int slot = d_slots ? d_slots[b] : b;
    bool active = (d < head_dim) && (slot >= 0);
    bool use_stage = (staged_mode != 0 && stage_conv_state && stage_ssm_state);
    bool init_from_base = (staged_mode == 1 && use_stage);

    const half* conv_src = (staged_mode == 2 && use_stage) ? stage_conv_state : base_conv_state;
    half* conv_dst = use_stage ? stage_conv_state : base_conv_state;
    const float* ssm_src = (staged_mode == 2 && use_stage) ? stage_ssm_state : base_ssm_state;
    float* ssm_dst = use_stage ? stage_ssm_state : base_ssm_state;

    int dim = num_heads * head_dim;
    int cidx = h * head_dim + d;
    int64_t conv_q_off = ((int64_t)slot * (3 * dim) + 0 * dim + cidx) * 4;
    int64_t conv_k_off = ((int64_t)slot * (3 * dim) + 1 * dim + cidx) * 4;
    int64_t conv_v_off = ((int64_t)slot * (3 * dim) + 2 * dim + cidx) * 4;

    float cq[4] = {0}, ck[4] = {0}, cv[4] = {0};
    if (active && conv_src) {
        for (int i = 0; i < 4; ++i) {
            cq[i] = __half2float(conv_src[conv_q_off + i]);
            ck[i] = __half2float(conv_src[conv_k_off + i]);
            cv[i] = __half2float(conv_src[conv_v_off + i]);
        }
    }

    float wq[4] = {1, 0, 0, 0}, wk[4] = {1, 0, 0, 0}, wv[4] = {1, 0, 0, 0};
    float bq = 0.0f, bk = 0.0f, bv = 0.0f;
    if (active) {
        int64_t wq_off = ((int64_t)0 * dim + cidx) * 4;
        int64_t wk_off = ((int64_t)1 * dim + cidx) * 4;
        int64_t wv_off = ((int64_t)2 * dim + cidx) * 4;
        for (int i = 0; i < 4; ++i) {
            wq[i] = __half2float(conv_w[wq_off + i]);
            wk[i] = __half2float(conv_w[wk_off + i]);
            wv[i] = __half2float(conv_w[wv_off + i]);
        }
        if (conv_b) {
            bq = __half2float(conv_b[0 * dim + cidx]);
            bk = __half2float(conv_b[1 * dim + cidx]);
            bv = __half2float(conv_b[2 * dim + cidx]);
        }
    }

    int64_t ssm_base = (((int64_t)slot * num_heads + h) * head_dim) * head_dim;
    // Fast register-resident [head_dim, head_dim] state column when head_dim <= 128
    float s_reg[128];
    if (active && head_dim <= 128) {
        if (ssm_src) {
            for (int i = 0; i < head_dim; ++i) {
                s_reg[i] = ssm_src[ssm_base + (int64_t)i * head_dim + d];
            }
        } else {
            for (int i = 0; i < head_dim; ++i) s_reg[i] = 0.0f;
        }
    } else if (active && init_from_base && ssm_src && ssm_dst && ssm_src != ssm_dst) {
        for (int i = 0; i < head_dim; ++i) {
            ssm_dst[ssm_base + (int64_t)i * head_dim + d] = ssm_src[ssm_base + (int64_t)i * head_dim + d];
        }
    }

    float q_scale = rsqrtf((float)head_dim);

    for (int t = 0; t < seqlen; ++t) {
        int64_t tok_base = ((int64_t)b * seqlen + t) * (4 * dim) + cidx;
        float xq = active ? __half2float(qkvz[tok_base + 0 * dim]) : 0.0f;
        float xk = active ? __half2float(qkvz[tok_base + 1 * dim]) : 0.0f;
        float xv = active ? __half2float(qkvz[tok_base + 2 * dim]) : 0.0f;
        float xz = active ? __half2float(qkvz[tok_base + 3 * dim]) : 0.0f;

        // Causal k=4 depthwise conv1d + SiLU on Q, K, V
        cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = cq[3]; cq[3] = xq;
        ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ck[3]; ck[3] = xk;
        cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = cv[3]; cv[3] = xv;

        float qv = active ? silu_f(cq[0] * wq[0] + cq[1] * wq[1] + cq[2] * wq[2] + cq[3] * wq[3] + bq) : 0.0f;
        float kv = active ? silu_f(ck[0] * wk[0] + ck[1] * wk[1] + ck[2] * wk[2] + ck[3] * wk[3] + bk) : 0.0f;
        float vv = active ? silu_f(cv[0] * wv[0] + cv[1] * wv[1] + cv[2] * wv[2] + cv[3] * wv[3] + bv) : 0.0f;

        // L2-normalize Q and K across head_dim
        float q_norm2 = block_sum_f(qv * qv, sh_warps, num_warps);
        float k_norm2 = block_sum_f(kv * kv, sh_warps, num_warps);
        float z_sum = block_sum_f(xz, sh_warps, num_warps);

        float q_hat = active ? (qv * rsqrtf(q_norm2 + 1e-6f) * q_scale) : 0.0f;
        float k_hat = active ? (kv * rsqrtf(k_norm2 + 1e-6f)) : 0.0f;
        if (active) {
            sh_q[d] = q_hat;
            sh_k[d] = k_hat;
        }
        __syncthreads();

        float z_mean = z_sum / (float)head_dim;
        float beta = sigmoid_f(z_mean);
        float decay = expf(-log1pf(expf(z_mean - 2.0f)));

        if (active) {
            if (head_dim <= 128) {
                float v_pred = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    s_reg[i] *= decay;
                    v_pred += s_reg[i] * sh_k[i];
                }
                float delta = beta * (vv - v_pred);
                float o_val = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    float s_new = s_reg[i] + sh_k[i] * delta;
                    s_reg[i] = s_new;
                    o_val += s_new * sh_q[i];
                }
                out[((int64_t)b * seqlen + t) * dim + cidx] = __float2half(o_val * silu_f(xz));
            } else if (ssm_dst) {
                float v_pred = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    float s_val = ssm_dst[ssm_base + (int64_t)i * head_dim + d] * decay;
                    ssm_dst[ssm_base + (int64_t)i * head_dim + d] = s_val;
                    v_pred += s_val * sh_k[i];
                }
                float delta = beta * (vv - v_pred);
                float o_val = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    float s_new = ssm_dst[ssm_base + (int64_t)i * head_dim + d] + sh_k[i] * delta;
                    ssm_dst[ssm_base + (int64_t)i * head_dim + d] = s_new;
                    o_val += s_new * sh_q[i];
                }
                out[((int64_t)b * seqlen + t) * dim + cidx] = __float2half(o_val * silu_f(xz));
            }
        }
        __syncthreads();
    }

    if (active) {
        if (conv_dst) {
            for (int i = 0; i < 4; ++i) {
                conv_dst[conv_q_off + i] = __float2half(cq[i]);
                conv_dst[conv_k_off + i] = __float2half(ck[i]);
                conv_dst[conv_v_off + i] = __float2half(cv[i]);
            }
        }
        if (head_dim <= 128 && ssm_dst) {
            for (int i = 0; i < head_dim; ++i) {
                ssm_dst[ssm_base + (int64_t)i * head_dim + d] = s_reg[i];
            }
        }
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void gdn_gated_rmsnorm_f16_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ weight_f16,
    const half* __restrict__ z_f16,
    half* __restrict__ out_f16,
    int32_t head_dim,
    float eps,
    int32_t unit_offset,
    int32_t is_sigmoid)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[32];
    int64_t slice_idx = (int64_t)blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t off = slice_idx * head_dim;
    const half* x_ptr = x_f16 + off;
    const half* z_ptr = z_f16 + off;
    half* out_ptr = out_f16 + off;

    float sq_sum = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float v = __half2float(x_ptr[d]);
        sq_sum = fmaf(v, v, sq_sum);
    }
    float total_sq = block_sum_f(sq_sum, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);
    float bias = unit_offset ? 1.0f : 0.0f;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float xv = __half2float(x_ptr[d]);
        float wv = weight_f16 ? (__half2float(weight_f16[d]) + bias) : 1.0f;
        float zv = __half2float(z_ptr[d]);
        float gv = is_sigmoid ? sigmoid_f(zv) : silu_f(zv);
        out_ptr[d] = __float2half_rn(xv * inv_rms * wv * gv);
    }
    es_internal::es_pdl_trigger_block();
}

// Fused GDN gated RMSNorm + suh sign-flip + FWHT-128 (head_dim == 128).
// Exact 1 warp per head, 4 warps/CTA, coalesced 16B STG.128 stores.
template <bool IS_SIGMOID>
__global__ __launch_bounds__(128) void gdn_gated_rmsnorm_suh_had_f16_kernel(
    const half* y_f16,
    const half* __restrict__ z_f16,
    const half* __restrict__ norm_w_f16,
    const half* __restrict__ suh_f16,
    half* out_f16,
    int32_t rows,
    int32_t num_heads,
    float eps)
{
    es_internal::es_pdl_wait();
    int warp_in_cta = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int64_t global_warp = (int64_t)blockIdx.x * 4 + warp_in_cta;
    int64_t total_heads = (int64_t)rows * num_heads;
    bool active = (global_warp < total_heads);

    int head_off = lane * 4;
    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
    float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;
    if (active) {
        int row = (int)(global_warp / num_heads);
        int h = (int)(global_warp - (int64_t)row * num_heads);
        int suh_off = h * 128 + head_off;
        if (norm_w_f16) {
            if ((reinterpret_cast<uintptr_t>(norm_w_f16 + head_off) & 7u) == 0u) {
                uint2 wv = *reinterpret_cast<const uint2*>(norm_w_f16 + head_off);
                float2 wp0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                float2 wp1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                w0 = wp0.x; w1 = wp0.y; w2 = wp1.x; w3 = wp1.y;
            } else {
                w0 = __half2float(norm_w_f16[head_off + 0]); w1 = __half2float(norm_w_f16[head_off + 1]);
                w2 = __half2float(norm_w_f16[head_off + 2]); w3 = __half2float(norm_w_f16[head_off + 3]);
            }
        }
        if (suh_f16) {
            if ((reinterpret_cast<uintptr_t>(suh_f16 + suh_off) & 7u) == 0u) {
                uint2 sv = *reinterpret_cast<const uint2*>(suh_f16 + suh_off);
                float2 sp0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                float2 sp1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                s0 = sp0.x; s1 = sp0.y; s2 = sp1.x; s3 = sp1.y;
            } else {
                s0 = __half2float(suh_f16[suh_off + 0]); s1 = __half2float(suh_f16[suh_off + 1]);
                s2 = __half2float(suh_f16[suh_off + 2]); s3 = __half2float(suh_f16[suh_off + 3]);
            }
        }
    }

    if (active) {
        int64_t base_off = global_warp * 128 + head_off;
        float y0, y1, y2, y3;
        float z0, z1, z2, z3;

        if (((reinterpret_cast<uintptr_t>(y_f16 + base_off) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(z_f16 + base_off) & 7u) == 0u)) {
            uint2 yv = *reinterpret_cast<const uint2*>(y_f16 + base_off);
            uint2 zv = *reinterpret_cast<const uint2*>(z_f16 + base_off);
            float2 yp0 = __half22float2(*reinterpret_cast<const half2*>(&yv.x));
            float2 yp1 = __half22float2(*reinterpret_cast<const half2*>(&yv.y));
            float2 zp0 = __half22float2(*reinterpret_cast<const half2*>(&zv.x));
            float2 zp1 = __half22float2(*reinterpret_cast<const half2*>(&zv.y));
            y0 = yp0.x; y1 = yp0.y; y2 = yp1.x; y3 = yp1.y;
            z0 = zp0.x; z1 = zp0.y; z2 = zp1.x; z3 = zp1.y;
        } else {
            y0 = __half2float(y_f16[base_off + 0]); y1 = __half2float(y_f16[base_off + 1]);
            y2 = __half2float(y_f16[base_off + 2]); y3 = __half2float(y_f16[base_off + 3]);
            z0 = __half2float(z_f16[base_off + 0]); z1 = __half2float(z_f16[base_off + 1]);
            z2 = __half2float(z_f16[base_off + 2]); z3 = __half2float(z_f16[base_off + 3]);
        }

        float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
        }
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        float g0 = IS_SIGMOID ? sigmoid_f(z0) : silu_f(z0);
        float g1 = IS_SIGMOID ? sigmoid_f(z1) : silu_f(z1);
        float g2 = IS_SIGMOID ? sigmoid_f(z2) : silu_f(z2);
        float g3 = IS_SIGMOID ? sigmoid_f(z3) : silu_f(z3);

        float v0 = y0 * inv_rms * w0 * g0 * s0;
        float v1 = y1 * inv_rms * w1 * g1 * s1;
        float v2 = y2 * inv_rms * w2 * g2 * s2;
        float v3 = y3 * inv_rms * w3 * g3 * s3;

        float t0 = v0 + v1, d0 = v0 - v1;
        float t1 = v2 + v3, d1 = v2 - v3;
        float h0 = t0 + t1, h1 = d0 + d1, h2 = t0 - t1, h3 = d0 - d1;
        gdn_shuffle_had_f4x32(h0, h1, h2, h3, lane);

        half2 o0 = __floats2half2_rn(h0 * ES_GDN_HAD128_SCALE, h1 * ES_GDN_HAD128_SCALE);
        half2 o1 = __floats2half2_rn(h2 * ES_GDN_HAD128_SCALE, h3 * ES_GDN_HAD128_SCALE);
        uint32_t u0 = *reinterpret_cast<const uint32_t*>(&o0);
        uint32_t u1 = *reinterpret_cast<const uint32_t*>(&o1);

        uint32_t n0 = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        uint32_t n1 = __shfl_down_sync(0xFFFFFFFFu, u1, 1);

        half* out_head = out_f16 + global_warp * 128;
        if ((reinterpret_cast<uintptr_t>(out_head) & 15u) == 0u) {
            if ((lane & 1) == 0) {
                uint4 pkt = make_uint4(u0, u1, n0, n1);
                reinterpret_cast<uint4*>(out_head)[lane >> 1] = pkt;
            }
        } else {
            out_head[head_off + 0] = __low2half(o0);
            out_head[head_off + 1] = __high2half(o0);
            out_head[head_off + 2] = __low2half(o1);
            out_head[head_off + 3] = __high2half(o1);
        }
    }
    es_internal::es_pdl_trigger_block();
}

}  // namespace

extern "C" {

es_status_t es_gdn_gated_rmsnorm_f16(
    const void* x_f16, const void* weight_f16, const void* z_f16, void* out_f16,
    int32_t rows, int32_t num_heads, int32_t head_dim, float eps,
    int32_t unit_offset, int32_t is_sigmoid, es_stream_t stream)
{
    if (!x_f16 || !z_f16 || !out_f16 || num_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int64_t total_slices = (int64_t)rows * num_heads;
    int threads = 256;
    if (head_dim < threads) {
        threads = ((head_dim + 31) / 32) * 32;
    }
    return es_internal::launch_kernel_pdl(
               gdn_gated_rmsnorm_f16_kernel, dim3((unsigned)total_slices, 1, 1), dim3((unsigned)threads, 1, 1),
               0, (cudaStream_t)stream,
               (const half*)x_f16, (const half*)weight_f16, (const half*)z_f16, (half*)out_f16,
               head_dim, eps, unit_offset, is_sigmoid) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}

es_status_t es_gdn_gated_rmsnorm_suh_had_v2_f16(
    const void* y_f16,
    const void* z_f16,
    const void* norm_w_f16,
    const void* suh_f16,
    void* out_f16,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    float eps,
    int32_t is_sigmoid,
    es_stream_t stream)
{
    if (!y_f16 || !z_f16 || !out_f16 || num_heads <= 0 || head_dim != 128) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int64_t total_heads = (int64_t)rows * num_heads;
    int64_t blocks = (total_heads + 3) / 4;
    if (is_sigmoid != 0) {
        return es_internal::launch_kernel_pdl(
                   gdn_gated_rmsnorm_suh_had_f16_kernel<true>, dim3((unsigned)blocks, 1, 1), dim3(128, 1, 1),
                   0, (cudaStream_t)stream,
                   (const half*)y_f16, (const half*)z_f16, (const half*)norm_w_f16,
                   (const half*)suh_f16, (half*)out_f16, rows, num_heads, eps) == cudaSuccess
                   ? ES_OK
                   : ES_ERR_CUDA;
    }
    return es_internal::launch_kernel_pdl(
               gdn_gated_rmsnorm_suh_had_f16_kernel<false>, dim3((unsigned)blocks, 1, 1), dim3(128, 1, 1),
               0, (cudaStream_t)stream,
               (const half*)y_f16, (const half*)z_f16, (const half*)norm_w_f16,
               (const half*)suh_f16, (half*)out_f16, rows, num_heads, eps) == cudaSuccess
               ? ES_OK
               : ES_ERR_CUDA;
}


}  // extern "C"
