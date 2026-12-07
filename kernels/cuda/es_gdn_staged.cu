#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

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
    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int slot = d_slots ? d_slots[b] : b;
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
    // Shared memory layout: sh_q[head_dim], sh_k[head_dim], sh_warps[32]
    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_k = smem + head_dim;
    float* sh_warps = smem + 2 * head_dim;

    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    bool active = (d < head_dim);

    int slot = d_slots ? d_slots[b] : b;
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
}

}  // namespace

extern "C" {

es_status_t es_gdn_step_staged(
    const void* qkvz, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_heads, int32_t head_dim,
    int32_t staged_mode, es_stream_t stream)
{
    if (!base_conv_state || num_heads <= 0 || head_dim <= 0 || head_dim > 512) {
        return ES_ERR_INVALID_ARG;
    }
    if (bsz <= 0) return ES_OK;

    if (staged_mode == 3) {
        if (!base_ssm_state || !stage_conv_state || !stage_ssm_state) {
            return ES_ERR_INVALID_ARG;
        }
        dim3 grid((unsigned)bsz, (unsigned)num_heads, 1);
        dim3 block((unsigned)head_dim, 1, 1);
        gdn_commit_stage_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (half*)base_conv_state, (float*)base_ssm_state,
            (const half*)stage_conv_state, (const float*)stage_ssm_state,
            d_slots, num_heads, head_dim);
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    if (!qkvz || !conv_w || !out) return ES_ERR_INVALID_ARG;
    if (seqlen <= 0) return ES_OK;
    int threads = ((head_dim + 31) / 32) * 32;
    size_t smem_bytes = (size_t)(2 * head_dim + 32) * sizeof(float);
    dim3 grid((unsigned)bsz, (unsigned)num_heads, 1);
    dim3 block((unsigned)threads, 1, 1);
    gdn_step_staged_kernel<<<grid, block, smem_bytes, (cudaStream_t)stream>>>(
        (const half*)qkvz, (const half*)conv_w, (const half*)conv_b,
        (half*)base_conv_state, (float*)base_ssm_state,
        (half*)stage_conv_state, (float*)stage_ssm_state,
        d_slots, (half*)out, seqlen, num_heads, head_dim, staged_mode);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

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
    gdn_gated_rmsnorm_f16_kernel<<<(unsigned)total_slices, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)x_f16, (const half*)weight_f16, (const half*)z_f16, (half*)out_f16,
        head_dim, eps, unit_offset, is_sigmoid);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
