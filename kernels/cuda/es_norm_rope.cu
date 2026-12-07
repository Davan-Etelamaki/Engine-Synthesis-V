#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr float ES_PI = 3.14159265358979323846f;

__device__ __forceinline__ float norm_block_sum(float val, float* sh_warps, int num_warps) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
    }
    if (lane == 0) sh_warps[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < num_warps) ? sh_warps[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            t += __shfl_xor_sync(0xFFFFFFFFu, t, m);
        }
        if (lane == 0) sh_warps[0] = t;
    }
    __syncthreads();
    return sh_warps[0];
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

    float sq_sum = 0.0f;
    if (add_residual && residual) {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float v = __half2float(x[row_off + d]) + __half2float(residual[row_off + d]);
            residual[row_off + d] = __float2half(v);
            sq_sum += v * v;
        }
    } else {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float v = __half2float(x[row_off + d]);
            sq_sum += v * v;
        }
    }

    float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_sq / (float)hidden_dim + eps);
    float bias = unit_offset ? 1.0f : 0.0f;

    const half* src = (add_residual && residual) ? residual : x;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float v = __half2float(src[row_off + d]);
        float w = weight ? (__half2float(weight[d]) + bias) : 1.0f;
        out[row_off + d] = __float2half(v * inv_rms * w);
    }
}

__global__ void rope_yarn_f16_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    const int32_t* __restrict__ d_positions,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float base_theta,
    float yarn_scale,
    float yarn_attn_factor,
    float low_freq_dim,
    float high_freq_dim)
{
    int row = blockIdx.x;
    int h = blockIdx.y;
    int pair = threadIdx.x;
    int half_rot = rotary_dim >> 1;
    if (pair >= half_rot) return;

    int32_t pos = d_positions ? d_positions[row] : row;
    float freq = 1.0f / powf(base_theta, (2.0f * (float)pair) / (float)rotary_dim);
    float inv_freq = freq;
    if (yarn_scale > 1.0f) {
        float denom = fmaxf(high_freq_dim - low_freq_dim, 1e-5f);
        float gamma = fminf(fmaxf(((float)pair - low_freq_dim) / denom, 0.0f), 1.0f);
        inv_freq = (1.0f - gamma) * (freq / yarn_scale) + gamma * freq;
    }

    float angle = (float)pos * inv_freq;
    float c = cosf(angle) * yarn_attn_factor;
    float s = sinf(angle) * yarn_attn_factor;

    // Rotate Q head
    int64_t q_off = ((int64_t)row * num_q_heads + h) * head_dim;
    float q0 = __half2float(q[q_off + pair]);
    float q1 = __half2float(q[q_off + pair + half_rot]);
    q[q_off + pair] = __float2half(q0 * c - q1 * s);
    q[q_off + pair + half_rot] = __float2half(q1 * c + q0 * s);

    // Rotate K head when present
    if (k && h < num_kv_heads) {
        int64_t k_off = ((int64_t)row * num_kv_heads + h) * head_dim;
        float k0 = __half2float(k[k_off + pair]);
        float k1 = __half2float(k[k_off + pair + half_rot]);
        k[k_off + pair] = __float2half(k0 * c - k1 * s);
        k[k_off + pair + half_rot] = __float2half(k1 * c + k0 * s);
    }
}

__global__ void swiglu_f16_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int64_t total_elems)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t half_total = total_elems >> 1;
    if (idx < half_total &&
        ((reinterpret_cast<uintptr_t>(gate) & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(up) & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 3) == 0)) {
        const half2* g2 = reinterpret_cast<const half2*>(gate);
        const half2* u2 = reinterpret_cast<const half2*>(up);
        half2* o2 = reinterpret_cast<half2*>(out);
        float2 gf = __half22float2(g2[idx]);
        float2 uf = __half22float2(u2[idx]);
        float sx = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
        float sy = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
        o2[idx] = __floats2half2_rn(sx, sy);
        if (idx == 0 && (total_elems & 1)) {
            int64_t tail = total_elems - 1;
            float gv = __half2float(gate[tail]);
            float uv = __half2float(up[tail]);
            out[tail] = __float2half((gv / (1.0f + expf(-gv))) * uv);
        }
        return;
    }
    if (idx < total_elems &&
        (((reinterpret_cast<uintptr_t>(gate) & 3) != 0) ||
         ((reinterpret_cast<uintptr_t>(up) & 3) != 0) ||
         ((reinterpret_cast<uintptr_t>(out) & 3) != 0))) {
        float gv = __half2float(gate[idx]);
        float uv = __half2float(up[idx]);
        out[idx] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

}  // namespace

extern "C" {

es_status_t es_rmsnorm_f16(
    const void* x, const void* weight, void* residual, void* out,
    int32_t rows, int32_t hidden_dim, float eps,
    int32_t add_residual, int32_t unit_offset, es_stream_t stream)
{
    if (!x || !out || hidden_dim <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int threads = 256;
    if (hidden_dim < threads) {
        threads = ((hidden_dim + 31) / 32) * 32;
    }
    rmsnorm_f16_kernel<<<(unsigned)rows, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const half*)weight, (half*)residual, (half*)out,
        hidden_dim, eps, add_residual, unit_offset);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_rope_yarn_f16(
    void* q, void* k, const int32_t* d_positions,
    int32_t rows, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t rotary_dim, float base_theta,
    float yarn_scale, float yarn_attn_factor, float beta_fast,
    float beta_slow, int32_t orig_max_pos, es_stream_t stream)
{
    if (!q || num_q_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 ||
        rotary_dim > head_dim || (rotary_dim & 1) != 0 || base_theta <= 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int32_t half_rot = rotary_dim >> 1;
    if (half_rot > 1024) return ES_ERR_INVALID_ARG;

    float log_base = logf(base_theta);
    float orig_f = (orig_max_pos > 0) ? (float)orig_max_pos : 32768.0f;
    float bf = (beta_fast > 0.0f) ? beta_fast : 32.0f;
    float bs = (beta_slow > 0.0f) ? beta_slow : 1.0f;
    float low_dim = ((float)rotary_dim * logf(orig_f / (bf * 2.0f * ES_PI))) / (2.0f * log_base);
    float high_dim = ((float)rotary_dim * logf(orig_f / (bs * 2.0f * ES_PI))) / (2.0f * log_base);

    int32_t max_heads = num_q_heads > num_kv_heads ? num_q_heads : num_kv_heads;
    dim3 grid((unsigned)rows, (unsigned)max_heads, 1);
    dim3 block((unsigned)half_rot, 1, 1);
    rope_yarn_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (half*)q, (half*)k, d_positions, num_q_heads, num_kv_heads,
        head_dim, rotary_dim, base_theta, yarn_scale, yarn_attn_factor,
        low_dim, high_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_swiglu_f16(
    const void* gate, const void* up, void* out,
    int32_t rows, int32_t inter_dim, es_stream_t stream)
{
    if (!gate || !up || !out || inter_dim <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int64_t total = (int64_t)rows * inter_dim;
    bool aligned = ((total & 1) == 0) &&
                   ((reinterpret_cast<uintptr_t>(gate) & 3) == 0) &&
                   ((reinterpret_cast<uintptr_t>(up) & 3) == 0) &&
                   ((reinterpret_cast<uintptr_t>(out) & 3) == 0);
    int64_t work = aligned ? (total >> 1) : total;
    int threads = 256;
    int64_t blocks = (work + threads - 1) / threads;
    swiglu_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)gate, (const half*)up, (half*)out, total);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
