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
        // YaRN blend per exllamav3/util/rope.py: low-frequency dims (high pair
        // index, gamma->1) interpolate toward freq/scale; high-frequency dims
        // (gamma->0) keep the original freq. (Was inverted: gamma weighted the
        // scaled term onto high frequencies.)
        float denom = fmaxf(high_freq_dim - low_freq_dim, 1e-5f);
        float gamma = fminf(fmaxf(((float)pair - low_freq_dim) / denom, 0.0f), 1.0f);
        inv_freq = gamma * (freq / yarn_scale) + (1.0f - gamma) * freq;
    }

    float angle = (float)pos * inv_freq;
    float c = cosf(angle) * yarn_attn_factor;
    float s = sinf(angle) * yarn_attn_factor;

    // Rotate Q head (grid.y spans max(q,kv) heads; guard avoids OOB rows when kv > q)
    if (h < num_q_heads) {
        int64_t q_off = ((int64_t)row * num_q_heads + h) * head_dim;
        float q0 = __half2float(q[q_off + pair]);
        float q1 = __half2float(q[q_off + pair + half_rot]);
        q[q_off + pair] = __float2half(q0 * c - q1 * s);
        q[q_off + pair + half_rot] = __float2half(q1 * c + q0 * s);
    }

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

__global__ void embed_lookup_f16_kernel(
    const int32_t* __restrict__ d_token_ids,
    const half* __restrict__ embed_w,
    half* __restrict__ out,
    int32_t hidden_dim,
    int32_t vocab_size)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int32_t tok = d_token_ids[row];
    half* out_row = out + (int64_t)row * hidden_dim;
    bool valid = (tok >= 0 && tok < vocab_size);
    const half* src_row = valid ? (embed_w + (int64_t)tok * hidden_dim) : nullptr;

    if ((hidden_dim & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(out_row) & 15) == 0) &&
        (!valid || ((reinterpret_cast<uintptr_t>(src_row) & 15) == 0))) {
        int vecs = hidden_dim >> 3;
        uint4* dst4 = reinterpret_cast<uint4*>(out_row);
        const uint4* src4 = reinterpret_cast<const uint4*>(src_row);
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < vecs; i += blockDim.x) {
            dst4[i] = valid ? src4[i] : z;
        }
    } else {
        half zh = __ushort_as_half(0);
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            out_row[d] = valid ? src_row[d] : zh;
        }
    }
}

__global__ void residual_add_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ addend,
    int32_t elems,
    int32_t use_half2)
{
    int32_t idx = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (use_half2) {
        int32_t half_elems = elems >> 1;
        if (idx < half_elems) {
            half2* d2 = reinterpret_cast<half2*>(dst);
            const half2* a2 = reinterpret_cast<const half2*>(addend);
            float2 df = __half22float2(d2[idx]);
            float2 af = __half22float2(a2[idx]);
            d2[idx] = __floats2half2_rn(df.x + af.x, df.y + af.y);
        }
        if (idx == 0 && (elems & 1)) {
            int32_t tail = elems - 1;
            dst[tail] = __float2half_rn(__half2float(dst[tail]) + __half2float(addend[tail]));
        }
    } else if (idx < elems) {
        dst[idx] = __float2half_rn(__half2float(dst[idx]) + __half2float(addend[idx]));
    }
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

    float sq_sum = 0.0f;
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
}

// Grouped RMSNorm reading FP32 streams [rows_total, group_dim] laid out as
// [row][group] and writing FP16. Slice s belongs to group s % num_groups,
// selecting weight[g * group_dim + d]. Combines the per-stream f32->f16 cast
// with the groupwise norm (Qwen4Exp MTP pre_fc_norm_hidden, 4 x hidden).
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
    const half* w_ptr = weight + (slice_idx % num_groups) * (int64_t)group_dim;

    float sq_sum = 0.0f;
    for (int d = tid; d < group_dim; d += blockDim.x) {
        float v = row_ptr[d];
        sq_sum += v * v;
    }

    float total_sq = norm_block_sum(sq_sum, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_sq / (float)group_dim + eps);
    float bias = unit_offset ? 1.0f : 0.0f;

    for (int d = tid; d < group_dim; d += blockDim.x) {
        float v = row_ptr[d];
        float w = weight ? (__half2float(w_ptr[d]) + bias) : 1.0f;
        out_ptr[d] = __float2half_rn(v * inv_rms * w);
    }
}

__global__ void cast_f16_to_f32_kernel(
    const half* __restrict__ src,
    float* __restrict__ dst,
    int32_t elems,
    int32_t use_vec2)
{
    int32_t idx = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (use_vec2) {
        int32_t half_elems = elems >> 1;
        if (idx < half_elems) {
            const half2* s2 = reinterpret_cast<const half2*>(src);
            float2* d2 = reinterpret_cast<float2*>(dst);
            d2[idx] = __half22float2(s2[idx]);
        }
        if (idx == 0 && (elems & 1)) {
            int32_t tail = elems - 1;
            dst[tail] = __half2float(src[tail]);
        }
    } else if (idx < elems) {
        dst[idx] = __half2float(src[idx]);
    }
}

__global__ void attn_sigmoid_gate_f16_kernel(
    const half* __restrict__ q_interleaved,
    const half* __restrict__ attn_in,
    half* __restrict__ attn_out,
    int64_t total_elems,
    int32_t head_dim,
    int32_t use_vec2)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (use_vec2) {
        int64_t half_total = total_elems >> 1;
        if (idx >= half_total) return;
        int32_t hd2 = head_dim >> 1;
        int64_t head_idx = idx / hd2;
        int32_t d2 = (int32_t)(idx - head_idx * hd2);
        const half2* q2 = reinterpret_cast<const half2*>(q_interleaved);
        const half2* in2 = reinterpret_cast<const half2*>(attn_in);
        half2* out2 = reinterpret_cast<half2*>(attn_out);
        float2 gf = __half22float2(q2[(head_idx * 2 + 1) * hd2 + d2]);
        float2 vf = __half22float2(in2[idx]);
        float s0 = 1.0f / (1.0f + expf(-gf.x));
        float s1 = 1.0f / (1.0f + expf(-gf.y));
        out2[idx] = __floats2half2_rn(vf.x * s0, vf.y * s1);
    } else {
        if (idx >= total_elems) return;
        int64_t head_idx = idx / head_dim;
        int32_t d = (int32_t)(idx - head_idx * head_dim);
        float g = __half2float(q_interleaved[(head_idx * 2 + 1) * head_dim + d]);
        float v = __half2float(attn_in[idx]);
        attn_out[idx] = __float2half_rn(v / (1.0f + expf(-g)));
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
    float low_dim = floorf(((float)rotary_dim * logf(orig_f / (bf * 2.0f * ES_PI))) / (2.0f * log_base));
    float high_dim = ceilf(((float)rotary_dim * logf(orig_f / (bs * 2.0f * ES_PI))) / (2.0f * log_base));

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

es_status_t es_embed_lookup_f16(
    const int32_t* d_token_ids, const void* embed_w, void* out,
    int32_t rows, int32_t hidden_dim, int32_t vocab_size, es_stream_t stream)
{
    if (!d_token_ids || !embed_w || !out || hidden_dim <= 0 || vocab_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int threads = 256;
    if (hidden_dim < threads) {
        threads = ((hidden_dim + 31) / 32) * 32;
    }
    embed_lookup_f16_kernel<<<(unsigned)rows, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        d_token_ids, (const half*)embed_w, (half*)out, hidden_dim, vocab_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_residual_add_f16(
    void* dst, const void* addend, int32_t elems, es_stream_t stream)
{
    if (!dst || !addend || elems < 0) return ES_ERR_INVALID_ARG;
    if (elems == 0) return ES_OK;
    int32_t use_half2 = (((reinterpret_cast<uintptr_t>(dst) & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(addend) & 3) == 0) &&
                         (elems >= 2)) ? 1 : 0;
    int32_t work = use_half2 ? (elems >> 1) : elems;
    int threads = 256;
    int blocks = (work + threads - 1) / threads;
    residual_add_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (half*)dst, (const half*)addend, elems, use_half2);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

// dst[row*hidden + i] += gate[row] * addend[row*hidden + i]
// gate[row] is a device-resident f32 (MoE shared-expert sigmoid gate).
__global__ void gate_scaled_residual_add_f16_kernel(
    half* __restrict__ dst,
    const half* __restrict__ addend,
    const float* __restrict__ gate_row,
    int64_t work,
    int32_t hidden_dim,
    int32_t use_half2)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= work) return;
    if (use_half2) {
        int64_t elem = idx * 2;                     // hidden_dim is even -> same row
        float g = __ldg(gate_row + elem / hidden_dim);
        half2* d2 = reinterpret_cast<half2*>(dst);
        const half2* a2 = reinterpret_cast<const half2*>(addend);
        float2 df = __half22float2(d2[idx]);
        float2 af = __half22float2(a2[idx]);
        d2[idx] = __floats2half2_rn(df.x + g * af.x, df.y + g * af.y);
    } else {
        float g = __ldg(gate_row + idx / hidden_dim);
        dst[idx] = __float2half_rn(__half2float(dst[idx]) + g * __half2float(addend[idx]));
    }
}

es_status_t es_gate_scaled_residual_add_f16(
    void* dst, const void* addend, const float* gate_row,
    int32_t rows, int32_t hidden_dim, es_stream_t stream)
{
    if (!dst || !addend || !gate_row || rows <= 0 || hidden_dim <= 0) return ES_ERR_INVALID_ARG;
    int64_t elems = (int64_t)rows * (int64_t)hidden_dim;
    int32_t use_half2 = (((reinterpret_cast<uintptr_t>(dst) & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(addend) & 3) == 0) &&
                         ((hidden_dim % 2) == 0)) ? 1 : 0;
    int64_t work = use_half2 ? (elems >> 1) : elems;
    int threads = 256;
    int64_t blocks = (work + threads - 1) / threads;
    gate_scaled_residual_add_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (half*)dst, (const half*)addend, gate_row, work, hidden_dim, use_half2);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_rmsnorm_per_head_f16(
    void* x, const void* weight, int32_t rows, int32_t num_heads,
    int32_t head_dim, float eps, int32_t unit_offset, es_stream_t stream)
{
    if (!x || num_heads <= 0 || head_dim <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int64_t total_slices = (int64_t)rows * num_heads;
    int threads = 256;
    if (head_dim < threads) {
        threads = ((head_dim + 31) / 32) * 32;
    }
    rmsnorm_per_head_f16_kernel<<<(unsigned)total_slices, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (half*)x, (const half*)weight, head_dim, eps, unit_offset);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_rmsnorm_grouped_f32_f16(
    const void* x, const void* weight, void* out_f16, int32_t rows_total,
    int32_t num_groups, int32_t group_dim, float eps, int32_t unit_offset,
    es_stream_t stream)
{
    if (!x || !out_f16 || num_groups <= 0 || group_dim <= 0) return ES_ERR_INVALID_ARG;
    if (rows_total <= 0) return ES_OK;
    int threads = 256;
    if (group_dim < threads) {
        threads = ((group_dim + 31) / 32) * 32;
    }
    rmsnorm_grouped_f32_f16_kernel<<<(unsigned)rows_total, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const float*)x, (const half*)weight, (half*)out_f16, group_dim, num_groups, eps, unit_offset);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_cast_f16_to_f32(
    const void* src, float* dst, int32_t elems, es_stream_t stream)
{
    if (!src || !dst || elems < 0) return ES_ERR_INVALID_ARG;
    if (elems == 0) return ES_OK;
    int32_t use_vec2 = (((reinterpret_cast<uintptr_t>(src) & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(dst) & 7) == 0) &&
                        (elems >= 2)) ? 1 : 0;
    int32_t work = use_vec2 ? (elems >> 1) : elems;
    int threads = 256;
    int blocks = (work + threads - 1) / threads;
    cast_f16_to_f32_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)src, dst, elems, use_vec2);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_attn_sigmoid_gate_f16(
    const void* q_interleaved, const void* attn_in, void* attn_out,
    int32_t rows, int32_t num_q_heads, int32_t head_dim, es_stream_t stream)
{
    if (!q_interleaved || !attn_in || !attn_out || num_q_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    int64_t total = (int64_t)rows * num_q_heads * head_dim;
    int32_t use_vec2 = (((head_dim & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(q_interleaved) & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(attn_in) & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(attn_out) & 3) == 0)) ? 1 : 0;
    int64_t work = use_vec2 ? (total >> 1) : total;
    int threads = 256;
    int64_t blocks = (work + threads - 1) / threads;
    attn_sigmoid_gate_f16_kernel<<<(unsigned)blocks, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)q_interleaved, (const half*)attn_in, (half*)attn_out,
        total, head_dim, use_vec2);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
