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
    half* __restrict__ dst,
    const half* __restrict__ src,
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
// 4 warps (128 threads) per block, each warp computes 1 query row.
constexpr int SDPA_WARPS = 4;
constexpr int SDPA_BK = 32;
constexpr int SDPA_MAX_D = 128;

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

__global__ void vision_bf16_to_f16_kernel(
    half* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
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

}  // namespace

extern "C" {

int es_vision_layernorm_f16(
    void* dst_f16, const void* src_f16, const void* w_f16, const void* b_f16,
    int rows, int dim, float eps, void* stream)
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
    void* dst_f16, const void* bias_f16, int rows, int dim, void* stream)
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
    void* dst_f16, const void* add_f16, int n, void* stream)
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
    void* dst_f16, const void* src_f16, int n, void* stream)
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
    int seq_len, int num_heads, int head_dim, void* stream)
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

int es_vision_sdpa_f16(
    void* out_f16, const void* q_f16, const void* k_f16, const void* v_f16,
    int seq_len, int num_heads, int head_dim, void* stream)
{
    if (!out_f16 || !q_f16 || !k_f16 || !v_f16 ||
        seq_len < 0 || num_heads <= 0 || head_dim <= 0 || head_dim > SDPA_MAX_D) {
        return 1;
    }
    if (seq_len == 0) {
        return 0;
    }
    float scale = 1.0f / sqrtf((float)head_dim);
    dim3 block(SDPA_WARPS * 32, 1, 1);
    dim3 grid((unsigned)((seq_len + SDPA_WARPS - 1) / SDPA_WARPS), (unsigned)num_heads, 1);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    vision_sdpa_f16_kernel<<<grid, block, 0, cu_stream>>>(
        (half*)out_f16, (const half*)q_f16, (const half*)k_f16, (const half*)v_f16,
        seq_len, num_heads, head_dim, scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 2;
}

int es_vision_bf16_to_f16(
    void* dst_f16, const void* src_bf16, int n, void* stream)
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
    int seq_len, int hidden_size, void* stream)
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
    void* stream)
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

}  // extern "C"
