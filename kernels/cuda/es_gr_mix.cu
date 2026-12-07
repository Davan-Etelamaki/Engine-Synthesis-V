#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ float gr_block_sum(float val, float* sh_warps, int num_warps) {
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

__global__ void gr_mix_kernel(
    const half* __restrict__ x,
    const float* __restrict__ proj_h,
    const float* __restrict__ upx_h,
    const float* __restrict__ w_h,
    float rms_eps,
    float* __restrict__ dots,
    float* __restrict__ post_out,
    half* __restrict__ mixed_out,
    const half* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    int32_t hidden_dim,
    int32_t proj_m)
{
    __shared__ float sh_warps[32];
    __shared__ float sh_gates[64];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t row_off = (int64_t)row * hidden_dim;

    // 1. Block-wide RMSNorm energy over full hidden_dim
    float local_sq = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float xv = __half2float(x[row_off + d]);
        float yp = y_prev ? __half2float(y_prev[row_off + d]) : 0.0f;
        float v = xv + yp;
        local_sq += v * v;
    }
    float total_sq = gr_block_sum(local_sq, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

    // 2. Dynamic hyperconnection gate projection (dots[row, m]) when proj_h & proj_m > 0
    int m_lim = (proj_h && proj_m > 0) ? (proj_m < 64 ? proj_m : 64) : 0;
    for (int m = 0; m < m_lim; ++m) {
        float local_dot = 0.0f;
        const float* p_row = proj_h + (int64_t)m * hidden_dim;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float xv = __half2float(x[row_off + d]);
            float yp = y_prev ? __half2float(y_prev[row_off + d]) : 0.0f;
            float norm = (xv + yp) * inv_rms * (w_h ? w_h[d] : 1.0f);
            local_dot += norm * p_row[d];
        }
        float dsum = gr_block_sum(local_dot, sh_warps, num_warps);
        float gate = tanhf(dsum / (float)hidden_dim);
        if (tid == 0) {
            sh_gates[m] = gate;
            if (dots) {
                dots[(int64_t)row * proj_m + m] = gate;
            }
        }
        __syncthreads();
    }

    // 3. Mix normalized residual with hyperconnection up-projection + ping-pong post slot
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float xv = __half2float(x[row_off + d]);
        float yp = y_prev ? __half2float(y_prev[row_off + d]) : 0.0f;
        float pp = post_prev ? post_prev[row_off + d] : 0.0f;
        float w = w_h ? w_h[d] : 1.0f;
        float norm = (xv + yp) * inv_rms * w;

        float hc_mix = 0.0f;
        if (upx_h && m_lim > 0) {
            for (int m = 0; m < m_lim; ++m) {
                hc_mix += sh_gates[m] * upx_h[(int64_t)m * hidden_dim + d];
            }
        }
        float out_val = norm + pp * w + hc_mix;
        if (post_out) post_out[row_off + d] = out_val;
        if (mixed_out) mixed_out[row_off + d] = __float2half(out_val);
    }
}

__global__ void hc_expand_f32_kernel(
    const half* __restrict__ x_f16,
    float* __restrict__ streams_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t use_vec2)
{
    int64_t r = (int64_t)blockIdx.y;
    if (use_vec2) {
        int32_t d2 = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        int32_t half_d = hidden_dim >> 1;
        if (d2 >= half_d) return;
        const half2* x2 = reinterpret_cast<const half2*>(x_f16 + r * hidden_dim);
        float2 xf = __half22float2(x2[d2]);
        for (int32_t h = 0; h < hc_mult; ++h) {
            float2* dst2 = reinterpret_cast<float2*>(streams_f32 + (r * hc_mult + h) * hidden_dim);
            dst2[d2] = xf;
        }
    } else {
        int32_t d = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (d >= hidden_dim) return;
        float xv = __half2float(x_f16[r * hidden_dim + d]);
        for (int32_t h = 0; h < hc_mult; ++h) {
            streams_f32[(r * hc_mult + h) * hidden_dim + d] = xv;
        }
    }
}

__global__ void gr_apply_f32_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sub_f16,
    const float* __restrict__ post_w,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t use_vec2)
{
    int64_t r = (int64_t)blockIdx.y;
    if (use_vec2) {
        int32_t d2 = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        int32_t half_d = hidden_dim >> 1;
        if (d2 >= half_d) return;
        const half2* s2 = reinterpret_cast<const half2*>(sub_f16 + r * hidden_dim);
        float2 sf = __half22float2(s2[d2]);
        for (int32_t h = 0; h < hc_mult; ++h) {
            float pw = post_w[r * hc_mult + h];
            float2* dst2 = reinterpret_cast<float2*>(streams_f32 + (r * hc_mult + h) * hidden_dim);
            float2 cur = dst2[d2];
            cur.x = fmaf(pw, sf.x, cur.x);
            cur.y = fmaf(pw, sf.y, cur.y);
            dst2[d2] = cur;
        }
    } else {
        int32_t d = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (d >= hidden_dim) return;
        float sv = __half2float(sub_f16[r * hidden_dim + d]);
        for (int32_t h = 0; h < hc_mult; ++h) {
            float pw = post_w[r * hc_mult + h];
            int64_t idx = (r * hc_mult + h) * hidden_dim + d;
            streams_f32[idx] = fmaf(pw, sv, streams_f32[idx]);
        }
    }
}

__device__ __forceinline__ float gr_warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    }
    return v;
}

__device__ void gr_compute_rmr(
    const float* __restrict__ s_row,
    float* sh_rmr,
    float* sh_warps,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps)
{
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;
    bool vec4_ok = ((hidden_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(s_row) & 15) == 0);
    int d4 = hidden_dim >> 2;

    for (int32_t h = 0; h < hc_mult; ++h) {
        const float* sh = s_row + (int64_t)h * hidden_dim;
        float sq = 0.0f;
        if (vec4_ok) {
            const float4* sh4 = reinterpret_cast<const float4*>(sh);
            for (int c = tid; c < d4; c += blockDim.x) {
                float4 v = sh4[c];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        } else {
            for (int d = tid; d < hidden_dim; d += blockDim.x) {
                float v = sh[d];
                sq = fmaf(v, v, sq);
            }
        }
        sq = gr_warp_sum(sq);
        if (lane == 0) sh_warps[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < num_warps) ? sh_warps[lane] : 0.0f;
            tot = gr_warp_sum(tot);
            if (lane == 0) {
                sh_rmr[h] = rsqrtf(tot / (float)hidden_dim + rms_eps);
            }
        }
        __syncthreads();
    }
}

__global__ void gr_mix_down_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ down_w,
    const half* __restrict__ inject_w,
    float rms_eps,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    int32_t total_m)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;

    int r = (int)blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = (int)blockIdx.x * 8 + warp;

    const float* s_row = streams_f32 + (int64_t)r * hc_mult * hidden_dim;
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);

    if (j >= total_m) return;

    const half* w_row = (j < lowrank)
        ? (down_w + (int64_t)j * hc_mult * hidden_dim)
        : (inject_w + (int64_t)(j - lowrank) * hc_mult * hidden_dim);

    bool vec2_ok = ((hidden_dim & 1) == 0) &&
                   ((reinterpret_cast<uintptr_t>(s_row) & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 3) == 0) &&
                   (!hc_norm_w || ((reinterpret_cast<uintptr_t>(hc_norm_w) & 3) == 0));

    float dot = 0.0f;
    if (vec2_ok) {
        int d2_lim = hidden_dim >> 1;
        for (int32_t h = 0; h < hc_mult; ++h) {
            float rmr = sh_rmr[h];
            const float2* s2 = reinterpret_cast<const float2*>(s_row + (int64_t)h * hidden_dim);
            const half2* w2 = reinterpret_cast<const half2*>(w_row + (int64_t)h * hidden_dim);
            const half2* nw2 = hc_norm_w ? reinterpret_cast<const half2*>(hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
            float h_dot = 0.0f;
            for (int c = lane; c < d2_lim; c += 32) {
                float2 sv = s2[c];
                float2 wv = __half22float2(w2[c]);
                float2 nw = nw2 ? __half22float2(nw2[c]) : make_float2(0.0f, 0.0f);
                float n0 = sv.x * (1.0f + nw.x);
                float n1 = sv.y * (1.0f + nw.y);
                h_dot = fmaf(n0, wv.x, fmaf(n1, wv.y, h_dot));
            }
            dot = fmaf(rmr, h_dot, dot);
        }
    } else {
        for (int32_t h = 0; h < hc_mult; ++h) {
            float rmr = sh_rmr[h];
            const float* sh = s_row + (int64_t)h * hidden_dim;
            const half* wh = w_row + (int64_t)h * hidden_dim;
            const half* nwh = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
            float h_dot = 0.0f;
            for (int d = lane; d < hidden_dim; d += 32) {
                float nw = nwh ? (1.0f + __half2float(nwh[d])) : 1.0f;
                h_dot = fmaf(sh[d] * nw, __half2float(wh[d]), h_dot);
            }
            dot = fmaf(rmr, h_dot, dot);
        }
    }

    dot = gr_warp_sum(dot);
    if (lane == 0) {
        float scaled = dot / (float)hc_mult;
        if (j < lowrank) {
            t_out[(int64_t)r * lowrank + j] = scaled / (1.0f + expf(-scaled));
        } else if (post_out) {
            post_out[(int64_t)r * hc_mult + (j - lowrank)] = 2.0f / (1.0f + expf(-scaled));
        }
    }
}

__global__ void gr_mix_up_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ up_w,
    const float* __restrict__ t_in,
    float rms_eps,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;
    float* sh_t = sh_warps + 8;

    int r = (int)blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = (int)blockIdx.x * 8 + warp;

    const float* s_row = streams_f32 + (int64_t)r * hc_mult * hidden_dim;
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);

    const float* t_row = t_in + (int64_t)r * lowrank;
    for (int i = threadIdx.x; i < lowrank; i += blockDim.x) {
        sh_t[i] = t_row[i];
    }
    __syncthreads();

    if (d >= hidden_dim) return;

    bool vec2_lr = ((lowrank & 1) == 0) && ((reinterpret_cast<uintptr_t>(up_w) & 3) == 0);
    int lr2 = lowrank >> 1;
    float mixed_sum = 0.0f;

    for (int32_t h = 0; h < hc_mult; ++h) {
        const half* up_row = up_w + ((int64_t)h * hidden_dim + d) * lowrank;
        float g_acc = 0.0f;
        if (vec2_lr) {
            const half2* u2 = reinterpret_cast<const half2*>(up_row);
            const float2* t2 = reinterpret_cast<const float2*>(sh_t);
            for (int i = lane; i < lr2; i += 32) {
                float2 uv = __half22float2(u2[i]);
                float2 tv = t2[i];
                g_acc = fmaf(tv.x, uv.x, fmaf(tv.y, uv.y, g_acc));
            }
        } else {
            for (int i = lane; i < lowrank; i += 32) {
                g_acc = fmaf(sh_t[i], __half2float(up_row[i]), g_acc);
            }
        }
        g_acc = gr_warp_sum(g_acc);
        if (lane == 0) {
            float gate = 1.0f / (1.0f + expf(-g_acc));
            float nw = hc_norm_w ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d])) : 1.0f;
            float normed = s_row[(int64_t)h * hidden_dim + d] * sh_rmr[h] * nw;
            mixed_sum = fmaf(gate, normed, mixed_sum);
        }
    }

    if (lane == 0) {
        mixed_f16[(int64_t)r * hidden_dim + d] = __float2half_rn(mixed_sum / (float)hc_mult);
    }
}

__global__ void gr_mix_single_block_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ down_w,
    const half* __restrict__ up_w,
    const half* __restrict__ inject_w,
    float rms_eps,
    float* __restrict__ post_out,
    half* __restrict__ mixed_f16,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank)
{
    extern __shared__ float smem[];
    float* sh_rmr = smem;
    float* sh_warps = smem + hc_mult;
    float* sh_t = sh_warps + 16;

    int r = (int)blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = blockDim.x >> 5;

    const float* s_row = streams_f32 + (int64_t)r * hc_mult * hidden_dim;
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);

    int total_m = lowrank + (inject_w && post_out ? hc_mult : 0);
    for (int j = warp; j < total_m; j += num_warps) {
        const half* w_row = (j < lowrank)
            ? (down_w + (int64_t)j * hc_mult * hidden_dim)
            : (inject_w + (int64_t)(j - lowrank) * hc_mult * hidden_dim);
        float dot = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            float rmr = sh_rmr[h];
            const float* sh = s_row + (int64_t)h * hidden_dim;
            const half* wh = w_row + (int64_t)h * hidden_dim;
            const half* nwh = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
            float h_dot = 0.0f;
            for (int d = lane; d < hidden_dim; d += 32) {
                float nw = nwh ? (1.0f + __half2float(nwh[d])) : 1.0f;
                h_dot = fmaf(sh[d] * nw, __half2float(wh[d]), h_dot);
            }
            dot = fmaf(rmr, h_dot, dot);
        }
        dot = gr_warp_sum(dot);
        if (lane == 0) {
            float scaled = dot / (float)hc_mult;
            if (j < lowrank) {
                sh_t[j] = scaled / (1.0f + expf(-scaled));
            } else if (post_out) {
                post_out[(int64_t)r * hc_mult + (j - lowrank)] = 2.0f / (1.0f + expf(-scaled));
            }
        }
    }
    __syncthreads();

    bool vec2_lr = ((lowrank & 1) == 0) && ((reinterpret_cast<uintptr_t>(up_w) & 3) == 0);
    int lr2 = lowrank >> 1;
    for (int d = warp; d < hidden_dim; d += num_warps) {
        float mixed_sum = 0.0f;
        for (int32_t h = 0; h < hc_mult; ++h) {
            const half* up_row = up_w + ((int64_t)h * hidden_dim + d) * lowrank;
            float g_acc = 0.0f;
            if (vec2_lr) {
                const half2* u2 = reinterpret_cast<const half2*>(up_row);
                const float2* t2 = reinterpret_cast<const float2*>(sh_t);
                for (int i = lane; i < lr2; i += 32) {
                    float2 uv = __half22float2(u2[i]);
                    float2 tv = t2[i];
                    g_acc = fmaf(tv.x, uv.x, fmaf(tv.y, uv.y, g_acc));
                }
            } else {
                for (int i = lane; i < lowrank; i += 32) {
                    g_acc = fmaf(sh_t[i], __half2float(up_row[i]), g_acc);
                }
            }
            g_acc = gr_warp_sum(g_acc);
            if (lane == 0) {
                float gate = 1.0f / (1.0f + expf(-g_acc));
                float nw = hc_norm_w ? (1.0f + __half2float(hc_norm_w[(int64_t)h * hidden_dim + d])) : 1.0f;
                float normed = s_row[(int64_t)h * hidden_dim + d] * sh_rmr[h] * nw;
                mixed_sum = fmaf(gate, normed, mixed_sum);
            }
        }
        if (lane == 0) {
            mixed_f16[(int64_t)r * hidden_dim + d] = __float2half_rn(mixed_sum / (float)hc_mult);
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_gr_mix(
    const void* x, const void* proj_h, const void* upx_h, const void* w_h,
    float rms_eps, void* dots, void* post_out, void* mixed_out,
    const void* y_prev, const void* post_prev,
    int32_t rows, int32_t hidden_dim, int32_t proj_m, es_stream_t stream)
{
    if (!x || hidden_dim <= 0) return ES_ERR_INVALID_ARG;
    if (post_out && post_prev && post_out == post_prev) return ES_ERR_INVALID_ARG;  // no-alias fence
    if (rows <= 0) return ES_OK;
    int threads = 256;
    if (hidden_dim < threads) {
        threads = ((hidden_dim + 31) / 32) * 32;
    }
    gr_mix_kernel<<<(unsigned)rows, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const float*)proj_h, (const float*)upx_h, (const float*)w_h,
        rms_eps, (float*)dots, (float*)post_out, (half*)mixed_out,
        (const half*)y_prev, (const float*)post_prev, hidden_dim, proj_m);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_hc_expand_f32(
    const void* x_f16, float* streams_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream)
{
    if (!x_f16 || !streams_f32 || hidden_dim <= 0 || hc_mult <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int32_t use_vec2 = (((hidden_dim & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(x_f16) & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(streams_f32) & 7) == 0)) ? 1 : 0;
    int32_t work = use_vec2 ? (hidden_dim >> 1) : hidden_dim;
    int threads = 256;
    dim3 grid((unsigned)((work + threads - 1) / threads), (unsigned)rows, 1);
    hc_expand_f32_kernel<<<grid, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        (const half*)x_f16, streams_f32, rows, hidden_dim, hc_mult, use_vec2);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gr_apply_f32(
    float* streams_f32, const void* sub_f16, const float* post_w,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, es_stream_t stream)
{
    if (!streams_f32 || !sub_f16 || !post_w || hidden_dim <= 0 || hc_mult <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    int32_t use_vec2 = (((hidden_dim & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(sub_f16) & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(streams_f32) & 7) == 0)) ? 1 : 0;
    int32_t work = use_vec2 ? (hidden_dim >> 1) : hidden_dim;
    int threads = 256;
    dim3 grid((unsigned)((work + threads - 1) / threads), (unsigned)rows, 1);
    gr_apply_f32_kernel<<<grid, (unsigned)threads, 0, (cudaStream_t)stream>>>(
        streams_f32, (const half*)sub_f16, post_w, hidden_dim, hc_mult, use_vec2);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gr_mix_f32(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, const void* inject_w, float rms_eps, float* post_out,
    void* mixed_f16, void* dots_f32, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    if (!streams_f32 || !down_w || !up_w || !mixed_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (dots_f32) {
        int32_t total_m = lowrank + (inject_w && post_out ? hc_mult : 0);
        dim3 down_grid((unsigned)((total_m + 7) / 8), (unsigned)rows, 1);
        size_t down_smem = (size_t)(hc_mult + 8) * sizeof(float);
        gr_mix_down_kernel<<<down_grid, 256, down_smem, cu_stream>>>(
            streams_f32, (const half*)hc_norm_w, (const half*)down_w, (const half*)inject_w,
            rms_eps, post_out, (float*)dots_f32, hidden_dim, hc_mult, lowrank, total_m);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

        dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)rows, 1);
        size_t up_smem = (size_t)(hc_mult + 8 + lowrank) * sizeof(float);
        if (up_smem > 48000) {
            cudaFuncSetAttribute(gr_mix_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)up_smem);
        }
        gr_mix_up_kernel<<<up_grid, 256, up_smem, cu_stream>>>(
            streams_f32, (const half*)hc_norm_w, (const half*)up_w, (const float*)dots_f32,
            rms_eps, (half*)mixed_f16, hidden_dim, hc_mult, lowrank);
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    size_t smem = (size_t)(hc_mult + 16 + lowrank) * sizeof(float);
    if (smem > 48000) {
        cudaFuncSetAttribute(gr_mix_single_block_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    gr_mix_single_block_kernel<<<(unsigned)rows, 512, smem, cu_stream>>>(
        streams_f32, (const half*)hc_norm_w, (const half*)down_w, (const half*)up_w,
        (const half*)inject_w, rms_eps, post_out, (half*)mixed_f16, hidden_dim, hc_mult, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_hc_collapse_f16(
    const float* streams_f32, const void* hc_norm_w, const void* down_w,
    const void* up_w, float rms_eps, void* out_f16, int32_t rows,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    if (!streams_f32 || !down_w || !up_w || !out_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    size_t smem = (size_t)(hc_mult + 16 + lowrank) * sizeof(float);
    if (smem > 48000) {
        cudaFuncSetAttribute(gr_mix_single_block_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    gr_mix_single_block_kernel<<<(unsigned)rows, 512, smem, (cudaStream_t)stream>>>(
        streams_f32, (const half*)hc_norm_w, (const half*)down_w, (const half*)up_w,
        nullptr, rms_eps, nullptr, (half*)out_f16, hidden_dim, hc_mult, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
