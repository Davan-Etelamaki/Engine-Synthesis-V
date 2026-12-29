// Wide residual init/read/write/rmsnorm and clamped squared ReLU kernels for NemoChonk.
#include "es_kernels/nemochonk.h"
#include "common/es_pdl.cuh"
#include "nc_ops_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using namespace es_nc_ops;

__global__ void nc_wide_res_init_f16_kernel(
    const half* __restrict__ embed,
    half* __restrict__ state,
    int32_t num_residuals,
    int32_t hidden_dim)
{
    es_internal::es_pdl_wait();
    int32_t row = (int32_t)blockIdx.x;
    int32_t h = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (h < hidden_dim) {
        half val = embed[(int64_t)row * hidden_dim + h];
        int64_t base = (int64_t)row * num_residuals * hidden_dim + h;
        for (int32_t s = 0; s < num_residuals; ++s) {
            state[base + (int64_t)s * hidden_dim] = val;
        }
    }
    es_internal::es_pdl_trigger();
}

__device__ __forceinline__ void nc_wide_res_read_rmsnorm_f16_body(
    const half* __restrict__ state,
    const float* __restrict__ read_logit,
    const half* __restrict__ norm_weight,
    half* __restrict__ out,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps,
    float* sh_warps,
    float* sh_w)
{
    int32_t row = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t stride = (int32_t)blockDim.x;
    int num_warps = (stride + 31) >> 5;
    int64_t state_row_base = (int64_t)row * num_residuals * hidden_dim;
    int64_t out_row_base = (int64_t)row * hidden_dim;

    if (norm_weight == nullptr) {
        bool raw_vec8 = ((hidden_dim & 7) == 0) &&
                        ((((uintptr_t)(state + state_row_base) |
                           (uintptr_t)(out + out_row_base)) & 15u) == 0);
        if (num_residuals == 3 && raw_vec8) {
            int32_t n_vec = hidden_dim >> 3;
            const uint4* s0_v = reinterpret_cast<const uint4*>(state + state_row_base);
            const uint4* s1_v = s0_v + n_vec;
            const uint4* s2_v = s1_v + n_vec;
            uint4* out_v = reinterpret_cast<uint4*>(out + out_row_base);
            float w0 = nc_sigmoidf(read_logit[0]);
            float w1 = nc_sigmoidf(read_logit[1]);
            float w2 = nc_sigmoidf(read_logit[2]);
            for (int32_t v = tid; v < n_vec; v += stride) {
                uint4 a = s0_v[v];
                uint4 b = s1_v[v];
                uint4 c = s2_v[v];
                float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&a.x));
                float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&b.x));
                float2 c0 = __half22float2(*reinterpret_cast<const half2*>(&c.x));
                half2 o0 = __floats2half2_rn(
                    fmaf(w2, c0.x, fmaf(w1, b0.x, w0 * a0.x)),
                    fmaf(w2, c0.y, fmaf(w1, b0.y, w0 * a0.y)));
                float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&a.y));
                float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&b.y));
                float2 c1 = __half22float2(*reinterpret_cast<const half2*>(&c.y));
                half2 o1 = __floats2half2_rn(
                    fmaf(w2, c1.x, fmaf(w1, b1.x, w0 * a1.x)),
                    fmaf(w2, c1.y, fmaf(w1, b1.y, w0 * a1.y)));
                float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&a.z));
                float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&b.z));
                float2 c2 = __half22float2(*reinterpret_cast<const half2*>(&c.z));
                half2 o2 = __floats2half2_rn(
                    fmaf(w2, c2.x, fmaf(w1, b2.x, w0 * a2.x)),
                    fmaf(w2, c2.y, fmaf(w1, b2.y, w0 * a2.y)));
                float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&a.w));
                float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&b.w));
                float2 c3 = __half22float2(*reinterpret_cast<const half2*>(&c.w));
                half2 o3 = __floats2half2_rn(
                    fmaf(w2, c3.x, fmaf(w1, b3.x, w0 * a3.x)),
                    fmaf(w2, c3.y, fmaf(w1, b3.y, w0 * a3.y)));
                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                out_v[v] = ov;
            }
            return;
        }
        if (num_residuals <= 64) {
            for (int32_t s = tid; s < num_residuals; s += stride) {
                sh_w[s] = nc_sigmoidf(read_logit[s]);
            }
            __syncthreads();
        }
        for (int32_t h = tid; h < hidden_dim; h += stride) {
            float y = 0.0f;
            for (int32_t s = 0; s < num_residuals; ++s) {
                float w = (num_residuals <= 64) ? sh_w[s] : nc_sigmoidf(read_logit[s]);
                y = fmaf(w, __half2float(state[state_row_base + (int64_t)s * hidden_dim + h]), y);
            }
            out[out_row_base + h] = __float2half_rn(y);
        }
        return;
    }

    bool vec8 = ((hidden_dim & 7) == 0) &&
                ((((uintptr_t)(state + state_row_base) |
                   (uintptr_t)norm_weight |
                   (uintptr_t)(out + out_row_base)) & 15u) == 0);

    if (num_residuals == 3 && vec8) {
        int32_t n_vec = hidden_dim >> 3;
        const uint4* s0_v = reinterpret_cast<const uint4*>(state + state_row_base);
        const uint4* s1_v = s0_v + n_vec;
        const uint4* s2_v = s1_v + n_vec;
        const uint4* nw_v = reinterpret_cast<const uint4*>(norm_weight);
        uint4* out_v = reinterpret_cast<uint4*>(out + out_row_base);

        float w0 = nc_sigmoidf(read_logit[0]);
        float w1 = nc_sigmoidf(read_logit[1]);
        float w2 = nc_sigmoidf(read_logit[2]);

        if (n_vec <= stride) {
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
            float ss = 0.0f;
            if (tid < n_vec) {
                uint4 a = s0_v[tid];
                uint4 b = s1_v[tid];
                uint4 c = s2_v[tid];

                float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&a.x));
                float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&b.x));
                float2 c0 = __half22float2(*reinterpret_cast<const half2*>(&c.x));
                y0 = fmaf(w2, c0.x, fmaf(w1, b0.x, w0 * a0.x));
                y1 = fmaf(w2, c0.y, fmaf(w1, b0.y, w0 * a0.y));
                ss = fmaf(y0, y0, ss);
                ss = fmaf(y1, y1, ss);

                float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&a.y));
                float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&b.y));
                float2 c1 = __half22float2(*reinterpret_cast<const half2*>(&c.y));
                y2 = fmaf(w2, c1.x, fmaf(w1, b1.x, w0 * a1.x));
                y3 = fmaf(w2, c1.y, fmaf(w1, b1.y, w0 * a1.y));
                ss = fmaf(y2, y2, ss);
                ss = fmaf(y3, y3, ss);

                float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&a.z));
                float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&b.z));
                float2 c2 = __half22float2(*reinterpret_cast<const half2*>(&c.z));
                y4 = fmaf(w2, c2.x, fmaf(w1, b2.x, w0 * a2.x));
                y5 = fmaf(w2, c2.y, fmaf(w1, b2.y, w0 * a2.y));
                ss = fmaf(y4, y4, ss);
                ss = fmaf(y5, y5, ss);

                float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&a.w));
                float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&b.w));
                float2 c3 = __half22float2(*reinterpret_cast<const half2*>(&c.w));
                y6 = fmaf(w2, c3.x, fmaf(w1, b3.x, w0 * a3.x));
                y7 = fmaf(w2, c3.y, fmaf(w1, b3.y, w0 * a3.y));
                ss = fmaf(y6, y6, ss);
                ss = fmaf(y7, y7, ss);
            }

            float total_ss = nc_block_sum(ss, sh_warps, num_warps);
            float inv_rms = rsqrtf(total_ss / (float)hidden_dim + eps);

            if (tid < n_vec) {
                uint4 nwv = nw_v[tid];
                float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nwv.x));
                float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nwv.y));
                float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nwv.z));
                float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nwv.w));
                half2 o0 = __floats2half2_rn(y0 * inv_rms * n0.x, y1 * inv_rms * n0.y);
                half2 o1 = __floats2half2_rn(y2 * inv_rms * n1.x, y3 * inv_rms * n1.y);
                half2 o2 = __floats2half2_rn(y4 * inv_rms * n2.x, y5 * inv_rms * n2.y);
                half2 o3 = __floats2half2_rn(y6 * inv_rms * n3.x, y7 * inv_rms * n3.y);

                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                out_v[tid] = ov;
            }
            return;
        }

        float ss = 0.0f;
        for (int32_t v = tid; v < n_vec; v += stride) {
            uint4 a = s0_v[v];
            uint4 b = s1_v[v];
            uint4 c = s2_v[v];

            float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&a.x));
            float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&b.x));
            float2 c0 = __half22float2(*reinterpret_cast<const half2*>(&c.x));
            float y0 = fmaf(w2, c0.x, fmaf(w1, b0.x, w0 * a0.x));
            float y1 = fmaf(w2, c0.y, fmaf(w1, b0.y, w0 * a0.y));
            ss = fmaf(y0, y0, ss);
            ss = fmaf(y1, y1, ss);

            float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&a.y));
            float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&b.y));
            float2 c1 = __half22float2(*reinterpret_cast<const half2*>(&c.y));
            float y2 = fmaf(w2, c1.x, fmaf(w1, b1.x, w0 * a1.x));
            float y3 = fmaf(w2, c1.y, fmaf(w1, b1.y, w0 * a1.y));
            ss = fmaf(y2, y2, ss);
            ss = fmaf(y3, y3, ss);

            float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&a.z));
            float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&b.z));
            float2 c2 = __half22float2(*reinterpret_cast<const half2*>(&c.z));
            float y4 = fmaf(w2, c2.x, fmaf(w1, b2.x, w0 * a2.x));
            float y5 = fmaf(w2, c2.y, fmaf(w1, b2.y, w0 * a2.y));
            ss = fmaf(y4, y4, ss);
            ss = fmaf(y5, y5, ss);

            float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&a.w));
            float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&b.w));
            float2 c3 = __half22float2(*reinterpret_cast<const half2*>(&c.w));
            float y6 = fmaf(w2, c3.x, fmaf(w1, b3.x, w0 * a3.x));
            float y7 = fmaf(w2, c3.y, fmaf(w1, b3.y, w0 * a3.y));
            ss = fmaf(y6, y6, ss);
            ss = fmaf(y7, y7, ss);
        }

        float total_ss = nc_block_sum(ss, sh_warps, num_warps);
        float inv_rms = rsqrtf(total_ss / (float)hidden_dim + eps);

        for (int32_t v = tid; v < n_vec; v += stride) {
            uint4 a = s0_v[v];
            uint4 b = s1_v[v];
            uint4 c = s2_v[v];
            uint4 nwv = nw_v[v];

            float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&a.x));
            float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&b.x));
            float2 c0 = __half22float2(*reinterpret_cast<const half2*>(&c.x));
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nwv.x));
            float y0 = fmaf(w2, c0.x, fmaf(w1, b0.x, w0 * a0.x));
            float y1 = fmaf(w2, c0.y, fmaf(w1, b0.y, w0 * a0.y));
            half2 o0 = __floats2half2_rn(y0 * inv_rms * n0.x, y1 * inv_rms * n0.y);

            float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&a.y));
            float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&b.y));
            float2 c1 = __half22float2(*reinterpret_cast<const half2*>(&c.y));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nwv.y));
            float y2 = fmaf(w2, c1.x, fmaf(w1, b1.x, w0 * a1.x));
            float y3 = fmaf(w2, c1.y, fmaf(w1, b1.y, w0 * a1.y));
            half2 o1 = __floats2half2_rn(y2 * inv_rms * n1.x, y3 * inv_rms * n1.y);

            float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&a.z));
            float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&b.z));
            float2 c2 = __half22float2(*reinterpret_cast<const half2*>(&c.z));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nwv.z));
            float y4 = fmaf(w2, c2.x, fmaf(w1, b2.x, w0 * a2.x));
            float y5 = fmaf(w2, c2.y, fmaf(w1, b2.y, w0 * a2.y));
            half2 o2 = __floats2half2_rn(y4 * inv_rms * n2.x, y5 * inv_rms * n2.y);

            float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&a.w));
            float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&b.w));
            float2 c3 = __half22float2(*reinterpret_cast<const half2*>(&c.w));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nwv.w));
            float y6 = fmaf(w2, c3.x, fmaf(w1, b3.x, w0 * a3.x));
            float y7 = fmaf(w2, c3.y, fmaf(w1, b3.y, w0 * a3.y));
            half2 o3 = __floats2half2_rn(y6 * inv_rms * n3.x, y7 * inv_rms * n3.y);

            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov.z = *reinterpret_cast<const uint32_t*>(&o2);
            ov.w = *reinterpret_cast<const uint32_t*>(&o3);
            out_v[v] = ov;
        }
        return;
    }

    if (num_residuals <= 64) {
        for (int32_t s = tid; s < num_residuals; s += stride) {
            sh_w[s] = nc_sigmoidf(read_logit[s]);
        }
        __syncthreads();
    }

    if (vec8) {
        int32_t n_vec = hidden_dim >> 3;
        const uint4* state_v = reinterpret_cast<const uint4*>(state + state_row_base);
        const uint4* nw_v = reinterpret_cast<const uint4*>(norm_weight);
        uint4* out_v = reinterpret_cast<uint4*>(out + out_row_base);

        float ss = 0.0f;
        for (int32_t v = tid; v < n_vec; v += stride) {
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
            for (int32_t s = 0; s < num_residuals; ++s) {
                float w = (num_residuals <= 64) ? sh_w[s] : nc_sigmoidf(read_logit[s]);
                uint4 sv = state_v[(int64_t)s * n_vec + v];
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
                float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
                y0 = fmaf(w, f0.x, y0);
                y1 = fmaf(w, f0.y, y1);
                y2 = fmaf(w, f1.x, y2);
                y3 = fmaf(w, f1.y, y3);
                y4 = fmaf(w, f2.x, y4);
                y5 = fmaf(w, f2.y, y5);
                y6 = fmaf(w, f3.x, y6);
                y7 = fmaf(w, f3.y, y7);
            }
            ss += y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3 +
                  y4 * y4 + y5 * y5 + y6 * y6 + y7 * y7;
        }

        float total_ss = nc_block_sum(ss, sh_warps, num_warps);
        float inv_rms = rsqrtf(total_ss / (float)hidden_dim + eps);

        for (int32_t v = tid; v < n_vec; v += stride) {
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
            for (int32_t s = 0; s < num_residuals; ++s) {
                float w = (num_residuals <= 64) ? sh_w[s] : nc_sigmoidf(read_logit[s]);
                uint4 sv = state_v[(int64_t)s * n_vec + v];
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
                float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
                y0 = fmaf(w, f0.x, y0);
                y1 = fmaf(w, f0.y, y1);
                y2 = fmaf(w, f1.x, y2);
                y3 = fmaf(w, f1.y, y3);
                y4 = fmaf(w, f2.x, y4);
                y5 = fmaf(w, f2.y, y5);
                y6 = fmaf(w, f3.x, y6);
                y7 = fmaf(w, f3.y, y7);
            }
            uint4 nwv = nw_v[v];
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nwv.x));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nwv.y));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nwv.z));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nwv.w));
            half2 o0 = __floats2half2_rn(y0 * inv_rms * n0.x, y1 * inv_rms * n0.y);
            half2 o1 = __floats2half2_rn(y2 * inv_rms * n1.x, y3 * inv_rms * n1.y);
            half2 o2 = __floats2half2_rn(y4 * inv_rms * n2.x, y5 * inv_rms * n2.y);
            half2 o3 = __floats2half2_rn(y6 * inv_rms * n3.x, y7 * inv_rms * n3.y);
            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov.z = *reinterpret_cast<const uint32_t*>(&o2);
            ov.w = *reinterpret_cast<const uint32_t*>(&o3);
            out_v[v] = ov;
        }
        return;
    }

    float ss = 0.0f;
    for (int32_t h = tid; h < hidden_dim; h += stride) {
        float y = 0.0f;
        for (int32_t s = 0; s < num_residuals; ++s) {
            float w = (num_residuals <= 64) ? sh_w[s] : nc_sigmoidf(read_logit[s]);
            y += w * __half2float(state[state_row_base + (int64_t)s * hidden_dim + h]);
        }
        ss += y * y;
    }

    float total_ss = nc_block_sum(ss, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_ss / (float)hidden_dim + eps);

    for (int32_t h = tid; h < hidden_dim; h += stride) {
        float y = 0.0f;
        for (int32_t s = 0; s < num_residuals; ++s) {
            float w = (num_residuals <= 64) ? sh_w[s] : nc_sigmoidf(read_logit[s]);
            y += w * __half2float(state[state_row_base + (int64_t)s * hidden_dim + h]);
        }
        float nw = __half2float(norm_weight[h]);
        out[out_row_base + h] = __float2half_rn(y * inv_rms * nw);
    }
}

__global__ void nc_wide_res_read_rmsnorm_f16_kernel(
    const half* __restrict__ state,
    const float* __restrict__ read_logit,
    const half* __restrict__ norm_weight,
    half* __restrict__ out,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps)
{
    __shared__ float sh_warps[32];
    __shared__ float sh_w[64];
    es_internal::es_pdl_wait();
    nc_wide_res_read_rmsnorm_f16_body(
        state, read_logit, norm_weight, out, num_residuals, hidden_dim, eps, sh_warps, sh_w);
    es_internal::es_pdl_trigger();
}

__global__ void nc_wide_res_write_f16_kernel(
    half* __restrict__ state,
    const half* __restrict__ u,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int32_t num_residuals,
    int32_t hidden_dim,
    int32_t use_vec8)
{
    es_internal::es_pdl_wait();
    int32_t row = (int32_t)blockIdx.x;
    if (use_vec8) {
        int32_t v = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
        int32_t n_vec = hidden_dim >> 3;
        if (v < n_vec) {
            const uint4* u_v = reinterpret_cast<const uint4*>(u + (int64_t)row * hidden_dim);
            uint4* state_v = reinterpret_cast<uint4*>(state + (int64_t)row * num_residuals * hidden_dim);
            uint4 uv = u_v[v];
            float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
            float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
            float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&uv.z));
            float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&uv.w));

            for (int32_t s = 0; s < num_residuals; ++s) {
                float w_s = 2.0f * nc_sigmoidf(write_logit[s]);
                float r_s = 1.0f - max_forget * nc_sigmoidf(-retention_logit[s]);
                int64_t idx = (int64_t)s * n_vec + v;
                uint4 pv = state_v[idx];
                float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv.x));
                float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv.y));
                float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&pv.z));
                float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&pv.w));
                half2 o0 = __floats2half2_rn(r_s * p0.x + w_s * u0.x, r_s * p0.y + w_s * u0.y);
                half2 o1 = __floats2half2_rn(r_s * p1.x + w_s * u1.x, r_s * p1.y + w_s * u1.y);
                half2 o2 = __floats2half2_rn(r_s * p2.x + w_s * u2.x, r_s * p2.y + w_s * u2.y);
                half2 o3 = __floats2half2_rn(r_s * p3.x + w_s * u3.x, r_s * p3.y + w_s * u3.y);
                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                state_v[idx] = ov;
            }
        }
    } else {
        int32_t h = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
        if (h < hidden_dim) {
            float u_val = __half2float(u[(int64_t)row * hidden_dim + h]);
            int64_t base = (int64_t)row * num_residuals * hidden_dim + h;
            for (int32_t s = 0; s < num_residuals; ++s) {
                float w_s = 2.0f * nc_sigmoidf(write_logit[s]);
                float r_s = 1.0f - max_forget * nc_sigmoidf(-retention_logit[s]);
                int64_t idx = base + (int64_t)s * hidden_dim;
                float prev = __half2float(state[idx]);
                state[idx] = __float2half_rn(r_s * prev + w_s * u_val);
            }
        }
    }
    es_internal::es_pdl_trigger();
}

__device__ __forceinline__ void nc_wide_res_write_read_rmsnorm_f16_body(
    half* __restrict__ state,
    const half* __restrict__ u,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ next_read_logit,
    const half* __restrict__ next_norm_weight,
    half* __restrict__ norm_out,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps,
    float* sh_warps,
    float* sh_w,
    float* sh_r,
    float* sh_nr)
{

    int32_t row = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t stride = (int32_t)blockDim.x;
    int num_warps = (stride + 31) >> 5;
    int64_t state_row_base = (int64_t)row * num_residuals * hidden_dim;
    int64_t out_row_base = (int64_t)row * hidden_dim;

    bool vec8 = ((hidden_dim & 7) == 0) &&
                ((((uintptr_t)(state + state_row_base) |
                   (uintptr_t)(u + out_row_base) |
                   (uintptr_t)next_norm_weight |
                   (uintptr_t)(norm_out + out_row_base)) & 15u) == 0);

    if (num_residuals == 3 && vec8 && (hidden_dim >> 3) <= stride) {
        int32_t n_vec = hidden_dim >> 3;
        uint4* state_v = reinterpret_cast<uint4*>(state + state_row_base);
        const uint4* u_v = reinterpret_cast<const uint4*>(u + out_row_base);
        const uint4* nw_v = reinterpret_cast<const uint4*>(next_norm_weight);
        uint4* out_v = reinterpret_cast<uint4*>(norm_out + out_row_base);

        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
        float ss = 0.0f;

        if (tid < n_vec) {
            uint4 uv = u_v[tid];
            float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
            float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
            float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&uv.z));
            float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&uv.w));

            #pragma unroll
            for (int32_t s = 0; s < 3; ++s) {
                float w_s = 2.0f * nc_sigmoidf(write_logit[s]);
                float r_s = 1.0f - max_forget * nc_sigmoidf(-retention_logit[s]);
                float nr_s = nc_sigmoidf(next_read_logit[s]);
                int64_t idx = (int64_t)s * n_vec + tid;
                uint4 pv = state_v[idx];

                float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv.x));
                float n0x = fmaf(r_s, p0.x, w_s * u0.x);
                float n0y = fmaf(r_s, p0.y, w_s * u0.y);
                half2 o0 = __floats2half2_rn(n0x, n0y);
                y0 = fmaf(nr_s, n0x, y0);
                y1 = fmaf(nr_s, n0y, y1);

                float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv.y));
                float n1x = fmaf(r_s, p1.x, w_s * u1.x);
                float n1y = fmaf(r_s, p1.y, w_s * u1.y);
                half2 o1 = __floats2half2_rn(n1x, n1y);
                y2 = fmaf(nr_s, n1x, y2);
                y3 = fmaf(nr_s, n1y, y3);

                float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&pv.z));
                float n2x = fmaf(r_s, p2.x, w_s * u2.x);
                float n2y = fmaf(r_s, p2.y, w_s * u2.y);
                half2 o2 = __floats2half2_rn(n2x, n2y);
                y4 = fmaf(nr_s, n2x, y4);
                y5 = fmaf(nr_s, n2y, y5);

                float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&pv.w));
                float n3x = fmaf(r_s, p3.x, w_s * u3.x);
                float n3y = fmaf(r_s, p3.y, w_s * u3.y);
                half2 o3 = __floats2half2_rn(n3x, n3y);
                y6 = fmaf(nr_s, n3x, y6);
                y7 = fmaf(nr_s, n3y, y7);

                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                state_v[idx] = ov;
            }
            ss = fmaf(y0, y0, ss);
            ss = fmaf(y1, y1, ss);
            ss = fmaf(y2, y2, ss);
            ss = fmaf(y3, y3, ss);
            ss = fmaf(y4, y4, ss);
            ss = fmaf(y5, y5, ss);
            ss = fmaf(y6, y6, ss);
            ss = fmaf(y7, y7, ss);
        }

        float total_ss = nc_block_sum(ss, sh_warps, num_warps);
        float inv_rms = rsqrtf(total_ss / (float)hidden_dim + eps);

        if (tid < n_vec) {
            uint4 nwv = nw_v[tid];
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nwv.x));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nwv.y));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nwv.z));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nwv.w));
            half2 o0 = __floats2half2_rn(y0 * inv_rms * n0.x, y1 * inv_rms * n0.y);
            half2 o1 = __floats2half2_rn(y2 * inv_rms * n1.x, y3 * inv_rms * n1.y);
            half2 o2 = __floats2half2_rn(y4 * inv_rms * n2.x, y5 * inv_rms * n2.y);
            half2 o3 = __floats2half2_rn(y6 * inv_rms * n3.x, y7 * inv_rms * n3.y);

            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov.z = *reinterpret_cast<const uint32_t*>(&o2);
            ov.w = *reinterpret_cast<const uint32_t*>(&o3);
            out_v[tid] = ov;
        }
        return;
    }

    if (num_residuals <= 64) {
        for (int32_t s = tid; s < num_residuals; s += stride) {
            sh_w[s] = 2.0f * nc_sigmoidf(write_logit[s]);
            sh_r[s] = 1.0f - max_forget * nc_sigmoidf(-retention_logit[s]);
            sh_nr[s] = nc_sigmoidf(next_read_logit[s]);
        }
        __syncthreads();
    }

    float ss = 0.0f;
    for (int32_t h = tid; h < hidden_dim; h += stride) {
        float u_val = __half2float(u[out_row_base + h]);
        float y = 0.0f;
        for (int32_t s = 0; s < num_residuals; ++s) {
            float w_s = (num_residuals <= 64) ? sh_w[s] : (2.0f * nc_sigmoidf(write_logit[s]));
            float r_s = (num_residuals <= 64) ? sh_r[s] : (1.0f - max_forget * nc_sigmoidf(-retention_logit[s]));
            float nr_s = (num_residuals <= 64) ? sh_nr[s] : nc_sigmoidf(next_read_logit[s]);
            int64_t idx = state_row_base + (int64_t)s * hidden_dim + h;
            float prev = __half2float(state[idx]);
            float next_val = r_s * prev + w_s * u_val;
            state[idx] = __float2half_rn(next_val);
            y = fmaf(nr_s, next_val, y);
        }
        ss = fmaf(y, y, ss);
    }

    float total_ss = nc_block_sum(ss, sh_warps, num_warps);
    float inv_rms = rsqrtf(total_ss / (float)hidden_dim + eps);

    for (int32_t h = tid; h < hidden_dim; h += stride) {
        float y = 0.0f;
        for (int32_t s = 0; s < num_residuals; ++s) {
            float nr_s = (num_residuals <= 64) ? sh_nr[s] : nc_sigmoidf(next_read_logit[s]);
            int64_t idx = state_row_base + (int64_t)s * hidden_dim + h;
            y = fmaf(nr_s, __half2float(state[idx]), y);
        }
        float nw = __half2float(next_norm_weight[h]);
        norm_out[out_row_base + h] = __float2half_rn(y * inv_rms * nw);
    }
}

__global__ void nc_wide_res_write_read_rmsnorm_f16_kernel(
    half* __restrict__ state,
    const half* __restrict__ u,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ next_read_logit,
    const half* __restrict__ next_norm_weight,
    half* __restrict__ norm_out,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps)
{
    __shared__ float sh_warps[32];
    __shared__ float sh_w[64];
    __shared__ float sh_r[64];
    __shared__ float sh_nr[64];
    es_internal::es_pdl_wait();
    nc_wide_res_write_read_rmsnorm_f16_body(
        state, u, write_logit, retention_logit, max_forget,
        next_read_logit, next_norm_weight, norm_out, num_residuals, hidden_dim, eps,
        sh_warps, sh_w, sh_r, sh_nr);
    es_internal::es_pdl_trigger();
}

__device__ __forceinline__ void nc_block_sum2(
    float a,
    float b,
    float* sh_a,
    float* sh_b,
    int num_warps,
    float* out_a,
    float* out_b)
{
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    for (int m = 16; m > 0; m >>= 1) {
        a += __shfl_xor_sync(0xFFFFFFFFu, a, m);
        b += __shfl_xor_sync(0xFFFFFFFFu, b, m);
    }
    if (lane == 0) {
        sh_a[warp_id] = a;
        sh_b[warp_id] = b;
    }
    __syncthreads();
    if (warp_id == 0) {
        float ta = (lane < num_warps) ? sh_a[lane] : 0.0f;
        float tb = (lane < num_warps) ? sh_b[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            ta += __shfl_xor_sync(0xFFFFFFFFu, ta, m);
            tb += __shfl_xor_sync(0xFFFFFFFFu, tb, m);
        }
        if (lane == 0) {
            sh_a[0] = ta;
            sh_b[0] = tb;
        }
    }
    __syncthreads();
    *out_a = sh_a[0];
    *out_b = sh_b[0];
}

__device__ __forceinline__ void nc_wide_res_write_read_shortcut_rmsnorm_f16_body(
    half* __restrict__ state,
    const half* __restrict__ u,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ shortcut_read_logit,
    const half* __restrict__ shortcut_norm_weight,
    half* __restrict__ shortcut_out,
    const float* __restrict__ next_read_logit,
    const half* __restrict__ next_norm_weight,
    half* __restrict__ norm_out,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps,
    int32_t do_next,
    float* sh_warps_sc,
    float* sh_warps_n,
    float* sh_w,
    float* sh_r,
    float* sh_sc,
    float* sh_nr)
{

    int32_t row = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t stride = (int32_t)blockDim.x;
    int num_warps = (stride + 31) >> 5;
    int64_t state_row_base = (int64_t)row * num_residuals * hidden_dim;
    int64_t out_row_base = (int64_t)row * hidden_dim;

    uintptr_t align_mask = (uintptr_t)(state + state_row_base) |
                           (uintptr_t)(u + out_row_base) |
                           (uintptr_t)(shortcut_out + out_row_base);
    if (shortcut_norm_weight != nullptr) {
        align_mask |= (uintptr_t)shortcut_norm_weight;
    }
    if (do_next) {
        align_mask |= (uintptr_t)next_norm_weight | (uintptr_t)(norm_out + out_row_base);
    }
    bool vec8 = ((hidden_dim & 7) == 0) && ((align_mask & 15u) == 0);

    if (num_residuals == 3 && vec8 && (hidden_dim >> 3) <= stride) {
        int32_t n_vec = hidden_dim >> 3;
        uint4* state_v = reinterpret_cast<uint4*>(state + state_row_base);
        const uint4* u_v = reinterpret_cast<const uint4*>(u + out_row_base);
        const uint4* sc_nw_v = reinterpret_cast<const uint4*>(shortcut_norm_weight);
        uint4* sc_out_v = reinterpret_cast<uint4*>(shortcut_out + out_row_base);
        const uint4* nw_v = reinterpret_cast<const uint4*>(next_norm_weight);
        uint4* out_v = reinterpret_cast<uint4*>(norm_out + out_row_base);

        float ys0 = 0.0f, ys1 = 0.0f, ys2 = 0.0f, ys3 = 0.0f;
        float ys4 = 0.0f, ys5 = 0.0f, ys6 = 0.0f, ys7 = 0.0f;
        float yn0 = 0.0f, yn1 = 0.0f, yn2 = 0.0f, yn3 = 0.0f;
        float yn4 = 0.0f, yn5 = 0.0f, yn6 = 0.0f, yn7 = 0.0f;
        float ss_sc = 0.0f;
        float ss_n = 0.0f;

        if (tid < n_vec) {
            uint4 uv = u_v[tid];
            float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
            float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
            float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&uv.z));
            float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&uv.w));

            #pragma unroll
            for (int32_t s = 0; s < 3; ++s) {
                float w_s = 2.0f * nc_sigmoidf(write_logit[s]);
                float r_s = 1.0f - max_forget * nc_sigmoidf(-retention_logit[s]);
                float sc_s = nc_sigmoidf(shortcut_read_logit[s]);
                float nr_s = do_next ? nc_sigmoidf(next_read_logit[s]) : 0.0f;
                int64_t idx = (int64_t)s * n_vec + tid;
                uint4 pv = state_v[idx];

                float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv.x));
                ys0 = fmaf(sc_s, p0.x, ys0);
                ys1 = fmaf(sc_s, p0.y, ys1);
                float n0x = fmaf(r_s, p0.x, w_s * u0.x);
                float n0y = fmaf(r_s, p0.y, w_s * u0.y);
                half2 o0 = __floats2half2_rn(n0x, n0y);
                if (do_next) {
                    yn0 = fmaf(nr_s, n0x, yn0);
                    yn1 = fmaf(nr_s, n0y, yn1);
                }

                float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv.y));
                ys2 = fmaf(sc_s, p1.x, ys2);
                ys3 = fmaf(sc_s, p1.y, ys3);
                float n1x = fmaf(r_s, p1.x, w_s * u1.x);
                float n1y = fmaf(r_s, p1.y, w_s * u1.y);
                half2 o1 = __floats2half2_rn(n1x, n1y);
                if (do_next) {
                    yn2 = fmaf(nr_s, n1x, yn2);
                    yn3 = fmaf(nr_s, n1y, yn3);
                }

                float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&pv.z));
                ys4 = fmaf(sc_s, p2.x, ys4);
                ys5 = fmaf(sc_s, p2.y, ys5);
                float n2x = fmaf(r_s, p2.x, w_s * u2.x);
                float n2y = fmaf(r_s, p2.y, w_s * u2.y);
                half2 o2 = __floats2half2_rn(n2x, n2y);
                if (do_next) {
                    yn4 = fmaf(nr_s, n2x, yn4);
                    yn5 = fmaf(nr_s, n2y, yn5);
                }

                float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&pv.w));
                ys6 = fmaf(sc_s, p3.x, ys6);
                ys7 = fmaf(sc_s, p3.y, ys7);
                float n3x = fmaf(r_s, p3.x, w_s * u3.x);
                float n3y = fmaf(r_s, p3.y, w_s * u3.y);
                half2 o3 = __floats2half2_rn(n3x, n3y);
                if (do_next) {
                    yn6 = fmaf(nr_s, n3x, yn6);
                    yn7 = fmaf(nr_s, n3y, yn7);
                }

                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                state_v[idx] = ov;
            }
            if (shortcut_norm_weight != nullptr) {
                ss_sc = fmaf(ys0, ys0, ss_sc);
                ss_sc = fmaf(ys1, ys1, ss_sc);
                ss_sc = fmaf(ys2, ys2, ss_sc);
                ss_sc = fmaf(ys3, ys3, ss_sc);
                ss_sc = fmaf(ys4, ys4, ss_sc);
                ss_sc = fmaf(ys5, ys5, ss_sc);
                ss_sc = fmaf(ys6, ys6, ss_sc);
                ss_sc = fmaf(ys7, ys7, ss_sc);
            }
            if (do_next) {
                ss_n = fmaf(yn0, yn0, ss_n);
                ss_n = fmaf(yn1, yn1, ss_n);
                ss_n = fmaf(yn2, yn2, ss_n);
                ss_n = fmaf(yn3, yn3, ss_n);
                ss_n = fmaf(yn4, yn4, ss_n);
                ss_n = fmaf(yn5, yn5, ss_n);
                ss_n = fmaf(yn6, yn6, ss_n);
                ss_n = fmaf(yn7, yn7, ss_n);
            }
        }

        float inv_rms_sc = 1.0f;
        float inv_rms_n = 1.0f;
        if (shortcut_norm_weight != nullptr || do_next) {
            float total_sc = 0.0f;
            float total_n = 0.0f;
            nc_block_sum2(ss_sc, ss_n, sh_warps_sc, sh_warps_n, num_warps, &total_sc, &total_n);
            if (shortcut_norm_weight != nullptr) {
                inv_rms_sc = rsqrtf(total_sc / (float)hidden_dim + eps);
            }
            if (do_next) {
                inv_rms_n = rsqrtf(total_n / (float)hidden_dim + eps);
            }
        }

        if (tid < n_vec) {
            if (shortcut_norm_weight != nullptr) {
                uint4 nwv = sc_nw_v[tid];
                float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nwv.x));
                float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nwv.y));
                float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nwv.z));
                float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nwv.w));
                half2 o0 = __floats2half2_rn(ys0 * inv_rms_sc * n0.x, ys1 * inv_rms_sc * n0.y);
                half2 o1 = __floats2half2_rn(ys2 * inv_rms_sc * n1.x, ys3 * inv_rms_sc * n1.y);
                half2 o2 = __floats2half2_rn(ys4 * inv_rms_sc * n2.x, ys5 * inv_rms_sc * n2.y);
                half2 o3 = __floats2half2_rn(ys6 * inv_rms_sc * n3.x, ys7 * inv_rms_sc * n3.y);
                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                sc_out_v[tid] = ov;
            } else {
                half2 o0 = __floats2half2_rn(ys0, ys1);
                half2 o1 = __floats2half2_rn(ys2, ys3);
                half2 o2 = __floats2half2_rn(ys4, ys5);
                half2 o3 = __floats2half2_rn(ys6, ys7);
                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                sc_out_v[tid] = ov;
            }
            if (do_next) {
                uint4 nwv = nw_v[tid];
                float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nwv.x));
                float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nwv.y));
                float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nwv.z));
                float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nwv.w));
                half2 o0 = __floats2half2_rn(yn0 * inv_rms_n * n0.x, yn1 * inv_rms_n * n0.y);
                half2 o1 = __floats2half2_rn(yn2 * inv_rms_n * n1.x, yn3 * inv_rms_n * n1.y);
                half2 o2 = __floats2half2_rn(yn4 * inv_rms_n * n2.x, yn5 * inv_rms_n * n2.y);
                half2 o3 = __floats2half2_rn(yn6 * inv_rms_n * n3.x, yn7 * inv_rms_n * n3.y);
                uint4 ov;
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                ov.z = *reinterpret_cast<const uint32_t*>(&o2);
                ov.w = *reinterpret_cast<const uint32_t*>(&o3);
                out_v[tid] = ov;
            }
        }
        return;
    }

    if (num_residuals <= 64) {
        for (int32_t s = tid; s < num_residuals; s += stride) {
            sh_w[s] = 2.0f * nc_sigmoidf(write_logit[s]);
            sh_r[s] = 1.0f - max_forget * nc_sigmoidf(-retention_logit[s]);
            sh_sc[s] = nc_sigmoidf(shortcut_read_logit[s]);
            if (do_next) {
                sh_nr[s] = nc_sigmoidf(next_read_logit[s]);
            }
        }
        __syncthreads();
    }

    // Pass 1 (read-only on state): compute exact FP32 sum-of-squares without mutating state.
    float ss_sc = 0.0f;
    float ss_n = 0.0f;
    if (shortcut_norm_weight != nullptr || do_next) {
        for (int32_t h = tid; h < hidden_dim; h += stride) {
            float u_val = __half2float(u[out_row_base + h]);
            float y_sc = 0.0f;
            float y_n = 0.0f;
            for (int32_t s = 0; s < num_residuals; ++s) {
                float w_s = (num_residuals <= 64) ? sh_w[s] : (2.0f * nc_sigmoidf(write_logit[s]));
                float r_s = (num_residuals <= 64) ? sh_r[s] : (1.0f - max_forget * nc_sigmoidf(-retention_logit[s]));
                float sc_s = (num_residuals <= 64) ? sh_sc[s] : nc_sigmoidf(shortcut_read_logit[s]);
                int64_t idx = state_row_base + (int64_t)s * hidden_dim + h;
                float prev = __half2float(state[idx]);
                y_sc = fmaf(sc_s, prev, y_sc);
                if (do_next) {
                    float nr_s = (num_residuals <= 64) ? sh_nr[s] : nc_sigmoidf(next_read_logit[s]);
                    float next_val = fmaf(r_s, prev, w_s * u_val);
                    y_n = fmaf(nr_s, next_val, y_n);
                }
            }
            if (shortcut_norm_weight != nullptr) {
                ss_sc = fmaf(y_sc, y_sc, ss_sc);
            }
            if (do_next) {
                ss_n = fmaf(y_n, y_n, ss_n);
            }
        }
    }

    float inv_rms_sc = 1.0f;
    float inv_rms_n = 1.0f;
    if (shortcut_norm_weight != nullptr || do_next) {
        float total_sc = 0.0f;
        float total_n = 0.0f;
        nc_block_sum2(ss_sc, ss_n, sh_warps_sc, sh_warps_n, num_warps, &total_sc, &total_n);
        if (shortcut_norm_weight != nullptr) {
            inv_rms_sc = rsqrtf(total_sc / (float)hidden_dim + eps);
        }
        if (do_next) {
            inv_rms_n = rsqrtf(total_n / (float)hidden_dim + eps);
        }
    }

    // Pass 2: recompute in FP32 from original state, emit shortcut_out, update state, emit norm_out.
    for (int32_t h = tid; h < hidden_dim; h += stride) {
        float u_val = __half2float(u[out_row_base + h]);
        float y_sc = 0.0f;
        float y_n = 0.0f;
        for (int32_t s = 0; s < num_residuals; ++s) {
            float w_s = (num_residuals <= 64) ? sh_w[s] : (2.0f * nc_sigmoidf(write_logit[s]));
            float r_s = (num_residuals <= 64) ? sh_r[s] : (1.0f - max_forget * nc_sigmoidf(-retention_logit[s]));
            float sc_s = (num_residuals <= 64) ? sh_sc[s] : nc_sigmoidf(shortcut_read_logit[s]);
            int64_t idx = state_row_base + (int64_t)s * hidden_dim + h;
            float prev = __half2float(state[idx]);
            y_sc = fmaf(sc_s, prev, y_sc);
            float next_val = fmaf(r_s, prev, w_s * u_val);
            state[idx] = __float2half_rn(next_val);
            if (do_next) {
                float nr_s = (num_residuals <= 64) ? sh_nr[s] : nc_sigmoidf(next_read_logit[s]);
                y_n = fmaf(nr_s, next_val, y_n);
            }
        }
        if (shortcut_norm_weight != nullptr) {
            shortcut_out[out_row_base + h] =
                __float2half_rn(y_sc * inv_rms_sc * __half2float(shortcut_norm_weight[h]));
        } else {
            shortcut_out[out_row_base + h] = __float2half_rn(y_sc);
        }
        if (do_next) {
            norm_out[out_row_base + h] =
                __float2half_rn(y_n * inv_rms_n * __half2float(next_norm_weight[h]));
        }
    }
}

__global__ void nc_wide_res_write_read_shortcut_rmsnorm_f16_kernel(
    half* __restrict__ state,
    const half* __restrict__ u,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ shortcut_read_logit,
    const half* __restrict__ shortcut_norm_weight,
    half* __restrict__ shortcut_out,
    const float* __restrict__ next_read_logit,
    const half* __restrict__ next_norm_weight,
    half* __restrict__ norm_out,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps,
    int32_t do_next)
{
    __shared__ float sh_warps_sc[32];
    __shared__ float sh_warps_n[32];
    __shared__ float sh_w[64];
    __shared__ float sh_r[64];
    __shared__ float sh_sc[64];
    __shared__ float sh_nr[64];
    es_internal::es_pdl_wait();
    nc_wide_res_write_read_shortcut_rmsnorm_f16_body(
        state, u, write_logit, retention_logit, max_forget,
        shortcut_read_logit, shortcut_norm_weight, shortcut_out,
        next_read_logit, next_norm_weight, norm_out,
        num_residuals, hidden_dim, eps, do_next,
        sh_warps_sc, sh_warps_n, sh_w, sh_r, sh_sc, sh_nr);
    es_internal::es_pdl_trigger();
}

__global__ void nc_clamped_squared_relu_f16_kernel(
    const half* __restrict__ x,
    half* __restrict__ out,
    int64_t numel,
    float scale)
{
    es_internal::es_pdl_wait();
    float inv_scale = 1.0f / scale;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float xv = __half2float(x[i]);
        if (!(xv > 0.0f)) {
            out[i] = __float2half_rn(0.0f);
        } else {
            float v = scale * tanhf(xv * inv_scale);
            out[i] = __float2half_rn(v * v);
        }
    }
    es_internal::es_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_nc_wide_res_init_f16(
    const void* embed_f16,
    void* state_f16,
    int32_t rows,
    int32_t num_residuals,
    int32_t hidden_dim,
    es_stream_t stream)
{
    if (!embed_f16 || !state_f16 || rows <= 0 || num_residuals <= 0 || hidden_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t grid_y = (hidden_dim + 255) / 256;
    if (grid_y > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 block(256);
    dim3 grid((uint32_t)rows, (uint32_t)grid_y);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_wide_res_init_f16_kernel,
        grid, block, 0, (cudaStream_t)stream,
        (const half*)embed_f16,
        (half*)state_f16,
        num_residuals,
        hidden_dim);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_wide_res_read_rmsnorm_f16(
    const void* state_f16,
    const float* read_logit_f32,
    const void* norm_weight_f16,
    void* out_f16,
    int32_t rows,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps,
    es_stream_t stream)
{
    if (!state_f16 || !read_logit_f32 || !out_f16 ||
        rows <= 0 || num_residuals <= 0 || hidden_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    uint32_t block_threads = 256u;
    if ((hidden_dim & 7) == 0) {
        int32_t n_vec = hidden_dim >> 3;
        if (n_vec > 256 && n_vec <= 1024) {
            block_threads = (uint32_t)((n_vec + 31) & ~31);
        }
    }
    dim3 block(block_threads);
    dim3 grid((uint32_t)rows);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_wide_res_read_rmsnorm_f16_kernel,
        grid, block, 0, (cudaStream_t)stream,
        (const half*)state_f16,
        read_logit_f32,
        (const half*)norm_weight_f16,
        (half*)out_f16,
        num_residuals,
        hidden_dim,
        eps);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_wide_res_write_f16(
    void* state_f16,
    const void* u_f16,
    const float* write_logit_f32,
    const float* retention_logit_f32,
    float max_forget,
    int32_t rows,
    int32_t num_residuals,
    int32_t hidden_dim,
    es_stream_t stream)
{
    if (!state_f16 || !u_f16 || !write_logit_f32 || !retention_logit_f32 ||
        rows <= 0 || num_residuals <= 0 || hidden_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t use_vec8 = (((hidden_dim & 7) == 0) &&
                        ((((uintptr_t)state_f16 | (uintptr_t)u_f16) & 15u) == 0))
                           ? 1
                           : 0;
    int32_t work = use_vec8 ? (hidden_dim >> 3) : hidden_dim;
    int32_t grid_y = (work + 255) / 256;
    if (grid_y > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 block(256);
    dim3 grid((uint32_t)rows, (uint32_t)grid_y);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_wide_res_write_f16_kernel,
        grid, block, 0, (cudaStream_t)stream,
        (half*)state_f16,
        (const half*)u_f16,
        write_logit_f32,
        retention_logit_f32,
        max_forget,
        num_residuals,
        hidden_dim,
        use_vec8);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_wide_res_write_read_rmsnorm_f16(
    void* state_f16,
    const void* u_f16,
    const float* write_logit_f32,
    const float* retention_logit_f32,
    float max_forget,
    const float* next_read_logit_f32,
    const void* next_norm_weight_f16,
    void* norm_out_f16,
    int32_t rows,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps,
    es_stream_t stream)
{
    if (!state_f16 || !u_f16 || !write_logit_f32 || !retention_logit_f32 ||
        !next_read_logit_f32 || !next_norm_weight_f16 || !norm_out_f16 ||
        rows <= 0 || num_residuals <= 0 || hidden_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    uint32_t block_threads = 256u;
    if ((hidden_dim & 7) == 0) {
        int32_t n_vec = hidden_dim >> 3;
        if (n_vec > 256 && n_vec <= 1024) {
            block_threads = (uint32_t)((n_vec + 31) & ~31);
        }
    }
    dim3 block(block_threads);
    dim3 grid((uint32_t)rows);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_wide_res_write_read_rmsnorm_f16_kernel,
        grid, block, 0, (cudaStream_t)stream,
        (half*)state_f16,
        (const half*)u_f16,
        write_logit_f32,
        retention_logit_f32,
        max_forget,
        next_read_logit_f32,
        (const half*)next_norm_weight_f16,
        (half*)norm_out_f16,
        num_residuals,
        hidden_dim,
        eps);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_wide_res_write_read_shortcut_rmsnorm_f16(
    void* state_f16,
    const void* u_f16,
    const float* write_logit_f32,
    const float* retention_logit_f32,
    float max_forget,
    const float* shortcut_read_logit_f32,
    const void* shortcut_norm_weight_f16,
    void* shortcut_out_f16,
    const float* next_read_logit_f32,
    const void* next_norm_weight_f16,
    void* norm_out_f16,
    int32_t rows,
    int32_t num_residuals,
    int32_t hidden_dim,
    float eps,
    es_stream_t stream)
{
    if (!state_f16 || !u_f16 || !write_logit_f32 || !retention_logit_f32 ||
        !shortcut_read_logit_f32 || !shortcut_out_f16 ||
        rows <= 0 || num_residuals <= 0 || hidden_dim <= 0 || !(eps >= 0.0f)) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t do_next = (next_read_logit_f32 != nullptr &&
                             next_norm_weight_f16 != nullptr &&
                             norm_out_f16 != nullptr)
                                ? 1
                                : 0;
    uint32_t block_threads = 256u;
    if ((hidden_dim & 7) == 0) {
        int32_t n_vec = hidden_dim >> 3;
        if (n_vec > 256 && n_vec <= 1024) {
            block_threads = (uint32_t)((n_vec + 31) & ~31);
        }
    }
    dim3 block(block_threads);
    dim3 grid((uint32_t)rows);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_wide_res_write_read_shortcut_rmsnorm_f16_kernel,
        grid, block, 0, (cudaStream_t)stream,
        (half*)state_f16,
        (const half*)u_f16,
        write_logit_f32,
        retention_logit_f32,
        max_forget,
        shortcut_read_logit_f32,
        (const half*)shortcut_norm_weight_f16,
        (half*)shortcut_out_f16,
        do_next ? next_read_logit_f32 : nullptr,
        do_next ? (const half*)next_norm_weight_f16 : nullptr,
        do_next ? (half*)norm_out_f16 : nullptr,
        num_residuals,
        hidden_dim,
        eps,
        do_next);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_clamped_squared_relu_f16(
    const void* x_f16,
    void* out_f16,
    int64_t numel,
    float scale,
    es_stream_t stream)
{
    if (!x_f16 || !out_f16 || numel <= 0 || !(scale > 0.0f)) {
        return ES_ERR_INVALID_ARG;
    }
    int64_t blocks64 = (numel + 255) / 256;
    dim3 grid((blocks64 > 65535) ? 65535u : (uint32_t)blocks64);
    dim3 block(256u);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_clamped_squared_relu_f16_kernel,
        grid, block, 0, (cudaStream_t)stream,
        (const half*)x_f16,
        (half*)out_f16,
        numel,
        scale);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
