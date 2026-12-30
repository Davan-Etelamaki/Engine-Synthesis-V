#include "gr_mix/batch_fp16/gr_mix_common.cuh"
#include "common/es_nvfp4_4over6.cuh"

namespace {

__global__ __launch_bounds__(128) void gr_quant_hc_int8_g128_kernel(
    const half* __restrict__ w_f16,
    int8_t* __restrict__ w_i8,
    half* __restrict__ scales_f16,
    int32_t rows,
    int32_t cols,
    int32_t num_groups)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int64_t linear_g = (int64_t)blockIdx.x * 4 + warp;
    int64_t total_g = (int64_t)rows * num_groups;
    if (linear_g >= total_g) return;

    int64_t r = linear_g / num_groups;
    int32_t g = (int32_t)(linear_g - r * num_groups);
    const half* w_row = w_f16 + r * cols;
    int8_t* o_row = w_i8 + r * cols;

    int32_t c0 = g * 128 + lane * 4;
    bool vec4_ok = ((cols & 3) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_f16) & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_i8) & 3) == 0) &&
                   (c0 + 3 < cols);

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (vec4_ok) {
        float4 v = load_half4_as_float4(w_row + c0);
        v0 = v.x;
        v1 = v.y;
        v2 = v.z;
        v3 = v.w;
    } else {
        if (c0 + 0 < cols) v0 = __half2float(w_row[c0 + 0]);
        if (c0 + 1 < cols) v1 = __half2float(w_row[c0 + 1]);
        if (c0 + 2 < cols) v2 = __half2float(w_row[c0 + 2]);
        if (c0 + 3 < cols) v3 = __half2float(w_row[c0 + 3]);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = gr_warp_max(amax);

    half sc_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(amax));
    float sc_f = __half2float(sc_h);
    float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (lane == 0) {
        scales_f16[linear_g] = sc_h;
    }

    if (vec4_ok) {
        *reinterpret_cast<uint32_t*>(o_row + c0) = gr_quant4_i8(v0, v1, v2, v3, inv_sc);
    } else {
        if (c0 + 0 < cols) o_row[c0 + 0] = gr_quant1_i8(v0, inv_sc);
        if (c0 + 1 < cols) o_row[c0 + 1] = gr_quant1_i8(v1, inv_sc);
        if (c0 + 2 < cols) o_row[c0 + 2] = gr_quant1_i8(v2, inv_sc);
        if (c0 + 3 < cols) o_row[c0 + 3] = gr_quant1_i8(v3, inv_sc);
    }
}

__global__ __launch_bounds__(128) void gr_quant_hc_int8_row_kernel(
    const half* __restrict__ w_f16,
    int8_t* __restrict__ w_i8,
    half* __restrict__ scales_f16,
    int32_t rows,
    int32_t cols)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int32_t r = (int32_t)blockIdx.x * 4 + warp;
    if (r >= rows) return;

    const half* w_row = w_f16 + (int64_t)r * cols;
    int8_t* o_row = w_i8 + (int64_t)r * cols;

    bool vec8_ok = ((cols & 7) == 0) &&
                   ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(o_row) & 7) == 0);

    float amax = 0.0f;
    if (vec8_ok) {
        int c8 = cols >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        for (int i = lane; i < c8; i += 32) {
            uint4 wv = w8[i];
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
            float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
            amax = fmaxf(amax, fmaxf(m0, m1));
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            amax = fmaxf(amax, fabsf(__half2float(w_row[c])));
        }
    }
    amax = gr_warp_max(amax);

    half sc_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(amax));
    float sc_f = __half2float(sc_h);
    float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (lane == 0) {
        scales_f16[r] = sc_h;
    }

    if (vec8_ok) {
        int c8 = cols >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        uint2* o8 = reinterpret_cast<uint2*>(o_row);
        for (int i = lane; i < c8; i += 32) {
            uint4 wv = w8[i];
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
            uint2 out;
            out.x = gr_quant4_i8(f0.x, f0.y, f1.x, f1.y, inv_sc);
            out.y = gr_quant4_i8(f2.x, f2.y, f3.x, f3.y, inv_sc);
            o8[i] = out;
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            o_row[c] = gr_quant1_i8(__half2float(w_row[c]), inv_sc);
        }
    }
}

__global__ __launch_bounds__(128) void gr_quant_up_repack_i8_kernel(
    const half* __restrict__ src_f16,
    int8_t* __restrict__ dst_i8,
    half* __restrict__ dst_scales_f16,
    int32_t hc_mult,
    int32_t hidden_dim,
    int32_t lowrank)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int32_t r = (int32_t)blockIdx.x * 4 + warp;
    int32_t total_rows = hc_mult * hidden_dim;
    if (r >= total_rows) return;

    int32_t h = r / hidden_dim;
    int32_t d = r - h * hidden_dim;
    int32_t hd16 = hidden_dim >> 4;
    int32_t lr16 = lowrank >> 4;
    int32_t d_tile = d >> 4;
    int32_t d_in = d & 15;

    const half* w_row = src_f16 + (int64_t)r * lowrank;
    bool src_vec8 = ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
    bool dst_vec16 = ((reinterpret_cast<uintptr_t>(dst_i8) & 15) == 0);

    float amax = 0.0f;
    if (src_vec8) {
        int c8 = lowrank >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        for (int i = lane; i < c8; i += 32) {
            uint4 wv = w8[i];
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
            float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
            amax = fmaxf(amax, fmaxf(m0, m1));
        }
    } else {
        for (int c = lane; c < lowrank; c += 32) {
            amax = fmaxf(amax, fabsf(__half2float(w_row[c])));
        }
    }
    amax = gr_warp_max(amax);

    half sc_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(amax));
    float sc_f = __half2float(sc_h);
    float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (lane == 0) {
        dst_scales_f16[r] = sc_h;
    }

    int64_t tile_base = ((int64_t)h * hd16 + d_tile) * lr16;
    for (int kt = lane; kt < lr16; kt += 32) {
        uint32_t q0, q1, q2, q3;
        if (src_vec8) {
            const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
            uint4 wv0 = w8[kt << 1];
            uint4 wv1 = w8[(kt << 1) + 1];
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&wv0.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&wv0.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wv0.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&wv0.w));
            float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&wv1.x));
            float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&wv1.y));
            float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&wv1.z));
            float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&wv1.w));
            q0 = gr_quant4_i8(f0.x, f0.y, f1.x, f1.y, inv_sc);
            q1 = gr_quant4_i8(f2.x, f2.y, f3.x, f3.y, inv_sc);
            q2 = gr_quant4_i8(f4.x, f4.y, f5.x, f5.y, inv_sc);
            q3 = gr_quant4_i8(f6.x, f6.y, f7.x, f7.y, inv_sc);
        } else {
            int k0 = kt << 4;
            q0 = gr_quant4_i8(__half2float(w_row[k0 + 0]), __half2float(w_row[k0 + 1]),
                              __half2float(w_row[k0 + 2]), __half2float(w_row[k0 + 3]), inv_sc);
            q1 = gr_quant4_i8(__half2float(w_row[k0 + 4]), __half2float(w_row[k0 + 5]),
                              __half2float(w_row[k0 + 6]), __half2float(w_row[k0 + 7]), inv_sc);
            q2 = gr_quant4_i8(__half2float(w_row[k0 + 8]), __half2float(w_row[k0 + 9]),
                              __half2float(w_row[k0 + 10]), __half2float(w_row[k0 + 11]), inv_sc);
            q3 = gr_quant4_i8(__half2float(w_row[k0 + 12]), __half2float(w_row[k0 + 13]),
                              __half2float(w_row[k0 + 14]), __half2float(w_row[k0 + 15]), inv_sc);
        }
        int64_t dst_idx16 = (tile_base + kt) * 16 + d_in;
        if (dst_vec16) {
            reinterpret_cast<int4*>(dst_i8)[dst_idx16] = make_int4((int)q0, (int)q1, (int)q2, (int)q3);
        } else {
            int8_t* dp = dst_i8 + dst_idx16 * 16;
            uint32_t qs[4] = {q0, q1, q2, q3};
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                dp[b * 4 + 0] = (int8_t)(qs[b] & 0xFFu);
                dp[b * 4 + 1] = (int8_t)((qs[b] >> 8) & 0xFFu);
                dp[b * 4 + 2] = (int8_t)((qs[b] >> 16) & 0xFFu);
                dp[b * 4 + 3] = (int8_t)((qs[b] >> 24) & 0xFFu);
            }
        }
    }
}

__device__ __forceinline__ uint32_t gr_quant1_u4_off8(float v, float inv_sc) {
    int q = __float2int_rn(v * inv_sc);
    if (q > 7) q = 7;
    if (q < -7) q = -7;
    return static_cast<uint32_t>(q + 8);
}

__device__ __forceinline__ void gr_fwht128_halfwarp(float v[8], int hlane) {
    // In-register FWHT-8 (strides 1, 2, 4)
    {
        float a0 = v[0] + v[1], a1 = v[0] - v[1];
        float a2 = v[2] + v[3], a3 = v[2] - v[3];
        float a4 = v[4] + v[5], a5 = v[4] - v[5];
        float a6 = v[6] + v[7], a7 = v[6] - v[7];
        float b0 = a0 + a2, b2 = a0 - a2;
        float b1 = a1 + a3, b3 = a1 - a3;
        float b4 = a4 + a6, b6 = a4 - a6;
        float b5 = a5 + a7, b7 = a5 - a7;
        v[0] = b0 + b4; v[4] = b0 - b4;
        v[1] = b1 + b5; v[5] = b1 - b5;
        v[2] = b2 + b6; v[6] = b2 - b6;
        v[3] = b3 + b7; v[7] = b3 - b7;
    }
    // Half-warp shuffle FWHT-16 (strides 1, 2, 4, 8)
    #pragma unroll
    for (int delta = 1; delta <= 8; delta <<= 1) {
        const bool hi = ((hlane & delta) != 0);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[k], delta);
            v[k] = hi ? (other - v[k]) : (v[k] + other);
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831844f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] *= INV_SQRT128;
    }
}

__device__ __forceinline__ void gr_fwht64_warp(float& v0, float& v1, int lane) {
    float a = v0 + v1;
    float b = v0 - v1;
    v0 = a;
    v1 = b;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        const bool hi = ((lane & delta) != 0);
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, delta);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, delta);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    constexpr float INV_SQRT64 = 0.125f;
    v0 *= INV_SQRT64;
    v1 *= INV_SQRT64;
}

__global__ __launch_bounds__(160) void gr_quant_hc_int4_fwht128_down_kernel(
    const half* __restrict__ w_f16,
    uint8_t* __restrict__ w_i4,
    half* __restrict__ scales_f16,
    int32_t rows,
    int32_t cols,
    int32_t num_halves)
{
    const int64_t linear_h = (int64_t)blockIdx.x;
    const int64_t r = linear_h / num_halves;
    const int32_t half_idx = (int32_t)(linear_h - r * num_halves);
    if (r >= rows) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = tid >> 4;        // 0..9 (10 groups of 128 = 1280)
    const int hlane = tid & 15;    // 0..15

    const half* w_row = w_f16 + r * cols + (int64_t)half_idx * 1280;
    const int c0 = g * 128 + hlane * 8;

    float v[8];
    if ((reinterpret_cast<uintptr_t>(w_row + c0) & 15) == 0) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + c0);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
        v[0] = f0.x;
        v[1] = f0.y;
        v[2] = f1.x;
        v[3] = f1.y;
        v[4] = f2.x;
        v[5] = f2.y;
        v[6] = f3.x;
        v[7] = f3.y;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __half2float(w_row[c0 + k]);
    }

    gr_fwht128_halfwarp(v, hlane);

    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(v[k]));
    amax = gr_warp_max(amax);

    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float bmax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 5; ++w) bmax = fmaxf(bmax, sh_max[w]);

    const half sc_h = __float2half_rn(bmax * (1.0f / 7.0f));
    const float sc_f = __half2float(sc_h);
    const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (tid == 0) {
        scales_f16[linear_h] = sc_h;
    }

    uint32_t u[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        u[k] = gr_quant1_u4_off8(v[k], inv_sc);
    }

    uint32_t hi[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        hi[k] = __shfl_xor_sync(0xFFFFFFFFu, u[k], 2);
    }

    const int c32 = hlane >> 2;
    const int in_c32 = hlane & 3;
    if (in_c32 < 2) {
        uint32_t lo_w = 0u, hi_w = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo_w |= ((u[k] | (hi[k] << 4)) << (k * 8));
            hi_w |= ((u[k + 4] | (hi[k + 4] << 4)) << (k * 8));
        }
        uint8_t* o_ptr = w_i4 + r * (cols >> 1) + (int64_t)half_idx * 640
                       + g * 64 + c32 * 16 + in_c32 * 8;
        *reinterpret_cast<uint2*>(o_ptr) = make_uint2(lo_w, hi_w);
    }
}

__global__ __launch_bounds__(128) void gr_quant_up_fwht64_repack_i4_kernel(
    const half* __restrict__ src_f16,
    uint8_t* __restrict__ dst_i4,
    half* __restrict__ dst_scales_f16,
    int32_t hc_mult,
    int32_t hidden_dim,
    int32_t lowrank)
{
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int32_t r = (int32_t)blockIdx.x * 4 + warp;
    const int32_t total_rows = hc_mult * hidden_dim;
    if (r >= total_rows) return;

    const int32_t h = r / hidden_dim;
    const int32_t d = r - h * hidden_dim;
    const int32_t hd16 = hidden_dim >> 4;
    const int32_t lr32 = lowrank >> 5;
    const int32_t num_blk64 = lowrank >> 6;
    const int32_t d_tile = d >> 4;
    const int32_t d_in = d & 15;

    const half* w_row = src_f16 + (int64_t)r * lowrank;
    float amax = 0.0f;
    for (int blk = 0; blk < num_blk64; ++blk) {
        const int c = blk * 64 + lane * 2;
        float x0 = __half2float(w_row[c]);
        float x1 = __half2float(w_row[c + 1]);
        gr_fwht64_warp(x0, x1, lane);
        amax = fmaxf(amax, fmaxf(fabsf(x0), fabsf(x1)));
    }
    amax = gr_warp_max(amax);

    const half sc_h = __float2half_rn(amax * (1.0f / 7.0f));
    const float sc_f = __half2float(sc_h);
    const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (lane == 0) {
        dst_scales_f16[r] = sc_h;
    }

    const int64_t tile_base = ((int64_t)h * hd16 + d_tile) * lr32;
    const int hl = lane & 15;
    for (int blk = 0; blk < num_blk64; ++blk) {
        const int c = blk * 64 + lane * 2;
        float x0 = __half2float(w_row[c]);
        float x1 = __half2float(w_row[c + 1]);
        gr_fwht64_warp(x0, x1, lane);
        const uint32_t u0 = gr_quant1_u4_off8(x0, inv_sc);
        const uint32_t u1 = gr_quant1_u4_off8(x1, inv_sc);
        const uint32_t hi0 = __shfl_xor_sync(0xFFFFFFFFu, u0, 8);
        const uint32_t hi1 = __shfl_xor_sync(0xFFFFFFFFu, u1, 8);
        if (hl < 8) {
            const int ks = blk * 2 + (lane >> 4);
            const int64_t dst_byte = ((tile_base + ks) * 16 + d_in) * 16 + hl * 2;
            dst_i4[dst_byte + 0] = static_cast<uint8_t>(u0 | (hi0 << 4));
            dst_i4[dst_byte + 1] = static_cast<uint8_t>(u1 | (hi1 << 4));
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_quant_hc_int4_fwht128_down(
    const void* w_f16, uint8_t* w_i4, void* scales_f16,
    int32_t rows, int32_t cols, es_stream_t stream)
{
    if (!w_f16 || !w_i4 || !scales_f16 || rows < 0 || cols <= 0 || (cols % 1280) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    const int32_t num_halves = cols / 1280;
    const unsigned blocks = (unsigned)((int64_t)rows * num_halves);
    gr_quant_hc_int4_fwht128_down_kernel<<<blocks, 160, 0, (cudaStream_t)stream>>>(
        (const half*)w_f16, w_i4, (half*)scales_f16, rows, cols, num_halves);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_quantize_gr_up_fwht64_repack_i4(
    const void* src_f16, void* dst_i4, void* dst_scales_f16,
    int32_t hc_mult, int32_t hidden_dim, int32_t lowrank, es_stream_t stream)
{
    if (!src_f16 || !dst_i4 || !dst_scales_f16 || hc_mult <= 0 || hidden_dim <= 0 ||
        lowrank <= 0 || (hidden_dim & 15) != 0 || (lowrank % 64) != 0 || (lowrank >> 6) > 8) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t total_rows = hc_mult * hidden_dim;
    const unsigned blocks = (unsigned)((total_rows + 3) / 4);
    gr_quant_up_fwht64_repack_i4_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        (const half*)src_f16, (uint8_t*)dst_i4, (half*)dst_scales_f16,
        hc_mult, hidden_dim, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_quant_hc_int8_g128(
    const void* w_f16, int8_t* w_i8, void* scales_f16,
    int32_t rows, int32_t cols, es_stream_t stream)
{
    if (!w_f16 || !w_i8 || !scales_f16 || rows < 0 || cols <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    int32_t num_groups = (cols + 127) / 128;
    int64_t total_groups = (int64_t)rows * num_groups;
    unsigned blocks = (unsigned)((total_groups + 3) / 4);
    gr_quant_hc_int8_g128_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        (const half*)w_f16, w_i8, (half*)scales_f16, rows, cols, num_groups);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}


es_status_t es_quantize_gr_up_repack_i8(
    const void* src_f16, void* dst_i8, void* dst_scales_f16,
    int32_t hc_mult, int32_t hidden_dim, int32_t lowrank, es_stream_t stream)
{
    if (!src_f16 || !dst_i8 || !dst_scales_f16 || hc_mult <= 0 || hidden_dim <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t total_rows = hc_mult * hidden_dim;
    unsigned blocks = (unsigned)((total_rows + 3) / 4);
    if (((hidden_dim & 15) == 0) && ((lowrank & 15) == 0)) {
        gr_quant_up_repack_i8_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
            (const half*)src_f16, (int8_t*)dst_i8, (half*)dst_scales_f16,
            hc_mult, hidden_dim, lowrank);
    } else {
        gr_quant_hc_int8_row_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
            (const half*)src_f16, (int8_t*)dst_i8, (half*)dst_scales_f16,
            total_rows, lowrank);
    }
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
