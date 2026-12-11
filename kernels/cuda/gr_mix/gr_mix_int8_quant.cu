#include "gr_mix_common.cuh"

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

    half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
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

    half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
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

    half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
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

}  // namespace

extern "C" {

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
