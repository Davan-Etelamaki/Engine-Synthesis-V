// FP8 strided cuBLASLt prefill path and padded MoE quantization/activation kernels.

#include "moe_runtime_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include <atomic>
#include <dlfcn.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>

namespace {

__global__ __launch_bounds__(256)
void moe_hidden_suh_amax_kernel(
    const half* __restrict__ hidden_f16,
    size_t hidden_elems,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_up_suh,
    const int32_t* __restrict__ d_active_eids,
    int32_t num_active,
    int32_t hidden_dim,
    uint32_t* __restrict__ d_fp8_scales)
{
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    float h_max = 0.0f;
    if ((((uintptr_t)hidden_f16) & 15u) == 0u && (hidden_elems & 7u) == 0u) {
        const size_t h_vec8 = hidden_elems >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(hidden_f16);
        for (size_t i = tid; i < h_vec8; i += stride) {
            uint4 q = h4[i];
            half2 a0 = __habs2(*reinterpret_cast<const half2*>(&q.x));
            half2 a1 = __habs2(*reinterpret_cast<const half2*>(&q.y));
            half2 a2 = __habs2(*reinterpret_cast<const half2*>(&q.z));
            half2 a3 = __habs2(*reinterpret_cast<const half2*>(&q.w));
            half2 m01 = __hmax2(a0, a1);
            half2 m23 = __hmax2(a2, a3);
            half2 m = __hmax2(m01, m23);
            float2 mf = __half22float2(m);
            h_max = fmaxf(h_max, fmaxf(mf.x, mf.y));
        }
    } else {
        for (size_t i = tid; i < hidden_elems; i += stride) {
            h_max = fmaxf(h_max, fabsf(__half2float(hidden_f16[i])));
        }
    }

    float g_max = 0.0f;
    float u_max = 0.0f;
    const size_t suh_vec8_per_exp = (size_t)(hidden_dim >> 3);
    const size_t total_suh_vec8 = (size_t)num_active * suh_vec8_per_exp;
    const bool has_g = (d_gate_suh != nullptr);
    const bool has_u = (d_up_suh != nullptr && d_up_suh != d_gate_suh);
    if (has_g || has_u) {
        for (size_t i = tid; i < total_suh_vec8; i += stride) {
            const int32_t e_idx = (int32_t)(i / suh_vec8_per_exp);
            const size_t c = i - (size_t)e_idx * suh_vec8_per_exp;
            const int32_t eid = d_active_eids[e_idx];
            if (has_g) {
                const half* sp = (const half*)d_gate_suh[eid];
                if (sp) {
                    uint4 q = reinterpret_cast<const uint4*>(sp)[c];
                    half2 m = __hmax2(
                        __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.x)),
                                __habs2(*reinterpret_cast<const half2*>(&q.y))),
                        __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.z)),
                                __habs2(*reinterpret_cast<const half2*>(&q.w))));
                    float2 mf = __half22float2(m);
                    g_max = fmaxf(g_max, fmaxf(mf.x, mf.y));
                }
            }
            if (has_u) {
                const half* sp = (const half*)d_up_suh[eid];
                if (sp) {
                    uint4 q = reinterpret_cast<const uint4*>(sp)[c];
                    half2 m = __hmax2(
                        __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.x)),
                                __habs2(*reinterpret_cast<const half2*>(&q.y))),
                        __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.z)),
                                __habs2(*reinterpret_cast<const half2*>(&q.w))));
                    float2 mf = __half22float2(m);
                    u_max = fmaxf(u_max, fmaxf(mf.x, mf.y));
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, off));
        g_max = fmaxf(g_max, __shfl_xor_sync(0xffffffffu, g_max, off));
        u_max = fmaxf(u_max, __shfl_xor_sync(0xffffffffu, u_max, off));
    }
    __shared__ float sh_h[8], sh_g[8], sh_u[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sh_h[warp] = h_max;
        sh_g[warp] = g_max;
        sh_u[warp] = u_max;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float hm = 0.0f, gm = 0.0f, um = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            hm = fmaxf(hm, sh_h[w]);
            gm = fmaxf(gm, sh_g[w]);
            um = fmaxf(um, sh_u[w]);
        }
        if (!(hm <= 65504.0f)) hm = 65504.0f;
        if (!(gm <= 65504.0f)) gm = 65504.0f;
        if (!(um <= 65504.0f)) um = 65504.0f;
        if (hm > 0.0f) atomicMax(&d_fp8_scales[0], __float_as_uint(hm));
        if (gm > 0.0f) atomicMax(&d_fp8_scales[2], __float_as_uint(gm));
        if (um > 0.0f) atomicMax(&d_fp8_scales[7], __float_as_uint(um));
    }
}

// Single-pass fused Gate (+Up if x_up_fp8 != nullptr) gather + FWHT-128 + FP8 E4M3 quant + tail zero-pad.
// Grid: (B * n_pad, (hidden_dim + 511) / 512, 1), block: 128 (4 warps/CTA along hidden_dim).
__global__ __launch_bounds__(128)
void moe_gather_had_padded_fp8_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_counts,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_up_suh,
    __nv_fp8_e4m3* __restrict__ x_gate_fp8,
    __nv_fp8_e4m3* __restrict__ x_up_fp8,
    uint32_t* __restrict__ d_fp8_scales,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k)
{
    constexpr float r_scale = 0.088388347648f;
    // Conservative upper bound for FWHT-128 output: |FWHT_128(x * suh)| <= sqrt(128) * h_amax * suh_amax.
    // Dividing by 448.0 (FP8 E4M3 max) guarantees zero overflow while keeping typical values in [1..100].
    constexpr float fwht_fp8_k = 11.314f / 448.0f;

    const float h_amax = __uint_as_float(d_fp8_scales[0]);
    const float g_suh_amax = d_gate_suh ? __uint_as_float(d_fp8_scales[2]) : 1.0f;
    const float u_suh_amax = (x_up_fp8 && d_up_suh) ? __uint_as_float(d_fp8_scales[7]) : g_suh_amax;

    const float g_bound = h_amax * (g_suh_amax > 0.0f ? g_suh_amax : 1.0f);
    const float u_bound = h_amax * (u_suh_amax > 0.0f ? u_suh_amax : 1.0f);
    float scale_g = (g_bound > 1e-6f) ? (d_gate_suh ? (g_bound * fwht_fp8_k) : (g_bound / 240.0f)) : 1.0f;
    float scale_u = (u_bound > 1e-6f) ? (d_up_suh ? (u_bound * fwht_fp8_k) : (u_bound / 240.0f)) : 1.0f;
    if (!isfinite(scale_g) || scale_g <= 0.0f) scale_g = 1.0f;
    if (!isfinite(scale_u) || scale_u <= 0.0f) scale_u = 1.0f;
    const float inv_scale_g = 1.0f / scale_g;
    const float inv_scale_u = 1.0f / scale_u;

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        float* fbuf = reinterpret_cast<float*>(d_fp8_scales);
        fbuf[1] = scale_g;
        fbuf[3] = scale_u;
        fbuf[6] = 1.0f;
        d_fp8_scales[4] = 0u;  // Reset act_amax for this batch's SwiGLU stage.
    }

    const int32_t slot = (int32_t)blockIdx.x;
    const int32_t b = slot / n_pad;
    const int32_t r = slot - b * n_pad;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int koff = ((int)blockIdx.y * 4 + warp) * 128;
    if (koff >= hidden_dim) return;

    const int64_t dst_off = (int64_t)slot * hidden_dim + koff;
    if (r >= d_batch_counts[b]) {
        reinterpret_cast<uint32_t*>(x_gate_fp8 + dst_off)[lane] = 0u;
        if (x_up_fp8) {
            reinterpret_cast<uint32_t*>(x_up_fp8 + dst_off)[lane] = 0u;
        }
        return;
    }

    __shared__ int32_t sh_row;
    __shared__ const half* sh_g_suh;
    __shared__ const half* sh_u_suh;
    if (threadIdx.x == 0) {
        const int32_t eid = d_batch_eids[b];
        const int32_t pair = sorted_pairs[d_batch_pair_off[b] + r];
        sh_row = ((top_k & (top_k - 1)) == 0) ? (pair >> (__ffs(top_k) - 1)) : (pair / top_k);
        sh_g_suh = d_gate_suh ? (const half*)d_gate_suh[eid] : nullptr;
        sh_u_suh = (x_up_fp8 && d_up_suh) ? (const half*)d_up_suh[eid] : nullptr;
    }
    __syncthreads();

    const half* src = hidden_f16 + (int64_t)sh_row * hidden_dim + koff;
    const es_half4 x_raw = es_load_128_half_warp(src, lane);

    // Gate branch -> direct FP8 E4M3 store
    {
        const half* suh = sh_g_suh;
        float o0, o1, o2, o3;
        if (suh) {
            es_half4 s = es_load_128_half_warp(suh + koff, lane);
            es_half4 v;
            v.x = __hmul2(x_raw.x, s.x);
            v.y = __hmul2(x_raw.y, s.y);
            float2 f01 = __half22float2(v.x);
            float2 f23 = __half22float2(v.y);
            float s0 = f01.x + f01.y, d0 = f01.x - f01.y, s1 = f23.x + f23.y, d1 = f23.x - f23.y;
            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            const float rs = r_scale * inv_scale_g;
            o0 = h0 * rs;
            o1 = h1 * rs;
            o2 = h2 * rs;
            o3 = h3 * rs;
        } else {
            float2 f01 = __half22float2(x_raw.x);
            float2 f23 = __half22float2(x_raw.y);
            o0 = f01.x * inv_scale_g; o1 = f01.y * inv_scale_g;
            o2 = f23.x * inv_scale_g; o3 = f23.y * inv_scale_g;
        }
        __nv_fp8x2_e4m3 p0(make_float2(o0, o1));
        __nv_fp8x2_e4m3 p1(make_float2(o2, o3));
        uint32_t packed = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p0)) |
                          ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p1)) << 16);
        reinterpret_cast<uint32_t*>(x_gate_fp8 + dst_off)[lane] = packed;
    }

    // Up branch -> direct FP8 E4M3 store (only when d_gate_suh != d_up_suh)
    if (x_up_fp8) {
        const half* suh = sh_u_suh;
        float o0, o1, o2, o3;
        if (suh) {
            es_half4 s = es_load_128_half_warp(suh + koff, lane);
            es_half4 v;
            v.x = __hmul2(x_raw.x, s.x);
            v.y = __hmul2(x_raw.y, s.y);
            float2 f01 = __half22float2(v.x);
            float2 f23 = __half22float2(v.y);
            float s0 = f01.x + f01.y, d0 = f01.x - f01.y, s1 = f23.x + f23.y, d1 = f23.x - f23.y;
            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            const float rs = r_scale * inv_scale_u;
            o0 = h0 * rs;
            o1 = h1 * rs;
            o2 = h2 * rs;
            o3 = h3 * rs;
        } else {
            float2 f01 = __half22float2(x_raw.x);
            float2 f23 = __half22float2(x_raw.y);
            o0 = f01.x * inv_scale_u; o1 = f01.y * inv_scale_u;
            o2 = f23.x * inv_scale_u; o3 = f23.y * inv_scale_u;
        }
        __nv_fp8x2_e4m3 p0(make_float2(o0, o1));
        __nv_fp8x2_e4m3 p1(make_float2(o2, o3));
        uint32_t packed = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p0)) |
                          ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p1)) << 16);
        __stcs(reinterpret_cast<uint32_t*>(x_up_fp8 + dst_off) + lane, packed);
    }
}

// Quantize padded [B, N_pad, dim] FP16 -> FP8 E4M3 (zeroing tail rows r >= d_batch_counts[b]).
// Warp-per-row layout: zero 64-bit integer divisions, coalesced 128-bit loads and 64-bit stores.
// Grid: ((B * n_pad + 3) / 4, 1, 1), block: 128 (4 warps/CTA).
__global__ __launch_bounds__(128)
void moe_f16_to_fp8_padded_kernel(
    const half* __restrict__ src_f16,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    const int32_t* __restrict__ d_batch_counts,
    uint32_t* __restrict__ d_fp8_scales,
    int32_t amax_idx,
    int32_t scale_idx,
    int32_t B,
    int32_t n_pad,
    int32_t dim)
{
    const float amax = __uint_as_float(d_fp8_scales[amax_idx]);
    float scale_x = (amax > 1e-6f) ? (amax / 240.0f) : 1.0f;
    if (!isfinite(scale_x) || scale_x <= 0.0f) scale_x = 1.0f;
    const float inv_scale_x = 1.0f / scale_x;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float* fbuf = reinterpret_cast<float*>(d_fp8_scales);
        fbuf[scale_idx] = scale_x;
        fbuf[6] = 1.0f;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t slot = (int32_t)blockIdx.x * 4 + warp;
    if (slot >= B * n_pad) return;

    const int32_t b = slot / n_pad;
    const int32_t r = slot - b * n_pad;
    const int32_t vec8_per_row = dim >> 3;
    const size_t row_base = (size_t)slot * (size_t)vec8_per_row;
    const uint4* x4 = reinterpret_cast<const uint4*>(src_f16) + row_base;
    uint2* y2 = reinterpret_cast<uint2*>(dst_fp8) + row_base;

    if (r >= d_batch_counts[b]) {
        for (int32_t c = lane; c < vec8_per_row; c += 32) {
            y2[c] = make_uint2(0u, 0u);
        }
        return;
    }

    for (int32_t c = lane; c < vec8_per_row; c += 32) {
        uint4 q = x4[c];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
        f0.x *= inv_scale_x; f0.y *= inv_scale_x;
        f1.x *= inv_scale_x; f1.y *= inv_scale_x;
        f2.x *= inv_scale_x; f2.y *= inv_scale_x;
        f3.x *= inv_scale_x; f3.y *= inv_scale_x;
        __nv_fp8x2_e4m3 p0(f0);
        __nv_fp8x2_e4m3 p1(f1);
        __nv_fp8x2_e4m3 p2(f2);
        __nv_fp8x2_e4m3 p3(f3);
        uint32_t lo = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p0)) |
                      ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p1)) << 16);
        uint32_t hi = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p2)) |
                      ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p3)) << 16);
        y2[c] = make_uint2(lo, hi);
    }
}

// Fused gate_svh + up_svh + SwiGLU + down_suh + act absmax on padded [B, N_pad, inter_dim].
// Packed warp-per-128-chunk layout (zero idle warps for non-512-multiple inter_dim like 640).
// Grid: ((B * max_c * (inter_dim >> 7) + 3) / 4, 1, 1), block: 128 (4 warps/CTA).
__global__ __launch_bounds__(128)
void moe_svh_swiglu_dsuh_padded_absmax_kernel(
    half* __restrict__ gate_and_down_in,
    const half* __restrict__ up_out,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_counts,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_svh,
    const void* const* __restrict__ d_down_suh,
    uint32_t* __restrict__ d_fp8_scales,
    int32_t B,
    int32_t max_c,
    int32_t n_pad,
    int32_t inter_dim)
{
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t chunks_per_row = inter_dim >> 7;
    const int32_t total_tasks = B * max_c * chunks_per_row;
    const int32_t task = (int32_t)blockIdx.x * 4 + warp;

    float local_max = 0.0f;
    if (task < total_tasks) {
        const int32_t slot = task / chunks_per_row;
        const int32_t n0 = (task - slot * chunks_per_row) << 7;
        const int32_t b = slot / max_c;
        const int32_t r = slot - b * max_c;

        if (r < d_batch_counts[b]) {
            const int32_t eid = d_batch_eids[b];
            const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
            const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
            const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;

            const int64_t p_pad = (int64_t)b * n_pad + r;
            half* g_ptr = gate_and_down_in + p_pad * inter_dim + n0;
            const half* u_ptr = up_out + p_pad * inter_dim + n0;

            es_half4 vg = es_load_128_half_warp(g_ptr, lane);
            es_half4 vu = es_load_128_half_warp(u_ptr, lane);

            float2 gf01 = __half22float2(vg.x), gf23 = __half22float2(vg.y);
            float g0 = gf01.x, g1 = gf01.y, g2 = gf23.x, g3 = gf23.y;
            if (g_svh) {
                float s0 = g0 + g1, d0 = g0 - g1, s1 = g2 + g3, d1 = g2 - g3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                es_half4 sc = es_load_128_half_warp(g_svh + n0, lane);
                float2 sc0 = __half22float2(sc.x), sc1 = __half22float2(sc.y);
                g0 = (h0 * r_scale) * sc0.x;
                g1 = (h1 * r_scale) * sc0.y;
                g2 = (h2 * r_scale) * sc1.x;
                g3 = (h3 * r_scale) * sc1.y;
            }

            float2 uf01 = __half22float2(vu.x), uf23 = __half22float2(vu.y);
            float u0 = uf01.x, u1 = uf01.y, u2 = uf23.x, u3 = uf23.y;
            if (u_svh) {
                float s0 = u0 + u1, d0 = u0 - u1, s1 = u2 + u3, d1 = u2 - u3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                es_half4 sc = es_load_128_half_warp(u_svh + n0, lane);
                float2 sc0 = __half22float2(sc.x), sc1 = __half22float2(sc.y);
                u0 = (h0 * r_scale) * sc0.x;
                u1 = (h1 * r_scale) * sc0.y;
                u2 = (h2 * r_scale) * sc1.x;
                u3 = (h3 * r_scale) * sc1.y;
            }

            float a0 = (g0 / (1.0f + __expf(-g0))) * u0;
            float a1 = (g1 / (1.0f + __expf(-g1))) * u1;
            float a2 = (g2 / (1.0f + __expf(-g2))) * u2;
            float a3 = (g3 / (1.0f + __expf(-g3))) * u3;

            es_half4 va;
            if (d_suh) {
                es_half4 sc = es_load_128_half_warp(d_suh + n0, lane);
                float2 sc0 = __half22float2(sc.x), sc1 = __half22float2(sc.y);
                float v0 = a0 * sc0.x, v1 = a1 * sc0.y, v2 = a2 * sc1.x, v3 = a3 * sc1.y;
                float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                a0 = h0 * r_scale;
                a1 = h1 * r_scale;
                a2 = h2 * r_scale;
                a3 = h3 * r_scale;
            }
            va.x = __floats2half2_rn(a0, a1);
            va.y = __floats2half2_rn(a2, a3);
            es_store_128_half_warp(g_ptr, va, lane);
            local_max = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float sh_m[4];
    if (lane == 0) sh_m[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
        if (!(m <= 65504.0f)) m = 65504.0f;
        if (m > 0.0f) atomicMax(&d_fp8_scales[4], __float_as_uint(m));
    }
}

// Fused down_svh FWHT-128 + routing weight multiply + L2-friendly FP16x2 scatter-add directly into out_f16.
// Cuts atomic output footprint in half (52 MB vs 104 MB -> L2 resident) and eliminates f32->f16 conversion pass.
// Grid: (B * max_c, (hidden_dim + 511) / 512, 1), block: 128 (4 warps/CTA along hidden_dim).

#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120600
struct MoeCublasLtApi {
    using CreateFn = cublasStatus_t (*)(cublasLtHandle_t*);
    using DestroyFn = cublasStatus_t (*)(cublasLtHandle_t);
    using DescCreateFn = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using DescSetAttrFn = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using DescDestroyFn = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using LayoutCreateFn = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using LayoutSetAttrFn = cublasStatus_t (*)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
    using LayoutDestroyFn = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using PrefCreateFn = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using PrefSetAttrFn = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
    using PrefDestroyFn = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using HeuristicFn = cublasStatus_t (*)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using MatmulFn = cublasStatus_t (*)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        const void*, cublasLtMatrixLayout_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        void*, cublasLtMatrixLayout_t,
        const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    CreateFn create = nullptr;
    DestroyFn destroy = nullptr;
    DescCreateFn desc_create = nullptr;
    DescSetAttrFn desc_set_attr = nullptr;
    DescDestroyFn desc_destroy = nullptr;
    LayoutCreateFn layout_create = nullptr;
    LayoutSetAttrFn layout_set_attr = nullptr;
    LayoutDestroyFn layout_destroy = nullptr;
    PrefCreateFn pref_create = nullptr;
    PrefSetAttrFn pref_set_attr = nullptr;
    PrefDestroyFn pref_destroy = nullptr;
    HeuristicFn get_heuristic = nullptr;
    MatmulFn matmul = nullptr;
    bool ready = false;
};

static const MoeCublasLtApi& get_moe_cublaslt_api() {
    static MoeCublasLtApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        auto resolve = [](void* handle, const char* sym) -> void* {
            void* p = dlsym(RTLD_DEFAULT, sym);
            if (!p && handle) p = dlsym(handle, sym);
            return p;
        };
        void* dl = nullptr;
        if (!dlsym(RTLD_DEFAULT, "cublasLtMatmul")) {
            dl = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
        }
        api.create          = reinterpret_cast<MoeCublasLtApi::CreateFn>(resolve(dl, "cublasLtCreate"));
        api.destroy         = reinterpret_cast<MoeCublasLtApi::DestroyFn>(resolve(dl, "cublasLtDestroy"));
        api.desc_create     = reinterpret_cast<MoeCublasLtApi::DescCreateFn>(resolve(dl, "cublasLtMatmulDescCreate"));
        api.desc_set_attr   = reinterpret_cast<MoeCublasLtApi::DescSetAttrFn>(resolve(dl, "cublasLtMatmulDescSetAttribute"));
        api.desc_destroy    = reinterpret_cast<MoeCublasLtApi::DescDestroyFn>(resolve(dl, "cublasLtMatmulDescDestroy"));
        api.layout_create   = reinterpret_cast<MoeCublasLtApi::LayoutCreateFn>(resolve(dl, "cublasLtMatrixLayoutCreate"));
        api.layout_set_attr = reinterpret_cast<MoeCublasLtApi::LayoutSetAttrFn>(resolve(dl, "cublasLtMatrixLayoutSetAttribute"));
        api.layout_destroy  = reinterpret_cast<MoeCublasLtApi::LayoutDestroyFn>(resolve(dl, "cublasLtMatrixLayoutDestroy"));
        api.pref_create     = reinterpret_cast<MoeCublasLtApi::PrefCreateFn>(resolve(dl, "cublasLtMatmulPreferenceCreate"));
        api.pref_set_attr   = reinterpret_cast<MoeCublasLtApi::PrefSetAttrFn>(resolve(dl, "cublasLtMatmulPreferenceSetAttribute"));
        api.pref_destroy    = reinterpret_cast<MoeCublasLtApi::PrefDestroyFn>(resolve(dl, "cublasLtMatmulPreferenceDestroy"));
        api.get_heuristic   = reinterpret_cast<MoeCublasLtApi::HeuristicFn>(resolve(dl, "cublasLtMatmulAlgoGetHeuristic"));
        api.matmul          = reinterpret_cast<MoeCublasLtApi::MatmulFn>(resolve(dl, "cublasLtMatmul"));
        api.ready = api.create && api.destroy && api.desc_create && api.desc_set_attr && api.desc_destroy &&
                    api.layout_create && api.layout_set_attr && api.layout_destroy &&
                    api.pref_create && api.pref_set_attr && api.pref_destroy &&
                    api.get_heuristic && api.matmul;
    });
    return api;
}


struct MoeFp8LtStreamSlot {
    bool valid = false;
    bool pinned_by_graph = false;
    bool ws_alloc_failed = false;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t handle = nullptr;
};

struct MoeFp8LtDeferredHandle {
    int dev = -1;
    cublasLtHandle_t handle = nullptr;
};

struct MoeFp8LtStreamTable {
    std::mutex mu;
    MoeFp8LtStreamSlot slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    MoeFp8LtDeferredHandle deferred[es_internal::kEsMaxDevices * es_internal::kEsMaxStreams] = {};
    int deferred_count = 0;
};

// Intentionally leak-on-exit (no static destructor CUDA runtime calls) to avoid
// static-destruction-order crashes after CUDA driver shutdown; stream churn is
// reclaimed by moe_fp8_lt_on_release via es_register_stream_release_cb().
static MoeFp8LtStreamTable& moe_fp8_lt_table() {
    static MoeFp8LtStreamTable* tbl = new MoeFp8LtStreamTable();
    return *tbl;
}

static uint8_t* get_moe_fp8_lt_ws(size_t need_bytes, cudaStream_t s) {
    if (need_bytes == 0) return nullptr;
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<uint8_t>(
        s_slots, s_ret, s_mu, nullptr, 0, need_bytes, false, s);
}

static void moe_fp8_lt_destroy_handles(int target_dev, const cublasLtHandle_t* handles, int count) {
    const MoeCublasLtApi& api = get_moe_cublaslt_api();
    if (!api.destroy) return;
    for (int i = 0; i < count; ++i) {
        if (!handles[i]) continue;
        cublasStatus_t dst = api.destroy(handles[i]);
        if (dst != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "moe_fp8_lt: cublasLtDestroy failed on dev=%d status=%d\n",
                    target_dev, (int)dst);
        }
    }
}

static void moe_fp8_lt_drain_deferred(int dev) {
    if (dev < 0 || dev >= es_internal::kEsMaxDevices) return;
    if (es_internal::es_dev_active_captured_graphs(dev) > 0) return;
    auto& tbl = moe_fp8_lt_table();
    cublasLtHandle_t to_destroy[es_internal::kEsMaxDevices * es_internal::kEsMaxStreams];
    int n_destroy = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < tbl.deferred_count; ) {
            if (tbl.deferred[i].dev == dev) {
                to_destroy[n_destroy++] = tbl.deferred[i].handle;
                tbl.deferred[i] = tbl.deferred[--tbl.deferred_count];
                tbl.deferred[tbl.deferred_count] = {};
            } else {
                ++i;
            }
        }
    }
    if (n_destroy == 0) return;
    int prev_dev = -1;
    bool switched = false;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
        fprintf(stderr, "moe_fp8_lt_drain_deferred: cudaGetDevice failed for dev=%d; deferring %d handle(s)\n",
                dev, n_destroy);
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < es_internal::kEsMaxDevices * es_internal::kEsMaxStreams) {
                tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
            } else {
                fprintf(stderr, "moe_fp8_lt_drain_deferred: deferred table full on dev=%d\n", dev);
            }
        }
        return;
    }
    if (prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            std::lock_guard<std::mutex> lock(tbl.mu);
            for (int i = 0; i < n_destroy; ++i) {
                if (tbl.deferred_count < es_internal::kEsMaxDevices * es_internal::kEsMaxStreams) {
                    tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
                } else {
                    fprintf(stderr, "moe_fp8_lt_drain_deferred: deferred table full on dev=%d\n", dev);
                }
            }
            return;
        }
        switched = true;
    }
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "moe_fp8_lt_drain_deferred: cudaDeviceSynchronize failed on dev=%d: %s\n",
                dev, cudaGetErrorString(sync_err));
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < es_internal::kEsMaxDevices * es_internal::kEsMaxStreams) {
                tbl.deferred[tbl.deferred_count++] = {dev, to_destroy[i]};
            } else {
                fprintf(stderr, "moe_fp8_lt_drain_deferred: deferred table full on dev=%d\n", dev);
            }
        }
    } else {
        moe_fp8_lt_destroy_handles(dev, to_destroy, n_destroy);
    }
    if (switched) (void)cudaSetDevice(prev_dev);
}

static void moe_fp8_lt_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= es_internal::kEsMaxDevices) return;
    auto& tbl = moe_fp8_lt_table();
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            MoeFp8LtStreamSlot& sl = tbl.slots[dev][i];
            if (sl.valid && sl.stream == s) {
                sl.pinned_by_graph = false;
            }
        }
    }
    moe_fp8_lt_drain_deferred(dev);
}

static void moe_fp8_lt_on_release(int cur_dev, cudaStream_t s) {
    auto& tbl = moe_fp8_lt_table();
    int target_dev = -1;
    int other_match_devs = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        if (cur_dev >= 0 && cur_dev < es_internal::kEsMaxDevices) {
            for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
                if (tbl.slots[cur_dev][i].valid && tbl.slots[cur_dev][i].stream == s) {
                    target_dev = cur_dev;
                    break;
                }
            }
        }
        if (target_dev < 0) {
            for (int dev = 0; dev < es_internal::kEsMaxDevices; ++dev) {
                bool found = false;
                for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
                    if (tbl.slots[dev][i].valid && tbl.slots[dev][i].stream == s) {
                        found = true;
                        break;
                    }
                }
                if (found) {
                    if (target_dev < 0) target_dev = dev;
                    else ++other_match_devs;
                }
            }
        }
    }
    if (target_dev < 0) return;
    if (other_match_devs > 0) {
        fprintf(stderr,
                "moe_fp8_lt_on_release: WARN %d additional device(s) hold matching stream=%p; releasing dev=%d\n",
                other_match_devs, (void*)s, target_dev);
    }

    int prev_dev = cur_dev;
    bool switched = false;
    if (target_dev != cur_dev) {
        if (cudaSetDevice(target_dev) != cudaSuccess) {
            fprintf(stderr, "moe_fp8_lt_on_release: cudaSetDevice(%d) failed\n", target_dev);
            (void)cudaGetLastError();
            return;
        }
        switched = (prev_dev >= 0 && prev_dev < es_internal::kEsMaxDevices);
    }

    bool capturing = false;
    if (!es_internal::es_stream_capture_query(s, &capturing) || capturing) {
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    const int32_t dev_active = es_internal::es_dev_active_captured_graphs(target_dev);
    cublasLtHandle_t to_destroy[es_internal::kEsMaxStreams];
    int n_destroy = 0;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            MoeFp8LtStreamSlot& sl = tbl.slots[target_dev][i];
            if (!sl.valid || sl.stream != s) continue;
            if (sl.pinned_by_graph) {
                fprintf(stderr,
                        "moe_fp8_lt_on_release: skipping slot=%d dev=%d (pinned_by_graph=true, dev_active=%d)\n",
                        i, target_dev, dev_active);
                continue;
            }
            if (sl.handle && n_destroy < es_internal::kEsMaxStreams) {
                to_destroy[n_destroy++] = sl.handle;
            }
            sl = MoeFp8LtStreamSlot{};
        }
    }
    if (n_destroy == 0) {
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    cudaError_t sync_err = cudaStreamSynchronize(s);
    if (sync_err != cudaSuccess) {
        fprintf(stderr,
                "moe_fp8_lt_on_release: cudaStreamSynchronize failed on dev=%d (%s); deferring %d handle(s)\n",
                target_dev, cudaGetErrorString(sync_err), n_destroy);
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < n_destroy; ++i) {
            if (tbl.deferred_count < es_internal::kEsMaxDevices * es_internal::kEsMaxStreams) {
                tbl.deferred[tbl.deferred_count++] = {target_dev, to_destroy[i]};
            } else {
                fprintf(stderr, "moe_fp8_lt_on_release: deferred table full on dev=%d\n", target_dev);
            }
        }
        if (switched) (void)cudaSetDevice(prev_dev);
        return;
    }

    moe_fp8_lt_destroy_handles(target_dev, to_destroy, n_destroy);
    if (switched) (void)cudaSetDevice(prev_dev);
    if (dev_active == 0) {
        moe_fp8_lt_drain_deferred(target_dev);
    }
}

static bool ensure_moe_fp8_lt_callbacks_registered() {
    static std::atomic<bool> s_reg{false};
    if (s_reg.load(std::memory_order_acquire)) return true;
    const bool u = es_internal::es_register_stream_graph_unpin_cb(&moe_fp8_lt_on_unpin);
    const bool r = es_internal::es_register_stream_release_cb(&moe_fp8_lt_on_release);
    if (u && r) {
        s_reg.store(true, std::memory_order_release);
        return true;
    }
    fprintf(stderr, "moe_fp8_lt: callback registration failed (unpin=%d release=%d)\n",
            (int)u, (int)r);
    return false;
}

static bool run_moe_cublaslt_fp8_strided(
    const void* w_fp8_bmk,
    const void* x_fp8_bnk,
    void* y_f16_bnm,
    const float* d_scale_w,
    const float* d_scale_x,
    int32_t B,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    const MoeCublasLtApi& api = get_moe_cublaslt_api();
    if (!api.ready || B <= 0 || M <= 0 || N <= 0 || K <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= es_internal::kEsMaxDevices) return false;
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(stream, &capturing) || capturing) return false;
    if (!ensure_moe_fp8_lt_callbacks_registered()) return false;

    struct PlanCacheEntry {
        bool valid = false;
        int dev = -1;
        int32_t B = 0, M = 0, N = 0, K = 0;
        const float* sa = nullptr;
        const float* sb = nullptr;
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t algo = {};
    };
    constexpr int CACHE_SZ = 512;
    constexpr int PROBE_MAX = 16;

    cublasLtHandle_t lt_h = nullptr;
    void* ws_ptr = nullptr;
    size_t ws_bytes = 0;
    bool plan_hit = false;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulAlgo_t cached_algo = {};

    auto& tbl = moe_fp8_lt_table();
    static PlanCacheEntry plan_cache[CACHE_SZ];

    bool need_ws = true;
    {
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            const MoeFp8LtStreamSlot& sl = tbl.slots[dev][i];
            if (sl.valid && sl.stream == stream) {
                need_ws = !sl.ws_alloc_failed;
                break;
            }
        }
    }
    if (need_ws) {
        constexpr size_t kMoeFp8LtWsBytes = 32ULL * 1024ULL * 1024ULL;
        uint8_t* p = get_moe_fp8_lt_ws(kMoeFp8LtWsBytes, stream);
        if (p != nullptr) {
            ws_ptr = p;
            ws_bytes = kMoeFp8LtWsBytes;
        }
    }

    uint64_t pa = reinterpret_cast<uintptr_t>(d_scale_w);
    uint64_t pb = reinterpret_cast<uintptr_t>(d_scale_x);
    uint32_t h = (uint32_t)dev * 2654435761u ^ ((uint32_t)B * 40503u) ^
                 ((uint32_t)M * 2246822519u) ^ ((uint32_t)N * 3266489917u) ^
                 ((uint32_t)K * 668265263u) ^ (uint32_t)(pa ^ (pa >> 16)) ^
                 ((uint32_t)(pb ^ (pb >> 16)) * 1597334677u);
    int base_slot = (int)(h & (CACHE_SZ - 1));

    // Hold tbl.mu across lookup, insertion, and async cublasLtMatmul CPU submission so
    // concurrent slot release/eviction never destroys live handles or descriptors.
    std::lock_guard<std::mutex> lock(tbl.mu);
    int match = -1;
    int free_idx = -1;
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        if (tbl.slots[dev][i].valid) {
            if (tbl.slots[dev][i].stream == stream) {
                match = i;
                break;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    int slot_idx = (match >= 0) ? match : free_idx;
    if (slot_idx < 0) return false;
    MoeFp8LtStreamSlot& sl = tbl.slots[dev][slot_idx];
    if (!sl.handle) {
        if (api.create(&sl.handle) != CUBLAS_STATUS_SUCCESS) {
            sl.handle = nullptr;
            return false;
        }
    }
    if (match < 0) {
        sl.pinned_by_graph = false;
        sl.ws_alloc_failed = false;
    }
    if (need_ws && ws_ptr == nullptr) {
        sl.ws_alloc_failed = true;
    } else if (ws_ptr != nullptr) {
        sl.ws_alloc_failed = false;
    }
    sl.valid = true;
    sl.stream = stream;
    lt_h = sl.handle;
    for (int p = 0; p < PROBE_MAX; ++p) {
        const PlanCacheEntry& e = plan_cache[(base_slot + p) & (CACHE_SZ - 1)];
        if (!e.valid) break;
        if (e.dev == dev && e.B == B && e.M == M && e.N == N && e.K == K &&
            e.sa == d_scale_w && e.sb == d_scale_x) {
            op_desc = e.op_desc;
            a_desc = e.a_desc;
            b_desc = e.b_desc;
            c_desc = e.c_desc;
            cached_algo = e.algo;
            plan_hit = true;
            break;
        }
    }

    if (!plan_hit) {
        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup_new = [&]() {
            if (pref) api.pref_destroy(pref);
            if (c_desc) api.layout_destroy(c_desc);
            if (b_desc) api.layout_destroy(b_desc);
            if (a_desc) api.layout_destroy(a_desc);
            if (op_desc) api.desc_destroy(op_desc);
        };

        if (api.desc_create(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        int8_t fast_accum = 1;
        const void* sa_p = (const void*)d_scale_w;
        const void* sb_p = (const void*)d_scale_x;
        if (api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_p, sizeof(sa_p)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_p, sizeof(sb_p)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }

        if (api.layout_create(&a_desc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)M, (int64_t)K) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&b_desc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)N, (int64_t)K) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&c_desc, CUDA_R_16F, (uint64_t)M, (uint64_t)N, (int64_t)M) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }
        if (B > 1) {
            int32_t batch_cnt = B;
            int64_t strA = (int64_t)M * K;
            int64_t strB = (int64_t)N * K;
            int64_t strC = (int64_t)M * N;
            if (api.layout_set_attr(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC)) != CUBLAS_STATUS_SUCCESS) {
                cleanup_new(); return false;
            }
        }

        if (api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }
        uint64_t max_ws = (uint64_t)ws_bytes;
        if (api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }
        cublasLtMatmulHeuristicResult_t heur = {};
        int returned = 0;
        cublasStatus_t hst = api.get_heuristic(
            lt_h, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);
        api.pref_destroy(pref);
        pref = nullptr;
        if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            cleanup_new(); return false;
        }
        cached_algo = heur.algo;

        int ins_slot = base_slot;
        for (int p = 0; p < PROBE_MAX; ++p) {
            int s = (base_slot + p) & (CACHE_SZ - 1);
            if (!plan_cache[s].valid) {
                ins_slot = s;
                break;
            }
        }
        PlanCacheEntry& dst = plan_cache[ins_slot];
        if (dst.valid) {
            if (dst.c_desc) api.layout_destroy(dst.c_desc);
            if (dst.b_desc) api.layout_destroy(dst.b_desc);
            if (dst.a_desc) api.layout_destroy(dst.a_desc);
            if (dst.op_desc) api.desc_destroy(dst.op_desc);
        }
        dst = PlanCacheEntry{true, dev, B, M, N, K, d_scale_w, d_scale_x,
                             op_desc, a_desc, b_desc, c_desc, cached_algo};
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = api.matmul(
        lt_h, op_desc, &alpha, w_fp8_bmk, a_desc, x_fp8_bnk, b_desc, &beta,
        y_f16_bnm, c_desc, y_f16_bnm, c_desc, &cached_algo, ws_ptr, ws_bytes, stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

// Blackwell (sm_120+) strided-batched FP8 E4M3 MoE prefill path (rows >= 128 with max_c >= 4 guard, uniform & mixed bpw).
// Sorts active experts by token count descending, groups into L2-resident B <= 16 batches with tight padding,
// fuses Gate+Up gather + FWHT-128 + FP8 quant into a single pass (eliminating FP16 intermediate roundtrips),
// reconstructs EXL3 weights directly to 1-byte FP8 E4M3, runs 3 cached strided-batched cublasLtMatmul FP8 calls
// per batch, and scatters directly into out_f16 via L2-resident FP16x2 reductions.

template <int cb>
static bool try_moe_exl3_fp8_strided_cublas(
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err)
{
    if ((hidden_dim & 127) != 0 || (inter_dim & 127) != 0) {
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (!get_moe_cublaslt_api().ready) {
        return false;
    }

    const size_t recon_max_bytes = es_internal::get_recon_f16_max_bytes();
    const size_t w_fp8_bytes = (size_t)hidden_dim * (size_t)inter_dim;
    if (w_fp8_bytes == 0 || w_fp8_bytes > recon_max_bytes) {
        return false;
    }
    // Keep reconstructed FP8 weight batch + activations + FP16 output L2-resident (~26-32 MB weights).
    constexpr int MAX_BATCH_EXPERTS = 16;
    constexpr size_t L2_WEIGHT_BUDGET = 32ULL * 1024ULL * 1024ULL;
    const size_t budget = recon_max_bytes < L2_WEIGHT_BUDGET ? recon_max_bytes : L2_WEIGHT_BUDGET;
    int max_B = (int)(budget / w_fp8_bytes);
    if (max_B > MAX_BATCH_EXPERTS) max_B = MAX_BATCH_EXPERTS;
    if (max_B < 1) max_B = 1;

    MoeRuntimeWorkspace* ws_p = es_internal_moe_rt::get_moe_ws(stream);
    if (!ws_p) return false;
    MoeRuntimeWorkspace& ws = *ws_p;
    es_internal_moe_rt::MoeCublasHostState& ch = es_internal_moe_rt::get_moe_cublas_host();
    if (!ch.ensure_init()) return false;
    es_internal_moe_rt::MoeCublasPinnedHost* ph = ch.pinned;

    if (cudaMemcpyAsync(ph->counts, ws.counts, MOE_MAX_EXPERTS * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaEventRecord(ch.counts_ev, stream) != cudaSuccess ||
        cudaEventSynchronize(ch.counts_ev) != cudaSuccess) {
        return false;
    }

    const size_t out_elems = (size_t)rows * (size_t)hidden_dim;

    int32_t h_offsets[MOE_MAX_EXPERTS + 1];
    int32_t active_eids[MOE_MAX_EXPERTS];
    int32_t num_active = 0;
    int32_t off_acc = 0;
    int32_t max_c_all = 0;
    for (int32_t e = 0; e < MOE_MAX_EXPERTS; ++e) {
        h_offsets[e] = off_acc;
        int32_t c = ph->counts[e];
        if (c > 0) {
            active_eids[num_active++] = e;
            off_acc += c;
            if (c > max_c_all) max_c_all = c;
        }
    }
    h_offsets[MOE_MAX_EXPERTS] = off_acc;

    if (num_active == 0) {
        *out_err = cudaMemsetAsync(out_f16, 0, out_elems * sizeof(half), stream);
        return true;
    }
    // Guard small-batch over-padding: avoid strided n_pad=16 when the busiest expert has < 4 tokens.
    if (max_c_all < 8 || off_acc < num_active * 8) {
        return false;
    }

    // Sort active experts by token count descending (insertion sort on <= 2048 items, <5 us).
    for (int32_t i = 1; i < num_active; ++i) {
        int32_t key_e = active_eids[i];
        int32_t key_c = ph->counts[key_e];
        int32_t j = i - 1;
        while (j >= 0 && ph->counts[active_eids[j]] < key_c) {
            active_eids[j + 1] = active_eids[j];
            --j;
        }
        active_eids[j + 1] = key_e;
    }

    if (ch.h2d_recorded) {
        if (cudaEventSynchronize(ch.h2d_ev) != cudaSuccess) {
            return false;
        }
    }

    struct Fp8BatchInfo {
        int32_t exp_start;
        int32_t exp_count;
        int32_t max_c;
        int32_t n_pad;
    };
    Fp8BatchInfo batches[MOE_MAX_EXPERTS];
    int32_t num_batches = 0;
    int32_t peak_B = 0;
    size_t peak_padded_rows = 0;

    int32_t* h_eids = ph->eids;
    int32_t* h_pair_off = ph->pair_off;
    int32_t* h_bcounts = ph->batch_counts;

    const size_t max_padded_rows_target = (recon_max_bytes >= (256ULL << 20)) ? 32768ULL : 8192ULL;
    int32_t idx = 0;
    while (idx < num_active) {
        int32_t b_start = idx;
        int32_t max_c = ph->counts[active_eids[idx]];
        int32_t n_pad = (max_c + 15) & ~15;
        int32_t b_cnt = 0;
        while (idx < num_active && b_cnt < max_B) {
            int32_t e = active_eids[idx];
            int32_t c = ph->counts[e];
            if (b_cnt > 0 && (size_t)(b_cnt + 1) * (size_t)n_pad > max_padded_rows_target) {
                break;
            }
            // Tight padding guard: split batch if token count drops below 75% of max_c (for max_c > 64).
            if (b_cnt > 0 && max_c > 64 && c * 4 < max_c * 3) {
                break;
            }
            h_eids[idx] = e;
            h_pair_off[idx] = h_offsets[e];
            h_bcounts[idx] = c;
            ++b_cnt;
            ++idx;
        }
        batches[num_batches++] = Fp8BatchInfo{b_start, b_cnt, max_c, n_pad};
        if (b_cnt > peak_B) peak_B = b_cnt;
        size_t pr = (size_t)b_cnt * (size_t)n_pad;
        if (pr > peak_padded_rows) peak_padded_rows = pr;
    }

    void* w_recon_fp8 = (void*)es_internal::get_recon_f16_scratch((size_t)peak_B * w_fp8_bytes, stream);
    if (!w_recon_fp8) return false;

    const bool same_gu_suh = (d_gate_suh == d_up_suh);
    const size_t max_dim = (size_t)(hidden_dim > inter_dim ? hidden_dim : inter_dim);
    const size_t need_down_f16_halfs = peak_padded_rows * (size_t)hidden_dim;
    const size_t x_gate_fp8_bytes = peak_padded_rows * max_dim;
    const size_t need_x_fp8_bytes = same_gu_suh ? x_gate_fp8_bytes : (x_gate_fp8_bytes + peak_padded_rows * (size_t)hidden_dim);
    const size_t need_inter_halfs = (size_t)2 * peak_padded_rows * (size_t)inter_dim;
    if (ws.ensure_fp8_batch(
            need_down_f16_halfs, 0, need_x_fp8_bytes, need_inter_halfs, stream) != cudaSuccess) {
        return false;
    }

    if (cudaMemcpyAsync(ws.d_batch_eids, h_eids, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_batch_pair_off, h_pair_off, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_batch_counts, h_bcounts, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    if (cudaEventRecord(ch.h2d_ev, stream) == cudaSuccess) {
        ch.h2d_recorded = true;
    }

    half* down_out_f16 = ws.cublas_x_buf;
    __nv_fp8_e4m3* x_gate_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(ws.cublas_x_fp8_buf);
    __nv_fp8_e4m3* x_up_fp8 = same_gu_suh ? nullptr : (x_gate_fp8 + x_gate_fp8_bytes);
    half* gate_out = ws.cublas_inter_buf;
    half* up_out = ws.cublas_inter_buf + peak_padded_rows * (size_t)inter_dim;

    uint32_t* d_scales = ws.d_fp8_scales;
    const float* d_scale_gate = reinterpret_cast<const float*>(d_scales) + 1;
    const float* d_scale_up = same_gu_suh ? d_scale_gate : (reinterpret_cast<const float*>(d_scales) + 3);
    const float* d_scale_act = reinterpret_cast<const float*>(d_scales) + 5;
    const float* d_scale_w = reinterpret_cast<const float*>(d_scales) + 6;

    // Once per layer: compute hidden_f16 and suh absmax for single-pass FP8 gather.
    {
        cudaError_t err = cudaMemsetAsync(d_scales, 0, 8 * sizeof(uint32_t), stream);
        if (err != cudaSuccess) { *out_err = err; return true; }
        unsigned amax_blocks = (unsigned)(((out_elems >> 3) + 255) / 256);
        if (amax_blocks > 512) amax_blocks = 512;
        if (amax_blocks == 0) amax_blocks = 1;
        moe_hidden_suh_amax_kernel<<<amax_blocks, 256, 0, stream>>>(
            hidden_f16, out_elems, d_gate_suh, d_up_suh,
            ws.d_batch_eids, num_active, hidden_dim, d_scales);
        err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }
    }

    const int32_t hid_blk = (hidden_dim + 511) / 512;
    const int32_t gu_ntiles = inter_dim >> 4;
    const int32_t gu_ktiles = hidden_dim >> 4;
    const int32_t dn_ntiles = hidden_dim >> 4;
    const int32_t dn_ktiles = inter_dim >> 4;
    const bool det_mode = (es_get_deterministic_mode() != 0);
    const size_t det_elems = (size_t)rows * (size_t)top_k * (size_t)hidden_dim;
    const bool use_det = (det_mode || det_elems * sizeof(half) <= (128ULL << 20)) &&
                         (ws.ensure_prefill_det_partials(det_elems, stream) == cudaSuccess);

    for (int32_t bi_idx = 0; bi_idx < num_batches; ++bi_idx) {
        const Fp8BatchInfo& bi = batches[bi_idx];
        const int32_t B = bi.exp_count;
        const int32_t max_c = bi.max_c;
        const int32_t n_pad = bi.n_pad;
        const int32_t* d_eids_b = ws.d_batch_eids + bi.exp_start;
        const int32_t* d_poff_b = ws.d_batch_pair_off + bi.exp_start;
        const int32_t* d_cnts_b = ws.d_batch_counts + bi.exp_start;

        dim3 gu_recon_grid((unsigned)gu_ntiles, (unsigned)((gu_ktiles + 3) / 4), (unsigned)B);
        dim3 dn_recon_grid((unsigned)dn_ntiles, (unsigned)((dn_ktiles + 3) / 4), (unsigned)B);

        // 1. Single-pass fused Gate (+Up if !same_gu_suh) gather + FWHT-128 + FP8 quant + tail zero-pad.
        dim3 gather_grid((unsigned)(B * n_pad), (unsigned)hid_blk, 1);
        moe_gather_had_padded_fp8_kernel<<<gather_grid, 128, 0, stream>>>(
            hidden_f16, ws.sorted_pairs, d_eids_b, d_poff_b, d_cnts_b,
            d_gate_suh, d_up_suh, x_gate_fp8, x_up_fp8, d_scales,
            n_pad, hidden_dim, top_k);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }

        // 2. Reconstruct Gate weights [B, inter_dim, hidden_dim] directly to FP8 + strided-batched FP8 GEMM.
        err = es_internal::launch_exl3_reconstruct_fp8_batch_bits(
            cb, gu_recon_grid, dim3(128, 1, 1), stream,
            d_gate_trellis, d_eids_b, w_recon_fp8, hidden_dim, inter_dim, gate_up_bpw,
            gate_up_bpw == 0 ? d_gate_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_cublaslt_fp8_strided(
                w_recon_fp8, x_gate_fp8, gate_out, d_scale_w, d_scale_gate,
                B, inter_dim, n_pad, hidden_dim, stream)) {
            if (bi_idx == 0) return false;  // Clean fallback before touching out_f16.
            *out_err = cudaErrorUnknown;
            return true;
        }

        if (bi_idx == 0 && !use_det) {
            err = cudaMemsetAsync(out_f16, 0, out_elems * sizeof(half), stream);
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 3. Reconstruct Up weights + strided-batched FP8 GEMM (directly from x_up_fp8 or x_gate_fp8).
        err = es_internal::launch_exl3_reconstruct_fp8_batch_bits(
            cb, gu_recon_grid, dim3(128, 1, 1), stream,
            d_up_trellis, d_eids_b, w_recon_fp8, hidden_dim, inter_dim, gate_up_bpw,
            gate_up_bpw == 0 ? d_up_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_cublaslt_fp8_strided(
                w_recon_fp8, same_gu_suh ? x_gate_fp8 : x_up_fp8, up_out, d_scale_w, d_scale_up,
                B, inter_dim, n_pad, hidden_dim, stream)) {
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 4. Packed fused gate_svh + up_svh + SwiGLU + down_suh + act absmax in-place into gate_out.
        {
            const int32_t act_tasks = B * max_c * (inter_dim >> 7);
            const unsigned act_blocks = (unsigned)((act_tasks + 3) / 4);
            moe_svh_swiglu_dsuh_padded_absmax_kernel<<<act_blocks, 128, 0, stream>>>(
                gate_out, up_out, d_eids_b, d_cnts_b,
                d_gate_svh, d_up_svh, d_down_suh, d_scales,
                B, max_c, n_pad, inter_dim);
            err = cudaGetLastError();
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 5. Warp-per-row quantize act_f16 -> x_gate_fp8.
        {
            const unsigned q_blocks = (unsigned)((B * n_pad + 3) / 4);
            moe_f16_to_fp8_padded_kernel<<<q_blocks, 128, 0, stream>>>(
                gate_out, x_gate_fp8, d_cnts_b, d_scales, 4, 5, B, n_pad, inter_dim);
            err = cudaGetLastError();
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 6. Reconstruct Down weights + strided-batched FP8 GEMM into down_out_f16.
        err = es_internal::launch_exl3_reconstruct_fp8_batch_bits(
            cb, dn_recon_grid, dim3(128, 1, 1), stream,
            d_down_trellis, d_eids_b, w_recon_fp8, inter_dim, hidden_dim, down_bpw,
            down_bpw == 0 ? d_down_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_cublaslt_fp8_strided(
                w_recon_fp8, x_gate_fp8, down_out_f16, d_scale_w, d_scale_act,
                B, hidden_dim, n_pad, inter_dim, stream)) {
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 7. Direct scatter into det_partials (deterministic) or FP16x2 scatter-add into out_f16.
        err = es_internal::launch_moe_svh_scatter_add_padded_f16(
            stream, down_out_f16, d_weights, ws.sorted_pairs, d_eids_b, d_poff_b, d_cnts_b,
            d_down_svh, out_f16, B, max_c, n_pad, hidden_dim, top_k,
            use_det ? ws.prefill_det_partials : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }
    }

    if (use_det) {
        *out_err = es_internal::launch_moe_det_reduce_f16_to_f16(
            ws.prefill_det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim, stream);
    } else {
        *out_err = cudaSuccess;
    }
    return true;
}
#endif

}  // namespace

namespace es_internal_moe_rt {

bool try_moe_exl3_fp8_strided_cublas_cb(int32_t cb, 
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err) {
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120600
    if (cb == 0) return try_moe_exl3_fp8_strided_cublas<0>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
    if (cb == 1) return try_moe_exl3_fp8_strided_cublas<1>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
    if (cb == 2) return try_moe_exl3_fp8_strided_cublas<2>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
#else
    (void)cb;
    (void)stream;
    (void)hidden_f16;
    (void)d_expert_ids;
    (void)d_weights;
    (void)d_gate_trellis;
    (void)d_gate_suh;
    (void)d_gate_svh;
    (void)d_up_trellis;
    (void)d_up_suh;
    (void)d_up_svh;
    (void)d_down_trellis;
    (void)d_down_suh;
    (void)d_down_svh;
    (void)out_f16;
    (void)rows;
    (void)hidden_dim;
    (void)inter_dim;
    (void)top_k;
    (void)gate_up_bpw;
    (void)down_bpw;
    (void)d_gate_bpw;
    (void)d_up_bpw;
    (void)d_down_bpw;
    (void)out_err;
#endif
    return false;
}

}  // namespace es_internal_moe_rt
