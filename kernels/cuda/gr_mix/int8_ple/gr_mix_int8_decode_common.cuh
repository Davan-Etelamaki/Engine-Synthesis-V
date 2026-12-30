#pragma once

#include "gr_mix/batch_fp16/gr_mix_common.cuh"
#include "common/es_l2_hint.cuh"
#include "common/es_nvfp4_4over6.cuh"
#include "common/es_pdl.cuh"
#include <cooperative_groups.h>
#include <type_traits>

namespace gr_i8_dec_internal {

__device__ __forceinline__ int gr_dp4a_i4(int4 a, int4 b, int acc = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int acc0 = __dp4a(a.x, b.x, acc);
    int acc1 = __dp4a(a.y, b.y, 0);
    acc0 = __dp4a(a.z, b.z, acc0);
    acc1 = __dp4a(a.w, b.w, acc1);
    return acc0 + acc1;
#else
    acc = __dp4a(a.x, b.x, acc); acc = __dp4a(a.y, b.y, acc);
    acc = __dp4a(a.z, b.z, acc); return __dp4a(a.w, b.w, acc);
#endif
}

__device__ __forceinline__ void gr_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    d0 = c0;
    d1 = c1;
    d2 = c2;
    d3 = c3;
#endif
}

__device__ __forceinline__ float gr_dot_f16x8(uint4 a, uint4 b, float acc) {
    float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&a.x));
    float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&a.y));
    float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&a.z));
    float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&a.w));
    float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&b.x));
    float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&b.y));
    float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&b.z));
    float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&b.w));
    float acc0 = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, acc))));
    float acc1 = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, fmaf(a3.x, b3.x, a3.y * b3.y)));
    return acc0 + acc1;
}

__device__ __forceinline__ void gr_load_apply8(
    const float* __restrict__ s_ptr, const half* __restrict__ sub_ptr,
    float pw, int d8_idx, bool vec4_s, bool vec8_sub, float4& sv0, float4& sv1)
{
    if (vec4_s && vec8_sub) {
        const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
        sv0 = s4[d8_idx << 1];
        sv1 = s4[(d8_idx << 1) + 1];
        uint4 sub_u4 = reinterpret_cast<const uint4*>(sub_ptr)[d8_idx];
        float2 sb0 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.x));
        float2 sb1 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.y));
        float2 sb2 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.z));
        float2 sb3 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.w));
        sv0.x = fmaf(pw, sb0.x, sv0.x); sv0.y = fmaf(pw, sb0.y, sv0.y);
        sv0.z = fmaf(pw, sb1.x, sv0.z); sv0.w = fmaf(pw, sb1.y, sv0.w);
        sv1.x = fmaf(pw, sb2.x, sv1.x); sv1.y = fmaf(pw, sb2.y, sv1.y);
        sv1.z = fmaf(pw, sb3.x, sv1.z); sv1.w = fmaf(pw, sb3.y, sv1.w);
    } else {
        int d0 = d8_idx << 3;
        sv0 = make_float4(
            fmaf(pw, __half2float(sub_ptr[d0 + 0]), s_ptr[d0 + 0]), fmaf(pw, __half2float(sub_ptr[d0 + 1]), s_ptr[d0 + 1]),
            fmaf(pw, __half2float(sub_ptr[d0 + 2]), s_ptr[d0 + 2]), fmaf(pw, __half2float(sub_ptr[d0 + 3]), s_ptr[d0 + 3]));
        sv1 = make_float4(
            fmaf(pw, __half2float(sub_ptr[d0 + 4]), s_ptr[d0 + 4]), fmaf(pw, __half2float(sub_ptr[d0 + 5]), s_ptr[d0 + 5]),
            fmaf(pw, __half2float(sub_ptr[d0 + 6]), s_ptr[d0 + 6]), fmaf(pw, __half2float(sub_ptr[d0 + 7]), s_ptr[d0 + 7]));
    }
}

__device__ __forceinline__ float gr_fast_sigmoid(float x) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
    return __fdividef(1.0f, 1.0f + e);
}

template <int NUM_WARPS>
__device__ __forceinline__ float gr_block_sum_1sync(float val, float* sh_warps) {
    val = gr_warp_sum(val);
    if ((threadIdx.x & 31) == 0) sh_warps[threadIdx.x >> 5] = val;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) t += sh_warps[w];
    return t;
}

template <typename KernelFunc, typename... Args>
inline cudaError_t launch_kernel_cluster_pdl(
    KernelFunc kernel, dim3 grid, dim3 block, unsigned int cluster_x,
    size_t smem_bytes, cudaStream_t stream, Args... args)
{
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {cluster_x, 1u, 1u};
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

__device__ __forceinline__ void gr_norm8_apply_weight(
    float4 sv0, float4 sv1, const half* __restrict__ nw_ptr, int d8_idx,
    bool vec8_nw, bool use_ldg, float rmr, float (&v)[8])
{
    if (nw_ptr) {
        if (vec8_nw) {
            uint4 nv = use_ldg
                ? __ldg(reinterpret_cast<const uint4*>(nw_ptr) + d8_idx)
                : reinterpret_cast<const uint4*>(nw_ptr)[d8_idx];
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
            v[0] = sv0.x * rmr * (1.0f + n0.x); v[1] = sv0.y * rmr * (1.0f + n0.y);
            v[2] = sv0.z * rmr * (1.0f + n1.x); v[3] = sv0.w * rmr * (1.0f + n1.y);
            v[4] = sv1.x * rmr * (1.0f + n2.x); v[5] = sv1.y * rmr * (1.0f + n2.y);
            v[6] = sv1.z * rmr * (1.0f + n3.x); v[7] = sv1.w * rmr * (1.0f + n3.y);
        } else {
            int d0 = d8_idx << 3;
            v[0] = sv0.x * rmr * (1.0f + __half2float(nw_ptr[d0 + 0])); v[1] = sv0.y * rmr * (1.0f + __half2float(nw_ptr[d0 + 1]));
            v[2] = sv0.z * rmr * (1.0f + __half2float(nw_ptr[d0 + 2])); v[3] = sv0.w * rmr * (1.0f + __half2float(nw_ptr[d0 + 3]));
            v[4] = sv1.x * rmr * (1.0f + __half2float(nw_ptr[d0 + 4])); v[5] = sv1.y * rmr * (1.0f + __half2float(nw_ptr[d0 + 5]));
            v[6] = sv1.z * rmr * (1.0f + __half2float(nw_ptr[d0 + 6])); v[7] = sv1.w * rmr * (1.0f + __half2float(nw_ptr[d0 + 7]));
        }
    } else {
        v[0] = sv0.x * rmr;
        v[1] = sv0.y * rmr;
        v[2] = sv0.z * rmr;
        v[3] = sv0.w * rmr;
        v[4] = sv1.x * rmr;
        v[5] = sv1.y * rmr;
        v[6] = sv1.z * rmr;
        v[7] = sv1.w * rmr;
    }
}

__device__ __forceinline__ void gr_store_f16_8(half* __restrict__ dst_f16, int d8_idx, const float (&v)[8]) {
    half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
    half2 h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
    reinterpret_cast<uint4*>(dst_f16)[d8_idx] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ void gr_quant128_halfwarp(
    const float (&v)[8], bool valid_g, int hlane, int g_out_idx,
    int4* __restrict__ dst_i8_u4, half* __restrict__ dst_sc_h, float* __restrict__ dst_sc_f)
{
    float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
    float amax = fmaxf(m0, m1);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    half sc_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(amax));
    float sc_f = __half2float(sc_h);
    float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
    if (valid_g && hlane == 0) {
        if (dst_sc_h) dst_sc_h[g_out_idx] = sc_h;
        if (dst_sc_f) dst_sc_f[g_out_idx] = sc_f;
    }

    uint32_t q0 = gr_quant4_i8(v[0], v[1], v[2], v[3], inv_sc);
    uint32_t q1 = gr_quant4_i8(v[4], v[5], v[6], v[7], inv_sc);
    uint32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
    uint32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, q1, 1);
    if (valid_g && ((hlane & 1) == 0)) {
        dst_i8_u4[(g_out_idx << 3) + (hlane >> 1)] = make_int4((int)q0, (int)q1, (int)q2, (int)q3);
    }
}

__device__ __forceinline__ void gr_load_norm_quant128_group(
    const float* __restrict__ s_ptr, const half* __restrict__ nw_ptr,
    bool vec8_src, float rmr, int g_local, int hlane, bool valid_g,
    half* __restrict__ dst_f16, int4* __restrict__ dst_i8_u4, half* __restrict__ dst_sc)
{
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_g) {
        int d8_idx = (g_local << 4) + hlane;
        if (vec8_src) {
            const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
            gr_norm8_apply_weight(s4[d8_idx << 1], s4[(d8_idx << 1) + 1], nw_ptr, d8_idx, true, false, rmr, v);
        } else {
            int d0 = d8_idx << 3;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float nw = nw_ptr ? (1.0f + __half2float(nw_ptr[d0 + u])) : 1.0f;
                v[u] = s_ptr[d0 + u] * rmr * nw;
            }
        }
        gr_store_f16_8(dst_f16, d8_idx, v);
    }
    gr_quant128_halfwarp(v, valid_g, hlane, g_local, dst_i8_u4, dst_sc, nullptr);
}


cudaError_t launch_mix_up_int8_decode_v2(
    int r_tile, int sh_t_cap, int split_k, bool update_streams,
    const int8_t* up_i8, const half* up_sc, const half* t_f16,
    const float* down_partials, float* post_out, float* dots_f32,
    float* inject_f32, const half* norm_s_f16, half* mixed_f16,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m,
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    cudaStream_t cu_stream);

cudaError_t launch_int4_cluster_and_up(
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const uint8_t* down_i4, const half* down_sc,
    const uint8_t* up_i4, const half* up_sc, const half* inject_f16,
    float rms_eps, float* post_out, float* dots_f32, half* mixed_f16,
    int32_t total_m, const GrStaticBufs& bufs, cudaStream_t cu_stream);

cudaError_t launch_norm_down_cluster_int8(
    int block_threads, int r_tile, bool exact_inject_f16,
    const float* streams_f32, const half* sublayer_out_f16,
    const float* prev_post_f32, const half* next_hc_norm_w,
    const int8_t* down_i8, const half* down_sc,
    const int8_t* inject_i8, const half* inject_sc,
    const half* inject_f16, float rms_eps, int32_t rows,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m,
    const GrStaticBufs& bufs, cudaStream_t cu_stream);

cudaError_t launch_norm_down_splitk_r1_int8(
    bool exact_inject_f16,
    const float* streams_f32, const half* sublayer_out_f16,
    const float* prev_post_f32, const half* next_hc_norm_w,
    const int8_t* down_i8, const half* down_sc,
    const int8_t* inject_i8, const half* inject_sc,
    const half* inject_f16, float rms_eps,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m,
    const GrStaticBufs& bufs, cudaStream_t cu_stream);

}  // namespace gr_i8_dec_internal
