#pragma once

#include "gr_mix_common.cuh"
#include "common/es_nvfp4_4over6.cuh"
#include "common/es_pdl.cuh"
#include <atomic>

namespace gr_bf_internal {

constexpr int BF_MAX_ROWS = 16;
constexpr int BF_H_DIM = 2560;
constexpr int BF_HC = 4;
constexpr int BF_LR = 320;
constexpr int BF_K_DIM = BF_HC * BF_H_DIM;        // 10240
constexpr int BF_G_PER_H = BF_H_DIM >> 7;         // 20
constexpr int BF_G_PER_HALF = BF_G_PER_H >> 1;    // 10
constexpr int BF_H_HALF = BF_H_DIM >> 1;          // 1280
constexpr int BF_H_HALF16 = BF_H_HALF >> 4;       // 80
constexpr int BF_DOWN_SPLITS = 2;
constexpr int BF_DOWN_PARTIALS_PER_ROW = BF_HC * BF_DOWN_SPLITS; // 8
constexpr int BF_NUM_GROUPS = BF_HC * BF_G_PER_H; // 80
constexpr int BF_HD16 = BF_H_DIM >> 4;            // 160
constexpr int BF_LR16 = BF_LR >> 4;               // 20
constexpr int BF_TOTAL_M = BF_LR + BF_HC;         // 324
constexpr int BF_GRID_CTAS = 240;                 // 80 Up + 160 Down (Inject piggybacked)

struct alignas(128) CntLine {
    unsigned int v;
};



__device__ __forceinline__ void bf_spin_backoff() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("nanosleep.u32 16;");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 64;");
#endif
}

__device__ __forceinline__ unsigned int bf_ld_acquire_u32(const unsigned int* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    __threadfence();
    return *reinterpret_cast<const volatile unsigned int*>(p);
#endif
}

__device__ __forceinline__ unsigned int bf_atom_add_release_gpu(unsigned int* p, unsigned int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned int old;
    asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ unsigned int bf_atom_add_acq_rel_gpu(unsigned int* p, unsigned int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned int old;
    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ void bf_st_release_gpu(unsigned int* p, unsigned int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
    __threadfence();
#endif
}

__device__ __forceinline__ void bf_cp_async_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<int4*>(smem_dst) = __ldcs(reinterpret_cast<const int4*>(gmem_src));
#endif
}

__device__ __forceinline__ void bf_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void bf_cp_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ half bf_ldg_half(const half* p) {
    return __ldg(p);
}

__device__ __forceinline__ float bf_ldcg_f32(const float* p) {
    return __ldcg(p);
}

__device__ __forceinline__ half bf_ldcg_f16(const half* p) {
    return __ldcg(p);
}

__device__ __forceinline__ int32_t bf_ldcg_i32(const int32_t* p) {
    return __ldcg(p);
}

__device__ __forceinline__ float bf_fast_sigmoid(float x) {
    return __frcp_rn(1.0f + __expf(-x));
}

__device__ __forceinline__ int bf_dp4a_i4(int4 a, int4 b, int acc = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int acc0 = __dp4a(a.x, b.x, acc);
    int acc1 = __dp4a(a.y, b.y, 0);
    acc0 = __dp4a(a.z, b.z, acc0);
    acc1 = __dp4a(a.w, b.w, acc1);
    return acc0 + acc1;
#else
    acc = __dp4a(a.x, b.x, acc);
    acc = __dp4a(a.y, b.y, acc);
    acc = __dp4a(a.z, b.z, acc);
    return __dp4a(a.w, b.w, acc);
#endif
}

__device__ __forceinline__ void bf_mma_m16n8k32_s8(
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
#elif defined(__CUDA_ARCH__)
#error "bf_mma_m16n8k32_s8 requires __CUDA_ARCH__ >= 800"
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

__device__ __forceinline__ void bf_mma_m16n8k32_u8s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#elif defined(__CUDA_ARCH__)
#error "bf_mma_m16n8k32_u8s8 requires __CUDA_ARCH__ >= 800"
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

__device__ __forceinline__ void bf_fwht128_halfwarp(float v[8], int hlane) {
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

__device__ __forceinline__ void bf_fwht64_warp(float& v0, float& v1, int lane) {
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

__device__ __forceinline__ int bf_warp_sum_i32(int v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    }
    return v;
}

__device__ __forceinline__ float bf_dot_f16x8(uint4 a, uint4 b, float acc) {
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

__device__ __forceinline__ int8_t bf_quant1_i8(float v, float inv_sc) {
    int q = __float2int_rn(v * inv_sc);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ void bf_load_apply8(
    const float* __restrict__ s_ptr,
    const half* __restrict__ sub_ptr,
    float pw,
    int d8_idx,
    bool vec4_s,
    bool vec8_sub,
    float4& sv0,
    float4& sv1)
{
    if (vec4_s && vec8_sub) {
        const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
        const uint4 sub8 = reinterpret_cast<const uint4*>(sub_ptr)[d8_idx];
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&sub8.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&sub8.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sub8.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&sub8.w));
        sv0 = s4[d8_idx << 1];
        sv1 = s4[(d8_idx << 1) + 1];
        sv0.x = fmaf(pw, f0.x, sv0.x);
        sv0.y = fmaf(pw, f0.y, sv0.y);
        sv0.z = fmaf(pw, f1.x, sv0.z);
        sv0.w = fmaf(pw, f1.y, sv0.w);
        sv1.x = fmaf(pw, f2.x, sv1.x);
        sv1.y = fmaf(pw, f2.y, sv1.y);
        sv1.z = fmaf(pw, f3.x, sv1.z);
        sv1.w = fmaf(pw, f3.y, sv1.w);
    } else {
        const int d0 = d8_idx << 3;
        sv0.x = fmaf(pw, __half2float(sub_ptr[d0 + 0]), s_ptr[d0 + 0]);
        sv0.y = fmaf(pw, __half2float(sub_ptr[d0 + 1]), s_ptr[d0 + 1]);
        sv0.z = fmaf(pw, __half2float(sub_ptr[d0 + 2]), s_ptr[d0 + 2]);
        sv0.w = fmaf(pw, __half2float(sub_ptr[d0 + 3]), s_ptr[d0 + 3]);
        sv1.x = fmaf(pw, __half2float(sub_ptr[d0 + 4]), s_ptr[d0 + 4]);
        sv1.y = fmaf(pw, __half2float(sub_ptr[d0 + 5]), s_ptr[d0 + 5]);
        sv1.z = fmaf(pw, __half2float(sub_ptr[d0 + 6]), s_ptr[d0 + 6]);
        sv1.w = fmaf(pw, __half2float(sub_ptr[d0 + 7]), s_ptr[d0 + 7]);
    }
}

__device__ __forceinline__ void bf_norm8_apply_weight(
    float4 sv0, float4 sv1,
    const half* __restrict__ nw_ptr,
    int d8_idx, bool vec8_nw, float rmr, float out[8])
{
    if (nw_ptr) {
        if (vec8_nw) {
            const uint4 nw8 = __ldg(reinterpret_cast<const uint4*>(nw_ptr) + d8_idx);
            const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&nw8.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&nw8.y));
            const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&nw8.z));
            const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&nw8.w));
            out[0] = sv0.x * rmr * (1.0f + w0.x);
            out[1] = sv0.y * rmr * (1.0f + w0.y);
            out[2] = sv0.z * rmr * (1.0f + w1.x);
            out[3] = sv0.w * rmr * (1.0f + w1.y);
            out[4] = sv1.x * rmr * (1.0f + w2.x);
            out[5] = sv1.y * rmr * (1.0f + w2.y);
            out[6] = sv1.z * rmr * (1.0f + w3.x);
            out[7] = sv1.w * rmr * (1.0f + w3.y);
        } else {
            const int d0 = d8_idx << 3;
            out[0] = sv0.x * rmr * (1.0f + __half2float(__ldg(nw_ptr + d0 + 0)));
            out[1] = sv0.y * rmr * (1.0f + __half2float(__ldg(nw_ptr + d0 + 1)));
            out[2] = sv0.z * rmr * (1.0f + __half2float(__ldg(nw_ptr + d0 + 2)));
            out[3] = sv0.w * rmr * (1.0f + __half2float(__ldg(nw_ptr + d0 + 3)));
            out[4] = sv1.x * rmr * (1.0f + __half2float(__ldg(nw_ptr + d0 + 4)));
            out[5] = sv1.y * rmr * (1.0f + __half2float(__ldg(nw_ptr + d0 + 5)));
            out[6] = sv1.z * rmr * (1.0f + __half2float(__ldg(nw_ptr + d0 + 6)));
            out[7] = sv1.w * rmr * (1.0f + __half2float(__ldg(nw_ptr + d0 + 7)));
        }
    } else {
        out[0] = sv0.x * rmr;
        out[1] = sv0.y * rmr;
        out[2] = sv0.z * rmr;
        out[3] = sv0.w * rmr;
        out[4] = sv1.x * rmr;
        out[5] = sv1.y * rmr;
        out[6] = sv1.z * rmr;
        out[7] = sv1.w * rmr;
    }
}

__device__ __forceinline__ void bf_quant128_halfwarp(
    const float v[8], bool valid_g, int hlane, int g_local,
    int4* dst_i8_u4, half* dst_sc)
{
    float amax = 0.0f;
    if (valid_g) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(v[k]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    if (!valid_g) return;

    const half sc_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(amax));
    const float sc_f = __half2float(sc_h);
    const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
    if (hlane == 0) dst_sc[g_local] = sc_h;

    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        lo |= (static_cast<uint32_t>(static_cast<uint8_t>(bf_quant1_i8(v[k], inv_sc))) << (k * 8));
        hi |= (static_cast<uint32_t>(static_cast<uint8_t>(bf_quant1_i8(v[k + 4], inv_sc))) << (k * 8));
    }
    const int64_t dst_idx = (static_cast<int64_t>(g_local) << 4) + hlane;
    reinterpret_cast<uint2*>(dst_i8_u4)[dst_idx] = make_uint2(lo, hi);
}


cudaError_t launch_bf_reg480_int8(
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const int8_t* down_i8, const half* down_sc,
    const int8_t* up_i8, const half* up_sc, const half* inject_f16,
    float rms_eps, float* post_out, float* dots_f32, half* mixed_f16,
    int32_t rows, int32_t do_post, cudaStream_t cu_stream);

cudaError_t launch_bf_int4_batch_fast(
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const uint8_t* down_i4, const half* down_sc,
    const uint8_t* up_i4, const half* up_sc, const half* inject_f16,
    float rms_eps, float* post_out, float* dots_f32, half* mixed_f16,
    int32_t rows, int32_t do_post, cudaStream_t cu_stream);

cudaError_t launch_bf_int4_pdl_phases(
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const uint8_t* down_i4, const half* down_sc,
    const uint8_t* up_i4, const half* up_sc, const half* inject_f16,
    float rms_eps, float* post_out, float* dots_f32, half* mixed_f16,
    int32_t rows, int32_t do_post, cudaStream_t cu_stream);

}  // namespace gr_bf_internal
