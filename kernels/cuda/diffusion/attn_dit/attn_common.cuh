// Shared inline PTX/SMEM helpers for FA3 (BF16/FP8) and SageAttention2 kernels.
// Supports BM=128, BN=64, 8 consumer warps + 1 producer warp (288 threads/CTA),
// 3-stage cp.async ring buffer, warp-shuffle FWHT, and 8x8 register V transpose.
#pragma once

#include "diffusion_common.cuh"
#include "common/es_nvfp4_4over6.cuh"
#include "es_kernels/types.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define ES_ARCH_HAS_FP8_MMA 1
#else
#define ES_ARCH_HAS_FP8_MMA 0
#endif

namespace es_attn {

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kFp8Max = 448.0f;
constexpr float kFp8InvMax = 1.0f / 448.0f;
constexpr float kLog2Fp8Max = 8.807354922057604f;  // log2(448.0f)
constexpr float kFp8MinAmax = 448.0f * FLT_MIN;
constexpr float kI8Max = 127.0f;
constexpr float kI8MinAmax = 127.0f * FLT_MIN;

// Tile geometry: BM=128, BN=64 (8 consumer warps x 16 rows + 1 producer warp).
constexpr int kBlockM = 128;
constexpr int kBlockN = 64;
constexpr int kConsWarps = 8;
constexpr int kConsThr = kConsWarps * 32;  // 256
constexpr int kProdWarp = kConsWarps;      // 8
constexpr int kTotalThr = kConsThr + 32;   // 288
constexpr int kRingStages = 3;

__device__ __forceinline__ float attn_csub(float raw, float m) {
    // Propagate non-finite values instead of silently suppressing them to 0.
    return (!isfinite(raw) || !isfinite(m)) ? __int_as_float(0x7FC00000) : (raw - m);
}
__device__ __forceinline__ float attn_fin(float x) {
    return x;
}
__device__ __forceinline__ void attn_i8_scale(float amax, float& sc, float& inv) {
    if (isfinite(amax) && amax >= kI8MinAmax) {
        const float iv = kI8Max / amax;
        if (isfinite(iv)) {
            sc = es_internal::es_fdiv127_rn_normal(amax);
            inv = iv;
            return;
        }
    }
    sc = 0.0f; inv = 0.0f;
}
__device__ __forceinline__ void attn_fp8_scale(float amax, float& sc, float& inv) {
    if (isfinite(amax) && amax >= kFp8MinAmax) {
        const float iv = kFp8Max / amax;
        if (isfinite(iv)) {
            sc = es_internal::es_fdiv448_rn_normal(amax);
            inv = iv;
            return;
        }
    }
    sc = 0.0f; inv = 0.0f;
}
__device__ __forceinline__ int attn_k_lim(int qi, int q_off, int kv_len, int is_causal) {
    if (!is_causal) return kv_len;
    const int lim = q_off + qi + 1;
    return (lim < 0) ? 0 : ((lim > kv_len) ? kv_len : lim);
}
__device__ __forceinline__ int attn_block_k_lim(int q0, int q_len, int q_off, int kv_len, int is_causal) {
    if (!is_causal) return kv_len;
    const int ql = ((q0 + kBlockM - 1) < q_len) ? (q0 + kBlockM - 1) : (q_len - 1);
    return attn_k_lim(ql, q_off, kv_len, 1);
}
__device__ __forceinline__ float attn_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float attn_qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}
__device__ __forceinline__ float attn_qsum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}
__device__ __forceinline__ uint32_t attn_pack_bf162(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t attn_ld_bf162(const __nv_bfloat16* p) {
    const uint16_t* u = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(u[0]) | (static_cast<uint32_t>(u[1]) << 16);
}
__device__ __forceinline__ uint32_t attn_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void attn_bar(int id, int cnt) {
    switch (id) {
        case 1:
            asm volatile("bar.sync 1, %0;\n" :: "r"(cnt) : "memory");
            break;
        case 2:
            asm volatile("bar.sync 2, %0;\n" :: "r"(cnt) : "memory");
            break;
        case 3:
            asm volatile("bar.sync 3, %0;\n" :: "r"(cnt) : "memory");
            break;
        case 4:
            asm volatile("bar.sync 4, %0;\n" :: "r"(cnt) : "memory");
            break;
        case 5:
            asm volatile("bar.sync 5, %0;\n" :: "r"(cnt) : "memory");
            break;
        case 6:
            asm volatile("bar.sync 6, %0;\n" :: "r"(cnt) : "memory");
            break;
        case 7:
            asm volatile("bar.sync 7, %0;\n" :: "r"(cnt) : "memory");
            break;
        case 8:
            asm volatile("bar.sync 8, %0;\n" :: "r"(cnt) : "memory");
            break;
        default:
            // Fail closed on unknown barrier id instead of silent block-wide sync.
            __trap();
            break;
    }
}
__device__ __forceinline__ void attn_cp_async16(void* sm, const void* gm, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;\n" :: "r"(attn_smem(sm)), "l"(gm), "r"(n));
#else
    *reinterpret_cast<uint4*>(sm) = (n == 16) ? *reinterpret_cast<const uint4*>(gm) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
__device__ __forceinline__ void attn_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void attn_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void attn_wait_rem(int rem) {
    if (rem >= 2) attn_cp_wait<2>();
    else if (rem == 1) attn_cp_wait<1>();
    else attn_cp_wait<0>();
}
__device__ __forceinline__ void attn_ldm_x4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(attn_smem(p)));
}
__device__ __forceinline__ void attn_ldm_x4_t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(attn_smem(p)));
}
__device__ __forceinline__ void attn_mma_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void attn_mma_s8(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void attn_mma_fp8(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint16_t attn_f2_e4m3(float a, float b) {
    return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t attn_f4_e4m3(float a, float b, float c, float d) {
    return static_cast<uint32_t>(attn_f2_e4m3(a, b)) | (static_cast<uint32_t>(attn_f2_e4m3(c, d)) << 16);
}
__device__ __forceinline__ void attn_pack_p_fp8(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const uint16_t* plo, const uint16_t* phi, int k0, int gid, int tlg)
{
    const int s0 = (gid << 2) | ((tlg & 1) << 1), s1 = s0 | 1;
    uint32_t l = __shfl_sync(0xFFFFFFFFu, uint32_t(plo[k0 + 0]), s0);
    uint32_t h = __shfl_sync(0xFFFFFFFFu, uint32_t(plo[k0 + 0]), s1);
    uint32_t l1 = __shfl_sync(0xFFFFFFFFu, uint32_t(plo[k0 + 1]), s0);
    uint32_t h1 = __shfl_sync(0xFFFFFFFFu, uint32_t(plo[k0 + 1]), s1);
    a0 = (tlg < 2) ? (l | (h << 16)) : (l1 | (h1 << 16));
    l = __shfl_sync(0xFFFFFFFFu, uint32_t(plo[k0 + 2]), s0);
    h = __shfl_sync(0xFFFFFFFFu, uint32_t(plo[k0 + 2]), s1);
    l1 = __shfl_sync(0xFFFFFFFFu, uint32_t(plo[k0 + 3]), s0);
    h1 = __shfl_sync(0xFFFFFFFFu, uint32_t(plo[k0 + 3]), s1);
    a2 = (tlg < 2) ? (l | (h << 16)) : (l1 | (h1 << 16));
    l = __shfl_sync(0xFFFFFFFFu, uint32_t(phi[k0 + 0]), s0);
    h = __shfl_sync(0xFFFFFFFFu, uint32_t(phi[k0 + 0]), s1);
    l1 = __shfl_sync(0xFFFFFFFFu, uint32_t(phi[k0 + 1]), s0);
    h1 = __shfl_sync(0xFFFFFFFFu, uint32_t(phi[k0 + 1]), s1);
    a1 = (tlg < 2) ? (l | (h << 16)) : (l1 | (h1 << 16));
    l = __shfl_sync(0xFFFFFFFFu, uint32_t(phi[k0 + 2]), s0);
    h = __shfl_sync(0xFFFFFFFFu, uint32_t(phi[k0 + 2]), s1);
    l1 = __shfl_sync(0xFFFFFFFFu, uint32_t(phi[k0 + 3]), s0);
    h1 = __shfl_sync(0xFFFFFFFFu, uint32_t(phi[k0 + 3]), s1);
    a3 = (tlg < 2) ? (l | (h << 16)) : (l1 | (h1 << 16));
}
#endif

__device__ __forceinline__ uint32_t attn_q_s8_1(float x) {
    if (!isfinite(x)) return 0u;
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
        __float2int_rn(fmaxf(-127.0f, fminf(127.0f, x))))));
}
__device__ __forceinline__ uint32_t attn_f4_s8(float a, float b, float c, float d) {
    return attn_q_s8_1(a) | (attn_q_s8_1(b) << 8) | (attn_q_s8_1(c) << 16) | (attn_q_s8_1(d) << 24);
}
__device__ __forceinline__ int attn_swz(int row, int c) {
    return c ^ (row & 7);
}

// Warp-shuffle Sylvester FWHT (zero SMEM traffic, zero integer division, zero __syncwarp).
__device__ __forceinline__ void attn_fwht_64_shfl(float& x0, float& x1, int lane) {
    const float a0 = x0 + x1;
    const float a1 = x0 - x1;
    x0 = a0; x1 = a1;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, x0, off);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, x1, off);
        const bool hi = (lane & off) != 0;
        x0 = hi ? (o0 - x0) : (x0 + o0);
        x1 = hi ? (o1 - x1) : (x1 + o1);
    }
    x0 *= 0.125f;
    x1 *= 0.125f;
}

__device__ __forceinline__ void attn_fwht_128_shfl(float& x0, float& x1, float& x2, float& x3, int lane) {
    float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x2 = a0 - a2;
    x1 = a1 + a3; x3 = a1 - a3;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, x0, off);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, x1, off);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, x2, off);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, x3, off);
        const bool hi = (lane & off) != 0;
        x0 = hi ? (o0 - x0) : (x0 + o0);
        x1 = hi ? (o1 - x1) : (x1 + o1);
        x2 = hi ? (o2 - x2) : (x2 + o2);
        x3 = hi ? (o3 - x3) : (x3 + o3);
    }
    constexpr float kNorm = 0.08838834764831845f;
    x0 *= kNorm;
    x1 *= kNorm;
    x2 *= kNorm;
    x3 *= kNorm;
}

__device__ __forceinline__ float attn_cons_max(float v, float* sh, int ctid) {
    const int lane = ctid & 31, warp = ctid >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    if (lane == 0) sh[warp] = v;
    attn_bar(7, kConsThr);
    float m = sh[0];
    #pragma unroll
    for (int w = 1; w < kConsWarps; ++w) m = fmaxf(m, sh[w]);
    return isfinite(m) ? m : 0.0f;
}

template <int HD>
__device__ __forceinline__ void attn_prod_tile(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    int step, int blk_lim, int64_t kv_rs, int32_t kv_ho, int lane, int vec8)
{
    constexpr int D8 = HD / 8, D8S = (HD == 128) ? 4 : 3;
    const int r0 = (step >> 1) * kBlockN;
    const __nv_bfloat16* src = (step & 1) ? v : k;
    if (vec8) {
        #pragma unroll
        for (int i = lane; i < kBlockN * D8; i += 32) {
            const int r = i >> D8S, c8 = i & (D8 - 1), gr = r0 + r, ok = (gr < blk_lim) ? 16 : 0;
            attn_cp_async16(dst + r * HD + (attn_swz(r, c8) << 3),
                src + static_cast<int64_t>(ok ? gr : 0) * kv_rs + kv_ho + (c8 << 3), ok);
        }
        attn_cp_commit();
    } else {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int i = lane; i < kBlockN * HD; i += 32) {
            const int r = i / HD, c = i - r * HD, gr = r0 + r;
            dst[r * HD + (attn_swz(r, c >> 3) << 3) + (c & 7)] = (gr < blk_lim)
                ? src[static_cast<int64_t>(gr) * kv_rs + kv_ho + c] : z;
        }
    }
}

template <int HD>
__device__ __forceinline__ void attn_producer_3stage(
    __nv_bfloat16* __restrict__ sh_kv, const __nv_bfloat16* __restrict__ kb, const __nv_bfloat16* __restrict__ vb,
    int total_steps, int blk_lim, int64_t kv_rs, int32_t kv_ho, int lane, int vec8, int out_al16, int num_tiles)
{
    constexpr int SE = kBlockN * HD;
    if (vec8) {
        const int pre = (total_steps < kRingStages) ? total_steps : kRingStages;
        for (int p = 0; p < pre; ++p)
            attn_prod_tile<HD>(sh_kv + p * SE, kb, vb, p, blk_lim, kv_rs, kv_ho, lane, 1);
    }
    for (int s = 0; s < total_steps; ++s) {
        const int slot = s % kRingStages;
        if (vec8) {
            const int last = ((total_steps - 1) < (s + kRingStages - 1)) ? (total_steps - 1) : (s + kRingStages - 1);
            attn_wait_rem(last - s);
        } else {
            attn_prod_tile<HD>(sh_kv + slot * SE, kb, vb, s, blk_lim, kv_rs, kv_ho, lane, 0);
        }
        attn_bar(1 + slot, kTotalThr);
        if (s + kRingStages < total_steps) {
            attn_bar(4 + slot, kTotalThr);
            if (vec8) attn_prod_tile<HD>(sh_kv + slot * SE, kb, vb, s + kRingStages, blk_lim, kv_rs, kv_ho, lane, 1);
        }
    }
    if (out_al16 && num_tiles > 0) attn_bar(8, kTotalThr);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Parallel V transpose & FP8 E4M3 quant across consumer threads (all warps active,
// uint4 BF16 loads, 8x8 warp-shuffle transpose -> uint32_t SMEM writes, zero LDS.U16).
template <int HD, bool HAS_MEAN>
__device__ __forceinline__ void attn_quant_transpose_v_fp8(
    const __nv_bfloat16* __restrict__ sv,
    const float* __restrict__ vm,
    uint8_t* __restrict__ sh_vft,
    float* __restrict__ sh_vs,
    int vrows,
    int ctid)
{
    constexpr int D8 = HD / 8;
    const int lane = ctid & 31;
    const int warp = ctid >> 5;
    const int sub_r = lane & 7;      // 0..7 row within 8x8 tile
    const int sub_c = lane >> 3;     // 0..3 col-group within warp

    // Each warp handles col-groups: warp*4 + sub_c for HD=128 (32 threads x 8 warps = 32 col-groups -> 2x over HD=128)
    // Simpler & exact: group_id = ctid >> 3 in [0..32). First D8 groups active (16 for HD=128, 8 for HD=64).
    const int c8 = ctid >> 3;
    if (c8 < D8) {
        const int d0 = c8 << 3;
        float am[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int rt = 0; rt < kBlockN; rt += 8) {
            const int r = rt + sub_r;
            if (r < vrows) {
                const uint4 u = *reinterpret_cast<const uint4*>(sv + r * HD + (attn_swz(r, c8) << 3));
                const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
                const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
                const float2 f2 = es_diff_internal::bf162_to_f2(u.z);
                const float2 f3 = es_diff_internal::bf162_to_f2(u.w);
                const float v0 = attn_fin(f0.x - (HAS_MEAN ? vm[d0 + 0] : 0.0f));
                const float v1 = attn_fin(f0.y - (HAS_MEAN ? vm[d0 + 1] : 0.0f));
                const float v2 = attn_fin(f1.x - (HAS_MEAN ? vm[d0 + 2] : 0.0f));
                const float v3 = attn_fin(f1.y - (HAS_MEAN ? vm[d0 + 3] : 0.0f));
                const float v4 = attn_fin(f2.x - (HAS_MEAN ? vm[d0 + 4] : 0.0f));
                const float v5 = attn_fin(f2.y - (HAS_MEAN ? vm[d0 + 5] : 0.0f));
                const float v6 = attn_fin(f3.x - (HAS_MEAN ? vm[d0 + 6] : 0.0f));
                const float v7 = attn_fin(f3.y - (HAS_MEAN ? vm[d0 + 7] : 0.0f));
                am[0] = fmaxf(am[0], fabsf(v0)); am[1] = fmaxf(am[1], fabsf(v1));
                am[2] = fmaxf(am[2], fabsf(v2)); am[3] = fmaxf(am[3], fabsf(v3));
                am[4] = fmaxf(am[4], fabsf(v4)); am[5] = fmaxf(am[5], fabsf(v5));
                am[6] = fmaxf(am[6], fabsf(v6)); am[7] = fmaxf(am[7], fabsf(v7));
            }
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                am[j] = fmaxf(am[j], __shfl_xor_sync(0xFFFFFFFFu, am[j], off));
            }
        }
        // Compute scales into sh_vs; reuse am[] to hold inverse scales (saves 8 regs).
        float my_vsc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float vsc = 0.0f, vin = 0.0f;
            attn_fp8_scale(am[j], vsc, vin);
            am[j] = vin;
            if (sub_r == j) {
                my_vsc = vsc;
            }
        }
        // Apply exact /448 once outside the unrolled loop to avoid redundant SMEM traffic and I-cache bloat.
        sh_vs[d0 + sub_r] = es_internal::es_fdiv448_rn_fast(my_vsc);
        // Pass 2: 8x8 register transpose using packed qlo/qhi -> uint32_t FP8 stores (4 rows per word).
        const int base_lane = sub_c << 3;
        const int shift_b = (sub_r & 3) << 3;
        const bool hi_col = (sub_r >= 4);
        for (int rt = 0; rt < kBlockN; rt += 8) {
            const int r = rt + sub_r;
            uint32_t qlo = 0u, qhi = 0u;
            if (r < vrows) {
                const uint4 u = *reinterpret_cast<const uint4*>(sv + r * HD + (attn_swz(r, c8) << 3));
                const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
                const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
                const float2 f2 = es_diff_internal::bf162_to_f2(u.z);
                const float2 f3 = es_diff_internal::bf162_to_f2(u.w);
                const uint16_t p0 = attn_f2_e4m3(
                    attn_fin(f0.x - (HAS_MEAN ? vm[d0 + 0] : 0.0f)) * am[0],
                    attn_fin(f0.y - (HAS_MEAN ? vm[d0 + 1] : 0.0f)) * am[1]);
                const uint16_t p1 = attn_f2_e4m3(
                    attn_fin(f1.x - (HAS_MEAN ? vm[d0 + 2] : 0.0f)) * am[2],
                    attn_fin(f1.y - (HAS_MEAN ? vm[d0 + 3] : 0.0f)) * am[3]);
                const uint16_t p2 = attn_f2_e4m3(
                    attn_fin(f2.x - (HAS_MEAN ? vm[d0 + 4] : 0.0f)) * am[4],
                    attn_fin(f2.y - (HAS_MEAN ? vm[d0 + 5] : 0.0f)) * am[5]);
                const uint16_t p3 = attn_f2_e4m3(
                    attn_fin(f3.x - (HAS_MEAN ? vm[d0 + 6] : 0.0f)) * am[6],
                    attn_fin(f3.y - (HAS_MEAN ? vm[d0 + 7] : 0.0f)) * am[7]);
                qlo = uint32_t(p0) | (uint32_t(p1) << 16);
                qhi = uint32_t(p2) | (uint32_t(p3) << 16);
            }
            const int d = d0 + sub_r;
            uint32_t pk_lo = 0u, pk_hi = 0u;
            #pragma unroll
            for (int row_i = 0; row_i < 4; ++row_i) {
                const uint32_t ql = __shfl_sync(0xFFFFFFFFu, qlo, base_lane + row_i);
                const uint32_t qh = __shfl_sync(0xFFFFFFFFu, qhi, base_lane + row_i);
                pk_lo |= ((((hi_col ? qh : ql) >> shift_b) & 0xFFu) << (row_i * 8));
                const uint32_t qlh = __shfl_sync(0xFFFFFFFFu, qlo, base_lane + 4 + row_i);
                const uint32_t qhh = __shfl_sync(0xFFFFFFFFu, qhi, base_lane + 4 + row_i);
                pk_hi |= ((((hi_col ? qhh : qlh) >> shift_b) & 0xFFu) << (row_i * 8));
            }
            const int k4 = rt >> 2;
            *reinterpret_cast<uint32_t*>(sh_vft + d * kBlockN + (attn_swz(d, k4) << 2)) = pk_lo;
            *reinterpret_cast<uint32_t*>(sh_vft + d * kBlockN + (attn_swz(d, k4 + 1) << 2)) = pk_hi;
        }
    }
    (void)warp;
}
#endif

template <int HD>
__device__ __forceinline__ void attn_store_out(
    __nv_bfloat16* __restrict__ out_b, __nv_bfloat16* __restrict__ sh_kv,
    const float (&o)[HD / 8][4], const float* vm,
    float inv_lo, float inv_hi, float am_lo, float am_hi,
    int num_tiles, int out_al16, int q0, int q_len, int wqr,
    int qi_lo, int qi_hi, bool act_lo, bool act_hi, int gid, int tlg, int lane,
    int64_t q_rs, int32_t q_ho)
{
    constexpr int DT8 = HD / 8, D8S = (HD == 128) ? 4 : 3;
    if (out_al16) {
        if (num_tiles > 0) attn_bar(8, kTotalThr);
        __nv_bfloat16* so = sh_kv + wqr * HD;
        #pragma unroll
        for (int d = 0; d < DT8; ++d) {
            const int c = d * 8 + tlg * 2;
            const float v0 = vm ? vm[c] : 0.0f, v1 = vm ? vm[c + 1] : 0.0f;
            *reinterpret_cast<uint32_t*>(so + gid * HD + c) =
                attn_pack_bf162(fmaf(o[d][0], inv_lo, v0 * am_lo), fmaf(o[d][1], inv_lo, v1 * am_lo));
            *reinterpret_cast<uint32_t*>(so + (gid + 8) * HD + c) =
                attn_pack_bf162(fmaf(o[d][2], inv_hi, v0 * am_hi), fmaf(o[d][3], inv_hi, v1 * am_hi));
        }
        __syncwarp();
        #pragma unroll
        for (int i = lane; i < 16 * DT8; i += 32) {
            const int rr = i >> D8S, c8 = i & (DT8 - 1), qi = q0 + wqr + rr;
            if (qi < q_len)
                *reinterpret_cast<uint4*>(out_b + int64_t(qi) * q_rs + q_ho + (c8 << 3)) =
                    *reinterpret_cast<const uint4*>(so + rr * HD + (c8 << 3));
        }
    } else {
        #pragma unroll
        for (int d = 0; d < DT8; ++d) {
            const int c = d * 8 + tlg * 2;
            const float v0 = vm ? vm[c] : 0.0f, v1 = vm ? vm[c + 1] : 0.0f;
            if (act_lo) {
                const int64_t off = int64_t(qi_lo) * q_rs + q_ho + c;
                out_b[off] = __float2bfloat16_rn(fmaf(o[d][0], inv_lo, v0 * am_lo));
                out_b[off + 1] = __float2bfloat16_rn(fmaf(o[d][1], inv_lo, v1 * am_lo));
            }
            if (act_hi) {
                const int64_t off = int64_t(qi_hi) * q_rs + q_ho + c;
                out_b[off] = __float2bfloat16_rn(fmaf(o[d][2], inv_hi, v0 * am_hi));
                out_b[off + 1] = __float2bfloat16_rn(fmaf(o[d][3], inv_hi, v1 * am_hi));
            }
        }
    }
}

inline es_status_t validate_attn(
    void* out, const void* q, const void* k, const void* v,
    int32_t batch, int32_t q_len, int32_t kv_len,
    int32_t n_qh, int32_t n_kvh, int32_t head_dim, float scale, int32_t is_causal)
{
    if (!out || !q || !k || !v) return ES_ERR_INVALID_ARG;
    if (batch <= 0 || q_len <= 0 || kv_len <= 0 || batch > 65535) return ES_ERR_INVALID_ARG;
    if (n_qh <= 0 || n_kvh <= 0 || n_qh > 65535 || (n_qh % n_kvh) != 0) return ES_ERR_INVALID_ARG;
    if (head_dim != 64 && head_dim != 128) return ES_ERR_INVALID_ARG;
    if (is_causal != 0 && kv_len < q_len) return ES_ERR_INVALID_ARG;
    if (!isfinite(scale) || scale <= 0.0f) return ES_ERR_INVALID_ARG;
    return ES_OK;
}

template <typename KernelFn>
inline bool ensure_dyn_smem_attr(KernelFn fn, size_t need_bytes, int32_t dev, std::atomic<uint8_t>* flag_arr, cudaStream_t s) {
    if (need_bytes <= 48ULL * 1024ULL) return true;
    if (dev < 0 || dev >= 16) return false;
    if (flag_arr[dev].load(std::memory_order_acquire) != 0u) return true;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(need_bytes)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    flag_arr[dev].store(1u, std::memory_order_release);
    return true;
}

}  // namespace es_attn
