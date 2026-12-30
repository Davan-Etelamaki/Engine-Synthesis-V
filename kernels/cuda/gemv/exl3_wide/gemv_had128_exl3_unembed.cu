#include "es_kernels/gemv.h"
#include "common/es_pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <math.h>
#include <mutex>
#include <stdint.h>

namespace {

// ============================================================================
// Zero-Shuffle, Zero-SMEM Tensor Core 128-point Sylvester Hadamard (H_128)
// ============================================================================

__device__ __forceinline__ uint32_t pack_h2_rn(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ float4 mma_m16n8k16_zero_f16(uint2 a_ps, uint32_t b0, uint32_t b1) {
    float4 d;
    mma_m16n8k16_f32_f16(d.x, d.y, d.z, d.w, a_ps.x, a_ps.x, a_ps.x, a_ps.y, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
    return d;
}

template <bool First>
__device__ __forceinline__ uint2 sylvester_mma_ps_128(int lane, float in_scale = 1.0f) {
    const float mag = First ? (0.25f * in_scale) : 1.0f;
    constexpr unsigned keep = First ? 0u : 4u;
    const unsigned m = unsigned(lane) >> 2;
    const unsigned k = (unsigned(lane) & 3u) << 1;
    const unsigned neg = (__popc(m & k & ~keep) & 1u) * 0x80008000u;
    unsigned p = pack_h2_rn(mag, mag) ^ neg ^ ((m & 1u) << 31);
    unsigned s = p ^ 0x80008000u;
    if constexpr (keep != 0u) {
        if ((m ^ k) & keep) p = s = 0u;
    }
    return make_uint2(p, s);
}

__device__ __forceinline__ void mma_h128_from_raw(
    uint4 raw, uint2 h0_ps, uint2 h1_ps, float4& a, float4& b)
{
    const float4 u = mma_m16n8k16_zero_f16(h0_ps, raw.x, raw.y);
    const float4 w = mma_m16n8k16_zero_f16(h0_ps, raw.z, raw.w);
    a = mma_m16n8k16_zero_f16(h1_ps, pack_h2_rn(u.x, u.y), pack_h2_rn(w.x, w.y));
    b = mma_m16n8k16_zero_f16(h1_ps, pack_h2_rn(u.z, u.w), pack_h2_rn(w.z, w.w));
}

__device__ __forceinline__ uint4 pack_ab_scaled_f16(float4 a, float4 b, float s) {
    return make_uint4(
        pack_h2_rn(a.x * s, a.y * s),
        pack_h2_rn(b.x * s, b.y * s),
        pack_h2_rn(a.z * s, a.w * s),
        pack_h2_rn(b.z * s, b.w * s)
    );
}

template <bool X_IS_BF16 = false>
__device__ __forceinline__ uint4 had128_load_u4_scaled(
    const half* __restrict__ x_blk,
    const half* __restrict__ pre_blk,
    int sub_lane)
{
    uint4 q = reinterpret_cast<const uint4*>(x_blk)[sub_lane];
    if constexpr (X_IS_BF16) {
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&q);
        half2* hp = reinterpret_cast<half2*>(&q);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 sf = __bfloat1622float2(bp[j]);
            const float c0 = isfinite(sf.x) ? fminf(fmaxf(sf.x, -65504.0f), 65504.0f) : 0.0f;
            const float c1 = isfinite(sf.y) ? fminf(fmaxf(sf.y, -65504.0f), 65504.0f) : 0.0f;
            hp[j] = __floats2half2_rn(c0, c1);
        }
    }
    if (pre_blk != nullptr) {
        const uint4 p = reinterpret_cast<const uint4*>(pre_blk)[sub_lane];
        half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&q.x), *reinterpret_cast<const half2*>(&p.x));
        half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&q.y), *reinterpret_cast<const half2*>(&p.y));
        half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&q.z), *reinterpret_cast<const half2*>(&p.z));
        half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&q.w), *reinterpret_cast<const half2*>(&p.w));
        q.x = *reinterpret_cast<const uint32_t*>(&h0);
        q.y = *reinterpret_cast<const uint32_t*>(&h1);
        q.z = *reinterpret_cast<const uint32_t*>(&h2);
        q.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    return q;
}

__device__ __forceinline__ uint4 had128_mul_u4_post(
    uint4 oq,
    const half* __restrict__ post_blk,
    int sub_lane)
{
    const uint4 ps = reinterpret_cast<const uint4*>(post_blk)[sub_lane];
    half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&oq.x), *reinterpret_cast<const half2*>(&ps.x));
    half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&oq.y), *reinterpret_cast<const half2*>(&ps.y));
    half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&oq.z), *reinterpret_cast<const half2*>(&ps.z));
    half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&oq.w), *reinterpret_cast<const half2*>(&ps.w));
    oq.x = *reinterpret_cast<const uint32_t*>(&h0);
    oq.y = *reinterpret_cast<const uint32_t*>(&h1);
    oq.z = *reinterpret_cast<const uint32_t*>(&h2);
    oq.w = *reinterpret_cast<const uint32_t*>(&h3);
    return oq;
}
#endif

template <bool HAS_PRE, bool HAS_POST, bool USE_PDL, bool X_IS_BF16 = false>
__global__ __launch_bounds__(128)
void had128_tc_mma_f16_kernel(
    const half* __restrict__ x,
    half* __restrict__ y,
    const half* __restrict__ pre_scale,
    const half* __restrict__ post_scale,
    int32_t rows,
    int32_t cols,
    float scale)
{
    const int32_t blocks_per_row = cols >> 7;
    const int32_t total_blocks = rows * blocks_per_row;
    const int32_t warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t blk0 = warp_global << 1;
    const bool active = (blk0 < total_blocks);
    const int32_t blk1 = blk0 + 1;
    const bool has_blk1 = (blk1 < total_blocks);

    const int lane = threadIdx.x & 31;

    if constexpr (USE_PDL) {
        es_internal::es_pdl_wait();
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (active) {
        const int32_t row0 = blk0 / blocks_per_row;
        const int32_t cbase0 = (blk0 - row0 * blocks_per_row) << 7;
        const int64_t off0 = (int64_t)row0 * cols + cbase0;

        int32_t row1 = row0;
        int32_t cbase1 = cbase0 + 128;
        if (cbase1 == cols) {
            cbase1 = 0;
            ++row1;
        }
        const int64_t off1 = (int64_t)row1 * cols + cbase1;

        const bool aligned16 =
            (((uintptr_t)x & 15u) == 0u) && (((uintptr_t)y & 15u) == 0u) &&
            (!HAS_PRE || (((uintptr_t)pre_scale & 15u) == 0u)) &&
            (!HAS_POST || (((uintptr_t)post_scale & 15u) == 0u));

        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (aligned16) {
            if (lane < 16) {
                raw = had128_load_u4_scaled<X_IS_BF16>(x + off0, HAS_PRE ? (pre_scale + cbase0) : nullptr, lane);
            } else if (has_blk1) {
                raw = had128_load_u4_scaled<X_IS_BF16>(x + off1, HAS_PRE ? (pre_scale + cbase1) : nullptr, lane - 16);
            }
        } else if (lane < 16 || has_blk1) {
            const int64_t x_off = (lane < 16) ? (off0 + (lane << 3)) : (off1 + ((lane - 16) << 3));
            const int32_t c_off = (lane < 16) ? (cbase0 + (lane << 3)) : (cbase1 + ((lane - 16) << 3));
            float v[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (X_IS_BF16) {
                    const float bf = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x)[x_off + i]);
                    const float cl = isfinite(bf) ? fminf(fmaxf(bf, -65504.0f), 65504.0f) : 0.0f;
                    v[i] = __half2float(__float2half_rn(cl));
                } else {
                    v[i] = __half2float(x[x_off + i]);
                }
                if constexpr (HAS_PRE) {
                    v[i] *= __half2float(pre_scale[c_off + i]);
                }
            }
            raw = make_uint4(
                pack_h2_rn(v[0], v[1]),
                pack_h2_rn(v[2], v[3]),
                pack_h2_rn(v[4], v[5]),
                pack_h2_rn(v[6], v[7])
            );
        }

        // Two-stage 0-shuffle, 0-SMEM Sylvester MMA: stage 1 (mag=0.25f*in_scale) + stage 2 (mag=1.0f).
        // Folding exact power-of-2 prescale (0.125f) into stage 1 prevents FP16 saturation on wide activations.
        const float in_scale = (scale == 0.125f) ? 0.125f : 1.0f;
        const float out_scale = ((scale == 0.125f) ? 1.0f : scale) * 0.3535533905932737622f;
        const uint2 h0_ps = sylvester_mma_ps_128<true>(lane, in_scale);
        const uint2 h1_ps = sylvester_mma_ps_128<false>(lane);
        float4 a, b;
        mma_h128_from_raw(raw, h0_ps, h1_ps, a, b);

        uint4 oq = pack_ab_scaled_f16(a, b, out_scale);

        if (aligned16) {
            if (lane < 16) {
                if constexpr (HAS_POST) {
                    oq = had128_mul_u4_post(oq, post_scale + cbase0, lane);
                }
                reinterpret_cast<uint4*>(y + off0)[lane] = oq;
            } else if (has_blk1) {
                if constexpr (HAS_POST) {
                    oq = had128_mul_u4_post(oq, post_scale + cbase1, lane - 16);
                }
                reinterpret_cast<uint4*>(y + off1)[lane - 16] = oq;
            }
        } else if (lane < 16 || has_blk1) {
            const int64_t y_off = (lane < 16) ? (off0 + (lane << 3)) : (off1 + ((lane - 16) << 3));
            const int32_t c_off = (lane < 16) ? (cbase0 + (lane << 3)) : (cbase1 + ((lane - 16) << 3));
            const half2* h2 = reinterpret_cast<const half2*>(&oq);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                half lo = __low2half(h2[i]);
                half hi = __high2half(h2[i]);
                if constexpr (HAS_POST) {
                    lo = __hmul(lo, post_scale[c_off + (i << 1)]);
                    hi = __hmul(hi, post_scale[c_off + (i << 1) + 1]);
                }
                y[y_off + (i << 1)] = lo;
                y[y_off + (i << 1) + 1] = hi;
            }
        }
    }
#else
    if (active) {
        for (int b = 0; b < 2; ++b) {
            const int32_t bi = blk0 + b;
            if (bi >= total_blocks) break;
            const int32_t row = bi / blocks_per_row;
            const int32_t col_base = (bi - row * blocks_per_row) << 7;
            const int64_t row_off = (int64_t)row * cols + col_base;
            float h0 = __half2float(x[row_off + lane * 4 + 0]);
            float h1 = __half2float(x[row_off + lane * 4 + 1]);
            float h2 = __half2float(x[row_off + lane * 4 + 2]);
            float h3 = __half2float(x[row_off + lane * 4 + 3]);
            if constexpr (HAS_PRE) {
                h0 *= __half2float(pre_scale[col_base + lane * 4 + 0]);
                h1 *= __half2float(pre_scale[col_base + lane * 4 + 1]);
                h2 *= __half2float(pre_scale[col_base + lane * 4 + 2]);
                h3 *= __half2float(pre_scale[col_base + lane * 4 + 3]);
            }
            float a0 = h0 + h1, a1 = h0 - h1, a2 = h2 + h3, a3 = h2 - h3;
            h0 = a0 + a2;
            h1 = a1 + a3;
            h2 = a0 - a2;
            h3 = a1 - a3;
            #pragma unroll
            for (int stride = 1; stride < 32; stride <<= 1) {
                float p0 = __shfl_xor_sync(0xffffffffu, h0, stride);
                float p1 = __shfl_xor_sync(0xffffffffu, h1, stride);
                float p2 = __shfl_xor_sync(0xffffffffu, h2, stride);
                float p3 = __shfl_xor_sync(0xffffffffu, h3, stride);
                float sgn = (lane & stride) ? -1.0f : 1.0f;
                h0 = sgn * h0 + p0;
                h1 = sgn * h1 + p1;
                h2 = sgn * h2 + p2;
                h3 = sgn * h3 + p3;
            }
            const float out_scale = scale * 0.08838834764831844055f;
            h0 *= out_scale;
            h1 *= out_scale;
            h2 *= out_scale;
            h3 *= out_scale;
            if constexpr (HAS_POST) {
                h0 *= __half2float(post_scale[col_base + lane * 4 + 0]);
                h1 *= __half2float(post_scale[col_base + lane * 4 + 1]);
                h2 *= __half2float(post_scale[col_base + lane * 4 + 2]);
                h3 *= __half2float(post_scale[col_base + lane * 4 + 3]);
            }
            y[row_off + lane * 4 + 0] = __float2half_rn(h0);
            y[row_off + lane * 4 + 1] = __float2half_rn(h1);
            y[row_off + lane * 4 + 2] = __float2half_rn(h2);
            y[row_off + lane * 4 + 3] = __float2half_rn(h3);
        }
    }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (USE_PDL) {
        __syncthreads();
        if (threadIdx.x == 0) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
    }
#endif
}

// ============================================================================
// EXL3 20-Bit Pair Codebooks (pmcgx, pmul1x) for K = 0.5 .. 6.0 bpw
// ============================================================================

__device__ __forceinline__ uint32_t dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return c +
        (a & 0xFFu) * (b & 0xFFu) +
        ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu) +
        ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu) +
        ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
#endif
}

__device__ __forceinline__ half2 round_pair_e4m3(half2 v) {
    __nv_fp8x2_e4m3 q(v);
    return static_cast<half2>(q);
}

__device__ __forceinline__ half2 decode_pair_pmcgx(uint32_t w20, bool apply_e4m3 = true) {
    uint32_t x0 = w20 * 0xCBAC1FEDu;
    uint32_t x1 = w20 * 0xBCA14C51u;
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
    const half2 h0 = *reinterpret_cast<const half2*>(&x0);
    const half2 h1 = *reinterpret_cast<const half2*>(&x1);
    half2 res = __hadd2(h0, __lowhigh2highlow(h1));
    return apply_e4m3 ? round_pair_e4m3(res) : res;
}

__device__ __forceinline__ half2 decode_pair_pmul1x(uint32_t w20, bool apply_e4m3 = true, bool exact_f16 = false) {
    const uint32_t x1 = w20 * 0x13755EC1u;
    const uint32_t x2 = w20 * 0xF8D9B559u;
    const uint32_t t0 = __byte_perm(x1, x2, 0x7610u);
    const uint32_t t1 = __byte_perm(x1, x2, 0x5432u);
    const uint32_t s0 = dp4a_u32(t0, 0x01010101u, 0x6400u);
    const uint32_t s1 = dp4a_u32(t1, 0x01010101u, 0x6400u);
    if (exact_f16) {
        // EXLR8 pmul1x-f16 is exactly (S_j - 510) * c, not mul1's fp16 fma.
        const float c = 0.00676727294921875f;
        const float v0 = static_cast<float>(static_cast<int>(s0) - 0x6400 - 510) * c;
        const float v1 = static_cast<float>(static_cast<int>(s1) - 0x6400 - 510) * c;
        return __floats2half2_rn(v0, v1);
    }
    const uint32_t pk = __byte_perm(s0, s1, 0x5410u);
    const half2 h01 = *reinterpret_cast<const half2*>(&pk);
    const uint32_t k_inv_u = 0x1eee1eeeu;
    const uint32_t k_bias_u = 0xc931c931u;
    half2 res = __hfma2(h01,
                        *reinterpret_cast<const half2*>(&k_inv_u),
                        *reinterpret_cast<const half2*>(&k_bias_u));
    return apply_e4m3 ? round_pair_e4m3(res) : res;
}

__device__ __forceinline__ uint32_t extract_pair_w20_msb_ring(
    const uint32_t* __restrict__ tile_ptr,
    int32_t tile_words,
    int32_t bits_x2,
    int32_t pair_idx)
{
    const int32_t total_bits = tile_words << 5;
    int32_t first = bits_x2 * (pair_idx + 1) - 20;
    first %= total_bits;
    if (first < 0) first += total_bits;
    const int32_t word_idx = first >> 5;
    const int32_t bit_off = first & 31;
    const int32_t next_word = (word_idx + 1 == tile_words) ? 0 : (word_idx + 1);
    const uint32_t hi = tile_ptr[word_idx];
    const uint32_t lo = tile_ptr[next_word];
    return __funnelshift_l(lo, hi, bit_off) >> 12;
}

// Explicit spec table for pair codebooks. Never derive pmcgx/pmul1x or E4M3/f16
// behaviour from parity arithmetic on the codebook id: EXLR8 13 is pmcgx-f16 and
// 14 is pmul1x-f16, while legacy 0..3 keep their existing meanings.
struct ExlPairCbSpec {
    bool valid;
    bool apply_e4m3;
    bool use_pmul;
    bool exact_f16;
};

__device__ __forceinline__ ExlPairCbSpec exl_pair_cb_spec(int32_t codebook_id) {
    switch (codebook_id) {
        case 0:  return {true, true,  false, false};  // legacy pmcgx (E4M3)
        case 1:  return {true, true,  true,  false};  // legacy pmul1x (E4M3)
        case 2:  return {true, false, false, false};  // legacy pmcgx (no E4M3)
        case 3:  return {true, false, true,  true};   // legacy pmul1x exact f16
        case 8:  return {true, true,  false, false};  // EXLR8 pmcgx E4M3
        case 9:  return {true, true,  true,  false};  // EXLR8 pmul1x E4M3
        case 13: return {true, false, false, false};  // EXLR8 pmcgx-f16
        case 14: return {true, false, true,  true};   // EXLR8 pmul1x-f16
        default: return {false, false, false, false};
    }
}

__global__ __launch_bounds__(128)
void exl3_pair_codebook_dequant_f16_kernel(
    const uint32_t* __restrict__ trellis_words,
    const half* __restrict__ scales_f16,
    half2* __restrict__ out_f16x2,
    int32_t num_tiles,
    int32_t bits_x2,
    int32_t codebook_id,
    float global_scale)
{
    // 128 threads per tile -> 1 thread per weight pair (256 weights / tile).
    const int32_t tile_idx = blockIdx.x;
    const int32_t pair_idx = threadIdx.x;
    if (tile_idx >= num_tiles || pair_idx >= 128) return;

    const int32_t tile_words = bits_x2 << 2;  // 16 * bits_x2 bytes = 4 * bits_x2 u32 words
    const uint32_t* tile_ptr = trellis_words + static_cast<size_t>(tile_idx) * tile_words;
    const uint32_t w20 = extract_pair_w20_msb_ring(tile_ptr, tile_words, bits_x2, pair_idx);

    const ExlPairCbSpec spec = exl_pair_cb_spec(codebook_id);
    if (!spec.valid) {
        // Fail closed: unreachable via host validation, but never silently decode
        // an invalid id as a different codebook.
        const half nan_h = __ushort_as_half(0x7e00u);
        out_f16x2[static_cast<size_t>(tile_idx) * 128 + pair_idx] = __halves2half2(nan_h, nan_h);
        return;
    }
    half2 val = spec.use_pmul ? decode_pair_pmul1x(w20, spec.apply_e4m3, spec.exact_f16)
                              : decode_pair_pmcgx(w20, spec.apply_e4m3);

    float sc = global_scale;
    if (scales_f16 != nullptr) {
        sc *= __half2float(scales_f16[tile_idx]);
    }
    if (sc != 1.0f) {
        const half2 hsc = __float2half2_rn(sc);
        val = __hmul2(val, hsc);
    }

    out_f16x2[static_cast<size_t>(tile_idx) * 128 + pair_idx] = val;
}

__global__ __launch_bounds__(128)
void exl3_pair_reconstruct_matrix_f16_kernel(
    const uint32_t* __restrict__ trellis_words,
    half* __restrict__ w_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_x2,
    int32_t codebook_id)
{
    const int32_t ntiles = n_dim >> 4;
    const int32_t kt = (int32_t)blockIdx.y;
    const int32_t nt = (int32_t)blockIdx.x;
    const int32_t pair_idx = (int32_t)threadIdx.x;
    if (kt >= (k_dim >> 4) || nt >= ntiles || pair_idx >= 128) return;

    const int32_t tile_idx = kt * ntiles + nt;
    const int32_t tile_words = bits_x2 << 2;
    const uint32_t* tile_ptr = trellis_words + static_cast<size_t>(tile_idx) * tile_words;
    const uint32_t w20 = extract_pair_w20_msb_ring(tile_ptr, tile_words, bits_x2, pair_idx);

    const ExlPairCbSpec spec = exl_pair_cb_spec(codebook_id);
    const half2 val = !spec.valid
        ? __halves2half2(__ushort_as_half(0x7e00u), __ushort_as_half(0x7e00u))
        : (spec.use_pmul ? decode_pair_pmul1x(w20, spec.apply_e4m3, spec.exact_f16)
                         : decode_pair_pmcgx(w20, spec.apply_e4m3));

    const int32_t r = (pair_idx << 1) >> 4;
    const int32_t c = (pair_idx << 1) & 15;
    *reinterpret_cast<half2*>(w_f16 + static_cast<size_t>(kt * 16 + r) * n_dim + nt * 16 + c) = val;
}

// ============================================================================
// Bit-Plane Pruned INT4 LM-Head GEMV with s8-MMA & Softcap Guard
// ============================================================================

constexpr float k_softcap_safe_ratio = 8.3f;
constexpr int32_t k_lm_max_ctas = 64;
constexpr int32_t k_lm_max_topk = 64;
constexpr int32_t k_lm_max_kdim = 16384;
constexpr int k_lm_max_streams = 16;

struct LmPruneScratch {
    float* blk_lb = nullptr;
    float* blk_vals = nullptr;
    int32_t* blk_ids = nullptr;
    float* tau = nullptr;
    int32_t* surv_count = nullptr;
};

static bool get_lm_prune_scratch(cudaStream_t stream, LmPruneScratch* out) {
    *out = {};
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess || dev < 0 || dev >= 16) {
        fprintf(stderr, "[lmhead_prune] cudaGetDevice failed (dev=%d): %s\n", dev, cudaGetErrorString(err));
        return false;
    }
    struct Slot {
        cudaStream_t stream = nullptr;
        LmPruneScratch sc{};
        bool valid = false;
    };
    static std::mutex s_mu;
    static Slot s_slots[16][k_lm_max_streams];
    std::unique_lock<std::mutex> lock(s_mu);
    int free_idx = -1;
    for (int i = 0; i < k_lm_max_streams; ++i) {
        if (s_slots[dev][i].valid && s_slots[dev][i].stream == stream) {
            *out = s_slots[dev][i].sc;
            return true;
        }
        if (!s_slots[dev][i].valid && free_idx < 0) free_idx = i;
    }
    if (free_idx < 0) {
        fprintf(stderr, "[lmhead_prune] stream slot table full (max=%d, dev=%d)\n", k_lm_max_streams, dev);
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    err = cudaStreamIsCapturing(stream, &cap);
    if (err != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        if (err != cudaSuccess) (void)cudaGetLastError();
        fprintf(stderr, "[lmhead_prune] refusing scratch cudaMalloc during capture (dev=%d)\n", dev);
        return false;
    }
    constexpr size_t k_arr_bytes = (size_t)k_lm_max_ctas * (size_t)k_lm_max_topk * sizeof(float);
    constexpr size_t k_off_lb = 0;
    constexpr size_t k_off_vals = k_off_lb + k_arr_bytes;
    constexpr size_t k_off_ids = k_off_vals + k_arr_bytes;
    constexpr size_t k_off_tau = k_off_ids + k_arr_bytes;
    constexpr size_t k_off_surv = k_off_tau + 16;
    constexpr size_t k_total_bytes = k_off_surv + 16;
    uint8_t* base = nullptr;
    err = cudaMalloc(&base, k_total_bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "[lmhead_prune] cudaMalloc(%zu) failed: %s\n", k_total_bytes, cudaGetErrorString(err));
        return false;
    }
    err = cudaMemsetAsync(base, 0, k_total_bytes, stream);
    if (err != cudaSuccess) {
        lock.unlock();
        (void)cudaGetLastError();
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            (void)cudaFree(base);
        }
        (void)cudaGetLastError();
        fprintf(stderr, "[lmhead_prune] cudaMemsetAsync failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    LmPruneScratch sc{};
    sc.blk_lb = reinterpret_cast<float*>(base + k_off_lb);
    sc.blk_vals = reinterpret_cast<float*>(base + k_off_vals);
    sc.blk_ids = reinterpret_cast<int32_t*>(base + k_off_ids);
    sc.tau = reinterpret_cast<float*>(base + k_off_tau);
    sc.surv_count = reinterpret_cast<int32_t*>(base + k_off_surv);
    s_slots[dev][free_idx] = {stream, sc, true};
    *out = sc;
    return true;
}

__device__ __forceinline__ uint32_t unpack_4bits_to_s8x4(uint32_t w, int shift) {
    return (((w >> shift) & 0xFu) * 0x00204081u) & 0x01010101u;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
#endif

__device__ __forceinline__ float apply_softcap(float z, float softcap) {
    return (softcap > 0.0f) ? (softcap * tanhf(z / softcap)) : z;
}

// Stage 1: Screen top-2 bitplanes (P3, P2) via s8-MMA m16n8k32, write upper bounds
// to out_logits[], and collect per-CTA top-k lower bounds in blk_lb[].
__global__ void lmhead_screen_p3_p2_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_planes,
    const half* __restrict__ row_scales_f16,
    float* __restrict__ out_logits,
    float* __restrict__ blk_lb,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t top_k)
{
    extern __shared__ uint8_t smem_raw[];
    // Layout in shared memory:
    //   int8_t  sh_qhi[k_dim]
    //   int8_t  sh_qlo[k_dim]
    //   float   sh_reduce[128]
    //   float   sh_lb[k_lm_max_topk]
    int8_t* sh_qhi = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* sh_qlo = sh_qhi + k_dim;
    float* sh_red = reinterpret_cast<float*>(smem_raw + ((2 * k_dim + 15) & ~15));
    float* sh_lb = sh_red + 128;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    // 1. Compute max|x| across k_dim.
    float local_amax = 0.0f;
    for (int k = tid; k < k_dim; k += blockDim.x) {
        local_amax = fmaxf(local_amax, fabsf(__half2float(x_f16[k])));
    }
    sh_red[tid] = local_amax;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh_red[tid] = fmaxf(sh_red[tid], sh_red[tid + s]);
        __syncthreads();
    }
    const float amax = sh_red[0];
    // Split 14-bit signed integer q in [-16256, +16256] into q = 128 * q_hi + q_lo
    // with q_hi in [-127, 127], q_lo in [0, 127] (both exact int8).
    const float delta_x = (amax > 0.0f) ? (amax / 16128.0f) : 0.0f;
    const float inv_delta = (delta_x > 0.0f) ? (1.0f / delta_x) : 0.0f;

    float local_sum_q = 0.0f;
    float local_sum_abs_q = 0.0f;
    for (int k = tid; k < k_dim; k += blockDim.x) {
        const float xf = __half2float(x_f16[k]);
        int32_t q = static_cast<int32_t>(rintf(xf * inv_delta));
        if (q > 16128) q = 16128;
        if (q < -16128) q = -16128;
        int32_t q_hi = q >> 7;        // arithmetic shift: floor(q / 128) in [-126, 126]
        int32_t q_lo = q - (q_hi << 7);  // in [0, 127]
        sh_qhi[k] = static_cast<int8_t>(q_hi);
        sh_qlo[k] = static_cast<int8_t>(q_lo);
        local_sum_q += static_cast<float>(q);
        local_sum_abs_q += static_cast<float>(q >= 0 ? q : -q);
    }

    sh_red[tid] = local_sum_q;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh_red[tid] += sh_red[tid + s];
        __syncthreads();
    }
    const float sum_q = sh_red[0];
    __syncthreads();

    sh_red[tid] = local_sum_abs_q;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh_red[tid] += sh_red[tid + s];
        __syncthreads();
    }
    const float sum_abs_q = sh_red[0];

    if (tid < k_lm_max_topk) {
        sh_lb[tid] = -1e30f;
    }
    __syncthreads();

    const int32_t k_words = k_dim >> 5;
    const size_t plane_stride = static_cast<size_t>(vocab_size) * k_words;
    const uint32_t* p3_base = w_planes;
    const uint32_t* p2_base = w_planes + plane_stride;

    const int32_t warps_per_cta = blockDim.x >> 5;
    const int32_t rows_per_cta_step = warps_per_cta * 16;

    // Maintain a per-thread candidate lower bound to reduce into CTA top-k.
    // To keep CTA top-k exact for top_k <= 64, we store per-warp 16-row lower bounds
    // into sh_red[0..63] and thread 0 merges them into sh_lb[0..top_k-1].
    for (int32_t row_tile = blockIdx.x * rows_per_cta_step;
         row_tile < vocab_size;
         row_tile += gridDim.x * rows_per_cta_step)
    {
        const int32_t row_base = row_tile + warp_id * 16;
        const int32_t r0 = row_base + g;
        const int32_t r1 = row_base + g + 8;

        int32_t p3_d0 = 0, p3_d1 = 0, p3_d2 = 0, p3_d3 = 0;
        int32_t p2_d0 = 0, p2_d1 = 0, p2_d2 = 0, p2_d3 = 0;

        const uint32_t* p3_r0 = (r0 < vocab_size) ? (p3_base + static_cast<size_t>(r0) * k_words) : nullptr;
        const uint32_t* p3_r1 = (r1 < vocab_size) ? (p3_base + static_cast<size_t>(r1) * k_words) : nullptr;
        const uint32_t* p2_r0 = (r0 < vocab_size) ? (p2_base + static_cast<size_t>(r0) * k_words) : nullptr;
        const uint32_t* p2_r1 = (r1 < vocab_size) ? (p2_base + static_cast<size_t>(r1) * k_words) : nullptr;

        for (int32_t kw = 0; kw < k_words; ++kw) {
            const uint32_t w3_0 = p3_r0 ? p3_r0[kw] : 0u;
            const uint32_t w3_1 = p3_r1 ? p3_r1[kw] : 0u;
            const uint32_t w2_0 = p2_r0 ? p2_r0[kw] : 0u;
            const uint32_t w2_1 = p2_r1 ? p2_r1[kw] : 0u;

            const int32_t k0 = (kw << 5) + (t << 2);
            const int32_t k1 = k0 + 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint32_t b0 = 0u, b1 = 0u;
            if (g == 0) {
                b0 = *reinterpret_cast<const uint32_t*>(sh_qhi + k0);
                b1 = *reinterpret_cast<const uint32_t*>(sh_qhi + k1);
            } else if (g == 1) {
                b0 = *reinterpret_cast<const uint32_t*>(sh_qlo + k0);
                b1 = *reinterpret_cast<const uint32_t*>(sh_qlo + k1);
            }

            const uint32_t a3_0 = unpack_4bits_to_s8x4(w3_0, t << 2);
            const uint32_t a3_1 = unpack_4bits_to_s8x4(w3_1, t << 2);
            const uint32_t a3_2 = unpack_4bits_to_s8x4(w3_0, (t << 2) + 16);
            const uint32_t a3_3 = unpack_4bits_to_s8x4(w3_1, (t << 2) + 16);
            mma_m16n8k32_s32_s8(p3_d0, p3_d1, p3_d2, p3_d3,
                                a3_0, a3_1, a3_2, a3_3, b0, b1,
                                p3_d0, p3_d1, p3_d2, p3_d3);

            const uint32_t a2_0 = unpack_4bits_to_s8x4(w2_0, t << 2);
            const uint32_t a2_1 = unpack_4bits_to_s8x4(w2_1, t << 2);
            const uint32_t a2_2 = unpack_4bits_to_s8x4(w2_0, (t << 2) + 16);
            const uint32_t a2_3 = unpack_4bits_to_s8x4(w2_1, (t << 2) + 16);
            mma_m16n8k32_s32_s8(p2_d0, p2_d1, p2_d2, p2_d3,
                                a2_0, a2_1, a2_2, a2_3, b0, b1,
                                p2_d0, p2_d1, p2_d2, p2_d3);
#else
            if (t == 0) {
                for (int b = 0; b < 32; ++b) {
                    const int32_t qh = sh_qhi[(kw << 5) + b];
                    const int32_t ql = sh_qlo[(kw << 5) + b];
                    if ((w3_0 >> b) & 1u) { p3_d0 += qh; p3_d1 += ql; }
                    if ((w3_1 >> b) & 1u) { p3_d2 += qh; p3_d3 += ql; }
                    if ((w2_0 >> b) & 1u) { p2_d0 += qh; p2_d1 += ql; }
                    if ((w2_1 >> b) & 1u) { p2_d2 += qh; p2_d3 += ql; }
                }
            }
#endif
        }

        // Write lower bounds to sh_red[0..63] for CTA top-k update and upper bounds to out_logits.
        if (t == 0) {
            const float margin_base = delta_x * (1.5f * sum_abs_q + 4.0f * static_cast<float>(k_dim));

            float lb0 = -1e30f;
            if (r0 < vocab_size) {
                const float alpha0 = fabsf(__half2float(row_scales_f16[r0]));
                const float d3 = 2.0f * (128.0f * static_cast<float>(p3_d0) + static_cast<float>(p3_d1)) - sum_q;
                const float d2 = 2.0f * (128.0f * static_cast<float>(p2_d0) + static_cast<float>(p2_d1)) - sum_q;
                const float est = 0.5f * alpha0 * delta_x * (8.0f * d3 + 4.0f * d2 - sum_q);
                const float m = alpha0 * margin_base + 1e-3f * fabsf(est) + 1e-3f;
                out_logits[r0] = est + m;
                lb0 = est - m;
            }
            sh_red[warp_id * 16 + g] = lb0;

            float lb1 = -1e30f;
            if (r1 < vocab_size) {
                const float alpha1 = fabsf(__half2float(row_scales_f16[r1]));
                const float d3 = 2.0f * (128.0f * static_cast<float>(p3_d2) + static_cast<float>(p3_d3)) - sum_q;
                const float d2 = 2.0f * (128.0f * static_cast<float>(p2_d2) + static_cast<float>(p2_d3)) - sum_q;
                const float est = 0.5f * alpha1 * delta_x * (8.0f * d3 + 4.0f * d2 - sum_q);
                const float m = alpha1 * margin_base + 1e-3f * fabsf(est) + 1e-3f;
                out_logits[r1] = est + m;
                lb1 = est - m;
            }
            sh_red[warp_id * 16 + g + 8] = lb1;
        }
        __syncthreads();

        if (tid == 0) {
            for (int i = 0; i < rows_per_cta_step; ++i) {
                const float v = sh_red[i];
                if (v > sh_lb[top_k - 1]) {
                    int pos = top_k - 1;
                    while (pos > 0 && v > sh_lb[pos - 1]) {
                        sh_lb[pos] = sh_lb[pos - 1];
                        --pos;
                    }
                    sh_lb[pos] = v;
                }
            }
        }
        __syncthreads();
    }

    if (tid < top_k) {
        blk_lb[blockIdx.x * k_lm_max_topk + tid] = sh_lb[tid];
    }
}

// Stage 2: Reduce per-CTA top-k lower bounds to global pruning threshold tau,
// enforcing k_softcap_safe_ratio = 8.3f guard when softcap > 0.
__global__ __launch_bounds__(128)
void lmhead_reduce_tau_kernel(
    const float* __restrict__ blk_lb,
    float* __restrict__ tau_ptr,
    int32_t* __restrict__ surv_count_ptr,
    int32_t num_ctas,
    int32_t top_k,
    float softcap)
{
    constexpr int kWarps = 4;
    constexpr int kUsedWords = (k_lm_max_ctas * k_lm_max_topk + 31) / 32;
    __shared__ uint32_t sh_used[kUsedWords];
    __shared__ float sh_wval[kWarps];
    __shared__ int32_t sh_wflat[kWarps];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int w = tid; w < kUsedWords; w += 128) sh_used[w] = 0u;
    __syncthreads();

    const int total = num_ctas * top_k;
    float kth_val = -1e30f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int32_t best_flat = -1;
        for (int idx = tid; idx < total; idx += 128) {
            const int b = idx / top_k;
            const int i = idx - b * top_k;
            const int32_t flat = b * k_lm_max_topk + i;
            if ((sh_used[flat >> 5] & (1u << (flat & 31))) != 0u) continue;
            const float v = blk_lb[flat];
            if (v > best_v || (v == best_v && (best_flat < 0 || flat < best_flat))) {
                best_v = v;
                best_flat = flat;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t of = __shfl_xor_sync(0xFFFFFFFFu, best_flat, off);
            if (ov > best_v || (ov == best_v && of >= 0 && (best_flat < 0 || of < best_flat))) {
                best_v = ov;
                best_flat = of;
            }
        }
        if (lane == 0) {
            sh_wval[warp] = best_v;
            sh_wflat[warp] = best_flat;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sh_wval[lane] : -1e30f;
            int32_t f = (lane < kWarps) ? sh_wflat[lane] : -1;
            #pragma unroll
            for (int off = kWarps / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t of = __shfl_xor_sync(0xFFFFFFFFu, f, off);
                if (ov > v || (ov == v && of >= 0 && (f < 0 || of < f))) {
                    v = ov;
                    f = of;
                }
            }
            if (lane == 0) {
                if (f >= 0) sh_used[f >> 5] |= (1u << (f & 31));
                kth_val = v;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float tau = kth_val;
        if (softcap > 0.0f) {
            const float safe_cap = k_softcap_safe_ratio * softcap;
            if (tau > safe_cap) {
                tau = safe_cap;
            }
        }
        *tau_ptr = tau;
        *surv_count_ptr = 0;
    }
}

// Stage 3: Exact full-4-bitplane evaluation of surviving rows + per-CTA top-k.
__global__ void lmhead_eval_survivors_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ w_planes,
    const half* __restrict__ row_scales_f16,
    float* __restrict__ out_logits,
    const float* __restrict__ tau_ptr,
    int32_t* __restrict__ surv_count_ptr,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t top_k,
    float softcap)
{
    __shared__ float sh_vals[k_lm_max_topk];
    __shared__ int32_t sh_ids[k_lm_max_topk];
    __shared__ float sh_row_val[128];
    __shared__ int32_t sh_row_id[128];

    const int tid = threadIdx.x;
    if (tid < top_k) {
        sh_vals[tid] = -1e30f;
        sh_ids[tid] = -1;
    }
    __syncthreads();

    const float tau = *tau_ptr;
    const int32_t k_words = k_dim >> 5;
    const size_t plane_stride = static_cast<size_t>(vocab_size) * k_words;
    const uint32_t* p3 = w_planes;
    const uint32_t* p2 = w_planes + plane_stride;
    const uint32_t* p1 = w_planes + plane_stride * 2;
    const uint32_t* p0 = w_planes + plane_stride * 3;

    const int32_t stride = gridDim.x * blockDim.x;
    for (int32_t base = blockIdx.x * blockDim.x; base < vocab_size; base += stride) {
        const int32_t v = base + tid;
        float val = -INFINITY;
        int32_t vid = -1;

        if (v < vocab_size) {
            const float upper = out_logits[v];
            if (upper >= tau) {
                atomicAdd(surv_count_ptr, 1);
                const size_t off = static_cast<size_t>(v) * k_words;
                float acc = 0.0f;
                for (int32_t kw = 0; kw < k_words; ++kw) {
                    const uint32_t w3 = p3[off + kw];
                    const uint32_t w2 = p2[off + kw];
                    const uint32_t w1 = p1[off + kw];
                    const uint32_t w0 = p0[off + kw];
                    const int32_t kb = kw << 5;
                    #pragma unroll 4
                    for (int b = 0; b < 32; ++b) {
                        const int32_t u =
                            (((w3 >> b) & 1u) << 3) |
                            (((w2 >> b) & 1u) << 2) |
                            (((w1 >> b) & 1u) << 1) |
                            ((w0 >> b) & 1u);
                        const float q = static_cast<float>(u - 8);
                        acc = fmaf(q, __half2float(x_f16[kb + b]), acc);
                    }
                }
                const float alpha = __half2float(row_scales_f16[v]);
                val = apply_softcap(acc * alpha, softcap);
                out_logits[v] = val;
                vid = v;
            } else {
                out_logits[v] = -INFINITY;
            }
        }

        sh_row_val[tid] = val;
        sh_row_id[tid] = vid;
        __syncthreads();

        if (tid == 0) {
            for (int i = 0; i < blockDim.x; ++i) {
                const int32_t cid = sh_row_id[i];
                if (cid < 0) continue;
                const float cv = sh_row_val[i];
                if (cv > sh_vals[top_k - 1] || (cv == sh_vals[top_k - 1] && cid < sh_ids[top_k - 1])) {
                    int pos = top_k - 1;
                    while (pos > 0 && (cv > sh_vals[pos - 1] || (cv == sh_vals[pos - 1] && cid < sh_ids[pos - 1]))) {
                        sh_vals[pos] = sh_vals[pos - 1];
                        sh_ids[pos] = sh_ids[pos - 1];
                        --pos;
                    }
                    sh_vals[pos] = cv;
                    sh_ids[pos] = cid;
                }
            }
        }
        __syncthreads();
    }

    if (tid < top_k) {
        blk_vals[blockIdx.x * k_lm_max_topk + tid] = sh_vals[tid];
        blk_ids[blockIdx.x * k_lm_max_topk + tid] = sh_ids[tid];
    }
}

// Stage 4: Finalize global top-k + survivor count (128-thread block shuffle reduction).
__global__ __launch_bounds__(128)
void lmhead_finalize_topk_kernel(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    const int32_t* __restrict__ surv_count_ptr,
    int32_t num_ctas,
    int32_t top_k,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_vals,
    int32_t* __restrict__ out_survivor_count)
{
    constexpr int kWarps = 4;
    constexpr int kUsedWords = (k_lm_max_ctas * k_lm_max_topk + 31) / 32;
    __shared__ uint32_t sh_used[kUsedWords];
    __shared__ float sh_wval[kWarps];
    __shared__ int32_t sh_wid[kWarps];
    __shared__ int32_t sh_wflat[kWarps];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int w = tid; w < kUsedWords; w += 128) sh_used[w] = 0u;
    __syncthreads();

    const int total = num_ctas * top_k;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int32_t best_id = -1;
        int32_t best_flat = -1;
        for (int idx = tid; idx < total; idx += 128) {
            const int b = idx / top_k;
            const int i = idx - b * top_k;
            const int32_t flat = b * k_lm_max_topk + i;
            if ((sh_used[flat >> 5] & (1u << (flat & 31))) != 0u) continue;
            const int32_t cid = blk_ids[flat];
            if (cid < 0) continue;
            const float cv = blk_vals[flat];
            if (cv > best_v || (cv == best_v && (best_id < 0 || cid < best_id))) {
                best_v = cv;
                best_id = cid;
                best_flat = flat;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            const int32_t of = __shfl_xor_sync(0xFFFFFFFFu, best_flat, off);
            if (ov > best_v || (ov == best_v && oid >= 0 && (best_id < 0 || oid < best_id))) {
                best_v = ov;
                best_id = oid;
                best_flat = of;
            }
        }
        if (lane == 0) {
            sh_wval[warp] = best_v;
            sh_wid[warp] = best_id;
            sh_wflat[warp] = best_flat;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sh_wval[lane] : -1e30f;
            int32_t id = (lane < kWarps) ? sh_wid[lane] : -1;
            int32_t f = (lane < kWarps) ? sh_wflat[lane] : -1;
            #pragma unroll
            for (int off = kWarps / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, off);
                const int32_t of = __shfl_xor_sync(0xFFFFFFFFu, f, off);
                if (ov > v || (ov == v && oid >= 0 && (id < 0 || oid < id))) {
                    v = ov;
                    id = oid;
                    f = of;
                }
            }
            if (lane == 0) {
                if (f >= 0) sh_used[f >> 5] |= (1u << (f & 31));
                out_topk_vals[k] = v;
                out_topk_ids[k] = id;
            }
        }
        __syncthreads();
    }

    if (tid == 0 && out_survivor_count != nullptr) {
        *out_survivor_count = *surv_count_ptr;
    }
}

}  // namespace

namespace es_internal {

cudaError_t es_exl3_pair_reconstruct_f16(
    const uint32_t* trellis_words,
    half* w_f16,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_x2,
    int32_t pair_cb,
    cudaStream_t stream)
{
    if (!trellis_words || !w_f16 || k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 15) != 0 || (n_dim & 15) != 0 ||
        bits_x2 < 1 || bits_x2 > 12 || (pair_cb != 0 && pair_cb != 1)) {
        return cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(n_dim >> 4), (unsigned)(k_dim >> 4), 1u);
    exl3_pair_reconstruct_matrix_f16_kernel<<<grid, 128, 0, stream>>>(
        trellis_words, w_f16, k_dim, n_dim, bits_x2, pair_cb);
    return cudaGetLastError();
}

cudaError_t es_had128_tc_mma_f16_pdl(
    bool pre_scale,
    bool post_scale,
    bool use_pdl,
    const half* x,
    half* y,
    const half* scale_ptr,
    int32_t rows,
    int32_t cols,
    cudaStream_t stream,
    float scale,
    bool x_is_bf16 = false)
{
    if (!x || !y || rows <= 0 || cols <= 0 || (cols & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    const int32_t total_blocks = rows * (cols >> 7);
    const int32_t warps_needed = (total_blocks + 1) >> 1;
    const int32_t warps_per_cta = 4;
    const dim3 grid((unsigned)((warps_needed + warps_per_cta - 1) / warps_per_cta), 1u, 1u);
    const dim3 block((unsigned)(warps_per_cta * 32), 1u, 1u);
    const half* pre_p = pre_scale ? scale_ptr : nullptr;
    const half* post_p = post_scale ? scale_ptr : nullptr;

    if (x_is_bf16) {
        if (pre_scale && !post_scale && use_pdl) {
            return launch_kernel_pdl(
                had128_tc_mma_f16_kernel<true, false, true, true>,
                grid, block, 0, stream, x, y, pre_p, post_p, rows, cols, scale);
        }
        return cudaErrorInvalidValue;
    }

    if (pre_scale && !post_scale) {
        if (use_pdl) {
            return launch_kernel_pdl(
                had128_tc_mma_f16_kernel<true, false, true>,
                grid, block, 0, stream, x, y, pre_p, post_p, rows, cols, scale);
        }
        had128_tc_mma_f16_kernel<true, false, false><<<grid, block, 0, stream>>>(
            x, y, pre_p, post_p, rows, cols, scale);
        return cudaGetLastError();
    }
    if (!pre_scale && post_scale) {
        if (use_pdl) {
            return launch_kernel_pdl(
                had128_tc_mma_f16_kernel<false, true, true>,
                grid, block, 0, stream, x, y, pre_p, post_p, rows, cols, scale);
        }
        had128_tc_mma_f16_kernel<false, true, false><<<grid, block, 0, stream>>>(
            x, y, pre_p, post_p, rows, cols, scale);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

}  // namespace es_internal

extern "C" {

es_status_t es_had128_tc_mma_f16(
    const void* x,
    void* y,
    const void* pre_scale,
    const void* post_scale,
    int32_t rows,
    int32_t cols,
    float scale,
    es_stream_t stream)
{
    if (x == nullptr || y == nullptr || rows <= 0 || cols <= 0 || (cols & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t total_blocks = rows * (cols >> 7);
    const int32_t warps_needed = (total_blocks + 1) >> 1;
    const int32_t warps_per_cta = 4;
    const int32_t grid = (warps_needed + warps_per_cta - 1) / warps_per_cta;
    const half* hx = reinterpret_cast<const half*>(x);
    half* hy = reinterpret_cast<half*>(y);
    const half* hpre = reinterpret_cast<const half*>(pre_scale);
    const half* hpost = reinterpret_cast<const half*>(post_scale);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (hpre && hpost) {
        had128_tc_mma_f16_kernel<true, true, false><<<grid, warps_per_cta * 32, 0, s>>>(
            hx, hy, hpre, hpost, rows, cols, scale);
    } else if (hpre) {
        had128_tc_mma_f16_kernel<true, false, false><<<grid, warps_per_cta * 32, 0, s>>>(
            hx, hy, hpre, hpost, rows, cols, scale);
    } else if (hpost) {
        had128_tc_mma_f16_kernel<false, true, false><<<grid, warps_per_cta * 32, 0, s>>>(
            hx, hy, hpre, hpost, rows, cols, scale);
    } else {
        had128_tc_mma_f16_kernel<false, false, false><<<grid, warps_per_cta * 32, 0, s>>>(
            hx, hy, hpre, hpost, rows, cols, scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_exl3_pair_codebook_dequant_f16(
    const void* trellis_bytes,
    const void* scales_f16,
    void* out_f16,
    int32_t num_tiles,
    int32_t bits_x2,
    int32_t codebook_id,
    float global_scale,
    es_stream_t stream)
{
    // Explicit legacy 0..3 / EXLR8 8,9,13,14 pair-codebook set (no parity arithmetic).
    const bool legacy_cb = (codebook_id >= 0 && codebook_id <= 3);
    const bool exlr8_cb = (codebook_id == 8 || codebook_id == 9 || codebook_id == 13 || codebook_id == 14);
    const bool f16_cb = (codebook_id == 2 || codebook_id == 3 || codebook_id == 13 || codebook_id == 14);
    if (trellis_bytes == nullptr || out_f16 == nullptr ||
        num_tiles <= 0 || bits_x2 < 1 || bits_x2 > 12 ||
        (!legacy_cb && !exlr8_cb))
    {
        return ES_ERR_INVALID_ARG;
    }
    if (exlr8_cb) {
        const int32_t max_k2 = f16_cb ? 12 : 10;
        if (bits_x2 > max_k2) return ES_ERR_INVALID_ARG;
        return es_exlr8_tile_dequant_f16(
            trellis_bytes, num_tiles, 100 + bits_x2, codebook_id, scales_f16,
            global_scale, out_f16, stream);
    }
    exl3_pair_codebook_dequant_f16_kernel<<<num_tiles, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint32_t*>(trellis_bytes),
        reinterpret_cast<const half*>(scales_f16),
        reinterpret_cast<half2*>(out_f16),
        num_tiles,
        bits_x2,
        codebook_id,
        global_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lmhead_bitplane_prune_f16(
    const void* x_f16,
    const uint32_t* w_planes,
    const void* row_scales_f16,
    float* out_logits,
    int32_t* out_topk_ids,
    float* out_topk_vals,
    int32_t* out_survivor_count,
    int32_t vocab_size,
    int32_t k_dim,
    int32_t top_k,
    float softcap,
    es_stream_t stream)
{
    if (x_f16 == nullptr || w_planes == nullptr || row_scales_f16 == nullptr ||
        out_logits == nullptr || out_topk_ids == nullptr || out_topk_vals == nullptr ||
        vocab_size <= 0 || k_dim <= 0 || (k_dim & 31) != 0 || k_dim > k_lm_max_kdim ||
        top_k < 1 || top_k > k_lm_max_topk || top_k > vocab_size)
    {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    LmPruneScratch sc{};
    if (!get_lm_prune_scratch(s, &sc)) return ES_ERR_CUDA;

    const int32_t want_ctas = (vocab_size + 63) / 64;
    const int32_t num_ctas = (want_ctas < k_lm_max_ctas) ? want_ctas : k_lm_max_ctas;
    const size_t smem_bytes =
        static_cast<size_t>((2 * k_dim + 15) & ~15) + (128 + k_lm_max_topk) * sizeof(float);

    lmhead_screen_p3_p2_kernel<<<num_ctas, 128, smem_bytes, s>>>(
        reinterpret_cast<const half*>(x_f16),
        w_planes,
        reinterpret_cast<const half*>(row_scales_f16),
        out_logits,
        sc.blk_lb,
        vocab_size,
        k_dim,
        top_k);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    lmhead_reduce_tau_kernel<<<1, 128, 0, s>>>(
        sc.blk_lb, sc.tau, sc.surv_count, num_ctas, top_k, softcap);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    lmhead_eval_survivors_kernel<<<num_ctas, 128, 0, s>>>(
        reinterpret_cast<const half*>(x_f16),
        w_planes,
        reinterpret_cast<const half*>(row_scales_f16),
        out_logits,
        sc.tau,
        sc.surv_count,
        sc.blk_vals,
        sc.blk_ids,
        vocab_size,
        k_dim,
        top_k,
        softcap);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    lmhead_finalize_topk_kernel<<<1, 128, 0, s>>>(
        sc.blk_vals,
        sc.blk_ids,
        sc.surv_count,
        num_ctas,
        top_k,
        out_topk_ids,
        out_topk_vals,
        out_survivor_count);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
