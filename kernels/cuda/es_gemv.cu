#include "es_kernels.h"
#include <stdio.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ half2 decode_e2m1x2_gemv(uint8_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t out_pk = 0;
    uint16_t tmp = (uint16_t)byte_val;
    asm("{ .reg .b8 __$t1, __$tz; \n"
        "  mov.b16 {__$t1, __$tz}, %1; \n"
        "  cvt.rn.f16x2.e2m1x2 %0, __$t1; }\n"
        : "=r"(out_pk) : "h"(tmp));
    return *reinterpret_cast<const half2*>(&out_pk);
#else
    const uint32_t aa = 0x3E3C3800u;
    const uint32_t bb = 0x46444240u;
    uint32_t c = (uint32_t)byte_val;
    uint32_t s0 = c & 7u;
    uint32_t s1 = (c >> 4) & 7u;
    uint32_t d0, d1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d0) : "r"(aa), "r"(bb), "r"(s0));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(aa), "r"(bb), "r"(s1));
    uint32_t v1 = (d0 << 8) ^ ((c & 8u) << 12);
    uint32_t v2 = (d1 << 8) ^ ((c & 0x80u) << 8);
    uint32_t pk = (v1 & 0xFFFFu) | ((v2 & 0xFFFFu) << 16);
    return *reinterpret_cast<const half2*>(&pk);
#endif
}

__device__ __forceinline__ float decode_exl3_state(uint16_t state, int32_t cb) {
    uint32_t s = (uint32_t)state;
    if (cb == 1) {  // MCG 0xCBAC1FEDu
        uint32_t p = (s * 0xCBAC1FEDu) & 0xFFFFFFFFu;
        int32_t q = (int32_t)(p >> 16) - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    } else if (cb == 2) {  // MUL1 0x83DCD12Du
        uint32_t p = (s * 0x83DCD12Du) & 0xFFFFFFFFu;
        int32_t q = (int32_t)(p >> 16) - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    } else {  // 3INST default
        uint32_t x = s ^ (s >> 5);
        x = (x * 0x9E37u) & 0xFFFFu;
        int32_t q = (int32_t)x - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    }
}

__global__ void gemv_nvfp4_kernel(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const __nv_fp8_e4m3* __restrict__ w_scales,
    float global_scale,
    half* __restrict__ y,
    int32_t k_dim,
    int32_t n_dim)
{
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col >= n_dim) return;

    int lane = threadIdx.x;  // 32 threads per output element
    int half_k = (k_dim + 1) / 2;
    int sc_k = (k_dim + 15) / 16;
    const half* x_row = x + (int64_t)row * k_dim;
    const uint8_t* w_col = w_packed + (int64_t)col * half_k;
    const __nv_fp8_e4m3* s_col = w_scales + (int64_t)col * sc_k;

    float acc = 0.0f;
    if ((k_dim & 15) == 0 && (reinterpret_cast<uintptr_t>(w_col) & 7) == 0 && (reinterpret_cast<uintptr_t>(x_row) & 3) == 0) {
        int num_blocks16 = k_dim >> 4;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_col);
        const half2* x_h2 = reinterpret_cast<const half2*>(x_row);
        for (int blk = lane; blk < num_blocks16; blk += 32) {
            float sc = (float)s_col[blk];
            uint32_t p0 = w_u32[blk * 2 + 0];
            uint32_t p1 = w_u32[blk * 2 + 1];
            float blk_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                half2 wd = decode_e2m1x2_gemv((uint8_t)((p0 >> (i * 8)) & 0xFFu));
                float2 xf = __half22float2(x_h2[blk * 8 + i]);
                blk_sum += xf.x * __half2float(wd.x) + xf.y * __half2float(wd.y);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                half2 wd = decode_e2m1x2_gemv((uint8_t)((p1 >> (i * 8)) & 0xFFu));
                float2 xf = __half22float2(x_h2[blk * 8 + 4 + i]);
                blk_sum += xf.x * __half2float(wd.x) + xf.y * __half2float(wd.y);
            }
            acc += blk_sum * sc;
        }
    } else {
        for (int k2 = lane; k2 < half_k; k2 += 32) {
            half2 wd = decode_e2m1x2_gemv(w_col[k2]);
            float sc = (float)s_col[k2 / 8];
            int k0 = k2 * 2;
            float x0 = __half2float(x_row[k0]);
            float x1 = (k0 + 1 < k_dim) ? __half2float(x_row[k0 + 1]) : 0.0f;
            acc += (x0 * __half2float(wd.x) + x1 * __half2float(wd.y)) * sc;
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    if (lane == 0) {
        y[(int64_t)row * n_dim + col] = __float2half(acc * global_scale);
    }
}

__global__ void gemv_exl3_kernel(
    const half* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const half* __restrict__ scales,
    half* __restrict__ y,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_per_weight,
    int32_t codebook_id)
{
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col >= n_dim) return;

    int lane = threadIdx.x;
    const half* x_row = x + (int64_t)row * k_dim;
    int32_t words_per_col = (int32_t)(((int64_t)k_dim * bits_per_weight + 31) / 32);
    const uint32_t* w_col = w_packed + (int64_t)col * words_per_col;
    uint32_t mask = (bits_per_weight == 16) ? 0xFFFFu : ((1u << bits_per_weight) - 1u);
    int32_t sc_k = (k_dim + 127) / 128;

    float acc = 0.0f;
    if ((k_dim & 15) == 0 && bits_per_weight < 16) {
        int num_blks = k_dim / 16;
        for (int blk = lane; blk < num_blks; blk += 32) {
            int k_base = blk * 16;
            float sc = scales ? __half2float(scales[(int64_t)col * sc_k + (k_base / 128)]) : 1.0f;
            uint32_t state = 0;
            float blk_sum = 0.0f;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                int k = k_base + t;
                int64_t bit_off = (int64_t)k * bits_per_weight;
                int w_idx = (int)(bit_off >> 5);
                int bit_sh = (int)(bit_off & 31);
                uint32_t raw = w_col[w_idx] >> bit_sh;
                if (bit_sh + bits_per_weight > 32 && w_idx + 1 < words_per_col) {
                    raw |= w_col[w_idx + 1] << (32 - bit_sh);
                }
                state = ((state << bits_per_weight) | (raw & mask)) & 0xFFFFu;
                float w = decode_exl3_state((uint16_t)state, codebook_id);
                blk_sum += __half2float(x_row[k]) * w;
            }
            acc += blk_sum * sc;
        }
    } else {
        for (int k = lane; k < k_dim; k += 32) {
            int64_t bit_off = (int64_t)k * bits_per_weight;
            int w_idx = (int)(bit_off >> 5);
            int bit_sh = (int)(bit_off & 31);
            uint32_t raw = w_col[w_idx] >> bit_sh;
            if (bit_sh + bits_per_weight > 32 && w_idx + 1 < words_per_col) {
                raw |= w_col[w_idx + 1] << (32 - bit_sh);
            }
            uint16_t state = (uint16_t)(raw & mask);
            float w = decode_exl3_state(state, codebook_id);
            float sc = scales ? __half2float(scales[(int64_t)col * sc_k + (k / 128)]) : 1.0f;
            acc += __half2float(x_row[k]) * w * sc;
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    if (lane == 0) {
        y[(int64_t)row * n_dim + col] = __float2half(acc);
    }
}

#define ES_EXL3_CB_LOP3(x) asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x))
#define ES_FSHF_IMM(dst, lo, hi, imm) asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define ES_BFE16_IMM(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

struct __align__(8) es_half4 {
    half2 x;
    half2 y;
};

__device__ __forceinline__ void es_shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3, const int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t h01 = (uint64_t)i0 | (((uint64_t)i1) << 32);
        uint64_t h23 = (uint64_t)i2 | (((uint64_t)i3) << 32);
        uint64_t ph01 = __shfl_xor_sync(0xffffffffu, h01, i);
        uint64_t ph23 = __shfl_xor_sync(0xffffffffu, h23, i);
        float ph0 = __uint_as_float((uint32_t)(ph01 & 0xffffffffu));
        float ph1 = __uint_as_float((uint32_t)(ph01 >> 32));
        float ph2 = __uint_as_float((uint32_t)(ph23 & 0xffffffffu));
        float ph3 = __uint_as_float((uint32_t)(ph23 >> 32));
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        i0 ^= sfm & 0x80000000u;
        i1 ^= sfm & 0x80000000u;
        i2 ^= sfm & 0x80000000u;
        i3 ^= sfm & 0x80000000u;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}

template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(32)
void exl3_had_128_kernel(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale)
{
    int t = threadIdx.x & 31;
    size_t block_off = (size_t)gridDim.y * 128 * blockIdx.x + (size_t)blockIdx.y * 128;
    const half* in_p = input_ptr + block_off;
    half* out_p = output_ptr + block_off;

    es_half4 v = ((const es_half4*)in_p)[t];

    if constexpr (pre_scale) {
        int i = (int)blockIdx.y * 32 + t;
        es_half4 scales = ((const es_half4*)scale)[i];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }

    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    es_shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);

    if constexpr (post_scale) {
        int i = (int)blockIdx.y * 32 + t;
        es_half4 scales = ((const es_half4*)scale)[i];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }

    ((es_half4*)out_p)[t] = v;
}

__device__ __forceinline__ uint32_t es_fshift(const uint32_t b, const uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}

template <int words>
__device__ __forceinline__ int es_dq_wrap_idx(int i) {
    return i >= words ? i - words : i;
}

template <int cb>
__device__ __forceinline__ half2 es_decode_3inst_2(uint32_t x0, uint32_t x1) {
    if constexpr (cb == 0) {
        x0 = x0 * 89226354u + 64248484u;
        x1 = x1 * 89226354u + 64248484u;
        ES_EXL3_CB_LOP3(x0);
        ES_EXL3_CB_LOP3(x1);
        half2 xu0 = *reinterpret_cast<const half2*>(&x0);
        half2 xu1 = *reinterpret_cast<const half2*>(&x1);
        return __hadd2(__lows2half2(xu0, xu1), __highs2half2(xu0, xu1));
    } else if constexpr (cb == 1) {
        x0 *= 0xCBAC1FEDu;
        x1 *= 0xCBAC1FEDu;
        ES_EXL3_CB_LOP3(x0);
        ES_EXL3_CB_LOP3(x1);
        half2 xu0 = *reinterpret_cast<const half2*>(&x0);
        half2 xu1 = *reinterpret_cast<const half2*>(&x1);
        return __hadd2(__lows2half2(xu0, xu1), __highs2half2(xu0, xu1));
    } else {
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
        const uint32_t acc = 0x6400u;
        uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
        uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
        uint32_t pk = __byte_perm(sum0, sum1, 0x5410u);
        half2 h01 = *reinterpret_cast<const half2*>(&pk);
        uint32_t k_inv_u = 0x1eee1eeeu;
        uint32_t k_bias_u = 0xc931c931u;
        return __hfma2(h01, *reinterpret_cast<const half2*>(&k_inv_u), *reinterpret_cast<const half2*>(&k_bias_u));
    }
}

template <int bits, int cb>
__device__ __forceinline__ void es_dq4(const uint32_t* ptr, int t_offset, half2 frag[2]) {
    constexpr int words = bits * 256 / 32;
    int b0 = (t_offset + 257) * bits - 16;
    int b2 = b0 + 3 * bits + 16;
    int i0 = b0 >> 5;
    int i2 = (b2 - 1) >> 5;
    int s2 = (-b2) & 31;

    uint32_t a = ptr[es_dq_wrap_idx<words>(i0)];
    uint32_t b = ptr[es_dq_wrap_idx<words>(i2)];
    uint32_t w3 = __funnelshift_r(b, a, s2)       & 0xffffu;
    uint32_t w2 = es_fshift(b, a, s2 + bits)      & 0xffffu;
    uint32_t w1 = es_fshift(b, a, s2 + bits * 2)  & 0xffffu;
    uint32_t w0 = es_fshift(b, a, s2 + bits * 3)  & 0xffffu;
    frag[0] = es_decode_3inst_2<cb>(w0, w1);
    frag[1] = es_decode_3inst_2<cb>(w2, w3);
}

template <int bits, int cb>
__device__ __forceinline__ void es_dq_dispatch(const uint32_t* ptr, int idx, half2 frag0[2], half2 frag1[2]) {
    if constexpr (bits == 1) {
        uint32_t i1 = idx >> 5;
        uint32_t i0 = (i1 + 7) & 7;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = __funnelshift_r(b, a, (~idx) & 24);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 1); ES_BFE16_IMM(w5, b, 2); ES_BFE16_IMM(w4, b, 3);
        ES_BFE16_IMM(w3, b, 4); ES_BFE16_IMM(w2, b, 5); ES_BFE16_IMM(w1, b, 6); ES_BFE16_IMM(w0, b, 7);
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 2) {
        uint32_t i1 = idx >> 4;
        uint32_t i0 = (i1 + 15) & 15;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = __funnelshift_r(b, a, ((~idx) & 8) << 1);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 2);  ES_BFE16_IMM(w5, b, 4);  ES_BFE16_IMM(w4, b, 6);
        ES_BFE16_IMM(w3, b, 8);  ES_BFE16_IMM(w2, b, 10); ES_BFE16_IMM(w1, b, 12); ES_BFE16_IMM(w0, b, 14);
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 3) {
        constexpr int words = 24;
        int b1 = (idx + 257) * 3;
        int b0 = b1 - 16;
        int b2 = b1 + 21;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        int s2 = (-b2) & 31;
        uint32_t a = ptr[es_dq_wrap_idx<words>(i0)];
        uint32_t b = ptr[es_dq_wrap_idx<words>(i2)];
        uint32_t w7 = __funnelshift_r(b, a, s2);
        uint32_t w6 = w7 >> 3;
        uint32_t w5 = w6 >> 3;
        uint32_t w4 = w5 >> 3;
        uint32_t w3 = es_fshift(b, a, s2 + 12);
        uint32_t w2 = w3 >> 3;
        uint32_t w1 = w2 >> 3;
        uint32_t w0 = w1 >> 3;
        frag0[0] = es_decode_3inst_2<cb>(w0 & 0xffffu, w1 & 0xffffu);
        frag0[1] = es_decode_3inst_2<cb>(w2 & 0xffffu, w3 & 0xffffu);
        frag1[0] = es_decode_3inst_2<cb>(w4 & 0xffffu, w5 & 0xffffu);
        frag1[1] = es_decode_3inst_2<cb>(w6 & 0xffffu, w7 & 0xffffu);
    } else if constexpr (bits == 4) {
        uint32_t i1 = idx >> 3;
        uint32_t i0 = (i1 + 31) & 31;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
        ES_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 4); ES_BFE16_IMM(w5, b, 8); ES_BFE16_IMM(w4, b, 12); ES_BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        ES_BFE16_IMM(w1, s, 4); ES_BFE16_IMM(w0, s, 8);
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 5 || bits == 6) {
        es_dq4<bits, cb>(ptr, idx, frag0);
        es_dq4<bits, cb>(ptr, idx + 4, frag1);
    } else if constexpr (bits == 7) {
        int lane = idx >> 3;
        int i0 = (56 * lane + 1783) >> 5;
        int idx0 = i0 >= 56 ? i0 - 56 : i0;
        int idx1 = idx0 == 55 ? 0 : idx0 + 1;
        int idx2 = idx1 == 55 ? 0 : idx1 + 1;
        uint32_t u0 = ptr[idx0], u1 = ptr[idx1], u2 = ptr[idx2];
        int sh = ((lane + 1) & 3) << 3;
        uint32_t lo  = __funnelshift_r(u2, u1, sh);
        uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t hi  = u0 >> sh;
        uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
        ES_FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        ES_BFE16_IMM(w6, lo, 7); ES_BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        ES_BFE16_IMM(w3, m0, 7); ES_BFE16_IMM(w2, m0, 14);
        ES_BFE16_IMM(w1, mid, 10);
        ES_FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else {  // bits == 8
        int lane = idx >> 3;
        uint32_t u0 = ptr[(2 * lane + 63) & 63];
        uint32_t u1 = ptr[(2 * lane) & 63];
        uint32_t u2 = ptr[(2 * lane + 1) & 63];
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = u2 & 0xffffu;
        ES_BFE16_IMM(w6, u2, 8); ES_BFE16_IMM(w5, u2, 16);
        ES_FSHF_IMM(w4, u2, u1, 24); w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        ES_BFE16_IMM(w2, u1, 8); ES_BFE16_IMM(w1, u1, 16);
        ES_FSHF_IMM(w0, u1, u0, 24); w0 &= 0xffffu;
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    }
}

template <int bits, int cb>
__global__ __launch_bounds__(128)
void exl3_trellis_matmul_kernel(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    half* __restrict__ Y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int WK = 4;
    constexpr int TILE_U32 = 8 * bits;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int nt = blockIdx.x;
    int row_base = blockIdx.y * 16;
    int ktiles = k_dim >> 4;
    int ntiles = n_dim >> 4;

    __shared__ uint32_t sh_tile[WK][64];
    __shared__ float sh_red[WK][16][16];

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const half2* A2 = reinterpret_cast<const half2*>(A);
    const int k_half2 = k_dim >> 1;
    const int gr0 = row_base + (lane_id >> 2);
    const int gr1 = gr0 + 8;
    const bool valid_r0 = (gr0 < rows);
    const bool valid_r1 = (gr1 < rows);
    const half2 hzero = __half2half2(__ushort_as_half(0));
    const int k_lane = lane_id & 3;

    for (int kt = warp_id; kt < ktiles; kt += WK) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * TILE_U32;
        if constexpr (TILE_U32 <= 32) {
            if (lane_id < TILE_U32) {
                sh_tile[warp_id][lane_id] = __ldcs(tp + lane_id);
            }
        } else {
            sh_tile[warp_id][lane_id] = __ldcs(tp + lane_id);
            if (lane_id + 32 < TILE_U32) {
                sh_tile[warp_id][lane_id + 32] = __ldcs(tp + lane_id + 32);
            }
        }
        __syncwarp();

        const size_t a_off0 = (size_t)gr0 * k_half2 + kt * 8 + k_lane;
        const size_t a_off1 = (size_t)gr1 * k_half2 + kt * 8 + k_lane;
        half2 a0 = valid_r0 ? A2[a_off0]     : hzero;
        half2 a1 = valid_r1 ? A2[a_off1]     : hzero;
        half2 a2 = valid_r0 ? A2[a_off0 + 4] : hzero;
        half2 a3 = valid_r1 ? A2[a_off1 + 4] : hzero;
        uint32_t a_reg0 = *reinterpret_cast<const uint32_t*>(&a0);
        uint32_t a_reg1 = *reinterpret_cast<const uint32_t*>(&a1);
        uint32_t a_reg2 = *reinterpret_cast<const uint32_t*>(&a2);
        uint32_t a_reg3 = *reinterpret_cast<const uint32_t*>(&a3);

        half2 f0[2], f1[2];
        es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane_id << 3, f0, f1);
        __syncwarp();

        const uint32_t* b0 = reinterpret_cast<const uint32_t*>(f0);
        const uint32_t* b1 = reinterpret_cast<const uint32_t*>(f1);

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
            : "r"(a_reg0), "r"(a_reg1), "r"(a_reg2), "r"(a_reg3),
              "r"(b0[0]), "r"(b0[1])
        );
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
            : "r"(a_reg0), "r"(a_reg1), "r"(a_reg2), "r"(a_reg3),
              "r"(b1[0]), "r"(b1[1])
        );
    }

    int lr0 = lane_id >> 2;
    int lr1 = lr0 + 8;
    int lc0 = (lane_id & 3) * 2;
    if (row_base + lr0 < rows) {
        sh_red[warp_id][lr0][lc0 + 0] = c0[0];
        sh_red[warp_id][lr0][lc0 + 1] = c0[1];
        sh_red[warp_id][lr0][lc0 + 8] = c1[0];
        sh_red[warp_id][lr0][lc0 + 9] = c1[1];
    }
    if (row_base + lr1 < rows) {
        sh_red[warp_id][lr1][lc0 + 0] = c0[2];
        sh_red[warp_id][lr1][lc0 + 1] = c0[3];
        sh_red[warp_id][lr1][lc0 + 8] = c1[2];
        sh_red[warp_id][lr1][lc0 + 9] = c1[3];
    }
    __syncthreads();

    int valid_rows = rows - row_base;
    if (valid_rows > 16) valid_rows = 16;
    int total_out = valid_rows * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += WK * 32) {
        int r = idx >> 4;
        int c = idx & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            sum += sh_red[w][r][c];
        }
        Y[(size_t)(row_base + r) * n_dim + nt * 16 + c] = __float2half_rn(sum);
    }
}

template <int bits, int cb>
__device__ __forceinline__ void es_dq_shfl(const uint32_t w_lo, int lane, half2 f0[2], half2 f1[2]) {
    if constexpr (bits == 1) {
        uint32_t i1 = lane >> 2;
        uint32_t i0 = (i1 + 7) & 7;
        uint32_t a = __shfl_sync(0xffffffffu, w_lo, i0);
        uint32_t b = __shfl_sync(0xffffffffu, w_lo, i1);
        int idx = lane << 3;
        b = __funnelshift_r(b, a, (~idx) & 24);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 1); ES_BFE16_IMM(w5, b, 2); ES_BFE16_IMM(w4, b, 3);
        ES_BFE16_IMM(w3, b, 4); ES_BFE16_IMM(w2, b, 5); ES_BFE16_IMM(w1, b, 6); ES_BFE16_IMM(w0, b, 7);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 2) {
        uint32_t i1 = lane >> 1;
        uint32_t i0 = (i1 + 15) & 15;
        uint32_t a = __shfl_sync(0xffffffffu, w_lo, i0);
        uint32_t b = __shfl_sync(0xffffffffu, w_lo, i1);
        int idx = lane << 3;
        b = __funnelshift_r(b, a, ((~idx) & 8) << 1);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 2);  ES_BFE16_IMM(w5, b, 4);  ES_BFE16_IMM(w4, b, 6);
        ES_BFE16_IMM(w3, b, 8);  ES_BFE16_IMM(w2, b, 10); ES_BFE16_IMM(w1, b, 12); ES_BFE16_IMM(w0, b, 14);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 3) {
        int idx = lane << 3;
        int b1 = (idx + 257) * 3;
        int b2 = b1 + 21;
        int i0 = ((b1 - 16) >> 5) % 24;
        int i2 = ((b2 - 1) >> 5) % 24;
        int s2 = (-b2) & 31;
        uint32_t a = __shfl_sync(0xffffffffu, w_lo, i0);
        uint32_t b = __shfl_sync(0xffffffffu, w_lo, i2);
        uint32_t w7 = __funnelshift_r(b, a, s2);
        uint32_t w6 = w7 >> 3, w5 = w6 >> 3, w4 = w5 >> 3;
        uint32_t w3 = es_fshift(b, a, s2 + 12);
        uint32_t w2 = w3 >> 3, w1 = w2 >> 3, w0 = w1 >> 3;
        f0[0] = es_decode_3inst_2<cb>(w0 & 0xffffu, w1 & 0xffffu);
        f0[1] = es_decode_3inst_2<cb>(w2 & 0xffffu, w3 & 0xffffu);
        f1[0] = es_decode_3inst_2<cb>(w4 & 0xffffu, w5 & 0xffffu);
        f1[1] = es_decode_3inst_2<cb>(w6 & 0xffffu, w7 & 0xffffu);
    } else {  // bits == 4
        uint32_t b = w_lo;
        uint32_t a = __shfl_sync(0xffffffffu, b, (lane + 31) & 31);
        uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
        ES_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 4); ES_BFE16_IMM(w5, b, 8); ES_BFE16_IMM(w4, b, 12); ES_BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        ES_BFE16_IMM(w1, s, 4); ES_BFE16_IMM(w0, s, 8);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    }
}

// Fast warp-cooperative decode kernel for rows <= 4:
// Fuses input suh + FWHT-128 in shared memory per 1024-elem K-chunk (eliminating work_x launch),
// decodes trellis weights in-warp via register shuffles (bits <= 4) without MMA m16n8k16 waste,
// and reduces directly across the 4 K-lanes per output column.
// FP32ACC selects the accumulation domain: false (legacy bands rows<=1/<=4)
// packs per-thread partials into half2 HFMA2 chains flushed to fp32 every PF
// tiles; true keeps full-precision fp32 FFMA chains, matching the fp32
// accumulation domain of the tensor-core path so near-tie argmax outcomes on
// knife-edge prompts agree with it (the half2 packing otherwise re-rounds
// partial sums and can flip such an argmax on its own).
template <int bits, int cb, int WK, int ROWS, int PF = 4, bool FP32ACC = false>
__global__ __launch_bounds__(WK * 32)
void exl3_gemv_fast_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    half* __restrict__ Y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim)
{
    constexpr int TILE_U32 = 8 * bits;
    constexpr int CHUNK_K = 1024;
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x;
    const int ntiles = n_dim >> 4;
    const int kl = lane & 3;

    __shared__ half2 sh_x[ROWS][CHUNK_K / 2];
    __shared__ float sh_red[WK][ROWS][16];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 4 ? WK : 1][bits > 4 ? 64 : 1];

    float acc0[ROWS] = {};
    float acc1[ROWS] = {};

    for (int k0 = 0; k0 < k_dim; k0 += CHUNK_K) {
        int chunk_len = k_dim - k0;
        if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

        if (suh) {
            int num_h128 = chunk_len >> 7;
            for (int idx = warp; idx < rows * num_h128; idx += WK) {
                int r = idx / num_h128;
                int hb = idx % num_h128;
                int koff = k0 + hb * 128;
                es_half4 v = ((const es_half4*)(X + (size_t)r * k_dim + koff))[lane];
                es_half4 s = ((const es_half4*)(suh + koff))[lane];
                v.x = __hmul2(v.x, s.x);
                v.y = __hmul2(v.y, s.y);
                float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
                float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
                float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                ((es_half4*)(&sh_x[r][hb * 64]))[lane] = v;
            }
        } else {
            int chunk_h2 = chunk_len >> 1;
            const half2* x2 = reinterpret_cast<const half2*>(X + k0);
            int k_h2_stride = k_dim >> 1;
            for (int idx = threadIdx.x; idx < rows * chunk_h2; idx += WK * 32) {
                int r = idx / chunk_h2;
                int c = idx % chunk_h2;
                sh_x[r][c] = x2[(size_t)r * k_h2_stride + c];
            }
        }
        __syncthreads();

        const int kt_base = k0 >> 4;
        const int chunk_kt = chunk_len >> 4;
        const int my_kt = (chunk_kt - warp + WK - 1) / WK;
        const size_t slice_stride = (size_t)ntiles * TILE_U32;
        const uint32_t* bp = B32 + ((size_t)(kt_base + warp) * ntiles + nt) * TILE_U32 + lane;

        if constexpr (bits <= 4) {
            auto ld_b = [&](int step) -> uint32_t {
                if constexpr (TILE_U32 < 32) {
                    return lane < TILE_U32 ? __ldcs(bp + (size_t)step * WK * slice_stride) : 0u;
                } else {
                    return __ldcs(bp + (size_t)step * WK * slice_stride);
                }
            };
            uint32_t pf[PF];
            #pragma unroll
            for (int d = 0; d < PF; ++d) {
                if (d < my_kt) pf[d] = ld_b(d);
            }
            const half2 hzero = __half2half2(__ushort_as_half(0));
            [[maybe_unused]] half2 hacc0[ROWS], hacc1[ROWS];
            if constexpr (!FP32ACC) {
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    hacc0[r] = hzero;
                    hacc1[r] = hzero;
                }
            }
            for (int ib = 0; ib < my_kt; ib += PF) {
                #pragma unroll
                for (int d = 0; d < PF; ++d) {
                    int i = ib + d;
                    if (i >= my_kt) break;
                    uint32_t wl = pf[d];
                    if (i + PF < my_kt) pf[d] = ld_b(i + PF);
                    int tk = warp + i * WK;
                    half2 f0[2], f1[2];
                    es_dq_shfl<bits, cb>(wl, lane, f0, f1);
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        if (ROWS == 1 || r < rows) {
                            half2 a0 = sh_x[r][tk * 8 + kl];
                            half2 a1 = sh_x[r][tk * 8 + kl + 4];
                            if constexpr (FP32ACC) {
                                // Identical fixed-order fp32 FFMA chains as the
                                // bits > 4 path; no packed-fp16 partials.
                                float2 a0f = __half22float2(a0), a1f = __half22float2(a1);
                                float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                                float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                                acc0[r] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[r]))));
                                acc1[r] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[r]))));
                            } else {
                                hacc0[r] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[r]));
                                hacc1[r] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[r]));
                            }
                        }
                    }
                }
                if constexpr (!FP32ACC) {
                    #pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        if (ROWS == 1 || r < rows) {
                            float2 fz0 = __half22float2(hacc0[r]);
                            float2 fz1 = __half22float2(hacc1[r]);
                            acc0[r] += fz0.x + fz0.y;
                            acc1[r] += fz1.x + fz1.y;
                            hacc0[r] = hzero;
                            hacc1[r] = hzero;
                        }
                    }
                }
            }
        } else {
            for (int i = 0; i < my_kt; ++i) {
                const uint32_t* tp = bp + (size_t)i * WK * slice_stride - lane;
                sh_tile[warp][lane] = __ldcs(tp + lane);
                if (lane + 32 < TILE_U32) {
                    sh_tile[warp][lane + 32] = __ldcs(tp + lane + 32);
                }
                __syncwarp();
                half2 f0[2], f1[2];
                es_dq_dispatch<bits, cb>(sh_tile[warp], lane << 3, f0, f1);
                __syncwarp();
                int tk = warp + i * WK;
                #pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    if (ROWS == 1 || r < rows) {
                        half2 a0 = sh_x[r][tk * 8 + kl];
                        half2 a1 = sh_x[r][tk * 8 + kl + 4];
                        float2 a0f = __half22float2(a0), a1f = __half22float2(a1);
                        float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                        float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                        acc0[r] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[r]))));
                        acc1[r] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[r]))));
                    }
                }
            }
        }
        if (k0 + CHUNK_K < k_dim) __syncthreads();
    }

    const int col_in_tile = lane >> 2;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (ROWS == 1 || r < rows) {
            float s0 = acc0[r], s1 = acc1[r];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if (kl == 0) {
                sh_red[warp][r][col_in_tile] = s0;
                sh_red[warp][r][col_in_tile + 8] = s1;
            }
        }
    }
    __syncthreads();

    const int total_out = rows * 16;
    for (int idx = threadIdx.x; idx < total_out; idx += WK * 32) {
        int r = idx >> 4;
        int c = idx & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            sum += sh_red[w][r][c];
        }
        Y[(size_t)r * n_dim + nt * 16 + c] = __float2half_rn(sum);
    }
}

template <int bits, int WK, int ROWS, bool FP32ACC = false>
static cudaError_t launch_exl3_fast_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb)
{
    switch (cb) {
        case 0:
            exl3_gemv_fast_kernel<bits, 0, WK, ROWS, 4, FP32ACC><<<grid, block, 0, stream>>>(X, B32, suh, Y, rows, k_dim, n_dim);
            return cudaGetLastError();
        case 1:
            exl3_gemv_fast_kernel<bits, 1, WK, ROWS, 4, FP32ACC><<<grid, block, 0, stream>>>(X, B32, suh, Y, rows, k_dim, n_dim);
            return cudaGetLastError();
        case 2:
            exl3_gemv_fast_kernel<bits, 2, WK, ROWS, 4, FP32ACC><<<grid, block, 0, stream>>>(X, B32, suh, Y, rows, k_dim, n_dim);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

template <int WK, int ROWS, bool FP32ACC = false>
static cudaError_t launch_exl3_fast_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb)
{
    switch (bits) {
        case 1: return launch_exl3_fast_cb<1, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb);
        case 2: return launch_exl3_fast_cb<2, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb);
        case 3: return launch_exl3_fast_cb<3, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb);
        case 4: return launch_exl3_fast_cb<4, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb);
        case 5: return launch_exl3_fast_cb<5, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb);
        case 6: return launch_exl3_fast_cb<6, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb);
        case 7: return launch_exl3_fast_cb<7, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb);
        case 8: return launch_exl3_fast_cb<8, WK, ROWS, FP32ACC>(grid, block, stream, X, B32, suh, Y, rows, k_dim, n_dim, cb);
        default: return cudaErrorInvalidValue;
    }
}

template <int bits>
static cudaError_t launch_exl3_trellis_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb)
{
    switch (cb) {
        case 0:
            exl3_trellis_matmul_kernel<bits, 0><<<grid, block, 0, stream>>>(A, B32, Y, rows, k_dim, n_dim);
            return cudaGetLastError();
        case 1:
            exl3_trellis_matmul_kernel<bits, 1><<<grid, block, 0, stream>>>(A, B32, Y, rows, k_dim, n_dim);
            return cudaGetLastError();
        case 2:
            exl3_trellis_matmul_kernel<bits, 2><<<grid, block, 0, stream>>>(A, B32, Y, rows, k_dim, n_dim);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

__device__ __forceinline__ void moe_load_had_chunk(
    const half* __restrict__ src,
    const half* __restrict__ suh,
    half2* sh_dst,
    int32_t k0,
    int32_t chunk_len,
    int32_t warp_idx,
    int32_t num_warps,
    int32_t lane)
{
    constexpr float r_scale = 0.088388347648f;
    if (suh) {
        int num_h128 = chunk_len >> 7;
        for (int hb = warp_idx; hb < num_h128; hb += num_warps) {
            int koff = k0 + hb * 128;
            es_half4 v = ((const es_half4*)(src + koff))[lane];
            es_half4 s = ((const es_half4*)(suh + koff))[lane];
            v.x = __hmul2(v.x, s.x);
            v.y = __hmul2(v.y, s.y);
            float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
            float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
            float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
            v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
            ((es_half4*)(sh_dst + hb * 64))[lane] = v;
        }
    } else {
        int chunk_h2 = chunk_len >> 1;
        const half2* s2 = reinterpret_cast<const half2*>(src + k0);
        int tid_in_grp = warp_idx * 32 + lane;
        int grp_threads = num_warps * 32;
        for (int c = tid_in_grp; c < chunk_h2; c += grp_threads) {
            sh_dst[c] = s2[c];
        }
    }
}

template <int bits, int cb>
__device__ __forceinline__ void moe_decode_tile(
    const uint32_t* __restrict__ tp,
    uint32_t* sh_tile_warp,
    int lane,
    half2 f0[2],
    half2 f1[2])
{
    constexpr int TILE_U32 = 8 * bits;
    if constexpr (bits <= 4) {
        uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
        es_dq_shfl<bits, cb>(wl, lane, f0, f1);
    } else {
        sh_tile_warp[lane] = __ldcs(tp + lane);
        if (lane + 32 < TILE_U32) {
            sh_tile_warp[lane + 32] = __ldcs(tp + lane + 32);
        }
        __syncwarp();
        es_dq_dispatch<bits, cb>(sh_tile_warp, lane << 3, f0, f1);
        __syncwarp();
    }
}

__device__ __forceinline__ void moe_finalize_svh_warp(
    const float sh_red[8][128],
    const half* __restrict__ svh,
    int32_t n0,
    int32_t lane,
    float out_vals[4])
{
    constexpr float r_scale = 0.088388347648f;
    int c = lane * 4;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        v0 += sh_red[w][c + 0];
        v1 += sh_red[w][c + 1];
        v2 += sh_red[w][c + 2];
        v3 += sh_red[w][c + 3];
    }
    if (svh) {
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        es_half4 outv;
        outv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        outv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
        es_half4 sc = ((const es_half4*)(svh + n0))[lane];
        outv.x = __hmul2(outv.x, sc.x);
        outv.y = __hmul2(outv.y, sc.y);
        v0 = __half2float(__low2half(outv.x));
        v1 = __half2float(__high2half(outv.x));
        v2 = __half2float(__low2half(outv.y));
        v3 = __half2float(__high2half(outv.y));
    }
    out_vals[0] = v0;
    out_vals[1] = v1;
    out_vals[2] = v2;
    out_vals[3] = v3;
}

template <int bits, int cb>
__global__ __launch_bounds__(256)
void moe_exl3_gate_up_swiglu_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_gate_trellis,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_trellis,
    const void* const* __restrict__ d_up_suh,
    const void* const* __restrict__ d_up_svh,
    half* __restrict__ act_buf,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k)
{
    constexpr int WK = 8;
    constexpr int WNT = 8;
    constexpr int CHUNK_K = 512;
    constexpr int TILE_U32 = 8 * bits;

    int r = (int)blockIdx.z;
    int k = (int)blockIdx.y;
    int nb = (int)blockIdx.x;
    int32_t eid = d_expert_ids[(int64_t)r * top_k + k];
    float rw = d_weights[(int64_t)r * top_k + k];
    if (eid < 0 || rw == 0.0f) return;

    const uint32_t* g_trellis = (const uint32_t*)d_gate_trellis[eid];
    const half* g_suh = d_gate_suh ? (const half*)d_gate_suh[eid] : nullptr;
    const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
    const uint32_t* u_trellis = (const uint32_t*)d_up_trellis[eid];
    const half* u_suh = d_up_suh ? (const half*)d_up_suh[eid] : nullptr;
    const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kl = lane & 3;
    int n0 = nb * 128;
    int nt_base = nb * WNT;
    int ntiles = inter_dim >> 4;
    const half* x_row = hidden_f16 + (int64_t)r * hidden_dim;

    __shared__ half2 sh_xg[CHUNK_K / 2];
    __shared__ half2 sh_xu[CHUNK_K / 2];
    __shared__ float sh_red_g[WK][128];
    __shared__ float sh_red_u[WK][128];
    [[maybe_unused]] __shared__ uint32_t sh_tile_g[bits > 4 ? WK : 1][bits > 4 ? 64 : 1];
    [[maybe_unused]] __shared__ uint32_t sh_tile_u[bits > 4 ? WK : 1][bits > 4 ? 64 : 1];

    float acc_g0[WNT] = {}, acc_g1[WNT] = {};
    float acc_u0[WNT] = {}, acc_u1[WNT] = {};

    for (int k0 = 0; k0 < hidden_dim; k0 += CHUNK_K) {
        int chunk_len = hidden_dim - k0;
        if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

        if (warp < 4) {
            moe_load_had_chunk(x_row, g_suh, sh_xg, k0, chunk_len, warp, 4, lane);
        } else {
            moe_load_had_chunk(x_row, u_suh, sh_xu, k0, chunk_len, warp - 4, 4, lane);
        }
        __syncthreads();

        int kt_base = k0 >> 4;
        int chunk_kt = chunk_len >> 4;
        for (int tk = warp; tk < chunk_kt; tk += WK) {
            half2 ag0 = sh_xg[tk * 8 + kl], ag1 = sh_xg[tk * 8 + kl + 4];
            half2 au0 = sh_xu[tk * 8 + kl], au1 = sh_xu[tk * 8 + kl + 4];
            float2 ag0f = __half22float2(ag0), ag1f = __half22float2(ag1);
            float2 au0f = __half22float2(au0), au1f = __half22float2(au1);
            int kt = kt_base + tk;

            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                int nt = nt_base + t;
                if (nt >= ntiles) break;
                size_t tile_off = ((size_t)kt * ntiles + nt) * TILE_U32;
                half2 fg0[2], fg1[2], fu0[2], fu1[2];
                moe_decode_tile<bits, cb>(g_trellis + tile_off, sh_tile_g[warp], lane, fg0, fg1);
                moe_decode_tile<bits, cb>(u_trellis + tile_off, sh_tile_u[warp], lane, fu0, fu1);

                float2 wg00 = __half22float2(fg0[0]), wg01 = __half22float2(fg0[1]);
                float2 wg10 = __half22float2(fg1[0]), wg11 = __half22float2(fg1[1]);
                acc_g0[t] = fmaf(ag0f.x, wg00.x, fmaf(ag0f.y, wg00.y, fmaf(ag1f.x, wg01.x, fmaf(ag1f.y, wg01.y, acc_g0[t]))));
                acc_g1[t] = fmaf(ag0f.x, wg10.x, fmaf(ag0f.y, wg10.y, fmaf(ag1f.x, wg11.x, fmaf(ag1f.y, wg11.y, acc_g1[t]))));

                float2 wu00 = __half22float2(fu0[0]), wu01 = __half22float2(fu0[1]);
                float2 wu10 = __half22float2(fu1[0]), wu11 = __half22float2(fu1[1]);
                acc_u0[t] = fmaf(au0f.x, wu00.x, fmaf(au0f.y, wu00.y, fmaf(au1f.x, wu01.x, fmaf(au1f.y, wu01.y, acc_u0[t]))));
                acc_u1[t] = fmaf(au0f.x, wu10.x, fmaf(au0f.y, wu10.y, fmaf(au1f.x, wu11.x, fmaf(au1f.y, wu11.y, acc_u1[t]))));
            }
        }
        if (k0 + CHUNK_K < hidden_dim) __syncthreads();
    }

    int col_in_tile = lane >> 2;
    #pragma unroll
    for (int t = 0; t < WNT; ++t) {
        float sg0 = acc_g0[t], sg1 = acc_g1[t];
        float su0 = acc_u0[t], su1 = acc_u1[t];
        sg0 += __shfl_xor_sync(0xFFFFFFFFu, sg0, 1); sg0 += __shfl_xor_sync(0xFFFFFFFFu, sg0, 2);
        sg1 += __shfl_xor_sync(0xFFFFFFFFu, sg1, 1); sg1 += __shfl_xor_sync(0xFFFFFFFFu, sg1, 2);
        su0 += __shfl_xor_sync(0xFFFFFFFFu, su0, 1); su0 += __shfl_xor_sync(0xFFFFFFFFu, su0, 2);
        su1 += __shfl_xor_sync(0xFFFFFFFFu, su1, 1); su1 += __shfl_xor_sync(0xFFFFFFFFu, su1, 2);
        if (kl == 0) {
            sh_red_g[warp][t * 16 + col_in_tile] = sg0;
            sh_red_g[warp][t * 16 + col_in_tile + 8] = sg1;
            sh_red_u[warp][t * 16 + col_in_tile] = su0;
            sh_red_u[warp][t * 16 + col_in_tile + 8] = su1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float gv[4];
        moe_finalize_svh_warp(sh_red_g, g_svh, n0, lane, gv);
        for (int c = 0; c < 4; ++c) sh_red_g[0][lane * 4 + c] = gv[c];
    } else if (warp == 1) {
        float uv[4];
        moe_finalize_svh_warp(sh_red_u, u_svh, n0, lane, uv);
        for (int c = 0; c < 4; ++c) sh_red_u[0][lane * 4 + c] = uv[c];
    }
    __syncthreads();

    if (threadIdx.x < 128 && n0 + (int)threadIdx.x < inter_dim) {
        float gv = sh_red_g[0][threadIdx.x];
        float uv = sh_red_u[0][threadIdx.x];
        float silu_g = gv / (1.0f + expf(-gv));
        act_buf[((int64_t)r * top_k + k) * inter_dim + n0 + threadIdx.x] = __float2half_rn(silu_g * uv);
    }
}

template <int bits, int cb>
__global__ __launch_bounds__(256)
void moe_exl3_down_accum_kernel(
    const half* __restrict__ act_buf,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_down_trellis,
    const void* const* __restrict__ d_down_suh,
    const void* const* __restrict__ d_down_svh,
    half* __restrict__ out_f16,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k)
{
    constexpr int WK = 8;
    constexpr int WNT = 8;
    constexpr int CHUNK_K = 512;
    constexpr int TILE_U32 = 8 * bits;

    int r = (int)blockIdx.y;
    int nb = (int)blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kl = lane & 3;
    int n0 = nb * 128;
    int nt_base = nb * WNT;
    int ntiles = hidden_dim >> 4;

    __shared__ half2 sh_x[CHUNK_K / 2];
    __shared__ float sh_red[WK][128];
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 4 ? WK : 1][bits > 4 ? 64 : 1];

    if (threadIdx.x < 128) sh_out[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        int32_t eid = d_expert_ids[(int64_t)r * top_k + k];
        float rw = d_weights[(int64_t)r * top_k + k];
        if (eid < 0 || rw == 0.0f) continue;

        const uint32_t* d_trellis = (const uint32_t*)d_down_trellis[eid];
        const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;
        const half* d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;
        const half* a_row = act_buf + ((int64_t)r * top_k + k) * inter_dim;

        float acc0[WNT] = {}, acc1[WNT] = {};

        for (int k0 = 0; k0 < inter_dim; k0 += CHUNK_K) {
            int chunk_len = inter_dim - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

            moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
            __syncthreads();

            int kt_base = k0 >> 4;
            int chunk_kt = chunk_len >> 4;
            for (int tk = warp; tk < chunk_kt; tk += WK) {
                half2 a0 = sh_x[tk * 8 + kl], a1 = sh_x[tk * 8 + kl + 4];
                float2 a0f = __half22float2(a0), a1f = __half22float2(a1);
                int kt = kt_base + tk;

                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    int nt = nt_base + t;
                    if (nt >= ntiles) break;
                    size_t tile_off = ((size_t)kt * ntiles + nt) * TILE_U32;
                    half2 f0[2], f1[2];
                    moe_decode_tile<bits, cb>(d_trellis + tile_off, sh_tile[warp], lane, f0, f1);

                    float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                    float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                    acc0[t] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[t]))));
                    acc1[t] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[t]))));
                }
            }
            __syncthreads();
        }

        int col_in_tile = lane >> 2;
        #pragma unroll
        for (int t = 0; t < WNT; ++t) {
            float s0 = acc0[t], s1 = acc1[t];
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
            if (kl == 0) {
                sh_red[warp][t * 16 + col_in_tile] = s0;
                sh_red[warp][t * 16 + col_in_tile + 8] = s1;
            }
        }
        __syncthreads();

        if (warp == 0) {
            float dv[4];
            moe_finalize_svh_warp(sh_red, d_svh, n0, lane, dv);
            for (int c = 0; c < 4; ++c) {
                sh_out[lane * 4 + c] = fmaf(rw, dv[c], sh_out[lane * 4 + c]);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < 128 && n0 + (int)threadIdx.x < hidden_dim) {
        out_f16[(int64_t)r * hidden_dim + n0 + threadIdx.x] = __float2half_rn(sh_out[threadIdx.x]);
    }
}

template <int bits, int cb>
static cudaError_t launch_moe_exl3_kernels(
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* act_buf, half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k)
{
    dim3 gu_grid((unsigned)((inter_dim + 127) / 128), (unsigned)top_k, (unsigned)rows);
    moe_exl3_gate_up_swiglu_kernel<bits, cb><<<gu_grid, 256, 0, stream>>>(
        hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, hidden_dim, inter_dim, top_k);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    dim3 dn_grid((unsigned)((hidden_dim + 127) / 128), (unsigned)rows, 1);
    moe_exl3_down_accum_kernel<bits, cb><<<dn_grid, 256, 0, stream>>>(
        act_buf, d_expert_ids, d_weights,
        d_down_trellis, d_down_suh, d_down_svh,
        out_f16, hidden_dim, inter_dim, top_k);
    return cudaGetLastError();
}

template <int bits>
static cudaError_t launch_moe_exl3_cb(
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* act_buf, half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k, int32_t cb)
{
    switch (cb) {
        case 0: return launch_moe_exl3_kernels<bits, 0>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, act_buf, out_f16, rows, hidden_dim, inter_dim, top_k);
        case 1: return launch_moe_exl3_kernels<bits, 1>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, act_buf, out_f16, rows, hidden_dim, inter_dim, top_k);
        case 2: return launch_moe_exl3_kernels<bits, 2>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, act_buf, out_f16, rows, hidden_dim, inter_dim, top_k);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" {

es_status_t es_gemv_nvfp4(
    const void* x, const void* w_packed, const void* w_scales_e4m3,
    float global_scale, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    es_stream_t stream)
{
    if (!x || !w_packed || !w_scales_e4m3 || !y || k_dim <= 0 || n_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((n_dim + 7) / 8), (unsigned)rows, 1);
    gemv_nvfp4_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const uint8_t*)w_packed, (const __nv_fp8_e4m3*)w_scales_e4m3,
        global_scale, (half*)y, k_dim, n_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gemv_exl3(
    const void* x, const void* w_packed, const void* scales, void* y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream)
{
    if (!x || !w_packed || !y || k_dim <= 0 || n_dim <= 0 || bits_per_weight <= 0 || bits_per_weight > 16) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((n_dim + 7) / 8), (unsigned)rows, 1);
    gemv_exl3_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const uint32_t*)w_packed, (const half*)scales,
        (half*)y, k_dim, n_dim, bits_per_weight, codebook_id);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gemv_exl3_had(
    const void* x, const void* trellis, const void* suh, const void* svh,
    void* work_x, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream)
{
    if (!x || !trellis || !y || k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 15) != 0 || (n_dim & 15) != 0 ||
        bits_per_weight < 1 || bits_per_weight > 8 ||
        codebook_id < 0 || codebook_id > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (suh && ((k_dim & 127) != 0 || !work_x)) {
        return ES_ERR_INVALID_ARG;
    }
    if (svh && (n_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    constexpr float r_scale = 0.088388347648f;  // 1 / sqrt(128)

    // Architecture-stable accumulation band. The tensor-core path
    // (exl3_trellis_matmul_kernel) accumulates with
    // mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, whose internal fp32
    // summation order PTX leaves unspecified; sm_89 and sm_120 disagree by
    // ~1 ulp per matmul, which amplifies over the full stack (~2 orders of
    // magnitude) and flips knife-edge bf16-logit argmaxes (pt=5 prompts) on
    // one architecture only. exl3_gemv_fast_kernel uses fixed-order
    // FFMA/HFMA2 chains with warp-shuffle reductions and is bit-identical
    // across architectures (proven on the rows<=4 band), so we extend it
    // through the decode/spec widths up to MAX_DET_ROWS and reserve the
    // tensor-core path for large prefills, where throughput dominates and
    // near-tie argmaxes are rare (precedent: exllamav3 det_gemm.cuh).
    // Safety: the kernel sizes its shared row buffers by the template ROWS
    // and guards every row access with the runtime `r < rows`, so a row
    // count must never exceed the instantiated ROWS (5..8 -> ROWS=8).
    constexpr int32_t MAX_DET_ROWS = 8;
    if (rows <= MAX_DET_ROWS) {
        int32_t ntiles = n_dim >> 4;
        dim3 fast_grid((unsigned)ntiles, 1, 1);
        cudaError_t err = cudaSuccess;
        // VARIANT B-lite: every det-band row count goes through the SAME
        // ROWS=8 FP32ACC instantiation, so row r's output is bitwise
        // independent of the batch width (cross-shape stability for the
        // whole decode/spec range, which the server-side verify==greedy
        // property needs). Legacy rows<=1/<=4 fp16-partial instantiations
        // are intentionally not dispatched here.
        if (ntiles < 64) {
            err = launch_exl3_fast_bits<16, 8, true>(
                fast_grid, dim3(512, 1, 1), cu_stream,
                (const half*)x, (const uint32_t*)trellis, (const half*)suh, (half*)y,
                rows, k_dim, n_dim, bits_per_weight, codebook_id);
        } else {
            err = launch_exl3_fast_bits<8, 8, true>(
                fast_grid, dim3(256, 1, 1), cu_stream,
                (const half*)x, (const uint32_t*)trellis, (const half*)suh, (half*)y,
                rows, k_dim, n_dim, bits_per_weight, codebook_id);
        }
        if (err != cudaSuccess) return ES_ERR_CUDA;

        if (svh) {
            dim3 had_out_grid((unsigned)rows, (unsigned)(n_dim / 128), 1);
            exl3_had_128_kernel<false, true><<<had_out_grid, 32, 0, cu_stream>>>(
                (const half*)y, (half*)y, (const half*)svh, r_scale);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        }
        return ES_OK;
    }

    const half* x_mat = (const half*)x;
    if (suh) {
        dim3 had_grid((unsigned)rows, (unsigned)(k_dim / 128), 1);
        exl3_had_128_kernel<true, false><<<had_grid, 32, 0, cu_stream>>>(
            (const half*)x, (half*)work_x, (const half*)suh, r_scale);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        x_mat = (const half*)work_x;
    }

    dim3 mm_grid((unsigned)(n_dim / 16), (unsigned)((rows + 15) / 16), 1);
    dim3 mm_block(128, 1, 1);
    cudaError_t err = cudaSuccess;
    switch (bits_per_weight) {
        case 1: err = launch_exl3_trellis_cb<1>(mm_grid, mm_block, cu_stream, x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id); break;
        case 2: err = launch_exl3_trellis_cb<2>(mm_grid, mm_block, cu_stream, x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id); break;
        case 3: err = launch_exl3_trellis_cb<3>(mm_grid, mm_block, cu_stream, x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id); break;
        case 4: err = launch_exl3_trellis_cb<4>(mm_grid, mm_block, cu_stream, x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id); break;
        case 5: err = launch_exl3_trellis_cb<5>(mm_grid, mm_block, cu_stream, x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id); break;
        case 6: err = launch_exl3_trellis_cb<6>(mm_grid, mm_block, cu_stream, x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id); break;
        case 7: err = launch_exl3_trellis_cb<7>(mm_grid, mm_block, cu_stream, x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id); break;
        case 8: err = launch_exl3_trellis_cb<8>(mm_grid, mm_block, cu_stream, x_mat, (const uint32_t*)trellis, (half*)y, rows, k_dim, n_dim, codebook_id); break;
        default: return ES_ERR_INVALID_ARG;
    }
    if (err != cudaSuccess) return ES_ERR_CUDA;

    if (svh) {
        dim3 had_out_grid((unsigned)rows, (unsigned)(n_dim / 128), 1);
        exl3_had_128_kernel<false, true><<<had_out_grid, 32, 0, cu_stream>>>(
            (const half*)y, (half*)y, (const half*)svh, r_scale);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_moe_experts_exl3(
    const void* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh,
    const void* const* d_gate_svh, const void* const* d_up_trellis,
    const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh,
    const void* const* d_down_svh, void* scratch, void* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t bpw, int32_t cb, es_stream_t stream)
{
    if (!hidden_f16 || !d_expert_ids || !d_weights ||
        !d_gate_trellis || !d_up_trellis || !d_down_trellis ||
        !scratch || !out_f16 ||
        hidden_dim <= 0 || inter_dim <= 0 || top_k <= 0 ||
        (hidden_dim & 15) != 0 || (inter_dim & 15) != 0 ||
        bpw < 1 || bpw > 8 || cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if ((d_gate_suh || d_up_suh || d_down_svh) && (hidden_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((d_gate_svh || d_up_svh || d_down_suh) && (inter_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    cudaError_t err = cudaSuccess;
    switch (bpw) {
        case 1: err = launch_moe_exl3_cb<1>(cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k, cb); break;
        case 2: err = launch_moe_exl3_cb<2>(cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k, cb); break;
        case 3: err = launch_moe_exl3_cb<3>(cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k, cb); break;
        case 4: err = launch_moe_exl3_cb<4>(cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k, cb); break;
        case 5: err = launch_moe_exl3_cb<5>(cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k, cb); break;
        case 6: err = launch_moe_exl3_cb<6>(cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k, cb); break;
        case 7: err = launch_moe_exl3_cb<7>(cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k, cb); break;
        case 8: err = launch_moe_exl3_cb<8>(cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k, cb); break;
        default: return ES_ERR_INVALID_ARG;
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

// --- Plain dense 16-bit GEMV: run_linear generic leg (es_gemv_dense) -----------
// y[r,n] = sum_k x[r,k] * w[n,k]; W row-major [out,in]; no scale operands;
// fp32 accumulation. x/y are f16. Staging converts BF16 checkpoints to f16
// bits at upload (gpu_loader.v:351), so device storage is f16 today; dtype==1
// (native bf16 storage) is reserved for R4/EG2 and rejected at runtime until
// a native path exists.
namespace {
__global__ void gemv_dense_f16_kernel(
    const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ y,
    int k_dim, int n_dim)
{
    const int col = blockIdx.x * 8 + threadIdx.y;
    const int row = blockIdx.y;
    if (col >= n_dim) return;
    const half* xr = x + (size_t)row * k_dim;
    const half* wr = w + (size_t)col * k_dim;
    float acc = 0.f;
    if ((k_dim & 7) == 0) {
        const int k_vec = k_dim & ~7;
        // 16 B-aligned lanes: k must stay ≡ 0 (mod 8 elems). Row strides are
        // 16 B multiples, so lane starts at threadIdx.x*8 with warp stride
        // 32*8; full coverage preserved, every uint4 load aligned. (boot #2
        // postmortem: k = threadIdx.x made 28/32 lanes misaligned -> 716.)
        for (int k = threadIdx.x * 8; k < k_vec; k += 32 * 8) {
            const uint4 xv = *reinterpret_cast<const uint4*>(xr + k);
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const half2* xp = reinterpret_cast<const half2*>(&xv);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __half22float2(xp[i]);
                const float2 wf = __half22float2(wp[i]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int k = threadIdx.x; k < k_dim; k += 32) {
            acc = fmaf(__half2float(xr[k]), __half2float(wr[k]), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (threadIdx.x == 0) y[(size_t)row * n_dim + col] = __float2half(acc);
}
}  // namespace

es_status_t es_gemv_dense(
    const void* x, const void* w, void* y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t dtype,
    es_stream_t stream)
{
    if (!x || !w || !y || k_dim <= 0 || n_dim <= 0) return ES_ERR_INVALID_ARG;
    if (dtype == 1) return ES_ERR_UNSUPPORTED;  // native bf16 storage reserved (R4/EG2)
    if (dtype != 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((n_dim + 7) / 8), (unsigned)rows, 1);
    gemv_dense_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const half*)w, (half*)y, k_dim, n_dim);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gemv_dense] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"
