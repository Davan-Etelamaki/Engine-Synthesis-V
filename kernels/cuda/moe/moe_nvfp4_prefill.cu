#include "common/es_nvfp4_4over6.cuh"
#include "moe/moe_common.cuh"
#include <cuda_fp8.h>
#include <mutex>

extern "C" int32_t es_get_prefill_nvfp4_enabled(void);
extern "C" int es_get_nvfp4_4over6_enabled(void);

namespace es_internal {

bool run_cublaslt_nvfp4_matmul(
    const void* a_fp4_bmk,
    const void* a_sf,
    const void* b_fp4_bnk,
    const void* b_sf,
    void* c_f16_bnm,
    int32_t B,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t ldc,
    cudaStream_t stream);

}  // namespace es_internal

namespace {

__device__ __forceinline__ size_t moe_nvfp4_sf_tile4_off(
    int32_t row, int32_t k_tile, int32_t k_sf_tiles)
{
    const size_t r_tile = (size_t)(row >> 7);
    const size_t sub_r = (size_t)((row >> 5) & 3);
    const size_t r32 = (size_t)(row & 31);
    return (r_tile * (size_t)k_sf_tiles + (size_t)k_tile) * 512ULL + r32 * 16ULL + sub_r * 4ULL;
}

// Two-level NVFP4 global scales matching gemv_exl3_nvfp4_prefill.cu (alpha = 1 / (S_W * S_X)).
// Per-token dynamic power-of-two scaling prevents SwiGLU outliers (>336.0) from clipping
// while keeping non-outlier rows at the nominal 1 / MOE_NVFP4_GLOBAL_SCALE_X scale.
constexpr float MOE_NVFP4_GLOBAL_SCALE_W = 256.0f;
constexpr float MOE_NVFP4_GLOBAL_SCALE_X = 8.0f;
constexpr float MOE_NVFP4_NOMINAL_TOKEN_SCALE = 1.0f / MOE_NVFP4_GLOBAL_SCALE_X;

// Single-instruction REDUX warp-max for non-negative IEEE-754 floats (sm_80+).
__device__ __forceinline__ float moe_warp_redux_max_nonneg(float v) {
    uint32_t bits = __float_as_uint(fmaxf(v, 0.0f));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    bits = __reduce_max_sync(0xffffffffu, bits);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(0xffffffffu, bits, off);
        bits = (o > bits) ? o : bits;
    }
#endif
    return __uint_as_float(bits);
}

// Sub-warp 4-lane max for a 16-element micro-block (4 lanes x 4 floats).
// Uses the exact 4-lane sub-warp mask so partial warps (K not a multiple of 128) never deadlock.
__device__ __forceinline__ float moe_group4_max_nonneg(float v) {
    const uint32_t mask = 0xFu << (threadIdx.x & 28);
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
    return v;
}

// Ceiling rounding of non-negative FP32 value to 16-bit BF16-with-3-bit-mantissa (M3BF16).
// Matches FP8-E4M3's 3-bit mantissa so dividing by a power-of-two token scale is bit-exact.
__device__ __forceinline__ uint16_t moe_f32_to_m3bf16_ceil(float val) {
    if (!(val > 0.0f)) return 0u;
    uint32_t bits = __float_as_uint(val);
    if (bits >= 0x7F700000u) return 0x7F70u;
    bits = (bits + 0x000FFFFFu) & 0xFFF00000u;
    return (uint16_t)(bits >> 16);
}

__device__ __forceinline__ float moe_m3bf16_to_f32(uint16_t m3) {
    return __uint_as_float((uint32_t)m3 << 16);
}

// Exact power-of-two per-token scale from row maximum M3BF16 value (448 = 1.75 * 2^8).
__device__ __forceinline__ float moe_m3bf16_to_token_scale(uint16_t max_m3, float min_scale) {
    if (max_m3 == 0u) return min_scale;
    int32_t exp_bits = (int32_t)(max_m3 & 0x7F80u) - 0x0400;
    if ((max_m3 & 0x007Fu) > 0x0060u) {
        exp_bits += 0x0080;
    }
    if (exp_bits < 0x0080) exp_bits = 0x0080;
    if (exp_bits > 0x7F00) exp_bits = 0x7F00;
    float s = __uint_as_float((uint32_t)exp_bits << 16);
    return (s < min_scale) ? min_scale : s;
}

// Ceiling FP8-E4M3FN encoding: guarantees float(enc) >= val for all 0 <= val <= 448.0.
__device__ __forceinline__ uint8_t moe_f32_to_ue4m3_ceil(float val) {
    if (!(val > 0.0f)) return 0u;
    if (val >= 448.0f) return 0x7Eu;
    __nv_fp8_e4m3 enc(val);
    uint8_t u = (uint8_t)(enc.__x & 0x7Fu);
    if (u > 0x7Eu) u = 0x7Eu;
    __nv_fp8_e4m3 chk;
    chk.__x = u;
    if ((float)chk < val && u < 0x7Eu) {
        ++u;
    }
    return u;
}

// Helper: quantize 128 elements held across a warp (4 floats/lane) into NVFP4 + 128x4 swizzled UE4M3 scales
// using ceiling E4M3 scale encoding and an explicit per-row power-of-two token_scale.
__device__ __forceinline__ void moe_warp_quant128_nvfp4_dynamic(
    float o0, float o1, float o2, float o3,
    float token_scale,
    int lane,
    uint8_t* dst_fp4_128,
    uint8_t* dst_sf_batch,
    int32_t row_in_batch,
    int32_t h_blk,
    int32_t k_sf_tiles,
    int use_4over6)
{
    const float inv_token_scale = (token_scale > 0.0f) ? (1.0f / token_scale) : MOE_NVFP4_GLOBAL_SCALE_X;
    uint8_t sf_u8 = 0, q01 = 0, q23 = 0;
    if (use_4over6) {
        es_internal::es_nvfp4_quant4_warp(
            o0, o1, o2, o3, inv_token_scale, 1, sf_u8, q01, q23);
        // Ensure ceiling invariant on the chosen scale so peak elements never clip.
        float amax4 = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        amax4 = moe_group4_max_nonneg(amax4);
        const float need_sf = (amax4 * inv_token_scale) * (1.0f / 6.0f);
        const float cur_sf = es_internal::es_nvfp4_ue4m3_to_f32(sf_u8);
        if (cur_sf < need_sf && sf_u8 < 0x7Eu) {
            sf_u8 = moe_f32_to_ue4m3_ceil(need_sf);
            const float s_ceil = es_internal::es_nvfp4_ue4m3_to_f32(sf_u8);
            const float inv_g = (s_ceil > 0.0f) ? (inv_token_scale / s_ceil) : 0.0f;
            q01 = es_internal::es_nvfp4_quant_e2m1x2(o0 * inv_g, o1 * inv_g);
            q23 = es_internal::es_nvfp4_quant_e2m1x2(o2 * inv_g, o3 * inv_g);
        }
    } else {
        float amax4 = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        amax4 = moe_group4_max_nonneg(amax4);
        const uint16_t m3 = moe_f32_to_m3bf16_ceil(amax4 * (1.0f / 6.0f));
        const float scaled_m3 = moe_m3bf16_to_f32(m3) * inv_token_scale;
        sf_u8 = moe_f32_to_ue4m3_ceil(scaled_m3);
        const float s_ceil = es_internal::es_nvfp4_ue4m3_to_f32(sf_u8);
        const float inv_g = (s_ceil > 0.0f) ? (inv_token_scale / s_ceil) : 0.0f;
        q01 = es_internal::es_nvfp4_quant_e2m1x2(o0 * inv_g, o1 * inv_g);
        q23 = es_internal::es_nvfp4_quant_e2m1x2(o2 * inv_g, o3 * inv_g);
    }

    uint32_t p16 = (uint32_t)q01 | ((uint32_t)q23 << 8);
    uint32_t p32 = p16 | (__shfl_down_sync(0xffffffffu, p16, 1) << 16);
    if ((lane & 1) == 0) {
        reinterpret_cast<uint32_t*>(dst_fp4_128)[lane >> 1] = p32;
    }

    uint32_t sf_w = (uint32_t)sf_u8;
    sf_w |= (__shfl_down_sync(0xffffffffu, sf_w, 4) << 8);
    sf_w |= (__shfl_down_sync(0xffffffffu, sf_w, 8) << 16);
    if (lane == 0 || lane == 16) {
        const int32_t k_tile = h_blk * 2 + (lane >> 4);
        const size_t sf_off = moe_nvfp4_sf_tile4_off(row_in_batch, k_tile, k_sf_tiles);
        *reinterpret_cast<uint32_t*>(dst_sf_batch + sf_off) = sf_w;
    }
}

__device__ __forceinline__ void moe_warp_quant128_nvfp4(
    float o0, float o1, float o2, float o3,
    int lane,
    uint8_t* dst_fp4_128,
    uint8_t* dst_sf_batch,
    int32_t row_in_batch,
    int32_t h_blk,
    int32_t k_sf_tiles,
    int use_4over6)
{
    moe_warp_quant128_nvfp4_dynamic(
        o0, o1, o2, o3, MOE_NVFP4_NOMINAL_TOKEN_SCALE,
        lane, dst_fp4_128, dst_sf_batch, row_in_batch, h_blk, k_sf_tiles, use_4over6);
}

// Single-pass fused Gate (+Up if x_up_fp4 != nullptr) gather + FWHT-128 + NVFP4 quant + swizzled UE4M3 + tail zero-pad.
// Grid: (B * n_pad, (hidden_dim + 511) / 512, 1), block: 128 (4 warps/CTA along hidden_dim).
__global__ __launch_bounds__(128)
void moe_gather_had_padded_nvfp4_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_counts,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_up_suh,
    uint8_t* __restrict__ x_gate_fp4,
    uint8_t* __restrict__ x_gate_sf,
    uint8_t* __restrict__ x_up_fp4,
    uint8_t* __restrict__ x_up_sf,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k,
    int use_4over6)
{
    constexpr float r_scale = 0.088388347648f;
    const int32_t slot = (int32_t)blockIdx.x;
    const int32_t b = slot / n_pad;
    const int32_t r = slot - b * n_pad;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h_blk = (int)blockIdx.y * 4 + warp;
    const int koff = h_blk * 128;
    if (koff >= hidden_dim) return;

    const int32_t k_sf_tiles = hidden_dim >> 6;
    const size_t sf_batch_stride = (size_t)((n_pad + 127) >> 7) * (size_t)k_sf_tiles * 512ULL;
    const size_t fp4_off = (size_t)slot * (size_t)(hidden_dim >> 1) + (size_t)h_blk * 64ULL;
    uint8_t* g_sf_batch = x_gate_sf + (size_t)b * sf_batch_stride;
    uint8_t* u_sf_batch = x_up_sf ? (x_up_sf + (size_t)b * sf_batch_stride) : nullptr;

    if (r >= d_batch_counts[b]) {
        if ((lane & 1) == 0) {
            reinterpret_cast<uint32_t*>(x_gate_fp4 + fp4_off)[lane >> 1] = 0u;
            if (x_up_fp4) {
                reinterpret_cast<uint32_t*>(x_up_fp4 + fp4_off)[lane >> 1] = 0u;
            }
        }
        if (lane == 0 || lane == 16) {
            const int32_t k_tile = h_blk * 2 + (lane >> 4);
            const size_t sf_off = moe_nvfp4_sf_tile4_off(r, k_tile, k_sf_tiles);
            *reinterpret_cast<uint32_t*>(g_sf_batch + sf_off) = 0u;
            if (u_sf_batch) {
                *reinterpret_cast<uint32_t*>(u_sf_batch + sf_off) = 0u;
            }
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
        sh_u_suh = (x_up_fp4 && d_up_suh) ? (const half*)d_up_suh[eid] : nullptr;
    }
    __syncthreads();

    const half* src = hidden_f16 + (int64_t)sh_row * hidden_dim + koff;
    const es_half4 x_raw = es_load_128_half_warp(src, lane);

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
            o0 = h0 * r_scale; o1 = h1 * r_scale; o2 = h2 * r_scale; o3 = h3 * r_scale;
        } else {
            float2 f01 = __half22float2(x_raw.x);
            float2 f23 = __half22float2(x_raw.y);
            o0 = f01.x; o1 = f01.y; o2 = f23.x; o3 = f23.y;
        }
        moe_warp_quant128_nvfp4(o0, o1, o2, o3, lane, x_gate_fp4 + fp4_off, g_sf_batch, r, h_blk, k_sf_tiles, use_4over6);
    }

    if (x_up_fp4) {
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
            o0 = h0 * r_scale; o1 = h1 * r_scale; o2 = h2 * r_scale; o3 = h3 * r_scale;
        } else {
            float2 f01 = __half22float2(x_raw.x);
            float2 f23 = __half22float2(x_raw.y);
            o0 = f01.x; o1 = f01.y; o2 = f23.x; o3 = f23.y;
        }
        moe_warp_quant128_nvfp4(o0, o1, o2, o3, lane, x_up_fp4 + fp4_off, u_sf_batch, r, h_blk, k_sf_tiles, use_4over6);
    }
}

// Batched EXL3 trellis reconstruction directly to NVFP4 W_fp4[B, N, K/2] + swizzled UE4M3 scales W_sf[B, ...].
// Grid: (ntiles, k_dim / 64, B), block: 128.
template <int bits, int cb>
__global__ __launch_bounds__(128)
void moe_reconstruct_nvfp4_batch_kernel(
    const void* const* __restrict__ d_trellis_arr,
    const int32_t* __restrict__ d_batch_eids,
    uint8_t* __restrict__ W_fp4_base,
    uint8_t* __restrict__ W_sf_base,
    int32_t k_dim,
    int32_t n_dim,
    int use_4over6)
{
    constexpr int KT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = (int)blockIdx.x;
    const int kt_blk = (int)blockIdx.y;
    const int kt = kt_blk * KT_PER_BLK + warp_id;
    const int b = (int)blockIdx.z;
    const int ntiles = n_dim >> 4;
    const int k_sf_tiles = k_dim >> 6;

    const int32_t eid = d_batch_eids[b];
    const uint32_t* B32 = (const uint32_t*)d_trellis_arr[eid];
    uint8_t* W_fp4 = W_fp4_base + (size_t)b * (size_t)n_dim * (size_t)(k_dim >> 1);
    uint8_t* W_sf = W_sf_base + (size_t)b * (size_t)((n_dim + 127) >> 7) * (size_t)k_sf_tiles * 512ULL;

    alignas(16) __shared__ uint2 sh_w[16][4];
    alignas(4) __shared__ uint8_t sh_sf[16][4];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 5 ? KT_PER_BLK : 1][bits > 5 ? 64 : 1];

    const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * TILE_U32;
    half2 f0[2], f1[2];
    if constexpr (bits <= 4) {
        uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
        es_dq_shfl<bits, cb>(wl, lane, f0, f1);
    } else if constexpr (bits == 5) {
        uint32_t wl = __ldcs(tp + lane);
        uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
        es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
    } else {
        sh_tile[warp_id][lane] = __ldcs(tp + lane);
        if (lane + 32 < TILE_U32) {
            sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
        }
        __syncwarp();
        es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane << 3, f0, f1);
    }

    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;
    const int w_4over6 = (bits >= 4) ? use_4over6 : 0;

    uint8_t sf0_u8 = 0, q0_lo = 0, q0_hi = 0;
    es_internal::es_nvfp4_quant4_warp_h2(
        f0[0], f0[1],
        MOE_NVFP4_GLOBAL_SCALE_W, w_4over6, sf0_u8, q0_lo, q0_hi);
    uint32_t b0_lo = (uint32_t)q0_lo;
    uint32_t b0_hi = (uint32_t)q0_hi;

    uint8_t sf1_u8 = 0, q1_lo = 0, q1_hi = 0;
    es_internal::es_nvfp4_quant4_warp_h2(
        f1[0], f1[1],
        MOE_NVFP4_GLOBAL_SCALE_W, w_4over6, sf1_u8, q1_lo, q1_hi);
    uint32_t b1_lo = (uint32_t)q1_lo;
    uint32_t b1_hi = (uint32_t)q1_hi;

    uint32_t p0_lo = b0_lo | (__shfl_down_sync(0xffffffffu, b0_lo, 1) << 8);
    p0_lo |= (__shfl_down_sync(0xffffffffu, p0_lo, 2) << 16);
    uint32_t p0_hi = b0_hi | (__shfl_down_sync(0xffffffffu, b0_hi, 1) << 8);
    p0_hi |= (__shfl_down_sync(0xffffffffu, p0_hi, 2) << 16);

    uint32_t p1_lo = b1_lo | (__shfl_down_sync(0xffffffffu, b1_lo, 1) << 8);
    p1_lo |= (__shfl_down_sync(0xffffffffu, p1_lo, 2) << 16);
    uint32_t p1_hi = b1_hi | (__shfl_down_sync(0xffffffffu, b1_hi, 1) << 8);
    p1_hi |= (__shfl_down_sync(0xffffffffu, p1_hi, 2) << 16);

    if (kl == 0) {
        sh_w[dn0][warp_id] = make_uint2(p0_lo, p0_hi);
        sh_w[dn1][warp_id] = make_uint2(p1_lo, p1_hi);
        sh_sf[dn0][warp_id] = sf0_u8;
        sh_sf[dn1][warp_id] = sf1_u8;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const int r = threadIdx.x >> 1;
        const int h = threadIdx.x & 1;
        const uint4 v = reinterpret_cast<const uint4*>(&sh_w[r][0])[h];
        *reinterpret_cast<uint4*>(
            W_fp4 + (size_t)(nt * 16 + r) * (size_t)(k_dim >> 1) + (size_t)kt_blk * 32 + (size_t)h * 16) = v;
    }
    if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        const uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sh_sf[r][0]);
        const size_t sf_off = moe_nvfp4_sf_tile4_off(nt * 16 + r, kt_blk, k_sf_tiles);
        *reinterpret_cast<uint32_t*>(W_sf + sf_off) = sf4;
    }
}

template <int cb>
__global__ __launch_bounds__(128)
void moe_reconstruct_nvfp4_batch_mixed_kernel(
    const void* const* __restrict__ d_trellis_arr,
    const int32_t* __restrict__ d_batch_eids,
    const uint8_t* __restrict__ d_bpw,
    uint8_t* __restrict__ W_fp4_base,
    uint8_t* __restrict__ W_sf_base,
    int32_t k_dim,
    int32_t n_dim,
    int use_4over6)
{
    constexpr int KT_PER_BLK = 4;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = (int)blockIdx.x;
    const int kt_blk = (int)blockIdx.y;
    const int kt = kt_blk * KT_PER_BLK + warp_id;
    const int b = (int)blockIdx.z;
    const int ntiles = n_dim >> 4;
    const int k_sf_tiles = k_dim >> 6;

    const int32_t eid = d_batch_eids[b];
    const int ebits = (int)d_bpw[eid];
    const uint32_t* B32 = (const uint32_t*)d_trellis_arr[eid];
    uint8_t* W_fp4 = W_fp4_base + (size_t)b * (size_t)n_dim * (size_t)(k_dim >> 1);
    uint8_t* W_sf = W_sf_base + (size_t)b * (size_t)((n_dim + 127) >> 7) * (size_t)k_sf_tiles * 512ULL;

    alignas(16) __shared__ uint2 sh_w[16][4];
    alignas(4) __shared__ uint8_t sh_sf[16][4];
    __shared__ uint32_t sh_tile[KT_PER_BLK][64];

    const int tile_u32 = 8 * ebits;
    const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt) * tile_u32;
    half2 f0[2], f1[2];
    switch (ebits) {
        case 1: { uint32_t wl = (lane < 8) ? __ldcs(tp + lane) : 0u; es_dq_shfl<1, cb>(wl, lane, f0, f1); break; }
        case 2: { uint32_t wl = (lane < 16) ? __ldcs(tp + lane) : 0u; es_dq_shfl<2, cb>(wl, lane, f0, f1); break; }
        case 3: { uint32_t wl = (lane < 24) ? __ldcs(tp + lane) : 0u; es_dq_shfl<3, cb>(wl, lane, f0, f1); break; }
        case 4: { uint32_t wl = __ldcs(tp + lane); es_dq_shfl<4, cb>(wl, lane, f0, f1); break; }
        case 5: {
            uint32_t wl = __ldcs(tp + lane);
            uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
            es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
            break;
        }
        case 6: {
            sh_tile[warp_id][lane] = __ldcs(tp + lane);
            if (lane + 32 < 48) sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
            __syncwarp();
            es_dq_dispatch<6, cb>(sh_tile[warp_id], lane << 3, f0, f1);
            break;
        }
        case 7: {
            sh_tile[warp_id][lane] = __ldcs(tp + lane);
            if (lane + 32 < 56) sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
            __syncwarp();
            es_dq_dispatch<7, cb>(sh_tile[warp_id], lane << 3, f0, f1);
            break;
        }
        default: {
            sh_tile[warp_id][lane] = __ldcs(tp + lane);
            sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
            __syncwarp();
            es_dq_dispatch<8, cb>(sh_tile[warp_id], lane << 3, f0, f1);
            break;
        }
    }

    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;
    const int w_4over6 = (ebits >= 4) ? use_4over6 : 0;

    uint8_t sf0_u8 = 0, q0_lo = 0, q0_hi = 0;
    es_internal::es_nvfp4_quant4_warp_h2(
        f0[0], f0[1],
        MOE_NVFP4_GLOBAL_SCALE_W, w_4over6, sf0_u8, q0_lo, q0_hi);
    uint32_t b0_lo = (uint32_t)q0_lo;
    uint32_t b0_hi = (uint32_t)q0_hi;

    uint8_t sf1_u8 = 0, q1_lo = 0, q1_hi = 0;
    es_internal::es_nvfp4_quant4_warp_h2(
        f1[0], f1[1],
        MOE_NVFP4_GLOBAL_SCALE_W, w_4over6, sf1_u8, q1_lo, q1_hi);
    uint32_t b1_lo = (uint32_t)q1_lo;
    uint32_t b1_hi = (uint32_t)q1_hi;

    uint32_t p0_lo = b0_lo | (__shfl_down_sync(0xffffffffu, b0_lo, 1) << 8);
    p0_lo |= (__shfl_down_sync(0xffffffffu, p0_lo, 2) << 16);
    uint32_t p0_hi = b0_hi | (__shfl_down_sync(0xffffffffu, b0_hi, 1) << 8);
    p0_hi |= (__shfl_down_sync(0xffffffffu, p0_hi, 2) << 16);

    uint32_t p1_lo = b1_lo | (__shfl_down_sync(0xffffffffu, b1_lo, 1) << 8);
    p1_lo |= (__shfl_down_sync(0xffffffffu, p1_lo, 2) << 16);
    uint32_t p1_hi = b1_hi | (__shfl_down_sync(0xffffffffu, b1_hi, 1) << 8);
    p1_hi |= (__shfl_down_sync(0xffffffffu, p1_hi, 2) << 16);

    if (kl == 0) {
        sh_w[dn0][warp_id] = make_uint2(p0_lo, p0_hi);
        sh_w[dn1][warp_id] = make_uint2(p1_lo, p1_hi);
        sh_sf[dn0][warp_id] = sf0_u8;
        sh_sf[dn1][warp_id] = sf1_u8;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const int r = threadIdx.x >> 1;
        const int h = threadIdx.x & 1;
        const uint4 v = reinterpret_cast<const uint4*>(&sh_w[r][0])[h];
        *reinterpret_cast<uint4*>(
            W_fp4 + (size_t)(nt * 16 + r) * (size_t)(k_dim >> 1) + (size_t)kt_blk * 32 + (size_t)h * 16) = v;
    }
    if (threadIdx.x < 16) {
        const int r = threadIdx.x;
        const uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sh_sf[r][0]);
        const size_t sf_off = moe_nvfp4_sf_tile4_off(nt * 16 + r, kt_blk, k_sf_tiles);
        *reinterpret_cast<uint32_t*>(W_sf + sf_off) = sf4;
    }
}

// Vectorized 4 N-tiles/CTA EXL3 trellis reconstruction to NVFP4 (ntiles % 4 == 0).
// Grid: (ntiles / 4, k_dim / 64, B), block: 128 (all 4 warps write W_fp4).
template <int bits, int cb>
__global__ __launch_bounds__(128)
void moe_reconstruct_nvfp4_batch_nt4_kernel(
    const void* const* __restrict__ d_trellis_arr,
    const int32_t* __restrict__ d_batch_eids,
    uint8_t* __restrict__ W_fp4_base,
    uint8_t* __restrict__ W_sf_base,
    int32_t k_dim,
    int32_t n_dim,
    int use_4over6)
{
    constexpr int KT_PER_BLK = 4;
    constexpr int TILE_U32 = 8 * bits;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = (int)blockIdx.x * 4;
    const int kt_blk = (int)blockIdx.y;
    const int kt = kt_blk * KT_PER_BLK + warp_id;
    const int b = (int)blockIdx.z;
    const int ntiles = n_dim >> 4;
    const int k_sf_tiles = k_dim >> 6;

    const int32_t eid = d_batch_eids[b];
    const uint32_t* B32 = (const uint32_t*)d_trellis_arr[eid];
    uint8_t* W_fp4 = W_fp4_base + (size_t)b * (size_t)n_dim * (size_t)(k_dim >> 1);
    uint8_t* W_sf = W_sf_base + (size_t)b * (size_t)((n_dim + 127) >> 7) * (size_t)k_sf_tiles * 512ULL;

    alignas(16) __shared__ uint2 sh_w[64][4];
    alignas(4) __shared__ uint8_t sh_sf[64][4];
    [[maybe_unused]] __shared__ uint32_t sh_tile[bits > 5 ? KT_PER_BLK : 1][bits > 5 ? 64 : 1];

    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;
    const int w_4over6 = (bits >= 4) ? use_4over6 : 0;

    auto quant_store_tile = [&](int t_idx, const half2 f0[2], const half2 f1[2]) {
        uint8_t sf0_u8 = 0, q0_lo = 0, q0_hi = 0;
        es_internal::es_nvfp4_quant4_warp_h2(
            f0[0], f0[1], MOE_NVFP4_GLOBAL_SCALE_W, w_4over6, sf0_u8, q0_lo, q0_hi);
        uint32_t b0_lo = (uint32_t)q0_lo;
        uint32_t b0_hi = (uint32_t)q0_hi;

        uint8_t sf1_u8 = 0, q1_lo = 0, q1_hi = 0;
        es_internal::es_nvfp4_quant4_warp_h2(
            f1[0], f1[1], MOE_NVFP4_GLOBAL_SCALE_W, w_4over6, sf1_u8, q1_lo, q1_hi);
        uint32_t b1_lo = (uint32_t)q1_lo;
        uint32_t b1_hi = (uint32_t)q1_hi;

        uint32_t p0_lo = b0_lo | (__shfl_down_sync(0xffffffffu, b0_lo, 1) << 8);
        p0_lo |= (__shfl_down_sync(0xffffffffu, p0_lo, 2) << 16);
        uint32_t p0_hi = b0_hi | (__shfl_down_sync(0xffffffffu, b0_hi, 1) << 8);
        p0_hi |= (__shfl_down_sync(0xffffffffu, p0_hi, 2) << 16);

        uint32_t p1_lo = b1_lo | (__shfl_down_sync(0xffffffffu, b1_lo, 1) << 8);
        p1_lo |= (__shfl_down_sync(0xffffffffu, p1_lo, 2) << 16);
        uint32_t p1_hi = b1_hi | (__shfl_down_sync(0xffffffffu, b1_hi, 1) << 8);
        p1_hi |= (__shfl_down_sync(0xffffffffu, p1_hi, 2) << 16);

        if (kl == 0) {
            const int r0 = t_idx * 16 + dn0;
            const int r1 = t_idx * 16 + dn1;
            sh_w[r0][warp_id] = make_uint2(p0_lo, p0_hi);
            sh_w[r1][warp_id] = make_uint2(p1_lo, p1_hi);
            sh_sf[r0][warp_id] = sf0_u8;
            sh_sf[r1][warp_id] = sf1_u8;
        }
    };

    if constexpr (bits == 3) {
        const uint32_t* tp = B32 + ((size_t)kt * ntiles + nt_base) * 24;
        uint32_t r0 = __ldcs(tp + 0 * 32 + lane);
        uint32_t r1 = __ldcs(tp + 1 * 32 + lane);
        uint32_t r2 = __ldcs(tp + 2 * 32 + lane);
        uint32_t wt[4];
        es_unpack4_3bpw(r0, r1, r2, lane, wt[0], wt[1], wt[2], wt[3]);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            half2 f0[2], f1[2];
            es_dq_shfl<3, cb>(wt[t], lane, f0, f1);
            quant_store_tile(t, f0, f1);
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t* tp = B32 + ((size_t)kt * ntiles + (nt_base + t)) * TILE_U32;
            half2 f0[2], f1[2];
            if constexpr (bits <= 4) {
                uint32_t wl = (TILE_U32 == 32 || lane < TILE_U32) ? __ldcs(tp + lane) : 0u;
                es_dq_shfl<bits, cb>(wl, lane, f0, f1);
            } else if constexpr (bits == 5) {
                uint32_t wl = __ldcs(tp + lane);
                uint32_t wh = (lane < 8) ? __ldcs(tp + 32 + lane) : 0u;
                es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
            } else {
                sh_tile[warp_id][lane] = __ldcs(tp + lane);
                if (lane + 32 < TILE_U32) {
                    sh_tile[warp_id][lane + 32] = __ldcs(tp + lane + 32);
                }
                __syncwarp();
                es_dq_dispatch<bits, cb>(sh_tile[warp_id], lane << 3, f0, f1);
            }
            quant_store_tile(t, f0, f1);
        }
    }
    __syncthreads();

    // All 128 threads write 64 rows x 32 bytes (2 uint4/row) to W_fp4.
    {
        const int r = threadIdx.x >> 1;
        const int h = threadIdx.x & 1;
        const uint4 v = reinterpret_cast<const uint4*>(&sh_w[r][0])[h];
        *reinterpret_cast<uint4*>(
            W_fp4 + (size_t)(nt_base * 16 + r) * (size_t)(k_dim >> 1) + (size_t)kt_blk * 32 + (size_t)h * 16) = v;
    }
    if (threadIdx.x < 64) {
        const int r = threadIdx.x;
        const uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&sh_sf[r][0]);
        const size_t sf_off = moe_nvfp4_sf_tile4_off(nt_base * 16 + r, kt_blk, k_sf_tiles);
        *reinterpret_cast<uint32_t*>(W_sf + sf_off) = sf4;
    }
}

template <int cb>
static cudaError_t launch_moe_reconstruct_nvfp4_batch(
    dim3 grid, dim3 block, cudaStream_t stream,
    const void* const* d_trellis_arr, const int32_t* d_batch_eids,
    uint8_t* W_fp4_base, uint8_t* W_sf_base,
    int32_t k_dim, int32_t n_dim, int32_t bits, const uint8_t* d_bpw, int use_4over6)
{
    if (bits == 0) {
        if (!d_bpw) return cudaErrorInvalidValue;
        moe_reconstruct_nvfp4_batch_mixed_kernel<cb><<<grid, block, 0, stream>>>(
            d_trellis_arr, d_batch_eids, d_bpw, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6);
        return cudaGetLastError();
    }
    if ((grid.x & 3u) == 0u) {
        dim3 grid4(grid.x >> 2, grid.y, grid.z);
        switch (bits) {
            case 1: moe_reconstruct_nvfp4_batch_nt4_kernel<1, cb><<<grid4, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
            case 2: moe_reconstruct_nvfp4_batch_nt4_kernel<2, cb><<<grid4, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
            case 3: moe_reconstruct_nvfp4_batch_nt4_kernel<3, cb><<<grid4, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
            case 4: moe_reconstruct_nvfp4_batch_nt4_kernel<4, cb><<<grid4, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
            case 5: moe_reconstruct_nvfp4_batch_nt4_kernel<5, cb><<<grid4, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
            case 6: moe_reconstruct_nvfp4_batch_nt4_kernel<6, cb><<<grid4, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
            case 7: moe_reconstruct_nvfp4_batch_nt4_kernel<7, cb><<<grid4, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
            case 8: moe_reconstruct_nvfp4_batch_nt4_kernel<8, cb><<<grid4, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
            default: return cudaErrorInvalidValue;
        }
    }
    switch (bits) {
        case 1: moe_reconstruct_nvfp4_batch_kernel<1, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
        case 2: moe_reconstruct_nvfp4_batch_kernel<2, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
        case 3: moe_reconstruct_nvfp4_batch_kernel<3, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
        case 4: moe_reconstruct_nvfp4_batch_kernel<4, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
        case 5: moe_reconstruct_nvfp4_batch_kernel<5, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
        case 6: moe_reconstruct_nvfp4_batch_kernel<6, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
        case 7: moe_reconstruct_nvfp4_batch_kernel<7, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
        case 8: moe_reconstruct_nvfp4_batch_kernel<8, cb><<<grid, block, 0, stream>>>(d_trellis_arr, d_batch_eids, W_fp4_base, W_sf_base, k_dim, n_dim, use_4over6); return cudaGetLastError();
        default: return cudaErrorInvalidValue;
    }
}

// Two-level dynamic-token + dynamic-group ceiling E4M3 SwiGLU + down_suh + NVFP4 quantizer.
// One CTA (4 warps = 128 threads) per padded row slot:
//   Pass 1 computes exact row-wide max M3BF16 via REDUX warp-max + cross-warp SMEM reduction
//   to determine the exact power-of-two per-token scale (preventing >336.0 SwiGLU outlier clipping).
//   Pass 2 quantizes all 128-element chunks with ceiling E4M3 scales and emits row_token_scales[slot].
// Grid: (B * n_pad, 1, 1), block: 128.
__global__ __launch_bounds__(128)
void moe_svh_swiglu_dsuh_padded_nvfp4_kernel(
    const half* __restrict__ gate_in,
    const half* __restrict__ up_in,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_counts,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_svh,
    const void* const* __restrict__ d_down_suh,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_sf,
    float* __restrict__ row_token_scales,
    int32_t B,
    int32_t n_pad,
    int32_t inter_dim,
    int use_4over6)
{
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t slot = (int32_t)blockIdx.x;
    if (slot >= B * n_pad) return;

    const int32_t chunks_per_row = inter_dim >> 7;
    const int32_t b = slot / n_pad;
    const int32_t r = slot - b * n_pad;

    const int32_t k_sf_tiles = inter_dim >> 6;
    const size_t sf_batch_stride = (size_t)((n_pad + 127) >> 7) * (size_t)k_sf_tiles * 512ULL;
    uint8_t* sf_batch = act_sf + (size_t)b * sf_batch_stride;

    if (r >= d_batch_counts[b]) {
        if (threadIdx.x == 0 && row_token_scales) {
            row_token_scales[slot] = MOE_NVFP4_NOMINAL_TOKEN_SCALE;
        }
        for (int32_t h_blk = warp; h_blk < chunks_per_row; h_blk += 4) {
            const size_t fp4_off = (size_t)slot * (size_t)(inter_dim >> 1) + (size_t)h_blk * 64ULL;
            if ((lane & 1) == 0) {
                reinterpret_cast<uint32_t*>(act_fp4 + fp4_off)[lane >> 1] = 0u;
            }
            if (lane == 0 || lane == 16) {
                const int32_t k_tile = h_blk * 2 + (lane >> 4);
                const size_t sf_off = moe_nvfp4_sf_tile4_off(r, k_tile, k_sf_tiles);
                *reinterpret_cast<uint32_t*>(sf_batch + sf_off) = 0u;
            }
        }
        return;
    }

    const int32_t eid = d_batch_eids[b];
    const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
    const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
    const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;

    auto compute_chunk = [&](int32_t n0, float& a0, float& a1, float& a2, float& a3) {
        const half* g_ptr = gate_in + (int64_t)slot * inter_dim + n0;
        const half* u_ptr = up_in + (int64_t)slot * inter_dim + n0;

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

        a0 = (g0 / (1.0f + __expf(-g0))) * u0;
        a1 = (g1 / (1.0f + __expf(-g1))) * u1;
        a2 = (g2 / (1.0f + __expf(-g2))) * u2;
        a3 = (g3 / (1.0f + __expf(-g3))) * u3;

        if (d_suh) {
            es_half4 sc = es_load_128_half_warp(d_suh + n0, lane);
            float2 sc0 = __half22float2(sc.x), sc1 = __half22float2(sc.y);
            float v0 = a0 * sc0.x, v1 = a1 * sc0.y, v2 = a2 * sc1.x, v3 = a3 * sc1.y;
            float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            a0 = h0 * r_scale; a1 = h1 * r_scale; a2 = h2 * r_scale; a3 = h3 * r_scale;
        }
    };

    // Pass 1: find row-wide maximum M3BF16 scale across all 128-element chunks.
    float warp_amax = 0.0f;
    for (int32_t h_blk = warp; h_blk < chunks_per_row; h_blk += 4) {
        float a0, a1, a2, a3;
        compute_chunk(h_blk << 7, a0, a1, a2, a3);
        float cmax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        warp_amax = fmaxf(warp_amax, cmax);
    }
    warp_amax = moe_warp_redux_max_nonneg(warp_amax);

    __shared__ float sh_warp_max[4];
    if (lane == 0) sh_warp_max[warp] = warp_amax;
    __syncthreads();

    float row_amax = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    row_amax = moe_warp_redux_max_nonneg(sh_warp_max[lane & 3]);
#else
    row_amax = fmaxf(fmaxf(sh_warp_max[0], sh_warp_max[1]), fmaxf(sh_warp_max[2], sh_warp_max[3]));
#endif
    const uint16_t max_m3 = moe_f32_to_m3bf16_ceil(row_amax * (1.0f / 6.0f));
    const float token_scale = moe_m3bf16_to_token_scale(max_m3, MOE_NVFP4_NOMINAL_TOKEN_SCALE);
    if (threadIdx.x == 0 && row_token_scales) {
        row_token_scales[slot] = token_scale;
    }

    // Pass 2: quantize each chunk using exact two-level token_scale + ceiling E4M3 group scales.
    for (int32_t h_blk = warp; h_blk < chunks_per_row; h_blk += 4) {
        float a0, a1, a2, a3;
        compute_chunk(h_blk << 7, a0, a1, a2, a3);
        const size_t fp4_off = (size_t)slot * (size_t)(inter_dim >> 1) + (size_t)h_blk * 64ULL;
        moe_warp_quant128_nvfp4_dynamic(
            a0, a1, a2, a3, token_scale, lane,
            act_fp4 + fp4_off, sf_batch, r, h_blk, k_sf_tiles, use_4over6);
    }
}

// Post-GEMM row rescale for rows whose dynamic per-token scale exceeded the nominal 1/8 scale.
__global__ __launch_bounds__(256)
void moe_nvfp4_rescale_rows_f16_kernel(
    half* __restrict__ y_f16,
    const float* __restrict__ row_token_scales,
    int32_t total_slots,
    int32_t dim)
{
    const int32_t slot = (int32_t)blockIdx.x;
    if (slot >= total_slots) return;
    const float ts = row_token_scales[slot];
    const float mult = ts * MOE_NVFP4_GLOBAL_SCALE_X;
    if (mult == 1.0f) return;
    half* row_ptr = y_f16 + (size_t)slot * (size_t)dim;
    for (int32_t i = (int32_t)threadIdx.x; i < dim; i += (int32_t)blockDim.x) {
        row_ptr[i] = __float2half(__half2float(row_ptr[i]) * mult);
    }
}

// Standalone two-level dynamic-token + dynamic-group ceiling E4M3 NVFP4 quantizer.
// Grid: (rows, 1, 1), block: 128 (4 warps/CTA).
// Outputs:
//   out_fp4[rows, K/2] packed E2M1x2
//   out_sf_ue4m3[rows, K/16] ceiling-encoded UE4M3 group scales
//   out_token_scales[rows] exact power-of-two per-token scales
__global__ __launch_bounds__(128)
void moe_nvfp4_dynamic_quant_f16_kernel(
    const half* __restrict__ x_f16,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_ue4m3,
    float* __restrict__ out_token_scales,
    int32_t rows,
    int32_t K)
{
    const int32_t row = (int32_t)blockIdx.x;
    if (row >= rows) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int32_t groups_per_row = K >> 4;  // 16 elements per group
    const half* row_x = x_f16 + (size_t)row * (size_t)K;

    // Pass 1: per-group M3BF16 ceiling + REDUX warp-max + cross-warp SMEM reduction.
    uint32_t local_max_m3 = 0u;
    for (int32_t g = warp * 8 + (lane >> 2); g < groups_per_row; g += 32) {
        const int32_t base = g * 16 + (lane & 3) * 4;
        const float x0 = __half2float(row_x[base + 0]);
        const float x1 = __half2float(row_x[base + 1]);
        const float x2 = __half2float(row_x[base + 2]);
        const float x3 = __half2float(row_x[base + 3]);
        float amax4 = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        amax4 = moe_group4_max_nonneg(amax4);
        const uint32_t m3 = (uint32_t)moe_f32_to_m3bf16_ceil(amax4 * (1.0f / 6.0f));
        if (m3 > local_max_m3) local_max_m3 = m3;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t warp_max_m3 = __reduce_max_sync(0xffffffffu, local_max_m3);
#else
    uint32_t warp_max_m3 = local_max_m3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(0xffffffffu, warp_max_m3, off);
        if (o > warp_max_m3) warp_max_m3 = o;
    }
#endif

    __shared__ uint32_t sh_m3[4];
    if (lane == 0) sh_m3[warp] = warp_max_m3;
    __syncthreads();

    uint32_t row_max_m3 = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    row_max_m3 = __reduce_max_sync(0xffffffffu, sh_m3[lane & 3]);
#else
    uint32_t m01 = (sh_m3[0] > sh_m3[1]) ? sh_m3[0] : sh_m3[1];
    uint32_t m23 = (sh_m3[2] > sh_m3[3]) ? sh_m3[2] : sh_m3[3];
    row_max_m3 = (m01 > m23) ? m01 : m23;
#endif

    const float token_scale = moe_m3bf16_to_token_scale((uint16_t)row_max_m3, 1.0f / 16384.0f);
    const float inv_token_scale = 1.0f / token_scale;
    if (threadIdx.x == 0) {
        out_token_scales[row] = token_scale;
    }

    uint8_t* row_fp4 = out_fp4 + (size_t)row * (size_t)(K >> 1);
    uint8_t* row_sf = out_sf_ue4m3 + (size_t)row * (size_t)groups_per_row;

    // Pass 2: quantize every 16-element group using exact m3 / token_scale ceiling E4M3.
    for (int32_t g = warp * 8 + (lane >> 2); g < groups_per_row; g += 32) {
        const int32_t kl = lane & 3;
        const int32_t base = g * 16 + kl * 4;
        const float x0 = __half2float(row_x[base + 0]);
        const float x1 = __half2float(row_x[base + 1]);
        const float x2 = __half2float(row_x[base + 2]);
        const float x3 = __half2float(row_x[base + 3]);
        float amax4 = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        amax4 = moe_group4_max_nonneg(amax4);

        const uint16_t m3 = moe_f32_to_m3bf16_ceil(amax4 * (1.0f / 6.0f));
        const float group_sf_f32 = moe_m3bf16_to_f32(m3) * inv_token_scale;
        const uint8_t sf_u8 = moe_f32_to_ue4m3_ceil(group_sf_f32);
        const float s_eff = es_internal::es_nvfp4_ue4m3_to_f32(sf_u8) * token_scale;
        const float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;

        const uint8_t q01 = es_internal::es_nvfp4_quant_e2m1x2(x0 * inv_s, x1 * inv_s);
        const uint8_t q23 = es_internal::es_nvfp4_quant_e2m1x2(x2 * inv_s, x3 * inv_s);
        row_fp4[g * 8 + kl * 2 + 0] = q01;
        row_fp4[g * 8 + kl * 2 + 1] = q23;
        if (kl == 0) {
            row_sf[g] = sf_u8;
        }
    }
}

struct MoeNvfp4PinnedHost {
    int32_t counts[MOE_MAX_EXPERTS];
    int32_t eids[MOE_MAX_EXPERTS];
    int32_t pair_off[MOE_MAX_EXPERTS];
    int32_t batch_counts[MOE_MAX_EXPERTS];
};

constexpr int MOE_NVFP4_AUX_STREAMS = 4;

struct MoeNvfp4HostState {
    std::mutex mu;
    MoeNvfp4PinnedHost* pinned = nullptr;
    cudaEvent_t counts_ev = nullptr;
    cudaEvent_t h2d_ev = nullptr;
    bool h2d_recorded = false;
    cudaStream_t aux_streams[MOE_NVFP4_AUX_STREAMS] = {};
    cudaEvent_t fanout_start_ev = nullptr;
    cudaEvent_t fanout_done_ev[MOE_NVFP4_AUX_STREAMS] = {};
    bool aux_ready = false;

    bool ensure_init() {
        std::lock_guard<std::mutex> lock(mu);
        if (!pinned && cudaHostAlloc((void**)&pinned, sizeof(MoeNvfp4PinnedHost), cudaHostAllocDefault) != cudaSuccess) {
            pinned = nullptr;
            return false;
        }
        if (!counts_ev && cudaEventCreateWithFlags(&counts_ev, cudaEventDisableTiming) != cudaSuccess) {
            counts_ev = nullptr;
            return false;
        }
        if (!h2d_ev && cudaEventCreateWithFlags(&h2d_ev, cudaEventDisableTiming) != cudaSuccess) {
            h2d_ev = nullptr;
            return false;
        }
        if (!aux_ready) {
            bool ok = (cudaEventCreateWithFlags(&fanout_start_ev, cudaEventDisableTiming) == cudaSuccess);
            for (int i = 0; i < MOE_NVFP4_AUX_STREAMS && ok; ++i) {
                ok = (cudaStreamCreateWithFlags(&aux_streams[i], cudaStreamNonBlocking) == cudaSuccess) &&
                     (cudaEventCreateWithFlags(&fanout_done_ev[i], cudaEventDisableTiming) == cudaSuccess);
            }
            if (!ok) {
                if (fanout_start_ev) { (void)cudaEventDestroy(fanout_start_ev); fanout_start_ev = nullptr; }
                for (int i = 0; i < MOE_NVFP4_AUX_STREAMS; ++i) {
                    if (fanout_done_ev[i]) { (void)cudaEventDestroy(fanout_done_ev[i]); fanout_done_ev[i] = nullptr; }
                    if (aux_streams[i]) { (void)cudaStreamDestroy(aux_streams[i]); aux_streams[i] = nullptr; }
                }
                (void)cudaGetLastError();
            }
            aux_ready = ok;
        }
        return true;
    }
};

static MoeNvfp4HostState g_moe_nvfp4_host[16];

struct MoeNvfp4Retired { void* ptr; MoeNvfp4Retired* next; };
struct MoeNvfp4StreamSlot {
    bool valid = false;
    cudaStream_t stream = nullptr;
    uint8_t* ptrs[6] = {};
    size_t caps[6] = {};
    bool pinned[6] = {};
};

static uint8_t* get_moe_nvfp4_scratch(int slot, size_t need_bytes, cudaStream_t s) {
    constexpr int kMaxDevs = 16, kMaxStreams = 32;
    if (need_bytes == 0 || slot < 0 || slot >= 6) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void)cudaGetLastError();
        return nullptr;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(s, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    static std::mutex mu;
    static MoeNvfp4StreamSlot slots[kMaxDevs][kMaxStreams];
    static MoeNvfp4Retired* retired[kMaxDevs] = {};
    std::lock_guard<std::mutex> lock(mu);
    int idx = -1, free_idx = -1;
    for (int i = 0; i < kMaxStreams; ++i) {
        if (slots[dev][i].valid) {
            if (slots[dev][i].stream == s) { idx = i; break; }
        } else if (free_idx < 0) { free_idx = i; }
    }
    if (idx >= 0) {
        MoeNvfp4StreamSlot& sl = slots[dev][idx];
        if (sl.ptrs[slot] != nullptr && sl.caps[slot] >= need_bytes) {
            if (capturing) sl.pinned[slot] = true;
            return sl.ptrs[slot];
        }
        if (capturing) return nullptr;
        uint8_t* p = nullptr;
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
        if (sl.ptrs[slot] != nullptr) {
            if (cudaStreamSynchronize(s) != cudaSuccess) { (void)cudaGetLastError(); (void)cudaFree(p); return nullptr; }
            if (sl.pinned[slot]) { retired[dev] = new MoeNvfp4Retired{sl.ptrs[slot], retired[dev]}; }
            else { (void)cudaFree(sl.ptrs[slot]); }
        }
        sl.ptrs[slot] = p;
        sl.caps[slot] = need_bytes;
        sl.pinned[slot] = false;
        return p;
    }
    if (free_idx < 0 || capturing) return nullptr;
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, need_bytes) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    MoeNvfp4StreamSlot& sl = slots[dev][free_idx];
    sl.valid = true;
    sl.stream = s;
    sl.ptrs[slot] = p;
    sl.caps[slot] = need_bytes;
    sl.pinned[slot] = false;
    return p;
}

static bool run_moe_nvfp4_gemm(
    int dev,
    MoeNvfp4HostState& hs,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const uint8_t* x_fp4,
    const uint8_t* x_sf,
    half* y_f16,
    int32_t B,
    int32_t M,
    int32_t N,
    int32_t K,
    const int32_t* h_bcounts_b,
    cudaStream_t stream)
{
    (void)hs;
    static int8_t batched_support[16] = {};  // 0=unknown, 1=supported, -1=unsupported
    if (B == 1) {
        int32_t n0 = h_bcounts_b ? ((h_bcounts_b[0] + 15) & ~15) : N;
        if (n0 <= 0) return true;
        if (n0 > N) n0 = N;
        return es_internal::run_cublaslt_nvfp4_matmul(
            w_fp4, w_sf, x_fp4, x_sf, y_f16, 1, M, n0, K, M, stream);
    }

    if (batched_support[dev] >= 0) {
        if (es_internal::run_cublaslt_nvfp4_matmul(
                w_fp4, w_sf, x_fp4, x_sf, y_f16, B, M, N, K, M, stream)) {
            batched_support[dev] = 1;
            return true;
        }
        batched_support[dev] = -1;
    }

    // Per-expert B=1 loop with individual (c_b + 15) & ~15 padding on `stream`
    // (avoids cross-stream cuBLASLt workspace contention and per-GEMM event barriers).
    const size_t w_fp4_one = (size_t)M * (size_t)(K >> 1);
    const size_t x_fp4_one = (size_t)N * (size_t)(K >> 1);
    const size_t k_sf_tiles = (size_t)(K >> 6);
    const size_t w_sf_one = (size_t)((M + 127) >> 7) * k_sf_tiles * 512ULL;
    const size_t x_sf_one = (size_t)((N + 127) >> 7) * k_sf_tiles * 512ULL;
    const size_t y_one = (size_t)M * (size_t)N;

    for (int32_t b = 0; b < B; ++b) {
        int32_t n_b = h_bcounts_b ? ((h_bcounts_b[b] + 15) & ~15) : N;
        if (n_b <= 0) continue;
        if (n_b > N) n_b = N;
        if (!es_internal::run_cublaslt_nvfp4_matmul(
                w_fp4 + (size_t)b * w_fp4_one,
                w_sf + (size_t)b * w_sf_one,
                x_fp4 + (size_t)b * x_fp4_one,
                x_sf + (size_t)b * x_sf_one,
                y_f16 + (size_t)b * y_one,
                1, M, n_b, K, M, stream)) {
            return false;
        }
    }
    return true;
}

template <int cb>
static bool try_moe_exl3_nvfp4_prefill_impl(
    MoeRuntimeWorkspace& ws,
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
    if (rows < 256 || (hidden_dim & 127) != 0 || (inter_dim & 127) != 0 || !es_get_prefill_nvfp4_enabled()) {
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }

    const size_t recon_max_bytes = es_internal::get_recon_f16_max_bytes();
    const size_t w_fp4_bytes = ((size_t)hidden_dim * (size_t)inter_dim) >> 1;
    if (w_fp4_bytes == 0 || w_fp4_bytes > recon_max_bytes) {
        return false;
    }

    // NVFP4 halves weight footprint vs FP8 -> double L2 expert batch budget from B=16 to B=32.
    constexpr int MAX_BATCH_EXPERTS = 32;
    constexpr size_t L2_WEIGHT_BUDGET = 32ULL * 1024ULL * 1024ULL;
    const size_t budget = recon_max_bytes < L2_WEIGHT_BUDGET ? recon_max_bytes : L2_WEIGHT_BUDGET;
    int max_B = (int)(budget / w_fp4_bytes);
    if (max_B > MAX_BATCH_EXPERTS) max_B = MAX_BATCH_EXPERTS;
    if (max_B < 1) max_B = 1;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    MoeNvfp4HostState& hs = g_moe_nvfp4_host[dev];
    if (!hs.ensure_init()) return false;
    MoeNvfp4PinnedHost* ph = hs.pinned;

    if (cudaMemcpyAsync(ph->counts, ws.counts, MOE_MAX_EXPERTS * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaEventRecord(hs.counts_ev, stream) != cudaSuccess ||
        cudaEventSynchronize(hs.counts_ev) != cudaSuccess) {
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
    if (max_c_all < 8 || off_acc < num_active * 8) {
        return false;
    }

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

    if (hs.h2d_recorded) {
        if (cudaEventSynchronize(hs.h2d_ev) != cudaSuccess) {
            return false;
        }
    }

    struct Nvfp4BatchInfo {
        int32_t exp_start;
        int32_t exp_count;
        int32_t max_c;
        int32_t n_pad;
    };
    Nvfp4BatchInfo batches[MOE_MAX_EXPERTS];
    int32_t num_batches = 0;
    int32_t peak_B = 0;
    size_t peak_padded_rows = 0;
    size_t peak_sf_row_tiles = 0;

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
            if (b_cnt > 0 && max_c > 64 && c * 4 < max_c * 3) {
                break;
            }
            h_eids[idx] = e;
            h_pair_off[idx] = h_offsets[e];
            h_bcounts[idx] = c;
            ++b_cnt;
            ++idx;
        }
        batches[num_batches++] = Nvfp4BatchInfo{b_start, b_cnt, max_c, n_pad};
        if (b_cnt > peak_B) peak_B = b_cnt;
        size_t pr = (size_t)b_cnt * (size_t)n_pad;
        if (pr > peak_padded_rows) peak_padded_rows = pr;
        size_t rt = (size_t)b_cnt * (size_t)((n_pad + 127) >> 7);
        if (rt > peak_sf_row_tiles) peak_sf_row_tiles = rt;
    }

    uint8_t* w_recon_fp4 = reinterpret_cast<uint8_t*>(
        es_internal::get_recon_f16_scratch((size_t)peak_B * w_fp4_bytes, stream));
    if (!w_recon_fp4) return false;

    const bool same_gu_suh = (d_gate_suh == d_up_suh);
    const size_t max_dim = (size_t)(hidden_dim > inter_dim ? hidden_dim : inter_dim);
    const size_t max_k_sf_tiles = max_dim >> 6;
    const size_t w_sf_one_gu = (size_t)((inter_dim + 127) >> 7) * (size_t)(hidden_dim >> 6) * 512ULL;
    const size_t w_sf_one_dn = (size_t)((hidden_dim + 127) >> 7) * (size_t)(inter_dim >> 6) * 512ULL;
    const size_t w_sf_bytes = (size_t)peak_B * (w_sf_one_gu > w_sf_one_dn ? w_sf_one_gu : w_sf_one_dn);
    const size_t x_gate_fp4_bytes = peak_padded_rows * (max_dim >> 1);
    const size_t x_gate_sf_bytes = peak_sf_row_tiles * max_k_sf_tiles * 512ULL;
    const size_t x_up_fp4_bytes = same_gu_suh ? 0ULL : (peak_padded_rows * (size_t)(hidden_dim >> 1));
    const size_t x_up_sf_bytes = same_gu_suh ? 0ULL : (peak_sf_row_tiles * (size_t)(hidden_dim >> 6) * 512ULL);

    const size_t need_down_f16_halfs = peak_padded_rows * (size_t)hidden_dim;
    const size_t need_inter_halfs = (size_t)2 * peak_padded_rows * (size_t)inter_dim;
    if (ws.ensure_fp8_batch(need_down_f16_halfs, 0, 16, need_inter_halfs, stream) != cudaSuccess) {
        return false;
    }

    uint8_t* w_sf = get_moe_nvfp4_scratch(0, w_sf_bytes, stream);
    uint8_t* x_gate_fp4 = w_sf ? get_moe_nvfp4_scratch(1, x_gate_fp4_bytes, stream) : nullptr;
    uint8_t* x_gate_sf = x_gate_fp4 ? get_moe_nvfp4_scratch(2, x_gate_sf_bytes, stream) : nullptr;
    uint8_t* x_up_fp4 = (x_gate_sf && !same_gu_suh) ? get_moe_nvfp4_scratch(3, x_up_fp4_bytes, stream) : nullptr;
    uint8_t* x_up_sf = (x_up_fp4 && !same_gu_suh) ? get_moe_nvfp4_scratch(4, x_up_sf_bytes, stream) : nullptr;
    float* row_token_scales = x_gate_sf
        ? reinterpret_cast<float*>(get_moe_nvfp4_scratch(5, peak_padded_rows * sizeof(float), stream))
        : nullptr;
    if (!w_sf || !x_gate_fp4 || !x_gate_sf || !row_token_scales || (!same_gu_suh && (!x_up_fp4 || !x_up_sf))) {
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
    if (cudaEventRecord(hs.h2d_ev, stream) == cudaSuccess) {
        hs.h2d_recorded = true;
    }

    half* down_out_f16 = ws.cublas_x_buf;
    half* gate_out = ws.cublas_inter_buf;
    half* up_out = ws.cublas_inter_buf + peak_padded_rows * (size_t)inter_dim;

    const int32_t hid_blk = (hidden_dim + 511) / 512;
    const int32_t gu_ntiles = inter_dim >> 4;
    const int32_t gu_k64 = hidden_dim >> 6;
    const int32_t dn_ntiles = hidden_dim >> 4;
    const int32_t dn_k64 = inter_dim >> 6;

    const int use_4over6 = es_get_nvfp4_4over6_enabled();
    const size_t det_elems = (size_t)rows * (size_t)top_k * (size_t)hidden_dim;
    const bool use_det = (det_elems * sizeof(half) <= (128ULL << 20)) &&
                         (ws.ensure_prefill_det_partials(det_elems, stream) == cudaSuccess);
    for (int32_t bi_idx = 0; bi_idx < num_batches; ++bi_idx) {
        const Nvfp4BatchInfo& bi = batches[bi_idx];
        const int32_t B = bi.exp_count;
        const int32_t max_c = bi.max_c;
        const int32_t n_pad = bi.n_pad;
        const int32_t* d_eids_b = ws.d_batch_eids + bi.exp_start;
        const int32_t* d_poff_b = ws.d_batch_pair_off + bi.exp_start;
        const int32_t* d_cnts_b = ws.d_batch_counts + bi.exp_start;
        const int32_t* h_cnts_b = h_bcounts + bi.exp_start;

        dim3 gu_recon_grid((unsigned)gu_ntiles, (unsigned)gu_k64, (unsigned)B);
        dim3 dn_recon_grid((unsigned)dn_ntiles, (unsigned)dn_k64, (unsigned)B);

        // 1. Single-pass fused Gate (+Up) gather + FWHT-128 + NVFP4 quant + swizzled UE4M3 + tail zero-pad.
        dim3 gather_grid((unsigned)(B * n_pad), (unsigned)hid_blk, 1);
        moe_gather_had_padded_nvfp4_kernel<<<gather_grid, 128, 0, stream>>>(
            hidden_f16, ws.sorted_pairs, d_eids_b, d_poff_b, d_cnts_b,
            d_gate_suh, d_up_suh, x_gate_fp4, x_gate_sf, x_up_fp4, x_up_sf,
            n_pad, hidden_dim, top_k, use_4over6);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }

        // 2. Reconstruct Gate weights directly to NVFP4 + swizzled UE4M3 + GEMM.
        err = launch_moe_reconstruct_nvfp4_batch<cb>(
            gu_recon_grid, dim3(128, 1, 1), stream,
            d_gate_trellis, d_eids_b, w_recon_fp4, w_sf, hidden_dim, inter_dim,
            gate_up_bpw, gate_up_bpw == 0 ? d_gate_bpw : nullptr, use_4over6);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_nvfp4_gemm(
                dev, hs, w_recon_fp4, w_sf, x_gate_fp4, x_gate_sf, gate_out,
                B, inter_dim, n_pad, hidden_dim, h_cnts_b, stream)) {
            if (bi_idx == 0) return false;
            *out_err = cudaErrorUnknown;
            return true;
        }

        if (bi_idx == 0 && !use_det) {
            err = cudaMemsetAsync(out_f16, 0, out_elems * sizeof(half), stream);
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 3. Reconstruct Up weights directly to NVFP4 + GEMM.
        err = launch_moe_reconstruct_nvfp4_batch<cb>(
            gu_recon_grid, dim3(128, 1, 1), stream,
            d_up_trellis, d_eids_b, w_recon_fp4, w_sf, hidden_dim, inter_dim,
            gate_up_bpw, gate_up_bpw == 0 ? d_up_bpw : nullptr, use_4over6);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_nvfp4_gemm(
                dev, hs, w_recon_fp4, w_sf,
                same_gu_suh ? x_gate_fp4 : x_up_fp4,
                same_gu_suh ? x_gate_sf : x_up_sf,
                up_out, B, inter_dim, n_pad, hidden_dim, h_cnts_b, stream)) {
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 4. Two-level dynamic-token + ceiling E4M3 fused gate_svh + up_svh + SwiGLU + down_suh + NVFP4 quant.
        {
            const unsigned act_blocks = (unsigned)(B * n_pad);
            moe_svh_swiglu_dsuh_padded_nvfp4_kernel<<<act_blocks, 128, 0, stream>>>(
                gate_out, up_out, d_eids_b, d_cnts_b,
                d_gate_svh, d_up_svh, d_down_suh,
                x_gate_fp4, x_gate_sf, row_token_scales, B, n_pad, inter_dim, use_4over6);
            err = cudaGetLastError();
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 5. Reconstruct Down weights directly to NVFP4 + GEMM into down_out_f16 + outlier row rescale.
        err = launch_moe_reconstruct_nvfp4_batch<cb>(
            dn_recon_grid, dim3(128, 1, 1), stream,
            d_down_trellis, d_eids_b, w_recon_fp4, w_sf, inter_dim, hidden_dim,
            down_bpw, down_bpw == 0 ? d_down_bpw : nullptr, use_4over6);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_nvfp4_gemm(
                dev, hs, w_recon_fp4, w_sf, x_gate_fp4, x_gate_sf, down_out_f16,
                B, hidden_dim, n_pad, inter_dim, h_cnts_b, stream)) {
            *out_err = cudaErrorUnknown;
            return true;
        }

        moe_nvfp4_rescale_rows_f16_kernel<<<(unsigned)(B * n_pad), 256, 0, stream>>>(
            down_out_f16, row_token_scales, B * n_pad, hidden_dim);
        err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }

        // 6. Direct scatter into det_partials (deterministic) or FP16x2 scatter-add into out_f16.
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

}  // namespace

namespace es_internal {

bool try_moe_exl3_nvfp4_prefill(
    int32_t cb,
    MoeRuntimeWorkspace& ws,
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
    switch (cb) {
        case 0:
            return try_moe_exl3_nvfp4_prefill_impl<0>(
                ws, stream, hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                d_down_trellis, d_down_suh, d_down_svh,
                out_f16, rows, hidden_dim, inter_dim, top_k,
                gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
        case 1:
            return try_moe_exl3_nvfp4_prefill_impl<1>(
                ws, stream, hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                d_down_trellis, d_down_suh, d_down_svh,
                out_f16, rows, hidden_dim, inter_dim, top_k,
                gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
        case 2:
            return try_moe_exl3_nvfp4_prefill_impl<2>(
                ws, stream, hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                d_down_trellis, d_down_suh, d_down_svh,
                out_f16, rows, hidden_dim, inter_dim, top_k,
                gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, out_err);
        default:
            return false;
    }
}

}  // namespace es_internal

extern "C" es_status_t es_moe_nvfp4_dynamic_quant_f16(
    const void* x_f16,
    uint8_t* out_fp4,
    uint8_t* out_sf_ue4m3,
    float* out_token_scales,
    int32_t rows,
    int32_t K,
    es_stream_t stream)
{
    if (!x_f16 || !out_fp4 || !out_sf_ue4m3 || !out_token_scales || rows <= 0 || K <= 0 || (K & 15) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    moe_nvfp4_dynamic_quant_f16_kernel<<<(unsigned)rows, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(x_f16), out_fp4, out_sf_ue4m3, out_token_scales, rows, K);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
