#pragma once
// NVFP4 MoE prefill scale-factor tiling and addressing helpers.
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
        const float need_sf = es_internal::es_fdiv6_rn_fast(amax4 * inv_token_scale);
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
        const uint16_t m3 = moe_f32_to_m3bf16_ceil(es_internal::es_fdiv6_rn_fast(amax4));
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
