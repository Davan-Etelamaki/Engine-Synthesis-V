#pragma once
// Strictly opt-in 2.25 bpw 8-coord lattice codec (EsLat8Block64):
//   - 8 x uint16_t codes (16 B) + 1 x FP16 block scale (2 B) = 18 B / 64 weights.
//   - Packed lut32 entry encodes 8 signed 4-bit coordinates in [-6, +6] inside a
//     single uint32_t, decoded in-register via arithmetic sign-extending shift (BFE.S32).
//   - Exact NaN/Inf scale guarding; zero thread_local or un-keyed mutable globals.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace es_lat8 {

constexpr int32_t kBlockWeights = 64;
constexpr int32_t kGroupsPerBlock = 8;
constexpr int32_t kCoordsPerGroup = 8;
constexpr int32_t kMaxScaledNormSq = 10;  // 2 * B_10(L8) integer radius

struct __align__(2) EsLat8Block64 {
    uint16_t codes[kGroupsPerBlock];
    uint16_t scale_f16_bits;
};
static_assert(sizeof(EsLat8Block64) == 18, "EsLat8Block64 must be exactly 18 bytes (2.25 bpw)");

// Packs 8 signed integer coordinates in [-8, 7] into one 32-bit lut32 word.
__host__ __device__ __forceinline__ uint32_t pack_lut32_8(const int32_t coords[8]) {
    uint32_t w = 0u;
#if defined(__CUDA_ARCH__)
    #pragma unroll
#endif
    for (int32_t i = 0; i < 8; ++i) {
        w |= (static_cast<uint32_t>(coords[i]) & 0x0Fu) << static_cast<uint32_t>(4 * i);
    }
    return w;
}

// Extracts signed coordinate i in [0, 7] from a packed lut32 word (BFE.S32 pattern).
__host__ __device__ __forceinline__ int32_t unpack_lut32_coord(uint32_t word, int32_t i) {
    const uint32_t sh = static_cast<uint32_t>(28 - 4 * i);
    return static_cast<int32_t>(word << sh) >> 28;
}

// Validates that an unpacked 8-coord vector lies inside the scaled lattice ball
// (all coords share parity, sum is divisible by 4, and squared L2 norm <= kMaxScaledNormSq * 4).
__host__ __device__ __forceinline__ bool is_valid_scaled_point(uint32_t word) {
    int32_t sum = 0;
    int32_t norm_sq = 0;
    const int32_t p0 = unpack_lut32_coord(word, 0) & 1;
#if defined(__CUDA_ARCH__)
    #pragma unroll
#endif
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t c = unpack_lut32_coord(word, i);
        if ((c & 1) != p0) return false;
        if (c < -6 || c > 6) return false;
        sum += c;
        norm_sq += c * c;
    }
    return ((sum & 3) == 0) && (norm_sq <= kMaxScaledNormSq * 4);
}

// Decodes one 18-byte EsLat8Block64 into 64 FP32 weights using the caller's lut32 table.
// Non-finite scale bytes are clamped cleanly to 0.0f.
__device__ __forceinline__ void decode_block64_f32(
    const EsLat8Block64* __restrict__ blk,
    const uint32_t* __restrict__ lut32,
    uint32_t lut_size,
    float* __restrict__ out_f32)
{
    if (!blk || !lut32 || !out_f32 || lut_size == 0u) return;
    const float raw_scale = __half2float(__ushort_as_half(blk->scale_f16_bits));
    const float scale = isfinite(raw_scale) ? raw_scale : 0.0f;
    for (int32_t g = 0; g < kGroupsPerBlock; ++g) {
        const uint32_t code = static_cast<uint32_t>(blk->codes[g]);
        const uint32_t word = (code < lut_size) ? lut32[code] : 0u;
        const int32_t base = g * kCoordsPerGroup;
        #pragma unroll
        for (int32_t i = 0; i < kCoordsPerGroup; ++i) {
            out_f32[base + i] = static_cast<float>(unpack_lut32_coord(word, i)) * scale;
        }
    }
}

// Dot product of 64 FP32 activations with one EsLat8Block64 (zero SMEM needed).
__device__ __forceinline__ float dot_block64_lut32(
    const EsLat8Block64* __restrict__ blk,
    const uint32_t* __restrict__ lut32,
    uint32_t lut_size,
    const float* __restrict__ x_f32)
{
    if (!blk || !lut32 || !x_f32 || lut_size == 0u) return 0.0f;
    const float raw_scale = __half2float(__ushort_as_half(blk->scale_f16_bits));
    if (!isfinite(raw_scale) || raw_scale == 0.0f) return 0.0f;
    float acc = 0.0f;
    for (int32_t g = 0; g < kGroupsPerBlock; ++g) {
        const uint32_t code = static_cast<uint32_t>(blk->codes[g]);
        const uint32_t word = (code < lut_size) ? lut32[code] : 0u;
        const int32_t base = g * kCoordsPerGroup;
        #pragma unroll
        for (int32_t i = 0; i < kCoordsPerGroup; ++i) {
            const float xv = x_f32[base + i];
            acc = fmaf(xv, static_cast<float>(unpack_lut32_coord(word, i)), acc);
        }
    }
    return acc * raw_scale;
}

}  // namespace es_lat8
