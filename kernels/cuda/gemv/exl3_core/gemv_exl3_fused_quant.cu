#include "es_kernels/gemv.h"
#include "gemv/dense_nvfp4/gemv_exlr8_common.cuh"
#include "common/es_l2_hint.cuh"
#include "common/es_nvfp4_4over6.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Common Warp & Tensor-Core Helpers
// ============================================================================

__device__ __forceinline__ float had_sign(int i, int j) {
    return (__popc(i & j) & 1) ? -1.0f : 1.0f;
}

__device__ __forceinline__ uint32_t pack_h2_rn(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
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
#endif

// ============================================================================
// Unrounded -f16 mul1 Codebook GEMV with Output-Side 1534*sum(x') Trick
// ============================================================================
// Each 16-bit trellis state s maps to exact integer weight:
//   prod = s * 0x83DCD12Du
//   sum_b = byte0(prod) + byte1(prod) + byte2(prod) + byte3(prod) in [0, 1020]
//   w_centered = sum_b - 510
// Using dp4a(prod, 0x01010101u, 0x6400u), the low 16 bits form the exact FP16
// bit pattern for (1024 + sum_b) = w_centered + 1534 (ULP = 1.0 in [1024, 2044]).
// We omit per-weight HSUB2(1534) in the inner K-loop and subtract
// 1534.0f * sum_k(x'_k) once per output element at the epilogue.

__device__ __forceinline__ half2 decode_mul1_f16_biased_pair(uint32_t packed_states) {
    const uint32_t s0 = packed_states & 0xFFFFu;
    const uint32_t s1 = packed_states >> 16;
    const uint32_t p0 = s0 * 0x83DCD12Du;
    const uint32_t p1 = s1 * 0x83DCD12Du;
    const uint32_t h0 = __dp4a(p0, 0x01010101u, 0x6400u);
    const uint32_t h1 = __dp4a(p1, 0x01010101u, 0x6400u);
    const uint32_t h2_bits = __byte_perm(h0, h1, 0x5410u);
    return *reinterpret_cast<const half2*>(&h2_bits);
}

__global__ void exl3_bias_trick_gemv_f16_kernel(
    const uint16_t* __restrict__ trellis_states,
    const half* __restrict__ x,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ out,
    int32_t batch_size,
    int32_t m_dim,
    int32_t k_dim,
    float global_scale)
{
    // 1 warp per (batch, m) output element.
    const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t total_outputs = batch_size * m_dim;
    if (warp_id >= total_outputs) return;

    const int32_t b = warp_id / m_dim;
    const int32_t m = warp_id - b * m_dim;
    const int lane = threadIdx.x & 31;

    const uint32_t* w_row_u32 = reinterpret_cast<const uint32_t*>(
        trellis_states + static_cast<size_t>(m) * static_cast<size_t>(k_dim));
    const half2* x_row_h2 = reinterpret_cast<const half2*>(
        x + static_cast<size_t>(b) * static_cast<size_t>(k_dim));
    const half2* suh_h2 = (suh != nullptr) ? reinterpret_cast<const half2*>(suh) : nullptr;

    const int32_t k_pairs = k_dim >> 1;
    const uint64_t l2_pol = es_evict_first_policy();

    float acc = 0.0f;
    float x_sum = 0.0f;

    for (int32_t kp = lane; kp < k_pairs; kp += 32) {
        const uint32_t packed_s = es_ld_evict_first_u32(w_row_u32 + kp, l2_pol);
        const half2 w_biased = decode_mul1_f16_biased_pair(packed_s);
        const float2 wf = __half22float2(w_biased);

        float2 xf = __half22float2(x_row_h2[kp]);
        if (suh_h2 != nullptr) {
            const float2 sf = __half22float2(suh_h2[kp]);
            xf.x *= sf.x;
            xf.y *= sf.y;
        }

        // Inner loop has ZERO bias subtraction on w_biased.
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
        x_sum += xf.x + xf.y;
    }

    acc = warp_reduce_sum(acc);
    x_sum = warp_reduce_sum(x_sum);

    if (lane == 0) {
        // Single output-side bias correction: subtract 1534 * sum(x').
        float y = acc - 1534.0f * x_sum;
        float row_scale = global_scale;
        if (svh != nullptr) {
            row_scale *= __half2float(svh[m]);
        }
        out[static_cast<size_t>(b) * static_cast<size_t>(m_dim) + static_cast<size_t>(m)] =
            __float2half(y * row_scale);
    }
}

// ============================================================================
// Row-Trellis PLE Single-Tile Lookup Kernel
// ============================================================================
// Each row r has (dim / 256) independent row-local tiles of (32 * bits) bytes.
// No cross-row tiles: lookup decodes ONLY the requested row's tiles directly,
// applies 128-element orthonormal Sylvester Hadamard along each half-tile, and
// multiplies by suh[c] * svh[r].

__device__ __forceinline__ float decode_trellis_state_scalar(uint32_t state16, int32_t codebook_id) {
    if (codebook_id == 0) {
        // mcg codebook: low 16-bit lane of lop3((state * 0xCBAC1FED) & 0x8fff8fff ^ 0x3b603b60)
        // followed by FP16 pair sum matching standard mcg scalar decode.
        const uint32_t prod = state16 * 0xCBAC1FEDu;
        uint32_t m;
        asm("lop3.b32 %0, %1, 0x8fff8fff, 0x3b603b60, 0x6a;" : "=r"(m) : "r"(prod));
        const half2 h2 = *reinterpret_cast<const half2*>(&m);
        const float2 f2 = __half22float2(h2);
        return f2.x + f2.y;
    } else {
        // mul1-f16 exact centered codebook: (sum_b - 510) * c, where c = 2^-7 (0x1EEE ~ 0.0077438)
        const uint32_t prod = state16 * 0x83DCD12Du;
        const uint32_t sum_b = __dp4a(prod, 0x01010101u, 0u);
        return (static_cast<float>(sum_b) - 510.0f) * 0.00774383544921875f;
    }
}

__device__ __forceinline__ uint32_t read_bit_window16(
    const uint8_t* __restrict__ tile_bytes,
    int32_t bit_pos,
    int32_t total_bits)
{
    uint32_t state = 0u;
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        int32_t idx = bit_pos + b;
        if (idx >= total_bits) idx -= total_bits;
        const uint32_t byte_val = tile_bytes[idx >> 3];
        const uint32_t bit_val = (byte_val >> (idx & 7)) & 1u;
        state |= (bit_val << b);
    }
    return state;
}

__device__ __forceinline__ void warp_had128_in_regs(float& v0, float& v1, float& v2, float& v3) {
    // Lane owns 4 contiguous elements: [4*lane + 0..3].
    // 2-point butterflies within lane (stride 1, 2):
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

    // 5 warp-shuffle butterflies across 32 lanes (strides 1, 2, 4, 8, 16 in lane index):
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        const float s = (lane & mask) ? -1.0f : 1.0f;
        v0 = o0 + s * v0;
        v1 = o1 + s * v1;
        v2 = o2 + s * v2;
        v3 = o3 + s * v3;
        if (lane & mask) {
            // For upper half of butterfly, (o - v) = o + (-1)*v; exact!
        } else {
            // For lower half, (v + o) = o + (+1)*v; exact!
        }
    }

    // Orthonormal scaling 1 / sqrt(128) = 1 / (8 * sqrt(2)).
    constexpr float k_inv_sqrt128 = 0.08838834764831844055f;
    v0 *= k_inv_sqrt128;
    v1 *= k_inv_sqrt128;
    v2 *= k_inv_sqrt128;
    v3 *= k_inv_sqrt128;
}

__global__ void ple_row_trellis_lookup_f16_kernel(
    const uint8_t* __restrict__ trellis_table,
    const int32_t* __restrict__ token_ids,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ out,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t dim,
    int32_t bits_per_weight,
    int32_t codebook_id,
    int32_t exlr8_kind,
    int32_t exlr8_unit_bits,
    int32_t exlr8_tile_bytes)
{
    // 1 warp per 128-element half-tile of each requested token.
    const int32_t half_tiles_per_row = dim >> 7;
    const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t total_warps = num_tokens * half_tiles_per_row;
    if (warp_id >= total_warps) return;

    const int32_t tok_idx = warp_id / half_tiles_per_row;
    const int32_t ht_idx = warp_id - tok_idx * half_tiles_per_row;
    const int32_t row_id = token_ids[tok_idx];
    const int lane = threadIdx.x & 31;

    const int32_t col_base = ht_idx << 7;
    half* out_ptr = out + static_cast<size_t>(tok_idx) * static_cast<size_t>(dim) + col_base;

    if (row_id < 0 || row_id >= vocab_size) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_ptr[(lane << 2) + i] = __float2half(0.0f);
        }
        return;
    }

    const int32_t tile_idx = ht_idx >> 1;
    const int32_t half_in_tile = ht_idx & 1;
    const int32_t tiles_per_row = dim >> 8;
    const bool is_exlr8 = codebook_id >= 6;
    const int32_t tile_bytes_len = is_exlr8 ? exlr8_tile_bytes : 32 * bits_per_weight;
    const int32_t total_bits = 256 * bits_per_weight;

    const size_t tile_offset =
        (static_cast<size_t>(row_id) * static_cast<size_t>(tiles_per_row) +
         static_cast<size_t>(tile_idx)) *
        static_cast<size_t>(tile_bytes_len);
    const uint8_t* tile_ptr = trellis_table + tile_offset;

    const int32_t elem_base = (half_in_tile << 7) + (lane << 2);
    float v0, v1, v2, v3;
    if (is_exlr8) {
        v0 = es_exlr8::row_tile_value(tile_ptr, tile_bytes_len, exlr8_kind, exlr8_unit_bits, codebook_id, elem_base + 0);
        v1 = es_exlr8::row_tile_value(tile_ptr, tile_bytes_len, exlr8_kind, exlr8_unit_bits, codebook_id, elem_base + 1);
        v2 = es_exlr8::row_tile_value(tile_ptr, tile_bytes_len, exlr8_kind, exlr8_unit_bits, codebook_id, elem_base + 2);
        v3 = es_exlr8::row_tile_value(tile_ptr, tile_bytes_len, exlr8_kind, exlr8_unit_bits, codebook_id, elem_base + 3);
    } else {
        v0 = decode_trellis_state_scalar(
            read_bit_window16(tile_ptr, (elem_base + 0) * bits_per_weight, total_bits), codebook_id);
        v1 = decode_trellis_state_scalar(
            read_bit_window16(tile_ptr, (elem_base + 1) * bits_per_weight, total_bits), codebook_id);
        v2 = decode_trellis_state_scalar(
            read_bit_window16(tile_ptr, (elem_base + 2) * bits_per_weight, total_bits), codebook_id);
        v3 = decode_trellis_state_scalar(
            read_bit_window16(tile_ptr, (elem_base + 3) * bits_per_weight, total_bits), codebook_id);
    }

    warp_had128_in_regs(v0, v1, v2, v3);

    const float row_s = (svh != nullptr) ? __half2float(svh[row_id]) : 1.0f;
    const int32_t c0 = col_base + (lane << 2);
    if (suh != nullptr) {
        v0 *= __half2float(suh[c0 + 0]) * row_s;
        v1 *= __half2float(suh[c0 + 1]) * row_s;
        v2 *= __half2float(suh[c0 + 2]) * row_s;
        v3 *= __half2float(suh[c0 + 3]) * row_s;
    } else {
        v0 *= row_s;
        v1 *= row_s;
        v2 *= row_s;
        v3 *= row_s;
    }

    out_ptr[(lane << 2) + 0] = __float2half(v0);
    out_ptr[(lane << 2) + 1] = __float2half(v1);
    out_ptr[(lane << 2) + 2] = __float2half(v2);
    out_ptr[(lane << 2) + 3] = __float2half(v3);
}

// ============================================================================
// Single-CTA SMEM Fused Residual-Add + RMSNorm + mma_h128 + NVFP4 Quant
// ============================================================================
// Pass 1: Read x (+ residual), write rounded residual_out, cache row in SMEM,
//         compute inv_rms = rsqrt(mean(x_res^2) + eps).
// Pass 2: Read cached row from SMEM (0 global re-reads), apply gamma * inv_rms,
//         run TC mma_h128 (4-MMA / 2-stage zero-shuffle Sylvester Hadamard),
//         quantize 16-element blocks to NVFP4 E2M1 + UE4M3 scales in one launch.

constexpr int kFusedHadQuantThreads = 256;
constexpr int kFusedHadQuantWarps = kFusedHadQuantThreads / 32;

__global__ void fused_res_rmsnorm_had128_nvfp4_f16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ residual,
    const half* __restrict__ gamma,
    half* __restrict__ residual_out,
    uint8_t* __restrict__ out_nvfp4,
    uint8_t* __restrict__ out_scales,
    int32_t rows,
    int32_t cols,
    float eps,
    float global_scale)
{
    const int32_t row = blockIdx.x;
    if (row >= rows) return;

    extern __shared__ unsigned char smem_raw[];
    // Layout:
    //   float s_warp_tile[kFusedHadQuantWarps][128]  (4096 B)
    //   float s_reduce[kFusedHadQuantWarps]          (32 B)
    //   half  s_row[cols]                  (2 * cols B)
    float* s_warp_tile = reinterpret_cast<float*>(smem_raw);
    float* s_reduce = s_warp_tile + (kFusedHadQuantWarps * 128);
    half* s_row = reinterpret_cast<half*>(s_reduce + kFusedHadQuantWarps);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const half* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(cols);
    const half* res_row = (residual != nullptr)
        ? (residual + static_cast<size_t>(row) * static_cast<size_t>(cols))
        : nullptr;
    half* res_out_row = (residual_out != nullptr)
        ? (residual_out + static_cast<size_t>(row) * static_cast<size_t>(cols))
        : nullptr;

    // Pass 1: Residual-Add + cache in SMEM + sum of squares.
    float sum_sq = 0.0f;
    for (int32_t c = tid; c < cols; c += kFusedHadQuantThreads) {
        float v = __half2float(x_row[c]);
        if (res_row != nullptr) {
            v += __half2float(res_row[c]);
        }
        const half h = __float2half(v);
        s_row[c] = h;
        if (res_out_row != nullptr) {
            res_out_row[c] = h;
        }
        const float vh = __half2float(h);
        sum_sq = fmaf(vh, vh, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        s_reduce[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < kFusedHadQuantWarps) ? s_reduce[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            s_reduce[0] = rsqrtf(total / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_reduce[0];
    const int32_t num_blocks128 = cols >> 7;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3
    float* my_tile = s_warp_tile + (warp_id << 7);

    uint8_t* out_q_row = out_nvfp4 + static_cast<size_t>(row) * static_cast<size_t>(cols >> 1);
    uint8_t* out_s_row = out_scales + static_cast<size_t>(row) * static_cast<size_t>(cols >> 4);
    const float safe_gscale = (global_scale > 0.0f) ? global_scale : 1.0f;

    // Pass 2: SMEM -> RMSNorm -> TC mma_h128 -> NVFP4 block quant.
    for (int32_t blk = warp_id; blk < num_blocks128; blk += kFusedHadQuantWarps) {
        const int32_t col_base = blk << 7;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const int idx0 = (g << 4) + (t << 1);
        const int idx1 = idx0 + 1;
        const int idx2 = idx0 + 8;
        const int idx3 = idx0 + 9;

        float v0 = __half2float(s_row[col_base + idx0]) * inv_rms;
        float v1 = __half2float(s_row[col_base + idx1]) * inv_rms;
        float v2 = __half2float(s_row[col_base + idx2]) * inv_rms;
        float v3 = __half2float(s_row[col_base + idx3]) * inv_rms;
        if (gamma != nullptr) {
            v0 *= __half2float(gamma[col_base + idx0]);
            v1 *= __half2float(gamma[col_base + idx1]);
            v2 *= __half2float(gamma[col_base + idx2]);
            v3 *= __half2float(gamma[col_base + idx3]);
        }

        const uint32_t b0 = pack_h2_rn(v0, v1);
        const uint32_t b1 = pack_h2_rn(v2, v3);

        // Stage 1: Z = (0.25 * H_16) * X
        constexpr float k_s1 = 0.25f;
        const uint32_t a0 = pack_h2_rn(k_s1 * had_sign(g, t << 1), k_s1 * had_sign(g, (t << 1) + 1));
        const uint32_t a1 = pack_h2_rn(k_s1 * had_sign(g + 8, t << 1), k_s1 * had_sign(g + 8, (t << 1) + 1));
        const uint32_t a2 = pack_h2_rn(k_s1 * had_sign(g, (t << 1) + 8), k_s1 * had_sign(g, (t << 1) + 9));
        const uint32_t a3 = pack_h2_rn(k_s1 * had_sign(g + 8, (t << 1) + 8), k_s1 * had_sign(g + 8, (t << 1) + 9));

        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
        mma_m16n8k16_f32_f16(z0, z1, z2, z3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);

        // Stage 2: Y = Z * H_8
        const uint32_t a2_0 = pack_h2_rn(z0, z1);
        const uint32_t a2_1 = pack_h2_rn(z2, z3);
        const uint32_t b2_0 = pack_h2_rn(had_sign(t << 1, g), had_sign((t << 1) + 1, g));

        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        mma_m16n8k16_f32_f16(y0, y1, y2, y3, a2_0, a2_1, 0u, 0u, b2_0, 0u, 0.0f, 0.0f, 0.0f, 0.0f);

        // Fold kMmaScale = 4 / sqrt(128) = 0.3535533905932737622f.
        constexpr float k_mma_scale = 0.3535533905932737622f;
        const int oidx0 = ((t << 1) << 4) + g;
        const int oidx1 = (((t << 1) + 1) << 4) + g;
        const int oidx2 = ((t << 1) << 4) + g + 8;
        const int oidx3 = (((t << 1) + 1) << 4) + g + 8;

        my_tile[oidx0] = y0 * k_mma_scale;
        my_tile[oidx1] = y1 * k_mma_scale;
        my_tile[oidx2] = y2 * k_mma_scale;
        my_tile[oidx3] = y3 * k_mma_scale;
#else
        const int c_off = lane << 2;
        float v0 = __half2float(s_row[col_base + c_off + 0]) * inv_rms;
        float v1 = __half2float(s_row[col_base + c_off + 1]) * inv_rms;
        float v2 = __half2float(s_row[col_base + c_off + 2]) * inv_rms;
        float v3 = __half2float(s_row[col_base + c_off + 3]) * inv_rms;
        if (gamma != nullptr) {
            v0 *= __half2float(gamma[col_base + c_off + 0]);
            v1 *= __half2float(gamma[col_base + c_off + 1]);
            v2 *= __half2float(gamma[col_base + c_off + 2]);
            v3 *= __half2float(gamma[col_base + c_off + 3]);
        }
        warp_had128_in_regs(v0, v1, v2, v3);
        my_tile[c_off + 0] = v0;
        my_tile[c_off + 1] = v1;
        my_tile[c_off + 2] = v2;
        my_tile[c_off + 3] = v3;
#endif
        __syncwarp();

        // Quantize 8 groups of 16 elements per 128-element tile.
        // 4 lanes per group (lane_in_grp = lane & 3, grp = lane >> 2):
        // Each lane loads 4 values (2 pairs), warp-reduces amax across 4 lanes,
        // computes UE4M3 scale, and writes 2 packed E2M1 bytes.
        const int grp = lane >> 2;       // 0..7
        const int sub = lane & 3;        // 0..3
        const int base16 = (grp << 4) + (sub << 2);

        const float q0 = my_tile[base16 + 0];
        const float q1 = my_tile[base16 + 1];
        const float q2 = my_tile[base16 + 2];
        const float q3 = my_tile[base16 + 3];

        float amax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

        const float raw_scale = (amax > 0.0f) ? (amax / (6.0f * safe_gscale)) : 0.0f;
        const uint8_t s_u8 = es_internal::es_nvfp4_f32_to_ue4m3(raw_scale);
        const float s_deq = es_internal::es_nvfp4_ue4m3_to_f32(s_u8) * safe_gscale;
        const float inv_s = (s_deq > 0.0f) ? (1.0f / s_deq) : 0.0f;

        if (sub == 0) {
            out_s_row[(blk << 3) + grp] = s_u8;
        }
        const uint8_t p01 = es_internal::es_nvfp4_quant_e2m1x2(q0 * inv_s, q1 * inv_s);
        const uint8_t p23 = es_internal::es_nvfp4_quant_e2m1x2(q2 * inv_s, q3 * inv_s);
        const int32_t byte_base = (col_base >> 1) + (grp << 3) + (sub << 1);
        out_q_row[byte_base + 0] = p01;
        out_q_row[byte_base + 1] = p23;
        __syncwarp();
    }
}

// ============================================================================
// Hardware cvt.{rp,rz}.satfinite.ue8m0x2.f32 (sm_100a+) +
// 10-Instruction Branchless FP32 -> FP8 E4M3FN RNE (sm_87/sm_89)
// ============================================================================

__device__ __forceinline__ uint8_t f32_to_ue8m0_rp_sw(float v) {
    const uint32_t u = __float_as_uint(fabsf(v));
    if (u == 0u) return 0u;
    if (u > 0x7F800000u) return 0xFFu;  // NaN
    if (u >= 0x7F800000u) return 0xFEu; // +Inf saturates to 254 (satfinite)
    const uint32_t exp_bits = u >> 23;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp_bits == 0u) {
        // Subnormal: 2^-127 is mant == 0x400000; <= 2^-127 -> 0, > 2^-127 -> 1.
        return (mant > 0x400000u) ? 1u : 0u;
    }
    const uint32_t e = exp_bits + (mant != 0u ? 1u : 0u);
    return static_cast<uint8_t>(e > 254u ? 254u : e);
}

__device__ __forceinline__ uint8_t f32_to_ue8m0_rz_sw(float v) {
    const uint32_t u = __float_as_uint(fabsf(v));
    if (u > 0x7F800000u) return 0xFFu;  // NaN
    if (u >= 0x7F800000u) return 0xFEu; // +Inf saturates to 254 (satfinite)
    const uint32_t exp_bits = u >> 23;
    if (exp_bits == 0u) return 0u;
    return static_cast<uint8_t>(exp_bits > 254u ? 254u : exp_bits);
}

__device__ __forceinline__ uint16_t f32x2_to_ue8m0x2(
    float v0, float v1, int32_t round_mode, int32_t force_sw)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    if (force_sw == 0) {
        uint16_t packed = 0;
        if (round_mode == 0) {
            asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v0), "f"(v1));
        } else {
            asm("cvt.rz.satfinite.ue8m0x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v0), "f"(v1));
        }
        return packed;
    }
#else
    (void)force_sw;
#endif
    if (round_mode == 0) {
        return static_cast<uint16_t>(f32_to_ue8m0_rp_sw(v0)) |
               static_cast<uint16_t>(static_cast<uint16_t>(f32_to_ue8m0_rp_sw(v1)) << 8);
    } else {
        return static_cast<uint16_t>(f32_to_ue8m0_rz_sw(v0)) |
               static_cast<uint16_t>(static_cast<uint16_t>(f32_to_ue8m0_rz_sw(v1)) << 8);
    }
}

// 10-instruction branchless FP32 -> FP8 E4M3FN RNE with satfinite semantics.
// Matches hardware cvt.rn.satfinite.e4m3x2.f32 bit-for-bit across all FP32 values.
__device__ __forceinline__ uint8_t f32_to_e4m3fn_branchless(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t au = u & 0x7FFFFFFFu;
    const bool is_nan = (au > 0x7F800000u);

    // Clamp magnitude to max finite E4M3FN = 448.0f (0x43E00000u).
    const uint32_t clamped = (au > 0x43E00000u) ? 0x43E00000u : au;

    // Subnormal path (|x| < 2^-6 = 0x3C800000u):
    // Adding 16384.0f (2^14, ULP = 2^-9) rounds |x| to nearest multiple of 2^-9 via HW FP32 RNE.
    const float abs_x = __uint_as_float(clamped);
    const uint32_t sub_mag = __float_as_uint(abs_x + 16384.0f) - 0x46800000u;

    // Normal path (|x| >= 2^-6):
    // Bias difference = (127 - 7) << 23 = 0x3C000000u; RNE tie-to-even at bit 20.
    const uint32_t round_bias = 0x7FFFFu + ((clamped >> 20) & 1u);
    const uint32_t norm_mag = (clamped - 0x3C000000u + round_bias) >> 20;

    const uint32_t mag = (clamped < 0x3C800000u) ? sub_mag : norm_mag;
    return static_cast<uint8_t>(sign | (is_nan ? 0x7Fu : mag));
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(
    float v0, float v1, int32_t force_branchless)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (force_branchless == 0) {
        uint16_t packed = 0;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(v0), "f"(v1));
        return packed;
    }
#else
    (void)force_branchless;
#endif
    const uint8_t b0 = f32_to_e4m3fn_branchless(v0);
    const uint8_t b1 = f32_to_e4m3fn_branchless(v1);
    return static_cast<uint16_t>(b0) | static_cast<uint16_t>(static_cast<uint16_t>(b1) << 8);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return nanf("");
    if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__global__ void quant_ue8m0x2_fp8_branchless_f16_kernel(
    const half* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0,
    int32_t rows,
    int32_t cols,
    int32_t round_mode,
    int32_t force_branchless)
{
    // 1 warp processes 2 adjacent 32-element blocks (= 64 elements) so ue8m0x2
    // converts both block scales in a single hardware cvt.{rp,rz}.satfinite.ue8m0x2.f32.
    const int32_t blocks_per_row = cols >> 5;
    const int32_t pairs_per_row = (blocks_per_row + 1) >> 1;
    const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t total_warps = rows * pairs_per_row;
    if (warp_id >= total_warps) return;

    const int32_t row = warp_id / pairs_per_row;
    const int32_t pair_idx = warp_id - row * pairs_per_row;
    const int32_t blk0 = pair_idx << 1;
    const int32_t blk1 = blk0 + 1;
    const bool has_blk1 = (blk1 < blocks_per_row);
    const int lane = threadIdx.x & 31;

    const half* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(cols);
    uint8_t* fp8_row = out_fp8 + static_cast<size_t>(row) * static_cast<size_t>(cols);
    uint8_t* s_row = out_ue8m0 + static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row);

    const float v0 = __half2float(x_row[(blk0 << 5) + lane]);
    const float v1 = has_blk1 ? __half2float(x_row[(blk1 << 5) + lane]) : 0.0f;

    float amax0 = fabsf(v0);
    float amax1 = fabsf(v1);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, offset));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, offset));
    }

    // Scale = amax / 448.0f (or 1.0f if zero block), packed via ue8m0x2.
    const float raw_s0 = (amax0 > 0.0f) ? es_internal::es_fdiv448_rn_fast(amax0) : 1.0f;
    const float raw_s1 = (amax1 > 0.0f) ? es_internal::es_fdiv448_rn_fast(amax1) : 1.0f;
    const uint16_t packed_ue = f32x2_to_ue8m0x2(raw_s0, raw_s1, round_mode, force_branchless);
    const uint8_t ue0 = static_cast<uint8_t>(packed_ue & 0xFFu);
    const uint8_t ue1 = static_cast<uint8_t>(packed_ue >> 8);

    if (lane == 0) {
        s_row[blk0] = ue0;
        if (has_blk1) {
            s_row[blk1] = ue1;
        }
    }

    const float inv_s0 = (amax0 > 0.0f) ? (1.0f / ue8m0_to_f32(ue0)) : 0.0f;
    const float inv_s1 = (has_blk1 && amax1 > 0.0f) ? (1.0f / ue8m0_to_f32(ue1)) : 0.0f;

    // Quantize both lanes in one f32x2_to_e4m3x2 call.
    const uint16_t q01 = f32x2_to_e4m3x2(v0 * inv_s0, v1 * inv_s1, force_branchless);
    fp8_row[(blk0 << 5) + lane] = static_cast<uint8_t>(q01 & 0xFFu);
    if (has_blk1) {
        fp8_row[(blk1 << 5) + lane] = static_cast<uint8_t>(q01 >> 8);
    }
}

// ============================================================================
// Micro-Dequant Primitives
//   mode 0: 1-prmt E2M1 -> E4M3 LUT + e4m3_pos_to_f32 -> F16
//   mode 1: q6_sub32_u32 branchless 4-way (u - 32) -> F16
//   mode 2: L2::256B cache-hinted load + lop3 warp-shuffle EXL3 K=4 -> F16
// ============================================================================

__device__ __forceinline__ uint32_t e2m1x4_lut_e4m3x4(uint32_t q4_lo16) {
    // Magnitude LUT for E2M1 nibbles 0..7 -> E4M3FN positive bytes:
    //   0:0x00, 1:0x30 (0.5), 2:0x38 (1.0), 3:0x3C (1.5)
    //   4:0x40 (2.0), 5:0x44 (3.0), 6:0x48 (4.0), 7:0x4C (6.0)
    constexpr uint32_t kLutLo = 0x3C383000u;
    constexpr uint32_t kLutHi = 0x4C484440u;
    const uint32_t sel = q4_lo16 & 0x7777u;
    uint32_t mag = 0u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag) : "r"(kLutLo), "r"(kLutHi), "r"(sel));
    const uint32_t signs =
        ((q4_lo16 & 0x0008u) << 4) |
        ((q4_lo16 & 0x0080u) << 8) |
        ((q4_lo16 & 0x0800u) << 12) |
        ((q4_lo16 & 0x8000u) << 16);
    return mag | signs;
}

__device__ __forceinline__ uint32_t q6_sub32_u32(uint32_t u) {
    return (u + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    const uint32_t pos = u & 0x7Fu;
    // Subnormal (0..7): pos * 2^-9; normal (8..126): ((pos << 20) + (120 << 23)).
    const float sub = static_cast<float>(pos) * 0.001953125f;
    const float norm = __uint_as_float((pos << 20) + 0x3C000000u);
    return (pos < 8u) ? sub : norm;
}

__device__ __forceinline__ float e4m3_signed_to_f32(uint32_t u) {
    const float mag = e4m3_pos_to_f32(u);
    return (u & 0x80u) ? -mag : mag;
}

__global__ void micro_dequant_f16_kernel(
    const uint8_t* __restrict__ src_bytes,
    half* __restrict__ out_f16,
    int32_t num_elems,
    int32_t mode,
    float scale)
{
    const uint64_t l2_pol = es_evict_first_policy();

    if (mode == 0) {
        // 4 E2M1 nibbles (2 bytes) per thread via 1-prmt -> E4M3 -> e4m3_pos_to_f32 -> F16.
        const int32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        const int32_t base = idx4 << 2;
        if (base >= num_elems) return;

        const uint16_t packed =
            static_cast<uint16_t>(src_bytes[idx4 << 1]) |
            static_cast<uint16_t>(static_cast<uint16_t>(src_bytes[(idx4 << 1) + 1]) << 8);
        const uint32_t e4m3x4 = e2m1x4_lut_e4m3x4(static_cast<uint32_t>(packed));

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (base + i < num_elems) {
                const uint32_t b = (e4m3x4 >> (i << 3)) & 0xFFu;
                out_f16[base + i] = __float2half(e4m3_signed_to_f32(b) * scale);
            }
        }
    } else if (mode == 1) {
        // 4 packed unsigned Q6 bytes (in [0, 63]) per thread -> signed (u - 32) via q6_sub32_u32.
        const int32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        const int32_t base = idx4 << 2;
        if (base >= num_elems) return;

        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_bytes);
        const uint32_t u = es_ld_evict_first_u32(src_u32 + idx4, l2_pol) & 0x3F3F3F3Fu;
        const uint32_t s = q6_sub32_u32(u);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (base + i < num_elems) {
                const int8_t val = static_cast<int8_t>((s >> (i << 3)) & 0xFFu);
                out_f16[base + i] = __float2half(static_cast<float>(val) * scale);
            }
        }
    } else {
        // mode == 2: L2::256B cache-hinted load + lop3 warp-shuffle EXL3 K=4 decode.
        // Each warp decodes 256 weights from 128 bytes (1 uint32_t per lane, 8 weights/lane).
        const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int lane = threadIdx.x & 31;
        const int32_t base_tile = warp_id << 8;
        if (base_tile >= num_elems) return;

        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_bytes);
        const uint32_t w_cur = es_ld_evict_first_u32(src_u32 + (warp_id << 5) + lane, l2_pol);
        const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur, (lane + 31) & 31);

        // Build 64-bit window: prev lane's top 16 bits sit below cur lane's 32 bits,
        // enabling register-only 16-bit trellis state extraction without SMEM staging.
        const uint32_t prev_hi = w_prev >> 16;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int32_t out_idx = base_tile + (lane << 3) + i;
            if (out_idx < num_elems) {
                const int shift = i << 2;  // K=4 bits per weight
                // 16-bit state spans [shift .. shift+15] in (w_cur << 16 | prev_hi)
                uint32_t state16;
                if (shift < 16) {
                    state16 = ((prev_hi >> shift) | (w_cur << (16 - shift))) & 0xFFFFu;
                } else {
                    state16 = (w_cur >> (shift - 16)) & 0xFFFFu;
                }
                const uint32_t prod = state16 * 0xCBAC1FEDu;
                uint32_t m;
                asm("lop3.b32 %0, %1, 0x8fff8fff, 0x3b603b60, 0x6a;" : "=r"(m) : "r"(prod));
                const half2 h2 = *reinterpret_cast<const half2*>(&m);
                const float2 f2 = __half22float2(h2);
                out_f16[out_idx] = __float2half((f2.x + f2.y) * scale);
            }
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_exl3_bias_trick_gemv_f16(
    const uint16_t* trellis_states,
    const void* x_f16,
    const void* suh_f16,
    const void* svh_f16,
    void* out_f16,
    int32_t batch_size,
    int32_t m_dim,
    int32_t k_dim,
    float global_scale,
    es_stream_t stream)
{
    if (trellis_states == nullptr || x_f16 == nullptr || out_f16 == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || m_dim <= 0 || k_dim <= 0 || (k_dim & 1) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t total_warps = batch_size * m_dim;
    constexpr int kWarpsPerBlock = 8;
    const int32_t grid = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    exl3_bias_trick_gemv_f16_kernel<<<grid, kWarpsPerBlock * 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        trellis_states,
        static_cast<const half*>(x_f16),
        static_cast<const half*>(suh_f16),
        static_cast<const half*>(svh_f16),
        static_cast<half*>(out_f16),
        batch_size,
        m_dim,
        k_dim,
        global_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_ple_row_trellis_lookup_f16(
    const uint8_t* trellis_table,
    const int32_t* token_ids,
    const void* suh_f16,
    const void* svh_f16,
    void* out_f16,
    int32_t num_tokens,
    int32_t vocab_size,
    int32_t dim,
    int32_t bits_per_weight,
    int32_t codebook_id,
    es_stream_t stream)
{
    if (trellis_table == nullptr || token_ids == nullptr || out_f16 == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_tokens <= 0 || vocab_size <= 0 || dim <= 0 || (dim & 255) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t exlr8_kind = -1, exlr8_unit_bits = 0, exlr8_tile_words = 0;
    int32_t exlr8_tile_bytes = 0;
    if (codebook_id >= 6 && codebook_id <= 14) {
        if (!es_exlr8::resolve_width(codebook_id, bits_per_weight, &exlr8_kind, &exlr8_unit_bits, &exlr8_tile_words)) {
            return ES_ERR_INVALID_ARG;
        }
        exlr8_tile_bytes = 4 * exlr8_tile_words;
    } else if (bits_per_weight < 1 || bits_per_weight > 8 || (codebook_id != 0 && codebook_id != 1)) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t total_warps = num_tokens * (dim >> 7);
    constexpr int kWarpsPerBlock = 8;
    const int32_t grid = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    ple_row_trellis_lookup_f16_kernel<<<grid, kWarpsPerBlock * 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        trellis_table,
        token_ids,
        static_cast<const half*>(suh_f16),
        static_cast<const half*>(svh_f16),
        static_cast<half*>(out_f16),
        num_tokens,
        vocab_size,
        dim,
        bits_per_weight,
        codebook_id,
        exlr8_kind,
        exlr8_unit_bits,
        exlr8_tile_bytes);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_fused_res_rmsnorm_had128_nvfp4_f16(
    const void* x_f16,
    const void* residual_f16,
    const void* gamma_f16,
    void* residual_out_f16,
    uint8_t* out_nvfp4,
    uint8_t* out_scales,
    int32_t rows,
    int32_t cols,
    float eps,
    float global_scale,
    es_stream_t stream)
{
    if (x_f16 == nullptr || out_nvfp4 == nullptr || out_scales == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0 || cols <= 0 || (cols & 127) != 0 || cols > 16384) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t smem_bytes =
        static_cast<size_t>(kFusedHadQuantWarps * 128) * sizeof(float) +
        static_cast<size_t>(kFusedHadQuantWarps) * sizeof(float) +
        static_cast<size_t>(cols) * sizeof(half);
    fused_res_rmsnorm_had128_nvfp4_f16_kernel<<<rows, kFusedHadQuantThreads, smem_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(x_f16),
        static_cast<const half*>(residual_f16),
        static_cast<const half*>(gamma_f16),
        static_cast<half*>(residual_out_f16),
        out_nvfp4,
        out_scales,
        rows,
        cols,
        eps,
        global_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_quant_ue8m0x2_fp8_branchless_f16(
    const void* x_f16,
    uint8_t* out_fp8,
    uint8_t* out_ue8m0,
    int32_t rows,
    int32_t cols,
    int32_t round_mode,
    int32_t force_branchless,
    es_stream_t stream)
{
    if (x_f16 == nullptr || out_fp8 == nullptr || out_ue8m0 == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0 || cols <= 0 || (cols & 31) != 0 || (round_mode != 0 && round_mode != 1)) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t blocks_per_row = cols >> 5;
    const int32_t pairs_per_row = (blocks_per_row + 1) >> 1;
    const int32_t total_warps = rows * pairs_per_row;
    constexpr int kWarpsPerBlock = 8;
    const int32_t grid = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    quant_ue8m0x2_fp8_branchless_f16_kernel<<<grid, kWarpsPerBlock * 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(x_f16),
        out_fp8,
        out_ue8m0,
        rows,
        cols,
        round_mode,
        force_branchless);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_micro_dequant_f16(
    const uint8_t* src_bytes,
    void* out_f16,
    int32_t num_elems,
    int32_t mode,
    float scale,
    es_stream_t stream)
{
    if (src_bytes == nullptr || out_f16 == nullptr || num_elems <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (mode < 0 || mode > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (mode == 2) {
        if ((num_elems & 255) != 0) return ES_ERR_INVALID_ARG;
        const int32_t total_warps = num_elems >> 8;
        constexpr int kWarpsPerBlock = 8;
        const int32_t grid = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
        micro_dequant_f16_kernel<<<grid, kWarpsPerBlock * 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            src_bytes, static_cast<half*>(out_f16), num_elems, mode, scale);
    } else {
        if ((num_elems & 3) != 0) return ES_ERR_INVALID_ARG;
        const int32_t total_threads = num_elems >> 2;
        constexpr int kThreads = 256;
        const int32_t grid = (total_threads + kThreads - 1) / kThreads;
        micro_dequant_f16_kernel<<<grid, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            src_bytes, static_cast<half*>(out_f16), num_elems, mode, scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
