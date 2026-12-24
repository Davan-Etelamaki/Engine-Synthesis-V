// Sub-warp Short-K BF16 GEMV, SoA Q4_0/Q3 __dp4a GEMV, and Branchless Ternary BF16 GEMV.
// Zero __constant__ LUTs, zero static per-device globals, zero thread_local scratch.
// Portable across sm_87, sm_89, and sm_120a with STACK:0 LOCAL:0 register usage.

#include "es_kernels/es_gemv_moe_synth.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// ============================================================================
// Device Bitwise Decode Primitives (Zero Branches, Zero LUTs)
// ============================================================================

// Branchless 4-lane unsigned [0..15] -> signed [-8..+7] int8x4 unpack.
__device__ __forceinline__ int32_t unpack_q4_signed_x4(uint32_t u) {
    uint32_t s = ((u | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
    return static_cast<int32_t>(s);
}

// Branchless 4-lane unsigned [0..7] -> signed [-4..+3] int8x4 unpack.
__device__ __forceinline__ int32_t unpack_q3_signed_x4(uint32_t u) {
    uint32_t s = ((u | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
    return static_cast<int32_t>(s);
}

// Branchless 2-bit ternary BF16-pair decode atom:
//   nib[1:0] -> low BF16, nib[3:2] -> high BF16.
//   00 -> 0x0000 (0.0), 01 -> 0x3F80 (+1.0), 11 -> 0xBF80 (-1.0), 10 -> 0x0000 (0.0).
__device__ __forceinline__ uint32_t decode_ternary_bf16x2_bits(uint32_t nib) {
    const uint32_t b0_pair = (nib & 1u) | ((nib & 4u) << 14);
    const uint32_t b1_pair = ((nib & 2u) >> 1) | ((nib & 8u) << 13);
    const uint32_t mag_pair = b0_pair * 0x3F80u;
    const uint32_t sgn_pair = (b1_pair & b0_pair) << 15;
    return mag_pair | sgn_pair;
}

__device__ __forceinline__ float dot_bf16x2_f32(uint32_t w_pair, uint32_t x_pair) {
    const __nv_bfloat162 wb = *reinterpret_cast<const __nv_bfloat162*>(&w_pair);
    const __nv_bfloat162 xb = *reinterpret_cast<const __nv_bfloat162*>(&x_pair);
    const float2 wf = __bfloat1622float2(wb);
    const float2 xf = __bfloat1622float2(xb);
    return fmaf(wf.x, xf.x, wf.y * xf.y);
}

// ============================================================================
// 1. 4-Rows/Warp x 8-Lanes/Row Short-K Sub-Warp BF16->FP32 GEMV
// ============================================================================

__global__ void __launch_bounds__(128) gemv_shortk_subwarp_f32_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in)
{
    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid >> 5;
    const int32_t lane_id = tid & 31;
    const int32_t sub_row = lane_id >> 3;   // 0..3 (4 rows per warp)
    const int32_t sub_lane = lane_id & 7;   // 0..7 (8 lanes per row)
    const int32_t warps_per_block = blockDim.x >> 5;
    const int32_t row = (blockIdx.x * warps_per_block + warp_id) * 4 + sub_row;
    const int32_t b = blockIdx.y;

    float acc = 0.0f;
    if (b < bsz && row < n_out) {
        const __nv_bfloat16* w_row = w_bf16 + static_cast<size_t>(row) * static_cast<size_t>(n_in);
        const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(b) * static_cast<size_t>(n_in);

        const bool aligned4 =
            (((reinterpret_cast<uintptr_t>(w_row) | reinterpret_cast<uintptr_t>(x_row)) & 3u) == 0u);
        const int32_t n_pairs = n_in >> 1;

        if (aligned4) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row);
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_row);
            for (int32_t p = sub_lane; p < n_pairs; p += 8) {
                acc += dot_bf16x2_f32(w32[p], x32[p]);
            }
            if ((n_in & 1) != 0 && sub_lane == 0) {
                const int32_t last = n_in - 1;
                acc = fmaf(__bfloat162float(w_row[last]), __bfloat162float(x_row[last]), acc);
            }
        } else {
            for (int32_t k = sub_lane; k < n_in; k += 8) {
                acc = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x_row[k]), acc);
            }
        }
    }

    // Width-8 sub-warp butterfly reduction across all 32 lanes (4 independent rows).
    acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);

    if (b < bsz && row < n_out && sub_lane == 0) {
        out_f32[static_cast<size_t>(b) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] = acc;
    }
}

// ============================================================================
// 2. SoA [qs | d] Q4_0 LDG.128 + __dp4a GEMV (1 Warp / Row, Group = 32)
// ============================================================================

__global__ void __launch_bounds__(128) gemv_q4_soa_dp4a_f32_kernel(
    const uint8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d_f16,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d_f32,
    float* __restrict__ out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_groups)
{
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane_id = threadIdx.x & 31;
    const int32_t warps_per_block = blockDim.x >> 5;
    const int32_t row = blockIdx.x * warps_per_block + warp_id;
    const int32_t b = blockIdx.y;

    float acc = 0.0f;
    if (b < bsz && row < n_out) {
        const size_t row_grp_base = static_cast<size_t>(row) * static_cast<size_t>(n_groups);
        const size_t b_grp_base = static_cast<size_t>(b) * static_cast<size_t>(n_groups);
        const uint4* w_qs_v4 = reinterpret_cast<const uint4*>(w_qs + row_grp_base * 16u);
        const uint4* x_q8_v4 = reinterpret_cast<const uint4*>(x_q8 + b_grp_base * 32u);
        const __half* wd_row = w_d_f16 + row_grp_base;
        const float* xd_row = x_d_f32 + b_grp_base;

        for (int32_t g = lane_id; g < n_groups; g += 32) {
            // Single LDG.128 loads 32 packed 4-bit weights.
            const uint4 qv = w_qs_v4[g];
            // Two LDG.128 loads for 32 int8 activations.
            const uint4 xv0 = x_q8_v4[g * 2];
            const uint4 xv1 = x_q8_v4[g * 2 + 1];

            int32_t dot = 0;
            dot = __dp4a(unpack_q4_signed_x4(qv.x & 0x0F0F0F0Fu), static_cast<int32_t>(xv0.x), dot);
            dot = __dp4a(unpack_q4_signed_x4(qv.y & 0x0F0F0F0Fu), static_cast<int32_t>(xv0.y), dot);
            dot = __dp4a(unpack_q4_signed_x4(qv.z & 0x0F0F0F0Fu), static_cast<int32_t>(xv0.z), dot);
            dot = __dp4a(unpack_q4_signed_x4(qv.w & 0x0F0F0F0Fu), static_cast<int32_t>(xv0.w), dot);

            dot = __dp4a(unpack_q4_signed_x4((qv.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv1.x), dot);
            dot = __dp4a(unpack_q4_signed_x4((qv.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv1.y), dot);
            dot = __dp4a(unpack_q4_signed_x4((qv.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv1.z), dot);
            dot = __dp4a(unpack_q4_signed_x4((qv.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xv1.w), dot);

            const float scale = __half2float(wd_row[g]) * xd_row[g];
            acc = fmaf(static_cast<float>(dot), scale, acc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (b < bsz && row < n_out && lane_id == 0) {
        out_f32[static_cast<size_t>(b) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] = acc;
    }
}

// ============================================================================
// 3. SoA 3-Bit Signed [-4..+3] __dp4a GEMV (Branchless 3-Bit Unpack)
// ============================================================================

__global__ void __launch_bounds__(128) gemv_q3_soa_dp4a_f32_kernel(
    const uint32_t* __restrict__ w_q3,
    const __half* __restrict__ w_d_f16,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d_f32,
    float* __restrict__ out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_groups)
{
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane_id = threadIdx.x & 31;
    const int32_t warps_per_block = blockDim.x >> 5;
    const int32_t row = blockIdx.x * warps_per_block + warp_id;
    const int32_t b = blockIdx.y;

    float acc = 0.0f;
    if (b < bsz && row < n_out) {
        const size_t row_grp_base = static_cast<size_t>(row) * static_cast<size_t>(n_groups);
        const size_t b_grp_base = static_cast<size_t>(b) * static_cast<size_t>(n_groups);
        const uint32_t* w3_row = w_q3 + row_grp_base * 3u;
        const uint4* x_q8_v4 = reinterpret_cast<const uint4*>(x_q8 + b_grp_base * 32u);
        const __half* wd_row = w_d_f16 + row_grp_base;
        const float* xd_row = x_d_f32 + b_grp_base;

        for (int32_t g = lane_id; g < n_groups; g += 32) {
            const uint32_t w0 = w3_row[g * 3 + 0];
            const uint32_t w1 = w3_row[g * 3 + 1];
            const uint32_t w2 = w3_row[g * 3 + 2];
            const uint4 xv0 = x_q8_v4[g * 2];
            const uint4 xv1 = x_q8_v4[g * 2 + 1];

            int32_t dot = 0;
            const uint32_t u0 = (w0 & 0x03030303u) | ((w2 & 0x01010101u) << 2);
            const uint32_t u1 = ((w0 >> 2) & 0x03030303u) | (((w2 >> 1) & 0x01010101u) << 2);
            const uint32_t u2 = ((w0 >> 4) & 0x03030303u) | (((w2 >> 2) & 0x01010101u) << 2);
            const uint32_t u3 = ((w0 >> 6) & 0x03030303u) | (((w2 >> 3) & 0x01010101u) << 2);

            dot = __dp4a(unpack_q3_signed_x4(u0), static_cast<int32_t>(xv0.x), dot);
            dot = __dp4a(unpack_q3_signed_x4(u1), static_cast<int32_t>(xv0.y), dot);
            dot = __dp4a(unpack_q3_signed_x4(u2), static_cast<int32_t>(xv0.z), dot);
            dot = __dp4a(unpack_q3_signed_x4(u3), static_cast<int32_t>(xv0.w), dot);

            const uint32_t u4 = (w1 & 0x03030303u) | (((w2 >> 4) & 0x01010101u) << 2);
            const uint32_t u5 = ((w1 >> 2) & 0x03030303u) | (((w2 >> 5) & 0x01010101u) << 2);
            const uint32_t u6 = ((w1 >> 4) & 0x03030303u) | (((w2 >> 6) & 0x01010101u) << 2);
            const uint32_t u7 = ((w1 >> 6) & 0x03030303u) | (((w2 >> 7) & 0x01010101u) << 2);

            dot = __dp4a(unpack_q3_signed_x4(u4), static_cast<int32_t>(xv1.x), dot);
            dot = __dp4a(unpack_q3_signed_x4(u5), static_cast<int32_t>(xv1.y), dot);
            dot = __dp4a(unpack_q3_signed_x4(u6), static_cast<int32_t>(xv1.z), dot);
            dot = __dp4a(unpack_q3_signed_x4(u7), static_cast<int32_t>(xv1.w), dot);

            const float scale = __half2float(wd_row[g]) * xd_row[g];
            acc = fmaf(static_cast<float>(dot), scale, acc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (b < bsz && row < n_out && lane_id == 0) {
        out_f32[static_cast<size_t>(b) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] = acc;
    }
}

// ============================================================================
// 4. Branchless 2-Bit Ternary BF16-Pair Decode GEMV
// ============================================================================

__global__ void __launch_bounds__(128) gemv_ternary_bf16_f32_kernel(
    const uint8_t* __restrict__ w_packed_2b,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in)
{
    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane_id = threadIdx.x & 31;
    const int32_t warps_per_block = blockDim.x >> 5;
    const int32_t row = blockIdx.x * warps_per_block + warp_id;
    const int32_t b = blockIdx.y;

    float acc = 0.0f;
    if (b < bsz && row < n_out) {
        const int32_t n_bytes = n_in >> 2;
        const uint8_t* w_row = w_packed_2b + static_cast<size_t>(row) * static_cast<size_t>(n_bytes);
        const uint32_t* x_pairs =
            reinterpret_cast<const uint32_t*>(x_bf16 + static_cast<size_t>(b) * static_cast<size_t>(n_in));

        const int32_t n_u32 = n_bytes >> 2;
        const bool aligned_w = ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u);
        if (aligned_w && n_u32 > 0) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row);
            for (int32_t idx = lane_id; idx < n_u32; idx += 32) {
                const uint32_t word = w32[idx];
                const int32_t p_base = idx * 8;
                #pragma unroll
                for (int32_t s = 0; s < 8; ++s) {
                    const uint32_t nib = (word >> (s * 4)) & 0xFu;
                    const uint32_t w_bf16x2 = decode_ternary_bf16x2_bits(nib);
                    acc += dot_bf16x2_f32(w_bf16x2, x_pairs[p_base + s]);
                }
            }
            const int32_t rem_start = n_u32 * 4;
            for (int32_t bi = rem_start + lane_id; bi < n_bytes; bi += 32) {
                const uint32_t byte_val = w_row[bi];
                const uint32_t w0 = decode_ternary_bf16x2_bits(byte_val & 0xFu);
                const uint32_t w1 = decode_ternary_bf16x2_bits((byte_val >> 4) & 0xFu);
                acc += dot_bf16x2_f32(w0, x_pairs[bi * 2]);
                acc += dot_bf16x2_f32(w1, x_pairs[bi * 2 + 1]);
            }
        } else {
            for (int32_t bi = lane_id; bi < n_bytes; bi += 32) {
                const uint32_t byte_val = w_row[bi];
                const uint32_t w0 = decode_ternary_bf16x2_bits(byte_val & 0xFu);
                const uint32_t w1 = decode_ternary_bf16x2_bits((byte_val >> 4) & 0xFu);
                acc += dot_bf16x2_f32(w0, x_pairs[bi * 2]);
                acc += dot_bf16x2_f32(w1, x_pairs[bi * 2 + 1]);
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (b < bsz && row < n_out && lane_id == 0) {
        const float sc = (row_scales != nullptr) ? row_scales[row] : 1.0f;
        out_f32[static_cast<size_t>(b) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] = acc * sc;
    }
}

}  // namespace

// ============================================================================
// C ABI Launchers
// ============================================================================

extern "C" es_status_t es_gemv_shortk_subwarp_f32(
    const void* w_bf16,
    const void* x_bf16,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream)
{
    if (!w_bf16 || !x_bf16 || !out_f32 || bsz <= 0 || bsz > 65535 || n_out <= 0 || n_in <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t threads = 128;
    const int32_t rows_per_block = (threads >> 5) * 4;  // 16 rows/block
    const dim3 grid((n_out + rows_per_block - 1) / rows_per_block, static_cast<uint32_t>(bsz), 1u);
    gemv_shortk_subwarp_f32_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        out_f32,
        bsz,
        n_out,
        n_in);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_gemv_q4_soa_dp4a_f32(
    const uint8_t* w_qs,
    const void* w_d_f16,
    const int8_t* x_q8,
    const float* x_d_f32,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream)
{
    if (!w_qs || !w_d_f16 || !x_q8 || !x_d_f32 || !out_f32 ||
        bsz <= 0 || bsz > 65535 || n_out <= 0 || n_in <= 0 || (n_in & 31) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (((reinterpret_cast<uintptr_t>(w_qs) | reinterpret_cast<uintptr_t>(x_q8)) & 15u) != 0u) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t n_groups = n_in >> 5;
    const int32_t threads = 128;
    const int32_t warps_per_block = threads >> 5;
    const dim3 grid((n_out + warps_per_block - 1) / warps_per_block, static_cast<uint32_t>(bsz), 1u);
    gemv_q4_soa_dp4a_f32_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        w_qs,
        reinterpret_cast<const __half*>(w_d_f16),
        x_q8,
        x_d_f32,
        out_f32,
        bsz,
        n_out,
        n_groups);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_gemv_q3_soa_dp4a_f32(
    const uint32_t* w_q3,
    const void* w_d_f16,
    const int8_t* x_q8,
    const float* x_d_f32,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream)
{
    if (!w_q3 || !w_d_f16 || !x_q8 || !x_d_f32 || !out_f32 ||
        bsz <= 0 || bsz > 65535 || n_out <= 0 || n_in <= 0 || (n_in & 31) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((reinterpret_cast<uintptr_t>(x_q8) & 15u) != 0u) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t n_groups = n_in >> 5;
    const int32_t threads = 128;
    const int32_t warps_per_block = threads >> 5;
    const dim3 grid((n_out + warps_per_block - 1) / warps_per_block, static_cast<uint32_t>(bsz), 1u);
    gemv_q3_soa_dp4a_f32_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        w_q3,
        reinterpret_cast<const __half*>(w_d_f16),
        x_q8,
        x_d_f32,
        out_f32,
        bsz,
        n_out,
        n_groups);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_gemv_ternary_bf16_f32(
    const uint8_t* w_packed_2b,
    const float* row_scales,
    const void* x_bf16,
    float* out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_in,
    es_stream_t stream)
{
    if (!w_packed_2b || !x_bf16 || !out_f32 ||
        bsz <= 0 || bsz > 65535 || n_out <= 0 || n_in <= 0 || (n_in & 3) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((reinterpret_cast<uintptr_t>(x_bf16) & 3u) != 0u) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t threads = 128;
    const int32_t warps_per_block = threads >> 5;
    const dim3 grid((n_out + warps_per_block - 1) / warps_per_block, static_cast<uint32_t>(bsz), 1u);
    gemv_ternary_bf16_f32_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        w_packed_2b,
        row_scales,
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        out_f32,
        bsz,
        n_out,
        n_in);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
