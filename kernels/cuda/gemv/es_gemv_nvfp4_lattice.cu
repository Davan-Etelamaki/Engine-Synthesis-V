// NVFP4 16-instruction register decode, MXFP8 bit-reinterpretation to BF16,
// bit-exact IEEE div_cap (x / 25.0f), padded-SMEM (stride=9) 2D register-tiled
// __dp4a Q4_0 prefill MMQ, and 9-step branchless 16D integer lattice unranker.
// Zero __constant__ LUTs, zero static per-device globals, zero thread_local scratch.
// Portable across sm_87, sm_89, and sm_120a with STACK:0 LOCAL:0 register usage.

#include "es_kernels/es_gemv_moe_gap.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

namespace {

// ============================================================================
// Compile-Time Z^4 Energy-Shell Table (512 Lattice Points, ||v||^2 <= 10)
// Stored in __device__ const (L1/RO-cache), never __constant__.
// ============================================================================

struct Z4LatticeData {
    uint32_t packed_pts[512];
    uint32_t default_cdf[512];
};

constexpr Z4LatticeData build_z4_lattice_data() {
    Z4LatticeData data{};
    int count = 0;
    uint32_t running_cdf = 0u;
    for (int energy = 0; energy <= 10 && count < 512; ++energy) {
        const uint32_t weight = static_cast<uint32_t>(16 - energy);
        for (int v0 = -3; v0 <= 3 && count < 512; ++v0) {
            const int e0 = v0 * v0;
            if (e0 > energy) continue;
            for (int v1 = -3; v1 <= 3 && count < 512; ++v1) {
                const int e1 = e0 + v1 * v1;
                if (e1 > energy) continue;
                for (int v2 = -3; v2 <= 3 && count < 512; ++v2) {
                    const int e2 = e1 + v2 * v2;
                    if (e2 > energy) continue;
                    for (int v3 = -3; v3 <= 3 && count < 512; ++v3) {
                        if (e2 + v3 * v3 == energy) {
                            const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v0)));
                            const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v1)));
                            const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v2)));
                            const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v3)));
                            data.packed_pts[count] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                            data.default_cdf[count] = running_cdf;
                            running_cdf += weight;
                            ++count;
                        }
                    }
                }
            }
        }
    }
    return data;
}

__device__ const Z4LatticeData kZ4Lattice = build_z4_lattice_data();

// ============================================================================
// 1. 16-Instruction NVFP4 Register Decode (8 E2M1 Nibbles -> 4 half2)
// ============================================================================

// Decodes two E2M1 nibbles packed in low byte (bits [3:0] and [7:4]) into half2:
//   mag[2:0] -> bits [11:9] (subnormal for mag=1, normal 2^-14 scaled for mag=2..7)
//   sgn[3]   -> bit 15
//   hmul2 by 16384.0h (2^14, 0x74007400) yields exact IEEE FP16 E2M1 values.
__device__ __forceinline__ __half2 decode_nvfp4_pair_f16(uint32_t byte_val, __half2 scale_2p14) {
    const uint32_t lo_raw = ((byte_val & 0x00000007u) << 9) | ((byte_val & 0x00000008u) << 12);
    const uint32_t hi_raw = ((byte_val & 0x00000070u) << 21) | ((byte_val & 0x00000080u) << 24);
    const uint32_t raw_h2 = lo_raw | hi_raw;
    const __half2 h2 = *reinterpret_cast<const __half2*>(&raw_h2);
    return __hmul2(h2, scale_2p14);
}

__global__ void __launch_bounds__(256) nvfp4_decode16_f16_kernel(
    const uint32_t* __restrict__ packed_u32,
    const __half* __restrict__ scales_f16,
    __half2* __restrict__ out_h2,
    int32_t num_u32)
{
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_u32) return;

    const uint32_t q = packed_u32[idx];
    const uint32_t c16384_bits = 0x74007400u;
    const __half2 c16384 = *reinterpret_cast<const __half2*>(&c16384_bits);

    __half2 h0 = decode_nvfp4_pair_f16(q, c16384);
    __half2 h1 = decode_nvfp4_pair_f16(q >> 8, c16384);
    __half2 h2 = decode_nvfp4_pair_f16(q >> 16, c16384);
    __half2 h3 = decode_nvfp4_pair_f16(q >> 24, c16384);

    if (scales_f16 != nullptr) {
        // 16 elements per scale block = 2 uint32_t words per scale.
        const __half2 s = __half2half2(scales_f16[idx >> 1]);
        h0 = __hmul2(h0, s);
        h1 = __hmul2(h1, s);
        h2 = __hmul2(h2, s);
        h3 = __hmul2(h3, s);
    }

    const int32_t base = idx << 2;
    out_h2[base + 0] = h0;
    out_h2[base + 1] = h1;
    out_h2[base + 2] = h2;
    out_h2[base + 3] = h3;
}

// ============================================================================
// 2. OCP MXFP8 (E4M3FN + E8M0) Bit-Reinterpretation Decoder to BF16
// ============================================================================

__device__ __forceinline__ uint16_t decode_mxfp8_elem_to_bf16_bits(uint8_t x, uint8_t u_scale) {
    const uint16_t sgn = static_cast<uint16_t>((x & 0x80u) << 8);
    const uint32_t abs_x = static_cast<uint32_t>(x & 0x7Fu);

    // Flush E8M0 NaN (0xFF) or E4M3FN NaN (0x7F) cleanly to +0.0.
    if (u_scale == 0xFFu || abs_x == 0x7Fu) {
        return 0x0000u;
    }
    // Exact signed zero.
    if (abs_x == 0u) {
        return sgn;
    }

    const uint32_t e_fp8 = abs_x >> 3;
    const uint32_t m_fp8 = abs_x & 7u;

    int32_t e_bf16;
    uint32_t m_bf16;
    if (e_fp8 != 0u) {
        // Normal E4M3FN: (-1)^s * 2^(e_fp8 - 7) * (1 + m/8) * 2^(u_scale - 127)
        // BF16 biased exp = (e_fp8 - 7) + (u_scale - 127) + 127 = e_fp8 + u_scale - 7
        e_bf16 = static_cast<int32_t>(e_fp8) + static_cast<int32_t>(u_scale) - 7;
        m_bf16 = m_fp8 << 4;
    } else {
        // Subnormal E4M3FN: m in 1..7 -> value = m * 2^-9
        const int32_t lz = __clz(m_fp8) - 29;  // 0 for 4..7, 1 for 2..3, 2 for 1
        e_bf16 = static_cast<int32_t>(u_scale) - 7 - lz;
        m_bf16 = ((m_fp8 << (lz + 1)) & 7u) << 4;
    }

    if (e_bf16 >= 255) {
        return static_cast<uint16_t>(sgn | 0x7F80u);
    }
    if (e_bf16 >= 1) {
        return static_cast<uint16_t>(sgn | (static_cast<uint32_t>(e_bf16) << 7) | m_bf16);
    }

    // BF16 subnormal / underflow with IEEE round-to-nearest-even.
    const int32_t shift = 1 - e_bf16;  // >= 1
    if (shift >= 9) {
        return sgn;
    }
    const uint32_t sig = 0x80u | m_bf16;
    const uint32_t q = sig >> shift;
    const uint32_t rem = sig & ((1u << shift) - 1u);
    const uint32_t half_way = 1u << (shift - 1);
    const uint32_t inc = (rem > half_way || (rem == half_way && (q & 1u))) ? 1u : 0u;
    return static_cast<uint16_t>(sgn | (q + inc));
}

__global__ void __launch_bounds__(256) mxfp8_decode_bf16_kernel(
    const uint8_t* __restrict__ data_e4m3,
    const uint8_t* __restrict__ scales_e8m0,
    uint16_t* __restrict__ out_bf16,
    int32_t total_elems)
{
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;

    const uint8_t u_scale = scales_e8m0[idx >> 5];
    out_bf16[idx] = decode_mxfp8_elem_to_bf16_bits(data_e4m3[idx], u_scale);
}

// ============================================================================
// 3. Bit-Exact IEEE div_cap (x / 25.0f)
// ============================================================================

__device__ __forceinline__ float div_cap_25_f32_op(float x) {
    const float q = __fmul_rn(x, 0.04f);
    const float r = fmaxf(fmaf(q, 25.0f, -x), -FLT_MAX);
    return fmaf(-r, 0.04f, q);
}

__global__ void __launch_bounds__(256) div_cap_25_f32_kernel(
    const float* __restrict__ in_f32,
    float* __restrict__ out_f32,
    int32_t n)
{
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out_f32[idx] = div_cap_25_f32_op(in_f32[idx]);
    }
}

// ============================================================================
// 4. Padded-SMEM (stride=9) 2D Register-Tiled __dp4a Q4_0 Prefill MMQ
//    Tile: BN=64 x BM=32, 128 threads/block, 4x4 register tile per thread
// ============================================================================

__device__ __forceinline__ int32_t unpack_q4_signed_x4(uint32_t u) {
    const uint32_t s = ((u | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
    return static_cast<int32_t>(s);
}

__global__ void __launch_bounds__(128) mmq_q4_soa_smem9_f32_kernel(
    const uint8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d_f16,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d_f32,
    float* __restrict__ out_f32,
    int32_t bsz,
    int32_t n_out,
    int32_t n_groups)
{
    // Stride-9 padded SMEM: cols 0..7 = 8 int8x4 words (32 elems), col 8 = float scale.
    // gcd(9, 32) == 1 => zero shared-memory bank conflicts across rows.
    __shared__ uint32_t smem_w[64][9];
    __shared__ uint32_t smem_x[32][9];

    const int32_t tid = threadIdx.x;       // 0..127
    const int32_t tn = tid & 15;           // 0..15 (4 rows: tn + 0,16,32,48)
    const int32_t tm = tid >> 4;           // 0..7  (4 cols: tm + 0,8,16,24)

    const int32_t block_n = blockIdx.x * 64;
    const int32_t block_m = blockIdx.y * 32;

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    const size_t w_row_stride_u4 = static_cast<size_t>(n_groups);
    const size_t x_row_stride_u4 = static_cast<size_t>(n_groups) * 2u;

    for (int32_t g = 0; g < n_groups; ++g) {
        // Cooperative load: threads 0..63 load smem_w[64][9], threads 64..95 load smem_x[32][9].
        if (tid < 64) {
            const int32_t row_n = block_n + tid;
            if (row_n < n_out) {
                const uint4* w_u4_ptr = reinterpret_cast<const uint4*>(w_qs);
                const uint4 qv = w_u4_ptr[static_cast<size_t>(row_n) * w_row_stride_u4 + static_cast<size_t>(g)];
                smem_w[tid][0] = static_cast<uint32_t>(unpack_q4_signed_x4(qv.x & 0x0F0F0F0Fu));
                smem_w[tid][1] = static_cast<uint32_t>(unpack_q4_signed_x4(qv.y & 0x0F0F0F0Fu));
                smem_w[tid][2] = static_cast<uint32_t>(unpack_q4_signed_x4(qv.z & 0x0F0F0F0Fu));
                smem_w[tid][3] = static_cast<uint32_t>(unpack_q4_signed_x4(qv.w & 0x0F0F0F0Fu));
                smem_w[tid][4] = static_cast<uint32_t>(unpack_q4_signed_x4((qv.x >> 4) & 0x0F0F0F0Fu));
                smem_w[tid][5] = static_cast<uint32_t>(unpack_q4_signed_x4((qv.y >> 4) & 0x0F0F0F0Fu));
                smem_w[tid][6] = static_cast<uint32_t>(unpack_q4_signed_x4((qv.z >> 4) & 0x0F0F0F0Fu));
                smem_w[tid][7] = static_cast<uint32_t>(unpack_q4_signed_x4((qv.w >> 4) & 0x0F0F0F0Fu));
                const float wd = __half2float(w_d_f16[static_cast<size_t>(row_n) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)]);
                smem_w[tid][8] = __float_as_uint(wd);
            } else {
                #pragma unroll
                for (int k = 0; k < 9; ++k) smem_w[tid][k] = 0u;
            }
        } else if (tid < 96) {
            const int32_t local_m = tid - 64;
            const int32_t row_m = block_m + local_m;
            if (row_m < bsz) {
                const uint4* x_u4_ptr = reinterpret_cast<const uint4*>(x_q8);
                const size_t x_off = static_cast<size_t>(row_m) * x_row_stride_u4 + static_cast<size_t>(g) * 2u;
                const uint4 xv0 = x_u4_ptr[x_off];
                const uint4 xv1 = x_u4_ptr[x_off + 1u];
                smem_x[local_m][0] = xv0.x;
                smem_x[local_m][1] = xv0.y;
                smem_x[local_m][2] = xv0.z;
                smem_x[local_m][3] = xv0.w;
                smem_x[local_m][4] = xv1.x;
                smem_x[local_m][5] = xv1.y;
                smem_x[local_m][6] = xv1.z;
                smem_x[local_m][7] = xv1.w;
                const float xd = x_d_f32[static_cast<size_t>(row_m) * static_cast<size_t>(n_groups) + static_cast<size_t>(g)];
                smem_x[local_m][8] = __float_as_uint(xd);
            } else {
                #pragma unroll
                for (int k = 0; k < 9; ++k) smem_x[local_m][k] = 0u;
            }
        }
        __syncthreads();

        int32_t idot[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                idot[r][c] = 0;
            }
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int32_t wv[4];
            int32_t xv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                wv[r] = static_cast<int32_t>(smem_w[tn + r * 16][k]);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                xv[c] = static_cast<int32_t>(smem_x[tm + c * 8][k]);
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    idot[r][c] = __dp4a(wv[r], xv[c], idot[r][c]);
                }
            }
        }

        float ws[4];
        float xs[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            ws[r] = __uint_as_float(smem_w[tn + r * 16][8]);
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            xs[c] = __uint_as_float(smem_x[tm + c * 8][8]);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[r][c] = fmaf(static_cast<float>(idot[r][c]), ws[r] * xs[c], acc[r][c]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int32_t row_m = block_m + tm + c * 8;
        if (row_m < bsz) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int32_t row_n = block_n + tn + r * 16;
                if (row_n < n_out) {
                    out_f32[static_cast<size_t>(row_m) * static_cast<size_t>(n_out) + static_cast<size_t>(row_n)] = acc[r][c];
                }
            }
        }
    }
}

// ============================================================================
// 5. 9-Step Branchless Bitwise Binary Search 16D Integer Lattice Unranker
// ============================================================================

__device__ __forceinline__ uint32_t bsearch9_branchless_u32(
    const uint32_t* __restrict__ cdf,
    uint32_t key)
{
    uint32_t idx = 0u;
    #pragma unroll
    for (uint32_t split = 256u; split > 0u; split >>= 1u) {
        const uint32_t cand = idx | split;
        idx = (key >= cdf[cand]) ? cand : idx;
    }
    return idx;
}

__global__ void __launch_bounds__(256) lattice16_unrank_i8_kernel(
    const uint64_t* __restrict__ ranks,
    const uint32_t* __restrict__ cdf_512,
    uint4* __restrict__ out_u4,
    int32_t num_blocks)
{
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;

    const uint32_t* cdf = (cdf_512 != nullptr) ? cdf_512 : kZ4Lattice.default_cdf;
    const uint64_t r = ranks[idx];

    const uint32_t q0 = bsearch9_branchless_u32(cdf, static_cast<uint32_t>(r & 0xFFFFull));
    const uint32_t q1 = bsearch9_branchless_u32(cdf, static_cast<uint32_t>((r >> 16) & 0xFFFFull));
    const uint32_t q2 = bsearch9_branchless_u32(cdf, static_cast<uint32_t>((r >> 32) & 0xFFFFull));
    const uint32_t q3 = bsearch9_branchless_u32(cdf, static_cast<uint32_t>((r >> 48) & 0xFFFFull));

    uint4 packed16;
    packed16.x = kZ4Lattice.packed_pts[q0];
    packed16.y = kZ4Lattice.packed_pts[q1];
    packed16.z = kZ4Lattice.packed_pts[q2];
    packed16.w = kZ4Lattice.packed_pts[q3];
    out_u4[idx] = packed16;
}

}  // namespace

// ============================================================================
// C ABI Launchers
// ============================================================================

extern "C" {

es_status_t es_nvfp4_decode16_f16(
    const uint8_t* packed_e2m1,
    const void* scales_f16,
    void* out_f16,
    int32_t num_elems,
    es_stream_t stream)
{
    if (packed_e2m1 == nullptr || out_f16 == nullptr || num_elems <= 0 || (num_elems & 15) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((reinterpret_cast<uintptr_t>(packed_e2m1) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_f16) & 3u) != 0u) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t num_u32 = num_elems >> 3;
    const int32_t threads = 256;
    const int32_t blocks = (num_u32 + threads - 1) / threads;
    nvfp4_decode16_f16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint32_t*>(packed_e2m1),
        reinterpret_cast<const __half*>(scales_f16),
        reinterpret_cast<__half2*>(out_f16),
        num_u32);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_mxfp8_decode_bf16(
    const uint8_t* data_e4m3,
    const uint8_t* scales_e8m0,
    void* out_bf16,
    int32_t num_blocks,
    es_stream_t stream)
{
    if (data_e4m3 == nullptr || scales_e8m0 == nullptr || out_bf16 == nullptr || num_blocks <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_blocks > (INT32_MAX / 32)) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t total_elems = num_blocks * 32;
    const int32_t threads = 256;
    const int32_t blocks = (total_elems + threads - 1) / threads;
    mxfp8_decode_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        data_e4m3,
        scales_e8m0,
        reinterpret_cast<uint16_t*>(out_bf16),
        total_elems);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_div_cap_25_f32(
    const float* in_f32,
    float* out_f32,
    int32_t n,
    es_stream_t stream)
{
    if (in_f32 == nullptr || out_f32 == nullptr || n <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    const int32_t blocks = (n + threads - 1) / threads;
    div_cap_25_f32_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        in_f32, out_f32, n);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_mmq_q4_soa_smem9_f32(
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
    if (w_qs == nullptr || w_d_f16 == nullptr || x_q8 == nullptr ||
        x_d_f32 == nullptr || out_f32 == nullptr ||
        bsz <= 0 || n_out <= 0 || n_in <= 0 || (n_in & 31) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((reinterpret_cast<uintptr_t>(w_qs) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q8) & 15u) != 0u) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t grid_x = (n_out + 63) / 64;
    const int32_t grid_y = (bsz + 31) / 32;
    if (grid_y > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(grid_y), 1u);
    mmq_q4_soa_smem9_f32_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        w_qs,
        reinterpret_cast<const __half*>(w_d_f16),
        x_q8,
        x_d_f32,
        out_f32,
        bsz,
        n_out,
        n_in >> 5);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lattice16_unrank_i8(
    const uint64_t* ranks,
    const uint32_t* cdf_512,
    int8_t* out_i8,
    int32_t num_blocks,
    es_stream_t stream)
{
    if (ranks == nullptr || out_i8 == nullptr || num_blocks <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((reinterpret_cast<uintptr_t>(out_i8) & 15u) != 0u) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    const int32_t blocks = (num_blocks + threads - 1) / threads;
    lattice16_unrank_i8_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        ranks,
        cdf_512,
        reinterpret_cast<uint4*>(out_i8),
        num_blocks);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
