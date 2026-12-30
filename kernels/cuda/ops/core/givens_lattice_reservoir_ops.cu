#include "es_kernels/ops.h"
#include "common/es_nvfp4_4over6.cuh"
#include "common/es_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int32_t kCacheLineU32 = 32; /* 128 bytes / 4 bytes */

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* ptr) {
    uint32_t val = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
    val = *reinterpret_cast<const volatile uint32_t*>(ptr);
    __threadfence();
#endif
    return val;
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_clamped(float v) {
    if (!(v == v) || v <= 0.0f) return 0u;
    float c = fminf(v, 448.0f);
    __nv_fp8_e4m3 f8(c);
    uint8_t code = (uint8_t)(f8.__x & 0x7Fu);
    if (code >= 0x7Fu) code = 0x7Eu;
    return code;
}

/* ============================================================================
 * 1. Epilogue-fused next-layer NVFP4 quantization + fmaf Hadamard with
 *    sub-CTA named bar.sync + late PDL synchronization + 128B-strided counters
 * ============================================================================ */

constexpr int32_t kEpiThreads = 256;
constexpr int32_t kEpiTileCols = 512; /* 2 elements per thread */

__global__ void epilogue_nextlayer_nvfp4_quant_f16_kernel(
    const float* __restrict__ acc_f32,
    const float* __restrict__ wcscales,
    const float* __restrict__ bias,
    const float* __restrict__ smooth_next,
    half* __restrict__ out_f16,
    uint8_t* __restrict__ out_q_e2m1,
    uint8_t* __restrict__ out_scales_e4m3,
    uint32_t* __restrict__ tile_counters,
    int32_t rows,
    int32_t cols,
    int32_t had_block_size,
    float global_scale)
{
    __shared__ float smem_had[kEpiTileCols];

    const int32_t row = (int32_t)blockIdx.y;
    const int32_t tile_col_base = (int32_t)blockIdx.x * kEpiTileCols;
    const int32_t tiles_per_row = (int32_t)gridDim.x;
    const int32_t tile_idx = row * tiles_per_row + (int32_t)blockIdx.x;
    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t lane = tid & 31;

    /* Prologue setup before late PDL wait */
    const int32_t c0 = tile_col_base + 2 * tid;
    const int32_t c1 = c0 + 1;
    const int64_t row_off = (int64_t)row * (int64_t)cols;
    uint32_t* my_counter = (tile_counters != nullptr)
        ? (tile_counters + (int64_t)(1 + tile_idx) * kCacheLineU32)
        : nullptr;

    /* Late PDL synchronization right before first global read of producer output */
    es_internal::es_pdl_wait();

    if (row >= rows) return;

    float v0 = 0.0f;
    float v1 = 0.0f;
    if (c0 < cols) {
        float x0 = acc_f32[row_off + c0];
        float sc0 = (wcscales != nullptr) ? wcscales[c0] : 1.0f;
        float b0 = (bias != nullptr) ? bias[c0] : 0.0f;
        v0 = fmaf(x0, sc0, b0);
        if (out_f16 != nullptr) {
            out_f16[row_off + c0] = __float2half_rn(v0);
        }
    }
    if (c1 < cols) {
        float x1 = acc_f32[row_off + c1];
        float sc1 = (wcscales != nullptr) ? wcscales[c1] : 1.0f;
        float b1 = (bias != nullptr) ? bias[c1] : 0.0f;
        v1 = fmaf(x1, sc1, b1);
        if (out_f16 != nullptr) {
            out_f16[row_off + c1] = __float2half_rn(v1);
        }
    }

    /* Optional multi-stage orthonormal Fast Hadamard Transform */
    if (had_block_size >= 16) {
        /* Stage 0: in-register butterfly (stride 1) */
        {
            float sum = v0 + v1;
            float diff = v0 - v1;
            v0 = sum;
            v1 = diff;
        }

        /* Warp-shuffle butterflies using branchless fmaf (strides 2, 4, 8, 16, 32) */
        const int32_t warp_partners = (had_block_size >= 64) ? 32 : (had_block_size >> 1);
        #pragma unroll
        for (int32_t partner = 1; partner < 32; partner <<= 1) {
            if (partner < warp_partners) {
                float sign = ((lane & partner) == 0) ? 1.0f : -1.0f;
                float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, partner);
                float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, partner);
                v0 = fmaf(v0, sign, o0);
                v1 = fmaf(v1, sign, o1);
            }
        }

        /* Cross-warp SMEM butterflies (CTA-uniform had_block_size > 64 reuses barrier 0) */
        if (had_block_size > 64) {
            const int32_t tile_threads = had_block_size >> 1; /* 64, 128, or 256 */
            const int32_t local_tid = tid & (tile_threads - 1);
            const int32_t sub_tile_id = tid / tile_threads;   /* 0..3 */
            const int32_t sub_base = sub_tile_id * had_block_size;

            for (int32_t stride = 64; stride < had_block_size; stride <<= 1) {
                smem_had[sub_base + 2 * local_tid] = v0;
                smem_had[sub_base + 2 * local_tid + 1] = v1;
                __syncthreads();

                int32_t partner_tid = local_tid ^ (stride >> 1);
                float sign = ((local_tid & (stride >> 1)) == 0) ? 1.0f : -1.0f;
                float o0 = smem_had[sub_base + 2 * partner_tid];
                float o1 = smem_had[sub_base + 2 * partner_tid + 1];
                v0 = fmaf(v0, sign, o0);
                v1 = fmaf(v1, sign, o1);
                __syncthreads();
            }
        }

        const float inv_sqrt_b = rsqrtf((float)had_block_size);
        v0 *= inv_sqrt_b;
        v1 *= inv_sqrt_b;
    }

    /* Next-layer smooth division + per-16-column NVFP4 quantization */
    if (c0 < cols && smooth_next != nullptr) {
        float s0 = smooth_next[c0];
        if (fabsf(s0) > 1e-12f) v0 /= s0;
    }
    if (c1 < cols && smooth_next != nullptr) {
        float s1 = smooth_next[c1];
        if (fabsf(s1) > 1e-12f) v1 /= s1;
    }

    float qv0 = (c0 < cols) ? (v0 * global_scale) : 0.0f;
    float qv1 = (c1 < cols) ? (v1 * global_scale) : 0.0f;

    /* 8 consecutive threads = 16 consecutive columns = 1 NVFP4 micro-block */
    float amax = fmaxf(fabsf(qv0), fabsf(qv1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    float raw_scale = es_internal::es_fdiv6_rn_fast(amax);
    if (raw_scale > 0.0f && raw_scale < 1e-12f) raw_scale = 1e-12f;
    uint8_t s_code = f32_to_ue4m3_clamped(raw_scale);
    float s_val = es_internal::es_nvfp4_ue4m3_to_f32(s_code);
    float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;

    uint8_t packed_e2m1 = es_internal::es_nvfp4_quant_e2m1x2(qv0 * inv_s, qv1 * inv_s);

    if (c0 < cols) {
        out_q_e2m1[row_off / 2 + (c0 >> 1)] = packed_e2m1;
        if ((lane & 7) == 0) {
            out_scales_e4m3[row_off / 16 + (c0 >> 4)] = s_code;
        }
    }

    /* 128B cache-line-separated tile completion counter + PDL completion trigger */
    if (my_counter != nullptr) {
        __syncthreads();
        if (tid == 0) {
            uint32_t prev = ld_acq_gpu_u32(my_counter);
            st_rel_gpu_u32(my_counter, prev + 1u);
        }
    }
    es_internal::es_pdl_trigger_block();
}

/* ============================================================================
 * 2. Reversible Givens rotation in FP32 SMEM + lop3 INT4 dequantization +
 *    MoE routed-expert active-token guard
 * ============================================================================ */

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

/* Dequantize 8 packed 4-bit unsigned nibbles [0..15] from a single uint32_t into
 * 8 symmetric signed FP16 values in {-8, -7, ..., +7} using lop3.b32 with zero
 * shift on the high nibbles. */
__device__ __forceinline__ void lop3_dequant_int4x8_to_f16(uint32_t q, half out[8]) {
    const uint32_t kMaskLo = 0x000F000Fu;
    const uint32_t kMaskHi = 0x00F000F0u;
    const uint32_t kExBias = 0x64006400u; /* {1024.0h, 1024.0h} */
    const uint32_t kSub8   = 0x64086408u; /* {1032.0h, 1032.0h} */
    const uint32_t kMul16  = 0x2C002C00u; /* {1/16, 1/16} */
    const uint32_t kSub72  = 0xD480D480u; /* {-72.0h, -72.0h} */

    const half2 h_sub8  = *reinterpret_cast<const half2*>(&kSub8);
    const half2 h_mul16 = *reinterpret_cast<const half2*>(&kMul16);
    const half2 h_sub72 = *reinterpret_cast<const half2*>(&kSub72);

    uint32_t lo04 = lop3_and_or(q, kMaskLo, kExBias);
    uint32_t hi15 = lop3_and_or(q, kMaskHi, kExBias);
    uint32_t q_s8 = q >> 8;
    uint32_t lo26 = lop3_and_or(q_s8, kMaskLo, kExBias);
    uint32_t hi37 = lop3_and_or(q_s8, kMaskHi, kExBias);

    half2 d04 = __hsub2(*reinterpret_cast<const half2*>(&lo04), h_sub8);
    half2 d15 = __hfma2(*reinterpret_cast<const half2*>(&hi15), h_mul16, h_sub72);
    half2 d26 = __hsub2(*reinterpret_cast<const half2*>(&lo26), h_sub8);
    half2 d37 = __hfma2(*reinterpret_cast<const half2*>(&hi37), h_mul16, h_sub72);

    out[0] = __low2half(d04);
    out[1] = __low2half(d15);
    out[2] = __low2half(d26);
    out[3] = __low2half(d37);
    out[4] = __high2half(d04);
    out[5] = __high2half(d15);
    out[6] = __high2half(d26);
    out[7] = __high2half(d37);
}

constexpr int32_t kGivensMaxGroup = 256;

__global__ void givens_rot_lop3_int4_dequant_f16_kernel(
    const uint32_t* __restrict__ in_int4_packed,
    const half* __restrict__ in_f16,
    const float* __restrict__ scales,
    const int32_t* __restrict__ pair_indices,
    const float* __restrict__ pair_angles,
    const float* __restrict__ dxxt_corr,
    const int32_t* __restrict__ active_mask,
    half* __restrict__ out_f16,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    int32_t k_rot,
    int32_t reverse,
    int32_t is_routed_expert)
{
    alignas(16) __shared__ float smem_grp[kGivensMaxGroup];

    const int32_t row = (int32_t)blockIdx.y;
    const int32_t grp = (int32_t)blockIdx.x;
    const int32_t tid = (int32_t)threadIdx.x;
    if (row >= rows) return;

    const int32_t col_base = grp * group_size;
    if (col_base >= cols) return;

    const int64_t row_off = (int64_t)row * (int64_t)cols;

    /* Inactive token guard */
    if (active_mask != nullptr && active_mask[row] == 0) {
        for (int32_t i = tid; i < group_size; i += (int32_t)blockDim.x) {
            out_f16[row_off + col_base + i] = __float2half_rn(0.0f);
        }
        return;
    }

    const int32_t num_groups = cols / group_size;
    const float grp_scale = (scales != nullptr)
        ? scales[(int64_t)row * num_groups + grp]
        : 1.0f;

    /* Load / dequantize into FP32 SMEM workspace (single FP16 round on store) */
    if (in_int4_packed != nullptr) {
        const int32_t words_per_grp = group_size / 8;
        const int64_t word_base = (int64_t)row * (cols / 8) + (int64_t)grp * words_per_grp;
        for (int32_t w = tid; w < words_per_grp; w += (int32_t)blockDim.x) {
            uint32_t q = in_int4_packed[word_base + w];
            half dq[8];
            lop3_dequant_int4x8_to_f16(q, dq);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem_grp[w * 8 + j] = __half2float(dq[j]) * grp_scale;
            }
        }
    } else {
        for (int32_t i = tid; i < group_size; i += (int32_t)blockDim.x) {
            smem_grp[i] = __half2float(in_f16[row_off + col_base + i]) * grp_scale;
        }
    }
    __syncthreads();

    /* Asymmetric calibration correction: strictly zeroed for routed MoE experts */
    if (dxxt_corr != nullptr && is_routed_expert == 0) {
        for (int32_t i = tid; i < group_size; i += (int32_t)blockDim.x) {
            smem_grp[i] += dxxt_corr[col_base + i];
        }
        __syncthreads();
    }

    /* Reversible Givens pair rotations accumulated purely in FP32 SMEM */
    if (k_rot > 0 && pair_indices != nullptr && pair_angles != nullptr) {
        const int32_t half_g = group_size >> 1;
        const int32_t r_start = (reverse != 0) ? (k_rot - 1) : 0;
        const int32_t r_step  = (reverse != 0) ? -1 : 1;

        for (int32_t step = 0; step < k_rot; ++step) {
            const int32_t r = r_start + step * r_step;
            for (int32_t p = tid; p < half_g; p += (int32_t)blockDim.x) {
                const int32_t idx_a = pair_indices[(int64_t)r * group_size + 2 * p];
                const int32_t idx_b = pair_indices[(int64_t)r * group_size + 2 * p + 1];
                float theta = pair_angles[(int64_t)r * half_g + p];
                if (reverse != 0) theta = -theta;
                float s, c;
                __sincosf(theta, &s, &c);
                float xa = smem_grp[idx_a];
                float xb = smem_grp[idx_b];
                smem_grp[idx_a] = fmaf(c, xa, -s * xb);
                smem_grp[idx_b] = fmaf(s, xa,  c * xb);
            }
            __syncthreads();
        }
    }

    /* Single FP16 rounding on final store */
    for (int32_t i = tid; i < group_size; i += (int32_t)blockDim.x) {
        out_f16[row_off + col_base + i] = __float2half_rn(smem_grp[i]);
    }
}

/* ============================================================================
 * 3. Hardware-exact SW32 / SW64 / SW128 swizzle atom selector by D*sizeof(T)
 *    & strided-NHD / BHND layout routing kernel
 * ============================================================================ */

__device__ __host__ __forceinline__ int32_t select_swizzle_atom_bytes(int32_t row_bytes) {
    if ((row_bytes % 128) == 0) return 128;
    if ((row_bytes % 64) == 0)  return 64;
    if ((row_bytes % 32) == 0)  return 32;
    return 0;
}

/* Permute 16-byte (8-FP16) chunk index `col8` for row `row` matching hardware
 * TMA/SMEM swizzle atoms SW128 (B=3), SW64 (B=2), SW32 (B=1). */
__device__ __host__ __forceinline__ int32_t swizzle_col8(int32_t row, int32_t col8, int32_t atom_bytes) {
    if (atom_bytes == 128) {
        return (col8 & ~7) | ((col8 & 7) ^ (row & 7));
    } else if (atom_bytes == 64) {
        return (col8 & ~3) | ((col8 & 3) ^ ((row >> 1) & 3));
    } else if (atom_bytes == 32) {
        return (col8 & ~1) | ((col8 & 1) ^ ((row >> 2) & 1));
    }
    return col8;
}

constexpr int32_t kSwzTileRows = 8;

__global__ void swizzle_atom_nhd_layout_f16_kernel(
    const half* __restrict__ src_f16,
    half* __restrict__ dst_f16,
    int32_t* __restrict__ out_atom_bytes,
    int32_t batch_size,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int64_t src_stride_b,
    int64_t src_stride_n,
    int64_t src_stride_h,
    int64_t dst_stride_b,
    int64_t dst_stride_n,
    int64_t dst_stride_h,
    int32_t emit_swizzled)
{
    extern __shared__ half smem_tile[];

    const int32_t row_bytes = head_dim * (int32_t)sizeof(half);
    const int32_t atom_bytes = select_swizzle_atom_bytes(row_bytes);

    if (out_atom_bytes != nullptr && blockIdx.x == 0 && blockIdx.y == 0 &&
        blockIdx.z == 0 && threadIdx.x == 0) {
        out_atom_bytes[0] = atom_bytes;
    }

    const int32_t n_tile_base = (int32_t)blockIdx.x * kSwzTileRows;
    const int32_t h = (int32_t)blockIdx.y;
    const int32_t b = (int32_t)blockIdx.z;
    if (b >= batch_size || h >= num_heads) return;

    const int32_t col8_count = head_dim / 8;
    const int32_t total_chunks = kSwzTileRows * col8_count;
    const int32_t tid = (int32_t)threadIdx.x;

    /* Stage strided source into hardware-swizzled SMEM tile (16-byte chunks) */
    for (int32_t idx = tid; idx < total_chunks; idx += (int32_t)blockDim.x) {
        const int32_t r = idx / col8_count;
        const int32_t col8 = idx % col8_count;
        const int32_t n = n_tile_base + r;
        const int32_t swz_c8 = swizzle_col8(r, col8, atom_bytes);
        uint4* smem_dst = reinterpret_cast<uint4*>(smem_tile + (r * col8_count + swz_c8) * 8);

        if (n < seq_len) {
            const int64_t src_off = (int64_t)b * src_stride_b +
                                    (int64_t)n * src_stride_n +
                                    (int64_t)h * src_stride_h +
                                    (int64_t)col8 * 8;
            const half* sp = src_f16 + src_off;
            if ((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u) {
                *smem_dst = *reinterpret_cast<const uint4*>(sp);
            } else {
                half* sd_h = reinterpret_cast<half*>(smem_dst);
                #pragma unroll
                for (int i = 0; i < 8; ++i) sd_h[i] = sp[i];
            }
        } else {
            *smem_dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    /* Emit either unswizzled strided destination or raw swizzled SMEM layout */
    for (int32_t idx = tid; idx < total_chunks; idx += (int32_t)blockDim.x) {
        const int32_t r = idx / col8_count;
        const int32_t col8 = idx % col8_count;
        const int32_t n = n_tile_base + r;
        if (n >= seq_len) continue;

        const int32_t read_c8 = (emit_swizzled != 0) ? col8 : swizzle_col8(r, col8, atom_bytes);
        const uint4 val = *reinterpret_cast<const uint4*>(smem_tile + (r * col8_count + read_c8) * 8);
        const int64_t dst_off = (int64_t)b * dst_stride_b +
                                (int64_t)n * dst_stride_n +
                                (int64_t)h * dst_stride_h +
                                (int64_t)col8 * 8;
        half* dp = dst_f16 + dst_off;
        if ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u) {
            *reinterpret_cast<uint4*>(dp) = val;
        } else {
            const half* vh = reinterpret_cast<const half*>(&val);
            #pragma unroll
            for (int i = 0; i < 8; ++i) dp[i] = vh[i];
        }
    }
}

/* ============================================================================
 * 4. L2-normalized compact-support 2D raised-cosine bump kernel +
 *    split write/read addresses + retention_init (+9.0) +
 *    non-deadlocking sigmoid bridge gate (-6.0) + explicit cache_position
 * ============================================================================ */

constexpr float kPiF = 3.14159265358979323846f;
constexpr float kDefaultRetentionLogit = 9.0f;

__device__ __forceinline__ float eval_bump_1d(float t, int32_t bump_kind) {
    float at = fabsf(t);
    if (bump_kind == 0) {
        /* cos2: compact support |t| < 3/2 (at most 3 integers) */
        if (at >= 1.5f) return 0.0f;
        float c = cosf(kPiF * t * (1.0f / 3.0f));
        return c * c;
    } else if (bump_kind == 1) {
        /* cos2_half: compact support |t| < 1 (at most 2 integers; exact 1-cell at integers) */
        if (at >= 1.0f) return 0.0f;
        float c = cosf(kPiF * t * 0.5f);
        return c * c;
    } else {
        /* subtractive Gaussian shelf: |t| < 3/2, s^2 = 0.72 */
        if (at >= 1.5f) return 0.0f;
        const float inv_2s2 = 1.0f / (2.0f * 0.72f);
        return expf(-t * t * inv_2s2) - expf(-2.25f * inv_2s2);
    }
}

__device__ __forceinline__ void eval_phi_1d(
    float x,
    int32_t bump_kind,
    int32_t z_out[3],
    float phi_out[3],
    int32_t& count_out)
{
    const float radius = (bump_kind == 1) ? 1.0f : 1.5f;
    count_out = (bump_kind == 1) ? 2 : 3;
    const int32_t z0 = (int32_t)floorf(x - radius) + 1;

    float b[3] = {0.0f, 0.0f, 0.0f};
    float sq_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        z_out[i] = z0 + i;
        if (i < count_out) {
            float bi = eval_bump_1d(x - (float)z_out[i], bump_kind);
            b[i] = bi;
            sq_sum = fmaf(bi, bi, sq_sum);
        }
    }
    float inv_norm = (sq_sum > 0.0f) ? rsqrtf(sq_sum) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        phi_out[i] = (i < count_out) ? (b[i] * inv_norm) : 0.0f;
    }
}

__device__ __forceinline__ void emit_phi_2d(
    float x,
    float y,
    int32_t bump_kind,
    int32_t* cells_out, /* [9, 2] */
    float* phi_out)     /* [9] */
{
    int32_t zx[3], zy[3];
    float px[3], py[3];
    int32_t cx = 0, cy = 0;
    eval_phi_1d(x, bump_kind, zx, px, cx);
    eval_phi_1d(y, bump_kind, zy, py, cy);

    int32_t slot = 0;
    for (int ix = 0; ix < cx; ++ix) {
        for (int iy = 0; iy < cy; ++iy) {
            cells_out[2 * slot]     = zx[ix];
            cells_out[2 * slot + 1] = zy[iy];
            phi_out[slot]           = px[ix] * py[iy];
            ++slot;
        }
    }
    for (; slot < 9; ++slot) {
        cells_out[2 * slot]     = 0;
        cells_out[2 * slot + 1] = 0;
        phi_out[slot]           = 0.0f;
    }
}

__global__ void raised_cosine_2d_bump_meta_kernel(
    const float* __restrict__ write_coords,
    const float* __restrict__ read_coords,
    const float* __restrict__ retention_logits,
    int32_t* __restrict__ out_write_cells,
    float* __restrict__ out_write_phi,
    int32_t* __restrict__ out_read_cells,
    float* __restrict__ out_read_phi,
    float* __restrict__ out_alpha,
    int32_t* __restrict__ out_cache_positions,
    int32_t num_tokens,
    int32_t bump_kind,
    int32_t num_soft_tokens,
    int32_t num_prompt_tokens)
{
    const int32_t t = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= num_tokens) return;

    emit_phi_2d(
        write_coords[2 * t],
        write_coords[2 * t + 1],
        bump_kind,
        out_write_cells + (int64_t)t * 18,
        out_write_phi + (int64_t)t * 9);

    emit_phi_2d(
        read_coords[2 * t],
        read_coords[2 * t + 1],
        bump_kind,
        out_read_cells + (int64_t)t * 18,
        out_read_phi + (int64_t)t * 9);

    if (out_alpha != nullptr) {
        float g0 = (retention_logits != nullptr) ? retention_logits[t] : kDefaultRetentionLogit;
        float sig = 1.0f / (1.0f + expf(-g0));
        out_alpha[t] = fmaf(sig, 0.999f, 1e-4f);
    }

    if (out_cache_positions != nullptr) {
        out_cache_positions[t] = num_soft_tokens + num_prompt_tokens + t;
    }
}

__global__ void gated_bridge_residual_f32_kernel(
    const float* __restrict__ backbone_hidden,
    const float* __restrict__ bridge_readout,
    float* __restrict__ out_hidden,
    int64_t total_elems,
    float bridge_gate_logit)
{
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const float g = 1.0f / (1.0f + expf(-bridge_gate_logit));
    out_hidden[idx] = fmaf(g, bridge_readout[idx], backbone_hidden[idx]);
}

/* ============================================================================
 * 5. GPU-resident batched Algorithm R FP16 reservoir sketch +
 *    exact top-K neuron fire-rate accumulator
 * ============================================================================ */

__device__ __host__ __forceinline__ uint64_t splitmix64_hash(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

constexpr int32_t kResChunk = 2048;

__global__ void algo_r_reservoir_update_f16_kernel(
    const half* __restrict__ acts_f16,
    half* __restrict__ sketch_f16,
    int32_t n_tok,
    int32_t num_neurons,
    int32_t reservoir_cap,
    int64_t m_seen_before,
    uint64_t rng_seed,
    int32_t store_abs)
{
    __shared__ int32_t smem_src[kResChunk];

    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t neuron = (int32_t)(blockIdx.x * blockDim.x + tid);
    const int32_t s_base = (int32_t)blockIdx.y * kResChunk;
    const int32_t s_len = min(kResChunk, reservoir_cap - s_base);
    if (s_len <= 0) return;

    for (int32_t s = tid; s < s_len; s += (int32_t)blockDim.x) {
        smem_src[s] = -1;
    }
    __syncthreads();

    /* Deterministic, race-free resolution of Algorithm R slot winners for this chunk */
    if (tid == 0) {
        for (int32_t t = 0; t < n_tok; ++t) {
            const uint64_t g = (uint64_t)(m_seen_before + (int64_t)t);
            uint64_t pos = g;
            if (g >= (uint64_t)reservoir_cap) {
                pos = splitmix64_hash(rng_seed ^ (g * 0xD1B54A32D192ED03ULL)) % (g + 1ULL);
            }
            if (pos >= (uint64_t)s_base && pos < (uint64_t)(s_base + s_len)) {
                smem_src[(int32_t)(pos - (uint64_t)s_base)] = t;
            }
        }
    }
    __syncthreads();

    if (neuron >= num_neurons) return;

    half* neuron_sketch = sketch_f16 + (int64_t)neuron * reservoir_cap + s_base;
    for (int32_t s = 0; s < s_len; ++s) {
        int32_t src_t = smem_src[s];
        if (src_t >= 0) {
            half h = acts_f16[(int64_t)src_t * num_neurons + neuron];
            if (store_abs != 0) {
                h = __habs(h);
            }
            neuron_sketch[s] = h;
        }
    }
}

__device__ __forceinline__ int32_t block_reduce_sum_i32(int32_t val, int32_t* smem_red) {
    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t num_warps = (int32_t)(blockDim.x >> 5);

    #pragma unroll
    for (int32_t mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    if (lane == 0) smem_red[warp] = val;
    __syncthreads();

    int32_t total = (tid < num_warps) ? smem_red[tid] : 0;
    if (warp == 0) {
        #pragma unroll
        for (int32_t mask = 16; mask > 0; mask >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, mask);
        }
        if (lane == 0) smem_red[0] = total;
    }
    __syncthreads();
    return smem_red[0];
}

__global__ void neuron_abs_sum_topk_fire_kernel(
    const half* __restrict__ acts_f16,
    double* __restrict__ abs_sum_f64,
    double* __restrict__ fire_counts_f64,
    int32_t n_tok,
    int32_t num_neurons,
    int32_t top_k,
    int32_t domain_id)
{
    __shared__ int32_t smem_red[32];

    const int32_t t = (int32_t)blockIdx.x;
    if (t >= n_tok) return;

    const int32_t tid = (int32_t)threadIdx.x;
    const half* row_ptr = acts_f16 + (int64_t)t * num_neurons;
    double* fire_row = fire_counts_f64 + (int64_t)domain_id * num_neurons;

    /* Accumulate FP64 abs_sum per neuron */
    for (int32_t i = tid; i < num_neurons; i += (int32_t)blockDim.x) {
        double av = (double)fabsf(__half2float(row_ptr[i]));
        atomicAdd(&abs_sum_f64[i], av);
    }

    /* Exact IEEE-754 monotonic uint32 binary search for the top_k-th largest |h| */
    uint32_t lo = 0u;
    uint32_t hi = 0x7F7FFFFFu;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo + 1u) >> 1);
        int32_t local_cnt = 0;
        for (int32_t i = tid; i < num_neurons; i += (int32_t)blockDim.x) {
            float av = fabsf(__half2float(row_ptr[i]));
            uint32_t u = (av == av) ? __float_as_uint(av) : 0u;
            if (u >= mid) ++local_cnt;
        }
        int32_t total_cnt = block_reduce_sum_i32(local_cnt, smem_red);
        if (total_cnt >= top_k) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    const uint32_t u_thresh = lo;

    /* Count strictly greater elements and determine how many threshold ties to include */
    int32_t local_gt = 0;
    for (int32_t i = tid; i < num_neurons; i += (int32_t)blockDim.x) {
        float av = fabsf(__half2float(row_ptr[i]));
        uint32_t u = (av == av) ? __float_as_uint(av) : 0u;
        if (u > u_thresh) {
            ++local_gt;
            atomicAdd(&fire_row[i], 1.0);
        }
    }
    const int32_t total_gt = block_reduce_sum_i32(local_gt, smem_red);
    const int32_t need_eq = top_k - total_gt;

    /* Deterministic lowest-index tie-breaking for elements equal to u_thresh */
    if (need_eq > 0) {
        if (tid == 0) {
            int32_t taken = 0;
            for (int32_t i = 0; i < num_neurons && taken < need_eq; ++i) {
                float av = fabsf(__half2float(row_ptr[i]));
                uint32_t u = (av == av) ? __float_as_uint(av) : 0u;
                if (u == u_thresh) {
                    atomicAdd(&fire_row[i], 1.0);
                    ++taken;
                }
            }
        }
        __syncthreads();
    }
}

static bool is_valid_had_block(int32_t b) {
    return b == 0 || b == 16 || b == 32 || b == 64 || b == 128 || b == 256 || b == 512;
}

static bool is_pow2_in_range(int32_t v, int32_t lo, int32_t hi) {
    return v >= lo && v <= hi && ((v & (v - 1)) == 0);
}

} // namespace

extern "C" {

es_status_t es_epilogue_nextlayer_nvfp4_quant_f16(
    const float* acc_f32,
    const float* wcscales,
    const float* bias,
    const float* smooth_next,
    void* out_f16,
    uint8_t* out_q_e2m1,
    uint8_t* out_scales_e4m3,
    uint32_t* tile_counters,
    int32_t rows,
    int32_t cols,
    int32_t had_block_size,
    float global_scale,
    es_stream_t stream)
{
    if (!acc_f32 || !out_q_e2m1 || !out_scales_e4m3) return ES_ERR_INVALID_ARG;
    if (rows <= 0 || cols <= 0 || (cols % 16) != 0) return ES_ERR_INVALID_ARG;
    if (!is_valid_had_block(had_block_size)) return ES_ERR_INVALID_ARG;
    if (had_block_size > 0 && (cols % had_block_size) != 0) return ES_ERR_INVALID_ARG;
    if (!(global_scale > 0.0f) || !isfinite(global_scale)) return ES_ERR_INVALID_ARG;

    const int32_t tiles_x = (cols + kEpiTileCols - 1) / kEpiTileCols;
    dim3 grid((unsigned int)tiles_x, (unsigned int)rows, 1u);
    dim3 block((unsigned int)kEpiThreads, 1u, 1u);

    cudaError_t err = es_internal::launch_kernel_pdl(
        epilogue_nextlayer_nvfp4_quant_f16_kernel,
        grid,
        block,
        0,
        reinterpret_cast<cudaStream_t>(stream),
        acc_f32,
        wcscales,
        bias,
        smooth_next,
        static_cast<half*>(out_f16),
        out_q_e2m1,
        out_scales_e4m3,
        tile_counters,
        rows,
        cols,
        had_block_size,
        global_scale);

    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_givens_rot_lop3_int4_dequant_f16(
    const uint32_t* in_int4_packed,
    const void* in_f16,
    const float* scales,
    const int32_t* pair_indices,
    const float* pair_angles,
    const float* dxxt_corr,
    const int32_t* active_mask,
    void* out_f16,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    int32_t k_rot,
    int32_t reverse,
    int32_t is_routed_expert,
    es_stream_t stream)
{
    if (!out_f16) return ES_ERR_INVALID_ARG;
    if (!in_int4_packed && !in_f16) return ES_ERR_INVALID_ARG;
    if (rows <= 0 || cols <= 0) return ES_ERR_INVALID_ARG;
    if (!is_pow2_in_range(group_size, 8, kGivensMaxGroup)) return ES_ERR_INVALID_ARG;
    if ((cols % group_size) != 0) return ES_ERR_INVALID_ARG;
    if (k_rot < 0) return ES_ERR_INVALID_ARG;
    if (k_rot > 0 && (!pair_indices || !pair_angles)) return ES_ERR_INVALID_ARG;

    const int32_t num_groups = cols / group_size;
    dim3 grid((unsigned int)num_groups, (unsigned int)rows, 1u);
    int32_t threads = (group_size < 128) ? group_size : 128;
    if (threads < 32) threads = 32;
    dim3 block((unsigned int)threads, 1u, 1u);

    givens_rot_lop3_int4_dequant_f16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        in_int4_packed,
        static_cast<const half*>(in_f16),
        scales,
        pair_indices,
        pair_angles,
        dxxt_corr,
        active_mask,
        static_cast<half*>(out_f16),
        rows,
        cols,
        group_size,
        k_rot,
        reverse,
        is_routed_expert);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_swizzle_atom_nhd_layout_f16(
    const void* src_f16,
    void* dst_f16,
    int32_t* out_atom_bytes,
    int32_t batch_size,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int64_t src_stride_b,
    int64_t src_stride_n,
    int64_t src_stride_h,
    int64_t dst_stride_b,
    int64_t dst_stride_n,
    int64_t dst_stride_h,
    int32_t emit_swizzled,
    es_stream_t stream)
{
    if (!src_f16 || !dst_f16) return ES_ERR_INVALID_ARG;
    if (batch_size <= 0 || seq_len <= 0 || num_heads <= 0) return ES_ERR_INVALID_ARG;
    if (head_dim <= 0 || (head_dim % 8) != 0 || head_dim > 2048) return ES_ERR_INVALID_ARG;

    const int32_t n_tiles = (seq_len + kSwzTileRows - 1) / kSwzTileRows;
    dim3 grid((unsigned int)n_tiles, (unsigned int)num_heads, (unsigned int)batch_size);
    dim3 block(128u, 1u, 1u);
    const size_t smem_bytes = (size_t)kSwzTileRows * (size_t)head_dim * sizeof(half);

    swizzle_atom_nhd_layout_f16_kernel<<<grid, block, smem_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(src_f16),
        static_cast<half*>(dst_f16),
        out_atom_bytes,
        batch_size,
        seq_len,
        num_heads,
        head_dim,
        src_stride_b,
        src_stride_n,
        src_stride_h,
        dst_stride_b,
        dst_stride_n,
        dst_stride_h,
        emit_swizzled);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_raised_cosine_2d_bump_bridge_f32(
    const float* write_coords,
    const float* read_coords,
    const float* retention_logits,
    const float* backbone_hidden,
    const float* bridge_readout,
    int32_t* out_write_cells,
    float* out_write_phi,
    int32_t* out_read_cells,
    float* out_read_phi,
    float* out_alpha,
    float* out_hidden,
    int32_t* out_cache_positions,
    int32_t num_tokens,
    int32_t hidden_dim,
    int32_t bump_kind,
    float bridge_gate_logit,
    int32_t num_soft_tokens,
    int32_t num_prompt_tokens,
    es_stream_t stream)
{
    if (!write_coords || !read_coords) return ES_ERR_INVALID_ARG;
    if (!out_write_cells || !out_write_phi || !out_read_cells || !out_read_phi) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_tokens <= 0 || hidden_dim < 0) return ES_ERR_INVALID_ARG;
    if (bump_kind < 0 || bump_kind > 2) return ES_ERR_INVALID_ARG;
    if (num_soft_tokens < 0 || num_prompt_tokens < 0) return ES_ERR_INVALID_ARG;
    if (out_hidden && (!backbone_hidden || !bridge_readout || hidden_dim <= 0)) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t meta_blocks = (num_tokens + 255) / 256;
    raised_cosine_2d_bump_meta_kernel<<<(unsigned int)meta_blocks, 256u, 0, cu_stream>>>(
        write_coords,
        read_coords,
        retention_logits,
        out_write_cells,
        out_write_phi,
        out_read_cells,
        out_read_phi,
        out_alpha,
        out_cache_positions,
        num_tokens,
        bump_kind,
        num_soft_tokens,
        num_prompt_tokens);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ES_ERR_CUDA;

    if (out_hidden != nullptr) {
        const int64_t total_elems = (int64_t)num_tokens * (int64_t)hidden_dim;
        const int64_t h_blocks = (total_elems + 255) / 256;
        gated_bridge_residual_f32_kernel<<<(unsigned int)h_blocks, 256u, 0, cu_stream>>>(
            backbone_hidden,
            bridge_readout,
            out_hidden,
            total_elems,
            bridge_gate_logit);
        err = cudaGetLastError();
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }

    return ES_OK;
}

es_status_t es_gpu_algo_r_reservoir_sketch_f16(
    const void* acts_f16,
    double* abs_sum_f64,
    double* fire_counts_f64,
    void* sketch_f16,
    int32_t n_tok,
    int32_t num_neurons,
    int32_t reservoir_cap,
    int32_t top_k,
    int32_t domain_id,
    int32_t num_domains,
    int64_t m_seen_before,
    uint64_t rng_seed,
    int32_t store_abs,
    es_stream_t stream)
{
    if (!acts_f16 || !abs_sum_f64 || !fire_counts_f64 || !sketch_f16) {
        return ES_ERR_INVALID_ARG;
    }
    if (n_tok <= 0 || num_neurons <= 0 || reservoir_cap <= 0) return ES_ERR_INVALID_ARG;
    if (top_k <= 0 || top_k > num_neurons) return ES_ERR_INVALID_ARG;
    if (num_domains <= 0 || domain_id < 0 || domain_id >= num_domains) return ES_ERR_INVALID_ARG;
    if (m_seen_before < 0) return ES_ERR_INVALID_ARG;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    /* Launch 1: Batched Algorithm R FP16 reservoir update */
    const int32_t neuron_blocks = (num_neurons + 255) / 256;
    const int32_t chunk_blocks = (reservoir_cap + kResChunk - 1) / kResChunk;
    dim3 r_grid((unsigned int)neuron_blocks, (unsigned int)chunk_blocks, 1u);
    algo_r_reservoir_update_f16_kernel<<<r_grid, 256u, 0, cu_stream>>>(
        static_cast<const half*>(acts_f16),
        static_cast<half*>(sketch_f16),
        n_tok,
        num_neurons,
        reservoir_cap,
        m_seen_before,
        rng_seed,
        store_abs);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ES_ERR_CUDA;

    /* Launch 2: FP64 abs_sum + exact top-K neuron fire-rate accumulation */
    neuron_abs_sum_topk_fire_kernel<<<(unsigned int)n_tok, 256u, 0, cu_stream>>>(
        static_cast<const half*>(acts_f16),
        abs_sum_f64,
        fire_counts_f64,
        n_tok,
        num_neurons,
        top_k,
        domain_id);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
