// SVDQuant / Nunchaku (arXiv:2411.05007) CUDA kernels:
//   - group-scaled symmetric/asymmetric INT4 weight packing & dynamic act quant
//   - fused W4A4 INT8 TensorCore MMA GEMM (mma.sync.aligned.m16n8k32.s32.s8.s8.s32)
//     across sm_87/sm_89/sm_120a with 2-stage cp.async double-buffering, uint4 loads,
//     all-warp parallel x_sum/w_sum reductions, vectorized BF16 epilogue stores,
//     and cublasLt BF16 TensorCore dispatch for the X @ L1 low-rank outlier branch.
// FP8 E4M3 linear kernels live in sota_fp8.cu.
// Zero mutable device globals; caller-owned scratch; explicit stream handle.

#include "diffusion/attn_dit/diffusion_common.cuh"
#include "diffusion/attn_dit/diffusion_lt.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr uint32_t kQuietNanBits = 0x7FC00000u;

__device__ __forceinline__ float quiet_nan_f32() {
    return __uint_as_float(kQuietNanBits);
}

__device__ __forceinline__ float clamp_f32(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ uint32_t sota_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void sota_cp_async16(void* sm, const void* gm, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;\n"
                 :: "r"(sota_smem(sm)), "l"(gm), "r"(src_bytes));
#else
    *reinterpret_cast<uint4*>(sm) =
        (src_bytes == 16) ? *reinterpret_cast<const uint4*>(gm) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void sota_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void sota_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Branchless, borrow-free unpack of 4 signed INT4 values (2 bytes) -> 4 signed int8.
__device__ __forceinline__ int32_t unpack_i4x4_to_i8x4(uint16_t packed2) {
    const uint32_t p = static_cast<uint32_t>(packed2);
    const uint32_t spread =
        (p & 0x000Fu) |
        ((p & 0x00F0u) << 4) |
        ((p & 0x0F00u) << 8) |
        ((p & 0xF000u) << 12);
    const uint32_t s = (spread & 0x08080808u) >> 3;
    return static_cast<int32_t>(spread | (s * 0xF0u));
}

__device__ __forceinline__ uint8_t pack_two_i4(int32_t lo, int32_t hi) {
    return static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
}

__device__ __forceinline__ int32_t quant_i4_val(float v, float inv_s, float zp) {
    return static_cast<int32_t>(clamp_f32(rintf(fmaf(v, inv_s, zp)), -8.0f, 7.0f));
}

// One warp per (row, group); requires group_size > 0 && group_size % 32 == 0.
__global__ __launch_bounds__(256) void svdquant_pack_i4_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_packed,
    float* __restrict__ dst_scale,
    float* __restrict__ dst_zero,
    int32_t rows,
    int32_t k,
    int32_t group_size,
    int32_t num_groups)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t gidx = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
    const int64_t total_groups = static_cast<int64_t>(rows) * num_groups;
    if (gidx >= total_groups) return;

    const int32_t row = static_cast<int32_t>(gidx / num_groups);
    const int32_t g = static_cast<int32_t>(gidx - static_cast<int64_t>(row) * num_groups);
    const int64_t k0 = static_cast<int64_t>(g) * group_size;
    const __nv_bfloat16* row_ptr = src + static_cast<int64_t>(row) * k + k0;
    uint8_t* out_ptr = dst_packed + static_cast<int64_t>(row) * (k >> 1) + (k0 >> 1);

    float vmin = 0.0f, vmax = 0.0f, amax = 0.0f;
    int32_t bad = 0;

    for (int32_t j = lane; j < group_size; j += 32) {
        const float v = __bfloat162float(row_ptr[j]);
        if (!isfinite(v)) {
            bad = 1;
        } else {
            if (j == lane) {
                vmin = v;
                vmax = v;
                amax = fabsf(v);
            } else {
                vmin = (v < vmin) ? v : vmin;
                vmax = (v > vmax) ? v : vmax;
                const float av = fabsf(v);
                amax = (av > amax) ? av : amax;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_min = __shfl_xor_sync(0xFFFFFFFFu, vmin, offset);
        const float o_max = __shfl_xor_sync(0xFFFFFFFFu, vmax, offset);
        const float o_amax = __shfl_xor_sync(0xFFFFFFFFu, amax, offset);
        const int32_t o_bad = __shfl_xor_sync(0xFFFFFFFFu, bad, offset);
        vmin = (o_min < vmin) ? o_min : vmin;
        vmax = (o_max > vmax) ? o_max : vmax;
        amax = (o_amax > amax) ? o_amax : amax;
        bad |= o_bad;
    }

    float scale = 0.0f, zp = 0.0f, inv_s = 0.0f;
    if (bad != 0) {
        if (lane == 0) {
            dst_scale[gidx] = quiet_nan_f32();
            if (dst_zero) dst_zero[gidx] = quiet_nan_f32();
        }
        const int32_t half_g = group_size >> 1;
        for (int32_t b = lane; b < half_g; b += 32) out_ptr[b] = 0u;
        return;
    }

    if (dst_zero != nullptr) {
        const double drange = static_cast<double>(vmax) - static_cast<double>(vmin);
        if (!isfinite(drange)) {
            if (lane == 0) {
                dst_scale[gidx] = quiet_nan_f32();
                dst_zero[gidx] = quiet_nan_f32();
            }
            const int32_t half_g = group_size >> 1;
            for (int32_t b = lane; b < half_g; b += 32) out_ptr[b] = 0u;
            return;
        }
        if (drange > 0.0) {
            const double dscale = drange / 15.0;
            const float fscale = static_cast<float>(dscale);
            if (!isfinite(fscale)) {
                if (lane == 0) {
                    dst_scale[gidx] = quiet_nan_f32();
                    dst_zero[gidx] = quiet_nan_f32();
                }
                const int32_t half_g = group_size >> 1;
                for (int32_t b = lane; b < half_g; b += 32) out_ptr[b] = 0u;
                return;
            }
            if (fscale >= FLT_MIN) {
                const float f_inv = 1.0f / fscale;
                if (isfinite(f_inv)) {
                    scale = fscale; inv_s = f_inv;
                    zp = clamp_f32(rintf(static_cast<float>(-8.0 - static_cast<double>(vmin) / dscale)), -8.0f, 7.0f);
                }
            }
        } else if (vmax != 0.0f) {
            const float abs_c = fabsf(vmax);
            const float denom = (vmax > 0.0f) ? 7.0f : 8.0f;
            if (abs_c >= denom * FLT_MIN) {
                const float fscale = abs_c / denom;
                const float f_inv = 1.0f / fscale;
                if (isfinite(fscale) && isfinite(f_inv)) {
                    scale = fscale;
                    inv_s = f_inv;
                    zp = 0.0f;
                }
            }
        }
    } else {
        if (amax >= 7.0f * FLT_MIN) {
            const float fscale = amax / 7.0f;
            const float f_inv = 1.0f / fscale;
            if (isfinite(fscale) && isfinite(f_inv)) {
                scale = fscale; inv_s = f_inv;
            }
        }
        zp = 0.0f;
    }

    if (lane == 0) {
        dst_scale[gidx] = scale;
        if (dst_zero) dst_zero[gidx] = zp;
    }

    const int32_t half_g = group_size >> 1;
    for (int32_t b = lane; b < half_g; b += 32) {
        const float v0 = __bfloat162float(row_ptr[b * 2]);
        const float v1 = __bfloat162float(row_ptr[b * 2 + 1]);
        out_ptr[b] = pack_two_i4(quant_i4_val(v0, inv_s, zp), quant_i4_val(v1, inv_s, zp));
    }
}

__global__ __launch_bounds__(256) void svdquant_lr1_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ l1,
    float* __restrict__ tmp_lr,
    int32_t m,
    int32_t k,
    int32_t rank)
{
    __shared__ float sh_x[16][33];
    __shared__ float sh_l[32][17];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 32) {
        const int k_x0 = k0 + tx, k_x1 = k0 + tx + 16;
        sh_x[ty][tx] = (row < m && k_x0 < k) ? __bfloat162float(x[static_cast<int64_t>(row) * k + k_x0]) : 0.0f;
        sh_x[ty][tx + 16] = (row < m && k_x1 < k) ? __bfloat162float(x[static_cast<int64_t>(row) * k + k_x1]) : 0.0f;
        const int k_l0 = k0 + ty, k_l1 = k0 + ty + 16;
        sh_l[ty][tx] = (k_l0 < k && col < rank) ? __bfloat162float(l1[static_cast<int64_t>(k_l0) * rank + col]) : 0.0f;
        sh_l[ty + 16][tx] = (k_l1 < k && col < rank) ? __bfloat162float(l1[static_cast<int64_t>(k_l1) * rank + col]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) acc = fmaf(sh_x[ty][kk], sh_l[kk][tx], acc);
        __syncthreads();
    }
    if (row < m && col < rank) tmp_lr[static_cast<int64_t>(row) * rank + col] = acc;
}

// Fused W4A4 INT8 TensorCore MMA GEMM (mma.sync.aligned.m16n8k32.s32.s8.s8.s32):
//   BM=64, BN=64, BK=32, 8 warps (4x2), each warp computes 16x32 (4 m16n8 tiles).
//   Uses 2-stage cp.async uint4 double-buffering of packed INT4 bytes, all-warp
//   parallel x_sum/w_sum reduction for asymmetric zero-point correction, optional
//   low-rank outlier residual (X @ L1) @ L2, optional bias, and vectorized BF16 stores.
template <bool ASYM>
__global__ __launch_bounds__(256, 2) void svdquant_w4a4_mma_bf16_kernel(
    const uint8_t* __restrict__ x_packed,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_zero,
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ w_scale,
    const float* __restrict__ w_zero,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ l1_bf16,
    const __nv_bfloat16* __restrict__ l2_bf16,
    const float* __restrict__ tmp_lr,
    const __nv_bfloat16* __restrict__ bias_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group_size,
    int32_t rank,
    int32_t al16_packed)
{
    union SharedBuf {
        struct {
            uint8_t x_p[2][64][16];    // 2048 B: 2-stage cp.async packed INT4 X
            uint8_t w_p[2][64][16];    // 2048 B: 2-stage cp.async packed INT4 W
            uint32_t x_i8[64][9];      // 2304 B: unpacked INT8 [64][32 B] padded
            uint32_t w_i8[64][9];      // 2304 B: unpacked INT8 [64][32 B] padded
            int32_t x_sum[64];         // 256 B
            int32_t w_sum[64];         // 256 B
            float x_sc[64];
            float w_sc[64];
            float x_zp[64];
            float w_zp[64];
        } w4;
        struct {
            float t[64][33];           // 8448 B
            __nv_bfloat16 b[32][65];   // 4160 B
            __nv_bfloat16 a[32][33];   // 2112 B
        } lr;
    };
    __shared__ __align__(16) SharedBuf sh;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_lane = lane >> 2;  // 0..7
    const int t_lane = lane & 3;   // 0..3
    const int wm = warp >> 1;      // 0..3 (16 rows each)
    const int wn = warp & 1;       // 0..1 (32 cols each)

    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;
    const int k_half = k >> 1;
    const int num_groups = k / group_size;
    const int subs_per_group = group_size >> 5;  // group_size / 32
    const int total_subs = num_groups * subs_per_group;

    float acc[4][4] = {};

    auto issue_packed_stage = [&](int stage, int sub_idx) {
        const int64_t kb = static_cast<int64_t>(sub_idx) * 16;
        if (tid < 64) {
            const int mr = m0 + tid;
            const int nc = n0 + tid;
            if (al16_packed) {
                const int xv = (mr < m) ? 16 : 0;
                const int wv = (nc < n) ? 16 : 0;
                sota_cp_async16(&sh.w4.x_p[stage][tid][0],
                    x_packed + static_cast<int64_t>(xv ? mr : 0) * k_half + (xv ? kb : 0), xv);
                sota_cp_async16(&sh.w4.w_p[stage][tid][0],
                    w_packed + static_cast<int64_t>(wv ? nc : 0) * k_half + (wv ? kb : 0), wv);
            } else {
                const uint8_t* xp = (mr < m) ? (x_packed + static_cast<int64_t>(mr) * k_half + kb) : nullptr;
                const uint8_t* wp = (nc < n) ? (w_packed + static_cast<int64_t>(nc) * k_half + kb) : nullptr;
                #pragma unroll
                for (int b = 0; b < 16; ++b) {
                    sh.w4.x_p[stage][tid][b] = xp ? xp[b] : 0u;
                    sh.w4.w_p[stage][tid][b] = wp ? wp[b] : 0u;
                }
            }
        }
        if (al16_packed) sota_cp_commit();
    };

    if (total_subs > 0) {
        issue_packed_stage(0, 0);
    }

    const int mr0 = m0 + wm * 16 + g_lane;
    const int mr1 = mr0 + 8;

    for (int g = 0; g < num_groups; ++g) {
        if (tid < 64) {
            const int mr = m0 + tid;
            const int nc = n0 + tid;
            sh.w4.x_sc[tid] = (mr < m) ? x_scale[static_cast<int64_t>(mr) * num_groups + g] : 0.0f;
            sh.w4.w_sc[tid] = (nc < n) ? w_scale[static_cast<int64_t>(nc) * num_groups + g] : 0.0f;
            if constexpr (ASYM) {
                sh.w4.x_zp[tid] = (mr < m) ? x_zero[static_cast<int64_t>(mr) * num_groups + g] : 0.0f;
                sh.w4.w_zp[tid] = (nc < n) ? w_zero[static_cast<int64_t>(nc) * num_groups + g] : 0.0f;
                sh.w4.x_sum[tid] = 0;
                sh.w4.w_sum[tid] = 0;
            }
        }

        int32_t gd[4][4] = {};
        const int g_sub_base = g * subs_per_group;

        for (int sub = 0; sub < subs_per_group; ++sub) {
            const int cur_sub = g_sub_base + sub;
            const int stage = cur_sub & 1;
            const bool has_next = (cur_sub + 1 < total_subs);
            if (has_next) {
                issue_packed_stage(stage ^ 1, cur_sub + 1);
            }
            if (al16_packed) {
                if (has_next) sota_cp_wait<1>();
                else sota_cp_wait<0>();
            }
            __syncthreads();

            // Unpack 64 rows x 16 bytes -> 64 rows x 8 uint32 (32 int8) using ALL 256 threads!
            // Each thread handles 1 row pair x 2 uint16_t pairs (8 int4 -> 2 uint32 int8).
            #pragma unroll
            for (int rhalf = 0; rhalf < 2; ++rhalf) {
                const int rr = rhalf * 32 + (tid >> 3);  // 0..63
                const int qq = tid & 7;                  // 0..7 (each qq = 2 bytes = 4 int4 -> 4 int8)
                const uint16_t xp16 = *reinterpret_cast<const uint16_t*>(&sh.w4.x_p[stage][rr][qq * 2]);
                const uint16_t wp16 = *reinterpret_cast<const uint16_t*>(&sh.w4.w_p[stage][rr][qq * 2]);
                const int32_t xi = unpack_i4x4_to_i8x4(xp16);
                const int32_t wi = unpack_i4x4_to_i8x4(wp16);
                sh.w4.x_i8[rr][qq] = static_cast<uint32_t>(xi);
                sh.w4.w_i8[rr][qq] = static_cast<uint32_t>(wi);

                if constexpr (ASYM) {
                    // All-warp parallel row reduction across 8 threads sharing rr!
                    int32_t sx = __dp4a(xi, 0x01010101, 0);
                    int32_t sw = __dp4a(wi, 0x01010101, 0);
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        sx += __shfl_xor_sync(0xFFFFFFFFu, sx, off);
                        sw += __shfl_xor_sync(0xFFFFFFFFu, sw, off);
                    }
                    if (qq == 0) {
                        sh.w4.x_sum[rr] += sx;
                        sh.w4.w_sum[rr] += sw;
                    }
                }
            }
            __syncthreads();

            // TensorCore INT8 MMA: m16n8k32 (all 3 arches: sm_87, sm_89, sm_120a).
            const int r0 = wm * 16 + g_lane;
            const int r1 = r0 + 8;
            const uint32_t a0 = sh.w4.x_i8[r0][t_lane];
            const uint32_t a1 = sh.w4.x_i8[r1][t_lane];
            const uint32_t a2 = sh.w4.x_i8[r0][4 + t_lane];
            const uint32_t a3 = sh.w4.x_i8[r1][4 + t_lane];

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int bc = wn * 32 + nt * 8 + g_lane;
                const uint32_t b0 = sh.w4.w_i8[bc][t_lane];
                const uint32_t b1 = sh.w4.w_i8[bc][4 + t_lane];
                mma_m16n8k32_s8(gd[nt][0], gd[nt][1], gd[nt][2], gd[nt][3], a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
        }

        const int rl0 = wm * 16 + g_lane;
        const int rl1 = rl0 + 8;
        const float sx0 = sh.w4.x_sc[rl0];
        const float sx1 = sh.w4.x_sc[rl1];
        const float gf = static_cast<float>(group_size);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cl0 = wn * 32 + nt * 8 + t_lane * 2;
            const int cl1 = cl0 + 1;
            const float sw0 = sh.w4.w_sc[cl0];
            const float sw1 = sh.w4.w_sc[cl1];
            if constexpr (ASYM) {
                const float zx0 = sh.w4.x_zp[rl0], zx1 = sh.w4.x_zp[rl1];
                const float zw0 = sh.w4.w_zp[cl0], zw1 = sh.w4.w_zp[cl1];
                const float qx0 = static_cast<float>(sh.w4.x_sum[rl0]);
                const float qx1 = static_cast<float>(sh.w4.x_sum[rl1]);
                const float qw0 = static_cast<float>(sh.w4.w_sum[cl0]);
                const float qw1 = static_cast<float>(sh.w4.w_sum[cl1]);
                acc[nt][0] = fmaf(static_cast<float>(gd[nt][0]) - zw0 * qx0 - zx0 * qw0 + gf * zx0 * zw0, sx0 * sw0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(gd[nt][1]) - zw1 * qx0 - zx0 * qw1 + gf * zx0 * zw1, sx0 * sw1, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(gd[nt][2]) - zw0 * qx1 - zx1 * qw0 + gf * zx1 * zw0, sx1 * sw0, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(gd[nt][3]) - zw1 * qx1 - zx1 * qw1 + gf * zx1 * zw1, sx1 * sw1, acc[nt][3]);
            } else {
                acc[nt][0] = fmaf(static_cast<float>(gd[nt][0]), sx0 * sw0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(gd[nt][1]), sx0 * sw1, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(gd[nt][2]), sx1 * sw0, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(gd[nt][3]), sx1 * sw1, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // Low-rank outlier residual branch: Y += (X @ L1) @ L2.
    if (rank > 0) {
        const int rl0 = wm * 16 + g_lane;
        const int rl1 = rl0 + 8;
        for (int r0 = 0; r0 < rank; r0 += 32) {
            const int r_lim = ((rank - r0) < 32) ? (rank - r0) : 32;
            if (tmp_lr != nullptr) {
                for (int idx = tid; idx < 64 * 32; idx += 256) {
                    const int rr = idx >> 5;
                    const int cc = idx & 31;
                    const int mr = m0 + rr;
                    const int rg = r0 + cc;
                    sh.lr.t[rr][cc] = (mr < m && rg < rank)
                        ? tmp_lr[static_cast<int64_t>(mr) * rank + rg] : 0.0f;
                }
            } else {
                for (int idx = tid; idx < 64 * 32; idx += 256) {
                    sh.lr.t[idx >> 5][idx & 31] = 0.0f;
                }
                __syncthreads();
                for (int k0 = 0; k0 < k; k0 += 32) {
                    for (int m_half = 0; m_half < 2; ++m_half) {
                        for (int idx = tid; idx < 32 * 32; idx += 256) {
                            const int rr = idx >> 5, cc = idx & 31;
                            const int mr = m0 + m_half * 32 + rr, kk = k0 + cc;
                            sh.lr.a[rr][cc] = (mr < m && kk < k)
                                ? x_bf16[static_cast<int64_t>(mr) * k + kk] : __float2bfloat16_rn(0.0f);
                            const int kk_l = k0 + rr, rg = r0 + cc;
                            sh.lr.b[rr][cc] = (kk_l < k && rg < rank)
                                ? l1_bf16[static_cast<int64_t>(kk_l) * rank + rg] : __float2bfloat16_rn(0.0f);
                        }
                        __syncthreads();
                        for (int idx = tid; idx < 32 * 32; idx += 256) {
                            const int rr = idx >> 5, cc = idx & 31;
                            if (cc < r_lim) {
                                float s = sh.lr.t[m_half * 32 + rr][cc];
                                #pragma unroll
                                for (int kk = 0; kk < 32; ++kk) {
                                    s = fmaf(__bfloat162float(sh.lr.a[rr][kk]),
                                             __bfloat162float(sh.lr.b[kk][cc]), s);
                                }
                                sh.lr.t[m_half * 32 + rr][cc] = s;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            for (int idx = tid; idx < 32 * 64; idx += 256) {
                const int rr = idx >> 6;
                const int cc = idx & 63;
                const int rg = r0 + rr;
                const int nc = n0 + cc;
                sh.lr.b[rr][cc] = (rg < rank && nc < n)
                    ? l2_bf16[static_cast<int64_t>(rg) * n + nc] : __float2bfloat16_rn(0.0f);
            }
            __syncthreads();

            for (int rr = 0; rr < r_lim; ++rr) {
                const float t0 = sh.lr.t[rl0][rr];
                const float t1 = sh.lr.t[rl1][rr];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl0 = wn * 32 + nt * 8 + t_lane * 2;
                    const float l0 = __bfloat162float(sh.lr.b[rr][cl0]);
                    const float l1 = __bfloat162float(sh.lr.b[rr][cl0 + 1]);
                    acc[nt][0] = fmaf(t0, l0, acc[nt][0]);
                    acc[nt][1] = fmaf(t0, l1, acc[nt][1]);
                    acc[nt][2] = fmaf(t1, l0, acc[nt][2]);
                    acc[nt][3] = fmaf(t1, l1, acc[nt][3]);
                }
            }
            __syncthreads();
        }
    }

    // Vectorized BF16 epilogue store (uint32_t pairs; scalar tail for odd n).
    const bool out_al4 = ((reinterpret_cast<uintptr_t>(out_bf16) & 3u) == 0u) && ((n & 1) == 0);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int nc0 = n0 + wn * 32 + nt * 8 + t_lane * 2;
        const int nc1 = nc0 + 1;
        const float b0 = (bias_bf16 && nc0 < n) ? __bfloat162float(bias_bf16[nc0]) : 0.0f;
        const float b1 = (bias_bf16 && nc1 < n) ? __bfloat162float(bias_bf16[nc1]) : 0.0f;
        if (mr0 < m) {
            const int64_t off0 = static_cast<int64_t>(mr0) * n + nc0;
            if (out_al4 && nc1 < n) {
                *reinterpret_cast<uint32_t*>(out_bf16 + off0) =
                    es_diff_internal::f2_to_bf162(make_float2(acc[nt][0] + b0, acc[nt][1] + b1));
            } else {
                if (nc0 < n) out_bf16[off0] = __float2bfloat16_rn(acc[nt][0] + b0);
                if (nc1 < n) out_bf16[off0 + 1] = __float2bfloat16_rn(acc[nt][1] + b1);
            }
        }
        if (mr1 < m) {
            const int64_t off1 = static_cast<int64_t>(mr1) * n + nc0;
            if (out_al4 && nc1 < n) {
                *reinterpret_cast<uint32_t*>(out_bf16 + off1) =
                    es_diff_internal::f2_to_bf162(make_float2(acc[nt][2] + b0, acc[nt][3] + b1));
            } else {
                if (nc0 < n) out_bf16[off1] = __float2bfloat16_rn(acc[nt][2] + b0);
                if (nc1 < n) out_bf16[off1 + 1] = __float2bfloat16_rn(acc[nt][3] + b1);
            }
        }
    }
}

constexpr int64_t kMaxGridX = 2147483647LL;
constexpr int64_t kMaxGridY = 65535LL;
constexpr int64_t kPackWarpsPerBlock = 8;

inline bool svdquant_pack_grid_blocks(int32_t rows, int32_t k, int32_t group_size, int64_t* out_blocks) {
    const int64_t num_groups = static_cast<int64_t>(k) / group_size;
    const int64_t total_groups = static_cast<int64_t>(rows) * num_groups;
    const int64_t blocks = (total_groups + kPackWarpsPerBlock - 1) / kPackWarpsPerBlock;
    *out_blocks = blocks;
    return blocks > 0 && blocks <= kMaxGridX;
}

}  // namespace

extern "C" es_status_t es_diff_svdquant_pack_w4(
    const void* w_bf16,
    uint8_t* w_packed,
    float* w_scale,
    float* w_zero,
    int32_t n,
    int32_t k,
    int32_t group_size,
    es_stream_t stream)
{
    if (!w_bf16 || !w_packed || !w_scale) return ES_ERR_INVALID_ARG;
    if (n <= 0 || k <= 0 || group_size <= 0) return ES_ERR_INVALID_ARG;
    if ((group_size & 31) != 0 || (k % group_size) != 0) return ES_ERR_INVALID_ARG;

    const int32_t num_groups = k / group_size;
    int64_t blocks = 0;
    if (!svdquant_pack_grid_blocks(n, k, group_size, &blocks)) return ES_ERR_INVALID_ARG;
    svdquant_pack_i4_kernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(kPackWarpsPerBlock * 32), 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(w_bf16),
        w_packed, w_scale, w_zero, n, k, group_size, num_groups);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_diff_svdquant_quant_act_w4(
    const void* x_bf16,
    uint8_t* x_packed,
    float* x_scale,
    float* x_zero,
    int32_t m,
    int32_t k,
    int32_t group_size,
    es_stream_t stream)
{
    if (!x_bf16 || !x_packed || !x_scale) return ES_ERR_INVALID_ARG;
    if (m <= 0 || k <= 0 || group_size <= 0) return ES_ERR_INVALID_ARG;
    if ((group_size & 31) != 0 || (k % group_size) != 0) return ES_ERR_INVALID_ARG;
    int64_t q_blocks = 0;
    if (!svdquant_pack_grid_blocks(m, k, group_size, &q_blocks)) return ES_ERR_INVALID_ARG;
    return es_diff_svdquant_pack_w4(x_bf16, x_packed, x_scale, x_zero, m, k, group_size, stream);
}

extern "C" es_status_t es_diff_svdquant_w4a4_bf16(
    const void* x_bf16,
    const uint8_t* w_packed,
    const float* w_scale,
    const float* w_zero,
    const void* l1_bf16,
    const void* l2_bf16,
    const void* bias_bf16,
    void* out_bf16,
    uint8_t* x_packed_scratch,
    float* x_scale_scratch,
    float* x_zero_scratch,
    float* tmp_lr_scratch,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group_size,
    int32_t rank,
    int32_t symmetric,
    es_stream_t stream)
{
    if (!x_bf16 || !w_packed || !w_scale || !out_bf16) return ES_ERR_INVALID_ARG;
    if (!x_packed_scratch || !x_scale_scratch) return ES_ERR_INVALID_ARG;
    if (m <= 0 || n <= 0 || k <= 0 || group_size <= 0 || rank < 0) return ES_ERR_INVALID_ARG;
    if ((group_size & 31) != 0 || (k % group_size) != 0) return ES_ERR_INVALID_ARG;
    if (symmetric == 0 && (!w_zero || !x_zero_scratch)) return ES_ERR_INVALID_ARG;
    if (rank > 0 && (!l1_bf16 || !l2_bf16)) return ES_ERR_INVALID_ARG;
    int64_t q_gx = 0;
    const bool q_ok = svdquant_pack_grid_blocks(m, k, group_size, &q_gx);
    const int64_t lr_gx = (static_cast<int64_t>(rank) + 15) / 16;
    const int64_t lr_gy = (static_cast<int64_t>(m) + 15) / 16;
    const int64_t w4_gx = (static_cast<int64_t>(n) + 63) / 64;
    const int64_t w4_gy = (static_cast<int64_t>(m) + 63) / 64;
    if (!q_ok || w4_gx <= 0 || w4_gx > kMaxGridX || w4_gy > kMaxGridY ||
        (rank > 0 && (lr_gx <= 0 || lr_gx > kMaxGridX || lr_gy > kMaxGridY))) {
        return ES_ERR_INVALID_ARG;
    }

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const es_status_t qst = es_diff_svdquant_quant_act_w4(
        x_bf16, x_packed_scratch, x_scale_scratch,
        (symmetric != 0) ? nullptr : x_zero_scratch, m, k, group_size, stream);
    if (qst != ES_OK) return qst;

    if (rank > 0 && tmp_lr_scratch != nullptr) {
        // Unconditionally prefer cublasLt BF16 TensorCore GEMM for X @ L1 -> FP32.
        if (!es_diff_internal::diff_lt_gemm_bf16_to_f32(
                x_bf16, l1_bf16, tmp_lr_scratch, m, rank, k, false, s)) {
            dim3 lr_block(16, 16);
            dim3 lr_grid(static_cast<unsigned>(lr_gx), static_cast<unsigned>(lr_gy));
            svdquant_lr1_f32_kernel<<<lr_grid, lr_block, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(l1_bf16),
                tmp_lr_scratch, m, k, rank);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
        }
    }

    const int32_t al16_packed =
        (((reinterpret_cast<uintptr_t>(x_packed_scratch) | reinterpret_cast<uintptr_t>(w_packed)) & 15u) == 0u &&
         ((k & 31) == 0)) ? 1 : 0;
    const dim3 grid(static_cast<unsigned>(w4_gx), static_cast<unsigned>(w4_gy));
    if (symmetric != 0) {
        svdquant_w4a4_mma_bf16_kernel<false><<<grid, 256, 0, s>>>(
            x_packed_scratch, x_scale_scratch, nullptr, w_packed, w_scale, nullptr,
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(l1_bf16),
            static_cast<const __nv_bfloat16*>(l2_bf16), tmp_lr_scratch,
            static_cast<const __nv_bfloat16*>(bias_bf16), static_cast<__nv_bfloat16*>(out_bf16),
            m, n, k, group_size, rank, al16_packed);
    } else {
        svdquant_w4a4_mma_bf16_kernel<true><<<grid, 256, 0, s>>>(
            x_packed_scratch, x_scale_scratch, x_zero_scratch, w_packed, w_scale, w_zero,
            static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(l1_bf16),
            static_cast<const __nv_bfloat16*>(l2_bf16), tmp_lr_scratch,
            static_cast<const __nv_bfloat16*>(bias_bf16), static_cast<__nv_bfloat16*>(out_bf16),
            m, n, k, group_size, rank, al16_packed);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
