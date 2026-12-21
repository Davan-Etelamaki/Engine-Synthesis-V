// FP8 E4M3 linear projection CUDA kernels:
//   - vectorized uint4 dynamic per-token activation quantization (single-pass SMEM
//     cache when K <= 8192, uint2 8-byte FP8 stores)
//   - cublasLt FP8 E4M3 TensorCore dispatch for M >= 64 (exact per-token/per-channel
//     scale + bias BF16 epilogue)
//   - 16B-aligned XOR-swizzled 2-stage cp.async m16n8k32 E4M3 TensorCore MMA kernel
//   - sm_87-compatible uint2 + 256-entry SMEM LUT E4M3->BF16 m16n8k16 MMA kernel.
// Zero mutable device globals; caller-owned scratch; explicit stream handle.

#include "diffusion_common.cuh"
#include "diffusion_lt.cuh"
#include "es_kernels/diffusion.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float kFp8E4M3Max = 448.0f;
constexpr uint32_t kQuietNanBits = 0x7FC00000u;

__device__ __forceinline__ float quiet_nan_f32() {
    return __uint_as_float(kQuietNanBits);
}

__device__ __forceinline__ __nv_bfloat16 e4m3_to_bf16_exact(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 8;
    const uint32_t exp = (bits >> 3) & 0x0Fu;
    const uint32_t mant = bits & 0x07u;
    uint16_t bf = 0u;
    if (exp == 0x0Fu && mant == 0x07u) {
        bf = static_cast<uint16_t>(sign | 0x7FC0u);
    } else if (exp == 0u) {
        if (mant == 0u) {
            bf = static_cast<uint16_t>(sign);
        } else {
            const int lz = 31 - __clz(mant);
            const uint32_t bf_exp = static_cast<uint32_t>(127 - 9 + lz);
            const uint32_t bf_mant = (mant ^ (1u << lz)) << (7 - lz);
            bf = static_cast<uint16_t>(sign | (bf_exp << 7) | bf_mant);
        }
    } else {
        const uint32_t bf_exp = exp + (127u - 7u);
        const uint32_t bf_mant = mant << 4;
        bf = static_cast<uint16_t>(sign | (bf_exp << 7) | bf_mant);
    }
    return *reinterpret_cast<const __nv_bfloat16*>(&bf);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_satfinite(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
    const uint32_t u = __float_as_uint(v);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (mag >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (mag == 0u) return static_cast<uint8_t>(sign);
    const uint32_t e = (mag >> 23) & 0xFFu;
    const uint32_t m = mag & 0x7FFFFFu;
    if (e < 121u) {
        if (e < 117u) return static_cast<uint8_t>(sign);
        const uint32_t mant24 = (1u << 23) | m;
        const uint32_t rsh = 20u + (121u - e);
        uint32_t q = mant24 >> rsh;
        const uint32_t rem = mant24 & ((1u << rsh) - 1u);
        const uint32_t half = 1u << (rsh - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    uint32_t e4 = e - 120u;
    uint32_t q = m >> 20;
    const uint32_t rem = m & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++q;
    if (q == 8u) { q = 0u; ++e4; }
    if (e4 > 15u || (e4 == 15u && q > 6u)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (e4 << 3) | q);
#endif
}

__device__ __forceinline__ uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    return static_cast<uint32_t>(f32_to_e4m3_satfinite(a)) |
           (static_cast<uint32_t>(f32_to_e4m3_satfinite(b)) << 8) |
           (static_cast<uint32_t>(f32_to_e4m3_satfinite(c)) << 16) |
           (static_cast<uint32_t>(f32_to_e4m3_satfinite(d)) << 24);
#endif
}

__device__ __forceinline__ uint32_t fp8_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void fp8_cp_async16(void* sm, const void* gm, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;\n" :: "r"(fp8_smem(sm)), "l"(gm), "r"(n));
#else
    *reinterpret_cast<uint4*>(sm) = (n == 16) ? *reinterpret_cast<const uint4*>(gm) : make_uint4(0u, 0u, 0u, 0u);
#endif
}
__device__ __forceinline__ void fp8_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void fp8_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Vectorized uint4 dynamic per-token FP8 E4M3 quantizer:
// single-pass SMEM cache when k <= 8192 (16 KiB SMEM) + uint2 8-byte FP8 stores.
__global__ __launch_bounds__(256) void quant_act_fp8_e4m3_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale,
    int32_t m,
    int32_t k,
    int32_t vec8_ok)
{
    __shared__ float sh_max[32];
    __shared__ int32_t sh_bad[32];
    __shared__ uint4 sh_cache[1024];  // 16 KiB: caches up to k = 8192 BF16 values!

    const int row = blockIdx.x;
    if (row >= m) return;
    const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(row) * k;
    uint8_t* o_row = x_fp8 + static_cast<int64_t>(row) * k;
    const bool use_cache = (vec8_ok != 0) && (k <= 8192) && ((k & 7) == 0);

    float amax = 0.0f;
    int32_t bad = 0;

    if (vec8_ok) {
        const int k8 = k >> 3;
        const uint4* xv8 = reinterpret_cast<const uint4*>(x_row);
        for (int i = threadIdx.x; i < k8; i += blockDim.x) {
            const uint4 u = xv8[i];
            if (use_cache) sh_cache[i] = u;
            const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
            const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
            const float2 f2 = es_diff_internal::bf162_to_f2(u.z);
            const float2 f3 = es_diff_internal::bf162_to_f2(u.w);
            if (!isfinite(f0.x) || !isfinite(f0.y) || !isfinite(f1.x) || !isfinite(f1.y) ||
                !isfinite(f2.x) || !isfinite(f2.y) || !isfinite(f3.x) || !isfinite(f3.y)) {
                bad = 1;
            } else {
                amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
            }
        }
        for (int col = (k8 << 3) + threadIdx.x; col < k; col += blockDim.x) {
            const float v = __bfloat162float(x_row[col]);
            if (!isfinite(v)) bad = 1;
            else amax = fmaxf(amax, fabsf(v));
        }
    } else {
        for (int col = threadIdx.x; col < k; col += blockDim.x) {
            const float v = __bfloat162float(x_row[col]);
            if (!isfinite(v)) bad = 1;
            else amax = fmaxf(amax, fabsf(v));
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
        bad |= __shfl_xor_sync(0xFFFFFFFFu, bad, offset);
    }
    if (lane == 0) { sh_max[warp] = amax; sh_bad[warp] = bad; }
    __syncthreads();
    if (warp == 0) {
        float tm = (lane < num_warps) ? sh_max[lane] : 0.0f;
        int32_t tb = (lane < num_warps) ? sh_bad[lane] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, offset));
            tb |= __shfl_xor_sync(0xFFFFFFFFu, tb, offset);
        }
        if (lane == 0) { sh_max[0] = tm; sh_bad[0] = tb; }
    }
    __syncthreads();

    const int32_t row_bad = sh_bad[0];
    const float row_amax = sh_max[0];
    constexpr float kFp8MinAmax = kFp8E4M3Max * FLT_MIN;
    const bool row_sub = (row_bad == 0 && row_amax < kFp8MinAmax);
    const float scale = (row_bad != 0) ? quiet_nan_f32() : (row_sub ? 0.0f : (row_amax / kFp8E4M3Max));
    float inv_scale = (row_bad == 0 && !row_sub) ? (kFp8E4M3Max / row_amax) : 0.0f;
    if (!isfinite(inv_scale)) inv_scale = 0.0f;

    if (threadIdx.x == 0) {
        x_scale[row] = (inv_scale == 0.0f && row_bad == 0) ? 0.0f : scale;
    }

    if (vec8_ok) {
        const int k8 = k >> 3;
        const uint4* xv8 = use_cache ? sh_cache : reinterpret_cast<const uint4*>(x_row);
        uint2* ov8 = reinterpret_cast<uint2*>(o_row);
        for (int i = threadIdx.x; i < k8; i += blockDim.x) {
            if (row_bad != 0) {
                ov8[i] = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
            } else if (inv_scale == 0.0f) {
                ov8[i] = make_uint2(0u, 0u);
            } else {
                const uint4 u = xv8[i];
                const float2 f0 = es_diff_internal::bf162_to_f2(u.x);
                const float2 f1 = es_diff_internal::bf162_to_f2(u.y);
                const float2 f2 = es_diff_internal::bf162_to_f2(u.z);
                const float2 f3 = es_diff_internal::bf162_to_f2(u.w);
                ov8[i] = make_uint2(
                    f4_to_e4m3x4(f0.x * inv_scale, f0.y * inv_scale, f1.x * inv_scale, f1.y * inv_scale),
                    f4_to_e4m3x4(f2.x * inv_scale, f2.y * inv_scale, f3.x * inv_scale, f3.y * inv_scale));
            }
        }
        for (int col = (k8 << 3) + threadIdx.x; col < k; col += blockDim.x) {
            const float v = __bfloat162float(x_row[col]);
            o_row[col] = (row_bad != 0) ? 0x7Fu : ((inv_scale == 0.0f) ? 0u : f32_to_e4m3_satfinite(v * inv_scale));
        }
    } else {
        for (int col = threadIdx.x; col < k; col += blockDim.x) {
            const float v = __bfloat162float(x_row[col]);
            o_row[col] = (row_bad != 0) ? 0x7Fu : ((inv_scale == 0.0f) ? 0u : f32_to_e4m3_satfinite(v * inv_scale));
        }
    }
}

__global__ __launch_bounds__(256) void fp8_scale_bias_to_bf16_kernel(
    const float* __restrict__ in_f32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t m,
    int32_t n)
{
    const int64_t total = static_cast<int64_t>(m) * n;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int32_t r = static_cast<int32_t>(idx / n);
        const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * n);
        const float b = bias_bf16 ? __bfloat162float(bias_bf16[c]) : 0.0f;
        const float xs = x_scale[r];
        const float ws = w_scale[c];
        const float prod = (!isfinite(xs) || !isfinite(ws)) ? __int_as_float(0x7FC00000) : (xs * ws);
        out_bf16[idx] = __float2bfloat16_rn(fmaf(in_f32[idx], prod, b));
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// 16B-aligned XOR-swizzled 2-stage cp.async native FP8 E4M3 TensorCore GEMM (sm_89/sm_120a).
__global__ __launch_bounds__(256) void linear_fp8_e4m3_native_mma_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t al16_in)
{
    // 2 stages x (64x32 + 64x32) = 8 KiB, 16B-aligned XOR-swizzled (zero bank conflicts).
    __shared__ __align__(16) uint8_t sh_a[2][64][32];
    __shared__ __align__(16) uint8_t sh_b[2][64][32];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;

    float c0[4] = {}, c1[4] = {}, c2[4] = {}, c3[4] = {};
    const int num_kt = (k + 31) / 32;

    // 128 threads load 64x32 = 2048 B via 16B cp.async (tid < 128 -> A, tid >= 128 -> B).
    const bool is_b_loader = (tid >= 128);
    const int ltid = tid & 127;
    const int lr = ltid >> 1;      // 0..63
    const int lk = (ltid & 1) << 4; // 0 or 16
    const int lswz = (lk >> 4) ^ (lr & 1);

    auto issue_stage = [&](int stage, int kt) {
        const int k0 = kt * 32;
        if (al16_in) {
            if (!is_b_loader) {
                const int mr = m0 + lr;
                const int ok = (mr < m && k0 + lk + 15 < k) ? 16 : 0;
                fp8_cp_async16(&sh_a[stage][lr][lswz << 4],
                    x_fp8 + static_cast<int64_t>(ok ? mr : 0) * k + (ok ? (k0 + lk) : 0), ok);
            } else {
                const int nc = n0 + lr;
                const int ok = (nc < n && k0 + lk + 15 < k) ? 16 : 0;
                fp8_cp_async16(&sh_b[stage][lr][lswz << 4],
                    w_fp8 + static_cast<int64_t>(ok ? nc : 0) * k + (ok ? (k0 + lk) : 0), ok);
            }
            fp8_cp_commit();
        } else {
            const int sr = tid >> 2, sk = (tid & 3) * 8;
            const int mr = m0 + sr, nc = n0 + sr, kg = k0 + sk;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c = sk + j;
                const int sw = ((c >> 4) ^ (sr & 1)) << 4 | (c & 15);
                sh_a[stage][sr][sw] = (mr < m && kg + j < k) ? x_fp8[static_cast<int64_t>(mr) * k + kg + j] : 0u;
                sh_b[stage][sr][sw] = (nc < n && kg + j < k) ? w_fp8[static_cast<int64_t>(nc) * k + kg + j] : 0u;
            }
        }
    };

    if (num_kt > 0) issue_stage(0, 0);

    for (int kt = 0; kt < num_kt; ++kt) {
        const int stage = kt & 1;
        const bool has_next = (kt + 1 < num_kt);
        if (has_next) issue_stage(stage ^ 1, kt + 1);
        if (al16_in) {
            if (has_next) fp8_cp_wait<1>();
            else fp8_cp_wait<0>();
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        const int r0 = wm * 16 + g, r1 = r0 + 8;
        const int a_off0 = ((r0 & 1) << 4) + t * 4;
        const int a_off1 = ((r1 & 1) << 4) + t * 4;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[stage][r0][a_off0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[stage][r1][a_off1]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[stage][r0][a_off0 ^ 16]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[stage][r1][a_off1 ^ 16]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int bc = wn * 32 + nt * 8 + g;
            const int b_off0 = ((bc & 1) << 4) + t * 4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[stage][bc][b_off0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[stage][bc][b_off0 ^ 16]);
            mma_m16n8k32_e4m3(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
        }
#else
        const int r0 = wm * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = wn * 32 + nt * 8 + t * 2, col1 = col0 + 1;
            for (int kk = 0; kk < 32; ++kk) {
                const int s0 = ((kk >> 4) ^ (r0 & 1)) << 4 | (kk & 15);
                const int s1 = ((kk >> 4) ^ (r1 & 1)) << 4 | (kk & 15);
                const int sb0 = ((kk >> 4) ^ (col0 & 1)) << 4 | (kk & 15);
                const int sb1 = ((kk >> 4) ^ (col1 & 1)) << 4 | (kk & 15);
                const float fa0 = __bfloat162float(e4m3_to_bf16_exact(sh_a[stage][r0][s0]));
                const float fa1 = __bfloat162float(e4m3_to_bf16_exact(sh_a[stage][r1][s1]));
                const float fb0 = __bfloat162float(e4m3_to_bf16_exact(sh_b[stage][col0][sb0]));
                const float fb1 = __bfloat162float(e4m3_to_bf16_exact(sh_b[stage][col1][sb1]));
                c0[nt] = fmaf(fa0, fb0, c0[nt]); c1[nt] = fmaf(fa0, fb1, c1[nt]);
                c2[nt] = fmaf(fa1, fb0, c2[nt]); c3[nt] = fmaf(fa1, fb1, c3[nt]);
            }
        }
#endif
        __syncthreads();
    }

    const int mr0 = m0 + wm * 16 + g, mr1 = mr0 + 8;
    const float sx0 = (mr0 < m) ? x_scale[mr0] : 0.0f;
    const float sx1 = (mr1 < m) ? x_scale[mr1] : 0.0f;
    const bool out_al4 = ((reinterpret_cast<uintptr_t>(out_bf16) & 3u) == 0u) && ((n & 1) == 0);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int nc0 = n0 + wn * 32 + nt * 8 + t * 2, nc1 = nc0 + 1;
        const float sw0 = (nc0 < n) ? w_scale[nc0] : 0.0f;
        const float sw1 = (nc1 < n) ? w_scale[nc1] : 0.0f;
        const float bias0 = (bias_bf16 && nc0 < n) ? __bfloat162float(bias_bf16[nc0]) : 0.0f;
        const float bias1 = (bias_bf16 && nc1 < n) ? __bfloat162float(bias_bf16[nc1]) : 0.0f;
        if (mr0 < m) {
            const int64_t o0 = static_cast<int64_t>(mr0) * n + nc0;
            if (out_al4 && nc1 < n) {
                *reinterpret_cast<uint32_t*>(out_bf16 + o0) = es_diff_internal::f2_to_bf162(
                    make_float2(fmaf(c0[nt], sx0 * sw0, bias0), fmaf(c1[nt], sx0 * sw1, bias1)));
            } else {
                if (nc0 < n) out_bf16[o0] = __float2bfloat16_rn(fmaf(c0[nt], sx0 * sw0, bias0));
                if (nc1 < n) out_bf16[o0 + 1] = __float2bfloat16_rn(fmaf(c1[nt], sx0 * sw1, bias1));
            }
        }
        if (mr1 < m) {
            const int64_t o1 = static_cast<int64_t>(mr1) * n + nc0;
            if (out_al4 && nc1 < n) {
                *reinterpret_cast<uint32_t*>(out_bf16 + o1) = es_diff_internal::f2_to_bf162(
                    make_float2(fmaf(c2[nt], sx1 * sw0, bias0), fmaf(c3[nt], sx1 * sw1, bias1)));
            } else {
                if (nc0 < n) out_bf16[o1] = __float2bfloat16_rn(fmaf(c2[nt], sx1 * sw0, bias0));
                if (nc1 < n) out_bf16[o1 + 1] = __float2bfloat16_rn(fmaf(c3[nt], sx1 * sw1, bias1));
            }
        }
    }
}

// sm_87-compatible FP8 E4M3 linear kernel: uint2 (8B) loads + 256-entry SMEM LUT
// -> native BF16 mma.sync.aligned.m16n8k16.
__global__ __launch_bounds__(256) void linear_fp8_e4m3_sm87_bf16_mma_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t m,
    int32_t k,
    int32_t n)
{
    __shared__ __align__(16) __nv_bfloat16 sh_lut[256];
    __shared__ __align__(16) __nv_bfloat16 sh_a[64][40];
    __shared__ __align__(16) __nv_bfloat16 sh_b[64][40];

    const int tid = threadIdx.x;
    sh_lut[tid] = e4m3_to_bf16_exact(static_cast<uint8_t>(tid));
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const bool vec_k8 = ((k & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(x_fp8) | reinterpret_cast<uintptr_t>(w_fp8)) & 7u) == 0u);

    float c0[4] = {}, c1[4] = {}, c2[4] = {}, c3[4] = {};

    for (int k0 = 0; k0 < k; k0 += 32) {
        const int lr = tid >> 2, lk = (tid & 3) * 8;
        const int mr = m0 + lr, nc = n0 + lr, kg = k0 + lk;
        if (vec_k8 && kg + 7 < k) {
            if (mr < m) {
                const uint2 ua = *reinterpret_cast<const uint2*>(x_fp8 + static_cast<int64_t>(mr) * k + kg);
                sh_a[lr][lk + 0] = sh_lut[ua.x & 0xFFu];
                sh_a[lr][lk + 1] = sh_lut[(ua.x >> 8) & 0xFFu];
                sh_a[lr][lk + 2] = sh_lut[(ua.x >> 16) & 0xFFu];
                sh_a[lr][lk + 3] = sh_lut[ua.x >> 24];
                sh_a[lr][lk + 4] = sh_lut[ua.y & 0xFFu];
                sh_a[lr][lk + 5] = sh_lut[(ua.y >> 8) & 0xFFu];
                sh_a[lr][lk + 6] = sh_lut[(ua.y >> 16) & 0xFFu];
                sh_a[lr][lk + 7] = sh_lut[ua.y >> 24];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_a[lr][lk + j] = sh_lut[0];
            }
            if (nc < n) {
                const uint2 ub = *reinterpret_cast<const uint2*>(w_fp8 + static_cast<int64_t>(nc) * k + kg);
                sh_b[lr][lk + 0] = sh_lut[ub.x & 0xFFu];
                sh_b[lr][lk + 1] = sh_lut[(ub.x >> 8) & 0xFFu];
                sh_b[lr][lk + 2] = sh_lut[(ub.x >> 16) & 0xFFu];
                sh_b[lr][lk + 3] = sh_lut[ub.x >> 24];
                sh_b[lr][lk + 4] = sh_lut[ub.y & 0xFFu];
                sh_b[lr][lk + 5] = sh_lut[(ub.y >> 8) & 0xFFu];
                sh_b[lr][lk + 6] = sh_lut[(ub.y >> 16) & 0xFFu];
                sh_b[lr][lk + 7] = sh_lut[ub.y >> 24];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh_b[lr][lk + j] = sh_lut[0];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t qa = (mr < m && kg + j < k) ? x_fp8[static_cast<int64_t>(mr) * k + kg + j] : 0u;
                const uint8_t qb = (nc < n && kg + j < k) ? w_fp8[static_cast<int64_t>(nc) * k + kg + j] : 0u;
                sh_a[lr][lk + j] = sh_lut[qa];
                sh_b[lr][lk + j] = sh_lut[qb];
            }
        }
        __syncthreads();

        const int r0 = wm * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[r0][kk + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[r1][kk + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[r0][kk + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[r1][kk + 8 + t * 2]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int bc = wn * 32 + nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[bc][kk + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[bc][kk + 8 + t * 2]);
                mma_m16n8k16_bf16(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int mr0 = m0 + wm * 16 + g, mr1 = mr0 + 8;
    const float sx0 = (mr0 < m) ? x_scale[mr0] : 0.0f;
    const float sx1 = (mr1 < m) ? x_scale[mr1] : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int nc0 = n0 + wn * 32 + nt * 8 + t * 2, nc1 = nc0 + 1;
        const float sw0 = (nc0 < n) ? w_scale[nc0] : 0.0f;
        const float sw1 = (nc1 < n) ? w_scale[nc1] : 0.0f;
        const float bias0 = (bias_bf16 && nc0 < n) ? __bfloat162float(bias_bf16[nc0]) : 0.0f;
        const float bias1 = (bias_bf16 && nc1 < n) ? __bfloat162float(bias_bf16[nc1]) : 0.0f;
        if (mr0 < m && nc0 < n) out_bf16[static_cast<int64_t>(mr0) * n + nc0] = __float2bfloat16_rn(fmaf(c0[nt], sx0 * sw0, bias0));
        if (mr0 < m && nc1 < n) out_bf16[static_cast<int64_t>(mr0) * n + nc1] = __float2bfloat16_rn(fmaf(c1[nt], sx0 * sw1, bias1));
        if (mr1 < m && nc0 < n) out_bf16[static_cast<int64_t>(mr1) * n + nc0] = __float2bfloat16_rn(fmaf(c2[nt], sx1 * sw0, bias0));
        if (mr1 < m && nc1 < n) out_bf16[static_cast<int64_t>(mr1) * n + nc1] = __float2bfloat16_rn(fmaf(c3[nt], sx1 * sw1, bias1));
    }
}

}  // namespace

extern "C" es_status_t es_diff_linear_fp8_e4m3_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const float* w_scale,
    const void* bias_bf16,
    void* out_bf16,
    uint8_t* x_fp8_scratch,
    float* x_scale_scratch,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t force_sm87_path,
    es_stream_t stream)
{
    if (!x_bf16 || !w_fp8 || !w_scale || !out_bf16) return ES_ERR_INVALID_ARG;
    if (!x_fp8_scratch || !x_scale_scratch) return ES_ERR_INVALID_ARG;
    if (m <= 0 || k <= 0 || n <= 0) return ES_ERR_INVALID_ARG;
    const int64_t fp8_gy = (static_cast<int64_t>(m) + 63) / 64;
    if (fp8_gy > 65535) return ES_ERR_INVALID_ARG;

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int32_t q_vec8 =
        (((k & 7) == 0) &&
         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
         ((reinterpret_cast<uintptr_t>(x_fp8_scratch) & 7u) == 0u)) ? 1 : 0;
    quant_act_fp8_e4m3_kernel<<<m, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), x_fp8_scratch, x_scale_scratch, m, k, q_vec8);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    const es_diff_internal::DiffDevCap cap = es_diff_internal::query_dev_cap();
    const bool use_sm87 = (force_sm87_path != 0) || !cap.valid || !cap.has_fp8_mma;

    if (!use_sm87 && m >= 64 && ((m | n | k) & 15) == 0) {
        const size_t out_f32_bytes = static_cast<size_t>(m) * n * sizeof(float);
        float* tmp_f32 = static_cast<float*>(es_diff_internal::diff_stream_scratch_get(
            es_diff_internal::kDiffScratchFp8OutF32, out_f32_bytes, s));
        if (tmp_f32 && es_diff_internal::diff_lt_gemm_fp8_to_f32(
                x_fp8_scratch, w_fp8, tmp_f32, m, n, k, s)) {
            const int64_t total = static_cast<int64_t>(m) * n;
            const int blocks = es_diff_internal::grid_for_elems(total, 256);
            fp8_scale_bias_to_bf16_kernel<<<blocks, 256, 0, s>>>(
                tmp_f32, x_scale_scratch, w_scale,
                static_cast<const __nv_bfloat16*>(bias_bf16),
                static_cast<__nv_bfloat16*>(out_bf16), m, n);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }

    const int64_t fp8_gx = (static_cast<int64_t>(n) + 63LL) / 64LL;
    if (fp8_gx <= 0 || fp8_gx > 2147483647LL || fp8_gy <= 0 || fp8_gy > 65535LL) {
        return ES_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<unsigned>(fp8_gx), static_cast<unsigned>(fp8_gy));
    if (use_sm87) {
        linear_fp8_e4m3_sm87_bf16_mma_kernel<<<grid, 256, 0, s>>>(
            x_fp8_scratch, w_fp8, x_scale_scratch, w_scale,
            static_cast<const __nv_bfloat16*>(bias_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), m, k, n);
    } else {
        const int32_t al16_in =
            (((reinterpret_cast<uintptr_t>(x_fp8_scratch) | reinterpret_cast<uintptr_t>(w_fp8)) & 15u) == 0u &&
             ((k & 15) == 0)) ? 1 : 0;
        linear_fp8_e4m3_native_mma_kernel<<<grid, 256, 0, s>>>(
            x_fp8_scratch, w_fp8, x_scale_scratch, w_scale,
            static_cast<const __nv_bfloat16*>(bias_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), m, k, n, al16_in);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
