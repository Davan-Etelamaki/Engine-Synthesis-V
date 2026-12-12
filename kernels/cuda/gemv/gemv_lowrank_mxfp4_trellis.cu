#include "es_kernels/gemv.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Common Device Primitives (sm_87 / sm_89 / sm_120a)
// ============================================================================

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __forceinline__ float decode_e2m1_nib(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}
#endif

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
__device__ __forceinline__ uint8_t encode_e2m1_scalar(float v) {
    float av = fabsf(v);
    uint8_t idx = (uint8_t)((av > 0.25f) + (av >= 0.75f) + (av > 1.25f) + (av >= 1.75f) +
                            (av > 2.50f) + (av >= 3.50f) + (av > 5.00f));
    return (uint8_t)(idx | ((__float_as_uint(v) >> 28) & 8u));
}
#endif

__device__ __forceinline__ uint8_t encode_e2m1x2(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint16_t out_b = 0;
    asm("{ .reg .b8 __$t1; \n"
        "  cvt.rn.satfinite.e2m1x2.f32 __$t1, %2, %1; \n"
        "  mov.b16 %0, {__$t1, 0}; }\n"
        : "=h"(out_b) : "f"(x0), "f"(x1));
    return (uint8_t)(out_b & 0xFFu);
#else
    return (uint8_t)(encode_e2m1_scalar(x0) | (uint8_t)(encode_e2m1_scalar(x1) << 4));
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __forceinline__ float decode_ue4m3(uint8_t u) {
    __nv_fp8_e4m3 f8;
    f8.__x = (uint8_t)(u & 0x7Fu);
    return (float)f8;
}

__device__ __forceinline__ float decode_ue8m0(uint8_t u) {
    if (u == 0xFFu || u == 0x00u) return 0.0f;
    return __uint_as_float((uint32_t)u << 23);
}
#endif

__device__ __forceinline__ float warp_redux_max_nonneg(float v) {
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

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t pack_half2_u32(half h0, half h1) {
    half2 h2 = __halves2half2(h0, h1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// ============================================================================
// 1. 3-Instruction Carry-Bit Ceiling UE8M0 Scale Extraction & Quantization
// ============================================================================

__device__ __forceinline__ void ue8m0_ceil_scale_from_amax(
    float amax,
    bool is_fp8,
    uint8_t& out_sf_exp,
    float& out_sf_inv)
{
    if (!(amax > 0.0f)) {
        out_sf_exp = is_fp8 ? 105u : 1u;
        out_sf_inv = __uint_as_float((254u - (uint32_t)out_sf_exp) << 23);
        return;
    }
    const uint32_t kQuantMaxMantissa = (is_fp8 ? 0x60u : 0x40u) << 16;
    const uint32_t kQuantMaxExponent = is_fp8 ? 8u : 2u;
    const uint32_t kMinSFExponent    = is_fp8 ? 105u : 1u;

    const uint32_t amax_bits = __float_as_uint(amax) & 0x7FFFFFFFu;
    const uint32_t rounded_exp = (amax_bits + 0x007FFFFFu - kQuantMaxMantissa) >> 23;
    const uint32_t floor_exp = kMinSFExponent + kQuantMaxExponent;
    uint32_t sf_exp = ((rounded_exp > floor_exp) ? rounded_exp : floor_exp) - kQuantMaxExponent;
    if (sf_exp >= 0xFFu) sf_exp = 0xFEu;  // Strictly forbid 0xFF (NaN in UE8M0)

    out_sf_exp = (uint8_t)sf_exp;
    out_sf_inv = __uint_as_float((254u - sf_exp) << 23);
}

// Grid: (padded_rows, K / 32, 1), block: 32 (1 warp = 1 group of 32 elements).
__global__ __launch_bounds__(32)
void ue8m0_ceil_scale_quant_f16_kernel(
    const half* __restrict__ x_f16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf_ue8m0,
    float* __restrict__ out_sf_inv,
    int32_t active_rows,
    int32_t padded_rows,
    int32_t K,
    int32_t is_fp8)
{
    const int32_t row = (int32_t)blockIdx.x;
    const int32_t grp = (int32_t)blockIdx.y;
    const int lane = (int)threadIdx.x & 31;
    const int32_t groups_per_row = K >> 5;
    if (row >= padded_rows || grp >= groups_per_row) return;

    const size_t sf_idx = (size_t)row * (size_t)groups_per_row + (size_t)grp;

    // Padding rows MUST write finite zero (0x00), NEVER 0xFF (NaN in UE8M0).
    if (row >= active_rows) {
        if (is_fp8) {
            out_q[(size_t)row * (size_t)K + (size_t)grp * 32ULL + (size_t)lane] = 0x00u;
        } else if (lane < 16) {
            out_q[(size_t)row * (size_t)(K >> 1) + (size_t)grp * 16ULL + (size_t)lane] = 0x00u;
        }
        if (lane == 0) {
            out_sf_ue8m0[sf_idx] = 0x00u;
            if (out_sf_inv) out_sf_inv[sf_idx] = 0.0f;
        }
        return;
    }

    const float val = __half2float(x_f16[(size_t)row * (size_t)K + (size_t)grp * 32ULL + (size_t)lane]);
    const float amax = warp_redux_max_nonneg(fabsf(val));

    uint8_t sf_exp = 0u;
    float sf_inv = 0.0f;
    ue8m0_ceil_scale_from_amax(amax, is_fp8 != 0, sf_exp, sf_inv);

    if (lane == 0) {
        out_sf_ue8m0[sf_idx] = sf_exp;
        if (out_sf_inv) out_sf_inv[sf_idx] = sf_inv;
    }

    const float scaled = val * sf_inv;
    if (is_fp8) {
        __nv_fp8_e4m3 f8(scaled);
        out_q[(size_t)row * (size_t)K + (size_t)grp * 32ULL + (size_t)lane] = f8.__x;
    } else {
        const float partner = __shfl_down_sync(0xffffffffu, scaled, 1);
        if ((lane & 1) == 0) {
            out_q[(size_t)row * (size_t)(K >> 1) + (size_t)grp * 16ULL + (size_t)(lane >> 1)] =
                encode_e2m1x2(scaled, partner);
        }
    }
}

// ============================================================================
// 2. Beta-Interleaved LoRA-Up MMA Sharing Main W4A4 FP32 Accumulators
// ============================================================================

// CTA tile: 32 x 16 (2x2 warps, each warp computes one 16 x 8 tile).
// Grid: ((N + 15) / 16, (M + 31) / 32, 1), block: 128 (4 warps).
// Dynamic SMEM: (32 * R + 16 * R) * sizeof(half).
__global__ __launch_bounds__(128)
void lora_interleaved_w4a4_mma_f16_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf_ue4m3,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_sf_ue4m3,
    const half* __restrict__ lora_a_f16,
    const half* __restrict__ lora_u_f16,
    half* __restrict__ out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t R,
    float alpha,
    float lora_scale)
{
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..1
    const int warp_n = warp_id & 1;   // 0..1
    const int g = lane >> 2;          // 0..7
    const int t = lane & 3;           // 0..3

    const int cta_m = (int)blockIdx.y * 32;
    const int cta_n = (int)blockIdx.x * 16;
    const int k_bytes = K >> 1;
    const int k_sfs = K >> 4;
    const int k_atoms = K >> 6;
    const int r_atoms = R >> 4;

    extern __shared__ half sh_lora[];
    half* sh_la = sh_lora;             // [32, R]
    half* sh_lu = sh_lora + 32 * R;    // [16, R]

    __shared__ alignas(16) uint8_t sh_a[32][32];
    __shared__ alignas(16) uint8_t sh_b[16][32];
    __shared__ alignas(16) uint8_t sh_sfa[32][4];
    __shared__ alignas(16) uint8_t sh_sfb[16][4];

    // Prolog: preload small LoRA slabs L_A[32, R] and L_U[16, R] into SMEM once.
    // Fold (lora_scale / alpha) into L_A so LoRA MMA accumulates directly into c0..c3.
    const float la_mult = (alpha != 0.0f) ? (lora_scale / alpha) : 0.0f;
    for (int idx = tid; idx < 32 * R; idx += 128) {
        const int r_m = idx / R;
        const int r_k = idx - r_m * R;
        const int gm = cta_m + r_m;
        float v = (gm < M) ? (__half2float(lora_a_f16[(size_t)gm * (size_t)R + (size_t)r_k]) * la_mult) : 0.0f;
        sh_la[idx] = __float2half(v);
    }
    for (int idx = tid; idx < 16 * R; idx += 128) {
        const int r_n = idx / R;
        const int r_k = idx - r_n * R;
        const int gn = cta_n + r_n;
        sh_lu[idx] = (gn < N) ? lora_u_f16[(size_t)gn * (size_t)R + (size_t)r_k] : __float2half(0.0f);
    }
    __syncthreads();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    const int stride = (r_atoms > 0 && k_atoms >= r_atoms) ? (k_atoms / r_atoms) : 1;
    int r_next = 0;
    int next_lora_at = 0;

    auto issue_lora_mma_atom = [&](int r_atom_idx) {
        const int rk = r_atom_idx * 16;
        const int lm0 = warp_m * 16 + g;
        const int lm1 = lm0 + 8;
        const int ln0 = warp_n * 8 + g;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t la0 = pack_half2_u32(sh_la[lm0 * R + rk + t * 2],     sh_la[lm0 * R + rk + t * 2 + 1]);
        const uint32_t la1 = pack_half2_u32(sh_la[lm1 * R + rk + t * 2],     sh_la[lm1 * R + rk + t * 2 + 1]);
        const uint32_t la2 = pack_half2_u32(sh_la[lm0 * R + rk + 8 + t * 2], sh_la[lm0 * R + rk + 8 + t * 2 + 1]);
        const uint32_t la3 = pack_half2_u32(sh_la[lm1 * R + rk + 8 + t * 2], sh_la[lm1 * R + rk + 8 + t * 2 + 1]);
        const uint32_t lu0 = pack_half2_u32(sh_lu[ln0 * R + rk + t * 2],     sh_lu[ln0 * R + rk + t * 2 + 1]);
        const uint32_t lu1 = pack_half2_u32(sh_lu[ln0 * R + rk + 8 + t * 2], sh_lu[ln0 * R + rk + 8 + t * 2 + 1]);
        mma_m16n8k16_f16_f32(c0, c1, c2, c3, la0, la1, la2, la3, lu0, lu1);
#else
        const int col0 = warp_n * 8 + t * 2;
        const int col1 = col0 + 1;
        for (int kk = 0; kk < 16; ++kk) {
            float a_0 = __half2float(sh_la[lm0 * R + rk + kk]);
            float a_1 = __half2float(sh_la[lm1 * R + rk + kk]);
            float b_0 = __half2float(sh_lu[col0 * R + rk + kk]);
            float b_1 = __half2float(sh_lu[col1 * R + rk + kk]);
            c0 += a_0 * b_0;
            c1 += a_0 * b_1;
            c2 += a_1 * b_0;
            c3 += a_1 * b_1;
        }
#endif
    };

    for (int kt = 0; kt < k_atoms; ++kt) {
        const int k_byte_off = kt * 32;
        const int k_sf_off = kt * 4;

        // Cooperative load of sh_a[32][32] and sh_b[16][32] (uint32 vectorized)
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int r = idx >> 3;
            const int w = idx & 7;
            const int gm = cta_m + r;
            reinterpret_cast<uint32_t*>(sh_a[r])[w] =
                (gm < M) ? *reinterpret_cast<const uint32_t*>(a_fp4 + (size_t)gm * (size_t)k_bytes + k_byte_off + w * 4) : 0u;
        }
        for (int idx = tid; idx < 16 * 8; idx += 128) {
            const int c = idx >> 3;
            const int w = idx & 7;
            const int gn = cta_n + c;
            reinterpret_cast<uint32_t*>(sh_b[c])[w] =
                (gn < N) ? *reinterpret_cast<const uint32_t*>(b_fp4 + (size_t)gn * (size_t)k_bytes + k_byte_off + w * 4) : 0u;
        }
        if (tid < 32) {
            const int gm = cta_m + tid;
            *reinterpret_cast<uint32_t*>(sh_sfa[tid]) =
                (gm < M) ? *reinterpret_cast<const uint32_t*>(a_sf_ue4m3 + (size_t)gm * (size_t)k_sfs + k_sf_off) : 0u;
        }
        if (tid < 16) {
            const int gn = cta_n + tid;
            *reinterpret_cast<uint32_t*>(sh_sfb[tid]) =
                (gn < N) ? *reinterpret_cast<const uint32_t*>(b_sf_ue4m3 + (size_t)gn * (size_t)k_sfs + k_sf_off) : 0u;
        }
        __syncthreads();

        const int rm0 = warp_m * 16 + g;
        const int rm1 = rm0 + 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        const int rn0 = warp_n * 8 + g;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[rm0][t * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[rm1][t * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[rm0][16 + t * 4]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[rm1][16 + t * 4]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[rn0][t * 4]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[rn0][16 + t * 4]);

        uint32_t sfa = 0u;
        if (t == 0)      sfa = *reinterpret_cast<const uint32_t*>(&sh_sfa[rm0][0]);
        else if (t == 1) sfa = *reinterpret_cast<const uint32_t*>(&sh_sfa[rm1][0]);
        uint32_t sfb = (t == 0) ? *reinterpret_cast<const uint32_t*>(&sh_sfb[rn0][0]) : 0u;

        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
        const int col0 = warp_n * 8 + t * 2;
        const int col1 = col0 + 1;
        for (int sb = 0; sb < 4; ++sb) {
            const float sa0 = decode_ue4m3(sh_sfa[rm0][sb]);
            const float sa1 = decode_ue4m3(sh_sfa[rm1][sb]);
            const float sb0 = decode_ue4m3(sh_sfb[col0][sb]);
            const float sb1 = decode_ue4m3(sh_sfb[col1][sb]);
            float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
            for (int kk = 0; kk < 8; ++kk) {
                uint8_t ba0 = sh_a[rm0][sb * 8 + kk];
                uint8_t ba1 = sh_a[rm1][sb * 8 + kk];
                uint8_t bb0 = sh_b[col0][sb * 8 + kk];
                uint8_t bb1 = sh_b[col1][sb * 8 + kk];
                p00 += decode_e2m1_nib(ba0 & 0xFu) * decode_e2m1_nib(bb0 & 0xFu) +
                       decode_e2m1_nib(ba0 >> 4)   * decode_e2m1_nib(bb0 >> 4);
                p01 += decode_e2m1_nib(ba0 & 0xFu) * decode_e2m1_nib(bb1 & 0xFu) +
                       decode_e2m1_nib(ba0 >> 4)   * decode_e2m1_nib(bb1 >> 4);
                p10 += decode_e2m1_nib(ba1 & 0xFu) * decode_e2m1_nib(bb0 & 0xFu) +
                       decode_e2m1_nib(ba1 >> 4)   * decode_e2m1_nib(bb0 >> 4);
                p11 += decode_e2m1_nib(ba1 & 0xFu) * decode_e2m1_nib(bb1 & 0xFu) +
                       decode_e2m1_nib(ba1 >> 4)   * decode_e2m1_nib(bb1 >> 4);
            }
            c0 += p00 * sa0 * sb0;
            c1 += p01 * sa0 * sb1;
            c2 += p10 * sa1 * sb0;
            c3 += p11 * sa1 * sb1;
        }
#endif

        // Beta-interleaved LoRA-up MMA into the exact same c0..c3 accumulators.
        if (r_next < r_atoms && kt == next_lora_at) {
            issue_lora_mma_atom(r_next);
            ++r_next;
            next_lora_at += stride;
        }
        __syncthreads();
    }

    // Drain any remaining LoRA-up atoms when R/16 > K/64.
    while (r_next < r_atoms) {
        issue_lora_mma_atom(r_next);
        ++r_next;
    }

    // Single global HBM write (zero separate LoRA-up read-modify-write).
    const int gm0 = cta_m + warp_m * 16 + g;
    const int gm1 = gm0 + 8;
    const int gn0 = cta_n + warp_n * 8 + t * 2;
    const int gn1 = gn0 + 1;
    if (gm0 < M) {
        if (gn0 < N) out_f16[(size_t)gm0 * (size_t)N + (size_t)gn0] = __float2half(c0 * alpha);
        if (gn1 < N) out_f16[(size_t)gm0 * (size_t)N + (size_t)gn1] = __float2half(c1 * alpha);
    }
    if (gm1 < M) {
        if (gn0 < N) out_f16[(size_t)gm1 * (size_t)N + (size_t)gn0] = __float2half(c2 * alpha);
        if (gn1 < N) out_f16[(size_t)gm1 * (size_t)N + (size_t)gn1] = __float2half(c3 * alpha);
    }
}

// ============================================================================
// 3. Branchless Fused MXFP4 (E2M1 + UE8M0) -> FP8-E4M3 / INT8 Dequantization
// ============================================================================

__device__ __forceinline__ uint2 dequant_e2m1x8_to_e4m3x8(uint32_t qb, uint32_t exp_offset) {
    // E4M3 exponent lives in bits [6:3] (step 0x08).
    // Byte 0 stays 0x00 for exact zero; when exp_offset == 0, byte 1 becomes 0x04 (subnormal 0.5 * 2^-6).
    const uint32_t sub0 = (exp_offset == 0u) ? 0x00000400u : 0u;
    const uint32_t buf1 = exp_offset * 0x08080800u + 0x0C080000u + sub0;
    const uint32_t buf2 = exp_offset * 0x08080808u + 0x1C181410u;

    const uint32_t sel = qb & 0x77777777u;
    const uint32_t e0 = prmt_b32(buf1, buf2, sel);
    const uint32_t e1 = prmt_b32(buf1, buf2, sel >> 16);

    const uint32_t qb_sh = qb << 4;
    const uint32_t s0 = prmt_b32(qb_sh, qb, 0x5140u);
    const uint32_t s1 = prmt_b32(qb_sh, qb, 0x7362u);

    uint2 res;
    res.x = lop3_and_or(s0, 0x80808080u, e0);
    res.y = lop3_and_or(s1, 0x80808080u, e1);
    return res;
}

__device__ __forceinline__ uint2 dequant_e2m1x8_to_int8x8(uint32_t qb, uint32_t exp_offset) {
    // 2x integer grid {0, 1, 2, 3, 4, 6, 8, 12} shifted left by exp_offset (valid for exp_offset in 0..3).
    const uint32_t buf1 = 0x03020100u << exp_offset;
    const uint32_t buf2 = 0x0C080604u << exp_offset;

    const uint32_t sel = qb & 0x77777777u;
    const uint32_t m0 = prmt_b32(buf1, buf2, sel);
    const uint32_t m1 = prmt_b32(buf1, buf2, sel >> 16);

    const uint32_t qb_sh = qb << 4;
    const uint32_t s0 = prmt_b32(qb_sh, qb, 0x5140u);
    const uint32_t s1 = prmt_b32(qb_sh, qb, 0x7362u);

    // Mask out sign on zero bytes so two's complement (m - flag) ^ mask never borrows across bytes.
    const uint32_t nz0 = ((m0 | 0x80808080u) - 0x01010101u) & 0x80808080u;
    const uint32_t nz1 = ((m1 | 0x80808080u) - 0x01010101u) & 0x80808080u;
    const uint32_t flag0 = ((s0 & nz0) >> 7) & 0x01010101u;
    const uint32_t flag1 = ((s1 & nz1) >> 7) & 0x01010101u;
    const uint32_t mask0 = flag0 * 0xFFu;
    const uint32_t mask1 = flag1 * 0xFFu;

    uint2 res;
    res.x = (m0 - flag0) ^ mask0;
    res.y = (m1 - flag1) ^ mask1;
    return res;
}

// Each group has 32 weights = 4 uint32 words of E2M1 nibbles + 1 byte in sf_ue8m0_u32.
// Grid: ((num_groups * 4 + 255) / 256, 1, 1), block: 256 (1 thread = 8 weights).
__global__ __launch_bounds__(256)
void mxfp4_fp8_int8_dequant_kernel(
    const uint32_t* __restrict__ w_fp4_u32,
    const uint32_t* __restrict__ sf_ue8m0_u32,
    uint8_t* __restrict__ out_q8,
    int32_t num_groups,
    int32_t mode_int8,
    int32_t exp_bias_shift)
{
    const int32_t word_idx = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t total_words = num_groups * 4;
    if (word_idx >= total_words) return;

    const int32_t grp = word_idx >> 2;
    const uint32_t scale_word = sf_ue8m0_u32[grp >> 2];
    // Extract UE8M0 byte (grp & 3) in 1 dp4a.u32.u32 instruction.
    const uint32_t raw_exp = __dp4a(scale_word, 1u << (8 * (grp & 3)), 0u);
    const int32_t shifted = (int32_t)raw_exp - exp_bias_shift;
    const uint32_t exp_offset = (shifted < 0) ? 0u : (uint32_t)shifted;

    const uint32_t qb = w_fp4_u32[word_idx];
    uint2 out_pair;
    if (mode_int8) {
        const uint32_t clamped = (exp_offset > 3u) ? 3u : exp_offset;
        out_pair = dequant_e2m1x8_to_int8x8(qb, clamped);
    } else {
        const uint32_t clamped = (exp_offset > 12u) ? 12u : exp_offset;
        out_pair = dequant_e2m1x8_to_e4m3x8(qb, clamped);
    }
    reinterpret_cast<uint2*>(out_q8)[word_idx] = out_pair;
}

// ============================================================================
// 4. Multi-Warp Double-Buffered Block-Scaled MMA with 4-Byte Scale Reuse
// ============================================================================

// CTA tile: 32 x 32 (4 warps = 2x2 warps, each warp computes 16 x 16 = 2 m16n8 atoms).
// Double-buffered SMEM stages (stage 0 / stage 1) overlap load with MMA.
// Supports scale_vec_mode = 4 (NVFP4 UE4M3, 16-elem blocks) and
//          scale_vec_mode = 2 (MXFP4 UE8M0, 32-elem blocks, packed 4-byte scale reuse across 2 K-tiles).
// Grid: ((N + 31) / 32, (M + 31) / 32, 1), block: 128.
__global__ __launch_bounds__(128)
void sm120_multiwarp_mxmma_f16_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_sf,
    half* __restrict__ out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_vec_mode,
    float alpha)
{
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..1
    const int warp_n = warp_id & 1;   // 0..1
    const int g = lane >> 2;
    const int t = lane & 3;

    const int cta_m = (int)blockIdx.y * 32;
    const int cta_n = (int)blockIdx.x * 32;
    const int k_bytes = K >> 1;
    const int k_tiles = K >> 6;  // 64 elements per K-tile
    const bool is_mx2x = (scale_vec_mode == 2);
    const int k_sfs = is_mx2x ? (K >> 5) : (K >> 4);

    // Double-buffered SMEM stages
    __shared__ alignas(16) uint8_t sh_a[2][32][32];
    __shared__ alignas(16) uint8_t sh_b[2][32][32];
    __shared__ alignas(16) uint8_t sh_sfa[2][32][4];
    __shared__ alignas(16) uint8_t sh_sfb[2][32][4];

    auto load_stage = [&](int stage, int kt) {
        const int k_byte_off = kt * 32;
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int r = idx >> 3;
            const int w = idx & 7;
            const int gm = cta_m + r;
            reinterpret_cast<uint32_t*>(sh_a[stage][r])[w] =
                (gm < M) ? *reinterpret_cast<const uint32_t*>(a_fp4 + (size_t)gm * (size_t)k_bytes + k_byte_off + w * 4) : 0u;
        }
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int c = idx >> 3;
            const int w = idx & 7;
            const int gn = cta_n + c;
            reinterpret_cast<uint32_t*>(sh_b[stage][c])[w] =
                (gn < N) ? *reinterpret_cast<const uint32_t*>(b_fp4 + (size_t)gn * (size_t)k_bytes + k_byte_off + w * 4) : 0u;
        }
        if (tid < 32) {
            const int gm = cta_m + tid;
            if (!is_mx2x) {
                *reinterpret_cast<uint32_t*>(sh_sfa[stage][tid]) =
                    (gm < M) ? *reinterpret_cast<const uint32_t*>(a_sf + (size_t)gm * (size_t)k_sfs + kt * 4) : 0u;
            } else {
                // Pack 4 consecutive UE8M0 bytes (2 K=64 tiles = 128 K) when kt is even.
                const int pair_off = (kt & ~1) * 2;
                uint32_t w = 0u;
                if (gm < M) {
                    const uint8_t* p = a_sf + (size_t)gm * (size_t)k_sfs + pair_off;
                    const uint32_t b0 = (pair_off + 0 < k_sfs) ? (uint32_t)p[0] : 0u;
                    const uint32_t b1 = (pair_off + 1 < k_sfs) ? (uint32_t)p[1] : 0u;
                    const uint32_t b2 = (pair_off + 2 < k_sfs) ? (uint32_t)p[2] : 0u;
                    const uint32_t b3 = (pair_off + 3 < k_sfs) ? (uint32_t)p[3] : 0u;
                    w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                *reinterpret_cast<uint32_t*>(sh_sfa[stage][tid]) = w;
            }
        }
        if (tid >= 32 && tid < 64) {
            const int c = tid - 32;
            const int gn = cta_n + c;
            if (!is_mx2x) {
                *reinterpret_cast<uint32_t*>(sh_sfb[stage][c]) =
                    (gn < N) ? *reinterpret_cast<const uint32_t*>(b_sf + (size_t)gn * (size_t)k_sfs + kt * 4) : 0u;
            } else {
                const int pair_off = (kt & ~1) * 2;
                uint32_t w = 0u;
                if (gn < N) {
                    const uint8_t* p = b_sf + (size_t)gn * (size_t)k_sfs + pair_off;
                    const uint32_t b0 = (pair_off + 0 < k_sfs) ? (uint32_t)p[0] : 0u;
                    const uint32_t b1 = (pair_off + 1 < k_sfs) ? (uint32_t)p[1] : 0u;
                    const uint32_t b2 = (pair_off + 2 < k_sfs) ? (uint32_t)p[2] : 0u;
                    const uint32_t b3 = (pair_off + 3 < k_sfs) ? (uint32_t)p[3] : 0u;
                    w = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                *reinterpret_cast<uint32_t*>(sh_sfb[stage][c]) = w;
            }
        }
    };

    if (k_tiles <= 0) return;

    // 2 N-atoms per warp (each 16 x 8 -> 16 x 16 per warp)
    float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    // Prefetch stage 0
    load_stage(0, 0);
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t sfa_cached = 0u;
    uint32_t sfb_cached[2] = {0u, 0u};
#endif

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            load_stage(nxt, kt + 1);
        }

        const int rm0 = warp_m * 16 + g;
        const int rm1 = rm0 + 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[cur][rm0][t * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[cur][rm1][t * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[cur][rm0][16 + t * 4]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[cur][rm1][16 + t * 4]);

        if (!is_mx2x) {
            // 4-byte scale register sfa loaded once and reused across both N-atoms j = 0, 1.
            uint32_t sfa = 0u;
            if (t == 0)      sfa = *reinterpret_cast<const uint32_t*>(&sh_sfa[cur][rm0][0]);
            else if (t == 1) sfa = *reinterpret_cast<const uint32_t*>(&sh_sfa[cur][rm1][0]);

            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int rn = warp_n * 16 + j * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[cur][rn][t * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[cur][rn][16 + t * 4]);
                uint32_t sfb = (t == 0) ? *reinterpret_cast<const uint32_t*>(&sh_sfb[cur][rn][0]) : 0u;

                asm volatile(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
            }
        } else {
            // Reload packed 4-byte UE8M0 scale words only on even kt; reuse on odd kt via byte_id=2!
            if ((kt & 1) == 0) {
                sfa_cached = 0u;
                if (t == 0)      sfa_cached = *reinterpret_cast<const uint32_t*>(&sh_sfa[cur][rm0][0]);
                else if (t == 1) sfa_cached = *reinterpret_cast<const uint32_t*>(&sh_sfa[cur][rm1][0]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int rn = warp_n * 16 + j * 8 + g;
                    sfb_cached[j] = (t == 0) ? *reinterpret_cast<const uint32_t*>(&sh_sfb[cur][rn][0]) : 0u;
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int rn = warp_n * 16 + j * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[cur][rn][t * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[cur][rn][16 + t * 4]);
                if ((kt & 1) == 0) {
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                        : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0), "r"(b1), "r"(sfa_cached), "r"(sfb_cached[j]));
                } else {
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {2, 0}, %11, {2, 0};\n"
                        : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0), "r"(b1), "r"(sfa_cached), "r"(sfb_cached[j]));
                }
            }
        }
#else
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col0 = warp_n * 16 + j * 8 + t * 2;
            const int col1 = col0 + 1;
            if (!is_mx2x) {
                for (int sb = 0; sb < 4; ++sb) {
                    const float sa0 = decode_ue4m3(sh_sfa[cur][rm0][sb]);
                    const float sa1 = decode_ue4m3(sh_sfa[cur][rm1][sb]);
                    const float sb0 = decode_ue4m3(sh_sfb[cur][col0][sb]);
                    const float sb1 = decode_ue4m3(sh_sfb[cur][col1][sb]);
                    float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
                    for (int kk = 0; kk < 8; ++kk) {
                        uint8_t ba0 = sh_a[cur][rm0][sb * 8 + kk];
                        uint8_t ba1 = sh_a[cur][rm1][sb * 8 + kk];
                        uint8_t bb0 = sh_b[cur][col0][sb * 8 + kk];
                        uint8_t bb1 = sh_b[cur][col1][sb * 8 + kk];
                        p00 += decode_e2m1_nib(ba0 & 0xFu) * decode_e2m1_nib(bb0 & 0xFu) +
                               decode_e2m1_nib(ba0 >> 4)   * decode_e2m1_nib(bb0 >> 4);
                        p01 += decode_e2m1_nib(ba0 & 0xFu) * decode_e2m1_nib(bb1 & 0xFu) +
                               decode_e2m1_nib(ba0 >> 4)   * decode_e2m1_nib(bb1 >> 4);
                        p10 += decode_e2m1_nib(ba1 & 0xFu) * decode_e2m1_nib(bb0 & 0xFu) +
                               decode_e2m1_nib(ba1 >> 4)   * decode_e2m1_nib(bb0 >> 4);
                        p11 += decode_e2m1_nib(ba1 & 0xFu) * decode_e2m1_nib(bb1 & 0xFu) +
                               decode_e2m1_nib(ba1 >> 4)   * decode_e2m1_nib(bb1 >> 4);
                    }
                    c[j][0] += p00 * sa0 * sb0;
                    c[j][1] += p01 * sa0 * sb1;
                    c[j][2] += p10 * sa1 * sb0;
                    c[j][3] += p11 * sa1 * sb1;
                }
            } else {
                const int byte_base = (kt & 1) * 2;
                for (int sb = 0; sb < 2; ++sb) {
                    const float sa0 = decode_ue8m0(sh_sfa[cur][rm0][byte_base + sb]);
                    const float sa1 = decode_ue8m0(sh_sfa[cur][rm1][byte_base + sb]);
                    const float sb0 = decode_ue8m0(sh_sfb[cur][col0][byte_base + sb]);
                    const float sb1 = decode_ue8m0(sh_sfb[cur][col1][byte_base + sb]);
                    float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
                    for (int kk = 0; kk < 16; ++kk) {
                        uint8_t ba0 = sh_a[cur][rm0][sb * 16 + kk];
                        uint8_t ba1 = sh_a[cur][rm1][sb * 16 + kk];
                        uint8_t bb0 = sh_b[cur][col0][sb * 16 + kk];
                        uint8_t bb1 = sh_b[cur][col1][sb * 16 + kk];
                        p00 += decode_e2m1_nib(ba0 & 0xFu) * decode_e2m1_nib(bb0 & 0xFu) +
                               decode_e2m1_nib(ba0 >> 4)   * decode_e2m1_nib(bb0 >> 4);
                        p01 += decode_e2m1_nib(ba0 & 0xFu) * decode_e2m1_nib(bb1 & 0xFu) +
                               decode_e2m1_nib(ba0 >> 4)   * decode_e2m1_nib(bb1 >> 4);
                        p10 += decode_e2m1_nib(ba1 & 0xFu) * decode_e2m1_nib(bb0 & 0xFu) +
                               decode_e2m1_nib(ba1 >> 4)   * decode_e2m1_nib(bb0 >> 4);
                        p11 += decode_e2m1_nib(ba1 & 0xFu) * decode_e2m1_nib(bb1 & 0xFu) +
                               decode_e2m1_nib(ba1 >> 4)   * decode_e2m1_nib(bb1 >> 4);
                    }
                    c[j][0] += p00 * sa0 * sb0;
                    c[j][1] += p01 * sa0 * sb1;
                    c[j][2] += p10 * sa1 * sb0;
                    c[j][3] += p11 * sa1 * sb1;
                }
            }
        }
#endif
        __syncthreads();
    }

    const int gm0 = cta_m + warp_m * 16 + g;
    const int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int gn0 = cta_n + warp_n * 16 + j * 8 + t * 2;
        const int gn1 = gn0 + 1;
        if (gm0 < M) {
            if (gn0 < N) out_f16[(size_t)gm0 * (size_t)N + (size_t)gn0] = __float2half(c[j][0] * alpha);
            if (gn1 < N) out_f16[(size_t)gm0 * (size_t)N + (size_t)gn1] = __float2half(c[j][1] * alpha);
        }
        if (gm1 < M) {
            if (gn0 < N) out_f16[(size_t)gm1 * (size_t)N + (size_t)gn0] = __float2half(c[j][2] * alpha);
            if (gn1 < N) out_f16[(size_t)gm1 * (size_t)N + (size_t)gn1] = __float2half(c[j][3] * alpha);
        }
    }
}

// ============================================================================
// 5. Swap-A/B Small-M Block-Scaled GEMM + Persistent Masked Grouped MoE
// ============================================================================

// Analytic L2-optimal 1D-group swizzle choosing c in {8, 16}.
__host__ __device__ __forceinline__ int32_t choose_l2_swizzle_group(
    int32_t num_sms, int32_t b_primary, int32_t b_secondary)
{
    const int32_t u8  = 8  * b_primary + ((num_sms + 7)  / 8)  * b_secondary;
    const int32_t u16 = 16 * b_primary + ((num_sms + 15) / 16) * b_secondary;
    return (u16 < u8) ? 16 : 8;
}

// Persistent masked grouped MoE kernel with Swap-A/B (C^T = B^T A^T):
// Assigns N (16 rows per warp, 64 rows per 4-warp CTA) to MMA's M-operand and
// M (8 cols per warp, 8 cols per CTA) to MMA's N-operand, halving wasted lanes for 1 <= M <= 8.
// Zero host-device synchronization (100% CUDA-graph capturable).
// Grid: (num_persistent_ctas, 1, 1), block: 128 (4 warps along N -> 64 N x 8 M tile).
__global__ __launch_bounds__(128)
void swap_ab_masked_moe_gemm_f16_kernel(
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sf_ue4m3,
    const uint8_t* __restrict__ b_fp4,
    const uint8_t* __restrict__ b_sf_ue4m3,
    const int32_t* __restrict__ masked_m,
    half* __restrict__ out_f16,
    int32_t num_experts,
    int32_t m_max,
    int32_t N,
    int32_t K,
    int32_t swizzle_group,
    float alpha)
{
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int32_t k_bytes = K >> 1;
    const int32_t k_sfs = K >> 4;
    const int32_t k_tiles = K >> 6;
    const int32_t n_blocks = (N + 63) >> 6;  // 64 N-rows per CTA

    __shared__ alignas(16) uint8_t sh_b[64][32];   // Swapped operand A (B weights: 64 x 64 E2M1)
    __shared__ alignas(16) uint8_t sh_a[8][32];    // Swapped operand B (A activations: 8 x 64 E2M1)
    __shared__ alignas(16) uint8_t sh_sfb[64][4];
    __shared__ alignas(16) uint8_t sh_sfa[8][4];

    int32_t current_group = 0;
    int32_t group_tile_start = 0;
    int32_t iter = 0;

    while (true) {
        const int32_t next_block_idx = iter * (int32_t)gridDim.x + (int32_t)blockIdx.x;
        ++iter;

        // Advance past experts with zero or exhausted tiles without host sync.
        int32_t cur_m = 0;
        int32_t cur_m_blocks = 0;
        int32_t cur_group_tiles = 0;
        while (current_group < num_experts) {
            cur_m = masked_m[current_group];
            if (cur_m > m_max) cur_m = m_max;
            cur_m_blocks = (cur_m > 0) ? ((cur_m + 7) >> 3) : 0;
            cur_group_tiles = cur_m_blocks * n_blocks;
            if (next_block_idx < group_tile_start + cur_group_tiles) {
                break;
            }
            group_tile_start += cur_group_tiles;
            ++current_group;
        }
        if (current_group >= num_experts) break;

        // Analytic 1D-group swizzle inside expert (m_blk, n_blk)
        const int32_t local_tile = next_block_idx - group_tile_start;
        const int32_t tiles_per_swiz = swizzle_group * cur_m_blocks;
        const int32_t swiz_id = (tiles_per_swiz > 0) ? (local_tile / tiles_per_swiz) : 0;
        const int32_t first_n = swiz_id * swizzle_group;
        const int32_t rem_n = n_blocks - first_n;
        const int32_t group_n = (rem_n < swizzle_group) ? rem_n : swizzle_group;
        const int32_t in_swiz = local_tile - swiz_id * tiles_per_swiz;
        const int32_t n_blk = first_n + (in_swiz % group_n);
        const int32_t m_blk = in_swiz / group_n;

        const int32_t m_base = m_blk * 8;
        const int32_t n_base = n_blk * 64;

        const uint8_t* a_exp = a_fp4 + (size_t)current_group * (size_t)m_max * (size_t)k_bytes;
        const uint8_t* asf_exp = a_sf_ue4m3 + (size_t)current_group * (size_t)m_max * (size_t)k_sfs;
        const uint8_t* b_exp = b_fp4 + (size_t)current_group * (size_t)N * (size_t)k_bytes;
        const uint8_t* bsf_exp = b_sf_ue4m3 + (size_t)current_group * (size_t)N * (size_t)k_sfs;
        half* out_exp = out_f16 + (size_t)current_group * (size_t)m_max * (size_t)N;

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            const int32_t k_byte_off = kt * 32;
            const int32_t k_sf_off = kt * 4;

            for (int idx = tid; idx < 64 * 8; idx += 128) {
                const int r = idx >> 3;
                const int w = idx & 7;
                const int gn = n_base + r;
                reinterpret_cast<uint32_t*>(sh_b[r])[w] =
                    (gn < N) ? *reinterpret_cast<const uint32_t*>(b_exp + (size_t)gn * (size_t)k_bytes + k_byte_off + w * 4) : 0u;
            }
            if (tid < 64) {
                const int r = tid >> 3;
                const int w = tid & 7;
                const int gm = m_base + r;
                reinterpret_cast<uint32_t*>(sh_a[r])[w] =
                    (gm < cur_m) ? *reinterpret_cast<const uint32_t*>(a_exp + (size_t)gm * (size_t)k_bytes + k_byte_off + w * 4) : 0u;
            }
            if (tid < 64) {
                const int gn = n_base + tid;
                *reinterpret_cast<uint32_t*>(sh_sfb[tid]) =
                    (gn < N) ? *reinterpret_cast<const uint32_t*>(bsf_exp + (size_t)gn * (size_t)k_sfs + k_sf_off) : 0u;
            }
            if (tid >= 64 && tid < 72) {
                const int r = tid - 64;
                const int gm = m_base + r;
                *reinterpret_cast<uint32_t*>(sh_sfa[r]) =
                    (gm < cur_m) ? *reinterpret_cast<const uint32_t*>(asf_exp + (size_t)gm * (size_t)k_sfs + k_sf_off) : 0u;
            }
            __syncthreads();

            // Swap-A/B: MMA operand A = B_weights[warp_id*16 + 0..15], operand B = A_act[0..7]
            const int rn0 = warp_id * 16 + g;
            const int rn1 = rn0 + 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            const uint32_t op_a0 = *reinterpret_cast<const uint32_t*>(&sh_b[rn0][t * 4]);
            const uint32_t op_a1 = *reinterpret_cast<const uint32_t*>(&sh_b[rn1][t * 4]);
            const uint32_t op_a2 = *reinterpret_cast<const uint32_t*>(&sh_b[rn0][16 + t * 4]);
            const uint32_t op_a3 = *reinterpret_cast<const uint32_t*>(&sh_b[rn1][16 + t * 4]);
            const uint32_t op_b0 = *reinterpret_cast<const uint32_t*>(&sh_a[g][t * 4]);
            const uint32_t op_b1 = *reinterpret_cast<const uint32_t*>(&sh_a[g][16 + t * 4]);

            uint32_t sfa = 0u;
            if (t == 0)      sfa = *reinterpret_cast<const uint32_t*>(&sh_sfb[rn0][0]);
            else if (t == 1) sfa = *reinterpret_cast<const uint32_t*>(&sh_sfb[rn1][0]);
            uint32_t sfb = (t == 0) ? *reinterpret_cast<const uint32_t*>(&sh_sfa[g][0]) : 0u;

            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(op_a0), "r"(op_a1), "r"(op_a2), "r"(op_a3),
                  "r"(op_b0), "r"(op_b1), "r"(sfa), "r"(sfb));
#else
            const int rm0 = t * 2;
            const int rm1 = rm0 + 1;
            for (int sb = 0; sb < 4; ++sb) {
                const float sb_w0 = decode_ue4m3(sh_sfb[rn0][sb]);
                const float sb_w1 = decode_ue4m3(sh_sfb[rn1][sb]);
                const float sa_x0 = decode_ue4m3(sh_sfa[rm0][sb]);
                const float sa_x1 = decode_ue4m3(sh_sfa[rm1][sb]);
                float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
                for (int kk = 0; kk < 8; ++kk) {
                    uint8_t bw0 = sh_b[rn0][sb * 8 + kk];
                    uint8_t bw1 = sh_b[rn1][sb * 8 + kk];
                    uint8_t ax0 = sh_a[rm0][sb * 8 + kk];
                    uint8_t ax1 = sh_a[rm1][sb * 8 + kk];
                    p00 += decode_e2m1_nib(bw0 & 0xFu) * decode_e2m1_nib(ax0 & 0xFu) +
                           decode_e2m1_nib(bw0 >> 4)   * decode_e2m1_nib(ax0 >> 4);
                    p01 += decode_e2m1_nib(bw0 & 0xFu) * decode_e2m1_nib(ax1 & 0xFu) +
                           decode_e2m1_nib(bw0 >> 4)   * decode_e2m1_nib(ax1 >> 4);
                    p10 += decode_e2m1_nib(bw1 & 0xFu) * decode_e2m1_nib(ax0 & 0xFu) +
                           decode_e2m1_nib(bw1 >> 4)   * decode_e2m1_nib(ax0 >> 4);
                    p11 += decode_e2m1_nib(bw1 & 0xFu) * decode_e2m1_nib(ax1 & 0xFu) +
                           decode_e2m1_nib(bw1 >> 4)   * decode_e2m1_nib(ax1 >> 4);
                }
                c0 += p00 * sb_w0 * sa_x0;
                c1 += p01 * sb_w0 * sa_x1;
                c2 += p10 * sb_w1 * sa_x0;
                c3 += p11 * sb_w1 * sa_x1;
            }
#endif
            __syncthreads();
        }

        // Write transposed D[n, m] -> out_exp[m, n]
        const int32_t gn0 = n_base + warp_id * 16 + g;
        const int32_t gn1 = gn0 + 8;
        const int32_t gm0 = m_base + t * 2;
        const int32_t gm1 = gm0 + 1;
        if (gn0 < N) {
            if (gm0 < cur_m) out_exp[(size_t)gm0 * (size_t)N + (size_t)gn0] = __float2half(c0 * alpha);
            if (gm1 < cur_m) out_exp[(size_t)gm1 * (size_t)N + (size_t)gn0] = __float2half(c1 * alpha);
        }
        if (gn1 < N) {
            if (gm0 < cur_m) out_exp[(size_t)gm0 * (size_t)N + (size_t)gn1] = __float2half(c2 * alpha);
            if (gm1 < cur_m) out_exp[(size_t)gm1 * (size_t)N + (size_t)gn1] = __float2half(c3 * alpha);
        }
    }
}

// ============================================================================
// 6. Residual Dual-DP4A INT8-Activation EXL3 mul1 (cb=2) Trellis GEMV
//    with Exact Affine Recovery + Half-Integer bits+0.5 Support
// ============================================================================

// Extract a 16-bit window ending at bit `end_bit` (MSB-first circular bitstream of `tile_u32` words).
__device__ __forceinline__ uint32_t exl3_extract_window16(
    const uint32_t* __restrict__ tile,
    int32_t tile_u32,
    int32_t end_bit)
{
    const int32_t total_bits = tile_u32 * 32;
    int32_t start_bit = end_bit - 16;
    if (start_bit < 0) start_bit += total_bits;
    const int32_t w0_idx = start_bit >> 5;
    const int32_t w1_idx = (w0_idx + 1 == tile_u32) ? 0 : (w0_idx + 1);
    const int32_t shift = start_bit & 31;
    const uint32_t hi = tile[w0_idx];
    const uint32_t lo = tile[w1_idx];
    const uint32_t aligned = __funnelshift_l(lo, hi, shift);
    return aligned >> 16;
}

// Compute the 8 end-bit positions for lane's 8 weights in a 16x16 EXL3 tile.
// Supports both integer bits (bits2 = 2*bits: 4,6,8,10,12) and
// half-integer bits+0.5 (bits2 = 2*KA+1: 5,7,9,11).
__device__ __forceinline__ void exl3_extract_8w(
    const uint32_t* __restrict__ tile,
    int32_t bits2,
    int lane,
    uint32_t w_out[8])
{
    const int32_t tile_u32 = 4 * bits2;
    const int32_t base_j = lane << 3;
    const int32_t ka = bits2 >> 1;
    if ((bits2 & 1) == 0) {
        // Integer bit rate: bits = ka
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int32_t end_bit = (base_j + s + 1) * ka;
            w_out[s] = exl3_extract_window16(tile, tile_u32, end_bit);
        }
    } else {
        // Half-integer bit rate: KA + 0.5 (2 weights per bits2 = 2*KA+1 bits; 4 windows span 18 + 3*KA bits)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int32_t g = (base_j >> 1) + p;
            const int32_t end_even = g * bits2 + ka;
            const int32_t end_odd  = (g + 1) * bits2;
            w_out[2 * p + 0] = exl3_extract_window16(tile, tile_u32, end_even);
            w_out[2 * p + 1] = exl3_extract_window16(tile, tile_u32, end_odd);
        }
    }
}

__device__ __forceinline__ int32_t dp4a_u32_s32(uint32_t a_u8x4, uint32_t b_s8x4, int32_t acc) {
    int32_t res = acc;
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(res) : "r"(a_u8x4), "r"(b_s8x4));
    return res;
}

// Grid: (N / 16, M, 1), block: 32 (1 warp per 16 output columns and 1 row).
// Exact affine mul1 (cb=2) identity:
//   w(x) = k_inv * sum_b byte_b(x * 0x83DCD12D) + (1024 * k_inv + k_bias)
//   k_inv = fp16(0x1EEE), k_bias = fp16(0xC931), q2 = q / 254.0f
__global__ __launch_bounds__(32)
void exl3_dual_dp4a_mul1_gemv_f16_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ trellis_u32,
    half* __restrict__ y_f16,
    int32_t M,
    int32_t K,
    int32_t N,
    int32_t bits2,
    int32_t residual_mode)
{
    const int32_t nt = (int32_t)blockIdx.x;
    const int32_t row = (int32_t)blockIdx.y;
    const int lane = (int)threadIdx.x & 31;
    const int32_t ntiles = N >> 4;
    const int32_t ktiles = K >> 4;
    if (nt >= ntiles || row >= M) return;

    const half* x_row = x_f16 + (size_t)row * (size_t)K;

    // Step 1: compute exact row amax via REDUX warp-max.
    float local_amax = 0.0f;
    for (int32_t k = lane; k < K; k += 32) {
        local_amax = fmaxf(local_amax, fabsf(__half2float(x_row[k])));
    }
    const float amax = warp_redux_max_nonneg(local_amax);
    if (!(amax > 0.0f)) {
        if (lane < 16) {
            y_f16[(size_t)row * (size_t)N + (size_t)(nt * 16 + lane)] = __float2half(0.0f);
        }
        return;
    }

    const float q = amax * (1.0f / 127.0f);
    const float inv_q = 127.0f / amax;
    const float q2 = q * (1.0f / 254.0f);
    const float inv_q2 = 254.0f / q;

    const int32_t tile_u32 = 4 * bits2;
    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;

    __shared__ uint32_t sh_tile[64];
    __shared__ uint32_t sh_s1[16];
    __shared__ uint32_t sh_s2[16];

    int32_t acc1_0 = 0, acc1_1 = 0;
    int32_t acc2_0 = 0, acc2_1 = 0;
    int32_t sum1_local = 0, sum2_local = 0;

    for (int32_t kt = 0; kt < ktiles; ++kt) {
        // Quantize this 16-element K-tile of x_row to 2-stage residual INT8 splats.
        if (lane < 16) {
            const float a = __half2float(x_row[kt * 16 + lane]);
            const float f1 = fminf(fmaxf(rintf(a * inv_q), -127.0f), 127.0f);
            const int32_t i1 = (int32_t)f1;
            sum1_local += i1;
            sh_s1[lane] = (uint32_t)(uint8_t)(int8_t)i1 * 0x01010101u;

            if (residual_mode) {
                const float r = a - q * (float)i1;
                const float f2 = fminf(fmaxf(rintf(r * inv_q2), -127.0f), 127.0f);
                const int32_t i2 = (int32_t)f2;
                sum2_local += i2;
                sh_s2[lane] = (uint32_t)(uint8_t)(int8_t)i2 * 0x01010101u;
            } else {
                sh_s2[lane] = 0u;
            }
        }

        // Load trellis tile words into SMEM.
        const uint32_t* tp = trellis_u32 + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
        if (lane < tile_u32) sh_tile[lane] = tp[lane];
        if (lane + 32 < tile_u32) sh_tile[lane + 32] = tp[lane + 32];
        __syncwarp();

        uint32_t w[8];
        exl3_extract_8w(sh_tile, bits2, lane, w);

        const int k0 = kl * 2 + 0;
        const int k1 = kl * 2 + 1;
        const int k2 = 8 + kl * 2 + 0;
        const int k3 = 8 + kl * 2 + 1;

        const uint32_t s1_0 = sh_s1[k0], s1_1 = sh_s1[k1], s1_2 = sh_s1[k2], s1_3 = sh_s1[k3];
        const uint32_t s2_0 = sh_s2[k0], s2_1 = sh_s2[k1], s2_2 = sh_s2[k2], s2_3 = sh_s2[k3];

        // Row dn0: w[0..3]
        const uint32_t p0 = w[0] * 0x83DCD12Du;
        const uint32_t p1 = w[1] * 0x83DCD12Du;
        const uint32_t p2 = w[2] * 0x83DCD12Du;
        const uint32_t p3 = w[3] * 0x83DCD12Du;
        acc1_0 = dp4a_u32_s32(p0, s1_0, acc1_0);
        acc1_0 = dp4a_u32_s32(p1, s1_1, acc1_0);
        acc1_0 = dp4a_u32_s32(p2, s1_2, acc1_0);
        acc1_0 = dp4a_u32_s32(p3, s1_3, acc1_0);
        if (residual_mode) {
            acc2_0 = dp4a_u32_s32(p0, s2_0, acc2_0);
            acc2_0 = dp4a_u32_s32(p1, s2_1, acc2_0);
            acc2_0 = dp4a_u32_s32(p2, s2_2, acc2_0);
            acc2_0 = dp4a_u32_s32(p3, s2_3, acc2_0);
        }

        // Row dn1: w[4..7]
        const uint32_t p4 = w[4] * 0x83DCD12Du;
        const uint32_t p5 = w[5] * 0x83DCD12Du;
        const uint32_t p6 = w[6] * 0x83DCD12Du;
        const uint32_t p7 = w[7] * 0x83DCD12Du;
        acc1_1 = dp4a_u32_s32(p4, s1_0, acc1_1);
        acc1_1 = dp4a_u32_s32(p5, s1_1, acc1_1);
        acc1_1 = dp4a_u32_s32(p6, s1_2, acc1_1);
        acc1_1 = dp4a_u32_s32(p7, s1_3, acc1_1);
        if (residual_mode) {
            acc2_1 = dp4a_u32_s32(p4, s2_0, acc2_1);
            acc2_1 = dp4a_u32_s32(p5, s2_1, acc2_1);
            acc2_1 = dp4a_u32_s32(p6, s2_2, acc2_1);
            acc2_1 = dp4a_u32_s32(p7, s2_3, acc2_1);
        }
        __syncwarp();
    }

    // Reduce across the 4 kl lanes sharing each output column dn0 / dn1.
    acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, 1);
    acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, 2);
    acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, 1);
    acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, 2);

    acc2_0 += __shfl_xor_sync(0xffffffffu, acc2_0, 1);
    acc2_0 += __shfl_xor_sync(0xffffffffu, acc2_0, 2);
    acc2_1 += __shfl_xor_sync(0xffffffffu, acc2_1, 1);
    acc2_1 += __shfl_xor_sync(0xffffffffu, acc2_1, 2);

    // Reduce exact per-row INT32 sums across lanes 0..15.
    int32_t sum1 = sum1_local;
    int32_t sum2 = sum2_local;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, off);
    }

    const float k_inv = __half2float(__ushort_as_half(0x1EEEu));
    const float k_bias = __half2float(__ushort_as_half(0xC931u));
    const float k_const = 1024.0f * k_inv + k_bias;
    const float bias_term = k_const * (q * (float)sum1 + q2 * (float)sum2);

    if (kl == 0) {
        const float y0 = k_inv * (q * (float)acc1_0 + q2 * (float)acc2_0) + bias_term;
        const float y1 = k_inv * (q * (float)acc1_1 + q2 * (float)acc2_1) + bias_term;
        y_f16[(size_t)row * (size_t)N + (size_t)(nt * 16 + dn0)] = __float2half(y0);
        y_f16[(size_t)row * (size_t)N + (size_t)(nt * 16 + dn1)] = __float2half(y1);
    }
}

// ============================================================================
// 7. 2-Launch Cooperative Fused Decode MoE for EXL3
//    Per-128-Col Atomic Completion Counters + In-Block Hadamard (bsz=1)
//    + Multi-Token Run-Table Expert Coalescing (bsz>1)
// ============================================================================

__device__ __forceinline__ void fwht128_warp_4x32(float& v0, float& v1, float& v2, float& v3, int lane) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, h0, step);
        float p1 = __shfl_xor_sync(0xffffffffu, h1, step);
        float p2 = __shfl_xor_sync(0xffffffffu, h2, step);
        float p3 = __shfl_xor_sync(0xffffffffu, h3, step);
        float sign = ((lane & step) == 0) ? 1.0f : -1.0f;
        h0 = fmaf(h0, sign, p0);
        h1 = fmaf(h1, sign, p1);
        h2 = fmaf(h2, sign, p2);
        h3 = fmaf(h3, sign, p3);
    }
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

__device__ __forceinline__ float decode_exl3_mul1_f32(uint32_t x16) {
    const uint32_t p = x16 * 0x83DCD12Du;
    const uint32_t bsum = __dp4a(p, 0x01010101u, 0u);
    const float k_inv = __half2float(__ushort_as_half(0x1EEEu));
    const float k_bias = __half2float(__ushort_as_half(0xC931u));
    return k_inv * (float)(1024u + bsum) + k_bias;
}

// Launch 1: Gate + Up + per-128-col atomic completion -> fused svh + SiLU(*up) + down_suh + FWHT-128.
// For bsz == 1: runs input suh + FWHT-128 in-block (zero global scratch round-trip).
// For bsz > 1: builds compact run table grouping identical expert_id slots so each expert's
//              trellis weights are loaded once across all tokens routed to it.
// Grid: (inter_dim / 128, split_k, num_work_units), block: 256 (8 warps = 8 16-col tiles = 128 cols).
__global__ __launch_bounds__(256)
void exl3_coop_moe_launch1_kernel(
    const half* __restrict__ x_f16,
    const int32_t* __restrict__ expert_ids,
    const uint32_t* const* __restrict__ gate_trellis,
    const uint32_t* const* __restrict__ up_trellis,
    const half* const* __restrict__ gate_suh,
    const half* const* __restrict__ gate_svh,
    const half* const* __restrict__ up_svh,
    const half* const* __restrict__ down_suh,
    float* __restrict__ gate_partials,   // [slots, inter_dim]
    float* __restrict__ up_partials,     // [slots, inter_dim]
    float* __restrict__ act_out,         // [slots, inter_dim]
    int32_t* __restrict__ ctr_a,         // [slots, inter_dim / 128]
    int32_t* __restrict__ runs_buf,      // [2 + (slots + 1) + slots]
    int32_t bsz,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t bits2,
    int32_t gated,
    int32_t split_k)
{
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t slots = bsz * top_k;
    const int32_t col_chunk = (int32_t)blockIdx.x;  // 0 .. inter_dim/128 - 1
    const int32_t sk = (int32_t)blockIdx.y;         // 0 .. split_k - 1
    const int32_t unit_idx = (int32_t)blockIdx.z;   // slot (bsz==1) or run_idx (bsz>1)
    const int32_t chunks_i = inter_dim >> 7;

    // Build compact run table in shared memory for bsz > 1 (also mirrors to runs_buf for observability).
    __shared__ int32_t sh_run_n;
    __shared__ int32_t sh_run_start[65];
    __shared__ int32_t sh_order[64];
    if (bsz > 1) {
        if (tid == 0) {
            int32_t used[64];
            for (int32_t i = 0; i < slots; ++i) used[i] = 0;
            int32_t n_runs = 0;
            int32_t pos = 0;
            for (int32_t i = 0; i < slots; ++i) {
                if (used[i]) continue;
                const int32_t eid = expert_ids[i];
                sh_run_start[n_runs] = pos;
                for (int32_t j = i; j < slots; ++j) {
                    if (!used[j] && expert_ids[j] == eid) {
                        used[j] = 1;
                        sh_order[pos++] = j;
                    }
                }
                ++n_runs;
            }
            sh_run_start[n_runs] = pos;
            sh_run_n = n_runs;
            if (col_chunk == 0 && sk == 0 && unit_idx == 0 && runs_buf) {
                runs_buf[0] = n_runs;
                runs_buf[1] = 0;
                for (int32_t i = 0; i <= n_runs; ++i) runs_buf[2 + i] = sh_run_start[i];
                for (int32_t i = 0; i < slots; ++i) runs_buf[2 + (slots + 1) + i] = sh_order[i];
            }
        }
        __syncthreads();
        if (unit_idx >= sh_run_n) return;
    } else {
        if (unit_idx >= slots) return;
    }

    const int32_t run_begin = (bsz > 1) ? sh_run_start[unit_idx] : unit_idx;
    const int32_t run_end   = (bsz > 1) ? sh_run_start[unit_idx + 1] : (unit_idx + 1);
    const int32_t run_len   = run_end - run_begin;
    const int32_t first_slot = (bsz > 1) ? sh_order[run_begin] : unit_idx;
    const int32_t eid = expert_ids[first_slot];

    const int32_t ntiles = inter_dim >> 4;
    const int32_t k_chunks128 = hidden_dim >> 7;
    const int32_t c_per_sk = (k_chunks128 + split_k - 1) / split_k;
    const int32_t kc_begin = sk * c_per_sk;
    int32_t kc_end = kc_begin + c_per_sk;
    if (kc_end > k_chunks128) kc_end = k_chunks128;

    const int32_t nt = col_chunk * 8 + warp;  // 8 warps cover 128 output columns
    const int32_t tile_u32 = 4 * bits2;
    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;

    const uint32_t* g_tr = gate_trellis ? gate_trellis[eid] : nullptr;
    const uint32_t* u_tr = up_trellis ? up_trellis[eid] : nullptr;
    const half* suh_ptr = gate_suh ? gate_suh[eid] : nullptr;

    __shared__ uint32_t sh_gtile[8][64];
    __shared__ uint32_t sh_utile[8][64];
    __shared__ float sh_x128[8][128];  // Up to 8 coalesced slots per run (bounded per sub-batch)

    // Process slots in chunks of up to 8 so shared memory stays compact & static.
    for (int32_t sub = 0; sub < run_len; sub += 8) {
        const int32_t sub_len = (run_len - sub < 8) ? (run_len - sub) : 8;
        float acc_g0[8] = {}, acc_g1[8] = {};
        float acc_u0[8] = {}, acc_u1[8] = {};

        for (int32_t kc = kc_begin; kc < kc_end; ++kc) {
            const int32_t k_base = kc * 128;

            // Load + in-block input suh + FWHT-128 for every slot in this sub-run.
            for (int32_t s = 0; s < sub_len; ++s) {
                if (warp == s) {
                    const int32_t slot = (bsz > 1) ? sh_order[run_begin + sub + s] : unit_idx;
                    const int32_t tok = slot / top_k;
                    const half* xr = x_f16 + (size_t)tok * (size_t)hidden_dim + k_base;
                    float v0 = __half2float(xr[lane * 4 + 0]);
                    float v1 = __half2float(xr[lane * 4 + 1]);
                    float v2 = __half2float(xr[lane * 4 + 2]);
                    float v3 = __half2float(xr[lane * 4 + 3]);
                    if (suh_ptr) {
                        v0 *= __half2float(suh_ptr[k_base + lane * 4 + 0]);
                        v1 *= __half2float(suh_ptr[k_base + lane * 4 + 1]);
                        v2 *= __half2float(suh_ptr[k_base + lane * 4 + 2]);
                        v3 *= __half2float(suh_ptr[k_base + lane * 4 + 3]);
                        fwht128_warp_4x32(v0, v1, v2, v3, lane);
                    }
                    sh_x128[s][lane * 4 + 0] = v0;
                    sh_x128[s][lane * 4 + 1] = v1;
                    sh_x128[s][lane * 4 + 2] = v2;
                    sh_x128[s][lane * 4 + 3] = v3;
                }
            }
            __syncthreads();

            // 8 K-tiles of 16 elements inside this 128-element K-chunk.
            // Each expert's trellis tile is loaded ONCE and reused across all sub_len coalesced tokens!
            for (int32_t kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int32_t kt = kc * 8 + kt_loc;
                if (gated && g_tr) {
                    const uint32_t* tp = g_tr + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
                    if (lane < tile_u32) sh_gtile[warp][lane] = tp[lane];
                    if (lane + 32 < tile_u32) sh_gtile[warp][lane + 32] = tp[lane + 32];
                }
                if (u_tr) {
                    const uint32_t* tp = u_tr + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
                    if (lane < tile_u32) sh_utile[warp][lane] = tp[lane];
                    if (lane + 32 < tile_u32) sh_utile[warp][lane + 32] = tp[lane + 32];
                }
                __syncwarp();

                float wg[8] = {}, wu[8] = {};
                if (gated && g_tr) {
                    uint32_t wq[8];
                    exl3_extract_8w(sh_gtile[warp], bits2, lane, wq);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wg[i] = decode_exl3_mul1_f32(wq[i]);
                }
                if (u_tr) {
                    uint32_t wq[8];
                    exl3_extract_8w(sh_utile[warp], bits2, lane, wq);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wu[i] = decode_exl3_mul1_f32(wq[i]);
                }

                const int k0 = kt_loc * 16 + kl * 2 + 0;
                const int k1 = kt_loc * 16 + kl * 2 + 1;
                const int k2 = kt_loc * 16 + 8 + kl * 2 + 0;
                const int k3 = kt_loc * 16 + 8 + kl * 2 + 1;

                for (int32_t s = 0; s < sub_len; ++s) {
                    const float x0 = sh_x128[s][k0];
                    const float x1 = sh_x128[s][k1];
                    const float x2 = sh_x128[s][k2];
                    const float x3 = sh_x128[s][k3];
                    if (gated) {
                        acc_g0[s] += wg[0] * x0 + wg[1] * x1 + wg[2] * x2 + wg[3] * x3;
                        acc_g1[s] += wg[4] * x0 + wg[5] * x1 + wg[6] * x2 + wg[7] * x3;
                    }
                    acc_u0[s] += wu[0] * x0 + wu[1] * x1 + wu[2] * x2 + wu[3] * x3;
                    acc_u1[s] += wu[4] * x0 + wu[5] * x1 + wu[6] * x2 + wu[7] * x3;
                }
                __syncwarp();
            }
            __syncthreads();
        }

        // Reduce within each 4-lane kl group and accumulate split-K partials + atomic completion.
        for (int32_t s = 0; s < sub_len; ++s) {
            const int32_t slot = (bsz > 1) ? sh_order[run_begin + sub + s] : unit_idx;

            acc_g0[s] += __shfl_xor_sync(0xffffffffu, acc_g0[s], 1);
            acc_g0[s] += __shfl_xor_sync(0xffffffffu, acc_g0[s], 2);
            acc_g1[s] += __shfl_xor_sync(0xffffffffu, acc_g1[s], 1);
            acc_g1[s] += __shfl_xor_sync(0xffffffffu, acc_g1[s], 2);

            acc_u0[s] += __shfl_xor_sync(0xffffffffu, acc_u0[s], 1);
            acc_u0[s] += __shfl_xor_sync(0xffffffffu, acc_u0[s], 2);
            acc_u1[s] += __shfl_xor_sync(0xffffffffu, acc_u1[s], 1);
            acc_u1[s] += __shfl_xor_sync(0xffffffffu, acc_u1[s], 2);

            const size_t row_off = (size_t)slot * (size_t)inter_dim;
            if (kl == 0) {
                if (gated) {
                    atomicAdd(&gate_partials[row_off + (size_t)(nt * 16 + dn0)], acc_g0[s]);
                    atomicAdd(&gate_partials[row_off + (size_t)(nt * 16 + dn1)], acc_g1[s]);
                }
                atomicAdd(&up_partials[row_off + (size_t)(nt * 16 + dn0)], acc_u0[s]);
                atomicAdd(&up_partials[row_off + (size_t)(nt * 16 + dn1)], acc_u1[s]);
            }
            __syncthreads();
            __threadfence();

            __shared__ int32_t sh_is_last;
            if (tid == 0) {
                const int32_t prev = atomicAdd(&ctr_a[slot * chunks_i + col_chunk], 1);
                sh_is_last = (prev + 1 == split_k) ? 1 : 0;
            }
            __syncthreads();

            if (sh_is_last) {
                // Last split-K CTA for (slot, col_chunk): fuse svh + SiLU(*up) + down_suh + FWHT-128
                // and reset partials + counter to 0 for CUDA-graph replayability!
                if (warp == 0) {
                    const int32_t c_base = col_chunk * 128;
                    const half* g_svh_p = gate_svh ? gate_svh[eid] : nullptr;
                    const half* u_svh_p = up_svh ? up_svh[eid] : nullptr;
                    const half* d_suh_p = down_suh ? down_suh[eid] : nullptr;

                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    if (gated) {
                        g0 = atomicExch(&gate_partials[row_off + c_base + lane * 4 + 0], 0.0f);
                        g1 = atomicExch(&gate_partials[row_off + c_base + lane * 4 + 1], 0.0f);
                        g2 = atomicExch(&gate_partials[row_off + c_base + lane * 4 + 2], 0.0f);
                        g3 = atomicExch(&gate_partials[row_off + c_base + lane * 4 + 3], 0.0f);
                        if (g_svh_p) {
                            fwht128_warp_4x32(g0, g1, g2, g3, lane);
                            g0 *= __half2float(g_svh_p[c_base + lane * 4 + 0]);
                            g1 *= __half2float(g_svh_p[c_base + lane * 4 + 1]);
                            g2 *= __half2float(g_svh_p[c_base + lane * 4 + 2]);
                            g3 *= __half2float(g_svh_p[c_base + lane * 4 + 3]);
                        }
                    }

                    float u0 = atomicExch(&up_partials[row_off + c_base + lane * 4 + 0], 0.0f);
                    float u1 = atomicExch(&up_partials[row_off + c_base + lane * 4 + 1], 0.0f);
                    float u2 = atomicExch(&up_partials[row_off + c_base + lane * 4 + 2], 0.0f);
                    float u3 = atomicExch(&up_partials[row_off + c_base + lane * 4 + 3], 0.0f);
                    if (u_svh_p) {
                        fwht128_warp_4x32(u0, u1, u2, u3, lane);
                        u0 *= __half2float(u_svh_p[c_base + lane * 4 + 0]);
                        u1 *= __half2float(u_svh_p[c_base + lane * 4 + 1]);
                        u2 *= __half2float(u_svh_p[c_base + lane * 4 + 2]);
                        u3 *= __half2float(u_svh_p[c_base + lane * 4 + 3]);
                    }

                    float a0, a1, a2, a3;
                    if (gated) {
                        a0 = (g0 / (1.0f + expf(-g0))) * u0;
                        a1 = (g1 / (1.0f + expf(-g1))) * u1;
                        a2 = (g2 / (1.0f + expf(-g2))) * u2;
                        a3 = (g3 / (1.0f + expf(-g3))) * u3;
                    } else {
                        a0 = u0 / (1.0f + expf(-u0));
                        a1 = u1 / (1.0f + expf(-u1));
                        a2 = u2 / (1.0f + expf(-u2));
                        a3 = u3 / (1.0f + expf(-u3));
                    }

                    if (d_suh_p) {
                        a0 *= __half2float(d_suh_p[c_base + lane * 4 + 0]);
                        a1 *= __half2float(d_suh_p[c_base + lane * 4 + 1]);
                        a2 *= __half2float(d_suh_p[c_base + lane * 4 + 2]);
                        a3 *= __half2float(d_suh_p[c_base + lane * 4 + 3]);
                        fwht128_warp_4x32(a0, a1, a2, a3, lane);
                    }

                    act_out[row_off + c_base + lane * 4 + 0] = a0;
                    act_out[row_off + c_base + lane * 4 + 1] = a1;
                    act_out[row_off + c_base + lane * 4 + 2] = a2;
                    act_out[row_off + c_base + lane * 4 + 3] = a3;
                    if (lane == 0) {
                        atomicExch(&ctr_a[slot * chunks_i + col_chunk], 0);
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Launch 2: Down projection + per-(token, 128-col-chunk) atomic completion ->
//           fused down_svh + routing_weight combine + optional shared-expert sigmoid gate -> out_f16.
// Grid: (hidden_dim / 128, split_k, slots), block: 256 (8 warps = 128 output columns).
__global__ __launch_bounds__(256)
void exl3_coop_moe_launch2_kernel(
    const half* __restrict__ x_f16,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ routing_weights,
    const uint32_t* const* __restrict__ down_trellis,
    const half* const* __restrict__ down_svh,
    const half* __restrict__ shared_gate_w_f16,
    const half* __restrict__ shared_out_f16,
    const float* __restrict__ act_out,       // [slots, inter_dim]
    float* __restrict__ down_partials,       // [bsz, hidden_dim]
    half* __restrict__ out_f16,              // [bsz, hidden_dim]
    int32_t* __restrict__ ctr_b,             // [bsz, hidden_dim / 128]
    int32_t bsz,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t bits2,
    int32_t split_k)
{
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t col_chunk = (int32_t)blockIdx.x;
    const int32_t sk = (int32_t)blockIdx.y;
    const int32_t slot = (int32_t)blockIdx.z;
    const int32_t slots = bsz * top_k;
    if (slot >= slots) return;

    const int32_t tok = slot / top_k;
    const int32_t eid = expert_ids[slot];
    const float r_weight = routing_weights[slot];
    const int32_t chunks_h = hidden_dim >> 7;
    const int32_t ntiles = hidden_dim >> 4;
    const int32_t ktiles = inter_dim >> 4;
    const int32_t kt_per_sk = (ktiles + split_k - 1) / split_k;
    const int32_t kt_begin = sk * kt_per_sk;
    int32_t kt_end = kt_begin + kt_per_sk;
    if (kt_end > ktiles) kt_end = ktiles;

    const int32_t nt = col_chunk * 8 + warp;
    const int32_t tile_u32 = 4 * bits2;
    const int dn0 = lane >> 2;
    const int dn1 = dn0 + 8;
    const int kl = lane & 3;

    const uint32_t* d_tr = down_trellis[eid];
    const float* a_row = act_out + (size_t)slot * (size_t)inter_dim;

    __shared__ uint32_t sh_tile[8][64];
    __shared__ float sh_out128[128];

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int32_t kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t* tp = d_tr + ((size_t)kt * (size_t)ntiles + (size_t)nt) * (size_t)tile_u32;
        if (lane < tile_u32) sh_tile[warp][lane] = tp[lane];
        if (lane + 32 < tile_u32) sh_tile[warp][lane + 32] = tp[lane + 32];
        __syncwarp();

        uint32_t wq[8];
        exl3_extract_8w(sh_tile[warp], bits2, lane, wq);

        const int k0 = kt * 16 + kl * 2 + 0;
        const int k1 = kt * 16 + kl * 2 + 1;
        const int k2 = kt * 16 + 8 + kl * 2 + 0;
        const int k3 = kt * 16 + 8 + kl * 2 + 1;
        const float x0 = a_row[k0];
        const float x1 = a_row[k1];
        const float x2 = a_row[k2];
        const float x3 = a_row[k3];

        acc0 += decode_exl3_mul1_f32(wq[0]) * x0 + decode_exl3_mul1_f32(wq[1]) * x1 +
                decode_exl3_mul1_f32(wq[2]) * x2 + decode_exl3_mul1_f32(wq[3]) * x3;
        acc1 += decode_exl3_mul1_f32(wq[4]) * x0 + decode_exl3_mul1_f32(wq[5]) * x1 +
                decode_exl3_mul1_f32(wq[6]) * x2 + decode_exl3_mul1_f32(wq[7]) * x3;
        __syncwarp();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    if (kl == 0) {
        sh_out128[warp * 16 + dn0] = acc0;
        sh_out128[warp * 16 + dn1] = acc1;
    }
    __syncthreads();

    // Apply per-expert down_svh (with FWHT-128) and routing weight before adding to token accumulator.
    const int32_t c_base = col_chunk * 128;
    const size_t tok_off = (size_t)tok * (size_t)hidden_dim;
    if (warp == 0) {
        float y0 = sh_out128[lane * 4 + 0];
        float y1 = sh_out128[lane * 4 + 1];
        float y2 = sh_out128[lane * 4 + 2];
        float y3 = sh_out128[lane * 4 + 3];
        const half* d_svh_p = down_svh ? down_svh[eid] : nullptr;
        if (d_svh_p) {
            fwht128_warp_4x32(y0, y1, y2, y3, lane);
            y0 *= __half2float(d_svh_p[c_base + lane * 4 + 0]);
            y1 *= __half2float(d_svh_p[c_base + lane * 4 + 1]);
            y2 *= __half2float(d_svh_p[c_base + lane * 4 + 2]);
            y3 *= __half2float(d_svh_p[c_base + lane * 4 + 3]);
        }
        atomicAdd(&down_partials[tok_off + c_base + lane * 4 + 0], y0 * r_weight);
        atomicAdd(&down_partials[tok_off + c_base + lane * 4 + 1], y1 * r_weight);
        atomicAdd(&down_partials[tok_off + c_base + lane * 4 + 2], y2 * r_weight);
        atomicAdd(&down_partials[tok_off + c_base + lane * 4 + 3], y3 * r_weight);
    }
    __syncthreads();
    __threadfence();

    __shared__ int32_t sh_is_last;
    if (tid == 0) {
        const int32_t prev = atomicAdd(&ctr_b[tok * chunks_h + col_chunk], 1);
        sh_is_last = (prev + 1 == split_k * top_k) ? 1 : 0;
    }
    __syncthreads();

    if (sh_is_last && warp == 0) {
        float sh_gate = 0.0f;
        if (shared_gate_w_f16 && shared_out_f16) {
            float dot = 0.0f;
            const half* xr = x_f16 + tok_off;
            for (int32_t k = lane; k < hidden_dim; k += 32) {
                dot += __half2float(xr[k]) * __half2float(shared_gate_w_f16[k]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            sh_gate = 1.0f / (1.0f + expf(-dot));
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int32_t col = c_base + lane * 4 + s;
            float v = atomicExch(&down_partials[tok_off + col], 0.0f);
            if (shared_gate_w_f16 && shared_out_f16) {
                v += sh_gate * __half2float(shared_out_f16[tok_off + col]);
            }
            out_f16[tok_off + col] = __float2half(v);
        }
        if (lane == 0) {
            atomicExch(&ctr_b[tok * chunks_h + col_chunk], 0);
        }
    }
}

}  // namespace

// ============================================================================
// Exported C Entry Points
// ============================================================================

extern "C" {

es_status_t es_ue8m0_ceil_scale_quant_f16(
    const void* x_f16,
    uint8_t* out_q,
    uint8_t* out_sf_ue8m0,
    float* out_sf_inv,
    int32_t active_rows,
    int32_t padded_rows,
    int32_t K,
    int32_t is_fp8,
    es_stream_t stream)
{
    if (!x_f16 || !out_q || !out_sf_ue8m0 || active_rows < 0 || padded_rows <= 0 ||
        active_rows > padded_rows || K <= 0 || (K & 31) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)padded_rows, (unsigned)(K >> 5), 1);
    ue8m0_ceil_scale_quant_f16_kernel<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(x_f16), out_q, out_sf_ue8m0, out_sf_inv, active_rows, padded_rows, K, is_fp8);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lora_interleaved_w4a4_mma_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3,
    const void* lora_a_f16,
    const void* lora_u_f16,
    void* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t R,
    float alpha,
    float lora_scale,
    es_stream_t stream)
{
    if (!a_fp4 || !a_sf_ue4m3 || !b_fp4 || !b_sf_ue4m3 || !lora_a_f16 || !lora_u_f16 || !out_f16 ||
        M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0 || R <= 0 || (R & 15) != 0 || R > 256) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)((N + 15) / 16), (unsigned)((M + 31) / 32), 1);
    const size_t smem_bytes = (size_t)(48 * R) * sizeof(half);
    lora_interleaved_w4a4_mma_f16_kernel<<<grid, 128, smem_bytes, reinterpret_cast<cudaStream_t>(stream)>>>(
        a_fp4, a_sf_ue4m3, b_fp4, b_sf_ue4m3,
        static_cast<const half*>(lora_a_f16), static_cast<const half*>(lora_u_f16), static_cast<half*>(out_f16),
        M, N, K, R, alpha, lora_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_mxfp4_fp8_int8_dequant_f16(
    const uint32_t* w_fp4_u32,
    const uint32_t* sf_ue8m0_u32,
    uint8_t* out_q8,
    int32_t num_groups,
    int32_t mode_int8,
    int32_t exp_bias_shift,
    es_stream_t stream)
{
    if (!w_fp4_u32 || !sf_ue8m0_u32 || !out_q8 || num_groups <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t total_words = num_groups * 4;
    const unsigned blocks = (unsigned)((total_words + 255) / 256);
    mxfp4_fp8_int8_dequant_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        w_fp4_u32, sf_ue8m0_u32, out_q8, num_groups, mode_int8, exp_bias_shift);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_sm120_multiwarp_mxmma_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf,
    const uint8_t* b_fp4,
    const uint8_t* b_sf,
    void* out_f16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_vec_mode,
    float alpha,
    es_stream_t stream)
{
    if (!a_fp4 || !a_sf || !b_fp4 || !b_sf || !out_f16 ||
        M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0 ||
        (scale_vec_mode != 2 && scale_vec_mode != 4)) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), 1);
    sm120_multiwarp_mxmma_f16_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        a_fp4, a_sf, b_fp4, b_sf, static_cast<half*>(out_f16), M, N, K, scale_vec_mode, alpha);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_swap_ab_masked_moe_gemm_f16(
    const uint8_t* a_fp4,
    const uint8_t* a_sf_ue4m3,
    const uint8_t* b_fp4,
    const uint8_t* b_sf_ue4m3,
    const int32_t* masked_m,
    void* out_f16,
    int32_t num_experts,
    int32_t m_max,
    int32_t N,
    int32_t K,
    float alpha,
    es_stream_t stream)
{
    if (!a_fp4 || !a_sf_ue4m3 || !b_fp4 || !b_sf_ue4m3 || !masked_m || !out_f16 ||
        num_experts <= 0 || m_max <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    int dev = 0;
    int num_sms = 64;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        int sm_cnt = 0;
        if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm_cnt > 0) {
            num_sms = sm_cnt;
        }
    }
    const int32_t max_tiles = num_experts * ((m_max + 7) >> 3) * ((N + 63) >> 6);
    const int32_t persistent_ctas = (max_tiles < num_sms) ? (max_tiles > 0 ? max_tiles : 1) : num_sms;
    const int32_t swizzle_group = choose_l2_swizzle_group(persistent_ctas, 64, 8);

    swap_ab_masked_moe_gemm_f16_kernel<<<(unsigned)persistent_ctas, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        a_fp4, a_sf_ue4m3, b_fp4, b_sf_ue4m3, masked_m, static_cast<half*>(out_f16),
        num_experts, m_max, N, K, swizzle_group, alpha);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_exl3_dual_dp4a_mul1_gemv_f16(
    const void* x_f16,
    const uint32_t* trellis_u32,
    void* y_f16,
    int32_t M,
    int32_t K,
    int32_t N,
    int32_t bits2,
    int32_t residual_mode,
    es_stream_t stream)
{
    if (!x_f16 || !trellis_u32 || !y_f16 ||
        M <= 0 || K <= 0 || N <= 0 || (K & 15) != 0 || (N & 15) != 0 ||
        bits2 < 4 || bits2 > 12) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)(N >> 4), (unsigned)M, 1);
    exl3_dual_dp4a_mul1_gemv_f16_kernel<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(x_f16), trellis_u32, static_cast<half*>(y_f16), M, K, N, bits2, residual_mode);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_exl3_coop_decode_moe_f16(
    const void* x_f16,
    const int32_t* expert_ids,
    const float* routing_weights,
    const uint32_t* const* gate_trellis,
    const uint32_t* const* up_trellis,
    const uint32_t* const* down_trellis,
    const void* const* gate_suh,
    const void* const* gate_svh,
    const void* const* up_svh,
    const void* const* down_suh,
    const void* const* down_svh,
    const void* shared_gate_w_f16,
    const void* shared_out_f16,
    void* out_f16,
    float* scratch_f32,
    int32_t* scratch_i32,
    int32_t bsz,
    int32_t top_k,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t bits2,
    int32_t gated,
    es_stream_t stream)
{
    const int32_t slots = bsz * top_k;
    if (!x_f16 || !expert_ids || !routing_weights || !up_trellis || !down_trellis ||
        (gated && !gate_trellis) || !out_f16 || !scratch_f32 || !scratch_i32 ||
        bsz <= 0 || top_k <= 0 || slots > 64 ||
        hidden_dim <= 0 || inter_dim <= 0 || (hidden_dim & 127) != 0 || (inter_dim & 127) != 0 ||
        bits2 < 4 || bits2 > 12) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t chunks_i = inter_dim >> 7;
    const int32_t chunks_h = hidden_dim >> 7;
    const int32_t split_k_1 = (hidden_dim >= 512) ? 2 : 1;
    const int32_t split_k_2 = (inter_dim >= 512) ? 2 : 1;

    // Partition static scratch_f32: [gate_partials | up_partials | act_out | down_partials]
    float* gate_partials = scratch_f32;
    float* up_partials   = gate_partials + (size_t)slots * (size_t)inter_dim;
    float* act_out       = up_partials   + (size_t)slots * (size_t)inter_dim;
    float* down_partials = act_out       + (size_t)slots * (size_t)inter_dim;

    // Partition static scratch_i32: [ctr_a | ctr_b | runs_buf]
    int32_t* ctr_a    = scratch_i32;
    int32_t* ctr_b    = ctr_a + (size_t)slots * (size_t)chunks_i;
    int32_t* runs_buf = ctr_b + (size_t)bsz   * (size_t)chunks_h;

    // Launch 1: Gate + Up + fused epilogue (svh + SiLU(*up) + down_suh + FWHT-128)
    dim3 grid1((unsigned)chunks_i, (unsigned)split_k_1, (unsigned)slots);
    exl3_coop_moe_launch1_kernel<<<grid1, 256, 0, cu_stream>>>(
        static_cast<const half*>(x_f16), expert_ids, gate_trellis, up_trellis,
        reinterpret_cast<const half* const*>(gate_suh),
        reinterpret_cast<const half* const*>(gate_svh),
        reinterpret_cast<const half* const*>(up_svh),
        reinterpret_cast<const half* const*>(down_suh),
        gate_partials, up_partials, act_out, ctr_a, runs_buf,
        bsz, top_k, hidden_dim, inter_dim, bits2, gated, split_k_1);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    // Launch 2: Down + fused epilogue (down_svh + routing_weight combine + optional shared-expert gate)
    dim3 grid2((unsigned)chunks_h, (unsigned)split_k_2, (unsigned)slots);
    exl3_coop_moe_launch2_kernel<<<grid2, 256, 0, cu_stream>>>(
        static_cast<const half*>(x_f16), expert_ids, routing_weights, down_trellis,
        reinterpret_cast<const half* const*>(down_svh),
        static_cast<const half*>(shared_gate_w_f16),
        static_cast<const half*>(shared_out_f16),
        act_out, down_partials, static_cast<half*>(out_f16), ctr_b,
        bsz, top_k, hidden_dim, inter_dim, bits2, split_k_2);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
