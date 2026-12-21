#include "gemv_lowrank_mxfp4_trellis_common.cuh"
#include <atomic>

using namespace gemv_lr_internal;

namespace {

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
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
    int32_t exp_bias_shift,
    int32_t* __restrict__ out_epilogue_exp = nullptr)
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
    uint32_t clamped;
    uint2 out_pair;
    if (mode_int8) {
        clamped = (exp_offset > 3u) ? 3u : exp_offset;
        out_pair = dequant_e2m1x8_to_int8x8(qb, clamped);
    } else {
        clamped = (exp_offset > 12u) ? 12u : exp_offset;
        out_pair = dequant_e2m1x8_to_e4m3x8(qb, clamped);
    }
    if (out_epilogue_exp != nullptr && (word_idx & 3) == 0) {
        out_epilogue_exp[grp] = (int32_t)exp_offset - (int32_t)clamped;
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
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

// Compute the 8 end-bit positions for lane's 8 weights in a 16x16 EXL3 tile.
// Supports both integer bits (bits2 = 2*bits: 4,6,8,10,12) and
// half-integer bits+0.5 (bits2 = 2*KA+1: 5,7,9,11).

}  // namespace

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
    static std::atomic<int> s_num_sms[16] = {};
    int dev = 0;
    int num_sms = 64;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        int cached = s_num_sms[dev].load(std::memory_order_relaxed);
        if (cached == 0) {
            int sm_cnt = 0;
            cached = (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm_cnt > 0)
                ? sm_cnt
                : 64;
            s_num_sms[dev].store(cached, std::memory_order_relaxed);
        }
        num_sms = cached;
    }
    const int32_t max_tiles = num_experts * ((m_max + 7) >> 3) * ((N + 63) >> 6);
    const int32_t persistent_ctas = (max_tiles < num_sms) ? (max_tiles > 0 ? max_tiles : 1) : num_sms;
    const int32_t swizzle_group = choose_l2_swizzle_group(persistent_ctas, 64, 8);

    swap_ab_masked_moe_gemm_f16_kernel<<<(unsigned)persistent_ctas, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        a_fp4, a_sf_ue4m3, b_fp4, b_sf_ue4m3, masked_m, static_cast<half*>(out_f16),
        num_experts, m_max, N, K, swizzle_group, alpha);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}


}  // extern "C"
