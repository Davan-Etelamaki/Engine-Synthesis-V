#include "es_kernels/gemv.h"
#include "common/es_nvfp4_4over6.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Common Architecture Helpers: Dual-FP32 FMA, FMNMX/HMNMX2 Tree Reduce,
// RingPipeline Stage/Phase Manager, and Compile-Time Exponent-Bias Folding
// ============================================================================

__device__ __forceinline__ float2 es_ffma2_rn(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __ffma2_rn(a, b, c);
#else
    return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
#endif
}

// Balanced tree reduction using fmaxf (lowers to FMNMX, avoiding FSETP+FSEL).
__device__ __forceinline__ float es_amax_tree4(float a, float b, float c, float d) {
    float ab = fmaxf(fabsf(a), fabsf(b));
    float cd = fmaxf(fabsf(c), fabsf(d));
    return fmaxf(ab, cd);
}

// Packed FP16 amax using HMNMX2 (__hmax2 + __habs2).
__device__ __forceinline__ float es_packed_h2_amax4(half2 v0, half2 v1, half2 v2, half2 v3) {
    half2 m01 = __hmax2(__habs2(v0), __habs2(v1));
    half2 m23 = __hmax2(__habs2(v2), __habs2(v3));
    half2 m = __hmax2(m01, m23);
    float2 mf = __half22float2(m);
    return fmaxf(mf.x, mf.y);
}

// Power-of-two friendly ring pipeline stage/phase tracker.
template <int kNumStages>
struct EsRingPipeline {
    static_assert(kNumStages >= 1, "kNumStages must be positive");
    int stage_idx = 0;
    uint32_t phase = 0u;

    __device__ __forceinline__ void advance() {
        int next = stage_idx + 1;
        if constexpr ((kNumStages & (kNumStages - 1)) == 0) {
            stage_idx = next & (kNumStages - 1);
            phase ^= static_cast<uint32_t>(next >> __builtin_ctz(kNumStages));
        } else {
            if (next >= kNumStages) {
                stage_idx = 0;
                phase ^= 1u;
            } else {
                stage_idx = next;
            }
        }
    }
};

// Compile-time exponent-bias folding across weight dequant, group scales, and epilogue.
template <int DstExpBits, int SrcExpBits, int ScaleExpBits, int DstMantBits, bool IsFloatSrc>
struct EsExpOffsetPlan {
    static constexpr int total_off = IsFloatSrc
        ? ((1 << (DstExpBits - 1)) - (1 << (SrcExpBits - 1)))
        : ((1 << (DstExpBits - 1)) - 2 + DstMantBits);
    static constexpr int max_scale_budget = (ScaleExpBits >= 8) ? 120 : 4;
    static constexpr int weight_off = 0;
    static constexpr int scale_off = (total_off <= max_scale_budget) ? total_off : max_scale_budget;
    static constexpr int epilogue_off = total_off - weight_off - scale_off;

    static_assert(weight_off + scale_off + epilogue_off == total_off,
                  "Exponent bias partition must sum to total offset");
};

// Compile-time bit-exact power-of-two scale constructor (no float literals).
template <int kExpOffset>
__device__ __forceinline__ float es_pow2_f32() {
    static_assert(kExpOffset >= -126 && kExpOffset <= 127, "FP32 exponent offset out of range");
    const uint32_t bits = static_cast<uint32_t>(kExpOffset + 0x007F) << 23;
    return __uint_as_float(bits);
}

// Verify compile-time folding invariants for E2M1->FP16 (FP16 scale) and E4M3->BF16 (BF16 scale).
using PlanE2M1ToF16 = EsExpOffsetPlan<5, 2, 5, 10, true>;
static_assert(PlanE2M1ToF16::total_off == 14, "E2M1->FP16 total bias offset is 14");
static_assert(PlanE2M1ToF16::weight_off == 0, "Zero per-weight rebias FMULs");
static_assert(PlanE2M1ToF16::scale_off == 4 && PlanE2M1ToF16::epilogue_off == 10,
              "E2M1->FP16 absorbs 4 into scale and 10 into epilogue");

using PlanE4M3ToBF16 = EsExpOffsetPlan<8, 4, 8, 7, true>;
static_assert(PlanE4M3ToBF16::total_off == 120, "E4M3->BF16 total bias offset is 120");
static_assert(PlanE4M3ToBF16::weight_off == 0 && PlanE4M3ToBF16::scale_off == 120 &&
              PlanE4M3ToBF16::epilogue_off == 0,
              "E4M3->BF16 absorbs full bias into BF16 scale");

// Un-rebiased E2M1x2 -> FP16x2 scaled by 2^(-14) (zero per-weight FMULs).
// Magnitudes {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} * 2^(-14):
// FP16 high-bytes: {0x00, 0x02, 0x04, 0x06, 0x08, 0x0A, 0x0C, 0x0E}? Wait:
// Let's check exact FP16 bit patterns for v * 2^(-14):
//   0.0 * 2^-14 = 0x0000
//   0.5 * 2^-14 = 2^-15 = 0x0200 (subnormal)
//   1.0 * 2^-14 = 2^-14 = 0x0400 (exp=1, m=0)
//   1.5 * 2^-14 = 0x0600 (exp=1, m=0.5)
//   2.0 * 2^-14 = 2^-13 = 0x0800 (exp=2, m=0)
//   3.0 * 2^-14 = 1.5*2^-13 = 0x0A00 (exp=2, m=0.5)
//   4.0 * 2^-14 = 2^-12 = 0x0C00 (exp=3, m=0)
//   6.0 * 2^-14 = 1.5*2^-12 = 0x0E00 (exp=3, m=0.5)
// Notice high byte is literally (mag * 2) = {0x00, 0x02, 0x04, 0x06, 0x08, 0x0A, 0x0C, 0x0E}!
__device__ __forceinline__ half2 es_dequant_e2m1x2_unbiased_h2(uint8_t q) {
    const uint32_t c = static_cast<uint32_t>(q);
    const uint32_t lo = ((c & 7u) << 9) | ((c & 8u) << 12);
    const uint32_t hi = (((c >> 4) & 7u) << 9) | ((c & 0x80u) << 8);
    const uint32_t pk = lo | (hi << 16);
    return *reinterpret_cast<const half2*>(&pk);
}

// Strict UE4M3 encoding clamped to [1..126] for positive values, 0 for zero.
// Rejects 0x7F (NaN) and sign-bit codes >= 128 unconditionally.
__device__ __forceinline__ uint8_t es_f32_to_ue4m3_clamped(float v, bool nonzero_floor) {
    if (!(v > 0.0f)) return nonzero_floor ? 1u : 0u;
    float c = fminf(v, 448.0f);
    __nv_fp8_e4m3 f8(c);
    uint8_t code = static_cast<uint8_t>(f8.__x & 0x7Fu);
    if (code >= 0x7Fu) code = 0x7Eu;
    if (nonzero_floor && code == 0u) code = 1u;
    return code;
}

__device__ __forceinline__ float es_ue4m3_to_f32_safe(uint8_t code) {
    uint8_t c = code & 0x7Fu;
    if (c >= 0x7Fu) c = 0x7Eu;
    __nv_fp8_e4m3 f8;
    f8.__x = c;
    return static_cast<float>(f8);
}

// Exact power-of-two ceiling divisor >= max(v, 2^-120) using IEEE-754 exponent bits.
// Returns both the exponent (unbiased) and exact 2^(-exp) inverse multiplier.
__device__ __forceinline__ void es_pow2_ceil_inv(float v, int& out_exp, float& out_inv) {
    float av = fabsf(v);
    if (!(av > 0.0f)) {
        out_exp = 0;
        out_inv = 1.0f;
        return;
    }
    uint32_t bits = __float_as_uint(av);
    int biased = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x007FFFFFu) != 0u) {
        biased += 1;
    }
    if (biased < 1) biased = 1;
    if (biased > 253) biased = 253;
    out_exp = biased - 127;
    out_inv = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
}

// ============================================================================
// Kernel 1: Fused Channel Smooth + NVFP4 Quant + LoRA-Down (Rank-Adaptive K-Split)
// ============================================================================

constexpr int kSmoothBK = 64; // 4 NVFP4 blocks of 16 per K-tile
constexpr int kSmoothWarpsPerCta = 4;

__device__ __forceinline__ void es_quant_nvfp4_tile64(
    float x0, float x1,
    const half* smooth,
    uint8_t* qout,
    uint8_t* oscales,
    int m, int M, int K, int k0, int lane,
    float global_scale)
{
    const int k_even = k0 + 2 * lane;
    const int k_odd = k_even + 1;
    float s0 = 1.0f;
    float s1 = 1.0f;
    if (smooth != nullptr) {
        if (k_even < K) s0 = __half2float(smooth[k_even]);
        if (k_odd < K) s1 = __half2float(smooth[k_odd]);
    }
    const float sx0 = (k_even < K && s0 != 0.0f) ? (x0 / s0) : 0.0f;
    const float sx1 = (k_odd < K && s1 != 0.0f) ? (x1 / s1) : 0.0f;

    // 8 lanes = 16 elements = 1 NVFP4 scale block. Reduce amax across 8 lanes via FMNMX.
    float amax = fmaxf(fabsf(sx0), fabsf(sx1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint8_t sc_u8 = 0u;
    float inv_sc = 0.0f;
    if (amax > 0.0f) {
        const float raw_sc = fminf(fmaxf(es_internal::es_fdiv6_rn_fast(amax * global_scale), 1e-12f), 448.0f);
        sc_u8 = es_f32_to_ue4m3_clamped(raw_sc, true);
        const float sc_f = es_ue4m3_to_f32_safe(sc_u8);
        inv_sc = (sc_f > 0.0f) ? (global_scale / sc_f) : 0.0f;
    }

    if (k_even < K) {
        const uint8_t packed = es_internal::es_nvfp4_quant_e2m1x2(sx0 * inv_sc, sx1 * inv_sc);
        qout[static_cast<size_t>(m) * static_cast<size_t>(K / 2) + static_cast<size_t>(k_even / 2)] = packed;
        if ((lane & 7) == 0) {
            const int blk_k = (k0 >> 4) + (lane >> 3);
            oscales[static_cast<size_t>(blk_k) * static_cast<size_t>(M) + static_cast<size_t>(m)] = sc_u8;
        }
    }
}

// Small-rank path (R <= 32): ACC_AT_END = false, 1 K-tile per CTA, zero persistent acc array.
__global__ void fused_smooth_nvfp4_lora_down_smallr_kernel(
    const half* __restrict__ x,
    const half* __restrict__ smooth,
    const half* __restrict__ lora_down,
    uint8_t* __restrict__ qout,
    uint8_t* __restrict__ oscales,
    float* __restrict__ lora_act,
    int32_t* __restrict__ d_regime_flag,
    int M, int K, int R,
    float global_scale)
{
    __shared__ float smem_x[kSmoothWarpsPerCta][kSmoothBK];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * kSmoothWarpsPerCta + warp_id;
    const int k0 = blockIdx.y * kSmoothBK;

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && d_regime_flag != nullptr) {
        *d_regime_flag = 0;
    }
    if (m >= M || k0 >= K) return;

    const int k_even = k0 + 2 * lane;
    const int k_odd = k_even + 1;
    const float x0 = (k_even < K) ? __half2float(x[static_cast<size_t>(m) * K + k_even]) : 0.0f;
    const float x1 = (k_odd < K) ? __half2float(x[static_cast<size_t>(m) * K + k_odd]) : 0.0f;

    smem_x[warp_id][2 * lane] = x0;
    smem_x[warp_id][2 * lane + 1] = x1;
    __syncwarp();

    es_quant_nvfp4_tile64(x0, x1, smooth, qout, oscales, m, M, K, k0, lane, global_scale);

    const int k_len = (k0 + kSmoothBK <= K) ? kSmoothBK : (K - k0);
    if (lane < R) {
        float acc = 0.0f;
        for (int t = 0; t < k_len; ++t) {
            const float ld = __half2float(lora_down[static_cast<size_t>(k0 + t) * R + lane]);
            acc = __fmaf_rn(smem_x[warp_id][t], ld, acc);
        }
        atomicAdd(&lora_act[static_cast<size_t>(m) * R + lane], acc);
    }
}

// Large-rank path (R >= 64): ACC_AT_END = true, persistent FP32 acc across K_SPLITS tiles.
__global__ void fused_smooth_nvfp4_lora_down_larger_kernel(
    const half* __restrict__ x,
    const half* __restrict__ smooth,
    const half* __restrict__ lora_down,
    uint8_t* __restrict__ qout,
    uint8_t* __restrict__ oscales,
    float* __restrict__ lora_act,
    int32_t* __restrict__ d_regime_flag,
    int M, int K, int R, int k_splits,
    float global_scale)
{
    __shared__ float smem_x[kSmoothWarpsPerCta][kSmoothBK];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * kSmoothWarpsPerCta + warp_id;
    const int split_id = blockIdx.y;

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && d_regime_flag != nullptr) {
        *d_regime_flag = 1;
    }
    if (m >= M) return;

    const int total_ktiles = (K + kSmoothBK - 1) / kSmoothBK;
    const int tiles_per_split = (total_ktiles + k_splits - 1) / k_splits;
    const int t_begin = split_id * tiles_per_split;
    const int t_end = (t_begin + tiles_per_split < total_ktiles) ? (t_begin + tiles_per_split) : total_ktiles;
    if (t_begin >= t_end) return;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kt = t_begin; kt < t_end; ++kt) {
        const int k0 = kt * kSmoothBK;
        const int k_even = k0 + 2 * lane;
        const int k_odd = k_even + 1;
        const float x0 = (k_even < K) ? __half2float(x[static_cast<size_t>(m) * K + k_even]) : 0.0f;
        const float x1 = (k_odd < K) ? __half2float(x[static_cast<size_t>(m) * K + k_odd]) : 0.0f;

        smem_x[warp_id][2 * lane] = x0;
        smem_x[warp_id][2 * lane + 1] = x1;
        __syncwarp();

        es_quant_nvfp4_tile64(x0, x1, smooth, qout, oscales, m, M, K, k0, lane, global_scale);

        const int k_len = (k0 + kSmoothBK <= K) ? kSmoothBK : (K - k0);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r = lane + (p << 5);
            if (r < R) {
                float a = acc[p];
                for (int t = 0; t < k_len; ++t) {
                    const float ld = __half2float(lora_down[static_cast<size_t>(k0 + t) * R + r]);
                    a = __fmaf_rn(smem_x[warp_id][t], ld, a);
                }
                acc[p] = a;
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int r = lane + (p << 5);
        if (r < R) {
            atomicAdd(&lora_act[static_cast<size_t>(m) * R + r], acc[p]);
        }
    }
}

// ============================================================================
// Kernel 2: Exp-Bias-Folded Scale-Word-Aligned Stream-K + Warp-Scan Grouped MoE
// ============================================================================

constexpr int kSkBlockM = 16;
constexpr int kSkBlockN = 16;
constexpr int kSkBlockK = 32;
constexpr int kSkAlign = 2;       // 2 * 32 = 64 K-elems = 4 scale bytes (1 scale word)
constexpr int kSkRasterGroupM = 4;
constexpr int kSkMaxSlices = 10;
constexpr int kSkMaxExperts = 256;

__device__ __forceinline__ int es_find_expert(const int* m_offsets, int num_experts, int m_blk) {
    int lo = 0;
    int hi = num_experts;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (m_offsets[mid] <= m_blk) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Zero only Stream-K tail tiles' partial_accum & tile_counters (skips full [M, N] memset).
__global__ void streamk_zero_sk_partials_kernel(
    const int32_t* __restrict__ expert_offsets,
    float* __restrict__ partial_accum,
    int32_t* __restrict__ tile_counters,
    int num_experts, int N, int main_num_ctas)
{
    __shared__ int sh_exp_tok_off[kSkMaxExperts + 1];
    __shared__ int sh_exp_mblk_off[kSkMaxExperts + 1];
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    for (int i = tid; i <= num_experts; i += blockDim.x) {
        sh_exp_tok_off[i] = expert_offsets[i];
    }
    __syncthreads();

    if (tid < 32) {
        int running = 0;
        if (lane == 0) sh_exp_mblk_off[0] = 0;
        for (int base = 0; base < num_experts; base += 32) {
            const int e = base + lane;
            int cnt = 0;
            if (e < num_experts) {
                int toks = sh_exp_tok_off[e + 1] - sh_exp_tok_off[e];
                cnt = (toks > 0) ? ((toks + kSkBlockM - 1) / kSkBlockM) : 0;
            }
            int scan = cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                if (lane >= off) scan += up;
            }
            if (e < num_experts) {
                sh_exp_mblk_off[e + 1] = running + scan;
            }
            running += __shfl_sync(0xFFFFFFFFu, scan, 31);
        }
    }
    __syncthreads();

    const int total_m_blocks = sh_exp_mblk_off[num_experts];
    const int n_blocks = (N + kSkBlockN - 1) / kSkBlockN;
    const int total_mn_blocks = total_m_blocks * n_blocks;
    if (total_mn_blocks <= 0) return;

    int dp_mn_blocks = (total_mn_blocks / main_num_ctas) * main_num_ctas;
    int sk_mn_blocks = total_mn_blocks - dp_mn_blocks;
    if (sk_mn_blocks > 0 && dp_mn_blocks >= main_num_ctas) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        const bool merge_wave = true;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        const bool merge_wave = (sk_mn_blocks * 2 <= main_num_ctas);
#else
        const bool merge_wave = (sk_mn_blocks * 10 <= main_num_ctas);
#endif
        if (merge_wave) {
            dp_mn_blocks -= main_num_ctas;
            sk_mn_blocks += main_num_ctas;
        }
    }
    if (sk_mn_blocks <= 0) return;

    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int group_size = kSkRasterGroupM * n_blocks;
    for (int s = blockIdx.x; s < sk_mn_blocks; s += gridDim.x) {
        if (tid == 0) {
            tile_counters[s] = 0;
        }
        const int mn_idx = dp_mn_blocks + s;
        const int group_id = mn_idx / group_size;
        const int first_m = group_id * kSkRasterGroupM;
        const int rem_m = total_m_blocks - first_m;
        const int group_m = (rem_m < kSkRasterGroupM) ? rem_m : kSkRasterGroupM;
        const int in_group = mn_idx - group_id * group_size;
        const int m_blk_global = first_m + (in_group % group_m);
        const int n_blk = in_group / group_m;
        const int e = es_find_expert(sh_exp_mblk_off, num_experts, m_blk_global);
        const int local_m_blk = m_blk_global - sh_exp_mblk_off[e];
        const int row = sh_exp_tok_off[e] + local_m_blk * kSkBlockM + r_loc;
        const int row_end = sh_exp_tok_off[e + 1];
        const int col = n_blk * kSkBlockN + c_loc;
        if (row < row_end && col < N) {
            partial_accum[static_cast<size_t>(row) * N + col] = 0.0f;
        }
    }
}

__global__ void streamk_grouped_moe_expbias_kernel(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w_e2m1,
    const half* __restrict__ w_scales,
    const int32_t* __restrict__ expert_offsets,
    half* __restrict__ y,
    float* __restrict__ partial_accum,
    int32_t* __restrict__ tile_counters,
    int32_t* __restrict__ d_tile_k_audit,
    int32_t* __restrict__ d_align_err_flag,
    int num_experts, int N, int K)
{
    __shared__ int sh_exp_tok_off[kSkMaxExperts + 1];
    __shared__ int sh_exp_mblk_off[kSkMaxExperts + 1];

    const int tid = threadIdx.x;
    const int lane = tid & 31;

    for (int i = tid; i <= num_experts; i += blockDim.x) {
        sh_exp_tok_off[i] = expert_offsets[i];
    }
    __syncthreads();

    // 1-warp in-kernel prefix sum over expert M-block counts via __shfl_up_sync.
    if (tid < 32) {
        int running = 0;
        if (lane == 0) sh_exp_mblk_off[0] = 0;
        for (int base = 0; base < num_experts; base += 32) {
            const int e = base + lane;
            int cnt = 0;
            if (e < num_experts) {
                int toks = sh_exp_tok_off[e + 1] - sh_exp_tok_off[e];
                cnt = (toks > 0) ? ((toks + kSkBlockM - 1) / kSkBlockM) : 0;
            }
            int scan = cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                if (lane >= off) scan += up;
            }
            if (e < num_experts) {
                sh_exp_mblk_off[e + 1] = running + scan;
            }
            running += __shfl_sync(0xFFFFFFFFu, scan, 31);
        }
    }
    __syncthreads();

    const int total_m_blocks = sh_exp_mblk_off[num_experts];
    const int n_blocks = (N + kSkBlockN - 1) / kSkBlockN;
    const int total_mn_blocks = total_m_blocks * n_blocks;
    if (total_mn_blocks <= 0) return;

    const int k_blocks = K / kSkBlockK;
    const int k_blocks_aligned = ((k_blocks + kSkAlign - 1) / kSkAlign) * kSkAlign;
    const int num_ctas = gridDim.x;

    // Hybrid DP + Stream-K split with wave-merge threshold and kMaxSlices cap.
    int dp_mn_blocks = (total_mn_blocks / num_ctas) * num_ctas;
    int sk_mn_blocks = total_mn_blocks - dp_mn_blocks;
    if (sk_mn_blocks > 0 && dp_mn_blocks >= num_ctas) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
        const bool merge_wave = true;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        const bool merge_wave = (sk_mn_blocks * 2 <= num_ctas);
#else
        const bool merge_wave = (sk_mn_blocks * 10 <= num_ctas);
#endif
        if (merge_wave) {
            dp_mn_blocks -= num_ctas;
            sk_mn_blocks += num_ctas;
        }
    }
    if (sk_mn_blocks > 0 && num_ctas > sk_mn_blocks * kSkMaxSlices) {
        // Clamp active Stream-K CTAs if grid is huge relative to tail tiles.
    }

    const float scale_bias_f32 = es_pow2_f32<PlanE2M1ToF16::scale_off>();
    const float epilogue_bias_f32 = es_pow2_f32<PlanE2M1ToF16::epilogue_off>();

    // Helper lambda to decode 2D M-group rasterized mn_index -> (expert, tok_base, tok_end, n_base)
    auto decode_tile = [&](int mn_idx, int& out_e, int& out_row0, int& out_row_end, int& out_n0) {
        const int group_size = kSkRasterGroupM * n_blocks;
        const int group_id = mn_idx / group_size;
        const int first_m = group_id * kSkRasterGroupM;
        const int rem_m = total_m_blocks - first_m;
        const int group_m = (rem_m < kSkRasterGroupM) ? rem_m : kSkRasterGroupM;
        const int in_group = mn_idx - group_id * group_size;
        const int m_blk_global = first_m + (in_group % group_m);
        const int n_blk = in_group / group_m;

        const int e = es_find_expert(sh_exp_mblk_off, num_experts, m_blk_global);
        const int local_m_blk = m_blk_global - sh_exp_mblk_off[e];
        out_e = e;
        out_row0 = sh_exp_tok_off[e] + local_m_blk * kSkBlockM;
        out_row_end = sh_exp_tok_off[e + 1];
        out_n0 = n_blk * kSkBlockN;
    };

    // 256 threads per CTA: each thread computes 1 output element (r, c) in 16x16 tile.
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;

    auto compute_k_slice = [&](int e, int row, int row_end, int col, int kb_start, int kb_end) -> float {
        if (row >= row_end || col >= N) return 0.0f;
        float acc = 0.0f;
        const uint8_t* w_row = w_e2m1 + (static_cast<size_t>(e) * N + col) * (K / 2);
        const half* s_row = w_scales + (static_cast<size_t>(e) * N + col) * (K / 16);
        const half* x_row = x + static_cast<size_t>(row) * K;

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int k_base = kb * kSkBlockK;
            // Two group-16 sub-blocks per kSkBlockK=32.
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int kg = k_base + g * 16;
                const half sc_raw = s_row[kg >> 4];
                const float sc_folded = __half2float(sc_raw) * scale_bias_f32;
                float sub_acc = 0.0f;
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    const uint8_t packed = w_row[(kg >> 1) + pair];
                    const half2 w_unbiased = es_dequant_e2m1x2_unbiased_h2(packed);
                    const float2 wf = __half22float2(w_unbiased);
                    const float x0 = __half2float(x_row[kg + 2 * pair]);
                    const float x1 = __half2float(x_row[kg + 2 * pair + 1]);
                    sub_acc = __fmaf_rn(x0, wf.x, __fmaf_rn(x1, wf.y, sub_acc));
                }
                acc = __fmaf_rn(sub_acc, sc_folded, acc);
            }
        }
        return acc * epilogue_bias_f32;
    };

    // Phase 1: Full-wave data-parallel tiles (zero atomics, direct FP16 store).
    for (int mn_idx = blockIdx.x; mn_idx < dp_mn_blocks; mn_idx += num_ctas) {
        int e, row0, row_end, n0;
        decode_tile(mn_idx, e, row0, row_end, n0);
        const int row = row0 + r_loc;
        const int col = n0 + c_loc;
        const float val = compute_k_slice(e, row, row_end, col, 0, k_blocks);
        if (row < row_end && col < N) {
            y[static_cast<size_t>(row) * N + col] = __float2half_rn(val);
        }
        if (tid == 0 && d_tile_k_audit != nullptr) {
            atomicAdd(&d_tile_k_audit[mn_idx], k_blocks);
        }
    }

    // Phase 2: Scale-word-aligned Stream-K tail tiles.
    if (sk_mn_blocks > 0) {
        const int total_sk_units = (sk_mn_blocks * k_blocks_aligned) / kSkAlign;
        const int active_sk_ctas = (num_ctas < sk_mn_blocks * kSkMaxSlices)
                                       ? num_ctas
                                       : (sk_mn_blocks * kSkMaxSlices);
        if (blockIdx.x < active_sk_ctas) {
            const int u_start = (total_sk_units * blockIdx.x) / active_sk_ctas;
            const int u_end = (total_sk_units * (blockIdx.x + 1)) / active_sk_ctas;
            int iter = u_start * kSkAlign;
            const int iter_end = u_end * kSkAlign;

            while (iter < iter_end) {
                const int sk_local_tile = iter / k_blocks_aligned;
                const int kb_start = iter - sk_local_tile * k_blocks_aligned;
                const int tile_end = (sk_local_tile + 1) * k_blocks_aligned;
                const int slice_end_aligned = (iter_end < tile_end) ? iter_end : tile_end;
                const int kb_end_aligned = slice_end_aligned - sk_local_tile * k_blocks_aligned;
                const int kb_end = (kb_end_aligned < k_blocks) ? kb_end_aligned : k_blocks;

                if (tid == 0 && d_align_err_flag != nullptr && (kb_start % kSkAlign) != 0) {
                    atomicExch(d_align_err_flag, 1);
                }

                const int mn_idx = dp_mn_blocks + sk_local_tile;
                if (kb_start < kb_end) {
                    int e, row0, row_end, n0;
                    decode_tile(mn_idx, e, row0, row_end, n0);
                    const int row = row0 + r_loc;
                    const int col = n0 + c_loc;
                    const float val = compute_k_slice(e, row, row_end, col, kb_start, kb_end);

                    if (kb_start == 0 && kb_end == k_blocks) {
                        if (row < row_end && col < N) {
                            y[static_cast<size_t>(row) * N + col] = __float2half_rn(val);
                        }
                        if (tid == 0 && d_tile_k_audit != nullptr) {
                            atomicAdd(&d_tile_k_audit[mn_idx], kb_end - kb_start);
                        }
                    } else {
                        if (row < row_end && col < N) {
                            atomicAdd(&partial_accum[static_cast<size_t>(row) * N + col], val);
                        }
                        __syncthreads();
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700)
                        __threadfence();
#endif

                        __shared__ int sh_is_last;
                        if (tid == 0) {
                            const int done_k = kb_end - kb_start;
                            if (d_tile_k_audit != nullptr) {
                                atomicAdd(&d_tile_k_audit[mn_idx], done_k);
                            }
                            int prev = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                            asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                                         : "=r"(prev)
                                         : "l"(&tile_counters[sk_local_tile]), "r"(done_k)
                                         : "memory");
#else
                            prev = atomicAdd(&tile_counters[sk_local_tile], done_k);
#endif
                            sh_is_last = (prev + done_k == k_blocks) ? 1 : 0;
                        }
                        __syncthreads();

                        if (sh_is_last && row < row_end && col < N) {
                            const float total_v = __ldcg(&partial_accum[static_cast<size_t>(row) * N + col]);
                            y[static_cast<size_t>(row) * N + col] = __float2half_rn(total_v);
                        }
                    }
                }
                iter = slice_end_aligned;
            }
        }
    }
}

// ============================================================================
// Kernel 3: Two-Level Per-128-K FP32 Accumulator Promotion FP8 W8A8 GEMM
//           with RingPipeline<2>, __ffma2_rn, and FMNMX/HMNMX2 Amax Reduction
// ============================================================================

// Truncate FP32 mantissa to 14 bits (simulates reduced-precision FP22 accumulation
// when two-level per-128-K promotion is disabled in the negative-control arm).
__device__ __forceinline__ float es_trunc_fp22(float v) {
    uint32_t b = __float_as_uint(v);
    b &= 0xFFFFFE00u; // keep sign(1) + exp(8) + top 14 mantissa bits
    return __uint_as_float(b);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void es_mma_m16n8k32_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// 4 warps/CTA (128 threads) sharing one 16x32 A tile across 4 horizontal 16x8 B tiles (16x32 output);
// 2-stage RingPipeline SMEM for 128-K blocks.
constexpr int kFp8PromoWarpsPerCta = 4;
__global__ __launch_bounds__(kFp8PromoWarpsPerCta * 32)
void fp8_w8a8_twolevel_fp32_promo_kernel(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ b_fp8,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    half* __restrict__ y,
    float* __restrict__ d_out_amax,
    int M, int N, int K,
    int disable_twolevel_promo)
{
    // Double-buffered SMEM: shared A [2][16][32] (1 KB) + per-warp B [4][2][8][32] (2 KB).
    __shared__ uint8_t sh_a[2][16][32];
    __shared__ uint8_t sh_b[kFp8PromoWarpsPerCta][2][8][32];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0 = blockIdx.y * 16;
    if (m0 >= M) return;
    const int n0 = (blockIdx.x * kFp8PromoWarpsPerCta + warp_id) * 8;
    const bool n_active = (n0 < N);

    const int group_id = lane >> 2; // 0..7
    const int tid_g = lane & 3;     // 0..3
    const int k_blocks_128 = K >> 7;
    const int n_block_128 = n0 >> 7;

    float2 fin01 = make_float2(0.0f, 0.0f);
    float2 fin23 = make_float2(0.0f, 0.0f);

    EsRingPipeline<2> pipe;

    auto load_k32 = [&](int stage, int k_off) {
        // Warp 0 loads the shared 16x32 A tile once for all 4 warps (16 B/lane).
        if (warp_id == 0) {
            const int a_row = lane >> 1;
            const int a_col = (lane & 1) << 4;
            uint4 a_val = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + a_row < M && k_off + a_col + 15 < K) {
                a_val = *reinterpret_cast<const uint4*>(
                    a_fp8 + static_cast<size_t>(m0 + a_row) * K + k_off + a_col);
            }
            *reinterpret_cast<uint4*>(&sh_a[stage][a_row][a_col]) = a_val;
        }
        // Every warp loads its own 8x32 B tile (8 B/lane).
        const int b_row = lane >> 2;
        const int b_col = (lane & 3) << 3;
        uint2 b_val = make_uint2(0u, 0u);
        if (n_active && n0 + b_row < N && k_off + b_col + 7 < K) {
            b_val = *reinterpret_cast<const uint2*>(
                b_fp8 + static_cast<size_t>(n0 + b_row) * K + k_off + b_col);
        }
        *reinterpret_cast<uint2*>(&sh_b[warp_id][stage][b_row][b_col]) = b_val;
    };

    if (disable_twolevel_promo == 0) {
        // Two-level promotion: zero inner accum every 128 K, promote via es_ffma2_rn.
        for (int kb = 0; kb < k_blocks_128; ++kb) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            const int k128_base = kb << 7;

            load_k32(pipe.stage_idx, k128_base);
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int cur_stage = pipe.stage_idx;
                pipe.advance();
                if (ks + 1 < 4) {
                    load_k32(pipe.stage_idx, k128_base + ((ks + 1) << 5));
                }

                if (n_active) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[cur_stage][group_id][tid_g * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[cur_stage][group_id + 8][tid_g * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[cur_stage][group_id][tid_g * 4 + 16]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[cur_stage][group_id + 8][tid_g * 4 + 16]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_b[warp_id][cur_stage][group_id][tid_g * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_b[warp_id][cur_stage][group_id][tid_g * 4 + 16]);
                    es_mma_m16n8k32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
#else
                    const int r0 = group_id;
                    const int r1 = group_id + 8;
                    const int col0 = tid_g * 2;
                    const int col1 = col0 + 1;
                    for (int kk = 0; kk < 32; ++kk) {
                        __nv_fp8_e4m3 fa0, fa1, fb0, fb1;
                        fa0.__x = sh_a[cur_stage][r0][kk];
                        fa1.__x = sh_a[cur_stage][r1][kk];
                        fb0.__x = sh_b[warp_id][cur_stage][col0][kk];
                        fb1.__x = sh_b[warp_id][cur_stage][col1][kk];
                        float va0 = static_cast<float>(fa0);
                        float va1 = static_cast<float>(fa1);
                        float vb0 = static_cast<float>(fb0);
                        float vb1 = static_cast<float>(fb1);
                        c0 = __fmaf_rn(va0, vb0, c0);
                        c1 = __fmaf_rn(va0, vb1, c1);
                        c2 = __fmaf_rn(va1, vb0, c2);
                        c3 = __fmaf_rn(va1, vb1, c3);
                    }
#endif
                }
                __syncthreads();
            }

            if (n_active) {
                const float sb = scale_b[static_cast<size_t>(n_block_128) * k_blocks_128 + kb];
                const float sa0 = (m0 + group_id < M)
                                      ? scale_a[static_cast<size_t>(m0 + group_id) * k_blocks_128 + kb]
                                      : 0.0f;
                const float sa1 = (m0 + group_id + 8 < M)
                                      ? scale_a[static_cast<size_t>(m0 + group_id + 8) * k_blocks_128 + kb]
                                      : 0.0f;
                const float sc0 = sa0 * sb;
                const float sc1 = sa1 * sb;
                fin01 = es_ffma2_rn(make_float2(c0, c1), make_float2(sc0, sc0), fin01);
                fin23 = es_ffma2_rn(make_float2(c2, c3), make_float2(sc1, sc1), fin23);
            }
        }
    } else {
        // Negative-control ablation: single-level reduced-precision (14-bit mantissa)
        // accumulation across the full K dimension without per-128-K FP32 promotion.
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        const int r0 = group_id;
        const int r1 = group_id + 8;
        const int col0 = tid_g * 2;
        const int col1 = col0 + 1;
        for (int kb = 0; kb < k_blocks_128; ++kb) {
            const float sb = n_active ? scale_b[static_cast<size_t>(n_block_128) * k_blocks_128 + kb] : 0.0f;
            const float sa0 = (m0 + r0 < M)
                                  ? scale_a[static_cast<size_t>(m0 + r0) * k_blocks_128 + kb]
                                  : 0.0f;
            const float sa1 = (m0 + r1 < M)
                                  ? scale_a[static_cast<size_t>(m0 + r1) * k_blocks_128 + kb]
                                  : 0.0f;
            const float sc0 = sa0 * sb;
            const float sc1 = sa1 * sb;
            const int k128_base = kb << 7;
            for (int ks = 0; ks < 4; ++ks) {
                load_k32(0, k128_base + (ks << 5));
                __syncthreads();
                if (n_active) {
                    for (int kk = 0; kk < 32; ++kk) {
                        __nv_fp8_e4m3 fa0, fa1, fb0, fb1;
                        fa0.__x = sh_a[0][r0][kk];
                        fa1.__x = sh_a[0][r1][kk];
                        fb0.__x = sh_b[warp_id][0][col0][kk];
                        fb1.__x = sh_b[warp_id][0][col1][kk];
                        c0 = es_trunc_fp22(c0 + static_cast<float>(fa0) * static_cast<float>(fb0) * sc0);
                        c1 = es_trunc_fp22(c1 + static_cast<float>(fa0) * static_cast<float>(fb1) * sc0);
                        c2 = es_trunc_fp22(c2 + static_cast<float>(fa1) * static_cast<float>(fb0) * sc1);
                        c3 = es_trunc_fp22(c3 + static_cast<float>(fa1) * static_cast<float>(fb1) * sc1);
                    }
                }
                __syncthreads();
            }
        }
        fin01 = make_float2(c0, c1);
        fin23 = make_float2(c2, c3);
    }

    if (!n_active) return;

    const int r0 = m0 + group_id;
    const int r1 = m0 + group_id + 8;
    const int col0 = n0 + tid_g * 2;
    const int col1 = col0 + 1;

    half2 h01 = __float22half2_rn(fin01);
    half2 h23 = __float22half2_rn(fin23);

    if (r0 < M) {
        if (col0 < N) y[static_cast<size_t>(r0) * N + col0] = __low2half(h01);
        if (col1 < N) y[static_cast<size_t>(r0) * N + col1] = __high2half(h01);
    }
    if (r1 < M) {
        if (col0 < N) y[static_cast<size_t>(r1) * N + col0] = __low2half(h23);
        if (col1 < N) y[static_cast<size_t>(r1) * N + col1] = __high2half(h23);
    }

    if (d_out_amax != nullptr) {
        // HMNMX2 + FMNMX warp tree reduction (zero ternary).
        float local_max = es_packed_h2_amax4(
            (r0 < M && col0 < N) ? h01 : __float2half2_rn(0.0f),
            (r1 < M && col0 < N) ? h23 : __float2half2_rn(0.0f),
            __float2half2_rn(0.0f),
            __float2half2_rn(0.0f));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
        }
        if (lane == 0 && local_max > 0.0f) {
            atomicMax(reinterpret_cast<unsigned int*>(d_out_amax), __float_as_uint(local_max));
        }
    }
}

// ============================================================================
// Kernel 4: NVFP4 Schur-Replay Curvature-Aware Scale Selection
//           with Pow2 Overflow-Safe Quadratic Scoring & E4M3 [1..126] Invariants
// ============================================================================

__device__ __forceinline__ bool es_cholesky_16x16_lower(const float A[16][16], float L[16][16]) {
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) L[i][j] = 0.0f;
    }
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j <= i; ++j) {
            float sum = A[i][j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i][k] * L[j][k];
            }
            if (i == j) {
                if (!(sum > 1e-30f)) return false;
                L[i][j] = sqrtf(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    }
    return true;
}

// Given H_damped = L L^T, compute H_inv = L^{-T} L^{-1} and upper Cholesky U of H_inv
// (so U^T U = H_inv, used for sequential 16-column error feedback).
// All 16x16 working matrices live in caller-provided shared memory (zero stack spill).
__device__ __forceinline__ bool es_build_schur_factors(
    const float* __restrict__ h_ptr,
    float base_damping,
    float S_norm[16][16],
    float U_fb[16][16],
    float tmpA[16][16],
    float tmpB[16][16],
    int& out_curv_exp)
{
    float mean_diag = 0.0f;
    for (int i = 0; i < 16; ++i) mean_diag += h_ptr[i * 16 + i];
    mean_diag *= (1.0f / 16.0f);
    if (!(mean_diag > 0.0f)) mean_diag = 1.0f;

    bool ok = false;
    for (int d_idx = 0; d_idx < 4; ++d_idx) {
        float damp = base_damping;
        if (d_idx == 1) {
            damp = fmaxf(10.0f * base_damping, 0.1f);
        } else if (d_idx == 2) {
            damp = fmaxf(100.0f * base_damping, 1.0f);
        } else if (d_idx == 3) {
            damp = 10.0f;
        }
        const float lam = damp * mean_diag;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                S_norm[i][j] = 0.5f * (h_ptr[i * 16 + j] + h_ptr[j * 16 + i]) +
                               ((i == j) ? lam : 0.0f);
            }
        }
        if (es_cholesky_16x16_lower(S_norm, tmpA)) {
            ok = true;
            break;
        }
    }
    if (!ok) {
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                S_norm[i][j] = (i == j) ? 1.0f : 0.0f;
                tmpA[i][j] = (i == j) ? 1.0f : 0.0f;
            }
        }
    }

    // Invert lower-triangular L (tmpA) -> Linv (tmpB)
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) tmpB[i][j] = 0.0f;
        tmpB[i][i] = 1.0f / tmpA[i][i];
        for (int j = 0; j < i; ++j) {
            float sum = 0.0f;
            for (int k = j; k < i; ++k) sum += tmpA[i][k] * tmpB[k][j];
            tmpB[i][j] = -sum / tmpA[i][i];
        }
    }

    // H_inv = Linv^T * Linv (tmpB -> tmpA)
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            float s = 0.0f;
            for (int k = (i > j ? i : j); k < 16; ++k) {
                s += tmpB[k][i] * tmpB[k][j];
            }
            tmpA[i][j] = s;
        }
    }

    // Cholesky of Hinv (tmpA) = L_hinv * L_hinv^T (tmpB) => U_fb = L_hinv^T (upper triangular)
    if (es_cholesky_16x16_lower(tmpA, tmpB)) {
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                U_fb[i][j] = tmpB[j][i];
            }
        }
    } else {
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) U_fb[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }

    // Power-of-two normalization of S_G = H_damped (in S_norm) for overflow-safe quadratic scoring.
    float max_s = 0.0f;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            max_s = fmaxf(max_s, fabsf(S_norm[i][j]));
        }
    }
    float inv_curv = 1.0f;
    es_pow2_ceil_inv(max_s, out_curv_exp, inv_curv);
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            S_norm[i][j] *= inv_curv;
        }
    }
    return ok;
}

__device__ __forceinline__ uint8_t es_quant_e2m1_single(float v) {
    float av = fabsf(v);
    uint8_t idx = static_cast<uint8_t>((av > 0.25f) + (av >= 0.75f) + (av > 1.25f) +
                                       (av >= 1.75f) + (av > 2.50f) + (av >= 3.50f) +
                                       (av > 5.00f));
    return static_cast<uint8_t>(idx | ((__float_as_uint(v) >> 28) & 8u));
}

__global__ void nvfp4_schur_replay_scale_kernel(
    const float* __restrict__ w_f32,
    const float* __restrict__ hessian_blocks,
    uint8_t* __restrict__ qout,
    uint8_t* __restrict__ scales_e4m3,
    float* __restrict__ out_losses,
    int M, int K,
    float global_scale,
    float base_damping,
    int disable_schur_replay)
{
    __shared__ float sh_S_norm[16][16];
    __shared__ float sh_U_fb[16][16];
    __shared__ int sh_curv_exp;
    __shared__ union {
        struct {
            float tmpA[16][16];
            float tmpB[16][16];
        } init;
        float w0[128][17];
    } sh_buf;
    __shared__ float sh_work[128][17];

    const int g = blockIdx.x;
    const int num_groups = K >> 4;
    if (g >= num_groups) return;

    if (threadIdx.x == 0) {
        const float* h_ptr = hessian_blocks + static_cast<size_t>(g) * 256;
        int cexp = 0;
        es_build_schur_factors(
            h_ptr, base_damping, sh_S_norm, sh_U_fb,
            sh_buf.init.tmpA, sh_buf.init.tmpB, cexp);
        sh_curv_exp = cexp;
    }
    __syncthreads();

    // Enforce global_scale >= 2^-140 so min E4M3 (2^-9) * gs >= 2^-149 (no underflow to 0).
    const float gs = fmaxf(global_scale, ldexpf(1.0f, -140));
    float* w0 = sh_buf.w0[threadIdx.x];
    float* work = sh_work[threadIdx.x];

    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        const float* w_ptr = w_f32 + static_cast<size_t>(m) * K + (g << 4);
        for (int i = 0; i < 16; ++i) {
            w0[i] = w_ptr[i];
        }
        const float amax = es_amax_tree4(
            es_amax_tree4(w0[0], w0[1], w0[2], w0[3]),
            es_amax_tree4(w0[4], w0[5], w0[6], w0[7]),
            es_amax_tree4(w0[8], w0[9], w0[10], w0[11]),
            es_amax_tree4(w0[12], w0[13], w0[14], w0[15]));

        uint8_t* q_dst = qout + static_cast<size_t>(m) * (K >> 1) + (g << 3);
        const size_t sc_idx = static_cast<size_t>(m) * num_groups + g;

        if (!(amax > 0.0f)) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_dst[i] = 0u;
            scales_e4m3[sc_idx] = 0u;
            if (out_losses != nullptr) out_losses[sc_idx] = 0.0f;
            continue;
        }

        uint8_t best_code = es_f32_to_ue4m3_clamped(es_internal::es_fdiv6_rn_fast(amax * gs), true);
        uint64_t best_nibs_packed = 0ULL;
        float best_score_log2 = 1e30f;
        bool has_exact_zero = false;

        auto eval_candidate = [&](uint8_t code, bool do_replay,
                                  uint64_t& nibs_packed_out, float& score_log2_out,
                                  bool& zero_out) {
            const float cand_s = es_ue4m3_to_f32_safe(code) / gs;
            const float inv_s = 1.0f / cand_s;
            for (int i = 0; i < 16; ++i) work[i] = w0[i];

            uint64_t packed = 0ULL;
            float r_max = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const float wj = work[j];
                const uint8_t nib = es_quant_e2m1_single(wj * inv_s);
                packed |= (static_cast<uint64_t>(nib & 0x0Fu) << (j * 4));
                const float qv = es_internal::es_nvfp4_dequant_e2m1_scalar(nib) * cand_s;
                if (do_replay) {
                    const float ujj = sh_U_fb[j][j];
                    const float err = (ujj > 1e-30f) ? ((wj - qv) / ujj) : 0.0f;
                    for (int k = j + 1; k < 16; ++k) {
                        work[k] -= err * sh_U_fb[j][k];
                    }
                }
                // Slot j is never read again by replay; store residual r[j] = qv - w0[j] in-place.
                const float rj = qv - w0[j];
                work[j] = rj;
                r_max = fmaxf(r_max, fabsf(rj));
            }
            nibs_packed_out = packed;

            if (!(r_max > 0.0f)) {
                zero_out = true;
                score_log2_out = -1e30f;
                return;
            }
            zero_out = false;
            int row_exp = 0;
            float inv_row = 1.0f;
            es_pow2_ceil_inv(r_max, row_exp, inv_row);

            for (int i = 0; i < 16; ++i) work[i] *= inv_row;

            // Overflow-safe normalized quadratic form: rn^T * S_norm * rn
            float q_norm = 0.0f;
            for (int i = 0; i < 16; ++i) {
                float s_row = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    s_row = __fmaf_rn(sh_S_norm[i][j], work[j], s_row);
                }
                q_norm = __fmaf_rn(work[i], s_row, q_norm);
            }
            q_norm = fmaxf(q_norm, 1e-38f);
            // Exact monotone log2 score: log2(q_norm) + 2*row_exp + curv_exp (never overflows!)
            score_log2_out = log2f(q_norm) + static_cast<float>(2 * row_exp + sh_curv_exp);
        };

        if (disable_schur_replay != 0) {
            eval_candidate(best_code, false, best_nibs_packed, best_score_log2, has_exact_zero);
        } else {
            // J = 3 fixed-code curvature proposals using pow2-normalized weights.
            int w_exp = 0;
            float inv_w = 1.0f;
            es_pow2_ceil_inv(amax, w_exp, inv_w);

            float s_prop = es_internal::es_fdiv6_rn_fast(amax);
            for (int it = 0; it < 3; ++it) {
                const float inv_sp = (s_prop > 0.0f) ? (1.0f / s_prop) : 0.0f;
                for (int i = 0; i < 16; ++i) {
                    work[i] = es_internal::es_nvfp4_dequant_e2m1_scalar(
                        es_quant_e2m1_single(w0[i] * inv_sp));
                }
                float num = 0.0f;
                float den = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    float sc_i = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        sc_i = __fmaf_rn(sh_S_norm[i][j], work[j], sc_i);
                    }
                    num = __fmaf_rn(w0[i] * inv_w, sc_i, num);
                    den = __fmaf_rn(work[i], sc_i, den);
                }
                if (den > 1e-30f && num > 0.0f) {
                    s_prop = ldexpf(num / den, w_exp);
                }
            }

            const uint8_t center_code = es_f32_to_ue4m3_clamped(s_prop * gs, true);
            const uint8_t base_code = best_code;

            // Evaluate local window [center - 4, center + 4] clamped to [1..126] plus base_code.
            const int lo = (static_cast<int>(center_code) > 5) ? (static_cast<int>(center_code) - 4) : 1;
            const int hi = (static_cast<int>(center_code) + 4 < 126) ? (static_cast<int>(center_code) + 4) : 126;

            uint64_t cand_nibs_packed = 0ULL;
            float cand_score = 1e30f;
            bool cand_zero = false;

            eval_candidate(base_code, true, best_nibs_packed, best_score_log2, has_exact_zero);
            best_code = base_code;

            for (int c = lo; c <= hi; ++c) {
                const uint8_t u = static_cast<uint8_t>(c);
                eval_candidate(u, true, cand_nibs_packed, cand_score, cand_zero);
                if (cand_zero || (!has_exact_zero && cand_score < best_score_log2)) {
                    has_exact_zero = cand_zero;
                    best_score_log2 = cand_score;
                    best_code = u;
                    best_nibs_packed = cand_nibs_packed;
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_dst[i] = static_cast<uint8_t>((best_nibs_packed >> (i * 8)) & 0xFFu);
        }
        scales_e4m3[sc_idx] = best_code;
        if (out_losses != nullptr) {
            out_losses[sc_idx] = has_exact_zero ? 0.0f : exp2f(fminf(best_score_log2, 120.0f));
        }
    }
}

} // namespace

// ============================================================================
// Pure C11 ABI Exports
// ============================================================================

extern "C" {

es_status_t es_fused_smooth_nvfp4_lora_down_f16(
    const void* x,
    const void* smooth,
    const void* lora_down,
    void* qout,
    void* oscales,
    float* lora_act,
    int32_t* d_regime_flag,
    int32_t M,
    int32_t K,
    int32_t R,
    int32_t k_splits,
    float global_scale,
    es_stream_t stream)
{
    if (!x || !lora_down || !qout || !oscales || !lora_act) return ES_ERR_INVALID_ARG;
    if (M <= 0 || K <= 0 || (K % 16) != 0 || R <= 0 || R > 256) return ES_ERR_INVALID_ARG;
    if (!(global_scale > 0.0f)) return ES_ERR_INVALID_ARG;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    cudaError_t err = cudaMemsetAsync(
        lora_act, 0, static_cast<size_t>(M) * static_cast<size_t>(R) * sizeof(float), cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    const int blocks_m = (M + kSmoothWarpsPerCta - 1) / kSmoothWarpsPerCta;
    const int threads = kSmoothWarpsPerCta * 32;

    if (R <= 32) {
        const int blocks_k = (K + kSmoothBK - 1) / kSmoothBK;
        if (blocks_k > 65535) return ES_ERR_INVALID_ARG;
        dim3 grid(blocks_m, blocks_k);
        fused_smooth_nvfp4_lora_down_smallr_kernel<<<grid, threads, 0, cu_stream>>>(
            reinterpret_cast<const half*>(x),
            reinterpret_cast<const half*>(smooth),
            reinterpret_cast<const half*>(lora_down),
            reinterpret_cast<uint8_t*>(qout),
            reinterpret_cast<uint8_t*>(oscales),
            lora_act,
            d_regime_flag,
            M, K, R, global_scale);
    } else {
        const int total_ktiles = (K + kSmoothBK - 1) / kSmoothBK;
        int splits = (k_splits > 0) ? k_splits : ((total_ktiles < 4) ? total_ktiles : 4);
        if (splits > total_ktiles) splits = total_ktiles;
        if (splits < 1) splits = 1;
        if (splits > 65535) return ES_ERR_INVALID_ARG;
        dim3 grid(blocks_m, splits);
        fused_smooth_nvfp4_lora_down_larger_kernel<<<grid, threads, 0, cu_stream>>>(
            reinterpret_cast<const half*>(x),
            reinterpret_cast<const half*>(smooth),
            reinterpret_cast<const half*>(lora_down),
            reinterpret_cast<uint8_t*>(qout),
            reinterpret_cast<uint8_t*>(oscales),
            lora_act,
            d_regime_flag,
            M, K, R, splits, global_scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_streamk_grouped_moe_expbias_f16(
    const void* x,
    const void* w_e2m1,
    const void* w_scales,
    const int32_t* expert_offsets,
    void* y,
    float* partial_accum,
    int32_t* tile_counters,
    int32_t* d_tile_k_audit,
    int32_t* d_align_err_flag,
    int32_t num_experts,
    int32_t total_tokens,
    int32_t N,
    int32_t K,
    int32_t num_ctas,
    es_stream_t stream)
{
    if (!x || !w_e2m1 || !w_scales || !expert_offsets || !y || !partial_accum || !tile_counters) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_experts <= 0 || num_experts > kSkMaxExperts || total_tokens <= 0 || N <= 0 || K <= 0 ||
        (K % (kSkBlockK * kSkAlign)) != 0 || num_ctas <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int max_m_blocks = (total_tokens + num_experts * kSkBlockM) / kSkBlockM + 1;
    const int n_blocks = (N + kSkBlockN - 1) / kSkBlockN;
    const size_t max_tiles = static_cast<size_t>(max_m_blocks) * static_cast<size_t>(n_blocks);
    // Only zero tile_counters/partial_accum for the Stream-K tail tiles (sk_mn_blocks < 2 * num_ctas).
    const size_t max_sk_tiles = (max_tiles < static_cast<size_t>(num_ctas) * 2u)
        ? max_tiles
        : (static_cast<size_t>(num_ctas) * 2u);
    if (d_tile_k_audit != nullptr) {
        if (cudaMemsetAsync(d_tile_k_audit, 0, max_tiles * sizeof(int32_t), cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    if (d_align_err_flag != nullptr) {
        if (cudaMemsetAsync(d_align_err_flag, 0, sizeof(int32_t), cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    if (max_sk_tiles > 0) {
        const int zero_ctas = (max_sk_tiles < static_cast<size_t>(num_ctas))
            ? static_cast<int>(max_sk_tiles)
            : num_ctas;
        streamk_zero_sk_partials_kernel<<<zero_ctas, 256, 0, cu_stream>>>(
            expert_offsets, partial_accum, tile_counters, num_experts, N, num_ctas);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }

    streamk_grouped_moe_expbias_kernel<<<num_ctas, 256, 0, cu_stream>>>(
        reinterpret_cast<const half*>(x),
        reinterpret_cast<const uint8_t*>(w_e2m1),
        reinterpret_cast<const half*>(w_scales),
        expert_offsets,
        reinterpret_cast<half*>(y),
        partial_accum,
        tile_counters,
        d_tile_k_audit,
        d_align_err_flag,
        num_experts, N, K);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_fp8_w8a8_twolevel_fp32_promo_f16(
    const void* a_fp8,
    const void* b_fp8,
    const float* scale_a,
    const float* scale_b,
    void* y,
    float* d_out_amax,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t disable_twolevel_promo,
    es_stream_t stream)
{
    if (!a_fp8 || !b_fp8 || !scale_a || !scale_b || !y) return ES_ERR_INVALID_ARG;
    if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return ES_ERR_INVALID_ARG;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (d_out_amax != nullptr) {
        if (cudaMemsetAsync(d_out_amax, 0, sizeof(float), cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }

    const int64_t grid_x = ((int64_t)N + (kFp8PromoWarpsPerCta * 8 - 1)) / (kFp8PromoWarpsPerCta * 8);
    const int64_t grid_y = ((int64_t)M + 15) / 16;
    if (grid_y > 65535) return ES_ERR_INVALID_ARG;
    dim3 grid((unsigned)grid_x, (unsigned)grid_y);
    fp8_w8a8_twolevel_fp32_promo_kernel<<<grid, kFp8PromoWarpsPerCta * 32, 0, cu_stream>>>(
        reinterpret_cast<const uint8_t*>(a_fp8),
        reinterpret_cast<const uint8_t*>(b_fp8),
        scale_a,
        scale_b,
        reinterpret_cast<half*>(y),
        d_out_amax,
        M, N, K,
        disable_twolevel_promo);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nvfp4_schur_replay_scale_f32(
    const float* w_f32,
    const float* hessian_blocks,
    void* qout,
    void* scales_e4m3,
    float* out_losses,
    int32_t M,
    int32_t K,
    float global_scale,
    float base_damping,
    int32_t disable_schur_replay,
    es_stream_t stream)
{
    if (!w_f32 || !hessian_blocks || !qout || !scales_e4m3) return ES_ERR_INVALID_ARG;
    if (M <= 0 || K <= 0 || (K % 16) != 0) return ES_ERR_INVALID_ARG;
    if (!(global_scale > 0.0f) || !(base_damping >= 0.0f)) return ES_ERR_INVALID_ARG;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int num_groups = K / 16;
    const int threads = (M < 128) ? ((M + 31) & ~31) : 128;
    nvfp4_schur_replay_scale_kernel<<<num_groups, threads, 0, cu_stream>>>(
        w_f32,
        hessian_blocks,
        reinterpret_cast<uint8_t*>(qout),
        reinterpret_cast<uint8_t*>(scales_e4m3),
        out_losses,
        M, K, global_scale, base_damping, disable_schur_replay);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
