#pragma once
// Certified INT8 key screening (132 B/key), NVFP4 compressed key layout (72 B/row),
// 2-level NVFP4_SCALED quiet-V layout (76 B/row), bank-conflict-free V_PAD=18
// transposed BF16 staging, attention V-load skip threshold (max_w <= 1e-7),
// and SPEC_QT=8 power-of-2 Split-K partition with stream-keyed scratch.
// Zero thread_local or un-keyed mutable globals; zero __ldg on mutable scratch.

#include "common/es_nvfp4_4over6.cuh"
#include "common/es_stream_scratch.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace es_kv_cert {

constexpr int32_t kCertDim = 128;
constexpr int32_t kNvfp4Group = 16;
constexpr int32_t kNvfp4NumGroups = kCertDim / kNvfp4Group;  // 8
constexpr int32_t kVPadTransposedBf16 = 18;                  // 9 u32 banks, gcd(9, 32) == 1
constexpr float kVSkipLogThreshold = -16.118095f;            // exp(-16.118095) ~= 1e-7
constexpr int32_t kSpecQt = 8;
constexpr float kCertScaleGuard = 3.814697265625e-6f;        // 2^-18
constexpr double kCertCd128 = static_cast<double>(kCertDim + 4) * 2.384185791015625e-7;  // (128+4)*2^-22

// 132 B/key: 128 INT8 codes + 2 B outward-rounded FP16 scale + 2 B FP16 residual norm rho.
struct __align__(4) CertInt8Key128 {
    int8_t codes[kCertDim];
    uint16_t scale_f16_bits;
    uint16_t rho_f16_bits;
};
static_assert(sizeof(CertInt8Key128) == 132, "CertInt8Key128 must be exactly 132 bytes");

// 72 B/row: 64 B packed E2M1x2 + 8 B per-16-element UE4M3 scales.
struct __align__(4) Nvfp4Key128 {
    uint8_t qs[kCertDim / 2];
    uint8_t sc[kNvfp4NumGroups];
};
static_assert(sizeof(Nvfp4Key128) == 72, "Nvfp4Key128 must be exactly 72 bytes");

// 76 B/row: 2-level quiet-V layout adding a per-row FP32 scale g = amax / (448 * 6).
struct __align__(4) Nvfp4ScaledRow128 {
    uint8_t qs[kCertDim / 2];
    uint8_t sc[kNvfp4NumGroups];
    float row_scale;
};
static_assert(sizeof(Nvfp4ScaledRow128) == 76, "Nvfp4ScaledRow128 must be exactly 76 bytes");

// NaN-safe UE4M3 decoder: explicitly clamps 0x7F/0xFF NaN encodings to 0.0f.
__device__ __forceinline__ float nvfp4_ue4m3_safe_f32(uint8_t u) {
    if ((u & 0x7Fu) == 0x7Fu) return 0.0f;
    const float v = es_internal::es_nvfp4_ue4m3_to_f32(u);
    return isfinite(v) ? v : 0.0f;
}

// Outward-rounded non-negative FP16 ceiling so __half2float(bits) >= v (when finite).
__device__ __forceinline__ uint16_t fp16_ceil_nonneg_bits(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 65504.0f) return 0x7BFFu;  // max finite FP16
    half h = __float2half_rn(v);
    uint16_t bits = __half_as_ushort(h);
    if (__half2float(h) < v && bits < 0x7BFFu) {
        ++bits;
    }
    return bits;
}

// Encodes one 128-dim FP16 key into a certified 132 B INT8 record.
__device__ __forceinline__ void cert_int8_encode_128(
    const half* __restrict__ k_f16,
    CertInt8Key128* __restrict__ dst)
{
    if (!k_f16 || !dst) return;
    float amax = 0.0f;
    for (int32_t i = 0; i < kCertDim; ++i) {
        const float v = __half2float(k_f16[i]);
        if (isfinite(v)) {
            const float av = fabsf(v);
            if (av > amax) amax = av;
        }
    }
    const uint16_t scale_bits = (amax > 0.0f) ? fp16_ceil_nonneg_bits(es_internal::es_fdiv127_rn_fast(amax)) : 0u;
    const float scale = __half2float(__ushort_as_half(scale_bits));
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    double res_sq = 0.0;
    for (int32_t i = 0; i < kCertDim; ++i) {
        const float raw = __half2float(k_f16[i]);
        const float v = isfinite(raw) ? raw : 0.0f;
        int32_t q = 0;
        if (inv_scale > 0.0f) {
            q = __float2int_rn(v * inv_scale);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
        }
        dst->codes[i] = static_cast<int8_t>(q);
        const double diff = static_cast<double>(v) - static_cast<double>(q) * static_cast<double>(scale);
        res_sq += diff * diff;
    }
    const float rho = static_cast<float>(sqrt(res_sq));
    dst->scale_f16_bits = scale_bits;
    dst->rho_f16_bits = fp16_ceil_nonneg_bits(rho);
}

// Certified FP64 [out_lo, out_hi] bounds for dot(q_f32, k_f16) using Higham
// Cauchy-Schwarz rounding margin and (1 +/- 2^-18) outer scale guard.
__device__ __forceinline__ void cert_int8_score_bounds_128(
    const float* __restrict__ q_f32,
    const CertInt8Key128* __restrict__ rec,
    double* __restrict__ out_lo,
    double* __restrict__ out_hi)
{
    if (!q_f32 || !rec || !out_lo || !out_hi) return;
    const double scale = static_cast<double>(__half2float(__ushort_as_half(rec->scale_f16_bits)));
    const double rho = static_cast<double>(__half2float(__ushort_as_half(rec->rho_f16_bits)));
    double q_norm_sq = 0.0;
    double k_tilde_sq = 0.0;
    double dot = 0.0;
    for (int32_t i = 0; i < kCertDim; ++i) {
        const double qv = isfinite(q_f32[i]) ? static_cast<double>(q_f32[i]) : 0.0;
        const double kv = static_cast<double>(rec->codes[i]) * scale;
        q_norm_sq += qv * qv;
        k_tilde_sq += kv * kv;
        dot += qv * kv;
    }
    const double q_norm = sqrt(q_norm_sq);
    const double k_tilde_norm = sqrt(k_tilde_sq);
    const double margin = q_norm * (rho + kCertCd128 * (k_tilde_norm + rho));
    const double guard = static_cast<double>(kCertScaleGuard) * (fabs(dot) + margin);
    const double err = margin + guard;
    *out_lo = dot - err;
    *out_hi = dot + err;
}

// Encodes 128 floats into 72 B NVFP4 key layout (per-16 UE4M3 scales).
__device__ __forceinline__ void nvfp4_key_encode_128(
    const float* __restrict__ src_f32,
    Nvfp4Key128* __restrict__ dst)
{
    if (!src_f32 || !dst) return;
    for (int32_t g = 0; g < kNvfp4NumGroups; ++g) {
        const int32_t base = g * kNvfp4Group;
        float amax = 0.0f;
        for (int32_t j = 0; j < kNvfp4Group; ++j) {
            const float v = src_f32[base + j];
            if (isfinite(v)) {
                const float av = fabsf(v);
                if (av > amax) amax = av;
            }
        }
        const uint8_t sc_u8 = es_internal::es_nvfp4_f32_to_ue4m3(es_internal::es_fdiv6_rn_fast(amax));
        const float sc_f = nvfp4_ue4m3_safe_f32(sc_u8);
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        dst->sc[g] = sc_u8;
        for (int32_t j = 0; j < kNvfp4Group; j += 2) {
            const float r0 = src_f32[base + j];
            const float r1 = src_f32[base + j + 1];
            const float v0 = isfinite(r0) ? (r0 * inv) : 0.0f;
            const float v1 = isfinite(r1) ? (r1 * inv) : 0.0f;
            dst->qs[(base + j) >> 1] = es_internal::es_nvfp4_quant_e2m1x2(v0, v1);
        }
    }
}

__device__ __forceinline__ void nvfp4_key_decode_128(
    const Nvfp4Key128* __restrict__ src,
    float* __restrict__ dst_f32)
{
    if (!src || !dst_f32) return;
    for (int32_t g = 0; g < kNvfp4NumGroups; ++g) {
        const int32_t base = g * kNvfp4Group;
        const float sc_f = nvfp4_ue4m3_safe_f32(src->sc[g]);
        for (int32_t j = 0; j < kNvfp4Group; j += 2) {
            const float2 pair = es_internal::es_nvfp4_dequant_e2m1x2(src->qs[(base + j) >> 1]);
            dst_f32[base + j] = pair.x * sc_f;
            dst_f32[base + j + 1] = pair.y * sc_f;
        }
    }
}

// 2-level quiet-V encoder (76 B/row): stores row-wide FP32 scale g = row_amax / (448 * 6)
// so very small V heads avoid UE4M3 subnormal underflow.
__device__ __forceinline__ void nvfp4_scaled_encode_128(
    const float* __restrict__ src_f32,
    Nvfp4ScaledRow128* __restrict__ dst)
{
    if (!src_f32 || !dst) return;
    float row_amax = 0.0f;
    for (int32_t i = 0; i < kCertDim; ++i) {
        const float v = src_f32[i];
        if (isfinite(v)) {
            const float av = fabsf(v);
            if (av > row_amax) row_amax = av;
        }
    }
    const float row_scale = (row_amax > 0.0f) ? es_internal::es_fdiv2688_rn_fast(row_amax) : 0.0f;
    const float inv_row = (row_scale > 0.0f) ? (1.0f / row_scale) : 0.0f;
    dst->row_scale = row_scale;

    for (int32_t g = 0; g < kNvfp4NumGroups; ++g) {
        const int32_t base = g * kNvfp4Group;
        float g_amax = 0.0f;
        for (int32_t j = 0; j < kNvfp4Group; ++j) {
            const float r = src_f32[base + j];
            const float v = isfinite(r) ? fabsf(r * inv_row) : 0.0f;
            if (v > g_amax) g_amax = v;
        }
        const uint8_t sc_u8 = es_internal::es_nvfp4_f32_to_ue4m3(es_internal::es_fdiv6_rn_fast(g_amax));
        const float sc_f = nvfp4_ue4m3_safe_f32(sc_u8);
        const float inv = (sc_f > 0.0f) ? (inv_row / sc_f) : 0.0f;
        dst->sc[g] = sc_u8;
        for (int32_t j = 0; j < kNvfp4Group; j += 2) {
            const float r0 = src_f32[base + j];
            const float r1 = src_f32[base + j + 1];
            const float v0 = isfinite(r0) ? (r0 * inv) : 0.0f;
            const float v1 = isfinite(r1) ? (r1 * inv) : 0.0f;
            dst->qs[(base + j) >> 1] = es_internal::es_nvfp4_quant_e2m1x2(v0, v1);
        }
    }
}

__device__ __forceinline__ void nvfp4_scaled_decode_128(
    const Nvfp4ScaledRow128* __restrict__ src,
    float* __restrict__ dst_f32)
{
    if (!src || !dst_f32) return;
    const float row_scale = isfinite(src->row_scale) ? src->row_scale : 0.0f;
    for (int32_t g = 0; g < kNvfp4NumGroups; ++g) {
        const int32_t base = g * kNvfp4Group;
        const float sc_f = row_scale * nvfp4_ue4m3_safe_f32(src->sc[g]);
        for (int32_t j = 0; j < kNvfp4Group; j += 2) {
            const float2 pair = es_internal::es_nvfp4_dequant_e2m1x2(src->qs[(base + j) >> 1]);
            dst_f32[base + j] = pair.x * sc_f;
            dst_f32[base + j + 1] = pair.y * sc_f;
        }
    }
}

// Bank-conflict-free transposed BF16 V staging stride (V_PAD=18 -> 9 u32 banks).
__host__ __device__ __forceinline__ int32_t v_smem_stride_bf16(int32_t head_dim) {
    return (head_dim > 0) ? (head_dim + kVPadTransposedBf16) : 0;
}

// Skip PCIe/host V row load when softmax weight <= 1e-7 (diff <= -16.118095f).
__host__ __device__ __forceinline__ bool should_skip_v_load(float score_diff) {
    return isfinite(score_diff) && (score_diff <= kVSkipLogThreshold);
}

// SPEC_QT=8 disjoint modulo Split-K partition (requires power-of-2 k_splits > 0).
__host__ __device__ __forceinline__ bool is_pow2_pos(int32_t x) {
    return x > 0 && ((x & (x - 1)) == 0);
}

__host__ __device__ __forceinline__ bool spec_splitk_owns_block(
    int32_t blk_id,
    int32_t split_id,
    int32_t k_splits)
{
    if (blk_id < 0 || split_id < 0 || !is_pow2_pos(k_splits) || split_id >= k_splits) {
        return false;
    }
    return ((blk_id >> 2) & (k_splits - 1)) == split_id;
}

// Stream-keyed Split-K scratch slot (zero thread_local, zero un-keyed globals).
inline float* acquire_spec_splitk_scratch(size_t need_floats, cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots, s_retired, s_mu, nullptr, 0u, need_floats, false, stream);
}

// H68 fpcube cumulative bitmask pruning (Green & Hatch, Graphics Gems V ch. 7-2)
// paired with H58 IEEE-754 round-toward-+inf FP64 bounds (0 false prunes on 1e6..1e12).
constexpr uint32_t kFpcubeDualBoxBit = 1u << 0;
constexpr uint32_t kFpcubeDualBallBit = 1u << 1;

__host__ __device__ __forceinline__ uint32_t fpcube_init_plane_mask(int32_t num_planes) {
    if (num_planes <= 0) return 0u;
    if (num_planes >= 32) return 0xFFFFFFFFu;
    return (1u << num_planes) - 1u;
}

__host__ __device__ __forceinline__ uint32_t fpcube_cum_and_step(
    uint32_t cum_and,
    uint32_t outside_mask)
{
    return cum_and & outside_mask;
}

// Conservative strict half-space exclusion: non-finite ub or tau never prunes.
__host__ __device__ __forceinline__ bool fpcube_is_strictly_outside(double ub, double tau) {
    return isfinite(ub) && isfinite(tau) && (ub < tau);
}

// Directed-rounding FP64 warp-shuffle sum for full 32-lane warps (all lanes converge).
__device__ __forceinline__ double fpcube_reduce_sum_ru_warp(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __dadd_ru(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

// Directed-rounding FP64 ball upper bound with Higham gamma_leaf & radius rounding guard.
__device__ __forceinline__ double fpcube_ball_upper_bound_ru(
    double dot_c_hi,
    double dot_c_abs_hi,
    double rad,
    double q_norm,
    double gamma_leaf,
    double rad_rel_eps)
{
    if (!isfinite(dot_c_hi) || !isfinite(dot_c_abs_hi) || dot_c_abs_hi < 0.0 ||
        !isfinite(rad) || rad < 0.0 || !isfinite(q_norm) || q_norm < 0.0 ||
        !isfinite(gamma_leaf) || gamma_leaf < 0.0 || !isfinite(rad_rel_eps) || rad_rel_eps < 0.0) {
        return INFINITY;
    }
    const double rad_hi = __dmul_ru(rad, __dadd_ru(1.0, rad_rel_eps));
    const double rq_hi = __dmul_ru(rad_hi, q_norm);
    const double err_ball = __dmul_ru(gamma_leaf, __dadd_ru(dot_c_abs_hi, rq_hi));
    const double ub = __dadd_ru(__dadd_ru(dot_c_hi, rq_hi), err_ball);
    return !isfinite(ub) ? INFINITY : ub;
}

// Directed-rounding FP64 AABB upper bound with Higham gamma_leaf magnitude-scaled margin.
__device__ __forceinline__ double fpcube_box_upper_bound_ru(
    double box_ub_hi,
    double box_abs_hi,
    double gamma_leaf)
{
    if (!isfinite(box_ub_hi) || !isfinite(box_abs_hi) || box_abs_hi < 0.0 ||
        !isfinite(gamma_leaf) || gamma_leaf < 0.0) {
        return INFINITY;
    }
    const double err_box = __dmul_ru(gamma_leaf, box_abs_hi);
    const double ub = __dadd_ru(box_ub_hi, err_box);
    return !isfinite(ub) ? INFINITY : ub;
}

}  // namespace es_kv_cert
