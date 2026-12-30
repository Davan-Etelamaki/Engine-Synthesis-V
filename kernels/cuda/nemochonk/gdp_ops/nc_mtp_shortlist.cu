// NemoChonk MTP 32K EXL3 cb=5 bpw=6 shortlist GEMV+argmax and draft-only FP8-E4M3 rowwise helpers.
// Clean-room, CUDA-graph-capture-safe (zero hidden malloc), STACK:0 LOCAL:0.
#include "es_kernels/nemochonk.h"
#include "common/es_l2_hint.cuh"
#include "common/es_nvfp4_4over6.cuh"
#include "common/es_pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int32_t kNcMtpShortlistMaxBlocks = 256;  // 256 * 128 = 32768 vocab tokens
constexpr int32_t kNcMtpSubvocabMaxCap = 8192;     // dynamic INT8 sub-vocab cap (default 3072)
constexpr int32_t kNcMtpSubvocabRowsPerCta = 16;   // 4 warps * 4 rows/warp reusing x_f16
constexpr int32_t kNcMtpFp8MaxRows = 8;
constexpr float kInvSqrt128 = 0.08838834764831843f;
constexpr float kMul24Fix = 4.0f * 887.0f / 131072.0f;
constexpr float kFp8MinScale = 1e-6f;

__device__ __forceinline__ float2 nc_sl_decode_mul24_x2(uint32_t x0, uint32_t x1) {
    const uint32_t p0 = (x0 & 0xffffu) * 0x00DCD12Du;
    const uint32_t p1 = (x1 & 0xffffu) * 0x00DCD12Du;
    const int32_t q0 = (static_cast<int32_t>(__dp4a(p0, 0x01010101u, 0u)) - 509) >> 2;
    const int32_t q1 = (static_cast<int32_t>(__dp4a(p1, 0x01010101u, 0u)) - 509) >> 2;
    return make_float2(static_cast<float>(q0) * kMul24Fix, static_cast<float>(q1) * kMul24Fix);
}

__device__ __forceinline__ void nc_sl_fwht128_inreg(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool hi = (lane & s) != 0;
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, s);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, s);
        const float o2 = __shfl_xor_sync(0xffffffffu, v2, s);
        const float o3 = __shfl_xor_sync(0xffffffffu, v3, s);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

__device__ __forceinline__ void nc_sl_extract_bpw6_lo(
    const uint32_t* __restrict__ tw, int k, bool even,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    if (even) {
        const uint32_t u0 = tw[(k == 0) ? 47 : (3 * k - 1)];
        const uint32_t u1 = tw[3 * k];
        o0 = __funnelshift_r(u1, u0, 26); o1 = __funnelshift_r(u1, u0, 20);
        o2 = u1 >> 14; o3 = u1 >> 8;
    } else {
        const uint32_t u0 = tw[3 * k + 1];
        const uint32_t u1 = tw[3 * k + 2];
        o0 = u0 >> 10; o1 = u0 >> 4;
        o2 = __funnelshift_r(u1, u0, 30); o3 = __funnelshift_r(u1, u0, 24);
    }
}

__device__ __forceinline__ void nc_sl_extract_bpw6_hi(
    const uint32_t* __restrict__ tw, int k, bool even,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
    if (even) {
        const uint32_t u1 = tw[3 * k];
        const uint32_t u2 = tw[3 * k + 1];
        o0 = u1 >> 2; o1 = __funnelshift_r(u2, u1, 28);
        o2 = __funnelshift_r(u2, u1, 22); o3 = u2 >> 16;
    } else {
        const uint32_t u0 = tw[3 * k + 1];
        const uint32_t u1 = tw[3 * k + 2];
        o0 = __funnelshift_r(u1, u0, 18);
        o1 = u1 >> 12;
        o2 = u1 >> 6;
        o3 = u1;
    }
}

__device__ __forceinline__ void nc_sl_accum_pair(
    const float* __restrict__ sh_x_cur, int x_off,
    float2 f0, float2 f1, float& acc0, float& acc1) {
    const float2 xv = *reinterpret_cast<const float2*>(sh_x_cur + x_off);
    acc0 = __fmaf_rn(xv.x, f0.x, acc0);
    acc0 = __fmaf_rn(xv.y, f0.y, acc0);
    acc1 = __fmaf_rn(xv.x, f1.x, acc1);
    acc1 = __fmaf_rn(xv.y, f1.y, acc1);
}

__device__ __forceinline__ bool nc_sl_better(float v, int32_t id, float bv, int32_t bid) {
    if (id < 0) return false;
    if (bid < 0) return true;
    return (v > bv) || (v == bv && id < bid);
}

// Branchless FP32 <-> E4M3FN matching hardware cvt.rn.satfinite.e4m3x2.f32 on sm_89+/sm_120a.
__device__ __forceinline__ uint8_t nc_mtp_f32_to_e4m3_sw(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t au = u & 0x7FFFFFFFu;
    if (au > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    const uint32_t clamped = (au > 0x43E00000u) ? 0x43E00000u : au;
    const uint32_t sub_mag = __float_as_uint(__uint_as_float(clamped) + 16384.0f) - 0x46800000u;
    const uint32_t norm_mag = (clamped - 0x3C000000u + (0x7FFFFu + ((clamped >> 20) & 1u))) >> 20;
    return static_cast<uint8_t>(sign | ((clamped < 0x3C800000u) ? sub_mag : norm_mag));
}

__device__ __forceinline__ float nc_mtp_e4m3_to_f32_sw(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0x0Fu && man == 0x07u) return __uint_as_float(0x7FC00000u | sign);
    if (exp == 0u) return (man == 0u) ? __uint_as_float(sign)
        : (sign ? -static_cast<float>(man) * (1.0f / 512.0f) : static_cast<float>(man) * (1.0f / 512.0f));
    return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ uint16_t nc_mtp_f16x2_to_e4m3x2(uint32_t h2_bits, float inv_sc) {
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2_bits));
    const float s0 = (f.x == f.x) ? f.x * inv_sc : 0.0f;
    const float s1 = (f.y == f.y) ? f.y * inv_sc : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t p = 0;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p) : "f"(s0), "f"(s1));
    return p;
#else
    return static_cast<uint16_t>(nc_mtp_f32_to_e4m3_sw(s0))
        | static_cast<uint16_t>(static_cast<uint16_t>(nc_mtp_f32_to_e4m3_sw(s1)) << 8);
#endif
}

__device__ __forceinline__ uint32_t nc_mtp_e4m3x2_to_f16x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed));
    return out;
#else
    const half2 h2 = __floats2half2_rn(
        nc_mtp_e4m3_to_f32_sw(static_cast<uint8_t>(packed & 0xFFu)),
        nc_mtp_e4m3_to_f32_sw(static_cast<uint8_t>(packed >> 8)));
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

__device__ __forceinline__ uint4 nc_mtp_e4m3x8_to_f16x8(uint2 packed) {
    return make_uint4(
        nc_mtp_e4m3x2_to_f16x2(static_cast<uint16_t>(packed.x & 0xFFFFu)),
        nc_mtp_e4m3x2_to_f16x2(static_cast<uint16_t>(packed.x >> 16)),
        nc_mtp_e4m3x2_to_f16x2(static_cast<uint16_t>(packed.y & 0xFFFFu)),
        nc_mtp_e4m3x2_to_f16x2(static_cast<uint16_t>(packed.y >> 16)));
}

__device__ __forceinline__ float nc_mtp_dot8_f16_u4(uint4 a, uint4 b) {
    const half2* ah = reinterpret_cast<const half2*>(&a);
    const half2* bh = reinterpret_cast<const half2*>(&b);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 af = __half22float2(ah[i]);
        const float2 bf = __half22float2(bh[i]);
        acc = __fmaf_rn(af.x, bf.x, __fmaf_rn(af.y, bf.y, acc));
    }
    return acc;
}

__device__ __forceinline__ float nc_mtp_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
}

// One CTA evaluates 1 exact 128-column EXL3 cb=5 bpw=6 block and emits its local argmax.
__global__ __launch_bounds__(128, 5)
void nc_mtp_shortlist_block_argmax_6b_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ suh_f16,
    const half* __restrict__ svh_f16,
    const int32_t* __restrict__ shortlist_blocks,
    int32_t k_dim,
    int32_t n_dim,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids) {
    const int32_t slot = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t n_blocks = n_dim >> 7;

    es_internal::es_pdl_wait();

    const int32_t n_block = (shortlist_blocks != nullptr) ? __ldg(shortlist_blocks + slot) : slot;
    if (n_block < 0 || n_block >= n_blocks) {
        if (tid == 0) {
            out_vals[slot] = -INFINITY;
            out_ids[slot] = -1;
        }
        es_internal::es_pdl_trigger();
        return;
    }

    const int32_t ntiles = n_dim >> 4;
    const int32_t nt_base = n_block * 8 + warp_id * 2;
    const int32_t total_kb = k_dim >> 7;
    constexpr int32_t kTileU32 = 48;
    constexpr int32_t kTileU4 = 12;

    alignas(16) __shared__ float sh_x[2][132]; // +4 pad (16B aligned) avoids bank conflicts
    alignas(16) __shared__ uint32_t sh_tile[4][100]; // +4 pad (16B aligned) avoids bank conflicts

    const uint64_t l2_pol = es_evict_first_policy();
    const bool x_aligned8 = ((reinterpret_cast<uintptr_t>(x_f16) & 7u) == 0u);
    const bool suh_aligned8 = (suh_f16 != nullptr) && ((reinterpret_cast<uintptr_t>(suh_f16) & 7u) == 0u);
    const bool svh_aligned8 = (svh_f16 != nullptr) && ((reinterpret_cast<uintptr_t>(svh_f16) & 7u) == 0u);
    const bool t_aligned16 = ((reinterpret_cast<uintptr_t>(trellis) & 15u) == 0u);

    const int r_base = 8 * (lane >> 4);
    const int kk = lane >> 1;
    const bool even = ((lane & 1) == 0);
    const size_t kt_row_stride = static_cast<size_t>(ntiles) * static_cast<size_t>(kTileU32);
    uint32_t* __restrict__ sh_tw = sh_tile[warp_id];
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int kb = 0; kb < total_kb; ++kb) {
        const int buf = kb & 1;
        if (warp_id == 0) {
            const int k_off = kb * 128 + lane * 4;
            float v0, v1, v2, v3;
            if (x_aligned8) {
                const uint2 xq = *reinterpret_cast<const uint2*>(x_f16 + k_off);
                const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
                const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
                v0 = xf0.x;
                v1 = xf0.y;
                v2 = xf1.x;
                v3 = xf1.y;
            } else {
                v0 = __half2float(x_f16[k_off + 0]); v1 = __half2float(x_f16[k_off + 1]);
                v2 = __half2float(x_f16[k_off + 2]); v3 = __half2float(x_f16[k_off + 3]);
            }
            if (suh_f16 != nullptr) {
                if (suh_aligned8) {
                    const uint2 sq = *reinterpret_cast<const uint2*>(suh_f16 + k_off);
                    const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
                    const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
                    v0 *= sf0.x;
                    v1 *= sf0.y;
                    v2 *= sf1.x;
                    v3 *= sf1.y;
                } else {
                    v0 *= __half2float(suh_f16[k_off + 0]); v1 *= __half2float(suh_f16[k_off + 1]);
                    v2 *= __half2float(suh_f16[k_off + 2]); v3 *= __half2float(suh_f16[k_off + 3]);
                }
            }
            nc_sl_fwht128_inreg(v0, v1, v2, v3, lane);
            reinterpret_cast<float4*>(sh_x[buf])[lane] = make_float4(v0, v1, v2, v3);
        }
        __syncthreads();

        const float* sh_x_cur = sh_x[buf];
        const uint32_t* tp_base = trellis
            + (static_cast<size_t>(kb) * 8u * kt_row_stride)
            + static_cast<size_t>(nt_base) * static_cast<size_t>(kTileU32);
        #pragma unroll 1
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const int x_base = kt_loc * 16 + r_base;
            const uint32_t* tp0 = tp_base + static_cast<size_t>(kt_loc) * kt_row_stride;
            if (t_aligned16) {
                if (lane < 2 * kTileU4) {
                    reinterpret_cast<uint4*>(sh_tw)[lane] =
                        es_ld_evict_first_u32x4(tp0 + lane * 4, l2_pol);
                }
            } else {
                for (int i = lane; i < 96; i += 32) sh_tw[i] = __ldcs(tp0 + i);
            }
            __syncwarp();
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            nc_sl_extract_bpw6_lo(sh_tw, kk, even, a0, a1, a2, a3);
            nc_sl_extract_bpw6_lo(sh_tw + kTileU32, kk, even, b0, b1, b2, b3);
            nc_sl_accum_pair(sh_x_cur, x_base + 0, nc_sl_decode_mul24_x2(a0, a1), nc_sl_decode_mul24_x2(b0, b1), acc0, acc1);
            nc_sl_accum_pair(sh_x_cur, x_base + 2, nc_sl_decode_mul24_x2(a2, a3), nc_sl_decode_mul24_x2(b2, b3), acc0, acc1);
            nc_sl_extract_bpw6_hi(sh_tw, kk, even, a0, a1, a2, a3);
            nc_sl_extract_bpw6_hi(sh_tw + kTileU32, kk, even, b0, b1, b2, b3);
            nc_sl_accum_pair(sh_x_cur, x_base + 4, nc_sl_decode_mul24_x2(a0, a1), nc_sl_decode_mul24_x2(b0, b1), acc0, acc1);
            nc_sl_accum_pair(sh_x_cur, x_base + 6, nc_sl_decode_mul24_x2(a2, a3), nc_sl_decode_mul24_x2(b2, b3), acc0, acc1);
            __syncwarp();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 16);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 16);
    __syncthreads();
    if (lane < 16) {
        sh_x[0][warp_id * 32 + lane] = acc0;
        sh_x[0][warp_id * 32 + 16 + lane] = acc1;
    }
    __syncthreads();

    if (warp_id == 0) {
        const float4 vf = reinterpret_cast<const float4*>(sh_x[0])[lane];
        float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
        nc_sl_fwht128_inreg(v0, v1, v2, v3, lane);
        const int32_t col = n_block * 128 + lane * 4;
        if (svh_f16 != nullptr) {
            if (svh_aligned8) {
                const uint2 sq = *reinterpret_cast<const uint2*>(svh_f16 + col);
                const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
                const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
                v0 *= sf0.x;
                v1 *= sf0.y;
                v2 *= sf1.x;
                v3 *= sf1.y;
            } else {
                v0 *= __half2float(svh_f16[col + 0]); v1 *= __half2float(svh_f16[col + 1]);
                v2 *= __half2float(svh_f16[col + 2]); v3 *= __half2float(svh_f16[col + 3]);
            }
        }
        v0 = isnan(v0) ? -INFINITY : v0; v1 = isnan(v1) ? -INFINITY : v1;
        v2 = isnan(v2) ? -INFINITY : v2; v3 = isnan(v3) ? -INFINITY : v3;
        float best_v = v0;
        int32_t best_id = col;
        if (nc_sl_better(v1, col + 1, best_v, best_id)) { best_v = v1; best_id = col + 1; }
        if (nc_sl_better(v2, col + 2, best_v, best_id)) { best_v = v2; best_id = col + 2; }
        if (nc_sl_better(v3, col + 3, best_v, best_id)) { best_v = v3; best_id = col + 3; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (nc_sl_better(ov, oid, best_v, best_id)) { best_v = ov; best_id = oid; }
        }
        if (lane == 0) {
            out_vals[slot] = best_v;
            out_ids[slot] = best_id;
        }
    }
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(256)
void nc_mtp_shortlist_reduce_argmax_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_ids,
    int32_t num_short_blocks,
    int32_t* __restrict__ out_token_id) {
    __shared__ float sh_vals[8];
    __shared__ int32_t sh_ids[8];
    es_internal::es_pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    float best_v = -INFINITY;
    int32_t best_id = -1;
    for (int i = tid; i < num_short_blocks; i += 256) {
        const float v = block_vals[i];
        const int32_t id = block_ids[i];
        if (id >= 0 && !isnan(v) && nc_sl_better(v, id, best_v, best_id)) {
            best_v = v;
            best_id = id;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off);
        if (nc_sl_better(ov, oid, best_v, best_id)) { best_v = ov; best_id = oid; }
    }
    if (lane == 0) { sh_vals[warp] = best_v; sh_ids[warp] = best_id; }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sh_vals[lane] : -INFINITY;
        int32_t wid = (lane < 8) ? sh_ids[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, wid, off);
            if (nc_sl_better(ov, oid, wv, wid)) { wv = ov; wid = oid; }
        }
        if (lane == 0) *out_token_id = wid;
    }
    es_internal::es_pdl_trigger();
}

template <bool ALIGNED16>
__global__ __launch_bounds__(256)
void nc_quant_f16_to_fp8_e4m3_rowwise_kernel(
    const half* __restrict__ src_f16,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ row_scales_f32,
    int32_t cols) {
    __shared__ float sh_max[8];
    __shared__ float sh_inv_scale;
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const half* s_row = src_f16 + static_cast<size_t>(row) * static_cast<size_t>(cols);
    uint8_t* d_row = dst_fp8 + static_cast<size_t>(row) * static_cast<size_t>(cols);

    float amax = 0.0f;
    if constexpr (ALIGNED16) {
        const uint4* s_u4 = reinterpret_cast<const uint4*>(s_row);
        for (int i = tid; i < (cols >> 3); i += 256) {
            const uint4 h = s_u4[i];
            const half2* h2 = reinterpret_cast<const half2*>(&h);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h2[j]);
                if (isfinite(f.x)) amax = fmaxf(amax, fabsf(f.x));
                if (isfinite(f.y)) amax = fmaxf(amax, fabsf(f.y));
            }
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const float v = __half2float(s_row[c]);
            if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
        }
    }
    amax = nc_mtp_warp_max(amax);
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sh_max[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if (lane == 0) {
            const float s = (isfinite(m) && m > 0.0f) ? es_internal::es_fdiv448_rn_fast(m) : kFp8MinScale;
            const float sc = (s > kFp8MinScale) ? s : kFp8MinScale;
            row_scales_f32[row] = sc;
            sh_inv_scale = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv_sc = sh_inv_scale;
    if constexpr (ALIGNED16) {
        const uint4* s_u4 = reinterpret_cast<const uint4*>(s_row);
        uint2* d_u2 = reinterpret_cast<uint2*>(d_row);
        for (int i = tid; i < (cols >> 3); i += 256) {
            const uint4 h = s_u4[i];
            const uint16_t p0 = nc_mtp_f16x2_to_e4m3x2(h.x, inv_sc);
            const uint16_t p1 = nc_mtp_f16x2_to_e4m3x2(h.y, inv_sc);
            const uint16_t p2 = nc_mtp_f16x2_to_e4m3x2(h.z, inv_sc);
            const uint16_t p3 = nc_mtp_f16x2_to_e4m3x2(h.w, inv_sc);
            d_u2[i] = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                 static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const float v = __half2float(s_row[c]);
            d_row[c] = nc_mtp_f32_to_e4m3_sw((v == v) ? (v * inv_sc) : 0.0f);
        }
    }
}

template <int ROWS_TILE, bool ALIGNED16>
__global__ __launch_bounds__(128, 4)
void nc_gemv_fp8_e4m3_rowwise_f16_kernel(
    const half* __restrict__ x_f16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales_f32,
    half* __restrict__ y_f16,
    int32_t active_rows,
    int32_t k_dim,
    int32_t n_dim) {
    es_internal::es_pdl_wait();
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int32_t col = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    if (col < n_dim) {
        const uint8_t* w_row = w_fp8 + static_cast<size_t>(col) * static_cast<size_t>(k_dim);
        float acc[ROWS_TILE];
        #pragma unroll
        for (int r = 0; r < ROWS_TILE; ++r) acc[r] = 0.0f;
        if constexpr (ALIGNED16) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
            for (int i = lane; i < (k_dim >> 4); i += 32) {
                const uint4 raw = __ldcs(w_u4 + i);
                const uint4 w_lo = nc_mtp_e4m3x8_to_f16x8(make_uint2(raw.x, raw.y));
                const uint4 w_hi = nc_mtp_e4m3x8_to_f16x8(make_uint2(raw.z, raw.w));
                #pragma unroll
                for (int r = 0; r < ROWS_TILE; ++r) {
                    if (r < active_rows) {
                        const uint4* x_u4 = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(r) * static_cast<size_t>(k_dim));
                        acc[r] += nc_mtp_dot8_f16_u4(__ldg(x_u4 + i * 2 + 0), w_lo);
                        acc[r] += nc_mtp_dot8_f16_u4(__ldg(x_u4 + i * 2 + 1), w_hi);
                    }
                }
            }
        } else {
            for (int k = lane; k < k_dim; k += 32) {
                const float wv = nc_mtp_e4m3_to_f32_sw(__ldcs(w_row + k));
                #pragma unroll
                for (int r = 0; r < ROWS_TILE; ++r) {
                    if (r < active_rows) {
                        const float xv = __half2float(__ldg(
                            x_f16 + static_cast<size_t>(r) * static_cast<size_t>(k_dim) + k));
                        acc[r] = __fmaf_rn(xv, wv, acc[r]);
                    }
                }
            }
        }
        const float raw_sc = row_scales_f32[col];
        const float sc = (isfinite(raw_sc) && raw_sc > 0.0f) ? raw_sc : 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_TILE; ++r) {
            if (r < active_rows) {
                float v = acc[r];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) {
                    y_f16[static_cast<size_t>(r) * static_cast<size_t>(n_dim) + col] =
                        __float2half_rn(v * sc);
                }
            }
        }
    }
    es_internal::es_pdl_trigger();
}

__device__ __forceinline__ float nc_sl_dot4_f16_i8(uint2 x_u2, uint32_t w_u32) {
    const half2* xh = reinterpret_cast<const half2*>(&x_u2);
    const float2 f0 = __half22float2(xh[0]);
    const float2 f1 = __half22float2(xh[1]);
    const float w0 = static_cast<float>(static_cast<int8_t>(w_u32 & 0xFFu));
    const float w1 = static_cast<float>(static_cast<int8_t>((w_u32 >> 8) & 0xFFu));
    const float w2 = static_cast<float>(static_cast<int8_t>((w_u32 >> 16) & 0xFFu));
    const float w3 = static_cast<float>(static_cast<int8_t>((w_u32 >> 24) & 0xFFu));
    return __fmaf_rn(f0.x, w0, __fmaf_rn(f0.y, w1, __fmaf_rn(f1.x, w2, f1.y * w3)));
}

// Dynamic INT8 sub-vocab MTP LM-head block argmax: 16 active rows/CTA (4 warps x 4 rows/warp).
// Reuses x_f16 across 4 rows in registers/L1 while streaming INT8 weights with L2::evict_first.
template <bool ALIGNED16>
__global__ __launch_bounds__(128, 6)
void nc_mtp_subvocab_int8_block_argmax_kernel(
    const half* __restrict__ x_f16,
    const int8_t* __restrict__ active_w_i8,
    const float* __restrict__ active_scales_f32,
    const int32_t* __restrict__ active_token_ids,
    int32_t active_cap,
    int32_t k_dim,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids) {
    __shared__ float sh_vals[4];
    __shared__ int32_t sh_ids[4];
    es_internal::es_pdl_wait();

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t r_base = static_cast<int32_t>(blockIdx.x) * kNcMtpSubvocabRowsPerCta + warp * 4;
    const uint64_t l2_pol = es_evict_first_policy();

    int32_t tok_id[4];
    bool valid[4];
    float acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t slot = r_base + j;
        if (slot < active_cap) {
            const int32_t id = __ldg(active_token_ids + slot);
            tok_id[j] = id;
            valid[j] = (id >= 0);
        } else {
            tok_id[j] = -1;
            valid[j] = false;
        }
        acc[j] = 0.0f;
    }

    if (valid[0] || valid[1] || valid[2] || valid[3]) {
        if constexpr (ALIGNED16) {
            const int32_t k_vec = k_dim >> 4;
            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_f16);
            const size_t row_stride_u4 = static_cast<size_t>(k_vec);
            const uint4* w_base = reinterpret_cast<const uint4*>(active_w_i8)
                + static_cast<size_t>(r_base) * row_stride_u4;
            for (int32_t i = lane; i < k_vec; i += 32) {
                const uint4 x_lo = __ldg(x_u4 + i * 2 + 0);
                const uint4 x_hi = __ldg(x_u4 + i * 2 + 1);
                const uint2 x0 = make_uint2(x_lo.x, x_lo.y);
                const uint2 x1 = make_uint2(x_lo.z, x_lo.w);
                const uint2 x2 = make_uint2(x_hi.x, x_hi.y);
                const uint2 x3 = make_uint2(x_hi.z, x_hi.w);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (valid[j]) {
                        const uint4 wv = es_ld_evict_first_u32x4(
                            w_base + static_cast<size_t>(j) * row_stride_u4 + i, l2_pol);
                        float d = nc_sl_dot4_f16_i8(x0, wv.x);
                        d += nc_sl_dot4_f16_i8(x1, wv.y);
                        d += nc_sl_dot4_f16_i8(x2, wv.z);
                        d += nc_sl_dot4_f16_i8(x3, wv.w);
                        acc[j] += d;
                    }
                }
            }
        } else {
            const size_t row_stride = static_cast<size_t>(k_dim);
            const int8_t* w_base = active_w_i8 + static_cast<size_t>(r_base) * row_stride;
            for (int32_t k = lane; k < k_dim; k += 32) {
                const float xv = __half2float(__ldg(x_f16 + k));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (valid[j]) {
                        const int8_t wb = __ldcs(w_base + static_cast<size_t>(j) * row_stride + k);
                        acc[j] = __fmaf_rn(xv, static_cast<float>(wb), acc[j]);
                    }
                }
            }
        }
    }

    float best_v = -INFINITY;
    int32_t best_id = -1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (valid[j]) {
            float v = acc[j];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                const float sc = active_scales_f32[r_base + j];
                const float logit = isfinite(sc) ? (v * sc) : -INFINITY;
                if (!isnan(logit) && nc_sl_better(logit, tok_id[j], best_v, best_id)) {
                    best_v = logit;
                    best_id = tok_id[j];
                }
            }
        }
    }
    if (lane == 0) {
        sh_vals[warp] = best_v;
        sh_ids[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_vals[0];
        int32_t bid = sh_ids[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (nc_sl_better(sh_vals[w], sh_ids[w], bv, bid)) {
                bv = sh_vals[w];
                bid = sh_ids[w];
            }
        }
        out_vals[blockIdx.x] = bv;
        out_ids[blockIdx.x] = bid;
    }
    es_internal::es_pdl_trigger();
}

template <int ROWS_TILE>
static es_status_t launch_gemv_fp8_rowwise(
    const half* x, const uint8_t* w, const float* sc, half* y,
    int32_t rows, int32_t k_dim, int32_t n_dim, bool aligned16, cudaStream_t stream) {
    dim3 grid(static_cast<uint32_t>((n_dim + 3) >> 2), 1u, 1u);
    cudaError_t err = aligned16
        ? es_internal::launch_kernel_pdl(nc_gemv_fp8_e4m3_rowwise_f16_kernel<ROWS_TILE, true>,
                                         grid, dim3(128u), 0, stream, x, w, sc, y, rows, k_dim, n_dim)
        : es_internal::launch_kernel_pdl(nc_gemv_fp8_e4m3_rowwise_f16_kernel<ROWS_TILE, false>,
                                         grid, dim3(128u), 0, stream, x, w, sc, y, rows, k_dim, n_dim);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" {

es_status_t es_nc_mtp_shortlist_argmax_6b_f16(
    const void* x_f16, const void* trellis, const void* suh_f16, const void* svh_f16,
    const int32_t* shortlist_blocks, int32_t num_short_blocks,
    int32_t k_dim, int32_t n_dim, int32_t* out_token_id,
    float* scratch_vals, int32_t* scratch_ids, es_stream_t stream) {
    if (!x_f16 || !trellis || !out_token_id || !scratch_vals || !scratch_ids ||
        k_dim <= 0 || n_dim <= 0 || (k_dim & 127) != 0 || (n_dim & 127) != 0 ||
        num_short_blocks <= 0 || num_short_blocks > kNcMtpShortlistMaxBlocks ||
        num_short_blocks > (n_dim >> 7)) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_mtp_shortlist_block_argmax_6b_kernel,
        dim3(static_cast<uint32_t>(num_short_blocks)), dim3(128u), 0, cu_stream,
        reinterpret_cast<const half*>(x_f16), reinterpret_cast<const uint32_t*>(trellis),
        reinterpret_cast<const half*>(suh_f16), reinterpret_cast<const half*>(svh_f16),
        shortlist_blocks, k_dim, n_dim, scratch_vals, scratch_ids);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = es_internal::launch_kernel_pdl(
        nc_mtp_shortlist_reduce_argmax_kernel, dim3(1u), dim3(256u), 0, cu_stream,
        scratch_vals, scratch_ids, num_short_blocks, out_token_id);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_mtp_subvocab_int8_argmax_f16(
    const void* x_f16, const int8_t* active_w_i8,
    const float* active_scales_f32, const int32_t* active_token_ids,
    int32_t active_cap, int32_t k_dim, int32_t* out_token_id,
    float* scratch_vals, int32_t* scratch_ids, es_stream_t stream) {
    if (!x_f16 || !active_w_i8 || !active_scales_f32 || !active_token_ids ||
        !out_token_id || !scratch_vals || !scratch_ids ||
        active_cap <= 0 || active_cap > kNcMtpSubvocabMaxCap || k_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t num_blocks = (active_cap + kNcMtpSubvocabRowsPerCta - 1) / kNcMtpSubvocabRowsPerCta;
    const bool aligned16 = ((k_dim & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(active_w_i8) & 15u) == 0u);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    cudaError_t err = aligned16
        ? es_internal::launch_kernel_pdl(
              nc_mtp_subvocab_int8_block_argmax_kernel<true>,
              dim3(static_cast<uint32_t>(num_blocks)), dim3(128u), 0, cu_stream,
              reinterpret_cast<const half*>(x_f16), active_w_i8, active_scales_f32,
              active_token_ids, active_cap, k_dim, scratch_vals, scratch_ids)
        : es_internal::launch_kernel_pdl(
              nc_mtp_subvocab_int8_block_argmax_kernel<false>,
              dim3(static_cast<uint32_t>(num_blocks)), dim3(128u), 0, cu_stream,
              reinterpret_cast<const half*>(x_f16), active_w_i8, active_scales_f32,
              active_token_ids, active_cap, k_dim, scratch_vals, scratch_ids);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = es_internal::launch_kernel_pdl(
        nc_mtp_shortlist_reduce_argmax_kernel, dim3(1u), dim3(256u), 0, cu_stream,
        scratch_vals, scratch_ids, num_blocks, out_token_id);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_quant_f16_to_fp8_e4m3_rowwise(
    const void* src_f16, void* dst_fp8, float* row_scales_f32,
    int32_t rows, int32_t cols, es_stream_t stream) {
    if (!src_f16 || !dst_fp8 || !row_scales_f32 || rows < 0 || cols <= 0) return ES_ERR_INVALID_ARG;
    if (rows == 0) return ES_OK;
    const bool aligned16 = ((cols & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_fp8) & 7u) == 0u);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (aligned16) {
        nc_quant_f16_to_fp8_e4m3_rowwise_kernel<true><<<static_cast<uint32_t>(rows), 256u, 0, cu_stream>>>(
            reinterpret_cast<const half*>(src_f16), reinterpret_cast<uint8_t*>(dst_fp8), row_scales_f32, cols);
    } else {
        nc_quant_f16_to_fp8_e4m3_rowwise_kernel<false><<<static_cast<uint32_t>(rows), 256u, 0, cu_stream>>>(
            reinterpret_cast<const half*>(src_f16), reinterpret_cast<uint8_t*>(dst_fp8), row_scales_f32, cols);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_gemv_fp8_e4m3_rowwise_f16(
    const void* x_f16, const void* w_fp8, const float* row_scales_f32, void* y_f16,
    int32_t rows, int32_t k_dim, int32_t n_dim, es_stream_t stream) {
    if (!x_f16 || !w_fp8 || !row_scales_f32 || !y_f16 ||
        rows < 0 || rows > kNcMtpFp8MaxRows || k_dim <= 0 || n_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    const bool aligned16 = ((k_dim & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_fp8) & 15u) == 0u);
    const half* x = reinterpret_cast<const half*>(x_f16);
    const uint8_t* w = reinterpret_cast<const uint8_t*>(w_fp8);
    half* y = reinterpret_cast<half*>(y_f16);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (rows == 1) return launch_gemv_fp8_rowwise<1>(x, w, row_scales_f32, y, rows, k_dim, n_dim, aligned16, cu_stream);
    if (rows == 2) return launch_gemv_fp8_rowwise<2>(x, w, row_scales_f32, y, rows, k_dim, n_dim, aligned16, cu_stream);
    if (rows <= 4) return launch_gemv_fp8_rowwise<4>(x, w, row_scales_f32, y, rows, k_dim, n_dim, aligned16, cu_stream);
    return launch_gemv_fp8_rowwise<8>(x, w, row_scales_f32, y, rows, k_dim, n_dim, aligned16, cu_stream);
}

}  // extern "C"
