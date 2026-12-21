// NemoChonk cb=5 (mul24) bpw={4,6} prefill GEMM — kernels/cuda/nemochonk/nc_gemm_4b6b.cu.
// Eliminates the FP16 weight materialization round-trip via cp.async double-buffered raw trellis,
// cooperative 1x-per-weight mul24 decode into swizzled [N,K] FP16 shared memory (exact int[-128,127]),
// 4x2 / 2x2 warp-tiled ldmatrix + mma.sync.m16n8k16, hoisted FP32 S_FIX, and FWHT-128 * svh epilogue.

#include "es_kernels/nemochonk.h"
#include "common/es_l2_hint.cuh"
#include "common/es_pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <stdint.h>

extern "C" es_status_t es_nc_gemm_4b6b_prefill_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void*       work_x_f16,
    void*       y_f16,
    int32_t     rows,
    int32_t     k_dim,
    int32_t     n_dim,
    int32_t     bpw,
    es_stream_t stream);

namespace {

constexpr float kInvSqrt128 = 0.08838834764831843f;
constexpr float kSFix = 4.0f * 887.0f / 131072.0f;
constexpr float kFp16FwhtSafeMax = 5789.8f;  // 65504 / sqrt(128)
constexpr int32_t kNcGemmMaxRowExp = 65536;
constexpr int32_t kNcGemmMaxStreams = 16;
constexpr int32_t kBn = 128;
constexpr int32_t kBk = 32;
constexpr int32_t kStages = 2;

// Capture-safe per-row power-of-2 exponent table emitted by nc_gemm_4b6b_had128_in_kernel
// and consumed by nc_gemm_4b6b_mma_kernel epilogue (P0-7 lossless frexp prescale).
// Slot 0 uses this static symbol; additional concurrent streams allocate per-stream tables.
__device__ int32_t g_nc_gemm_row_exp[kNcGemmMaxRowExp];

static bool nc_get_gemm_row_exp_ptr(cudaStream_t stream, int32_t** out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    struct NcGemmRowExpSlot {
        cudaStream_t stream = nullptr;
        int32_t* row_exp = nullptr;
        bool valid = false;
    };
    static std::mutex s_mu;
    static NcGemmRowExpSlot s_slots[16][kNcGemmMaxStreams];
    std::lock_guard<std::mutex> lock(s_mu);

    for (int i = 0; i < kNcGemmMaxStreams; ++i) {
        NcGemmRowExpSlot& slot = s_slots[dev][i];
        if (slot.valid && slot.stream == stream) {
            *out = slot.row_exp;
            return true;
        }
    }

    int free_idx = -1;
    for (int i = 0; i < kNcGemmMaxStreams; ++i) {
        if (!s_slots[dev][i].valid) {
            free_idx = i;
            break;
        }
    }
    if (free_idx < 0) {
        return false;
    }

    int32_t* p = nullptr;
    if (free_idx == 0) {
        if (cudaGetSymbolAddress(reinterpret_cast<void**>(&p), g_nc_gemm_row_exp) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        const size_t bytes = (size_t)kNcGemmMaxRowExp * sizeof(int32_t);
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }

    s_slots[dev][free_idx].stream = stream;
    s_slots[dev][free_idx].row_exp = p;
    s_slots[dev][free_idx].valid = true;
    *out = p;
    return true;
}

__device__ __forceinline__ int32_t nc_gemm_swiz_col(int32_t row, int32_t col) {
    // Row stride is 32 halfs (64 B = 16 banks); XORing chunk by (row >> 1) & 3 gives
    // conflict-free 32-bank coverage across every 8-row ldmatrix group.
    return col ^ (((row >> 1) & 3) << 3);
}

__device__ __forceinline__ uint32_t nc_gemm_smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void nc_gemm_cp_async16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = nc_gemm_smem_u32addr(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void nc_gemm_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void nc_gemm_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void nc_gemm_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void nc_gemm_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
}

__device__ __forceinline__ void nc_gemm_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void nc_gemm_fwht128_inreg(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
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

__device__ __forceinline__ uint32_t nc_gemm_decode_mul24_raw_h2(uint32_t x0, uint32_t x1) {
    const uint32_t p0 = (x0 & 0xffffu) * 0x00DCD12Du;
    const uint32_t p1 = (x1 & 0xffffu) * 0x00DCD12Du;
    const int32_t q0 = ((int32_t)__dp4a(p0, 0x01010101u, 0u) - 509) >> 2;
    const int32_t q1 = ((int32_t)__dp4a(p1, 0x01010101u, 0u) - 509) >> 2;
    // q0, q1 are exact integers in [-128, 127]; FP16 represents them without rounding error.
    // The constant kSFix is hoisted once into the FP32 epilogue.
    const half2 h2 = __halves2half2(__int2half_rn(q0), __int2half_rn(q1));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void nc_gemm_extract_bpw4_words(
    uint32_t b, uint32_t a, uint32_t w[8]) {
    const uint32_t s = __funnelshift_r(b, a, 20);
    const uint32_t b4 = b >> 4;
    const uint32_t s4 = s >> 4;
    w[7] = __byte_perm(b, 0u, 0x4410u);
    w[6] = __byte_perm(b4, 0u, 0x4410u);
    w[5] = __byte_perm(b, 0u, 0x4421u);
    w[4] = __byte_perm(b4, 0u, 0x4421u);
    w[3] = b >> 16;
    w[2] = __byte_perm(s, 0u, 0x4410u);
    w[1] = __byte_perm(s4, 0u, 0x4410u);
    w[0] = __byte_perm(s, 0u, 0x4421u);
}

template <int BPW>
__device__ __forceinline__ void nc_gemm_decode_tile_to_sh_b(
    const uint32_t* __restrict__ tw,
    half sh_b_stage[kBn][kBk],
    int nt,
    int ks,
    int lane,
    int prev_lane) {
    uint4 out;
    if constexpr (BPW == 4) {
        uint32_t w[8];
        nc_gemm_extract_bpw4_words(tw[lane], tw[prev_lane], w);
        out.x = nc_gemm_decode_mul24_raw_h2(w[0], w[1]);
        out.y = nc_gemm_decode_mul24_raw_h2(w[2], w[3]);
        out.z = nc_gemm_decode_mul24_raw_h2(w[4], w[5]);
        out.w = nc_gemm_decode_mul24_raw_h2(w[6], w[7]);
    } else {
        const int k = lane >> 1;
        uint32_t w0, w1, w2, w3;
        if ((lane & 1) == 0) {
            const uint32_t u0 = tw[(k == 0) ? 47 : (3 * k - 1)];
            const uint32_t u1 = tw[3 * k];
            w0 = __funnelshift_r(u1, u0, 26);
            w1 = __funnelshift_r(u1, u0, 20);
            w2 = u1 >> 14;
            w3 = u1 >> 8;
        } else {
            const uint32_t u0 = tw[3 * k + 1];
            const uint32_t u1 = tw[3 * k + 2];
            w0 = u0 >> 10;
            w1 = u0 >> 4;
            w2 = __funnelshift_r(u1, u0, 30);
            w3 = __funnelshift_r(u1, u0, 24);
        }
        out.x = nc_gemm_decode_mul24_raw_h2(w0, w1);
        out.y = nc_gemm_decode_mul24_raw_h2(w2, w3);
        if ((lane & 1) == 0) {
            const uint32_t u1 = tw[3 * k];
            const uint32_t u2 = tw[3 * k + 1];
            w0 = u1 >> 2;
            w1 = __funnelshift_r(u2, u1, 28);
            w2 = __funnelshift_r(u2, u1, 22);
            w3 = u2 >> 16;
        } else {
            const uint32_t u0 = tw[3 * k + 1];
            const uint32_t u1 = tw[3 * k + 2];
            w0 = __funnelshift_r(u1, u0, 18);
            w1 = u1 >> 12;
            w2 = u1 >> 6;
            w3 = u1;
        }
        out.z = nc_gemm_decode_mul24_raw_h2(w0, w1);
        out.w = nc_gemm_decode_mul24_raw_h2(w2, w3);
    }
    const int n_row = nt * 16 + (lane & 15);
    const int k_col = ks * 16 + 8 * (lane >> 4);
    *reinterpret_cast<uint4*>(&sh_b_stage[n_row][nc_gemm_swiz_col(n_row, k_col)]) = out;
}

__device__ __forceinline__ void nc_gemm_load_xs_4(
    const half* __restrict__ x_f16,
    const half* __restrict__ suh_f16,
    size_t base,
    int k_off,
    bool x_aligned8,
    bool s_aligned8,
    float& v0, float& v1, float& v2, float& v3) {
    if (s_aligned8) {
        const uint2 sq = *reinterpret_cast<const uint2*>(suh_f16 + k_off);
        const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        v0 = sf0.x; v1 = sf0.y; v2 = sf1.x; v3 = sf1.y;
    } else {
        v0 = __half2float(suh_f16[k_off + 0]);
        v1 = __half2float(suh_f16[k_off + 1]);
        v2 = __half2float(suh_f16[k_off + 2]);
        v3 = __half2float(suh_f16[k_off + 3]);
    }
    if (x_aligned8) {
        const uint2 xq = *reinterpret_cast<const uint2*>(x_f16 + base);
        const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        v0 *= xf0.x; v1 *= xf0.y; v2 *= xf1.x; v3 *= xf1.y;
    } else {
        v0 *= __half2float(x_f16[base + 0]);
        v1 *= __half2float(x_f16[base + 1]);
        v2 *= __half2float(x_f16[base + 2]);
        v3 *= __half2float(x_f16[base + 3]);
    }
}

__device__ __forceinline__ void nc_gemm_store_wx_4(
    half* __restrict__ work_x_f16,
    size_t base,
    bool w_aligned8,
    float v0, float v1, float v2, float v3) {
    if (w_aligned8) {
        const half2 h0 = __floats2half2_rn(v0, v1);
        const half2 h1 = __floats2half2_rn(v2, v3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(work_x_f16 + base) = u;
    } else {
        work_x_f16[base + 0] = __float2half_rn(v0);
        work_x_f16[base + 1] = __float2half_rn(v1);
        work_x_f16[base + 2] = __float2half_rn(v2);
        work_x_f16[base + 3] = __float2half_rn(v3);
    }
}

__global__ __launch_bounds__(128)
void nc_gemm_4b6b_had128_in_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ suh_f16,
    half* __restrict__ work_x_f16,
    int32_t* __restrict__ row_exp,
    int32_t rows,
    int32_t k_dim) {
    const int warp_id = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int k_blocks = k_dim >> 7;

    const bool x_aligned8 = ((((uintptr_t)x_f16) & 7u) == 0u);
    const bool s_aligned8 = ((((uintptr_t)suh_f16) & 7u) == 0u);
    const bool w_aligned8 = ((((uintptr_t)work_x_f16) & 7u) == 0u);

    es_internal::es_pdl_wait();

    const int row_stride = (int)gridDim.x * 4;
    for (int row = (int)blockIdx.x * 4 + warp_id; row < rows; row += row_stride) {
        const size_t row_base = (size_t)row * (size_t)k_dim;
        bool need_prescale = false;

        // Fast 1-pass path: when max |x * suh| <= 5789.8f, |FWHT128(x * suh)| <= 65504.0f
        // is guaranteed with zero FP16 overflow (row_exp[row] = 0).
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int k_off = kb * 128 + lane * 4;
            const size_t base = row_base + (size_t)k_off;
            float v0, v1, v2, v3;
            nc_gemm_load_xs_4(x_f16, suh_f16, base, k_off, x_aligned8, s_aligned8, v0, v1, v2, v3);
            const float local_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            if (__any_sync(0xffffffffu, local_amax > kFp16FwhtSafeMax)) {
                need_prescale = true;
                break;
            }
            nc_gemm_fwht128_inreg(v0, v1, v2, v3, lane);
            nc_gemm_store_wx_4(work_x_f16, base, w_aligned8, v0, v1, v2, v3);
        }

        if (!need_prescale) {
            if (lane == 0) row_exp[row] = 0;
            continue;
        }

        // Lossless P0-7 wide-activation path: exact per-row frexp(amax / 5789.8f) Po2 prescale.
        float row_amax = 0.0f;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int k_off = kb * 128 + lane * 4;
            const size_t base = row_base + (size_t)k_off;
            float v0, v1, v2, v3;
            nc_gemm_load_xs_4(x_f16, suh_f16, base, k_off, x_aligned8, s_aligned8, v0, v1, v2, v3);
            const float local_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            row_amax = fmaxf(row_amax, local_amax);
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, s));
        }

        int32_t exp_val = 0;
        if (isfinite(row_amax) && row_amax > kFp16FwhtSafeMax) {
            int e = 0;
            const float m = frexpf(row_amax * (1.0f / kFp16FwhtSafeMax), &e);
            if (m == 0.5f && e > 0) --e;
            if (e < 0) e = 0;
            if (e > 120) e = 120;
            exp_val = (int32_t)e;
        }
        const float inv_pow2 = ldexpf(1.0f, -exp_val);
        if (lane == 0) row_exp[row] = exp_val;

        for (int kb = 0; kb < k_blocks; ++kb) {
            const int k_off = kb * 128 + lane * 4;
            const size_t base = row_base + (size_t)k_off;
            float v0, v1, v2, v3;
            nc_gemm_load_xs_4(x_f16, suh_f16, base, k_off, x_aligned8, s_aligned8, v0, v1, v2, v3);
            v0 *= inv_pow2; v1 *= inv_pow2; v2 *= inv_pow2; v3 *= inv_pow2;
            nc_gemm_fwht128_inreg(v0, v1, v2, v3, lane);
            nc_gemm_store_wx_4(work_x_f16, base, w_aligned8, v0, v1, v2, v3);
        }
    }

    es_internal::es_pdl_trigger();
}

template <int BM, int BPW, bool ALIGNED16>
__global__ __launch_bounds__(BM * 2, (BM == 128) ? 2 : 3)
void nc_gemm_4b6b_mma_kernel(
    const half* __restrict__ a_f16,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ svh_f16,
    const int32_t* __restrict__ row_exp,
    half* __restrict__ y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim) {
    // Warp layout: BM=128 -> 4x2 (8 warps), BM=64 -> 2x2 (4 warps).
    // Each warp owns 32x64 output = 2x8 m16n8 tiles = 64 FP32 accumulator regs.
    constexpr int WM = BM / 32;
    constexpr int NUM_WARPS = WM * 2;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int TILE_U32 = 8 * BPW;
    constexpr int B_VEC_PER_KT = (8 * TILE_U32) / 4;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;
    const int lane = tid & 31;
    const int prev_lane = (lane - 1) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n_base = (int)blockIdx.x * kBn;
    const int m_base = (int)blockIdx.y * BM;
    const int ntiles = n_dim >> 4;
    const int nt_base = n_base >> 4;
    const int num_k_blk = k_dim / kBk;
    const size_t kt_row_stride = (size_t)ntiles * (size_t)TILE_U32;

    alignas(16) __shared__ union {
        struct {
            half a[kStages][BM][kBk];
            half b[kStages][kBn][kBk];
        } ab;
        float epi[WM][8][kBn];
    } sh;
    alignas(16) __shared__ uint32_t sh_b_raw[kStages][2][8][TILE_U32];

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    auto issue_stage_b_async = [&](int stage, int k_blk) {
        const int kt_base = k_blk * 2;
        uint32_t* sb_flat = &sh_b_raw[stage][0][0][0];
        const size_t kt_words = 8u * (size_t)TILE_U32;
        for (int v = tid; v < 2 * B_VEC_PER_KT; v += NUM_THREADS) {
            const int ks = (v >= B_VEC_PER_KT) ? 1 : 0;
            const int w_off = (v - ks * B_VEC_PER_KT) * 4;
            const uint32_t* src = trellis + (size_t)(kt_base + ks) * kt_row_stride +
                                  (size_t)nt_base * (size_t)TILE_U32 + (size_t)w_off;
            nc_gemm_cp_async16(sb_flat + (size_t)ks * kt_words + (size_t)w_off, src);
        }
    };

    auto issue_stage_a_async = [&](int stage, int k_blk) {
        const int k_off = k_blk * kBk;
        constexpr int A_CHUNKS = BM * (kBk / 8);
        #pragma unroll
        for (int idx = tid; idx < A_CHUNKS; idx += NUM_THREADS) {
            const int r = idx >> 2;
            const int c8 = (idx & 3) << 3;
            const int g_row = m_base + r;
            half* dst = &sh.ab.a[stage][r][nc_gemm_swiz_col(r, c8)];
            if (g_row < rows) {
                nc_gemm_cp_async16(dst, a_f16 + (size_t)g_row * (size_t)k_dim + (size_t)(k_off + c8));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto issue_stage_async = [&](int stage, int k_blk) {
        issue_stage_b_async(stage, k_blk);
        issue_stage_a_async(stage, k_blk);
        nc_gemm_cp_async_commit();
    };

    auto load_stage_sync = [&](int stage, int k_blk) {
        const int k_off = k_blk * kBk;
        constexpr int A_ELEMS = BM * kBk;
        for (int idx = tid; idx < A_ELEMS; idx += NUM_THREADS) {
            const int r = idx / kBk;
            const int c = idx % kBk;
            const int g_row = m_base + r;
            const int c_base = c & ~7;
            const int c_swiz = nc_gemm_swiz_col(r, c_base) + (c & 7);
            sh.ab.a[stage][r][c_swiz] = (g_row < rows)
                ? a_f16[(size_t)g_row * (size_t)k_dim + (size_t)(k_off + c)]
                : __float2half_rn(0.0f);
        }
        const int kt_base = k_blk * 2;
        uint32_t* sb_flat = &sh_b_raw[stage][0][0][0];
        constexpr int B_WORDS_PER_KT = 8 * TILE_U32;
        for (int w = tid; w < 2 * B_WORDS_PER_KT; w += NUM_THREADS) {
            const int ks = (w >= B_WORDS_PER_KT) ? 1 : 0;
            const int w_off = w - ks * B_WORDS_PER_KT;
            const uint32_t* src = trellis + (size_t)(kt_base + ks) * kt_row_stride +
                                  (size_t)nt_base * (size_t)TILE_U32 + (size_t)w_off;
            sb_flat[w] = __ldcs(src);
        }
    };

    auto decode_stage_b = [&](int stage) {
        // Cooperatively decode all 16 trellis tiles (2 ks x 8 nt) exactly once per CTA.
        #pragma unroll
        for (int tile = warp_id; tile < 16; tile += NUM_WARPS) {
            const int ks = tile >> 3;
            const int nt = tile & 7;
            nc_gemm_decode_tile_to_sh_b<BPW>(sh_b_raw[stage][ks][nt], sh.ab.b[stage], nt, ks, lane, prev_lane);
        }
    };

    auto compute_stage = [&](int stage) {
        const int a_row_base = wm * 32 + (lane & 15);
        const int b_row_base = wn * 64 + (lane & 7);
        const int ld_k_base = (lane >> 4) << 3;
        const int ld_bk_base = (lane >> 3) << 3;  // lane 0..7 -> 0, lane 8..15 -> 8
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int a_row = a_row_base + mi * 16;
                const int a_col = nc_gemm_swiz_col(a_row, ks * 16 + ld_k_base);
                nc_gemm_ldmatrix_x4(
                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    nc_gemm_smem_u32addr(&sh.ab.a[stage][a_row][a_col]));
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int b_row = b_row_base + ni * 8;
                const int b_col = nc_gemm_swiz_col(b_row, ks * 16 + (ld_bk_base & 8));
                uint32_t b0, b1;
                nc_gemm_ldmatrix_x2(b0, b1, nc_gemm_smem_u32addr(&sh.ab.b[stage][b_row][b_col]));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    nc_gemm_mma_m16n8k16_f32_f16(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b0, b1,
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    };

    // Early-prefetch PDL: issue read-only stage-0 trellis cp.async BEFORE es_pdl_wait().
    if constexpr (ALIGNED16) {
        issue_stage_b_async(0, 0);
        es_internal::es_pdl_wait();
        issue_stage_a_async(0, 0);
        nc_gemm_cp_async_commit();
        nc_gemm_cp_async_wait0();
        __syncthreads();
        decode_stage_b(0);
        __syncthreads();

        for (int k_blk = 0; k_blk < num_k_blk; ++k_blk) {
            const int cur = k_blk & 1;
            const int nxt = cur ^ 1;
            if (k_blk + 1 < num_k_blk) {
                issue_stage_async(nxt, k_blk + 1);
            }
            compute_stage(cur);
            if (k_blk + 1 < num_k_blk) {
                nc_gemm_cp_async_wait0();
                __syncthreads();
                decode_stage_b(nxt);
                __syncthreads();
            }
        }
    } else {
        es_internal::es_pdl_wait();
        for (int k_blk = 0; k_blk < num_k_blk; ++k_blk) {
            load_stage_sync(0, k_blk);
            __syncthreads();
            decode_stage_b(0);
            __syncthreads();
            compute_stage(0);
            __syncthreads();
        }
    }

    // Ensure all warps finish reading sh.ab before reusing sh.epi.
    __syncthreads();

    const int col = n_base + lane * 4;
    const bool svh_aligned8 = (svh_f16 != nullptr) && ((((uintptr_t)svh_f16) & 7u) == 0u);
    const bool y_aligned8 = ((((uintptr_t)y_f16) & 7u) == 0u);

    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh_f16 != nullptr) {
        if (svh_aligned8) {
            const uint2 sq = *reinterpret_cast<const uint2*>(svh_f16 + col);
            const float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            const float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            sv0 = sf0.x; sv1 = sf0.y; sv2 = sf1.x; sv3 = sf1.y;
        } else {
            sv0 = __half2float(svh_f16[col + 0]);
            sv1 = __half2float(svh_f16[col + 1]);
            sv2 = __half2float(svh_f16[col + 2]);
            sv3 = __half2float(svh_f16[col + 3]);
        }
    }

    // Two warps share each 128-col row; process 8 rows per batch inside sh.epi[wm][8][128]
    // (+0 B SMEM inside union sh; cuts epilogue BAR.SYNC in half and avoids unrolling FWHT128 16x).
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int group_m_base = m_base + wm * 32 + mi * 16;
        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const int n_off = wn * 64 + t * 2;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const float c0 = (half_idx ? acc[mi][ni][2] : acc[mi][ni][0]) * kSFix;
                const float c1 = (half_idx ? acc[mi][ni][3] : acc[mi][ni][1]) * kSFix;
                *reinterpret_cast<float2*>(&sh.epi[wm][g][n_off + ni * 8]) = make_float2(c0, c1);
            }
            __syncthreads();

            const int rb_base = group_m_base + half_idx * 8;
            #pragma unroll 1
            for (int dr = wn; dr < 8; dr += 2) {
                const int out_row = rb_base + dr;
                if (out_row < rows) {
                    const float4 vf = *reinterpret_cast<const float4*>(&sh.epi[wm][dr][lane * 4]);
                    float v0 = vf.x, v1 = vf.y, v2 = vf.z, v3 = vf.w;
                    nc_gemm_fwht128_inreg(v0, v1, v2, v3, lane);
                    const int32_t re = (row_exp != nullptr) ? row_exp[out_row] : 0;
                    const float rs = (re != 0) ? ldexpf(1.0f, re) : 1.0f;
                    v0 *= sv0 * rs; v1 *= sv1 * rs; v2 *= sv2 * rs; v3 *= sv3 * rs;
                    half* dst = y_f16 + (size_t)out_row * (size_t)n_dim + (size_t)col;
                    if (y_aligned8) {
                        const half2 h0 = __floats2half2_rn(v0, v1);
                        const half2 h1 = __floats2half2_rn(v2, v3);
                        uint2 u;
                        u.x = *reinterpret_cast<const uint32_t*>(&h0);
                        u.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(dst) = u;
                    } else {
                        dst[0] = __float2half_rn(v0);
                        dst[1] = __float2half_rn(v1);
                        dst[2] = __float2half_rn(v2);
                        dst[3] = __float2half_rn(v3);
                    }
                }
            }
            if (!(mi == 1 && half_idx == 1)) {
                __syncthreads();
            }
        }
    }

    es_internal::es_pdl_trigger();
}

template <int BM, int BPW>
static cudaError_t launch_nc_gemm_4b6b(
    const half* a_f16,
    const uint32_t* trellis,
    const half* svh_f16,
    const int32_t* row_exp,
    half* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    bool aligned16,
    cudaStream_t stream) {
    dim3 grid((uint32_t)(n_dim / kBn), (uint32_t)((rows + BM - 1) / BM), 1u);
    dim3 block((uint32_t)(BM * 2), 1u, 1u);
    if (aligned16) {
        return es_internal::launch_kernel_pdl(
            nc_gemm_4b6b_mma_kernel<BM, BPW, true>,
            grid, block, 0, stream, a_f16, trellis, svh_f16, row_exp, y_f16, rows, k_dim, n_dim);
    }
    return es_internal::launch_kernel_pdl(
        nc_gemm_4b6b_mma_kernel<BM, BPW, false>,
        grid, block, 0, stream, a_f16, trellis, svh_f16, row_exp, y_f16, rows, k_dim, n_dim);
}

}  // namespace

extern "C" {

// Prefill GEMM for cb=5 mul24 trellis weights (bpw in {4, 6}).
// When suh_f16 != NULL, work_x_f16 must be provided ([rows, k_dim] FP16) and receives
// FWHT128(x * suh). When suh_f16 == NULL, x_f16 is consumed directly (pre-FWHT mode,
// matching es_nc_gemv_6b_lmhead_persistent_f16 and es_gemv_exl3_had).
// Output always applies FWHT128 along N (and multiplies by svh_f16 when non-NULL).
es_status_t es_nc_gemm_4b6b_prefill_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void*       work_x_f16,
    void*       y_f16,
    int32_t     rows,
    int32_t     k_dim,
    int32_t     n_dim,
    int32_t     bpw,
    es_stream_t stream) {
    if (!x_f16 || !trellis || !y_f16 ||
        rows < 0 || k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 127) != 0 || (n_dim & 127) != 0 ||
        (bpw != 4 && bpw != 6)) {
        return ES_ERR_INVALID_ARG;
    }
    if (suh_f16 != nullptr && work_x_f16 == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return ES_OK;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const half* x = reinterpret_cast<const half*>(x_f16);
    const uint32_t* t = reinterpret_cast<const uint32_t*>(trellis);
    const half* suh = reinterpret_cast<const half*>(suh_f16);
    const half* svh = reinterpret_cast<const half*>(svh_f16);
    half* wx = reinterpret_cast<half*>(work_x_f16);
    half* y = reinterpret_cast<half*>(y_f16);

    int32_t* d_row_exp = nullptr;
    if (suh != nullptr) {
        if (!nc_get_gemm_row_exp_ptr(cu_stream, &d_row_exp)) {
            return ES_ERR_CUDA;
        }
    }

    for (int32_t r0 = 0; r0 < rows; r0 += kNcGemmMaxRowExp) {
        const int32_t chunk_rows = (rows - r0 > kNcGemmMaxRowExp) ? kNcGemmMaxRowExp : (rows - r0);
        const half* x_c = x + (size_t)r0 * (size_t)k_dim;
        half* wx_c = (wx != nullptr) ? (wx + (size_t)r0 * (size_t)k_dim) : nullptr;
        half* y_c = y + (size_t)r0 * (size_t)n_dim;
        const half* a_eff = x_c;
        const int32_t* re_eff = nullptr;

        if (suh != nullptr) {
            int32_t grid_x = (chunk_rows + 3) / 4;
            if (grid_x > 65535) grid_x = 65535;
            dim3 h_grid((uint32_t)grid_x, 1u, 1u);
            dim3 h_block(128u, 1u, 1u);
            cudaError_t h_err = es_internal::launch_kernel_pdl(
                nc_gemm_4b6b_had128_in_kernel,
                h_grid, h_block, 0, cu_stream, x_c, suh, wx_c, d_row_exp, chunk_rows, k_dim);
            if (h_err != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            a_eff = wx_c;
            re_eff = d_row_exp;
        }

        const bool aligned16 =
            ((((uintptr_t)a_eff) & 15u) == 0u) &&
            ((((uintptr_t)t) & 15u) == 0u);
        const int64_t m128_ctas = (int64_t)((chunk_rows + 127) / 128) * (int64_t)(n_dim / kBn);
        const bool use_bm128 = (m128_ctas >= 376);

        cudaError_t err;
        if (bpw == 4) {
            err = use_bm128
                ? launch_nc_gemm_4b6b<128, 4>(a_eff, t, svh, re_eff, y_c, chunk_rows, k_dim, n_dim, aligned16, cu_stream)
                : launch_nc_gemm_4b6b<64, 4>(a_eff, t, svh, re_eff, y_c, chunk_rows, k_dim, n_dim, aligned16, cu_stream);
        } else {
            err = use_bm128
                ? launch_nc_gemm_4b6b<128, 6>(a_eff, t, svh, re_eff, y_c, chunk_rows, k_dim, n_dim, aligned16, cu_stream)
                : launch_nc_gemm_4b6b<64, 6>(a_eff, t, svh, re_eff, y_c, chunk_rows, k_dim, n_dim, aligned16, cu_stream);
        }
        if (err != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

}  // extern "C"
