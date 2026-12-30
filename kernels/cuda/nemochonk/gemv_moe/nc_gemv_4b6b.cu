#include "es_kernels/nemochonk.h"
#include "common/es_l2_hint.cuh"
#include "common/es_pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <mutex>
#include <stdint.h>

#ifndef ES_NC_GEMV_PROJ_T_DEFINED
#define ES_NC_GEMV_PROJ_T_DEFINED
typedef struct {
    const void* trellis;
    const void* suh_f16;
    const void* svh_f16;
    void*       y_f16;
    int32_t     n_dim;
    int32_t     bpw;
} es_nc_gemv_proj_t;
#endif

namespace {

constexpr int32_t kNcGemvMaxRows = 8;
constexpr int32_t kNcGemvMaxProjs = 4;
constexpr int32_t kNcGemvMaxSplitK = 32;
constexpr int32_t kNcGemvMaxPrewarmSplitK = 32;
constexpr int32_t kNcGemvMaxPools = 2;
constexpr int32_t kNcGemvMaxDevs = 16;
constexpr int32_t kNcGemvTargetCtas = 752;        // 188 SMs * 4 CTAs/SM
constexpr int32_t kNcGemvMinTargetCtas = 564;     // 188 SMs * 3 CTAs/SM
constexpr int32_t kNcGemvRows4MaxSplitK = 8;
constexpr int32_t kNcGemvNoSplitNb = 188;
constexpr int32_t kNcGemvLmHeadDefaultCtas = 752;  // 188 SMs * 4 CTAs/SM
constexpr int32_t kNcGemvSmallSplitMaxBytesNb = 47;
constexpr float   kInvSqrt128 = 0.08838834764831843f;
constexpr float   kSFix = 4.0f * 887.0f / 131072.0f;

struct NcGemvProjDesc {
    const uint32_t* trellis;
    const half*     suh_f16;
    const half*     svh_f16;
    half*           y_f16;
    int32_t         n_dim;
    int32_t         bpw;
};

struct NcGemvProjPack {
    NcGemvProjDesc projs[kNcGemvMaxProjs];
    int32_t nb_off[kNcGemvMaxProjs];
    int32_t total_n;
    int32_t total_nb;
    int32_t num_projs;
};

struct NcGemvRetiredNode {
    void* ptr;
    NcGemvRetiredNode* next;
};

struct NcGemvScratchPool {
    float* partials = nullptr;
    size_t partials_cap_floats = 0;
    int32_t* done = nullptr;
    int32_t done_cap = 0;
    bool pinned_by_graph = false;
    NcGemvRetiredNode* retired = nullptr;
};

static std::mutex g_nc_gemv_scratch_mu;
static NcGemvScratchPool g_nc_gemv_pools[kNcGemvMaxPools][kNcGemvMaxDevs];

static bool nc_stream_is_capturing(cudaStream_t stream, bool* out_capturing) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaError_t err = cudaStreamIsCapturing(stream, &st);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    *out_capturing = (st != cudaStreamCaptureStatusNone);
    return true;
}

static bool nc_get_or_alloc_scratch(
    int32_t pool_id,
    size_t need_floats,
    int32_t need_done,
    bool allow_alloc,
    cudaStream_t stream,
    float** partials_out,
    int32_t** done_out)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kNcGemvMaxDevs) {
        return false;
    }
    if (pool_id < 0 || pool_id >= kNcGemvMaxPools || need_done <= 0) {
        return false;
    }
    bool capturing = false;
    if (!nc_stream_is_capturing(stream, &capturing)) {
        return false;
    }

    std::unique_lock<std::mutex> lock(g_nc_gemv_scratch_mu);
    NcGemvScratchPool& pool = g_nc_gemv_pools[pool_id][dev];

    const bool partials_ok = (pool.partials != nullptr && pool.partials_cap_floats >= need_floats);
    const bool done_ok = (pool.done != nullptr && pool.done_cap >= need_done);
    if (partials_ok && done_ok) {
        if (capturing) {
            pool.pinned_by_graph = true;
        }
        if (partials_out) *partials_out = pool.partials;
        if (done_out) *done_out = pool.done;
        return true;
    }

    if (capturing || !allow_alloc) {
        return false;
    }

    size_t alloc_floats = pool.partials_cap_floats;
    if (!partials_ok) {
        alloc_floats = (need_floats > alloc_floats) ? need_floats : alloc_floats;
        if (alloc_floats < 131072u) alloc_floats = 131072u;
        if (alloc_floats > SIZE_MAX / sizeof(float)) {
            return false;
        }
    }
    int32_t alloc_done = pool.done_cap;
    if (!done_ok) {
        alloc_done = (need_done > alloc_done) ? need_done : alloc_done;
        if (alloc_done < 1024) alloc_done = 1024;
        if ((size_t)alloc_done > SIZE_MAX / sizeof(int32_t)) {
            return false;
        }
    }

    float* new_partials = pool.partials;
    int32_t* new_done = pool.done;
    bool allocated_partials = false;
    bool allocated_done = false;

    if (!partials_ok) {
        if (cudaMalloc(&new_partials, alloc_floats * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        allocated_partials = true;
    }
    if (!done_ok) {
        if (cudaMalloc(&new_done, (size_t)alloc_done * sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (allocated_partials) (void)cudaFree(new_partials);
            return false;
        }
        if (cudaMemsetAsync(new_done, 0, (size_t)alloc_done * sizeof(int32_t), stream) != cudaSuccess) {
            lock.unlock();
            (void)cudaGetLastError();
            bool cap_now = false;
            if (nc_stream_is_capturing(stream, &cap_now) && !cap_now &&
                cudaStreamSynchronize(stream) == cudaSuccess) {
                (void)cudaFree(new_done);
                if (allocated_partials) (void)cudaFree(new_partials);
            }
            (void)cudaGetLastError();
            return false;
        }
        allocated_done = true;
    }

    const bool replacing_old =
        (allocated_partials && pool.partials != nullptr) ||
        (allocated_done && pool.done != nullptr);
    if (replacing_old) {
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            if (allocated_done) (void)cudaFree(new_done);
            if (allocated_partials) (void)cudaFree(new_partials);
            return false;
        }
        if (allocated_partials && pool.partials != nullptr) {
            if (pool.pinned_by_graph) {
                pool.retired = new NcGemvRetiredNode{pool.partials, pool.retired};
            } else {
                (void)cudaFree(pool.partials);
            }
        }
        if (allocated_done && pool.done != nullptr) {
            if (pool.pinned_by_graph) {
                pool.retired = new NcGemvRetiredNode{pool.done, pool.retired};
            } else {
                (void)cudaFree(pool.done);
            }
        }
        pool.pinned_by_graph = false;
    }

    pool.partials = new_partials;
    pool.partials_cap_floats = alloc_floats;
    pool.done = new_done;
    pool.done_cap = alloc_done;

    if (partials_out) *partials_out = pool.partials;
    if (done_out) *done_out = pool.done;
    return true;
}

__device__ __forceinline__ int32_t nc_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void nc_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                 :: "l"(addr), "r"(val)
                 : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

__device__ __forceinline__ float2 nc_decode_mul24_raw_f32x2(uint32_t x0, uint32_t x1) {
    uint32_t p0 = (x0 & 0xffffu) * 0x00DCD12Du;
    uint32_t p1 = (x1 & 0xffffu) * 0x00DCD12Du;
    int32_t q0 = ((int32_t)__dp4a(p0, 0x01010101u, 0u) - 509) >> 2;
    int32_t q1 = ((int32_t)__dp4a(p1, 0x01010101u, 0u) - 509) >> 2;
    // q0, q1 are exact integers in [-128, 127]; kSFix is hoisted once into the FP32 epilogue.
    return make_float2((float)q0, (float)q1);
}

// Fast bpw=4 bit extraction mirroring wide_dq4_prmt paired with nc_decode_mul24_f32x2.
__device__ __forceinline__ void nc_extract_bpw4_words(
    uint32_t b, uint32_t a, uint32_t w[8])
{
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

// Exact bpw=6 even/odd lane bit extraction lives split-half inside nc_decode_and_accum_one_tile.

__device__ __forceinline__ void nc_warp_fwht128_inreg(
    float& v0, float& v1, float& v2, float& v3, int lane)
{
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

__device__ __forceinline__ void nc_warp_load_and_fwht128_row(
    const half* __restrict__ x_row,
    const half* __restrict__ suh_f16,
    bool x_aligned8,
    bool suh_aligned8,
    int kb,
    int lane,
    bool skip_fwht,
    float* __restrict__ sh_out)
{
    const int k_off = kb * 128 + lane * 4;
    float v0, v1, v2, v3;
    if (x_aligned8) {
        const uint2 xq = *reinterpret_cast<const uint2*>(x_row + k_off);
        const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        v0 = xf0.x;
        v1 = xf0.y;
        v2 = xf1.x;
        v3 = xf1.y;
    } else {
        v0 = __half2float(x_row[k_off + 0]);
        v1 = __half2float(x_row[k_off + 1]);
        v2 = __half2float(x_row[k_off + 2]);
        v3 = __half2float(x_row[k_off + 3]);
    }
    if (!skip_fwht) {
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
                v0 *= __half2float(suh_f16[k_off + 0]);
                v1 *= __half2float(suh_f16[k_off + 1]);
                v2 *= __half2float(suh_f16[k_off + 2]);
                v3 *= __half2float(suh_f16[k_off + 3]);
            }
        }
        nc_warp_fwht128_inreg(v0, v1, v2, v3, lane);
    }
    reinterpret_cast<float4*>(sh_out)[lane] = make_float4(v0, v1, v2, v3);
}

__device__ __forceinline__ void nc_warp_had128_svh_store_row(
    const float* __restrict__ sh_in,
    const half* __restrict__ svh_f16,
    half* __restrict__ y_out,
    int n_base,
    bool svh_aligned8,
    bool y_aligned8,
    int lane)
{
    const float4 vf = reinterpret_cast<const float4*>(sh_in)[lane];
    float v0 = vf.x;
    float v1 = vf.y;
    float v2 = vf.z;
    float v3 = vf.w;
    nc_warp_fwht128_inreg(v0, v1, v2, v3, lane);

    const int col = n_base + lane * 4;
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
            v0 *= __half2float(svh_f16[col + 0]);
            v1 *= __half2float(svh_f16[col + 1]);
            v2 *= __half2float(svh_f16[col + 2]);
            v3 *= __half2float(svh_f16[col + 3]);
        }
    }

    if (y_aligned8) {
        const half2 h0 = __floats2half2_rn(v0, v1);
        const half2 h1 = __floats2half2_rn(v2, v3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(y_out + col) = u;
    } else {
        y_out[col + 0] = __float2half_rn(v0);
        y_out[col + 1] = __float2half_rn(v1);
        y_out[col + 2] = __float2half_rn(v2);
        y_out[col + 3] = __float2half_rn(v3);
    }
}

template <int ROWS_TILE>
__device__ __forceinline__ void nc_accum_pair_two_tiles(
    const float* __restrict__ sh_x_buf,
    int x_off,
    float2 f0,
    float2 f1,
    float acc0[ROWS_TILE],
    float acc1[ROWS_TILE])
{
    #pragma unroll
    for (int r = 0; r < ROWS_TILE; ++r) {
        const float2 xv = *reinterpret_cast<const float2*>(sh_x_buf + r * 128 + x_off);
        acc0[r] = __fmaf_rn(xv.x, f0.x, acc0[r]);
        acc0[r] = __fmaf_rn(xv.y, f0.y, acc0[r]);
        acc1[r] = __fmaf_rn(xv.x, f1.x, acc1[r]);
        acc1[r] = __fmaf_rn(xv.y, f1.y, acc1[r]);
    }
}

template <int ROWS_TILE, int BPW>
__device__ __forceinline__ void nc_decode_and_accum_two_tiles(
    const float* __restrict__ sh_x_cur,
    const uint32_t* __restrict__ sh_tile_warp,
    int x_base,
    int lane,
    int prev_lane,
    float acc0[ROWS_TILE],
    float acc1[ROWS_TILE])
{
    constexpr int TILE_U32 = 8 * BPW;
    const uint32_t* __restrict__ t0 = sh_tile_warp;
    const uint32_t* __restrict__ t1 = sh_tile_warp + TILE_U32;
    if constexpr (BPW == 4) {
        uint32_t w0[8], w1[8];
        nc_extract_bpw4_words(t0[lane], t0[prev_lane], w0);
        nc_extract_bpw4_words(t1[lane], t1[prev_lane], w1);
        nc_accum_pair_two_tiles<ROWS_TILE>(
            sh_x_cur, x_base + 0, nc_decode_mul24_raw_f32x2(w0[0], w0[1]),
            nc_decode_mul24_raw_f32x2(w1[0], w1[1]), acc0, acc1);
        nc_accum_pair_two_tiles<ROWS_TILE>(
            sh_x_cur, x_base + 2, nc_decode_mul24_raw_f32x2(w0[2], w0[3]),
            nc_decode_mul24_raw_f32x2(w1[2], w1[3]), acc0, acc1);
        nc_accum_pair_two_tiles<ROWS_TILE>(
            sh_x_cur, x_base + 4, nc_decode_mul24_raw_f32x2(w0[4], w0[5]),
            nc_decode_mul24_raw_f32x2(w1[4], w1[5]), acc0, acc1);
        nc_accum_pair_two_tiles<ROWS_TILE>(
            sh_x_cur, x_base + 6, nc_decode_mul24_raw_f32x2(w0[6], w0[7]),
            nc_decode_mul24_raw_f32x2(w1[6], w1[7]), acc0, acc1);
    } else {
        const int k = lane >> 1;
        const bool even = ((lane & 1) == 0);
        auto load_lo = [&](const uint32_t* __restrict__ tw, uint32_t out[4]) {
            if (even) {
                const uint32_t u0 = tw[(k == 0) ? 47 : (3 * k - 1)];
                const uint32_t u1 = tw[3 * k];
                out[0] = __funnelshift_r(u1, u0, 26);
                out[1] = __funnelshift_r(u1, u0, 20);
                out[2] = u1 >> 14;
                out[3] = u1 >> 8;
            } else {
                const uint32_t u0 = tw[3 * k + 1];
                const uint32_t u1 = tw[3 * k + 2];
                out[0] = u0 >> 10;
                out[1] = u0 >> 4;
                out[2] = __funnelshift_r(u1, u0, 30);
                out[3] = __funnelshift_r(u1, u0, 24);
            }
        };
        auto load_hi = [&](const uint32_t* __restrict__ tw, uint32_t out[4]) {
            if (even) {
                const uint32_t u1 = tw[3 * k];
                const uint32_t u2 = tw[3 * k + 1];
                out[0] = u1 >> 2;
                out[1] = __funnelshift_r(u2, u1, 28);
                out[2] = __funnelshift_r(u2, u1, 22);
                out[3] = u2 >> 16;
            } else {
                const uint32_t u0 = tw[3 * k + 1];
                const uint32_t u1 = tw[3 * k + 2];
                out[0] = __funnelshift_r(u1, u0, 18);
                out[1] = u1 >> 12;
                out[2] = u1 >> 6;
                out[3] = u1;
            }
        };
        uint32_t a[4], b[4];
        load_lo(t0, a);
        load_lo(t1, b);
        nc_accum_pair_two_tiles<ROWS_TILE>(
            sh_x_cur, x_base + 0, nc_decode_mul24_raw_f32x2(a[0], a[1]),
            nc_decode_mul24_raw_f32x2(b[0], b[1]), acc0, acc1);
        nc_accum_pair_two_tiles<ROWS_TILE>(
            sh_x_cur, x_base + 2, nc_decode_mul24_raw_f32x2(a[2], a[3]),
            nc_decode_mul24_raw_f32x2(b[2], b[3]), acc0, acc1);
        load_hi(t0, a);
        load_hi(t1, b);
        nc_accum_pair_two_tiles<ROWS_TILE>(
            sh_x_cur, x_base + 4, nc_decode_mul24_raw_f32x2(a[0], a[1]),
            nc_decode_mul24_raw_f32x2(b[0], b[1]), acc0, acc1);
        nc_accum_pair_two_tiles<ROWS_TILE>(
            sh_x_cur, x_base + 6, nc_decode_mul24_raw_f32x2(a[2], a[3]),
            nc_decode_mul24_raw_f32x2(b[2], b[3]), acc0, acc1);
    }
}

template <int BPW>
__device__ __forceinline__ uint4 nc_prefetch_trellis_pair(
    const uint32_t* __restrict__ trellis,
    int32_t ntiles,
    int32_t nt_base,
    int kb_start,
    int kb_end,
    bool t_aligned16,
    uint64_t l2_pol,
    int lane)
{
    constexpr int TILE_U32 = 8 * BPW;
    constexpr int TILE_U4 = 2 * BPW;
    uint4 pf = make_uint4(0u, 0u, 0u, 0u);
    if (t_aligned16 && kb_start < kb_end && lane < 2 * TILE_U4) {
        const size_t kt_row_stride = (size_t)ntiles * (size_t)TILE_U32;
        const uint32_t* tp0 = trellis + ((size_t)kb_start * 8u * kt_row_stride) +
                              (size_t)nt_base * (size_t)TILE_U32;
        pf = es_ld_evict_first_u32x4(tp0 + lane * 4, l2_pol);
    }
    return pf;
}

template <int ROWS_TILE, int BPW, bool ENABLE_PREFETCH>
__device__ __forceinline__ void nc_compute_block_k_range(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ suh_f16,
    int32_t active_rows,
    int32_t k_dim,
    int32_t ntiles,
    int32_t nt_base,
    int kb_start,
    int kb_end,
    bool skip_fwht,
    bool x_aligned8,
    bool suh_aligned8,
    bool t_aligned16,
    uint64_t l2_pol,
    int warp_id,
    int lane,
    uint4 pf_init,
    float sh_x[2][ROWS_TILE][128],
    uint32_t* __restrict__ sh_tile_warp0,
    uint32_t* __restrict__ sh_tile_warp1,
    float acc0[ROWS_TILE],
    float acc1[ROWS_TILE])
{
    constexpr int TILE_U32 = 8 * BPW;
    constexpr int TILE_U4 = 2 * BPW;
    const int r_base = 8 * (lane >> 4);
    const int prev_lane = (lane - 1) & 31;
    const size_t kt_row_stride = (size_t)ntiles * (size_t)TILE_U32;
    uint4 pf = pf_init;

    #pragma unroll
    for (int r = 0; r < ROWS_TILE; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int buf = kb & 1;
        #pragma unroll 1
        for (int r = warp_id; r < ROWS_TILE; r += 4) {
            if (r < active_rows) {
                nc_warp_load_and_fwht128_row(
                    x_f16 + (size_t)r * (size_t)k_dim,
                    suh_f16,
                    x_aligned8,
                    suh_aligned8,
                    kb,
                    lane,
                    skip_fwht,
                    sh_x[buf][r]);
            }
        }
        __syncthreads();

        const float* sh_x_cur = &sh_x[buf][0][0];
        const uint32_t* tp_base = trellis + ((size_t)kb * 8u * kt_row_stride) + (size_t)nt_base * (size_t)TILE_U32;

        if constexpr (ENABLE_PREFETCH) {
            if (t_aligned16) {
                if (lane < 2 * TILE_U4) {
                    reinterpret_cast<uint4*>(sh_tile_warp0)[lane] = pf;
                }
                #pragma unroll 1
                for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                    const int tbuf = kt_loc & 1;
                    const int x_base = kt_loc * 16 + r_base;
                    uint4 pf_next = make_uint4(0u, 0u, 0u, 0u);
                    if (lane < 2 * TILE_U4) {
                        if (kt_loc + 1 < 8) {
                            const uint32_t* tp_next = tp_base + (size_t)(kt_loc + 1) * kt_row_stride;
                            pf_next = es_ld_evict_first_u32x4(tp_next + lane * 4, l2_pol);
                        } else if (kb + 1 < kb_end) {
                            const uint32_t* tp_next = trellis + ((size_t)(kb + 1) * 8u * kt_row_stride) +
                                                      (size_t)nt_base * (size_t)TILE_U32;
                            pf_next = es_ld_evict_first_u32x4(tp_next + lane * 4, l2_pol);
                        }
                    }
                    __syncwarp();
                    uint32_t* sh_cur = tbuf ? sh_tile_warp1 : sh_tile_warp0;
                    uint32_t* sh_nxt = tbuf ? sh_tile_warp0 : sh_tile_warp1;
                    nc_decode_and_accum_two_tiles<ROWS_TILE, BPW>(
                        sh_x_cur, sh_cur, x_base, lane, prev_lane, acc0, acc1);
                    if (kt_loc + 1 < 8 && lane < 2 * TILE_U4) {
                        reinterpret_cast<uint4*>(sh_nxt)[lane] = pf_next;
                    }
                    pf = pf_next;
                }
            } else {
                #pragma unroll 1
                for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                    const int x_base = kt_loc * 16 + r_base;
                    const uint32_t* tp0 = tp_base + (size_t)kt_loc * kt_row_stride;
                    for (int i = lane; i < 2 * TILE_U32; i += 32) {
                        sh_tile_warp0[i] = __ldcs(tp0 + i);
                    }
                    __syncwarp();
                    nc_decode_and_accum_two_tiles<ROWS_TILE, BPW>(
                        sh_x_cur, sh_tile_warp0, x_base, lane, prev_lane, acc0, acc1);
                    __syncwarp();
                }
            }
        } else {
            (void)pf;
            // Single unified kt_loc loop avoids nvcc duplicating/unrolling the decode body
            // on non-LM-head fused GEMV (keeps rows=1 bandwidth at/above 1,434 GB/s).
            #pragma unroll 1
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int x_base = kt_loc * 16 + r_base;
                const uint32_t* tp0 = tp_base + (size_t)kt_loc * kt_row_stride;
                if (t_aligned16) {
                    if (lane < 2 * TILE_U4) {
                        reinterpret_cast<uint4*>(sh_tile_warp0)[lane] =
                            es_ld_evict_first_u32x4(tp0 + lane * 4, l2_pol);
                    }
                } else {
                    for (int i = lane; i < 2 * TILE_U32; i += 32) {
                        sh_tile_warp0[i] = __ldcs(tp0 + i);
                    }
                }
                __syncwarp();
                nc_decode_and_accum_two_tiles<ROWS_TILE, BPW>(
                    sh_x_cur, sh_tile_warp0, x_base, lane, prev_lane, acc0, acc1);
                __syncwarp();
            }
        }
    }
}

template <int ROWS_TILE, int BPW_MODE>
__global__ __launch_bounds__(128, (BPW_MODE != 4 && ROWS_TILE == 8) ? 4 : 5)
void nc_gemv_4b6b_fused_kernel(
    const half* __restrict__ x_f16,
    NcGemvProjPack pack,
    int32_t active_rows,
    int32_t k_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    constexpr int MAX_TILE_U32 = (BPW_MODE == 4) ? 32 : 48;

    const int global_nb = (int)blockIdx.x;
    const int sk = (int)blockIdx.y;
    const int num_sk = (int)gridDim.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Resolve the single projection owning this n-block (CTA-uniform).
    int proj_idx = 0;
    if (pack.num_projs > 1) {
        if (pack.num_projs >= 4 && global_nb >= pack.nb_off[3]) proj_idx = 3;
        else if (pack.num_projs >= 3 && global_nb >= pack.nb_off[2]) proj_idx = 2;
        else if (global_nb >= pack.nb_off[1]) proj_idx = 1;
    }
    const NcGemvProjDesc proj = pack.projs[proj_idx];
    const int local_nb = global_nb - pack.nb_off[proj_idx];
    const int n_dim = proj.n_dim;
    const int n_base = local_nb * 128;
    const int ntiles = n_dim >> 4;
    const int nt_base = local_nb * 8 + warp_id * 2;

    const int total_kb = k_dim >> 7;
    const int kb_per_sk = (total_kb + num_sk - 1) / num_sk;
    const int kb_start = sk * kb_per_sk;
    int kb_end = (sk + 1) * kb_per_sk;
    if (kb_end > total_kb) kb_end = total_kb;

    alignas(16) __shared__ float sh_x[2][ROWS_TILE][128];
    alignas(16) __shared__ uint32_t sh_tile[4][2 * MAX_TILE_U32];
    __shared__ int sh_is_last;

    const uint64_t l2_pol = es_evict_first_policy();
    const bool x_aligned8 = ((((uintptr_t)x_f16) & 7u) == 0u);
    const bool suh_aligned8 = (proj.suh_f16 != nullptr) && ((((uintptr_t)proj.suh_f16) & 7u) == 0u);
    const bool svh_aligned8 = (proj.svh_f16 != nullptr) && ((((uintptr_t)proj.svh_f16) & 7u) == 0u);
    const bool y_aligned8 = ((((uintptr_t)proj.y_f16) & 7u) == 0u);
    const bool t_aligned16 = ((((uintptr_t)proj.trellis) & 15u) == 0u);

    float acc0[ROWS_TILE];
    float acc1[ROWS_TILE];
    const uint4 pf_zero = make_uint4(0u, 0u, 0u, 0u);

    // Non-LM-head fused GEMV skips reg-bloating decode prefetch (empirical sm_120 ablation)
    // and keeps hoisted kSFix + SMEM staging after es_pdl_wait().
    es_internal::es_pdl_wait();

    if constexpr (BPW_MODE == 4) {
        nc_compute_block_k_range<ROWS_TILE, 4, false>(
            x_f16, proj.trellis, proj.suh_f16, active_rows, k_dim, ntiles, nt_base,
            kb_start, kb_end, false, x_aligned8, suh_aligned8, t_aligned16,
            l2_pol, warp_id, lane, pf_zero, sh_x, sh_tile[warp_id], sh_tile[warp_id], acc0, acc1);
    } else if constexpr (BPW_MODE == 6) {
        nc_compute_block_k_range<ROWS_TILE, 6, false>(
            x_f16, proj.trellis, proj.suh_f16, active_rows, k_dim, ntiles, nt_base,
            kb_start, kb_end, false, x_aligned8, suh_aligned8, t_aligned16,
            l2_pol, warp_id, lane, pf_zero, sh_x, sh_tile[warp_id], sh_tile[warp_id], acc0, acc1);
    } else {
        if (proj.bpw == 4) {
            nc_compute_block_k_range<ROWS_TILE, 4, false>(
                x_f16, proj.trellis, proj.suh_f16, active_rows, k_dim, ntiles, nt_base,
                kb_start, kb_end, false, x_aligned8, suh_aligned8, t_aligned16,
                l2_pol, warp_id, lane, pf_zero, sh_x, sh_tile[warp_id], sh_tile[warp_id], acc0, acc1);
        } else {
            nc_compute_block_k_range<ROWS_TILE, 6, false>(
                x_f16, proj.trellis, proj.suh_f16, active_rows, k_dim, ntiles, nt_base,
                kb_start, kb_end, false, x_aligned8, suh_aligned8, t_aligned16,
                l2_pol, warp_id, lane, pf_zero, sh_x, sh_tile[warp_id], sh_tile[warp_id], acc0, acc1);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_TILE; ++r) {
        acc0[r] = (acc0[r] + __shfl_xor_sync(0xffffffffu, acc0[r], 16)) * kSFix;
        acc1[r] = (acc1[r] + __shfl_xor_sync(0xffffffffu, acc1[r], 16)) * kSFix;
    }
    __syncthreads();

    if (lane < 16) {
        #pragma unroll
        for (int r = 0; r < ROWS_TILE; ++r) {
            if (r < active_rows) {
                sh_x[0][r][warp_id * 32 + lane] = acc0[r];
                sh_x[0][r][warp_id * 32 + 16 + lane] = acc1[r];
            }
        }
    }
    __syncthreads();

    if (splitk_partials != nullptr) {
        const size_t stride_sk = (size_t)active_rows * (size_t)pack.total_n;
        const size_t col_off = (size_t)global_nb * 128u + (size_t)tid;
        for (int r = 0; r < active_rows; ++r) {
            const size_t idx = (size_t)sk * stride_sk + (size_t)r * (size_t)pack.total_n + col_off;
            splitk_partials[idx] = sh_x[0][r][tid];
        }
        __syncthreads();
        if (tid == 0) {
            const int arrived = nc_atom_add_acq_rel_gpu(&splitk_done[global_nb], 1);
            sh_is_last = (arrived == num_sk - 1) ? 1 : 0;
        }
        __syncthreads();
        if (sh_is_last) {
            for (int r = 0; r < active_rows; ++r) {
                const float my_v = sh_x[0][r][tid];
                float sum = 0.0f;
                const size_t r_off = (size_t)r * (size_t)pack.total_n + col_off;
                for (int s = 0; s < num_sk; ++s) {
                    sum += (s == sk) ? my_v : __ldcg(&splitk_partials[(size_t)s * stride_sk + r_off]);
                }
                sh_x[0][r][tid] = sum;
            }
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < ROWS_TILE; ++r) {
                if ((r & 3) == warp_id && r < active_rows) {
                    nc_warp_had128_svh_store_row(
                        sh_x[0][r],
                        proj.svh_f16,
                        proj.y_f16 + (size_t)r * (size_t)n_dim,
                        n_base,
                        svh_aligned8,
                        y_aligned8,
                        lane);
                }
            }
            __syncthreads();
            if (tid == 0) {
                nc_st_release_gpu(&splitk_done[global_nb], 0);
            }
            es_internal::es_pdl_trigger();
        }
    } else {
        #pragma unroll
        for (int r = 0; r < ROWS_TILE; ++r) {
            if ((r & 3) == warp_id && r < active_rows) {
                nc_warp_had128_svh_store_row(
                    sh_x[0][r],
                    proj.svh_f16,
                    proj.y_f16 + (size_t)r * (size_t)n_dim,
                    n_base,
                    svh_aligned8,
                    y_aligned8,
                    lane);
            }
        }
        es_internal::es_pdl_trigger();
    }
}

template <int ROWS_TILE, bool PRE_FWHT>
__global__ __launch_bounds__(128, 5)
void nc_gemv_6b_lmhead_persistent_kernel(
    const half* __restrict__ x_f16,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__ suh_f16,
    const half* __restrict__ svh_f16,
    half* __restrict__ y_f16,
    int32_t active_rows,
    int32_t k_dim,
    int32_t n_dim)
{
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = n_dim >> 7;
    const int ntiles = n_dim >> 4;
    const int total_kb = k_dim >> 7;

    alignas(16) __shared__ float sh_x[2][ROWS_TILE][128];
    alignas(16) __shared__ uint32_t sh_tile[4][2][96];

    const uint64_t l2_pol = es_evict_first_policy();
    const bool x_aligned8 = ((((uintptr_t)x_f16) & 7u) == 0u);
    const bool suh_aligned8 = (!PRE_FWHT) && (suh_f16 != nullptr) && ((((uintptr_t)suh_f16) & 7u) == 0u);
    const bool svh_aligned8 = (svh_f16 != nullptr) && ((((uintptr_t)svh_f16) & 7u) == 0u);
    const bool y_aligned8 = ((((uintptr_t)y_f16) & 7u) == 0u);
    const bool t_aligned16 = ((((uintptr_t)trellis) & 15u) == 0u);

    // Early-prefetch PDL: issue first read-only trellis load ahead of es_pdl_wait() without
    // keeping a second uint4 live across the outer n_block loop (prevents STACK spill at 5 CTAs/SM).
    es_internal::es_pdl_wait();

    for (int n_block = (int)blockIdx.x; n_block < n_blocks; n_block += (int)gridDim.x) {
        const int n_base = n_block * 128;
        const int nt_base = n_block * 8 + warp_id * 2;
        const uint4 pf0 = nc_prefetch_trellis_pair<6>(
            trellis, ntiles, nt_base, 0, total_kb, t_aligned16, l2_pol, lane);

        float acc0[ROWS_TILE];
        float acc1[ROWS_TILE];

        nc_compute_block_k_range<ROWS_TILE, 6, true>(
            x_f16, trellis, suh_f16, active_rows, k_dim, ntiles, nt_base,
            0, total_kb, PRE_FWHT, x_aligned8, suh_aligned8, t_aligned16,
            l2_pol, warp_id, lane, pf0, sh_x, sh_tile[warp_id][0], sh_tile[warp_id][1], acc0, acc1);

        #pragma unroll
        for (int r = 0; r < ROWS_TILE; ++r) {
            acc0[r] = (acc0[r] + __shfl_xor_sync(0xffffffffu, acc0[r], 16)) * kSFix;
            acc1[r] = (acc1[r] + __shfl_xor_sync(0xffffffffu, acc1[r], 16)) * kSFix;
        }
        __syncthreads();

        if (lane < 16) {
            #pragma unroll
            for (int r = 0; r < ROWS_TILE; ++r) {
                if (r < active_rows) {
                    sh_x[0][r][warp_id * 32 + lane] = acc0[r];
                    sh_x[0][r][warp_id * 32 + 16 + lane] = acc1[r];
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = warp_id; r < ROWS_TILE; r += 4) {
            if (r < active_rows) {
                nc_warp_had128_svh_store_row(
                    sh_x[0][r],
                    svh_f16,
                    y_f16 + (size_t)r * (size_t)n_dim,
                    n_base,
                    svh_aligned8,
                    y_aligned8,
                    lane);
            }
        }
        // Barrier before next persistent n_block overwrites sh_x.
        if (n_block + (int)gridDim.x < n_blocks) {
            __syncthreads();
        }
    }

    es_internal::es_pdl_trigger();
}

static int32_t nc_select_split_k(int32_t total_nb, int32_t k_blocks, int32_t rows) {
    if (total_nb >= kNcGemvNoSplitNb || k_blocks < 2) {
        return 1;
    }
    int32_t max_sk = (rows >= 4 && total_nb > kNcGemvSmallSplitMaxBytesNb)
        ? kNcGemvRows4MaxSplitK
        : kNcGemvMaxSplitK;
    if (max_sk > kNcGemvMaxSplitK) max_sk = kNcGemvMaxSplitK;
    // Allow higher split-K when N is small (e.g., Dense_w2: total_nb=24, k_blocks=96)
    // so the grid reaches multi-CTA/SM occupancy instead of stalling on a tail wave.
    const int32_t max_sk_by_k = k_blocks >> 1;
    if (max_sk > max_sk_by_k) max_sk = max_sk_by_k;
    if (max_sk < 1) return 1;

    int32_t best_d = 1;
    int32_t best_dist = (total_nb > kNcGemvTargetCtas)
        ? (total_nb - kNcGemvTargetCtas)
        : (kNcGemvTargetCtas - total_nb);
    bool best_ge_min = (total_nb >= kNcGemvMinTargetCtas);
    bool found_exact_gt1 = false;

    for (int32_t d = 2; d <= max_sk; ++d) {
        if ((k_blocks % d) != 0) continue;
        found_exact_gt1 = true;
        const int32_t ctas = d * total_nb;
        const int32_t dist = (ctas > kNcGemvTargetCtas)
            ? (ctas - kNcGemvTargetCtas)
            : (kNcGemvTargetCtas - ctas);
        const bool ge_min = (ctas >= kNcGemvMinTargetCtas);
        const bool better = (dist < best_dist) ||
            (dist == best_dist && ge_min && !best_ge_min);
        if (better) {
            best_d = d;
            best_dist = dist;
            best_ge_min = ge_min;
        }
    }
    if (found_exact_gt1) {
        return best_d;
    }

    // No exact divisor d in [2..max_sk]: allow zero-empty-CTA splits, preferring minimal waste.
    int32_t best_waste = INT_MAX;
    for (int32_t d = 2; d <= max_sk; ++d) {
        const int32_t kb_per_sk = (k_blocks + d - 1) / d;
        if ((d - 1) * kb_per_sk >= k_blocks) continue;
        const int32_t waste = d * kb_per_sk - k_blocks;
        const int32_t ctas = d * total_nb;
        const int32_t dist = (ctas > kNcGemvTargetCtas)
            ? (ctas - kNcGemvTargetCtas)
            : (kNcGemvTargetCtas - ctas);
        const bool ge_min = (ctas >= kNcGemvMinTargetCtas);
        const bool better =
            (waste < best_waste) ||
            (waste == best_waste && dist < best_dist) ||
            (waste == best_waste && dist == best_dist && ge_min && !best_ge_min);
        if (better) {
            best_d = d;
            best_waste = waste;
            best_dist = dist;
            best_ge_min = ge_min;
        }
    }
    return best_d;
}

template <int ROWS_TILE, int BPW_MODE>
static es_status_t launch_fused_4b6b(
    const half* x_f16,
    const NcGemvProjPack& pack,
    int32_t rows,
    int32_t k_dim,
    int32_t pool_id,
    cudaStream_t stream)
{
    const int total_nb = pack.total_nb;
    const int k_blocks = k_dim >> 7;
    const int split_k = nc_select_split_k(total_nb, k_blocks, rows);

    float* partials = nullptr;
    int32_t* done_ctr = nullptr;
    if (split_k > 1) {
        if ((size_t)split_k > SIZE_MAX / (size_t)rows) return ES_ERR_INVALID_ARG;
        const size_t sr = (size_t)split_k * (size_t)rows;
        if (sr > SIZE_MAX / (size_t)pack.total_n) return ES_ERR_INVALID_ARG;
        const size_t need_floats = sr * (size_t)pack.total_n;
        if (!nc_get_or_alloc_scratch(pool_id, need_floats, total_nb, true, stream, &partials, &done_ctr)) {
            return ES_ERR_CUDA;
        }
    }

    dim3 grid((uint32_t)total_nb, (uint32_t)split_k, 1u);
    dim3 block(128u, 1u, 1u);
    cudaError_t err = es_internal::launch_kernel_pdl(
        nc_gemv_4b6b_fused_kernel<ROWS_TILE, BPW_MODE>,
        grid, block, 0, stream,
        x_f16, pack, rows, k_dim, partials, done_ctr);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

template <int BPW_MODE>
static es_status_t dispatch_rows_fused(
    const half* x_f16,
    const NcGemvProjPack& pack,
    int32_t rows,
    int32_t k_dim,
    int32_t pool_id,
    cudaStream_t stream)
{
    if (rows == 1) return launch_fused_4b6b<1, BPW_MODE>(x_f16, pack, rows, k_dim, pool_id, stream);
    if (rows == 2) return launch_fused_4b6b<2, BPW_MODE>(x_f16, pack, rows, k_dim, pool_id, stream);
    if (rows <= 4) return launch_fused_4b6b<4, BPW_MODE>(x_f16, pack, rows, k_dim, pool_id, stream);
    if (rows <= 6) return launch_fused_4b6b<6, BPW_MODE>(x_f16, pack, rows, k_dim, pool_id, stream);
    return launch_fused_4b6b<8, BPW_MODE>(x_f16, pack, rows, k_dim, pool_id, stream);
}

template <bool PRE_FWHT>
static es_status_t dispatch_rows_lmhead_6b(
    const half* x_f16,
    const uint32_t* trellis,
    const half* suh_f16,
    const half* svh_f16,
    half* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t grid_ctas,
    cudaStream_t stream)
{
    dim3 grid((uint32_t)grid_ctas, 1u, 1u);
    dim3 block(128u, 1u, 1u);
    cudaError_t err;
    if (rows == 1) {
        err = es_internal::launch_kernel_pdl(
            nc_gemv_6b_lmhead_persistent_kernel<1, PRE_FWHT>,
            grid, block, 0, stream, x_f16, trellis, suh_f16, svh_f16, y_f16, rows, k_dim, n_dim);
    } else if (rows == 2) {
        err = es_internal::launch_kernel_pdl(
            nc_gemv_6b_lmhead_persistent_kernel<2, PRE_FWHT>,
            grid, block, 0, stream, x_f16, trellis, suh_f16, svh_f16, y_f16, rows, k_dim, n_dim);
    } else if (rows <= 4) {
        err = es_internal::launch_kernel_pdl(
            nc_gemv_6b_lmhead_persistent_kernel<4, PRE_FWHT>,
            grid, block, 0, stream, x_f16, trellis, suh_f16, svh_f16, y_f16, rows, k_dim, n_dim);
    } else if (rows <= 6) {
        err = es_internal::launch_kernel_pdl(
            nc_gemv_6b_lmhead_persistent_kernel<6, PRE_FWHT>,
            grid, block, 0, stream, x_f16, trellis, suh_f16, svh_f16, y_f16, rows, k_dim, n_dim);
    } else {
        err = es_internal::launch_kernel_pdl(
            nc_gemv_6b_lmhead_persistent_kernel<8, PRE_FWHT>,
            grid, block, 0, stream, x_f16, trellis, suh_f16, svh_f16, y_f16, rows, k_dim, n_dim);
    }
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" {

es_status_t es_nc_gemv_4b6b_prewarm_scratch(
    int32_t max_rows,
    int32_t max_sum_n,
    int32_t max_splitk,
    es_stream_t stream)
{
    if (max_rows < 1 || max_rows > kNcGemvMaxRows ||
        max_sum_n <= 0 || (max_sum_n & 127) != 0 ||
        max_splitk < 1 || max_splitk > kNcGemvMaxPrewarmSplitK) {
        return ES_ERR_INVALID_ARG;
    }
    if ((size_t)max_splitk > SIZE_MAX / (size_t)max_rows) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t sr = (size_t)max_splitk * (size_t)max_rows;
    if (sr > (SIZE_MAX / sizeof(float)) / (size_t)max_sum_n) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t need_floats = sr * (size_t)max_sum_n;
    const int32_t need_done = max_sum_n >> 7;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    for (int32_t pool_id = 0; pool_id < kNcGemvMaxPools; ++pool_id) {
        if (!nc_get_or_alloc_scratch(pool_id, need_floats, need_done, true, cu_stream, nullptr, nullptr)) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}

es_status_t es_nc_gemv_4b6b_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bpw,
    int32_t pool_id,
    es_stream_t stream)
{
    if (rows < 0 || rows > kNcGemvMaxRows ||
        k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 127) != 0 || (n_dim & 127) != 0 ||
        (bpw != 4 && bpw != 6) ||
        (pool_id != 0 && pool_id != 1)) {
        return ES_ERR_INVALID_ARG;
    }
    if (!x_f16 || !trellis || !y_f16) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return ES_OK;
    }

    NcGemvProjPack pack{};
    pack.projs[0].trellis = reinterpret_cast<const uint32_t*>(trellis);
    pack.projs[0].suh_f16 = reinterpret_cast<const half*>(suh_f16);
    pack.projs[0].svh_f16 = reinterpret_cast<const half*>(svh_f16);
    pack.projs[0].y_f16 = reinterpret_cast<half*>(y_f16);
    pack.projs[0].n_dim = n_dim;
    pack.projs[0].bpw = bpw;
    pack.nb_off[0] = 0;
    pack.total_n = n_dim;
    pack.total_nb = n_dim >> 7;
    pack.num_projs = 1;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const half* x = reinterpret_cast<const half*>(x_f16);
    if (bpw == 4) {
        return dispatch_rows_fused<4>(x, pack, rows, k_dim, pool_id, cu_stream);
    }
    return dispatch_rows_fused<6>(x, pack, rows, k_dim, pool_id, cu_stream);
}

es_status_t es_nc_gemv_4b6b_fused_f16(
    const void* x_f16,
    const es_nc_gemv_proj_t* projs,
    int32_t num_projs,
    int32_t rows,
    int32_t k_dim,
    int32_t pool_id,
    es_stream_t stream)
{
    if (!x_f16 || !projs ||
        num_projs < 1 || num_projs > kNcGemvMaxProjs ||
        rows < 0 || rows > kNcGemvMaxRows ||
        k_dim <= 0 || (k_dim & 127) != 0 ||
        (pool_id != 0 && pool_id != 1)) {
        return ES_ERR_INVALID_ARG;
    }

    NcGemvProjPack pack{};
    int64_t total_n = 0;
    int64_t total_nb = 0;
    bool has_4b = false;
    bool has_6b = false;

    for (int32_t i = 0; i < num_projs; ++i) {
        const es_nc_gemv_proj_t& p = projs[i];
        if (!p.trellis || !p.y_f16 ||
            p.n_dim <= 0 || (p.n_dim & 127) != 0 ||
            (p.bpw != 4 && p.bpw != 6)) {
            return ES_ERR_INVALID_ARG;
        }
        if (total_n + (int64_t)p.n_dim > INT32_MAX) {
            return ES_ERR_INVALID_ARG;
        }
        pack.projs[i].trellis = reinterpret_cast<const uint32_t*>(p.trellis);
        pack.projs[i].suh_f16 = reinterpret_cast<const half*>(p.suh_f16);
        pack.projs[i].svh_f16 = reinterpret_cast<const half*>(p.svh_f16);
        pack.projs[i].y_f16 = reinterpret_cast<half*>(p.y_f16);
        pack.projs[i].n_dim = p.n_dim;
        pack.projs[i].bpw = p.bpw;
        pack.nb_off[i] = (int32_t)total_nb;
        total_n += (int64_t)p.n_dim;
        total_nb += (int64_t)(p.n_dim >> 7);
        if (p.bpw == 4) has_4b = true;
        else has_6b = true;
    }
    if (rows == 0) {
        return ES_OK;
    }

    pack.total_n = (int32_t)total_n;
    pack.total_nb = (int32_t)total_nb;
    pack.num_projs = num_projs;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const half* x = reinterpret_cast<const half*>(x_f16);
    if (has_4b && !has_6b) {
        return dispatch_rows_fused<4>(x, pack, rows, k_dim, pool_id, cu_stream);
    }
    if (has_6b && !has_4b) {
        return dispatch_rows_fused<6>(x, pack, rows, k_dim, pool_id, cu_stream);
    }
    return dispatch_rows_fused<0>(x, pack, rows, k_dim, pool_id, cu_stream);
}

es_status_t es_nc_gemv_6b_lmhead_persistent_f16(
    const void* x_f16,
    const void* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t grid_ctas,
    es_stream_t stream)
{
    if (rows < 0 || rows > kNcGemvMaxRows ||
        k_dim <= 0 || n_dim <= 0 ||
        (k_dim & 127) != 0 || (n_dim & 127) != 0 ||
        grid_ctas < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (!x_f16 || !trellis || !y_f16) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return ES_OK;
    }

    const int32_t n_blocks = n_dim >> 7;
    int32_t ctas = (grid_ctas == 0) ? kNcGemvLmHeadDefaultCtas : grid_ctas;
    if (ctas > n_blocks) ctas = n_blocks;
    if (ctas < 1) ctas = 1;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const half* x = reinterpret_cast<const half*>(x_f16);
    const uint32_t* t = reinterpret_cast<const uint32_t*>(trellis);
    const half* suh = reinterpret_cast<const half*>(suh_f16);
    const half* svh = reinterpret_cast<const half*>(svh_f16);
    half* y = reinterpret_cast<half*>(y_f16);

    if (suh == nullptr) {
        return dispatch_rows_lmhead_6b<true>(x, t, nullptr, svh, y, rows, k_dim, n_dim, ctas, cu_stream);
    }
    return dispatch_rows_lmhead_6b<false>(x, t, suh, svh, y, rows, k_dim, n_dim, ctas, cu_stream);
}

}  // extern "C"

namespace {

template <int ROWS_TILE, bool ALIGNED16>
__global__ __launch_bounds__(128)
void nc_gemv_dense_pair_f16_kernel(
    const half* __restrict__ x_f16,
    const half* __restrict__ w_a_f16,
    half* __restrict__ y_a_f16,
    int32_t n_a,
    const half* __restrict__ w_b_f16,
    half* __restrict__ y_b_f16,
    int32_t n_b,
    int32_t active_rows,
    int32_t k_dim)
{
    const int global_col = (int)blockIdx.x;
    const bool is_b = (global_col >= n_a);
    const int col = is_b ? (global_col - n_a) : global_col;
    const int out_n = is_b ? n_b : n_a;
    const half* __restrict__ w_row = (is_b ? w_b_f16 : w_a_f16) + (size_t)col * (size_t)k_dim;
    half* __restrict__ y_base = is_b ? y_b_f16 : y_a_f16;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float acc[ROWS_TILE];
    #pragma unroll
    for (int r = 0; r < ROWS_TILE; ++r) {
        acc[r] = 0.0f;
    }

    if constexpr (ALIGNED16) {
        const int k_vec = k_dim >> 3;
        const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w_row);
        uint4 w_pf = (tid < k_vec) ? __ldg(wv + tid) : make_uint4(0u, 0u, 0u, 0u);
        es_internal::es_pdl_wait();
        for (int idx = tid; idx < k_vec; idx += 128) {
            const uint4 wq = w_pf;
            if (idx + 128 < k_vec) {
                w_pf = __ldg(wv + idx + 128);
            }
            const float2 wf0 = __half22float2(*reinterpret_cast<const half2*>(&wq.x));
            const float2 wf1 = __half22float2(*reinterpret_cast<const half2*>(&wq.y));
            const float2 wf2 = __half22float2(*reinterpret_cast<const half2*>(&wq.z));
            const float2 wf3 = __half22float2(*reinterpret_cast<const half2*>(&wq.w));
            #pragma unroll
            for (int r = 0; r < ROWS_TILE; ++r) {
                if (r < active_rows) {
                    const uint4 xq = __ldg(reinterpret_cast<const uint4*>(
                        x_f16 + (size_t)r * (size_t)k_dim) + idx);
                    const float2 xf0 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
                    const float2 xf1 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
                    const float2 xf2 = __half22float2(*reinterpret_cast<const half2*>(&xq.z));
                    const float2 xf3 = __half22float2(*reinterpret_cast<const half2*>(&xq.w));
                    acc[r] = __fmaf_rn(xf0.x, wf0.x, acc[r]);
                    acc[r] = __fmaf_rn(xf0.y, wf0.y, acc[r]);
                    acc[r] = __fmaf_rn(xf1.x, wf1.x, acc[r]);
                    acc[r] = __fmaf_rn(xf1.y, wf1.y, acc[r]);
                    acc[r] = __fmaf_rn(xf2.x, wf2.x, acc[r]);
                    acc[r] = __fmaf_rn(xf2.y, wf2.y, acc[r]);
                    acc[r] = __fmaf_rn(xf3.x, wf3.x, acc[r]);
                    acc[r] = __fmaf_rn(xf3.y, wf3.y, acc[r]);
                }
            }
        }
    } else {
        es_internal::es_pdl_wait();
        for (int k = tid; k < k_dim; k += 128) {
            const float wv = __half2float(__ldg(w_row + k));
            #pragma unroll
            for (int r = 0; r < ROWS_TILE; ++r) {
                if (r < active_rows) {
                    const float xv = __half2float(__ldg(x_f16 + (size_t)r * (size_t)k_dim + k));
                    acc[r] = __fmaf_rn(xv, wv, acc[r]);
                }
            }
        }
    }

    __shared__ float sh_sum[ROWS_TILE][4];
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
                sh_sum[r][warp_id] = v;
            }
        }
    }
    __syncthreads();

    if (tid < active_rows) {
        const float sum = sh_sum[tid][0] + sh_sum[tid][1] + sh_sum[tid][2] + sh_sum[tid][3];
        y_base[(size_t)tid * (size_t)out_n + (size_t)col] = __float2half_rn(sum);
    }
    es_internal::es_pdl_trigger();
}

template <int ROWS_TILE>
static es_status_t launch_dense_pair_f16(
    const half* x_f16,
    const half* w_a_f16, half* y_a_f16, int32_t n_a,
    const half* w_b_f16, half* y_b_f16, int32_t n_b,
    int32_t rows, int32_t k_dim, bool aligned16, cudaStream_t stream)
{
    dim3 grid((uint32_t)(n_a + n_b), 1u, 1u);
    dim3 block(128u, 1u, 1u);
    cudaError_t err;
    if (aligned16) {
        err = es_internal::launch_kernel_pdl(
            nc_gemv_dense_pair_f16_kernel<ROWS_TILE, true>,
            grid, block, 0, stream, x_f16, w_a_f16, y_a_f16, n_a, w_b_f16, y_b_f16, n_b, rows, k_dim);
    } else {
        err = es_internal::launch_kernel_pdl(
            nc_gemv_dense_pair_f16_kernel<ROWS_TILE, false>,
            grid, block, 0, stream, x_f16, w_a_f16, y_a_f16, n_a, w_b_f16, y_b_f16, n_b, rows, k_dim);
    }
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" {

// Fused 2-way FP16 dense GEMV sharing input x_f16 ([rows, k_dim]) in 1 launch with
// zero split-K scratch or finalize kernel. Weights are row-major [n, k_dim].
es_status_t es_nc_gemv_dense_pair_f16(
    const void* x_f16,
    const void* w_a_f16, void* y_a_f16, int32_t n_a,
    const void* w_b_f16, void* y_b_f16, int32_t n_b,
    int32_t rows, int32_t k_dim,
    es_stream_t stream)
{
    if (!x_f16 || !w_a_f16 || !y_a_f16 || !w_b_f16 || !y_b_f16 ||
        rows < 0 || rows > kNcGemvMaxRows ||
        k_dim <= 0 || n_a <= 0 || n_b <= 0 ||
        (int64_t)n_a + (int64_t)n_b > INT32_MAX) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return ES_OK;
    }

    const half* x = reinterpret_cast<const half*>(x_f16);
    const half* wa = reinterpret_cast<const half*>(w_a_f16);
    half* ya = reinterpret_cast<half*>(y_a_f16);
    const half* wb = reinterpret_cast<const half*>(w_b_f16);
    half* yb = reinterpret_cast<half*>(y_b_f16);
    const bool aligned16 =
        ((k_dim & 7) == 0) &&
        (((((uintptr_t)x) | ((uintptr_t)wa) | ((uintptr_t)wb)) & 15u) == 0u);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (rows == 1) return launch_dense_pair_f16<1>(x, wa, ya, n_a, wb, yb, n_b, rows, k_dim, aligned16, cu_stream);
    if (rows == 2) return launch_dense_pair_f16<2>(x, wa, ya, n_a, wb, yb, n_b, rows, k_dim, aligned16, cu_stream);
    if (rows <= 4) return launch_dense_pair_f16<4>(x, wa, ya, n_a, wb, yb, n_b, rows, k_dim, aligned16, cu_stream);
    if (rows <= 6) return launch_dense_pair_f16<6>(x, wa, ya, n_a, wb, yb, n_b, rows, k_dim, aligned16, cu_stream);
    return launch_dense_pair_f16<8>(x, wa, ya, n_a, wb, yb, n_b, rows, k_dim, aligned16, cu_stream);
}

}  // extern "C"
