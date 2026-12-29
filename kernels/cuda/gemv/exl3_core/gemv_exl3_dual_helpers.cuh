#pragma once

#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "gemv/exl3_wide/gemv_wide_common.cuh"
#include "common/es_l2_hint.cuh"
#include <atomic>
#include <cstdio>
#include <mutex>

namespace es_dual_detail {

constexpr int kDualMaxStreams = 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t dual_pdl_prefetch_u4(
    const uint32_t* ptr, uint64_t l2_pol)
{
    uint4 v;
#if ES_USE_L2_CACHE_HINT
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 "
        "{%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(static_cast<unsigned long long>(l2_pol))
        : "memory");
#else
    (void)l2_pol;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
        : "memory");
#endif
    uint32_t tag = (v.x ^ v.y) ^ (v.z ^ v.w);
    asm volatile("" : "+r"(tag) :: "memory");
    return tag;
}

__device__ __forceinline__ void dual_pdl_prefetch_dense(
    const half* __restrict__ w_da, half* __restrict__ y_da, int32_t n_da,
    const half* __restrict__ w_db, half* __restrict__ y_db, int32_t n_db,
    int32_t k_dim, int32_t dense_blk)
{
    uint32_t pf_tag = 0u;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int col = dense_blk * 4 + warp;
    if (warp < 4 && col < n_da + n_db && (lane << 3) + 8 <= k_dim) {
        const bool is_db = (col >= n_da);
        const half* w_base = is_db ? w_db : w_da;
        const int local_col = is_db ? (col - n_da) : col;
        if (w_base != nullptr) {
            const half* w_row = w_base + (size_t)local_col * (size_t)k_dim;
            if ((((uintptr_t)w_row) & 15u) == 0u) {
                pf_tag = dual_pdl_prefetch_u4(
                    reinterpret_cast<const uint32_t*>(w_row) + lane * 4,
                    es_evict_first_policy());
            }
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        (void)y_db;
        y_da[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
}

__device__ __forceinline__ void dual_pdl_prefetch_trellis(
    const uint32_t* __restrict__ B32, half* __restrict__ Y_sink,
    int32_t k_dim, int32_t k_start, int32_t k_end,
    int32_t n_dim, int32_t nt_base, int32_t bits_val)
{
    uint32_t pf_tag = 0u;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int ntiles = n_dim >> 4;
    const int kt0 = (k_start >> 4) + warp;
    const int pf_bits = (bits_val >= 3 && bits_val <= 6) ? bits_val : 8;
    const int tile_u32 = 8 * pf_bits;
    if (kt0 < (k_end >> 4) && nt_base + 8 <= ntiles &&
        bits_val >= 3 && bits_val <= 8 && (((uintptr_t)B32) & 15u) == 0u) {
        const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * tile_u32;
        pf_tag = dual_pdl_prefetch_u4(bp0 + lane * 4, es_evict_first_policy());
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y_sink[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
}
#endif

inline bool dual_bpw_wide_ok(int32_t b) {
    return b == 3 || b == 4 || b == 5 || b == 6 || b == 8;
}

struct DualHadXSlot {
    cudaStream_t stream = nullptr;
    half* ptr = nullptr;
    bool assigned = false;
};

struct DualHadXDevPool {
    bool ready = false;
    DualHadXSlot slots[kDualMaxStreams] = {};
};

inline std::mutex& dual_had_x_group_mu() {
    static std::mutex s_mu;
    return s_mu;
}

inline DualHadXDevPool (&dual_had_x_group_pools())[16] {
    static DualHadXDevPool s_pool[16];
    return s_pool;
}

static inline void release_dual_had_x_group_scratch(cudaStream_t stream) {
    if (!stream) return;
    std::lock_guard<std::mutex> lock(dual_had_x_group_mu());
    DualHadXDevPool (&pools)[16] = dual_had_x_group_pools();
    for (int dev = 0; dev < 16; ++dev) {
        DualHadXDevPool& pool = pools[dev];
        if (!pool.ready) continue;
        for (int i = 0; i < kDualMaxStreams; ++i) {
            if (pool.slots[i].assigned && pool.slots[i].stream == stream) {
                pool.slots[i].assigned = false;
                pool.slots[i].stream = nullptr;
            }
        }
    }
}

static inline cudaError_t get_dual_had_x_group_scratch(cudaStream_t stream, half** out_ptr) {
    *out_ptr = nullptr;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess || dev < 0 || dev >= 16) {
        fprintf(
            stderr, "[gemv_exl3_dual] cudaGetDevice failed (dev=%d): %s\n",
            dev, cudaGetErrorString(err));
        return (err != cudaSuccess) ? err : cudaErrorInvalidDevice;
    }
    // Capture-safe per-stream slots: the whole slot pool is allocated outside
    // capture (prewarmed on first eager use). A captured stream takes an unassigned
    // prewarmed slot, so no cudaMalloc happens during capture and concurrent
    // streams/graphs never alias the same buffer.
    std::lock_guard<std::mutex> lock(dual_had_x_group_mu());
    DualHadXDevPool& pool = dual_had_x_group_pools()[dev];
    if (!pool.ready) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        err = cudaStreamIsCapturing(stream, &cap);
        if (err != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
            }
            fprintf(
                stderr, "[gemv_exl3_dual] refusing had_x_group pool allocation during capture (dev=%d)\n",
                dev);
            return (err != cudaSuccess) ? err : cudaErrorStreamCaptureUnsupported;
        }
        const size_t bytes = es_internal::HAD_X_GROUP_SCRATCH_CAP * sizeof(half);
        for (int i = 0; i < kDualMaxStreams; ++i) {
            err = cudaMalloc(&pool.slots[i].ptr, bytes);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                fprintf(
                    stderr, "[gemv_exl3_dual] cudaMalloc(had_x_group pool, %zu) failed: %s\n",
                    bytes, cudaGetErrorString(err));
                for (int j = 0; j < i; ++j) {
                    if (pool.slots[j].ptr) (void)cudaFree(pool.slots[j].ptr);
                    pool.slots[j] = {};
                }
                return err;
            }
        }
        pool.ready = true;
    }
    int free_idx = -1;
    for (int i = 0; i < kDualMaxStreams; ++i) {
        if (pool.slots[i].assigned && pool.slots[i].stream == stream) {
            *out_ptr = pool.slots[i].ptr;
            return cudaSuccess;
        }
        if (!pool.slots[i].assigned && free_idx < 0) {
            free_idx = i;
        }
    }
    if (free_idx < 0) {
        fprintf(
            stderr, "[gemv_exl3_dual] had_x_group slot table full (max=%d, dev=%d)\n",
            kDualMaxStreams, dev);
        return cudaErrorInvalidResourceHandle;
    }
    pool.slots[free_idx].assigned = true;
    pool.slots[free_idx].stream = stream;
    *out_ptr = pool.slots[free_idx].ptr;
    return cudaSuccess;
}

static inline int get_dual_sm_count() {
    static std::atomic<int> cached[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return 128;
    }
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v > 0) {
        return v;
    }
    int sm = 0;
    const bool ok =
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0;
    v = ok ? sm : 128;
    cached[dev].store(v, std::memory_order_relaxed);
    return v;
}

__device__ __forceinline__ void dual_compute_k_range(
    int32_t k_dim, int k_shift, bool use_splitk, int32_t& k_start, int32_t& k_end)
{
    k_start = 0;
    k_end = k_dim;
    if (use_splitk) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int num_units = k_dim >> k_shift;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = (sk * u_per_sk) << k_shift;
        k_end = ((sk + 1) * u_per_sk) << k_shift;
        if (k_end > k_dim) {
            k_end = k_dim;
        }
    }
}

__device__ __forceinline__ int32_t dual_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t old;
    asm volatile(
        "atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
        : "=r"(old)
        : "l"(addr), "r"(val)
        : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void dual_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile(
        "st.global.release.gpu.s32 [%0], %1;\n"
        :: "l"(addr), "r"(val)
        : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

template <int MAX_R>
__device__ __forceinline__ void dual_dense_ab_cta_compute_impl(
    const half* __restrict__ X_orig,
    const half* __restrict__ w_da, half* __restrict__ y_da, int32_t n_da,
    const half* __restrict__ w_db, half* __restrict__ y_db, int32_t n_db,
    int32_t rows, int32_t k_dim, int32_t dense_blk)
{
    const int warp = (int)threadIdx.x >> 5;
    if (warp >= 4) {
        return;
    }
    const int col = dense_blk * 4 + warp;
    if (col >= n_da + n_db) {
        return;
    }
    const int lane = (int)threadIdx.x & 31;
    const bool is_db = (col >= n_da);
    const int local_col = is_db ? (col - n_da) : col;
    const half* w_row = (is_db ? w_db : w_da) + (size_t)local_col * (size_t)k_dim;
    half* y_base = is_db ? y_db : y_da;
    const int32_t y_stride = is_db ? n_db : n_da;
    const uint4* w_v = reinterpret_cast<const uint4*>(w_row);
    const int k_vec = k_dim >> 3;

    float acc[MAX_R];
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        acc[r] = 0.0f;
    }

    for (int kv = lane; kv < k_vec; kv += 32) {
        const uint4 wv = __ldg(w_v + kv);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (r < rows) {
                const uint4* x_ptr =
                    reinterpret_cast<const uint4*>(X_orig + (size_t)r * (size_t)k_dim);
                const uint4 xv = x_ptr[kv];
                const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                float a = acc[r];
                a = fmaf(x0.x, w0.x, a);
                a = fmaf(x0.y, w0.y, a);
                a = fmaf(x1.x, w1.x, a);
                a = fmaf(x1.y, w1.y, a);
                a = fmaf(x2.x, w2.x, a);
                a = fmaf(x2.y, w2.y, a);
                a = fmaf(x3.x, w3.x, a);
                a = fmaf(x3.y, w3.y, a);
                acc[r] = a;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        if (r < rows) {
            float a = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_xor_sync(0xffffffffu, a, off);
            }
            if (lane == 0) {
                y_base[(size_t)r * (size_t)y_stride + local_col] = __float2half_rn(a);
            }
        }
    }
}

__device__ __forceinline__ void dual_dense_ab_cta_compute(
    const half* __restrict__ X_orig,
    const half* __restrict__ w_da, half* __restrict__ y_da, int32_t n_da,
    const half* __restrict__ w_db, half* __restrict__ y_db, int32_t n_db,
    int32_t rows, int32_t k_dim, int32_t dense_blk)
{
    if (rows == 1) {
        dual_dense_ab_cta_compute_impl<1>(
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db, 1, k_dim, dense_blk);
    } else if (rows <= 8) {
        dual_dense_ab_cta_compute_impl<8>(
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db, rows, k_dim, dense_blk);
    } else {
        dual_dense_ab_cta_compute_impl<16>(
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db, rows, k_dim, dense_blk);
    }
}

__device__ __forceinline__ void dual_fast_wide_splitk_epilogue(
    const float* __restrict__ sh_out, const half* __restrict__ svh, half* __restrict__ Y_out,
    int32_t n0, size_t total_n, size_t col_base,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done)
{
    const int lane = threadIdx.x & 31;
    const int sk = (int)blockIdx.y;
    const int c = lane * 4;
    float v0 = sh_out[c + 0];
    float v1 = sh_out[c + 1];
    float v2 = sh_out[c + 2];
    float v3 = sh_out[c + 3];
    reinterpret_cast<float4*>(splitk_partials + (size_t)sk * total_n + col_base)[lane] =
        make_float4(v0, v1, v2, v3);
    if (splitk_done != nullptr) {
        __threadfence();
        __syncwarp();
        int arrived = 0;
        if (lane == 0) {
            arrived = dual_atom_add_acq_rel_gpu(&splitk_done[blockIdx.x], 1);
        }
        const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == (int)gridDim.y - 1);
        if (is_last) {
            const int num_sk = (int)gridDim.y;
            const float4 my_v = make_float4(v0, v1, v2, v3);
            v0 = 0.0f;
            v1 = 0.0f;
            v2 = 0.0f;
            v3 = 0.0f;
            for (int s = 0; s < num_sk; ++s) {
                const float4* src = reinterpret_cast<const float4*>(
                    splitk_partials + (size_t)s * total_n + col_base);
                float4 part = (s == sk) ? my_v : __ldcg(src + lane);
                v0 += part.x;
                v1 += part.y;
                v2 += part.z;
                v3 += part.w;
            }
            es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
            es_store_128_half_warp(Y_out + n0, outv, lane);
            __syncwarp();
            if (lane == 0) {
                dual_st_release_gpu(&splitk_done[blockIdx.x], 0);
            }
        }
    }
}

template <int bits, int cb>
__device__ __forceinline__ void dual_l1_mr_load_and_dq_tile(
    const uint32_t* __restrict__ tp, int lane, uint64_t l2_pol, half2 f0[2], half2 f1[2])
{
    if constexpr (bits == 3) {
        uint32_t w0 = (lane < 24) ? es_ld_evict_first_u32(tp + lane, l2_pol) : 0u;
        es_dq_shfl<3, cb>(w0, lane, f0, f1);
    } else if constexpr (bits == 4) {
        uint32_t w0 = es_ld_evict_first_u32(tp + lane, l2_pol);
        es_dq_shfl<4, cb>(w0, lane, f0, f1);
    } else if constexpr (bits == 5) {
        uint32_t w0 = es_ld_evict_first_u32(tp + lane, l2_pol);
        uint32_t w1 = (lane < 8) ? es_ld_evict_first_u32(tp + 32 + lane, l2_pol) : 0u;
        es_dq5_shfl<cb>(w0, w1, lane, f0, f1);
    } else if constexpr (bits == 6) {
        uint32_t w0 = es_ld_evict_first_u32(tp + lane, l2_pol);
        uint32_t w1 = (lane < 16) ? es_ld_evict_first_u32(tp + 32 + lane, l2_pol) : 0u;
        int i0 = (48 * lane + 1526) >> 5;
        if (i0 >= 48) {
            i0 -= 48;
        }
        int i1 = (i0 == 47) ? 0 : i0 + 1;
        int i2 = (i1 == 47) ? 0 : i1 + 1;
        int r = (lane & 1) ? 6 : 22;
        auto shfl_w = [&](int idx) -> uint32_t {
            uint32_t a = __shfl_sync(0xffffffffu, w0, idx & 31);
            uint32_t b = __shfl_sync(0xffffffffu, w1, idx & 31);
            return (idx < 32) ? a : b;
        };
        es_dq6_from_words<cb>(shfl_w(i0), shfl_w(i1), shfl_w(i2), r, f0, f1);
    } else {
        uint32_t u1 = es_ld_evict_first_u32(tp + lane * 2, l2_pol);
        uint32_t u2 = es_ld_evict_first_u32(tp + lane * 2 + 1, l2_pol);
        uint32_t u0 = __shfl_sync(0xffffffffu, u2, (lane + 31) & 31);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = u2 & 0xffffu;
        ES_BFE16_IMM(w6, u2, 8);
        ES_BFE16_IMM(w5, u2, 16);
        ES_FSHF_IMM(w4, u2, u1, 24);
        w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        ES_BFE16_IMM(w2, u1, 8);
        ES_BFE16_IMM(w1, u1, 16);
        ES_FSHF_IMM(w0, u1, u0, 24);
        w0 &= 0xffffu;
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    }
}

template <int bits, int cb, int MAX_ROWS>
__device__ __forceinline__ void dual_l1_mr_compute_core(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t nt_base,
    int32_t k_start, int32_t k_end, float acc0[MAX_ROWS][2], float acc1[MAX_ROWS][2])
{
    constexpr int TILE_U32 = 8 * bits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kl = lane & 3;
    const int ntiles = n_dim >> 4;
    const uint64_t l2_pol = es_evict_first_policy();
    const int kt_start = k_start >> 4;
    const int kt_end = k_end >> 4;
    const int my_nt = nt_base + warp * 2;

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        acc0[r][0] = 0.0f;
        acc0[r][1] = 0.0f;
        acc1[r][0] = 0.0f;
        acc1[r][1] = 0.0f;
    }

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const uint32_t* tp_base = B32 + ((size_t)kt * ntiles + my_nt) * TILE_U32;
        const size_t x_koff = (size_t)kt * 16;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            half2 f0[2];
            half2 f1[2];
            dual_l1_mr_load_and_dq_tile<bits, cb>(
                tp_base + (size_t)t * TILE_U32, lane, l2_pol, f0, f1);
            const float2 f0_0 = __half22float2(f0[0]);
            const float2 f0_1 = __half22float2(f0[1]);
            const float2 f1_0 = __half22float2(f1[0]);
            const float2 f1_1 = __half22float2(f1[1]);
            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    const half2* xp =
                        reinterpret_cast<const half2*>(X + (size_t)r * k_dim + x_koff);
                    const float2 a0 = __half22float2(xp[kl]);
                    const float2 a1 = __half22float2(xp[kl + 4]);
                    acc0[r][t] = fmaf(
                        a0.x, f0_0.x,
                        fmaf(a0.y, f0_0.y, fmaf(a1.x, f0_1.x, fmaf(a1.y, f0_1.y, acc0[r][t]))));
                    acc1[r][t] = fmaf(
                        a0.x, f1_0.x,
                        fmaf(a0.y, f1_0.y, fmaf(a1.x, f1_1.x, fmaf(a1.y, f1_1.y, acc1[r][t]))));
                }
            }
        }
    }
}

template <int MAX_ROWS>
__device__ __forceinline__ void dual_l1_mr_epilogue(
    const float acc0[MAX_ROWS][2], const float acc1[MAX_ROWS][2], float sh_out[128],
    const half* __restrict__ svh, half* __restrict__ Y_out,
    int32_t rows, int32_t n_dim, int32_t n0, size_t total_n, size_t col_base,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kl = lane & 3;
    const int col_in_tile = lane >> 2;
    const bool use_splitk = (splitk_partials != nullptr);
    const int sk = use_splitk ? (int)blockIdx.y : 0;
    const int num_sk = use_splitk ? (int)gridDim.y : 1;

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r >= rows) {
            break;
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float s0 = acc0[r][t];
            float s1 = acc1[r][t];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if (kl == 0) {
                const int col = (warp * 2 + t) * 16 + col_in_tile;
                sh_out[col] = s0;
                sh_out[col + 8] = s1;
            }
        }
        __syncthreads();
        if (warp == 0) {
            if (use_splitk) {
                const int c = lane * 4;
                const size_t off =
                    ((size_t)sk * (size_t)rows + (size_t)r) * total_n + col_base;
                reinterpret_cast<float4*>(splitk_partials + off)[lane] =
                    make_float4(sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3]);
            } else {
                es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
                es_store_128_half_warp(Y_out + (size_t)r * n_dim + n0, outv, lane);
            }
        }
        if (r + 1 < rows) {
            __syncthreads();
        }
    }

    if (use_splitk && warp == 0 && splitk_done != nullptr) {
        __threadfence();
        __syncwarp();
        int arrived = 0;
        if (lane == 0) {
            arrived = dual_atom_add_acq_rel_gpu(&splitk_done[blockIdx.x], 1);
        }
        const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == num_sk - 1);
        if (is_last) {
            #pragma unroll 1
            for (int r = 0; r < rows; ++r) {
                float v0 = 0.0f;
                float v1 = 0.0f;
                float v2 = 0.0f;
                float v3 = 0.0f;
                for (int s = 0; s < num_sk; ++s) {
                    const size_t off =
                        ((size_t)s * (size_t)rows + (size_t)r) * total_n + col_base;
                    float4 part = __ldcg(
                        reinterpret_cast<const float4*>(splitk_partials + off) + lane);
                    v0 += part.x;
                    v1 += part.y;
                    v2 += part.z;
                    v3 += part.w;
                }
                es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                es_store_128_half_warp(Y_out + (size_t)r * n_dim + n0, outv, lane);
            }
            __syncwarp();
            if (lane == 0) {
                dual_st_release_gpu(&splitk_done[blockIdx.x], 0);
            }
        }
    }
}

template <int bits, int cb, int MAX_ROWS>
__global__ __launch_bounds__(128, (MAX_ROWS <= 4) ? 6 : 4)
void exl3_gemv_l1_mr_dual_same_kernel(
    const half* __restrict__ X_a, const half* __restrict__ X_b,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b, int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done)
{
    __shared__ float sh_out[128];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    half* Y_out = is_b ? Y_b : Y_a;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    dual_compute_k_range(k_dim, 6, splitk_partials != nullptr, k_start, k_end);

    const int nt_base = blk * 8;
    const int n0 = nt_base * 16;
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const size_t col_base = (size_t)blockIdx.x * 128;

    float acc0[MAX_ROWS][2];
    float acc1[MAX_ROWS][2];
    const half* X_cur = is_b ? X_b : X_a;
    dual_l1_mr_compute_core<bits, cb, MAX_ROWS>(
        X_cur, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1);

    dual_l1_mr_epilogue<MAX_ROWS>(
        acc0, acc1, sh_out, svh, Y_out, rows, n_dim, n0, total_n, col_base,
        splitk_partials, splitk_done);
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb, int MAX_ROWS>
__global__ __launch_bounds__(128, (MAX_ROWS <= 4) ? 4 : 3)
void exl3_gemv_l1_mr_dual_dyn_kernel(
    const half* __restrict__ X_a, const half* __restrict__ X_b,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ svh_a,
    half* __restrict__ Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ svh_b,
    half* __restrict__ Y_b, int32_t n_b, int32_t bpw_b,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done)
{
    __shared__ float sh_out[128];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const int blocks_a = n_a >> 7;
    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* svh = is_b ? svh_b : svh_a;
    const int32_t n_dim = is_b ? n_b : n_a;
    const int32_t bpw = is_b ? bpw_b : bpw_a;
    half* Y_out = is_b ? Y_b : Y_a;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    dual_compute_k_range(k_dim, 6, splitk_partials != nullptr, k_start, k_end);

    const int nt_base = blk * 8;
    const int n0 = nt_base * 16;
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const size_t col_base = (size_t)blockIdx.x * 128;

    float acc0[MAX_ROWS][2];
    float acc1[MAX_ROWS][2];
    const half* X_cur = is_b ? X_b : X_a;
    switch (bpw) {
        case 3:
            dual_l1_mr_compute_core<3, cb, MAX_ROWS>(
                X_cur, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1);
            break;
        case 4:
            dual_l1_mr_compute_core<4, cb, MAX_ROWS>(
                X_cur, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1);
            break;
        case 5:
            dual_l1_mr_compute_core<5, cb, MAX_ROWS>(
                X_cur, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1);
            break;
        case 6:
            dual_l1_mr_compute_core<6, cb, MAX_ROWS>(
                X_cur, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1);
            break;
        default:
            dual_l1_mr_compute_core<8, cb, MAX_ROWS>(
                X_cur, B32, rows, k_dim, n_dim, nt_base, k_start, k_end, acc0, acc1);
            break;
    }

    dual_l1_mr_epilogue<MAX_ROWS>(
        acc0, acc1, sh_out, svh, Y_out, rows, n_dim, n0, total_n, col_base,
        splitk_partials, splitk_done);
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb, bool HAS_SUH, bool R8 = false>
__global__ __launch_bounds__(128, (R8 ? 3 : 2))
void exl3_gemv_mma_dual_dyn_kernel(
    const half* __restrict__ X_a, const half* __restrict__ X_b,
    const uint32_t* __restrict__ trellis_a, const half* __restrict__ suh_a,
    const half* __restrict__ svh_a, half* __restrict__ Y_a, int32_t n_a, int32_t bpw_a,
    const uint32_t* __restrict__ trellis_b, const half* __restrict__ suh_b,
    const half* __restrict__ svh_b, half* __restrict__ Y_b, int32_t n_b, int32_t bpw_b,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done,
    const half* __restrict__ X_orig = nullptr,
    const half* __restrict__ w_da = nullptr, half* __restrict__ y_da = nullptr, int32_t n_da = 0,
    const half* __restrict__ w_db = nullptr, half* __restrict__ y_db = nullptr, int32_t n_db = 0)
{
    const int blocks_a = n_a >> 7;
    const int blocks_ab = blocks_a + (n_b >> 7);
    if ((int)blockIdx.x >= blocks_ab) {
        es_internal::es_pdl_wait();
        const int dense_blk =
            ((int)blockIdx.x - blocks_ab) * (int)gridDim.y + (int)blockIdx.y;
        dual_dense_ab_cta_compute(
            X_orig, w_da, y_da, n_da, w_db, y_db, n_db, rows, k_dim, dense_blk);
        es_internal::es_pdl_trigger();
        return;
    }

    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

    const bool is_b = ((int)blockIdx.x >= blocks_a);
    const int blk = is_b ? ((int)blockIdx.x - blocks_a) : (int)blockIdx.x;
    const uint32_t* B32 = is_b ? trellis_b : trellis_a;
    const half* suh = HAS_SUH ? (is_b ? suh_b : suh_a) : nullptr;
    const int32_t n_dim = is_b ? n_b : n_a;
    const int32_t bpw = is_b ? bpw_b : bpw_a;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    constexpr int k_shift = HAS_SUH ? 7 : 6;
    dual_compute_k_range(k_dim, k_shift, splitk_partials != nullptr, k_start, k_end);

    const int nt_base = blk * 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    const half* X_cur = is_b ? X_b : X_a;
    const int n0 = nt_base * 16;
    const half* svh = is_b ? svh_b : svh_a;
    half* Y_out = is_b ? Y_b : Y_a;
    const size_t total_n = (size_t)n_a + (size_t)n_b;
    const size_t col_base = (size_t)blockIdx.x * 128;
    if constexpr (R8 && !HAS_SUH) {
        float acc[8][2][2];
        switch (bpw) {
            case 3:
                exl3_mma_z_nt8_compute_r8<3, cb, 4, false>(
                    X_cur, B32, nullptr, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                break;
            case 4:
                exl3_mma_z_nt8_compute_r8<4, cb, 4, false>(
                    X_cur, B32, nullptr, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                break;
            case 5:
                exl3_mma_z_nt8_compute_r8<5, cb, 4, false>(
                    X_cur, B32, nullptr, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                break;
            case 6:
                exl3_mma_z_nt8_compute_r8<6, cb, 4, false>(
                    X_cur, B32, nullptr, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                break;
            default:
                exl3_mma_nt8_compute_r8<8, cb>(
                    X_cur, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                break;
        }
        exl3_mma_nt8_epilogue_r8(
            acc, sh, sh_last, 0, rows, rows, n0, svh,
            splitk_partials, splitk_done, (int)blockIdx.x, total_n, col_base,
            [&](int row, es_half4 outv, int lane) {
                es_store_128_half_warp(Y_out + (size_t)row * n_dim + n0, outv, lane);
            });
    } else {
        for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
            const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
            float acc[8][2][4];
            const half* X_pass = X_cur + (size_t)m0 * k_dim;
            switch (bpw) {
                case 3:
                    exl3_mma_nt8_compute<3, cb>(
                        X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                    break;
                case 4:
                    exl3_mma_nt8_compute<4, cb>(
                        X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                    break;
                case 5:
                    exl3_mma_nt8_compute<5, cb>(
                        X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                    break;
                case 6:
                    exl3_mma_nt8_compute<6, cb>(
                        X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                    break;
                default:
                    exl3_mma_nt8_compute<8, cb>(
                        X_pass, B32, suh, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
                    break;
            }
            const int done_idx = pass * (int)gridDim.x + (int)blockIdx.x;
            exl3_mma_nt8_epilogue(
                acc, sh, sh_last, m0, cur_rows, rows, n0, svh,
                splitk_partials, splitk_done, done_idx, total_n, col_base,
                [&](int row, es_half4 outv, int lane) {
                    es_store_128_half_warp(Y_out + (size_t)row * n_dim + n0, outv, lane);
                });
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb, int MAX_ROWS>
static inline cudaError_t launch_dual_l1_mr_same(
    int32_t bpw, dim3 grid, cudaStream_t stream,
    const half* fast_x_a, const half* fast_x_b,
    const uint32_t* trellis_a, const half* svh_a, half* Y_a, int32_t n_a,
    const uint32_t* trellis_b, const half* svh_b, half* Y_b, int32_t n_b,
    int32_t rows, int32_t k_dim, float* sk_buf, int32_t* sk_done)
{
    switch (bpw) {
        case 3:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_dual_same_kernel<3, cb, MAX_ROWS>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, svh_a, Y_a, n_a,
                trellis_b, svh_b, Y_b, n_b, rows, k_dim, sk_buf, sk_done);
        case 4:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_dual_same_kernel<4, cb, MAX_ROWS>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, svh_a, Y_a, n_a,
                trellis_b, svh_b, Y_b, n_b, rows, k_dim, sk_buf, sk_done);
        case 5:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_dual_same_kernel<5, cb, MAX_ROWS>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, svh_a, Y_a, n_a,
                trellis_b, svh_b, Y_b, n_b, rows, k_dim, sk_buf, sk_done);
        case 6:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_dual_same_kernel<6, cb, MAX_ROWS>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, svh_a, Y_a, n_a,
                trellis_b, svh_b, Y_b, n_b, rows, k_dim, sk_buf, sk_done);
        case 8:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_dual_same_kernel<8, cb, MAX_ROWS>, grid, dim3(128, 1, 1), 0,
                stream, fast_x_a, fast_x_b, trellis_a, svh_a, Y_a, n_a,
                trellis_b, svh_b, Y_b, n_b, rows, k_dim, sk_buf, sk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace es_dual_detail
