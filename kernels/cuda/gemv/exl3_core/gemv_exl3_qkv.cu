#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "common/es_stream_scratch.cuh"
#include <atomic>
#include "gemv/exl3_wide/gemv_wide_common.cuh"
#include "common/es_l2_hint.cuh"
#include <cstdio>
#include <mutex>

namespace {

constexpr int kQkvMaxStreams = 16;

struct QkvHadXSlot {
    cudaStream_t stream = nullptr;
    half* ptr = nullptr;
    bool assigned = false;
    bool pinned_by_graph = false;
};
struct QkvHadXDevPool {
    bool ready = false;
    QkvHadXSlot slots[kQkvMaxStreams] = {};
};
static std::mutex s_qkv_had_x_mu;
static QkvHadXDevPool s_qkv_had_x_pool[16];

static void qkv_had_x_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= 16) return;
    std::lock_guard<std::mutex> lock(s_qkv_had_x_mu);
    QkvHadXDevPool& pool = s_qkv_had_x_pool[dev];
    if (!pool.ready) return;
    for (int i = 0; i < kQkvMaxStreams; ++i) {
        if (pool.slots[i].assigned && pool.slots[i].stream == s) {
            pool.slots[i].pinned_by_graph = false;
        }
    }
}

static void qkv_had_x_on_release(int cur_dev, cudaStream_t s) {
    int32_t act[16] = {};
    for (int dev = 0; dev < 16; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        act[dev] = es_internal::es_dev_active_captured_graphs(dev);
    }
    std::lock_guard<std::mutex> lock(s_qkv_had_x_mu);
    for (int dev = 0; dev < 16; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        QkvHadXDevPool& pool = s_qkv_had_x_pool[dev];
        if (!pool.ready) continue;
        for (int i = 0; i < kQkvMaxStreams; ++i) {
            if (pool.slots[i].assigned && pool.slots[i].stream == s) {
                if (pool.slots[i].pinned_by_graph || act[dev] > 0) continue;
                pool.slots[i].assigned = false;
                pool.slots[i].stream = nullptr;
            }
        }
    }
}

static cudaError_t get_qkv_had_x_group_scratch(cudaStream_t stream, half** out_ptr) {
    *out_ptr = nullptr;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess || dev < 0 || dev >= 16) {
        fprintf(stderr, "[gemv_exl3_qkv] cudaGetDevice failed (dev=%d): %s\n", dev, cudaGetErrorString(err));
        return (err != cudaSuccess) ? err : cudaErrorInvalidDevice;
    }
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(stream, &capturing)) {
        return cudaErrorStreamCaptureUnsupported;
    }
    es_internal::es_register_stream_graph_unpin_cb(&qkv_had_x_on_unpin);
    es_internal::es_register_stream_release_cb(&qkv_had_x_on_release);
    // Capture-safe per-stream slots: the whole slot pool is allocated outside
    // capture (prewarmed on first eager use). A captured stream takes an unassigned
    // prewarmed slot, so no cudaMalloc happens during capture and concurrent
    // streams/graphs never alias the same buffer.
    std::lock_guard<std::mutex> lock(s_qkv_had_x_mu);
    QkvHadXDevPool& pool = s_qkv_had_x_pool[dev];
    if (!pool.ready) {
        if (capturing) {
            fprintf(stderr, "[gemv_exl3_qkv] refusing had_x_group pool allocation during capture (dev=%d)\n", dev);
            return cudaErrorStreamCaptureUnsupported;
        }
        const size_t bytes = es_internal::HAD_X_GROUP_SCRATCH_CAP * sizeof(half);
        for (int i = 0; i < kQkvMaxStreams; ++i) {
            err = cudaMalloc(&pool.slots[i].ptr, bytes);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                fprintf(stderr, "[gemv_exl3_qkv] cudaMalloc(had_x_group pool, %zu) failed: %s\n",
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
    for (int i = 0; i < kQkvMaxStreams; ++i) {
        if (pool.slots[i].assigned && pool.slots[i].stream == stream) {
            if (capturing) pool.slots[i].pinned_by_graph = true;
            *out_ptr = pool.slots[i].ptr;
            return cudaSuccess;
        }
        if (!pool.slots[i].assigned && free_idx < 0) free_idx = i;
    }
    if (free_idx < 0) {
        fprintf(stderr, "[gemv_exl3_qkv] had_x_group slot table full (max=%d, dev=%d)\n", kQkvMaxStreams, dev);
        return cudaErrorInvalidResourceHandle;
    }
    pool.slots[free_idx].assigned = true;
    pool.slots[free_idx].pinned_by_graph = capturing;
    pool.slots[free_idx].stream = stream;
    *out_ptr = pool.slots[free_idx].ptr;
    return cudaSuccess;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t qkv_pdl_prefetch_u4(const uint32_t* ptr, uint64_t l2_pol) {
    uint4 v;
#if ES_USE_L2_CACHE_HINT
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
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
#endif

__device__ __forceinline__ int qkv_div_head_dim(int col, int head_dim) {
    return ((head_dim & (head_dim - 1)) == 0) ? (col >> (__ffs(head_dim) - 1)) : (col / head_dim);
}

__device__ __forceinline__ void store_half4_safe(half* dst, es_half4 outv) {
    if ((((uintptr_t)dst) & 7) == 0) {
        *reinterpret_cast<es_half4*>(dst) = outv;
    } else {
        dst[0] = __low2half(outv.x);
        dst[1] = __high2half(outv.x);
        dst[2] = __low2half(outv.y);
        dst[3] = __high2half(outv.y);
    }
}

static int get_qkv_sm_count() {
    static std::atomic<int> cached[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int sm = 0;
    v = (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0)
        ? sm
        : 128;
    cached[dev].store(v, std::memory_order_relaxed);
    return v;
}

template <int bits, int cb>
__global__ __launch_bounds__(256, (bits == 3 || bits == 4) ? 3 : 2)
void exl3_gemv_fast_wide_qkv_deinterleave_same_kernel(
    const half* __restrict__ X_q,
    const half* __restrict__ X_k,
    const half* __restrict__ X_v,
    const uint32_t* __restrict__ q_trellis, const half* __restrict__ q_suh, const half* __restrict__ q_svh,
    half* __restrict__ q_out, half* __restrict__ gate_out, int32_t q_n, int32_t head_dim,
    const uint32_t* __restrict__ k_trellis, const half* __restrict__ k_suh, const half* __restrict__ k_svh,
    half* __restrict__ k_out, int32_t k_n,
    const uint32_t* __restrict__ v_trellis, const half* __restrict__ v_suh, const half* __restrict__ v_svh,
    half* __restrict__ v_out, int32_t v_n,
    int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 68 : 1]; // +4 pad (16B aligned)

    const int blocks_q = q_n >> 7;
    const int blocks_k = k_n >> 7;
    const int bx = (int)blockIdx.x;
    const int row = (splitk_partials != nullptr) ? 0 : (int)blockIdx.y;
    const half* X_cur = (bx < blocks_q) ? X_q : ((bx < blocks_q + blocks_k) ? X_k : X_v);
    const half* X_row = X_cur + (size_t)row * k_dim;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int total_h128 = k_dim >> 7;
        const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int kt0 = (k_start >> 4) + warp;
        const uint32_t* pf_B = (bx < blocks_q) ? q_trellis : ((bx < blocks_q + blocks_k) ? k_trellis : v_trellis);
        const int32_t pf_n = (bx < blocks_q) ? q_n : ((bx < blocks_q + blocks_k) ? k_n : v_n);
        const int pf_blk = (bx < blocks_q) ? bx : ((bx < blocks_q + blocks_k) ? (bx - blocks_q) : (bx - blocks_q - blocks_k));
        if (kt0 < (k_end >> 4) && (((uintptr_t)pf_B) & 15u) == 0u) {
            const uint32_t* bp0 = pf_B + ((size_t)kt0 * (pf_n >> 4) + pf_blk * 8) * TILE_U32;
            const uint64_t pol = es_evict_first_policy();
            pf_tag = qkv_pdl_prefetch_u4(bp0 + lane * 4, pol);
            if constexpr (bits == 3) {
                if (lane < 16) pf_tag ^= qkv_pdl_prefetch_u4(bp0 + 128 + lane * 4, pol);
            } else if constexpr (bits >= 4) {
                pf_tag ^= qkv_pdl_prefetch_u4(bp0 + 128 + lane * 4, pol);
            }
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        q_out[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    {
        int blk = bx;
        const uint32_t* B32 = q_trellis;
        const half* suh = q_suh;
        int32_t n_dim = q_n;
        if (bx >= blocks_q + blocks_k) {
            blk = bx - (blocks_q + blocks_k);
            B32 = v_trellis;
            suh = v_suh;
            n_dim = v_n;
        } else if (bx >= blocks_q) {
            blk = bx - blocks_q;
            B32 = k_trellis;
            suh = k_suh;
            n_dim = k_n;
        }
        exl3_wide_nt8_compute<bits, cb, (bits == 3 || bits == 4)>(
            X_row, B32, suh, k_dim, n_dim, blk * 8,
            sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);
    }

    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int blocks_q = q_n >> 7;
        const int blocks_k = k_n >> 7;
        const int bx = (int)blockIdx.x;
        int mode = 0;
        int blk = bx;
        const half* svh = q_svh;
        if (bx >= blocks_q + blocks_k) {
            mode = 2;
            blk = bx - (blocks_q + blocks_k);
            svh = v_svh;
        } else if (bx >= blocks_q) {
            mode = 1;
            blk = bx - blocks_q;
            svh = k_svh;
        }
        const int n0 = blk * 128;

        if (splitk_partials != nullptr) {
            const int sk = (int)blockIdx.y;
            const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
            const size_t col_base = (size_t)bx * 128;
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
                    arrived = es_mma_atom_add_acq_rel_gpu(&splitk_done[bx], 1);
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
                        float4 part = (s == sk) ? my_v : __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + (size_t)s * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    if (mode == 0) {
                        if ((head_dim & 127) == 0) {
                            const int chunk_idx = qkv_div_head_dim(n0, head_dim);
                            const int h = chunk_idx >> 1;
                            const int in_off = n0 - chunk_idx * head_dim;
                            half* dst = ((chunk_idx & 1) ? gate_out : q_out) + (size_t)h * head_dim + in_off;
                            es_store_128_half_warp(dst, outv, lane);
                        } else {
                            const int col = n0 + lane * 4;
                            const int chunk_idx = qkv_div_head_dim(col, head_dim);
                            const int h = chunk_idx >> 1;
                            const int in_off = col - chunk_idx * head_dim;
                            half* dst = ((chunk_idx & 1) ? gate_out : q_out) + (size_t)h * head_dim + in_off;
                            store_half4_safe(dst, outv);
                        }
                    } else if (mode == 1) {
                        es_store_128_half_warp(k_out + n0, outv, lane);
                    } else {
                        es_store_128_half_warp(v_out + n0, outv, lane);
                    }
                    __syncwarp();
                    if (lane == 0) {
                        es_mma_st_release_gpu(&splitk_done[bx], 0);
                    }
                }
            }
        } else {
            const int row = (int)blockIdx.y;
            es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
            if (mode == 0) {
                const int32_t half_qn = q_n >> 1;
                half* q_row = q_out + (size_t)row * half_qn;
                half* g_row = gate_out + (size_t)row * half_qn;
                if ((head_dim & 127) == 0) {
                    const int chunk_idx = qkv_div_head_dim(n0, head_dim);
                    const int h = chunk_idx >> 1;
                    const int in_off = n0 - chunk_idx * head_dim;
                    half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                    es_store_128_half_warp(dst, outv, lane);
                } else {
                    const int col = n0 + lane * 4;
                    const int chunk_idx = qkv_div_head_dim(col, head_dim);
                    const int h = chunk_idx >> 1;
                    const int in_off = col - chunk_idx * head_dim;
                    half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                    store_half4_safe(dst, outv);
                }
            } else if (mode == 1) {
                es_store_128_half_warp(k_out + (size_t)row * k_n + n0, outv, lane);
            } else {
                es_store_128_half_warp(v_out + (size_t)row * v_n + n0, outv, lane);
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb>
__global__ __launch_bounds__(256)
void exl3_gemv_fast_wide_qkv_deinterleave_dyn_kernel(
    const half* __restrict__ X_q,
    const half* __restrict__ X_k,
    const half* __restrict__ X_v,
    const uint32_t* __restrict__ q_trellis, const half* __restrict__ q_suh, const half* __restrict__ q_svh,
    half* __restrict__ q_out, half* __restrict__ gate_out, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const uint32_t* __restrict__ k_trellis, const half* __restrict__ k_suh, const half* __restrict__ k_svh,
    half* __restrict__ k_out, int32_t k_n, int32_t k_bpw,
    const uint32_t* __restrict__ v_trellis, const half* __restrict__ v_suh, const half* __restrict__ v_svh,
    half* __restrict__ v_out, int32_t v_n, int32_t v_bpw,
    int32_t k_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_out[128];
    __shared__ uint32_t sh_tile[8][68]; // +4 pad (16B aligned) avoids bank conflicts

    const int blocks_q = q_n >> 7;
    const int blocks_k = k_n >> 7;
    const int bx = (int)blockIdx.x;
    const int row = (splitk_partials != nullptr) ? 0 : (int)blockIdx.y;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int total_h128 = k_dim >> 7;
        const int h128_per_sk = (total_h128 + num_sk - 1) / num_sk;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > k_dim) k_end = k_dim;
    }

    const half* X_cur = (bx < blocks_q) ? X_q : ((bx < blocks_q + blocks_k) ? X_k : X_v);
    const half* X_row = X_cur + (size_t)row * k_dim;

    int mode = 0;
    int blk = bx;
    const uint32_t* B32 = q_trellis;
    const half* suh = q_suh;
    const half* svh = q_svh;
    int32_t n_dim = q_n;
    int32_t bpw = q_bpw;
    if (bx >= blocks_q + blocks_k) {
        mode = 2;
        blk = bx - (blocks_q + blocks_k);
        B32 = v_trellis;
        suh = v_suh;
        svh = v_svh;
        n_dim = v_n;
        bpw = v_bpw;
    } else if (bx >= blocks_q) {
        mode = 1;
        blk = bx - blocks_q;
        B32 = k_trellis;
        suh = k_suh;
        svh = k_svh;
        n_dim = k_n;
        bpw = k_bpw;
    }

    const int nt_base = blk * 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * (n_dim >> 4) + nt_base) * (size_t)(8 * bpw);
            const uint64_t pol = es_evict_first_policy();
            pf_tag = qkv_pdl_prefetch_u4(bp0 + lane * 4, pol);
            if (bpw == 3) {
                if (lane < 16) pf_tag ^= qkv_pdl_prefetch_u4(bp0 + 128 + lane * 4, pol);
            } else {
                pf_tag ^= qkv_pdl_prefetch_u4(bp0 + 128 + lane * 4, pol);
            }
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        q_out[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    switch (bpw) {
        case 3: exl3_wide_nt8_compute<3, cb, true>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 4: exl3_wide_nt8_compute<4, cb, true>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 5: exl3_wide_nt8_compute<5, cb, true>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        case 6: exl3_wide_nt8_compute<6, cb, true>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
        default: exl3_wide_nt8_compute<8, cb, true>(X_row, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end); break;
    }

    if (splitk_partials != nullptr) {
        if ((threadIdx.x >> 5) == 0) {
            const int lane = threadIdx.x & 31;
            const int sk = (int)blockIdx.y;
            const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
            const size_t col_base = (size_t)bx * 128;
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
                    arrived = es_mma_atom_add_acq_rel_gpu(&splitk_done[bx], 1);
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
                        float4 part = (s == sk) ? my_v : __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + (size_t)s * total_n + col_base) + lane);
                        v0 += part.x;
                        v1 += part.y;
                        v2 += part.z;
                        v3 += part.w;
                    }
                    const int n0 = nt_base * 16;
                    es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
                    if (mode == 0) {
                        if ((head_dim & 127) == 0) {
                            const int chunk_idx = qkv_div_head_dim(n0, head_dim);
                            const int h = chunk_idx >> 1;
                            const int in_off = n0 - chunk_idx * head_dim;
                            half* dst = ((chunk_idx & 1) ? gate_out : q_out) + (size_t)h * head_dim + in_off;
                            es_store_128_half_warp(dst, outv, lane);
                        } else {
                            const int col = n0 + lane * 4;
                            const int chunk_idx = qkv_div_head_dim(col, head_dim);
                            const int h = chunk_idx >> 1;
                            const int in_off = col - chunk_idx * head_dim;
                            half* dst = ((chunk_idx & 1) ? gate_out : q_out) + (size_t)h * head_dim + in_off;
                            store_half4_safe(dst, outv);
                        }
                    } else if (mode == 1) {
                        es_store_128_half_warp(k_out + n0, outv, lane);
                    } else {
                        es_store_128_half_warp(v_out + n0, outv, lane);
                    }
                    __syncwarp();
                    if (lane == 0) {
                        es_mma_st_release_gpu(&splitk_done[bx], 0);
                    }
                }
            }
        }
    } else if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        const int n0 = nt_base * 16;
        es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
        if (mode == 0) {
            const int32_t half_qn = q_n >> 1;
            half* q_row = q_out + (size_t)row * half_qn;
            half* g_row = gate_out + (size_t)row * half_qn;
            if ((head_dim & 127) == 0) {
                const int chunk_idx = qkv_div_head_dim(n0, head_dim);
                const int h = chunk_idx >> 1;
                const int in_off = n0 - chunk_idx * head_dim;
                half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                es_store_128_half_warp(dst, outv, lane);
            } else {
                const int col = n0 + lane * 4;
                const int chunk_idx = qkv_div_head_dim(col, head_dim);
                const int h = chunk_idx >> 1;
                const int in_off = col - chunk_idx * head_dim;
                half* dst = ((chunk_idx & 1) ? g_row : q_row) + (size_t)h * head_dim + in_off;
                store_half4_safe(dst, outv);
            }
        } else if (mode == 1) {
            es_store_128_half_warp(k_out + (size_t)row * k_n + n0, outv, lane);
        } else {
            es_store_128_half_warp(v_out + (size_t)row * v_n + n0, outv, lane);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define ES_QKV_MMA_MIN_BLOCKS_EX(bits, cb, HAS_SUH, R8) \
    ((HAS_SUH) ? (((bits) == 6 && (cb) == 2) ? 2 : 3) \
               : ((R8) ? (((bits) != 4 && (bits) != 6 && !((bits) == 8 && (cb) == 0)) ? 5 : 4) : 3))
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define ES_QKV_MMA_MIN_BLOCKS_EX(bits, cb, HAS_SUH, R8) \
    ((HAS_SUH) ? 3 \
               : ((R8) ? (((bits) != 4 && (bits) != 8 && !((bits) == 6 && (cb) == 2) && !((bits) == 3 && (cb) == 1)) ? 5 : 4) \
                       : (((bits) == 5 && (cb) != 0) ? 3 : 4)))
#else
#define ES_QKV_MMA_MIN_BLOCKS_EX(bits, cb, HAS_SUH, R8) \
    ((HAS_SUH) ? 3 : (((R8) && (bits) != 4) ? 5 : 4))
#endif

template <int bits, int cb, bool HAS_SUH, bool R8 = false>
__global__ __launch_bounds__(128, ES_QKV_MMA_MIN_BLOCKS_EX(bits, cb, HAS_SUH, R8))
void exl3_gemv_mma_qkv_deinterleave_same_kernel(
    const half* __restrict__ X_q,
    const half* __restrict__ X_k,
    const half* __restrict__ X_v,
    const uint32_t* __restrict__ q_trellis, const half* __restrict__ q_suh, const half* __restrict__ q_svh,
    half* __restrict__ q_out, half* __restrict__ gate_out, int32_t q_n, int32_t head_dim,
    const uint32_t* __restrict__ k_trellis, const half* __restrict__ k_suh, const half* __restrict__ k_svh,
    half* __restrict__ k_out, int32_t k_n,
    const uint32_t* __restrict__ v_trellis, const half* __restrict__ v_suh, const half* __restrict__ v_svh,
    half* __restrict__ v_out, int32_t v_n,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

    const int blocks_q = q_n >> 7;
    const int blocks_k = k_n >> 7;
    const int bx = (int)blockIdx.x;

    int blk = bx;
    const uint32_t* B32 = q_trellis;
    const half* suh = HAS_SUH ? q_suh : nullptr;
    int32_t n_dim = q_n;
    if (bx >= blocks_q + blocks_k) {
        blk = bx - (blocks_q + blocks_k);
        B32 = v_trellis;
        suh = HAS_SUH ? v_suh : nullptr;
        n_dim = v_n;
    } else if (bx >= blocks_q) {
        blk = bx - blocks_q;
        B32 = k_trellis;
        suh = HAS_SUH ? k_suh : nullptr;
        n_dim = k_n;
    }

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        constexpr int k_shift = HAS_SUH ? 7 : 6;
        const int num_units = k_dim >> k_shift;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = (sk * u_per_sk) << k_shift;
        k_end = ((sk + 1) * u_per_sk) << k_shift;
        if (k_end > k_dim) k_end = k_dim;
    }

    const int nt_base = blk * 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * (n_dim >> 4) + nt_base) * TILE_U32;
            const uint64_t pol = es_evict_first_policy();
            pf_tag = qkv_pdl_prefetch_u4(bp0 + lane * 4, pol);
            if constexpr (bits == 3) {
                if (lane < 16) pf_tag ^= qkv_pdl_prefetch_u4(bp0 + 128 + lane * 4, pol);
            } else if constexpr (bits >= 4) {
                pf_tag ^= qkv_pdl_prefetch_u4(bp0 + 128 + lane * 4, pol);
            }
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        q_out[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    const half* X_cur = (bx < blocks_q) ? X_q : ((bx < blocks_q + blocks_k) ? X_k : X_v);
    const int n0_ep = nt_base * 16;
    const int bx_ep = (int)blockIdx.x;
    const int blocks_q_ep = q_n >> 7;
    const int blocks_k_ep = k_n >> 7;
    const half* svh = q_svh;
    half* out_base;
    int32_t out_stride;
    bool use_safe_store = false;
    if (bx_ep < blocks_q_ep) {
        const bool hd_aligned128 = ((head_dim & 127) == 0);
        const int q_col = hd_aligned128 ? n0_ep : (n0_ep + (int)(threadIdx.x & 31) * 4);
        const int q_chunk_a = qkv_div_head_dim(q_col, head_dim);
        const size_t q_dst_off = (size_t)(q_chunk_a >> 1) * head_dim + (q_col - q_chunk_a * head_dim);
        out_base = ((q_chunk_a & 1) ? gate_out : q_out) + q_dst_off;
        out_stride = q_n >> 1;
        use_safe_store = !hd_aligned128;
    } else if (bx_ep < blocks_q_ep + blocks_k_ep) {
        svh = k_svh;
        out_base = k_out + n0_ep;
        out_stride = k_n;
    } else {
        svh = v_svh;
        out_base = v_out + n0_ep;
        out_stride = v_n;
    }
    const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
    const size_t col_base = (size_t)bx_ep * 128;
    auto store_qkv_row = [&](int row, es_half4 outv, int lane) {
        half* dst = out_base + (size_t)row * out_stride;
        if (use_safe_store) {
            store_half4_safe(dst, outv);
        } else {
            es_store_128_half_warp(dst, outv, lane);
        }
    };
    if constexpr (R8 && !HAS_SUH) {
        float acc[8][2][2];
        exl3_mma_nt8_compute_r8<bits, cb>(
            X_cur, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
        exl3_mma_nt8_epilogue_r8(
            acc, sh, sh_last, 0, rows, rows, n0_ep, svh,
            splitk_partials, splitk_done, bx_ep, total_n, col_base, store_qkv_row);
    } else {
        for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
            const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
            float acc[8][2][4];
            exl3_mma_nt8_compute<bits, cb>(
                X_cur + (size_t)m0 * k_dim, B32, HAS_SUH ? suh : nullptr, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
            const int done_idx = pass * (int)gridDim.x + bx_ep;
            exl3_mma_nt8_epilogue(
                acc, sh, sh_last, m0, cur_rows, rows, n0_ep, svh,
                splitk_partials, splitk_done, done_idx, total_n, col_base, store_qkv_row);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb, bool HAS_SUH, bool R8 = false>
__global__ __launch_bounds__(128, (R8 && !HAS_SUH) ? 4 : 3)
void exl3_gemv_mma_qkv_deinterleave_dyn_kernel(
    const half* __restrict__ X_q,
    const half* __restrict__ X_k,
    const half* __restrict__ X_v,
    const uint32_t* __restrict__ q_trellis, const half* __restrict__ q_suh, const half* __restrict__ q_svh,
    half* __restrict__ q_out, half* __restrict__ gate_out, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const uint32_t* __restrict__ k_trellis, const half* __restrict__ k_suh, const half* __restrict__ k_svh,
    half* __restrict__ k_out, int32_t k_n, int32_t k_bpw,
    const uint32_t* __restrict__ v_trellis, const half* __restrict__ v_suh, const half* __restrict__ v_svh,
    half* __restrict__ v_out, int32_t v_n, int32_t v_bpw,
    int32_t rows, int32_t k_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

    const int blocks_q = q_n >> 7;
    const int blocks_k = k_n >> 7;
    const int bx = (int)blockIdx.x;

    int blk = bx;
    const uint32_t* B32 = q_trellis;
    const half* suh = HAS_SUH ? q_suh : nullptr;
    int32_t n_dim = q_n;
    int32_t bpw = q_bpw;
    if (bx >= blocks_q + blocks_k) {
        blk = bx - (blocks_q + blocks_k);
        B32 = v_trellis;
        suh = HAS_SUH ? v_suh : nullptr;
        n_dim = v_n;
        bpw = v_bpw;
    } else if (bx >= blocks_q) {
        blk = bx - blocks_q;
        B32 = k_trellis;
        suh = HAS_SUH ? k_suh : nullptr;
        n_dim = k_n;
        bpw = k_bpw;
    }

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        constexpr int k_shift = HAS_SUH ? 7 : 6;
        const int num_units = k_dim >> k_shift;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = (sk * u_per_sk) << k_shift;
        k_end = ((sk + 1) * u_per_sk) << k_shift;
        if (k_end > k_dim) k_end = k_dim;
    }

    const int nt_base = blk * 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * (n_dim >> 4) + nt_base) * (size_t)(8 * bpw);
            const uint64_t pol = es_evict_first_policy();
            pf_tag = qkv_pdl_prefetch_u4(bp0 + lane * 4, pol);
            if (bpw == 3) {
                if (lane < 16) pf_tag ^= qkv_pdl_prefetch_u4(bp0 + 128 + lane * 4, pol);
            } else {
                pf_tag ^= qkv_pdl_prefetch_u4(bp0 + 128 + lane * 4, pol);
            }
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        q_out[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    const int n0 = nt_base * 16;
    const half* svh = q_svh;
    half* out_base;
    int32_t out_stride;
    bool use_safe_store = false;
    if (bx < blocks_q) {
        const bool hd_aligned128 = ((head_dim & 127) == 0);
        const int q_col = hd_aligned128 ? n0 : (n0 + (int)(threadIdx.x & 31) * 4);
        const int q_chunk_a = qkv_div_head_dim(q_col, head_dim);
        const size_t q_dst_off = (size_t)(q_chunk_a >> 1) * head_dim + (q_col - q_chunk_a * head_dim);
        out_base = ((q_chunk_a & 1) ? gate_out : q_out) + q_dst_off;
        out_stride = q_n >> 1;
        use_safe_store = !hd_aligned128;
    } else if (bx < blocks_q + blocks_k) {
        svh = k_svh;
        out_base = k_out + n0;
        out_stride = k_n;
    } else {
        svh = v_svh;
        out_base = v_out + n0;
        out_stride = v_n;
    }
    const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
    const size_t col_base = (size_t)bx * 128;
    const half* suh_arg = HAS_SUH ? suh : nullptr;
    auto store_qkv_row = [&](int row, es_half4 outv, int lane) {
        half* dst = out_base + (size_t)row * out_stride;
        if (use_safe_store) {
            store_half4_safe(dst, outv);
        } else {
            es_store_128_half_warp(dst, outv, lane);
        }
    };

    const half* X_cur = (bx < blocks_q) ? X_q : ((bx < blocks_q + blocks_k) ? X_k : X_v);
    if constexpr (R8 && !HAS_SUH) {
        float acc[8][2][2];
        switch (bpw) {
            case 3: exl3_mma_nt8_compute_r8<3, cb>(X_cur, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            case 4: exl3_mma_nt8_compute_r8<4, cb>(X_cur, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            case 5: exl3_mma_nt8_compute_r8<5, cb>(X_cur, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            case 6: exl3_mma_nt8_compute_r8<6, cb>(X_cur, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            default: exl3_mma_nt8_compute_r8<8, cb>(X_cur, B32, rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
        }
        exl3_mma_nt8_epilogue_r8(
            acc, sh, sh_last, 0, rows, rows, n0, svh,
            splitk_partials, splitk_done, bx, total_n, col_base, store_qkv_row);
    } else {
        for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
            const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
            float acc[8][2][4];
            const half* X_pass = X_cur + (size_t)m0 * k_dim;
            switch (bpw) {
                case 3: exl3_mma_nt8_compute<3, cb>(X_pass, B32, suh_arg, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
                case 4: exl3_mma_nt8_compute<4, cb>(X_pass, B32, suh_arg, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
                case 5: exl3_mma_nt8_compute<5, cb>(X_pass, B32, suh_arg, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
                case 6: exl3_mma_nt8_compute<6, cb>(X_pass, B32, suh_arg, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
                default: exl3_mma_nt8_compute<8, cb>(X_pass, B32, suh_arg, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end); break;
            }
            const int done_idx = pass * (int)gridDim.x + bx;
            exl3_mma_nt8_epilogue(
                acc, sh, sh_last, m0, cur_rows, rows, n0, svh,
                splitk_partials, splitk_done, done_idx, total_n, col_base, store_qkv_row);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int cb>
static cudaError_t launch_exl3_wide_qkv_deinterleave_cb(
    cudaStream_t stream,
    const half* X,
    const uint32_t* q_trellis, const half* q_suh, const half* q_svh,
    half* q_out, half* gate_out, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const uint32_t* k_trellis, const half* k_suh, const half* k_svh,
    half* k_out, int32_t k_n, int32_t k_bpw,
    const uint32_t* v_trellis, const half* v_suh, const half* v_svh,
    half* v_out, int32_t v_n, int32_t v_bpw,
    int32_t rows, int32_t k_dim)
{
    const unsigned blocks_x = (unsigned)((q_n >> 7) + (k_n >> 7) + (v_n >> 7));
    const half* fast_x_q = X;
    const half* fast_x_k = X;
    const half* fast_x_v = X;
    const half* fast_q_suh = q_suh;
    const half* fast_k_suh = k_suh;
    const half* fast_v_suh = v_suh;
    const size_t x_elems = (size_t)rows * (size_t)k_dim;
    if (q_suh != nullptr && q_suh == k_suh && q_suh == v_suh &&
        (rows > 1 || blocks_x > 256) &&
        x_elems <= es_internal::HAD_X_SCRATCH_CAP) {
        half* d_had_x = es_internal::get_had_x_scratch(stream);
        if (d_had_x) {
            constexpr float r_scale = 0.088388347648f;
            cudaError_t herr = es_internal::es_exl3_launch_had128(
                true, false, false, true,
                X, d_had_x, q_suh, r_scale, rows, k_dim, stream);
            if (herr != cudaSuccess) return herr;
            fast_x_q = d_had_x;
            fast_x_k = d_had_x;
            fast_x_v = d_had_x;
            fast_q_suh = nullptr;
            fast_k_suh = nullptr;
            fast_v_suh = nullptr;
        }
    } else if ((q_suh != nullptr || k_suh != nullptr || v_suh != nullptr) &&
               (rows > 1 || blocks_x > 256) &&
               3ULL * x_elems <= es_internal::HAD_X_GROUP_SCRATCH_CAP) {
        half* d_had_x = nullptr;
        cudaError_t sc_err = get_qkv_had_x_group_scratch(stream, &d_had_x);
        if (sc_err != cudaSuccess) return sc_err;
        if (d_had_x) {
            constexpr float r_scale = 0.088388347648f;
            cudaError_t herr = es_internal::es_exl3_launch_had128_group<3>(
                X, d_had_x, q_suh, k_suh, v_suh, r_scale, rows, k_dim, stream);
            if (herr != cudaSuccess) return herr;
            if (q_suh != nullptr) {
                fast_x_q = d_had_x;
                fast_q_suh = nullptr;
            }
            if (k_suh != nullptr) {
                fast_x_k = d_had_x + x_elems;
                fast_k_suh = nullptr;
            }
            if (v_suh != nullptr) {
                fast_x_v = d_had_x + 2ULL * x_elems;
                fast_v_suh = nullptr;
            }
        }
    }
    if (rows == 1) {
        const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
        const int sm = get_qkv_sm_count();
        const int occ = (q_bpw == k_bpw && q_bpw == v_bpw && (q_bpw == 3 || q_bpw == 4)) ? 3 : 2;
        const int wave_ctas = sm * occ;
        const int total_h128 = k_dim >> 7;
        int qkv_split_k = 1;
        if (blocks_x > 0 && blocks_x <= (unsigned)es_internal::EXL3_SPLITK_DONE_CAP &&
            k_dim >= 1024 && (k_dim & 127) == 0 && (int)blocks_x < wave_ctas) {
            int max_sk = wave_ctas / (int)blocks_x;
            const int h_cap = total_h128 / 2;
            const int buf_sk = (int)(es_internal::EXL3_SPLITK_BUF_CAP / total_n);
            if (max_sk > h_cap) max_sk = h_cap;
            if (max_sk > buf_sk) max_sk = buf_sk;
            if (max_sk > 16) max_sk = 16;
            if (max_sk > 1) {
                const int h_per_sk = (total_h128 + max_sk - 1) / max_sk;
                qkv_split_k = (total_h128 + h_per_sk - 1) / h_per_sk;
            }
            if (sm >= 160 && qkv_split_k > 1) {
                const int ctas = (int)blocks_x * qkv_split_k;
                int fit_cap = 0;
                if (ctas > 3 * sm && (ctas - 3 * sm) <= (sm / 2)) {
                    fit_cap = 3 * sm;
                } else if (ctas > 2 * sm && (ctas - 2 * sm) <= (sm / 2)) {
                    fit_cap = 2 * sm;
                }
                if (fit_cap > 0) {
                    const int fit_sk = fit_cap / (int)blocks_x;
                    if (fit_sk > 1) {
                        const int h_per_sk = (total_h128 + fit_sk - 1) / fit_sk;
                        qkv_split_k = (total_h128 + h_per_sk - 1) / h_per_sk;
                    } else {
                        qkv_split_k = 1;
                    }
                }
            }
        }
        if (qkv_split_k > 1 &&
            (size_t)qkv_split_k * total_n <= es_internal::EXL3_SPLITK_BUF_CAP) {
            float* d_sk_buf = es_internal::get_exl3_splitk_buf(stream);
            int32_t* d_sk_done = es_internal::get_exl3_splitk_done(stream);
            if (d_sk_buf && d_sk_done) {
                dim3 sk_grid(blocks_x, (unsigned)qkv_split_k, 1);
                if (q_bpw == k_bpw && q_bpw == v_bpw) {
                    switch (q_bpw) {
                        case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<3, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<4, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<5, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<6, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<8, cb>, sk_grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, d_sk_buf, d_sk_done);
                        default: return cudaErrorInvalidValue;
                    }
                }
                return es_internal::launch_kernel_pdl(
                    exl3_gemv_fast_wide_qkv_deinterleave_dyn_kernel<cb>, sk_grid, dim3(256, 1, 1), 0, stream,
                    fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
                    k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
                    v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, k_dim, d_sk_buf, d_sk_done);
            }
        }
        dim3 grid(blocks_x, 1, 1);
        float* no_sk = nullptr;
        int32_t* no_done = nullptr;
        if (q_bpw == k_bpw && q_bpw == v_bpw) {
            switch (q_bpw) {
                case 3: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<3, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                case 4: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<4, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                case 5: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<5, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                case 6: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<6, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                case 8: return es_internal::launch_kernel_pdl(exl3_gemv_fast_wide_qkv_deinterleave_same_kernel<8, cb>, grid, dim3(256, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, k_dim, no_sk, no_done);
                default: return cudaErrorInvalidValue;
            }
        }
        return es_internal::launch_kernel_pdl(
            exl3_gemv_fast_wide_qkv_deinterleave_dyn_kernel<cb>, grid, dim3(256, 1, 1), 0, stream,
            fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
            k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
            v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, k_dim, no_sk, no_done);
    }
    const size_t total_n = (size_t)q_n + (size_t)k_n + (size_t)v_n;
    const int sm = get_qkv_sm_count();
    const bool has_suh = (fast_q_suh != nullptr || fast_k_suh != nullptr || fast_v_suh != nullptr);
    const bool bpw_same = (q_bpw == k_bpw && q_bpw == v_bpw);
    int mma_split_k = es_choose_mma_splitk(
        (int)blocks_x, k_dim, rows, total_n, sm, has_suh,
        (bpw_same || (!has_suh && rows <= 8)) ? 4 : 3);
    if (sm >= 160 && rows >= 2 && rows <= 8 && blocks_x > 0 && blocks_x <= 160 &&
        mma_split_k < 4) {
        const int k_unit = has_suh ? 128 : 64;
        if ((k_dim % k_unit) == 0 && (k_dim / k_unit) >= 4 &&
            (size_t)blocks_x <= (size_t)es_internal::MMA_SPLITK_DONE_CAP &&
            4ULL * (size_t)rows * total_n <= es_internal::MMA_SPLITK_BUF_CAP) {
            mma_split_k = 4;
        }
    }
    float* d_sk_buf = nullptr;
    int32_t* d_sk_done = nullptr;
    if (mma_split_k > 1) {
        d_sk_buf = es_internal::get_mma_splitk_buf(stream);
        d_sk_done = es_internal::get_mma_splitk_done(stream);
        if (!d_sk_buf || !d_sk_done) {
            mma_split_k = 1;
            d_sk_buf = nullptr;
            d_sk_done = nullptr;
        }
    }
    dim3 mma_grid(blocks_x, (unsigned)mma_split_k, 1);
    if (q_bpw == k_bpw && q_bpw == v_bpw) {
        if (!has_suh) {
            if (rows <= 8) {
                switch (q_bpw) {
                    case 3: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<3, cb, false, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                    case 4: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<4, cb, false, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                    case 5: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<5, cb, false, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                    case 6: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<6, cb, false, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                    case 8: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<8, cb, false, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                    default: return cudaErrorInvalidValue;
                }
            }
            switch (q_bpw) {
                case 3: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<3, cb, false, false>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                case 4: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<4, cb, false, false>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                case 5: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<5, cb, false, false>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                case 6: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<6, cb, false, false>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                case 8: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<8, cb, false, false>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
                default: return cudaErrorInvalidValue;
            }
        }
        switch (q_bpw) {
            case 3: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<3, cb, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
            case 4: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<4, cb, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
            case 5: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<5, cb, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
            case 6: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<6, cb, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
            case 8: return es_internal::launch_kernel_pdl(exl3_gemv_mma_qkv_deinterleave_same_kernel<8, cb, true>, mma_grid, dim3(128, 1, 1), 0, stream, fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, head_dim, k_trellis, fast_k_suh, k_svh, k_out, k_n, v_trellis, fast_v_suh, v_svh, v_out, v_n, rows, k_dim, d_sk_buf, d_sk_done);
            default: return cudaErrorInvalidValue;
        }
    }
    if (!has_suh) {
        if (rows <= 8) {
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_qkv_deinterleave_dyn_kernel<cb, false, true>, mma_grid, dim3(128, 1, 1), 0, stream,
                fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
                k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
                v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, rows, k_dim, d_sk_buf, d_sk_done);
        }
        return es_internal::launch_kernel_pdl(
            exl3_gemv_mma_qkv_deinterleave_dyn_kernel<cb, false, false>, mma_grid, dim3(128, 1, 1), 0, stream,
            fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
            k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
            v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, rows, k_dim, d_sk_buf, d_sk_done);
    }
    return es_internal::launch_kernel_pdl(
        exl3_gemv_mma_qkv_deinterleave_dyn_kernel<cb, true>, mma_grid, dim3(128, 1, 1), 0, stream,
        fast_x_q, fast_x_k, fast_x_v, q_trellis, fast_q_suh, q_svh, q_out, gate_out, q_n, q_bpw, head_dim,
        k_trellis, fast_k_suh, k_svh, k_out, k_n, k_bpw,
        v_trellis, fast_v_suh, v_svh, v_out, v_n, v_bpw, rows, k_dim, d_sk_buf, d_sk_done);
}

__global__ __launch_bounds__(256)
void deinterleave_q_gate_f16_kernel(
    const half* __restrict__ qg_in,
    half* __restrict__ q_out,
    half* __restrict__ gate_out,
    int32_t rows,
    int32_t q_n,
    int32_t head_dim)
{
    const bool vec8 = ((head_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(qg_in) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(q_out) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate_out) & 15u) == 0u);
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    if (vec8) {
        const size_t total8 = ((size_t)rows * (size_t)q_n) >> 3;
        if (idx < total8) {
            const int32_t qn8 = q_n >> 3;
            const int32_t hd8 = head_dim >> 3;
            const int32_t row = (int32_t)(idx / (size_t)qn8);
            const int32_t col8 = (int32_t)(idx - (size_t)row * (size_t)qn8);
            const int32_t half_qn8 = qn8 >> 1;
            const int32_t chunk_idx = qkv_div_head_dim(col8, hd8);
            const int32_t h = chunk_idx >> 1;
            const int32_t in_off8 = col8 - chunk_idx * hd8;
            uint4* dst8 = reinterpret_cast<uint4*>((chunk_idx & 1) ? gate_out : q_out);
            dst8[(size_t)row * half_qn8 + (size_t)h * hd8 + in_off8] =
                reinterpret_cast<const uint4*>(qg_in)[idx];
        }
    } else {
        const size_t total = (size_t)rows * (size_t)q_n;
        if (idx < total) {
            const int32_t row = (int32_t)(idx / (size_t)q_n);
            const int32_t col = (int32_t)(idx - (size_t)row * (size_t)q_n);
            const int32_t half_qn = q_n >> 1;
            const int32_t chunk_idx = qkv_div_head_dim(col, head_dim);
            const int32_t h = chunk_idx >> 1;
            const int32_t in_off = col - chunk_idx * head_dim;
            half* dst = (chunk_idx & 1) ? gate_out : q_out;
            dst[(size_t)row * half_qn + (size_t)h * head_dim + in_off] = qg_in[idx];
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

}  // namespace

extern "C" {

es_status_t es_gemv_exl3_had_qkv_deinterleave(
    const void* x_f16,
    const void* q_trellis, const void* q_suh, const void* q_svh,
    void* q_out_f16, void* gate_out_f16, int32_t q_n, int32_t q_bpw, int32_t head_dim,
    const void* k_trellis, const void* k_suh, const void* k_svh,
    void* k_out_f16, int32_t k_n, int32_t k_bpw,
    const void* v_trellis, const void* v_suh, const void* v_svh,
    void* v_out_f16, int32_t v_n, int32_t v_bpw,
    int32_t rows, int32_t k, int32_t cb, es_stream_t stream)
{
    if (!x_f16 || !q_trellis || !q_out_f16 || !gate_out_f16 ||
        !k_trellis || !k_out_f16 || !v_trellis || !v_out_f16 ||
        k <= 0 || q_n <= 0 || k_n <= 0 || v_n <= 0 || head_dim <= 0 ||
        (k & 15) != 0 || (q_n & 15) != 0 || (k_n & 15) != 0 || (v_n & 15) != 0 ||
        (q_n % (2 * head_dim)) != 0 ||
        q_bpw < 1 || q_bpw > 8 || k_bpw < 1 || k_bpw > 8 || v_bpw < 1 || v_bpw > 8 ||
        cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    auto bpw_wide_ok = [](int32_t b) { return b == 3 || b == 4 || b == 5 || b == 6 || b == 8; };
    if (rows <= 63 && (k & 127) == 0 && (q_n & 127) == 0 && (k_n & 127) == 0 && (v_n & 127) == 0 &&
        (head_dim & 3) == 0 && bpw_wide_ok(q_bpw) && bpw_wide_ok(k_bpw) && bpw_wide_ok(v_bpw)) {
        cudaError_t err = cudaSuccess;
        switch (cb) {
            case 0: err = launch_exl3_wide_qkv_deinterleave_cb<0>(cu_stream, (const half*)x_f16, (const uint32_t*)q_trellis, (const half*)q_suh, (const half*)q_svh, (half*)q_out_f16, (half*)gate_out_f16, q_n, q_bpw, head_dim, (const uint32_t*)k_trellis, (const half*)k_suh, (const half*)k_svh, (half*)k_out_f16, k_n, k_bpw, (const uint32_t*)v_trellis, (const half*)v_suh, (const half*)v_svh, (half*)v_out_f16, v_n, v_bpw, rows, k); break;
            case 1: err = launch_exl3_wide_qkv_deinterleave_cb<1>(cu_stream, (const half*)x_f16, (const uint32_t*)q_trellis, (const half*)q_suh, (const half*)q_svh, (half*)q_out_f16, (half*)gate_out_f16, q_n, q_bpw, head_dim, (const uint32_t*)k_trellis, (const half*)k_suh, (const half*)k_svh, (half*)k_out_f16, k_n, k_bpw, (const uint32_t*)v_trellis, (const half*)v_suh, (const half*)v_svh, (half*)v_out_f16, v_n, v_bpw, rows, k); break;
            case 2: err = launch_exl3_wide_qkv_deinterleave_cb<2>(cu_stream, (const half*)x_f16, (const uint32_t*)q_trellis, (const half*)q_suh, (const half*)q_svh, (half*)q_out_f16, (half*)gate_out_f16, q_n, q_bpw, head_dim, (const uint32_t*)k_trellis, (const half*)k_suh, (const half*)k_svh, (half*)k_out_f16, k_n, k_bpw, (const uint32_t*)v_trellis, (const half*)v_suh, (const half*)v_svh, (half*)v_out_f16, v_n, v_bpw, rows, k); break;
            default: return ES_ERR_INVALID_ARG;
        }
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    void* work_x = nullptr;
    if (q_suh || k_suh || v_suh) {
        if ((size_t)rows * (size_t)k <= es_internal::HAD_X_SCRATCH_CAP) {
            half* d_had = es_internal::get_had_x_scratch(cu_stream);
            if (!d_had) return ES_ERR_CUDA;
            work_x = d_had;
        } else {
            work_x = es_internal::get_aux_f16_scratch(0, (size_t)rows * (size_t)k * sizeof(half), cu_stream);
            if (!work_x) return ES_ERR_CUDA;
        }
    }
    half* qg_tmp = es_internal::get_aux_f16_scratch(1, (size_t)rows * (size_t)q_n * sizeof(half), cu_stream);
    if (!qg_tmp) return ES_ERR_CUDA;

    es_status_t st = es_gemv_exl3_had(x_f16, q_trellis, q_suh, q_svh, work_x, qg_tmp, rows, k, q_n, q_bpw, cb, stream);
    if (st != ES_OK) return st;
    const bool deint_vec8 = ((head_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(qg_tmp) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(q_out_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate_out_f16) & 15u) == 0u);
    const size_t total_q = deint_vec8 ? (((size_t)rows * (size_t)q_n) >> 3) : ((size_t)rows * (size_t)q_n);
    if (es_internal::launch_kernel_pdl(
            deinterleave_q_gate_f16_kernel, dim3((unsigned)((total_q + 255) / 256)), dim3(256), 0, cu_stream,
            qg_tmp, (half*)q_out_f16, (half*)gate_out_f16, rows, q_n, head_dim) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    st = es_gemv_exl3_had(x_f16, k_trellis, k_suh, k_svh, work_x, k_out_f16, rows, k, k_n, k_bpw, cb, stream);
    if (st != ES_OK) return st;
    return es_gemv_exl3_had(x_f16, v_trellis, v_suh, v_svh, work_x, v_out_f16, rows, k, v_n, v_bpw, cb, stream);
}

}  // extern "C"

namespace es_internal {

void release_gemv_exl3_qkv_stream(cudaStream_t s) {
    if (!s) return;
    int cur_dev = -1;
    const bool have_dev = es_internal::es_pin_cur_device(cur_dev);
    qkv_had_x_on_release(have_dev ? cur_dev : -1, s);
}

}  // namespace es_internal
