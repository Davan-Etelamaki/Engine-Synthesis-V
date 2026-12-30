#include "es_kernels/nemochonk.h"
#include "common/es_stream_scratch.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
#include <mutex>

namespace {

using namespace nvcuda;

__device__ __forceinline__ uint4 nc_ld_evict_first_u32x4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile(
        "ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return __ldcs(ptr);
#endif
}

__device__ __forceinline__ float2 nc_decode_mul24_f32x2(uint32_t x0, uint32_t x1) {
    uint32_t p0 = (x0 & 0xffffu) * 0x00DCD12Du;
    uint32_t p1 = (x1 & 0xffffu) * 0x00DCD12Du;
    int32_t q0 = ((int32_t)__dp4a(p0, 0x01010101u, 0u) - 509) >> 2;
    int32_t q1 = ((int32_t)__dp4a(p1, 0x01010101u, 0u) - 509) >> 2;
    constexpr float S_FIX = 4.0f * 887.0f / 131072.0f;
    return make_float2((float)q0 * S_FIX, (float)q1 * S_FIX);
}

__device__ __forceinline__ void nc_warp_fwht128(
    float& v0, float& v1, float& v2, float& v3, int lane)
{
    float t0 = v0 + v1;
    float t1 = v0 - v1;
    float t2 = v2 + v3;
    float t3 = v2 - v3;
    v0 = t0 + t2;
    v2 = t0 - t2;
    v1 = t1 + t3;
    v3 = t1 - t3;

    #pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, m);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, m);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, m);
        const bool lo = ((lane & m) == 0);
        v0 = lo ? (v0 + o0) : (o0 - v0);
        v1 = lo ? (v1 + o1) : (o1 - v1);
        v2 = lo ? (v2 + o2) : (o2 - v2);
        v3 = lo ? (v3 + o3) : (o3 - v3);
    }

    constexpr float INV_SQRT_128 = 0.08838834764831843f;
    v0 *= INV_SQRT_128;
    v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128;
    v3 *= INV_SQRT_128;
}

__device__ __forceinline__ void nc_dq8_half35_mul24(
    const uint32_t* ptr, int t_offset, float2 frag0[2], float2 frag1[2])
{
    constexpr int KA = 3;
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        const int hi = (e7 - 1) >> 5;
        const int lo = (e7 - gspan) >> 5;
        const int s = (-e7) & 31;
        const uint32_t a = ptr[lo >= words ? lo - words : lo];
        const uint32_t b = ptr[hi >= words ? hi - words : hi];
        const uint32_t t = __funnelshift_r(b, a, s);
        w7 = t & 0xffffu;
        w6 = (t >> (KA + 1)) & 0xffffu;
        w5 = (t >> (2 * KA + 1)) & 0xffffu;
        w4 = (t >> (3 * KA + 2)) & 0xffffu;
    }
    {
        const int hi = (e3 - 1) >> 5;
        const int lo = (e3 - gspan) >> 5;
        const int s = (-e3) & 31;
        const uint32_t a = ptr[lo >= words ? lo - words : lo];
        const uint32_t b = ptr[hi >= words ? hi - words : hi];
        const uint32_t t = __funnelshift_r(b, a, s);
        w3 = t & 0xffffu;
        w2 = (t >> (KA + 1)) & 0xffffu;
        w1 = (t >> (2 * KA + 1)) & 0xffffu;
        w0 = (t >> (3 * KA + 2)) & 0xffffu;
    }
    frag0[0] = nc_decode_mul24_f32x2(w0, w1);
    frag0[1] = nc_decode_mul24_f32x2(w2, w3);
    frag1[0] = nc_decode_mul24_f32x2(w4, w5);
    frag1[1] = nc_decode_mul24_f32x2(w6, w7);
}

struct NcMoeRetiredPtr {
    void* ptr;
    NcMoeRetiredPtr* next;
};

constexpr int kNcMoeMaxDevs = 16;
constexpr int kNcMoeMaxStreams = 32;
constexpr size_t kNcMoeMaxDetPartialsFloats = (128ull << 20);  // 512 MiB cap for deterministic W2 partials

struct NcMoeF32Slot {
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    float* ptr = nullptr;
    size_t cap = 0;
};

struct NcMoeF32Table {
    std::mutex mu;
    NcMoeF32Slot slots[2][kNcMoeMaxDevs][kNcMoeMaxStreams];
    NcMoeRetiredPtr* retired[2][kNcMoeMaxDevs] = {};
};

static float* get_nc_moe_f32_scratch(size_t need_floats, bool eager_pool, cudaStream_t stream) {
    if (need_floats == 0) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kNcMoeMaxDevs) {
        (void)cudaGetLastError();
        return nullptr;
    }
    const int pool = eager_pool ? 1 : 0;
    static NcMoeF32Table tbl;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    std::lock_guard<std::mutex> lock(tbl.mu);

    int match = -1;
    int free_idx = -1;
    for (int i = 0; i < kNcMoeMaxStreams; ++i) {
        if (tbl.slots[pool][dev][i].valid) {
            if (tbl.slots[pool][dev][i].stream == stream) {
                match = i;
                break;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }

    size_t alloc_floats = need_floats < 131072u ? 131072u : need_floats;
    if (alloc_floats > SIZE_MAX / sizeof(float)) {
        return nullptr;
    }

    if (match >= 0) {
        NcMoeF32Slot& sl = tbl.slots[pool][dev][match];
        if (sl.cap >= need_floats && sl.ptr != nullptr) {
            if (capturing) sl.pinned_by_graph = true;
            return sl.ptr;
        }
        if (capturing) return nullptr;
        float* p = nullptr;
        if (cudaMalloc(&p, alloc_floats * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (sl.ptr != nullptr) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(p);
                return nullptr;
            }
            if (sl.pinned_by_graph) {
                tbl.retired[pool][dev] = new NcMoeRetiredPtr{sl.ptr, tbl.retired[pool][dev]};
            } else {
                (void)cudaFree(sl.ptr);
            }
        }
        sl.ptr = p;
        sl.cap = alloc_floats;
        sl.pinned_by_graph = false;
        return p;
    }

    if (free_idx < 0 || capturing) return nullptr;
    float* p = nullptr;
    if (cudaMalloc(&p, alloc_floats * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    NcMoeF32Slot& sl = tbl.slots[pool][dev][free_idx];
    sl.valid = true;
    sl.pinned_by_graph = false;
    sl.stream = stream;
    sl.ptr = p;
    sl.cap = alloc_floats;
    return p;
}

struct NcMoeGroupScratch {
    int32_t* counts;
    int32_t* offsets;
    int32_t* cursors;
    int32_t* sorted_rk;
    int pool;
    int dev;
    int slot_idx;
    bool reused;
};

struct NcMoeGroupSlot {
    bool valid = false;
    cudaStream_t stream = nullptr;
    int32_t* ptr = nullptr;
    size_t cap = 0;
    const int32_t* last_ids = nullptr;
    int32_t last_rk = 0;
    int32_t last_ne = 0;
    bool pinned_by_graph = false;
    NcMoeRetiredPtr* retired = nullptr;
};

static std::mutex g_nc_moe_group_mu;
static NcMoeGroupSlot g_nc_moe_group_slots[2][kNcMoeMaxDevs][kNcMoeMaxStreams];

static void nc_moe_group_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= kNcMoeMaxDevs) return;
    std::lock_guard<std::mutex> lock(g_nc_moe_group_mu);
    for (int pool = 0; pool < 2; ++pool) {
        for (int i = 0; i < kNcMoeMaxStreams; ++i) {
            NcMoeGroupSlot& sl = g_nc_moe_group_slots[pool][dev][i];
            if (sl.valid && sl.stream == s) {
                sl.pinned_by_graph = false;
            }
        }
    }
}

static void nc_moe_group_on_release(int cur_dev, cudaStream_t s) {
    int32_t act[kNcMoeMaxDevs] = {};
    for (int dev = 0; dev < kNcMoeMaxDevs; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        act[dev] = es_internal::es_dev_active_captured_graphs(dev);
    }
    std::lock_guard<std::mutex> lock(g_nc_moe_group_mu);
    for (int dev = 0; dev < kNcMoeMaxDevs; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        if (act[dev] > 0) continue;
        for (int pool = 0; pool < 2; ++pool) {
            for (int i = 0; i < kNcMoeMaxStreams; ++i) {
                NcMoeGroupSlot& sl = g_nc_moe_group_slots[pool][dev][i];
                if (sl.valid && sl.stream == s && !sl.pinned_by_graph) {
                    sl.valid = false;
                    sl.stream = nullptr;
                    sl.last_ids = nullptr;
                }
            }
        }
    }
}

static bool get_nc_moe_group_scratch(
    const int32_t* moe_ids,
    int32_t total_rk,
    int32_t num_experts,
    bool eager_pool,
    cudaStream_t stream,
    bool allow_reuse,
    NcMoeGroupScratch* out)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kNcMoeMaxDevs) return false;
    const int pool = eager_pool ? 1 : 0;

    const size_t ne = (size_t)num_experts;
    const size_t need_ints = 3u * ne + 1u + (size_t)total_rk;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    es_internal::es_register_stream_graph_unpin_cb(&nc_moe_group_on_unpin);
    es_internal::es_register_stream_release_cb(&nc_moe_group_on_release);

    std::lock_guard<std::mutex> lock(g_nc_moe_group_mu);
    int match = -1;
    int free_idx = -1;
    for (int i = 0; i < kNcMoeMaxStreams; ++i) {
        if (g_nc_moe_group_slots[pool][dev][i].valid) {
            if (g_nc_moe_group_slots[pool][dev][i].stream == stream) {
                match = i;
                break;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    const int slot_idx = (match >= 0) ? match : free_idx;
    if (slot_idx < 0) {
        return false;
    }
    NcMoeGroupSlot& s = g_nc_moe_group_slots[pool][dev][slot_idx];
    if (s.cap < need_ints || s.ptr == nullptr) {
        if (capturing) {
            return false;
        }
        size_t alloc_ints = need_ints < 65536u ? 65536u : need_ints;
        if (alloc_ints > SIZE_MAX / sizeof(int32_t)) {
            return false;
        }
        int32_t* p = nullptr;
        if (cudaMalloc(&p, alloc_ints * sizeof(int32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (s.ptr != nullptr) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(p);
                return false;
            }
            if (s.pinned_by_graph) {
                // Keep pointers alive permanently if captured by any CUDA graph.
                s.retired = new NcMoeRetiredPtr{s.ptr, s.retired};
            } else {
                (void)cudaFree(s.ptr);
            }
            s.pinned_by_graph = false;
            s.last_ids = nullptr;
        }
        s.ptr = p;
        s.cap = alloc_ints;
    }
    s.valid = true;
    s.stream = stream;
    if (capturing) {
        s.pinned_by_graph = true;
    }

    int32_t* base = s.ptr;
    out->counts = base;
    out->offsets = base + ne;
    out->cursors = base + 2u * ne + 1u;
    out->sorted_rk = base + 3u * ne + 1u;
    out->pool = pool;
    out->dev = dev;
    out->slot_idx = slot_idx;

    if (allow_reuse &&
        s.last_ids == moe_ids &&
        s.last_rk == total_rk &&
        s.last_ne == num_experts &&
        s.stream == stream) {
        out->reused = true;
        s.last_ids = nullptr;
        return true;
    }

    out->reused = false;
    s.last_ids = nullptr;
    s.last_rk = total_rk;
    s.last_ne = num_experts;
    return true;
}

static void commit_nc_moe_group_scratch(
    const NcMoeGroupScratch& gs,
    const int32_t* moe_ids,
    int32_t total_rk,
    int32_t num_experts,
    cudaStream_t stream,
    bool valid)
{
    if (gs.pool < 0 || gs.pool >= 2 ||
        gs.dev < 0 || gs.dev >= kNcMoeMaxDevs ||
        gs.slot_idx < 0 || gs.slot_idx >= kNcMoeMaxStreams) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_nc_moe_group_mu);
    NcMoeGroupSlot& s = g_nc_moe_group_slots[gs.pool][gs.dev][gs.slot_idx];
    if (!s.valid || s.stream != stream) {
        return;
    }
    if (valid) {
        s.last_ids = moe_ids;
        s.last_rk = total_rk;
        s.last_ne = num_experts;
    } else {
        s.last_ids = nullptr;
    }
}

__global__ __launch_bounds__(256)
void nc_moe_count_experts_kernel(
    const int32_t* __restrict__ moe_ids,
    int32_t* __restrict__ counts,
    int32_t total_rk,
    int32_t num_experts)
{
    const int32_t rk = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (rk < total_rk) {
        const int32_t eid = moe_ids[rk];
        if (eid >= 0 && eid < num_experts) {
            atomicAdd(&counts[eid], 1);
        }
    }
}

__global__ __launch_bounds__(32)
void nc_moe_prefix_sum_experts_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors,
    int32_t num_experts)
{
    if (threadIdx.x == 0) {
        int32_t sum = 0;
        for (int32_t e = 0; e < num_experts; ++e) {
            offsets[e] = sum;
            cursors[e] = sum;
            sum += counts[e];
        }
        offsets[num_experts] = sum;
    }
}

__global__ __launch_bounds__(256)
void nc_moe_scatter_rk_kernel(
    const int32_t* __restrict__ moe_ids,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_rk,
    int32_t total_rk,
    int32_t num_experts)
{
    const int32_t rk = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (rk < total_rk) {
        const int32_t eid = moe_ids[rk];
        if (eid >= 0 && eid < num_experts) {
            const int32_t pos = atomicAdd(&cursors[eid], 1);
            sorted_rk[pos] = rk;
        }
    }
}

static bool launch_nc_moe_group_sort(
    const int32_t* moe_ids,
    int32_t total_rk,
    int32_t num_experts,
    const NcMoeGroupScratch& gs,
    cudaStream_t cu_stream,
    bool commit_last)
{
    if (gs.reused) return true;
    if (cudaMemsetAsync(gs.counts, 0, (size_t)num_experts * sizeof(int32_t), cu_stream) != cudaSuccess) {
        commit_nc_moe_group_scratch(gs, moe_ids, total_rk, num_experts, cu_stream, false);
        return false;
    }
    const unsigned grid_rk = (unsigned)((total_rk + 255) / 256);
    nc_moe_count_experts_kernel<<<grid_rk, 256u, 0, cu_stream>>>(
        moe_ids, gs.counts, total_rk, num_experts);
    if (cudaGetLastError() != cudaSuccess) {
        commit_nc_moe_group_scratch(gs, moe_ids, total_rk, num_experts, cu_stream, false);
        return false;
    }
    nc_moe_prefix_sum_experts_kernel<<<1u, 32u, 0, cu_stream>>>(
        gs.counts, gs.offsets, gs.cursors, num_experts);
    if (cudaGetLastError() != cudaSuccess) {
        commit_nc_moe_group_scratch(gs, moe_ids, total_rk, num_experts, cu_stream, false);
        return false;
    }
    nc_moe_scatter_rk_kernel<<<grid_rk, 256u, 0, cu_stream>>>(
        moe_ids, gs.cursors, gs.sorted_rk, total_rk, num_experts);
    const bool ok = (cudaGetLastError() == cudaSuccess);
    commit_nc_moe_group_scratch(gs, moe_ids, total_rk, num_experts, cu_stream, ok && commit_last);
    return ok;
}

__global__ __launch_bounds__(128, 4)
void nc_moe_mul24_w1_wmma_f16_kernel(
    const half* __restrict__ latent_in,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_rk,
    void* const* __restrict__ w1_trellis_ptrs,
    void* const* __restrict__ w1_suh_ptrs,
    void* const* __restrict__ w1_svh_ptrs,
    half* __restrict__ out_act,
    int32_t top_k,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale)
{
    const int n_block = (int)blockIdx.x;
    const int eid = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int32_t offset = offsets[eid];
    const int32_t count = offsets[eid + 1] - offset;
    if (count <= 0) return;

    const int n_base = n_block * 128;
    const uint32_t* trellis = (const uint32_t*)w1_trellis_ptrs[eid];
    if (!trellis) {
        for (int32_t t = 0; t < count; ++t) {
            const int32_t rk = sorted_rk[offset + t];
            out_act[(size_t)rk * moe_inter + n_base + tid] = __float2half_rn(0.0f);
        }
        return;
    }
    const half* suh = w1_suh_ptrs ? (const half*)w1_suh_ptrs[eid] : nullptr;
    const half* svh = w1_svh_ptrs ? (const half*)w1_svh_ptrs[eid] : nullptr;

    union {
        half sh_x[16][128];
        float sh_out[16][128];
    } __shared__ smem;
    alignas(16) __shared__ uint32_t sh_tile[4][24];
    alignas(16) __shared__ half sh_w[4][16][16];

    const int ntiles = moe_inter >> 4;
    const int nt_base = n_block * 8 + warp_id * 2;
    const int k_blocks = latent_dim >> 7;
    const int n_loc = lane & 15;
    const int k_loc_base = (lane >> 4) << 3;

    for (int32_t t_base = 0; t_base < count; t_base += 16) {
        const int valid_t = (count - t_base < 16) ? (int)(count - t_base) : 16;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
        wmma::fill_fragment(c_frag[0], 0.0f);
        wmma::fill_fragment(c_frag[1], 0.0f);

        for (int kb = 0; kb < k_blocks; ++kb) {
            const int k_base = kb * 128 + lane * 4;
            float suh0 = 1.0f, suh1 = 1.0f, suh2 = 1.0f, suh3 = 1.0f;
            if (suh) {
                const half2 s01 = *reinterpret_cast<const half2*>(&suh[k_base + 0]);
                const half2 s23 = *reinterpret_cast<const half2*>(&suh[k_base + 2]);
                suh0 = __low2float(s01);
                suh1 = __high2float(s01);
                suh2 = __low2float(s23);
                suh3 = __high2float(s23);
            }

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t = warp_id + it * 4;
                if (t < valid_t) {
                    const int32_t rk = sorted_rk[offset + t_base + t];
                    const int32_t r = rk / top_k;
                    const half* xptr = &latent_in[(size_t)r * latent_dim + k_base];
                    const half2 x01 = *reinterpret_cast<const half2*>(xptr + 0);
                    const half2 x23 = *reinterpret_cast<const half2*>(xptr + 2);
                    float v0 = __low2float(x01) * suh0;
                    float v1 = __high2float(x01) * suh1;
                    float v2 = __low2float(x23) * suh2;
                    float v3 = __high2float(x23) * suh3;
                    nc_warp_fwht128(v0, v1, v2, v3, lane);
                    *reinterpret_cast<half2*>(&smem.sh_x[t][lane * 4 + 0]) = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<half2*>(&smem.sh_x[t][lane * 4 + 2]) = __floats2half2_rn(v2, v3);
                } else {
                    const half2 z = __floats2half2_rn(0.0f, 0.0f);
                    *reinterpret_cast<half2*>(&smem.sh_x[t][lane * 4 + 0]) = z;
                    *reinterpret_cast<half2*>(&smem.sh_x[t][lane * 4 + 2]) = z;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int kt = kb * 8 + kt_loc;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, &smem.sh_x[0][kt_loc * 16], 128);

                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int nt = nt_base + u;
                    const uint32_t* tp = trellis + ((size_t)kt * ntiles + nt) * 24u;
                    if (lane < 6) {
                        reinterpret_cast<uint4*>(sh_tile[warp_id])[lane] =
                            nc_ld_evict_first_u32x4(reinterpret_cast<const uint4*>(tp) + lane);
                    }
                    __syncwarp();

                    uint32_t w[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int t_idx = (lane << 3) + j;
                        const int b1 = (t_idx + 257) * 3;
                        const int b0 = b1 - 16;
                        const int i0 = b0 >> 5;
                        const int i1 = (b1 - 1) >> 5;
                        const int s0 = ((i1 + 1) << 5) - b1;
                        const uint32_t a = sh_tile[warp_id][i0 >= 24 ? i0 - 24 : i0];
                        const uint32_t b = sh_tile[warp_id][i1 >= 24 ? i1 - 24 : i1];
                        w[j] = __funnelshift_r(b, a, s0) & 0xffffu;
                    }
                    const float2 f00 = nc_decode_mul24_f32x2(w[0], w[1]);
                    const float2 f01 = nc_decode_mul24_f32x2(w[2], w[3]);
                    const float2 f10 = nc_decode_mul24_f32x2(w[4], w[5]);
                    const float2 f11 = nc_decode_mul24_f32x2(w[6], w[7]);

                    sh_w[warp_id][k_loc_base + 0][n_loc] = __float2half_rn(f00.x);
                    sh_w[warp_id][k_loc_base + 1][n_loc] = __float2half_rn(f00.y);
                    sh_w[warp_id][k_loc_base + 2][n_loc] = __float2half_rn(f01.x);
                    sh_w[warp_id][k_loc_base + 3][n_loc] = __float2half_rn(f01.y);
                    sh_w[warp_id][k_loc_base + 4][n_loc] = __float2half_rn(f10.x);
                    sh_w[warp_id][k_loc_base + 5][n_loc] = __float2half_rn(f10.y);
                    sh_w[warp_id][k_loc_base + 6][n_loc] = __float2half_rn(f11.x);
                    sh_w[warp_id][k_loc_base + 7][n_loc] = __float2half_rn(f11.y);
                    __syncwarp();

                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
                    wmma::load_matrix_sync(b_frag, &sh_w[warp_id][0][0], 16);
                    wmma::mma_sync(c_frag[u], a_frag, b_frag, c_frag[u]);
                }
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(&smem.sh_out[0][warp_id * 32 + 0], c_frag[0], 128, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.sh_out[0][warp_id * 32 + 16], c_frag[1], 128, wmma::mem_row_major);
        __syncthreads();

        const int n_off = n_base + lane * 4;
        float svh0 = 1.0f, svh1 = 1.0f, svh2 = 1.0f, svh3 = 1.0f;
        if (svh) {
            const half2 s01 = *reinterpret_cast<const half2*>(&svh[n_off + 0]);
            const half2 s23 = *reinterpret_cast<const half2*>(&svh[n_off + 2]);
            svh0 = __low2float(s01);
            svh1 = __high2float(s01);
            svh2 = __low2float(s23);
            svh3 = __high2float(s23);
        }
        auto act_fn = [clamp_scale](float y) -> float {
            if (!(y > 0.0f)) return 0.0f;
            float v = clamp_scale * tanhf(y / clamp_scale);
            return v * v;
        };
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int t = warp_id + it * 4;
            if (t < valid_t) {
                float v0 = smem.sh_out[t][lane * 4 + 0];
                float v1 = smem.sh_out[t][lane * 4 + 1];
                float v2 = smem.sh_out[t][lane * 4 + 2];
                float v3 = smem.sh_out[t][lane * 4 + 3];
                nc_warp_fwht128(v0, v1, v2, v3, lane);
                const int32_t rk = sorted_rk[offset + t_base + t];
                half* outp = &out_act[(size_t)rk * moe_inter + n_off];
                *reinterpret_cast<half2*>(outp + 0) = __floats2half2_rn(act_fn(v0 * svh0), act_fn(v1 * svh1));
                *reinterpret_cast<half2*>(outp + 2) = __floats2half2_rn(act_fn(v2 * svh2), act_fn(v3 * svh3));
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 4)
void nc_moe_mul24_w2_wmma_det_f32_kernel(
    const half* __restrict__ act_in,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_rk,
    const float* __restrict__ moe_weights,
    void* const* __restrict__ w2_trellis_ptrs,
    void* const* __restrict__ w2_suh_ptrs,
    void* const* __restrict__ w2_svh_ptrs,
    float* __restrict__ partials_f32,
    int32_t moe_inter,
    int32_t latent_dim)
{
    const int n_block = (int)blockIdx.x;
    const int eid = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int32_t offset = offsets[eid];
    const int32_t count = offsets[eid + 1] - offset;
    if (count <= 0) return;

    const int k_blocks = moe_inter >> 7;
    const int kb_per_split = (k_blocks + (int)gridDim.z - 1) / (int)gridDim.z;
    const int kb_start = (int)blockIdx.z * kb_per_split;
    const int kb_end = (kb_start + kb_per_split < k_blocks) ? (kb_start + kb_per_split) : k_blocks;
    const uint32_t* trellis = (const uint32_t*)w2_trellis_ptrs[eid];
    if (!trellis || kb_start >= kb_end) {
        const int n_col = n_block * 128 + tid;
        for (int32_t t = 0; t < count; ++t) {
            const int32_t rk = sorted_rk[offset + t];
            partials_f32[((size_t)rk * (size_t)gridDim.z + (size_t)blockIdx.z) * (size_t)latent_dim + (size_t)n_col] = 0.0f;
        }
        return;
    }
    const half* suh = w2_suh_ptrs ? (const half*)w2_suh_ptrs[eid] : nullptr;
    const half* svh = w2_svh_ptrs ? (const half*)w2_svh_ptrs[eid] : nullptr;

    union {
        half sh_x[16][128];
        float sh_out[16][128];
    } __shared__ smem;
    alignas(16) __shared__ uint32_t sh_tile[4][28];
    alignas(16) __shared__ half sh_w[4][16][16];

    const int ntiles = latent_dim >> 4;

    for (int32_t t_base = 0; t_base < count; t_base += 16) {
        const int valid_t = (count - t_base < 16) ? (int)(count - t_base) : 16;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2];
        wmma::fill_fragment(c_frag[0], 0.0f);
        wmma::fill_fragment(c_frag[1], 0.0f);

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int k_base = kb * 128 + lane * 4;
            float suh0 = 1.0f, suh1 = 1.0f, suh2 = 1.0f, suh3 = 1.0f;
            if (suh) {
                const half2 s01 = *reinterpret_cast<const half2*>(&suh[k_base + 0]);
                const half2 s23 = *reinterpret_cast<const half2*>(&suh[k_base + 2]);
                suh0 = __low2float(s01);
                suh1 = __high2float(s01);
                suh2 = __low2float(s23);
                suh3 = __high2float(s23);
            }

            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t = warp_id + it * 4;
                if (t < valid_t) {
                    const int32_t rk = sorted_rk[offset + t_base + t];
                    const half* xptr = &act_in[(size_t)rk * moe_inter + k_base];
                    const half2 x01 = *reinterpret_cast<const half2*>(xptr + 0);
                    const half2 x23 = *reinterpret_cast<const half2*>(xptr + 2);
                    float v0 = __low2float(x01) * suh0;
                    float v1 = __high2float(x01) * suh1;
                    float v2 = __low2float(x23) * suh2;
                    float v3 = __high2float(x23) * suh3;
                    nc_warp_fwht128(v0, v1, v2, v3, lane);
                    *reinterpret_cast<half2*>(&smem.sh_x[t][lane * 4 + 0]) = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<half2*>(&smem.sh_x[t][lane * 4 + 2]) = __floats2half2_rn(v2, v3);
                } else {
                    const half2 z = __floats2half2_rn(0.0f, 0.0f);
                    *reinterpret_cast<half2*>(&smem.sh_x[t][lane * 4 + 0]) = z;
                    *reinterpret_cast<half2*>(&smem.sh_x[t][lane * 4 + 2]) = z;
                }
            }
            __syncthreads();

            const int nt_base = (int)blockIdx.x * 8 + warp_id * 2;
            const int n_loc = lane & 15;
            const int k_loc_base = (lane >> 4) << 3;
            #pragma unroll
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int kt = kb * 8 + kt_loc;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, &smem.sh_x[0][kt_loc * 16], 128);

                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int nt = nt_base + u;
                    const uint32_t* tp = trellis + ((size_t)kt * ntiles + nt) * 28u;
                    if (lane < 7) {
                        reinterpret_cast<uint4*>(sh_tile[warp_id])[lane] =
                            nc_ld_evict_first_u32x4(reinterpret_cast<const uint4*>(tp) + lane);
                    }
                    __syncwarp();

                    float2 f0[2], f1[2];
                    nc_dq8_half35_mul24(sh_tile[warp_id], lane << 3, f0, f1);

                    sh_w[warp_id][k_loc_base + 0][n_loc] = __float2half_rn(f0[0].x);
                    sh_w[warp_id][k_loc_base + 1][n_loc] = __float2half_rn(f0[0].y);
                    sh_w[warp_id][k_loc_base + 2][n_loc] = __float2half_rn(f0[1].x);
                    sh_w[warp_id][k_loc_base + 3][n_loc] = __float2half_rn(f0[1].y);
                    sh_w[warp_id][k_loc_base + 4][n_loc] = __float2half_rn(f1[0].x);
                    sh_w[warp_id][k_loc_base + 5][n_loc] = __float2half_rn(f1[0].y);
                    sh_w[warp_id][k_loc_base + 6][n_loc] = __float2half_rn(f1[1].x);
                    sh_w[warp_id][k_loc_base + 7][n_loc] = __float2half_rn(f1[1].y);
                    __syncwarp();

                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
                    wmma::load_matrix_sync(b_frag, &sh_w[warp_id][0][0], 16);
                    wmma::mma_sync(c_frag[u], a_frag, b_frag, c_frag[u]);
                }
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(&smem.sh_out[0][warp_id * 32 + 0], c_frag[0], 128, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.sh_out[0][warp_id * 32 + 16], c_frag[1], 128, wmma::mem_row_major);
        __syncthreads();

        const int n_off = (int)blockIdx.x * 128 + lane * 4;
        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int t = warp_id + it * 4;
            if (t < valid_t) {
                float v0 = smem.sh_out[t][lane * 4 + 0];
                float v1 = smem.sh_out[t][lane * 4 + 1];
                float v2 = smem.sh_out[t][lane * 4 + 2];
                float v3 = smem.sh_out[t][lane * 4 + 3];
                nc_warp_fwht128(v0, v1, v2, v3, lane);
                const int32_t rk = sorted_rk[offset + t_base + t];
                const float mw = moe_weights[rk];
                float* dst = &partials_f32[((size_t)rk * (size_t)gridDim.z + (size_t)blockIdx.z) * (size_t)latent_dim + (size_t)n_off];
                if (svh) {
                    const half2 s01 = *reinterpret_cast<const half2*>(&svh[n_off + 0]);
                    const half2 s23 = *reinterpret_cast<const half2*>(&svh[n_off + 2]);
                    dst[0] = v0 * __low2float(s01) * mw;
                    dst[1] = v1 * __high2float(s01) * mw;
                    dst[2] = v2 * __low2float(s23) * mw;
                    dst[3] = v3 * __high2float(s23) * mw;
                } else {
                    dst[0] = v0 * mw;
                    dst[1] = v1 * mw;
                    dst[2] = v2 * mw;
                    dst[3] = v3 * mw;
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 8)
void nc_moe_mul24_w1_act_f16_kernel(
    const half* __restrict__ latent_in,
    const int32_t* __restrict__ moe_ids,
    void* const* __restrict__ w1_trellis_ptrs,
    void* const* __restrict__ w1_suh_ptrs,
    void* const* __restrict__ w1_svh_ptrs,
    half* __restrict__ out_act,
    int32_t top_k,
    int32_t num_experts,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale)
{
    const int rk = (int)blockIdx.x;
    const int n_block = (int)blockIdx.y;
    const int r = rk / top_k;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int n_base = n_block * 128;
    const int32_t eid = moe_ids[rk];
    if (eid < 0 || eid >= num_experts) {
        out_act[(size_t)rk * moe_inter + n_base + tid] = __float2half_rn(0.0f);
        return;
    }
    const uint32_t* trellis = (const uint32_t*)w1_trellis_ptrs[eid];
    if (!trellis) {
        out_act[(size_t)rk * moe_inter + n_base + tid] = __float2half_rn(0.0f);
        return;
    }
    const half* suh = w1_suh_ptrs ? (const half*)w1_suh_ptrs[eid] : nullptr;
    const half* svh = w1_svh_ptrs ? (const half*)w1_svh_ptrs[eid] : nullptr;

    __shared__ float sh_x[128];
    alignas(16) __shared__ uint32_t sh_tile[4][24];

    const int ntiles = moe_inter >> 4;
    const int nt_base = n_block * 8 + warp_id * 2;
    const int r_base = 8 * (lane >> 4);
    const int k_blocks = latent_dim >> 7;
    const half* x_row = latent_in + (size_t)r * latent_dim;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int kb = 0; kb < k_blocks; ++kb) {
        if (warp_id == 0) {
            const int k_base = kb * 128 + lane * 4;
            const half2 x01 = *reinterpret_cast<const half2*>(&x_row[k_base + 0]);
            const half2 x23 = *reinterpret_cast<const half2*>(&x_row[k_base + 2]);
            float v0 = __low2float(x01);
            float v1 = __high2float(x01);
            float v2 = __low2float(x23);
            float v3 = __high2float(x23);
            if (suh) {
                const half2 s01 = *reinterpret_cast<const half2*>(&suh[k_base + 0]);
                const half2 s23 = *reinterpret_cast<const half2*>(&suh[k_base + 2]);
                v0 *= __low2float(s01);
                v1 *= __high2float(s01);
                v2 *= __low2float(s23);
                v3 *= __high2float(s23);
            }
            nc_warp_fwht128(v0, v1, v2, v3, lane);
            sh_x[lane * 4 + 0] = v0;
            sh_x[lane * 4 + 1] = v1;
            sh_x[lane * 4 + 2] = v2;
            sh_x[lane * 4 + 3] = v3;
        }
        __syncthreads();

        #pragma unroll
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const int kt = kb * 8 + kt_loc;
            const int x_base = kt_loc * 16 + r_base;
            const float x0 = sh_x[x_base + 0];
            const float x1 = sh_x[x_base + 1];
            const float x2 = sh_x[x_base + 2];
            const float x3 = sh_x[x_base + 3];
            const float x4 = sh_x[x_base + 4];
            const float x5 = sh_x[x_base + 5];
            const float x6 = sh_x[x_base + 6];
            const float x7 = sh_x[x_base + 7];

            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int nt = nt_base + t;
                const uint32_t* tp = trellis + ((size_t)kt * ntiles + nt) * 24u;
                if (lane < 6) {
                    reinterpret_cast<uint4*>(sh_tile[warp_id])[lane] =
                        nc_ld_evict_first_u32x4(reinterpret_cast<const uint4*>(tp) + lane);
                }
                __syncwarp();

                uint32_t w[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int t_idx = (lane << 3) + j;
                    const int b1 = (t_idx + 257) * 3;
                    const int b0 = b1 - 16;
                    const int i0 = b0 >> 5;
                    const int i1 = (b1 - 1) >> 5;
                    const int s0 = ((i1 + 1) << 5) - b1;
                    const uint32_t a = sh_tile[warp_id][i0 >= 24 ? i0 - 24 : i0];
                    const uint32_t b = sh_tile[warp_id][i1 >= 24 ? i1 - 24 : i1];
                    w[j] = __funnelshift_r(b, a, s0) & 0xffffu;
                }
                const float2 f00 = nc_decode_mul24_f32x2(w[0], w[1]);
                const float2 f01 = nc_decode_mul24_f32x2(w[2], w[3]);
                const float2 f10 = nc_decode_mul24_f32x2(w[4], w[5]);
                const float2 f11 = nc_decode_mul24_f32x2(w[6], w[7]);

                float dot =
                    x0 * f00.x + x1 * f00.y +
                    x2 * f01.x + x3 * f01.y +
                    x4 * f10.x + x5 * f10.y +
                    x6 * f11.x + x7 * f11.y;
                if (t == 0) acc0 += dot;
                else acc1 += dot;
                __syncwarp();
            }
        }
        __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 16);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 16);
    if (lane < 16) {
        sh_x[warp_id * 32 + lane] = acc0;
        sh_x[warp_id * 32 + 16 + lane] = acc1;
    }
    __syncthreads();
    if (warp_id == 0) {
        float v0 = sh_x[lane * 4 + 0];
        float v1 = sh_x[lane * 4 + 1];
        float v2 = sh_x[lane * 4 + 2];
        float v3 = sh_x[lane * 4 + 3];
        nc_warp_fwht128(v0, v1, v2, v3, lane);
        const int n_off = n_base + lane * 4;
        if (svh) {
            const half2 s01 = *reinterpret_cast<const half2*>(&svh[n_off + 0]);
            const half2 s23 = *reinterpret_cast<const half2*>(&svh[n_off + 2]);
            v0 *= __low2float(s01);
            v1 *= __high2float(s01);
            v2 *= __low2float(s23);
            v3 *= __high2float(s23);
        }
        auto act_fn = [clamp_scale](float y) -> float {
            if (!(y > 0.0f)) return 0.0f;
            float v = clamp_scale * tanhf(y / clamp_scale);
            return v * v;
        };
        half* outp = &out_act[(size_t)rk * moe_inter + n_off];
        *reinterpret_cast<half2*>(outp + 0) = __floats2half2_rn(act_fn(v0), act_fn(v1));
        *reinterpret_cast<half2*>(outp + 2) = __floats2half2_rn(act_fn(v2), act_fn(v3));
    }
}

__global__ __launch_bounds__(128, 8)
void nc_moe_mul24_w2_accum_det_f32_kernel(
    const half* __restrict__ act_in,
    const int32_t* __restrict__ moe_ids,
    const float* __restrict__ moe_weights,
    void* const* __restrict__ w2_trellis_ptrs,
    void* const* __restrict__ w2_suh_ptrs,
    void* const* __restrict__ w2_svh_ptrs,
    float* __restrict__ partials_f32,
    int32_t num_experts,
    int32_t moe_inter,
    int32_t latent_dim)
{
    const int rk = (int)blockIdx.x;
    const int n_block = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_base = n_block * 128;
    const int split_k = (int)gridDim.z;
    const int sk = (int)blockIdx.z;

    const int32_t eid = moe_ids[rk];
    if (eid < 0 || eid >= num_experts) return;
    const int k_blocks = moe_inter >> 7;
    const int kb_per_split = (k_blocks + split_k - 1) / split_k;
    const int kb_start = sk * kb_per_split;
    const int kb_end = (kb_start + kb_per_split < k_blocks) ? (kb_start + kb_per_split) : k_blocks;
    const uint32_t* trellis = (const uint32_t*)w2_trellis_ptrs[eid];
    if (!trellis || kb_start >= kb_end) {
        partials_f32[((size_t)rk * (size_t)split_k + (size_t)sk) * (size_t)latent_dim + (size_t)(n_base + tid)] = 0.0f;
        return;
    }
    const half* suh = w2_suh_ptrs ? (const half*)w2_suh_ptrs[eid] : nullptr;
    const half* svh = w2_svh_ptrs ? (const half*)w2_svh_ptrs[eid] : nullptr;

    __shared__ float sh_x[128];
    alignas(16) __shared__ uint32_t sh_tile[4][28];

    const int ntiles = latent_dim >> 4;
    const int nt_base = n_block * 8 + warp_id * 2;
    const int r_base = 8 * (lane >> 4);
    const half* x_row = act_in + (size_t)rk * moe_inter;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        if (warp_id == 0) {
            const int k_base = kb * 128 + lane * 4;
            const half2 x01 = *reinterpret_cast<const half2*>(&x_row[k_base + 0]);
            const half2 x23 = *reinterpret_cast<const half2*>(&x_row[k_base + 2]);
            float v0 = __low2float(x01);
            float v1 = __high2float(x01);
            float v2 = __low2float(x23);
            float v3 = __high2float(x23);
            if (suh) {
                const half2 s01 = *reinterpret_cast<const half2*>(&suh[k_base + 0]);
                const half2 s23 = *reinterpret_cast<const half2*>(&suh[k_base + 2]);
                v0 *= __low2float(s01);
                v1 *= __high2float(s01);
                v2 *= __low2float(s23);
                v3 *= __high2float(s23);
            }
            nc_warp_fwht128(v0, v1, v2, v3, lane);
            sh_x[lane * 4 + 0] = v0;
            sh_x[lane * 4 + 1] = v1;
            sh_x[lane * 4 + 2] = v2;
            sh_x[lane * 4 + 3] = v3;
        }
        __syncthreads();

        #pragma unroll
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const int kt = kb * 8 + kt_loc;
            const int x_base = kt_loc * 16 + r_base;
            const float x0 = sh_x[x_base + 0];
            const float x1 = sh_x[x_base + 1];
            const float x2 = sh_x[x_base + 2];
            const float x3 = sh_x[x_base + 3];
            const float x4 = sh_x[x_base + 4];
            const float x5 = sh_x[x_base + 5];
            const float x6 = sh_x[x_base + 6];
            const float x7 = sh_x[x_base + 7];

            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int nt = nt_base + t;
                const uint32_t* tp = trellis + ((size_t)kt * ntiles + nt) * 28u;
                if (lane < 7) {
                    reinterpret_cast<uint4*>(sh_tile[warp_id])[lane] =
                        nc_ld_evict_first_u32x4(reinterpret_cast<const uint4*>(tp) + lane);
                }
                __syncwarp();

                float2 f0[2], f1[2];
                nc_dq8_half35_mul24(sh_tile[warp_id], lane << 3, f0, f1);

                float dot =
                    x0 * f0[0].x + x1 * f0[0].y +
                    x2 * f0[1].x + x3 * f0[1].y +
                    x4 * f1[0].x + x5 * f1[0].y +
                    x6 * f1[1].x + x7 * f1[1].y;
                if (t == 0) acc0 += dot;
                else acc1 += dot;
                __syncwarp();
            }
        }
        __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 16);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 16);
    if (lane < 16) {
        sh_x[warp_id * 32 + lane] = acc0;
        sh_x[warp_id * 32 + 16 + lane] = acc1;
    }
    __syncthreads();
    if (warp_id == 0) {
        float v0 = sh_x[lane * 4 + 0];
        float v1 = sh_x[lane * 4 + 1];
        float v2 = sh_x[lane * 4 + 2];
        float v3 = sh_x[lane * 4 + 3];
        nc_warp_fwht128(v0, v1, v2, v3, lane);
        const int n_off = n_base + lane * 4;
        if (svh) {
            const half2 s01 = *reinterpret_cast<const half2*>(&svh[n_off + 0]);
            const half2 s23 = *reinterpret_cast<const half2*>(&svh[n_off + 2]);
            v0 *= __low2float(s01);
            v1 *= __high2float(s01);
            v2 *= __low2float(s23);
            v3 *= __high2float(s23);
        }
        const float mw = moe_weights[rk];
        float* dst = &partials_f32[((size_t)rk * (size_t)split_k + (size_t)sk) * (size_t)latent_dim + (size_t)n_off];
        dst[0] = v0 * mw;
        dst[1] = v1 * mw;
        dst[2] = v2 * mw;
        dst[3] = v3 * mw;
    }
}

__global__ __launch_bounds__(256)
void nc_moe_det_reduce_f32_to_f16_kernel(
    const float* __restrict__ partials,
    const int32_t* __restrict__ moe_ids,
    half* __restrict__ out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t split_k,
    int32_t num_experts,
    int32_t latent_dim)
{
    const int32_t n = (int32_t)blockIdx.x * blockDim.x + (int32_t)threadIdx.x;
    if (n >= latent_dim) return;
    const size_t row_stride = (size_t)top_k * (size_t)split_k * (size_t)latent_dim;
    const size_t split_stride = (size_t)split_k * (size_t)latent_dim;
    for (int32_t r = (int32_t)blockIdx.y; r < rows; r += (int32_t)gridDim.y) {
        const float* p_row = partials + (size_t)r * row_stride + (size_t)n;
        const int32_t* ids_row = moe_ids + (size_t)r * (size_t)top_k;
        float acc = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t eid = ids_row[k];
            if (eid < 0 || eid >= num_experts) continue;
            const float* pk = p_row + (size_t)k * split_stride;
            for (int32_t s = 0; s < split_k; ++s) {
                acc += pk[(size_t)s * (size_t)latent_dim];
            }
        }
        out_f16[(size_t)r * (size_t)latent_dim + (size_t)n] = __float2half_rn(acc);
    }
}

static es_status_t launch_nc_moe_mul24_w2_det_chunk(
    const half* act_in,
    const int32_t* moe_ids,
    const float* moe_weights,
    void* const* w2_trellis_ptrs,
    void* const* w2_suh_ptrs,
    void* const* w2_svh_ptrs,
    half* out_sum_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t moe_inter,
    int32_t latent_dim,
    unsigned split_k,
    bool allow_reuse,
    cudaStream_t cu_stream)
{
    const int32_t total_rk = rows * top_k;
    const bool eager_pool = (rows >= 16);
    const size_t rk_lat = (size_t)total_rk * (size_t)latent_dim;
    if (split_k == 0 || rk_lat > kNcMoeMaxDetPartialsFloats / (size_t)split_k) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t det_need = rk_lat * (size_t)split_k;

    float* partials_f32 = get_nc_moe_f32_scratch(det_need, eager_pool, cu_stream);
    if (!partials_f32) return ES_ERR_CUDA;

    // Both wmma_det (rows>=16) and accum_det (rows<16) share identical split_k
    // boundaries and fixed ascending (k, s) reduction order in det_reduce.
    bool launched_wmma = false;
    if (rows >= 16) {
        NcMoeGroupScratch gs{};
        if (get_nc_moe_group_scratch(moe_ids, total_rk, num_experts, eager_pool, cu_stream, allow_reuse, &gs)) {
            if (!launch_nc_moe_group_sort(moe_ids, total_rk, num_experts, gs, cu_stream, false)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)(latent_dim >> 7), (unsigned)num_experts, split_k);
            dim3 block(128u, 1u, 1u);
            nc_moe_mul24_w2_wmma_det_f32_kernel<<<grid, block, 0, cu_stream>>>(
                act_in, gs.offsets, gs.sorted_rk, moe_weights,
                w2_trellis_ptrs, w2_suh_ptrs, w2_svh_ptrs,
                partials_f32, moe_inter, latent_dim);
            if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
            launched_wmma = true;
        }
    }
    if (!launched_wmma) {
        if ((latent_dim >> 7) > 65535) {
            return ES_ERR_INVALID_ARG;
        }
        dim3 grid((unsigned)total_rk, (unsigned)(latent_dim >> 7), split_k);
        dim3 block(128u, 1u, 1u);
        nc_moe_mul24_w2_accum_det_f32_kernel<<<grid, block, 0, cu_stream>>>(
            act_in, moe_ids, moe_weights, w2_trellis_ptrs, w2_suh_ptrs, w2_svh_ptrs,
            partials_f32, num_experts, moe_inter, latent_dim);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }

    const uint32_t red_block = 256u;
    const uint32_t red_gx = (uint32_t)((latent_dim + (int32_t)red_block - 1) / (int32_t)red_block);
    const uint32_t red_gy = (uint32_t)(rows < 65535 ? rows : 65535);
    nc_moe_det_reduce_f32_to_f16_kernel<<<dim3(red_gx, red_gy), red_block, 0, cu_stream>>>(
        partials_f32, moe_ids, out_sum_f16, rows, top_k, (int32_t)split_k, num_experts, latent_dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // namespace

extern "C" {

es_status_t es_nc_moe_mul24_w1_act_f16(
    const void* latent_in_f16,
    const int32_t* moe_ids,
    void* const* w1_trellis_ptrs,
    void* const* w1_suh_ptrs,
    void* const* w1_svh_ptrs,
    void* out_act_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale,
    es_stream_t stream)
{
    if (!latent_in_f16 || !moe_ids || !w1_trellis_ptrs || !out_act_f16 ||
        rows < 0 || top_k <= 0 || num_experts <= 0 ||
        latent_dim <= 0 || (latent_dim & 127) != 0 ||
        moe_inter <= 0 || (moe_inter & 127) != 0 ||
        clamp_scale <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int32_t total_rk = rows * top_k;
    if (rows >= 16) {
        NcMoeGroupScratch gs{};
        if (get_nc_moe_group_scratch(moe_ids, total_rk, num_experts, true, cu_stream, false, &gs)) {
            if (!launch_nc_moe_group_sort(moe_ids, total_rk, num_experts, gs, cu_stream, true)) {
                return ES_ERR_CUDA;
            }
            dim3 grid((unsigned)(moe_inter >> 7), (unsigned)num_experts, 1u);
            dim3 block(128u, 1u, 1u);
            nc_moe_mul24_w1_wmma_f16_kernel<<<grid, block, 0, cu_stream>>>(
                (const half*)latent_in_f16, gs.offsets, gs.sorted_rk,
                w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs,
                (half*)out_act_f16, top_k, latent_dim, moe_inter, clamp_scale);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }
    if ((moe_inter >> 7) > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid((unsigned)total_rk, (unsigned)(moe_inter >> 7), 1u);
    dim3 block(128u, 1u, 1u);
    nc_moe_mul24_w1_act_f16_kernel<<<grid, block, 0, cu_stream>>>(
        (const half*)latent_in_f16, moe_ids, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs,
        (half*)out_act_f16, top_k, num_experts, latent_dim, moe_inter, clamp_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_moe_mul24_w2_accum_f16(
    const void* act_in_f16,
    const int32_t* moe_ids,
    const float* moe_weights,
    void* const* w2_trellis_ptrs,
    void* const* w2_suh_ptrs,
    void* const* w2_svh_ptrs,
    void* out_sum_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t moe_inter,
    int32_t latent_dim,
    es_stream_t stream)
{
    if (!act_in_f16 || !moe_ids || !moe_weights || !w2_trellis_ptrs || !out_sum_f16 ||
        rows < 0 || top_k <= 0 || num_experts <= 0 ||
        moe_inter <= 0 || (moe_inter & 127) != 0 ||
        latent_dim <= 0 || (latent_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    if ((int64_t)rows * (int64_t)top_k > 0x7fffffffLL ||
        (size_t)top_k > kNcMoeMaxDetPartialsFloats / (size_t)latent_dim) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const size_t rk_per_row = (size_t)top_k * (size_t)latent_dim;
    const unsigned want_split_k = ((moe_inter >> 7) >= 4) ? 4u : 1u;
    const unsigned eff_split_k = ((size_t)want_split_k <= kNcMoeMaxDetPartialsFloats / rk_per_row)
        ? want_split_k : 1u;
    const size_t max_rows_cap = kNcMoeMaxDetPartialsFloats / (rk_per_row * (size_t)eff_split_k);
    const int32_t chunk_rows = (max_rows_cap < (size_t)rows) ? (int32_t)max_rows_cap : rows;
    if (chunk_rows <= 0) return ES_ERR_INVALID_ARG;

    for (int32_t r_off = 0; r_off < rows; r_off += chunk_rows) {
        const int32_t cur_rows = (rows - r_off < chunk_rows) ? (rows - r_off) : chunk_rows;
        const bool allow_reuse = (r_off == 0 && cur_rows == rows && rows >= 16);
        const es_status_t st = launch_nc_moe_mul24_w2_det_chunk(
            (const half*)act_in_f16 + (size_t)r_off * (size_t)top_k * (size_t)moe_inter,
            moe_ids + (size_t)r_off * (size_t)top_k,
            moe_weights + (size_t)r_off * (size_t)top_k,
            w2_trellis_ptrs, w2_suh_ptrs, w2_svh_ptrs,
            (half*)out_sum_f16 + (size_t)r_off * (size_t)latent_dim,
            cur_rows, top_k, num_experts, moe_inter, latent_dim,
            eff_split_k, allow_reuse, cu_stream);
        if (st != ES_OK) return st;
    }
    return ES_OK;
}

}  // extern "C"
