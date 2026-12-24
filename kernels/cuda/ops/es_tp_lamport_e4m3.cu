// Push-Only Double-Buffered Flag-Free (-0.0 / 0x8000) Lamport TP All-Reduce
// with Host Fault-Release, Pre-Ada Branchless Exact E4M3x4 -> FP32 Bit-Shift,
// and Order-Independent Two-Pass XOR xxHash32 KV Page Hash.
// Spill-free (STACK:0 LOCAL:0) across sm_87, sm_89, sm_120a; zero static globals.

#include "es_kernels/es_gdn_tp_gap.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint16_t ES_LAMPORT_SENTINEL = 0x8000u; // BF16 -0.0
constexpr int ES_LAMPORT_MAX_WORLD = 8;
constexpr int ES_LAMPORT_THREADS = 256;
constexpr int ES_LAMPORT_MAX_BLOCKS = 32; // Bounded grid for multi-stream single-GPU co-residency

constexpr uint32_t ES_XXH_PRIME32_1 = 0x9E3779B1u;
constexpr uint32_t ES_XXH_PRIME32_2 = 0x85EBCA77u;
constexpr uint32_t ES_XXH_PRIME32_3 = 0xC2B2AE3Du;
constexpr uint32_t ES_XXH_PRIME32_4 = 0x27D4EB2Fu;
constexpr uint32_t ES_XXH_PRIME32_5 = 0x165667B1u;

// System-scope release store / acquire load for UVA peer staging & host fault flag.
__device__ __forceinline__ void st_release_sys_u16(uint16_t* ptr, uint16_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.release.sys.b16 [%0], %1;" :: "l"(ptr), "h"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint16_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint16_t ld_acquire_sys_u16(const uint16_t* ptr) {
    uint16_t val = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.acquire.sys.b16 %0, [%1];" : "=h"(val) : "l"(ptr) : "memory");
#else
    val = *reinterpret_cast<const volatile uint16_t*>(ptr);
    __threadfence_system();
#endif
    return val;
}

__device__ __forceinline__ int32_t ld_acquire_sys_i32(const int32_t* ptr) {
    int32_t val = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
    val = *reinterpret_cast<const volatile int32_t*>(ptr);
    __threadfence_system();
#endif
    return val;
}

__device__ __forceinline__ void lamport_poll_backoff() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("nanosleep.u32 64;");
#endif
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits = 0u;
    asm("mov.b16 %0, %1;" : "=h"(bits) : "h"(*reinterpret_cast<const uint16_t*>(&b)));
    return bits;
}

// ============================================================================
// 2a. Initialize double-buffered Lamport staging inbox to -0.0 (0x8000).
// ============================================================================
__global__ void __launch_bounds__(ES_LAMPORT_THREADS, 2)
es_tp_lamport_init_buf_bf16_kernel(
    uint16_t* __restrict__ peer_buf,
    int64_t total_u16)
{
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = tid; i < total_u16; i += stride) {
        peer_buf[i] = ES_LAMPORT_SENTINEL;
    }
}

// ============================================================================
// 2b. Push-only double-buffered flag-free (-0.0 / 0x8000) Lamport one-shot
//     TP all-reduce with host fault-release clean exit.
//     - Converts -0.0 (0x8000) -> +0.0 (0x0000) before pushing to every peer.
//     - Polls local inbox words != 0x8000 (zero separate flag round-trip).
//     - Accumulates in fixed rank order 0..world_size-1 in FP32, single BF16 round.
//     - Resets consumed inbox words back to 0x8000 for reuse on step + 2.
// ============================================================================
__global__ void __launch_bounds__(ES_LAMPORT_THREADS, 2)
es_tp_lamport_allreduce_bf16_kernel(
    const uint16_t* __restrict__ in_bf16,
    uint16_t* __restrict__ out_bf16,
    uint16_t* const* __restrict__ peer_bufs,
    const int32_t* __restrict__ fault_flag,
    int32_t* __restrict__ fault_triggered,
    int32_t my_rank,
    int32_t world_size,
    int32_t num_elems,
    int32_t buf_idx)
{
    const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                      + static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);

    const int64_t slot_elems = static_cast<int64_t>(world_size) * static_cast<int64_t>(num_elems);
    const int64_t buf_base = static_cast<int64_t>(buf_idx) * slot_elems;
    const int64_t my_push_off = buf_base + static_cast<int64_t>(my_rank) * static_cast<int64_t>(num_elems);
    uint16_t* const my_inbox = peer_bufs[my_rank] + buf_base;

    // Phase 1: Push sanitized BF16 words (-0.0 -> +0.0) to all peers (including self).
    for (int32_t i = tid; i < num_elems; i += stride) {
        uint16_t w = in_bf16[i];
        if (w == ES_LAMPORT_SENTINEL) {
            w = 0x0000u;
        }
        for (int32_t dst = 0; dst < world_size; ++dst) {
            st_release_sys_u16(peer_bufs[dst] + my_push_off + i, w);
        }
    }

    // Phase 2: Flag-free payload poll (!= 0x8000), fixed rank-order FP32 sum, single BF16 round,
    // and immediate sentinel reset to 0x8000 for double-buffered reuse.
    for (int32_t i = tid; i < num_elems; i += stride) {
        float acc = 0.0f;
        bool aborted = false;

        for (int32_t src = 0; src < world_size; ++src) {
            uint16_t* const cell = my_inbox + static_cast<int64_t>(src) * static_cast<int64_t>(num_elems) + i;
            uint16_t w = ld_acquire_sys_u16(cell);
            while (w == ES_LAMPORT_SENTINEL) {
                if (fault_flag != nullptr && ld_acquire_sys_i32(fault_flag) != 0) {
                    aborted = true;
                    break;
                }
                lamport_poll_backoff();
                w = ld_acquire_sys_u16(cell);
            }
            if (aborted) break;
            acc += bf16_bits_to_f32(w);
            st_release_sys_u16(cell, ES_LAMPORT_SENTINEL);
        }

        if (aborted) {
            if (fault_triggered != nullptr) {
                atomicExch(fault_triggered, 1);
            }
            return;
        }

        out_bf16[i] = f32_to_bf16_bits(acc);
    }
}

// ============================================================================
// 3. Pre-Ada Branchless Exact E4M3x4 -> FP32 Bit-Shift.
//    For each E4M3FN byte b = [s | e3..e0 | m2..m0]:
//      - Place b in upper byte of 16-bit lane via __byte_perm.
//      - Shift magnitude right by 1: h = (u16 & 0x8000) | ((u16 & 0x7F00) >> 1).
//      - Branchless NaN fixup: if (b & 0x7F) == 0x7F, set bit 14 (0x4000) -> FP16 qNaN.
//      - Convert FP16 -> FP32 and multiply by 256.0f * extra_scale.
//    Exact for all 256 codes (normals, subnormals, +/-0.0, and +/-NaN).
// ============================================================================
__device__ __forceinline__ float4 es_e4m3x4_unpack_f32(uint32_t packed4, float scale) {
    const uint32_t lo = __byte_perm(packed4, 0u, 0x1404u);
    const uint32_t hi = __byte_perm(packed4, 0u, 0x3424u);

    uint32_t h_lo = (lo & 0x80008000u) | ((lo & 0x7F007F00u) >> 1);
    uint32_t h_hi = (hi & 0x80008000u) | ((hi & 0x7F007F00u) >> 1);

    // Branchless E4M3FN NaN (0x7F / 0xFF -> h magnitude 0x3F80) -> FP16 NaN (0x7F80 / 0xFF80).
    h_lo |= ((h_lo & 0x7F807F80u) + 0x00800080u) & 0x40004000u;
    h_hi |= ((h_hi & 0x7F807F80u) + 0x00800080u) & 0x40004000u;

    const __half2 p0 = *reinterpret_cast<const __half2*>(&h_lo);
    const __half2 p1 = *reinterpret_cast<const __half2*>(&h_hi);
    const float2 f0 = __half22float2(p0);
    const float2 f1 = __half22float2(p1);

    float4 out;
    out.x = f0.x * scale;
    out.y = f0.y * scale;
    out.z = f1.x * scale;
    out.w = f1.y * scale;
    return out;
}

__global__ void __launch_bounds__(256, 2)
es_e4m3x4_to_f32_kernel(
    const uint8_t* __restrict__ e4m3_in,
    float* __restrict__ f32_out,
    int64_t num_elems,
    float scale)
{
    const int64_t n_vec = num_elems >> 2;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    const bool aligned4 = ((reinterpret_cast<uintptr_t>(e4m3_in) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(f32_out) & 15u) == 0u);

    if (aligned4) {
        const uint32_t* __restrict__ in4 = reinterpret_cast<const uint32_t*>(e4m3_in);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(f32_out);
        for (int64_t i = tid; i < n_vec; i += stride) {
            out4[i] = es_e4m3x4_unpack_f32(in4[i], scale);
        }
    } else {
        for (int64_t i = tid; i < n_vec; i += stride) {
            const int64_t base = i << 2;
            const uint32_t packed4 =
                static_cast<uint32_t>(e4m3_in[base + 0]) |
                (static_cast<uint32_t>(e4m3_in[base + 1]) << 8) |
                (static_cast<uint32_t>(e4m3_in[base + 2]) << 16) |
                (static_cast<uint32_t>(e4m3_in[base + 3]) << 24);
            const float4 v = es_e4m3x4_unpack_f32(packed4, scale);
            f32_out[base + 0] = v.x;
            f32_out[base + 1] = v.y;
            f32_out[base + 2] = v.z;
            f32_out[base + 3] = v.w;
        }
    }

    // Handle remaining 0..3 tail elements in thread 0.
    const int64_t tail_start = n_vec << 2;
    if (tid == 0 && tail_start < num_elems) {
        const int64_t rem = num_elems - tail_start;
        uint32_t packed4 = 0u;
        if (rem > 0) packed4 |= static_cast<uint32_t>(e4m3_in[tail_start + 0]);
        if (rem > 1) packed4 |= static_cast<uint32_t>(e4m3_in[tail_start + 1]) << 8;
        if (rem > 2) packed4 |= static_cast<uint32_t>(e4m3_in[tail_start + 2]) << 16;
        const float4 v = es_e4m3x4_unpack_f32(packed4, scale);
        if (rem > 0) f32_out[tail_start + 0] = v.x;
        if (rem > 1) f32_out[tail_start + 1] = v.y;
        if (rem > 2) f32_out[tail_start + 2] = v.z;
    }
}

// ============================================================================
// 4. Order-Independent GPU-Parallel Two-Pass XOR xxHash32 KV Page Hash.
//    Commutative/associative XOR reduction of position-salted
//    avalanche(word ^ (idx * PRIME + seed)) seeded from
//    (layer_id, head_id, page_idx, kv_tag, dtype_tag, n_lo, n_hi).
// ============================================================================
__device__ __forceinline__ uint32_t xxh32_rotl(uint32_t x, int r) {
    return (x << r) | (x >> (32 - r));
}

__device__ __forceinline__ uint32_t xxh32_avalanche(uint32_t h) {
    h ^= h >> 15;
    h *= ES_XXH_PRIME32_2;
    h ^= h >> 13;
    h *= ES_XXH_PRIME32_3;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ uint32_t xxh32_mix_meta(uint32_t acc, uint32_t v) {
    acc += v * ES_XXH_PRIME32_3;
    acc = xxh32_rotl(acc, 17) * ES_XXH_PRIME32_4;
    return acc;
}

__device__ __forceinline__ void xxh32_make_seeds(
    uint32_t layer_id,
    uint32_t head_id,
    uint32_t page_idx,
    uint32_t kv_tag,
    uint32_t dtype_tag,
    uint32_t n_lo,
    uint32_t n_hi,
    uint32_t& seed_lo,
    uint32_t& seed_hi)
{
    uint32_t s0 = ES_XXH_PRIME32_5;
    s0 = xxh32_mix_meta(s0, layer_id);
    s0 = xxh32_mix_meta(s0, head_id);
    s0 = xxh32_mix_meta(s0, page_idx);
    s0 = xxh32_mix_meta(s0, kv_tag);
    s0 = xxh32_mix_meta(s0, dtype_tag);
    s0 = xxh32_mix_meta(s0, n_lo);
    s0 = xxh32_mix_meta(s0, n_hi);
    seed_lo = xxh32_avalanche(s0);

    uint32_t s1 = ES_XXH_PRIME32_1 ^ ES_XXH_PRIME32_4;
    s1 = xxh32_mix_meta(s1, n_hi);
    s1 = xxh32_mix_meta(s1, n_lo);
    s1 = xxh32_mix_meta(s1, dtype_tag);
    s1 = xxh32_mix_meta(s1, kv_tag);
    s1 = xxh32_mix_meta(s1, page_idx);
    s1 = xxh32_mix_meta(s1, head_id);
    s1 = xxh32_mix_meta(s1, layer_id);
    seed_hi = xxh32_avalanche(s1);
}

__device__ __forceinline__ uint64_t warp_xor_u64(uint64_t v) {
    uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFu);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        lo ^= __shfl_xor_sync(0xFFFFFFFFu, lo, mask);
        hi ^= __shfl_xor_sync(0xFFFFFFFFu, hi, mask);
    }
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint64_t block_xor_u64(uint64_t v, uint64_t* sh_warp) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = static_cast<int>(blockDim.x >> 5);
    v = warp_xor_u64(v);
    if (lane == 0) sh_warp[warp_id] = v;
    __syncthreads();
    if (warp_id == 0) {
        uint64_t tot = (lane < num_warps) ? sh_warp[lane] : 0ull;
        tot = warp_xor_u64(tot);
        if (lane == 0) sh_warp[0] = tot;
    }
    __syncthreads();
    return sh_warp[0];
}

__global__ void __launch_bounds__(256, 2)
es_kv_page_xor_xxhash64_pass1_kernel(
    const uint8_t* __restrict__ page_data,
    uint64_t* __restrict__ out_target,
    uint64_t page_bytes,
    uint32_t layer_id,
    uint32_t head_id,
    uint32_t base_page_idx,
    uint32_t kv_tag,
    uint32_t dtype_tag,
    int32_t blocks_per_page,
    int32_t finalize_direct)
{
    const int32_t page = static_cast<int32_t>(blockIdx.y);
    const int32_t blk_in_page = static_cast<int32_t>(blockIdx.x);
    const uint32_t page_idx = base_page_idx + static_cast<uint32_t>(page);
    const uint32_t n_lo = static_cast<uint32_t>(page_bytes & 0xFFFFFFFFull);
    const uint32_t n_hi = static_cast<uint32_t>(page_bytes >> 32);

    uint32_t seed_lo = 0u;
    uint32_t seed_hi = 0u;
    xxh32_make_seeds(layer_id, head_id, page_idx, kv_tag, dtype_tag, n_lo, n_hi, seed_lo, seed_hi);

    const uint8_t* pbytes = page_data + static_cast<uint64_t>(page) * page_bytes;
    const uint64_t full_words = page_bytes >> 2;
    const uint64_t rem_bytes = page_bytes & 3ull;
    const uint64_t total_words = full_words + (rem_bytes ? 1ull : 0ull);

    const uint64_t gtid = static_cast<uint64_t>(blk_in_page) * blockDim.x + threadIdx.x;
    const uint64_t gstride = static_cast<uint64_t>(blocks_per_page) * blockDim.x;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(pbytes) & 3u) == 0u);
    const uint32_t* pwords = reinterpret_cast<const uint32_t*>(pbytes);

    uint32_t acc_lo = 0u;
    uint32_t acc_hi = 0u;

    for (uint64_t idx = gtid; idx < total_words; idx += gstride) {
        uint32_t word = 0u;
        if (idx < full_words) {
            if (aligned4) {
                word = pwords[idx];
            } else {
                const uint64_t bo = idx << 2;
                word = static_cast<uint32_t>(pbytes[bo + 0]) |
                       (static_cast<uint32_t>(pbytes[bo + 1]) << 8) |
                       (static_cast<uint32_t>(pbytes[bo + 2]) << 16) |
                       (static_cast<uint32_t>(pbytes[bo + 3]) << 24);
            }
        } else {
            const uint64_t bo = full_words << 2;
            if (rem_bytes > 0) word |= static_cast<uint32_t>(pbytes[bo + 0]);
            if (rem_bytes > 1) word |= static_cast<uint32_t>(pbytes[bo + 1]) << 8;
            if (rem_bytes > 2) word |= static_cast<uint32_t>(pbytes[bo + 2]) << 16;
        }

        const uint32_t idx32 = static_cast<uint32_t>(idx ^ (idx >> 32));
        acc_lo ^= xxh32_avalanche(word ^ (idx32 * ES_XXH_PRIME32_1 + seed_lo));
        acc_hi ^= xxh32_avalanche(word ^ (idx32 * ES_XXH_PRIME32_3 + seed_hi));
    }

    __shared__ uint64_t sh_warp[8];
    const uint64_t blk_xor = block_xor_u64(
        (static_cast<uint64_t>(acc_hi) << 32) | static_cast<uint64_t>(acc_lo), sh_warp);

    if (threadIdx.x == 0) {
        if (finalize_direct != 0) {
            const uint32_t fin_lo = xxh32_avalanche(static_cast<uint32_t>(blk_xor & 0xFFFFFFFFull) ^ seed_lo);
            const uint32_t fin_hi = xxh32_avalanche(static_cast<uint32_t>(blk_xor >> 32) ^ seed_hi);
            out_target[page] = (static_cast<uint64_t>(fin_hi) << 32) | static_cast<uint64_t>(fin_lo);
        } else {
            out_target[static_cast<int64_t>(page) * blocks_per_page + blk_in_page] = blk_xor;
        }
    }
}

__global__ void __launch_bounds__(256, 2)
es_kv_page_xor_xxhash64_pass2_kernel(
    const uint64_t* __restrict__ scratch_partials,
    uint64_t* __restrict__ out_hashes,
    uint64_t page_bytes,
    uint32_t layer_id,
    uint32_t head_id,
    uint32_t base_page_idx,
    uint32_t kv_tag,
    uint32_t dtype_tag,
    int32_t blocks_per_page)
{
    const int32_t page = static_cast<int32_t>(blockIdx.x);
    const uint64_t* row = scratch_partials + static_cast<int64_t>(page) * blocks_per_page;

    uint64_t acc = 0ull;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < blocks_per_page; i += static_cast<int32_t>(blockDim.x)) {
        acc ^= row[i];
    }

    __shared__ uint64_t sh_warp[8];
    const uint64_t tot = block_xor_u64(acc, sh_warp);

    if (threadIdx.x == 0) {
        const uint32_t page_idx = base_page_idx + static_cast<uint32_t>(page);
        const uint32_t n_lo = static_cast<uint32_t>(page_bytes & 0xFFFFFFFFull);
        const uint32_t n_hi = static_cast<uint32_t>(page_bytes >> 32);
        uint32_t seed_lo = 0u;
        uint32_t seed_hi = 0u;
        xxh32_make_seeds(layer_id, head_id, page_idx, kv_tag, dtype_tag, n_lo, n_hi, seed_lo, seed_hi);

        const uint32_t fin_lo = xxh32_avalanche(static_cast<uint32_t>(tot & 0xFFFFFFFFull) ^ seed_lo);
        const uint32_t fin_hi = xxh32_avalanche(static_cast<uint32_t>(tot >> 32) ^ seed_hi);
        out_hashes[page] = (static_cast<uint64_t>(fin_hi) << 32) | static_cast<uint64_t>(fin_lo);
    }
}

} // namespace

extern "C" {

es_status_t es_tp_lamport_init_buf_bf16(
    uint16_t* peer_buf,
    int32_t world_size,
    int32_t num_elems,
    es_stream_t stream)
{
    if (!peer_buf || world_size <= 0 || world_size > ES_LAMPORT_MAX_WORLD || num_elems <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total_u16 = 2LL * static_cast<int64_t>(world_size) * static_cast<int64_t>(num_elems);
    int64_t blocks = (total_u16 + ES_LAMPORT_THREADS - 1) / ES_LAMPORT_THREADS;
    if (blocks > 1024) blocks = 1024;
    es_tp_lamport_init_buf_bf16_kernel<<<
        static_cast<unsigned int>(blocks),
        static_cast<unsigned int>(ES_LAMPORT_THREADS),
        0,
        reinterpret_cast<cudaStream_t>(stream)>>>(peer_buf, total_u16);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_tp_lamport_allreduce_bf16(
    const uint16_t* in_bf16,
    uint16_t* out_bf16,
    uint16_t* const* peer_bufs,
    const int32_t* fault_flag,
    int32_t* fault_triggered,
    int32_t my_rank,
    int32_t world_size,
    int32_t num_elems,
    int32_t step,
    es_stream_t stream)
{
    if (!in_bf16 || !out_bf16 || !peer_bufs) return ES_ERR_INVALID_ARG;
    if (world_size <= 0 || world_size > ES_LAMPORT_MAX_WORLD) return ES_ERR_INVALID_ARG;
    if (my_rank < 0 || my_rank >= world_size) return ES_ERR_INVALID_ARG;
    if (num_elems <= 0 || step < 0) return ES_ERR_INVALID_ARG;

    int32_t blocks = (num_elems + ES_LAMPORT_THREADS - 1) / ES_LAMPORT_THREADS;
    if (blocks > ES_LAMPORT_MAX_BLOCKS) blocks = ES_LAMPORT_MAX_BLOCKS;
    const int32_t buf_idx = step & 1;

    es_tp_lamport_allreduce_bf16_kernel<<<
        static_cast<unsigned int>(blocks),
        static_cast<unsigned int>(ES_LAMPORT_THREADS),
        0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        in_bf16, out_bf16, peer_bufs, fault_flag, fault_triggered,
        my_rank, world_size, num_elems, buf_idx);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_e4m3x4_to_f32(
    const uint8_t* e4m3_in,
    float* f32_out,
    int64_t num_elems,
    float extra_scale,
    es_stream_t stream)
{
    if (!e4m3_in || !f32_out || num_elems <= 0) return ES_ERR_INVALID_ARG;
    const float scale = 256.0f * extra_scale;
    const int64_t n_vec = (num_elems + 3) >> 2;
    int64_t blocks = (n_vec + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;

    es_e4m3x4_to_f32_kernel<<<
        static_cast<unsigned int>(blocks),
        256u,
        0,
        reinterpret_cast<cudaStream_t>(stream)>>>(e4m3_in, f32_out, num_elems, scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_page_xor_xxhash64(
    const uint8_t* page_data,
    uint64_t* out_hashes,
    uint64_t* scratch_partials,
    int32_t num_pages,
    uint64_t page_bytes,
    uint32_t layer_id,
    uint32_t head_id,
    uint32_t base_page_idx,
    uint32_t kv_tag,
    uint32_t dtype_tag,
    int32_t blocks_per_page,
    es_stream_t stream)
{
    if (!page_data || !out_hashes) return ES_ERR_INVALID_ARG;
    if (num_pages <= 0 || num_pages > 65535 || page_bytes == 0 || blocks_per_page <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (blocks_per_page > 1 && !scratch_partials) return ES_ERR_INVALID_ARG;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (blocks_per_page == 1) {
        const dim3 grid(1u, static_cast<unsigned int>(num_pages), 1u);
        es_kv_page_xor_xxhash64_pass1_kernel<<<grid, 256u, 0, s>>>(
            page_data, out_hashes, page_bytes,
            layer_id, head_id, base_page_idx, kv_tag, dtype_tag,
            1, 1);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    const dim3 grid1(static_cast<unsigned int>(blocks_per_page), static_cast<unsigned int>(num_pages), 1u);
    es_kv_page_xor_xxhash64_pass1_kernel<<<grid1, 256u, 0, s>>>(
        page_data, scratch_partials, page_bytes,
        layer_id, head_id, base_page_idx, kv_tag, dtype_tag,
        blocks_per_page, 0);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    es_kv_page_xor_xxhash64_pass2_kernel<<<static_cast<unsigned int>(num_pages), 256u, 0, s>>>(
        scratch_partials, out_hashes, page_bytes,
        layer_id, head_id, base_page_idx, kv_tag, dtype_tag,
        blocks_per_page);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
