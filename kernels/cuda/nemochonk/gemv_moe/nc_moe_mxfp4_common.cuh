// Shared device helpers, types, and launcher declarations for NemoChonk MXFP4 MoE kernels.
#pragma once

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace es_nc_mxfp4 {

__device__ __forceinline__ uint64_t nc_mxfp4_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 nc_mxfp4_ld_evict_first_u32x4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    const uint64_t policy = nc_mxfp4_l2_evict_first_policy();
    asm(
        "ld.global.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
#else
    return __ldcs(ptr);
#endif
}

__device__ __forceinline__ uint8_t nc_mxfp4_ld_evict_first_u8(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t v;
    const uint64_t policy = nc_mxfp4_l2_evict_first_policy();
    asm(
        "ld.global.L1::evict_first.L2::cache_hint.L2::256B.u8 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(policy));
    return (uint8_t)v;
#else
    return __ldcs(ptr);
#endif
}

__device__ __forceinline__ float nc_mxfp4_relu_tanh2(
    float acc,
    float clamp_scale,
    float inv_clamp_scale)
{
    if (!(acc > 0.0f)) return 0.0f;
    const float x = acc * inv_clamp_scale;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
#else
    const float t = tanhf(x);
#endif
    const float v = clamp_scale * t;
    return v * v;
}

__device__ __forceinline__ float nc_ue8m0_to_f32(uint8_t s) {
    if (s == 0u) return ldexpf(1.0f, -127);
    if (s == 0xFFu) return __int_as_float(0x7fc00000);
    return __uint_as_float((uint32_t)s << 23);
}

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
__device__ __forceinline__ uint16_t nc_mxfp4_e2m1_to_f16_bits(uint32_t nib) {
    const uint32_t sign = (nib & 8u) << 12;
    const uint32_t m = nib & 7u;
    const uint32_t normal = 0x3800u + (m << 9);
    const uint32_t mag = (m == 0u) ? 0u : ((m == 1u) ? 0x3800u : normal);
    return (uint16_t)(sign | mag);
}
#endif

__device__ __forceinline__ half2 nc_mxfp4_e2m1x2_to_f16x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t h2_bits;
    const uint16_t b16 = (uint16_t)(byte_val & 0xffu);
    asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2_bits) : "h"(b16));
    return *reinterpret_cast<const half2*>(&h2_bits);
#else
    const uint32_t lo = nc_mxfp4_e2m1_to_f16_bits(byte_val & 0x0fu);
    const uint32_t hi = nc_mxfp4_e2m1_to_f16_bits((byte_val >> 4) & 0x0fu);
    const uint32_t packed = lo | (hi << 16);
    return *reinterpret_cast<const half2*>(&packed);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t nc_mxfp4_cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void nc_mxfp4_cp_async_16_z(uint32_t smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
        : "memory");
}

__device__ __forceinline__ void nc_mxfp4_cp_async_16_z_evict(
    uint32_t smem_dst, const void* gmem_src, int src_bytes, uint64_t policy)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
        :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes), "l"(policy)
        : "memory");
#else
    (void)policy;
    nc_mxfp4_cp_async_16_z(smem_dst, gmem_src, src_bytes);
#endif
}

__device__ __forceinline__ void nc_mxfp4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void nc_mxfp4_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void nc_mxfp4_ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_src)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(smem_src));
}

__device__ __forceinline__ void nc_mxfp4_red_add_f32(float* addr, float val) {
    asm volatile(
        "red.relaxed.gpu.global.add.f32 [%0], %1;\n"
        :: "l"(addr), "f"(val)
        : "memory");
}

__device__ __forceinline__ void nc_mxfp4_red_add_v2_f32(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "red.relaxed.gpu.global.add.noftz.v2.f32 [%0], {%1, %2};\n"
        :: "l"(addr), "f"(v0), "f"(v1)
        : "memory");
#else
    nc_mxfp4_red_add_f32(addr, v0);
    nc_mxfp4_red_add_f32(addr + 1, v1);
#endif
}

__device__ __forceinline__ int nc_mxfp4_swz_a_u4(int row, int k_u4) {
    return k_u4 ^ (row & 7);
}

__device__ __forceinline__ uint32_t nc_mxfp4_cvt_byte_shift(uint32_t w, uint32_t shft) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t h2_bits;
    asm("{ .reg .b8 b0, b1, b2, b3; .reg .b32 tmp; "
        "shr.b32 tmp, %1, %2; "
        "mov.b32 {b0, b1, b2, b3}, tmp; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2_bits) : "r"(w), "r"(shft));
    return h2_bits;
#else
    const half2 h2 = nc_mxfp4_e2m1x2_to_f16x2(w >> shft);
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}
#endif

__device__ __forceinline__ float nc_mxfp4_dot8(uint32_t w_u32, uint4 x_u4) {
    const half2* x_h2 = reinterpret_cast<const half2*>(&x_u4);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 w_h2 = nc_mxfp4_e2m1x2_to_f16x2(w_u32 >> (i * 8));
        const float2 wf = __half22float2(w_h2);
        const float2 xf = __half22float2(x_h2[i]);
        sum = fmaf(wf.x, xf.x, sum);
        sum = fmaf(wf.y, xf.y, sum);
    }
    return sum;
}

__device__ __forceinline__ float nc_mxfp4_dot32_packed(
    uint4 w_pack,
    uint8_t sc_u8,
    const uint4* __restrict__ x_u4_ptr)
{
    const float sc = nc_ue8m0_to_f32(sc_u8);
    float g_sum = nc_mxfp4_dot8(w_pack.x, x_u4_ptr[0]);
    g_sum += nc_mxfp4_dot8(w_pack.y, x_u4_ptr[1]);
    g_sum += nc_mxfp4_dot8(w_pack.z, x_u4_ptr[2]);
    g_sum += nc_mxfp4_dot8(w_pack.w, x_u4_ptr[3]);
    return g_sum * sc;
}

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint4 nc_mxfp4_decode8_to_u4(uint32_t w_u32, float sc) {
    uint4 out;
    half2* h2 = reinterpret_cast<half2*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 w_h2 = nc_mxfp4_e2m1x2_to_f16x2(w_u32 >> (i * 8));
        const float2 wf = __half22float2(w_h2);
        h2[i] = __floats2half2_rn(wf.x * sc, wf.y * sc);
    }
    return out;
}
#endif

__device__ __forceinline__ float nc_mxfp4_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float nc_mxfp4_halfwarp_reduce_sum(float v) {
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(hw_mask, v, offset, 16);
    }
    return v;
}

__device__ __forceinline__ float nc_mxfp4_halfwarp_reduce_sum_masked(float v) {
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(hw_mask, v, offset, 16);
    }
    return v;
}

__device__ __forceinline__ float nc_mxfp4_dot_row_pipelined(
    const uint4* __restrict__ w_row_u4,
    const uint8_t* __restrict__ sc_row,
    const uint4* __restrict__ x_row_u4,
    int num_groups,
    int lane,
    int stride)
{
    float acc = 0.0f;
    int g = lane;
    if (g + stride < num_groups) {
        uint4 w0 = nc_mxfp4_ld_evict_first_u32x4(&w_row_u4[g]);
        uint8_t s0 = nc_mxfp4_ld_evict_first_u8(&sc_row[g]);
        for (; g + stride < num_groups; g += stride) {
            uint4 w1 = nc_mxfp4_ld_evict_first_u32x4(&w_row_u4[g + stride]);
            uint8_t s1 = nc_mxfp4_ld_evict_first_u8(&sc_row[g + stride]);
            acc += nc_mxfp4_dot32_packed(w0, s0, &x_row_u4[g * 4]);
            w0 = w1;
            s0 = s1;
        }
        acc += nc_mxfp4_dot32_packed(w0, s0, &x_row_u4[g * 4]);
    } else if (g < num_groups) {
        uint4 w0 = nc_mxfp4_ld_evict_first_u32x4(&w_row_u4[g]);
        acc += nc_mxfp4_dot32_packed(w0, nc_mxfp4_ld_evict_first_u8(&sc_row[g]), &x_row_u4[g * 4]);
    }
    return acc;
}

struct NcMoeGroupView {
    const int32_t* offsets;
    const int32_t* sorted_rk;
    const int32_t* active_experts;
    const int32_t* active_count;
    const int32_t* wl_eid;
    const int32_t* wl_tbase;
    const int32_t* wl_total;
    int32_t tile_m;
};

constexpr size_t kMaxDetPartialsFloats = (128ull << 20);  // 512 MiB cap for deterministic W2 partials

__host__ __forceinline__ int32_t select_prefill_tile_m(
    int32_t rows, int32_t total_rk, int32_t num_experts) {
    if (rows < 16 || num_experts <= 0) return 32;
    const int64_t rk64 = static_cast<int64_t>(total_rk);
    const int64_t e64 = static_cast<int64_t>(num_experts);
    if (rk64 >= e64 * 96LL) return 128;
    if (rows >= 2048 || rk64 >= e64 * 48LL) return 64;
    return 32;
}

__host__ __forceinline__ bool cur_dev_has_sm120_fp4tc() {
    static std::atomic<int> cached_cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int cc = cached_cc[dev].load(std::memory_order_relaxed);
    if (cc == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return false;
        }
        cc = maj;
        cached_cc[dev].store(cc, std::memory_order_relaxed);
    }
    return cc >= 12;
}

__host__ __forceinline__ int32_t tile_m_to_shift(int32_t tile_m) {
    return (tile_m >= 128) ? 7 : ((tile_m >= 64) ? 6 : 5);
}

__device__ __forceinline__ void nc_mxfp4_st_v2_f32(float* addr, float v0, float v1) {
    *reinterpret_cast<float2*>(addr) = make_float2(v0, v1);
}

__device__ __forceinline__ uint8_t nc_mxfp4_ue8m0_for_e2m1(float amax) {
    if (!(amax > 0.0f) || !isfinite(amax)) return 0u;
    const float target = __fdiv_rn(amax, 6.0f);
    const uint32_t bits = __float_as_uint(target);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) ++exp;
    if (exp == 0u) exp = 1u;
    if (exp >= 255u) exp = 254u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float nc_mxfp4_ue8m0_inv_f32(uint8_t sf) {
    if (sf == 0u) return 0.0f;
    if (sf == 254u) return __uint_as_float(0x00400000u);  // exact 2^-127 subnormal
    return __uint_as_float((254u - static_cast<uint32_t>(sf)) << 23);
}

// Scratch pool and grouping accessors (single-TU state lives in nc_moe_mxfp4_decode.cu).
float* get_f32_scratch(size_t need_floats, bool eager_pool, cudaStream_t stream);
bool ensure_group(
    const int32_t* moe_ids, int32_t total_rk, int32_t num_experts, int32_t tile_m,
    bool eager_pool, cudaStream_t stream, bool allow_reuse, half* out_act_f16,
    int32_t moe_inter, NcMoeGroupView* out_view);
bool prewarm_scratch(int32_t max_rows, int32_t latent_dim, cudaStream_t stream);

// Decode and cast kernel launchers (nc_moe_mxfp4_decode.cu).
void launch_w1_decode1(
    dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t cu_stream, int32_t use_smem,
    const half* latent_in_f16, const int32_t* moe_ids, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t num_experts, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale);
void launch_w2_decode1(
    dim3 grid, dim3 block, cudaStream_t cu_stream,
    const half* act_in_f16, const int32_t* moe_ids, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, half* out_sum_f16,
    int32_t top_k, int32_t num_experts, int32_t moe_inter, int32_t latent_dim);
void launch_w1_grouped_decode(
    dim3 grid, dim3 block, cudaStream_t cu_stream, bool half_warp,
    const half* latent_in_f16, const NcMoeGroupView& grp, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t top_k, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale, float inv_clamp_scale);
void launch_w2_grouped_decode(
    dim3 grid, dim3 block, cudaStream_t cu_stream, bool det_partials,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t top_k, int32_t moe_inter, int32_t latent_dim, int32_t split_k);
void launch_w2_det_reduce_f32_to_f16(
    cudaStream_t cu_stream, const float* partials, const int32_t* moe_ids,
    half* out_sum_f16, int32_t rows, int32_t top_k, int32_t split_k,
    int32_t num_experts, int32_t latent_dim);
void launch_f32_to_f16(
    uint32_t cast_grid, uint32_t cast_block, cudaStream_t cu_stream,
    const float* scratch, half* out_sum_f16, int64_t out_numel);

// Prefill WMMA/MMA M=32 kernel launchers (nc_moe_mxfp4_wmma.cu).
void launch_w1_wmma_m32(
    dim3 grid, dim3 block, cudaStream_t cu_stream,
    const half* latent_in_f16, const NcMoeGroupView& grp, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t top_k, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale, float inv_clamp_scale, int32_t swap_grid,
    bool sorted_act);
void launch_w2_wmma_m32(
    dim3 grid, dim3 block, cudaStream_t cu_stream,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t top_k, int32_t moe_inter, int32_t latent_dim, int32_t split_k,
    int32_t swap_grid, bool sorted_act, bool use_n128, bool det_partials);

// Adaptive M=64 / M=128 prefill WMMA/MMA launchers (nc_moe_mxfp4_wmma_m64.cu).
void launch_w1_wmma_tile(
    dim3 grid, dim3 block, cudaStream_t cu_stream, int32_t tile_m,
    const half* latent_in_f16, const NcMoeGroupView& grp, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t top_k, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale, float inv_clamp_scale, int32_t swap_grid,
    bool sorted_act);
void launch_w2_wmma_tile(
    dim3 grid, dim3 block, cudaStream_t cu_stream, int32_t tile_m,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t top_k, int32_t moe_inter, int32_t latent_dim, int32_t split_k,
    int32_t swap_grid, bool sorted_act, bool use_n128, bool det_partials);

// Native sm_120a block-scale FP4 TC launchers with lossless FP16 fallback (nc_moe_mxfp4_fp4tc.cu).
void launch_w1_fp4tc(
    dim3 grid, dim3 block, cudaStream_t cu_stream, int32_t tile_m,
    const half* latent_in_f16, const NcMoeGroupView& grp, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t top_k, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale, float inv_clamp_scale, int32_t swap_grid,
    bool sorted_act);
void launch_w2_fp4tc(
    dim3 grid, dim3 block, cudaStream_t cu_stream, int32_t tile_m,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t top_k, int32_t moe_inter, int32_t latent_dim, int32_t split_k,
    int32_t swap_grid, bool sorted_act, bool use_n128, bool det_partials);

}  // namespace es_nc_mxfp4
