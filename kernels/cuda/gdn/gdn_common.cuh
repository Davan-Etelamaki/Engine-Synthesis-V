#pragma once

#include "es_kernels/gdn.h"
#include "common/es_pdl.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>
#include <stdio.h>

constexpr int GDN_K = 4;            // causal conv width (linear_conv_kernel_dim)
constexpr int GDN_MAX_D = 128;      // max head dim (register/shared sizing)
constexpr int GDN_WY_CHUNK = 64;    // chunked WY v3 prefill chunk size (halves barriers/CTA)
constexpr int GDN_WY_MAX_SEG = 16384; // max tokens per WY segment (cuts launches & SSM reloads 4x)
constexpr int GDN_WY_V_TILE = 32;   // Stage 3 v_tile = 32 (grid = (1, 48, 4) = 192 CTAs)
constexpr int GDN_V_TILE = 32;      // v_dim columns per CTA for FP32 step kernel
constexpr int GDN_K_THREADS = 8;    // warps per CTA splitting k_dim (256 threads/CTA)
constexpr int GDN_K_PER_THREAD = GDN_MAX_D / GDN_K_THREADS; // 16 floats of S per thread
constexpr int GDN_V_TILE_F16 = 16;  // FP16 decode v_tile = 16 -> v_tiles = 8 (384 CTAs, 2 waves)
constexpr int GDN_V_VEC8_F16 = 2;   // 2 uint4s (16 halves) per row in V_TILE_F16
constexpr int GDN_K_THREADS_F16 = 64; // 64 k_dim slices (2x64 = 128 threads = 4 warps/CTA)
constexpr int GDN_K_PER_THREAD_F16 = GDN_MAX_D / GDN_K_THREADS_F16; // 2 rows x 8 cols = 16 floats/thread
// R-8 item-2 (2026-12-09): server path uploads A_log/dt_bias into 64-slot f32
// bands (256 B/layer act-region carve, qwen4_exp.v init_device_arenas); the
// kernel contract caps v-heads at that band capacity so an over-wide geometry
// fails at the ABI boundary instead of reading past the band.
constexpr int GDN_MAX_V_HEADS = 64;

__device__ __forceinline__ float silu_f(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ void gdn_pdl_wait() {
    es_internal::es_pdl_wait();
}

__device__ __forceinline__ void gdn_pdl_trigger() {
    es_internal::es_pdl_trigger_block();
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_sum_f_nwarps(float val, float* sh_warps) {
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    if (lane == 0) {
        sh_warps[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < NUM_WARPS) ? sh_warps[lane] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, mask);
        }
        if (lane == 0) sh_warps[0] = total;
    }
    __syncthreads();
    return sh_warps[0];
}

__device__ __forceinline__ float block_sum_f(float val, float* sh_warps) {
    return block_sum_f_nwarps<GDN_K_THREADS>(val, sh_warps);
}

// Flat [q_all | k_all | v_all] channel mapping (contract column order).
__device__ __forceinline__ int q_col(int kg, int i, int k_heads, int k_dim) {
    return kg * k_dim + i;
}
__device__ __forceinline__ int k_col(int kg, int i, int k_heads, int k_dim) {
    return k_heads * k_dim + kg * k_dim + i;
}
__device__ __forceinline__ int v_col(int h, int j, int k_heads, int k_dim, int v_dim) {
    return 2 * k_heads * k_dim + h * v_dim + j;
}

inline bool gdn_device_supports_pdl() {
    return es_internal::device_supports_pdl();
}

template <typename KernelFunc, typename... Args>
inline cudaError_t gdn_launch_kernel_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args)
{
    return es_internal::launch_kernel_pdl(kernel, grid, block, smem_bytes, stream, args...);
}

__device__ __forceinline__ void copy_bytes_grid_strided(
    void* __restrict__ dst_raw,
    const void* __restrict__ src_raw,
    int64_t n_bytes,
    int64_t tid_global,
    int64_t stride)
{
    uint8_t* dst = static_cast<uint8_t*>(dst_raw);
    const uint8_t* src = static_cast<const uint8_t*>(src_raw);
    const bool aligned16 = (((uintptr_t)dst & 15u) == 0u) && (((uintptr_t)src & 15u) == 0u);
    if (aligned16) {
        int64_t n_vec = n_bytes >> 4;
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        for (int64_t i = tid_global; i < n_vec; i += stride) {
            d4[i] = s4[i];
        }
        int64_t tail_off = n_vec << 4;
        for (int64_t i = tail_off + tid_global; i < n_bytes; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (int64_t i = tid_global; i < n_bytes; i += stride) {
            dst[i] = src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Commit: promote stage -> base for every GDN layer of each active row's slot.
// grid = (min(num_gdn_layers * 8, 288), bsz), block = 256. 16B uint4 copies.

struct GdnWyScratch {
    std::mutex mu;
    void*  ptr = nullptr;
    size_t cap_bytes = 0;
};



inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

constexpr int GDN_SH_D_STRIDE   = GDN_MAX_D + 8;     // 136 halves (272 B, 16B aligned, 0 bank conflicts)
constexpr int GDN_SH_C_STRIDE   = GDN_WY_CHUNK + 8;  //  72 halves (144 B, 16B aligned, 0 bank conflicts)
constexpr int GDN_SH_V64_STRIDE = GDN_WY_V_TILE + 8; //  40 halves (80 B, 16B aligned, 0 bank conflicts)

// 16B-chunk XOR swizzle for 128-half rows (256 B = 16 chunks of 16 B, 0 bank conflicts).
__device__ __forceinline__ int gdn_swiz128_col(int row, int col) {
    return col ^ ((row & 7) << 3);
}

// 4B-element XOR swizzle for 64-float rows (256 B = 64 floats, 0 bank conflicts on row & col access).
__device__ __forceinline__ int gdn_swiz64f_col(int row, int col) {
    return col ^ (row & 31);
}

__device__ __forceinline__ void gdn_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void gdn_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
}

// Stage 2 SMEM uses XOR-swizzled 128-half and 64-float rows (49,920 B <= 49 KB)
// so 2 CTAs/SM fit on sm_89 and sm_120 (doubling occupancy from 1 -> 2 CTAs/SM).
struct GdnWyStage2Smem {
    alignas(16) half  sh_KV[GDN_WY_CHUNK][GDN_MAX_D];
    alignas(16) float sh_T[GDN_WY_CHUNK][GDN_WY_CHUNK];
    union {
        alignas(16) float A[GDN_WY_CHUNK][GDN_WY_CHUNK];
        alignas(16) half  Q[GDN_WY_CHUNK][GDN_MAX_D];
        alignas(16) half  Th[GDN_WY_CHUNK][GDN_SH_C_STRIDE];
    } sh_aux;
    float sh_g[GDN_WY_CHUNK];
    float sh_beta[GDN_WY_CHUNK];
    float sh_beta_eg[GDN_WY_CHUNK];
};

// Stage 3 SMEM uses XOR-swizzled 128-half rows for sh_mat0/sh_mat1 (48,384 B <= 49 KB)
// so 2 CTAs/SM fit on sm_89 and sm_120 (eliminating the 192%188 tail wave).
struct GdnWyStage3Smem {
    alignas(16) half sh_mat0[GDN_WY_CHUNK][GDN_MAX_D];
    alignas(16) half sh_mat1[GDN_WY_CHUNK][GDN_MAX_D];
    union {
        alignas(16) half S[GDN_MAX_D][GDN_SH_V64_STRIDE];
        alignas(16) half Mh[GDN_WY_CHUNK][GDN_SH_C_STRIDE];
    } sh_S;
    alignas(16) half sh_Uh[GDN_WY_CHUNK][GDN_SH_V64_STRIDE];
    float sh_g[GDN_WY_CHUNK];
};

__device__ __forceinline__ uint32_t gdn_smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void gdn_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
}

__device__ __forceinline__ void gdn_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void gdn_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void gdn_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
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

// ---------------------------------------------------------------------------
// WY v3 Stage 2 — Parallel Intra-Chunk WY Factorization + Intra-Chunk M_qk (C = 64).
// grid = (num_chunks, num_v_heads, bsz), block = 256 (8 warps), dynamic SMEM = 52 KB.
// Inter-stage scratch (q_norm, k_norm, v_u_inout, w_wy, m_qk) is FP16 (half) with
// uint4 loads and half2 stores. Exact 64x64 FP32 lower-triangular inversion (4x 16x16
// -> 2x 32x32 -> 64x64). Tensor Core MMA for K@K^T, T_w@K, Q@K^T, T@(beta*V).

GdnWyScratch& gdn_wy_scratch();

// Cross-TU host launch helpers within gdn family
es_status_t gdn_launch_step_f32(
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const float* src_ssm,
    half* dst_conv, float* dst_ssm,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    cudaStream_t cu_stream);

es_status_t gdn_launch_step_f16state(
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const half* src_ssm,
    half* dst_conv, half* dst_ssm,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    cudaStream_t cu_stream);

es_status_t gdn_launch_wy_stage1_prep(
    const half* qkv, const half* conv_w, const half* conv_b,
    const half* src_conv, const half* a_proj, const half* b_proj,
    const float* A_log, const float* dt_bias, const int32_t* d_slots,
    half* d_q_norm, half* d_k_norm, half* d_vu, float* d_g_cumsum, float* d_beta_out,
    int32_t bsz, int32_t tok_offset, int32_t seg_len, int32_t seqlen, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int64_t conv_per_ls, int32_t slots, int32_t layer_idx,
    const char* tag, cudaStream_t cu_stream);

es_status_t gdn_launch_wy_stage2_factor(
    const half* d_q_norm, const half* d_k_norm, half* d_vu,
    const float* d_g_cumsum, const float* d_beta_out,
    half* d_w_wy, half* d_m_qk, const int32_t* d_slots,
    int32_t bsz, int32_t seg_len, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int32_t slots, const char* tag, cudaStream_t cu_stream);

es_status_t gdn_launch_all_conv_update(
    const half* qkv, half* dst_conv, const int32_t* d_slots,
    int32_t bsz, int32_t seqlen, int32_t width,
    int64_t conv_per_ls, int32_t slots, int32_t layer_idx,
    const char* tag, cudaStream_t cu_stream);

es_status_t gdn_launch_wy_stage3_recur_f32(
    const half* d_q_norm, const half* d_k_norm, const half* d_vu,
    const half* d_w_wy, const half* d_m_qk, const float* d_g_cumsum,
    const float* seg_src_ssm, float* dst_ssm, const int32_t* d_slots, half* out,
    int32_t bsz, int32_t tok_offset, int32_t seg_len, int32_t seqlen, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    cudaStream_t cu_stream);

es_status_t gdn_launch_wy_stage3_recur_f16(
    const half* d_q_norm, const half* d_k_norm, const half* d_vu,
    const half* d_w_wy, const half* d_m_qk, const float* d_g_cumsum,
    const half* seg_src_ssm, half* dst_ssm, const int32_t* d_slots, half* out,
    int32_t bsz, int32_t tok_offset, int32_t seg_len, int32_t seqlen, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    cudaStream_t cu_stream);

es_status_t gdn_launch_commit_f32(
    half* base_conv_state, float* base_ssm_state,
    const half* stage_conv_state, const float* stage_ssm_state,
    const int32_t* d_slots, int32_t bsz, int32_t slots, int32_t num_gdn_layers,
    int64_t conv_per_ls, int64_t ssm_per_ls, cudaStream_t cu_stream);

es_status_t gdn_launch_commit_f16state(
    half* base_conv_state, half* base_ssm_state,
    const half* stage_conv_state, const half* stage_ssm_state,
    const int32_t* d_slots, int32_t bsz, int32_t slots, int32_t num_gdn_layers,
    int64_t conv_per_ls, int64_t ssm_per_ls, cudaStream_t cu_stream);
