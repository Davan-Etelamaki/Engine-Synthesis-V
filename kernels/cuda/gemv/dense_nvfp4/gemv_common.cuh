#pragma once
#include "es_kernels/gemv.h"
#include "common/es_pdl.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "gemv_exlr8_common.cuh"

namespace es_internal {

inline constexpr size_t ES_RECON_F16_MAX_BYTES = 256ULL * 1024ULL * 1024ULL;
inline constexpr size_t HAD_X_SCRATCH_CAP = 16 * 8192;  // 256 KiB static scratch (CUDA-graph safe)
inline constexpr int32_t LM_ARGMAX_MAX_BLOCKS = 2048;
inline constexpr int EXL3_SPLITK_MAX = 4;
inline constexpr size_t EXL3_SPLITK_BUF_CAP = EXL3_SPLITK_MAX * 20480;  // 320 KiB static scratch (CUDA-graph safe)
inline constexpr int32_t EXL3_SPLITK_DONE_CAP = 512;
inline constexpr int DENSE_SPLITK_K = 8;
inline constexpr size_t DENSE_SPLITK_MAX_N = 256;

// Runtime getters (defined in gemv_runtime.cu)
cublasHandle_t get_es_cublas_handle(cudaStream_t s);
size_t get_recon_f16_max_bytes();
half* get_recon_f16_scratch(size_t need_bytes, cudaStream_t s);
half* get_aux_f16_scratch(int slot, size_t need_bytes, cudaStream_t s);
void* get_fp8_x_scratch(size_t need_bytes, cudaStream_t s);
uint32_t* get_fp8_scale_buf(cudaStream_t s);
bool device_supports_fp8_prefill();
bool run_cublaslt_fp8_matmul(
    const void* w_fp8_nk,
    const void* x_fp8_rk,
    void* y_f16_rn,
    const float* d_scale_w,
    const float* d_scale_x,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    cudaStream_t stream);
half* get_had_x_scratch(cudaStream_t s);
float* get_exl3_splitk_buf(cudaStream_t s);
int32_t* get_exl3_splitk_done(cudaStream_t s);
float* get_dense_splitk_f32();
float* get_dense_splitk_f32_stream(cudaStream_t s);
bool get_lm_argmax_bufs_stream(cudaStream_t s, float** out_vals, int32_t** out_idxs);
bool get_lm_argmax_bufs(float** out_vals, int32_t** out_idxs);

cudaError_t es_exl3_launch_had128(
    bool pre_scale,
    bool post_scale,
    bool use_w4,
    bool use_pdl,
    const half* input_ptr,
    half* output_ptr,
    const half* scale_ptr,
    float r_scale,
    int32_t rows,
    int32_t dim,
    cudaStream_t stream);

cudaError_t es_had128_tc_mma_f16_pdl(
    bool pre_scale,
    bool post_scale,
    bool use_pdl,
    const half* x,
    half* y,
    const half* scale_ptr,
    int32_t rows,
    int32_t cols,
    cudaStream_t stream,
    float scale,
    bool x_is_bf16);

cudaError_t es_exl3_launch_had128_absmax(
    const half* input_ptr,
    half* output_ptr,
    const half* scale_ptr,
    float r_scale,
    int32_t rows,
    int32_t dim,
    uint32_t* d_absmax_u32,
    cudaStream_t stream);

// Cross-TU EXL3 GEMV kernel launchers
cudaError_t launch_exl3_fast_wk8_small(
    int32_t rows_tmpl,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    float* splitk_out = nullptr);

cudaError_t launch_exl3_fast_wk8_large(
    int32_t rows_tmpl,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    float* splitk_out = nullptr);

cudaError_t launch_exl3_fast_wk16_small(
    int32_t rows_tmpl,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    float* splitk_out = nullptr);

cudaError_t launch_exl3_fast_wk16_large(
    int32_t rows_tmpl,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb,
    float* splitk_out = nullptr);

cudaError_t launch_exl3_fast_wide_cb(
    int32_t bits, int32_t nt,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t k_dim, int32_t n_dim, int32_t cb);

cudaError_t launch_exl3_fast_wide_mr_cb(
    int32_t bits, int32_t max_rows,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb);

cudaError_t launch_exl3_splitk_finalize_svh(
    dim3 grid, dim3 block, cudaStream_t stream,
    const float* partials, const half* svh, half* Y, int32_t n_dim);

cudaError_t launch_exl3_trellis_cb(
    int32_t bits,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* A, const uint32_t* B32, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb);

cudaError_t launch_exl3_reconstruct_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, half* W_f16, int32_t n_dim, int32_t bits, int32_t cb);

cudaError_t launch_exl3_reconstruct_batch_bits(
    int32_t cb,
    dim3 grid, dim3 block, cudaStream_t stream,
    const void* const* d_trellis_arr, const int32_t* d_batch_eids,
    half* W_f16_base, int32_t k_dim, int32_t n_dim, int32_t bits,
    const uint8_t* d_bpw = nullptr);

cudaError_t launch_exl3_f16_absmax(
    const half* x_f16, size_t n_elems, uint32_t* d_absmax_u32, cudaStream_t stream);

cudaError_t launch_exl3_f16_to_fp8_e4m3(
    const half* x_f16, void* x_fp8, size_t n_elems, uint32_t* d_scale_buf, cudaStream_t stream);

cudaError_t launch_exl3_reconstruct_fp8_bits(
    dim3 grid, dim3 block, cudaStream_t stream,
    const uint32_t* B32, void* W_fp8, int32_t k_dim, int32_t n_dim, int32_t bits, int32_t cb);

}  // namespace es_internal

#define ES_EXL3_CB_LOP3(x) asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x))
#define ES_FSHF_IMM(dst, lo, hi, imm) asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define ES_BFE16_IMM(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

struct __align__(8) es_half4 {
    half2 x;
    half2 y;
};

__device__ __forceinline__ es_half4 es_load_128_half_warp(const half* src, int lane) {
    if ((((uintptr_t)src) & 15) == 0) {
        uint4 q = {};
        if ((lane & 1) == 0) {
            q = reinterpret_cast<const uint4*>(src)[lane >> 1];
        }
        uint32_t o0 = __shfl_up_sync(0xffffffffu, q.z, 1);
        uint32_t o1 = __shfl_up_sync(0xffffffffu, q.w, 1);
        uint32_t x_bits = (lane & 1) ? o0 : q.x;
        uint32_t y_bits = (lane & 1) ? o1 : q.y;
        es_half4 v;
        v.x = *reinterpret_cast<const half2*>(&x_bits);
        v.y = *reinterpret_cast<const half2*>(&y_bits);
        return v;
    }
    return reinterpret_cast<const es_half4*>(src)[lane];
}

__device__ __forceinline__ void es_store_128_half_warp(half* dst, es_half4 v, int lane) {
    if ((((uintptr_t)dst) & 15) == 0) {
        uint32_t v0 = *reinterpret_cast<const uint32_t*>(&v.x);
        uint32_t v1 = *reinterpret_cast<const uint32_t*>(&v.y);
        uint32_t v2 = __shfl_down_sync(0xffffffffu, v0, 1);
        uint32_t v3 = __shfl_down_sync(0xffffffffu, v1, 1);
        if ((lane & 1) == 0) {
            reinterpret_cast<uint4*>(dst)[lane >> 1] = make_uint4(v0, v1, v2, v3);
        }
    } else {
        reinterpret_cast<es_half4*>(dst)[lane] = v;
    }
}

__device__ __forceinline__ void es_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void es_cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void es_cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void es_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void es_shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3, const int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(h0);
        uint32_t i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2);
        uint32_t i3 = __float_as_uint(h3);
        uint64_t h01 = (uint64_t)i0 | (((uint64_t)i1) << 32);
        uint64_t h23 = (uint64_t)i2 | (((uint64_t)i3) << 32);
        uint64_t ph01 = __shfl_xor_sync(0xffffffffu, h01, i);
        uint64_t ph23 = __shfl_xor_sync(0xffffffffu, h23, i);
        float ph0 = __uint_as_float((uint32_t)(ph01 & 0xffffffffu));
        float ph1 = __uint_as_float((uint32_t)(ph01 >> 32));
        float ph2 = __uint_as_float((uint32_t)(ph23 & 0xffffffffu));
        float ph3 = __uint_as_float((uint32_t)(ph23 >> 32));
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        i0 ^= sfm & 0x80000000u;
        i1 ^= sfm & 0x80000000u;
        i2 ^= sfm & 0x80000000u;
        i3 ^= sfm & 0x80000000u;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}

__device__ __forceinline__ uint32_t es_fshift(const uint32_t b, const uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}

template <int words>
__device__ __forceinline__ int es_dq_wrap_idx(int i) {
    return i >= words ? i - words : i;
}

template <int cb>
__device__ __forceinline__ half2 es_decode_3inst_2(uint32_t x0, uint32_t x1) {
    if constexpr (cb == 0) {
        x0 = x0 * 89226354u + 64248484u;
        x1 = x1 * 89226354u + 64248484u;
        ES_EXL3_CB_LOP3(x0);
        ES_EXL3_CB_LOP3(x1);
        half2 xu0 = *reinterpret_cast<const half2*>(&x0);
        half2 xu1 = *reinterpret_cast<const half2*>(&x1);
        return __hadd2(__lows2half2(xu0, xu1), __highs2half2(xu0, xu1));
    } else if constexpr (cb == 1) {
        x0 *= 0xCBAC1FEDu;
        x1 *= 0xCBAC1FEDu;
        ES_EXL3_CB_LOP3(x0);
        ES_EXL3_CB_LOP3(x1);
        half2 xu0 = *reinterpret_cast<const half2*>(&x0);
        half2 xu1 = *reinterpret_cast<const half2*>(&x1);
        return __hadd2(__lows2half2(xu0, xu1), __highs2half2(xu0, xu1));
    } else {
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
        const uint32_t acc = 0x6400u;
        uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
        uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
        uint32_t pk = __byte_perm(sum0, sum1, 0x5410u);
        half2 h01 = *reinterpret_cast<const half2*>(&pk);
        uint32_t k_inv_u = 0x1eee1eeeu;
        uint32_t k_bias_u = 0xc931c931u;
        return __hfma2(h01, *reinterpret_cast<const half2*>(&k_inv_u), *reinterpret_cast<const half2*>(&k_bias_u));
    }
}

template <int cb>
__device__ __forceinline__ void es_dq5_from_words(
    uint32_t u0, uint32_t u1, uint32_t u2, int r, half2 frag0[2], half2 frag1[2])
{
    uint32_t hi = __funnelshift_l(u1, u0, r);
    uint32_t lo = __funnelshift_l(u2, u1, r);
    uint32_t mid;
    ES_FSHF_IMM(mid, lo, hi, 13);
    uint32_t w0 = hi >> 16;
    uint32_t w1, w2, w3, w4, w5, w6, w7;
    ES_BFE16_IMM(w1, hi, 11);
    ES_BFE16_IMM(w2, hi, 6);
    ES_BFE16_IMM(w3, hi, 1);
    ES_BFE16_IMM(w4, mid, 15);
    ES_BFE16_IMM(w5, mid, 10);
    ES_BFE16_IMM(w6, mid, 5);
    w7 = mid & 0xffffu;
    frag0[0] = es_decode_3inst_2<cb>(w0, w1);
    frag0[1] = es_decode_3inst_2<cb>(w2, w3);
    frag1[0] = es_decode_3inst_2<cb>(w4, w5);
    frag1[1] = es_decode_3inst_2<cb>(w6, w7);
}

template <int cb>
__device__ __forceinline__ void es_dq5_shfl(
    uint32_t w_lo, uint32_t w_hi, int lane, half2 frag0[2], half2 frag1[2])
{
    int i0 = (40 * lane + 1269) >> 5;
    if (i0 >= 40) i0 -= 40;
    int i1 = (i0 == 39) ? 0 : i0 + 1;
    int i2 = (i1 == 39) ? 0 : i1 + 1;
    int r = (8 * lane + 21) & 31;

    uint32_t a0 = __shfl_sync(0xffffffffu, w_lo, i0 & 31);
    uint32_t b0 = __shfl_sync(0xffffffffu, w_hi, i0 & 7);
    uint32_t u0 = (i0 < 32) ? a0 : b0;

    uint32_t a1 = __shfl_sync(0xffffffffu, w_lo, i1 & 31);
    uint32_t b1 = __shfl_sync(0xffffffffu, w_hi, i1 & 7);
    uint32_t u1 = (i1 < 32) ? a1 : b1;

    uint32_t a2 = __shfl_sync(0xffffffffu, w_lo, i2 & 31);
    uint32_t b2 = __shfl_sync(0xffffffffu, w_hi, i2 & 7);
    uint32_t u2 = (i2 < 32) ? a2 : b2;

    es_dq5_from_words<cb>(u0, u1, u2, r, frag0, frag1);
}

template <int cb>
__device__ __forceinline__ void es_dq6_from_words(
    uint32_t u0, uint32_t u1, uint32_t u2, int r, half2 frag0[2], half2 frag1[2])
{
    uint32_t hi = __funnelshift_l(u1, u0, r);
    uint32_t lo = __funnelshift_l(u2, u1, r);
    uint32_t m0, m1;
    ES_FSHF_IMM(m0, lo, hi, 18);
    ES_FSHF_IMM(m1, lo, hi, 6);
    uint32_t w0 = hi >> 16;
    uint32_t w1, w2, w3, w4, w5, w6, w7;
    ES_BFE16_IMM(w1, hi, 10);
    ES_BFE16_IMM(w2, hi, 4);
    ES_BFE16_IMM(w3, m0, 12);
    ES_BFE16_IMM(w4, m0, 6);
    w5 = m0 & 0xffffu;
    ES_BFE16_IMM(w6, m1, 6);
    w7 = m1 & 0xffffu;
    frag0[0] = es_decode_3inst_2<cb>(w0, w1);
    frag0[1] = es_decode_3inst_2<cb>(w2, w3);
    frag1[0] = es_decode_3inst_2<cb>(w4, w5);
    frag1[1] = es_decode_3inst_2<cb>(w6, w7);
}

template <int bits, int cb>
__device__ __forceinline__ void es_dq4(const uint32_t* ptr, int t_offset, half2 frag[2]) {
    constexpr int words = bits * 256 / 32;
    int b0 = (t_offset + 257) * bits - 16;
    int b2 = b0 + 3 * bits + 16;
    int i0 = b0 >> 5;
    int i2 = (b2 - 1) >> 5;
    int s2 = (-b2) & 31;

    uint32_t a = ptr[es_dq_wrap_idx<words>(i0)];
    uint32_t b = ptr[es_dq_wrap_idx<words>(i2)];
    uint32_t w3 = __funnelshift_r(b, a, s2)       & 0xffffu;
    uint32_t w2 = es_fshift(b, a, s2 + bits)      & 0xffffu;
    uint32_t w1 = es_fshift(b, a, s2 + bits * 2)  & 0xffffu;
    uint32_t w0 = es_fshift(b, a, s2 + bits * 3)  & 0xffffu;
    frag[0] = es_decode_3inst_2<cb>(w0, w1);
    frag[1] = es_decode_3inst_2<cb>(w2, w3);
}

template <int bits, int cb>
__device__ __forceinline__ void es_dq_dispatch(const uint32_t* ptr, int idx, half2 frag0[2], half2 frag1[2]) {
    if constexpr (bits == 1) {
        uint32_t i1 = idx >> 5;
        uint32_t i0 = (i1 + 7) & 7;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = __funnelshift_r(b, a, (~idx) & 24);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 1);
        ES_BFE16_IMM(w5, b, 2);
        ES_BFE16_IMM(w4, b, 3);
        ES_BFE16_IMM(w3, b, 4);
        ES_BFE16_IMM(w2, b, 5);
        ES_BFE16_IMM(w1, b, 6);
        ES_BFE16_IMM(w0, b, 7);
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 2) {
        uint32_t i1 = idx >> 4;
        uint32_t i0 = (i1 + 15) & 15;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        b = __funnelshift_r(b, a, ((~idx) & 8) << 1);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 2);
        ES_BFE16_IMM(w5, b, 4);
        ES_BFE16_IMM(w4, b, 6);
        ES_BFE16_IMM(w3, b, 8);
        ES_BFE16_IMM(w2, b, 10);
        ES_BFE16_IMM(w1, b, 12);
        ES_BFE16_IMM(w0, b, 14);
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 3) {
        constexpr int words = 24;
        int b1 = (idx + 257) * 3;
        int b0 = b1 - 16;
        int b2 = b1 + 21;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        int s2 = (-b2) & 31;
        uint32_t a = ptr[es_dq_wrap_idx<words>(i0)];
        uint32_t b = ptr[es_dq_wrap_idx<words>(i2)];
        uint32_t w7 = __funnelshift_r(b, a, s2);
        uint32_t w6 = w7 >> 3;
        uint32_t w5 = w6 >> 3;
        uint32_t w4 = w5 >> 3;
        uint32_t w3 = es_fshift(b, a, s2 + 12);
        uint32_t w2 = w3 >> 3;
        uint32_t w1 = w2 >> 3;
        uint32_t w0 = w1 >> 3;
        frag0[0] = es_decode_3inst_2<cb>(w0 & 0xffffu, w1 & 0xffffu);
        frag0[1] = es_decode_3inst_2<cb>(w2 & 0xffffu, w3 & 0xffffu);
        frag1[0] = es_decode_3inst_2<cb>(w4 & 0xffffu, w5 & 0xffffu);
        frag1[1] = es_decode_3inst_2<cb>(w6 & 0xffffu, w7 & 0xffffu);
    } else if constexpr (bits == 4) {
        uint32_t i1 = idx >> 3;
        uint32_t i0 = (i1 + 31) & 31;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
        ES_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 4);
        ES_BFE16_IMM(w5, b, 8);
        ES_BFE16_IMM(w4, b, 12);
        ES_BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        ES_BFE16_IMM(w1, s, 4); ES_BFE16_IMM(w0, s, 8);
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 5) {
        int lane = idx >> 3;
        int i0 = (40 * lane + 1269) >> 5;
        if (i0 >= 40) i0 -= 40;
        int i1 = (i0 == 39) ? 0 : i0 + 1;
        int i2 = (i1 == 39) ? 0 : i1 + 1;
        int r = (8 * lane + 21) & 31;
        es_dq5_from_words<cb>(ptr[i0], ptr[i1], ptr[i2], r, frag0, frag1);
    } else if constexpr (bits == 6) {
        int lane = idx >> 3;
        int i0 = (48 * lane + 1526) >> 5;
        if (i0 >= 48) i0 -= 48;
        int i1 = (i0 == 47) ? 0 : i0 + 1;
        int i2 = (i1 == 47) ? 0 : i1 + 1;
        int r = (lane & 1) ? 6 : 22;
        es_dq6_from_words<cb>(ptr[i0], ptr[i1], ptr[i2], r, frag0, frag1);
    } else if constexpr (bits == 7) {
        int lane = idx >> 3;
        int i0 = (56 * lane + 1783) >> 5;
        int idx0 = i0 >= 56 ? i0 - 56 : i0;
        int idx1 = idx0 == 55 ? 0 : idx0 + 1;
        int idx2 = idx1 == 55 ? 0 : idx1 + 1;
        uint32_t u0 = ptr[idx0], u1 = ptr[idx1], u2 = ptr[idx2];
        int sh = ((lane + 1) & 3) << 3;
        uint32_t lo  = __funnelshift_r(u2, u1, sh);
        uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t hi  = u0 >> sh;
        uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
        ES_FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        ES_BFE16_IMM(w6, lo, 7); ES_BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        ES_BFE16_IMM(w3, m0, 7); ES_BFE16_IMM(w2, m0, 14);
        ES_BFE16_IMM(w1, mid, 10);
        ES_FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else {  // bits == 8
        int lane = idx >> 3;
        uint32_t u0 = ptr[(2 * lane + 63) & 63];
        uint32_t u1 = ptr[(2 * lane) & 63];
        uint32_t u2 = ptr[(2 * lane + 1) & 63];
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = u2 & 0xffffu;
        ES_BFE16_IMM(w6, u2, 8); ES_BFE16_IMM(w5, u2, 16);
        ES_FSHF_IMM(w4, u2, u1, 24); w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        ES_BFE16_IMM(w2, u1, 8); ES_BFE16_IMM(w1, u1, 16);
        ES_FSHF_IMM(w0, u1, u0, 24); w0 &= 0xffffu;
        frag0[0] = es_decode_3inst_2<cb>(w0, w1);
        frag0[1] = es_decode_3inst_2<cb>(w2, w3);
        frag1[0] = es_decode_3inst_2<cb>(w4, w5);
        frag1[1] = es_decode_3inst_2<cb>(w6, w7);
    }
}

template <int bits, int cb>
__device__ __forceinline__ void es_dq_shfl(const uint32_t w_lo, int lane, half2 f0[2], half2 f1[2]) {
    if constexpr (bits == 1) {
        uint32_t i1 = lane >> 2;
        uint32_t i0 = (i1 + 7) & 7;
        uint32_t a = __shfl_sync(0xffffffffu, w_lo, i0);
        uint32_t b = __shfl_sync(0xffffffffu, w_lo, i1);
        int idx = lane << 3;
        b = __funnelshift_r(b, a, (~idx) & 24);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 1);
        ES_BFE16_IMM(w5, b, 2);
        ES_BFE16_IMM(w4, b, 3);
        ES_BFE16_IMM(w3, b, 4);
        ES_BFE16_IMM(w2, b, 5);
        ES_BFE16_IMM(w1, b, 6);
        ES_BFE16_IMM(w0, b, 7);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 2) {
        uint32_t i1 = lane >> 1;
        uint32_t i0 = (i1 + 15) & 15;
        uint32_t a = __shfl_sync(0xffffffffu, w_lo, i0);
        uint32_t b = __shfl_sync(0xffffffffu, w_lo, i1);
        int idx = lane << 3;
        b = __funnelshift_r(b, a, ((~idx) & 8) << 1);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 2);
        ES_BFE16_IMM(w5, b, 4);
        ES_BFE16_IMM(w4, b, 6);
        ES_BFE16_IMM(w3, b, 8);
        ES_BFE16_IMM(w2, b, 10);
        ES_BFE16_IMM(w1, b, 12);
        ES_BFE16_IMM(w0, b, 14);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 3) {
        const int i2 = (lane * 3 + 2) >> 2;
        const int i0 = (lane == 0) ? 23 : (i2 - 1);
        const int s2 = ((lane + 1) & 3) << 3;
        uint32_t a = __shfl_sync(0xffffffffu, w_lo, i0);
        uint32_t b = __shfl_sync(0xffffffffu, w_lo, i2);
        uint32_t lo = __funnelshift_r(b, a, s2);
        uint32_t hi = a >> s2;
        uint32_t mid;
        ES_FSHF_IMM(mid, lo, hi, 12);
        uint32_t w7 = lo & 0xffffu;
        uint32_t w6, w5, w4, w2, w1, w0;
        ES_BFE16_IMM(w6, lo, 3);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
        ES_BFE16_IMM(w5, lo, 6);
        ES_BFE16_IMM(w4, lo, 9);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        uint32_t w3 = mid & 0xffffu;
        ES_BFE16_IMM(w2, mid, 3);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        ES_BFE16_IMM(w1, mid, 6);
        ES_BFE16_IMM(w0, mid, 9);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
    } else {  // bits == 4
        uint32_t b = w_lo;
        uint32_t a = __shfl_sync(0xffffffffu, b, (lane + 31) & 31);
        uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
        ES_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 4);
        ES_BFE16_IMM(w5, b, 8);
        ES_BFE16_IMM(w4, b, 12);
        ES_BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        ES_BFE16_IMM(w1, s, 4); ES_BFE16_IMM(w0, s, 8);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    }
}

// Unpack 4 consecutive 3bpw tiles (4 * 24 = 96 u32 = 3 * 32 full-warp coalesced loads)
// into lanes 0..23 of w0..w3 via 5 warp shuffles (0 predicated loads).
__device__ __forceinline__ void es_unpack4_3bpw(
    uint32_t r0, uint32_t r1, uint32_t r2, int lane,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3)
{
    w0 = r0;
    const int s1 = (lane + 24) & 31;
    uint32_t t1a = __shfl_sync(0xffffffffu, r0, s1);
    uint32_t t1b = __shfl_sync(0xffffffffu, r1, s1);
    w1 = (lane < 8) ? t1a : t1b;
    const int s2 = (lane + 16) & 31;
    uint32_t t2a = __shfl_sync(0xffffffffu, r1, s2);
    uint32_t t2b = __shfl_sync(0xffffffffu, r2, s2);
    w2 = (lane < 16) ? t2a : t2b;
    w3 = __shfl_sync(0xffffffffu, r2, (lane + 8) & 31);
}

// Zero-shuffle per-lane EXL3 tile decode helpers (bits in {3, 4, 5, 6}):
// Each lane loads only the 2 or 3 u32 words spanning its 8 values (0 __shfl_sync, 0 SMEM).
template <int bits>
__host__ __device__ constexpr int es_lw() {
    return (bits <= 4) ? 2 : 3;
}

template <int bits>
__device__ __forceinline__ void es_lane_start(int lane, int& word, int& offset) {
    constexpr int TW = 8 * bits;
    const int first = 8 * lane * bits + bits - 16 + 256 * bits;
    const int w = first >> 5;
    word = (w >= TW) ? (w - TW) : w;
    offset = first & 31;
}

template <int bits, int cb>
__device__ __forceinline__ void es_decode_lane_z(
    const uint32_t (&w)[es_lw<bits>()], int lane, half2 f0[2], half2 f1[2])
{
    if constexpr (bits == 3) {
        const uint32_t a = w[0];
        const uint32_t b = w[1];
        const int s2 = ((lane + 1) & 3) << 3;
        const uint32_t lo = __funnelshift_r(b, a, s2);
        const uint32_t hi = a >> s2;
        uint32_t mid;
        ES_FSHF_IMM(mid, lo, hi, 12);
        const uint32_t w7 = lo & 0xffffu;
        uint32_t w6, w5, w4, w2, w1, w0;
        ES_BFE16_IMM(w6, lo, 3);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
        ES_BFE16_IMM(w5, lo, 6);
        ES_BFE16_IMM(w4, lo, 9);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        const uint32_t w3 = mid & 0xffffu;
        ES_BFE16_IMM(w2, mid, 3);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        ES_BFE16_IMM(w1, mid, 6);
        ES_BFE16_IMM(w0, mid, 9);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
    } else if constexpr (bits == 4) {
        const uint32_t a = w[0];
        const uint32_t b = w[1];
        uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
        ES_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        ES_BFE16_IMM(w6, b, 4);
        ES_BFE16_IMM(w5, b, 8);
        ES_BFE16_IMM(w4, b, 12);
        ES_BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        ES_BFE16_IMM(w1, s, 4); ES_BFE16_IMM(w0, s, 8);
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    } else if constexpr (bits == 5) {
        const int r = (8 * lane + 21) & 31;
        es_dq5_from_words<cb>(w[0], w[1], w[2], r, f0, f1);
    } else if constexpr (bits == 6) {
        const int r = (lane & 1) ? 6 : 22;
        es_dq6_from_words<cb>(w[0], w[1], w[2], r, f0, f1);
    }
}

// Fast warp-cooperative decode kernel for rows <= 4:
// Fuses input suh + FWHT-128 in shared memory per 1024-elem K-chunk (eliminating work_x launch),
// decodes trellis weights in-warp via register shuffles (bits <= 4) without MMA m16n8k16 waste,

