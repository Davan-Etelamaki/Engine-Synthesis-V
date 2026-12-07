#include "es_kernels.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ half2 decode_e2m1x2_gemv(uint8_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t out_pk = 0;
    uint16_t tmp = (uint16_t)byte_val;
    asm("{ .reg .b8 __$t1, __$tz; \n"
        "  mov.b16 {__$t1, __$tz}, %1; \n"
        "  cvt.rn.f16x2.e2m1x2 %0, __$t1; }\n"
        : "=r"(out_pk) : "h"(tmp));
    return *reinterpret_cast<const half2*>(&out_pk);
#else
    const uint32_t aa = 0x3E3C3800u;
    const uint32_t bb = 0x46444240u;
    uint32_t c = (uint32_t)byte_val;
    uint32_t s0 = c & 7u;
    uint32_t s1 = (c >> 4) & 7u;
    uint32_t d0, d1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d0) : "r"(aa), "r"(bb), "r"(s0));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(aa), "r"(bb), "r"(s1));
    uint32_t v1 = (d0 << 8) ^ ((c & 8u) << 12);
    uint32_t v2 = (d1 << 8) ^ ((c & 0x80u) << 8);
    uint32_t pk = (v1 & 0xFFFFu) | ((v2 & 0xFFFFu) << 16);
    return *reinterpret_cast<const half2*>(&pk);
#endif
}

__device__ __forceinline__ float decode_exl3_state(uint16_t state, int32_t cb) {
    uint32_t s = (uint32_t)state;
    if (cb == 1) {  // MCG 0xCBAC1FEDu
        uint32_t p = (s * 0xCBAC1FEDu) & 0xFFFFFFFFu;
        int32_t q = (int32_t)(p >> 16) - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    } else if (cb == 2) {  // MUL1 0x83DCD12Du
        uint32_t p = (s * 0x83DCD12Du) & 0xFFFFFFFFu;
        int32_t q = (int32_t)(p >> 16) - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    } else {  // 3INST default
        uint32_t x = s ^ (s >> 5);
        x = (x * 0x9E37u) & 0xFFFFu;
        int32_t q = (int32_t)x - 32768;
        return (float)q * (1.24371088f / 32768.0f);
    }
}

__global__ void gemv_nvfp4_kernel(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const __nv_fp8_e4m3* __restrict__ w_scales,
    float global_scale,
    half* __restrict__ y,
    int32_t k_dim,
    int32_t n_dim)
{
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col >= n_dim) return;

    int lane = threadIdx.x;  // 32 threads per output element
    int half_k = (k_dim + 1) / 2;
    int sc_k = (k_dim + 15) / 16;
    const half* x_row = x + (int64_t)row * k_dim;
    const uint8_t* w_col = w_packed + (int64_t)col * half_k;
    const __nv_fp8_e4m3* s_col = w_scales + (int64_t)col * sc_k;

    float acc = 0.0f;
    if ((k_dim & 15) == 0 && (reinterpret_cast<uintptr_t>(w_col) & 7) == 0 && (reinterpret_cast<uintptr_t>(x_row) & 3) == 0) {
        int num_blocks16 = k_dim >> 4;
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_col);
        const half2* x_h2 = reinterpret_cast<const half2*>(x_row);
        for (int blk = lane; blk < num_blocks16; blk += 32) {
            float sc = (float)s_col[blk];
            uint32_t p0 = w_u32[blk * 2 + 0];
            uint32_t p1 = w_u32[blk * 2 + 1];
            float blk_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                half2 wd = decode_e2m1x2_gemv((uint8_t)((p0 >> (i * 8)) & 0xFFu));
                float2 xf = __half22float2(x_h2[blk * 8 + i]);
                blk_sum += xf.x * __half2float(wd.x) + xf.y * __half2float(wd.y);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                half2 wd = decode_e2m1x2_gemv((uint8_t)((p1 >> (i * 8)) & 0xFFu));
                float2 xf = __half22float2(x_h2[blk * 8 + 4 + i]);
                blk_sum += xf.x * __half2float(wd.x) + xf.y * __half2float(wd.y);
            }
            acc += blk_sum * sc;
        }
    } else {
        for (int k2 = lane; k2 < half_k; k2 += 32) {
            half2 wd = decode_e2m1x2_gemv(w_col[k2]);
            float sc = (float)s_col[k2 / 8];
            int k0 = k2 * 2;
            float x0 = __half2float(x_row[k0]);
            float x1 = (k0 + 1 < k_dim) ? __half2float(x_row[k0 + 1]) : 0.0f;
            acc += (x0 * __half2float(wd.x) + x1 * __half2float(wd.y)) * sc;
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    if (lane == 0) {
        y[(int64_t)row * n_dim + col] = __float2half(acc * global_scale);
    }
}

__global__ void gemv_exl3_kernel(
    const half* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const half* __restrict__ scales,
    half* __restrict__ y,
    int32_t k_dim,
    int32_t n_dim,
    int32_t bits_per_weight,
    int32_t codebook_id)
{
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col >= n_dim) return;

    int lane = threadIdx.x;
    const half* x_row = x + (int64_t)row * k_dim;
    int32_t words_per_col = (int32_t)(((int64_t)k_dim * bits_per_weight + 31) / 32);
    const uint32_t* w_col = w_packed + (int64_t)col * words_per_col;
    uint32_t mask = (bits_per_weight == 16) ? 0xFFFFu : ((1u << bits_per_weight) - 1u);
    int32_t sc_k = (k_dim + 127) / 128;

    float acc = 0.0f;
    if ((k_dim & 15) == 0 && bits_per_weight < 16) {
        int num_blks = k_dim / 16;
        for (int blk = lane; blk < num_blks; blk += 32) {
            int k_base = blk * 16;
            float sc = scales ? __half2float(scales[(int64_t)col * sc_k + (k_base / 128)]) : 1.0f;
            uint32_t state = 0;
            float blk_sum = 0.0f;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                int k = k_base + t;
                int64_t bit_off = (int64_t)k * bits_per_weight;
                int w_idx = (int)(bit_off >> 5);
                int bit_sh = (int)(bit_off & 31);
                uint32_t raw = w_col[w_idx] >> bit_sh;
                if (bit_sh + bits_per_weight > 32 && w_idx + 1 < words_per_col) {
                    raw |= w_col[w_idx + 1] << (32 - bit_sh);
                }
                state = ((state << bits_per_weight) | (raw & mask)) & 0xFFFFu;
                float w = decode_exl3_state((uint16_t)state, codebook_id);
                blk_sum += __half2float(x_row[k]) * w;
            }
            acc += blk_sum * sc;
        }
    } else {
        for (int k = lane; k < k_dim; k += 32) {
            int64_t bit_off = (int64_t)k * bits_per_weight;
            int w_idx = (int)(bit_off >> 5);
            int bit_sh = (int)(bit_off & 31);
            uint32_t raw = w_col[w_idx] >> bit_sh;
            if (bit_sh + bits_per_weight > 32 && w_idx + 1 < words_per_col) {
                raw |= w_col[w_idx + 1] << (32 - bit_sh);
            }
            uint16_t state = (uint16_t)(raw & mask);
            float w = decode_exl3_state(state, codebook_id);
            float sc = scales ? __half2float(scales[(int64_t)col * sc_k + (k / 128)]) : 1.0f;
            acc += __half2float(x_row[k]) * w * sc;
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    }
    if (lane == 0) {
        y[(int64_t)row * n_dim + col] = __float2half(acc);
    }
}

}  // namespace

extern "C" {

es_status_t es_gemv_nvfp4(
    const void* x, const void* w_packed, const void* w_scales_e4m3,
    float global_scale, void* y, int32_t rows, int32_t k_dim, int32_t n_dim,
    es_stream_t stream)
{
    if (!x || !w_packed || !w_scales_e4m3 || !y || k_dim <= 0 || n_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((n_dim + 7) / 8), (unsigned)rows, 1);
    gemv_nvfp4_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const uint8_t*)w_packed, (const __nv_fp8_e4m3*)w_scales_e4m3,
        global_scale, (half*)y, k_dim, n_dim);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gemv_exl3(
    const void* x, const void* w_packed, const void* scales, void* y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    int32_t bits_per_weight, int32_t codebook_id, es_stream_t stream)
{
    if (!x || !w_packed || !y || k_dim <= 0 || n_dim <= 0 || bits_per_weight <= 0 || bits_per_weight > 16) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    dim3 block(32, 8, 1);
    dim3 grid((unsigned)((n_dim + 7) / 8), (unsigned)rows, 1);
    gemv_exl3_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const half*)x, (const uint32_t*)w_packed, (const half*)scales,
        (half*)y, k_dim, n_dim, bits_per_weight, codebook_id);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
