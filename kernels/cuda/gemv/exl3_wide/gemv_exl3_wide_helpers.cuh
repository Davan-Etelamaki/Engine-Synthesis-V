#pragma once

#include "gemv/dense_nvfp4/gemv_common.cuh"
#include "gemv_wide_common.cuh"

namespace es_wide_detail {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t wide_pdl_prefetch_u4(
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
#endif

__device__ __forceinline__ void wide_compute_k_range(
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

__device__ __forceinline__ int32_t wide_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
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

__device__ __forceinline__ void wide_st_release_gpu(int32_t* addr, int32_t val) {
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

template <int cb>
__device__ __forceinline__ void wide_dq4_prmt(
    uint32_t b, uint32_t a, half2 f0[2], half2 f1[2])
{
    uint32_t s;
    ES_FSHF_IMM(s, b, a, 20);
    const uint32_t b4 = b >> 4;
    const uint32_t s4 = s >> 4;
    const uint32_t w7 = __byte_perm(b, 0u, 0x4410u);
    const uint32_t w6 = __byte_perm(b4, 0u, 0x4410u);
    const uint32_t w5 = __byte_perm(b, 0u, 0x4421u);
    const uint32_t w4 = __byte_perm(b4, 0u, 0x4421u);
    const uint32_t w3 = b >> 16;
    const uint32_t w2 = __byte_perm(s, 0u, 0x4410u);
    const uint32_t w1 = __byte_perm(s4, 0u, 0x4410u);
    const uint32_t w0 = __byte_perm(s, 0u, 0x4421u);
    f0[0] = es_decode_3inst_2<cb>(w0, w1);
    f0[1] = es_decode_3inst_2<cb>(w2, w3);
    f1[0] = es_decode_3inst_2<cb>(w4, w5);
    f1[1] = es_decode_3inst_2<cb>(w6, w7);
}

__device__ __forceinline__ uint32_t wide_unpack_u4_slice(
    const uint4& q, int slice_idx, int lane)
{
    const int src = (slice_idx << 3) + (lane >> 2);
    const int comp = lane & 3;
    const uint32_t x = __shfl_sync(0xffffffffu, q.x, src);
    const uint32_t y = __shfl_sync(0xffffffffu, q.y, src);
    const uint32_t z = __shfl_sync(0xffffffffu, q.z, src);
    const uint32_t w = __shfl_sync(0xffffffffu, q.w, src);
    if (comp == 0) {
        return x;
    }
    if (comp == 1) {
        return y;
    }
    if (comp == 2) {
        return z;
    }
    return w;
}

template <int bits, int NT, int NW>
__device__ __forceinline__ void wide_fast_load_slice(
    const uint32_t* __restrict__ tp, int lane, bool aligned16,
    uint64_t l2_pol, uint32_t dst[NW])
{
    if (aligned16) {
        if constexpr (bits == 3 && NT == 2) {
            const uint4 q0 = (lane < 12)
                ? es_ld_evict_first_u32x4(tp + lane * 4, l2_pol)
                : make_uint4(0u, 0u, 0u, 0u);
            dst[0] = wide_unpack_u4_slice(q0, 0, lane);
            const uint32_t d1 = wide_unpack_u4_slice(q0, 1, lane);
            dst[1] = (lane < 16) ? d1 : 0u;
        } else if constexpr (bits == 4 && NT == 4) {
            const uint4 q = es_ld_evict_first_u32x4(tp + lane * 4, l2_pol);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                dst[w] = wide_unpack_u4_slice(q, w, lane);
            }
        } else if constexpr (bits == 4 && NT == 2) {
            const uint4 q = (lane < 16)
                ? es_ld_evict_first_u32x4(tp + lane * 4, l2_pol)
                : make_uint4(0u, 0u, 0u, 0u);
            dst[0] = wide_unpack_u4_slice(q, 0, lane);
            dst[1] = wide_unpack_u4_slice(q, 1, lane);
        } else if constexpr (bits == 5 && NT == 4) {
            const uint4 q0 = es_ld_evict_first_u32x4(tp + lane * 4, l2_pol);
            const uint4 q1 = (lane < 8)
                ? es_ld_evict_first_u32x4(tp + 128 + lane * 4, l2_pol)
                : make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                dst[w] = wide_unpack_u4_slice(q0, w, lane);
            }
            dst[4] = wide_unpack_u4_slice(q1, 0, lane);
        } else {
            // bits == 5 && NT == 2 (80 u32s = 20 uint4s)
            const uint4 q0 = (lane < 20)
                ? es_ld_evict_first_u32x4(tp + lane * 4, l2_pol)
                : make_uint4(0u, 0u, 0u, 0u);
            dst[0] = wide_unpack_u4_slice(q0, 0, lane);
            dst[1] = wide_unpack_u4_slice(q0, 1, lane);
            const uint32_t d2 = wide_unpack_u4_slice(q0, 2, lane);
            dst[2] = (lane < 16) ? d2 : 0u;
        }
    } else {
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            if constexpr (bits == 3) {
                if (w == 1) {
                    dst[w] = (lane < 16)
                        ? es_ld_evict_first_u32(tp + 32 + lane, l2_pol) : 0u;
                } else {
                    dst[w] = es_ld_evict_first_u32(tp + lane, l2_pol);
                }
            } else if constexpr (bits == 5) {
                if (NT == 2 && w == 2) {
                    dst[w] = (lane < 16)
                        ? es_ld_evict_first_u32(tp + 64 + lane, l2_pol) : 0u;
                } else {
                    dst[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                }
            } else {
                dst[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
            }
        }
    }
}

__device__ __forceinline__ void wide_nt8_splitk_epilogue(
    const float sh_out[128], const half* __restrict__ svh, half* __restrict__ Y,
    int32_t n_dim, float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done)
{
    const int n0 = (int)blockIdx.x * 128;
    const int lane = threadIdx.x & 31;
    const int sk = (int)blockIdx.y;
    const int c = lane * 4;
    float v0 = sh_out[c + 0];
    float v1 = sh_out[c + 1];
    float v2 = sh_out[c + 2];
    float v3 = sh_out[c + 3];
    reinterpret_cast<float4*>(splitk_partials + (size_t)sk * (size_t)n_dim + n0)[lane] =
        make_float4(v0, v1, v2, v3);
    if (splitk_done != nullptr) {
        __threadfence();
        __syncwarp();
        int arrived = 0;
        if (lane == 0) {
            arrived = wide_atom_add_acq_rel_gpu(&splitk_done[blockIdx.x], 1);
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
                    splitk_partials + (size_t)s * (size_t)n_dim + n0);
                float4 part = (s == sk) ? my_v : __ldcg(src + lane);
                v0 += part.x;
                v1 += part.y;
                v2 += part.z;
                v3 += part.w;
            }
            es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
            es_store_128_half_warp(Y + n0, outv, lane);
            __syncwarp();
            if (lane == 0) {
                wide_st_release_gpu(&splitk_done[blockIdx.x], 0);
            }
        }
    }
}

__device__ __forceinline__ void wide_mr_splitk_finalize_warp0(
    const half* __restrict__ svh, half* __restrict__ Y,
    int32_t rows, int32_t n_dim, int32_t n0, int num_sk,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done)
{
    const int lane = threadIdx.x & 31;
    __threadfence();
    __syncwarp();
    int arrived = 0;
    if (lane == 0) {
        arrived = wide_atom_add_acq_rel_gpu(&splitk_done[blockIdx.x], 1);
    }
    __syncwarp();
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
                    ((size_t)s * (size_t)rows + (size_t)r) * (size_t)n_dim + n0;
                float4 part = __ldcg(
                    reinterpret_cast<const float4*>(splitk_partials + off) + lane);
                v0 += part.x;
                v1 += part.y;
                v2 += part.z;
                v3 += part.w;
            }
            es_half4 outv = exl3_wide_svh_f4_warp0(v0, v1, v2, v3, svh, n0, lane);
            es_store_128_half_warp(Y + (size_t)r * n_dim + n0, outv, lane);
        }
        __syncwarp();
        if (lane == 0) {
            wide_st_release_gpu(&splitk_done[blockIdx.x], 0);
        }
    }
}

template <int bits, int cb>
__device__ __forceinline__ void l1_mr_load_and_dq_tile(
    const uint32_t* __restrict__ tp, int lane, uint64_t l2_pol, half2 f0[2], half2 f1[2])
{
    if constexpr (bits == 3) {
        uint32_t w0 = (lane < 24) ? es_ld_evict_first_u32(tp + lane, l2_pol) : 0u;
        es_dq_shfl<3, cb>(w0, lane, f0, f1);
    } else if constexpr (bits == 4) {
        const uint32_t b = __ldg(tp + lane);
        const uint32_t a = __ldg(tp + ((lane + 31) & 31));
        wide_dq4_prmt<cb>(b, a, f0, f1);
    } else if constexpr (bits == 5) {
        uint32_t w0 = es_ld_evict_first_u32(tp + lane, l2_pol);
        uint32_t w1 = (lane < 8) ? es_ld_evict_first_u32(tp + 32 + lane, l2_pol) : 0u;
        es_dq5_shfl<cb>(w0, w1, lane, f0, f1);
    } else if constexpr (bits == 6) {
        int i0 = (48 * lane + 1526) >> 5;
        if (i0 >= 48) {
            i0 -= 48;
        }
        const int i1 = (i0 == 47) ? 0 : i0 + 1;
        const int i2 = (i1 == 47) ? 0 : i1 + 1;
        const int r = (lane & 1) ? 6 : 22;
        es_dq6_from_words<cb>(__ldg(tp + i0), __ldg(tp + i1), __ldg(tp + i2), r, f0, f1);
    } else {
        // bits == 8: 64 u32s per tile, 2 u32s per lane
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
__device__ __forceinline__ void l1_mr_nt8_compute(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    int32_t rows, int32_t k_dim, int32_t ntiles, int32_t nt_base,
    int32_t k_start, int32_t k_end, float acc0[MAX_ROWS][2], float acc1[MAX_ROWS][2])
{
    constexpr int TILE_U32 = 8 * bits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kl = lane & 3;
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

        float2 a0[MAX_ROWS];
        float2 a1[MAX_ROWS];
        #pragma unroll
        for (int r = 0; r < MAX_ROWS; ++r) {
            if (r < rows) {
                const half2* xp =
                    reinterpret_cast<const half2*>(X + (size_t)r * k_dim + x_koff);
                a0[r] = __half22float2(xp[kl]);
                a1[r] = __half22float2(xp[kl + 4]);
            }
        }

        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            half2 f0[2];
            half2 f1[2];
            l1_mr_load_and_dq_tile<bits, cb>(
                tp_base + (size_t)t * TILE_U32, lane, l2_pol, f0, f1);
            const float2 f0_0 = __half22float2(f0[0]);
            const float2 f0_1 = __half22float2(f0[1]);
            const float2 f1_0 = __half22float2(f1[0]);
            const float2 f1_1 = __half22float2(f1[1]);

            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    acc0[r][t] = fmaf(
                        a0[r].x, f0_0.x,
                        fmaf(a0[r].y, f0_0.y,
                             fmaf(a1[r].x, f0_1.x, fmaf(a1[r].y, f0_1.y, acc0[r][t]))));
                    acc1[r][t] = fmaf(
                        a0[r].x, f1_0.x,
                        fmaf(a0[r].y, f1_0.y,
                             fmaf(a1[r].x, f1_1.x, fmaf(a1[r].y, f1_1.y, acc1[r][t]))));
                }
            }
        }
    }
}

template <int MAX_ROWS>
__device__ __forceinline__ void l1_mr_nt8_epilogue(
    const float acc0[MAX_ROWS][2], const float acc1[MAX_ROWS][2], float sh_out[128],
    const half* __restrict__ svh, half* __restrict__ Y,
    int32_t rows, int32_t n_dim, int32_t n0,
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
                    ((size_t)sk * (size_t)rows + (size_t)r) * (size_t)n_dim + n0;
                reinterpret_cast<float4*>(splitk_partials + off)[lane] =
                    make_float4(sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3]);
            } else {
                es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
                es_store_128_half_warp(Y + (size_t)r * n_dim + n0, outv, lane);
            }
        }
        if (r + 1 < rows) {
            __syncthreads();
        }
    }

    if (use_splitk && warp == 0 && splitk_done != nullptr) {
        wide_mr_splitk_finalize_warp0(
            svh, Y, rows, n_dim, n0, num_sk, splitk_partials, splitk_done);
    }
}

// Finalize cross-CTA Split-K partials for es_gemv_exl3_had (rows == 1..8)
// with fused optional svh FWHT-128 in a single warp per 128 output columns.
template <int SPLIT_K>
__global__ __launch_bounds__(32)
void exl3_splitk_finalize_svh_kernel(
    const float* __restrict__ partials, const half* __restrict__ svh,
    half* __restrict__ Y, int32_t n_dim)
{
    const int lane = threadIdx.x & 31;
    const int n0 = (int)blockIdx.x * 128;
    const int row = (int)blockIdx.y;
    const int col4 = n0 + lane * 4;
    const float* row_partials = partials + (size_t)row * (size_t)SPLIT_K * (size_t)n_dim;
    half* Y_row = Y + (size_t)row * (size_t)n_dim;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    if (svh && n0 + 128 <= n_dim && lane < 16 &&
        ((((uintptr_t)(svh + n0)) & 15u) == 0u)) {
        pf_tag = wide_pdl_prefetch_u4(
            reinterpret_cast<const uint32_t*>(svh + n0) + lane * 4,
            es_evict_first_policy());
    }
    cudaGridDependencySynchronize();
#endif

    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    if (col4 < n_dim) {
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            const float4* src =
                reinterpret_cast<const float4*>(row_partials + (size_t)sk * n_dim + n0);
            float4 p = src[lane];
            v0 += p.x;
            v1 += p.y;
            v2 += p.z;
            v3 += p.w;
        }
    }
    if (svh) {
        constexpr float r_scale = 0.088388347648f;
        float s0 = v0 + v1;
        float d0 = v0 - v1;
        float s1 = v2 + v3;
        float d1 = v2 - v3;
        float h0 = s0 + s1;
        float h1 = d0 + d1;
        float h2 = s0 - s1;
        float h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        es_half4 outv;
        outv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        outv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
        es_half4 sc = ((const es_half4*)(svh + n0))[lane];
        outv.x = __hmul2(outv.x, sc.x);
        outv.y = __hmul2(outv.y, sc.y);
        es_store_128_half_warp(Y_row + n0, outv, lane);
    } else if (n0 + 128 <= n_dim) {
        es_half4 outv;
        outv.x = __floats2half2_rn(v0, v1);
        outv.y = __floats2half2_rn(v2, v3);
        es_store_128_half_warp(Y_row + n0, outv, lane);
    } else if (col4 < n_dim) {
        es_half4 outv;
        outv.x = __floats2half2_rn(v0, v1);
        outv.y = __floats2half2_rn(v2, v3);
        ((es_half4*)(Y_row + n0))[lane] = outv;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (__builtin_expect(n_dim < 0, 0)) {
        Y_row[lane] = __ushort_as_half((uint16_t)pf_tag);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

#define ES_WIDE_MMA_BANDED_MIN_BLOCKS(bits, cb, use_suh, R8) \
    ((use_suh) \
         ? 3 \
         : ((R8) \
                ? (((bits) == 8 || (((bits) == 3 || (bits) == 6) && (cb) != 2)) ? 5 : 4) \
                : (((bits) == 3 || (bits) == 5) ? 3 : 4)))

template <int bits, int cb, bool use_suh, bool R8 = false>
__global__ __launch_bounds__(128, ES_WIDE_MMA_BANDED_MIN_BLOCKS(bits, cb, use_suh, R8))
void exl3_gemv_mma_nt8_banded_kernel(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    const half* __restrict__ suh, const half* __restrict__ svh, half* __restrict__ Y,
    int32_t rows, int32_t k_dim, int32_t full_n_dim,
    int32_t band0_end, int32_t band1_start, int32_t band1_end)
{
    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

    const int blk = (int)blockIdx.x;
    const int band0_blks = band0_end >> 7;
    const int band1_blk0 = band1_start >> 7;
    const int src_blk = (blk < band0_blks) ? blk : (band1_blk0 + (blk - band0_blks));
    const int nt_base = src_blk * 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int ntiles = full_n_dim >> 4;
        const int kt0 = warp;
        if (kt0 < (k_dim >> 4) && nt_base + 8 <= ntiles &&
            (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, es_evict_first_policy());
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    const half* suh_arg = use_suh ? suh : nullptr;
    const int n0_src = nt_base * 16;
    const int n0_dst = (int)blockIdx.x * 128;
    const int out_n_dim = band0_end + (band1_end - band1_start);
    if constexpr (R8 && !use_suh) {
        float acc[8][2][2];
        exl3_mma_nt8_compute_r8<bits, cb>(
            X, B32, rows, k_dim, full_n_dim, nt_base, sh, acc, 0, k_dim);
        exl3_mma_nt8_epilogue_r8(
            acc, sh, sh_last, 0, rows, rows, n0_src, svh,
            nullptr, nullptr, 0, (size_t)out_n_dim, (size_t)n0_dst,
            [&](int row, es_half4 outv, int lane) {
                es_store_128_half_warp(Y + (size_t)row * out_n_dim + n0_dst, outv, lane);
            });
    } else {
        for (int m0 = 0; m0 < rows; m0 += 16) {
            const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
            float acc[8][2][4];
            exl3_mma_nt8_compute<bits, cb>(
                X + (size_t)m0 * k_dim, B32, suh_arg, cur_rows, k_dim, full_n_dim, nt_base,
                sh, acc, 0, k_dim);
            exl3_mma_nt8_epilogue(
                acc, sh, sh_last, m0, cur_rows, rows, n0_src, svh,
                nullptr, nullptr, 0, (size_t)out_n_dim, (size_t)n0_dst,
                [&](int row, es_half4 outv, int lane) {
                    es_store_128_half_warp(Y + (size_t)row * out_n_dim + n0_dst, outv, lane);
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

// Minimal-SMEM (512B), high-occupancy L1-cached multi-row (B=2..8) decode GEMV kernel.
// 128 threads (4 warps), 128 output cols/CTA (2 N-tiles per warp), zero SMEM for X/tiles/K-red.
template <int bits, int cb, int MAX_ROWS>
__global__ __launch_bounds__(128, (MAX_ROWS <= 4) ? 6 : 4)
void exl3_gemv_l1_mr_nt8_kernel(
    const half* __restrict__ X, const uint32_t* __restrict__ B32,
    const half* __restrict__ svh, half* __restrict__ Y,
    int32_t rows, int32_t k_dim, int32_t n_dim,
    float* __restrict__ splitk_partials, int32_t* __restrict__ splitk_done)
{
    __shared__ float sh_out[128];

    const int nt_base = (int)blockIdx.x * 8;
    const int n0 = nt_base * 16;
    const int ntiles = n_dim >> 4;

    int32_t k_start = 0;
    int32_t k_end = k_dim;
    wide_compute_k_range(k_dim, 6, splitk_partials != nullptr, k_start, k_end);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int TILE_U32 = 8 * bits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint32_t pf_tag = 0u;
    if (k_start < k_end && nt_base + 8 <= ntiles && lane < (2 * TILE_U32) &&
        (((uintptr_t)B32) & 15u) == 0u) {
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4)) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, es_evict_first_policy());
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    float acc0[MAX_ROWS][2];
    float acc1[MAX_ROWS][2];
    l1_mr_nt8_compute<bits, cb, MAX_ROWS>(
        X, B32, rows, k_dim, ntiles, nt_base, k_start, k_end, acc0, acc1);
    l1_mr_nt8_epilogue<MAX_ROWS>(
        acc0, acc1, sh_out, svh, Y, rows, n_dim, n0, splitk_partials, splitk_done);
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int MAX_ROWS>
static inline cudaError_t launch_exl3_l1_mr_nt8_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_nt8_kernel<bits, 0, MAX_ROWS>, grid, block, 0, stream,
                X, B32, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_nt8_kernel<bits, 1, MAX_ROWS>, grid, block, 0, stream,
                X, B32, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_nt8_kernel<bits, 2, MAX_ROWS>, grid, block, 0, stream,
                X, B32, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits, bool use_suh, bool R8 = false>
static inline cudaError_t launch_exl3_mma_nt8_banded_suh(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t full_n_dim,
    int32_t band0_end, int32_t band1_start, int32_t band1_end, int32_t cb)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_banded_kernel<bits, 0, use_suh, R8>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, full_n_dim,
                band0_end, band1_start, band1_end);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_banded_kernel<bits, 1, use_suh, R8>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, full_n_dim,
                band0_end, band1_start, band1_end);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_banded_kernel<bits, 2, use_suh, R8>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, full_n_dim,
                band0_end, band1_start, band1_end);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits>
static inline cudaError_t launch_exl3_mma_nt8_banded_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t full_n_dim,
    int32_t band0_end, int32_t band1_start, int32_t band1_end, int32_t cb)
{
    if (suh == nullptr) {
        if (rows <= 8) {
            return launch_exl3_mma_nt8_banded_suh<bits, false, true>(
                grid, block, stream, X, B32, nullptr, svh, Y,
                rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, cb);
        }
        return launch_exl3_mma_nt8_banded_suh<bits, false, false>(
            grid, block, stream, X, B32, nullptr, svh, Y,
            rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, cb);
    }
    return launch_exl3_mma_nt8_banded_suh<bits, true>(
        grid, block, stream, X, B32, suh, svh, Y,
        rows, k_dim, full_n_dim, band0_end, band1_start, band1_end, cb);
}

}  // namespace es_wide_detail
