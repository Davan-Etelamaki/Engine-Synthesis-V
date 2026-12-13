#include "gemv/gemv_common.cuh"
#include "gemv/gemv_wide_common.cuh"

namespace {

constexpr int WIDE_SPLITK_MAX = 24;
constexpr size_t WIDE_SPLITK_BUF_CAP = (size_t)WIDE_SPLITK_MAX * 16384;
constexpr int32_t WIDE_SPLITK_DONE_CAP = 512;
__device__ float g_wide_splitk_buf[WIDE_SPLITK_BUF_CAP];
__device__ int32_t g_wide_splitk_done[WIDE_SPLITK_DONE_CAP];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t wide_pdl_prefetch_u4(const uint32_t* ptr, uint64_t l2_pol) {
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

__device__ __forceinline__ int32_t wide_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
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

__device__ __forceinline__ void wide_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                 :: "l"(addr), "r"(val)
                 : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

__device__ __forceinline__ uint32_t wide_unpack_u4_slice(const uint4& q, int slice_idx, int lane) {
    const int src = (slice_idx << 3) + (lane >> 2);
    const int comp = lane & 3;
    const uint32_t x = __shfl_sync(0xffffffffu, q.x, src);
    const uint32_t y = __shfl_sync(0xffffffffu, q.y, src);
    const uint32_t z = __shfl_sync(0xffffffffu, q.z, src);
    const uint32_t w = __shfl_sync(0xffffffffu, q.w, src);
    return (comp == 0) ? x : ((comp == 1) ? y : ((comp == 2) ? z : w));
}

// Wide NT=8 (128 cols/CTA = exact 1 FWHT-128 block) decode kernel for rows == 1:
// Supports bits 3, 4, 5, 6, 8 with optional in-kernel atomic Split-K and fused svh FWHT-128.
template <int bits, int cb>
__global__ __launch_bounds__(256, (bits <= 4) ? 3 : 2)
void exl3_gemv_fast_wide_nt8_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ Y,
    int32_t k_dim,
    int32_t n_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[1024];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 64 : 1];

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

    const int nt_base = (int)blockIdx.x * 8;
    const int n0 = nt_base * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int ntiles = n_dim >> 4;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && nt_base + 8 <= ntiles && (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, es_evict_first_policy());
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    exl3_wide_nt8_compute<bits, cb>(
        X, B32, suh, k_dim, n_dim, nt_base, sh_x, sh_red, &sh_tile[0][0], sh_out, k_start, k_end);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif

    if (splitk_partials != nullptr) {
        if ((threadIdx.x >> 5) == 0) {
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
                __threadfence_block();
                __syncwarp();
                int arrived = 0;
                if (lane == 0) {
                    arrived = wide_atom_add_acq_rel_gpu(&splitk_done[blockIdx.x], 1);
                }
                const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == (int)gridDim.y - 1);
                if (is_last) {
                    const int num_sk = (int)gridDim.y;
                    const float4 my_v = make_float4(v0, v1, v2, v3);
                    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
                    for (int s = 0; s < num_sk; ++s) {
                        float4 part = (s == sk) ? my_v : __ldcg(
                            reinterpret_cast<const float4*>(
                                splitk_partials + (size_t)s * (size_t)n_dim + n0) + lane);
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
    } else if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
        es_store_128_half_warp(Y + n0, outv, lane);
    }
}

// Wide multi-N-tile decode kernel for rows == 1 (NT=2 or NT=4, bits == 4 or 5).
template <int bits, int cb, int WK, int NT>
__global__ __launch_bounds__(WK * 32)
void exl3_gemv_fast_wide_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ Y,
    int32_t k_dim,
    int32_t n_dim)
{
    (void)svh;
    static_assert(
        (bits == 4 || bits == 5) && (NT == 2 || NT == 4),
        "wide kernel supports bits 4/5 with NT 2/4");
    constexpr int TILE_U32 = 8 * bits;
    constexpr int CHUNK_K = 2048;
    constexpr int PF = 2;
    constexpr int NW = (bits == 4) ? NT : ((NT == 4) ? 5 : 3);
    constexpr float r_scale = 0.088388347648f;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt_base = (int)blockIdx.x * NT;
    const int ntiles = n_dim >> 4;
    const int kl = lane & 3;

    __shared__ half2 sh_x[CHUNK_K / 2];
    __shared__ float sh_red[WK][NT * 16];

    float acc0[NT] = {};
    float acc1[NT] = {};
    const uint64_t l2_pol = es_evict_first_policy();
    const bool aligned16 = ((((uintptr_t)B32) & 15u) == 0u);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    if (warp < (k_dim >> 4) && aligned16) {
        const uint32_t* bp0 = B32 + ((size_t)warp * ntiles + nt_base) * TILE_U32;
        constexpr int TOTAL_U4 = (NT * TILE_U32) >> 2;
        if (lane < TOTAL_U4) {
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, l2_pol);
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    for (int k0 = 0; k0 < k_dim; k0 += CHUNK_K) {
        int chunk_len = k_dim - k0;
        if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

        if (suh) {
            int num_h128 = chunk_len >> 7;
            for (int hb = warp; hb < num_h128; hb += WK) {
                int koff = k0 + hb * 128;
                es_half4 v = ((const es_half4*)(X + koff))[lane];
                es_half4 s = ((const es_half4*)(suh + koff))[lane];
                v.x = __hmul2(v.x, s.x);
                v.y = __hmul2(v.y, s.y);
                float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
                float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
                float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                ((es_half4*)(&sh_x[hb * 64]))[lane] = v;
            }
        } else {
            int chunk_h2 = chunk_len >> 1;
            const half2* x2 = reinterpret_cast<const half2*>(X + k0);
            for (int idx = threadIdx.x; idx < chunk_h2; idx += WK * 32) {
                sh_x[idx] = x2[idx];
            }
        }
        __syncthreads();

        const int kt_base = k0 >> 4;
        const int chunk_kt = chunk_len >> 4;
        const int my_kt = (chunk_kt - warp + WK - 1) / WK;
        const size_t slice_stride = (size_t)ntiles * TILE_U32;
        const uint32_t* bp = B32 + ((size_t)(kt_base + warp) * ntiles + nt_base) * TILE_U32;

        const half2 hzero = __half2half2(__ushort_as_half(0));
        half2 hacc0[NT], hacc1[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            hacc0[t] = hzero;
            hacc1[t] = hzero;
        }

        auto ld_wide = [&](int step, uint32_t dst[NW]) {
            const uint32_t* tp = bp + (size_t)step * WK * slice_stride;
            if (aligned16) {
                if constexpr (bits == 4 && NT == 4) {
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
                    if constexpr (bits == 5) {
                        if (NT == 2 && w == 2) {
                            dst[w] = (lane < 16) ? es_ld_evict_first_u32(tp + 64 + lane, l2_pol) : 0u;
                        } else {
                            dst[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                        }
                    } else {
                        dst[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                    }
                }
            }
        };

        uint32_t pf[PF][NW];
        #pragma unroll
        for (int d = 0; d < PF; ++d) {
            if (d < my_kt) ld_wide(d, pf[d]);
        }

        for (int ib = 0; ib < my_kt; ib += PF) {
            #pragma unroll
            for (int d = 0; d < PF; ++d) {
                int i = ib + d;
                if (i >= my_kt) break;
                uint32_t cur[NW];
                #pragma unroll
                for (int w = 0; w < NW; ++w) cur[w] = pf[d][w];
                if (i + PF < my_kt) ld_wide(i + PF, pf[d]);

                int tk = warp + i * WK;
                half2 a0 = sh_x[tk * 8 + kl];
                half2 a1 = sh_x[tk * 8 + kl + 4];

                if constexpr (bits == 4) {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        half2 f0[2], f1[2];
                        es_dq_shfl<4, cb>(cur[t], lane, f0, f1);
                        hacc0[t] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[t]));
                        hacc1[t] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[t]));
                    }
                } else {
                    half2 f0[2], f1[2];
                    es_dq5_shfl<cb>(cur[0], cur[1], lane, f0, f1);
                    hacc0[0] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[0]));
                    hacc1[0] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[0]));

                    uint32_t s1a = __shfl_sync(0xffffffffu, cur[1], (lane + 8) & 31);
                    uint32_t s1b = __shfl_sync(0xffffffffu, cur[2], (lane + 8) & 31);
                    es_dq5_shfl<cb>((lane < 24) ? s1a : s1b, s1b, lane, f0, f1);
                    hacc0[1] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[1]));
                    hacc1[1] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[1]));

                    if constexpr (NT >= 4) {
                        uint32_t s2a = __shfl_sync(0xffffffffu, cur[2], (lane + 16) & 31);
                        uint32_t s2b = __shfl_sync(0xffffffffu, cur[3], (lane + 16) & 31);
                        es_dq5_shfl<cb>((lane < 16) ? s2a : s2b, s2b, lane, f0, f1);
                        hacc0[2] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[2]));
                        hacc1[2] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[2]));

                        uint32_t s3a = __shfl_sync(0xffffffffu, cur[3], (lane + 24) & 31);
                        uint32_t s3b = __shfl_sync(0xffffffffu, cur[4], (lane + 24) & 31);
                        es_dq5_shfl<cb>((lane < 8) ? s3a : s3b, s3b, lane, f0, f1);
                        hacc0[3] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], hacc0[3]));
                        hacc1[3] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], hacc1[3]));
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float2 fz0 = __half22float2(hacc0[t]);
                float2 fz1 = __half22float2(hacc1[t]);
                acc0[t] += fz0.x + fz0.y;
                acc1[t] += fz1.x + fz1.y;
                hacc0[t] = hzero;
                hacc1[t] = hzero;
            }
        }
        if (k0 + CHUNK_K < k_dim) __syncthreads();
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif

    const int col_in_tile = lane >> 2;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s0 = acc0[t], s1 = acc1[t];
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if (kl == 0) {
            sh_red[warp][t * 16 + col_in_tile] = s0;
            sh_red[warp][t * 16 + col_in_tile + 8] = s1;
        }
    }
    __syncthreads();

    constexpr int OUT_COLS = NT * 16;
    if ((int)threadIdx.x < OUT_COLS) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            sum += sh_red[w][threadIdx.x];
        }
        Y[(size_t)nt_base * 16 + threadIdx.x] = __float2half_rn(sum);
    }
}

// Finalize cross-CTA Split-K partials for es_gemv_exl3_had (rows == 1..8)
// with fused optional svh FWHT-128 in a single warp per 128 output columns.
template <int SPLIT_K>
__global__ __launch_bounds__(32)
void exl3_splitk_finalize_svh_kernel(
    const float* __restrict__ partials,
    const half* __restrict__ svh,
    half* __restrict__ Y,
    int32_t n_dim)
{
    const int lane = threadIdx.x & 31;
    const int n0 = (int)blockIdx.x * 128;
    const int row = (int)blockIdx.y;
    const int col4 = n0 + lane * 4;
    const float* row_partials = partials + (size_t)row * (size_t)SPLIT_K * (size_t)n_dim;
    half* Y_row = Y + (size_t)row * (size_t)n_dim;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    if (svh && n0 + 128 <= n_dim && lane < 16 && ((((uintptr_t)(svh + n0)) & 15u) == 0u)) {
        pf_tag = wide_pdl_prefetch_u4(reinterpret_cast<const uint32_t*>(svh + n0) + lane * 4, es_evict_first_policy());
    }
    cudaGridDependencySynchronize();
#endif

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (col4 < n_dim) {
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            float4 p = reinterpret_cast<const float4*>(row_partials + (size_t)sk * n_dim + n0)[lane];
            v0 += p.x;
            v1 += p.y;
            v2 += p.z;
            v3 += p.w;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (lane == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
    if (svh) {
        constexpr float r_scale = 0.088388347648f;
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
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
#endif
}

template <int bits, int cb, int MAX_ROWS>
__global__ __launch_bounds__(256, (MAX_ROWS <= 4) ? 2 : 1)
void exl3_gemv_fast_wide_mr_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ Y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    float* __restrict__ splitk_partials = nullptr,
    int32_t* __restrict__ splitk_done = nullptr)
{
    __shared__ half2 sh_x[MAX_ROWS][256];
    __shared__ float sh_red[8][128];
    __shared__ float sh_out[128];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits > 5) ? 8 : 1][(bits > 5) ? 64 : 1];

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

    const int nt_base = (int)blockIdx.x * 8;
    const int n0 = nt_base * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int ntiles = n_dim >> 4;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && nt_base + 8 <= ntiles && (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, es_evict_first_policy());
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    float acc0[MAX_ROWS][8], acc1[MAX_ROWS][8];
    exl3_wide_nt8_compute_mr<bits, cb, MAX_ROWS>(
        X, B32, suh, rows, k_dim, n_dim, nt_base, sh_x, &sh_tile[0][0], acc0, acc1, k_start, k_end);

    const bool use_splitk = (splitk_partials != nullptr);
    const int sk = use_splitk ? (int)blockIdx.y : 0;
    const int num_sk = use_splitk ? (int)gridDim.y : 1;
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r >= rows) break;
        exl3_wide_nt8_reduce_row(acc0[r], acc1[r], sh_red, sh_out);
        if ((threadIdx.x >> 5) == 0) {
            const int lane = threadIdx.x & 31;
            if (use_splitk) {
                const int c = lane * 4;
                reinterpret_cast<float4*>(
                    splitk_partials + ((size_t)sk * (size_t)rows + (size_t)r) * (size_t)n_dim + n0)[lane] =
                    make_float4(sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3]);
            } else {
                es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
                es_store_128_half_warp(Y + (size_t)r * n_dim + n0, outv, lane);
            }
        }
        if (r + 1 < rows) __syncthreads();
    }
    if (use_splitk && (threadIdx.x >> 5) == 0 && splitk_done != nullptr) {
        const int lane = threadIdx.x & 31;
        __threadfence_block();
        __syncwarp();
        int arrived = 0;
        if (lane == 0) {
            arrived = wide_atom_add_acq_rel_gpu(&splitk_done[blockIdx.x], 1);
        }
        const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == num_sk - 1);
        if (is_last) {
            #pragma unroll 1
            for (int r = 0; r < rows; ++r) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (int s = 0; s < num_sk; ++s) {
                    float4 part = __ldcg(
                        reinterpret_cast<const float4*>(
                            splitk_partials + ((size_t)s * (size_t)rows + (size_t)r) * (size_t)n_dim + n0) + lane);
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
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int MAX_ROWS>
static cudaError_t launch_exl3_fast_wide_mr_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_mr_kernel<bits, 0, MAX_ROWS>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_mr_kernel<bits, 1, MAX_ROWS>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_mr_kernel<bits, 2, MAX_ROWS>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits>
static cudaError_t launch_exl3_fast_wide_nt8_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_nt8_kernel<bits, 0>,
                grid, block, 0, stream, X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials, splitk_done);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_nt8_kernel<bits, 1>,
                grid, block, 0, stream, X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials, splitk_done);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_nt8_kernel<bits, 2>,
                grid, block, 0, stream, X, B32, suh, svh, Y, k_dim, n_dim, splitk_partials, splitk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits, int NT>
static cudaError_t launch_exl3_fast_wide_cb(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t k_dim, int32_t n_dim, int32_t cb)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_kernel<bits, 0, 8, NT>,
                grid, block, 0, stream, X, B32, suh, svh, Y, k_dim, n_dim);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_kernel<bits, 1, 8, NT>,
                grid, block, 0, stream, X, B32, suh, svh, Y, k_dim, n_dim);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_fast_wide_kernel<bits, 2, 8, NT>,
                grid, block, 0, stream, X, B32, suh, svh, Y, k_dim, n_dim);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits, int cb, bool HAS_SUH>
__global__ __launch_bounds__(128, HAS_SUH ? 3 : 4)
void exl3_gemv_mma_nt8_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ Y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    __shared__ Exl3MmaSmem sh;
    __shared__ int sh_last;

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

    const int nt_base = (int)blockIdx.x * 8;
    const int n0 = nt_base * 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        constexpr int TILE_U32 = 8 * bits;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int ntiles = n_dim >> 4;
        const int kt0 = (k_start >> 4) + warp;
        if (kt0 < (k_end >> 4) && nt_base + 8 <= ntiles && (((uintptr_t)B32) & 15u) == 0u) {
            const uint32_t* bp0 = B32 + ((size_t)kt0 * ntiles + nt_base) * TILE_U32;
            pf_tag = wide_pdl_prefetch_u4(bp0 + lane * 4, es_evict_first_policy());
        }
    }
    if (__builtin_expect(k_dim < 0 && pf_tag != 0u, 0)) {
        Y[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
    cudaGridDependencySynchronize();
#endif

    const half* suh_arg = HAS_SUH ? suh : nullptr;
    for (int m0 = 0, pass = 0; m0 < rows; m0 += 16, ++pass) {
        const int cur_rows = (rows - m0 < 16) ? (rows - m0) : 16;
        float acc[8][2][4];
        exl3_mma_nt8_compute<bits, cb>(
            X + (size_t)m0 * k_dim, B32, suh_arg, cur_rows, k_dim, n_dim, nt_base, sh, acc, k_start, k_end);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (m0 + 16 >= rows) {
            __syncthreads();
            if (threadIdx.x == 0) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
        }
#endif
        const size_t col_base = (size_t)n0;
        const int done_idx = pass * (int)gridDim.x + (int)blockIdx.x;
        exl3_mma_nt8_epilogue(
            acc, sh, sh_last, m0, cur_rows, rows, n0, svh,
            splitk_partials, splitk_done, done_idx, (size_t)n_dim, col_base,
            [&](int row, es_half4 outv, int lane) {
                es_store_128_half_warp(Y + (size_t)row * n_dim + n0, outv, lane);
            });
    }
}

template <int bits, int cb>
__device__ __forceinline__ void l1_mr_load_and_dq_tile(
    const uint32_t* __restrict__ tp,
    int lane,
    uint64_t l2_pol,
    half2 f0[2],
    half2 f1[2])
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
        if (i0 >= 48) i0 -= 48;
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
        // bits == 8: 64 u32s per tile, 2 u32s per lane
        uint32_t u1 = es_ld_evict_first_u32(tp + lane * 2, l2_pol);
        uint32_t u2 = es_ld_evict_first_u32(tp + lane * 2 + 1, l2_pol);
        uint32_t u0 = __shfl_sync(0xffffffffu, u2, (lane + 31) & 31);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        w7 = u2 & 0xffffu;
        ES_BFE16_IMM(w6, u2, 8); ES_BFE16_IMM(w5, u2, 16);
        ES_FSHF_IMM(w4, u2, u1, 24); w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        ES_BFE16_IMM(w2, u1, 8); ES_BFE16_IMM(w1, u1, 16);
        ES_FSHF_IMM(w0, u1, u0, 24); w0 &= 0xffffu;
        f0[0] = es_decode_3inst_2<cb>(w0, w1);
        f0[1] = es_decode_3inst_2<cb>(w2, w3);
        f1[0] = es_decode_3inst_2<cb>(w4, w5);
        f1[1] = es_decode_3inst_2<cb>(w6, w7);
    }
}

// Minimal-SMEM (512B), high-occupancy L1-cached multi-row (B=2..8) decode GEMV kernel.
// 128 threads (4 warps), 128 output cols/CTA (2 N-tiles per warp), zero SMEM for X/tiles/K-red.
template <int bits, int cb, int MAX_ROWS>
__global__ __launch_bounds__(128, (MAX_ROWS <= 4) ? 6 : 4)
void exl3_gemv_l1_mr_nt8_kernel(
    const half* __restrict__ X,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ svh,
    half* __restrict__ Y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    float* __restrict__ splitk_partials,
    int32_t* __restrict__ splitk_done)
{
    __shared__ float sh_out[128];

    constexpr int TILE_U32 = 8 * bits;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kl = lane & 3;
    const int col_in_tile = lane >> 2;
    const int nt_base = (int)blockIdx.x * 8;
    const int n0 = nt_base * 16;
    const int ntiles = n_dim >> 4;

    int32_t k_start = 0, k_end = k_dim;
    if (splitk_partials != nullptr) {
        const int sk = (int)blockIdx.y;
        const int num_sk = (int)gridDim.y;
        const int num_units = k_dim >> 6;
        const int u_per_sk = (num_units + num_sk - 1) / num_sk;
        k_start = (sk * u_per_sk) << 6;
        k_end = ((sk + 1) * u_per_sk) << 6;
        if (k_end > k_dim) k_end = k_dim;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif

    float acc0[MAX_ROWS][2];
    float acc1[MAX_ROWS][2];
    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        acc0[r][0] = 0.0f; acc0[r][1] = 0.0f;
        acc1[r][0] = 0.0f; acc1[r][1] = 0.0f;
    }

    const uint64_t l2_pol = es_evict_first_policy();
    const int kt_start = k_start >> 4;
    const int kt_end = k_end >> 4;
    const int my_nt = nt_base + warp * 2;

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const uint32_t* tp_base = B32 + ((size_t)kt * ntiles + my_nt) * TILE_U32;
        const size_t x_koff = (size_t)kt * 16;

        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            half2 f0[2], f1[2];
            l1_mr_load_and_dq_tile<bits, cb>(tp_base + (size_t)t * TILE_U32, lane, l2_pol, f0, f1);
            const float2 f0_0 = __half22float2(f0[0]);
            const float2 f0_1 = __half22float2(f0[1]);
            const float2 f1_0 = __half22float2(f1[0]);
            const float2 f1_1 = __half22float2(f1[1]);

            #pragma unroll
            for (int r = 0; r < MAX_ROWS; ++r) {
                if (r < rows) {
                    const half2* xp = reinterpret_cast<const half2*>(X + (size_t)r * k_dim + x_koff);
                    const float2 a0 = __half22float2(__ldg(xp + kl));
                    const float2 a1 = __half22float2(__ldg(xp + kl + 4));
                    acc0[r][t] = fmaf(a0.x, f0_0.x, fmaf(a0.y, f0_0.y, fmaf(a1.x, f0_1.x, fmaf(a1.y, f0_1.y, acc0[r][t]))));
                    acc1[r][t] = fmaf(a0.x, f1_0.x, fmaf(a0.y, f1_0.y, fmaf(a1.x, f1_1.x, fmaf(a1.y, f1_1.y, acc1[r][t]))));
                }
            }
        }
    }

    const bool use_splitk = (splitk_partials != nullptr);
    const int sk = use_splitk ? (int)blockIdx.y : 0;
    const int num_sk = use_splitk ? (int)gridDim.y : 1;

    #pragma unroll
    for (int r = 0; r < MAX_ROWS; ++r) {
        if (r >= rows) break;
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
                reinterpret_cast<float4*>(
                    splitk_partials + ((size_t)sk * (size_t)rows + (size_t)r) * (size_t)n_dim + n0)[lane] =
                    make_float4(sh_out[c + 0], sh_out[c + 1], sh_out[c + 2], sh_out[c + 3]);
            } else {
                es_half4 outv = exl3_wide_nt8_svh_warp0(sh_out, svh, n0, lane);
                es_store_128_half_warp(Y + (size_t)r * n_dim + n0, outv, lane);
            }
        }
        if (r + 1 < rows) __syncthreads();
    }

    if (use_splitk && warp == 0 && splitk_done != nullptr) {
        __threadfence();
        __syncwarp();
        int arrived = 0;
        if (lane == 0) {
            arrived = wide_atom_add_acq_rel_gpu(&splitk_done[blockIdx.x], 1);
        }
        const bool is_last = (__shfl_sync(0xffffffffu, arrived, 0) == num_sk - 1);
        if (is_last) {
            #pragma unroll 1
            for (int r = 0; r < rows; ++r) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (int s = 0; s < num_sk; ++s) {
                    float4 part = __ldcg(
                        reinterpret_cast<const float4*>(
                            splitk_partials + ((size_t)s * (size_t)rows + (size_t)r) * (size_t)n_dim + n0) + lane);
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
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int MAX_ROWS>
static cudaError_t launch_exl3_l1_mr_nt8_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_nt8_kernel<bits, 0, MAX_ROWS>,
                grid, block, 0, stream, X, B32, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_nt8_kernel<bits, 1, MAX_ROWS>,
                grid, block, 0, stream, X, B32, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_l1_mr_nt8_kernel<bits, 2, MAX_ROWS>,
                grid, block, 0, stream, X, B32, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits, bool HAS_SUH>
static cudaError_t launch_exl3_mma_nt8_suh(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    switch (cb) {
        case 0:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_kernel<bits, 0, HAS_SUH>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 1:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_kernel<bits, 1, HAS_SUH>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        case 2:
            return es_internal::launch_kernel_pdl(
                exl3_gemv_mma_nt8_kernel<bits, 2, HAS_SUH>,
                grid, block, 0, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, splitk_partials, splitk_done);
        default:
            return cudaErrorInvalidValue;
    }
}

template <int bits>
static cudaError_t launch_exl3_mma_nt8_inst(
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb,
    float* splitk_partials, int32_t* splitk_done)
{
    if (suh == nullptr) {
        return launch_exl3_mma_nt8_suh<bits, false>(
            grid, block, stream, X, B32, nullptr, svh, Y, rows, k_dim, n_dim, cb, splitk_partials, splitk_done);
    }
    return launch_exl3_mma_nt8_suh<bits, true>(
        grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, splitk_partials, splitk_done);
}

}  // namespace

namespace es_internal {

cudaError_t launch_exl3_fast_wide_cb(
    int32_t bits, int32_t nt,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t k_dim, int32_t n_dim, int32_t cb)
{
    if (nt == 8) {
        // Zero-atomic N-split wave-fill when svh == nullptr (no 128-col FWHT required).
        if (grid.y > 1 && svh == nullptr && (bits == 4 || bits == 5)) {
            if (grid.y >= 4) {
                dim3 nsplit_grid(grid.x * 4u, 1u, 1u);
                if (bits == 4) return ::launch_exl3_fast_wide_cb<4, 2>(nsplit_grid, block, stream, X, B32, suh, nullptr, Y, k_dim, n_dim, cb);
                return ::launch_exl3_fast_wide_cb<5, 2>(nsplit_grid, block, stream, X, B32, suh, nullptr, Y, k_dim, n_dim, cb);
            }
            dim3 nsplit_grid(grid.x * 2u, 1u, 1u);
            if (bits == 4) return ::launch_exl3_fast_wide_cb<4, 4>(nsplit_grid, block, stream, X, B32, suh, nullptr, Y, k_dim, n_dim, cb);
            return ::launch_exl3_fast_wide_cb<5, 4>(nsplit_grid, block, stream, X, B32, suh, nullptr, Y, k_dim, n_dim, cb);
        }
        float* sk_buf = nullptr;
        int32_t* sk_done = nullptr;
        if (grid.y > 1) {
            if (grid.x > (unsigned)WIDE_SPLITK_DONE_CAP ||
                (size_t)grid.y * (size_t)n_dim > WIDE_SPLITK_BUF_CAP ||
                cudaGetSymbolAddress((void**)&sk_buf, g_wide_splitk_buf) != cudaSuccess ||
                cudaGetSymbolAddress((void**)&sk_done, g_wide_splitk_done) != cudaSuccess ||
                !sk_buf || !sk_done) {
                grid.y = 1;
                sk_buf = nullptr;
                sk_done = nullptr;
            }
        }
        switch (bits) {
            case 3: return ::launch_exl3_fast_wide_nt8_inst<3>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb, sk_buf, sk_done);
            case 4: return ::launch_exl3_fast_wide_nt8_inst<4>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb, sk_buf, sk_done);
            case 5: return ::launch_exl3_fast_wide_nt8_inst<5>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb, sk_buf, sk_done);
            case 6: return ::launch_exl3_fast_wide_nt8_inst<6>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb, sk_buf, sk_done);
            case 8: return ::launch_exl3_fast_wide_nt8_inst<8>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb, sk_buf, sk_done);
            default: return cudaErrorInvalidValue;
        }
    }
    if (nt == 4) {
        switch (bits) {
            case 4: return ::launch_exl3_fast_wide_cb<4, 4>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb);
            case 5: return ::launch_exl3_fast_wide_cb<5, 4>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb);
            default: return cudaErrorInvalidValue;
        }
    }
    if (nt == 2) {
        switch (bits) {
            case 4: return ::launch_exl3_fast_wide_cb<4, 2>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb);
            case 5: return ::launch_exl3_fast_wide_cb<5, 2>(grid, block, stream, X, B32, suh, svh, Y, k_dim, n_dim, cb);
            default: return cudaErrorInvalidValue;
        }
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_exl3_fast_wide_mr_cb(
    int32_t bits, int32_t max_rows,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb)
{
    float* sk_buf = nullptr;
    int32_t* sk_done = nullptr;
    if (grid.y > 1) {
        if (grid.x > (unsigned)WIDE_SPLITK_DONE_CAP ||
            (size_t)grid.y * (size_t)rows * (size_t)n_dim > WIDE_SPLITK_BUF_CAP ||
            cudaGetSymbolAddress((void**)&sk_buf, g_wide_splitk_buf) != cudaSuccess ||
            cudaGetSymbolAddress((void**)&sk_done, g_wide_splitk_done) != cudaSuccess ||
            !sk_buf || !sk_done) {
            grid.y = 1;
            sk_buf = nullptr;
            sk_done = nullptr;
        }
    }
    if (max_rows <= 4) {
        switch (bits) {
            case 3: return ::launch_exl3_fast_wide_mr_inst<3, 4>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 4: return ::launch_exl3_fast_wide_mr_inst<4, 4>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 5: return ::launch_exl3_fast_wide_mr_inst<5, 4>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 6: return ::launch_exl3_fast_wide_mr_inst<6, 4>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 8: return ::launch_exl3_fast_wide_mr_inst<8, 4>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            default: return cudaErrorInvalidValue;
        }
    }
    switch (bits) {
        case 3: return ::launch_exl3_fast_wide_mr_inst<3, 8>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 4: return ::launch_exl3_fast_wide_mr_inst<4, 8>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 5: return ::launch_exl3_fast_wide_mr_inst<5, 8>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 6: return ::launch_exl3_fast_wide_mr_inst<6, 8>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 8: return ::launch_exl3_fast_wide_mr_inst<8, 8>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch_exl3_splitk_finalize_svh(
    dim3 grid, dim3 block, cudaStream_t stream,
    const float* partials, const half* svh, half* Y, int32_t n_dim)
{
    return launch_kernel_pdl(
        exl3_splitk_finalize_svh_kernel<EXL3_SPLITK_MAX>,
        grid, block, 0, stream, partials, svh, Y, n_dim);
}

cudaError_t launch_exl3_mma_had_cb(
    int32_t bits,
    dim3 grid, dim3 block, cudaStream_t stream,
    const half* X, const uint32_t* B32, const half* suh, const half* svh, half* Y,
    int32_t rows, int32_t k_dim, int32_t n_dim, int32_t cb)
{
    float* sk_buf = nullptr;
    int32_t* sk_done = nullptr;
    if (grid.y > 1) {
        const size_t num_passes = (size_t)((rows + 15) / 16);
        sk_buf = get_mma_splitk_buf();
        sk_done = get_mma_splitk_done();
        if (num_passes * (size_t)grid.x > (size_t)MMA_SPLITK_DONE_CAP ||
            (size_t)grid.y * (size_t)rows * (size_t)n_dim > MMA_SPLITK_BUF_CAP ||
            !sk_buf || !sk_done) {
            grid.y = 1;
            sk_buf = nullptr;
            sk_done = nullptr;
        }
    }
    if (rows >= 2 && rows <= 8 && suh == nullptr && n_dim < 2048) {
        if (rows <= 4) {
            switch (bits) {
                case 3: return ::launch_exl3_l1_mr_nt8_inst<3, 4>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
                case 4: return ::launch_exl3_l1_mr_nt8_inst<4, 4>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
                case 5: return ::launch_exl3_l1_mr_nt8_inst<5, 4>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
                case 6: return ::launch_exl3_l1_mr_nt8_inst<6, 4>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
                case 8: return ::launch_exl3_l1_mr_nt8_inst<8, 4>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
                default: return cudaErrorInvalidValue;
            }
        }
        switch (bits) {
            case 3: return ::launch_exl3_l1_mr_nt8_inst<3, 8>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 4: return ::launch_exl3_l1_mr_nt8_inst<4, 8>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 5: return ::launch_exl3_l1_mr_nt8_inst<5, 8>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 6: return ::launch_exl3_l1_mr_nt8_inst<6, 8>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            case 8: return ::launch_exl3_l1_mr_nt8_inst<8, 8>(grid, block, stream, X, B32, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
            default: return cudaErrorInvalidValue;
        }
    }
    switch (bits) {
        case 3: return ::launch_exl3_mma_nt8_inst<3>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 4: return ::launch_exl3_mma_nt8_inst<4>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 5: return ::launch_exl3_mma_nt8_inst<5>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 6: return ::launch_exl3_mma_nt8_inst<6>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        case 8: return ::launch_exl3_mma_nt8_inst<8>(grid, block, stream, X, B32, suh, svh, Y, rows, k_dim, n_dim, cb, sk_buf, sk_done);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace es_internal
