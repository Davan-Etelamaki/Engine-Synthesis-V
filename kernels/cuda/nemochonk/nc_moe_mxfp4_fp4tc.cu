// Native sm_120a block-scale FP4 Tensor Core prefill kernels (W1, W2) for NemoChonk MXFP4 MoE.
// Uses mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0
// with 4-term exact residual E2M1 activation decomposition (error <= 3.25e-4 * amax_32, weight-exact).
// Non-sm_120a targets (sm_89 / sm_87) automatically fall back to lossless FP16 WMMA/MMA kernels.
#include "es_kernels/nemochonk.h"
#include "nc_moe_mxfp4_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using namespace es_nc_mxfp4;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
constexpr int kFp4Terms = 4;
#endif

template <int M_TILE, int N_TILE>
struct Fp4TcCfg {
    static_assert(M_TILE == 64 || M_TILE == 128, "M_TILE must be 64 or 128");
    static_assert(N_TILE == 64 || N_TILE == 128, "N_TILE must be 64 or 128");
    static constexpr int kWarpM = (M_TILE == 64) ? 2 : 4;
    static constexpr int kWarpN = (M_TILE == 128 && N_TILE == 64) ? 2 : 4;
    static constexpr int kThreads = kWarpM * kWarpN * 32;
    static constexpr int kMinCtas = (kThreads == 256) ? 2 : 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    static constexpr int kWarpCols = N_TILE / kWarpN;
    static constexpr int kNIters = kWarpCols / 8;
    static constexpr int kStages = (M_TILE == 64) ? 3 : 2;
    static constexpr int kAPasses = (M_TILE * 8) / kThreads;
#endif
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)

__device__ __forceinline__ uint8_t fp4_pack_and_deq_pair(
    float v0, float v1, float inv_s, float s, float& d0, float& d1)
{
    uint16_t b16 = 0u;
    uint32_t h2_bits = 0u;
    asm("{ .reg .b8 q; "
        "cvt.rn.satfinite.e2m1x2.f32 q, %3, %2; "
        "mov.b16 %0, {q, 0}; "
        "cvt.rn.f16x2.e2m1x2 %1, q; }"
        : "=h"(b16), "=r"(h2_bits)
        : "f"(v0 * inv_s), "f"(v1 * inv_s));
    const float2 df = __half22float2(*reinterpret_cast<const half2*>(&h2_bits));
    d0 = df.x * s;
    d1 = df.y * s;
    return static_cast<uint8_t>(b16 & 0xFFu);
}

// 4 consecutive lanes cooperatively quantize one 32-element group of FP16 activations
// into kFp4Terms residual E2M1 planes + UE8M0 scales.
template <int M_TILE>
__device__ __forceinline__ void quant_a_group_mxf4(
    uint8_t sh_a[][kFp4Terms][M_TILE][32],
    uint8_t sh_sfa[][kFp4Terms][M_TILE][2],
    int st,
    int im,
    int g_loc,
    int q_lane,
    const half* src,
    bool valid,
    bool aligned16)
{
    float v[8];
    int non_finite = 0;
    if (valid) {
        if (aligned16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(src);
            const half2* h2 = reinterpret_cast<const half2*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f2 = __half22float2(h2[i]);
                v[i * 2 + 0] = f2.x;
                v[i * 2 + 1] = f2.y;
                if (!isfinite(f2.x) || !isfinite(f2.y)) non_finite = 1;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float f = __half2float(src[i]);
                v[i] = f;
                if (!isfinite(f)) non_finite = 1;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0f;
    }

    // Quarter-warp mask: all 4 lanes sharing (im, g_loc) execute in lockstep,
    // even when tile_m is not a multiple of 4 or another group in the warp is non-finite.
    const unsigned qmask = 0xFu << ((threadIdx.x & 31) & ~3);
    non_finite |= __shfl_xor_sync(qmask, non_finite, 1);
    non_finite |= __shfl_xor_sync(qmask, non_finite, 2);
    if (!valid || non_finite) {
        #pragma unroll
        for (int p = 0; p < kFp4Terms; ++p) {
            *reinterpret_cast<uint32_t*>(&sh_a[st][p][im][g_loc * 16 + q_lane * 4]) = 0u;
            if (q_lane == 0) sh_sfa[st][p][im][g_loc] = 0u;
        }
        return;
    }

    #pragma unroll
    for (int p = 0; p < kFp4Terms; ++p) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));

        const uint8_t sf = nc_mxfp4_ue8m0_for_e2m1(amax);
        uint32_t packed = 0u;
        if (sf != 0u) {
            const float inv_s = nc_mxfp4_ue8m0_inv_f32(sf);
            const float s = nc_ue8m0_to_f32(sf);
            uint8_t qb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float d0 = 0.0f, d1 = 0.0f;
                qb[i] = fp4_pack_and_deq_pair(v[i * 2], v[i * 2 + 1], inv_s, s, d0, d1);
                if constexpr (kFp4Terms > 1) {
                    if (p + 1 < kFp4Terms) {
                        v[i * 2] -= d0;
                        v[i * 2 + 1] -= d1;
                    }
                }
            }
            packed = static_cast<uint32_t>(qb[0]) |
                     (static_cast<uint32_t>(qb[1]) << 8) |
                     (static_cast<uint32_t>(qb[2]) << 16) |
                     (static_cast<uint32_t>(qb[3]) << 24);
        }
        *reinterpret_cast<uint32_t*>(&sh_a[st][p][im][g_loc * 16 + q_lane * 4]) = packed;
        if (q_lane == 0) sh_sfa[st][p][im][g_loc] = sf;
    }
}

template <int M_TILE, int N_TILE, int K_NI>
__device__ __forceinline__ void compute_fp4tc_stage(
    const uint8_t sh_a[][kFp4Terms][M_TILE][32],
    const uint8_t sh_sfa[][kFp4Terms][M_TILE][2],
    const uint8_t sh_b[][2][N_TILE][16],
    const uint8_t sh_sfb[][2][N_TILE],
    int st,
    int warp_m,
    int warp_n,
    int tile_m,
    int g_lane,
    int t_lane,
    float c[2][K_NI][4])
{
    const int wm_base = warp_m * 32;
    if (wm_base >= tile_m) return;
    const bool m16_only = (wm_base + 16 >= tile_m);
    constexpr int kWarpCols = K_NI * 8;

    const int rm0 = wm_base + g_lane;
    const int rm1 = rm0 + 8;
    const int rm2 = wm_base + 16 + g_lane;
    const int rm3 = rm2 + 8;
    const int k_off0 = t_lane * 4;
    const int k_off1 = 16 + t_lane * 4;

    uint32_t b0[K_NI], b1[K_NI], sfb[K_NI];
    #pragma unroll
    for (int ni = 0; ni < K_NI; ++ni) {
        const int rn = warp_n * kWarpCols + ni * 8 + g_lane;
        b0[ni] = *reinterpret_cast<const uint32_t*>(&sh_b[st][0][rn][k_off0]);
        b1[ni] = *reinterpret_cast<const uint32_t*>(&sh_b[st][1][rn][k_off0]);
        sfb[ni] = (t_lane == 0)
            ? (static_cast<uint32_t>(sh_sfb[st][0][rn]) | (static_cast<uint32_t>(sh_sfb[st][1][rn]) << 8))
            : 0u;
    }

    #pragma unroll
    for (int p = 0; p < kFp4Terms; ++p) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[st][p][rm0][k_off0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[st][p][rm1][k_off0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[st][p][rm0][k_off1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[st][p][rm1][k_off1]);
        uint32_t sfa0 = 0u;
        if (t_lane == 0)      sfa0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh_sfa[st][p][rm0][0]));
        else if (t_lane == 1) sfa0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh_sfa[st][p][rm1][0]));

        #pragma unroll
        for (int ni = 0; ni < K_NI; ++ni) {
            asm volatile(
                "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(c[0][ni][0]), "+f"(c[0][ni][1]), "+f"(c[0][ni][2]), "+f"(c[0][ni][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0[ni]), "r"(b1[ni]), "r"(sfa0), "r"(sfb[ni]));
        }

        if (!m16_only) {
            const uint32_t a4 = *reinterpret_cast<const uint32_t*>(&sh_a[st][p][rm2][k_off0]);
            const uint32_t a5 = *reinterpret_cast<const uint32_t*>(&sh_a[st][p][rm3][k_off0]);
            const uint32_t a6 = *reinterpret_cast<const uint32_t*>(&sh_a[st][p][rm2][k_off1]);
            const uint32_t a7 = *reinterpret_cast<const uint32_t*>(&sh_a[st][p][rm3][k_off1]);
            uint32_t sfa1 = 0u;
            if (t_lane == 0)      sfa1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh_sfa[st][p][rm2][0]));
            else if (t_lane == 1) sfa1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sh_sfa[st][p][rm3][0]));

            #pragma unroll
            for (int ni = 0; ni < K_NI; ++ni) {
                asm volatile(
                    "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(c[1][ni][0]), "+f"(c[1][ni][1]), "+f"(c[1][ni][2]), "+f"(c[1][ni][3])
                    : "r"(a4), "r"(a5), "r"(a6), "r"(a7),
                      "r"(b0[ni]), "r"(b1[ni]), "r"(sfa1), "r"(sfb[ni]));
            }
        }
    }
}

#endif  // __CUDA_ARCH__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__

template <bool SORTED_ACT, int M_TILE>
__global__ void __launch_bounds__(Fp4TcCfg<M_TILE, 64>::kThreads, Fp4TcCfg<M_TILE, 64>::kMinCtas)
nc_moe_mxfp4_w1_fp4tc_kernel(
    const half* __restrict__ latent_in_f16,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_rk,
    const int32_t* __restrict__ wl_eid,
    const int32_t* __restrict__ wl_tbase,
    const int32_t* __restrict__ wl_total,
    void* const* __restrict__ w1_w_ptrs,
    void* const* __restrict__ w1_sc_ptrs,
    half* __restrict__ out_act_f16,
    int32_t top_k,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale,
    float inv_clamp_scale,
    int32_t swap_grid)
{
    using Cfg = Fp4TcCfg<M_TILE, 64>;
    const int wl_idx = swap_grid ? (int)blockIdx.y : (int)blockIdx.x;
    if (wl_idx >= *wl_total) return;

    const int eid = wl_eid[wl_idx];
    const int t_base = wl_tbase[wl_idx];
    const int start = offsets[eid];
    const int end = offsets[eid + 1];
    const int count = end - start;
    const int tile_m = (count - t_base < M_TILE) ? (count - t_base) : M_TILE;
    if (tile_m <= 0) return;

    const int n_base = (swap_grid ? (int)blockIdx.x : (int)blockIdx.y) * 64;
    if (n_base >= moe_inter) return;

    const uint8_t* w_base = static_cast<const uint8_t*>(w1_w_ptrs[eid]);
    const uint8_t* sc_base = static_cast<const uint8_t*>(w1_sc_ptrs[eid]);
    if (!w_base || !sc_base) {
        for (int idx = threadIdx.x; idx < tile_m * 64; idx += Cfg::kThreads) {
            const int m = idx >> 6;
            const int n = n_base + (idx & 63);
            if (n < moe_inter) {
                const int64_t out_row = SORTED_ACT
                    ? (int64_t)(start + t_base + m)
                    : (int64_t)sorted_rk[start + t_base + m];
                out_act_f16[out_row * moe_inter + n] = __float2half_rn(0.0f);
            }
        }
        return;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    __shared__ alignas(16) uint8_t sh_a[Cfg::kStages][kFp4Terms][M_TILE][32];
    __shared__ alignas(16) uint8_t sh_sfa[Cfg::kStages][kFp4Terms][M_TILE][2];
    __shared__ alignas(16) uint8_t sh_b[Cfg::kStages][2][64][16];
    __shared__ alignas(16) uint8_t sh_sfb[Cfg::kStages][2][64];
#endif
    __shared__ int32_t sh_rk[M_TILE];
    __shared__ int32_t sh_r[M_TILE];

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    // Portable fallback when compiled without sm_120a (e.g., plain sm_120).
    // sm_89 / sm_87 host dispatch routes directly to launch_w1_wmma_tile instead.
    const int num_groups = latent_dim >> 5;
    for (int idx = threadIdx.x; idx < tile_m * 64; idx += Cfg::kThreads) {
        const int m = idx >> 6;
        const int n_loc = idx & 63;
        const int n = n_base + n_loc;
        if (n >= moe_inter) continue;
        const int rk = sorted_rk[start + t_base + m];
        const int r = rk / top_k;
        const uint4* w_row = reinterpret_cast<const uint4*>(w_base + (int64_t)n * (latent_dim >> 1));
        const uint8_t* sc_row = sc_base + (int64_t)n * num_groups;
        const uint4* x_row = reinterpret_cast<const uint4*>(latent_in_f16 + (int64_t)r * latent_dim);
        float acc = 0.0f;
        for (int g = 0; g < num_groups; ++g) {
            acc += nc_mxfp4_dot32_packed(w_row[g], sc_row[g], x_row + g * 4);
        }
        const int64_t out_row = SORTED_ACT ? (int64_t)(start + t_base + m) : (int64_t)rk;
        out_act_f16[out_row * moe_inter + n] =
            __float2half_rn(nc_mxfp4_relu_tanh2(acc, clamp_scale, inv_clamp_scale));
    }
    (void)sh_rk;
    (void)sh_r;
#else
    for (int i = threadIdx.x; i < M_TILE; i += Cfg::kThreads) {
        if (i < tile_m) {
            const int rk = sorted_rk[start + t_base + i];
            sh_rk[i] = rk;
            sh_r[i] = rk / top_k;
        } else {
            sh_rk[i] = 0;
            sh_r[i] = 0;
        }
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;
    const int warp_m = warp_id / Cfg::kWarpN;
    const int warp_n = warp_id % Cfg::kWarpN;
    const int num_groups = latent_dim >> 5;
    const int64_t x_row_stride = (int64_t)(num_groups << 5);
    const int a_k_u4 = threadIdx.x & 7;
    const int a_g_loc = a_k_u4 >> 2;
    const int a_q_lane = a_k_u4 & 3;

    const bool has_w_load = (threadIdx.x < 128);
    const int w_n_loc = has_w_load ? (threadIdx.x >> 1) : 0;
    const int w_g_loc = threadIdx.x & 1;
    const int w_n = n_base + w_n_loc;
    const uint4* w_lane_u4 = (has_w_load && w_n < moe_inter)
        ? reinterpret_cast<const uint4*>(w_base + (int64_t)w_n * (latent_dim >> 1))
        : nullptr;
    const uint8_t* sc_lane = (has_w_load && w_n < moe_inter)
        ? (sc_base + (int64_t)w_n * num_groups)
        : nullptr;
    const uint4* w_safe_ptr = reinterpret_cast<const uint4*>(w_base);
    const bool aligned16 = ((((uintptr_t)latent_in_f16 | (uintptr_t)w_base) & 15u) == 0u);
    const bool a_aligned16 = (((uintptr_t)latent_in_f16 & 15u) == 0u);

    float c[2][Cfg::kNIters][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < Cfg::kNIters; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_b = [&](int st, int g_base) {
        if (!has_w_load) return;
        const int g = g_base + w_g_loc;
        const bool bv = (w_lane_u4 != nullptr) && (g < num_groups);
        if (aligned16) {
            const uint64_t w_policy = nc_mxfp4_l2_evict_first_policy();
            nc_mxfp4_cp_async_16_z_evict(
                nc_mxfp4_cvta_smem(&sh_b[st][w_g_loc][w_n_loc][0]),
                bv ? (const void*)&w_lane_u4[g] : (const void*)w_safe_ptr,
                bv ? 16 : 0, w_policy);
        } else {
            const uint8_t* wb = bv ? (w_base + (int64_t)w_n * (latent_dim >> 1) + (g << 4)) : nullptr;
            #pragma unroll
            for (int e = 0; e < 16; ++e) sh_b[st][w_g_loc][w_n_loc][e] = bv ? wb[e] : 0u;
        }
    };
    auto stage_a = [&](int st, int g_base) {
        const int k_base = g_base << 5;
        const bool k_ok = (g_base + a_g_loc) < num_groups;
        #pragma unroll
        for (int pass = 0; pass < Cfg::kAPasses; ++pass) {
            const int im = (pass * Cfg::kThreads + (int)threadIdx.x) >> 3;
            const bool valid = (im < tile_m) && k_ok;
            const half* src = latent_in_f16 + (int64_t)sh_r[im] * x_row_stride + k_base + (a_k_u4 << 3);
            quant_a_group_mxf4<M_TILE>(sh_a, sh_sfa, st, im, a_g_loc, a_q_lane, src, valid, a_aligned16);
        }
    };

    const int num_tiles = (num_groups + 1) >> 1;
    if (num_tiles > 0) {
        if constexpr (Cfg::kStages == 3) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s < num_tiles) {
                    const int gb = s << 1;
                    const int g_s = gb + w_g_loc;
                    const uint8_t sc = (w_lane_u4 != nullptr && g_s < num_groups)
                        ? nc_mxfp4_ld_evict_first_u8(&sc_lane[g_s]) : 0u;
                    issue_b(s, gb);
                    if (aligned16) nc_mxfp4_cp_async_commit();
                    if (has_w_load) sh_sfb[s][w_g_loc][w_n_loc] = sc;
                    stage_a(s, gb);
                }
            }
            if (aligned16) {
                if (num_tiles > 1) nc_mxfp4_cp_async_wait<1>();
                else nc_mxfp4_cp_async_wait<0>();
            }
            __syncthreads();

            int cur = 0;
            int nxt = 2;
            for (int t = 0; t < num_tiles; ++t) {
                const int nxt_t = t + 2;
                uint8_t sc_nxt = 0u;
                if (nxt_t < num_tiles) {
                    const int gb_nxt = nxt_t << 1;
                    const int g_nxt = gb_nxt + w_g_loc;
                    if (w_lane_u4 != nullptr && g_nxt < num_groups) {
                        sc_nxt = nc_mxfp4_ld_evict_first_u8(&sc_lane[g_nxt]);
                    }
                    issue_b(nxt, gb_nxt);
                    if (aligned16) nc_mxfp4_cp_async_commit();
                }
                compute_fp4tc_stage<M_TILE, 64, Cfg::kNIters>(
                    sh_a, sh_sfa, sh_b, sh_sfb, cur, warp_m, warp_n, tile_m, g_lane, t_lane, c);
                if (nxt_t < num_tiles) {
                    if (has_w_load) sh_sfb[nxt][w_g_loc][w_n_loc] = sc_nxt;
                    stage_a(nxt, nxt_t << 1);
                }
                if (t + 1 < num_tiles) {
                    if (aligned16) {
                        if (nxt_t < num_tiles) nc_mxfp4_cp_async_wait<1>();
                        else nc_mxfp4_cp_async_wait<0>();
                    }
                    __syncthreads();
                }
                if (++cur == 3) cur = 0;
                if (++nxt == 3) nxt = 0;
            }
        } else {
            {
                const uint8_t sc = (w_lane_u4 != nullptr && w_g_loc < num_groups)
                    ? nc_mxfp4_ld_evict_first_u8(&sc_lane[w_g_loc]) : 0u;
                issue_b(0, 0);
                if (aligned16) nc_mxfp4_cp_async_commit();
                if (has_w_load) sh_sfb[0][w_g_loc][w_n_loc] = sc;
                stage_a(0, 0);
                if (aligned16) nc_mxfp4_cp_async_wait<0>();
                __syncthreads();
            }
            for (int t = 0; t < num_tiles; ++t) {
                const int cur = t & 1;
                const int nxt = cur ^ 1;
                const int nxt_t = t + 1;
                uint8_t sc_nxt = 0u;
                if (nxt_t < num_tiles) {
                    const int gb_nxt = nxt_t << 1;
                    const int g_nxt = gb_nxt + w_g_loc;
                    if (w_lane_u4 != nullptr && g_nxt < num_groups) {
                        sc_nxt = nc_mxfp4_ld_evict_first_u8(&sc_lane[g_nxt]);
                    }
                    issue_b(nxt, gb_nxt);
                    if (aligned16) nc_mxfp4_cp_async_commit();
                }
                compute_fp4tc_stage<M_TILE, 64, Cfg::kNIters>(
                    sh_a, sh_sfa, sh_b, sh_sfb, cur, warp_m, warp_n, tile_m, g_lane, t_lane, c);
                if (nxt_t < num_tiles) {
                    if (has_w_load) sh_sfb[nxt][w_g_loc][w_n_loc] = sc_nxt;
                    stage_a(nxt, nxt_t << 1);
                    if (aligned16) nc_mxfp4_cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }
    }

    const int rm0 = warp_m * 32 + g_lane;
    const int rm1 = rm0 + 8;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = mi * 16 + rm0;
        const int gm1 = mi * 16 + rm1;
        #pragma unroll
        for (int ni = 0; ni < Cfg::kNIters; ++ni) {
            const int gn0 = n_base + warp_n * Cfg::kWarpCols + ni * 8 + t_lane * 2;
            const int gn1 = gn0 + 1;
            if (gm0 < tile_m) {
                const int64_t row_off = (SORTED_ACT ? (int64_t)(start + t_base + gm0) : (int64_t)sh_rk[gm0]) * moe_inter;
                if (gn1 < moe_inter) {
                    const float y0 = nc_mxfp4_relu_tanh2(c[mi][ni][0], clamp_scale, inv_clamp_scale);
                    const float y1 = nc_mxfp4_relu_tanh2(c[mi][ni][1], clamp_scale, inv_clamp_scale);
                    *reinterpret_cast<half2*>(&out_act_f16[row_off + gn0]) = __floats2half2_rn(y0, y1);
                } else if (gn0 < moe_inter) {
                    out_act_f16[row_off + gn0] = __float2half_rn(
                        nc_mxfp4_relu_tanh2(c[mi][ni][0], clamp_scale, inv_clamp_scale));
                }
            }
            if (gm1 < tile_m) {
                const int64_t row_off = (SORTED_ACT ? (int64_t)(start + t_base + gm1) : (int64_t)sh_rk[gm1]) * moe_inter;
                if (gn1 < moe_inter) {
                    const float y0 = nc_mxfp4_relu_tanh2(c[mi][ni][2], clamp_scale, inv_clamp_scale);
                    const float y1 = nc_mxfp4_relu_tanh2(c[mi][ni][3], clamp_scale, inv_clamp_scale);
                    *reinterpret_cast<half2*>(&out_act_f16[row_off + gn0]) = __floats2half2_rn(y0, y1);
                } else if (gn0 < moe_inter) {
                    out_act_f16[row_off + gn0] = __float2half_rn(
                        nc_mxfp4_relu_tanh2(c[mi][ni][2], clamp_scale, inv_clamp_scale));
                }
            }
        }
    }
#endif
}

template <bool SORTED_ACT, int M_TILE, int N_TILE, bool DET_PARTIALS>
__global__ void __launch_bounds__(Fp4TcCfg<M_TILE, N_TILE>::kThreads, Fp4TcCfg<M_TILE, N_TILE>::kMinCtas)
nc_moe_mxfp4_w2_fp4tc_kernel(
    const half* __restrict__ act_in_f16,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_rk,
    const int32_t* __restrict__ wl_eid,
    const int32_t* __restrict__ wl_tbase,
    const int32_t* __restrict__ wl_total,
    const float* __restrict__ moe_weights,
    void* const* __restrict__ w2_w_ptrs,
    void* const* __restrict__ w2_sc_ptrs,
    float* __restrict__ out_sum_f32,
    int32_t top_k,
    int32_t moe_inter,
    int32_t latent_dim,
    int32_t split_k,
    int32_t swap_grid)
{
    using Cfg = Fp4TcCfg<M_TILE, N_TILE>;
    const int wl_idx = swap_grid ? (int)blockIdx.y : (int)blockIdx.x;
    if (wl_idx >= *wl_total) return;

    const int eid = wl_eid[wl_idx];
    const int t_base = wl_tbase[wl_idx];
    const int start = offsets[eid];
    const int end = offsets[eid + 1];
    const int count = end - start;
    const int tile_m = (count - t_base < M_TILE) ? (count - t_base) : M_TILE;
    if (tile_m <= 0) return;

    const int n_base = (swap_grid ? (int)blockIdx.x : (int)blockIdx.y) * N_TILE;
    if (n_base >= latent_dim) return;

    const int64_t split_z = (int64_t)blockIdx.z;
    const uint8_t* w_base = static_cast<const uint8_t*>(w2_w_ptrs[eid]);
    const uint8_t* sc_base = static_cast<const uint8_t*>(w2_sc_ptrs[eid]);
    const int num_groups = moe_inter >> 5;
    const int groups_per_split = (num_groups + split_k - 1) / split_k;
    const int g_start = (int)blockIdx.z * groups_per_split;
    if (!w_base || !sc_base || g_start >= num_groups) {
        if constexpr (DET_PARTIALS) {
            for (int idx = threadIdx.x; idx < tile_m * N_TILE; idx += Cfg::kThreads) {
                const int m = idx / N_TILE;
                const int n = n_base + (idx & (N_TILE - 1));
                if (n < latent_dim) {
                    const int64_t rk = (int64_t)sorted_rk[start + t_base + m];
                    atomicExch(&out_sum_f32[(rk * split_k + split_z) * latent_dim + n], 0.0f);
                }
            }
        }
        return;
    }
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    __shared__ alignas(16) uint8_t sh_a[Cfg::kStages][kFp4Terms][M_TILE][32];
    __shared__ alignas(16) uint8_t sh_sfa[Cfg::kStages][kFp4Terms][M_TILE][2];
    __shared__ alignas(16) uint8_t sh_b[Cfg::kStages][2][N_TILE][16];
    __shared__ alignas(16) uint8_t sh_sfb[Cfg::kStages][2][N_TILE];
#endif
    __shared__ int32_t sh_rk[M_TILE];
    __shared__ int32_t sh_r[M_TILE];
    __shared__ float sh_wt[M_TILE];

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    // Portable fallback when compiled without sm_120a (e.g., plain sm_120).
    // sm_89 / sm_87 host dispatch routes directly to launch_w2_wmma_tile instead.
    for (int idx = threadIdx.x; idx < tile_m * N_TILE; idx += Cfg::kThreads) {
        const int m = idx / N_TILE;
        const int n_loc = idx & (N_TILE - 1);
        const int n = n_base + n_loc;
        if (n >= latent_dim) continue;
        const int rk = sorted_rk[start + t_base + m];
        const float wt = moe_weights[rk];
        float acc = 0.0f;
        if (wt != 0.0f) {
            const int64_t in_row = SORTED_ACT ? (int64_t)(start + t_base + m) : (int64_t)rk;
            const uint4* w_row = reinterpret_cast<const uint4*>(w_base + (int64_t)n * (moe_inter >> 1));
            const uint8_t* sc_row = sc_base + (int64_t)n * num_groups;
            const uint4* x_row = reinterpret_cast<const uint4*>(act_in_f16 + in_row * moe_inter);
            for (int g = g_start; g < g_end; ++g) {
                acc += nc_mxfp4_dot32_packed(w_row[g], sc_row[g], x_row + g * 4);
            }
            acc *= wt;
        }
        if constexpr (DET_PARTIALS) {
            atomicExch(&out_sum_f32[((int64_t)rk * split_k + split_z) * latent_dim + n], acc);
        } else if (acc != 0.0f) {
            atomicAdd(&out_sum_f32[(int64_t)(rk / top_k) * latent_dim + n], acc);
        }
    }
    (void)sh_rk;
    (void)sh_r;
    (void)sh_wt;
#else
    for (int i = threadIdx.x; i < M_TILE; i += Cfg::kThreads) {
        if (i < tile_m) {
            const int rk = sorted_rk[start + t_base + i];
            sh_rk[i] = rk;
            sh_r[i] = rk / top_k;
            sh_wt[i] = moe_weights[rk];
        } else {
            sh_rk[i] = 0;
            sh_r[i] = 0;
            sh_wt[i] = 0.0f;
        }
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;
    const int warp_m = warp_id / Cfg::kWarpN;
    const int warp_n = warp_id % Cfg::kWarpN;
    const int a_k_u4 = threadIdx.x & 7;
    const int a_g_loc = a_k_u4 >> 2;
    const int a_q_lane = a_k_u4 & 3;

    const bool has_w_load = (threadIdx.x < (N_TILE * 2));
    const int w_n_loc = has_w_load ? (threadIdx.x >> 1) : 0;
    const int w_g_loc = threadIdx.x & 1;
    const int w_n = n_base + w_n_loc;
    const uint4* w_lane_u4 = (has_w_load && w_n < latent_dim)
        ? reinterpret_cast<const uint4*>(w_base + (int64_t)w_n * (moe_inter >> 1))
        : nullptr;
    const uint8_t* sc_lane = (has_w_load && w_n < latent_dim)
        ? (sc_base + (int64_t)w_n * num_groups)
        : nullptr;
    const uint4* w_safe_ptr = reinterpret_cast<const uint4*>(w_base);
    const bool aligned16 = ((((uintptr_t)act_in_f16 | (uintptr_t)w_base) & 15u) == 0u);
    const bool a_aligned16 = (((uintptr_t)act_in_f16 & 15u) == 0u);

    float c[2][Cfg::kNIters][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < Cfg::kNIters; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_b = [&](int st, int g_base) {
        if (!has_w_load) return;
        const int g = g_base + w_g_loc;
        const bool bv = (w_lane_u4 != nullptr) && (g < g_end);
        if (aligned16) {
            const uint64_t w_policy = nc_mxfp4_l2_evict_first_policy();
            nc_mxfp4_cp_async_16_z_evict(
                nc_mxfp4_cvta_smem(&sh_b[st][w_g_loc][w_n_loc][0]),
                bv ? (const void*)&w_lane_u4[g] : (const void*)w_safe_ptr,
                bv ? 16 : 0, w_policy);
        } else {
            const uint8_t* wb = bv ? (w_base + (int64_t)w_n * (moe_inter >> 1) + (g << 4)) : nullptr;
            #pragma unroll
            for (int e = 0; e < 16; ++e) sh_b[st][w_g_loc][w_n_loc][e] = bv ? wb[e] : 0u;
        }
    };
    auto stage_a = [&](int st, int g_base) {
        const int k_base = g_base << 5;
        const bool k_ok = (g_base + a_g_loc) < g_end;
        #pragma unroll
        for (int pass = 0; pass < Cfg::kAPasses; ++pass) {
            const int im = (pass * Cfg::kThreads + (int)threadIdx.x) >> 3;
            const bool valid = (im < tile_m) && k_ok;
            const int64_t in_row = SORTED_ACT ? (int64_t)(start + t_base + im) : (int64_t)sh_rk[im];
            const half* src = act_in_f16 + in_row * moe_inter + k_base + (a_k_u4 << 3);
            quant_a_group_mxf4<M_TILE>(sh_a, sh_sfa, st, im, a_g_loc, a_q_lane, src, valid, a_aligned16);
        }
    };

    const int num_tiles = (g_end - g_start + 1) >> 1;
    if (num_tiles > 0) {
        if constexpr (Cfg::kStages == 3) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s < num_tiles) {
                    const int gb = g_start + (s << 1);
                    const int g_s = gb + w_g_loc;
                    const uint8_t sc = (w_lane_u4 != nullptr && g_s < g_end)
                        ? nc_mxfp4_ld_evict_first_u8(&sc_lane[g_s]) : 0u;
                    issue_b(s, gb);
                    if (aligned16) nc_mxfp4_cp_async_commit();
                    if (has_w_load) sh_sfb[s][w_g_loc][w_n_loc] = sc;
                    stage_a(s, gb);
                }
            }
            if (aligned16) {
                if (num_tiles > 1) nc_mxfp4_cp_async_wait<1>();
                else nc_mxfp4_cp_async_wait<0>();
            }
            __syncthreads();

            int cur = 0;
            int nxt = 2;
            for (int t = 0; t < num_tiles; ++t) {
                const int nxt_t = t + 2;
                uint8_t sc_nxt = 0u;
                if (nxt_t < num_tiles) {
                    const int gb_nxt = g_start + (nxt_t << 1);
                    const int g_nxt = gb_nxt + w_g_loc;
                    if (w_lane_u4 != nullptr && g_nxt < g_end) {
                        sc_nxt = nc_mxfp4_ld_evict_first_u8(&sc_lane[g_nxt]);
                    }
                    issue_b(nxt, gb_nxt);
                    if (aligned16) nc_mxfp4_cp_async_commit();
                }
                compute_fp4tc_stage<M_TILE, N_TILE, Cfg::kNIters>(
                    sh_a, sh_sfa, sh_b, sh_sfb, cur, warp_m, warp_n, tile_m, g_lane, t_lane, c);
                if (nxt_t < num_tiles) {
                    if (has_w_load) sh_sfb[nxt][w_g_loc][w_n_loc] = sc_nxt;
                    stage_a(nxt, g_start + (nxt_t << 1));
                }
                if (t + 1 < num_tiles) {
                    if (aligned16) {
                        if (nxt_t < num_tiles) nc_mxfp4_cp_async_wait<1>();
                        else nc_mxfp4_cp_async_wait<0>();
                    }
                    __syncthreads();
                }
                if (++cur == 3) cur = 0;
                if (++nxt == 3) nxt = 0;
            }
        } else {
            {
                const int g_s = g_start + w_g_loc;
                const uint8_t sc = (w_lane_u4 != nullptr && g_s < g_end)
                    ? nc_mxfp4_ld_evict_first_u8(&sc_lane[g_s]) : 0u;
                issue_b(0, g_start);
                if (aligned16) nc_mxfp4_cp_async_commit();
                if (has_w_load) sh_sfb[0][w_g_loc][w_n_loc] = sc;
                stage_a(0, g_start);
                if (aligned16) nc_mxfp4_cp_async_wait<0>();
                __syncthreads();
            }
            for (int t = 0; t < num_tiles; ++t) {
                const int cur = t & 1;
                const int nxt = cur ^ 1;
                const int nxt_t = t + 1;
                uint8_t sc_nxt = 0u;
                if (nxt_t < num_tiles) {
                    const int gb_nxt = g_start + (nxt_t << 1);
                    const int g_nxt = gb_nxt + w_g_loc;
                    if (w_lane_u4 != nullptr && g_nxt < g_end) {
                        sc_nxt = nc_mxfp4_ld_evict_first_u8(&sc_lane[g_nxt]);
                    }
                    issue_b(nxt, gb_nxt);
                    if (aligned16) nc_mxfp4_cp_async_commit();
                }
                compute_fp4tc_stage<M_TILE, N_TILE, Cfg::kNIters>(
                    sh_a, sh_sfa, sh_b, sh_sfb, cur, warp_m, warp_n, tile_m, g_lane, t_lane, c);
                if (nxt_t < num_tiles) {
                    if (has_w_load) sh_sfb[nxt][w_g_loc][w_n_loc] = sc_nxt;
                    stage_a(nxt, g_start + (nxt_t << 1));
                    if (aligned16) nc_mxfp4_cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }
    }

    const int rm0 = warp_m * 32 + g_lane;
    const int rm1 = rm0 + 8;
    const bool vec2_ok = ((latent_dim & 1) == 0) && (((uintptr_t)out_sum_f32 & 7u) == 0u);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = mi * 16 + rm0;
        const int gm1 = mi * 16 + rm1;
        #pragma unroll
        for (int ni = 0; ni < Cfg::kNIters; ++ni) {
            const int gn0 = n_base + warp_n * Cfg::kWarpCols + ni * 8 + t_lane * 2;
            const int gn1 = gn0 + 1;
            if (gm0 < tile_m) {
                const float wt = sh_wt[gm0];
                if constexpr (DET_PARTIALS) {
                    const int64_t row_off = ((int64_t)sh_rk[gm0] * split_k + split_z) * latent_dim;
                    const float v0 = (wt != 0.0f) ? (c[mi][ni][0] * wt) : 0.0f;
                    const float v1 = (wt != 0.0f) ? (c[mi][ni][1] * wt) : 0.0f;
                    if (vec2_ok && gn1 < latent_dim) nc_mxfp4_st_v2_f32(&out_sum_f32[row_off + gn0], v0, v1);
                    else {
                        if (gn0 < latent_dim) out_sum_f32[row_off + gn0] = v0;
                        if (gn1 < latent_dim) out_sum_f32[row_off + gn1] = v1;
                    }
                } else if (wt != 0.0f) {
                    const int64_t row_off = (int64_t)sh_r[gm0] * latent_dim;
                    if (vec2_ok && gn1 < latent_dim) nc_mxfp4_red_add_v2_f32(&out_sum_f32[row_off + gn0], c[mi][ni][0] * wt, c[mi][ni][1] * wt);
                    else {
                        if (gn0 < latent_dim) nc_mxfp4_red_add_f32(&out_sum_f32[row_off + gn0], c[mi][ni][0] * wt);
                        if (gn1 < latent_dim) nc_mxfp4_red_add_f32(&out_sum_f32[row_off + gn1], c[mi][ni][1] * wt);
                    }
                }
            }
            if (gm1 < tile_m) {
                const float wt = sh_wt[gm1];
                if constexpr (DET_PARTIALS) {
                    const int64_t row_off = ((int64_t)sh_rk[gm1] * split_k + split_z) * latent_dim;
                    const float v0 = (wt != 0.0f) ? (c[mi][ni][2] * wt) : 0.0f;
                    const float v1 = (wt != 0.0f) ? (c[mi][ni][3] * wt) : 0.0f;
                    if (vec2_ok && gn1 < latent_dim) nc_mxfp4_st_v2_f32(&out_sum_f32[row_off + gn0], v0, v1);
                    else {
                        if (gn0 < latent_dim) out_sum_f32[row_off + gn0] = v0;
                        if (gn1 < latent_dim) out_sum_f32[row_off + gn1] = v1;
                    }
                } else if (wt != 0.0f) {
                    const int64_t row_off = (int64_t)sh_r[gm1] * latent_dim;
                    if (vec2_ok && gn1 < latent_dim) nc_mxfp4_red_add_v2_f32(&out_sum_f32[row_off + gn0], c[mi][ni][2] * wt, c[mi][ni][3] * wt);
                    else {
                        if (gn0 < latent_dim) nc_mxfp4_red_add_f32(&out_sum_f32[row_off + gn0], c[mi][ni][2] * wt);
                        if (gn1 < latent_dim) nc_mxfp4_red_add_f32(&out_sum_f32[row_off + gn1], c[mi][ni][3] * wt);
                    }
                }
            }
        }
    }
#endif
}

template <int M_TILE, bool DET_PARTIALS>
static void dispatch_w2_fp4tc_tile(
    dim3 grid, cudaStream_t cu_stream,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t top_k, int32_t moe_inter, int32_t latent_dim, int32_t split_k,
    int32_t swap_grid, bool sorted_act, bool use_n128) {
    if (use_n128) {
        const dim3 blk((uint32_t)Fp4TcCfg<M_TILE, 128>::kThreads);
        if (sorted_act) {
            nc_moe_mxfp4_w2_fp4tc_kernel<true, M_TILE, 128, DET_PARTIALS><<<grid, blk, 0, cu_stream>>>(
                act_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, top_k, moe_inter, latent_dim, split_k, swap_grid);
        } else {
            nc_moe_mxfp4_w2_fp4tc_kernel<false, M_TILE, 128, DET_PARTIALS><<<grid, blk, 0, cu_stream>>>(
                act_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, top_k, moe_inter, latent_dim, split_k, swap_grid);
        }
    } else {
        const dim3 blk((uint32_t)Fp4TcCfg<M_TILE, 64>::kThreads);
        if (sorted_act) {
            nc_moe_mxfp4_w2_fp4tc_kernel<true, M_TILE, 64, DET_PARTIALS><<<grid, blk, 0, cu_stream>>>(
                act_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, top_k, moe_inter, latent_dim, split_k, swap_grid);
        } else {
            nc_moe_mxfp4_w2_fp4tc_kernel<false, M_TILE, 64, DET_PARTIALS><<<grid, blk, 0, cu_stream>>>(
                act_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                moe_weights, w2_w_ptrs, w2_sc_ptrs, scratch, top_k, moe_inter, latent_dim, split_k, swap_grid);
        }
    }
}

}  // namespace

namespace es_nc_mxfp4 {

void launch_w1_fp4tc(
    dim3 grid, dim3 block, cudaStream_t cu_stream, int32_t tile_m,
    const half* latent_in_f16, const NcMoeGroupView& grp, void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs, half* out_act_f16, int32_t top_k, int32_t latent_dim,
    int32_t moe_inter, float clamp_scale, float inv_clamp_scale, int32_t swap_grid,
    bool sorted_act) {
    if (tile_m >= 64 && cur_dev_has_sm120_fp4tc()) {
        if (tile_m >= 128) {
            if (sorted_act) {
                nc_moe_mxfp4_w1_fp4tc_kernel<true, 128><<<grid, dim3(256u), 0, cu_stream>>>(
                    latent_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                    w1_w_ptrs, w1_sc_ptrs, out_act_f16, top_k, latent_dim, moe_inter,
                    clamp_scale, inv_clamp_scale, swap_grid);
            } else {
                nc_moe_mxfp4_w1_fp4tc_kernel<false, 128><<<grid, dim3(256u), 0, cu_stream>>>(
                    latent_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                    w1_w_ptrs, w1_sc_ptrs, out_act_f16, top_k, latent_dim, moe_inter,
                    clamp_scale, inv_clamp_scale, swap_grid);
            }
            return;
        }
        if (sorted_act) {
            nc_moe_mxfp4_w1_fp4tc_kernel<true, 64><<<grid, dim3(256u), 0, cu_stream>>>(
                latent_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                w1_w_ptrs, w1_sc_ptrs, out_act_f16, top_k, latent_dim, moe_inter,
                clamp_scale, inv_clamp_scale, swap_grid);
        } else {
            nc_moe_mxfp4_w1_fp4tc_kernel<false, 64><<<grid, dim3(256u), 0, cu_stream>>>(
                latent_in_f16, grp.offsets, grp.sorted_rk, grp.wl_eid, grp.wl_tbase, grp.wl_total,
                w1_w_ptrs, w1_sc_ptrs, out_act_f16, top_k, latent_dim, moe_inter,
                clamp_scale, inv_clamp_scale, swap_grid);
        }
        return;
    }
    launch_w1_wmma_tile(
        grid, block, cu_stream, tile_m, latent_in_f16, grp, w1_w_ptrs, w1_sc_ptrs,
        out_act_f16, top_k, latent_dim, moe_inter, clamp_scale, inv_clamp_scale,
        swap_grid, sorted_act);
}

void launch_w2_fp4tc(
    dim3 grid, dim3 block, cudaStream_t cu_stream, int32_t tile_m,
    const half* act_in_f16, const NcMoeGroupView& grp, const float* moe_weights,
    void* const* w2_w_ptrs, void* const* w2_sc_ptrs, float* scratch,
    int32_t top_k, int32_t moe_inter, int32_t latent_dim, int32_t split_k,
    int32_t swap_grid, bool sorted_act, bool use_n128, bool det_partials) {
    if (tile_m >= 64 && cur_dev_has_sm120_fp4tc()) {
        if (tile_m >= 128) {
            if (det_partials) {
                dispatch_w2_fp4tc_tile<128, true>(
                    grid, cu_stream, act_in_f16, grp, moe_weights, w2_w_ptrs, w2_sc_ptrs,
                    scratch, top_k, moe_inter, latent_dim, split_k, swap_grid, sorted_act, use_n128);
            } else {
                dispatch_w2_fp4tc_tile<128, false>(
                    grid, cu_stream, act_in_f16, grp, moe_weights, w2_w_ptrs, w2_sc_ptrs,
                    scratch, top_k, moe_inter, latent_dim, split_k, swap_grid, sorted_act, use_n128);
            }
        } else if (det_partials) {
            dispatch_w2_fp4tc_tile<64, true>(
                grid, cu_stream, act_in_f16, grp, moe_weights, w2_w_ptrs, w2_sc_ptrs,
                scratch, top_k, moe_inter, latent_dim, split_k, swap_grid, sorted_act, use_n128);
        } else {
            dispatch_w2_fp4tc_tile<64, false>(
                grid, cu_stream, act_in_f16, grp, moe_weights, w2_w_ptrs, w2_sc_ptrs,
                scratch, top_k, moe_inter, latent_dim, split_k, swap_grid, sorted_act, use_n128);
        }
        return;
    }
    launch_w2_wmma_tile(
        grid, block, cu_stream, tile_m, act_in_f16, grp, moe_weights, w2_w_ptrs, w2_sc_ptrs,
        scratch, top_k, moe_inter, latent_dim, split_k, swap_grid, sorted_act, use_n128,
        det_partials);
}

}  // namespace es_nc_mxfp4
