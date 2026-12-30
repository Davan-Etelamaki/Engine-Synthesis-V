#include <atomic>
#include <mutex>
#include "common/es_stream_scratch.cuh"
#include "moe/routing/moe_common.cuh"

namespace {

constexpr float MOE_GU_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float moe_gu_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float moe_gu_silu(float x) {
    return __fdividef(x, 1.0f + moe_gu_ex2_approx(-x * MOE_GU_LOG2E));
}

template <bool EVICT_FIRST>
__device__ __forceinline__ uint4 moe_ld_w4(const uint32_t* ptr, uint64_t l2_pol) {
    if constexpr (EVICT_FIRST) {
        return es_ld_evict_first_u32x4(ptr, l2_pol);
    } else {
        (void)l2_pol;
        return __ldcs(reinterpret_cast<const uint4*>(ptr));
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t moe_gu_pdl_prefetch_u4(const uint32_t* ptr, uint64_t l2_pol) {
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

constexpr int32_t MOE_GU_SPLITK_DONE_CAP = 2048;

static int* moe_gu_get_splitk_done_stream(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<int>(
        s_slots, s_ret, s_mu, nullptr, 0u, (size_t)MOE_GU_SPLITK_DONE_CAP, true, stream);
}

template <int cb, bool EVICT_FIRST>
__device__ __forceinline__ void moe_gu_b3_wnt4_pipelined(
    const uint32_t* __restrict__ w_trellis,
    const half2* __restrict__ sh_x,
    uint32_t* __restrict__ sh_b3_warp,
    int kt_base,
    int chunk_kt,
    int nt_base,
    int ntiles,
    int warp,
    int lane,
    int kl,
    float acc0[4],
    float acc1[4])
{
    constexpr int WK = 8;
    constexpr int WNT = 4;
    constexpr int B_TILE_U32 = 24;
    if (warp >= chunk_kt) return;
    const int my_kt = (int)(((uint32_t)(chunk_kt - warp - 1)) >> 3) + 1;

    if (nt_base + WNT > ntiles) {
        moe_splitk_shfl_step<3, cb, WNT, WK, false, EVICT_FIRST>(
            w_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
        return;
    }

    const uint32_t step_u32 = (uint32_t)(WK * ntiles * B_TILE_U32);
    const uint32_t* tp = w_trellis + ((size_t)(kt_base + warp) * ntiles + nt_base) * B_TILE_U32;

    const half2 z2 = __float2half2_rn(0.0f);
    half2 h0[4] = {z2, z2, z2, z2};
    half2 h1[4] = {z2, z2, z2, z2};

    const uint64_t l2_pol = EVICT_FIRST ? es_evict_first_policy() : 0ULL;
    const half2* xp = sh_x + warp * 8 + kl;
    constexpr int XP_STEP = WK * 8;

    int w0 = 0, off0 = 0;
    es_lane_start<3>(lane, w0, off0);
    (void)off0;
    const int w1 = (w0 + 1 >= 24) ? 0 : (w0 + 1);

    uint32_t* sh_s0 = sh_b3_warp;
    uint32_t* sh_s1 = sh_b3_warp + 96;

    if ((((uintptr_t)w_trellis) & 15u) == 0u) {
        const uint32_t* tp_lane = tp + lane * 4;
        if (lane < 24) {
            reinterpret_cast<uint4*>(sh_s0)[lane] = moe_ld_w4<EVICT_FIRST>(tp_lane, l2_pol);
        }
        __syncwarp();
        for (int i = 0; i < my_kt; ++i) {
            const uint32_t* cur_s = (i & 1) ? sh_s1 : sh_s0;
            uint32_t* nxt_s = (i & 1) ? sh_s0 : sh_s1;
            tp_lane += step_u32;
            uint4 q_next = make_uint4(0u, 0u, 0u, 0u);
            if (i + 1 < my_kt && lane < 24) {
                q_next = moe_ld_w4<EVICT_FIRST>(tp_lane, l2_pol);
            }
            const half2 a0 = xp[0];
            const half2 a1 = xp[4];
            xp += XP_STEP;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t* tile_s = cur_s + j * 24;
                uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                half2 f0[2], f1[2];
                es_decode_lane_z<3, cb>(w, lane, f0, f1);
                h0[j] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], h0[j]));
                h1[j] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], h1[j]));
            }
            if (i + 1 < my_kt) {
                if (lane < 24) {
                    reinterpret_cast<uint4*>(nxt_s)[lane] = q_next;
                }
                __syncwarp();
            }
        }
    } else {
        const uint32_t* tp_lane = tp + lane;
        sh_s0[lane + 0 * 32] = moe_ld_w<EVICT_FIRST>(tp_lane + 0 * 32, l2_pol);
        sh_s0[lane + 1 * 32] = moe_ld_w<EVICT_FIRST>(tp_lane + 1 * 32, l2_pol);
        sh_s0[lane + 2 * 32] = moe_ld_w<EVICT_FIRST>(tp_lane + 2 * 32, l2_pol);
        __syncwarp();

        for (int i = 0; i < my_kt; ++i) {
            const uint32_t* cur_s = (i & 1) ? sh_s1 : sh_s0;
            uint32_t* nxt_s = (i & 1) ? sh_s0 : sh_s1;
            tp_lane += step_u32;
            uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
            if (i + 1 < my_kt) {
                n0 = moe_ld_w<EVICT_FIRST>(tp_lane + 0 * 32, l2_pol);
                n1 = moe_ld_w<EVICT_FIRST>(tp_lane + 1 * 32, l2_pol);
                n2 = moe_ld_w<EVICT_FIRST>(tp_lane + 2 * 32, l2_pol);
            }

            const half2 a0 = xp[0];
            const half2 a1 = xp[4];
            xp += XP_STEP;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t* tile_s = cur_s + j * 24;
                uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                half2 f0[2], f1[2];
                es_decode_lane_z<3, cb>(w, lane, f0, f1);
                h0[j] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], h0[j]));
                h1[j] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], h1[j]));
            }

            if (i + 1 < my_kt) {
                nxt_s[lane + 0 * 32] = n0;
                nxt_s[lane + 1 * 32] = n1;
                nxt_s[lane + 2 * 32] = n2;
                __syncwarp();
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float2 fp0 = __half22float2(h0[t]);
        const float2 fp1 = __half22float2(h1[t]);
        acc0[t] += fp0.x + fp0.y;
        acc1[t] += fp1.x + fp1.y;
    }
}

template <int bits, int cb, int SPLIT_K, bool EVICT_FIRST>
__global__ __launch_bounds__(256, (bits == 0) ? 2 : ((bits == -1 || bits == 2 || bits == 3 || bits == 5) ? 3 : 4))
void moe_exl3_gate_up_splitk_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_gate_trellis,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_trellis,
    const void* const* __restrict__ d_up_suh,
    const void* const* __restrict__ d_up_svh,
    float* __restrict__ partials,
    int* __restrict__ done_counters,
    half* __restrict__ act_buf,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    const uint8_t* __restrict__ d_gate_bpw = nullptr,
    const uint8_t* __restrict__ d_up_bpw = nullptr,
    const void* const* __restrict__ d_down_suh = nullptr)
{
    constexpr int WK = 8;
    constexpr int WNT = 4;
    constexpr int CHUNK_K = (SPLIT_K <= 2) ? 2048 : 640;
    [[maybe_unused]] constexpr int TILE_U32 = 8 * bits;

    int nb = (int)blockIdx.x;
    int k = (int)blockIdx.y;
    uint32_t rz = blockIdx.z;
    int proj = (int)(rz & 1u);
    uint32_t r_sk = rz >> 1;
    int sk = (int)(r_sk % (uint32_t)SPLIT_K);
    int r = (int)(r_sk / (uint32_t)SPLIT_K);

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kl = lane & 3;
    int n0 = nb * 64;
    int nt_base = nb * WNT;
    int ntiles = inter_dim >> 4;

    int total_h128 = hidden_dim >> 7;
    int h128_per_sk = (int)(((uint32_t)(total_h128 + SPLIT_K - 1)) / (uint32_t)SPLIT_K);
    int k_start = (sk * h128_per_sk) << 7;
    int k_end = ((sk + 1) * h128_per_sk) << 7;
    if (k_end > hidden_dim) k_end = hidden_dim;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        const uint32_t* pf_ptr = (const uint32_t*)(proj ? d_up_trellis[0] : d_gate_trellis[0]);
        const uint8_t* pf_bpw_arr = proj ? d_up_bpw : d_gate_bpw;
        const int pf_bpw = (bits > 0) ? bits : ((pf_bpw_arr != nullptr) ? (int)pf_bpw_arr[0] : 0);
        const int kt0 = (k_start >> 4) + warp;
        if (pf_ptr != nullptr && pf_bpw > 0 && kt0 < (k_end >> 4) && nt_base < ntiles &&
            (((uintptr_t)pf_ptr) & 15u) == 0u) {
            const uint32_t tile_u32 = (uint32_t)(8 * pf_bpw);
            if (lane < (tile_u32 >> 2)) {
                pf_tag = moe_gu_pdl_prefetch_u4(
                    pf_ptr + ((size_t)kt0 * ntiles + nt_base) * tile_u32 + lane * 4,
                    es_evict_first_policy());
            }
        }
    }
    if (__builtin_expect(hidden_dim < 0 && pf_tag != 0u, 0)) {
        partials[threadIdx.x] = __uint_as_float(pf_tag);
    }
#endif

    es_internal::es_pdl_wait();

    const int64_t pair_idx = (int64_t)r * top_k + k;
    int32_t eid = d_expert_ids[pair_idx];
    float rw = d_weights[pair_idx];
    if (eid < 0 || rw == 0.0f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const void* const* d_suh_arr = proj ? d_up_suh : d_gate_suh;
    const half* w_suh = d_suh_arr ? (const half*)d_suh_arr[eid] : nullptr;
    const half* x_row = hidden_f16 + (int64_t)r * hidden_dim;
    const uint32_t* w_trellis = (const uint32_t*)(proj ? d_up_trellis[eid] : d_gate_trellis[eid]);
    [[maybe_unused]] const int e_bpw = (bits > 0) ? bits : (proj ? (int)d_up_bpw[eid] : (int)d_gate_bpw[eid]);

    __shared__ half2 sh_x[CHUNK_K / 2];
    union __align__(16) GuSplitkSmem {
        float red[WK][64];
        uint32_t b3[(bits == 3 || bits <= 0) ? WK : 1][(bits == 3 || bits <= 0) ? 192 : 1];
    };
    __shared__ GuSplitkSmem sh_u;
    auto& sh_red = sh_u.red;
    __shared__ int sh_is_last;

    float acc0[WNT] = {}, acc1[WNT] = {};

    if constexpr (bits > 0) {
        for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
            int chunk_len = k_end - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

            moe_load_had_chunk(x_row, w_suh, sh_x, k0, chunk_len, warp, WK, lane);
            __syncthreads();

            int kt_base = k0 >> 4;
            int chunk_kt = chunk_len >> 4;

            if constexpr (bits == 3) {
                moe_gu_b3_wnt4_pipelined<cb, EVICT_FIRST>(
                    w_trellis, sh_x, sh_u.b3[warp], kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
            } else if constexpr (bits >= 1 && bits <= 5) {
                moe_splitk_shfl_step<bits, cb, WNT, WK, true, EVICT_FIRST>(
                    w_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
            } else {
                uint32_t* sh_tw = reinterpret_cast<uint32_t*>(sh_red[warp]);
                const half2* xp = sh_x + warp * 8 + kl;
                const size_t row_step = (size_t)WK * (size_t)ntiles * (size_t)TILE_U32;
                const uint32_t* tp_row = w_trellis + ((size_t)(kt_base + warp) * (size_t)ntiles + (size_t)nt_base) * (size_t)TILE_U32;
                for (int tk = warp; tk < chunk_kt; tk += WK) {
                    float2 a0f = __half22float2(xp[0]);
                    float2 a1f = __half22float2(xp[4]);
                    xp += WK * 8;
                    #pragma unroll
                    for (int t = 0; t < WNT; ++t) {
                        if (nt_base + t >= ntiles) break;
                        half2 f0[2], f1[2];
                        moe_decode_tile<bits, cb>(tp_row + (size_t)t * (size_t)TILE_U32, sh_tw, lane, f0, f1);
                        float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                        float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                        acc0[t] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[t]))));
                        acc1[t] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[t]))));
                    }
                    tp_row += row_step;
                }
            }
            if (k0 + CHUNK_K < k_end) __syncthreads();
        }
    } else {
        if (e_bpw == 3) {
            for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                int chunk_len = k_end - k0;
                if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                moe_load_had_chunk(x_row, w_suh, sh_x, k0, chunk_len, warp, WK, lane);
                __syncthreads();
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                moe_gu_b3_wnt4_pipelined<cb, EVICT_FIRST>(
                    w_trellis, sh_x, sh_u.b3[warp], kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                if (k0 + CHUNK_K < k_end) __syncthreads();
            }
        } else if (e_bpw == 4) {
            for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                int chunk_len = k_end - k0;
                if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                moe_load_had_chunk(x_row, w_suh, sh_x, k0, chunk_len, warp, WK, lane);
                __syncthreads();
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                moe_splitk_shfl_step<4, cb, WNT, WK, true, EVICT_FIRST>(
                    w_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                if (k0 + CHUNK_K < k_end) __syncthreads();
            }
        } else if (e_bpw == 2) {
            for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                int chunk_len = k_end - k0;
                if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                moe_load_had_chunk(x_row, w_suh, sh_x, k0, chunk_len, warp, WK, lane);
                __syncthreads();
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                moe_splitk_shfl_step<2, cb, WNT, WK, false, EVICT_FIRST>(
                    w_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                if (k0 + CHUNK_K < k_end) __syncthreads();
            }
        } else if (e_bpw == 6) {
            for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                int chunk_len = k_end - k0;
                if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                moe_load_had_chunk(x_row, w_suh, sh_x, k0, chunk_len, warp, WK, lane);
                __syncthreads();
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                moe_splitk_shfl_step<6, cb, WNT, WK, false, EVICT_FIRST>(
                    w_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                if (k0 + CHUNK_K < k_end) __syncthreads();
            }
    } else if constexpr (bits == 0) {
        if (e_bpw == 5) {
        const uint64_t l2_pol = EVICT_FIRST ? es_evict_first_policy() : 0ULL;
        const size_t row_step = (size_t)WK * (size_t)ntiles * 40u;
        for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
            int chunk_len = k_end - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
            moe_load_had_chunk(x_row, w_suh, sh_x, k0, chunk_len, warp, WK, lane);
            __syncthreads();
            int kt_base = k0 >> 4;
            int chunk_kt = chunk_len >> 4;
            const half2* xp = sh_x + warp * 8 + kl;
            const uint32_t* tp_row = w_trellis + ((size_t)(kt_base + warp) * (size_t)ntiles + (size_t)nt_base) * 40u;
            for (int tk = warp; tk < chunk_kt; tk += WK) {
                const half2 a0 = xp[0];
                const half2 a1 = xp[4];
                xp += WK * 8;
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    if (nt_base + t >= ntiles) break;
                    const uint32_t* tp = tp_row + (size_t)t * 40u;
                    const uint32_t wl = moe_ld_w<EVICT_FIRST>(tp + lane, l2_pol);
                    const uint32_t wh = (lane < 8) ? moe_ld_w<EVICT_FIRST>(tp + 32 + lane, l2_pol) : 0u;
                    half2 f0[2], f1[2];
                    es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
                    const float2 fp0 = __half22float2(__hfma2(a0, f0[0], __hmul2(a1, f0[1])));
                    const float2 fp1 = __half22float2(__hfma2(a0, f1[0], __hmul2(a1, f1[1])));
                    acc0[t] += fp0.x + fp0.y;
                    acc1[t] += fp1.x + fp1.y;
                }
                tp_row += row_step;
            }
            if (k0 + CHUNK_K < k_end) __syncthreads();
        }
        } else {
        const size_t e_tile_u32 = (size_t)(8 * e_bpw);
        const size_t row_step = (size_t)WK * (size_t)ntiles * e_tile_u32;
        uint32_t* sh_tw = reinterpret_cast<uint32_t*>(sh_red[warp]);
        for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
            int chunk_len = k_end - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
            moe_load_had_chunk(x_row, w_suh, sh_x, k0, chunk_len, warp, WK, lane);
            __syncthreads();
            int kt_base = k0 >> 4;
            int chunk_kt = chunk_len >> 4;
            const half2* xp = sh_x + warp * 8 + kl;
            const uint32_t* tp_row = w_trellis + ((size_t)(kt_base + warp) * (size_t)ntiles + (size_t)nt_base) * e_tile_u32;
            for (int tk = warp; tk < chunk_kt; tk += WK) {
                float2 a0f = __half22float2(xp[0]);
                float2 a1f = __half22float2(xp[4]);
                xp += WK * 8;
                #pragma unroll 1
                for (int t = 0; t < WNT; ++t) {
                    if (nt_base + t >= ntiles) break;
                    half2 f0[2], f1[2];
                    moe_decode_tile_slow<cb>(e_bpw, tp_row + (size_t)t * e_tile_u32, sh_tw, lane, f0, f1);
                    float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                    float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                    const float d0 = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, a1f.y * w01.y)));
                    const float d1 = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, a1f.y * w11.y)));
                    #pragma unroll
                    for (int u = 0; u < WNT; ++u) {
                        if (u == t) { acc0[u] += d0; acc1[u] += d1; }
                    }
                }
                tp_row += row_step;
            }
            if (k0 + CHUNK_K < k_end) __syncthreads();
        }
        }
    }
    }

    if constexpr (bits == 3 || bits <= 0) {
        __syncthreads();
    }
    int col_in_tile = lane >> 2;
    #pragma unroll
    for (int t = 0; t < WNT; ++t) {
        float s0 = acc0[t], s1 = acc1[t];
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        if (kl == 0) {
            sh_red[warp][t * 16 + col_in_tile] = s0;
            sh_red[warp][t * 16 + col_in_tile + 8] = s1;
        }
    }
    __syncthreads();

    if (threadIdx.x < 64 && n0 + (int)threadIdx.x < inter_dim) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            s += sh_red[w][threadIdx.x];
        }
        size_t base_off = ((size_t)(pair_idx * SPLIT_K + sk) * 2 + (size_t)proj) * (size_t)inter_dim + (size_t)(n0 + threadIdx.x);
        partials[base_off] = s;
    }

    __syncthreads();
    const int fin_nb = nb >> 1;
    const int gu_nblocks = (inter_dim + 127) >> 7;
    const int gu_sk_nblocks = (inter_dim + 63) >> 6;
    const int nb_count = (fin_nb * 2 + 1 < gu_sk_nblocks) ? 2 : 1;
    const int expected_contribs = nb_count * SPLIT_K * 2;
    const int counter_idx = (int)(pair_idx * gu_nblocks + fin_nb);
    if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        int prev;
        asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                     : "=r"(prev)
                     : "l"(&done_counters[counter_idx]), "r"(1)
                     : "memory");
        const int done = prev + 1;
#else
        __threadfence();
        const int done = atomicAdd(&done_counters[counter_idx], 1) + 1;
#endif
        if (done == expected_contribs) {
            atomicExch(&done_counters[counter_idx], 0);
            sh_is_last = 1;
        } else {
            sh_is_last = 0;
        }
    }
    __syncthreads();

    if (sh_is_last) {
        const int fin_n0 = fin_nb * 128;
        const int c4 = lane * 4;
        float* sh_u = &sh_red[0][0];
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (warp < 2) {
            const size_t sk_stride = (size_t)2 * (size_t)inter_dim;
            const float* p_ptr = partials + ((size_t)(pair_idx * SPLIT_K) * 2 + (size_t)warp) * (size_t)inter_dim + (size_t)(fin_n0 + c4);
            if (fin_n0 + 128 <= inter_dim) {
                #pragma unroll
                for (int s_idx = 0; s_idx < SPLIT_K; ++s_idx) {
                    float4 p = __ldcg(reinterpret_cast<const float4*>(p_ptr));
                    v0 += p.x;
                    v1 += p.y;
                    v2 += p.z;
                    v3 += p.w;
                    p_ptr += sk_stride;
                }
            } else {
                #pragma unroll
                for (int s_idx = 0; s_idx < SPLIT_K; ++s_idx) {
                    if (fin_n0 + c4 + 0 < inter_dim) v0 += __ldcg(p_ptr + 0);
                    if (fin_n0 + c4 + 1 < inter_dim) v1 += __ldcg(p_ptr + 1);
                    if (fin_n0 + c4 + 2 < inter_dim) v2 += __ldcg(p_ptr + 2);
                    if (fin_n0 + c4 + 3 < inter_dim) v3 += __ldcg(p_ptr + 3);
                    p_ptr += sk_stride;
                }
            }
            const half* svh = (warp == 0)
                ? (d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr)
                : (d_up_svh ? (const half*)d_up_svh[eid] : nullptr);
            if (svh) {
                moe_fwht128_warp(v0, v1, v2, v3, lane);
                es_half4 sc = ((const es_half4*)(svh + fin_n0))[lane];
                float2 sc0 = __half22float2(sc.x);
                float2 sc1 = __half22float2(sc.y);
                v0 *= sc0.x;
                v1 *= sc0.y;
                v2 *= sc1.x;
                v3 *= sc1.y;
            }
            if (warp == 1) {
                sh_u[c4 + 0] = v0;
                sh_u[c4 + 1] = v1;
                sh_u[c4 + 2] = v2;
                sh_u[c4 + 3] = v3;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float u0 = sh_u[c4 + 0], u1 = sh_u[c4 + 1], u2 = sh_u[c4 + 2], u3 = sh_u[c4 + 3];
            float o0 = moe_gu_silu(v0) * u0;
            float o1 = moe_gu_silu(v1) * u1;
            float o2 = moe_gu_silu(v2) * u2;
            float o3 = moe_gu_silu(v3) * u3;
            if (fin_n0 + 128 <= inter_dim) {
                if (d_down_suh != nullptr && d_down_suh[eid] != nullptr) {
                    es_half4 sd = ((const es_half4*)((const half*)d_down_suh[eid] + fin_n0))[lane];
                    float2 sd0 = __half22float2(sd.x);
                    float2 sd1 = __half22float2(sd.y);
                    o0 *= sd0.x;
                    o1 *= sd0.y;
                    o2 *= sd1.x;
                    o3 *= sd1.y;
                    moe_fwht128_warp(o0, o1, o2, o3, lane);
                }
                es_half4 outv;
                outv.x = __floats2half2_rn(o0, o1);
                outv.y = __floats2half2_rn(o2, o3);
                es_store_128_half_warp(act_buf + pair_idx * inter_dim + fin_n0, outv, lane);
            } else {
                half* dst = act_buf + pair_idx * inter_dim + fin_n0 + c4;
                if (fin_n0 + c4 + 0 < inter_dim) dst[0] = __float2half_rn(o0);
                if (fin_n0 + c4 + 1 < inter_dim) dst[1] = __float2half_rn(o1);
                if (fin_n0 + c4 + 2 < inter_dim) dst[2] = __float2half_rn(o2);
                if (fin_n0 + c4 + 3 < inter_dim) dst[3] = __float2half_rn(o3);
            }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

template <int SPLIT_K>
__global__ __launch_bounds__(64)
void moe_exl3_gate_up_splitk_finalize_kernel(
    const float* __restrict__ partials,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_svh,
    half* __restrict__ act_buf,
    int32_t inter_dim,
    int32_t top_k,
    const void* const* __restrict__ d_down_suh = nullptr)
{
    int nb = (int)blockIdx.x;
    int k = (int)blockIdx.y;
    int r = (int)blockIdx.z;
    int64_t pair_idx = (int64_t)r * top_k + k;

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int n0 = nb * 128;
    const int c4 = lane * 4;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        const half* pf_svh = (warp == 0)
            ? (d_gate_svh ? (const half*)d_gate_svh[0] : nullptr)
            : (d_up_svh ? (const half*)d_up_svh[0] : nullptr);
        if (pf_svh != nullptr && n0 + 128 <= inter_dim && lane < 16 && ((((uintptr_t)(pf_svh + n0)) & 15u) == 0u)) {
            pf_tag = moe_gu_pdl_prefetch_u4(reinterpret_cast<const uint32_t*>(pf_svh + n0) + lane * 4, es_evict_first_policy());
        }
    }
    if (__builtin_expect(inter_dim < 0 && pf_tag != 0u, 0)) {
        act_buf[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
#endif

    es_internal::es_pdl_wait();

    int32_t eid = d_expert_ids[pair_idx];
    float rw = d_weights[pair_idx];
    if (eid < 0 || rw == 0.0f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    __shared__ float sh_u[128];

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    const size_t sk_stride = (size_t)2 * (size_t)inter_dim;
    const float* p_ptr = partials + ((size_t)(pair_idx * SPLIT_K) * 2 + (size_t)warp) * (size_t)inter_dim + (size_t)(n0 + c4);
    if (n0 + 128 <= inter_dim) {
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            float4 p = *reinterpret_cast<const float4*>(p_ptr);
            v0 += p.x;
            v1 += p.y;
            v2 += p.z;
            v3 += p.w;
            p_ptr += sk_stride;
        }
    } else {
        #pragma unroll
        for (int sk = 0; sk < SPLIT_K; ++sk) {
            if (n0 + c4 + 0 < inter_dim) v0 += p_ptr[0];
            if (n0 + c4 + 1 < inter_dim) v1 += p_ptr[1];
            if (n0 + c4 + 2 < inter_dim) v2 += p_ptr[2];
            if (n0 + c4 + 3 < inter_dim) v3 += p_ptr[3];
            p_ptr += sk_stride;
        }
    }

    const half* svh = (warp == 0)
        ? (d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr)
        : (d_up_svh ? (const half*)d_up_svh[eid] : nullptr);
    if (svh) {
        moe_fwht128_warp(v0, v1, v2, v3, lane);
        es_half4 sc = ((const es_half4*)(svh + n0))[lane];
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        v0 *= sc0.x;
        v1 *= sc0.y;
        v2 *= sc1.x;
        v3 *= sc1.y;
    }

    if (warp == 1) {
        sh_u[c4 + 0] = v0;
        sh_u[c4 + 1] = v1;
        sh_u[c4 + 2] = v2;
        sh_u[c4 + 3] = v3;
    }
    __syncthreads();

    if (warp == 0) {
        float u0 = sh_u[c4 + 0], u1 = sh_u[c4 + 1], u2 = sh_u[c4 + 2], u3 = sh_u[c4 + 3];
        float o0 = moe_gu_silu(v0) * u0;
        float o1 = moe_gu_silu(v1) * u1;
        float o2 = moe_gu_silu(v2) * u2;
        float o3 = moe_gu_silu(v3) * u3;
        if (n0 + 128 <= inter_dim) {
            if (d_down_suh != nullptr && d_down_suh[eid] != nullptr) {
                es_half4 sd = ((const es_half4*)((const half*)d_down_suh[eid] + n0))[lane];
                float2 sd0 = __half22float2(sd.x);
                float2 sd1 = __half22float2(sd.y);
                o0 *= sd0.x;
                o1 *= sd0.y;
                o2 *= sd1.x;
                o3 *= sd1.y;
                moe_fwht128_warp(o0, o1, o2, o3, lane);
            }
            es_half4 outv;
            outv.x = __floats2half2_rn(o0, o1);
            outv.y = __floats2half2_rn(o2, o3);
            es_store_128_half_warp(act_buf + (size_t)pair_idx * (size_t)inter_dim + n0, outv, lane);
        } else {
            half* dst = act_buf + pair_idx * inter_dim + n0 + c4;
            if (n0 + c4 + 0 < inter_dim) dst[0] = __float2half_rn(o0);
            if (n0 + c4 + 1 < inter_dim) dst[1] = __float2half_rn(o1);
            if (n0 + c4 + 2 < inter_dim) dst[2] = __float2half_rn(o2);
            if (n0 + c4 + 3 < inter_dim) dst[3] = __float2half_rn(o3);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <int bits, int cb, bool EVICT_FIRST>
__global__ __launch_bounds__(256, (bits == 0) ? 1 : 2)
void moe_exl3_gate_up_swiglu_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_gate_trellis,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_trellis,
    const void* const* __restrict__ d_up_suh,
    const void* const* __restrict__ d_up_svh,
    half* __restrict__ act_buf,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    const uint8_t* __restrict__ d_gate_bpw = nullptr,
    const uint8_t* __restrict__ d_up_bpw = nullptr,
    const void* const* __restrict__ d_down_suh = nullptr)
{
    constexpr int WK = 8;
    constexpr int WNT = 8;
    constexpr int CHUNK_K = 640;
    [[maybe_unused]] constexpr int TILE_U32 = 8 * bits;

    int r = (int)blockIdx.z;
    int k = (int)blockIdx.y;
    int nb = (int)blockIdx.x;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kl = lane & 3;
    int n0 = nb * 128;
    int nt_base = nb * WNT;
    int ntiles = inter_dim >> 4;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t pf_tag = 0u;
    {
        const uint32_t* pf_ptr = (const uint32_t*)d_gate_trellis[0];
        const int pf_bpw = (bits > 0) ? bits : ((d_gate_bpw != nullptr) ? (int)d_gate_bpw[0] : 0);
        if (pf_ptr != nullptr && pf_bpw > 0 && warp < (hidden_dim >> 4) && nt_base < ntiles &&
            (((uintptr_t)pf_ptr) & 15u) == 0u) {
            const uint32_t tile_u32 = (uint32_t)(8 * pf_bpw);
            if (lane < (tile_u32 >> 2)) {
                pf_tag = moe_gu_pdl_prefetch_u4(
                    pf_ptr + ((size_t)warp * ntiles + nt_base) * tile_u32 + lane * 4,
                    es_evict_first_policy());
            }
        }
    }
    if (__builtin_expect(hidden_dim < 0 && pf_tag != 0u, 0)) {
        act_buf[threadIdx.x] = __ushort_as_half((uint16_t)pf_tag);
    }
#endif

    es_internal::es_pdl_wait();

    const int64_t pair_idx = (int64_t)r * top_k + k;
    int32_t eid = d_expert_ids[pair_idx];
    float rw = d_weights[pair_idx];
    if (eid < 0 || rw == 0.0f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    const uint32_t* g_trellis = (const uint32_t*)d_gate_trellis[eid];
    const half* g_suh = d_gate_suh ? (const half*)d_gate_suh[eid] : nullptr;
    const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
    const uint32_t* u_trellis = (const uint32_t*)d_up_trellis[eid];
    const half* u_suh = d_up_suh ? (const half*)d_up_suh[eid] : nullptr;
    const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
    [[maybe_unused]] const int g_bpw = (bits > 0) ? bits : (int)d_gate_bpw[eid];
    [[maybe_unused]] const int u_bpw = (bits > 0) ? bits : (int)d_up_bpw[eid];
    const half* x_row = hidden_f16 + (int64_t)r * hidden_dim;

    __shared__ half2 sh_xg[CHUNK_K / 2];
    __shared__ half2 sh_xu[CHUNK_K / 2];
    __shared__ float sh_red_g[WK][132]; // +4 pad (16B aligned) avoids bank conflicts
    __shared__ float sh_red_u[WK][132]; // +4 pad (16B aligned) avoids bank conflicts

    if constexpr (bits == 0) {
        // Run gate then up K-loops sequentially sharing 16 accumulator registers to eliminate spills.
        for (int p = 0; p < 2; ++p) {
            const uint32_t* p_trellis = (p == 0) ? g_trellis : u_trellis;
            const half* p_suh = (p == 0) ? g_suh : u_suh;
            const int p_bpw = (p == 0) ? g_bpw : u_bpw;
            half2* sh_xp = (p == 0) ? sh_xg : sh_xu;
            float (&sh_red_p)[WK][132] = (p == 0) ? sh_red_g : sh_red_u;
            float acc0[WNT] = {}, acc1[WNT] = {};

            for (int k0 = 0; k0 < hidden_dim; k0 += CHUNK_K) {
                int chunk_len = hidden_dim - k0;
                if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                moe_load_had_chunk(x_row, p_suh, sh_xp, k0, chunk_len, warp, WK, lane);
                __syncthreads();
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                if (p_bpw == 3) {
                    moe_down_shfl_step<3, cb, WNT, WK, false, EVICT_FIRST>(p_trellis, sh_xp, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (p_bpw == 4) {
                    moe_down_shfl_step<4, cb, WNT, WK, false, EVICT_FIRST>(p_trellis, sh_xp, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (p_bpw == 2) {
                    moe_down_shfl_step<2, cb, WNT, WK, false, EVICT_FIRST>(p_trellis, sh_xp, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (p_bpw == 6) {
                    moe_down_shfl_step<6, cb, WNT, WK, false, EVICT_FIRST>(p_trellis, sh_xp, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (p_bpw == 5) {
                    moe_down_shfl_step<5, cb, WNT, WK, false, EVICT_FIRST>(p_trellis, sh_xp, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else {
                    const size_t p_tile_u32 = (size_t)(8 * p_bpw);
                    uint32_t* sh_tw = reinterpret_cast<uint32_t*>(sh_red_p[warp]);
                    const half2* xp = sh_xp + warp * 8 + kl;
                    const size_t p_row_step = (size_t)WK * (size_t)ntiles * p_tile_u32;
                    const uint32_t* tp_row = p_trellis + ((size_t)(kt_base + warp) * (size_t)ntiles + (size_t)nt_base) * p_tile_u32;
                    for (int tk = warp; tk < chunk_kt; tk += WK) {
                        float2 a0 = __half22float2(xp[0]), a1 = __half22float2(xp[4]);
                        xp += WK * 8;
                        #pragma unroll 1
                        for (int t = 0; t < WNT; ++t) {
                            if (nt_base + t >= ntiles) break;
                            half2 f0[2], f1[2];
                            moe_decode_tile_slow<cb>(p_bpw, tp_row + (size_t)t * p_tile_u32, sh_tw, lane, f0, f1);
                            float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                            float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                            const float d0 = fmaf(a0.x, w00.x, fmaf(a0.y, w00.y, fmaf(a1.x, w01.x, a1.y * w01.y)));
                            const float d1 = fmaf(a0.x, w10.x, fmaf(a0.y, w10.y, fmaf(a1.x, w11.x, a1.y * w11.y)));
                            #pragma unroll
                            for (int u = 0; u < WNT; ++u) {
                                if (u == t) { acc0[u] += d0; acc1[u] += d1; }
                            }
                        }
                        tp_row += p_row_step;
                    }
                }
                if (k0 + CHUNK_K < hidden_dim) __syncthreads();
            }
            __syncthreads();
            int col_in_tile = lane >> 2;
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                float s0 = acc0[t], s1 = acc1[t];
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
                if (kl == 0) {
                    sh_red_p[warp][t * 16 + col_in_tile] = s0;
                    sh_red_p[warp][t * 16 + col_in_tile + 8] = s1;
                }
            }
            __syncthreads();
        }
    } else {
        float acc_g0[WNT] = {}, acc_g1[WNT] = {};
        float acc_u0[WNT] = {}, acc_u1[WNT] = {};

        for (int k0 = 0; k0 < hidden_dim; k0 += CHUNK_K) {
            int chunk_len = hidden_dim - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

            if (warp < 4) {
                moe_load_had_chunk(x_row, g_suh, sh_xg, k0, chunk_len, warp, 4, lane);
            } else {
                moe_load_had_chunk(x_row, u_suh, sh_xu, k0, chunk_len, warp - 4, 4, lane);
            }
            __syncthreads();

            int kt_base = k0 >> 4;
            int chunk_kt = chunk_len >> 4;

            if constexpr (bits >= 1 && bits <= 5) {
                constexpr bool H2_SWIGLU = (bits != 5);
                moe_down_shfl_step<bits, cb, WNT, WK, H2_SWIGLU, EVICT_FIRST>(g_trellis, sh_xg, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_g0, acc_g1);
                moe_down_shfl_step<bits, cb, WNT, WK, H2_SWIGLU, EVICT_FIRST>(u_trellis, sh_xu, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_u0, acc_u1);
            } else if constexpr (bits > 5) {
                uint32_t* sh_tw_g = reinterpret_cast<uint32_t*>(sh_red_g[warp]);
                uint32_t* sh_tw_u = reinterpret_cast<uint32_t*>(sh_red_u[warp]);
                const half2* xpg = sh_xg + warp * 8 + kl;
                const half2* xpu = sh_xu + warp * 8 + kl;
                const size_t row_step = (size_t)WK * (size_t)ntiles * (size_t)TILE_U32;
                const size_t base_off = ((size_t)(kt_base + warp) * (size_t)ntiles + (size_t)nt_base) * (size_t)TILE_U32;
                const uint32_t* gp_row = g_trellis + base_off;
                const uint32_t* up_row = u_trellis + base_off;
                for (int tk = warp; tk < chunk_kt; tk += WK) {
                    const float2 ag0 = __half22float2(xpg[0]), ag1 = __half22float2(xpg[4]);
                    xpg += WK * 8;
                    #pragma unroll 1
                    for (int t = 0; t < WNT; ++t) {
                        if (nt_base + t >= ntiles) break;
                        half2 fg0[2], fg1[2];
                        moe_decode_tile<bits, cb>(gp_row + (size_t)t * (size_t)TILE_U32, sh_tw_g, lane, fg0, fg1);
                        float2 g00 = __half22float2(fg0[0]), g01 = __half22float2(fg0[1]);
                        float2 g10 = __half22float2(fg1[0]), g11 = __half22float2(fg1[1]);
                        const float d0 = fmaf(ag0.x, g00.x, fmaf(ag0.y, g00.y, fmaf(ag1.x, g01.x, ag1.y * g01.y)));
                        const float d1 = fmaf(ag0.x, g10.x, fmaf(ag0.y, g10.y, fmaf(ag1.x, g11.x, ag1.y * g11.y)));
                        #pragma unroll
                        for (int u = 0; u < WNT; ++u) {
                            if (u == t) { acc_g0[u] += d0; acc_g1[u] += d1; }
                        }
                    }
                    const float2 au0 = __half22float2(xpu[0]), au1 = __half22float2(xpu[4]);
                    xpu += WK * 8;
                    #pragma unroll 1
                    for (int t = 0; t < WNT; ++t) {
                        if (nt_base + t >= ntiles) break;
                        half2 fu0[2], fu1[2];
                        moe_decode_tile<bits, cb>(up_row + (size_t)t * (size_t)TILE_U32, sh_tw_u, lane, fu0, fu1);
                        float2 u00 = __half22float2(fu0[0]), u01 = __half22float2(fu0[1]);
                        float2 u10 = __half22float2(fu1[0]), u11 = __half22float2(fu1[1]);
                        const float d0 = fmaf(au0.x, u00.x, fmaf(au0.y, u00.y, fmaf(au1.x, u01.x, au1.y * u01.y)));
                        const float d1 = fmaf(au0.x, u10.x, fmaf(au0.y, u10.y, fmaf(au1.x, u11.x, au1.y * u11.y)));
                        #pragma unroll
                        for (int u = 0; u < WNT; ++u) {
                            if (u == t) { acc_u0[u] += d0; acc_u1[u] += d1; }
                        }
                    }
                    gp_row += row_step;
                    up_row += row_step;
                }
            } else {
                if (g_bpw == 3) {
                    moe_down_shfl_step<3, cb, WNT, WK, false, EVICT_FIRST>(g_trellis, sh_xg, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_g0, acc_g1);
                } else if (g_bpw == 4) {
                    moe_down_shfl_step<4, cb, WNT, WK, false, EVICT_FIRST>(g_trellis, sh_xg, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_g0, acc_g1);
                } else if (g_bpw == 2) {
                    moe_down_shfl_step<2, cb, WNT, WK, false, EVICT_FIRST>(g_trellis, sh_xg, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_g0, acc_g1);
                } else if (g_bpw == 6) {
                    moe_down_shfl_step<6, cb, WNT, WK, false, EVICT_FIRST>(g_trellis, sh_xg, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_g0, acc_g1);
                }
                if (u_bpw == 3) {
                    moe_down_shfl_step<3, cb, WNT, WK, false, EVICT_FIRST>(u_trellis, sh_xu, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_u0, acc_u1);
                } else if (u_bpw == 4) {
                    moe_down_shfl_step<4, cb, WNT, WK, false, EVICT_FIRST>(u_trellis, sh_xu, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_u0, acc_u1);
                } else if (u_bpw == 2) {
                    moe_down_shfl_step<2, cb, WNT, WK, false, EVICT_FIRST>(u_trellis, sh_xu, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_u0, acc_u1);
                } else if (u_bpw == 6) {
                    moe_down_shfl_step<6, cb, WNT, WK, false, EVICT_FIRST>(u_trellis, sh_xu, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc_u0, acc_u1);
                }
            }
            if (k0 + CHUNK_K < hidden_dim) __syncthreads();
        }

        if constexpr (bits == 3 || bits < 0) {
            __syncthreads();
        }
        int col_in_tile = lane >> 2;
        #pragma unroll
        for (int t = 0; t < WNT; ++t) {
            float sg0 = acc_g0[t], sg1 = acc_g1[t];
            float su0 = acc_u0[t], su1 = acc_u1[t];
            sg0 += __shfl_xor_sync(0xFFFFFFFFu, sg0, 1); sg0 += __shfl_xor_sync(0xFFFFFFFFu, sg0, 2);
            sg1 += __shfl_xor_sync(0xFFFFFFFFu, sg1, 1); sg1 += __shfl_xor_sync(0xFFFFFFFFu, sg1, 2);
            su0 += __shfl_xor_sync(0xFFFFFFFFu, su0, 1); su0 += __shfl_xor_sync(0xFFFFFFFFu, su0, 2);
            su1 += __shfl_xor_sync(0xFFFFFFFFu, su1, 1); su1 += __shfl_xor_sync(0xFFFFFFFFu, su1, 2);
            if (kl == 0) {
                sh_red_g[warp][t * 16 + col_in_tile] = sg0;
                sh_red_g[warp][t * 16 + col_in_tile + 8] = sg1;
                sh_red_u[warp][t * 16 + col_in_tile] = su0;
                sh_red_u[warp][t * 16 + col_in_tile + 8] = su1;
            }
        }
        __syncthreads();
    }

    if (warp == 0) {
        float gv[4];
        moe_finalize_svh_warp(sh_red_g, g_svh, n0, lane, gv);
        for (int c = 0; c < 4; ++c) sh_red_g[0][lane * 4 + c] = gv[c];
    } else if (warp == 1) {
        float uv[4];
        moe_finalize_svh_warp(sh_red_u, u_svh, n0, lane, uv);
        for (int c = 0; c < 4; ++c) sh_red_u[0][lane * 4 + c] = uv[c];
    }
    __syncthreads();

    if (n0 + 128 <= inter_dim) {
        if (warp == 0) {
            int c = lane * 4;
            float g0 = sh_red_g[0][c + 0], g1 = sh_red_g[0][c + 1], g2 = sh_red_g[0][c + 2], g3 = sh_red_g[0][c + 3];
            float u0 = sh_red_u[0][c + 0], u1 = sh_red_u[0][c + 1], u2 = sh_red_u[0][c + 2], u3 = sh_red_u[0][c + 3];
            float o0 = moe_gu_silu(g0) * u0;
            float o1 = moe_gu_silu(g1) * u1;
            float o2 = moe_gu_silu(g2) * u2;
            float o3 = moe_gu_silu(g3) * u3;
            if (d_down_suh != nullptr && d_down_suh[eid] != nullptr) {
                es_half4 sd = ((const es_half4*)((const half*)d_down_suh[eid] + n0))[lane];
                float2 sd0 = __half22float2(sd.x);
                float2 sd1 = __half22float2(sd.y);
                o0 *= sd0.x;
                o1 *= sd0.y;
                o2 *= sd1.x;
                o3 *= sd1.y;
                moe_fwht128_warp(o0, o1, o2, o3, lane);
            }
            es_half4 outv;
            outv.x = __floats2half2_rn(o0, o1);
            outv.y = __floats2half2_rn(o2, o3);
            es_store_128_half_warp(act_buf + (size_t)pair_idx * (size_t)inter_dim + n0, outv, lane);
        }
    } else if (threadIdx.x < 128 && n0 + (int)threadIdx.x < inter_dim) {
        float gv = sh_red_g[0][threadIdx.x];
        float uv = sh_red_u[0][threadIdx.x];
        float silu_g = moe_gu_silu(gv);
        act_buf[(size_t)pair_idx * (size_t)inter_dim + n0 + threadIdx.x] = __float2half_rn(silu_g * uv);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

static int32_t moe_gu_device_sm_count() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    static std::atomic<int32_t> cached[16] = {};
    int32_t c = cached[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        c = (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
            ? (int32_t)sms
            : 128;
        cached[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

template <int bits, int cb, bool EVICT_FIRST>
static cudaError_t launch_moe_gu_decode_evict(
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh = nullptr)
{
    if (top_k <= 0 || top_k > 65535 || rows <= 0 || rows > 65535) return cudaErrorInvalidValue;
    const int64_t gu_nblocks = ((int64_t)inter_dim + 127) / 128;
    const int64_t gu_sk_nblocks = ((int64_t)inter_dim + 63) / 64;
    const int64_t base_ctas = gu_nblocks * (int64_t)top_k * (int64_t)rows;
    if (gu_sk_nblocks * (int64_t)top_k * (int64_t)rows * 2 >= 376 && base_ctas <= MOE_GU_SPLITK_DONE_CAP &&
        hidden_dim >= 512 && (hidden_dim & 127) == 0 &&
        (int64_t)rows * 2 <= 65535 &&
        (size_t)rows * (size_t)top_k * 2 * (size_t)inter_dim <= MOE_SPLITK_PARTIALS_CAP) {
        constexpr int SPLIT_K = 1;
        es_internal::MoeStaticBufs sbufs{};
        if (!es_internal::get_moe_static_bufs_stream(&sbufs, stream)) return cudaErrorInvalidSymbol;
        int* d_done = moe_gu_get_splitk_done_stream(stream);
        if (!d_done) return cudaErrorMemoryAllocation;
        float* d_partials = sbufs.splitk_partials;

        dim3 sk_grid((unsigned)gu_sk_nblocks, (unsigned)top_k, (unsigned)(rows * SPLIT_K * 2));
        return es_internal::launch_kernel_pdl(
            moe_exl3_gate_up_splitk_kernel<bits, cb, SPLIT_K, EVICT_FIRST>,
            sk_grid, dim3(256, 1, 1), 0, stream,
            hidden_f16, d_expert_ids, d_weights,
            d_gate_trellis, d_gate_suh, d_gate_svh,
            d_up_trellis, d_up_suh, d_up_svh,
            d_partials, d_done, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
    }
    const int64_t num_sms = moe_gu_device_sm_count();
    const int64_t sk2_ctas = gu_sk_nblocks * (int64_t)top_k * (int64_t)rows * 4;
    const bool prefer_sk4_high_sm =
        (num_sms >= 160 && sk2_ctas < num_sms * 2 && base_ctas <= 256 &&
         hidden_dim >= 512 && (hidden_dim & 127) == 0 &&
         (size_t)rows * (size_t)top_k * 4 * 2 * (size_t)inter_dim <= MOE_SPLITK_PARTIALS_CAP);
    if (!prefer_sk4_high_sm && base_ctas >= 32 && base_ctas <= 1024 && hidden_dim >= 1024 && (hidden_dim & 127) == 0 &&
        (int64_t)rows * 4 <= 65535 &&
        (size_t)rows * (size_t)top_k * 2 * 2 * (size_t)inter_dim <= MOE_SPLITK_PARTIALS_CAP) {
        constexpr int SPLIT_K = 2;
        es_internal::MoeStaticBufs sbufs{};
        if (!es_internal::get_moe_static_bufs_stream(&sbufs, stream)) return cudaErrorInvalidSymbol;
        int* d_done = moe_gu_get_splitk_done_stream(stream);
        if (!d_done) return cudaErrorMemoryAllocation;
        float* d_partials = sbufs.splitk_partials;

        dim3 sk_grid((unsigned)gu_sk_nblocks, (unsigned)top_k, (unsigned)(rows * SPLIT_K * 2));
        return es_internal::launch_kernel_pdl(
            moe_exl3_gate_up_splitk_kernel<bits, cb, SPLIT_K, EVICT_FIRST>,
            sk_grid, dim3(256, 1, 1), 0, stream,
            hidden_f16, d_expert_ids, d_weights,
            d_gate_trellis, d_gate_suh, d_gate_svh,
            d_up_trellis, d_up_suh, d_up_svh,
            d_partials, d_done, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
    }
    constexpr int SPLIT_K = 4;
    size_t need_floats = (size_t)rows * (size_t)top_k * (size_t)SPLIT_K * 2 * (size_t)inter_dim;
    if (base_ctas <= 256 && hidden_dim >= 512 && (hidden_dim & 127) == 0 &&
        (int64_t)rows * 8 <= 65535 && need_floats <= MOE_SPLITK_PARTIALS_CAP) {
        es_internal::MoeStaticBufs sbufs{};
        if (!es_internal::get_moe_static_bufs_stream(&sbufs, stream)) return cudaErrorInvalidSymbol;
        int* d_done = moe_gu_get_splitk_done_stream(stream);
        if (!d_done) return cudaErrorMemoryAllocation;
        float* d_partials = sbufs.splitk_partials;

        dim3 sk_grid((unsigned)gu_sk_nblocks, (unsigned)top_k, (unsigned)(rows * SPLIT_K * 2));
        return es_internal::launch_kernel_pdl(
            moe_exl3_gate_up_splitk_kernel<bits, cb, SPLIT_K, EVICT_FIRST>,
            sk_grid, dim3(256, 1, 1), 0, stream,
            hidden_f16, d_expert_ids, d_weights,
            d_gate_trellis, d_gate_suh, d_gate_svh,
            d_up_trellis, d_up_suh, d_up_svh,
            d_partials, d_done, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
    }
    dim3 gu_grid((unsigned)gu_nblocks, (unsigned)top_k, (unsigned)rows);
    return es_internal::launch_kernel_pdl(
        moe_exl3_gate_up_swiglu_kernel<bits, cb, EVICT_FIRST>,
        gu_grid, dim3(256, 1, 1), 0, stream,
        hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
}

template <int bits, int cb>
static cudaError_t launch_moe_gu_decode_bits(
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh = nullptr)
{
    if (rows <= 4) {
        return launch_moe_gu_decode_evict<bits, cb, true>(
            stream, hidden_f16, d_expert_ids, d_weights,
            d_gate_trellis, d_gate_suh, d_gate_svh,
            d_up_trellis, d_up_suh, d_up_svh,
            act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
    }
    return launch_moe_gu_decode_evict<bits, cb, false>(
        stream, hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
}

template <int cb>
static cudaError_t launch_moe_gu_decode_cb(
    int32_t bits, cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh = nullptr)
{
    switch (bits) {
        case -1: return launch_moe_gu_decode_bits<-1, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
        case 0: return launch_moe_gu_decode_bits<0, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
        case 1: return launch_moe_gu_decode_bits<1, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, nullptr, nullptr, d_down_suh);
        case 2: return launch_moe_gu_decode_bits<2, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, nullptr, nullptr, d_down_suh);
        case 3: return launch_moe_gu_decode_bits<3, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, nullptr, nullptr, d_down_suh);
        case 4: return launch_moe_gu_decode_bits<4, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, nullptr, nullptr, d_down_suh);
        case 5: return launch_moe_gu_decode_bits<5, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, nullptr, nullptr, d_down_suh);
        case 6: return launch_moe_gu_decode_bits<6, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, nullptr, nullptr, d_down_suh);
        case 7: return launch_moe_gu_decode_bits<7, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, nullptr, nullptr, d_down_suh);
        case 8: return launch_moe_gu_decode_bits<8, cb>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, nullptr, nullptr, d_down_suh);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

namespace es_internal {

cudaError_t launch_moe_gu_splitk_finalize(
    int32_t split_k,
    cudaStream_t stream,
    dim3 fin_grid,
    const float* partials,
    const int32_t* d_expert_ids,
    const float* d_weights,
    const void* const* d_gate_svh,
    const void* const* d_up_svh,
    half* act_buf,
    int32_t inter_dim,
    int32_t top_k)
{
    if (split_k == 2) {
        return launch_kernel_pdl(
            moe_exl3_gate_up_splitk_finalize_kernel<2>,
            fin_grid, dim3(64, 1, 1), 0, stream,
            partials, d_expert_ids, d_weights,
            d_gate_svh, d_up_svh, act_buf, inter_dim, top_k, (const void* const*)nullptr);
    }
    if (split_k == 4) {
        return launch_kernel_pdl(
            moe_exl3_gate_up_splitk_finalize_kernel<4>,
            fin_grid, dim3(64, 1, 1), 0, stream,
            partials, d_expert_ids, d_weights,
            d_gate_svh, d_up_svh, act_buf, inter_dim, top_k, (const void* const*)nullptr);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_moe_gu_decode(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh)
{
    switch (cb) {
        case 0: return launch_moe_gu_decode_cb<0>(bits, stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
        case 1: return launch_moe_gu_decode_cb<1>(bits, stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
        case 2: return launch_moe_gu_decode_cb<2>(bits, stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, d_down_suh);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch_moe_gu_decode(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw)
{
    return launch_moe_gu_decode(
        bits, cb, stream, hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, rows, hidden_dim, inter_dim, top_k,
        d_gate_bpw, d_up_bpw, nullptr);
}

}  // namespace es_internal
