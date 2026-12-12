#include "moe/moe_common.cuh"
#include <mutex>

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t moe_dn_pdl_prefetch_u4(const uint32_t* ptr, uint64_t l2_pol) {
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

static float* get_dn_det_scratch(size_t need_floats, cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    static std::mutex mu;
    static float* ptrs[16] = {};
    static size_t caps[16] = {};
    std::lock_guard<std::mutex> lock(mu);
    if (caps[dev] >= need_floats && ptrs[dev] != nullptr) {
        return ptrs[dev];
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    if (ptrs[dev] != nullptr) {
        cudaFree(ptrs[dev]);
        ptrs[dev] = nullptr;
        caps[dev] = 0;
    }
    size_t alloc_floats = need_floats < 131072u ? 131072u : need_floats;
    float* p = nullptr;
    if (cudaMalloc(&p, alloc_floats * sizeof(float)) != cudaSuccess) {
        return nullptr;
    }
    ptrs[dev] = p;
    caps[dev] = alloc_floats;
    return p;
}

__global__ __launch_bounds__(128)
void moe_dn_det_reduce_to_f32_kernel(
    const float* __restrict__ det_partials,
    float* __restrict__ out_f32,
    int32_t hidden_dim,
    int32_t dn_nchunks,
    int32_t total_contributors)
{
    const int nb = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int col = nb * 128 + (int)threadIdx.x;
    if (col >= hidden_dim) return;

    const int64_t chunk_base = ((int64_t)r * dn_nchunks + nb) * total_contributors * 128 + (int)threadIdx.x;
    float sum = 0.0f;
    for (int c = 0; c < total_contributors; ++c) {
        sum += __ldcg(det_partials + chunk_base + (int64_t)c * 128);
    }
    out_f32[(int64_t)r * hidden_dim + col] = sum;
}

template <int cb, bool HALF_H2 = false, bool EVICT_FIRST = false>
__device__ __forceinline__ void moe_dn_b3_wnt8_pipelined(
    const uint32_t* __restrict__ d_trellis,
    const half2* __restrict__ sh_x,
    int kt_base,
    int chunk_kt,
    int nt_base,
    int ntiles,
    int warp,
    int lane,
    int kl,
    float acc0[8],
    float acc1[8])
{
    constexpr int WK = 8;
    constexpr int WNT = 8;
    constexpr int B_TILE_U32 = 24;
    const int my_kt = (chunk_kt - warp + WK - 1) / WK;
    if (my_kt <= 0) return;

    if (nt_base + WNT > ntiles) {
        moe_down_shfl_step<3, cb, WNT, WK, false, EVICT_FIRST>(
            d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
        return;
    }

    const uint32_t step_u32 = (uint32_t)(WK * ntiles * B_TILE_U32);
    const uint32_t* tp = d_trellis + ((size_t)(kt_base + warp) * ntiles + nt_base) * B_TILE_U32;

    const half2 z2 = __float2half2_rn(0.0f);
    constexpr int H_N = HALF_H2 ? 4 : 8;
    half2 h0[H_N], h1[H_N];
    #pragma unroll
    for (int t = 0; t < H_N; ++t) {
        h0[t] = z2;
        h1[t] = z2;
    }

    const uint64_t l2_pol = EVICT_FIRST ? es_evict_first_policy() : 0ULL;
    uint32_t b0_0 = moe_ld_w<EVICT_FIRST>(tp + 0 * 32 + lane, l2_pol);
    uint32_t b0_1 = moe_ld_w<EVICT_FIRST>(tp + 1 * 32 + lane, l2_pol);
    uint32_t b0_2 = moe_ld_w<EVICT_FIRST>(tp + 2 * 32 + lane, l2_pol);

    for (int i = 0; i < my_kt; ++i) {
        uint32_t b1_0 = moe_ld_w<EVICT_FIRST>(tp + 3 * 32 + lane, l2_pol);
        uint32_t b1_1 = moe_ld_w<EVICT_FIRST>(tp + 4 * 32 + lane, l2_pol);
        uint32_t b1_2 = moe_ld_w<EVICT_FIRST>(tp + 5 * 32 + lane, l2_pol);

        const int tk = warp + i * WK;
        const half2 a0 = sh_x[tk * 8 + kl];
        const half2 a1 = sh_x[tk * 8 + kl + 4];

        {
            uint32_t wt[4];
            es_unpack4_3bpw(b0_0, b0_1, b0_2, lane, wt[0], wt[1], wt[2], wt[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 f0[2], f1[2];
                es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                h0[j] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], h0[j]));
                h1[j] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], h1[j]));
            }
        }

        tp += step_u32;
        if (i + 1 < my_kt) {
            b0_0 = moe_ld_w<EVICT_FIRST>(tp + 0 * 32 + lane, l2_pol);
            b0_1 = moe_ld_w<EVICT_FIRST>(tp + 1 * 32 + lane, l2_pol);
            b0_2 = moe_ld_w<EVICT_FIRST>(tp + 2 * 32 + lane, l2_pol);
        }

        {
            uint32_t wt[4];
            es_unpack4_3bpw(b1_0, b1_1, b1_2, lane, wt[0], wt[1], wt[2], wt[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 f0[2], f1[2];
                es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                if constexpr (HALF_H2) {
                    const float2 fp0 = __half22float2(__hfma2(a0, f0[0], __hmul2(a1, f0[1])));
                    const float2 fp1 = __half22float2(__hfma2(a0, f1[0], __hmul2(a1, f1[1])));
                    acc0[4 + j] += fp0.x + fp0.y;
                    acc1[4 + j] += fp1.x + fp1.y;
                } else {
                    h0[4 + j] = __hfma2(a0, f0[0], __hfma2(a1, f0[1], h0[4 + j]));
                    h1[4 + j] = __hfma2(a0, f1[0], __hfma2(a1, f1[1], h1[4 + j]));
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < H_N; ++t) {
        const float2 fp0 = __half22float2(h0[t]);
        const float2 fp1 = __half22float2(h1[t]);
        acc0[t] += fp0.x + fp0.y;
        acc1[t] += fp1.x + fp1.y;
    }
}

template <int bits, int cb, int SPLIT_K = 1, bool EVICT_FIRST = false>
__global__ __launch_bounds__(256, (bits == 0 || bits == 3) ? 1 : ((bits == 5 || bits == 2) ? 2 : 3))
void moe_exl3_down_accum_kernel(
    const half* __restrict__ act_buf,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_down_trellis,
    const void* const* __restrict__ d_down_suh,
    const void* const* __restrict__ d_down_svh,
    float* __restrict__ out_f32,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    const uint8_t* __restrict__ d_down_bpw = nullptr,
    half* __restrict__ fused_out_f16 = nullptr,
    int* __restrict__ done_counters = nullptr,
    float* __restrict__ det_partials = nullptr)
{
    constexpr int WK = 8;
    constexpr int WNT = 8;
    constexpr int CHUNK_K = 640;
    [[maybe_unused]] constexpr int TILE_U32 = 8 * bits;
    (void)out_f32;

    const int nb = (int)blockIdx.x;
    const int k = (int)blockIdx.y;
    const int sk = (SPLIT_K > 1) ? ((int)blockIdx.z % SPLIT_K) : 0;
    const int r = (SPLIT_K > 1) ? ((int)blockIdx.z / SPLIT_K) : (int)blockIdx.z;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int kl = lane & 3;
    const int nt_base = nb * WNT;
    const int ntiles = hidden_dim >> 4;
    const int64_t rk_idx = (int64_t)r * top_k + k;

    int k_start = 0;
    int k_end = inter_dim;
    if constexpr (SPLIT_K > 1) {
        int total_h128 = inter_dim >> 7;
        int h128_per_sk = (total_h128 + SPLIT_K - 1) / SPLIT_K;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > inter_dim) k_end = inter_dim;
    }

    const int total_contributors = top_k * SPLIT_K;
    const int contrib_idx = k * SPLIT_K + sk;
    const int dn_nchunks = (hidden_dim + 127) >> 7;

    __shared__ half2 sh_x[CHUNK_K / 2];
    __shared__ float sh_red[WK][128];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    [[maybe_unused]] uint32_t pf_tag = 0u;
    {
        const uint32_t* pf_ptr = (const uint32_t*)d_down_trellis[0];
        if (pf_ptr != nullptr && (((uintptr_t)pf_ptr) & 15u) == 0u &&
            (bits > 0 || d_down_bpw != nullptr)) {
            const int pf_bpw = (bits > 0) ? bits : (int)d_down_bpw[0];
            const size_t tile_u32 = (size_t)(8 * pf_bpw);
            const size_t total_u4 = ((size_t)(inter_dim >> 4) * (size_t)ntiles * tile_u32) >> 2;
            const size_t base_u4 = (((size_t)((k_start >> 4) + warp) * (size_t)ntiles + (size_t)nt_base) * tile_u32) >> 2;
            const size_t idx_u4 = base_u4 + (size_t)lane;
            if (idx_u4 < total_u4) {
                pf_tag = moe_dn_pdl_prefetch_u4(pf_ptr + (idx_u4 << 2), es_evict_first_policy());
            }
        }
    }
#endif

    es_internal::es_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (__builtin_expect(hidden_dim < 0, 0)) {
        det_partials[threadIdx.x] = __uint_as_float(pf_tag);
    }
#endif

    int32_t eid = d_expert_ids[rk_idx];
    float rw = d_weights[rk_idx];
    const bool active = (eid >= 0 && rw != 0.0f);
    if (!active && !fused_out_f16 && det_partials == nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    if (active && k_start < k_end) {
        const uint32_t* d_trellis_hoist = (bits > 0) ? (const uint32_t*)d_down_trellis[eid] : nullptr;
        float acc0[WNT] = {}, acc1[WNT] = {};

        for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
            int chunk_len = k_end - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

            {
                const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;
                const half* a_row = act_buf + ((int64_t)r * top_k + k) * inter_dim;
                moe_load_had_chunk(a_row, d_suh, sh_x, k0, chunk_len, warp, WK, lane);
            }
            __syncthreads();

            const uint32_t* d_trellis = (bits > 0) ? d_trellis_hoist : (const uint32_t*)d_down_trellis[eid];
            [[maybe_unused]] const int d_bpw = (bits > 0) ? bits : (int)d_down_bpw[eid];
            int kt_base = k0 >> 4;
            int chunk_kt = chunk_len >> 4;

            if constexpr (bits == 3) {
                moe_dn_b3_wnt8_pipelined<cb, false, EVICT_FIRST>(
                    d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
            } else if constexpr (bits >= 1 && bits <= 5) {
                constexpr bool H2_DN = (bits != 5);
                moe_down_shfl_step<bits, cb, WNT, WK, H2_DN, EVICT_FIRST>(
                    d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
            } else if constexpr (bits > 5) {
                for (int tk = warp; tk < chunk_kt; tk += WK) {
                    float2 a0f = __half22float2(sh_x[tk * 8 + kl]);
                    float2 a1f = __half22float2(sh_x[tk * 8 + kl + 4]);
                    int kt = kt_base + tk;
                    #pragma unroll
                    for (int t = 0; t < WNT; ++t) {
                        int nt = nt_base + t;
                        if (nt >= ntiles) break;
                        size_t tile_off = ((size_t)kt * ntiles + nt) * TILE_U32;
                        half2 f0[2], f1[2];
                        moe_decode_tile<bits, cb>(d_trellis + tile_off, reinterpret_cast<uint32_t*>(sh_red[warp]), lane, f0, f1);
                        float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                        float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                        acc0[t] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[t]))));
                        acc1[t] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[t]))));
                    }
                }
            } else {
                if (d_bpw == 3) {
                    moe_dn_b3_wnt8_pipelined<cb, true, EVICT_FIRST>(
                        d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (d_bpw == 4) {
                    moe_down_shfl_step<4, cb, WNT, WK, true, EVICT_FIRST>(
                        d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (d_bpw == 2) {
                    moe_down_shfl_step<2, cb, WNT, WK, false, EVICT_FIRST>(
                        d_trellis, sh_x, kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (d_bpw == 5) {
                    const uint64_t l2_pol = EVICT_FIRST ? es_evict_first_policy() : 0ULL;
                    for (int tk = warp; tk < chunk_kt; tk += WK) {
                        const half2 a0 = sh_x[tk * 8 + kl];
                        const half2 a1 = sh_x[tk * 8 + kl + 4];
                        const int kt = kt_base + tk;
                        #pragma unroll
                        for (int t = 0; t < WNT; ++t) {
                            const int nt = nt_base + t;
                            if (nt >= ntiles) break;
                            const uint32_t* tp = d_trellis + ((size_t)kt * ntiles + nt) * 40;
                            const uint32_t wl = moe_ld_w<EVICT_FIRST>(tp + lane, l2_pol);
                            const uint32_t wh = (lane < 8) ? moe_ld_w<EVICT_FIRST>(tp + 32 + lane, l2_pol) : 0u;
                            half2 f0[2], f1[2];
                            es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
                            const float2 fp0 = __half22float2(__hfma2(a0, f0[0], __hmul2(a1, f0[1])));
                            const float2 fp1 = __half22float2(__hfma2(a0, f1[0], __hmul2(a1, f1[1])));
                            acc0[t] += fp0.x + fp0.y;
                            acc1[t] += fp1.x + fp1.y;
                        }
                    }
                } else {
                    const size_t d_tile_u32 = (size_t)(8 * d_bpw);
                    uint32_t* sh_tw = reinterpret_cast<uint32_t*>(sh_red[warp]);
                    for (int tk = warp; tk < chunk_kt; tk += WK) {
                        float2 a0f = __half22float2(sh_x[tk * 8 + kl]);
                        float2 a1f = __half22float2(sh_x[tk * 8 + kl + 4]);
                        int kt = kt_base + tk;
                        #pragma unroll
                        for (int t = 0; t < WNT; ++t) {
                            int nt = nt_base + t;
                            if (nt >= ntiles) break;
                            size_t tile_off = ((size_t)kt * ntiles + nt) * d_tile_u32;
                            half2 f0[2], f1[2];
                            moe_decode_tile_slow<cb>(d_bpw, d_trellis + tile_off, sh_tw, lane, f0, f1);
                            float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                            float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                            acc0[t] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[t]))));
                            acc1[t] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[t]))));
                        }
                    }
                }
            }
            if (k0 + CHUNK_K < k_end) __syncthreads();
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

        if (warp == 0) {
            const int32_t eid_out = d_expert_ids[(int64_t)r * top_k + k];
            const half* d_svh = d_down_svh ? (const half*)d_down_svh[eid_out] : nullptr;
            const float rw_out = d_weights[(int64_t)r * top_k + k];
            const int n0 = nb * 128;
            float dv[4];
            moe_finalize_svh_warp(sh_red, d_svh, n0, lane, dv);
            const int64_t slot_off = (((int64_t)r * dn_nchunks + nb) * total_contributors + contrib_idx) * 128;
            if (n0 + 128 <= hidden_dim) {
                float* p_slot = det_partials + slot_off + lane * 4;
                *reinterpret_cast<float4*>(p_slot) = make_float4(
                    rw_out * dv[0], rw_out * dv[1], rw_out * dv[2], rw_out * dv[3]);
            } else {
                const int c0 = n0 + lane * 4;
                if (c0 + 0 < hidden_dim) det_partials[slot_off + lane * 4 + 0] = rw_out * dv[0];
                if (c0 + 1 < hidden_dim) det_partials[slot_off + lane * 4 + 1] = rw_out * dv[1];
                if (c0 + 2 < hidden_dim) det_partials[slot_off + lane * 4 + 2] = rw_out * dv[2];
                if (c0 + 3 < hidden_dim) det_partials[slot_off + lane * 4 + 3] = rw_out * dv[3];
            }
        }
    } else if (warp == 0) {
        const int n0 = nb * 128;
        const int64_t slot_off = (((int64_t)r * dn_nchunks + nb) * total_contributors + contrib_idx) * 128;
        if (n0 + 128 <= hidden_dim) {
            float* p_slot = det_partials + slot_off + lane * 4;
            *reinterpret_cast<float4*>(p_slot) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            const int c0 = n0 + lane * 4;
            if (c0 + 0 < hidden_dim) det_partials[slot_off + lane * 4 + 0] = 0.0f;
            if (c0 + 1 < hidden_dim) det_partials[slot_off + lane * 4 + 1] = 0.0f;
            if (c0 + 2 < hidden_dim) det_partials[slot_off + lane * 4 + 2] = 0.0f;
            if (c0 + 3 < hidden_dim) det_partials[slot_off + lane * 4 + 3] = 0.0f;
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif

    if (fused_out_f16 != nullptr && done_counters != nullptr) {
        if (warp == 0) {
            const int n0 = nb * 128;
            __threadfence();
            __syncwarp();
            const int slot = r * MOE_DECODE_DONE_CHUNKS + nb;
            int arrived = 0;
            if (lane == 0) {
                arrived = atomicAdd(&done_counters[slot], 1);
            }
            const bool is_last = (__shfl_sync(0xFFFFFFFFu, arrived, 0) == total_contributors - 1);
            if (is_last) {
                const int64_t chunk_base = ((int64_t)r * dn_nchunks + nb) * total_contributors * 128 + lane * 4;
                if (n0 + 128 <= hidden_dim) {
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int c = 0; c < total_contributors; ++c) {
                        const float4 v = __ldcg(reinterpret_cast<const float4*>(
                            det_partials + chunk_base + (int64_t)c * 128));
                        acc.x += v.x;
                        acc.y += v.y;
                        acc.z += v.z;
                        acc.w += v.w;
                    }
                    es_half4 h;
                    h.x = __floats2half2_rn(acc.x, acc.y);
                    h.y = __floats2half2_rn(acc.z, acc.w);
                    es_store_128_half_warp(&fused_out_f16[(int64_t)r * hidden_dim + n0], h, lane);
                } else if (n0 + lane * 4 < hidden_dim) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    const int c0 = n0 + lane * 4;
                    for (int c = 0; c < total_contributors; ++c) {
                        const float* src = det_partials + chunk_base + (int64_t)c * 128;
                        if (c0 + 0 < hidden_dim) a0 += __ldcg(src + 0);
                        if (c0 + 1 < hidden_dim) a1 += __ldcg(src + 1);
                        if (c0 + 2 < hidden_dim) a2 += __ldcg(src + 2);
                        if (c0 + 3 < hidden_dim) a3 += __ldcg(src + 3);
                    }
                    half* dst = &fused_out_f16[(int64_t)r * hidden_dim + c0];
                    if (c0 + 4 <= hidden_dim && ((((uintptr_t)dst) & 7) == 0)) {
                        es_half4 h;
                        h.x = __floats2half2_rn(a0, a1);
                        h.y = __floats2half2_rn(a2, a3);
                        *reinterpret_cast<es_half4*>(dst) = h;
                    } else {
                        if (c0 + 0 < hidden_dim) dst[0] = __float2half_rn(a0);
                        if (c0 + 1 < hidden_dim) dst[1] = __float2half_rn(a1);
                        if (c0 + 2 < hidden_dim) dst[2] = __float2half_rn(a2);
                        if (c0 + 3 < hidden_dim) dst[3] = __float2half_rn(a3);
                    }
                }
                __syncwarp();
                __threadfence();
                if (lane == 0) {
                    atomicExch(&done_counters[slot], 0);
                }
                __threadfence();
            }
        }
    }
}

template <int bits, int cb, int SPLIT_K, bool EVICT_FIRST>
static cudaError_t launch_moe_dn_decode_evict(
    cudaStream_t stream,
    dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* fused_out_f16,
    int* done_counters,
    float* det_partials)
{
    return es_internal::launch_kernel_pdl(
        moe_exl3_down_accum_kernel<bits, cb, SPLIT_K, EVICT_FIRST>,
        dn_grid, dim3(256, 1, 1), 0, stream,
        act_buf, d_expert_ids, d_weights,
        d_down_trellis, d_down_suh, d_down_svh,
        d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw,
        fused_out_f16, done_counters, det_partials);
}

template <int bits, int cb, int SPLIT_K = 1>
static cudaError_t launch_moe_dn_decode_bits(
    cudaStream_t stream,
    dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* fused_out_f16 = nullptr,
    int* done_counters = nullptr,
    float* det_partials = nullptr)
{
    if (dn_grid.z <= (unsigned)(4 * SPLIT_K)) {
        return launch_moe_dn_decode_evict<bits, cb, SPLIT_K, true>(
            stream, dn_grid, act_buf, d_expert_ids, d_weights,
            d_down_trellis, d_down_suh, d_down_svh,
            d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw,
            fused_out_f16, done_counters, det_partials);
    }
    return launch_moe_dn_decode_evict<bits, cb, SPLIT_K, false>(
        stream, dn_grid, act_buf, d_expert_ids, d_weights,
        d_down_trellis, d_down_suh, d_down_svh,
        d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw,
        fused_out_f16, done_counters, det_partials);
}

template <int cb, int SPLIT_K>
static cudaError_t launch_moe_dn_decode_cb(
    int32_t bits, cudaStream_t stream, dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* fused_out_f16, int* done_counters, float* det_partials)
{
    switch (bits) {
        case 0: return launch_moe_dn_decode_bits<0, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials);
        case 1: return launch_moe_dn_decode_bits<1, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 2: return launch_moe_dn_decode_bits<2, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 3: return launch_moe_dn_decode_bits<3, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 4: return launch_moe_dn_decode_bits<4, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 5: return launch_moe_dn_decode_bits<5, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 6: return launch_moe_dn_decode_bits<6, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 7: return launch_moe_dn_decode_bits<7, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        case 8: return launch_moe_dn_decode_bits<8, cb, SPLIT_K>(stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, nullptr, fused_out_f16, done_counters, det_partials);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

namespace es_internal {

cudaError_t launch_moe_dn_decode(
    int32_t bits, int32_t cb, int32_t split_k,
    cudaStream_t stream, dim3 dn_grid,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* fused_out_f16, int* done_counters, float* det_partials)
{
    const bool low_occ = (bits == 5 || bits == 3 || (cb == 0 && (bits == 0 || bits == 2)));
    if (low_occ && split_k == 2 && dn_grid.z == 2 && inter_dim <= 640 && ((inter_dim >> 7) & 1) != 0) {
        split_k = 1;
        dn_grid.z = 1;
    }
    const int32_t dn_nchunks = (hidden_dim + 127) >> 7;
    const int32_t rows = (split_k > 1) ? (int32_t)(dn_grid.z / (unsigned)split_k) : (int32_t)dn_grid.z;
    const int32_t total_contributors = top_k * split_k;
    const size_t need_det = (size_t)rows * (size_t)dn_nchunks * (size_t)total_contributors * 128u;
    if (det_partials == nullptr) {
        det_partials = get_dn_det_scratch(need_det, stream);
        if (det_partials == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }

    cudaError_t err = cudaErrorInvalidValue;
    if (split_k == 2) {
        switch (cb) {
            case 0: err = launch_moe_dn_decode_cb<0, 2>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            case 1: err = launch_moe_dn_decode_cb<1, 2>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            case 2: err = launch_moe_dn_decode_cb<2, 2>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            default: return cudaErrorInvalidValue;
        }
    } else if (split_k == 1) {
        switch (cb) {
            case 0: err = launch_moe_dn_decode_cb<0, 1>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            case 1: err = launch_moe_dn_decode_cb<1, 1>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            case 2: err = launch_moe_dn_decode_cb<2, 1>(bits, stream, dn_grid, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
            default: return cudaErrorInvalidValue;
        }
    }
    if (err != cudaSuccess) return err;

    if (fused_out_f16 == nullptr || done_counters == nullptr) {
        dim3 red_grid((unsigned)dn_nchunks, (unsigned)rows, 1u);
        moe_dn_det_reduce_to_f32_kernel<<<red_grid, 128, 0, stream>>>(
            det_partials, d_out_f32, hidden_dim, dn_nchunks, total_contributors);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

}  // namespace es_internal
