#include "moe/moe_common.cuh"
#include "common/es_l2_hint.cuh"
#include <atomic>
#include <mutex>

namespace {

static float* get_ballot_dn_det_scratch(size_t need_floats, cudaStream_t stream) {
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
void moe_ballot_dn_det_reduce_f32_kernel(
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

static std::atomic<int32_t> g_moe_ballot_verify_enabled{0};

constexpr int32_t MOE_BALLOT_MAX_SLOTS = 128;

__device__ __forceinline__ bool moe_ballot_claim_slots(
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    int32_t total_slots,
    int32_t my_slot,
    int32_t lane,
    int32_t& out_eid,
    int32_t* sh_slots,
    int32_t& sh_cnt)
{
    const int32_t my_eid = d_expert_ids[my_slot];
    const float my_w = d_weights[my_slot];
    if (my_eid < 0 || my_w == 0.0f) return false;

    uint32_t m0 = 0u;
    uint32_t m1 = 0u;
    uint32_t m2 = 0u;
    uint32_t m3 = 0u;
    {
        const int s0 = lane;
        const bool eq0 = (s0 < total_slots) && (d_expert_ids[s0] == my_eid) && (d_weights[s0] != 0.0f);
        m0 = __ballot_sync(0xffffffffu, eq0);
        if (total_slots > 32) {
            const int s1 = lane + 32;
            const bool eq1 = (s1 < total_slots) && (d_expert_ids[s1] == my_eid) && (d_weights[s1] != 0.0f);
            m1 = __ballot_sync(0xffffffffu, eq1);
        }
        if (total_slots > 64) {
            const int s2 = lane + 64;
            const bool eq2 = (s2 < total_slots) && (d_expert_ids[s2] == my_eid) && (d_weights[s2] != 0.0f);
            m2 = __ballot_sync(0xffffffffu, eq2);
        }
        if (total_slots > 96) {
            const int s3 = lane + 96;
            const bool eq3 = (s3 < total_slots) && (d_expert_ids[s3] == my_eid) && (d_weights[s3] != 0.0f);
            m3 = __ballot_sync(0xffffffffu, eq3);
        }
    }

    const int32_t first_slot =
        m0 ? (__ffs((int)m0) - 1)
           : (m1 ? (32 + __ffs((int)m1) - 1)
                 : (m2 ? (64 + __ffs((int)m2) - 1)
                       : (m3 ? (96 + __ffs((int)m3) - 1) : -1)));
    if (first_slot != my_slot) return false;

    if (threadIdx.x == 0) {
        int32_t cnt = 0;
        uint32_t w = m0;
        while (w) {
            int b = __ffs((int)w) - 1;
            sh_slots[cnt++] = b;
            w &= (w - 1u);
        }
        w = m1;
        while (w) {
            int b = __ffs((int)w) - 1;
            sh_slots[cnt++] = 32 + b;
            w &= (w - 1u);
        }
        w = m2;
        while (w) {
            int b = __ffs((int)w) - 1;
            sh_slots[cnt++] = 64 + b;
            w &= (w - 1u);
        }
        w = m3;
        while (w) {
            int b = __ffs((int)w) - 1;
            sh_slots[cnt++] = 96 + b;
            w &= (w - 1u);
        }
        sh_cnt = cnt;
    }
    __syncthreads();
    out_eid = my_eid;
    return true;
}

__device__ __forceinline__ void moe_ballot_finalize_svh_wk4(
    const float sh_red[4][128],
    const half* __restrict__ svh,
    int32_t n0,
    int32_t lane,
    float out_vals[4])
{
    constexpr float r_scale = 0.088388347648f;
    const int c = lane * 4;
    float v0 = sh_red[0][c + 0] + sh_red[1][c + 0] + sh_red[2][c + 0] + sh_red[3][c + 0];
    float v1 = sh_red[0][c + 1] + sh_red[1][c + 1] + sh_red[2][c + 1] + sh_red[3][c + 1];
    float v2 = sh_red[0][c + 2] + sh_red[1][c + 2] + sh_red[2][c + 2] + sh_red[3][c + 2];
    float v3 = sh_red[0][c + 3] + sh_red[1][c + 3] + sh_red[2][c + 3] + sh_red[3][c + 3];
    if (svh) {
        moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
        es_half4 sc = ((const es_half4*)(svh + n0))[lane];
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        v0 *= sc0.x;
        v1 *= sc0.y;
        v2 *= sc1.x;
        v3 *= sc1.y;
    }
    out_vals[0] = v0;
    out_vals[1] = v1;
    out_vals[2] = v2;
    out_vals[3] = v3;
}

template <int B, int cb, int MAX_M, int CHUNK_H2, int WK, bool USE_H2_ACC>
__device__ __forceinline__ void moe_ballot_shfl_loop(
    const uint32_t* __restrict__ trellis,
    const half2 sh_x[MAX_M][CHUNK_H2],
    int cnt,
    int kt_base,
    int chunk_kt,
    int nt_base,
    int ntiles,
    int wk,
    int lane,
    int kl,
    float acc0[MAX_M][4],
    float acc1[MAX_M][4])
{
    constexpr int WNT = 4;
    constexpr int B_TILE_U32 = 8 * B;
    const int my_kt = (chunk_kt - wk + WK - 1) / WK;
    if (my_kt <= 0) return;

    if (cnt == 1) {
        moe_chunk_shfl_loop<B, cb, WNT, WK, USE_H2_ACC>(
            trellis, sh_x[0], kt_base, chunk_kt, nt_base, ntiles, wk, lane, kl, acc0[0], acc1[0]);
        return;
    }

    const size_t slice_stride = (size_t)ntiles * B_TILE_U32;
    const uint32_t* bp = trellis + ((size_t)(kt_base + wk) * ntiles + nt_base) * B_TILE_U32;
    const size_t step_u32 = (size_t)WK * slice_stride;
    const uint64_t l2_pol = es_evict_first_policy();

    const half2 z2 = __float2half2_rn(0.0f);
    half2 h0[USE_H2_ACC ? MAX_M : 1][USE_H2_ACC ? WNT : 1];
    half2 h1[USE_H2_ACC ? MAX_M : 1][USE_H2_ACC ? WNT : 1];
    if constexpr (USE_H2_ACC) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                h0[m][t] = z2;
                h1[m][t] = z2;
            }
        }
    }

    auto accum_m = [&](int t, const half2 f0[2], const half2 f1[2],
                       const half2 ax0[MAX_M], const half2 ax1[MAX_M]) {
        if constexpr (USE_H2_ACC) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < cnt) {
                    h0[m][t] = __hfma2(ax0[m], f0[0], __hfma2(ax1[m], f0[1], h0[m][t]));
                    h1[m][t] = __hfma2(ax0[m], f1[0], __hfma2(ax1[m], f1[1], h1[m][t]));
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < cnt) {
                    const half2 p0 = __hfma2(ax0[m], f0[0], __hmul2(ax1[m], f0[1]));
                    const half2 p1 = __hfma2(ax0[m], f1[0], __hmul2(ax1[m], f1[1]));
                    const float2 fp0 = __half22float2(p0);
                    const float2 fp1 = __half22float2(p1);
                    acc0[m][t] += fp0.x + fp0.y;
                    acc1[m][t] += fp1.x + fp1.y;
                }
            }
        }
    };

    auto flush_h2 = [&]() {
        if constexpr (USE_H2_ACC) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < cnt) {
                    #pragma unroll
                    for (int t = 0; t < WNT; ++t) {
                        const float2 fp0 = __half22float2(h0[m][t]);
                        const float2 fp1 = __half22float2(h1[m][t]);
                        acc0[m][t] += fp0.x + fp0.y;
                        acc1[m][t] += fp1.x + fp1.y;
                        h0[m][t] = z2;
                        h1[m][t] = z2;
                    }
                }
            }
        }
    };

    if constexpr (B == 3) {
        if (nt_base + WNT <= ntiles) {
            const uint32_t* tp = bp;
            uint32_t r0 = es_ld_evict_first_u32(tp + 0 * 32 + lane, l2_pol);
            uint32_t r1 = es_ld_evict_first_u32(tp + 1 * 32 + lane, l2_pol);
            uint32_t r2 = es_ld_evict_first_u32(tp + 2 * 32 + lane, l2_pol);
            for (int i = 0; i < my_kt; ++i) {
                tp += step_u32;
                uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
                if (i + 1 < my_kt) {
                    n0 = es_ld_evict_first_u32(tp + 0 * 32 + lane, l2_pol);
                    n1 = es_ld_evict_first_u32(tp + 1 * 32 + lane, l2_pol);
                    n2 = es_ld_evict_first_u32(tp + 2 * 32 + lane, l2_pol);
                }
                const int tk = wk + i * WK;
                half2 ax0[MAX_M], ax1[MAX_M];
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < cnt) {
                        ax0[m] = sh_x[m][tk * 8 + kl];
                        ax1[m] = sh_x[m][tk * 8 + kl + 4];
                    }
                }
                uint32_t wt[4];
                es_unpack4_3bpw(r0, r1, r2, lane, wt[0], wt[1], wt[2], wt[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    half2 f0[2], f1[2];
                    es_dq_shfl<3, cb>(wt[j], lane, f0, f1);
                    accum_m(j, f0, f1, ax0, ax1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                if (i + 1 < my_kt) {
                    r0 = n0;
                    r1 = n1;
                    r2 = n2;
                }
            }
            return;
        }
    } else if constexpr (B == 2) {
        if (nt_base + WNT <= ntiles) {
            const uint32_t* tp = bp;
            for (int i = 0; i < my_kt; ++i) {
                const int tk = wk + i * WK;
                half2 ax0[MAX_M], ax1[MAX_M];
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < cnt) {
                        ax0[m] = sh_x[m][tk * 8 + kl];
                        ax1[m] = sh_x[m][tk * 8 + kl + 4];
                    }
                }
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint32_t w0 = es_ld_evict_first_u32(tp + g * 32 + lane, l2_pol);
                    const uint32_t w1 = __shfl_sync(0xffffffffu, w0, (lane + 16) & 31);
                    half2 f0[2], f1[2];
                    es_dq_shfl<2, cb>(w0, lane, f0, f1);
                    accum_m(g * 2 + 0, f0, f1, ax0, ax1);
                    es_dq_shfl<2, cb>(w1, lane, f0, f1);
                    accum_m(g * 2 + 1, f0, f1, ax0, ax1);
                }
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                tp += step_u32;
            }
            return;
        }
    } else if constexpr (B == 5) {
        if (nt_base + WNT <= ntiles) {
            int i0 = (40 * lane + 1269) >> 5;
            if (i0 >= 40) i0 -= 40;
            const int i1 = (i0 == 39) ? 0 : i0 + 1;
            const int i2 = (i1 == 39) ? 0 : i1 + 1;
            const int r_sh = (8 * lane + 21) & 31;
            const uint32_t* tp = bp;
            for (int i = 0; i < my_kt; ++i) {
                const int tk = wk + i * WK;
                half2 ax0[MAX_M], ax1[MAX_M];
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < cnt) {
                        ax0[m] = sh_x[m][tk * 8 + kl];
                        ax1[m] = sh_x[m][tk * 8 + kl + 4];
                    }
                }
                uint32_t cur[5];
                #pragma unroll
                for (int w = 0; w < 5; ++w) cur[w] = es_ld_evict_first_u32(tp + w * 32 + lane, l2_pol);
                half2 f0[2], f1[2];
                moe_dq5_shfl_pair<cb, 0>(cur[0], cur[1], i0, i1, i2, r_sh, f0, f1); accum_m(0, f0, f1, ax0, ax1);
                moe_dq5_shfl_pair<cb, 1>(cur[1], cur[2], i0, i1, i2, r_sh, f0, f1); accum_m(1, f0, f1, ax0, ax1);
                moe_dq5_shfl_pair<cb, 2>(cur[2], cur[3], i0, i1, i2, r_sh, f0, f1); accum_m(2, f0, f1, ax0, ax1);
                moe_dq5_shfl_pair<cb, 3>(cur[3], cur[4], i0, i1, i2, r_sh, f0, f1); accum_m(3, f0, f1, ax0, ax1);
                if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
                tp += step_u32;
            }
            return;
        }
    }

    const uint32_t* tp = bp;
    for (int i = 0; i < my_kt; ++i) {
        const int tk = wk + i * WK;
        half2 ax0[MAX_M], ax1[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < cnt) {
                ax0[m] = sh_x[m][tk * 8 + kl];
                ax1[m] = sh_x[m][tk * 8 + kl + 4];
            }
        }
        #pragma unroll
        for (int t = 0; t < WNT; ++t) {
            if (nt_base + t >= ntiles) break;
            const uint32_t* tpt = tp + (size_t)t * B_TILE_U32;
            half2 f0[2], f1[2];
            if constexpr (B <= 4) {
                const uint32_t wl = (B_TILE_U32 == 32 || lane < B_TILE_U32) ? es_ld_evict_first_u32(tpt + lane, l2_pol) : 0u;
                es_dq_shfl<B, cb>(wl, lane, f0, f1);
            } else {
                const uint32_t wl = es_ld_evict_first_u32(tpt + lane, l2_pol);
                const uint32_t wh = (lane < 8) ? es_ld_evict_first_u32(tpt + 32 + lane, l2_pol) : 0u;
                es_dq5_shfl<cb>(wl, wh, lane, f0, f1);
            }
            accum_m(t, f0, f1, ax0, ax1);
        }
        if ((i & 3) == 3 || i + 1 == my_kt) flush_h2();
        tp += step_u32;
    }
}

template <int bits, int cb, int MAX_M, int CHUNK_H2, int WK, bool USE_H2_ACC>
__device__ __forceinline__ void moe_ballot_accum_chunk(
    const uint32_t* __restrict__ trellis,
    int e_bpw,
    const half2 sh_x[MAX_M][CHUNK_H2],
    uint32_t* sh_tile_warp,
    int cnt,
    int kt_base,
    int chunk_kt,
    int nt_base,
    int ntiles,
    int wk,
    int lane,
    int kl,
    float acc0[MAX_M][4],
    float acc1[MAX_M][4])
{
    if constexpr (bits >= 2 && bits <= 5) {
        moe_ballot_shfl_loop<bits, cb, MAX_M, CHUNK_H2, WK, USE_H2_ACC>(
            trellis, sh_x, cnt, kt_base, chunk_kt, nt_base, ntiles, wk, lane, kl, acc0, acc1);
    } else {
        if (e_bpw == 3) {
            moe_ballot_shfl_loop<3, cb, MAX_M, CHUNK_H2, WK, USE_H2_ACC>(
                trellis, sh_x, cnt, kt_base, chunk_kt, nt_base, ntiles, wk, lane, kl, acc0, acc1);
        } else if (e_bpw == 4) {
            moe_ballot_shfl_loop<4, cb, MAX_M, CHUNK_H2, WK, USE_H2_ACC>(
                trellis, sh_x, cnt, kt_base, chunk_kt, nt_base, ntiles, wk, lane, kl, acc0, acc1);
        } else if (e_bpw == 2) {
            moe_ballot_shfl_loop<2, cb, MAX_M, CHUNK_H2, WK, USE_H2_ACC>(
                trellis, sh_x, cnt, kt_base, chunk_kt, nt_base, ntiles, wk, lane, kl, acc0, acc1);
        } else if (e_bpw == 5) {
            moe_ballot_shfl_loop<5, cb, MAX_M, CHUNK_H2, WK, USE_H2_ACC>(
                trellis, sh_x, cnt, kt_base, chunk_kt, nt_base, ntiles, wk, lane, kl, acc0, acc1);
        } else {
            const size_t tile_u32 = (size_t)(8 * e_bpw);
            for (int tk = wk; tk < chunk_kt; tk += WK) {
                const int kt = kt_base + tk;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int nt = nt_base + t;
                    if (nt >= ntiles) break;
                    const size_t tile_off = ((size_t)kt * ntiles + nt) * tile_u32;
                    half2 f0[2], f1[2];
                    moe_decode_tile_slow<cb>(e_bpw, trellis + tile_off, sh_tile_warp, lane, f0, f1);
                    const float2 w00 = __half22float2(f0[0]);
                    const float2 w01 = __half22float2(f0[1]);
                    const float2 w10 = __half22float2(f1[0]);
                    const float2 w11 = __half22float2(f1[1]);
                    #pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < cnt) {
                            const float2 a0f = __half22float2(sh_x[m][tk * 8 + kl]);
                            const float2 a1f = __half22float2(sh_x[m][tk * 8 + kl + 4]);
                            acc0[m][t] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[m][t]))));
                            acc1[m][t] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[m][t]))));
                        }
                    }
                }
            }
        }
    }
}

// High-parallelism split-K + parallel gate/up ballot kernel:
// Grid: ((inter_dim + 63) / 64, total_slots, SPLIT_K * 2)
// Each CTA handles 64 output cols (WNT=4) with all 8 warps on K (WK=8).
template <int bits, int cb, int MAX_M, int SPLIT_K>
__global__ __launch_bounds__(256, (bits == 0) ? 1 : 2)
void moe_exl3_ballot_gu_splitk_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_gate_trellis,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_up_trellis,
    const void* const* __restrict__ d_up_suh,
    float* __restrict__ partials,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    int32_t fixed_bpw,
    const uint8_t* __restrict__ d_gate_bpw,
    const uint8_t* __restrict__ d_up_bpw)
{
    constexpr int WK = 8;
    constexpr int WNT = 4;
    constexpr int CHUNK_K = 1024;
    constexpr int CHUNK_H2 = CHUNK_K / 2;

    es_internal::es_pdl_wait();

    const int32_t total_slots = rows * top_k;
    const int32_t my_slot = (int32_t)blockIdx.y;
    if (my_slot >= total_slots) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);

    __shared__ int32_t sh_slots[MOE_BALLOT_MAX_SLOTS];
    __shared__ int32_t sh_cnt;
    int32_t eid = -1;
    if (!moe_ballot_claim_slots(
            d_expert_ids, d_weights, total_slots, my_slot, lane, eid, sh_slots, sh_cnt)) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    const int nb = (int)blockIdx.x;
    const int rz = (int)blockIdx.z;
    const int proj = rz & 1;
    const int sk = rz >> 1;
    const int kl = lane & 3;
    const int col_in_tile = lane >> 2;
    const int n0 = nb * 64;
    const int nt_base = nb * WNT;
    const int ntiles = inter_dim >> 4;
    const int cnt = sh_cnt;

    const uint32_t* w_trellis = (const uint32_t*)(proj ? d_up_trellis[eid] : d_gate_trellis[eid]);
    const void* const* d_suh_arr = proj ? d_up_suh : d_gate_suh;
    const half* w_suh = d_suh_arr ? (const half*)d_suh_arr[eid] : nullptr;
    const int e_bpw = (bits > 0) ? bits : (proj ? (d_up_bpw ? (int)d_up_bpw[eid] : fixed_bpw)
                                                : (d_gate_bpw ? (int)d_gate_bpw[eid] : fixed_bpw));

    const int total_h128 = hidden_dim >> 7;
    const int h128_per_sk = (total_h128 + SPLIT_K - 1) / SPLIT_K;
    const int k_start = (sk * h128_per_sk) << 7;
    int k_end = ((sk + 1) * h128_per_sk) << 7;
    if (k_end > hidden_dim) k_end = hidden_dim;

    __shared__ int32_t sh_rows[MAX_M];
    __shared__ half2 sh_x[MAX_M][CHUNK_H2];
    __shared__ float sh_red[WK][64];

    uint32_t* sh_tw = reinterpret_cast<uint32_t*>(sh_red[warp]);

    for (int m_base = 0; m_base < cnt; m_base += MAX_M) {
        const int cur_cnt = (cnt - m_base < MAX_M) ? (cnt - m_base) : MAX_M;
        if ((int)threadIdx.x < cur_cnt) {
            sh_rows[threadIdx.x] = sh_slots[m_base + threadIdx.x] / top_k;
        }
        __syncthreads();

        float acc0[MAX_M][WNT];
        float acc1[MAX_M][WNT];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                acc0[m][t] = 0.0f;
                acc1[m][t] = 0.0f;
            }
        }

        for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
            int chunk_len = k_end - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
            for (int m = 0; m < cur_cnt; ++m) {
                const half* x_row = hidden_f16 + (int64_t)sh_rows[m] * hidden_dim;
                moe_load_had_chunk(x_row, w_suh, sh_x[m], k0, chunk_len, warp, WK, lane);
            }
            __syncthreads();
            moe_ballot_accum_chunk<bits, cb, MAX_M, CHUNK_H2, WK, true>(
                w_trellis, e_bpw, sh_x, sh_tw, cur_cnt,
                k0 >> 4, chunk_len >> 4, nt_base, ntiles, warp, lane, kl, acc0, acc1);
            if (k0 + CHUNK_K < k_end) __syncthreads();
        }
        __syncthreads();

        for (int m = 0; m < cur_cnt; ++m) {
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                float s0 = acc0[m][t], s1 = acc1[m][t];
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
            if (threadIdx.x < 64 && n0 + (int)threadIdx.x < inter_dim) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < WK; ++w) s += sh_red[w][threadIdx.x];
                const int64_t pair_idx = sh_slots[m_base + m];
                const size_t base_off =
                    ((size_t)(pair_idx * SPLIT_K + sk) * 2 + (size_t)proj) * (size_t)inter_dim
                    + (size_t)(n0 + threadIdx.x);
                partials[base_off] = s;
            }
            if (m + 1 < cur_cnt) __syncthreads();
        }
        if (m_base + MAX_M < cnt) __syncthreads();
    }

    es_internal::es_pdl_trigger_block();
}

// Single-launch fallback fused gate+up+SwiGLU ballot kernel (when partials cap exceeded or hidden_dim < 256).
template <int bits, int cb, int MAX_M>
__global__ __launch_bounds__(256, 1)
void moe_exl3_ballot_gu_kernel(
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
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    int32_t fixed_bpw,
    const uint8_t* __restrict__ d_gate_bpw,
    const uint8_t* __restrict__ d_up_bpw)
{
    constexpr int WK = 4;
    constexpr int WNT = 4;
    constexpr int CHUNK_K = 512;
    constexpr int CHUNK_H2 = CHUNK_K / 2;

    es_internal::es_pdl_wait();

    const int32_t total_slots = rows * top_k;
    const int32_t my_slot = (int32_t)blockIdx.y;
    if (my_slot >= total_slots) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);

    __shared__ int32_t sh_slots[MOE_BALLOT_MAX_SLOTS];
    __shared__ int32_t sh_cnt;
    int32_t eid = -1;
    if (!moe_ballot_claim_slots(
            d_expert_ids, d_weights, total_slots, my_slot, lane, eid, sh_slots, sh_cnt)) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    const int nb = (int)blockIdx.x;
    const int wn = warp >> 2;
    const int wk = warp & 3;
    const int kl = lane & 3;
    const int col_in_tile = lane >> 2;
    const int n0 = nb * 128;
    const int nt_base = nb * 8 + wn * WNT;
    const int ntiles = inter_dim >> 4;
    const int cnt = sh_cnt;

    const uint32_t* g_trellis = (const uint32_t*)d_gate_trellis[eid];
    const half* g_suh = d_gate_suh ? (const half*)d_gate_suh[eid] : nullptr;
    const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
    const uint32_t* u_trellis = (const uint32_t*)d_up_trellis[eid];
    const half* u_suh = d_up_suh ? (const half*)d_up_suh[eid] : nullptr;
    const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
    const int g_bpw = (bits > 0) ? bits : (d_gate_bpw ? (int)d_gate_bpw[eid] : fixed_bpw);
    const int u_bpw = (bits > 0) ? bits : (d_up_bpw ? (int)d_up_bpw[eid] : fixed_bpw);

    __shared__ int32_t sh_rows[MAX_M];
    __shared__ half2 sh_x[MAX_M][CHUNK_H2];
    __shared__ float sh_red[WK][128];
    __shared__ float sh_gate[MAX_M][128];

    uint32_t* sh_tw = reinterpret_cast<uint32_t*>(sh_red) + warp * 64;

    for (int m_base = 0; m_base < cnt; m_base += MAX_M) {
        const int cur_cnt = (cnt - m_base < MAX_M) ? (cnt - m_base) : MAX_M;
        if ((int)threadIdx.x < cur_cnt) {
            sh_rows[threadIdx.x] = sh_slots[m_base + threadIdx.x] / top_k;
        }
        __syncthreads();

        float acc0[MAX_M][WNT];
        float acc1[MAX_M][WNT];

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                acc0[m][t] = 0.0f;
                acc1[m][t] = 0.0f;
            }
        }
        for (int k0 = 0; k0 < hidden_dim; k0 += CHUNK_K) {
            int chunk_len = hidden_dim - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
            for (int m = 0; m < cur_cnt; ++m) {
                const half* x_row = hidden_f16 + (int64_t)sh_rows[m] * hidden_dim;
                moe_load_had_chunk(x_row, g_suh, sh_x[m], k0, chunk_len, warp, 8, lane);
            }
            __syncthreads();
            moe_ballot_accum_chunk<bits, cb, MAX_M, CHUNK_H2, WK, false>(
                g_trellis, g_bpw, sh_x, sh_tw, cur_cnt,
                k0 >> 4, chunk_len >> 4, nt_base, ntiles, wk, lane, kl, acc0, acc1);
            if (k0 + CHUNK_K < hidden_dim) __syncthreads();
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < cur_cnt) {
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    float s0 = acc0[m][t], s1 = acc1[m][t];
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
                    if (kl == 0) {
                        sh_red[wk][wn * 64 + t * 16 + col_in_tile] = s0;
                        sh_red[wk][wn * 64 + t * 16 + col_in_tile + 8] = s1;
                    }
                }
            }
            __syncthreads();
            if (m < cur_cnt && warp == 0) {
                float gv[4];
                moe_ballot_finalize_svh_wk4(sh_red, g_svh, n0, lane, gv);
                const int c4 = lane * 4;
                sh_gate[m][c4 + 0] = gv[0];
                sh_gate[m][c4 + 1] = gv[1];
                sh_gate[m][c4 + 2] = gv[2];
                sh_gate[m][c4 + 3] = gv[3];
            }
            __syncthreads();
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            #pragma unroll
            for (int t = 0; t < WNT; ++t) {
                acc0[m][t] = 0.0f;
                acc1[m][t] = 0.0f;
            }
        }
        for (int k0 = 0; k0 < hidden_dim; k0 += CHUNK_K) {
            int chunk_len = hidden_dim - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
            for (int m = 0; m < cur_cnt; ++m) {
                const half* x_row = hidden_f16 + (int64_t)sh_rows[m] * hidden_dim;
                moe_load_had_chunk(x_row, u_suh, sh_x[m], k0, chunk_len, warp, 8, lane);
            }
            __syncthreads();
            moe_ballot_accum_chunk<bits, cb, MAX_M, CHUNK_H2, WK, false>(
                u_trellis, u_bpw, sh_x, sh_tw, cur_cnt,
                k0 >> 4, chunk_len >> 4, nt_base, ntiles, wk, lane, kl, acc0, acc1);
            if (k0 + CHUNK_K < hidden_dim) __syncthreads();
        }
        __syncthreads();

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < cur_cnt) {
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    float s0 = acc0[m][t], s1 = acc1[m][t];
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
                    if (kl == 0) {
                        sh_red[wk][wn * 64 + t * 16 + col_in_tile] = s0;
                        sh_red[wk][wn * 64 + t * 16 + col_in_tile + 8] = s1;
                    }
                }
            }
            __syncthreads();
            if (m < cur_cnt && warp == 0) {
                float uv[4];
                moe_ballot_finalize_svh_wk4(sh_red, u_svh, n0, lane, uv);
                const int c4 = lane * 4;
                const float g0 = sh_gate[m][c4 + 0];
                const float g1 = sh_gate[m][c4 + 1];
                const float g2 = sh_gate[m][c4 + 2];
                const float g3 = sh_gate[m][c4 + 3];
                const float o0 = (g0 / (1.0f + expf(-g0))) * uv[0];
                const float o1 = (g1 / (1.0f + expf(-g1))) * uv[1];
                const float o2 = (g2 / (1.0f + expf(-g2))) * uv[2];
                const float o3 = (g3 / (1.0f + expf(-g3))) * uv[3];
                const int64_t slot = sh_slots[m_base + m];
                if (n0 + 128 <= inter_dim) {
                    es_half4 outv;
                    outv.x = __floats2half2_rn(o0, o1);
                    outv.y = __floats2half2_rn(o2, o3);
                    es_store_128_half_warp(act_buf + slot * inter_dim + n0, outv, lane);
                } else {
                    half* dst = act_buf + slot * inter_dim + n0 + c4;
                    if (n0 + c4 + 0 < inter_dim) dst[0] = __float2half_rn(o0);
                    if (n0 + c4 + 1 < inter_dim) dst[1] = __float2half_rn(o1);
                    if (n0 + c4 + 2 < inter_dim) dst[2] = __float2half_rn(o2);
                    if (n0 + c4 + 3 < inter_dim) dst[3] = __float2half_rn(o3);
                }
            }
            if (m + 1 < MAX_M) __syncthreads();
        }
        if (m_base + MAX_M < cnt) __syncthreads();
    }

    es_internal::es_pdl_trigger_block();
}

template <int bits, int cb, int MAX_M, int SPLIT_K>
__global__ __launch_bounds__(256, 1)
void moe_exl3_ballot_dn_kernel(
    const half* __restrict__ act_buf,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    const void* const* __restrict__ d_down_trellis,
    const void* const* __restrict__ d_down_suh,
    const void* const* __restrict__ d_down_svh,
    float* __restrict__ out_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    int32_t fixed_bpw,
    const uint8_t* __restrict__ d_down_bpw,
    half* __restrict__ fused_out_f16,
    int* __restrict__ done_counters,
    float* __restrict__ det_partials = nullptr)
{
    constexpr int WK = 8;
    constexpr int WNT = 4;
    constexpr int CHUNK_K = 1024;
    constexpr int CHUNK_H2 = CHUNK_K / 2;
    constexpr bool H2_DN = (bits != 5);
    (void)out_f32;

    es_internal::es_pdl_wait();

    const int32_t total_slots = rows * top_k;
    const int32_t my_slot = (int32_t)blockIdx.y;
    if (my_slot >= total_slots) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    const int nb = (int)blockIdx.x;
    const int n0 = nb * 128;
    const int sk = (int)blockIdx.z;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int total_contributors = top_k * SPLIT_K;
    const int dn_nchunks = (hidden_dim + 127) >> 7;

    auto write_det_zero = [&](int32_t s) {
        const int32_t r = s / top_k;
        const int32_t k_idx = s - r * top_k;
        const int contrib_idx = k_idx * SPLIT_K + sk;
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
    };

    auto signal_done_row = [&](int32_t r) {
        if (fused_out_f16 != nullptr && done_counters != nullptr && warp == 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
            __threadfence();
#endif
            __syncwarp();
            const int dslot = r * MOE_DECODE_DONE_CHUNKS + nb;
            int arrived = 0;
            if (lane == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                             : "=r"(arrived)
                             : "l"(&done_counters[dslot]), "r"(1)
                             : "memory");
#else
                arrived = atomicAdd(&done_counters[dslot], 1);
#endif
            }
            if (__shfl_sync(0xffffffffu, arrived, 0) == total_contributors - 1) {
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
                    if (c0 + 0 < hidden_dim) dst[0] = __float2half_rn(a0);
                    if (c0 + 1 < hidden_dim) dst[1] = __float2half_rn(a1);
                    if (c0 + 2 < hidden_dim) dst[2] = __float2half_rn(a2);
                    if (c0 + 3 < hidden_dim) dst[3] = __float2half_rn(a3);
                }
                __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (lane == 0) {
                    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                                 :: "l"(&done_counters[dslot]), "r"(0)
                                 : "memory");
                }
#else
                __threadfence();
                if (lane == 0) {
                    atomicExch(&done_counters[dslot], 0);
                }
                __threadfence();
#endif
            }
        }
    };

    auto scatter_row_out = [&](int32_t s, int32_t r, float rw_out,
                               float dv0, float dv1, float dv2, float dv3) {
        const float w0 = rw_out * dv0;
        const float w1 = rw_out * dv1;
        const float w2 = rw_out * dv2;
        const float w3 = rw_out * dv3;
        const int32_t k_idx = s - r * top_k;
        const int contrib_idx = k_idx * SPLIT_K + sk;
        const int64_t slot_off = (((int64_t)r * dn_nchunks + nb) * total_contributors + contrib_idx) * 128;
        if (n0 + 128 <= hidden_dim) {
            float* p_slot = det_partials + slot_off + lane * 4;
            *reinterpret_cast<float4*>(p_slot) = make_float4(w0, w1, w2, w3);
        } else {
            const int c0 = n0 + lane * 4;
            if (c0 + 0 < hidden_dim) det_partials[slot_off + lane * 4 + 0] = w0;
            if (c0 + 1 < hidden_dim) det_partials[slot_off + lane * 4 + 1] = w1;
            if (c0 + 2 < hidden_dim) det_partials[slot_off + lane * 4 + 2] = w2;
            if (c0 + 3 < hidden_dim) det_partials[slot_off + lane * 4 + 3] = w3;
        }
        signal_done_row(r);
    };

    const int32_t my_eid = d_expert_ids[my_slot];
    const float my_w = d_weights[my_slot];
    if (my_eid < 0 || my_w == 0.0f) {
        if (warp == 0) write_det_zero(my_slot);
        signal_done_row(my_slot / top_k);
        es_internal::es_pdl_trigger_block();
        return;
    }

    __shared__ int32_t sh_slots[MOE_BALLOT_MAX_SLOTS];
    __shared__ int32_t sh_cnt;
    int32_t eid = -1;
    if (!moe_ballot_claim_slots(
            d_expert_ids, d_weights, total_slots, my_slot, lane, eid, sh_slots, sh_cnt)) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    const int kl = lane & 3;
    const int col_in_tile = lane >> 2;
    const int ntiles = hidden_dim >> 4;
    const int cnt = sh_cnt;

    const uint32_t* d_trellis = (const uint32_t*)d_down_trellis[eid];
    const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;
    const half* d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;
    const int d_bpw = (bits > 0) ? bits : (d_down_bpw ? (int)d_down_bpw[eid] : fixed_bpw);

    int k_start = 0;
    int k_end = inter_dim;
    if constexpr (SPLIT_K > 1) {
        const int total_h128 = inter_dim >> 7;
        const int h128_per_sk = (total_h128 + SPLIT_K - 1) / SPLIT_K;
        k_start = (sk * h128_per_sk) << 7;
        k_end = ((sk + 1) * h128_per_sk) << 7;
        if (k_end > inter_dim) k_end = inter_dim;
        if (k_start >= k_end) {
            for (int i = 0; i < cnt; ++i) {
                if (warp == 0) write_det_zero(sh_slots[i]);
                signal_done_row(sh_slots[i] / top_k);
            }
            es_internal::es_pdl_trigger_block();
            return;
        }
    }

    __shared__ int32_t sh_rows[MAX_M];
    __shared__ float sh_rw[MAX_M];
    __shared__ half2 sh_x[MAX_M][CHUNK_H2];
    __shared__ float sh_red[WK][128];
    __shared__ float sh_out[MAX_M][128];

    uint32_t* sh_tw = reinterpret_cast<uint32_t*>(sh_red[warp]);

    if (cnt == 1) {
        // Fast low-register-pressure single-row path: WK=8, WNT=8, USE_H2_ACC.
        const int32_t s0 = sh_slots[0];
        const int32_t r0 = s0 / top_k;
        const float rw0 = d_weights[s0];
        const half* a_row = act_buf + (int64_t)s0 * inter_dim;
        const int nt_base = nb * 8;
        float acc0[8] = {}, acc1[8] = {};

        for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
            int chunk_len = k_end - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
            moe_load_had_chunk(a_row, d_suh, sh_x[0], k0, chunk_len, warp, WK, lane);
            __syncthreads();
            const int kt_base = k0 >> 4;
            const int chunk_kt = chunk_len >> 4;
            if constexpr (bits >= 2 && bits <= 5) {
                moe_down_shfl_step<bits, cb, 8, WK, H2_DN, false>(
                    d_trellis, sh_x[0], kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
            } else {
                if (d_bpw == 3) {
                    moe_down_shfl_step<3, cb, 8, WK, true, false>(
                        d_trellis, sh_x[0], kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (d_bpw == 4) {
                    moe_down_shfl_step<4, cb, 8, WK, true, false>(
                        d_trellis, sh_x[0], kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (d_bpw == 2) {
                    moe_down_shfl_step<2, cb, 8, WK, false, false>(
                        d_trellis, sh_x[0], kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else if (d_bpw == 5) {
                    moe_down_shfl_step<5, cb, 8, WK, false, false>(
                        d_trellis, sh_x[0], kt_base, chunk_kt, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                } else {
                    const size_t tile_u32 = (size_t)(8 * d_bpw);
                    for (int tk = warp; tk < chunk_kt; tk += WK) {
                        const float2 a0f = __half22float2(sh_x[0][tk * 8 + kl]);
                        const float2 a1f = __half22float2(sh_x[0][tk * 8 + kl + 4]);
                        const int kt = kt_base + tk;
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const int nt = nt_base + t;
                            if (nt >= ntiles) break;
                            half2 f0[2], f1[2];
                            moe_decode_tile_slow<cb>(d_bpw, d_trellis + ((size_t)kt * ntiles + nt) * tile_u32, sh_tw, lane, f0, f1);
                            const float2 w00 = __half22float2(f0[0]), w01 = __half22float2(f0[1]);
                            const float2 w10 = __half22float2(f1[0]), w11 = __half22float2(f1[1]);
                            acc0[t] = fmaf(a0f.x, w00.x, fmaf(a0f.y, w00.y, fmaf(a1f.x, w01.x, fmaf(a1f.y, w01.y, acc0[t]))));
                            acc1[t] = fmaf(a0f.x, w10.x, fmaf(a0f.y, w10.y, fmaf(a1f.x, w11.x, fmaf(a1f.y, w11.y, acc1[t]))));
                        }
                    }
                }
            }
            if (k0 + CHUNK_K < k_end) __syncthreads();
        }

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float v0 = acc0[t], v1 = acc1[t];
            v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
            if (kl == 0) {
                sh_red[warp][t * 16 + col_in_tile] = v0;
                sh_red[warp][t * 16 + col_in_tile + 8] = v1;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float dv[4];
            moe_finalize_svh_warp(sh_red, d_svh, n0, lane, dv);
            scatter_row_out(s0, r0, rw0, dv[0], dv[1], dv[2], dv[3]);
        }
        es_internal::es_pdl_trigger_block();
        return;
    }

    // Multi-row path (cnt > 1): WK=8, WNT=4 per 64-col half, USE_H2_ACC=true.
    for (int m_base = 0; m_base < cnt; m_base += MAX_M) {
        const int cur_cnt = (cnt - m_base < MAX_M) ? (cnt - m_base) : MAX_M;
        if ((int)threadIdx.x < cur_cnt) {
            const int32_t s = sh_slots[m_base + threadIdx.x];
            sh_rows[threadIdx.x] = s / top_k;
            sh_rw[threadIdx.x] = d_weights[s];
        }
        __syncthreads();

        const bool single_k_chunk = (k_end - k_start <= CHUNK_K);
        if (single_k_chunk) {
            const int chunk_len = k_end - k_start;
            for (int m = 0; m < cur_cnt; ++m) {
                const half* a_row = act_buf + (int64_t)sh_slots[m_base + m] * inter_dim;
                moe_load_had_chunk(a_row, d_suh, sh_x[m], k_start, chunk_len, warp, WK, lane);
            }
            __syncthreads();
        }

        for (int half_n = 0; half_n < 2; ++half_n) {
            const int nt_base = nb * 8 + half_n * WNT;
            float acc0[MAX_M][WNT];
            float acc1[MAX_M][WNT];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    acc0[m][t] = 0.0f;
                    acc1[m][t] = 0.0f;
                }
            }

            if (single_k_chunk) {
                moe_ballot_accum_chunk<bits, cb, MAX_M, CHUNK_H2, WK, H2_DN>(
                    d_trellis, d_bpw, sh_x, sh_tw, cur_cnt,
                    k_start >> 4, (k_end - k_start) >> 4, nt_base, ntiles, warp, lane, kl, acc0, acc1);
            } else {
                for (int k0 = k_start; k0 < k_end; k0 += CHUNK_K) {
                    int chunk_len = k_end - k0;
                    if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;
                    for (int m = 0; m < cur_cnt; ++m) {
                        const half* a_row = act_buf + (int64_t)sh_slots[m_base + m] * inter_dim;
                        moe_load_had_chunk(a_row, d_suh, sh_x[m], k0, chunk_len, warp, WK, lane);
                    }
                    __syncthreads();
                    moe_ballot_accum_chunk<bits, cb, MAX_M, CHUNK_H2, WK, H2_DN>(
                        d_trellis, d_bpw, sh_x, sh_tw, cur_cnt,
                        k0 >> 4, chunk_len >> 4, nt_base, ntiles, warp, lane, kl, acc0, acc1);
                    if (k0 + CHUNK_K < k_end) __syncthreads();
                }
            }
            __syncthreads();

            for (int m = 0; m < cur_cnt; ++m) {
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    float s0 = acc0[m][t], s1 = acc1[m][t];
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
                if (threadIdx.x < 64) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < WK; ++w) {
                        sum += sh_red[w][threadIdx.x];
                    }
                    sh_out[m][half_n * 64 + threadIdx.x] = sum;
                }
                __syncthreads();
            }
        }

        if (warp == 0) {
            for (int m = 0; m < cur_cnt; ++m) {
                const int c = lane * 4;
                float v0 = sh_out[m][c + 0];
                float v1 = sh_out[m][c + 1];
                float v2 = sh_out[m][c + 2];
                float v3 = sh_out[m][c + 3];
                if (d_svh) {
                    moe_fwht128_warp(v0, v1, v2, v3, lane);
                    es_half4 sc = ((const es_half4*)(d_svh + n0))[lane];
                    float2 sc0 = __half22float2(sc.x);
                    float2 sc1 = __half22float2(sc.y);
                    v0 *= sc0.x;
                    v1 *= sc0.y;
                    v2 *= sc1.x;
                    v3 *= sc1.y;
                }
                scatter_row_out(sh_slots[m_base + m], sh_rows[m], sh_rw[m], v0, v1, v2, v3);
            }
        }
        if (m_base + MAX_M < cnt) __syncthreads();
    }

    es_internal::es_pdl_trigger_block();
}

template <int cb, int MAX_M>
static cudaError_t launch_moe_ballot_gu_cb(
    int32_t bits, cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw)
{
    const int32_t total_slots = rows * top_k;
    es_internal::MoeStaticBufs sb{};
    const bool can_splitk2 =
        hidden_dim >= 512 && (hidden_dim & 127) == 0 &&
        (size_t)total_slots * 4 * (size_t)inter_dim <= MOE_SPLITK_PARTIALS_CAP &&
        es_internal::get_moe_static_bufs(&sb);

    if (can_splitk2) {
        dim3 grid((unsigned)((inter_dim + 63) / 64), (unsigned)total_slots, 4u);
        dim3 block(256u, 1u, 1u);
        cudaError_t err = cudaSuccess;
        switch (bits) {
            case 2:
                err = es_internal::launch_kernel_pdl(
                    moe_exl3_ballot_gu_splitk_kernel<2, cb, MAX_M, 2>, grid, block, 0, stream,
                    hidden_f16, d_expert_ids, d_weights,
                    d_gate_trellis, d_gate_suh, d_up_trellis, d_up_suh,
                    sb.splitk_partials, rows, hidden_dim, inter_dim, top_k, 2, nullptr, nullptr);
                break;
            case 3:
                err = es_internal::launch_kernel_pdl(
                    moe_exl3_ballot_gu_splitk_kernel<3, cb, MAX_M, 2>, grid, block, 0, stream,
                    hidden_f16, d_expert_ids, d_weights,
                    d_gate_trellis, d_gate_suh, d_up_trellis, d_up_suh,
                    sb.splitk_partials, rows, hidden_dim, inter_dim, top_k, 3, nullptr, nullptr);
                break;
            case 4:
                err = es_internal::launch_kernel_pdl(
                    moe_exl3_ballot_gu_splitk_kernel<4, cb, MAX_M, 2>, grid, block, 0, stream,
                    hidden_f16, d_expert_ids, d_weights,
                    d_gate_trellis, d_gate_suh, d_up_trellis, d_up_suh,
                    sb.splitk_partials, rows, hidden_dim, inter_dim, top_k, 4, nullptr, nullptr);
                break;
            case 5:
                err = es_internal::launch_kernel_pdl(
                    moe_exl3_ballot_gu_splitk_kernel<5, cb, MAX_M, 2>, grid, block, 0, stream,
                    hidden_f16, d_expert_ids, d_weights,
                    d_gate_trellis, d_gate_suh, d_up_trellis, d_up_suh,
                    sb.splitk_partials, rows, hidden_dim, inter_dim, top_k, 5, nullptr, nullptr);
                break;
            default:
                err = es_internal::launch_kernel_pdl(
                    moe_exl3_ballot_gu_splitk_kernel<0, cb, MAX_M, 2>, grid, block, 0, stream,
                    hidden_f16, d_expert_ids, d_weights,
                    d_gate_trellis, d_gate_suh, d_up_trellis, d_up_suh,
                    sb.splitk_partials, rows, hidden_dim, inter_dim, top_k, bits,
                    bits == 0 ? d_gate_bpw : nullptr,
                    bits == 0 ? d_up_bpw : nullptr);
                break;
        }
        if (err != cudaSuccess) return err;
        dim3 fin_grid((unsigned)((inter_dim + 127) / 128), (unsigned)total_slots, 1u);
        return es_internal::launch_moe_gu_splitk_finalize(
            2, stream, fin_grid,
            sb.splitk_partials, d_expert_ids, d_weights, d_gate_svh, d_up_svh,
            act_buf, inter_dim, total_slots);
    }

    dim3 grid((unsigned)((inter_dim + 127) / 128), (unsigned)total_slots, 1u);
    dim3 block(256u, 1u, 1u);
    switch (bits) {
        case 2:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_gu_kernel<2, cb, MAX_M>, grid, block, 0, stream,
                hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                act_buf, rows, hidden_dim, inter_dim, top_k, 2, nullptr, nullptr);
        case 3:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_gu_kernel<3, cb, MAX_M>, grid, block, 0, stream,
                hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                act_buf, rows, hidden_dim, inter_dim, top_k, 3, nullptr, nullptr);
        case 4:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_gu_kernel<4, cb, MAX_M>, grid, block, 0, stream,
                hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                act_buf, rows, hidden_dim, inter_dim, top_k, 4, nullptr, nullptr);
        case 5:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_gu_kernel<5, cb, MAX_M>, grid, block, 0, stream,
                hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                act_buf, rows, hidden_dim, inter_dim, top_k, 5, nullptr, nullptr);
        default:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_gu_kernel<0, cb, MAX_M>, grid, block, 0, stream,
                hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                act_buf, rows, hidden_dim, inter_dim, top_k, bits,
                bits == 0 ? d_gate_bpw : nullptr,
                bits == 0 ? d_up_bpw : nullptr);
    }
}

template <int cb, int MAX_M, int SPLIT_K>
static cudaError_t launch_moe_ballot_dn_cb_sk(
    int32_t bits, cudaStream_t stream,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* fused_out_f16, int* done_counters, float* det_partials)
{
    dim3 grid((unsigned)((hidden_dim + 127) / 128), (unsigned)(rows * top_k), (unsigned)SPLIT_K);
    dim3 block(256u, 1u, 1u);
    switch (bits) {
        case 2:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_dn_kernel<2, cb, MAX_M, SPLIT_K>, grid, block, 0, stream,
                act_buf, d_expert_ids, d_weights,
                d_down_trellis, d_down_suh, d_down_svh,
                d_out_f32, rows, hidden_dim, inter_dim, top_k, 2, nullptr, fused_out_f16, done_counters, det_partials);
        case 3:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_dn_kernel<3, cb, MAX_M, SPLIT_K>, grid, block, 0, stream,
                act_buf, d_expert_ids, d_weights,
                d_down_trellis, d_down_suh, d_down_svh,
                d_out_f32, rows, hidden_dim, inter_dim, top_k, 3, nullptr, fused_out_f16, done_counters, det_partials);
        case 4:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_dn_kernel<4, cb, MAX_M, SPLIT_K>, grid, block, 0, stream,
                act_buf, d_expert_ids, d_weights,
                d_down_trellis, d_down_suh, d_down_svh,
                d_out_f32, rows, hidden_dim, inter_dim, top_k, 4, nullptr, fused_out_f16, done_counters, det_partials);
        case 5:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_dn_kernel<5, cb, MAX_M, SPLIT_K>, grid, block, 0, stream,
                act_buf, d_expert_ids, d_weights,
                d_down_trellis, d_down_suh, d_down_svh,
                d_out_f32, rows, hidden_dim, inter_dim, top_k, 5, nullptr, fused_out_f16, done_counters, det_partials);
        default:
            return es_internal::launch_kernel_pdl(
                moe_exl3_ballot_dn_kernel<0, cb, MAX_M, SPLIT_K>, grid, block, 0, stream,
                act_buf, d_expert_ids, d_weights,
                d_down_trellis, d_down_suh, d_down_svh,
                d_out_f32, rows, hidden_dim, inter_dim, top_k, bits,
                bits == 0 ? d_down_bpw : nullptr, fused_out_f16, done_counters, det_partials);
    }
}

}  // namespace

namespace es_internal {

cudaError_t launch_moe_ballot_gu(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw)
{
    if (rows * top_k > MOE_BALLOT_MAX_SLOTS) return cudaErrorInvalidValue;
    switch (cb) {
        case 0: return launch_moe_ballot_gu_cb<0, 4>(bits, stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
        case 1: return launch_moe_ballot_gu_cb<1, 4>(bits, stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
        case 2: return launch_moe_ballot_gu_cb<2, 4>(bits, stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, rows, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch_moe_ballot_dn(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* fused_out_f16, int* done_counters, float* det_partials)
{
    if (rows * top_k > MOE_BALLOT_MAX_SLOTS) return cudaErrorInvalidValue;
    const int32_t dn_nchunks = (hidden_dim + 127) >> 7;
    const size_t need_det = (size_t)rows * (size_t)dn_nchunks * (size_t)top_k * 128u;
    if (det_partials == nullptr) {
        det_partials = get_ballot_dn_det_scratch(need_det, stream);
        if (det_partials == nullptr) {
            return cudaErrorMemoryAllocation;
        }
    }

    cudaError_t err = cudaErrorInvalidValue;
    switch (cb) {
        case 0: err = launch_moe_ballot_dn_cb_sk<0, 4, 1>(bits, stream, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, rows, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
        case 1: err = launch_moe_ballot_dn_cb_sk<1, 4, 1>(bits, stream, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, rows, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
        case 2: err = launch_moe_ballot_dn_cb_sk<2, 4, 1>(bits, stream, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh, d_out_f32, rows, hidden_dim, inter_dim, top_k, d_down_bpw, fused_out_f16, done_counters, det_partials); break;
        default: return cudaErrorInvalidValue;
    }
    if (err != cudaSuccess) return err;

    if (fused_out_f16 == nullptr || done_counters == nullptr) {
        dim3 red_grid((unsigned)dn_nchunks, (unsigned)rows, 1u);
        moe_ballot_dn_det_reduce_f32_kernel<<<red_grid, 128, 0, stream>>>(
            det_partials, d_out_f32, hidden_dim, dn_nchunks, top_k);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

}  // namespace es_internal

extern "C" {

void es_set_moe_ballot_verify_enabled(int32_t enabled) {
    g_moe_ballot_verify_enabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

int32_t es_get_moe_ballot_verify_enabled(void) {
    return g_moe_ballot_verify_enabled.load(std::memory_order_relaxed);
}

}  // extern "C"
