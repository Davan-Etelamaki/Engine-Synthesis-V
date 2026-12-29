// K-split W=4 grouped EXL3 MoE down projection kernel and dispatcher.

#include "moe_exl3_dn_grouped_internal.cuh"

namespace {

template <int B, int cb>
__device__ __forceinline__ void moe_dn_ksplit_w4_warp_loop(
    const uint32_t* __restrict__ trellis,
    int ntiles,
    int kt0,
    int nkt,
    int nt0,
    const half* __restrict__ x_ptr,
    bool x_ok,
    int lane,
    float acc[8][4],
    uint32_t* __restrict__ sh_b3_warp = nullptr)
{
    if (nkt <= 0) return;
    constexpr int TILE_U32 = 8 * B;
    const size_t slice_stride = (size_t)ntiles * TILE_U32;
    const uint32_t* base = trellis + ((size_t)kt0 * ntiles + nt0) * TILE_U32;

    if constexpr (B == 2) {
        const uint64_t l2_pol = es_evict_first_policy();
        const uint32_t* bp = base + lane;
        uint32_t nx[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            nx[g] = es_ld_evict_first_u32(bp + g * 32, l2_pol);
        }
        #pragma unroll 1
        for (int i = 0; i < nkt; ++i) {
            uint32_t w[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) w[g] = nx[g];
            if (i + 1 < nkt) {
                bp += slice_stride;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    nx[g] = es_ld_evict_first_u32(bp + g * 32, l2_pol);
                }
            }
            const int k = (kt0 + i) * 16;
            const uint32_t b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k) : 0u;
            const uint32_t b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k + 8) : 0u;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t w_even = w[g];
                uint32_t w_odd = __shfl_sync(0xffffffffu, w[g], (lane + 16) & 31);
                half2 f0[2], f1[2];
                es_dq_shfl<2, cb>(w_even, lane, f0, f1);
                es_mma_m16n8k16(acc[2 * g + 0],
                                *reinterpret_cast<const uint32_t*>(&f0[0]),
                                *reinterpret_cast<const uint32_t*>(&f1[0]),
                                *reinterpret_cast<const uint32_t*>(&f0[1]),
                                *reinterpret_cast<const uint32_t*>(&f1[1]),
                                b0, b1);
                es_dq_shfl<2, cb>(w_odd, lane, f0, f1);
                es_mma_m16n8k16(acc[2 * g + 1],
                                *reinterpret_cast<const uint32_t*>(&f0[0]),
                                *reinterpret_cast<const uint32_t*>(&f1[0]),
                                *reinterpret_cast<const uint32_t*>(&f0[1]),
                                *reinterpret_cast<const uint32_t*>(&f1[1]),
                                b0, b1);
            }
        }
    } else if constexpr (B == 3) {
        const uint64_t l2_pol = es_evict_first_policy();
        int w0 = 0, off0 = 0;
        es_lane_start<3>(lane, w0, off0);
        (void)off0;
        const int w1 = (w0 + 1 >= 24) ? 0 : (w0 + 1);
        uint32_t* sh_s0 = sh_b3_warp;
        uint32_t* sh_s1 = sh_b3_warp + 96;

        if ((((uintptr_t)trellis) & 15u) == 0u) {
            const uint32_t* bp = base + lane * 4;
            uint4 q0 = (lane < 24) ? es_internal_moe_dn::moe_ld_evict_first_128b_u32x4(bp, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            uint4 q1 = (lane < 24) ? es_internal_moe_dn::moe_ld_evict_first_128b_u32x4(bp + 96, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            const int k_init = kt0 * 16;
            uint32_t nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init) : 0u;
            uint32_t nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init + 8) : 0u;
            #pragma unroll 1
            for (int i = 0; i < nkt; ++i) {
                const uint32_t b0 = nx_b0;
                const uint32_t b1 = nx_b1;
                if (lane < 24) {
                    reinterpret_cast<uint4*>(sh_s0)[lane] = q0;
                    reinterpret_cast<uint4*>(sh_s1)[lane] = q1;
                }
                __syncwarp();
                if (i + 1 < nkt) {
                    bp += slice_stride;
                    if (lane < 24) {
                        q0 = es_internal_moe_dn::moe_ld_evict_first_128b_u32x4(bp, l2_pol);
                        q1 = es_internal_moe_dn::moe_ld_evict_first_128b_u32x4(bp + 96, l2_pol);
                    }
                    const int kn = (kt0 + i + 1) * 16;
                    nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + kn) : 0u;
                    nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + kn + 8) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* tile_s = sh_s0 + j * 24;
                    uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                    half2 f0[2], f1[2];
                    es_decode_lane_z<3, cb>(w, lane, f0, f1);
                    es_mma_m16n8k16(acc[j],
                                    *reinterpret_cast<const uint32_t*>(&f0[0]),
                                    *reinterpret_cast<const uint32_t*>(&f1[0]),
                                    *reinterpret_cast<const uint32_t*>(&f0[1]),
                                    *reinterpret_cast<const uint32_t*>(&f1[1]),
                                    b0, b1);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* tile_s = sh_s1 + j * 24;
                    uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                    half2 f0[2], f1[2];
                    es_decode_lane_z<3, cb>(w, lane, f0, f1);
                    es_mma_m16n8k16(acc[4 + j],
                                    *reinterpret_cast<const uint32_t*>(&f0[0]),
                                    *reinterpret_cast<const uint32_t*>(&f1[0]),
                                    *reinterpret_cast<const uint32_t*>(&f0[1]),
                                    *reinterpret_cast<const uint32_t*>(&f1[1]),
                                    b0, b1);
                }
                if (i + 1 < nkt) {
                    __syncwarp();
                }
            }
        } else {
            const uint32_t* bp = base + lane;
            sh_s0[lane + 0 * 32] = es_ld_evict_first_u32(bp + 0 * 32, l2_pol);
            sh_s0[lane + 1 * 32] = es_ld_evict_first_u32(bp + 1 * 32, l2_pol);
            sh_s0[lane + 2 * 32] = es_ld_evict_first_u32(bp + 2 * 32, l2_pol);
            const int k_init = kt0 * 16;
            uint32_t nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init) : 0u;
            uint32_t nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init + 8) : 0u;
            __syncwarp();
            #pragma unroll 1
            for (int i = 0; i < nkt; ++i) {
                uint32_t r3 = es_ld_evict_first_u32(bp + 3 * 32, l2_pol);
                uint32_t r4 = es_ld_evict_first_u32(bp + 4 * 32, l2_pol);
                uint32_t r5 = es_ld_evict_first_u32(bp + 5 * 32, l2_pol);
                const uint32_t b0 = nx_b0;
                const uint32_t b1 = nx_b1;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* tile_s = sh_s0 + j * 24;
                    uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                    half2 f0[2], f1[2];
                    es_decode_lane_z<3, cb>(w, lane, f0, f1);
                    es_mma_m16n8k16(acc[j],
                                    *reinterpret_cast<const uint32_t*>(&f0[0]),
                                    *reinterpret_cast<const uint32_t*>(&f1[0]),
                                    *reinterpret_cast<const uint32_t*>(&f0[1]),
                                    *reinterpret_cast<const uint32_t*>(&f1[1]),
                                    b0, b1);
                }
                sh_s1[lane + 0 * 32] = r3;
                sh_s1[lane + 1 * 32] = r4;
                sh_s1[lane + 2 * 32] = r5;
                __syncwarp();
                bp += slice_stride;
                uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
                if (i + 1 < nkt) {
                    r0 = es_ld_evict_first_u32(bp + 0 * 32, l2_pol);
                    r1 = es_ld_evict_first_u32(bp + 1 * 32, l2_pol);
                    r2 = es_ld_evict_first_u32(bp + 2 * 32, l2_pol);
                    const int kn = (kt0 + i + 1) * 16;
                    nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + kn) : 0u;
                    nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + kn + 8) : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* tile_s = sh_s1 + j * 24;
                    uint32_t w[2] = {tile_s[w0], tile_s[w1]};
                    half2 f0[2], f1[2];
                    es_decode_lane_z<3, cb>(w, lane, f0, f1);
                    es_mma_m16n8k16(acc[4 + j],
                                    *reinterpret_cast<const uint32_t*>(&f0[0]),
                                    *reinterpret_cast<const uint32_t*>(&f1[0]),
                                    *reinterpret_cast<const uint32_t*>(&f0[1]),
                                    *reinterpret_cast<const uint32_t*>(&f1[1]),
                                    b0, b1);
                }
                if (i + 1 < nkt) {
                    sh_s0[lane + 0 * 32] = r0;
                    sh_s0[lane + 1 * 32] = r1;
                    sh_s0[lane + 2 * 32] = r2;
                    __syncwarp();
                }
            }
        }
    } else if constexpr (B == 4) {
        const uint64_t l2_pol = es_evict_first_policy();
        const int k_init = kt0 * 16;
        const uint32_t* bp = base + lane;
        uint32_t nx[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            nx[j] = es_ld_evict_first_u32(bp + j * 32, l2_pol);
        }
        uint32_t nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init) : 0u;
        uint32_t nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init + 8) : 0u;
        #pragma unroll 1
        for (int i = 0; i < nkt; ++i) {
            uint32_t w[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = nx[j];
            const uint32_t b0 = nx_b0;
            const uint32_t b1 = nx_b1;
            if (i + 1 < nkt) {
                bp += slice_stride;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    nx[j] = es_ld_evict_first_u32(bp + j * 32, l2_pol);
                }
                const int kn = (kt0 + i + 1) * 16;
                nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + kn) : 0u;
                nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + kn + 8) : 0u;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                half2 f0[2], f1[2];
                es_dq_shfl<4, cb>(w[j], lane, f0, f1);
                es_mma_m16n8k16(acc[j],
                                *reinterpret_cast<const uint32_t*>(&f0[0]),
                                *reinterpret_cast<const uint32_t*>(&f1[0]),
                                *reinterpret_cast<const uint32_t*>(&f0[1]),
                                *reinterpret_cast<const uint32_t*>(&f1[1]),
                                b0, b1);
            }
        }
    } else if constexpr (B == 5 || B == 6) {
        constexpr int LW = es_lw<B>();
        const uint64_t l2_pol = es_evict_first_policy();
        int word0 = 0, offset0 = 0;
        es_lane_start<B>(lane, word0, offset0);
        (void)offset0;
        int widx[LW];
        #pragma unroll
        for (int q = 0; q < LW; ++q) {
            int wi = word0 + q;
            widx[q] = (wi >= TILE_U32) ? (wi - TILE_U32) : wi;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t nx[8][LW];
        if (nkt > 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t* tp = base + (size_t)j * TILE_U32;
                #pragma unroll
                for (int q = 0; q < LW; ++q) {
                    nx[j][q] = es_ld_l1_evict_first_u32(tp + widx[q], l2_pol);
                }
            }
        }
        #pragma unroll 1
        for (int i = 0; i < nkt; ++i) {
            uint32_t w[8][LW];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int q = 0; q < LW; ++q) w[j][q] = nx[j][q];
            }
            base += slice_stride;
            if (i + 1 < nkt) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t* tp = base + (size_t)j * TILE_U32;
                    #pragma unroll
                    for (int q = 0; q < LW; ++q) {
                        nx[j][q] = es_ld_l1_evict_first_u32(tp + widx[q], l2_pol);
                    }
                }
            }
            const int k = (kt0 + i) * 16;
            const uint32_t b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k) : 0u;
            const uint32_t b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k + 8) : 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                half2 f0[2], f1[2];
                es_decode_lane_z<B, cb>(w[j], lane, f0, f1);
                es_mma_m16n8k16(acc[j],
                                *reinterpret_cast<const uint32_t*>(&f0[0]),
                                *reinterpret_cast<const uint32_t*>(&f1[0]),
                                *reinterpret_cast<const uint32_t*>(&f0[1]),
                                *reinterpret_cast<const uint32_t*>(&f1[1]),
                                b0, b1);
            }
        }
#else
        #pragma unroll 1
        for (int i = 0; i < nkt; ++i) {
            const int k = (kt0 + i) * 16;
            const uint32_t b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k) : 0u;
            const uint32_t b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k + 8) : 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t* tp = base + (size_t)j * TILE_U32;
                uint32_t w[LW];
                #pragma unroll
                for (int q = 0; q < LW; ++q) {
                    w[q] = es_ld_l1_evict_first_u32(tp + widx[q], l2_pol);
                }
                half2 f0[2], f1[2];
                es_decode_lane_z<B, cb>(w, lane, f0, f1);
                es_mma_m16n8k16(acc[j],
                                *reinterpret_cast<const uint32_t*>(&f0[0]),
                                *reinterpret_cast<const uint32_t*>(&f1[0]),
                                *reinterpret_cast<const uint32_t*>(&f0[1]),
                                *reinterpret_cast<const uint32_t*>(&f1[1]),
                                b0, b1);
            }
            base += slice_stride;
        }
#endif
    }
}

template <int cb>
__device__ __forceinline__ void moe_dn_ksplit_w4_warp_loop_slow(
    int bpw,
    const uint32_t* __restrict__ trellis,
    uint32_t* sh_tile_warp,
    int ntiles,
    int kt0,
    int nkt,
    int nt0,
    const half* __restrict__ x_ptr,
    bool x_ok,
    int lane,
    float acc[8][4],
    uint32_t* __restrict__ sh_b3_warp = nullptr)
{
    if (nkt <= 0) return;
    const size_t tile_u32 = (size_t)(8 * bpw);
    const size_t slice_stride = (size_t)ntiles * tile_u32;
    const uint32_t* base = trellis + ((size_t)kt0 * ntiles + nt0) * tile_u32;
    for (int i = 0; i < nkt; ++i) {
        const uint32_t* row_p = base + (size_t)i * slice_stride;
        const int k = (kt0 + i) * 16;
        const uint32_t b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k) : 0u;
        const uint32_t b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k + 8) : 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            half2 f0[2], f1[2];
            moe_decode_tile_slow<cb>(bpw, row_p + (size_t)j * tile_u32, sh_tile_warp, lane, f0, f1);
            es_mma_m16n8k16(acc[j],
                            *reinterpret_cast<const uint32_t*>(&f0[0]),
                            *reinterpret_cast<const uint32_t*>(&f1[0]),
                            *reinterpret_cast<const uint32_t*>(&f0[1]),
                            *reinterpret_cast<const uint32_t*>(&f1[1]),
                            b0, b1);
        }
    }
}

// K-split W=4 (block=128, 0 __syncthreads() in K-loop) grouped Down kernel for TM=8 (rows 2..16).
// Assumes act_buf is already down_suh-rotated by GU epilogue (d_down_suh == nullptr).
template <int bits, int cb>
__global__ __launch_bounds__(128, (bits <= 0) ? 3 : 4)
void moe_exl3_dn_ksplit_w4_kernel(
    const half* __restrict__ act_buf,
    const float* __restrict__ d_weights,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const void* const* __restrict__ d_down_trellis,
    const void* const* __restrict__ d_down_svh,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    int32_t total_pairs,
    const uint8_t* __restrict__ d_down_bpw,
    half* __restrict__ det_partials,
    float* __restrict__ det_f32,
    uint8_t* __restrict__ pair_written,
    int32_t* __restrict__ d_max_row,
    float* __restrict__ dn_sk_partials,
    int32_t* __restrict__ dn_sk_done,
    int32_t split_k,
    const int32_t* __restrict__ d_expert_ids,
    half* __restrict__ fused_out_f16,
    int32_t* __restrict__ fused_done)
{
    constexpr int W = 4;
    constexpr int TM = 8;
    constexpr int SH_STRIDE = 132;
    constexpr float r_scale = 0.088388347648f;

    const int nb = (int)blockIdx.x;
    const int n0 = nb * 128;
    const int nt0 = nb * 8;
    const int ntiles = hidden_dim >> 4;
    const int sk = (int)blockIdx.z;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int lr0 = lane >> 2;
    const int kl = lane & 3;

    const int num_kt = inter_dim >> 4;
    const int kt_per_sk = (num_kt + split_k - 1) / split_k;
    const int kt_sk_start = sk * kt_per_sk;
    int kt_sk_end = kt_sk_start + kt_per_sk;
    if (kt_sk_end > num_kt) kt_sk_end = num_kt;
    const int kt_sk_len = (kt_sk_end > kt_sk_start) ? (kt_sk_end - kt_sk_start) : 0;
    const int per_warp = (kt_sk_len + W - 1) / W;
    const int kt0 = kt_sk_start + warp * per_warp;
    int kt1 = kt0 + per_warp;
    if (kt1 > kt_sk_end) kt1 = kt_sk_end;
    const int nkt = (kt1 > kt0) ? (kt1 - kt0) : 0;

    __shared__ int32_t sh_pair[TM];
    __shared__ float sh_rw[TM];
    alignas(16) __shared__ float sh_red[W][4][SH_STRIDE];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits == 0) ? W : 1][(bits == 0) ? 64 : 1];

    const int num_tiles = *d_num_tiles;

    for (int tile_idx = (int)blockIdx.y; tile_idx < num_tiles; tile_idx += (int)gridDim.y) {
        const int32_t eid = tile_eid[tile_idx];
        const int32_t start = tile_start[tile_idx];
        const int32_t len = tile_len[tile_idx];
        if ((int)threadIdx.x < len) {
            const int32_t p = sorted_pairs[start + threadIdx.x];
            sh_pair[threadIdx.x] = p;
            sh_rw[threadIdx.x] = d_weights[p];
        }
        const uint32_t* trellis = (const uint32_t*)d_down_trellis[eid];
        const half* d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;
        __syncthreads();

        if (tile_idx == (int)blockIdx.y) {
            if (nkt > 0) {
                const int cur_bpw = (bits > 0) ? bits : (int)d_down_bpw[eid];
                if (lane < cur_bpw * 2) {
                    const uint32_t* pf_ptr = trellis + ((size_t)kt0 * ntiles + nt0) * (size_t)(8 * cur_bpw) + (size_t)lane * 32;
                    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(pf_ptr));
                }
            }
            es_internal::es_pdl_wait();
        }

        const bool x_ok = (lr0 < len);
        const half* x_ptr = x_ok ? (act_buf + (size_t)sh_pair[lr0] * (size_t)inter_dim + 2 * kl) : nullptr;

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] = 0.0f;
            acc[j][1] = 0.0f;
            acc[j][2] = 0.0f;
            acc[j][3] = 0.0f;
        }

        if constexpr (bits > 0) {
            moe_dn_ksplit_w4_warp_loop<bits, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, reinterpret_cast<uint32_t*>(sh_red[warp]));
        } else if constexpr (bits == -1) {
            const int bpw = (int)d_down_bpw[eid];
            switch (bpw) {
                case 2: moe_dn_ksplit_w4_warp_loop<2, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                case 3: moe_dn_ksplit_w4_warp_loop<3, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, reinterpret_cast<uint32_t*>(sh_red[warp])); break;
                case 6: moe_dn_ksplit_w4_warp_loop<6, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                default: moe_dn_ksplit_w4_warp_loop<4, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
            }
        } else {
            const int bpw = (int)d_down_bpw[eid];
            switch (bpw) {
                case 2: moe_dn_ksplit_w4_warp_loop<2, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                case 3: moe_dn_ksplit_w4_warp_loop<3, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, reinterpret_cast<uint32_t*>(sh_red[warp])); break;
                case 4: moe_dn_ksplit_w4_warp_loop<4, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                case 5: moe_dn_ksplit_w4_warp_loop<5, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                case 6: moe_dn_ksplit_w4_warp_loop<6, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                default: moe_dn_ksplit_w4_warp_loop_slow<cb>(bpw, trellis, sh_tile[warp], ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
            }
        }

        if (nkt > 0 && tile_idx + (int)gridDim.y < num_tiles) {
            const int32_t next_eid = tile_eid[tile_idx + (int)gridDim.y];
            const uint32_t* next_trellis = (const uint32_t*)d_down_trellis[next_eid];
            const int next_bpw = (bits > 0) ? bits : (int)d_down_bpw[next_eid];
            if (lane < next_bpw * 2) {
                const uint32_t* pf_ptr = next_trellis + ((size_t)kt0 * ntiles + nt0) * (size_t)(8 * next_bpw) + (size_t)lane * 32;
                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(pf_ptr));
            }
        }

        for (int r_pass = 0; r_pass < 2; ++r_pass) {
            const int r_base = r_pass * 4;
            if (r_base >= len) break;
            if (r_pass == 1) __syncthreads();
            if ((kl >> 1) == r_pass) {
                const int rloc = (kl & 1) * 2;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = j * 16 + lr0;
                    sh_red[warp][rloc + 0][col]     = acc[j][0];
                    sh_red[warp][rloc + 1][col]     = acc[j][1];
                    sh_red[warp][rloc + 0][col + 8] = acc[j][2];
                    sh_red[warp][rloc + 1][col + 8] = acc[j][3];
                }
            }
            __syncthreads();

            const int r_cnt = (len - r_base < 4) ? (len - r_base) : 4;
            for (int r = warp; r < r_cnt; r += W) {
                const int32_t p = sh_pair[r_base + r];
                const float rw = sh_rw[r_base + r];
            const int c = lane * 4;
            float d0 = sh_red[0][r][c + 0] + sh_red[1][r][c + 0] + sh_red[2][r][c + 0] + sh_red[3][r][c + 0];
            float d1 = sh_red[0][r][c + 1] + sh_red[1][r][c + 1] + sh_red[2][r][c + 1] + sh_red[3][r][c + 1];
            float d2 = sh_red[0][r][c + 2] + sh_red[1][r][c + 2] + sh_red[2][r][c + 2] + sh_red[3][r][c + 2];
            float d3 = sh_red[0][r][c + 3] + sh_red[1][r][c + 3] + sh_red[2][r][c + 3] + sh_red[3][r][c + 3];

            size_t done_idx = 0;
            if (dn_sk_partials != nullptr) {
                float* dst = dn_sk_partials + (((size_t)sk * (size_t)total_pairs + (size_t)p) * (size_t)hidden_dim) + n0;
                reinterpret_cast<float4*>(dst)[lane] = make_float4(d0, d1, d2, d3);
                es_internal_moe_dn::moe_dn_fence_acq_rel_gpu();
                __syncwarp();
                done_idx = (size_t)p * (size_t)gridDim.x + (size_t)nb;
                int is_last = 0;
                if (lane == 0) {
                    int32_t prev = es_internal_moe_dn::moe_dn_atom_add_acq_rel_gpu(&dn_sk_done[done_idx], 1);
                    is_last = (prev == split_k - 1) ? 1 : 0;
                }
                is_last = __shfl_sync(0xffffffffu, is_last, 0);
                if (!is_last) continue;
                es_internal_moe_dn::moe_dn_fence_acq_rel_gpu();

                d0 = 0.0f;
                d1 = 0.0f;
                d2 = 0.0f;
                d3 = 0.0f;
                for (int s = 0; s < split_k; ++s) {
                    const float* sp = dn_sk_partials + (((size_t)s * (size_t)total_pairs + (size_t)p) * (size_t)hidden_dim) + n0;
                    float4 sv = __ldcg(reinterpret_cast<const float4*>(sp) + lane);
                    d0 += sv.x;
                    d1 += sv.y;
                    d2 += sv.z;
                    d3 += sv.w;
                }
            }

            if (d_svh) {
                moe_fwht128_warp(d0, d1, d2, d3, lane, r_scale);
                es_half4 sv = ((const es_half4*)(d_svh + n0))[lane];
                d0 *= __half2float(__low2half(sv.x));
                d1 *= __half2float(__high2half(sv.x));
                d2 *= __half2float(__low2half(sv.y));
                d3 *= __half2float(__high2half(sv.y));
            }

            const size_t row_off = (size_t)p * (size_t)hidden_dim + (size_t)n0;
            if (det_partials != nullptr) {
                es_half4 h;
                h.x = __floats2half2_rn(rw * d0, rw * d1);
                h.y = __floats2half2_rn(rw * d2, rw * d3);
                es_store_128_half_warp(det_partials + row_off, h, lane);
                if (fused_out_f16 != nullptr && fused_done != nullptr) {
                    es_internal_moe_dn::moe_dn_fence_acq_rel_gpu();
                    __syncwarp();
                    const int32_t row = p / top_k;
                    const int32_t base_p = row * top_k;
                    int valid = 0;
                    if (lane < top_k) {
                        const int32_t ke = d_expert_ids[base_p + lane];
                        const float kw = d_weights[base_p + lane];
                        valid = (ke >= 0 && ke < MOE_MAX_EXPERTS && kw != 0.0f) ? 1 : 0;
                    }
                    const uint32_t valid_mask = __ballot_sync(0xffffffffu, valid != 0);
                    const int expected = __popc(valid_mask);
                    const size_t f_idx = (size_t)row * (size_t)gridDim.x + (size_t)nb;
                    int is_last_row = 0;
                    if (lane == 0) {
                        int32_t prev = es_internal_moe_dn::moe_dn_atom_add_acq_rel_gpu(&fused_done[f_idx], 1);
                        is_last_row = (prev == expected - 1) ? 1 : 0;
                    }
                    is_last_row = __shfl_sync(0xffffffffu, is_last_row, 0);
                    if (is_last_row) {
                        es_internal_moe_dn::moe_dn_fence_acq_rel_gpu();
                        d0 = 0.0f;
                        d1 = 0.0f;
                        d2 = 0.0f;
                        d3 = 0.0f;
                        #pragma unroll 1
                        for (int k = 0; k < top_k; ++k) {
                            if (!((valid_mask >> k) & 1u)) continue;
                            const size_t k_off = (size_t)(base_p + k) * (size_t)hidden_dim + (size_t)n0;
                            const uint2 raw = __ldcg(reinterpret_cast<const uint2*>(det_partials + k_off) + lane);
                            const __half2 h01 = *reinterpret_cast<const __half2*>(&raw.x);
                            const __half2 h23 = *reinterpret_cast<const __half2*>(&raw.y);
                            d0 += __half2float(__low2half(h01));
                            d1 += __half2float(__high2half(h01));
                            d2 += __half2float(__low2half(h23));
                            d3 += __half2float(__high2half(h23));
                        }
                        h.x = __floats2half2_rn(d0, d1);
                        h.y = __floats2half2_rn(d2, d3);
                        es_store_128_half_warp(fused_out_f16 + (size_t)row * (size_t)hidden_dim + (size_t)n0, h, lane);
                        __syncwarp();
                        if (lane == 0) {
                            es_internal_moe_dn::moe_dn_st_release_gpu(&fused_done[f_idx], 0);
                        }
                    }
                }
            } else {
                float* dp = det_f32 + row_off + c;
                *reinterpret_cast<float4*>(dp) = make_float4(rw * d0, rw * d1, rw * d2, rw * d3);
                if (nb == 0 && lane == 0) {
                    pair_written[p] = 1;
                    atomicMax(d_max_row, (p / top_k) + 1);
                }
            }

            if (dn_sk_partials != nullptr) {
                __syncwarp();
                if (lane == 0) {
                    es_internal_moe_dn::moe_dn_st_release_gpu(&dn_sk_done[done_idx], 0);
                }
            }
        }
        }
        if (tile_idx + (int)gridDim.y < num_tiles) {
            __syncthreads();
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

template <int cb>

static cudaError_t launch_moe_dn_ksplit_w4_cb(
    int32_t bits, cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_svh,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k, int32_t total_pairs,
    const uint8_t* d_down_bpw, half* det_partials, float* det_f32, uint8_t* pair_written,
    int32_t* d_max_row, float* dn_sk_partials, int32_t* dn_sk_done, int32_t split_k,
    half* fused_out_f16, int32_t* fused_done)
{
    switch (bits) {
        case -1: return es_internal::launch_kernel_pdl(moe_exl3_dn_ksplit_w4_kernel<-1, cb>, dn_grid, dim3(128, 1, 1), 0, stream, act_buf, d_weights, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, d_expert_ids, fused_out_f16, fused_done);
        case 0: return es_internal::launch_kernel_pdl(moe_exl3_dn_ksplit_w4_kernel<0, cb>, dn_grid, dim3(128, 1, 1), 0, stream, act_buf, d_weights, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, d_expert_ids, fused_out_f16, fused_done);
        case 2: return es_internal::launch_kernel_pdl(moe_exl3_dn_ksplit_w4_kernel<2, cb>, dn_grid, dim3(128, 1, 1), 0, stream, act_buf, d_weights, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, d_expert_ids, fused_out_f16, fused_done);
        case 3: return es_internal::launch_kernel_pdl(moe_exl3_dn_ksplit_w4_kernel<3, cb>, dn_grid, dim3(128, 1, 1), 0, stream, act_buf, d_weights, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, d_expert_ids, fused_out_f16, fused_done);
        case 4: return es_internal::launch_kernel_pdl(moe_exl3_dn_ksplit_w4_kernel<4, cb>, dn_grid, dim3(128, 1, 1), 0, stream, act_buf, d_weights, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, d_expert_ids, fused_out_f16, fused_done);
        case 5: return es_internal::launch_kernel_pdl(moe_exl3_dn_ksplit_w4_kernel<5, cb>, dn_grid, dim3(128, 1, 1), 0, stream, act_buf, d_weights, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, d_expert_ids, fused_out_f16, fused_done);
        default: return cudaErrorInvalidValue;
    }
}


}  // namespace

namespace es_internal_moe_dn {

cudaError_t launch_moe_dn_ksplit_w4_dispatch(
    int32_t bits, int32_t cb, cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_svh,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k, int32_t total_pairs,
    const uint8_t* d_down_bpw, half* det_partials, float* det_f32, uint8_t* pair_written,
    int32_t* d_max_row, float* dn_sk_partials, int32_t* dn_sk_done, int32_t split_k,
    half* fused_out_f16, int32_t* fused_done)
{
    switch (cb) {
        case 0: return launch_moe_dn_ksplit_w4_cb<0>(bits, stream, dn_grid, ws, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, fused_out_f16, fused_done);
        case 1: return launch_moe_dn_ksplit_w4_cb<1>(bits, stream, dn_grid, ws, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, fused_out_f16, fused_done);
        case 2: return launch_moe_dn_ksplit_w4_cb<2>(bits, stream, dn_grid, ws, act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k, fused_out_f16, fused_done);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace es_internal_moe_dn
