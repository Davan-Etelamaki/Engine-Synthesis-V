// K-split W=4, fused W=8, input rotation, and 1-CTA grouping kernels for EXL3 MoE gate+up.

#include "moe_exl3_gu_grouped_internal.cuh"

namespace {

__device__ __forceinline__ void moe_group_fused_1cta_body(
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ tile_eid,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs,
    int32_t tile_tm,
    int32_t* sh_counts,
    int32_t* sh_write_pos,
    int32_t* sh_pair_sum,
    int32_t* sh_tile_sum,
    int32_t* sh_eid)
{
    constexpr int EPT = MOE_MAX_EXPERTS / 256;
    const int tid = (int)threadIdx.x;
    const int base = tid * EPT;
    int32_t cached_eid = -1;
    for (int32_t p = tid; p < total_pairs; p += 256) {
        const int32_t eid = d_expert_ids[p];
        const float rw = d_weights[p];
        if (eid >= 0 && eid < MOE_MAX_EXPERTS && rw != 0.0f) {
            atomicAdd(&sh_counts[eid], 1);
            if (p == tid) cached_eid = eid;
        }
    }
    __syncthreads();

    const bool tm_pow2 = (tile_tm & (tile_tm - 1)) == 0;
    const int tm_shift = __ffs(tile_tm) - 1;
    int32_t c_loc[EPT];
    const int4 cv0 = reinterpret_cast<const int4*>(&sh_counts[base])[0];
    const int4 cv1 = reinterpret_cast<const int4*>(&sh_counts[base])[1];
    c_loc[0] = cv0.x;
    c_loc[1] = cv0.y;
    c_loc[2] = cv0.z;
    c_loc[3] = cv0.w;
    c_loc[4] = cv1.x;
    c_loc[5] = cv1.y;
    c_loc[6] = cv1.z;
    c_loc[7] = cv1.w;
    int32_t p_sum = 0, t_sum = 0;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int32_t c = c_loc[i];
        p_sum += c;
        t_sum += tm_pow2 ? ((c + tile_tm - 1) >> tm_shift) : ((c + tile_tm - 1) / tile_tm);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t wp = p_sum, wt = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t np = __shfl_up_sync(0xffffffffu, wp, off);
        int32_t nt = __shfl_up_sync(0xffffffffu, wt, off);
        if (lane >= off) { wp += np; wt += nt; }
    }
    if (lane == 31) {
        sh_pair_sum[warp] = wp;
        sh_tile_sum[warp] = wt;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t bp = (lane < 8) ? sh_pair_sum[lane] : 0;
        int32_t bt = (lane < 8) ? sh_tile_sum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t np = __shfl_up_sync(0xffffffffu, bp, off);
            int32_t nt = __shfl_up_sync(0xffffffffu, bt, off);
            if (lane >= off) { bp += np; bt += nt; }
        }
        if (lane < 8) {
            sh_pair_sum[lane] = bp;
            sh_tile_sum[lane] = bt;
        }
        if (lane == 7) {
            offsets[MOE_MAX_EXPERTS] = bp;
            *d_num_tiles = bt;
        }
    }
    __syncthreads();

    const int32_t total_tiles = *d_num_tiles;
    int32_t p_cur = (warp > 0 ? sh_pair_sum[warp - 1] : 0) + (wp - p_sum);
    int32_t t_cur = (warp > 0 ? sh_tile_sum[warp - 1] : 0) + (wt - t_sum);
    int32_t off_loc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int32_t e = base + i;
        int32_t c = c_loc[i];
        off_loc[i] = p_cur;
        int32_t rem = c, s = p_cur;
        while (rem > 0) {
            int32_t len = rem > tile_tm ? tile_tm : rem;
            const int32_t dst_t = total_tiles - 1 - t_cur;
            tile_eid[dst_t] = e;
            tile_start[dst_t] = s;
            tile_len[dst_t] = len;
            t_cur += 1;
            s += len;
            rem -= len;
        }
        p_cur += c;
    }
    reinterpret_cast<int4*>(&counts[base])[0] = cv0;
    reinterpret_cast<int4*>(&counts[base])[1] = cv1;
    const int4 ov0 = make_int4(off_loc[0], off_loc[1], off_loc[2], off_loc[3]);
    const int4 ov1 = make_int4(off_loc[4], off_loc[5], off_loc[6], off_loc[7]);
    reinterpret_cast<int4*>(&offsets[base])[0] = ov0;
    reinterpret_cast<int4*>(&offsets[base])[1] = ov1;
    reinterpret_cast<int4*>(&sh_write_pos[base])[0] = ov0;
    reinterpret_cast<int4*>(&sh_write_pos[base])[1] = ov1;
    __syncthreads();

    for (int32_t pbase = 0; pbase < total_pairs; pbase += 256) {
        const int32_t chunk_len = (total_pairs - pbase < 256) ? (total_pairs - pbase) : 256;
        const int32_t p = pbase + tid;
        int32_t eid = -1;
        if (pbase == 0) {
            eid = cached_eid;
        } else if (tid < chunk_len) {
            const int32_t raw_eid = d_expert_ids[p];
            const float rw = d_weights[p];
            if (raw_eid >= 0 && raw_eid < MOE_MAX_EXPERTS && rw != 0.0f) eid = raw_eid;
        }
        sh_eid[tid] = eid;
        __syncthreads();

        const bool has_more = (pbase + 256 < total_pairs);
        int32_t rank = 0;
        bool is_last = true;
        if (eid >= 0) {
            if (!has_more) {
                #pragma unroll 8
                for (int j = 0; j < tid; ++j) {
                    if (sh_eid[j] == eid) ++rank;
                }
            } else {
                #pragma unroll 8
                for (int j = 0; j < chunk_len; ++j) {
                    if (sh_eid[j] == eid) {
                        if (j < tid) ++rank;
                        else if (j > tid) is_last = false;
                    }
                }
            }
            sorted_pairs[sh_write_pos[eid] + rank] = p;
        }
        if (has_more) {
            __syncthreads();
            if (eid >= 0 && is_last) sh_write_pos[eid] += rank + 1;
            __syncthreads();
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

// Pre-rotate hidden_f16 once per (pair, mat) so K-split/fused1cta W=4 GU CTAs read pre-rotated X directly from L1.
// When counts != nullptr, CTA 0 concurrently runs moe_group_fused_1cta_body while CTAs 1..N run rot_x.
__global__ __launch_bounds__(256)
void moe_grouped_rot_x_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ d_expert_ids,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_up_suh,
    half* __restrict__ x_rot,
    int32_t hidden_dim,
    int32_t top_k,
    int32_t total_pairs,
    int32_t rot_gx,
    int32_t rot_gy,
    const float* __restrict__ d_weights = nullptr,
    int32_t* __restrict__ counts = nullptr,
    int32_t* __restrict__ offsets = nullptr,
    int32_t* __restrict__ tile_eid = nullptr,
    int32_t* __restrict__ tile_start = nullptr,
    int32_t* __restrict__ tile_len = nullptr,
    int32_t* __restrict__ d_num_tiles = nullptr,
    int32_t* __restrict__ sorted_pairs = nullptr,
    int32_t tile_tm = 8)
{
    alignas(16) __shared__ int32_t sh_counts[MOE_MAX_EXPERTS];
    alignas(16) __shared__ int32_t sh_write_pos[MOE_MAX_EXPERTS];
    __shared__ int32_t sh_pair_sum[8];
    __shared__ int32_t sh_tile_sum[8];
    __shared__ int32_t sh_eid[256];

    if (counts != nullptr && blockIdx.x == 0) {
        constexpr int EPT = MOE_MAX_EXPERTS / 256;
        const int base = (int)threadIdx.x * EPT;
        reinterpret_cast<int4*>(&sh_counts[base])[0] = make_int4(0, 0, 0, 0);
        reinterpret_cast<int4*>(&sh_counts[base])[1] = make_int4(0, 0, 0, 0);
        __syncthreads();
        es_internal::es_pdl_wait();
        moe_group_fused_1cta_body(
            d_expert_ids, d_weights, counts, offsets,
            tile_eid, tile_start, tile_len, d_num_tiles,
            sorted_pairs, total_pairs, tile_tm,
            sh_counts, sh_write_pos, sh_pair_sum, sh_tile_sum, sh_eid);
        return;
    }

    constexpr float r_scale = 0.088388347648f;
    const int idx = (counts != nullptr) ? ((int)blockIdx.x - 1) : (int)blockIdx.x;
    const int k_blk = idx % rot_gx;
    const int tmp = idx / rot_gx;
    const int p_blk = tmp % rot_gy;
    const int mat = tmp / rot_gy;
    const int k0 = k_blk * 128;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int pair = p_blk * 8 + warp;

    es_internal::es_pdl_wait();
    if (pair < total_pairs) {
        const int32_t eid = d_expert_ids[pair];
        if (eid >= 0) {
            const void* const* d_suh_arr = (mat == 0) ? d_gate_suh : d_up_suh;
            half* x_mat = x_rot + (size_t)mat * (size_t)total_pairs * (size_t)hidden_dim;
            const half* suh = d_suh_arr ? (const half*)d_suh_arr[eid] : nullptr;
            const int32_t row = pair / top_k;
            const half* src = hidden_f16 + (size_t)row * (size_t)hidden_dim + k0;
            half* dst = x_mat + (size_t)pair * (size_t)hidden_dim + k0;
            es_half4 xv = ((const es_half4*)src)[lane];
            if (suh) {
                const uint2 su = __ldg(reinterpret_cast<const uint2*>(suh + k0) + lane);
                const es_half4 sv = *reinterpret_cast<const es_half4*>(&su);
                xv.x = __hmul2(xv.x, sv.x);
                xv.y = __hmul2(xv.y, sv.y);
                float v0 = __half2float(__low2half(xv.x));
                float v1 = __half2float(__high2half(xv.x));
                float v2 = __half2float(__low2half(xv.y));
                float v3 = __half2float(__high2half(xv.y));
                moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
                xv.x = __floats2half2_rn(v0, v1);
                xv.y = __floats2half2_rn(v2, v3);
            }
            ((es_half4*)dst)[lane] = xv;
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

template <int B, int cb, bool X_REL_K = false>
__device__ __forceinline__ void moe_ksplit_w4_warp_loop(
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
        const int k_init = (X_REL_K ? 0 : kt0) * 16;
        uint32_t nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init) : 0u;
        uint32_t nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init + 8) : 0u;
        for (int i = 0; i < nkt; ++i) {
            uint32_t w[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) w[g] = nx[g];
            const uint32_t b0 = nx_b0;
            const uint32_t b1 = nx_b1;
            if (i + 1 < nkt) {
                bp += slice_stride;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    nx[g] = es_ld_evict_first_u32(bp + g * 32, l2_pol);
                }
                const int kn = (X_REL_K ? (i + 1) : (kt0 + i + 1)) * 16;
                nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + kn) : 0u;
                nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + kn + 8) : 0u;
            }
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
            uint4 q0 = (lane < 24) ? es_internal_moe_gu::moe_ld_evict_first_128b_u32x4(bp, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            uint4 q1 = (lane < 24) ? es_internal_moe_gu::moe_ld_evict_first_128b_u32x4(bp + 96, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            const int k_init = (X_REL_K ? 0 : kt0) * 16;
            uint32_t nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init) : 0u;
            uint32_t nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init + 8) : 0u;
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
                        q0 = es_internal_moe_gu::moe_ld_evict_first_128b_u32x4(bp, l2_pol);
                        q1 = es_internal_moe_gu::moe_ld_evict_first_128b_u32x4(bp + 96, l2_pol);
                    }
                    const int kn = (X_REL_K ? (i + 1) : (kt0 + i + 1)) * 16;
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
            const int k_init = (X_REL_K ? 0 : kt0) * 16;
            uint32_t nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init) : 0u;
            uint32_t nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init + 8) : 0u;
            __syncwarp();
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
                    const int kn = (X_REL_K ? (i + 1) : (kt0 + i + 1)) * 16;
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
        const int k_init = (X_REL_K ? 0 : kt0) * 16;
        const uint32_t* bp = base + lane;
        uint32_t nx[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            nx[j] = es_ld_evict_first_u32(bp + j * 32, l2_pol);
        }
        uint32_t nx_b0 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init) : 0u;
        uint32_t nx_b1 = x_ok ? *reinterpret_cast<const uint32_t*>(x_ptr + k_init + 8) : 0u;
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
                const int kn = (X_REL_K ? (i + 1) : (kt0 + i + 1)) * 16;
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
            const int k = (X_REL_K ? i : (kt0 + i)) * 16;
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
        for (int i = 0; i < nkt; ++i) {
            const int k = (X_REL_K ? i : (kt0 + i)) * 16;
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

template <int cb, bool X_REL_K = false>
__device__ __forceinline__ void moe_ksplit_w4_warp_loop_slow(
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
        const int k = (X_REL_K ? i : (kt0 + i)) * 16;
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

// K-split W=4 (block=128, 0 __syncthreads() in K-loop) grouped GU kernel for TM=8 (rows 2..16).
// Grid: (inter_dim / 128, grid_y, 2 * split_k), block: 128.
// Fused epilogue: svh FWHT-128 + SwiGLU + fused d_down_suh FWHT-128.
template <int bits, int cb>
__global__ __launch_bounds__(128, (bits <= 0 || bits == 2 || bits == 5) ? 4 : 5)
void moe_exl3_gu_ksplit_w4_kernel(
    const half* __restrict__ x_rot_gate,
    const half* __restrict__ x_rot_up,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const void* const* __restrict__ d_gate_trellis,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_trellis,
    const void* const* __restrict__ d_up_svh,
    half* __restrict__ act_buf,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t total_pairs,
    const uint8_t* __restrict__ d_gate_bpw,
    const uint8_t* __restrict__ d_up_bpw,
    float* __restrict__ gu_sk_partials,
    int32_t* __restrict__ gu_sk_done,
    int32_t split_k,
    const half* const* __restrict__ d_down_suh)
{
    constexpr int W = 4;
    constexpr int TM = 8;
    constexpr int SH_STRIDE = 132;
    constexpr float r_scale = 0.088388347648f;

    const int nb = (int)blockIdx.x;
    const int n0 = nb * 128;
    const int nt0 = nb * 8;
    const int ntiles = inter_dim >> 4;
    const int mat = (int)blockIdx.z / split_k;
    const int sk = (int)blockIdx.z % split_k;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int lr0 = lane >> 2;
    const int kl = lane & 3;

    const int num_kt = hidden_dim >> 4;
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
    alignas(16) __shared__ float sh_red[W][4][SH_STRIDE];
    __shared__ int sh_do_finalize;
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits == 0) ? W : 1][(bits == 0) ? 64 : 1];

    es_internal::es_pdl_wait();
    const int num_tiles = *d_num_tiles;
    const half* x_mat = (mat == 0) ? x_rot_gate : x_rot_up;

    for (int tile_idx = (int)blockIdx.y; tile_idx < num_tiles; tile_idx += (int)gridDim.y) {
        const int32_t eid = tile_eid[tile_idx];
        const int32_t start = tile_start[tile_idx];
        const int32_t len = tile_len[tile_idx];
        if ((int)threadIdx.x < len) {
            sh_pair[threadIdx.x] = sorted_pairs[start + threadIdx.x];
        }
        const uint32_t* trellis = (const uint32_t*)(mat == 0 ? d_gate_trellis[eid] : d_up_trellis[eid]);
        __syncthreads();

        const bool x_ok = (lr0 < len);
        const half* x_ptr = x_ok ? (x_mat + (size_t)sh_pair[lr0] * (size_t)hidden_dim + 2 * kl) : nullptr;

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] = 0.0f;
            acc[j][1] = 0.0f;
            acc[j][2] = 0.0f;
            acc[j][3] = 0.0f;
        }

        if constexpr (bits > 0) {
            moe_ksplit_w4_warp_loop<bits, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, reinterpret_cast<uint32_t*>(sh_red[warp]));
        } else if constexpr (bits == -1) {
            const int bpw = (int)(mat == 0 ? d_gate_bpw[eid] : d_up_bpw[eid]);
            switch (bpw) {
                case 2: moe_ksplit_w4_warp_loop<2, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                case 3: moe_ksplit_w4_warp_loop<3, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, reinterpret_cast<uint32_t*>(sh_red[warp])); break;
                case 6: moe_ksplit_w4_warp_loop<6, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                default: moe_ksplit_w4_warp_loop<4, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
            }
        } else {
            const int bpw = (int)(mat == 0 ? d_gate_bpw[eid] : d_up_bpw[eid]);
            switch (bpw) {
                case 2: moe_ksplit_w4_warp_loop<2, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                case 3: moe_ksplit_w4_warp_loop<3, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, reinterpret_cast<uint32_t*>(sh_red[warp])); break;
                case 4: moe_ksplit_w4_warp_loop<4, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                case 5: moe_ksplit_w4_warp_loop<5, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                case 6: moe_ksplit_w4_warp_loop<6, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                default: moe_ksplit_w4_warp_loop_slow<cb>(bpw, trellis, sh_tile[warp], ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
            }
        }

        if (kl < 2) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = j * 16 + lr0;
                sh_red[warp][kl * 2 + 0][col]     = acc[j][0];
                sh_red[warp][kl * 2 + 1][col]     = acc[j][1];
                sh_red[warp][kl * 2 + 0][col + 8] = acc[j][2];
                sh_red[warp][kl * 2 + 1][col + 8] = acc[j][3];
            }
        }
        __syncthreads();

        // Store this (mat, sk) CTA's reduced partials to global scratch (rows 0..3).
        const int r_cnt0 = (len < 4) ? len : 4;
        for (int r = warp; r < r_cnt0; r += W) {
            const int32_t p = sh_pair[r];
            float* dst = gu_sk_partials + ((((size_t)mat * (size_t)split_k + (size_t)sk) * (size_t)total_pairs + (size_t)p) * (size_t)inter_dim) + n0;
            const int c = lane * 4;
            float s0 = sh_red[0][r][c + 0] + sh_red[1][r][c + 0] + sh_red[2][r][c + 0] + sh_red[3][r][c + 0];
            float s1 = sh_red[0][r][c + 1] + sh_red[1][r][c + 1] + sh_red[2][r][c + 1] + sh_red[3][r][c + 1];
            float s2 = sh_red[0][r][c + 2] + sh_red[1][r][c + 2] + sh_red[2][r][c + 2] + sh_red[3][r][c + 2];
            float s3 = sh_red[0][r][c + 3] + sh_red[1][r][c + 3] + sh_red[2][r][c + 3] + sh_red[3][r][c + 3];
            reinterpret_cast<float4*>(dst)[lane] = make_float4(s0, s1, s2, s3);
        }
        if (len > 4) {
            __syncthreads();
            if (kl >= 2) {
                const int rloc = (kl - 2) * 2;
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
            const int r_cnt1 = len - 4;
            for (int r = warp; r < r_cnt1; r += W) {
                const int32_t p = sh_pair[4 + r];
                float* dst = gu_sk_partials + ((((size_t)mat * (size_t)split_k + (size_t)sk) * (size_t)total_pairs + (size_t)p) * (size_t)inter_dim) + n0;
                const int c = lane * 4;
                float s0 = sh_red[0][r][c + 0] + sh_red[1][r][c + 0] + sh_red[2][r][c + 0] + sh_red[3][r][c + 0];
                float s1 = sh_red[0][r][c + 1] + sh_red[1][r][c + 1] + sh_red[2][r][c + 1] + sh_red[3][r][c + 1];
                float s2 = sh_red[0][r][c + 2] + sh_red[1][r][c + 2] + sh_red[2][r][c + 2] + sh_red[3][r][c + 2];
                float s3 = sh_red[0][r][c + 3] + sh_red[1][r][c + 3] + sh_red[2][r][c + 3] + sh_red[3][r][c + 3];
                reinterpret_cast<float4*>(dst)[lane] = make_float4(s0, s1, s2, s3);
            }
        }
        if (nkt > 0 && tile_idx + (int)gridDim.y < num_tiles) {
            const int32_t next_eid = tile_eid[tile_idx + (int)gridDim.y];
            const uint32_t* next_trellis = (const uint32_t*)(mat == 0 ? d_gate_trellis[next_eid] : d_up_trellis[next_eid]);
            const int next_bpw = (bits > 0) ? bits : (int)(mat == 0 ? d_gate_bpw[next_eid] : d_up_bpw[next_eid]);
            if (lane < next_bpw * 2) {
                const uint32_t* pf_ptr = next_trellis + ((size_t)kt0 * ntiles + nt0) * (size_t)(8 * next_bpw) + (size_t)lane * 32;
                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(pf_ptr));
            }
        }
        es_internal_moe_gu::moe_fence_acq_rel_gpu();
        __syncthreads();
        const size_t done_idx = (size_t)tile_idx * (size_t)gridDim.x + (size_t)nb;
        if (threadIdx.x == 0) {
            const int32_t arrived = es_internal_moe_gu::moe_atom_add_acq_rel_gpu(&gu_sk_done[done_idx], 1);
            sh_do_finalize = (arrived == 2 * split_k - 1) ? 1 : 0;
        }
        __syncthreads();
        if (sh_do_finalize) {
            es_internal_moe_gu::moe_fence_acq_rel_gpu();
            const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
            const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
            const half* d_suh = d_down_suh ? d_down_suh[eid] : nullptr;
            for (int r = warp; r < len; r += W) {
                const int32_t p = sh_pair[r];
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                for (int s = 0; s < split_k; ++s) {
                    const float* gp = gu_sk_partials + (((size_t)s * (size_t)total_pairs + (size_t)p) * (size_t)inter_dim) + n0;
                    const float4 gv = __ldcg(reinterpret_cast<const float4*>(gp) + lane);
                    g0 += gv.x;
                    g1 += gv.y;
                    g2 += gv.z;
                    g3 += gv.w;

                    const float* up = gu_sk_partials + ((((size_t)split_k + (size_t)s) * (size_t)total_pairs + (size_t)p) * (size_t)inter_dim) + n0;
                    const float4 uv = __ldcg(reinterpret_cast<const float4*>(up) + lane);
                    u0 += uv.x;
                    u1 += uv.y;
                    u2 += uv.z;
                    u3 += uv.w;
                }
                if (g_svh) {
                    moe_fwht128_warp(g0, g1, g2, g3, lane, r_scale);
                    es_half4 sg = ((const es_half4*)(g_svh + n0))[lane];
                    g0 *= __half2float(__low2half(sg.x));
                    g1 *= __half2float(__high2half(sg.x));
                    g2 *= __half2float(__low2half(sg.y));
                    g3 *= __half2float(__high2half(sg.y));
                }
                if (u_svh) {
                    moe_fwht128_warp(u0, u1, u2, u3, lane, r_scale);
                    es_half4 su = ((const es_half4*)(u_svh + n0))[lane];
                    u0 *= __half2float(__low2half(su.x));
                    u1 *= __half2float(__high2half(su.x));
                    u2 *= __half2float(__low2half(su.y));
                    u3 *= __half2float(__high2half(su.y));
                }
                float s0 = __fdividef(g0, 1.0f + __expf(-g0)) * u0;
                float s1 = __fdividef(g1, 1.0f + __expf(-g1)) * u1;
                float s2 = __fdividef(g2, 1.0f + __expf(-g2)) * u2;
                float s3 = __fdividef(g3, 1.0f + __expf(-g3)) * u3;
                if (d_suh) {
                    es_half4 sd = ((const es_half4*)(d_suh + n0))[lane];
                    s0 *= __half2float(__low2half(sd.x));
                    s1 *= __half2float(__high2half(sd.x));
                    s2 *= __half2float(__low2half(sd.y));
                    s3 *= __half2float(__high2half(sd.y));
                    moe_fwht128_warp(s0, s1, s2, s3, lane, r_scale);
                }
                es_half4 outv;
                outv.x = __floats2half2_rn(s0, s1);
                outv.y = __floats2half2_rn(s2, s3);
                es_store_128_half_warp(act_buf + (size_t)p * (size_t)inter_dim + n0, outv, lane);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                es_internal_moe_gu::moe_st_release_gpu(&gu_sk_done[done_idx], 0);
            }
        }
        if (tile_idx + (int)gridDim.y < num_tiles) {
            __syncthreads();
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

// Fused Gate+Up W=8 (block=256, warps 0..3 = Gate, warps 4..7 = Up) single-CTA grouped kernel for split_k == 1.
// Zero gu_sk_partials DRAM traffic, zero global atomics, zero GPU memory fences.
template <int bits, int cb>
__global__ __launch_bounds__(256, (bits <= 0 || bits == 2) ? 1 : 2)
void moe_exl3_gu_fused_w8_kernel(
    const half* __restrict__ x_rot_gate,
    const half* __restrict__ x_rot_up,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const void* const* __restrict__ d_gate_trellis,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_trellis,
    const void* const* __restrict__ d_up_svh,
    half* __restrict__ act_buf,
    int32_t hidden_dim,
    int32_t inter_dim,
    const uint8_t* __restrict__ d_gate_bpw,
    const uint8_t* __restrict__ d_up_bpw,
    const half* const* __restrict__ d_down_suh,
    const half* __restrict__ hidden_f16 = nullptr,
    const void* const* __restrict__ d_gate_suh = nullptr,
    const void* const* __restrict__ d_up_suh = nullptr,
    int32_t top_k = 0)
{
    constexpr int W = 4;
    constexpr int TM = 8;
    constexpr int SH_STRIDE = 132;
    constexpr float r_scale = 0.088388347648f;

    const int nb = (int)blockIdx.x;
    const int n0 = nb * 128;
    const int nt0 = nb * 8;
    const int ntiles = inter_dim >> 4;
    const int warp = (int)threadIdx.x >> 5;
    const int mat = warp >> 2;
    const int lw = warp & 3;
    const int lane = (int)threadIdx.x & 31;
    const int lr0 = lane >> 2;
    const int kl = lane & 3;

    const int num_kt = hidden_dim >> 4;
    const int per_warp = (num_kt + W - 1) / W;
    const int kt0 = lw * per_warp;
    int kt1 = kt0 + per_warp;
    if (kt1 > num_kt) kt1 = num_kt;
    const int nkt = (kt1 > kt0) ? (kt1 - kt0) : 0;

    union __align__(16) GuW8Smem {
        float red[2][W][4][SH_STRIDE];
        half x[2][W][TM][136];
    };
    __shared__ int32_t sh_pair[TM];
    __shared__ int32_t sh_row[TM];
    __shared__ GuW8Smem sh_u;
    auto& sh_red = sh_u.red;
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits == 0) ? 8 : 1][(bits == 0) ? 64 : 1];
    [[maybe_unused]] alignas(16) __shared__ uint32_t sh_b3[(bits == 3 || bits <= 0) ? 8 : 1][(bits == 3 || bits <= 0) ? 192 : 1];

    es_internal::es_pdl_wait();
    const int num_tiles = *d_num_tiles;
    const bool inline_rot = (hidden_f16 != nullptr && top_k > 0);
    const half* x_mat = (mat == 0) ? x_rot_gate : x_rot_up;

    for (int tile_idx = (int)blockIdx.y; tile_idx < num_tiles; tile_idx += (int)gridDim.y) {
        const int32_t eid = tile_eid[tile_idx];
        const int32_t start = tile_start[tile_idx];
        const int32_t len = tile_len[tile_idx];
        if ((int)threadIdx.x < len) {
            const int32_t p = sorted_pairs[start + threadIdx.x];
            sh_pair[threadIdx.x] = p;
            if (inline_rot) sh_row[threadIdx.x] = p / top_k;
        }
        const uint32_t* trellis = (const uint32_t*)(mat == 0 ? d_gate_trellis[eid] : d_up_trellis[eid]);
        __syncthreads();

        const bool x_ok = (lr0 < len);

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] = 0.0f;
            acc[j][1] = 0.0f;
            acc[j][2] = 0.0f;
            acc[j][3] = 0.0f;
        }

        if (inline_rot) {
            const void* const* d_suh_arr = (mat == 0) ? d_gate_suh : d_up_suh;
            const half* suh = d_suh_arr ? (const half*)d_suh_arr[eid] : nullptr;
            const half* x_smem_ptr = x_ok ? (&sh_u.x[mat][lw][lr0][2 * kl]) : nullptr;
            for (int c = 0; c < nkt; c += 8) {
                const int k0 = (kt0 + c) * 16;
                es_half4 sv{};
                if (suh) sv = ((const es_half4*)(suh + k0))[lane];
                for (int r = 0; r < len; ++r) {
                    const half* src = hidden_f16 + (size_t)sh_row[r] * (size_t)hidden_dim + k0;
                    es_half4 xv = ((const es_half4*)src)[lane];
                    if (suh) {
                        xv.x = __hmul2(xv.x, sv.x);
                        xv.y = __hmul2(xv.y, sv.y);
                        float v0 = __half2float(__low2half(xv.x));
                        float v1 = __half2float(__high2half(xv.x));
                        float v2 = __half2float(__low2half(xv.y));
                        float v3 = __half2float(__high2half(xv.y));
                        moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
                        xv.x = __floats2half2_rn(v0, v1);
                        xv.y = __floats2half2_rn(v2, v3);
                    }
                    ((es_half4*)&sh_u.x[mat][lw][r][0])[lane] = xv;
                }
                __syncwarp();
                if constexpr (bits > 0) {
                    moe_ksplit_w4_warp_loop<bits, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc, sh_b3[warp]);
                } else if constexpr (bits == -1) {
                    const int bpw = (int)(mat == 0 ? d_gate_bpw[eid] : d_up_bpw[eid]);
                    switch (bpw) {
                        case 2: moe_ksplit_w4_warp_loop<2, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc); break;
                        case 3: moe_ksplit_w4_warp_loop<3, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc, sh_b3[warp]); break;
                        case 6: moe_ksplit_w4_warp_loop<6, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc); break;
                        default: moe_ksplit_w4_warp_loop<4, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc); break;
                    }
                } else {
                    const int bpw = (int)(mat == 0 ? d_gate_bpw[eid] : d_up_bpw[eid]);
                    switch (bpw) {
                        case 2: moe_ksplit_w4_warp_loop<2, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc); break;
                        case 3: moe_ksplit_w4_warp_loop<3, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc, sh_b3[warp]); break;
                        case 4: moe_ksplit_w4_warp_loop<4, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc); break;
                        case 5: moe_ksplit_w4_warp_loop<5, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc); break;
                        case 6: moe_ksplit_w4_warp_loop<6, cb, true>(trellis, ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc); break;
                        default: moe_ksplit_w4_warp_loop_slow<cb, true>(bpw, trellis, sh_tile[warp], ntiles, kt0 + c, 8, nt0, x_smem_ptr, x_ok, lane, acc); break;
                    }
                }
            }
            __syncthreads();
        } else {
            const half* x_ptr = x_ok ? (x_mat + (size_t)sh_pair[lr0] * (size_t)hidden_dim + 2 * kl) : nullptr;
            if constexpr (bits > 0) {
                moe_ksplit_w4_warp_loop<bits, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, sh_b3[warp]);
            } else if constexpr (bits == -1) {
                const int bpw = (int)(mat == 0 ? d_gate_bpw[eid] : d_up_bpw[eid]);
                switch (bpw) {
                    case 2: moe_ksplit_w4_warp_loop<2, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                    case 3: moe_ksplit_w4_warp_loop<3, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, sh_b3[warp]); break;
                    case 6: moe_ksplit_w4_warp_loop<6, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                    default: moe_ksplit_w4_warp_loop<4, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                }
            } else {
                const int bpw = (int)(mat == 0 ? d_gate_bpw[eid] : d_up_bpw[eid]);
                switch (bpw) {
                    case 2: moe_ksplit_w4_warp_loop<2, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                    case 3: moe_ksplit_w4_warp_loop<3, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc, sh_b3[warp]); break;
                    case 4: moe_ksplit_w4_warp_loop<4, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                    case 5: moe_ksplit_w4_warp_loop<5, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                    case 6: moe_ksplit_w4_warp_loop<6, cb>(trellis, ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                    default: moe_ksplit_w4_warp_loop_slow<cb>(bpw, trellis, sh_tile[warp], ntiles, kt0, nkt, nt0, x_ptr, x_ok, lane, acc); break;
                }
            }
        }

        const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
        const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
        const half* d_suh = d_down_suh ? d_down_suh[eid] : nullptr;

        for (int r_pass = 0; r_pass < 2; ++r_pass) {
            const int r_base = r_pass * 4;
            if (r_base >= len) break;
            if (r_pass == 1) __syncthreads();
            if ((kl >> 1) == r_pass) {
                const int rloc = (kl & 1) * 2;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = j * 16 + lr0;
                    sh_red[mat][lw][rloc + 0][col]     = acc[j][0];
                    sh_red[mat][lw][rloc + 1][col]     = acc[j][1];
                    sh_red[mat][lw][rloc + 0][col + 8] = acc[j][2];
                    sh_red[mat][lw][rloc + 1][col + 8] = acc[j][3];
                }
            }
            __syncthreads();

            if (mat == 0) {
                const int r_cnt = (len - r_base < 4) ? (len - r_base) : 4;
                for (int r = lw; r < r_cnt; r += W) {
                    const int32_t p = sh_pair[r_base + r];
                    const int c = lane * 4;
                    float g0 = sh_red[0][0][r][c + 0] + sh_red[0][1][r][c + 0] + sh_red[0][2][r][c + 0] + sh_red[0][3][r][c + 0];
                    float g1 = sh_red[0][0][r][c + 1] + sh_red[0][1][r][c + 1] + sh_red[0][2][r][c + 1] + sh_red[0][3][r][c + 1];
                    float g2 = sh_red[0][0][r][c + 2] + sh_red[0][1][r][c + 2] + sh_red[0][2][r][c + 2] + sh_red[0][3][r][c + 2];
                    float g3 = sh_red[0][0][r][c + 3] + sh_red[0][1][r][c + 3] + sh_red[0][2][r][c + 3] + sh_red[0][3][r][c + 3];
                    float u0 = sh_red[1][0][r][c + 0] + sh_red[1][1][r][c + 0] + sh_red[1][2][r][c + 0] + sh_red[1][3][r][c + 0];
                    float u1 = sh_red[1][0][r][c + 1] + sh_red[1][1][r][c + 1] + sh_red[1][2][r][c + 1] + sh_red[1][3][r][c + 1];
                    float u2 = sh_red[1][0][r][c + 2] + sh_red[1][1][r][c + 2] + sh_red[1][2][r][c + 2] + sh_red[1][3][r][c + 2];
                    float u3 = sh_red[1][0][r][c + 3] + sh_red[1][1][r][c + 3] + sh_red[1][2][r][c + 3] + sh_red[1][3][r][c + 3];

                    if (g_svh) {
                        moe_fwht128_warp(g0, g1, g2, g3, lane, r_scale);
                        es_half4 sg = ((const es_half4*)(g_svh + n0))[lane];
                        g0 *= __half2float(__low2half(sg.x));
                        g1 *= __half2float(__high2half(sg.x));
                        g2 *= __half2float(__low2half(sg.y));
                        g3 *= __half2float(__high2half(sg.y));
                    }
                    if (u_svh) {
                        moe_fwht128_warp(u0, u1, u2, u3, lane, r_scale);
                        es_half4 su = ((const es_half4*)(u_svh + n0))[lane];
                        u0 *= __half2float(__low2half(su.x));
                        u1 *= __half2float(__high2half(su.x));
                        u2 *= __half2float(__low2half(su.y));
                        u3 *= __half2float(__high2half(su.y));
                    }

                    float s0 = __fdividef(g0, 1.0f + __expf(-g0)) * u0;
                    float s1 = __fdividef(g1, 1.0f + __expf(-g1)) * u1;
                    float s2 = __fdividef(g2, 1.0f + __expf(-g2)) * u2;
                    float s3 = __fdividef(g3, 1.0f + __expf(-g3)) * u3;

                    if (d_suh) {
                        es_half4 sd = ((const es_half4*)(d_suh + n0))[lane];
                        s0 *= __half2float(__low2half(sd.x));
                        s1 *= __half2float(__high2half(sd.x));
                        s2 *= __half2float(__low2half(sd.y));
                        s3 *= __half2float(__high2half(sd.y));
                        moe_fwht128_warp(s0, s1, s2, s3, lane, r_scale);
                    }

                    es_half4 outv;
                    outv.x = __floats2half2_rn(s0, s1);
                    outv.y = __floats2half2_rn(s2, s3);
                    es_store_128_half_warp(act_buf + (size_t)p * (size_t)inter_dim + n0, outv, lane);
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
static cudaError_t launch_moe_gu_fused_w8_cb(
    int32_t bits, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* x_rot_gate, const half* x_rot_up,
    const void* const* d_gate_trellis, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh,
    const half* hidden_f16,
    const void* const* d_gate_suh,
    const void* const* d_up_suh,
    int32_t top_k)
{
    switch (bits) {
        case -1: return es_internal::launch_kernel_pdl(moe_exl3_gu_fused_w8_kernel<-1, cb>, gu_grid, dim3(256, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, d_gate_bpw, d_up_bpw, reinterpret_cast<const half* const*>(d_down_suh), hidden_f16, d_gate_suh, d_up_suh, top_k);
        case 0: return es_internal::launch_kernel_pdl(moe_exl3_gu_fused_w8_kernel<0, cb>, gu_grid, dim3(256, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, d_gate_bpw, d_up_bpw, reinterpret_cast<const half* const*>(d_down_suh), hidden_f16, d_gate_suh, d_up_suh, top_k);
        case 2: return es_internal::launch_kernel_pdl(moe_exl3_gu_fused_w8_kernel<2, cb>, gu_grid, dim3(256, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, nullptr, nullptr, reinterpret_cast<const half* const*>(d_down_suh), hidden_f16, d_gate_suh, d_up_suh, top_k);
        case 3: return es_internal::launch_kernel_pdl(moe_exl3_gu_fused_w8_kernel<3, cb>, gu_grid, dim3(256, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, nullptr, nullptr, reinterpret_cast<const half* const*>(d_down_suh), hidden_f16, d_gate_suh, d_up_suh, top_k);
        case 4: return es_internal::launch_kernel_pdl(moe_exl3_gu_fused_w8_kernel<4, cb>, gu_grid, dim3(256, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, nullptr, nullptr, reinterpret_cast<const half* const*>(d_down_suh), hidden_f16, d_gate_suh, d_up_suh, top_k);
        case 5: return es_internal::launch_kernel_pdl(moe_exl3_gu_fused_w8_kernel<5, cb>, gu_grid, dim3(256, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, nullptr, nullptr, reinterpret_cast<const half* const*>(d_down_suh), hidden_f16, d_gate_suh, d_up_suh, top_k);
        default: return cudaErrorInvalidValue;
    }
}


template <int cb>
static cudaError_t launch_moe_gu_ksplit_w4_cb(
    int32_t bits, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* x_rot_gate, const half* x_rot_up,
    const void* const* d_gate_trellis, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t total_pairs,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k,
    const void* const* d_down_suh)
{
    switch (bits) {
        case -1: return es_internal::launch_kernel_pdl(moe_exl3_gu_ksplit_w4_kernel<-1, cb>, gu_grid, dim3(128, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, reinterpret_cast<const half* const*>(d_down_suh));
        case 0: return es_internal::launch_kernel_pdl(moe_exl3_gu_ksplit_w4_kernel<0, cb>, gu_grid, dim3(128, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, reinterpret_cast<const half* const*>(d_down_suh));
        case 2: return es_internal::launch_kernel_pdl(moe_exl3_gu_ksplit_w4_kernel<2, cb>, gu_grid, dim3(128, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, reinterpret_cast<const half* const*>(d_down_suh));
        case 3: return es_internal::launch_kernel_pdl(moe_exl3_gu_ksplit_w4_kernel<3, cb>, gu_grid, dim3(128, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, reinterpret_cast<const half* const*>(d_down_suh));
        case 4: return es_internal::launch_kernel_pdl(moe_exl3_gu_ksplit_w4_kernel<4, cb>, gu_grid, dim3(128, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, reinterpret_cast<const half* const*>(d_down_suh));
        case 5: return es_internal::launch_kernel_pdl(moe_exl3_gu_ksplit_w4_kernel<5, cb>, gu_grid, dim3(128, 1, 1), 0, stream, x_rot_gate, x_rot_up, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, reinterpret_cast<const half* const*>(d_down_suh));
        default: return cudaErrorInvalidValue;
    }
}


__global__ __launch_bounds__(256)
void moe_group_fused_1cta_kernel(
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ tile_eid,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs,
    int32_t tile_tm)
{
    alignas(16) __shared__ int32_t sh_counts[MOE_MAX_EXPERTS];
    alignas(16) __shared__ int32_t sh_write_pos[MOE_MAX_EXPERTS];
    __shared__ int32_t sh_pair_sum[8];
    __shared__ int32_t sh_tile_sum[8];
    __shared__ int32_t sh_eid[256];

    constexpr int EPT = MOE_MAX_EXPERTS / 256;
    const int base = (int)threadIdx.x * EPT;
    reinterpret_cast<int4*>(&sh_counts[base])[0] = make_int4(0, 0, 0, 0);
    reinterpret_cast<int4*>(&sh_counts[base])[1] = make_int4(0, 0, 0, 0);
    __syncthreads();
    es_internal::es_pdl_wait();

    moe_group_fused_1cta_body(
        d_expert_ids, d_weights, counts, offsets,
        tile_eid, tile_start, tile_len, d_num_tiles,
        sorted_pairs, total_pairs, tile_tm,
        sh_counts, sh_write_pos, sh_pair_sum, sh_tile_sum, sh_eid);
    es_internal::es_pdl_trigger_block();
}

}  // namespace

namespace es_internal_moe_gu {

cudaError_t launch_moe_gu_fused_w8_dispatch(
    int32_t bits, int32_t cb, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* x_rot_gate, const half* x_rot_up,
    const void* const* d_gate_trellis, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh,
    const half* hidden_f16,
    const void* const* d_gate_suh,
    const void* const* d_up_suh,
    int32_t top_k)
{
    switch (cb) {
        case 0: return launch_moe_gu_fused_w8_cb<0>(bits, stream, gu_grid, ws, x_rot_gate, x_rot_up, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, d_gate_bpw, d_up_bpw, d_down_suh, hidden_f16, d_gate_suh, d_up_suh, top_k);
        case 1: return launch_moe_gu_fused_w8_cb<1>(bits, stream, gu_grid, ws, x_rot_gate, x_rot_up, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, d_gate_bpw, d_up_bpw, d_down_suh, hidden_f16, d_gate_suh, d_up_suh, top_k);
        case 2: return launch_moe_gu_fused_w8_cb<2>(bits, stream, gu_grid, ws, x_rot_gate, x_rot_up, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, d_gate_bpw, d_up_bpw, d_down_suh, hidden_f16, d_gate_suh, d_up_suh, top_k);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch_moe_gu_ksplit_w4_dispatch(
    int32_t bits, int32_t cb, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* x_rot_gate, const half* x_rot_up,
    const void* const* d_gate_trellis, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t total_pairs,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k,
    const void* const* d_down_suh)
{
    switch (cb) {
        case 0: return launch_moe_gu_ksplit_w4_cb<0>(bits, stream, gu_grid, ws, x_rot_gate, x_rot_up, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 1: return launch_moe_gu_ksplit_w4_cb<1>(bits, stream, gu_grid, ws, x_rot_gate, x_rot_up, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 2: return launch_moe_gu_ksplit_w4_cb<2>(bits, stream, gu_grid, ws, x_rot_gate, x_rot_up, d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh, act_buf, hidden_dim, inter_dim, total_pairs, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        default: return cudaErrorInvalidValue;
    }
}


cudaError_t launch_moe_grouped_rot_x(
    cudaStream_t stream, dim3 rot_grid, const half* hidden_f16, const int32_t* d_expert_ids,
    const void* const* d_gate_suh, const void* const* d_up_suh, half* x_rot,
    int32_t hidden_dim, int32_t top_k, int32_t total_pairs, int32_t rot_gx, int32_t rot_gy,
    const float* d_weights, const MoeRuntimeWorkspace* ws_opt, int32_t tile_tm)
{
    return es_internal::launch_kernel_pdl(
        moe_grouped_rot_x_kernel, rot_grid, dim3(256, 1, 1), 0, stream,
        hidden_f16, d_expert_ids, d_gate_suh, d_up_suh, x_rot, hidden_dim, top_k, total_pairs,
        rot_gx, rot_gy,
        ws_opt ? d_weights : nullptr,
        ws_opt ? ws_opt->counts : nullptr,
        ws_opt ? ws_opt->offsets : nullptr,
        ws_opt ? ws_opt->tile_eid : nullptr,
        ws_opt ? ws_opt->tile_start : nullptr,
        ws_opt ? ws_opt->tile_len : nullptr,
        ws_opt ? ws_opt->d_num_tiles : nullptr,
        ws_opt ? ws_opt->sorted_pairs : nullptr,
        tile_tm);
}

cudaError_t launch_moe_group_fused_1cta_impl(
    cudaStream_t stream, const MoeRuntimeWorkspace& ws,
    const int32_t* d_expert_ids, const float* d_weights,
    int32_t total_pairs, int32_t tile_tm)
{
    return es_internal::launch_kernel_pdl(
        moe_group_fused_1cta_kernel, dim3(1, 1, 1), dim3(256, 1, 1), 0, stream,
        d_expert_ids, d_weights, ws.counts, ws.offsets,
        ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles,
        ws.sorted_pairs, total_pairs, tile_tm);
}

}  // namespace es_internal_moe_gu
