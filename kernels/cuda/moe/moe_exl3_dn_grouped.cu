#include "moe/moe_common.cuh"

namespace {

template <int bits, int cb, int TM = MOE_GROUP_TM>
__global__ __launch_bounds__(256, 2)
void moe_exl3_down_accum_grouped_kernel(
    const half* __restrict__ act_buf,
    const float* __restrict__ d_weights,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const void* const* __restrict__ d_down_trellis,
    const void* const* __restrict__ d_down_suh,
    const void* const* __restrict__ d_down_svh,
    float* __restrict__ out_f32,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    const uint8_t* __restrict__ d_down_bpw = nullptr,
    half* __restrict__ det_partials = nullptr)
{
    static_assert(TM == 64, "Grouped MoE MMA kernel requires TM == 64 (4x m16n8k16 M-tiles)");
    constexpr int CHUNK_K = 128;
    constexpr int SH_OUT_STRIDE = 128 + 8;  // 136 floats (16B aligned)
    constexpr int TILE_U32 = 8 * bits;

    int num_tiles = *d_num_tiles;
    if ((int)blockIdx.y >= num_tiles) return;

    int nb = (int)blockIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kl = lane & 3;
    int lr0 = lane >> 2;
    int n0 = nb * 128;
    int nt = nb * 8 + warp;
    int ntiles = hidden_dim >> 4;
    bool nt_valid = (nt < ntiles);

    // 2-stage cp.async buffer (32 KiB) aliases epilogue staging (4,352 B); total static smem <= 36 KiB.
    alignas(16) __shared__ uint4 sh_stage[2 * TM * 16];
    float (*sh_out)[SH_OUT_STRIDE] = reinterpret_cast<float (*)[SH_OUT_STRIDE]>(sh_stage);
    __shared__ int32_t sh_pair[TM];
    __shared__ int32_t sh_row[TM];
    __shared__ float sh_rw[TM];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits == 0 || bits > 5) ? 8 : 1][(bits == 0 || bits > 5) ? 64 : 1];

    [[maybe_unused]] const bool lane_in = (TILE_U32 >= 32 || lane < TILE_U32);
    constexpr float r_scale = 0.088388347648f;

    for (int tile_idx = (int)blockIdx.y; tile_idx < num_tiles; tile_idx += (int)gridDim.y) {
        int32_t eid = tile_eid[tile_idx];
        int32_t start = tile_start[tile_idx];
        int32_t len = tile_len[tile_idx];

        if ((int)threadIdx.x < len) {
            int32_t p = sorted_pairs[start + threadIdx.x];
            sh_pair[threadIdx.x] = p;
            sh_row[threadIdx.x] = p / top_k;
            sh_rw[threadIdx.x] = d_weights[p];
        }
        __syncthreads();

        const uint32_t* d_trellis = (const uint32_t*)d_down_trellis[eid];
        const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;
        const half* d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;

        float c0_0[4] = {}, c0_1[4] = {}, c0_2[4] = {}, c0_3[4] = {};
        float c1_0[4] = {}, c1_1[4] = {}, c1_2[4] = {}, c1_3[4] = {};

        const bool has_m1 = (len > 16);
        const bool has_m2 = (len > 32);
        const bool has_m3 = (len > 48);

        auto issue_load_chunk = [&](int stg, int k0_load) {
            int clen = inter_dim - k0_load;
            if (clen > CHUNK_K) clen = CHUNK_K;
            int n_vec16 = clen >> 3;
            uint4* dst_stage = sh_stage + stg * (TM * 16);
            int col16 = threadIdx.x & 15;
            int m0 = threadIdx.x >> 4;
            #pragma unroll
            for (int m = m0; m < TM; m += 16) {
                if (m < len && col16 < n_vec16) {
                    const half* src = act_buf + (int64_t)sh_pair[m] * inter_dim + k0_load + col16 * 8;
                    es_cp_async_cg_16(&dst_stage[m * 16 + (col16 ^ (m & 7))], src);
                }
            }
            es_cp_async_commit_group();
        };

        auto mma_m4_k32 = [&](uint32_t b00_0, uint32_t b01_0, uint32_t b10_0, uint32_t b11_0,
                              uint32_t b00_1, uint32_t b01_1, uint32_t b10_1, uint32_t b11_1,
                              const uint4* src_x, int tk) {
            int col16_0 = tk * 2 + (lane >> 4);
            int col16_1 = (tk + 1) * 2 + (lane >> 4);
            int r0 = lane & 15;
            uint32_t a0, a1, a2, a3;
            uint32_t d0, d1, d2, d3;
            {
                int rs = (r0 < len) ? r0 : 0;
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_0 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00_0, b01_0);
                es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10_0, b11_0);
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_1 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3, b00_1, b01_1);
                es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3, b10_1, b11_1);
                es_mma_f16_flush(c0_0, d0, d1);
                es_mma_f16_flush(c1_0, d2, d3);
            }
            if (has_m1) {
                int rs = (r0 + 16 < len) ? (r0 + 16) : 0;
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_0 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00_0, b01_0);
                es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10_0, b11_0);
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_1 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3, b00_1, b01_1);
                es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3, b10_1, b11_1);
                es_mma_f16_flush(c0_1, d0, d1);
                es_mma_f16_flush(c1_1, d2, d3);
            }
            if (has_m2) {
                int rs = (r0 + 32 < len) ? (r0 + 32) : 0;
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_0 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00_0, b01_0);
                es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10_0, b11_0);
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_1 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3, b00_1, b01_1);
                es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3, b10_1, b11_1);
                es_mma_f16_flush(c0_2, d0, d1);
                es_mma_f16_flush(c1_2, d2, d3);
            }
            if (has_m3) {
                int rs = (r0 + 48 < len) ? (r0 + 48) : 0;
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_0 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00_0, b01_0);
                es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10_0, b11_0);
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_1 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3, b00_1, b01_1);
                es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3, b10_1, b11_1);
                es_mma_f16_flush(c0_3, d0, d1);
                es_mma_f16_flush(c1_3, d2, d3);
            }
        };

        auto mma_m4_k16 = [&](uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11,
                              const uint4* src_x, int tk) {
            int col16 = tk * 2 + (lane >> 4);
            int r0 = lane & 15;
            uint32_t a0, a1, a2, a3;
            uint32_t d0, d1, d2, d3;
            {
                int rs = (r0 < len) ? r0 : 0;
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00, b01);
                es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10, b11);
                es_mma_f16_flush(c0_0, d0, d1);
                es_mma_f16_flush(c1_0, d2, d3);
            }
            if (has_m1) {
                int rs = (r0 + 16 < len) ? (r0 + 16) : 0;
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00, b01);
                es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10, b11);
                es_mma_f16_flush(c0_1, d0, d1);
                es_mma_f16_flush(c1_1, d2, d3);
            }
            if (has_m2) {
                int rs = (r0 + 32 < len) ? (r0 + 32) : 0;
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00, b01);
                es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10, b11);
                es_mma_f16_flush(c0_2, d0, d1);
                es_mma_f16_flush(c1_2, d2, d3);
            }
            if (has_m3) {
                int rs = (r0 + 48 < len) ? (r0 + 48) : 0;
                es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
                es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00, b01);
                es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10, b11);
                es_mma_f16_flush(c0_3, d0, d1);
                es_mma_f16_flush(c1_3, d2, d3);
            }
        };

        const int num_chunks = (inter_dim + CHUNK_K - 1) / CHUNK_K;
        int stage = 0;
        if (num_chunks > 0) {
            issue_load_chunk(0, 0);
        }

        for (int ch = 0; ch < num_chunks; ++ch) {
            int k0 = ch * CHUNK_K;
            int chunk_len = inter_dim - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

            if (ch + 1 < num_chunks) {
                issue_load_chunk(stage ^ 1, k0 + CHUNK_K);
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            uint4* cur_x = sh_stage + stage * (TM * 16);
            if (d_suh) {
                es_half4 sd = ((const es_half4*)(d_suh + k0))[lane];
                for (int m = warp; m < len; m += 8) {
                    es_half4* rp = reinterpret_cast<es_half4*>(&cur_x[m * 16 + ((lane >> 1) ^ (m & 7))]);
                    es_half4 v = rp[lane & 1];
                    v.x = __hmul2(v.x, sd.x);
                    v.y = __hmul2(v.y, sd.y);
                    float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
                    float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
                    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                    es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                    rp[lane & 1] = v;
                }
                __syncthreads();
            }

            if (nt_valid) {
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                if (chunk_kt > 0) {
                    size_t tile_off = ((size_t)kt_base * ntiles + nt) * TILE_U32;
                    const size_t slice_stride = (size_t)ntiles * TILE_U32;

                    if constexpr (bits >= 1 && bits <= 4) {
                        uint32_t d_pf0 = 0u, d_pf1 = 0u;
                        if (lane_in) {
                            d_pf0 = __ldcs(d_trellis + tile_off + lane);
                            if (chunk_kt > 1) {
                                d_pf1 = __ldcs(d_trellis + tile_off + slice_stride + lane);
                            }
                        }

                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            uint32_t cur_d0 = d_pf0, cur_d1 = d_pf1;
                            if (tk + 2 < chunk_kt && lane_in) {
                                size_t off2 = tile_off + (size_t)(tk + 2) * slice_stride;
                                d_pf0 = __ldcs(d_trellis + off2 + lane);
                                if (tk + 3 < chunk_kt) {
                                    d_pf1 = __ldcs(d_trellis + off2 + slice_stride + lane);
                                }
                            }

                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                es_dq_shfl<bits, cb>(cur_d0, lane, f0_0, f1_0);
                                es_dq_shfl<bits, cb>(cur_d1, lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_x, tk);
                            } else {
                                es_dq_shfl<bits, cb>(cur_d0, lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_x, tk);
                            }
                        }
                    } else if constexpr (bits == 5) {
                        uint32_t d_lo0 = __ldcs(d_trellis + tile_off + lane);
                        uint32_t d_hi0 = (lane < 8) ? __ldcs(d_trellis + tile_off + 32 + lane) : 0u;
                        uint32_t d_lo1 = 0u, d_hi1 = 0u;
                        if (chunk_kt > 1) {
                            size_t off1 = tile_off + slice_stride;
                            d_lo1 = __ldcs(d_trellis + off1 + lane);
                            if (lane < 8) d_hi1 = __ldcs(d_trellis + off1 + 32 + lane);
                        }

                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            uint32_t cur_lo0 = d_lo0, cur_hi0 = d_hi0;
                            uint32_t cur_lo1 = d_lo1, cur_hi1 = d_hi1;
                            if (tk + 2 < chunk_kt) {
                                size_t off2 = tile_off + (size_t)(tk + 2) * slice_stride;
                                d_lo0 = __ldcs(d_trellis + off2 + lane);
                                if (lane < 8) d_hi0 = __ldcs(d_trellis + off2 + 32 + lane);
                                if (tk + 3 < chunk_kt) {
                                    size_t off3 = off2 + slice_stride;
                                    d_lo1 = __ldcs(d_trellis + off3 + lane);
                                    if (lane < 8) d_hi1 = __ldcs(d_trellis + off3 + 32 + lane);
                                }
                            }

                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                es_dq5_shfl<cb>(cur_lo0, cur_hi0, lane, f0_0, f1_0);
                                es_dq5_shfl<cb>(cur_lo1, cur_hi1, lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_x, tk);
                            } else {
                                es_dq5_shfl<cb>(cur_lo0, cur_hi0, lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_x, tk);
                            }
                        }
                    } else if constexpr (bits > 5) {
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile<bits, cb>(d_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile<bits, cb>(d_trellis + tile_off + slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_x, tk);
                                tile_off += 2 * slice_stride;
                            } else {
                                moe_decode_tile<bits, cb>(d_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_x, tk);
                                tile_off += slice_stride;
                            }
                        }
                    } else {
                        const int d_bpw = (int)d_down_bpw[eid];
                        const size_t d_tile_u32 = (size_t)(8 * d_bpw);
                        size_t d_tile_off = ((size_t)kt_base * ntiles + nt) * d_tile_u32;
                        const size_t d_slice_stride = (size_t)ntiles * d_tile_u32;

                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile_dyn<cb>(d_bpw, d_trellis + d_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile_dyn<cb>(d_bpw, d_trellis + d_tile_off + d_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_x, tk);
                                d_tile_off += 2 * d_slice_stride;
                            } else {
                                moe_decode_tile_dyn<cb>(d_bpw, d_trellis + d_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_x, tk);
                                d_tile_off += d_slice_stride;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            stage ^= 1;
        }

        // Epilogue: finalize 8 tokens in parallel across all 8 warps using FP32 atomicAdd.
        int col0 = warp * 16 + kl * 2;
        for (int blk = 0; blk < 8; ++blk) {
            int m_base = blk * 8;
            if (m_base >= len) break;

            float d00, d01, d08, d09;
            if (blk == 0) {
                d00 = c0_0[0]; d01 = c0_0[1]; d08 = c1_0[0]; d09 = c1_0[1];
            } else if (blk == 1) {
                d00 = c0_0[2]; d01 = c0_0[3]; d08 = c1_0[2]; d09 = c1_0[3];
            } else if (blk == 2) {
                d00 = c0_1[0]; d01 = c0_1[1]; d08 = c1_1[0]; d09 = c1_1[1];
            } else if (blk == 3) {
                d00 = c0_1[2]; d01 = c0_1[3]; d08 = c1_1[2]; d09 = c1_1[3];
            } else if (blk == 4) {
                d00 = c0_2[0]; d01 = c0_2[1]; d08 = c1_2[0]; d09 = c1_2[1];
            } else if (blk == 5) {
                d00 = c0_2[2]; d01 = c0_2[3]; d08 = c1_2[2]; d09 = c1_2[3];
            } else if (blk == 6) {
                d00 = c0_3[0]; d01 = c0_3[1]; d08 = c1_3[0]; d09 = c1_3[1];
            } else {
                d00 = c0_3[2]; d01 = c0_3[3]; d08 = c1_3[2]; d09 = c1_3[3];
            }

            sh_out[lr0][col0]     = nt_valid ? d00 : 0.0f;
            sh_out[lr0][col0 + 1] = nt_valid ? d01 : 0.0f;
            sh_out[lr0][col0 + 8] = nt_valid ? d08 : 0.0f;
            sh_out[lr0][col0 + 9] = nt_valid ? d09 : 0.0f;
            __syncthreads();

            int m = m_base + warp;
            if (m < len) {
                float rw = sh_rw[m];
                float dv[4];
                moe_finalize_svh_128(&sh_out[warp][0], d_svh, n0, lane, dv);
                if (n0 + lane * 4 < hidden_dim) {
                    if (det_partials != nullptr) {
                        half* dp = det_partials + (int64_t)sh_pair[m] * hidden_dim + n0 + lane * 4;
                        if (n0 + lane * 4 + 4 <= hidden_dim && (((uintptr_t)dp & 7) == 0)) {
                            es_half4 h;
                            h.x = __floats2half2_rn(rw * dv[0], rw * dv[1]);
                            h.y = __floats2half2_rn(rw * dv[2], rw * dv[3]);
                            *reinterpret_cast<es_half4*>(dp) = h;
                        } else {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (n0 + lane * 4 + c < hidden_dim) {
                                    dp[c] = __float2half_rn(rw * dv[c]);
                                }
                            }
                        }
                    } else {
                        int32_t r = sh_row[m];
                        float* dp = out_f32 + (int64_t)r * hidden_dim + n0 + lane * 4;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            atomicAdd(dp + c, rw * dv[c]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int bits, int cb>
static cudaError_t launch_moe_dn_grouped(
    cudaStream_t stream,
    dim3 dn_grid,
    const MoeRuntimeWorkspace& ws,
    const half* act_buf, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* det_partials)
{
    moe_exl3_down_accum_grouped_kernel<bits, cb, MOE_GROUP_TM><<<dn_grid, 256, 0, stream>>>(
        act_buf, d_weights, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles,
        d_down_trellis, d_down_suh, d_down_svh,
        out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials);
    return cudaGetLastError();
}

template <int cb>
static cudaError_t launch_moe_dn_grouped_cb(
    int32_t bits, cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* det_partials)
{
    switch (bits) {
        case 0: return launch_moe_dn_grouped<0, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials);
        case 1: return launch_moe_dn_grouped<1, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials);
        case 2: return launch_moe_dn_grouped<2, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials);
        case 3: return launch_moe_dn_grouped<3, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials);
        case 4: return launch_moe_dn_grouped<4, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials);
        case 5: return launch_moe_dn_grouped<5, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials);
        case 6: return launch_moe_dn_grouped<6, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials);
        case 7: return launch_moe_dn_grouped<7, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials);
        case 8: return launch_moe_dn_grouped<8, cb>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

namespace es_internal {

cudaError_t launch_moe_dn_grouped(
    int32_t bits, int32_t cb,
    cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* det_partials)
{
    switch (cb) {
        case 0: return launch_moe_dn_grouped_cb<0>(bits, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials);
        case 1: return launch_moe_dn_grouped_cb<1>(bits, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials);
        case 2: return launch_moe_dn_grouped_cb<2>(bits, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace es_internal
