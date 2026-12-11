#include "moe/moe_common.cuh"

namespace {

template <int bits, int cb, int TM = MOE_GROUP_TM>
__global__ __launch_bounds__(256, (bits == 0 || bits > 5) ? 1 : 2)
void moe_exl3_gate_up_swiglu_grouped_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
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
    const uint8_t* __restrict__ d_up_bpw = nullptr)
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
    int ntiles = inter_dim >> 4;
    bool nt_valid = (nt < ntiles);

    // Dynamic smem: 2 * 64 * 16 uint4 = 32 KiB (total smem <= 35.3 KiB -> 2 CTAs/SM on sm_89 & sm_120a).
    // When g_suh == u_suh, both halves serve as 2-stage cp.async double buffer.
    // When g_suh != u_suh, stage 0 holds gate input and stage 1 aliases sh_xu_buf (1-stage cp.async).
    // Epilogue staging (2 * 8 * 136 floats = 8,704 B) aliases stage 0 after the K-loop completes.
    extern __shared__ uint4 sh_dyn[];
    uint4* sh_stage = sh_dyn;                        // [2][TM][16] uint4 (XOR-swizzled)
    uint4* sh_xu_buf = sh_dyn + TM * 16;             // aliases stage 1 when g_suh != u_suh
    float (*sh_out_g)[SH_OUT_STRIDE] = reinterpret_cast<float (*)[SH_OUT_STRIDE]>(sh_dyn);
    float (*sh_out_u)[SH_OUT_STRIDE] = reinterpret_cast<float (*)[SH_OUT_STRIDE]>(
        reinterpret_cast<float*>(sh_dyn) + 8 * SH_OUT_STRIDE);

    __shared__ int32_t sh_pair[TM];
    __shared__ int32_t sh_row[TM];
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
        }
        __syncthreads();

        const uint32_t* g_trellis = (const uint32_t*)d_gate_trellis[eid];
        const half* g_suh = d_gate_suh ? (const half*)d_gate_suh[eid] : nullptr;
        const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
        const uint32_t* u_trellis = (const uint32_t*)d_up_trellis[eid];
        const half* u_suh = d_up_suh ? (const half*)d_up_suh[eid] : nullptr;
        const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;

        float cg0_0[4] = {}, cg0_1[4] = {}, cg0_2[4] = {}, cg0_3[4] = {};
        float cg1_0[4] = {}, cg1_1[4] = {}, cg1_2[4] = {}, cg1_3[4] = {};
        float cu0_0[4] = {}, cu0_1[4] = {}, cu0_2[4] = {}, cu0_3[4] = {};
        float cu1_0[4] = {}, cu1_1[4] = {}, cu1_2[4] = {}, cu1_3[4] = {};

        const bool has_m1 = (len > 16);
        const bool has_m2 = (len > 32);
        const bool has_m3 = (len > 48);

        auto issue_load_chunk = [&](int stg, int k0_load) {
            int clen = hidden_dim - k0_load;
            if (clen > CHUNK_K) clen = CHUNK_K;
            int n_vec16 = clen >> 3;
            uint4* dst_stage = sh_stage + stg * (TM * 16);
            int col16 = threadIdx.x & 15;
            int m0 = threadIdx.x >> 4;
            #pragma unroll
            for (int m = m0; m < TM; m += 16) {
                if (m < len && col16 < n_vec16) {
                    const half* src = hidden_f16 + (int64_t)sh_row[m] * hidden_dim + k0_load + col16 * 8;
                    es_cp_async_cg_16(&dst_stage[m * 16 + (col16 ^ (m & 7))], src);
                }
            }
            es_cp_async_commit_group();
        };

        auto mma_m4_k32 = [&](uint32_t b00_0, uint32_t b01_0, uint32_t b10_0, uint32_t b11_0,
                              uint32_t b00_1, uint32_t b01_1, uint32_t b10_1, uint32_t b11_1,
                              const uint4* src_x, int tk,
                              float c0_0[4], float c0_1[4], float c0_2[4], float c0_3[4],
                              float c1_0[4], float c1_1[4], float c1_2[4], float c1_3[4]) {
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
                              const uint4* src_x, int tk,
                              float c0_0[4], float c0_1[4], float c0_2[4], float c0_3[4],
                              float c1_0[4], float c1_1[4], float c1_2[4], float c1_3[4]) {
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

        const int num_chunks = (hidden_dim + CHUNK_K - 1) / CHUNK_K;
        const bool two_stage = (g_suh == u_suh);
        int stage = 0;
        if (num_chunks > 0) {
            issue_load_chunk(0, 0);
        }

        for (int ch = 0; ch < num_chunks; ++ch) {
            int k0 = ch * CHUNK_K;
            int chunk_len = hidden_dim - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

            if (two_stage && ch + 1 < num_chunks) {
                issue_load_chunk(stage ^ 1, k0 + CHUNK_K);
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            uint4* cur_xg = sh_stage + stage * (TM * 16);
            uint4* cur_xu = sh_xu_buf;

            if (g_suh == nullptr && u_suh == nullptr) {
                cur_xu = cur_xg;
            } else if (g_suh != nullptr && g_suh == u_suh) {
                es_half4 sg = ((const es_half4*)(g_suh + k0))[lane];
                for (int m = warp; m < len; m += 8) {
                    es_half4* rp = reinterpret_cast<es_half4*>(&cur_xg[m * 16 + ((lane >> 1) ^ (m & 7))]);
                    es_half4 xv = rp[lane & 1];
                    xv.x = __hmul2(xv.x, sg.x);
                    xv.y = __hmul2(xv.y, sg.y);
                    float v0 = __half2float(__low2half(xv.x)), v1 = __half2float(__high2half(xv.x));
                    float v2 = __half2float(__low2half(xv.y)), v3 = __half2float(__high2half(xv.y));
                    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                    es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                    xv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                    xv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                    rp[lane & 1] = xv;
                }
                cur_xu = cur_xg;
                __syncthreads();
            } else {
                es_half4 sg = g_suh ? ((const es_half4*)(g_suh + k0))[lane] : es_half4{};
                es_half4 su = u_suh ? ((const es_half4*)(u_suh + k0))[lane] : es_half4{};
                for (int m = warp; m < len; m += 8) {
                    int idx16 = m * 16 + ((lane >> 1) ^ (m & 7));
                    es_half4* rpg = reinterpret_cast<es_half4*>(&cur_xg[idx16]);
                    es_half4* rpu = reinterpret_cast<es_half4*>(&sh_xu_buf[idx16]);
                    es_half4 xv = rpg[lane & 1];
                    if (g_suh) {
                        es_half4 vg;
                        vg.x = __hmul2(xv.x, sg.x);
                        vg.y = __hmul2(xv.y, sg.y);
                        float v0 = __half2float(__low2half(vg.x)), v1 = __half2float(__high2half(vg.x));
                        float v2 = __half2float(__low2half(vg.y)), v3 = __half2float(__high2half(vg.y));
                        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                        vg.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                        vg.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                        rpg[lane & 1] = vg;
                    }
                    if (u_suh) {
                        es_half4 vu;
                        vu.x = __hmul2(xv.x, su.x);
                        vu.y = __hmul2(xv.y, su.y);
                        float v0 = __half2float(__low2half(vu.x)), v1 = __half2float(__high2half(vu.x));
                        float v2 = __half2float(__low2half(vu.y)), v3 = __half2float(__high2half(vu.y));
                        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                        vu.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                        vu.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                        rpu[lane & 1] = vu;
                    } else {
                        rpu[lane & 1] = xv;
                    }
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
                        uint32_t g_pf0 = 0u, g_pf1 = 0u;
                        uint32_t u_pf0 = 0u, u_pf1 = 0u;
                        if (lane_in) {
                            g_pf0 = __ldcs(g_trellis + tile_off + lane);
                            u_pf0 = __ldcs(u_trellis + tile_off + lane);
                            if (chunk_kt > 1) {
                                g_pf1 = __ldcs(g_trellis + tile_off + slice_stride + lane);
                                u_pf1 = __ldcs(u_trellis + tile_off + slice_stride + lane);
                            }
                        }

                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            uint32_t cur_g0 = g_pf0, cur_g1 = g_pf1;
                            uint32_t cur_u0 = u_pf0, cur_u1 = u_pf1;
                            if (tk + 2 < chunk_kt && lane_in) {
                                size_t off2 = tile_off + (size_t)(tk + 2) * slice_stride;
                                g_pf0 = __ldcs(g_trellis + off2 + lane);
                                u_pf0 = __ldcs(u_trellis + off2 + lane);
                                if (tk + 3 < chunk_kt) {
                                    size_t off3 = off2 + slice_stride;
                                    g_pf1 = __ldcs(g_trellis + off3 + lane);
                                    u_pf1 = __ldcs(u_trellis + off3 + lane);
                                }
                            }

                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                es_dq_shfl<bits, cb>(cur_g0, lane, f0_0, f1_0);
                                es_dq_shfl<bits, cb>(cur_g1, lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0_0, cg0_1, cg0_2, cg0_3, cg1_0, cg1_1, cg1_2, cg1_3);

                                es_dq_shfl<bits, cb>(cur_u0, lane, f0_0, f1_0);
                                es_dq_shfl<bits, cb>(cur_u1, lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0_0, cu0_1, cu0_2, cu0_3, cu1_0, cu1_1, cu1_2, cu1_3);
                            } else {
                                es_dq_shfl<bits, cb>(cur_g0, lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0_0, cg0_1, cg0_2, cg0_3, cg1_0, cg1_1, cg1_2, cg1_3);

                                es_dq_shfl<bits, cb>(cur_u0, lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0_0, cu0_1, cu0_2, cu0_3, cu1_0, cu1_1, cu1_2, cu1_3);
                            }
                        }
                    } else if constexpr (bits == 5) {
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            size_t off0 = tile_off + (size_t)tk * slice_stride;
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                size_t off1 = off0 + slice_stride;
                                uint32_t lo0 = __ldcs(g_trellis + off0 + lane);
                                uint32_t hi0 = (lane < 8) ? __ldcs(g_trellis + off0 + 32 + lane) : 0u;
                                uint32_t lo1 = __ldcs(g_trellis + off1 + lane);
                                uint32_t hi1 = (lane < 8) ? __ldcs(g_trellis + off1 + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(lo0, hi0, lane, f0_0, f1_0);
                                es_dq5_shfl<cb>(lo1, hi1, lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0_0, cg0_1, cg0_2, cg0_3, cg1_0, cg1_1, cg1_2, cg1_3);

                                lo0 = __ldcs(u_trellis + off0 + lane);
                                hi0 = (lane < 8) ? __ldcs(u_trellis + off0 + 32 + lane) : 0u;
                                lo1 = __ldcs(u_trellis + off1 + lane);
                                hi1 = (lane < 8) ? __ldcs(u_trellis + off1 + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(lo0, hi0, lane, f0_0, f1_0);
                                es_dq5_shfl<cb>(lo1, hi1, lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0_0, cu0_1, cu0_2, cu0_3, cu1_0, cu1_1, cu1_2, cu1_3);
                            } else {
                                uint32_t lo0 = __ldcs(g_trellis + off0 + lane);
                                uint32_t hi0 = (lane < 8) ? __ldcs(g_trellis + off0 + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(lo0, hi0, lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0_0, cg0_1, cg0_2, cg0_3, cg1_0, cg1_1, cg1_2, cg1_3);

                                lo0 = __ldcs(u_trellis + off0 + lane);
                                hi0 = (lane < 8) ? __ldcs(u_trellis + off0 + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(lo0, hi0, lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0_0, cu0_1, cu0_2, cu0_3, cu1_0, cu1_1, cu1_2, cu1_3);
                            }
                        }
                    } else if constexpr (bits > 5) {
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile<bits, cb>(g_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile<bits, cb>(g_trellis + tile_off + slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0_0, cg0_1, cg0_2, cg0_3, cg1_0, cg1_1, cg1_2, cg1_3);

                                moe_decode_tile<bits, cb>(u_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile<bits, cb>(u_trellis + tile_off + slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0_0, cu0_1, cu0_2, cu0_3, cu1_0, cu1_1, cu1_2, cu1_3);
                                tile_off += 2 * slice_stride;
                            } else {
                                moe_decode_tile<bits, cb>(g_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0_0, cg0_1, cg0_2, cg0_3, cg1_0, cg1_1, cg1_2, cg1_3);

                                moe_decode_tile<bits, cb>(u_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0_0, cu0_1, cu0_2, cu0_3, cu1_0, cu1_1, cu1_2, cu1_3);
                                tile_off += slice_stride;
                            }
                        }
                    } else {
                        const int g_bpw = (int)d_gate_bpw[eid];
                        const int u_bpw = (int)d_up_bpw[eid];
                        const size_t g_tile_u32 = (size_t)(8 * g_bpw);
                        const size_t u_tile_u32 = (size_t)(8 * u_bpw);
                        size_t g_tile_off = ((size_t)kt_base * ntiles + nt) * g_tile_u32;
                        size_t u_tile_off = ((size_t)kt_base * ntiles + nt) * u_tile_u32;
                        const size_t g_slice_stride = (size_t)ntiles * g_tile_u32;
                        const size_t u_slice_stride = (size_t)ntiles * u_tile_u32;

                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile_dyn<cb>(g_bpw, g_trellis + g_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile_dyn<cb>(g_bpw, g_trellis + g_tile_off + g_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0_0, cg0_1, cg0_2, cg0_3, cg1_0, cg1_1, cg1_2, cg1_3);

                                moe_decode_tile_dyn<cb>(u_bpw, u_trellis + u_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile_dyn<cb>(u_bpw, u_trellis + u_tile_off + u_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_m4_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0_0, cu0_1, cu0_2, cu0_3, cu1_0, cu1_1, cu1_2, cu1_3);

                                g_tile_off += 2 * g_slice_stride;
                                u_tile_off += 2 * u_slice_stride;
                            } else {
                                moe_decode_tile_dyn<cb>(g_bpw, g_trellis + g_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0_0, cg0_1, cg0_2, cg0_3, cg1_0, cg1_1, cg1_2, cg1_3);

                                moe_decode_tile_dyn<cb>(u_bpw, u_trellis + u_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_m4_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0_0, cu0_1, cu0_2, cu0_3, cu1_0, cu1_1, cu1_2, cu1_3);

                                g_tile_off += g_slice_stride;
                                u_tile_off += u_slice_stride;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (two_stage) {
                stage ^= 1;
            } else if (ch + 1 < num_chunks) {
                issue_load_chunk(0, (ch + 1) * CHUNK_K);
            }
        }

        // Epilogue: finalize 8 tokens in parallel across all 8 warps (128 cols/CTA = exact 1 FWHT-128 block).
        int c0 = warp * 16 + kl * 2;
        for (int blk = 0; blk < 8; ++blk) {
            int m_base = blk * 8;
            if (m_base >= len) break;

            float g00, g01, g08, g09, u00, u01, u08, u09;
            if (blk == 0) {
                g00 = cg0_0[0]; g01 = cg0_0[1]; g08 = cg1_0[0]; g09 = cg1_0[1];
                u00 = cu0_0[0]; u01 = cu0_0[1]; u08 = cu1_0[0]; u09 = cu1_0[1];
            } else if (blk == 1) {
                g00 = cg0_0[2]; g01 = cg0_0[3]; g08 = cg1_0[2]; g09 = cg1_0[3];
                u00 = cu0_0[2]; u01 = cu0_0[3]; u08 = cu1_0[2]; u09 = cu1_0[3];
            } else if (blk == 2) {
                g00 = cg0_1[0]; g01 = cg0_1[1]; g08 = cg1_1[0]; g09 = cg1_1[1];
                u00 = cu0_1[0]; u01 = cu0_1[1]; u08 = cu1_1[0]; u09 = cu1_1[1];
            } else if (blk == 3) {
                g00 = cg0_1[2]; g01 = cg0_1[3]; g08 = cg1_1[2]; g09 = cg1_1[3];
                u00 = cu0_1[2]; u01 = cu0_1[3]; u08 = cu1_1[2]; u09 = cu1_1[3];
            } else if (blk == 4) {
                g00 = cg0_2[0]; g01 = cg0_2[1]; g08 = cg1_2[0]; g09 = cg1_2[1];
                u00 = cu0_2[0]; u01 = cu0_2[1]; u08 = cu1_2[0]; u09 = cu1_2[1];
            } else if (blk == 5) {
                g00 = cg0_2[2]; g01 = cg0_2[3]; g08 = cg1_2[2]; g09 = cg1_2[3];
                u00 = cu0_2[2]; u01 = cu0_2[3]; u08 = cu1_2[2]; u09 = cu1_2[3];
            } else if (blk == 6) {
                g00 = cg0_3[0]; g01 = cg0_3[1]; g08 = cg1_3[0]; g09 = cg1_3[1];
                u00 = cu0_3[0]; u01 = cu0_3[1]; u08 = cu1_3[0]; u09 = cu1_3[1];
            } else {
                g00 = cg0_3[2]; g01 = cg0_3[3]; g08 = cg1_3[2]; g09 = cg1_3[3];
                u00 = cu0_3[2]; u01 = cu0_3[3]; u08 = cu1_3[2]; u09 = cu1_3[3];
            }

            sh_out_g[lr0][c0]     = nt_valid ? g00 : 0.0f;
            sh_out_g[lr0][c0 + 1] = nt_valid ? g01 : 0.0f;
            sh_out_g[lr0][c0 + 8] = nt_valid ? g08 : 0.0f;
            sh_out_g[lr0][c0 + 9] = nt_valid ? g09 : 0.0f;

            sh_out_u[lr0][c0]     = nt_valid ? u00 : 0.0f;
            sh_out_u[lr0][c0 + 1] = nt_valid ? u01 : 0.0f;
            sh_out_u[lr0][c0 + 8] = nt_valid ? u08 : 0.0f;
            sh_out_u[lr0][c0 + 9] = nt_valid ? u09 : 0.0f;
            __syncthreads();

            int m = m_base + warp;
            if (m < len) {
                half* dst_row = act_buf + (int64_t)sh_pair[m] * inter_dim;
                float gv[4], uv[4];
                moe_finalize_svh_128(&sh_out_g[warp][0], g_svh, n0, lane, gv);
                moe_finalize_svh_128(&sh_out_u[warp][0], u_svh, n0, lane, uv);
                es_half4 outv;
                float s0 = (gv[0] / (1.0f + expf(-gv[0]))) * uv[0];
                float s1 = (gv[1] / (1.0f + expf(-gv[1]))) * uv[1];
                float s2 = (gv[2] / (1.0f + expf(-gv[2]))) * uv[2];
                float s3 = (gv[3] / (1.0f + expf(-gv[3]))) * uv[3];
                outv.x = __floats2half2_rn(s0, s1);
                outv.y = __floats2half2_rn(s2, s3);
                if (n0 + 128 <= inter_dim) {
                    es_store_128_half_warp(dst_row + n0, outv, lane);
                } else if (n0 + lane * 4 < inter_dim) {
                    ((es_half4*)(dst_row + n0))[lane] = outv;
                }
            }
            __syncthreads();
        }
    }
}

template <int bits, int cb>
static cudaError_t launch_moe_gu_grouped(
    cudaStream_t stream,
    dim3 gu_grid,
    const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw)
{
    constexpr size_t gu_smem_bytes = (size_t)2 * MOE_GROUP_TM * 16 * sizeof(uint4);  // 32,768 B
    static int attr_mask = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        if ((attr_mask & (1 << dev)) == 0) {
            cudaError_t aerr = cudaFuncSetAttribute(
                moe_exl3_gate_up_swiglu_grouped_kernel<bits, cb, MOE_GROUP_TM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)gu_smem_bytes);
            if (aerr != cudaSuccess) return aerr;
            attr_mask |= (1 << dev);
        }
    }
    moe_exl3_gate_up_swiglu_grouped_kernel<bits, cb, MOE_GROUP_TM><<<gu_grid, 256, gu_smem_bytes, stream>>>(
        hidden_f16, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
    return cudaGetLastError();
}

template <int cb>
static cudaError_t launch_moe_gu_grouped_cb(
    int32_t bits, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw)
{
    switch (bits) {
        case 0: return launch_moe_gu_grouped<0, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
        case 1: return launch_moe_gu_grouped<1, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr);
        case 2: return launch_moe_gu_grouped<2, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr);
        case 3: return launch_moe_gu_grouped<3, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr);
        case 4: return launch_moe_gu_grouped<4, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr);
        case 5: return launch_moe_gu_grouped<5, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr);
        case 6: return launch_moe_gu_grouped<6, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr);
        case 7: return launch_moe_gu_grouped<7, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr);
        case 8: return launch_moe_gu_grouped<8, cb>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

namespace es_internal {

cudaError_t launch_moe_gu_grouped(
    int32_t bits, int32_t cb,
    cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw)
{
    switch (cb) {
        case 0: return launch_moe_gu_grouped_cb<0>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
        case 1: return launch_moe_gu_grouped_cb<1>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
        case 2: return launch_moe_gu_grouped_cb<2>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace es_internal
