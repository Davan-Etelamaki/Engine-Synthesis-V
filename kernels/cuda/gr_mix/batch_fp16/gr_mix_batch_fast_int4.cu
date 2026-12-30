#include "gr_mix_batch_fast_common.cuh"

using namespace gr_bf_internal;

namespace {

struct BfInt4Scratch {
    CntLine cnt[8];
    alignas(16) half norm_s_f16[BF_MAX_ROWS * BF_K_DIM];
    alignas(16) int8_t norm_s_i8[BF_MAX_ROWS * BF_K_DIM];
    alignas(16) float down_partials[BF_MAX_ROWS * 16 * BF_TOTAL_M];
    alignas(128) int8_t t_i8[BF_MAX_ROWS][BF_LR];
    alignas(128) float t_sc[BF_MAX_ROWS];
    alignas(128) int32_t t_sum[BF_MAX_ROWS];
    alignas(16) half norm_s_sc_h[BF_MAX_ROWS * BF_DOWN_PARTIALS_PER_ROW];
    alignas(16) int32_t norm_s_xsum[BF_MAX_ROWS * BF_DOWN_PARTIALS_PER_ROW];
    alignas(16) float inj_partials[BF_MAX_ROWS * BF_HC * BF_HC];
};

static BfInt4Scratch* get_bf_int4_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<BfInt4Scratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}

template <int SH_ROWS = 8>
struct BfDnSmemI4 {
    alignas(16) uint8_t w_i4[16][640 + 16];               // 10496 B
    alignas(16) int8_t s_i8[SH_ROWS][BF_H_HALF + 16];     // 1296 B (R_MODE==1) or 10368 B
    float w_sc[16];                                       // 64 B
    float s_sc[SH_ROWS];                                  // 4 B or 32 B
    int32_t s_xsum[SH_ROWS];                              // 4 B or 32 B
};

template <int SH_ROWS = 8>
struct BfUpSmemI4 {
    static constexpr int UP_DT = 1;
    static constexpr int LR32 = BF_LR >> 5;               // 10
    alignas(16) int4 up_i4[BF_HC * UP_DT * LR32 * 16];    // 10240 B
    alignas(16) int8_t t_i8[SH_ROWS][BF_LR + 16];         // 336 B (R_MODE==1) or 2688 B
    float t_sc[SH_ROWS];                                  // 4 B or 32 B
    int32_t t_sum[SH_ROWS];                               // 4 B or 32 B
    float mix[SH_ROWS][BF_HC][32];                        // 512 B (R_MODE==1) or 4096 B
};

template <int R_MODE>
union BfSharedMemI4 {
    static constexpr int SH_ROWS = (R_MODE == 1) ? 1 : 8;
    BfDnSmemI4<SH_ROWS> dn;
    BfUpSmemI4<SH_ROWS> up;
};
static_assert(sizeof(BfSharedMemI4<8>) + 32 * sizeof(float) <= 32768,
              "BfSharedMemI4<8> + sh_p1_warps must fit <= 32 KB for 3 CTAs/SM");
static_assert(sizeof(BfSharedMemI4<1>) + 32 * sizeof(float) <= 32768,
              "BfSharedMemI4<1> + sh_p1_warps must fit <= 32 KB for 3 CTAs/SM");

// Single-kernel 320-CTA split-role INT4 gr_mix (160 Up + 160 Down, 3 CTAs/SM):
//   - Up CTAs (bid 0..159, ub = bid):
//     - !is_p1: preload up_i4 (10.24 KB cp.async) at t=0 before es_pdl_wait()
//     - is_p1 (ub < 4*rows): es_pdl_wait() -> Phase 1 norm + FWHT-128 + INT8 quant -> signal g_bf_cnt[h] -> preload up_i4
//     - Phase 2.5 (ub < rows): wait g_bf_cnt[4] >= 160 -> reduce g_bf_down_partials -> SiLU -> FWHT-64 -> g_bf_t_* -> signal g_bf_cnt[7]
//     - Phase 3 (all 160 Up CTAs): wait g_bf_cnt[7] >= rows -> stage sh.up.t_* -> Up INT4 GEMM -> mixed_f16
//   - Down CTAs (bid 160..319, db = bid - 160):
//     - t=0 before es_pdl_wait(): preload down_i4 (10.24 KB cp.async) + down_sc
//     - Wait g_bf_cnt[h_dn] >= rows -> stage sh.dn.s_i8 -> Down INT4 GEMM -> g_bf_down_partials -> signal g_bf_cnt[4]
//     - Deferred inject tail: db < 4*rows run inject_f16 -> g_bf_inj_partials + g_bf_cnt[5]; db == 0 reduces -> post_out
//   - Epilogue: last of 320 CTAs resets g_bf_cnt[0..7] = 0u, then es_pdl_trigger()
template <int R_MODE>
__global__ __launch_bounds__(256, 3) void gr_readout_batch_fast_int4_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    const uint8_t* __restrict__ down_i4,
    const half* __restrict__ down_sc,
    const uint8_t* __restrict__ up_i4,
    const half* __restrict__ up_sc,
    const half* __restrict__ inject_f16,
    float rms_eps,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    half* __restrict__ mixed_f16,
    int32_t rows,
    int32_t do_post,
    BfInt4Scratch* __restrict__ scratch)
{
    CntLine* g_bf_cnt = scratch->cnt;
    half* g_bf_norm_s_f16 = scratch->norm_s_f16;
    int8_t* g_bf_norm_s_i8 = scratch->norm_s_i8;
    float* g_bf_down_partials = scratch->down_partials;
    int8_t (*g_bf_t_i8)[BF_LR] = scratch->t_i8;
    float* g_bf_t_sc = scratch->t_sc;
    int32_t* g_bf_t_sum = scratch->t_sum;
    half* g_bf_norm_s_sc_h = scratch->norm_s_sc_h;
    int32_t* g_bf_norm_s_xsum = scratch->norm_s_xsum;
    float* g_bf_inj_partials = scratch->inj_partials;
    __shared__ BfSharedMemI4<R_MODE> sh;
    __shared__ float sh_p1_warps[32];

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int UP_CTAS = 160;
    constexpr int DN_CTAS = 160;
    constexpr int GRID_CTAS = UP_CTAS + DN_CTAS;
    constexpr int NUM_CHUNKS = (R_MODE == 16) ? 2 : 1;
    constexpr int LR32 = BF_LR >> 5;  // 10

    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int r_loc0 = tid_g * 2;
    const int r_loc1 = tid_g * 2 + 1;

    // =========================================================================
    // Down CTAs: bid = 160..319 (db = bid - 160)
    // =========================================================================
    if (bid >= UP_CTAS) {
        const int db = bid - UP_CTAS;
        const int nb = db >> 3;
        const int h_dn = (db >> 1) & 3;
        const int ks_dn = db & 1;
        const int j_base = nb * 16;
        const int k_half_off = ks_dn * BF_H_HALF;
        const int partial_slot = db & 7;

        // t=0 non-blocking cp.async preload of down_i4 (10.24 KB/CTA) + down_sc before es_pdl_wait().
        for (int idx = tid; idx < 16 * 40; idx += 256) {
            const int m = idx / 40;
            const int k16 = idx - m * 40;
            const int4* src_row = reinterpret_cast<const int4*>(
                down_i4 + (int64_t)(j_base + m) * (BF_K_DIM >> 1) + (int64_t)partial_slot * 640);
            bf_cp_async_16(reinterpret_cast<int4*>(sh.dn.w_i4[m]) + k16, src_row + k16);
        }
        bf_cp_commit();
        if (tid < 16) {
            sh.dn.w_sc[tid] = __half2float(bf_ldg_half(
                down_sc + (int64_t)(j_base + tid) * BF_DOWN_PARTIALS_PER_ROW + partial_slot));
        }

        es_internal::es_pdl_wait();

        if (tid == 0) {
            const unsigned int target = (unsigned int)rows;
            while (bf_ld_acquire_u32(&g_bf_cnt[h_dn].v) < target) { bf_spin_backoff(); }
        }
        __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
        __threadfence();
#endif

        #pragma unroll
        for (int chunk = 0; chunk < NUM_CHUNKS; ++chunk) {
            const int r_base = chunk * 8;
            const int chunk_rows = min(8, rows - r_base);
            if (chunk_rows <= 0) break;

            for (int idx = tid; idx < chunk_rows * BF_H_HALF16; idx += 256) {
                const int rl = idx / BF_H_HALF16;
                const int k16 = idx - rl * BF_H_HALF16;
                const int r = r_base + rl;
                const int4* src = reinterpret_cast<const int4*>(
                    g_bf_norm_s_i8 + ((int64_t)r * BF_HC + h_dn) * BF_H_DIM + k_half_off);
                bf_cp_async_16(reinterpret_cast<int4*>(sh.dn.s_i8[rl]) + k16, src + k16);
            }
            bf_cp_commit();
            if (tid < chunk_rows) {
                const int r = r_base + tid;
                sh.dn.s_sc[tid] = __half2float(bf_ldcg_f16(&g_bf_norm_s_sc_h[r * BF_DOWN_PARTIALS_PER_ROW + partial_slot]));
                sh.dn.s_xsum[tid] = bf_ldcg_i32(&g_bf_norm_s_xsum[r * BF_DOWN_PARTIALS_PER_ROW + partial_slot]);
            }
            bf_cp_wait_all();
            __syncthreads();

            if constexpr (R_MODE == 1) {
                const int lane_k = lane >> 2;
                const int m0 = warp * 2;
                const int m1 = m0 + 1;
                int acc0 = 0, acc1 = 0;
                #pragma unroll
                for (int step = 0; step < 5; ++step) {
                    const int k_idx = step * 8 + lane_k;
                    const int p_off = k_idx * 16 + tid_g * 4;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.dn.s_i8[0][k_idx * 32 + tid_g * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.dn.s_i8[0][k_idx * 32 + 16 + tid_g * 4]);
                    const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sh.dn.w_i4[m0][p_off]);
                    const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sh.dn.w_i4[m1][p_off]);
                    acc0 = __dp4a((int)(p0 & 0x0F0F0F0Fu), (int)b0, acc0);
                    acc0 = __dp4a((int)((p0 >> 4) & 0x0F0F0F0Fu), (int)b1, acc0);
                    acc1 = __dp4a((int)(p1 & 0x0F0F0F0Fu), (int)b0, acc1);
                    acc1 = __dp4a((int)((p1 >> 4) & 0x0F0F0F0Fu), (int)b1, acc1);
                }
                acc0 = bf_warp_sum_i32(acc0);
                acc1 = bf_warp_sum_i32(acc1);
                if (lane == 0) {
                    const float sc_r = sh.dn.s_sc[0];
                    const int32_t z = 8 * sh.dn.s_xsum[0];
                    g_bf_down_partials[(int64_t)partial_slot * BF_TOTAL_M + j_base + m0] =
                        (float)(acc0 - z) * (sh.dn.w_sc[m0] * sc_r);
                    g_bf_down_partials[(int64_t)partial_slot * BF_TOTAL_M + j_base + m1] =
                        (float)(acc1 - z) * (sh.dn.w_sc[m1] * sc_r);
                }
            } else {
                const int ks_base = warp * 5;
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                #pragma unroll
                for (int step = 0; step < 5; ++step) {
                    const int k_idx = ks_base + step;
                    const int p_off = k_idx * 16 + tid_g * 4;
                    const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sh.dn.w_i4[gid][p_off]);
                    const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sh.dn.w_i4[gid + 8][p_off]);
                    const uint32_t a0 = p0 & 0x0F0F0F0Fu;
                    const uint32_t a2 = (p0 >> 4) & 0x0F0F0F0Fu;
                    const uint32_t a1 = p1 & 0x0F0F0F0Fu;
                    const uint32_t a3 = (p1 >> 4) & 0x0F0F0F0Fu;
                    const int k0 = k_idx * 32 + tid_g * 4;
                    const int k1 = k0 + 16;
                    const uint32_t b0 = (gid < chunk_rows)
                        ? *reinterpret_cast<const uint32_t*>(&sh.dn.s_i8[gid][k0]) : 0u;
                    const uint32_t b1 = (gid < chunk_rows)
                        ? *reinterpret_cast<const uint32_t*>(&sh.dn.s_i8[gid][k1]) : 0u;
                    bf_mma_m16n8k32_u8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }

                __syncthreads();
                int32_t (*red4)[32][4] = (NUM_CHUNKS == 1)
                    ? reinterpret_cast<int32_t (*)[32][4]>(sh.dn.w_i4)
                    : reinterpret_cast<int32_t (*)[32][4]>(sh.dn.s_i8);
                red4[warp][lane][0] = d0;
                red4[warp][lane][1] = d1;
                red4[warp][lane][2] = d2;
                red4[warp][lane][3] = d3;
                __syncthreads();
                if (warp < 4) {
                    const int p = warp;
                    const int r_loc = (p & 1) ? r_loc1 : r_loc0;
                    if (r_loc < chunk_rows) {
                        const int m_loc = (p >= 2) ? (gid + 8) : gid;
                        int32_t isum = 0;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) isum += red4[w][lane][p];
                        const float val = (float)(isum - 8 * sh.dn.s_xsum[r_loc])
                                        * (sh.dn.w_sc[m_loc] * sh.dn.s_sc[r_loc]);
                        const int r = r_base + r_loc;
                        g_bf_down_partials[((int64_t)r * BF_DOWN_PARTIALS_PER_ROW + partial_slot) * BF_TOTAL_M + j_base + m_loc] = val;
                    }
                }
            }
            if constexpr (NUM_CHUNKS > 1) {
                if (chunk + 1 < NUM_CHUNKS) __syncthreads();
            }
        }
        __syncthreads();
        if (tid == 0) bf_atom_add_release_gpu(&g_bf_cnt[4].v, 1u);

        // Deferred inject_f16 tail on Down CTAs (off Phase 1 -> Phase 2 -> Phase 2.5 -> Phase 3 critical path).
        if (do_post != 0 && inject_f16 != nullptr && db < BF_HC * rows) {
            const int r_inj = db >> 2;
            const int h_inj = db & 3;
            if (h_inj != h_dn) {
                if (tid == 0) {
                    const unsigned int target = (unsigned int)rows;
                    while (bf_ld_acquire_u32(&g_bf_cnt[h_inj].v) < target) { bf_spin_backoff(); }
                }
                __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
                __threadfence();
#endif
            }
            const half* src_f16 = g_bf_norm_s_f16 + ((int64_t)r_inj * BF_HC + h_inj) * BF_H_DIM;
            const int half_warp = tid >> 4;
            const int hlane = tid & 15;
            float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int g_local = half_warp + (it << 4);
                if (g_local < BF_G_PER_H) {
                    const int d8_idx = (g_local << 4) + hlane;
                    const uint4 s8 = __ldcg(reinterpret_cast<const uint4*>(src_f16) + d8_idx);
                    #pragma unroll
                    for (int o = 0; o < BF_HC; ++o) {
                        const uint4 w8 = __ldg(reinterpret_cast<const uint4*>(
                            inject_f16 + (int64_t)o * BF_K_DIM + (int64_t)h_inj * BF_H_DIM) + d8_idx);
                        inj_acc[o] = bf_dot_f16x8(s8, w8, inj_acc[o]);
                    }
                }
            }
            #pragma unroll
            for (int o = 0; o < BF_HC; ++o) {
                const float ws = gr_warp_sum(inj_acc[o]);
                if (lane == 0) sh_p1_warps[o * 8 + warp] = ws;
            }
            __syncthreads();
            if (tid == 0) {
                float s4[4];
                #pragma unroll
                for (int o = 0; o < BF_HC; ++o) {
                    float sum_o = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) sum_o += sh_p1_warps[o * 8 + w];
                    s4[o] = sum_o;
                }
                *reinterpret_cast<float4*>(&g_bf_inj_partials[db * BF_HC]) =
                    make_float4(s4[0], s4[1], s4[2], s4[3]);
                bf_atom_add_release_gpu(&g_bf_cnt[5].v, 1u);
            }
            __syncthreads();
        }

        if (db == 0 && do_post != 0 && post_out != nullptr && inject_f16 != nullptr) {
            if (tid == 0) {
                const unsigned int target = (unsigned int)(BF_HC * rows);
                while (bf_ld_acquire_u32(&g_bf_cnt[5].v) < target) { bf_spin_backoff(); }
            }
            __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
            __threadfence();
#endif
            if (tid < rows * BF_HC) {
                const int pr = tid >> 2;
                const int po = tid & 3;
                const float dot = bf_ldcg_f32(&g_bf_inj_partials[(pr * BF_HC + 0) * BF_HC + po])
                                + bf_ldcg_f32(&g_bf_inj_partials[(pr * BF_HC + 1) * BF_HC + po])
                                + bf_ldcg_f32(&g_bf_inj_partials[(pr * BF_HC + 2) * BF_HC + po])
                                + bf_ldcg_f32(&g_bf_inj_partials[(pr * BF_HC + 3) * BF_HC + po]);
                post_out[pr * BF_HC + po] = 2.0f * bf_fast_sigmoid(dot * 0.25f);
            }
        }
        __syncthreads();

        if (tid == 0) {
            if (bf_atom_add_acq_rel_gpu(&g_bf_cnt[6].v, 1u) + 1u == (unsigned int)GRID_CTAS) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) bf_st_release_gpu(&g_bf_cnt[c].v, 0u);
            }
        }
        __syncthreads();
        es_internal::es_pdl_trigger();
        return;
    }

    // =========================================================================
    // Up CTAs: bid = 0..159 (ub = bid, 16 cols x 4 streams per CTA)
    // =========================================================================
    const int ub = bid;
    auto preload_up = [&]() {
        const int4* u16_base = reinterpret_cast<const int4*>(up_i4);
        #pragma unroll
        for (int uh = 0; uh < BF_HC; ++uh) {
            const int4* src_h = u16_base + (((int64_t)uh * BF_HD16 + ub) * LR32) * 16;
            int4* dst_h = sh.up.up_i4 + uh * (LR32 * 16);
            for (int idx = tid; idx < LR32 * 16; idx += 256) {
                bf_cp_async_16(dst_h + idx, src_h + idx);
            }
        }
        bf_cp_commit();
    };

    const bool is_p1 = (ub < BF_HC * rows);
    if (!is_p1) {
        preload_up();
        es_internal::es_pdl_wait();
    } else {
        es_internal::es_pdl_wait();
        const int r = ub >> 2;
        const int h = ub & 3;
        const int64_t rh_off = ((int64_t)r * BF_HC + h) * BF_H_DIM;

        float* s_ptr = streams_f32 + rh_off;
        const half* sub_ptr = sublayer_out_f16 + (int64_t)r * BF_H_DIM;
        const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + (int64_t)h * BF_H_DIM) : nullptr;
        half* dst_f16 = g_bf_norm_s_f16 + rh_off;
        int4* dst_i8_u4 = reinterpret_cast<int4*>(g_bf_norm_s_i8 + rh_off);

        const bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
        const bool vec8_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 15) == 0);
        const bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));
        const int half_warp = tid >> 4;
        const int hlane = tid & 15;
        const float pw = prev_post_f32[r * BF_HC + h];

        float4 sv0[2], sv1[2];
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int g_local = half_warp + (it << 4);
            if (g_local < BF_G_PER_H) {
                const int d8_idx = (g_local << 4) + hlane;
                bf_load_apply8(s_ptr, sub_ptr, pw, d8_idx, vec4_s, vec8_sub, sv0[it], sv1[it]);
                if (vec4_s && vec8_sub) {
                    float4* s4 = reinterpret_cast<float4*>(s_ptr);
                    s4[d8_idx << 1] = sv0[it];
                    s4[(d8_idx << 1) + 1] = sv1[it];
                } else {
                    const int d0 = d8_idx << 3;
                    s_ptr[d0 + 0] = sv0[it].x; s_ptr[d0 + 1] = sv0[it].y;
                    s_ptr[d0 + 2] = sv0[it].z; s_ptr[d0 + 3] = sv0[it].w;
                    s_ptr[d0 + 4] = sv1[it].x; s_ptr[d0 + 5] = sv1[it].y;
                    s_ptr[d0 + 6] = sv1[it].z; s_ptr[d0 + 7] = sv1[it].w;
                }
                sq = fmaf(sv0[it].x, sv0[it].x, fmaf(sv0[it].y, sv0[it].y,
                     fmaf(sv0[it].z, sv0[it].z, fmaf(sv0[it].w, sv0[it].w,
                     fmaf(sv1[it].x, sv1[it].x, fmaf(sv1[it].y, sv1[it].y,
                     fmaf(sv1[it].z, sv1[it].z, fmaf(sv1[it].w, sv1[it].w, sq))))))));
            }
        }
        const float total_sq = gr_block_sum(sq, sh_p1_warps, 8);
        const float rmr = rsqrtf(total_sq * (1.0f / (float)BF_H_DIM) + rms_eps);

        float v_hat[2][8];
        float amax0 = 0.0f, amax1 = 0.0f;

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int g_local = half_warp + (it << 4);
            const bool valid_g = (g_local < BF_G_PER_H);
            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (valid_g) {
                const int d8_idx = (g_local << 4) + hlane;
                bf_norm8_apply_weight(sv0[it], sv1[it], nw_ptr, d8_idx, vec8_nw, rmr, v);
                uint4 s8;
                half2* hp = reinterpret_cast<half2*>(&s8);
                hp[0] = __floats2half2_rn(v[0], v[1]);
                hp[1] = __floats2half2_rn(v[2], v[3]);
                hp[2] = __floats2half2_rn(v[4], v[5]);
                hp[3] = __floats2half2_rn(v[6], v[7]);
                reinterpret_cast<uint4*>(dst_f16)[d8_idx] = s8;
            }
            bf_fwht128_halfwarp(v, hlane);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                v_hat[it][k] = v[k];
                if (g_local < BF_G_PER_HALF) {
                    amax0 = fmaxf(amax0, fabsf(v[k]));
                } else if (valid_g) {
                    amax1 = fmaxf(amax1, fabsf(v[k]));
                }
            }
        }

        amax0 = gr_warp_max(amax0);
        amax1 = gr_warp_max(amax1);
        if (lane == 0) {
            sh_p1_warps[warp] = amax0;
            sh_p1_warps[8 + warp] = amax1;
        }
        __syncthreads();
        float bmax0 = 0.0f, bmax1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            bmax0 = fmaxf(bmax0, sh_p1_warps[w]);
            bmax1 = fmaxf(bmax1, sh_p1_warps[8 + w]);
        }
        const half sc0_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(bmax0));
        const half sc1_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(bmax1));
        const float sc0_f = __half2float(sc0_h);
        const float sc1_f = __half2float(sc1_h);
        const float inv_sc0 = (sc0_f > 0.0f) ? __fdividef(1.0f, sc0_f) : 0.0f;
        const float inv_sc1 = (sc1_f > 0.0f) ? __fdividef(1.0f, sc1_f) : 0.0f;

        int xsum0 = 0, xsum1 = 0;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int g_local = half_warp + (it << 4);
            if (g_local < BF_G_PER_H) {
                const bool is_h0 = (g_local < BF_G_PER_HALF);
                const float inv_sc = is_h0 ? inv_sc0 : inv_sc1;
                uint32_t lo = 0u, hi = 0u;
                int lsum = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int8_t q0 = bf_quant1_i8(v_hat[it][k], inv_sc);
                    const int8_t q1 = bf_quant1_i8(v_hat[it][k + 4], inv_sc);
                    lsum += (int)q0 + (int)q1;
                    lo |= (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << (k * 8));
                    hi |= (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << (k * 8));
                }
                if (is_h0) xsum0 += lsum;
                else xsum1 += lsum;
                const int64_t dst_idx = (static_cast<int64_t>(g_local) << 4) + hlane;
                reinterpret_cast<uint2*>(dst_i8_u4)[dst_idx] = make_uint2(lo, hi);
            }
        }
        xsum0 = bf_warp_sum_i32(xsum0);
        xsum1 = bf_warp_sum_i32(xsum1);
        int32_t* sh_isum = reinterpret_cast<int32_t*>(sh_p1_warps + 16);
        if (lane == 0) {
            sh_isum[warp] = xsum0;
            sh_isum[8 + warp] = xsum1;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t tot0 = 0, tot1 = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tot0 += sh_isum[w];
                tot1 += sh_isum[8 + w];
            }
            const int base_h = r * BF_DOWN_PARTIALS_PER_ROW + h * BF_DOWN_SPLITS;
            g_bf_norm_s_sc_h[base_h + 0] = sc0_h;
            g_bf_norm_s_sc_h[base_h + 1] = sc1_h;
            g_bf_norm_s_xsum[base_h + 0] = tot0;
            g_bf_norm_s_xsum[base_h + 1] = tot1;
        }
        __syncthreads();
        if (tid == 0) {
            bf_atom_add_release_gpu(&g_bf_cnt[h].v, 1u);
        }
        preload_up();
    }

    // =========================================================================
    // Phase 2.5: ub < rows wait for all 160 Down CTAs (g_bf_cnt[4] >= 160),
    // reduce g_bf_down_partials -> SiLU -> FWHT-64 -> g_bf_t_*, signal g_bf_cnt[7]
    // =========================================================================
    if (ub < rows) {
        if (tid == 0) {
            while (bf_ld_acquire_u32(&g_bf_cnt[4].v) < (unsigned int)DN_CTAS) { bf_spin_backoff(); }
        }
        __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
        __threadfence();
#endif
        const int r = ub;
        int32_t* sh_p25_isum = reinterpret_cast<int32_t*>(sh_p1_warps + 16);
        float t0 = 0.0f, t1 = 0.0f;
        int i0 = 0;
        if (warp < 5) {
            i0 = warp * 64 + lane * 2;
            const int i1 = i0 + 1;
            const int64_t r_off = (int64_t)r * BF_DOWN_PARTIALS_PER_ROW * BF_TOTAL_M;
            const float dot0 = bf_ldcg_f32(&g_bf_down_partials[r_off + 0 * BF_TOTAL_M + i0])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 1 * BF_TOTAL_M + i0])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 2 * BF_TOTAL_M + i0])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 3 * BF_TOTAL_M + i0])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 4 * BF_TOTAL_M + i0])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 5 * BF_TOTAL_M + i0])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 6 * BF_TOTAL_M + i0])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 7 * BF_TOTAL_M + i0]);
            const float dot1 = bf_ldcg_f32(&g_bf_down_partials[r_off + 0 * BF_TOTAL_M + i1])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 1 * BF_TOTAL_M + i1])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 2 * BF_TOTAL_M + i1])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 3 * BF_TOTAL_M + i1])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 4 * BF_TOTAL_M + i1])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 5 * BF_TOTAL_M + i1])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 6 * BF_TOTAL_M + i1])
                             + bf_ldcg_f32(&g_bf_down_partials[r_off + 7 * BF_TOTAL_M + i1]);
            const float s0 = dot0 * 0.25f;
            const float s1 = dot1 * 0.25f;
            t0 = s0 * bf_fast_sigmoid(s0);
            t1 = s1 * bf_fast_sigmoid(s1);
            if (t_out) {
                t_out[(int64_t)r * BF_LR + i0] = t0;
                t_out[(int64_t)r * BF_LR + i1] = t1;
            }
            bf_fwht64_warp(t0, t1, lane);
            const float local_max = gr_warp_max(fmaxf(fabsf(t0), fabsf(t1)));
            if (lane == 0) sh_p1_warps[warp] = local_max;
        }
        __syncthreads();
        if (warp < 5) {
            float block_max = 0.0f;
            #pragma unroll
            for (int w = 0; w < 5; ++w) block_max = fmaxf(block_max, sh_p1_warps[w]);
            const float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
            const float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
            const int8_t q0 = bf_quant1_i8(t0, inv_t_sc);
            const int8_t q1 = bf_quant1_i8(t1, inv_t_sc);
            const uint32_t pair = static_cast<uint32_t>(static_cast<uint8_t>(q0))
                                | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8);
            const uint32_t hi_pair = __shfl_down_sync(0xFFFFFFFFu, pair, 1);
            if ((lane & 1) == 0) {
                reinterpret_cast<uint32_t*>(g_bf_t_i8[r])[i0 >> 2] = pair | (hi_pair << 16);
            }
            const int wsum = bf_warp_sum_i32((int)q0 + (int)q1);
            if (lane == 0) {
                sh_p25_isum[warp] = wsum;
                if (warp == 0) g_bf_t_sc[r] = t_sc;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t tot_tsum = 0;
            #pragma unroll
            for (int w = 0; w < 5; ++w) tot_tsum += sh_p25_isum[w];
            g_bf_t_sum[r] = tot_tsum;
            bf_atom_add_release_gpu(&g_bf_cnt[7].v, 1u);
        }
    }

    // =========================================================================
    // Phase 3: All 160 Up CTAs wait for g_bf_cnt[7] >= rows, stage sh.up.t_*,
    // wait for up_i4 cp.async, run Up INT4 GEMM -> mixed_f16
    // =========================================================================
    if (tid == 0) {
        const unsigned int target = (unsigned int)rows;
        while (bf_ld_acquire_u32(&g_bf_cnt[7].v) < target) { bf_spin_backoff(); }
    }
    __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
    __threadfence();
#endif

    const int h = warp >> 1;
    const int kh = warp & 1;
    const int4* tile = sh.up.up_i4 + h * (LR32 * 16);
    const int col0 = gid;
    const int col1 = col0 + 8;
    const int64_t row_idx0 = (int64_t)h * BF_H_DIM + (ub << 4) + col0;
    const int64_t row_idx1 = row_idx0 + 8;
    const float usc0 = __half2float(bf_ldg_half(up_sc + row_idx0));
    const float usc1 = __half2float(bf_ldg_half(up_sc + row_idx1));

    #pragma unroll
    for (int chunk = 0; chunk < NUM_CHUNKS; ++chunk) {
        const int r_base = chunk * 8;
        const int chunk_rows = min(8, rows - r_base);
        if (chunk_rows <= 0) break;

        if (tid < chunk_rows * BF_LR16) {
            const int rl = tid / BF_LR16;
            const int k16 = tid - rl * BF_LR16;
            const int4* src = reinterpret_cast<const int4*>(g_bf_t_i8[r_base + rl]);
            int4* dst = reinterpret_cast<int4*>(sh.up.t_i8[rl]);
            bf_cp_async_16(dst + k16, src + k16);
        }
        bf_cp_commit();
        if (tid < chunk_rows) {
            sh.up.t_sc[tid] = bf_ldcg_f32(&g_bf_t_sc[r_base + tid]);
            sh.up.t_sum[tid] = bf_ldcg_i32(&g_bf_t_sum[r_base + tid]);
        }
        bf_cp_wait_all();
        __syncthreads();

        if constexpr (R_MODE == 1) {
            const int half_c = kh;
            const int col_g = lane & 7;
            const int u_tid_g = lane >> 3;
            int acc = 0;
            #pragma unroll
            for (int ks = 0; ks < LR32; ++ks) {
                const uint32_t p = reinterpret_cast<const uint32_t*>(&tile[ks * 16 + half_c * 8 + col_g])[u_tid_g];
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[0][ks * 32 + u_tid_g * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[0][ks * 32 + 16 + u_tid_g * 4]);
                acc = __dp4a((int)(p & 0x0F0F0F0Fu), (int)b0, acc);
                acc = __dp4a((int)((p >> 4) & 0x0F0F0F0Fu), (int)b1, acc);
            }
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
            if (u_tid_g == 0) {
                const int col = half_c * 8 + col_g;
                const int64_t row_idx = (int64_t)h * BF_H_DIM + (ub << 4) + col;
                const float usc = __half2float(bf_ldg_half(up_sc + row_idx));
                sh.up.mix[0][h][col] = bf_fast_sigmoid((float)(acc - 8 * sh.up.t_sum[0]) * (usc * sh.up.t_sc[0]))
                    * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[row_idx]));
            }
            __syncthreads();
        } else {
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            #pragma unroll
            for (int ks = kh * 5; ks < kh * 5 + 5; ++ks) {
                const uint32_t p0 = reinterpret_cast<const uint32_t*>(&tile[ks * 16 + gid])[tid_g];
                const uint32_t p1 = reinterpret_cast<const uint32_t*>(&tile[ks * 16 + gid + 8])[tid_g];
                const uint32_t a0 = p0 & 0x0F0F0F0Fu;
                const uint32_t a2 = (p0 >> 4) & 0x0F0F0F0Fu;
                const uint32_t a1 = p1 & 0x0F0F0F0Fu;
                const uint32_t a3 = (p1 >> 4) & 0x0F0F0F0Fu;
                const uint32_t b0 = (gid < chunk_rows)
                    ? *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[gid][ks * 32 + tid_g * 4]) : 0u;
                const uint32_t b1 = (gid < chunk_rows)
                    ? *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[gid][ks * 32 + 16 + tid_g * 4]) : 0u;
                bf_mma_m16n8k32_u8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            const int kh_off = kh * 16;
            if (r_loc0 < chunk_rows) {
                sh.up.mix[r_loc0][h][kh_off + col0] = (float)d0;
                sh.up.mix[r_loc0][h][kh_off + col1] = (float)d2;
            }
            if (r_loc1 < chunk_rows) {
                sh.up.mix[r_loc1][h][kh_off + col0] = (float)d1;
                sh.up.mix[r_loc1][h][kh_off + col1] = (float)d3;
            }
            __syncthreads();
            if (kh == 0) {
                if (r_loc0 < chunk_rows) {
                    const int r0 = r_base + r_loc0;
                    const float tsc0 = sh.up.t_sc[r_loc0];
                    const float z0 = (float)(8 * sh.up.t_sum[r_loc0]);
                    const float tot0 = sh.up.mix[r_loc0][h][col0] + sh.up.mix[r_loc0][h][16 + col0] - z0;
                    const float tot2 = sh.up.mix[r_loc0][h][col1] + sh.up.mix[r_loc0][h][16 + col1] - z0;
                    sh.up.mix[r_loc0][h][col0] = bf_fast_sigmoid(tot0 * (usc0 * tsc0))
                        * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r0 * BF_K_DIM + row_idx0]));
                    sh.up.mix[r_loc0][h][col1] = bf_fast_sigmoid(tot2 * (usc1 * tsc0))
                        * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r0 * BF_K_DIM + row_idx1]));
                }
                if (r_loc1 < chunk_rows) {
                    const int r1 = r_base + r_loc1;
                    const float tsc1 = sh.up.t_sc[r_loc1];
                    const float z1 = (float)(8 * sh.up.t_sum[r_loc1]);
                    const float tot1 = sh.up.mix[r_loc1][h][col0] + sh.up.mix[r_loc1][h][16 + col0] - z1;
                    const float tot3 = sh.up.mix[r_loc1][h][col1] + sh.up.mix[r_loc1][h][16 + col1] - z1;
                    sh.up.mix[r_loc1][h][col0] = bf_fast_sigmoid(tot1 * (usc0 * tsc1))
                        * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r1 * BF_K_DIM + row_idx0]));
                    sh.up.mix[r_loc1][h][col1] = bf_fast_sigmoid(tot3 * (usc1 * tsc1))
                        * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r1 * BF_K_DIM + row_idx1]));
                }
            }
            __syncthreads();
        }
        if (tid < chunk_rows * 2) {
            const int rl = tid >> 1;
            const int c0 = (tid & 1) << 3;
            float sv[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = c0 + k;
                sv[k] = (sh.up.mix[rl][0][c] + sh.up.mix[rl][1][c]
                       + sh.up.mix[rl][2][c] + sh.up.mix[rl][3][c]) * 0.25f;
            }
            uint4 out8;
            half2* hp = reinterpret_cast<half2*>(&out8);
            hp[0] = __floats2half2_rn(sv[0], sv[1]);
            hp[1] = __floats2half2_rn(sv[2], sv[3]);
            hp[2] = __floats2half2_rn(sv[4], sv[5]);
            hp[3] = __floats2half2_rn(sv[6], sv[7]);
            reinterpret_cast<uint4*>(mixed_f16 + (int64_t)(r_base + rl) * BF_H_DIM + (ub << 4) + c0)[0] = out8;
        }
        if constexpr (NUM_CHUNKS > 1) {
            if (chunk + 1 < NUM_CHUNKS) __syncthreads();
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (bf_atom_add_acq_rel_gpu(&g_bf_cnt[6].v, 1u) + 1u == (unsigned int)GRID_CTAS) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) bf_st_release_gpu(&g_bf_cnt[c].v, 0u);
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

// Kernel 1 (grid = 4 * rows, block = 256): streams_f32 RMW + RMSNorm + FWHT-128 + INT8 quant + inject_f16 GEMV.
__global__ __launch_bounds__(256, 4) void gr_i4_pdl_phase1_norm_inj_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    const half* __restrict__ inject_f16,
    float rms_eps,
    int32_t do_post,
    BfInt4Scratch* __restrict__ scratch)
{
    half* g_bf_norm_s_f16 = scratch->norm_s_f16;
    int8_t* g_bf_norm_s_i8 = scratch->norm_s_i8;
    half* g_bf_norm_s_sc_h = scratch->norm_s_sc_h;
    int32_t* g_bf_norm_s_xsum = scratch->norm_s_xsum;
    float* g_bf_inj_partials = scratch->inj_partials;
    __shared__ float sh_warps[32];

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = bid >> 2;
    const int h = bid & 3;
    const int64_t rh_off = ((int64_t)r * BF_HC + h) * BF_H_DIM;

    es_internal::es_pdl_wait();

    float* s_ptr = streams_f32 + rh_off;
    const half* sub_ptr = sublayer_out_f16 + (int64_t)r * BF_H_DIM;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + (int64_t)h * BF_H_DIM) : nullptr;
    half* dst_f16 = g_bf_norm_s_f16 + rh_off;
    int4* dst_i8_u4 = reinterpret_cast<int4*>(g_bf_norm_s_i8 + rh_off);

    const bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    const bool vec8_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 15) == 0);
    const bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));
    const int half_warp = tid >> 4;
    const int hlane = tid & 15;
    const float pw = prev_post_f32[r * BF_HC + h];

    float4 sv0[2], sv1[2];
    float sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g_local = half_warp + (it << 4);
        if (g_local < BF_G_PER_H) {
            const int d8_idx = (g_local << 4) + hlane;
            bf_load_apply8(s_ptr, sub_ptr, pw, d8_idx, vec4_s, vec8_sub, sv0[it], sv1[it]);
            if (vec4_s && vec8_sub) {
                float4* s4 = reinterpret_cast<float4*>(s_ptr);
                s4[d8_idx << 1] = sv0[it];
                s4[(d8_idx << 1) + 1] = sv1[it];
            } else {
                const int d0 = d8_idx << 3;
                s_ptr[d0 + 0] = sv0[it].x; s_ptr[d0 + 1] = sv0[it].y;
                s_ptr[d0 + 2] = sv0[it].z; s_ptr[d0 + 3] = sv0[it].w;
                s_ptr[d0 + 4] = sv1[it].x; s_ptr[d0 + 5] = sv1[it].y;
                s_ptr[d0 + 6] = sv1[it].z; s_ptr[d0 + 7] = sv1[it].w;
            }
            sq = fmaf(sv0[it].x, sv0[it].x, fmaf(sv0[it].y, sv0[it].y,
                 fmaf(sv0[it].z, sv0[it].z, fmaf(sv0[it].w, sv0[it].w,
                 fmaf(sv1[it].x, sv1[it].x, fmaf(sv1[it].y, sv1[it].y,
                 fmaf(sv1[it].z, sv1[it].z, fmaf(sv1[it].w, sv1[it].w, sq))))))));
        }
    }
    const float total_sq = gr_block_sum(sq, sh_warps, 8);
    const float rmr = rsqrtf(total_sq * (1.0f / (float)BF_H_DIM) + rms_eps);

    uint4 s8_saved[2];
    float v_hat[2][8];
    float amax0 = 0.0f, amax1 = 0.0f;
    const bool want_inj = (do_post != 0 && inject_f16 != nullptr);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g_local = half_warp + (it << 4);
        const bool valid_g = (g_local < BF_G_PER_H);
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (valid_g) {
            const int d8_idx = (g_local << 4) + hlane;
            bf_norm8_apply_weight(sv0[it], sv1[it], nw_ptr, d8_idx, vec8_nw, rmr, v);
            uint4 s8;
            half2* hp = reinterpret_cast<half2*>(&s8);
            hp[0] = __floats2half2_rn(v[0], v[1]);
            hp[1] = __floats2half2_rn(v[2], v[3]);
            hp[2] = __floats2half2_rn(v[4], v[5]);
            hp[3] = __floats2half2_rn(v[6], v[7]);
            reinterpret_cast<uint4*>(dst_f16)[d8_idx] = s8;
            s8_saved[it] = s8;
        }
        bf_fwht128_halfwarp(v, hlane);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v_hat[it][k] = v[k];
            if (g_local < BF_G_PER_HALF) {
                amax0 = fmaxf(amax0, fabsf(v[k]));
            } else if (valid_g) {
                amax1 = fmaxf(amax1, fabsf(v[k]));
            }
        }
    }

    amax0 = gr_warp_max(amax0);
    amax1 = gr_warp_max(amax1);
    if (lane == 0) {
        sh_warps[warp] = amax0;
        sh_warps[8 + warp] = amax1;
    }
    __syncthreads();
    float bmax0 = 0.0f, bmax1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        bmax0 = fmaxf(bmax0, sh_warps[w]);
        bmax1 = fmaxf(bmax1, sh_warps[8 + w]);
    }
    const half sc0_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(bmax0));
    const half sc1_h = __float2half_rn(es_internal::es_fdiv127_rn_fast(bmax1));
    const float sc0_f = __half2float(sc0_h);
    const float sc1_f = __half2float(sc1_h);
    const float inv_sc0 = (sc0_f > 0.0f) ? __fdividef(1.0f, sc0_f) : 0.0f;
    const float inv_sc1 = (sc1_f > 0.0f) ? __fdividef(1.0f, sc1_f) : 0.0f;

    int xsum0 = 0, xsum1 = 0;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g_local = half_warp + (it << 4);
        if (g_local < BF_G_PER_H) {
            const bool is_h0 = (g_local < BF_G_PER_HALF);
            const float inv_sc = is_h0 ? inv_sc0 : inv_sc1;
            uint32_t lo = 0u, hi = 0u;
            int lsum = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t q0 = bf_quant1_i8(v_hat[it][k], inv_sc);
                const int8_t q1 = bf_quant1_i8(v_hat[it][k + 4], inv_sc);
                lsum += (int)q0 + (int)q1;
                lo |= (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << (k * 8));
                hi |= (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << (k * 8));
            }
            if (is_h0) xsum0 += lsum;
            else xsum1 += lsum;
            const int64_t dst_idx = (static_cast<int64_t>(g_local) << 4) + hlane;
            reinterpret_cast<uint2*>(dst_i8_u4)[dst_idx] = make_uint2(lo, hi);
        }
    }
    xsum0 = bf_warp_sum_i32(xsum0);
    xsum1 = bf_warp_sum_i32(xsum1);
    int32_t* sh_isum = reinterpret_cast<int32_t*>(sh_warps + 16);
    if (lane == 0) {
        sh_isum[warp] = xsum0;
        sh_isum[8 + warp] = xsum1;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t tot0 = 0, tot1 = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot0 += sh_isum[w];
            tot1 += sh_isum[8 + w];
        }
        const int base_h = r * BF_DOWN_PARTIALS_PER_ROW + h * BF_DOWN_SPLITS;
        g_bf_norm_s_sc_h[base_h + 0] = sc0_h;
        g_bf_norm_s_sc_h[base_h + 1] = sc1_h;
        g_bf_norm_s_xsum[base_h + 0] = tot0;
        g_bf_norm_s_xsum[base_h + 1] = tot1;
    }

    if (want_inj) {
        float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int g_local = half_warp + (it << 4);
            if (g_local < BF_G_PER_H) {
                const int d8_idx = (g_local << 4) + hlane;
                #pragma unroll
                for (int o = 0; o < BF_HC; ++o) {
                    const uint4 w8 = __ldg(reinterpret_cast<const uint4*>(
                        inject_f16 + (int64_t)o * BF_K_DIM + (int64_t)h * BF_H_DIM) + d8_idx);
                    inj_acc[o] = bf_dot_f16x8(s8_saved[it], w8, inj_acc[o]);
                }
            }
        }
        #pragma unroll
        for (int o = 0; o < BF_HC; ++o) {
            const float ws = gr_warp_sum(inj_acc[o]);
            if (lane == 0) sh_warps[o * 8 + warp] = ws;
        }
        __syncthreads();
        if (tid == 0) {
            float s4[4];
            #pragma unroll
            for (int o = 0; o < BF_HC; ++o) {
                float sum_o = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum_o += sh_warps[o * 8 + w];
                s4[o] = sum_o;
            }
            *reinterpret_cast<float4*>(&g_bf_inj_partials[(r * BF_HC + h) * BF_HC]) =
                make_float4(s4[0], s4[1], s4[2], s4[3]);
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

// Kernel 2 (grid = 160, block = 256): Down INT4 MMA -> g_bf_down_partials (zero spin-barriers).
template <int R_MODE>
__global__ __launch_bounds__(256, 4) void gr_i4_pdl_phase2_down_kernel(
    const uint8_t* __restrict__ down_i4,
    const half* __restrict__ down_sc,
    int32_t rows,
    BfInt4Scratch* __restrict__ scratch)
{
    const int8_t* g_bf_norm_s_i8 = scratch->norm_s_i8;
    const half* g_bf_norm_s_sc_h = scratch->norm_s_sc_h;
    const int32_t* g_bf_norm_s_xsum = scratch->norm_s_xsum;
    float* g_bf_down_partials = scratch->down_partials;
    __shared__ BfDnSmemI4<8> sh;

    const int down_bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int nb = down_bid >> 3;
    const int h = (down_bid >> 1) & 3;
    const int ks = down_bid & 1;
    const int j_base = nb * 16;
    const int k_half_off = ks * BF_H_HALF;
    const int partial_slot = h * BF_DOWN_SPLITS + ks;

    // Preload down_i4 + down_sc BEFORE es_pdl_wait() (overlapped with Kernel 1).
    for (int idx = tid; idx < 16 * 40; idx += 256) {
        const int m = idx / 40;
        const int k16 = idx - m * 40;
        const int4* src_row = reinterpret_cast<const int4*>(
            down_i4 + (int64_t)(j_base + m) * (BF_K_DIM >> 1) + (int64_t)partial_slot * 640);
        bf_cp_async_16(reinterpret_cast<int4*>(sh.w_i4[m]) + k16, src_row + k16);
    }
    bf_cp_commit();
    if (tid < 16) {
        sh.w_sc[tid] = __half2float(bf_ldg_half(
            down_sc + (int64_t)(j_base + tid) * BF_DOWN_PARTIALS_PER_ROW + partial_slot));
    }

    es_internal::es_pdl_wait();

    constexpr int NUM_CHUNKS = (R_MODE == 16) ? 2 : 1;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int r_loc0 = tid_g * 2;
    const int r_loc1 = tid_g * 2 + 1;

    #pragma unroll
    for (int chunk = 0; chunk < NUM_CHUNKS; ++chunk) {
        const int r_base = chunk * 8;
        const int chunk_rows = min(8, rows - r_base);
        if (chunk_rows <= 0) break;

        for (int idx = tid; idx < chunk_rows * BF_H_HALF16; idx += 256) {
            const int rl = idx / BF_H_HALF16;
            const int k16 = idx - rl * BF_H_HALF16;
            const int r = r_base + rl;
            const int4* src = reinterpret_cast<const int4*>(
                g_bf_norm_s_i8 + ((int64_t)r * BF_HC + h) * BF_H_DIM + k_half_off);
            bf_cp_async_16(reinterpret_cast<int4*>(sh.s_i8[rl]) + k16, src + k16);
        }
        bf_cp_commit();
        if (tid < chunk_rows) {
            const int r = r_base + tid;
            sh.s_sc[tid] = __half2float(g_bf_norm_s_sc_h[r * BF_DOWN_PARTIALS_PER_ROW + partial_slot]);
            sh.s_xsum[tid] = g_bf_norm_s_xsum[r * BF_DOWN_PARTIALS_PER_ROW + partial_slot];
        }
        bf_cp_wait_all();
        __syncthreads();

        const int ks_base = warp * 5;
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int step = 0; step < 5; ++step) {
            const int k_idx = ks_base + step;
            const int p_off = k_idx * 16 + tid_g * 4;
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&sh.w_i4[gid][p_off]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&sh.w_i4[gid + 8][p_off]);
            const uint32_t a0 = p0 & 0x0F0F0F0Fu;
            const uint32_t a2 = (p0 >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = p1 & 0x0F0F0F0Fu;
            const uint32_t a3 = (p1 >> 4) & 0x0F0F0F0Fu;
            const int k0 = k_idx * 32 + tid_g * 4;
            const int k1 = k0 + 16;
            const uint32_t b0 = (gid < chunk_rows)
                ? *reinterpret_cast<const uint32_t*>(&sh.s_i8[gid][k0]) : 0u;
            const uint32_t b1 = (gid < chunk_rows)
                ? *reinterpret_cast<const uint32_t*>(&sh.s_i8[gid][k1]) : 0u;
            bf_mma_m16n8k32_u8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }

        __syncthreads();
        int32_t (*red4)[32][4] = (NUM_CHUNKS == 1)
            ? reinterpret_cast<int32_t (*)[32][4]>(sh.w_i4)
            : reinterpret_cast<int32_t (*)[32][4]>(sh.s_i8);
        red4[warp][lane][0] = d0;
        red4[warp][lane][1] = d1;
        red4[warp][lane][2] = d2;
        red4[warp][lane][3] = d3;
        __syncthreads();
        if (warp < 4) {
            const int p = warp;
            const int r_loc = (p & 1) ? r_loc1 : r_loc0;
            if (r_loc < chunk_rows) {
                const int m_loc = (p >= 2) ? (gid + 8) : gid;
                int32_t isum = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) isum += red4[w][lane][p];
                const float val = (float)(isum - 8 * sh.s_xsum[r_loc])
                                * (sh.w_sc[m_loc] * sh.s_sc[r_loc]);
                const int r = r_base + r_loc;
                g_bf_down_partials[((int64_t)r * BF_DOWN_PARTIALS_PER_ROW + partial_slot) * BF_TOTAL_M + j_base + m_loc] = val;
            }
        }
        if constexpr (NUM_CHUNKS > 1) {
            if (chunk + 1 < NUM_CHUNKS) __syncthreads();
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

// Kernel 3 (grid = rows, block = 160): down_partials -> SiLU -> FWHT-64 -> g_bf_t_* + post_out reduction.
__global__ __launch_bounds__(160, 4) void gr_i4_pdl_phase25_silu_fwht_post_kernel(
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    int32_t rows,
    int32_t do_post,
    BfInt4Scratch* __restrict__ scratch)
{
    const float* g_bf_down_partials = scratch->down_partials;
    int8_t (*g_bf_t_i8)[BF_LR] = scratch->t_i8;
    float* g_bf_t_sc = scratch->t_sc;
    int32_t* g_bf_t_sum = scratch->t_sum;
    const float* g_bf_inj_partials = scratch->inj_partials;
    __shared__ float sh_warps[8];
    __shared__ int32_t sh_isum[8];

    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    es_internal::es_pdl_wait();

    const int64_t r_off = (int64_t)r * BF_DOWN_PARTIALS_PER_ROW * BF_TOTAL_M;
    const int i0 = warp * 64 + lane * 2;
    const int i1 = i0 + 1;
    const float dot0 = g_bf_down_partials[r_off + 0 * BF_TOTAL_M + i0]
                     + g_bf_down_partials[r_off + 1 * BF_TOTAL_M + i0]
                     + g_bf_down_partials[r_off + 2 * BF_TOTAL_M + i0]
                     + g_bf_down_partials[r_off + 3 * BF_TOTAL_M + i0]
                     + g_bf_down_partials[r_off + 4 * BF_TOTAL_M + i0]
                     + g_bf_down_partials[r_off + 5 * BF_TOTAL_M + i0]
                     + g_bf_down_partials[r_off + 6 * BF_TOTAL_M + i0]
                     + g_bf_down_partials[r_off + 7 * BF_TOTAL_M + i0];
    const float dot1 = g_bf_down_partials[r_off + 0 * BF_TOTAL_M + i1]
                     + g_bf_down_partials[r_off + 1 * BF_TOTAL_M + i1]
                     + g_bf_down_partials[r_off + 2 * BF_TOTAL_M + i1]
                     + g_bf_down_partials[r_off + 3 * BF_TOTAL_M + i1]
                     + g_bf_down_partials[r_off + 4 * BF_TOTAL_M + i1]
                     + g_bf_down_partials[r_off + 5 * BF_TOTAL_M + i1]
                     + g_bf_down_partials[r_off + 6 * BF_TOTAL_M + i1]
                     + g_bf_down_partials[r_off + 7 * BF_TOTAL_M + i1];
    const float s0 = dot0 * 0.25f;
    const float s1 = dot1 * 0.25f;
    float t0 = s0 * bf_fast_sigmoid(s0);
    float t1 = s1 * bf_fast_sigmoid(s1);
    if (t_out) {
        t_out[(int64_t)r * BF_LR + i0] = t0;
        t_out[(int64_t)r * BF_LR + i1] = t1;
    }
    bf_fwht64_warp(t0, t1, lane);
    const float local_max = gr_warp_max(fmaxf(fabsf(t0), fabsf(t1)));
    if (lane == 0) sh_warps[warp] = local_max;
    __syncthreads();

    float block_max = 0.0f;
    #pragma unroll
    for (int w = 0; w < 5; ++w) block_max = fmaxf(block_max, sh_warps[w]);
    const float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
    const float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;

    const int8_t q0 = bf_quant1_i8(t0, inv_t_sc);
    const int8_t q1 = bf_quant1_i8(t1, inv_t_sc);
    g_bf_t_i8[r][i0] = q0;
    g_bf_t_i8[r][i0 + 1] = q1;
    const int wsum = bf_warp_sum_i32((int)q0 + (int)q1);
    if (lane == 0) sh_isum[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        int32_t tot_tsum = 0;
        #pragma unroll
        for (int w = 0; w < 5; ++w) tot_tsum += sh_isum[w];
        g_bf_t_sc[r] = t_sc;
        g_bf_t_sum[r] = tot_tsum;
    }

    if (r == 0 && do_post && post_out != nullptr && tid < rows * BF_HC) {
        const int pr = tid >> 2;
        const int po = tid & 3;
        const float dot = g_bf_inj_partials[(pr * BF_HC + 0) * BF_HC + po]
                        + g_bf_inj_partials[(pr * BF_HC + 1) * BF_HC + po]
                        + g_bf_inj_partials[(pr * BF_HC + 2) * BF_HC + po]
                        + g_bf_inj_partials[(pr * BF_HC + 3) * BF_HC + po];
        post_out[pr * BF_HC + po] = 2.0f * bf_fast_sigmoid(dot * 0.25f);
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

// Kernel 4 (grid = 160, block = 256): Up INT4 Split-K MMA + coalesced mixed_f16 write (zero spin-barriers).
template <int R_MODE>
__global__ __launch_bounds__(256, 4) void gr_i4_pdl_phase3_up_kernel(
    const uint8_t* __restrict__ up_i4,
    const half* __restrict__ up_sc,
    half* __restrict__ mixed_f16,
    int32_t rows,
    const BfInt4Scratch* __restrict__ scratch)
{
    const half* g_bf_norm_s_f16 = scratch->norm_s_f16;
    const int8_t (*g_bf_t_i8)[BF_LR] = scratch->t_i8;
    const float* g_bf_t_sc = scratch->t_sc;
    const int32_t* g_bf_t_sum = scratch->t_sum;
    __shared__ BfUpSmemI4<8> sh;

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int UP_DT = 1;
    constexpr int LR32 = BF_LR >> 5;  // 10

    // Preload up_i4 (10 KB) + up_sc BEFORE es_pdl_wait() (overlapped with Kernel 3).
    {
        const int4* u16_base = reinterpret_cast<const int4*>(up_i4);
        #pragma unroll
        for (int uh = 0; uh < BF_HC; ++uh) {
            const int4* src_h = u16_base + (((int64_t)uh * BF_HD16 + bid * UP_DT) * LR32) * 16;
            int4* dst_h = sh.up_i4 + uh * (UP_DT * LR32 * 16);
            for (int idx = tid; idx < UP_DT * LR32 * 16; idx += 256) {
                bf_cp_async_16(dst_h + idx, src_h + idx);
            }
        }
        bf_cp_commit();
    }

    const int h = warp >> 1;
    const int kh = warp & 1;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int r_loc0 = tid_g * 2;
    const int r_loc1 = tid_g * 2 + 1;
    const int4* tile = sh.up_i4 + h * (LR32 * 16);
    const int col0 = gid;
    const int col1 = col0 + 8;
    const int64_t row_idx0 = (int64_t)h * BF_H_DIM + (bid << 4) + col0;
    const int64_t row_idx1 = row_idx0 + 8;
    const float usc0 = __half2float(bf_ldg_half(up_sc + row_idx0));
    const float usc1 = __half2float(bf_ldg_half(up_sc + row_idx1));

    es_internal::es_pdl_wait();
    bf_cp_wait_all();
    __syncthreads();

    constexpr int NUM_CHUNKS = (R_MODE == 16) ? 2 : 1;
    #pragma unroll
    for (int chunk = 0; chunk < NUM_CHUNKS; ++chunk) {
        const int r_base = chunk * 8;
        const int chunk_rows = min(8, rows - r_base);
        if (chunk_rows <= 0) break;

        if (tid < chunk_rows * BF_LR16) {
            const int rl = tid / BF_LR16;
            const int k16 = tid - rl * BF_LR16;
            const int4* src = reinterpret_cast<const int4*>(g_bf_t_i8[r_base + rl]);
            int4* dst = reinterpret_cast<int4*>(sh.t_i8[rl]);
            bf_cp_async_16(dst + k16, src + k16);
        }
        bf_cp_commit();
        if (tid < chunk_rows) {
            sh.t_sc[tid] = g_bf_t_sc[r_base + tid];
            sh.t_sum[tid] = g_bf_t_sum[r_base + tid];
        }
        bf_cp_wait_all();
        __syncthreads();

        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int ks = kh * 5; ks < kh * 5 + 5; ++ks) {
            const uint32_t p0 = reinterpret_cast<const uint32_t*>(&tile[ks * 16 + gid])[tid_g];
            const uint32_t p1 = reinterpret_cast<const uint32_t*>(&tile[ks * 16 + gid + 8])[tid_g];
            const uint32_t a0 = p0 & 0x0F0F0F0Fu;
            const uint32_t a2 = (p0 >> 4) & 0x0F0F0F0Fu;
            const uint32_t a1 = p1 & 0x0F0F0F0Fu;
            const uint32_t a3 = (p1 >> 4) & 0x0F0F0F0Fu;
            const uint32_t b0 = (gid < chunk_rows)
                ? *reinterpret_cast<const uint32_t*>(&sh.t_i8[gid][ks * 32 + tid_g * 4]) : 0u;
            const uint32_t b1 = (gid < chunk_rows)
                ? *reinterpret_cast<const uint32_t*>(&sh.t_i8[gid][ks * 32 + 16 + tid_g * 4]) : 0u;
            bf_mma_m16n8k32_u8s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        const int kh_off = kh * 16;
        if (r_loc0 < chunk_rows) {
            sh.mix[r_loc0][h][kh_off + col0] = (float)d0;
            sh.mix[r_loc0][h][kh_off + col1] = (float)d2;
        }
        if (r_loc1 < chunk_rows) {
            sh.mix[r_loc1][h][kh_off + col0] = (float)d1;
            sh.mix[r_loc1][h][kh_off + col1] = (float)d3;
        }
        __syncthreads();
        if (kh == 0) {
            if (r_loc0 < chunk_rows) {
                const int r0 = r_base + r_loc0;
                const float tsc0 = sh.t_sc[r_loc0];
                const float z0 = (float)(8 * sh.t_sum[r_loc0]);
                const float tot0 = sh.mix[r_loc0][h][col0] + sh.mix[r_loc0][h][16 + col0] - z0;
                const float tot2 = sh.mix[r_loc0][h][col1] + sh.mix[r_loc0][h][16 + col1] - z0;
                sh.mix[r_loc0][h][col0] = bf_fast_sigmoid(tot0 * (usc0 * tsc0))
                    * __half2float(g_bf_norm_s_f16[(int64_t)r0 * BF_K_DIM + row_idx0]);
                sh.mix[r_loc0][h][col1] = bf_fast_sigmoid(tot2 * (usc1 * tsc0))
                    * __half2float(g_bf_norm_s_f16[(int64_t)r0 * BF_K_DIM + row_idx1]);
            }
            if (r_loc1 < chunk_rows) {
                const int r1 = r_base + r_loc1;
                const float tsc1 = sh.t_sc[r_loc1];
                const float z1 = (float)(8 * sh.t_sum[r_loc1]);
                const float tot1 = sh.mix[r_loc1][h][col0] + sh.mix[r_loc1][h][16 + col0] - z1;
                const float tot3 = sh.mix[r_loc1][h][col1] + sh.mix[r_loc1][h][16 + col1] - z1;
                sh.mix[r_loc1][h][col0] = bf_fast_sigmoid(tot1 * (usc0 * tsc1))
                    * __half2float(g_bf_norm_s_f16[(int64_t)r1 * BF_K_DIM + row_idx0]);
                sh.mix[r_loc1][h][col1] = bf_fast_sigmoid(tot3 * (usc1 * tsc1))
                    * __half2float(g_bf_norm_s_f16[(int64_t)r1 * BF_K_DIM + row_idx1]);
            }
        }
        __syncthreads();
        if (tid < chunk_rows * 2) {
            const int rl = tid >> 1;
            const int c0 = (tid & 1) << 3;
            float sv[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = c0 + k;
                sv[k] = (sh.mix[rl][0][c] + sh.mix[rl][1][c]
                       + sh.mix[rl][2][c] + sh.mix[rl][3][c]) * 0.25f;
            }
            uint4 out8;
            half2* hp = reinterpret_cast<half2*>(&out8);
            hp[0] = __floats2half2_rn(sv[0], sv[1]);
            hp[1] = __floats2half2_rn(sv[2], sv[3]);
            hp[2] = __floats2half2_rn(sv[4], sv[5]);
            hp[3] = __floats2half2_rn(sv[6], sv[7]);
            reinterpret_cast<uint4*>(mixed_f16 + (int64_t)(r_base + rl) * BF_H_DIM + (bid << 4) + c0)[0] = out8;
        }
        if constexpr (NUM_CHUNKS > 1) {
            if (chunk + 1 < NUM_CHUNKS) __syncthreads();
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

}  // namespace

namespace gr_bf_internal {

cudaError_t launch_bf_int4_batch_fast(
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const uint8_t* down_i4, const half* down_sc,
    const uint8_t* up_i4, const half* up_sc, const half* inject_f16,
    float rms_eps, float* post_out, float* dots_f32, half* mixed_f16,
    int32_t rows, int32_t do_post, cudaStream_t cu_stream)
{
    int dev = 0;
    int sm_count = 0;
    int bpsm = 0;
    bool can_co_reside = false;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count > 0) {
        cudaError_t occ_err = (rows == 1)
            ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, gr_readout_batch_fast_int4_kernel<1>, 256, 0)
            : ((rows <= 8)
                ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, gr_readout_batch_fast_int4_kernel<8>, 256, 0)
                : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, gr_readout_batch_fast_int4_kernel<16>, 256, 0));
        if (occ_err == cudaSuccess && bpsm > 0 && (int64_t)bpsm * (int64_t)sm_count >= 320) {
            can_co_reside = true;
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    if (!can_co_reside) {
        return launch_bf_int4_pdl_phases(
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i4, down_sc, up_i4, up_sc, inject_f16,
            rms_eps, post_out, dots_f32, mixed_f16, rows, do_post, cu_stream);
    }
    BfInt4Scratch* scratch = get_bf_int4_scratch(cu_stream);
    if (!scratch) return cudaErrorMemoryAllocation;
    return (rows == 1)
        ? launch_kernel_pdl(
            gr_readout_batch_fast_int4_kernel<1>,
            dim3(320u), dim3(256u), 0, cu_stream,
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i4, down_sc, up_i4, up_sc, inject_f16,
            rms_eps, post_out, dots_f32, mixed_f16, rows, do_post, scratch)
        : ((rows <= 8)
            ? launch_kernel_pdl(
                gr_readout_batch_fast_int4_kernel<8>,
                dim3(320u), dim3(256u), 0, cu_stream,
                streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
                down_i4, down_sc, up_i4, up_sc, inject_f16,
                rms_eps, post_out, dots_f32, mixed_f16, rows, do_post, scratch)
            : launch_kernel_pdl(
                gr_readout_batch_fast_int4_kernel<16>,
                dim3(320u), dim3(256u), 0, cu_stream,
                streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
                down_i4, down_sc, up_i4, up_sc, inject_f16,
                rms_eps, post_out, dots_f32, mixed_f16, rows, do_post, scratch));
}

cudaError_t launch_bf_int4_pdl_phases(
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const uint8_t* down_i4, const half* down_sc,
    const uint8_t* up_i4, const half* up_sc, const half* inject_f16,
    float rms_eps, float* post_out, float* dots_f32, half* mixed_f16,
    int32_t rows, int32_t do_post, cudaStream_t cu_stream)
{
    BfInt4Scratch* scratch = get_bf_int4_scratch(cu_stream);
    if (!scratch) return cudaErrorMemoryAllocation;
    cudaError_t err = launch_kernel_pdl(
        gr_i4_pdl_phase1_norm_inj_kernel,
        dim3((unsigned)(BF_HC * rows)), dim3(256u), 0, cu_stream,
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
        inject_f16, rms_eps, do_post, scratch);
    if (err != cudaSuccess) return err;

    if (rows <= 8) {
        err = launch_kernel_pdl(
            gr_i4_pdl_phase2_down_kernel<8>,
            dim3(160u), dim3(256u), 0, cu_stream,
            down_i4, down_sc, rows, scratch);
    } else {
        err = launch_kernel_pdl(
            gr_i4_pdl_phase2_down_kernel<16>,
            dim3(160u), dim3(256u), 0, cu_stream,
            down_i4, down_sc, rows, scratch);
    }
    if (err != cudaSuccess) return err;

    err = launch_kernel_pdl(
        gr_i4_pdl_phase25_silu_fwht_post_kernel,
        dim3((unsigned)rows), dim3(160u), 0, cu_stream,
        post_out, dots_f32, rows, do_post, scratch);
    if (err != cudaSuccess) return err;

    if (rows <= 8) {
        return launch_kernel_pdl(
            gr_i4_pdl_phase3_up_kernel<8>,
            dim3(160u), dim3(256u), 0, cu_stream,
            up_i4, up_sc, mixed_f16, rows, scratch);
    }
    return launch_kernel_pdl(
        gr_i4_pdl_phase3_up_kernel<16>,
        dim3(160u), dim3(256u), 0, cu_stream,
        up_i4, up_sc, mixed_f16, rows, scratch);
}

}  // namespace gr_bf_internal
