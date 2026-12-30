#include "gr_mix_batch_fast_common.cuh"

using namespace gr_bf_internal;

namespace {

struct BfInt8Scratch {
    CntLine cnt[8];
    alignas(16) half norm_s_f16[BF_MAX_ROWS * BF_K_DIM];
    alignas(16) int8_t norm_s_i8[BF_MAX_ROWS * BF_K_DIM];
    alignas(16) half norm_s_sc[BF_MAX_ROWS * BF_NUM_GROUPS];
    alignas(16) float down_partials[BF_MAX_ROWS * 16 * BF_TOTAL_M];
    alignas(128) int8_t t_i8[BF_MAX_ROWS][BF_LR];
    alignas(128) float t_sc[BF_MAX_ROWS];
    alignas(16) float inj_partials[BF_MAX_ROWS * BF_HC * BF_HC];
};

static BfInt8Scratch* get_bf_int8_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<BfInt8Scratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}

template <int UP_CTAS>
union BfSharedMem {
    static constexpr int UP_DT = (UP_CTAS == 160) ? 1 : 2;
    struct {
        alignas(16) int4 up_i8[BF_HC * UP_DT * BF_LR16 * 16]; // 20480 B (160) or 40960 B (80)
        alignas(16) int8_t t_i8[8][BF_LR + 16];               // 2688 B (+16 B pad/row)
        float t_sc[8];                                        // 32 B
        float mix[8][BF_HC][32];                              // 4096 B
        float warps[32];                                      // 128 B
    } up;
    struct {
        alignas(16) int8_t w_i8[16][BF_H_HALF + 16];          // 20736 B (+16 B pad/row)
        float w_sc[16][BF_G_PER_HALF];                        // 640 B
        alignas(16) int8_t s_i8[8][BF_H_HALF + 16];           // 10368 B (+16 B pad/row)
        float s_sc[8][BF_G_PER_HALF];                         // 320 B
    } dn;                                                     // Total: 32064 B
    struct {
        alignas(16) half w_f16[BF_HC][BF_H_DIM];              // 20480 B
    } inj;                                                    // Total: 20480 B
};

template <int UP_CTAS>
constexpr size_t bf_smem_bytes() {
    return (sizeof(BfSharedMem<UP_CTAS>) + 255u) & ~255u;
}
static_assert(bf_smem_bytes<80>() <= 48128, "BfSharedMem<80> must leave room for 1024B static SMEM at 2 CTAs/SM");
static_assert(bf_smem_bytes<160>() <= 32256, "BfSharedMem<160> must leave room for 1024B static SMEM at 3 CTAs/SM");

template <int R_MODE, int UP_CTAS = 80>
__global__ __launch_bounds__(256, (UP_CTAS == 160) ? 3 : 2) void gr_readout_batch_fast_int8_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    const int8_t* __restrict__ down_i8,
    const half* __restrict__ down_sc,
    const int8_t* __restrict__ up_i8,
    const half* __restrict__ up_sc,
    const half* __restrict__ inject_f16,
    float rms_eps,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    half* __restrict__ mixed_f16,
    int32_t rows,
    int32_t do_post,
    BfInt8Scratch* __restrict__ scratch)
{
    CntLine* g_bf_cnt = scratch->cnt;
    half* g_bf_norm_s_f16 = scratch->norm_s_f16;
    int8_t* g_bf_norm_s_i8 = scratch->norm_s_i8;
    half* g_bf_norm_s_sc = scratch->norm_s_sc;
    float* g_bf_down_partials = scratch->down_partials;
    int8_t (*g_bf_t_i8)[BF_LR] = scratch->t_i8;
    float* g_bf_t_sc = scratch->t_sc;
    float* g_bf_inj_partials = scratch->inj_partials;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    BfSharedMem<UP_CTAS>& sh = *reinterpret_cast<BfSharedMem<UP_CTAS>*>(smem_raw);

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // =========================================================================
    // Down CTAs: bid = UP_CTAS..UP_CTAS+159 (nb = 0..19, h = 0..3, ks = 0..1)
    // =========================================================================
    if (bid >= UP_CTAS) {
        const int down_bid = bid - UP_CTAS;
        const int nb = down_bid >> 3;
        const int h = (down_bid >> 1) & 3;
        const int ks = down_bid & 1;
        const int j_base = nb * 16;
        const int k_half_off = ks * BF_H_HALF;
        const int g_start = h * BF_G_PER_H + ks * BF_G_PER_HALF;
        const int partial_slot = h * BF_DOWN_SPLITS + ks;

        // t=0 non-blocking cp.async preload of down_i8[j_base..j_base+15][h*2560+ks*1280..+1279]
        // 16 * 80 = 1280 int4s = 20480 B (5 int4s per thread).
        {
            for (int idx = tid; idx < 16 * BF_H_HALF16; idx += 256) {
                const int m = idx / BF_H_HALF16;
                const int k16 = idx - m * BF_H_HALF16;
                const int4* src_row = reinterpret_cast<const int4*>(
                    down_i8 + (int64_t)(j_base + m) * BF_K_DIM + (int64_t)h * BF_H_DIM + k_half_off);
                bf_cp_async_16(reinterpret_cast<int4*>(sh.dn.w_i8[m]) + k16, src_row + k16);
            }
            bf_cp_commit();
            if (tid < 16 * BF_G_PER_HALF) {
                const int m = tid / BF_G_PER_HALF;
                const int gl = tid - m * BF_G_PER_HALF;
                sh.dn.w_sc[m][gl] = __half2float(bf_ldg_half(
                    down_sc + (int64_t)(j_base + m) * BF_NUM_GROUPS + g_start + gl));
            }
        }

        es_internal::es_pdl_wait();

        if (tid == 0) {
            const unsigned int target = (unsigned int)rows;
            while (bf_ld_acquire_u32(&g_bf_cnt[h].v) < target) { bf_spin_backoff(); }
        }
        __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
        __threadfence();
#endif

        if constexpr (R_MODE == 1) {
            // Stage row 0 stream h K-half norm_s_i8 (80 int4) and norm_s_sc (10 half) into SMEM.
            const int4* src_i8 = reinterpret_cast<const int4*>(
                g_bf_norm_s_i8 + (int64_t)h * BF_H_DIM + k_half_off);
            int4* sh_s = reinterpret_cast<int4*>(sh.dn.s_i8[0]);
            if (tid < BF_H_HALF16) bf_cp_async_16(sh_s + tid, src_i8 + tid);
            bf_cp_commit();
            if (tid < BF_G_PER_HALF) sh.dn.s_sc[0][tid] = __half2float(bf_ldcg_f16(&g_bf_norm_s_sc[g_start + tid]));
            bf_cp_wait_all();
            __syncthreads();

            const int m0 = warp;
            const int m1 = warp + 8;
            const int grp_in_warp = lane >> 3;
            const int glane = lane & 7;
            const int4* w0 = reinterpret_cast<const int4*>(sh.dn.w_i8[m0]);
            const int4* w1 = reinterpret_cast<const int4*>(sh.dn.w_i8[m1]);
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll
            for (int step = 0; step < 3; ++step) {
                const int gl = grp_in_warp + (step << 2);
                if (gl < BF_G_PER_HALF) {
                    const int off = (gl << 3) + glane;
                    const int4 sv = sh_s[off];
                    const float ssc = sh.dn.s_sc[0][gl];
                    acc0 = fmaf((float)bf_dp4a_i4(sv, w0[off]), ssc * sh.dn.w_sc[m0][gl], acc0);
                    acc1 = fmaf((float)bf_dp4a_i4(sv, w1[off]), ssc * sh.dn.w_sc[m1][gl], acc1);
                }
            }
            acc0 = gr_warp_sum(acc0);
            acc1 = gr_warp_sum(acc1);
            if (lane == 0) {
                g_bf_down_partials[(int64_t)partial_slot * BF_TOTAL_M + j_base + m0] = acc0;
                g_bf_down_partials[(int64_t)partial_slot * BF_TOTAL_M + j_base + m1] = acc1;
            }
        } else {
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

                // Stage chunk_rows of K-half norm_s_i8 and norm_s_sc into SMEM.
                for (int idx = tid; idx < chunk_rows * BF_H_HALF16; idx += 256) {
                    const int rl = idx / BF_H_HALF16;
                    const int k16 = idx - rl * BF_H_HALF16;
                    const int r = r_base + rl;
                    const int4* src = reinterpret_cast<const int4*>(
                        g_bf_norm_s_i8 + ((int64_t)r * BF_HC + h) * BF_H_DIM + k_half_off);
                    bf_cp_async_16(reinterpret_cast<int4*>(sh.dn.s_i8[rl]) + k16, src + k16);
                }
                bf_cp_commit();
                for (int idx = tid; idx < chunk_rows * BF_G_PER_HALF; idx += 256) {
                    const int rl = idx / BF_G_PER_HALF;
                    const int gl = idx - rl * BF_G_PER_HALF;
                    const int r = r_base + rl;
                    sh.dn.s_sc[rl][gl] = __half2float(
                        bf_ldcg_f16(&g_bf_norm_s_sc[(int64_t)r * BF_NUM_GROUPS + g_start + gl]));
                }
                bf_cp_wait_all();
                __syncthreads();

                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                const int ks_base = warp * 5;
                int cur_gl = ks_base >> 2;
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                auto flush_grp = [&](int gl) {
                    const float wsc0 = sh.dn.w_sc[gid][gl];
                    const float wsc1 = sh.dn.w_sc[gid + 8][gl];
                    const float ssc0 = (r_loc0 < chunk_rows) ? sh.dn.s_sc[r_loc0][gl] : 0.0f;
                    const float ssc1 = (r_loc1 < chunk_rows) ? sh.dn.s_sc[r_loc1][gl] : 0.0f;
                    acc0 = fmaf((float)d0, wsc0 * ssc0, acc0);
                    acc1 = fmaf((float)d1, wsc0 * ssc1, acc1);
                    acc2 = fmaf((float)d2, wsc1 * ssc0, acc2);
                    acc3 = fmaf((float)d3, wsc1 * ssc1, acc3);
                    d0 = 0;
                    d1 = 0;
                    d2 = 0;
                    d3 = 0;
                };
                #pragma unroll
                for (int step = 0; step < 5; ++step) {
                    const int k_idx = ks_base + step;
                    const int gl = k_idx >> 2;
                    if (gl != cur_gl) {
                        flush_grp(cur_gl);
                        cur_gl = gl;
                    }
                    const int k0 = k_idx * 32 + tid_g * 4;
                    const int k1 = k0 + 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh.dn.w_i8[gid][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh.dn.w_i8[gid + 8][k0]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh.dn.w_i8[gid][k1]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh.dn.w_i8[gid + 8][k1]);
                    const uint32_t b0 = (gid < chunk_rows)
                        ? *reinterpret_cast<const uint32_t*>(&sh.dn.s_i8[gid][k0]) : 0u;
                    const uint32_t b1 = (gid < chunk_rows)
                        ? *reinterpret_cast<const uint32_t*>(&sh.dn.s_i8[gid][k1]) : 0u;
                    bf_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }
                flush_grp(cur_gl);

                // Deterministic 8-warp reduction: 1-sync via dead sh.dn.w_i8 when NUM_CHUNKS==1,
                // or sh.dn.red when NUM_CHUNKS>1 (preserves sh.dn.w_i8 for chunk 1).
                if constexpr (NUM_CHUNKS == 1) {
                    __syncthreads();
                    float (*red4)[32][4] = reinterpret_cast<float (*)[32][4]>(sh.dn.w_i8);
                    red4[warp][lane][0] = acc0;
                    red4[warp][lane][1] = acc1;
                    red4[warp][lane][2] = acc2;
                    red4[warp][lane][3] = acc3;
                    __syncthreads();
                    if (warp < 4) {
                        const int p = warp;
                        const int r_loc = (p & 1) ? r_loc1 : r_loc0;
                        if (r_loc < chunk_rows) {
                            const int m_loc = (p >= 2) ? (gid + 8) : gid;
                            float sum = 0.0f;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) sum += red4[w][lane][p];
                            const int r = r_base + r_loc;
                            g_bf_down_partials[((int64_t)r * BF_DOWN_PARTIALS_PER_ROW + partial_slot) * BF_TOTAL_M + j_base + m_loc] = sum;
                        }
                    }
                } else {
                    __syncthreads();
                    float (*red)[32] = reinterpret_cast<float (*)[32]>(sh.dn.s_i8);
                    const float vals[4] = {acc0, acc1, acc2, acc3};
                    const int m_idx[4] = {gid, gid, gid + 8, gid + 8};
                    const int r_idx[4] = {r_loc0, r_loc1, r_loc0, r_loc1};
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        red[warp][lane] = vals[p];
                        __syncthreads();
                        if (warp == 0 && r_idx[p] < chunk_rows) {
                            float sum = 0.0f;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) sum += red[w][lane];
                            const int r = r_base + r_idx[p];
                            g_bf_down_partials[((int64_t)r * BF_DOWN_PARTIALS_PER_ROW + partial_slot) * BF_TOTAL_M + j_base + m_idx[p]] = sum;
                        }
                        __syncthreads();
                    }
                }
            }
        }

        __syncthreads();
        if (tid == 0) {
            bf_atom_add_release_gpu(&g_bf_cnt[4].v, 1u);
        }
        return;
    }

    // =========================================================================
    // Up CTAs: bid = 0..79 (each owns 32 hidden cols = 2 d_tiles across 4 streams)
    // =========================================================================

    // Phase 1 on bid = 0..4*rows-1: run BEFORE up_i8 preload so Down/Inject CTAs
    // are unblocked immediately; non-producer Up CTAs preload up_i8 at t=0.
    if (bid < BF_HC * rows) {
        es_internal::es_pdl_wait();
        const int r = bid >> 2;
        const int h = bid & 3;
        const int64_t rh_off = ((int64_t)r * BF_HC + h) * BF_H_DIM;
        float* s_ptr = streams_f32 + rh_off;
        const half* sub_ptr = sublayer_out_f16 + (int64_t)r * BF_H_DIM;
        const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + (int64_t)h * BF_H_DIM) : nullptr;
        half* dst_f16 = g_bf_norm_s_f16 + rh_off;
        int4* dst_i8_u4 = reinterpret_cast<int4*>(g_bf_norm_s_i8 + rh_off);
        half* dst_sc = g_bf_norm_s_sc + ((int64_t)r * BF_HC + h) * BF_G_PER_H;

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
        const float total_sq = gr_block_sum(sq, sh.up.warps, 8);
        const float rmr = rsqrtf(total_sq * (1.0f / (float)BF_H_DIM) + rms_eps);

        uint4 s8_saved[2];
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
            bf_quant128_halfwarp(v, valid_g, hlane, g_local, dst_i8_u4, dst_sc);
        }
        // Unblock all 160 Down CTAs immediately BEFORE running inject dot products.
        __syncthreads();
        if (tid == 0) {
            bf_atom_add_release_gpu(&g_bf_cnt[h].v, 1u);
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
                if (lane == 0) sh.up.warps[o * 8 + warp] = ws;
            }
            __syncthreads();
            if (tid == 0) {
                float s4[4];
                #pragma unroll
                for (int o = 0; o < BF_HC; ++o) {
                    float sum_o = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) sum_o += sh.up.warps[o * 8 + w];
                    s4[o] = sum_o;
                }
                *reinterpret_cast<float4*>(&g_bf_inj_partials[(r * BF_HC + h) * BF_HC]) =
                    make_float4(s4[0], s4[1], s4[2], s4[3]);
                bf_atom_add_release_gpu(&g_bf_cnt[5].v, 1u);
            }
        }
        // Now issue non-blocking cp.async for up_i8 while Down CTAs run.
        const int4* u16_base = reinterpret_cast<const int4*>(up_i8);
        constexpr int UP_DT = (UP_CTAS == 160) ? 1 : 2;
        #pragma unroll
        for (int uh = 0; uh < BF_HC; ++uh) {
            const int4* src_h = u16_base + (((int64_t)uh * BF_HD16 + bid * UP_DT) * BF_LR16) * 16;
            int4* dst_h = sh.up.up_i8 + uh * (UP_DT * BF_LR16 * 16);
            for (int idx = tid; idx < UP_DT * BF_LR16 * 16; idx += 256) {
                bf_cp_async_16(dst_h + idx, src_h + idx);
            }
        }
        bf_cp_commit();
    } else {
        const int4* u16_base = reinterpret_cast<const int4*>(up_i8);
        constexpr int UP_DT = (UP_CTAS == 160) ? 1 : 2;
        #pragma unroll
        for (int uh = 0; uh < BF_HC; ++uh) {
            const int4* src_h = u16_base + (((int64_t)uh * BF_HD16 + bid * UP_DT) * BF_LR16) * 16;
            int4* dst_h = sh.up.up_i8 + uh * (UP_DT * BF_LR16 * 16);
            for (int idx = tid; idx < UP_DT * BF_LR16 * 16; idx += 256) {
                bf_cp_async_16(dst_h + idx, src_h + idx);
            }
        }
        bf_cp_commit();
        es_internal::es_pdl_wait();
    }

    // Wait for all 160 Down CTAs to publish g_bf_down_partials, then complete up_i8 cp.async.
    if (tid == 0) {
        while (bf_ld_acquire_u32(&g_bf_cnt[4].v) < 160u) { bf_spin_backoff(); }
    }
    bf_cp_wait_all();
    __syncthreads();

    // Phase 2 + Phase 3 Up + coalesced mixed_f16 write.
    if constexpr (R_MODE == 1) {
        float tv[2] = {0.0f, 0.0f};
        float local_max = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i = tid + (it << 8);
            if (i < BF_LR) {
                const float dot = bf_ldcg_f32(&g_bf_down_partials[0 * BF_TOTAL_M + i])
                                + bf_ldcg_f32(&g_bf_down_partials[1 * BF_TOTAL_M + i])
                                + bf_ldcg_f32(&g_bf_down_partials[2 * BF_TOTAL_M + i])
                                + bf_ldcg_f32(&g_bf_down_partials[3 * BF_TOTAL_M + i])
                                + bf_ldcg_f32(&g_bf_down_partials[4 * BF_TOTAL_M + i])
                                + bf_ldcg_f32(&g_bf_down_partials[5 * BF_TOTAL_M + i])
                                + bf_ldcg_f32(&g_bf_down_partials[6 * BF_TOTAL_M + i])
                                + bf_ldcg_f32(&g_bf_down_partials[7 * BF_TOTAL_M + i]);
                const float scaled = dot * 0.25f;
                const float t_val = scaled * bf_fast_sigmoid(scaled);
                tv[it] = t_val;
                local_max = fmaxf(local_max, fabsf(t_val));
                if (bid == 0 && t_out) t_out[i] = t_val;
            }
        }
        local_max = gr_warp_max(local_max);
        if (lane == 0) sh.up.warps[warp] = local_max;
        __syncthreads();
        float block_max = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) block_max = fmaxf(block_max, sh.up.warps[w]);
        const float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
        const float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
        if (tid == 0) sh.up.t_sc[0] = t_sc;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i = tid + (it << 8);
            if (i < BF_LR) sh.up.t_i8[0][i] = bf_quant1_i8(tv[it], inv_t_sc);
        }
        __syncthreads();

        const int h = warp >> 1;
        const int dt_or_kh = warp & 1;
        const int d_local = lane & 15;
        const int k_grp = lane >> 4;
        const int4* t16 = reinterpret_cast<const int4*>(sh.up.t_i8[0]);
        if constexpr (UP_CTAS == 160) {
            const int kh = dt_or_kh;
            const int4* tile = sh.up.up_i8 + h * (BF_LR16 * 16);
            int idot = 0;
            #pragma unroll
            for (int kt = kh * 10; kt < kh * 10 + 10; kt += 2) {
                idot = bf_dp4a_i4(t16[kt + k_grp], tile[(kt + k_grp) * 16 + d_local], idot);
            }
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 16);
            if (k_grp == 0) {
                sh.up.mix[kh][h][d_local] = (float)idot;
            }
            __syncthreads();
            if (kh == 0 && k_grp == 0) {
                const int d = (bid << 4) + d_local;
                const int64_t row_idx = (int64_t)h * BF_H_DIM + d;
                const float usc = __half2float(bf_ldg_half(up_sc + row_idx));
                const float idot_tot = sh.up.mix[0][h][d_local] + sh.up.mix[1][h][d_local];
                const float gate = bf_fast_sigmoid(idot_tot * (usc * sh.up.t_sc[0]));
                const float normed = __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[row_idx]));
                sh.up.mix[0][h][d_local] = gate * normed;
            }
            __syncthreads();
            if (tid < 16) {
                const float s = (sh.up.mix[0][0][tid] + sh.up.mix[0][1][tid]
                               + sh.up.mix[0][2][tid] + sh.up.mix[0][3][tid]) * 0.25f;
                mixed_f16[(bid << 4) + tid] = __float2half_rn(s);
            }
        } else {
            const int dt = dt_or_kh;
            const int4* tile = sh.up.up_i8 + (h * 2 + dt) * (BF_LR16 * 16);
            int idot = 0;
            #pragma unroll
            for (int kt = 0; kt < BF_LR16; kt += 2) {
                idot = bf_dp4a_i4(t16[kt + k_grp], tile[(kt + k_grp) * 16 + d_local], idot);
            }
            idot += __shfl_xor_sync(0xFFFFFFFFu, idot, 16);
            if (k_grp == 0) {
                const int col = (dt << 4) + d_local;
                const int d = (bid << 5) + col;
                const int64_t row_idx = (int64_t)h * BF_H_DIM + d;
                const float usc = __half2float(bf_ldg_half(up_sc + row_idx));
                const float gate = bf_fast_sigmoid((float)idot * (usc * sh.up.t_sc[0]));
                const float normed = __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[row_idx]));
                sh.up.mix[0][h][col] = gate * normed;
            }
            __syncthreads();

            if (tid < 32) {
                const float s = (sh.up.mix[0][0][tid] + sh.up.mix[0][1][tid]
                               + sh.up.mix[0][2][tid] + sh.up.mix[0][3][tid]) * 0.25f;
                mixed_f16[(bid << 5) + tid] = __float2half_rn(s);
            }
        }
    } else {
        constexpr int NUM_CHUNKS = (R_MODE == 16) ? 2 : 1;
        const int h = warp >> 1;
        const int dt = warp & 1;
        const int gid = lane >> 2;
        const int tid_g = lane & 3;
        const int r_loc0 = tid_g * 2;
        const int r_loc1 = tid_g * 2 + 1;
        const int4* tile = (UP_CTAS == 160)
            ? (sh.up.up_i8 + h * (BF_LR16 * 16))
            : (sh.up.up_i8 + (h * 2 + dt) * (BF_LR16 * 16));

        const int col0 = (UP_CTAS == 160) ? gid : ((dt << 4) + gid);
        const int col1 = col0 + 8;
        const int64_t row_idx0 = (UP_CTAS == 160)
            ? ((int64_t)h * BF_H_DIM + (bid << 4) + col0)
            : ((int64_t)h * BF_H_DIM + (bid << 5) + col0);
        const int64_t row_idx1 = row_idx0 + 8;
        const float usc0 = __half2float(bf_ldg_half(up_sc + row_idx0));
        const float usc1 = __half2float(bf_ldg_half(up_sc + row_idx1));

        // Deduplicated down_partials -> SiLU -> t_i8 quantization across bid < rows
        // (avoids 160x redundant L2 reads of g_bf_down_partials for both R_MODE==8 and R_MODE==16).
        {
            if (bid < rows) {
                const int r = bid;
                const int64_t r_off = (int64_t)r * BF_DOWN_PARTIALS_PER_ROW * BF_TOTAL_M;
                float tv[2] = {0.0f, 0.0f};
                float local_max = 0.0f;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int i = tid + (it << 8);
                    if (i < BF_LR) {
                        const float dot = bf_ldcg_f32(&g_bf_down_partials[r_off + 0 * BF_TOTAL_M + i])
                                        + bf_ldcg_f32(&g_bf_down_partials[r_off + 1 * BF_TOTAL_M + i])
                                        + bf_ldcg_f32(&g_bf_down_partials[r_off + 2 * BF_TOTAL_M + i])
                                        + bf_ldcg_f32(&g_bf_down_partials[r_off + 3 * BF_TOTAL_M + i])
                                        + bf_ldcg_f32(&g_bf_down_partials[r_off + 4 * BF_TOTAL_M + i])
                                        + bf_ldcg_f32(&g_bf_down_partials[r_off + 5 * BF_TOTAL_M + i])
                                        + bf_ldcg_f32(&g_bf_down_partials[r_off + 6 * BF_TOTAL_M + i])
                                        + bf_ldcg_f32(&g_bf_down_partials[r_off + 7 * BF_TOTAL_M + i]);
                        const float scaled = dot * 0.25f;
                        const float t_val = scaled * bf_fast_sigmoid(scaled);
                        tv[it] = t_val;
                        local_max = fmaxf(local_max, fabsf(t_val));
                        if (t_out) t_out[(int64_t)r * BF_LR + i] = t_val;
                    }
                }
                local_max = gr_warp_max(local_max);
                if (lane == 0) sh.up.warps[warp] = local_max;
                __syncthreads();
                float block_max = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) block_max = fmaxf(block_max, sh.up.warps[w]);
                const float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
                const float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
                if (tid == 0) g_bf_t_sc[r] = t_sc;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int i = tid + (it << 8);
                    if (i < BF_LR) g_bf_t_i8[r][i] = bf_quant1_i8(tv[it], inv_t_sc);
                }
                __threadfence();
                __syncthreads();
                if (tid == 0) {
                    bf_atom_add_release_gpu(&g_bf_cnt[7].v, 1u);
                }
            }
            if (tid == 0) {
                const unsigned int target = (unsigned int)rows;
                while (bf_ld_acquire_u32(&g_bf_cnt[7].v) < target) { bf_spin_backoff(); }
            }
            __syncthreads();
            __threadfence();
        }

        #pragma unroll
        for (int chunk = 0; chunk < NUM_CHUNKS; ++chunk) {
            const int r_base = chunk * 8;
            const int chunk_rows = min(8, rows - r_base);
            if (chunk_rows <= 0) break;

            // Load pre-quantized t_i8 and t_sc for this 8-row chunk from L2 scratch into SMEM.
            {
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
                }
                bf_cp_wait_all();
                __syncthreads();
            }

            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            if constexpr (UP_CTAS == 160) {
                const int kh = dt;
                #pragma unroll
                for (int ks = kh * 5; ks < kh * 5 + 5; ++ks) {
                    const int kt0 = ks * 2;
                    const int kt1 = kt0 + 1;
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&tile[kt0 * 16 + gid])[tid_g];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&tile[kt0 * 16 + gid + 8])[tid_g];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&tile[kt1 * 16 + gid])[tid_g];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&tile[kt1 * 16 + gid + 8])[tid_g];
                    const uint32_t b0 = (gid < chunk_rows)
                        ? *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[gid][ks * 32 + tid_g * 4]) : 0u;
                    const uint32_t b1 = (gid < chunk_rows)
                        ? *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[gid][ks * 32 + 16 + tid_g * 4]) : 0u;
                    bf_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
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
                        const float tot0 = sh.up.mix[r_loc0][h][col0] + sh.up.mix[r_loc0][h][16 + col0];
                        const float tot2 = sh.up.mix[r_loc0][h][col1] + sh.up.mix[r_loc0][h][16 + col1];
                        sh.up.mix[r_loc0][h][col0] = bf_fast_sigmoid(tot0 * (usc0 * tsc0))
                            * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r0 * BF_K_DIM + row_idx0]));
                        sh.up.mix[r_loc0][h][col1] = bf_fast_sigmoid(tot2 * (usc1 * tsc0))
                            * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r0 * BF_K_DIM + row_idx1]));
                    }
                    if (r_loc1 < chunk_rows) {
                        const int r1 = r_base + r_loc1;
                        const float tsc1 = sh.up.t_sc[r_loc1];
                        const float tot1 = sh.up.mix[r_loc1][h][col0] + sh.up.mix[r_loc1][h][16 + col0];
                        const float tot3 = sh.up.mix[r_loc1][h][col1] + sh.up.mix[r_loc1][h][16 + col1];
                        sh.up.mix[r_loc1][h][col0] = bf_fast_sigmoid(tot1 * (usc0 * tsc1))
                            * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r1 * BF_K_DIM + row_idx0]));
                        sh.up.mix[r_loc1][h][col1] = bf_fast_sigmoid(tot3 * (usc1 * tsc1))
                            * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r1 * BF_K_DIM + row_idx1]));
                    }
                }
                __syncthreads();
                if (tid < chunk_rows * 2) {
                    const int rl = tid >> 1;
                    const int col0 = (tid & 1) << 3;
                    float sv[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int c = col0 + k;
                        sv[k] = (sh.up.mix[rl][0][c] + sh.up.mix[rl][1][c]
                               + sh.up.mix[rl][2][c] + sh.up.mix[rl][3][c]) * 0.25f;
                    }
                    uint4 out8;
                    half2* hp = reinterpret_cast<half2*>(&out8);
                    hp[0] = __floats2half2_rn(sv[0], sv[1]);
                    hp[1] = __floats2half2_rn(sv[2], sv[3]);
                    hp[2] = __floats2half2_rn(sv[4], sv[5]);
                    hp[3] = __floats2half2_rn(sv[6], sv[7]);
                    reinterpret_cast<uint4*>(mixed_f16 + (int64_t)(r_base + rl) * BF_H_DIM + (bid << 4) + col0)[0] = out8;
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < (BF_LR / 32); ++ks) {
                    const int kt0 = ks * 2;
                    const int kt1 = kt0 + 1;
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&tile[kt0 * 16 + gid])[tid_g];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&tile[kt0 * 16 + gid + 8])[tid_g];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&tile[kt1 * 16 + gid])[tid_g];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&tile[kt1 * 16 + gid + 8])[tid_g];
                    const uint32_t b0 = (gid < chunk_rows)
                        ? *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[gid][ks * 32 + tid_g * 4]) : 0u;
                    const uint32_t b1 = (gid < chunk_rows)
                        ? *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[gid][ks * 32 + 16 + tid_g * 4]) : 0u;
                    bf_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
                }
                if (r_loc0 < chunk_rows) {
                    const int r0 = r_base + r_loc0;
                    const float tsc0 = sh.up.t_sc[r_loc0];
                    sh.up.mix[r_loc0][h][col0] = bf_fast_sigmoid((float)d0 * (usc0 * tsc0))
                        * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r0 * BF_K_DIM + row_idx0]));
                    sh.up.mix[r_loc0][h][col1] = bf_fast_sigmoid((float)d2 * (usc1 * tsc0))
                        * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r0 * BF_K_DIM + row_idx1]));
                }
                if (r_loc1 < chunk_rows) {
                    const int r1 = r_base + r_loc1;
                    const float tsc1 = sh.up.t_sc[r_loc1];
                    sh.up.mix[r_loc1][h][col0] = bf_fast_sigmoid((float)d1 * (usc0 * tsc1))
                        * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r1 * BF_K_DIM + row_idx0]));
                    sh.up.mix[r_loc1][h][col1] = bf_fast_sigmoid((float)d3 * (usc1 * tsc1))
                        * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r1 * BF_K_DIM + row_idx1]));
                }
                __syncthreads();

                // Flush this 8-row chunk to mixed_f16 via coalesced 128-bit uint4 stores.
                if (tid < chunk_rows * 4) {
                    const int rl = tid >> 2;
                    const int col0 = (tid & 3) << 3;
                    float sv[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int c = col0 + k;
                        sv[k] = (sh.up.mix[rl][0][c] + sh.up.mix[rl][1][c]
                               + sh.up.mix[rl][2][c] + sh.up.mix[rl][3][c]) * 0.25f;
                    }
                    uint4 out8;
                    half2* hp = reinterpret_cast<half2*>(&out8);
                    hp[0] = __floats2half2_rn(sv[0], sv[1]);
                    hp[1] = __floats2half2_rn(sv[2], sv[3]);
                    hp[2] = __floats2half2_rn(sv[4], sv[5]);
                    hp[3] = __floats2half2_rn(sv[6], sv[7]);
                    reinterpret_cast<uint4*>(mixed_f16 + (int64_t)(r_base + rl) * BF_H_DIM + (bid << 5) + col0)[0] = out8;
                }
            }
            if constexpr (NUM_CHUNKS > 1) {
                if (chunk + 1 < NUM_CHUNKS) __syncthreads();
            }
        }
    }

    // bid == 0 publishes post_out from Phase-1 g_bf_inj_partials (wait on g_bf_cnt[5]).
    if (bid == 0 && do_post && post_out != nullptr) {
        if (tid == 0) {
            const unsigned int target = (unsigned int)(BF_HC * rows);
            while (bf_ld_acquire_u32(&g_bf_cnt[5].v) < target) { bf_spin_backoff(); }
        }
        __syncthreads();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
        __threadfence();
#endif
        if (tid < rows * BF_HC) {
            const int r = tid >> 2;
            const int o = tid & 3;
            const float dot = bf_ldcg_f32(&g_bf_inj_partials[(r * BF_HC + 0) * BF_HC + o])
                            + bf_ldcg_f32(&g_bf_inj_partials[(r * BF_HC + 1) * BF_HC + o])
                            + bf_ldcg_f32(&g_bf_inj_partials[(r * BF_HC + 2) * BF_HC + o])
                            + bf_ldcg_f32(&g_bf_inj_partials[(r * BF_HC + 3) * BF_HC + o]);
            post_out[r * BF_HC + o] = 2.0f * bf_fast_sigmoid(dot * 0.25f);
        }
    }
    __syncthreads();

    // Last Up CTA resets g_bf_cnt[0..7] = 0 cleanly before es_pdl_trigger().
    if (tid == 0) {
        if (bf_atom_add_acq_rel_gpu(&g_bf_cnt[6].v, 1u) + 1u == (unsigned int)UP_CTAS) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) bf_st_release_gpu(&g_bf_cnt[c].v, 0u);
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

int bf_cached_sm_count() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v >= 0) return v;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
    cached.store(sm, std::memory_order_relaxed);
    return sm;
}

template <int R_MODE, int UP_CTAS = 80>
bool bf_ensure_smem_attr() {
    static std::atomic<int> done{0};
    if (done.load(std::memory_order_acquire) == 1) return true;
    cudaError_t err = cudaFuncSetAttribute(
        gr_readout_batch_fast_int8_kernel<R_MODE, UP_CTAS>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)bf_smem_bytes<UP_CTAS>());
    if (err != cudaSuccess) return false;
    err = cudaFuncSetAttribute(
        gr_readout_batch_fast_int8_kernel<R_MODE, UP_CTAS>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
    if (err != cudaSuccess) return false;
    done.store(1, std::memory_order_release);
    return true;
}

}  // namespace

extern "C" {

es_status_t es_gr_apply_down_up_int8_f16inj_batch_fast_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8,
    const void* down_sc,
    const int8_t* up_i8,
    const void* up_sc,
    const void* inject_f16,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 || !down_i8 || !down_sc ||
        !up_i8 || !up_sc || !mixed_f16 || hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    const bool fast_ok =
        (bf_cached_sm_count() >= 120) &&
        (rows >= 1 && rows <= BF_MAX_ROWS) &&
        (rows >= 2 || bf_cached_sm_count() >= 164) &&
        (hidden_dim == BF_H_DIM) &&
        (hc_mult == BF_HC) &&
        (lowrank == BF_LR);

    if (!fast_ok) {
        return es_gr_apply_down_up_int8_f16inj_f32(
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i8, down_sc, up_i8, up_sc, inject_f16,
            rms_eps, post_out, mixed_f16, dots_f32,
            rows, hidden_dim, hc_mult, lowrank, stream);
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int32_t do_post = (inject_f16 != nullptr && post_out != nullptr) ? 1 : 0;
    const bool use_up160 = false;
    cudaError_t err = cudaErrorInvalidValue;

    auto launch_rmode = [&](auto rmode_tag) -> cudaError_t {
        constexpr int RM = decltype(rmode_tag)::value;
        int sm_count = bf_cached_sm_count();
        int bpsm = 0;
        BfInt8Scratch* scratch = get_bf_int8_scratch(cu_stream);
        if (!scratch) return cudaErrorMemoryAllocation;
        if (use_up160) {
            if (!bf_ensure_smem_attr<RM, 160>()) return cudaErrorNotSupported;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &bpsm, gr_readout_batch_fast_int8_kernel<RM, 160>, 256, bf_smem_bytes<160>()) != cudaSuccess ||
                bpsm <= 0 || (int64_t)bpsm * (int64_t)sm_count < 320) {
                (void)cudaGetLastError();
                return cudaErrorNotSupported;
            }
            return launch_kernel_pdl(
                gr_readout_batch_fast_int8_kernel<RM, 160>,
                dim3(320u), dim3(256u), bf_smem_bytes<160>(), cu_stream,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
                down_i8, (const half*)down_sc, up_i8, (const half*)up_sc, (const half*)inject_f16,
                rms_eps, post_out, (float*)dots_f32, (half*)mixed_f16, rows, do_post, scratch);
        }
        if (!bf_ensure_smem_attr<RM, 80>()) return cudaErrorNotSupported;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &bpsm, gr_readout_batch_fast_int8_kernel<RM, 80>, 256, bf_smem_bytes<80>()) != cudaSuccess ||
            bpsm <= 0 || (int64_t)bpsm * (int64_t)sm_count < (int64_t)BF_GRID_CTAS) {
            (void)cudaGetLastError();
            return cudaErrorNotSupported;
        }
        return launch_kernel_pdl(
            gr_readout_batch_fast_int8_kernel<RM, 80>,
            dim3(BF_GRID_CTAS), dim3(256u), bf_smem_bytes<80>(), cu_stream,
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
            down_i8, (const half*)down_sc, up_i8, (const half*)up_sc, (const half*)inject_f16,
            rms_eps, post_out, (float*)dots_f32, (half*)mixed_f16, rows, do_post, scratch);
    };

    if (false && rows >= 2 && rows <= 8 && bf_cached_sm_count() >= 164) {
        err = launch_bf_reg480_int8(
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
            down_i8, (const half*)down_sc, up_i8, (const half*)up_sc, (const half*)inject_f16,
            rms_eps, post_out, (float*)dots_f32, (half*)mixed_f16, rows, do_post, cu_stream);
    } else if (rows == 1) {
        err = launch_rmode(std::integral_constant<int, 1>{});
    } else if (rows <= 8) {
        err = launch_rmode(std::integral_constant<int, 8>{});
    } else {
        err = launch_rmode(std::integral_constant<int, 16>{});
    }
    if (err == cudaErrorNotSupported) {
        return es_gr_apply_down_up_int8_f16inj_f32(
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i8, down_sc, up_i8, up_sc, inject_f16,
            rms_eps, post_out, mixed_f16, dots_f32,
            rows, hidden_dim, hc_mult, lowrank, stream);
    }

    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
    float* streams_f32,
    const void* sublayer_out_f16,
    const float* prev_post_f32,
    const void* next_hc_norm_w,
    const uint8_t* down_i4,
    const void* down_sc,
    const uint8_t* up_i4,
    const void* up_sc,
    const void* inject_f16,
    float rms_eps,
    float* post_out,
    void* mixed_f16,
    void* dots_f32,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 || !down_i4 || !down_sc ||
        !up_i4 || !up_sc || !mixed_f16 || hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    if (rows > BF_MAX_ROWS || hidden_dim != BF_H_DIM || hc_mult != BF_HC || lowrank != BF_LR) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int32_t do_post = (inject_f16 != nullptr && post_out != nullptr) ? 1 : 0;

    if (bf_cached_sm_count() >= 128) {
        // launch_bf_int4_batch_fast verifies cudaOccupancyMaxActiveBlocksPerMultiprocessor >= 320
        // before launching the 320-CTA spin-wait kernel and falls back to phased PDL otherwise.
        cudaError_t err = launch_bf_int4_batch_fast(
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
            down_i4, (const half*)down_sc, up_i4, (const half*)up_sc, (const half*)inject_f16,
            rms_eps, post_out, (float*)dots_f32, (half*)mixed_f16, rows, do_post, cu_stream);
        return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    cudaError_t err = launch_bf_int4_pdl_phases(
        streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
        down_i4, (const half*)down_sc, up_i4, (const half*)up_sc, (const half*)inject_f16,
        rms_eps, post_out, (float*)dots_f32, (half*)mixed_f16, rows, do_post, cu_stream);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
