#include "gr_mix_batch_fast_common.cuh"

using namespace gr_bf_internal;

namespace {

struct BfReg480Scratch {
    CntLine cnt[8];
    alignas(16) half norm_s_f16[BF_MAX_ROWS * BF_K_DIM];
    alignas(16) int8_t norm_s_i8[BF_MAX_ROWS * BF_K_DIM];
    alignas(16) half norm_s_sc[BF_MAX_ROWS * BF_NUM_GROUPS];
    alignas(16) float down_partials[BF_MAX_ROWS * 16 * BF_TOTAL_M];
    alignas(128) int8_t t_i8[BF_MAX_ROWS][BF_LR];
    alignas(128) float t_sc[BF_MAX_ROWS];
    alignas(16) float inj_partials[BF_MAX_ROWS * BF_HC * BF_HC];
};

static BfReg480Scratch* get_bf_reg480_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<BfReg480Scratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}


union Reg480SharedMem {
    struct {
        alignas(16) int8_t s_i8[8][640 + 16];             // 5248 B (+16 B pad/row)
        float w_sc[16][5];                                // 320 B
        float s_sc[8][5];                                 // 160 B
        float red4[8][32][4];                             // 4096 B
    } dn;                                                 // Total: 9824 B
    struct {
        alignas(16) int8_t t_i8[8][BF_LR + 16];           // 2688 B (+16 B pad/row)
        float t_sc[8];                                    // 32 B
        float mix[8][BF_HC][32];                          // 4096 B
        float warps[32];                                  // 128 B
    } up;                                                 // Total: 6848 B
};

constexpr size_t BF_REG480_SMEM_BYTES = ((sizeof(Reg480SharedMem) + 255u) & ~255u);
static_assert(BF_REG480_SMEM_BYTES <= 10240, "Reg480SharedMem must fit <= 10 KB for 3+ CTAs/SM");

// Register-resident zero-weight-SMEM 480-CTA kernel (160 Up + 320 Down) for rows 2..8 on >=164-SM GPUs.
// Down CTAs preload 12 u32 weight regs at t=0; Up CTAs preload 20 u32 weight regs at t=0.
__global__ __launch_bounds__(256, 3) void gr_readout_reg480_int8_kernel(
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
    BfReg480Scratch* __restrict__ scratch)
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
    Reg480SharedMem& sh = *reinterpret_cast<Reg480SharedMem*>(smem_raw);

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int r_loc0 = tid_g * 2;
    const int r_loc1 = tid_g * 2 + 1;

    // =========================================================================
    // Down CTAs: bid = 160..479 (nb = 0..19, h = 0..3, ks = 0..3 -> 320 CTAs)
    // =========================================================================
    if (bid >= 160) {
        const int down_bid = bid - 160;
        const int nb = down_bid >> 4;
        const int h = (down_bid >> 2) & 3;
        const int ks = down_bid & 3;
        const int j_base = nb * 16;
        const int k_off = ks * 640;
        const int g_start = h * 20 + ks * 5;

        const int w_ks_start = (warp < 4) ? (warp * 3) : (12 + (warp - 4) * 2);
        const int w_ks_cnt = (warp < 4) ? 3 : 2;

        // Preload down_i8 directly into 12 u32 registers + w_sc into SMEM at t=0.
        // 8B uint2 loads give 100% 32B L2-sector efficiency per row (tid_g=0..3 covers [0..31]).
        uint32_t w_a0[3], w_a1[3], w_a2[3], w_a3[3];
        const int8_t* w_row0 = down_i8 + (int64_t)(j_base + gid) * BF_K_DIM + (int64_t)h * BF_H_DIM + k_off;
        const int8_t* w_row1 = down_i8 + (int64_t)(j_base + gid + 8) * BF_K_DIM + (int64_t)h * BF_H_DIM + k_off;
        const int src0 = (gid << 2) | (tid_g >> 1);
        const int src2 = (gid << 2) | 2 | (tid_g >> 1);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < w_ks_cnt) {
                const int k_base = (w_ks_start + s) * 32 + tid_g * 8;
                const uint2 p0 = __ldcs(reinterpret_cast<const uint2*>(w_row0 + k_base));
                const uint2 p1 = __ldcs(reinterpret_cast<const uint2*>(w_row1 + k_base));
                const uint32_t x0 = __shfl_sync(0xffffffffu, p0.x, src0);
                const uint32_t y0 = __shfl_sync(0xffffffffu, p0.y, src0);
                const uint32_t x2 = __shfl_sync(0xffffffffu, p0.x, src2);
                const uint32_t y2 = __shfl_sync(0xffffffffu, p0.y, src2);
                w_a0[s] = (tid_g & 1) ? y0 : x0;
                w_a2[s] = (tid_g & 1) ? y2 : x2;
                const uint32_t x1 = __shfl_sync(0xffffffffu, p1.x, src0);
                const uint32_t y1 = __shfl_sync(0xffffffffu, p1.y, src0);
                const uint32_t x3 = __shfl_sync(0xffffffffu, p1.x, src2);
                const uint32_t y3 = __shfl_sync(0xffffffffu, p1.y, src2);
                w_a1[s] = (tid_g & 1) ? y1 : x1;
                w_a3[s] = (tid_g & 1) ? y3 : x3;
            }
        }
        if (tid < 80) {
            const int m = tid / 5;
            const int gl = tid - m * 5;
            sh.dn.w_sc[m][gl] = __half2float(bf_ldg_half(
                down_sc + (int64_t)(j_base + m) * BF_NUM_GROUPS + g_start + gl));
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

        // Stage rows of K-quarter norm_s_i8 (40 int4s/row) and norm_s_sc (5 half/row) into SMEM.
        for (int idx = tid; idx < rows * 40; idx += 256) {
            const int rl = idx / 40;
            const int k16 = idx - rl * 40;
            const int4* src = reinterpret_cast<const int4*>(
                g_bf_norm_s_i8 + ((int64_t)rl * BF_HC + h) * BF_H_DIM + k_off);
            bf_cp_async_16(reinterpret_cast<int4*>(sh.dn.s_i8[rl]) + k16, src + k16);
        }
        bf_cp_commit();
        if (tid < rows * 5) {
            const int rl = tid / 5;
            const int gl = tid - rl * 5;
            sh.dn.s_sc[rl][gl] = __half2float(
                bf_ldcg_f16(&g_bf_norm_s_sc[(int64_t)rl * BF_NUM_GROUPS + g_start + gl]));
        }
        bf_cp_wait_all();
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int cur_gl = w_ks_start >> 2;
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        auto flush_grp = [&](int gl) {
            const float wsc0 = sh.dn.w_sc[gid][gl];
            const float wsc1 = sh.dn.w_sc[gid + 8][gl];
            const float ssc0 = (r_loc0 < rows) ? sh.dn.s_sc[r_loc0][gl] : 0.0f;
            const float ssc1 = (r_loc1 < rows) ? sh.dn.s_sc[r_loc1][gl] : 0.0f;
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
        for (int s = 0; s < 3; ++s) {
            if (s < w_ks_cnt) {
                const int k_idx = w_ks_start + s;
                const int gl = k_idx >> 2;
                if (gl != cur_gl) {
                    flush_grp(cur_gl);
                    cur_gl = gl;
                }
                const int k0 = k_idx * 32 + tid_g * 4;
                const int k1 = k0 + 16;
                const uint32_t b0 = (gid < rows)
                    ? *reinterpret_cast<const uint32_t*>(&sh.dn.s_i8[gid][k0]) : 0u;
                const uint32_t b1 = (gid < rows)
                    ? *reinterpret_cast<const uint32_t*>(&sh.dn.s_i8[gid][k1]) : 0u;
                bf_mma_m16n8k32_s8(d0, d1, d2, d3, w_a0[s], w_a1[s], w_a2[s], w_a3[s], b0, b1, d0, d1, d2, d3);
            }
        }
        flush_grp(cur_gl);

        sh.dn.red4[warp][lane][0] = acc0;
        sh.dn.red4[warp][lane][1] = acc1;
        sh.dn.red4[warp][lane][2] = acc2;
        sh.dn.red4[warp][lane][3] = acc3;
        __syncthreads();
        if (warp < 4) {
            const int p = warp;
            const int r_loc = (p & 1) ? r_loc1 : r_loc0;
            if (r_loc < rows) {
                const int m_loc = (p >= 2) ? (gid + 8) : gid;
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) sum += sh.dn.red4[w][lane][p];
                const int partial_slot = (h << 2) | ks;
                g_bf_down_partials[((int64_t)r_loc * 16 + partial_slot) * BF_TOTAL_M + j_base + m_loc] = sum;
            }
        }

        __syncthreads();
        if (tid == 0) {
            bf_atom_add_release_gpu(&g_bf_cnt[4].v, 1u);
        }
        return;
    }

    // =========================================================================
    // Up CTAs: bid = 0..159 (1 d_tile = 16 hidden cols across 4 streams)
    // =========================================================================
    const int uh = warp >> 1;
    const int kh = warp & 1;
    const int4* tile_gmem = reinterpret_cast<const int4*>(up_i8)
        + (((int64_t)uh * BF_HD16 + bid) * BF_LR16) * 16;
    const int64_t row_idx0 = (int64_t)uh * BF_H_DIM + (bid << 4) + gid;
    const int64_t row_idx1 = row_idx0 + 8;
    const float usc0 = __half2float(bf_ldg_half(up_sc + row_idx0));
    const float usc1 = __half2float(bf_ldg_half(up_sc + row_idx1));
    uint32_t u_a0[5], u_a1[5], u_a2[5], u_a3[5];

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
        #pragma unroll
        for (int s = 0; s < 5; ++s) {
            const int kt0 = (kh * 5 + s) * 2;
            const int kt1 = kt0 + 1;
            u_a0[s] = __ldcs(reinterpret_cast<const uint32_t*>(&tile_gmem[kt0 * 16 + gid]) + tid_g);
            u_a1[s] = __ldcs(reinterpret_cast<const uint32_t*>(&tile_gmem[kt0 * 16 + gid + 8]) + tid_g);
            u_a2[s] = __ldcs(reinterpret_cast<const uint32_t*>(&tile_gmem[kt1 * 16 + gid]) + tid_g);
            u_a3[s] = __ldcs(reinterpret_cast<const uint32_t*>(&tile_gmem[kt1 * 16 + gid + 8]) + tid_g);
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 5; ++s) {
            const int kt0 = (kh * 5 + s) * 2;
            const int kt1 = kt0 + 1;
            u_a0[s] = __ldcs(reinterpret_cast<const uint32_t*>(&tile_gmem[kt0 * 16 + gid]) + tid_g);
            u_a1[s] = __ldcs(reinterpret_cast<const uint32_t*>(&tile_gmem[kt0 * 16 + gid + 8]) + tid_g);
            u_a2[s] = __ldcs(reinterpret_cast<const uint32_t*>(&tile_gmem[kt1 * 16 + gid]) + tid_g);
            u_a3[s] = __ldcs(reinterpret_cast<const uint32_t*>(&tile_gmem[kt1 * 16 + gid + 8]) + tid_g);
        }
        es_internal::es_pdl_wait();
    }

    if (tid == 0) {
        while (bf_ld_acquire_u32(&g_bf_cnt[4].v) < 320u) { bf_spin_backoff(); }
    }
    __syncthreads();

    if (rows == 1) {
        float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float local_max = 0.0f;
        float4 dot4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < 160) {
            const int half_id = (tid >= 80) ? 1 : 0;
            const int i4 = half_id ? (tid - 80) : tid;
            const int p0 = half_id * 8;
            #pragma unroll 1
            for (int p = p0; p < p0 + 8; ++p) {
                const float4 v = __ldcg(reinterpret_cast<const float4*>(
                    &g_bf_down_partials[(int64_t)p * BF_TOTAL_M]) + i4);
                dot4.x += v.x;
                dot4.y += v.y;
                dot4.z += v.z;
                dot4.w += v.w;
            }
            if (half_id == 1) {
                reinterpret_cast<float4*>(sh.up.mix)[i4] = dot4;
            }
        }
        __syncthreads();
        if (tid < 80) {
            const float4 hi = reinterpret_cast<const float4*>(sh.up.mix)[tid];
            dot4.x += hi.x;
            dot4.y += hi.y;
            dot4.z += hi.z;
            dot4.w += hi.w;
            const float s0 = dot4.x * 0.25f, s1 = dot4.y * 0.25f, s2 = dot4.z * 0.25f, s3 = dot4.w * 0.25f;
            tv[0] = s0 * bf_fast_sigmoid(s0);
            tv[1] = s1 * bf_fast_sigmoid(s1);
            tv[2] = s2 * bf_fast_sigmoid(s2);
            tv[3] = s3 * bf_fast_sigmoid(s3);
            local_max = fmaxf(fmaxf(fabsf(tv[0]), fabsf(tv[1])), fmaxf(fabsf(tv[2]), fabsf(tv[3])));
            if (bid == 0 && t_out) {
                reinterpret_cast<float4*>(t_out)[tid] = make_float4(tv[0], tv[1], tv[2], tv[3]);
            }
        }
        local_max = gr_warp_max(local_max);
        if (lane == 0) sh.up.warps[warp] = local_max;
        __syncthreads();
        const float block_max = fmaxf(fmaxf(sh.up.warps[0], sh.up.warps[1]), sh.up.warps[2]);
        const float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
        const float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
        if (tid == 0) sh.up.t_sc[0] = t_sc;
        if (tid < 80) {
            const uint32_t q0 = (uint32_t)(uint8_t)bf_quant1_i8(tv[0], inv_t_sc);
            const uint32_t q1 = (uint32_t)(uint8_t)bf_quant1_i8(tv[1], inv_t_sc);
            const uint32_t q2 = (uint32_t)(uint8_t)bf_quant1_i8(tv[2], inv_t_sc);
            const uint32_t q3 = (uint32_t)(uint8_t)bf_quant1_i8(tv[3], inv_t_sc);
            reinterpret_cast<uint32_t*>(sh.up.t_i8[0])[tid] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        __syncthreads();
    } else {
        if (bid < rows) {
            const int r = bid;
            float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float local_max = 0.0f;
            float4 dot4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tid < 160) {
                const int half_id = (tid >= 80) ? 1 : 0;
                const int i4 = half_id ? (tid - 80) : tid;
                const int p0 = half_id * 8;
                #pragma unroll 1
                for (int p = p0; p < p0 + 8; ++p) {
                    const float4 v = __ldcg(reinterpret_cast<const float4*>(
                        &g_bf_down_partials[((int64_t)r * 16 + p) * BF_TOTAL_M]) + i4);
                    dot4.x += v.x;
                    dot4.y += v.y;
                    dot4.z += v.z;
                    dot4.w += v.w;
                }
                if (half_id == 1) {
                    reinterpret_cast<float4*>(sh.up.mix)[i4] = dot4;
                }
            }
            __syncthreads();
            if (tid < 80) {
                const float4 hi = reinterpret_cast<const float4*>(sh.up.mix)[tid];
                dot4.x += hi.x;
                dot4.y += hi.y;
                dot4.z += hi.z;
                dot4.w += hi.w;
                const float s0 = dot4.x * 0.25f, s1 = dot4.y * 0.25f, s2 = dot4.z * 0.25f, s3 = dot4.w * 0.25f;
                tv[0] = s0 * bf_fast_sigmoid(s0);
                tv[1] = s1 * bf_fast_sigmoid(s1);
                tv[2] = s2 * bf_fast_sigmoid(s2);
                tv[3] = s3 * bf_fast_sigmoid(s3);
                local_max = fmaxf(fmaxf(fabsf(tv[0]), fabsf(tv[1])), fmaxf(fabsf(tv[2]), fabsf(tv[3])));
                if (t_out) {
                    reinterpret_cast<float4*>(t_out + (int64_t)r * BF_LR)[tid] =
                        make_float4(tv[0], tv[1], tv[2], tv[3]);
                }
            }
            local_max = gr_warp_max(local_max);
            if (lane == 0) sh.up.warps[warp] = local_max;
            __syncthreads();
            const float block_max = fmaxf(fmaxf(sh.up.warps[0], sh.up.warps[1]), sh.up.warps[2]);
            const float t_sc = __half2float(__float2half_rn(es_internal::es_fdiv127_rn_fast(block_max)));
            const float inv_t_sc = (t_sc > 0.0f) ? __fdividef(1.0f, t_sc) : 0.0f;
            if (tid == 0) g_bf_t_sc[r] = t_sc;
            if (tid < 80) {
                const uint32_t q0 = (uint32_t)(uint8_t)bf_quant1_i8(tv[0], inv_t_sc);
                const uint32_t q1 = (uint32_t)(uint8_t)bf_quant1_i8(tv[1], inv_t_sc);
                const uint32_t q2 = (uint32_t)(uint8_t)bf_quant1_i8(tv[2], inv_t_sc);
                const uint32_t q3 = (uint32_t)(uint8_t)bf_quant1_i8(tv[3], inv_t_sc);
                reinterpret_cast<uint32_t*>(g_bf_t_i8[r])[tid] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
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

        if (tid < rows * BF_LR16) {
            const int rl = tid / BF_LR16;
            const int k16 = tid - rl * BF_LR16;
            const int4* src = reinterpret_cast<const int4*>(g_bf_t_i8[rl]);
            int4* dst = reinterpret_cast<int4*>(sh.up.t_i8[rl]);
            bf_cp_async_16(dst + k16, src + k16);
        }
        bf_cp_commit();
        if (tid < rows) {
            sh.up.t_sc[tid] = bf_ldcg_f32(&g_bf_t_sc[tid]);
        }
        bf_cp_wait_all();
        __syncthreads();
    }

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int ks = kh * 5 + s;
        const uint32_t b0 = (gid < rows)
            ? *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[gid][ks * 32 + tid_g * 4]) : 0u;
        const uint32_t b1 = (gid < rows)
            ? *reinterpret_cast<const uint32_t*>(&sh.up.t_i8[gid][ks * 32 + 16 + tid_g * 4]) : 0u;
        bf_mma_m16n8k32_s8(d0, d1, d2, d3, u_a0[s], u_a1[s], u_a2[s], u_a3[s], b0, b1, d0, d1, d2, d3);
    }
    const int kh_off = kh * 16;
    if (r_loc0 < rows) {
        sh.up.mix[r_loc0][uh][kh_off + gid] = (float)d0;
        sh.up.mix[r_loc0][uh][kh_off + gid + 8] = (float)d2;
    }
    if (r_loc1 < rows) {
        sh.up.mix[r_loc1][uh][kh_off + gid] = (float)d1;
        sh.up.mix[r_loc1][uh][kh_off + gid + 8] = (float)d3;
    }
    __syncthreads();

    const int r_loc = (kh == 0) ? r_loc0 : r_loc1;
    if (r_loc < rows) {
        const float tsc = sh.up.t_sc[r_loc];
        const float tot0 = sh.up.mix[r_loc][uh][gid] + sh.up.mix[r_loc][uh][16 + gid];
        const float tot1 = sh.up.mix[r_loc][uh][gid + 8] + sh.up.mix[r_loc][uh][16 + gid + 8];
        sh.up.mix[r_loc][uh][gid] = bf_fast_sigmoid(tot0 * (usc0 * tsc))
            * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r_loc * BF_K_DIM + row_idx0]));
        sh.up.mix[r_loc][uh][gid + 8] = bf_fast_sigmoid(tot1 * (usc1 * tsc))
            * __half2float(bf_ldcg_f16(&g_bf_norm_s_f16[(int64_t)r_loc * BF_K_DIM + row_idx1]));
    }
    __syncthreads();

    if (tid < rows * 2) {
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
        reinterpret_cast<uint4*>(mixed_f16 + (int64_t)rl * BF_H_DIM + (bid << 4) + col0)[0] = out8;
    }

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

    if (tid == 0) {
        if (bf_atom_add_acq_rel_gpu(&g_bf_cnt[6].v, 1u) + 1u == 160u) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) bf_st_release_gpu(&g_bf_cnt[c].v, 0u);
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

}  // namespace

namespace gr_bf_internal {

cudaError_t launch_bf_reg480_int8(
    float* streams_f32, const half* sublayer_out_f16, const float* prev_post_f32,
    const half* next_hc_norm_w, const int8_t* down_i8, const half* down_sc,
    const int8_t* up_i8, const half* up_sc, const half* inject_f16,
    float rms_eps, float* post_out, float* dots_f32, half* mixed_f16,
    int32_t rows, int32_t do_post, cudaStream_t cu_stream)
{
    BfReg480Scratch* scratch = get_bf_reg480_scratch(cu_stream);
    if (!scratch) return cudaErrorMemoryAllocation;
    return launch_kernel_pdl(
        gr_readout_reg480_int8_kernel,
        dim3(480u), dim3(256u), BF_REG480_SMEM_BYTES, cu_stream,
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
        down_i8, down_sc, up_i8, up_sc, inject_f16,
        rms_eps, post_out, dots_f32, mixed_f16, rows, do_post, scratch);
}

}  // namespace gr_bf_internal
