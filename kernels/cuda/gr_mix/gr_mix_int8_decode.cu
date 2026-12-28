#include "gr_mix_int8_decode_common.cuh"

using namespace gr_i8_dec_internal;

namespace {

template <int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS) void gr_norm_quant_int8_decode_singlepass_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps,
    GrStaticBufs bufs)
{
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    __shared__ float sh_warps[NUM_WARPS];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int half_warp = tid >> 4;
    int hlane = tid & 15;
    int g_per_h = hidden_dim >> 7;
    bool valid_g = (half_warp < g_per_h);

    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    const float* s_ptr = streams_f32 + offset;
    const half* nw_ptr = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
    half* dst_f16 = bufs.norm_s_f16 + offset;
    int8_t* dst_i8 = bufs.norm_s_i8 + (int64_t)r * GR_DECODE_MAX_K + (int64_t)h * hidden_dim;
    half* dst_sc = bufs.norm_s_sc + (int64_t)r * GR_DECODE_MAX_GROUPS + (int64_t)h * g_per_h;

    bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));

    es_internal::es_pdl_wait();

    float4 sv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int d8_idx = (half_warp << 4) + hlane;
    float sq = 0.0f;

    if (valid_g) {
        if (vec4_s) {
            const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
            sv0 = s4[d8_idx << 1];
            sv1 = s4[(d8_idx << 1) + 1];
        } else {
            int d0 = d8_idx << 3;
            sv0 = make_float4(s_ptr[d0 + 0], s_ptr[d0 + 1], s_ptr[d0 + 2], s_ptr[d0 + 3]);
            sv1 = make_float4(s_ptr[d0 + 4], s_ptr[d0 + 5], s_ptr[d0 + 6], s_ptr[d0 + 7]);
        }
        sq = fmaf(sv0.x, sv0.x, fmaf(sv0.y, sv0.y, fmaf(sv0.z, sv0.z, fmaf(sv0.w, sv0.w,
             fmaf(sv1.x, sv1.x, fmaf(sv1.y, sv1.y, fmaf(sv1.z, sv1.z, sv1.w * sv1.w)))))));
    }

    float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps);
    float rmr = rsqrtf(fmaf(total_sq, 1.0f / (float)hidden_dim, rms_eps));

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_g) {
        gr_norm8_apply_weight(sv0, sv1, nw_ptr, d8_idx, vec8_nw, false, rmr, v);
        gr_store_f16_8(dst_f16, d8_idx, v);
    }
    gr_quant128_halfwarp(v, valid_g, hlane, half_warp, reinterpret_cast<int4*>(dst_i8), dst_sc, nullptr);
    gr_pdl_trigger();
}

template <int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS) void gr_apply_norm_quant_int8_decode_singlepass_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps,
    GrStaticBufs bufs)
{
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    __shared__ float sh_warps[NUM_WARPS];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int half_warp = tid >> 4;
    int hlane = tid & 15;
    int g_per_h = hidden_dim >> 7;
    bool valid_g = (half_warp < g_per_h);

    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    float* s_ptr = streams_f32 + offset;
    const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
    half* dst_f16 = bufs.norm_s_f16 + offset;
    int8_t* dst_i8 = bufs.norm_s_i8 + (int64_t)r * GR_DECODE_MAX_K + (int64_t)h * hidden_dim;
    half* dst_sc = bufs.norm_s_sc + (int64_t)r * GR_DECODE_MAX_GROUPS + (int64_t)h * g_per_h;

    bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    bool vec8_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 15) == 0);
    bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));

    es_internal::es_pdl_wait();

    float pw = prev_post_f32[(int64_t)r * hc_mult + h];
    float4 sv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int d8_idx = (half_warp << 4) + hlane;
    float sq = 0.0f;

    if (valid_g) {
        if (vec4_s && vec8_sub) {
            float4* s4 = reinterpret_cast<float4*>(s_ptr);
            gr_load_apply8(s_ptr, sub_ptr, pw, d8_idx, true, true, sv0, sv1);
            s4[d8_idx << 1] = sv0;
            s4[(d8_idx << 1) + 1] = sv1;
        } else {
            int d0 = d8_idx << 3;
            gr_load_apply8(s_ptr, sub_ptr, pw, d8_idx, false, false, sv0, sv1);
            s_ptr[d0 + 0] = sv0.x;
            s_ptr[d0 + 1] = sv0.y;
            s_ptr[d0 + 2] = sv0.z;
            s_ptr[d0 + 3] = sv0.w;
            s_ptr[d0 + 4] = sv1.x;
            s_ptr[d0 + 5] = sv1.y;
            s_ptr[d0 + 6] = sv1.z;
            s_ptr[d0 + 7] = sv1.w;
        }
        sq = fmaf(sv0.x, sv0.x, fmaf(sv0.y, sv0.y, fmaf(sv0.z, sv0.z, fmaf(sv0.w, sv0.w,
             fmaf(sv1.x, sv1.x, fmaf(sv1.y, sv1.y, fmaf(sv1.z, sv1.z, sv1.w * sv1.w)))))));
    }

    float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps);
    float rmr = rsqrtf(fmaf(total_sq, 1.0f / (float)hidden_dim, rms_eps));

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_g) {
        gr_norm8_apply_weight(sv0, sv1, nw_ptr, d8_idx, vec8_nw, false, rmr, v);
        gr_store_f16_8(dst_f16, d8_idx, v);
    }
    gr_quant128_halfwarp(v, valid_g, hlane, half_warp, reinterpret_cast<int4*>(dst_i8), dst_sc, nullptr);
    gr_pdl_trigger();
}

__global__ __launch_bounds__(256) void gr_norm_quant_int8_decode_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps,
    GrStaticBufs bufs)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[32];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    const float* s_ptr = streams_f32 + offset;
    const half* nw_ptr = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
    half* dst_f16 = bufs.norm_s_f16 + offset;
    int8_t* dst_i8 = bufs.norm_s_i8 + (int64_t)r * GR_DECODE_MAX_K + (int64_t)h * hidden_dim;
    int g_per_h = hidden_dim >> 7;
    half* dst_sc = bufs.norm_s_sc + (int64_t)r * GR_DECODE_MAX_GROUPS + (int64_t)h * g_per_h;

    bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    bool vec8_src = vec4_s && (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));

    gr_pdl_wait();

    float sq = 0.0f;
    if (vec4_s) {
        const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
        int d4_lim = hidden_dim >> 2;
        for (int c = tid; c < d4_lim; c += 256) {
            float4 v = s4[c];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (int d = tid; d < hidden_dim; d += 256) {
            float v = s_ptr[d];
            sq = fmaf(v, v, sq);
        }
    }
    float total_sq = gr_block_sum(sq, sh_warps, num_warps);
    float rmr = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

    // 16 half-warps (16 lanes each): each half-warp handles one group of 128 elements (8 elems/lane).
    int half_warp = tid >> 4;
    int hlane = tid & 15;
    int4* dst_i8_u4 = reinterpret_cast<int4*>(dst_i8);

    for (int g_it = 0; g_it < g_per_h; g_it += 16) {
        int g_local = g_it + half_warp;
        gr_load_norm_quant128_group(
            s_ptr, nw_ptr, vec8_src, rmr, g_local, hlane, g_local < g_per_h,
            dst_f16, dst_i8_u4, dst_sc);
    }
    gr_pdl_trigger();
}

__global__ __launch_bounds__(256) void gr_apply_and_norm_quant_int8_decode_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps,
    GrStaticBufs bufs)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[32];
    int h = (int)blockIdx.x;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    float* s_ptr = streams_f32 + offset;
    const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
    half* dst_f16 = bufs.norm_s_f16 + offset;
    int8_t* dst_i8 = bufs.norm_s_i8 + (int64_t)r * GR_DECODE_MAX_K + (int64_t)h * hidden_dim;
    int g_per_h = hidden_dim >> 7;
    half* dst_sc = bufs.norm_s_sc + (int64_t)r * GR_DECODE_MAX_GROUPS + (int64_t)h * g_per_h;

    bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    bool vec4_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 7) == 0);
    bool vec8_src = vec4_s && (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));

    gr_pdl_wait();

    float pw = prev_post_f32[(int64_t)r * hc_mult + h];
    float sq = 0.0f;
    if (vec4_s && vec4_sub) {
        float4* s4 = reinterpret_cast<float4*>(s_ptr);
        int d4_lim = hidden_dim >> 2;
        for (int c = tid; c < d4_lim; c += 256) {
            float4 cur = s4[c];
            float4 sub = load_half4_as_float4(sub_ptr + (c << 2));
            cur.x = fmaf(pw, sub.x, cur.x);
            cur.y = fmaf(pw, sub.y, cur.y);
            cur.z = fmaf(pw, sub.z, cur.z);
            cur.w = fmaf(pw, sub.w, cur.w);
            s4[c] = cur;
            sq = fmaf(cur.x, cur.x, fmaf(cur.y, cur.y, fmaf(cur.z, cur.z, fmaf(cur.w, cur.w, sq))));
        }
    } else {
        for (int d = tid; d < hidden_dim; d += 256) {
            float cur = fmaf(pw, __half2float(sub_ptr[d]), s_ptr[d]);
            s_ptr[d] = cur;
            sq = fmaf(cur, cur, sq);
        }
    }
    float total_sq = gr_block_sum(sq, sh_warps, num_warps);
    float rmr = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

    int half_warp = tid >> 4;
    int hlane = tid & 15;
    int4* dst_i8_u4 = reinterpret_cast<int4*>(dst_i8);

    for (int g_it = 0; g_it < g_per_h; g_it += 16) {
        int g_local = g_it + half_warp;
        gr_load_norm_quant128_group(
            s_ptr, nw_ptr, vec8_src, rmr, g_local, hlane, g_local < g_per_h,
            dst_f16, dst_i8_u4, dst_sc);
    }
    gr_pdl_trigger();
}

constexpr int GR_APPLY_MAX_SPLITS = 16;
__device__ alignas(16) float g_gr_apply_sq_partials[GR_SMALL_MAX_ROWS * GR_DECODE_MAX_HC * GR_APPLY_MAX_SPLITS];

__global__ __launch_bounds__(128) void gr_apply_sq_split_decode_kernel(
    float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t splits,
    int32_t groups_per_cta)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_warps[4];
    int bx = (int)blockIdx.x;
    int h = bx / splits;
    int s = bx - h * splits;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int g_per_h = hidden_dim >> 7;
    int g_start = s * groups_per_cta;
    int g_end = g_start + groups_per_cta;
    if (g_end > g_per_h) g_end = g_per_h;
    int d_start = g_start << 7;
    int d_end = g_end << 7;

    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    float* s_ptr = streams_f32 + offset;
    const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;

    bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    bool vec4_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 7) == 0);

    gr_pdl_wait();

    float pw = prev_post_f32[(int64_t)r * hc_mult + h];
    float sq = 0.0f;
    if (vec4_s && vec4_sub) {
        float4* s4 = reinterpret_cast<float4*>(s_ptr);
        int c_start = d_start >> 2;
        int c_end = d_end >> 2;
        for (int c = c_start + tid; c < c_end; c += 128) {
            float4 cur = s4[c];
            float4 sub = load_half4_as_float4(sub_ptr + (c << 2));
            cur.x = fmaf(pw, sub.x, cur.x);
            cur.y = fmaf(pw, sub.y, cur.y);
            cur.z = fmaf(pw, sub.z, cur.z);
            cur.w = fmaf(pw, sub.w, cur.w);
            s4[c] = cur;
            sq = fmaf(cur.x, cur.x, fmaf(cur.y, cur.y, fmaf(cur.z, cur.z, fmaf(cur.w, cur.w, sq))));
        }
    } else {
        for (int d = d_start + tid; d < d_end; d += 128) {
            float cur = fmaf(pw, __half2float(sub_ptr[d]), s_ptr[d]);
            s_ptr[d] = cur;
            sq = fmaf(cur, cur, sq);
        }
    }
    float part_sq = gr_block_sum(sq, sh_warps, 4);
    if (tid == 0) {
        g_gr_apply_sq_partials[((int64_t)r * GR_DECODE_MAX_HC + h) * GR_APPLY_MAX_SPLITS + s] = part_sq;
    }
    gr_pdl_trigger();
}

__global__ __launch_bounds__(128) void gr_norm_quant_split_decode_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ next_hc_norm_w,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t splits,
    int32_t groups_per_cta,
    float rms_eps,
    GrStaticBufs bufs)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_rmr;
    int bx = (int)blockIdx.x;
    int h = bx / splits;
    int s = bx - h * splits;
    int r = (int)blockIdx.y;
    if (h >= hc_mult) return;

    int tid = (int)threadIdx.x;
    int g_per_h = hidden_dim >> 7;
    int g_start = s * groups_per_cta;
    int g_end = g_start + groups_per_cta;
    if (g_end > g_per_h) g_end = g_per_h;

    int64_t offset = ((int64_t)r * hc_mult + h) * hidden_dim;
    const float* s_ptr = streams_f32 + offset;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
    half* dst_f16 = bufs.norm_s_f16 + offset;
    int8_t* dst_i8 = bufs.norm_s_i8 + (int64_t)r * GR_DECODE_MAX_K + (int64_t)h * hidden_dim;
    half* dst_sc = bufs.norm_s_sc + (int64_t)r * GR_DECODE_MAX_GROUPS + (int64_t)h * g_per_h;

    bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    bool vec8_src = vec4_s && (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));

    gr_pdl_wait();

    if (tid < 32) {
        const float* sq_base = g_gr_apply_sq_partials + ((int64_t)r * GR_DECODE_MAX_HC + h) * GR_APPLY_MAX_SPLITS;
        float v = (tid < splits) ? sq_base[tid] : 0.0f;
        v = gr_warp_sum(v);
        if (tid == 0) {
            sh_rmr = rsqrtf(v / (float)hidden_dim + rms_eps);
        }
    }
    __syncthreads();
    float rmr = sh_rmr;

    // 8 half-warps (16 lanes each): each half-warp handles one group of 128 elements (8 elems/lane).
    int half_warp = tid >> 4;
    int hlane = tid & 15;
    int4* dst_i8_u4 = reinterpret_cast<int4*>(dst_i8);

    for (int g_it = g_start; g_it < g_end; g_it += 8) {
        int g_local = g_it + half_warp;
        gr_load_norm_quant128_group(
            s_ptr, nw_ptr, vec8_src, rmr, g_local, hlane, g_local < g_end,
            dst_f16, dst_i8_u4, dst_sc);
    }
    gr_pdl_trigger();
}

template <int R_TILE, int SPLIT_K, bool EXACT_INJECT_F16 = false>
__global__ __launch_bounds__(128, (R_TILE <= 2) ? 6 : 4) void gr_mix_down_int8_splitk_v2_kernel(
    const int8_t* __restrict__ down_i8,
    const half* __restrict__ down_sc,
    const int8_t* __restrict__ inject_i8,
    const half* __restrict__ inject_sc,
    int32_t rows,
    int32_t k_dim,
    int32_t lowrank,
    int32_t total_m,
    GrStaticBufs bufs,
    const half* __restrict__ inject_f16 = nullptr)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int j = (int)blockIdx.x * 4 + warp;
    int sk = (int)blockIdx.y;
    int r_base = (int)blockIdx.z * R_TILE;
    int r_count = rows - r_base;
    if (r_count > R_TILE) r_count = R_TILE;
    bool valid_j = (j < total_m);
    const bool is_exact_inj = EXACT_INJECT_F16 && valid_j && (j >= lowrank);

    int num_groups = (k_dim + 127) >> 7;
    int g_chunk = (num_groups + SPLIT_K - 1) / SPLIT_K;
    int g_start = sk * g_chunk;
    int g_end = g_start + g_chunk;
    if (g_end > num_groups) g_end = num_groups;

    const int8_t* w_row = nullptr;
    const half* w_sc_row = nullptr;
    bool vec16_ok = false;
    int grp_in_warp = lane >> 3;
    int glane = lane & 7;
    int g0 = g_start + grp_in_warp;
    int4 pre_wv0 = make_int4(0, 0, 0, 0);
    int4 pre_wv1 = make_int4(0, 0, 0, 0);
    bool has_pre0 = false;
    bool has_pre1 = false;

    if (valid_j && !is_exact_inj) {
        w_row = (j < lowrank)
            ? (down_i8 + (int64_t)j * k_dim)
            : (inject_i8 + (int64_t)(j - lowrank) * k_dim);
        w_sc_row = (j < lowrank)
            ? (down_sc + (int64_t)j * num_groups)
            : (inject_sc + (int64_t)(j - lowrank) * num_groups);
        vec16_ok = ((k_dim & 127) == 0) && ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
        if (vec16_ok) {
            const int4* w16 = reinterpret_cast<const int4*>(w_row);
            if (g0 + 4 < g_end) {
                pre_wv0 = __ldcs(w16 + (g0 << 3) + glane);
                pre_wv1 = __ldcs(w16 + ((g0 + 4) << 3) + glane);
                has_pre1 = true;
            } else if (g0 < g_end) {
                pre_wv0 = __ldcs(w16 + (g0 << 3) + glane);
                has_pre0 = true;
            }
        }
    }

    es_internal::es_pdl_wait();

    float f_acc[R_TILE];
    #pragma unroll
    for (int rr = 0; rr < R_TILE; ++rr) {
        f_acc[rr] = 0.0f;
    }

    if (valid_j) {
        if constexpr (EXACT_INJECT_F16) {
            if (is_exact_inj) {
                const int k_start = g_start << 7;
                int k_end = g_end << 7;
                if (k_end > k_dim) k_end = k_dim;
                const half* inj_row = inject_f16 + (int64_t)(j - lowrank) * k_dim;
                const bool vec8_ok = ((k_start & 7) == 0) && ((k_end & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(inj_row) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(bufs.norm_s_f16) & 15) == 0);
                if (vec8_ok) {
                    const uint4* w8 = reinterpret_cast<const uint4*>(inj_row);
                    const int c0 = (k_start >> 3) + lane, c_end = k_end >> 3;
                    if (c0 < c_end) {
                        uint4 cur_w = __ldg(w8 + c0);
                        int c = c0;
                        for (; c + 32 < c_end; c += 32) {
                            uint4 nxt_w = __ldg(w8 + c + 32);
                            #pragma unroll
                            for (int rr = 0; rr < R_TILE; ++rr) {
                                if (rr < r_count) {
                                    uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                                        bufs.norm_s_f16 + (int64_t)(r_base + rr) * k_dim) + c);
                                    f_acc[rr] = gr_dot_f16x8(sv, cur_w, f_acc[rr]);
                                }
                            }
                            cur_w = nxt_w;
                        }
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            if (rr < r_count) {
                                uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                                    bufs.norm_s_f16 + (int64_t)(r_base + rr) * k_dim) + c);
                                f_acc[rr] = gr_dot_f16x8(sv, cur_w, f_acc[rr]);
                            }
                        }
                    }
                } else {
                    for (int d = k_start + lane; d < k_end; d += 32) {
                        float wv = __half2float(__ldg(inj_row + d));
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr)
                            if (rr < r_count) f_acc[rr] = fmaf(__half2float(__ldg(bufs.norm_s_f16 + (int64_t)(r_base + rr) * k_dim + d)), wv, f_acc[rr]);
                    }
                }
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        float dot = gr_warp_sum(f_acc[rr]);
                        if (lane == 0) bufs.down_partials[(int64_t)(r_base + rr) * SPLIT_K * total_m + (int64_t)sk * total_m + j] = dot;
                    }
                }
                gr_pdl_trigger(); return;
            }
        }
        if (vec16_ok) {
            const int4* w16 = reinterpret_cast<const int4*>(w_row);
            auto acc_g = [&](int g_idx, int4 wv) {
                float wsc = __half2float(gr_ldg_half(w_sc_row + g_idx));
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        const int4* s16 = reinterpret_cast<const int4*>(
                            bufs.norm_s_i8 + (int64_t)(r_base + rr) * GR_DECODE_MAX_K);
                        int4 sv = __ldg(s16 + (g_idx << 3) + glane);
                        float ssc = __half2float(gr_ldg_half(
                            bufs.norm_s_sc + (int64_t)(r_base + rr) * GR_DECODE_MAX_GROUPS + g_idx));
                        f_acc[rr] = fmaf((float)gr_dp4a_i4(sv, wv), ssc * wsc, f_acc[rr]);
                    }
                }
            };
            int g = g0;
            if (has_pre1) {
                int4 wv0 = pre_wv0, wv1 = pre_wv1;
                for (; g + 12 < g_end; g += 8) {
                    int4 nxt0 = __ldcs(w16 + ((g + 8) << 3) + glane);
                    int4 nxt1 = __ldcs(w16 + ((g + 12) << 3) + glane);
                    acc_g(g, wv0);
                    acc_g(g + 4, wv1);
                    wv0 = nxt0; wv1 = nxt1;
                }
                bool has_tail = (g + 8 < g_end);
                int4 tail_w = has_tail ? __ldcs(w16 + ((g + 8) << 3) + glane) : make_int4(0, 0, 0, 0);
                acc_g(g, wv0);
                acc_g(g + 4, wv1);
                g += 8;
                if (has_tail) {
                    acc_g(g, tail_w);
                    g += 4;
                }
            } else if (has_pre0) {
                acc_g(g, pre_wv0);
                g += 4;
            }
            for (; g < g_end; g += 4) {
                acc_g(g, __ldcs(w16 + (g << 3) + glane));
            }
        } else {
            for (int g = g_start; g < g_end; ++g) {
                int k_base = g * 128;
                int k_lim = k_dim - k_base;
                if (k_lim > 128) k_lim = 128;
                float wsc = __half2float(w_sc_row[g]);
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        const int8_t* s_i8_row = bufs.norm_s_i8 + (int64_t)(r_base + rr) * GR_DECODE_MAX_K;
                        int id0 = 0;
                        for (int i = lane; i < k_lim; i += 32) {
                            id0 += (int)__ldg(s_i8_row + k_base + i) * (int)w_row[k_base + i];
                        }
                        float ssc = __half2float(gr_ldg_half(
                            bufs.norm_s_sc + (int64_t)(r_base + rr) * GR_DECODE_MAX_GROUPS + g));
                        f_acc[rr] = fmaf((float)id0, ssc * wsc, f_acc[rr]);
                    }
                }
            }
        }

        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) {
                float dot = gr_warp_sum(f_acc[rr]);
                if (lane == 0) {
                    int64_t row_part_off = (int64_t)(r_base + rr) * SPLIT_K * total_m;
                    bufs.down_partials[row_part_off + (int64_t)sk * total_m + j] = dot;
                }
            }
        }
    }
    gr_pdl_trigger();
}


// Stream-keyed device buffers for rows == 16 fused decode/verify (GR_SMALL_MAX_ROWS == 15 in gr_mix_runtime.cu).
constexpr int GR_FUSED_VERIFY_MAX_ROWS = 16;
constexpr int GR_FUSED_VERIFY_MAX_K = GR_INT8_SPLIT_K * 2560;
constexpr int GR_FUSED_VERIFY_MAX_M = 512 + GR_INT8_SPLIT_K;

struct GrVerify16Scratch {
    alignas(16) half   norm_s_f16[GR_FUSED_VERIFY_MAX_ROWS * GR_FUSED_VERIFY_MAX_K];
    alignas(16) float  down_partials[GR_FUSED_VERIFY_MAX_ROWS * GR_INT8_SPLIT_K * GR_FUSED_VERIFY_MAX_M];
    alignas(16) float  inject_f32[GR_FUSED_VERIFY_MAX_ROWS * GR_DECODE_MAX_HC];
    alignas(16) int8_t norm_s_i8[GR_FUSED_VERIFY_MAX_ROWS * GR_DECODE_MAX_K];
    alignas(16) half   norm_s_sc[GR_FUSED_VERIFY_MAX_ROWS * GR_DECODE_MAX_GROUPS];
};

static inline bool gr_static_bufs_valid(const GrStaticBufs& b) {
    return b.norm_s_f16 != nullptr && b.down_partials != nullptr &&
           b.t_f16 != nullptr && b.inject_f32 != nullptr &&
           b.splitk_done != nullptr && b.norm_s_i8 != nullptr &&
           b.norm_s_sc != nullptr;
}

static GrStaticBufs get_gr_verify16_bufs(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    GrStaticBufs out = get_gr_static_bufs(stream);
    GrVerify16Scratch* v = es_internal::es_get_stream_buf_slot<GrVerify16Scratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
    if (v == nullptr) {
        return GrStaticBufs{};
    }
    out.norm_s_f16 = v->norm_s_f16;
    out.down_partials = v->down_partials;
    out.inject_f32 = v->inject_f32;
    out.norm_s_i8 = v->norm_s_i8;
    out.norm_s_sc = v->norm_s_sc;
    if (!gr_static_bufs_valid(out)) {
        return GrStaticBufs{};
    }
    return out;
}

// Fallback exact FP16 inject_w kernel for general shapes when rows > 16 or non-fast-path dims.
__global__ void gr_exact_inject_f16_from_streams_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hc_norm_w,
    const half* __restrict__ inject_f16,
    float* __restrict__ post_out,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    float rms_eps)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_rmr[GR_DECODE_MAX_HC];
    __shared__ float sh_warps[8];
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t k_dim = (int64_t)hc_mult * hidden_dim;
    const float* s_row = streams_f32 + (int64_t)r * k_dim;
    gr_pdl_wait();
    gr_compute_rmr(s_row, sh_rmr, sh_warps, hidden_dim, hc_mult, rms_eps);

    const float inv_hc = 1.0f / (float)hc_mult;
    for (int o = warp; o < hc_mult; o += (int)(blockDim.x >> 5)) {
        const half* w_row = inject_f16 + (int64_t)o * k_dim;
        float dot = 0.0f;
        for (int h = 0; h < hc_mult; ++h) {
            const float rmr = sh_rmr[h];
            const float* sh = s_row + (int64_t)h * hidden_dim;
            const half* wh = w_row + (int64_t)h * hidden_dim;
            const half* nwh = hc_norm_w ? (hc_norm_w + (int64_t)h * hidden_dim) : nullptr;
            float h_dot = 0.0f;
            for (int d = lane; d < hidden_dim; d += 32) {
                float nw = nwh ? (1.0f + __half2float(nwh[d])) : 1.0f;
                float nv = __half2float(__float2half_rn(sh[d] * rmr * nw));
                h_dot = fmaf(nv, __half2float(wh[d]), h_dot);
            }
            dot += h_dot;
        }
        dot = gr_warp_sum(dot);
        if (lane == 0) {
            float scaled = dot * inv_hc;
            post_out[(int64_t)r * hc_mult + o] = __fdividef(2.0f, 1.0f + __expf(-scaled));
        }
    }
    gr_pdl_trigger();
}

// PDL-preserving zero-barrier Launch 1 for decode/verify (rows = 1..16, hc_mult == GR_INT8_SPLIT_K,
// hidden_dim % 128 == 0, hidden_dim <= 2560):
// 256 or 320 threads/CTA = 8 or 10 warps/CTA = 16 or 20 half-warps/CTA -> covers hidden_dim <= 2560
// in ONE single pass with zero loop overhead, zero inter-CTA barriers/atomics, 100% CUDA-graph safe.
// Grid: (n_down_blocks, hc_mult, rows). Each CTA preloads down_i8 tiles before gr_pdl_wait(),
// computes normalized FP16 + INT8 into shared memory, writes 1 group of bufs.norm_s_f16 in parallel
// across CTAs (zero re-reads), and executes Down INT8 GEMV + Inject (INT8 or exact FP16) reading
// activations directly from shared memory.
// Followed by Launch 2: gr_mix_up_int8_decode_v2_kernel<RT, 512, GR_INT8_SPLIT_K, true> via PDL
// which also commits the in-place streams_f32 update race-free after gr_pdl_wait().

// Non-cluster 128-thread (4-warp) PDL kernel for rows=1 decode.
// Grid: ((total_m + 3) / 4, hc_mult, 1).
// Single-pass register-cached Apply + RMSNorm + INT8 quant over g_per_h <= 20 groups
// (8 half-warps x 3 iters), followed by Down INT8 / Exact FP16 Inject GEMV.


#if 0
__device__ alignas(16) unsigned int g_gr_fused_cnt[4] = {0u, 0u, 0u, 0u};

// Single-launch persistent 160-CTA fused readout for rows == 1, hc_mult == 4, hidden_dim == 2560, lowrank == 320 (sm_120a).
// Grid: (160, 1, 1), Block: (256, 1, 1) (8 warps/CTA, 1 wave on 188 SMs, zero cluster sync, zero redundant RMSNorm).
// - bid = 0..3:   single-pass apply + streams_f32 writeback + RMSNorm + INT8 quant into bufs.norm_s_*, then publish g_gr_fused_cnt[0],
//                 then preload up_i8 tiles and participate in Up GEMV.
// - bid = 4..79:  preload up_i8 tiles into SMEM while Down runs, then wait on g_gr_fused_cnt[1] == 80 and run Up GEMV.
// - bid = 80..159: 4 streams x 20 N-blocks of 16 rows (nb = (bid-80)>>2, h = (bid-80)&3). Preload down_i8 tiles,
//                 wait on g_gr_fused_cnt[0] >= 4, accumulate down_partials (+ exact FP16 or INT8 inject on CTAs 156..159),
//                 and publish g_gr_fused_cnt[1].
// - Last Up CTA (via g_gr_fused_cnt[2] == 80) resets g_gr_fused_cnt[0..2] = 0 before es_pdl_trigger() (CUDA-Graph safe).
#endif


static es_status_t es_gr_mix_int8_impl(
    const float* streams_f32, const void* hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    bool skip_norm, es_stream_t stream)
{
    if (!streams_f32 || !down_i8 || !down_sc || !up_i8 || !up_sc || !mixed_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (inject_i8 && post_out && !inject_sc) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    int32_t total_m = lowrank + (inject_i8 && post_out ? hc_mult : 0);
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;

    if (rows <= GR_SMALL_MAX_ROWS &&
        k_hc <= GR_DECODE_MAX_K &&
        total_m <= GR_DECODE_MAX_M &&
        hc_mult <= GR_DECODE_MAX_HC)
    {
        GrStaticBufs bufs = get_gr_static_bufs(cu_stream);
        if (!gr_static_bufs_valid(bufs)) return ES_ERR_CUDA;
        if (!skip_norm) {
            if ((hidden_dim & 127) == 0) {
                dim3 norm_grid((unsigned)hc_mult, (unsigned)rows, 1);
                int32_t g_per_h = hidden_dim >> 7;
                cudaError_t n_err = cudaSuccess;
                if (g_per_h <= 16) {
                    n_err = launch_kernel_pdl(
                        gr_norm_quant_int8_decode_singlepass_kernel<256>, norm_grid, dim3(256), 0, cu_stream,
                        streams_f32, (const half*)hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs);
                } else if (g_per_h <= 32) {
                    n_err = launch_kernel_pdl(
                        gr_norm_quant_int8_decode_singlepass_kernel<512>, norm_grid, dim3(512), 0, cu_stream,
                        streams_f32, (const half*)hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs);
                } else {
                    n_err = launch_kernel_pdl(
                        gr_norm_quant_int8_decode_kernel, norm_grid, dim3(256), 0, cu_stream,
                        streams_f32, (const half*)hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs);
                }
                if (n_err != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            } else {
                int32_t num_groups = ((int32_t)k_hc + 127) / 128;
                if (gr_launch_int8_decode_norm_general(
                        streams_f32, hc_norm_w,
                        bufs.norm_s_f16, bufs.norm_s_i8, bufs.norm_s_sc,
                        rows, hidden_dim, hc_mult, rms_eps, GR_DECODE_MAX_K, num_groups, true, cu_stream) != ES_OK) {
                    return ES_ERR_CUDA;
                }
            }
        }

        // Step B: Zero-fence Split-K (4), 4 warps/CTA (128 threads), multi-row weight reuse.
        auto launch_down = [&](auto r_tile_tag) -> cudaError_t {
            constexpr int RT = decltype(r_tile_tag)::value;
            dim3 splitk_grid(
                (unsigned)((total_m + 3) / 4),
                (unsigned)GR_INT8_SPLIT_K,
                (unsigned)((rows + RT - 1) / RT));
            return launch_kernel_pdl(
                gr_mix_down_int8_splitk_v2_kernel<RT, GR_INT8_SPLIT_K, false>, splitk_grid, dim3(128), 0, cu_stream,
                down_i8, (const half*)down_sc,
                inject_i8, (const half*)inject_sc,
                rows, (int32_t)k_hc, lowrank, total_m, bufs, (const half*)nullptr);
        };
        cudaError_t down_err = (rows == 1) ? launch_down(std::integral_constant<int, 1>{})
                             : (rows == 2) ? launch_down(std::integral_constant<int, 2>{})
                             : (rows <= 4) ? launch_down(std::integral_constant<int, 4>{})
                                           : launch_down(std::integral_constant<int, 8>{});
        if (down_err != cudaSuccess) return ES_ERR_CUDA;

        // Step C: 8 outputs/CTA (128B-coalesced 4 k-groups x 8 cols), fused split-K partial reduction.
        auto launch_up = [&](auto r_tile_tag, auto sh_cap_tag) -> cudaError_t {
            constexpr int RT = decltype(r_tile_tag)::value, CAP = decltype(sh_cap_tag)::value;
            return launch_mix_up_int8_decode_v2(
                RT, CAP, GR_INT8_SPLIT_K, false,
                up_i8, (const half*)up_sc, (const half*)nullptr, (const float*)bufs.down_partials,
                post_out, (float*)dots_f32, bufs.inject_f32, (const half*)bufs.norm_s_f16, (half*)mixed_f16,
                rows, hidden_dim, hc_mult, lowrank, total_m,
                (float*)nullptr, (const half*)nullptr, (const float*)nullptr, cu_stream);
        };
        cudaError_t up_err = (lowrank > 512)
            ? launch_up(std::integral_constant<int, 1>{}, std::integral_constant<int, GR_DECODE_MAX_M>{})
            : (rows == 1) ? launch_up(std::integral_constant<int, 1>{}, std::integral_constant<int, 512>{})
            : (rows == 2) ? launch_up(std::integral_constant<int, 2>{}, std::integral_constant<int, 512>{})
            : (rows <= 4) ? launch_up(std::integral_constant<int, 4>{}, std::integral_constant<int, 512>{})
            : (rows < 16) ? launch_up(std::integral_constant<int, 8>{}, std::integral_constant<int, 512>{})
                          : launch_up(std::integral_constant<int, 16>{}, std::integral_constant<int, 512>{});
        return up_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    return gr_launch_int8_prefill_or_fallback(
        streams_f32, hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32,
        rows, hidden_dim, hc_mult, lowrank, cu_stream);
}

template <bool EXACT_INJECT_F16>
static es_status_t gr_apply_down_up_fast_impl(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc, const void* inject_f16,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    int32_t total_m, cudaStream_t cu_stream)
{
    GrStaticBufs bufs = (rows <= GR_SMALL_MAX_ROWS) ? get_gr_static_bufs(cu_stream) : get_gr_verify16_bufs(cu_stream);
    if (!gr_static_bufs_valid(bufs)) return ES_ERR_CUDA;
    const int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    if (gr_device_supports_pdl()) {
        auto launch_cluster = [&](auto rt_tag) -> cudaError_t {
            constexpr int RT = decltype(rt_tag)::value;
            int bt = (hidden_dim <= 2048) ? 256 : 320;
            return launch_norm_down_cluster_int8(
                bt, RT, EXACT_INJECT_F16,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
                down_i8, (const half*)down_sc, inject_i8, (const half*)inject_sc, (const half*)inject_f16,
                rms_eps, rows, hidden_dim, hc_mult, lowrank, total_m, bufs, cu_stream);
        };
        cudaError_t l1_err = cudaSuccess;
        if (rows == 1) {
            l1_err = launch_norm_down_splitk_r1_int8(
                EXACT_INJECT_F16,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
                down_i8, (const half*)down_sc, inject_i8, (const half*)inject_sc, (const half*)inject_f16,
                rms_eps, hidden_dim, hc_mult, lowrank, total_m, bufs, cu_stream);
        }
        else if (rows == 2) l1_err = launch_cluster(std::integral_constant<int, 2>{});
        else if (rows >= 16) l1_err = launch_cluster(std::integral_constant<int, 16>{});
        else if (rows <= 4) l1_err = launch_cluster(std::integral_constant<int, 4>{});
        else l1_err = launch_cluster(std::integral_constant<int, 8>{});
        if (l1_err != cudaSuccess) return ES_ERR_CUDA;
        auto launch_up1 = [&](auto rt_tag) -> cudaError_t {
            constexpr int RT = decltype(rt_tag)::value;
            constexpr int SK = (RT == 1) ? GR_INT8_SPLIT_K : 1;
            return launch_mix_up_int8_decode_v2(
                RT, 512, SK, true,
                up_i8, (const half*)up_sc, (const half*)nullptr, (const float*)bufs.down_partials,
                post_out, (float*)dots_f32, bufs.inject_f32, (const half*)bufs.norm_s_f16, (half*)mixed_f16,
                rows, hidden_dim, hc_mult, lowrank, total_m,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32, cu_stream);
        };
        cudaError_t l2_err = (rows == 1) ? launch_up1(std::integral_constant<int, 1>{})
                           : (rows == 2) ? launch_up1(std::integral_constant<int, 2>{})
                           : (rows <= 4) ? launch_up1(std::integral_constant<int, 4>{})
                           : (rows < 16) ? launch_up1(std::integral_constant<int, 8>{})
                                         : launch_up1(std::integral_constant<int, 16>{});
        return l2_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    // rows=1..16: 1-pass apply+RMSNorm+INT8 quant ONCE per (h, r), then multi-row down (1x down_i8 read per 8 rows) + up.
    dim3 norm_grid((unsigned)hc_mult, (unsigned)rows, 1u);
    cudaError_t n_err = ((hidden_dim >> 7) <= 16)
        ? launch_kernel_pdl(
            gr_apply_norm_quant_int8_decode_singlepass_kernel<256>, norm_grid, dim3(256), 0, cu_stream,
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
            (const half*)next_hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs)
        : launch_kernel_pdl(
            gr_apply_norm_quant_int8_decode_singlepass_kernel<512>, norm_grid, dim3(512), 0, cu_stream,
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
            (const half*)next_hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs);
    if (n_err != cudaSuccess) return ES_ERR_CUDA;

    auto launch_down_up = [&](auto r_tile_tag) -> es_status_t {
        constexpr int RT = decltype(r_tile_tag)::value;
        dim3 splitk_grid((unsigned)((total_m + 3) / 4), (unsigned)GR_INT8_SPLIT_K, (unsigned)((rows + RT - 1) / RT));
        cudaError_t d_err = launch_kernel_pdl(
            gr_mix_down_int8_splitk_v2_kernel<RT, GR_INT8_SPLIT_K, EXACT_INJECT_F16>, splitk_grid, dim3(128), 0, cu_stream,
            down_i8, (const half*)down_sc, inject_i8, (const half*)inject_sc,
            rows, (int32_t)k_hc, lowrank, total_m, bufs, (const half*)inject_f16);
        if (d_err != cudaSuccess) return ES_ERR_CUDA;
        auto launch_up_fb = [&](auto up_rt_tag) -> es_status_t {
            constexpr int URT = decltype(up_rt_tag)::value;
            cudaError_t u_err = launch_mix_up_int8_decode_v2(
                URT, 512, GR_INT8_SPLIT_K, false,
                up_i8, (const half*)up_sc, (const half*)nullptr, (const float*)bufs.down_partials,
                post_out, (float*)dots_f32, bufs.inject_f32, (const half*)bufs.norm_s_f16, (half*)mixed_f16,
                rows, hidden_dim, hc_mult, lowrank, total_m,
                (float*)nullptr, (const half*)nullptr, (const float*)nullptr, cu_stream);
            return u_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        };
        return (rows >= 16) ? launch_up_fb(std::integral_constant<int, 16>{}) : launch_up_fb(r_tile_tag);
    };
    if (rows == 1) return launch_down_up(std::integral_constant<int, 1>{});
    if (rows == 2) return launch_down_up(std::integral_constant<int, 2>{});
    if (rows <= 4) return launch_down_up(std::integral_constant<int, 4>{});
    return launch_down_up(std::integral_constant<int, 8>{});
}

}  // namespace

bool gr_prewarm_verify16_scratch(cudaStream_t stream) {
    GrStaticBufs b = get_gr_verify16_bufs(stream);
    return gr_static_bufs_valid(b);
}

es_status_t gr_launch_int8_up_general(
    const int8_t* up_i8, const void* up_sc,
    const half* t_f16, const half* norm_s_f16,
    half* mixed_f16, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, cudaStream_t stream)
{
    return launch_mix_up_int8_decode_v2(
               1, GR_DECODE_MAX_M, GR_INT8_SPLIT_K, false,
               up_i8, (const half*)up_sc,
               t_f16, (const float*)nullptr,
               (float*)nullptr, (float*)nullptr, (float*)nullptr,
               norm_s_f16,
               mixed_f16,
               rows, hidden_dim, hc_mult, lowrank, lowrank,
               (float*)nullptr, (const half*)nullptr, (const float*)nullptr, stream) == cudaSuccess
               ? ES_OK : ES_ERR_CUDA;
}


extern "C" {

es_status_t es_gr_apply_and_norm_quant_int8_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, float rms_eps, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 || hidden_dim <= 0 || hc_mult <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    if (rows <= GR_SMALL_MAX_ROWS && k_hc <= GR_DECODE_MAX_K && hc_mult <= GR_DECODE_MAX_HC && (hidden_dim & 127) == 0) {
        GrStaticBufs bufs = get_gr_static_bufs(cu_stream);
        if (!gr_static_bufs_valid(bufs)) return ES_ERR_CUDA;
        int32_t g_per_h = hidden_dim >> 7;
        if (g_per_h <= 32) {
            dim3 grid((unsigned)hc_mult, (unsigned)rows, 1);
            return ((g_per_h <= 16)
                ? launch_kernel_pdl(gr_apply_norm_quant_int8_decode_singlepass_kernel<256>, grid, dim3(256), 0, cu_stream,
                    streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs)
                : launch_kernel_pdl(gr_apply_norm_quant_int8_decode_singlepass_kernel<512>, grid, dim3(512), 0, cu_stream,
                    streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs))
                == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
        int32_t groups_per_cta = (g_per_h + GR_APPLY_MAX_SPLITS - 1) / GR_APPLY_MAX_SPLITS;
        int32_t splits = (g_per_h + groups_per_cta - 1) / groups_per_cta;
        if (splits > 1) {
            dim3 grid((unsigned)(hc_mult * splits), (unsigned)rows, 1);
            if (launch_kernel_pdl(gr_apply_sq_split_decode_kernel, grid, dim3(128), 0, cu_stream,
                    streams_f32, (const half*)sublayer_out_f16, prev_post_f32, hidden_dim, hc_mult, splits, groups_per_cta) != cudaSuccess)
                return ES_ERR_CUDA;
            return launch_kernel_pdl(gr_norm_quant_split_decode_kernel, grid, dim3(128), 0, cu_stream,
                streams_f32, (const half*)next_hc_norm_w, hidden_dim, hc_mult, splits, groups_per_cta, rms_eps, bufs) == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        }
        return launch_kernel_pdl(gr_apply_and_norm_quant_int8_decode_kernel, dim3((unsigned)hc_mult, (unsigned)rows, 1), dim3(256), 0, cu_stream,
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs) == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    es_status_t st = es_gr_apply_f32(streams_f32, sublayer_out_f16, prev_post_f32, rows, hidden_dim, hc_mult, stream);
    if (st != ES_OK) return st;
    if (rows <= GR_SMALL_MAX_ROWS && k_hc <= GR_DECODE_MAX_K && hc_mult <= GR_DECODE_MAX_HC) {
        GrStaticBufs bufs = get_gr_static_bufs(cu_stream);
        if (!gr_static_bufs_valid(bufs)) return ES_ERR_CUDA;
        return gr_launch_int8_decode_norm_general(streams_f32, next_hc_norm_w, bufs.norm_s_f16, bufs.norm_s_i8, bufs.norm_s_sc,
            rows, hidden_dim, hc_mult, rms_eps, GR_DECODE_MAX_K, ((int32_t)k_hc + 127) / 128, true, cu_stream);
    }
    return ES_OK;
}

es_status_t es_gr_mix_int8_f32(
    const float* streams_f32, const void* hc_norm_w, const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc, const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    return es_gr_mix_int8_impl(streams_f32, hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, false, stream);
}

es_status_t es_gr_mix_int8_prenorm_f32(
    const float* streams_f32, const void* hc_norm_w, const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc, const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    return es_gr_mix_int8_impl(streams_f32, hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, true, stream);
}

es_status_t es_gr_apply_down_up_int8_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32, const void* next_hc_norm_w,
    const int8_t* down_i8, const void* down_sc, const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc, float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 || !down_i8 || !down_sc || !up_i8 || !up_sc || !mixed_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) return ES_ERR_INVALID_ARG;
    if (inject_i8 && post_out && !inject_sc) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    int32_t total_m = lowrank + (inject_i8 && post_out ? hc_mult : 0);
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    if (rows >= 1 && rows <= GR_FUSED_VERIFY_MAX_ROWS && hc_mult == GR_INT8_SPLIT_K && (hidden_dim & 127) == 0 &&
        hidden_dim <= 2560 && k_hc <= GR_DECODE_MAX_K && lowrank <= 512 && total_m <= GR_DECODE_MAX_M)
        return gr_apply_down_up_fast_impl<false>(streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i8, down_sc, up_i8, up_sc, inject_i8, inject_sc, nullptr,
            rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, total_m, cu_stream);
    es_status_t st = es_gr_apply_and_norm_quant_int8_f32(
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, rms_eps, rows, hidden_dim, hc_mult, stream);
    if (st != ES_OK) return st;
    return es_gr_mix_int8_prenorm_f32(streams_f32, next_hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream);
}

es_status_t es_gr_apply_down_up_int8_f16inj_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32, const void* next_hc_norm_w,
    const int8_t* down_i8, const void* down_sc, const int8_t* up_i8, const void* up_sc, const void* inject_f16,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 || !down_i8 || !down_sc || !up_i8 || !up_sc || !mixed_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const bool do_post = (inject_f16 != nullptr && post_out != nullptr);
    int32_t total_m = lowrank + (do_post ? hc_mult : 0);
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    if (rows >= 1 && rows <= GR_FUSED_VERIFY_MAX_ROWS && hc_mult == GR_INT8_SPLIT_K && (hidden_dim & 127) == 0 &&
        hidden_dim <= 2560 && k_hc <= GR_DECODE_MAX_K && lowrank <= 512 && total_m <= GR_DECODE_MAX_M)
        return gr_apply_down_up_fast_impl<true>(streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i8, down_sc, up_i8, up_sc, nullptr, nullptr, inject_f16,
            rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, total_m, cu_stream);
    es_status_t st = es_gr_apply_and_norm_quant_int8_f32(
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w, rms_eps, rows, hidden_dim, hc_mult, stream);
    if (st != ES_OK) return st;
    st = es_gr_mix_int8_prenorm_f32(streams_f32, next_hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        nullptr, nullptr, rms_eps, nullptr, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, stream);
    if (st != ES_OK) return st;
    if (do_post && launch_kernel_pdl(gr_exact_inject_f16_from_streams_kernel, dim3((unsigned)rows), dim3(128u), 0, cu_stream,
            streams_f32, (const half*)next_hc_norm_w, (const half*)inject_f16,
            post_out, rows, hidden_dim, hc_mult, rms_eps) != cudaSuccess) return ES_ERR_CUDA;
    return ES_OK;
}

es_status_t es_gr_apply_down_up_int4_fwht_f16inj_decode_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w,
    const uint8_t* down_i4, const void* down_sc,
    const uint8_t* up_i4, const void* up_sc,
    const void* inject_f16,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 || !down_i4 || !down_sc ||
        !up_i4 || !up_sc || !mixed_f16 || hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    if (gr_device_supports_pdl() &&
        rows == 1 && hidden_dim == 2560 && hc_mult == 4 && lowrank == 320 &&
        ((reinterpret_cast<uintptr_t>(down_i4) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(up_i4) & 15) == 0))
    {
        cudaStream_t cu_stream = (cudaStream_t)stream;
        GrStaticBufs bufs = get_gr_static_bufs(cu_stream);
        if (!gr_static_bufs_valid(bufs)) return ES_ERR_CUDA;
        const bool do_post = (inject_f16 != nullptr && post_out != nullptr);
        const int32_t total_m = lowrank + (do_post ? hc_mult : 0);
        cudaError_t err = launch_int4_cluster_and_up(
            streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
            (const half*)next_hc_norm_w, down_i4, (const half*)down_sc,
            up_i4, (const half*)up_sc, (const half*)inject_f16,
            rms_eps, post_out, (float*)dots_f32, (half*)mixed_f16,
            total_m, bufs, cu_stream);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    return es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32(
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
        down_i4, down_sc, up_i4, up_sc, inject_f16,
        rms_eps, post_out, mixed_f16, dots_f32,
        rows, hidden_dim, hc_mult, lowrank, stream);
}

}  // extern "C"
