#include "gr_mix_common.cuh"
#include <type_traits>

namespace {

__device__ __forceinline__ void gr_norm8_apply_weight(
    float4 sv0, float4 sv1, const half* __restrict__ nw_ptr, int d8_idx,
    bool vec8_nw, bool use_ldg, float rmr, float (&v)[8])
{
    if (nw_ptr) {
        if (vec8_nw) {
            uint4 nv = use_ldg
                ? __ldg(reinterpret_cast<const uint4*>(nw_ptr) + d8_idx)
                : reinterpret_cast<const uint4*>(nw_ptr)[d8_idx];
            float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
            float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
            float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
            float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
            v[0] = sv0.x * rmr * (1.0f + n0.x);
            v[1] = sv0.y * rmr * (1.0f + n0.y);
            v[2] = sv0.z * rmr * (1.0f + n1.x);
            v[3] = sv0.w * rmr * (1.0f + n1.y);
            v[4] = sv1.x * rmr * (1.0f + n2.x);
            v[5] = sv1.y * rmr * (1.0f + n2.y);
            v[6] = sv1.z * rmr * (1.0f + n3.x);
            v[7] = sv1.w * rmr * (1.0f + n3.y);
        } else {
            int d0 = d8_idx << 3;
            v[0] = sv0.x * rmr * (1.0f + __half2float(nw_ptr[d0 + 0]));
            v[1] = sv0.y * rmr * (1.0f + __half2float(nw_ptr[d0 + 1]));
            v[2] = sv0.z * rmr * (1.0f + __half2float(nw_ptr[d0 + 2]));
            v[3] = sv0.w * rmr * (1.0f + __half2float(nw_ptr[d0 + 3]));
            v[4] = sv1.x * rmr * (1.0f + __half2float(nw_ptr[d0 + 4]));
            v[5] = sv1.y * rmr * (1.0f + __half2float(nw_ptr[d0 + 5]));
            v[6] = sv1.z * rmr * (1.0f + __half2float(nw_ptr[d0 + 6]));
            v[7] = sv1.w * rmr * (1.0f + __half2float(nw_ptr[d0 + 7]));
        }
    } else {
        v[0] = sv0.x * rmr; v[1] = sv0.y * rmr; v[2] = sv0.z * rmr; v[3] = sv0.w * rmr;
        v[4] = sv1.x * rmr; v[5] = sv1.y * rmr; v[6] = sv1.z * rmr; v[7] = sv1.w * rmr;
    }
}

__device__ __forceinline__ void gr_store_f16_8(half* __restrict__ dst_f16, int d8_idx, const float (&v)[8]) {
    half2 h0 = __floats2half2_rn(v[0], v[1]);
    half2 h1 = __floats2half2_rn(v[2], v[3]);
    half2 h2 = __floats2half2_rn(v[4], v[5]);
    half2 h3 = __floats2half2_rn(v[6], v[7]);
    uint4 out_h;
    out_h.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_h.y = *reinterpret_cast<const uint32_t*>(&h1);
    out_h.z = *reinterpret_cast<const uint32_t*>(&h2);
    out_h.w = *reinterpret_cast<const uint32_t*>(&h3);
    reinterpret_cast<uint4*>(dst_f16)[d8_idx] = out_h;
}

__device__ __forceinline__ void gr_quant128_halfwarp(
    const float (&v)[8], bool valid_g, int hlane, int g_out_idx,
    int4* __restrict__ dst_i8_u4, half* __restrict__ dst_sc_h, float* __restrict__ dst_sc_f)
{
    float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
    float amax = fmaxf(m0, m1);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
    float sc_f = __half2float(sc_h);
    float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (valid_g && hlane == 0) {
        if (dst_sc_h) dst_sc_h[g_out_idx] = sc_h;
        if (dst_sc_f) dst_sc_f[g_out_idx] = sc_f;
    }

    uint32_t q0 = gr_quant4_i8(v[0], v[1], v[2], v[3], inv_sc);
    uint32_t q1 = gr_quant4_i8(v[4], v[5], v[6], v[7], inv_sc);
    uint32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
    uint32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, q1, 1);
    if (valid_g && ((hlane & 1) == 0)) {
        dst_i8_u4[(g_out_idx << 3) + (hlane >> 1)] = make_int4((int)q0, (int)q1, (int)q2, (int)q3);
    }
}

__device__ __forceinline__ void gr_load_norm_quant128_group(
    const float* __restrict__ s_ptr, const half* __restrict__ nw_ptr,
    bool vec8_src, float rmr, int g_local, int hlane, bool valid_g,
    half* __restrict__ dst_f16, int4* __restrict__ dst_i8_u4, half* __restrict__ dst_sc)
{
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_g) {
        int d8_idx = (g_local << 4) + hlane;
        if (vec8_src) {
            const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
            gr_norm8_apply_weight(s4[d8_idx << 1], s4[(d8_idx << 1) + 1], nw_ptr, d8_idx, true, false, rmr, v);
        } else {
            int d0 = d8_idx << 3;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float nw = nw_ptr ? (1.0f + __half2float(nw_ptr[d0 + u])) : 1.0f;
                v[u] = s_ptr[d0 + u] * rmr * nw;
            }
        }
        gr_store_f16_8(dst_f16, d8_idx, v);
    }
    gr_quant128_halfwarp(v, valid_g, hlane, g_local, dst_i8_u4, dst_sc, nullptr);
}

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

    gr_pdl_wait();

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

    float total_sq = gr_block_sum(sq, sh_warps, NUM_WARPS);
    float rmr = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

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

    gr_pdl_wait();

    float pw = prev_post_f32[(int64_t)r * hc_mult + h];
    float4 sv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int d8_idx = (half_warp << 4) + hlane;
    float sq = 0.0f;

    if (valid_g) {
        if (vec4_s && vec8_sub) {
            float4* s4 = reinterpret_cast<float4*>(s_ptr);
            sv0 = s4[d8_idx << 1];
            sv1 = s4[(d8_idx << 1) + 1];
            uint4 sub_u4 = reinterpret_cast<const uint4*>(sub_ptr)[d8_idx];
            float2 sb0 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.x));
            float2 sb1 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.y));
            float2 sb2 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.z));
            float2 sb3 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.w));
            sv0.x = fmaf(pw, sb0.x, sv0.x); sv0.y = fmaf(pw, sb0.y, sv0.y);
            sv0.z = fmaf(pw, sb1.x, sv0.z); sv0.w = fmaf(pw, sb1.y, sv0.w);
            sv1.x = fmaf(pw, sb2.x, sv1.x); sv1.y = fmaf(pw, sb2.y, sv1.y);
            sv1.z = fmaf(pw, sb3.x, sv1.z); sv1.w = fmaf(pw, sb3.y, sv1.w);
            s4[d8_idx << 1] = sv0;
            s4[(d8_idx << 1) + 1] = sv1;
        } else {
            int d0 = d8_idx << 3;
            sv0.x = fmaf(pw, __half2float(sub_ptr[d0 + 0]), s_ptr[d0 + 0]); s_ptr[d0 + 0] = sv0.x;
            sv0.y = fmaf(pw, __half2float(sub_ptr[d0 + 1]), s_ptr[d0 + 1]); s_ptr[d0 + 1] = sv0.y;
            sv0.z = fmaf(pw, __half2float(sub_ptr[d0 + 2]), s_ptr[d0 + 2]); s_ptr[d0 + 2] = sv0.z;
            sv0.w = fmaf(pw, __half2float(sub_ptr[d0 + 3]), s_ptr[d0 + 3]); s_ptr[d0 + 3] = sv0.w;
            sv1.x = fmaf(pw, __half2float(sub_ptr[d0 + 4]), s_ptr[d0 + 4]); s_ptr[d0 + 4] = sv1.x;
            sv1.y = fmaf(pw, __half2float(sub_ptr[d0 + 5]), s_ptr[d0 + 5]); s_ptr[d0 + 5] = sv1.y;
            sv1.z = fmaf(pw, __half2float(sub_ptr[d0 + 6]), s_ptr[d0 + 6]); s_ptr[d0 + 6] = sv1.z;
            sv1.w = fmaf(pw, __half2float(sub_ptr[d0 + 7]), s_ptr[d0 + 7]); s_ptr[d0 + 7] = sv1.w;
        }
        sq = fmaf(sv0.x, sv0.x, fmaf(sv0.y, sv0.y, fmaf(sv0.z, sv0.z, fmaf(sv0.w, sv0.w,
             fmaf(sv1.x, sv1.x, fmaf(sv1.y, sv1.y, fmaf(sv1.z, sv1.z, sv1.w * sv1.w)))))));
    }

    float total_sq = gr_block_sum(sq, sh_warps, NUM_WARPS);
    float rmr = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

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

    gr_pdl_wait();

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
                    for (int c = c0; c < c_end; c += 32) {
                        uint4 wv = __ldg(w8 + c);
                        float2 wf0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                        float2 wf1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                        float2 wf2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
                        float2 wf3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            if (rr < r_count) {
                                uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                                    bufs.norm_s_f16 + (int64_t)(r_base + rr) * k_dim) + c);
                                float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                                float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                                float2 sf2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
                                float2 sf3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
                                f_acc[rr] = fmaf(sf0.x, wf0.x, fmaf(sf0.y, wf0.y, fmaf(sf1.x, wf1.x, fmaf(sf1.y, wf1.y,
                                            fmaf(sf2.x, wf2.x, fmaf(sf2.y, wf2.y, fmaf(sf3.x, wf3.x, fmaf(sf3.y, wf3.y, f_acc[rr]))))))));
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

            if constexpr (R_TILE == 1) {
                const int4* s16 = reinterpret_cast<const int4*>(bufs.norm_s_i8 + (int64_t)r_base * GR_DECODE_MAX_K);
                const half* s_sc_row = bufs.norm_s_sc + (int64_t)r_base * GR_DECODE_MAX_GROUPS;
                float acc = 0.0f;
                int g = g0;
                if (has_pre1) {
                    int4 wv0 = pre_wv0;
                    int4 wv1 = pre_wv1;
                    for (; g + 12 < g_end; g += 8) {
                        int4 nxt0 = __ldcs(w16 + ((g + 8) << 3) + glane);
                        int4 nxt1 = __ldcs(w16 + ((g + 12) << 3) + glane);
                        {
                            int4 sv0 = __ldg(s16 + (g << 3) + glane);
                            int id0 = __dp4a(sv0.x, wv0.x, 0);
                            id0 = __dp4a(sv0.y, wv0.y, id0);
                            id0 = __dp4a(sv0.z, wv0.z, id0);
                            id0 = __dp4a(sv0.w, wv0.w, id0);
                            float sc0 = __half2float(gr_ldg_half(s_sc_row + g)) * __half2float(gr_ldg_half(w_sc_row + g));
                            acc = fmaf((float)id0, sc0, acc);
                        }
                        {
                            int4 sv1 = __ldg(s16 + ((g + 4) << 3) + glane);
                            int id1 = __dp4a(sv1.x, wv1.x, 0);
                            id1 = __dp4a(sv1.y, wv1.y, id1);
                            id1 = __dp4a(sv1.z, wv1.z, id1);
                            id1 = __dp4a(sv1.w, wv1.w, id1);
                            float sc1 = __half2float(gr_ldg_half(s_sc_row + g + 4)) * __half2float(gr_ldg_half(w_sc_row + g + 4));
                            acc = fmaf((float)id1, sc1, acc);
                        }
                        wv0 = nxt0;
                        wv1 = nxt1;
                    }
                    {
                        int4 sv0 = __ldg(s16 + (g << 3) + glane);
                        int id0 = __dp4a(sv0.x, wv0.x, 0);
                        id0 = __dp4a(sv0.y, wv0.y, id0);
                        id0 = __dp4a(sv0.z, wv0.z, id0);
                        id0 = __dp4a(sv0.w, wv0.w, id0);
                        float sc0 = __half2float(gr_ldg_half(s_sc_row + g)) * __half2float(gr_ldg_half(w_sc_row + g));
                        acc = fmaf((float)id0, sc0, acc);
                    }
                    {
                        int4 sv1 = __ldg(s16 + ((g + 4) << 3) + glane);
                        int id1 = __dp4a(sv1.x, wv1.x, 0);
                        id1 = __dp4a(sv1.y, wv1.y, id1);
                        id1 = __dp4a(sv1.z, wv1.z, id1);
                        id1 = __dp4a(sv1.w, wv1.w, id1);
                        float sc1 = __half2float(gr_ldg_half(s_sc_row + g + 4)) * __half2float(gr_ldg_half(w_sc_row + g + 4));
                        acc = fmaf((float)id1, sc1, acc);
                    }
                    g += 8;
                } else if (has_pre0) {
                    int4 sv0 = __ldg(s16 + (g << 3) + glane);
                    int id0 = __dp4a(sv0.x, pre_wv0.x, 0);
                    id0 = __dp4a(sv0.y, pre_wv0.y, id0);
                    id0 = __dp4a(sv0.z, pre_wv0.z, id0);
                    id0 = __dp4a(sv0.w, pre_wv0.w, id0);
                    float sc0 = __half2float(gr_ldg_half(s_sc_row + g)) * __half2float(gr_ldg_half(w_sc_row + g));
                    acc = fmaf((float)id0, sc0, acc);
                    g += 4;
                }
                for (; g < g_end; g += 4) {
                    int4 wv0 = __ldcs(w16 + (g << 3) + glane);
                    int4 sv0 = __ldg(s16 + (g << 3) + glane);
                    int id0 = __dp4a(sv0.x, wv0.x, 0);
                    id0 = __dp4a(sv0.y, wv0.y, id0);
                    id0 = __dp4a(sv0.z, wv0.z, id0);
                    id0 = __dp4a(sv0.w, wv0.w, id0);
                    float sc0 = __half2float(gr_ldg_half(s_sc_row + g)) * __half2float(gr_ldg_half(w_sc_row + g));
                    acc = fmaf((float)id0, sc0, acc);
                }
                f_acc[0] = acc;
            } else {
                int g = g0;
                if (has_pre1) {
                    int4 wv0 = pre_wv0;
                    int4 wv1 = pre_wv1;
                    for (; g + 12 < g_end; g += 8) {
                        int4 nxt0 = __ldcs(w16 + ((g + 8) << 3) + glane);
                        int4 nxt1 = __ldcs(w16 + ((g + 12) << 3) + glane);
                        float wsc0 = __half2float(gr_ldg_half(w_sc_row + g));
                        float wsc1 = __half2float(gr_ldg_half(w_sc_row + g + 4));
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            if (rr < r_count) {
                                const int4* s16 = reinterpret_cast<const int4*>(
                                    bufs.norm_s_i8 + (int64_t)(r_base + rr) * GR_DECODE_MAX_K);
                                const half* s_sc_r = bufs.norm_s_sc + (int64_t)(r_base + rr) * GR_DECODE_MAX_GROUPS;
                                {
                                    int4 sv0 = __ldg(s16 + (g << 3) + glane);
                                    int id0 = __dp4a(sv0.x, wv0.x, 0);
                                    id0 = __dp4a(sv0.y, wv0.y, id0);
                                    id0 = __dp4a(sv0.z, wv0.z, id0);
                                    id0 = __dp4a(sv0.w, wv0.w, id0);
                                    float ssc0 = __half2float(gr_ldg_half(s_sc_r + g));
                                    f_acc[rr] = fmaf((float)id0, ssc0 * wsc0, f_acc[rr]);
                                }
                                {
                                    int4 sv1 = __ldg(s16 + ((g + 4) << 3) + glane);
                                    int id1 = __dp4a(sv1.x, wv1.x, 0);
                                    id1 = __dp4a(sv1.y, wv1.y, id1);
                                    id1 = __dp4a(sv1.z, wv1.z, id1);
                                    id1 = __dp4a(sv1.w, wv1.w, id1);
                                    float ssc1 = __half2float(gr_ldg_half(s_sc_r + g + 4));
                                    f_acc[rr] = fmaf((float)id1, ssc1 * wsc1, f_acc[rr]);
                                }
                            }
                        }
                        wv0 = nxt0;
                        wv1 = nxt1;
                    }
                    float wsc0 = __half2float(gr_ldg_half(w_sc_row + g));
                    float wsc1 = __half2float(gr_ldg_half(w_sc_row + g + 4));
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr) {
                        if (rr < r_count) {
                            const int4* s16 = reinterpret_cast<const int4*>(
                                bufs.norm_s_i8 + (int64_t)(r_base + rr) * GR_DECODE_MAX_K);
                            const half* s_sc_r = bufs.norm_s_sc + (int64_t)(r_base + rr) * GR_DECODE_MAX_GROUPS;
                            {
                                int4 sv0 = __ldg(s16 + (g << 3) + glane);
                                int id0 = __dp4a(sv0.x, wv0.x, 0);
                                id0 = __dp4a(sv0.y, wv0.y, id0);
                                id0 = __dp4a(sv0.z, wv0.z, id0);
                                id0 = __dp4a(sv0.w, wv0.w, id0);
                                float ssc0 = __half2float(gr_ldg_half(s_sc_r + g));
                                f_acc[rr] = fmaf((float)id0, ssc0 * wsc0, f_acc[rr]);
                            }
                            {
                                int4 sv1 = __ldg(s16 + ((g + 4) << 3) + glane);
                                int id1 = __dp4a(sv1.x, wv1.x, 0);
                                id1 = __dp4a(sv1.y, wv1.y, id1);
                                id1 = __dp4a(sv1.z, wv1.z, id1);
                                id1 = __dp4a(sv1.w, wv1.w, id1);
                                float ssc1 = __half2float(gr_ldg_half(s_sc_r + g + 4));
                                f_acc[rr] = fmaf((float)id1, ssc1 * wsc1, f_acc[rr]);
                            }
                        }
                    }
                    g += 8;
                } else if (has_pre0) {
                    float wsc = __half2float(gr_ldg_half(w_sc_row + g));
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr) {
                        if (rr < r_count) {
                            const int4* s16 = reinterpret_cast<const int4*>(
                                bufs.norm_s_i8 + (int64_t)(r_base + rr) * GR_DECODE_MAX_K);
                            int4 sv0 = __ldg(s16 + (g << 3) + glane);
                            int id0 = __dp4a(sv0.x, pre_wv0.x, 0);
                            id0 = __dp4a(sv0.y, pre_wv0.y, id0);
                            id0 = __dp4a(sv0.z, pre_wv0.z, id0);
                            id0 = __dp4a(sv0.w, pre_wv0.w, id0);
                            float ssc = __half2float(gr_ldg_half(
                                bufs.norm_s_sc + (int64_t)(r_base + rr) * GR_DECODE_MAX_GROUPS + g));
                            f_acc[rr] = fmaf((float)id0, ssc * wsc, f_acc[rr]);
                        }
                    }
                    g += 4;
                }
                for (; g < g_end; g += 4) {
                    int4 wv0 = __ldcs(w16 + (g << 3) + glane);
                    float wsc = __half2float(gr_ldg_half(w_sc_row + g));
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr) {
                        if (rr < r_count) {
                            const int4* s16 = reinterpret_cast<const int4*>(
                                bufs.norm_s_i8 + (int64_t)(r_base + rr) * GR_DECODE_MAX_K);
                            int4 sv0 = __ldg(s16 + (g << 3) + glane);
                            int id0 = __dp4a(sv0.x, wv0.x, 0);
                            id0 = __dp4a(sv0.y, wv0.y, id0);
                            id0 = __dp4a(sv0.z, wv0.z, id0);
                            id0 = __dp4a(sv0.w, wv0.w, id0);
                            float ssc = __half2float(gr_ldg_half(
                                bufs.norm_s_sc + (int64_t)(r_base + rr) * GR_DECODE_MAX_GROUPS + g));
                            f_acc[rr] = fmaf((float)id0, ssc * wsc, f_acc[rr]);
                        }
                    }
                }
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

template <int R_TILE, int SH_T_CAP, int SPLIT_K, bool UPDATE_STREAMS = false>
__global__ __launch_bounds__(128, (R_TILE <= 2) ? 8 : 4) void gr_mix_up_int8_decode_v2_kernel(
    const int8_t* __restrict__ up_i8,
    const half* __restrict__ up_sc,
    const half* __restrict__ t_f16_in,
    const float* __restrict__ down_partials_in,
    float* __restrict__ post_out,
    float* __restrict__ t_out,
    float* __restrict__ inject_f32_out,
    const half* __restrict__ norm_s_f16_in,
    half* __restrict__ mixed_f16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    int32_t total_m,
    float* __restrict__ streams_f32_upd = nullptr,
    const half* __restrict__ sub_f16_upd = nullptr,
    const float* __restrict__ prev_post_upd = nullptr)
{
    __shared__ alignas(16) int8_t sh_t[R_TILE][SH_T_CAP];
    __shared__ float sh_t_sc[R_TILE];
    __shared__ float sh_mix[4][R_TILE][8];
    __shared__ float sh_wmax[4];

    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_base = (int)blockIdx.y * R_TILE;
    int r_count = rows - r_base;
    if (r_count > R_TILE) r_count = R_TILE;
    float inv_hc = 1.0f / (float)hc_mult;

    int d_blk = (int)blockIdx.x;
    int d_tile = d_blk >> 1;
    int d_half = (d_blk & 1) << 3;
    int d_base = d_blk << 3;
    int d_sub = lane & 7;
    int d_local = d_half + d_sub;
    int k_grp = lane >> 3;
    int d = d_base + d_sub;
    bool valid_d = (d < hidden_dim);
    bool repacked = ((hidden_dim & 15) == 0) && ((lowrank & 15) == 0);
    bool repacked_vec16 = repacked && ((reinterpret_cast<uintptr_t>(up_i8) & 15) == 0);

    // Preload first up_i8 tile BEFORE gr_pdl_wait() on SM90+ (PDL) so GDDR7 latency
    // overlaps with down tail completion and the down_partials reduction preamble.
    int4 pre_u0 = make_int4(0, 0, 0, 0);
    int4 pre_u1 = make_int4(0, 0, 0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (R_TILE <= 8 && SH_T_CAP <= 512) {
        if (repacked_vec16 && warp < hc_mult && (lowrank >> 4) >= 8) {
            int hd16 = hidden_dim >> 4;
            int lr16 = lowrank >> 4;
            const int4* u16_base = reinterpret_cast<const int4*>(up_i8);
            const int4* tile0 = u16_base + (((int64_t)warp * hd16 + d_tile) * lr16) * 16;
            pre_u0 = __ldcs(tile0 + (0 + k_grp) * 16 + d_local);
            pre_u1 = __ldcs(tile0 + (4 + k_grp) * 16 + d_local);
        }
    }
#endif

    gr_pdl_wait();

    // Reduce down_partials (or direct quantize of t_f16) into sh_t.
    {
        int lowrank_pad = (lowrank + 15) & ~15;
        if (lowrank_pad > SH_T_CAP) lowrank_pad = SH_T_CAP;
        if (down_partials_in != nullptr) {
            if constexpr (R_TILE == 1 && SH_T_CAP <= 512) {
                int r = r_base;
                int64_t row_part_off = (int64_t)r * SPLIT_K * total_m;
                float tv[4];
                float local_max = 0.0f;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int i = tid + (it << 7);
                    if (i < lowrank) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < SPLIT_K; ++s) {
                            dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                        }
                        float scaled = dot * inv_hc;
                        float t_val = scaled / (1.0f + __expf(-scaled));
                        tv[it] = t_val;
                        local_max = fmaxf(local_max, fabsf(t_val));
                        if (blockIdx.x == 0 && t_out) {
                            t_out[(int64_t)r * lowrank + i] = t_val;
                        }
                    } else {
                        tv[it] = 0.0f;
                    }
                }
                local_max = gr_warp_max(local_max);
                if (lane == 0) {
                    sh_wmax[warp] = local_max;
                }
                __syncthreads();
                float block_max = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
                half sc_h = __float2half_rn(block_max * (1.0f / 127.0f));
                float t_sc = __half2float(sc_h);
                float inv_t_sc = (t_sc > 0.0f) ? (1.0f / t_sc) : 0.0f;
                if (tid == 0) {
                    sh_t_sc[0] = t_sc;
                }
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int i = tid + (it << 7);
                    if (i < lowrank_pad) {
                        sh_t[0][i] = (i < lowrank) ? gr_quant1_i8(tv[it], inv_t_sc) : (int8_t)0;
                    }
                }
                if (blockIdx.x == 0 && warp == 0 && total_m > lowrank) {
                    int n_inj = total_m - lowrank;
                    for (int h_idx = lane; h_idx < n_inj; h_idx += 32) {
                        int j = lowrank + h_idx;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < SPLIT_K; ++s) {
                            dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + j);
                        }
                        float scaled = dot * inv_hc;
                        float p_val = 2.0f / (1.0f + __expf(-scaled));
                        if (inject_f32_out) {
                            inject_f32_out[(int64_t)r * GR_DECODE_MAX_HC + h_idx] = p_val;
                        }
                        if (post_out) {
                            post_out[(int64_t)r * hc_mult + h_idx] = p_val;
                        }
                    }
                }
            } else {
                for (int rr = warp; rr < r_count; rr += 4) {
                    int r = r_base + rr;
                    int64_t row_part_off = (int64_t)r * SPLIT_K * total_m;
                    if constexpr (SH_T_CAP <= 512) {
                        float tv[16];
                        float local_max = 0.0f;
                        #pragma unroll
                        for (int it = 0; it < 16; ++it) {
                            int i = lane + (it << 5);
                            if (i < lowrank) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (int s = 0; s < SPLIT_K; ++s) {
                                    dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                                }
                                float scaled = dot * inv_hc;
                                float t_val = scaled / (1.0f + __expf(-scaled));
                                tv[it] = t_val;
                                local_max = fmaxf(local_max, fabsf(t_val));
                                if (blockIdx.x == 0 && t_out) {
                                    t_out[(int64_t)r * lowrank + i] = t_val;
                                }
                            } else {
                                tv[it] = 0.0f;
                            }
                        }
                        local_max = gr_warp_max(local_max);
                        half sc_h = __float2half_rn(local_max * (1.0f / 127.0f));
                        float t_sc = __half2float(sc_h);
                        float inv_t_sc = (t_sc > 0.0f) ? (1.0f / t_sc) : 0.0f;
                        if (lane == 0) {
                            sh_t_sc[rr] = t_sc;
                        }
                        #pragma unroll
                        for (int it = 0; it < 16; ++it) {
                            int i = lane + (it << 5);
                            if (i < lowrank_pad) {
                                sh_t[rr][i] = (i < lowrank) ? gr_quant1_i8(tv[it], inv_t_sc) : (int8_t)0;
                            }
                        }
                    } else {
                        float local_max = 0.0f;
                        for (int i = lane; i < lowrank; i += 32) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < SPLIT_K; ++s) {
                                dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                            }
                            float scaled = dot * inv_hc;
                            float t_val = scaled / (1.0f + __expf(-scaled));
                            local_max = fmaxf(local_max, fabsf(t_val));
                            if (blockIdx.x == 0 && t_out) {
                                t_out[(int64_t)r * lowrank + i] = t_val;
                            }
                        }
                        local_max = gr_warp_max(local_max);
                        half sc_h = __float2half_rn(local_max * (1.0f / 127.0f));
                        float t_sc = __half2float(sc_h);
                        float inv_t_sc = (t_sc > 0.0f) ? (1.0f / t_sc) : 0.0f;
                        if (lane == 0) {
                            sh_t_sc[rr] = t_sc;
                        }
                        for (int i = lane; i < lowrank_pad; i += 32) {
                            if (i < lowrank) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (int s = 0; s < SPLIT_K; ++s) {
                                    dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                                }
                                float scaled = dot * inv_hc;
                                float t_val = scaled / (1.0f + __expf(-scaled));
                                sh_t[rr][i] = gr_quant1_i8(t_val, inv_t_sc);
                            } else {
                                sh_t[rr][i] = (int8_t)0;
                            }
                        }
                    }
                    if (blockIdx.x == 0 && total_m > lowrank) {
                        int n_inj = total_m - lowrank;
                        for (int h_idx = lane; h_idx < n_inj; h_idx += 32) {
                            int j = lowrank + h_idx;
                            float dot = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < SPLIT_K; ++s) {
                                dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + j);
                            }
                            float scaled = dot * inv_hc;
                            float p_val = 2.0f / (1.0f + __expf(-scaled));
                            if (inject_f32_out) {
                                inject_f32_out[(int64_t)r * GR_DECODE_MAX_HC + h_idx] = p_val;
                            }
                            if (post_out) {
                                post_out[(int64_t)r * hc_mult + h_idx] = p_val;
                            }
                        }
                    }
                }
            }
        } else {
            const half* t_base_ptr = t_f16_in;
            for (int rr = warp; rr < r_count; rr += 4) {
                const half* t_src = t_base_ptr + (int64_t)(r_base + rr) * lowrank;
                float local_max = 0.0f;
                for (int i = lane; i < lowrank; i += 32) {
                    local_max = fmaxf(local_max, fabsf(__half2float(gr_ldg_half(t_src + i))));
                }
                local_max = gr_warp_max(local_max);
                half sc_h = __float2half_rn(local_max * (1.0f / 127.0f));
                float t_sc = __half2float(sc_h);
                float inv_t_sc = (t_sc > 0.0f) ? (1.0f / t_sc) : 0.0f;
                if (lane == 0) {
                    sh_t_sc[rr] = t_sc;
                }
                for (int i = lane; i < lowrank_pad; i += 32) {
                    sh_t[rr][i] = (i < lowrank) ? gr_quant1_i8(__half2float(gr_ldg_half(t_src + i)), inv_t_sc) : (int8_t)0;
                }
            }
        }
    }
    __syncthreads();

    // 8 outputs/CTA: 4 k-groups (lane >> 3) x 8 consecutive outputs (lane & 7) per warp.
    // 8 contiguous int4 loads per k-group = 128B full cache-line coalescing, 2x CTA count for SM saturation.
    if (k_grp == 0) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) {
                sh_mix[warp][rr][d_sub] = 0.0f;
            }
        }
    }

    if (repacked_vec16) {
        int hd16 = hidden_dim >> 4;
        int lr16 = lowrank >> 4;
        const int4* u16_base = reinterpret_cast<const int4*>(up_i8);

        for (int32_t h = warp; h < hc_mult; h += 4) {
            const int4* tile_ptr = u16_base + (((int64_t)h * hd16 + d_tile) * lr16) * 16;
            int idot[R_TILE];
            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                idot[rr] = 0;
            }

            int kt = 0;
            if constexpr (R_TILE <= 8 && SH_T_CAP <= 512) {
                if (lr16 >= 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                    int4 cur0 = (h == warp) ? pre_u0 : __ldcs(tile_ptr + (0 + k_grp) * 16 + d_local);
                    int4 cur1 = (h == warp) ? pre_u1 : __ldcs(tile_ptr + (4 + k_grp) * 16 + d_local);
#else
                    (void)pre_u0; (void)pre_u1;
                    int4 cur0 = __ldcs(tile_ptr + (0 + k_grp) * 16 + d_local);
                    int4 cur1 = __ldcs(tile_ptr + (4 + k_grp) * 16 + d_local);
#endif
                    auto accum_k8 = [&](int k_idx, const int4& w0, const int4& w1) {
                        constexpr int PASS_R = (R_TILE > 4) ? 4 : R_TILE;
                        #pragma unroll
                        for (int rb = 0; rb < R_TILE; rb += PASS_R) {
                            #pragma unroll
                            for (int u = 0; u < PASS_R; ++u) {
                                const int rr = rb + u;
                                if (rr < r_count) {
                                    const int4* t16 = reinterpret_cast<const int4*>(sh_t[rr]);
                                    int acc = idot[rr];
                                    int4 tv0 = t16[k_idx + k_grp + 0];
                                    acc = __dp4a(tv0.x, w0.x, acc); acc = __dp4a(tv0.y, w0.y, acc);
                                    acc = __dp4a(tv0.z, w0.z, acc); acc = __dp4a(tv0.w, w0.w, acc);
                                    int4 tv1 = t16[k_idx + k_grp + 4];
                                    acc = __dp4a(tv1.x, w1.x, acc); acc = __dp4a(tv1.y, w1.y, acc);
                                    acc = __dp4a(tv1.z, w1.z, acc); acc = __dp4a(tv1.w, w1.w, acc);
                                    idot[rr] = acc;
                                }
                            }
                        }
                    };
                    for (; kt + 15 < lr16; kt += 8) {
                        int4 nxt0 = __ldcs(tile_ptr + (kt + 8 + k_grp) * 16 + d_local);
                        int4 nxt1 = __ldcs(tile_ptr + (kt + 12 + k_grp) * 16 + d_local);
                        accum_k8(kt, cur0, cur1);
                        cur0 = nxt0;
                        cur1 = nxt1;
                    }
                    accum_k8(kt, cur0, cur1);
                    kt += 8;
                }
            }
            for (; kt + 3 < lr16; kt += 4) {
                int4 uv = __ldcs(tile_ptr + (kt + k_grp) * 16 + d_local);
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        const int4* t16 = reinterpret_cast<const int4*>(sh_t[rr]);
                        int4 tv = t16[kt + k_grp];
                        int acc = idot[rr];
                        acc = __dp4a(tv.x, uv.x, acc);
                        acc = __dp4a(tv.y, uv.y, acc);
                        acc = __dp4a(tv.z, uv.z, acc);
                        acc = __dp4a(tv.w, uv.w, acc);
                        idot[rr] = acc;
                    }
                }
            }
            if (kt + k_grp < lr16) {
                int4 uv = __ldcs(tile_ptr + (kt + k_grp) * 16 + d_local);
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        const int4* t16 = reinterpret_cast<const int4*>(sh_t[rr]);
                        int4 tv = t16[kt + k_grp];
                        int acc = idot[rr];
                        acc = __dp4a(tv.x, uv.x, acc);
                        acc = __dp4a(tv.y, uv.y, acc);
                        acc = __dp4a(tv.z, uv.z, acc);
                        acc = __dp4a(tv.w, uv.w, acc);
                        idot[rr] = acc;
                    }
                }
            }

            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                if (rr < r_count) {
                    idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 16);
                    idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 8);
                }
            }
            if (k_grp == 0) {
                const half* norm_base_ptr = norm_s_f16_in;
                int64_t row_idx = (int64_t)h * hidden_dim + d;
                float usc = __half2float(gr_ldg_half(up_sc + row_idx));
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        int r = r_base + rr;
                        if constexpr (UPDATE_STREAMS) {
                            float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                            float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + d));
                            int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                            streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                        }
                        float g_acc = (float)idot[rr] * (usc * sh_t_sc[rr]);
                        float gate = 1.0f / (1.0f + __expf(-g_acc));
                        float normed = __half2float(gr_ldg_half(
                            norm_base_ptr + (int64_t)r * hc_mult * hidden_dim + row_idx));
                        sh_mix[warp][rr][d_sub] = fmaf(gate, normed, sh_mix[warp][rr][d_sub]);
                    }
                }
            }
        }
    } else if (repacked) {
        int hd16 = hidden_dim >> 4;
        int lr16 = lowrank >> 4;
        for (int32_t h = warp; h < hc_mult; h += 4) {
            const int8_t* tile_ptr = up_i8 + ((((int64_t)h * hd16 + d_tile) * lr16) * 16) * 16;
            int idot[R_TILE];
            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                idot[rr] = 0;
            }
            for (int kt = k_grp; kt < lr16; kt += 4) {
                const int8_t* up_k = tile_ptr + ((int64_t)kt * 16 + d_local) * 16;
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        const int8_t* tk = sh_t[rr] + (kt << 4);
                        int acc = idot[rr];
                        #pragma unroll
                        for (int b = 0; b < 16; ++b) {
                            acc += (int)tk[b] * (int)up_k[b];
                        }
                        idot[rr] = acc;
                    }
                }
            }
            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                if (rr < r_count) {
                    idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 16);
                    idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 8);
                }
            }
            if (k_grp == 0) {
                const half* norm_base_ptr = norm_s_f16_in;
                int64_t row_idx = (int64_t)h * hidden_dim + d;
                float usc = __half2float(gr_ldg_half(up_sc + row_idx));
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        int r = r_base + rr;
                        if constexpr (UPDATE_STREAMS) {
                            float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                            float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + d));
                            int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                            streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                        }
                        float g_acc = (float)idot[rr] * (usc * sh_t_sc[rr]);
                        float gate = 1.0f / (1.0f + __expf(-g_acc));
                        float normed = __half2float(gr_ldg_half(
                            norm_base_ptr + (int64_t)r * hc_mult * hidden_dim + row_idx));
                        sh_mix[warp][rr][d_sub] = fmaf(gate, normed, sh_mix[warp][rr][d_sub]);
                    }
                }
            }
        }
    } else {
        for (int32_t h = warp; h < hc_mult; h += 4) {
            int idot[R_TILE];
            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                idot[rr] = 0;
            }
            int64_t row_idx = (int64_t)h * hidden_dim + d;
            if (valid_d) {
                const int8_t* up_row = up_i8 + row_idx * lowrank;
                for (int i = k_grp; i < lowrank; i += 4) {
                    int uv = (int)up_row[i];
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr) {
                        if (rr < r_count) {
                            idot[rr] += (int)sh_t[rr][i] * uv;
                        }
                    }
                }
            }
            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                if (rr < r_count) {
                    idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 16);
                    idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 8);
                }
            }
            if (valid_d && k_grp == 0) {
                const half* norm_base_ptr = norm_s_f16_in;
                float usc = __half2float(gr_ldg_half(up_sc + row_idx));
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    if (rr < r_count) {
                        int r = r_base + rr;
                        if constexpr (UPDATE_STREAMS) {
                            float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                            float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + d));
                            int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                            streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                        }
                        float g_acc = (float)idot[rr] * (usc * sh_t_sc[rr]);
                        float gate = 1.0f / (1.0f + __expf(-g_acc));
                        float normed = __half2float(gr_ldg_half(
                            norm_base_ptr + (int64_t)r * hc_mult * hidden_dim + row_idx));
                        sh_mix[warp][rr][d_sub] = fmaf(gate, normed, sh_mix[warp][rr][d_sub]);
                    }
                }
            }
        }
    }

    __syncthreads();

    if (d_base + 8 <= hidden_dim &&
        ((hidden_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(mixed_f16 + d_base) & 15) == 0)) {
        if (tid < r_count) {
            int rr = tid;
            float s0 = (sh_mix[0][rr][0] + sh_mix[1][rr][0] + sh_mix[2][rr][0] + sh_mix[3][rr][0]) * inv_hc;
            float s1 = (sh_mix[0][rr][1] + sh_mix[1][rr][1] + sh_mix[2][rr][1] + sh_mix[3][rr][1]) * inv_hc;
            float s2 = (sh_mix[0][rr][2] + sh_mix[1][rr][2] + sh_mix[2][rr][2] + sh_mix[3][rr][2]) * inv_hc;
            float s3 = (sh_mix[0][rr][3] + sh_mix[1][rr][3] + sh_mix[2][rr][3] + sh_mix[3][rr][3]) * inv_hc;
            float s4 = (sh_mix[0][rr][4] + sh_mix[1][rr][4] + sh_mix[2][rr][4] + sh_mix[3][rr][4]) * inv_hc;
            float s5 = (sh_mix[0][rr][5] + sh_mix[1][rr][5] + sh_mix[2][rr][5] + sh_mix[3][rr][5]) * inv_hc;
            float s6 = (sh_mix[0][rr][6] + sh_mix[1][rr][6] + sh_mix[2][rr][6] + sh_mix[3][rr][6]) * inv_hc;
            float s7 = (sh_mix[0][rr][7] + sh_mix[1][rr][7] + sh_mix[2][rr][7] + sh_mix[3][rr][7]) * inv_hc;
            half2 o0 = __floats2half2_rn(s0, s1);
            half2 o1 = __floats2half2_rn(s2, s3);
            half2 o2 = __floats2half2_rn(s4, s5);
            half2 o3 = __floats2half2_rn(s6, s7);
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&o0);
            out.y = *reinterpret_cast<const uint32_t*>(&o1);
            out.z = *reinterpret_cast<const uint32_t*>(&o2);
            out.w = *reinterpret_cast<const uint32_t*>(&o3);
            half* dst_ptr = mixed_f16 + (int64_t)(r_base + rr) * hidden_dim + d_base;
            *reinterpret_cast<uint4*>(dst_ptr) = out;
        }
    } else if (tid < r_count * 8) {
        int rr = tid >> 3;
        int dl = tid & 7;
        if (d_base + dl < hidden_dim) {
            float tot = sh_mix[0][rr][dl] + sh_mix[1][rr][dl] + sh_mix[2][rr][dl] + sh_mix[3][rr][dl];
            mixed_f16[(int64_t)(r_base + rr) * hidden_dim + d_base + dl] = __float2half_rn(tot * inv_hc);
        }
    }
    gr_pdl_trigger();
}

// Static device buffers for rows == 16 fused decode/verify (GR_SMALL_MAX_ROWS == 15 in gr_mix_runtime.cu).
constexpr int GR_FUSED_VERIFY_MAX_ROWS = 16;
constexpr int GR_FUSED_VERIFY_MAX_K = GR_INT8_SPLIT_K * 2560;
constexpr int GR_FUSED_VERIFY_MAX_M = 512 + GR_INT8_SPLIT_K;
__device__ alignas(16) half   g_gr_verify16_norm_s_f16[GR_FUSED_VERIFY_MAX_ROWS * GR_FUSED_VERIFY_MAX_K];
__device__ alignas(16) float  g_gr_verify16_down_partials[GR_FUSED_VERIFY_MAX_ROWS * GR_INT8_SPLIT_K * GR_FUSED_VERIFY_MAX_M];
__device__ alignas(16) float  g_gr_verify16_inject_f32[GR_FUSED_VERIFY_MAX_ROWS * GR_DECODE_MAX_HC];
__device__ alignas(16) int8_t g_gr_verify16_norm_s_i8[GR_FUSED_VERIFY_MAX_ROWS * GR_DECODE_MAX_K];
__device__ alignas(16) half   g_gr_verify16_norm_s_sc[GR_FUSED_VERIFY_MAX_ROWS * GR_DECODE_MAX_GROUPS];

static GrStaticBufs get_gr_verify16_bufs() {
    static GrStaticBufs b = []() {
        GrStaticBufs out = get_gr_static_bufs();
        void *p_norm = nullptr, *p_part = nullptr, *p_inj = nullptr, *p_i8 = nullptr, *p_sc = nullptr;
        if (cudaGetSymbolAddress(&p_norm, g_gr_verify16_norm_s_f16) == cudaSuccess) out.norm_s_f16 = reinterpret_cast<half*>(p_norm);
        if (cudaGetSymbolAddress(&p_part, g_gr_verify16_down_partials) == cudaSuccess) out.down_partials = reinterpret_cast<float*>(p_part);
        if (cudaGetSymbolAddress(&p_inj, g_gr_verify16_inject_f32) == cudaSuccess) out.inject_f32 = reinterpret_cast<float*>(p_inj);
        if (cudaGetSymbolAddress(&p_i8, g_gr_verify16_norm_s_i8) == cudaSuccess) out.norm_s_i8 = reinterpret_cast<int8_t*>(p_i8);
        if (cudaGetSymbolAddress(&p_sc, g_gr_verify16_norm_s_sc) == cudaSuccess) out.norm_s_sc = reinterpret_cast<half*>(p_sc);
        return out;
    }();
    return b;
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
    __shared__ float sh_rmr[GR_DECODE_MAX_HC];
    __shared__ float sh_warps[8];
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t k_dim = (int64_t)hc_mult * hidden_dim;
    const float* s_row = streams_f32 + (int64_t)r * k_dim;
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
template <int BLOCK_THREADS, bool EXACT_INJECT_F16 = false>
__global__ __launch_bounds__(BLOCK_THREADS, 2) void gr_apply_norm_down_int8_pdl_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32,
    const half* __restrict__ next_hc_norm_w,
    const int8_t* __restrict__ down_i8,
    const half* __restrict__ down_sc,
    const int8_t* __restrict__ inject_i8,
    const half* __restrict__ inject_sc,
    const half* __restrict__ inject_f16,
    float rms_eps,
    int32_t hidden_dim,
    int32_t hc_mult,
    int32_t lowrank,
    int32_t total_m,
    GrStaticBufs bufs)
{
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    constexpr int MAX_GROUPS_H = BLOCK_THREADS >> 4;
    __shared__ alignas(16) int8_t sh_s_i8[MAX_GROUPS_H * 128];
    __shared__ float sh_s_sc[MAX_GROUPS_H];
    __shared__ float sh_warps[NUM_WARPS];
    __shared__ alignas(16) half sh_s_f16[EXACT_INJECT_F16 ? (MAX_GROUPS_H * 128) : 1];

    const int bx = (int)blockIdx.x;
    const int n_down_blocks = (int)gridDim.x;
    const int h = (int)blockIdx.y;
    const int r = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_per_h = hidden_dim >> 7;
    const int j = bx * NUM_WARPS + warp;
    const bool valid_j = (j < total_m);
    const bool is_exact_inj = EXACT_INJECT_F16 && (j >= lowrank) && (inject_f16 != nullptr);
    const int k_dim = hc_mult * hidden_dim;
    const int num_groups = hc_mult * g_per_h;
    const int g_start = h * g_per_h;
    const int g_end = g_start + g_per_h;

    const int grp_in_warp = lane >> 3;
    const int glane = lane & 7;
    const int g0 = g_start + grp_in_warp;

    // Preload first 2 down_i8 tiles BEFORE gr_pdl_wait() so GDDR7 latency overlaps
    // with the preceding kernel's tail and the single-pass norm/quant preamble.
    const int8_t* w_row = nullptr;
    const half* w_sc_row = nullptr;
    bool vec16_ok = false;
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
        vec16_ok = ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0);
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

    gr_pdl_wait();

    // Single-pass Apply + RMSNorm + INT8 quant into sh_s_i8 / sh_s_sc (and sh_s_f16 when EXACT_INJECT_F16).
    // streams_f32 is read-only here (committed race-free in Launch 2 after gr_pdl_wait()).
    const int64_t h_off = (int64_t)h * hidden_dim;
    const int64_t offset = (int64_t)r * k_dim + h_off;
    const float* s_ptr = streams_f32 + offset;
    const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + h_off) : nullptr;
    const bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    const bool vec8_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 15) == 0);
    const bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));

    const float pw = __ldg(prev_post_f32 + (int64_t)r * hc_mult + h);
    const int half_warp = tid >> 4;
    const int hlane = tid & 15;
    const bool valid_g = (half_warp < g_per_h);
    const int d8_idx = (half_warp << 4) + hlane;

    float4 sv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sq = 0.0f;

    if (valid_g) {
        if (vec4_s && vec8_sub) {
            const float4* s4 = reinterpret_cast<const float4*>(s_ptr);
            sv0 = __ldg(s4 + (d8_idx << 1));
            sv1 = __ldg(s4 + (d8_idx << 1) + 1);
            uint4 sub_u4 = __ldg(reinterpret_cast<const uint4*>(sub_ptr) + d8_idx);
            float2 sb0 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.x));
            float2 sb1 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.y));
            float2 sb2 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.z));
            float2 sb3 = __half22float2(*reinterpret_cast<const half2*>(&sub_u4.w));
            sv0.x = fmaf(pw, sb0.x, sv0.x); sv0.y = fmaf(pw, sb0.y, sv0.y);
            sv0.z = fmaf(pw, sb1.x, sv0.z); sv0.w = fmaf(pw, sb1.y, sv0.w);
            sv1.x = fmaf(pw, sb2.x, sv1.x); sv1.y = fmaf(pw, sb2.y, sv1.y);
            sv1.z = fmaf(pw, sb3.x, sv1.z); sv1.w = fmaf(pw, sb3.y, sv1.w);
        } else {
            int d0 = d8_idx << 3;
            sv0.x = fmaf(pw, __half2float(sub_ptr[d0 + 0]), s_ptr[d0 + 0]);
            sv0.y = fmaf(pw, __half2float(sub_ptr[d0 + 1]), s_ptr[d0 + 1]);
            sv0.z = fmaf(pw, __half2float(sub_ptr[d0 + 2]), s_ptr[d0 + 2]);
            sv0.w = fmaf(pw, __half2float(sub_ptr[d0 + 3]), s_ptr[d0 + 3]);
            sv1.x = fmaf(pw, __half2float(sub_ptr[d0 + 4]), s_ptr[d0 + 4]);
            sv1.y = fmaf(pw, __half2float(sub_ptr[d0 + 5]), s_ptr[d0 + 5]);
            sv1.z = fmaf(pw, __half2float(sub_ptr[d0 + 6]), s_ptr[d0 + 6]);
            sv1.w = fmaf(pw, __half2float(sub_ptr[d0 + 7]), s_ptr[d0 + 7]);
        }
        sq = fmaf(sv0.x, sv0.x, fmaf(sv0.y, sv0.y, fmaf(sv0.z, sv0.z, fmaf(sv0.w, sv0.w,
             fmaf(sv1.x, sv1.x, fmaf(sv1.y, sv1.y, fmaf(sv1.z, sv1.z, sv1.w * sv1.w)))))));
    }

    const float total_sq = gr_block_sum(sq, sh_warps, NUM_WARPS);
    const float rmr = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_g) {
        gr_norm8_apply_weight(sv0, sv1, nw_ptr, d8_idx, vec8_nw, true, rmr, v);
        if (half_warp == bx || (bx == 0 && half_warp >= n_down_blocks)) {
            gr_store_f16_8(bufs.norm_s_f16 + offset, d8_idx, v);
        }
        if constexpr (EXACT_INJECT_F16) {
            gr_store_f16_8(sh_s_f16, d8_idx, v);
        }
    }
    gr_quant128_halfwarp(v, valid_g, hlane, half_warp, reinterpret_cast<int4*>(sh_s_i8), nullptr, sh_s_sc);
    __syncthreads();

    // Down + Inject GEMV slice h reading activations directly from shared memory.
    if (valid_j) {
        float acc = 0.0f;
        if constexpr (EXACT_INJECT_F16) {
            if (is_exact_inj) {
                const half* inj_row = inject_f16 + (int64_t)(j - lowrank) * k_dim + h_off;
                const bool vec8_inj = ((reinterpret_cast<uintptr_t>(inj_row) & 15) == 0);
                if (vec8_inj) {
                    const uint4* s8 = reinterpret_cast<const uint4*>(sh_s_f16);
                    const uint4* w8 = reinterpret_cast<const uint4*>(inj_row);
                    const int d8_lim = hidden_dim >> 3;
                    for (int c = lane; c < d8_lim; c += 32) {
                        uint4 sv = s8[c];
                        uint4 wv = __ldg(w8 + c);
                        float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                        float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                        float2 sf2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
                        float2 sf3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
                        float2 wf0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
                        float2 wf1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
                        float2 wf2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
                        float2 wf3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
                        acc = fmaf(sf0.x, wf0.x, fmaf(sf0.y, wf0.y,
                              fmaf(sf1.x, wf1.x, fmaf(sf1.y, wf1.y,
                              fmaf(sf2.x, wf2.x, fmaf(sf2.y, wf2.y,
                              fmaf(sf3.x, wf3.x, fmaf(sf3.y, wf3.y, acc))))))));
                    }
                } else {
                    for (int d = lane; d < hidden_dim; d += 32) {
                        acc = fmaf(__half2float(sh_s_f16[d]), __half2float(__ldg(inj_row + d)), acc);
                    }
                }
                float dot = gr_warp_sum(acc);
                if (lane == 0) {
                    bufs.down_partials[((int64_t)r * hc_mult + h) * total_m + j] = dot;
                }
                gr_pdl_trigger();
                return;
            }
        }
        if (vec16_ok) {
            const int4* w16 = reinterpret_cast<const int4*>(w_row);
            const int4* s16 = reinterpret_cast<const int4*>(sh_s_i8);
            int g = g0;
            if (has_pre1) {
                int4 wv0 = pre_wv0;
                int4 wv1 = pre_wv1;
                for (; g + 12 < g_end; g += 8) {
                    int4 nxt0 = __ldcs(w16 + ((g + 8) << 3) + glane);
                    int4 nxt1 = __ldcs(w16 + ((g + 12) << 3) + glane);
                    const int gl0 = g - g_start;
                    {
                        int4 sv0 = s16[(gl0 << 3) + glane];
                        int id0 = __dp4a(sv0.x, wv0.x, 0);
                        id0 = __dp4a(sv0.y, wv0.y, id0);
                        id0 = __dp4a(sv0.z, wv0.z, id0);
                        id0 = __dp4a(sv0.w, wv0.w, id0);
                        float sc0 = sh_s_sc[gl0] * __half2float(gr_ldg_half(w_sc_row + g));
                        acc = fmaf((float)id0, sc0, acc);
                    }
                    {
                        int4 sv1 = s16[((gl0 + 4) << 3) + glane];
                        int id1 = __dp4a(sv1.x, wv1.x, 0);
                        id1 = __dp4a(sv1.y, wv1.y, id1);
                        id1 = __dp4a(sv1.z, wv1.z, id1);
                        id1 = __dp4a(sv1.w, wv1.w, id1);
                        float sc1 = sh_s_sc[gl0 + 4] * __half2float(gr_ldg_half(w_sc_row + g + 4));
                        acc = fmaf((float)id1, sc1, acc);
                    }
                    wv0 = nxt0;
                    wv1 = nxt1;
                }
                const int gl0 = g - g_start;
                {
                    int4 sv0 = s16[(gl0 << 3) + glane];
                    int id0 = __dp4a(sv0.x, wv0.x, 0);
                    id0 = __dp4a(sv0.y, wv0.y, id0);
                    id0 = __dp4a(sv0.z, wv0.z, id0);
                    id0 = __dp4a(sv0.w, wv0.w, id0);
                    float sc0 = sh_s_sc[gl0] * __half2float(gr_ldg_half(w_sc_row + g));
                    acc = fmaf((float)id0, sc0, acc);
                }
                {
                    int4 sv1 = s16[((gl0 + 4) << 3) + glane];
                    int id1 = __dp4a(sv1.x, wv1.x, 0);
                    id1 = __dp4a(sv1.y, wv1.y, id1);
                    id1 = __dp4a(sv1.z, wv1.z, id1);
                    id1 = __dp4a(sv1.w, wv1.w, id1);
                    float sc1 = sh_s_sc[gl0 + 4] * __half2float(gr_ldg_half(w_sc_row + g + 4));
                    acc = fmaf((float)id1, sc1, acc);
                }
                g += 8;
            } else if (has_pre0) {
                const int gl0 = g - g_start;
                int4 sv0 = s16[(gl0 << 3) + glane];
                int id0 = __dp4a(sv0.x, pre_wv0.x, 0);
                id0 = __dp4a(sv0.y, pre_wv0.y, id0);
                id0 = __dp4a(sv0.z, pre_wv0.z, id0);
                id0 = __dp4a(sv0.w, pre_wv0.w, id0);
                float sc0 = sh_s_sc[gl0] * __half2float(gr_ldg_half(w_sc_row + g));
                acc = fmaf((float)id0, sc0, acc);
                g += 4;
            }
            for (; g < g_end; g += 4) {
                const int gl0 = g - g_start;
                int4 wv0 = __ldcs(w16 + (g << 3) + glane);
                int4 sv0 = s16[(gl0 << 3) + glane];
                int id0 = __dp4a(sv0.x, wv0.x, 0);
                id0 = __dp4a(sv0.y, wv0.y, id0);
                id0 = __dp4a(sv0.z, wv0.z, id0);
                id0 = __dp4a(sv0.w, wv0.w, id0);
                float sc0 = sh_s_sc[gl0] * __half2float(gr_ldg_half(w_sc_row + g));
                acc = fmaf((float)id0, sc0, acc);
            }
        } else {
            for (int g = g_start; g < g_end; ++g) {
                const int gl = g - g_start;
                int k_base = g * 128;
                float wsc = __half2float(w_sc_row[g]);
                int id0 = 0;
                for (int i = lane; i < 128; i += 32) {
                    id0 += (int)sh_s_i8[gl * 128 + i] * (int)w_row[k_base + i];
                }
                acc = fmaf((float)id0, sh_s_sc[gl] * wsc, acc);
            }
        }
        float dot = gr_warp_sum(acc);
        if (lane == 0) {
            bufs.down_partials[((int64_t)r * hc_mult + h) * total_m + j] = dot;
        }
    }
    gr_pdl_trigger();
}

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
        GrStaticBufs bufs = get_gr_static_bufs();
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
        cudaError_t down_err = cudaSuccess;
        if (rows == 1) {
            down_err = launch_down(std::integral_constant<int, 1>{});
        } else if (rows == 2) {
            down_err = launch_down(std::integral_constant<int, 2>{});
        } else if (rows <= 4) {
            down_err = launch_down(std::integral_constant<int, 4>{});
        } else {
            down_err = launch_down(std::integral_constant<int, 8>{});
        }
        if (down_err != cudaSuccess) return ES_ERR_CUDA;

        // Step C: 8 outputs/CTA (128B-coalesced 4 k-groups x 8 cols), fused split-K partial reduction.
        auto launch_up = [&](auto r_tile_tag, auto sh_cap_tag) -> cudaError_t {
            constexpr int RT = decltype(r_tile_tag)::value;
            constexpr int CAP = decltype(sh_cap_tag)::value;
            dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)((rows + RT - 1) / RT), 1);
            return launch_kernel_pdl(
                gr_mix_up_int8_decode_v2_kernel<RT, CAP, GR_INT8_SPLIT_K>, up_grid, dim3(128), 0, cu_stream,
                up_i8, (const half*)up_sc,
                (const half*)nullptr, (const float*)bufs.down_partials,
                post_out, (float*)dots_f32, bufs.inject_f32,
                (const half*)bufs.norm_s_f16,
                (half*)mixed_f16,
                rows, hidden_dim, hc_mult, lowrank, total_m,
                (float*)nullptr, (const half*)nullptr, (const float*)nullptr);
        };
        cudaError_t up_err = cudaSuccess;
        if (lowrank > 512) {
            up_err = launch_up(std::integral_constant<int, 1>{}, std::integral_constant<int, GR_DECODE_MAX_M>{});
        } else if (rows == 1) {
            up_err = launch_up(std::integral_constant<int, 1>{}, std::integral_constant<int, 512>{});
        } else if (rows == 2) {
            up_err = launch_up(std::integral_constant<int, 2>{}, std::integral_constant<int, 512>{});
        } else if (rows <= 4) {
            up_err = launch_up(std::integral_constant<int, 4>{}, std::integral_constant<int, 512>{});
        } else {
            up_err = launch_up(std::integral_constant<int, 8>{}, std::integral_constant<int, 512>{});
        }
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
    GrStaticBufs bufs = (rows <= GR_SMALL_MAX_ROWS) ? get_gr_static_bufs() : get_gr_verify16_bufs();
    const int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    if (rows == 1) {
        cudaError_t l1_err = (hidden_dim <= 2048)
            ? launch_kernel_pdl(
                gr_apply_norm_down_int8_pdl_kernel<256, EXACT_INJECT_F16>,
                dim3((unsigned)((total_m + 7) / 8), (unsigned)hc_mult, 1u), dim3(256), 0, cu_stream,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
                down_i8, (const half*)down_sc, inject_i8, (const half*)inject_sc, (const half*)inject_f16,
                rms_eps, hidden_dim, hc_mult, lowrank, total_m, bufs)
            : launch_kernel_pdl(
                gr_apply_norm_down_int8_pdl_kernel<320, EXACT_INJECT_F16>,
                dim3((unsigned)((total_m + 9) / 10), (unsigned)hc_mult, 1u), dim3(320), 0, cu_stream,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
                down_i8, (const half*)down_sc, inject_i8, (const half*)inject_sc, (const half*)inject_f16,
                rms_eps, hidden_dim, hc_mult, lowrank, total_m, bufs);
        if (l1_err != cudaSuccess) return ES_ERR_CUDA;
        cudaError_t l2_err = launch_kernel_pdl(
            gr_mix_up_int8_decode_v2_kernel<1, 512, GR_INT8_SPLIT_K, true>,
            dim3((unsigned)((hidden_dim + 7) / 8), 1u, 1u), dim3(128), 0, cu_stream,
            up_i8, (const half*)up_sc, (const half*)nullptr, (const float*)bufs.down_partials,
            post_out, (float*)dots_f32, bufs.inject_f32, (const half*)bufs.norm_s_f16, (half*)mixed_f16,
            rows, hidden_dim, hc_mult, lowrank, total_m, streams_f32, (const half*)sublayer_out_f16, prev_post_f32);
        return l2_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    // rows=2..16: 1-pass apply+RMSNorm+INT8 quant ONCE per (h, r), then multi-row down (1x down_i8 read per 8 rows) + up.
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
        dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)((rows + RT - 1) / RT), 1u);
        cudaError_t u_err = launch_kernel_pdl(
            gr_mix_up_int8_decode_v2_kernel<RT, 512, GR_INT8_SPLIT_K, false>, up_grid, dim3(128), 0, cu_stream,
            up_i8, (const half*)up_sc, (const half*)nullptr, (const float*)bufs.down_partials,
            post_out, (float*)dots_f32, bufs.inject_f32, (const half*)bufs.norm_s_f16, (half*)mixed_f16,
            rows, hidden_dim, hc_mult, lowrank, total_m,
            (float*)nullptr, (const half*)nullptr, (const float*)nullptr);
        return u_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    };
    if (rows == 2) return launch_down_up(std::integral_constant<int, 2>{});
    if (rows <= 4) return launch_down_up(std::integral_constant<int, 4>{});
    return launch_down_up(std::integral_constant<int, 8>{});
}

}  // namespace

es_status_t gr_launch_int8_up_general(
    const int8_t* up_i8, const void* up_sc,
    const half* t_f16, const half* norm_s_f16,
    half* mixed_f16, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, int32_t lowrank, cudaStream_t stream)
{
    dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)rows, 1);
    gr_mix_up_int8_decode_v2_kernel<1, GR_DECODE_MAX_M, GR_INT8_SPLIT_K><<<up_grid, 128, 0, stream>>>(
        up_i8, (const half*)up_sc,
        t_f16, (const float*)nullptr,
        (float*)nullptr, (float*)nullptr, (float*)nullptr,
        norm_s_f16,
        mixed_f16,
        rows, hidden_dim, hc_mult, lowrank, lowrank);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" {

es_status_t es_gr_apply_and_norm_quant_int8_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w, float rms_eps, int32_t rows, int32_t hidden_dim,
    int32_t hc_mult, es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 ||
        hidden_dim <= 0 || hc_mult <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;

    if (rows <= GR_SMALL_MAX_ROWS &&
        k_hc <= GR_DECODE_MAX_K &&
        hc_mult <= GR_DECODE_MAX_HC &&
        (hidden_dim & 127) == 0)
    {
        GrStaticBufs bufs = get_gr_static_bufs();
        int32_t g_per_h = hidden_dim >> 7;
        if (g_per_h <= 32) {
            dim3 grid((unsigned)hc_mult, (unsigned)rows, 1);
            if (g_per_h <= 16) {
                return launch_kernel_pdl(
                           gr_apply_norm_quant_int8_decode_singlepass_kernel<256>, grid, dim3(256), 0, cu_stream,
                           streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
                           (const half*)next_hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs) == cudaSuccess
                           ? ES_OK : ES_ERR_CUDA;
            }
            return launch_kernel_pdl(
                       gr_apply_norm_quant_int8_decode_singlepass_kernel<512>, grid, dim3(512), 0, cu_stream,
                       streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
                       (const half*)next_hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs) == cudaSuccess
                       ? ES_OK : ES_ERR_CUDA;
        }
        int32_t groups_per_cta = (g_per_h + GR_APPLY_MAX_SPLITS - 1) / GR_APPLY_MAX_SPLITS;
        int32_t splits = (g_per_h + groups_per_cta - 1) / groups_per_cta;
        if (splits > 1) {
            dim3 grid((unsigned)(hc_mult * splits), (unsigned)rows, 1);
            if (launch_kernel_pdl(
                    gr_apply_sq_split_decode_kernel, grid, dim3(128), 0, cu_stream,
                    streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
                    hidden_dim, hc_mult, splits, groups_per_cta) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            return launch_kernel_pdl(
                       gr_norm_quant_split_decode_kernel, grid, dim3(128), 0, cu_stream,
                       streams_f32, (const half*)next_hc_norm_w,
                       hidden_dim, hc_mult, splits, groups_per_cta, rms_eps, bufs) == cudaSuccess
                       ? ES_OK : ES_ERR_CUDA;
        }
        dim3 grid((unsigned)hc_mult, (unsigned)rows, 1);
        return launch_kernel_pdl(
                   gr_apply_and_norm_quant_int8_decode_kernel, grid, dim3(256), 0, cu_stream,
                   streams_f32, (const half*)sublayer_out_f16, prev_post_f32,
                   (const half*)next_hc_norm_w, hidden_dim, hc_mult, rms_eps, bufs) == cudaSuccess
                   ? ES_OK : ES_ERR_CUDA;
    }

    es_status_t st = es_gr_apply_f32(
        streams_f32, sublayer_out_f16, prev_post_f32, rows, hidden_dim, hc_mult, stream);
    if (st != ES_OK) return st;

    if (rows <= GR_SMALL_MAX_ROWS &&
        k_hc <= GR_DECODE_MAX_K &&
        hc_mult <= GR_DECODE_MAX_HC)
    {
        GrStaticBufs bufs = get_gr_static_bufs();
        int32_t num_groups = ((int32_t)k_hc + 127) / 128;
        return gr_launch_int8_decode_norm_general(
            streams_f32, next_hc_norm_w,
            bufs.norm_s_f16, bufs.norm_s_i8, bufs.norm_s_sc,
            rows, hidden_dim, hc_mult, rms_eps, GR_DECODE_MAX_K, num_groups, true, cu_stream);
    }
    return ES_OK;
}

es_status_t es_gr_mix_int8_f32(
    const float* streams_f32, const void* hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream)
{
    return es_gr_mix_int8_impl(
        streams_f32, hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32,
        rows, hidden_dim, hc_mult, lowrank, false, stream);
}

es_status_t es_gr_mix_int8_prenorm_f32(
    const float* streams_f32, const void* hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream)
{
    return es_gr_mix_int8_impl(
        streams_f32, hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32,
        rows, hidden_dim, hc_mult, lowrank, true, stream);
}

es_status_t es_gr_apply_down_up_int8_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const int8_t* inject_i8, const void* inject_sc,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 ||
        !down_i8 || !down_sc || !up_i8 || !up_sc || !mixed_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (inject_i8 && post_out && !inject_sc) return ES_ERR_INVALID_ARG;
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    int32_t total_m = lowrank + (inject_i8 && post_out ? hc_mult : 0);
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;

    if (rows >= 1 && rows <= GR_FUSED_VERIFY_MAX_ROWS && hc_mult == GR_INT8_SPLIT_K &&
        (hidden_dim & 127) == 0 && hidden_dim <= 2560 && k_hc <= GR_DECODE_MAX_K &&
        lowrank <= 512 && total_m <= GR_DECODE_MAX_M)
    {
        return gr_apply_down_up_fast_impl<false>(
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i8, down_sc, up_i8, up_sc, inject_i8, inject_sc, nullptr,
            rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, total_m, cu_stream);
    }

    es_status_t st = es_gr_apply_and_norm_quant_int8_f32(
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
        rms_eps, rows, hidden_dim, hc_mult, stream);
    if (st != ES_OK) return st;
    return es_gr_mix_int8_prenorm_f32(
        streams_f32, next_hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        inject_i8, inject_sc, rms_eps, post_out, mixed_f16, dots_f32,
        rows, hidden_dim, hc_mult, lowrank, stream);
}

es_status_t es_gr_apply_down_up_int8_f16inj_f32(
    float* streams_f32, const void* sublayer_out_f16, const float* prev_post_f32,
    const void* next_hc_norm_w,
    const int8_t* down_i8, const void* down_sc,
    const int8_t* up_i8, const void* up_sc,
    const void* inject_f16,
    float rms_eps, float* post_out, void* mixed_f16, void* dots_f32,
    int32_t rows, int32_t hidden_dim, int32_t hc_mult, int32_t lowrank,
    es_stream_t stream)
{
    if (!streams_f32 || !sublayer_out_f16 || !prev_post_f32 ||
        !down_i8 || !down_sc || !up_i8 || !up_sc || !mixed_f16 ||
        hidden_dim <= 0 || hc_mult <= 0 || lowrank <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    const bool do_post = (inject_f16 != nullptr && post_out != nullptr);
    int32_t total_m = lowrank + (do_post ? hc_mult : 0);
    int64_t k_hc = (int64_t)hc_mult * hidden_dim;

    if (rows >= 1 && rows <= GR_FUSED_VERIFY_MAX_ROWS && hc_mult == GR_INT8_SPLIT_K &&
        (hidden_dim & 127) == 0 && hidden_dim <= 2560 && k_hc <= GR_DECODE_MAX_K &&
        lowrank <= 512 && total_m <= GR_DECODE_MAX_M)
    {
        return gr_apply_down_up_fast_impl<true>(
            streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
            down_i8, down_sc, up_i8, up_sc, nullptr, nullptr, inject_f16,
            rms_eps, post_out, mixed_f16, dots_f32, rows, hidden_dim, hc_mult, lowrank, total_m, cu_stream);
    }

    es_status_t st = es_gr_apply_and_norm_quant_int8_f32(
        streams_f32, sublayer_out_f16, prev_post_f32, next_hc_norm_w,
        rms_eps, rows, hidden_dim, hc_mult, stream);
    if (st != ES_OK) return st;
    st = es_gr_mix_int8_prenorm_f32(
        streams_f32, next_hc_norm_w, down_i8, down_sc, up_i8, up_sc,
        nullptr, nullptr, rms_eps, nullptr, mixed_f16, dots_f32,
        rows, hidden_dim, hc_mult, lowrank, stream);
    if (st != ES_OK) return st;
    if (do_post) {
        gr_exact_inject_f16_from_streams_kernel<<<(unsigned)rows, 128u, 0, cu_stream>>>(
            streams_f32, (const half*)next_hc_norm_w, (const half*)inject_f16,
            post_out, rows, hidden_dim, hc_mult, rms_eps);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"
