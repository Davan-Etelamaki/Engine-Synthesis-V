#include "gr_mix_common.cuh"
#include <cooperative_groups.h>
#include <type_traits>

namespace {

__device__ __forceinline__ int gr_dp4a_i4(int4 a, int4 b, int acc = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int acc0 = __dp4a(a.x, b.x, acc);
    int acc1 = __dp4a(a.y, b.y, 0);
    acc0 = __dp4a(a.z, b.z, acc0);
    acc1 = __dp4a(a.w, b.w, acc1);
    return acc0 + acc1;
#else
    acc = __dp4a(a.x, b.x, acc); acc = __dp4a(a.y, b.y, acc);
    acc = __dp4a(a.z, b.z, acc); return __dp4a(a.w, b.w, acc);
#endif
}

__device__ __forceinline__ void gr_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ float gr_dot_f16x8(uint4 a, uint4 b, float acc) {
    float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&a.x));
    float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&a.y));
    float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&a.z));
    float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&a.w));
    float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&b.x));
    float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&b.y));
    float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&b.z));
    float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&b.w));
    float acc0 = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, acc))));
    float acc1 = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, fmaf(a3.x, b3.x, a3.y * b3.y)));
    return acc0 + acc1;
}

__device__ __forceinline__ void gr_load_apply8(
    const float* __restrict__ s_ptr, const half* __restrict__ sub_ptr,
    float pw, int d8_idx, bool vec4_s, bool vec8_sub, float4& sv0, float4& sv1)
{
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
        sv0 = make_float4(
            fmaf(pw, __half2float(sub_ptr[d0 + 0]), s_ptr[d0 + 0]), fmaf(pw, __half2float(sub_ptr[d0 + 1]), s_ptr[d0 + 1]),
            fmaf(pw, __half2float(sub_ptr[d0 + 2]), s_ptr[d0 + 2]), fmaf(pw, __half2float(sub_ptr[d0 + 3]), s_ptr[d0 + 3]));
        sv1 = make_float4(
            fmaf(pw, __half2float(sub_ptr[d0 + 4]), s_ptr[d0 + 4]), fmaf(pw, __half2float(sub_ptr[d0 + 5]), s_ptr[d0 + 5]),
            fmaf(pw, __half2float(sub_ptr[d0 + 6]), s_ptr[d0 + 6]), fmaf(pw, __half2float(sub_ptr[d0 + 7]), s_ptr[d0 + 7]));
    }
}

__device__ __forceinline__ float gr_fast_sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

template <int NUM_WARPS>
__device__ __forceinline__ float gr_block_sum_1sync(float val, float* sh_warps) {
    val = gr_warp_sum(val);
    if ((threadIdx.x & 31) == 0) sh_warps[threadIdx.x >> 5] = val;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) t += sh_warps[w];
    return t;
}

template <typename KernelFunc, typename... Args>
inline cudaError_t launch_kernel_cluster_pdl(
    KernelFunc kernel, dim3 grid, dim3 block, unsigned int cluster_x,
    size_t smem_bytes, cudaStream_t stream, Args... args)
{
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {cluster_x, 1u, 1u};
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream; cfg.attrs = attrs; cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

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
            v[0] = sv0.x * rmr * (1.0f + n0.x); v[1] = sv0.y * rmr * (1.0f + n0.y);
            v[2] = sv0.z * rmr * (1.0f + n1.x); v[3] = sv0.w * rmr * (1.0f + n1.y);
            v[4] = sv1.x * rmr * (1.0f + n2.x); v[5] = sv1.y * rmr * (1.0f + n2.y);
            v[6] = sv1.z * rmr * (1.0f + n3.x); v[7] = sv1.w * rmr * (1.0f + n3.y);
        } else {
            int d0 = d8_idx << 3;
            v[0] = sv0.x * rmr * (1.0f + __half2float(nw_ptr[d0 + 0])); v[1] = sv0.y * rmr * (1.0f + __half2float(nw_ptr[d0 + 1]));
            v[2] = sv0.z * rmr * (1.0f + __half2float(nw_ptr[d0 + 2])); v[3] = sv0.w * rmr * (1.0f + __half2float(nw_ptr[d0 + 3]));
            v[4] = sv1.x * rmr * (1.0f + __half2float(nw_ptr[d0 + 4])); v[5] = sv1.y * rmr * (1.0f + __half2float(nw_ptr[d0 + 5]));
            v[6] = sv1.z * rmr * (1.0f + __half2float(nw_ptr[d0 + 6])); v[7] = sv1.w * rmr * (1.0f + __half2float(nw_ptr[d0 + 7]));
        }
    } else {
        v[0] = sv0.x * rmr; v[1] = sv0.y * rmr; v[2] = sv0.z * rmr; v[3] = sv0.w * rmr;
        v[4] = sv1.x * rmr; v[5] = sv1.y * rmr; v[6] = sv1.z * rmr; v[7] = sv1.w * rmr;
    }
}

__device__ __forceinline__ void gr_store_f16_8(half* __restrict__ dst_f16, int d8_idx, const float (&v)[8]) {
    half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
    half2 h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
    reinterpret_cast<uint4*>(dst_f16)[d8_idx] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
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

    float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps);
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
            gr_load_apply8(s_ptr, sub_ptr, pw, d8_idx, true, true, sv0, sv1);
            s4[d8_idx << 1] = sv0;
            s4[(d8_idx << 1) + 1] = sv1;
        } else {
            int d0 = d8_idx << 3;
            gr_load_apply8(s_ptr, sub_ptr, pw, d8_idx, false, false, sv0, sv1);
            s_ptr[d0 + 0] = sv0.x; s_ptr[d0 + 1] = sv0.y; s_ptr[d0 + 2] = sv0.z; s_ptr[d0 + 3] = sv0.w;
            s_ptr[d0 + 4] = sv1.x; s_ptr[d0 + 5] = sv1.y; s_ptr[d0 + 6] = sv1.z; s_ptr[d0 + 7] = sv1.w;
        }
        sq = fmaf(sv0.x, sv0.x, fmaf(sv0.y, sv0.y, fmaf(sv0.z, sv0.z, fmaf(sv0.w, sv0.w,
             fmaf(sv1.x, sv1.x, fmaf(sv1.y, sv1.y, fmaf(sv1.z, sv1.z, sv1.w * sv1.w)))))));
    }

    float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps);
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
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            if (rr < r_count) {
                                uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                                    bufs.norm_s_f16 + (int64_t)(r_base + rr) * k_dim) + c);
                                f_acc[rr] = gr_dot_f16x8(sv, wv, f_acc[rr]);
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
                acc_g(g, wv0);
                acc_g(g + 4, wv1);
                g += 8;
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
    int4 pre_u0 = make_int4(0, 0, 0, 0);
    int4 pre_u1 = make_int4(0, 0, 0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Issue first up_i8 tile loads before gr_pdl_wait() to overlap with prior kernel tail.
    if constexpr (R_TILE <= 8 && SH_T_CAP <= 512) {
        const int pw = tid >> 5, pl = tid & 31;
        if (((hidden_dim & 15) == 0) && ((lowrank & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(up_i8) & 15) == 0) &&
            pw < hc_mult && (lowrank >> 4) >= 8) {
            const int d_blk0 = (int)blockIdx.x;
            const int d_loc0 = ((d_blk0 & 1) << 3) + (pl & 7);
            const int k_grp0 = pl >> 3;
            const int4* tile0 = reinterpret_cast<const int4*>(up_i8)
                + (((int64_t)pw * (hidden_dim >> 4) + (d_blk0 >> 1)) * (lowrank >> 4)) * 16;
            pre_u0 = __ldcs(tile0 + (0 + k_grp0) * 16 + d_loc0);
            pre_u1 = __ldcs(tile0 + (4 + k_grp0) * 16 + d_loc0);
        }
    }
#endif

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
    gr_pdl_wait();

    // Reduce down_partials (or direct quantize of t_f16) into sh_t.
    {
        int lowrank_pad = (lowrank + 15) & ~15;
        if (lowrank_pad > SH_T_CAP) lowrank_pad = SH_T_CAP;
        if (down_partials_in != nullptr) {
            if constexpr (R_TILE == 1 && SH_T_CAP <= 512) {
                int r = r_base;
                int64_t row_part_off = (int64_t)r * SPLIT_K * total_m;
                float tv[4], local_max = 0.0f;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int i = tid + (it << 7);
                    if (i < lowrank) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                        float scaled = dot * inv_hc, t_val = scaled * gr_fast_sigmoid(scaled);
                        tv[it] = t_val;
                        local_max = fmaxf(local_max, fabsf(t_val));
                        if (blockIdx.x == 0 && t_out) t_out[(int64_t)r * lowrank + i] = t_val;
                    } else tv[it] = 0.0f;
                }
                local_max = gr_warp_max(local_max);
                if (lane == 0) sh_wmax[warp] = local_max;
                __syncthreads();
                float block_max = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
                float t_sc = __half2float(__float2half_rn(block_max * (1.0f / 127.0f)));
                float inv_t_sc = (t_sc > 0.0f) ? (1.0f / t_sc) : 0.0f;
                if (tid == 0) sh_t_sc[0] = t_sc;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int i = tid + (it << 7);
                    if (i < lowrank_pad) sh_t[0][i] = (i < lowrank) ? gr_quant1_i8(tv[it], inv_t_sc) : (int8_t)0;
                }
                if (blockIdx.x == 0 && warp == 0 && total_m > lowrank) {
                    int n_inj = total_m - lowrank;
                    for (int h_idx = lane; h_idx < n_inj; h_idx += 32) {
                        int j = lowrank + h_idx;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + j);
                        float p_val = 2.0f * gr_fast_sigmoid(dot * inv_hc);
                        if (inject_f32_out) inject_f32_out[(int64_t)r * GR_DECODE_MAX_HC + h_idx] = p_val;
                        if (post_out) post_out[(int64_t)r * hc_mult + h_idx] = p_val;
                    }
                }
            } else {
                #pragma unroll 1
                for (int rr = warp; rr < r_count; rr += 4) {
                    int r = r_base + rr;
                    int64_t row_part_off = (int64_t)r * SPLIT_K * total_m;
                    if constexpr (SH_T_CAP <= 512) {
                        auto prep_t = [&](auto it_tag) {
                            constexpr int N_IT = decltype(it_tag)::value;
                            float tv[N_IT];
                            float local_max = 0.0f;
                            #pragma unroll
                            for (int it = 0; it < N_IT; ++it) {
                                int i = lane + (it << 5);
                                if (i < lowrank) {
                                    float dot = 0.0f;
                                    #pragma unroll
                                    for (int s = 0; s < SPLIT_K; ++s) {
                                        dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                                    }
                                    float scaled = dot * inv_hc;
                                    float t_val = scaled * gr_fast_sigmoid(scaled);
                                    tv[it] = t_val;
                                    local_max = fmaxf(local_max, fabsf(t_val));
                                    if (blockIdx.x == 0 && t_out) t_out[(int64_t)r * lowrank + i] = t_val;
                                } else {
                                    tv[it] = 0.0f;
                                }
                            }
                            local_max = gr_warp_max(local_max);
                            half sc_h = __float2half_rn(local_max * (1.0f / 127.0f));
                            float t_sc = __half2float(sc_h);
                            float inv_t_sc = (t_sc > 0.0f) ? (1.0f / t_sc) : 0.0f;
                            if (lane == 0) sh_t_sc[rr] = t_sc;
                            #pragma unroll
                            for (int it = 0; it < N_IT; ++it) {
                                int i = lane + (it << 5);
                                if (i < lowrank_pad) sh_t[rr][i] = (i < lowrank) ? gr_quant1_i8(tv[it], inv_t_sc) : (int8_t)0;
                            }
                        };
                        if (lowrank <= 256) prep_t(std::integral_constant<int, 8>{});
                        else prep_t(std::integral_constant<int, 16>{});
                    } else {
                        float local_max = 0.0f;
                        for (int i = lane; i < lowrank; i += 32) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                            float scaled = dot * inv_hc, t_val = scaled * gr_fast_sigmoid(scaled);
                            local_max = fmaxf(local_max, fabsf(t_val));
                            if (blockIdx.x == 0 && t_out) t_out[(int64_t)r * lowrank + i] = t_val;
                        }
                        local_max = gr_warp_max(local_max);
                        float t_sc = __half2float(__float2half_rn(local_max * (1.0f / 127.0f)));
                        float inv_t_sc = (t_sc > 0.0f) ? (1.0f / t_sc) : 0.0f;
                        if (lane == 0) sh_t_sc[rr] = t_sc;
                        for (int i = lane; i < lowrank_pad; i += 32) {
                            if (i < lowrank) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + i);
                                float scaled = dot * inv_hc;
                                sh_t[rr][i] = gr_quant1_i8(scaled * gr_fast_sigmoid(scaled), inv_t_sc);
                            } else sh_t[rr][i] = (int8_t)0;
                        }
                    }
                    if (blockIdx.x == 0 && total_m > lowrank) {
                        int n_inj = total_m - lowrank;
                        for (int h_idx = lane; h_idx < n_inj; h_idx += 32) {
                            int j = lowrank + h_idx;
                            float dot = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < SPLIT_K; ++s) dot += __ldg(down_partials_in + row_part_off + (int64_t)s * total_m + j);
                            float p_val = 2.0f * gr_fast_sigmoid(dot * inv_hc);
                            if (inject_f32_out) inject_f32_out[(int64_t)r * GR_DECODE_MAX_HC + h_idx] = p_val;
                            if (post_out) post_out[(int64_t)r * hc_mult + h_idx] = p_val;
                        }
                    }
                }
            }
        } else {
            const half* t_base_ptr = t_f16_in;
            for (int rr = warp; rr < r_count; rr += 4) {
                const half* t_src = t_base_ptr + (int64_t)(r_base + rr) * lowrank;
                float local_max = 0.0f;
                for (int i = lane; i < lowrank; i += 32) local_max = fmaxf(local_max, fabsf(__half2float(gr_ldg_half(t_src + i))));
                local_max = gr_warp_max(local_max);
                float t_sc = __half2float(__float2half_rn(local_max * (1.0f / 127.0f)));
                float inv_t_sc = (t_sc > 0.0f) ? (1.0f / t_sc) : 0.0f;
                if (lane == 0) sh_t_sc[rr] = t_sc;
                for (int i = lane; i < lowrank_pad; i += 32)
                    sh_t[rr][i] = (i < lowrank) ? gr_quant1_i8(__half2float(gr_ldg_half(t_src + i)), inv_t_sc) : (int8_t)0;
            }
        }
    }
    __syncthreads();

    // 8 outputs/CTA: 4 k-groups (lane >> 3) x 8 consecutive outputs (lane & 7) per warp.
    // 8 contiguous int4 loads per k-group = 128B full cache-line coalescing, 2x CTA count for SM saturation.
    if (k_grp == 0 && warp >= hc_mult) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) sh_mix[warp][rr][d_sub] = 0.0f;
        }
    }

    auto finish_up_h = [&](int32_t h, int (&idot)[R_TILE]) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) {
                idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 16);
                idot[rr] += __shfl_xor_sync(0xFFFFFFFFu, idot[rr], 8);
            }
        }
        if (valid_d) {
            int64_t row_idx = (int64_t)h * hidden_dim + d;
            float usc = __half2float(gr_ldg_half(up_sc + row_idx));
            auto store_rr = [&](int rr, int idot_v) {
                if (rr < r_count) {
                    int r = r_base + rr;
                    if constexpr (UPDATE_STREAMS) {
                        float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                        float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + d));
                        int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                        streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                    }
                    float g_acc = (float)idot_v * (usc * sh_t_sc[rr]);
                    float gate = gr_fast_sigmoid(g_acc);
                    float normed = __half2float(gr_ldg_half(
                        norm_s_f16_in + (int64_t)r * hc_mult * hidden_dim + row_idx));
                    sh_mix[warp][rr][d_sub] = (h == warp) ? (gate * normed) : fmaf(gate, normed, sh_mix[warp][rr][d_sub]);
                }
            };
            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) {
                if ((rr & 3) == k_grp) store_rr(rr, idot[rr]);
            }
        }
    };

    if (repacked_vec16) {
        const int hd16 = hidden_dim >> 4;
        const int lr16 = lowrank >> 4;
        const int4* u16_base = reinterpret_cast<const int4*>(up_i8);
        if constexpr (R_TILE == 16) {
            const int gid = lane >> 2, tid4 = lane & 3, n0 = tid4 << 1;
            const uint32_t* t_row0 = reinterpret_cast<const uint32_t*>(sh_t[gid]);
            const uint32_t* t_row8 = reinterpret_cast<const uint32_t*>(sh_t[gid + 8]);
            for (int32_t h = warp; h < hc_mult; h += 4) {
                const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                    u16_base + (((int64_t)h * hd16 + d_tile) * lr16) * 16);
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                #pragma unroll 2
                for (int kt = 0; kt < lr16; kt += 2) {
                    uint32_t a0 = t_row0[(kt << 2) + tid4], a1 = t_row8[(kt << 2) + tid4];
                    uint32_t a2 = (kt + 1 < lr16) ? t_row0[((kt + 1) << 2) + tid4] : 0u;
                    uint32_t a3 = (kt + 1 < lr16) ? t_row8[((kt + 1) << 2) + tid4] : 0u;
                    uint32_t b0 = __ldcs(tile_u32 + ((kt * 16 + d_half + gid) << 2) + tid4);
                    uint32_t b1 = (kt + 1 < lr16) ? __ldcs(tile_u32 + (((kt + 1) * 16 + d_half + gid) << 2) + tid4) : 0u;
                    gr_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
                }
                auto store_rn = [&](int rr, int n, int idot_v, float usc, float pw) {
                    int dd = d_base + n;
                    if (rr < r_count && dd < hidden_dim) {
                        int r = r_base + rr;
                        int64_t row_idx = (int64_t)h * hidden_dim + dd;
                        if constexpr (UPDATE_STREAMS) {
                            float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + dd));
                            int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                            streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                        }
                        float gate = gr_fast_sigmoid((float)idot_v * (usc * sh_t_sc[rr]));
                        float normed = __half2float(gr_ldg_half(norm_s_f16_in + (int64_t)r * hc_mult * hidden_dim + row_idx));
                        sh_mix[warp][rr][n] = (h == warp) ? (gate * normed) : fmaf(gate, normed, sh_mix[warp][rr][n]);
                    }
                };
                float usc0 = (d_base + n0 < hidden_dim) ? __half2float(gr_ldg_half(up_sc + (int64_t)h * hidden_dim + d_base + n0)) : 0.0f;
                float usc1 = (d_base + n0 + 1 < hidden_dim) ? __half2float(gr_ldg_half(up_sc + (int64_t)h * hidden_dim + d_base + n0 + 1)) : 0.0f;
                float pw0 = (UPDATE_STREAMS && gid < r_count) ? __ldg(prev_post_upd + (int64_t)(r_base + gid) * hc_mult + h) : 0.0f;
                float pw8 = (UPDATE_STREAMS && gid + 8 < r_count) ? __ldg(prev_post_upd + (int64_t)(r_base + gid + 8) * hc_mult + h) : 0.0f;
                store_rn(gid, n0, c0, usc0, pw0); store_rn(gid, n0 + 1, c1, usc1, pw0);
                store_rn(gid + 8, n0, c2, usc0, pw8); store_rn(gid + 8, n0 + 1, c3, usc1, pw8);
            }
        } else {
        for (int32_t h = warp; h < hc_mult; h += 4) {
            const int4* tile_ptr = u16_base + (((int64_t)h * hd16 + d_tile) * lr16) * 16;
            int idot[R_TILE];
            #pragma unroll
            for (int rr = 0; rr < R_TILE; ++rr) idot[rr] = 0;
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
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            const int4* t16 = reinterpret_cast<const int4*>(sh_t[rr]);
                            int acc = gr_dp4a_i4(t16[k_idx + k_grp + 0], w0, idot[rr]);
                            idot[rr] = gr_dp4a_i4(t16[k_idx + k_grp + 4], w1, acc);
                        }
                    };
                    for (; kt + 15 < lr16; kt += 8) {
                        int4 nxt0 = __ldcs(tile_ptr + (kt + 8 + k_grp) * 16 + d_local);
                        int4 nxt1 = __ldcs(tile_ptr + (kt + 12 + k_grp) * 16 + d_local);
                        accum_k8(kt, cur0, cur1);
                        cur0 = nxt0; cur1 = nxt1;
                    }
                    accum_k8(kt, cur0, cur1);
                    kt += 8;
                }
            }
            for (; kt + 3 < lr16; kt += 4) {
                int4 uv = __ldcs(tile_ptr + (kt + k_grp) * 16 + d_local);
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    idot[rr] = gr_dp4a_i4(reinterpret_cast<const int4*>(sh_t[rr])[kt + k_grp], uv, idot[rr]);
                }
            }
            if (kt + k_grp < lr16) {
                int4 uv = __ldcs(tile_ptr + (kt + k_grp) * 16 + d_local);
                #pragma unroll
                for (int rr = 0; rr < R_TILE; ++rr) {
                    idot[rr] = gr_dp4a_i4(reinterpret_cast<const int4*>(sh_t[rr])[kt + k_grp], uv, idot[rr]);
                }
            }
            finish_up_h(h, idot);
        }
        }
    } else {
        for (int32_t h = warp; h < hc_mult; h += 4) {
            for (int rr = 0; rr < r_count; ++rr) {
                int id = 0;
                if (repacked) {
                    const int8_t* tile_ptr = up_i8 + ((((int64_t)h * (hidden_dim >> 4) + d_tile) * (lowrank >> 4)) * 16) * 16;
                    for (int kt = k_grp; kt < (lowrank >> 4); kt += 4) {
                        const int8_t* up_k = tile_ptr + ((int64_t)kt * 16 + d_local) * 16;
                        const int8_t* tk = sh_t[rr] + (kt << 4);
                        #pragma unroll
                        for (int b = 0; b < 16; ++b) id += (int)tk[b] * (int)up_k[b];
                    }
                } else if (valid_d) {
                    const int8_t* up_row = up_i8 + ((int64_t)h * hidden_dim + d) * lowrank;
                    for (int i = k_grp; i < lowrank; i += 4) id += (int)sh_t[rr][i] * (int)up_row[i];
                }
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 16);
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 8);
                if (valid_d && k_grp == 0) {
                    int r = r_base + rr;
                    int64_t row_idx = (int64_t)h * hidden_dim + d;
                    float usc = __half2float(gr_ldg_half(up_sc + row_idx));
                    if constexpr (UPDATE_STREAMS) {
                        float pw = __ldg(prev_post_upd + (int64_t)r * hc_mult + h);
                        float sub_v = __half2float(gr_ldg_half(sub_f16_upd + (int64_t)r * hidden_dim + d));
                        int64_t s_idx = (int64_t)r * hc_mult * hidden_dim + row_idx;
                        streams_f32_upd[s_idx] = fmaf(pw, sub_v, streams_f32_upd[s_idx]);
                    }
                    float gate = gr_fast_sigmoid((float)id * (usc * sh_t_sc[rr]));
                    float normed = __half2float(gr_ldg_half(norm_s_f16_in + (int64_t)r * hc_mult * hidden_dim + row_idx));
                    sh_mix[warp][rr][d_sub] = (h == warp) ? (gate * normed) : fmaf(gate, normed, sh_mix[warp][rr][d_sub]);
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
            float s[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                s[u] = (sh_mix[0][rr][u] + sh_mix[1][rr][u] + sh_mix[2][rr][u] + sh_mix[3][rr][u]) * inv_hc;
            }
            half2 o0 = __floats2half2_rn(s[0], s[1]), o1 = __floats2half2_rn(s[2], s[3]);
            half2 o2 = __floats2half2_rn(s[4], s[5]), o3 = __floats2half2_rn(s[6], s[7]);
            uint4 out = make_uint4(
                *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
                *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
            *reinterpret_cast<uint4*>(mixed_f16 + (int64_t)(r_base + rr) * hidden_dim + d_base) = out;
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
template <int BLOCK_THREADS, bool EXACT_INJECT_F16 = false>
__global__ __launch_bounds__(BLOCK_THREADS, 2) void gr_apply_norm_down_int8_pdl_kernel(
    const float* __restrict__ streams_f32, const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32, const half* __restrict__ next_hc_norm_w,
    const int8_t* __restrict__ down_i8, const half* __restrict__ down_sc,
    const int8_t* __restrict__ inject_i8, const half* __restrict__ inject_sc,
    const half* __restrict__ inject_f16, float rms_eps,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m, GrStaticBufs bufs)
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

    const int64_t h_off = (int64_t)h * hidden_dim;
    const int64_t offset = (int64_t)r * k_dim + h_off;
    const float* s_ptr = streams_f32 + offset;
    const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + h_off) : nullptr;
    const bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
    const bool vec8_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 15) == 0);
    const bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));
    const int half_warp = tid >> 4;
    const int hlane = tid & 15;
    const bool valid_g = (half_warp < g_per_h);
    const int d8_idx = (half_warp << 4) + hlane;

    gr_pdl_wait();

    // Single-pass Apply + RMSNorm + INT8 quant into sh_s_i8 / sh_s_sc (and sh_s_f16 when EXACT_INJECT_F16).
    // streams_f32 is read-only here (committed race-free in Launch 2 after gr_pdl_wait()).
    const float pw = __ldg(prev_post_f32 + (int64_t)r * hc_mult + h);

    float4 sv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sq = 0.0f;

    if (valid_g) {
        gr_load_apply8(s_ptr, sub_ptr, pw, d8_idx, vec4_s, vec8_sub, sv0, sv1);
        sq = fmaf(sv0.x, sv0.x, fmaf(sv0.y, sv0.y, fmaf(sv0.z, sv0.z, fmaf(sv0.w, sv0.w,
             fmaf(sv1.x, sv1.x, fmaf(sv1.y, sv1.y, fmaf(sv1.z, sv1.z, sv1.w * sv1.w)))))));
    }

    const float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps);
    const float rmr = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_g) {
        gr_norm8_apply_weight(sv0, sv1, nw_ptr, d8_idx, vec8_nw, true, rmr, v);
        if (half_warp == bx || (bx == 0 && half_warp >= n_down_blocks)) {
            gr_store_f16_8(bufs.norm_s_f16 + offset, d8_idx, v);
        }
        if constexpr (EXACT_INJECT_F16) {
            if (bx * NUM_WARPS + NUM_WARPS > lowrank) {
                gr_store_f16_8(sh_s_f16, d8_idx, v);
            }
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
                        acc = gr_dot_f16x8(s8[c], __ldg(w8 + c), acc);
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
            auto acc_g = [&](int g_idx, int4 wv) {
                const int gl = g_idx - g_start;
                int4 sv = s16[(gl << 3) + glane];
                float sc = sh_s_sc[gl] * __half2float(gr_ldg_half(w_sc_row + g_idx));
                acc = fmaf((float)gr_dp4a_i4(sv, wv), sc, acc);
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
                acc_g(g, wv0);
                acc_g(g + 4, wv1);
                g += 8;
            } else if (has_pre0) {
                acc_g(g, pre_wv0);
                g += 4;
            }
            for (; g < g_end; g += 4) {
                acc_g(g, __ldcs(w16 + (g << 3) + glane));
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

// SM90+ 4-CTA cluster DSMEM multi-row fused apply + RMSNorm + INT8 quant + Down + Inject GEMV.
// Cluster dim (4,1,1): cluster rank s (0..3) owns stream h = s; each CTA reads down_i8 once per
// R_TILE rows, reduces warp dot products into rank 0's SMEM via DSMEM, and rank 0 writes the
// single reduced FP32 partial per (r, j) for SPLIT_K=1 gr_mix_up_int8_decode_v2_kernel.
template <int BLOCK_THREADS, int R_TILE, bool EXACT_INJECT_F16 = false>
__global__ __launch_bounds__(BLOCK_THREADS, 2) void gr_norm_down_cluster_int8_kernel(
    const float* __restrict__ streams_f32, const half* __restrict__ sublayer_out_f16,
    const float* __restrict__ prev_post_f32, const half* __restrict__ next_hc_norm_w,
    const int8_t* __restrict__ down_i8, const half* __restrict__ down_sc,
    const int8_t* __restrict__ inject_i8, const half* __restrict__ inject_sc,
    const half* __restrict__ inject_f16, float rms_eps, int32_t rows,
    int32_t hidden_dim, int32_t hc_mult, int32_t lowrank, int32_t total_m, GrStaticBufs bufs)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    constexpr int MAX_GROUPS_H = BLOCK_THREADS >> 4;
    constexpr int CTA_N = (R_TILE == 16) ? 8 : NUM_WARPS;
    constexpr bool USE_SH_F16 = EXACT_INJECT_F16 && (R_TILE != 16);
    constexpr bool USE_REG_INJ = EXACT_INJECT_F16 && (R_TILE == 16);
    __shared__ alignas(16) int8_t sh_s_i8[R_TILE][MAX_GROUPS_H * 128];
    __shared__ float sh_s_sc[R_TILE][MAX_GROUPS_H];
    __shared__ float sh_warps[2][NUM_WARPS];
    __shared__ float sh_cta[3][CTA_N][R_TILE];
    __shared__ alignas(16) half sh_s_f16[USE_SH_F16 ? R_TILE : 1][USE_SH_F16 ? (MAX_GROUPS_H * 128) : 1];
    __shared__ float sh_inj[USE_REG_INJ ? 8 : 1][USE_REG_INJ ? 16 : 1];
    __shared__ float sh_inj_w[USE_REG_INJ ? NUM_WARPS : 1][USE_REG_INJ ? 8 : 1];

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int s = (int)cluster.block_rank();
    const int group = (int)blockIdx.x >> 2;
    const int n_groups = (int)gridDim.x >> 2;
    const int r_base = (int)blockIdx.y * R_TILE;
    int r_count = rows - r_base;
    if (r_count > R_TILE) r_count = R_TILE;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g_per_h = hidden_dim >> 7, j = group * NUM_WARPS + warp;
    const bool valid_j = (j < total_m), is_exact_inj = EXACT_INJECT_F16 && (j >= lowrank) && (inject_f16 != nullptr);
    const int k_dim = hc_mult * hidden_dim, num_groups = hc_mult * g_per_h;
    const int g_start = s * g_per_h, g_end = g_start + g_per_h;
    const int grp_in_warp = lane >> 3, glane = lane & 7, g0 = g_start + grp_in_warp;
    const int64_t h_off = (int64_t)s * hidden_dim;
    const half* nw_ptr = next_hc_norm_w ? (next_hc_norm_w + h_off) : nullptr;
    const bool vec8_nw = (!nw_ptr || ((reinterpret_cast<uintptr_t>(nw_ptr) & 15) == 0));
    const int half_warp = tid >> 4, hlane = tid & 15, d8_idx = (half_warp << 4) + hlane;
    const bool valid_g = (half_warp < g_per_h);
    const bool write_norm_f16 = (half_warp == group || (group == 0 && half_warp >= n_groups));

    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    const uint4 nw_u4 = (valid_g && nw_ptr && vec8_nw)
        ? __ldg(reinterpret_cast<const uint4*>(nw_ptr) + d8_idx) : make_uint4(0u, 0u, 0u, 0u);
    const int8_t* w_row = nullptr;
    const half* w_sc_row = nullptr;
    bool vec16_ok = false, has_pre0 = false, has_pre1 = false;
    int4 pre_wv0 = make_int4(0, 0, 0, 0), pre_wv1 = make_int4(0, 0, 0, 0);
    if constexpr (R_TILE != 16) {
        if (valid_j && !is_exact_inj) {
            w_row = (j < lowrank) ? (down_i8 + (int64_t)j * k_dim) : (inject_i8 + (int64_t)(j - lowrank) * k_dim);
            w_sc_row = (j < lowrank) ? (down_sc + (int64_t)j * num_groups) : (inject_sc + (int64_t)(j - lowrank) * num_groups);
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
    }

    gr_pdl_wait();

    const bool cta_has_exact_inj = EXACT_INJECT_F16 && (inject_f16 != nullptr) &&
        ((R_TILE == 16 ? (group * 8 + 8) : (group * NUM_WARPS + NUM_WARPS)) > lowrank);
    const float inv_hidden = 1.0f / (float)hidden_dim;
    #pragma unroll 1
    for (int rr = 0; rr < r_count; ++rr) {
        const int r = r_base + rr;
        const int64_t offset = (int64_t)r * k_dim + h_off;
        const float* s_ptr = streams_f32 + offset;
        const half* sub_ptr = sublayer_out_f16 + (int64_t)r * hidden_dim;
        const bool vec4_s = ((reinterpret_cast<uintptr_t>(s_ptr) & 15) == 0);
        const bool vec8_sub = ((reinterpret_cast<uintptr_t>(sub_ptr) & 15) == 0);
        const float pw = __ldg(prev_post_f32 + (int64_t)r * hc_mult + s);
        float4 sv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), sv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq = 0.0f;
        if (valid_g) {
            gr_load_apply8(s_ptr, sub_ptr, pw, d8_idx, vec4_s, vec8_sub, sv0, sv1);
            sq = fmaf(sv0.x, sv0.x, fmaf(sv0.y, sv0.y, fmaf(sv0.z, sv0.z, fmaf(sv0.w, sv0.w,
                 fmaf(sv1.x, sv1.x, fmaf(sv1.y, sv1.y, fmaf(sv1.z, sv1.z, sv1.w * sv1.w)))))));
        }
        const float total_sq = gr_block_sum_1sync<NUM_WARPS>(sq, sh_warps[rr & 1]);
        const float rmr = rsqrtf(fmaf(total_sq, inv_hidden, rms_eps));
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (valid_g) {
            if (nw_ptr && vec8_nw) {
                float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.x)), n1 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.y));
                float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.z)), n3 = __half22float2(*reinterpret_cast<const half2*>(&nw_u4.w));
                v[0] = sv0.x * rmr * (1.0f + n0.x); v[1] = sv0.y * rmr * (1.0f + n0.y);
                v[2] = sv0.z * rmr * (1.0f + n1.x); v[3] = sv0.w * rmr * (1.0f + n1.y);
                v[4] = sv1.x * rmr * (1.0f + n2.x); v[5] = sv1.y * rmr * (1.0f + n2.y);
                v[6] = sv1.z * rmr * (1.0f + n3.x); v[7] = sv1.w * rmr * (1.0f + n3.y);
            } else {
                gr_norm8_apply_weight(sv0, sv1, nw_ptr, d8_idx, false, true, rmr, v);
            }
            if (write_norm_f16) gr_store_f16_8(bufs.norm_s_f16 + offset, d8_idx, v);
            if constexpr (USE_SH_F16) {
                if (cta_has_exact_inj) gr_store_f16_8(sh_s_f16[rr], d8_idx, v);
            }
        }
        gr_quant128_halfwarp(v, valid_g, hlane, half_warp,
            reinterpret_cast<int4*>(sh_s_i8[rr]), nullptr, sh_s_sc[rr]);
        if constexpr (USE_REG_INJ) {
            if (cta_has_exact_inj) {
                uint4 sv_f16 = make_uint4(0u, 0u, 0u, 0u);
                if (valid_g) {
                    half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]), h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
                    sv_f16 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1), *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                }
                for (int k = 0; k < 8; ++k) {
                    const int j_inj = group * 8 + k;
                    if (j_inj >= lowrank && j_inj < total_m) {
                        const half* inj_row = inject_f16 + (int64_t)(j_inj - lowrank) * k_dim + h_off;
                        float ia = 0.0f;
                        if (valid_g) {
                            if ((reinterpret_cast<uintptr_t>(inj_row) & 15) == 0) ia = gr_dot_f16x8(sv_f16, __ldg(reinterpret_cast<const uint4*>(inj_row) + d8_idx), 0.0f);
                            else {
                                const half* sp = reinterpret_cast<const half*>(&sv_f16);
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) ia = fmaf(__half2float(sp[e]), __half2float(__ldg(inj_row + (d8_idx << 3) + e)), ia);
                            }
                        }
                        ia = gr_warp_sum(ia);
                        if (lane == 0) sh_inj_w[warp][k] = ia;
                    }
                }
                __syncthreads();
                if (tid < 8 && group * 8 + tid >= lowrank && group * 8 + tid < total_m) {
                    float s_inj = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) s_inj += sh_inj_w[w][tid];
                    sh_inj[tid][rr] = s_inj;
                }
            }
        }
    }
    __syncthreads();

    if constexpr (R_TILE == 16) {
        const int j_base = group * 8, gid = lane >> 2, tid4 = lane & 3, n0 = tid4 << 1;
        const int j_b = j_base + gid;
        const bool j_b_i8 = (j_b < total_m) && (!EXACT_INJECT_F16 || j_b < lowrank || inject_f16 == nullptr);
        const int8_t* wb_row = j_b_i8 ? ((j_b < lowrank) ? (down_i8 + (int64_t)j_b * k_dim) : (inject_i8 + (int64_t)(j_b - lowrank) * k_dim)) : nullptr;
        const int j_n0 = j_base + n0, j_n1 = j_n0 + 1;
        const half* sc_n0 = (j_n0 < total_m && (!EXACT_INJECT_F16 || j_n0 < lowrank || !inject_f16)) ? ((j_n0 < lowrank) ? (down_sc + (int64_t)j_n0 * num_groups) : (inject_sc + (int64_t)(j_n0 - lowrank) * num_groups)) : nullptr;
        const half* sc_n1 = (j_n1 < total_m && (!EXACT_INJECT_F16 || j_n1 < lowrank || !inject_f16)) ? ((j_n1 < lowrank) ? (down_sc + (int64_t)j_n1 * num_groups) : (inject_sc + (int64_t)(j_n1 - lowrank) * num_groups)) : nullptr;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        for (int g = g_start + warp; g < g_end; g += NUM_WARPS) {
            const int gl = g - g_start;
            const uint32_t* a_row0 = reinterpret_cast<const uint32_t*>(sh_s_i8[gid] + (gl << 7));
            const uint32_t* a_row8 = reinterpret_cast<const uint32_t*>(sh_s_i8[gid + 8] + (gl << 7));
            const uint32_t* b_ptr = wb_row ? reinterpret_cast<const uint32_t*>(wb_row + (g << 7)) : nullptr;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = (ks << 3) + tid4;
                uint32_t a0 = a_row0[ko], a1 = a_row8[ko], a2 = a_row0[ko + 4], a3 = a_row8[ko + 4];
                uint32_t b0 = b_ptr ? __ldcs(b_ptr + ko) : 0u;
                uint32_t b1 = b_ptr ? __ldcs(b_ptr + ko + 4) : 0u;
                gr_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            float wsc0 = sc_n0 ? __half2float(gr_ldg_half(sc_n0 + g)) : 0.0f;
            float wsc1 = sc_n1 ? __half2float(gr_ldg_half(sc_n1 + g)) : 0.0f;
            float sa0 = sh_s_sc[gid][gl], sa8 = sh_s_sc[gid + 8][gl];
            f0 = fmaf((float)c0, sa0 * wsc0, f0); f1 = fmaf((float)c1, sa0 * wsc1, f1);
            f2 = fmaf((float)c2, sa8 * wsc0, f2); f3 = fmaf((float)c3, sa8 * wsc1, f3);
        }
        __syncthreads();
        float* sh_red = reinterpret_cast<float*>(sh_s_i8);
        sh_red[(warp * 16 + gid) * 8 + n0] = f0;
        sh_red[(warp * 16 + gid) * 8 + n0 + 1] = f1;
        sh_red[(warp * 16 + gid + 8) * 8 + n0] = f2;
        sh_red[(warp * 16 + gid + 8) * 8 + n0 + 1] = f3;
        __syncthreads();
        float val = 0.0f;
        const int rr_o = tid >> 3, n_o = tid & 7, j_o = j_base + n_o;
        const bool valid_o = (tid < 128) && (rr_o < r_count) && (j_o < total_m);
        if (valid_o) {
            if (USE_REG_INJ && j_o >= lowrank && inject_f16 != nullptr) {
                val = sh_inj[n_o][rr_o];
            } else {
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) val += sh_red[(w * 16 + rr_o) * 8 + n_o];
            }
        }
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (s != 0 && valid_o) *cluster.map_shared_rank(&sh_cta[s - 1][n_o][rr_o], 0) = val;
        cluster.sync();
        if (s == 0 && valid_o) {
            bufs.down_partials[(int64_t)(r_base + rr_o) * total_m + j_o] =
                val + sh_cta[0][n_o][rr_o] + sh_cta[1][n_o][rr_o] + sh_cta[2][n_o][rr_o];
        }
        gr_pdl_trigger();
    } else {

    float f_acc[R_TILE];
    #pragma unroll
    for (int rr = 0; rr < R_TILE; ++rr) f_acc[rr] = 0.0f;

    if (valid_j) {
        if constexpr (EXACT_INJECT_F16) {
            if (is_exact_inj) {
                const half* inj_row = inject_f16 + (int64_t)(j - lowrank) * k_dim + h_off;
                if ((reinterpret_cast<uintptr_t>(inj_row) & 15) == 0) {
                    const uint4* w8 = reinterpret_cast<const uint4*>(inj_row);
                    const int d8_lim = hidden_dim >> 3;
                    for (int c = lane; c < d8_lim; c += 32) {
                        uint4 wv = __ldg(w8 + c);
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            f_acc[rr] = gr_dot_f16x8(reinterpret_cast<const uint4*>(sh_s_f16[rr])[c], wv, f_acc[rr]);
                        }
                    }
                } else {
                    for (int d = lane; d < hidden_dim; d += 32) {
                        float wv = __half2float(__ldg(inj_row + d));
                        #pragma unroll
                        for (int rr = 0; rr < R_TILE; ++rr) {
                            f_acc[rr] = fmaf(__half2float(sh_s_f16[rr][d]), wv, f_acc[rr]);
                        }
                    }
                }
            }
        }
        if (!is_exact_inj) {
            if (vec16_ok) {
                const int4* w16 = reinterpret_cast<const int4*>(w_row);
                auto acc_g = [&](int g_idx, int4 wv) {
                    const int gl = g_idx - g_start;
                    const float wsc = __half2float(gr_ldg_half(w_sc_row + g_idx));
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr) {
                        int4 sv = reinterpret_cast<const int4*>(sh_s_i8[rr])[(gl << 3) + glane];
                        f_acc[rr] = fmaf((float)gr_dp4a_i4(sv, wv), sh_s_sc[rr][gl] * wsc, f_acc[rr]);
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
                    int4 tail_wv = (g + 8 < g_end) ? __ldcs(w16 + ((g + 8) << 3) + glane) : make_int4(0, 0, 0, 0);
                    acc_g(g, wv0);
                    acc_g(g + 4, wv1);
                    if (g + 8 < g_end) { acc_g(g + 8, tail_wv); g += 12; } else { g += 8; }
                } else if (has_pre0) {
                    acc_g(g, pre_wv0);
                    g += 4;
                }
                for (; g < g_end; g += 4) acc_g(g, __ldcs(w16 + (g << 3) + glane));
            } else {
                for (int g = g_start; g < g_end; ++g) {
                    const int gl = g - g_start;
                    const int k_base = g * 128;
                    const float wsc = __half2float(w_sc_row[g]);
                    #pragma unroll
                    for (int rr = 0; rr < R_TILE; ++rr) {
                        if (rr < r_count) {
                            int id = 0;
                            for (int i = lane; i < 128; i += 32) id += (int)sh_s_i8[rr][gl * 128 + i] * (int)w_row[k_base + i];
                            f_acc[rr] = fmaf((float)id, sh_s_sc[rr][gl] * wsc, f_acc[rr]);
                        }
                    }
                }
            }
        }
    }

    if (valid_j) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) f_acc[rr] = gr_warp_sum(f_acc[rr]);
        }
    }
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (s != 0 && valid_j && lane == 0) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) *cluster.map_shared_rank(&sh_cta[s - 1][warp][rr], 0) = f_acc[rr];
        }
    }
    cluster.sync();
    if (s == 0 && valid_j && lane == 0) {
        #pragma unroll
        for (int rr = 0; rr < R_TILE; ++rr) {
            if (rr < r_count) {
                float sum = f_acc[rr] + sh_cta[0][warp][rr] + sh_cta[1][warp][rr] + sh_cta[2][warp][rr];
                bufs.down_partials[(int64_t)(r_base + rr) * total_m + j] = sum;
            }
        }
    }
    gr_pdl_trigger();
    }
#else
    (void)streams_f32; (void)sublayer_out_f16; (void)prev_post_f32; (void)next_hc_norm_w;
    (void)down_i8; (void)down_sc; (void)inject_i8; (void)inject_sc; (void)inject_f16;
    (void)rms_eps; (void)rows; (void)hidden_dim; (void)hc_mult; (void)lowrank; (void)total_m; (void)bufs;
#endif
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
        cudaError_t down_err = (rows == 1) ? launch_down(std::integral_constant<int, 1>{})
                             : (rows == 2) ? launch_down(std::integral_constant<int, 2>{})
                             : (rows <= 4) ? launch_down(std::integral_constant<int, 4>{})
                                           : launch_down(std::integral_constant<int, 8>{});
        if (down_err != cudaSuccess) return ES_ERR_CUDA;

        // Step C: 8 outputs/CTA (128B-coalesced 4 k-groups x 8 cols), fused split-K partial reduction.
        auto launch_up = [&](auto r_tile_tag, auto sh_cap_tag) -> cudaError_t {
            constexpr int RT = decltype(r_tile_tag)::value, CAP = decltype(sh_cap_tag)::value;
            dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)((rows + RT - 1) / RT), 1);
            return launch_kernel_pdl(
                gr_mix_up_int8_decode_v2_kernel<RT, CAP, GR_INT8_SPLIT_K>, up_grid, dim3(128), 0, cu_stream,
                up_i8, (const half*)up_sc, (const half*)nullptr, (const float*)bufs.down_partials,
                post_out, (float*)dots_f32, bufs.inject_f32, (const half*)bufs.norm_s_f16, (half*)mixed_f16,
                rows, hidden_dim, hc_mult, lowrank, total_m, (float*)nullptr, (const half*)nullptr, (const float*)nullptr);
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
    GrStaticBufs bufs = (rows <= GR_SMALL_MAX_ROWS) ? get_gr_static_bufs() : get_gr_verify16_bufs();
    const int64_t k_hc = (int64_t)hc_mult * hidden_dim;
    if (gr_device_supports_pdl()) {
        auto launch_cluster = [&](auto rt_tag) -> cudaError_t {
            constexpr int RT = decltype(rt_tag)::value;
            unsigned ry = (unsigned)((rows + RT - 1) / RT);
            if (hidden_dim <= 2048) {
                dim3 g((unsigned)((total_m + 7) / 8) * 4u, ry, 1u);
                return launch_kernel_cluster_pdl(
                    gr_norm_down_cluster_int8_kernel<256, RT, EXACT_INJECT_F16>,
                    g, dim3(256), 4u, 0, cu_stream,
                    streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
                    down_i8, (const half*)down_sc, inject_i8, (const half*)inject_sc, (const half*)inject_f16,
                    rms_eps, rows, hidden_dim, hc_mult, lowrank, total_m, bufs);
            }
            constexpr int N_PER_CTA = (RT == 16) ? 8 : 10;
            dim3 g((unsigned)((total_m + N_PER_CTA - 1) / N_PER_CTA) * 4u, ry, 1u);
            return launch_kernel_cluster_pdl(
                gr_norm_down_cluster_int8_kernel<320, RT, EXACT_INJECT_F16>,
                g, dim3(320), 4u, 0, cu_stream,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32, (const half*)next_hc_norm_w,
                down_i8, (const half*)down_sc, inject_i8, (const half*)inject_sc, (const half*)inject_f16,
                rms_eps, rows, hidden_dim, hc_mult, lowrank, total_m, bufs);
        };
        cudaError_t l1_err = cudaSuccess;
        if (rows == 1) l1_err = launch_cluster(std::integral_constant<int, 1>{});
        else if (rows == 2) l1_err = launch_cluster(std::integral_constant<int, 2>{});
        else if (rows >= 16) l1_err = launch_cluster(std::integral_constant<int, 16>{});
        else if constexpr (!EXACT_INJECT_F16) l1_err = (rows <= 4) ? launch_cluster(std::integral_constant<int, 4>{}) : launch_cluster(std::integral_constant<int, 8>{});
        else l1_err = launch_cluster(std::integral_constant<int, 4>{});
        if (l1_err != cudaSuccess) return ES_ERR_CUDA;
        auto launch_up1 = [&](auto rt_tag) -> cudaError_t {
            constexpr int RT = decltype(rt_tag)::value;
            dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)((rows + RT - 1) / RT), 1u);
            return launch_kernel_pdl(
                gr_mix_up_int8_decode_v2_kernel<RT, 512, 1, true>, up_grid, dim3(128), 0, cu_stream,
                up_i8, (const half*)up_sc, (const half*)nullptr, (const float*)bufs.down_partials,
                post_out, (float*)dots_f32, bufs.inject_f32, (const half*)bufs.norm_s_f16, (half*)mixed_f16,
                rows, hidden_dim, hc_mult, lowrank, total_m,
                streams_f32, (const half*)sublayer_out_f16, prev_post_f32);
        };
        cudaError_t l2_err = (rows == 1) ? launch_up1(std::integral_constant<int, 1>{})
                           : (rows == 2) ? launch_up1(std::integral_constant<int, 2>{})
                           : (rows <= 4) ? launch_up1(std::integral_constant<int, 4>{})
                           : (rows < 16) ? launch_up1(std::integral_constant<int, 8>{})
                                         : launch_up1(std::integral_constant<int, 16>{});
        return l2_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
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
        auto launch_up_fb = [&](auto up_rt_tag) -> es_status_t {
            constexpr int URT = decltype(up_rt_tag)::value;
            dim3 up_grid((unsigned)((hidden_dim + 7) / 8), (unsigned)((rows + URT - 1) / URT), 1u);
            cudaError_t u_err = launch_kernel_pdl(
                gr_mix_up_int8_decode_v2_kernel<URT, 512, GR_INT8_SPLIT_K, false>, up_grid, dim3(128), 0, cu_stream,
                up_i8, (const half*)up_sc, (const half*)nullptr, (const float*)bufs.down_partials,
                post_out, (float*)dots_f32, bufs.inject_f32, (const half*)bufs.norm_s_f16, (half*)mixed_f16,
                rows, hidden_dim, hc_mult, lowrank, total_m,
                (float*)nullptr, (const half*)nullptr, (const float*)nullptr);
            return u_err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
        };
        return (rows >= 16) ? launch_up_fb(std::integral_constant<int, 16>{}) : launch_up_fb(r_tile_tag);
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
    return launch_kernel_pdl(
               gr_mix_up_int8_decode_v2_kernel<1, GR_DECODE_MAX_M, GR_INT8_SPLIT_K>,
               up_grid, dim3(128), 0, stream,
               up_i8, (const half*)up_sc,
               t_f16, (const float*)nullptr,
               (float*)nullptr, (float*)nullptr, (float*)nullptr,
               norm_s_f16,
               mixed_f16,
               rows, hidden_dim, hc_mult, lowrank, lowrank,
               (float*)nullptr, (const half*)nullptr, (const float*)nullptr) == cudaSuccess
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
        GrStaticBufs bufs = get_gr_static_bufs();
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
        GrStaticBufs bufs = get_gr_static_bufs();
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

}  // extern "C"
