#include "moe/moe_common.cuh"
#include "es_kernels/ops.h"
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <dlfcn.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>

extern "C" int32_t es_get_prefill_nvfp4_enabled(void);
extern "C" int32_t es_get_moe_ballot_verify_enabled(void);

namespace es_internal {

cudaError_t launch_moe_ballot_gu(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw);

cudaError_t launch_moe_ballot_dn(
    int32_t bits, int32_t cb, cudaStream_t stream,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* d_out_f32, int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* fused_out_f16 = nullptr, int* done_counters = nullptr,
    float* det_partials = nullptr);

bool try_moe_exl3_nvfp4_prefill(
    int32_t cb,
    MoeRuntimeWorkspace& ws,
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err);

cudaError_t launch_moe_group_fused_1cta(cudaStream_t, const MoeRuntimeWorkspace&, const int32_t*, const float*, int32_t, int32_t);
cudaError_t prealloc_moe_gu_splitk(int32_t, int32_t, int32_t, cudaStream_t);
cudaError_t prealloc_moe_dn_splitk(int32_t, int32_t, int32_t, cudaStream_t);
cudaError_t launch_moe_gu_grouped_ex(int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t, dim3, const MoeRuntimeWorkspace&, const half*, const int32_t*, const float*, const void* const*, const void* const*, const void* const*, const void* const*, const void* const*, const void* const*, half*, int32_t, int32_t, int32_t, const uint8_t*, const uint8_t*);
cudaError_t launch_moe_dn_grouped_ex(int32_t, int32_t, int32_t, int32_t, int32_t, cudaStream_t, dim3, const MoeRuntimeWorkspace&, const half*, const int32_t*, const float*, const void* const*, const void* const*, const void* const*, float*, int32_t, int32_t, int32_t, const uint8_t*, half*);

}  // namespace es_internal

namespace {

static MoeRuntimeWorkspace g_moe_ws_arr[16];

static MoeRuntimeWorkspace& get_moe_ws() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    return g_moe_ws_arr[dev];
}

__device__ float g_moe_splitk_partials[MOE_SPLITK_PARTIALS_CAP];
__device__ float g_moe_decode_out_f32[MOE_DECODE_OUT_F32_CAP];
__device__ int g_moe_down_done[16 * MOE_DECODE_DONE_CHUNKS];

__device__ __forceinline__ int moe_find_batch_expert(
    const int32_t* __restrict__ loc_off, int32_t B, int32_t p_loc)
{
    int lo = 0;
    int hi = B;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (loc_off[mid] <= p_loc) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Gather hidden_f16 rows for a batch of B active experts and apply per-expert suh + FWHT-128.
// Grid: ((hidden_dim + 127) / 128, (batch_pairs + 3) / 4, 1), block: 128 (4 warps/CTA).
__global__ __launch_bounds__(128)
void moe_gather_had_batch_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_loc_off,
    const void* const* __restrict__ d_suh_arr,
    half* __restrict__ x_buf,
    int32_t B,
    int32_t batch_pairs,
    int32_t hidden_dim,
    int32_t top_k)
{
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t p_loc = (int32_t)blockIdx.y * 4 + warp;
    if (p_loc >= batch_pairs) return;

    const int b = moe_find_batch_expert(d_batch_loc_off, B, p_loc);
    const int32_t eid = d_batch_eids[b];
    const int32_t global_pos = d_batch_pair_off[b] + (p_loc - d_batch_loc_off[b]);
    const int32_t pair = sorted_pairs[global_pos];
    const int32_t row = pair / top_k;
    const int koff = (int)blockIdx.x * 128;

    const half* suh = d_suh_arr ? (const half*)d_suh_arr[eid] : nullptr;
    const half* src = hidden_f16 + (int64_t)row * hidden_dim + koff;
    half* dst = x_buf + (int64_t)p_loc * hidden_dim + koff;

    if (suh) {
        es_half4 v = ((const es_half4*)src)[lane];
        es_half4 s = ((const es_half4*)(suh + koff))[lane];
        v.x = __hmul2(v.x, s.x);
        v.y = __hmul2(v.y, s.y);
        float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
        ((es_half4*)dst)[lane] = v;
    } else if (koff + lane * 4 < hidden_dim) {
        ((es_half4*)dst)[lane] = ((const es_half4*)src)[lane];
    }
}

// Fused gate_svh FWHT-128 + up_svh FWHT-128 + SwiGLU + down_suh FWHT-128 in-place.
// Grid: ((inter_dim + 127) / 128, (batch_pairs + 3) / 4, 1), block: 128 (4 warps/CTA).
__global__ __launch_bounds__(128)
void moe_svh_swiglu_dsuh_batch_kernel(
    half* __restrict__ gate_and_down_in,
    const half* __restrict__ up_out,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_loc_off,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_svh,
    const void* const* __restrict__ d_down_suh,
    int32_t B,
    int32_t batch_pairs,
    int32_t inter_dim)
{
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t p_loc = (int32_t)blockIdx.y * 4 + warp;
    if (p_loc >= batch_pairs) return;

    const int b = moe_find_batch_expert(d_batch_loc_off, B, p_loc);
    const int32_t eid = d_batch_eids[b];
    const int n0 = (int)blockIdx.x * 128;

    const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
    const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
    const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;

    half* g_ptr = gate_and_down_in + (int64_t)p_loc * inter_dim + n0;
    const half* u_ptr = up_out + (int64_t)p_loc * inter_dim + n0;

    const bool valid = (n0 + lane * 4 < inter_dim);
    es_half4 vg = {}, vu = {};
    if (valid) {
        vg = ((const es_half4*)g_ptr)[lane];
        vu = ((const es_half4*)u_ptr)[lane];
    }

    float g0 = __half2float(__low2half(vg.x)), g1 = __half2float(__high2half(vg.x));
    float g2 = __half2float(__low2half(vg.y)), g3 = __half2float(__high2half(vg.y));
    if (g_svh) {
        float s0 = g0 + g1, d0 = g0 - g1, s1 = g2 + g3, d1 = g2 - g3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        es_half4 tv;
        tv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        tv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
        es_half4 sc = ((const es_half4*)(g_svh + n0))[lane];
        tv.x = __hmul2(tv.x, sc.x);
        tv.y = __hmul2(tv.y, sc.y);
        g0 = __half2float(__low2half(tv.x)); g1 = __half2float(__high2half(tv.x));
        g2 = __half2float(__low2half(tv.y)); g3 = __half2float(__high2half(tv.y));
    }

    float u0 = __half2float(__low2half(vu.x)), u1 = __half2float(__high2half(vu.x));
    float u2 = __half2float(__low2half(vu.y)), u3 = __half2float(__high2half(vu.y));
    if (u_svh) {
        float s0 = u0 + u1, d0 = u0 - u1, s1 = u2 + u3, d1 = u2 - u3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        es_half4 tv;
        tv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        tv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
        es_half4 sc = ((const es_half4*)(u_svh + n0))[lane];
        tv.x = __hmul2(tv.x, sc.x);
        tv.y = __hmul2(tv.y, sc.y);
        u0 = __half2float(__low2half(tv.x)); u1 = __half2float(__high2half(tv.x));
        u2 = __half2float(__low2half(tv.y)); u3 = __half2float(__high2half(tv.y));
    }

    float a0 = (g0 / (1.0f + expf(-g0))) * u0;
    float a1 = (g1 / (1.0f + expf(-g1))) * u1;
    float a2 = (g2 / (1.0f + expf(-g2))) * u2;
    float a3 = (g3 / (1.0f + expf(-g3))) * u3;
    es_half4 va;
    va.x = __floats2half2_rn(a0, a1);
    va.y = __floats2half2_rn(a2, a3);

    if (d_suh) {
        es_half4 sc = ((const es_half4*)(d_suh + n0))[lane];
        va.x = __hmul2(va.x, sc.x);
        va.y = __hmul2(va.y, sc.y);
        float v0 = __half2float(__low2half(va.x)), v1 = __half2float(__high2half(va.x));
        float v2 = __half2float(__low2half(va.y)), v3 = __half2float(__high2half(va.y));
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        va.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        va.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    }

    if (valid) {
        ((es_half4*)g_ptr)[lane] = va;
    }
}

// Fused down_svh FWHT-128 + routing weight multiply + FP32 atomicAdd scatter into out_f32.
// Grid: ((hidden_dim + 511) / 512, batch_pairs, 1), block: 128 (4 warps/CTA along hidden_dim).
__global__ __launch_bounds__(128)
void moe_svh_scatter_add_batch_kernel(
    const half* __restrict__ down_out,
    const float* __restrict__ d_weights,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_loc_off,
    const void* const* __restrict__ d_down_svh,
    float* __restrict__ out_f32,
    int32_t B,
    int32_t batch_pairs,
    int32_t hidden_dim,
    int32_t top_k,
    half* __restrict__ det_partials = nullptr)
{
    constexpr float r_scale = 0.088388347648f;
    const int32_t p_loc = (int32_t)blockIdx.x;
    if (p_loc >= batch_pairs) return;

    __shared__ int32_t sh_pair;
    __shared__ int32_t sh_row;
    __shared__ float sh_rw;
    __shared__ const half* sh_d_svh;
    if (threadIdx.x == 0) {
        const int b = moe_find_batch_expert(d_batch_loc_off, B, p_loc);
        const int32_t eid = d_batch_eids[b];
        const int32_t global_pos = d_batch_pair_off[b] + (p_loc - d_batch_loc_off[b]);
        const int32_t pair = sorted_pairs[global_pos];
        sh_pair = pair;
        sh_row = ((top_k & (top_k - 1)) == 0) ? (pair >> (__ffs(top_k) - 1)) : (pair / top_k);
        sh_rw = d_weights[pair];
        sh_d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = ((int)blockIdx.y * 4 + warp) * 128;
    if (n0 >= hidden_dim) return;

    const int32_t row = sh_row;
    const float rw = sh_rw;
    const half* d_svh = sh_d_svh;
    const half* src = down_out + (int64_t)p_loc * hidden_dim + n0;

    if (n0 + 128 <= hidden_dim) {
        es_half4 vd = es_load_128_half_warp(src, lane);
        float2 v01 = __half22float2(vd.x);
        float2 v23 = __half22float2(vd.y);
        float d0 = v01.x, d1 = v01.y, d2 = v23.x, d3 = v23.y;

        if (d_svh) {
            float s0 = d0 + d1, df0 = d0 - d1, s1 = d2 + d3, df1 = d2 - d3;
            float h0 = s0 + s1, h1 = df0 + df1, h2 = s0 - s1, h3 = df0 - df1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            es_half4 sc = es_load_128_half_warp(d_svh + n0, lane);
            float2 sc0 = __half22float2(sc.x);
            float2 sc1 = __half22float2(sc.y);
            const float rws = rw * r_scale;
            d0 = (h0 * rws) * sc0.x;
            d1 = (h1 * rws) * sc0.y;
            d2 = (h2 * rws) * sc1.x;
            d3 = (h3 * rws) * sc1.y;
        } else {
            d0 *= rw;
            d1 *= rw;
            d2 *= rw;
            d3 *= rw;
        }

        if (det_partials != nullptr) {
            half* dp = det_partials + (int64_t)sh_pair * hidden_dim + n0 + lane * 4;
            es_half4 h;
            h.x = __floats2half2_rn(d0, d1);
            h.y = __floats2half2_rn(d2, d3);
            if ((((uintptr_t)dp) & 7) == 0) {
                *reinterpret_cast<es_half4*>(dp) = h;
            } else {
                dp[0] = __low2half(h.x);
                dp[1] = __high2half(h.x);
                dp[2] = __low2half(h.y);
                dp[3] = __high2half(h.y);
            }
        } else {
            float* row_dst = out_f32 + (int64_t)row * hidden_dim + n0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            float* dp = row_dst + lane * 4;
            asm volatile(
                "red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                :: "l"(dp), "f"(d0), "f"(d1), "f"(d2), "f"(d3)
                : "memory");
#else
            __shared__ float sh_out[4][128];
            sh_out[warp][lane * 4 + 0] = d0;
            sh_out[warp][lane * 4 + 1] = d1;
            sh_out[warp][lane * 4 + 2] = d2;
            sh_out[warp][lane * 4 + 3] = d3;
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int col = i * 32 + lane;
                atomicAdd(row_dst + col, sh_out[warp][col]);
            }
#endif
        }
    } else if (n0 + lane * 4 < hidden_dim) {
        es_half4 vd = ((const es_half4*)src)[lane];
        float2 v01 = __half22float2(vd.x);
        float2 v23 = __half22float2(vd.y);
        if (det_partials != nullptr) {
            half* dp = det_partials + (int64_t)sh_pair * hidden_dim + n0 + lane * 4;
            if (n0 + lane * 4 + 4 <= hidden_dim && ((((uintptr_t)dp) & 7) == 0)) {
                es_half4 h;
                h.x = __floats2half2_rn(rw * v01.x, rw * v01.y);
                h.y = __floats2half2_rn(rw * v23.x, rw * v23.y);
                *reinterpret_cast<es_half4*>(dp) = h;
            } else {
                const int col = n0 + lane * 4;
                if (col + 0 < hidden_dim) dp[0] = __float2half_rn(rw * v01.x);
                if (col + 1 < hidden_dim) dp[1] = __float2half_rn(rw * v01.y);
                if (col + 2 < hidden_dim) dp[2] = __float2half_rn(rw * v23.x);
                if (col + 3 < hidden_dim) dp[3] = __float2half_rn(rw * v23.y);
            }
        } else {
            float* dp = out_f32 + (int64_t)row * hidden_dim + n0 + lane * 4;
            atomicAdd(dp + 0, rw * v01.x);
            atomicAdd(dp + 1, rw * v01.y);
            atomicAdd(dp + 2, rw * v23.x);
            atomicAdd(dp + 3, rw * v23.y);
        }
    }
}

// Padded strided-batched FP8 MoE kernels:
// Data layout per batch: [B, N_pad, dim] where active rows for expert b are r in [0, d_batch_counts[b]).

// Compute global absmax of hidden_f16 and active experts' gate_suh / up_suh once per layer.
// d_fp8_scales layout:
//   [0]=h_amax(u32), [1]=scale_gate(f32), [2]=g_suh_amax(u32), [3]=scale_up(f32),
//   [4]=act_amax(u32), [5]=scale_act(f32), [6]=scale_w(1.0f), [7]=u_suh_amax(u32).
__global__ __launch_bounds__(256)
void moe_hidden_suh_amax_kernel(
    const half* __restrict__ hidden_f16,
    size_t hidden_elems,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_up_suh,
    const int32_t* __restrict__ d_active_eids,
    int32_t num_active,
    int32_t hidden_dim,
    uint32_t* __restrict__ d_fp8_scales)
{
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    float h_max = 0.0f;
    const size_t h_vec8 = hidden_elems >> 3;
    const uint4* h4 = reinterpret_cast<const uint4*>(hidden_f16);
    for (size_t i = tid; i < h_vec8; i += stride) {
        uint4 q = h4[i];
        half2 a0 = __habs2(*reinterpret_cast<const half2*>(&q.x));
        half2 a1 = __habs2(*reinterpret_cast<const half2*>(&q.y));
        half2 a2 = __habs2(*reinterpret_cast<const half2*>(&q.z));
        half2 a3 = __habs2(*reinterpret_cast<const half2*>(&q.w));
        half2 m01 = __hmax2(a0, a1);
        half2 m23 = __hmax2(a2, a3);
        half2 m = __hmax2(m01, m23);
        float2 mf = __half22float2(m);
        h_max = fmaxf(h_max, fmaxf(mf.x, mf.y));
    }

    float g_max = 0.0f;
    float u_max = 0.0f;
    const size_t suh_vec8_per_exp = (size_t)(hidden_dim >> 3);
    const size_t total_suh_vec8 = (size_t)num_active * suh_vec8_per_exp;
    const bool has_g = (d_gate_suh != nullptr);
    const bool has_u = (d_up_suh != nullptr && d_up_suh != d_gate_suh);
    if (has_g || has_u) {
        for (size_t i = tid; i < total_suh_vec8; i += stride) {
            const int32_t e_idx = (int32_t)(i / suh_vec8_per_exp);
            const size_t c = i - (size_t)e_idx * suh_vec8_per_exp;
            const int32_t eid = d_active_eids[e_idx];
            if (has_g) {
                const half* sp = (const half*)d_gate_suh[eid];
                if (sp) {
                    uint4 q = reinterpret_cast<const uint4*>(sp)[c];
                    half2 m = __hmax2(
                        __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.x)),
                                __habs2(*reinterpret_cast<const half2*>(&q.y))),
                        __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.z)),
                                __habs2(*reinterpret_cast<const half2*>(&q.w))));
                    float2 mf = __half22float2(m);
                    g_max = fmaxf(g_max, fmaxf(mf.x, mf.y));
                }
            }
            if (has_u) {
                const half* sp = (const half*)d_up_suh[eid];
                if (sp) {
                    uint4 q = reinterpret_cast<const uint4*>(sp)[c];
                    half2 m = __hmax2(
                        __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.x)),
                                __habs2(*reinterpret_cast<const half2*>(&q.y))),
                        __hmax2(__habs2(*reinterpret_cast<const half2*>(&q.z)),
                                __habs2(*reinterpret_cast<const half2*>(&q.w))));
                    float2 mf = __half22float2(m);
                    u_max = fmaxf(u_max, fmaxf(mf.x, mf.y));
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, off));
        g_max = fmaxf(g_max, __shfl_xor_sync(0xffffffffu, g_max, off));
        u_max = fmaxf(u_max, __shfl_xor_sync(0xffffffffu, u_max, off));
    }
    __shared__ float sh_h[8], sh_g[8], sh_u[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sh_h[warp] = h_max;
        sh_g[warp] = g_max;
        sh_u[warp] = u_max;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float hm = 0.0f, gm = 0.0f, um = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            hm = fmaxf(hm, sh_h[w]);
            gm = fmaxf(gm, sh_g[w]);
            um = fmaxf(um, sh_u[w]);
        }
        if (!(hm <= 65504.0f)) hm = 65504.0f;
        if (!(gm <= 65504.0f)) gm = 65504.0f;
        if (!(um <= 65504.0f)) um = 65504.0f;
        if (hm > 0.0f) atomicMax(&d_fp8_scales[0], __float_as_uint(hm));
        if (gm > 0.0f) atomicMax(&d_fp8_scales[2], __float_as_uint(gm));
        if (um > 0.0f) atomicMax(&d_fp8_scales[7], __float_as_uint(um));
    }
}

// Single-pass fused Gate (+Up if x_up_fp8 != nullptr) gather + FWHT-128 + FP8 E4M3 quant + tail zero-pad.
// Grid: ((hidden_dim + 511) / 512, B * n_pad, 1), block: 128 (4 warps/CTA along hidden_dim).
__global__ __launch_bounds__(128)
void moe_gather_had_padded_fp8_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_counts,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_up_suh,
    __nv_fp8_e4m3* __restrict__ x_gate_fp8,
    __nv_fp8_e4m3* __restrict__ x_up_fp8,
    uint32_t* __restrict__ d_fp8_scales,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k)
{
    constexpr float r_scale = 0.088388347648f;
    // Conservative upper bound for FWHT-128 output: |FWHT_128(x * suh)| <= sqrt(128) * h_amax * suh_amax.
    // Dividing by 448.0 (FP8 E4M3 max) guarantees zero overflow while keeping typical values in [1..100].
    constexpr float fwht_fp8_k = 11.314f / 448.0f;

    const float h_amax = __uint_as_float(d_fp8_scales[0]);
    const float g_suh_amax = d_gate_suh ? __uint_as_float(d_fp8_scales[2]) : 1.0f;
    const float u_suh_amax = (x_up_fp8 && d_up_suh) ? __uint_as_float(d_fp8_scales[7]) : g_suh_amax;

    const float g_bound = h_amax * (g_suh_amax > 0.0f ? g_suh_amax : 1.0f);
    const float u_bound = h_amax * (u_suh_amax > 0.0f ? u_suh_amax : 1.0f);
    const float scale_g = (g_bound > 1e-6f) ? (d_gate_suh ? (g_bound * fwht_fp8_k) : (g_bound / 240.0f)) : 1.0f;
    const float scale_u = (u_bound > 1e-6f) ? (d_up_suh ? (u_bound * fwht_fp8_k) : (u_bound / 240.0f)) : 1.0f;
    const float inv_scale_g = 1.0f / scale_g;
    const float inv_scale_u = 1.0f / scale_u;

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        float* fbuf = reinterpret_cast<float*>(d_fp8_scales);
        fbuf[1] = scale_g;
        fbuf[3] = scale_u;
        fbuf[6] = 1.0f;
        d_fp8_scales[4] = 0u;  // Reset act_amax for this batch's SwiGLU stage.
    }

    const int32_t slot = (int32_t)blockIdx.x;
    const int32_t b = slot / n_pad;
    const int32_t r = slot - b * n_pad;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int koff = ((int)blockIdx.y * 4 + warp) * 128;
    if (koff >= hidden_dim) return;

    const int64_t dst_off = (int64_t)slot * hidden_dim + koff;
    if (r >= d_batch_counts[b]) {
        reinterpret_cast<uint32_t*>(x_gate_fp8 + dst_off)[lane] = 0u;
        if (x_up_fp8) {
            reinterpret_cast<uint32_t*>(x_up_fp8 + dst_off)[lane] = 0u;
        }
        return;
    }

    __shared__ int32_t sh_row;
    __shared__ const half* sh_g_suh;
    __shared__ const half* sh_u_suh;
    if (threadIdx.x == 0) {
        const int32_t eid = d_batch_eids[b];
        const int32_t pair = sorted_pairs[d_batch_pair_off[b] + r];
        sh_row = ((top_k & (top_k - 1)) == 0) ? (pair >> (__ffs(top_k) - 1)) : (pair / top_k);
        sh_g_suh = d_gate_suh ? (const half*)d_gate_suh[eid] : nullptr;
        sh_u_suh = (x_up_fp8 && d_up_suh) ? (const half*)d_up_suh[eid] : nullptr;
    }
    __syncthreads();

    const half* src = hidden_f16 + (int64_t)sh_row * hidden_dim + koff;
    const es_half4 x_raw = es_load_128_half_warp(src, lane);

    // Gate branch -> direct FP8 E4M3 store
    {
        const half* suh = sh_g_suh;
        float o0, o1, o2, o3;
        if (suh) {
            es_half4 s = es_load_128_half_warp(suh + koff, lane);
            es_half4 v;
            v.x = __hmul2(x_raw.x, s.x);
            v.y = __hmul2(x_raw.y, s.y);
            float2 f01 = __half22float2(v.x);
            float2 f23 = __half22float2(v.y);
            float s0 = f01.x + f01.y, d0 = f01.x - f01.y, s1 = f23.x + f23.y, d1 = f23.x - f23.y;
            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            const float rs = r_scale * inv_scale_g;
            o0 = h0 * rs; o1 = h1 * rs; o2 = h2 * rs; o3 = h3 * rs;
        } else {
            float2 f01 = __half22float2(x_raw.x);
            float2 f23 = __half22float2(x_raw.y);
            o0 = f01.x * inv_scale_g; o1 = f01.y * inv_scale_g;
            o2 = f23.x * inv_scale_g; o3 = f23.y * inv_scale_g;
        }
        __nv_fp8x2_e4m3 p0(make_float2(o0, o1));
        __nv_fp8x2_e4m3 p1(make_float2(o2, o3));
        uint32_t packed = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p0)) |
                          ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p1)) << 16);
        reinterpret_cast<uint32_t*>(x_gate_fp8 + dst_off)[lane] = packed;
    }

    // Up branch -> direct FP8 E4M3 store (only when d_gate_suh != d_up_suh)
    if (x_up_fp8) {
        const half* suh = sh_u_suh;
        float o0, o1, o2, o3;
        if (suh) {
            es_half4 s = es_load_128_half_warp(suh + koff, lane);
            es_half4 v;
            v.x = __hmul2(x_raw.x, s.x);
            v.y = __hmul2(x_raw.y, s.y);
            float2 f01 = __half22float2(v.x);
            float2 f23 = __half22float2(v.y);
            float s0 = f01.x + f01.y, d0 = f01.x - f01.y, s1 = f23.x + f23.y, d1 = f23.x - f23.y;
            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
            const float rs = r_scale * inv_scale_u;
            o0 = h0 * rs; o1 = h1 * rs; o2 = h2 * rs; o3 = h3 * rs;
        } else {
            float2 f01 = __half22float2(x_raw.x);
            float2 f23 = __half22float2(x_raw.y);
            o0 = f01.x * inv_scale_u; o1 = f01.y * inv_scale_u;
            o2 = f23.x * inv_scale_u; o3 = f23.y * inv_scale_u;
        }
        __nv_fp8x2_e4m3 p0(make_float2(o0, o1));
        __nv_fp8x2_e4m3 p1(make_float2(o2, o3));
        uint32_t packed = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p0)) |
                          ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p1)) << 16);
        __stcs(reinterpret_cast<uint32_t*>(x_up_fp8 + dst_off) + lane, packed);
    }
}

// Quantize padded [B, N_pad, dim] FP16 -> FP8 E4M3 (zeroing tail rows r >= d_batch_counts[b]).
// Warp-per-row layout: zero 64-bit integer divisions, coalesced 128-bit loads and 64-bit stores.
// Grid: ((B * n_pad + 3) / 4, 1, 1), block: 128 (4 warps/CTA).
__global__ __launch_bounds__(128)
void moe_f16_to_fp8_padded_kernel(
    const half* __restrict__ src_f16,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    const int32_t* __restrict__ d_batch_counts,
    uint32_t* __restrict__ d_fp8_scales,
    int32_t amax_idx,
    int32_t scale_idx,
    int32_t B,
    int32_t n_pad,
    int32_t dim)
{
    const float amax = __uint_as_float(d_fp8_scales[amax_idx]);
    const float scale_x = (amax > 1e-6f) ? (amax / 240.0f) : 1.0f;
    const float inv_scale_x = 1.0f / scale_x;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float* fbuf = reinterpret_cast<float*>(d_fp8_scales);
        fbuf[scale_idx] = scale_x;
        fbuf[6] = 1.0f;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t slot = (int32_t)blockIdx.x * 4 + warp;
    if (slot >= B * n_pad) return;

    const int32_t b = slot / n_pad;
    const int32_t r = slot - b * n_pad;
    const int32_t vec8_per_row = dim >> 3;
    const size_t row_base = (size_t)slot * (size_t)vec8_per_row;
    const uint4* x4 = reinterpret_cast<const uint4*>(src_f16) + row_base;
    uint2* y2 = reinterpret_cast<uint2*>(dst_fp8) + row_base;

    if (r >= d_batch_counts[b]) {
        for (int32_t c = lane; c < vec8_per_row; c += 32) {
            y2[c] = make_uint2(0u, 0u);
        }
        return;
    }

    for (int32_t c = lane; c < vec8_per_row; c += 32) {
        uint4 q = x4[c];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
        f0.x *= inv_scale_x; f0.y *= inv_scale_x;
        f1.x *= inv_scale_x; f1.y *= inv_scale_x;
        f2.x *= inv_scale_x; f2.y *= inv_scale_x;
        f3.x *= inv_scale_x; f3.y *= inv_scale_x;
        __nv_fp8x2_e4m3 p0(f0);
        __nv_fp8x2_e4m3 p1(f1);
        __nv_fp8x2_e4m3 p2(f2);
        __nv_fp8x2_e4m3 p3(f3);
        uint32_t lo = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p0)) |
                      ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p1)) << 16);
        uint32_t hi = (uint32_t)(*reinterpret_cast<const uint16_t*>(&p2)) |
                      ((uint32_t)(*reinterpret_cast<const uint16_t*>(&p3)) << 16);
        y2[c] = make_uint2(lo, hi);
    }
}

// Fused gate_svh + up_svh + SwiGLU + down_suh + act absmax on padded [B, N_pad, inter_dim].
// Packed warp-per-128-chunk layout (zero idle warps for non-512-multiple inter_dim like 640).
// Grid: ((B * max_c * (inter_dim >> 7) + 3) / 4, 1, 1), block: 128 (4 warps/CTA).
__global__ __launch_bounds__(128)
void moe_svh_swiglu_dsuh_padded_absmax_kernel(
    half* __restrict__ gate_and_down_in,
    const half* __restrict__ up_out,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_counts,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_svh,
    const void* const* __restrict__ d_down_suh,
    uint32_t* __restrict__ d_fp8_scales,
    int32_t B,
    int32_t max_c,
    int32_t n_pad,
    int32_t inter_dim)
{
    constexpr float r_scale = 0.088388347648f;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t chunks_per_row = inter_dim >> 7;
    const int32_t total_tasks = B * max_c * chunks_per_row;
    const int32_t task = (int32_t)blockIdx.x * 4 + warp;

    float local_max = 0.0f;
    if (task < total_tasks) {
        const int32_t slot = task / chunks_per_row;
        const int32_t n0 = (task - slot * chunks_per_row) << 7;
        const int32_t b = slot / max_c;
        const int32_t r = slot - b * max_c;

        if (r < d_batch_counts[b]) {
            const int32_t eid = d_batch_eids[b];
            const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
            const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
            const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;

            const int64_t p_pad = (int64_t)b * n_pad + r;
            half* g_ptr = gate_and_down_in + p_pad * inter_dim + n0;
            const half* u_ptr = up_out + p_pad * inter_dim + n0;

            es_half4 vg = es_load_128_half_warp(g_ptr, lane);
            es_half4 vu = es_load_128_half_warp(u_ptr, lane);

            float2 gf01 = __half22float2(vg.x), gf23 = __half22float2(vg.y);
            float g0 = gf01.x, g1 = gf01.y, g2 = gf23.x, g3 = gf23.y;
            if (g_svh) {
                float s0 = g0 + g1, d0 = g0 - g1, s1 = g2 + g3, d1 = g2 - g3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                es_half4 sc = es_load_128_half_warp(g_svh + n0, lane);
                float2 sc0 = __half22float2(sc.x), sc1 = __half22float2(sc.y);
                g0 = (h0 * r_scale) * sc0.x;
                g1 = (h1 * r_scale) * sc0.y;
                g2 = (h2 * r_scale) * sc1.x;
                g3 = (h3 * r_scale) * sc1.y;
            }

            float2 uf01 = __half22float2(vu.x), uf23 = __half22float2(vu.y);
            float u0 = uf01.x, u1 = uf01.y, u2 = uf23.x, u3 = uf23.y;
            if (u_svh) {
                float s0 = u0 + u1, d0 = u0 - u1, s1 = u2 + u3, d1 = u2 - u3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                es_half4 sc = es_load_128_half_warp(u_svh + n0, lane);
                float2 sc0 = __half22float2(sc.x), sc1 = __half22float2(sc.y);
                u0 = (h0 * r_scale) * sc0.x;
                u1 = (h1 * r_scale) * sc0.y;
                u2 = (h2 * r_scale) * sc1.x;
                u3 = (h3 * r_scale) * sc1.y;
            }

            float a0 = (g0 / (1.0f + __expf(-g0))) * u0;
            float a1 = (g1 / (1.0f + __expf(-g1))) * u1;
            float a2 = (g2 / (1.0f + __expf(-g2))) * u2;
            float a3 = (g3 / (1.0f + __expf(-g3))) * u3;

            es_half4 va;
            if (d_suh) {
                es_half4 sc = es_load_128_half_warp(d_suh + n0, lane);
                float2 sc0 = __half22float2(sc.x), sc1 = __half22float2(sc.y);
                float v0 = a0 * sc0.x, v1 = a1 * sc0.y, v2 = a2 * sc1.x, v3 = a3 * sc1.y;
                float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                a0 = h0 * r_scale; a1 = h1 * r_scale; a2 = h2 * r_scale; a3 = h3 * r_scale;
            }
            va.x = __floats2half2_rn(a0, a1);
            va.y = __floats2half2_rn(a2, a3);
            es_store_128_half_warp(g_ptr, va, lane);
            local_max = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float sh_m[4];
    if (lane == 0) sh_m[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
        if (!(m <= 65504.0f)) m = 65504.0f;
        if (m > 0.0f) atomicMax(&d_fp8_scales[4], __float_as_uint(m));
    }
}

// Fused down_svh FWHT-128 + routing weight multiply + L2-friendly FP16x2 scatter-add directly into out_f16.
// Cuts atomic output footprint in half (52 MB vs 104 MB -> L2 resident) and eliminates f32->f16 conversion pass.
// Grid: (B * max_c, (hidden_dim + 511) / 512, 1), block: 128 (4 warps/CTA along hidden_dim).
__global__ __launch_bounds__(128)
void moe_svh_scatter_add_padded_f16_kernel(
    const half* __restrict__ down_out,
    const float* __restrict__ d_weights,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_batch_eids,
    const int32_t* __restrict__ d_batch_pair_off,
    const int32_t* __restrict__ d_batch_counts,
    const void* const* __restrict__ d_down_svh,
    half* __restrict__ out_f16,
    int32_t max_c,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k,
    half* __restrict__ det_partials = nullptr)
{
    constexpr float r_scale = 0.088388347648f;
    const int32_t slot = (int32_t)blockIdx.x;
    const int32_t b = slot / max_c;
    const int32_t r = slot - b * max_c;
    if (r >= d_batch_counts[b]) return;

    __shared__ int32_t sh_pair;
    __shared__ int32_t sh_row;
    __shared__ float sh_rw;
    __shared__ const half* sh_d_svh;
    if (threadIdx.x == 0) {
        const int32_t eid = d_batch_eids[b];
        const int32_t pair = sorted_pairs[d_batch_pair_off[b] + r];
        sh_pair = pair;
        sh_row = ((top_k & (top_k - 1)) == 0) ? (pair >> (__ffs(top_k) - 1)) : (pair / top_k);
        sh_rw = d_weights[pair];
        sh_d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = ((int)blockIdx.y * 4 + warp) * 128;
    if (n0 >= hidden_dim) return;

    const int64_t p_pad = (int64_t)b * n_pad + r;
    const int32_t row = sh_row;
    const float rw = sh_rw;
    const half* d_svh = sh_d_svh;
    const half* src = down_out + p_pad * hidden_dim + n0;

    es_half4 vd = es_load_128_half_warp(src, lane);
    float2 v01 = __half22float2(vd.x);
    float2 v23 = __half22float2(vd.y);
    float d0 = v01.x, d1 = v01.y, d2 = v23.x, d3 = v23.y;

    if (d_svh) {
        moe_fwht128_warp(d0, d1, d2, d3, lane, rw * r_scale);
        es_half4 sc = es_load_128_half_warp(d_svh + n0, lane);
        float2 sc0 = __half22float2(sc.x);
        float2 sc1 = __half22float2(sc.y);
        d0 *= sc0.x;
        d1 *= sc0.y;
        d2 *= sc1.x;
        d3 *= sc1.y;
    } else {
        d0 *= rw;
        d1 *= rw;
        d2 *= rw;
        d3 *= rw;
    }

    if (det_partials != nullptr) {
        half* dp = det_partials + (int64_t)sh_pair * hidden_dim + n0 + lane * 4;
        if (n0 + lane * 4 + 4 <= hidden_dim && ((((uintptr_t)dp) & 7) == 0)) {
            es_half4 h;
            h.x = __floats2half2_rn(d0, d1);
            h.y = __floats2half2_rn(d2, d3);
            *reinterpret_cast<es_half4*>(dp) = h;
        } else {
            const int col = n0 + lane * 4;
            if (col + 0 < hidden_dim) dp[0] = __float2half_rn(d0);
            if (col + 1 < hidden_dim) dp[1] = __float2half_rn(d1);
            if (col + 2 < hidden_dim) dp[2] = __float2half_rn(d2);
            if (col + 3 < hidden_dim) dp[3] = __float2half_rn(d3);
        }
        return;
    }

    half2 h01 = __floats2half2_rn(d0, d1);
    half2 h23 = __floats2half2_rn(d2, d3);
    half* dp = out_f16 + (int64_t)row * hidden_dim + n0 + lane * 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t u01 = *reinterpret_cast<const uint32_t*>(&h01);
    uint32_t u23 = *reinterpret_cast<const uint32_t*>(&h23);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" :: "l"(dp), "r"(u01) : "memory");
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" :: "l"(dp + 2), "r"(u23) : "memory");
#else
    atomicAdd(reinterpret_cast<__half2*>(dp), h01);
    atomicAdd(reinterpret_cast<__half2*>(dp + 2), h23);
#endif
}

__global__ __launch_bounds__(256)
void moe_f32_to_f16_vec4_kernel(
    const float* __restrict__ src,
    half* __restrict__ dst,
    size_t n_elems)
{
    es_internal::es_pdl_wait();
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = idx4 << 2;
    if (base + 3 < n_elems && (((uintptr_t)src & 15) == 0) && (((uintptr_t)dst & 7) == 0)) {
        float4 v = reinterpret_cast<const float4*>(src)[idx4];
        es_half4 h;
        h.x = __floats2half2_rn(v.x, v.y);
        h.y = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<es_half4*>(dst)[idx4] = h;
    } else {
        for (size_t i = base; i < base + 4 && i < n_elems; ++i) {
            dst[i] = __float2half_rn(src[i]);
        }
    }
    es_internal::es_pdl_trigger_block();
}

__global__ __launch_bounds__(64)
void moe_det_reduce_f16_to_f16_vec8_kernel(
    const half* __restrict__ det_partials,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    half* __restrict__ out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t hidden_dim)
{
    const int32_t col8 = (int32_t)(blockIdx.x * 64u + threadIdx.x), r = (int32_t)blockIdx.y, h8 = hidden_dim >> 3;
    const int64_t row_e_base = (int64_t)r * top_k;
    const uint4* base8 = reinterpret_cast<const uint4*>(det_partials) + row_e_base * h8 + col8;
    const int lane = (int)(threadIdx.x & 31);
    bool ok = (r < rows && top_k <= 32 && lane < top_k) &&
              (!d_expert_ids || ((uint32_t)d_expert_ids[row_e_base + lane] < (uint32_t)MOE_MAX_EXPERTS)) &&
              (!d_weights || d_weights[row_e_base + lane] != 0.0f);
    const uint32_t valid_mask = __ballot_sync(0xffffffffu, ok);
    es_internal::es_pdl_wait();
    if (r < rows && col8 < h8) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            if (top_k <= 32 ? !((valid_mask >> k) & 1u) :
                ((d_expert_ids && (uint32_t)d_expert_ids[row_e_base + k] >= (uint32_t)MOE_MAX_EXPERTS) ||
                 (d_weights && d_weights[row_e_base + k] == 0.0f))) continue;
            const uint4 q = base8[(int64_t)k * h8];
            const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
            const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
            const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
            a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y;
            a4 += f45.x; a5 += f45.y; a6 += f67.x; a7 += f67.y;
        }
        half2 h01 = __floats2half2_rn(a0, a1), h23 = __floats2half2_rn(a2, a3);
        half2 h45 = __floats2half2_rn(a4, a5), h67 = __floats2half2_rn(a6, a7);
        uint4 outv = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
            *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
        reinterpret_cast<uint4*>(out_f16)[(int64_t)r * h8 + col8] = outv;
    }
    es_internal::es_pdl_trigger_block();
}

__global__ __launch_bounds__(256)
void moe_det_reduce_f16_to_f16_kernel(
    const half* __restrict__ det_partials,
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    half* __restrict__ out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t hidden_dim)
{
    es_internal::es_pdl_wait();
    const int32_t col = (int32_t)(blockIdx.x * 256u + threadIdx.x);
    const int32_t r = (int32_t)blockIdx.y;
    if (r < rows && col < hidden_dim) {
        float acc = 0.0f;
        const int64_t row_e_base = (int64_t)r * top_k;
        const int64_t row_base = row_e_base * hidden_dim + col;
        for (int k = 0; k < top_k; ++k) {
            if (d_expert_ids) {
                const int32_t eid = d_expert_ids[row_e_base + k];
                if (eid < 0 || eid >= MOE_MAX_EXPERTS) continue;
            }
            if (d_weights && d_weights[row_e_base + k] == 0.0f) continue;
            acc += __half2float(det_partials[row_base + (int64_t)k * hidden_dim]);
        }
        out_f16[(int64_t)r * hidden_dim + col] = __float2half_rn(acc);
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void moe_group_count_kernel(
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    int32_t* __restrict__ counts,
    int32_t total_pairs)
{
    int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    es_internal::es_pdl_wait();
    if (p < total_pairs) {
        int32_t eid = d_expert_ids[p];
        float rw = d_weights[p];
        if (eid >= 0 && eid < MOE_MAX_EXPERTS && rw != 0.0f) atomicAdd(&counts[eid], 1);
    }
    es_internal::es_pdl_trigger_block();
}

__global__ void moe_group_scan_tiles_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ tile_eid,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t tile_tm = MOE_GROUP_TM)
{
    // Single-CTA scan over MOE_MAX_EXPERTS (2048 ints -> 8 per thread for 256 threads).
    constexpr int EPT = MOE_MAX_EXPERTS / 256;
    __shared__ int32_t sh_pair_sum[256];
    __shared__ int32_t sh_tile_sum[256];

    int tid = (int)threadIdx.x;
    int base = tid * EPT;
    int32_t c_loc[EPT];
    int32_t p_sum = 0, t_sum = 0;
    es_internal::es_pdl_wait();
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int32_t c = counts[base + i];
        c_loc[i] = c;
        p_sum += c;
        t_sum += (c + tile_tm - 1) / tile_tm;
    }
    sh_pair_sum[tid] = p_sum;
    sh_tile_sum[tid] = t_sum;
    __syncthreads();

    // Exclusive scan over 256 threads (single thread 0 is ~256 adds, <1 us, zero bank conflicts).
    if (tid == 0) {
        int32_t p_acc = 0, t_acc = 0;
        for (int i = 0; i < 256; ++i) {
            int32_t pv = sh_pair_sum[i], tv = sh_tile_sum[i];
            sh_pair_sum[i] = p_acc; sh_tile_sum[i] = t_acc;
            p_acc += pv; t_acc += tv;
        }
        offsets[MOE_MAX_EXPERTS] = p_acc;
        *d_num_tiles = t_acc;
    }
    __syncthreads();

    int32_t p_cur = sh_pair_sum[tid], t_cur = sh_tile_sum[tid];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int32_t e = base + i, c = c_loc[i];
        offsets[e] = p_cur; write_pos[e] = p_cur;
        int32_t rem = c, s = p_cur;
        while (rem > 0) {
            int32_t len = rem > tile_tm ? tile_tm : rem;
            tile_eid[t_cur] = e; tile_start[t_cur] = s; tile_len[t_cur] = len;
            t_cur += 1; s += len; rem -= len;
        }
        p_cur += c;
    }
    es_internal::es_pdl_trigger_block();
}

// Deterministic token-to-expert bucket scatter: processes pairs in strictly
// ascending chunk order without atomicAdd(&write_pos[eid], 1) so every expert
// bucket receives its pairs in identical, strictly ascending pair-index order.
__global__ __launch_bounds__(256) void moe_group_scatter_kernel(
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs)
{
    __shared__ int32_t sh_eid[256];
    const int tid = (int)threadIdx.x;
    es_internal::es_pdl_wait();

    for (int32_t base = 0; base < total_pairs; base += 256) {
        const int32_t chunk_len = (total_pairs - base < 256) ? (total_pairs - base) : 256;
        const int32_t p = base + tid;
        int32_t eid = -1;
        if (tid < chunk_len) {
            const int32_t raw_eid = d_expert_ids[p];
            const float rw = d_weights[p];
            if (raw_eid >= 0 && raw_eid < MOE_MAX_EXPERTS && rw != 0.0f) eid = raw_eid;
        }
        sh_eid[tid] = eid;
        __syncthreads();

        int32_t rank = 0;
        bool is_last = true;
        if (eid >= 0) {
            #pragma unroll 8
            for (int j = 0; j < chunk_len; ++j) {
                if (sh_eid[j] == eid) {
                    if (j < tid) ++rank;
                    else if (j > tid) is_last = false;
                }
            }
            sorted_pairs[write_pos[eid] + rank] = p;
        }
        __syncthreads();
        if (eid >= 0 && is_last) write_pos[eid] += rank + 1;
        __syncthreads();
    }
    es_internal::es_pdl_trigger_block();
}

// CUDA 13.4+ cublasGemmGroupedBatchedEx hot-expert MoE prefill path (rows >= 512, uniform & mixed bpw).
// Returns true if executed (with status in *out_err), or false to cleanly fall back to TM=64 grouped kernels.
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120600
struct MoeCublasPinnedHost {
    int32_t counts[MOE_MAX_EXPERTS];
    int32_t eids[MOE_MAX_EXPERTS];
    int32_t pair_off[MOE_MAX_EXPERTS];
    int32_t loc_off[2 * MOE_MAX_EXPERTS];
    int32_t batch_counts[MOE_MAX_EXPERTS];
    void* ptr_w[MOE_MAX_EXPERTS];
    void* ptr_x[MOE_MAX_EXPERTS];
    void* ptr_gate[MOE_MAX_EXPERTS];
    void* ptr_up[MOE_MAX_EXPERTS];
};

struct MoeCublasHostState {
    MoeCublasPinnedHost* pinned = nullptr;
    cudaEvent_t counts_ev = nullptr;
    cudaEvent_t h2d_ev = nullptr;
    bool h2d_recorded = false;

    bool ensure_init() {
        if (!pinned) {
            if (cudaHostAlloc((void**)&pinned, sizeof(MoeCublasPinnedHost), cudaHostAllocDefault) != cudaSuccess) {
                pinned = nullptr;
                return false;
            }
        }
        if (!counts_ev) {
            if (cudaEventCreateWithFlags(&counts_ev, cudaEventDisableTiming) != cudaSuccess) {
                counts_ev = nullptr;
                return false;
            }
        }
        if (!h2d_ev) {
            if (cudaEventCreateWithFlags(&h2d_ev, cudaEventDisableTiming) != cudaSuccess) {
                h2d_ev = nullptr;
                return false;
            }
        }
        return true;
    }
};

static MoeCublasHostState g_moe_cublas_host_arr[16];

static MoeCublasHostState& get_moe_cublas_host() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    return g_moe_cublas_host_arr[dev];
}

struct MoeCublasLtApi {
    using CreateFn = cublasStatus_t (*)(cublasLtHandle_t*);
    using DescCreateFn = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using DescSetAttrFn = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using DescDestroyFn = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using LayoutCreateFn = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using LayoutSetAttrFn = cublasStatus_t (*)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
    using LayoutDestroyFn = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using PrefCreateFn = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using PrefSetAttrFn = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
    using PrefDestroyFn = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using HeuristicFn = cublasStatus_t (*)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
        cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using MatmulFn = cublasStatus_t (*)(
        cublasLtHandle_t, cublasLtMatmulDesc_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        const void*, cublasLtMatrixLayout_t,
        const void*, const void*, cublasLtMatrixLayout_t,
        void*, cublasLtMatrixLayout_t,
        const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    CreateFn create = nullptr;
    DescCreateFn desc_create = nullptr;
    DescSetAttrFn desc_set_attr = nullptr;
    DescDestroyFn desc_destroy = nullptr;
    LayoutCreateFn layout_create = nullptr;
    LayoutSetAttrFn layout_set_attr = nullptr;
    LayoutDestroyFn layout_destroy = nullptr;
    PrefCreateFn pref_create = nullptr;
    PrefSetAttrFn pref_set_attr = nullptr;
    PrefDestroyFn pref_destroy = nullptr;
    HeuristicFn get_heuristic = nullptr;
    MatmulFn matmul = nullptr;
    bool ready = false;
};

static const MoeCublasLtApi& get_moe_cublaslt_api() {
    static MoeCublasLtApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        auto resolve = [](void* handle, const char* sym) -> void* {
            void* p = dlsym(RTLD_DEFAULT, sym);
            if (!p && handle) p = dlsym(handle, sym);
            return p;
        };
        void* dl = nullptr;
        if (!dlsym(RTLD_DEFAULT, "cublasLtMatmul")) {
            dl = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so.12", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcublasLt.so", RTLD_LAZY | RTLD_LOCAL);
        }
        api.create          = reinterpret_cast<MoeCublasLtApi::CreateFn>(resolve(dl, "cublasLtCreate"));
        api.desc_create     = reinterpret_cast<MoeCublasLtApi::DescCreateFn>(resolve(dl, "cublasLtMatmulDescCreate"));
        api.desc_set_attr   = reinterpret_cast<MoeCublasLtApi::DescSetAttrFn>(resolve(dl, "cublasLtMatmulDescSetAttribute"));
        api.desc_destroy    = reinterpret_cast<MoeCublasLtApi::DescDestroyFn>(resolve(dl, "cublasLtMatmulDescDestroy"));
        api.layout_create   = reinterpret_cast<MoeCublasLtApi::LayoutCreateFn>(resolve(dl, "cublasLtMatrixLayoutCreate"));
        api.layout_set_attr = reinterpret_cast<MoeCublasLtApi::LayoutSetAttrFn>(resolve(dl, "cublasLtMatrixLayoutSetAttribute"));
        api.layout_destroy  = reinterpret_cast<MoeCublasLtApi::LayoutDestroyFn>(resolve(dl, "cublasLtMatrixLayoutDestroy"));
        api.pref_create     = reinterpret_cast<MoeCublasLtApi::PrefCreateFn>(resolve(dl, "cublasLtMatmulPreferenceCreate"));
        api.pref_set_attr   = reinterpret_cast<MoeCublasLtApi::PrefSetAttrFn>(resolve(dl, "cublasLtMatmulPreferenceSetAttribute"));
        api.pref_destroy    = reinterpret_cast<MoeCublasLtApi::PrefDestroyFn>(resolve(dl, "cublasLtMatmulPreferenceDestroy"));
        api.get_heuristic   = reinterpret_cast<MoeCublasLtApi::HeuristicFn>(resolve(dl, "cublasLtMatmulAlgoGetHeuristic"));
        api.matmul          = reinterpret_cast<MoeCublasLtApi::MatmulFn>(resolve(dl, "cublasLtMatmul"));
        api.ready = api.create && api.desc_create && api.desc_set_attr && api.desc_destroy &&
                    api.layout_create && api.layout_set_attr && api.layout_destroy &&
                    api.pref_create && api.pref_set_attr && api.pref_destroy &&
                    api.get_heuristic && api.matmul;
    });
    return api;
}

static bool moe_device_is_sm120_plus() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static int8_t cached[16] = {};
    if (cached[dev] != 0) return cached[dev] == 2;
    int major = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               major >= 10);
    cached[dev] = ok ? 2 : 1;
    return ok;
}

static int32_t moe_device_sm_count() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    static int32_t cached[16] = {};
    if (cached[dev] == 0)
        cached[dev] = (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) ? (int32_t)sms : 128;
    return cached[dev];
}

static bool run_moe_cublaslt_fp8_strided(
    const void* w_fp8_bmk,
    const void* x_fp8_bnk,
    void* y_f16_bnm,
    const float* d_scale_w,
    const float* d_scale_x,
    int32_t B,
    int32_t M,
    int32_t N,
    int32_t K,
    cudaStream_t stream)
{
    const MoeCublasLtApi& api = get_moe_cublaslt_api();
    if (!api.ready) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;

    struct PlanCacheEntry {
        bool valid = false;
        int dev = -1;
        int32_t B = 0, M = 0, N = 0, K = 0;
        const float* sa = nullptr;
        const float* sb = nullptr;
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t algo = {};
    };
    constexpr int CACHE_SZ = 512;
    constexpr int PROBE_MAX = 16;

    cublasLtHandle_t lt_h = nullptr;
    void* ws_ptr = nullptr;
    size_t ws_bytes = 0;
    bool plan_hit = false;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulAlgo_t cached_algo = {};

    static std::mutex mu;
    static cublasLtHandle_t handles[16] = {};
    static void* ws_ptrs[16] = {};
    static size_t ws_caps[16] = {};
    static PlanCacheEntry plan_cache[CACHE_SZ];

    uint64_t pa = reinterpret_cast<uintptr_t>(d_scale_w);
    uint64_t pb = reinterpret_cast<uintptr_t>(d_scale_x);
    uint32_t h = (uint32_t)dev * 2654435761u ^ ((uint32_t)B * 40503u) ^
                 ((uint32_t)M * 2246822519u) ^ ((uint32_t)N * 3266489917u) ^
                 ((uint32_t)K * 668265263u) ^ (uint32_t)(pa ^ (pa >> 16)) ^
                 ((uint32_t)(pb ^ (pb >> 16)) * 1597334677u);
    int base_slot = (int)(h & (CACHE_SZ - 1));

    // Hold mu across lookup, insertion, and async cublasLtMatmul CPU submission so
    // concurrent slot eviction never destroys live descriptors.
    std::lock_guard<std::mutex> lock(mu);
    lt_h = handles[dev];
    if (!lt_h) {
        if (api.create(&lt_h) != CUBLAS_STATUS_SUCCESS) return false;
        handles[dev] = lt_h;
    }
    if (!ws_ptrs[dev]) {
        size_t want = 32ULL * 1024ULL * 1024ULL;
        void* p = nullptr;
        if (cudaMalloc(&p, want) == cudaSuccess) {
            ws_ptrs[dev] = p;
            ws_caps[dev] = want;
        }
    }
    ws_ptr = ws_ptrs[dev];
    ws_bytes = ws_caps[dev];
    for (int p = 0; p < PROBE_MAX; ++p) {
        const PlanCacheEntry& e = plan_cache[(base_slot + p) & (CACHE_SZ - 1)];
        if (!e.valid) break;
        if (e.dev == dev && e.B == B && e.M == M && e.N == N && e.K == K &&
            e.sa == d_scale_w && e.sb == d_scale_x) {
            op_desc = e.op_desc;
            a_desc = e.a_desc;
            b_desc = e.b_desc;
            c_desc = e.c_desc;
            cached_algo = e.algo;
            plan_hit = true;
            break;
        }
    }

    if (!plan_hit) {
        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup_new = [&]() {
            if (pref) api.pref_destroy(pref);
            if (c_desc) api.layout_destroy(c_desc);
            if (b_desc) api.layout_destroy(b_desc);
            if (a_desc) api.layout_destroy(a_desc);
            if (op_desc) api.desc_destroy(op_desc);
        };

        if (api.desc_create(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }
        cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
        int8_t fast_accum = 1;
        const void* sa_p = (const void*)d_scale_w;
        const void* sb_p = (const void*)d_scale_x;
        if (api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_p, sizeof(sa_p)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_p, sizeof(sb_p)) != CUBLAS_STATUS_SUCCESS ||
            api.desc_set_attr(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }

        if (api.layout_create(&a_desc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)M, (int64_t)K) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&b_desc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)N, (int64_t)K) != CUBLAS_STATUS_SUCCESS ||
            api.layout_create(&c_desc, CUDA_R_16F, (uint64_t)M, (uint64_t)N, (int64_t)M) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }
        if (B > 1) {
            int32_t batch_cnt = B;
            int64_t strA = (int64_t)M * K;
            int64_t strB = (int64_t)N * K;
            int64_t strC = (int64_t)M * N;
            if (api.layout_set_attr(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_cnt, sizeof(batch_cnt)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB)) != CUBLAS_STATUS_SUCCESS ||
                api.layout_set_attr(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC)) != CUBLAS_STATUS_SUCCESS) {
                cleanup_new(); return false;
            }
        }

        if (api.pref_create(&pref) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }
        uint64_t max_ws = (uint64_t)ws_bytes;
        if (api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS) {
            cleanup_new(); return false;
        }
        cublasLtMatmulHeuristicResult_t heur = {};
        int returned = 0;
        cublasStatus_t hst = api.get_heuristic(
            lt_h, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);
        api.pref_destroy(pref);
        pref = nullptr;
        if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            cleanup_new(); return false;
        }
        cached_algo = heur.algo;

        int ins_slot = base_slot;
        for (int p = 0; p < PROBE_MAX; ++p) {
            int s = (base_slot + p) & (CACHE_SZ - 1);
            if (!plan_cache[s].valid) {
                ins_slot = s;
                break;
            }
        }
        PlanCacheEntry& dst = plan_cache[ins_slot];
        if (dst.valid) {
            if (dst.c_desc) api.layout_destroy(dst.c_desc);
            if (dst.b_desc) api.layout_destroy(dst.b_desc);
            if (dst.a_desc) api.layout_destroy(dst.a_desc);
            if (dst.op_desc) api.desc_destroy(dst.op_desc);
        }
        dst = PlanCacheEntry{true, dev, B, M, N, K, d_scale_w, d_scale_x,
                             op_desc, a_desc, b_desc, c_desc, cached_algo};
    }

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = api.matmul(
        lt_h, op_desc, &alpha, w_fp8_bmk, a_desc, x_fp8_bnk, b_desc, &beta,
        y_f16_bnm, c_desc, y_f16_bnm, c_desc, &cached_algo, ws_ptr, ws_bytes, stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

// Blackwell (sm_120+) strided-batched FP8 E4M3 MoE prefill path (rows >= 128 with max_c >= 4 guard, uniform & mixed bpw).
// Sorts active experts by token count descending, groups into L2-resident B <= 16 batches with tight padding,
// fuses Gate+Up gather + FWHT-128 + FP8 quant into a single pass (eliminating FP16 intermediate roundtrips),
// reconstructs EXL3 weights directly to 1-byte FP8 E4M3, runs 3 cached strided-batched cublasLtMatmul FP8 calls
// per batch, and scatters directly into out_f16 via L2-resident FP16x2 reductions.
template <int cb>
static bool try_moe_exl3_fp8_strided_cublas(
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err)
{
    if ((hidden_dim & 127) != 0 || (inter_dim & 127) != 0) {
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (!get_moe_cublaslt_api().ready) {
        return false;
    }

    const size_t recon_max_bytes = es_internal::get_recon_f16_max_bytes();
    const size_t w_fp8_bytes = (size_t)hidden_dim * (size_t)inter_dim;
    if (w_fp8_bytes == 0 || w_fp8_bytes > recon_max_bytes) {
        return false;
    }
    // Keep reconstructed FP8 weight batch + activations + FP16 output L2-resident (~26-32 MB weights).
    constexpr int MAX_BATCH_EXPERTS = 16;
    constexpr size_t L2_WEIGHT_BUDGET = 32ULL * 1024ULL * 1024ULL;
    const size_t budget = recon_max_bytes < L2_WEIGHT_BUDGET ? recon_max_bytes : L2_WEIGHT_BUDGET;
    int max_B = (int)(budget / w_fp8_bytes);
    if (max_B > MAX_BATCH_EXPERTS) max_B = MAX_BATCH_EXPERTS;
    if (max_B < 1) max_B = 1;

    MoeRuntimeWorkspace& ws = get_moe_ws();
    MoeCublasHostState& ch = get_moe_cublas_host();
    if (!ch.ensure_init()) return false;
    MoeCublasPinnedHost* ph = ch.pinned;

    if (cudaMemcpyAsync(ph->counts, ws.counts, MOE_MAX_EXPERTS * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaEventRecord(ch.counts_ev, stream) != cudaSuccess ||
        cudaEventSynchronize(ch.counts_ev) != cudaSuccess) {
        return false;
    }

    const size_t out_elems = (size_t)rows * (size_t)hidden_dim;

    int32_t h_offsets[MOE_MAX_EXPERTS + 1];
    int32_t active_eids[MOE_MAX_EXPERTS];
    int32_t num_active = 0;
    int32_t off_acc = 0;
    int32_t max_c_all = 0;
    for (int32_t e = 0; e < MOE_MAX_EXPERTS; ++e) {
        h_offsets[e] = off_acc;
        int32_t c = ph->counts[e];
        if (c > 0) {
            active_eids[num_active++] = e;
            off_acc += c;
            if (c > max_c_all) max_c_all = c;
        }
    }
    h_offsets[MOE_MAX_EXPERTS] = off_acc;

    if (num_active == 0) {
        *out_err = cudaMemsetAsync(out_f16, 0, out_elems * sizeof(half), stream);
        return true;
    }
    // Guard small-batch over-padding: avoid strided n_pad=16 when the busiest expert has < 4 tokens.
    if (max_c_all < 8 || off_acc < num_active * 8) {
        return false;
    }

    // Sort active experts by token count descending (insertion sort on <= 2048 items, <5 us).
    for (int32_t i = 1; i < num_active; ++i) {
        int32_t key_e = active_eids[i];
        int32_t key_c = ph->counts[key_e];
        int32_t j = i - 1;
        while (j >= 0 && ph->counts[active_eids[j]] < key_c) {
            active_eids[j + 1] = active_eids[j];
            --j;
        }
        active_eids[j + 1] = key_e;
    }

    if (ch.h2d_recorded) {
        if (cudaEventSynchronize(ch.h2d_ev) != cudaSuccess) {
            return false;
        }
    }

    struct Fp8BatchInfo {
        int32_t exp_start;
        int32_t exp_count;
        int32_t max_c;
        int32_t n_pad;
    };
    Fp8BatchInfo batches[MOE_MAX_EXPERTS];
    int32_t num_batches = 0;
    int32_t peak_B = 0;
    size_t peak_padded_rows = 0;

    int32_t* h_eids = ph->eids;
    int32_t* h_pair_off = ph->pair_off;
    int32_t* h_bcounts = ph->batch_counts;

    const size_t max_padded_rows_target = (recon_max_bytes >= (256ULL << 20)) ? 32768ULL : 8192ULL;
    int32_t idx = 0;
    while (idx < num_active) {
        int32_t b_start = idx;
        int32_t max_c = ph->counts[active_eids[idx]];
        int32_t n_pad = (max_c + 15) & ~15;
        int32_t b_cnt = 0;
        while (idx < num_active && b_cnt < max_B) {
            int32_t e = active_eids[idx];
            int32_t c = ph->counts[e];
            if (b_cnt > 0 && (size_t)(b_cnt + 1) * (size_t)n_pad > max_padded_rows_target) {
                break;
            }
            // Tight padding guard: split batch if token count drops below 75% of max_c (for max_c > 64).
            if (b_cnt > 0 && max_c > 64 && c * 4 < max_c * 3) {
                break;
            }
            h_eids[idx] = e;
            h_pair_off[idx] = h_offsets[e];
            h_bcounts[idx] = c;
            ++b_cnt;
            ++idx;
        }
        batches[num_batches++] = Fp8BatchInfo{b_start, b_cnt, max_c, n_pad};
        if (b_cnt > peak_B) peak_B = b_cnt;
        size_t pr = (size_t)b_cnt * (size_t)n_pad;
        if (pr > peak_padded_rows) peak_padded_rows = pr;
    }

    void* w_recon_fp8 = (void*)es_internal::get_recon_f16_scratch((size_t)peak_B * w_fp8_bytes, stream);
    if (!w_recon_fp8) return false;

    const bool same_gu_suh = (d_gate_suh == d_up_suh);
    const size_t max_dim = (size_t)(hidden_dim > inter_dim ? hidden_dim : inter_dim);
    const size_t need_down_f16_halfs = peak_padded_rows * (size_t)hidden_dim;
    const size_t x_gate_fp8_bytes = peak_padded_rows * max_dim;
    const size_t need_x_fp8_bytes = same_gu_suh ? x_gate_fp8_bytes : (x_gate_fp8_bytes + peak_padded_rows * (size_t)hidden_dim);
    const size_t need_inter_halfs = (size_t)2 * peak_padded_rows * (size_t)inter_dim;
    if (ws.ensure_fp8_batch(
            need_down_f16_halfs, 0, need_x_fp8_bytes, need_inter_halfs, stream) != cudaSuccess) {
        return false;
    }

    if (cudaMemcpyAsync(ws.d_batch_eids, h_eids, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_batch_pair_off, h_pair_off, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_batch_counts, h_bcounts, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    if (cudaEventRecord(ch.h2d_ev, stream) == cudaSuccess) {
        ch.h2d_recorded = true;
    }

    half* down_out_f16 = ws.cublas_x_buf;
    __nv_fp8_e4m3* x_gate_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(ws.cublas_x_fp8_buf);
    __nv_fp8_e4m3* x_up_fp8 = same_gu_suh ? nullptr : (x_gate_fp8 + x_gate_fp8_bytes);
    half* gate_out = ws.cublas_inter_buf;
    half* up_out = ws.cublas_inter_buf + peak_padded_rows * (size_t)inter_dim;

    uint32_t* d_scales = ws.d_fp8_scales;
    const float* d_scale_gate = reinterpret_cast<const float*>(d_scales) + 1;
    const float* d_scale_up = same_gu_suh ? d_scale_gate : (reinterpret_cast<const float*>(d_scales) + 3);
    const float* d_scale_act = reinterpret_cast<const float*>(d_scales) + 5;
    const float* d_scale_w = reinterpret_cast<const float*>(d_scales) + 6;

    // Once per layer: compute hidden_f16 and suh absmax for single-pass FP8 gather.
    {
        cudaError_t err = cudaMemsetAsync(d_scales, 0, 8 * sizeof(uint32_t), stream);
        if (err != cudaSuccess) { *out_err = err; return true; }
        unsigned amax_blocks = (unsigned)(((out_elems >> 3) + 255) / 256);
        if (amax_blocks > 512) amax_blocks = 512;
        if (amax_blocks == 0) amax_blocks = 1;
        moe_hidden_suh_amax_kernel<<<amax_blocks, 256, 0, stream>>>(
            hidden_f16, out_elems, d_gate_suh, d_up_suh,
            ws.d_batch_eids, num_active, hidden_dim, d_scales);
        err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }
    }

    const int32_t hid_blk = (hidden_dim + 511) / 512;
    const int32_t gu_ntiles = inter_dim >> 4;
    const int32_t gu_ktiles = hidden_dim >> 4;
    const int32_t dn_ntiles = hidden_dim >> 4;
    const int32_t dn_ktiles = inter_dim >> 4;
    const bool det_mode = (es_get_deterministic_mode() != 0);
    const size_t det_elems = (size_t)rows * (size_t)top_k * (size_t)hidden_dim;
    const bool use_det = (det_mode || det_elems * sizeof(half) <= (128ULL << 20)) &&
                         (ws.ensure_prefill_det_partials(det_elems, stream) == cudaSuccess);

    for (int32_t bi_idx = 0; bi_idx < num_batches; ++bi_idx) {
        const Fp8BatchInfo& bi = batches[bi_idx];
        const int32_t B = bi.exp_count;
        const int32_t max_c = bi.max_c;
        const int32_t n_pad = bi.n_pad;
        const int32_t* d_eids_b = ws.d_batch_eids + bi.exp_start;
        const int32_t* d_poff_b = ws.d_batch_pair_off + bi.exp_start;
        const int32_t* d_cnts_b = ws.d_batch_counts + bi.exp_start;

        dim3 gu_recon_grid((unsigned)gu_ntiles, (unsigned)((gu_ktiles + 3) / 4), (unsigned)B);
        dim3 dn_recon_grid((unsigned)dn_ntiles, (unsigned)((dn_ktiles + 3) / 4), (unsigned)B);

        // 1. Single-pass fused Gate (+Up if !same_gu_suh) gather + FWHT-128 + FP8 quant + tail zero-pad.
        dim3 gather_grid((unsigned)(B * n_pad), (unsigned)hid_blk, 1);
        moe_gather_had_padded_fp8_kernel<<<gather_grid, 128, 0, stream>>>(
            hidden_f16, ws.sorted_pairs, d_eids_b, d_poff_b, d_cnts_b,
            d_gate_suh, d_up_suh, x_gate_fp8, x_up_fp8, d_scales,
            n_pad, hidden_dim, top_k);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }

        // 2. Reconstruct Gate weights [B, inter_dim, hidden_dim] directly to FP8 + strided-batched FP8 GEMM.
        err = es_internal::launch_exl3_reconstruct_fp8_batch_bits(
            cb, gu_recon_grid, dim3(128, 1, 1), stream,
            d_gate_trellis, d_eids_b, w_recon_fp8, hidden_dim, inter_dim, gate_up_bpw,
            gate_up_bpw == 0 ? d_gate_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_cublaslt_fp8_strided(
                w_recon_fp8, x_gate_fp8, gate_out, d_scale_w, d_scale_gate,
                B, inter_dim, n_pad, hidden_dim, stream)) {
            if (bi_idx == 0) return false;  // Clean fallback before touching out_f16.
            *out_err = cudaErrorUnknown;
            return true;
        }

        if (bi_idx == 0 && !use_det) {
            err = cudaMemsetAsync(out_f16, 0, out_elems * sizeof(half), stream);
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 3. Reconstruct Up weights + strided-batched FP8 GEMM (directly from x_up_fp8 or x_gate_fp8).
        err = es_internal::launch_exl3_reconstruct_fp8_batch_bits(
            cb, gu_recon_grid, dim3(128, 1, 1), stream,
            d_up_trellis, d_eids_b, w_recon_fp8, hidden_dim, inter_dim, gate_up_bpw,
            gate_up_bpw == 0 ? d_up_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_cublaslt_fp8_strided(
                w_recon_fp8, same_gu_suh ? x_gate_fp8 : x_up_fp8, up_out, d_scale_w, d_scale_up,
                B, inter_dim, n_pad, hidden_dim, stream)) {
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 4. Packed fused gate_svh + up_svh + SwiGLU + down_suh + act absmax in-place into gate_out.
        {
            const int32_t act_tasks = B * max_c * (inter_dim >> 7);
            const unsigned act_blocks = (unsigned)((act_tasks + 3) / 4);
            moe_svh_swiglu_dsuh_padded_absmax_kernel<<<act_blocks, 128, 0, stream>>>(
                gate_out, up_out, d_eids_b, d_cnts_b,
                d_gate_svh, d_up_svh, d_down_suh, d_scales,
                B, max_c, n_pad, inter_dim);
            err = cudaGetLastError();
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 5. Warp-per-row quantize act_f16 -> x_gate_fp8.
        {
            const unsigned q_blocks = (unsigned)((B * n_pad + 3) / 4);
            moe_f16_to_fp8_padded_kernel<<<q_blocks, 128, 0, stream>>>(
                gate_out, x_gate_fp8, d_cnts_b, d_scales, 4, 5, B, n_pad, inter_dim);
            err = cudaGetLastError();
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 6. Reconstruct Down weights + strided-batched FP8 GEMM into down_out_f16.
        err = es_internal::launch_exl3_reconstruct_fp8_batch_bits(
            cb, dn_recon_grid, dim3(128, 1, 1), stream,
            d_down_trellis, d_eids_b, w_recon_fp8, inter_dim, hidden_dim, down_bpw,
            down_bpw == 0 ? d_down_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        if (!run_moe_cublaslt_fp8_strided(
                w_recon_fp8, x_gate_fp8, down_out_f16, d_scale_w, d_scale_act,
                B, hidden_dim, n_pad, inter_dim, stream)) {
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 7. Direct scatter into det_partials (deterministic) or FP16x2 scatter-add into out_f16.
        dim3 scatter_grid((unsigned)(B * max_c), (unsigned)hid_blk, 1);
        moe_svh_scatter_add_padded_f16_kernel<<<scatter_grid, 128, 0, stream>>>(
            down_out_f16, d_weights, ws.sorted_pairs, d_eids_b, d_poff_b, d_cnts_b,
            d_down_svh, out_f16, max_c, n_pad, hidden_dim, top_k,
            use_det ? ws.prefill_det_partials : nullptr);
        err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }
    }

    if (use_det) {
        *out_err = es_internal::launch_moe_det_reduce_f16_to_f16(
            ws.prefill_det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim, stream);
    } else {
        *out_err = cudaSuccess;
    }
    return true;
}
#endif

template <int cb>
static bool try_moe_exl3_grouped_cublas(
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    cudaError_t* out_err)
{
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120600
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }

    const size_t recon_max_bytes = es_internal::get_recon_f16_max_bytes();
    const size_t w_elems = (size_t)hidden_dim * (size_t)inter_dim;
    const size_t w_bytes = w_elems * sizeof(half);
    if (w_bytes == 0 || w_bytes > recon_max_bytes) {
        return false;
    }
    constexpr int MAX_BATCH_EXPERTS = 64;
    int max_B = (int)(recon_max_bytes / w_bytes);
    if (max_B > MAX_BATCH_EXPERTS) max_B = MAX_BATCH_EXPERTS;
    if (max_B < 1) return false;

    cublasHandle_t cublas_h = es_internal::get_es_cublas_handle(stream);
    if (!cublas_h) return false;

    MoeRuntimeWorkspace& ws = get_moe_ws();
    MoeCublasHostState& ch = get_moe_cublas_host();
    if (!ch.ensure_init()) return false;
    MoeCublasPinnedHost* ph = ch.pinned;

    if (cudaMemcpyAsync(ph->counts, ws.counts, MOE_MAX_EXPERTS * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaEventRecord(ch.counts_ev, stream) != cudaSuccess ||
        cudaEventSynchronize(ch.counts_ev) != cudaSuccess) {
        return false;
    }

    const size_t out_elems = (size_t)rows * (size_t)hidden_dim;
    const unsigned cvt_blocks = (unsigned)(((out_elems + 3) / 4 + 255) / 256);

    int32_t h_offsets[MOE_MAX_EXPERTS + 1];
    int32_t active_eids[MOE_MAX_EXPERTS];
    int32_t num_active = 0;
    int32_t off_acc = 0;
    for (int32_t e = 0; e < MOE_MAX_EXPERTS; ++e) {
        h_offsets[e] = off_acc;
        int32_t c = ph->counts[e];
        if (c > 0) {
            active_eids[num_active++] = e;
            off_acc += c;
        }
    }
    h_offsets[MOE_MAX_EXPERTS] = off_acc;

    if (num_active == 0) {
        cudaError_t err = cudaMemsetAsync(ws.out_f32, 0, out_elems * sizeof(float), stream);
        if (err == cudaSuccess) {
            err = es_internal::launch_kernel_pdl(
                moe_f32_to_f16_vec4_kernel,
                dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
                ws.out_f32, out_f16, out_elems);
        }
        *out_err = err;
        return true;
    }

    if (ch.h2d_recorded) {
        if (cudaEventSynchronize(ch.h2d_ev) != cudaSuccess) {
            return false;
        }
    }

    struct BatchInfo {
        int32_t exp_start;
        int32_t exp_count;
        int32_t loc_off_base;
        int32_t batch_pairs;
    };
    BatchInfo batches[MOE_MAX_EXPERTS];
    int32_t num_batches = 0;
    int32_t peak_B = 0;
    int32_t peak_batch_pairs = 0;

    int32_t* h_eids = ph->eids;
    int32_t* h_pair_off = ph->pair_off;
    int32_t* h_loc_off = ph->loc_off;
    int32_t loc_cursor = 0;

    const int32_t batch_pairs_target = (recon_max_bytes >= (256ULL << 20)) ? 16384 : 4096;
    int32_t idx = 0;
    while (idx < num_active) {
        int32_t b_start = idx;
        int32_t b_cnt = 0;
        int32_t b_pairs = 0;
        int32_t lo_base = loc_cursor;
        h_loc_off[loc_cursor++] = 0;
        while (idx < num_active && b_cnt < max_B) {
            int32_t e = active_eids[idx];
            int32_t c = ph->counts[e];
            if (b_cnt > 0 && b_pairs + c > batch_pairs_target) {
                break;
            }
            h_eids[idx] = e;
            h_pair_off[idx] = h_offsets[e];
            b_pairs += c;
            h_loc_off[loc_cursor++] = b_pairs;
            ++b_cnt;
            ++idx;
        }
        batches[num_batches++] = BatchInfo{b_start, b_cnt, lo_base, b_pairs};
        if (b_cnt > peak_B) peak_B = b_cnt;
        if (b_pairs > peak_batch_pairs) peak_batch_pairs = b_pairs;
    }

    half* w_recon = es_internal::get_recon_f16_scratch((size_t)peak_B * w_bytes, stream);
    if (!w_recon) return false;

    const size_t need_x_halfs = (size_t)peak_batch_pairs * (size_t)hidden_dim;
    const size_t need_inter_halfs = (size_t)2 * (size_t)peak_batch_pairs * (size_t)inter_dim;
    if (ws.ensure_cublas_batch(need_x_halfs, need_inter_halfs, stream) != cudaSuccess) {
        return false;
    }

    half* x_buf = ws.cublas_x_buf;
    half* gate_out = ws.cublas_inter_buf;
    half* up_out = ws.cublas_inter_buf + (size_t)peak_batch_pairs * (size_t)inter_dim;

    void** h_ptr_w = ph->ptr_w;
    void** h_ptr_x = ph->ptr_x;
    void** h_ptr_gate = ph->ptr_gate;
    void** h_ptr_up = ph->ptr_up;
    for (int32_t b = 0; b < num_batches; ++b) {
        const BatchInfo& bi = batches[b];
        for (int32_t i = 0; i < bi.exp_count; ++i) {
            int32_t g_i = bi.exp_start + i;
            int32_t loc = h_loc_off[bi.loc_off_base + i];
            h_ptr_w[g_i] = (void*)(w_recon + (size_t)i * w_elems);
            h_ptr_x[g_i] = (void*)(x_buf + (size_t)loc * (size_t)hidden_dim);
            h_ptr_gate[g_i] = (void*)(gate_out + (size_t)loc * (size_t)inter_dim);
            h_ptr_up[g_i] = (void*)(up_out + (size_t)loc * (size_t)inter_dim);
        }
    }

    if (cudaMemcpyAsync(ws.d_batch_eids, h_eids, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_batch_pair_off, h_pair_off, (size_t)num_active * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_batch_loc_off, h_loc_off, (size_t)loc_cursor * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_ptr_w, h_ptr_w, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_ptr_x, h_ptr_x, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_ptr_gate, h_ptr_gate, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_ptr_up, h_ptr_up, (size_t)num_active * sizeof(void*),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    if (cudaEventRecord(ch.h2d_ev, stream) == cudaSuccess) {
        ch.h2d_recorded = true;
    }

    const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;

    cublasOperation_t h_op_n[MAX_BATCH_EXPERTS];
    int h_grp_one[MAX_BATCH_EXPERTS];
    float h_alpha_f32[MAX_BATCH_EXPERTS];
    float h_beta_f32[MAX_BATCH_EXPERTS];
    int h_m_gu[MAX_BATCH_EXPERTS];
    int h_k_gu[MAX_BATCH_EXPERTS];
    int h_m_dn[MAX_BATCH_EXPERTS];
    int h_k_dn[MAX_BATCH_EXPERTS];
    int h_n[MAX_BATCH_EXPERTS];
    for (int i = 0; i < peak_B; ++i) {
        h_op_n[i] = CUBLAS_OP_N;
        h_grp_one[i] = 1;
        h_alpha_f32[i] = 1.0f;
        h_beta_f32[i] = 0.0f;
        h_m_gu[i] = inter_dim;
        h_k_gu[i] = hidden_dim;
        h_m_dn[i] = hidden_dim;
        h_k_dn[i] = inter_dim;
    }
    const void* p_alpha = (const void*)h_alpha_f32;
    const void* p_beta = (const void*)h_beta_f32;
    static bool logged_cublas_fail = false;

    const int32_t hid_h128 = (hidden_dim + 127) / 128;
    const int32_t int_h128 = (inter_dim + 127) / 128;
    const int32_t gu_ntiles = inter_dim >> 4;
    const int32_t gu_ktiles = hidden_dim >> 4;
    const int32_t dn_ntiles = hidden_dim >> 4;
    const int32_t dn_ktiles = inter_dim >> 4;
    const bool same_gu_suh = (d_gate_suh == d_up_suh);
    const bool det_mode = (es_get_deterministic_mode() != 0);
    const size_t det_elems = (size_t)rows * (size_t)top_k * (size_t)hidden_dim;
    const bool use_det = (det_mode || det_elems * sizeof(half) <= (128ULL << 20)) &&
                         (ws.ensure_prefill_det_partials(det_elems, stream) == cudaSuccess);

    for (int32_t b = 0; b < num_batches; ++b) {
        const BatchInfo& bi = batches[b];
        const int32_t B = bi.exp_count;
        const int32_t bp = bi.batch_pairs;
        const int32_t* d_eids_b = ws.d_batch_eids + bi.exp_start;
        const int32_t* d_poff_b = ws.d_batch_pair_off + bi.exp_start;
        const int32_t* d_loff_b = ws.d_batch_loc_off + bi.loc_off_base;
        for (int32_t i = 0; i < B; ++i) {
            h_n[i] = ph->counts[h_eids[bi.exp_start + i]];
        }

        // 1. Gather X + gate suh FWHT-128 into x_buf.
        dim3 gather_grid((unsigned)hid_h128, (unsigned)((bp + 3) / 4), 1);
        moe_gather_had_batch_kernel<<<gather_grid, 128, 0, stream>>>(
            hidden_f16, ws.sorted_pairs, d_eids_b, d_poff_b, d_loff_b,
            d_gate_suh, x_buf, B, bp, hidden_dim, top_k);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }

        // 2. Reconstruct Gate weights [B, hidden_dim, inter_dim] + grouped cuBLAS GEMM.
        dim3 gu_recon_grid((unsigned)((gu_ntiles + 3) / 4), (unsigned)gu_ktiles, (unsigned)B);
        err = es_internal::launch_exl3_reconstruct_batch_bits(
            cb, gu_recon_grid, dim3(128, 1, 1), stream,
            d_gate_trellis, d_eids_b, w_recon, hidden_dim, inter_dim, gate_up_bpw,
            gate_up_bpw == 0 ? d_gate_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        cublasStatus_t cst = cublasGemmGroupedBatchedEx(
            cublas_h,
            h_op_n, h_op_n,
            h_m_gu, h_n, h_k_gu,
            p_alpha,
            (const void* const*)(ws.d_ptr_w + bi.exp_start), CUDA_R_16F, h_m_gu,
            (const void* const*)(ws.d_ptr_x + bi.exp_start), CUDA_R_16F, h_k_gu,
            p_beta,
            (void* const*)(ws.d_ptr_gate + bi.exp_start), CUDA_R_16F, h_m_gu,
            B, h_grp_one, compute_type);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            if (!logged_cublas_fail) {
                logged_cublas_fail = true;
                fprintf(stderr, "[moe_cublas] cublasGemmGroupedBatchedEx failed: status=%d\n", (int)cst);
            }
            if (b == 0) return false;  // Clean fallback before touching out_f32.
            *out_err = cudaErrorUnknown;
            return true;
        }

        if (b == 0 && !use_det) {
            err = cudaMemsetAsync(ws.out_f32, 0, out_elems * sizeof(float), stream);
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        // 3. Gather X + up suh FWHT-128 (skip if d_up_suh == d_gate_suh) + Up recon + GEMM.
        if (!same_gu_suh) {
            moe_gather_had_batch_kernel<<<gather_grid, 128, 0, stream>>>(
                hidden_f16, ws.sorted_pairs, d_eids_b, d_poff_b, d_loff_b,
                d_up_suh, x_buf, B, bp, hidden_dim, top_k);
            err = cudaGetLastError();
            if (err != cudaSuccess) { *out_err = err; return true; }
        }

        err = es_internal::launch_exl3_reconstruct_batch_bits(
            cb, gu_recon_grid, dim3(128, 1, 1), stream,
            d_up_trellis, d_eids_b, w_recon, hidden_dim, inter_dim, gate_up_bpw,
            gate_up_bpw == 0 ? d_up_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        cst = cublasGemmGroupedBatchedEx(
            cublas_h,
            h_op_n, h_op_n,
            h_m_gu, h_n, h_k_gu,
            p_alpha,
            (const void* const*)(ws.d_ptr_w + bi.exp_start), CUDA_R_16F, h_m_gu,
            (const void* const*)(ws.d_ptr_x + bi.exp_start), CUDA_R_16F, h_k_gu,
            p_beta,
            (void* const*)(ws.d_ptr_up + bi.exp_start), CUDA_R_16F, h_m_gu,
            B, h_grp_one, compute_type);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            if (!logged_cublas_fail) {
                logged_cublas_fail = true;
                fprintf(stderr, "[moe_cublas] cublasGemmGroupedBatchedEx failed: status=%d\n", (int)cst);
            }
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 4. Fused gate_svh + up_svh + SwiGLU + down_suh in-place into gate_out.
        dim3 act_grid((unsigned)int_h128, (unsigned)((bp + 3) / 4), 1);
        moe_svh_swiglu_dsuh_batch_kernel<<<act_grid, 128, 0, stream>>>(
            gate_out, up_out, d_eids_b, d_loff_b,
            d_gate_svh, d_up_svh, d_down_suh,
            B, bp, inter_dim);
        err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }

        // 5. Reconstruct Down weights [B, inter_dim, hidden_dim] + grouped cuBLAS GEMM into x_buf.
        dim3 dn_recon_grid((unsigned)((dn_ntiles + 3) / 4), (unsigned)dn_ktiles, (unsigned)B);
        err = es_internal::launch_exl3_reconstruct_batch_bits(
            cb, dn_recon_grid, dim3(128, 1, 1), stream,
            d_down_trellis, d_eids_b, w_recon, inter_dim, hidden_dim, down_bpw,
            down_bpw == 0 ? d_down_bpw : nullptr);
        if (err != cudaSuccess) { *out_err = err; return true; }

        cst = cublasGemmGroupedBatchedEx(
            cublas_h,
            h_op_n, h_op_n,
            h_m_dn, h_n, h_k_dn,
            p_alpha,
            (const void* const*)(ws.d_ptr_w + bi.exp_start), CUDA_R_16F, h_m_dn,
            (const void* const*)(ws.d_ptr_gate + bi.exp_start), CUDA_R_16F, h_k_dn,
            p_beta,
            (void* const*)(ws.d_ptr_x + bi.exp_start), CUDA_R_16F, h_m_dn,
            B, h_grp_one, compute_type);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            if (!logged_cublas_fail) {
                logged_cublas_fail = true;
                fprintf(stderr, "[moe_cublas] cublasGemmGroupedBatchedEx failed: status=%d\n", (int)cst);
            }
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 6. Fused down_svh + weighted scatter-add into det_partials or out_f32.
        dim3 scatter_grid((unsigned)bp, (unsigned)((hidden_dim + 511) / 512), 1);
        moe_svh_scatter_add_batch_kernel<<<scatter_grid, 128, 0, stream>>>(
            x_buf, d_weights, ws.sorted_pairs, d_eids_b, d_poff_b, d_loff_b,
            d_down_svh, ws.out_f32, B, bp, hidden_dim, top_k,
            use_det ? ws.prefill_det_partials : nullptr);
        err = cudaGetLastError();
        if (err != cudaSuccess) { *out_err = err; return true; }
    }

    if (use_det) {
        *out_err = es_internal::launch_moe_det_reduce_f16_to_f16(
            ws.prefill_det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim, stream);
    } else {
        *out_err = es_internal::launch_kernel_pdl(
            moe_f32_to_f16_vec4_kernel,
            dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
            ws.out_f32, out_f16, out_elems);
    }
    return true;
#else
    (void)stream; (void)hidden_f16; (void)d_expert_ids; (void)d_weights; (void)d_gate_trellis; (void)d_gate_suh; (void)d_gate_svh;
    (void)d_up_trellis; (void)d_up_suh; (void)d_up_svh; (void)d_down_trellis; (void)d_down_suh; (void)d_down_svh; (void)out_f16;
    (void)rows; (void)hidden_dim; (void)inter_dim; (void)top_k; (void)gate_up_bpw; (void)down_bpw; (void)d_gate_bpw; (void)d_up_bpw; (void)d_down_bpw; (void)out_err;
    return false;
#endif
}

static cudaError_t launch_moe_exl3_mixed_cb(
    int32_t cb,
    cudaStream_t stream,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    half* act_buf, half* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw)
{
    cudaError_t err = cudaSuccess;
    size_t out_elems = (size_t)rows * (size_t)hidden_dim;
    unsigned cvt_blocks = (unsigned)(((out_elems + 3) / 4 + 255) / 256);

    MoeRuntimeWorkspace& ws = get_moe_ws();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);
    const int32_t total_pairs = rows * top_k;
    const bool ws_ready = (ws.cap_pairs >= total_pairs &&
                           ws.cap_out_f32 >= out_elems &&
                           ws.counts != nullptr &&
                           ws.out_f32 != nullptr);
    if (rows >= 2 && (!is_capturing || ws_ready)) {
        if (!ws_ready) {
            err = ws.ensure_group(total_pairs, stream);
            if (err != cudaSuccess) return err;
            err = ws.ensure_out_f32(out_elems, stream);
            if (err != cudaSuccess) return err;
        }
        const int32_t tile_tm = (rows <= 16) ? 8 : ((rows <= 64) ? 16 : ((rows <= 256) ? 32 : MOE_GROUP_TM));
        if (total_pairs <= 2048) {
            err = es_internal::launch_moe_group_fused_1cta(stream, ws, d_expert_ids, d_weights, total_pairs, tile_tm);
            if (err != cudaSuccess) return err;
        } else {
            err = cudaMemsetAsync(ws.counts, 0, MOE_MAX_EXPERTS * sizeof(int32_t), stream);
            if (err != cudaSuccess) return err;
            err = cudaMemsetAsync(ws.d_num_tiles, 0, sizeof(int32_t), stream);
            if (err != cudaSuccess) return err;
            err = es_internal::launch_kernel_pdl(moe_group_count_kernel, dim3((unsigned)((total_pairs + 255) / 256), 1, 1), dim3(256, 1, 1), 0, stream, d_expert_ids, d_weights, ws.counts, total_pairs);
            if (err != cudaSuccess) return err;
            err = es_internal::launch_kernel_pdl(moe_group_scan_tiles_kernel, dim3(1, 1, 1), dim3(256, 1, 1), 0, stream, ws.counts, ws.offsets, ws.write_pos, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles, tile_tm);
            if (err != cudaSuccess) return err;
            err = es_internal::launch_kernel_pdl(moe_group_scatter_kernel, dim3(1, 1, 1), dim3(256, 1, 1), 0, stream, d_expert_ids, d_weights, ws.write_pos, ws.sorted_pairs, total_pairs);
            if (err != cudaSuccess) return err;
        }

        static int moe_fp8_env = -1;
        if (moe_fp8_env < 0) {
            const char* env = getenv("EXL3_MOE_FP8");
            if (env && env[0] == '0' && env[1] == '\0') moe_fp8_env = 0;
            else if (env && env[0] == '1' && env[1] == '\0') moe_fp8_env = 1;
            else moe_fp8_env = moe_device_is_sm120_plus() ? 1 : 0;
        }
        static int cublas_grouped_env = -1;
        if (cublas_grouped_env < 0) {
            const char* env = getenv("EXL3_MOE_CUBLAS_GROUPED");
            cublas_grouped_env = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
        }
        const bool can_grouped_moe = cublas_grouped_env && ((moe_device_is_sm120_plus() && rows >= 512 && total_pairs >= 4096) ||
            (rows >= 1024 && total_pairs >= 8192));
        if (can_grouped_moe && es_get_prefill_nvfp4_enabled() && moe_device_is_sm120_plus()) {
            cudaError_t nvfp4_err = cudaSuccess;
            if (es_internal::try_moe_exl3_nvfp4_prefill(
                    cb, ws, stream, hidden_f16, d_expert_ids, d_weights,
                    d_gate_trellis, d_gate_suh, d_gate_svh,
                    d_up_trellis, d_up_suh, d_up_svh,
                    d_down_trellis, d_down_suh, d_down_svh,
                    out_f16, rows, hidden_dim, inter_dim, top_k,
                    gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &nvfp4_err)) {
                return nvfp4_err;
            }
        }
        if (can_grouped_moe && moe_fp8_env) {
            cudaError_t cb_err = cudaSuccess;
            bool ran = false;
            if (cb == 0) ran = try_moe_exl3_fp8_strided_cublas<0>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &cb_err);
            else if (cb == 1) ran = try_moe_exl3_fp8_strided_cublas<1>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &cb_err);
            else if (cb == 2) ran = try_moe_exl3_fp8_strided_cublas<2>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &cb_err);
            if (ran) return cb_err;
        }
        if (can_grouped_moe) {
            cudaError_t cb_err = cudaSuccess;
            bool ran = false;
            if (cb == 0) ran = try_moe_exl3_grouped_cublas<0>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &cb_err);
            else if (cb == 1) ran = try_moe_exl3_grouped_cublas<1>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &cb_err);
            else if (cb == 2) ran = try_moe_exl3_grouped_cublas<2>(stream, hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, d_down_trellis, d_down_suh, d_down_svh, out_f16, rows, hidden_dim, inter_dim, top_k, gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw, &cb_err);
            if (ran) return cb_err;
        }

        const unsigned max_gy = (rows <= 64)
            ? (unsigned)(total_pairs < 512 ? total_pairs : 512)
            : (unsigned)(512 + (total_pairs / tile_tm) + 64);
        unsigned grid_y = (unsigned)((unsigned)total_pairs < max_gy ? (unsigned)total_pairs : max_gy);
        if (grid_y > 65535u) grid_y = 65535u;
        const unsigned gu_gx = (unsigned)((inter_dim + 127) / 128), dn_gx = (unsigned)((hidden_dim + 127) / 128);
        const int64_t num_sms = (int64_t)moe_device_sm_count();
        auto pick_sk = [&](int64_t tiles, int32_t k_dim) -> int32_t {
            if (tile_tm > 16 || k_dim < 256) return 1;
            if (tiles < num_sms) return (k_dim >= 512) ? 4 : 2;
            return (tiles < num_sms * 2) ? 2 : 1;
        };
        const int32_t gu_sk = pick_sk((int64_t)gu_gx * grid_y, hidden_dim);
        const int32_t dn_sk = pick_sk((int64_t)dn_gx * grid_y, inter_dim);
        err = es_internal::launch_moe_gu_grouped_ex(
            gate_up_bpw, cb, tile_tm, gu_sk, total_pairs, stream, dim3(gu_gx, grid_y, 1), ws,
            hidden_f16, d_expert_ids, d_weights, d_gate_trellis, d_gate_suh, d_gate_svh,
            d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k,
            gate_up_bpw == 0 ? d_gate_bpw : nullptr, gate_up_bpw == 0 ? d_up_bpw : nullptr);
        if (err != cudaSuccess) return err;

        const bool det_mode = (es_get_deterministic_mode() != 0);
        const size_t det_elems = (size_t)rows * (size_t)top_k * (size_t)hidden_dim;
        const bool use_det = (det_mode || det_elems * sizeof(half) <= (128ULL << 20)) &&
                             (ws.ensure_prefill_det_partials(det_elems, stream) == cudaSuccess);
        if (!use_det && (err = cudaMemsetAsync(ws.out_f32, 0, out_elems * sizeof(float), stream)) != cudaSuccess) return err;
        err = es_internal::launch_moe_dn_grouped_ex(
            down_bpw, cb, tile_tm, dn_sk, total_pairs, stream, dim3(dn_gx, grid_y, 1), ws,
            act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh,
            ws.out_f32, hidden_dim, inter_dim, top_k,
            down_bpw == 0 ? d_down_bpw : nullptr, use_det ? ws.prefill_det_partials : nullptr);
        if (err != cudaSuccess) return err;

        if (use_det) {
            return es_internal::launch_moe_det_reduce_f16_to_f16(
                ws.prefill_det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim, stream);
        }
        return es_internal::launch_kernel_pdl(
            moe_f32_to_f16_vec4_kernel,
            dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
            ws.out_f32, out_f16, out_elems);
    }

    if (es_get_moe_ballot_verify_enabled() &&
        rows >= 2 && rows <= 12 && total_pairs <= 128 &&
        out_elems <= MOE_DECODE_OUT_F32_CAP) {
        float* d_out_f32 = nullptr;
        int* d_done = nullptr;
        const int32_t dn_nchunks = (hidden_dim + 127) / 128;
        const bool can_fuse = (dn_nchunks <= MOE_DECODE_DONE_CHUNKS &&
                               cudaGetSymbolAddress((void**)&d_done, g_moe_down_done) == cudaSuccess);
        if (cudaGetSymbolAddress((void**)&d_out_f32, g_moe_decode_out_f32) == cudaSuccess) {
            err = es_internal::launch_moe_ballot_gu(
                gate_up_bpw, cb, stream,
                hidden_f16, d_expert_ids, d_weights,
                d_gate_trellis, d_gate_suh, d_gate_svh,
                d_up_trellis, d_up_suh, d_up_svh,
                act_buf, rows, hidden_dim, inter_dim, top_k,
                gate_up_bpw == 0 ? d_gate_bpw : nullptr,
                gate_up_bpw == 0 ? d_up_bpw : nullptr);
            if (err != cudaSuccess) return err;

            float* d_det_partials = nullptr;
            if (can_fuse) {
                const size_t need_det =
                    (size_t)rows * (size_t)dn_nchunks * (size_t)top_k * 128u;
                if (ws.decode_det_partials != nullptr && ws.cap_decode_det_partials >= need_det) {
                    d_det_partials = ws.decode_det_partials;
                } else if (!is_capturing) {
                    err = ws.ensure_decode_det_partials(need_det, stream);
                    if (err == cudaSuccess) {
                        d_det_partials = ws.decode_det_partials;
                    } else if (err != cudaErrorMemoryAllocation) {
                        return err;
                    }
                }
            } else {
                err = cudaMemsetAsync(d_out_f32, 0, out_elems * sizeof(float), stream);
                if (err != cudaSuccess) return err;
            }

            err = es_internal::launch_moe_ballot_dn(
                down_bpw, cb, stream,
                act_buf, d_expert_ids, d_weights,
                d_down_trellis, d_down_suh, d_down_svh,
                d_out_f32, rows, hidden_dim, inter_dim, top_k,
                down_bpw == 0 ? d_down_bpw : nullptr,
                can_fuse ? out_f16 : nullptr,
                can_fuse ? d_done : nullptr,
                d_det_partials);
            if (err != cudaSuccess) return err;
            if (can_fuse) return cudaSuccess;

            return es_internal::launch_kernel_pdl(
                moe_f32_to_f16_vec4_kernel,
                dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
                d_out_f32, out_f16, out_elems);
        }
    }

    err = es_internal::launch_moe_gu_decode(
        gate_up_bpw, cb, stream,
        hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, rows, hidden_dim, inter_dim, top_k,
        gate_up_bpw == 0 ? d_gate_bpw : nullptr,
        gate_up_bpw == 0 ? d_up_bpw : nullptr);
    if (err != cudaSuccess) return err;

    float* d_out_f32 = nullptr;
    int* d_done = nullptr;
    float* d_det_partials = nullptr;
    const int32_t dn_nchunks = (hidden_dim + 127) / 128;
    const bool use_fused_decode_out =
        (rows <= 16 && dn_nchunks <= MOE_DECODE_DONE_CHUNKS && out_elems <= MOE_DECODE_OUT_F32_CAP);
    const bool use_dn_splitk2 =
        (rows == 1 && inter_dim >= 512 && (inter_dim & 127) == 0 &&
         top_k * dn_nchunks <= 256);
    const int32_t dn_split_k = use_dn_splitk2 ? 2 : 1;
    if (use_fused_decode_out) {
        err = cudaGetSymbolAddress((void**)&d_out_f32, g_moe_decode_out_f32);
        if (err != cudaSuccess) return err;
        err = cudaGetSymbolAddress((void**)&d_done, g_moe_down_done);
        if (err != cudaSuccess) return err;
        const size_t need_det =
            (size_t)rows * (size_t)dn_nchunks * (size_t)top_k * (size_t)dn_split_k * 128u;
        if (ws.decode_det_partials != nullptr && ws.cap_decode_det_partials >= need_det) {
            d_det_partials = ws.decode_det_partials;
        } else if (!is_capturing) {
            err = ws.ensure_decode_det_partials(need_det, stream);
            if (err == cudaSuccess) {
                d_det_partials = ws.decode_det_partials;
            } else if (err != cudaErrorMemoryAllocation) {
                return err;
            }
        }
    } else {
        err = ws.ensure_out_f32(out_elems, stream);
        if (err != cudaSuccess) return err;
        d_out_f32 = ws.out_f32;
        err = cudaMemsetAsync(d_out_f32, 0, out_elems * sizeof(float), stream);
        if (err != cudaSuccess) return err;
    }

    half* fused_out = use_fused_decode_out ? out_f16 : nullptr;
    if (use_dn_splitk2) {
        dim3 dn_grid((unsigned)dn_nchunks, (unsigned)top_k, (unsigned)(rows * 2));
        err = es_internal::launch_moe_dn_decode(
            down_bpw, cb, 2, stream, dn_grid,
            act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh,
            d_out_f32, hidden_dim, inter_dim, top_k,
            down_bpw == 0 ? d_down_bpw : nullptr, fused_out, d_done, d_det_partials);
    } else {
        dim3 dn_grid((unsigned)dn_nchunks, (unsigned)top_k, (unsigned)rows);
        err = es_internal::launch_moe_dn_decode(
            down_bpw, cb, 1, stream, dn_grid,
            act_buf, d_expert_ids, d_weights, d_down_trellis, d_down_suh, d_down_svh,
            d_out_f32, hidden_dim, inter_dim, top_k,
            down_bpw == 0 ? d_down_bpw : nullptr, fused_out, d_done, d_det_partials);
    }
    if (err != cudaSuccess) return err;
    if (use_fused_decode_out) return cudaSuccess;

    return es_internal::launch_kernel_pdl(
        moe_f32_to_f16_vec4_kernel,
        dim3(cvt_blocks, 1, 1), dim3(256, 1, 1), 0, stream,
        d_out_f32, out_f16, out_elems);
}

}  // namespace

namespace es_internal {

bool get_moe_static_bufs(MoeStaticBufs* out) {
    if (!out) return false;
    float* p = nullptr;
    float* o = nullptr;
    int* d = nullptr;
    if (cudaGetSymbolAddress((void**)&p, g_moe_splitk_partials) != cudaSuccess ||
        cudaGetSymbolAddress((void**)&o, g_moe_decode_out_f32) != cudaSuccess ||
        cudaGetSymbolAddress((void**)&d, g_moe_down_done) != cudaSuccess ||
        !p || !o || !d) {
        return false;
    }
    out->splitk_partials = p;
    out->decode_out_f32 = o;
    out->down_done = d;
    return true;
}

cudaError_t launch_moe_det_reduce_f16_to_f16(
    const half* det_partials,
    const int32_t* d_expert_ids,
    const float* d_weights,
    half* out_f16,
    int32_t rows,
    int32_t top_k,
    int32_t hidden_dim,
    cudaStream_t stream)
{
    if (rows <= 0 || hidden_dim <= 0) return cudaSuccess;
    if ((hidden_dim & 7) == 0 &&
        ((((uintptr_t)det_partials) & 15) == 0) &&
        ((((uintptr_t)out_f16) & 15) == 0)) {
        const int32_t h8 = hidden_dim >> 3;
        dim3 det_grid((unsigned)((h8 + 63) / 64), (unsigned)rows, 1);
        return es_internal::launch_kernel_pdl(
            moe_det_reduce_f16_to_f16_vec8_kernel,
            det_grid, dim3(64, 1, 1), 0, stream,
            det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim);
    }
    dim3 det_grid((unsigned)((hidden_dim + 255) / 256), (unsigned)rows, 1);
    return es_internal::launch_kernel_pdl(
        moe_det_reduce_f16_to_f16_kernel,
        det_grid, dim3(256, 1, 1), 0, stream,
        det_partials, d_expert_ids, d_weights, out_f16, rows, top_k, hidden_dim);
}

cudaError_t launch_moe_svh_scatter_add_padded_f16(
    cudaStream_t stream,
    const half* down_out,
    const float* d_weights,
    const int32_t* sorted_pairs,
    const int32_t* d_batch_eids,
    const int32_t* d_batch_pair_off,
    const int32_t* d_batch_counts,
    const void* const* d_down_svh,
    half* out_f16,
    int32_t B,
    int32_t max_c,
    int32_t n_pad,
    int32_t hidden_dim,
    int32_t top_k,
    half* det_partials)
{
    if (B <= 0 || max_c <= 0) return cudaSuccess;
    const int32_t hid_blk = (hidden_dim + 511) / 512;
    dim3 scatter_grid((unsigned)(B * max_c), (unsigned)hid_blk, 1);
    moe_svh_scatter_add_padded_f16_kernel<<<scatter_grid, 128, 0, stream>>>(
        down_out, d_weights, sorted_pairs, d_batch_eids, d_batch_pair_off, d_batch_counts,
        d_down_svh, out_f16, max_c, n_pad, hidden_dim, top_k, det_partials);
    return cudaGetLastError();
}

}  // namespace es_internal

extern "C" {

es_status_t es_moe_experts_exl3_mixed(
    const void* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh,
    const void* const* d_gate_svh, const void* const* d_up_trellis,
    const void* const* d_up_suh, const void* const* d_up_svh,
    const void* const* d_down_trellis, const void* const* d_down_suh,
    const void* const* d_down_svh, void* scratch, void* out_f16,
    int32_t rows, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    int32_t gate_up_bpw, int32_t down_bpw,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw, const uint8_t* d_down_bpw,
    int32_t cb, es_stream_t stream)
{
    if (!hidden_f16 || !d_expert_ids || !d_weights ||
        !d_gate_trellis || !d_up_trellis || !d_down_trellis ||
        !scratch || !out_f16 ||
        hidden_dim <= 0 || inter_dim <= 0 || top_k <= 0 ||
        (hidden_dim & 15) != 0 || (inter_dim & 15) != 0 ||
        gate_up_bpw < 0 || gate_up_bpw > 8 ||
        down_bpw < 0 || down_bpw > 8 ||
        (gate_up_bpw == 0 && (!d_gate_bpw || !d_up_bpw)) ||
        (down_bpw == 0 && !d_down_bpw) ||
        cb < 0 || cb > 2) {
        return ES_ERR_INVALID_ARG;
    }
    if ((d_gate_suh || d_up_suh || d_down_svh) && (hidden_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if ((d_gate_svh || d_up_svh || d_down_suh) && (inter_dim & 127) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    cudaStream_t cu_stream = (cudaStream_t)stream;
    cudaError_t err = cudaSuccess;
    err = launch_moe_exl3_mixed_cb(
        cb, cu_stream, (const half*)hidden_f16, d_expert_ids, d_weights,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        d_down_trellis, d_down_suh, d_down_svh,
        (half*)scratch, (half*)out_f16, rows, hidden_dim, inter_dim, top_k,
        gate_up_bpw, down_bpw, d_gate_bpw, d_up_bpw, d_down_bpw);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_prealloc_workspace(
    int32_t max_rows, int32_t hidden_dim, int32_t top_k, es_stream_t stream)
{
    if (max_rows <= 0 || hidden_dim <= 0 || top_k <= 0) return ES_ERR_INVALID_ARG;
    cudaStream_t cu_stream = (cudaStream_t)stream;
    MoeRuntimeWorkspace& ws = get_moe_ws();
    cudaError_t err = ws.ensure_group(max_rows * top_k, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = ws.ensure_out_f32((size_t)max_rows * (size_t)hidden_dim, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    const int32_t det_rows = max_rows < 16 ? max_rows : 16;
    const int32_t dn_nchunks = (hidden_dim + 127) / 128;
    err = ws.ensure_decode_det_partials((size_t)det_rows * (size_t)dn_nchunks * (size_t)top_k * 2u * 128u, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    const size_t pref_det_elems = (size_t)max_rows * (size_t)top_k * (size_t)hidden_dim;
    if (pref_det_elems * sizeof(half) <= (128ULL << 20)) {
        err = ws.ensure_prefill_det_partials(pref_det_elems, cu_stream);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }
    (void)es_internal::prealloc_moe_gu_splitk(max_rows, top_k, hidden_dim, cu_stream);
    (void)es_internal::prealloc_moe_dn_splitk(max_rows, top_k, hidden_dim, cu_stream);
    return ES_OK;
}

}  // extern "C"
