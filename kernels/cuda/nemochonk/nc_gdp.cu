// NemoChonk Gated Delta Product (GDP) recurrence, batched, and verify-dpos kernels.
#include "es_kernels/nemochonk.h"
#include "nc_gdp_dsa_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace es_nc_gdp_internal {
struct NcGdpDvPoolPtrs {
    float* u_pool;
    float* sq_pool;
    __half* q_next;
    __half* k_next;
    uint32_t* done_ctr;
    int32_t slots;
};
NcGdpDvPoolPtrs acquire_dv_pool(int32_t need_slots, cudaStream_t cu_stream);
}  // namespace es_nc_gdp_internal

namespace {

constexpr int32_t kNcGdpDvPoolFixedSlots = 96;

using es_nc_gdp_dsa::nc_sigmoid;
using es_nc_gdp_dsa::nc_silu;
using es_nc_gdp_dsa::nc_softplus;
using es_nc_gdp_dsa::nc_warp_sum;

__device__ __forceinline__ float4 nc_load_f4_safe(const float* p, int32_t lane) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return reinterpret_cast<const float4*>(p)[lane];
    }
    const int32_t base = lane << 2;
    return make_float4(p[base], p[base + 1], p[base + 2], p[base + 3]);
}

__device__ __forceinline__ void nc_store_f4_safe(float* p, int32_t lane, float4 v) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        reinterpret_cast<float4*>(p)[lane] = v;
        return;
    }
    const int32_t base = lane << 2;
    p[base] = v.x;
    p[base + 1] = v.y;
    p[base + 2] = v.z;
    p[base + 3] = v.w;
}

__device__ __forceinline__ float nc_conv1d_k4_silu_step(
    __half* state3,
    const __half* weight4,
    __half x_in) {
    const float s0 = __half2float(state3[0]);
    const float s1 = __half2float(state3[1]);
    const float s2 = __half2float(state3[2]);
    const float x = __half2float(x_in);
    float w0, w1, w2, w3;
    if ((reinterpret_cast<uintptr_t>(weight4) & 7u) == 0u) {
        const uint2 wp = *reinterpret_cast<const uint2*>(weight4);
        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wp.x));
        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wp.y));
        w0 = wf0.x;
        w1 = wf0.y;
        w2 = wf1.x;
        w3 = wf1.y;
    } else {
        w0 = __half2float(weight4[0]);
        w1 = __half2float(weight4[1]);
        w2 = __half2float(weight4[2]);
        w3 = __half2float(weight4[3]);
    }
    const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
    state3[0] = __float2half(s1);
    state3[1] = __float2half(s2);
    state3[2] = x_in;
    return nc_silu(y);
}

__device__ __forceinline__ float nc_conv1d_k4_silu_ro(
    const __half* state3,
    const __half* weight4,
    __half x_in,
    __half* dst3) {
    const float s0 = __half2float(state3[0]);
    const float s1 = __half2float(state3[1]);
    const float s2 = __half2float(state3[2]);
    const float x = __half2float(x_in);
    float w0, w1, w2, w3;
    if ((reinterpret_cast<uintptr_t>(weight4) & 7u) == 0u) {
        const uint2 wp = *reinterpret_cast<const uint2*>(weight4);
        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wp.x));
        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wp.y));
        w0 = wf0.x;
        w1 = wf0.y;
        w2 = wf1.x;
        w3 = wf1.y;
    } else {
        w0 = __half2float(weight4[0]);
        w1 = __half2float(weight4[1]);
        w2 = __half2float(weight4[2]);
        w3 = __half2float(weight4[3]);
    }
    const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
    if (dst3) {
        dst3[0] = state3[1];
        dst3[1] = state3[2];
        dst3[2] = x_in;
    }
    return nc_silu(y);
}

__device__ __forceinline__ uint4 nc_ldcg_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ void nc_copy_halves_vec_ldcg(
    __half* dst, const __half* src, int32_t count, int32_t tid, int32_t stride) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u &&
        (count & 7) == 0) {
        const int32_t nvec = count >> 3;
        uint4* dv = reinterpret_cast<uint4*>(dst);
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (int32_t i = tid; i < nvec; i += stride) {
            dv[i] = nc_ldcg_u4(&sv[i]);
        }
    } else {
        uint16_t* d16 = reinterpret_cast<uint16_t*>(dst);
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
        for (int32_t i = tid; i < count; i += stride) {
            d16[i] = __ldcg(&s16[i]);
        }
    }
}

__device__ __forceinline__ void nc_gdp_step_f16_impl(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ w_beta,
    const __half* __restrict__ w_decay,
    const __half* __restrict__ wo_gate,
    const __half* __restrict__ conv_w_q,
    const __half* __restrict__ conv_w_k,
    const __half* __restrict__ conv_w_v,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm,
    __half* __restrict__ cs_q_head,
    __half* __restrict__ cs_k_head,
    __half* __restrict__ cs_v_head,
    float* __restrict__ g_state,
    __half* __restrict__ out,
    int32_t b,
    int32_t seq_len,
    int32_t h_v,
    int32_t h) {
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = CONV_K - 1;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    alignas(16) __shared__ float smem_q[D_K];
    alignas(16) __shared__ float smem_k[N_HH][D_K];
    alignas(16) __shared__ float smem_v[N_HH][D_V];
    alignas(16) __shared__ float smem_o[D_V];

    // Vectorized float4 load: each warp owns 8 rows of S[64][128], 1 float4 per row per lane.
    float4 s[8];
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
        const int32_t dv = warp * 8 + r;
        s[r] = nc_load_f4_safe(g_state + dv * D_K, lane);
    }

    const float a_exp = expf(a_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(static_cast<float>(D_K));

    const __half* cw_q_head = conv_w_q + (static_cast<int64_t>(h) * D_K * CONV_K);
    const __half* cw_k_head = conv_w_k + (static_cast<int64_t>(h) * N_HH * D_K * CONV_K);
    const __half* cw_v_head = conv_w_v + (static_cast<int64_t>(h) * N_HH * D_V * CONV_K);
    const __half* o_norm_head = o_norm + (static_cast<int64_t>(h) * D_V);

    for (int32_t t = 0; t < seq_len; ++t) {
        const int64_t bt = static_cast<int64_t>(b) * seq_len + t;
        const int64_t bth = bt * h_v + h;

        if (warp == 0) {
            float qv[4];
            float sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = (lane << 2) + i;
                qv[i] = nc_conv1d_k4_silu_step(
                    cs_q_head + d * CONV_S,
                    cw_q_head + d * CONV_K,
                    q_in[bth * D_K + d]);
                sq += qv[i] * qv[i];
            }
            const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f) * q_scale;
            reinterpret_cast<float4*>(smem_q)[lane] = make_float4(
                qv[0] * inv_norm, qv[1] * inv_norm, qv[2] * inv_norm, qv[3] * inv_norm);
        } else if (warp <= 3) {
            const int32_t j = warp - 1;
            float kv[4];
            float sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = (lane << 2) + i;
                const int32_t k_off = j * D_K + d;
                kv[i] = nc_conv1d_k4_silu_step(
                    cs_k_head + k_off * CONV_S,
                    cw_k_head + k_off * CONV_K,
                    k_in[bth * (N_HH * D_K) + k_off]);
                sq += kv[i] * kv[i];
            }
            const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f);
            reinterpret_cast<float4*>(smem_k[j])[lane] = make_float4(
                kv[0] * inv_norm, kv[1] * inv_norm, kv[2] * inv_norm, kv[3] * inv_norm);
        } else if (warp <= 6) {
            const int32_t j = warp - 4;
            #pragma unroll
            for (int32_t i = 0; i < 2; ++i) {
                const int32_t d = lane + i * 32;
                const int32_t v_off = j * D_V + d;
                smem_v[j][d] = nc_conv1d_k4_silu_step(
                    cs_v_head + v_off * CONV_S,
                    cw_v_head + v_off * CONV_K,
                    v_in[bth * (N_HH * D_V) + v_off]);
            }
        }
        __syncthreads();

        const float beta0 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 0]));
        const float beta1 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 1]));
        const float beta2 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 2]));
        const float g = -a_exp * nc_softplus(__half2float(w_decay[bth]) + dt_b);
        const float decay = expf(g);

        const float4 k0 = reinterpret_cast<const float4*>(smem_k[0])[lane];
        const float4 k1 = reinterpret_cast<const float4*>(smem_k[1])[lane];
        const float4 k2 = reinterpret_cast<const float4*>(smem_k[2])[lane];
        const float4 qv = reinterpret_cast<const float4*>(smem_q)[lane];

        #pragma unroll
        for (int32_t r = 0; r < 8; ++r) {
            const int32_t dv = warp * 8 + r;
            float s0 = s[r].x * decay;
            float s1 = s[r].y * decay;
            float s2 = s[r].z * decay;
            float s3 = s[r].w * decay;

            const float sk0 = nc_warp_sum(s0 * k0.x + s1 * k0.y + s2 * k0.z + s3 * k0.w);
            const float d0 = beta0 * (smem_v[0][dv] - sk0);
            s0 += d0 * k0.x;
            s1 += d0 * k0.y;
            s2 += d0 * k0.z;
            s3 += d0 * k0.w;

            const float sk1 = nc_warp_sum(s0 * k1.x + s1 * k1.y + s2 * k1.z + s3 * k1.w);
            const float d1 = beta1 * (smem_v[1][dv] - sk1);
            s0 += d1 * k1.x;
            s1 += d1 * k1.y;
            s2 += d1 * k1.z;
            s3 += d1 * k1.w;

            const float sk2 = nc_warp_sum(s0 * k2.x + s1 * k2.y + s2 * k2.z + s3 * k2.w);
            const float d2 = beta2 * (smem_v[2][dv] - sk2);
            s0 += d2 * k2.x;
            s1 += d2 * k2.y;
            s2 += d2 * k2.z;
            s3 += d2 * k2.w;

            const float o_val = nc_warp_sum(s0 * qv.x + s1 * qv.y + s2 * qv.z + s3 * qv.w);
            if (lane == 0) {
                smem_o[dv] = o_val;
            }
            s[r] = make_float4(s0, s1, s2, s3);
        }
        __syncthreads();

        if (warp == 0) {
            const int32_t d0 = lane;
            const int32_t d1 = lane + 32;
            const float u0 = smem_o[d0] * nc_silu(__half2float(wo_gate[bth * D_V + d0]));
            const float u1 = smem_o[d1] * nc_silu(__half2float(wo_gate[bth * D_V + d1]));
            const float sum_u_sq = nc_warp_sum(u0 * u0 + u1 * u1);
            const float inv_rms = rsqrtf(sum_u_sq * (1.0f / static_cast<float>(D_V)) + 1e-5f);
            out[bth * D_V + d0] = __float2half(u0 * inv_rms * __half2float(o_norm_head[d0]));
            out[bth * D_V + d1] = __float2half(u1 * inv_rms * __half2float(o_norm_head[d1]));
        }
    }

    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
        const int32_t dv = warp * 8 + r;
        nc_store_f4_safe(g_state + dv * D_K, lane, s[r]);
    }
}

// DV_SPLITS=8 (DV_TILE=8, grid=(h_v*8, b)): 2.16 KiB SMEM, 4 state regs/thread,
// vectorized float4/uint4 loads, single-launch last-CTA __ldcg reduction, zero spin-wait.
// WAR race on conv_state_q/k is eliminated by staging shifted q_next/k_next in the pool
// and writing them back exclusively in the last CTA.
template <bool IS_BATCHED>
__global__ __launch_bounds__(256, 4) void nc_gdp_step_split_f16_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ w_beta,
    const __half* __restrict__ w_decay,
    const __half* __restrict__ wo_gate,
    const __half* __restrict__ conv_w_q,
    const __half* __restrict__ conv_w_k,
    const __half* __restrict__ conv_w_v,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm,
    __half* __restrict__ cs_q_flat,
    __half* __restrict__ cs_k_flat,
    __half* __restrict__ cs_v_flat,
    float* __restrict__ ssm_flat,
    void* const* __restrict__ cs_q_ptrs,
    void* const* __restrict__ cs_k_ptrs,
    void* const* __restrict__ cs_v_ptrs,
    void* const* __restrict__ ssm_ptrs,
    const int32_t* __restrict__ d_slot_ids,
    float* __restrict__ u_pool,
    float* __restrict__ sq_pool,
    __half* __restrict__ q_next_pool,
    __half* __restrict__ k_next_pool,
    uint32_t* __restrict__ done_ctr,
    __half* __restrict__ out,
    int32_t h_v) {
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t DV_SPLITS = 8;
    constexpr int32_t DV_TILE = 8;
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;

    const int32_t blk_x = static_cast<int32_t>(blockIdx.x);
    const int32_t h = blk_x / DV_SPLITS;
    const int32_t dv_split = blk_x - h * DV_SPLITS;
    const int32_t dv_start = dv_split * DV_TILE;
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    __half* cs_q_head = nullptr;
    __half* cs_k_head = nullptr;
    __half* cs_v_head = nullptr;
    float* g_state = nullptr;

    if constexpr (IS_BATCHED) {
        const int32_t sid = d_slot_ids[b];
        if (sid < 0) return;
        __half* cq = reinterpret_cast<__half*>(cs_q_ptrs[sid]);
        __half* ck = reinterpret_cast<__half*>(cs_k_ptrs[sid]);
        __half* cv = reinterpret_cast<__half*>(cs_v_ptrs[sid]);
        float* ss = reinterpret_cast<float*>(ssm_ptrs[sid]);
        if (!cq || !ck || !cv || !ss) return;
        cs_q_head = cq + static_cast<int64_t>(h) * (D_K * CONV_S);
        cs_k_head = ck + static_cast<int64_t>(h) * (N_HH * D_K * CONV_S);
        cs_v_head = cv + static_cast<int64_t>(h) * (N_HH * D_V * CONV_S);
        g_state = ss + static_cast<int64_t>(h) * (D_V * D_K);
    } else {
        const int64_t bh_s = static_cast<int64_t>(b) * h_v + h;
        cs_q_head = cs_q_flat + bh_s * (D_K * CONV_S);
        cs_k_head = cs_k_flat + bh_s * (N_HH * D_K * CONV_S);
        cs_v_head = cs_v_flat + bh_s * (N_HH * D_V * CONV_S);
        g_state = ssm_flat + bh_s * (D_V * D_K);
    }

    alignas(16) __shared__ float smem_q[D_K];           //   512 B
    alignas(16) __shared__ float smem_k[N_HH][D_K];     // 1,536 B
    alignas(16) __shared__ float smem_v[N_HH][DV_TILE]; //    96 B
    __shared__ float smem_u[DV_TILE];                   //    32 B
    __shared__ int32_t sh_is_last;                      //     4 B

    const int64_t bth = static_cast<int64_t>(b) * h_v + h;
    const __half* cw_q_head = conv_w_q + static_cast<int64_t>(h) * (D_K * CONV_K);
    const __half* cw_k_head = conv_w_k + static_cast<int64_t>(h) * (N_HH * D_K * CONV_K);
    const __half* cw_v_head = conv_w_v + static_cast<int64_t>(h) * (N_HH * D_V * CONV_K);
    const float q_scale = rsqrtf(static_cast<float>(D_K));
    const int32_t dv = dv_start + warp;

    // 4 state registers/thread via coalesced float4 load.
    float4 s = nc_load_f4_safe(g_state + dv * D_K, lane);

    __half* q_next = (dv_split == 0) ? (q_next_pool + bth * (D_K * CONV_S)) : nullptr;
    __half* k_next = (dv_split == 0) ? (k_next_pool + bth * (N_HH * D_K * CONV_S)) : nullptr;

    if (warp == 0) {
        float qv[4];
        float sq = 0.0f;
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t d = (lane << 2) + i;
            qv[i] = nc_conv1d_k4_silu_ro(
                cs_q_head + d * CONV_S,
                cw_q_head + d * CONV_K,
                q_in[bth * D_K + d],
                q_next ? (q_next + d * CONV_S) : nullptr);
            sq += qv[i] * qv[i];
        }
        const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f) * q_scale;
        reinterpret_cast<float4*>(smem_q)[lane] = make_float4(
            qv[0] * inv_norm, qv[1] * inv_norm, qv[2] * inv_norm, qv[3] * inv_norm);
    } else if (warp <= 3) {
        const int32_t j = warp - 1;
        float kv[4];
        float sq = 0.0f;
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t d = (lane << 2) + i;
            const int32_t k_off = j * D_K + d;
            kv[i] = nc_conv1d_k4_silu_ro(
                cs_k_head + k_off * CONV_S,
                cw_k_head + k_off * CONV_K,
                k_in[bth * (N_HH * D_K) + k_off],
                k_next ? (k_next + k_off * CONV_S) : nullptr);
            sq += kv[i] * kv[i];
        }
        const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f);
        reinterpret_cast<float4*>(smem_k[j])[lane] = make_float4(
            kv[0] * inv_norm, kv[1] * inv_norm, kv[2] * inv_norm, kv[3] * inv_norm);
    } else if (warp <= 6) {
        const int32_t j = warp - 4;
        if (lane < DV_TILE) {
            const int32_t v_off = j * D_V + dv_start + lane;
            smem_v[j][lane] = nc_conv1d_k4_silu_step(
                cs_v_head + v_off * CONV_S,
                cw_v_head + v_off * CONV_K,
                v_in[bth * (N_HH * D_V) + v_off]);
        }
    }
    __syncthreads();

    const float a_exp = expf(a_log[h]);
    const float dt_b = dt_bias[h];
    const float beta0 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 0]));
    const float beta1 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 1]));
    const float beta2 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 2]));
    const float decay = expf(-a_exp * nc_softplus(__half2float(w_decay[bth]) + dt_b));

    const float4 k0 = reinterpret_cast<const float4*>(smem_k[0])[lane];
    const float4 k1 = reinterpret_cast<const float4*>(smem_k[1])[lane];
    const float4 k2 = reinterpret_cast<const float4*>(smem_k[2])[lane];
    const float4 qv = reinterpret_cast<const float4*>(smem_q)[lane];

    float s0 = s.x * decay, s1 = s.y * decay, s2 = s.z * decay, s3 = s.w * decay;
    {
        const float sk0 = nc_warp_sum(s0 * k0.x + s1 * k0.y + s2 * k0.z + s3 * k0.w);
        const float d0 = beta0 * (smem_v[0][warp] - sk0);
        s0 += d0 * k0.x;
        s1 += d0 * k0.y;
        s2 += d0 * k0.z;
        s3 += d0 * k0.w;
    }
    {
        const float sk1 = nc_warp_sum(s0 * k1.x + s1 * k1.y + s2 * k1.z + s3 * k1.w);
        const float d1 = beta1 * (smem_v[1][warp] - sk1);
        s0 += d1 * k1.x;
        s1 += d1 * k1.y;
        s2 += d1 * k1.z;
        s3 += d1 * k1.w;
    }
    {
        const float sk2 = nc_warp_sum(s0 * k2.x + s1 * k2.y + s2 * k2.z + s3 * k2.w);
        const float d2 = beta2 * (smem_v[2][warp] - sk2);
        s0 += d2 * k2.x;
        s1 += d2 * k2.y;
        s2 += d2 * k2.z;
        s3 += d2 * k2.w;
    }
    const float o_val = nc_warp_sum(s0 * qv.x + s1 * qv.y + s2 * qv.z + s3 * qv.w);
    nc_store_f4_safe(g_state + dv * D_K, lane, make_float4(s0, s1, s2, s3));

    if (lane == 0) {
        const float u_val = o_val * nc_silu(__half2float(wo_gate[bth * D_V + dv]));
        smem_u[warp] = u_val;
        __stcg(&u_pool[bth * (8 * D_V) + dv], u_val);
    }
    // Every thread flushes its own pool writes (q_next/k_next/u_pool) to GPU L2
    // before tid==0 releases done_ctr via atomicAdd.
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        float part_sq = 0.0f;
        #pragma unroll
        for (int32_t i = 0; i < DV_TILE; ++i) {
            part_sq = fmaf(smem_u[i], smem_u[i], part_sq);
        }
        __stcg(&sq_pool[bth * (8 * DV_SPLITS) + dv_split], part_sq);
        __threadfence();
        const uint32_t ticket = atomicAdd(&done_ctr[bth], 1u);
        sh_is_last = (ticket == static_cast<uint32_t>(DV_SPLITS - 1)) ? 1 : 0;
        if (sh_is_last) {
            atomicExch(&done_ctr[bth], 0u);
        }
    }
    __syncthreads();

    if (sh_is_last) {
        // Bypass L1 (__ldcg) so writes from dv_split==0 are always observed coherently from L2.
        nc_copy_halves_vec_ldcg(cs_q_head, q_next_pool + bth * (D_K * CONV_S), D_K * CONV_S, tid, 256);
        nc_copy_halves_vec_ldcg(cs_k_head, k_next_pool + bth * (N_HH * D_K * CONV_S), N_HH * D_K * CONV_S, tid, 256);
        if (warp == 0) {
            float total_sq = 0.0f;
            #pragma unroll
            for (int32_t sp = 0; sp < DV_SPLITS; ++sp) {
                total_sq += __ldcg(&sq_pool[bth * (8 * DV_SPLITS) + sp]);
            }
            const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(D_V)) + 1e-5f);
            const __half* o_norm_head = o_norm + static_cast<int64_t>(h) * D_V;
            const int32_t d0 = lane;
            const int32_t d1 = lane + 32;
            const float u0 = __ldcg(&u_pool[bth * (8 * D_V) + d0]);
            const float u1 = __ldcg(&u_pool[bth * (8 * D_V) + d1]);
            out[bth * D_V + d0] = __float2half(u0 * inv_rms * __half2float(o_norm_head[d0]));
            out[bth * D_V + d1] = __float2half(u1 * inv_rms * __half2float(o_norm_head[d1]));
        }
    }
}

__device__ __forceinline__ void nc_gdp_step_f16_kernel_decode(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ w_beta,
    const __half* __restrict__ w_decay,
    const __half* __restrict__ wo_gate,
    const __half* __restrict__ conv_w_q,
    const __half* __restrict__ conv_w_k,
    const __half* __restrict__ conv_w_v,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm,
    __half* __restrict__ conv_state_q,
    __half* __restrict__ conv_state_k,
    __half* __restrict__ conv_state_v,
    float* __restrict__ ssm_state,
    __half* __restrict__ out,
    int32_t h_v) {
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_S = 3;
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    __half* cs_q_head = conv_state_q + ((static_cast<int64_t>(b) * h_v + h) * D_K * CONV_S);
    __half* cs_k_head = conv_state_k + ((static_cast<int64_t>(b) * h_v + h) * N_HH * D_K * CONV_S);
    __half* cs_v_head = conv_state_v + ((static_cast<int64_t>(b) * h_v + h) * N_HH * D_V * CONV_S);
    float* g_state = ssm_state + ((static_cast<int64_t>(b) * h_v + h) * D_V * D_K);
    nc_gdp_step_f16_impl(
        q_in, k_in, v_in, w_beta, w_decay, wo_gate,
        conv_w_q, conv_w_k, conv_w_v, a_log, dt_bias, o_norm,
        cs_q_head, cs_k_head, cs_v_head, g_state, out,
        b, 1, h_v, h);
}

__global__ __launch_bounds__(256, 2) void nc_gdp_step_f16_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ w_beta,
    const __half* __restrict__ w_decay,
    const __half* __restrict__ wo_gate,
    const __half* __restrict__ conv_w_q,
    const __half* __restrict__ conv_w_k,
    const __half* __restrict__ conv_w_v,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm,
    __half* __restrict__ conv_state_q,
    __half* __restrict__ conv_state_k,
    __half* __restrict__ conv_state_v,
    float* __restrict__ ssm_state,
    __half* __restrict__ out,
    int32_t h_v) {
    nc_gdp_step_f16_kernel_decode(
        q_in, k_in, v_in, w_beta, w_decay, wo_gate,
        conv_w_q, conv_w_k, conv_w_v, a_log, dt_bias, o_norm,
        conv_state_q, conv_state_k, conv_state_v, ssm_state, out, h_v);
}

// Short multi-token path (1 < seq_len < 32): keeps readout o_val in FP32
// smem_o across gating and RMSNorm to stay bit-exact with sequential decode.
__global__ __launch_bounds__(256, 2) void nc_gdp_step_short_f16_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ w_beta,
    const __half* __restrict__ w_decay,
    const __half* __restrict__ wo_gate,
    const __half* __restrict__ conv_w_q,
    const __half* __restrict__ conv_w_k,
    const __half* __restrict__ conv_w_v,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm,
    __half* __restrict__ conv_state_q,
    __half* __restrict__ conv_state_k,
    __half* __restrict__ conv_state_v,
    float* __restrict__ ssm_state,
    __half* __restrict__ out,
    int32_t seq_len,
    int32_t h_v) {
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_S = 3;
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int64_t bh = static_cast<int64_t>(b) * h_v + h;
    __half* cs_q_head = conv_state_q + bh * (D_K * CONV_S);
    __half* cs_k_head = conv_state_k + bh * (N_HH * D_K * CONV_S);
    __half* cs_v_head = conv_state_v + bh * (N_HH * D_V * CONV_S);
    float* g_state = ssm_state + bh * (D_V * D_K);
    nc_gdp_step_f16_impl(
        q_in, k_in, v_in, w_beta, w_decay, wo_gate,
        conv_w_q, conv_w_k, conv_w_v, a_log, dt_bias, o_norm,
        cs_q_head, cs_k_head, cs_v_head, g_state, out,
        b, seq_len, h_v, h);
}

__global__ __launch_bounds__(256, 4) void nc_gdp_step_prefill_f16_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ w_beta,
    const __half* __restrict__ w_decay,
    const __half* __restrict__ conv_w_q,
    const __half* __restrict__ conv_w_k,
    const __half* __restrict__ conv_w_v,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ conv_state_q,
    __half* __restrict__ conv_state_k,
    __half* __restrict__ conv_state_v,
    float* __restrict__ ssm_state,
    __half* __restrict__ out_raw,
    int32_t seq_len,
    int32_t h_v) {
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t DV_SPLITS = 8;
    constexpr int32_t DV_TILE = D_V / DV_SPLITS;  // 8 rows per CTA, 1 row per warp
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = CONV_K - 1;
    constexpr int32_t CHUNK = 4;

    const int32_t blk_x = static_cast<int32_t>(blockIdx.x);
    const int32_t h = blk_x / DV_SPLITS;
    const int32_t dv_split = blk_x - h * DV_SPLITS;
    const int32_t dv_start = dv_split * DV_TILE;
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    __shared__ __half smem_cs_q[D_K * CONV_S];
    __shared__ __half smem_cs_k[N_HH * D_K * CONV_S];
    __shared__ __half smem_cs_v[N_HH * DV_TILE * CONV_S];

    __shared__ float smem_q[CHUNK][D_K];
    __shared__ float smem_k[CHUNK][N_HH][D_K];
    __shared__ float smem_v[CHUNK][N_HH][DV_TILE];
    __shared__ float smem_beta[CHUNK][N_HH];
    __shared__ float smem_decay[CHUNK];

    alignas(16) __shared__ union {
        struct {
            __half q_raw[CHUNK][D_K];
            __half k_raw[CHUNK][N_HH * D_K];
            __half v_raw[CHUNK][N_HH * DV_TILE];
        } in;
        __half out_tile[CHUNK][DV_TILE];
    } stage;

    const int64_t bh_base = static_cast<int64_t>(b) * h_v + h;

    // Load conv states into shared memory once per CTA.
    {
        const __half* cs_q_head = conv_state_q + bh_base * (D_K * CONV_S);
        const __half* cs_k_head = conv_state_k + bh_base * (N_HH * D_K * CONV_S);
        const __half* cs_v_head = conv_state_v + bh_base * (N_HH * D_V * CONV_S);
        for (int32_t i = tid; i < D_K * CONV_S; i += 256) {
            smem_cs_q[i] = cs_q_head[i];
        }
        for (int32_t i = tid; i < N_HH * D_K * CONV_S; i += 256) {
            smem_cs_k[i] = cs_k_head[i];
        }
        if (tid < N_HH * DV_TILE * CONV_S) {
            const int32_t j = tid / (DV_TILE * CONV_S);
            const int32_t rem = tid - j * (DV_TILE * CONV_S);
            const int32_t d_local = rem / CONV_S;
            const int32_t s_idx = rem - d_local * CONV_S;
            smem_cs_v[tid] = cs_v_head[(j * D_V + dv_start + d_local) * CONV_S + s_idx];
        }
    }

    // Each of the 8 warps owns 1 row of S[dv_start + warp, 0..127] in 4 registers.
    const int32_t dv = dv_start + warp;
    const float* g_row_in = ssm_state + bh_base * (D_V * D_K) + dv * D_K;
    float s0 = g_row_in[lane];
    float s1 = g_row_in[lane + 32];
    float s2 = g_row_in[lane + 64];
    float s3 = g_row_in[lane + 96];

    constexpr float Q_SCALE = 0.08838834764831845f;  // rsqrtf(128.0f)

    __syncthreads();

    for (int32_t t_base = 0; t_base < seq_len; t_base += CHUNK) {
        const int32_t chunk_n = (t_base + CHUNK <= seq_len) ? CHUNK : (seq_len - t_base);

        // 1. Bulk coalesced 128-bit (uint4 = 8x FP16) loads for the chunk.
        if (tid < chunk_n * 16) {
            const int32_t ct = tid >> 4;
            const int32_t v8 = tid & 15;
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + (t_base + ct)) * h_v + h;
            reinterpret_cast<uint4*>(stage.in.q_raw[ct])[v8] =
                reinterpret_cast<const uint4*>(q_in + bth * D_K)[v8];
        }
        if (tid < chunk_n * 48) {
            const int32_t blk = tid >> 4;
            const int32_t ct = blk / 3;
            const int32_t v8 = (blk - ct * 3) * 16 + (tid & 15);
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + (t_base + ct)) * h_v + h;
            reinterpret_cast<uint4*>(stage.in.k_raw[ct])[v8] =
                reinterpret_cast<const uint4*>(k_in + bth * (N_HH * D_K))[v8];
        }
        if (tid < chunk_n * N_HH) {
            const int32_t ct = tid / N_HH;
            const int32_t j = tid - ct * N_HH;
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + (t_base + ct)) * h_v + h;
            reinterpret_cast<uint4*>(stage.in.v_raw[ct])[j] =
                *reinterpret_cast<const uint4*>(v_in + bth * (N_HH * D_V) + j * D_V + dv_start);
        }
        __syncthreads();

        // 2. Parallel causal conv1d + SiLU + L2-norm + beta/decay across all 8 warps.
        if (warp == 0) {
            const __half* cw_q_head = conv_w_q + (static_cast<int64_t>(h) * D_K * CONV_K);
            for (int32_t ct = 0; ct < chunk_n; ++ct) {
                float qv[4];
                float sq = 0.0f;
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    const int32_t d = lane + i * 32;
                    qv[i] = nc_conv1d_k4_silu_step(
                        smem_cs_q + d * CONV_S,
                        cw_q_head + d * CONV_K,
                        stage.in.q_raw[ct][d]);
                    sq += qv[i] * qv[i];
                }
                const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f) * Q_SCALE;
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    smem_q[ct][lane + i * 32] = qv[i] * inv_norm;
                }
            }
        } else if (warp <= 3) {
            const int32_t j = warp - 1;
            const __half* cw_k_head = conv_w_k + (static_cast<int64_t>(h) * N_HH * D_K * CONV_K);
            for (int32_t ct = 0; ct < chunk_n; ++ct) {
                float kv[4];
                float sq = 0.0f;
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    const int32_t d = lane + i * 32;
                    const int32_t k_off = j * D_K + d;
                    kv[i] = nc_conv1d_k4_silu_step(
                        smem_cs_k + k_off * CONV_S,
                        cw_k_head + k_off * CONV_K,
                        stage.in.k_raw[ct][k_off]);
                    sq += kv[i] * kv[i];
                }
                const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f);
                #pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    smem_k[ct][j][lane + i * 32] = kv[i] * inv_norm;
                }
            }
        } else if (warp <= 6) {
            const int32_t j = warp - 4;
            if (lane < DV_TILE) {
                const __half* cw_v_head = conv_w_v + (static_cast<int64_t>(h) * N_HH * D_V * CONV_K);
                const int32_t v_off_global = j * D_V + dv_start + lane;
                const int32_t v_off_local = j * DV_TILE + lane;
                for (int32_t ct = 0; ct < chunk_n; ++ct) {
                    smem_v[ct][j][lane] = nc_conv1d_k4_silu_step(
                        smem_cs_v + v_off_local * CONV_S,
                        cw_v_head + v_off_global * CONV_K,
                        stage.in.v_raw[ct][v_off_local]);
                }
            }
        } else if (lane < chunk_n) {
            const float a_exp = expf(a_log[h]);
            const float dt_b = dt_bias[h];
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + (t_base + lane)) * h_v + h;
            smem_beta[lane][0] = nc_sigmoid(__half2float(w_beta[bth * N_HH + 0]));
            smem_beta[lane][1] = nc_sigmoid(__half2float(w_beta[bth * N_HH + 1]));
            smem_beta[lane][2] = nc_sigmoid(__half2float(w_beta[bth * N_HH + 2]));
            const float g = -a_exp * nc_softplus(__half2float(w_decay[bth]) + dt_b);
            smem_decay[lane] = expf(g);
        }
        __syncthreads();

        // 3. Barrier-free 3-step Householder recurrence + readout over the chunk.
        for (int32_t ct = 0; ct < chunk_n; ++ct) {
            const float decay = smem_decay[ct];
            s0 *= decay;
            s1 *= decay;
            s2 *= decay;
            s3 *= decay;

            {
                const float k0 = smem_k[ct][0][lane];
                const float k1 = smem_k[ct][0][lane + 32];
                const float k2 = smem_k[ct][0][lane + 64];
                const float k3 = smem_k[ct][0][lane + 96];
                const float sk = nc_warp_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
                const float d = smem_beta[ct][0] * (smem_v[ct][0][warp] - sk);
                s0 += d * k0;
                s1 += d * k1;
                s2 += d * k2;
                s3 += d * k3;
            }
            {
                const float k0 = smem_k[ct][1][lane];
                const float k1 = smem_k[ct][1][lane + 32];
                const float k2 = smem_k[ct][1][lane + 64];
                const float k3 = smem_k[ct][1][lane + 96];
                const float sk = nc_warp_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
                const float d = smem_beta[ct][1] * (smem_v[ct][1][warp] - sk);
                s0 += d * k0;
                s1 += d * k1;
                s2 += d * k2;
                s3 += d * k3;
            }
            {
                const float k0 = smem_k[ct][2][lane];
                const float k1 = smem_k[ct][2][lane + 32];
                const float k2 = smem_k[ct][2][lane + 64];
                const float k3 = smem_k[ct][2][lane + 96];
                const float sk = nc_warp_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
                const float d = smem_beta[ct][2] * (smem_v[ct][2][warp] - sk);
                s0 += d * k0;
                s1 += d * k1;
                s2 += d * k2;
                s3 += d * k3;
            }
            {
                const float q0 = smem_q[ct][lane];
                const float q1 = smem_q[ct][lane + 32];
                const float q2 = smem_q[ct][lane + 64];
                const float q3 = smem_q[ct][lane + 96];
                const float o_val = nc_warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);
                if (lane == 0) {
                    stage.out_tile[ct][warp] = __float2half(o_val);
                }
            }
        }
        __syncthreads();

        // 4. Bulk coalesced 128-bit (uint4 = 8x FP16) stores of unnormalized out_raw slice.
        if (tid < chunk_n) {
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + (t_base + tid)) * h_v + h;
            *reinterpret_cast<uint4*>(out_raw + bth * D_V + dv_start) =
                *reinterpret_cast<const uint4*>(stage.out_tile[tid]);
        }
        __syncthreads();
    }

    // Write final conv states and SSM state back to global memory once.
    {
        if (dv_split == 0) {
            __half* cs_q_head = conv_state_q + bh_base * (D_K * CONV_S);
            __half* cs_k_head = conv_state_k + bh_base * (N_HH * D_K * CONV_S);
            for (int32_t i = tid; i < D_K * CONV_S; i += 256) {
                cs_q_head[i] = smem_cs_q[i];
            }
            for (int32_t i = tid; i < N_HH * D_K * CONV_S; i += 256) {
                cs_k_head[i] = smem_cs_k[i];
            }
        }
        if (tid < N_HH * DV_TILE * CONV_S) {
            __half* cs_v_head = conv_state_v + bh_base * (N_HH * D_V * CONV_S);
            const int32_t j = tid / (DV_TILE * CONV_S);
            const int32_t rem = tid - j * (DV_TILE * CONV_S);
            const int32_t d_local = rem / CONV_S;
            const int32_t s_idx = rem - d_local * CONV_S;
            cs_v_head[(j * D_V + dv_start + d_local) * CONV_S + s_idx] = smem_cs_v[tid];
        }
        float* g_row_out = ssm_state + bh_base * (D_V * D_K) + dv * D_K;
        g_row_out[lane] = s0;
        g_row_out[lane + 32] = s1;
        g_row_out[lane + 64] = s2;
        g_row_out[lane + 96] = s3;
    }
}

__global__ __launch_bounds__(256, 4) void nc_gdp_out_norm_gate_f16_kernel(
    __half* __restrict__ out,
    const __half* __restrict__ wo_gate,
    const __half* __restrict__ o_norm,
    int32_t total_rows,
    int32_t h_v) {
    constexpr int32_t D_V = 64;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (row >= total_rows) {
        return;
    }
    const int64_t bth = static_cast<int64_t>(row) * h_v + h;
    const __half* o_norm_head = o_norm + static_cast<int64_t>(h) * D_V;
    const int32_t d0 = lane;
    const int32_t d1 = lane + 32;
    const float u0 = __half2float(out[bth * D_V + d0]) * nc_silu(__half2float(wo_gate[bth * D_V + d0]));
    const float u1 = __half2float(out[bth * D_V + d1]) * nc_silu(__half2float(wo_gate[bth * D_V + d1]));
    const float sum_u_sq = nc_warp_sum(u0 * u0 + u1 * u1);
    const float inv_rms = rsqrtf(sum_u_sq * (1.0f / static_cast<float>(D_V)) + 1e-5f);
    out[bth * D_V + d0] = __float2half(u0 * inv_rms * __half2float(o_norm_head[d0]));
    out[bth * D_V + d1] = __float2half(u1 * inv_rms * __half2float(o_norm_head[d1]));
}


__global__ void nc_gdp_step_generic_f16_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ w_beta,
    const __half* __restrict__ w_decay,
    const __half* __restrict__ wo_gate,
    const __half* __restrict__ conv_w_q,
    const __half* __restrict__ conv_w_k,
    const __half* __restrict__ conv_w_v,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm,
    __half* __restrict__ conv_state_q,
    __half* __restrict__ conv_state_k,
    __half* __restrict__ conv_state_v,
    float* __restrict__ ssm_state,
    __half* __restrict__ out,
    int32_t seq_len,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v) {
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = CONV_K - 1;

    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    __shared__ float smem_q[128];
    __shared__ float smem_k[N_HH][129]; // +1 pad avoids 32-bank stride
    __shared__ float smem_v[N_HH][65]; // +1 pad avoids 32-bank stride
    __shared__ float smem_o[64];

    const int64_t bh_base = static_cast<int64_t>(b) * h_v + h;
    __half* cs_q_head = conv_state_q + bh_base * (d_k * CONV_S);
    __half* cs_k_head = conv_state_k + bh_base * (N_HH * d_k * CONV_S);
    __half* cs_v_head = conv_state_v + bh_base * (N_HH * d_v * CONV_S);
    float* g_state = ssm_state + bh_base * (d_v * d_k);

    const __half* cw_q_head = conv_w_q + static_cast<int64_t>(h) * (d_k * CONV_K);
    const __half* cw_k_head = conv_w_k + static_cast<int64_t>(h) * (N_HH * d_k * CONV_K);
    const __half* cw_v_head = conv_w_v + static_cast<int64_t>(h) * (N_HH * d_v * CONV_K);
    const __half* o_norm_head = o_norm + static_cast<int64_t>(h) * d_v;

    const float a_exp = expf(a_log[h]);
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(static_cast<float>(d_k));

    for (int32_t t = 0; t < seq_len; ++t) {
        const int64_t bth = (static_cast<int64_t>(b) * seq_len + t) * h_v + h;

        for (int32_t i = tid; i < d_k; i += 256) {
            smem_q[i] = nc_conv1d_k4_silu_step(
                cs_q_head + i * CONV_S,
                cw_q_head + i * CONV_K,
                q_in[bth * d_k + i]);
        }
        for (int32_t i = tid; i < N_HH * d_k; i += 256) {
            const int32_t j = i / d_k;
            const int32_t d = i - j * d_k;
            smem_k[j][d] = nc_conv1d_k4_silu_step(
                cs_k_head + i * CONV_S,
                cw_k_head + i * CONV_K,
                k_in[bth * (N_HH * d_k) + i]);
        }
        for (int32_t i = tid; i < N_HH * d_v; i += 256) {
            const int32_t j = i / d_v;
            const int32_t d = i - j * d_v;
            smem_v[j][d] = nc_conv1d_k4_silu_step(
                cs_v_head + i * CONV_S,
                cw_v_head + i * CONV_K,
                v_in[bth * (N_HH * d_v) + i]);
        }
        __syncthreads();

        if (tid == 0) {
            float sq = 0.0f;
            for (int32_t d = 0; d < d_k; ++d) sq += smem_q[d] * smem_q[d];
            const float inv_q = rsqrtf(sq + 1e-6f) * q_scale;
            for (int32_t d = 0; d < d_k; ++d) smem_q[d] *= inv_q;
            for (int32_t j = 0; j < N_HH; ++j) {
                float sk = 0.0f;
                for (int32_t d = 0; d < d_k; ++d) sk += smem_k[j][d] * smem_k[j][d];
                const float inv_k = rsqrtf(sk + 1e-6f);
                for (int32_t d = 0; d < d_k; ++d) smem_k[j][d] *= inv_k;
            }
        }
        __syncthreads();

        const float beta0 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 0]));
        const float beta1 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 1]));
        const float beta2 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 2]));
        const float decay = expf(-a_exp * nc_softplus(__half2float(w_decay[bth]) + dt_b));

        if (tid < d_v) {
            float* g_row = g_state + tid * d_k;
            float sk0 = 0.0f;
            for (int32_t d = 0; d < d_k; ++d) {
                g_row[d] *= decay;
                sk0 += g_row[d] * smem_k[0][d];
            }
            const float d0 = beta0 * (smem_v[0][tid] - sk0);
            float sk1 = 0.0f;
            for (int32_t d = 0; d < d_k; ++d) {
                g_row[d] += d0 * smem_k[0][d];
                sk1 += g_row[d] * smem_k[1][d];
            }
            const float d1 = beta1 * (smem_v[1][tid] - sk1);
            float sk2 = 0.0f;
            for (int32_t d = 0; d < d_k; ++d) {
                g_row[d] += d1 * smem_k[1][d];
                sk2 += g_row[d] * smem_k[2][d];
            }
            const float d2 = beta2 * (smem_v[2][tid] - sk2);
            float o_val = 0.0f;
            for (int32_t d = 0; d < d_k; ++d) {
                g_row[d] += d2 * smem_k[2][d];
                o_val += g_row[d] * smem_q[d];
            }
            smem_o[tid] = o_val * nc_silu(__half2float(wo_gate[bth * d_v + tid]));
        }
        __syncthreads();

        if (tid == 0) {
            float sum_u_sq = 0.0f;
            for (int32_t d = 0; d < d_v; ++d) sum_u_sq += smem_o[d] * smem_o[d];
            const float inv_rms = rsqrtf(sum_u_sq * (1.0f / static_cast<float>(d_v)) + 1e-5f);
            for (int32_t d = 0; d < d_v; ++d) {
                out[bth * d_v + d] = __float2half(smem_o[d] * inv_rms * __half2float(o_norm_head[d]));
            }
        }
        __syncthreads();
    }
}

__global__ void nc_gdp_step_batched_f16_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ w_beta,
    const __half* __restrict__ w_decay,
    const __half* __restrict__ wo_gate,
    const __half* __restrict__ conv_w_q,
    const __half* __restrict__ conv_w_k,
    const __half* __restrict__ conv_w_v,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __half* __restrict__ o_norm,
    void* const* __restrict__ conv_state_q_ptrs,
    void* const* __restrict__ conv_state_k_ptrs,
    void* const* __restrict__ conv_state_v_ptrs,
    void* const* __restrict__ ssm_state_ptrs,
    __half* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    int32_t h_v) {
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_S = 3;
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t sid = d_slot_ids[b];
    if (sid < 0) {
        return;
    }
    __half* conv_state_q = reinterpret_cast<__half*>(conv_state_q_ptrs[sid]);
    __half* conv_state_k = reinterpret_cast<__half*>(conv_state_k_ptrs[sid]);
    __half* conv_state_v = reinterpret_cast<__half*>(conv_state_v_ptrs[sid]);
    float* ssm_state = reinterpret_cast<float*>(ssm_state_ptrs[sid]);
    if (!conv_state_q || !conv_state_k || !conv_state_v || !ssm_state) {
        return;
    }
    __half* cs_q_head = conv_state_q + (static_cast<int64_t>(h) * D_K * CONV_S);
    __half* cs_k_head = conv_state_k + (static_cast<int64_t>(h) * N_HH * D_K * CONV_S);
    __half* cs_v_head = conv_state_v + (static_cast<int64_t>(h) * N_HH * D_V * CONV_S);
    float* g_state = ssm_state + (static_cast<int64_t>(h) * D_V * D_K);
    nc_gdp_step_f16_impl(
        q_in, k_in, v_in, w_beta, w_decay, wo_gate,
        conv_w_q, conv_w_k, conv_w_v, a_log, dt_bias, o_norm,
        cs_q_head, cs_k_head, cs_v_head, g_state, out,
        b, 1, h_v, h);
}

}  // namespace

extern "C" es_status_t es_nc_gdp_step_f16(
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* w_beta,
    const void* w_decay,
    const void* wo_gate,
    const void* conv_w_q,
    const void* conv_w_k,
    const void* conv_w_v,
    const float* a_log,
    const float* dt_bias,
    const void* o_norm,
    void* conv_state_q,
    void* conv_state_k,
    void* conv_state_v,
    float* ssm_state,
    void* out,
    int32_t batch_size,
    int32_t seq_len,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream) {
    if (!q_in || !k_in || !v_in || !w_beta || !w_decay || !wo_gate ||
        !conv_w_q || !conv_w_k || !conv_w_v || !a_log || !dt_bias || !o_norm ||
        !conv_state_q || !conv_state_k || !conv_state_v || !ssm_state || !out) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || seq_len <= 0 || h_v <= 0 ||
        d_k <= 0 || d_k > 128 || d_v <= 0 || d_v > 64) {
        return ES_ERR_INVALID_ARG;
    }

    const bool gdp_aligned16 =
        (((reinterpret_cast<uintptr_t>(q_in) |
           reinterpret_cast<uintptr_t>(k_in) |
           reinterpret_cast<uintptr_t>(v_in) |
           reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    const dim3 grid(static_cast<uint32_t>(h_v), static_cast<uint32_t>(batch_size), 1);
    const dim3 block(256, 1, 1);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (d_k != 128 || d_v != 64 || (seq_len > 1 && !gdp_aligned16)) {
        nc_gdp_step_generic_f16_kernel<<<grid, block, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(q_in),
            reinterpret_cast<const __half*>(k_in),
            reinterpret_cast<const __half*>(v_in),
            reinterpret_cast<const __half*>(w_beta),
            reinterpret_cast<const __half*>(w_decay),
            reinterpret_cast<const __half*>(wo_gate),
            reinterpret_cast<const __half*>(conv_w_q),
            reinterpret_cast<const __half*>(conv_w_k),
            reinterpret_cast<const __half*>(conv_w_v),
            a_log,
            dt_bias,
            reinterpret_cast<const __half*>(o_norm),
            reinterpret_cast<__half*>(conv_state_q),
            reinterpret_cast<__half*>(conv_state_k),
            reinterpret_cast<__half*>(conv_state_v),
            ssm_state,
            reinterpret_cast<__half*>(out),
            seq_len,
            h_v,
            d_k,
            d_v);
    } else if (seq_len == 1) {
        const int64_t bh_total = static_cast<int64_t>(batch_size) * h_v;
        if (bh_total > 0 && bh_total < kNcGdpDvPoolFixedSlots && gdp_aligned16) {
            const auto pool = es_nc_gdp_internal::acquire_dv_pool(
                kNcGdpDvPoolFixedSlots, cu_stream);
            if (pool.done_ctr != nullptr) {
                const dim3 split_grid(static_cast<uint32_t>(h_v * 8), static_cast<uint32_t>(batch_size), 1);
                nc_gdp_step_split_f16_kernel<false><<<split_grid, block, 0, cu_stream>>>(
                    reinterpret_cast<const __half*>(q_in),
                    reinterpret_cast<const __half*>(k_in),
                    reinterpret_cast<const __half*>(v_in),
                    reinterpret_cast<const __half*>(w_beta),
                    reinterpret_cast<const __half*>(w_decay),
                    reinterpret_cast<const __half*>(wo_gate),
                    reinterpret_cast<const __half*>(conv_w_q),
                    reinterpret_cast<const __half*>(conv_w_k),
                    reinterpret_cast<const __half*>(conv_w_v),
                    a_log,
                    dt_bias,
                    reinterpret_cast<const __half*>(o_norm),
                    reinterpret_cast<__half*>(conv_state_q),
                    reinterpret_cast<__half*>(conv_state_k),
                    reinterpret_cast<__half*>(conv_state_v),
                    ssm_state,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    pool.u_pool, pool.sq_pool, pool.q_next, pool.k_next, pool.done_ctr,
                    reinterpret_cast<__half*>(out),
                    h_v);
                return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
            }
        }
        nc_gdp_step_f16_kernel<<<grid, block, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(q_in),
            reinterpret_cast<const __half*>(k_in),
            reinterpret_cast<const __half*>(v_in),
            reinterpret_cast<const __half*>(w_beta),
            reinterpret_cast<const __half*>(w_decay),
            reinterpret_cast<const __half*>(wo_gate),
            reinterpret_cast<const __half*>(conv_w_q),
            reinterpret_cast<const __half*>(conv_w_k),
            reinterpret_cast<const __half*>(conv_w_v),
            a_log,
            dt_bias,
            reinterpret_cast<const __half*>(o_norm),
            reinterpret_cast<__half*>(conv_state_q),
            reinterpret_cast<__half*>(conv_state_k),
            reinterpret_cast<__half*>(conv_state_v),
            ssm_state,
            reinterpret_cast<__half*>(out),
            h_v);
    } else if (seq_len < 32) {
        nc_gdp_step_short_f16_kernel<<<grid, block, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(q_in),
            reinterpret_cast<const __half*>(k_in),
            reinterpret_cast<const __half*>(v_in),
            reinterpret_cast<const __half*>(w_beta),
            reinterpret_cast<const __half*>(w_decay),
            reinterpret_cast<const __half*>(wo_gate),
            reinterpret_cast<const __half*>(conv_w_q),
            reinterpret_cast<const __half*>(conv_w_k),
            reinterpret_cast<const __half*>(conv_w_v),
            a_log,
            dt_bias,
            reinterpret_cast<const __half*>(o_norm),
            reinterpret_cast<__half*>(conv_state_q),
            reinterpret_cast<__half*>(conv_state_k),
            reinterpret_cast<__half*>(conv_state_v),
            ssm_state,
            reinterpret_cast<__half*>(out),
            seq_len,
            h_v);
    } else {
        const bool used_wy = es_nc_gdp_dsa::nc_gdp_wy_launch_prefill(
            reinterpret_cast<const __half*>(q_in),
            reinterpret_cast<const __half*>(k_in),
            reinterpret_cast<const __half*>(v_in),
            reinterpret_cast<const __half*>(w_beta),
            reinterpret_cast<const __half*>(w_decay),
            reinterpret_cast<const __half*>(conv_w_q),
            reinterpret_cast<const __half*>(conv_w_k),
            reinterpret_cast<const __half*>(conv_w_v),
            a_log,
            dt_bias,
            reinterpret_cast<__half*>(conv_state_q),
            reinterpret_cast<__half*>(conv_state_k),
            reinterpret_cast<__half*>(conv_state_v),
            ssm_state,
            reinterpret_cast<__half*>(out),
            batch_size,
            seq_len,
            h_v,
            cu_stream);
        if (!used_wy) {
            const dim3 prefill_grid(static_cast<uint32_t>(h_v * 8), static_cast<uint32_t>(batch_size), 1);
            nc_gdp_step_prefill_f16_kernel<<<prefill_grid, block, 0, cu_stream>>>(
                reinterpret_cast<const __half*>(q_in),
                reinterpret_cast<const __half*>(k_in),
                reinterpret_cast<const __half*>(v_in),
                reinterpret_cast<const __half*>(w_beta),
                reinterpret_cast<const __half*>(w_decay),
                reinterpret_cast<const __half*>(conv_w_q),
                reinterpret_cast<const __half*>(conv_w_k),
                reinterpret_cast<const __half*>(conv_w_v),
                a_log,
                dt_bias,
                reinterpret_cast<__half*>(conv_state_q),
                reinterpret_cast<__half*>(conv_state_k),
                reinterpret_cast<__half*>(conv_state_v),
                ssm_state,
                reinterpret_cast<__half*>(out),
                seq_len,
                h_v);
        }
        const int32_t total_rows = batch_size * seq_len;
        const dim3 norm_grid(static_cast<uint32_t>((total_rows + 7) / 8), static_cast<uint32_t>(h_v), 1);
        nc_gdp_out_norm_gate_f16_kernel<<<norm_grid, block, 0, cu_stream>>>(
            reinterpret_cast<__half*>(out),
            reinterpret_cast<const __half*>(wo_gate),
            reinterpret_cast<const __half*>(o_norm),
            total_rows,
            h_v);
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}


extern "C" es_status_t es_nc_gdp_step_batched_f16(
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* w_beta,
    const void* w_decay,
    const void* wo_gate,
    const void* conv_w_q,
    const void* conv_w_k,
    const void* conv_w_v,
    const float* a_log,
    const float* dt_bias,
    const void* o_norm,
    void* const* conv_state_q_ptrs,
    void* const* conv_state_k_ptrs,
    void* const* conv_state_v_ptrs,
    void* const* ssm_state_ptrs,
    void* out,
    const int32_t* d_slot_ids,
    int32_t batch_size,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream) {
    if (!q_in || !k_in || !v_in || !w_beta || !w_decay || !wo_gate ||
        !conv_w_q || !conv_w_k || !conv_w_v || !a_log || !dt_bias || !o_norm ||
        !conv_state_q_ptrs || !conv_state_k_ptrs || !conv_state_v_ptrs || !ssm_state_ptrs ||
        !out || !d_slot_ids) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || h_v <= 0 || d_k != 128 || d_v != 64) {
        return ES_ERR_INVALID_ARG;
    }
    const dim3 block(256, 1, 1);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int64_t bh_total = static_cast<int64_t>(batch_size) * h_v;
    if (bh_total > 0 && bh_total < kNcGdpDvPoolFixedSlots) {
        const auto pool = es_nc_gdp_internal::acquire_dv_pool(
            kNcGdpDvPoolFixedSlots, cu_stream);
        if (pool.done_ctr != nullptr) {
            const dim3 split_grid(static_cast<uint32_t>(h_v * 8), static_cast<uint32_t>(batch_size), 1);
            nc_gdp_step_split_f16_kernel<true><<<split_grid, block, 0, cu_stream>>>(
                reinterpret_cast<const __half*>(q_in),
                reinterpret_cast<const __half*>(k_in),
                reinterpret_cast<const __half*>(v_in),
                reinterpret_cast<const __half*>(w_beta),
                reinterpret_cast<const __half*>(w_decay),
                reinterpret_cast<const __half*>(wo_gate),
                reinterpret_cast<const __half*>(conv_w_q),
                reinterpret_cast<const __half*>(conv_w_k),
                reinterpret_cast<const __half*>(conv_w_v),
                a_log,
                dt_bias,
                reinterpret_cast<const __half*>(o_norm),
                nullptr, nullptr, nullptr, nullptr,
                conv_state_q_ptrs,
                conv_state_k_ptrs,
                conv_state_v_ptrs,
                ssm_state_ptrs,
                d_slot_ids,
                pool.u_pool, pool.sq_pool, pool.q_next, pool.k_next, pool.done_ctr,
                reinterpret_cast<__half*>(out),
                h_v);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }
    const dim3 grid(static_cast<uint32_t>(h_v), static_cast<uint32_t>(batch_size), 1);
    nc_gdp_step_batched_f16_kernel<<<grid, block, 0, cu_stream>>>(
        reinterpret_cast<const __half*>(q_in),
        reinterpret_cast<const __half*>(k_in),
        reinterpret_cast<const __half*>(v_in),
        reinterpret_cast<const __half*>(w_beta),
        reinterpret_cast<const __half*>(w_decay),
        reinterpret_cast<const __half*>(wo_gate),
        reinterpret_cast<const __half*>(conv_w_q),
        reinterpret_cast<const __half*>(conv_w_k),
        reinterpret_cast<const __half*>(conv_w_v),
        a_log,
        dt_bias,
        reinterpret_cast<const __half*>(o_norm),
        conv_state_q_ptrs,
        conv_state_k_ptrs,
        conv_state_v_ptrs,
        ssm_state_ptrs,
        reinterpret_cast<__half*>(out),
        d_slot_ids,
        h_v);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

