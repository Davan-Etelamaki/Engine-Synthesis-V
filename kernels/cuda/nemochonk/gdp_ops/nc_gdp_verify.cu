// NemoChonk batched verify-dpos (DV_SPLITS=8 + non-split) and TreeWY ancestor-masked verify kernels.
#include "es_kernels/nemochonk.h"
#include "nc_gdp_dsa_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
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

using es_nc_gdp_dsa::nc_sigmoid;
using es_nc_gdp_dsa::nc_silu;
using es_nc_gdp_dsa::nc_softplus;
using es_nc_gdp_dsa::nc_warp_sum;

constexpr float NC_VERIFY_LOG2E = 1.44269504088896340736f;
constexpr int32_t kNcGdpDvPoolFixedSlots = 96;

__device__ __forceinline__ float4 nc_v_load_f4_safe(const float* p, int32_t lane) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return reinterpret_cast<const float4*>(p)[lane];
    }
    const int32_t base = lane << 2;
    return make_float4(p[base], p[base + 1], p[base + 2], p[base + 3]);
}

__device__ __forceinline__ void nc_v_store_f4_safe(float* p, int32_t lane, float4 v) {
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

__device__ __forceinline__ float nc_v_conv1d_step(
    __half* state3, const __half* weight4, __half x_in) {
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

__device__ __forceinline__ uint4 nc_v_ldcg_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ void nc_v_copy_halves(
    __half* dst, const __half* src, int32_t count, int32_t tid, int32_t stride) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u &&
        (count & 7) == 0) {
        const int32_t nvec = count >> 3;
        uint4* dv = reinterpret_cast<uint4*>(dst);
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (int32_t i = tid; i < nvec; i += stride) {
            dv[i] = sv[i];
        }
    } else {
        for (int32_t i = tid; i < count; i += stride) {
            dst[i] = src[i];
        }
    }
}

__device__ __forceinline__ void nc_v_copy_halves_ldcg(
    __half* dst, const __half* src, int32_t count, int32_t tid, int32_t stride) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u &&
        (count & 7) == 0) {
        const int32_t nvec = count >> 3;
        uint4* dv = reinterpret_cast<uint4*>(dst);
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (int32_t i = tid; i < nvec; i += stride) {
            dv[i] = nc_v_ldcg_u4(&sv[i]);
        }
    } else {
        uint16_t* d16 = reinterpret_cast<uint16_t*>(dst);
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
        for (int32_t i = tid; i < count; i += stride) {
            d16[i] = __ldcg(&s16[i]);
        }
    }
}

__device__ __forceinline__ float nc_v_exp2_clamped(float log_val) {
    return isfinite(log_val) ? exp2f(fminf(log_val, 0.0f) * NC_VERIFY_LOG2E)
                             : ((log_val < 0.0f) ? 0.0f : 1.0f);
}

__device__ __forceinline__ float nc_v_safe_exp_diff_anchored(float a, float b, float anchor) {
    const float aa = isfinite(anchor) ? (a - anchor) : a;
    const float bb = isfinite(anchor) ? (b - anchor) : b;
    const float d = aa - bb;
    if (isnan(d)) {
        return 0.0f;
    }
    return isfinite(d) ? exp2f(fminf(d, 0.0f) * NC_VERIFY_LOG2E) : ((d < 0.0f) ? 0.0f : 1.0f);
}

// Non-split batched verify-dpos kernel (used when batch_size * h_v >= 96 or pool unavailable).
__global__ __launch_bounds__(256, 2) void nc_gdp_step_verify_dpos_batched_f16_kernel(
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
    void* const* __restrict__ verify_conv_q_ptrs,
    void* const* __restrict__ verify_conv_k_ptrs,
    void* const* __restrict__ verify_conv_v_ptrs,
    void* const* __restrict__ verify_ssm_ptrs,
    __half* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    int32_t slot_id_stride,
    int32_t stride,
    int32_t h_v) {
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = CONV_K - 1;

    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t sid = d_slot_ids[static_cast<int64_t>(b) * slot_id_stride];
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

    const int64_t q_head_off = static_cast<int64_t>(h) * D_K * CONV_S;
    const int64_t k_head_off = static_cast<int64_t>(h) * N_HH * D_K * CONV_S;
    const int64_t v_head_off = static_cast<int64_t>(h) * N_HH * D_V * CONV_S;
    const int64_t ssm_head_off = static_cast<int64_t>(h) * D_V * D_K;

    __half* cs_q_head = conv_state_q + q_head_off;
    __half* cs_k_head = conv_state_k + k_head_off;
    __half* cs_v_head = conv_state_v + v_head_off;
    float* g_state = ssm_state + ssm_head_off;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    alignas(16) __shared__ float smem_q[D_K];
    alignas(16) __shared__ float smem_k[N_HH][D_K];
    alignas(16) __shared__ float smem_v[N_HH][D_V];
    alignas(16) __shared__ float smem_o[D_V];

    float4 s[8];
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
        const int32_t dv = warp * 8 + r;
        s[r] = nc_v_load_f4_safe(g_state + dv * D_K, lane);
    }

    const float a_exp = exp2f(a_log[h] * NC_VERIFY_LOG2E);
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(static_cast<float>(D_K));

    const __half* cw_q_head = conv_w_q + static_cast<int64_t>(h) * D_K * CONV_K;
    const __half* cw_k_head = conv_w_k + static_cast<int64_t>(h) * N_HH * D_K * CONV_K;
    const __half* cw_v_head = conv_w_v + static_cast<int64_t>(h) * N_HH * D_V * CONV_K;
    const __half* o_norm_head = o_norm + static_cast<int64_t>(h) * D_V;

    for (int32_t t = 0; t < stride; ++t) {
        const int64_t bth = (static_cast<int64_t>(b) * stride + t) * h_v + h;
        const int64_t ckpt_idx = static_cast<int64_t>(sid) * 8 + t;
        __half* vq_base = reinterpret_cast<__half*>(verify_conv_q_ptrs[ckpt_idx]);
        __half* vk_base = reinterpret_cast<__half*>(verify_conv_k_ptrs[ckpt_idx]);
        __half* vv_base = reinterpret_cast<__half*>(verify_conv_v_ptrs[ckpt_idx]);
        float* vs_base = reinterpret_cast<float*>(verify_ssm_ptrs[ckpt_idx]);

        if (warp == 0) {
            __half* v_cs_q = vq_base ? (vq_base + q_head_off) : nullptr;
            float qv[4];
            float sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = (lane << 2) + i;
                __half* st = cs_q_head + d * CONV_S;
                qv[i] = nc_v_conv1d_step(st, cw_q_head + d * CONV_K, q_in[bth * D_K + d]);
                if (v_cs_q) {
                    __half* vst = v_cs_q + d * CONV_S;
                    vst[0] = st[0];
                    vst[1] = st[1];
                    vst[2] = st[2];
                }
                sq += qv[i] * qv[i];
            }
            const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f) * q_scale;
            reinterpret_cast<float4*>(smem_q)[lane] = make_float4(
                qv[0] * inv_norm, qv[1] * inv_norm, qv[2] * inv_norm, qv[3] * inv_norm);
        } else if (warp <= 3) {
            const int32_t j = warp - 1;
            __half* v_cs_k = vk_base ? (vk_base + k_head_off) : nullptr;
            float kv[4];
            float sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = (lane << 2) + i;
                const int32_t k_off = j * D_K + d;
                __half* st = cs_k_head + k_off * CONV_S;
                kv[i] = nc_v_conv1d_step(st, cw_k_head + k_off * CONV_K, k_in[bth * (N_HH * D_K) + k_off]);
                if (v_cs_k) {
                    __half* vst = v_cs_k + k_off * CONV_S;
                    vst[0] = st[0];
                    vst[1] = st[1];
                    vst[2] = st[2];
                }
                sq += kv[i] * kv[i];
            }
            const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f);
            reinterpret_cast<float4*>(smem_k[j])[lane] = make_float4(
                kv[0] * inv_norm, kv[1] * inv_norm, kv[2] * inv_norm, kv[3] * inv_norm);
        } else if (warp <= 6) {
            const int32_t j = warp - 4;
            __half* v_cs_v = vv_base ? (vv_base + v_head_off) : nullptr;
            #pragma unroll
            for (int32_t i = 0; i < 2; ++i) {
                const int32_t d = lane + i * 32;
                const int32_t v_off = j * D_V + d;
                __half* st = cs_v_head + v_off * CONV_S;
                smem_v[j][d] = nc_v_conv1d_step(st, cw_v_head + v_off * CONV_K, v_in[bth * (N_HH * D_V) + v_off]);
                if (v_cs_v) {
                    __half* vst = v_cs_v + v_off * CONV_S;
                    vst[0] = st[0];
                    vst[1] = st[1];
                    vst[2] = st[2];
                }
            }
        }
        __syncthreads();

        const float beta0 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 0]));
        const float beta1 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 1]));
        const float beta2 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 2]));
        const float g = -a_exp * nc_softplus(__half2float(w_decay[bth]) + dt_b);
        const float decay = exp2f(g * NC_VERIFY_LOG2E);

        const float4 k0 = reinterpret_cast<const float4*>(smem_k[0])[lane];
        const float4 k1 = reinterpret_cast<const float4*>(smem_k[1])[lane];
        const float4 k2 = reinterpret_cast<const float4*>(smem_k[2])[lane];
        const float4 qv = reinterpret_cast<const float4*>(smem_q)[lane];

        float* v_g_state = vs_base ? (vs_base + ssm_head_off) : nullptr;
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
            const float4 sv = make_float4(s0, s1, s2, s3);
            s[r] = sv;
            if (v_g_state) {
                nc_v_store_f4_safe(v_g_state + dv * D_K, lane, sv);
            }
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
        nc_v_store_f4_safe(g_state + dv * D_K, lane, s[r]);
    }
}

// DV_SPLITS=8 batched verify-dpos kernel (batch_size * h_v < 96).
// Keeps conv_state_q/k in smem (total 5.2 KiB <= 5.5 KiB) across t=0..stride-1 so
// global cs_q/cs_k are read once by all 8 splits and committed exclusively by the last CTA.
__global__ __launch_bounds__(256, 4) void nc_gdp_step_verify_dpos_split_f16_kernel(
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
    void* const* __restrict__ verify_conv_q_ptrs,
    void* const* __restrict__ verify_conv_k_ptrs,
    void* const* __restrict__ verify_conv_v_ptrs,
    void* const* __restrict__ verify_ssm_ptrs,
    float* __restrict__ u_pool,
    float* __restrict__ sq_pool,
    __half* __restrict__ q_next_pool,
    __half* __restrict__ k_next_pool,
    uint32_t* __restrict__ done_ctr,
    __half* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    int32_t slot_id_stride,
    int32_t stride,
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
    const int32_t sid = d_slot_ids[static_cast<int64_t>(b) * slot_id_stride];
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

    const int64_t q_head_off = static_cast<int64_t>(h) * D_K * CONV_S;
    const int64_t k_head_off = static_cast<int64_t>(h) * N_HH * D_K * CONV_S;
    const int64_t v_head_off = static_cast<int64_t>(h) * N_HH * D_V * CONV_S;
    const int64_t ssm_head_off = static_cast<int64_t>(h) * D_V * D_K;
    const int64_t bh = static_cast<int64_t>(b) * h_v + h;

    __half* cs_q_head = conv_state_q + q_head_off;
    __half* cs_k_head = conv_state_k + k_head_off;
    __half* cs_v_head = conv_state_v + v_head_off;
    float* g_state = ssm_state + ssm_head_off;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    alignas(16) __shared__ __half smem_cs_q[D_K * CONV_S];         //   768 B
    alignas(16) __shared__ __half smem_cs_k[N_HH * D_K * CONV_S];  // 2,304 B
    alignas(16) __shared__ __half smem_cs_v[N_HH * DV_TILE * CONV_S]; // 144 B
    alignas(16) __shared__ float smem_q[D_K];                      //   512 B
    alignas(16) __shared__ float smem_k[N_HH][D_K];                // 1,536 B
    alignas(16) __shared__ float smem_v[N_HH][DV_TILE];            //    96 B
    __shared__ float smem_u[DV_TILE];                              //    32 B
    __shared__ int32_t sh_is_last;                                 //     4 B

    nc_v_copy_halves(smem_cs_q, cs_q_head, D_K * CONV_S, tid, 256);
    nc_v_copy_halves(smem_cs_k, cs_k_head, N_HH * D_K * CONV_S, tid, 256);
    if (tid < N_HH * DV_TILE * CONV_S) {
        const int32_t j = tid / (DV_TILE * CONV_S);
        const int32_t rem = tid - j * (DV_TILE * CONV_S);
        const int32_t d_local = rem / CONV_S;
        const int32_t s_idx = rem - d_local * CONV_S;
        smem_cs_v[tid] = cs_v_head[(j * D_V + dv_start + d_local) * CONV_S + s_idx];
    }

    const int32_t dv = dv_start + warp;
    float4 s = nc_v_load_f4_safe(g_state + dv * D_K, lane);
    const float a_exp = exp2f(a_log[h] * NC_VERIFY_LOG2E);
    const float dt_b = dt_bias[h];
    const float q_scale = rsqrtf(static_cast<float>(D_K));

    const __half* cw_q_head = conv_w_q + static_cast<int64_t>(h) * D_K * CONV_K;
    const __half* cw_k_head = conv_w_k + static_cast<int64_t>(h) * N_HH * D_K * CONV_K;
    const __half* cw_v_head = conv_w_v + static_cast<int64_t>(h) * N_HH * D_V * CONV_K;
    __syncthreads();

    for (int32_t t = 0; t < stride; ++t) {
        const int64_t bth = (static_cast<int64_t>(b) * stride + t) * h_v + h;
        const int64_t ckpt_idx = static_cast<int64_t>(sid) * 8 + t;
        __half* vq_base = reinterpret_cast<__half*>(verify_conv_q_ptrs[ckpt_idx]);
        __half* vk_base = reinterpret_cast<__half*>(verify_conv_k_ptrs[ckpt_idx]);
        __half* vv_base = reinterpret_cast<__half*>(verify_conv_v_ptrs[ckpt_idx]);
        float* vs_base = reinterpret_cast<float*>(verify_ssm_ptrs[ckpt_idx]);

        if (warp == 0) {
            __half* v_cs_q = (dv_split == 0 && vq_base) ? (vq_base + q_head_off) : nullptr;
            float qv[4];
            float sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = (lane << 2) + i;
                __half* st = smem_cs_q + d * CONV_S;
                qv[i] = nc_v_conv1d_step(st, cw_q_head + d * CONV_K, q_in[bth * D_K + d]);
                if (v_cs_q) {
                    __half* vst = v_cs_q + d * CONV_S;
                    vst[0] = st[0];
                    vst[1] = st[1];
                    vst[2] = st[2];
                }
                sq += qv[i] * qv[i];
            }
            const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f) * q_scale;
            reinterpret_cast<float4*>(smem_q)[lane] = make_float4(
                qv[0] * inv_norm, qv[1] * inv_norm, qv[2] * inv_norm, qv[3] * inv_norm);
        } else if (warp <= 3) {
            const int32_t j = warp - 1;
            __half* v_cs_k = (dv_split == 0 && vk_base) ? (vk_base + k_head_off) : nullptr;
            float kv[4];
            float sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = (lane << 2) + i;
                const int32_t k_off = j * D_K + d;
                __half* st = smem_cs_k + k_off * CONV_S;
                kv[i] = nc_v_conv1d_step(st, cw_k_head + k_off * CONV_K, k_in[bth * (N_HH * D_K) + k_off]);
                if (v_cs_k) {
                    __half* vst = v_cs_k + k_off * CONV_S;
                    vst[0] = st[0];
                    vst[1] = st[1];
                    vst[2] = st[2];
                }
                sq += kv[i] * kv[i];
            }
            const float inv_norm = rsqrtf(nc_warp_sum(sq) + 1e-6f);
            reinterpret_cast<float4*>(smem_k[j])[lane] = make_float4(
                kv[0] * inv_norm, kv[1] * inv_norm, kv[2] * inv_norm, kv[3] * inv_norm);
        } else if (warp <= 6) {
            const int32_t j = warp - 4;
            if (lane < DV_TILE) {
                const int32_t v_off_g = j * D_V + dv_start + lane;
                const int32_t v_off_l = j * DV_TILE + lane;
                __half* st = smem_cs_v + v_off_l * CONV_S;
                smem_v[j][lane] = nc_v_conv1d_step(st, cw_v_head + v_off_g * CONV_K, v_in[bth * (N_HH * D_V) + v_off_g]);
                if (vv_base) {
                    __half* vst = vv_base + v_head_off + v_off_g * CONV_S;
                    vst[0] = st[0];
                    vst[1] = st[1];
                    vst[2] = st[2];
                }
            }
        }
        __syncthreads();

        const float beta0 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 0]));
        const float beta1 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 1]));
        const float beta2 = nc_sigmoid(__half2float(w_beta[bth * N_HH + 2]));
        const float g = -a_exp * nc_softplus(__half2float(w_decay[bth]) + dt_b);
        const float decay = exp2f(g * NC_VERIFY_LOG2E);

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
        s = make_float4(s0, s1, s2, s3);

        if (vs_base) {
            nc_v_store_f4_safe(vs_base + ssm_head_off + dv * D_K, lane, s);
        }
        if (lane == 0) {
            const float u_val = o_val * nc_silu(__half2float(wo_gate[bth * D_V + dv]));
            smem_u[warp] = u_val;
            __stcg(&u_pool[bh * (8 * D_V) + t * D_V + dv], u_val);
        }
        __syncthreads();
        if (tid == 0) {
            float part_sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < DV_TILE; ++i) {
                part_sq = fmaf(smem_u[i], smem_u[i], part_sq);
            }
            __stcg(&sq_pool[bh * (8 * DV_SPLITS) + t * DV_SPLITS + dv_split], part_sq);
        }
        __syncthreads();
    }

    nc_v_store_f4_safe(g_state + dv * D_K, lane, s);
    if (tid < N_HH * DV_TILE * CONV_S) {
        const int32_t j = tid / (DV_TILE * CONV_S);
        const int32_t rem = tid - j * (DV_TILE * CONV_S);
        const int32_t d_local = rem / CONV_S;
        const int32_t s_idx = rem - d_local * CONV_S;
        cs_v_head[(j * D_V + dv_start + d_local) * CONV_S + s_idx] = smem_cs_v[tid];
    }
    if (dv_split == 0) {
        nc_v_copy_halves(q_next_pool + bh * (D_K * CONV_S), smem_cs_q, D_K * CONV_S, tid, 256);
        nc_v_copy_halves(k_next_pool + bh * (N_HH * D_K * CONV_S), smem_cs_k, N_HH * D_K * CONV_S, tid, 256);
    }
    // Every thread flushes its own writes (q_next/k_next/u_pool/sq_pool) to GPU L2
    // before tid==0 releases done_ctr via atomicAdd.
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const uint32_t ticket = atomicAdd(&done_ctr[bh], 1u);
        sh_is_last = (ticket == static_cast<uint32_t>(DV_SPLITS - 1)) ? 1 : 0;
        if (sh_is_last) {
            atomicExch(&done_ctr[bh], 0u);
        }
    }
    __syncthreads();

    if (sh_is_last) {
        nc_v_copy_halves_ldcg(cs_q_head, q_next_pool + bh * (D_K * CONV_S), D_K * CONV_S, tid, 256);
        nc_v_copy_halves_ldcg(cs_k_head, k_next_pool + bh * (N_HH * D_K * CONV_S), N_HH * D_K * CONV_S, tid, 256);
        const __half* o_norm_head = o_norm + static_cast<int64_t>(h) * D_V;
        for (int32_t t = warp; t < stride; t += 8) {
            const int64_t bth = (static_cast<int64_t>(b) * stride + t) * h_v + h;
            float total_sq = 0.0f;
            #pragma unroll
            for (int32_t sp = 0; sp < DV_SPLITS; ++sp) {
                total_sq += __ldcg(&sq_pool[bh * (8 * DV_SPLITS) + t * DV_SPLITS + sp]);
            }
            const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(D_V)) + 1e-5f);
            const int32_t d0 = lane;
            const int32_t d1 = lane + 32;
            const float u0 = __ldcg(&u_pool[bh * (8 * D_V) + t * D_V + d0]);
            const float u1 = __ldcg(&u_pool[bh * (8 * D_V) + t * D_V + d1]);
            out[bth * D_V + d0] = __float2half(u0 * inv_rms * __half2float(o_norm_head[d0]));
            out[bth * D_V + d1] = __float2half(u1 * inv_rms * __half2float(o_norm_head[d1]));
        }
    }
}

// Ancestor-masked TreeWY speculative GDP verify (1 <= num_nodes <= 16, M <= 48).
// Uses exact FP32 WY factor T = (I + A_anc)^{-1} with explicit upper-triangle & non-ancestor zeroing.
// Zero global scratch needed (42.92 KiB static SMEM, STACK:0 LOCAL:0).
// Grid: (h_v * 8, batch_size, 1), Block: 256 (8 warps, 1 V row per warp).
__global__ __launch_bounds__(256, 2) void nc_gdp_wy_tree_verify_f16_kernel(
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const __half* __restrict__ v_in,
    const __half* __restrict__ beta_in,
    const float* __restrict__ g_step_in,
    const float* __restrict__ ssm_in,
    const int32_t* __restrict__ parent_idx,
    __half* __restrict__ out_raw,
    float* __restrict__ out_node_states,
    int32_t num_nodes,
    int32_t h_v) {
    constexpr int32_t MAX_N = 16;
    constexpr int32_t MAX_M = 48;
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t N_HH = 3;
    constexpr int32_t DV_SPLITS = 8;
    constexpr int32_t DV_TILE = 8;
    constexpr int32_t M_STRIDE = 52;

    alignas(16) __shared__ __half sh_K[MAX_M][D_K];           // 12,288 B
    alignas(16) __shared__ float sh_T[MAX_M][M_STRIDE];       //  9,984 B
    alignas(16) __shared__ union {                            //  9,984 B
        float A[MAX_M][M_STRIDE];
        struct {
            float M[MAX_N][MAX_M];                            //  3,072 B
            float R[DV_TILE][MAX_M];                          //  1,536 B
            float D[DV_TILE][MAX_M];                          //  1,536 B
        } solve;
    } sh_aux;
    alignas(16) __shared__ __half sh_Q[MAX_N][D_K];           //  4,096 B
    alignas(16) __shared__ __half sh_V[MAX_M][DV_TILE];       //    768 B
    alignas(16) __shared__ float sh_dec[MAX_N][MAX_N];        //  1,024 B
    __shared__ float sh_g_cum[MAX_N];                         //     64 B
    __shared__ float sh_exp_g[MAX_N];                         //     64 B
    __shared__ float sh_beta[MAX_M];                          //    192 B
    __shared__ uint32_t sh_anc[MAX_N];                        //     64 B
    __shared__ uint8_t sh_tok[MAX_M];                         //     48 B

    const int32_t blk_x = static_cast<int32_t>(blockIdx.x);
    const int32_t h = blk_x / DV_SPLITS;
    const int32_t vt = blk_x - h * DV_SPLITS;
    const int32_t dv_base = vt * DV_TILE;
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t mlen = num_nodes * N_HH;
    const int64_t bh = static_cast<int64_t>(b) * h_v + h;

    // 1. Load Q[N, 128], K[M, 128], V[M, 8], beta[M] into SMEM.
    for (int32_t idx = tid; idx < num_nodes * D_K; idx += 256) {
        const int32_t u = idx / D_K;
        const int32_t d = idx - u * D_K;
        const int64_t bth = (static_cast<int64_t>(b) * num_nodes + u) * h_v + h;
        sh_Q[u][d] = q_norm[bth * D_K + d];
    }
    for (int32_t idx = tid; idx < mlen * D_K; idx += 256) {
        const int32_t r = idx / D_K;
        const int32_t d = idx - r * D_K;
        const int32_t u = r / N_HH;
        const int32_t j = r - u * N_HH;
        const int64_t bth = (static_cast<int64_t>(b) * num_nodes + u) * h_v + h;
        sh_K[r][d] = k_norm[bth * (N_HH * D_K) + j * D_K + d];
    }
    for (int32_t idx = tid; idx < mlen * DV_TILE; idx += 256) {
        const int32_t r = idx / DV_TILE;
        const int32_t dl = idx - r * DV_TILE;
        const int32_t u = r / N_HH;
        const int32_t j = r - u * N_HH;
        const int64_t bth = (static_cast<int64_t>(b) * num_nodes + u) * h_v + h;
        sh_V[r][dl] = v_in[bth * (N_HH * D_V) + j * D_V + dv_base + dl];
    }
    if (tid < MAX_M) {
        sh_tok[tid] = static_cast<uint8_t>(tid / N_HH);
        if (tid < mlen) {
            const int32_t u = tid / N_HH;
            const int32_t j = tid - u * N_HH;
            const int64_t bth = (static_cast<int64_t>(b) * num_nodes + u) * h_v + h;
            sh_beta[tid] = __half2float(beta_in[bth * N_HH + j]);
        } else {
            sh_beta[tid] = 0.0f;
        }
    }
    // Single-thread topological ancestor bitmask & cumulative log-decay computation (N <= 16).
    if (tid == 0) {
        for (int32_t u = 0; u < MAX_N; ++u) {
            if (u < num_nodes) {
                const int64_t bth = (static_cast<int64_t>(b) * num_nodes + u) * h_v + h;
                const float g_u = g_step_in[bth];
                const int32_t p = parent_idx[u];
                if (u == 0 || p < 0 || p >= u) {
                    sh_anc[u] = 1u << u;
                    sh_g_cum[u] = g_u;
                } else {
                    sh_anc[u] = sh_anc[p] | (1u << u);
                    sh_g_cum[u] = sh_g_cum[p] + g_u;
                }
                sh_exp_g[u] = nc_v_exp2_clamped(sh_g_cum[u]);
            } else {
                sh_anc[u] = 0u;
                sh_g_cum[u] = 0.0f;
                sh_exp_g[u] = 0.0f;
            }
        }
    }
    // Explicit zeroing of T = I_48 and entire A[48][48] (upper-triangle & non-ancestors).
    for (int32_t idx = tid; idx < MAX_M * MAX_M; idx += 256) {
        const int32_t r = idx / MAX_M;
        const int32_t c = idx - r * MAX_M;
        sh_T[r][c] = (r == c) ? 1.0f : 0.0f;
        sh_aux.A[r][c] = 0.0f;
    }
    __syncthreads();

    // Anchor-shifted exp2f pairwise decay matrix between ancestors.
    const float g_anchor = sh_g_cum[0];
    {
        const int32_t u = tid >> 4;
        const int32_t v = tid & 15;
        const bool is_anc = (u < num_nodes && v < num_nodes && (((sh_anc[u] >> v) & 1u) != 0u));
        sh_dec[u][v] = is_anc
            ? nc_v_safe_exp_diff_anchored(sh_g_cum[u], sh_g_cum[v], g_anchor)
            : 0.0f;
    }
    __syncthreads();

    // 2. Strictly lower-triangular ancestor-masked A[r][c] = beta[r] * dec(u_r, u_c) * <k_r, k_c>.
    for (int32_t r = warp; r < mlen; r += 8) {
        const int32_t ur = sh_tok[r];
        const uint32_t anc_r = sh_anc[ur];
        const float br = sh_beta[r];
        const float4 kr = make_float4(
            __half2float(sh_K[r][(lane << 2) + 0]),
            __half2float(sh_K[r][(lane << 2) + 1]),
            __half2float(sh_K[r][(lane << 2) + 2]),
            __half2float(sh_K[r][(lane << 2) + 3]));
        for (int32_t c = 0; c < r; ++c) {
            const int32_t uc = sh_tok[c];
            if (((anc_r >> uc) & 1u) == 0u) {
                continue;
            }
            const float dot = nc_warp_sum(
                kr.x * __half2float(sh_K[c][(lane << 2) + 0]) +
                kr.y * __half2float(sh_K[c][(lane << 2) + 1]) +
                kr.z * __half2float(sh_K[c][(lane << 2) + 2]) +
                kr.w * __half2float(sh_K[c][(lane << 2) + 3]));
            if (lane == 0) {
                sh_aux.A[r][c] = br * sh_dec[ur][uc] * dot;
            }
        }
    }
    __syncthreads();

    // 3. Exact block-parallel inversion T = (I + A)^{-1} across 3x 16x16 blocks.
    if (warp < 3) {
        const int32_t base = warp * 16;
        const int32_t blk_len = (base < mlen) ? ((mlen - base < 16) ? (mlen - base) : 16) : 0;
        for (int32_t i = 1; i < blk_len; ++i) {
            if (lane < i) {
                float sum = -sh_aux.A[base + i][base + lane];
                for (int32_t k = lane + 1; k < i; ++k) {
                    sum = fmaf(-sh_aux.A[base + i][base + k], sh_T[base + k][base + lane], sum);
                }
                sh_T[base + i][base + lane] = sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    {
        const bool is_t32 = (warp >= 4);
        const int32_t ltid = tid & 127;
        const int32_t rb = is_t32 ? 32 : 16;
        const int32_t cb = is_t32 ? 16 : 0;
        const int32_t col = ltid & 15;
        const int32_t r0 = ltid >> 4;
        const int32_t r1 = r0 + 8;

        float p0 = 0.0f, p1 = 0.0f;
        if (rb + r0 < mlen && cb + col < mlen) {
            for (int32_t k = col; k < 16; ++k) {
                p0 = fmaf(sh_aux.A[rb + r0][cb + k], sh_T[cb + k][cb + col], p0);
            }
        }
        if (rb + r1 < mlen && cb + col < mlen) {
            for (int32_t k = col; k < 16; ++k) {
                p1 = fmaf(sh_aux.A[rb + r1][cb + k], sh_T[cb + k][cb + col], p1);
            }
        }
        sh_T[rb + r0][cb + col] = p0;
        sh_T[rb + r1][cb + col] = p1;
        __syncthreads();

        float t0v = 0.0f, t1v = 0.0f;
        if (rb + r0 < mlen && cb + col < mlen) {
            for (int32_t k = 0; k <= r0; ++k) {
                t0v = fmaf(-sh_T[rb + r0][rb + k], sh_T[rb + k][cb + col], t0v);
            }
        }
        if (rb + r1 < mlen && cb + col < mlen) {
            for (int32_t k = 0; k <= r1; ++k) {
                t1v = fmaf(-sh_T[rb + r1][rb + k], sh_T[rb + k][cb + col], t1v);
            }
        }
        __syncthreads();
        sh_T[rb + r0][cb + col] = t0v;
        sh_T[rb + r1][cb + col] = t1v;
        __syncthreads();
    }

    if (mlen > 32) {
        const int32_t r = tid >> 4;
        const int32_t col = tid & 15;
        float s = 0.0f;
        if (32 + r < mlen) {
            for (int32_t k = col; k < 16; ++k) {
                s = fmaf(sh_aux.A[32 + r][k], sh_T[k][col], s);
            }
            for (int32_t k = 0; k < 16; ++k) {
                s = fmaf(sh_aux.A[32 + r][16 + k], sh_T[16 + k][col], s);
            }
        }
        sh_T[32 + r][col] = s;
        __syncthreads();

        float t31 = 0.0f;
        if (32 + r < mlen) {
            for (int32_t k = 0; k <= r; ++k) {
                t31 = fmaf(-sh_T[32 + r][32 + k], sh_T[32 + k][col], t31);
            }
        }
        __syncthreads();
        sh_T[32 + r][col] = t31;
    }
    __syncthreads();

    // 4. sh_aux.A is now dead -> compute ancestor-masked M_qk[N][M] and RHS R[8][M].
    const int32_t dv = dv_base + warp;
    const float4 s0 = nc_v_load_f4_safe(ssm_in + bh * (D_V * D_K) + dv * D_K, lane);

    for (int32_t u = warp; u < num_nodes; u += 8) {
        const uint32_t anc_u = sh_anc[u];
        const float4 qu = make_float4(
            __half2float(sh_Q[u][(lane << 2) + 0]),
            __half2float(sh_Q[u][(lane << 2) + 1]),
            __half2float(sh_Q[u][(lane << 2) + 2]),
            __half2float(sh_Q[u][(lane << 2) + 3]));
        for (int32_t c = 0; c < mlen; ++c) {
            const int32_t uc = sh_tok[c];
            float m_val = 0.0f;
            if (((anc_u >> uc) & 1u) != 0u) {
                const float dot = nc_warp_sum(
                    qu.x * __half2float(sh_K[c][(lane << 2) + 0]) +
                    qu.y * __half2float(sh_K[c][(lane << 2) + 1]) +
                    qu.z * __half2float(sh_K[c][(lane << 2) + 2]) +
                    qu.w * __half2float(sh_K[c][(lane << 2) + 3]));
                m_val = sh_dec[u][uc] * dot;
            }
            if (lane == 0) {
                sh_aux.solve.M[u][c] = m_val;
            }
        }
    }
    __syncthreads();

    // Each warp computes R[warp][r] = beta[r] * (v[r, dv] - exp2(g_cum[u_r]) * <k_r, s0>).
    for (int32_t r = 0; r < mlen; ++r) {
        const float ks = nc_warp_sum(
            s0.x * __half2float(sh_K[r][(lane << 2) + 0]) +
            s0.y * __half2float(sh_K[r][(lane << 2) + 1]) +
            s0.z * __half2float(sh_K[r][(lane << 2) + 2]) +
            s0.w * __half2float(sh_K[r][(lane << 2) + 3]));
        if (lane == 0) {
            const int32_t ur = sh_tok[r];
            sh_aux.solve.R[warp][r] = sh_beta[r] * (__half2float(sh_V[r][warp]) - sh_exp_g[ur] * ks);
        }
    }
    __syncthreads();

    // 5. D[warp][r] = (T @ R)[r] across lanes in parallel (strictly lower-triangular).
    for (int32_t r = lane; r < mlen; r += 32) {
        float d_val = 0.0f;
        for (int32_t c = 0; c <= r; ++c) {
            d_val = fmaf(sh_T[r][c], sh_aux.solve.R[warp][c], d_val);
        }
        sh_aux.solve.D[warp][r] = d_val;
    }
    __syncthreads();

    // 6. Emit out_raw[b, u, h, dv] and optional exact post-node state S_u.
    for (int32_t u = 0; u < num_nodes; ++u) {
        const float e_u = sh_exp_g[u];
        const float o_init = e_u * nc_warp_sum(
            s0.x * __half2float(sh_Q[u][(lane << 2) + 0]) +
            s0.y * __half2float(sh_Q[u][(lane << 2) + 1]) +
            s0.z * __half2float(sh_Q[u][(lane << 2) + 2]) +
            s0.w * __half2float(sh_Q[u][(lane << 2) + 3]));
        if (lane == 0) {
            float o_val = o_init;
            const uint32_t anc_u = sh_anc[u];
            for (int32_t c = 0; c <= u * N_HH + 2 && c < mlen; ++c) {
                if (((anc_u >> sh_tok[c]) & 1u) != 0u) {
                    o_val = fmaf(sh_aux.solve.M[u][c], sh_aux.solve.D[warp][c], o_val);
                }
            }
            const int64_t bth = (static_cast<int64_t>(b) * num_nodes + u) * h_v + h;
            out_raw[bth * D_V + dv] = __float2half_rn(o_val);
        }
        if (out_node_states != nullptr) {
            float4 su = make_float4(s0.x * e_u, s0.y * e_u, s0.z * e_u, s0.w * e_u);
            const uint32_t anc_u = sh_anc[u];
            for (int32_t c = 0; c <= u * N_HH + 2 && c < mlen; ++c) {
                const int32_t uc = sh_tok[c];
                if (((anc_u >> uc) & 1u) != 0u) {
                    const float w = sh_dec[u][uc] * sh_aux.solve.D[warp][c];
                    su.x = fmaf(w, __half2float(sh_K[c][(lane << 2) + 0]), su.x);
                    su.y = fmaf(w, __half2float(sh_K[c][(lane << 2) + 1]), su.y);
                    su.z = fmaf(w, __half2float(sh_K[c][(lane << 2) + 2]), su.z);
                    su.w = fmaf(w, __half2float(sh_K[c][(lane << 2) + 3]), su.w);
                }
            }
            const int64_t st_idx = ((static_cast<int64_t>(b) * num_nodes + u) * h_v + h) * (D_V * D_K) + dv * D_K;
            nc_v_store_f4_safe(out_node_states + st_idx, lane, su);
        }
    }
}

}  // namespace

extern "C" es_status_t es_nc_gdp_step_verify_dpos_batched_f16(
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
    void* const* verify_conv_q_ptrs,
    void* const* verify_conv_k_ptrs,
    void* const* verify_conv_v_ptrs,
    void* const* verify_ssm_ptrs,
    void* out,
    const int32_t* d_slot_ids,
    int32_t batch_size,
    int32_t slot_id_stride,
    int32_t stride,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream) {
    if (!q_in || !k_in || !v_in || !w_beta || !w_decay || !wo_gate ||
        !conv_w_q || !conv_w_k || !conv_w_v || !a_log || !dt_bias || !o_norm ||
        !conv_state_q_ptrs || !conv_state_k_ptrs || !conv_state_v_ptrs || !ssm_state_ptrs ||
        !verify_conv_q_ptrs || !verify_conv_k_ptrs || !verify_conv_v_ptrs || !verify_ssm_ptrs ||
        !out || !d_slot_ids) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || slot_id_stride <= 0 || stride <= 0 || stride > 8 ||
        h_v <= 0 || d_k != 128 || d_v != 64) {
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
            nc_gdp_step_verify_dpos_split_f16_kernel<<<split_grid, block, 0, cu_stream>>>(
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
                verify_conv_q_ptrs,
                verify_conv_k_ptrs,
                verify_conv_v_ptrs,
                verify_ssm_ptrs,
                pool.u_pool, pool.sq_pool, pool.q_next, pool.k_next, pool.done_ctr,
                reinterpret_cast<__half*>(out),
                d_slot_ids,
                slot_id_stride,
                stride,
                h_v);
            return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
        }
    }
    const dim3 grid(static_cast<uint32_t>(h_v), static_cast<uint32_t>(batch_size), 1);
    nc_gdp_step_verify_dpos_batched_f16_kernel<<<grid, block, 0, cu_stream>>>(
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
        verify_conv_q_ptrs,
        verify_conv_k_ptrs,
        verify_conv_v_ptrs,
        verify_ssm_ptrs,
        reinterpret_cast<__half*>(out),
        d_slot_ids,
        slot_id_stride,
        stride,
        h_v);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_nc_gdp_step_verify_dpos_f16(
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
    void* const* verify_conv_q_ptrs,
    void* const* verify_conv_k_ptrs,
    void* const* verify_conv_v_ptrs,
    void* const* verify_ssm_ptrs,
    void* out,
    const int32_t* d_slot_ids,
    int32_t stride,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream) {
    return es_nc_gdp_step_verify_dpos_batched_f16(
        q_in, k_in, v_in, w_beta, w_decay, wo_gate,
        conv_w_q, conv_w_k, conv_w_v, a_log, dt_bias, o_norm,
        conv_state_q_ptrs, conv_state_k_ptrs, conv_state_v_ptrs, ssm_state_ptrs,
        verify_conv_q_ptrs, verify_conv_k_ptrs, verify_conv_v_ptrs, verify_ssm_ptrs,
        out, d_slot_ids, /*batch_size=*/1, /*slot_id_stride=*/1,
        stride, h_v, d_k, d_v, stream);
}

extern "C" es_status_t es_nc_gdp_wy_tree_verify_f16(
    const void* q_norm,
    const void* k_norm,
    const void* v_in,
    const void* beta_in,
    const float* g_step_in,
    const float* ssm_in,
    const int32_t* parent_idx,
    void* out_raw,
    float* out_node_states,
    int32_t batch_size,
    int32_t num_nodes,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    es_stream_t stream) {
    if (!q_norm || !k_norm || !v_in || !beta_in || !g_step_in ||
        !ssm_in || !parent_idx || !out_raw) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || num_nodes <= 0 || num_nodes > 16 ||
        h_v <= 0 || d_k != 128 || d_v != 64) {
        return ES_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<uint32_t>(h_v * 8), static_cast<uint32_t>(batch_size), 1);
    const dim3 block(256, 1, 1);
    nc_gdp_wy_tree_verify_f16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(q_norm),
        reinterpret_cast<const __half*>(k_norm),
        reinterpret_cast<const __half*>(v_in),
        reinterpret_cast<const __half*>(beta_in),
        g_step_in,
        ssm_in,
        parent_idx,
        reinterpret_cast<__half*>(out_raw),
        out_node_states,
        num_nodes,
        h_v);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
