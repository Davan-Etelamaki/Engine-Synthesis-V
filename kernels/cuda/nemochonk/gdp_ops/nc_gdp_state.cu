// Graph-safe batched GDP state commit/zero/copy kernels for NemoChonk.
// Each outer *_ptrs parameter is a device table of n_gdp per-layer device pointer tables:
//   - dst_*_ptrs[gidx] and src_*_ptrs[gidx] are device void* tables indexed by [sid].
//   - verify_*_ptrs[gidx] are device void* tables indexed by [sid * 8 + t_idx] (0 <= t_idx < 8).
// Uses uint4 (16B) vectorized loops with unaligned byte tail guards and misaligned fallbacks; STACK=0 LOCAL=0.
#include "es_kernels/nemochonk.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int32_t NC_GDP_VERIFY_MAX_STRIDE = 8;

__device__ __forceinline__ void nc_gdp_copy_buf(
    void* dst,
    const void* src,
    uint64_t nbytes,
    uint64_t tid,
    uint64_t stride)
{
    if (!dst || !src || nbytes == 0ull || dst == src) {
        return;
    }
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(s)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t nvec = nbytes >> 4;
        uint4* dv = reinterpret_cast<uint4*>(d);
        const uint4* sv = reinterpret_cast<const uint4*>(s);
        for (uint64_t i = tid; i < nvec; i += stride) {
            dv[i] = sv[i];
        }
        const uint64_t tail_start = nvec << 4;
        for (uint64_t b = tail_start + tid; b < nbytes; b += stride) {
            d[b] = s[b];
        }
    } else {
        for (uint64_t b = tid; b < nbytes; b += stride) {
            d[b] = s[b];
        }
    }
}

__device__ __forceinline__ void nc_gdp_zero_buf(
    void* dst,
    uint64_t nbytes,
    uint64_t tid,
    uint64_t stride)
{
    if (!dst || nbytes == 0ull) {
        return;
    }
    uint8_t* d = static_cast<uint8_t*>(dst);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d) & 15u) == 0u);
    if (aligned16) {
        const uint64_t nvec = nbytes >> 4;
        uint4* dv = reinterpret_cast<uint4*>(d);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (uint64_t i = tid; i < nvec; i += stride) {
            dv[i] = z;
        }
        const uint64_t tail_start = nvec << 4;
        for (uint64_t b = tail_start + tid; b < nbytes; b += stride) {
            d[b] = 0u;
        }
    } else {
        for (uint64_t b = tid; b < nbytes; b += stride) {
            d[b] = 0u;
        }
    }
}

__device__ __forceinline__ void* nc_gdp_deref_slot(void* const* outer_ptrs, int32_t gidx, int64_t idx)
{
    void* const* inner = reinterpret_cast<void* const*>(outer_ptrs[gidx]);
    return inner ? inner[idx] : nullptr;
}

__global__ void nc_gdp_copy_slot_kernel(
    int32_t sid,
    int64_t src_idx,
    uint64_t conv_q_bytes,
    uint64_t conv_k_bytes,
    uint64_t conv_v_bytes,
    uint64_t ssm_bytes,
    void* const* __restrict__ dst_conv_q_ptrs,
    void* const* __restrict__ dst_conv_k_ptrs,
    void* const* __restrict__ dst_conv_v_ptrs,
    void* const* __restrict__ dst_ssm_ptrs,
    void* const* __restrict__ src_conv_q_ptrs,
    void* const* __restrict__ src_conv_k_ptrs,
    void* const* __restrict__ src_conv_v_ptrs,
    void* const* __restrict__ src_ssm_ptrs)
{
    const int32_t gidx = static_cast<int32_t>(blockIdx.y);
    const int64_t dst_idx = static_cast<int64_t>(sid);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    nc_gdp_copy_buf(
        nc_gdp_deref_slot(dst_conv_q_ptrs, gidx, dst_idx),
        nc_gdp_deref_slot(src_conv_q_ptrs, gidx, src_idx),
        conv_q_bytes, tid, stride);
    nc_gdp_copy_buf(
        nc_gdp_deref_slot(dst_conv_k_ptrs, gidx, dst_idx),
        nc_gdp_deref_slot(src_conv_k_ptrs, gidx, src_idx),
        conv_k_bytes, tid, stride);
    nc_gdp_copy_buf(
        nc_gdp_deref_slot(dst_conv_v_ptrs, gidx, dst_idx),
        nc_gdp_deref_slot(src_conv_v_ptrs, gidx, src_idx),
        conv_v_bytes, tid, stride);
    nc_gdp_copy_buf(
        nc_gdp_deref_slot(dst_ssm_ptrs, gidx, dst_idx),
        nc_gdp_deref_slot(src_ssm_ptrs, gidx, src_idx),
        ssm_bytes, tid, stride);
}

__global__ void nc_gdp_zero_slot_kernel(
    int32_t sid,
    uint64_t conv_q_bytes,
    uint64_t conv_k_bytes,
    uint64_t conv_v_bytes,
    uint64_t ssm_bytes,
    void* const* __restrict__ dst_conv_q_ptrs,
    void* const* __restrict__ dst_conv_k_ptrs,
    void* const* __restrict__ dst_conv_v_ptrs,
    void* const* __restrict__ dst_ssm_ptrs)
{
    const int32_t gidx = static_cast<int32_t>(blockIdx.y);
    const int64_t dst_idx = static_cast<int64_t>(sid);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    nc_gdp_zero_buf(nc_gdp_deref_slot(dst_conv_q_ptrs, gidx, dst_idx), conv_q_bytes, tid, stride);
    nc_gdp_zero_buf(nc_gdp_deref_slot(dst_conv_k_ptrs, gidx, dst_idx), conv_k_bytes, tid, stride);
    nc_gdp_zero_buf(nc_gdp_deref_slot(dst_conv_v_ptrs, gidx, dst_idx), conv_v_bytes, tid, stride);
    nc_gdp_zero_buf(nc_gdp_deref_slot(dst_ssm_ptrs, gidx, dst_idx), ssm_bytes, tid, stride);
}

static inline uint32_t nc_gdp_state_grid_x(
    int32_t n_gdp,
    uint64_t q_bytes,
    uint64_t k_bytes,
    uint64_t v_bytes,
    uint64_t ssm_bytes)
{
    uint64_t max_b = q_bytes;
    if (k_bytes > max_b) max_b = k_bytes;
    if (v_bytes > max_b) max_b = v_bytes;
    if (ssm_bytes > max_b) max_b = ssm_bytes;
    const uint64_t vec_work = (max_b + 15ull) >> 4;
    const uint64_t div_shift = (n_gdp >= 8) ? 10ull : 8ull;
    const uint64_t div_mask = (1ull << div_shift) - 1ull;
    uint64_t blocks = (vec_work + div_mask) >> div_shift;
    if (blocks == 0ull) blocks = 1ull;
    if (blocks > 256ull) blocks = 256ull;
    return static_cast<uint32_t>(blocks);
}

static inline bool nc_gdp_validate_common(
    int32_t n_gdp,
    int32_t sid,
    uint64_t q_bytes,
    uint64_t k_bytes,
    uint64_t v_bytes,
    uint64_t ssm_bytes,
    void* const* dq,
    void* const* dk,
    void* const* dv,
    void* const* ds)
{
    return (n_gdp > 0 && n_gdp <= 65535 && sid >= 0 &&
            q_bytes > 0ull && k_bytes > 0ull && v_bytes > 0ull && ssm_bytes > 0ull &&
            dq != nullptr && dk != nullptr && dv != nullptr && ds != nullptr);
}

}  // namespace

extern "C" {

es_status_t es_nc_gdp_commit_verify_slot(
    int32_t n_gdp,
    int32_t sid,
    int32_t t_idx,
    uint64_t conv_q_bytes,
    uint64_t conv_k_bytes,
    uint64_t conv_v_bytes,
    uint64_t ssm_bytes,
    void* const* dst_conv_q_ptrs,
    void* const* dst_conv_k_ptrs,
    void* const* dst_conv_v_ptrs,
    void* const* dst_ssm_ptrs,
    void* const* verify_conv_q_ptrs,
    void* const* verify_conv_k_ptrs,
    void* const* verify_conv_v_ptrs,
    void* const* verify_ssm_ptrs,
    es_stream_t stream)
{
    if (!nc_gdp_validate_common(n_gdp, sid, conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes,
                                dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs, dst_ssm_ptrs) ||
        t_idx < 0 || t_idx >= NC_GDP_VERIFY_MAX_STRIDE ||
        !verify_conv_q_ptrs || !verify_conv_k_ptrs || !verify_conv_v_ptrs || !verify_ssm_ptrs) {
        return ES_ERR_INVALID_ARG;
    }
    const uint32_t grid_x = nc_gdp_state_grid_x(n_gdp, conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes);
    const dim3 grid(grid_x, static_cast<uint32_t>(n_gdp));
    const dim3 block(256u);
    const int64_t src_idx = static_cast<int64_t>(sid) * NC_GDP_VERIFY_MAX_STRIDE + t_idx;
    nc_gdp_copy_slot_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        sid, src_idx, conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes,
        dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs, dst_ssm_ptrs,
        verify_conv_q_ptrs, verify_conv_k_ptrs, verify_conv_v_ptrs, verify_ssm_ptrs);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_gdp_zero_slot(
    int32_t n_gdp,
    int32_t sid,
    uint64_t conv_q_bytes,
    uint64_t conv_k_bytes,
    uint64_t conv_v_bytes,
    uint64_t ssm_bytes,
    void* const* dst_conv_q_ptrs,
    void* const* dst_conv_k_ptrs,
    void* const* dst_conv_v_ptrs,
    void* const* dst_ssm_ptrs,
    es_stream_t stream)
{
    if (!nc_gdp_validate_common(n_gdp, sid, conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes,
                                dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs, dst_ssm_ptrs)) {
        return ES_ERR_INVALID_ARG;
    }
    const uint32_t grid_x = nc_gdp_state_grid_x(n_gdp, conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes);
    const dim3 grid(grid_x, static_cast<uint32_t>(n_gdp));
    const dim3 block(256u);
    nc_gdp_zero_slot_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        sid, conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes,
        dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs, dst_ssm_ptrs);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_gdp_copy_slot(
    int32_t n_gdp,
    int32_t sid,
    uint64_t conv_q_bytes,
    uint64_t conv_k_bytes,
    uint64_t conv_v_bytes,
    uint64_t ssm_bytes,
    void* const* dst_conv_q_ptrs,
    void* const* dst_conv_k_ptrs,
    void* const* dst_conv_v_ptrs,
    void* const* dst_ssm_ptrs,
    void* const* src_conv_q_ptrs,
    void* const* src_conv_k_ptrs,
    void* const* src_conv_v_ptrs,
    void* const* src_ssm_ptrs,
    es_stream_t stream)
{
    if (!nc_gdp_validate_common(n_gdp, sid, conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes,
                                dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs, dst_ssm_ptrs) ||
        !src_conv_q_ptrs || !src_conv_k_ptrs || !src_conv_v_ptrs || !src_ssm_ptrs) {
        return ES_ERR_INVALID_ARG;
    }
    const uint32_t grid_x = nc_gdp_state_grid_x(n_gdp, conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes);
    const dim3 grid(grid_x, static_cast<uint32_t>(n_gdp));
    const dim3 block(256u);
    nc_gdp_copy_slot_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        sid, static_cast<int64_t>(sid), conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes,
        dst_conv_q_ptrs, dst_conv_k_ptrs, dst_conv_v_ptrs, dst_ssm_ptrs,
        src_conv_q_ptrs, src_conv_k_ptrs, src_conv_v_ptrs, src_ssm_ptrs);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"

namespace {

constexpr int32_t NC_UNWRITE_MAX_M = 64;
constexpr float NC_UNWRITE_DEFAULT_GAMMA_MIN = 0.00390625f;  // 2^-8

__device__ __forceinline__ float4 nc_uw_load_f4(const float* p, int32_t lane) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return reinterpret_cast<const float4*>(p)[lane];
    }
    const int32_t base = lane << 2;
    return make_float4(p[base], p[base + 1], p[base + 2], p[base + 3]);
}

__device__ __forceinline__ void nc_uw_store_f4(float* p, int32_t lane, float4 v) {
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

// Exact additive rank-3m Unwrite rollback for 3-Householder GDP:
//   S_{t0} = Gamma_m^{-1} * (S_{t0+m} - sum_{i=0}^{m-1} sigma_i * sum_{j=0}^{2} u_{i,j} k_{i,j}^T)
// Uses FP64 product accumulation for Gamma_m and sigma_i. If Gamma_m < gamma_min or any factor
// is non-finite/negative, loudly sets fallback_flags[b*h_v+h] = 1 and restores ckpt_ssm (if given).
// Grid: (h_v * 8, batch_size, 1), Block: 256 (8 warps, 1 V row per warp, 4 state regs/thread).
__global__ __launch_bounds__(256, 4) void nc_gdp_unwrite_rank3m_f32_kernel(
    float* __restrict__ ssm_state,
    const float* __restrict__ u_log,
    const float* __restrict__ k_log,
    const float* __restrict__ gamma_log,
    const float* __restrict__ ckpt_ssm,
    int32_t* __restrict__ fallback_flags,
    int32_t m_steps,
    int32_t h_v,
    float gamma_min) {
    constexpr int32_t D_K = 128;
    constexpr int32_t D_V = 64;
    constexpr int32_t N_HH = 3;
    constexpr int32_t DV_SPLITS = 8;
    constexpr int32_t DV_TILE = 8;

    __shared__ float sh_sigma[NC_UNWRITE_MAX_M];
    __shared__ float sh_inv_gamma;
    __shared__ int32_t sh_fallback;

    const int32_t blk_x = static_cast<int32_t>(blockIdx.x);
    const int32_t h = blk_x / DV_SPLITS;
    const int32_t dv_split = blk_x - h * DV_SPLITS;
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int64_t bh = static_cast<int64_t>(b) * h_v + h;

    if (tid == 0) {
        double prod = 1.0;
        int32_t fb = 0;
        for (int32_t i = m_steps - 1; i >= 0; --i) {
            const int64_t g_idx = (static_cast<int64_t>(b) * m_steps + i) * h_v + h;
            const float gi = gamma_log[g_idx];
            sh_sigma[i] = static_cast<float>(prod);
            if (!isfinite(gi) || gi <= 0.0f || gi > 1.0001f) {
                fb = 1;
            } else {
                prod *= static_cast<double>(gi);
            }
        }
        if (!isfinite(prod) || prod < static_cast<double>(gamma_min)) {
            fb = 1;
        }
        sh_fallback = fb;
        sh_inv_gamma = fb ? 0.0f : static_cast<float>(1.0 / prod);
        if (dv_split == 0) {
            fallback_flags[bh] = fb;
        }
    }
    __syncthreads();

    const int32_t dv = dv_split * DV_TILE + warp;
    const int64_t row_off = bh * (D_V * D_K) + static_cast<int64_t>(dv) * D_K;
    float* s_row = ssm_state + row_off;

    if (sh_fallback) {
        if (ckpt_ssm != nullptr) {
            nc_uw_store_f4(s_row, lane, nc_uw_load_f4(ckpt_ssm + row_off, lane));
        }
        return;
    }

    float4 s = nc_uw_load_f4(s_row, lane);
    const float inv_g = sh_inv_gamma;
    for (int32_t i = 0; i < m_steps; ++i) {
        const float sig = sh_sigma[i];
        const int64_t step_h = (static_cast<int64_t>(b) * m_steps + i) * h_v + h;
        const float* u_step = u_log + step_h * (N_HH * D_V);
        const float* k_step = k_log + step_h * (N_HH * D_K);
        #pragma unroll
        for (int32_t j = 0; j < N_HH; ++j) {
            const float us = -sig * u_step[j * D_V + dv];
            const float4 kv = nc_uw_load_f4(k_step + j * D_K, lane);
            s.x = fmaf(us, kv.x, s.x);
            s.y = fmaf(us, kv.y, s.y);
            s.z = fmaf(us, kv.z, s.z);
            s.w = fmaf(us, kv.w, s.w);
        }
    }
    s.x *= inv_g;
    s.y *= inv_g;
    s.z *= inv_g;
    s.w *= inv_g;
    nc_uw_store_f4(s_row, lane, s);
}

}  // namespace

extern "C" es_status_t es_nc_gdp_unwrite_rank3m_f32(
    float* ssm_state,
    const float* u_log,
    const float* k_log,
    const float* gamma_log,
    const float* ckpt_ssm,
    int32_t* fallback_flags,
    int32_t batch_size,
    int32_t m_steps,
    int32_t h_v,
    int32_t d_k,
    int32_t d_v,
    float gamma_min,
    es_stream_t stream) {
    if (!ssm_state || !u_log || !k_log || !gamma_log || !fallback_flags) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || m_steps <= 0 || m_steps > NC_UNWRITE_MAX_M ||
        h_v <= 0 || d_k != 128 || d_v != 64) {
        return ES_ERR_INVALID_ARG;
    }
    const float eff_gamma_min = (gamma_min > 0.0f) ? gamma_min : NC_UNWRITE_DEFAULT_GAMMA_MIN;
    const dim3 grid(static_cast<uint32_t>(h_v * 8), static_cast<uint32_t>(batch_size), 1);
    const dim3 block(256u, 1u, 1u);
    nc_gdp_unwrite_rank3m_f32_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        ssm_state, u_log, k_log, gamma_log, ckpt_ssm, fallback_flags,
        m_steps, h_v, eff_gamma_min);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
