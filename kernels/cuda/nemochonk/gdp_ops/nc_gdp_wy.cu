// NemoChonk chunkwise WY-form tensor-core GDP prefill (fused stages 1+2, stage 3).
#include "es_kernels/nemochonk.h"
#include "nc_gdp_dsa_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <new>
#include <stdint.h>

namespace {

using es_nc_gdp_dsa::nc_align256;
using es_nc_gdp_dsa::nc_cp_async16;
using es_nc_gdp_dsa::nc_cp_async_commit;
using es_nc_gdp_dsa::nc_cp_async_wait_all;
using es_nc_gdp_dsa::nc_ldmatrix_x2;
using es_nc_gdp_dsa::nc_ldmatrix_x2_trans;
using es_nc_gdp_dsa::nc_ldmatrix_x4;
using es_nc_gdp_dsa::nc_ldmatrix_x4_trans;
using es_nc_gdp_dsa::nc_mma_m16n8k16_f32_f16;
using es_nc_gdp_dsa::nc_sigmoid;
using es_nc_gdp_dsa::nc_silu;
using es_nc_gdp_dsa::nc_smem_u32addr;
using es_nc_gdp_dsa::nc_softplus;
using es_nc_gdp_dsa::nc_swiz128_col;
using es_nc_gdp_dsa::nc_warp_sum;

// Chunkwise WY-form tensor-core GDP prefill:
// C = 16 tokens -> M = 3*C = 48 steps, D_K = 128, D_V = 64.
constexpr int32_t NC_WY_C = 16;
constexpr int32_t NC_WY_M = 48;  // 3 * 16
constexpr int32_t NC_WY_DK = 128;
constexpr int32_t NC_WY_DV = 64;
constexpr int32_t NC_WY_VTILE = 8;
constexpr int32_t NC_WY_DV_SPLITS = NC_WY_DV / NC_WY_VTILE;  // 8 CTAs per head
constexpr float NC_LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ float nc_exp2_clamped(float log_val) {
    return isfinite(log_val) ? exp2f(fminf(log_val, 0.0f) * NC_LOG2E)
                             : ((log_val < 0.0f) ? 0.0f : 1.0f);
}

__device__ __forceinline__ void nc_pow2_scale_from_amax(
    float amax, float& scale_out, float& inv_scale_out) {
    if (amax <= 0.0f) {
        scale_out = 1.0f;
        inv_scale_out = 0.0f;
        return;
    }
    uint32_t e_raw = (__float_as_uint(amax) >> 23) & 0xFFu;
    if (e_raw < 1u) e_raw = 1u;
    if (e_raw > 253u) e_raw = 253u;
    scale_out = __uint_as_float(e_raw << 23);
    inv_scale_out = __uint_as_float((254u - e_raw) << 23);
}

__device__ __forceinline__ void nc_ozaki_split_f16x2(
    float x0, float x1, __half2& hi_out, __half2& lo_out) {
    hi_out = __floats2half2_rn(x0, x1);
    const float2 r = __half22float2(hi_out);
    lo_out = __floats2half2_rn(x0 - r.x, x1 - r.y);
}

__device__ __forceinline__ void nc_mma2_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t bh0, uint32_t bh1,
    uint32_t bl0, uint32_t bl1) {
    nc_mma_m16n8k16_f32_f16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1, d0, d1, d2, d3);
    nc_mma_m16n8k16_f32_f16(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1, d0, d1, d2, d3);
}

__device__ __forceinline__ float nc_safe_exp_diff_anchored(float a, float b, float anchor) {
    const float aa = isfinite(anchor) ? (a - anchor) : a;
    const float bb = isfinite(anchor) ? (b - anchor) : b;
    const float d = aa - bb;
    if (isnan(d)) {
        return 0.0f;
    }
    return isfinite(d) ? exp2f(fminf(d, 0.0f) * NC_LOG2E) : ((d < 0.0f) ? 0.0f : 1.0f);
}

inline bool nc_checked_mul(size_t a, size_t b, size_t* out) {
    if (b != 0u && a > SIZE_MAX / b) {
        return false;
    }
    *out = a * b;
    return true;
}

inline bool nc_checked_align256(size_t n, size_t* out) {
    if (n > SIZE_MAX - 255u) {
        return false;
    }
    *out = nc_align256(n);
    return true;
}

inline bool nc_checked_add(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

struct NcGdpWyScratch {
    std::mutex mu;
    void* ptr = nullptr;
    size_t cap = 0;
    bool pinned_by_graph = false;
    struct RetiredNode {
        void* ptr;
        RetiredNode* next;
    };
    RetiredNode* retired = nullptr;
};

NcGdpWyScratch& nc_gdp_wy_scratch(int dev_id, int pool_id) {
    static NcGdpWyScratch s_devs[3][16];
    return s_devs[pool_id][dev_id];
}

void* nc_gdp_ensure_wy_scratch_ex(
    size_t need_bytes, int pool_id, bool zero_init, cudaStream_t cu_stream) {
    if (need_bytes == 0u || pool_id < 0 || pool_id >= 3) {
        return nullptr;
    }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) {
        (void)cudaGetLastError();
        return nullptr;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(cu_stream, &cap_status);
    if (cap_err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    const bool capturing = (cap_err != cudaSuccess || cap_status != cudaStreamCaptureStatusNone);
    NcGdpWyScratch& s = nc_gdp_wy_scratch(dev_id, pool_id);
    std::unique_lock<std::mutex> lock(s.mu);
    if (s.cap < need_bytes || s.ptr == nullptr) {
        if (capturing) {
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (zero_init) {
            if (cudaMemsetAsync(p, 0, need_bytes, cu_stream) != cudaSuccess) {
                lock.unlock();
                (void)cudaGetLastError();
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
                    cap_st == cudaStreamCaptureStatusNone &&
                    cudaStreamSynchronize(cu_stream) == cudaSuccess) {
                    (void)cudaFree(p);
                }
                (void)cudaGetLastError();
                return nullptr;
            }
        }
        if (s.ptr != nullptr) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(p);
                return nullptr;
            }
            if (s.pinned_by_graph) {
                // Keep graph-captured scratch pointers alive permanently.
                auto* node = new (std::nothrow) NcGdpWyScratch::RetiredNode{s.ptr, s.retired};
                if (node == nullptr) {
                    (void)cudaFree(p);
                    return nullptr;
                }
                s.retired = node;
            } else {
                if (cudaFree(s.ptr) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
            s.pinned_by_graph = false;
        }
        s.ptr = p;
        s.cap = need_bytes;
    }
    if (capturing) {
        s.pinned_by_graph = true;
    }
    return s.ptr;
}

void* nc_gdp_ensure_wy_scratch(size_t need_bytes, bool is_dpos, cudaStream_t cu_stream) {
    return nc_gdp_ensure_wy_scratch_ex(need_bytes, is_dpos ? 1 : 0, false, cu_stream);
}

// Per-head-batch DV_SPLITS=8 reduction/staging pool slot (stride up to 8):
//   u_pool:   [slots][8][64] floats   (2048 B/slot)
//   sq_pool:  [slots][8][8]  floats   ( 256 B/slot)
//   q_next:   [slots][384]   halves   ( 768 B/slot)
//   k_next:   [slots][1152]  halves   (2304 B/slot)
//   done_ctr: [slots]        uint32_t (   4 B/slot, rounded to 256 B)
static inline bool nc_gdp_dv_pool_bytes(int32_t slots, size_t* out_bytes, size_t* off_u,
                                        size_t* off_sq, size_t* off_qn, size_t* off_kn,
                                        size_t* off_ctr) {
    if (slots <= 0) {
        return false;
    }
    const size_t n = static_cast<size_t>(slots);
    size_t u_b = 0, sq_b = 0, qn_b = 0, kn_b = 0, c_b = 0;
    size_t u_a = 0, sq_a = 0, qn_a = 0, kn_a = 0, c_a = 0;
    size_t tot = 0;
    if (!nc_checked_mul(n, 8u * 64u * sizeof(float), &u_b) ||
        !nc_checked_mul(n, 8u * 8u * sizeof(float), &sq_b) ||
        !nc_checked_mul(n, 128u * 3u * sizeof(__half), &qn_b) ||
        !nc_checked_mul(n, 3u * 128u * 3u * sizeof(__half), &kn_b) ||
        !nc_checked_mul(n, sizeof(uint32_t), &c_b) ||
        !nc_checked_align256(u_b, &u_a) ||
        !nc_checked_align256(sq_b, &sq_a) ||
        !nc_checked_align256(qn_b, &qn_a) ||
        !nc_checked_align256(kn_b, &kn_a) ||
        !nc_checked_align256(c_b, &c_a)) {
        return false;
    }
    *off_u = 0u;
    if (!nc_checked_add(tot, u_a, &tot)) return false;
    *off_sq = tot;
    if (!nc_checked_add(tot, sq_a, &tot)) return false;
    *off_qn = tot;
    if (!nc_checked_add(tot, qn_a, &tot)) return false;
    *off_kn = tot;
    if (!nc_checked_add(tot, kn_a, &tot)) return false;
    *off_ctr = tot;
    if (!nc_checked_add(tot, c_a, &tot)) return false;
    *out_bytes = tot;
    return true;
}

static inline bool nc_gdp_wy_bytes(
    int32_t batch_size, int32_t seq_len, int32_t h_v,
    size_t* q_bytes, size_t* k_bytes, size_t* u_bytes,
    size_t* m_bytes, size_t* g_bytes, size_t* total_bytes) {
    if (batch_size <= 0 || h_v <= 0 || seq_len <= 0) {
        return false;
    }
    const int32_t num_chunks = (seq_len - 1) / NC_WY_C + 1;
    size_t bh_total = 0u, bh_seq = 0u, bh_chunks = 0u;
    size_t q_raw = 0u, k_raw = 0u, u_raw = 0u, m_raw = 0u, g_raw = 0u;
    if (!nc_checked_mul(static_cast<size_t>(batch_size), static_cast<size_t>(h_v), &bh_total) ||
        !nc_checked_mul(bh_total, static_cast<size_t>(seq_len), &bh_seq) ||
        !nc_checked_mul(bh_total, static_cast<size_t>(num_chunks), &bh_chunks) ||
        !nc_checked_mul(bh_seq, static_cast<size_t>(NC_WY_DK) * sizeof(__half), &q_raw) ||
        !nc_checked_mul(bh_seq, static_cast<size_t>(3u * NC_WY_DK) * sizeof(__half), &k_raw) ||
        !nc_checked_mul(bh_seq, static_cast<size_t>(3u * NC_WY_DV) * sizeof(__half), &u_raw) ||
        !nc_checked_mul(bh_chunks, static_cast<size_t>(NC_WY_C * NC_WY_M) * sizeof(__half), &m_raw) ||
        !nc_checked_mul(bh_seq, sizeof(float), &g_raw) ||
        !nc_checked_align256(q_raw, q_bytes) ||
        !nc_checked_align256(k_raw, k_bytes) ||
        !nc_checked_align256(u_raw, u_bytes) ||
        !nc_checked_align256(m_raw, m_bytes) ||
        !nc_checked_align256(g_raw, g_bytes)) {
        return false;
    }
    size_t tot = 0u;
    if (!nc_checked_add(tot, *q_bytes, &tot) ||
        !nc_checked_add(tot, *k_bytes, &tot) ||
        !nc_checked_add(tot, *k_bytes, &tot) ||  // w_bytes == k_bytes
        !nc_checked_add(tot, *u_bytes, &tot) ||
        !nc_checked_add(tot, *m_bytes, &tot) ||
        !nc_checked_add(tot, *g_bytes, &tot)) {
        return false;
    }
    *total_bytes = tot;
    return true;
}

// Fused Stage 1+2:
//   - Causal conv1d(k=4) + SiLU + L2-norm + beta + chunk-local G_tok directly in smem.
//   - Strictly lower-triangular A = beta * exp(G_m - G_r) * (K_c @ K_c^T).
//   - Block-parallel FP32 triangular inversion T = (I + A)^{-1} across 3x 16x16 blocks.
//   - M_qk = exp(G_tok[u] - G[r]) * (Q_c @ K_c^T).
//   - Direct emission of k_tilde = exp(g_last - G[r]) * K_norm alongside W_c and U_c.
// Grid: (num_chunks, h_v, batch_size), Block: 256 (8 warps), static smem: 43,952 B (42.92 KiB).
__global__ __launch_bounds__(256, 2) void nc_gdp_wy_stage12_prep_factor_kernel(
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
    const __half* __restrict__ conv_state_q,
    const __half* __restrict__ conv_state_k,
    const __half* __restrict__ conv_state_v,
    __half* __restrict__ q_norm,
    __half* __restrict__ k_tilde,
    __half* __restrict__ w_wy,
    __half* __restrict__ u_wy,
    __half* __restrict__ m_qk,
    float* __restrict__ g_tok,
    int32_t seq_len,
    int32_t num_chunks,
    int32_t h_v) {
    constexpr int32_t D_K = NC_WY_DK;
    constexpr int32_t D_V = NC_WY_DV;
    constexpr int32_t N_HH = 3;
    constexpr int32_t CONV_K = 4;
    constexpr int32_t CONV_S = 3;
    constexpr int32_t M_STRIDE_F = 52;
    constexpr int32_t TH_STRIDE_H = 56;
    constexpr float Q_SCALE = 0.08838834764831845f;

    alignas(16) __shared__ __half sh_K[NC_WY_M][NC_WY_DK];      // 12,288 B
    alignas(16) __shared__ union {                              // 19,968 B
        struct {
            float T[NC_WY_M][M_STRIDE_F];                       //  9,984 B
            union {
                float A[NC_WY_M][M_STRIDE_F];                   //  9,984 B
                __half Th[NC_WY_M][TH_STRIDE_H];                //  5,376 B
            } aux;
        } mat;
        struct {
            __half q[NC_WY_C][NC_WY_DK];                        //  4,096 B
            __half k[NC_WY_C][N_HH * NC_WY_DK];                 // 12,288 B
        } raw;
    } sh_work;
    alignas(16) __shared__ __half sh_Q[NC_WY_C][NC_WY_DK];      //  4,096 B
    alignas(16) __shared__ __half sh_V[NC_WY_M][NC_WY_DV];      //  6,144 B
    alignas(16) __shared__ float sh_dec_mat[NC_WY_C][NC_WY_C];  //  1,024 B
    __shared__ float sh_g_tok[NC_WY_C];                         //     64 B
    __shared__ float sh_k_dec[NC_WY_C];                         //     64 B
    __shared__ float sh_exp_g[NC_WY_C];                         //     64 B
    __shared__ float sh_beta[NC_WY_M];                          //    192 B
    __shared__ uint8_t sh_tok_of_m[NC_WY_M];                    //     48 B

    const int32_t c = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t b = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t group_id = lane >> 2;
    const int32_t t_in_grp = lane & 3;

    const int32_t t0 = c * NC_WY_C;
    const int32_t clen = (t0 + NC_WY_C <= seq_len) ? NC_WY_C : (seq_len - t0);
    const int32_t mlen = clen * N_HH;
    const int64_t bh = static_cast<int64_t>(b) * h_v + h;
    const int64_t m_base = bh * (static_cast<int64_t>(seq_len) * N_HH) + t0 * N_HH;

    const int64_t q_row_stride = static_cast<int64_t>(h_v) * D_K;
    const int64_t k_row_stride = static_cast<int64_t>(h_v) * (N_HH * D_K);
    const int64_t v_row_stride = static_cast<int64_t>(h_v) * (N_HH * D_V);
    const int64_t seq_base = static_cast<int64_t>(b) * seq_len;
    const __half* q_tok_base = q_in + (seq_base + t0) * q_row_stride + static_cast<int64_t>(h) * D_K;
    const __half* k_tok_base = k_in + (seq_base + t0) * k_row_stride + static_cast<int64_t>(h) * (N_HH * D_K);
    const __half* v_tok_base = v_in + (seq_base + t0) * v_row_stride + static_cast<int64_t>(h) * (N_HH * D_V);

    // 1a. Bulk cp.async16 staging of raw chunk inputs into dead sh_work.raw and sh_V.
    {
        const int32_t qu = tid >> 4;
        const int32_t qc = (tid & 15) << 3;
        if (qu < clen) {
            nc_cp_async16(&sh_work.raw.q[qu][qc], q_tok_base + static_cast<int64_t>(qu) * q_row_stride + qc);
        }
        #pragma unroll
        for (int32_t idx = tid; idx < NC_WY_C * (N_HH * D_K / 8); idx += 256) {
            const int32_t ku = idx / 48;
            const int32_t kc = (idx - ku * 48) << 3;
            if (ku < clen) {
                nc_cp_async16(&sh_work.raw.k[ku][kc], k_tok_base + static_cast<int64_t>(ku) * k_row_stride + kc);
            }
        }
        for (int32_t idx = tid; idx < NC_WY_M * (D_V / 8); idx += 256) {
            const int32_t r = idx >> 3;
            const int32_t vu = r / N_HH;
            const int32_t vj = r - vu * N_HH;
            const int32_t vc = (idx & 7) << 3;
            if (vu < clen) {
                nc_cp_async16(&sh_V[r][vc],
                    v_tok_base + static_cast<int64_t>(vu) * v_row_stride + vj * D_V + vc);
            }
        }
        nc_cp_async_commit();
    }

    // Load conv weights & history + compute beta/g_tok while cp.async is in flight.
    float cw0[4], cw1[4], cw2[4], cw3[4];
    float ch0[4], ch1[4], ch2[4];
    if (warp == 0) {
        const __half* cs_q = conv_state_q + bh * (D_K * CONV_S);
        const __half* cw_q = conv_w_q + static_cast<int64_t>(h) * (D_K * CONV_K);
        const __half* qh3 = q_tok_base - 3 * q_row_stride;
        const __half* qh2 = q_tok_base - 2 * q_row_stride;
        const __half* qh1 = q_tok_base - 1 * q_row_stride;
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t d = lane + i * 32;
            const uint2 wp = *reinterpret_cast<const uint2*>(cw_q + d * CONV_K);
            const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wp.x));
            const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wp.y));
            cw0[i] = wf0.x;
            cw1[i] = wf0.y;
            cw2[i] = wf1.x;
            cw3[i] = wf1.y;
            const __half* cs = cs_q + d * CONV_S;
            ch0[i] = __half2float((t0 < 3) ? cs[CONV_S + t0 - 3] : qh3[d]);
            ch1[i] = __half2float((t0 < 2) ? cs[CONV_S + t0 - 2] : qh2[d]);
            ch2[i] = __half2float((t0 < 1) ? cs[CONV_S + t0 - 1] : qh1[d]);
        }
    } else if (warp <= 3) {
        const int32_t j = warp - 1;
        const __half* cs_k = conv_state_k + bh * (N_HH * D_K * CONV_S) + j * (D_K * CONV_S);
        const __half* cw_k = conv_w_k + static_cast<int64_t>(h) * (N_HH * D_K * CONV_K) + j * (D_K * CONV_K);
        const __half* kh3 = k_tok_base - 3 * k_row_stride + j * D_K;
        const __half* kh2 = k_tok_base - 2 * k_row_stride + j * D_K;
        const __half* kh1 = k_tok_base - 1 * k_row_stride + j * D_K;
        #pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t d = lane + i * 32;
            const uint2 wp = *reinterpret_cast<const uint2*>(cw_k + d * CONV_K);
            const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wp.x));
            const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wp.y));
            cw0[i] = wf0.x;
            cw1[i] = wf0.y;
            cw2[i] = wf1.x;
            cw3[i] = wf1.y;
            const __half* cs = cs_k + d * CONV_S;
            ch0[i] = __half2float((t0 < 3) ? cs[CONV_S + t0 - 3] : kh3[d]);
            ch1[i] = __half2float((t0 < 2) ? cs[CONV_S + t0 - 2] : kh2[d]);
            ch2[i] = __half2float((t0 < 1) ? cs[CONV_S + t0 - 1] : kh1[d]);
        }
    } else if (warp <= 6) {
        const int32_t j = warp - 4;
        const __half* cs_v = conv_state_v + bh * (N_HH * D_V * CONV_S) + j * (D_V * CONV_S);
        const __half* cw_v = conv_w_v + static_cast<int64_t>(h) * (N_HH * D_V * CONV_K) + j * (D_V * CONV_K);
        const __half* vh3 = v_tok_base - 3 * v_row_stride + j * D_V;
        const __half* vh2 = v_tok_base - 2 * v_row_stride + j * D_V;
        const __half* vh1 = v_tok_base - 1 * v_row_stride + j * D_V;
        #pragma unroll
        for (int32_t i = 0; i < 2; ++i) {
            const int32_t d = lane + i * 32;
            const uint2 wp = *reinterpret_cast<const uint2*>(cw_v + d * CONV_K);
            const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wp.x));
            const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wp.y));
            cw0[i] = wf0.x;
            cw1[i] = wf0.y;
            cw2[i] = wf1.x;
            cw3[i] = wf1.y;
            const __half* cs = cs_v + d * CONV_S;
            ch0[i] = __half2float((t0 < 3) ? cs[CONV_S + t0 - 3] : vh3[d]);
            ch1[i] = __half2float((t0 < 2) ? cs[CONV_S + t0 - 2] : vh2[d]);
            ch2[i] = __half2float((t0 < 1) ? cs[CONV_S + t0 - 1] : vh1[d]);
        }
    } else {
        float g_val = 0.0f;
        if (lane < clen) {
            const float a_exp = exp2f(a_log[h] * NC_LOG2E);
            const float dt_b = dt_bias[h];
            const int64_t bth = (seq_base + (t0 + lane)) * h_v + h;
            g_val = -a_exp * nc_softplus(__half2float(w_decay[bth]) + dt_b);
            sh_beta[lane * N_HH + 0] = nc_sigmoid(__half2float(w_beta[bth * N_HH + 0]));
            sh_beta[lane * N_HH + 1] = nc_sigmoid(__half2float(w_beta[bth * N_HH + 1]));
            sh_beta[lane * N_HH + 2] = nc_sigmoid(__half2float(w_beta[bth * N_HH + 2]));
        } else if (lane < NC_WY_C) {
            sh_beta[lane * N_HH + 0] = 0.0f;
            sh_beta[lane * N_HH + 1] = 0.0f;
            sh_beta[lane * N_HH + 2] = 0.0f;
        }
        #pragma unroll
        for (int32_t off = 1; off < NC_WY_C; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, g_val, off);
            if (lane >= off && lane < NC_WY_C) {
                g_val += prev;
            }
        }
        if (lane < clen) {
            sh_g_tok[lane] = g_val;
            g_tok[bh * seq_len + (t0 + lane)] = g_val;
        } else if (lane < NC_WY_C) {
            sh_g_tok[lane] = 0.0f;
        }
    }

    nc_cp_async_wait_all();
    __syncthreads();

    // 1b. Causal conv1d(k=4) + SiLU + L2-norm strictly from shared memory.
    if (warp == 0) {
        __half* q_dst_base = q_norm + (bh * seq_len + t0) * D_K;
        for (int32_t u = 0; u < clen; ++u) {
            const __half* q_src = sh_work.raw.q[u];
            float qv[4];
            float sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = lane + i * 32;
                const float x = __half2float(q_src[d]);
                const float y = ch0[i] * cw0[i] + ch1[i] * cw1[i] + ch2[i] * cw2[i] + x * cw3[i];
                ch0[i] = ch1[i];
                ch1[i] = ch2[i];
                ch2[i] = x;
                qv[i] = nc_silu(y);
                sq += qv[i] * qv[i];
            }
            const float inv_n = rsqrtf(nc_warp_sum(sq) + 1e-6f) * Q_SCALE;
            __half* q_dst = q_dst_base + static_cast<int64_t>(u) * D_K;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = lane + i * 32;
                const __half qh = __float2half_rn(qv[i] * inv_n);
                q_dst[d] = qh;
                sh_Q[u][nc_swiz128_col(u, d)] = qh;
            }
        }
        for (int32_t u = clen; u < NC_WY_C; ++u) {
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                sh_Q[u][nc_swiz128_col(u, lane + i * 32)] = __float2half_rn(0.0f);
            }
        }
    } else if (warp <= 3) {
        const int32_t j = warp - 1;
        for (int32_t u = 0; u < clen; ++u) {
            const __half* k_src = sh_work.raw.k[u] + j * D_K;
            float kv[4];
            float sq = 0.0f;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = lane + i * 32;
                const float x = __half2float(k_src[d]);
                const float y = ch0[i] * cw0[i] + ch1[i] * cw1[i] + ch2[i] * cw2[i] + x * cw3[i];
                ch0[i] = ch1[i];
                ch1[i] = ch2[i];
                ch2[i] = x;
                kv[i] = nc_silu(y);
                sq += kv[i] * kv[i];
            }
            const float inv_n = rsqrtf(nc_warp_sum(sq) + 1e-6f);
            const int32_t r = u * N_HH + j;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t d = lane + i * 32;
                sh_K[r][nc_swiz128_col(r, d)] = __float2half_rn(kv[i] * inv_n);
            }
        }
        for (int32_t u = clen; u < NC_WY_C; ++u) {
            const int32_t r = u * N_HH + j;
            #pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                sh_K[r][nc_swiz128_col(r, lane + i * 32)] = __float2half_rn(0.0f);
            }
        }
    } else if (warp <= 6) {
        const int32_t j = warp - 4;
        for (int32_t u = 0; u < clen; ++u) {
            const int32_t r = u * N_HH + j;
            const float x0 = __half2float(sh_V[r][lane]);
            const float x1 = __half2float(sh_V[r][lane + 32]);
            __syncwarp();
            const float y0 = ch0[0] * cw0[0] + ch1[0] * cw1[0] + ch2[0] * cw2[0] + x0 * cw3[0];
            const float y1 = ch0[1] * cw0[1] + ch1[1] * cw1[1] + ch2[1] * cw2[1] + x1 * cw3[1];
            ch0[0] = ch1[0];
            ch1[0] = ch2[0];
            ch2[0] = x0;
            ch0[1] = ch1[1];
            ch1[1] = ch2[1];
            ch2[1] = x1;
            sh_V[r][nc_swiz128_col(r, lane)] = __float2half_rn(nc_silu(y0));
            sh_V[r][nc_swiz128_col(r, lane + 32)] = __float2half_rn(nc_silu(y1));
        }
        for (int32_t u = clen; u < NC_WY_C; ++u) {
            const int32_t r = u * N_HH + j;
            sh_V[r][nc_swiz128_col(r, lane)] = __float2half_rn(0.0f);
            sh_V[r][nc_swiz128_col(r, lane + 32)] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    // Anchor-shifted exp2f decay matrix, per-token factors, row->token map, and T = I_48.
    const float g_anchor = sh_g_tok[0];
    {
        const int32_t r = tid >> 4;
        const int32_t col = tid & 15;
        sh_dec_mat[r][col] = (r < clen && col < clen)
            ? nc_safe_exp_diff_anchored(sh_g_tok[r], sh_g_tok[col], g_anchor)
            : 0.0f;
    }
    if (tid < NC_WY_C) {
        const float g_last = sh_g_tok[clen - 1];
        sh_k_dec[tid] = (tid < clen)
            ? nc_safe_exp_diff_anchored(g_last, sh_g_tok[tid], g_anchor)
            : 0.0f;
        sh_exp_g[tid] = (tid < clen) ? nc_exp2_clamped(sh_g_tok[tid]) : 0.0f;
    }
    if (tid < NC_WY_M) {
        sh_tok_of_m[tid] = static_cast<uint8_t>(tid / N_HH);
    }
    for (int32_t idx = tid; idx < NC_WY_M * NC_WY_M; idx += 256) {
        const int32_t r = idx / NC_WY_M;
        const int32_t col = idx - r * NC_WY_M;
        sh_work.mat.T[r][col] = (r == col) ? 1.0f : 0.0f;
        if (col >= r) {
            sh_work.mat.aux.A[r][col] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Compute strictly lower-triangular A[48, 48] = beta_m * exp2((G_m - G_r)*log2e) * (K_c @ K_c^T).
    {
        const int32_t a_row_off = lane & 15;
        const int32_t a_col_off = (lane >> 4) * 8;
        const int32_t b_row_off = lane & 7;
        const int32_t b_col_off = ((lane >> 3) & 1) * 8;
        for (int32_t tile = warp; tile < 18; tile += 8) {
            const int32_t mt = tile / 6;
            const int32_t nt = tile - mt * 6;
            const int32_t m_tile = mt * 16;
            const int32_t n_tile = nt * 8;
            if (n_tile >= m_tile + 16) {
                continue;
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int32_t ar = m_tile + a_row_off;
            const int32_t br = n_tile + b_row_off;
            #pragma unroll
            for (int32_t ks = 0; ks < NC_WY_DK; ks += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                nc_ldmatrix_x4(a0, a1, a2, a3,
                    nc_smem_u32addr(&sh_K[ar][nc_swiz128_col(ar, ks + a_col_off)]));
                nc_ldmatrix_x2(b0, b1,
                    nc_smem_u32addr(&sh_K[br][nc_swiz128_col(br, ks + b_col_off)]));
                nc_mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            }
            const int32_t r0 = m_tile + group_id;
            const int32_t r1 = r0 + 8;
            const int32_t c0 = n_tile + (t_in_grp << 1);
            const int32_t c1 = c0 + 1;
            const int32_t ur0 = sh_tok_of_m[r0];
            const int32_t ur1 = sh_tok_of_m[r1];
            const int32_t uc0 = sh_tok_of_m[c0];
            const int32_t uc1 = sh_tok_of_m[c1];
            const float bm0 = sh_beta[r0];
            const float bm1 = sh_beta[r1];
            sh_work.mat.aux.A[r0][c0] = (r0 < mlen && c0 < r0) ? (bm0 * sh_dec_mat[ur0][uc0] * d0) : 0.0f;
            sh_work.mat.aux.A[r0][c1] = (r0 < mlen && c1 < r0) ? (bm0 * sh_dec_mat[ur0][uc1] * d1) : 0.0f;
            sh_work.mat.aux.A[r1][c0] = (r1 < mlen && c0 < r1) ? (bm1 * sh_dec_mat[ur1][uc0] * d2) : 0.0f;
            sh_work.mat.aux.A[r1][c1] = (r1 < mlen && c1 < r1) ? (bm1 * sh_dec_mat[ur1][uc1] * d3) : 0.0f;
        }
    }
    __syncthreads();

    // 3a. Invert the three 16x16 diagonal blocks of T = (I + A)^{-1} in parallel.
    if (warp < 3) {
        const int32_t base = warp * 16;
        const int32_t blk_len = (base < mlen) ? ((mlen - base < 16) ? (mlen - base) : 16) : 0;
        for (int32_t i = 1; i < blk_len; ++i) {
            if (lane < i) {
                float sum = -sh_work.mat.aux.A[base + i][base + lane];
                for (int32_t k = lane + 1; k < i; ++k) {
                    sum = fmaf(-sh_work.mat.aux.A[base + i][base + k], sh_work.mat.T[base + k][base + lane], sum);
                }
                sh_work.mat.T[base + i][base + lane] = sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // 3b. Off-diagonal blocks T_21 (warps 0..3) and T_32 (warps 4..7) in parallel.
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
                p0 = fmaf(sh_work.mat.aux.A[rb + r0][cb + k], sh_work.mat.T[cb + k][cb + col], p0);
            }
        }
        if (rb + r1 < mlen && cb + col < mlen) {
            for (int32_t k = col; k < 16; ++k) {
                p1 = fmaf(sh_work.mat.aux.A[rb + r1][cb + k], sh_work.mat.T[cb + k][cb + col], p1);
            }
        }
        sh_work.mat.T[rb + r0][cb + col] = p0;
        sh_work.mat.T[rb + r1][cb + col] = p1;
        __syncthreads();

        float t0v = 0.0f, t1v = 0.0f;
        if (rb + r0 < mlen && cb + col < mlen) {
            for (int32_t k = 0; k <= r0; ++k) {
                t0v = fmaf(-sh_work.mat.T[rb + r0][rb + k], sh_work.mat.T[rb + k][cb + col], t0v);
            }
        }
        if (rb + r1 < mlen && cb + col < mlen) {
            for (int32_t k = 0; k <= r1; ++k) {
                t1v = fmaf(-sh_work.mat.T[rb + r1][rb + k], sh_work.mat.T[rb + k][cb + col], t1v);
            }
        }
        __syncthreads();
        sh_work.mat.T[rb + r0][cb + col] = t0v;
        sh_work.mat.T[rb + r1][cb + col] = t1v;
        __syncthreads();
    }

    // 3c. Bottom-left block T_31 = -T_33 @ (A_31 @ T_11 + A_32 @ T_21).
    if (mlen > 32) {
        const int32_t r = tid >> 4;
        const int32_t col = tid & 15;
        float s = 0.0f;
        if (32 + r < mlen) {
            for (int32_t k = col; k < 16; ++k) {
                s = fmaf(sh_work.mat.aux.A[32 + r][k], sh_work.mat.T[k][col], s);
            }
            for (int32_t k = 0; k < 16; ++k) {
                s = fmaf(sh_work.mat.aux.A[32 + r][16 + k], sh_work.mat.T[16 + k][col], s);
            }
        }
        sh_work.mat.T[32 + r][col] = s;
        __syncthreads();

        float t31 = 0.0f;
        if (32 + r < mlen) {
            for (int32_t k = 0; k <= r; ++k) {
                t31 = fmaf(-sh_work.mat.T[32 + r][32 + k], sh_work.mat.T[32 + k][col], t31);
            }
        }
        __syncthreads();
        sh_work.mat.T[32 + r][col] = t31;
    }
    __syncthreads();

    // 4. Compute M_qk[16, 48] = exp2((G_tok[u] - G[r])*log2e) * (Q_c @ K_c^T).
    if (warp < 6) {
        const int32_t a_row_off = lane & 15;
        const int32_t a_col_off = (lane >> 4) * 8;
        const int32_t b_row_off = lane & 7;
        const int32_t b_col_off = ((lane >> 3) & 1) * 8;
        __half* m_dst = m_qk + (bh * num_chunks + c) * (NC_WY_C * NC_WY_M);
        const int32_t n_tile = warp * 8;
        const int32_t br = n_tile + b_row_off;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int32_t ks = 0; ks < NC_WY_DK; ks += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            nc_ldmatrix_x4(a0, a1, a2, a3,
                nc_smem_u32addr(&sh_Q[a_row_off][nc_swiz128_col(a_row_off, ks + a_col_off)]));
            nc_ldmatrix_x2(b0, b1,
                nc_smem_u32addr(&sh_K[br][nc_swiz128_col(br, ks + b_col_off)]));
            nc_mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        const int32_t u0 = group_id;
        const int32_t u1 = u0 + 8;
        const int32_t c0 = n_tile + (t_in_grp << 1);
        const int32_t c1 = c0 + 1;
        const int32_t uc0 = sh_tok_of_m[c0];
        const int32_t uc1 = sh_tok_of_m[c1];
        const float v00 = (u0 < clen && c0 <= u0 * N_HH + 2) ? (sh_dec_mat[u0][uc0] * d0) : 0.0f;
        const float v01 = (u0 < clen && c1 <= u0 * N_HH + 2) ? (sh_dec_mat[u0][uc1] * d1) : 0.0f;
        const float v10 = (u1 < clen && c0 <= u1 * N_HH + 2) ? (sh_dec_mat[u1][uc0] * d2) : 0.0f;
        const float v11 = (u1 < clen && c1 <= u1 * N_HH + 2) ? (sh_dec_mat[u1][uc1] * d3) : 0.0f;
        *reinterpret_cast<__half2*>(m_dst + u0 * NC_WY_M + c0) = __floats2half2_rn(v00, v01);
        *reinterpret_cast<__half2*>(m_dst + u1 * NC_WY_M + c0) = __floats2half2_rn(v10, v11);
    }
    __syncthreads();

    // 5. Convert sh_work.mat.T -> sh_work.mat.aux.Th, emit k_tilde directly, scale sh_K & sh_V.
    for (int32_t idx = tid; idx < NC_WY_M * NC_WY_M; idx += 256) {
        const int32_t r = idx / NC_WY_M;
        const int32_t col = idx - r * NC_WY_M;
        sh_work.mat.aux.Th[r][col] = (col <= r)
            ? __float2half_rn(sh_work.mat.T[r][col])
            : __float2half_rn(0.0f);
    }
    for (int32_t idx = tid; idx < NC_WY_M * (NC_WY_DK / 8); idx += 256) {
        const int32_t r = idx >> 4;
        const int32_t col = (idx & 15) << 3;
        const int32_t sw_c = nc_swiz128_col(r, col);
        if (r < mlen) {
            const int32_t u = sh_tok_of_m[r];
            const float k_dec = sh_k_dec[u];
            const float w_sc = sh_beta[r] * sh_exp_g[u];
            const uint4 pkt = *reinterpret_cast<const uint4*>(&sh_K[r][sw_c]);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pkt.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pkt.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&pkt.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&pkt.w));

            const __half2 kt0 = __floats2half2_rn(f0.x * k_dec, f0.y * k_dec);
            const __half2 kt1 = __floats2half2_rn(f1.x * k_dec, f1.y * k_dec);
            const __half2 kt2 = __floats2half2_rn(f2.x * k_dec, f2.y * k_dec);
            const __half2 kt3 = __floats2half2_rn(f3.x * k_dec, f3.y * k_dec);
            uint4 kt_pkt;
            kt_pkt.x = *reinterpret_cast<const uint32_t*>(&kt0);
            kt_pkt.y = *reinterpret_cast<const uint32_t*>(&kt1);
            kt_pkt.z = *reinterpret_cast<const uint32_t*>(&kt2);
            kt_pkt.w = *reinterpret_cast<const uint32_t*>(&kt3);
            *reinterpret_cast<uint4*>(k_tilde + (m_base + r) * NC_WY_DK + col) = kt_pkt;

            const __half2 ks0 = __floats2half2_rn(f0.x * w_sc, f0.y * w_sc);
            const __half2 ks1 = __floats2half2_rn(f1.x * w_sc, f1.y * w_sc);
            const __half2 ks2 = __floats2half2_rn(f2.x * w_sc, f2.y * w_sc);
            const __half2 ks3 = __floats2half2_rn(f3.x * w_sc, f3.y * w_sc);
            uint4 ks_pkt;
            ks_pkt.x = *reinterpret_cast<const uint32_t*>(&ks0);
            ks_pkt.y = *reinterpret_cast<const uint32_t*>(&ks1);
            ks_pkt.z = *reinterpret_cast<const uint32_t*>(&ks2);
            ks_pkt.w = *reinterpret_cast<const uint32_t*>(&ks3);
            *reinterpret_cast<uint4*>(&sh_K[r][sw_c]) = ks_pkt;
        }
    }
    for (int32_t idx = tid; idx < NC_WY_M * (NC_WY_DV / 8); idx += 256) {
        const int32_t r = idx >> 3;
        const int32_t col = (idx & 7) << 3;
        const int32_t sw_c = nc_swiz128_col(r, col);
        if (r < mlen) {
            const float sc = sh_beta[r];
            uint4 pkt = *reinterpret_cast<const uint4*>(&sh_V[r][sw_c]);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pkt.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pkt.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&pkt.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&pkt.w));
            const __half2 h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
            const __half2 h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
            const __half2 h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
            const __half2 h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
            pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
            pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
            pkt.z = *reinterpret_cast<const uint32_t*>(&h2);
            pkt.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(&sh_V[r][sw_c]) = pkt;
        }
    }
    __syncthreads();

    // 6. Compute W_c[48, 128] = Th[48, 48] @ K_scaled[48, 128] via MMA.
    {
        const int32_t a_row_off = lane & 15;
        const int32_t a_col_off = (lane >> 4) * 8;
        const int32_t b_row_off = lane & 15;
        const int32_t b_col_off = (lane >> 4) * 8;
        for (int32_t tile = warp; tile < 24; tile += 8) {
            const int32_t mt = tile >> 3;
            const int32_t nb = tile & 7;
            const int32_t m_tile = mt * 16;
            const int32_t n_tile = nb * 16;
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            #pragma unroll
            for (int32_t ks = 0; ks < NC_WY_M; ks += 16) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                nc_ldmatrix_x4(a0, a1, a2, a3,
                    nc_smem_u32addr(&sh_work.mat.aux.Th[m_tile + a_row_off][ks + a_col_off]));
                const int32_t kr = ks + b_row_off;
                nc_ldmatrix_x4_trans(b0, b1, b2, b3,
                    nc_smem_u32addr(&sh_K[kr][nc_swiz128_col(kr, n_tile + b_col_off)]));
                nc_mma_m16n8k16_f32_f16(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b1, d0a, d1a, d2a, d3a);
                nc_mma_m16n8k16_f32_f16(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b2, b3, d0b, d1b, d2b, d3b);
            }
            const int32_t r0 = m_tile + group_id;
            const int32_t r1 = r0 + 8;
            const int32_t c0 = n_tile + (t_in_grp << 1);
            if (r0 < mlen) {
                *reinterpret_cast<__half2*>(w_wy + (m_base + r0) * NC_WY_DK + c0) = __floats2half2_rn(d0a, d1a);
                *reinterpret_cast<__half2*>(w_wy + (m_base + r0) * NC_WY_DK + c0 + 8) = __floats2half2_rn(d0b, d1b);
            }
            if (r1 < mlen) {
                *reinterpret_cast<__half2*>(w_wy + (m_base + r1) * NC_WY_DK + c0) = __floats2half2_rn(d2a, d3a);
                *reinterpret_cast<__half2*>(w_wy + (m_base + r1) * NC_WY_DK + c0 + 8) = __floats2half2_rn(d2b, d3b);
            }
        }
    }

    // 7. Compute U_c[48, 64] = Th[48, 48] @ V_scaled[48, 64] via MMA.
    {
        const int32_t a_row_off = lane & 15;
        const int32_t a_col_off = (lane >> 4) * 8;
        const int32_t b_row_off = lane & 15;
        const int32_t b_col_off = (lane >> 4) * 8;
        for (int32_t tile = warp; tile < 12; tile += 8) {
            const int32_t mt = tile >> 2;
            const int32_t nb = tile & 3;
            const int32_t m_tile = mt * 16;
            const int32_t n_tile = nb * 16;
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            #pragma unroll
            for (int32_t ks = 0; ks < NC_WY_M; ks += 16) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                nc_ldmatrix_x4(a0, a1, a2, a3,
                    nc_smem_u32addr(&sh_work.mat.aux.Th[m_tile + a_row_off][ks + a_col_off]));
                const int32_t vr = ks + b_row_off;
                nc_ldmatrix_x4_trans(b0, b1, b2, b3,
                    nc_smem_u32addr(&sh_V[vr][nc_swiz128_col(vr, n_tile + b_col_off)]));
                nc_mma_m16n8k16_f32_f16(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0, b1, d0a, d1a, d2a, d3a);
                nc_mma_m16n8k16_f32_f16(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b2, b3, d0b, d1b, d2b, d3b);
            }
            const int32_t r0 = m_tile + group_id;
            const int32_t r1 = r0 + 8;
            const int32_t c0 = n_tile + (t_in_grp << 1);
            if (r0 < mlen) {
                *reinterpret_cast<__half2*>(u_wy + (m_base + r0) * NC_WY_DV + c0) = __floats2half2_rn(d0a, d1a);
                *reinterpret_cast<__half2*>(u_wy + (m_base + r0) * NC_WY_DV + c0 + 8) = __floats2half2_rn(d0b, d1b);
            }
            if (r1 < mlen) {
                *reinterpret_cast<__half2*>(u_wy + (m_base + r1) * NC_WY_DV + c0) = __floats2half2_rn(d2a, d3a);
                *reinterpret_cast<__half2*>(u_wy + (m_base + r1) * NC_WY_DV + c0 + 8) = __floats2half2_rn(d2b, d3b);
            }
        }
    }
}

// Stage 3: Chunkwise Recurrence + Readout (sequential over num_chunks).
// Double-buffers Q/U/M/G and keeps sh_W[2] so k_tilde[c] overlaps Step 2a and W[c+1]
// overlaps Steps 2b/3/4 (eliminating 2 extra barriers/chunk; REG=118 keeps 2 CTAs/SM either way).
// Grid: (h_v * 8, batch_size, 1), Block: 256 (8 warps).
__global__ __launch_bounds__(256, 2) void nc_gdp_wy_stage3_recur_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_tilde,
    const __half* __restrict__ w_wy,
    const __half* __restrict__ u_wy,
    const __half* __restrict__ m_qk,
    const float* __restrict__ g_tok,
    __half* __restrict__ conv_state_q,
    __half* __restrict__ conv_state_k,
    __half* __restrict__ conv_state_v,
    float* __restrict__ ssm_state,
    __half* __restrict__ out_raw,
    int32_t seq_len,
    int32_t num_chunks,
    int32_t h_v) {
    constexpr int32_t S_STRIDE = NC_WY_VTILE;       // 8 halves (16 B/row)
    constexpr int32_t M_STRIDE = NC_WY_M + 8;       // 56 halves (112 B, 16B aligned)

    alignas(16) __shared__ __half sh_S_hi[NC_WY_DK][S_STRIDE];
    alignas(16) __shared__ __half sh_S_lo[NC_WY_DK][S_STRIDE];
    // sh_W[0] carries W_c (loaded with c), sh_W[1] carries k_tilde_c (overlapped with step 2a).
    alignas(16) __shared__ __half sh_W[2][NC_WY_M][NC_WY_DK];
    alignas(16) __shared__ __half sh_Q[2][NC_WY_C][NC_WY_DK];
    alignas(16) __shared__ __half sh_U[2][NC_WY_M][S_STRIDE];
    alignas(16) __shared__ __half sh_M[2][NC_WY_C][M_STRIDE];
    alignas(16) __shared__ float sh_part[NC_WY_M + NC_WY_C][NC_WY_VTILE];
    __shared__ float sh_g[2][NC_WY_C];
    __shared__ float sh_s_scale[8];

    const int32_t blk_x = static_cast<int32_t>(blockIdx.x);
    const int32_t h = blk_x / NC_WY_DV_SPLITS;
    const int32_t vt = blk_x - h * NC_WY_DV_SPLITS;
    const int32_t dv_base = vt * NC_WY_VTILE;
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = tid >> 5;
    const int32_t tx = tid & 31;
    const int32_t group_id = tx >> 2;
    const int32_t t_in_grp = tx & 3;

    const int64_t bh = static_cast<int64_t>(b) * h_v + h;
    float* g_state = ssm_state + bh * (NC_WY_DV * NC_WY_DK);

    // Load S_math[128, 8] from g_state[64, 128] (transposed).
    const int32_t s_r0 = ty * 16 + group_id;
    const int32_t s_r1 = s_r0 + 8;
    const int32_t s_c0 = t_in_grp << 1;
    const int32_t dv0 = dv_base + s_c0;
    const int32_t dv1 = dv0 + 1;
    float s_acc0 = g_state[dv0 * NC_WY_DK + s_r0];
    float s_acc1 = g_state[dv1 * NC_WY_DK + s_r0];
    float s_acc2 = g_state[dv0 * NC_WY_DK + s_r1];
    float s_acc3 = g_state[dv1 * NC_WY_DK + s_r1];

    const int32_t a_row_off = tx & 15;
    const int32_t a_col_off = (tx >> 4) * 8;
    const int32_t b_row_off = tx & 15;
    const int32_t ks_ld_row_off = ((tx >> 4) * 8) + (tx & 7);
    const int32_t ks_ld_col = ty * 16 + (((tx >> 3) & 1) * 8);

    auto issue_chunk_load = [&](int32_t buf, int32_t c_idx) {
        const int32_t ct0 = c_idx * NC_WY_C;
        const int32_t cclen = (ct0 + NC_WY_C <= seq_len) ? NC_WY_C : (seq_len - ct0);
        const int32_t cmlen = cclen * 3;
        const int64_t cm_base = bh * (static_cast<int64_t>(seq_len) * 3) + ct0 * 3;
        #pragma unroll
        for (int32_t idx = tid; idx < NC_WY_M * (NC_WY_DK / 8); idx += 256) {
            const int32_t r = idx >> 4;
            const int32_t col = (idx & 15) << 3;
            const int32_t sw_c = nc_swiz128_col(r, col);
            if (r < cmlen) {
                nc_cp_async16(&sh_W[0][r][sw_c], w_wy + (cm_base + r) * NC_WY_DK + col);
            } else {
                *reinterpret_cast<uint4*>(&sh_W[0][r][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const int32_t r = tid >> 4;
            const int32_t col = (tid & 15) << 3;
            const int32_t sw_c = nc_swiz128_col(r, col);
            if (r < cclen) {
                nc_cp_async16(&sh_Q[buf][r][sw_c], q_norm + (bh * seq_len + (ct0 + r)) * NC_WY_DK + col);
            } else {
                *reinterpret_cast<uint4*>(&sh_Q[buf][r][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < NC_WY_M) {
            if (tid < cmlen) {
                nc_cp_async16(&sh_U[buf][tid][0], u_wy + (cm_base + tid) * NC_WY_DV + dv_base);
            } else {
                *reinterpret_cast<uint4*>(&sh_U[buf][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < NC_WY_C * (NC_WY_M / 8)) {
            const int32_t r = tid / 6;
            const int32_t col = (tid - r * 6) * 8;
            nc_cp_async16(
                &sh_M[buf][r][col],
                m_qk + (bh * num_chunks + c_idx) * (NC_WY_C * NC_WY_M) + r * NC_WY_M + col);
        }
        nc_cp_async_commit();
        if (tid < NC_WY_C) {
            sh_g[buf][tid] = (tid < cclen) ? g_tok[bh * seq_len + (ct0 + tid)] : 0.0f;
        }
    };

    auto ozaki_split_s = [&]() {
        float slice_amax = fmaxf(fmaxf(fabsf(s_acc0), fabsf(s_acc1)),
                                 fmaxf(fabsf(s_acc2), fabsf(s_acc3)));
        #pragma unroll
        for (int32_t mask = 16; mask > 0; mask >>= 1) {
            slice_amax = fmaxf(slice_amax, __shfl_xor_sync(0xffffffffu, slice_amax, mask));
        }
        float s_sc = 1.0f, s_inv = 0.0f;
        nc_pow2_scale_from_amax(slice_amax, s_sc, s_inv);
        if (tx == 0) sh_s_scale[ty] = s_sc;
        __half2 hi0, lo0, hi1, lo1;
        nc_ozaki_split_f16x2(s_acc0 * s_inv, s_acc1 * s_inv, hi0, lo0);
        nc_ozaki_split_f16x2(s_acc2 * s_inv, s_acc3 * s_inv, hi1, lo1);
        *reinterpret_cast<__half2*>(&sh_S_hi[s_r0][s_c0]) = hi0;
        *reinterpret_cast<__half2*>(&sh_S_lo[s_r0][s_c0]) = lo0;
        *reinterpret_cast<__half2*>(&sh_S_hi[s_r1][s_c0]) = hi1;
        *reinterpret_cast<__half2*>(&sh_S_lo[s_r1][s_c0]) = lo1;
    };

    // Prologue: prefetch chunk 0 overlapped with initial Ozaki split of S.
    issue_chunk_load(0, 0);
    ozaki_split_s();
    nc_cp_async_wait_all();
    __syncthreads();

    for (int32_t c = 0; c < num_chunks; ++c) {
        const int32_t cur = c & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t t0 = c * NC_WY_C;
        const int32_t clen = (t0 + NC_WY_C <= seq_len) ? NC_WY_C : (seq_len - t0);
        const int32_t mlen = clen * 3;
        const int64_t m_base = bh * (static_cast<int64_t>(seq_len) * 3) + t0 * 3;

        // 1. Issue k_tilde[c] into sh_W[1] overlapped with Step 2a (reads sh_W[0], sh_Q[cur]).
        #pragma unroll
        for (int32_t idx = tid; idx < NC_WY_M * (NC_WY_DK / 8); idx += 256) {
            const int32_t r = idx >> 4;
            const int32_t col = (idx & 15) << 3;
            const int32_t sw_c = nc_swiz128_col(r, col);
            if (r < mlen) {
                nc_cp_async16(&sh_W[1][r][sw_c], k_tilde + (m_base + r) * NC_WY_DK + col);
            } else {
                *reinterpret_cast<uint4*>(&sh_W[1][r][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        nc_cp_async_commit();

        // 2a. Split-K=2 across warp halves (all 8 warps active).
        const int32_t k_half = (ty >> 2) * 64;
        const int32_t role = ty & 3;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (role < 3) {
            const int32_t ar = role * 16 + a_row_off;
            #pragma unroll
            for (int32_t ks = k_half; ks < k_half + 64; ks += 16) {
                const float k_sc = sh_s_scale[ks >> 4];
                uint32_t wa0, wa1, wa2, wa3, bh0, bh1, bl0, bl1;
                nc_ldmatrix_x4(wa0, wa1, wa2, wa3,
                    nc_smem_u32addr(&sh_W[0][ar][nc_swiz128_col(ar, ks + a_col_off)]));
                nc_ldmatrix_x2_trans(bh0, bh1,
                    nc_smem_u32addr(&sh_S_hi[ks + b_row_off][0]));
                nc_ldmatrix_x2_trans(bl0, bl1,
                    nc_smem_u32addr(&sh_S_lo[ks + b_row_off][0]));
                float t0v = 0.0f, t1v = 0.0f, t2v = 0.0f, t3v = 0.0f;
                nc_mma2_m16n8k16_f32_f16(t0v, t1v, t2v, t3v, wa0, wa1, wa2, wa3, bh0, bh1, bl0, bl1);
                acc0 = fmaf(t0v, k_sc, acc0);
                acc1 = fmaf(t1v, k_sc, acc1);
                acc2 = fmaf(t2v, k_sc, acc2);
                acc3 = fmaf(t3v, k_sc, acc3);
            }
        } else {
            #pragma unroll
            for (int32_t ks = k_half; ks < k_half + 64; ks += 16) {
                const float k_sc = sh_s_scale[ks >> 4];
                uint32_t qa0, qa1, qa2, qa3, bh0, bh1, bl0, bl1;
                nc_ldmatrix_x4(qa0, qa1, qa2, qa3,
                    nc_smem_u32addr(&sh_Q[cur][a_row_off][nc_swiz128_col(a_row_off, ks + a_col_off)]));
                nc_ldmatrix_x2_trans(bh0, bh1,
                    nc_smem_u32addr(&sh_S_hi[ks + b_row_off][0]));
                nc_ldmatrix_x2_trans(bl0, bl1,
                    nc_smem_u32addr(&sh_S_lo[ks + b_row_off][0]));
                float t0v = 0.0f, t1v = 0.0f, t2v = 0.0f, t3v = 0.0f;
                nc_mma2_m16n8k16_f32_f16(t0v, t1v, t2v, t3v, qa0, qa1, qa2, qa3, bh0, bh1, bl0, bl1);
                acc0 = fmaf(t0v, k_sc, acc0);
                acc1 = fmaf(t1v, k_sc, acc1);
                acc2 = fmaf(t2v, k_sc, acc2);
                acc3 = fmaf(t3v, k_sc, acc3);
            }
        }
        if (ty >= 4) {
            const int32_t pr0 = role * 16 + group_id;
            const int32_t pr1 = pr0 + 8;
            sh_part[pr0][s_c0] = acc0;
            sh_part[pr0][s_c0 + 1] = acc1;
            sh_part[pr1][s_c0] = acc2;
            sh_part[pr1][s_c0 + 1] = acc3;
        }
        // Wait for k_tilde[c] in sh_W[1] and synchronize sh_part / dead sh_W[0].
        nc_cp_async_wait_all();
        __syncthreads();

        // 2b. Prefetch chunk c+1 into (sh_W[0], sh_Q[nxt], sh_U[nxt], sh_M[nxt], sh_g[nxt])
        //     completely overlapped with Steps 2b/3/4 and next Ozaki split of S.
        if (c + 1 < num_chunks) {
            issue_chunk_load(nxt, c + 1);
        }

        if (ty < 3) {
            const int32_t r0 = ty * 16 + group_id;
            const int32_t r1 = r0 + 8;
            const float ws0 = acc0 + sh_part[r0][s_c0];
            const float ws1 = acc1 + sh_part[r0][s_c0 + 1];
            const float ws2 = acc2 + sh_part[r1][s_c0];
            const float ws3 = acc3 + sh_part[r1][s_c0 + 1];
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            if (r0 < mlen) {
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sh_U[cur][r0][s_c0]));
                u0 = f2.x - ws0;
                u1 = f2.y - ws1;
            }
            if (r1 < mlen) {
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sh_U[cur][r1][s_c0]));
                u2 = f2.x - ws2;
                u3 = f2.y - ws3;
            }
            *reinterpret_cast<__half2*>(&sh_U[cur][r0][s_c0]) = __floats2half2_rn(u0, u1);
            *reinterpret_cast<__half2*>(&sh_U[cur][r1][s_c0]) = __floats2half2_rn(u2, u3);
        } else if (ty == 3) {
            const int32_t pr0 = NC_WY_M + group_id;
            const int32_t pr1 = pr0 + 8;
            const float dec0 = nc_exp2_clamped(sh_g[cur][group_id]);
            const float dec1 = nc_exp2_clamped(sh_g[cur][group_id + 8]);
            acc0 = (acc0 + sh_part[pr0][s_c0]) * dec0;
            acc1 = (acc1 + sh_part[pr0][s_c0 + 1]) * dec0;
            acc2 = (acc2 + sh_part[pr1][s_c0]) * dec1;
            acc3 = (acc3 + sh_part[pr1][s_c0 + 1]) * dec1;
        }
        const float g_last = sh_g[cur][clen - 1];
        __syncthreads();

        // 3. Warp 3: O_c = O_inter + M_qk[16, 48] @ U_new[48, 8] -> out_raw.
        if (ty == 3) {
            #pragma unroll
            for (int32_t ks = 0; ks < NC_WY_M; ks += 16) {
                uint32_t ma0, ma1, ma2, ma3, ub0, ub1;
                nc_ldmatrix_x4(ma0, ma1, ma2, ma3,
                    nc_smem_u32addr(&sh_M[cur][a_row_off][ks + a_col_off]));
                nc_ldmatrix_x2_trans(ub0, ub1,
                    nc_smem_u32addr(&sh_U[cur][ks + b_row_off][0]));
                nc_mma_m16n8k16_f32_f16(
                    acc0, acc1, acc2, acc3,
                    ma0, ma1, ma2, ma3, ub0, ub1,
                    acc0, acc1, acc2, acc3);
            }
            const int32_t u0 = group_id;
            const int32_t u1 = u0 + 8;
            if (u0 < clen) {
                const int64_t bth0 = (static_cast<int64_t>(b) * seq_len + (t0 + u0)) * h_v + h;
                *reinterpret_cast<__half2*>(out_raw + bth0 * NC_WY_DV + dv0) =
                    __floats2half2_rn(acc0, acc1);
            }
            if (u1 < clen) {
                const int64_t bth1 = (static_cast<int64_t>(b) * seq_len + (t0 + u1)) * h_v + h;
                *reinterpret_cast<__half2*>(out_raw + bth1 * NC_WY_DV + dv0) =
                    __floats2half2_rn(acc2, acc3);
            }
        }

        // 4. All 8 warps: S = exp2(g_last*log2e) * S + K_tilde^T[128, 48] @ U_new[48, 8].
        const float chunk_decay = nc_exp2_clamped(g_last);
        s_acc0 *= chunk_decay;
        s_acc1 *= chunk_decay;
        s_acc2 *= chunk_decay;
        s_acc3 *= chunk_decay;
        #pragma unroll
        for (int32_t ks = 0; ks < NC_WY_M; ks += 16) {
            uint32_t ka0, ka1, ka2, ka3, ub0, ub1;
            const int32_t kr = ks + ks_ld_row_off;
            nc_ldmatrix_x4_trans(ka0, ka1, ka2, ka3,
                nc_smem_u32addr(&sh_W[1][kr][nc_swiz128_col(kr, ks_ld_col)]));
            nc_ldmatrix_x2_trans(ub0, ub1,
                nc_smem_u32addr(&sh_U[cur][ks + b_row_off][0]));
            nc_mma_m16n8k16_f32_f16(
                s_acc0, s_acc1, s_acc2, s_acc3,
                ka0, ka1, ka2, ka3, ub0, ub1,
                s_acc0, s_acc1, s_acc2, s_acc3);
        }
        if (c + 1 < num_chunks) {
            ozaki_split_s();
            nc_cp_async_wait_all();
            __syncthreads();
        }
    }

    // Store final S_math[128, 8] back to g_state[64, 128] (transposed).
    g_state[dv0 * NC_WY_DK + s_r0] = s_acc0;
    g_state[dv1 * NC_WY_DK + s_r0] = s_acc1;
    g_state[dv0 * NC_WY_DK + s_r1] = s_acc2;
    g_state[dv1 * NC_WY_DK + s_r1] = s_acc3;

    // Persist final conv states (seq_len >= 32 >= 3).
    if (vt == 0) {
        __half* cs_q = conv_state_q + bh * (NC_WY_DK * 3);
        __half* cs_k = conv_state_k + bh * (3 * NC_WY_DK * 3);
        __half* cs_v = conv_state_v + bh * (3 * NC_WY_DV * 3);
        for (int32_t idx = tid; idx < NC_WY_DK * 3; idx += 256) {
            const int32_t d = idx / 3;
            const int32_t s = idx - d * 3;
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + (seq_len - 3 + s)) * h_v + h;
            cs_q[idx] = q_in[bth * NC_WY_DK + d];
        }
        for (int32_t idx = tid; idx < 3 * NC_WY_DK * 3; idx += 256) {
            const int32_t k_off = idx / 3;
            const int32_t s = idx - k_off * 3;
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + (seq_len - 3 + s)) * h_v + h;
            cs_k[idx] = k_in[bth * (3 * NC_WY_DK) + k_off];
        }
        for (int32_t idx = tid; idx < 3 * NC_WY_DV * 3; idx += 256) {
            const int32_t v_off = idx / 3;
            const int32_t s = idx - v_off * 3;
            const int64_t bth = (static_cast<int64_t>(b) * seq_len + (seq_len - 3 + s)) * h_v + h;
            cs_v[idx] = v_in[bth * (3 * NC_WY_DV) + v_off];
        }
    }
}

}  // namespace

namespace es_nc_gdp_internal {

struct NcGdpDvPoolPtrs {
    float* u_pool;
    float* sq_pool;
    __half* q_next;
    __half* k_next;
    uint32_t* done_ctr;
    int32_t slots;
};

NcGdpDvPoolPtrs acquire_dv_pool(int32_t need_slots, cudaStream_t cu_stream) {
    NcGdpDvPoolPtrs out{nullptr, nullptr, nullptr, nullptr, nullptr, 0};
    size_t tot = 0, off_u = 0, off_sq = 0, off_qn = 0, off_kn = 0, off_ctr = 0;
    if (!nc_gdp_dv_pool_bytes(need_slots, &tot, &off_u, &off_sq, &off_qn, &off_kn, &off_ctr)) {
        return out;
    }
    void* raw = nc_gdp_ensure_wy_scratch_ex(tot, 2, true, cu_stream);
    if (!raw) {
        return out;
    }
    uint8_t* p = static_cast<uint8_t*>(raw);
    out.u_pool = reinterpret_cast<float*>(p + off_u);
    out.sq_pool = reinterpret_cast<float*>(p + off_sq);
    out.q_next = reinterpret_cast<__half*>(p + off_qn);
    out.k_next = reinterpret_cast<__half*>(p + off_kn);
    out.done_ctr = reinterpret_cast<uint32_t*>(p + off_ctr);
    out.slots = need_slots;
    return out;
}

}  // namespace es_nc_gdp_internal

extern "C" es_status_t es_nc_gdp_wy_prewarm_scratch(
    int32_t max_batch_size,
    int32_t max_seq_len,
    int32_t h_v,
    es_stream_t stream) {
    if (max_batch_size <= 0 || max_seq_len <= 0 || h_v <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    // 1. Prewarm WY prefill scratch pool (pool_id = 0).
    size_t q_b = 0, k_b = 0, u_b = 0, m_b = 0, g_b = 0, wy_tot = 0;
    const int32_t wy_seq = (max_seq_len < 32) ? 32 : max_seq_len;
    if (!nc_gdp_wy_bytes(max_batch_size, wy_seq, h_v, &q_b, &k_b, &u_b, &m_b, &g_b, &wy_tot)) {
        return ES_ERR_INVALID_ARG;
    }
    if (!nc_gdp_ensure_wy_scratch_ex(wy_tot, 0, false, cu_stream)) {
        return ES_ERR_CUDA;
    }
    // 2. Prewarm DV_SPLITS=8 reduction/staging pool (pool_id = 2, zero-initialized).
    const int64_t bh_need64 = static_cast<int64_t>(max_batch_size) * h_v;
    if (bh_need64 <= 0 || bh_need64 > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t dv_slots = static_cast<int32_t>(bh_need64 < 96 ? bh_need64 : 96);
    const auto dv_pool = es_nc_gdp_internal::acquire_dv_pool(dv_slots, cu_stream);
    if (!dv_pool.done_ctr) {
        return ES_ERR_CUDA;
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

namespace es_nc_gdp_dsa {

bool nc_gdp_wy_launch_prefill(
    const __half* q_in,
    const __half* k_in,
    const __half* v_in,
    const __half* w_beta,
    const __half* w_decay,
    const __half* conv_w_q,
    const __half* conv_w_k,
    const __half* conv_w_v,
    const float* a_log,
    const float* dt_bias,
    __half* conv_state_q,
    __half* conv_state_k,
    __half* conv_state_v,
    float* ssm_state,
    __half* out,
    int32_t batch_size,
    int32_t seq_len,
    int32_t h_v,
    cudaStream_t cu_stream) {
    if (batch_size <= 0 || h_v <= 0 || seq_len < 32) {
        return false;
    }
    const int32_t num_chunks = (seq_len - 1) / NC_WY_C + 1;
    size_t q_bytes = 0u, k_bytes = 0u, u_bytes = 0u, m_bytes = 0u, g_bytes = 0u, total_bytes = 0u;
    if (!nc_gdp_wy_bytes(batch_size, seq_len, h_v,
                         &q_bytes, &k_bytes, &u_bytes, &m_bytes, &g_bytes, &total_bytes)) {
        return false;
    }
    const size_t w_bytes = k_bytes;
    void* scratch_raw = nc_gdp_ensure_wy_scratch(total_bytes, false, cu_stream);
    if (scratch_raw == nullptr) {
        return false;
    }
    uint8_t* p = static_cast<uint8_t*>(scratch_raw);
    __half* d_q_norm  = reinterpret_cast<__half*>(p); p += q_bytes;
    __half* d_k_tilde = reinterpret_cast<__half*>(p); p += k_bytes;
    __half* d_w_wy    = reinterpret_cast<__half*>(p); p += w_bytes;
    __half* d_u_wy    = reinterpret_cast<__half*>(p); p += u_bytes;
    __half* d_m_qk    = reinterpret_cast<__half*>(p); p += m_bytes;
    float* d_g_tok    = reinterpret_cast<float*>(p);

    const dim3 s12_grid(
        static_cast<uint32_t>(num_chunks),
        static_cast<uint32_t>(h_v),
        static_cast<uint32_t>(batch_size));
    nc_gdp_wy_stage12_prep_factor_kernel<<<s12_grid, dim3(256, 1, 1), 0, cu_stream>>>(
        q_in, k_in, v_in, w_beta, w_decay, conv_w_q, conv_w_k, conv_w_v,
        a_log, dt_bias, conv_state_q, conv_state_k, conv_state_v,
        d_q_norm, d_k_tilde, d_w_wy, d_u_wy, d_m_qk, d_g_tok,
        seq_len, num_chunks, h_v);

    const dim3 s3_grid(
        static_cast<uint32_t>(h_v * NC_WY_DV_SPLITS),
        static_cast<uint32_t>(batch_size),
        1);
    nc_gdp_wy_stage3_recur_kernel<<<s3_grid, dim3(256, 1, 1), 0, cu_stream>>>(
        q_in, k_in, v_in, d_q_norm, d_k_tilde, d_w_wy, d_u_wy, d_m_qk, d_g_tok,
        conv_state_q, conv_state_k, conv_state_v, ssm_state, out,
        seq_len, num_chunks, h_v);
    return true;
}

}  // namespace es_nc_gdp_dsa
