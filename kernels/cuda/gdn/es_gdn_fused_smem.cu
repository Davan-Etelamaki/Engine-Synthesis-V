// Fused SMEM-only chunked GDN WY preparation (T_inv -> W, U),
// transposed GDN decode (S[hv][v_dim][k_dim] float4 streaming),
// and piggybacked Conv1D + RMSNorm with L2 global prefetch.

#include "es_kernels/es_gdn_ops_synth.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int ES_GDN_CHUNK_BT = 16;
constexpr int ES_GDN_SCR_STRIDE = 20;   // Bank-conflict-free + 16B-aligned SMEM stride for BT=16
constexpr int ES_GDN_TILE_D = 128;      // D-dimension tile for SMEM-only WY W/U emission
constexpr int ES_GDN_CONV_K = 4;        // Causal depthwise conv width

__device__ __forceinline__ float gdn_safe_exp_neg(float x) {
    if (!isfinite(x)) return 0.0f;
    float clamped = fminf(fmaxf(x, -80.0f), 0.0f);
    return __expf(clamped);
}

__device__ __forceinline__ float gdn_silu_f32(float x) {
    if (!isfinite(x)) return 0.0f;
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float gdn_warp_sum_f32(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    return val;
}

__device__ __forceinline__ void gdn_prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

// ============================================================================
// 1. Fused SMEM-only chunked GDN WY preparation: T_inv -> W, U
//    One CTA (128 threads = 4 warps) per (b, head, chunk).
//    Zero HBM traffic for A or T_inv; T_inv lives exclusively in sh_T[16][20].
// ============================================================================
__global__ void es_gdn_prepare_wy_wu_smem_f32_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ g_cum_in,
    float* __restrict__ w_out,
    float* __restrict__ u_out,
    int32_t num_heads,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size,
    int32_t num_chunks)
{
    const int32_t chunk_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t bh = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t t0 = chunk_idx * chunk_size;
    if (t0 >= seqlen) return;
    int32_t len = seqlen - t0;
    if (len > chunk_size) len = chunk_size;

    const int64_t seq_base = static_cast<int64_t>(bh) * static_cast<int64_t>(seqlen) + t0;
    const float* k_base = k_in + seq_base * static_cast<int64_t>(k_dim);
    const float* v_base = v_in + seq_base * static_cast<int64_t>(v_dim);
    const float* beta_base = beta_in + seq_base;
    const float* g_base = g_cum_in + seq_base;
    float* w_base = w_out + seq_base * static_cast<int64_t>(k_dim);
    float* u_base = u_out + seq_base * static_cast<int64_t>(v_dim);

    __shared__ float sh_A[ES_GDN_CHUNK_BT][ES_GDN_SCR_STRIDE];
    __shared__ float sh_T[ES_GDN_CHUNK_BT][ES_GDN_SCR_STRIDE];
    __shared__ float sh_beta[ES_GDN_CHUNK_BT];
    __shared__ float sh_g[ES_GDN_CHUNK_BT];
    __shared__ float sh_exp_g[ES_GDN_CHUNK_BT];
    __shared__ float sh_tile[ES_GDN_CHUNK_BT][ES_GDN_TILE_D];

    // Load per-token scalars for this chunk
    if (tid < ES_GDN_CHUNK_BT) {
        if (tid < len) {
            const float b_val = beta_base[tid];
            const float g_val = g_base[tid];
            sh_beta[tid] = isfinite(b_val) ? b_val : 0.0f;
            sh_g[tid] = isfinite(g_val) ? g_val : 0.0f;
            sh_exp_g[tid] = gdn_safe_exp_neg(sh_g[tid]);
        } else {
            sh_beta[tid] = 0.0f;
            sh_g[tid] = 0.0f;
            sh_exp_g[tid] = 0.0f;
        }
    }

    // Zero sh_A and sh_T
    for (int idx = tid; idx < ES_GDN_CHUNK_BT * ES_GDN_SCR_STRIDE; idx += blockDim.x) {
        const int r = idx / ES_GDN_SCR_STRIDE;
        const int c = idx - r * ES_GDN_SCR_STRIDE;
        sh_A[r][c] = 0.0f;
        sh_T[r][c] = 0.0f;
    }
    __syncthreads();

    // Phase 1: Accumulate K @ K^T into strict lower triangle of sh_A in D tiles
    for (int d0 = 0; d0 < k_dim; d0 += ES_GDN_TILE_D) {
        const int d_len = (k_dim - d0 < ES_GDN_TILE_D) ? (k_dim - d0) : ES_GDN_TILE_D;
        // Coalesced load of K[0..len-1, d0..d0+d_len-1]
        for (int r = 0; r < len; ++r) {
            if (tid < d_len) {
                const float kv = k_base[static_cast<int64_t>(r) * k_dim + d0 + tid];
                sh_tile[r][tid] = isfinite(kv) ? kv : 0.0f;
            }
        }
        __syncthreads();

        // Each thread accumulates one or more (i, j) pairs with 0 <= j < i < len.
        // Max pairs for BT=16 is 120 < 128 threads, so at most 1 pair per thread!
        // Map tid -> (i, j) in lower triangle of 16x16.
        for (int pair_idx = tid; pair_idx < (len * (len - 1)) / 2; pair_idx += blockDim.x) {
            // Invert triangular index pair_idx = i*(i-1)/2 + j
            int i = 1;
            int tri = 0;
            while (tri + i <= pair_idx) {
                tri += i;
                ++i;
            }
            const int j = pair_idx - tri;
            float dot = 0.0f;
            for (int d = 0; d < d_len; ++d) {
                dot = fmaf(sh_tile[i][d], sh_tile[j][d], dot);
            }
            sh_A[i][j] += dot;
        }
        __syncthreads();
    }

    // Scale strict lower triangle of sh_A by beta[i] * exp(g[i] - g[j])
    for (int pair_idx = tid; pair_idx < (len * (len - 1)) / 2; pair_idx += blockDim.x) {
        int i = 1;
        int tri = 0;
        while (tri + i <= pair_idx) {
            tri += i;
            ++i;
        }
        const int j = pair_idx - tri;
        const float decay_ij = gdn_safe_exp_neg(sh_g[i] - sh_g[j]);
        sh_A[i][j] = sh_A[i][j] * sh_beta[i] * decay_ij;
    }
    __syncthreads();

    // Phase 2: Forward-substitute T_inv = (I + A)^(-1) purely in SMEM sh_T[16][20]
    if (tid == 0 && len > 0) {
        sh_T[0][0] = 1.0f;
    }
    __syncthreads();

    for (int i = 1; i < len; ++i) {
        if (tid < i) {
            const int j = tid;
            float acc = 0.0f;
            for (int m = j; m < i; ++m) {
                acc = fmaf(sh_A[i][m], sh_T[m][j], acc);
            }
            sh_T[i][j] = -acc;
        } else if (tid == i) {
            sh_T[i][i] = 1.0f;
        }
        __syncthreads();
    }

    // Phase 3a: Emit W = T_inv @ (diag(beta * exp(g_cum)) @ K) directly to HBM
    for (int d0 = 0; d0 < k_dim; d0 += ES_GDN_TILE_D) {
        const int d_len = (k_dim - d0 < ES_GDN_TILE_D) ? (k_dim - d0) : ES_GDN_TILE_D;
        for (int r = 0; r < len; ++r) {
            if (tid < d_len) {
                const float kv = k_base[static_cast<int64_t>(r) * k_dim + d0 + tid];
                sh_tile[r][tid] = (isfinite(kv) ? kv : 0.0f) * sh_beta[r] * sh_exp_g[r];
            }
        }
        __syncthreads();

        if (tid < d_len) {
            for (int i = 0; i < len; ++i) {
                float acc = 0.0f;
                for (int j = 0; j <= i; ++j) {
                    acc = fmaf(sh_T[i][j], sh_tile[j][tid], acc);
                }
                w_base[static_cast<int64_t>(i) * k_dim + d0 + tid] = acc;
            }
        }
        __syncthreads();
    }

    // Phase 3b: Emit U = T_inv @ (diag(beta) @ V) directly to HBM
    for (int d0 = 0; d0 < v_dim; d0 += ES_GDN_TILE_D) {
        const int d_len = (v_dim - d0 < ES_GDN_TILE_D) ? (v_dim - d0) : ES_GDN_TILE_D;
        for (int r = 0; r < len; ++r) {
            if (tid < d_len) {
                const float vv = v_base[static_cast<int64_t>(r) * v_dim + d0 + tid];
                sh_tile[r][tid] = (isfinite(vv) ? vv : 0.0f) * sh_beta[r];
            }
        }
        __syncthreads();

        if (tid < d_len) {
            for (int i = 0; i < len; ++i) {
                float acc = 0.0f;
                for (int j = 0; j <= i; ++j) {
                    acc = fmaf(sh_T[i][j], sh_tile[j][tid], acc);
                }
                u_base[static_cast<int64_t>(i) * v_dim + d0 + tid] = acc;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 2a. Transposed GDN decode S[bsz, num_v_heads, v_dim, k_dim]
//     Fast path: K_DIM == 128 (or 64), 32-lane float4 coalesced row streaming,
//     register-resident k4/q4, zero __syncthreads() in row loop,
//     5-step __shfl_xor_sync reductions.
// ============================================================================
template <int K_DIM>
__global__ void es_gdn_decode_transposed_f4_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    float* __restrict__ state_io,
    float* __restrict__ out_buf,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t group_factor,
    int32_t v_dim)
{
    static_assert(K_DIM == 64 || K_DIM == 128, "K_DIM must be 64 or 128");
    constexpr int ACTIVE_LANES = K_DIM / 4; // 16 for 64, 32 for 128

    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t hv = static_cast<int32_t>(blockIdx.x);
    const int32_t hk = hv / group_factor;

    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t num_warps = static_cast<int32_t>(blockDim.x >> 5);

    const int64_t qk_off = (static_cast<int64_t>(b) * num_k_heads + hk) * K_DIM;
    const int64_t hv_idx = static_cast<int64_t>(b) * num_v_heads + hv;
    const int64_t v_off = hv_idx * v_dim;
    const int64_t s_head_off = hv_idx * static_cast<int64_t>(v_dim) * K_DIM;

    // Register-resident k4 / q4
    float4 k4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < ACTIVE_LANES) {
        const float4* k_ptr4 = reinterpret_cast<const float4*>(k_in + qk_off);
        const float4* q_ptr4 = reinterpret_cast<const float4*>(q_in + qk_off);
        k4 = k_ptr4[lane];
        q4 = q_ptr4[lane];
    }

    const float g_val = g_in[hv_idx];
    const float beta_val = beta_in[hv_idx];
    const float decay = gdn_safe_exp_neg(g_val);
    const float beta = isfinite(beta_val) ? beta_val : 0.0f;

    // Zero __syncthreads() in the entire row loop
    for (int32_t vr = warp_id; vr < v_dim; vr += num_warps) {
        float4* s_row4 = reinterpret_cast<float4*>(state_io + s_head_off + static_cast<int64_t>(vr) * K_DIM);
        float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane < ACTIVE_LANES) {
            s4 = s_row4[lane];
            s4.x *= decay;
            s4.y *= decay;
            s4.z *= decay;
            s4.w *= decay;
        }

        // 5-step warp reduction for kv = <s_row, k>
        float kv = fmaf(s4.x, k4.x, fmaf(s4.y, k4.y, fmaf(s4.z, k4.z, s4.w * k4.w)));
        kv = gdn_warp_sum_f32(kv);

        const float v_val = v_in[v_off + vr];
        const float delta = beta * ((isfinite(v_val) ? v_val : 0.0f) - kv);

        if (lane < ACTIVE_LANES) {
            s4.x = fmaf(delta, k4.x, s4.x);
            s4.y = fmaf(delta, k4.y, s4.y);
            s4.z = fmaf(delta, k4.z, s4.z);
            s4.w = fmaf(delta, k4.w, s4.w);
            s_row4[lane] = s4;
        }

        // 5-step warp reduction for o = <s_new, q>
        float o = fmaf(s4.x, q4.x, fmaf(s4.y, q4.y, fmaf(s4.z, q4.z, s4.w * q4.w)));
        o = gdn_warp_sum_f32(o);

        if (lane == 0) {
            out_buf[v_off + vr] = o;
        }
    }
}

// Generic fallback for arbitrary k_dim (any positive k_dim, zero __syncthreads())
__global__ void es_gdn_decode_transposed_generic_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    float* __restrict__ state_io,
    float* __restrict__ out_buf,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t group_factor,
    int32_t k_dim,
    int32_t v_dim)
{
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t hv = static_cast<int32_t>(blockIdx.x);
    const int32_t hk = hv / group_factor;

    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t num_warps = static_cast<int32_t>(blockDim.x >> 5);

    const float* q_row = q_in + (static_cast<int64_t>(b) * num_k_heads + hk) * k_dim;
    const float* k_row = k_in + (static_cast<int64_t>(b) * num_k_heads + hk) * k_dim;
    const int64_t hv_idx = static_cast<int64_t>(b) * num_v_heads + hv;
    const int64_t v_off = hv_idx * v_dim;
    const int64_t s_head_off = hv_idx * static_cast<int64_t>(v_dim) * k_dim;

    const float decay = gdn_safe_exp_neg(g_in[hv_idx]);
    const float b_raw = beta_in[hv_idx];
    const float beta = isfinite(b_raw) ? b_raw : 0.0f;

    for (int32_t vr = warp_id; vr < v_dim; vr += num_warps) {
        float* s_row = state_io + s_head_off + static_cast<int64_t>(vr) * k_dim;
        float kv = 0.0f;
        for (int32_t ki = lane; ki < k_dim; ki += 32) {
            const float s_dec = s_row[ki] * decay;
            s_row[ki] = s_dec;
            kv = fmaf(s_dec, k_row[ki], kv);
        }
        kv = gdn_warp_sum_f32(kv);

        const float v_raw = v_in[v_off + vr];
        const float delta = beta * ((isfinite(v_raw) ? v_raw : 0.0f) - kv);

        float o = 0.0f;
        for (int32_t ki = lane; ki < k_dim; ki += 32) {
            const float s_new = fmaf(delta, k_row[ki], s_row[ki]);
            s_row[ki] = s_new;
            o = fmaf(s_new, q_row[ki], o);
        }
        o = gdn_warp_sum_f32(o);

        if (lane == 0) {
            out_buf[v_off + vr] = o;
        }
    }
}

// ============================================================================
// 2b. Causal Conv1D (K=4) + Piggybacked Inter-Token RMSNorm Barrier
//     + L2 Global Prefetch (prefetch.global.L2 on sm_80+).
// ============================================================================
__global__ void es_conv_rmsnorm_piggyback_f32_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_b,
    float* __restrict__ conv_state,
    const float* __restrict__ norm_w,
    float* __restrict__ out_buf,
    const uint8_t* __restrict__ prefetch_ptr,
    size_t prefetch_bytes,
    int32_t channels,
    int32_t apply_silu,
    float eps)
{
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp_id = tid >> 5;
    const int32_t num_warps = static_cast<int32_t>(blockDim.x >> 5);

    const float* x_row = x_in + static_cast<int64_t>(b) * channels;
    float* st_row = conv_state + static_cast<int64_t>(b) * channels * ES_GDN_CONV_K;
    float* out_row = out_buf + static_cast<int64_t>(b) * channels;

    // Issue L2 prefetch for next-stage weights/state partitioned across blocks
    if (prefetch_ptr != nullptr && prefetch_bytes > 0) {
        const size_t total_lines = (prefetch_bytes + 127u) / 128u;
        const size_t lines_per_blk = (total_lines + static_cast<size_t>(gridDim.x) - 1u) / static_cast<size_t>(gridDim.x);
        const size_t line_beg = static_cast<size_t>(b) * lines_per_blk;
        size_t line_end = line_beg + lines_per_blk;
        if (line_end > total_lines) line_end = total_lines;
        for (size_t ln = line_beg + static_cast<size_t>(tid); ln < line_end; ln += static_cast<size_t>(blockDim.x)) {
            gdn_prefetch_l2(prefetch_ptr + ln * 128u);
        }
    }

    // Pass 1: Causal Conv1D (K=4), shift conv_state in-place, accumulate sum_sq
    float sum_sq = 0.0f;
    for (int32_t c = tid; c < channels; c += static_cast<int32_t>(blockDim.x)) {
        float* sc = st_row + static_cast<int64_t>(c) * ES_GDN_CONV_K;
        const float* wc = conv_w + static_cast<int64_t>(c) * ES_GDN_CONV_K;

        const float s0 = sc[1];
        const float s1 = sc[2];
        const float s2 = sc[3];
        const float s3 = x_row[c];

        sc[0] = s0;
        sc[1] = s1;
        sc[2] = s2;
        sc[3] = s3;

        float acc = fmaf(s0, wc[0], fmaf(s1, wc[1], fmaf(s2, wc[2], s3 * wc[3])));
        if (conv_b != nullptr) {
            acc += conv_b[c];
        }
        if (apply_silu != 0) {
            acc = gdn_silu_f32(acc);
        }
        out_row[c] = acc;
        sum_sq = fmaf(acc, acc, sum_sq);
    }

    // Piggybacked inter-token RMSNorm reduction barrier
    __shared__ float sh_warp_sq[32];
    __shared__ float sh_inv_rms;

    sum_sq = gdn_warp_sum_f32(sum_sq);
    if (lane == 0) {
        sh_warp_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < num_warps) ? sh_warp_sq[lane] : 0.0f;
        total = gdn_warp_sum_f32(total);
        if (lane == 0) {
            const float mean_sq = total / static_cast<float>(channels);
            sh_inv_rms = rsqrtf(mean_sq + eps);
        }
    }
    __syncthreads();

    // Pass 2: Normalize and apply optional RMSNorm weights
    const float inv_rms = sh_inv_rms;
    for (int32_t c = tid; c < channels; c += static_cast<int32_t>(blockDim.x)) {
        const float w = (norm_w != nullptr) ? norm_w[c] : 1.0f;
        out_row[c] = out_row[c] * inv_rms * w;
    }
}

} // namespace

extern "C" {

es_status_t es_gdn_prepare_wy_wu_smem_f32(
    const float* k,
    const float* v,
    const float* beta,
    const float* g_cumsum,
    float* w_out,
    float* u_out,
    int32_t bsz,
    int32_t num_heads,
    int32_t seqlen,
    int32_t k_dim,
    int32_t v_dim,
    int32_t chunk_size,
    es_stream_t stream)
{
    if (bsz == 0 || num_heads == 0 || seqlen == 0) return ES_OK;
    if (!k || !v || !beta || !g_cumsum || !w_out || !u_out) return ES_ERR_INVALID_ARG;
    if (bsz < 0 || num_heads < 0 || seqlen < 0 || k_dim <= 0 || v_dim <= 0) return ES_ERR_INVALID_ARG;
    if (chunk_size <= 0 || chunk_size > ES_GDN_CHUNK_BT) return ES_ERR_INVALID_ARG;

    const int32_t num_chunks = (seqlen + chunk_size - 1) / chunk_size;
    const int64_t bh_total = static_cast<int64_t>(bsz) * static_cast<int64_t>(num_heads);
    if (bh_total > 65535) return ES_ERR_INVALID_ARG;

    const dim3 grid(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(bh_total), 1u);
    const dim3 block(128u, 1u, 1u);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    es_gdn_prepare_wy_wu_smem_f32_kernel<<<grid, block, 0, cu_stream>>>(
        k, v, beta, g_cumsum, w_out, u_out,
        num_heads, seqlen, k_dim, v_dim, chunk_size, num_chunks);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_decode_transposed_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* state,
    float* out,
    int32_t bsz,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    es_stream_t stream)
{
    if (bsz == 0 || num_v_heads == 0) return ES_OK;
    if (!q || !k || !v || !g || !beta || !state || !out) return ES_ERR_INVALID_ARG;
    if (bsz < 0 || num_k_heads <= 0 || num_v_heads < 0 || k_dim <= 0 || v_dim <= 0) return ES_ERR_INVALID_ARG;
    if ((num_v_heads % num_k_heads) != 0) return ES_ERR_INVALID_ARG;
    if (bsz > 65535 || num_v_heads > 65535) return ES_ERR_INVALID_ARG;

    const int32_t group_factor = num_v_heads / num_k_heads;
    const dim3 grid(static_cast<unsigned int>(num_v_heads), static_cast<unsigned int>(bsz), 1u);
    const dim3 block(128u, 1u, 1u); // 4 warps/CTA
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(k) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(state) & 15u) == 0u);

    if (aligned16 && k_dim == 128) {
        es_gdn_decode_transposed_f4_kernel<128><<<grid, block, 0, cu_stream>>>(
            q, k, v, g, beta, state, out, num_k_heads, num_v_heads, group_factor, v_dim);
    } else if (aligned16 && k_dim == 64) {
        es_gdn_decode_transposed_f4_kernel<64><<<grid, block, 0, cu_stream>>>(
            q, k, v, g, beta, state, out, num_k_heads, num_v_heads, group_factor, v_dim);
    } else {
        es_gdn_decode_transposed_generic_kernel<<<grid, block, 0, cu_stream>>>(
            q, k, v, g, beta, state, out, num_k_heads, num_v_heads, group_factor, k_dim, v_dim);
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_conv_rmsnorm_piggyback_f32(
    const float* x,
    const float* conv_w,
    const float* conv_b,
    float* conv_state,
    const float* norm_w,
    float* out,
    const void* prefetch_ptr,
    size_t prefetch_bytes,
    int32_t bsz,
    int32_t channels,
    int32_t apply_silu,
    float eps,
    es_stream_t stream)
{
    if (bsz == 0) return ES_OK;
    if (!x || !conv_w || !conv_state || !out) return ES_ERR_INVALID_ARG;
    if (bsz < 0 || channels <= 0 || eps < 0.0f || !isfinite(eps)) return ES_ERR_INVALID_ARG;

    const dim3 grid(static_cast<unsigned int>(bsz), 1u, 1u);
    const dim3 block(256u, 1u, 1u);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    es_conv_rmsnorm_piggyback_f32_kernel<<<grid, block, 0, cu_stream>>>(
        x, conv_w, conv_b, conv_state, norm_w, out,
        static_cast<const uint8_t*>(prefetch_ptr), prefetch_bytes,
        channels, apply_silu, eps);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
