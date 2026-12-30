#include "gdn_common.cuh"
#include "common/es_pdl.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int GDN_W3_CHUNK32 = 32;

// Warp-shuffle + single-barrier block sum for blockDim.x <= 128 (<= 4 warps).
// Uses exact lane mask for power-of-two sub-warps (Dk < 32) and __activemask() for partial warps.
// Every thread receives the identical block sum. Caller ensures sh_red has >= 4 floats when n_threads > 32.
__device__ __forceinline__ float gdn_block_sum_le128(float val, float* sh_red, int tid, int n_threads)
{
    const bool is_pow2 = (n_threads > 0) && ((n_threads & (n_threads - 1)) == 0);
    if (is_pow2 && n_threads >= 32) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
        }
    } else if (is_pow2) {
        const unsigned int sub_mask = (1u << n_threads) - 1u;
        for (int off = n_threads >> 1; off > 0; off >>= 1) {
            val += __shfl_xor_sync(sub_mask, val, off);
        }
    } else {
        const unsigned int active_mask = __activemask();
        const int warp_base = tid & ~31;
        const int warp_lanes = (n_threads - warp_base < 32) ? (n_threads - warp_base) : 32;
        float acc = 0.0f;
        for (int src = 0; src < warp_lanes; ++src) {
            acc += __shfl_sync(active_mask, val, src);
        }
        val = acc;
    }
    if (n_threads <= 32) {
        return val;
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sh_red[warp_id] = val;
    }
    __syncthreads();
    const int n_warps = (n_threads + 31) >> 5;
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < n_warps) total += sh_red[w];
    }
    return total;
}

// 1. GDN Deferred-Replay Flush:
// Flushes `n_accepted` buffered (q, k, v, g, beta) steps into persistent SSM state
// S [H, Dk, Dv] in a single kernel launch (zero state pollution from rejected draft tokens).
// Grid: (H, Dv), Block: Dk (<= 128).
__global__ void gdn_deferred_replay_flush_f32_kernel(
    float* __restrict__ S,           // [H, Dk, Dv]
    const float* __restrict__ q_log, // [n_accepted, H, Dk]
    const float* __restrict__ k_log, // [n_accepted, H, Dk]
    const float* __restrict__ v_log, // [n_accepted, H, Dv]
    const float* __restrict__ g_log, // [n_accepted, H] (log-decay <= 0)
    const float* __restrict__ b_log, // [n_accepted, H] (beta in (0, 1))
    float* __restrict__ y_out,       // [n_accepted, H, Dv] (optional)
    int n_accepted,
    int H,
    int Dk,
    int Dv)
{
    const int h = (int)blockIdx.x;
    const int dv = (int)blockIdx.y;
    const int dk = (int)threadIdx.x;
    if (h >= H || dv >= Dv || dk >= Dk) return;

    extern __shared__ float sh_red[];
    const int64_t s_idx = ((int64_t)h * Dk + dk) * Dv + dv;
    float s_val = S[s_idx];

    for (int t = 0; t < n_accepted; ++t) {
        const int64_t th = (int64_t)t * H + h;
        const float decay = __expf(g_log[th]);
        const float beta = b_log[th];
        const int64_t qk_off = th * Dk + dk;
        const float k_val = k_log[qk_off];
        const float q_val = q_log[qk_off];
        const float v_val = v_log[th * Dv + dv];

        s_val *= decay;

        // kv_mem = sum_dk (s_val * k_val)
        const float kv_mem = gdn_block_sum_le128(s_val * k_val, sh_red, dk, Dk);
        const float delta = (v_val - kv_mem) * beta;
        s_val = fmaf(k_val, delta, s_val);

        if (y_out) {
            if (Dk > 32) __syncthreads();
            const float y_val = gdn_block_sum_le128(s_val * q_val, sh_red, dk, Dk);
            if (dk == 0) {
                y_out[th * Dv + dv] = y_val;
            }
        }
        if (Dk > 32) __syncthreads();
    }
    S[s_idx] = s_val;
}

// 2a. Tree-Speculative GDN Causal Conv1D + SiLU:
// Each node `n` in [0, N) walks `parent_idx` back up to K-1 hops (falling back to
// committed `conv_state [C, K-1]` past the root) so sibling branches never contaminate each other.
__global__ void gdn_tree_spec_conv_f32_kernel(
    const float* __restrict__ x_tree,      // [N, C]
    const float* __restrict__ conv_state,  // [C, K-1] (oldest..newest committed)
    const float* __restrict__ conv_w,      // [C, K]
    const int32_t* __restrict__ parent_idx,// [N] (-1 => root)
    float* __restrict__ out_tree,          // [N, C]
    int N,
    int C,
    int K)
{
    const int n = (int)blockIdx.x;
    const int c = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    if (n >= N || c >= C) return;

    // Collect ancestor chain of length up to K (newest = n at tap K-1).
    float acc = 0.0f;
    int cur = n;
    int state_back = 0; // how many steps before root
    for (int tap = K - 1; tap >= 0; --tap) {
        float xval = 0.0f;
        if (cur >= 0) {
            xval = x_tree[(int64_t)cur * C + c];
            cur = parent_idx[cur];
        } else {
            const int st_idx = (K - 1) - 1 - state_back;
            xval = (st_idx >= 0) ? conv_state[(int64_t)c * (K - 1) + st_idx] : 0.0f;
            state_back++;
        }
        acc = fmaf(xval, conv_w[(int64_t)c * K + tap], acc);
    }
    out_tree[(int64_t)n * C + c] = silu_f(acc);
}

// 2b. Tree-Speculative GDN SSM Verify:
// Processes nodes in topological order (parent_idx[n] < n) from committed S_root [H, Dk, Dv],
// writing per-node state S_tree [N, H, Dk, Dv] and output y_tree [N, H, Dv].
__global__ void gdn_tree_spec_ssm_verify_f32_kernel(
    const float* __restrict__ S_root,       // [H, Dk, Dv]
    float* __restrict__ S_tree,             // [N, H, Dk, Dv]
    const float* __restrict__ q_tree,       // [N, H, Dk]
    const float* __restrict__ k_tree,       // [N, H, Dk]
    const float* __restrict__ v_tree,       // [N, H, Dv]
    const float* __restrict__ g_tree,       // [N, H]
    const float* __restrict__ b_tree,       // [N, H]
    const int32_t* __restrict__ parent_idx, // [N] (-1 => parent is S_root)
    float* __restrict__ y_tree,             // [N, H, Dv]
    int N,
    int H,
    int Dk,
    int Dv)
{
    const int h = (int)blockIdx.x;
    const int dv = (int)blockIdx.y;
    const int dk = (int)threadIdx.x;
    if (h >= H || dv >= Dv || dk >= Dk) return;

    extern __shared__ float sh_red[];
    const int64_t state_stride = (int64_t)H * Dk * Dv;
    const int64_t local_off = ((int64_t)h * Dk + dk) * Dv + dv;

    for (int n = 0; n < N; ++n) {
        const int p = parent_idx[n];
        float s_val = (p < 0) ? S_root[local_off] : S_tree[(int64_t)p * state_stride + local_off];

        const int64_t nh = (int64_t)n * H + h;
        const float decay = __expf(g_tree[nh]);
        const float beta = b_tree[nh];
        const int64_t qk_off = nh * Dk + dk;
        const float k_val = k_tree[qk_off];
        const float q_val = q_tree[qk_off];
        const float v_val = v_tree[nh * Dv + dv];

        s_val *= decay;
        const float kv_mem = gdn_block_sum_le128(s_val * k_val, sh_red, dk, Dk);
        const float delta = (v_val - kv_mem) * beta;
        s_val = fmaf(k_val, delta, s_val);
        S_tree[(int64_t)n * state_stride + local_off] = s_val;

        if (Dk > 32) __syncthreads();
        const float y_val = gdn_block_sum_le128(s_val * q_val, sh_red, dk, Dk);
        if (dk == 0) {
            y_tree[nh * Dv + dv] = y_val;
        }
        if (Dk > 32) __syncthreads();
    }
}

// 3. Chunk32 BF16-WS Split-K WY Recurrence:
// Processes T tokens in CHUNK=32 tiles with BF16 inputs and Split-K across Dv slices.
// Uses WY triangular solve (I + L)^{-1} in shared memory for intra-chunk dependencies
// and carries exact inter-chunk state S [H, Dk, Dv].
// Grid: (H, Dv), Block: CHUNK=32 (1 warp per CTA for lockstep WY solve!).
__global__ __launch_bounds__(GDN_W3_CHUNK32, 16) void gdn_chunk32_bf16_splitk_wy_kernel(
    float* __restrict__ S,                  // [H, Dk, Dv]
    const __nv_bfloat16* __restrict__ q_bf16,// [T, H, Dk]
    const __nv_bfloat16* __restrict__ k_bf16,// [T, H, Dk]
    const __nv_bfloat16* __restrict__ v_bf16,// [T, H, Dv]
    const float* __restrict__ g_f32,        // [T, H]
    const float* __restrict__ b_f32,        // [T, H]
    float* __restrict__ y_out,              // [T, H, Dv]
    int T,
    int H,
    int Dk,
    int Dv)
{
    const int h = (int)blockIdx.x;
    const int dv = (int)blockIdx.y;
    const int t_loc = (int)threadIdx.x; // 0..31
    if (h >= H || dv >= Dv) return;

    __shared__ float sh_g_cum[GDN_W3_CHUNK32];
    __shared__ float sh_b[GDN_W3_CHUNK32];
    __shared__ float sh_v[GDN_W3_CHUNK32];
    __shared__ float sh_A[GDN_W3_CHUNK32][GDN_W3_CHUNK32]; // strict lower-triangular WY matrix
    __shared__ float sh_u[GDN_W3_CHUNK32];                 // solved WY delta vector u = (I+A)^{-1} rhs
    __shared__ float sh_S_col[GDN_MAX_D];                  // S[h, :, dv] in shared memory

    for (int dk = t_loc; dk < Dk; dk += GDN_W3_CHUNK32) {
        sh_S_col[dk] = S[((int64_t)h * Dk + dk) * Dv + dv];
    }
    __syncwarp();

    for (int base = 0; base < T; base += GDN_W3_CHUNK32) {
        const int len = (base + GDN_W3_CHUNK32 <= T) ? GDN_W3_CHUNK32 : (T - base);
        const bool active = (t_loc < len);
        const int t = base + t_loc;

        sh_b[t_loc] = active ? b_f32[(int64_t)t * H + h] : 0.0f;
        sh_v[t_loc] = active ? __bfloat162float(v_bf16[((int64_t)t * H + h) * Dv + dv]) : 0.0f;

        // Inclusive prefix sum of log-decay g within the 32-token chunk.
        float g_val = active ? g_f32[(int64_t)t * H + h] : 0.0f;
        #pragma unroll
        for (int off = 1; off < GDN_W3_CHUNK32; off <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
            if (t_loc >= off) g_val += prev;
        }
        sh_g_cum[t_loc] = g_val;
        __syncwarp();

        // Build strictly lower-triangular A[i][j] = beta_i * exp(g_cum[i] - g_cum[j]) * (k_i . k_j) for j < i
        // and rhs[i] = beta_i * (v_i - exp(g_cum[i]) * (S_prev . k_i)).
        const int64_t k_stride_t = (int64_t)H * Dk;
        if (active) {
            const __nv_bfloat16* ki = k_bf16 + ((int64_t)t * H + h) * Dk;
            float s_dot_k = 0.0f;
            for (int dk = 0; dk < Dk; ++dk) {
                s_dot_k = fmaf(sh_S_col[dk], __bfloat162float(ki[dk]), s_dot_k);
            }
            const float gi = sh_g_cum[t_loc];
            sh_u[t_loc] = sh_b[t_loc] * (sh_v[t_loc] - __expf(gi) * s_dot_k);

            const __nv_bfloat16* kj = k_bf16 + ((int64_t)base * H + h) * Dk;
            for (int j = 0; j < t_loc; ++j, kj += k_stride_t) {
                float kk = 0.0f;
                for (int dk = 0; dk < Dk; ++dk) {
                    kk = fmaf(__bfloat162float(ki[dk]), __bfloat162float(kj[dk]), kk);
                }
                sh_A[t_loc][j] = sh_b[t_loc] * __expf(gi - sh_g_cum[j]) * kk;
            }
        }
        __syncwarp();

        // Forward substitution for (I + A) u = rhs (32 steps, lane 0 serial or warp-cooperative).
        if (t_loc == 0) {
            for (int i = 1; i < len; ++i) {
                float sum = 0.0f;
                for (int j = 0; j < i; ++j) {
                    sum = fmaf(sh_A[i][j], sh_u[j], sum);
                }
                sh_u[i] -= sum;
            }
        }
        __syncwarp();

        // Output y[i] = exp(g_cum[i]) * (S_prev . q_i) + sum_{j <= i} exp(g_cum[i] - g_cum[j]) * (q_i . k_j) * u_j.
        if (active) {
            const __nv_bfloat16* qi = q_bf16 + ((int64_t)t * H + h) * Dk;
            float s_dot_q = 0.0f;
            for (int dk = 0; dk < Dk; ++dk) {
                s_dot_q = fmaf(sh_S_col[dk], __bfloat162float(qi[dk]), s_dot_q);
            }
            const float gi = sh_g_cum[t_loc];
            float yv = __expf(gi) * s_dot_q;
            const __nv_bfloat16* kj = k_bf16 + ((int64_t)base * H + h) * Dk;
            for (int j = 0; j <= t_loc; ++j, kj += k_stride_t) {
                float qk = 0.0f;
                for (int dk = 0; dk < Dk; ++dk) {
                    qk = fmaf(__bfloat162float(qi[dk]), __bfloat162float(kj[dk]), qk);
                }
                yv = fmaf(__expf(gi - sh_g_cum[j]) * qk, sh_u[j], yv);
            }
            y_out[((int64_t)t * H + h) * Dv + dv] = yv;
        }
        __syncwarp();

        // Update inter-chunk state S_col[dk] = exp(g_end) * S_col[dk] + sum_{j < len} exp(g_end - g_cum[j]) * k_j[dk] * u_j.
        const float g_end = sh_g_cum[len - 1];
        const float decay_end = __expf(g_end);
        for (int dk = t_loc; dk < Dk; dk += GDN_W3_CHUNK32) {
            float acc = sh_S_col[dk] * decay_end;
            const __nv_bfloat16* kj_ptr = k_bf16 + ((int64_t)base * H + h) * Dk + dk;
            for (int j = 0; j < len; ++j, kj_ptr += k_stride_t) {
                const float kj_d = __bfloat162float(*kj_ptr);
                acc = fmaf(__expf(g_end - sh_g_cum[j]) * kj_d, sh_u[j], acc);
            }
            sh_S_col[dk] = acc;
        }
        __syncwarp();
    }

    for (int dk = t_loc; dk < Dk; dk += GDN_W3_CHUNK32) {
        S[((int64_t)h * Dk + dk) * Dv + dv] = sh_S_col[dk];
    }
}

// 4. Per-Key-Channel GDN Decay with PDL:
// Decay is g_kc[H, Dk] instead of scalar g[H]:
//   S'_{h, dk, dv} = exp(g_kc[h, dk]) * S_{h, dk, dv}
//                    + beta[h] * k[h, dk] * (v[h, dv] - sum_j (exp(g_kc[h, j]) * S_{h, j, dv}) * k[h, j])
//   y[h, dv] = sum_j S'_{h, j, dv} * q[h, j]
__global__ void gdn_per_key_channel_decay_pdl_f32_kernel(
    float* __restrict__ S,          // [H, Dk, Dv]
    const float* __restrict__ q,    // [H, Dk]
    const float* __restrict__ k,    // [H, Dk]
    const float* __restrict__ v,    // [H, Dv]
    const float* __restrict__ g_kc, // [H, Dk] per-key-channel log-decay
    const float* __restrict__ beta, // [H]
    float* __restrict__ y_out,      // [H, Dv]
    int H,
    int Dk,
    int Dv)
{
    es_internal::es_pdl_wait();
    const int h = (int)blockIdx.x;
    const int dv = (int)blockIdx.y;
    const int dk = (int)threadIdx.x;
    if (h >= H || dv >= Dv || dk >= Dk) return;

    extern __shared__ float sh_red[];
    const int64_t hk_off = (int64_t)h * Dk + dk;
    const int64_t s_idx = hk_off * Dv + dv;
    const float decay_k = __expf(g_kc[hk_off]);
    const float k_val = k[hk_off];
    const float q_val = q[hk_off];
    const float v_val = v[(int64_t)h * Dv + dv];
    const float b_val = beta[h];

    float s_decayed = S[s_idx] * decay_k;

    const float kv_mem = gdn_block_sum_le128(s_decayed * k_val, sh_red, dk, Dk);
    const float delta = (v_val - kv_mem) * b_val;
    const float s_new = fmaf(k_val, delta, s_decayed);
    S[s_idx] = s_new;

    if (Dk > 32) __syncthreads();
    const float y_val = gdn_block_sum_le128(s_new * q_val, sh_red, dk, Dk);
    if (dk == 0) {
        y_out[(int64_t)h * Dv + dv] = y_val;
    }
    __syncthreads();
    gdn_pdl_trigger();
}

} // namespace

extern "C" {

es_status_t es_gdn_deferred_replay_flush_f32(
    float* S,
    const float* q_log,
    const float* k_log,
    const float* v_log,
    const float* g_log,
    const float* b_log,
    float* y_out,
    int n_accepted,
    int H,
    int Dk,
    int Dv,
    es_stream_t stream)
{
    if (!S || !q_log || !k_log || !v_log || !g_log || !b_log ||
        n_accepted < 0 || H <= 0 || Dk <= 0 || (Dk & (Dk - 1)) != 0 || Dk > GDN_MAX_D || Dv <= 0 || Dv > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    if (n_accepted == 0) return ES_OK;
    gdn_deferred_replay_flush_f32_kernel<<<
        dim3((unsigned int)H, (unsigned int)Dv, 1u), (unsigned int)Dk,
        (size_t)Dk * sizeof(float), (cudaStream_t)stream>>>(
        S, q_log, k_log, v_log, g_log, b_log, y_out, n_accepted, H, Dk, Dv);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_tree_spec_conv_verify_f32(
    const float* x_tree,
    const float* conv_state,
    const float* conv_w,
    float* conv_out_tree,
    const float* S_root,
    float* S_tree,
    const float* q_tree,
    const float* k_tree,
    const float* v_tree,
    const float* g_tree,
    const float* b_tree,
    const int32_t* parent_idx,
    float* y_tree,
    int N,
    int C,
    int K,
    int H,
    int Dk,
    int Dv,
    es_stream_t stream)
{
    if (!x_tree || !conv_state || !conv_w || !conv_out_tree || !S_root || !S_tree ||
        !q_tree || !k_tree || !v_tree || !g_tree || !b_tree || !parent_idx || !y_tree ||
        N <= 0 || C <= 0 || K <= 1 || H <= 0 || Dk <= 0 || (Dk & (Dk - 1)) != 0 || Dk > GDN_MAX_D || Dv <= 0 || Dv > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const int64_t c_blocks = ((int64_t)C + 127) / 128;
    if (c_blocks <= 0 || c_blocks > 65535) return ES_ERR_INVALID_ARG;
    gdn_tree_spec_conv_f32_kernel<<<dim3((unsigned int)N, (unsigned int)c_blocks, 1u), 128u, 0, cu_stream>>>(
        x_tree, conv_state, conv_w, parent_idx, conv_out_tree, N, C, K);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    gdn_tree_spec_ssm_verify_f32_kernel<<<
        dim3((unsigned int)H, (unsigned int)Dv, 1u), (unsigned int)Dk,
        (size_t)Dk * sizeof(float), cu_stream>>>(
        S_root, S_tree, q_tree, k_tree, v_tree, g_tree, b_tree, parent_idx, y_tree, N, H, Dk, Dv);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_chunk32_bf16_splitk_wy_f32(
    float* S,
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const float* g_f32,
    const float* b_f32,
    float* y_out,
    int T,
    int H,
    int Dk,
    int Dv,
    es_stream_t stream)
{
    if (!S || !q_bf16 || !k_bf16 || !v_bf16 || !g_f32 || !b_f32 || !y_out ||
        T <= 0 || H <= 0 || Dk <= 0 || Dk > GDN_MAX_D || Dv <= 0 || Dv > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    gdn_chunk32_bf16_splitk_wy_kernel<<<
        dim3((unsigned int)H, (unsigned int)Dv, 1u), GDN_W3_CHUNK32, 0, (cudaStream_t)stream>>>(
        S,
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_bf16),
        g_f32, b_f32, y_out, T, H, Dk, Dv);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_per_key_channel_decay_pdl_f32(
    float* S,
    const float* q,
    const float* k,
    const float* v,
    const float* g_kc,
    const float* beta,
    float* y_out,
    int H,
    int Dk,
    int Dv,
    es_stream_t stream)
{
    if (!S || !q || !k || !v || !g_kc || !beta || !y_out ||
        H <= 0 || Dk <= 0 || (Dk & (Dk - 1)) != 0 || Dk > GDN_MAX_D || Dv <= 0 || Dv > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    cudaError_t err = gdn_launch_kernel_pdl(
        gdn_per_key_channel_decay_pdl_f32_kernel,
        dim3((unsigned int)H, (unsigned int)Dv, 1u),
        dim3((unsigned int)Dk, 1u, 1u),
        (size_t)Dk * sizeof(float),
        (cudaStream_t)stream,
        S, q, k, v, g_kc, beta, y_out, H, Dk, Dv);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
