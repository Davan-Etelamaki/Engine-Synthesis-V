#include "gdn_common.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kTreeMaxNodes = 32;
static constexpr int kTreeMaxDk = 128;
static constexpr int kConvWidth = 4;
static constexpr int kConvStateTaps = 3;
static constexpr int kNumPosBuckets = 6;

__device__ __forceinline__ float gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ int position_to_log_bucket(int32_t pos) {
    if (pos < 32) return 0;      // 0 - 31
    if (pos < 128) return 1;     // 32 - 127
    if (pos < 512) return 2;     // 128 - 511
    if (pos < 2048) return 3;    // 512 - 2047
    if (pos < 8192) return 4;    // 2K - 8K
    return 5;                    // 8K+
}

// ============================================================================
// Kernel 1: 3-Shuffle Ancestor Tree Causal Depthwise Conv1d (K = 4)
// - Computes 3 ancestor indices of every tree node r in [0, T) in 3 warp shuffles.
// - Negative ancestor indices (-1, -2, -3) read directly from committed conv_state;
//   non-negative indices read from tree in_proj rows. Zero conv_state mutation.
// ============================================================================

__global__ void gdn_euler_tree_conv1d_f32_kernel(
    const float* __restrict__ in_proj,      // [bsz, T, channels]
    const float* __restrict__ conv_state,   // [bsz, 3, channels] (tap 2 = -1, tap 1 = -2, tap 0 = -3)
    const float* __restrict__ conv_weight,  // [channels, 4] (w0=oldest -3, w1=-2, w2=-1, w3=current)
    const float* __restrict__ conv_bias,    // [channels] optional
    const int32_t* __restrict__ parent,     // [bsz, T] (-1 for root)
    float* __restrict__ out_conv,           // [bsz, T, channels]
    int32_t tree_size,
    int32_t channels,
    int32_t apply_silu)
{
    const int c_block = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_anc[kTreeMaxNodes][kConvStateTaps];

    // Warp 0 resolves all 3 ancestors for every tree node r in 3 shuffle steps.
    if (warp_id == 0) {
        const int32_t* p_row = parent + static_cast<size_t>(b) * tree_size;
        const int32_t p = (lane < tree_size) ? p_row[lane] : -1;

        int32_t anc0 = p;
        int32_t prev = anc0;
        int32_t next_p = __shfl_sync(0xFFFFFFFFu, p, (prev >= 0) ? prev : 0);
        int32_t anc1 = (prev >= 0) ? next_p : (prev - 1);

        prev = anc1;
        next_p = __shfl_sync(0xFFFFFFFFu, p, (prev >= 0) ? prev : 0);
        int32_t anc2 = (prev >= 0) ? next_p : (prev - 1);

        if (lane < tree_size) {
            s_anc[lane][0] = anc0;  // lag 1 (-1 -> conv_state[2])
            s_anc[lane][1] = anc1;  // lag 2 (-2 -> conv_state[1])
            s_anc[lane][2] = anc2;  // lag 3 (-3 -> conv_state[0])
        }
    }
    __syncthreads();

    const int ch = c_block * static_cast<int>(blockDim.x) + tid;
    if (ch >= channels) return;

    const float* w_ptr = conv_weight + static_cast<size_t>(ch) * kConvWidth;
    const float w0 = w_ptr[0];
    const float w1 = w_ptr[1];
    const float w2 = w_ptr[2];
    const float w3 = w_ptr[3];
    const float bias = (conv_bias != nullptr) ? conv_bias[ch] : 0.0f;

    const float* state_b = conv_state + static_cast<size_t>(b) * kConvStateTaps * channels;
    const float st0 = state_b[0 * channels + ch];  // index -3
    const float st1 = state_b[1 * channels + ch];  // index -2
    const float st2 = state_b[2 * channels + ch];  // index -1

    const float* in_b = in_proj + static_cast<size_t>(b) * tree_size * channels;
    float* out_b = out_conv + static_cast<size_t>(b) * tree_size * channels;

    auto fetch_tap = [&](int32_t idx) -> float {
        if (idx >= 0) return in_b[static_cast<size_t>(idx) * channels + ch];
        if (idx == -1) return st2;
        if (idx == -2) return st1;
        return st0;
    };

    for (int r = 0; r < tree_size; ++r) {
        const float x3 = in_b[static_cast<size_t>(r) * channels + ch];
        const float x2 = fetch_tap(s_anc[r][0]);
        const float x1 = fetch_tap(s_anc[r][1]);
        const float x0 = fetch_tap(s_anc[r][2]);

        float y = bias + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        if (apply_silu != 0) {
            y = gdn_silu(y);
        }
        out_b[static_cast<size_t>(r) * channels + ch] = y;
    }
}

// ============================================================================
// Kernel 2: Euler-Tour Tree-Masked WY-Form Speculative Tree Verification (GDN)
// - Ancestor test O(1): anc(c, r) <=> trie_start[c] <= r <= trie_end[c]
// - Shared SMEM builds prefix[T], A[T][T], QKD[T][T] once per (batch, head)
// - Reads base recurrent state H_0 ONCE per d_v column, NEVER mutates H_0
// - Emits exact output O[r, d_v] for all T tree nodes simultaneously
// ============================================================================

struct EulerTreeWySmem {
    float q_buf[kTreeMaxNodes][kTreeMaxDk];  // 16 KiB
    float k_buf[kTreeMaxNodes][kTreeMaxDk];  // 16 KiB
    float A[kTreeMaxNodes][kTreeMaxNodes];   // 4 KiB
    float QKD[kTreeMaxNodes][kTreeMaxNodes]; // 4 KiB
    float prefix[kTreeMaxNodes];             // 128 B
    float exp_prefix[kTreeMaxNodes];         // 128 B
    float beta_buf[kTreeMaxNodes];           // 128 B
    int32_t t_start[kTreeMaxNodes];          // 128 B
    int32_t t_end[kTreeMaxNodes];            // 128 B
};

__global__ void gdn_euler_tree_wy_verify_f32_kernel(
    const float* __restrict__ q,           // [bsz, T, num_k_heads, head_dim_k]
    const float* __restrict__ k,           // [bsz, T, num_k_heads, head_dim_k]
    const float* __restrict__ v,           // [bsz, T, num_v_heads, head_dim_v]
    const float* __restrict__ g,           // [bsz, T, num_v_heads] (log-decay <= 0)
    const float* __restrict__ beta,        // [bsz, T, num_v_heads] (write gate in (0, 1))
    const float* __restrict__ h0,          // [bsz, num_v_heads, head_dim_k, head_dim_v] (read-only!)
    const int32_t* __restrict__ trie_start,// [bsz, T]
    const int32_t* __restrict__ trie_end,  // [bsz, T]
    float* __restrict__ out,               // [bsz, T, num_v_heads, head_dim_v]
    int32_t tree_size,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim_k,
    int32_t head_dim_v)
{
    __shared__ EulerTreeWySmem smem;

    const int vh = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    const int kh = vh / (num_v_heads / num_k_heads);

    // 1. Load Euler-tour intervals, g, beta into SMEM.
    if (tid < tree_size) {
        smem.t_start[tid] = trie_start[static_cast<size_t>(b) * tree_size + tid];
        smem.t_end[tid] = trie_end[static_cast<size_t>(b) * tree_size + tid];
        smem.beta_buf[tid] = beta[(static_cast<size_t>(b) * tree_size + tid) * num_v_heads + vh];
    }
    __syncthreads();

    // 2. Compute cumulative root-to-node log-decay prefix[r] = sum_{anc(c, r)} g_c.
    if (tid < tree_size) {
        const int r = tid;
        float pref = 0.0f;
        for (int c = 0; c < tree_size; ++c) {
            if (smem.t_start[c] <= r && r <= smem.t_end[c]) {
                pref += g[(static_cast<size_t>(b) * tree_size + c) * num_v_heads + vh];
            }
        }
        smem.prefix[r] = pref;
        smem.exp_prefix[r] = expf(pref);
    }

    // 3. Cooperatively load Q and K for all T tree nodes into SMEM.
    const int total_qk = tree_size * head_dim_k;
    for (int idx = tid; idx < total_qk; idx += nthreads) {
        const int r = idx / head_dim_k;
        const int d = idx - r * head_dim_k;
        const size_t qk_off =
            ((static_cast<size_t>(b) * tree_size + r) * num_k_heads + kh) * head_dim_k + d;
        smem.q_buf[r][d] = q[qk_off];
        smem.k_buf[r][d] = k[qk_off];
    }
    __syncthreads();

    // 4. Build T x T tree-masked matrices A[r, c] and QKD[r, c] in parallel.
    const int total_pairs = tree_size * tree_size;
    for (int idx = tid; idx < total_pairs; idx += nthreads) {
        const int r = idx / tree_size;
        const int c = idx - r * tree_size;
        const bool is_anc = (smem.t_start[c] <= r && r <= smem.t_end[c]);
        if (is_anc) {
            const float decay = expf(smem.prefix[r] - smem.prefix[c]);
            float kk = 0.0f;
            float qk = 0.0f;
            for (int d = 0; d < head_dim_k; ++d) {
                const float kc = smem.k_buf[c][d];
                kk = fmaf(smem.k_buf[r][d], kc, kk);
                qk = fmaf(smem.q_buf[r][d], kc, qk);
            }
            smem.A[r][c] = (r != c) ? (smem.beta_buf[r] * decay * kk) : 0.0f;
            smem.QKD[r][c] = decay * qk;
        } else {
            smem.A[r][c] = 0.0f;
            smem.QKD[r][c] = 0.0f;
        }
    }
    __syncthreads();

    // 5. Each thread processes value columns d_v in parallel:
    //    Single read of base state H_0[:, d_v] into registers; zero H_0 writes.
    const float* h0_head =
        h0 + (static_cast<size_t>(b) * num_v_heads + vh) * head_dim_k * head_dim_v;

    for (int dv = tid; dv < head_dim_v; dv += nthreads) {
        float h_col[kTreeMaxDk];
        for (int dk = 0; dk < head_dim_k; ++dk) {
            h_col[dk] = h0_head[static_cast<size_t>(dk) * head_dim_v + dv];
        }

        // Forward-substitute u[0..T-1] along the DFS tree order.
        float u[kTreeMaxNodes];
        for (int r = 0; r < tree_size; ++r) {
            float kh0 = 0.0f;
            for (int dk = 0; dk < head_dim_k; ++dk) {
                kh0 = fmaf(smem.k_buf[r][dk], h_col[dk], kh0);
            }
            const float vr =
                v[((static_cast<size_t>(b) * tree_size + r) * num_v_heads + vh) * head_dim_v + dv];
            float rhs = smem.beta_buf[r] * (vr - smem.exp_prefix[r] * kh0);
            for (int c = 0; c < r; ++c) {
                rhs = fmaf(-smem.A[r][c], u[c], rhs);
            }
            u[r] = rhs;
        }

        // Emit output O[r, d_v] for all T tree nodes simultaneously.
        for (int r = 0; r < tree_size; ++r) {
            float qh0 = 0.0f;
            for (int dk = 0; dk < head_dim_k; ++dk) {
                qh0 = fmaf(smem.q_buf[r][dk], h_col[dk], qh0);
            }
            float acc = smem.exp_prefix[r] * qh0;
            for (int c = 0; c <= r; ++c) {
                acc = fmaf(smem.QKD[r][c], u[c], acc);
            }
            out[((static_cast<size_t>(b) * tree_size + r) * num_v_heads + vh) * head_dim_v + dv] =
                acc;
        }
    }
}

// ============================================================================
// Kernel 3: Live GDN/KDA Decay, Half-Life & Recurrent State RMS Telemetry
//           + Static Baseline Retention Lambda Audit
// ============================================================================

__global__ void gdn_decay_halflife_telemetry_f32_kernel(
    const float* __restrict__ a_log,            // [num_heads]
    const float* __restrict__ dt_bias,          // [num_heads]
    const float* __restrict__ in_proj_a,        // [num_tokens, num_heads] (optional if num_tokens==0)
    const float* __restrict__ in_proj_b,        // [num_tokens, num_heads] (optional if num_tokens==0)
    const int32_t* __restrict__ token_pos,      // [num_tokens] (optional)
    const float* __restrict__ state,            // [num_heads, head_dim_k, head_dim_v] (optional)
    int32_t state_pos,
    float* __restrict__ out_lambda_static,      // [num_heads]
    float* __restrict__ out_beta_open,          // [num_heads]
    float* __restrict__ out_g_mean,             // [num_heads]
    float* __restrict__ out_half_life,          // [num_heads]
    float* __restrict__ out_state_rms,          // [num_heads]
    float* __restrict__ out_bucket_rms_sum,     // [num_heads * 6] optional (accumulated)
    uint32_t* __restrict__ out_bucket_rms_cnt,  // [num_heads * 6] optional (accumulated)
    float* __restrict__ out_bucket_beta_sum,    // [num_heads * 6] optional (accumulated)
    float* __restrict__ out_bucket_g_sum,       // [num_heads * 6] optional (accumulated)
    uint32_t* __restrict__ out_bucket_tok_cnt,  // [num_heads * 6] optional (accumulated)
    int32_t num_heads,
    int32_t num_tokens,
    int32_t head_dim_k,
    int32_t head_dim_v)
{
    const int h = static_cast<int>(blockIdx.x);
    if (h >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int nwarps = nthreads >> 5;

    const float a_exp = expf(a_log[h]);
    const float dt_b = dt_bias[h];

    // 1. Static zero-input baseline retention lambda_0 = exp(-exp(A_log) * softplus(dt_bias)).
    if (tid == 0 && out_lambda_static != nullptr) {
        const float g0 = -a_exp * gdn_softplus(dt_b);
        out_lambda_static[h] = expf(g0);
    }

    __shared__ double sh_buf0[8];
    __shared__ double sh_buf1[8];
    __shared__ double sh_bkt_beta[kNumPosBuckets];
    __shared__ double sh_bkt_g[kNumPosBuckets];
    __shared__ uint32_t sh_bkt_cnt[kNumPosBuckets];

    if (tid < kNumPosBuckets) {
        sh_bkt_beta[tid] = 0.0;
        sh_bkt_g[tid] = 0.0;
        sh_bkt_cnt[tid] = 0u;
    }
    __syncthreads();

    // 2. Live token beta_open, dynamic g_mean, and half_life = ln(2) / |g_mean|.
    double local_beta = 0.0;
    double local_g = 0.0;

    if (num_tokens > 0 && in_proj_a != nullptr && in_proj_b != nullptr) {
        for (int t = tid; t < num_tokens; t += nthreads) {
            const size_t idx = static_cast<size_t>(t) * num_heads + h;
            const float beta_t = gdn_sigmoid(in_proj_b[idx]);
            const float g_t = -a_exp * gdn_softplus(in_proj_a[idx] + dt_b);
            local_beta += static_cast<double>(beta_t);
            local_g += static_cast<double>(g_t);

            if (token_pos != nullptr &&
                (out_bucket_beta_sum != nullptr || out_bucket_g_sum != nullptr ||
                 out_bucket_tok_cnt != nullptr)) {
                const int bkt = position_to_log_bucket(token_pos[t]);
                atomicAdd(&sh_bkt_beta[bkt], static_cast<double>(beta_t));
                atomicAdd(&sh_bkt_g[bkt], static_cast<double>(g_t));
                atomicAdd(&sh_bkt_cnt[bkt], 1u);
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_beta += __shfl_xor_sync(0xFFFFFFFFu, local_beta, mask);
        local_g += __shfl_xor_sync(0xFFFFFFFFu, local_g, mask);
    }
    if (lane == 0) {
        sh_buf0[warp_id] = local_beta;
        sh_buf1[warp_id] = local_g;
    }
    __syncthreads();

    if (warp_id == 0) {
        double tot_beta = (lane < nwarps) ? sh_buf0[lane] : 0.0;
        double tot_g = (lane < nwarps) ? sh_buf1[lane] : 0.0;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            tot_beta += __shfl_xor_sync(0xFFFFFFFFu, tot_beta, mask);
            tot_g += __shfl_xor_sync(0xFFFFFFFFu, tot_g, mask);
        }
        if (lane == 0) {
            if (num_tokens > 0 && in_proj_a != nullptr && in_proj_b != nullptr) {
                const float bm = static_cast<float>(tot_beta / static_cast<double>(num_tokens));
                const float gm = static_cast<float>(tot_g / static_cast<double>(num_tokens));
                if (out_beta_open != nullptr) out_beta_open[h] = bm;
                if (out_g_mean != nullptr) out_g_mean[h] = gm;
                if (out_half_life != nullptr) {
                    out_half_life[h] = (gm < -1e-6f) ? (0.69314718055994530942f / fabsf(gm)) : 0.0f;
                }
            } else {
                if (out_beta_open != nullptr) out_beta_open[h] = 0.0f;
                if (out_g_mean != nullptr) out_g_mean[h] = 0.0f;
                if (out_half_life != nullptr) out_half_life[h] = 0.0f;
            }
        }
    }

    if (tid < kNumPosBuckets && token_pos != nullptr) {
        const size_t bkt_off = static_cast<size_t>(h) * kNumPosBuckets + tid;
        if (sh_bkt_cnt[tid] > 0u) {
            if (out_bucket_beta_sum != nullptr) {
                out_bucket_beta_sum[bkt_off] += static_cast<float>(sh_bkt_beta[tid]);
            }
            if (out_bucket_g_sum != nullptr) {
                out_bucket_g_sum[bkt_off] += static_cast<float>(sh_bkt_g[tid]);
            }
            if (out_bucket_tok_cnt != nullptr) {
                out_bucket_tok_cnt[bkt_off] += sh_bkt_cnt[tid];
            }
        }
    }
    __syncthreads();

    // 3. Recurrent state energy RMS(S_h) = sqrt((1 / (dk * dv)) * sum S^2) in FP64.
    if (state != nullptr && head_dim_k > 0 && head_dim_v > 0) {
        const size_t state_elems = static_cast<size_t>(head_dim_k) * head_dim_v;
        const float* s_ptr = state + static_cast<size_t>(h) * state_elems;
        double local_sq = 0.0;
        for (size_t idx = static_cast<size_t>(tid); idx < state_elems;
             idx += static_cast<size_t>(nthreads)) {
            const double sv = static_cast<double>(s_ptr[idx]);
            local_sq += sv * sv;
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, mask);
        }
        if (lane == 0) sh_buf0[warp_id] = local_sq;
        __syncthreads();

        if (warp_id == 0) {
            double tot_sq = (lane < nwarps) ? sh_buf0[lane] : 0.0;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                tot_sq += __shfl_xor_sync(0xFFFFFFFFu, tot_sq, mask);
            }
            if (lane == 0) {
                const float rms =
                    static_cast<float>(sqrt(tot_sq / static_cast<double>(state_elems)));
                if (out_state_rms != nullptr) {
                    out_state_rms[h] = rms;
                }
                const int bkt = position_to_log_bucket(state_pos);
                const size_t bkt_off = static_cast<size_t>(h) * kNumPosBuckets + bkt;
                if (out_bucket_rms_sum != nullptr) {
                    out_bucket_rms_sum[bkt_off] += rms;
                }
                if (out_bucket_rms_cnt != nullptr) {
                    out_bucket_rms_cnt[bkt_off] += 1u;
                }
            }
        }
    } else if (tid == 0 && out_state_rms != nullptr) {
        out_state_rms[h] = 0.0f;
    }
}

// ============================================================================
// Kernel 4 & 5: Strahler Heavy-Child-Last DFS Tree GDN Verify + Path Commit
// ============================================================================

constexpr int ST_MAX_NODES    = 16;
constexpr int ST_MAX_STACK    = 3;  // <= 3 saved copies + 1 active copy = 4 states for N <= 16
constexpr int ST_V_TILE       = 32;
constexpr int ST_V_VEC4       = 8;  // 8 threads x 4 cols = 32 v-cols per CTA
constexpr int ST_K_THREADS    = 32; // 8 x 32 = 256 threads (8 warps)
constexpr int ST_K_PER_THREAD = GDN_MAX_D / ST_K_THREADS;  // 4 k-rows/thread
constexpr int ST_NUM_WARPS    = (ST_V_VEC4 * ST_K_THREADS) / 32;  // 8 warps

__device__ __forceinline__ float st_warp_sum4_hi(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    return (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
}

__device__ __forceinline__ void st_load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

__device__ __forceinline__ void st_store_conv4_h2(half* ptr, half2 h0, half2 h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&h0);
        raw.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(ptr) = raw;
    } else {
        ptr[0] = __low2half(h0);
        ptr[1] = __high2half(h0);
        ptr[2] = __low2half(h1);
        ptr[3] = __high2half(h1);
    }
}

__device__ __forceinline__ float st_conv4_dot_f32(
    half2 c0, half2 c1, half2 w0, half2 w1, float bias)
{
    float2 fc0 = __half22float2(c0);
    float2 fc1 = __half22float2(c1);
    float2 fw0 = __half22float2(w0);
    float2 fw1 = __half22float2(w1);
    return ((fc0.x * fw0.x + fc0.y * fw0.y) + (fc1.x * fw1.x + fc1.y * fw1.y)) + bias;
}

__device__ __forceinline__ float st_conv4_shift_dot_f32(
    half2& c0, half2& c1, half2 w0, half2 w1, half x_new, float bias)
{
    c0 = __halves2half2(__high2half(c0), __low2half(c1));
    c1 = __halves2half2(__high2half(c1), x_new);
    return st_conv4_dot_f32(c0, c1, w0, w1, bias);
}

__device__ __forceinline__ void st_build_tree_conv4(
    half2 init0, half2 init1,
    const half* qkv, int conv_dim, int ch,
    int u, int p1, int p2, int p3,
    half2& out0, half2& out1)
{
    half xu = qkv[(int64_t)u * conv_dim + ch];
    if (p1 < 0) {
        out0 = __halves2half2(__high2half(init0), __low2half(init1));
        out1 = __halves2half2(__high2half(init1), xu);
    } else if (p2 < 0) {
        half x1 = qkv[(int64_t)p1 * conv_dim + ch];
        out0 = init1;
        out1 = __halves2half2(x1, xu);
    } else if (p3 < 0) {
        half x1 = qkv[(int64_t)p1 * conv_dim + ch];
        half x2 = qkv[(int64_t)p2 * conv_dim + ch];
        out0 = __halves2half2(__high2half(init1), x2);
        out1 = __halves2half2(x1, xu);
    } else {
        half x1 = qkv[(int64_t)p1 * conv_dim + ch];
        half x2 = qkv[(int64_t)p2 * conv_dim + ch];
        half x3 = qkv[(int64_t)p3 * conv_dim + ch];
        out0 = __halves2half2(x3, x2);
        out1 = __halves2half2(x1, xu);
    }
}

template <typename SsmT>
__device__ __forceinline__ void st_load_ssm4(const SsmT* ptr, float out[4]);

template <>
__device__ __forceinline__ void st_load_ssm4<float>(const float* ptr, float out[4]) {
    float4 v = *reinterpret_cast<const float4*>(ptr);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <>
__device__ __forceinline__ void st_load_ssm4<half>(const half* ptr, float out[4]) {
    uint2 pkt = *reinterpret_cast<const uint2*>(ptr);
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

template <typename SsmT>
__device__ __forceinline__ float st_load_ssm1(const SsmT* ptr);

template <>
__device__ __forceinline__ float st_load_ssm1<float>(const float* ptr) { return *ptr; }

template <>
__device__ __forceinline__ float st_load_ssm1<half>(const half* ptr) { return __half2float(*ptr); }

template <typename SsmT>
__device__ __forceinline__ void st_store_ssm4(SsmT* ptr, const float in[4]);

template <>
__device__ __forceinline__ void st_store_ssm4<float>(float* ptr, const float in[4]) {
    *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
}

template <>
__device__ __forceinline__ void st_store_ssm4<half>(half* ptr, const float in[4]) {
    half2 h0 = __floats2half2_rn(in[0], in[1]);
    half2 h1 = __floats2half2_rn(in[2], in[3]);
    uint2 pkt;
    pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
    pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(ptr) = pkt;
}

template <typename SsmT>
__device__ __forceinline__ void st_store_ssm1(SsmT* ptr, float v);

template <>
__device__ __forceinline__ void st_store_ssm1<float>(float* ptr, float v) { *ptr = v; }

template <>
__device__ __forceinline__ void st_store_ssm1<half>(half* ptr, float v) { *ptr = __float2half_rn(v); }

// Strahler heavy-child-last DFS tree verification kernel:
// - Reads base_ssm_state / base_conv_state read-only (0 intermediate HBM state writes).
// - Keeps active state in registers (s_reg[4][4]) + up to 3 saved copies in dynamic SMEM.
// - Writes per-node outputs out[node, vh, dv] and optionally captures keep_{qkv,a,b} + conv_hist_init.
// grid = (vh, ceil(dv / 32), 1), block = (8, 32, 1) = 256 threads.
template <typename SsmT>
__global__ __launch_bounds__(256, 1) void gdn_tree_verify_strahler_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const half* __restrict__ base_conv_state,
    const SsmT* __restrict__ base_ssm_state,
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ parent_idx,
    const int32_t* __restrict__ d_slots,
    int32_t slot_arg,
    half* __restrict__ keep_qkv,
    half* __restrict__ keep_a,
    half* __restrict__ keep_b,
    half* __restrict__ conv_hist_init,
    half* __restrict__ out,
    int32_t num_nodes,
    int32_t kh,
    int32_t dk,
    int32_t vh,
    int32_t dv,
    int32_t gf,
    int32_t slots,
    int32_t layer_idx,
    int32_t k_iters)
{
    gdn_pdl_wait();

    extern __shared__ float sh_state_stack[];

    __shared__ float sh_q[GDN_MAX_D];
    __shared__ float sh_k[GDN_MAX_D];
    __shared__ float sh_vv[ST_V_TILE];
    __shared__ float sh_red[ST_NUM_WARPS * ST_V_TILE];
    __shared__ float sh_warps[2 * ST_NUM_WARPS];
    __shared__ float sh_scalar[2];

    __shared__ int8_t sh_parent[ST_MAX_NODES];
    __shared__ int8_t sh_first_child[ST_MAX_NODES];
    __shared__ int8_t sh_next_sib[ST_MAX_NODES];
    __shared__ int8_t sh_order[ST_MAX_NODES];
    __shared__ int8_t sh_strahler[ST_MAX_NODES];
    __shared__ int8_t sh_subsize[ST_MAX_NODES];
    __shared__ int8_t sh_stk_node[ST_MAX_NODES];
    __shared__ int8_t sh_stk_next_child[ST_MAX_NODES];
    __shared__ int8_t sh_stk_save_slot[ST_MAX_NODES];
    __shared__ int8_t sh_step_node[ST_MAX_NODES];
    __shared__ int8_t sh_step_load[ST_MAX_NODES];
    __shared__ int8_t sh_step_save[ST_MAX_NODES];
    __shared__ int sh_tree_ok;

    const int slot = d_slots ? d_slots[0] : slot_arg;
    if (slot < 0 || slot >= slots || num_nodes <= 0 || num_nodes > ST_MAX_NODES) {
        gdn_pdl_trigger();
        return;
    }

    const int h  = blockIdx.x;
    const int vt = blockIdx.y;
    const int kg = h / gf;
    const int tx = threadIdx.x;                 // 0..7
    const int ty = threadIdx.y;                 // 0..31
    const int tid = ty * ST_V_VEC4 + tx;        // 0..255
    const int lane = tid & 31;
    const int warp_id = tid >> 5;               // 0..7
    const int j_base = vt * ST_V_TILE + (tx << 2);
    const int j_conv = vt * ST_V_TILE + tid;

    const bool v_any_active  = (j_base < dv);
    const bool v_full4       = (j_base + 3 < dv);
    const bool qk_active     = (tid < dk);
    const bool v_conv_active = (tid < ST_V_TILE) && (j_conv < dv);
    const bool qk_writer     = qk_active && (vt == 0) && (h == kg * gf);

    if (tid < num_nodes) {
        sh_parent[tid] = (int8_t)parent_idx[tid];
    }
    __syncthreads();

    // Thread 0 constructs the Strahler heavy-child-last DFS schedule in SMEM.
    if (tid == 0) {
        int ok = (sh_parent[0] == -1) ? 1 : 0;
        for (int u = 1; u < num_nodes && ok; ++u) {
            int p = sh_parent[u];
            if (p < 0 || p >= num_nodes || p == u) ok = 0;
        }
        if (ok) {
            for (int u = 0; u < num_nodes; ++u) {
                sh_first_child[u] = -1;
                sh_next_sib[u] = -1;
            }
            for (int u = num_nodes - 1; u >= 1; --u) {
                int p = sh_parent[u];
                sh_next_sib[u] = sh_first_child[p];
                sh_first_child[p] = (int8_t)u;
            }
            int head = 0, tail = 0;
            sh_order[tail++] = 0;
            while (head < tail && tail <= num_nodes) {
                int u = sh_order[head++];
                for (int c = sh_first_child[u]; c != -1; c = sh_next_sib[c]) {
                    if (tail < num_nodes) {
                        sh_order[tail++] = (int8_t)c;
                    } else {
                        tail = num_nodes + 1;
                        break;
                    }
                }
            }
            if (tail != num_nodes) {
                ok = 0;
            } else {
                for (int idx = num_nodes - 1; idx >= 0; --idx) {
                    int u = sh_order[idx];
                    int sub = 1;
                    int max_s = -1;
                    int cnt_max = 0;
                    int heavy = -1;
                    int heavy_sub = -1;
                    int tail_c = -1;
                    for (int c = sh_first_child[u]; c != -1; c = sh_next_sib[c]) {
                        int cs = sh_strahler[c];
                        int cz = sh_subsize[c];
                        sub += cz;
                        if (cs > max_s) {
                            max_s = cs;
                            cnt_max = 1;
                            heavy = c;
                            heavy_sub = cz;
                        } else if (cs == max_s) {
                            cnt_max++;
                            if (cz > heavy_sub) {
                                heavy = c;
                                heavy_sub = cz;
                            }
                        }
                        tail_c = c;
                    }
                    sh_subsize[u] = (int8_t)sub;
                    if (heavy == -1) {
                        sh_strahler[u] = 0;
                    } else {
                        sh_strahler[u] = (int8_t)((cnt_max >= 2) ? (max_s + 1) : max_s);
                        if (heavy != tail_c) {
                            int prev = -1;
                            for (int c = sh_first_child[u]; c != -1; c = sh_next_sib[c]) {
                                if (c == heavy) break;
                                prev = c;
                            }
                            if (prev == -1) {
                                sh_first_child[u] = sh_next_sib[heavy];
                            } else {
                                sh_next_sib[prev] = sh_next_sib[heavy];
                            }
                            sh_next_sib[tail_c] = (int8_t)heavy;
                            sh_next_sib[heavy] = -1;
                        }
                    }
                }

                int top = 0;
                int sp = 0;
                int step = 0;
                auto enter_node = [&](int8_t u, int8_t load_slot) {
                    int8_t fc = sh_first_child[u];
                    bool has_child = (fc != -1);
                    bool multi_child = has_child && (sh_next_sib[fc] != -1);
                    int8_t my_save = multi_child ? (int8_t)(sp++) : (int8_t)-1;
                    if (sp > ST_MAX_STACK) {
                        ok = 0;
                        my_save = -1;
                    }
                    sh_step_node[step] = u;
                    sh_step_load[step] = load_slot;
                    sh_step_save[step] = my_save;
                    step++;
                    if (has_child) {
                        sh_stk_node[top] = u;
                        sh_stk_next_child[top] = fc;
                        sh_stk_save_slot[top] = my_save;
                        top++;
                    }
                };
                enter_node(0, -1);
                while (top > 0 && ok) {
                    int k = top - 1;
                    int8_t u = sh_stk_node[k];
                    int8_t c = sh_stk_next_child[k];
                    int8_t p_slot = sh_stk_save_slot[k];
                    int8_t next_c = sh_next_sib[c];
                    int8_t c_load = (c == sh_first_child[u]) ? (int8_t)-1 : p_slot;
                    if (next_c == -1) {
                        top--;
                        if (p_slot >= 0) sp--;
                    } else {
                        sh_stk_next_child[k] = next_c;
                    }
                    enter_node(c, c_load);
                }
                if (step != num_nodes) ok = 0;
            }
        }
        sh_tree_ok = ok;
    }
    __syncthreads();

    if (!sh_tree_ok) {
        gdn_pdl_trigger();
        return;
    }

    const int conv_dim = 2 * kh * dk + vh * dv;
    const int64_t conv_per_ls = (int64_t)conv_dim * GDN_K;
    const int64_t ssm_per_ls  = (int64_t)vh * dk * dv;
    const int64_t ls = (int64_t)layer_idx * slots + slot;

    const int cvc = v_col(h, j_conv, kh, dk, dv);
    const int qci = q_col(kg, tid, kh, dk);
    const int kci = k_col(kg, tid, kh, dk);

    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 cq0 = __float2half2_rn(0.0f), cq1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);
    half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
    half2 wq0 = __float2half2_rn(0.0f), wq1 = __float2half2_rn(0.0f);
    half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
    float bv = 0.0f, bq = 0.0f, bk = 0.0f;

    const half* src_conv = base_conv_state + ls * conv_per_ls;
    if (v_conv_active) {
        st_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(conv_b[cvc]);
        st_load_conv4_h2(src_conv + (int64_t)cvc * GDN_K, cv0, cv1);
        if (conv_hist_init) {
            half* dst = conv_hist_init + (int64_t)cvc * 3;
            dst[0] = __high2half(cv0);
            dst[1] = __low2half(cv1);
            dst[2] = __high2half(cv1);
        }
        if (keep_qkv && keep_qkv != qkv) {
            for (int u = 0; u < num_nodes; ++u) {
                keep_qkv[(int64_t)u * conv_dim + cvc] = qkv[(int64_t)u * conv_dim + cvc];
            }
        }
    }
    if (qk_active) {
        st_load_conv4_h2(conv_w + (int64_t)qci * GDN_K, wq0, wq1);
        st_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) {
            bq = __half2float(conv_b[qci]);
            bk = __half2float(conv_b[kci]);
        }
        st_load_conv4_h2(src_conv + (int64_t)qci * GDN_K, cq0, cq1);
        st_load_conv4_h2(src_conv + (int64_t)kci * GDN_K, ck0, ck1);
        if (qk_writer) {
            if (conv_hist_init) {
                half* dq = conv_hist_init + (int64_t)qci * 3;
                dq[0] = __high2half(cq0);
                dq[1] = __low2half(cq1);
                dq[2] = __high2half(cq1);
                half* dk_dst = conv_hist_init + (int64_t)kci * 3;
                dk_dst[0] = __high2half(ck0);
                dk_dst[1] = __low2half(ck1);
                dk_dst[2] = __high2half(ck1);
            }
            if (keep_qkv && keep_qkv != qkv) {
                for (int u = 0; u < num_nodes; ++u) {
                    keep_qkv[(int64_t)u * conv_dim + qci] = qkv[(int64_t)u * conv_dim + qci];
                    keep_qkv[(int64_t)u * conv_dim + kci] = qkv[(int64_t)u * conv_dim + kci];
                }
            }
        }
    }
    if (vt == 0 && tid < num_nodes) {
        if (keep_a && keep_a != a_proj) {
            keep_a[(int64_t)tid * vh + h] = a_proj[(int64_t)tid * vh + h];
        }
        if (keep_b && keep_b != b_proj) {
            keep_b[(int64_t)tid * vh + h] = b_proj[(int64_t)tid * vh + h];
        }
    }

    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if (tid == 0) {
        neg_exp_a_log = -expf(A_log[h]);
        dt_bias_h = dt_bias[h];
    }

    const SsmT* ss_head = base_ssm_state + ls * ssm_per_ls + (int64_t)h * dk * dv;
    constexpr uintptr_t align_mask = (sizeof(SsmT) == 4) ? 15u : 7u;
    const bool vec4_ok = v_any_active && v_full4 && ((dv & 3) == 0) &&
                         (((uintptr_t)ss_head & align_mask) == 0u);

    float s_reg[ST_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < ST_K_PER_THREAD; ++m) {
        s_reg[m][0] = 0.0f;
        s_reg[m][1] = 0.0f;
        s_reg[m][2] = 0.0f;
        s_reg[m][3] = 0.0f;
    }

    if (v_any_active) {
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    st_load_ssm4<SsmT>(ss_head + (int64_t)i * dv + j_base, s_reg[m]);
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    const SsmT* row_s = ss_head + (int64_t)i * dv;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < dv) {
                            s_reg[m][c] = st_load_ssm1<SsmT>(row_s + j_base + c);
                        }
                    }
                }
            }
        }
    }

    const float q_scale = rsqrtf((float)dk);
    const int64_t out_row_dim = (int64_t)vh * dv;

    #pragma unroll 1
    for (int s = 0; s < num_nodes; ++s) {
        const int u = (int)sh_step_node[s];
        const int load_slot = (int)sh_step_load[s];
        const int save_slot = (int)sh_step_save[s];

        if (load_slot >= 0 && v_any_active) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                if (m < k_iters) {
                    size_t base_idx = ((size_t)load_slot * (size_t)k_iters + (size_t)m) * 1024u;
                    s_reg[m][0] = sh_state_stack[base_idx + 0 * 256u + (size_t)tid];
                    s_reg[m][1] = sh_state_stack[base_idx + 1 * 256u + (size_t)tid];
                    s_reg[m][2] = sh_state_stack[base_idx + 2 * 256u + (size_t)tid];
                    s_reg[m][3] = sh_state_stack[base_idx + 3 * 256u + (size_t)tid];
                }
            }
        }

        const int p1 = (int)sh_parent[u];
        const int p2 = (p1 >= 0) ? (int)sh_parent[p1] : -1;
        const int p3 = (p2 >= 0) ? (int)sh_parent[p2] : -1;

        if (tid < ST_V_TILE) {
            float vv = 0.0f;
            if (v_conv_active) {
                half2 cur_v0, cur_v1;
                st_build_tree_conv4(cv0, cv1, qkv, conv_dim, cvc, u, p1, p2, p3, cur_v0, cur_v1);
                vv = silu_f(st_conv4_dot_f32(cur_v0, cur_v1, wv0, wv1, bv));
            }
            sh_vv[tid] = vv;
        }

        float qv = 0.0f;
        float kv = 0.0f;
        if (qk_active) {
            half2 cur_q0, cur_q1, cur_k0, cur_k1;
            st_build_tree_conv4(cq0, cq1, qkv, conv_dim, qci, u, p1, p2, p3, cur_q0, cur_q1);
            st_build_tree_conv4(ck0, ck1, qkv, conv_dim, kci, u, p1, p2, p3, cur_k0, cur_k1);
            qv = silu_f(st_conv4_dot_f32(cur_q0, cur_q1, wq0, wq1, bq));
            kv = silu_f(st_conv4_dot_f32(cur_k0, cur_k1, wk0, wk1, bk));
        }

        float q2 = qv * qv;
        float k2 = kv * kv;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
        }
        if (lane == 0) {
            sh_warps[warp_id] = q2;
            sh_warps[ST_NUM_WARPS + warp_id] = k2;
        }
        if (tid == 0) {
            float a_in = __half2float(a_proj[(int64_t)u * vh + h]);
            float b_in = __half2float(b_proj[(int64_t)u * vh + h]);
            float g = neg_exp_a_log * softplus_f(a_in + dt_bias_h);
            sh_scalar[0] = expf(g);
            sh_scalar[1] = sigmoid_f(b_in);
        }
        __syncthreads();

        if (qk_active) {
            float qn = (sh_warps[0] + sh_warps[1]) + (sh_warps[2] + sh_warps[3])
                     + (sh_warps[4] + sh_warps[5]) + (sh_warps[6] + sh_warps[7]);
            float kn = (sh_warps[8] + sh_warps[9]) + (sh_warps[10] + sh_warps[11])
                     + (sh_warps[12] + sh_warps[13]) + (sh_warps[14] + sh_warps[15]);
            sh_q[tid] = (qv * rsqrtf(qn + 1e-6f)) * q_scale;
            sh_k[tid] = kv * rsqrtf(kn + 1e-6f);
        }
        __syncthreads();

        const float decay = sh_scalar[0];
        const float beta  = sh_scalar[1];

        float vp0 = 0.0f, vp1 = 0.0f, vp2 = 0.0f, vp3 = 0.0f;
        if (v_any_active) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    float ki = sh_k[i];
                    s_reg[m][0] *= decay;
                    s_reg[m][1] *= decay;
                    s_reg[m][2] *= decay;
                    s_reg[m][3] *= decay;
                    vp0 = fmaf(s_reg[m][0], ki, vp0);
                    vp1 = fmaf(s_reg[m][1], ki, vp1);
                    vp2 = fmaf(s_reg[m][2], ki, vp2);
                    vp3 = fmaf(s_reg[m][3], ki, vp3);
                }
            }
        }
        sh_red[warp_id * ST_V_TILE + (tx << 2) + (ty & 3)] =
            st_warp_sum4_hi(vp0, vp1, vp2, vp3, lane);
        __syncthreads();

        float delta0, delta1, delta2, delta3;
        {
            const int c0 = (tx << 2);
            float p0 = ((sh_red[0 * ST_V_TILE + c0 + 0] + sh_red[1 * ST_V_TILE + c0 + 0])
                      + (sh_red[2 * ST_V_TILE + c0 + 0] + sh_red[3 * ST_V_TILE + c0 + 0]))
                     + ((sh_red[4 * ST_V_TILE + c0 + 0] + sh_red[5 * ST_V_TILE + c0 + 0])
                      + (sh_red[6 * ST_V_TILE + c0 + 0] + sh_red[7 * ST_V_TILE + c0 + 0]));
            float p1 = ((sh_red[0 * ST_V_TILE + c0 + 1] + sh_red[1 * ST_V_TILE + c0 + 1])
                      + (sh_red[2 * ST_V_TILE + c0 + 1] + sh_red[3 * ST_V_TILE + c0 + 1]))
                     + ((sh_red[4 * ST_V_TILE + c0 + 1] + sh_red[5 * ST_V_TILE + c0 + 1])
                      + (sh_red[6 * ST_V_TILE + c0 + 1] + sh_red[7 * ST_V_TILE + c0 + 1]));
            float p2 = ((sh_red[0 * ST_V_TILE + c0 + 2] + sh_red[1 * ST_V_TILE + c0 + 2])
                      + (sh_red[2 * ST_V_TILE + c0 + 2] + sh_red[3 * ST_V_TILE + c0 + 2]))
                     + ((sh_red[4 * ST_V_TILE + c0 + 2] + sh_red[5 * ST_V_TILE + c0 + 2])
                      + (sh_red[6 * ST_V_TILE + c0 + 2] + sh_red[7 * ST_V_TILE + c0 + 2]));
            float p3 = ((sh_red[0 * ST_V_TILE + c0 + 3] + sh_red[1 * ST_V_TILE + c0 + 3])
                      + (sh_red[2 * ST_V_TILE + c0 + 3] + sh_red[3 * ST_V_TILE + c0 + 3]))
                     + ((sh_red[4 * ST_V_TILE + c0 + 3] + sh_red[5 * ST_V_TILE + c0 + 3])
                      + (sh_red[6 * ST_V_TILE + c0 + 3] + sh_red[7 * ST_V_TILE + c0 + 3]));
            delta0 = beta * (sh_vv[c0 + 0] - p0);
            delta1 = beta * (sh_vv[c0 + 1] - p1);
            delta2 = beta * (sh_vv[c0 + 2] - p2);
            delta3 = beta * (sh_vv[c0 + 3] - p3);
        }

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (v_any_active) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    float ki = sh_k[i];
                    float qi = sh_q[i];
                    s_reg[m][0] = fmaf(ki, delta0, s_reg[m][0]);
                    s_reg[m][1] = fmaf(ki, delta1, s_reg[m][1]);
                    s_reg[m][2] = fmaf(ki, delta2, s_reg[m][2]);
                    s_reg[m][3] = fmaf(ki, delta3, s_reg[m][3]);
                    o0 = fmaf(s_reg[m][0], qi, o0);
                    o1 = fmaf(s_reg[m][1], qi, o1);
                    o2 = fmaf(s_reg[m][2], qi, o2);
                    o3 = fmaf(s_reg[m][3], qi, o3);
                }
            }
        }
        __syncthreads();
        sh_red[warp_id * ST_V_TILE + (tx << 2) + (ty & 3)] =
            st_warp_sum4_hi(o0, o1, o2, o3, lane);
        __syncthreads();

        if (v_conv_active) {
            float o_val = ((sh_red[0 * ST_V_TILE + tid] + sh_red[1 * ST_V_TILE + tid])
                         + (sh_red[2 * ST_V_TILE + tid] + sh_red[3 * ST_V_TILE + tid]))
                        + ((sh_red[4 * ST_V_TILE + tid] + sh_red[5 * ST_V_TILE + tid])
                         + (sh_red[6 * ST_V_TILE + tid] + sh_red[7 * ST_V_TILE + tid]));
            out[(int64_t)u * out_row_dim + (int64_t)h * dv + j_conv] = __float2half(o_val);
        }

        if (save_slot >= 0 && v_any_active) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                if (m < k_iters) {
                    size_t base_idx = ((size_t)save_slot * (size_t)k_iters + (size_t)m) * 1024u;
                    sh_state_stack[base_idx + 0 * 256u + (size_t)tid] = s_reg[m][0];
                    sh_state_stack[base_idx + 1 * 256u + (size_t)tid] = s_reg[m][1];
                    sh_state_stack[base_idx + 2 * 256u + (size_t)tid] = s_reg[m][2];
                    sh_state_stack[base_idx + 3 * 256u + (size_t)tid] = s_reg[m][3];
                }
            }
        }

        if (s + 1 < num_nodes) {
            __syncthreads();
        }
    }

    gdn_pdl_trigger();
}

// Single-launch graphable tree path commit kernel:
// Replays ONLY the accepted root-to-leaf node indices accepted_nodes[0..keep-1]
// onto base_ssm_state + base_conv_state in-place.
// grid = (vh, ceil(dv / 32), 1), block = (8, 32, 1) = 256 threads.
template <typename SsmT>
__global__ __launch_bounds__(256, 2) void gdn_tree_keep_commit_kernel(
    const half* __restrict__ keep_qkv,
    const half* __restrict__ keep_a,
    const half* __restrict__ keep_b,
    const half* __restrict__ conv_hist_init,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    half* __restrict__ base_conv_state,
    SsmT* __restrict__ base_ssm_state,
    const int32_t* __restrict__ accepted_nodes,
    const int32_t* __restrict__ d_slots,
    int32_t slot_arg,
    int32_t keep,
    int32_t kh,
    int32_t dk,
    int32_t vh,
    int32_t dv,
    int32_t gf,
    int32_t slots,
    int32_t layer_idx)
{
    gdn_pdl_wait();

    __shared__ float sh_k[GDN_MAX_D];
    __shared__ float sh_vv[ST_V_TILE];
    __shared__ float sh_red_v[ST_NUM_WARPS * ST_V_TILE];
    __shared__ float sh_warps[ST_NUM_WARPS];
    __shared__ float sh_scalar[2];
    __shared__ int32_t sh_acc[ST_MAX_NODES];

    const int slot = d_slots ? d_slots[0] : slot_arg;
    if (slot < 0 || slot >= slots || keep <= 0 || keep > ST_MAX_NODES) {
        gdn_pdl_trigger();
        return;
    }

    const int h  = blockIdx.x;
    const int vt = blockIdx.y;
    const int kg = h / gf;
    const int tx = threadIdx.x;                 // 0..7
    const int ty = threadIdx.y;                 // 0..31
    const int tid = ty * ST_V_VEC4 + tx;        // 0..255
    const int lane = tid & 31;
    const int warp_id = tid >> 5;               // 0..7
    const int j_base = vt * ST_V_TILE + (tx << 2);
    const int j_conv = vt * ST_V_TILE + tid;

    if (tid < keep) {
        sh_acc[tid] = accepted_nodes[tid];
    }
    __syncthreads();

    const bool v_any_active  = (j_base < dv);
    const bool v_full4       = (j_base + 3 < dv);
    const bool k_active      = (tid < dk);
    const bool v_conv_active = (tid < ST_V_TILE) && (j_conv < dv);

    const int conv_dim = 2 * kh * dk + vh * dv;
    const int64_t conv_per_ls = (int64_t)conv_dim * GDN_K;
    const int64_t ssm_per_ls  = (int64_t)vh * dk * dv;
    const int64_t ls = (int64_t)layer_idx * slots + slot;

    const int cvc = v_col(h, j_conv, kh, dk, dv);
    const int kci = k_col(kg, tid, kh, dk);

    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);
    half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
    half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
    float bv = 0.0f, bk = 0.0f;

    if (v_conv_active) {
        st_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(conv_b[cvc]);
        const half* hv = conv_hist_init + (int64_t)cvc * 3;
        cv0 = __halves2half2(__float2half(0.0f), hv[0]);
        cv1 = __halves2half2(hv[1], hv[2]);
    }
    if (k_active) {
        st_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) bk = __half2float(conv_b[kci]);
        const half* hk = conv_hist_init + (int64_t)kci * 3;
        ck0 = __halves2half2(__float2half(0.0f), hk[0]);
        ck1 = __halves2half2(hk[1], hk[2]);
    }

    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if (tid == 0) {
        neg_exp_a_log = -expf(A_log[h]);
        dt_bias_h = dt_bias[h];
    }

    SsmT* ss_head = base_ssm_state + ls * ssm_per_ls + (int64_t)h * dk * dv;
    constexpr uintptr_t align_mask = (sizeof(SsmT) == 4) ? 15u : 7u;
    const bool vec4_ok = v_any_active && v_full4 && ((dv & 3) == 0) &&
                         (((uintptr_t)ss_head & align_mask) == 0u);

    float s_reg[ST_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < ST_K_PER_THREAD; ++m) {
        s_reg[m][0] = 0.0f;
        s_reg[m][1] = 0.0f;
        s_reg[m][2] = 0.0f;
        s_reg[m][3] = 0.0f;
    }

    if (v_any_active) {
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    st_load_ssm4<SsmT>(ss_head + (int64_t)i * dv + j_base, s_reg[m]);
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    const SsmT* row_s = ss_head + (int64_t)i * dv;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < dv) {
                            s_reg[m][c] = st_load_ssm1<SsmT>(row_s + j_base + c);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll 1
    for (int t = 0; t < keep; ++t) {
        const int node = sh_acc[t];
        const half* row = keep_qkv + (int64_t)node * conv_dim;

        if (tid < ST_V_TILE) {
            half xv = v_conv_active ? row[cvc] : __float2half(0.0f);
            float vv = v_conv_active
                ? silu_f(st_conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv))
                : 0.0f;
            sh_vv[tid] = vv;
        }

        float kv = 0.0f;
        if (k_active) {
            kv = silu_f(st_conv4_shift_dot_f32(ck0, ck1, wk0, wk1, row[kci], bk));
        }

        float k2 = kv * kv;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
        }
        if (lane == 0) {
            sh_warps[warp_id] = k2;
        }
        if (tid == 0) {
            float a_in = __half2float(keep_a[(int64_t)node * vh + h]);
            float b_in = __half2float(keep_b[(int64_t)node * vh + h]);
            float g = neg_exp_a_log * softplus_f(a_in + dt_bias_h);
            sh_scalar[0] = expf(g);
            sh_scalar[1] = sigmoid_f(b_in);
        }
        __syncthreads();

        if (k_active) {
            float kn = (sh_warps[0] + sh_warps[1]) + (sh_warps[2] + sh_warps[3])
                     + (sh_warps[4] + sh_warps[5]) + (sh_warps[6] + sh_warps[7]);
            sh_k[tid] = kv * rsqrtf(kn + 1e-6f);
        }
        __syncthreads();

        const float decay = sh_scalar[0];
        const float beta  = sh_scalar[1];

        float vp0 = 0.0f, vp1 = 0.0f, vp2 = 0.0f, vp3 = 0.0f;
        if (v_any_active) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    float ki = sh_k[i];
                    s_reg[m][0] *= decay;
                    s_reg[m][1] *= decay;
                    s_reg[m][2] *= decay;
                    s_reg[m][3] *= decay;
                    vp0 = fmaf(s_reg[m][0], ki, vp0);
                    vp1 = fmaf(s_reg[m][1], ki, vp1);
                    vp2 = fmaf(s_reg[m][2], ki, vp2);
                    vp3 = fmaf(s_reg[m][3], ki, vp3);
                }
            }
        }
        sh_red_v[warp_id * ST_V_TILE + (tx << 2) + (ty & 3)] =
            st_warp_sum4_hi(vp0, vp1, vp2, vp3, lane);
        __syncthreads();

        float delta0, delta1, delta2, delta3;
        {
            const int c0 = (tx << 2);
            float p0 = ((sh_red_v[0 * ST_V_TILE + c0 + 0] + sh_red_v[1 * ST_V_TILE + c0 + 0])
                      + (sh_red_v[2 * ST_V_TILE + c0 + 0] + sh_red_v[3 * ST_V_TILE + c0 + 0]))
                     + ((sh_red_v[4 * ST_V_TILE + c0 + 0] + sh_red_v[5 * ST_V_TILE + c0 + 0])
                      + (sh_red_v[6 * ST_V_TILE + c0 + 0] + sh_red_v[7 * ST_V_TILE + c0 + 0]));
            float p1 = ((sh_red_v[0 * ST_V_TILE + c0 + 1] + sh_red_v[1 * ST_V_TILE + c0 + 1])
                      + (sh_red_v[2 * ST_V_TILE + c0 + 1] + sh_red_v[3 * ST_V_TILE + c0 + 1]))
                     + ((sh_red_v[4 * ST_V_TILE + c0 + 1] + sh_red_v[5 * ST_V_TILE + c0 + 1])
                      + (sh_red_v[6 * ST_V_TILE + c0 + 1] + sh_red_v[7 * ST_V_TILE + c0 + 1]));
            float p2 = ((sh_red_v[0 * ST_V_TILE + c0 + 2] + sh_red_v[1 * ST_V_TILE + c0 + 2])
                      + (sh_red_v[2 * ST_V_TILE + c0 + 2] + sh_red_v[3 * ST_V_TILE + c0 + 2]))
                     + ((sh_red_v[4 * ST_V_TILE + c0 + 2] + sh_red_v[5 * ST_V_TILE + c0 + 2])
                      + (sh_red_v[6 * ST_V_TILE + c0 + 2] + sh_red_v[7 * ST_V_TILE + c0 + 2]));
            float p3 = ((sh_red_v[0 * ST_V_TILE + c0 + 3] + sh_red_v[1 * ST_V_TILE + c0 + 3])
                      + (sh_red_v[2 * ST_V_TILE + c0 + 3] + sh_red_v[3 * ST_V_TILE + c0 + 3]))
                     + ((sh_red_v[4 * ST_V_TILE + c0 + 3] + sh_red_v[5 * ST_V_TILE + c0 + 3])
                      + (sh_red_v[6 * ST_V_TILE + c0 + 3] + sh_red_v[7 * ST_V_TILE + c0 + 3]));
            delta0 = beta * (sh_vv[c0 + 0] - p0);
            delta1 = beta * (sh_vv[c0 + 1] - p1);
            delta2 = beta * (sh_vv[c0 + 2] - p2);
            delta3 = beta * (sh_vv[c0 + 3] - p3);
        }

        if (v_any_active) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    float ki = sh_k[i];
                    s_reg[m][0] = fmaf(ki, delta0, s_reg[m][0]);
                    s_reg[m][1] = fmaf(ki, delta1, s_reg[m][1]);
                    s_reg[m][2] = fmaf(ki, delta2, s_reg[m][2]);
                    s_reg[m][3] = fmaf(ki, delta3, s_reg[m][3]);
                }
            }
        }

        if (t + 1 < keep) {
            __syncthreads();
        }
    }

    if (v_any_active) {
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    st_store_ssm4<SsmT>(ss_head + (int64_t)i * dv + j_base, s_reg[m]);
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < ST_K_PER_THREAD; ++m) {
                int i = ty + m * ST_K_THREADS;
                if (i < dk) {
                    SsmT* row_d = ss_head + (int64_t)i * dv;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < dv) {
                            st_store_ssm1<SsmT>(row_d + j_base + c, s_reg[m][c]);
                        }
                    }
                }
            }
        }
    }

    if (base_conv_state) {
        half* dst_c = base_conv_state + ls * conv_per_ls;
        if (v_conv_active) {
            st_store_conv4_h2(dst_c + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if (vt == 0 && h == kg * gf && k_active) {
            st_store_conv4_h2(dst_c + (int64_t)kci * GDN_K, ck0, ck1);

            const int qci = q_col(kg, tid, kh, dk);
            half nq[GDN_K];
            #pragma unroll
            for (int p = 0; p < GDN_K; ++p) {
                int src_idx = keep - GDN_K + p;
                if (src_idx < 0) {
                    nq[p] = conv_hist_init[(int64_t)qci * 3 + (3 + src_idx)];
                } else {
                    int node = sh_acc[src_idx];
                    nq[p] = keep_qkv[(int64_t)node * conv_dim + qci];
                }
            }
            st_store_conv4_h2(
                dst_c + (int64_t)qci * GDN_K,
                __halves2half2(nq[0], nq[1]),
                __halves2half2(nq[2], nq[3]));
        }
    }

    gdn_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_gdn_euler_tree_conv1d_f32(
    const float* in_proj,
    const float* conv_state,
    const float* conv_weight,
    const float* conv_bias,
    const int32_t* parent,
    float* out_conv,
    int32_t bsz,
    int32_t tree_size,
    int32_t channels,
    int32_t apply_silu,
    es_stream_t stream)
{
    if (!in_proj || !conv_state || !conv_weight || !parent || !out_conv ||
        bsz <= 0 || tree_size <= 0 || tree_size > kTreeMaxNodes || channels <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    const int threads = 128;
    const dim3 grid(
        static_cast<unsigned int>((channels + threads - 1) / threads),
        static_cast<unsigned int>(bsz));
    const dim3 block(static_cast<unsigned int>(threads));

    gdn_euler_tree_conv1d_f32_kernel<<<grid, block, 0,
                                       reinterpret_cast<cudaStream_t>(stream)>>>(
        in_proj,
        conv_state,
        conv_weight,
        conv_bias,
        parent,
        out_conv,
        tree_size,
        channels,
        apply_silu);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_euler_tree_wy_verify_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    const float* h0,
    const int32_t* trie_start,
    const int32_t* trie_end,
    float* out,
    int32_t bsz,
    int32_t tree_size,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim_k,
    int32_t head_dim_v,
    es_stream_t stream)
{
    if (!q || !k || !v || !g || !beta || !h0 || !trie_start || !trie_end || !out ||
        bsz <= 0 || tree_size <= 0 || tree_size > kTreeMaxNodes ||
        num_k_heads <= 0 || num_v_heads <= 0 || (num_v_heads % num_k_heads) != 0 ||
        head_dim_k <= 0 || head_dim_k > kTreeMaxDk || head_dim_v <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<unsigned int>(num_v_heads),
                    static_cast<unsigned int>(bsz));
    const dim3 block(128);

    gdn_euler_tree_wy_verify_f32_kernel<<<grid, block, 0,
                                          reinterpret_cast<cudaStream_t>(stream)>>>(
        q,
        k,
        v,
        g,
        beta,
        h0,
        trie_start,
        trie_end,
        out,
        tree_size,
        num_k_heads,
        num_v_heads,
        head_dim_k,
        head_dim_v);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_decay_halflife_telemetry_f32(
    const float* a_log,
    const float* dt_bias,
    const float* in_proj_a,
    const float* in_proj_b,
    const int32_t* token_pos,
    const float* state,
    int32_t state_pos,
    float* out_lambda_static,
    float* out_beta_open,
    float* out_g_mean,
    float* out_half_life,
    float* out_state_rms,
    float* out_bucket_rms_sum,
    uint32_t* out_bucket_rms_cnt,
    float* out_bucket_beta_sum,
    float* out_bucket_g_sum,
    uint32_t* out_bucket_tok_cnt,
    int32_t num_heads,
    int32_t num_tokens,
    int32_t head_dim_k,
    int32_t head_dim_v,
    es_stream_t stream)
{
    if (!a_log || !dt_bias || num_heads <= 0 || num_tokens < 0 ||
        head_dim_k < 0 || head_dim_v < 0) {
        return ES_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<unsigned int>(num_heads));
    const dim3 block(128);

    gdn_decay_halflife_telemetry_f32_kernel<<<grid, block, 0,
                                              reinterpret_cast<cudaStream_t>(stream)>>>(
        a_log,
        dt_bias,
        in_proj_a,
        in_proj_b,
        token_pos,
        state,
        state_pos,
        out_lambda_static,
        out_beta_open,
        out_g_mean,
        out_half_life,
        out_state_rms,
        out_bucket_rms_sum,
        out_bucket_rms_cnt,
        out_bucket_beta_sum,
        out_bucket_g_sum,
        out_bucket_tok_cnt,
        num_heads,
        num_tokens,
        head_dim_k,
        head_dim_v);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

int es_gdn_tree_verify_strahler_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* parent_idx,
    const int32_t* d_slots,
    int32_t slot,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    void* out,
    int32_t num_nodes,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream)
{
    if (num_nodes <= 0 || num_nodes > ST_MAX_NODES ||
        num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        num_gdn_layers <= 0 || slots <= 0 ||
        layer_idx < 0 || layer_idx >= num_gdn_layers ||
        (!d_slots && (slot < 0 || slot >= slots)) ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0) ||
        !qkv || !conv_w || !base_conv_state || !base_ssm_state ||
        !a_proj || !b_proj || !A_log || !dt_bias || !parent_idx || !out) {
        return (int)ES_ERR_INVALID_ARG;
    }

    const int32_t gf = (group_factor > 0) ? group_factor : (num_v_heads / num_k_heads);
    const int v_tiles = (head_v_dim + ST_V_TILE - 1) / ST_V_TILE;
    const int k_iters = (head_k_dim + ST_K_THREADS - 1) / ST_K_THREADS;
    const int stack_slots = (num_nodes <= 2) ? 0 : ST_MAX_STACK;
    const size_t smem_bytes = (size_t)stack_slots * (size_t)k_iters * 1024u * sizeof(float);

    dim3 grid((unsigned)num_v_heads, (unsigned)v_tiles, 1);
    dim3 block((unsigned)ST_V_VEC4, (unsigned)ST_K_THREADS, 1);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    auto launch_tree = [&](auto kernel, auto ssm_ptr) -> cudaError_t {
        if (smem_bytes > 45056u) {
            cudaError_t attr_err = cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            if (attr_err != cudaSuccess) return attr_err;
        }
        return gdn_launch_kernel_pdl(
            kernel, grid, block, smem_bytes, cu_stream,
            (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
            (const half*)base_conv_state, ssm_ptr,
            (const half*)a_proj, (const half*)b_proj,
            (const float*)A_log, (const float*)dt_bias,
            parent_idx, d_slots, slot,
            (half*)keep_qkv, (half*)keep_a, (half*)keep_b, (half*)conv_hist_init,
            (half*)out, num_nodes,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim,
            gf, slots, layer_idx, k_iters);
    };

    cudaError_t err = state_is_f16
        ? launch_tree(gdn_tree_verify_strahler_kernel<half>, (const half*)base_ssm_state)
        : launch_tree(gdn_tree_verify_strahler_kernel<float>, (const float*)base_ssm_state);

    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_tree_verify_strahler_v2] launch failed: %s\n",
                cudaGetErrorString(err));
        return (int)ES_ERR_CUDA;
    }
    return (int)ES_OK;
}

int es_gdn_tree_keep_commit_v2(
    const void* keep_qkv,
    const void* keep_a,
    const void* keep_b,
    const void* conv_hist_init,
    const void* conv_w,
    const void* conv_b,
    const void* A_log,
    const void* dt_bias,
    void* base_conv_state,
    void* base_ssm_state,
    const int32_t* accepted_nodes,
    const int32_t* d_slots,
    int32_t slot,
    int32_t keep,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream)
{
    if (keep < 0 || keep > ST_MAX_NODES ||
        num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        num_gdn_layers <= 0 || slots <= 0 ||
        layer_idx < 0 || layer_idx >= num_gdn_layers ||
        (!d_slots && (slot < 0 || slot >= slots)) ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (keep == 0) return (int)ES_OK;
    if (!keep_qkv || !keep_a || !keep_b || !conv_hist_init ||
        !conv_w || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state || !accepted_nodes) {
        return (int)ES_ERR_INVALID_ARG;
    }

    const int32_t gf = (group_factor > 0) ? group_factor : (num_v_heads / num_k_heads);
    const int v_tiles = (head_v_dim + ST_V_TILE - 1) / ST_V_TILE;
    dim3 grid((unsigned)num_v_heads, (unsigned)v_tiles, 1);
    dim3 block((unsigned)ST_V_VEC4, (unsigned)ST_K_THREADS, 1);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    cudaError_t err = state_is_f16
        ? gdn_launch_kernel_pdl(
              gdn_tree_keep_commit_kernel<half>, grid, block, 0, cu_stream,
              (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
              (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
              (const float*)A_log, (const float*)dt_bias,
              (half*)base_conv_state, (half*)base_ssm_state,
              accepted_nodes, d_slots, slot, keep,
              num_k_heads, head_k_dim, num_v_heads, head_v_dim,
              gf, slots, layer_idx)
        : gdn_launch_kernel_pdl(
              gdn_tree_keep_commit_kernel<float>, grid, block, 0, cu_stream,
              (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
              (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
              (const float*)A_log, (const float*)dt_bias,
              (half*)base_conv_state, (float*)base_ssm_state,
              accepted_nodes, d_slots, slot, keep,
              num_k_heads, head_k_dim, num_v_heads, head_v_dim,
              gf, slots, layer_idx);

    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_tree_keep_commit_v2] launch failed: %s\n",
                cudaGetErrorString(err));
        return (int)ES_ERR_CUDA;
    }
    return (int)ES_OK;
}

}  // extern "C"
