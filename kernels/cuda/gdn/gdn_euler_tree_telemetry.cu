#include "gdn_euler_tree_common.cuh"

using namespace gdn_euler_internal;

namespace {


static constexpr int kTreeMaxNodes = 32;
static constexpr int kTreeMaxDk = 128;
static constexpr int kConvWidth = 4;
static constexpr int kConvStateTaps = 3;
static constexpr int kNumPosBuckets = 6;

__device__ __forceinline__ float gdn_silu(float x) {
    return __fdividef(x, 1.0f + gdn_euler_ex2_approx(-x * GDN_EULER_LOG2E));
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + gdn_euler_ex2_approx(-x * GDN_EULER_LOG2E));
}

__device__ __forceinline__ float gdn_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(gdn_euler_ex2_approx(x * GDN_EULER_LOG2E));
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
        smem.exp_prefix[r] = gdn_euler_ex2_approx(pref * GDN_EULER_LOG2E);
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
            const float decay = gdn_euler_ex2_approx((smem.prefix[r] - smem.prefix[c]) * GDN_EULER_LOG2E);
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
        // Forward-substitute u[0..T-1] along the DFS tree order, staging thread-private u[r]
        // in out[b, r, vh, dv] before overwriting with final outputs O[b, r, vh, dv].
        const size_t out_base =
            (static_cast<size_t>(b) * tree_size) * num_v_heads * head_dim_v +
            static_cast<size_t>(vh) * head_dim_v + dv;
        const size_t out_row_stride = static_cast<size_t>(num_v_heads) * head_dim_v;
        for (int r = 0; r < tree_size; ++r) {
            float kh0 = 0.0f;
            for (int dk = 0; dk < head_dim_k; ++dk) {
                kh0 = fmaf(smem.k_buf[r][dk],
                           __ldg(&h0_head[static_cast<size_t>(dk) * head_dim_v + dv]), kh0);
            }
            const float vr =
                v[((static_cast<size_t>(b) * tree_size + r) * num_v_heads + vh) * head_dim_v + dv];
            float rhs = smem.beta_buf[r] * (vr - smem.exp_prefix[r] * kh0);
            for (int c = 0; c < r; ++c) {
                rhs = fmaf(-smem.A[r][c], out[out_base + static_cast<size_t>(c) * out_row_stride], rhs);
            }
            out[out_base + static_cast<size_t>(r) * out_row_stride] = rhs;
        }

        // Emit output O[r, d_v] for all T tree nodes simultaneously (reverse order so staged u[0..r] remain intact).
        for (int r = tree_size - 1; r >= 0; --r) {
            float qh0 = 0.0f;
            for (int dk = 0; dk < head_dim_k; ++dk) {
                qh0 = fmaf(smem.q_buf[r][dk],
                           __ldg(&h0_head[static_cast<size_t>(dk) * head_dim_v + dv]), qh0);
            }
            float acc = smem.exp_prefix[r] * qh0;
            for (int c = 0; c <= r; ++c) {
                acc = fmaf(smem.QKD[r][c], out[out_base + static_cast<size_t>(c) * out_row_stride], acc);
            }
            out[out_base + static_cast<size_t>(r) * out_row_stride] = acc;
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

    const float a_exp = gdn_euler_ex2_approx(a_log[h] * GDN_EULER_LOG2E);
    const float dt_b = dt_bias[h];

    // 1. Static zero-input baseline retention lambda_0 = exp(-exp(A_log) * softplus(dt_bias)).
    if (tid == 0 && out_lambda_static != nullptr) {
        const float g0 = -a_exp * gdn_softplus(dt_b);
        out_lambda_static[h] = gdn_euler_ex2_approx(g0 * GDN_EULER_LOG2E);
    }

    __shared__ double sh_buf0[8];
    __shared__ double sh_buf1[8];
    __shared__ double sh_bkt_beta[kNumPosBuckets];
    __shared__ double sh_bkt_g[kNumPosBuckets];
    __shared__ uint32_t sh_bkt_cnt[kNumPosBuckets];

    if (tid < kNumPosBuckets) {
        atomicExch(reinterpret_cast<unsigned long long*>(&sh_bkt_beta[tid]), 0ULL);
        atomicExch(reinterpret_cast<unsigned long long*>(&sh_bkt_g[tid]), 0ULL);
        atomicExch(&sh_bkt_cnt[tid], 0u);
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


}  // extern "C"
