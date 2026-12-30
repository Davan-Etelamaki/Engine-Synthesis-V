#include "es_kernels/kv_attn.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float SKU_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float sku_ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

constexpr int SWA_4WARP_THREADS = 128; // 4 warps
constexpr int SWA_4WARP_TILE_K = 64;   // 64 KV tokens per tile
constexpr int SWA_4WARP_MAX_D = 128;

// Shared memory layout strictly bounded <= 37.25 KiB (38144 bytes) for 4-warp SWA decode:
//   sh_q:   128 * 4 B   =   512 B
//   sh_k:   64 * 128 * 2B = 16384 B
//   sh_v:   64 * 128 * 2B = 16384 B
//   sh_sc:  64 * 4 B    =   256 B
//   sh_out: 4 * 128 * 4B = 2048 B
//   Total               = 35584 B (34.75 KiB <= 37.25 KiB!)
struct Swa4WarpSmem {
    float sh_q[SWA_4WARP_MAX_D];
    half sh_k[SWA_4WARP_TILE_K][SWA_4WARP_MAX_D];
    half sh_v[SWA_4WARP_TILE_K][SWA_4WARP_MAX_D];
    float sh_sc[SWA_4WARP_TILE_K];
    float sh_out[4][SWA_4WARP_MAX_D];
};
static_assert(sizeof(Swa4WarpSmem) <= 38144, "4-warp SWA smem must stay <= 37.25 KiB");

// 4-warp sliding-window attention decode kernel (<= 37.25 KiB static smem).
// Attends strictly to [max(0, seq_len - window_size), seq_len) with exact online FP32 softmax.
// Grid: (n_heads, B), Block: 128 (4 warps).
__global__ __launch_bounds__(SWA_4WARP_THREADS) void kv_swa_4warp_decode_f16_kernel(
    const half* __restrict__ q,       // [B, n_heads, head_dim]
    const half* __restrict__ k_cache, // [B, max_seq, n_kv_heads, head_dim]
    const half* __restrict__ v_cache, // [B, max_seq, n_kv_heads, head_dim]
    half* __restrict__ out,           // [B, n_heads, head_dim]
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    float sm_scale)
{
    __shared__ Swa4WarpSmem sm;
    const int h = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (h >= n_heads || b >= B) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const half* q_ptr = q + ((int64_t)b * n_heads + h) * head_dim;
    if (tid < head_dim) {
        sm.sh_q[tid] = __half2float(q_ptr[tid]);
    }
    __syncthreads();

    const int win_start = (seq_len > window_size) ? (seq_len - window_size) : 0;
    const int win_len = seq_len - win_start;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_reg = 0.0f; // thread `tid` owns output dim `tid` when tid < head_dim

    for (int tile_off = 0; tile_off < win_len; tile_off += SWA_4WARP_TILE_K) {
        const int t_cnt = (tile_off + SWA_4WARP_TILE_K <= win_len) ? SWA_4WARP_TILE_K : (win_len - tile_off);

        // Cooperative load of K and V tile into shared memory.
        for (int idx = tid; idx < t_cnt * head_dim; idx += SWA_4WARP_THREADS) {
            const int lt = idx / head_dim;
            const int d = idx - lt * head_dim;
            const int pos = win_start + tile_off + lt;
            const int64_t kv_off = ((((int64_t)b * max_seq + pos) * n_kv_heads) + kv_h) * head_dim + d;
            sm.sh_k[lt][d] = k_cache[kv_off];
            sm.sh_v[lt][d] = v_cache[kv_off];
        }
        __syncthreads();

        // 4 warps compute dot products for t_cnt tokens (1 warp per token).
        for (int lt = warp; lt < t_cnt; lt += 4) {
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                dot = fmaf(sm.sh_q[d], __half2float(sm.sh_k[lt][d]), dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            if (lane == 0) {
                sm.sh_sc[lt] = dot * sm_scale;
            }
        }
        __syncthreads();

        // Update online softmax & accumulate output dim `tid`.
        if (tid < head_dim) {
            for (int lt = 0; lt < t_cnt; ++lt) {
                const float sc = sm.sh_sc[lt];
                const float m_new = fmaxf(m_i, sc);
                const float alpha = (m_i == -FLT_MAX) ? 0.0f : sku_ex2_approx((m_i - m_new) * SKU_LOG2E);
                const float p = sku_ex2_approx((sc - m_new) * SKU_LOG2E);
                l_i = l_i * alpha + p;
                o_reg = o_reg * alpha + p * __half2float(sm.sh_v[lt][tid]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (tid < head_dim) {
        out[((int64_t)b * n_heads + h) * head_dim + tid] =
            __float2half_rn((l_i > 0.0f) ? (o_reg / l_i) : 0.0f);
    }
}

// Native CUDA Int8 Per-Token-Head FlashAttention-2 (`pthfa`):
// Quantized K_i8 / V_i8 with per-token-per-head FP32 scales k_scale[B, seq_k, n_kv_heads]
// and v_scale[B, seq_k, n_kv_heads]. Supports causal masking and GQA.
// Grid: (n_heads, seq_q, B), Block: head_dim (power of 2, <= 128).
__global__ void kv_pthfa_int8_attn_f16_kernel(
    const half* __restrict__ q,          // [B, seq_q, n_heads, head_dim]
    const int8_t* __restrict__ k_i8,     // [B, seq_k, n_kv_heads, head_dim]
    const float* __restrict__ k_scale,   // [B, seq_k, n_kv_heads]
    const int8_t* __restrict__ v_i8,     // [B, seq_k, n_kv_heads, head_dim]
    const float* __restrict__ v_scale,   // [B, seq_k, n_kv_heads]
    half* __restrict__ out,              // [B, seq_q, n_heads, head_dim]
    int B,
    int seq_q,
    int seq_k,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int causal,
    int q_pos_offset,
    float sm_scale)
{
    const int h = (int)blockIdx.x;
    const int qi = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int d = (int)threadIdx.x;
    if (h >= n_heads || qi >= seq_q || b >= B || d >= head_dim) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const int64_t q_off = ((((int64_t)b * seq_q + qi) * n_heads) + h) * head_dim + d;
    const float qv = __half2float(q[q_off]);

    extern __shared__ float sh_dot[];

    const int k_limit = causal ? min(seq_k, q_pos_offset + qi + 1) : seq_k;
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_i = 0.0f;

    for (int ki = 0; ki < k_limit; ++ki) {
        const int64_t scale_off = ((int64_t)b * seq_k + ki) * n_kv_heads + kv_h;
        const int64_t kv_off = scale_off * head_dim + d;
        const float ks = k_scale[scale_off];
        const float vs = v_scale[scale_off];

        sh_dot[d] = qv * (float)k_i8[kv_off];
        __syncthreads();
        for (int step = head_dim >> 1; step > 0; step >>= 1) {
            if (d < step) sh_dot[d] += sh_dot[d + step];
            __syncthreads();
        }
        const float score = (sh_dot[0] * ks) * sm_scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : sku_ex2_approx((m_i - m_new) * SKU_LOG2E);
        const float p = sku_ex2_approx((score - m_new) * SKU_LOG2E);
        l_i = l_i * alpha + p;
        o_i = o_i * alpha + p * ((float)v_i8[kv_off] * vs);
        m_i = m_new;
        __syncthreads();
    }

    out[q_off] = __float2half_rn((l_i > 0.0f) ? (o_i / l_i) : 0.0f);
}

struct Swa4WarpSplitKvSmem {
    float sh_q[SWA_4WARP_MAX_D];
    half sh_k[SWA_4WARP_TILE_K][SWA_4WARP_MAX_D];
    half sh_v[SWA_4WARP_TILE_K][SWA_4WARP_MAX_D];
    float sh_sc[SWA_4WARP_TILE_K];
};
static_assert(sizeof(Swa4WarpSplitKvSmem) <= 38144, "4-warp SWA split-KV smem must stay <= 37.25 KiB");

// Dual-mode sliding-window mode 1 stage 1: 64-key split-KV chunks emitting partial-O and LSE.
// Grid: (n_heads, B, num_splits), Block: 128 (4 warps).
__global__ __launch_bounds__(SWA_4WARP_THREADS) void kv_swa_4warp_splitkv_mode1_stage1_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    float* __restrict__ partial_o,   // [B, n_heads, num_splits, head_dim]
    float* __restrict__ partial_lse, // [B, n_heads, num_splits]
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    int num_splits,
    float sm_scale)
{
    __shared__ Swa4WarpSplitKvSmem sm;
    const int h = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int split_idx = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (h >= n_heads || b >= B || split_idx >= num_splits) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const half* q_ptr = q + ((int64_t)b * n_heads + h) * head_dim;
    if (tid < head_dim) {
        sm.sh_q[tid] = __half2float(q_ptr[tid]);
    }
    __syncthreads();

    const int win_start = (seq_len > window_size) ? (seq_len - window_size) : 0;
    const int win_len = seq_len - win_start;
    const int total_chunks = (win_len + SWA_4WARP_TILE_K - 1) / SWA_4WARP_TILE_K;
    const int chunk_begin = (split_idx * total_chunks) / num_splits;
    const int chunk_end = ((split_idx + 1) * total_chunks) / num_splits;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_reg = 0.0f;

    for (int c = chunk_begin; c < chunk_end; ++c) {
        const int tile_off = c * SWA_4WARP_TILE_K;
        if (tile_off >= win_len) break;
        const int t_cnt = (tile_off + SWA_4WARP_TILE_K <= win_len) ? SWA_4WARP_TILE_K : (win_len - tile_off);

        for (int idx = tid; idx < t_cnt * head_dim; idx += SWA_4WARP_THREADS) {
            const int lt = idx / head_dim;
            const int d = idx - lt * head_dim;
            const int pos = win_start + tile_off + lt;
            const int64_t kv_off = ((((int64_t)b * max_seq + pos) * n_kv_heads) + kv_h) * head_dim + d;
            sm.sh_k[lt][d] = k_cache[kv_off];
            sm.sh_v[lt][d] = v_cache[kv_off];
        }
        __syncthreads();

        for (int lt = warp; lt < t_cnt; lt += 4) {
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                dot = fmaf(sm.sh_q[d], __half2float(sm.sh_k[lt][d]), dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            if (lane == 0) {
                sm.sh_sc[lt] = dot * sm_scale;
            }
        }
        __syncthreads();

        if (tid < head_dim) {
            for (int lt = 0; lt < t_cnt; ++lt) {
                const float sc = sm.sh_sc[lt];
                const float m_new = fmaxf(m_i, sc);
                const float alpha = (m_i == -FLT_MAX) ? 0.0f : sku_ex2_approx((m_i - m_new) * SKU_LOG2E);
                const float p = sku_ex2_approx((sc - m_new) * SKU_LOG2E);
                l_i = l_i * alpha + p;
                o_reg = o_reg * alpha + p * __half2float(sm.sh_v[lt][tid]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    const int64_t split_base = ((int64_t)b * n_heads + h) * num_splits + split_idx;
    if (tid == 0) {
        partial_lse[split_base] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -FLT_MAX;
    }
    if (tid < head_dim) {
        partial_o[split_base * head_dim + tid] = (l_i > 0.0f) ? (o_reg / l_i) : 0.0f;
    }
}

// Dual-mode sliding-window mode 1 stage 2: parallel partial-O / LSE reduction.
// Grid: (n_heads, B), Block: 128.
__global__ __launch_bounds__(SWA_4WARP_THREADS) void kv_swa_4warp_splitkv_mode1_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    half* __restrict__ out,
    int B,
    int n_heads,
    int head_dim,
    int num_splits)
{
    const int h = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (h >= n_heads || b >= B || tid >= head_dim) return;

    const int64_t bh_base = ((int64_t)b * n_heads + h) * num_splits;
    float max_lse = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = partial_lse[bh_base + s];
        if (lse > max_lse) max_lse = lse;
    }

    float denom = 0.0f;
    float acc = 0.0f;
    if (max_lse > -FLT_MAX * 0.5f) {
        for (int s = 0; s < num_splits; ++s) {
            const float lse = partial_lse[bh_base + s];
            if (lse <= -FLT_MAX * 0.5f) continue;
            const float w = sku_ex2_approx((lse - max_lse) * SKU_LOG2E);
            denom += w;
            acc = fmaf(w, partial_o[(bh_base + s) * head_dim + tid], acc);
        }
    }

    out[((int64_t)b * n_heads + h) * head_dim + tid] =
        __float2half_rn((denom > 0.0f) ? (acc / denom) : 0.0f);
}

// Dual-mode sliding-window mode 2: 256-key 0-ULP bit-exact chunked decode.
// Processes the sliding window in deterministic 256-key macro-chunks (4x64 sub-tiles)
// keeping static shared memory <= 38144 bytes (32.75 KiB <= 37.25 KiB).
__global__ __launch_bounds__(SWA_4WARP_THREADS) void kv_swa_4warp_splitkv_mode2_256_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    float sm_scale)
{
    __shared__ Swa4WarpSplitKvSmem sm;
    const int h = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (h >= n_heads || b >= B) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const half* q_ptr = q + ((int64_t)b * n_heads + h) * head_dim;
    if (tid < head_dim) {
        sm.sh_q[tid] = __half2float(q_ptr[tid]);
    }
    __syncthreads();

    const int win_start = (seq_len > window_size) ? (seq_len - window_size) : 0;
    const int win_len = seq_len - win_start;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_reg = 0.0f;

    constexpr int MACRO_CHUNK_K = 256;
    for (int macro_off = 0; macro_off < win_len; macro_off += MACRO_CHUNK_K) {
        const int macro_end = (macro_off + MACRO_CHUNK_K < win_len) ? (macro_off + MACRO_CHUNK_K) : win_len;
        for (int tile_off = macro_off; tile_off < macro_end; tile_off += SWA_4WARP_TILE_K) {
            const int t_cnt = (tile_off + SWA_4WARP_TILE_K <= macro_end) ? SWA_4WARP_TILE_K : (macro_end - tile_off);

            for (int idx = tid; idx < t_cnt * head_dim; idx += SWA_4WARP_THREADS) {
                const int lt = idx / head_dim;
                const int d = idx - lt * head_dim;
                const int pos = win_start + tile_off + lt;
                const int64_t kv_off = ((((int64_t)b * max_seq + pos) * n_kv_heads) + kv_h) * head_dim + d;
                sm.sh_k[lt][d] = k_cache[kv_off];
                sm.sh_v[lt][d] = v_cache[kv_off];
            }
            __syncthreads();

            for (int lt = warp; lt < t_cnt; lt += 4) {
                float dot = 0.0f;
                for (int d = lane; d < head_dim; d += 32) {
                    dot = fmaf(sm.sh_q[d], __half2float(sm.sh_k[lt][d]), dot);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                if (lane == 0) {
                    sm.sh_sc[lt] = dot * sm_scale;
                }
            }
            __syncthreads();

            if (tid < head_dim) {
                for (int lt = 0; lt < t_cnt; ++lt) {
                    const float sc = sm.sh_sc[lt];
                    const float m_new = fmaxf(m_i, sc);
                    const float alpha = (m_i == -FLT_MAX) ? 0.0f : sku_ex2_approx((m_i - m_new) * SKU_LOG2E);
                    const float p = sku_ex2_approx((sc - m_new) * SKU_LOG2E);
                    l_i = l_i * alpha + p;
                    o_reg = o_reg * alpha + p * __half2float(sm.sh_v[lt][tid]);
                    m_i = m_new;
                }
            }
            __syncthreads();
        }
    }

    if (tid < head_dim) {
        out[((int64_t)b * n_heads + h) * head_dim + tid] =
            __float2half_rn((l_i > 0.0f) ? (o_reg / l_i) : 0.0f);
    }
}

} // namespace

extern "C" {

typedef struct es_kv_sku_tuning_plan_t {
    int32_t decode_wave_target;  // max(192, sms * 4)
    int32_t l2_arena_mib;        // Blackwell per-SKU L2 arena (32 PRO 6000 / 24 5090)
    int32_t prompt_rows;         // dynamic PROMPT_ROWS (32 / 64 / 128)
    int32_t swa_4warp_smem_bytes;// exact static smem bytes (<= 38144 = 37.25 KiB)
    int32_t num_graph_buckets;
    int32_t graph_buckets[10];
} es_kv_sku_tuning_plan_t;

// SM-scaled decode wave targets, per-SKU Blackwell L2 arena & cliff-aware
// graph buckets (5090 vs PRO 6000), and dynamic PROMPT_ROWS selector.
es_status_t es_kv_sku_tuning_plan(
    int32_t sm_major,
    int32_t sm_minor,
    int32_t sm_count,
    int32_t seq_len,
    int32_t head_dim,
    es_kv_sku_tuning_plan_t* out_plan)
{
    if (!out_plan || sm_major <= 0 || sm_minor < 0 || sm_count <= 0 || sm_count > 4096 ||
        seq_len <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t scaled_waves = sm_count * 4;
    out_plan->decode_wave_target = (scaled_waves > 192) ? scaled_waves : 192;
    out_plan->swa_4warp_smem_bytes = (int32_t)sizeof(Swa4WarpSmem);

    // Dynamic PROMPT_ROWS: balance occupancy on short prompts vs arithmetic intensity on long prompts.
    if (seq_len < sm_count * 32) {
        out_plan->prompt_rows = 32;
    } else if (seq_len < sm_count * 64 || head_dim > 128) {
        out_plan->prompt_rows = 64;
    } else {
        out_plan->prompt_rows = 128;
    }

    if (sm_major >= 12 && sm_count >= 180) {
        // sm_120 high-SM tier (188 SMs, 96 GiB)
        out_plan->l2_arena_mib = 32;
        const int32_t b[10] = { 1, 2, 4, 8, 12, 16, 24, 32, 48, 64 };
        out_plan->num_graph_buckets = 10;
        for (int i = 0; i < 10; ++i) out_plan->graph_buckets[i] = b[i];
    } else if (sm_major >= 12) {
        // sm_120 standard-SM tier (170 SMs, 32 GiB)
        out_plan->l2_arena_mib = 24;
        const int32_t b[8] = { 1, 2, 4, 8, 12, 16, 24, 32 };
        out_plan->num_graph_buckets = 8;
        for (int i = 0; i < 8; ++i) out_plan->graph_buckets[i] = b[i];
        for (int i = 8; i < 10; ++i) out_plan->graph_buckets[i] = 0;
    } else if (sm_major == 8 && sm_minor == 7) {
        // Jetson Orin family: AGX Orin (sm_count >= 16, 4 MiB L2) vs Orin Nano (sm_count < 16, 2 MiB L2).
        // Query live L2 capacity when running on the matching sm_87 device so SKU table tests on
        // other GPUs keep deterministic nominal caps while real Orin SKUs respect hardware L2.
        size_t l2_bytes = (sm_count >= 16) ? (size_t)(4u * 1024u * 1024u) : (size_t)(2u * 1024u * 1024u);
        int dev = -1;
        bool probe_err = false;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            if (dev >= 0) {
                int dmaj = 0, dmin = 0, dsm = 0, dl2 = 0;
                const bool attr_ok =
                    (cudaDeviceGetAttribute(&dmaj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                    (cudaDeviceGetAttribute(&dmin, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
                    (cudaDeviceGetAttribute(&dsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) &&
                    (cudaDeviceGetAttribute(&dl2, cudaDevAttrL2CacheSize, dev) == cudaSuccess);
                if (!attr_ok) {
                    probe_err = true;
                } else if (dmaj == sm_major && dmin == sm_minor && dsm == sm_count &&
                           dsm > 0 && dsm <= 4096 &&
                           dl2 > 0 && (size_t)dl2 <= (size_t)(256u * 1024u * 1024u)) {
                    l2_bytes = (size_t)dl2;
                }
            }
        } else {
            probe_err = true;
        }
        if (probe_err) {
            (void)cudaGetLastError();
        }
        // Keep L2 arena within es_l2_persist's 3/8 L2 persist budget (1 MiB on 4 MiB AGX Orin, 0 on 2 MiB Orin Nano).
        out_plan->l2_arena_mib = (int32_t)(((l2_bytes * 3u) / 8u) / (1024u * 1024u));
        if (sm_count >= 16) {
            const int32_t b[6] = { 1, 2, 4, 8, 12, 16 };
            out_plan->num_graph_buckets = 6;
            for (int i = 0; i < 6; ++i) out_plan->graph_buckets[i] = b[i];
            for (int i = 6; i < 10; ++i) out_plan->graph_buckets[i] = 0;
        } else {
            const int32_t b[4] = { 1, 2, 4, 8 };
            out_plan->num_graph_buckets = 4;
            for (int i = 0; i < 4; ++i) out_plan->graph_buckets[i] = b[i];
            for (int i = 4; i < 10; ++i) out_plan->graph_buckets[i] = 0;
        }
    } else {
        out_plan->l2_arena_mib = (sm_major >= 9) ? 16 : 8;
        const int32_t b[6] = { 1, 2, 4, 8, 16, 32 };
        out_plan->num_graph_buckets = 6;
        for (int i = 0; i < 6; ++i) out_plan->graph_buckets[i] = b[i];
        for (int i = 6; i < 10; ++i) out_plan->graph_buckets[i] = 0;
    }
    return ES_OK;
}

es_status_t es_kv_swa_4warp_decode_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    void* out_f16,
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    float sm_scale,
    es_stream_t stream)
{
    if (!q_f16 || !k_cache_f16 || !v_cache_f16 || !out_f16 ||
        B <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > SWA_4WARP_MAX_D || max_seq <= 0 ||
        seq_len <= 0 || seq_len > max_seq || window_size <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    kv_swa_4warp_decode_f16_kernel<<<
        dim3((unsigned int)n_heads, (unsigned int)B, 1u),
        SWA_4WARP_THREADS, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const half*>(q_f16),
        reinterpret_cast<const half*>(k_cache_f16),
        reinterpret_cast<const half*>(v_cache_f16),
        reinterpret_cast<half*>(out_f16),
        B, n_heads, n_kv_heads, head_dim, max_seq, seq_len, window_size, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_pthfa_int8_attn_f16(
    const void* q_f16,
    const int8_t* k_i8,
    const float* k_scale,
    const int8_t* v_i8,
    const float* v_scale,
    void* out_f16,
    int B,
    int seq_q,
    int seq_k,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int causal,
    int q_pos_offset,
    float sm_scale,
    es_stream_t stream)
{
    if (!q_f16 || !k_i8 || !k_scale || !v_i8 || !v_scale || !out_f16 ||
        B <= 0 || seq_q <= 0 || seq_k <= 0 || n_heads <= 0 || n_kv_heads <= 0 ||
        (n_heads % n_kv_heads) != 0 || head_dim <= 0 || (head_dim & (head_dim - 1)) != 0 ||
        head_dim > 128) {
        return ES_ERR_INVALID_ARG;
    }
    kv_pthfa_int8_attn_f16_kernel<<<
        dim3((unsigned int)n_heads, (unsigned int)seq_q, (unsigned int)B),
        (unsigned int)head_dim, (size_t)head_dim * sizeof(float), (cudaStream_t)stream>>>(
        reinterpret_cast<const half*>(q_f16),
        k_i8, k_scale, v_i8, v_scale,
        reinterpret_cast<half*>(out_f16),
        B, seq_q, seq_k, n_heads, n_kv_heads, head_dim, causal, q_pos_offset, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_swa_4warp_splitkv_f16(
    const void* q_f16,
    const void* k_cache_f16,
    const void* v_cache_f16,
    void* out_f16,
    float* scratch_partial_o,
    float* scratch_partial_lse,
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_seq,
    int seq_len,
    int window_size,
    int mode,
    int max_splits,
    float sm_scale,
    es_stream_t stream)
{
    if (!q_f16 || !k_cache_f16 || !v_cache_f16 || !out_f16 ||
        B <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > SWA_4WARP_MAX_D || max_seq <= 0 ||
        seq_len <= 0 || seq_len > max_seq || window_size <= 0 ||
        (mode != 1 && mode != 2)) {
        return ES_ERR_INVALID_ARG;
    }

    if (mode == 2) {
        kv_swa_4warp_splitkv_mode2_256_kernel<<<
            dim3((unsigned int)n_heads, (unsigned int)B, 1u),
            SWA_4WARP_THREADS, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<const half*>(q_f16),
            reinterpret_cast<const half*>(k_cache_f16),
            reinterpret_cast<const half*>(v_cache_f16),
            reinterpret_cast<half*>(out_f16),
            B, n_heads, n_kv_heads, head_dim, max_seq, seq_len, window_size, sm_scale);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    // mode == 1: 64-key split-KV chunks with parallel partial-O/LSE reduction.
    if (!scratch_partial_o || !scratch_partial_lse || max_splits <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int win_start = (seq_len > window_size) ? (seq_len - window_size) : 0;
    const int win_len = seq_len - win_start;
    const int n_chunks = (win_len + SWA_4WARP_TILE_K - 1) / SWA_4WARP_TILE_K;
    const int num_splits = (n_chunks > max_splits) ? max_splits : (n_chunks > 0 ? n_chunks : 1);

    kv_swa_4warp_splitkv_mode1_stage1_kernel<<<
        dim3((unsigned int)n_heads, (unsigned int)B, (unsigned int)num_splits),
        SWA_4WARP_THREADS, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const half*>(q_f16),
        reinterpret_cast<const half*>(k_cache_f16),
        reinterpret_cast<const half*>(v_cache_f16),
        scratch_partial_o,
        scratch_partial_lse,
        B, n_heads, n_kv_heads, head_dim, max_seq, seq_len, window_size, num_splits, sm_scale);
    if (cudaGetLastError() != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    kv_swa_4warp_splitkv_mode1_reduce_kernel<<<
        dim3((unsigned int)n_heads, (unsigned int)B, 1u),
        SWA_4WARP_THREADS, 0, (cudaStream_t)stream>>>(
        scratch_partial_o,
        scratch_partial_lse,
        reinterpret_cast<half*>(out_f16),
        B, n_heads, head_dim, num_splits);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
