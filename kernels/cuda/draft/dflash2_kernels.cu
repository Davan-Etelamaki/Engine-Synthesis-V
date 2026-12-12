// Clean-room CUDA kernels for DFlash2 block-diffusion speculative drafting.
// Supports both sm_89 and sm_120a targets with zero per-thread local stack usage.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>

namespace {

constexpr int kDFlash2BlockThreads = 256;
constexpr int kDFlash2AttnThreads  = 128;
constexpr int kDFlash2MaxTopK      = 32;
constexpr int kDFlash2MaxHeadDim   = 256;
constexpr int kDFlash2MaxTreeBlock = 16;
constexpr int kDFlash2MaxTreeNodes = 15;
constexpr int kDFlash2MaxFrontier  = 64;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    return smem[0];
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < NUM_WARPS) ? smem[lane] : -INFINITY;
        acc = warp_reduce_max(acc);
        if (lane == 0) {
            smem[0] = acc;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ bool is_better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ int bucket_tree_nodes(int n) {
    if (n >= 15) return 15;
    if (n >= 11) return 11;
    if (n >= 7)  return 7;
    if (n >= 5)  return 5;
    if (n >= 3)  return 3;
    return n > 0 ? n : 1;
}

// ============================================================================
// 1. Tap Hyper-Connections residual stream mean (or FP16 fallback) -> BF16
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_tap_hc_mean_bf16_kernel(
    const float* __restrict__ streams_f32,
    const half* __restrict__ hidden_f16,
    __nv_bfloat16* __restrict__ tap_out,
    int total_rows,
    int num_streams,
    int hidden_dim,
    int tap_slot,
    int num_taps)
{
    const int c = (int)blockIdx.x * kDFlash2BlockThreads + (int)threadIdx.x;
    const int r = (int)blockIdx.y;
    if (r >= total_rows || c >= hidden_dim) {
        return;
    }

    float val = 0.0f;
    if (streams_f32 != nullptr) {
        const int64_t row_base = (int64_t)r * (int64_t)num_streams * (int64_t)hidden_dim + c;
        float acc = 0.0f;
        for (int s = 0; s < num_streams; ++s) {
            acc += streams_f32[row_base + (int64_t)s * (int64_t)hidden_dim];
        }
        val = acc / (float)num_streams;
    } else {
        val = __half2float(hidden_f16[(int64_t)r * (int64_t)hidden_dim + c]);
    }

    const int64_t out_idx = ((int64_t)r * (int64_t)num_taps + (int64_t)tap_slot) * (int64_t)hidden_dim + c;
    tap_out[out_idx] = f32_to_bf16(val);
}

// ============================================================================
// 2. Grouped causal dynamic depthwise convolution across draft block
// ============================================================================
// base_kernel:  [2, kernel_size, hidden_dim]  (side 0 = input conv, side 1 = output conv)
// dyn_proj_out: [bsz, block_size, 2, kernel_size, num_groups]
// Strictly causal taps: t_src = t - k for k = 0 .. kernel_size - 1 (zero-padded for t_src < 0).
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_dynamic_conv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ dyn_proj_out,
    __nv_bfloat16* __restrict__ x_out,
    int bsz,
    int block_size,
    int hidden_dim,
    int group_size,
    int kernel_size,
    int side)
{
    const int c = (int)blockIdx.x * kDFlash2BlockThreads + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    if (b >= bsz || t >= block_size || c >= hidden_dim) {
        return;
    }

    const int num_groups = hidden_dim / group_size;
    const int g = c / group_size;
    const int64_t x_batch_base = (int64_t)b * (int64_t)block_size * (int64_t)hidden_dim + c;
    const int64_t tok_dyn_base = ((int64_t)b * (int64_t)block_size + (int64_t)t) * (int64_t)(2 * kernel_size) * (int64_t)num_groups;
    const int64_t side_base_k  = (int64_t)side * (int64_t)kernel_size;

    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        const int t_src = t - k;
        if (t_src >= 0) {
            float w = 0.0f;
            if (base_kernel != nullptr) {
                w += bf16_to_f32(base_kernel[(side_base_k + (int64_t)k) * (int64_t)hidden_dim + c]);
            }
            if (dyn_proj_out != nullptr) {
                w += bf16_to_f32(dyn_proj_out[tok_dyn_base + (side_base_k + (int64_t)k) * (int64_t)num_groups + g]);
            }
            acc += w * bf16_to_f32(x_in[x_batch_base + (int64_t)t_src * (int64_t)hidden_dim]);
        }
    }

    x_out[x_batch_base + (int64_t)t * (int64_t)hidden_dim] = f32_to_bf16(acc);
}

// ============================================================================
// Shared QK-RMSNorm + Half-Split NEOX RoPE helper (used by ring append & attn)
// ============================================================================
__device__ __forceinline__ void apply_rmsnorm_rope_smem(
    float* s_vec,
    const __nv_bfloat16* __restrict__ norm_w,
    float* s_reduce,
    int head_dim,
    int pos,
    float rope_theta,
    float rms_eps)
{
    const int tid = (int)threadIdx.x;
    const int half_d = head_dim >> 1;

    float sq_sum = 0.0f;
    for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
        float v = s_vec[d];
        sq_sum += v * v;
    }
    const float total_sq = block_reduce_sum<kDFlash2AttnThreads / 32>(sq_sum, s_reduce);
    const float rms_inv = rsqrtf(total_sq / (float)head_dim + rms_eps);

    for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
        float w = (norm_w != nullptr) ? bf16_to_f32(norm_w[d]) : 1.0f;
        s_vec[d] = s_vec[d] * rms_inv * w;
    }
    __syncthreads();

    // Half-split RoPE: pair (i, i + half_d)
    for (int i = tid; i < half_d; i += kDFlash2AttnThreads) {
        const float exponent = -2.0f * (float)i / (float)head_dim;
        const float angle = (float)pos * powf(rope_theta, exponent);
        float s_ang = 0.0f;
        float c_ang = 0.0f;
        __sincosf(angle, &s_ang, &c_ang);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + half_d];
        s_vec[i]          = x0 * c_ang - x1 * s_ang;
        s_vec[i + half_d] = x1 * c_ang + x0 * s_ang;
    }
    __syncthreads();
}

// ============================================================================
// 3. Per-slot circular sliding KV ring append with fused K-RMSNorm + RoPE
// ============================================================================
__global__ __launch_bounds__(kDFlash2AttnThreads) void dflash2_kv_ring_append_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_pos,
    int bsz,
    int n_new,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps)
{
    const int kvh = (int)blockIdx.x;
    const int t   = (int)blockIdx.y;
    const int b   = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    if (b >= bsz || t >= n_new || kvh >= num_kv_heads) {
        return;
    }

    const int32_t slot = slot_ids[b];
    if (slot < 0) {
        return;
    }

    const int pos = (int)((int64_t)ring_pos[b] + (int64_t)t);
    const int64_t p64 = (int64_t)pos % (int64_t)ring_cap;
    const int p = (int)(p64 < 0 ? (p64 + ring_cap) : p64);

    __shared__ float s_k[kDFlash2MaxHeadDim];
    __shared__ float s_reduce[kDFlash2AttnThreads / 32];

    const int64_t kv_stride = (int64_t)num_kv_heads * (int64_t)head_dim;
    const int64_t src_off = ((int64_t)b * (int64_t)n_new + (int64_t)t) * kv_stride + (int64_t)kvh * (int64_t)head_dim;
    const int64_t dst_off = ((int64_t)slot * (int64_t)ring_cap + (int64_t)p) * kv_stride + (int64_t)kvh * (int64_t)head_dim;

    for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
        s_k[d] = bf16_to_f32(k_new[src_off + d]);
        v_ring[dst_off + d] = v_new[src_off + d];
    }
    __syncthreads();

    apply_rmsnorm_rope_smem(s_k, k_norm_w, s_reduce, head_dim, pos, rope_theta, rms_eps);

    for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
        k_ring[dst_off + d] = f32_to_bf16(s_k[d]);
    }
}

// ============================================================================
// 4. Bidirectional sliding-window attention with fused QK-RMSNorm + RoPE
// ============================================================================

__global__ __launch_bounds__(kDFlash2AttnThreads) void dflash2_bidir_sliding_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_block,
    const __nv_bfloat16* __restrict__ v_block,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ base_pos,
    __nv_bfloat16* __restrict__ attn_out,
    int bsz,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps)
{
    const int qt = (int)blockIdx.x;
    const int qh = (int)blockIdx.y;
    const int b  = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;

    if (b >= bsz || qt >= block_size || qh >= num_q_heads) {
        return;
    }

    __shared__ float s_q[kDFlash2MaxHeadDim];
    __shared__ float s_k[kDFlash2MaxHeadDim];
    __shared__ float s_acc[kDFlash2MaxHeadDim];
    __shared__ float s_reduce[kDFlash2AttnThreads / 32];

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa_ratio;
    const int pos0 = (base_pos != nullptr) ? base_pos[b] : 0;
    const int32_t slot = (slot_ids != nullptr) ? slot_ids[b] : -1;
    int eff_ctx = (ctx_lens != nullptr) ? ctx_lens[b] : 0;
    if (eff_ctx < 0) eff_ctx = 0;
    if (eff_ctx > ring_cap) eff_ctx = ring_cap;

    // Load Q, apply Q-RMSNorm + RoPE
    const int64_t q_off = (((int64_t)b * (int64_t)block_size + (int64_t)qt) * (int64_t)num_q_heads + (int64_t)qh) * (int64_t)head_dim;
    for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
        s_q[d] = bf16_to_f32(q_in[q_off + d]);
        s_acc[d] = 0.0f;
    }
    __syncthreads();

    apply_rmsnorm_rope_smem(s_q, q_norm_w, s_reduce, head_dim, pos0 + qt, rope_theta, rms_eps);

    const float scale = rsqrtf((float)head_dim);
    float m_i = -INFINITY;
    float l_i = 0.0f;

    // Phase A: Attend over valid circular context KV ring entries (already normalized + RoPE'd)
    if (slot >= 0 && eff_ctx > 0 && k_ring != nullptr && v_ring != nullptr) {
        const int64_t ring_slot_base = (int64_t)slot * (int64_t)ring_cap * (int64_t)num_kv_heads * (int64_t)head_dim;
        const int64_t kv_row_stride  = (int64_t)num_kv_heads * (int64_t)head_dim;
        const int64_t kvh_off        = (int64_t)kvh * (int64_t)head_dim;

        for (int idx = 0; idx < eff_ctx; ++idx) {
            const int64_t kv_off = ring_slot_base + (int64_t)idx * kv_row_stride + kvh_off;
            float dot = 0.0f;
            for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
                dot += s_q[d] * bf16_to_f32(k_ring[kv_off + d]);
            }
            const float score = block_reduce_sum<kDFlash2AttnThreads / 32>(dot, s_reduce) * scale;

            const float m_new = fmaxf(m_i, score);
            const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float beta  = expf(score - m_new);
            l_i = l_i * alpha + beta;
            m_i = m_new;

            for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
                s_acc[d] = s_acc[d] * alpha + beta * bf16_to_f32(v_ring[kv_off + d]);
            }
        }
    }

    // Phase B: Attend bidirectionally over all draft block tokens (apply K-RMSNorm + RoPE)
    const int64_t blk_batch_base = (int64_t)b * (int64_t)block_size * (int64_t)num_kv_heads * (int64_t)head_dim;
    const int64_t blk_row_stride = (int64_t)num_kv_heads * (int64_t)head_dim;
    const int64_t blk_kvh_off    = (int64_t)kvh * (int64_t)head_dim;

    for (int kt = 0; kt < block_size; ++kt) {
        const int64_t kv_off = blk_batch_base + (int64_t)kt * blk_row_stride + blk_kvh_off;
        for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
            s_k[d] = bf16_to_f32(k_block[kv_off + d]);
        }
        __syncthreads();

        apply_rmsnorm_rope_smem(s_k, k_norm_w, s_reduce, head_dim, pos0 + kt, rope_theta, rms_eps);

        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
            dot += s_q[d] * s_k[d];
        }
        const float score = block_reduce_sum<kDFlash2AttnThreads / 32>(dot, s_reduce) * scale;

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float beta  = expf(score - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
            s_acc[d] = s_acc[d] * alpha + beta * bf16_to_f32(v_block[kv_off + d]);
        }
        __syncthreads();
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
        attn_out[q_off + d] = f32_to_bf16(s_acc[d] * inv_l);
    }
}

// ============================================================================
// Shared Top-K + exact tail_lse helper for candidate selectors (zero stack)
// ============================================================================
__device__ void compute_topk_and_tail_lse(
    const float* __restrict__ row_logits,
    int vocab_size,
    int eff_k,
    float s_wval[kDFlash2BlockThreads / 32][kDFlash2MaxTopK],
    int32_t s_widx[kDFlash2BlockThreads / 32][kDFlash2MaxTopK],
    float* s_topk_val,
    int32_t* s_topk_idx,
    float* s_reduce,
    float* out_tail_lse,
    float* out_tail_m,
    float* out_tail_sum2)
{
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Initialize per-warp Top-K lists
    if (lane < eff_k) {
        s_wval[warp][lane] = -INFINITY;
        s_widx[warp][lane] = INT32_MAX;
    }
    __syncwarp();

    float warp_kth_val = -INFINITY;
    int32_t warp_kth_idx = INT32_MAX;

    // Pass 1: Warp-synchronous streaming Top-K
    const int v_end = ((vocab_size + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads) * kDFlash2BlockThreads;
    for (int v = tid; v < v_end; v += kDFlash2BlockThreads) {
        const bool valid = (v < vocab_size);
        const float raw_val = valid ? row_logits[v] : -INFINITY;
        const float val = isfinite(raw_val) ? raw_val : -INFINITY;
        const bool beat = valid && isfinite(raw_val) && is_better_cand(val, v, warp_kth_val, warp_kth_idx);
        unsigned mask = __ballot_sync(0xFFFFFFFFu, beat);
        while (mask != 0u) {
            const int src_lane = __ffs((int)mask) - 1;
            mask &= (mask - 1u);
            const float cv = __shfl_sync(0xFFFFFFFFu, val, src_lane);
            const int32_t ci = __shfl_sync(0xFFFFFFFFu, v, src_lane);
            if (lane == 0 && is_better_cand(cv, ci, s_wval[warp][eff_k - 1], s_widx[warp][eff_k - 1])) {
                int ins = eff_k - 1;
                while (ins > 0 && is_better_cand(cv, ci, s_wval[warp][ins - 1], s_widx[warp][ins - 1])) {
                    s_wval[warp][ins] = s_wval[warp][ins - 1];
                    s_widx[warp][ins] = s_widx[warp][ins - 1];
                    --ins;
                }
                s_wval[warp][ins] = cv;
                s_widx[warp][ins] = ci;
            }
            __syncwarp();
            warp_kth_val = s_wval[warp][eff_k - 1];
            warp_kth_idx = s_widx[warp][eff_k - 1];
        }
    }
    __syncthreads();

    // Merge kNumWarps sorted lists into s_topk_val / s_topk_idx (thread 0)
    if (tid == 0) {
        for (int i = 0; i < eff_k; ++i) {
            s_topk_val[i] = -INFINITY;
            s_topk_idx[i] = INT32_MAX;
        }
        for (int w = 0; w < kNumWarps; ++w) {
            for (int j = 0; j < eff_k; ++j) {
                const float cv = s_wval[w][j];
                const int32_t ci = s_widx[w][j];
                if (ci == INT32_MAX) break;
                if (is_better_cand(cv, ci, s_topk_val[eff_k - 1], s_topk_idx[eff_k - 1])) {
                    int ins = eff_k - 1;
                    while (ins > 0 && is_better_cand(cv, ci, s_topk_val[ins - 1], s_topk_idx[ins - 1])) {
                        s_topk_val[ins] = s_topk_val[ins - 1];
                        s_topk_idx[ins] = s_topk_idx[ins - 1];
                        --ins;
                    }
                    s_topk_val[ins] = cv;
                    s_topk_idx[ins] = ci;
                }
            }
        }
    }
    __syncthreads();

    // Pass 2: Exact tail_lse and tail sum-of-exp(2*x) excluding Top-K indices
    const float kth_val = s_topk_val[eff_k - 1];
    float t_max = -INFINITY;
    float t_sum1 = 0.0f;
    float t_sum2 = 0.0f;

    for (int v = tid; v < vocab_size; v += kDFlash2BlockThreads) {
        const float raw_val = row_logits[v];
        if (!isfinite(raw_val)) continue;
        const float val = raw_val;
        bool in_topk = false;
        if (val >= kth_val) {
            for (int i = 0; i < eff_k; ++i) {
                if (s_topk_idx[i] == v) {
                    in_topk = true;
                    break;
                }
            }
        }
        if (!in_topk) {
            if (val > t_max) {
                const float sc = (t_max == -INFINITY) ? 0.0f : expf(t_max - val);
                t_sum1 = t_sum1 * sc + 1.0f;
                t_sum2 = t_sum2 * (sc * sc) + 1.0f;
                t_max = val;
            } else if (t_max != -INFINITY) {
                const float e = expf(val - t_max);
                t_sum1 += e;
                t_sum2 += e * e;
            }
        }
    }

    const float global_m_tail = block_reduce_max<kNumWarps>(t_max, s_reduce);
    float scaled_sum1 = 0.0f;
    float scaled_sum2 = 0.0f;
    if (t_max != -INFINITY && global_m_tail != -INFINITY) {
        const float sc = expf(t_max - global_m_tail);
        scaled_sum1 = t_sum1 * sc;
        scaled_sum2 = t_sum2 * (sc * sc);
    }
    const float total_tail_sum1 = block_reduce_sum<kNumWarps>(scaled_sum1, s_reduce);
    const float total_tail_sum2 = block_reduce_sum<kNumWarps>(scaled_sum2, s_reduce);

    if (tid == 0) {
        *out_tail_m = global_m_tail;
        *out_tail_sum2 = total_tail_sum2;
        *out_tail_lse = (total_tail_sum1 > 0.0f && global_m_tail != -INFINITY)
                            ? (global_m_tail + logf(total_tail_sum1))
                            : -INFINITY;
    }
    __syncthreads();
}

// ============================================================================
// 5. Chain candidate selector (bsz = 1..8, Top-K + tail_lse + rank-R codebook)
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_select_chain_bf16_kernel(
    const float* __restrict__ logits_f32,
    const __nv_bfloat16* __restrict__ proj_hidden,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const int32_t* __restrict__ root_tokens,
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_probs,
    float* __restrict__ out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k)
{
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (b >= bsz) {
        return;
    }

    __shared__ float   s_wval[kNumWarps][kDFlash2MaxTopK];
    __shared__ int32_t s_widx[kNumWarps][kDFlash2MaxTopK];
    __shared__ float   s_topk_val[kDFlash2MaxTopK];
    __shared__ int32_t s_topk_idx[kDFlash2MaxTopK];
    __shared__ float   s_adj_logit[kDFlash2MaxTopK];
    __shared__ float   s_reduce[kNumWarps];
    __shared__ float   s_tail_lse;
    __shared__ float   s_tail_m;
    __shared__ float   s_tail_sum2;
    __shared__ int32_t s_prev_tok;

    const int eff_k = (top_k < vocab_size) ? top_k : vocab_size;
    const int n_draft = block_size - 1;

    if (tid == 0) {
        s_prev_tok = root_tokens[b];
    }
    __syncthreads();

    for (int pos = 1; pos < block_size; ++pos) {
        const float* row_logits = logits_f32 + ((int64_t)b * (int64_t)block_size + (int64_t)pos) * (int64_t)vocab_size;

        compute_topk_and_tail_lse(
            row_logits, vocab_size, eff_k,
            s_wval, s_widx, s_topk_val, s_topk_idx, s_reduce,
            &s_tail_lse, &s_tail_m, &s_tail_sum2);

        const int32_t prev_tok = s_prev_tok;
        const bool use_cb = (proj_hidden != nullptr && pred_cb != nullptr && succ_cb != nullptr &&
                             selector_rank > 0 && prev_tok >= 0 && prev_tok < vocab_size);
        const __nv_bfloat16* h_row = use_cb
            ? (proj_hidden + ((int64_t)b * (int64_t)block_size + (int64_t)pos) * (int64_t)selector_rank)
            : nullptr;
        const __nv_bfloat16* pred_row = use_cb
            ? (pred_cb + (int64_t)prev_tok * (int64_t)selector_rank)
            : nullptr;

        for (int i = 0; i < eff_k; ++i) {
            float delta = 0.0f;
            const int32_t cand = s_topk_idx[i];
            if (use_cb && cand >= 0 && cand < vocab_size) {
                const __nv_bfloat16* succ_row = succ_cb + (int64_t)cand * (int64_t)selector_rank;
                float part = 0.0f;
                for (int r = tid; r < selector_rank; r += kDFlash2BlockThreads) {
                    part += bf16_to_f32(h_row[r]) * bf16_to_f32(pred_row[r]) * bf16_to_f32(succ_row[r]);
                }
                delta = block_reduce_sum<kNumWarps>(part, s_reduce);
            }
            if (tid == 0) {
                s_adj_logit[i] = (cand >= 0 && cand < vocab_size) ? (s_topk_val[i] + delta) : -INFINITY;
            }
        }
        __syncthreads();

        if (tid == 0) {
            const float tail_lse = s_tail_lse;
            float m_adj = tail_lse;
            int best_i = 0;
            for (int i = 0; i < eff_k; ++i) {
                if (s_adj_logit[i] > m_adj) {
                    m_adj = s_adj_logit[i];
                }
                if (is_better_cand(s_adj_logit[i], s_topk_idx[i], s_adj_logit[best_i], s_topk_idx[best_i])) {
                    best_i = i;
                }
            }

            float z = (tail_lse != -INFINITY) ? expf(tail_lse - m_adj) : 0.0f;
            for (int i = 0; i < eff_k; ++i) {
                z += expf(s_adj_logit[i] - m_adj);
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;

            float sum_sq = 0.0f;
            float best_prob = 0.0f;
            for (int i = 0; i < eff_k; ++i) {
                const float p = expf(s_adj_logit[i] - m_adj) * inv_z;
                sum_sq += p * p;
                if (i == best_i) {
                    best_prob = p;
                }
            }
            if (s_tail_m != -INFINITY && s_tail_sum2 > 0.0f) {
                const float sc = expf(s_tail_m - m_adj) * inv_z;
                sum_sq += s_tail_sum2 * (sc * sc);
            }

            const int out_off = b * n_draft + (pos - 1);
            const int32_t raw_tok = s_topk_idx[best_i];
            const int32_t safe_tok = (raw_tok >= 0 && raw_tok < vocab_size) ? raw_tok : 0;
            out_tokens[out_off] = safe_tok;
            if (out_probs != nullptr)  out_probs[out_off]  = (raw_tok >= 0 && raw_tok < vocab_size) ? best_prob : 0.0f;
            if (out_sum_sq != nullptr) out_sum_sq[out_off] = sum_sq;
            s_prev_tok = safe_tok;
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. Best-first candidate tree builder (B=4, bucketed {3,5,7,11,15}, max<=15)
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_select_tree_bf16_kernel(
    const float* __restrict__ logits_f32,
    const __nv_bfloat16* __restrict__ proj_hidden,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t root_token,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_parents,
    float* __restrict__ out_scores,
    int* __restrict__ out_count,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor)
{
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;
    const int tid = (int)threadIdx.x;

    __shared__ float   s_wval[kNumWarps][kDFlash2MaxTopK];
    __shared__ int32_t s_widx[kNumWarps][kDFlash2MaxTopK];
    __shared__ float   s_pos_val[kDFlash2MaxTreeBlock][kDFlash2MaxTopK];
    __shared__ int32_t s_pos_idx[kDFlash2MaxTreeBlock][kDFlash2MaxTopK];
    __shared__ float   s_pos_tail_lse[kDFlash2MaxTreeBlock];
    __shared__ float   s_reduce[kNumWarps];
    __shared__ float   s_tmp_m;
    __shared__ float   s_tmp_sum2;

    __shared__ float   s_adj_logit[kDFlash2MaxTopK];
    __shared__ float   s_cond_prob[kDFlash2MaxTopK];

    // Tree node storage
    __shared__ int32_t s_tree_tok[kDFlash2MaxTreeNodes];
    __shared__ int32_t s_tree_par[kDFlash2MaxTreeNodes];
    __shared__ int32_t s_tree_dep[kDFlash2MaxTreeNodes];
    __shared__ float   s_tree_scr[kDFlash2MaxTreeNodes];

    // Frontier storage
    __shared__ int32_t s_fr_tok[kDFlash2MaxFrontier];
    __shared__ int32_t s_fr_par[kDFlash2MaxFrontier];
    __shared__ int32_t s_fr_dep[kDFlash2MaxFrontier];
    __shared__ float   s_fr_scr[kDFlash2MaxFrontier];

    __shared__ int     s_n_nodes;
    __shared__ int     s_fr_len;
    __shared__ int     s_expand_node;

    const int eff_k = (top_k < vocab_size) ? top_k : vocab_size;
    const int eff_b = (branch_factor < eff_k) ? branch_factor : eff_k;
    const int target_nodes = bucket_tree_nodes(max_nodes);

    // Step 1: Precompute Top-K + exact tail_lse for every draft position 1..block_size-1
    for (int pos = 1; pos < block_size; ++pos) {
        const float* row_logits = logits_f32 + (int64_t)pos * (int64_t)vocab_size;
        compute_topk_and_tail_lse(
            row_logits, vocab_size, eff_k,
            s_wval, s_widx, s_pos_val[pos], s_pos_idx[pos], s_reduce,
            &s_pos_tail_lse[pos], &s_tmp_m, &s_tmp_sum2);
    }

    // Step 2: Initialize root node (node 0, depth 0)
    if (tid == 0) {
        s_tree_tok[0] = root_token;
        s_tree_par[0] = -1;
        s_tree_dep[0] = 0;
        s_tree_scr[0] = 1.0f;
        s_n_nodes = 1;
        s_fr_len = 0;
        s_expand_node = (block_size > 1 && target_nodes > 1) ? 0 : -1;
    }
    __syncthreads();

    // Step 3: Best-first expansion loop
    while (true) {
        const int u = s_expand_node;
        if (u >= 0) {
            const int next_pos = s_tree_dep[u] + 1;
            const int32_t prev_tok = s_tree_tok[u];
            const bool use_cb = (proj_hidden != nullptr && pred_cb != nullptr && succ_cb != nullptr &&
                                 selector_rank > 0 && prev_tok >= 0 && prev_tok < vocab_size);
            const __nv_bfloat16* h_row = use_cb
                ? (proj_hidden + (int64_t)next_pos * (int64_t)selector_rank)
                : nullptr;
            const __nv_bfloat16* pred_row = use_cb
                ? (pred_cb + (int64_t)prev_tok * (int64_t)selector_rank)
                : nullptr;

            for (int i = 0; i < eff_k; ++i) {
                float delta = 0.0f;
                const int32_t cand = s_pos_idx[next_pos][i];
                if (use_cb && cand >= 0 && cand < vocab_size) {
                    const __nv_bfloat16* succ_row = succ_cb + (int64_t)cand * (int64_t)selector_rank;
                    float part = 0.0f;
                    for (int r = tid; r < selector_rank; r += kDFlash2BlockThreads) {
                        part += bf16_to_f32(h_row[r]) * bf16_to_f32(pred_row[r]) * bf16_to_f32(succ_row[r]);
                    }
                    delta = block_reduce_sum<kNumWarps>(part, s_reduce);
                }
                if (tid == 0) {
                    s_adj_logit[i] = (cand >= 0 && cand < vocab_size) ? (s_pos_val[next_pos][i] + delta) : -INFINITY;
                }
            }
            __syncthreads();

            if (tid == 0) {
                const float tail_lse = s_pos_tail_lse[next_pos];
                float m_adj = tail_lse;
                for (int i = 0; i < eff_k; ++i) {
                    if (s_adj_logit[i] > m_adj) {
                        m_adj = s_adj_logit[i];
                    }
                }
                float z = (tail_lse != -INFINITY) ? expf(tail_lse - m_adj) : 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    z += expf(s_adj_logit[i] - m_adj);
                }
                const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    s_cond_prob[i] = expf(s_adj_logit[i] - m_adj) * inv_z;
                }

                // Select top eff_b children of node u into frontier
                uint32_t picked_mask = 0u;
                const float parent_score = s_tree_scr[u];
                for (int b_idx = 0; b_idx < eff_b; ++b_idx) {
                    int best_i = -1;
                    for (int i = 0; i < eff_k; ++i) {
                        if (picked_mask & (1u << i)) continue;
                        if (best_i < 0 || is_better_cand(s_cond_prob[i], s_pos_idx[next_pos][i],
                                                         s_cond_prob[best_i], s_pos_idx[next_pos][best_i])) {
                            best_i = i;
                        }
                    }
                    if (best_i < 0) break;
                    picked_mask |= (1u << best_i);

                    const float child_score = parent_score * s_cond_prob[best_i];
                    const int32_t child_tok = s_pos_idx[next_pos][best_i];
                    if (child_tok < 0 || child_tok >= vocab_size) continue;

                    if (s_fr_len < kDFlash2MaxFrontier) {
                        const int f = s_fr_len++;
                        s_fr_tok[f] = child_tok;
                        s_fr_par[f] = u;
                        s_fr_dep[f] = next_pos;
                        s_fr_scr[f] = child_score;
                    } else {
                        // Replace lowest-scoring frontier entry if strictly better
                        int worst_f = 0;
                        for (int f = 1; f < kDFlash2MaxFrontier; ++f) {
                            if (s_fr_scr[f] < s_fr_scr[worst_f]) {
                                worst_f = f;
                            }
                        }
                        if (child_score > s_fr_scr[worst_f]) {
                            s_fr_tok[worst_f] = child_tok;
                            s_fr_par[worst_f] = u;
                            s_fr_dep[worst_f] = next_pos;
                            s_fr_scr[worst_f] = child_score;
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Pop highest-scoring frontier node and add to tree
        if (tid == 0) {
            if (s_n_nodes >= target_nodes || s_fr_len == 0) {
                s_expand_node = -2;
            } else {
                int best_f = 0;
                for (int f = 1; f < s_fr_len; ++f) {
                    const bool better =
                        (s_fr_scr[f] > s_fr_scr[best_f]) ||
                        (s_fr_scr[f] == s_fr_scr[best_f] && s_fr_par[f] < s_fr_par[best_f]) ||
                        (s_fr_scr[f] == s_fr_scr[best_f] && s_fr_par[f] == s_fr_par[best_f] && s_fr_tok[f] < s_fr_tok[best_f]);
                    if (better) {
                        best_f = f;
                    }
                }

                const int new_id = s_n_nodes++;
                s_tree_tok[new_id] = s_fr_tok[best_f];
                s_tree_par[new_id] = s_fr_par[best_f];
                s_tree_dep[new_id] = s_fr_dep[best_f];
                s_tree_scr[new_id] = s_fr_scr[best_f];

                const int last_f = --s_fr_len;
                if (best_f != last_f) {
                    s_fr_tok[best_f] = s_fr_tok[last_f];
                    s_fr_par[best_f] = s_fr_par[last_f];
                    s_fr_dep[best_f] = s_fr_dep[last_f];
                    s_fr_scr[best_f] = s_fr_scr[last_f];
                }

                if (s_n_nodes < target_nodes && s_tree_dep[new_id] + 1 < block_size) {
                    s_expand_node = new_id;
                } else if (s_n_nodes < target_nodes && s_fr_len > 0) {
                    s_expand_node = -1;
                } else {
                    s_expand_node = -2;
                }
            }
        }
        __syncthreads();

        if (s_expand_node == -2) {
            break;
        }
    }

    // Step 4: Bucket final node count and write outputs
    if (tid == 0) {
        const int final_count = bucket_tree_nodes(s_n_nodes);
        for (int i = 0; i < final_count; ++i) {
            out_tokens[i]  = s_tree_tok[i];
            out_parents[i] = s_tree_par[i];
            if (out_scores != nullptr) {
                out_scores[i] = s_tree_scr[i];
            }
        }
        if (out_count != nullptr) {
            *out_count = final_count;
        }
    }
}

// ============================================================================
// 7. Embed draft block [root, mask, ..., mask] from FP16 table -> BF16
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_embed_block_bf16_kernel(
    const int32_t* __restrict__ d_root_tokens,
    int32_t mask_token_id,
    const half* __restrict__ target_embed_f16,
    __nv_bfloat16* __restrict__ x_out_bf16,
    int32_t bsz,
    int32_t block_size,
    int32_t hidden_dim,
    int32_t vocab_size)
{
    const int32_t c = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    const int32_t t = (int32_t)blockIdx.y;
    const int32_t b = (int32_t)blockIdx.z;
    if (b >= bsz || t >= block_size || c >= hidden_dim) {
        return;
    }

    int32_t tid = (t == 0) ? d_root_tokens[b] : mask_token_id;
    if (tid < 0) {
        tid = 0;
    } else if (tid >= vocab_size) {
        tid = vocab_size - 1;
    }

    const int64_t src_idx = (int64_t)tid * (int64_t)hidden_dim + (int64_t)c;
    const int64_t dst_idx = ((int64_t)b * (int64_t)block_size + (int64_t)t) * (int64_t)hidden_dim + (int64_t)c;
    x_out_bf16[dst_idx] = f32_to_bf16(__half2float(target_embed_f16[src_idx]));
}

// ============================================================================
// 8. BF16 SwiGLU activation: out = silu(gate) * up in FP32
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t total_elems)
{
    const int64_t i = (int64_t)blockIdx.x * kDFlash2BlockThreads + (int64_t)threadIdx.x;
    if (i >= total_elems) {
        return;
    }
    const float g = bf16_to_f32(gate_bf16[i]);
    const float u = bf16_to_f32(up_bf16[i]);
    out_bf16[i] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
}

// ============================================================================
// 9. BF16 in-place residual add: dst += addend in FP32
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const __nv_bfloat16* __restrict__ addend_bf16,
    int32_t elems)
{
    const int32_t i = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    if (i >= elems) {
        return;
    }
    dst_bf16[i] = f32_to_bf16(bf16_to_f32(dst_bf16[i]) + bf16_to_f32(addend_bf16[i]));
}

// ============================================================================
// 10. BF16 -> FP16 elementwise cast
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_cast_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    half* __restrict__ dst_f16,
    int32_t elems)
{
    const int32_t i = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    if (i >= elems) {
        return;
    }
    const float v = bf16_to_f32(src_bf16[i]);
    const float clamped = isfinite(v) ? fminf(fmaxf(v, -65504.0f), 65504.0f) : 0.0f;
    dst_f16[i] = __float2half(clamped);
}

}  // namespace

// ============================================================================
// Extern "C" Launch Entry Points
// ============================================================================

extern "C" cudaError_t es_dflash2_tap_hc_mean_bf16(
    const float* streams_f32,
    const half* hidden_f16,
    __nv_bfloat16* tap_out,
    int bsz,
    int rows,
    int num_streams,
    int hidden_dim,
    int tap_slot,
    int num_taps,
    cudaStream_t stream)
{
    if (tap_out == nullptr || bsz <= 0 || rows <= 0 || hidden_dim <= 0 ||
        num_taps <= 0 || tap_slot < 0 || tap_slot >= num_taps) {
        return cudaErrorInvalidValue;
    }
    if (streams_f32 == nullptr && hidden_f16 == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (streams_f32 != nullptr && num_streams <= 0) {
        return cudaErrorInvalidValue;
    }

    const int64_t total_rows_64 = (int64_t)bsz * (int64_t)rows;
    if (total_rows_64 <= 0 || total_rows_64 > 65535) {
        return cudaErrorInvalidValue;
    }
    const int total_rows = (int)total_rows_64;
    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads, total_rows);

    dflash2_tap_hc_mean_bf16_kernel<<<grid, block, 0, stream>>>(
        streams_f32, hidden_f16, tap_out,
        total_rows, num_streams, hidden_dim, tap_slot, num_taps);
    return cudaGetLastError();
}

extern "C" cudaError_t es_dflash2_dynamic_conv_bf16(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* base_kernel,
    const __nv_bfloat16* dyn_proj_out,
    __nv_bfloat16* x_out,
    int bsz,
    int block_size,
    int hidden_dim,
    int group_size,
    int kernel_size,
    int side,
    cudaStream_t stream)
{
    if (x_in == nullptr || x_out == nullptr || bsz <= 0 || block_size <= 0 ||
        hidden_dim <= 0 || group_size <= 0 || kernel_size <= 0 ||
        (hidden_dim % group_size) != 0 || (side != 0 && side != 1)) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads,
                    block_size, bsz);

    dflash2_dynamic_conv_bf16_kernel<<<grid, block, 0, stream>>>(
        x_in, base_kernel, dyn_proj_out, x_out,
        bsz, block_size, hidden_dim, group_size, kernel_size, side);
    return cudaGetLastError();
}

extern "C" cudaError_t es_dflash2_kv_ring_append_bf16(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_ring,
    __nv_bfloat16* v_ring,
    const __nv_bfloat16* k_norm_w,
    const int32_t* slot_ids,
    const int32_t* ring_pos,
    int bsz,
    int n_new,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    cudaStream_t stream)
{
    if (k_new == nullptr || v_new == nullptr || k_ring == nullptr || v_ring == nullptr ||
        slot_ids == nullptr || ring_pos == nullptr ||
        bsz <= 0 || n_new <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        head_dim > kDFlash2MaxHeadDim || (head_dim & 1) != 0 || ring_cap <= 0) {
        return cudaErrorInvalidValue;
    }
    if (n_new > 65535 || bsz > 65535 || num_kv_heads > 65535) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kDFlash2AttnThreads);
    const dim3 grid(num_kv_heads, n_new, bsz);

    dflash2_kv_ring_append_bf16_kernel<<<grid, block, 0, stream>>>(
        k_new, v_new, k_ring, v_ring, k_norm_w, slot_ids, ring_pos,
        bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps);
    return cudaGetLastError();
}

extern "C" cudaError_t es_dflash2_bidir_sliding_attn_bf16(
    const __nv_bfloat16* q_in,
    const __nv_bfloat16* k_block,
    const __nv_bfloat16* v_block,
    const __nv_bfloat16* k_ring,
    const __nv_bfloat16* v_ring,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    const int32_t* slot_ids,
    const int32_t* ctx_lens,
    const int32_t* base_pos,
    __nv_bfloat16* attn_out,
    int bsz,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    cudaStream_t stream)
{
    if (q_in == nullptr || k_block == nullptr || v_block == nullptr || attn_out == nullptr ||
        bsz <= 0 || block_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > kDFlash2MaxHeadDim || (head_dim & 1) != 0 ||
        ring_cap < 0 || rope_theta <= 0.0f) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kDFlash2AttnThreads);
    const dim3 grid(block_size, num_q_heads, bsz);

    dflash2_bidir_sliding_attn_bf16_kernel<<<grid, block, 0, stream>>>(
        q_in, k_block, v_block, k_ring, v_ring,
        q_norm_w, k_norm_w, slot_ids, ctx_lens, base_pos, attn_out,
        bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
        rope_theta, rms_eps);
    return cudaGetLastError();
}

extern "C" cudaError_t es_dflash2_select_chain_bf16(
    const float* logits_f32,
    const __nv_bfloat16* proj_hidden,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    const int32_t* root_tokens,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    cudaStream_t stream)
{
    if (logits_f32 == nullptr || root_tokens == nullptr || out_tokens == nullptr ||
        bsz <= 0 || block_size < 2 || vocab_size <= 0 ||
        top_k <= 0 || top_k > kDFlash2MaxTopK) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid(bsz);

    dflash2_select_chain_bf16_kernel<<<grid, block, 0, stream>>>(
        logits_f32, proj_hidden, pred_cb, succ_cb,
        root_tokens, out_tokens, out_probs, out_sum_sq,
        bsz, block_size, vocab_size, selector_rank, top_k);
    return cudaGetLastError();
}

extern "C" cudaError_t es_dflash2_select_tree_bf16(
    const float* logits_f32,
    const __nv_bfloat16* proj_hidden,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t root_token,
    int32_t* out_tokens,
    int32_t* out_parents,
    float* out_scores,
    int* out_count,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor,
    cudaStream_t stream)
{
    if (logits_f32 == nullptr || out_tokens == nullptr || out_parents == nullptr ||
        block_size < 2 || block_size > kDFlash2MaxTreeBlock ||
        vocab_size <= 0 || top_k <= 0 || top_k > kDFlash2MaxTopK ||
        max_nodes <= 0 || max_nodes > kDFlash2MaxTreeNodes ||
        branch_factor <= 0) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid(1);

    dflash2_select_tree_bf16_kernel<<<grid, block, 0, stream>>>(
        logits_f32, proj_hidden, pred_cb, succ_cb,
        root_token, out_tokens, out_parents, out_scores, out_count,
        block_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor);
    return cudaGetLastError();
}

extern "C" int es_dflash2_embed_block_bf16(
    const int32_t* d_root_tokens,
    int32_t mask_token_id,
    const void* target_embed_f16,
    void* x_out_bf16,
    int32_t bsz,
    int32_t block_size,
    int32_t hidden_dim,
    int32_t vocab_size,
    void* stream)
{
    if (d_root_tokens == nullptr || target_embed_f16 == nullptr || x_out_bf16 == nullptr ||
        bsz <= 0 || block_size <= 0 || hidden_dim <= 0 || vocab_size <= 0 ||
        bsz > 65535 || block_size > 65535) {
        return 1;  // ES_ERR_INVALID_ARG
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid((unsigned)((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads),
                    (unsigned)block_size, (unsigned)bsz);

    dflash2_embed_block_bf16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        d_root_tokens, mask_token_id,
        (const half*)target_embed_f16, (__nv_bfloat16*)x_out_bf16,
        bsz, block_size, hidden_dim, vocab_size);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

extern "C" int es_dflash2_swiglu_bf16(
    const void* gate_bf16,
    const void* up_bf16,
    void* out_bf16,
    int32_t rows,
    int32_t inter_dim,
    void* stream)
{
    if (gate_bf16 == nullptr || up_bf16 == nullptr || out_bf16 == nullptr ||
        rows < 0 || inter_dim <= 0) {
        return 1;  // ES_ERR_INVALID_ARG
    }
    if (rows == 0) {
        return 0;  // ES_OK
    }

    const int64_t total = (int64_t)rows * (int64_t)inter_dim;
    const int64_t blocks = (total + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    dflash2_swiglu_bf16_kernel<<<(unsigned)blocks, kDFlash2BlockThreads, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)gate_bf16, (const __nv_bfloat16*)up_bf16,
        (__nv_bfloat16*)out_bf16, total);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

extern "C" int es_dflash2_residual_add_bf16(
    void* dst_bf16,
    const void* addend_bf16,
    int32_t elems,
    void* stream)
{
    if (dst_bf16 == nullptr || addend_bf16 == nullptr || elems < 0) {
        return 1;  // ES_ERR_INVALID_ARG
    }
    if (elems == 0) {
        return 0;  // ES_OK
    }

    const int32_t blocks = (elems + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    dflash2_residual_add_bf16_kernel<<<(unsigned)blocks, kDFlash2BlockThreads, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)dst_bf16, (const __nv_bfloat16*)addend_bf16, elems);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

extern "C" int es_dflash2_cast_bf16_to_f16(
    const void* src_bf16,
    void* dst_f16,
    int32_t elems,
    void* stream)
{
    if (src_bf16 == nullptr || dst_f16 == nullptr || elems < 0) {
        return 1;  // ES_ERR_INVALID_ARG
    }
    if (elems == 0) {
        return 0;  // ES_OK
    }

    const int32_t blocks = (elems + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    dflash2_cast_bf16_to_f16_kernel<<<(unsigned)blocks, kDFlash2BlockThreads, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, (half*)dst_f16, elems);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
