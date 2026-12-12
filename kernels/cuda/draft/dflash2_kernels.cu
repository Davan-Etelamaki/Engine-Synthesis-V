// Clean-room CUDA kernels for DFlash2 block-diffusion speculative drafting.
// Supports both sm_89 and sm_120a targets with zero per-thread local stack usage.

#include "dflash2_common.cuh"

namespace {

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
// 5. Embed draft block [root, mask, ..., mask] from FP16 table -> BF16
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
// 6. BF16 SwiGLU activation: out = silu(gate) * up in FP32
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
// 7. BF16 in-place residual add: dst += addend in FP32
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
// 8. BF16 -> FP16 elementwise cast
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

extern "C" int es_dflash2_tap_hc_mean_bf16(
    const float* streams_f32,
    const void* hidden_f16,
    void* tap_out,
    int bsz,
    int rows,
    int num_streams,
    int hidden_dim,
    int tap_slot,
    int num_taps,
    es_stream_t stream)
{
    if (tap_out == nullptr || bsz <= 0 || rows <= 0 || hidden_dim <= 0 ||
        num_taps <= 0 || tap_slot < 0 || tap_slot >= num_taps) {
        return (int)cudaErrorInvalidValue;
    }
    if (streams_f32 == nullptr && hidden_f16 == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (streams_f32 != nullptr && num_streams <= 0) {
        return (int)cudaErrorInvalidValue;
    }

    const int64_t total_rows_64 = (int64_t)bsz * (int64_t)rows;
    if (total_rows_64 <= 0 || total_rows_64 > 65535) {
        return (int)cudaErrorInvalidValue;
    }
    const int total_rows = (int)total_rows_64;
    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads, total_rows);

    dflash2_tap_hc_mean_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        streams_f32,
        reinterpret_cast<const half*>(hidden_f16),
        reinterpret_cast<__nv_bfloat16*>(tap_out),
        total_rows, num_streams, hidden_dim, tap_slot, num_taps);
    return (int)cudaGetLastError();
}

extern "C" int es_dflash2_dynamic_conv_bf16(
    const void* x_in,
    const void* base_kernel,
    const void* dyn_proj_out,
    void* x_out,
    int bsz,
    int block_size,
    int hidden_dim,
    int group_size,
    int kernel_size,
    int side,
    es_stream_t stream)
{
    if (x_in == nullptr || x_out == nullptr || bsz <= 0 || block_size <= 0 ||
        hidden_dim <= 0 || group_size <= 0 || kernel_size <= 0 ||
        (hidden_dim % group_size) != 0 || (side != 0 && side != 1)) {
        return (int)cudaErrorInvalidValue;
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads,
                    block_size, bsz);

    dflash2_dynamic_conv_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in),
        reinterpret_cast<const __nv_bfloat16*>(base_kernel),
        reinterpret_cast<const __nv_bfloat16*>(dyn_proj_out),
        reinterpret_cast<__nv_bfloat16*>(x_out),
        bsz, block_size, hidden_dim, group_size, kernel_size, side);
    return (int)cudaGetLastError();
}

extern "C" int es_dflash2_kv_ring_append_bf16(
    const void* k_new,
    const void* v_new,
    void* k_ring,
    void* v_ring,
    const void* k_norm_w,
    const int32_t* slot_ids,
    const int32_t* ring_pos,
    int bsz,
    int n_new,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    es_stream_t stream)
{
    if (k_new == nullptr || v_new == nullptr || k_ring == nullptr || v_ring == nullptr ||
        slot_ids == nullptr || ring_pos == nullptr ||
        bsz <= 0 || n_new <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
        head_dim > kDFlash2MaxHeadDim || (head_dim & 1) != 0 || ring_cap <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (n_new > 65535 || bsz > 65535 || num_kv_heads > 65535) {
        return (int)cudaErrorInvalidValue;
    }

    const dim3 block(kDFlash2AttnThreads);
    const dim3 grid(num_kv_heads, n_new, bsz);

    dflash2_kv_ring_append_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_new),
        reinterpret_cast<const __nv_bfloat16*>(v_new),
        reinterpret_cast<__nv_bfloat16*>(k_ring),
        reinterpret_cast<__nv_bfloat16*>(v_ring),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w),
        slot_ids, ring_pos,
        bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps);
    return (int)cudaGetLastError();
}

extern "C" int es_dflash2_bidir_sliding_attn_bf16(
    const void* q_in,
    const void* k_block,
    const void* v_block,
    const void* k_ring,
    const void* v_ring,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* slot_ids,
    const int32_t* ctx_lens,
    const int32_t* base_pos,
    void* attn_out,
    int bsz,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int ring_cap,
    float rope_theta,
    float rms_eps,
    es_stream_t stream)
{
    if (q_in == nullptr || k_block == nullptr || v_block == nullptr || attn_out == nullptr ||
        bsz <= 0 || block_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > kDFlash2MaxHeadDim || (head_dim & 1) != 0 ||
        ring_cap < 0 || rope_theta <= 0.0f) {
        return (int)cudaErrorInvalidValue;
    }

    const dim3 block(kDFlash2AttnThreads);
    const dim3 grid(block_size, num_q_heads, bsz);

    dflash2_bidir_sliding_attn_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_in),
        reinterpret_cast<const __nv_bfloat16*>(k_block),
        reinterpret_cast<const __nv_bfloat16*>(v_block),
        reinterpret_cast<const __nv_bfloat16*>(k_ring),
        reinterpret_cast<const __nv_bfloat16*>(v_ring),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w),
        slot_ids, ctx_lens, base_pos,
        reinterpret_cast<__nv_bfloat16*>(attn_out),
        bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
        rope_theta, rms_eps);
    return (int)cudaGetLastError();
}

extern "C" es_status_t es_dflash2_embed_block_bf16(
    const int32_t* d_root_tokens,
    int32_t mask_token_id,
    const void* target_embed_f16,
    void* x_out_bf16,
    int32_t bsz,
    int32_t block_size,
    int32_t hidden_dim,
    int32_t vocab_size,
    es_stream_t stream)
{
    if (d_root_tokens == nullptr || target_embed_f16 == nullptr || x_out_bf16 == nullptr ||
        bsz <= 0 || block_size <= 0 || hidden_dim <= 0 || vocab_size <= 0 ||
        bsz > 65535 || block_size > 65535) {
        return ES_ERR_INVALID_ARG;
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid((unsigned)((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads),
                    (unsigned)block_size, (unsigned)bsz);

    dflash2_embed_block_bf16_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        d_root_tokens, mask_token_id,
        reinterpret_cast<const half*>(target_embed_f16),
        reinterpret_cast<__nv_bfloat16*>(x_out_bf16),
        bsz, block_size, hidden_dim, vocab_size);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_dflash2_swiglu_bf16(
    const void* gate_bf16,
    const void* up_bf16,
    void* out_bf16,
    int32_t rows,
    int32_t inter_dim,
    es_stream_t stream)
{
    if (gate_bf16 == nullptr || up_bf16 == nullptr || out_bf16 == nullptr ||
        rows < 0 || inter_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return ES_OK;
    }

    const int64_t total = (int64_t)rows * (int64_t)inter_dim;
    const int64_t blocks = (total + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    dflash2_swiglu_bf16_kernel<<<(unsigned)blocks, kDFlash2BlockThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), total);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_dflash2_residual_add_bf16(
    void* dst_bf16,
    const void* addend_bf16,
    int32_t elems,
    es_stream_t stream)
{
    if (dst_bf16 == nullptr || addend_bf16 == nullptr || elems < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (elems == 0) {
        return ES_OK;
    }

    const int32_t blocks = (elems + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    dflash2_residual_add_bf16_kernel<<<(unsigned)blocks, kDFlash2BlockThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        reinterpret_cast<const __nv_bfloat16*>(addend_bf16), elems);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_dflash2_cast_bf16_to_f16(
    const void* src_bf16,
    void* dst_f16,
    int32_t elems,
    es_stream_t stream)
{
    if (src_bf16 == nullptr || dst_f16 == nullptr || elems < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (elems == 0) {
        return ES_OK;
    }

    const int32_t blocks = (elems + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    dflash2_cast_bf16_to_f16_kernel<<<(unsigned)blocks, kDFlash2BlockThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<half*>(dst_f16), elems);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}
