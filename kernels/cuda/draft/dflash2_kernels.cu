// Clean-room CUDA kernels for DFlash2 block-diffusion speculative drafting.
// Supports both sm_89 and sm_120a targets with zero per-thread local stack usage.

#include "dflash2_common.cuh"
#include "common/es_pdl.cuh"
#include "dflash2_kernels_internal.cuh"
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
    const bool active = (r < total_rows && c < hidden_dim);
    es_internal::es_pdl_wait();
    if (active) {
        float val = 0.0f;
        if (streams_f32 != nullptr) {
            const int64_t row_base = (int64_t)r * (int64_t)num_streams * (int64_t)hidden_dim + c;
            const float inv_streams = __fdividef(1.0f, (float)num_streams);
            float acc = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                acc += streams_f32[row_base + (int64_t)s * (int64_t)hidden_dim];
            }
            val = acc * inv_streams;
        } else {
            val = __half2float(hidden_f16[(int64_t)r * (int64_t)hidden_dim + c]);
        }

        const int64_t out_idx = ((int64_t)r * (int64_t)num_taps + (int64_t)tap_slot) * (int64_t)hidden_dim + c;
        tap_out[out_idx] = f32_to_bf16(val);
    }
    es_internal::es_pdl_trigger();
}

// ============================================================================
// 2. Grouped causal dynamic depthwise convolution across draft block
// ============================================================================
// base_kernel:  [2, kernel_size, hidden_dim]  (side 0 = input conv, side 1 = output conv)
// dyn_proj_out: [bsz, block_size, 2, kernel_size, num_groups]
// Strictly causal taps: t_src = t - k for k = 0 .. kernel_size - 1 (zero-padded for t_src < 0).
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_dynamic_conv_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x_in, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ dyn_proj_out, __nv_bfloat16* __restrict__ x_out,
    int bsz, int block_size, int hidden_dim, int group_size, int kernel_size, int side)
{
    const int vec_c = (int)blockIdx.x * kDFlash2BlockThreads + (int)threadIdx.x;
    const int vec_hidden = hidden_dim >> 3;
    const int t = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const bool active = (b < bsz && t < block_size && vec_c < vec_hidden);
    const int num_groups = hidden_dim / group_size;
    const int g = (vec_c << 3) / group_size;
    const int64_t x_batch_base_v = (int64_t)b * (int64_t)block_size * (int64_t)vec_hidden + (int64_t)vec_c;
    const int64_t tok_dyn_base = ((int64_t)b * (int64_t)block_size + (int64_t)t) * (int64_t)(2 * kernel_size) * (int64_t)num_groups;
    const int64_t side_base_k = (int64_t)side * (int64_t)kernel_size;
    const uint4* x_in_v = reinterpret_cast<const uint4*>(x_in);
    const uint4* base_v = reinterpret_cast<const uint4*>(base_kernel);
    uint4* x_out_v = reinterpret_cast<uint4*>(x_out);

    es_internal::es_pdl_wait();
    if (active) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < kernel_size; ++k) {
            const int t_src = t - k;
            if (t_src < 0) continue;
            const uint4 xv = x_in_v[x_batch_base_v + (int64_t)t_src * (int64_t)vec_hidden];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float dw = (dyn_proj_out != nullptr)
                ? bf16_to_f32(dyn_proj_out[tok_dyn_base + (side_base_k + (int64_t)k) * (int64_t)num_groups + g])
                : 0.0f;
            if (base_v != nullptr) {
                const uint4 bv = base_v[(side_base_k + (int64_t)k) * (int64_t)vec_hidden + (int64_t)vec_c];
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(xp[j]);
                    const float2 bf = __bfloat1622float2(bp[j]);
                    acc[j * 2 + 0] = fmaf(bf.x + dw, xf.x, acc[j * 2 + 0]);
                    acc[j * 2 + 1] = fmaf(bf.y + dw, xf.y, acc[j * 2 + 1]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(xp[j]);
                    acc[j * 2 + 0] = fmaf(dw, xf.x, acc[j * 2 + 0]);
                    acc[j * 2 + 1] = fmaf(dw, xf.y, acc[j * 2 + 1]);
                }
            }
        }
        uint4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            op[j] = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
        }
        x_out_v[x_batch_base_v + (int64_t)t * (int64_t)vec_hidden] = out_v;
    }
    es_internal::es_pdl_trigger();
}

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
    const bool active = (b < bsz && t < block_size && c < hidden_dim);
    const int num_groups = hidden_dim / group_size;
    const int g = c / group_size;
    const int64_t x_batch_base = (int64_t)b * (int64_t)block_size * (int64_t)hidden_dim + c;
    const int64_t tok_dyn_base = ((int64_t)b * (int64_t)block_size + (int64_t)t) * (int64_t)(2 * kernel_size) * (int64_t)num_groups;
    const int64_t side_base_k  = (int64_t)side * (int64_t)kernel_size;
    es_internal::es_pdl_wait();
    if (active) {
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
    es_internal::es_pdl_trigger();
}

// Fused causal dynamic depthwise convolution + in-place residual add + RMSNorm (BF16).
// Eliminates intermediate conv_out_buf round-trip and separate rmsnorm launch.
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_dynamic_conv_res_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ dyn_proj_out,
    __nv_bfloat16* __restrict__ residual_io,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ norm_out,
    int bsz,
    int block_size,
    int hidden_dim,
    int group_size,
    int kernel_size,
    int side,
    float rms_eps,
    int use_vec8)
{
    const int tid = (int)threadIdx.x;
    const int t = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    __shared__ float s_reduce[kDFlash2BlockThreads / 32];

    es_internal::es_pdl_wait();
    if (b < bsz && t < block_size) {
        const int num_groups = hidden_dim / group_size;
        const int64_t tok_dyn_base = ((int64_t)b * (int64_t)block_size + (int64_t)t) * (int64_t)(2 * kernel_size) * (int64_t)num_groups;
        const int64_t side_base_k = (int64_t)side * (int64_t)kernel_size;
        const int vec_hidden = hidden_dim >> 3;

        if (use_vec8 && vec_hidden <= kDFlash2BlockThreads) {
            float res[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float sq_sum = 0.0f;
            const int64_t x_batch_base_v = (int64_t)b * (int64_t)block_size * (int64_t)vec_hidden + (int64_t)tid;
            const int64_t row_off_v = x_batch_base_v + (int64_t)t * (int64_t)vec_hidden;
            const uint4* x_in_v = reinterpret_cast<const uint4*>(x_in);
            const uint4* base_v = reinterpret_cast<const uint4*>(base_kernel);
            uint4* res_io_v = reinterpret_cast<uint4*>(residual_io);
            const uint4* nw_v = reinterpret_cast<const uint4*>(norm_w);
            uint4* out_v = reinterpret_cast<uint4*>(norm_out);

            if (tid < vec_hidden) {
                const int g = (tid << 3) / group_size;
                for (int k = 0; k < kernel_size; ++k) {
                    const int t_src = t - k;
                    if (t_src < 0) continue;
                    const uint4 xv = x_in_v[x_batch_base_v + (int64_t)t_src * (int64_t)vec_hidden];
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float dw = (dyn_proj_out != nullptr)
                        ? bf16_to_f32(dyn_proj_out[tok_dyn_base + (side_base_k + (int64_t)k) * (int64_t)num_groups + g])
                        : 0.0f;
                    if (base_v != nullptr) {
                        const uint4 bv = base_v[(side_base_k + (int64_t)k) * (int64_t)vec_hidden + (int64_t)tid];
                        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(xp[j]);
                            const float2 bf = __bfloat1622float2(bp[j]);
                            res[j * 2 + 0] = fmaf(bf.x + dw, xf.x, res[j * 2 + 0]);
                            res[j * 2 + 1] = fmaf(bf.y + dw, xf.y, res[j * 2 + 1]);
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(xp[j]);
                            res[j * 2 + 0] = fmaf(dw, xf.x, res[j * 2 + 0]);
                            res[j * 2 + 1] = fmaf(dw, xf.y, res[j * 2 + 1]);
                        }
                    }
                }
                const uint4 rv = res_io_v[row_off_v];
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
                uint4 new_rv;
                __nv_bfloat162* nrp = reinterpret_cast<__nv_bfloat162*>(&new_rv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = __bfloat1622float2(rp[j]);
                    const float r0 = res[j * 2 + 0] + rf.x;
                    const float r1 = res[j * 2 + 1] + rf.y;
                    res[j * 2 + 0] = r0;
                    res[j * 2 + 1] = r1;
                    sq_sum = fmaf(r0, r0, sq_sum);
                    sq_sum = fmaf(r1, r1, sq_sum);
                    nrp[j] = __floats2bfloat162_rn(r0, r1);
                }
                res_io_v[row_off_v] = new_rv;
            }

            const float total_sq = block_reduce_sum<kDFlash2BlockThreads / 32>(sq_sum, s_reduce);
            const float rms_inv = rsqrtf(total_sq / (float)hidden_dim + rms_eps);

            if (tid < vec_hidden) {
                uint4 nv;
                __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&nv);
                if (nw_v != nullptr) {
                    const uint4 wv = nw_v[tid];
                    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __bfloat1622float2(wp[j]);
                        np[j] = __floats2bfloat162_rn(
                            res[j * 2 + 0] * rms_inv * wf.x,
                            res[j * 2 + 1] * rms_inv * wf.y);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        np[j] = __floats2bfloat162_rn(
                            res[j * 2 + 0] * rms_inv,
                            res[j * 2 + 1] * rms_inv);
                    }
                }
                out_v[row_off_v] = nv;
            }
        } else {
            const int64_t x_batch_base = (int64_t)b * (int64_t)block_size * (int64_t)hidden_dim;
            const int64_t row_off = x_batch_base + (int64_t)t * (int64_t)hidden_dim;
            float sq_sum = 0.0f;
            for (int c = tid; c < hidden_dim; c += kDFlash2BlockThreads) {
                const int g = c / group_size;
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
                        acc += w * bf16_to_f32(x_in[x_batch_base + (int64_t)t_src * (int64_t)hidden_dim + c]);
                    }
                }
                const float r = acc + bf16_to_f32(residual_io[row_off + c]);
                residual_io[row_off + c] = f32_to_bf16(r);
                sq_sum = fmaf(r, r, sq_sum);
            }
            const float total_sq = block_reduce_sum<kDFlash2BlockThreads / 32>(sq_sum, s_reduce);
            const float rms_inv = rsqrtf(total_sq / (float)hidden_dim + rms_eps);
            for (int c = tid; c < hidden_dim; c += kDFlash2BlockThreads) {
                const float r = bf16_to_f32(residual_io[row_off + c]);
                const float w = (norm_w != nullptr) ? bf16_to_f32(norm_w[c]) : 1.0f;
                norm_out[row_off + c] = f32_to_bf16(r * rms_inv * w);
            }
        }
    }
    es_internal::es_pdl_trigger();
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

    __shared__ float s_k[kDFlash2MaxHeadDim];
    __shared__ float s_reduce[kDFlash2AttnThreads / 32];

    es_internal::es_pdl_wait();
    if (b < bsz && t < n_new && kvh < num_kv_heads) {
        const int32_t slot = slot_ids[b];
        if (slot >= 0) {
            const int pos = (int)((int64_t)ring_pos[b] + (int64_t)t);
            const int64_t p64 = (int64_t)pos % (int64_t)ring_cap;
            const int p = (int)(p64 < 0 ? (p64 + ring_cap) : p64);

            const int64_t kv_stride = (int64_t)num_kv_heads * (int64_t)head_dim;
            const int64_t src_off = ((int64_t)b * (int64_t)n_new + (int64_t)t) * kv_stride + (int64_t)kvh * (int64_t)head_dim;
            const int64_t dst_off = ((int64_t)slot * (int64_t)ring_cap + (int64_t)p) * kv_stride + (int64_t)kvh * (int64_t)head_dim;

            for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
                s_k[d] = bf16_to_f32(k_new[src_off + d]);
                v_ring[dst_off + d] = v_new[src_off + d];
            }
            __syncthreads();

            es_internal_dflash2::apply_rmsnorm_rope_smem(s_k, k_norm_w, s_reduce, head_dim, pos, rope_theta, rms_eps);

            for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
                k_ring[dst_off + d] = f32_to_bf16(s_k[d]);
            }
        }
    }
    es_internal::es_pdl_trigger();
}

constexpr int kDFlash2MaxRingAppendLayers = 8;

struct DFlash2KvRingAppendMultiArgs {
    const __nv_bfloat16* k_new[kDFlash2MaxRingAppendLayers];
    const __nv_bfloat16* v_new[kDFlash2MaxRingAppendLayers];
    __nv_bfloat16* k_ring[kDFlash2MaxRingAppendLayers];
    __nv_bfloat16* v_ring[kDFlash2MaxRingAppendLayers];
    const __nv_bfloat16* k_norm_w[kDFlash2MaxRingAppendLayers];
};

__global__ __launch_bounds__(kDFlash2AttnThreads) void dflash2_kv_ring_append_multi_bf16_kernel(
    DFlash2KvRingAppendMultiArgs args,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_pos,
    int n_layers,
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
    const int bl  = (int)blockIdx.z;
    const int li  = bl / bsz;
    const int b   = bl - li * bsz;
    const int tid = (int)threadIdx.x;

    __shared__ float s_k[kDFlash2MaxHeadDim];
    __shared__ float s_reduce[kDFlash2AttnThreads / 32];

    es_internal::es_pdl_wait();
    if (li < n_layers && b < bsz && t < n_new && kvh < num_kv_heads) {
        const int32_t slot = slot_ids[b];
        if (slot >= 0) {
            const __nv_bfloat16* k_new = args.k_new[li];
            const __nv_bfloat16* v_new = args.v_new[li];
            __nv_bfloat16* k_ring = args.k_ring[li];
            __nv_bfloat16* v_ring = args.v_ring[li];
            const __nv_bfloat16* k_norm_w = args.k_norm_w[li];

            const int pos = (int)((int64_t)ring_pos[b] + (int64_t)t);
            const int64_t p64 = (int64_t)pos % (int64_t)ring_cap;
            const int p = (int)(p64 < 0 ? (p64 + ring_cap) : p64);

            const int64_t kv_stride = (int64_t)num_kv_heads * (int64_t)head_dim;
            const int64_t src_off = ((int64_t)b * (int64_t)n_new + (int64_t)t) * kv_stride + (int64_t)kvh * (int64_t)head_dim;
            const int64_t dst_off = ((int64_t)slot * (int64_t)ring_cap + (int64_t)p) * kv_stride + (int64_t)kvh * (int64_t)head_dim;

            for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
                s_k[d] = bf16_to_f32(k_new[src_off + d]);
                v_ring[dst_off + d] = v_new[src_off + d];
            }
            __syncthreads();

            es_internal_dflash2::apply_rmsnorm_rope_smem(s_k, k_norm_w, s_reduce, head_dim, pos, rope_theta, rms_eps);

            for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
                k_ring[dst_off + d] = f32_to_bf16(s_k[d]);
            }
        }
    }
    es_internal::es_pdl_trigger();
}


// ============================================================================
// 5. Embed draft block [root, mask, ..., mask] from FP16 table -> BF16
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_embed_block_bf16_vec8_kernel(
    const int32_t* __restrict__ d_root_tokens, int32_t mask_token_id,
    const half* __restrict__ target_embed_f16, __nv_bfloat16* __restrict__ x_out_bf16,
    int32_t bsz, int32_t block_size, int32_t hidden_dim, int32_t vocab_size)
{
    const int32_t vec_c = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    const int32_t vec_hidden = hidden_dim >> 3;
    const int32_t t = (int32_t)blockIdx.y, b = (int32_t)blockIdx.z;

    es_internal::es_pdl_wait();
    if (b < bsz && t < block_size && vec_c < vec_hidden) {
        int32_t tid = (t == 0) ? d_root_tokens[b] : mask_token_id;
        tid = (tid < 0) ? 0 : ((tid >= vocab_size) ? (vocab_size - 1) : tid);
        const int64_t src_idx = (int64_t)tid * (int64_t)vec_hidden + (int64_t)vec_c;
        const int64_t dst_idx = ((int64_t)b * (int64_t)block_size + (int64_t)t) * (int64_t)vec_hidden + (int64_t)vec_c;
        const uint4 sv = reinterpret_cast<const uint4*>(target_embed_f16)[src_idx];
        uint4 dv;
        const half2* sp = reinterpret_cast<const half2*>(&sv);
        __nv_bfloat162* dp = reinterpret_cast<__nv_bfloat162*>(&dv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 sf = __half22float2(sp[j]);
            dp[j] = __floats2bfloat162_rn(sf.x, sf.y);
        }
        reinterpret_cast<uint4*>(x_out_bf16)[dst_idx] = dv;
    }
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_embed_block_bf16_kernel(
    const int32_t* __restrict__ d_root_tokens, int32_t mask_token_id,
    const half* __restrict__ target_embed_f16, __nv_bfloat16* __restrict__ x_out_bf16,
    int32_t bsz, int32_t block_size, int32_t hidden_dim, int32_t vocab_size)
{
    const int32_t c = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    const int32_t t = (int32_t)blockIdx.y, b = (int32_t)blockIdx.z;

    es_internal::es_pdl_wait();
    if (b < bsz && t < block_size && c < hidden_dim) {
        int32_t tid = (t == 0) ? d_root_tokens[b] : mask_token_id;
        tid = (tid < 0) ? 0 : ((tid >= vocab_size) ? (vocab_size - 1) : tid);
        const int64_t src_idx = (int64_t)tid * (int64_t)hidden_dim + (int64_t)c;
        const int64_t dst_idx = ((int64_t)b * (int64_t)block_size + (int64_t)t) * (int64_t)hidden_dim + (int64_t)c;
        x_out_bf16[dst_idx] = f32_to_bf16(__half2float(target_embed_f16[src_idx]));
    }
    es_internal::es_pdl_trigger();
}

// ============================================================================
// 6. BF16 SwiGLU activation: out = silu(gate) * up in FP32
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_swiglu_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t vec_elems)
{
    constexpr float kLog2E = 1.4426950408889634f;
    const int64_t i = (int64_t)blockIdx.x * kDFlash2BlockThreads + (int64_t)threadIdx.x;
    es_internal::es_pdl_wait();
    if (i < vec_elems) {
        const uint4 gv = reinterpret_cast<const uint4*>(gate_bf16)[i];
        const uint4 uv = reinterpret_cast<const uint4*>(up_bf16)[i];
        uint4 ov;
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __bfloat1622float2(gp[j]);
            const float2 uf = __bfloat1622float2(up[j]);
            const float o0 = __fdividef(gf.x, 1.0f + es_internal_dflash2::dflash2_ex2_approx(-gf.x * kLog2E)) * uf.x;
            const float o1 = __fdividef(gf.y, 1.0f + es_internal_dflash2::dflash2_ex2_approx(-gf.y * kLog2E)) * uf.y;
            op[j] = __floats2bfloat162_rn(o0, o1);
        }
        reinterpret_cast<uint4*>(out_bf16)[i] = ov;
    }
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t total_elems)
{
    constexpr float kLog2E = 1.4426950408889634f;
    const int64_t i = (int64_t)blockIdx.x * kDFlash2BlockThreads + (int64_t)threadIdx.x;
    es_internal::es_pdl_wait();
    if (i < total_elems) {
        const float g = bf16_to_f32(gate_bf16[i]);
        const float u = bf16_to_f32(up_bf16[i]);
        out_bf16[i] = f32_to_bf16(__fdividef(g, 1.0f + es_internal_dflash2::dflash2_ex2_approx(-g * kLog2E)) * u);
    }
    es_internal::es_pdl_trigger();
}

// ============================================================================
// 7. BF16 in-place residual add: dst += addend in FP32
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_residual_add_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const __nv_bfloat16* __restrict__ addend_bf16,
    int32_t vec_elems)
{
    const int32_t i = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    es_internal::es_pdl_wait();
    if (i < vec_elems) {
        uint4 dv = reinterpret_cast<uint4*>(dst_bf16)[i];
        const uint4 av = reinterpret_cast<const uint4*>(addend_bf16)[i];
        __nv_bfloat162* dp = reinterpret_cast<__nv_bfloat162*>(&dv);
        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 df = __bfloat1622float2(dp[j]);
            const float2 af = __bfloat1622float2(ap[j]);
            dp[j] = __floats2bfloat162_rn(df.x + af.x, df.y + af.y);
        }
        reinterpret_cast<uint4*>(dst_bf16)[i] = dv;
    }
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const __nv_bfloat16* __restrict__ addend_bf16,
    int32_t elems)
{
    const int32_t i = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    es_internal::es_pdl_wait();
    if (i < elems) {
        dst_bf16[i] = f32_to_bf16(bf16_to_f32(dst_bf16[i]) + bf16_to_f32(addend_bf16[i]));
    }
    es_internal::es_pdl_trigger();
}

// ============================================================================
// 8. BF16 -> FP16 elementwise cast
// ============================================================================
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_cast_bf16_to_f16_vec8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    half* __restrict__ dst_f16,
    int32_t vec_elems)
{
    const int32_t i = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    es_internal::es_pdl_wait();
    if (i < vec_elems) {
        const uint4 sv = reinterpret_cast<const uint4*>(src_bf16)[i];
        uint4 dv;
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        half2* dp = reinterpret_cast<half2*>(&dv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 sf = __bfloat1622float2(sp[j]);
            const float c0 = isfinite(sf.x) ? fminf(fmaxf(sf.x, -65504.0f), 65504.0f) : 0.0f;
            const float c1 = isfinite(sf.y) ? fminf(fmaxf(sf.y, -65504.0f), 65504.0f) : 0.0f;
            dp[j] = __floats2half2_rn(c0, c1);
        }
        reinterpret_cast<uint4*>(dst_f16)[i] = dv;
    }
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_cast_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    half* __restrict__ dst_f16,
    int32_t elems)
{
    const int32_t i = (int32_t)blockIdx.x * kDFlash2BlockThreads + (int32_t)threadIdx.x;
    es_internal::es_pdl_wait();
    if (i < elems) {
        const float v = bf16_to_f32(src_bf16[i]);
        const float clamped = isfinite(v) ? fminf(fmaxf(v, -65504.0f), 65504.0f) : 0.0f;
        dst_f16[i] = __float2half(clamped);
    }
    es_internal::es_pdl_trigger();
}

}  // namespace


// ============================================================================
// Extern "C" Launch Entry Points
// ============================================================================

extern "C" int es_dflash2_tap_hc_mean_bf16(
    const float* streams_f32, const void* hidden_f16, void* tap_out,
    int bsz, int rows, int num_streams, int hidden_dim, int tap_slot, int num_taps, es_stream_t stream)
{
    if (tap_out == nullptr || bsz <= 0 || rows <= 0 || hidden_dim <= 0 ||
        num_taps <= 0 || tap_slot < 0 || tap_slot >= num_taps) return (int)cudaErrorInvalidValue;
    if (streams_f32 == nullptr && hidden_f16 == nullptr) return (int)cudaErrorInvalidValue;
    if (streams_f32 != nullptr && num_streams <= 0) return (int)cudaErrorInvalidValue;
    const int64_t total_rows_64 = (int64_t)bsz * (int64_t)rows;
    if (total_rows_64 <= 0 || total_rows_64 > 65535) return (int)cudaErrorInvalidValue;
    const int total_rows = (int)total_rows_64;
    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads, total_rows);
    return (int)es_internal::launch_kernel_pdl(
        dflash2_tap_hc_mean_bf16_kernel, grid, block, 0, reinterpret_cast<cudaStream_t>(stream),
        streams_f32, reinterpret_cast<const half*>(hidden_f16),
        reinterpret_cast<__nv_bfloat16*>(tap_out), total_rows, num_streams, hidden_dim, tap_slot, num_taps);
}

extern "C" int es_dflash2_dynamic_conv_bf16(
    const void* x_in, const void* base_kernel, const void* dyn_proj_out, void* x_out,
    int bsz, int block_size, int hidden_dim, int group_size, int kernel_size, int side, es_stream_t stream)
{
    if (x_in == nullptr || x_out == nullptr || bsz <= 0 || bsz > 65535 ||
        block_size <= 0 || block_size > 65535 ||
        hidden_dim <= 0 || group_size <= 0 || kernel_size <= 0 ||
        (hidden_dim % group_size) != 0 || (side != 0 && side != 1)) return (int)cudaErrorInvalidValue;
    const bool can_vec8 =
        ((((uintptr_t)x_in | (uintptr_t)x_out) & 15u) == 0u) &&
        (base_kernel == nullptr || (((uintptr_t)base_kernel & 15u) == 0u)) &&
        ((hidden_dim & 7) == 0) && ((group_size & 7) == 0);
    const dim3 block(kDFlash2BlockThreads);
    if (can_vec8) {
        const int vec_hidden = hidden_dim >> 3;
        const dim3 grid((vec_hidden + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads, block_size, bsz);
        return (int)es_internal::launch_kernel_pdl(
            dflash2_dynamic_conv_bf16_vec8_kernel, grid, block, 0, reinterpret_cast<cudaStream_t>(stream),
            reinterpret_cast<const __nv_bfloat16*>(x_in), reinterpret_cast<const __nv_bfloat16*>(base_kernel),
            reinterpret_cast<const __nv_bfloat16*>(dyn_proj_out), reinterpret_cast<__nv_bfloat16*>(x_out),
            bsz, block_size, hidden_dim, group_size, kernel_size, side);
    }
    const dim3 grid((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads, block_size, bsz);
    return (int)es_internal::launch_kernel_pdl(
        dflash2_dynamic_conv_bf16_kernel, grid, block, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const __nv_bfloat16*>(x_in), reinterpret_cast<const __nv_bfloat16*>(base_kernel),
        reinterpret_cast<const __nv_bfloat16*>(dyn_proj_out), reinterpret_cast<__nv_bfloat16*>(x_out),
        bsz, block_size, hidden_dim, group_size, kernel_size, side);
}

extern "C" int es_dflash2_dynamic_conv_res_rmsnorm_bf16(
    const void* x_in, const void* base_kernel, const void* dyn_proj_out,
    void* residual_io, const void* norm_w, void* norm_out,
    int bsz, int block_size, int hidden_dim, int group_size, int kernel_size, int side,
    float rms_eps, es_stream_t stream)
{
    if (x_in == nullptr || residual_io == nullptr || norm_out == nullptr ||
        bsz <= 0 || bsz > 65535 || block_size <= 0 || block_size > 65535 ||
        hidden_dim <= 0 || group_size <= 0 || kernel_size <= 0 ||
        (hidden_dim % group_size) != 0 || (side != 0 && side != 1) ||
        !isfinite(rms_eps) || rms_eps < 0.0f) return (int)cudaErrorInvalidValue;
    const bool can_vec8 =
        ((((uintptr_t)x_in | (uintptr_t)residual_io | (uintptr_t)norm_out) & 15u) == 0u) &&
        (base_kernel == nullptr || (((uintptr_t)base_kernel & 15u) == 0u)) &&
        (norm_w == nullptr || (((uintptr_t)norm_w & 15u) == 0u)) &&
        ((hidden_dim & 7) == 0) && ((group_size & 7) == 0);
    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid(block_size, bsz);
    return (int)es_internal::launch_kernel_pdl(
        dflash2_dynamic_conv_res_rmsnorm_bf16_kernel, grid, block, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const __nv_bfloat16*>(x_in),
        reinterpret_cast<const __nv_bfloat16*>(base_kernel),
        reinterpret_cast<const __nv_bfloat16*>(dyn_proj_out),
        reinterpret_cast<__nv_bfloat16*>(residual_io),
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<__nv_bfloat16*>(norm_out),
        bsz, block_size, hidden_dim, group_size, kernel_size, side, rms_eps, can_vec8 ? 1 : 0);
}

extern "C" int es_dflash2_kv_ring_append_bf16(
    const void* k_new, const void* v_new, void* k_ring, void* v_ring, const void* k_norm_w,
    const int32_t* slot_ids, const int32_t* ring_pos, int bsz, int n_new, int num_kv_heads,
    int head_dim, int ring_cap, float rope_theta, float rms_eps, es_stream_t stream)
{
    if (k_new == nullptr || v_new == nullptr || k_ring == nullptr || v_ring == nullptr ||
        slot_ids == nullptr || ring_pos == nullptr || bsz <= 0 || n_new <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || head_dim > kDFlash2MaxHeadDim || (head_dim & 1) != 0 || ring_cap <= 0 ||
        n_new > 65535 || bsz > 65535 || num_kv_heads > 65535) return (int)cudaErrorInvalidValue;
    const dim3 block(kDFlash2AttnThreads);
    const dim3 grid(num_kv_heads, n_new, bsz);
    return (int)es_internal::launch_kernel_pdl(
        dflash2_kv_ring_append_bf16_kernel, grid, block, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const __nv_bfloat16*>(k_new), reinterpret_cast<const __nv_bfloat16*>(v_new),
        reinterpret_cast<__nv_bfloat16*>(k_ring), reinterpret_cast<__nv_bfloat16*>(v_ring),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w), slot_ids, ring_pos,
        bsz, n_new, num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps);
}

extern "C" int es_dflash2_kv_ring_append_multi_bf16(
    const void* const* k_news, const void* const* v_news,
    void* const* k_rings, void* const* v_rings,
    const void* const* k_norm_ws, int n_layers,
    const int32_t* slot_ids, const int32_t* ring_pos, int bsz, int n_new, int num_kv_heads,
    int head_dim, int ring_cap, float rope_theta, float rms_eps, es_stream_t stream)
{
    if (k_news == nullptr || v_news == nullptr || k_rings == nullptr || v_rings == nullptr ||
        n_layers <= 0 || slot_ids == nullptr || ring_pos == nullptr || bsz <= 0 || n_new <= 0 ||
        num_kv_heads <= 0 || head_dim <= 0 || head_dim > kDFlash2MaxHeadDim || (head_dim & 1) != 0 ||
        ring_cap <= 0 || n_new > 65535 || bsz > 65535 || num_kv_heads > 65535) {
        return (int)cudaErrorInvalidValue;
    }
    if (n_layers <= kDFlash2MaxRingAppendLayers && (int64_t)bsz * (int64_t)n_layers <= 65535) {
        DFlash2KvRingAppendMultiArgs args{};
        for (int li = 0; li < n_layers; ++li) {
            if (k_news[li] == nullptr || v_news[li] == nullptr ||
                k_rings[li] == nullptr || v_rings[li] == nullptr) {
                return (int)cudaErrorInvalidValue;
            }
            args.k_new[li] = reinterpret_cast<const __nv_bfloat16*>(k_news[li]);
            args.v_new[li] = reinterpret_cast<const __nv_bfloat16*>(v_news[li]);
            args.k_ring[li] = reinterpret_cast<__nv_bfloat16*>(k_rings[li]);
            args.v_ring[li] = reinterpret_cast<__nv_bfloat16*>(v_rings[li]);
            args.k_norm_w[li] = (k_norm_ws != nullptr)
                ? reinterpret_cast<const __nv_bfloat16*>(k_norm_ws[li])
                : nullptr;
        }
        const dim3 block(kDFlash2AttnThreads);
        const dim3 grid(num_kv_heads, n_new, bsz * n_layers);
        return (int)es_internal::launch_kernel_pdl(
            dflash2_kv_ring_append_multi_bf16_kernel, grid, block, 0, reinterpret_cast<cudaStream_t>(stream),
            args, slot_ids, ring_pos, n_layers, bsz, n_new, num_kv_heads, head_dim,
            ring_cap, rope_theta, rms_eps);
    }
    for (int li = 0; li < n_layers; ++li) {
        const void* knw = (k_norm_ws != nullptr) ? k_norm_ws[li] : nullptr;
        int rc = es_dflash2_kv_ring_append_bf16(
            k_news[li], v_news[li], k_rings[li], v_rings[li], knw,
            slot_ids, ring_pos, bsz, n_new, num_kv_heads, head_dim,
            ring_cap, rope_theta, rms_eps, stream);
        if (rc != 0) return rc;
    }
    return 0;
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
    if ((((uintptr_t)target_embed_f16 | (uintptr_t)x_out_bf16) & 15u) == 0u && (hidden_dim & 7) == 0) {
        const int32_t vec_hidden = hidden_dim >> 3;
        const dim3 grid((unsigned)((vec_hidden + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads),
                        (unsigned)block_size, (unsigned)bsz);
        cudaError_t err = es_internal::launch_kernel_pdl(
            dflash2_embed_block_bf16_vec8_kernel,
            grid, block, 0, reinterpret_cast<cudaStream_t>(stream),
            d_root_tokens, mask_token_id,
            reinterpret_cast<const half*>(target_embed_f16),
            reinterpret_cast<__nv_bfloat16*>(x_out_bf16),
            bsz, block_size, hidden_dim, vocab_size);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    const dim3 grid((unsigned)((hidden_dim + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads),
                    (unsigned)block_size, (unsigned)bsz);

    cudaError_t err = es_internal::launch_kernel_pdl(
        dflash2_embed_block_bf16_kernel,
        grid, block, 0, reinterpret_cast<cudaStream_t>(stream),
        d_root_tokens, mask_token_id,
        reinterpret_cast<const half*>(target_embed_f16),
        reinterpret_cast<__nv_bfloat16*>(x_out_bf16),
        bsz, block_size, hidden_dim, vocab_size);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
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
    if ((((uintptr_t)gate_bf16 | (uintptr_t)up_bf16 | (uintptr_t)out_bf16) & 15) == 0 && (total & 7) == 0) {
        const int64_t vec_total = total >> 3;
        const int64_t blocks = (vec_total + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
        const cudaError_t err = es_internal::launch_kernel_pdl(
            dflash2_swiglu_bf16_vec8_kernel, dim3((unsigned)blocks), dim3(kDFlash2BlockThreads), 0,
            reinterpret_cast<cudaStream_t>(stream),
            reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
            reinterpret_cast<const __nv_bfloat16*>(up_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16), vec_total);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    const int64_t blocks = (total + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    const cudaError_t err = es_internal::launch_kernel_pdl(
        dflash2_swiglu_bf16_kernel, dim3((unsigned)blocks), dim3(kDFlash2BlockThreads), 0,
        reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), total);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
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

    if ((((uintptr_t)dst_bf16 | (uintptr_t)addend_bf16) & 15) == 0 && (elems & 7) == 0) {
        const int32_t vec_elems = elems >> 3;
        const int32_t blocks = (vec_elems + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
        cudaError_t err = es_internal::launch_kernel_pdl(
            dflash2_residual_add_bf16_vec8_kernel,
            dim3((unsigned)blocks, 1, 1), dim3(kDFlash2BlockThreads, 1, 1), 0,
            reinterpret_cast<cudaStream_t>(stream),
            reinterpret_cast<__nv_bfloat16*>(dst_bf16),
            reinterpret_cast<const __nv_bfloat16*>(addend_bf16), vec_elems);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    const int32_t blocks = (elems + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    cudaError_t err = es_internal::launch_kernel_pdl(
        dflash2_residual_add_bf16_kernel,
        dim3((unsigned)blocks, 1, 1), dim3(kDFlash2BlockThreads, 1, 1), 0,
        reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        reinterpret_cast<const __nv_bfloat16*>(addend_bf16), elems);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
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

    if ((((uintptr_t)src_bf16 | (uintptr_t)dst_f16) & 15) == 0 && (elems & 7) == 0) {
        const int32_t vec_elems = elems >> 3;
        const int32_t blocks = (vec_elems + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
        cudaError_t err = es_internal::launch_kernel_pdl(
            dflash2_cast_bf16_to_f16_vec8_kernel,
            dim3((unsigned)blocks, 1, 1), dim3(kDFlash2BlockThreads, 1, 1), 0,
            reinterpret_cast<cudaStream_t>(stream),
            reinterpret_cast<const __nv_bfloat16*>(src_bf16),
            reinterpret_cast<half*>(dst_f16), vec_elems);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    const int32_t blocks = (elems + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads;
    cudaError_t err = es_internal::launch_kernel_pdl(
        dflash2_cast_bf16_to_f16_kernel,
        dim3((unsigned)blocks, 1, 1), dim3(kDFlash2BlockThreads, 1, 1), 0,
        reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<half*>(dst_f16), elems);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}
