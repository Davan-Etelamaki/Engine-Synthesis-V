// Clean-room CUDA kernels for DFlash2 block-diffusion speculative drafting.
// Supports both sm_89 and sm_120a targets with zero per-thread local stack usage.

#include "dflash2_common.cuh"
#include "common/es_pdl.cuh"
#include <mutex>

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

            apply_rmsnorm_rope_smem(s_k, k_norm_w, s_reduce, head_dim, pos, rope_theta, rms_eps);

            for (int d = tid; d < head_dim; d += kDFlash2AttnThreads) {
                k_ring[dst_off + d] = f32_to_bf16(s_k[d]);
            }
        }
    }
    es_internal::es_pdl_trigger();
}

// ============================================================================
// 4. Bidirectional sliding-window attention with fused QK-RMSNorm + RoPE
// ============================================================================

constexpr int kDFlash2TiledAttnWarps = kDFlash2AttnThreads / 32;  // 4 warps (128 threads)

struct DFlash2SplitKScratch {
    float* o_part = nullptr;
    size_t cap_o = 0;
    float* ml_part = nullptr;
    size_t cap_ml = 0;
};

static bool get_dflash2_splitk_scratch(
    size_t need_o,
    size_t need_ml,
    cudaStream_t stream,
    float** out_o,
    float** out_ml)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static std::mutex mu;
    static DFlash2SplitKScratch bufs[16];
    std::lock_guard<std::mutex> lock(mu);
    DFlash2SplitKScratch& b = bufs[dev];

    if (b.o_part != nullptr && b.cap_o >= need_o &&
        b.ml_part != nullptr && b.cap_ml >= need_ml) {
        *out_o = b.o_part;
        *out_ml = b.ml_part;
        return true;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }

    if (b.o_part == nullptr || b.cap_o < need_o) {
        if (b.o_part) {
            cudaStreamSynchronize(stream);
            cudaFree(b.o_part);
            b.o_part = nullptr;
            b.cap_o = 0;
        }
        const size_t alloc_o = need_o < (4ULL << 20) ? (4ULL << 20) : need_o;
        if (cudaMalloc(&b.o_part, alloc_o * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        b.cap_o = alloc_o;
    }
    if (b.ml_part == nullptr || b.cap_ml < need_ml) {
        if (b.ml_part) {
            cudaStreamSynchronize(stream);
            cudaFree(b.ml_part);
            b.ml_part = nullptr;
            b.cap_ml = 0;
        }
        const size_t alloc_ml = need_ml < (1ULL << 18) ? (1ULL << 18) : need_ml;
        if (cudaMalloc(&b.ml_part, alloc_ml * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        b.cap_ml = alloc_ml;
    }
    *out_o = b.o_part;
    *out_ml = b.ml_part;
    return true;
}

__device__ __forceinline__ float dflash2_ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t dflash2_pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    const uint16_t a = __bfloat16_as_ushort(lo);
    const uint16_t b = __bfloat16_as_ushort(hi);
    return (uint32_t)a | ((uint32_t)b << 16);
}

__device__ __forceinline__ uint32_t dflash2_pack_f32x2_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void dflash2_mma_m16n8k16_bf16(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dflash2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void dflash2_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ float dflash2_quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float dflash2_quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ int dflash2_ring_slot_index(
    int pos0,
    int eff_ctx,
    int idx,
    int ring_cap)
{
    const int64_t raw_p = ((int64_t)pos0 - (int64_t)eff_ctx + (int64_t)idx) % (int64_t)ring_cap;
    return (int)(raw_p < 0 ? (raw_p + (int64_t)ring_cap) : raw_p);
}

// Warp-local RMSNorm + half-split NEOX RoPE in registers using preloaded norm weights and inv_freq.
// Lane l holds dims [l, l + 32, ..., l + (HD/32 - 1)*32], so every RoPE pair
// (d, d + HD/2) resides in the same thread for HD in {64, 128, 256}.
template <int HD>
__device__ __forceinline__ void apply_rmsnorm_rope_warp_regs_precomp(
    float (&reg)[HD / 32],
    const float (&w_reg)[HD / 32],
    const float (&inv_freq)[HD / 64],
    int pos,
    float rms_eps)
{
    constexpr int D_PER_LANE = HD / 32;
    constexpr int HALF_D_PER_LANE = D_PER_LANE / 2;

    float sq_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) {
        sq_sum += reg[i] * reg[i];
    }
    const float total_sq = warp_reduce_sum(sq_sum);
    const float rms_inv = rsqrtf(total_sq / (float)HD + rms_eps);

    #pragma unroll
    for (int i = 0; i < D_PER_LANE; ++i) {
        reg[i] = reg[i] * rms_inv * w_reg[i];
    }

    const float fpos = (float)pos;
    #pragma unroll
    for (int j = 0; j < HALF_D_PER_LANE; ++j) {
        const float angle = fpos * inv_freq[j];
        float s_ang = 0.0f;
        float c_ang = 0.0f;
        __sincosf(angle, &s_ang, &c_ang);
        const float x0 = reg[j];
        const float x1 = reg[j + HALF_D_PER_LANE];
        reg[j]                   = x0 * c_ang - x1 * s_ang;
        reg[j + HALF_D_PER_LANE] = x1 * c_ang + x0 * s_ang;
    }
}

template <int HD>
__global__ __launch_bounds__(kDFlash2AttnThreads, 4) void dflash2_bidir_sliding_attn_splitk_mma_bf16_kernel(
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
    float* __restrict__ o_part,
    float* __restrict__ ml_part,
    int bsz,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int ring_cap,
    int launch_splits,
    float rope_theta,
    float rms_eps)
{
    constexpr int D_PER_LANE = HD / 32;
    constexpr int HALF_D_PER_LANE = D_PER_LANE / 2;
    constexpr int VEC_PER_ROW = HD / 8;
    constexpr int TOTAL_TILE_VECS = 16 * VEC_PER_ROW;
    constexpr int K_STEPS = HD / 16;
    constexpr int O_TILES_PER_WARP = (HD / 4) / 8;  // 2 for HD=64, 4 for HD=128, 8 for HD=256
    constexpr int SMEM_STRIDE = HD + 8;             // +16 bytes/row eliminates 8-way bank conflicts

    const int q_tile   = (int)blockIdx.x;
    const int kvh_b    = (int)blockIdx.y;
    const int split_id = (int)blockIdx.z;
    const int kvh      = kvh_b % num_kv_heads;
    const int b        = kvh_b / num_kv_heads;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;  // 0..7
    const int tlg  = lane & 3;   // 0..3

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int total_q   = block_size * gqa_ratio;
    const int q_base    = q_tile * 16;

    const bool cta_valid = (b < bsz && kvh < num_kv_heads && split_id < launch_splits && q_base < total_q);

    // Precompute independent metadata, RoPE inv_freq, and static norm weights before PDL wait.
    int pos0 = 0;
    int32_t slot = -1;
    int eff_ctx = 0;
    bool has_ring = false;
    int active_splits = 0;
    int kv_start = 0;
    int kv_end = 0;
    int64_t q_blk_base = 0;
    float inv_freq[HALF_D_PER_LANE];
    float qw_reg[D_PER_LANE];

    if (cta_valid) {
        pos0 = (base_pos != nullptr) ? base_pos[b] : 0;
        slot = (slot_ids != nullptr) ? slot_ids[b] : -1;
        eff_ctx = (ctx_lens != nullptr) ? ctx_lens[b] : 0;
        if (eff_ctx < 0) eff_ctx = 0;
        if (eff_ctx > ring_cap) eff_ctx = ring_cap;
        has_ring = (slot >= 0 && eff_ctx > 0 && ring_cap > 0 && k_ring != nullptr && v_ring != nullptr);
        if (!has_ring) eff_ctx = 0;

        active_splits = (eff_ctx >= 128) ? 32 : 8;
        if (active_splits > launch_splits) active_splits = launch_splits;

        const int total_kv = eff_ctx + block_size;
        const int kv_per_split = (total_kv + active_splits - 1) / active_splits;
        kv_start = split_id * kv_per_split;
        kv_end = (kv_start + kv_per_split < total_kv) ? (kv_start + kv_per_split) : total_kv;
        q_blk_base = (int64_t)(b * num_kv_heads + kvh) * (int64_t)total_q;

        if (split_id < active_splits && kv_start < kv_end) {
            const float log2_theta = log2f(rope_theta);
            #pragma unroll
            for (int j = 0; j < HALF_D_PER_LANE; ++j) {
                const int d0 = lane + j * 32;
                const float exponent = -2.0f * (float)d0 / (float)HD;
                inv_freq[j] = exp2f(exponent * log2_theta);
            }
            #pragma unroll
            for (int i = 0; i < D_PER_LANE; ++i) {
                qw_reg[i] = (q_norm_w != nullptr) ? bf16_to_f32(q_norm_w[lane + i * 32]) : 1.0f;
            }
        }
    }

    alignas(16) __shared__ __nv_bfloat16 s_q[16][SMEM_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_k[16][SMEM_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_v[16][SMEM_STRIDE];

    es_internal::es_pdl_wait();

    if (cta_valid) {
        if (split_id >= active_splits || kv_start >= kv_end) {
            if (warp == 0 && tlg == 0) {
                const int gq0 = q_base + gid;
                const int gq1 = q_base + gid + 8;
                if (gq0 < total_q) {
                    const int64_t ml_off = ((q_blk_base + gq0) * launch_splits + split_id) * 2;
                    ml_part[ml_off + 0] = -INFINITY;
                    ml_part[ml_off + 1] = 0.0f;
                }
                if (gq1 < total_q) {
                    const int64_t ml_off = ((q_blk_base + gq1) * launch_splits + split_id) * 2;
                    ml_part[ml_off + 0] = -INFINITY;
                    ml_part[ml_off + 1] = 0.0f;
                }
            }
        } else {
            // Load 16 Q rows with fused RMSNorm + RoPE into s_q[16][SMEM_STRIDE]
            for (int r = warp; r < 16; r += kDFlash2TiledAttnWarps) {
                const int gq = q_base + r;
                if (gq < total_q) {
                    const int qt = gq / gqa_ratio;
                    const int qh = kvh * gqa_ratio + (gq % gqa_ratio);
                    const int64_t q_off =
                        (((int64_t)b * (int64_t)block_size + (int64_t)qt) * (int64_t)num_q_heads + (int64_t)qh) * (int64_t)HD;
                    float q_reg[D_PER_LANE];
                    #pragma unroll
                    for (int i = 0; i < D_PER_LANE; ++i) {
                        q_reg[i] = bf16_to_f32(q_in[q_off + lane + i * 32]);
                    }
                    apply_rmsnorm_rope_warp_regs_precomp<HD>(q_reg, qw_reg, inv_freq, pos0 + qt, rms_eps);
                    #pragma unroll
                    for (int i = 0; i < D_PER_LANE; ++i) {
                        s_q[r][lane + i * 32] = f32_to_bf16(q_reg[i]);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < D_PER_LANE; ++i) {
                        s_q[r][lane + i * 32] = f32_to_bf16(0.0f);
                    }
                }
            }
            __syncthreads();

            const float scale_log2 = rsqrtf((float)HD) * 1.4426950408889634f;
            float m_lo = -INFINITY;
            float m_hi = -INFINITY;
            float l_lo = 0.0f;
            float l_hi = 0.0f;

            float o_acc[O_TILES_PER_WARP][4];
            #pragma unroll
            for (int j = 0; j < O_TILES_PER_WARP; ++j) {
                o_acc[j][0] = 0.0f;
                o_acc[j][1] = 0.0f;
                o_acc[j][2] = 0.0f;
                o_acc[j][3] = 0.0f;
            }

            const int64_t kv_row_stride = (int64_t)num_kv_heads * (int64_t)HD;
            const int64_t kvh_off       = (int64_t)kvh * (int64_t)HD;
            const int64_t ring_slot_base = has_ring ? ((int64_t)slot * (int64_t)ring_cap * kv_row_stride + kvh_off) : 0;
            const int p_start = has_ring ? dflash2_ring_slot_index(pos0, eff_ctx, 0, ring_cap) : 0;
            const int64_t blk_batch_base = (int64_t)b * (int64_t)block_size * kv_row_stride + kvh_off;
            const int warp_d0 = warp * (HD / 4);

            for (int t0 = kv_start; t0 < kv_end; t0 += 16) {
                const int tile_n = (kv_end - t0 < 16) ? (kv_end - t0) : 16;

                // Cooperative vectorized load of s_v (and ring rows of s_k)
                #pragma unroll
                for (int u = tid; u < TOTAL_TILE_VECS; u += kDFlash2AttnThreads) {
                    const int r = u / VEC_PER_ROW;
                    const int v_idx = u & (VEC_PER_ROW - 1);
                    if (r < tile_n) {
                        const int kv_idx = t0 + r;
                        if (kv_idx < eff_ctx) {
                            const int p_sum = p_start + kv_idx;
                            const int p = (p_sum >= ring_cap) ? (p_sum - ring_cap) : p_sum;
                            const int64_t kv_off = ring_slot_base + (int64_t)p * kv_row_stride;
                            reinterpret_cast<uint4*>(&s_k[r][0])[v_idx] =
                                reinterpret_cast<const uint4*>(k_ring + kv_off)[v_idx];
                            reinterpret_cast<uint4*>(&s_v[r][0])[v_idx] =
                                reinterpret_cast<const uint4*>(v_ring + kv_off)[v_idx];
                        } else {
                            const int blk_t = kv_idx - eff_ctx;
                            const int64_t kv_off = blk_batch_base + (int64_t)blk_t * kv_row_stride;
                            reinterpret_cast<uint4*>(&s_v[r][0])[v_idx] =
                                reinterpret_cast<const uint4*>(v_block + kv_off)[v_idx];
                        }
                    } else {
                        reinterpret_cast<uint4*>(&s_k[r][0])[v_idx] = make_uint4(0u, 0u, 0u, 0u);
                        reinterpret_cast<uint4*>(&s_v[r][0])[v_idx] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }

                // Fused K-RMSNorm + RoPE for any draft-block rows in this tile
                if (t0 + tile_n > eff_ctx) {
                    float kw_reg[D_PER_LANE];
                    #pragma unroll
                    for (int i = 0; i < D_PER_LANE; ++i) {
                        kw_reg[i] = (k_norm_w != nullptr) ? bf16_to_f32(k_norm_w[lane + i * 32]) : 1.0f;
                    }
                    for (int r = warp; r < tile_n; r += kDFlash2TiledAttnWarps) {
                        const int kv_idx = t0 + r;
                        if (kv_idx >= eff_ctx) {
                            const int blk_t = kv_idx - eff_ctx;
                            const int64_t kv_off = blk_batch_base + (int64_t)blk_t * kv_row_stride;
                            float k_reg[D_PER_LANE];
                            #pragma unroll
                            for (int i = 0; i < D_PER_LANE; ++i) {
                                k_reg[i] = bf16_to_f32(k_block[kv_off + lane + i * 32]);
                            }
                            apply_rmsnorm_rope_warp_regs_precomp<HD>(k_reg, kw_reg, inv_freq, pos0 + blk_t, rms_eps);
                            #pragma unroll
                            for (int i = 0; i < D_PER_LANE; ++i) {
                                s_k[r][lane + i * 32] = f32_to_bf16(k_reg[i]);
                            }
                        }
                    }
                }
                __syncthreads();

                // S = Q @ K^T via ldmatrix.x4 + mma.m16n8k16 (2 N-tiles of 8 -> 16x16 scores)
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int ld_row = lane & 15;
                const int ld_col_off = (lane >> 4) * 8;
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    const int k_col = ks * 16 + ld_col_off;
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    dflash2_ldmatrix_x4(a0, a1, a2, a3, &s_q[ld_row][k_col]);
                    dflash2_ldmatrix_x4(b00, b10, b01, b11, &s_k[ld_row][k_col]);
                    dflash2_mma_m16n8k16_bf16(s0, a0, a1, a2, a3, b00, b01);
                    dflash2_mma_m16n8k16_bf16(s1, a0, a1, a2, a3, b10, b11);
                }

                const int c0 = tlg * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c0 + 9;
                if (tile_n == 16) {
                    s0[0] *= scale_log2; s0[1] *= scale_log2; s0[2] *= scale_log2; s0[3] *= scale_log2;
                    s1[0] *= scale_log2; s1[1] *= scale_log2; s1[2] *= scale_log2; s1[3] *= scale_log2;
                } else {
                    s0[0] = (c0 < tile_n) ? (s0[0] * scale_log2) : -INFINITY;
                    s0[1] = (c1 < tile_n) ? (s0[1] * scale_log2) : -INFINITY;
                    s0[2] = (c0 < tile_n) ? (s0[2] * scale_log2) : -INFINITY;
                    s0[3] = (c1 < tile_n) ? (s0[3] * scale_log2) : -INFINITY;
                    s1[0] = (c2 < tile_n) ? (s1[0] * scale_log2) : -INFINITY;
                    s1[1] = (c3 < tile_n) ? (s1[1] * scale_log2) : -INFINITY;
                    s1[2] = (c2 < tile_n) ? (s1[2] * scale_log2) : -INFINITY;
                    s1[3] = (c3 < tile_n) ? (s1[3] * scale_log2) : -INFINITY;
                }

                // Online base-2 softmax via ex2.approx.f32 (ex2(-inf) == 0.0f)
                const float tile_m_lo = dflash2_quad_reduce_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
                const float tile_m_hi = dflash2_quad_reduce_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
                const float m_lo_new = fmaxf(m_lo, tile_m_lo);
                const float m_hi_new = fmaxf(m_hi, tile_m_hi);
                const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : dflash2_ex2_approx(m_lo - m_lo_new);
                const float alpha_hi = (m_hi == -INFINITY) ? 0.0f : dflash2_ex2_approx(m_hi - m_hi_new);

                const float m_lo_sub = (m_lo_new == -INFINITY) ? 0.0f : m_lo_new;
                const float m_hi_sub = (m_hi_new == -INFINITY) ? 0.0f : m_hi_new;
                const float p00 = dflash2_ex2_approx(s0[0] - m_lo_sub);
                const float p01 = dflash2_ex2_approx(s0[1] - m_lo_sub);
                const float p10 = dflash2_ex2_approx(s1[0] - m_lo_sub);
                const float p11 = dflash2_ex2_approx(s1[1] - m_lo_sub);
                const float p02 = dflash2_ex2_approx(s0[2] - m_hi_sub);
                const float p03 = dflash2_ex2_approx(s0[3] - m_hi_sub);
                const float p12 = dflash2_ex2_approx(s1[2] - m_hi_sub);
                const float p13 = dflash2_ex2_approx(s1[3] - m_hi_sub);

                l_lo = l_lo * alpha_lo + dflash2_quad_reduce_sum((p00 + p01) + (p10 + p11));
                l_hi = l_hi * alpha_hi + dflash2_quad_reduce_sum((p02 + p03) + (p12 + p13));
                m_lo = m_lo_new;
                m_hi = m_hi_new;

                const uint32_t pa0 = dflash2_pack_f32x2_bf16(p00, p01);
                const uint32_t pa1 = dflash2_pack_f32x2_bf16(p02, p03);
                const uint32_t pa2 = dflash2_pack_f32x2_bf16(p10, p11);
                const uint32_t pa3 = dflash2_pack_f32x2_bf16(p12, p13);

                // Rescale O_acc and accumulate P @ V via ldmatrix.x2.trans + mma.m16n8k16
                #pragma unroll
                for (int j = 0; j < O_TILES_PER_WARP; ++j) {
                    o_acc[j][0] *= alpha_lo;
                    o_acc[j][1] *= alpha_lo;
                    o_acc[j][2] *= alpha_hi;
                    o_acc[j][3] *= alpha_hi;

                    uint32_t vb0, vb1;
                    dflash2_ldmatrix_x2_trans(vb0, vb1, &s_v[ld_row][warp_d0 + j * 8]);
                    dflash2_mma_m16n8k16_bf16(o_acc[j], pa0, pa1, pa2, pa3, vb0, vb1);
                }

                if (t0 + 16 < kv_end) {
                    __syncthreads();
                }
            }

            // Write partial O (64-bit float2 stores) and (m, l) for this split
            const int gq0 = q_base + gid;
            const int gq1 = q_base + gid + 8;
            if (gq0 < total_q) {
                const int64_t o_base = ((q_blk_base + gq0) * launch_splits + split_id) * HD;
                #pragma unroll
                for (int j = 0; j < O_TILES_PER_WARP; ++j) {
                    const int d = warp_d0 + j * 8 + tlg * 2;
                    *reinterpret_cast<float2*>(&o_part[o_base + d]) = make_float2(o_acc[j][0], o_acc[j][1]);
                }
                if (warp == 0 && tlg == 0) {
                    const int64_t ml_off = ((q_blk_base + gq0) * launch_splits + split_id) * 2;
                    *reinterpret_cast<float2*>(&ml_part[ml_off]) = make_float2(m_lo, l_lo);
                }
            }
            if (gq1 < total_q) {
                const int64_t o_base = ((q_blk_base + gq1) * launch_splits + split_id) * HD;
                #pragma unroll
                for (int j = 0; j < O_TILES_PER_WARP; ++j) {
                    const int d = warp_d0 + j * 8 + tlg * 2;
                    *reinterpret_cast<float2*>(&o_part[o_base + d]) = make_float2(o_acc[j][2], o_acc[j][3]);
                }
                if (warp == 0 && tlg == 0) {
                    const int64_t ml_off = ((q_blk_base + gq1) * launch_splits + split_id) * 2;
                    *reinterpret_cast<float2*>(&ml_part[ml_off]) = make_float2(m_hi, l_hi);
                }
            }
        }
    }

    es_internal::es_pdl_trigger();
}

template <int HD>
__global__ __launch_bounds__(kDFlash2AttnThreads, 4) void dflash2_bidir_sliding_attn_splitk_merge_bf16_kernel(
    const float* __restrict__ o_part,
    const float* __restrict__ ml_part,
    const int32_t* __restrict__ ctx_lens,
    __nv_bfloat16* __restrict__ attn_out,
    int bsz,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int ring_cap,
    int launch_splits)
{
    constexpr int D_PER_LANE = HD / 32;

    const int kvh = (int)blockIdx.y;
    const int b   = (int)blockIdx.z;
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int total_q   = block_size * gqa_ratio;
    const int gq = (int)blockIdx.x * kDFlash2TiledAttnWarps + warp;
    const bool active = (b < bsz && kvh < num_kv_heads && gq < total_q);

    int active_splits = 0;
    int64_t q_global = 0;
    int64_t ml_base = 0;
    int64_t o_q_base = 0;
    int64_t q_off = 0;
    if (active) {
        int eff_ctx = (ctx_lens != nullptr) ? ctx_lens[b] : 0;
        if (eff_ctx < 0) eff_ctx = 0;
        if (eff_ctx > ring_cap) eff_ctx = ring_cap;
        active_splits = (eff_ctx >= 128) ? 32 : 8;
        if (active_splits > launch_splits) active_splits = launch_splits;

        q_global = (int64_t)(b * num_kv_heads + kvh) * (int64_t)total_q + (int64_t)gq;
        ml_base  = q_global * (int64_t)launch_splits * 2;
        o_q_base = q_global * (int64_t)launch_splits * (int64_t)HD;
        const int qt = gq / gqa_ratio;
        const int qh = kvh * gqa_ratio + (gq % gqa_ratio);
        q_off = (((int64_t)b * (int64_t)block_size + (int64_t)qt) * (int64_t)num_q_heads + (int64_t)qh) * (int64_t)HD;
    }

    es_internal::es_pdl_wait();

    if (active) {
        float m_s = -INFINITY;
        float l_s = 0.0f;
        if (lane < active_splits) {
            const float2 ml = *reinterpret_cast<const float2*>(&ml_part[ml_base + (int64_t)lane * 2]);
            m_s = ml.x;
            l_s = ml.y;
        }

        const float m_max = warp_reduce_max(m_s);
        const bool valid_s = (lane < active_splits && l_s > 0.0f && m_max > -INFINITY);
        const float scale_s = valid_s ? dflash2_ex2_approx(m_s - m_max) : 0.0f;
        const float l_total = warp_reduce_sum(valid_s ? (scale_s * l_s) : 0.0f);
        uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, valid_s);

        float acc[D_PER_LANE];
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            acc[i] = 0.0f;
        }

        while (active_mask != 0u) {
            const int s = __ffs((int)active_mask) - 1;
            active_mask &= active_mask - 1u;
            const float w = __shfl_sync(0xFFFFFFFFu, scale_s, s);
            const float* o_src = o_part + o_q_base + (int64_t)s * (int64_t)HD;
            #pragma unroll
            for (int i = 0; i < D_PER_LANE; ++i) {
                acc[i] = fmaf(w, o_src[lane + i * 32], acc[i]);
            }
        }

        const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
        #pragma unroll
        for (int i = 0; i < D_PER_LANE; ++i) {
            attn_out[q_off + lane + i * 32] = f32_to_bf16(acc[i] * inv_l);
        }
    }

    es_internal::es_pdl_trigger();
}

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
    if (slot >= 0 && eff_ctx > 0 && ring_cap > 0 && k_ring != nullptr && v_ring != nullptr) {
        const int64_t ring_slot_base = (int64_t)slot * (int64_t)ring_cap * (int64_t)num_kv_heads * (int64_t)head_dim;
        const int64_t kv_row_stride  = (int64_t)num_kv_heads * (int64_t)head_dim;
        const int64_t kvh_off        = (int64_t)kvh * (int64_t)head_dim;

        for (int idx = 0; idx < eff_ctx; ++idx) {
            const int p = dflash2_ring_slot_index(pos0, eff_ctx, idx, ring_cap);
            const int64_t kv_off = ring_slot_base + (int64_t)p * kv_row_stride + kvh_off;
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
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t total_elems)
{
    const int64_t i = (int64_t)blockIdx.x * kDFlash2BlockThreads + (int64_t)threadIdx.x;
    es_internal::es_pdl_wait();
    if (i < total_elems) {
        const float g = bf16_to_f32(gate_bf16[i]);
        const float u = bf16_to_f32(up_bf16[i]);
        out_bf16[i] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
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
    if (x_in == nullptr || x_out == nullptr || bsz <= 0 || block_size <= 0 ||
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

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int64_t total_q64 = (int64_t)block_size * (int64_t)gqa_ratio;
    const bool aligned16 =
        (((uintptr_t)k_block | (uintptr_t)v_block |
          (uintptr_t)k_ring  | (uintptr_t)v_ring) & 15u) == 0u;
    const bool use_splitk_mma =
        aligned16 &&
        ((int64_t)num_kv_heads * (int64_t)bsz) <= 65535 &&
        num_kv_heads <= 65535 &&
        bsz <= 65535 &&
        total_q64 > 0 &&
        (head_dim == 64 || head_dim == 128 || head_dim == 256);

    if (use_splitk_mma) {
        const int launch_splits = (ring_cap >= 128) ? 32 : 8;
        const size_t total_q_all = (size_t)bsz * (size_t)num_kv_heads * (size_t)total_q64;
        const size_t need_o  = total_q_all * (size_t)launch_splits * (size_t)head_dim;
        const size_t need_ml = total_q_all * (size_t)launch_splits * 2u;
        float* o_part = nullptr;
        float* ml_part = nullptr;
        cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
        if (get_dflash2_splitk_scratch(need_o, need_ml, cu_stream, &o_part, &ml_part)) {
            const dim3 block(kDFlash2AttnThreads);
            const dim3 grid_s1(
                (unsigned)((total_q64 + 15) / 16),
                (unsigned)(num_kv_heads * bsz),
                (unsigned)launch_splits);
            const dim3 grid_s2(
                (unsigned)((total_q64 + kDFlash2TiledAttnWarps - 1) / kDFlash2TiledAttnWarps),
                (unsigned)num_kv_heads,
                (unsigned)bsz);
            cudaError_t err = cudaSuccess;
            auto launch_splitk = [&]<int HD>() {
                err = es_internal::launch_kernel_pdl(
                    dflash2_bidir_sliding_attn_splitk_mma_bf16_kernel<HD>,
                    grid_s1, block, 0, cu_stream,
                    reinterpret_cast<const __nv_bfloat16*>(q_in),
                    reinterpret_cast<const __nv_bfloat16*>(k_block),
                    reinterpret_cast<const __nv_bfloat16*>(v_block),
                    reinterpret_cast<const __nv_bfloat16*>(k_ring),
                    reinterpret_cast<const __nv_bfloat16*>(v_ring),
                    reinterpret_cast<const __nv_bfloat16*>(q_norm_w),
                    reinterpret_cast<const __nv_bfloat16*>(k_norm_w),
                    slot_ids, ctx_lens, base_pos,
                    o_part, ml_part,
                    bsz, block_size, num_q_heads, num_kv_heads, ring_cap, launch_splits,
                    rope_theta, rms_eps);
                if (err != cudaSuccess) return;
                err = es_internal::launch_kernel_pdl(
                    dflash2_bidir_sliding_attn_splitk_merge_bf16_kernel<HD>,
                    grid_s2, block, 0, cu_stream,
                    o_part, ml_part, ctx_lens,
                    reinterpret_cast<__nv_bfloat16*>(attn_out),
                    bsz, block_size, num_q_heads, num_kv_heads, ring_cap, launch_splits);
            };
            if (head_dim == 64) {
                launch_splitk.template operator()<64>();
            } else if (head_dim == 128) {
                launch_splitk.template operator()<128>();
            } else {
                launch_splitk.template operator()<256>();
            }
            return (int)err;
        }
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
