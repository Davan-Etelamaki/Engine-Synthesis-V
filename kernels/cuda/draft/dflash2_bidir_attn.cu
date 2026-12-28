// Clean-room CUDA kernels for DFlash2 bidirectional sliding-window attention.
// Supports both sm_89 and sm_120a targets with zero per-thread local stack usage.

#include "dflash2_kernels_internal.cuh"
#include "common/es_pdl.cuh"
#include <mutex>
#include <vector>

namespace {

// ============================================================================
// 4. Bidirectional sliding-window attention with fused QK-RMSNorm + RoPE
// ============================================================================

constexpr int kDFlash2TiledAttnWarps = kDFlash2AttnThreads / 32;  // 4 warps (128 threads)

struct DFlash2SplitKScratch {
    float* o_part = nullptr;
    size_t cap_o = 0;
    float* ml_part = nullptr;
    size_t cap_ml = 0;
    cudaStream_t last_stream = nullptr;
    std::vector<void*> retired;

    ~DFlash2SplitKScratch() {
        // Never synchronize a raw cached stream in a static destructor: the stream may
        // already be destroyed before process exit, causing SIGSEGV in cuStreamSynchronize.
        last_stream = nullptr;
        if (o_part != nullptr) {
            (void)cudaFree(o_part);
            o_part = nullptr;
        }
        if (ml_part != nullptr) {
            (void)cudaFree(ml_part);
            ml_part = nullptr;
        }
        for (void* p : retired) {
            if (p != nullptr) {
                (void)cudaFree(p);
            }
        }
        retired.clear();
        (void)cudaGetLastError();
    }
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
        const size_t alloc_o = need_o < (16ULL << 20) ? (16ULL << 20) : need_o;
        float* new_o = nullptr;
        if (cudaMalloc(&new_o, alloc_o * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (b.o_part != nullptr) {
            // Retain old buffer so any previously captured CUDA graph holding its address cannot UAF.
            b.retired.push_back(b.o_part);
        }
        b.o_part = new_o;
        b.cap_o = alloc_o;
    }
    if (b.ml_part == nullptr || b.cap_ml < need_ml) {
        const size_t alloc_ml = need_ml < (1ULL << 19) ? (1ULL << 19) : need_ml;
        float* new_ml = nullptr;
        if (cudaMalloc(&new_ml, alloc_ml * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (b.ml_part != nullptr) {
            b.retired.push_back(b.ml_part);
        }
        b.ml_part = new_ml;
        b.cap_ml = alloc_ml;
    }
    *out_o = b.o_part;
    *out_ml = b.ml_part;
    b.last_stream = stream;
    return true;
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
    __nv_bfloat16* __restrict__ attn_out,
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

        active_splits = (eff_ctx >= 512) ? 16 : 8;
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
            if (active_splits > 1 && warp == 0 && tlg == 0) {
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
                    s0[0] *= scale_log2;
                    s0[1] *= scale_log2;
                    s0[2] *= scale_log2;
                    s0[3] *= scale_log2;
                    s1[0] *= scale_log2;
                    s1[1] *= scale_log2;
                    s1[2] *= scale_log2;
                    s1[3] *= scale_log2;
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
                const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : es_internal_dflash2::dflash2_ex2_approx(m_lo - m_lo_new);
                const float alpha_hi = (m_hi == -INFINITY) ? 0.0f : es_internal_dflash2::dflash2_ex2_approx(m_hi - m_hi_new);

                const float m_lo_sub = (m_lo_new == -INFINITY) ? 0.0f : m_lo_new;
                const float m_hi_sub = (m_hi_new == -INFINITY) ? 0.0f : m_hi_new;
                const float p00 = es_internal_dflash2::dflash2_ex2_approx(s0[0] - m_lo_sub);
                const float p01 = es_internal_dflash2::dflash2_ex2_approx(s0[1] - m_lo_sub);
                const float p10 = es_internal_dflash2::dflash2_ex2_approx(s1[0] - m_lo_sub);
                const float p11 = es_internal_dflash2::dflash2_ex2_approx(s1[1] - m_lo_sub);
                const float p02 = es_internal_dflash2::dflash2_ex2_approx(s0[2] - m_hi_sub);
                const float p03 = es_internal_dflash2::dflash2_ex2_approx(s0[3] - m_hi_sub);
                const float p12 = es_internal_dflash2::dflash2_ex2_approx(s1[2] - m_hi_sub);
                const float p13 = es_internal_dflash2::dflash2_ex2_approx(s1[3] - m_hi_sub);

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

            const int gq0 = q_base + gid;
            const int gq1 = q_base + gid + 8;
            if (active_splits == 1) {
                // Direct-write fast path: write final BF16 output directly to attn_out (zero o_part/ml_part traffic)
                const float inv_l_lo = (l_lo > 0.0f) ? __fdividef(1.0f, l_lo) : 0.0f;
                const float inv_l_hi = (l_hi > 0.0f) ? __fdividef(1.0f, l_hi) : 0.0f;
                if (gq0 < total_q) {
                    const int qt = gq0 / gqa_ratio;
                    const int qh = kvh * gqa_ratio + (gq0 % gqa_ratio);
                    const int64_t q_off =
                        (((int64_t)b * (int64_t)block_size + (int64_t)qt) * (int64_t)num_q_heads + (int64_t)qh) * (int64_t)HD;
                    #pragma unroll
                    for (int j = 0; j < O_TILES_PER_WARP; ++j) {
                        const int d = warp_d0 + j * 8 + tlg * 2;
                        attn_out[q_off + d]     = f32_to_bf16(o_acc[j][0] * inv_l_lo);
                        attn_out[q_off + d + 1] = f32_to_bf16(o_acc[j][1] * inv_l_lo);
                    }
                }
                if (gq1 < total_q) {
                    const int qt = gq1 / gqa_ratio;
                    const int qh = kvh * gqa_ratio + (gq1 % gqa_ratio);
                    const int64_t q_off =
                        (((int64_t)b * (int64_t)block_size + (int64_t)qt) * (int64_t)num_q_heads + (int64_t)qh) * (int64_t)HD;
                    #pragma unroll
                    for (int j = 0; j < O_TILES_PER_WARP; ++j) {
                        const int d = warp_d0 + j * 8 + tlg * 2;
                        attn_out[q_off + d]     = f32_to_bf16(o_acc[j][2] * inv_l_hi);
                        attn_out[q_off + d + 1] = f32_to_bf16(o_acc[j][3] * inv_l_hi);
                    }
                }
            } else {
                // Write partial O (64-bit float2 stores) and (m, l) for this split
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
        active_splits = (eff_ctx >= 512) ? 16 : 8;
        if (active_splits > launch_splits) active_splits = launch_splits;

        q_global = (int64_t)(b * num_kv_heads + kvh) * (int64_t)total_q + (int64_t)gq;
        ml_base  = q_global * (int64_t)launch_splits * 2;
        o_q_base = q_global * (int64_t)launch_splits * (int64_t)HD;
        const int qt = gq / gqa_ratio;
        const int qh = kvh * gqa_ratio + (gq % gqa_ratio);
        q_off = (((int64_t)b * (int64_t)block_size + (int64_t)qt) * (int64_t)num_q_heads + (int64_t)qh) * (int64_t)HD;
    }

    es_internal::es_pdl_wait();

    if (active && active_splits > 1) {
        float m_s = -INFINITY;
        float l_s = 0.0f;
        if (lane < active_splits) {
            const float2 ml = *reinterpret_cast<const float2*>(&ml_part[ml_base + (int64_t)lane * 2]);
            m_s = ml.x;
            l_s = ml.y;
        }

        const float m_max = warp_reduce_max(m_s);
        const bool valid_s = (lane < active_splits && l_s > 0.0f && m_max > -INFINITY);
        const float scale_s = valid_s ? es_internal_dflash2::dflash2_ex2_approx(m_s - m_max) : 0.0f;
        const float l_total = warp_reduce_sum(valid_s ? (scale_s * l_s) : 0.0f);
        uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, valid_s);

        const float inv_l = (l_total > 0.0f) ? __fdividef(1.0f, l_total) : 0.0f;
        if constexpr (D_PER_LANE >= 4) {
            constexpr int VEC4_PER_LANE = D_PER_LANE / 4;
            float4 acc[VEC4_PER_LANE];
            #pragma unroll
            for (int i = 0; i < VEC4_PER_LANE; ++i) {
                acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }

            while (active_mask != 0u) {
                const int s = __ffs((int)active_mask) - 1;
                active_mask &= active_mask - 1u;
                const float w = __shfl_sync(0xFFFFFFFFu, scale_s, s);
                const float4* o_src4 = reinterpret_cast<const float4*>(o_part + o_q_base + (int64_t)s * (int64_t)HD);
                #pragma unroll
                for (int i = 0; i < VEC4_PER_LANE; ++i) {
                    const float4 v = o_src4[lane + i * 32];
                    acc[i].x = fmaf(w, v.x, acc[i].x);
                    acc[i].y = fmaf(w, v.y, acc[i].y);
                    acc[i].z = fmaf(w, v.z, acc[i].z);
                    acc[i].w = fmaf(w, v.w, acc[i].w);
                }
            }

            #pragma unroll
            for (int i = 0; i < VEC4_PER_LANE; ++i) {
                const int d = (lane + i * 32) * 4;
                attn_out[q_off + d + 0] = f32_to_bf16(acc[i].x * inv_l);
                attn_out[q_off + d + 1] = f32_to_bf16(acc[i].y * inv_l);
                attn_out[q_off + d + 2] = f32_to_bf16(acc[i].z * inv_l);
                attn_out[q_off + d + 3] = f32_to_bf16(acc[i].w * inv_l);
            }
        } else {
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

            #pragma unroll
            for (int i = 0; i < D_PER_LANE; ++i) {
                attn_out[q_off + lane + i * 32] = f32_to_bf16(acc[i] * inv_l);
            }
        }
    }

    es_internal::es_pdl_trigger();
}

template <int HD>
__global__ __launch_bounds__(kDFlash2AttnThreads, 4) void dflash2_bidir_sliding_attn_fused_mma_bf16_kernel(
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
    int ring_cap,
    float rope_theta,
    float rms_eps)
{
    constexpr int D_PER_LANE = HD / 32;
    constexpr int HALF_D_PER_LANE = D_PER_LANE / 2;
    constexpr int VEC_PER_ROW = HD / 8;
    constexpr int TOTAL_TILE_VECS = 16 * VEC_PER_ROW;
    constexpr int K_STEPS = HD / 16;
    constexpr int O_TILES_PER_WARP = (HD / 4) / 8;
    constexpr int SMEM_STRIDE = HD + 8;

    const int q_tile = (int)blockIdx.x;
    const int kvh_b  = (int)blockIdx.y;
    const int kvh    = kvh_b % num_kv_heads;
    const int b      = kvh_b / num_kv_heads;

    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tlg  = lane & 3;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int total_q   = block_size * gqa_ratio;
    const int q_base    = q_tile * 16;

    const bool cta_valid = (b < bsz && kvh < num_kv_heads && q_base < total_q);

    int pos0 = 0;
    int32_t slot = -1;
    int eff_ctx = 0;
    bool has_ring = false;
    int total_kv = 0;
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
        total_kv = eff_ctx + block_size;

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

    alignas(16) __shared__ __nv_bfloat16 s_q[16][SMEM_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_k[16][SMEM_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_v[16][SMEM_STRIDE];

    es_internal::es_pdl_wait();

    if (cta_valid) {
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

        const int64_t kv_row_stride  = (int64_t)num_kv_heads * (int64_t)HD;
        const int64_t kvh_off        = (int64_t)kvh * (int64_t)HD;
        const int64_t ring_slot_base = has_ring ? ((int64_t)slot * (int64_t)ring_cap * kv_row_stride + kvh_off) : 0;
        const int p_start            = has_ring ? dflash2_ring_slot_index(pos0, eff_ctx, 0, ring_cap) : 0;
        const int64_t blk_batch_base = (int64_t)b * (int64_t)block_size * kv_row_stride + kvh_off;
        const int warp_d0            = warp * (HD / 4);

        for (int t0 = 0; t0 < total_kv; t0 += 16) {
            const int tile_n = (total_kv - t0 < 16) ? (total_kv - t0) : 16;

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
                s0[0] *= scale_log2;
                s0[1] *= scale_log2;
                s0[2] *= scale_log2;
                s0[3] *= scale_log2;
                s1[0] *= scale_log2;
                s1[1] *= scale_log2;
                s1[2] *= scale_log2;
                s1[3] *= scale_log2;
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

            const float tile_m_lo = dflash2_quad_reduce_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
            const float tile_m_hi = dflash2_quad_reduce_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));
            const float m_lo_new = fmaxf(m_lo, tile_m_lo);
            const float m_hi_new = fmaxf(m_hi, tile_m_hi);
            const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : es_internal_dflash2::dflash2_ex2_approx(m_lo - m_lo_new);
            const float alpha_hi = (m_hi == -INFINITY) ? 0.0f : es_internal_dflash2::dflash2_ex2_approx(m_hi - m_hi_new);

            const float m_lo_sub = (m_lo_new == -INFINITY) ? 0.0f : m_lo_new;
            const float m_hi_sub = (m_hi_new == -INFINITY) ? 0.0f : m_hi_new;
            const float p00 = es_internal_dflash2::dflash2_ex2_approx(s0[0] - m_lo_sub);
            const float p01 = es_internal_dflash2::dflash2_ex2_approx(s0[1] - m_lo_sub);
            const float p10 = es_internal_dflash2::dflash2_ex2_approx(s1[0] - m_lo_sub);
            const float p11 = es_internal_dflash2::dflash2_ex2_approx(s1[1] - m_lo_sub);
            const float p02 = es_internal_dflash2::dflash2_ex2_approx(s0[2] - m_hi_sub);
            const float p03 = es_internal_dflash2::dflash2_ex2_approx(s0[3] - m_hi_sub);
            const float p12 = es_internal_dflash2::dflash2_ex2_approx(s1[2] - m_hi_sub);
            const float p13 = es_internal_dflash2::dflash2_ex2_approx(s1[3] - m_hi_sub);

            l_lo = l_lo * alpha_lo + dflash2_quad_reduce_sum((p00 + p01) + (p10 + p11));
            l_hi = l_hi * alpha_hi + dflash2_quad_reduce_sum((p02 + p03) + (p12 + p13));
            m_lo = m_lo_new;
            m_hi = m_hi_new;

            const uint32_t pa0 = dflash2_pack_f32x2_bf16(p00, p01);
            const uint32_t pa1 = dflash2_pack_f32x2_bf16(p02, p03);
            const uint32_t pa2 = dflash2_pack_f32x2_bf16(p10, p11);
            const uint32_t pa3 = dflash2_pack_f32x2_bf16(p12, p13);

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

            if (t0 + 16 < total_kv) {
                __syncthreads();
            }
        }

        const float inv_l_lo = (l_lo > 0.0f) ? __fdividef(1.0f, l_lo) : 0.0f;
        const float inv_l_hi = (l_hi > 0.0f) ? __fdividef(1.0f, l_hi) : 0.0f;
        const int gq0 = q_base + gid;
        const int gq1 = q_base + gid + 8;
        if (gq0 < total_q) {
            const int qt = gq0 / gqa_ratio;
            const int qh = kvh * gqa_ratio + (gq0 % gqa_ratio);
            const int64_t q_off =
                (((int64_t)b * (int64_t)block_size + (int64_t)qt) * (int64_t)num_q_heads + (int64_t)qh) * (int64_t)HD;
            #pragma unroll
            for (int j = 0; j < O_TILES_PER_WARP; ++j) {
                const int d = warp_d0 + j * 8 + tlg * 2;
                attn_out[q_off + d]     = f32_to_bf16(o_acc[j][0] * inv_l_lo);
                attn_out[q_off + d + 1] = f32_to_bf16(o_acc[j][1] * inv_l_lo);
            }
        }
        if (gq1 < total_q) {
            const int qt = gq1 / gqa_ratio;
            const int qh = kvh * gqa_ratio + (gq1 % gqa_ratio);
            const int64_t q_off =
                (((int64_t)b * (int64_t)block_size + (int64_t)qt) * (int64_t)num_q_heads + (int64_t)qh) * (int64_t)HD;
            #pragma unroll
            for (int j = 0; j < O_TILES_PER_WARP; ++j) {
                const int d = warp_d0 + j * 8 + tlg * 2;
                attn_out[q_off + d]     = f32_to_bf16(o_acc[j][2] * inv_l_hi);
                attn_out[q_off + d + 1] = f32_to_bf16(o_acc[j][3] * inv_l_hi);
            }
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

    es_internal_dflash2::apply_rmsnorm_rope_smem(s_q, q_norm_w, s_reduce, head_dim, pos0 + qt, rope_theta, rms_eps);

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

        es_internal_dflash2::apply_rmsnorm_rope_smem(s_k, k_norm_w, s_reduce, head_dim, pos0 + kt, rope_theta, rms_eps);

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


}  // namespace

// ============================================================================
// Extern "C" Launch Entry Points
// ============================================================================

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
        cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
        if (ring_cap <= 512) {
            const dim3 block(kDFlash2AttnThreads);
            const dim3 grid_fused(
                (unsigned)((total_q64 + 15) / 16),
                (unsigned)(num_kv_heads * bsz),
                1u);
            cudaError_t err = cudaSuccess;
            auto launch_fused = [&]<int HD>() {
                err = es_internal::launch_kernel_pdl(
                    dflash2_bidir_sliding_attn_fused_mma_bf16_kernel<HD>,
                    grid_fused, block, 0, cu_stream,
                    reinterpret_cast<const __nv_bfloat16*>(q_in),
                    reinterpret_cast<const __nv_bfloat16*>(k_block),
                    reinterpret_cast<const __nv_bfloat16*>(v_block),
                    reinterpret_cast<const __nv_bfloat16*>(k_ring),
                    reinterpret_cast<const __nv_bfloat16*>(v_ring),
                    reinterpret_cast<const __nv_bfloat16*>(q_norm_w),
                    reinterpret_cast<const __nv_bfloat16*>(k_norm_w),
                    slot_ids, ctx_lens, base_pos,
                    reinterpret_cast<__nv_bfloat16*>(attn_out),
                    bsz, block_size, num_q_heads, num_kv_heads, ring_cap,
                    rope_theta, rms_eps);
            };
            if (head_dim == 64) {
                launch_fused.template operator()<64>();
            } else if (head_dim == 128) {
                launch_fused.template operator()<128>();
            } else {
                launch_fused.template operator()<256>();
            }
            return (int)err;
        }
        const int launch_splits = (ring_cap >= 512) ? 16 : 8;
        const size_t total_q_all = (size_t)bsz * (size_t)num_kv_heads * (size_t)total_q64;
        const size_t need_o  = total_q_all * (size_t)launch_splits * (size_t)head_dim;
        const size_t need_ml = total_q_all * (size_t)launch_splits * 2u;
        float* o_part = nullptr;
        float* ml_part = nullptr;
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
                    o_part, ml_part, reinterpret_cast<__nv_bfloat16*>(attn_out),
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


extern "C" int es_dflash2_prealloc_splitk_scratch(
    int max_bsz,
    int block_size,
    int num_q_heads,
    int head_dim,
    int ring_cap,
    es_stream_t stream)
{
    if (max_bsz <= 0 || block_size <= 0 || num_q_heads <= 0 || head_dim <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (ring_cap <= 512) {
        return (int)cudaSuccess;
    }
    const int launch_splits = (ring_cap >= 512) ? 16 : 8;
    const size_t total_q_all = (size_t)max_bsz * (size_t)num_q_heads * (size_t)block_size;
    const size_t need_o  = total_q_all * (size_t)launch_splits * (size_t)head_dim;
    const size_t need_ml = total_q_all * (size_t)launch_splits * 2u;
    float* o_part = nullptr;
    float* ml_part = nullptr;
    if (!get_dflash2_splitk_scratch(need_o, need_ml, reinterpret_cast<cudaStream_t>(stream), &o_part, &ml_part)) {
        return (int)cudaErrorMemoryAllocation;
    }
    return (int)cudaSuccess;
}
