#include "es_kernels/kv_attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr float kLog2E = 1.44269504088896340736f;
static constexpr float kCondRescaleTau = 8.0f;  // log2(256)
static constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ float ptx_ex2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Portable FP8 E4M3 (non-negative probability range [0, 448]) quantize-dequantize.
// Works identically across sm_87, sm_89, and sm_120a.
__device__ __forceinline__ float quant_dequant_fp8_e4m3_nonneg(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x >= kFp8E4M3Max) return kFp8E4M3Max;
    // E4M3 bias = 7, min normal = 2^-6, min subnormal = 2^-9.
    const float min_normal = 0.015625f;     // 2^-6
    const float sub_step = 0.001953125f;    // 2^-9
    if (x < min_normal) {
        return rintf(x / sub_step) * sub_step;
    }
    uint32_t bits = __float_as_uint(x);
    // Round mantissa from 23 bits to 3 bits (round-to-nearest-even).
    uint32_t rounding = 0x0007FFFFu + ((bits >> 20) & 1u);
    bits = (bits + rounding) & 0xFFF00000u;
    float q = __uint_as_float(bits);
    return (q > kFp8E4M3Max) ? kFp8E4M3Max : q;
}

// ============================================================================
// Kernel 1: Log2-Domain Conditional Softmax Rescaling Attention
// - Scale-fused Q fragment: Q_scaled = (sm_scale * log2(e)) * Q loaded once
// - Conditional rescaling in log2 domain with threshold tau = 8.0 = log2(256)
// - Optional FP8 fixed-P-scale exp_offset = log2(fp8_v_scale * 448) folding
// - Hardware ex2.approx.ftz.f32 exponentiation
// ============================================================================

static constexpr int kCondWarps = 4;
static constexpr int kCondThreads = kCondWarps * 32;  // 128
static constexpr int kCondBc = 32;
static constexpr int kCondMaxHeadDim = 256;

__global__ void attn_log2_cond_rescale_f16_kernel(
    const half* __restrict__ q,          // [bsz, q_len, num_q_heads, head_dim]
    const half* __restrict__ k,          // [bsz, kv_len, num_kv_heads, head_dim]
    const half* __restrict__ v,          // [bsz, kv_len, num_kv_heads, head_dim]
    half* __restrict__ out,              // [bsz, q_len, num_q_heads, head_dim]
    uint64_t* __restrict__ d_rescale_cnt,
    uint64_t* __restrict__ d_tile_cnt,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float fp8_v_scale,
    int32_t causal,
    int32_t q_offset)
{
    extern __shared__ half smem_kv[];
    __shared__ float sh_scores[kCondWarps][kCondBc];
    half* s_k = smem_kv;                           // [kCondBc, head_dim]
    half* s_v = smem_kv + kCondBc * head_dim;      // [kCondBc, head_dim]

    const int q_block = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa_ratio;
    const int q_row = q_block * kCondWarps + warp_id;
    const bool row_valid = (q_row < q_len);

    const float s2 = sm_scale * kLog2E;
    const bool use_fp8_p = (fp8_v_scale > 0.0f);
    const float p_scale = use_fp8_p ? (fp8_v_scale * kFp8E4M3Max) : 1.0f;
    const float inv_p_scale = use_fp8_p ? (1.0f / p_scale) : 1.0f;
    const float exp_offset = use_fp8_p ? log2f(p_scale) : 0.0f;

    const int d_iters = (head_dim + 31) / 32;  // <= 8 for head_dim <= 256
    float q_fused[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Load Q once and fold sm_scale * log2(e) directly into Q fragment.
    if (row_valid) {
        const size_t q_off =
            ((static_cast<size_t>(b) * q_len + q_row) * num_q_heads + qh) * head_dim;
        const half* q_ptr = q + q_off;
        #pragma unroll
        for (int di = 0; di < 8; ++di) {
            if (di < d_iters) {
                const int d = di * 32 + lane;
                if (d < head_dim) q_fused[di] = __half2float(q_ptr[d]) * s2;
            }
        }
    }

    const int max_kv_for_block = causal
        ? min(kv_len, q_offset + q_block * kCondWarps + kCondWarps)
        : kv_len;
    const int row_causal_limit = causal ? (q_offset + q_row + 1) : kv_len;

    const size_t kv_batch_base =
        static_cast<size_t>(b) * kv_len * num_kv_heads * head_dim;
    const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * head_dim;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    uint32_t local_rescales = 0u;
    uint32_t local_tiles = 0u;

    for (int t0 = 0; t0 < max_kv_for_block; t0 += kCondBc) {
        const int tile_len = min(kCondBc, max_kv_for_block - t0);

        // Cooperative load of K and V tiles into shared memory.
        const int total_elems = tile_len * head_dim;
        for (int idx = tid; idx < total_elems; idx += kCondThreads) {
            const int lt = idx / head_dim;
            const int d = idx - lt * head_dim;
            const size_t src_off =
                kv_batch_base + static_cast<size_t>(t0 + lt) * kv_tok_stride +
                static_cast<size_t>(kvh) * head_dim + d;
            s_k[idx] = k[src_off];
            s_v[idx] = v[src_off];
        }
        __syncthreads();

        if (row_valid && t0 < row_causal_limit) {
            const int valid_tile_len = min(tile_len, row_causal_limit - t0);
            float tile_max = -INFINITY;

            // Compute S_fused = (s2 * Q) * K^T for this tile.
            for (int lt = 0; lt < valid_tile_len; ++lt) {
                const half* k_row = s_k + lt * head_dim;
                float dot = 0.0f;
                #pragma unroll
                for (int di = 0; di < 8; ++di) {
                    if (di < d_iters) {
                        const int d = di * 32 + lane;
                        if (d < head_dim) dot = fmaf(q_fused[di], __half2float(k_row[d]), dot);
                    }
                }
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
                }
                if (lane == 0) sh_scores[warp_id][lt] = dot;
                tile_max = fmaxf(tile_max, dot);
            }
            __syncwarp();

            // Conditional softmax rescaling in log2 domain (tau = 8.0 = log2(256) for FP32 P;
            // tau = 0.0 in FP8 fixed-P-scale mode so P_fp8 <= v_s * 448 never saturates E4M3).
            const float m_next = fmaxf(m_i, tile_max);
            const bool is_first_tile = (l_i == 0.0f);
            const float delta2 = is_first_tile ? (-INFINITY) : (m_i - m_next);
            const float rescale_tau = use_fp8_p ? 0.0f : kCondRescaleTau;
            const bool need_rescale = is_first_tile || (delta2 < -rescale_tau);

            if (lane == 0) {
                local_tiles += 1u;
                if (need_rescale && !is_first_tile) {
                    local_rescales += 1u;
                }
            }

            float m_eff = m_i;
            if (need_rescale) {
                if (!is_first_tile) {
                    const float alpha = ptx_ex2_approx_ftz(delta2);
                    #pragma unroll
                    for (int di = 0; di < 8; ++di) {
                        if (di < d_iters) o_acc[di] *= alpha;
                    }
                    l_i *= alpha;
                }
                m_i = m_next;
                m_eff = m_next;
            }

            // Accumulate P * V with optional FP8 fixed-P-scale exp_offset folding.
            const float shift = m_eff - exp_offset;
            float tile_sum = 0.0f;
            for (int lt = 0; lt < valid_tile_len; ++lt) {
                float p_val = ptx_ex2_approx_ftz(sh_scores[warp_id][lt] - shift);
                if (use_fp8_p) {
                    p_val = quant_dequant_fp8_e4m3_nonneg(p_val);
                }
                tile_sum += p_val;
                const float pv_weight = use_fp8_p ? (p_val * inv_p_scale) : p_val;
                const half* v_row = s_v + lt * head_dim;
                #pragma unroll
                for (int di = 0; di < 8; ++di) {
                    if (di < d_iters) {
                        const int d = di * 32 + lane;
                        if (d < head_dim) o_acc[di] = fmaf(pv_weight, __half2float(v_row[d]), o_acc[di]);
                    }
                }
            }
            // Multiply warp-reduced tile_sum once by 1/(v_s * 448) in FP8 mode.
            l_i += use_fp8_p ? (tile_sum * inv_p_scale) : tile_sum;
        }
        __syncthreads();
    }

    if (row_valid) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const size_t o_off =
            ((static_cast<size_t>(b) * q_len + q_row) * num_q_heads + qh) * head_dim;
        half* o_ptr = out + o_off;
        #pragma unroll
        for (int di = 0; di < 8; ++di) {
            if (di < d_iters) {
                const int d = di * 32 + lane;
                if (d < head_dim) o_ptr[d] = __float2half_rn(o_acc[di] * inv_l);
            }
        }
        if (lane == 0) {
            if (d_rescale_cnt != nullptr && local_rescales > 0u) {
                atomicAdd(reinterpret_cast<unsigned long long*>(d_rescale_cnt),
                          static_cast<unsigned long long>(local_rescales));
            }
            if (d_tile_cnt != nullptr && local_tiles > 0u) {
                atomicAdd(reinterpret_cast<unsigned long long*>(d_tile_cnt),
                          static_cast<unsigned long long>(local_tiles));
            }
        }
    }
}

// ============================================================================
// Kernel 2: Split-D + M4N2 Warp Layout Attention (4M x 2N, O(1) SMEM w.r.t. D)
// - Br = 64, Bc = 64, 8 warps = 256 threads (m_warp = warp_id % 4, n_warp = warp_id / 4)
// - peer_warp = warp_id ^ 4
// - Split-D chunking: kDChunk = 64 => SMEM strictly O(1) w.r.t. head_dim D (up to 512)
// - Halves O-accumulator registers per thread to D/4 FP32 regs (64 at D=256, 128 at D=512)
// - Single-barrier cross-N-warp softmax: separate s_max / s_sum exchange regions,
//   Piggybacks tile_sum visibility on the P-staging __syncthreads().
// ============================================================================

static constexpr int kM4N2Br = 64;
static constexpr int kM4N2Bc = 64;
static constexpr int kM4N2DChunk = 64;
static constexpr int kM4N2Threads = 256;
static constexpr int kM4N2MaxChunks = 8;  // D <= 512

struct SplitDM4N2Smem {
    half q_chunk[kM4N2Br][kM4N2DChunk];   // 8 KiB
    half kv_chunk[kM4N2Bc][kM4N2DChunk];  // 8 KiB (reused for K in QK and V in PV)
    float p_tile[kM4N2Br][kM4N2Bc];       // 16 KiB
    float exch_max[8][16];                // 512 B (separate from exch_sum)
    float exch_sum[8][16];                // 512 B (separate from exch_max)
};

template <int kDChunks>
__global__ void attn_splitd_m4n2_f16_kernel(
    const half* __restrict__ q,          // [bsz, q_len, num_q_heads, head_dim]
    const half* __restrict__ k,          // [bsz, kv_len, num_kv_heads, head_dim]
    const half* __restrict__ v,          // [bsz, kv_len, num_kv_heads, head_dim]
    half* __restrict__ out,              // [bsz, q_len, num_q_heads, head_dim]
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset)
{
    __shared__ SplitDM4N2Smem smem;

    const int q_block = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int m_warp = warp_id & 3;       // 0..3 -> 16 rows each
    const int n_warp = warp_id >> 2;      // 0..1 -> splits Bc (32 each) and DChunk (32 each)
    const int peer_warp = warp_id ^ 4;

    const int row_sub = lane >> 2;        // 0..7
    const int col_sub = lane & 3;         // 0..3 (4 lanes per row)

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa_ratio;

    const float s2 = sm_scale * kLog2E;
    const int q_base = q_block * kM4N2Br;

    // Exactly D / 4 FP32 O-accumulator registers per thread:
    // 2 r_pass rows * kDChunks chunks * 8 cols per lane = 16 * (D / 64) = D / 4.
    float o_acc[2][kDChunks][8];
    #pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
        #pragma unroll
        for (int dc = 0; dc < kDChunks; ++dc) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                o_acc[rp][dc][c] = 0.0f;
            }
        }
    }

    float m_i[2] = {-INFINITY, -INFINITY};
    float l_i[2] = {0.0f, 0.0f};

    const int max_kv_for_block = causal
        ? min(kv_len, q_offset + q_base + kM4N2Br)
        : kv_len;

    const size_t q_batch_base =
        static_cast<size_t>(b) * q_len * num_q_heads * head_dim;
    const size_t q_tok_stride = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t kv_batch_base =
        static_cast<size_t>(b) * kv_len * num_kv_heads * head_dim;
    const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * head_dim;

    for (int t0 = 0; t0 < max_kv_for_block; t0 += kM4N2Bc) {
        const int tile_kv = min(kM4N2Bc, max_kv_for_block - t0);

        // Scores for this thread's 2 rows x 8 K-columns (out of 32 owned by n_warp).
        float s_reg[2][8];
        #pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                s_reg[rp][c] = 0.0f;
            }
        }

        // Split-D QK GEMM: O(1) SMEM per DChunk = 64.
        for (int dc = 0; dc < kDChunks; ++dc) {
            const int d0 = dc * kM4N2DChunk;
            // Cooperative load Q[64][64] and K[64][64] (4096 halfs = 16 per thread).
            for (int idx = tid; idx < kM4N2Br * kM4N2DChunk; idx += kM4N2Threads) {
                const int r = idx >> 6;
                const int c = idx & 63;
                const int qr = q_base + r;
                const int d = d0 + c;
                half qv = __float2half_rn(0.0f);
                if (qr < q_len && d < head_dim) {
                    qv = q[q_batch_base + static_cast<size_t>(qr) * q_tok_stride +
                           static_cast<size_t>(qh) * head_dim + d];
                }
                smem.q_chunk[r][c] = qv;

                half kv_val = __float2half_rn(0.0f);
                if (r < tile_kv && d < head_dim) {
                    kv_val = k[kv_batch_base + static_cast<size_t>(t0 + r) * kv_tok_stride +
                               static_cast<size_t>(kvh) * head_dim + d];
                }
                smem.kv_chunk[r][c] = kv_val;
            }
            __syncthreads();

            // Accumulate partial dot products for this D-chunk.
            #pragma unroll
            for (int rp = 0; rp < 2; ++rp) {
                const int row_cta = m_warp * 16 + rp * 8 + row_sub;
                const int k_col_base = n_warp * 32 + col_sub * 8;
                for (int d = 0; d < kM4N2DChunk; ++d) {
                    const float qf = __half2float(smem.q_chunk[row_cta][d]);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float kf = __half2float(smem.kv_chunk[k_col_base + c][d]);
                        s_reg[rp][c] = fmaf(qf, kf, s_reg[rp][c]);
                    }
                }
            }
            __syncthreads();
        }

        // Phase 1: Single-barrier cross-N-warp softmax (max reduction).
        float local_max[2];
        #pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int row_local = rp * 8 + row_sub;
            const int qr = q_base + m_warp * 16 + row_local;
            const int row_limit = causal ? (q_offset + qr + 1) : kv_len;
            const int k_col_base = n_warp * 32 + col_sub * 8;
            float mx = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int kt = t0 + k_col_base + c;
                if (qr < q_len && (k_col_base + c) < tile_kv && kt < row_limit) {
                    s_reg[rp][c] *= s2;
                    mx = fmaxf(mx, s_reg[rp][c]);
                } else {
                    s_reg[rp][c] = -INFINITY;
                }
            }
            // Reduce across the 4 lanes of this row in this warp.
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            local_max[rp] = mx;
            if (col_sub == 0) {
                smem.exch_max[warp_id][row_local] = mx;
            }
        }
        // Single softmax barrier: publishes exch_max across peer N-warps.
        __syncthreads();

        float alpha_reg[2];
        float my_sum[2];
        #pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int row_local = rp * 8 + row_sub;
            const int row_cta = m_warp * 16 + row_local;
            const int k_col_base = n_warp * 32 + col_sub * 8;
            const float peer_max = smem.exch_max[peer_warp][row_local];
            const float tile_max = fmaxf(local_max[rp], peer_max);

            float alpha = 1.0f;
            float m_eff = m_i[rp];
            if (tile_max > -INFINITY) {
                const float m_next = fmaxf(m_i[rp], tile_max);
                const bool is_first = (l_i[rp] == 0.0f);
                const float delta2 = is_first ? (-INFINITY) : (m_i[rp] - m_next);
                if (is_first || delta2 < -kCondRescaleTau) {
                    if (!is_first) {
                        alpha = ptx_ex2_approx_ftz(delta2);
                        #pragma unroll
                        for (int dc = 0; dc < kDChunks; ++dc) {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                o_acc[rp][dc][c] *= alpha;
                            }
                        }
                    }
                    m_i[rp] = m_next;
                    m_eff = m_next;
                }
            }
            alpha_reg[rp] = alpha;

            float rsum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float sv = s_reg[rp][c];
                const float pv = (sv > -INFINITY && m_eff > -INFINITY)
                                     ? ptx_ex2_approx_ftz(sv - m_eff)
                                     : 0.0f;
                smem.p_tile[row_cta][k_col_base + c] = pv;
                rsum += pv;
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            my_sum[rp] = rsum;
            if (col_sub == 0) {
                smem.exch_sum[warp_id][row_local] = rsum;
            }
        }
        // Existing P-staging barrier: simultaneously publishes p_tile AND exch_sum.
        __syncthreads();

        // Phase 2: Finalize cross-N-warp row sum with zero extra barrier.
        #pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int row_local = rp * 8 + row_sub;
            const float peer_sum = smem.exch_sum[peer_warp][row_local];
            l_i[rp] = l_i[rp] * alpha_reg[rp] + (my_sum[rp] + peer_sum);
        }

        // Split-D PV GEMM: each n_warp accumulates 32 columns of each 64-col DChunk.
        #pragma unroll
        for (int dc = 0; dc < kDChunks; ++dc) {
            const int d0 = dc * kM4N2DChunk;
            for (int idx = tid; idx < kM4N2Bc * kM4N2DChunk; idx += kM4N2Threads) {
                const int r = idx >> 6;
                const int c = idx & 63;
                const int d = d0 + c;
                half vv = __float2half_rn(0.0f);
                if (r < tile_kv && d < head_dim) {
                    vv = v[kv_batch_base + static_cast<size_t>(t0 + r) * kv_tok_stride +
                           static_cast<size_t>(kvh) * head_dim + d];
                }
                smem.kv_chunk[r][c] = vv;
            }
            __syncthreads();

            const int v_col_base = n_warp * 32 + col_sub * 8;
            #pragma unroll
            for (int rp = 0; rp < 2; ++rp) {
                const int row_cta = m_warp * 16 + rp * 8 + row_sub;
                for (int kt = 0; kt < tile_kv; ++kt) {
                    const float pv = smem.p_tile[row_cta][kt];
                    if (pv != 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            const float vf = __half2float(smem.kv_chunk[kt][v_col_base + c]);
                            o_acc[rp][dc][c] = fmaf(pv, vf, o_acc[rp][dc][c]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Epilogue: normalize by l_i and store to global memory.
    const int v_col_base = n_warp * 32 + col_sub * 8;
    #pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
        const int row_local = rp * 8 + row_sub;
        const int qr = q_base + m_warp * 16 + row_local;
        if (qr >= q_len) continue;
        const float inv_l = (l_i[rp] > 0.0f) ? (1.0f / l_i[rp]) : 0.0f;
        half* o_row = out + q_batch_base + static_cast<size_t>(qr) * q_tok_stride +
                      static_cast<size_t>(qh) * head_dim;
        #pragma unroll
        for (int dc = 0; dc < kDChunks; ++dc) {
            const int d0 = dc * kM4N2DChunk + v_col_base;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = d0 + c;
                if (d < head_dim) {
                    o_row[d] = __float2half_rn(o_acc[rp][dc][c] * inv_l);
                }
            }
        }
    }
}

// ============================================================================
// Kernel 3: Certified Top-K Retrieval over Quantized Keys (Cauchy-Schwarz L2)
// - Build: precompute padded L2 residual norm e_i' (4 bytes/page)
// - Search: Stage 1 computes certified [L_i, U_i] with rounding slack;
//           computes k-th largest lower bound tau_k;
//           Stage 2 refines ONLY {i : U_i >= tau_k} with exact FP16 keys.
// ============================================================================

__global__ void kv_cauchy_schwarz_build_err_f16_kernel(
    const half* __restrict__ keys_exact,   // [num_rows, dim]
    const int8_t* __restrict__ keys_q8,    // [num_rows, dim]
    const float* __restrict__ row_scales,  // [num_rows]
    float* __restrict__ out_err_pad,       // [num_rows] (4 bytes per row/page)
    int32_t num_rows,
    int32_t dim)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float scale = row_scales[row];
    const half* x_ptr = keys_exact + static_cast<size_t>(row) * dim;
    const int8_t* q_ptr = keys_q8 + static_cast<size_t>(row) * dim;

    double sq_sum = 0.0;
    for (int d = tid; d < dim; d += static_cast<int>(blockDim.x)) {
        const double x_val = static_cast<double>(__half2float(x_ptr[d]));
        const double x_hat = static_cast<double>(q_ptr[d]) * static_cast<double>(scale);
        const double diff = x_val - x_hat;
        sq_sum += diff * diff;
    }

    // Block reduction in FP64.
    __shared__ double sh_sum[8];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq_sum += __shfl_xor_sync(0xFFFFFFFFu, sq_sum, mask);
    }
    if (lane == 0) sh_sum[warp_id] = sq_sum;
    __syncthreads();

    if (warp_id == 0) {
        const int num_warps = static_cast<int>(blockDim.x) >> 5;
        double tot = (lane < num_warps) ? sh_sum[lane] : 0.0;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
        }
        if (lane == 0) {
            const float e_i = static_cast<float>(sqrt(tot));
            const float pad_mul = 1.0f + 64.0f * static_cast<float>(dim) * FLT_EPSILON;
            out_err_pad[row] = nextafterf(e_i * pad_mul, INFINITY);
        }
    }
}

__device__ __forceinline__ bool is_better_pair(float score_a, int32_t idx_a,
                                               float score_b, int32_t idx_b) {
    if (score_a > score_b) return true;
    if (score_a < score_b) return false;
    return idx_a < idx_b;  // lowest-index deterministic tie break
}

static constexpr int kCertMaxK = 64;

__global__ void kv_cauchy_schwarz_cert_topk_f16_kernel(
    const half* __restrict__ queries,      // [num_queries, dim]
    const int8_t* __restrict__ keys_q8,    // [num_rows, dim]
    const float* __restrict__ row_scales,  // [num_rows]
    const float* __restrict__ err_pad,     // [num_rows]
    const half* __restrict__ keys_exact,   // [num_rows, dim]
    int32_t* __restrict__ out_indices,     // [num_queries, top_k]
    float* __restrict__ out_scores,        // [num_queries, top_k]
    int32_t* __restrict__ out_refined_cnt, // [num_queries] optional
    int32_t num_queries,
    int32_t num_rows,
    int32_t dim,
    int32_t top_k,
    int32_t disable_cert_refinement)       // 0 = certified exact, 1 = naive quantized (negative control)
{
    const int q_idx = static_cast<int>(blockIdx.x);
    if (q_idx >= num_queries) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int nwarps = nthreads >> 5;

    const half* q_ptr = queries + static_cast<size_t>(q_idx) * dim;

    extern __shared__ unsigned char smem_raw[];
    float* s_q = reinterpret_cast<float*>(smem_raw);                    // [dim]
    float* s_warp_reduce = s_q + dim;                                   // [8]
    float* s_top_val = s_warp_reduce + 8;                               // [kCertMaxK]
    int32_t* s_top_idx = reinterpret_cast<int32_t*>(s_top_val + kCertMaxK);  // [kCertMaxK]
    float* s_cand_val = reinterpret_cast<float*>(s_top_idx + kCertMaxK);     // [nthreads]
    int32_t* s_cand_idx = reinterpret_cast<int32_t*>(s_cand_val + nthreads); // [nthreads]

    // Load query into shared memory and compute ||q||_2.
    float q_sq = 0.0f;
    for (int d = tid; d < dim; d += nthreads) {
        const float qv = __half2float(q_ptr[d]);
        s_q[d] = qv;
        q_sq = fmaf(qv, qv, q_sq);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, mask);
    }
    if (lane == 0) s_warp_reduce[warp_id] = q_sq;
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < nwarps) ? s_warp_reduce[lane] : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
        }
        if (lane == 0) s_warp_reduce[0] = sqrtf(tot);
    }
    __syncthreads();
    const float q_norm = s_warp_reduce[0];
    const float eps_factor = 64.0f * static_cast<float>(dim) * FLT_EPSILON;

    // Stage 1: Maintain running top-K lower bounds L_i (or approximate s_hat_i if uncertified).
    if (tid < top_k) {
        s_top_val[tid] = -INFINITY;
        s_top_idx[tid] = INT32_MAX;
    }
    __syncthreads();

    // Local per-thread top-K lower bounds (insertion into sorted small buffer, then block merge).
    // Process rows in tiles of nthreads; keep only the top_k largest L_i in s_top_val[0..top_k-1].
    for (int r0 = 0; r0 < num_rows; r0 += nthreads) {
        const int row = r0 + tid;
        float metric = -INFINITY;
        if (row < num_rows) {
            const int8_t* kq = keys_q8 + static_cast<size_t>(row) * dim;
            const float sc = row_scales[row];
            float dot_q = 0.0f;
            float abs_dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                const float xh = static_cast<float>(kq[d]) * sc;
                const float qv = s_q[d];
                dot_q = fmaf(xh, qv, dot_q);
                abs_dot = fmaf(fabsf(xh), fabsf(qv), abs_dot);
            }
            if (disable_cert_refinement != 0) {
                metric = dot_q;
            } else {
                const float slack = eps_factor * (1.0f + abs_dot);
                const float rad = err_pad[row] * q_norm + slack;
                metric = dot_q - rad;  // Certified lower bound L_i
            }
        }
        s_cand_val[tid] = metric;
        s_cand_idx[tid] = row;
        __syncthreads();

        // Thread 0 merges candidates beating current k-th threshold.
        if (tid == 0) {
            const int cnt = min(nthreads, num_rows - r0);
            for (int i = 0; i < cnt; ++i) {
                const float v = s_cand_val[i];
                const int32_t idx = s_cand_idx[i];
                if (is_better_pair(v, idx, s_top_val[top_k - 1], s_top_idx[top_k - 1])) {
                    int pos = top_k - 1;
                    while (pos > 0 && is_better_pair(v, idx, s_top_val[pos - 1], s_top_idx[pos - 1])) {
                        s_top_val[pos] = s_top_val[pos - 1];
                        s_top_idx[pos] = s_top_idx[pos - 1];
                        --pos;
                    }
                    s_top_val[pos] = v;
                    s_top_idx[pos] = idx;
                }
            }
        }
        __syncthreads();
    }

    if (disable_cert_refinement != 0) {
        if (tid < top_k) {
            out_indices[static_cast<size_t>(q_idx) * top_k + tid] = s_top_idx[tid];
            out_scores[static_cast<size_t>(q_idx) * top_k + tid] = s_top_val[tid];
        }
        if (tid == 0 && out_refined_cnt != nullptr) {
            out_refined_cnt[q_idx] = 0;
        }
        return;
    }

    // tau_k = k-th largest lower bound L_(k).
    const float tau_k = s_top_val[top_k - 1];

    // Stage 2: Selective exact refinement ONLY for i where U_i >= tau_k.
    if (tid < top_k) {
        s_top_val[tid] = -INFINITY;
        s_top_idx[tid] = INT32_MAX;
    }
    __shared__ int32_t s_refined_total;
    if (tid == 0) s_refined_total = 0;
    __syncthreads();

    for (int r0 = 0; r0 < num_rows; r0 += nthreads) {
        const int row = r0 + tid;
        float exact_score = -INFINITY;
        int32_t refined = 0;
        if (row < num_rows) {
            const int8_t* kq = keys_q8 + static_cast<size_t>(row) * dim;
            const float sc = row_scales[row];
            float dot_q = 0.0f;
            float abs_dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                const float xh = static_cast<float>(kq[d]) * sc;
                const float qv = s_q[d];
                dot_q = fmaf(xh, qv, dot_q);
                abs_dot = fmaf(fabsf(xh), fabsf(qv), abs_dot);
            }
            const float slack = eps_factor * (1.0f + abs_dot);
            const float rad = err_pad[row] * q_norm + slack;
            const float upper_bound = dot_q + rad;

            if (upper_bound >= tau_k) {
                refined = 1;
                const half* kx = keys_exact + static_cast<size_t>(row) * dim;
                float exact_dot = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    exact_dot = fmaf(__half2float(kx[d]), s_q[d], exact_dot);
                }
                exact_score = exact_dot;
            }
        }
        s_cand_val[tid] = exact_score;
        s_cand_idx[tid] = refined ? row : INT32_MAX;
        __syncthreads();

        if (tid == 0) {
            const int cnt = min(nthreads, num_rows - r0);
            for (int i = 0; i < cnt; ++i) {
                const int32_t idx = s_cand_idx[i];
                if (idx == INT32_MAX) continue;
                s_refined_total += 1;
                const float v = s_cand_val[i];
                if (is_better_pair(v, idx, s_top_val[top_k - 1], s_top_idx[top_k - 1])) {
                    int pos = top_k - 1;
                    while (pos > 0 && is_better_pair(v, idx, s_top_val[pos - 1], s_top_idx[pos - 1])) {
                        s_top_val[pos] = s_top_val[pos - 1];
                        s_top_idx[pos] = s_top_idx[pos - 1];
                        --pos;
                    }
                    s_top_val[pos] = v;
                    s_top_idx[pos] = idx;
                }
            }
        }
        __syncthreads();
    }

    if (tid < top_k) {
        out_indices[static_cast<size_t>(q_idx) * top_k + tid] = s_top_idx[tid];
        out_scores[static_cast<size_t>(q_idx) * top_k + tid] = s_top_val[tid];
    }
    if (tid == 0 && out_refined_cnt != nullptr) {
        out_refined_cnt[q_idx] = s_refined_total;
    }
}

// ============================================================================
// Kernel 4: Dual-Regime RoPE Chunked-Prefill Frequency-Switch Invariance Guard
// - Enforces single-regime locking (lock_long_regime=1) across chunked prefill
//   when context can cross original_max_position_embeddings.
// - Detects and flags regime mismatch against cached_regime_id (0=short, 1=long)
//   or intra-chunk threshold crossing without long-regime lock.
// ============================================================================

__global__ void longrope_freq_switch_guard_f16_kernel(
    const half* __restrict__ x,               // [num_tokens, num_heads, head_dim]
    half* __restrict__ out,                   // [num_tokens, num_heads, head_dim]
    const int32_t* __restrict__ positions,    // [num_tokens]
    const float* __restrict__ short_factors,  // [rotary_dim / 2]
    const float* __restrict__ long_factors,   // [rotary_dim / 2]
    int32_t* __restrict__ d_active_regime,    // [1] optional output: 0=short, 1=long
    int32_t* __restrict__ d_mismatch_flag,    // [1] optional output: 0=ok, 1=mismatch
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float base_theta,
    int32_t original_max_pos,
    int32_t total_seq_len,
    int32_t cached_regime_id,
    int32_t lock_long_regime)
{
    const int tok = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (tok >= num_tokens || head >= num_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int half_rot = rotary_dim >> 1;
    const int32_t pos = positions[tok];

    // Determine active frequency regime:
    // - If lock_long_regime != 0: always use long_factors (regime 1) for chunk invariance.
    // - Otherwise: switch to regime 1 when total_seq_len > original_max_pos or pos >= original_max_pos.
    const int32_t active_regime =
        (lock_long_regime != 0 || total_seq_len > original_max_pos || pos >= original_max_pos)
            ? 1
            : 0;

    // Flag mismatch if cached prefix used a different regime, or if an unlocked chunk
    // has tokens on the long side while total_seq_len <= original_max_pos.
    if (head == 0 && tid == 0) {
        if (d_active_regime != nullptr) {
            atomicMax(d_active_regime, active_regime);
        }
        if (d_mismatch_flag != nullptr) {
            if (cached_regime_id >= 0 && cached_regime_id != active_regime) {
                atomicExch(d_mismatch_flag, 1);
            }
            if (lock_long_regime == 0 && num_tokens > 1) {
                const int32_t p0 = positions[0];
                const int32_t p_last = positions[num_tokens - 1];
                if (p0 < original_max_pos && p_last >= original_max_pos) {
                    atomicExch(d_mismatch_flag, 1);
                }
            }
        }
    }

    const float* factors = (active_regime == 1) ? long_factors : short_factors;
    const size_t base_off =
        (static_cast<size_t>(tok) * num_heads + head) * head_dim;
    const half* x_ptr = x + base_off;
    half* o_ptr = out + base_off;

    for (int i = tid; i < half_rot; i += static_cast<int>(blockDim.x)) {
        const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(rotary_dim);
        const double inv_freq =
            pow(static_cast<double>(base_theta), exponent) / static_cast<double>(factors[i]);
        const double angle = static_cast<double>(pos) * inv_freq;
        constexpr double INV_HALF_PI = 0.63661977236758134308;
        constexpr double HALF_PI_HI  = 1.57079632673412561417;
        constexpr double HALF_PI_MID = 6.07710050630396597660e-11;
        constexpr double HALF_PI_LO  = 2.02226624879595063155e-21;
        const double qd = rint(angle * INV_HALF_PI);
        double r = fma(-qd, HALF_PI_HI, angle);
        r = fma(-qd, HALF_PI_MID, r);
        r = fma(-qd, HALF_PI_LO, r);
        const double r2 = r * r;
        const double sr = r * (1.0 + r2 * (-1.0/6.0 + r2 * (1.0/120.0 + r2 * (-1.0/5040.0 + r2 * (1.0/362880.0 + r2 * (-1.0/39916800.0 + r2 * (1.0/6227020800.0)))))));
        const double cr = 1.0 + r2 * (-0.5 + r2 * (1.0/24.0 + r2 * (-1.0/720.0 + r2 * (1.0/40320.0 + r2 * (-1.0/3628800.0 + r2 * (1.0/479001600.0 + r2 * (-1.0/87178291200.0)))))));
        const int quad = static_cast<int>(static_cast<int64_t>(qd)) & 3;
        double ds = (quad & 1) ? cr : sr;
        double dc = (quad & 1) ? -sr : cr;
        if (quad & 2) { ds = -ds; dc = -dc; }
        const float c = static_cast<float>(dc);
        const float s = static_cast<float>(ds);

        const float x0 = __half2float(x_ptr[i]);
        const float x1 = __half2float(x_ptr[i + half_rot]);
        o_ptr[i] = __float2half_rn(x0 * c - x1 * s);
        o_ptr[i + half_rot] = __float2half_rn(x0 * s + x1 * c);
    }

    // Pass through non-rotary tail dimensions unchanged.
    for (int d = rotary_dim + tid; d < head_dim; d += static_cast<int>(blockDim.x)) {
        o_ptr[d] = x_ptr[d];
    }
}

}  // namespace

extern "C" {

es_status_t es_attn_log2_cond_rescale_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    uint64_t* d_rescale_cnt,
    uint64_t* d_tile_cnt,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float fp8_v_scale,
    int32_t causal,
    int32_t q_offset,
    es_stream_t stream)
{
    if (!q || !k || !v || !out || bsz <= 0 || q_len <= 0 || kv_len <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > kCondMaxHeadDim || fp8_v_scale < 0.0f) {
        return ES_ERR_INVALID_ARG;
    }

    const dim3 grid(
        static_cast<unsigned int>((q_len + kCondWarps - 1) / kCondWarps),
        static_cast<unsigned int>(num_q_heads),
        static_cast<unsigned int>(bsz));
    const dim3 block(kCondThreads);
    const size_t smem_bytes = 2u * static_cast<size_t>(kCondBc) * head_dim * sizeof(half);

    attn_log2_cond_rescale_f16_kernel<<<grid, block, smem_bytes,
                                        reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(q),
        static_cast<const half*>(k),
        static_cast<const half*>(v),
        static_cast<half*>(out),
        d_rescale_cnt,
        d_tile_cnt,
        q_len,
        kv_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        sm_scale,
        fp8_v_scale,
        causal,
        q_offset);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_attn_splitd_m4n2_f16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t bsz,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t q_offset,
    es_stream_t stream)
{
    if (!q || !k || !v || !out || bsz <= 0 || q_len <= 0 || kv_len <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > kM4N2MaxChunks * kM4N2DChunk) {
        return ES_ERR_INVALID_ARG;
    }

    const int d_chunks = (head_dim + kM4N2DChunk - 1) / kM4N2DChunk;
    const dim3 grid(
        static_cast<unsigned int>((q_len + kM4N2Br - 1) / kM4N2Br),
        static_cast<unsigned int>(num_q_heads),
        static_cast<unsigned int>(bsz));
    const dim3 block(kM4N2Threads);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    switch (d_chunks) {
        case 1:
            attn_splitd_m4n2_f16_kernel<1><<<grid, block, 0, cu_stream>>>(
                static_cast<const half*>(q), static_cast<const half*>(k),
                static_cast<const half*>(v), static_cast<half*>(out),
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal, q_offset);
            break;
        case 2:
            attn_splitd_m4n2_f16_kernel<2><<<grid, block, 0, cu_stream>>>(
                static_cast<const half*>(q), static_cast<const half*>(k),
                static_cast<const half*>(v), static_cast<half*>(out),
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal, q_offset);
            break;
        case 3:
            attn_splitd_m4n2_f16_kernel<3><<<grid, block, 0, cu_stream>>>(
                static_cast<const half*>(q), static_cast<const half*>(k),
                static_cast<const half*>(v), static_cast<half*>(out),
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal, q_offset);
            break;
        case 4:
            attn_splitd_m4n2_f16_kernel<4><<<grid, block, 0, cu_stream>>>(
                static_cast<const half*>(q), static_cast<const half*>(k),
                static_cast<const half*>(v), static_cast<half*>(out),
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal, q_offset);
            break;
        case 5:
        case 6:
        case 7:
        case 8:
            attn_splitd_m4n2_f16_kernel<8><<<grid, block, 0, cu_stream>>>(
                static_cast<const half*>(q), static_cast<const half*>(k),
                static_cast<const half*>(v), static_cast<half*>(out),
                q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, causal, q_offset);
            break;
        default:
            return ES_ERR_UNSUPPORTED;
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_cauchy_schwarz_build_err_f16(
    const void* keys_exact,
    const int8_t* keys_q8,
    const float* row_scales,
    float* out_err_pad,
    int32_t num_rows,
    int32_t dim,
    es_stream_t stream)
{
    if (!keys_exact || !keys_q8 || !row_scales || !out_err_pad ||
        num_rows <= 0 || dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<unsigned int>(num_rows));
    const dim3 block(128);
    kv_cauchy_schwarz_build_err_f16_kernel<<<grid, block, 0,
                                             reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(keys_exact),
        keys_q8,
        row_scales,
        out_err_pad,
        num_rows,
        dim);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_cauchy_schwarz_cert_topk_f16(
    const void* queries,
    const int8_t* keys_q8,
    const float* row_scales,
    const float* err_pad,
    const void* keys_exact,
    int32_t* out_indices,
    float* out_scores,
    int32_t* out_refined_cnt,
    int32_t num_queries,
    int32_t num_rows,
    int32_t dim,
    int32_t top_k,
    int32_t disable_cert_refinement,
    es_stream_t stream)
{
    if (!queries || !keys_q8 || !row_scales || !err_pad || !keys_exact ||
        !out_indices || !out_scores || num_queries <= 0 || num_rows <= 0 ||
        dim <= 0 || top_k <= 0 || top_k > kCertMaxK || top_k > num_rows) {
        return ES_ERR_INVALID_ARG;
    }

    const int nthreads = 128;
    const dim3 grid(static_cast<unsigned int>(num_queries));
    const dim3 block(nthreads);
    const size_t smem_bytes =
        (static_cast<size_t>(dim) + 8u + 2u * kCertMaxK + 2u * nthreads) * sizeof(float);

    kv_cauchy_schwarz_cert_topk_f16_kernel<<<grid, block, smem_bytes,
                                             reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(queries),
        keys_q8,
        row_scales,
        err_pad,
        static_cast<const half*>(keys_exact),
        out_indices,
        out_scores,
        out_refined_cnt,
        num_queries,
        num_rows,
        dim,
        top_k,
        disable_cert_refinement);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_longrope_freq_switch_guard_f16(
    const void* x,
    void* out,
    const int32_t* positions,
    const float* short_factors,
    const float* long_factors,
    int32_t* d_active_regime,
    int32_t* d_mismatch_flag,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    float base_theta,
    int32_t original_max_pos,
    int32_t total_seq_len,
    int32_t cached_regime_id,
    int32_t lock_long_regime,
    es_stream_t stream)
{
    if (!x || !out || !positions || !short_factors || !long_factors ||
        num_tokens <= 0 || num_heads <= 0 || head_dim <= 0 ||
        rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
        base_theta <= 0.0f || original_max_pos <= 0 || total_seq_len <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>(num_heads));
    const int threads = (rotary_dim / 2 <= 128) ? 128 : 256;
    const dim3 block(static_cast<unsigned int>(threads));

    longrope_freq_switch_guard_f16_kernel<<<grid, block, 0,
                                            reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(x),
        static_cast<half*>(out),
        positions,
        short_factors,
        long_factors,
        d_active_regime,
        d_mismatch_flag,
        num_tokens,
        num_heads,
        head_dim,
        rotary_dim,
        base_theta,
        original_max_pos,
        total_seq_len,
        cached_regime_id,
        lock_long_regime);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
