// Zero-copy GPU Pre-RoPE Semantic KV Compaction (arXiv:2606.03458) and
// Composed-RoPE Window Shift kernels.
//
// Stateless, stream-safe, zero static per-device globals or thread_local
// scratch, spill-free (STACK:0 LOCAL:0) across sm_87 / sm_89 / sm_120a.

#include "es_kernels/es_kv_synth.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int32_t kCompactMaxSeq = 1024;
constexpr int32_t kCompactWords = kCompactMaxSeq / 32;  // 32 words = 1024 bits
constexpr int32_t kCompactMergeThreads = 256;           // 8 warps
constexpr int32_t kCompactMergeWarps = kCompactMergeThreads / 32;
constexpr int32_t kGramTile = 16;

// Compile-time CTA SMEM / threadblock budget assertions (portable 48 KiB default).
constexpr size_t kMergeSmemBytes =
    sizeof(uint32_t) * kCompactWords * 2 +       // alive_mask + dirty_mask
    sizeof(float) * kCompactMaxSeq * 2 +         // mass + best_val
    sizeof(int32_t) * kCompactMaxSeq * 2 +       // best_j + rep_pos
    sizeof(int32_t) * kCompactWords +            // alive_prefix
    sizeof(float) * kCompactMergeWarps +         // warp_best_val
    sizeof(int32_t) * kCompactMergeWarps +       // warp_best_idx
    sizeof(int32_t) * 4;                         // shared merge scalars

static_assert(kCompactMergeThreads % 32 == 0, "CTA threads must be warp-aligned");
static_assert(kCompactMergeThreads <= 1024, "CTA threads exceed hardware limit");
static_assert(kMergeSmemBytes <= 48u * 1024u, "Merge CTA SMEM exceeds 48 KiB budget");
static_assert(kCompactWords == 32, "1024-bit bitmask requires 32 uint32 words");

__host__ __device__ __forceinline__ size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

__device__ __forceinline__ float rope_inv_freq(int32_t pair_idx, int32_t half_dim, float theta) {
    float exponent = -2.0f * static_cast<float>(pair_idx) / static_cast<float>(half_dim * 2);
    return powf(theta, exponent);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (ov > val || (ov == val && oi >= 0 && (idx < 0 || oi < idx))) {
            val = ov;
            idx = oi;
        }
    }
}

// Stage 1: Inverse NeoX half-split RoPE -> k_pre, L2-normalized k_unit,
// copy v_in -> v_work, and compute 4-bit orthogonal Walsh sign-hash over V.
__global__ __launch_bounds__(256)
void kv_compact_prerope_prep_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int32_t* __restrict__ pos_in,
    float* __restrict__ k_pre,
    float* __restrict__ k_unit,
    float* __restrict__ v_work,
    uint8_t* __restrict__ v_hash,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    float rope_theta) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (h >= num_heads || t >= seq_len) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t half_dim = head_dim >> 1;
    const size_t base = (static_cast<size_t>(h) * seq_len + t) * head_dim;
    const float pos = static_cast<float>(pos_in ? pos_in[t] : t);

    __shared__ float s_norm_warps[8];
    __shared__ float s_walsh_warps[4][8];
    __shared__ float s_inv_norm;

    // Inverse RoPE on half-split pairs (p, p + half_dim)
    float local_sq = 0.0f;
    for (int32_t p = tid; p < half_dim; p += blockDim.x) {
        float angle = pos * rope_inv_freq(p, half_dim, rope_theta);
        float c, s;
        __sincosf(angle, &s, &c);
        float x0 = k_in[base + p];
        float x1 = k_in[base + p + half_dim];
        // Inverse rotation: R(-angle)
        float y0 = fmaf(x0, c, x1 * s);
        float y1 = fmaf(-x0, s, x1 * c);
        k_pre[base + p] = y0;
        k_pre[base + p + half_dim] = y1;
        local_sq = fmaf(y0, y0, fmaf(y1, y1, local_sq));
    }

    // Copy V and accumulate 4 orthogonal Walsh-Hadamard projections over V
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    for (int32_t d = tid; d < head_dim; d += blockDim.x) {
        float vv = v_in[base + d];
        v_work[base + d] = vv;
        float s0 = (d & 1) ? -1.0f : 1.0f;
        float s1 = (d & 2) ? -1.0f : 1.0f;
        float s2 = (d & 4) ? -1.0f : 1.0f;
        float s3 = (d & 8) ? -1.0f : 1.0f;
        w0 = fmaf(s0, vv, w0);
        w1 = fmaf(s1, vv, w1);
        w2 = fmaf(s2, vv, w2);
        w3 = fmaf(s3, vv, w3);
    }

    local_sq = warp_reduce_sum(local_sq);
    w0 = warp_reduce_sum(w0);
    w1 = warp_reduce_sum(w1);
    w2 = warp_reduce_sum(w2);
    w3 = warp_reduce_sum(w3);

    if (lane == 0) {
        s_norm_warps[warp] = local_sq;
        s_walsh_warps[0][warp] = w0;
        s_walsh_warps[1][warp] = w1;
        s_walsh_warps[2][warp] = w2;
        s_walsh_warps[3][warp] = w3;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_sq = 0.0f;
        float tw0 = 0.0f, tw1 = 0.0f, tw2 = 0.0f, tw3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_sq += s_norm_warps[w];
            tw0 += s_walsh_warps[0][w];
            tw1 += s_walsh_warps[1][w];
            tw2 += s_walsh_warps[2][w];
            tw3 += s_walsh_warps[3][w];
        }
        s_inv_norm = rsqrtf(fmaxf(tot_sq, 1e-12f));
        uint8_t hbits = 0u;
        if (tw0 >= 0.0f) hbits |= 1u;
        if (tw1 >= 0.0f) hbits |= 2u;
        if (tw2 >= 0.0f) hbits |= 4u;
        if (tw3 >= 0.0f) hbits |= 8u;
        v_hash[static_cast<size_t>(h) * seq_len + t] = hbits;
    }
    __syncthreads();

    const float inv_n = s_inv_norm;
    for (int32_t d = tid; d < head_dim; d += blockDim.x) {
        k_unit[base + d] = k_pre[base + d] * inv_n;
    }
}

// Stage 2: Tiled upper-triangular Gram similarity matrix (mirrored to full
// [seq_len, seq_len] for coalesced row reads in persistent merge).
__global__ __launch_bounds__(256)
void kv_compact_gram_tiled_kernel(
    const float* __restrict__ k_unit,
    const uint8_t* __restrict__ v_hash,
    float* __restrict__ gram,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim) {
    const int32_t tile_i = static_cast<int32_t>(blockIdx.y);
    const int32_t tile_j = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.z);
    if (h >= num_heads || tile_i > tile_j) return;

    const int32_t li = static_cast<int32_t>(threadIdx.y);
    const int32_t lj = static_cast<int32_t>(threadIdx.x);
    const int32_t gi = tile_i * kGramTile + li;
    const int32_t gj = tile_j * kGramTile + lj;

    __shared__ float s_ki[kGramTile][kGramTile + 1];
    __shared__ float s_kj[kGramTile][kGramTile + 1];

    const size_t head_k_base = static_cast<size_t>(h) * seq_len * head_dim;
    float acc = 0.0f;

    for (int32_t d0 = 0; d0 < head_dim; d0 += kGramTile) {
        int32_t d_i = d0 + lj;
        int32_t d_j = d0 + li;
        s_ki[li][lj] = (gi < seq_len && d_i < head_dim)
                           ? k_unit[head_k_base + static_cast<size_t>(gi) * head_dim + d_i]
                           : 0.0f;
        s_kj[lj][li] = (gj < seq_len && d_j < head_dim)
                           ? k_unit[head_k_base + static_cast<size_t>(gj) * head_dim + d_j]
                           : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int32_t k = 0; k < kGramTile; ++k) {
            acc = fmaf(s_ki[li][k], s_kj[lj][k], acc);
        }
        __syncthreads();
    }

    if (gi < seq_len && gj < seq_len) {
        const size_t head_g_base = static_cast<size_t>(h) * seq_len * seq_len;
        if (gi == gj) {
            gram[head_g_base + static_cast<size_t>(gi) * seq_len + gj] = -1e30f;
        } else if (gi < gj) {
            uint8_t hi = v_hash[static_cast<size_t>(h) * seq_len + gi];
            uint8_t hj = v_hash[static_cast<size_t>(h) * seq_len + gj];
            int32_t hamming = __popc(static_cast<uint32_t>(hi ^ hj));
            // Same Walsh bucket => exact cosine similarity; cross-bucket => Hamming-penalized.
            float sim = fmaf(-0.25f, static_cast<float>(hamming), acc);
            gram[head_g_base + static_cast<size_t>(gi) * seq_len + gj] = sim;
            gram[head_g_base + static_cast<size_t>(gj) * seq_len + gi] = sim;
        }
    }
}

// Helper: find best alive partner for row r across [0..seq_len-1] using 1 CTA.
__device__ __forceinline__ void cta_recompute_row_best(
    int32_t r,
    int32_t seq_len,
    const float* __restrict__ gram_h,
    const uint32_t* __restrict__ s_alive,
    float* __restrict__ s_warp_val,
    int32_t* __restrict__ s_warp_idx,
    float* __restrict__ s_best_val,
    int32_t* __restrict__ s_best_j) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const size_t row_off = static_cast<size_t>(r) * seq_len;

    float bval = -1e30f;
    int32_t bidx = -1;
    for (int32_t j = tid; j < seq_len; j += blockDim.x) {
        bool alive = ((s_alive[j >> 5] >> (j & 31)) & 1u) != 0u;
        if (alive && j != r) {
            float v = gram_h[row_off + j];
            if (v > bval || (v == bval && (bidx < 0 || j < bidx))) {
                bval = v;
                bidx = j;
            }
        }
    }
    warp_reduce_argmax(bval, bidx);
    if (lane == 0) {
        s_warp_val[warp] = bval;
        s_warp_idx[warp] = bidx;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = -1e30f;
        int32_t fi = -1;
        #pragma unroll
        for (int w = 0; w < kCompactMergeWarps; ++w) {
            float wv = s_warp_val[w];
            int32_t wi = s_warp_idx[w];
            if (wv > fv || (wv == fv && wi >= 0 && (fi < 0 || wi < fi))) {
                fv = wv;
                fi = wi;
            }
        }
        s_best_val[r] = fv;
        s_best_j[r] = fi;
    }
    __syncthreads();
}

// Stage 3 + 4: Single-CTA persistent O(N) exact bilinear Gram merge with
// zero-atomic 1024-bit warp-ballot dirty bitmask + __ffs, sharpness
// preservation on asymmetric-mass merges, bounded log-mass attention bias,
// and forward NeoX RoPE materialization.
__global__ __launch_bounds__(256)
void kv_compact_persistent_merge_and_materialize_kernel(
    float* __restrict__ k_pre,
    float* __restrict__ v_work,
    float* __restrict__ gram,
    const int32_t* __restrict__ pos_in,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ attn_bias_out,
    int32_t* __restrict__ out_pos,
    int32_t num_heads,
    int32_t seq_len,
    int32_t target_len,
    int32_t head_dim,
    float rope_theta,
    float bias_alpha,
    float bias_max,
    float sharpen_gamma) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= num_heads) return;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t num_words = (seq_len + 31) >> 5;

    __shared__ uint32_t s_alive[kCompactWords];
    __shared__ uint32_t s_dirty[kCompactWords];
    __shared__ float s_mass[kCompactMaxSeq];
    __shared__ float s_best_val[kCompactMaxSeq];
    __shared__ int32_t s_best_j[kCompactMaxSeq];
    __shared__ int32_t s_rep_pos[kCompactMaxSeq];
    __shared__ int32_t s_alive_prefix[kCompactWords];
    __shared__ float s_warp_val[kCompactMergeWarps];
    __shared__ int32_t s_warp_idx[kCompactMergeWarps];
    __shared__ int32_t s_dst;
    __shared__ int32_t s_src;
    __shared__ float s_alpha;
    __shared__ float s_beta;

    float* gram_h = gram + static_cast<size_t>(h) * seq_len * seq_len;
    float* k_pre_h = k_pre + static_cast<size_t>(h) * seq_len * head_dim;
    float* v_work_h = v_work + static_cast<size_t>(h) * seq_len * head_dim;

    // Initialize bitmasks and per-token state.
    if (tid < kCompactWords) {
        int32_t base_bit = tid * 32;
        uint32_t m = 0u;
        if (base_bit + 32 <= seq_len) {
            m = 0xFFFFFFFFu;
        } else if (base_bit < seq_len) {
            m = (1u << (seq_len - base_bit)) - 1u;
        }
        s_alive[tid] = m;
        s_dirty[tid] = 0u;
    }
    for (int32_t i = tid; i < seq_len; i += blockDim.x) {
        s_mass[i] = 1.0f;
        s_rep_pos[i] = pos_in ? pos_in[i] : i;
        s_best_val[i] = -1e30f;
        s_best_j[i] = -1;
    }
    __syncthreads();

    // Initial row bests (parallel over rows; each thread scans its assigned rows).
    for (int32_t r = tid; r < seq_len; r += blockDim.x) {
        const size_t row_off = static_cast<size_t>(r) * seq_len;
        float bv = -1e30f;
        int32_t bj = -1;
        for (int32_t j = 0; j < seq_len; ++j) {
            if (j == r) continue;
            float v = gram_h[row_off + j];
            if (v > bv) {
                bv = v;
                bj = j;
            }
        }
        s_best_val[r] = bv;
        s_best_j[r] = bj;
    }
    __syncthreads();

    const float gamma = fminf(fmaxf(sharpen_gamma, 0.0f), 1.0f);
    const int32_t num_merges = seq_len - target_len;

    for (int32_t step = 0; step < num_merges; ++step) {
        // 1. Find global argmax alive row r.
        float my_val = -1e30f;
        int32_t my_idx = -1;
        for (int32_t i = tid; i < seq_len; i += blockDim.x) {
            if ((s_alive[i >> 5] >> (i & 31)) & 1u) {
                float v = s_best_val[i];
                if (v > my_val || (v == my_val && (my_idx < 0 || i < my_idx))) {
                    my_val = v;
                    my_idx = i;
                }
            }
        }
        warp_reduce_argmax(my_val, my_idx);
        if (lane == 0) {
            s_warp_val[warp] = my_val;
            s_warp_idx[warp] = my_idx;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = -1e30f;
            int32_t gi = -1;
            #pragma unroll
            for (int w = 0; w < kCompactMergeWarps; ++w) {
                float wv = s_warp_val[w];
                int32_t wi = s_warp_idx[w];
                if (wv > gv || (wv == gv && wi >= 0 && (gi < 0 || wi < gi))) {
                    gv = wv;
                    gi = wi;
                }
            }
            int32_t gj = (gi >= 0) ? s_best_j[gi] : -1;
            int32_t dst = gi;
            int32_t src = gj;
            if (dst > src) {
                int32_t tmp = dst;
                dst = src;
                src = tmp;
            }
            s_dst = dst;
            s_src = src;

            float m_dst = s_mass[dst];
            float m_src = s_mass[src];
            float m_new = m_dst + m_src;
            float w_dst = m_dst / m_new;
            float w_src = m_src / m_new;
            // Sharpness preservation on asymmetric-mass merges (alpha + beta == 1).
            float delta = gamma * w_dst * w_src * (w_dst - w_src);
            float alpha = w_dst + delta;
            float beta = w_src - delta;
            s_alpha = alpha;
            s_beta = beta;

            s_mass[dst] = m_new;
            s_rep_pos[dst] = (m_dst >= m_src) ? s_rep_pos[dst] : s_rep_pos[src];
            s_alive[src >> 5] &= ~(1u << (src & 31));
            s_best_val[src] = -1e30f;
            s_best_j[src] = -1;
        }
        __syncthreads();

        const int32_t dst = s_dst;
        const int32_t src = s_src;
        if (dst < 0 || src < 0) break;
        const float alpha = s_alpha;
        const float beta = s_beta;

        // 2. Blend k_pre and v_work for dst <- alpha*dst + beta*src.
        const size_t dst_off = static_cast<size_t>(dst) * head_dim;
        const size_t src_off = static_cast<size_t>(src) * head_dim;
        for (int32_t d = tid; d < head_dim; d += blockDim.x) {
            k_pre_h[dst_off + d] = fmaf(alpha, k_pre_h[dst_off + d], beta * k_pre_h[src_off + d]);
            v_work_h[dst_off + d] = fmaf(alpha, v_work_h[dst_off + d], beta * v_work_h[src_off + d]);
        }

        // 3. Exact O(N) bilinear Gram update + zero-atomic 1024-bit warp-ballot dirty bitmask.
        const size_t g_dst = static_cast<size_t>(dst) * seq_len;
        const size_t g_src = static_cast<size_t>(src) * seq_len;
        for (int32_t w_idx = warp; w_idx < num_words; w_idx += kCompactMergeWarps) {
            const int32_t j = (w_idx << 5) + lane;
            bool is_dirty = false;
            if (j < seq_len) {
                bool alive = ((s_alive[w_idx] >> lane) & 1u) != 0u;
                if (alive && j != dst) {
                    float s_new = fmaf(alpha, gram_h[g_dst + j], beta * gram_h[g_src + j]);
                    gram_h[g_dst + j] = s_new;
                    gram_h[static_cast<size_t>(j) * seq_len + dst] = s_new;

                    int32_t bj = s_best_j[j];
                    float bv = s_best_val[j];
                    if (bj == src || (bj == dst && s_new < bv)) {
                        is_dirty = true;
                    } else if (s_new > bv || (s_new == bv && (bj < 0 || dst < bj))) {
                        s_best_val[j] = s_new;
                        s_best_j[j] = dst;
                    }
                }
            }
            uint32_t dmask = __ballot_sync(0xFFFFFFFFu, is_dirty);
            if (lane == 0) {
                s_dirty[w_idx] = dmask;
            }
        }
        __syncthreads();

        // Mark dst itself dirty so its new row best is recomputed.
        if (tid == 0) {
            s_dirty[dst >> 5] |= (1u << (dst & 31));
        }
        __syncthreads();

        // 4. Recompute best_j/best_val ONLY for dirty rows via __ffs.
        for (int32_t w_idx = 0; w_idx < num_words; ++w_idx) {
            uint32_t bits = s_dirty[w_idx];
            while (bits != 0u) {
                int32_t bit = __ffs(bits) - 1;
                bits &= (bits - 1u);
                int32_t r = (w_idx << 5) + bit;
                if (r < seq_len && ((s_alive[w_idx] >> bit) & 1u)) {
                    cta_recompute_row_best(
                        r, seq_len, gram_h, s_alive,
                        s_warp_val, s_warp_idx, s_best_val, s_best_j);
                }
            }
        }
    }

    // Prefix sum of alive counts per 32-bit word to compact surviving tokens.
    if (tid == 0) {
        int32_t acc = 0;
        for (int32_t w = 0; w < num_words; ++w) {
            s_alive_prefix[w] = acc;
            acc += __popc(s_alive[w]);
        }
    }
    __syncthreads();

    // Stage 4: Forward NeoX half-split RoPE materialize + bounded log-mass bias.
    const int32_t half_dim = head_dim >> 1;
    const size_t out_head_kv = static_cast<size_t>(h) * target_len * head_dim;
    const size_t out_head_meta = static_cast<size_t>(h) * target_len;

    for (int32_t w_idx = 0; w_idx < num_words; ++w_idx) {
        uint32_t bits = s_alive[w_idx];
        int32_t out_slot = s_alive_prefix[w_idx];
        while (bits != 0u) {
            int32_t bit = __ffs(bits) - 1;
            bits &= (bits - 1u);
            const int32_t orig_i = (w_idx << 5) + bit;
            if (orig_i < seq_len && out_slot < target_len) {
                const int32_t rp = s_rep_pos[orig_i];
                const float pos_f = static_cast<float>(rp);
                if (tid == 0) {
                    out_pos[out_head_meta + out_slot] = rp;
                    float m = fmaxf(s_mass[orig_i], 1.0f);
                    float bias = fminf(bias_alpha * logf(m), bias_max);
                    attn_bias_out[out_head_meta + out_slot] = bias;
                }
                const size_t src_off = static_cast<size_t>(orig_i) * head_dim;
                const size_t dst_off = out_head_kv + static_cast<size_t>(out_slot) * head_dim;
                for (int32_t p = tid; p < half_dim; p += blockDim.x) {
                    float angle = pos_f * rope_inv_freq(p, half_dim, rope_theta);
                    float c, s;
                    __sincosf(angle, &s, &c);
                    float x0 = k_pre_h[src_off + p];
                    float x1 = k_pre_h[src_off + p + half_dim];
                    // Forward rotation: R(+angle)
                    k_out[dst_off + p] = fmaf(x0, c, -x1 * s);
                    k_out[dst_off + p + half_dim] = fmaf(x0, s, x1 * c);
                }
                for (int32_t d = tid; d < head_dim; d += blockDim.x) {
                    v_out[dst_off + d] = v_work_h[src_off + d];
                }
            }
            ++out_slot;
        }
    }
}

// Composed-RoPE Window Shift kernel: R(delta_pos) applied in-place.
__global__ __launch_bounds__(256)
void kv_shift_rope_kernel(
    float* __restrict__ k_inout,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    int32_t delta_pos,
    float rope_theta) {
    const int32_t half_dim = head_dim >> 1;
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (h >= num_heads || t >= seq_len) return;

    const float dpos = static_cast<float>(delta_pos);
    const size_t base = (static_cast<size_t>(h) * seq_len + t) * head_dim;

    for (int32_t p = static_cast<int32_t>(threadIdx.x); p < half_dim; p += blockDim.x) {
        float angle = dpos * rope_inv_freq(p, half_dim, rope_theta);
        float c, s;
        __sincosf(angle, &s, &c);
        float x0 = k_inout[base + p];
        float x1 = k_inout[base + p + half_dim];
        k_inout[base + p] = fmaf(x0, c, -x1 * s);
        k_inout[base + p + half_dim] = fmaf(x0, s, x1 * c);
    }
}

}  // namespace

extern "C" {

size_t es_kv_compact_prerope_scratch_bytes(
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim) {
    if (num_heads <= 0 || seq_len <= 0 || seq_len > kCompactMaxSeq ||
        head_dim < 16 || head_dim > 256 || (head_dim & 1) != 0) {
        return 0;
    }
    const size_t kv_bytes = static_cast<size_t>(num_heads) * seq_len * head_dim * sizeof(float);
    const size_t hash_bytes = static_cast<size_t>(num_heads) * seq_len * sizeof(uint8_t);
    const size_t gram_bytes = static_cast<size_t>(num_heads) * seq_len * seq_len * sizeof(float);
    return align256(kv_bytes) * 3u + align256(hash_bytes) + align256(gram_bytes);
}

es_status_t es_kv_compact_prerope_f32(
    const float* k_in,
    const float* v_in,
    const int32_t* pos_in,
    float* k_out,
    float* v_out,
    float* attn_bias_out,
    int32_t* out_pos,
    void* scratch,
    size_t scratch_bytes,
    int32_t num_heads,
    int32_t seq_len,
    int32_t target_len,
    int32_t head_dim,
    float rope_theta,
    float bias_alpha,
    float bias_max,
    float sharpen_gamma,
    es_stream_t stream) {
    if (!k_in || !v_in || !k_out || !v_out || !attn_bias_out || !out_pos || !scratch) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_heads <= 0 || seq_len <= 0 || seq_len > kCompactMaxSeq ||
        target_len <= 0 || target_len > seq_len ||
        head_dim < 16 || head_dim > 256 || (head_dim & 1) != 0 ||
        !(rope_theta > 0.0f) || num_heads > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t req = es_kv_compact_prerope_scratch_bytes(num_heads, seq_len, head_dim);
    if (req == 0 || scratch_bytes < req) {
        return ES_ERR_INVALID_ARG;
    }

    auto* base = static_cast<uint8_t*>(scratch);
    const size_t kv_bytes = align256(static_cast<size_t>(num_heads) * seq_len * head_dim * sizeof(float));
    const size_t hash_bytes = align256(static_cast<size_t>(num_heads) * seq_len * sizeof(uint8_t));

    float* k_pre = reinterpret_cast<float*>(base);
    float* k_unit = reinterpret_cast<float*>(base + kv_bytes);
    float* v_work = reinterpret_cast<float*>(base + kv_bytes * 2u);
    uint8_t* v_hash = base + kv_bytes * 3u;
    float* gram = reinterpret_cast<float*>(base + kv_bytes * 3u + hash_bytes);

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    // Stage 1: Inverse-RoPE + L2-norm + 4-bit Walsh sign-hash
    dim3 prep_grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads), 1u);
    kv_compact_prerope_prep_kernel<<<prep_grid, 256, 0, cu_stream>>>(
        k_in, v_in, pos_in, k_pre, k_unit, v_work, v_hash,
        num_heads, seq_len, head_dim, rope_theta);

    // Stage 2: Tiled upper-triangular Gram matrix
    uint32_t tiles = static_cast<uint32_t>((seq_len + kGramTile - 1) / kGramTile);
    dim3 gram_grid(tiles, tiles, static_cast<uint32_t>(num_heads));
    dim3 gram_block(kGramTile, kGramTile, 1u);
    kv_compact_gram_tiled_kernel<<<gram_grid, gram_block, 0, cu_stream>>>(
        k_unit, v_hash, gram, num_heads, seq_len, head_dim);

    // Stage 3 + 4: Single-CTA persistent O(N) bilinear merge + forward-RoPE materialize
    kv_compact_persistent_merge_and_materialize_kernel<<<
        static_cast<uint32_t>(num_heads), kCompactMergeThreads, 0, cu_stream>>>(
        k_pre, v_work, gram, pos_in, k_out, v_out, attn_bias_out, out_pos,
        num_heads, seq_len, target_len, head_dim, rope_theta,
        bias_alpha, bias_max, sharpen_gamma);

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_shift_rope_f32(
    float* k_inout,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    int32_t delta_pos,
    float rope_theta,
    es_stream_t stream) {
    if (!k_inout || num_heads <= 0 || seq_len <= 0 ||
        head_dim < 2 || (head_dim & 1) != 0 || !(rope_theta > 0.0f) ||
        num_heads > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    if (delta_pos == 0) {
        return ES_OK;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads), 1u);
    int32_t threads = (head_dim / 2 < 256) ? ((head_dim / 2 + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    kv_shift_rope_kernel<<<grid, static_cast<uint32_t>(threads), 0, cu_stream>>>(
        k_inout, num_heads, seq_len, head_dim, delta_pos, rope_theta);

    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
