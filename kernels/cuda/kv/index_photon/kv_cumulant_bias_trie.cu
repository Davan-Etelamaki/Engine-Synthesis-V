#include "es_kernels/kv_attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float stable_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// ============================================================================
// Pure-GPU sort-based speculative verification trie builder.
// ============================================================================

static constexpr int kTrieMaxNodes = 256;
static constexpr int kTrieMaxWidth = 64;

__global__ void gpu_sort_verify_trie_u32_kernel(
    const uint32_t* __restrict__ d_root_tokens,
    const uint32_t* __restrict__ d_candidates,
    uint32_t* __restrict__ d_out_tokens,
    int32_t* __restrict__ d_out_parents,
    uint64_t* __restrict__ d_out_mask,
    int32_t* __restrict__ d_out_valid_count,
    int32_t batch_size,
    int32_t num_cands,
    int32_t depth_k,
    int32_t tree_width)
{
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int total_nodes = num_cands * depth_k;

    __shared__ uint32_t s_cands[kTrieMaxNodes];
    __shared__ int32_t s_first[kTrieMaxNodes];
    __shared__ uint64_t s_keys[kTrieMaxNodes];
    __shared__ int32_t s_node_id[kTrieMaxNodes];
    __shared__ int32_t s_node_to_slot[kTrieMaxNodes];
    __shared__ uint32_t s_out_tok[kTrieMaxWidth];
    __shared__ int32_t s_out_par[kTrieMaxWidth];
    __shared__ int32_t s_valid_count;

    // Load candidate matrix [N, K] into shared memory.
    const uint32_t* cand_base = d_candidates + static_cast<size_t>(b) * total_nodes;
    if (tid < total_nodes) {
        s_cands[tid] = cand_base[tid];
    }
    s_node_to_slot[tid] = -1;
    __syncthreads();

    // Compute prefix agreement votes, canonical representative, and distinct priority key.
    if (tid < total_nodes) {
        const int c = tid / depth_k;
        const int d = tid - c * depth_k;

        int votes = 0;
        int first_c = c;
        bool found_first = false;

        for (int c2 = 0; c2 < num_cands; ++c2) {
            bool match = true;
            for (int j = 0; j <= d; ++j) {
                if (s_cands[c * depth_k + j] != s_cands[c2 * depth_k + j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                ++votes;
                if (!found_first) {
                    first_c = c2;
                    found_first = true;
                }
            }
        }

        s_first[tid] = first_c;
        if (first_c == c) {
            // Strictly distinct lexicographic key: higher votes, shallower depth, lower cand index.
            const uint64_t key =
                static_cast<uint64_t>(votes) * static_cast<uint64_t>(total_nodes) +
                static_cast<uint64_t>(depth_k - 1 - d) * static_cast<uint64_t>(num_cands) +
                static_cast<uint64_t>(num_cands - 1 - c) + 1ULL;
            s_keys[tid] = key;
        } else {
            s_keys[tid] = 0ULL;
        }
        s_node_id[tid] = tid;
    } else {
        s_first[tid] = -1;
        s_keys[tid] = 0ULL;
        s_node_id[tid] = -1;
    }
    __syncthreads();

    // Parallel bitonic sort (descending by s_keys) over 256 slots in shared memory.
    for (int k_stage = 2; k_stage <= kTrieMaxNodes; k_stage <<= 1) {
        for (int j_step = k_stage >> 1; j_step > 0; j_step >>= 1) {
            const int ixj = tid ^ j_step;
            if (ixj > tid) {
                const bool ascending_half = ((tid & k_stage) != 0);
                const uint64_t k_a = s_keys[tid];
                const uint64_t k_b = s_keys[ixj];
                // Descending overall: swap if (!ascending_half && k_a < k_b) || (ascending_half && k_a > k_b)
                const bool do_swap = ascending_half ? (k_a > k_b) : (k_a < k_b);
                if (do_swap) {
                    s_keys[tid] = k_b;
                    s_keys[ixj] = k_a;
                    const int32_t n_a = s_node_id[tid];
                    s_node_id[tid] = s_node_id[ixj];
                    s_node_id[ixj] = n_a;
                }
            }
            __syncthreads();
        }
    }

    // Assign selected top-(tree_width - 1) nodes to tree slots [1 .. tree_width - 1].
    const uint32_t root_tok = d_root_tokens[b];
    if (tid == 0) {
        s_out_tok[0] = root_tok;
        s_out_par[0] = -1;
        atomicExch(&s_valid_count, 1);
    }
    __syncthreads();

    if (tid >= 1 && tid < tree_width) {
        const int rank_idx = tid - 1;
        const uint64_t k_val = s_keys[rank_idx];
        const int32_t orig_node = s_node_id[rank_idx];
        if (k_val > 0ULL && orig_node >= 0 && orig_node < total_nodes) {
            s_node_to_slot[orig_node] = tid;
            s_out_tok[tid] = s_cands[orig_node];
            atomicAdd(&s_valid_count, 1);
        } else {
            // Pad slot with duplicate root token (parent = 0).
            s_out_tok[tid] = root_tok;
            s_out_par[tid] = 0;
        }
    }
    __syncthreads();

    // Resolve parent slot indices via scatter/gather table.
    if (tid >= 1 && tid < tree_width) {
        const int rank_idx = tid - 1;
        const uint64_t k_val = s_keys[rank_idx];
        const int32_t orig_node = s_node_id[rank_idx];
        if (k_val > 0ULL && orig_node >= 0 && orig_node < total_nodes) {
            const int c = orig_node / depth_k;
            const int d = orig_node - c * depth_k;
            if (d == 0) {
                s_out_par[tid] = 0;
            } else {
                const int parent_c = s_first[c * depth_k + (d - 1)];
                const int parent_node = parent_c * depth_k + (d - 1);
                const int parent_slot = s_node_to_slot[parent_node];
                s_out_par[tid] = (parent_slot >= 0) ? parent_slot : 0;
            }
        }
    }
    __syncthreads();

    // Build 64-bit ancestor bitmask for each slot and write outputs.
    if (tid < tree_width) {
        uint64_t mask = 0ULL;
        int cur = tid;
        int guard = 0;
        while (cur >= 0 && cur < tree_width && guard <= tree_width) {
            mask |= (1ULL << cur);
            cur = s_out_par[cur];
            ++guard;
        }
        const size_t out_off = static_cast<size_t>(b) * tree_width + tid;
        d_out_tokens[out_off] = s_out_tok[tid];
        d_out_parents[out_off] = s_out_par[tid];
        d_out_mask[out_off] = mask;
    }
    if (tid == 0 && d_out_valid_count != nullptr) {
        d_out_valid_count[b] = s_valid_count;
    }
}

// ============================================================================
// FA2 attention with per-key additive bias register prefetch and
// pruning-conditional ssmax scalable-softmax temperature cooling.
// ============================================================================

static constexpr int kBiasAttnMaxHeadDim = 256;
static constexpr int kBiasAttnBlockN = 32;
static constexpr int kBiasAttnWarpsPerCta = 4;

__global__ void fa2_bias_ssmax_f16_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const float* __restrict__ key_bias,
    const float* __restrict__ ssmax_sigma,
    const int32_t* __restrict__ d_orig_pos,
    const int32_t* __restrict__ d_kept_pos,
    half* __restrict__ out,
    int32_t bsz,
    int32_t seqlen_q,
    int32_t seqlen_k,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t ssmax_enabled)
{
    const int q_head = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(blockIdx.y) * kBiasAttnWarpsPerCta;
    const int b = static_cast<int>(blockIdx.z);
    if (b >= bsz || q_head >= num_q_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_idx = q_tile + warp_id;
    const bool q_valid = (q_idx < seqlen_q);

    const int gqa_group = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_group;

    // Shared memory holds only the tiled K and V chunks (zero smem for key_bias).
    extern __shared__ half smem_kv[];
    half* s_k = smem_kv;                              // [kBiasAttnBlockN, head_dim]
    half* s_v = smem_kv + kBiasAttnBlockN * head_dim; // [kBiasAttnBlockN, head_dim]

    // Compute pruning-conditional ssmax temperature scale per query row.
    float eff_scale = sm_scale;
    if (q_valid && ssmax_enabled != 0 && ssmax_sigma != nullptr) {
        const int32_t p_q = (d_orig_pos != nullptr)
            ? d_orig_pos[static_cast<size_t>(b) * seqlen_q + q_idx]
            : q_idx;
        const int32_t m_q = (d_kept_pos != nullptr)
            ? d_kept_pos[static_cast<size_t>(b) * seqlen_q + q_idx]
            : (q_idx + 1);
        const float denom = logf(fmaxf(2.0f, static_cast<float>(p_q + 1)));
        const float numer = logf(fmaxf(2.0f, static_cast<float>(m_q)));
        const float r_q = fminf(1.0f, numer / denom);
        const float sp = stable_softplus_f32(ssmax_sigma[q_head]);
        const float s_eff = r_q * sp;
        eff_scale = sm_scale * s_eff * denom;
    }

    // Load Q row into registers (up to 8 elements per lane for head_dim <= 256).
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = 0.0f;
        acc[i] = 0.0f;
    }
    if (q_valid) {
        const half* q_ptr = q + ((static_cast<size_t>(b) * seqlen_q + q_idx) * num_q_heads + q_head) * head_dim;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                q_reg[i] = __half2float(q_ptr[d]);
            }
        }
    }

    const float* bias_row = (key_bias != nullptr)
        ? (key_bias + (static_cast<size_t>(b) * num_q_heads + q_head) * seqlen_k)
        : nullptr;

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    // Host guards (int64_t)num_kv_heads * head_dim <= INT32_MAX, keeping REG:48.
    const int kv_stride_tok = num_kv_heads * head_dim;
    const half* k_batch = k + static_cast<size_t>(b) * seqlen_k * kv_stride_tok + kv_head * head_dim;
    const half* v_batch = v + static_cast<size_t>(b) * seqlen_k * kv_stride_tok + kv_head * head_dim;

    for (int k_tile = 0; k_tile < seqlen_k; k_tile += kBiasAttnBlockN) {
        const int tile_len = (k_tile + kBiasAttnBlockN <= seqlen_k) ? kBiasAttnBlockN : (seqlen_k - k_tile);

        // Prefetch per-key additive bias into thread-private register BEFORE
        // KV tile barrier and QK dot-product loop (zero smem overhead).
        const int kb_col = k_tile + lane;
        const float kb_reg = (bias_row != nullptr && kb_col < seqlen_k) ? bias_row[kb_col] : 0.0f;

        // Cooperative CTA load of K and V tile into shared memory.
        const int total_elems = tile_len * head_dim;
        for (int idx = tid; idx < total_elems; idx += kBiasAttnWarpsPerCta * 32) {
            const int local_k = idx / head_dim;
            const int d = idx - local_k * head_dim;
            const size_t src_off = static_cast<size_t>(k_tile + local_k) * kv_stride_tok + d;
            s_k[idx] = k_batch[src_off];
            s_v[idx] = v_batch[src_off];
        }
        __syncthreads();

        if (q_valid) {
            for (int j = 0; j < tile_len; ++j) {
                const int k_pos = k_tile + j;
                const float kb_j = __shfl_sync(0xFFFFFFFFu, kb_reg, j);
                if (causal != 0 && k_pos > q_idx) {
                    continue;
                }

                const half* kj = s_k + j * head_dim;
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 32;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[i], __half2float(kj[d]), dot);
                    }
                }
                dot = warp_reduce_sum_f32(dot);
                const float logit = fmaf(dot, eff_scale, kb_j);

                const float new_max = fmaxf(m_max, logit);
                const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
                const float p = expf(logit - new_max);
                l_sum = fmaf(l_sum, alpha, p);
                m_max = new_max;

                const half* vj = s_v + j * head_dim;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = lane + i * 32;
                    if (d < head_dim) {
                        acc[i] = fmaf(acc[i], alpha, p * __half2float(vj[d]));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        half* out_ptr = out + ((static_cast<size_t>(b) * seqlen_q + q_idx) * num_q_heads + q_head) * head_dim;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                out_ptr[d] = __float2half(acc[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 2nd-order cumulant background attention + dual-slot peak isolation +
// exclusion mask + Post-RoPE convex-hull Psi_cos/Psi_sin scorer.
// ============================================================================

__global__ void cumulant_hull_attn_f16_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_raw,
    const half* __restrict__ v_raw,
    const half* __restrict__ k_bg_mean,
    const half* __restrict__ v_bg_mean,
    const float* __restrict__ k_bg_var,
    const float* __restrict__ bg_n_eff,
    const uint8_t* __restrict__ bg_excluded,
    const half* __restrict__ k_bg_peak,
    const half* __restrict__ v_bg_peak,
    const half* __restrict__ k_rel,
    const half* __restrict__ k_dc_mean,
    const float* __restrict__ psi_cos,
    const float* __restrict__ psi_sin,
    const float* __restrict__ center_cos,
    const float* __restrict__ center_sin,
    half* __restrict__ out,
    float* __restrict__ d_page_scores,
    int32_t bsz,
    int32_t n_raw,
    int32_t n_bg,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float tau_bg,
    float c_max)
{
    const int q_head = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (b >= bsz || q_head >= num_q_heads) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gqa_group = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_group;
    const int half_d = head_dim >> 1;

    // Load Q into registers.
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = 0.0f;
        acc[i] = 0.0f;
    }
    const half* q_ptr = q + (static_cast<size_t>(b) * num_q_heads + q_head) * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            q_reg[i] = __half2float(q_ptr[d]);
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    auto online_update = [&](float logit, const half* v_ptr) {
        const float new_max = fmaxf(m_max, logit);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
        const float p = expf(logit - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                acc[i] = fmaf(acc[i], alpha, p * __half2float(v_ptr[d]));
            }
        }
    };

    // Tier-1: Raw tokens.
    if (n_raw > 0 && k_raw != nullptr && v_raw != nullptr) {
        for (int t = 0; t < n_raw; ++t) {
            const size_t kv_off = ((static_cast<size_t>(b) * n_raw + t) * num_kv_heads + kv_head) * head_dim;
            const half* kt = k_raw + kv_off;
            const half* vt = v_raw + kv_off;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                if (d < head_dim) {
                    dot = fmaf(q_reg[i], __half2float(kt[d]), dot);
                }
            }
            dot = warp_reduce_sum_f32(dot);
            online_update(dot * sm_scale, vt);
        }
    }

    // Tier-2: Merged background blocks + optional dual-slot peak + convex-hull page score.
    const bool has_peak = (k_bg_peak != nullptr && v_bg_peak != nullptr);
    const bool has_hull = (d_page_scores != nullptr && k_rel != nullptr && k_dc_mean != nullptr &&
                           psi_cos != nullptr && psi_sin != nullptr &&
                           center_cos != nullptr && center_sin != nullptr);

    for (int bi = 0; bi < n_bg; ++bi) {
        const size_t bg_kv_off = ((static_cast<size_t>(b) * n_bg + bi) * num_kv_heads + kv_head) * head_dim;

        // Post-RoPE convex-hull effective key page score:
        // k_eff = R(p_bar) * (k_rel + Psi_b * mu_k).
        if (has_hull) {
            const half* kr = k_rel + bg_kv_off;
            const half* km = k_dc_mean + bg_kv_off;
            const size_t rope_off = (static_cast<size_t>(b) * n_bg + bi) * half_d;
            const float* pc = psi_cos + rope_off;
            const float* ps = psi_sin + rope_off;
            const float* cc = center_cos + rope_off;
            const float* cs = center_sin + rope_off;

            float hull_dot = 0.0f;
            for (int j = lane; j < half_d; j += 32) {
                const int d0 = 2 * j;
                const int d1 = d0 + 1;
                const float mu_x = __half2float(km[d0]);
                const float mu_y = __half2float(km[d1]);
                const float dc_x = pc[j] * mu_x - ps[j] * mu_y;
                const float dc_y = ps[j] * mu_x + pc[j] * mu_y;

                const float rx = __half2float(kr[d0]) + dc_x;
                const float ry = __half2float(kr[d1]) + dc_y;

                const float ke_x = cc[j] * rx - cs[j] * ry;
                const float ke_y = cs[j] * rx + cc[j] * ry;

                const float qx = __half2float(q_ptr[d0]);
                const float qy = __half2float(q_ptr[d1]);
                hull_dot = fmaf(qx, ke_x, fmaf(qy, ke_y, hull_dot));
            }
            hull_dot = warp_reduce_sum_f32(hull_dot);
            if (lane == 0) {
                d_page_scores[(static_cast<size_t>(b) * num_q_heads + q_head) * n_bg + bi] =
                    hull_dot * sm_scale;
            }
        }

        // Per-KV-head exclusion mask (-inf): prevents double-counting expanded blocks.
        if (bg_excluded != nullptr) {
            const uint8_t excl = bg_excluded[(static_cast<size_t>(b) * num_kv_heads + kv_head) * n_bg + bi];
            if (excl != 0) {
                continue;
            }
        }

        // Dual-slot peak isolation.
        float n_eff = bg_n_eff[static_cast<size_t>(b) * n_bg + bi];
        if (has_peak) {
            const half* kp = k_bg_peak + bg_kv_off;
            const half* vp = v_bg_peak + bg_kv_off;
            float dot_p = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                if (d < head_dim) {
                    dot_p = fmaf(q_reg[i], __half2float(kp[d]), dot_p);
                }
            }
            dot_p = warp_reduce_sum_f32(dot_p);
            online_update(dot_p * sm_scale, vp);
            n_eff = fmaxf(n_eff - 1.0f, 1.0f);
        } else {
            n_eff = fmaxf(n_eff, 1.0f);
        }

        // 2nd-order cumulant background logit:
        // l = (q . mu_k) * sm_scale + ln(n_eff) + tau_bg + clip(sum(q^2 * var_k) / (2*d), 0, c_max).
        const half* k_mu = k_bg_mean + bg_kv_off;
        const half* v_mu = v_bg_mean + bg_kv_off;
        const float* k_var = k_bg_var + bg_kv_off;

        float dot_bg = 0.0f;
        float var_acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                const float qv = q_reg[i];
                dot_bg = fmaf(qv, __half2float(k_mu[d]), dot_bg);
                var_acc = fmaf(qv * qv, k_var[d], var_acc);
            }
        }
        dot_bg = warp_reduce_sum_f32(dot_bg);
        var_acc = warp_reduce_sum_f32(var_acc);

        const float var_term = fminf(fmaxf(var_acc / (2.0f * static_cast<float>(head_dim)), 0.0f), c_max);
        const float l_bg = dot_bg * sm_scale + logf(n_eff) + tau_bg + var_term;
        online_update(l_bg, v_mu);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    half* out_ptr = out + (static_cast<size_t>(b) * num_q_heads + q_head) * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            out_ptr[d] = __float2half(acc[i] * inv_l);
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_gpu_sort_verify_trie_u32(
    const uint32_t* d_root_tokens,
    const uint32_t* d_candidates,
    uint32_t* d_out_tokens,
    int32_t* d_out_parents,
    uint64_t* d_out_mask,
    int32_t* d_out_valid_count,
    int32_t batch_size,
    int32_t num_cands,
    int32_t depth_k,
    int32_t tree_width,
    es_stream_t stream)
{
    if (!d_root_tokens || !d_candidates || !d_out_tokens || !d_out_parents || !d_out_mask ||
        batch_size <= 0 || num_cands <= 0 || depth_k <= 0 ||
        num_cands * depth_k > kTrieMaxNodes || tree_width < 2 || tree_width > kTrieMaxWidth) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    gpu_sort_verify_trie_u32_kernel<<<static_cast<unsigned int>(batch_size),
                                      kTrieMaxNodes, 0, cu_stream>>>(
        d_root_tokens, d_candidates, d_out_tokens, d_out_parents, d_out_mask,
        d_out_valid_count, batch_size, num_cands, depth_k, tree_width);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_fa2_bias_ssmax_f16(
    const void* q,
    const void* k,
    const void* v,
    const float* key_bias,
    const float* ssmax_sigma,
    const int32_t* d_orig_pos,
    const int32_t* d_kept_pos,
    void* out,
    int32_t bsz,
    int32_t seqlen_q,
    int32_t seqlen_k,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t causal,
    int32_t ssmax_enabled,
    es_stream_t stream)
{
    if (!q || !k || !v || !out ||
        bsz <= 0 || seqlen_q <= 0 || seqlen_k <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > kBiasAttnMaxHeadDim ||
        static_cast<int64_t>(num_kv_heads) * head_dim > INT32_MAX) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t smem_bytes = static_cast<size_t>(2) * kBiasAttnBlockN * head_dim * sizeof(half);
    const int64_t grid_y = (static_cast<int64_t>(seqlen_q) + kBiasAttnWarpsPerCta - 1) / kBiasAttnWarpsPerCta;
    if (grid_y > 65535 || bsz > 65535) {
        return ES_ERR_INVALID_ARG;
    }
    dim3 grid(static_cast<unsigned int>(num_q_heads),
              static_cast<unsigned int>(grid_y),
              static_cast<unsigned int>(bsz));
    dim3 block(kBiasAttnWarpsPerCta * 32);
    fa2_bias_ssmax_f16_kernel<<<grid, block, smem_bytes, cu_stream>>>(
        reinterpret_cast<const half*>(q),
        reinterpret_cast<const half*>(k),
        reinterpret_cast<const half*>(v),
        key_bias,
        ssmax_sigma,
        d_orig_pos,
        d_kept_pos,
        reinterpret_cast<half*>(out),
        bsz,
        seqlen_q,
        seqlen_k,
        num_q_heads,
        num_kv_heads,
        head_dim,
        sm_scale,
        causal,
        ssmax_enabled);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_cumulant_hull_attn_f16(
    const void* q,
    const void* k_raw,
    const void* v_raw,
    const void* k_bg_mean,
    const void* v_bg_mean,
    const float* k_bg_var,
    const float* bg_n_eff,
    const uint8_t* bg_excluded,
    const void* k_bg_peak,
    const void* v_bg_peak,
    const void* k_rel,
    const void* k_dc_mean,
    const float* psi_cos,
    const float* psi_sin,
    const float* center_cos,
    const float* center_sin,
    void* out,
    float* d_page_scores,
    int32_t bsz,
    int32_t n_raw,
    int32_t n_bg,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    float tau_bg,
    float c_max,
    es_stream_t stream)
{
    if (!q || !k_bg_mean || !v_bg_mean || !k_bg_var || !bg_n_eff || !out ||
        bsz <= 0 || n_raw < 0 || n_bg < 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
        head_dim <= 0 || (head_dim & 1) != 0 || head_dim > kBiasAttnMaxHeadDim) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(bsz));
    dim3 block(32);
    cumulant_hull_attn_f16_kernel<<<grid, block, 0, cu_stream>>>(
        reinterpret_cast<const half*>(q),
        reinterpret_cast<const half*>(k_raw),
        reinterpret_cast<const half*>(v_raw),
        reinterpret_cast<const half*>(k_bg_mean),
        reinterpret_cast<const half*>(v_bg_mean),
        k_bg_var,
        bg_n_eff,
        bg_excluded,
        reinterpret_cast<const half*>(k_bg_peak),
        reinterpret_cast<const half*>(v_bg_peak),
        reinterpret_cast<const half*>(k_rel),
        reinterpret_cast<const half*>(k_dc_mean),
        psi_cos,
        psi_sin,
        center_cos,
        center_sin,
        reinterpret_cast<half*>(out),
        d_page_scores,
        bsz,
        n_raw,
        n_bg,
        num_q_heads,
        num_kv_heads,
        head_dim,
        sm_scale,
        tau_bg,
        c_max);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
