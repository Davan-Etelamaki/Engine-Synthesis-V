// Clean-room CUDA kernels for DFlash2 speculative candidate selection (chain & tree).
// Supports both sm_89 and sm_120a targets with zero per-thread local stack usage.

#include "dflash2_common.cuh"
#include "common/es_pdl.cuh"
#include <limits.h>
#include <mutex>

namespace {

struct DFlash2ChunkTopK {
    float   vals[kDFlash2MaxTopK];
    int32_t idxs[kDFlash2MaxTopK];
    float   tail_m;
    float   tail_sum1;
    float   tail_sum2;
    int32_t count;
};
static_assert(sizeof(DFlash2ChunkTopK) <= 288, "DFlash2ChunkTopK must fit within 288 bytes");

template <typename T>
__device__ __forceinline__ float load_logit_f32(const T* ptr, int idx);

template <>
__device__ __forceinline__ float load_logit_f32<float>(const float* ptr, int idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_logit_f32<half>(const half* ptr, int idx) {
    return __half2float(ptr[idx]);
}

static DFlash2ChunkTopK* get_dflash2_select_scratch(size_t need_bytes) {
    constexpr int kMaxDevs = 16;
    static std::mutex s_mu;
    static void* s_ptrs[kMaxDevs] = {};
    static size_t s_caps[kMaxDevs] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        dev = 0;
    }
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_caps[dev] < need_bytes) {
        if (s_ptrs[dev] != nullptr) {
            cudaFree(s_ptrs[dev]);
            s_ptrs[dev] = nullptr;
            s_caps[dev] = 0;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
            return nullptr;
        }
        s_ptrs[dev] = p;
        s_caps[dev] = need_bytes;
    }
    return reinterpret_cast<DFlash2ChunkTopK*>(s_ptrs[dev]);
}

__device__ __forceinline__ bool is_better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

constexpr float kDFlash2SiblingMinProb = 0.15f;
constexpr int   kDFlash2SiblingMaxDepth = 4;

// ============================================================================
// 1. Two-stage GPU-wide parallel chain candidate selector (FP16 / FP32 logits)
// ============================================================================
template <typename T>
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_select_chain_stage1_kernel(
    const T* __restrict__ logits,
    DFlash2ChunkTopK* __restrict__ scratch,
    int bsz,
    int block_size,
    int vocab_size,
    int top_k,
    int has_root_row)
{
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;
    const int chunk = (int)blockIdx.x;
    const int p_idx = (int)blockIdx.y;
    const int b     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int n_draft = block_size - 1;
    if (b >= bsz || p_idx >= n_draft || chunk >= kDFlash2SelectChunks) {
        return;
    }

    const int eff_k = (top_k < vocab_size) ? top_k : vocab_size;
    const int chunk_len = (vocab_size + kDFlash2SelectChunks - 1) / kDFlash2SelectChunks;
    const int v_start = chunk * chunk_len;
    const int v_end_raw = v_start + chunk_len;
    const int v_end = (v_end_raw < vocab_size) ? v_end_raw : vocab_size;

    DFlash2ChunkTopK* out_c = scratch +
        (((int64_t)b * (int64_t)n_draft + (int64_t)p_idx) * (int64_t)kDFlash2SelectChunks + (int64_t)chunk);

    if (v_start >= v_end) {
        if (tid < eff_k) {
            out_c->vals[tid] = -INFINITY;
            out_c->idxs[tid] = INT32_MAX;
        }
        if (tid == 0) {
            out_c->tail_m = -INFINITY;
            out_c->tail_sum1 = 0.0f;
            out_c->tail_sum2 = 0.0f;
            out_c->count = 0;
        }
        return;
    }

    __shared__ float   s_wval[kNumWarps][kDFlash2MaxTopK];
    __shared__ int32_t s_widx[kNumWarps][kDFlash2MaxTopK];
    __shared__ float   s_topk_val[kDFlash2MaxTopK];
    __shared__ int32_t s_topk_idx[kDFlash2MaxTopK];
    __shared__ float   s_reduce[kNumWarps];
    __shared__ int32_t s_valid_cnt;

    const int64_t row_idx = has_root_row
        ? ((int64_t)b * (int64_t)block_size + (int64_t)(p_idx + 1))
        : ((int64_t)b * (int64_t)n_draft + (int64_t)p_idx);
    const T* row_logits = logits + row_idx * (int64_t)vocab_size;

    if (lane < eff_k) {
        s_wval[warp][lane] = -INFINITY;
        s_widx[warp][lane] = INT32_MAX;
    }
    __syncwarp();

    float warp_kth_val = -INFINITY;
    int32_t warp_kth_idx = INT32_MAX;

    const int slice_len = v_end - v_start;
    const int iter_end = ((slice_len + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads) * kDFlash2BlockThreads;
    for (int off = tid; off < iter_end; off += kDFlash2BlockThreads) {
        const int v = v_start + off;
        const bool valid = (off < slice_len);
        const float raw_val = valid ? load_logit_f32(row_logits, v) : -INFINITY;
        const bool ok = valid && isfinite(raw_val);
        const float val = ok ? raw_val : -INFINITY;
        const bool beat = ok && is_better_cand(val, v, warp_kth_val, warp_kth_idx);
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
        int32_t cnt = 0;
        for (int i = 0; i < eff_k; ++i) {
            if (s_topk_idx[i] != INT32_MAX) {
                ++cnt;
            } else {
                break;
            }
        }
        s_valid_cnt = cnt;
    }
    __syncthreads();

    const int local_cnt = (int)s_valid_cnt;
    const float kth_val = (local_cnt == eff_k) ? s_topk_val[eff_k - 1] : -INFINITY;
    float t_max = -INFINITY;
    float t_sum1 = 0.0f;
    float t_sum2 = 0.0f;

    if (local_cnt == eff_k) {
        for (int v = v_start + tid; v < v_end; v += kDFlash2BlockThreads) {
            const float raw_val = load_logit_f32(row_logits, v);
            if (!isfinite(raw_val)) continue;
            const float val = raw_val;
            bool in_topk = false;
            if (val >= kth_val) {
                for (int i = 0; i < local_cnt; ++i) {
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
    }

    const float chunk_m_tail = block_reduce_max<kNumWarps>(t_max, s_reduce);
    float scaled_sum1 = 0.0f;
    float scaled_sum2 = 0.0f;
    if (t_max != -INFINITY && chunk_m_tail != -INFINITY) {
        const float sc = expf(t_max - chunk_m_tail);
        scaled_sum1 = t_sum1 * sc;
        scaled_sum2 = t_sum2 * (sc * sc);
    }
    const float chunk_sum1 = block_reduce_sum<kNumWarps>(scaled_sum1, s_reduce);
    const float chunk_sum2 = block_reduce_sum<kNumWarps>(scaled_sum2, s_reduce);

    if (tid < eff_k) {
        out_c->vals[tid] = s_topk_val[tid];
        out_c->idxs[tid] = s_topk_idx[tid];
    }
    if (tid == 0) {
        out_c->tail_m = chunk_m_tail;
        out_c->tail_sum1 = chunk_sum1;
        out_c->tail_sum2 = chunk_sum2;
        out_c->count = local_cnt;
    }
}

__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_select_chain_stage2_kernel(
    const DFlash2ChunkTopK* __restrict__ scratch,
    const __nv_bfloat16* __restrict__ proj_hidden,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const int32_t* __restrict__ root_tokens,
    const int32_t* __restrict__ vocab_map,
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_probs,
    float* __restrict__ out_sum_sq,
    int bsz,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k)
{
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;
    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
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
    __shared__ int32_t s_global_cnt;

    const int eff_k = (top_k < short_vocab_size) ? top_k : short_vocab_size;
    const int n_draft = block_size - 1;
    const int total_cands = kDFlash2SelectChunks * eff_k;
    const int iter_end = ((total_cands + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads) * kDFlash2BlockThreads;

    if (tid == 0) {
        s_prev_tok = root_tokens[b];
    }
    __syncthreads();

    for (int pos = 1; pos < block_size; ++pos) {
        const int p_idx = pos - 1;
        const DFlash2ChunkTopK* chunks = scratch +
            ((int64_t)b * (int64_t)n_draft + (int64_t)p_idx) * (int64_t)kDFlash2SelectChunks;

        // 1. Merge kDFlash2SelectChunks * eff_k chunk candidates into exact global Top-K
        if (lane < eff_k) {
            s_wval[warp][lane] = -INFINITY;
            s_widx[warp][lane] = INT32_MAX;
        }
        __syncwarp();

        float warp_kth_val = -INFINITY;
        int32_t warp_kth_idx = INT32_MAX;

        for (int flat = tid; flat < iter_end; flat += kDFlash2BlockThreads) {
            bool ok = false;
            float val = -INFINITY;
            int32_t tok = INT32_MAX;
            if (flat < total_cands) {
                const int c = flat / eff_k;
                const int j = flat - c * eff_k;
                if (j < chunks[c].count) {
                    const float rv = chunks[c].vals[j];
                    const int32_t ri = chunks[c].idxs[j];
                    if (ri != INT32_MAX && isfinite(rv)) {
                        ok = true;
                        val = rv;
                        tok = ri;
                    }
                }
            }
            const bool beat = ok && is_better_cand(val, tok, warp_kth_val, warp_kth_idx);
            unsigned mask = __ballot_sync(0xFFFFFFFFu, beat);
            while (mask != 0u) {
                const int src_lane = __ffs((int)mask) - 1;
                mask &= (mask - 1u);
                const float cv = __shfl_sync(0xFFFFFFFFu, val, src_lane);
                const int32_t ci = __shfl_sync(0xFFFFFFFFu, tok, src_lane);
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
            int32_t gcnt = 0;
            for (int i = 0; i < eff_k; ++i) {
                if (s_topk_idx[i] != INT32_MAX) {
                    ++gcnt;
                } else {
                    break;
                }
            }
            s_global_cnt = gcnt;
        }
        __syncthreads();

        // 2. Fold all non-selected chunk candidates + chunk tail triples into exact global tail
        const int global_cnt = (int)s_global_cnt;
        const float global_kth = (global_cnt == eff_k) ? s_topk_val[eff_k - 1] : -INFINITY;
        float t_max = -INFINITY;
        float t_sum1 = 0.0f;
        float t_sum2 = 0.0f;

        if (global_cnt == eff_k) {
            for (int flat = tid; flat < total_cands; flat += kDFlash2BlockThreads) {
                const int c = flat / eff_k;
                const int j = flat - c * eff_k;
                if (j >= chunks[c].count) continue;
                const float val = chunks[c].vals[j];
                const int32_t tok = chunks[c].idxs[j];
                if (tok == INT32_MAX || !isfinite(val)) continue;
                bool in_global = false;
                if (val >= global_kth) {
                    for (int i = 0; i < global_cnt; ++i) {
                        if (s_topk_idx[i] == tok) {
                            in_global = true;
                            break;
                        }
                    }
                }
                if (!in_global) {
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
        }

        if (tid < kDFlash2SelectChunks) {
            const float cm = chunks[tid].tail_m;
            const float cs1 = chunks[tid].tail_sum1;
            const float cs2 = chunks[tid].tail_sum2;
            if (cm != -INFINITY && cs1 > 0.0f) {
                if (t_max == -INFINITY) {
                    t_max = cm;
                    t_sum1 = cs1;
                    t_sum2 = cs2;
                } else if (cm > t_max) {
                    const float sc = expf(t_max - cm);
                    t_sum1 = t_sum1 * sc + cs1;
                    t_sum2 = t_sum2 * (sc * sc) + cs2;
                    t_max = cm;
                } else {
                    const float sc = expf(cm - t_max);
                    t_sum1 += cs1 * sc;
                    t_sum2 += cs2 * (sc * sc);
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
            s_tail_m = global_m_tail;
            s_tail_sum2 = total_tail_sum2;
            s_tail_lse = (total_tail_sum1 > 0.0f && global_m_tail != -INFINITY)
                             ? (global_m_tail + logf(total_tail_sum1))
                             : -INFINITY;
            if (vocab_map != nullptr) {
                for (int i = 0; i < eff_k; ++i) {
                    const int32_t c = s_topk_idx[i];
                    s_topk_idx[i] = (c >= 0 && c < short_vocab_size) ? vocab_map[c] : INT32_MAX;
                }
            }
        }
        __syncthreads();

        // 3. Apply rank-R codebook dot-product and exact softmax
        const int32_t prev_tok = s_prev_tok;
        const bool use_cb = (proj_hidden != nullptr && pred_cb != nullptr && succ_cb != nullptr &&
                             selector_rank > 0 && prev_tok >= 0 && prev_tok < full_vocab_size);
        const __nv_bfloat16* h_row = use_cb
            ? (proj_hidden + ((int64_t)b * (int64_t)block_size + (int64_t)pos) * (int64_t)selector_rank)
            : nullptr;
        const __nv_bfloat16* pred_row = use_cb
            ? (pred_cb + (int64_t)prev_tok * (int64_t)selector_rank)
            : nullptr;

        for (int i = 0; i < eff_k; ++i) {
            float delta = 0.0f;
            const int32_t cand = s_topk_idx[i];
            if (use_cb && cand >= 0 && cand < full_vocab_size) {
                const __nv_bfloat16* succ_row = succ_cb + (int64_t)cand * (int64_t)selector_rank;
                float part = 0.0f;
                for (int r = tid; r < selector_rank; r += kDFlash2BlockThreads) {
                    part += bf16_to_f32(h_row[r]) * bf16_to_f32(pred_row[r]) * bf16_to_f32(succ_row[r]);
                }
                delta = block_reduce_sum<kNumWarps>(part, s_reduce);
            }
            if (tid == 0) {
                s_adj_logit[i] = (cand >= 0 && cand < full_vocab_size) ? (s_topk_val[i] + delta) : -INFINITY;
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

            const int out_off = b * n_draft + p_idx;
            const int32_t raw_tok = s_topk_idx[best_i];
            const int32_t safe_tok = (raw_tok >= 0 && raw_tok < full_vocab_size) ? raw_tok : 0;
            out_tokens[out_off] = safe_tok;
            if (out_probs != nullptr)  out_probs[out_off]  = (raw_tok >= 0 && raw_tok < full_vocab_size) ? best_prob : 0.0f;
            if (out_sum_sq != nullptr) out_sum_sq[out_off] = sum_sq;
            s_prev_tok = safe_tok;
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Stage-2 tree builder (deep-spine guarantee + high-prob sibling expansion)
// ============================================================================
__device__ __forceinline__ void eval_tree_node_cond_probs(
    int next_pos,
    int32_t prev_tok,
    int full_vocab_size,
    int selector_rank,
    int eff_k,
    const __nv_bfloat16* __restrict__ proj_hidden,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const float* s_vals,
    const int32_t* s_idxs,
    float tail_lse,
    float* s_reduce,
    float* s_adj_logit,
    float* s_cond_prob)
{
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;
    const int tid = (int)threadIdx.x;
    const bool use_cb = (proj_hidden != nullptr && pred_cb != nullptr && succ_cb != nullptr &&
                         selector_rank > 0 && prev_tok >= 0 && prev_tok < full_vocab_size);
    const __nv_bfloat16* h_row = use_cb
        ? (proj_hidden + (int64_t)next_pos * (int64_t)selector_rank)
        : nullptr;
    const __nv_bfloat16* pred_row = use_cb
        ? (pred_cb + (int64_t)prev_tok * (int64_t)selector_rank)
        : nullptr;

    for (int i = 0; i < eff_k; ++i) {
        float delta = 0.0f;
        const int32_t cand = s_idxs[i];
        if (use_cb && cand >= 0 && cand < full_vocab_size) {
            const __nv_bfloat16* succ_row = succ_cb + (int64_t)cand * (int64_t)selector_rank;
            float part = 0.0f;
            for (int r = tid; r < selector_rank; r += kDFlash2BlockThreads) {
                part += bf16_to_f32(h_row[r]) * bf16_to_f32(pred_row[r]) * bf16_to_f32(succ_row[r]);
            }
            delta = block_reduce_sum<kNumWarps>(part, s_reduce);
        }
        if (tid == 0) {
            s_adj_logit[i] = (cand >= 0 && cand < full_vocab_size) ? (s_vals[i] + delta) : -INFINITY;
        }
    }
    __syncthreads();

    if (tid == 0) {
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
    }
    __syncthreads();
}

__device__ __forceinline__ void push_tree_frontier(
    int32_t child_tok,
    int32_t parent_id,
    int32_t depth,
    float child_score,
    int32_t* s_fr_tok,
    int32_t* s_fr_par,
    int32_t* s_fr_dep,
    float* s_fr_scr,
    int* s_fr_len)
{
    if (*s_fr_len < kDFlash2MaxFrontier) {
        const int f = (*s_fr_len)++;
        s_fr_tok[f] = child_tok;
        s_fr_par[f] = parent_id;
        s_fr_dep[f] = depth;
        s_fr_scr[f] = child_score;
    } else {
        int worst_f = 0;
        for (int f = 1; f < kDFlash2MaxFrontier; ++f) {
            if (s_fr_scr[f] < s_fr_scr[worst_f]) {
                worst_f = f;
            }
        }
        if (child_score > s_fr_scr[worst_f]) {
            s_fr_tok[worst_f] = child_tok;
            s_fr_par[worst_f] = parent_id;
            s_fr_dep[worst_f] = depth;
            s_fr_scr[worst_f] = child_score;
        }
    }
}

__global__ __launch_bounds__(kDFlash2BlockThreads, 1) void dflash2_select_tree_stage2_kernel(
    const DFlash2ChunkTopK* __restrict__ scratch,
    const __nv_bfloat16* __restrict__ proj_hidden,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t root_token,
    const int32_t* __restrict__ vocab_map,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_parents,
    float* __restrict__ out_scores,
    int* __restrict__ out_count,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor)
{
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float   s_wval[kNumWarps][kDFlash2MaxTopK];
    __shared__ int32_t s_widx[kNumWarps][kDFlash2MaxTopK];
    __shared__ float   s_pos_val[kDFlash2MaxTreeBlock][kDFlash2MaxTopK];
    __shared__ int32_t s_pos_idx[kDFlash2MaxTreeBlock][kDFlash2MaxTopK];
    __shared__ float   s_pos_tail_lse[kDFlash2MaxTreeBlock];
    __shared__ float   s_reduce[kNumWarps];
    __shared__ int32_t s_global_cnt;

    __shared__ float   s_adj_logit[kDFlash2MaxTopK];
    __shared__ float   s_cond_prob[kDFlash2MaxTopK];

    // Tree node storage
    __shared__ int32_t s_tree_tok[kDFlash2MaxTreeNodes];
    __shared__ int32_t s_tree_par[kDFlash2MaxTreeNodes];
    __shared__ int32_t s_tree_dep[kDFlash2MaxTreeNodes];
    __shared__ float   s_tree_scr[kDFlash2MaxTreeNodes];

    // Frontier storage for high-probability sibling branches (depths 1..4)
    __shared__ int32_t s_fr_tok[kDFlash2MaxFrontier];
    __shared__ int32_t s_fr_par[kDFlash2MaxFrontier];
    __shared__ int32_t s_fr_dep[kDFlash2MaxFrontier];
    __shared__ float   s_fr_scr[kDFlash2MaxFrontier];

    __shared__ int     s_n_nodes;
    __shared__ int     s_fr_len;
    __shared__ int     s_expand_node;

    const int eff_k = (top_k < short_vocab_size) ? top_k : short_vocab_size;
    const int eff_b = (branch_factor < eff_k) ? branch_factor : eff_k;
    const int target_nodes = (max_nodes < kDFlash2MaxTreeNodes) ? max_nodes : kDFlash2MaxTreeNodes;
    const int spine_nodes = (block_size < target_nodes) ? block_size : target_nodes;
    const int total_cands = kDFlash2SelectChunks * eff_k;
    const int iter_end = ((total_cands + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads) * kDFlash2BlockThreads;

    // Step 1: Merge Stage-1 chunk Top-K + exact tail_lse for every draft position 1..block_size-1
    for (int pos = 1; pos < block_size; ++pos) {
        const int p_idx = pos - 1;
        const DFlash2ChunkTopK* chunks = scratch + (int64_t)p_idx * (int64_t)kDFlash2SelectChunks;

        if (lane < eff_k) {
            s_wval[warp][lane] = -INFINITY;
            s_widx[warp][lane] = INT32_MAX;
        }
        __syncwarp();

        float warp_kth_val = -INFINITY;
        int32_t warp_kth_idx = INT32_MAX;

        for (int flat = tid; flat < iter_end; flat += kDFlash2BlockThreads) {
            bool ok = false;
            float val = -INFINITY;
            int32_t tok = INT32_MAX;
            if (flat < total_cands) {
                const int c = flat / eff_k;
                const int j = flat - c * eff_k;
                if (j < chunks[c].count) {
                    const float rv = chunks[c].vals[j];
                    const int32_t ri = chunks[c].idxs[j];
                    if (ri != INT32_MAX && isfinite(rv)) {
                        ok = true;
                        val = rv;
                        tok = ri;
                    }
                }
            }
            const bool beat = ok && is_better_cand(val, tok, warp_kth_val, warp_kth_idx);
            unsigned mask = __ballot_sync(0xFFFFFFFFu, beat);
            while (mask != 0u) {
                const int src_lane = __ffs((int)mask) - 1;
                mask &= (mask - 1u);
                const float cv = __shfl_sync(0xFFFFFFFFu, val, src_lane);
                const int32_t ci = __shfl_sync(0xFFFFFFFFu, tok, src_lane);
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

        if (tid == 0) {
            for (int i = 0; i < eff_k; ++i) {
                s_pos_val[pos][i] = -INFINITY;
                s_pos_idx[pos][i] = INT32_MAX;
            }
            for (int w = 0; w < kNumWarps; ++w) {
                for (int j = 0; j < eff_k; ++j) {
                    const float cv = s_wval[w][j];
                    const int32_t ci = s_widx[w][j];
                    if (ci == INT32_MAX) break;
                    if (is_better_cand(cv, ci, s_pos_val[pos][eff_k - 1], s_pos_idx[pos][eff_k - 1])) {
                        int ins = eff_k - 1;
                        while (ins > 0 && is_better_cand(cv, ci, s_pos_val[pos][ins - 1], s_pos_idx[pos][ins - 1])) {
                            s_pos_val[pos][ins] = s_pos_val[pos][ins - 1];
                            s_pos_idx[pos][ins] = s_pos_idx[pos][ins - 1];
                            --ins;
                        }
                        s_pos_val[pos][ins] = cv;
                        s_pos_idx[pos][ins] = ci;
                    }
                }
            }
            int32_t gcnt = 0;
            for (int i = 0; i < eff_k; ++i) {
                if (s_pos_idx[pos][i] != INT32_MAX) {
                    ++gcnt;
                } else {
                    break;
                }
            }
            s_global_cnt = gcnt;
        }
        __syncthreads();

        const int global_cnt = (int)s_global_cnt;
        const float global_kth = (global_cnt == eff_k) ? s_pos_val[pos][eff_k - 1] : -INFINITY;
        float t_max = -INFINITY;
        float t_sum1 = 0.0f;

        if (global_cnt == eff_k) {
            for (int flat = tid; flat < total_cands; flat += kDFlash2BlockThreads) {
                const int c = flat / eff_k;
                const int j = flat - c * eff_k;
                if (j >= chunks[c].count) continue;
                const float val = chunks[c].vals[j];
                const int32_t tok = chunks[c].idxs[j];
                if (tok == INT32_MAX || !isfinite(val)) continue;
                bool in_global = false;
                if (val >= global_kth) {
                    for (int i = 0; i < global_cnt; ++i) {
                        if (s_pos_idx[pos][i] == tok) {
                            in_global = true;
                            break;
                        }
                    }
                }
                if (!in_global) {
                    if (val > t_max) {
                        const float sc = (t_max == -INFINITY) ? 0.0f : expf(t_max - val);
                        t_sum1 = t_sum1 * sc + 1.0f;
                        t_max = val;
                    } else if (t_max != -INFINITY) {
                        t_sum1 += expf(val - t_max);
                    }
                }
            }
        }

        if (tid < kDFlash2SelectChunks) {
            const float cm = chunks[tid].tail_m;
            const float cs1 = chunks[tid].tail_sum1;
            if (cm != -INFINITY && cs1 > 0.0f) {
                if (t_max == -INFINITY) {
                    t_max = cm;
                    t_sum1 = cs1;
                } else if (cm > t_max) {
                    t_sum1 = t_sum1 * expf(t_max - cm) + cs1;
                    t_max = cm;
                } else {
                    t_sum1 += cs1 * expf(cm - t_max);
                }
            }
        }

        const float global_m_tail = block_reduce_max<kNumWarps>(t_max, s_reduce);
        float scaled_sum1 = 0.0f;
        if (t_max != -INFINITY && global_m_tail != -INFINITY) {
            scaled_sum1 = t_sum1 * expf(t_max - global_m_tail);
        }
        const float total_tail_sum1 = block_reduce_sum<kNumWarps>(scaled_sum1, s_reduce);

        if (tid == 0) {
            s_pos_tail_lse[pos] = (total_tail_sum1 > 0.0f && global_m_tail != -INFINITY)
                                      ? (global_m_tail + logf(total_tail_sum1))
                                      : -INFINITY;
            if (vocab_map != nullptr) {
                for (int i = 0; i < eff_k; ++i) {
                    const int32_t c = s_pos_idx[pos][i];
                    s_pos_idx[pos][i] = (c >= 0 && c < short_vocab_size) ? vocab_map[c] : INT32_MAX;
                }
            }
        }
        __syncthreads();
    }

    // Step 2: Emit root (node 0) and guaranteed greedy depth-(block_size-1) linear spine
    if (tid == 0) {
        s_tree_tok[0] = root_token;
        s_tree_par[0] = -1;
        s_tree_dep[0] = 0;
        s_tree_scr[0] = 1.0f;
        s_n_nodes = 1;
        s_fr_len = 0;
        s_expand_node = -1;
    }
    __syncthreads();

    for (int pos = 1; pos < spine_nodes; ++pos) {
        const int u = pos - 1;
        eval_tree_node_cond_probs(
            pos, s_tree_tok[u], full_vocab_size, selector_rank, eff_k,
            proj_hidden, pred_cb, succ_cb,
            s_pos_val[pos], s_pos_idx[pos], s_pos_tail_lse[pos],
            s_reduce, s_adj_logit, s_cond_prob);

        if (tid == 0) {
            int best_i = 0;
            for (int i = 1; i < eff_k; ++i) {
                if (is_better_cand(s_adj_logit[i], s_pos_idx[pos][i],
                                   s_adj_logit[best_i], s_pos_idx[pos][best_i])) {
                    best_i = i;
                }
            }

            const int new_id = s_n_nodes++;
            const int32_t raw_tok = s_pos_idx[pos][best_i];
            const bool tok_ok = (raw_tok >= 0 && raw_tok < full_vocab_size);
            const float parent_score = s_tree_scr[u];
            s_tree_tok[new_id] = tok_ok ? raw_tok : 0;
            s_tree_par[new_id] = u;
            s_tree_dep[new_id] = pos;
            s_tree_scr[new_id] = parent_score * (tok_ok ? s_cond_prob[best_i] : 0.0f);

            // Queue high-probability sibling branches at depths 1..4
            if (pos <= kDFlash2SiblingMaxDepth && target_nodes > spine_nodes && eff_b > 1) {
                uint32_t picked_mask = (1u << best_i);
                for (int b_idx = 1; b_idx < eff_b; ++b_idx) {
                    int sib_i = -1;
                    for (int i = 0; i < eff_k; ++i) {
                        if (picked_mask & (1u << i)) continue;
                        if (s_cond_prob[i] < kDFlash2SiblingMinProb) continue;
                        const int32_t cand = s_pos_idx[pos][i];
                        if (cand < 0 || cand >= full_vocab_size) continue;
                        if (sib_i < 0 || is_better_cand(s_cond_prob[i], cand,
                                                        s_cond_prob[sib_i], s_pos_idx[pos][sib_i])) {
                            sib_i = i;
                        }
                    }
                    if (sib_i < 0) break;
                    picked_mask |= (1u << sib_i);
                    push_tree_frontier(
                        s_pos_idx[pos][sib_i], u, pos, parent_score * s_cond_prob[sib_i],
                        s_fr_tok, s_fr_par, s_fr_dep, s_fr_scr, &s_fr_len);
                }
            }
        }
        __syncthreads();
    }

    // Step 3: Spend remaining budget on high-probability sibling branches (depths 1..4)
    while (true) {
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

                const int next_dep = s_tree_dep[new_id] + 1;
                if (s_n_nodes < target_nodes && next_dep <= kDFlash2SiblingMaxDepth && next_dep < block_size) {
                    s_expand_node = new_id;
                } else {
                    s_expand_node = -1;
                }
            }
        }
        __syncthreads();

        const int u = s_expand_node;
        if (u == -2) {
            break;
        }
        if (u >= 0) {
            const int next_pos = s_tree_dep[u] + 1;
            eval_tree_node_cond_probs(
                next_pos, s_tree_tok[u], full_vocab_size, selector_rank, eff_k,
                proj_hidden, pred_cb, succ_cb,
                s_pos_val[next_pos], s_pos_idx[next_pos], s_pos_tail_lse[next_pos],
                s_reduce, s_adj_logit, s_cond_prob);

            if (tid == 0) {
                uint32_t picked_mask = 0u;
                const float parent_score = s_tree_scr[u];
                for (int b_idx = 0; b_idx < eff_b; ++b_idx) {
                    int best_i = -1;
                    for (int i = 0; i < eff_k; ++i) {
                        if (picked_mask & (1u << i)) continue;
                        if (s_cond_prob[i] < kDFlash2SiblingMinProb) continue;
                        const int32_t cand = s_pos_idx[next_pos][i];
                        if (cand < 0 || cand >= full_vocab_size) continue;
                        if (best_i < 0 || is_better_cand(s_cond_prob[i], cand,
                                                         s_cond_prob[best_i], s_pos_idx[next_pos][best_i])) {
                            best_i = i;
                        }
                    }
                    if (best_i < 0) break;
                    picked_mask |= (1u << best_i);
                    push_tree_frontier(
                        s_pos_idx[next_pos][best_i], u, next_pos, parent_score * s_cond_prob[best_i],
                        s_fr_tok, s_fr_par, s_fr_dep, s_fr_scr, &s_fr_len);
                }
            }
            __syncthreads();
        }
    }

    // Step 4: Write tree outputs (preserves full spine + accepted siblings)
    if (tid == 0) {
        const int final_count = s_n_nodes;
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
// 3. Multi-row 32K INT8 Draft LM Head GEMV/GEMM (DP4A, 4/8-row weight reuse)
// ============================================================================
constexpr int kDraft32kMaxK = 8192;
constexpr int kDraft32kRowTile4 = 4;
constexpr int kDraft32kRowTile8 = 8;
constexpr int kDraft32kMaxK8 = 4096;

template <int ROW_TILE, int MAX_K>
__global__ __launch_bounds__(256, 2) void dflash2_draft_lm_head_32k_f16_kernel(
    const half* __restrict__ x_f16,
    const int8_t* __restrict__ draft_w_i8,
    const half* __restrict__ draft_scales_f16,
    half* __restrict__ out_logits_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t draft_vocab_n)
{
    alignas(16) __shared__ int32_t sh_xq[ROW_TILE][MAX_K / 4];
    __shared__ float sh_xs[ROW_TILE][MAX_K / 128];

    es_internal::es_pdl_wait();

    const int r_base = (int)blockIdx.y * ROW_TILE;
    const int r_cnt = ((rows - r_base) < ROW_TILE) ? (rows - r_base) : ROW_TILE;
    if (r_cnt > 0) {
        const int warp = (int)(threadIdx.x >> 5);
        const int lane = (int)(threadIdx.x & 31);
        const int num_groups = k_dim >> 7;

        for (int r = 0; r < r_cnt; ++r) {
            const half* x_row = x_f16 + (size_t)(r_base + r) * (size_t)k_dim;
            for (int g = warp; g < num_groups; g += 8) {
                const uint2 raw = reinterpret_cast<const uint2*>(x_row + g * 128)[lane];
                const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
                const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
                const float2 lo = __half22float2(h0);
                const float2 hi = __half22float2(h1);
                float mx = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                }
                const float xs = mx * (1.0f / 127.0f);
                const float inv_xs = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
                auto q8 = [&](float v) -> uint32_t {
                    int q = __float2int_rn(v * inv_xs);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    return (uint32_t)(q & 0xFF);
                };
                sh_xq[r][g * 32 + lane] =
                    (int32_t)(q8(lo.x) | (q8(lo.y) << 8) | (q8(hi.x) << 16) | (q8(hi.y) << 24));
                if (lane == 0) {
                    sh_xs[r][g] = xs;
                }
            }
        }
        __syncthreads();

        const int sub = lane >> 3;
        const int pos = lane & 7;
        const int32_t total_warps = (int32_t)gridDim.x * 8;
        for (int32_t d = (int32_t)blockIdx.x * 8 + warp; d < draft_vocab_n; d += total_warps) {
            const int8_t* w_row = draft_w_i8 + (size_t)d * (size_t)k_dim;
            const half* s_row = draft_scales_f16 + (size_t)d * (size_t)num_groups;
            float acc[ROW_TILE];
            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                acc[r] = 0.0f;
            }

            for (int g_base = 0; g_base < num_groups; g_base += 4) {
                const int g = g_base + sub;
                int4 wv = {0, 0, 0, 0};
                float ws = 0.0f;
                if (g < num_groups) {
                    wv = reinterpret_cast<const int4*>(w_row + (size_t)g * 128)[pos];
                    ws = __half2float(s_row[g]);
                }
                #pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    if (r >= r_cnt) break;
                    int32_t dp = 0;
                    if (g < num_groups) {
                        const int4 xv = reinterpret_cast<const int4*>(&sh_xq[r][g * 32])[pos];
                        dp = __dp4a(wv.x, xv.x, dp);
                        dp = __dp4a(wv.y, xv.y, dp);
                        dp = __dp4a(wv.z, xv.z, dp);
                        dp = __dp4a(wv.w, xv.w, dp);
                    }
                    dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                    dp += __shfl_xor_sync(0xffffffffu, dp, 2);
                    dp += __shfl_xor_sync(0xffffffffu, dp, 4);
                    if (pos == 0 && g < num_groups) {
                        acc[r] = fmaf((float)dp, ws * sh_xs[r][g], acc[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                if (r >= r_cnt) break;
                acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 8);
                acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 16);
                if (lane == 0) {
                    out_logits_f16[(size_t)(r_base + r) * (size_t)draft_vocab_n + (size_t)d] =
                        __float2half_rn(acc[r]);
                }
            }
        }
    }

    es_internal::es_pdl_trigger();
}

}  // namespace

// ============================================================================
// Extern "C" Launch Entry Points
// ============================================================================

extern "C" int es_dflash2_select_chain_bf16(
    const float* logits_f32,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    es_stream_t stream)
{
    if (logits_f32 == nullptr || root_tokens == nullptr || out_tokens == nullptr ||
        bsz <= 0 || block_size < 2 || vocab_size <= 0 ||
        top_k <= 0 || top_k > kDFlash2MaxTopK) {
        return (int)cudaErrorInvalidValue;
    }

    const int n_draft = block_size - 1;
    const size_t need_bytes =
        (size_t)bsz * (size_t)n_draft * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK);
    DFlash2ChunkTopK* scratch = get_dflash2_select_scratch(need_bytes);
    if (scratch == nullptr) {
        return (int)cudaErrorMemoryAllocation;
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid1(kDFlash2SelectChunks, n_draft, bsz);
    dflash2_select_chain_stage1_kernel<float><<<grid1, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        logits_f32, scratch, bsz, block_size, vocab_size, top_k, 1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }

    const dim3 grid2(bsz);
    dflash2_select_chain_stage2_kernel<<<grid2, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        scratch,
        reinterpret_cast<const __nv_bfloat16*>(proj_hidden),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb),
        reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        root_tokens, nullptr, out_tokens, out_probs, out_sum_sq,
        bsz, block_size, vocab_size, vocab_size, selector_rank, top_k);
    return (int)cudaGetLastError();
}

extern "C" int es_dflash2_select_chain_f16_mapped(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    const int32_t* vocab_map,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream)
{
    if (logits_f16 == nullptr || root_tokens == nullptr || out_tokens == nullptr ||
        bsz <= 0 || block_size < 2 || short_vocab_size <= 0 ||
        full_vocab_size < short_vocab_size ||
        top_k <= 0 || top_k > kDFlash2MaxTopK) {
        return (int)cudaErrorInvalidValue;
    }

    const int n_draft = block_size - 1;
    DFlash2ChunkTopK* scratch = reinterpret_cast<DFlash2ChunkTopK*>(scratch_buf);
    if (scratch == nullptr) {
        const size_t need_bytes =
            (size_t)bsz * (size_t)n_draft * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK);
        scratch = get_dflash2_select_scratch(need_bytes);
        if (scratch == nullptr) {
            return (int)cudaErrorMemoryAllocation;
        }
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid1(kDFlash2SelectChunks, n_draft, bsz);
    dflash2_select_chain_stage1_kernel<half><<<grid1, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(logits_f16), scratch,
        bsz, block_size, short_vocab_size, top_k, has_root_row ? 1 : 0);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }

    const dim3 grid2(bsz);
    dflash2_select_chain_stage2_kernel<<<grid2, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        scratch,
        reinterpret_cast<const __nv_bfloat16*>(proj_hidden),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb),
        reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        root_tokens, vocab_map, out_tokens, out_probs, out_sum_sq,
        bsz, block_size, short_vocab_size, full_vocab_size, selector_rank, top_k);
    return (int)cudaGetLastError();
}

extern "C" int es_dflash2_select_chain_f16(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    const int32_t* root_tokens,
    int32_t* out_tokens,
    float* out_probs,
    float* out_sum_sq,
    int bsz,
    int block_size,
    int vocab_size,
    int selector_rank,
    int top_k,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream)
{
    return es_dflash2_select_chain_f16_mapped(
        logits_f16, proj_hidden, pred_cb, succ_cb,
        root_tokens, nullptr, out_tokens, out_probs, out_sum_sq,
        bsz, block_size, vocab_size, vocab_size, selector_rank, top_k,
        has_root_row, scratch_buf, stream);
}

extern "C" es_status_t es_dflash2_draft_lm_head_32k_f16(
    const void* x_f16,
    const int8_t* draft_w_i8,
    const void* draft_scales_f16,
    void* out_logits_f16,
    int32_t rows,
    int32_t k_dim,
    int32_t draft_vocab_n,
    es_stream_t stream)
{
    if (!x_f16 || !draft_w_i8 || !draft_scales_f16 || !out_logits_f16 ||
        rows <= 0 || k_dim <= 0 || (k_dim & 127) != 0 || k_dim > kDraft32kMaxK ||
        draft_vocab_n <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t grid_x = (draft_vocab_n + 7) >> 3;
    if (grid_x > 1024) grid_x = 1024;
    if (grid_x < 1) grid_x = 1;
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    cudaError_t err;
    if (rows >= 5 && k_dim <= kDraft32kMaxK8) {
        const int32_t grid_y = (rows + kDraft32kRowTile8 - 1) / kDraft32kRowTile8;
        err = es_internal::launch_kernel_pdl(
            dflash2_draft_lm_head_32k_f16_kernel<kDraft32kRowTile8, kDraft32kMaxK8>,
            dim3((unsigned)grid_x, (unsigned)grid_y, 1),
            dim3(256, 1, 1),
            0,
            cu_stream,
            reinterpret_cast<const half*>(x_f16),
            draft_w_i8,
            reinterpret_cast<const half*>(draft_scales_f16),
            reinterpret_cast<half*>(out_logits_f16),
            rows, k_dim, draft_vocab_n);
    } else {
        const int32_t grid_y = (rows + kDraft32kRowTile4 - 1) / kDraft32kRowTile4;
        err = es_internal::launch_kernel_pdl(
            dflash2_draft_lm_head_32k_f16_kernel<kDraft32kRowTile4, kDraft32kMaxK>,
            dim3((unsigned)grid_x, (unsigned)grid_y, 1),
            dim3(256, 1, 1),
            0,
            cu_stream,
            reinterpret_cast<const half*>(x_f16),
            draft_w_i8,
            reinterpret_cast<const half*>(draft_scales_f16),
            reinterpret_cast<half*>(out_logits_f16),
            rows, k_dim, draft_vocab_n);
    }
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" int es_dflash2_select_tree_bf16(
    const float* logits_f32,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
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
    es_stream_t stream)
{
    if (logits_f32 == nullptr || out_tokens == nullptr || out_parents == nullptr ||
        block_size < 2 || block_size > kDFlash2MaxTreeBlock ||
        vocab_size <= 0 || top_k <= 0 || top_k > kDFlash2MaxTopK ||
        max_nodes <= 0 || max_nodes > kDFlash2MaxTreeNodes ||
        branch_factor <= 0) {
        return (int)cudaErrorInvalidValue;
    }

    const int n_draft = block_size - 1;
    const size_t need_bytes =
        (size_t)n_draft * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK);
    DFlash2ChunkTopK* scratch = get_dflash2_select_scratch(need_bytes);
    if (scratch == nullptr) {
        return (int)cudaErrorMemoryAllocation;
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid1(kDFlash2SelectChunks, n_draft, 1);
    dflash2_select_chain_stage1_kernel<float><<<grid1, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        logits_f32, scratch, 1, block_size, vocab_size, top_k, 1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }

    const dim3 grid2(1);
    dflash2_select_tree_stage2_kernel<<<grid2, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        scratch,
        reinterpret_cast<const __nv_bfloat16*>(proj_hidden),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb),
        reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        root_token, nullptr, out_tokens, out_parents, out_scores, out_count,
        block_size, vocab_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor);
    return (int)cudaGetLastError();
}

extern "C" int es_dflash2_select_tree_f16_mapped(
    const void* logits_f16,
    const void* proj_hidden,
    const void* pred_cb,
    const void* succ_cb,
    int32_t root_token,
    const int32_t* vocab_map,
    int32_t* out_tokens,
    int32_t* out_parents,
    float* out_scores,
    int* out_count,
    int block_size,
    int short_vocab_size,
    int full_vocab_size,
    int selector_rank,
    int top_k,
    int max_nodes,
    int branch_factor,
    int has_root_row,
    void* scratch_buf,
    es_stream_t stream)
{
    if (logits_f16 == nullptr || out_tokens == nullptr || out_parents == nullptr ||
        block_size < 2 || block_size > kDFlash2MaxTreeBlock ||
        short_vocab_size <= 0 || full_vocab_size < short_vocab_size ||
        top_k <= 0 || top_k > kDFlash2MaxTopK ||
        max_nodes <= 0 || max_nodes > kDFlash2MaxTreeNodes ||
        branch_factor <= 0) {
        return (int)cudaErrorInvalidValue;
    }

    const int n_draft = block_size - 1;
    DFlash2ChunkTopK* scratch = reinterpret_cast<DFlash2ChunkTopK*>(scratch_buf);
    if (scratch == nullptr) {
        const size_t need_bytes =
            (size_t)n_draft * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK);
        scratch = get_dflash2_select_scratch(need_bytes);
        if (scratch == nullptr) {
            return (int)cudaErrorMemoryAllocation;
        }
    }

    const dim3 block(kDFlash2BlockThreads);
    const dim3 grid1(kDFlash2SelectChunks, n_draft, 1);
    dflash2_select_chain_stage1_kernel<half><<<grid1, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const half*>(logits_f16), scratch,
        1, block_size, short_vocab_size, top_k, has_root_row ? 1 : 0);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }

    const dim3 grid2(1);
    dflash2_select_tree_stage2_kernel<<<grid2, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        scratch,
        reinterpret_cast<const __nv_bfloat16*>(proj_hidden),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb),
        reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        root_token, vocab_map, out_tokens, out_parents, out_scores, out_count,
        block_size, short_vocab_size, full_vocab_size, selector_rank, top_k, max_nodes, branch_factor);
    return (int)cudaGetLastError();
}
