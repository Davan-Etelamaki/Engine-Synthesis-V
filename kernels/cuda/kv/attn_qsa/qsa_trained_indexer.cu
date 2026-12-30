#include "es_kernels/kv_cache.h"
#include "kv/index_photon/kv_cert_screen_internal.cuh"
#include "kv/index_photon/kv_hot_cache_internal.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int QSA_IDX_MAX_TOPK = 512;
constexpr int QSA_IDX_SORT_N = 1024;
constexpr int QSA_IDX_BLOCK_THREADS = 512;
constexpr int QSA_IDX_SH_Q_CAP = 2048;
constexpr int QSA_IDX_CERT_MIN_BLOCKS = 1024;
constexpr int QSA_IDX_CERT_MAX_HEADS = 8;

// Multi-CTA certified INT8 (132 B/key) pre-screen for head_dim == 128.
// Marks out_active[b] = 0.0f only when EVERY head's certified upper bound <= 0.0,
// guaranteeing ReLU(dot) == 0.0 with zero false drops.
// Stages q and per-thread 132 B CertInt8Key128 records in shared memory (STACK:0 LOCAL:0).
__global__ __launch_bounds__(128) void qsa_indexer_cert_screen_128_kernel(
    float* __restrict__ out_active,
    const half* __restrict__ q_idx,
    const half* __restrict__ k_blocks,
    int num_blocks,
    int n_heads)
{
    __shared__ float sh_q[QSA_IDX_CERT_MAX_HEADS * es_kv_cert::kCertDim];
    __shared__ es_kv_cert::CertInt8Key128 sh_rec[128];
    __shared__ int sh_q_nonfinite;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        sh_q_nonfinite = 0;
    }
    __syncthreads();

    const int q_elems = n_heads * es_kv_cert::kCertDim;
    bool local_nonfinite = false;
    for (int i = tid; i < q_elems; i += 128) {
        const float qv = __half2float(q_idx[i]);
        sh_q[i] = qv;
        if (!isfinite(qv)) {
            local_nonfinite = true;
        }
    }
    if (local_nonfinite) {
        atomicExch(&sh_q_nonfinite, 1);
    }
    __syncthreads();

    const int b = static_cast<int>(blockIdx.x) * 128 + tid;
    if (b >= num_blocks) return;

    // Preserve NaN/Inf query behavior: never prune blocks when q is non-finite.
    if (sh_q_nonfinite != 0) {
        out_active[b] = 1.0f;
        return;
    }

    bool any_pos = false;
    es_kv_cert::CertInt8Key128* rec = &sh_rec[tid];
    for (int h = 0; h < n_heads; ++h) {
        const float* q_ptr = sh_q + h * es_kv_cert::kCertDim;
        const half* k_ptr = k_blocks + (static_cast<int64_t>(b) * n_heads + h) * es_kv_cert::kCertDim;
        es_kv_cert::cert_int8_encode_128(k_ptr, rec);
        double lo = 0.0, hi = 0.0;
        es_kv_cert::cert_int8_score_bounds_128(q_ptr, rec, &lo, &hi);
        if (hi > 0.0 || !isfinite(hi)) {
            any_pos = true;
            break;
        }
    }
    out_active[b] = any_pos ? 1.0f : 0.0f;
}

__global__ void qsa_indexer_compress_4tok_f16_kernel(
    half* __restrict__ dst_blocks,
    const half* __restrict__ src_keys,
    int num_blocks,
    int src_rows,
    int n_heads,
    int head_dim,
    int compress_ratio)
{
    if (compress_ratio <= 0) return;
    int64_t token_stride = (int64_t)n_heads * head_dim;
    int64_t total = (int64_t)num_blocks * token_stride;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float inv_cr = 1.0f / (float)compress_ratio;

    for (int64_t i = idx; i < total; i += stride) {
        if (src_rows <= 0) {
            dst_blocks[i] = __float2half_rn(0.0f);
            continue;
        }
        int64_t b = i / token_stride;
        int64_t rem = i - b * token_stride;
        int64_t src_tok_base = b * (int64_t)compress_ratio;
        if (src_tok_base >= (int64_t)src_rows) {
            dst_blocks[i] = __float2half_rn(0.0f);
            continue;
        }
        int64_t avail_rows = (int64_t)src_rows - src_tok_base;
        int t_lim = (avail_rows < (int64_t)compress_ratio) ? (int)avail_rows : compress_ratio;
        int64_t base = src_tok_base * token_stride + rem;
        float acc = 0.0f;
        for (int t = 0; t < t_lim; ++t) {
            acc += __half2float(src_keys[base + (int64_t)t * token_stride]);
        }
        float scale = (t_lim == compress_ratio) ? inv_cr : (1.0f / (float)t_lim);
        dst_blocks[i] = __float2half_rn(acc * scale);
    }
}

__device__ __forceinline__ float qsa_idx_sanitize_score(float s) {
    return isnan(s) ? -INFINITY : s;
}

__device__ __forceinline__ bool qsa_idx_better(float sa, int ia, float sb, int ib) {
    sa = qsa_idx_sanitize_score(sa);
    sb = qsa_idx_sanitize_score(sb);
    if (sa != sb) return sa > sb;
    return ia < ib;
}

__device__ __forceinline__ void qsa_bitonic_sort_1024(
    float* sh_scores,
    int* sh_ids,
    int tid)
{
    for (int k = 2; k <= QSA_IDX_SORT_N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int low_mask = j - 1;
            int i = ((tid & ~low_mask) << 1) | (tid & low_mask);
            int ixj = i | j;
            bool want_i_better = ((i & k) == 0);
            float si = sh_scores[i];
            int idi = sh_ids[i];
            float sj = sh_scores[ixj];
            int idj = sh_ids[ixj];
            bool i_is_better = qsa_idx_better(si, idi, sj, idj);
            if (want_i_better ? !i_is_better : i_is_better) {
                sh_scores[i] = sj;
                sh_ids[i] = idj;
                sh_scores[ixj] = si;
                sh_ids[ixj] = idi;
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(QSA_IDX_BLOCK_THREADS) void qsa_indexer_score_topk_f16_kernel(
    int* __restrict__ out_block_ids,
    float* __restrict__ out_scores,
    int* __restrict__ hot_page_recency,
    const float* __restrict__ cert_active,
    const half* __restrict__ q_idx,
    const half* __restrict__ k_blocks,
    const half* __restrict__ head_weights,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    int page_blocks,
    int token_pos)
{
    __shared__ float sh_scores[QSA_IDX_SORT_N];
    __shared__ int sh_ids[QSA_IDX_SORT_N];
    __shared__ float sh_q[QSA_IDX_SH_Q_CAP];

    int tid = (int)threadIdx.x;
    int q_elems = n_heads * head_dim;
    bool use_sh_q = (q_elems <= QSA_IDX_SH_Q_CAP);
    if (use_sh_q) {
        for (int idx = tid; idx < q_elems; idx += QSA_IDX_BLOCK_THREADS) {
            sh_q[idx] = __half2float(q_idx[idx]);
        }
    }

    sh_scores[tid] = -INFINITY;
    sh_ids[tid] = INT_MAX;
    sh_scores[QSA_IDX_MAX_TOPK + tid] = -INFINITY;
    sh_ids[QSA_IDX_MAX_TOPK + tid] = INT_MAX;
    __syncthreads();

    for (int base = 0; base < num_blocks; base += QSA_IDX_MAX_TOPK) {
        int b = base + tid;
        float score = -INFINITY;
        int bid = INT_MAX;
        if (b < num_blocks) {
            float acc = 0.0f;
            const bool active = (cert_active == nullptr) ||
                                (*reinterpret_cast<const volatile float*>(cert_active + b) != 0.0f);
            if (active) {
                for (int h = 0; h < n_heads; ++h) {
                    float dot = 0.0f;
                    const half* k_ptr = k_blocks + ((int64_t)b * n_heads + h) * head_dim;
                    if (use_sh_q) {
                        const float* q_ptr = sh_q + h * head_dim;
                        for (int d = 0; d < head_dim; ++d) {
                            dot += q_ptr[d] * __half2float(k_ptr[d]);
                        }
                    } else {
                        const half* q_ptr = q_idx + (int64_t)h * head_dim;
                        for (int d = 0; d < head_dim; ++d) {
                            dot += __half2float(q_ptr[d]) * __half2float(k_ptr[d]);
                        }
                    }
                    float relu_dot = fmaxf(0.0f, dot);
                    float w = (head_weights != nullptr) ? __half2float(head_weights[h]) : 1.0f;
                    acc += w * relu_dot;
                }
            }
            score = qsa_idx_sanitize_score(acc);
            bid = b;
        }
        sh_scores[QSA_IDX_MAX_TOPK + tid] = score;
        sh_ids[QSA_IDX_MAX_TOPK + tid] = bid;
        __syncthreads();

        qsa_bitonic_sort_1024(sh_scores, sh_ids, tid);
    }

    int k_out = (top_k < num_blocks) ? top_k : num_blocks;
    if (tid < k_out) {
        int chosen = sh_ids[tid];
        out_block_ids[tid] = chosen;
        if (out_scores != nullptr) {
            out_scores[tid] = sh_scores[tid];
        }
        const int32_t num_pages = (page_blocks > 0 && num_blocks > 0)
            ? static_cast<int32_t>((static_cast<int64_t>(num_blocks) + page_blocks - 1) / page_blocks)
            : 0;
        es_kv_hot::mark_hot_page_recency(hot_page_recency, num_pages, chosen, page_blocks, token_pos);
    }
}

} // namespace

namespace es_internal {

cudaError_t launch_qsa_indexer_compress_4tok_f16(
    cudaStream_t stream,
    half* dst_blocks,
    const half* src_keys,
    int num_blocks,
    int src_rows,
    int n_heads,
    int head_dim,
    int compress_ratio)
{
    if (!dst_blocks || (src_rows > 0 && !src_keys) || num_blocks <= 0 ||
        n_heads <= 0 || head_dim <= 0 || compress_ratio <= 0) {
        return cudaErrorInvalidValue;
    }
    int64_t total = (int64_t)num_blocks * n_heads * head_dim;
    int threads = 256;
    int64_t blocks64 = (total + threads - 1) / threads;
    int blocks = (blocks64 > 65535) ? 65535 : (int)blocks64;
    qsa_indexer_compress_4tok_f16_kernel<<<blocks, threads, 0, stream>>>(
        dst_blocks,
        src_keys,
        num_blocks,
        src_rows,
        n_heads,
        head_dim,
        compress_ratio);
    return cudaGetLastError();
}

} // namespace es_internal

extern "C" int es_qsa_indexer_compress_4tok_f16(
    void* dst_blocks_f16,
    const void* src_keys_f16,
    int num_tokens,
    int n_heads,
    int head_dim,
    int compress_ratio,
    es_stream_t stream)
{
    if (!dst_blocks_f16 || !src_keys_f16 || num_tokens < 0 || n_heads <= 0 || head_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    int cr = (compress_ratio > 0) ? compress_ratio : 4;
    int num_blocks = num_tokens / cr;
    if (num_blocks <= 0) {
        return ES_OK;
    }

    cudaError_t err = es_internal::launch_qsa_indexer_compress_4tok_f16(
        (cudaStream_t)stream,
        reinterpret_cast<half*>(dst_blocks_f16),
        reinterpret_cast<const half*>(src_keys_f16),
        num_blocks,
        num_tokens,
        n_heads,
        head_dim,
        cr);

    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" int es_qsa_indexer_score_topk_f16(
    int* out_block_ids,
    float* out_scores,
    int* hot_page_recency,
    const void* q_idx_f16,
    const void* k_blocks_f16,
    const void* head_weights_f16,
    int num_blocks,
    int n_heads,
    int head_dim,
    int top_k,
    int page_blocks,
    int token_pos,
    es_stream_t stream)
{
    if (!out_block_ids || !q_idx_f16 || !k_blocks_f16 ||
        num_blocks < 0 || n_heads <= 0 || head_dim <= 0 ||
        top_k <= 0 || top_k > QSA_IDX_MAX_TOPK) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_blocks == 0) {
        return ES_OK;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const float* cert_active = nullptr;
    if (num_blocks >= QSA_IDX_CERT_MIN_BLOCKS &&
        head_dim == es_kv_cert::kCertDim &&
        n_heads <= QSA_IDX_CERT_MAX_HEADS) {
        float* scratch = es_kv_cert::acquire_spec_splitk_scratch(
            static_cast<size_t>(num_blocks), cu_stream);
        if (scratch != nullptr) {
            const int scr_blocks = (num_blocks + 127) / 128;
            qsa_indexer_cert_screen_128_kernel<<<scr_blocks, 128, 0, cu_stream>>>(
                scratch,
                reinterpret_cast<const half*>(q_idx_f16),
                reinterpret_cast<const half*>(k_blocks_f16),
                num_blocks,
                n_heads);
            if (cudaGetLastError() != cudaSuccess) {
                return ES_ERR_CUDA;
            }
            cert_active = scratch;
        }
    }

    qsa_indexer_score_topk_f16_kernel<<<1, QSA_IDX_BLOCK_THREADS, 0, cu_stream>>>(
        out_block_ids,
        out_scores,
        hot_page_recency,
        cert_active,
        reinterpret_cast<const half*>(q_idx_f16),
        reinterpret_cast<const half*>(k_blocks_f16),
        reinterpret_cast<const half*>(head_weights_f16),
        num_blocks,
        n_heads,
        head_dim,
        top_k,
        page_blocks,
        token_pos);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

namespace {

__global__ void kv_hot_cache_step_kernel(
    uint32_t* hot_tags,
    uint32_t* dirty_bm,
    uint32_t* promote_bm,
    int32_t* promote_count,
    int32_t* promote_slots,
    uint32_t* promote_blocks,
    const uint4* src_rows_u4,
    uint4* dst_host_rows_u4,
    int32_t* out_slots,
    int32_t* out_promoted,
    const uint32_t* req_blocks,
    int32_t n_reqs,
    int32_t num_sets,
    int32_t pin_blocks,
    int32_t dirty_bm_words,
    int32_t promote_bm_words,
    int32_t max_q,
    uint32_t vec4_per_row,
    uint32_t admit_mode)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = 0; i < n_reqs; ++i) {
        const uint32_t pb = req_blocks[i];
        int32_t slot = -1;
        bool promoted = false;
        if (tid == 0) {
            slot = es_kv_hot::probe_hot_tag_4way(hot_tags, num_sets, pin_blocks, pb);
            if (slot < 0) {
                slot = es_kv_hot::admit_hot_slot_4way(
                    hot_tags, dirty_bm, dirty_bm_words, num_sets, pin_blocks, pb, admit_mode);
            }
            if (slot >= 0 && promote_bm && promote_count && promote_slots && promote_blocks && max_q > 0) {
                promoted = es_kv_hot::promote_enqueue_checked(
                    promote_bm, promote_bm_words, promote_count, promote_slots, promote_blocks,
                    max_q, slot, pb);
            }
            if (out_slots) out_slots[i] = slot;
            if (out_promoted) out_promoted[i] = promoted ? 1 : 0;
        }
        __syncthreads();
        if (src_rows_u4 && dst_host_rows_u4 && vec4_per_row > 0u &&
            (admit_mode & es_kv_hot::kAdmitWritebackDmaFlag) != 0u) {
            const int32_t wb_slot = out_slots ? out_slots[i] : -1;
            if (wb_slot >= 0) {
                es_kv_hot::writeback_dma_flush_slot(
                    dst_host_rows_u4 + static_cast<size_t>(wb_slot) * vec4_per_row,
                    src_rows_u4 + static_cast<size_t>(wb_slot) * vec4_per_row,
                    vec4_per_row,
                    dirty_bm,
                    dirty_bm_words,
                    wb_slot,
                    tid,
                    static_cast<int32_t>(blockDim.x));
            }
        }
        __syncthreads();
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ __launch_bounds__(64, 20) void kv_nvfp4_pack_row128_kernel(
#else
__global__ void kv_nvfp4_pack_row128_kernel(
#endif
    const float* __restrict__ src_f32,
    void* __restrict__ dst_packed,
    float* __restrict__ dst_decoded_f32,
    int32_t n_rows,
    int32_t scaled_mode)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    if (row >= n_rows) return;
    const float* src = src_f32 + static_cast<size_t>(row) * es_kv_cert::kCertDim;
    float* dec = dst_decoded_f32 ? (dst_decoded_f32 + static_cast<size_t>(row) * es_kv_cert::kCertDim) : nullptr;
    if (scaled_mode != 0) {
        auto* rec = static_cast<es_kv_cert::Nvfp4ScaledRow128*>(dst_packed) + row;
        es_kv_cert::nvfp4_scaled_encode_128(src, rec);
        if (dec) es_kv_cert::nvfp4_scaled_decode_128(rec, dec);
    } else {
        auto* rec = static_cast<es_kv_cert::Nvfp4Key128*>(dst_packed) + row;
        es_kv_cert::nvfp4_key_encode_128(src, rec);
        if (dec) es_kv_cert::nvfp4_key_decode_128(rec, dec);
    }
}

__global__ __launch_bounds__(128) void kv_spec_splitk_attn_128_pass1_kernel(
    const float* __restrict__ q_f32,
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int32_t* __restrict__ out_v_skipped,
    int32_t n_blocks,
    int32_t block_tokens,
    int32_t k_splits,
    float sm_scale,
    int32_t enable_v_skip)
{
    // Per-row FP32 V staging tile (reuses v_smem_stride_bf16 = 146 floats/row;
    // each thread d writes and reads its own lane v_row * v_stride + d, with no
    // transposed 2D warp load in this kernel).
    constexpr int32_t kVTileRows = 8;
    __shared__ float sh_q[es_kv_cert::kCertDim];
    __shared__ float sh_dot[128];
    __shared__ float sh_v_stage[kVTileRows * (es_kv_cert::kCertDim + es_kv_cert::kVPadTransposedBf16)];
    __shared__ float sh_score;

    const int32_t sp = static_cast<int32_t>(blockIdx.x);
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    const int32_t v_stride = es_kv_cert::v_smem_stride_bf16(es_kv_cert::kCertDim);
    sh_q[d] = q_f32[d] * sm_scale;
    __syncthreads();

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_i = 0.0f;
    int32_t skipped_local = 0;

    for (int32_t b = 0; b < n_blocks; ++b) {
        if (!es_kv_cert::spec_splitk_owns_block(b, sp, k_splits)) continue;
        for (int32_t t = 0; t < block_tokens; ++t) {
            const size_t tok = static_cast<size_t>(b) * block_tokens + t;
            const size_t off = tok * es_kv_cert::kCertDim + d;
            const int32_t v_row = t & (kVTileRows - 1);
            const int32_t v_idx = v_row * v_stride + d;
            sh_dot[d] = sh_q[d] * k_f32[off];
            __syncthreads();
            for (int32_t s = 64; s > 0; s >>= 1) {
                if (d < s) sh_dot[d] += sh_dot[d + s];
                __syncthreads();
            }
            if (d == 0) sh_score = sh_dot[0];
            __syncthreads();
            const float score = sh_score;
            const float diff = (m_i > -1e29f) ? (score - m_i) : 0.0f;
            if (enable_v_skip != 0 && m_i > -1e29f && es_kv_cert::should_skip_v_load(diff)) {
                if (d == 0) ++skipped_local;
                continue;
            }
            sh_v_stage[v_idx] = v_f32[off];
            __syncthreads();
            float alpha = 1.0f;
            float p = 0.0f;
            float m_new = m_i;
            if (score > m_i) {
                m_new = score;
                alpha = (m_i > -1e29f) ? expf(m_i - score) : 0.0f;
                p = 1.0f;
            } else {
                p = expf(score - m_i);
            }
            l_i = fmaf(l_i, alpha, p);
            o_i = fmaf(o_i, alpha, p * sh_v_stage[v_idx]);
            m_i = m_new;
            __syncthreads();
        }
    }
    partial_o[static_cast<size_t>(sp) * es_kv_cert::kCertDim + d] = (l_i > 0.0f) ? (o_i / l_i) : 0.0f;
    if (d == 0) {
        partial_ml[static_cast<size_t>(sp) * 2] = m_i;
        partial_ml[static_cast<size_t>(sp) * 2 + 1] = l_i;
        if (out_v_skipped && skipped_local > 0) {
            atomicAdd(out_v_skipped, skipped_local);
        }
    }
}

__global__ __launch_bounds__(128) void kv_spec_splitk_attn_128_combine_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    float* __restrict__ out_f32,
    int32_t k_splits)
{
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    float m_max = -1e30f;
    for (int32_t sp = 0; sp < k_splits; ++sp) {
        if (partial_ml[sp * 2 + 1] > 0.0f) {
            m_max = fmaxf(m_max, partial_ml[sp * 2]);
        }
    }
    float num = 0.0f;
    float den = 0.0f;
    for (int32_t sp = 0; sp < k_splits; ++sp) {
        const float l_sp = partial_ml[sp * 2 + 1];
        if (l_sp <= 0.0f) continue;
        const float w = l_sp * expf(partial_ml[sp * 2] - m_max);
        num = fmaf(w, partial_o[static_cast<size_t>(sp) * es_kv_cert::kCertDim + d], num);
        den += w;
    }
    out_f32[d] = (den > 0.0f) ? (num / den) : 0.0f;
}

}  // namespace

extern "C" es_status_t es_kv_hot_cache_step_u32(
    uint32_t* hot_tags,
    uint32_t* dirty_bm,
    uint32_t* promote_bm,
    int32_t* promote_count,
    int32_t* promote_slots,
    uint32_t* promote_blocks,
    const uint32_t* src_rows_u4,
    uint32_t* dst_host_rows_u4,
    int32_t* out_slots,
    int32_t* out_promoted,
    const uint32_t* req_blocks,
    int32_t n_reqs,
    int32_t num_sets,
    int32_t pin_blocks,
    int32_t dirty_bm_words,
    int32_t promote_bm_words,
    int32_t max_q,
    uint32_t vec4_per_row,
    uint32_t admit_mode,
    es_stream_t stream)
{
    if (!hot_tags || !req_blocks || n_reqs <= 0 || num_sets <= 0 || pin_blocks < 0) {
        return ES_ERR_INVALID_ARG;
    }
    const uint32_t threads = (vec4_per_row > 0u && vec4_per_row <= 256u) ? 64u : 32u;
    kv_hot_cache_step_kernel<<<1, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        hot_tags, dirty_bm, promote_bm, promote_count, promote_slots, promote_blocks,
        reinterpret_cast<const uint4*>(src_rows_u4),
        reinterpret_cast<uint4*>(dst_host_rows_u4),
        out_slots, out_promoted, req_blocks, n_reqs, num_sets, pin_blocks,
        dirty_bm_words, promote_bm_words, max_q, vec4_per_row, admit_mode);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_kv_nvfp4_pack_row128(
    const float* src_f32,
    void* dst_packed,
    float* dst_decoded_f32,
    int32_t n_rows,
    int32_t scaled_mode,
    es_stream_t stream)
{
    if (!src_f32 || !dst_packed || n_rows <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t threads = 64;
    const int32_t grid = (n_rows + threads - 1) / threads;
    kv_nvfp4_pack_row128_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        src_f32, dst_packed, dst_decoded_f32, n_rows, scaled_mode);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_kv_spec_splitk_attn_128(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    float* out_f32,
    int32_t* out_v_skipped,
    int32_t n_blocks,
    int32_t block_tokens,
    int32_t k_splits,
    float sm_scale,
    int32_t enable_v_skip,
    es_stream_t stream)
{
    if (!q_f32 || !k_f32 || !v_f32 || !out_f32 || n_blocks <= 0 || block_tokens <= 0 ||
        !es_kv_cert::is_pow2_pos(k_splits) || k_splits > 1024) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t po_elems = static_cast<size_t>(k_splits) * es_kv_cert::kCertDim;
    const size_t ml_elems = static_cast<size_t>(k_splits) * 2u;
    float* scratch = es_kv_cert::acquire_spec_splitk_scratch(po_elems + ml_elems, cu_stream);
    if (!scratch) {
        return ES_ERR_CUDA;
    }
    float* partial_o = scratch;
    float* partial_ml = scratch + po_elems;
    if (out_v_skipped) {
        if (cudaMemsetAsync(out_v_skipped, 0, sizeof(int32_t), cu_stream) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    kv_spec_splitk_attn_128_pass1_kernel<<<k_splits, 128, 0, cu_stream>>>(
        q_f32, k_f32, v_f32, partial_o, partial_ml, out_v_skipped,
        n_blocks, block_tokens, k_splits, sm_scale, enable_v_skip);
    if (cudaGetLastError() != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    kv_spec_splitk_attn_128_combine_kernel<<<1, 128, 0, cu_stream>>>(
        partial_o, partial_ml, out_f32, k_splits);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

namespace {

// Single-dispatch 6-tier flash_decode (A1-#45):
// Each warp handles one tier with 0 barriers inside the token loop, then 1 final
// __syncthreads() merge barrier reduces the num_tiers online-softmax partials.
__global__ __launch_bounds__(192) void kv_flash_decode_6tier_kernel(
    const float* __restrict__ q_f32,
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    float* __restrict__ out_f32,
    int32_t seq_len,
    int32_t head_dim,
    int32_t num_tiers,
    float sm_scale)
{
    constexpr int32_t kMaxTiers = 6;
    constexpr int32_t kMaxHd = 128;
    __shared__ float sh_m[kMaxTiers];
    __shared__ float sh_l[kMaxTiers];
    __shared__ float sh_o[kMaxTiers * kMaxHd];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t tier = tid >> 5;
    const int32_t lane = tid & 31;

    if (tier < num_tiers) {
        const int32_t start = static_cast<int32_t>((static_cast<int64_t>(seq_len) * tier) / num_tiers);
        const int32_t end = static_cast<int32_t>((static_cast<int64_t>(seq_len) * (tier + 1)) / num_tiers);
        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        // 0 __syncthreads() inside the token loop (warp-shuffle dot product only).
        for (int32_t t = start; t < end; ++t) {
            const size_t base = static_cast<size_t>(t) * head_dim;
            float partial = 0.0f;
            for (int32_t d = lane; d < head_dim; d += 32) {
                partial = fmaf(q_f32[d] * sm_scale, k_f32[base + d], partial);
            }
            #pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) {
                partial += __shfl_xor_sync(0xFFFFFFFFu, partial, off);
            }
            float alpha = 1.0f;
            float p = 0.0f;
            float m_new = m_i;
            if (l_i == 0.0f) {
                m_new = partial;
                alpha = 0.0f;
                p = 1.0f;
            } else if (partial > m_i) {
                m_new = partial;
                alpha = expf(m_i - partial);
                p = 1.0f;
            } else {
                p = expf(partial - m_i);
            }
            l_i = fmaf(l_i, alpha, p);
            if (lane + 0 < head_dim) o0 = fmaf(o0, alpha, p * v_f32[base + lane + 0]);
            if (lane + 32 < head_dim) o1 = fmaf(o1, alpha, p * v_f32[base + lane + 32]);
            if (lane + 64 < head_dim) o2 = fmaf(o2, alpha, p * v_f32[base + lane + 64]);
            if (lane + 96 < head_dim) o3 = fmaf(o3, alpha, p * v_f32[base + lane + 96]);
            m_i = m_new;
        }
        if (lane == 0) {
            sh_m[tier] = m_i;
            sh_l[tier] = l_i;
        }
        if (lane + 0 < head_dim) sh_o[tier * kMaxHd + lane + 0] = (l_i > 0.0f) ? (o0 / l_i) : 0.0f;
        if (lane + 32 < head_dim) sh_o[tier * kMaxHd + lane + 32] = (l_i > 0.0f) ? (o1 / l_i) : 0.0f;
        if (lane + 64 < head_dim) sh_o[tier * kMaxHd + lane + 64] = (l_i > 0.0f) ? (o2 / l_i) : 0.0f;
        if (lane + 96 < head_dim) sh_o[tier * kMaxHd + lane + 96] = (l_i > 0.0f) ? (o3 / l_i) : 0.0f;
    }

    // Single final merge barrier across all 6 tiers.
    __syncthreads();

    if (tid < head_dim) {
        float m_max = -INFINITY;
        for (int32_t k = 0; k < num_tiers; ++k) {
            if (sh_l[k] > 0.0f) m_max = fmaxf(m_max, sh_m[k]);
        }
        float num = 0.0f;
        float den = 0.0f;
        for (int32_t k = 0; k < num_tiers; ++k) {
            if (sh_l[k] <= 0.0f) continue;
            const float w = sh_l[k] * expf(sh_m[k] - m_max);
            num = fmaf(w, sh_o[k * kMaxHd + tid], num);
            den += w;
        }
        out_f32[tid] = (den > 0.0f) ? (num / den) : 0.0f;
    }
}

}  // namespace

extern "C" es_status_t es_kv_flash_decode_6tier_f32(
    const float* q_f32,
    const float* k_f32,
    const float* v_f32,
    float* out_f32,
    int32_t seq_len,
    int32_t head_dim,
    int32_t num_tiers,
    float sm_scale,
    es_stream_t stream)
{
    if (!q_f32 || !k_f32 || !v_f32 || !out_f32 ||
        seq_len <= 0 || head_dim <= 0 || head_dim > 128 ||
        num_tiers <= 0 || num_tiers > 6 || !isfinite(sm_scale)) {
        return ES_ERR_INVALID_ARG;
    }
    kv_flash_decode_6tier_kernel<<<1, 192, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        q_f32, k_f32, v_f32, out_f32, seq_len, head_dim, num_tiers, sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

namespace {

__global__ __launch_bounds__(128) void kv_wavefront_mask_f32_kernel(
    const float* __restrict__ seed_key,
    const float* __restrict__ block_keys,
    uint8_t* __restrict__ out_mask,
    int32_t num_blocks,
    int32_t key_dim,
    float coh_tau)
{
    const int32_t b = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (b >= num_blocks) return;
    const float* bk = block_keys + static_cast<size_t>(b) * key_dim;
    double dot = 0.0;
    double ns = 0.0;
    double nb = 0.0;
    bool valid = true;
    for (int32_t d = 0; d < key_dim; ++d) {
        const double sv = static_cast<double>(seed_key[d]);
        const double bv = static_cast<double>(bk[d]);
        if (!isfinite(sv) || !isfinite(bv)) {
            valid = false;
            break;
        }
        dot += sv * bv;
        ns += sv * sv;
        nb += bv * bv;
    }
    if (!valid || ns == 0.0 || nb == 0.0) {
        out_mask[b] = 0u;
        return;
    }
    const double sim = dot / (sqrt(ns) * sqrt(nb));
    out_mask[b] = (sim >= static_cast<double>(coh_tau)) ? 1u : 0u;
}

}  // namespace

extern "C" es_status_t es_kv_wavefront_mask_f32(
    const float* seed_key_f32,
    const float* block_keys_f32,
    uint8_t* out_mask,
    int32_t num_blocks,
    int32_t key_dim,
    float coh_tau,
    es_stream_t stream)
{
    if (!seed_key_f32 || !block_keys_f32 || !out_mask ||
        num_blocks <= 0 || key_dim <= 0 || !isfinite(coh_tau) ||
        coh_tau < -1.0f || coh_tau > 1.0f) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t threads = 128;
    const int32_t grid = (num_blocks + threads - 1) / threads;
    kv_wavefront_mask_f32_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        seed_key_f32, block_keys_f32, out_mask, num_blocks, key_dim, coh_tau);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
