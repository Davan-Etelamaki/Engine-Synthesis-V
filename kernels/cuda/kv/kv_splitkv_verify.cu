#include "common/es_pdl.cuh"
#include "es_kernels/kv_attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kMaxVerifyLen = 64;
static constexpr int kMaxHeadDim = 256;
static constexpr int kBkTile = 16;
static constexpr int kStage1Warps = 4;
static constexpr int kStage1Threads = kStage1Warps * 32;  // 128

// Stage 1: GQA-packed (G * L) Split-KV verify attention.
// Grid: (num_kv_heads, num_prefix_splits + 1, bsz)
// Split s in [0, num_prefix_splits): attends all G*L query rows to a slice of prefix K/V.
// Split s == num_prefix_splits: dedicated L x L draft-to-draft split with causal or tree bitmask.
__global__ void kv_gqa_splitkv_verify_stage1_kernel(
    const half* __restrict__ q,          // [bsz, L, num_q_heads, head_dim]
    const half* __restrict__ k_prefix,   // [bsz, prefix_len, num_kv_heads, head_dim]
    const half* __restrict__ v_prefix,   // [bsz, prefix_len, num_kv_heads, head_dim]
    const half* __restrict__ k_verify,   // [bsz, L, num_kv_heads, head_dim]
    const half* __restrict__ v_verify,   // [bsz, L, num_kv_heads, head_dim]
    const uint64_t* __restrict__ d_tree_mask,  // optional [bsz, L] bitmask
    float* __restrict__ d_split_out,     // [bsz, total_splits, L, num_q_heads, head_dim]
    float* __restrict__ d_split_lse,     // [bsz, total_splits, L, num_q_heads]
    int32_t verify_len,
    int32_t prefix_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_prefix_splits,
    float sm_scale)
{
    extern __shared__ half smem_kv[];
    half* s_k = smem_kv;                            // [kBkTile, head_dim]
    half* s_v = smem_kv + kBkTile * head_dim;       // [kBkTile, head_dim]

    const int kv_h = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int G = num_q_heads / num_kv_heads;
    const int total_rows = G * verify_len;
    const int total_splits = num_prefix_splits + 1;
    const bool is_verify_split = (split_idx == num_prefix_splits);

    // Determine KV token range [tok_start, tok_end) for this split.
    int tok_start = 0;
    int tok_end = 0;
    const half* k_src = nullptr;
    const half* v_src = nullptr;
    int kv_seq_stride = 0;

    if (is_verify_split) {
        tok_start = 0;
        tok_end = verify_len;
        k_src = k_verify + static_cast<size_t>(b) * verify_len * num_kv_heads * head_dim;
        v_src = v_verify + static_cast<size_t>(b) * verify_len * num_kv_heads * head_dim;
        kv_seq_stride = num_kv_heads * head_dim;
    } else {
        if (prefix_len > 0 && num_prefix_splits > 0) {
            int chunk = (prefix_len + num_prefix_splits - 1) / num_prefix_splits;
            tok_start = split_idx * chunk;
            tok_end = tok_start + chunk;
            if (tok_start > prefix_len) tok_start = prefix_len;
            if (tok_end > prefix_len) tok_end = prefix_len;
        }
        k_src = k_prefix + static_cast<size_t>(b) * prefix_len * num_kv_heads * head_dim;
        v_src = v_prefix + static_cast<size_t>(b) * prefix_len * num_kv_heads * head_dim;
        kv_seq_stride = num_kv_heads * head_dim;
    }

    const int num_k_toks = tok_end - tok_start;
    const int num_row_passes = (total_rows + kStage1Warps - 1) / kStage1Warps;

    const half* q_batch = q + static_cast<size_t>(b) * verify_len * num_q_heads * head_dim;
    float* out_base = d_split_out +
                      (static_cast<size_t>(b) * total_splits + split_idx) *
                          static_cast<size_t>(verify_len) * num_q_heads * head_dim;
    float* lse_base = d_split_lse +
                      (static_cast<size_t>(b) * total_splits + split_idx) *
                          static_cast<size_t>(verify_len) * num_q_heads;
    const bool vec8_kv_ok = ((head_dim & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(k_src) & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(v_src) & 15) == 0);
    const int head_dim_v8 = head_dim >> 3;

    es_internal::es_pdl_wait();

    // Empty prefix split: emit -INFINITY LSE and zero output immediately.
    if (num_k_toks <= 0) {
        for (int row = warp_id; row < total_rows; row += kStage1Warps) {
            const int g = row / verify_len;
            const int l = row - g * verify_len;
            const int qh = kv_h * G + g;
            float* o_ptr = out_base + (static_cast<size_t>(l) * num_q_heads + qh) * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                o_ptr[d] = 0.0f;
            }
            if (lane == 0) {
                lse_base[static_cast<size_t>(l) * num_q_heads + qh] = -INFINITY;
            }
        }
        es_internal::es_pdl_trigger();
        return;
    }

    // Iterate over packed G*L query rows in waves of kStage1Warps (4 rows per pass).
    // All 4 warps share the SMEM K/V tile cooperatively loaded once per tile.
    for (int pass = 0; pass < num_row_passes; ++pass) {
        const int row = pass * kStage1Warps + warp_id;
        const bool row_valid = (row < total_rows);

        int g = 0;
        int l = 0;
        int qh = 0;
        uint64_t mask_bits = ~0ULL;
        float q_reg[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float m_i = -INFINITY;
        float l_i = 0.0f;

        if (row_valid) {
            g = row / verify_len;
            l = row - g * verify_len;
            qh = kv_h * G + g;
            if (is_verify_split) {
                if (d_tree_mask) {
                    mask_bits = d_tree_mask[static_cast<size_t>(b) * verify_len + l];
                } else {
                    // Causal mask: bits 0..l inclusive.
                    mask_bits = (l == 63) ? ~0ULL : ((1ULL << (l + 1)) - 1ULL);
                }
            }
            const half* q_ptr = q_batch + (static_cast<size_t>(l) * num_q_heads + qh) * head_dim;
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                int d = lane + di * 32;
                if (d < head_dim) {
                    q_reg[di] = __half2float(q_ptr[d]);
                }
            }
        }

        // Sweep K/V tiles of size kBkTile.
        for (int t0 = 0; t0 < num_k_toks; t0 += kBkTile) {
            const int tile_len = ((num_k_toks - t0) < kBkTile) ? (num_k_toks - t0) : kBkTile;

            if (vec8_kv_ok) {
                const int total_v8 = tile_len * head_dim_v8;
                uint4* sk4 = reinterpret_cast<uint4*>(s_k);
                uint4* sv4 = reinterpret_cast<uint4*>(s_v);
                for (int idx = tid; idx < total_v8; idx += kStage1Threads) {
                    int k_loc = idx / head_dim_v8;
                    int d8 = idx - k_loc * head_dim_v8;
                    int k_tok = tok_start + t0 + k_loc;
                    size_t kv_off = static_cast<size_t>(k_tok) * kv_seq_stride +
                                    static_cast<size_t>(kv_h) * head_dim + (d8 << 3);
                    sk4[idx] = *reinterpret_cast<const uint4*>(k_src + kv_off);
                    sv4[idx] = *reinterpret_cast<const uint4*>(v_src + kv_off);
                }
            } else {
                const int total_elems = tile_len * head_dim;
                for (int idx = tid; idx < total_elems; idx += kStage1Threads) {
                    int k_loc = idx / head_dim;
                    int d = idx - k_loc * head_dim;
                    int k_tok = tok_start + t0 + k_loc;
                    size_t kv_off = static_cast<size_t>(k_tok) * kv_seq_stride +
                                    static_cast<size_t>(kv_h) * head_dim + d;
                    s_k[idx] = k_src[kv_off];
                    s_v[idx] = v_src[kv_off];
                }
            }
            __syncthreads();

            if (row_valid) {
                for (int k_loc = 0; k_loc < tile_len; ++k_loc) {
                    if (is_verify_split) {
                        int k_tok = t0 + k_loc;
                        if (((mask_bits >> k_tok) & 1ULL) == 0ULL) {
                            continue;
                        }
                    }

                    const half* k_row = s_k + k_loc * head_dim;
                    const half* v_row = s_v + k_loc * head_dim;

                    float dot = 0.0f;
                    #pragma unroll
                    for (int di = 0; di < 8; ++di) {
                        int d = lane + di * 32;
                        if (d < head_dim) {
                            dot = fmaf(q_reg[di], __half2float(k_row[d]), dot);
                        }
                    }
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, s);
                    }

                    float score = dot * sm_scale;
                    float m_new = fmaxf(m_i, score);
                    float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                    float p = expf(score - m_new);
                    l_i = l_i * alpha + p;
                    #pragma unroll
                    for (int di = 0; di < 8; ++di) {
                        int d = lane + di * 32;
                        if (d < head_dim) {
                            acc[di] = fmaf(p, __half2float(v_row[d]), acc[di] * alpha);
                        }
                    }
                    m_i = m_new;
                }
            }
            __syncthreads();
        }

        if (row_valid) {
            float* o_ptr = out_base + (static_cast<size_t>(l) * num_q_heads + qh) * head_dim;
            if (l_i > 0.0f) {
                float inv_l = 1.0f / l_i;
                #pragma unroll
                for (int di = 0; di < 8; ++di) {
                    int d = lane + di * 32;
                    if (d < head_dim) {
                        o_ptr[d] = acc[di] * inv_l;
                    }
                }
                if (lane == 0) {
                    lse_base[static_cast<size_t>(l) * num_q_heads + qh] = m_i + logf(l_i);
                }
            } else {
                #pragma unroll
                for (int di = 0; di < 8; ++di) {
                    int d = lane + di * 32;
                    if (d < head_dim) {
                        o_ptr[d] = 0.0f;
                    }
                }
                if (lane == 0) {
                    lse_base[static_cast<size_t>(l) * num_q_heads + qh] = -INFINITY;
                }
            }
        }
    }
    es_internal::es_pdl_trigger();
}

// Stage 2: Exact online-softmax LSE merge across all (S + 1) splits into FP16 output + FP32 LSE.
// Grid: (num_q_heads, verify_len, bsz), Block: (32)
__global__ void kv_gqa_splitkv_verify_merge_kernel(
    const float* __restrict__ d_split_out,  // [bsz, total_splits, L, num_q_heads, head_dim]
    const float* __restrict__ d_split_lse,  // [bsz, total_splits, L, num_q_heads]
    half* __restrict__ out,                 // [bsz, L, num_q_heads, head_dim]
    float* __restrict__ out_lse,            // optional [bsz, L, num_q_heads]
    int32_t verify_len,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t total_splits)
{
    const int qh = static_cast<int>(blockIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);

    const size_t split_lse_stride = static_cast<size_t>(verify_len) * num_q_heads;
    const size_t split_out_stride = split_lse_stride * head_dim;
    const size_t lse_elem_off = static_cast<size_t>(l) * num_q_heads + qh;
    const size_t out_elem_off = lse_elem_off * head_dim;

    const float* batch_lse = d_split_lse + static_cast<size_t>(b) * total_splits * split_lse_stride;
    const float* batch_out = d_split_out + static_cast<size_t>(b) * total_splits * split_out_stride;
    half* final_out = out + static_cast<size_t>(b) * split_out_stride + out_elem_off;

    es_internal::es_pdl_wait();

    // 1. Find global max LSE across all splits.
    float m_max = -INFINITY;
    for (int s = 0; s < total_splits; ++s) {
        float lse_s = batch_lse[static_cast<size_t>(s) * split_lse_stride + lse_elem_off];
        if (lse_s > m_max) m_max = lse_s;
    }

    if (m_max == -INFINITY) {
        for (int d = lane; d < head_dim; d += 32) {
            final_out[d] = __float2half_rn(0.0f);
        }
        if (lane == 0 && out_lse) {
            out_lse[static_cast<size_t>(b) * split_lse_stride + lse_elem_off] = -INFINITY;
        }
        es_internal::es_pdl_trigger_warp();
        return;
    }

    // 2. Compute exact denominator sum_s exp(lse_s - m_max).
    float denom = 0.0f;
    for (int s = 0; s < total_splits; ++s) {
        float lse_s = batch_lse[static_cast<size_t>(s) * split_lse_stride + lse_elem_off];
        if (lse_s > -INFINITY) {
            denom += expf(lse_s - m_max);
        }
    }
    const float inv_denom = 1.0f / denom;

    // 3. Weighted merge of split outputs.
    for (int d = lane; d < head_dim; d += 32) {
        float acc = 0.0f;
        for (int s = 0; s < total_splits; ++s) {
            float lse_s = batch_lse[static_cast<size_t>(s) * split_lse_stride + lse_elem_off];
            if (lse_s > -INFINITY) {
                float w = expf(lse_s - m_max) * inv_denom;
                float v = batch_out[static_cast<size_t>(s) * split_out_stride + out_elem_off + d];
                acc = fmaf(w, v, acc);
            }
        }
        final_out[d] = __float2half_rn(acc);
    }

    if (lane == 0 && out_lse) {
        out_lse[static_cast<size_t>(b) * split_lse_stride + lse_elem_off] = m_max + logf(denom);
    }
    es_internal::es_pdl_trigger_warp();
}

}  // namespace

extern "C" {

es_status_t es_kv_gqa_splitkv_verify_f16(
    const void* q,
    const void* k_prefix,
    const void* v_prefix,
    const void* k_verify,
    const void* v_verify,
    const uint64_t* d_tree_mask,
    float* d_split_out,
    float* d_split_lse,
    void* out,
    float* out_lse,
    int32_t bsz,
    int32_t verify_len,
    int32_t prefix_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t num_prefix_splits,
    float sm_scale,
    es_stream_t stream)
{
    if (!q || !k_verify || !v_verify || !d_split_out || !d_split_lse || !out) {
        return ES_ERR_INVALID_ARG;
    }
    if (bsz <= 0 || verify_len <= 0 || verify_len > kMaxVerifyLen || prefix_len < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (prefix_len > 0 && (!k_prefix || !v_prefix)) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (head_dim <= 0 || head_dim > kMaxHeadDim) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_prefix_splits < 0 || (prefix_len > 0 && num_prefix_splits == 0)) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t total_splits = num_prefix_splits + 1;
    const size_t smem_bytes = static_cast<size_t>(2 * kBkTile * head_dim) * sizeof(half);

    dim3 grid1(static_cast<unsigned int>(num_kv_heads),
               static_cast<unsigned int>(total_splits),
               static_cast<unsigned int>(bsz));
    dim3 block1(kStage1Threads, 1u, 1u);

    if (es_internal::launch_kernel_pdl(
            kv_gqa_splitkv_verify_stage1_kernel,
            grid1, block1, smem_bytes, cu_stream,
            reinterpret_cast<const half*>(q),
            reinterpret_cast<const half*>(k_prefix),
            reinterpret_cast<const half*>(v_prefix),
            reinterpret_cast<const half*>(k_verify),
            reinterpret_cast<const half*>(v_verify),
            d_tree_mask,
            d_split_out,
            d_split_lse,
            verify_len,
            prefix_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            num_prefix_splits,
            sm_scale) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    dim3 grid2(static_cast<unsigned int>(num_q_heads),
               static_cast<unsigned int>(verify_len),
               static_cast<unsigned int>(bsz));
    dim3 block2(32u, 1u, 1u);

    cudaError_t err = es_internal::launch_kernel_pdl(
        kv_gqa_splitkv_verify_merge_kernel,
        grid2, block2, 0, cu_stream,
        d_split_out,
        d_split_lse,
        reinterpret_cast<half*>(out),
        out_lse,
        verify_len,
        num_q_heads,
        head_dim,
        total_splits);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
