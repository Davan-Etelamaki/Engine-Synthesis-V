#include "es_kernels/common.h"
#include "es_nvfp4_4over6.cuh"
#include "es_pdl.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int LMH_TOP_K = 32;
constexpr int LMH_THREADS = 256;
constexpr int LMH_WARPS = LMH_THREADS / 32;

__device__ __forceinline__ bool lmh_better(float va, int32_t ia, float vb, int32_t ib) {
    if (!isfinite(va)) return false;
    if (!isfinite(vb)) return true;
    if (va != vb) return va > vb;
    return ia < ib;
}

__device__ __forceinline__ bool lmh_mask_allowed(const uint32_t* mask_row, int32_t vid) {
    if (!mask_row) return true;
    uint32_t word = mask_row[vid >> 5];
    return ((word >> (vid & 31)) & 1u) != 0u;
}

// Pass 1: Fused W4A4 NVFP4 LM-head dot product + grammar bitmask + per-CTA Top-32 selection.
// Zero [B, V] FP32 logit tensor is ever materialized in global memory.
__global__ __launch_bounds__(LMH_THREADS) void lmhead_nvfp4_fused_pass1_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sf,
    const float* __restrict__ x_gs,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_sf,
    float w_gs,
    const uint32_t* __restrict__ grammar_mask,
    float* __restrict__ scratch_vals,
    int32_t* __restrict__ scratch_ids,
    int V,
    int K,
    int num_chunks)
{
    const int b = (int)blockIdx.y;
    const int chunk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int k_bytes = K >> 1;
    const int k_groups = K >> 4;
    const int mask_words = (V + 31) >> 5;

    const uint8_t* xq_row = x_q + (int64_t)b * k_bytes;
    const uint8_t* xsf_row = x_sf + (int64_t)b * k_groups;

    es_internal::es_pdl_wait();

    const float row_gs = (x_gs ? x_gs[b] : 1.0f) * w_gs;
    const uint32_t* mask_row = grammar_mask ? (grammar_mask + (int64_t)b * mask_words) : nullptr;

    // Cache dequantized activation vector as FP16 in shared memory (halves SMEM vs FP32:
    // K <= 8192 fits in 16 KiB) with all 32 lanes active per warp.
    extern __shared__ half sh_mem_h[];
    half* sh_x = sh_mem_h; // [K]
    const bool x_u2_ok = ((reinterpret_cast<uintptr_t>(xq_row) & 7u) == 0u);
    if (x_u2_ok) {
        const uint2* xq_u2 = reinterpret_cast<const uint2*>(xq_row);
        uint4* sh_x_u4 = reinterpret_cast<uint4*>(sh_x);
        for (int g = tid; g < k_groups; g += LMH_THREADS) {
            const float xs = es_internal::es_nvfp4_ue4m3_to_f32(xsf_row[g]);
            const uint2 xp = xq_u2[g];
            uint4 out0, out1;
            half2* h0 = reinterpret_cast<half2*>(&out0);
            half2* h1 = reinterpret_cast<half2*>(&out1);
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint8_t b0 = static_cast<uint8_t>((xp.x >> (bi * 8)) & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>((xp.y >> (bi * 8)) & 0xFFu);
                const float2 p0 = es_internal::es_nvfp4_dequant_e2m1x2(b0);
                const float2 p1 = es_internal::es_nvfp4_dequant_e2m1x2(b1);
                h0[bi] = __floats2half2_rn(p0.x * xs, p0.y * xs);
                h1[bi] = __floats2half2_rn(p1.x * xs, p1.y * xs);
            }
            sh_x_u4[g * 2 + 0] = out0;
            sh_x_u4[g * 2 + 1] = out1;
        }
    } else {
        const int total_bytes = k_groups * 8;
        for (int idx = tid; idx < total_bytes; idx += LMH_THREADS) {
            const int g = idx >> 3;
            const int bi = idx & 7;
            const float xs = es_internal::es_nvfp4_ue4m3_to_f32(xsf_row[g]);
            const float2 pair = es_internal::es_nvfp4_dequant_e2m1x2(xq_row[idx]);
            const int elem = g * 16 + bi * 2;
            sh_x[elem] = __float2half_rn(pair.x * xs);
            sh_x[elem + 1] = __float2half_rn(pair.y * xs);
        }
    }
    __syncthreads();

    // Per-thread local top-4 buffer to keep register pressure low while capturing
    // multiple high-scoring vocab rows per thread before CTA merge.
    constexpr int LOCAL_K = 4;
    float loc_v[LOCAL_K];
    int32_t loc_id[LOCAL_K];
    #pragma unroll
    for (int j = 0; j < LOCAL_K; ++j) {
        loc_v[j] = -FLT_MAX;
        loc_id[j] = INT_MAX;
    }

    const int rows_per_chunk = (V + num_chunks - 1) / num_chunks;
    const int v_start = chunk * rows_per_chunk;
    const int v_end = (v_start + rows_per_chunk < V) ? (v_start + rows_per_chunk) : V;

    const bool w_u2_ok = ((reinterpret_cast<uintptr_t>(w_q) & 7u) == 0u) && ((k_bytes & 7) == 0);
    const uint4* sh_x_u4 = reinterpret_cast<const uint4*>(sh_x);

    // Each warp evaluates rows cooperatively (1 warp per vocab row -> coalesced reads).
    for (int v = v_start + warp; v < v_end; v += LMH_WARPS) {
        if (!lmh_mask_allowed(mask_row, v)) {
            continue;
        }
        const uint8_t* wq_row = w_q + (int64_t)v * k_bytes;
        const uint8_t* wsf_row = w_sf + (int64_t)v * k_groups;

        float acc = 0.0f;
        if (w_u2_ok) {
            const uint2* wq_u2 = reinterpret_cast<const uint2*>(wq_row);
            for (int g = lane; g < k_groups; g += 32) {
                const float ws = es_internal::es_nvfp4_ue4m3_to_f32(wsf_row[g]);
                const uint2 wp8 = wq_u2[g];
                const uint4 xh0 = sh_x_u4[g * 2 + 0];
                const uint4 xh1 = sh_x_u4[g * 2 + 1];
                const half2* xv0 = reinterpret_cast<const half2*>(&xh0);
                const half2* xv1 = reinterpret_cast<const half2*>(&xh1);
                float gsum = 0.0f;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint8_t b0 = static_cast<uint8_t>((wp8.x >> (bi * 8)) & 0xFFu);
                    const uint8_t b1 = static_cast<uint8_t>((wp8.y >> (bi * 8)) & 0xFFu);
                    const float2 wf0 = es_internal::es_nvfp4_dequant_e2m1x2(b0);
                    const float2 wf1 = es_internal::es_nvfp4_dequant_e2m1x2(b1);
                    const float2 xf0 = __half22float2(xv0[bi]);
                    const float2 xf1 = __half22float2(xv1[bi]);
                    gsum = fmaf(xf0.x, wf0.x, gsum);
                    gsum = fmaf(xf0.y, wf0.y, gsum);
                    gsum = fmaf(xf1.x, wf1.x, gsum);
                    gsum = fmaf(xf1.y, wf1.y, gsum);
                }
                acc = fmaf(gsum, ws, acc);
            }
        } else {
            for (int g = lane; g < k_groups; g += 32) {
                const float ws = es_internal::es_nvfp4_ue4m3_to_f32(wsf_row[g]);
                const int byte_base = g * 8;
                const int elem_base = g * 16;
                float gsum = 0.0f;
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) {
                    const float2 wp = es_internal::es_nvfp4_dequant_e2m1x2(wq_row[byte_base + bi]);
                    const float2 xp = __half22float2(*reinterpret_cast<const half2*>(&sh_x[elem_base + bi * 2]));
                    gsum = fmaf(xp.x, wp.x, gsum);
                    gsum = fmaf(xp.y, wp.y, gsum);
                }
                acc = fmaf(gsum, ws, acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) {
            const float logit = acc * row_gs;
            // Insert into lane-0's local sorted top-LOCAL_K (skip non-finite logits).
            if (isfinite(logit) && lmh_better(logit, v, loc_v[LOCAL_K - 1], loc_id[LOCAL_K - 1])) {
                loc_v[LOCAL_K - 1] = logit;
                loc_id[LOCAL_K - 1] = v;
                #pragma unroll
                for (int j = LOCAL_K - 1; j > 0; --j) {
                    if (lmh_better(loc_v[j], loc_id[j], loc_v[j - 1], loc_id[j - 1])) {
                        float tv = loc_v[j - 1];
                        int32_t ti = loc_id[j - 1];
                        loc_v[j - 1] = loc_v[j];
                        loc_id[j - 1] = loc_id[j];
                        loc_v[j] = tv;
                        loc_id[j] = ti;
                    }
                }
            }
        }
    }

    // Gather warp-level candidates (LMH_WARPS * LOCAL_K = 32 candidates) into shared memory
    // and select exact Top-32 for this CTA.
    __shared__ float sh_cand_v[LMH_WARPS * LOCAL_K];
    __shared__ int32_t sh_cand_id[LMH_WARPS * LOCAL_K];
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < LOCAL_K; ++j) {
            sh_cand_v[warp * LOCAL_K + j] = loc_v[j];
            sh_cand_id[warp * LOCAL_K + j] = loc_id[j];
        }
    }
    __syncthreads();

    // Parallel odd-even / selection sort of 32 elements by warp 0.
    if (tid < LMH_TOP_K) {
        float my_v = sh_cand_v[tid];
        int32_t my_id = sh_cand_id[tid];
        const bool my_ok = isfinite(my_v) && my_id != INT_MAX;
        if (!my_ok) {
            my_v = -FLT_MAX;
            my_id = INT_MAX;
        }
        int rank = 0;
        for (int j = 0; j < LMH_TOP_K; ++j) {
            float ov = sh_cand_v[j];
            int32_t oid = sh_cand_id[j];
            if (!isfinite(ov) || oid == INT_MAX) {
                ov = -FLT_MAX;
                oid = INT_MAX;
            }
            if (lmh_better(ov, oid, my_v, my_id) ||
                (ov == my_v && oid == my_id && j < tid)) {
                rank++;
            }
        }
        const int64_t out_off = ((int64_t)b * num_chunks + chunk) * LMH_TOP_K + rank;
        scratch_vals[out_off] = my_v;
        scratch_ids[out_off] = my_id;
    }
    es_internal::es_pdl_trigger_block();
}

// Pass 2: Merge num_chunks * 32 candidates into exact global Top-32 per batch row.
__global__ __launch_bounds__(LMH_THREADS) void lmhead_nvfp4_fused_pass2_kernel(
    const float* __restrict__ scratch_vals,
    const int32_t* __restrict__ scratch_ids,
    float* __restrict__ out_top32_vals,
    int32_t* __restrict__ out_top32_ids,
    int num_chunks)
{
    es_internal::es_pdl_wait();
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int total = num_chunks * LMH_TOP_K;
    const float* sv = scratch_vals + (int64_t)b * total;
    const int32_t* sid = scratch_ids + (int64_t)b * total;

    __shared__ float top_v[LMH_TOP_K];
    __shared__ int32_t top_id[LMH_TOP_K];
    __shared__ float blk_max_v[LMH_WARPS];
    __shared__ int32_t blk_max_id[LMH_WARPS];

    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Iterative Top-32 extraction (exact, deterministic, zero sorting overflow).
    // Mark selected indices using a small shared bitset or threshold comparison.
    float prev_v = FLT_MAX;
    int32_t prev_id = -1;

    for (int k = 0; k < LMH_TOP_K; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_id = INT_MAX;
        for (int i = tid; i < total; i += LMH_THREADS) {
            float v = sv[i];
            int32_t id = sid[i];
            if (id == INT_MAX) continue;
            // Strictly worse than previous selected entry (handles duplicate values cleanly via id).
            if (k > 0 && !lmh_better(prev_v, prev_id, v, id)) {
                continue;
            }
            if (lmh_better(v, id, best_v, best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        // Warp reduce
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            if (lmh_better(ov, oid, best_v, best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        if (lane == 0) {
            blk_max_v[warp] = best_v;
            blk_max_id[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < LMH_WARPS) ? blk_max_v[lane] : -FLT_MAX;
            int32_t wid = (lane < LMH_WARPS) ? blk_max_id[lane] : INT_MAX;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, wid, off);
                if (lmh_better(ov, oid, wv, wid)) {
                    wv = ov;
                    wid = oid;
                }
            }
            if (lane == 0) {
                top_v[k] = wv;
                top_id[k] = wid;
            }
        }
        __syncthreads();
        prev_v = top_v[k];
        prev_id = top_id[k];
    }

    if (tid < LMH_TOP_K) {
        out_top32_vals[(int64_t)b * LMH_TOP_K + tid] = top_v[tid];
        out_top32_ids[(int64_t)b * LMH_TOP_K + tid] = top_id[tid];
    }
}

// General Cluster-Major Vocabulary Readout:
// Stage 1 selects top_clusters centroids; Stage 2 evaluates only tokens in selected clusters
// and emits exact Top-K (up to 32) vocabulary token IDs and logits.
__global__ __launch_bounds__(LMH_THREADS) void lmhead_cluster_major_readout_f16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ centroids,
    const int32_t* __restrict__ cluster_offsets,
    const int32_t* __restrict__ cluster_tok_ids,
    const half* __restrict__ w_clustered,
    const uint32_t* __restrict__ grammar_mask,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int V,
    int K,
    int num_clusters,
    int top_clusters,
    int top_k)
{
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mask_words = (V + 31) >> 5;
    const uint32_t* mask_row = grammar_mask ? (grammar_mask + (int64_t)b * mask_words) : nullptr;
    const half* x_row = x + (int64_t)b * K;

    extern __shared__ float sh_buf[];
    float* sh_x = sh_buf;                        // [K]
    float* sh_c_scores = sh_x + K;               // [num_clusters]
    int32_t* sh_sel_c = reinterpret_cast<int32_t*>(sh_c_scores + num_clusters); // [top_clusters]

    for (int i = tid; i < K; i += LMH_THREADS) {
        sh_x[i] = __half2float(x_row[i]);
    }
    __syncthreads();

    // Score all clusters cooperatively (1 warp per cluster).
    for (int c = warp; c < num_clusters; c += LMH_WARPS) {
        const half* crow = centroids + (int64_t)c * K;
        float dot = 0.0f;
        for (int i = lane; i < K; i += 32) {
            dot = fmaf(sh_x[i], __half2float(crow[i]), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) {
            sh_c_scores[c] = dot;
        }
    }
    __syncthreads();

    // Select top_clusters on thread 0 (num_clusters typically <= 512).
    if (tid == 0) {
        float prev_v = FLT_MAX;
        int32_t prev_c = -1;
        for (int k = 0; k < top_clusters; ++k) {
            float bv = -FLT_MAX;
            int32_t bc = INT_MAX;
            for (int c = 0; c < num_clusters; ++c) {
                float sc = sh_c_scores[c];
                if (k > 0 && !lmh_better(prev_v, prev_c, sc, c)) continue;
                if (lmh_better(sc, c, bv, bc)) {
                    bv = sc;
                    bc = c;
                }
            }
            sh_sel_c[k] = bc;
            prev_v = bv;
            prev_c = bc;
        }
    }
    __syncthreads();

    // Evaluate all tokens inside selected clusters and maintain block Top-K.
    __shared__ float top_v[LMH_TOP_K];
    __shared__ int32_t top_id[LMH_TOP_K];
    if (tid < LMH_TOP_K) {
        top_v[tid] = -FLT_MAX;
        top_id[tid] = INT_MAX;
    }
    __syncthreads();

    // Per-warp staging of up to 1 candidate per token row, merged into top_v/top_id.
    __shared__ float stage_v[LMH_WARPS];
    __shared__ int32_t stage_id[LMH_WARPS];

    for (int ci = 0; ci < top_clusters; ++ci) {
        const int c = sh_sel_c[ci];
        if (c < 0 || c >= num_clusters) continue;
        const int start = cluster_offsets[c];
        const int end = cluster_offsets[c + 1];
        for (int base = start; base < end; base += LMH_WARPS) {
            const int pos = base + warp;
            float score = -FLT_MAX;
            int32_t vid = INT_MAX;
            if (pos < end) {
                vid = cluster_tok_ids[pos];
                if (vid >= 0 && vid < V && lmh_mask_allowed(mask_row, vid)) {
                    const half* wrow = w_clustered + (int64_t)pos * K;
                    float dot = 0.0f;
                    for (int i = lane; i < K; i += 32) {
                        dot = fmaf(sh_x[i], __half2float(wrow[i]), dot);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                    }
                    score = dot;
                } else {
                    vid = INT_MAX;
                }
            }
            if (lane == 0) {
                stage_v[warp] = score;
                stage_id[warp] = vid;
            }
            __syncthreads();
            if (tid == 0) {
                for (int w = 0; w < LMH_WARPS; ++w) {
                    float sv = stage_v[w];
                    int32_t sid = stage_id[w];
                    if (sid == INT_MAX) continue;
                    if (lmh_better(sv, sid, top_v[top_k - 1], top_id[top_k - 1])) {
                        top_v[top_k - 1] = sv;
                        top_id[top_k - 1] = sid;
                        for (int j = top_k - 1; j > 0; --j) {
                            if (lmh_better(top_v[j], top_id[j], top_v[j - 1], top_id[j - 1])) {
                                float tv = top_v[j - 1];
                                int32_t ti = top_id[j - 1];
                                top_v[j - 1] = top_v[j];
                                top_id[j - 1] = top_id[j];
                                top_v[j] = tv;
                                top_id[j] = ti;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < top_k) {
        out_vals[(int64_t)b * top_k + tid] = top_v[tid];
        out_ids[(int64_t)b * top_k + tid] = top_id[tid];
    }
}

} // namespace

extern "C" {

es_status_t es_lmhead_nvfp4_fused_mask_top32(
    const uint8_t* x_q,
    const uint8_t* x_sf,
    const float* x_gs,
    const uint8_t* w_q,
    const uint8_t* w_sf,
    float w_gs,
    const uint32_t* grammar_mask,
    float* out_top32_vals,
    int32_t* out_top32_ids,
    float* scratch_vals,
    int32_t* scratch_ids,
    int B,
    int V,
    int K,
    int num_chunks,
    es_stream_t stream)
{
    if (!x_q || !x_sf || !w_q || !w_sf || !out_top32_vals || !out_top32_ids ||
        !scratch_vals || !scratch_ids || B <= 0 || V <= 0 || K <= 0 || (K & 15) != 0 ||
        K > 8192 || num_chunks <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    const size_t smem_bytes = (size_t)K * sizeof(half);
    if (smem_bytes + 320u > 49152u) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return ES_ERR_CUDA;
        static size_t s_pass1_smem_cap[16] = {};
        if (dev < 0 || dev >= 16) return ES_ERR_CUDA;
        if (smem_bytes > s_pass1_smem_cap[dev]) {
            cudaError_t aerr = cudaFuncSetAttribute(
                lmhead_nvfp4_fused_pass1_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem_bytes);
            if (aerr != cudaSuccess) return ES_ERR_CUDA;
            s_pass1_smem_cap[dev] = smem_bytes;
        }
    }
    dim3 grid1((unsigned int)num_chunks, (unsigned int)B, 1u);
    dim3 block(LMH_THREADS, 1u, 1u);
    cudaError_t err = es_internal::launch_kernel_pdl(
        lmhead_nvfp4_fused_pass1_kernel,
        grid1, block, smem_bytes, cu_stream,
        x_q, x_sf, x_gs, w_q, w_sf, w_gs, grammar_mask,
        scratch_vals, scratch_ids, V, K, num_chunks);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    dim3 grid2(1u, (unsigned int)B, 1u);
    err = es_internal::launch_kernel_pdl(
        lmhead_nvfp4_fused_pass2_kernel,
        grid2, block, 0, cu_stream,
        scratch_vals, scratch_ids, out_top32_vals, out_top32_ids, num_chunks);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lmhead_cluster_major_readout_f16(
    const void* x_f16,
    const void* centroids_f16,
    const int32_t* cluster_offsets,
    const int32_t* cluster_tok_ids,
    const void* w_clustered_f16,
    const uint32_t* grammar_mask,
    float* out_vals,
    int32_t* out_ids,
    int B,
    int V,
    int K,
    int num_clusters,
    int top_clusters,
    int top_k,
    es_stream_t stream)
{
    if (!x_f16 || !centroids_f16 || !cluster_offsets || !cluster_tok_ids || !w_clustered_f16 ||
        !out_vals || !out_ids || B <= 0 || V <= 0 || K <= 0 || K > 8192 ||
        num_clusters <= 0 || num_clusters > 2048 || top_clusters <= 0 ||
        top_clusters > num_clusters || top_k <= 0 || top_k > LMH_TOP_K) {
        return ES_ERR_INVALID_ARG;
    }
    const size_t smem_bytes = (size_t)K * sizeof(float) +
                              (size_t)num_clusters * sizeof(float) +
                              (size_t)top_clusters * sizeof(int32_t);
    if (smem_bytes + 320u > 49152u) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return ES_ERR_CUDA;
        static size_t s_cm_smem_cap[16] = {};
        if (dev < 0 || dev >= 16) return ES_ERR_CUDA;
        if (smem_bytes > s_cm_smem_cap[dev]) {
            cudaError_t aerr = cudaFuncSetAttribute(
                lmhead_cluster_major_readout_f16_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem_bytes);
            if (aerr != cudaSuccess) return ES_ERR_CUDA;
            s_cm_smem_cap[dev] = smem_bytes;
        }
    }
    lmhead_cluster_major_readout_f16_kernel<<<(unsigned int)B, LMH_THREADS, smem_bytes, (cudaStream_t)stream>>>(
        reinterpret_cast<const half*>(x_f16),
        reinterpret_cast<const half*>(centroids_f16),
        cluster_offsets,
        cluster_tok_ids,
        reinterpret_cast<const half*>(w_clustered_f16),
        grammar_mask,
        out_vals,
        out_ids,
        V, K, num_clusters, top_clusters, top_k);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
