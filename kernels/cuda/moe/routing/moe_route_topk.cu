#include "es_kernels/moe.h"
#include "moe_route_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include <atomic>
#include <cublas_v2.h>
#include <mma.h>
#include <mutex>

using namespace es_internal_moe_route;

namespace {

using namespace nvcuda;

static bool moe_stream_is_capturing(cudaStream_t stream);

static float* moe_get_dynamic_logits(int64_t need_elems, cudaStream_t stream) {
    if (need_elems <= kRouterScratchElems || need_elems > kRouterMaxDynamicElems) {
        return nullptr;
    }
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots, s_ret, s_mu, nullptr, 0u, (size_t)need_elems, false, stream);
}

static float* moe_get_static_logits_stream(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots, s_ret, s_mu, nullptr, 0u, (size_t)kRouterScratchElems, false, stream);
}

static float* moe_get_shared_gate_scratch_stream(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots, s_ret, s_mu, nullptr, 0u, (size_t)kRouterSharedScratchRows, false, stream);
}

struct MoeCublasState {
    bool valid = false;
    cudaStream_t stream = nullptr;
    std::mutex mu;
    cublasHandle_t handle = nullptr;
};

struct MoeCublasTable {
    std::mutex mu;
    MoeCublasState* st = new MoeCublasState[es_internal::kEsMaxDevices * es_internal::kEsMaxStreams]();
};

static MoeCublasTable& moe_cublas_table() {
    static MoeCublasTable* tbl = new MoeCublasTable();
    return *tbl;
}

static MoeCublasState* moe_cublas_state_stream(cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= es_internal::kEsMaxDevices) return nullptr;
    auto& tbl = moe_cublas_table();
    std::lock_guard<std::mutex> lock(tbl.mu);
    MoeCublasState* base = tbl.st + dev * es_internal::kEsMaxStreams;
    int free_idx = -1;
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        if (base[i].valid && base[i].stream == stream) return &base[i];
        if (!base[i].valid && free_idx < 0) free_idx = i;
    }
    if (free_idx < 0) return nullptr;
    base[free_idx].valid = true;
    base[free_idx].stream = stream;
    return &base[free_idx];
}

static bool moe_stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
}

static cublasHandle_t moe_ensure_cublas_locked(MoeCublasState& st, cudaStream_t stream) {
    if (!st.handle) {
        if (moe_stream_is_capturing(stream)) {
            return nullptr;
        }
        if (cublasCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
            st.handle = nullptr;
            return nullptr;
        }
        cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
    }
    if (cublasSetStream(st.handle, stream) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    return st.handle;
}


static std::atomic<int> g_moe_lda_enabled{1};

__global__ __launch_bounds__(128) void moe_topk_select_warp_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    const float* __restrict__ in_shared_gate,
    int32_t rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t has_shared,
    int32_t norm_topk_prob,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    extern __shared__ float s_warp_logits[];

    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int row = (int)blockIdx.x * 4 + warp;
    float* warp_smem = (num_experts > 512) ? (s_warp_logits + (size_t)warp * num_experts) : nullptr;
    const float* row_logits = logits + (int64_t)row * num_experts;
    int32_t* row_ids = out_expert_ids + (int64_t)row * out_stride;
    float* row_wts = out_weights + (int64_t)row * out_stride;

    es_internal::es_pdl_wait();
    if (row < rows) {
        moe_warp_topk_finalize(
            row_logits,
            nullptr,
            1,
            warp_smem,
            row_ids,
            row_wts,
            nullptr,
            in_shared_gate,
            row,
            num_experts,
            top_k,
            append_shared,
            has_shared,
            norm_topk_prob,
            conf_prune_thresh,
            lda_enabled,
            lane);
    }
    es_internal::es_pdl_trigger();
}

template <bool PRELOAD_STREAM>
__device__ __forceinline__ float dot_f16_vec8_warp_prefetched(
    const half* __restrict__ cached_row,
    const half* __restrict__ stream_row,
    int32_t hidden_dim,
    int lane,
    uint4 pre_v)
{
    const int n8 = hidden_dim >> 3;
    const uint4* c4 = reinterpret_cast<const uint4*>(cached_row);
    const uint4* s4 = reinterpret_cast<const uint4*>(stream_row);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int c = lane; c < n8; c += 32) {
        const uint4 cv = (!PRELOAD_STREAM && c == lane) ? pre_v : c4[c];
        const uint4 sv = (PRELOAD_STREAM && c == lane) ? pre_v : __ldcs(s4 + c);
        const float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&cv.x));
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        const float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&cv.y));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        const float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&cv.z));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
        const float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&cv.w));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
        acc0 = fmaf(h0.x, w0.x, fmaf(h0.y, w0.y, acc0));
        acc1 = fmaf(h1.x, w1.x, fmaf(h1.y, w1.y, acc1));
        acc2 = fmaf(h2.x, w2.x, fmaf(h2.y, w2.y, acc2));
        acc3 = fmaf(h3.x, w3.x, fmaf(h3.y, w3.y, acc3));
    }
    float dot = (acc0 + acc1) + (acc2 + acc3);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
    }
    return dot;
}

// Multi-CTA vectorized GEMV for small rows (e.g. rows=9..15):
// 4 warps/CTA (128 threads), 1 warp per expert (+1 extra warp for optional shared_gate).
__global__ void moe_router_gemv_f16_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    float* __restrict__ out_logits,
    float* __restrict__ out_shared_gate,
    const half* __restrict__ shared_gate_w_f16,
    int32_t hidden_dim,
    int32_t num_experts)
{
    int row = (int)blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = (int)blockIdx.x * 4 + warp;
    const half* h_row = hidden_f16 + (int64_t)row * hidden_dim;
    const half* w_row = (e < num_experts) ? (gate_w_f16 + (int64_t)e * hidden_dim) : nullptr;
    const half* sg_row = (w_row == nullptr && e == num_experts && out_shared_gate && shared_gate_w_f16)
        ? shared_gate_w_f16 : nullptr;
    const half* pre_w = w_row ? w_row : sg_row;
    const bool vec8_ok = (pre_w != nullptr) &&
                         ((hidden_dim & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(pre_w) & 15u) == 0u);
    uint4 pre_wv = make_uint4(0u, 0u, 0u, 0u);
    if (vec8_ok && lane < (hidden_dim >> 3)) {
        pre_wv = __ldcs(reinterpret_cast<const uint4*>(pre_w) + lane);
    }
    es_internal::es_pdl_wait();

    if (w_row != nullptr) {
        float dot = vec8_ok
            ? dot_f16_vec8_warp_prefetched<true>(h_row, w_row, hidden_dim, lane, pre_wv)
            : dot_f16_vec8_warp(h_row, w_row, hidden_dim, lane);
        if (lane == 0) {
            out_logits[(int64_t)row * num_experts + e] = dot;
        }
    } else if (sg_row != nullptr) {
        float dot = vec8_ok
            ? dot_f16_vec8_warp_prefetched<true>(h_row, sg_row, hidden_dim, lane, pre_wv)
            : dot_f16_vec8_warp(h_row, sg_row, hidden_dim, lane);
        if (lane == 0) {
            out_shared_gate[row] = __fdividef(1.0f, 1.0f + moe_ex2_approx((-dot) * MOE_LOG2E));
        }
    }
    es_internal::es_pdl_trigger();
}

// Standalone vectorized shared_gate kernel used alongside cuBLAS/WMMA GEMM path (rows >= 16).
__global__ void moe_shared_gate_f16_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ shared_gate_w_f16,
    float* __restrict__ out_shared_gate,
    int32_t rows,
    int32_t hidden_dim)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + warp;
    const half* h_row = hidden_f16 + (int64_t)row * hidden_dim;
    const bool vec8_ok = (row < rows) &&
                         ((hidden_dim & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(shared_gate_w_f16) & 15u) == 0u);
    uint4 pre_wv = make_uint4(0u, 0u, 0u, 0u);
    if (vec8_ok && lane < (hidden_dim >> 3)) {
        pre_wv = reinterpret_cast<const uint4*>(shared_gate_w_f16)[lane];
    }
    es_internal::es_pdl_wait();
    if (row < rows) {
        // Keep shared_gate_w_f16 cached across rows and stream h_row via __ldcs.
        float dot = vec8_ok
            ? dot_f16_vec8_warp_prefetched<false>(shared_gate_w_f16, h_row, hidden_dim, lane, pre_wv)
            : dot_f16_vec8_warp(shared_gate_w_f16, h_row, hidden_dim, lane);
        if (lane == 0) {
            out_shared_gate[row] = __fdividef(1.0f, 1.0f + moe_ex2_approx((-dot) * MOE_LOG2E));
        }
    }
    es_internal::es_pdl_trigger();
}

// Tensor Core WMMA GEMM (m16n16k16, FP16 -> FP32) for prefill (rows >= 16):
// Tile: BM=64, BN=64, BK=32; 4 warps/CTA (2x2 warp grid, each warp computes 2x2 WMMA tiles).
__global__ void moe_router_gemm_wmma_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    float* __restrict__ out_logits,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int BK_PAD = 40;  // +8 halfs avoids shared memory bank conflicts

    __shared__ half sA[BM][BK_PAD];
    __shared__ half sB[BN][BK_PAD];
    __shared__ float sC[BM][BN];

    int block_m = (int)blockIdx.y * BM;
    int block_n = (int)blockIdx.x * BN;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int warp_m = (warp >> 1) * 32;
    int warp_n = (warp & 1) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    const bool k_aligned8 = ((hidden_dim & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(hidden_f16) & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(gate_w_f16) & 15) == 0);

    es_internal::es_pdl_wait();

    for (int k0 = 0; k0 < hidden_dim; k0 += BK) {
        // 128 threads load 64x32 = 2048 halfs (16 halfs = 2 uint4 per thread)
        if (k_aligned8 && (k0 + BK <= hidden_dim)) {
            int r0 = tid >> 2;         // 0..31
            int c8 = (tid & 3) << 3;   // 0, 8, 16, 24
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int r = r0 + pass * 32;
                int gm = block_m + r;
                if (gm < rows) {
                    *reinterpret_cast<uint4*>(&sA[r][c8]) =
                        *reinterpret_cast<const uint4*>(hidden_f16 + (int64_t)gm * hidden_dim + k0 + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sA[r][c8]) = make_uint4(0, 0, 0, 0);
                }
                int gn = block_n + r;
                if (gn < num_experts) {
                    *reinterpret_cast<uint4*>(&sB[r][c8]) =
                        *reinterpret_cast<const uint4*>(gate_w_f16 + (int64_t)gn * hidden_dim + k0 + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sB[r][c8]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += 128) {
                int r = idx >> 5;
                int c = idx & 31;
                int gm = block_m + r;
                int gk = k0 + c;
                sA[r][c] = (gm < rows && gk < hidden_dim)
                               ? hidden_f16[(int64_t)gm * hidden_dim + gk]
                               : __float2half(0.0f);
                int gn = block_n + r;
                sB[r][c] = (gn < num_experts && gk < hidden_dim)
                               ? gate_w_f16[(int64_t)gn * hidden_dim + gk]
                               : __float2half(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(a_frag[i], &sA[warp_m + i * 16][ks], BK_PAD);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::load_matrix_sync(b_frag[j], &sB[warp_n + j * 16][ks], BK_PAD);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(&sC[warp_m + i * 16][warp_n + j * 16], acc[i][j], BN, wmma::mem_row_major);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < BM * BN; idx += 128) {
        int r = idx >> 6;
        int c = idx & 63;
        int gm = block_m + r;
        int gn = block_n + c;
        if (gm < rows && gn < num_experts) {
            out_logits[(int64_t)gm * num_experts + gn] = sC[r][c];
        }
    }
    es_internal::es_pdl_trigger();
}

__global__ void moe_topk_f32_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    const half* __restrict__ shared_gate_w_f16,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t norm_topk_prob,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    extern __shared__ float smem[];
    float* sh_logits = smem;                      // [num_experts]
    float* sh_red = sh_logits + num_experts;      // [32]
    float* sh_x = sh_red + 32;                    // [hidden_dim] when hidden_dim <= 8192

    int row = (int)blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = blockDim.x >> 5;
    const half* h_row = hidden_f16 + (int64_t)row * hidden_dim;
    bool use_smem_x = (hidden_dim <= 8192);

    es_internal::es_pdl_wait();

    if (use_smem_x) {
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            sh_x[d] = __half2float(h_row[d]);
        }
        __syncthreads();
    }

    // 1. FP32 dot product for every expert (matches router_dtype=float)
    bool vec2_w = ((hidden_dim & 1) == 0) &&
                  ((reinterpret_cast<uintptr_t>(gate_w_f16) & 3) == 0) &&
                  (use_smem_x || ((reinterpret_cast<uintptr_t>(h_row) & 3) == 0));
    int half_d = hidden_dim >> 1;

    for (int e = warp; e < num_experts; e += num_warps) {
        const half* w_row = gate_w_f16 + (int64_t)e * hidden_dim;
        float dot = 0.0f;
        if (vec2_w) {
            const half2* w2 = reinterpret_cast<const half2*>(w_row);
            if (use_smem_x) {
                const float2* x2 = reinterpret_cast<const float2*>(sh_x);
                for (int c = lane; c < half_d; c += 32) {
                    float2 xf = x2[c];
                    float2 wf = __half22float2(w2[c]);
                    dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
                }
            } else {
                const half2* x2 = reinterpret_cast<const half2*>(h_row);
                for (int c = lane; c < half_d; c += 32) {
                    float2 xf = __half22float2(x2[c]);
                    float2 wf = __half22float2(w2[c]);
                    dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
                }
            }
        } else {
            for (int d = lane; d < hidden_dim; d += 32) {
                float xv = use_smem_x ? sh_x[d] : __half2float(h_row[d]);
                dot = fmaf(xv, __half2float(w_row[d]), dot);
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        }
        if (lane == 0) {
            sh_logits[e] = dot;
        }
    }

    // Optional shared_expert_gate sigmoid(hidden @ shared_gate_w)
    if ((out_shared_gate || append_shared) && shared_gate_w_f16) {
        float sg_dot = 0.0f;
        for (int d = tid; d < hidden_dim; d += blockDim.x) {
            float xv = use_smem_x ? sh_x[d] : __half2float(h_row[d]);
            sg_dot = fmaf(xv, __half2float(shared_gate_w_f16[d]), sg_dot);
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sg_dot += __shfl_xor_sync(0xFFFFFFFFu, sg_dot, m);
        }
        if (lane == 0) sh_red[warp] = sg_dot;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < num_warps) ? sh_red[lane] : 0.0f;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
            }
            if (lane == 0) {
                float sg_val = __fdividef(1.0f, 1.0f + moe_ex2_approx((-tot) * MOE_LOG2E));
                sh_red[0] = sg_val;
                if (out_shared_gate) {
                    out_shared_gate[row] = sg_val;
                }
            }
        }
    }
    __syncthreads();

    // 2. Top-k selection + softmax over selected top-k logits in warp 0
    if (warp == 0) {
        float max_l = -1e30f;
        for (int e = lane; e < num_experts; e += 32) {
            max_l = fmaxf(max_l, sh_logits[e]);
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, m));
        }

        float sum_all_e = 0.0f;
        if (!norm_topk_prob) {
            for (int e = lane; e < num_experts; e += 32) {
                sum_all_e += moe_ex2_approx((sh_logits[e] - max_l) * MOE_LOG2E);
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                sum_all_e += __shfl_xor_sync(0xFFFFFFFFu, sum_all_e, m);
            }
        }

        int32_t* ids_out = out_expert_ids + (int64_t)row * out_stride;
        float* wts_out = out_weights + (int64_t)row * out_stride;

        for (int k = 0; k < top_k; ++k) {
            float best_val = -1e30f;
            int best_idx = -1;
            for (int e = lane; e < num_experts; e += 32) {
                float val = sh_logits[e];
                if (val > best_val || (val == best_val && (best_idx < 0 || e < best_idx))) {
                    best_val = val;
                    best_idx = e;
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float other_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
                int other_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
                if (other_val > best_val || (other_val == best_val && other_idx >= 0 && (best_idx < 0 || other_idx < best_idx))) {
                    best_val = other_val;
                    best_idx = other_idx;
                }
            }
            if (lane == 0) {
                ids_out[k] = best_idx;
                wts_out[k] = best_val;
                if (best_idx >= 0) sh_logits[best_idx] = -1e30f;
            }
            __syncwarp();
        }

        if (lane == 0) {
            float sum_e = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float ev = (ids_out[k] >= 0) ? moe_ex2_approx((wts_out[k] - max_l) * MOE_LOG2E) : 0.0f;
                wts_out[k] = ev;
                sum_e += ev;
            }
            float denom = norm_topk_prob ? sum_e : sum_all_e;
            float inv_sum = __fdividef(1.0f, denom + 1e-20f);
            float tot_w = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float w = wts_out[k] * inv_sum;
                wts_out[k] = w;
                tot_w += w;
            }
            moe_apply_conf_prune(ids_out, wts_out, top_k, tot_w, conf_prune_thresh, lda_enabled);
            if (append_shared) {
                if (shared_gate_w_f16) {
                    ids_out[top_k] = num_experts;
                    wts_out[top_k] = sh_red[0];
                } else {
                    ids_out[top_k] = -1;
                    wts_out[top_k] = 0.0f;
                }
            }
        }
    }
    es_internal::es_pdl_trigger();
}

static es_status_t moe_topk_dispatch(
    const void* hidden_f16, const void* gate_w_f16, int32_t* out_expert_ids,
    float* out_weights, float* out_shared_gate, const void* shared_gate_w_f16,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t append_shared, int32_t norm_topk_prob,
    float conf_prune_thresh, cudaStream_t cu_stream)
{
    if (!hidden_f16 || !gate_w_f16 || !out_expert_ids || !out_weights ||
        hidden_dim <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 0) return ES_OK;

    int32_t out_stride = append_shared ? (top_k + 1) : top_k;
    bool has_shared = (shared_gate_w_f16 != nullptr) && (out_shared_gate != nullptr || append_shared != 0);
    const int32_t lda_enabled = g_moe_lda_enabled.load(std::memory_order_relaxed);


    if (rows == 1 &&
        (hidden_dim == 2560 || hidden_dim == 2048) &&
        num_experts == 512 &&
        has_shared &&
        top_k <= kRouterFastMaxTopK &&
        ((reinterpret_cast<uintptr_t>(hidden_f16) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate_w_f16) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(shared_gate_w_f16) & 15) == 0)) {
        return es_internal_moe_route::launch_moe_route_1wave(
            hidden_f16, gate_w_f16, shared_gate_w_f16,
            out_expert_ids, out_weights, out_shared_gate,
            rows, hidden_dim, top_k, out_stride,
            append_shared, norm_topk_prob, conf_prune_thresh, lda_enabled, cu_stream);
    }

    if (es_internal::device_supports_pdl() &&
        rows >= 1 && rows <= 8 &&
        num_experts <= 512 && top_k <= kRouterFastMaxTopK &&
        (hidden_dim & 63) == 0 &&
        ((reinterpret_cast<uintptr_t>(hidden_f16) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate_w_f16) & 15) == 0) &&
        (!has_shared || ((reinterpret_cast<uintptr_t>(shared_gate_w_f16) & 15) == 0))) {
        const half* sg_w = has_shared ? (const half*)shared_gate_w_f16 : nullptr;
        const int32_t hs = has_shared ? 1 : 0;
        if (hidden_dim == 2560 || hidden_dim == 2048) {
            return es_internal_moe_route::launch_moe_route_tf_v2_splitk(
                hidden_f16, gate_w_f16, sg_w, out_expert_ids, out_weights, out_shared_gate,
                rows, hidden_dim, num_experts, top_k, out_stride,
                append_shared, hs, norm_topk_prob, conf_prune_thresh, lda_enabled, cu_stream);
        }
        return es_internal_moe_route::launch_moe_route_tf_v2_fused(
            hidden_f16, gate_w_f16, sg_w, out_expert_ids, out_weights, out_shared_gate,
            rows, hidden_dim, num_experts, top_k, out_stride,
            append_shared, hs, norm_topk_prob, conf_prune_thresh, lda_enabled, cu_stream);
    }

    if (rows <= kRouterMaxFusedRows && num_experts <= kRouterMaxExperts && top_k <= kRouterFastMaxTopK) {
        const half* sg_w = has_shared ? (const half*)shared_gate_w_f16 : nullptr;
        const int32_t hs = has_shared ? 1 : 0;
        return es_internal_moe_route::launch_moe_route_splitk_or_fused(
            hidden_f16, gate_w_f16, sg_w, out_expert_ids, out_weights, out_shared_gate,
            rows, hidden_dim, num_experts, top_k, out_stride,
            append_shared, hs, norm_topk_prob, conf_prune_thresh, lda_enabled, cu_stream);
    }


    if (num_experts <= kRouterMaxExperts) {
        int64_t need_elems = (int64_t)rows * (int64_t)num_experts;
        float* d_logits = moe_get_dynamic_logits(need_elems, cu_stream);
        int64_t logits_cap = need_elems;
        if (!d_logits) {
            d_logits = moe_get_static_logits_stream(cu_stream);
            if (!d_logits) {
                return ES_ERR_CUDA;
            }
            logits_cap = kRouterScratchElems;
        }
        float* d_sg_scratch = nullptr;
        if (has_shared && !out_shared_gate) {
            d_sg_scratch = moe_get_shared_gate_scratch_stream(cu_stream);
            if (!d_sg_scratch) {
                return ES_ERR_CUDA;
            }
        }
        int32_t max_chunk_rows = (int32_t)(logits_cap / num_experts);
        if (has_shared && !out_shared_gate && max_chunk_rows > kRouterSharedScratchRows) {
            max_chunk_rows = kRouterSharedScratchRows;
        }
        if (max_chunk_rows < 1) max_chunk_rows = 1;

        const size_t topk_smem = (num_experts > 512) ? ((size_t)4 * (size_t)num_experts * sizeof(float)) : 0;

        for (int32_t row0 = 0; row0 < rows; row0 += max_chunk_rows) {
            int32_t chunk_rows = rows - row0;
            if (chunk_rows > max_chunk_rows) chunk_rows = max_chunk_rows;

            const half* h_ptr = (const half*)hidden_f16 + (int64_t)row0 * hidden_dim;
            int32_t* ids_ptr = out_expert_ids + (int64_t)row0 * out_stride;
            float* wts_ptr = out_weights + (int64_t)row0 * out_stride;
            float* sg_ptr = has_shared ? (out_shared_gate ? (out_shared_gate + row0) : d_sg_scratch) : nullptr;

            if (chunk_rows >= 16) {
                bool gemm_done = false;
                MoeCublasState* cst_state = moe_cublas_state_stream(cu_stream);
                if (cst_state != nullptr) {
                    std::lock_guard<std::mutex> lock(cst_state->mu);
                    cublasHandle_t cublas_h = moe_ensure_cublas_locked(*cst_state, cu_stream);
                    if (cublas_h != nullptr) {
                        const float alpha = 1.0f;
                        const float beta = 0.0f;
                        cublasStatus_t cst = cublasGemmEx(
                            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            num_experts, chunk_rows, hidden_dim,
                            &alpha,
                            gate_w_f16, CUDA_R_16F, hidden_dim,
                            h_ptr, CUDA_R_16F, hidden_dim,
                            &beta,
                            d_logits, CUDA_R_32F, num_experts,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        gemm_done = (cst == CUBLAS_STATUS_SUCCESS);
                    }
                }
                if (!gemm_done) {
                    dim3 grid((unsigned)((num_experts + 63) / 64), (unsigned)((chunk_rows + 63) / 64), 1);
                    if (es_internal::launch_kernel_pdl(
                            moe_router_gemm_wmma_kernel, grid, dim3(128, 1, 1), 0, cu_stream,
                            h_ptr, (const half*)gate_w_f16, d_logits,
                            chunk_rows, hidden_dim, num_experts) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                }
                if (has_shared) {
                    unsigned sg_grid = (unsigned)((chunk_rows + 3) / 4);
                    if (es_internal::launch_kernel_pdl(
                            moe_shared_gate_f16_kernel, dim3(sg_grid, 1, 1), dim3(128, 1, 1), 0, cu_stream,
                            h_ptr, (const half*)shared_gate_w_f16, sg_ptr,
                            chunk_rows, hidden_dim) != cudaSuccess) {
                        return ES_ERR_CUDA;
                    }
                }
            } else {
                int32_t total_warps = num_experts + (has_shared ? 1 : 0);
                dim3 grid((unsigned)((total_warps + 3) / 4), (unsigned)chunk_rows, 1);
                if (es_internal::launch_kernel_pdl(
                        moe_router_gemv_f16_kernel, grid, dim3(128, 1, 1), 0, cu_stream,
                        h_ptr, (const half*)gate_w_f16, d_logits,
                        sg_ptr, has_shared ? (const half*)shared_gate_w_f16 : nullptr,
                        hidden_dim, num_experts) != cudaSuccess) {
                    return ES_ERR_CUDA;
                }
            }

            unsigned topk_grid = (unsigned)((chunk_rows + 3) / 4);
            if (es_internal::launch_kernel_pdl(
                    moe_topk_select_warp_f32_kernel, dim3(topk_grid, 1, 1), dim3(128, 1, 1), topk_smem, cu_stream,
                    (const float*)d_logits, ids_ptr, wts_ptr,
                    (const float*)sg_ptr, chunk_rows,
                    num_experts, top_k, out_stride, append_shared,
                    has_shared ? 1 : 0, norm_topk_prob,
                    conf_prune_thresh, lda_enabled) != cudaSuccess) {
                return ES_ERR_CUDA;
            }
        }
        return ES_OK;
    }

    int threads = 512;
    size_t smem = (size_t)(num_experts + 32 + (hidden_dim <= 8192 ? hidden_dim : 0)) * sizeof(float);
    if (smem > 48000) {
        if (cudaFuncSetAttribute(moe_topk_f32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
            (void)cudaGetLastError();
            return ES_ERR_CUDA;
        }
    }
    if (es_internal::launch_kernel_pdl(
            moe_topk_f32_kernel, dim3((unsigned)rows, 1, 1), dim3((unsigned)threads, 1, 1), smem, cu_stream,
            (const half*)hidden_f16, (const half*)gate_w_f16, out_expert_ids, out_weights,
            out_shared_gate, (const half*)shared_gate_w_f16,
            hidden_dim, num_experts, top_k, out_stride, append_shared, norm_topk_prob,
            conf_prune_thresh, lda_enabled) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

// 1-CTA PDL-chained MoE-Spec expert budgeting (arXiv:2602.16052).
// Operates in-place on [rows, stride] expert_ids / expert_weights:
// - Pins all top_k routed experts of every root row (r % root_stride == 0),
//   preserving lossless TV==0 exactness for row 0 and all sibling batch roots.
// - Never touches folded shared expert slots (k >= top_k or eid == num_experts).
// - Accumulates total routing weight per expert across rows 0..rows-1 and keeps
//   pinned root experts + highest-weight remaining experts up to budget_b unique
//   routed experts total.
// - Drops pruned slots on non-root rows to (eid = -1, weight = 0.0f) and
//   renormalizes surviving routed weights per row to preserve each row's
//   original routed weight sum.
__global__ __launch_bounds__(256) void moe_spec_budget_f32_kernel(
    int32_t* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    int32_t rows,
    int32_t stride,
    int32_t top_k,
    int32_t num_experts,
    int32_t budget_b,
    int32_t root_stride)
{
    extern __shared__ float sh_raw[];
    float* sh_score = sh_raw;
    uint8_t* sh_keep = reinterpret_cast<uint8_t*>(sh_score + num_experts);

    __shared__ float sh_warp_val[8];
    __shared__ int32_t sh_warp_idx[8];
    __shared__ int32_t sh_pinned_cnt;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < num_experts; e += 256) {
        atomicExch(&sh_score[e], 0.0f);
        sh_keep[e] = 0u;
    }
    if (tid == 0) {
        sh_pinned_cnt = 0;
    }
    __syncthreads();
    es_internal::es_pdl_wait();

    // Pin all routed experts of every request root row (r % root_stride == 0).
    if (tid == 0) {
        int32_t pinned = 0;
        for (int r = 0; r < rows; r += root_stride) {
            const int32_t* r_ids = expert_ids + (int64_t)r * stride;
            for (int k = 0; k < top_k; ++k) {
                int32_t eid = r_ids[k];
                if (eid >= 0 && eid < num_experts && sh_keep[eid] == 0u) {
                    sh_keep[eid] = 2u;
                    ++pinned;
                }
            }
        }
        sh_pinned_cnt = pinned;
    }

    // Accumulate total weight per routed expert across rows 0..rows-1.
    const int total_slots = rows * top_k;
    for (int idx = tid; idx < total_slots; idx += 256) {
        int r = idx / top_k;
        int k = idx - r * top_k;
        int64_t off = (int64_t)r * stride + k;
        int32_t eid = expert_ids[off];
        float w = expert_weights[off];
        if (eid >= 0 && eid < num_experts && w > 0.0f) {
            atomicAdd(&sh_score[eid], w);
        }
    }
    __syncthreads();

    // Greedily keep top remaining non-pinned routed experts up to budget_b.
    const int32_t remaining = (budget_b > sh_pinned_cnt) ? (budget_b - sh_pinned_cnt) : 0;
    for (int iter = 0; iter < remaining; ++iter) {
        float best_val = 0.0f;
        int32_t best_idx = -1;
        for (int e = tid; e < num_experts; e += 256) {
            if (sh_keep[e] == 0u) {
                float sc = sh_score[e];
                if (sc > best_val || (sc > 0.0f && sc == best_val && (best_idx < 0 || e < best_idx))) {
                    best_val = sc;
                    best_idx = e;
                }
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, m);
            if (oi >= 0 && (best_idx < 0 || ov > best_val || (ov == best_val && oi < best_idx))) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp] = best_val;
            sh_warp_idx[warp] = best_idx;
        }
        __syncthreads();

        if (warp == 0) {
            float gv = (lane < 8) ? sh_warp_val[lane] : 0.0f;
            int32_t gi = (lane < 8) ? sh_warp_idx[lane] : -1;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, m);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
                if (oi >= 0 && (gi < 0 || ov > gv || (ov == gv && oi < gi))) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0) {
                if (gi >= 0) {
                    sh_keep[gi] = 1u;
                }
                sh_warp_idx[0] = gi;
            }
        }
        __syncthreads();
        if (sh_warp_idx[0] < 0) {
            break;
        }
    }

    // Prune dropped routed experts on non-root rows (r % root_stride != 0) and renormalize.
    for (int r = tid; r < rows; r += 256) {
        if ((r % root_stride) == 0) {
            continue;
        }
        int32_t* r_ids = expert_ids + (int64_t)r * stride;
        float* r_wts = expert_weights + (int64_t)r * stride;
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int32_t eid = r_ids[k];
            float w = r_wts[k];
            if (eid >= 0 && eid < num_experts) {
                orig_sum += w;
                if (sh_keep[eid] != 0u) {
                    kept_sum += w;
                } else {
                    r_ids[k] = -1;
                    r_wts[k] = 0.0f;
                }
            }
        }
        if (kept_sum > 0.0f && orig_sum > 0.0f && kept_sum != orig_sum) {
            float scale = orig_sum / kept_sum;
            for (int k = 0; k < top_k; ++k) {
                int32_t eid = r_ids[k];
                if (eid >= 0 && eid < num_experts) {
                    r_wts[k] *= scale;
                }
            }
        }
    }

    es_internal::es_pdl_trigger();
}

}  // namespace

extern "C" {

void es_set_moe_lda_enabled(int en) {
    g_moe_lda_enabled.store(en ? 1 : 0, std::memory_order_relaxed);
}

int es_get_moe_lda_enabled(void) {
    return g_moe_lda_enabled.load(std::memory_order_relaxed);
}

es_status_t es_moe_spec_budget_f32(
    int32_t* expert_ids, float* expert_weights, int32_t rows, int32_t stride,
    int32_t top_k, int32_t num_experts, int32_t budget_b, int32_t root_stride,
    es_stream_t stream)
{
    if (!expert_ids || !expert_weights || rows < 0 || stride <= 0 ||
        top_k <= 0 || top_k > stride || num_experts <= 0 || root_stride <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows <= 1 || root_stride == 1 || budget_b <= 0 || budget_b >= num_experts) return ES_OK;
    const int32_t eff_root_stride = (root_stride > rows) ? rows : root_stride;
    const size_t smem_bytes = (size_t)num_experts * (sizeof(float) + sizeof(uint8_t));
    if (smem_bytes > 48000u) return ES_ERR_UNSUPPORTED;
    cudaError_t err = es_internal::launch_kernel_pdl(
        moe_spec_budget_f32_kernel, dim3(1u, 1u, 1u), dim3(256u, 1u, 1u), smem_bytes,
        (cudaStream_t)stream, expert_ids, expert_weights, rows, stride, top_k, num_experts,
        budget_b, eff_root_stride);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_moe_topk_f32(
    const void* hidden_f16, const void* gate_w_f16, int32_t* out_expert_ids,
    float* out_weights, float* out_shared_gate, const void* shared_gate_w_f16,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    float conf_prune_thresh, es_stream_t stream)
{
    return moe_topk_dispatch(hidden_f16, gate_w_f16, out_expert_ids, out_weights,
        out_shared_gate, shared_gate_w_f16, rows, hidden_dim, num_experts, top_k,
        0, 1, conf_prune_thresh, (cudaStream_t)stream);
}

es_status_t es_moe_topk_with_shared_f32(
    const void* hidden_f16, const void* router_w_f16, const void* shared_gate_w_f16,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t norm_topk_prob, es_stream_t stream)
{
    return moe_topk_dispatch(hidden_f16, router_w_f16, out_expert_ids, out_weights,
        out_shared_gate, shared_gate_w_f16, rows, hidden_dim, num_experts, top_k,
        1, norm_topk_prob, 0.0f, (cudaStream_t)stream);
}

}  // extern "C"

namespace es_internal {

void release_moe_route_topk_stream(cudaStream_t s) {
    if (!s) return;
    (void)cudaStreamSynchronize(s);
    cublasHandle_t to_destroy[kEsMaxDevices * kEsMaxStreams];
    int n_destroy = 0;
    {
        auto& tbl = moe_cublas_table();
        std::lock_guard<std::mutex> lock(tbl.mu);
        for (int dev = 0; dev < kEsMaxDevices; ++dev) {
            MoeCublasState* base = tbl.st + dev * kEsMaxStreams;
            for (int i = 0; i < kEsMaxStreams; ++i) {
                if (base[i].valid && base[i].stream == s) {
                    std::lock_guard<std::mutex> slock(base[i].mu);
                    if (base[i].handle && n_destroy < kEsMaxDevices * kEsMaxStreams) {
                        to_destroy[n_destroy++] = base[i].handle;
                    }
                    base[i].handle = nullptr;
                    base[i].stream = nullptr;
                    base[i].valid = false;
                }
            }
        }
    }
    for (int i = 0; i < n_destroy; ++i) {
        cublasDestroy(to_destroy[i]);
    }
}

}  // namespace es_internal
