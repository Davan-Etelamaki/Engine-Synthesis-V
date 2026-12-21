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

struct DFlash2RetiredNode {
    void* ptr = nullptr;
    DFlash2RetiredNode* next = nullptr;
};

struct DFlash2SelectSlot {
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    size_t cap = 0;
};

static DFlash2ChunkTopK* get_dflash2_select_scratch(size_t need_bytes, cudaStream_t stream) {
    constexpr int kMaxDevs = 16;
    constexpr int kMaxStreams = 32;
    if (need_bytes == 0) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void)cudaGetLastError();
        return nullptr;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    static std::mutex s_mu;
    static DFlash2SelectSlot s_slots[kMaxDevs][kMaxStreams];
    static DFlash2RetiredNode* s_retired[kMaxDevs] = {};
    std::lock_guard<std::mutex> lk(s_mu);

    int match = -1;
    int free_idx = -1;
    for (int i = 0; i < kMaxStreams; ++i) {
        if (s_slots[dev][i].valid) {
            if (s_slots[dev][i].stream == stream) {
                match = i;
                break;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }

    const size_t min_bytes = 8u * 7u * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK);
    const size_t alloc_bytes = need_bytes < min_bytes ? min_bytes : need_bytes;

    if (match >= 0) {
        DFlash2SelectSlot& sl = s_slots[dev][match];
        if (sl.ptr != nullptr && sl.cap >= need_bytes) {
            if (capturing) sl.pinned_by_graph = true;
            return reinterpret_cast<DFlash2ChunkTopK*>(sl.ptr);
        }
        if (capturing) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (sl.ptr != nullptr) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(p);
                return nullptr;
            }
            if (sl.pinned_by_graph) {
                s_retired[dev] = new DFlash2RetiredNode{sl.ptr, s_retired[dev]};
            } else {
                (void)cudaFree(sl.ptr);
            }
        }
        sl.ptr = p;
        sl.cap = alloc_bytes;
        sl.pinned_by_graph = false;
        return reinterpret_cast<DFlash2ChunkTopK*>(sl.ptr);
    }

    if (free_idx < 0 || capturing) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    DFlash2SelectSlot& sl = s_slots[dev][free_idx];
    sl.valid = true;
    sl.pinned_by_graph = false;
    sl.stream = stream;
    sl.ptr = p;
    sl.cap = alloc_bytes;
    return reinterpret_cast<DFlash2ChunkTopK*>(sl.ptr);
}

constexpr float DF2_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float df2_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void update_tail_stats(
    float val, float& t_max, float& t_sum1, float& t_sum2)
{
    if (val > t_max) {
        const float sc = (t_max == -INFINITY) ? 0.0f : df2_ex2_approx((t_max - val) * DF2_LOG2E);
        t_sum1 = t_sum1 * sc + 1.0f;
        t_sum2 = t_sum2 * (sc * sc) + 1.0f;
        t_max = val;
    } else if (t_max != -INFINITY) {
        const float e = df2_ex2_approx((val - t_max) * DF2_LOG2E);
        t_sum1 += e;
        t_sum2 += e * e;
    }
}

template <int kNumWarps>
__device__ __forceinline__ void block_reduce_sum2_tid0(
    float v1, float v2, float* s_buf1, float* s_buf2, float& out1, float& out2)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v1 = warp_reduce_sum(v1);
    v2 = warp_reduce_sum(v2);
    if (lane == 0) {
        s_buf1[warp] = v1;
        s_buf2[warp] = v2;
    }
    __syncthreads();
    if (warp == 0) {
        float w1 = (lane < kNumWarps) ? s_buf1[lane] : 0.0f;
        float w2 = (lane < kNumWarps) ? s_buf2[lane] : 0.0f;
        w1 = warp_reduce_sum(w1);
        w2 = warp_reduce_sum(w2);
        if (lane == 0) {
            out1 = w1;
            out2 = w2;
        }
    }
}

__device__ __forceinline__ bool is_better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Merge two descending-sorted 32-element sequences into the exact descending Top-32.
// Lane l holds A[l] in (v, idx) and B[31 - l] in (other_v, other_idx).
__device__ __forceinline__ void warp_bitonic_merge_top32(
    float& v, int32_t& idx, float other_v, int32_t other_idx)
{
    if (is_better_cand(other_v, other_idx, v, idx)) {
        v = other_v;
        idx = other_idx;
    }
    const int lane = (int)(threadIdx.x & 31);
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
        const bool is_lo = ((lane & stride) == 0);
        const bool other_better = is_better_cand(pv, pi, v, idx);
        if (is_lo ? other_better : (!other_better && (pv != v || pi != idx))) {
            v = pv;
            idx = pi;
        }
    }
}

constexpr int   kDFlash2MaxSharedRank   = 512;
constexpr float kDFlash2SiblingMinProb  = 0.15f;
constexpr int   kDFlash2SiblingMaxDepth = 4;

__device__ __forceinline__ void load_hp_shared(
    const __nv_bfloat16* __restrict__ h_row,
    const __nv_bfloat16* __restrict__ pred_row,
    int selector_rank,
    float* s_hp)
{
    const int tid = (int)threadIdx.x;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(pred_row) & 15u) == 0u) &&
        ((selector_rank & 7) == 0);
    if (aligned16) {
        const uint4* h8 = reinterpret_cast<const uint4*>(h_row);
        const uint4* p8 = reinterpret_cast<const uint4*>(pred_row);
        const int n8 = selector_rank >> 3;
        for (int q = tid; q < n8; q += kDFlash2BlockThreads) {
            const uint4 hr = h8[q];
            const uint4 pr = p8[q];
            const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hr);
            const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pr);
            const int r = q << 3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 hf = __bfloat1622float2(hp[j]);
                const float2 pf = __bfloat1622float2(pp[j]);
                s_hp[r + j * 2 + 0] = hf.x * pf.x;
                s_hp[r + j * 2 + 1] = hf.y * pf.y;
            }
        }
        return;
    }
    const bool aligned8 =
        ((reinterpret_cast<uintptr_t>(h_row) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(pred_row) & 7u) == 0u) &&
        ((selector_rank & 3) == 0);
    if (aligned8) {
        const uint2* h4 = reinterpret_cast<const uint2*>(h_row);
        const uint2* p4 = reinterpret_cast<const uint2*>(pred_row);
        const int n4 = selector_rank >> 2;
        for (int q = tid; q < n4; q += kDFlash2BlockThreads) {
            const uint2 hr = h4[q];
            const uint2 pr = p4[q];
            const float2 hf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr.x));
            const float2 hf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr.y));
            const float2 pf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pr.x));
            const float2 pf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pr.y));
            const int r = q << 2;
            s_hp[r + 0] = hf0.x * pf0.x;
            s_hp[r + 1] = hf0.y * pf0.y;
            s_hp[r + 2] = hf1.x * pf1.x;
            s_hp[r + 3] = hf1.y * pf1.y;
        }
    } else {
        for (int r = tid; r < selector_rank; r += kDFlash2BlockThreads) {
            s_hp[r] = bf16_to_f32(h_row[r]) * bf16_to_f32(pred_row[r]);
        }
    }
}

__device__ __forceinline__ void score_candidates_warp_parallel(
    bool use_cb,
    bool use_shp,
    const __nv_bfloat16* __restrict__ h_row,
    const __nv_bfloat16* __restrict__ pred_row,
    const __nv_bfloat16* __restrict__ succ_cb,
    const float* s_hp,
    const float* s_vals,
    const int32_t* s_idxs,
    int eff_k,
    int full_vocab_size,
    int selector_rank,
    float* s_adj_logit)
{
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const bool rank_div8 = ((selector_rank & 7) == 0);
    const bool rank_div4 = ((selector_rank & 3) == 0);

    for (int i = warp; i < eff_k; i += kNumWarps) {
        const int32_t cand = s_idxs[i];
        float delta = 0.0f;
        if (use_cb && cand >= 0 && cand < full_vocab_size) {
            const __nv_bfloat16* succ_row = succ_cb + (int64_t)cand * (int64_t)selector_rank;
            float part = 0.0f;
            if (use_shp && rank_div8 && ((reinterpret_cast<uintptr_t>(succ_row) & 15u) == 0u)) {
                const uint4* s8 = reinterpret_cast<const uint4*>(succ_row);
                const int n8 = selector_rank >> 3;
                for (int q = lane; q < n8; q += 32) {
                    const uint4 sr = s8[q];
                    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sr);
                    const int r = q << 3;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 sf = __bfloat1622float2(sp[j]);
                        part = fmaf(s_hp[r + j * 2 + 0], sf.x, part);
                        part = fmaf(s_hp[r + j * 2 + 1], sf.y, part);
                    }
                }
            } else if (use_shp && rank_div4 && ((reinterpret_cast<uintptr_t>(succ_row) & 7u) == 0u)) {
                const uint2* s4 = reinterpret_cast<const uint2*>(succ_row);
                const int n4 = selector_rank >> 2;
                for (int q = lane; q < n4; q += 32) {
                    const uint2 sr = s4[q];
                    const float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.x));
                    const float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.y));
                    const int r = q << 2;
                    part = fmaf(s_hp[r + 0], sf0.x, part);
                    part = fmaf(s_hp[r + 1], sf0.y, part);
                    part = fmaf(s_hp[r + 2], sf1.x, part);
                    part = fmaf(s_hp[r + 3], sf1.y, part);
                }
            } else {
                for (int r = lane; r < selector_rank; r += 32) {
                    const float hp = use_shp
                        ? s_hp[r]
                        : (bf16_to_f32(h_row[r]) * bf16_to_f32(pred_row[r]));
                    part = fmaf(hp, bf16_to_f32(succ_row[r]), part);
                }
            }
            delta = warp_reduce_sum(part);
        }
        if (lane == 0) {
            s_adj_logit[i] = (cand >= 0 && cand < full_vocab_size) ? (s_vals[i] + delta) : -INFINITY;
        }
    }
}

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
    es_internal::es_pdl_wait();

    const int chunk = (int)blockIdx.x;
    const int p_idx = (int)blockIdx.y;
    const int b     = (int)blockIdx.z;
    const int tid   = (int)threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int n_draft = block_size - 1;

    __shared__ float   s_wval[kNumWarps][kDFlash2MaxTopK];
    __shared__ int32_t s_widx[kNumWarps][kDFlash2MaxTopK];
    __shared__ float   s_topk_val[kDFlash2MaxTopK];
    __shared__ int32_t s_topk_idx[kDFlash2MaxTopK];
    __shared__ float   s_reduce[kNumWarps];
    __shared__ float   s_reduce2[kNumWarps];
    __shared__ int32_t s_valid_cnt;

    if (b < bsz && p_idx < n_draft && chunk < kDFlash2SelectChunks) {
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
        } else {
            const int64_t row_idx = has_root_row
                ? ((int64_t)b * (int64_t)block_size + (int64_t)(p_idx + 1))
                : ((int64_t)b * (int64_t)n_draft + (int64_t)p_idx);
            const T* row_logits = logits + row_idx * (int64_t)vocab_size;

            s_wval[warp][lane] = -INFINITY;
            s_widx[warp][lane] = INT32_MAX;
            __syncwarp();

            float warp_kth_val = -INFINITY;
            int32_t warp_kth_idx = INT32_MAX;

            const int slice_len = v_end - v_start;
            const bool cache_regs = (slice_len <= 4 * kDFlash2BlockThreads);
            float reg_val[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            int32_t reg_idx[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

            auto push_warp_cand = [&](float val, int32_t v, bool ok) {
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
            };

            if (cache_regs) {
                const T* slice_ptr = row_logits + v_start;
                if constexpr (sizeof(T) == 2) {
                    if ((slice_len & 3) == 0 && ((reinterpret_cast<uintptr_t>(slice_ptr) & 7u) == 0u)) {
                        const bool valid_vec = ((tid << 2) < slice_len);
                        float fv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                        if (valid_vec) {
                            const uint2 raw = reinterpret_cast<const uint2*>(slice_ptr)[tid];
                            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                            fv[0] = f0.x; fv[1] = f0.y; fv[2] = f1.x; fv[3] = f1.y;
                        }
                        const int v0 = v_start + (tid << 2);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const bool ok = valid_vec && isfinite(fv[q]);
                            const float val = ok ? fv[q] : -INFINITY;
                            const int32_t v = v0 + q;
                            reg_val[q] = val; reg_idx[q] = ok ? v : INT32_MAX;
                            push_warp_cand(val, v, ok);
                        }
                    } else {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int off = tid + q * kDFlash2BlockThreads;
                            const int v = v_start + off;
                            const bool valid = (off < slice_len);
                            const float raw_val = valid ? load_logit_f32(row_logits, v) : -INFINITY;
                            const bool ok = valid && isfinite(raw_val);
                            const float val = ok ? raw_val : -INFINITY;
                            reg_val[q] = val; reg_idx[q] = ok ? v : INT32_MAX;
                            push_warp_cand(val, v, ok);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int off = tid + q * kDFlash2BlockThreads;
                        const int v = v_start + off;
                        const bool valid = (off < slice_len);
                        const float raw_val = valid ? load_logit_f32(row_logits, v) : -INFINITY;
                        const bool ok = valid && isfinite(raw_val);
                        const float val = ok ? raw_val : -INFINITY;
                        reg_val[q] = val; reg_idx[q] = ok ? v : INT32_MAX;
                        push_warp_cand(val, v, ok);
                    }
                }
            } else {
                const T* slice_ptr = row_logits + v_start;
                if constexpr (sizeof(T) == 2) {
                    if ((reinterpret_cast<uintptr_t>(slice_ptr) & 15u) == 0u) {
                        const int vec_elems = slice_len & ~7;
                        const int vec_count = vec_elems >> 3;
                        const int vec_iter_end = ((vec_count + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads) * kDFlash2BlockThreads;
                        const uint4* vec_ptr = reinterpret_cast<const uint4*>(slice_ptr);
                        for (int vi = tid; vi < vec_iter_end; vi += kDFlash2BlockThreads) {
                            const bool valid_vec = (vi < vec_count);
                            float fv[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
                            if (valid_vec) {
                                const uint4 raw = vec_ptr[vi];
                                const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                                const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                                const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
                                const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
                                fv[0] = f0.x; fv[1] = f0.y; fv[2] = f1.x; fv[3] = f1.y;
                                fv[4] = f2.x; fv[5] = f2.y; fv[6] = f3.x; fv[7] = f3.y;
                            }
                            const int v0 = v_start + (vi << 3);
                            #pragma unroll
                            for (int q = 0; q < 8; ++q) {
                                const bool ok = valid_vec && isfinite(fv[q]);
                                push_warp_cand(ok ? fv[q] : -INFINITY, v0 + q, ok);
                            }
                        }
                        if (vec_elems < slice_len) {
                            const int tail_len = slice_len - vec_elems;
                            const int tail_iter_end = ((tail_len + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads) * kDFlash2BlockThreads;
                            for (int t = tid; t < tail_iter_end; t += kDFlash2BlockThreads) {
                                const int v = v_start + vec_elems + t;
                                const bool valid = (t < tail_len);
                                const float raw_val = valid ? load_logit_f32(row_logits, v) : -INFINITY;
                                const bool ok = valid && isfinite(raw_val);
                                push_warp_cand(ok ? raw_val : -INFINITY, v, ok);
                            }
                        }
                    } else {
                        const int iter_end = ((slice_len + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads) * kDFlash2BlockThreads;
                        for (int off = tid; off < iter_end; off += kDFlash2BlockThreads) {
                            const int v = v_start + off;
                            const bool valid = (off < slice_len);
                            const float raw_val = valid ? load_logit_f32(row_logits, v) : -INFINITY;
                            const bool ok = valid && isfinite(raw_val);
                            push_warp_cand(ok ? raw_val : -INFINITY, v, ok);
                        }
                    }
                } else {
                    const int iter_end = ((slice_len + kDFlash2BlockThreads - 1) / kDFlash2BlockThreads) * kDFlash2BlockThreads;
                    for (int off = tid; off < iter_end; off += kDFlash2BlockThreads) {
                        const int v = v_start + off;
                        const bool valid = (off < slice_len);
                        const float raw_val = valid ? load_logit_f32(row_logits, v) : -INFINITY;
                        const bool ok = valid && isfinite(raw_val);
                        push_warp_cand(ok ? raw_val : -INFINITY, v, ok);
                    }
                }
            }
            __syncthreads();

            // Parallel 3-round bitonic tree merge across all 8 warps
            const int rev_lane = 31 - lane;
            float mv = s_wval[warp][lane];
            int32_t mi = s_widx[warp][lane];
            if (warp < 4) {
                warp_bitonic_merge_top32(mv, mi, s_wval[warp + 4][rev_lane], s_widx[warp + 4][rev_lane]);
                s_wval[warp][lane] = mv; s_widx[warp][lane] = mi;
            }
            __syncthreads();
            if (warp < 2) {
                warp_bitonic_merge_top32(mv, mi, s_wval[warp + 2][rev_lane], s_widx[warp + 2][rev_lane]);
                s_wval[warp][lane] = mv; s_widx[warp][lane] = mi;
            }
            __syncthreads();
            if (warp == 0) {
                warp_bitonic_merge_top32(mv, mi, s_wval[1][rev_lane], s_widx[1][rev_lane]);
                if (lane < eff_k) { s_topk_val[lane] = mv; s_topk_idx[lane] = mi; }
                const unsigned valid_mask = __ballot_sync(0xFFFFFFFFu, lane < eff_k && mi != INT32_MAX);
                if (lane == 0) s_valid_cnt = __popc(valid_mask);
            }
            __syncthreads();

            const int local_cnt = (int)s_valid_cnt;
            const float kth_val = (local_cnt == eff_k) ? s_topk_val[eff_k - 1] : -INFINITY;
            const int32_t kth_idx = (local_cnt == eff_k) ? s_topk_idx[eff_k - 1] : INT32_MAX;
            float t_max = -INFINITY, t_sum1 = 0.0f, t_sum2 = 0.0f;

            if (local_cnt == eff_k) {
                if (cache_regs) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int32_t v = reg_idx[q];
                        if (v != INT32_MAX && is_better_cand(kth_val, kth_idx, reg_val[q], v)) {
                            update_tail_stats(reg_val[q], t_max, t_sum1, t_sum2);
                        }
                    }
                } else {
                    const T* slice_ptr = row_logits + v_start;
                    if constexpr (sizeof(T) == 2) {
                        if ((reinterpret_cast<uintptr_t>(slice_ptr) & 15u) == 0u) {
                            const int vec_elems = slice_len & ~7;
                            const int vec_count = vec_elems >> 3;
                            const uint4* vec_ptr = reinterpret_cast<const uint4*>(slice_ptr);
                            for (int vi = tid; vi < vec_count; vi += kDFlash2BlockThreads) {
                                const uint4 raw = vec_ptr[vi];
                                const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
                                const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
                                const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
                                const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
                                const float fv[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
                                const int v0 = v_start + (vi << 3);
                                #pragma unroll
                                for (int q = 0; q < 8; ++q) {
                                    if (isfinite(fv[q]) && is_better_cand(kth_val, kth_idx, fv[q], v0 + q)) {
                                        update_tail_stats(fv[q], t_max, t_sum1, t_sum2);
                                    }
                                }
                            }
                            for (int v = v_start + vec_elems + tid; v < v_end; v += kDFlash2BlockThreads) {
                                const float raw_val = load_logit_f32(row_logits, v);
                                if (isfinite(raw_val) && is_better_cand(kth_val, kth_idx, raw_val, v)) {
                                    update_tail_stats(raw_val, t_max, t_sum1, t_sum2);
                                }
                            }
                        } else {
                            for (int v = v_start + tid; v < v_end; v += kDFlash2BlockThreads) {
                                const float raw_val = load_logit_f32(row_logits, v);
                                if (isfinite(raw_val) && is_better_cand(kth_val, kth_idx, raw_val, v)) {
                                    update_tail_stats(raw_val, t_max, t_sum1, t_sum2);
                                }
                            }
                        }
                    } else {
                        for (int v = v_start + tid; v < v_end; v += kDFlash2BlockThreads) {
                            const float raw_val = load_logit_f32(row_logits, v);
                            if (isfinite(raw_val) && is_better_cand(kth_val, kth_idx, raw_val, v)) {
                                update_tail_stats(raw_val, t_max, t_sum1, t_sum2);
                            }
                        }
                    }
                }
            }

            const float chunk_m_tail = block_reduce_max<kNumWarps>(t_max, s_reduce);
            float scaled_sum1 = 0.0f;
            float scaled_sum2 = 0.0f;
            if (t_max != -INFINITY && chunk_m_tail != -INFINITY) {
                const float sc = df2_ex2_approx((t_max - chunk_m_tail) * DF2_LOG2E);
                scaled_sum1 = t_sum1 * sc;
                scaled_sum2 = t_sum2 * (sc * sc);
            }
            float chunk_sum1 = 0.0f, chunk_sum2 = 0.0f;
            block_reduce_sum2_tid0<kNumWarps>(scaled_sum1, scaled_sum2, s_reduce, s_reduce2, chunk_sum1, chunk_sum2);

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
    }

    es_internal::es_pdl_trigger();
}

// Parallel Stage-2a: merges all 32 chunk Top-K lists and exact tail stats for every
// (b, p_idx) position concurrently using warp-level bitonic Top-32 merge networks,
// then writes the vocab-mapped merged Top-K + tail triple into chunks[0].
__global__ __launch_bounds__(kDFlash2BlockThreads) void dflash2_select_merge_stage2a_kernel(
    DFlash2ChunkTopK* __restrict__ scratch,
    const int32_t* __restrict__ vocab_map,
    int bsz,
    int block_size,
    int short_vocab_size,
    int top_k)
{
    static_assert(kDFlash2SelectChunks == 32, "Stage-2a expects 32 chunks");
    static_assert(kDFlash2BlockThreads == 256, "Stage-2a expects 256 threads (8 warps)");
    constexpr int kNumWarps = kDFlash2BlockThreads / 32;

    es_internal::es_pdl_wait();

    const int p_idx   = (int)blockIdx.x;
    const int b       = (int)blockIdx.y;
    const int tid     = (int)threadIdx.x;
    const int lane    = tid & 31;
    const int warp    = tid >> 5;
    const int n_draft = block_size - 1;

    __shared__ float   s_wval[kNumWarps][32];
    __shared__ int32_t s_widx[kNumWarps][32];
    __shared__ float   s_topk_val[kDFlash2MaxTopK];
    __shared__ int32_t s_topk_idx[kDFlash2MaxTopK];
    __shared__ float   s_reduce[kNumWarps];
    __shared__ float   s_reduce2[kNumWarps];
    __shared__ int32_t s_global_cnt;

    if (b < bsz && p_idx < n_draft) {
        const int eff_k = (top_k < short_vocab_size) ? top_k : short_vocab_size;
        const int total_cands = kDFlash2SelectChunks * eff_k;
        const int rev_lane = 31 - lane;

        DFlash2ChunkTopK* chunks = scratch +
            ((int64_t)b * (int64_t)n_draft + (int64_t)p_idx) * (int64_t)kDFlash2SelectChunks;

        // 1. Each of the 8 warps merges 4 sorted chunks via 32-lane bitonic Top-32 merge
        const int c0 = warp * 4;
        float v = -INFINITY;
        int32_t idx = INT32_MAX;
        if (lane < chunks[c0].count) {
            const float rv = chunks[c0].vals[lane];
            const int32_t ri = chunks[c0].idxs[lane];
            if (ri != INT32_MAX && isfinite(rv)) {
                v = rv;
                idx = ri;
            }
        }
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            const int ck = c0 + k;
            float ov = -INFINITY;
            int32_t oi = INT32_MAX;
            if (rev_lane < chunks[ck].count) {
                const float rv = chunks[ck].vals[rev_lane];
                const int32_t ri = chunks[ck].idxs[rev_lane];
                if (ri != INT32_MAX && isfinite(rv)) {
                    ov = rv;
                    oi = ri;
                }
            }
            warp_bitonic_merge_top32(v, idx, ov, oi);
        }
        s_wval[warp][lane] = v;
        s_widx[warp][lane] = idx;
        __syncthreads();

        // 2. Tree-reduce 8 warp Top-32 lists -> exact global Top-K in 3 bitonic rounds
        if (warp < 4) {
            warp_bitonic_merge_top32(v, idx, s_wval[warp + 4][rev_lane], s_widx[warp + 4][rev_lane]);
            s_wval[warp][lane] = v;
            s_widx[warp][lane] = idx;
        }
        __syncthreads();

        if (warp < 2) {
            warp_bitonic_merge_top32(v, idx, s_wval[warp + 2][rev_lane], s_widx[warp + 2][rev_lane]);
            s_wval[warp][lane] = v;
            s_widx[warp][lane] = idx;
        }
        __syncthreads();

        if (warp == 0) {
            warp_bitonic_merge_top32(v, idx, s_wval[1][rev_lane], s_widx[1][rev_lane]);
            if (lane < eff_k) {
                s_topk_val[lane] = v;
                s_topk_idx[lane] = idx;
            }
            const unsigned valid_mask = __ballot_sync(0xFFFFFFFFu, lane < eff_k && idx != INT32_MAX);
            if (lane == 0) {
                s_global_cnt = __popc(valid_mask);
            }
        }
        __syncthreads();

        // 3. Fold all non-selected chunk candidates + chunk tail triples into exact global tail
        const int global_cnt = (int)s_global_cnt;
        const float global_kth_val = (global_cnt == eff_k) ? s_topk_val[eff_k - 1] : -INFINITY;
        const int32_t global_kth_idx = (global_cnt == eff_k) ? s_topk_idx[eff_k - 1] : INT32_MAX;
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
                // Chunks partition [0, vocab_size) disjointly, so a candidate is in the tail
                // iff it is strictly worse than the eff_k-th global element under is_better_cand.
                if (is_better_cand(global_kth_val, global_kth_idx, val, tok)) {
                    update_tail_stats(val, t_max, t_sum1, t_sum2);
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
                    const float sc = df2_ex2_approx((t_max - cm) * DF2_LOG2E);
                    t_sum1 = t_sum1 * sc + cs1;
                    t_sum2 = t_sum2 * (sc * sc) + cs2;
                    t_max = cm;
                } else {
                    const float sc = df2_ex2_approx((cm - t_max) * DF2_LOG2E);
                    t_sum1 += cs1 * sc;
                    t_sum2 += cs2 * (sc * sc);
                }
            }
        }

        const float global_m_tail = block_reduce_max<kNumWarps>(t_max, s_reduce);
        float scaled_sum1 = 0.0f;
        float scaled_sum2 = 0.0f;
        if (t_max != -INFINITY && global_m_tail != -INFINITY) {
            const float sc = df2_ex2_approx((t_max - global_m_tail) * DF2_LOG2E);
            scaled_sum1 = t_sum1 * sc;
            scaled_sum2 = t_sum2 * (sc * sc);
        }
        float total_tail_sum1 = 0.0f, total_tail_sum2 = 0.0f;
        block_reduce_sum2_tid0<kNumWarps>(
            scaled_sum1, scaled_sum2, s_reduce, s_reduce2, total_tail_sum1, total_tail_sum2);

        // All reads from chunks[0..31] completed before block_reduce_sum2_tid0's __syncthreads().
        if (tid < eff_k) {
            chunks[0].vals[tid] = s_topk_val[tid];
            const int32_t c = s_topk_idx[tid];
            chunks[0].idxs[tid] = (vocab_map != nullptr)
                ? ((c >= 0 && c < short_vocab_size) ? vocab_map[c] : INT32_MAX)
                : ((short_vocab_size == 98688 && c >= 98304 && c != INT32_MAX) ? (c + 149632) : c);
        }
        if (tid == 0) {
            chunks[0].tail_m = global_m_tail;
            chunks[0].tail_sum1 = total_tail_sum1;
            chunks[0].tail_sum2 = total_tail_sum2;
            chunks[0].count = global_cnt;
        }
    }

    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(kDFlash2BlockThreads, 1) void dflash2_select_chain_stage2_kernel(
    const DFlash2ChunkTopK* __restrict__ scratch,
    const __nv_bfloat16* __restrict__ proj_hidden,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const int32_t* __restrict__ root_tokens,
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
    es_internal::es_pdl_wait();

    const int b    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (b >= bsz) {
        return;
    }

    __shared__ float   s_hp[kDFlash2MaxSharedRank];
    __shared__ float   s_topk_val[kDFlash2MaxTopK];
    __shared__ int32_t s_topk_idx[kDFlash2MaxTopK];
    __shared__ float   s_adj_logit[kDFlash2MaxTopK];
    __shared__ int32_t s_prev_tok;

    const int eff_k = (top_k < short_vocab_size) ? top_k : short_vocab_size;
    const int n_draft = block_size - 1;

    if (tid == 0) {
        s_prev_tok = root_tokens[b];
    }
    __syncthreads();

    for (int pos = 1; pos < block_size; ++pos) {
        const int p_idx = pos - 1;
        const DFlash2ChunkTopK* merged = scratch +
            ((int64_t)b * (int64_t)n_draft + (int64_t)p_idx) * (int64_t)kDFlash2SelectChunks;

        if (tid < eff_k) {
            s_topk_val[tid] = merged->vals[tid];
            s_topk_idx[tid] = merged->idxs[tid];
        }

        const int32_t prev_tok = s_prev_tok;
        const bool use_cb = (proj_hidden != nullptr && pred_cb != nullptr && succ_cb != nullptr &&
                             selector_rank > 0 && prev_tok >= 0 && prev_tok < full_vocab_size);
        const bool use_shp = use_cb && (selector_rank <= kDFlash2MaxSharedRank);
        const __nv_bfloat16* h_row = use_cb
            ? (proj_hidden + ((int64_t)b * (int64_t)block_size + (int64_t)pos) * (int64_t)selector_rank)
            : nullptr;
        const __nv_bfloat16* pred_row = use_cb
            ? (pred_cb + (int64_t)prev_tok * (int64_t)selector_rank)
            : nullptr;

        if (use_shp) {
            load_hp_shared(h_row, pred_row, selector_rank, s_hp);
        }
        __syncthreads();

        score_candidates_warp_parallel(
            use_cb, use_shp, h_row, pred_row, succ_cb, s_hp,
            s_topk_val, s_topk_idx, eff_k, full_vocab_size, selector_rank, s_adj_logit);
        __syncthreads();

        // Warp 0 computes exact softmax, argmax (tie-break by smaller token ID), and sum_sq
        if (warp == 0) {
            const float tail_m = merged->tail_m;
            const float tail_s1 = merged->tail_sum1;
            const float tail_s2 = merged->tail_sum2;
            const float tail_lse = (tail_s1 > 0.0f && tail_m != -INFINITY)
                                       ? (tail_m + logf(tail_s1))
                                       : -INFINITY;

            const float adj = (lane < eff_k) ? s_adj_logit[lane] : -INFINITY;
            const int32_t tok = (lane < eff_k) ? s_topk_idx[lane] : INT32_MAX;

            float bv = adj;
            int32_t bt = tok;
            int bi = (lane < eff_k) ? lane : eff_k;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, bt, off);
                const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (is_better_cand(ov, ot, bv, bt) || (ov == bv && ot == bt && oi < bi)) {
                    bv = ov;
                    bt = ot;
                    bi = oi;
                }
            }
            const int best_i = (bi < eff_k) ? bi : 0;

            const float m_adj = fmaxf(bv, tail_lse);
            const bool m_fin = isfinite(m_adj);
            const float e = (lane < eff_k && isfinite(adj) && m_fin) ? df2_ex2_approx((adj - m_adj) * DF2_LOG2E) : 0.0f;
            float z = warp_reduce_sum(e);
            if (tail_lse != -INFINITY && m_fin) {
                z += df2_ex2_approx((tail_lse - m_adj) * DF2_LOG2E);
            }
            const float inv_z = (z > 0.0f) ? __fdividef(1.0f, z) : 0.0f;
            const float p = e * inv_z;
            float sum_sq = warp_reduce_sum(p * p);
            const float best_prob = __shfl_sync(0xFFFFFFFFu, p, best_i);

            if (lane == 0) {
                if (tail_m != -INFINITY && tail_s2 > 0.0f && m_fin) {
                    const float sc = df2_ex2_approx((tail_m - m_adj) * DF2_LOG2E) * inv_z;
                    sum_sq += tail_s2 * (sc * sc);
                }
                const int out_off = b * n_draft + p_idx;
                const int32_t raw_tok = s_topk_idx[best_i];
                const int32_t safe_tok = (raw_tok >= 0 && raw_tok < full_vocab_size) ? raw_tok : 0;
                out_tokens[out_off] = safe_tok;
                if (out_probs != nullptr)  out_probs[out_off]  = (raw_tok >= 0 && raw_tok < full_vocab_size) ? best_prob : 0.0f;
                if (out_sum_sq != nullptr) out_sum_sq[out_off] = sum_sq;
                s_prev_tok = safe_tok;
            }
        }
        __syncthreads();
    }
    es_internal::es_pdl_trigger();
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
    float* s_hp,
    float* s_adj_logit,
    float* s_cond_prob)
{
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const bool use_cb = (proj_hidden != nullptr && pred_cb != nullptr && succ_cb != nullptr &&
                         selector_rank > 0 && prev_tok >= 0 && prev_tok < full_vocab_size);
    const bool use_shp = use_cb && (selector_rank <= kDFlash2MaxSharedRank);
    const __nv_bfloat16* h_row = use_cb
        ? (proj_hidden + (int64_t)next_pos * (int64_t)selector_rank)
        : nullptr;
    const __nv_bfloat16* pred_row = use_cb
        ? (pred_cb + (int64_t)prev_tok * (int64_t)selector_rank)
        : nullptr;

    if (use_shp) {
        load_hp_shared(h_row, pred_row, selector_rank, s_hp);
    }
    __syncthreads();

    score_candidates_warp_parallel(
        use_cb, use_shp, h_row, pred_row, succ_cb, s_hp,
        s_vals, s_idxs, eff_k, full_vocab_size, selector_rank, s_adj_logit);
    __syncthreads();

    if (warp == 0) {
        const float adj = (lane < eff_k) ? s_adj_logit[lane] : -INFINITY;
        const float m_adj = fmaxf(warp_reduce_max(adj), tail_lse);
        const bool m_fin = isfinite(m_adj);
        const float e = (lane < eff_k && isfinite(adj) && m_fin) ? df2_ex2_approx((adj - m_adj) * DF2_LOG2E) : 0.0f;
        float z = warp_reduce_sum(e);
        if (tail_lse != -INFINITY && m_fin) {
            z += df2_ex2_approx((tail_lse - m_adj) * DF2_LOG2E);
        }
        const float inv_z = (z > 0.0f) ? __fdividef(1.0f, z) : 0.0f;
        if (lane < eff_k) {
            s_cond_prob[lane] = e * inv_z;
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
    es_internal::es_pdl_wait();

    const int tid  = (int)threadIdx.x;

    __shared__ float   s_hp[kDFlash2MaxSharedRank];
    __shared__ float   s_pos_val[kDFlash2MaxTreeBlock][kDFlash2MaxTopK];
    __shared__ int32_t s_pos_idx[kDFlash2MaxTreeBlock][kDFlash2MaxTopK];
    __shared__ float   s_pos_tail_lse[kDFlash2MaxTreeBlock];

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
    const int n_draft = block_size - 1;

    // Step 1: Load Stage-2a merged Top-K + exact tail_lse for every draft position in parallel
    const int total_pos_k = n_draft * eff_k;
    for (int flat = tid; flat < total_pos_k; flat += kDFlash2BlockThreads) {
        const int p_idx = flat / eff_k;
        const int i = flat - p_idx * eff_k;
        const DFlash2ChunkTopK* merged = scratch + (int64_t)p_idx * (int64_t)kDFlash2SelectChunks;
        s_pos_val[p_idx + 1][i] = merged->vals[i];
        s_pos_idx[p_idx + 1][i] = merged->idxs[i];
    }
    if (tid < n_draft) {
        const DFlash2ChunkTopK* merged = scratch + (int64_t)tid * (int64_t)kDFlash2SelectChunks;
        const float tm = merged->tail_m;
        const float ts1 = merged->tail_sum1;
        s_pos_tail_lse[tid + 1] = (ts1 > 0.0f && tm != -INFINITY) ? (tm + logf(ts1)) : -INFINITY;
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
            s_hp, s_adj_logit, s_cond_prob);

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
                s_hp, s_adj_logit, s_cond_prob);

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
    const int final_count = s_n_nodes;
    if (tid < final_count) {
        out_tokens[tid]  = s_tree_tok[tid];
        out_parents[tid] = s_tree_par[tid];
        if (out_scores != nullptr) {
            out_scores[tid] = s_tree_scr[tid];
        }
    }
    if (tid == 0 && out_count != nullptr) {
        *out_count = final_count;
    }
    es_internal::es_pdl_trigger();
}


}  // namespace

// ============================================================================
// Extern "C" Launch Entry Points
// ============================================================================

extern "C" int es_dflash2_select_chain_bf16(
    const float* logits_f32, const void* proj_hidden, const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, int32_t* out_tokens, float* out_probs, float* out_sum_sq,
    int bsz, int block_size, int vocab_size, int selector_rank, int top_k, es_stream_t stream)
{
    if (logits_f32 == nullptr || root_tokens == nullptr || out_tokens == nullptr ||
        bsz <= 0 || block_size < 2 || vocab_size <= 0 || top_k <= 0 || top_k > kDFlash2MaxTopK) {
        return (int)cudaErrorInvalidValue;
    }
    const int n_draft = block_size - 1;
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    DFlash2ChunkTopK* scratch = get_dflash2_select_scratch(
        (size_t)bsz * (size_t)n_draft * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK), cu_stream);
    if (scratch == nullptr) return (int)cudaErrorMemoryAllocation;

    const dim3 block(kDFlash2BlockThreads);
    cudaError_t err = es_internal::launch_kernel_pdl(
        dflash2_select_chain_stage1_kernel<float>, dim3(kDFlash2SelectChunks, n_draft, bsz), block, 0, cu_stream,
        logits_f32, scratch, bsz, block_size, vocab_size, top_k, 1);
    if (err != cudaSuccess) return (int)err;
    err = es_internal::launch_kernel_pdl(
        dflash2_select_merge_stage2a_kernel, dim3(n_draft, bsz), block, 0, cu_stream,
        scratch, static_cast<const int32_t*>(nullptr), bsz, block_size, vocab_size, top_k);
    if (err != cudaSuccess) return (int)err;
    return (int)es_internal::launch_kernel_pdl(
        dflash2_select_chain_stage2_kernel, dim3(bsz), block, 0, cu_stream,
        scratch, reinterpret_cast<const __nv_bfloat16*>(proj_hidden),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb), reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        root_tokens, out_tokens, out_probs, out_sum_sq,
        bsz, block_size, vocab_size, vocab_size, selector_rank, top_k);
}

extern "C" int es_dflash2_select_chain_f16_mapped(
    const void* logits_f16, const void* proj_hidden, const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, const int32_t* vocab_map, int32_t* out_tokens, float* out_probs,
    float* out_sum_sq, int bsz, int block_size, int short_vocab_size, int full_vocab_size,
    int selector_rank, int top_k, int has_root_row, void* scratch_buf, es_stream_t stream)
{
    if (logits_f16 == nullptr || root_tokens == nullptr || out_tokens == nullptr ||
        bsz <= 0 || block_size < 2 || short_vocab_size <= 0 || full_vocab_size < short_vocab_size ||
        top_k <= 0 || top_k > kDFlash2MaxTopK) return (int)cudaErrorInvalidValue;
    const int n_draft = block_size - 1;
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    DFlash2ChunkTopK* scratch = reinterpret_cast<DFlash2ChunkTopK*>(scratch_buf);
    if (scratch == nullptr) {
        scratch = get_dflash2_select_scratch(
            (size_t)bsz * (size_t)n_draft * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK), cu_stream);
        if (scratch == nullptr) return (int)cudaErrorMemoryAllocation;
    }
    const dim3 block(kDFlash2BlockThreads);
    cudaError_t err = es_internal::launch_kernel_pdl(
        dflash2_select_chain_stage1_kernel<half>, dim3(kDFlash2SelectChunks, n_draft, bsz), block, 0, cu_stream,
        reinterpret_cast<const half*>(logits_f16), scratch,
        bsz, block_size, short_vocab_size, top_k, has_root_row ? 1 : 0);
    if (err != cudaSuccess) return (int)err;
    err = es_internal::launch_kernel_pdl(
        dflash2_select_merge_stage2a_kernel, dim3(n_draft, bsz), block, 0, cu_stream,
        scratch, vocab_map, bsz, block_size, short_vocab_size, top_k);
    if (err != cudaSuccess) return (int)err;
    return (int)es_internal::launch_kernel_pdl(
        dflash2_select_chain_stage2_kernel, dim3(bsz), block, 0, cu_stream,
        scratch, reinterpret_cast<const __nv_bfloat16*>(proj_hidden),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb), reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        root_tokens, out_tokens, out_probs, out_sum_sq,
        bsz, block_size, short_vocab_size, full_vocab_size, selector_rank, top_k);
}

extern "C" int es_dflash2_select_chain_f16(
    const void* logits_f16, const void* proj_hidden, const void* pred_cb, const void* succ_cb,
    const int32_t* root_tokens, int32_t* out_tokens, float* out_probs, float* out_sum_sq,
    int bsz, int block_size, int vocab_size, int selector_rank, int top_k, int has_root_row,
    void* scratch_buf, es_stream_t stream)
{
    return es_dflash2_select_chain_f16_mapped(
        logits_f16, proj_hidden, pred_cb, succ_cb, root_tokens, nullptr,
        out_tokens, out_probs, out_sum_sq, bsz, block_size, vocab_size, vocab_size,
        selector_rank, top_k, has_root_row, scratch_buf, stream);
}


extern "C" int es_dflash2_select_tree_bf16(
    const float* logits_f32, const void* proj_hidden, const void* pred_cb, const void* succ_cb,
    int32_t root_token, int32_t* out_tokens, int32_t* out_parents, float* out_scores, int* out_count,
    int block_size, int vocab_size, int selector_rank, int top_k, int max_nodes, int branch_factor,
    es_stream_t stream)
{
    if (logits_f32 == nullptr || out_tokens == nullptr || out_parents == nullptr ||
        block_size < 2 || block_size > kDFlash2MaxTreeBlock || vocab_size <= 0 ||
        top_k <= 0 || top_k > kDFlash2MaxTopK || max_nodes <= 0 || max_nodes > kDFlash2MaxTreeNodes ||
        branch_factor <= 0) return (int)cudaErrorInvalidValue;
    const int n_draft = block_size - 1;
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    DFlash2ChunkTopK* scratch = get_dflash2_select_scratch(
        (size_t)n_draft * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK), cu_stream);
    if (scratch == nullptr) return (int)cudaErrorMemoryAllocation;

    const dim3 block(kDFlash2BlockThreads);
    cudaError_t err = es_internal::launch_kernel_pdl(
        dflash2_select_chain_stage1_kernel<float>, dim3(kDFlash2SelectChunks, n_draft, 1), block, 0, cu_stream,
        logits_f32, scratch, 1, block_size, vocab_size, top_k, 1);
    if (err != cudaSuccess) return (int)err;
    err = es_internal::launch_kernel_pdl(
        dflash2_select_merge_stage2a_kernel, dim3(n_draft, 1), block, 0, cu_stream,
        scratch, static_cast<const int32_t*>(nullptr), 1, block_size, vocab_size, top_k);
    if (err != cudaSuccess) return (int)err;
    return (int)es_internal::launch_kernel_pdl(
        dflash2_select_tree_stage2_kernel, dim3(1), block, 0, cu_stream,
        scratch, reinterpret_cast<const __nv_bfloat16*>(proj_hidden),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb), reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        root_token, out_tokens, out_parents, out_scores, out_count,
        block_size, vocab_size, vocab_size, selector_rank, top_k, max_nodes, branch_factor);
}

extern "C" int es_dflash2_select_tree_f16_mapped(
    const void* logits_f16, const void* proj_hidden, const void* pred_cb, const void* succ_cb,
    int32_t root_token, const int32_t* vocab_map, int32_t* out_tokens, int32_t* out_parents,
    float* out_scores, int* out_count, int block_size, int short_vocab_size, int full_vocab_size,
    int selector_rank, int top_k, int max_nodes, int branch_factor, int has_root_row,
    void* scratch_buf, es_stream_t stream)
{
    if (logits_f16 == nullptr || out_tokens == nullptr || out_parents == nullptr ||
        block_size < 2 || block_size > kDFlash2MaxTreeBlock || short_vocab_size <= 0 ||
        full_vocab_size < short_vocab_size || top_k <= 0 || top_k > kDFlash2MaxTopK ||
        max_nodes <= 0 || max_nodes > kDFlash2MaxTreeNodes || branch_factor <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int n_draft = block_size - 1;
    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    DFlash2ChunkTopK* scratch = reinterpret_cast<DFlash2ChunkTopK*>(scratch_buf);
    if (scratch == nullptr) {
        scratch = get_dflash2_select_scratch(
            (size_t)n_draft * (size_t)kDFlash2SelectChunks * sizeof(DFlash2ChunkTopK), cu_stream);
        if (scratch == nullptr) return (int)cudaErrorMemoryAllocation;
    }
    const dim3 block(kDFlash2BlockThreads);
    cudaError_t err = es_internal::launch_kernel_pdl(
        dflash2_select_chain_stage1_kernel<half>, dim3(kDFlash2SelectChunks, n_draft, 1), block, 0, cu_stream,
        reinterpret_cast<const half*>(logits_f16), scratch,
        1, block_size, short_vocab_size, top_k, has_root_row ? 1 : 0);
    if (err != cudaSuccess) return (int)err;
    err = es_internal::launch_kernel_pdl(
        dflash2_select_merge_stage2a_kernel, dim3(n_draft, 1), block, 0, cu_stream,
        scratch, vocab_map, 1, block_size, short_vocab_size, top_k);
    if (err != cudaSuccess) return (int)err;
    return (int)es_internal::launch_kernel_pdl(
        dflash2_select_tree_stage2_kernel, dim3(1), block, 0, cu_stream,
        scratch, reinterpret_cast<const __nv_bfloat16*>(proj_hidden),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb), reinterpret_cast<const __nv_bfloat16*>(succ_cb),
        root_token, out_tokens, out_parents, out_scores, out_count,
        block_size, short_vocab_size, full_vocab_size, selector_rank, top_k, max_nodes, branch_factor);
}
