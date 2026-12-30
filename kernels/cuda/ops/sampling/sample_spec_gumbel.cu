// Speculative verification (Leviathan) and raw-FP16 / Philox Gumbel-max sampling kernels.

#include "sample_internal.cuh"
#include "common/es_pdl.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

using namespace es_internal_sample;

namespace {

constexpr int RAW_TOPK_GRID_X = 32;
constexpr int RAW_HIST_GRID_X = 128;
constexpr int RAW_COLLECT_GRID_X = 128;
constexpr int RAW_HIST_BINS = 256;
constexpr int RAW_TOPK_MAX_CANDS = 4096;

__device__ __forceinline__ int sample_clz_u32(uint32_t x) {
    uint32_t r = 0u;
    asm("clz.b32 %0, %1;" : "=r"(r) : "r"(x));
    return static_cast<int>(r);
}

struct RawTopkScratch {
    float val[RAW_TOPK_GRID_X * 32];
    int32_t idx[RAW_TOPK_GRID_X * 32];
    uint32_t hist[RAW_HIST_BINS];
    uint32_t cut_ord1;
    uint64_t keys[RAW_TOPK_MAX_CANDS];
    int32_t cand_cnt;
    int32_t cand_overflow;
    int32_t topk_done;
};

static RawTopkScratch* get_raw_topk_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<RawTopkScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, true, stream);
}

__device__ __forceinline__ uint32_t raw_half_to_ordered_u32(half h) {
    uint16_t b = __half_as_ushort(h);
    if ((b & 0x7C00u) == 0x7C00u) return 0u;  // NaN / +/-Inf excluded
    if (b == 0x8000u) b = 0u;
    uint16_t ord = (b & 0x8000u) ? (uint16_t)(~b) : (uint16_t)(b | 0x8000u);
    return (uint32_t)ord + 1u;  // 1..65536; 0 reserved for invalid/empty
}

__device__ __forceinline__ float raw_ordered_u32_to_f32(uint32_t ord1) {
    if (ord1 == 0u) return -INFINITY;
    uint16_t ord = (uint16_t)(ord1 - 1u);
    uint16_t b = (ord & 0x8000u) ? (uint16_t)(ord & 0x7FFFu) : (uint16_t)(~ord);
    return __half2float(__ushort_as_half(b));
}

__device__ __forceinline__ uint32_t raw_topk_unpack_ord1(uint64_t key) {
    return static_cast<uint32_t>(key >> 32);
}

__device__ __forceinline__ int32_t raw_topk_unpack_id(uint64_t key) {
    if (key == 0ULL) return -1;
    return static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFULL));
}

__device__ __forceinline__ uint64_t raw_warp_bitonic_sort_asc_u64(uint64_t val, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
            const bool is_hi = ((lane & stride) != 0);
            const bool keep_max = (asc == is_hi);
            val = keep_max ? (val > other ? val : other) : (val < other ? val : other);
        }
    }
    return val;
}

__device__ __forceinline__ uint64_t raw_warp_bitonic_merge_desc_u64(uint64_t val, int lane) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
        const bool is_hi = ((lane & stride) != 0);
        val = is_hi ? (val < other ? val : other) : (val > other ? val : other);
    }
    return val;
}

__device__ __forceinline__ uint64_t raw_warp_merge_unsorted_u64(
    uint64_t top_key, uint64_t cand, int lane)
{
    cand = raw_warp_bitonic_sort_asc_u64(cand, lane);
    const uint64_t m = (top_key > cand) ? top_key : cand;
    return raw_warp_bitonic_merge_desc_u64(m, lane);
}

__device__ __forceinline__ uint64_t raw_warp_merge_sorted_asc_u64(
    uint64_t top_key, uint64_t other_asc, int lane)
{
    const uint64_t m = (top_key > other_asc) ? top_key : other_asc;
    return raw_warp_bitonic_merge_desc_u64(m, lane);
}

__global__ __launch_bounds__(256)
void raw_f16_argmax_stage1_kernel(const half* __restrict__ logits, int32_t vocab_size, RawTopkScratch* __restrict__ ws) {
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];

    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);
    const int stride = (int)(gridDim.x * blockDim.x);
    const int start = cta * (int)blockDim.x + tid;

    float lmax = -INFINITY;
    int32_t lmax_id = -1;

    auto upd = [&](float v, int32_t id) {
        if (v > lmax || (v == lmax && (lmax_id < 0 || id < lmax_id))) {
            lmax = v;
            lmax_id = id;
        }
    };

    if ((((uintptr_t)logits) & 15u) == 0u) {
        const int vec_n = vocab_size >> 3;
        const uint4* ptr8 = reinterpret_cast<const uint4*>(logits);
        for (int vi = start; vi < vec_n; vi += stride) {
            const uint4 raw = ptr8[vi];
            const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
            const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
            const half2 h2 = *reinterpret_cast<const half2*>(&raw.z);
            const half2 h3 = *reinterpret_cast<const half2*>(&raw.w);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            const int base = vi << 3;
            upd(f0.x, base + 0); upd(f0.y, base + 1);
            upd(f1.x, base + 2); upd(f1.y, base + 3);
            upd(f2.x, base + 4); upd(f2.y, base + 5);
            upd(f3.x, base + 6); upd(f3.y, base + 7);
        }
        const int tail_start = (vec_n << 3) + start;
        for (int v = tail_start; v < vocab_size; v += stride) {
            upd(__half2float(logits[v]), v);
        }
    } else {
        for (int v = start; v < vocab_size; v += stride) {
            upd(__half2float(logits[v]), v);
        }
    }

    float best_v = -INFINITY;
    int32_t best_i = -1;
    sample_block_max_idx<false>(lmax, lmax_id, sh_val, sh_idx, num_warps, &best_v, &best_i);
    if (tid == 0) {
        ws->val[cta] = best_v;
        ws->idx[cta] = best_i;
    }
}

__global__ __launch_bounds__(32)
void raw_f16_argmax_stage2_kernel(RawTopkScratch* __restrict__ ws, int32_t* __restrict__ d_out_token) {
    const int tid = (int)threadIdx.x;
    float v = (tid < RAW_TOPK_GRID_X) ? ws->val[tid] : -INFINITY;
    int32_t i = (tid < RAW_TOPK_GRID_X) ? ws->idx[tid] : -1;

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, m);
        if (ov > v || (ov == v && oi >= 0 && (i < 0 || oi < i))) {
            v = ov;
            i = oi;
        }
    }
    if (tid == 0) {
        *d_out_token = (i >= 0) ? i : -1;
    }
}

__global__ __launch_bounds__(256)
void raw_f16_topk_hist_kernel(
    const half* __restrict__ logits,
    int32_t vocab_size,
    int32_t eff_k,
    RawTopkScratch* __restrict__ ws)
{
    __shared__ uint32_t sh_hist[RAW_HIST_BINS];
    __shared__ int sh_is_last;

    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    atomicExch(&sh_hist[tid], 0u);
    __syncthreads();
    es_internal::es_pdl_wait();

    const int start = cta * 256 + tid;
    const int stride = RAW_HIST_GRID_X * 256;

    auto bump = [&](half h) {
        const uint32_t ord1 = raw_half_to_ordered_u32(h);
        if (ord1 != 0u) {
            atomicAdd(&sh_hist[(ord1 - 1u) >> 8], 1u);
        }
    };

    if ((((uintptr_t)logits) & 15u) == 0u) {
        const int vec_n = vocab_size >> 3;
        const uint4* ptr8 = reinterpret_cast<const uint4*>(logits);
        for (int vi = start; vi < vec_n; vi += stride) {
            const uint4 raw = ptr8[vi];
            const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
            const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
            const half2 h2 = *reinterpret_cast<const half2*>(&raw.z);
            const half2 h3 = *reinterpret_cast<const half2*>(&raw.w);
            bump(__low2half(h0));  bump(__high2half(h0));
            bump(__low2half(h1));  bump(__high2half(h1));
            bump(__low2half(h2));  bump(__high2half(h2));
            bump(__low2half(h3));  bump(__high2half(h3));
        }
        const int tail_start = (vec_n << 3) + start;
        for (int v = tail_start; v < vocab_size; v += stride) {
            bump(logits[v]);
        }
    } else {
        for (int v = start; v < vocab_size; v += stride) {
            bump(logits[v]);
        }
    }
    __syncthreads();

    const uint32_t c0 = sh_hist[tid];
    if (c0 != 0u) atomicAdd(&ws->hist[tid], c0);
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const int prev = atomicAdd(&ws->topk_done, 1);
        sh_is_last = (prev == RAW_HIST_GRID_X - 1) ? 1 : 0;
    }
    __syncthreads();

    if (sh_is_last) {
        const uint32_t h0 = atomicExch(&ws->hist[tid], 0u);
        atomicExch(&sh_hist[tid], h0);
        __syncthreads();

        // 8 lanes sum 32-bin chunks descending; find exact cutoff bin in O(32).
        if (tid < 32) {
            const int chunk = 7 - (tid & 7);
            uint32_t csum = 0u;
            if (tid < 8) {
                const int base = chunk * 32;
                #pragma unroll
                for (int j = 0; j < 32; ++j) csum += sh_hist[base + j];
            }
            uint32_t pref = csum;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                if (tid >= off && tid < 8) pref += prev;
            }
            const uint32_t target = (uint32_t)eff_k;
            const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, (tid < 8) && (pref >= target));
            const int lane_hit = hit_mask ? (__ffs((int)hit_mask) - 1) : 0;
            const int prev_lane = (lane_hit > 0) ? (lane_hit - 1) : 0;
            const uint32_t before = (lane_hit > 0) ? __shfl_sync(0xFFFFFFFFu, pref, prev_lane) : 0u;
            if (tid == 0) {
                int b_cut = 0;
                if (hit_mask != 0u) {
                    const int chunk_hit = 7 - lane_hit;
                    const int base = chunk_hit * 32;
                    uint32_t acc = before;
                    for (int b = base + 31; b >= base; --b) {
                        acc += sh_hist[b];
                        if (acc >= target) {
                            b_cut = b;
                            break;
                        }
                    }
                }
                ws->cut_ord1 = ((uint32_t)b_cut << 8) + 1u;
                atomicExch(&ws->topk_done, 0);
            }
        }
        __threadfence();
    }
    __syncthreads();
    es_internal::es_pdl_trigger();
}

__global__ __launch_bounds__(256)
void raw_f16_topk_collect_sample_kernel(
    const half* __restrict__ logits,
    int32_t vocab_size,
    int32_t eff_k,
    float temperature,
    float top_p,
    uint64_t rng_seed,
    int32_t* __restrict__ d_out_token,
    RawTopkScratch* __restrict__ ws)
{
    constexpr int NUM_WARPS = 8;
    __shared__ uint64_t sh_keys[NUM_WARPS][33]; // +1 pad avoids 32-bank stride
    __shared__ int sh_is_last;

    const int cta = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    es_internal::es_pdl_wait();
    const uint32_t cut_ord1 = __ldcg(&ws->cut_ord1);

    auto emit_elem = [&](half hv, int32_t id) {
        const uint32_t ord1 = raw_half_to_ordered_u32(hv);
        const bool keep = (id >= 0) && (ord1 >= cut_ord1);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int n_keep = __popc(mask);
            int base_out = 0;
            if (lane == 0) base_out = atomicAdd(&ws->cand_cnt, n_keep);
            base_out = __shfl_sync(0xFFFFFFFFu, base_out, 0);
            if (base_out + n_keep > RAW_TOPK_MAX_CANDS && lane == 0) {
                ws->cand_overflow = 1;
            }
            if (keep) {
                const int rank = __popc(mask & ((1u << lane) - 1u));
                const int dst = base_out + rank;
                if (dst < RAW_TOPK_MAX_CANDS) {
                    ws->keys[dst] =
                        (static_cast<uint64_t>(ord1) << 32) |
                        static_cast<uint64_t>(~static_cast<uint32_t>(id));
                }
            }
        }
    };

    const int warp_start = (cta * NUM_WARPS + warp) * 32;
    const int warp_stride = RAW_COLLECT_GRID_X * (NUM_WARPS * 32);

    if ((((uintptr_t)logits) & 15u) == 0u) {
        const int vec_n = vocab_size >> 3;
        const uint4* ptr8 = reinterpret_cast<const uint4*>(logits);
        for (int base_vi = warp_start; base_vi < vec_n; base_vi += warp_stride) {
            const int vi = base_vi + lane;
            const bool valid = (vi < vec_n);
            uint4 raw = {0u, 0u, 0u, 0u};
            bool hit = false;
            half2 h0, h1, h2, h3;
            if (valid) {
                raw = ptr8[vi];
                h0 = *reinterpret_cast<const half2*>(&raw.x);
                h1 = *reinterpret_cast<const half2*>(&raw.y);
                h2 = *reinterpret_cast<const half2*>(&raw.z);
                h3 = *reinterpret_cast<const half2*>(&raw.w);
                const half2 m03 = __hmax2(__hmax2(h0, h1), __hmax2(h2, h3));
                const uint32_t o_lo = raw_half_to_ordered_u32(__low2half(m03));
                const uint32_t o_hi = raw_half_to_ordered_u32(__high2half(m03));
                const uint32_t o_max = (o_lo > o_hi) ? o_lo : o_hi;
                hit = (o_max == 0u) || (o_max >= cut_ord1);
            }
            if (__any_sync(0xFFFFFFFFu, hit)) {
                const int base = vi << 3;
                const half neg_inf = __float2half(-INFINITY);
                emit_elem(hit ? __low2half(h0) : neg_inf, hit ? base + 0 : -1);
                emit_elem(hit ? __high2half(h0) : neg_inf, hit ? base + 1 : -1);
                emit_elem(hit ? __low2half(h1) : neg_inf, hit ? base + 2 : -1);
                emit_elem(hit ? __high2half(h1) : neg_inf, hit ? base + 3 : -1);
                emit_elem(hit ? __low2half(h2) : neg_inf, hit ? base + 4 : -1);
                emit_elem(hit ? __high2half(h2) : neg_inf, hit ? base + 5 : -1);
                emit_elem(hit ? __low2half(h3) : neg_inf, hit ? base + 6 : -1);
                emit_elem(hit ? __high2half(h3) : neg_inf, hit ? base + 7 : -1);
            }
        }
        const int tail_start = (vec_n << 3) + warp_start;
        for (int base_v = tail_start; base_v < vocab_size; base_v += warp_stride) {
            const int v = base_v + lane;
            const half hv = (v < vocab_size) ? logits[v] : __float2half(-INFINITY);
            emit_elem(hv, (v < vocab_size) ? v : -1);
        }
    } else {
        for (int base_v = warp_start; base_v < vocab_size; base_v += warp_stride) {
            const int v = base_v + lane;
            const half hv = (v < vocab_size) ? logits[v] : __float2half(-INFINITY);
            emit_elem(hv, (v < vocab_size) ? v : -1);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int prev = atomicAdd(&ws->topk_done, 1);
        sh_is_last = (prev == RAW_COLLECT_GRID_X - 1) ? 1 : 0;
    }
    __syncthreads();

    if (!sh_is_last) return;

    const int overflow = __ldcg(&ws->cand_overflow);
    const int n_cands = __ldcg(&ws->cand_cnt);
    uint64_t acc = 0ULL;

    if (!overflow) {
        const int lim = (n_cands < RAW_TOPK_MAX_CANDS) ? n_cands : RAW_TOPK_MAX_CANDS;
        for (int base = warp * 32; base < lim; base += NUM_WARPS * 32) {
            const int idx = base + lane;
            const uint64_t ck = (idx < lim) ? __ldcg(&ws->keys[idx]) : 0ULL;
            if (__any_sync(0xFFFFFFFFu, ck != 0ULL)) {
                acc = raw_warp_merge_unsorted_u64(acc, ck, lane);
            }
        }
    } else {
        // Exact fallback for adversarial all-equal / huge-tie histograms (> 4096 candidates).
        for (int base = warp * 32; base < vocab_size; base += NUM_WARPS * 32) {
            const int v = base + lane;
            const uint32_t ord1 = (v < vocab_size) ? raw_half_to_ordered_u32(logits[v]) : 0u;
            const uint64_t ck = (ord1 >= cut_ord1 && ord1 != 0u)
                ? ((static_cast<uint64_t>(ord1) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(v)))
                : 0ULL;
            if (__any_sync(0xFFFFFFFFu, ck != 0ULL)) {
                acc = raw_warp_merge_unsorted_u64(acc, ck, lane);
            }
        }
    }

    sh_keys[warp][lane] = acc;
    __syncthreads();

    if (tid == 0) {
        atomicExch(&ws->cand_cnt, 0);
        ws->cand_overflow = 0;
        atomicExch(&ws->topk_done, 0);
    }

    if (warp == 0) {
        uint64_t merged = sh_keys[0][lane];
        #pragma unroll
        for (int w = 1; w < NUM_WARPS; ++w) {
            const uint64_t wk = sh_keys[w][31 - lane];
            if (__any_sync(0xFFFFFFFFu, wk != 0ULL)) {
                merged = raw_warp_merge_sorted_asc_u64(merged, wk, lane);
            }
        }

        const uint32_t ord1 = raw_topk_unpack_ord1(merged);
        const int32_t top_i = raw_topk_unpack_id(merged);
        const float top_v = raw_ordered_u32_to_f32(ord1);
        const bool valid = (lane < eff_k) && (top_i >= 0) && (ord1 != 0u);
        const float scaled = valid ? (top_v / temperature) : -INFINITY;
        const float max_s = __shfl_sync(0xffffffffu, scaled, 0);

        // Single inclusive shfl_up scan over unnormalized weights replaces
        // p_sum xor-reduce + cdf scan + kept_sum xor-reduce + kept_cdf scan + FP32 div.
        const float w = valid ? expf(scaled - max_s) : 0.0f;
        float wcdf = w;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, wcdf, off);
            if (lane >= off) wcdf += prev;
        }
        const float wsum = __shfl_sync(0xffffffffu, wcdf, 31);
        const float top_p_lim = (top_p <= 0.0f || top_p >= 1.0f) ? wsum : (top_p * wsum);
        const float prev_wcdf = wcdf - w;
        const bool keep = valid && (lane == 0 || (wsum > 0.0f && prev_wcdf < top_p_lim));
        const uint32_t keep_mask = __ballot_sync(0xffffffffu, keep);
        const int last_kept = keep_mask ? (31 - sample_clz_u32(keep_mask)) : 0;
        const float kept_wsum = __shfl_sync(0xffffffffu, wcdf, last_kept);

        const float u = splitmix64_u01(rng_seed) * kept_wsum;
        const uint32_t ge_mask = __ballot_sync(0xffffffffu, keep && (wcdf >= u));
        const int chosen_lane = ge_mask ? (__ffs((int)ge_mask) - 1) : 0;
        const int32_t chosen_id = __shfl_sync(0xffffffffu, top_i, chosen_lane);
        if (lane == 0) {
            *d_out_token = (chosen_id >= 0) ? chosen_id : -1;
        }
    }
}

}  // namespace

extern "C" {

es_status_t es_sample_top_k_p_raw_f16(
    const void* logits_f16,
    int32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    uint64_t rng_seed,
    int32_t* d_out_token,
    es_stream_t stream)
{
    if (!logits_f16 || !d_out_token || vocab_size <= 0 || !isfinite(temperature)) {
        return ES_ERR_INVALID_ARG;
    }
    const half* logits = reinterpret_cast<const half*>(logits_f16);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    RawTopkScratch* ws = get_raw_topk_scratch(cu_stream);
    if (!ws) return ES_ERR_CUDA;

    if (temperature <= 0.0f || top_k == 1) {
        raw_f16_argmax_stage1_kernel<<<RAW_TOPK_GRID_X, 256, 0, cu_stream>>>(logits, vocab_size, ws);
        raw_f16_argmax_stage2_kernel<<<1, RAW_TOPK_GRID_X, 0, cu_stream>>>(ws, d_out_token);
        return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }

    if (top_k < 1 || top_k > 32) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t eff_k = (top_k < vocab_size) ? top_k : vocab_size;
    cudaError_t err = es_internal::launch_kernel_pdl(
        raw_f16_topk_hist_kernel, dim3((unsigned)RAW_HIST_GRID_X, 1u, 1u), dim3(256u, 1u, 1u),
        0, cu_stream, logits, vocab_size, eff_k, ws);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = es_internal::launch_kernel_pdl(
        raw_f16_topk_collect_sample_kernel, dim3((unsigned)RAW_COLLECT_GRID_X, 1u, 1u), dim3(256u, 1u, 1u),
        0, cu_stream, logits, vocab_size, eff_k, temperature, top_p, rng_seed, d_out_token, ws);
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"

namespace {

__device__ __forceinline__ float leviathan_counter_u01(uint64_t seed, uint64_t counter) {
    return splitmix64_u01(seed ^ ((counter + 1ULL) * 0x9E3779B97F4A7C15ULL));
}

__device__ __forceinline__ void leviathan_row_stats_f16(
    const half* __restrict__ row,
    int32_t vocab,
    float inv_temp,
    bool need_lse,
    float* sh_val,
    int32_t* sh_idx,
    float* sh_sum,
    float* out_max,
    int32_t* out_idx,
    float* out_sum)
{
    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);
    float lmax = -INFINITY;
    int32_t lmax_id = -1;
    float lsum = 0.0f;

    if ((((uintptr_t)row) & 3u) == 0u) {
        const int vec_n = vocab >> 1;
        const half2* row2 = reinterpret_cast<const half2*>(row);
        for (int vi = tid; vi < vec_n; vi += (int)blockDim.x) {
            const float2 f2 = __half22float2(row2[vi]);
            const int base = vi << 1;
            if (isfinite(f2.x)) {
                if (need_lse) {
                    argmax_accum_elem(f2.x, base, inv_temp, lmax, lmax_id, lsum);
                } else if (f2.x > lmax || (f2.x == lmax && (lmax_id < 0 || base < lmax_id))) {
                    lmax = f2.x;
                    lmax_id = base;
                }
            }
            if (isfinite(f2.y)) {
                if (need_lse) {
                    argmax_accum_elem(f2.y, base + 1, inv_temp, lmax, lmax_id, lsum);
                } else if (f2.y > lmax || (f2.y == lmax && (lmax_id < 0 || (base + 1) < lmax_id))) {
                    lmax = f2.y;
                    lmax_id = base + 1;
                }
            }
        }
        const int tail = vec_n << 1;
        if (tail < vocab && tid == 0) {
            const float lv = __half2float(row[tail]);
            if (isfinite(lv)) {
                if (need_lse) {
                    argmax_accum_elem(lv, tail, inv_temp, lmax, lmax_id, lsum);
                } else if (lv > lmax || (lv == lmax && (lmax_id < 0 || tail < lmax_id))) {
                    lmax = lv;
                    lmax_id = tail;
                }
            }
        }
    } else {
        for (int v = tid; v < vocab; v += (int)blockDim.x) {
            const float lv = __half2float(row[v]);
            if (isfinite(lv)) {
                if (need_lse) {
                    argmax_accum_elem(lv, v, inv_temp, lmax, lmax_id, lsum);
                } else if (lv > lmax || (lv == lmax && (lmax_id < 0 || v < lmax_id))) {
                    lmax = lv;
                    lmax_id = v;
                }
            }
        }
    }

    if (need_lse) {
        sample_block_max_idx_lse(
            lmax, lmax_id, lsum, inv_temp,
            sh_val, sh_idx, sh_sum, num_warps,
            out_max, out_idx, out_sum);
    } else {
        sample_block_max_idx(
            lmax, lmax_id, sh_val, sh_idx, num_warps,
            out_max, out_idx);
        *out_sum = 0.0f;
    }
}

// Warp/block-parallel CDF sampler over a full vocabulary row (256 threads/CTA).
// When residual_mode is true, samples from normalized residual
//   r(v) = max(0, p(v) - q_i * 1[v == d_i])  where p(v) = exp((row[v]-gmax)*inv_temp) * inv_gsum.
// When residual_mode is false, samples from unnormalized exp((row[v]-gmax)*inv_temp).
// Uses warp-shuffle inclusive scan + 8-warp shared prefix sum (zero serial thread-0 CDF loop).
__device__ __forceinline__ int32_t leviathan_parallel_cdf_sample_f16(
    const half* __restrict__ row,
    int32_t vocab,
    float gmax,
    float inv_temp,
    float inv_gsum,
    bool residual_mode,
    int32_t reject_tok,
    float reject_q,
    float target_u,
    int32_t fallback_tok,
    float* __restrict__ sh_warp_sum,
    int32_t* __restrict__ sh_warp_meta)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);

    __shared__ float sh_tile_total;
    __shared__ int32_t sh_chosen;
    __shared__ int32_t sh_done;

    if (tid == 0) {
        sh_chosen = fallback_tok;
        sh_done = 0;
    }
    __syncthreads();

    float pref = 0.0f;
    int32_t last_nz = fallback_tok;

    for (int32_t pos = 0; pos < vocab; pos += (int32_t)blockDim.x) {
        const int32_t v = pos + tid;
        float w = 0.0f;
        if (v < vocab) {
            const float lv = __half2float(row[v]);
            if (isfinite(lv)) {
                if (residual_mode) {
                    const float pv = expf((lv - gmax) * inv_temp) * inv_gsum;
                    const float raw_w = (v == reject_tok) ? (pv - reject_q) : pv;
                    w = (isfinite(raw_w) && raw_w > 0.0f) ? raw_w : 0.0f;
                } else {
                    const float raw_w = expf((lv - gmax) * inv_temp);
                    w = (isfinite(raw_w) && raw_w > 0.0f) ? raw_w : 0.0f;
                }
            }
        }

        // 1. Warp-level inclusive prefix sum via shuffle.
        float warp_pref = w;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float up = __shfl_up_sync(0xFFFFFFFFu, warp_pref, offset);
            if (lane >= offset) {
                warp_pref += up;
            }
        }

        // Track last non-zero token index in this warp for rounding-tail fallback.
        const uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, w > 0.0f);
        if (lane == 31) {
            sh_warp_sum[warp_id] = warp_pref;
            sh_warp_meta[warp_id] = nz_mask ? (pos + (warp_id << 5) + (31 - sample_clz_u32(nz_mask))) : -1;
        }
        __syncthreads();

        // 2. Exclusive prefix sum across the 8 warps in warp 0.
        if (warp_id == 0) {
            float ws = (lane < num_warps) ? sh_warp_sum[lane] : 0.0f;
            float winc = ws;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const float up = __shfl_up_sync(0xFFFFFFFFu, winc, offset);
                if (lane >= offset) {
                    winc += up;
                }
            }
            if (lane < num_warps) {
                sh_warp_sum[lane] = winc - ws;
            }
            if (lane == num_warps - 1) {
                sh_tile_total = winc;
            }
            if (lane == 0) {
                for (int k = num_warps - 1; k >= 0; --k) {
                    if (sh_warp_meta[k] >= 0) {
                        last_nz = sh_warp_meta[k];
                        break;
                    }
                }
            }
        }
        __syncthreads();

        const float tile_total = sh_tile_total;
        if (pref + tile_total >= target_u) {
            const float cdf = pref + sh_warp_sum[warp_id] + warp_pref;
            const bool hit = (v < vocab) && (w > 0.0f) && (cdf >= target_u);
            const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, hit);
            if (lane == 0) {
                sh_warp_meta[warp_id] = hit_mask ? (pos + (warp_id << 5) + (__ffs(static_cast<int>(hit_mask)) - 1)) : vocab;
            }
            __syncthreads();
            if (tid == 0) {
                int32_t best = vocab;
                for (int k = 0; k < num_warps; ++k) {
                    if (sh_warp_meta[k] < best) {
                        best = sh_warp_meta[k];
                    }
                }
                if (best < vocab) {
                    sh_chosen = best;
                    sh_done = 1;
                }
            }
            __syncthreads();
            if (sh_done) {
                break;
            }
        }
        pref += tile_total;
    }

    if (tid == 0 && !sh_done) {
        sh_chosen = last_nz;
    }
    __syncthreads();
    return sh_chosen;
}

__global__ __launch_bounds__(256)
void spec_leviathan_verify_f16_kernel(
    int32_t* __restrict__ out_accepted_count,
    int32_t* __restrict__ out_bonus_token,
    const half* __restrict__ target_logits_f16,
    const int32_t* __restrict__ draft_tokens,
    const float* __restrict__ draft_probs,
    int32_t draft_len,
    int32_t vocab,
    float temperature,
    uint64_t seed)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_sum[32];

    const int tid = (int)threadIdx.x;
    const int num_warps = (int)(blockDim.x >> 5);

    if (temperature <= 0.0f) {
        for (int32_t i = 0; i < draft_len; ++i) {
            const half* row = target_logits_f16 + (size_t)i * (size_t)vocab;
            float gmax = -INFINITY;
            int32_t gid = -1;
            float gsum = 0.0f;
            leviathan_row_stats_f16(row, vocab, 1.0f, false, sh_val, sh_idx, sh_sum, &gmax, &gid, &gsum);
            const int32_t best_tok = (gid >= 0) ? gid : -1;
            if (best_tok < 0 || best_tok != draft_tokens[i]) {
                if (tid == 0) {
                    out_accepted_count[0] = i;
                    out_bonus_token[0] = best_tok;
                }
                return;
            }
        }
        const half* bonus_row = target_logits_f16 + (size_t)draft_len * (size_t)vocab;
        float gmax = -INFINITY;
        int32_t gid = -1;
        float gsum = 0.0f;
        leviathan_row_stats_f16(bonus_row, vocab, 1.0f, false, sh_val, sh_idx, sh_sum, &gmax, &gid, &gsum);
        if (tid == 0) {
            out_accepted_count[0] = draft_len;
            out_bonus_token[0] = (gid >= 0) ? gid : -1;
        }
        return;
    }

    const float inv_temp = 1.0f / temperature;
    for (int32_t i = 0; i < draft_len; ++i) {
        const half* row = target_logits_f16 + (size_t)i * (size_t)vocab;
        float gmax = -INFINITY;
        int32_t gid = -1;
        float gsum = 0.0f;
        leviathan_row_stats_f16(row, vocab, inv_temp, true, sh_val, sh_idx, sh_sum, &gmax, &gid, &gsum);

        const int32_t d_i = draft_tokens[i];
        const float q_raw = draft_probs[i];
        const bool q_valid = isfinite(q_raw) && q_raw >= 0.0f;
        const float q_i = q_valid ? q_raw : 0.0f;
        float p_d = 0.0f;
        if (d_i >= 0 && d_i < vocab && isfinite(gmax) && gsum > 0.0f) {
            const float lv_d = __half2float(row[d_i]);
            if (isfinite(lv_d)) {
                p_d = expf((lv_d - gmax) * inv_temp) / gsum;
            }
        }
        const float u = leviathan_counter_u01(seed, (uint64_t)i);
        const float accept_prob = q_valid ? fminf(1.0f, p_d / fmaxf(q_i, 1e-12f)) : 0.0f;
        if (u < accept_prob) {
            continue;
        }

        // First rejection at position i: compute residual r(v) = max(0, p(v) - q_i * 1[v == d_i]).
        // Note: API provides scalar draft_probs[i] = q(d_i) only (not full q(v) over vocab).
        float local_rsum = 0.0f;
        const float inv_gsum = (isfinite(gmax) && isfinite(gsum) && gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        if (inv_gsum > 0.0f && isfinite(inv_gsum)) {
            for (int v = tid; v < vocab; v += (int)blockDim.x) {
                const float lv = __half2float(row[v]);
                if (!isfinite(lv)) continue;
                const float pv = expf((lv - gmax) * inv_temp) * inv_gsum;
                const float raw_rv = (v == d_i) ? (pv - q_i) : pv;
                if (isfinite(raw_rv) && raw_rv > 0.0f) {
                    local_rsum += raw_rv;
                }
            }
        }
        const float rsum = sample_block_sum(local_rsum, sh_val, num_warps);
        const int32_t fallback_tok = (gid >= 0) ? gid : -1;
        if (rsum <= 0.0f || !isfinite(rsum)) {
            if (tid == 0) {
                out_accepted_count[0] = i;
                out_bonus_token[0] = fallback_tok;
            }
            return;
        }

        const float u_bonus = leviathan_counter_u01(seed, (uint64_t)(draft_len + 1)) * rsum;
        const int32_t chosen = leviathan_parallel_cdf_sample_f16(
            row, vocab, gmax, inv_temp, inv_gsum,
            true, d_i, q_i, u_bonus, fallback_tok,
            sh_val, sh_idx);
        if (tid == 0) {
            out_accepted_count[0] = i;
            out_bonus_token[0] = chosen;
        }
        return;
    }

    // All draft_len tokens accepted: parallel-CDF sample bonus token from row draft_len.
    const half* bonus_row = target_logits_f16 + (size_t)draft_len * (size_t)vocab;
    float gmax = -INFINITY;
    int32_t gid = -1;
    float gsum = 0.0f;
    leviathan_row_stats_f16(bonus_row, vocab, inv_temp, true, sh_val, sh_idx, sh_sum, &gmax, &gid, &gsum);
    const int32_t fallback_tok = (gid >= 0) ? gid : -1;
    if (!isfinite(gmax) || gsum <= 0.0f) {
        if (tid == 0) {
            out_accepted_count[0] = draft_len;
            out_bonus_token[0] = fallback_tok;
        }
        return;
    }

    const float u_bonus = leviathan_counter_u01(seed, (uint64_t)(draft_len + 1)) * gsum;
    const int32_t chosen = leviathan_parallel_cdf_sample_f16(
        bonus_row, vocab, gmax, inv_temp, 1.0f,
        false, -1, 0.0f, u_bonus, fallback_tok,
        sh_val, sh_idx);
    if (tid == 0) {
        out_accepted_count[0] = draft_len;
        out_bonus_token[0] = chosen;
    }
}

}  // namespace

extern "C" int es_spec_leviathan_verify_f16(
    int* out_accepted_count,
    int* out_bonus_token,
    const void* target_logits_f16,
    const int* draft_tokens,
    const float* draft_probs,
    int draft_len,
    int vocab,
    float temperature,
    float top_p,
    int top_k,
    unsigned long long seed,
    es_stream_t stream)
{
    if (!out_accepted_count || !out_bonus_token || !target_logits_f16 ||
        draft_len < 0 || vocab <= 0 || !isfinite(temperature) ||
        top_k > 0 || (top_p > 0.0f && top_p < 1.0f)) {
        return ES_ERR_INVALID_ARG;
    }
    if (draft_len > 0 && !draft_tokens) {
        return ES_ERR_INVALID_ARG;
    }
    if (draft_len > 0 && temperature > 0.0f && !draft_probs) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    spec_leviathan_verify_f16_kernel<<<1, 256, 0, cu_stream>>>(
        out_accepted_count,
        out_bonus_token,
        reinterpret_cast<const half*>(target_logits_f16),
        draft_tokens,
        draft_probs,
        draft_len,
        vocab,
        temperature,
        (uint64_t)seed);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

namespace {

constexpr int LEV_MAX_DRAFT = 32;
constexpr int LEV_GRID_X = 64;

struct LevPartScratch {
    float max[LEV_MAX_DRAFT * LEV_GRID_X];
    float sum[LEV_MAX_DRAFT * LEV_GRID_X];
    int32_t idx[LEV_MAX_DRAFT * LEV_GRID_X];
};

static LevPartScratch* get_lev_part_scratch(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_retired[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<LevPartScratch>(
        s_slots, s_retired, s_mu, nullptr, 0u, 1u, false, stream);
}

__global__ void spec_leviathan_accept_stage1_f32(
    const float* __restrict__ logits_f32,
    int vocab,
    float inv_temp,
    LevPartScratch* __restrict__ ws)
{
    const int row_i = (int)blockIdx.y;
    const int cta_x = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = (int)(blockDim.x >> 5);

    const float* row = logits_f32 + (size_t)row_i * (size_t)vocab;
    const int stride = (int)blockDim.x * LEV_GRID_X;
    const int start = cta_x * (int)blockDim.x + tid;

    float lmax = -INFINITY;
    int32_t lidx = -1;
    float lsum = 0.0f;
    for (int v = start; v < vocab; v += stride) {
        const float lv = row[v];
        if (!isfinite(lv)) continue;
        if (lv > lmax) {
            if (isfinite(lmax)) {
                lsum = lsum * expf((lmax - lv) * inv_temp) + 1.0f;
            } else {
                lsum = 1.0f;
            }
            lmax = lv;
            lidx = v;
        } else {
            lsum += expf((lv - lmax) * inv_temp);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
        float os = __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, lidx, off);
        if (om > lmax || (om == lmax && oi >= 0 && (lidx < 0 || oi < lidx))) {
            if (isfinite(lmax)) {
                lsum = os + lsum * expf((lmax - om) * inv_temp);
            } else {
                lsum = os;
            }
            lmax = om;
            lidx = oi;
        } else if (isfinite(om)) {
            lsum += os * expf((om - lmax) * inv_temp);
        }
    }

    __shared__ float sh_m[32];
    __shared__ float sh_s[32];
    __shared__ int32_t sh_i[32];
    if (lane == 0) {
        sh_m[warp] = lmax;
        sh_s[warp] = lsum;
        sh_i[warp] = lidx;
    }
    __syncthreads();

    if (warp == 0) {
        float wm = (lane < num_warps) ? sh_m[lane] : -INFINITY;
        float wsum = (lane < num_warps) ? sh_s[lane] : 0.0f;
        int32_t wi = (lane < num_warps) ? sh_i[lane] : -1;
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (om > wm || (om == wm && oi >= 0 && (wi < 0 || oi < wi))) {
                if (isfinite(wm)) {
                    wsum = os + wsum * expf((wm - om) * inv_temp);
                } else {
                    wsum = os;
                }
                wm = om;
                wi = oi;
            } else if (isfinite(om)) {
                wsum += os * expf((om - wm) * inv_temp);
            }
        }
        if (lane == 0) {
            const int slot = row_i * LEV_GRID_X + cta_x;
            ws->max[slot] = wm;
            ws->sum[slot] = wsum;
            ws->idx[slot] = wi;
        }
    }
}

__global__ void spec_leviathan_accept_stage2_f32(
    int* __restrict__ out_accepted_count,
    float* __restrict__ logits_f32,
    const int* __restrict__ draft_tokens,
    int draft_len,
    int vocab,
    float temperature,
    uint64_t seed,
    const LevPartScratch* __restrict__ ws)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

    __shared__ float sh_m[8];
    __shared__ float sh_s[8];
    __shared__ int32_t sh_i[8];
    __shared__ int sh_stop;

    if (tid == 0) sh_stop = 0;
    __syncthreads();

    for (int i = 0; i < draft_len; ++i) {
        const int base = i * LEV_GRID_X;
        float wm = (tid < LEV_GRID_X) ? ws->max[base + tid] : -INFINITY;
        float wsum = (tid < LEV_GRID_X) ? ws->sum[base + tid] : 0.0f;
        int32_t wi = (tid < LEV_GRID_X) ? ws->idx[base + tid] : -1;

        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (om > wm || (om == wm && oi >= 0 && (wi < 0 || oi < wi))) {
                if (isfinite(wm)) {
                    wsum = os + wsum * expf((wm - om) * inv_temp);
                } else {
                    wsum = os;
                }
                wm = om;
                wi = oi;
            } else if (isfinite(om)) {
                wsum += os * expf((om - wm) * inv_temp);
            }
        }
        if (lane == 0 && warp < 8) {
            sh_m[warp] = wm;
            sh_s[warp] = wsum;
            sh_i[warp] = wi;
        }
        __syncthreads();

        if (tid == 0) {
            float gmax = sh_m[0];
            float gsum = sh_s[0];
            int32_t gidx = sh_i[0];
            for (int w = 1; w < 2; ++w) {
                float om = sh_m[w];
                float os = sh_s[w];
                int32_t oi = sh_i[w];
                if (om > gmax || (om == gmax && oi >= 0 && (gidx < 0 || oi < gidx))) {
                    if (isfinite(gmax)) {
                        gsum = os + gsum * expf((gmax - om) * inv_temp);
                    } else {
                        gsum = os;
                    }
                    gmax = om;
                    gidx = oi;
                } else if (isfinite(om)) {
                    gsum += os * expf((om - gmax) * inv_temp);
                }
            }
            const int32_t d_i = draft_tokens[i];
            bool accepted = false;
            if (temperature <= 0.0f) {
                accepted = (d_i >= 0 && d_i == gidx);
            } else if (d_i >= 0 && d_i < vocab && isfinite(gmax) && gsum > 0.0f) {
                const float lv_d = logits_f32[(size_t)i * (size_t)vocab + (size_t)d_i];
                if (isfinite(lv_d)) {
                    const float w_d = expf((lv_d - gmax) * inv_temp);
                    const float p_d = w_d / gsum;
                    const float u = leviathan_counter_u01(seed, (uint64_t)i);
                    if (u < p_d) {
                        accepted = true;
                    } else if (gsum > w_d) {
                        // Exact Leviathan residual for Dirac drafter q(d_i)=1:
                        // r(v) = max(0, p(v) - 1[v==d_i]) -> mask d_i to -INF.
                        logits_f32[(size_t)i * (size_t)vocab + (size_t)d_i] = -INFINITY;
                    }
                }
            }
            if (!accepted) {
                out_accepted_count[0] = i;
                sh_stop = 1;
            }
        }
        __syncthreads();
        if (sh_stop) return;
    }
    if (tid == 0) {
        out_accepted_count[0] = draft_len;
    }
}

}  // namespace

extern "C" int es_spec_leviathan_accept_f32(
    int* out_accepted_count,
    float* logits_f32,
    const int* draft_tokens,
    int draft_len,
    int vocab,
    float temperature,
    unsigned long long seed,
    es_stream_t stream)
{
    if (!out_accepted_count || !logits_f32 || draft_len < 0 || draft_len > LEV_MAX_DRAFT ||
        vocab <= 0 || !isfinite(temperature)) {
        return ES_ERR_INVALID_ARG;
    }
    if (draft_len == 0) {
        cudaStream_t cu_stream = (cudaStream_t)stream;
        cudaError_t err = cudaMemsetAsync(out_accepted_count, 0, sizeof(int), cu_stream);
        return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
    }
    if (!draft_tokens) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    LevPartScratch* ws = get_lev_part_scratch(cu_stream);
    if (!ws) return ES_ERR_CUDA;
    const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    dim3 grid1((unsigned)LEV_GRID_X, (unsigned)draft_len, 1u);
    spec_leviathan_accept_stage1_f32<<<grid1, 256, 0, cu_stream>>>(logits_f32, vocab, inv_temp, ws);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    spec_leviathan_accept_stage2_f32<<<1, 64, 0, cu_stream>>>(
        out_accepted_count, logits_f32, draft_tokens, draft_len, vocab, temperature, (uint64_t)seed, ws);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

namespace {

constexpr uint32_t PHILOX_M4X32_0 = 0xD2511F53u;
constexpr uint32_t PHILOX_M4X32_1 = 0xCD9E8D57u;
constexpr uint32_t PHILOX_W32_0   = 0x9E3779B9u;
constexpr uint32_t PHILOX_W32_1   = 0xBB67AE85u;
constexpr uint32_t PHILOX_GUMBEL_BLOCK_SIZE = 1024u;

__device__ __forceinline__ void philox4x32_10_device(
    uint32_t offset,
    uint32_t batch_row,
    uint64_t seed,
    uint32_t out_w[4])
{
    uint32_t c0 = offset;
    uint32_t c1 = batch_row;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
    uint32_t k1 = (uint32_t)(seed >> 32);

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)PHILOX_M4X32_0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)PHILOX_M4X32_1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)(p0 & 0xFFFFFFFFu);
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)(p1 & 0xFFFFFFFFu);
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        if (r < 9) {
            k0 += PHILOX_W32_0;
            k1 += PHILOX_W32_1;
        }
    }
    out_w[0] = c0;
    out_w[1] = c1;
    out_w[2] = c2;
    out_w[3] = c3;
}

__device__ __forceinline__ float philox_word_to_open_u01(uint32_t w) {
    uint32_t hi24 = w >> 8;
    if (hi24 == 0u) hi24 = 1u;
    // hi24 in [1, 2^24 - 1] -> exact FP32 in [2^-24, 1 - 2^-24].
    return (float)hi24 * 5.9604644775390625e-8f;
}

__device__ __forceinline__ float philox_word_to_gumbel_f32(uint32_t w) {
    float u = philox_word_to_open_u01(w);
    return -logf(-logf(u));
}

__device__ __forceinline__ void philox_gumbel_revidx_device(
    uint32_t logit_idx,
    uint32_t vocab_size,
    uint32_t* out_offset,
    uint32_t* out_word)
{
    uint32_t tid = logit_idx % PHILOX_GUMBEL_BLOCK_SIZE;
    uint32_t blk = logit_idx / PHILOX_GUMBEL_BLOCK_SIZE;
    uint32_t stride = (vocab_size + 4u * PHILOX_GUMBEL_BLOCK_SIZE - 1u) / (4u * PHILOX_GUMBEL_BLOCK_SIZE);
    *out_offset = stride * tid + (blk >> 2);
    *out_word = blk & 3u;
}

__global__ void philox_gumbel_max_sample_kernel(
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_gumbel_noise,
    uint32_t* __restrict__ out_revidx_offset,
    uint32_t* __restrict__ out_revidx_word,
    const float* __restrict__ logits_f32,
    int32_t vocab_size,
    float temperature,
    uint64_t seed)
{
    __shared__ float sh_val[32];
    __shared__ int32_t sh_idx[32];
    __shared__ float sh_gumbel[32];

    const uint32_t b = (uint32_t)blockIdx.x;
    const uint32_t tid = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    const uint32_t v_u32 = (uint32_t)vocab_size;
    const uint32_t stride = (v_u32 + 4u * PHILOX_GUMBEL_BLOCK_SIZE - 1u) / (4u * PHILOX_GUMBEL_BLOCK_SIZE);
    const float* row = logits_f32 + (size_t)b * (size_t)vocab_size;
    const bool greedy = !isfinite(temperature) || (temperature <= 0.0f);
    const float inv_temp = greedy ? 1.0f : (1.0f / temperature);

    float best_score = -INFINITY;
    int32_t best_id = -1;
    float best_gumbel = 0.0f;

    for (uint32_t g = 0u; g < stride; ++g) {
        uint32_t offset = stride * tid + g;
        uint32_t w[4];
        philox4x32_10_device(offset, b, seed, w);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t blk = (g << 2) + k;
            uint32_t id = blk * PHILOX_GUMBEL_BLOCK_SIZE + tid;
            if (id < v_u32) {
                float lv = row[id];
                if (isfinite(lv)) {
                    float g_noise = greedy ? 0.0f : philox_word_to_gumbel_f32(w[k]);
                    float score = greedy ? lv : (lv * inv_temp + g_noise);
                    int32_t id_i32 = (int32_t)id;
                    if (score > best_score || (score == best_score && (best_id < 0 || id_i32 < best_id))) {
                        best_score = score;
                        best_id = id_i32;
                        best_gumbel = g_noise;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_score, m);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, m);
        float og = __shfl_xor_sync(0xFFFFFFFFu, best_gumbel, m);
        if (ov > best_score || (ov == best_score && oi >= 0 && (best_id < 0 || oi < best_id))) {
            best_score = ov;
            best_id = oi;
            best_gumbel = og;
        }
    }
    if (lane == 0u) {
        sh_val[warp_id] = best_score;
        sh_idx[warp_id] = best_id;
        sh_gumbel[warp_id] = best_gumbel;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float wv = sh_val[lane];
        int32_t wi = sh_idx[lane];
        float wg = sh_gumbel[lane];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, m);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, m);
            float og = __shfl_xor_sync(0xFFFFFFFFu, wg, m);
            if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                wv = ov;
                wi = oi;
                wg = og;
            }
        }
        if (lane == 0u) {
            int32_t chosen = (wi >= 0) ? wi : -1;
            out_tokens[b] = chosen;
            if (out_gumbel_noise) {
                out_gumbel_noise[b] = (wi >= 0) ? wg : 0.0f;
            }
            if (out_revidx_offset || out_revidx_word) {
                uint32_t rev_off = 0xFFFFFFFFu;
                uint32_t rev_word = 0xFFFFFFFFu;
                if (chosen >= 0) {
                    philox_gumbel_revidx_device((uint32_t)chosen, v_u32, &rev_off, &rev_word);
                }
                if (out_revidx_offset) out_revidx_offset[b] = rev_off;
                if (out_revidx_word) out_revidx_word[b] = rev_word;
            }
        }
    }
}

}  // namespace

extern "C" int es_philox_gumbel_max_sample_f32(
    int32_t* out_tokens,
    float* out_gumbel_noise,
    uint32_t* out_revidx_offset,
    uint32_t* out_revidx_word,
    const float* logits_f32,
    int32_t batch_size,
    int32_t vocab_size,
    float temperature,
    uint64_t seed,
    es_stream_t stream)
{
    if (!out_tokens || !logits_f32 || batch_size < 0 || vocab_size <= 0 || !isfinite(temperature)) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return ES_OK;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    philox_gumbel_max_sample_kernel<<<(unsigned)batch_size, PHILOX_GUMBEL_BLOCK_SIZE, 0, cu_stream>>>(
        out_tokens,
        out_gumbel_noise,
        out_revidx_offset,
        out_revidx_word,
        logits_f32,
        vocab_size,
        temperature,
        seed);
    return cudaGetLastError() == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}
