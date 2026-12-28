// Sparse MoE Descending-Bucket Dispatcher, Sliding-Window LRU Heat Planner,
// and OCP MXFP4 E2M1/E8M0 Exact Edge-Case Decoder.
// All LUTs use __device__ const (L1/RO-cache, zero __constant__ LUTs).
// Zero static per-device globals or thread_local scratch; STACK:0 LOCAL:0.

#include "es_kernels/es_gemv_moe_synth.h"
#include "es_kernels/moe.h"
#include "ops/ops_lat8_codec_internal.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int32_t kMaxBucketExperts = 1024;
constexpr int32_t kBucketSize = 32;

// OCP MXFP4 E2M1 magnitude LUT in __device__ const (L1/RO-cache, not __constant__).
__device__ const float kMxfp4E2m1MagLut[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

// Exact OCP E8M0 scale decoder:
//   u8 == 0   -> 2^-127 IEEE-754 FP32 subnormal (0x00400000)
//   u8 == 255 -> NaN sentinel flushed cleanly to 0.0f
//   1..254    -> 2^(u8 - 127) normal FP32 power of two
__device__ __forceinline__ float decode_ocp_e8m0_f32(uint8_t u) {
    if (u == 0xFFu) return 0.0f;
    if (u == 0x00u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ float decode_ocp_e2m1_f32(uint8_t nib) {
    const float mag = kMxfp4E2m1MagLut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

// ============================================================================
// 1. Descending Token-Count Bucketed Sparse MoE Dispatcher
// ============================================================================

__global__ void __launch_bounds__(256) moe_bucket_sort_experts_kernel(
    const int32_t* __restrict__ d_expert_ids,
    int32_t* __restrict__ d_out_sorted_experts,
    int32_t* __restrict__ d_out_sorted_counts,
    int32_t* __restrict__ d_out_expert_offsets,
    int32_t* __restrict__ d_out_bucket_max,
    int32_t* __restrict__ d_out_num_active,
    int32_t total_assignments,
    int32_t num_experts,
    int32_t pow2_n)
{
    __shared__ uint32_t s_counts[kMaxBucketExperts];
    __shared__ uint64_t s_keys[kMaxBucketExperts];

    const int32_t tid = threadIdx.x;
    const int32_t nthreads = blockDim.x;

    // 1. Zero histogram.
    for (int32_t i = tid; i < num_experts; i += nthreads) {
        atomicExch(&s_counts[i], 0u);
    }
    __syncthreads();

    // 2. Accumulate expert token counts (ignore negative / OOB pruned slots).
    for (int32_t idx = tid; idx < total_assignments; idx += nthreads) {
        const int32_t e = d_expert_ids[idx];
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_counts[e], 1u);
        }
    }
    __syncthreads();

    // 3. Pack sort keys: high 32 = count, low 32 = ~expert_id (tie-break: ascending ID).
    //    Padding slots beyond num_experts get key 0 so they sort to the end.
    for (int32_t i = tid; i < pow2_n; i += nthreads) {
        if (i < num_experts) {
            const uint32_t c = s_counts[i];
            const uint32_t inv_id = (c > 0u) ? (0xFFFFFFFFu - static_cast<uint32_t>(i)) : 0u;
            s_keys[i] = (static_cast<uint64_t>(c) << 32) | static_cast<uint64_t>(inv_id);
        } else {
            s_keys[i] = 0ull;
        }
    }
    __syncthreads();

    // 4. Bitonic sort descending on s_keys[0 .. pow2_n - 1].
    for (int32_t k = 2; k <= pow2_n; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t i = tid; i < pow2_n; i += nthreads) {
                const int32_t ixj = i ^ j;
                if (ixj > i) {
                    const bool want_desc = ((i & k) == 0);
                    const uint64_t ki = s_keys[i];
                    const uint64_t kj = s_keys[ixj];
                    const bool swap_needed = want_desc ? (ki < kj) : (ki > kj);
                    if (swap_needed) {
                        s_keys[i] = kj;
                        s_keys[ixj] = ki;
                    }
                }
            }
            __syncthreads();
        }
    }

    // 5. Unpack sorted experts and counts, and compute prefix sums + bucket maxima.
    for (int32_t i = tid; i < num_experts; i += nthreads) {
        const uint64_t key = s_keys[i];
        const uint32_t c = static_cast<uint32_t>(key >> 32);
        if (c > 0u) {
            const int32_t eid = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
            d_out_sorted_experts[i] = eid;
            d_out_sorted_counts[i] = static_cast<int32_t>(c);
        } else {
            d_out_sorted_experts[i] = -1;
            d_out_sorted_counts[i] = 0;
        }
        atomicExch(&s_counts[i], c);
    }
    __syncthreads();

    // Exclusive prefix sum + active count + bucket max (single thread over <= 1024 items).
    if (tid == 0) {
        int32_t running = 0;
        int32_t active = 0;
        const int32_t num_buckets = (num_experts + kBucketSize - 1) / kBucketSize;
        for (int32_t b = 0; b < num_buckets; ++b) {
            const int32_t first_idx = b * kBucketSize;
            d_out_bucket_max[b] = (first_idx < num_experts) ? static_cast<int32_t>(s_counts[first_idx]) : 0;
        }
        for (int32_t i = 0; i < num_experts; ++i) {
            d_out_expert_offsets[i] = running;
            const int32_t c = static_cast<int32_t>(s_counts[i]);
            if (c > 0) {
                ++active;
                running += c;
            }
        }
        d_out_expert_offsets[num_experts] = running;
        d_out_num_active[0] = active;
    }
}

// ============================================================================
// 2. Sliding-Window LRU Expert-Heat Planner with Hysteresis
// ============================================================================

__global__ void __launch_bounds__(256) moe_lru_heat_step_kernel(
    const int32_t* __restrict__ d_expert_counts,
    float* __restrict__ d_heat_ema,
    uint8_t* __restrict__ d_resident_mask,
    int32_t* __restrict__ d_last_swap_step,
    int32_t* __restrict__ d_out_evict_id,
    int32_t* __restrict__ d_out_promote_id,
    float* __restrict__ d_out_swap_gain,
    int32_t num_experts,
    int32_t current_step,
    float decay,
    float min_gain,
    int32_t min_steps,
    int32_t apply_swap)
{
    __shared__ float s_total_heat[8];
    __shared__ float s_min_res_heat[8];
    __shared__ int32_t s_min_res_id[8];
    __shared__ float s_max_cold_heat[8];
    __shared__ int32_t s_max_cold_id[8];

    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid >> 5;
    const int32_t lane_id = tid & 31;
    const int32_t nthreads = blockDim.x;
    const float one_minus_decay = 1.0f - decay;

    float local_total = 0.0f;
    float local_min_res = 3.402823466e+38f;
    int32_t local_min_res_id = -1;
    float local_max_cold = -1.0f;
    int32_t local_max_cold_id = -1;

    for (int32_t e = tid; e < num_experts; e += nthreads) {
        const float raw_prev = d_heat_ema[e];
        const float prev = isfinite(raw_prev) ? raw_prev : 0.0f;
        const float cnt = static_cast<float>(d_expert_counts[e] > 0 ? d_expert_counts[e] : 0);
        const float h = fmaf(decay, prev, one_minus_decay * cnt);
        d_heat_ema[e] = h;
        local_total += h;

        const bool eligible = (static_cast<int64_t>(current_step) -
                               static_cast<int64_t>(d_last_swap_step[e])) >= static_cast<int64_t>(min_steps);
        if (eligible) {
            if (d_resident_mask[e] != 0u) {
                if (local_min_res_id < 0 || h < local_min_res ||
                    (h == local_min_res && e < local_min_res_id)) {
                    local_min_res = h;
                    local_min_res_id = e;
                }
            } else {
                if (local_max_cold_id < 0 || h > local_max_cold ||
                    (h == local_max_cold && e < local_max_cold_id)) {
                    local_max_cold = h;
                    local_max_cold_id = e;
                }
            }
        }
    }

    // Warp reduction.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_total += __shfl_down_sync(0xffffffffu, local_total, off);

        const float o_min_h = __shfl_down_sync(0xffffffffu, local_min_res, off);
        const int32_t o_min_id = __shfl_down_sync(0xffffffffu, local_min_res_id, off);
        if (o_min_id >= 0 &&
            (local_min_res_id < 0 || o_min_h < local_min_res ||
             (o_min_h == local_min_res && o_min_id < local_min_res_id))) {
            local_min_res = o_min_h;
            local_min_res_id = o_min_id;
        }

        const float o_max_h = __shfl_down_sync(0xffffffffu, local_max_cold, off);
        const int32_t o_max_id = __shfl_down_sync(0xffffffffu, local_max_cold_id, off);
        if (o_max_id >= 0 &&
            (local_max_cold_id < 0 || o_max_h > local_max_cold ||
             (o_max_h == local_max_cold && o_max_id < local_max_cold_id))) {
            local_max_cold = o_max_h;
            local_max_cold_id = o_max_id;
        }
    }

    if (lane_id == 0) {
        s_total_heat[warp_id] = local_total;
        s_min_res_heat[warp_id] = local_min_res;
        s_min_res_id[warp_id] = local_min_res_id;
        s_max_cold_heat[warp_id] = local_max_cold;
        s_max_cold_id[warp_id] = local_max_cold_id;
    }
    __syncthreads();

    if (tid == 0) {
        const int32_t nwarps = nthreads >> 5;
        float total_heat = 0.0f;
        float best_evict_h = 3.402823466e+38f;
        int32_t best_evict_id = -1;
        float best_prom_h = -1.0f;
        int32_t best_prom_id = -1;

        for (int32_t w = 0; w < nwarps; ++w) {
            total_heat += s_total_heat[w];
            if (s_min_res_id[w] >= 0 &&
                (best_evict_id < 0 || s_min_res_heat[w] < best_evict_h ||
                 (s_min_res_heat[w] == best_evict_h && s_min_res_id[w] < best_evict_id))) {
                best_evict_h = s_min_res_heat[w];
                best_evict_id = s_min_res_id[w];
            }
            if (s_max_cold_id[w] >= 0 &&
                (best_prom_id < 0 || s_max_cold_heat[w] > best_prom_h ||
                 (s_max_cold_heat[w] == best_prom_h && s_max_cold_id[w] < best_prom_id))) {
                best_prom_h = s_max_cold_heat[w];
                best_prom_id = s_max_cold_id[w];
            }
        }

        int32_t evict_out = -1;
        int32_t prom_out = -1;
        float gain_out = 0.0f;
        if (best_evict_id >= 0 && best_prom_id >= 0 && total_heat > 0.0f) {
            const float gain = (best_prom_h - best_evict_h) / total_heat;
            if (gain >= min_gain) {
                evict_out = best_evict_id;
                prom_out = best_prom_id;
                gain_out = gain;
                if (apply_swap != 0) {
                    __threadfence();
                    d_resident_mask[evict_out] = 0u;
                    d_resident_mask[prom_out] = 1u;
                    d_last_swap_step[evict_out] = current_step;
                    d_last_swap_step[prom_out] = current_step;
                }
            }
        }
        d_out_evict_id[0] = evict_out;
        d_out_promote_id[0] = prom_out;
        d_out_swap_gain[0] = gain_out;
    }
}

// ============================================================================
// 3. OCP MXFP4 E2M1 / E8M0 Block Decoder (Exact Edge Cases)
// ============================================================================

__global__ void __launch_bounds__(256) mxfp4_e2m1_e8m0_decode_f32_kernel(
    const uint8_t* __restrict__ packed_e2m1,
    const uint8_t* __restrict__ scales_e8m0,
    float* __restrict__ out_f32,
    int32_t num_blocks)
{
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total_pairs = num_blocks * 16;
    if (tid >= total_pairs) return;

    const int32_t blk = tid >> 4;
    const int32_t pair_in_blk = tid & 15;
    const uint8_t u_scale = scales_e8m0[blk];
    const uint8_t byte_val = packed_e2m1[tid];

    float v0 = 0.0f;
    float v1 = 0.0f;
    if (u_scale != 0xFFu) {
        const float sc = decode_ocp_e8m0_f32(u_scale);
        v0 = decode_ocp_e2m1_f32(byte_val & 0x0Fu) * sc;
        v1 = decode_ocp_e2m1_f32((byte_val >> 4) & 0x0Fu) * sc;
    }

    const size_t out_idx = static_cast<size_t>(blk) * 32u + static_cast<size_t>(pair_in_blk) * 2u;
    out_f32[out_idx] = v0;
    out_f32[out_idx + 1] = v1;
}

}  // namespace

// ============================================================================
// C ABI Launchers
// ============================================================================

extern "C" es_status_t es_moe_bucket_sort_experts(
    const int32_t* d_expert_ids,
    int32_t* d_out_sorted_experts,
    int32_t* d_out_sorted_counts,
    int32_t* d_out_expert_offsets,
    int32_t* d_out_bucket_max,
    int32_t* d_out_num_active,
    int32_t num_tokens,
    int32_t top_k,
    int32_t num_experts,
    es_stream_t stream)
{
    if (!d_expert_ids || !d_out_sorted_experts || !d_out_sorted_counts ||
        !d_out_expert_offsets || !d_out_bucket_max || !d_out_num_active ||
        num_tokens <= 0 || top_k <= 0 || num_experts <= 0 || num_experts > kMaxBucketExperts) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total_64 = static_cast<int64_t>(num_tokens) * static_cast<int64_t>(top_k);
    if (total_64 <= 0 || total_64 > 0x7FFFFFFFLL) {
        return ES_ERR_INVALID_ARG;
    }
    int32_t pow2_n = 1;
    while (pow2_n < num_experts) pow2_n <<= 1;

    moe_bucket_sort_experts_kernel<<<1, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        d_expert_ids,
        d_out_sorted_experts,
        d_out_sorted_counts,
        d_out_expert_offsets,
        d_out_bucket_max,
        d_out_num_active,
        static_cast<int32_t>(total_64),
        num_experts,
        pow2_n);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_moe_lru_heat_step(
    const int32_t* d_expert_counts,
    float* d_heat_ema,
    uint8_t* d_resident_mask,
    int32_t* d_last_swap_step,
    int32_t* d_out_evict_id,
    int32_t* d_out_promote_id,
    float* d_out_swap_gain,
    int32_t num_experts,
    int32_t current_step,
    float decay,
    float min_gain,
    int32_t min_steps,
    int32_t apply_swap,
    es_stream_t stream)
{
    if (!d_expert_counts || !d_heat_ema || !d_resident_mask || !d_last_swap_step ||
        !d_out_evict_id || !d_out_promote_id || !d_out_swap_gain ||
        num_experts <= 0 || !isfinite(decay) || decay < 0.0f || decay >= 1.0f ||
        !isfinite(min_gain) || min_gain < 0.0f || min_steps < 0) {
        return ES_ERR_INVALID_ARG;
    }
    moe_lru_heat_step_kernel<<<1, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        d_expert_counts,
        d_heat_ema,
        d_resident_mask,
        d_last_swap_step,
        d_out_evict_id,
        d_out_promote_id,
        d_out_swap_gain,
        num_experts,
        current_step,
        decay,
        min_gain,
        min_steps,
        apply_swap);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

extern "C" es_status_t es_mxfp4_e2m1_e8m0_decode_f32(
    const uint8_t* packed_e2m1,
    const uint8_t* scales_e8m0,
    float* out_f32,
    int32_t num_blocks,
    es_stream_t stream)
{
    if (!packed_e2m1 || !scales_e8m0 || !out_f32 || num_blocks <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total_pairs = static_cast<int64_t>(num_blocks) * 16LL;
    if (total_pairs > 0x7FFFFFFFLL) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    const int32_t grid = static_cast<int32_t>((total_pairs + threads - 1) / threads);
    mxfp4_e2m1_e8m0_decode_f32_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        packed_e2m1,
        scales_e8m0,
        out_f32,
        num_blocks);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

namespace {

__global__ __launch_bounds__(128) void moe_lat8_dot_225bpw_kernel(
    const es_lat8::EsLat8Block64* __restrict__ blocks,
    const uint32_t* __restrict__ lut32,
    uint32_t lut_size,
    const float* __restrict__ x_f32,
    float* __restrict__ out_y_f32,
    int32_t out_rows,
    int32_t n_blocks)
{
    __shared__ uint32_t sh_lut[256];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t i = tid; i < lut_size; i += static_cast<uint32_t>(blockDim.x)) {
        sh_lut[i] = lut32[i];
    }
    __syncthreads();

    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    if (row >= out_rows) return;
    float acc = 0.0f;
    const es_lat8::EsLat8Block64* row_blks = blocks + static_cast<size_t>(row) * n_blocks;
    for (int32_t b = 0; b < n_blocks; ++b) {
        acc += es_lat8::dot_block64_lut32(row_blks + b, sh_lut, lut_size, x_f32 + static_cast<size_t>(b) * 64u);
    }
    out_y_f32[row] = acc;
}

}  // namespace

extern "C" es_status_t es_moe_lat8_dot_225bpw(
    const void* blocks_ptr,
    const uint32_t* lut32_ptr,
    uint32_t lut_size,
    const float* x_f32,
    float* out_y_f32,
    int32_t out_rows,
    int32_t n_blocks,
    es_stream_t stream)
{
    if (!blocks_ptr || !lut32_ptr || !x_f32 || !out_y_f32 ||
        lut_size == 0u || lut_size > 256u || out_rows <= 0 || n_blocks <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t threads = 128;
    const int32_t grid = (out_rows + threads - 1) / threads;
    moe_lat8_dot_225bpw_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const es_lat8::EsLat8Block64*>(blocks_ptr),
        lut32_ptr,
        lut_size,
        x_f32,
        out_y_f32,
        out_rows,
        n_blocks);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
