#include "es_kernels/ops.h"
#include "common/es_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int32_t atomic_load_acquire_gpu_s32(const int32_t* ptr) {
    int32_t val = 0;
    asm volatile("atom.acquire.gpu.global.add.s32 %0, [%1], 0;"
                 : "=r"(val)
                 : "l"(ptr)
                 : "memory");
    return val;
}

__device__ __forceinline__ int32_t atomic_add_release_gpu_s32(int32_t* ptr, int32_t inc) {
    int32_t old_val = 0;
    asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(old_val)
                 : "l"(ptr), "r"(inc)
                 : "memory");
    return old_val;
}

__device__ __forceinline__ void fence_proxy_async_global() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.global;" ::: "memory");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t val = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                 : "=l"(val)
                 : "l"(ptr)
                 : "memory");
    return val;
}

__device__ __forceinline__ void ptx_nanosleep_256() {
    asm volatile("nanosleep.u32 256;");
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// ============================================================================
// Epoch-counter dependency wait + early weight pre-load + folded
// RMSNorm with overlapped rstd + split-K reduce-add & self-zeroing workspace.
// ============================================================================

static constexpr int kFoldedNormThreads = 128;
static constexpr int kFoldedNormWarps = kFoldedNormThreads / 32;

// Stage 1: Early-loads read-only weight tiles before PDL/epoch dependency wait,
// then computes dot(x, w_folded) over this split's K-slice.
// When split_k == 1, overlaps rstd(x) in the same pass and writes y directly.
// When split_k > 1, atomically accumulates partial sums into d_workspace.
__global__ void folded_rmsnorm_splitk_stage1_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w_folded,
    const half* __restrict__ residual,
    float* __restrict__ d_workspace,
    const int32_t* __restrict__ d_dep_counter,
    int32_t* __restrict__ d_done_counter,
    half* __restrict__ y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t split_k,
    int32_t dep_target,
    int32_t epoch,
    float eps)
{
    const int n_base = static_cast<int>(blockIdx.x) * kFoldedNormWarps;
    const int row = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);
    if (row >= rows) return;

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col = n_base + warp_id;

    const int k_per_split = (k_dim + split_k - 1) / split_k;
    const int k_start = split_id * k_per_split;
    const int k_end = (k_start + k_per_split < k_dim) ? (k_start + k_per_split) : k_dim;

    // Early weight pre-load of the first K chunk into registers before
    // waiting on dynamic activation dependencies (PDL / epoch counter).
    float w_prefetch = 0.0f;
    const bool valid_col = (col < n_dim);
    const int first_k = k_start + lane;
    if (valid_col && first_k < k_end) {
        w_prefetch = __half2float(w_folded[static_cast<size_t>(col) * k_dim + first_k]);
    }

    // PDL dependency sync + epoch-counter acquire spin.
    // d_done_counter contract:
    //   - split_k == 1: stage1 increments once per (n_tile, row) CTA (total: gridDim.x * rows).
    //   - split_k > 1:  finalize increments once per row (total: rows) after all stage1 CTAs
    //                   and workspace self-zeroing complete.
    es_internal::es_pdl_wait();
    if (d_dep_counter != nullptr && dep_target > 0 && epoch > 0) {
        const int64_t needed64 = static_cast<int64_t>(dep_target) * static_cast<int64_t>(epoch);
        const int32_t needed = (needed64 > static_cast<int64_t>(INT32_MAX))
            ? INT32_MAX
            : static_cast<int32_t>(needed64);
        if (threadIdx.x == 0) {
            uint32_t spins = 0;
            int32_t dep_obs = atomic_load_acquire_gpu_s32(d_dep_counter);
            while (dep_obs < needed && spins < 1000000u) {
                ptx_nanosleep_256();
                dep_obs = atomic_load_acquire_gpu_s32(d_dep_counter);
                ++spins;
            }
            if (dep_obs < needed) {
                // Fail closed: never consume unready inputs or signal done after timeout.
                __trap();
            }
            fence_proxy_async_global();
        }
        __syncthreads();
    }

    const half* x_row = x + static_cast<size_t>(row) * k_dim;
    const half* w_row = valid_col ? (w_folded + static_cast<size_t>(col) * k_dim) : nullptr;

    float acc_dot = 0.0f;
    float acc_x2 = 0.0f;

    if (k_start < k_end) {
        if (first_k < k_end) {
            const float xv = __half2float(x_row[first_k]);
            if (valid_col) {
                acc_dot = fmaf(xv, w_prefetch, acc_dot);
            }
            if (split_k == 1) {
                acc_x2 = fmaf(xv, xv, acc_x2);
            }
        }
        for (int k = first_k + 32; k < k_end; k += 32) {
            const float xv = __half2float(x_row[k]);
            if (valid_col) {
                const float wv = __half2float(w_row[k]);
                acc_dot = fmaf(xv, wv, acc_dot);
            }
            if (split_k == 1) {
                acc_x2 = fmaf(xv, xv, acc_x2);
            }
        }
    }

    acc_dot = warp_reduce_sum_f32(acc_dot);
    if (split_k == 1) {
        // Epilogue rstd computed concurrently in the same K-loop.
        acc_x2 = warp_reduce_sum_f32(acc_x2);
        if (lane == 0 && valid_col) {
            const float rstd = rsqrtf(acc_x2 / static_cast<float>(k_dim) + eps);
            float out_val = acc_dot * rstd;
            if (residual != nullptr) {
                out_val += __half2float(residual[static_cast<size_t>(row) * n_dim + col]);
            }
            y[static_cast<size_t>(row) * n_dim + col] = __float2half(out_val);
        }
    } else {
        if (lane == 0 && valid_col) {
            atomicAdd(&d_workspace[static_cast<size_t>(row) * n_dim + col], acc_dot);
        }
    }

    if (d_done_counter != nullptr && split_k == 1) {
        __syncthreads();
        if (threadIdx.x == 0) {
            atomic_add_release_gpu_s32(d_done_counter, 1);
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

// Stage 2 (used when split_k > 1): Computes rstd(x[row]) in shared memory,
// applies rstd to accumulated split-K workspace, adds optional residual,
// stores FP16 y, and self-zeroes d_workspace in-place (zero cudaMemset).
__global__ void folded_rmsnorm_splitk_finalize_kernel(
    const half* __restrict__ x,
    const half* __restrict__ residual,
    float* __restrict__ d_workspace,
    int32_t* __restrict__ d_done_counter,
    half* __restrict__ y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    float eps)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;

    es_internal::es_pdl_wait();

    __shared__ float s_warp_x2[kFoldedNormWarps];
    __shared__ float s_rstd;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const half* x_row = x + static_cast<size_t>(row) * k_dim;
    float local_x2 = 0.0f;
    for (int k = tid; k < k_dim; k += kFoldedNormThreads) {
        const float xv = __half2float(x_row[k]);
        local_x2 = fmaf(xv, xv, local_x2);
    }
    local_x2 = warp_reduce_sum_f32(local_x2);
    if (lane == 0) {
        s_warp_x2[warp_id] = local_x2;
    }
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < kFoldedNormWarps; ++w) {
            tot += s_warp_x2[w];
        }
        s_rstd = rsqrtf(tot / static_cast<float>(k_dim) + eps);
    }
    __syncthreads();

    const float rstd = s_rstd;
    const size_t row_off = static_cast<size_t>(row) * n_dim;
    for (int col = tid; col < n_dim; col += kFoldedNormThreads) {
        const float sum_val = d_workspace[row_off + col];
        d_workspace[row_off + col] = 0.0f;  // Consumer self-zeroing
        float out_val = sum_val * rstd;
        if (residual != nullptr) {
            out_val += __half2float(residual[row_off + col]);
        }
        y[row_off + col] = __float2half(out_val);
    }
    __syncthreads();
    if (d_done_counter != nullptr && tid == 0) {
        atomic_add_release_gpu_s32(d_done_counter, 1);
    }
    es_internal::es_pdl_trigger_block();
}

// ============================================================================
// System-scope acquire spin-wait with nanosleep(256) + bounded timeout.
// ============================================================================

__global__ void sys_acquire_spin_wait_u64_kernel(
    const uint64_t* __restrict__ d_counter,
    uint64_t target_val,
    uint32_t max_spins,
    int32_t* __restrict__ d_status_out,
    uint64_t* __restrict__ d_observed_out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    uint64_t cur = ld_acquire_sys_u64(d_counter);
    uint32_t spins = 0;
    while (cur < target_val && spins < max_spins) {
        ptx_nanosleep_256();
        cur = ld_acquire_sys_u64(d_counter);
        ++spins;
    }

    if (d_observed_out != nullptr) {
        *d_observed_out = cur;
    }
    if (d_status_out != nullptr) {
        *d_status_out = (cur >= target_val) ? 0 : 1;
    }
}

// ============================================================================
// Stacked sibling LoRA A + block-diagonal B accumulate + bypass.
// ============================================================================

__global__ void lora_stacked_a_f16_kernel(
    const half* __restrict__ x,          // [rows, in_dim]
    const half* __restrict__ a_stacked,  // [total_rank, in_dim]
    float* __restrict__ d_mid_f32,       // [rows, total_rank]
    int32_t rows,
    int32_t in_dim,
    int32_t total_rank)
{
    const int r_idx = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows || r_idx >= total_rank) return;

    const half* x_row = x + static_cast<size_t>(row) * in_dim;
    const half* a_row = a_stacked + static_cast<size_t>(r_idx) * in_dim;

    float acc = 0.0f;
    for (int k = lane; k < in_dim; k += 32) {
        acc = fmaf(__half2float(x_row[k]), __half2float(a_row[k]), acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        d_mid_f32[static_cast<size_t>(row) * total_rank + r_idx] = acc;
    }
}

__global__ void lora_blockdiag_b_add_f16_kernel(
    const float* __restrict__ d_mid_f32,       // [rows, total_rank]
    const half* __restrict__ b_packed,         // packed [o_len[s], r_len[s]] per slice
    const int32_t* __restrict__ d_rank_off,
    const int32_t* __restrict__ d_rank_len,
    const int32_t* __restrict__ d_out_off,
    const int32_t* __restrict__ d_out_len,
    const int32_t* __restrict__ d_b_off,
    const float* __restrict__ d_slice_scales,
    half* __restrict__ y,                      // [rows, total_out_dim]
    int32_t rows,
    int32_t total_out_dim,
    int32_t total_rank,
    int32_t num_slices,
    float global_scale)
{
    const int slice = static_cast<int>(blockIdx.z);
    const int row = static_cast<int>(blockIdx.y);
    if (slice >= num_slices || row >= rows) return;

    const int r_len = d_rank_len[slice];
    const int o_len = d_out_len[slice];
    const float scale = d_slice_scales[slice] * global_scale;
    if (r_len <= 0 || o_len <= 0 || scale == 0.0f) return;

    const int local_out = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
    if (local_out >= o_len) return;

    const int r_off = d_rank_off[slice];
    const int o_off = d_out_off[slice];
    const int b_off = d_b_off[slice];
    const int dst_col = o_off + local_out;
    if (dst_col >= total_out_dim) return;

    const float* mid_ptr = d_mid_f32 + static_cast<size_t>(row) * total_rank + r_off;
    const half* b_row = b_packed + static_cast<size_t>(b_off) + static_cast<size_t>(local_out) * r_len;

    float acc = 0.0f;
    for (int r = 0; r < r_len; ++r) {
        acc = fmaf(mid_ptr[r], __half2float(b_row[r]), acc);
    }

    const size_t y_idx = static_cast<size_t>(row) * total_out_dim + dst_col;
    const float prev = __half2float(y[y_idx]);
    y[y_idx] = __float2half(fmaf(scale, acc, prev));
}

// ============================================================================
// Shared-Gumbel deterministic coupled speculative sampler.
// ============================================================================

__device__ __forceinline__ uint64_t splitmix64_hash(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double shared_gumbel_noise_f64(
    uint64_t seed, uint64_t step_counter, uint32_t token_id)
{
    uint64_t h = splitmix64_hash(seed ^ (step_counter * 0xD6E8FEB86659FD93ULL) ^
                                 (static_cast<uint64_t>(token_id) * 0xA0761D6478BD642FULL));
    // 52-bit uniform strictly inside (0, 1) with +0.5 ULP offset.
    const double u = (static_cast<double>(h >> 12) + 0.5) * (1.0 / 4503599627370496.0);
    return -log(-log(u));
}

static constexpr int kGumbelThreads = 256;
static constexpr int kGumbelWarps = kGumbelThreads / 32;

__global__ void shared_gumbel_couple_sample_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ d_out_tokens,
    float* __restrict__ d_out_scores,
    int32_t batch_size,
    int32_t vocab_size,
    float temperature,
    uint64_t seed,
    uint64_t base_counter)
{
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + static_cast<size_t>(b) * vocab_size;
    const uint64_t counter = base_counter + static_cast<uint64_t>(b);
    const bool greedy = !isfinite(temperature) || (temperature <= 0.0f);
    const double inv_temp = greedy ? 1.0 : (1.0 / static_cast<double>(temperature));

    double best_val = -1.0e300;
    int32_t best_idx = 0;
    bool has_val = false;

    for (int v = tid; v < vocab_size; v += kGumbelThreads) {
        const double lv = static_cast<double>(row[v]);
        const double score = greedy
            ? lv
            : (lv * inv_temp + shared_gumbel_noise_f64(seed, counter, static_cast<uint32_t>(v)));
        if (!has_val || score > best_val || (score == best_val && v < best_idx)) {
            best_val = score;
            best_idx = v;
            has_val = true;
        }
    }

    // Warp reduction.
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double other_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, offset);
        const int32_t other_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, offset);
        const int other_has = __shfl_xor_sync(0xFFFFFFFFu, has_val ? 1 : 0, offset);
        if (other_has && (!has_val || other_val > best_val ||
                          (other_val == best_val && other_idx < best_idx))) {
            best_val = other_val;
            best_idx = other_idx;
            has_val = true;
        }
    }

    __shared__ double s_val[kGumbelWarps];
    __shared__ int32_t s_idx[kGumbelWarps];
    __shared__ int32_t s_has[kGumbelWarps];

    if (lane == 0) {
        s_val[warp_id] = best_val;
        s_idx[warp_id] = best_idx;
        s_has[warp_id] = has_val ? 1 : 0;
    }
    __syncthreads();

    if (tid == 0) {
        double final_val = -1.0e300;
        int32_t final_idx = 0;
        bool final_has = false;
        for (int w = 0; w < kGumbelWarps; ++w) {
            if (s_has[w] && (!final_has || s_val[w] > final_val ||
                             (s_val[w] == final_val && s_idx[w] < final_idx))) {
                final_val = s_val[w];
                final_idx = s_idx[w];
                final_has = true;
            }
        }
        d_out_tokens[b] = final_idx;
        if (d_out_scores != nullptr) {
            d_out_scores[b] = static_cast<float>(final_val);
        }
    }
}

// ============================================================================
// 3-bit 0x64006400u magic-constant FP16 mantissa-inject MMA LM-head.
// ============================================================================

// Unpacks two consecutive 3-bit codes starting at element index k_even (even,
// within an 8-element 3-byte group) and dequantizes via 0x64006400u mantissa
// injection with zero int-to-float conversions.
__device__ __forceinline__ uint32_t unpack_3bit_pair_to_h2_bits(
    const uint8_t* row_bytes, int k_even, half2 magic_zp, half2 scale_h2)
{
    const int grp = k_even >> 3;
    const int sub = k_even & 7;  // 0, 2, 4, or 6
    const uint8_t* p = row_bytes + grp * 3;
    const uint32_t pack24 = static_cast<uint32_t>(p[0]) |
                            (static_cast<uint32_t>(p[1]) << 8) |
                            (static_cast<uint32_t>(p[2]) << 16);
    const int shift = sub * 3;
    const uint32_t c0 = (pack24 >> shift) & 0x7u;
    const uint32_t c1 = (pack24 >> (shift + 3)) & 0x7u;

    // 0x6400 is FP16 1024.0; OR-ing 3-bit code yields exact FP16 (1024 + code).
    const uint32_t raw_u32 = 0x64006400u | c0 | (c1 << 16);
    half2 h_raw = *reinterpret_cast<const half2*>(&raw_u32);
    half2 h_val = __hmul2(__hsub2(h_raw, magic_zp), scale_h2);
    return *reinterpret_cast<const uint32_t*>(&h_val);
}

// Each warp computes a 16 (vocab) x 8 (token rows) output tile via m16n8k16 MMA.
__global__ void lmhead_3bit_mma_f16_kernel(
    const half* __restrict__ x,               // [rows, k_dim]
    const uint8_t* __restrict__ w_codes_3b,   // [vocab_size, (k_dim / 8) * 3]
    const half* __restrict__ w_scales_f16,    // [vocab_size]
    const half* __restrict__ w_zeros_f16,     // [vocab_size]
    float* __restrict__ logits_f32,           // [rows, vocab_size]
    int32_t rows,
    int32_t vocab_size,
    int32_t k_dim)
{
    const int warp_m = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int row_tile = static_cast<int>(blockIdx.y) * 8;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const int v_base = warp_m * 16;
    if (v_base >= vocab_size) return;

    const int group_id = lane >> 2;  // 0..7
    const int t = lane & 3;          // 0..3
    const int row_bytes_stride = (k_dim >> 3) * 3;

    const int v0 = v_base + group_id;
    const int v1 = v_base + group_id + 8;
    const bool v0_ok = (v0 < vocab_size);
    const bool v1_ok = (v1 < vocab_size);

    const half h_magic = __ushort_as_half(0x6400u);
    const half2 magic_zp0 = v0_ok ? __half2half2(__hadd(h_magic, w_zeros_f16[v0])) : __half2half2(h_magic);
    const half2 scale0 = v0_ok ? __half2half2(w_scales_f16[v0]) : __half2half2(__float2half(0.0f));
    const half2 magic_zp1 = v1_ok ? __half2half2(__hadd(h_magic, w_zeros_f16[v1])) : __half2half2(h_magic);
    const half2 scale1 = v1_ok ? __half2half2(w_scales_f16[v1]) : __half2half2(__float2half(0.0f));

    const uint8_t* w_ptr0 = v0_ok ? (w_codes_3b + static_cast<size_t>(v0) * row_bytes_stride) : nullptr;
    const uint8_t* w_ptr1 = v1_ok ? (w_codes_3b + static_cast<size_t>(v1) * row_bytes_stride) : nullptr;

    const int tok_r = row_tile + group_id;
    const bool tok_ok = (tok_r < rows);
    const half* x_ptr = tok_ok ? (x + static_cast<size_t>(tok_r) * k_dim) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k = 0; k < k_dim; k += 16) {
        const int k_lo = k + 2 * t;
        const int k_hi = k + 8 + 2 * t;

        const uint32_t a0 = v0_ok ? unpack_3bit_pair_to_h2_bits(w_ptr0, k_lo, magic_zp0, scale0) : 0u;
        const uint32_t a1 = v1_ok ? unpack_3bit_pair_to_h2_bits(w_ptr1, k_lo, magic_zp1, scale1) : 0u;
        const uint32_t a2 = v0_ok ? unpack_3bit_pair_to_h2_bits(w_ptr0, k_hi, magic_zp0, scale0) : 0u;
        const uint32_t a3 = v1_ok ? unpack_3bit_pair_to_h2_bits(w_ptr1, k_hi, magic_zp1, scale1) : 0u;

        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        if (tok_ok) {
            half2 x_lo = __halves2half2(x_ptr[k_lo], x_ptr[k_lo + 1]);
            half2 x_hi = __halves2half2(x_ptr[k_hi], x_ptr[k_hi + 1]);
            b0 = *reinterpret_cast<const uint32_t*>(&x_lo);
            b1 = *reinterpret_cast<const uint32_t*>(&x_hi);
        }

        mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
    }

    const int c0 = row_tile + 2 * t;
    const int c1 = row_tile + 2 * t + 1;
    if (v0_ok && c0 < rows) logits_f32[static_cast<size_t>(c0) * vocab_size + v0] = d0;
    if (v0_ok && c1 < rows) logits_f32[static_cast<size_t>(c1) * vocab_size + v0] = d1;
    if (v1_ok && c0 < rows) logits_f32[static_cast<size_t>(c0) * vocab_size + v1] = d2;
    if (v1_ok && c1 < rows) logits_f32[static_cast<size_t>(c1) * vocab_size + v1] = d3;
}

// ============================================================================
// Zero-SMEM register-swizzled 128-point FWHT via warp shuffles.
// ============================================================================

__device__ __forceinline__ int fwht128_mma_swizzle_idx(int idx) {
    return (idx & ~15) + ((idx & 6) << 1) + ((idx & 8) >> 2) + (idx & 1);
}

__global__ void fwht128_nosmem_swizzle_f16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ scale_in,
    half* __restrict__ y,
    int32_t num_chunks,
    int32_t swizzle_out)
{
    const int chunk = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (chunk >= num_chunks) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int base_idx = lane * 4;
    const half* x_ptr = x + static_cast<size_t>(chunk) * 128;
    half* y_ptr = y + static_cast<size_t>(chunk) * 128;

    float v0 = __half2float(x_ptr[base_idx + 0]);
    float v1 = __half2float(x_ptr[base_idx + 1]);
    float v2 = __half2float(x_ptr[base_idx + 2]);
    float v3 = __half2float(x_ptr[base_idx + 3]);

    if (scale_in != nullptr) {
        v0 *= __half2float(scale_in[base_idx + 0]);
        v1 *= __half2float(scale_in[base_idx + 1]);
        v2 *= __half2float(scale_in[base_idx + 2]);
        v3 *= __half2float(scale_in[base_idx + 3]);
    }

    // 4-point in-register Walsh-Hadamard butterfly (stages 0 and 1).
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

    // 5-stage cross-lane warp-shuffle FWHT (stages 2..6, mask = 1, 2, 4, 8, 16).
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        const bool hi = ((lane & mask) != 0);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }

    constexpr float kInvSqrt128 = 0.08838834764831844f;
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    if (swizzle_out != 0) {
        y_ptr[fwht128_mma_swizzle_idx(base_idx + 0)] = __float2half(v0);
        y_ptr[fwht128_mma_swizzle_idx(base_idx + 1)] = __float2half(v1);
        y_ptr[fwht128_mma_swizzle_idx(base_idx + 2)] = __float2half(v2);
        y_ptr[fwht128_mma_swizzle_idx(base_idx + 3)] = __float2half(v3);
    } else {
        y_ptr[base_idx + 0] = __float2half(v0);
        y_ptr[base_idx + 1] = __float2half(v1);
        y_ptr[base_idx + 2] = __float2half(v2);
        y_ptr[base_idx + 3] = __float2half(v3);
    }
}

// ============================================================================
// Fused GDN compact decode prep (q/k/v split + L2 norm + gate prep, PDL).
// ============================================================================

__device__ __forceinline__ float fast_expf_gdn(float x) {
    constexpr float LOG2E = 1.4426950408889634f;
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x * LOG2E));
    return out;
}

__device__ __forceinline__ float stable_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return fast_expf_gdn(x);
    return log1pf(fast_expf_gdn(x));
}

__global__ void gdn_compact_decode_prep_f16_kernel(
    const half* __restrict__ qkv_packed,
    const half* __restrict__ a_raw,
    const half* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    half* __restrict__ q_out,
    half* __restrict__ k_out,
    half* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t val_dim,
    float eps)
{
    const int head_flat = static_cast<int>(blockIdx.x);
    const int total_heads = rows * num_heads;
    if (head_flat >= total_heads) return;

    es_internal::es_pdl_wait();

    const int row = head_flat / num_heads;
    const int h = head_flat - row * num_heads;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const int packed_stride = 2 * head_dim + val_dim;
    const half* src = qkv_packed + static_cast<size_t>(head_flat) * packed_stride;
    const half* src_q = src;
    const half* src_k = src + head_dim;
    const half* src_v = src + 2 * head_dim;

    half* dst_q = q_out + static_cast<size_t>(head_flat) * head_dim;
    half* dst_k = k_out + static_cast<size_t>(head_flat) * head_dim;
    half* dst_v = v_out + static_cast<size_t>(head_flat) * val_dim;

    // L2-norm sum for Q and K in one warp pass.
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float qv = __half2float(src_q[d]);
        const float kv = __half2float(src_k[d]);
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }
    q_sq = warp_reduce_sum_f32(q_sq);
    k_sq = warp_reduce_sum_f32(k_sq);

    const float q_inv = rsqrtf(q_sq + eps);
    const float k_inv = rsqrtf(k_sq + eps);

    for (int d = lane; d < head_dim; d += 32) {
        dst_q[d] = __float2half(__half2float(src_q[d]) * q_inv);
        dst_k[d] = __float2half(__half2float(src_k[d]) * k_inv);
    }
    for (int d = lane; d < val_dim; d += 32) {
        dst_v[d] = src_v[d];
    }

    if (lane == 0) {
        const float a_val = __half2float(a_raw[head_flat]) + dt_bias[h];
        const float sp = stable_softplus_f32(a_val);
        const float decay = fast_expf_gdn(-fast_expf_gdn(a_log[h]) * sp);
        g_out[head_flat] = decay;

        const float b_val = __half2float(b_raw[head_flat]);
        beta_out[head_flat] = __fdividef(1.0f, 1.0f + fast_expf_gdn(-b_val));
    }

    es_internal::es_pdl_trigger_warp();
}

// ============================================================================
// Compensated BF16-pair (hi, lo) Tensor-Core dot product.
// ============================================================================

__device__ __forceinline__ void split_f32_to_bf16_comp_u32(
    float v0, float v1, uint32_t& hi_u32, uint32_t& lo_u32, uint32_t& rem_u32)
{
    __nv_bfloat16 h0 = __float2bfloat16(v0);
    __nv_bfloat16 h1 = __float2bfloat16(v1);
    float r0 = v0 - __bfloat162float(h0);
    float r1 = v1 - __bfloat162float(h1);
    __nv_bfloat16 l0 = __float2bfloat16(r0);
    __nv_bfloat16 l1 = __float2bfloat16(r1);
    __nv_bfloat16 e0 = __float2bfloat16(r0 - __bfloat162float(l0));
    __nv_bfloat16 e1 = __float2bfloat16(r1 - __bfloat162float(l1));
    __nv_bfloat162 h2 = __halves2bfloat162(h0, h1);
    __nv_bfloat162 l2 = __halves2bfloat162(l0, l1);
    __nv_bfloat162 e2 = __halves2bfloat162(e0, e1);
    hi_u32 = *reinterpret_cast<const uint32_t*>(&h2);
    lo_u32 = *reinterpret_cast<const uint32_t*>(&l2);
    rem_u32 = *reinterpret_cast<const uint32_t*>(&e2);
}

// Each warp computes a 16 (rows) x 8 (n_dim) tile using compensated BF16-pair
// (hi, lo) + residual m16n8k16 MMA into FP32 accumulators (full FP32 accuracy).
__global__ void compensated_bf16_pair_dot_f32_kernel(
    const float* __restrict__ a,    // [rows, k_dim]
    const float* __restrict__ b,    // [n_dim, k_dim]
    float* __restrict__ out,        // [rows, n_dim]
    int32_t rows,
    int32_t n_dim,
    int32_t k_dim)
{
    const int warp_m = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int n_base = static_cast<int>(blockIdx.y) * 8;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const int m_base = warp_m * 16;
    if (m_base >= rows || n_base >= n_dim) return;

    const int group_id = lane >> 2;  // 0..7
    const int t = lane & 3;          // 0..3

    const int m0 = m_base + group_id;
    const int m1 = m_base + group_id + 8;
    const int nb = n_base + group_id;
    const bool m0_ok = (m0 < rows);
    const bool m1_ok = (m1 < rows);
    const bool nb_ok = (nb < n_dim);

    const float* a_ptr0 = m0_ok ? (a + static_cast<size_t>(m0) * k_dim) : nullptr;
    const float* a_ptr1 = m1_ok ? (a + static_cast<size_t>(m1) * k_dim) : nullptr;
    const float* b_ptr = nb_ok ? (b + static_cast<size_t>(nb) * k_dim) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    auto load_comp = [k_dim](const float* ptr, bool ok, int k_idx,
                             uint32_t& hi, uint32_t& lo, uint32_t& rem) {
        if (!ok) {
            hi = 0u;
            lo = 0u;
            rem = 0u;
            return;
        }
        const float v0 = (k_idx < k_dim) ? ptr[k_idx] : 0.0f;
        const float v1 = (k_idx + 1 < k_dim) ? ptr[k_idx + 1] : 0.0f;
        split_f32_to_bf16_comp_u32(v0, v1, hi, lo, rem);
    };

    for (int k = 0; k < k_dim; k += 16) {
        const int k_lo = k + 2 * t;
        const int k_hi = k + 8 + 2 * t;

        uint32_t ah0, al0, ae0, ah1, al1, ae1, ah2, al2, ae2, ah3, al3, ae3;
        uint32_t bh0, bl0, be0, bh1, bl1, be1;

        load_comp(a_ptr0, m0_ok, k_lo, ah0, al0, ae0);
        load_comp(a_ptr1, m1_ok, k_lo, ah1, al1, ae1);
        load_comp(a_ptr0, m0_ok, k_hi, ah2, al2, ae2);
        load_comp(a_ptr1, m1_ok, k_hi, ah3, al3, ae3);
        load_comp(b_ptr, nb_ok, k_lo, bh0, bl0, be0);
        load_comp(b_ptr, nb_ok, k_hi, bh1, bl1, be1);

        // Primary BF16-pair expansion: A_hi*B_hi + A_hi*B_lo + A_lo*B_hi + A_lo*B_lo
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1, d0, d1, d2, d3);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1, d0, d1, d2, d3);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1, d0, d1, d2, d3);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, al0, al1, al2, al3, bl0, bl1, d0, d1, d2, d3);
        // Residual correction terms for full 23-bit FP32 accuracy on ill-conditioned inputs
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, be0, be1, d0, d1, d2, d3);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, ae0, ae1, ae2, ae3, bh0, bh1, d0, d1, d2, d3);
    }

    const int n0 = n_base + 2 * t;
    const int n1 = n_base + 2 * t + 1;
    if (m0_ok && n0 < n_dim) out[static_cast<size_t>(m0) * n_dim + n0] = d0;
    if (m0_ok && n1 < n_dim) out[static_cast<size_t>(m0) * n_dim + n1] = d1;
    if (m1_ok && n0 < n_dim) out[static_cast<size_t>(m1) * n_dim + n0] = d2;
    if (m1_ok && n1 < n_dim) out[static_cast<size_t>(m1) * n_dim + n1] = d3;
}

}  // namespace

extern "C" {

es_status_t es_folded_rmsnorm_splitk_add_f16(
    const void* x,
    const void* w_folded,
    const void* residual,
    float* d_workspace,
    int32_t* d_dep_counter,
    int32_t* d_done_counter,
    void* y,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    int32_t split_k,
    int32_t dep_target,
    int32_t epoch,
    float eps,
    es_stream_t stream)
{
    if (!x || !w_folded || !y || rows <= 0 || k_dim <= 0 || n_dim <= 0 || split_k <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (split_k > 1 && !d_workspace) {
        return ES_ERR_INVALID_ARG;
    }
    if (d_dep_counter != nullptr && dep_target > 0 && epoch <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid1(static_cast<unsigned int>((n_dim + kFoldedNormWarps - 1) / kFoldedNormWarps),
               static_cast<unsigned int>(rows),
               static_cast<unsigned int>(split_k));
    dim3 block1(kFoldedNormThreads);

    cudaError_t err = es_internal::launch_kernel_pdl(
        folded_rmsnorm_splitk_stage1_kernel,
        grid1,
        block1,
        0,
        cu_stream,
        reinterpret_cast<const half*>(x),
        reinterpret_cast<const half*>(w_folded),
        reinterpret_cast<const half*>(residual),
        d_workspace,
        d_dep_counter,
        d_done_counter,
        reinterpret_cast<half*>(y),
        rows,
        k_dim,
        n_dim,
        split_k,
        dep_target,
        epoch,
        eps);
    if (err != cudaSuccess) return ES_ERR_CUDA;

    if (split_k > 1) {
        dim3 grid2(static_cast<unsigned int>(rows));
        dim3 block2(kFoldedNormThreads);
        err = es_internal::launch_kernel_pdl(
            folded_rmsnorm_splitk_finalize_kernel,
            grid2,
            block2,
            0,
            cu_stream,
            reinterpret_cast<const half*>(x),
            reinterpret_cast<const half*>(residual),
            d_workspace,
            d_done_counter,
            reinterpret_cast<half*>(y),
            rows,
            k_dim,
            n_dim,
            eps);
        if (err != cudaSuccess) return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_sys_acquire_spin_wait_u64(
    const uint64_t* d_counter,
    uint64_t target_val,
    uint32_t max_spins,
    int32_t* d_status_out,
    uint64_t* d_observed_out,
    es_stream_t stream)
{
    if (!d_counter) return ES_ERR_INVALID_ARG;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    sys_acquire_spin_wait_u64_kernel<<<1, 32, 0, cu_stream>>>(
        d_counter, target_val, max_spins, d_status_out, d_observed_out);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lora_stacked_sibling_blockdiag_f16(
    const void* x,
    const void* a_stacked,
    const void* b_packed,
    const int32_t* d_rank_off,
    const int32_t* d_rank_len,
    const int32_t* d_out_off,
    const int32_t* d_out_len,
    const int32_t* d_b_off,
    const float* d_slice_scales,
    float* d_mid_f32,
    void* y,
    int32_t rows,
    int32_t in_dim,
    int32_t total_out_dim,
    int32_t total_rank,
    int32_t num_slices,
    float global_scale,
    int32_t bypass_flag,
    es_stream_t stream)
{
    if (rows <= 0 || in_dim <= 0 || total_out_dim <= 0 || num_slices < 0 || total_rank < 0) {
        return ES_ERR_INVALID_ARG;
    }
    // Zero-LoRA exact passthrough bypass.
    if (bypass_flag != 0 || total_rank == 0 || num_slices == 0 || global_scale == 0.0f) {
        return ES_OK;
    }
    if (!x || !a_stacked || !b_packed || !d_rank_off || !d_rank_len ||
        !d_out_off || !d_out_len || !d_b_off || !d_slice_scales || !d_mid_f32 || !y) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    // Stage 1: Single stacked A projection across all sibling slices.
    dim3 grid_a(static_cast<unsigned int>((total_rank + 3) / 4),
                static_cast<unsigned int>(rows));
    dim3 block_a(128);
    lora_stacked_a_f16_kernel<<<grid_a, block_a, 0, cu_stream>>>(
        reinterpret_cast<const half*>(x),
        reinterpret_cast<const half*>(a_stacked),
        d_mid_f32,
        rows,
        in_dim,
        total_rank);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    // Stage 2: Block-diagonal B projection & fused accumulate into y.
    dim3 grid_b(static_cast<unsigned int>((total_out_dim + 127) / 128),
                static_cast<unsigned int>(rows),
                static_cast<unsigned int>(num_slices));
    dim3 block_b(128);
    lora_blockdiag_b_add_f16_kernel<<<grid_b, block_b, 0, cu_stream>>>(
        d_mid_f32,
        reinterpret_cast<const half*>(b_packed),
        d_rank_off,
        d_rank_len,
        d_out_off,
        d_out_len,
        d_b_off,
        d_slice_scales,
        reinterpret_cast<half*>(y),
        rows,
        total_out_dim,
        total_rank,
        num_slices,
        global_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_shared_gumbel_couple_sample_f32(
    const float* logits,
    int32_t* d_out_tokens,
    float* d_out_scores,
    int32_t batch_size,
    int32_t vocab_size,
    float temperature,
    uint64_t seed,
    uint64_t base_counter,
    es_stream_t stream)
{
    if (!logits || !d_out_tokens || batch_size <= 0 || vocab_size <= 0 || !isfinite(temperature)) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    shared_gumbel_couple_sample_kernel<<<static_cast<unsigned int>(batch_size),
                                         kGumbelThreads, 0, cu_stream>>>(
        logits, d_out_tokens, d_out_scores, batch_size, vocab_size,
        temperature, seed, base_counter);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_lmhead_3bit_mma_f16(
    const void* x,
    const uint8_t* w_codes_3b,
    const void* w_scales_f16,
    const void* w_zeros_f16,
    float* logits_f32,
    int32_t rows,
    int32_t vocab_size,
    int32_t k_dim,
    es_stream_t stream)
{
    if (!x || !w_codes_3b || !w_scales_f16 || !w_zeros_f16 || !logits_f32 ||
        rows <= 0 || vocab_size <= 0 || k_dim <= 0 || (k_dim & 15) != 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int num_warps_m = (vocab_size + 15) / 16;
    dim3 grid(static_cast<unsigned int>((num_warps_m + 3) / 4),
              static_cast<unsigned int>((rows + 7) / 8));
    dim3 block(128);
    lmhead_3bit_mma_f16_kernel<<<grid, block, 0, cu_stream>>>(
        reinterpret_cast<const half*>(x),
        w_codes_3b,
        reinterpret_cast<const half*>(w_scales_f16),
        reinterpret_cast<const half*>(w_zeros_f16),
        logits_f32,
        rows,
        vocab_size,
        k_dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_fwht128_nosmem_swizzle_f16(
    const void* x,
    const void* scale_in,
    void* y,
    int32_t num_chunks,
    int32_t swizzle_out,
    es_stream_t stream)
{
    if (!x || !y || num_chunks <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<unsigned int>((num_chunks + 3) / 4));
    dim3 block(128);
    fwht128_nosmem_swizzle_f16_kernel<<<grid, block, 0, cu_stream>>>(
        reinterpret_cast<const half*>(x),
        reinterpret_cast<const half*>(scale_in),
        reinterpret_cast<half*>(y),
        num_chunks,
        swizzle_out);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_gdn_compact_decode_prep_f16(
    const void* qkv_packed,
    const void* a_raw,
    const void* b_raw,
    const float* a_log,
    const float* dt_bias,
    void* q_out,
    void* k_out,
    void* v_out,
    float* g_out,
    float* beta_out,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t val_dim,
    float eps,
    es_stream_t stream)
{
    if (!qkv_packed || !a_raw || !b_raw || !a_log || !dt_bias ||
        !q_out || !k_out || !v_out || !g_out || !beta_out ||
        rows <= 0 || num_heads <= 0 || head_dim <= 0 || val_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<unsigned int>(rows * num_heads));
    dim3 block(32);
    cudaError_t err = es_internal::launch_kernel_pdl(
        gdn_compact_decode_prep_f16_kernel,
        grid,
        block,
        0,
        cu_stream,
        reinterpret_cast<const half*>(qkv_packed),
        reinterpret_cast<const half*>(a_raw),
        reinterpret_cast<const half*>(b_raw),
        a_log,
        dt_bias,
        reinterpret_cast<half*>(q_out),
        reinterpret_cast<half*>(k_out),
        reinterpret_cast<half*>(v_out),
        g_out,
        beta_out,
        rows,
        num_heads,
        head_dim,
        val_dim,
        eps);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_compensated_bf16_pair_dot_f32(
    const float* a,
    const float* b,
    float* out,
    int32_t rows,
    int32_t n_dim,
    int32_t k_dim,
    es_stream_t stream)
{
    if (!a || !b || !out || rows <= 0 || n_dim <= 0 || k_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int num_warps_m = (rows + 15) / 16;
    dim3 grid(static_cast<unsigned int>((num_warps_m + 3) / 4),
              static_cast<unsigned int>((n_dim + 7) / 8));
    dim3 block(128);
    compensated_bf16_pair_dot_f32_kernel<<<grid, block, 0, cu_stream>>>(
        a, b, out, rows, n_dim, k_dim);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
