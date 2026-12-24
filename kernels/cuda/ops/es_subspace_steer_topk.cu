// Runtime subspace projection + tangential cap, pre-SiLU dimensionless
// z-needle shaving fused with SwiGLU, middle-band residual steering add,
// and 256-bin IEEE-754 float-order histogram / sampled-bound split-row radix top-k.

#include "es_kernels/es_gdn_ops_synth.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int ES_SUBSPACE_MAX_RANK = 1024;
constexpr int ES_HIST_TOPK_SPLIT_THRESHOLD = 6144;
constexpr int ES_HIST_TOPK_MAX_SPLITS = 64;
constexpr int ES_HIST_TOPK_SAMPLE_N = 2048;

__device__ __forceinline__ float ops_warp_sum_f32(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
    }
    return val;
}

__device__ __forceinline__ float ops_block_sum_f32(float val, float* sh_warp) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = static_cast<int>(blockDim.x >> 5);
    val = ops_warp_sum_f32(val);
    if (lane == 0) sh_warp[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane < num_warps) ? sh_warp[lane] : 0.0f;
        total = ops_warp_sum_f32(total);
        if (lane == 0) sh_warp[0] = total;
    }
    __syncthreads();
    return sh_warp[0];
}

__device__ __forceinline__ uint32_t es_float_to_ordered_u32(float x) {
    if (isnan(x)) return 0u;
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float es_ordered_u32_to_float(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    return __uint_as_float(u);
}

// ============================================================================
// 3. Zero-weight-copy runtime subspace projection + tangential cap
//    y = x - beta * (x @ Q^T) @ Q
//    Optional tangential projection y_perp _|_ ref and soft cap ||y|| <= cap*||ref||.
// ============================================================================
__global__ void es_subspace_project_f32_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ q_basis,
    const float* __restrict__ ref_in,
    float* __restrict__ out_buf,
    int32_t dim,
    int32_t rank,
    float beta,
    int32_t tangential,
    float cap_ratio)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float* x_row = x_in + static_cast<int64_t>(row) * dim;
    const float* ref_row = (ref_in != nullptr) ? (ref_in + static_cast<int64_t>(row) * dim) : nullptr;
    float* out_row = out_buf + static_cast<int64_t>(row) * dim;

    __shared__ float sh_warp[32];
    __shared__ float sh_coeff[ES_SUBSPACE_MAX_RANK];

    // Pass 1: Compute projection coefficients coeff[r] = <x_row, Q[r]>
    for (int32_t r = 0; r < rank; ++r) {
        const float* q_row = q_basis + static_cast<int64_t>(r) * dim;
        float dot = 0.0f;
        for (int32_t d = tid; d < dim; d += static_cast<int32_t>(blockDim.x)) {
            dot = fmaf(x_row[d], q_row[d], dot);
        }
        const float total = ops_block_sum_f32(dot, sh_warp);
        if (tid == 0) {
            sh_coeff[r] = beta * total;
        }
        __syncthreads();
    }

    // Pass 2: Emit y = x - sum_r (beta * coeff[r]) * Q[r]
    //         Also gather <y, ref> and ||ref||^2 if tangential or cap requested.
    const bool need_ref = (ref_row != nullptr) && (tangential != 0 || cap_ratio > 0.0f);
    float dot_yr = 0.0f;
    float norm2_ref = 0.0f;
    float norm2_y = 0.0f;

    for (int32_t d = tid; d < dim; d += static_cast<int32_t>(blockDim.x)) {
        float y = x_row[d];
        for (int32_t r = 0; r < rank; ++r) {
            y = fmaf(-sh_coeff[r], q_basis[static_cast<int64_t>(r) * dim + d], y);
        }
        out_row[d] = y;
        if (need_ref) {
            const float rv = ref_row[d];
            dot_yr = fmaf(y, rv, dot_yr);
            norm2_ref = fmaf(rv, rv, norm2_ref);
            norm2_y = fmaf(y, y, norm2_y);
        }
    }

    if (!need_ref) return;

    const float total_dot_yr = ops_block_sum_f32(dot_yr, sh_warp);
    const float total_norm2_ref = ops_block_sum_f32(norm2_ref, sh_warp);
    float total_norm2_y = ops_block_sum_f32(norm2_y, sh_warp);

    // Optional Pass 3: Tangential projection y_perp = y - (<y, ref>/||ref||^2) * ref
    if (tangential != 0 && total_norm2_ref > 1e-12f) {
        const float proj_alpha = total_dot_yr / total_norm2_ref;
        float norm2_perp = 0.0f;
        for (int32_t d = tid; d < dim; d += static_cast<int32_t>(blockDim.x)) {
            const float yp = fmaf(-proj_alpha, ref_row[d], out_row[d]);
            out_row[d] = yp;
            norm2_perp = fmaf(yp, yp, norm2_perp);
        }
        total_norm2_y = ops_block_sum_f32(norm2_perp, sh_warp);
    }

    // Optional Pass 4: Soft magnitude cap ||y|| <= cap_ratio * ||ref||
    if (cap_ratio > 0.0f) {
        const float norm_ref = sqrtf(fmaxf(total_norm2_ref, 0.0f));
        const float norm_y = sqrtf(fmaxf(total_norm2_y, 0.0f));
        const float limit = cap_ratio * norm_ref;
        float scale = 1.0f;
        if (limit <= 0.0f) {
            scale = 0.0f;
        } else if (norm_y > 1e-12f) {
            scale = (limit * tanhf(norm_y / limit)) / norm_y;
        }
        for (int32_t d = tid; d < dim; d += static_cast<int32_t>(blockDim.x)) {
            out_row[d] *= scale;
        }
    }
}

// ============================================================================
// 4a. Pre-SiLU dimensionless z-needle shaving fused with SwiGLU
//     g_sm = (g > 0) ? (s_g * c * tanh(g / (c * s_g))) : g   (f(0) == 0)
//     out  = silu(g_sm) * up
// ============================================================================
__device__ __forceinline__ float es_shave_and_swiglu(float g, float u, float cs) {
    if (!isfinite(g) || !isfinite(u)) return 0.0f;
    float g_sm = g;
    if (g > 0.0f && cs > 1e-12f) {
        g_sm = cs * tanhf(g / cs);
    }
    if (g_sm == 0.0f) return 0.0f;
    const float silu_g = __fdividef(g_sm, 1.0f + __expf(-g_sm));
    return silu_g * u;
}

__global__ void es_swiglu_zshave_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ row_scale,
    float* __restrict__ out,
    int32_t rows,
    int32_t cols,
    float default_scale,
    float shave_c)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;

    const int32_t r = static_cast<int32_t>(idx / cols);
    const float s_raw = (row_scale != nullptr) ? row_scale[r] : default_scale;
    const float s_g = (isfinite(s_raw) && s_raw > 0.0f) ? s_raw : default_scale;
    const float cs = s_g * shave_c;
    out[idx] = es_shave_and_swiglu(gate[idx], up[idx], cs);
}

// ============================================================================
// 4b. Middle-band residual steering add
// ============================================================================
__global__ void es_residual_steer_add_f32_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ steer_vec,
    const float* __restrict__ row_gate,
    float* __restrict__ out,
    int32_t rows,
    int32_t dim,
    float alpha)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * dim;
    if (idx >= total) return;

    const int32_t r = static_cast<int32_t>(idx / dim);
    const int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(r) * dim);
    const float g = (row_gate != nullptr) ? row_gate[r] : 1.0f;
    out[idx] = fmaf(alpha * g, steer_vec[d], residual[idx]);
}

__global__ void es_residual_copy_f32_kernel(
    const float* __restrict__ residual,
    float* __restrict__ out,
    int64_t total)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        out[idx] = residual[idx];
    }
}

// ============================================================================
// 5. 256-bin IEEE-754 float-order top-byte histogram top-k (N <= 6144)
//    + Sampled-bound split-row radix top-k (N > 6144)
// ============================================================================
struct EsTopkCand {
    uint32_t key;
    int32_t idx;
};

struct EsTopkRowMeta {
    uint32_t lb_key;
    uint32_t cand_count;
    uint32_t overflow;
    uint32_t pad;
};

// Descending exclusive prefix sum over 256 histogram bins in SMEM.
// After call: sh_desc_excl[b] = sum_{j = b+1}^{255} sh_hist[j].
// Uses warp-level scan (8 warps of 32) -> zero local arrays, zero spills.
__device__ __forceinline__ void es_desc_prefix_256(
    const uint32_t* sh_hist,
    uint32_t* sh_desc_excl,
    uint32_t* sh_warp_tot)
{
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int rev = 255 - tid;                     // 255..0
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    uint32_t v = sh_hist[rev];
    uint32_t incl = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) {
        sh_warp_tot[warp_id] = incl;
    }
    __syncthreads();

    if (warp_id == 0) {
        uint32_t wt = (lane < 8) ? sh_warp_tot[lane] : 0u;
        uint32_t wt_incl = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wt_incl, off);
            if (lane >= off) wt_incl += up;
        }
        if (lane < 8) {
            sh_warp_tot[lane] = wt_incl - wt; // exclusive warp offset
        }
    }
    __syncthreads();

    const uint32_t excl = (incl - v) + sh_warp_tot[warp_id];
    sh_desc_excl[rev] = excl;
    __syncthreads();
}

// Sort up to 256 (key, idx) pairs in SMEM descending by (key desc, idx asc)
// using parallel rank sort (exact, deterministic, zero spills).
__device__ __forceinline__ void es_sort_topk_smem(
    uint32_t* sh_keys,
    int32_t* sh_idxs,
    float* out_vals_row,
    int32_t* out_idx_row,
    int32_t k)
{
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < k) {
        const uint32_t my_k = sh_keys[tid];
        const int32_t my_i = sh_idxs[tid];
        int32_t rank = 0;
        for (int32_t j = 0; j < k; ++j) {
            const uint32_t ok = sh_keys[j];
            const int32_t oi = sh_idxs[j];
            if (ok > my_k || (ok == my_k && oi < my_i)) {
                ++rank;
            }
        }
        out_vals_row[rank] = es_ordered_u32_to_float(my_k);
        out_idx_row[rank] = my_i;
    }
    __syncthreads();
}

// Single-CTA 256-bin 4-pass IEEE-754 float-order radix top-k (N <= 6144)
__global__ void es_hist_topk_small_f32_kernel(
    const float* __restrict__ scores,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idx,
    int32_t n,
    int32_t k)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float* s_row = scores + static_cast<int64_t>(row) * n;
    float* ov_row = out_vals + static_cast<int64_t>(row) * k;
    int32_t* oi_row = out_idx + static_cast<int64_t>(row) * k;

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_desc_excl[256];
    __shared__ uint32_t sh_warp_tot[8];
    __shared__ uint32_t sh_sel_bin;
    __shared__ uint32_t sh_gt_pos;
    __shared__ uint32_t sh_eq_pos;
    __shared__ uint32_t sh_out_k[256];
    __shared__ int32_t sh_out_i[256];

    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    uint32_t rem_k = static_cast<uint32_t>(k);

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        atomicExch(&sh_hist[tid], 0u);
        __syncthreads();

        for (int32_t i = tid; i < n; i += 256) {
            const uint32_t key = es_float_to_ordered_u32(s_row[i]);
            if ((key & mask) == prefix) {
                atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        es_desc_prefix_256(sh_hist, sh_desc_excl, sh_warp_tot);

        if (tid == 0) sh_sel_bin = 0u;
        __syncthreads();

        const uint32_t excl = sh_desc_excl[tid];
        const uint32_t cnt = sh_hist[tid];
        if (cnt > 0u && excl < rem_k && (excl + cnt) >= rem_k) {
            sh_sel_bin = static_cast<uint32_t>(tid);
        }
        __syncthreads();

        const uint32_t b = sh_sel_bin;
        rem_k -= sh_desc_excl[b];
        prefix |= (b << shift);
        mask |= (0xFFu << shift);
        __syncthreads();
    }

    // prefix is the exact k-th largest ordered key; rem_k is exact count needed with key == prefix
    const uint32_t gt_count = static_cast<uint32_t>(k) - rem_k;
    if (tid == 0) {
        atomicExch(&sh_gt_pos, 0u);
        atomicExch(&sh_eq_pos, 0u);
    }
    __syncthreads();

    const bool use_smem_sort = (k <= 256);
    for (int32_t i = tid; i < n; i += 256) {
        const uint32_t key = es_float_to_ordered_u32(s_row[i]);
        if (key > prefix) {
            const uint32_t pos = atomicAdd(&sh_gt_pos, 1u);
            if (pos < gt_count) {
                if (use_smem_sort) {
                    sh_out_k[pos] = key;
                    sh_out_i[pos] = i;
                } else {
                    ov_row[pos] = es_ordered_u32_to_float(key);
                    oi_row[pos] = i;
                }
            }
        } else if (key == prefix) {
            const uint32_t eq_slot = atomicAdd(&sh_eq_pos, 1u);
            if (eq_slot < rem_k) {
                const uint32_t pos = gt_count + eq_slot;
                if (use_smem_sort) {
                    sh_out_k[pos] = key;
                    sh_out_i[pos] = i;
                } else {
                    ov_row[pos] = es_ordered_u32_to_float(key);
                    oi_row[pos] = i;
                }
            }
        }
    }
    __syncthreads();

    if (use_smem_sort) {
        es_sort_topk_smem(sh_out_k, sh_out_i, ov_row, oi_row, k);
    }
}

// Stage 1 (N > 6144): Sampled-bound estimation + zeroing per-row histogram & meta
__global__ void es_topk_sample_bound_kernel(
    const float* __restrict__ scores,
    uint32_t* __restrict__ row_hist,
    EsTopkRowMeta* __restrict__ row_meta,
    int32_t n,
    int32_t k)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float* s_row = scores + static_cast<int64_t>(row) * n;

    // Zero global 256-bin histogram for this row
    row_hist[static_cast<int64_t>(row) * 256 + tid] = 0u;

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_desc_excl[256];
    __shared__ uint32_t sh_warp_tot[8];
    __shared__ uint32_t sh_lb_bin;

    atomicExch(&sh_hist[tid], 0u);
    __syncthreads();

    const int32_t step = (n > ES_HIST_TOPK_SAMPLE_N) ? (n / ES_HIST_TOPK_SAMPLE_N) : 1;
    for (int32_t s = tid; s < ES_HIST_TOPK_SAMPLE_N; s += 256) {
        const int32_t idx = s * step;
        if (idx < n) {
            const uint32_t key = es_float_to_ordered_u32(s_row[idx]);
            atomicAdd(&sh_hist[key >> 24], 1u);
        }
    }
    __syncthreads();

    es_desc_prefix_256(sh_hist, sh_desc_excl, sh_warp_tot);

    // Conservative target in sample: scale k by sample rate with 4x safety margin (min 64)
    uint32_t scaled_k = static_cast<uint32_t>(
        (static_cast<int64_t>(k) * ES_HIST_TOPK_SAMPLE_N + n - 1) / n);
    uint32_t target = scaled_k * 4u;
    if (target < 64u) target = 64u;
    if (target > static_cast<uint32_t>(ES_HIST_TOPK_SAMPLE_N)) {
        target = static_cast<uint32_t>(ES_HIST_TOPK_SAMPLE_N);
    }

    if (tid == 0) sh_lb_bin = 0u;
    __syncthreads();

    const uint32_t excl = sh_desc_excl[tid];
    const uint32_t cnt = sh_hist[tid];
    if (cnt > 0u && excl < target && (excl + cnt) >= target) {
        sh_lb_bin = static_cast<uint32_t>(tid);
    }
    __syncthreads();

    if (tid == 0) {
        // Step down 1 bin for extra safety margin against sampling variance
        const uint32_t safe_bin = (sh_lb_bin > 0u) ? (sh_lb_bin - 1u) : 0u;
        EsTopkRowMeta m;
        m.lb_key = safe_bin << 24;
        m.cand_count = 0u;
        m.overflow = 0u;
        m.pad = 0u;
        row_meta[row] = m;
    }
}

// Stage 2 (N > 6144): Split-row parallel scan (grid = (splits, rows))
// Accumulates exact 256-bin top-byte histogram AND gathers candidates >= lb_key.
__global__ void es_topk_split_filter_kernel(
    const float* __restrict__ scores,
    uint32_t* __restrict__ row_hist,
    EsTopkRowMeta* __restrict__ row_meta,
    EsTopkCand* __restrict__ cands,
    int32_t n,
    int32_t splits,
    uint32_t cand_cap)
{
    const int32_t split = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t chunk = (n + splits - 1) / splits;
    const int32_t beg = split * chunk;
    int32_t end = beg + chunk;
    if (end > n) end = n;
    if (beg >= n) return;

    const float* s_row = scores + static_cast<int64_t>(row) * n;
    EsTopkRowMeta* meta = &row_meta[row];
    EsTopkCand* c_row = cands + static_cast<int64_t>(row) * cand_cap;
    const uint32_t lb_key = meta->lb_key;

    __shared__ uint32_t sh_hist[256];
    atomicExch(&sh_hist[tid], 0u);
    __syncthreads();

    for (int32_t i = beg + tid; i < end; i += 256) {
        const uint32_t key = es_float_to_ordered_u32(s_row[i]);
        atomicAdd(&sh_hist[key >> 24], 1u);
        if (key >= lb_key) {
            const uint32_t pos = atomicAdd(&meta->cand_count, 1u);
            if (pos < cand_cap) {
                c_row[pos].key = key;
                c_row[pos].idx = i;
            } else {
                atomicOr(&meta->overflow, 1u);
            }
        }
    }
    __syncthreads();

    const uint32_t bin_cnt = sh_hist[tid];
    if (bin_cnt > 0u) {
        atomicAdd(&row_hist[static_cast<int64_t>(row) * 256 + tid], bin_cnt);
    }
}

// Stage 3 (N > 6144): Radix finish on compacted candidates (fast path) or
// exact 3-pass fallback using the exact top-byte histogram (overflow/under-capture).
__global__ void es_topk_split_radix_finish_kernel(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ row_hist,
    const EsTopkRowMeta* __restrict__ row_meta,
    const EsTopkCand* __restrict__ cands,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idx,
    int32_t n,
    int32_t k,
    uint32_t cand_cap)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const float* s_row = scores + static_cast<int64_t>(row) * n;
    const EsTopkRowMeta meta = row_meta[row];
    const EsTopkCand* c_row = cands + static_cast<int64_t>(row) * cand_cap;
    float* ov_row = out_vals + static_cast<int64_t>(row) * k;
    int32_t* oi_row = out_idx + static_cast<int64_t>(row) * k;

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_desc_excl[256];
    __shared__ uint32_t sh_warp_tot[8];
    __shared__ uint32_t sh_sel_bin;
    __shared__ uint32_t sh_gt_pos;
    __shared__ uint32_t sh_eq_pos;
    __shared__ uint32_t sh_out_k[256];
    __shared__ int32_t sh_out_i[256];

    const bool fast_cands = (meta.overflow == 0u) && (meta.cand_count >= static_cast<uint32_t>(k));
    const bool use_smem_sort = (k <= 256);

    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    uint32_t rem_k = static_cast<uint32_t>(k);

    if (fast_cands) {
        const uint32_t nc = meta.cand_count;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            atomicExch(&sh_hist[tid], 0u);
            __syncthreads();

            for (uint32_t i = static_cast<uint32_t>(tid); i < nc; i += 256u) {
                const uint32_t key = c_row[i].key;
                if ((key & mask) == prefix) {
                    atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();

            es_desc_prefix_256(sh_hist, sh_desc_excl, sh_warp_tot);
            if (tid == 0) sh_sel_bin = 0u;
            __syncthreads();

            const uint32_t excl = sh_desc_excl[tid];
            const uint32_t cnt = sh_hist[tid];
            if (cnt > 0u && excl < rem_k && (excl + cnt) >= rem_k) {
                sh_sel_bin = static_cast<uint32_t>(tid);
            }
            __syncthreads();

            const uint32_t b = sh_sel_bin;
            rem_k -= sh_desc_excl[b];
            prefix |= (b << shift);
            mask |= (0xFFu << shift);
            __syncthreads();
        }

        const uint32_t gt_count = static_cast<uint32_t>(k) - rem_k;
        if (tid == 0) {
            atomicExch(&sh_gt_pos, 0u);
            atomicExch(&sh_eq_pos, 0u);
        }
        __syncthreads();

        for (uint32_t i = static_cast<uint32_t>(tid); i < nc; i += 256u) {
            const uint32_t key = c_row[i].key;
            const int32_t orig_idx = c_row[i].idx;
            if (key > prefix) {
                const uint32_t pos = atomicAdd(&sh_gt_pos, 1u);
                if (pos < gt_count) {
                    if (use_smem_sort) {
                        sh_out_k[pos] = key;
                        sh_out_i[pos] = orig_idx;
                    } else {
                        ov_row[pos] = es_ordered_u32_to_float(key);
                        oi_row[pos] = orig_idx;
                    }
                }
            } else if (key == prefix) {
                const uint32_t eq_slot = atomicAdd(&sh_eq_pos, 1u);
                if (eq_slot < rem_k) {
                    const uint32_t pos = gt_count + eq_slot;
                    if (use_smem_sort) {
                        sh_out_k[pos] = key;
                        sh_out_i[pos] = orig_idx;
                    } else {
                        ov_row[pos] = es_ordered_u32_to_float(key);
                        oi_row[pos] = orig_idx;
                    }
                }
            }
        }
        __syncthreads();
    } else {
        // Exact fallback using precomputed global top-byte histogram (pass 0 already done!)
        atomicExch(&sh_hist[tid], row_hist[static_cast<int64_t>(row) * 256 + tid]);
        __syncthreads();

        es_desc_prefix_256(sh_hist, sh_desc_excl, sh_warp_tot);
        if (tid == 0) sh_sel_bin = 0u;
        __syncthreads();

        const uint32_t excl0 = sh_desc_excl[tid];
        const uint32_t cnt0 = sh_hist[tid];
        if (cnt0 > 0u && excl0 < rem_k && (excl0 + cnt0) >= rem_k) {
            sh_sel_bin = static_cast<uint32_t>(tid);
        }
        __syncthreads();

        const uint32_t b0 = sh_sel_bin;
        rem_k -= sh_desc_excl[b0];
        prefix = b0 << 24;
        mask = 0xFF000000u;
        __syncthreads();

        // Remaining 3 passes (bytes 2, 1, 0) over full row
        #pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            atomicExch(&sh_hist[tid], 0u);
            __syncthreads();

            for (int32_t i = tid; i < n; i += 256) {
                const uint32_t key = es_float_to_ordered_u32(s_row[i]);
                if ((key & mask) == prefix) {
                    atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();

            es_desc_prefix_256(sh_hist, sh_desc_excl, sh_warp_tot);
            if (tid == 0) sh_sel_bin = 0u;
            __syncthreads();

            const uint32_t excl = sh_desc_excl[tid];
            const uint32_t cnt = sh_hist[tid];
            if (cnt > 0u && excl < rem_k && (excl + cnt) >= rem_k) {
                sh_sel_bin = static_cast<uint32_t>(tid);
            }
            __syncthreads();

            const uint32_t b = sh_sel_bin;
            rem_k -= sh_desc_excl[b];
            prefix |= (b << shift);
            mask |= (0xFFu << shift);
            __syncthreads();
        }

        const uint32_t gt_count = static_cast<uint32_t>(k) - rem_k;
        if (tid == 0) {
            atomicExch(&sh_gt_pos, 0u);
            atomicExch(&sh_eq_pos, 0u);
        }
        __syncthreads();

        for (int32_t i = tid; i < n; i += 256) {
            const uint32_t key = es_float_to_ordered_u32(s_row[i]);
            if (key > prefix) {
                const uint32_t pos = atomicAdd(&sh_gt_pos, 1u);
                if (pos < gt_count) {
                    if (use_smem_sort) {
                        sh_out_k[pos] = key;
                        sh_out_i[pos] = i;
                    } else {
                        ov_row[pos] = es_ordered_u32_to_float(key);
                        oi_row[pos] = i;
                    }
                }
            } else if (key == prefix) {
                const uint32_t eq_slot = atomicAdd(&sh_eq_pos, 1u);
                if (eq_slot < rem_k) {
                    const uint32_t pos = gt_count + eq_slot;
                    if (use_smem_sort) {
                        sh_out_k[pos] = key;
                        sh_out_i[pos] = i;
                    } else {
                        ov_row[pos] = es_ordered_u32_to_float(key);
                        oi_row[pos] = i;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (use_smem_sort) {
        es_sort_topk_smem(sh_out_k, sh_out_i, ov_row, oi_row, k);
    }
}

inline uint32_t es_topk_cand_cap_per_row(int32_t n, int32_t k) {
    // Allow generous candidate buffer (up to min(n, max(4096, 16*k)))
    int64_t cap = static_cast<int64_t>(k) * 16;
    if (cap < 4096) cap = 4096;
    if (cap > n) cap = n;
    return static_cast<uint32_t>(cap);
}

inline size_t es_align256(size_t v) {
    return (v + 255u) & ~static_cast<size_t>(255u);
}

} // namespace

extern "C" {

es_status_t es_subspace_project_f32(
    const float* x,
    const float* q,
    const float* ref,
    float* out,
    int32_t rows,
    int32_t dim,
    int32_t rank,
    float beta,
    int32_t tangential,
    float cap_ratio,
    es_stream_t stream)
{
    if (rows == 0) return ES_OK;
    if (!x || !out) return ES_ERR_INVALID_ARG;
    if (rank > 0 && !q) return ES_ERR_INVALID_ARG;
    if (rows < 0 || dim <= 0 || rank < 0 || rank > ES_SUBSPACE_MAX_RANK) return ES_ERR_INVALID_ARG;
    if (!isfinite(beta) || !isfinite(cap_ratio) || cap_ratio < 0.0f) return ES_ERR_INVALID_ARG;

    const dim3 grid(static_cast<unsigned int>(rows), 1u, 1u);
    const dim3 block(256u, 1u, 1u);
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    es_subspace_project_f32_kernel<<<grid, block, 0, cu_stream>>>(
        x, q, ref, out, dim, rank, beta, tangential, cap_ratio);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_swiglu_zshave_f32(
    const float* gate,
    const float* up,
    const float* row_scale,
    float* out,
    int32_t rows,
    int32_t cols,
    float default_scale,
    float shave_c,
    es_stream_t stream)
{
    if (rows == 0 || cols == 0) return ES_OK;
    if (!gate || !up || !out) return ES_ERR_INVALID_ARG;
    if (rows < 0 || cols < 0 || !isfinite(default_scale) || default_scale <= 0.0f) return ES_ERR_INVALID_ARG;
    if (!isfinite(shave_c) || shave_c <= 0.0f) return ES_ERR_INVALID_ARG;

    const int64_t total = static_cast<int64_t>(rows) * cols;
    const int32_t threads = 256;
    const int64_t blocks = (total + threads - 1) / threads;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    es_swiglu_zshave_f32_kernel<<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), 0, cu_stream>>>(
        gate, up, row_scale, out, rows, cols, default_scale, shave_c);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_residual_steer_add_f32(
    const float* residual,
    const float* steer_vec,
    const float* row_gate,
    float* out,
    int32_t rows,
    int32_t dim,
    int32_t layer_idx,
    int32_t band_start,
    int32_t band_end,
    float alpha,
    es_stream_t stream)
{
    if (rows == 0 || dim == 0) return ES_OK;
    if (!residual || !steer_vec || !out) return ES_ERR_INVALID_ARG;
    if (rows < 0 || dim < 0 || !isfinite(alpha)) return ES_ERR_INVALID_ARG;

    const int64_t total = static_cast<int64_t>(rows) * dim;
    const int32_t threads = 256;
    const int64_t blocks = (total + threads - 1) / threads;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    const bool in_band = (layer_idx >= band_start) && (layer_idx <= band_end) && (alpha != 0.0f);
    if (!in_band) {
        if (out == residual) return ES_OK;
        es_residual_copy_f32_kernel<<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), 0, cu_stream>>>(
            residual, out, total);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    es_residual_steer_add_f32_kernel<<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), 0, cu_stream>>>(
        residual, steer_vec, row_gate, out, rows, dim, alpha);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

size_t es_hist_topk_scratch_bytes(int32_t rows, int32_t n, int32_t k) {
    if (rows <= 0 || n <= ES_HIST_TOPK_SPLIT_THRESHOLD || k <= 0 || k > n) {
        return 0u;
    }
    const size_t hist_bytes = es_align256(static_cast<size_t>(rows) * 256u * sizeof(uint32_t));
    const size_t meta_bytes = es_align256(static_cast<size_t>(rows) * sizeof(EsTopkRowMeta));
    const uint32_t cand_cap = es_topk_cand_cap_per_row(n, k);
    const size_t cand_bytes = es_align256(static_cast<size_t>(rows) * static_cast<size_t>(cand_cap) * sizeof(EsTopkCand));
    return hist_bytes + meta_bytes + cand_bytes;
}

es_status_t es_hist_topk_f32(
    const float* scores,
    float* out_vals,
    int32_t* out_idx,
    void* scratch,
    size_t scratch_bytes,
    int32_t rows,
    int32_t n,
    int32_t k,
    es_stream_t stream)
{
    if (rows == 0) return ES_OK;
    if (!scores || !out_vals || !out_idx) return ES_ERR_INVALID_ARG;
    if (rows < 0 || n <= 0 || k <= 0 || k > n) return ES_ERR_INVALID_ARG;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (n <= ES_HIST_TOPK_SPLIT_THRESHOLD) {
        es_hist_topk_small_f32_kernel<<<static_cast<unsigned int>(rows), 256u, 0, cu_stream>>>(
            scores, out_vals, out_idx, n, k);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    const size_t need = es_hist_topk_scratch_bytes(rows, n, k);
    if (!scratch || scratch_bytes < need) return ES_ERR_INVALID_ARG;
    if (rows > 65535) return ES_ERR_INVALID_ARG;

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const size_t hist_bytes = es_align256(static_cast<size_t>(rows) * 256u * sizeof(uint32_t));
    const size_t meta_bytes = es_align256(static_cast<size_t>(rows) * sizeof(EsTopkRowMeta));
    const uint32_t cand_cap = es_topk_cand_cap_per_row(n, k);

    uint32_t* row_hist = reinterpret_cast<uint32_t*>(base);
    EsTopkRowMeta* row_meta = reinterpret_cast<EsTopkRowMeta*>(base + hist_bytes);
    EsTopkCand* cands = reinterpret_cast<EsTopkCand*>(base + hist_bytes + meta_bytes);

    int32_t splits = (n + 4095) / 4096;
    if (splits < 2) splits = 2;
    if (splits > ES_HIST_TOPK_MAX_SPLITS) splits = ES_HIST_TOPK_MAX_SPLITS;

    es_topk_sample_bound_kernel<<<static_cast<unsigned int>(rows), 256u, 0, cu_stream>>>(
        scores, row_hist, row_meta, n, k);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    const dim3 filter_grid(static_cast<unsigned int>(splits), static_cast<unsigned int>(rows), 1u);
    es_topk_split_filter_kernel<<<filter_grid, 256u, 0, cu_stream>>>(
        scores, row_hist, row_meta, cands, n, splits, cand_cap);
    if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;

    es_topk_split_radix_finish_kernel<<<static_cast<unsigned int>(rows), 256u, 0, cu_stream>>>(
        scores, row_hist, row_meta, cands, out_vals, out_idx, n, k, cand_cap);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

} // extern "C"
