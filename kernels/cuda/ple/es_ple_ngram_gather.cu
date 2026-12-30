#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "es_kernels/ops.h"

namespace {

// Fast modulo for positive head vocab size: single-mask fast path for power-of-two sizes.
__device__ __forceinline__ int64_t ple_fast_mod_u64(uint64_t mixed, int64_t sz) {
    if (sz <= 0) return 0;
    const uint64_t usz = (uint64_t)sz;
    return (int64_t)(((usz & (usz - 1ull)) == 0ull) ? (mixed & (usz - 1ull)) : (mixed % usz));
}

// Gather 1 head_dim row (BF16 -> FP16) with 1 warp; uses uint4 (8 BF16 -> 8 FP16) when aligned.
__device__ __forceinline__ void ple_copy_row_bf16_to_f16_warp(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int32_t head_dim,
    int lane)
{
    const bool vec_ok = ((head_dim & 7) == 0) &&
                        ((((uintptr_t)src) & 15u) == 0u) &&
                        ((((uintptr_t)dst) & 15u) == 0u);
    if (vec_ok) {
        const int n_vec = head_dim >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint4* dst_v = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < n_vec; i += 32) {
            const uint4 raw = src_v[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 out_u;
            __half2* h2 = reinterpret_cast<__half2*>(&out_u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                h2[j] = __float22half2_rn(__bfloat1622float2(b2[j]));
            }
            dst_v[i] = out_u;
        }
    } else {
        for (int d = lane; d < head_dim; d += 32) {
            dst[d] = __float2half(__bfloat162float(src[d]));
        }
    }
}

__device__ __forceinline__ void ple_zero_row_f16_warp(
    __half* __restrict__ dst,
    int32_t head_dim,
    int lane)
{
    const bool vec_ok = ((head_dim & 7) == 0) && ((((uintptr_t)dst) & 15u) == 0u);
    if (vec_ok) {
        const int n_vec = head_dim >> 3;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* dst_v = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < n_vec; i += 32) {
            dst_v[i] = z;
        }
    } else {
        const __half zh = __float2half(0.0f);
        for (int d = lane; d < head_dim; d += 32) {
            dst[d] = zh;
        }
    }
}

// Compute virtual history token at logical lag `s` (1 <= s <= ctx) counting
// backwards from just before row `r`, accounting for any earlier duplicate rows
// `p < r` that target the same `slot`. Purely read-only on `d_slot_tok_hist`.
__device__ __forceinline__ int64_t ple_read_virtual_hist(
    int32_t r,
    int32_t slot,
    int32_t ctx,
    int32_t s,
    const int32_t* __restrict__ d_token_ids,
    const int32_t* __restrict__ d_slots,
    const int32_t* __restrict__ slot_hist,
    bool has_dup_before,
    int32_t dup_count_before)
{
    if (!has_dup_before) {
        return (int64_t)slot_hist[ctx - s];
    }
    if (s > dup_count_before) {
        return (int64_t)slot_hist[ctx - (s - dup_count_before)];
    }
    // Walk backwards to find the s-th earlier row sharing `slot`.
    int seen = 0;
    for (int32_t p = r - 1; p >= 0; --p) {
        if (d_slots[p] == slot) {
            ++seen;
            if (seen == s) {
                return (int64_t)d_token_ids[p];
            }
        }
    }
    return (int64_t)slot_hist[ctx - 1];
}

// 1 warp per head; eliminates `idx / head_dim` and `smem_row_ids` barrier.
// When `update_hist != 0 && rows > 1`, `d_slot_tok_hist` is read-only here and
// updated by `es_ple_ngram_update_hist_kernel` to avoid duplicate-slot races.
__global__ void es_ple_ngram_gather_f16_kernel(
    const int32_t* __restrict__ d_token_ids,
    const int32_t* __restrict__ d_slots,
    int32_t* __restrict__ d_slot_tok_hist,
    const void* __restrict__ table_bf16_dev,
    const int64_t* __restrict__ d_head_offsets,
    const int64_t* __restrict__ d_head_vocab_sizes,
    const int64_t* __restrict__ d_layer_multipliers,
    void* __restrict__ out_f16,
    int32_t rows,
    int32_t ngram_size,
    int32_t heads_per_ngram,
    int32_t num_heads,
    int32_t head_dim,
    int64_t total_rows,
    int64_t eos_token_id,
    int32_t inline_update_hist)
{
    const int r = (int)blockIdx.x;
    if (r >= rows) {
        return;
    }

    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int num_warps = (int)(blockDim.x >> 5);
    const int ctx = ngram_size - 1;
    const int32_t tok = d_token_ids[r];
    const int32_t slot = d_slots[r];
    const int64_t row_elems = (int64_t)num_heads * (int64_t)head_dim;
    __half* out_row = reinterpret_cast<__half*>(out_f16) + (int64_t)r * row_elems;

    if (slot < 0) {
        for (int h = warp; h < num_heads; h += num_warps) {
            ple_zero_row_f16_warp(out_row + (int64_t)h * head_dim, head_dim, lane);
        }
        return;
    }

    const int32_t* slot_hist = d_slot_tok_hist + (int64_t)slot * (int64_t)ctx;
    int32_t dup_count_before = 0;
    if (rows > 1 && inline_update_hist == 0) {
        // Warp-parallel scan over prior rows to detect duplicate slots cleanly.
        int32_t local_cnt = 0;
        for (int32_t p = lane; p < r; p += 32) {
            if (d_slots[p] == slot) ++local_cnt;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_cnt += __shfl_xor_sync(0xFFFFFFFFu, local_cnt, off);
        }
        dup_count_before = local_cnt;
    }
    const bool has_dup_before = (dup_count_before > 0);

    // Compute segment length since most recent EOS in the virtual history once per warp.
    int pos_in_seg = 0;
    if (lane == 0) {
        pos_in_seg = ctx;
        for (int s = 1; s <= ctx; ++s) {
            const int64_t htok = ple_read_virtual_hist(
                r, slot, ctx, s, d_token_ids, d_slots, slot_hist, has_dup_before, dup_count_before);
            if (htok == eos_token_id) {
                pos_in_seg = s - 1;
                break;
            }
        }
    }
    pos_in_seg = __shfl_sync(0xFFFFFFFFu, pos_in_seg, 0);

    const __nv_bfloat16* tbl = reinterpret_cast<const __nv_bfloat16*>(table_bf16_dev);
    for (int h = warp; h < num_heads; h += num_warps) {
        int64_t row_id = -1;
        if (lane == 0) {
            const int ngram = 2 + (h / heads_per_ngram);
            uint64_t mixed = (uint64_t)(int64_t)tok * (uint64_t)d_layer_multipliers[0];
            for (int s = 1; s < ngram; ++s) {
                const int64_t src_tok = (pos_in_seg >= s && ctx >= s)
                    ? ple_read_virtual_hist(
                        r, slot, ctx, s, d_token_ids, d_slots, slot_hist, has_dup_before, dup_count_before)
                    : eos_token_id;
                mixed ^= (uint64_t)src_tok * (uint64_t)d_layer_multipliers[s];
            }
            const int64_t sz = d_head_vocab_sizes[h];
            row_id = (sz > 0) ? (ple_fast_mod_u64(mixed, sz) + d_head_offsets[h]) : -1;
        }
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, (uint32_t)((uint64_t)row_id), 0);
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, (uint32_t)(((uint64_t)row_id) >> 32), 0);
        row_id = (int64_t)(((uint64_t)hi << 32) | (uint64_t)lo);

        __half* dst = out_row + (int64_t)h * head_dim;
        if (row_id >= 0 && row_id < total_rows) {
            ple_copy_row_bf16_to_f16_warp(tbl + row_id * (int64_t)head_dim, dst, head_dim, lane);
        } else {
            ple_zero_row_f16_warp(dst, head_dim, lane);
        }
    }

    // Fast single-row inline update (rows == 1 cannot race with another CTA).
    if (inline_update_hist != 0 && ctx > 0) {
        __syncthreads();
        if (warp == 0) {
            int32_t* dst_hist = d_slot_tok_hist + (int64_t)slot * (int64_t)ctx;
            // Ring-buffer shift: keep all 32 lanes converged at __syncwarp().
            for (int base = 0; base < ctx; base += 32) {
                const int i = base + lane;
                int32_t next_v = 0;
                if (i < ctx) {
                    next_v = (i + 1 < ctx) ? dst_hist[i + 1] : tok;
                }
                __syncwarp();
                if (i < ctx) {
                    dst_hist[i] = next_v;
                }
            }
        }
    }
}

// Race-free history update for `rows > 1` and `update_hist != 0`:
// Only the LAST row targeting a given `slot` commits its updated window using a
// ring-buffer head pointer, eliminating duplicate-slot races and serial shifts.
__global__ void es_ple_ngram_update_hist_kernel(
    const int32_t* __restrict__ d_token_ids,
    const int32_t* __restrict__ d_slots,
    int32_t* __restrict__ d_slot_tok_hist,
    int32_t rows,
    int32_t ctx)
{
    const int r = (int)blockIdx.x;
    if (r >= rows || ctx <= 0) return;

    const int lane = (int)(threadIdx.x & 31);
    const int32_t slot = d_slots[r];
    if (slot < 0) return;

    // Skip if any later row also targets `slot`; that row commits the full sequence.
    bool has_later_dup = false;
    for (int32_t p = r + 1 + lane; p < rows; p += 32) {
        if (d_slots[p] == slot) has_later_dup = true;
    }
    if (__any_sync(0xFFFFFFFFu, has_later_dup)) return;

    // Count how many rows <= r target `slot` (in order).
    int32_t local_cnt = 0;
    for (int32_t p = lane; p <= r; p += 32) {
        if (d_slots[p] == slot) ++local_cnt;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_cnt += __shfl_xor_sync(0xFFFFFFFFu, local_cnt, off);
    }
    const int32_t dup_total = local_cnt;
    int32_t* slot_hist = d_slot_tok_hist + (int64_t)slot * (int64_t)ctx;

    if (dup_total == 1) {
        // Common unique-slot fast path: single parallel shift-by-1 via ring offset.
        const int32_t tok = d_token_ids[r];
        for (int base = 0; base < ctx; base += 32) {
            const int i = base + lane;
            int32_t val = 0;
            if (i < ctx) {
                val = (i + 1 < ctx) ? slot_hist[i + 1] : tok;
            }
            __syncwarp();
            if (i < ctx) {
                slot_hist[i] = val;
            }
        }
        return;
    }

    // Duplicate-slot path: commit the last `ctx` tokens from (old_hist ++ matching rows <= r)
    // using a ring-buffer head pointer without intermediate shifts.
    const int32_t keep_old = (dup_total < ctx) ? (ctx - dup_total) : 0;
    if (lane == 0) {
        if (keep_old > 0) {
            const int32_t src_off = ctx - keep_old;
            for (int i = 0; i < keep_old; ++i) {
                slot_hist[i] = slot_hist[src_off + i];
            }
        }
        int32_t write_idx = keep_old;
        // Walk backwards from `r` to fill the newest min(dup_total, ctx) slots.
        int32_t pos = ctx - 1;
        for (int32_t p = r; p >= 0 && pos >= write_idx; --p) {
            if (d_slots[p] == slot) {
                slot_hist[pos] = d_token_ids[p];
                --pos;
            }
        }
    }
}

}  // namespace

extern "C" es_status_t es_ple_ngram_gather_f16(
    const int32_t* d_token_ids,
    const int32_t* d_slots,
    int32_t* d_slot_tok_hist,
    const void* table_bf16_dev,
    const int64_t* d_head_offsets,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_layer_multipliers,
    void* out_f16,
    int32_t rows,
    int32_t ngram_size,
    int32_t heads_per_ngram,
    int32_t num_heads,
    int32_t head_dim,
    int64_t total_rows,
    int64_t eos_token_id,
    int32_t update_hist,
    es_stream_t stream) {
    if (rows < 0 || num_heads < 0 || head_dim < 0 || total_rows < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0 || num_heads == 0 || head_dim == 0) {
        return ES_OK;
    }
    if (!d_token_ids || !d_slots || !d_slot_tok_hist || !table_bf16_dev ||
        !d_head_offsets || !d_head_vocab_sizes || !d_layer_multipliers || !out_f16 ||
        ngram_size < 2 || heads_per_ngram <= 0 || num_heads > 64 ||
        heads_per_ngram > num_heads ||
        2 + (num_heads - 1) / heads_per_ngram > ngram_size) {
        return ES_ERR_INVALID_ARG;
    }
    const int warps = (num_heads < 8) ? num_heads : 8;
    const dim3 grid((unsigned int)rows, 1, 1);
    const dim3 block((unsigned int)(warps * 32), 1, 1);
    const int32_t inline_upd = (update_hist != 0 && rows == 1) ? 1 : 0;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    es_ple_ngram_gather_f16_kernel<<<grid, block, 0, cu_stream>>>(
        d_token_ids,
        d_slots,
        d_slot_tok_hist,
        table_bf16_dev,
        d_head_offsets,
        d_head_vocab_sizes,
        d_layer_multipliers,
        out_f16,
        rows,
        ngram_size,
        heads_per_ngram,
        num_heads,
        head_dim,
        total_rows,
        eos_token_id,
        inline_upd);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ES_ERR_CUDA;

    if (update_hist != 0 && rows > 1) {
        const int32_t ctx = ngram_size - 1;
        es_ple_ngram_update_hist_kernel<<<grid, dim3(32, 1, 1), 0, cu_stream>>>(
            d_token_ids, d_slots, d_slot_tok_hist, rows, ctx);
        err = cudaGetLastError();
    }
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}
