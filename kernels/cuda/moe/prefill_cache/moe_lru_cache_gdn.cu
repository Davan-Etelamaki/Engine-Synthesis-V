#include "es_kernels/moe.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// ============================================================================
// 100% GPU-Side Zero-Host-Sync LRU MoE Expert Slot Cache
// ============================================================================
// Keeps expert_slot[num_experts], slot_expert[num_slots], slot_stamp[num_slots],
// and clock_dev[1] entirely in GPU memory (CUDA-graph capturable, 0 host sync).
// Fast path (all-hit, num_req <= 32): 1 warp checks __any_sync, deduplicates via
// __match_any_sync, updates slot_stamp, writes out_slots, sets miss_count = 0.
// Miss path: pins all hitting experts in the batch with `now`, cooperatively
// selects minimum-timestamp victims (preferring empty slots, never evicting
// slots stamped `now` or permanently pinned with `~0ULL`), updates tables,
// and emits (miss_expert, miss_slot) pairs.

constexpr uint64_t kPinnedSlotStamp = ~0ULL;

__global__ void moe_gpu_lru_cache_update_kernel(
    int32_t* __restrict__ expert_slot,
    int32_t* __restrict__ slot_expert,
    uint64_t* __restrict__ slot_stamp,
    uint64_t* __restrict__ clock_dev,
    const int32_t* __restrict__ req_experts,
    int32_t* __restrict__ out_slots,
    int32_t* __restrict__ out_miss_experts,
    int32_t* __restrict__ out_miss_slots,
    int32_t* __restrict__ out_miss_count,
    int32_t num_experts,
    int32_t num_slots,
    int32_t num_req)
{
    if (blockIdx.x != 0) return;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x >= 32) return;

    // Advance device logical clock once per call.
    uint64_t now = 0ULL;
    if (lane == 0) {
        now = *clock_dev + 1ULL;
        *clock_dev = now;
    }
    now = __shfl_sync(0xffffffffu, now, 0);

    // Fast 1-warp path when num_req <= 32.
    if (num_req <= 32) {
        const bool in = (lane < num_req);
        const int32_t e = in ? req_experts[lane] : -1;
        const bool valid = in && (e >= 0) && (e < num_experts);
        int32_t s = valid ? expert_slot[e] : -1;

        const bool any_miss = (__any_sync(0xffffffffu, valid && (s < 0)) != 0);

        if (!any_miss) {
            // All-hit fast path: deduplicate experts via __match_any_sync and stamp once.
            const uint32_t valid_mask = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const uint32_t same = __match_any_sync(valid_mask, e);
                const int leader = __ffs(static_cast<int>(same)) - 1;
                if (lane == leader && slot_stamp[s] != kPinnedSlotStamp) {
                    slot_stamp[s] = now;
                }
                out_slots[lane] = s;
            } else if (in) {
                out_slots[lane] = -1;
            }
            if (lane == 0) {
                *out_miss_count = 0;
            }
            return;
        }

        // Miss path: first pin all hitting experts in this batch so none are evicted.
        const uint32_t hit_mask = __ballot_sync(0xffffffffu, valid && (s >= 0));
        if (valid && (s >= 0)) {
            const uint32_t same = __match_any_sync(hit_mask, e);
            const int leader = __ffs(static_cast<int>(same)) - 1;
            if (lane == leader && slot_stamp[s] != kPinnedSlotStamp) {
                slot_stamp[s] = now;
            }
        }
        __syncwarp();

        // Collect deduplicated missing experts across lanes.
        const uint32_t miss_mask = __ballot_sync(0xffffffffu, valid && (s < 0));
        bool is_unique_miss = false;
        if (valid && (s < 0)) {
            const uint32_t same = __match_any_sync(miss_mask, e);
            const int leader = __ffs(static_cast<int>(same)) - 1;
            is_unique_miss = (lane == leader);
        }
        uint32_t uniq_mask = __ballot_sync(0xffffffffu, is_unique_miss);

        int32_t miss_idx = 0;
        bool alloc_failed = false;
        while (uniq_mask != 0u) {
            const int src_lane = __ffs(static_cast<int>(uniq_mask)) - 1;
            uniq_mask &= (uniq_mask - 1u);
            const int32_t e_miss = __shfl_sync(0xffffffffu, e, src_lane);

            // Cooperative warp scan over all slots to find LRU victim (or empty slot).
            // Never evict a slot stamped with `now` (current request) or `~0ULL` (pinned).
            uint64_t best_stamp = ~0ULL;
            int32_t best_slot = -1;
            for (int32_t idx = lane; idx < num_slots; idx += 32) {
                const uint64_t st = slot_stamp[idx];
                const int32_t resident = slot_expert[idx];
                if (st == now || st == kPinnedSlotStamp) continue;
                const uint64_t key = (resident < 0) ? 0ULL : st;
                if (best_slot < 0 || key < best_stamp || (key == best_stamp && idx < best_slot)) {
                    best_stamp = key;
                    best_slot = idx;
                }
            }

            // Warp-reduce (best_stamp, best_slot) to lane 0.
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const uint64_t o_stamp = __shfl_xor_sync(0xffffffffu, best_stamp, offset);
                const int32_t o_slot = __shfl_xor_sync(0xffffffffu, best_slot, offset);
                if (o_slot >= 0 &&
                    (best_slot < 0 || o_stamp < best_stamp || (o_stamp == best_stamp && o_slot < best_slot))) {
                    best_stamp = o_stamp;
                    best_slot = o_slot;
                }
            }

            if (lane == 0) {
                if (best_slot >= 0) {
                    const int32_t old_e = slot_expert[best_slot];
                    if (old_e >= 0 && old_e < num_experts) {
                        expert_slot[old_e] = -1;
                    }
                    expert_slot[e_miss] = best_slot;
                    slot_expert[best_slot] = e_miss;
                    slot_stamp[best_slot] = now;
                    out_miss_experts[miss_idx] = e_miss;
                    out_miss_slots[miss_idx] = best_slot;
                    miss_idx++;
                } else {
                    alloc_failed = true;
                }
            }
            if (__shfl_sync(0xffffffffu, alloc_failed ? 1 : 0, 0) != 0) {
                break;
            }
            __syncwarp();
        }

        if (lane == 0) {
            *out_miss_count = alloc_failed ? -1 : miss_idx;
        }
        __syncwarp();

        if (valid) {
            out_slots[lane] = expert_slot[e];
        } else if (in) {
            out_slots[lane] = -1;
        }
        return;
    }

    // General path for num_req > 32 (single warp processes deterministically).
    // Step 1: Pin all hitting experts in this batch.
    for (int32_t i = lane; i < num_req; i += 32) {
        const int32_t e = req_experts[i];
        if (e >= 0 && e < num_experts) {
            const int32_t s = expert_slot[e];
            if (s >= 0 && slot_stamp[s] != kPinnedSlotStamp) {
                slot_stamp[s] = now;
            }
        }
    }
    __syncwarp();

    // Step 2: Handle misses deterministically with cooperative warp victim search.
    int32_t miss_idx = 0;
    bool alloc_failed = false;
    for (int32_t i = 0; i < num_req; ++i) {
        int32_t e_miss = -1;
        if (lane == 0) {
            const int32_t e = req_experts[i];
            if (e >= 0 && e < num_experts && expert_slot[e] < 0) {
                e_miss = e;
            }
        }
        e_miss = __shfl_sync(0xffffffffu, e_miss, 0);
        if (e_miss < 0) continue;

        uint64_t best_stamp = ~0ULL;
        int32_t best_slot = -1;
        for (int32_t idx = lane; idx < num_slots; idx += 32) {
            const uint64_t st = slot_stamp[idx];
            const int32_t resident = slot_expert[idx];
            if (st == now || st == kPinnedSlotStamp) continue;
            const uint64_t key = (resident < 0) ? 0ULL : st;
            if (best_slot < 0 || key < best_stamp || (key == best_stamp && idx < best_slot)) {
                best_stamp = key;
                best_slot = idx;
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint64_t o_stamp = __shfl_xor_sync(0xffffffffu, best_stamp, offset);
            const int32_t o_slot = __shfl_xor_sync(0xffffffffu, best_slot, offset);
            if (o_slot >= 0 &&
                (best_slot < 0 || o_stamp < best_stamp || (o_stamp == best_stamp && o_slot < best_slot))) {
                best_stamp = o_stamp;
                best_slot = o_slot;
            }
        }
        if (lane == 0) {
            if (best_slot >= 0) {
                const int32_t old_e = slot_expert[best_slot];
                if (old_e >= 0 && old_e < num_experts) {
                    expert_slot[old_e] = -1;
                }
                expert_slot[e_miss] = best_slot;
                slot_expert[best_slot] = e_miss;
                slot_stamp[best_slot] = now;
                out_miss_experts[miss_idx] = e_miss;
                out_miss_slots[miss_idx] = best_slot;
                miss_idx++;
            } else {
                alloc_failed = true;
            }
        }
        if (__shfl_sync(0xffffffffu, alloc_failed ? 1 : 0, 0) != 0) {
            break;
        }
        __syncwarp();
    }

    if (lane == 0) {
        *out_miss_count = alloc_failed ? -1 : miss_idx;
    }
    __syncwarp();

    for (int32_t i = lane; i < num_req; i += 32) {
        const int32_t e = req_experts[i];
        out_slots[i] = (e >= 0 && e < num_experts) ? expert_slot[e] : -1;
    }
}

// ============================================================================
// Fused-Gate m=1 GDN Decode Recurrence Step
// ============================================================================
// Combines a_log / dt_bias / softplus / sigmoid gate math + optional L2 norm
// of (q, k) + single-pass __ldcs/__stcs state update in one kernel launch
// with zero intermediate HBM writes and zero local memory usage.

__global__ __launch_bounds__(128, 6) void gdn_fused_gate_m1_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ out,
    int32_t num_heads,
    int32_t d_k,
    int32_t d_v,
    int32_t l2_norm,
    float eps)
{
    // 1 CTA (4 warps = 128 threads) per head; each warp processes columns j of S[h, d_k, d_v].
    const int32_t h = blockIdx.x;
    if (h >= num_heads) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int kWarps = 4;

    __shared__ float s_meta[4];  // [0]=decay, [1]=beta, [2]=q_inv_norm, [3]=k_inv_norm
    __shared__ float s_qk_dot;

    // Warp 0 computes fused gate scalars and (optional) L2 norms + q.k dot product.
    if (warp_id == 0) {
        const float* q_h = q + static_cast<size_t>(h) * static_cast<size_t>(d_k);
        const float* k_h = k + static_cast<size_t>(h) * static_cast<size_t>(d_k);

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        float qk = 0.0f;
        for (int32_t i = lane; i < d_k; i += 32) {
            const float qi = q_h[i];
            const float ki = k_h[i];
            q_sq = fmaf(qi, qi, q_sq);
            k_sq = fmaf(ki, ki, k_sq);
            qk = fmaf(qi, ki, qk);
        }
        q_sq = warp_reduce_sum(q_sq);
        k_sq = warp_reduce_sum(k_sq);
        qk = warp_reduce_sum(qk);

        if (lane == 0) {
            const float a_in = a_raw[h] + ((dt_bias != nullptr) ? dt_bias[h] : 0.0f);
            const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
            const float g = -expf(a_log[h]) * sp;
            const float decay = expf(g);
            const float beta = 1.0f / (1.0f + expf(-b_raw[h]));

            const float q_inv = (l2_norm != 0) ? rsqrtf(q_sq + eps) : 1.0f;
            const float k_inv = (l2_norm != 0) ? rsqrtf(k_sq + eps) : 1.0f;

            s_meta[0] = decay;
            s_meta[1] = beta;
            s_meta[2] = q_inv;
            s_meta[3] = k_inv;
            s_qk_dot = qk * q_inv * k_inv;
        }
    }
    __syncthreads();

    const float decay = s_meta[0];
    const float beta = s_meta[1];
    const float q_inv = s_meta[2];
    const float k_inv = s_meta[3];
    const float qk_dot = s_qk_dot;

    const float* q_h = q + static_cast<size_t>(h) * static_cast<size_t>(d_k);
    const float* k_h = k + static_cast<size_t>(h) * static_cast<size_t>(d_k);
    const float* v_h = v + static_cast<size_t>(h) * static_cast<size_t>(d_v);
    float* out_h = out + static_cast<size_t>(h) * static_cast<size_t>(d_v);
    // State layout: S[h, j, i] (d_v rows of length d_k) for coalesced 32-lane __ldcs/__stcs!
    float* state_h = state + static_cast<size_t>(h) * static_cast<size_t>(d_v) * static_cast<size_t>(d_k);

    if (d_k <= 128) {
        // Fast single-pass register-resident path (up to 4 elements/lane -> 128 dims).
        float q_reg0 = (lane < d_k) ? (q_h[lane] * q_inv) : 0.0f;
        float q_reg1 = (lane + 32 < d_k) ? (q_h[lane + 32] * q_inv) : 0.0f;
        float q_reg2 = (lane + 64 < d_k) ? (q_h[lane + 64] * q_inv) : 0.0f;
        float q_reg3 = (lane + 96 < d_k) ? (q_h[lane + 96] * q_inv) : 0.0f;

        float k_reg0 = (lane < d_k) ? (k_h[lane] * k_inv) : 0.0f;
        float k_reg1 = (lane + 32 < d_k) ? (k_h[lane + 32] * k_inv) : 0.0f;
        float k_reg2 = (lane + 64 < d_k) ? (k_h[lane + 64] * k_inv) : 0.0f;
        float k_reg3 = (lane + 96 < d_k) ? (k_h[lane + 96] * k_inv) : 0.0f;

        for (int32_t j = warp_id; j < d_v; j += kWarps) {
            float* s_row = state_h + static_cast<size_t>(j) * static_cast<size_t>(d_k);

            float s0 = (lane < d_k) ? (__ldcs(s_row + lane) * decay) : 0.0f;
            float s1 = (lane + 32 < d_k) ? (__ldcs(s_row + lane + 32) * decay) : 0.0f;
            float s2 = (lane + 64 < d_k) ? (__ldcs(s_row + lane + 64) * decay) : 0.0f;
            float s3 = (lane + 96 < d_k) ? (__ldcs(s_row + lane + 96) * decay) : 0.0f;

            float rk = fmaf(s0, k_reg0, fmaf(s1, k_reg1, fmaf(s2, k_reg2, s3 * k_reg3)));
            float rq = fmaf(s0, q_reg0, fmaf(s1, q_reg1, fmaf(s2, q_reg2, s3 * q_reg3)));
            rk = warp_reduce_sum(rk);
            rq = warp_reduce_sum(rq);

            const float delta = beta * (v_h[j] - rk);
            if (lane == 0) {
                out_h[j] = fmaf(qk_dot, delta, rq);
            }

            if (lane < d_k) __stcs(s_row + lane, fmaf(k_reg0, delta, s0));
            if (lane + 32 < d_k) __stcs(s_row + lane + 32, fmaf(k_reg1, delta, s1));
            if (lane + 64 < d_k) __stcs(s_row + lane + 64, fmaf(k_reg2, delta, s2));
            if (lane + 96 < d_k) __stcs(s_row + lane + 96, fmaf(k_reg3, delta, s3));
        }
    } else {
        // General path for d_k > 128.
        for (int32_t j = warp_id; j < d_v; j += kWarps) {
            float* s_row = state_h + static_cast<size_t>(j) * static_cast<size_t>(d_k);
            float rk = 0.0f;
            float rq = 0.0f;
            for (int32_t i = lane; i < d_k; i += 32) {
                const float sd = __ldcs(s_row + i) * decay;
                rk = fmaf(sd, k_h[i] * k_inv, rk);
                rq = fmaf(sd, q_h[i] * q_inv, rq);
            }
            rk = warp_reduce_sum(rk);
            rq = warp_reduce_sum(rq);

            const float delta = beta * (v_h[j] - rk);
            if (lane == 0) {
                out_h[j] = fmaf(qk_dot, delta, rq);
            }
            for (int32_t i = lane; i < d_k; i += 32) {
                const float sd = __ldcs(s_row + i) * decay;
                __stcs(s_row + i, fmaf(k_h[i] * k_inv, delta, sd));
            }
        }
    }
}

// ============================================================================
// Sub-Chunk Anchor Log2 (exp2f) Decay Factorization for WY Grams
// ============================================================================
// Scales natural-log gate once by 1/ln(2) into log2 cumsum gc_log2[b, t, d].
// For causal lower-triangular Gram matrix A[b, t, j] (0 <= j <= t < C):
//   - Off-diagonal 16x16 blocks (bi > bj): anchor both operands to sub-chunk
//     bi's first row t0 = bi * 16, gn = gc_log2[b, t0, d]:
//       A[t, j] = sum_d (X[t, d] * exp2f(gc[t, d] - gn)) *
//                       (K[j, d] * exp2f(gn - gc[j, d]))
//     Both exponents <= 0 (factors in (0, 1]) -> ZERO overflow/underflow!
//   - Diagonal 16x16 blocks (bi == bj, j <= t):
//       A[t, j] = sum_d X[t, d] * K[j, d] * exp2f(min(gc[t, d] - gc[j, d], 0)).

__global__ void wy_log2_cumsum_kernel(
    const float* __restrict__ g_nat,
    float* __restrict__ gc_log2,
    int32_t batch_heads,
    int32_t chunk_len,
    int32_t d_k)
{
    constexpr float kRcpLn2 = 1.44269504088896340736f;
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total = batch_heads * d_k;
    if (idx >= total) return;

    const int32_t bh = idx / d_k;
    const int32_t d = idx - bh * d_k;
    const size_t base = static_cast<size_t>(bh) * static_cast<size_t>(chunk_len) * static_cast<size_t>(d_k);

    float acc = 0.0f;
    for (int32_t t = 0; t < chunk_len; ++t) {
        const size_t off = base + static_cast<size_t>(t) * static_cast<size_t>(d_k) + static_cast<size_t>(d);
        // Clamp g_nat <= 0 so log2 cumsum is monotonically non-increasing.
        const float g_clamped = fminf(g_nat[off], 0.0f);
        acc += g_clamped * kRcpLn2;
        gc_log2[off] = acc;
    }
}

__global__ void exp2_anchor_wy_gram_kernel(
    const float* __restrict__ x,
    const float* __restrict__ k,
    const float* __restrict__ gc_log2,
    float* __restrict__ a_out,
    int32_t batch_heads,
    int32_t chunk_len,
    int32_t d_k)
{
    // Grid: (num_subchunks, num_subchunks, batch_heads), Block: (16, 16) = 256 threads.
    // Each CTA computes one 16x16 block (bi, bj) of A_out[bh, t, j].
    const int32_t bj = blockIdx.x;
    const int32_t bi = blockIdx.y;
    const int32_t bh = blockIdx.z;

    const int32_t lt = threadIdx.y;  // 0..15 within sub-chunk bi
    const int32_t lj = threadIdx.x;  // 0..15 within sub-chunk bj
    const int32_t t = (bi << 4) + lt;
    const int32_t j = (bj << 4) + lj;
    if (t >= chunk_len || j >= chunk_len) return;

    float* a_bh = a_out + static_cast<size_t>(bh) * static_cast<size_t>(chunk_len) * static_cast<size_t>(chunk_len);
    if (j > t) {
        a_bh[static_cast<size_t>(t) * static_cast<size_t>(chunk_len) + static_cast<size_t>(j)] = 0.0f;
        return;
    }

    const size_t bh_off = static_cast<size_t>(bh) * static_cast<size_t>(chunk_len) * static_cast<size_t>(d_k);
    const float* x_t = x + bh_off + static_cast<size_t>(t) * static_cast<size_t>(d_k);
    const float* k_j = k + bh_off + static_cast<size_t>(j) * static_cast<size_t>(d_k);
    const float* gc_t = gc_log2 + bh_off + static_cast<size_t>(t) * static_cast<size_t>(d_k);
    const float* gc_j = gc_log2 + bh_off + static_cast<size_t>(j) * static_cast<size_t>(d_k);

    float sum = 0.0f;
    if (bi > bj) {
        // Off-diagonal 16x16 block: anchor both operands to sub-chunk bi's first row t0 = bi * 16.
        const int32_t t0 = bi << 4;
        const float* gn_i = gc_log2 + bh_off + static_cast<size_t>(t0) * static_cast<size_t>(d_k);
        for (int32_t d = 0; d < d_k; ++d) {
            const float gn = gn_i[d];
            const float x_scaled = x_t[d] * exp2f(fminf(gc_t[d] - gn, 0.0f));
            const float k_scaled = k_j[d] * exp2f(fminf(gn - gc_j[d], 0.0f));
            sum = fmaf(x_scaled, k_scaled, sum);
        }
    } else {
        // Diagonal 16x16 block (bi == bj, j <= t): direct exp2f(min(gc_t - gc_j, 0)).
        for (int32_t d = 0; d < d_k; ++d) {
            const float decay = exp2f(fminf(gc_t[d] - gc_j[d], 0.0f));
            sum = fmaf(x_t[d] * k_j[d], decay, sum);
        }
    }

    a_bh[static_cast<size_t>(t) * static_cast<size_t>(chunk_len) + static_cast<size_t>(j)] = sum;
}

}  // namespace

static __global__ void es_zero_stack_clean_probe_kernel(int32_t* out) {
    if (threadIdx.x == 0) out[0] = 42;
}

static __global__ void es_zero_stack_spill_probe_kernel(int32_t* out, int32_t idx) {
    volatile int32_t spill[64];
    for (int i = 0; i < 64; ++i) spill[i] = i + threadIdx.x;
    if (threadIdx.x == 0) out[0] = spill[idx & 63];
}

extern "C" {

const void* es_zero_stack_probe_kernel_ptr(int32_t spill_mode) {
    return spill_mode ? reinterpret_cast<const void*>(es_zero_stack_spill_probe_kernel)
                      : reinterpret_cast<const void*>(es_zero_stack_clean_probe_kernel);
}

es_status_t es_cuda_enforce_zero_stack_limit(
    const void* kernel_func,
    size_t* out_prev_limit,
    size_t* out_new_limit,
    size_t* out_local_bytes)
{
    size_t prev_limit = 0;
    if (cudaDeviceGetLimit(&prev_limit, cudaLimitStackSize) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    if (out_prev_limit != nullptr) {
        *out_prev_limit = prev_limit;
    }

    if (cudaDeviceSetLimit(cudaLimitStackSize, 0) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    struct StackLimitGuard {
        size_t restore_limit;
        bool active;
        ~StackLimitGuard() {
            if (active) {
                (void)cudaDeviceSetLimit(cudaLimitStackSize, restore_limit);
            }
        }
    } restore_guard{prev_limit, true};

    size_t new_limit = 0;
    if (cudaDeviceGetLimit(&new_limit, cudaLimitStackSize) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    if (out_new_limit != nullptr) {
        *out_new_limit = new_limit;
    }

    if (kernel_func != nullptr) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, kernel_func) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        if (out_local_bytes != nullptr) {
            *out_local_bytes = attr.localSizeBytes;
        }
        if (attr.localSizeBytes > 0) {
            return ES_ERR_UNSUPPORTED;
        }
    } else if (out_local_bytes != nullptr) {
        *out_local_bytes = 0;
    }

    return ES_OK;
}

es_status_t es_moe_gpu_lru_cache_update(
    int32_t* expert_slot,
    int32_t* slot_expert,
    uint64_t* slot_stamp,
    uint64_t* clock_dev,
    const int32_t* req_experts,
    int32_t* out_slots,
    int32_t* out_miss_experts,
    int32_t* out_miss_slots,
    int32_t* out_miss_count,
    int32_t num_experts,
    int32_t num_slots,
    int32_t num_req,
    es_stream_t stream)
{
    if (expert_slot == nullptr || slot_expert == nullptr || slot_stamp == nullptr ||
        clock_dev == nullptr || req_experts == nullptr || out_slots == nullptr ||
        out_miss_experts == nullptr || out_miss_slots == nullptr || out_miss_count == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_experts <= 0 || num_slots <= 0 || num_req <= 0 || num_req > num_slots) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    moe_gpu_lru_cache_update_kernel<<<1, 32, 0, cu_stream>>>(
        expert_slot,
        slot_expert,
        slot_stamp,
        clock_dev,
        req_experts,
        out_slots,
        out_miss_experts,
        out_miss_slots,
        out_miss_count,
        num_experts,
        num_slots,
        num_req);
    if (cudaGetLastError() != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    // Hot path is fully stream-ordered: no D2H copy and no stream sync (graph
    // capturable). All failure modes are rejected by the host-side argument checks
    // above BEFORE the kernel mutates any state; the kernel itself only writes a
    // non-negative miss count (or -1 if no evictable slot exists, invariant-guarded
    // device-side) and callers read out_miss_count after their own stream ordering.
    return ES_OK;
}

es_status_t es_gdn_fused_gate_m1_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* a_raw,
    const float* b_raw,
    const float* a_log,
    const float* dt_bias,
    float* state,
    float* out,
    int32_t num_heads,
    int32_t d_k,
    int32_t d_v,
    int32_t l2_norm,
    float eps,
    es_stream_t stream)
{
    if (q == nullptr || k == nullptr || v == nullptr || a_raw == nullptr ||
        b_raw == nullptr || a_log == nullptr || state == nullptr || out == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_heads <= 0 || d_k <= 0 || d_v <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    gdn_fused_gate_m1_f32_kernel<<<num_heads, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        q, k, v, a_raw, b_raw, a_log, dt_bias, state, out,
        num_heads, d_k, d_v, l2_norm, eps);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_exp2_anchor_wy_f32(
    const float* x,
    const float* k,
    const float* g_nat,
    float* gc_log2_scratch,
    float* a_out,
    int32_t batch_heads,
    int32_t chunk_len,
    int32_t d_k,
    es_stream_t stream)
{
    if (x == nullptr || k == nullptr || g_nat == nullptr ||
        gc_log2_scratch == nullptr || a_out == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (batch_heads <= 0 || chunk_len <= 0 || (chunk_len & 15) != 0 || d_k <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t total_lanes = batch_heads * d_k;
    constexpr int kThreads = 256;
    const int32_t cumsum_grid = (total_lanes + kThreads - 1) / kThreads;
    wy_log2_cumsum_kernel<<<cumsum_grid, kThreads, 0, cu_stream>>>(
        g_nat, gc_log2_scratch, batch_heads, chunk_len, d_k);
    if (cudaGetLastError() != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    const int32_t num_subchunks = chunk_len >> 4;
    const dim3 gram_grid(
        static_cast<unsigned int>(num_subchunks),
        static_cast<unsigned int>(num_subchunks),
        static_cast<unsigned int>(batch_heads));
    const dim3 gram_block(16u, 16u, 1u);
    exp2_anchor_wy_gram_kernel<<<gram_grid, gram_block, 0, cu_stream>>>(
        x, k, gc_log2_scratch, a_out, batch_heads, chunk_len, d_k);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
