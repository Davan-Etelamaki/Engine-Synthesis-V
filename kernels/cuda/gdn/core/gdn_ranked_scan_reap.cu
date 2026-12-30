#include "gdn_ranked_scan_common.cuh"

namespace gdn_scan_internal {

__global__ void bitonic_sort_step_kernel(
    KeyIdx* __restrict__ data,
    int32_t n_pow2,
    int32_t j,
    int32_t k)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n_pow2) return;
    const int32_t ixj = i ^ j;
    if (ixj > i) {
        const bool asc = ((i & k) == 0);
        const KeyIdx a = data[i];
        const KeyIdx b = data[ixj];
        const bool gt = key_idx_gt(a, b);
        if ((asc && gt) || (!asc && !gt)) {
            data[i] = b;
            data[ixj] = a;
        }
    }
}

cudaError_t launch_stable_bitonic_sort(
    KeyIdx* d_data,
    int32_t n_pow2,
    cudaStream_t stream)
{
    const int threads = 256;
    const int blocks = (n_pow2 + threads - 1) / threads;
    for (int32_t k = 2; k <= n_pow2; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            bitonic_sort_step_kernel<<<blocks, threads, 0, stream>>>(d_data, n_pow2, j, k);
        }
    }
    return cudaGetLastError();
}



// ============================================================================
// Kernel 1: Cell-Parallel Ranked Gated-DeltaNet Scan & Adaptive Dispatch
// ============================================================================

__global__ void init_compact_pairs_kernel(
    const int64_t* __restrict__ write_keys,
    const int64_t* __restrict__ read_keys,
    KeyIdx* __restrict__ pairs,
    int32_t n_events,
    int32_t n_pow2)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n_pow2) return;
    const int32_t total = 2 * n_events;
    if (i < n_events) {
        const int64_t k = write_keys[i];
        pairs[i] = KeyIdx{(k >= 0) ? k : INT64_MAX, i};
    } else if (i < total) {
        const int64_t k = read_keys[i - n_events];
        pairs[i] = KeyIdx{(k >= 0) ? k : INT64_MAX, i};
    } else {
        pairs[i] = KeyIdx{INT64_MAX, INT32_MAX};
    }
}

__global__ void detect_unique_runs_kernel(
    const KeyIdx* __restrict__ sorted_pairs,
    int32_t* __restrict__ flags,
    int32_t total)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= total) return;
    const int64_t k = sorted_pairs[i].key;
    if (k == INT64_MAX) {
        flags[i] = 0;
        return;
    }
    flags[i] = (i == 0 || sorted_pairs[i - 1].key != k) ? 1 : 0;
}

// Inclusive prefix sum (single-pass Hillis-Steele over arbitrary N via host-orchestrated blocks,
// or two-level block scan supporting up to 256*256 = 65536 elements per level).
__global__ void block_inclusive_scan_sum_kernel(
    const int32_t* __restrict__ in_arr,
    int32_t* __restrict__ out_arr,
    int32_t* __restrict__ block_totals,
    int32_t n)
{
    __shared__ int32_t s_buf[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t gid = static_cast<int32_t>(blockIdx.x) * 256 + tid;
    s_buf[tid] = (gid < n) ? in_arr[gid] : 0;
    __syncthreads();

    for (int offset = 1; offset < 256; offset <<= 1) {
        const int32_t val = (tid >= offset) ? s_buf[tid - offset] : 0;
        __syncthreads();
        s_buf[tid] += val;
        __syncthreads();
    }

    if (gid < n) {
        out_arr[gid] = s_buf[tid];
    }
    if (block_totals != nullptr && tid == 255) {
        block_totals[blockIdx.x] = s_buf[255];
    }
}

__global__ void add_block_offsets_sum_kernel(
    int32_t* __restrict__ out_arr,
    const int32_t* __restrict__ scanned_block_totals,
    int32_t n)
{
    const int32_t gid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (gid >= n || blockIdx.x == 0) return;
    out_arr[gid] += scanned_block_totals[blockIdx.x - 1];
}

__global__ void block_inclusive_scan_max_kernel(
    const int32_t* __restrict__ in_arr,
    int32_t* __restrict__ out_arr,
    int32_t* __restrict__ block_maxes,
    int32_t n)
{
    __shared__ int32_t s_buf[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t gid = static_cast<int32_t>(blockIdx.x) * 256 + tid;
    s_buf[tid] = (gid < n) ? in_arr[gid] : 0;
    __syncthreads();

    for (int offset = 1; offset < 256; offset <<= 1) {
        const int32_t val = (tid >= offset) ? s_buf[tid - offset] : 0;
        __syncthreads();
        if (val > s_buf[tid]) s_buf[tid] = val;
        __syncthreads();
    }

    if (gid < n) {
        out_arr[gid] = s_buf[tid];
    }
    if (block_maxes != nullptr && tid == 255) {
        block_maxes[blockIdx.x] = s_buf[255];
    }
}

__global__ void add_block_offsets_max_kernel(
    int32_t* __restrict__ out_arr,
    const int32_t* __restrict__ scanned_block_maxes,
    int32_t n)
{
    const int32_t gid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (gid >= n || blockIdx.x == 0) return;
    const int32_t prev = scanned_block_maxes[blockIdx.x - 1];
    if (prev > out_arr[gid]) out_arr[gid] = prev;
}

cudaError_t launch_inclusive_scan_sum(
    const int32_t* d_in,
    int32_t* d_out,
    int32_t* d_block_tmp,
    int32_t* d_block_scan,
    int32_t n,
    cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    const int32_t num_blocks = (n + 255) / 256;
    if (num_blocks == 1) {
        block_inclusive_scan_sum_kernel<<<1, 256, 0, stream>>>(d_in, d_out, nullptr, n);
        return cudaGetLastError();
    }
    block_inclusive_scan_sum_kernel<<<num_blocks, 256, 0, stream>>>(d_in, d_out, d_block_tmp, n);
    // Support up to 256 * 256 = 65536 elements cleanly in two levels.
    block_inclusive_scan_sum_kernel<<<1, 256, 0, stream>>>(d_block_tmp, d_block_scan, nullptr, num_blocks);
    add_block_offsets_sum_kernel<<<num_blocks, 256, 0, stream>>>(d_out, d_block_scan, n);
    return cudaGetLastError();
}

cudaError_t launch_inclusive_scan_max(
    const int32_t* d_in,
    int32_t* d_out,
    int32_t* d_block_tmp,
    int32_t* d_block_scan,
    int32_t n,
    cudaStream_t stream)
{
    if (n <= 0) return cudaSuccess;
    const int32_t num_blocks = (n + 255) / 256;
    if (num_blocks == 1) {
        block_inclusive_scan_max_kernel<<<1, 256, 0, stream>>>(d_in, d_out, nullptr, n);
        return cudaGetLastError();
    }
    block_inclusive_scan_max_kernel<<<num_blocks, 256, 0, stream>>>(d_in, d_out, d_block_tmp, n);
    block_inclusive_scan_max_kernel<<<1, 256, 0, stream>>>(d_block_tmp, d_block_scan, nullptr, num_blocks);
    add_block_offsets_max_kernel<<<num_blocks, 256, 0, stream>>>(d_out, d_block_scan, n);
    return cudaGetLastError();
}

}  // namespace gdn_scan_internal

using namespace gdn_scan_internal;

namespace {


__global__ void scatter_compacted_ids_kernel(
    const KeyIdx* __restrict__ sorted_pairs,
    const int32_t* __restrict__ scanned_flags,
    int32_t* __restrict__ write_cid,
    int32_t* __restrict__ read_cid,
    int32_t n_events)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    const int32_t total = 2 * n_events;
    if (i >= total) return;
    const KeyIdx p = sorted_pairs[i];
    const int32_t cid = (p.key == INT64_MAX) ? -1 : (scanned_flags[i] - 1);
    if (p.idx < n_events) {
        write_cid[p.idx] = cid;
    } else if (p.idx < total) {
        read_cid[p.idx - n_events] = cid;
    }
}

__global__ void build_write_composite_keys_kernel(
    const int32_t* __restrict__ write_cid,
    KeyIdx* __restrict__ w_pairs,
    int32_t T,
    int32_t M,
    int32_t n_pow2)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n_pow2) return;
    const int32_t n_events = T * M;
    if (i < n_events) {
        const int32_t c = write_cid[i];
        if (c >= 0) {
            const int32_t t = i / M;
            const int64_t u = static_cast<int64_t>(c) * static_cast<int64_t>(T + 1) + static_cast<int64_t>(t);
            w_pairs[i] = KeyIdx{u, i};
        } else {
            w_pairs[i] = KeyIdx{INT64_MAX, i};
        }
    } else {
        w_pairs[i] = KeyIdx{INT64_MAX, INT32_MAX};
    }
}

__global__ void detect_write_cell_starts_kernel(
    const KeyIdx* __restrict__ w_sorted,
    int32_t* __restrict__ run_start_seed,
    int32_t* __restrict__ cell_start,
    int32_t* __restrict__ valid_write_count,
    int32_t T,
    int32_t n_events)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n_events) return;
    const int64_t u = w_sorted[i].key;
    if (u == INT64_MAX) {
        run_start_seed[i] = 0;
        return;
    }
    atomicAdd(valid_write_count, 1);
    const int64_t stride = static_cast<int64_t>(T + 1);
    const int32_t c = static_cast<int32_t>(u / stride);
    bool is_first = (i == 0);
    if (!is_first) {
        const int64_t prev_u = w_sorted[i - 1].key;
        const int32_t prev_c = (prev_u == INT64_MAX) ? -1 : static_cast<int32_t>(prev_u / stride);
        is_first = (c != prev_c);
    }
    if (is_first) {
        run_start_seed[i] = i;
        cell_start[c] = i;
    } else {
        run_start_seed[i] = 0;
    }
}

__global__ void compute_write_ranks_kernel(
    const KeyIdx* __restrict__ w_sorted,
    const int32_t* __restrict__ run_start,
    int32_t* __restrict__ write_ranks,
    int32_t* __restrict__ max_rank_out,
    int32_t n_events)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n_events) return;
    if (w_sorted[i].key == INT64_MAX) {
        write_ranks[i] = -1;
        return;
    }
    const int32_t r = i - run_start[i];
    write_ranks[i] = r;
    atomicMax(max_rank_out, r);
}

__global__ void schedule_causal_reads_kernel(
    const int32_t* __restrict__ read_cid,
    const KeyIdx* __restrict__ w_sorted,
    const int32_t* __restrict__ cell_start,
    int32_t* __restrict__ read_need,
    int32_t T,
    int32_t M,
    int32_t valid_writes)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    const int32_t n_events = T * M;
    if (i >= n_events) return;
    const int32_t c_q = read_cid[i];
    if (c_q < 0) {
        read_need[i] = -1;
        return;
    }
    const int32_t c_start = cell_start[c_q];
    if (c_start < 0 || valid_writes <= 0) {
        read_need[i] = 0;
        return;
    }
    const int32_t t_q = i / M;
    const int64_t r_key = static_cast<int64_t>(c_q) * static_cast<int64_t>(T + 1) + static_cast<int64_t>(t_q);
    int32_t lo = 0;
    int32_t hi = valid_writes;
    while (lo < hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        if (w_sorted[mid].key <= r_key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const int32_t need = lo - c_start;
    read_need[i] = (need > 0) ? need : 0;
}

__global__ void count_bucket_kernel(
    const int32_t* __restrict__ buckets,
    int32_t* __restrict__ counts,
    int32_t n,
    int32_t num_buckets)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n) return;
    const int32_t b = buckets[i];
    if (b >= 0 && b < num_buckets) {
        atomicAdd(&counts[b], 1);
    }
}

__global__ void scatter_write_by_rank_kernel(
    const KeyIdx* __restrict__ w_sorted,
    const int32_t* __restrict__ write_ranks,
    int32_t* __restrict__ write_cursors,
    int32_t* __restrict__ grouped_events,
    int32_t n_events,
    int32_t rounds)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n_events) return;
    const int32_t r = write_ranks[i];
    if (r >= 0 && r < rounds) {
        const int32_t pos = atomicAdd(&write_cursors[r], 1);
        grouped_events[pos] = w_sorted[i].idx;
    }
}

__global__ void scatter_read_by_need_kernel(
    const int32_t* __restrict__ read_need,
    int32_t* __restrict__ read_cursors,
    int32_t* __restrict__ grouped_events,
    int32_t n_events,
    int32_t num_buckets)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (i >= n_events) return;
    const int32_t b = read_need[i];
    if (b >= 0 && b < num_buckets) {
        const int32_t pos = atomicAdd(&read_cursors[b], 1);
        grouped_events[pos] = i;
    }
}

// One block per write event in round r (guaranteed unique cell IDs across the grid).
__global__ void cell_parallel_write_round_kernel(
    const int32_t* __restrict__ round_events,
    const int32_t* __restrict__ write_cid,
    const float* __restrict__ k_mat,
    const float* __restrict__ v_mat,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ phi_w,
    float* __restrict__ cell_states,
    int32_t count,
    int32_t M,
    int32_t D)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x);
    if (idx >= count) return;
    const int32_t ev = round_events[idx];
    const int32_t c = write_cid[ev];
    if (c < 0) return;

    const int32_t t = ev / M;
    const float a_t = alpha[t];
    const float b_t = beta[t];
    const float scale = b_t * phi_w[ev];

    const float* k_row = k_mat + static_cast<size_t>(t) * D;
    const float* v_row = v_mat + static_cast<size_t>(t) * D;
    float* W_c = cell_states + static_cast<size_t>(c) * D * D;

    for (int32_t row = static_cast<int32_t>(threadIdx.x); row < D; row += static_cast<int32_t>(blockDim.x)) {
        float* W_row = W_c + static_cast<size_t>(row) * D;
        float v_bar = 0.0f;
        for (int32_t col = 0; col < D; ++col) {
            v_bar = fmaf(W_row[col], k_row[col], v_bar);
        }
        v_bar *= a_t;
        const float r_val = v_row[row] - v_bar;
        const float sr = scale * r_val;
        for (int32_t col = 0; col < D; ++col) {
            W_row[col] = fmaf(sr, k_row[col], a_t * W_row[col]);
        }
    }
}

// One block per read event in bucket need == r; deterministic write to (t, m) slot.
__global__ void cell_parallel_read_round_kernel(
    const int32_t* __restrict__ round_events,
    const int32_t* __restrict__ read_cid,
    const float* __restrict__ q_mat,
    const float* __restrict__ phi_r,
    const float* __restrict__ cell_states,
    float* __restrict__ slot_out,
    int32_t count,
    int32_t M,
    int32_t D)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x);
    if (idx >= count) return;
    const int32_t ev = round_events[idx];
    const int32_t c_q = read_cid[ev];
    if (c_q < 0) return;

    const int32_t t = ev / M;
    const float w_r = phi_r[ev];
    const float* q_row = q_mat + static_cast<size_t>(t) * D;
    const float* W_c = cell_states + static_cast<size_t>(c_q) * D * D;
    float* dst = slot_out + static_cast<size_t>(ev) * D;

    for (int32_t row = static_cast<int32_t>(threadIdx.x); row < D; row += static_cast<int32_t>(blockDim.x)) {
        const float* W_row = W_c + static_cast<size_t>(row) * D;
        float acc = 0.0f;
        for (int32_t col = 0; col < D; ++col) {
            acc = fmaf(W_row[col], q_row[col], acc);
        }
        dst[row] = w_r * acc;
    }
}

// Token-sequential fallback for high-collision regimes (rounds >= crossover * T).
__global__ void token_sequential_scan_kernel(
    const int32_t* __restrict__ write_cid,
    const int32_t* __restrict__ read_cid,
    const float* __restrict__ k_mat,
    const float* __restrict__ v_mat,
    const float* __restrict__ q_mat,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ phi_w,
    const float* __restrict__ phi_r,
    float* __restrict__ cell_states,
    float* __restrict__ slot_out,
    int32_t T,
    int32_t M,
    int32_t D)
{
    // Single block executes tokens t = 0..T-1 sequentially, parallelizing across D rows.
    if (blockIdx.x != 0) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(blockDim.x);

    for (int32_t t = 0; t < T; ++t) {
        const float a_t = alpha[t];
        const float b_t = beta[t];
        const float* k_row = k_mat + static_cast<size_t>(t) * D;
        const float* v_row = v_mat + static_cast<size_t>(t) * D;
        const float* q_row = q_mat + static_cast<size_t>(t) * D;

        // Writes in ascending m order (matches stable sort tie-break).
        for (int32_t m = 0; m < M; ++m) {
            const int32_t ev = t * M + m;
            const int32_t c = write_cid[ev];
            if (c >= 0) {
                const float scale = b_t * phi_w[ev];
                float* W_c = cell_states + static_cast<size_t>(c) * D * D;
                for (int32_t row = tid; row < D; row += stride) {
                    float* W_row = W_c + static_cast<size_t>(row) * D;
                    float v_bar = 0.0f;
                    for (int32_t col = 0; col < D; ++col) {
                        v_bar = fmaf(W_row[col], k_row[col], v_bar);
                    }
                    v_bar *= a_t;
                    const float sr = scale * (v_row[row] - v_bar);
                    for (int32_t col = 0; col < D; ++col) {
                        W_row[col] = fmaf(sr, k_row[col], a_t * W_row[col]);
                    }
                }
            }
            __syncthreads();
        }

        // Reads into deterministic (t, m) slots.
        for (int32_t m = 0; m < M; ++m) {
            const int32_t ev = t * M + m;
            const int32_t c_q = read_cid[ev];
            float* dst = slot_out + static_cast<size_t>(ev) * D;
            if (c_q >= 0) {
                const float w_r = phi_r[ev];
                const float* W_c = cell_states + static_cast<size_t>(c_q) * D * D;
                for (int32_t row = tid; row < D; row += stride) {
                    const float* W_row = W_c + static_cast<size_t>(row) * D;
                    float acc = 0.0f;
                    for (int32_t col = 0; col < D; ++col) {
                        acc = fmaf(W_row[col], q_row[col], acc);
                    }
                    dst[row] = w_r * acc;
                }
            } else {
                for (int32_t row = tid; row < D; row += stride) {
                    dst[row] = 0.0f;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void reduce_deterministic_slots_kernel(
    const float* __restrict__ slot_out,
    float* __restrict__ out,
    int32_t T,
    int32_t M,
    int32_t D)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    if (idx >= T * D) return;
    const int32_t t = idx / D;
    const int32_t d = idx % D;
    float sum = 0.0f;
    for (int32_t m = 0; m < M; ++m) {
        sum += slot_out[static_cast<size_t>(t * M + m) * D + d];
    }
    out[idx] = sum;
}



// ============================================================================
// Kernel 4: Device-Side Metadata Staging for CUDA-Graph-Captured MTP Chains
// ============================================================================

__global__ void mtp_chain_stage_meta_kernel(
    const int64_t* __restrict__ packed_inputs,  // [3 * padded_bs]: rows, entry_pos, mrope_delta
    const int32_t* __restrict__ page_table,     // [num_table_rows, max_seq_len]
    int32_t* __restrict__ positions,            // [num_steps, padded_bs]
    int32_t* __restrict__ mrope_positions,      // [num_steps, padded_bs]
    int32_t* __restrict__ out_loc,              // [num_steps, padded_bs]
    int32_t* __restrict__ kv_lens,              // [num_steps, padded_bs]
    int32_t* __restrict__ indptr,               // [num_steps, padded_bs + 1]
    int32_t active_bs,
    int32_t padded_bs,
    int32_t num_steps,
    int32_t dummy_row,
    int32_t num_table_rows,
    int32_t max_seq_len,
    int32_t shared_kv_readonly)
{
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    if (s >= num_steps) return;
    const int32_t b = static_cast<int32_t>(threadIdx.x);

    // Support padded_bs <= 256 per block (standard decode/draft graph buckets).
    __shared__ int32_t s_len[256];

    int32_t len_b = 0;
    if (b < padded_bs) {
        const int64_t raw_row = packed_inputs[b];
        const bool is_active = (b < active_bs) && (raw_row >= 0) && (raw_row < num_table_rows);
        const int32_t eff_row = is_active ? static_cast<int32_t>(raw_row) : dummy_row;
        const int32_t entry = is_active ? static_cast<int32_t>(packed_inputs[padded_bs + b]) : 0;
        const int32_t delta = is_active ? static_cast<int32_t>(packed_inputs[2 * padded_bs + b]) : 0;

        const int32_t pos = is_active ? (entry + s) : 0;
        int32_t pos_clamped = pos;
        if (pos_clamped < 0) pos_clamped = 0;
        if (pos_clamped >= max_seq_len) pos_clamped = max_seq_len - 1;

        const int32_t out_idx = s * padded_bs + b;
        positions[out_idx] = pos;
        mrope_positions[out_idx] = is_active ? (pos + delta) : 0;

        if (shared_kv_readonly != 0) {
            out_loc[out_idx] = -1;
            len_b = is_active ? entry : 0;
        } else {
            out_loc[out_idx] = page_table[static_cast<size_t>(eff_row) * max_seq_len + pos_clamped];
            len_b = is_active ? (entry + s + 1) : 0;
        }
        if (len_b < 0) len_b = 0;
        if (len_b > max_seq_len) len_b = max_seq_len;
        kv_lens[out_idx] = len_b;
    }

    s_len[b] = len_b;
    __syncthreads();

    // Exclusive prefix sum into indptr[s, 0..padded_bs].
    if (b == 0) {
        int32_t* ind_row = indptr + static_cast<size_t>(s) * (padded_bs + 1);
        int32_t running = 0;
        ind_row[0] = 0;
        for (int32_t i = 0; i < padded_bs; ++i) {
            running += s_len[i];
            ind_row[i + 1] = running;
        }
    }
}

__global__ void mtp_chain_gather_kv_kernel(
    const int64_t* __restrict__ packed_inputs,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ full_to_swa_map,
    const int32_t* __restrict__ kv_lens,
    const int32_t* __restrict__ indptr,
    int32_t* __restrict__ gather_kv_indices,
    int32_t active_bs,
    int32_t padded_bs,
    int32_t num_steps,
    int32_t dummy_row,
    int32_t num_table_rows,
    int32_t max_seq_len,
    int32_t max_gather_total)
{
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (b >= padded_bs || s >= num_steps) return;

    const int32_t len = kv_lens[s * padded_bs + b];
    if (len <= 0) return;

    const int32_t base = indptr[static_cast<size_t>(s) * (padded_bs + 1) + b];
    const int64_t raw_row = packed_inputs[b];
    const bool is_active = (b < active_bs) && (raw_row >= 0) && (raw_row < num_table_rows);
    const int32_t eff_row = is_active ? static_cast<int32_t>(raw_row) : dummy_row;

    const int32_t* pt_row = page_table + static_cast<size_t>(eff_row) * max_seq_len;
    int32_t* dst = gather_kv_indices + static_cast<size_t>(s) * max_gather_total + base;

    for (int32_t p = static_cast<int32_t>(threadIdx.x); p < len; p += static_cast<int32_t>(blockDim.x)) {
        if (base + p < max_gather_total) {
            int32_t slot = pt_row[(p < max_seq_len) ? p : (max_seq_len - 1)];
            if (full_to_swa_map != nullptr && slot >= 0) {
                slot = full_to_swa_map[slot];
            }
            dst[p] = slot;
        }
    }
}


}  // namespace

extern "C" {

es_status_t es_gdn_cell_parallel_ranked_scan_f32(
    const int64_t* write_cell_keys,
    const int64_t* read_cell_keys,
    const float* k,
    const float* v,
    const float* q,
    const float* alpha,
    const float* beta,
    const float* phi_w,
    const float* phi_r,
    float* cell_states,
    float* out,
    int32_t* out_stats,
    int32_t seq_len,
    int32_t cells_per_token,
    int32_t dim,
    int32_t num_cells_cap,
    float crossover_ratio,
    int32_t force_mode,
    es_stream_t stream)
{
    if (!write_cell_keys || !read_cell_keys || !k || !v || !q ||
        !alpha || !beta || !phi_w || !phi_r || !cell_states || !out) {
        return ES_ERR_INVALID_ARG;
    }
    if (seq_len <= 0 || cells_per_token <= 0 || cells_per_token > 9 ||
        dim <= 0 || num_cells_cap <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t n_events = seq_len * cells_per_token;
    if (2 * n_events > 65536) {
        return ES_ERR_UNSUPPORTED;
    }

    const float eff_crossover = (crossover_ratio > 0.0f) ? crossover_ratio : 0.15f;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    const int32_t total_compact = 2 * n_events;
    const int32_t compact_pow2 = next_pow2_i32(total_compact);
    const int32_t events_pow2 = next_pow2_i32(n_events);
    const int32_t scan_blocks = (total_compact + 255) / 256;

    KeyIdx* d_compact_pairs = nullptr;
    KeyIdx* d_write_pairs = nullptr;
    int32_t* d_flags = nullptr;
    int32_t* d_scanned = nullptr;
    int32_t* d_blk_tmp = nullptr;
    int32_t* d_blk_scan = nullptr;
    int32_t* d_write_cid = nullptr;
    int32_t* d_read_cid = nullptr;
    int32_t* d_cell_start = nullptr;
    int32_t* d_run_seed = nullptr;
    int32_t* d_run_start = nullptr;
    int32_t* d_write_ranks = nullptr;
    int32_t* d_read_need = nullptr;
    int32_t* d_scalars = nullptr;  // [0]=valid_writes, [1]=max_rank
    float* d_slot_out = nullptr;

    int32_t* d_w_counts = nullptr;
    int32_t* d_r_counts = nullptr;
    int32_t* d_w_grouped = nullptr;
    int32_t* d_r_grouped = nullptr;

    auto cleanup = [&]() {
        (void)cudaStreamSynchronize(cu_stream);
        cudaFree(d_compact_pairs);
        cudaFree(d_write_pairs);
        cudaFree(d_flags);
        cudaFree(d_scanned);
        cudaFree(d_blk_tmp);
        cudaFree(d_blk_scan);
        cudaFree(d_write_cid);
        cudaFree(d_read_cid);
        cudaFree(d_cell_start);
        cudaFree(d_run_seed);
        cudaFree(d_run_start);
        cudaFree(d_write_ranks);
        cudaFree(d_read_need);
        cudaFree(d_scalars);
        cudaFree(d_slot_out);
        cudaFree(d_w_counts);
        cudaFree(d_r_counts);
        cudaFree(d_w_grouped);
        cudaFree(d_r_grouped);
    };

    if (cudaMalloc(&d_compact_pairs, sizeof(KeyIdx) * compact_pow2) != cudaSuccess ||
        cudaMalloc(&d_write_pairs, sizeof(KeyIdx) * events_pow2) != cudaSuccess ||
        cudaMalloc(&d_flags, sizeof(int32_t) * total_compact) != cudaSuccess ||
        cudaMalloc(&d_scanned, sizeof(int32_t) * total_compact) != cudaSuccess ||
        cudaMalloc(&d_blk_tmp, sizeof(int32_t) * (scan_blocks + 1)) != cudaSuccess ||
        cudaMalloc(&d_blk_scan, sizeof(int32_t) * (scan_blocks + 1)) != cudaSuccess ||
        cudaMalloc(&d_write_cid, sizeof(int32_t) * n_events) != cudaSuccess ||
        cudaMalloc(&d_read_cid, sizeof(int32_t) * n_events) != cudaSuccess ||
        cudaMalloc(&d_cell_start, sizeof(int32_t) * num_cells_cap) != cudaSuccess ||
        cudaMalloc(&d_run_seed, sizeof(int32_t) * n_events) != cudaSuccess ||
        cudaMalloc(&d_run_start, sizeof(int32_t) * n_events) != cudaSuccess ||
        cudaMalloc(&d_write_ranks, sizeof(int32_t) * n_events) != cudaSuccess ||
        cudaMalloc(&d_read_need, sizeof(int32_t) * n_events) != cudaSuccess ||
        cudaMalloc(&d_scalars, sizeof(int32_t) * 2) != cudaSuccess ||
        cudaMalloc(&d_slot_out, sizeof(float) * static_cast<size_t>(n_events) * dim) != cudaSuccess) {
        cleanup();
        return ES_ERR_CUDA;
    }

    // 1. Portable 64-bit key compaction (sort -> run boundaries -> cumsum -> scatter).
    init_compact_pairs_kernel<<<(compact_pow2 + 255) / 256, 256, 0, cu_stream>>>(
        write_cell_keys, read_cell_keys, d_compact_pairs, n_events, compact_pow2);
    if (launch_stable_bitonic_sort(d_compact_pairs, compact_pow2, cu_stream) != cudaSuccess) {
        cleanup();
        return ES_ERR_CUDA;
    }
    detect_unique_runs_kernel<<<(total_compact + 255) / 256, 256, 0, cu_stream>>>(
        d_compact_pairs, d_flags, total_compact);
    if (launch_inclusive_scan_sum(d_flags, d_scanned, d_blk_tmp, d_blk_scan, total_compact, cu_stream) != cudaSuccess) {
        cleanup();
        return ES_ERR_CUDA;
    }
    scatter_compacted_ids_kernel<<<(total_compact + 255) / 256, 256, 0, cu_stream>>>(
        d_compact_pairs, d_scanned, d_write_cid, d_read_cid, n_events);

    int32_t num_unique_cells = 0;
    if (cudaMemcpyAsync(&num_unique_cells, d_scanned + (total_compact - 1), sizeof(int32_t),
                        cudaMemcpyDeviceToHost, cu_stream) != cudaSuccess ||
        cudaStreamSynchronize(cu_stream) != cudaSuccess) {
        cleanup();
        return ES_ERR_CUDA;
    }
    if (num_unique_cells > num_cells_cap) {
        cleanup();
        return ES_ERR_INVALID_ARG;
    }

    // 2. Write ranking via stable sort on u = c_w * (T + 1) + t_w.
    cudaMemsetAsync(d_cell_start, 0xFF, sizeof(int32_t) * num_cells_cap, cu_stream);  // -1
    int32_t h_scalars_init[2] = {0, -1};
    cudaMemcpyAsync(d_scalars, h_scalars_init, sizeof(h_scalars_init), cudaMemcpyHostToDevice, cu_stream);

    build_write_composite_keys_kernel<<<(events_pow2 + 255) / 256, 256, 0, cu_stream>>>(
        d_write_cid, d_write_pairs, seq_len, cells_per_token, events_pow2);
    if (launch_stable_bitonic_sort(d_write_pairs, events_pow2, cu_stream) != cudaSuccess) {
        cleanup();
        return ES_ERR_CUDA;
    }
    detect_write_cell_starts_kernel<<<(n_events + 255) / 256, 256, 0, cu_stream>>>(
        d_write_pairs, d_run_seed, d_cell_start, &d_scalars[0], seq_len, n_events);
    if (launch_inclusive_scan_max(d_run_seed, d_run_start, d_blk_tmp, d_blk_scan, n_events, cu_stream) != cudaSuccess) {
        cleanup();
        return ES_ERR_CUDA;
    }
    compute_write_ranks_kernel<<<(n_events + 255) / 256, 256, 0, cu_stream>>>(
        d_write_pairs, d_run_start, d_write_ranks, &d_scalars[1], n_events);

    int32_t h_scalars[2] = {0, -1};
    if (cudaMemcpyAsync(h_scalars, d_scalars, sizeof(h_scalars), cudaMemcpyDeviceToHost, cu_stream) != cudaSuccess ||
        cudaStreamSynchronize(cu_stream) != cudaSuccess) {
        cleanup();
        return ES_ERR_CUDA;
    }
    const int32_t valid_writes = h_scalars[0];
    const int32_t max_rank = h_scalars[1];
    const int32_t rounds = (valid_writes > 0) ? (max_rank + 1) : 0;

    // Stability invariant: when each token touches distinct cells, rounds <= T strictly.
    if (rounds > seq_len) {
        cleanup();
        return ES_ERR_CUDA;
    }

    // 3. Regime-adaptive dispatch (crossover = 0.15 * T).
    int32_t use_cell_parallel = 0;
    if (force_mode == 1) {
        use_cell_parallel = 1;
    } else if (force_mode == 2) {
        use_cell_parallel = 0;
    } else {
        use_cell_parallel = (static_cast<float>(rounds) < eff_crossover * static_cast<float>(seq_len)) ? 1 : 0;
    }

    if (out_stats != nullptr) {
        int32_t h_stats[3] = {rounds, num_unique_cells, use_cell_parallel};
        cudaMemcpyAsync(out_stats, h_stats, sizeof(h_stats), cudaMemcpyHostToDevice, cu_stream);
    }

    cudaMemsetAsync(d_slot_out, 0, sizeof(float) * static_cast<size_t>(n_events) * dim, cu_stream);

    if (use_cell_parallel != 0) {
        // 4. Exact causal read scheduling: need = max(0, upper_bound(u_sorted, r_key) - cell_start[c_q]).
        schedule_causal_reads_kernel<<<(n_events + 255) / 256, 256, 0, cu_stream>>>(
            d_read_cid, d_write_pairs, d_cell_start, d_read_need, seq_len, cells_per_token, valid_writes);

        const int32_t num_r_buckets = rounds + 1;
        if (cudaMalloc(&d_w_counts, sizeof(int32_t) * (rounds > 0 ? rounds : 1)) != cudaSuccess ||
            cudaMalloc(&d_r_counts, sizeof(int32_t) * num_r_buckets) != cudaSuccess ||
            cudaMalloc(&d_w_grouped, sizeof(int32_t) * n_events) != cudaSuccess ||
            cudaMalloc(&d_r_grouped, sizeof(int32_t) * n_events) != cudaSuccess) {
            cleanup();
            return ES_ERR_CUDA;
        }
        cudaMemsetAsync(d_w_counts, 0, sizeof(int32_t) * (rounds > 0 ? rounds : 1), cu_stream);
        cudaMemsetAsync(d_r_counts, 0, sizeof(int32_t) * num_r_buckets, cu_stream);

        if (rounds > 0) {
            count_bucket_kernel<<<(n_events + 255) / 256, 256, 0, cu_stream>>>(
                d_write_ranks, d_w_counts, n_events, rounds);
        }
        count_bucket_kernel<<<(n_events + 255) / 256, 256, 0, cu_stream>>>(
            d_read_need, d_r_counts, n_events, num_r_buckets);

        std::vector<int32_t> h_w_cnt(rounds > 0 ? rounds : 1, 0);
        std::vector<int32_t> h_r_cnt(num_r_buckets, 0);
        if (rounds > 0) {
            cudaMemcpyAsync(h_w_cnt.data(), d_w_counts, sizeof(int32_t) * rounds, cudaMemcpyDeviceToHost, cu_stream);
        }
        cudaMemcpyAsync(h_r_cnt.data(), d_r_counts, sizeof(int32_t) * num_r_buckets, cudaMemcpyDeviceToHost, cu_stream);
        if (cudaStreamSynchronize(cu_stream) != cudaSuccess) {
            cleanup();
            return ES_ERR_CUDA;
        }

        std::vector<int32_t> h_w_off(rounds + 1, 0);
        for (int32_t r = 0; r < rounds; ++r) h_w_off[r + 1] = h_w_off[r] + h_w_cnt[r];
        std::vector<int32_t> h_r_off(num_r_buckets + 1, 0);
        for (int32_t r = 0; r < num_r_buckets; ++r) h_r_off[r + 1] = h_r_off[r] + h_r_cnt[r];

        if (rounds > 0) {
            cudaMemcpyAsync(d_w_counts, h_w_off.data(), sizeof(int32_t) * rounds, cudaMemcpyHostToDevice, cu_stream);
            scatter_write_by_rank_kernel<<<(n_events + 255) / 256, 256, 0, cu_stream>>>(
                d_write_pairs, d_write_ranks, d_w_counts, d_w_grouped, n_events, rounds);
        }
        cudaMemcpyAsync(d_r_counts, h_r_off.data(), sizeof(int32_t) * num_r_buckets, cudaMemcpyHostToDevice, cu_stream);
        scatter_read_by_need_kernel<<<(n_events + 255) / 256, 256, 0, cu_stream>>>(
            d_read_need, d_r_counts, d_r_grouped, n_events, num_r_buckets);

        const int block_d = (dim < 128) ? ((dim + 31) / 32 * 32) : 128;

        // Reads with need == 0 (before any write to their cell).
        if (h_r_cnt[0] > 0) {
            cell_parallel_read_round_kernel<<<h_r_cnt[0], block_d, 0, cu_stream>>>(
                d_r_grouped + h_r_off[0], d_read_cid, q, phi_r, cell_states, d_slot_out,
                h_r_cnt[0], cells_per_token, dim);
        }

        // Parallel rounds r = 0 .. rounds - 1.
        for (int32_t r = 0; r < rounds; ++r) {
            if (h_w_cnt[r] > 0) {
                cell_parallel_write_round_kernel<<<h_w_cnt[r], block_d, 0, cu_stream>>>(
                    d_w_grouped + h_w_off[r], d_write_cid, k, v, alpha, beta, phi_w,
                    cell_states, h_w_cnt[r], cells_per_token, dim);
            }
            if (h_r_cnt[r + 1] > 0) {
                cell_parallel_read_round_kernel<<<h_r_cnt[r + 1], block_d, 0, cu_stream>>>(
                    d_r_grouped + h_r_off[r + 1], d_read_cid, q, phi_r, cell_states, d_slot_out,
                    h_r_cnt[r + 1], cells_per_token, dim);
            }
        }
    } else {
        const int block_d = (dim < 128) ? ((dim + 31) / 32 * 32) : 128;
        token_sequential_scan_kernel<<<1, block_d, 0, cu_stream>>>(
            d_write_cid, d_read_cid, k, v, q, alpha, beta, phi_w, phi_r,
            cell_states, d_slot_out, seq_len, cells_per_token, dim);
    }

    reduce_deterministic_slots_kernel<<<(seq_len * dim + 255) / 256, 256, 0, cu_stream>>>(
        d_slot_out, out, seq_len, cells_per_token, dim);

    const cudaError_t err = cudaStreamSynchronize(cu_stream);
    cleanup();
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}


es_status_t es_mtp_chain_graph_stage_meta_i32(
    const int64_t* packed_inputs,
    const int32_t* page_table,
    const int32_t* full_to_swa_map,
    int32_t* positions,
    int32_t* mrope_positions,
    int32_t* out_loc,
    int32_t* kv_lens,
    int32_t* indptr,
    int32_t* gather_kv_indices,
    int32_t active_bs,
    int32_t padded_bs,
    int32_t num_steps,
    int32_t dummy_row,
    int32_t num_table_rows,
    int32_t max_seq_len,
    int32_t max_gather_total,
    int32_t shared_kv_readonly,
    es_stream_t stream)
{
    if (!packed_inputs || !page_table || !positions || !mrope_positions ||
        !out_loc || !kv_lens || !indptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (padded_bs <= 0 || padded_bs > 256 || active_bs < 0 || active_bs > padded_bs ||
        num_steps <= 0 || dummy_row < 0 || dummy_row >= num_table_rows ||
        num_table_rows <= 0 || max_seq_len <= 0 ||
        (gather_kv_indices != nullptr && max_gather_total > 0 && num_steps > 65535)) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int threads = (padded_bs < 32) ? 32 : ((padded_bs + 31) / 32 * 32);

    mtp_chain_stage_meta_kernel<<<num_steps, threads, 0, cu_stream>>>(
        packed_inputs, page_table, positions, mrope_positions,
        out_loc, kv_lens, indptr,
        active_bs, padded_bs, num_steps, dummy_row,
        num_table_rows, max_seq_len, shared_kv_readonly);

    if (gather_kv_indices != nullptr && max_gather_total > 0) {
        dim3 grid(static_cast<unsigned int>(padded_bs), static_cast<unsigned int>(num_steps));
        mtp_chain_gather_kv_kernel<<<grid, 128, 0, cu_stream>>>(
            packed_inputs, page_table, full_to_swa_map, kv_lens, indptr,
            gather_kv_indices, active_bs, padded_bs, num_steps,
            dummy_row, num_table_rows, max_seq_len, max_gather_total);
    }

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
