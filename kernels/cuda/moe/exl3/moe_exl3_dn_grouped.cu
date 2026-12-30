#include "moe_exl3_dn_grouped_internal.cuh"
#include <mutex>

namespace {

constexpr int kGroupedDnMaxDevs = 16;
constexpr int kGroupedDnMaxStreams = 32;

struct GroupedDetScratch {
    bool valid = false;
    cudaStream_t stream = nullptr;
    float* det_f32 = nullptr;
    size_t cap_f32 = 0;
    bool det_f32_pinned = false;
    uint8_t* pair_written = nullptr;
    size_t cap_pairs = 0;
    bool pair_written_pinned = false;
    int32_t* d_max_row = nullptr;
    bool max_row_pinned = false;
    float* dec_sk_partials = nullptr;
    size_t dec_cap_sk = 0;
    bool dec_sk_pinned = false;
    int32_t* dec_sk_done = nullptr;
    size_t dec_cap_sk_done = 0;
    bool dec_sk_done_pinned = false;
    float* sk_partials = nullptr;
    size_t cap_sk = 0;
    bool sk_pinned = false;
    int32_t* sk_done = nullptr;
    size_t cap_sk_done = 0;
    bool sk_done_pinned = false;
};

struct GroupedDnScratchTable {
    std::mutex mu;
    GroupedDetScratch slots[kGroupedDnMaxDevs][kGroupedDnMaxStreams];
    es_internal::EsRetiredBuf* retired[kGroupedDnMaxDevs] = {};
};

static GroupedDnScratchTable& grouped_dn_table() {
    static GroupedDnScratchTable tbl;
    return tbl;
}

static void grouped_dn_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= kGroupedDnMaxDevs) return;
    auto& t = grouped_dn_table();
    bool drain = false;
    {
        std::lock_guard<std::mutex> lock(t.mu);
        for (int i = 0; i < kGroupedDnMaxStreams; ++i) {
            auto& sl = t.slots[dev][i];
            if (sl.valid && sl.stream == s) {
                sl.det_f32_pinned = sl.pair_written_pinned = sl.max_row_pinned = false;
                sl.dec_sk_pinned = sl.dec_sk_done_pinned = sl.sk_pinned = sl.sk_done_pinned = false;
            }
        }
        drain = (t.retired[dev] != nullptr);
    }
    if (drain && es_internal::es_dev_active_captured_graphs(dev) == 0)
        (void)es_internal::es_drain_retired_bufs_device_wide(t.retired, t.mu, dev);
}

static void grouped_dn_on_release(int cur_dev, cudaStream_t s) {
    auto& t = grouped_dn_table();
    int32_t act[kGroupedDnMaxDevs] = {};
    for (int d = 0; d < kGroupedDnMaxDevs; ++d)
        if (s == nullptr || cur_dev < 0 || d == cur_dev) act[d] = es_internal::es_dev_active_captured_graphs(d);
    bool drain[kGroupedDnMaxDevs] = {};
    {
        std::lock_guard<std::mutex> lock(t.mu);
        for (int d = 0; d < kGroupedDnMaxDevs; ++d) {
            if (s != nullptr && cur_dev >= 0 && d != cur_dev) continue;
            bool touched = false;
            bool released_pinned = false;
            bool any_pinned_left = false;
            for (int i = 0; i < kGroupedDnMaxStreams; ++i) {
                auto& sl = t.slots[d][i];
                if (!sl.valid) continue;
                const bool sl_pinned = sl.det_f32_pinned || sl.pair_written_pinned ||
                                       sl.max_row_pinned || sl.dec_sk_pinned ||
                                       sl.dec_sk_done_pinned || sl.sk_pinned ||
                                       sl.sk_done_pinned;
                if (sl.stream != s) {
                    if (sl_pinned) any_pinned_left = true;
                    continue;
                }
                touched = true;
                if (sl_pinned) released_pinned = true;
                auto rf = [&](auto*& p, bool pin) {
                    if (p) {
                        es_internal::moe_retire_or_free_ptr(p, d, &t.retired[d], pin || act[d] > 0);
                        p = nullptr;
                    }
                };
                rf(sl.det_f32, sl.det_f32_pinned);
                rf(sl.pair_written, sl.pair_written_pinned);
                rf(sl.d_max_row, sl.max_row_pinned);
                rf(sl.dec_sk_partials, sl.dec_sk_pinned);
                rf(sl.dec_sk_done, sl.dec_sk_done_pinned);
                rf(sl.sk_partials, sl.sk_pinned);
                rf(sl.sk_done, sl.sk_done_pinned);
                sl = GroupedDetScratch{};
            }
            if (touched && !released_pinned && !any_pinned_left && act[d] == 0 && t.retired[d]) {
                drain[d] = true;
            }
        }
    }
    for (int d = 0; d < kGroupedDnMaxDevs; ++d)
        if (drain[d]) (void)es_internal::es_drain_retired_bufs_device_wide(t.retired, t.mu, d);
}

static GroupedDetScratch* find_grouped_dn_slot(
    GroupedDnScratchTable& tbl, int dev, cudaStream_t stream, bool allow_create)
{
    int free_idx = -1;
    for (int i = 0; i < kGroupedDnMaxStreams; ++i) {
        if (tbl.slots[dev][i].valid) {
            if (tbl.slots[dev][i].stream == stream) {
                return &tbl.slots[dev][i];
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (!allow_create || free_idx < 0) return nullptr;
    GroupedDetScratch& sl = tbl.slots[dev][free_idx];
    sl.valid = true;
    sl.stream = stream;
    return &sl;
}

static bool grouped_dn_ensure_buf(
    void** slot_ptr, size_t* slot_cap, bool* slot_pinned,
    size_t need_bytes, size_t alloc_bytes, bool zero_init,
    cudaStream_t stream, bool capturing, int dev, es_internal::EsRetiredBuf** retired,
    std::unique_lock<std::mutex>& lock)
{
    if (*slot_ptr != nullptr && *slot_cap >= need_bytes) {
        if (capturing) *slot_pinned = true;
        return true;
    }
    if (capturing) return false;
    void* new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, alloc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (zero_init && cudaMemsetAsync(new_ptr, 0, alloc_bytes, stream) != cudaSuccess) {
        lock.unlock();
        (void)cudaGetLastError();
        if (!es_internal::es_is_stream_capturing(stream) &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            (void)cudaFree(new_ptr);
        } else {
            lock.lock();
            es_internal::moe_retire_or_free_ptr(new_ptr, dev, retired, true);
            lock.unlock();
        }
        (void)cudaGetLastError();
        return false;
    }
    if (*slot_ptr != nullptr) {
        // Always retire replaced non-null buffers under the table mutex so a concurrent
        // host thread holding the previous pointer on the same stream cannot UAF.
        es_internal::moe_retire_or_free_ptr(*slot_ptr, dev, retired, true);
    }
    *slot_ptr = new_ptr;
    *slot_cap = alloc_bytes;
    return true;
}

static bool get_grouped_det_scratch(
    size_t need_pairs, size_t need_f32, cudaStream_t stream,
    float** out_f32, uint8_t** out_written, int32_t** out_max_row)
{
    int dev = 0;
    if (!es_internal::es_pin_cur_device(dev) || dev >= kGroupedDnMaxDevs) return false;
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(stream, &capturing)) return false;
    es_internal::es_register_stream_graph_unpin_cb(&grouped_dn_on_unpin);
    es_internal::es_register_stream_release_cb(&grouped_dn_on_release);
    GroupedDnScratchTable& tbl = grouped_dn_table();
    std::unique_lock<std::mutex> lock(tbl.mu);
    GroupedDetScratch* bp = find_grouped_dn_slot(tbl, dev, stream, !capturing);
    if (!bp) return false;
    GroupedDetScratch& b = *bp;

    size_t need_f32_bytes = 0;
    if (!es_internal::moe_checked_mul_sz(need_f32, sizeof(float), &need_f32_bytes)) {
        return false;
    }
    size_t cap_f32_bytes = b.cap_f32 * sizeof(float);
    if (!grouped_dn_ensure_buf(
            reinterpret_cast<void**>(&b.det_f32), &cap_f32_bytes, &b.det_f32_pinned,
            need_f32_bytes, need_f32_bytes, false,
            stream, capturing, dev, &tbl.retired[dev], lock)) {
        return false;
    }
    b.cap_f32 = cap_f32_bytes / sizeof(float);

    const size_t alloc_p = need_pairs < 1024u ? 1024u : need_pairs;
    if (!grouped_dn_ensure_buf(
            reinterpret_cast<void**>(&b.pair_written), &b.cap_pairs, &b.pair_written_pinned,
            need_pairs, alloc_p, false, stream, capturing, dev, &tbl.retired[dev], lock)) {
        return false;
    }

    size_t max_row_bytes = b.d_max_row ? sizeof(int32_t) : 0u;
    if (!grouped_dn_ensure_buf(
            reinterpret_cast<void**>(&b.d_max_row), &max_row_bytes, &b.max_row_pinned,
            sizeof(int32_t), sizeof(int32_t), false,
            stream, capturing, dev, &tbl.retired[dev], lock)) {
        return false;
    }
    *out_f32 = b.det_f32;
    *out_written = b.pair_written;
    *out_max_row = b.d_max_row;
    return true;
}

static bool get_dn_splitk_scratch(
    size_t need_floats, size_t need_done, cudaStream_t stream,
    float** out_partials, int32_t** out_done)
{
    int dev = 0;
    if (!es_internal::es_pin_cur_device(dev) || dev >= kGroupedDnMaxDevs) return false;
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(stream, &capturing)) return false;
    es_internal::es_register_stream_graph_unpin_cb(&grouped_dn_on_unpin);
    es_internal::es_register_stream_release_cb(&grouped_dn_on_release);
    GroupedDnScratchTable& tbl = grouped_dn_table();
    std::unique_lock<std::mutex> lock(tbl.mu);
    GroupedDetScratch* bp = find_grouped_dn_slot(tbl, dev, stream, !capturing);
    if (!bp) return false;
    GroupedDetScratch& b = *bp;

    size_t need_floats_bytes = 0;
    size_t need_done_bytes = 0;
    const size_t alloc_floats = need_floats < (4ULL << 20) ? (4ULL << 20) : need_floats;
    const size_t alloc_done = need_done < 65536ULL ? 65536ULL : need_done;
    size_t alloc_floats_bytes = 0;
    size_t alloc_done_bytes = 0;
    if (!es_internal::moe_checked_mul_sz(need_floats, sizeof(float), &need_floats_bytes) ||
        !es_internal::moe_checked_mul_sz(need_done, sizeof(int32_t), &need_done_bytes) ||
        !es_internal::moe_checked_mul_sz(alloc_floats, sizeof(float), &alloc_floats_bytes) ||
        !es_internal::moe_checked_mul_sz(alloc_done, sizeof(int32_t), &alloc_done_bytes)) {
        return false;
    }
    if (!b.dec_sk_partials || !b.dec_sk_done) {
        if (capturing) return false;
        size_t dec_sk_bytes = b.dec_cap_sk * sizeof(float);
        if (!b.dec_sk_partials) {
            if (!grouped_dn_ensure_buf(
                    reinterpret_cast<void**>(&b.dec_sk_partials), &dec_sk_bytes, &b.dec_sk_pinned,
                    alloc_floats_bytes, alloc_floats_bytes, false,
                    stream, capturing, dev, &tbl.retired[dev], lock)) {
                return false;
            }
            b.dec_cap_sk = dec_sk_bytes / sizeof(float);
        }
        size_t dec_done_bytes = b.dec_cap_sk_done * sizeof(int32_t);
        if (!b.dec_sk_done) {
            if (!grouped_dn_ensure_buf(
                    reinterpret_cast<void**>(&b.dec_sk_done), &dec_done_bytes, &b.dec_sk_done_pinned,
                    alloc_done_bytes, alloc_done_bytes, true,
                    stream, capturing, dev, &tbl.retired[dev], lock)) {
                return false;
            }
            b.dec_cap_sk_done = dec_done_bytes / sizeof(int32_t);
        }
    }
    if (need_floats <= b.dec_cap_sk && need_done <= b.dec_cap_sk_done) {
        if (capturing) {
            b.dec_sk_pinned = true;
            b.dec_sk_done_pinned = true;
        }
        *out_partials = b.dec_sk_partials;
        *out_done = b.dec_sk_done;
        return true;
    }
    size_t sk_bytes = b.cap_sk * sizeof(float);
    if (!grouped_dn_ensure_buf(
            reinterpret_cast<void**>(&b.sk_partials), &sk_bytes, &b.sk_pinned,
            need_floats_bytes, alloc_floats_bytes, false,
            stream, capturing, dev, &tbl.retired[dev], lock)) {
        return false;
    }
    b.cap_sk = sk_bytes / sizeof(float);

    size_t sk_done_bytes = b.cap_sk_done * sizeof(int32_t);
    if (!grouped_dn_ensure_buf(
            reinterpret_cast<void**>(&b.sk_done), &sk_done_bytes, &b.sk_done_pinned,
            need_done_bytes, alloc_done_bytes, true,
            stream, capturing, dev, &tbl.retired[dev], lock)) {
        return false;
    }
    b.cap_sk_done = sk_done_bytes / sizeof(int32_t);
    *out_partials = b.sk_partials;
    *out_done = b.sk_done;
    return true;
}

__global__ __launch_bounds__(128)
void moe_dn_grouped_det_reduce_f32_kernel(
    const float* __restrict__ det_f32,
    const uint8_t* __restrict__ pair_written,
    const int32_t* __restrict__ d_max_row,
    float* __restrict__ out_f32,
    int32_t hidden_dim,
    int32_t top_k)
{
    const int32_t r = (int32_t)blockIdx.y;
    const int32_t col = (int32_t)blockIdx.x * 128 + (int32_t)threadIdx.x;
    const int32_t pair_base = r * top_k;
    es_internal::es_pdl_wait();
    if (r < *d_max_row && col < hidden_dim) {
        float sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            const int32_t p = pair_base + k;
            if (pair_written[p]) {
                sum += det_f32[(int64_t)p * hidden_dim + col];
            }
        }
        out_f32[(int64_t)r * hidden_dim + col] = sum;
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

template <int V>
struct MoeDnBpwTag {
    static constexpr int value = V;
};

template <int bits, int cb, int TM>
__global__ __launch_bounds__(256, (bits >= 1 && bits <= 4 && TM == 8) ? 3 : ((bits <= 0 && TM >= 32) ? 1 : 2))
void moe_exl3_down_accum_grouped_kernel(
    const half* __restrict__ act_buf,
    const float* __restrict__ d_weights,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const void* const* __restrict__ d_down_trellis,
    const void* const* __restrict__ d_down_suh,
    const void* const* __restrict__ d_down_svh,
    float* __restrict__ out_f32,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    const uint8_t* __restrict__ d_down_bpw = nullptr,
    half* __restrict__ det_partials = nullptr,
    float* __restrict__ det_f32 = nullptr,
    uint8_t* __restrict__ pair_written = nullptr,
    int32_t* __restrict__ d_max_row = nullptr,
    float* __restrict__ dn_sk_partials = nullptr,
    int32_t* __restrict__ dn_sk_done = nullptr,
    int32_t split_k = 1)
{
    static_assert(TM == 8 || TM == 16 || TM == 32 || TM == 64, "Grouped MoE MMA kernel requires TM in {8, 16, 32, 64}");
    constexpr bool SWAP_AB = (TM == 8);
    constexpr int MT = SWAP_AB ? 1 : (TM / 16);
    (void)out_f32;
    constexpr int CHUNK_K = 128;
    constexpr int SH_OUT_STRIDE = 128 + 8;  // 136 floats (16B aligned)
    [[maybe_unused]] constexpr int TILE_U32 = (bits > 0) ? (8 * bits) : 0;

    constexpr int GROUP_SIZE_M = (TM <= 16) ? 4 : 8;
    constexpr int GROUP_SHIFT_M = (TM <= 16) ? 2 : 3;
    const int num_pid_n = (int)gridDim.x;
    const int num_pid_m = (int)gridDim.y;
    const int pid = (int)blockIdx.y * num_pid_n + (int)blockIdx.x;
    const int num_pid_in_group = num_pid_n << GROUP_SHIFT_M;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id << GROUP_SHIFT_M;
    const int rem_m = num_pid_m - first_pid_m;
    const int local_pid = pid - first_pid_m * num_pid_n;
    int pid_m, raw_pid_n;
    if (rem_m >= GROUP_SIZE_M) {
        pid_m = first_pid_m + (local_pid & (GROUP_SIZE_M - 1));
        raw_pid_n = local_pid >> GROUP_SHIFT_M;
    } else {
        pid_m = first_pid_m + (local_pid % rem_m);
        raw_pid_n = local_pid / rem_m;
    }
    const int pid_n = (group_id & 1) ? (num_pid_n - 1 - raw_pid_n) : raw_pid_n;

    int num_tiles = *d_num_tiles;
    if (pid_m >= num_tiles) return;

    const int sk = (int)blockIdx.z;
    int nb = pid_n;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kl = lane & 3;
    int lr0 = lane >> 2;
    int n0 = nb * 128;
    int nt = nb * 8 + warp;
    int ntiles = hidden_dim >> 4;
    bool nt_valid = (nt < ntiles);

    // 2-stage cp.async buffer aliases epilogue staging (4,352 B).
    constexpr int SH_EPILOG_U4 = (8 * SH_OUT_STRIDE * (int)sizeof(float) + 15) / 16;
    constexpr int SH_STAGE_U4 = (2 * TM * 16 > SH_EPILOG_U4) ? (2 * TM * 16) : SH_EPILOG_U4;
    alignas(16) __shared__ uint4 sh_stage[SH_STAGE_U4];
    float (*sh_out)[SH_OUT_STRIDE] = reinterpret_cast<float (*)[SH_OUT_STRIDE]>(sh_stage);
    __shared__ int32_t sh_pair[TM];
    __shared__ float sh_rw[TM];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits == 0 || bits > 5) ? 8 : 1][(bits == 0 || bits > 5) ? 64 : 1];

    [[maybe_unused]] const bool lane_in = (TILE_U32 >= 32 || lane < TILE_U32);
    constexpr float r_scale = 0.088388347648f;

    [[maybe_unused]] const size_t slice_stride = (size_t)ntiles * TILE_U32;
    const int num_chunks = (inter_dim + CHUNK_K - 1) / CHUNK_K;
    const int ch_per_sk = (num_chunks + split_k - 1) / split_k;
    const int ch_start = sk * ch_per_sk;
    int ch_end = ch_start + ch_per_sk;
    if (ch_end > num_chunks) ch_end = num_chunks;

    for (int tile_idx = pid_m; tile_idx < num_tiles; tile_idx += num_pid_m) {
        int32_t eid = tile_eid[tile_idx];
        int32_t start = tile_start[tile_idx];
        int32_t len = tile_len[tile_idx];

        if ((int)threadIdx.x < len) {
            int32_t p = sorted_pairs[start + threadIdx.x];
            sh_pair[threadIdx.x] = p;
            sh_rw[threadIdx.x] = d_weights[p];
        }
        const uint32_t* d_trellis = (const uint32_t*)d_down_trellis[eid];
        const half* d_suh = d_down_suh ? (const half*)d_down_suh[eid] : nullptr;
        const half* d_svh = d_down_svh ? (const half*)d_down_svh[eid] : nullptr;
        [[maybe_unused]] const int rs_swap = ((lane & 7) < len) ? (lane & 7) : 0;
        [[maybe_unused]] const int rs_swap_row = rs_swap * 16;
        [[maybe_unused]] const int rs_swap_swz = rs_swap & 7;
        __syncthreads();

        if (tile_idx == pid_m) es_internal::es_pdl_wait();

        float c0[MT][4] = {};
        [[maybe_unused]] float c1[MT][4] = {};

        const int ld_col16 = (int)threadIdx.x & 15;
        const int ld_m0 = (int)threadIdx.x >> 4;
        [[maybe_unused]] const half* const ld_src_base =
            (TM <= 16 && ld_m0 < len) ? (act_buf + (int64_t)sh_pair[ld_m0] * inter_dim + ld_col16 * 8) : nullptr;
        [[maybe_unused]] const int ld_dst_off = ld_m0 * 16 + (ld_col16 ^ (ld_m0 & 7));

        auto issue_load_chunk = [&](int stg, int k0_load) {
            int clen = inter_dim - k0_load;
            if (clen > CHUNK_K) clen = CHUNK_K;
            int n_vec16 = clen >> 3;
            uint4* dst_stage = sh_stage + stg * (TM * 16);
            if constexpr (TM <= 16) {
                if (ld_src_base != nullptr && ld_col16 < n_vec16) {
                    es_cp_async_cg_16(&dst_stage[ld_dst_off], ld_src_base + k0_load);
                }
            } else {
                #pragma unroll
                for (int m = ld_m0; m < TM; m += 16) {
                    if (m < len && ld_col16 < n_vec16) {
                        const half* src = act_buf + (int64_t)sh_pair[m] * inter_dim + k0_load + ld_col16 * 8;
                        es_cp_async_cg_16(&dst_stage[m * 16 + (ld_col16 ^ (m & 7))], src);
                    }
                }
            }
            es_cp_async_commit_group();
        };

        auto mma_mt_k32 = [&](uint32_t b00_0, uint32_t b01_0, uint32_t b10_0, uint32_t b11_0,
                              uint32_t b00_1, uint32_t b01_1, uint32_t b10_1, uint32_t b11_1,
                              const uint4* src_x, int tk) {
            if constexpr (SWAP_AB) {
                int col16 = tk * 2 + (lane >> 3);
                int r0 = lane & 7;
                int rs = (r0 < len) ? r0 : 0;
                uint32_t x0_0, x1_0, x0_1, x1_1;
                es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
                es_mma_m16n8k16(c0[0], b00_0, b10_0, b01_0, b11_0, x0_0, x1_0);
                es_mma_m16n8k16(c0[0], b00_1, b10_1, b01_1, b11_1, x0_1, x1_1);
            } else {
                int col16_0 = tk * 2 + (lane >> 4);
                int col16_1 = (tk + 1) * 2 + (lane >> 4);
                int r0 = lane & 15;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt == 0 || len > mt * 16) {
                        uint32_t a0, a1, a2, a3, d0, d1, d2, d3;
                        int r_idx = mt * 16 + r0;
                        int rs = (r_idx < len) ? r_idx : 0;
                        es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_0 ^ (rs & 7))]);
                        es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00_0, b01_0);
                        es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10_0, b11_0);
                        es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16_1 ^ (rs & 7))]);
                        es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3, b00_1, b01_1);
                        es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3, b10_1, b11_1);
                        es_mma_f16_flush(c0[mt], d0, d1);
                        es_mma_f16_flush(c1[mt], d2, d3);
                    }
                }
            }
        };

        auto mma_mt_k16 = [&](uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11,
                              const uint4* src_x, int tk) {
            if constexpr (SWAP_AB) {
                int col16 = tk * 2 + ((lane >> 3) & 1);
                int r0 = lane & 7;
                int rs = (r0 < len) ? r0 : 0;
                uint32_t x0, x1;
                es_internal_moe_dn::moe_ldmatrix_x2(x0, x1, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
                es_mma_m16n8k16(c0[0], b00, b10, b01, b11, x0, x1);
            } else {
                int col16 = tk * 2 + (lane >> 4);
                int r0 = lane & 15;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt == 0 || len > mt * 16) {
                        uint32_t a0, a1, a2, a3, d0, d1, d2, d3;
                        int r_idx = mt * 16 + r0;
                        int rs = (r_idx < len) ? r_idx : 0;
                        es_ldmatrix_x4(a0, a1, a2, a3, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
                        es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3, b00, b01);
                        es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3, b10, b11);
                        es_mma_f16_flush(c0[mt], d0, d1);
                        es_mma_f16_flush(c1[mt], d2, d3);
                    }
                }
            }
        };

        auto run_k_loop = [&](auto bpw_tag) {
            constexpr int B = decltype(bpw_tag)::value;
            constexpr int EFF_TILE_U32 = 8 * B;
            [[maybe_unused]] const bool eff_lane_in = (EFF_TILE_U32 >= 32 || lane < EFF_TILE_U32);
            [[maybe_unused]] const size_t eff_slice_stride = (size_t)ntiles * EFF_TILE_U32;

            int stage = 0;
            if (ch_start < ch_end) {
                issue_load_chunk(0, ch_start * CHUNK_K);
            }

            for (int ch = ch_start; ch < ch_end; ++ch) {
            int k0 = ch * CHUNK_K;
            int chunk_len = inter_dim - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

            if (ch + 1 < ch_end) {
                issue_load_chunk(stage ^ 1, k0 + CHUNK_K);
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            uint4* cur_x = sh_stage + stage * (TM * 16);
            if (d_suh) {
                es_half4 sd = ((const es_half4*)(d_suh + k0))[lane];
                for (int m = warp; m < len; m += 8) {
                    es_half4* rp = reinterpret_cast<es_half4*>(&cur_x[m * 16 + ((lane >> 1) ^ (m & 7))]);
                    es_half4 v = rp[lane & 1];
                    v.x = __hmul2(v.x, sd.x);
                    v.y = __hmul2(v.y, sd.y);
                    float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
                    float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
                    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                    es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                    rp[lane & 1] = v;
                }
                __syncthreads();
            }

            if (nt_valid) {
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                if (chunk_kt > 0) {
                    size_t tile_off = ((size_t)kt_base * ntiles + nt) * EFF_TILE_U32;

                    if constexpr (B >= 1 && B <= 4) {
                        const uint32_t* d_ptr = d_trellis + tile_off + lane;
                        uint32_t d_pf0 = 0u, d_pf1 = 0u;
                        if constexpr (B == 3 || B == 4) {
                            if (__builtin_expect(chunk_kt == 8, 1)) {
                                [[maybe_unused]] const int swap_base_swz = (lane >> 3) ^ rs_swap_swz;
                                [[maybe_unused]] const int rs_m16 = ((lane & 15) < len) ? (lane & 15) : 0;
                                [[maybe_unused]] const int rs_m16_row = rs_m16 * 16;
                                [[maybe_unused]] const int m16_base_swz = (lane >> 4) ^ (rs_m16 & 7);
                                if (eff_lane_in) {
                                    d_pf0 = __ldcs(d_ptr);
                                    d_pf1 = __ldcs(d_ptr + eff_slice_stride);
                                }
                                #pragma unroll
                                for (int tk = 0; tk < 8; tk += 2) {
                                    uint32_t cur_d0 = d_pf0, cur_d1 = d_pf1;
                                    if (tk < 6) {
                                        d_ptr += 2 * eff_slice_stride;
                                        if (eff_lane_in) {
                                            d_pf0 = __ldcs(d_ptr);
                                            d_pf1 = __ldcs(d_ptr + eff_slice_stride);
                                        }
                                    }
                                    half2 f0_0[2], f1_0[2];
                                    if constexpr (SWAP_AB) {
                                        uint32_t x0_0, x1_0, x0_1, x1_1;
                                        es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_x[rs_swap_row + ((tk * 2) ^ swap_base_swz)]);
                                        es_dq_shfl<B, cb>(cur_d0, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(c0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_0, x1_0);
                                        es_dq_shfl<B, cb>(cur_d1, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(c0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_1, x1_1);
                                    } else if constexpr (TM == 16) {
                                        const int x_idx0 = rs_m16_row + ((tk * 2) ^ m16_base_swz);
                                        const int x_idx1 = rs_m16_row + (((tk + 1) * 2) ^ m16_base_swz);
                                        uint32_t a0, a1, a2, a3, d0, d1, d2, d3;
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_x[x_idx0]);
                                        es_dq_shfl<B, cb>(cur_d0, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_x[x_idx1]);
                                        es_dq_shfl<B, cb>(cur_d1, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3,
                                                                *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3,
                                                                *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        es_mma_f16_flush(c0[0], d0, d1);
                                        es_mma_f16_flush(c1[0], d2, d3);
                                    } else {
                                        half2 f0_1[2], f1_1[2];
                                        es_dq_shfl<B, cb>(cur_d0, lane, f0_0, f1_0);
                                        es_dq_shfl<B, cb>(cur_d1, lane, f0_1, f1_1);
                                        mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                   *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                   *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                                   *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                                   cur_x, tk);
                                    }
                                }
                                chunk_kt = 0;
                            }
                        }
                        if (chunk_kt > 0 && eff_lane_in) {
                            d_pf0 = __ldcs(d_ptr);
                            if (chunk_kt > 1) d_pf1 = __ldcs(d_ptr + eff_slice_stride);
                        }
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            uint32_t cur_d0 = d_pf0, cur_d1 = d_pf1;
                            if (tk + 2 < chunk_kt) {
                                d_ptr += 2 * eff_slice_stride;
                                if (eff_lane_in) {
                                    d_pf0 = __ldcs(d_ptr);
                                    if (tk + 3 < chunk_kt) d_pf1 = __ldcs(d_ptr + eff_slice_stride);
                                }
                            }
                            half2 f0_0[2], f1_0[2];
                            [[maybe_unused]] half2 f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                if constexpr (SWAP_AB) {
                                    int col16 = tk * 2 + (lane >> 3);
                                    uint32_t x0_0, x1_0, x0_1, x1_1;
                                    es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_x[rs_swap_row + (col16 ^ rs_swap_swz)]);
                                    es_dq_shfl<B, cb>(cur_d0, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(c0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_0, x1_0);
                                    es_dq_shfl<B, cb>(cur_d1, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(c0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_1, x1_1);
                                } else {
                                    es_dq_shfl<B, cb>(cur_d0, lane, f0_0, f1_0);
                                    es_dq_shfl<B, cb>(cur_d1, lane, f0_1, f1_1);
                                    mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                               cur_x, tk);
                                }
                            } else {
                                es_dq_shfl<B, cb>(cur_d0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_x, tk);
                            }
                        }
                    } else if constexpr (B == 5) {
                        const uint32_t* d_ptr = d_trellis + tile_off + lane;
                        uint32_t d_lo0 = __ldcs(d_ptr);
                        uint32_t d_hi0 = (lane < 8) ? __ldcs(d_ptr + 32) : 0u;
                        uint32_t d_lo1 = 0u, d_hi1 = 0u;
                        if (chunk_kt > 1) {
                            d_lo1 = __ldcs(d_ptr + eff_slice_stride);
                            if (lane < 8) d_hi1 = __ldcs(d_ptr + eff_slice_stride + 32);
                        }
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            uint32_t cur_lo0 = d_lo0, cur_hi0 = d_hi0, cur_lo1 = d_lo1, cur_hi1 = d_hi1;
                            if (tk + 2 < chunk_kt) {
                                d_ptr += 2 * eff_slice_stride;
                                d_lo0 = __ldcs(d_ptr);
                                if (lane < 8) d_hi0 = __ldcs(d_ptr + 32);
                                if (tk + 3 < chunk_kt) {
                                    d_lo1 = __ldcs(d_ptr + eff_slice_stride);
                                    if (lane < 8) d_hi1 = __ldcs(d_ptr + eff_slice_stride + 32);
                                }
                            }
                            half2 f0_0[2], f1_0[2];
                            [[maybe_unused]] half2 f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                es_dq5_shfl<cb>(cur_lo0, cur_hi0, lane, f0_0, f1_0);
                                es_dq5_shfl<cb>(cur_lo1, cur_hi1, lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_x, tk);
                            } else {
                                es_dq5_shfl<cb>(cur_lo0, cur_hi0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_x, tk);
                            }
                        }
                    } else if constexpr (B > 5) {
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2];
                            [[maybe_unused]] half2 f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile<B, cb>(d_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile<B, cb>(d_trellis + tile_off + eff_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_x, tk);
                                tile_off += 2 * eff_slice_stride;
                            } else {
                                moe_decode_tile<B, cb>(d_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_x, tk);
                                tile_off += eff_slice_stride;
                            }
                        }
                    } else {
                        const int d_bpw = (int)d_down_bpw[eid];
                        const size_t d_tile_u32 = (size_t)(8 * d_bpw);
                        size_t d_tile_off = ((size_t)kt_base * ntiles + nt) * d_tile_u32;
                        const size_t d_slice_stride = (size_t)ntiles * d_tile_u32;
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2];
                            [[maybe_unused]] half2 f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile_dyn<cb>(d_bpw, d_trellis + d_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile_dyn<cb>(d_bpw, d_trellis + d_tile_off + d_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_x, tk);
                                d_tile_off += 2 * d_slice_stride;
                            } else {
                                moe_decode_tile_dyn<cb>(d_bpw, d_trellis + d_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_x, tk);
                                d_tile_off += d_slice_stride;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            stage ^= 1;
            }
        };

        if constexpr (bits > 0) {
            run_k_loop(MoeDnBpwTag<bits>{});
        } else if constexpr (bits == -1) {
            const int d_bpw = (int)d_down_bpw[eid];
            switch (d_bpw) {
                case 2: run_k_loop(MoeDnBpwTag<2>{}); break;
                case 3: run_k_loop(MoeDnBpwTag<3>{}); break;
                case 6: run_k_loop(MoeDnBpwTag<6>{}); break;
                default: run_k_loop(MoeDnBpwTag<4>{}); break;
            }
        } else {
            const int d_bpw = (int)d_down_bpw[eid];
            switch (d_bpw) {
                case 2: run_k_loop(MoeDnBpwTag<2>{}); break;
                case 3: run_k_loop(MoeDnBpwTag<3>{}); break;
                case 4: run_k_loop(MoeDnBpwTag<4>{}); break;
                case 5: run_k_loop(MoeDnBpwTag<5>{}); break;
                default: run_k_loop(MoeDnBpwTag<0>{}); break;
            }
        }

        // Epilogue: finalize 8 tokens in parallel across all 8 warps.
        [[maybe_unused]] int col0 = warp * 16 + kl * 2;
        constexpr int N_BLK = TM / 8;
        for (int blk = 0; blk < N_BLK; ++blk) {
            int m_base = blk * 8;
            if (m_base >= len) break;
            if constexpr (SWAP_AB) {
                float* sr0 = &sh_out[kl * 2][warp * 16 + lr0];
                float* sr1 = sr0 + SH_OUT_STRIDE;
                sr0[0] = nt_valid ? c0[0][0] : 0.0f;
                sr1[0] = nt_valid ? c0[0][1] : 0.0f;
                sr0[8] = nt_valid ? c0[0][2] : 0.0f;
                sr1[8] = nt_valid ? c0[0][3] : 0.0f;
            } else {
                // Static dispatch keeps c0/c1 in registers (zero 128B local stack) without unrolling the full epilogue.
                float2 d0v = make_float2(0.0f, 0.0f), d1v = make_float2(0.0f, 0.0f);
                if (nt_valid) {
                    #pragma unroll
                    for (int b_i = 0; b_i < N_BLK; ++b_i) {
                        if (b_i == blk) {
                            const int mt = b_i >> 1;
                            const int hi = (b_i & 1) << 1;
                            d0v = make_float2(c0[mt][hi], c0[mt][hi + 1]);
                            d1v = make_float2(c1[mt][hi], c1[mt][hi + 1]);
                        }
                    }
                }
                *reinterpret_cast<float2*>(&sh_out[lr0][col0]) = d0v;
                *reinterpret_cast<float2*>(&sh_out[lr0][col0 + 8]) = d1v;
            }
            __syncthreads();

            int m = m_base + warp;
            if (m < len) {
                const int32_t p = sh_pair[m];
                const int c = lane * 4;
                const int col = n0 + c;
                bool do_finalize = true;
                size_t done_idx = 0;
                if (dn_sk_partials != nullptr) {
                    const int64_t base_off = (int64_t)p * split_k * hidden_dim;
                    float* dst = dn_sk_partials + base_off + (int64_t)sk * hidden_dim + n0;
                    float4 my_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (col + 4 <= hidden_dim) {
                        my_v = *reinterpret_cast<const float4*>(&sh_out[warp][c]);
                        *reinterpret_cast<float4*>(dst + c) = my_v;
                    } else {
                        if (col + 0 < hidden_dim) { my_v.x = sh_out[warp][c + 0]; dst[c + 0] = my_v.x; }
                        if (col + 1 < hidden_dim) { my_v.y = sh_out[warp][c + 1]; dst[c + 1] = my_v.y; }
                        if (col + 2 < hidden_dim) { my_v.z = sh_out[warp][c + 2]; dst[c + 2] = my_v.z; }
                        if (col + 3 < hidden_dim) { my_v.w = sh_out[warp][c + 3]; dst[c + 3] = my_v.w; }
                    }
                    es_internal_moe_dn::moe_dn_fence_acq_rel_gpu();
                    __syncwarp();
                    int arrived = 0;
                    done_idx = (size_t)p * (size_t)num_pid_n + (size_t)nb;
                    if (lane == 0) {
                        arrived = es_internal_moe_dn::moe_dn_atom_add_acq_rel_gpu(&dn_sk_done[done_idx], 1);
                    }
                    do_finalize = (__shfl_sync(0xffffffffu, arrived, 0) == split_k - 1);
                    if (do_finalize) {
                        es_internal_moe_dn::moe_dn_fence_acq_rel_gpu();
                        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                        if (col + 4 <= hidden_dim) {
                            for (int s = 0; s < split_k; ++s) {
                                float4 vd = (s == sk) ? my_v : __ldcg(
                                    reinterpret_cast<const float4*>(dn_sk_partials + base_off + (int64_t)s * hidden_dim + col));
                                v0 += vd.x;
                                v1 += vd.y;
                                v2 += vd.z;
                                v3 += vd.w;
                            }
                        } else {
                            for (int s = 0; s < split_k; ++s) {
                                if (s == sk) {
                                    v0 += my_v.x;
                                    v1 += my_v.y;
                                    v2 += my_v.z;
                                    v3 += my_v.w;
                                } else {
                                    const float* pd = dn_sk_partials + base_off + (int64_t)s * hidden_dim + col;
                                    if (col + 0 < hidden_dim) v0 += __ldcg(pd + 0);
                                    if (col + 1 < hidden_dim) v1 += __ldcg(pd + 1);
                                    if (col + 2 < hidden_dim) v2 += __ldcg(pd + 2);
                                    if (col + 3 < hidden_dim) v3 += __ldcg(pd + 3);
                                }
                            }
                        }
                        sh_out[warp][c + 0] = v0; sh_out[warp][c + 1] = v1;
                        sh_out[warp][c + 2] = v2; sh_out[warp][c + 3] = v3;
                        __syncwarp();
                    }
                }
                if (do_finalize) {
                    float rw = sh_rw[m];
                    float dv[4];
                    moe_finalize_svh_128(&sh_out[warp][0], d_svh, n0, lane, dv);
                    const int64_t row_off = (int64_t)p * hidden_dim + n0;
                    if (det_partials != nullptr) {
                        if (n0 + 128 <= hidden_dim) {
                            es_half4 h;
                            h.x = __floats2half2_rn(rw * dv[0], rw * dv[1]);
                            h.y = __floats2half2_rn(rw * dv[2], rw * dv[3]);
                            es_store_128_half_warp(det_partials + row_off, h, lane);
                        } else if (col < hidden_dim) {
                            half* dp = det_partials + row_off + c;
                            if (col + 4 <= hidden_dim && (((uintptr_t)dp & 7) == 0)) {
                                es_half4 h;
                                h.x = __floats2half2_rn(rw * dv[0], rw * dv[1]);
                                h.y = __floats2half2_rn(rw * dv[2], rw * dv[3]);
                                *reinterpret_cast<es_half4*>(dp) = h;
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (col + i < hidden_dim) dp[i] = __float2half_rn(rw * dv[i]);
                                }
                            }
                        }
                    } else if (col < hidden_dim) {
                        float* dp = det_f32 + row_off + c;
                        if (col + 4 <= hidden_dim && (((uintptr_t)dp & 15) == 0)) {
                            *reinterpret_cast<float4*>(dp) = make_float4(
                                rw * dv[0], rw * dv[1], rw * dv[2], rw * dv[3]);
                        } else {
                            if (col + 0 < hidden_dim) dp[0] = rw * dv[0];
                            if (col + 1 < hidden_dim) dp[1] = rw * dv[1];
                            if (col + 2 < hidden_dim) dp[2] = rw * dv[2];
                            if (col + 3 < hidden_dim) dp[3] = rw * dv[3];
                        }
                        if (nb == 0 && lane == 0) {
                            pair_written[p] = 1;
                            atomicMax(d_max_row, (p / top_k) + 1);
                        }
                    }
                    if (dn_sk_partials != nullptr) {
                        __syncwarp();
                        if (lane == 0) {
                            es_internal_moe_dn::moe_dn_st_release_gpu(&dn_sk_done[done_idx], 0);
                        }
                    }
                }
            }
            if (blk + 1 < N_BLK || tile_idx + num_pid_m < num_tiles) {
                __syncthreads();
            }
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}


template <int bits, int cb, int TM>
static cudaError_t launch_moe_dn_grouped_tm(
    cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* det_partials, float* det_f32, uint8_t* pair_written,
    int32_t* d_max_row, float* dn_sk_partials, int32_t* dn_sk_done, int32_t split_k)
{
    return es_internal::launch_kernel_pdl(
        moe_exl3_down_accum_grouped_kernel<bits, cb, TM>,
        dn_grid, dim3(256, 1, 1), 0, stream,
        act_buf, d_weights, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles,
        d_down_trellis, d_down_suh, d_down_svh,
        out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written,
        d_max_row, dn_sk_partials, dn_sk_done, split_k);
}

template <int cb, int TM>
static cudaError_t launch_moe_dn_grouped_cb_tm(
    int32_t bits, cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* det_partials, float* det_f32, uint8_t* pair_written,
    int32_t* d_max_row, float* dn_sk_partials, int32_t* dn_sk_done, int32_t split_k)
{
    switch (bits) {
        case -1: return launch_moe_dn_grouped_tm<-1, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 0: return launch_moe_dn_grouped_tm<0, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 1: return launch_moe_dn_grouped_tm<1, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 2: return launch_moe_dn_grouped_tm<2, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 3: return launch_moe_dn_grouped_tm<3, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 4: return launch_moe_dn_grouped_tm<4, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 5: return launch_moe_dn_grouped_tm<5, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 6: return launch_moe_dn_grouped_tm<6, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 7: return launch_moe_dn_grouped_tm<7, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 8: return launch_moe_dn_grouped_tm<8, cb, TM>(stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, nullptr, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        default: return cudaErrorInvalidValue;
    }
}

template <int TM>
static cudaError_t launch_moe_dn_grouped_dispatch_tm(
    int32_t bits, int32_t cb, cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* det_partials, float* det_f32, uint8_t* pair_written,
    int32_t* d_max_row, float* dn_sk_partials, int32_t* dn_sk_done, int32_t split_k)
{
    switch (cb) {
        case 0: return launch_moe_dn_grouped_cb_tm<0, TM>(bits, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 1: return launch_moe_dn_grouped_cb_tm<1, TM>(bits, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        case 2: return launch_moe_dn_grouped_cb_tm<2, TM>(bits, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, dn_sk_partials, dn_sk_done, split_k);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

namespace es_internal {

cudaError_t prealloc_moe_dn_splitk(int32_t max_rows, int32_t top_k, int32_t hidden_dim, cudaStream_t stream) {
    if (max_rows <= 0 || top_k <= 0 || hidden_dim <= 0) return cudaErrorInvalidValue;
    const int32_t sk_rows = max_rows < 64 ? max_rows : 64;
    size_t base = 0, need = 0, need_bytes = 0, need_done = 0;
    if (!moe_checked_mul_sz((size_t)sk_rows, (size_t)top_k, &base) ||
        !moe_checked_mul_sz(base, 4u, &need) ||
        !moe_checked_mul_sz(need, (size_t)hidden_dim, &need) ||
        !moe_checked_mul_sz(need, sizeof(float), &need_bytes) ||
        !moe_checked_mul_sz(base, (size_t)((hidden_dim + 127) / 128), &need_done)) {
        return cudaErrorMemoryAllocation;
    }
    if (need_bytes > (64ULL << 20)) {
        if (!moe_checked_mul_sz(base, 2u, &need) ||
            !moe_checked_mul_sz(need, (size_t)hidden_dim, &need) ||
            !moe_checked_mul_sz(need, sizeof(float), &need_bytes)) {
            return cudaErrorMemoryAllocation;
        }
    }
    if (need == 0 || need_bytes > (64ULL << 20)) return cudaSuccess;
    float* partials = nullptr;
    int32_t* done = nullptr;
    return get_dn_splitk_scratch(need, need_done, stream, &partials, &done) ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t launch_moe_dn_grouped_ex(
    int32_t bits, int32_t cb, int32_t tile_tm, int32_t split_k, int32_t total_pairs,
    cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw, half* det_partials,
    half* fused_out_f16 = nullptr, int32_t* fused_done = nullptr, bool* out_fused_det = nullptr)
{
    if (out_fused_det != nullptr) *out_fused_det = false;
    float* det_f32 = nullptr;
    uint8_t* pair_written = nullptr;
    int32_t* d_max_row = nullptr;
    const size_t cap_pairs = (ws.cap_pairs > 0) ? (size_t)ws.cap_pairs : (size_t)top_k;
    if (det_partials == nullptr) {
        if (!get_grouped_det_scratch(cap_pairs, cap_pairs * (size_t)hidden_dim, stream,
                                     &det_f32, &pair_written, &d_max_row)) {
            return cudaErrorMemoryAllocation;
        }
        cudaError_t zerr = cudaMemsetAsync(pair_written, 0, cap_pairs, stream);
        if (zerr != cudaSuccess) return zerr;
        zerr = cudaMemsetAsync(d_max_row, 0, sizeof(int32_t), stream);
        if (zerr != cudaSuccess) return zerr;
    }

    float* sk_partials = nullptr;
    int32_t* sk_done = nullptr;
    int32_t eff_sk = split_k;
    if (eff_sk > 1 && d_expert_ids != nullptr && total_pairs > 0) {
        const size_t need = (size_t)total_pairs * (size_t)eff_sk * (size_t)hidden_dim;
        const size_t need_done = (size_t)total_pairs * (size_t)dn_grid.x;
        if (!get_dn_splitk_scratch(need, need_done, stream, &sk_partials, &sk_done)) {
            sk_partials = nullptr;
            sk_done = nullptr;
            eff_sk = 1;
        }
    } else {
        eff_sk = 1;
    }
    dn_grid.z = (unsigned)eff_sk;

    cudaError_t err = cudaErrorInvalidValue;
    const bool ksplit_w4_eligible =
        (tile_tm == 8) &&
        (total_pairs > 0) &&
        ((hidden_dim & 127) == 0) &&
        ((inter_dim & 127) == 0) &&
        (bits == -1 || bits == 0 || (bits >= 2 && bits <= 5)) &&
        (d_down_suh == nullptr);
    if (ksplit_w4_eligible) {
        const bool use_fused_det =
            (det_partials != nullptr) &&
            (d_expert_ids != nullptr) &&
            (fused_out_f16 != nullptr) &&
            (fused_done != nullptr) &&
            (top_k <= 32);
        err = es_internal_moe_dn::launch_moe_dn_ksplit_w4_dispatch(
            bits, cb, stream, dn_grid, ws, act_buf, d_expert_ids, d_weights,
            d_down_trellis, d_down_svh, hidden_dim, inter_dim, top_k, total_pairs,
            d_down_bpw, det_partials, det_f32, pair_written, d_max_row, sk_partials, sk_done, eff_sk,
            use_fused_det ? fused_out_f16 : nullptr, use_fused_det ? fused_done : nullptr);
        if (err == cudaSuccess && use_fused_det && out_fused_det != nullptr) {
            *out_fused_det = true;
        }
    } else if (tile_tm == 8) {
        err = launch_moe_dn_grouped_dispatch_tm<8>(bits, cb, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, sk_partials, sk_done, eff_sk);
    } else if (tile_tm == 16) {
        err = launch_moe_dn_grouped_dispatch_tm<16>(bits, cb, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, sk_partials, sk_done, eff_sk);
    } else if (tile_tm == 32) {
        err = launch_moe_dn_grouped_dispatch_tm<32>(bits, cb, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, sk_partials, sk_done, eff_sk);
    } else {
        err = launch_moe_dn_grouped_dispatch_tm<64>(bits, cb, stream, dn_grid, ws, act_buf, d_weights, d_down_trellis, d_down_suh, d_down_svh, out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials, det_f32, pair_written, d_max_row, sk_partials, sk_done, eff_sk);
    }
    if (err != cudaSuccess) return err;

    if (det_partials == nullptr) {
        const int32_t max_rows = (int32_t)((cap_pairs + (size_t)top_k - 1u) / (size_t)top_k);
        dim3 red_grid((unsigned)((hidden_dim + 127) / 128), (unsigned)max_rows, 1u);
        return es_internal::launch_kernel_pdl(
            moe_dn_grouped_det_reduce_f32_kernel, red_grid, dim3(128, 1, 1), 0, stream,
            det_f32, pair_written, d_max_row, out_f32, hidden_dim, top_k);
    }
    return cudaSuccess;
}

cudaError_t launch_moe_dn_grouped(
    int32_t bits, int32_t cb,
    cudaStream_t stream, dim3 dn_grid, const MoeRuntimeWorkspace& ws,
    const half* act_buf, const float* d_weights,
    const void* const* d_down_trellis, const void* const* d_down_suh, const void* const* d_down_svh,
    float* out_f32, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_down_bpw,
    half* det_partials)
{
    return launch_moe_dn_grouped_ex(
        bits, cb, MOE_GROUP_TM, 1, 0, stream, dn_grid, ws,
        act_buf, nullptr, d_weights,
        d_down_trellis, d_down_suh, d_down_svh,
        out_f32, hidden_dim, inter_dim, top_k, d_down_bpw, det_partials);
}

}  // namespace es_internal
