#include "moe_exl3_gu_grouped_internal.cuh"
#include <atomic>
#include <mutex>

namespace {

constexpr int kGuMaxDevs = 16;
constexpr int kGuMaxStreams = 32;

struct GuRetiredNode {
    void* ptr = nullptr;
    GuRetiredNode* next = nullptr;
};

struct GuSplitKScratch {
    float* partials = nullptr;
    size_t cap_floats = 0;
    bool p_pinned = false;
    int32_t* done = nullptr;
    size_t cap_done = 0;
    bool d_pinned = false;
};

struct GuSplitKSlot {
    bool valid = false;
    cudaStream_t stream = nullptr;
    GuSplitKScratch dec;
    GuSplitKScratch prefill;
};

struct GuRotXScratch {
    bool valid = false;
    cudaStream_t stream = nullptr;
    half* x_rot = nullptr;
    size_t cap_halfs = 0;
    bool pinned = false;
};

template <typename SlotT>
static SlotT* gu_find_slot(SlotT slots[kGuMaxDevs][kGuMaxStreams], int dev, cudaStream_t stream, bool allow_create) {
    int free_idx = -1;
    for (int i = 0; i < kGuMaxStreams; ++i) {
        if (slots[dev][i].valid) {
            if (slots[dev][i].stream == stream) return &slots[dev][i];
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }
    if (!allow_create || free_idx < 0) return nullptr;
    SlotT& sl = slots[dev][free_idx];
    sl.valid = true;
    sl.stream = stream;
    return &sl;
}

static bool gu_ensure_buf(
    void** slot_ptr, size_t* slot_cap, bool* slot_pinned,
    size_t need_bytes, size_t alloc_bytes, bool zero_init,
    cudaStream_t stream, bool capturing, GuRetiredNode** retired)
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
        (void)cudaGetLastError();
        (void)cudaFree(new_ptr);
        return false;
    }
    if (*slot_ptr != nullptr) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaFree(new_ptr);
            return false;
        }
        if (*slot_pinned) {
            *retired = new GuRetiredNode{*slot_ptr, *retired};
        } else {
            (void)cudaFree(*slot_ptr);
        }
    }
    *slot_ptr = new_ptr;
    *slot_cap = alloc_bytes;
    *slot_pinned = false;
    return true;
}

static bool get_gu_splitk_scratch(
    size_t need_floats, size_t need_done, cudaStream_t stream,
    float** out_partials, int32_t** out_done)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kGuMaxDevs) {
        (void)cudaGetLastError();
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    static std::mutex mu;
    static GuSplitKSlot slots[kGuMaxDevs][kGuMaxStreams];
    static GuRetiredNode* retired[kGuMaxDevs] = {};
    std::lock_guard<std::mutex> lock(mu);
    GuSplitKSlot* sp = gu_find_slot(slots, dev, stream, !capturing);
    if (!sp) return false;
    GuSplitKScratch& dec = sp->dec;
    if (!dec.partials || !dec.done) {
        if (capturing) return false;
        size_t af = need_floats < (4ULL << 20) ? (4ULL << 20) : need_floats;
        size_t dec_fb = dec.cap_floats * sizeof(float);
        if (!dec.partials) {
            if (!gu_ensure_buf(reinterpret_cast<void**>(&dec.partials), &dec_fb, &dec.p_pinned,
                               af * sizeof(float), af * sizeof(float), false, stream, capturing, &retired[dev])) {
                return false;
            }
            dec.cap_floats = dec_fb / sizeof(float);
        }
        size_t ad = need_done < 65536ULL ? 65536ULL : need_done;
        size_t dec_db = dec.cap_done * sizeof(int32_t);
        if (!dec.done) {
            if (!gu_ensure_buf(reinterpret_cast<void**>(&dec.done), &dec_db, &dec.d_pinned,
                               ad * sizeof(int32_t), ad * sizeof(int32_t), true, stream, capturing, &retired[dev])) {
                return false;
            }
            dec.cap_done = dec_db / sizeof(int32_t);
        }
    }
    if (need_floats <= dec.cap_floats && need_done <= dec.cap_done) {
        if (capturing) { dec.p_pinned = true; dec.d_pinned = true; }
        *out_partials = dec.partials;
        *out_done = dec.done;
        return true;
    }
    GuSplitKScratch& b = sp->prefill;
    size_t af = need_floats < (4ULL << 20) ? (4ULL << 20) : need_floats;
    size_t fb = b.cap_floats * sizeof(float);
    if (!gu_ensure_buf(reinterpret_cast<void**>(&b.partials), &fb, &b.p_pinned,
                       need_floats * sizeof(float), af * sizeof(float), false, stream, capturing, &retired[dev])) {
        return false;
    }
    b.cap_floats = fb / sizeof(float);
    size_t ad = need_done < 65536ULL ? 65536ULL : need_done;
    size_t db = b.cap_done * sizeof(int32_t);
    if (!gu_ensure_buf(reinterpret_cast<void**>(&b.done), &db, &b.d_pinned,
                       need_done * sizeof(int32_t), ad * sizeof(int32_t), true, stream, capturing, &retired[dev])) {
        return false;
    }
    b.cap_done = db / sizeof(int32_t);
    *out_partials = b.partials;
    *out_done = b.done;
    return true;
}

static bool get_gu_rot_x_scratch(
    size_t need_halfs, cudaStream_t stream, half** out_x_rot)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kGuMaxDevs) {
        (void)cudaGetLastError();
        return false;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    static std::mutex mu;
    static GuRotXScratch slots[kGuMaxDevs][kGuMaxStreams];
    static GuRetiredNode* retired[kGuMaxDevs] = {};
    std::lock_guard<std::mutex> lock(mu);
    GuRotXScratch* sp = gu_find_slot(slots, dev, stream, !capturing);
    if (!sp) return false;
    size_t alloc_halfs = need_halfs < (2ULL << 20) ? (2ULL << 20) : need_halfs;  // >= 4 MiB
    size_t cap_bytes = sp->cap_halfs * sizeof(half);
    if (!gu_ensure_buf(reinterpret_cast<void**>(&sp->x_rot), &cap_bytes, &sp->pinned,
                       need_halfs * sizeof(half), alloc_halfs * sizeof(half), false,
                       stream, capturing, &retired[dev])) {
        return false;
    }
    sp->cap_halfs = cap_bytes / sizeof(half);
    *out_x_rot = sp->x_rot;
    return true;
}


template <int V>
struct MoeBpwTag {
    static constexpr int value = V;
};

template <int bits, int cb, int TM>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ __launch_bounds__(256, (bits >= 1 && bits <= 4 && TM == 8) ? 3 : ((bits == 0 && TM == 8) ? 2 : ((bits <= 0 || bits > 5 || TM == 64 || (TM == 16 && (bits == 2 || bits == 3)) || (TM == 32 && bits == 4)) ? 1 : 2)))
#else
__global__ __launch_bounds__(256, (bits == 0 && TM == 8) ? 2 : ((bits <= 0 || bits > 5 || TM == 64) ? 1 : 2))
#endif
void moe_exl3_gate_up_swiglu_grouped_kernel(
    const half* __restrict__ hidden_f16,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ d_num_tiles,
    const void* const* __restrict__ d_gate_trellis,
    const void* const* __restrict__ d_gate_suh,
    const void* const* __restrict__ d_gate_svh,
    const void* const* __restrict__ d_up_trellis,
    const void* const* __restrict__ d_up_suh,
    const void* const* __restrict__ d_up_svh,
    half* __restrict__ act_buf,
    int32_t hidden_dim,
    int32_t inter_dim,
    int32_t top_k,
    const uint8_t* __restrict__ d_gate_bpw = nullptr,
    const uint8_t* __restrict__ d_up_bpw = nullptr,
    float* __restrict__ gu_sk_partials = nullptr,
    int32_t* __restrict__ gu_sk_done = nullptr,
    int32_t split_k = 1,
    const half* const* __restrict__ d_down_suh = nullptr)
{
    static_assert(TM == 8 || TM == 16 || TM == 32 || TM == 64, "Grouped MoE MMA kernel requires TM in {8, 16, 32, 64}");
    constexpr bool SWAP_AB = (TM == 8);
    constexpr int MT = SWAP_AB ? 1 : (TM / 16);
    constexpr int CHUNK_K = 128;
    constexpr int SH_OUT_STRIDE = 128 + 8;  // 136 floats (16B aligned)
    [[maybe_unused]] constexpr int TILE_U32 = (bits > 0) ? (8 * bits) : 0;

    constexpr int GROUP_SIZE_M = (TM <= 16) ? 4 : 8;
    const int num_pid_n = (int)gridDim.x;
    const int num_pid_m = (int)gridDim.y;
    const int pid = (int)blockIdx.y * num_pid_n + (int)blockIdx.x;
    const int num_pid_in_group = GROUP_SIZE_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_SIZE_M;
    const int rem_m = num_pid_m - first_pid_m;
    const int group_size_m = rem_m < GROUP_SIZE_M ? rem_m : GROUP_SIZE_M;
    const int local_pid = pid - first_pid_m * num_pid_n;
    const int pid_m = first_pid_m + (local_pid % group_size_m);
    const int pid_n = local_pid / group_size_m;

    const int sk = (int)blockIdx.z;
    int nb = pid_n;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kl = lane & 3;
    int lr0 = lane >> 2;
    int n0 = nb * 128;
    int nt = nb * 8 + warp;
    int ntiles = inter_dim >> 4;
    bool nt_valid = (nt < ntiles);

    // Dynamic smem: max((TM==8 ? 4 : 3) * TM * 16 * 16 B, 2 * 8 * 136 * 4 B).
    // Stage 0/1 form an always-on 2-stage cp.async double buffer; sh_xu_buf
    // sits at offset 2*TM*16; for TM==8, sh_xg_buf at 3*TM*16 enables parallel
    // Gate/Up Hadamard (4*2KB = 8KB <= 8.5KB epilogue). Epilogue aliases sh_dyn.
    extern __shared__ uint4 sh_dyn[];
    uint4* sh_stage = sh_dyn;
    uint4* sh_xu_buf = sh_dyn + 2 * TM * 16;
    [[maybe_unused]] uint4* sh_xg_buf = sh_dyn + 3 * TM * 16;
    float (*sh_out_g)[SH_OUT_STRIDE] = reinterpret_cast<float (*)[SH_OUT_STRIDE]>(sh_dyn);
    float (*sh_out_u)[SH_OUT_STRIDE] = reinterpret_cast<float (*)[SH_OUT_STRIDE]>(
        reinterpret_cast<float*>(sh_dyn) + 8 * SH_OUT_STRIDE);

    __shared__ int32_t sh_pair[TM];
    __shared__ int32_t sh_row[TM];
    [[maybe_unused]] __shared__ uint32_t sh_tile[(bits == 0 || bits > 5) ? 8 : 1][(bits == 0 || bits > 5) ? 64 : 1];

    [[maybe_unused]] const bool lane_in = (TILE_U32 >= 32 || lane < TILE_U32);
    constexpr float r_scale = 0.088388347648f;

    [[maybe_unused]] const size_t slice_stride = (size_t)ntiles * TILE_U32;
    const int num_chunks = (hidden_dim + CHUNK_K - 1) / CHUNK_K;
    const int ch_per_sk = (num_chunks + split_k - 1) / split_k;
    const int ch_start = sk * ch_per_sk;
    int ch_end = ch_start + ch_per_sk;
    if (ch_end > num_chunks) ch_end = num_chunks;

    es_internal::es_pdl_wait();
    int num_tiles = *d_num_tiles;
    if (pid_m >= num_tiles) return;

    for (int tile_idx = pid_m; tile_idx < num_tiles; tile_idx += num_pid_m) {
        int32_t eid = tile_eid[tile_idx];
        int32_t start = tile_start[tile_idx];
        int32_t len = tile_len[tile_idx];

        if ((int)threadIdx.x < len) {
            int32_t p = sorted_pairs[start + threadIdx.x];
            sh_pair[threadIdx.x] = p;
            sh_row[threadIdx.x] = p / top_k;
        }
        __syncthreads();

        const uint32_t* g_trellis = (const uint32_t*)d_gate_trellis[eid];
        const half* g_suh = d_gate_suh ? (const half*)d_gate_suh[eid] : nullptr;
        const half* g_svh = d_gate_svh ? (const half*)d_gate_svh[eid] : nullptr;
        const uint32_t* u_trellis = (const uint32_t*)d_up_trellis[eid];
        const half* u_suh = d_up_suh ? (const half*)d_up_suh[eid] : nullptr;
        const half* u_svh = d_up_svh ? (const half*)d_up_svh[eid] : nullptr;
        [[maybe_unused]] const int rs_swap = ((lane & 7) < len) ? (lane & 7) : 0;
        [[maybe_unused]] const int rs_swap_row = rs_swap * 16;
        [[maybe_unused]] const int rs_swap_swz = rs_swap & 7;

        float cg0[MT][4] = {};
        [[maybe_unused]] float cg1[MT][4] = {};
        float cu0[MT][4] = {};
        [[maybe_unused]] float cu1[MT][4] = {};

        auto issue_load_chunk = [&](int stg, int k0_load) {
            int clen = hidden_dim - k0_load;
            if (clen > CHUNK_K) clen = CHUNK_K;
            int n_vec16 = clen >> 3;
            uint4* dst_stage = sh_stage + stg * (TM * 16);
            int col16 = threadIdx.x & 15;
            int m0 = threadIdx.x >> 4;
            #pragma unroll
            for (int m = m0; m < TM; m += 16) {
                if (m < len && col16 < n_vec16) {
                    const half* src = hidden_f16 + (int64_t)sh_row[m] * hidden_dim + k0_load + col16 * 8;
                    es_cp_async_cg_16(&dst_stage[m * 16 + (col16 ^ (m & 7))], src);
                }
            }
            es_cp_async_commit_group();
        };

        auto mma_mt_k32 = [&](uint32_t b00_0, uint32_t b01_0, uint32_t b10_0, uint32_t b11_0,
                              uint32_t b00_1, uint32_t b01_1, uint32_t b10_1, uint32_t b11_1,
                              const uint4* src_x, int tk,
                              float c0[MT][4], float c1[MT][4]) {
            if constexpr (SWAP_AB) {
                (void)c1;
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
                              const uint4* src_x, int tk,
                              float c0[MT][4], float c1[MT][4]) {
            if constexpr (SWAP_AB) {
                (void)c1;
                int col16 = tk * 2 + ((lane >> 3) & 1);
                int r0 = lane & 7;
                int rs = (r0 < len) ? r0 : 0;
                uint32_t x0, x1;
                es_internal_moe_gu::moe_ldmatrix_x2(x0, x1, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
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
            constexpr int EFF_TILE_U32 = (B > 0) ? (8 * B) : 0;
            [[maybe_unused]] const bool eff_lane_in = (EFF_TILE_U32 >= 32 || lane < EFF_TILE_U32);
            [[maybe_unused]] const size_t eff_slice_stride = (size_t)ntiles * EFF_TILE_U32;

            int stage = 0;
            if (ch_start < ch_end) {
                issue_load_chunk(0, ch_start * CHUNK_K);
            }

            for (int ch = ch_start; ch < ch_end; ++ch) {
            int k0 = ch * CHUNK_K;
            int chunk_len = hidden_dim - k0;
            if (chunk_len > CHUNK_K) chunk_len = CHUNK_K;

            if (ch + 1 < ch_end) {
                issue_load_chunk(stage ^ 1, k0 + CHUNK_K);
                es_cp_async_wait_group<1>();
            } else {
                es_cp_async_wait_group<0>();
            }
            __syncthreads();

            uint4* cur_in = sh_stage + stage * (TM * 16);
            uint4* cur_xg = cur_in;
            uint4* cur_xu = sh_xu_buf;

            if (g_suh == nullptr && u_suh == nullptr) {
                cur_xu = cur_in;
            } else if (g_suh != nullptr && g_suh == u_suh) {
                es_half4 sg = ((const es_half4*)(g_suh + k0))[lane];
                for (int m = warp; m < len; m += 8) {
                    es_half4* rp = reinterpret_cast<es_half4*>(&cur_in[m * 16 + ((lane >> 1) ^ (m & 7))]);
                    es_half4 xv = rp[lane & 1];
                    xv.x = __hmul2(xv.x, sg.x);
                    xv.y = __hmul2(xv.y, sg.y);
                    float v0 = __half2float(__low2half(xv.x)), v1 = __half2float(__high2half(xv.x));
                    float v2 = __half2float(__low2half(xv.y)), v3 = __half2float(__high2half(xv.y));
                    moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
                    xv.x = __floats2half2_rn(v0, v1);
                    xv.y = __floats2half2_rn(v2, v3);
                    rp[lane & 1] = xv;
                }
                cur_xu = cur_in;
                __syncthreads();
            } else {
                bool did_parallel = false;
                if constexpr (SWAP_AB) {
                    if (len <= 4) {
                        const bool is_up = (warp >= 4);
                        const int m = is_up ? (warp - 4) : warp;
                        const half* suh_ptr = is_up ? u_suh : g_suh;
                        uint4* dst_buf = is_up ? sh_xu_buf : sh_xg_buf;
                        if (suh_ptr && m < len) {
                            es_half4 s = ((const es_half4*)(suh_ptr + k0))[lane];
                            int idx16 = m * 16 + ((lane >> 1) ^ (m & 7));
                            es_half4 xv = reinterpret_cast<const es_half4*>(&cur_in[idx16])[lane & 1];
                            xv.x = __hmul2(xv.x, s.x);
                            xv.y = __hmul2(xv.y, s.y);
                            float v0 = __half2float(__low2half(xv.x)), v1 = __half2float(__high2half(xv.x));
                            float v2 = __half2float(__low2half(xv.y)), v3 = __half2float(__high2half(xv.y));
                            moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
                            xv.x = __floats2half2_rn(v0, v1);
                            xv.y = __floats2half2_rn(v2, v3);
                            reinterpret_cast<es_half4*>(&dst_buf[idx16])[lane & 1] = xv;
                        }
                        cur_xg = g_suh ? sh_xg_buf : cur_in;
                        cur_xu = u_suh ? sh_xu_buf : cur_in;
                        did_parallel = true;
                    }
                }
                if (!did_parallel) {
                    for (int m = warp; m < len; m += 8) {
                        int idx16 = m * 16 + ((lane >> 1) ^ (m & 7));
                        es_half4* rpg = reinterpret_cast<es_half4*>(&cur_in[idx16]);
                        es_half4* rpu = reinterpret_cast<es_half4*>(&sh_xu_buf[idx16]);
                        es_half4 xv = rpg[lane & 1];
                        if (g_suh) {
                            es_half4 sg = ((const es_half4*)(g_suh + k0))[lane];
                            es_half4 vg;
                            vg.x = __hmul2(xv.x, sg.x);
                            vg.y = __hmul2(xv.y, sg.y);
                            float v0 = __half2float(__low2half(vg.x)), v1 = __half2float(__high2half(vg.x));
                            float v2 = __half2float(__low2half(vg.y)), v3 = __half2float(__high2half(vg.y));
                            moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
                            vg.x = __floats2half2_rn(v0, v1);
                            vg.y = __floats2half2_rn(v2, v3);
                            rpg[lane & 1] = vg;
                        }
                        if (u_suh) {
                            es_half4 su = ((const es_half4*)(u_suh + k0))[lane];
                            es_half4 vu;
                            vu.x = __hmul2(xv.x, su.x);
                            vu.y = __hmul2(xv.y, su.y);
                            float v0 = __half2float(__low2half(vu.x)), v1 = __half2float(__high2half(vu.x));
                            float v2 = __half2float(__low2half(vu.y)), v3 = __half2float(__high2half(vu.y));
                            moe_fwht128_warp(v0, v1, v2, v3, lane, r_scale);
                            vu.x = __floats2half2_rn(v0, v1);
                            vu.y = __floats2half2_rn(v2, v3);
                            rpu[lane & 1] = vu;
                        } else {
                            rpu[lane & 1] = xv;
                        }
                    }
                }
                __syncthreads();
            }

            if (nt_valid) {
                int kt_base = k0 >> 4;
                int chunk_kt = chunk_len >> 4;
                if (chunk_kt > 0) {
                    size_t tile_off = ((size_t)kt_base * ntiles + nt) * EFF_TILE_U32;

                    if constexpr (B >= 1 && B <= 4) {
                        const uint32_t* g_ptr = g_trellis + tile_off + lane;
                        const uint32_t* u_ptr = u_trellis + tile_off + lane;
                        uint32_t g_pf0 = 0u, g_pf1 = 0u, u_pf0 = 0u, u_pf1 = 0u;
                        if constexpr (((B == 3 || B == 4) && TM == 8) || (B == 4 && TM == 16)) {
                            if (__builtin_expect(chunk_kt == 8, 1)) {
                                if constexpr (SWAP_AB) {
                                    const int swap_base_swz = (lane >> 3) ^ rs_swap_swz;
                                    if (eff_lane_in) {
                                        g_pf0 = __ldcs(g_ptr);
                                        u_pf0 = __ldcs(u_ptr);
                                        g_pf1 = __ldcs(g_ptr + eff_slice_stride);
                                        u_pf1 = __ldcs(u_ptr + eff_slice_stride);
                                    }
                                    #pragma unroll 2
                                    for (int tk = 0; tk < 8; tk += 2) {
                                        uint32_t cur_g0 = g_pf0, cur_g1 = g_pf1, cur_u0 = u_pf0, cur_u1 = u_pf1;
                                        if (tk < 6) {
                                            g_ptr += 2 * eff_slice_stride;
                                            u_ptr += 2 * eff_slice_stride;
                                            if (eff_lane_in) {
                                                g_pf0 = __ldcs(g_ptr);
                                                u_pf0 = __ldcs(u_ptr);
                                                g_pf1 = __ldcs(g_ptr + eff_slice_stride);
                                                u_pf1 = __ldcs(u_ptr + eff_slice_stride);
                                            }
                                        }
                                        half2 f0_0[2], f1_0[2];
                                        const int x_idx = rs_swap_row + ((tk * 2) ^ swap_base_swz);
                                        uint32_t x0_0, x1_0, x0_1, x1_1;
                                        es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_xg[x_idx]);
                                        es_dq_shfl<B, cb>(cur_g0, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(cg0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_0, x1_0);
                                        es_dq_shfl<B, cb>(cur_g1, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(cg0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_1, x1_1);
                                        if (cur_xu != cur_xg) {
                                            es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_xu[x_idx]);
                                        }
                                        es_dq_shfl<B, cb>(cur_u0, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(cu0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_0, x1_0);
                                        es_dq_shfl<B, cb>(cur_u1, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(cu0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_1, x1_1);
                                    }
                                } else {
                                    const int rs_m16 = ((lane & 15) < len) ? (lane & 15) : 0;
                                    const int rs_m16_row = rs_m16 * 16;
                                    const int m16_base_swz = (lane >> 4) ^ (rs_m16 & 7);
                                    #pragma unroll 1
                                    for (int tk = 0; tk < 8; tk += 2) {
                                        uint32_t w_tmp = eff_lane_in ? __ldcs(g_ptr) : 0u;
                                        half2 f0_0[2], f1_0[2];
                                        const int x_idx0 = rs_m16_row + ((tk * 2) ^ m16_base_swz);
                                        const int x_idx1 = rs_m16_row + (((tk + 1) * 2) ^ m16_base_swz);
                                        uint32_t a0, a1, a2, a3, d0, d1, d2, d3;
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_xg[x_idx0]);
                                        es_dq_shfl<B, cb>(w_tmp, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        w_tmp = eff_lane_in ? __ldcs(g_ptr + eff_slice_stride) : 0u;
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_xg[x_idx1]);
                                        es_dq_shfl<B, cb>(w_tmp, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3,
                                                                *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3,
                                                                *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        es_mma_f16_flush(cg0[0], d0, d1);
                                        es_mma_f16_flush(cg1[0], d2, d3);

                                        w_tmp = eff_lane_in ? __ldcs(u_ptr) : 0u;
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_xu[x_idx0]);
                                        es_dq_shfl<B, cb>(w_tmp, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        w_tmp = eff_lane_in ? __ldcs(u_ptr + eff_slice_stride) : 0u;
                                        if (tk < 6) {
                                            g_ptr += 2 * eff_slice_stride;
                                            u_ptr += 2 * eff_slice_stride;
                                        }
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_xu[x_idx1]);
                                        es_dq_shfl<B, cb>(w_tmp, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3,
                                                                *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3,
                                                                *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        es_mma_f16_flush(cu0[0], d0, d1);
                                        es_mma_f16_flush(cu1[0], d2, d3);
                                    }
                                }
                                chunk_kt = 0;
                            }
                        }
                        if (chunk_kt > 0) {
                            if constexpr (TM >= 16) {
                                #pragma unroll 1
                                for (int tk = 0; tk < chunk_kt; ++tk) {
                                    half2 f0_0[2], f1_0[2];
                                    const uint32_t wg = eff_lane_in ? __ldcs(g_ptr) : 0u;
                                    es_dq_shfl<B, cb>(wg, lane, f0_0, f1_0);
                                    mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               cur_xg, tk, cg0, cg1);
                                    const uint32_t wu = eff_lane_in ? __ldcs(u_ptr) : 0u;
                                    es_dq_shfl<B, cb>(wu, lane, f0_0, f1_0);
                                    mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               cur_xu, tk, cu0, cu1);
                                    g_ptr += eff_slice_stride;
                                    u_ptr += eff_slice_stride;
                                }
                                chunk_kt = 0;
                            } else if (eff_lane_in) {
                                g_pf0 = __ldcs(g_ptr);
                                u_pf0 = __ldcs(u_ptr);
                                if (chunk_kt > 1) {
                                    g_pf1 = __ldcs(g_ptr + eff_slice_stride);
                                    u_pf1 = __ldcs(u_ptr + eff_slice_stride);
                                }
                            }
                        }
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            uint32_t cur_g0 = g_pf0, cur_g1 = g_pf1, cur_u0 = u_pf0, cur_u1 = u_pf1;
                            if (tk + 2 < chunk_kt) {
                                g_ptr += 2 * eff_slice_stride;
                                u_ptr += 2 * eff_slice_stride;
                                if (eff_lane_in) {
                                    g_pf0 = __ldcs(g_ptr);
                                    u_pf0 = __ldcs(u_ptr);
                                    if (tk + 3 < chunk_kt) {
                                        g_pf1 = __ldcs(g_ptr + eff_slice_stride);
                                        u_pf1 = __ldcs(u_ptr + eff_slice_stride);
                                    }
                                }
                            }
                            half2 f0_0[2], f1_0[2];
                            if (tk + 1 < chunk_kt) {
                                if constexpr (SWAP_AB) {
                                    int col16 = tk * 2 + (lane >> 3);
                                    int x_idx = rs_swap_row + (col16 ^ rs_swap_swz);
                                    uint32_t x0_0, x1_0, x0_1, x1_1;
                                    es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_xg[x_idx]);
                                    es_dq_shfl<B, cb>(cur_g0, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(cg0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_0, x1_0);
                                    es_dq_shfl<B, cb>(cur_g1, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(cg0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_1, x1_1);
                                    if (cur_xu != cur_xg) {
                                        es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_xu[x_idx]);
                                    }
                                    es_dq_shfl<B, cb>(cur_u0, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(cu0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_0, x1_0);
                                    es_dq_shfl<B, cb>(cur_u1, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(cu0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_1, x1_1);
                                } else {
                                    half2 f0_1[2], f1_1[2];
                                    es_dq_shfl<B, cb>(cur_g0, lane, f0_0, f1_0);
                                    es_dq_shfl<B, cb>(cur_g1, lane, f0_1, f1_1);
                                    mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                               cur_xg, tk, cg0, cg1);
                                    es_dq_shfl<B, cb>(cur_u0, lane, f0_0, f1_0);
                                    es_dq_shfl<B, cb>(cur_u1, lane, f0_1, f1_1);
                                    mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                               cur_xu, tk, cu0, cu1);
                                }
                            } else {
                                es_dq_shfl<B, cb>(cur_g0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                es_dq_shfl<B, cb>(cur_u0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                            }
                        }
                    } else if constexpr (B == 5) {
                        const uint32_t* g_ptr = g_trellis + tile_off;
                        const uint32_t* u_ptr = u_trellis + tile_off;
                        if constexpr (TM >= 32) {
                            #pragma unroll 1
                            for (int tk = 0; tk < chunk_kt; ++tk) {
                                half2 f0_0[2], f1_0[2];
                                uint32_t g_lo0 = __ldcs(g_ptr + lane);
                                uint32_t g_hi0 = (lane < 8) ? __ldcs(g_ptr + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(g_lo0, g_hi0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                uint32_t u_lo0 = __ldcs(u_ptr + lane);
                                uint32_t u_hi0 = (lane < 8) ? __ldcs(u_ptr + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(u_lo0, u_hi0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                                g_ptr += eff_slice_stride;
                                u_ptr += eff_slice_stride;
                            }
                        } else {
                        #pragma unroll 1
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                uint32_t g_lo0 = __ldcs(g_ptr + lane);
                                uint32_t g_hi0 = (lane < 8) ? __ldcs(g_ptr + 32 + lane) : 0u;
                                uint32_t g_lo1 = __ldcs(g_ptr + eff_slice_stride + lane);
                                uint32_t g_hi1 = (lane < 8) ? __ldcs(g_ptr + eff_slice_stride + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(g_lo0, g_hi0, lane, f0_0, f1_0);
                                es_dq5_shfl<cb>(g_lo1, g_hi1, lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0, cg1);
                                uint32_t u_lo0 = __ldcs(u_ptr + lane);
                                uint32_t u_hi0 = (lane < 8) ? __ldcs(u_ptr + 32 + lane) : 0u;
                                uint32_t u_lo1 = __ldcs(u_ptr + eff_slice_stride + lane);
                                uint32_t u_hi1 = (lane < 8) ? __ldcs(u_ptr + eff_slice_stride + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(u_lo0, u_hi0, lane, f0_0, f1_0);
                                es_dq5_shfl<cb>(u_lo1, u_hi1, lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0, cu1);
                                g_ptr += 2 * eff_slice_stride;
                                u_ptr += 2 * eff_slice_stride;
                            } else {
                                uint32_t g_lo0 = __ldcs(g_ptr + lane);
                                uint32_t g_hi0 = (lane < 8) ? __ldcs(g_ptr + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(g_lo0, g_hi0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                uint32_t u_lo0 = __ldcs(u_ptr + lane);
                                uint32_t u_hi0 = (lane < 8) ? __ldcs(u_ptr + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(u_lo0, u_hi0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                                g_ptr += eff_slice_stride;
                                u_ptr += eff_slice_stride;
                            }
                        }
                        }
                    } else if constexpr (B > 5) {
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile<B, cb>(g_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile<B, cb>(g_trellis + tile_off + eff_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0, cg1);
                                moe_decode_tile<B, cb>(u_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile<B, cb>(u_trellis + tile_off + eff_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0, cu1);
                                tile_off += 2 * eff_slice_stride;
                            } else {
                                moe_decode_tile<B, cb>(g_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                moe_decode_tile<B, cb>(u_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                                tile_off += eff_slice_stride;
                            }
                        }
                    } else if constexpr (B == -1) {
                        const int g_bpw = (int)d_gate_bpw[eid];
                        const int u_bpw = (int)d_up_bpw[eid];
                        const size_t g_tile_u32 = (size_t)(8 * g_bpw);
                        const size_t u_tile_u32 = (size_t)(8 * u_bpw);
                        size_t g_tile_off = ((size_t)kt_base * ntiles + nt) * g_tile_u32;
                        size_t u_tile_off = ((size_t)kt_base * ntiles + nt) * u_tile_u32;
                        const size_t g_slice_stride = (size_t)ntiles * g_tile_u32;
                        const size_t u_slice_stride = (size_t)ntiles * u_tile_u32;
                        const bool g_lane_in = (g_tile_u32 >= 32u || (size_t)lane < g_tile_u32);
                        const bool u_lane_in = (u_tile_u32 >= 32u || (size_t)lane < u_tile_u32);
                        auto dq_shfl_234 = [&](int bpw, bool lane_ok, const uint32_t* ptr, half2 f0[2], half2 f1[2]) {
                            uint32_t w = lane_ok ? __ldcs(ptr + lane) : 0u;
                            switch (bpw) {
                                case 2: es_dq_shfl<2, cb>(w, lane, f0, f1); break;
                                case 3: es_dq_shfl<3, cb>(w, lane, f0, f1); break;
                                default: es_dq_shfl<4, cb>(w, lane, f0, f1); break;
                            }
                        };
                        if constexpr (SWAP_AB) {
                            #pragma unroll 1
                            for (int tk = 0; tk < chunk_kt; ++tk) {
                                half2 f0_0[2], f1_0[2];
                                dq_shfl_234(g_bpw, g_lane_in, g_trellis + g_tile_off, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                dq_shfl_234(u_bpw, u_lane_in, u_trellis + u_tile_off, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                                g_tile_off += g_slice_stride;
                                u_tile_off += u_slice_stride;
                            }
                        } else {
                            for (int tk = 0; tk < chunk_kt; tk += 2) {
                                half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                                if (tk + 1 < chunk_kt) {
                                    dq_shfl_234(g_bpw, g_lane_in, g_trellis + g_tile_off, f0_0, f1_0);
                                    dq_shfl_234(g_bpw, g_lane_in, g_trellis + g_tile_off + g_slice_stride, f0_1, f1_1);
                                    mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                               cur_xg, tk, cg0, cg1);
                                    dq_shfl_234(u_bpw, u_lane_in, u_trellis + u_tile_off, f0_0, f1_0);
                                    dq_shfl_234(u_bpw, u_lane_in, u_trellis + u_tile_off + u_slice_stride, f0_1, f1_1);
                                    mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                               cur_xu, tk, cu0, cu1);
                                    g_tile_off += 2 * g_slice_stride;
                                    u_tile_off += 2 * u_slice_stride;
                                } else {
                                    dq_shfl_234(g_bpw, g_lane_in, g_trellis + g_tile_off, f0_0, f1_0);
                                    mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               cur_xg, tk, cg0, cg1);
                                    dq_shfl_234(u_bpw, u_lane_in, u_trellis + u_tile_off, f0_0, f1_0);
                                    mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               cur_xu, tk, cu0, cu1);
                                    g_tile_off += g_slice_stride;
                                    u_tile_off += u_slice_stride;
                                }
                            }
                        }
                    } else {
                        const int g_bpw = (int)d_gate_bpw[eid];
                        const int u_bpw = (int)d_up_bpw[eid];
                        const size_t g_tile_u32 = (size_t)(8 * g_bpw);
                        const size_t u_tile_u32 = (size_t)(8 * u_bpw);
                        size_t g_tile_off = ((size_t)kt_base * ntiles + nt) * g_tile_u32;
                        size_t u_tile_off = ((size_t)kt_base * ntiles + nt) * u_tile_u32;
                        const size_t g_slice_stride = (size_t)ntiles * g_tile_u32;
                        const size_t u_slice_stride = (size_t)ntiles * u_tile_u32;
                        if constexpr (SWAP_AB || TM >= 64) {
                            #pragma unroll 1
                            for (int tk = 0; tk < chunk_kt; ++tk) {
                                half2 f0_0[2], f1_0[2];
                                moe_decode_tile_dyn<cb>(g_bpw, g_trellis + g_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                moe_decode_tile_dyn<cb>(u_bpw, u_trellis + u_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                                g_tile_off += g_slice_stride;
                                u_tile_off += u_slice_stride;
                            }
                        } else {
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile_dyn<cb>(g_bpw, g_trellis + g_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile_dyn<cb>(g_bpw, g_trellis + g_tile_off + g_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0, cg1);
                                moe_decode_tile_dyn<cb>(u_bpw, u_trellis + u_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile_dyn<cb>(u_bpw, u_trellis + u_tile_off + u_slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0, cu1);
                                g_tile_off += 2 * g_slice_stride;
                                u_tile_off += 2 * u_slice_stride;
                            } else {
                                moe_decode_tile_dyn<cb>(g_bpw, g_trellis + g_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                moe_decode_tile_dyn<cb>(u_bpw, u_trellis + u_tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                                g_tile_off += g_slice_stride;
                                u_tile_off += u_slice_stride;
                            }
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
            run_k_loop(MoeBpwTag<bits>{});
        } else if constexpr (bits == -1) {
            const int g_bpw = (int)d_gate_bpw[eid];
            const int u_bpw = (int)d_up_bpw[eid];
            if (g_bpw == u_bpw) {
                switch (g_bpw) {
                    case 2: run_k_loop(MoeBpwTag<2>{}); break;
                    case 3: run_k_loop(MoeBpwTag<3>{}); break;
                    case 6: run_k_loop(MoeBpwTag<6>{}); break;
                    default: run_k_loop(MoeBpwTag<4>{}); break;
                }
            } else {
                run_k_loop(MoeBpwTag<-1>{});
            }
        } else {
            const int g_bpw = (int)d_gate_bpw[eid];
            const int u_bpw = (int)d_up_bpw[eid];
            const int mono_bpw = (g_bpw == u_bpw) ? g_bpw : 0;
            switch (mono_bpw) {
                case 2: run_k_loop(MoeBpwTag<2>{}); break;
                case 3: run_k_loop(MoeBpwTag<3>{}); break;
                case 4: run_k_loop(MoeBpwTag<4>{}); break;
                case 5: run_k_loop(MoeBpwTag<5>{}); break;
                default: run_k_loop(MoeBpwTag<0>{}); break;
            }
        }

        // Epilogue: finalize 8 tokens in parallel across all 8 warps.
        [[maybe_unused]] int c0 = warp * 16 + kl * 2;
        constexpr int N_BLK = TM / 8;
        for (int blk = 0; blk < N_BLK; ++blk) {
            int m_base = blk * 8;
            if (m_base >= len) break;
            if constexpr (SWAP_AB) {
                const int n_e0 = warp * 16 + lr0;
                float* gr0 = &sh_out_g[kl * 2][n_e0];
                float* gr1 = gr0 + SH_OUT_STRIDE;
                gr0[0] = nt_valid ? cg0[0][0] : 0.0f;
                gr1[0] = nt_valid ? cg0[0][1] : 0.0f;
                gr0[8] = nt_valid ? cg0[0][2] : 0.0f;
                gr1[8] = nt_valid ? cg0[0][3] : 0.0f;

                float* ur0 = &sh_out_u[kl * 2][n_e0];
                float* ur1 = ur0 + SH_OUT_STRIDE;
                ur0[0] = nt_valid ? cu0[0][0] : 0.0f;
                ur1[0] = nt_valid ? cu0[0][1] : 0.0f;
                ur0[8] = nt_valid ? cu0[0][2] : 0.0f;
                ur1[8] = nt_valid ? cu0[0][3] : 0.0f;
            } else {
                // Static dispatch keeps cg0/cg1/cu0/cu1 in registers (zero 256B local stack) without unrolling the full epilogue.
                float2 g0v = make_float2(0.0f, 0.0f), g1v = make_float2(0.0f, 0.0f);
                float2 u0v = make_float2(0.0f, 0.0f), u1v = make_float2(0.0f, 0.0f);
                if (nt_valid) {
                    #pragma unroll
                    for (int b_i = 0; b_i < N_BLK; ++b_i) {
                        if (b_i == blk) {
                            g0v = make_float2(cg0[b_i >> 1][(b_i & 1) << 1], cg0[b_i >> 1][((b_i & 1) << 1) + 1]);
                            g1v = make_float2(cg1[b_i >> 1][(b_i & 1) << 1], cg1[b_i >> 1][((b_i & 1) << 1) + 1]);
                            u0v = make_float2(cu0[b_i >> 1][(b_i & 1) << 1], cu0[b_i >> 1][((b_i & 1) << 1) + 1]);
                            u1v = make_float2(cu1[b_i >> 1][(b_i & 1) << 1], cu1[b_i >> 1][((b_i & 1) << 1) + 1]);
                        }
                    }
                }
                *reinterpret_cast<float2*>(&sh_out_g[lr0][c0]) = g0v;
                *reinterpret_cast<float2*>(&sh_out_g[lr0][c0 + 8]) = g1v;
                *reinterpret_cast<float2*>(&sh_out_u[lr0][c0]) = u0v;
                *reinterpret_cast<float2*>(&sh_out_u[lr0][c0 + 8]) = u1v;
            }
            __syncthreads();

            int m = m_base + warp;
            if (m < len) {
                const int32_t p = sh_pair[m];
                bool do_finalize = true;
                size_t done_idx = 0;
                if (gu_sk_partials != nullptr) {
                    const int64_t pair_stride = (int64_t)inter_dim * 2;
                    const int64_t base_off = (int64_t)p * split_k * pair_stride;
                    const int64_t p_off = base_off + (int64_t)sk * pair_stride;
                    float* dst_g = gu_sk_partials + p_off + n0;
                    float* dst_u = dst_g + inter_dim;
                    const int col = lane * 4;
                    if (n0 + col + 4 <= inter_dim) {
                        *reinterpret_cast<float4*>(dst_g + col) = *reinterpret_cast<const float4*>(&sh_out_g[warp][col]);
                        *reinterpret_cast<float4*>(dst_u + col) = *reinterpret_cast<const float4*>(&sh_out_u[warp][col]);
                    } else {
                        for (int i = 0; i < 4; ++i) {
                            if (n0 + col + i < inter_dim) {
                                dst_g[col + i] = sh_out_g[warp][col + i];
                                dst_u[col + i] = sh_out_u[warp][col + i];
                            }
                        }
                    }
                    es_internal_moe_gu::moe_fence_acq_rel_gpu();
        __syncwarp();
                    __syncwarp();
                    int arrived = 0;
                    done_idx = (size_t)p * (size_t)num_pid_n + (size_t)nb;
                    if (lane == 0) {
                        arrived = es_internal_moe_gu::moe_atom_add_acq_rel_gpu(&gu_sk_done[done_idx], 1);
                    }
                    do_finalize = (__shfl_sync(0xffffffffu, arrived, 0) == split_k - 1);
                    if (do_finalize) {
                        es_internal_moe_gu::moe_fence_acq_rel_gpu();
        __syncwarp();
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        if (n0 + col + 4 <= inter_dim) {
                            for (int s = 0; s < split_k; ++s) {
                                float4 vg = (s == sk)
                                    ? *reinterpret_cast<const float4*>(&sh_out_g[warp][col])
                                    : __ldcg(reinterpret_cast<const float4*>(gu_sk_partials + base_off + (int64_t)s * pair_stride + n0 + col));
                                s0 += vg.x; s1 += vg.y; s2 += vg.z; s3 += vg.w;
                            }
                        } else {
                            for (int s = 0; s < split_k; ++s) {
                                if (s == sk) {
                                    if (n0 + col + 0 < inter_dim) s0 += sh_out_g[warp][col + 0];
                                    if (n0 + col + 1 < inter_dim) s1 += sh_out_g[warp][col + 1];
                                    if (n0 + col + 2 < inter_dim) s2 += sh_out_g[warp][col + 2];
                                    if (n0 + col + 3 < inter_dim) s3 += sh_out_g[warp][col + 3];
                                } else {
                                    const float* pg = gu_sk_partials + base_off + (int64_t)s * pair_stride + n0 + col;
                                    if (n0 + col + 0 < inter_dim) s0 += __ldcg(pg + 0);
                                    if (n0 + col + 1 < inter_dim) s1 += __ldcg(pg + 1);
                                    if (n0 + col + 2 < inter_dim) s2 += __ldcg(pg + 2);
                                    if (n0 + col + 3 < inter_dim) s3 += __ldcg(pg + 3);
                                }
                            }
                        }
                        sh_out_g[warp][col + 0] = s0; sh_out_g[warp][col + 1] = s1;
                        sh_out_g[warp][col + 2] = s2; sh_out_g[warp][col + 3] = s3;
                        s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
                        if (n0 + col + 4 <= inter_dim) {
                            for (int s = 0; s < split_k; ++s) {
                                float4 vu = (s == sk)
                                    ? *reinterpret_cast<const float4*>(&sh_out_u[warp][col])
                                    : __ldcg(reinterpret_cast<const float4*>(gu_sk_partials + base_off + (int64_t)s * pair_stride + inter_dim + n0 + col));
                                s0 += vu.x; s1 += vu.y; s2 += vu.z; s3 += vu.w;
                            }
                        } else {
                            for (int s = 0; s < split_k; ++s) {
                                if (s == sk) {
                                    if (n0 + col + 0 < inter_dim) s0 += sh_out_u[warp][col + 0];
                                    if (n0 + col + 1 < inter_dim) s1 += sh_out_u[warp][col + 1];
                                    if (n0 + col + 2 < inter_dim) s2 += sh_out_u[warp][col + 2];
                                    if (n0 + col + 3 < inter_dim) s3 += sh_out_u[warp][col + 3];
                                } else {
                                    const float* pu = gu_sk_partials + base_off + (int64_t)s * pair_stride + inter_dim + n0 + col;
                                    if (n0 + col + 0 < inter_dim) s0 += __ldcg(pu + 0);
                                    if (n0 + col + 1 < inter_dim) s1 += __ldcg(pu + 1);
                                    if (n0 + col + 2 < inter_dim) s2 += __ldcg(pu + 2);
                                    if (n0 + col + 3 < inter_dim) s3 += __ldcg(pu + 3);
                                }
                            }
                        }
                        sh_out_u[warp][col + 0] = s0; sh_out_u[warp][col + 1] = s1;
                        sh_out_u[warp][col + 2] = s2; sh_out_u[warp][col + 3] = s3;
                        __syncwarp();
                    }
                }
                if (do_finalize) {
                    half* dst_row = act_buf + (int64_t)p * inter_dim;
                    float gv[4], uv[4];
                    moe_finalize_svh_128(&sh_out_g[warp][0], g_svh, n0, lane, gv);
                    moe_finalize_svh_128(&sh_out_u[warp][0], u_svh, n0, lane, uv);
                    es_half4 outv;
                    float s0 = __fdividef(gv[0], 1.0f + __expf(-gv[0])) * uv[0];
                    float s1 = __fdividef(gv[1], 1.0f + __expf(-gv[1])) * uv[1];
                    float s2 = __fdividef(gv[2], 1.0f + __expf(-gv[2])) * uv[2];
                    float s3 = __fdividef(gv[3], 1.0f + __expf(-gv[3])) * uv[3];
                    if (d_down_suh != nullptr && d_down_suh[eid] != nullptr) {
                        es_half4 sd = ((const es_half4*)(d_down_suh[eid] + n0))[lane];
                        s0 *= __half2float(__low2half(sd.x));
                        s1 *= __half2float(__high2half(sd.x));
                        s2 *= __half2float(__low2half(sd.y));
                        s3 *= __half2float(__high2half(sd.y));
                        moe_fwht128_warp(s0, s1, s2, s3, lane, r_scale);
                    }
                    outv.x = __floats2half2_rn(s0, s1);
                    outv.y = __floats2half2_rn(s2, s3);
                    if (n0 + 128 <= inter_dim) {
                        es_store_128_half_warp(dst_row + n0, outv, lane);
                    } else if (n0 + lane * 4 < inter_dim) {
                        ((es_half4*)(dst_row + n0))[lane] = outv;
                    }
                    if (gu_sk_partials != nullptr) {
                        __syncwarp();
                        if (lane == 0) {
                            es_internal_moe_gu::moe_st_release_gpu(&gu_sk_done[done_idx], 0);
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
static cudaError_t launch_moe_gu_grouped_tm(
    cudaStream_t stream,
    dim3 gu_grid,
    const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf,
    int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k,
    const void* const* d_down_suh)
{
    constexpr size_t num_bufs = (TM == 8) ? 4u : 3u;
    constexpr size_t stage_bytes = num_bufs * (size_t)TM * 16 * sizeof(uint4);
    constexpr size_t epilog_bytes = (size_t)2 * 8 * 136 * sizeof(float);
    constexpr size_t gu_smem_bytes = stage_bytes > epilog_bytes ? stage_bytes : epilog_bytes;
    static std::atomic<int> attr_mask{0};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        const int bit = 1 << dev;
        if ((attr_mask.load(std::memory_order_acquire) & bit) == 0) {
            cudaError_t aerr = cudaFuncSetAttribute(
                moe_exl3_gate_up_swiglu_grouped_kernel<bits, cb, TM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)gu_smem_bytes);
            if (aerr != cudaSuccess) return aerr;
            attr_mask.fetch_or(bit, std::memory_order_release);
        }
    }
    return es_internal::launch_kernel_pdl(
        moe_exl3_gate_up_swiglu_grouped_kernel<bits, cb, TM>,
        gu_grid, dim3(256, 1, 1), gu_smem_bytes, stream,
        hidden_f16, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k,
        reinterpret_cast<const half* const*>(d_down_suh));
}

template <int cb, int TM>
static cudaError_t launch_moe_gu_grouped_cb_tm(
    int32_t bits, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k,
    const void* const* d_down_suh)
{
    switch (bits) {
        case -1: return launch_moe_gu_grouped_tm<-1, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 0: return launch_moe_gu_grouped_tm<0, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 1: return launch_moe_gu_grouped_tm<1, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 2: return launch_moe_gu_grouped_tm<2, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 3: return launch_moe_gu_grouped_tm<3, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 4: return launch_moe_gu_grouped_tm<4, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 5: return launch_moe_gu_grouped_tm<5, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 6: return launch_moe_gu_grouped_tm<6, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 7: return launch_moe_gu_grouped_tm<7, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 8: return launch_moe_gu_grouped_tm<8, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        default: return cudaErrorInvalidValue;
    }
}

template <int TM>
static cudaError_t launch_moe_gu_grouped_dispatch_tm(
    int32_t bits, int32_t cb, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k,
    const void* const* d_down_suh)
{
    switch (cb) {
        case 0: return launch_moe_gu_grouped_cb_tm<0, TM>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 1: return launch_moe_gu_grouped_cb_tm<1, TM>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        case 2: return launch_moe_gu_grouped_cb_tm<2, TM>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k, d_down_suh);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

namespace es_internal {

cudaError_t launch_moe_group_fused_1cta(
    cudaStream_t stream,
    const MoeRuntimeWorkspace& ws,
    const int32_t* d_expert_ids,
    const float* d_weights,
    int32_t total_pairs,
    int32_t tile_tm)
{
    return es_internal_moe_gu::launch_moe_group_fused_1cta_impl(stream, ws, d_expert_ids, d_weights, total_pairs, tile_tm);
}

cudaError_t prealloc_moe_gu_splitk(int32_t max_rows, int32_t top_k, int32_t est_inter_dim, cudaStream_t stream) {
    const int32_t sk_rows = max_rows < 64 ? max_rows : 64;
    const size_t need = (size_t)sk_rows * (size_t)top_k * 4u * 2u * (size_t)est_inter_dim;
    const size_t need_done = (size_t)sk_rows * (size_t)top_k * (size_t)((est_inter_dim + 127) / 128);
    half* x_rot = nullptr;
    (void)get_gu_rot_x_scratch(2ULL << 20, stream, &x_rot);
    if (need == 0 || need * sizeof(float) > (64ULL << 20)) return cudaSuccess;
    float* partials = nullptr;
    int32_t* done = nullptr;
    return get_gu_splitk_scratch(need, need_done, stream, &partials, &done) ? cudaSuccess : cudaErrorMemoryAllocation;
}

cudaError_t launch_moe_gu_grouped_ex(
    int32_t bits, int32_t cb, int32_t tile_tm, int32_t split_k, int32_t total_pairs,
    cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* hidden_f16, const int32_t* d_expert_ids, const float* d_weights,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    const void* const* d_down_suh,
    bool fuse_group_1cta = false)
{
    const bool ksplit_w4_eligible =
        (tile_tm == 8) &&
        (total_pairs > 0) &&
        (d_expert_ids != nullptr) &&
        ((hidden_dim & 127) == 0) &&
        ((inter_dim & 127) == 0) &&
        (bits == -1 || bits == 0 || (bits >= 2 && bits <= 5));
    if (ksplit_w4_eligible) {
        const int32_t eff_sk = (split_k >= 1 && split_k <= 4) ? split_k : 2;
        if (eff_sk == 1 && (hidden_dim & 511) == 0 && top_k > 0) {
            if (fuse_group_1cta) {
                cudaError_t gerr = launch_moe_group_fused_1cta(stream, ws, d_expert_ids, d_weights, total_pairs, tile_tm);
                if (gerr != cudaSuccess) return gerr;
            }
            dim3 w8_grid(gu_grid.x, gu_grid.y, 1u);
            return es_internal_moe_gu::launch_moe_gu_fused_w8_dispatch(
                bits, cb, stream, w8_grid, ws, nullptr, nullptr,
                d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh,
                act_buf, hidden_dim, inter_dim,
                d_gate_bpw, d_up_bpw, d_down_suh,
                hidden_f16, d_gate_suh, d_up_suh, top_k);
        }
        const bool same_suh = (d_gate_suh == d_up_suh);
        const size_t need_x_rot = (size_t)(same_suh ? 1u : 2u) * (size_t)total_pairs * (size_t)hidden_dim;
        half* x_rot = nullptr;
        if (get_gu_rot_x_scratch(need_x_rot, stream, &x_rot)) {
            const half* x_rot_gate = x_rot;
            const half* x_rot_up = same_suh ? x_rot : (x_rot + (size_t)total_pairs * (size_t)hidden_dim);
            const int32_t rot_gx = hidden_dim >> 7;
            const int32_t rot_gy = (total_pairs + 7) / 8;
            const int32_t rot_gz = same_suh ? 1 : 2;
            const unsigned n_rot = (unsigned)(rot_gx * rot_gy * rot_gz);
            dim3 rot_grid(n_rot + (fuse_group_1cta ? 1u : 0u), 1u, 1u);
            if (eff_sk == 1) {
                cudaError_t rerr = es_internal_moe_gu::launch_moe_grouped_rot_x(
                    stream, rot_grid, hidden_f16, d_expert_ids, d_gate_suh, d_up_suh, x_rot,
                    hidden_dim, top_k, total_pairs, rot_gx, rot_gy,
                    d_weights, fuse_group_1cta ? &ws : nullptr, tile_tm);
                if (rerr != cudaSuccess) return rerr;
                dim3 w8_grid(gu_grid.x, gu_grid.y, 1u);
                return es_internal_moe_gu::launch_moe_gu_fused_w8_dispatch(
                    bits, cb, stream, w8_grid, ws, x_rot_gate, x_rot_up,
                    d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh,
                    act_buf, hidden_dim, inter_dim,
                    d_gate_bpw, d_up_bpw, d_down_suh);
            }
            const size_t need_partials = (size_t)2u * (size_t)eff_sk * (size_t)total_pairs * (size_t)inter_dim;
            const size_t need_done = (size_t)total_pairs * (size_t)gu_grid.x;
            float* sk_partials = nullptr;
            int32_t* sk_done = nullptr;
            if (get_gu_splitk_scratch(need_partials, need_done, stream, &sk_partials, &sk_done)) {
                cudaError_t rerr = es_internal_moe_gu::launch_moe_grouped_rot_x(
                    stream, rot_grid, hidden_f16, d_expert_ids, d_gate_suh, d_up_suh, x_rot,
                    hidden_dim, top_k, total_pairs, rot_gx, rot_gy,
                    d_weights, fuse_group_1cta ? &ws : nullptr, tile_tm);
                if (rerr != cudaSuccess) return rerr;
                dim3 w4_grid(gu_grid.x, gu_grid.y, (unsigned)(2 * eff_sk));
                return es_internal_moe_gu::launch_moe_gu_ksplit_w4_dispatch(
                    bits, cb, stream, w4_grid, ws, x_rot_gate, x_rot_up,
                    d_gate_trellis, d_gate_svh, d_up_trellis, d_up_svh,
                    act_buf, hidden_dim, inter_dim, total_pairs,
                    d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk, d_down_suh);
            }
        }
    }

    if (fuse_group_1cta) {
        cudaError_t gerr = launch_moe_group_fused_1cta(stream, ws, d_expert_ids, d_weights, total_pairs, tile_tm);
        if (gerr != cudaSuccess) return gerr;
    }

    float* sk_partials = nullptr;
    int32_t* sk_done = nullptr;
    int32_t eff_sk = split_k;
    if (eff_sk > 1 && d_expert_ids != nullptr && d_weights != nullptr && total_pairs > 0) {
        const size_t need = (size_t)total_pairs * (size_t)eff_sk * (size_t)inter_dim * 2u;
        const size_t need_done = (size_t)total_pairs * (size_t)gu_grid.x;
        if (!get_gu_splitk_scratch(need, need_done, stream, &sk_partials, &sk_done)) {
            sk_partials = nullptr;
            sk_done = nullptr;
            eff_sk = 1;
        }
    } else {
        eff_sk = 1;
    }
    gu_grid.z = (unsigned)eff_sk;

    if (tile_tm == 8) {
        return launch_moe_gu_grouped_dispatch_tm<8>(bits, cb, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk, d_down_suh);
    } else if (tile_tm == 16) {
        return launch_moe_gu_grouped_dispatch_tm<16>(bits, cb, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk, d_down_suh);
    } else if (tile_tm == 32) {
        return launch_moe_gu_grouped_dispatch_tm<32>(bits, cb, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk, d_down_suh);
    } else {
        return launch_moe_gu_grouped_dispatch_tm<64>(bits, cb, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk, d_down_suh);
    }
}

cudaError_t launch_moe_gu_grouped(
    int32_t bits, int32_t cb,
    cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw)
{
    return launch_moe_gu_grouped_ex(
        bits, cb, MOE_GROUP_TM, 1, 0, stream, gu_grid, ws,
        hidden_f16, nullptr, nullptr,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, nullptr);
}

}  // namespace es_internal
