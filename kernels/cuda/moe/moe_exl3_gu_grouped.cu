#include "moe/moe_common.cuh"
#include <mutex>

namespace {

__device__ __forceinline__ void moe_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ int32_t moe_atom_add_acq_rel_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;\n"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void moe_st_release_gpu(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n"
                 :: "l"(addr), "r"(val)
                 : "memory");
#else
    *addr = val;
    __threadfence();
#endif
}

__device__ __forceinline__ void moe_fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
    __threadfence();
#endif
}

struct GuSplitKScratch {
    float* partials = nullptr;
    size_t cap_floats = 0;
    int32_t* done = nullptr;
    size_t cap_done = 0;
};

static bool get_gu_splitk_scratch(
    size_t need_floats, size_t need_done, cudaStream_t stream,
    float** out_partials, int32_t** out_done)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    static std::mutex mu;
    static GuSplitKScratch bufs[16];
    std::lock_guard<std::mutex> lock(mu);
    GuSplitKScratch& b = bufs[dev];
    const bool ok_partials = (b.partials != nullptr && b.cap_floats >= need_floats);
    const bool ok_done = (b.done != nullptr && b.cap_done >= need_done);
    if (ok_partials && ok_done) {
        *out_partials = b.partials;
        *out_done = b.done;
        return true;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (!ok_partials) {
        if (b.partials) {
            cudaStreamSynchronize(stream);
            cudaFree(b.partials);
            b.partials = nullptr;
            b.cap_floats = 0;
        }
        size_t alloc_floats = need_floats < (4ULL << 20) ? (4ULL << 20) : need_floats;
        if (cudaMalloc(&b.partials, alloc_floats * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        b.cap_floats = alloc_floats;
    }
    if (!ok_done) {
        if (b.done) {
            cudaStreamSynchronize(stream);
            cudaFree(b.done);
            b.done = nullptr;
            b.cap_done = 0;
        }
        size_t alloc_done = need_done < 65536ULL ? 65536ULL : need_done;
        if (cudaMalloc(&b.done, alloc_done * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaMemsetAsync(b.done, 0, alloc_done * sizeof(int32_t), stream) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(b.done);
            b.done = nullptr;
            return false;
        }
        b.cap_done = alloc_done;
    }
    *out_partials = b.partials;
    *out_done = b.done;
    return true;
}

__global__ __launch_bounds__(256)
void moe_group_fused_1cta_kernel(
    const int32_t* __restrict__ d_expert_ids,
    const float* __restrict__ d_weights,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ tile_eid,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs,
    int32_t tile_tm)
{
    constexpr int EPT = MOE_MAX_EXPERTS / 256;
    alignas(16) __shared__ int32_t sh_counts[MOE_MAX_EXPERTS];
    alignas(16) __shared__ int32_t sh_write_pos[MOE_MAX_EXPERTS];
    __shared__ int32_t sh_pair_sum[8];
    __shared__ int32_t sh_tile_sum[8];
    __shared__ int32_t sh_eid[256];

    const int tid = (int)threadIdx.x;
    const int base = tid * EPT;
    reinterpret_cast<int4*>(&sh_counts[base])[0] = make_int4(0, 0, 0, 0);
    reinterpret_cast<int4*>(&sh_counts[base])[1] = make_int4(0, 0, 0, 0);
    __syncthreads();
    es_internal::es_pdl_wait();

    int32_t cached_eid = -1;
    for (int32_t p = tid; p < total_pairs; p += 256) {
        const int32_t eid = __ldg(d_expert_ids + p);
        const float rw = __ldg(d_weights + p);
        if (eid >= 0 && eid < MOE_MAX_EXPERTS && rw != 0.0f) {
            atomicAdd(&sh_counts[eid], 1);
            if (p == tid) cached_eid = eid;
        }
    }
    __syncthreads();

    const bool tm_pow2 = (tile_tm & (tile_tm - 1)) == 0;
    const int tm_shift = __ffs(tile_tm) - 1;
    int32_t c_loc[EPT];
    const int4 cv0 = reinterpret_cast<const int4*>(&sh_counts[base])[0];
    const int4 cv1 = reinterpret_cast<const int4*>(&sh_counts[base])[1];
    c_loc[0] = cv0.x; c_loc[1] = cv0.y; c_loc[2] = cv0.z; c_loc[3] = cv0.w;
    c_loc[4] = cv1.x; c_loc[5] = cv1.y; c_loc[6] = cv1.z; c_loc[7] = cv1.w;
    int32_t p_sum = 0, t_sum = 0;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int32_t c = c_loc[i];
        p_sum += c;
        t_sum += tm_pow2 ? ((c + tile_tm - 1) >> tm_shift) : ((c + tile_tm - 1) / tile_tm);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t wp = p_sum, wt = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t np = __shfl_up_sync(0xffffffffu, wp, off);
        int32_t nt = __shfl_up_sync(0xffffffffu, wt, off);
        if (lane >= off) { wp += np; wt += nt; }
    }
    if (lane == 31) {
        sh_pair_sum[warp] = wp;
        sh_tile_sum[warp] = wt;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t bp = (lane < 8) ? sh_pair_sum[lane] : 0;
        int32_t bt = (lane < 8) ? sh_tile_sum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t np = __shfl_up_sync(0xffffffffu, bp, off);
            int32_t nt = __shfl_up_sync(0xffffffffu, bt, off);
            if (lane >= off) { bp += np; bt += nt; }
        }
        if (lane < 8) {
            sh_pair_sum[lane] = bp;
            sh_tile_sum[lane] = bt;
        }
        if (lane == 7) {
            offsets[MOE_MAX_EXPERTS] = bp;
            *d_num_tiles = bt;
        }
    }
    __syncthreads();

    int32_t p_cur = (warp > 0 ? sh_pair_sum[warp - 1] : 0) + (wp - p_sum);
    int32_t t_cur = (warp > 0 ? sh_tile_sum[warp - 1] : 0) + (wt - t_sum);
    int32_t off_loc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int32_t e = base + i;
        int32_t c = c_loc[i];
        off_loc[i] = p_cur;
        int32_t rem = c, s = p_cur;
        while (rem > 0) {
            int32_t len = rem > tile_tm ? tile_tm : rem;
            tile_eid[t_cur] = e;
            tile_start[t_cur] = s;
            tile_len[t_cur] = len;
            t_cur += 1;
            s += len;
            rem -= len;
        }
        p_cur += c;
    }
    reinterpret_cast<int4*>(&counts[base])[0] = cv0;
    reinterpret_cast<int4*>(&counts[base])[1] = cv1;
    const int4 ov0 = make_int4(off_loc[0], off_loc[1], off_loc[2], off_loc[3]);
    const int4 ov1 = make_int4(off_loc[4], off_loc[5], off_loc[6], off_loc[7]);
    reinterpret_cast<int4*>(&offsets[base])[0] = ov0;
    reinterpret_cast<int4*>(&offsets[base])[1] = ov1;
    reinterpret_cast<int4*>(&sh_write_pos[base])[0] = ov0;
    reinterpret_cast<int4*>(&sh_write_pos[base])[1] = ov1;
    __syncthreads();

    for (int32_t pbase = 0; pbase < total_pairs; pbase += 256) {
        const int32_t chunk_len = (total_pairs - pbase < 256) ? (total_pairs - pbase) : 256;
        const int32_t p = pbase + tid;
        int32_t eid = -1;
        if (pbase == 0) {
            eid = cached_eid;
        } else if (tid < chunk_len) {
            const int32_t raw_eid = d_expert_ids[p];
            const float rw = d_weights[p];
            if (raw_eid >= 0 && raw_eid < MOE_MAX_EXPERTS && rw != 0.0f) eid = raw_eid;
        }
        sh_eid[tid] = eid;
        __syncthreads();

        const bool has_more = (pbase + 256 < total_pairs);
        int32_t rank = 0;
        bool is_last = true;
        if (eid >= 0) {
            if (!has_more) {
                #pragma unroll 8
                for (int j = 0; j < tid; ++j) {
                    if (sh_eid[j] == eid) ++rank;
                }
            } else {
                #pragma unroll 8
                for (int j = 0; j < chunk_len; ++j) {
                    if (sh_eid[j] == eid) {
                        if (j < tid) ++rank;
                        else if (j > tid) is_last = false;
                    }
                }
            }
            sorted_pairs[sh_write_pos[eid] + rank] = p;
        }
        if (has_more) {
            __syncthreads();
            if (eid >= 0 && is_last) sh_write_pos[eid] += rank + 1;
            __syncthreads();
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

template <int bits, int cb, int TM>
__global__ __launch_bounds__(256, (bits >= 1 && bits <= 4 && TM == 8) ? 3 : ((bits == 0 || bits > 5) ? 1 : 2))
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
    int32_t split_k = 1)
{
    static_assert(TM == 8 || TM == 16 || TM == 32 || TM == 64, "Grouped MoE MMA kernel requires TM in {8, 16, 32, 64}");
    constexpr bool SWAP_AB = (TM == 8);
    constexpr int MT = SWAP_AB ? 1 : (TM / 16);
    constexpr int CHUNK_K = 128;
    constexpr int SH_OUT_STRIDE = 128 + 8;  // 136 floats (16B aligned)
    constexpr int TILE_U32 = 8 * bits;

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

    const size_t slice_stride = (size_t)ntiles * TILE_U32;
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
                moe_ldmatrix_x2(x0, x1, &src_x[rs * 16 + (col16 ^ (rs & 7))]);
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
                    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                    es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                    xv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                    xv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                    rp[lane & 1] = xv;
                }
                cur_xu = cur_in;
                __syncthreads();
            } else {
                bool did_parallel = false;
                if constexpr (SWAP_AB) {
                    if (len <= 4) {
                        if (warp < 4) {
                            if (g_suh && warp < len) {
                                es_half4 sg = ((const es_half4*)(g_suh + k0))[lane];
                                int idx16 = warp * 16 + ((lane >> 1) ^ (warp & 7));
                                es_half4 xv = reinterpret_cast<const es_half4*>(&cur_in[idx16])[lane & 1];
                                xv.x = __hmul2(xv.x, sg.x);
                                xv.y = __hmul2(xv.y, sg.y);
                                float v0 = __half2float(__low2half(xv.x)), v1 = __half2float(__high2half(xv.x));
                                float v2 = __half2float(__low2half(xv.y)), v3 = __half2float(__high2half(xv.y));
                                float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                                xv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                                xv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                                reinterpret_cast<es_half4*>(&sh_xg_buf[idx16])[lane & 1] = xv;
                            }
                        } else {
                            int m = warp - 4;
                            if (u_suh && m < len) {
                                es_half4 su = ((const es_half4*)(u_suh + k0))[lane];
                                int idx16 = m * 16 + ((lane >> 1) ^ (m & 7));
                                es_half4 xv = reinterpret_cast<const es_half4*>(&cur_in[idx16])[lane & 1];
                                xv.x = __hmul2(xv.x, su.x);
                                xv.y = __hmul2(xv.y, su.y);
                                float v0 = __half2float(__low2half(xv.x)), v1 = __half2float(__high2half(xv.x));
                                float v2 = __half2float(__low2half(xv.y)), v3 = __half2float(__high2half(xv.y));
                                float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                                float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                                es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                                xv.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                                xv.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                                reinterpret_cast<es_half4*>(&sh_xu_buf[idx16])[lane & 1] = xv;
                            }
                        }
                        cur_xg = g_suh ? sh_xg_buf : cur_in;
                        cur_xu = u_suh ? sh_xu_buf : cur_in;
                        did_parallel = true;
                    }
                }
                if (!did_parallel) {
                    es_half4 sg = g_suh ? ((const es_half4*)(g_suh + k0))[lane] : es_half4{};
                    es_half4 su = u_suh ? ((const es_half4*)(u_suh + k0))[lane] : es_half4{};
                    for (int m = warp; m < len; m += 8) {
                        int idx16 = m * 16 + ((lane >> 1) ^ (m & 7));
                        es_half4* rpg = reinterpret_cast<es_half4*>(&cur_in[idx16]);
                        es_half4* rpu = reinterpret_cast<es_half4*>(&sh_xu_buf[idx16]);
                        es_half4 xv = rpg[lane & 1];
                        if (g_suh) {
                            es_half4 vg;
                            vg.x = __hmul2(xv.x, sg.x);
                            vg.y = __hmul2(xv.y, sg.y);
                            float v0 = __half2float(__low2half(vg.x)), v1 = __half2float(__high2half(vg.x));
                            float v2 = __half2float(__low2half(vg.y)), v3 = __half2float(__high2half(vg.y));
                            float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                            vg.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                            vg.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
                            rpg[lane & 1] = vg;
                        }
                        if (u_suh) {
                            es_half4 vu;
                            vu.x = __hmul2(xv.x, su.x);
                            vu.y = __hmul2(xv.y, su.y);
                            float v0 = __half2float(__low2half(vu.x)), v1 = __half2float(__high2half(vu.x));
                            float v2 = __half2float(__low2half(vu.y)), v3 = __half2float(__high2half(vu.y));
                            float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
                            float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
                            es_shuffle_had_f4x32(h0, h1, h2, h3, lane);
                            vu.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
                            vu.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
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
                    size_t tile_off = ((size_t)kt_base * ntiles + nt) * TILE_U32;

                    if constexpr (bits >= 1 && bits <= 4) {
                        const uint32_t* g_ptr = g_trellis + tile_off + lane;
                        const uint32_t* u_ptr = u_trellis + tile_off + lane;
                        uint32_t g_pf0 = 0u, g_pf1 = 0u, u_pf0 = 0u, u_pf1 = 0u;
                        if constexpr ((bits == 3 || bits == 4) && (TM == 8 || TM == 16)) {
                            if (__builtin_expect(chunk_kt == 8, 1)) {
                                if constexpr (SWAP_AB) {
                                    const int swap_base_swz = (lane >> 3) ^ rs_swap_swz;
                                    if (lane_in) {
                                        g_pf0 = __ldg(g_ptr);
                                        u_pf0 = __ldg(u_ptr);
                                        g_pf1 = __ldg(g_ptr + slice_stride);
                                        u_pf1 = __ldg(u_ptr + slice_stride);
                                    }
                                    #pragma unroll 2
                                    for (int tk = 0; tk < 8; tk += 2) {
                                        uint32_t cur_g0 = g_pf0, cur_g1 = g_pf1, cur_u0 = u_pf0, cur_u1 = u_pf1;
                                        if (tk < 6) {
                                            g_ptr += 2 * slice_stride;
                                            u_ptr += 2 * slice_stride;
                                            if (lane_in) {
                                                g_pf0 = __ldg(g_ptr);
                                                u_pf0 = __ldg(u_ptr);
                                                g_pf1 = __ldg(g_ptr + slice_stride);
                                                u_pf1 = __ldg(u_ptr + slice_stride);
                                            }
                                        }
                                        half2 f0_0[2], f1_0[2];
                                        const int x_idx = rs_swap_row + ((tk * 2) ^ swap_base_swz);
                                        uint32_t x0_0, x1_0, x0_1, x1_1;
                                        es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_xg[x_idx]);
                                        es_dq_shfl<bits, cb>(cur_g0, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(cg0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_0, x1_0);
                                        es_dq_shfl<bits, cb>(cur_g1, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(cg0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_1, x1_1);
                                        if (cur_xu != cur_xg) {
                                            es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_xu[x_idx]);
                                        }
                                        es_dq_shfl<bits, cb>(cur_u0, lane, f0_0, f1_0);
                                        es_mma_m16n8k16(cu0[0],
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                        *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                        *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                        x0_0, x1_0);
                                        es_dq_shfl<bits, cb>(cur_u1, lane, f0_0, f1_0);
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
                                    if (lane_in) {
                                        g_pf0 = __ldg(g_ptr);
                                        g_pf1 = __ldg(g_ptr + slice_stride);
                                    }
                                    #pragma unroll
                                    for (int tk = 0; tk < 8; tk += 2) {
                                        if (lane_in) {
                                            u_pf0 = __ldg(u_ptr);
                                            u_pf1 = __ldg(u_ptr + slice_stride);
                                        }
                                        half2 f0_0[2], f1_0[2];
                                        const int x_idx0 = rs_m16_row + ((tk * 2) ^ m16_base_swz);
                                        const int x_idx1 = rs_m16_row + (((tk + 1) * 2) ^ m16_base_swz);
                                        uint32_t a0, a1, a2, a3, d0, d1, d2, d3;
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_xg[x_idx0]);
                                        es_dq_shfl<bits, cb>(g_pf0, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_xg[x_idx1]);
                                        es_dq_shfl<bits, cb>(g_pf1, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_acc(d0, d1, a0, a1, a2, a3,
                                                                *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_acc(d2, d3, a0, a1, a2, a3,
                                                                *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        es_mma_f16_flush(cg0[0], d0, d1);
                                        es_mma_f16_flush(cg1[0], d2, d3);

                                        if (tk < 6) {
                                            g_ptr += 2 * slice_stride;
                                            u_ptr += 2 * slice_stride;
                                            if (lane_in) {
                                                g_pf0 = __ldg(g_ptr);
                                                g_pf1 = __ldg(g_ptr + slice_stride);
                                            }
                                        }

                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_xu[x_idx0]);
                                        es_dq_shfl<bits, cb>(u_pf0, lane, f0_0, f1_0);
                                        es_mma_m16n8k16_f16_zero(d0, d1, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f0_0[1]));
                                        es_mma_m16n8k16_f16_zero(d2, d3, a0, a1, a2, a3,
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                                 *reinterpret_cast<const uint32_t*>(&f1_0[1]));
                                        es_ldmatrix_x4(a0, a1, a2, a3, &cur_xu[x_idx1]);
                                        es_dq_shfl<bits, cb>(u_pf1, lane, f0_0, f1_0);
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
                            if (lane_in) {
                                g_pf0 = __ldg(g_ptr);
                                u_pf0 = __ldg(u_ptr);
                                if (chunk_kt > 1) {
                                    g_pf1 = __ldg(g_ptr + slice_stride);
                                    u_pf1 = __ldg(u_ptr + slice_stride);
                                }
                            }
                        }
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            uint32_t cur_g0 = g_pf0, cur_g1 = g_pf1, cur_u0 = u_pf0, cur_u1 = u_pf1;
                            if (tk + 2 < chunk_kt) {
                                g_ptr += 2 * slice_stride;
                                u_ptr += 2 * slice_stride;
                                if (lane_in) {
                                    g_pf0 = __ldg(g_ptr);
                                    u_pf0 = __ldg(u_ptr);
                                    if (tk + 3 < chunk_kt) {
                                        g_pf1 = __ldg(g_ptr + slice_stride);
                                        u_pf1 = __ldg(u_ptr + slice_stride);
                                    }
                                }
                            }
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                if constexpr (SWAP_AB) {
                                    int col16 = tk * 2 + (lane >> 3);
                                    int x_idx = rs_swap_row + (col16 ^ rs_swap_swz);
                                    uint32_t x0_0, x1_0, x0_1, x1_1;
                                    es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_xg[x_idx]);
                                    es_dq_shfl<bits, cb>(cur_g0, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(cg0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_0, x1_0);
                                    es_dq_shfl<bits, cb>(cur_g1, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(cg0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_1, x1_1);
                                    if (cur_xu != cur_xg) {
                                        es_ldmatrix_x4(x0_0, x1_0, x0_1, x1_1, &cur_xu[x_idx]);
                                    }
                                    es_dq_shfl<bits, cb>(cur_u0, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(cu0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_0, x1_0);
                                    es_dq_shfl<bits, cb>(cur_u1, lane, f0_0, f1_0);
                                    es_mma_m16n8k16(cu0[0],
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[0]),
                                                    *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                                    *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                                    x0_1, x1_1);
                                } else {
                                    es_dq_shfl<bits, cb>(cur_g0, lane, f0_0, f1_0);
                                    es_dq_shfl<bits, cb>(cur_g1, lane, f0_1, f1_1);
                                    mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                               cur_xg, tk, cg0, cg1);
                                    es_dq_shfl<bits, cb>(cur_u0, lane, f0_0, f1_0);
                                    es_dq_shfl<bits, cb>(cur_u1, lane, f0_1, f1_1);
                                    mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                               *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                               *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                               cur_xu, tk, cu0, cu1);
                                }
                            } else {
                                es_dq_shfl<bits, cb>(cur_g0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                es_dq_shfl<bits, cb>(cur_u0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                            }
                        }
                    } else if constexpr (bits == 5) {
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            size_t off0 = tile_off + (size_t)tk * slice_stride;
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                size_t off1 = off0 + slice_stride;
                                uint32_t lo0 = __ldg(g_trellis + off0 + lane), hi0 = (lane < 8) ? __ldg(g_trellis + off0 + 32 + lane) : 0u;
                                uint32_t lo1 = __ldg(g_trellis + off1 + lane), hi1 = (lane < 8) ? __ldg(g_trellis + off1 + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(lo0, hi0, lane, f0_0, f1_0);
                                es_dq5_shfl<cb>(lo1, hi1, lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0, cg1);
                                lo0 = __ldg(u_trellis + off0 + lane); hi0 = (lane < 8) ? __ldg(u_trellis + off0 + 32 + lane) : 0u;
                                lo1 = __ldg(u_trellis + off1 + lane); hi1 = (lane < 8) ? __ldg(u_trellis + off1 + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(lo0, hi0, lane, f0_0, f1_0);
                                es_dq5_shfl<cb>(lo1, hi1, lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0, cu1);
                            } else {
                                uint32_t lo0 = __ldg(g_trellis + off0 + lane), hi0 = (lane < 8) ? __ldg(g_trellis + off0 + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(lo0, hi0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                lo0 = __ldg(u_trellis + off0 + lane); hi0 = (lane < 8) ? __ldg(u_trellis + off0 + 32 + lane) : 0u;
                                es_dq5_shfl<cb>(lo0, hi0, lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                            }
                        }
                    } else if constexpr (bits > 5) {
                        for (int tk = 0; tk < chunk_kt; tk += 2) {
                            half2 f0_0[2], f1_0[2], f0_1[2], f1_1[2];
                            if (tk + 1 < chunk_kt) {
                                moe_decode_tile<bits, cb>(g_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile<bits, cb>(g_trellis + tile_off + slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xg, tk, cg0, cg1);
                                moe_decode_tile<bits, cb>(u_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                moe_decode_tile<bits, cb>(u_trellis + tile_off + slice_stride, sh_tile[warp], lane, f0_1, f1_1);
                                mma_mt_k32(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f0_1[0]), *reinterpret_cast<const uint32_t*>(&f0_1[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_1[0]), *reinterpret_cast<const uint32_t*>(&f1_1[1]),
                                           cur_xu, tk, cu0, cu1);
                                tile_off += 2 * slice_stride;
                            } else {
                                moe_decode_tile<bits, cb>(g_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xg, tk, cg0, cg1);
                                moe_decode_tile<bits, cb>(u_trellis + tile_off, sh_tile[warp], lane, f0_0, f1_0);
                                mma_mt_k16(*reinterpret_cast<const uint32_t*>(&f0_0[0]), *reinterpret_cast<const uint32_t*>(&f0_0[1]),
                                           *reinterpret_cast<const uint32_t*>(&f1_0[0]), *reinterpret_cast<const uint32_t*>(&f1_0[1]),
                                           cur_xu, tk, cu0, cu1);
                                tile_off += slice_stride;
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
            __syncthreads();
            stage ^= 1;
        }

        // Epilogue: finalize 8 tokens in parallel across all 8 warps.
        [[maybe_unused]] int c0 = warp * 16 + kl * 2;
        constexpr int N_BLK = TM / 8;
        for (int blk = 0; blk < N_BLK; ++blk) {
            int m_base = blk * 8;
            if (m_base >= len) break;
            if constexpr (SWAP_AB) {
                const int m_e0 = kl * 2;
                const int m_e1 = kl * 2 + 1;
                const int n_e0 = warp * 16 + lr0;
                const int n_e1 = warp * 16 + lr0 + 8;
                sh_out_g[m_e0][n_e0] = nt_valid ? cg0[0][0] : 0.0f;
                sh_out_g[m_e1][n_e0] = nt_valid ? cg0[0][1] : 0.0f;
                sh_out_g[m_e0][n_e1] = nt_valid ? cg0[0][2] : 0.0f;
                sh_out_g[m_e1][n_e1] = nt_valid ? cg0[0][3] : 0.0f;

                sh_out_u[m_e0][n_e0] = nt_valid ? cu0[0][0] : 0.0f;
                sh_out_u[m_e1][n_e0] = nt_valid ? cu0[0][1] : 0.0f;
                sh_out_u[m_e0][n_e1] = nt_valid ? cu0[0][2] : 0.0f;
                sh_out_u[m_e1][n_e1] = nt_valid ? cu0[0][3] : 0.0f;
            } else {
                const int mt = blk >> 1;
                const int hi = (blk & 1) << 1;

                *reinterpret_cast<float2*>(&sh_out_g[lr0][c0]) =
                    nt_valid ? make_float2(cg0[mt][hi], cg0[mt][hi + 1]) : make_float2(0.0f, 0.0f);
                *reinterpret_cast<float2*>(&sh_out_g[lr0][c0 + 8]) =
                    nt_valid ? make_float2(cg1[mt][hi], cg1[mt][hi + 1]) : make_float2(0.0f, 0.0f);

                *reinterpret_cast<float2*>(&sh_out_u[lr0][c0]) =
                    nt_valid ? make_float2(cu0[mt][hi], cu0[mt][hi + 1]) : make_float2(0.0f, 0.0f);
                *reinterpret_cast<float2*>(&sh_out_u[lr0][c0 + 8]) =
                    nt_valid ? make_float2(cu1[mt][hi], cu1[mt][hi + 1]) : make_float2(0.0f, 0.0f);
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
                    moe_fence_acq_rel_gpu();
                    __syncwarp();
                    int arrived = 0;
                    done_idx = (size_t)p * (size_t)num_pid_n + (size_t)nb;
                    if (lane == 0) {
                        arrived = moe_atom_add_acq_rel_gpu(&gu_sk_done[done_idx], 1);
                    }
                    do_finalize = (__shfl_sync(0xffffffffu, arrived, 0) == split_k - 1);
                    if (do_finalize) {
                        moe_fence_acq_rel_gpu();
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
                            moe_st_release_gpu(&gu_sk_done[done_idx], 0);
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
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k)
{
    constexpr size_t num_bufs = (TM == 8) ? 4u : 3u;
    constexpr size_t stage_bytes = num_bufs * (size_t)TM * 16 * sizeof(uint4);
    constexpr size_t epilog_bytes = (size_t)2 * 8 * 136 * sizeof(float);
    constexpr size_t gu_smem_bytes = stage_bytes > epilog_bytes ? stage_bytes : epilog_bytes;
    static int attr_mask = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        if ((attr_mask & (1 << dev)) == 0) {
            cudaError_t aerr = cudaFuncSetAttribute(
                moe_exl3_gate_up_swiglu_grouped_kernel<bits, cb, TM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)gu_smem_bytes);
            if (aerr != cudaSuccess) return aerr;
            attr_mask |= (1 << dev);
        }
    }
    return es_internal::launch_kernel_pdl(
        moe_exl3_gate_up_swiglu_grouped_kernel<bits, cb, TM>,
        gu_grid, dim3(256, 1, 1), gu_smem_bytes, stream,
        hidden_f16, ws.sorted_pairs, ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles,
        d_gate_trellis, d_gate_suh, d_gate_svh,
        d_up_trellis, d_up_suh, d_up_svh,
        act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k);
}

template <int cb, int TM>
static cudaError_t launch_moe_gu_grouped_cb_tm(
    int32_t bits, cudaStream_t stream, dim3 gu_grid, const MoeRuntimeWorkspace& ws,
    const half* hidden_f16,
    const void* const* d_gate_trellis, const void* const* d_gate_suh, const void* const* d_gate_svh,
    const void* const* d_up_trellis, const void* const* d_up_suh, const void* const* d_up_svh,
    half* act_buf, int32_t hidden_dim, int32_t inter_dim, int32_t top_k,
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw,
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k)
{
    switch (bits) {
        case 0: return launch_moe_gu_grouped_tm<0, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k);
        case 1: return launch_moe_gu_grouped_tm<1, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k);
        case 2: return launch_moe_gu_grouped_tm<2, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k);
        case 3: return launch_moe_gu_grouped_tm<3, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k);
        case 4: return launch_moe_gu_grouped_tm<4, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k);
        case 5: return launch_moe_gu_grouped_tm<5, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k);
        case 6: return launch_moe_gu_grouped_tm<6, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k);
        case 7: return launch_moe_gu_grouped_tm<7, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k);
        case 8: return launch_moe_gu_grouped_tm<8, cb, TM>(stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, nullptr, nullptr, gu_sk_partials, gu_sk_done, split_k);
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
    float* gu_sk_partials, int32_t* gu_sk_done, int32_t split_k)
{
    switch (cb) {
        case 0: return launch_moe_gu_grouped_cb_tm<0, TM>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k);
        case 1: return launch_moe_gu_grouped_cb_tm<1, TM>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k);
        case 2: return launch_moe_gu_grouped_cb_tm<2, TM>(bits, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, gu_sk_partials, gu_sk_done, split_k);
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
    return es_internal::launch_kernel_pdl(
        moe_group_fused_1cta_kernel, dim3(1, 1, 1), dim3(256, 1, 1), 0, stream,
        d_expert_ids, d_weights, ws.counts, ws.offsets,
        ws.tile_eid, ws.tile_start, ws.tile_len, ws.d_num_tiles,
        ws.sorted_pairs, total_pairs, tile_tm);
}

cudaError_t prealloc_moe_gu_splitk(int32_t max_rows, int32_t top_k, int32_t est_inter_dim, cudaStream_t stream) {
    const int32_t sk_rows = max_rows < 64 ? max_rows : 64;
    const size_t need = (size_t)sk_rows * (size_t)top_k * 4u * 2u * (size_t)est_inter_dim;
    const size_t need_done = (size_t)sk_rows * (size_t)top_k * (size_t)((est_inter_dim + 127) / 128);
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
    const uint8_t* d_gate_bpw, const uint8_t* d_up_bpw)
{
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
        return launch_moe_gu_grouped_dispatch_tm<8>(bits, cb, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk);
    } else if (tile_tm == 16) {
        return launch_moe_gu_grouped_dispatch_tm<16>(bits, cb, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk);
    } else if (tile_tm == 32) {
        return launch_moe_gu_grouped_dispatch_tm<32>(bits, cb, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk);
    } else {
        return launch_moe_gu_grouped_dispatch_tm<64>(bits, cb, stream, gu_grid, ws, hidden_f16, d_gate_trellis, d_gate_suh, d_gate_svh, d_up_trellis, d_up_suh, d_up_svh, act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw, sk_partials, sk_done, eff_sk);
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
        act_buf, hidden_dim, inter_dim, top_k, d_gate_bpw, d_up_bpw);
}

}  // namespace es_internal
